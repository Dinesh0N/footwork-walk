// SPDX-License-Identifier: GPL-3.0-or-later
//! Analytical gait synthesis (Generic + Rigify Human) and cycle contact/velocity analyzer cache.

use std::collections::HashMap;
use std::f64::consts::PI;
use std::sync::{Arc, Mutex, OnceLock};

use crate::math::{Mat4, Quat, Vec3};

#[derive(Clone)]
pub struct UnsolvedScalarCurve {
    pub channel_id: u32,
    pub is_rocker: bool,
    pub is_custom_prop: bool,
    pub is_scale: bool,
    pub neutral: f64,
    pub samples: Vec<f64>, // evenly spaced over [src_start, src_end], len >= 2
}

#[derive(Clone)]
pub struct UnsolvedQuatCurve {
    pub channel_id: u32,
    pub is_rocker: bool,
    pub neutral: Quat,
    pub samples: Vec<Quat>, // evenly spaced over [src_start, src_end], len >= 2
}

#[derive(Clone)]
pub struct GaitData {
    pub period: usize,
    pub src_start: f64,
    pub src_end: f64,
    pub fps: f64,
    pub avg_speed: f64,
    pub wheelbase: f64,
    pub leg_reach: f64,
    pub fwd_ref_world: Vec3,
    pub fwd_arm: Vec3,
    pub n_tracked: usize,
    pub n_feet: usize,
    /// Layout: `[bname_idx * (period + 1) + k]`
    pub l_char: Vec<Mat4>,
    pub l_stand: Vec<Mat4>,
    pub z_clearance: Vec<f64>,
    /// Layout: `[foot_idx * (period + 1) + k]`
    pub planted: Vec<u8>,
    pub foot_lift: Vec<f64>,
    pub v_char: Vec<f64>,
    pub unsolved_scalars: Vec<UnsolvedScalarCurve>,
    pub unsolved_quats: Vec<UnsolvedQuatCurve>,
}

impl GaitData {
    #[inline]
    pub fn sample_l_char(&self, b_idx: usize, phase: f64) -> Mat4 {
        let p_f = self.period.max(1) as f64;
        let u = (phase * p_f).rem_euclid(p_f);
        let i0 = (u.floor() as usize).min(self.period);
        let i1 = (i0 + 1).min(self.period);
        let frac = u - (i0 as f64);
        let base = b_idx * (self.period + 1);
        crate::math::interpolate_matrix(self.l_char[base + i0], self.l_char[base + i1], frac)
    }

    #[inline]
    pub fn sample_planted(&self, foot_idx: usize, phase: f64) -> bool {
        let p_f = self.period.max(1) as f64;
        let u = (phase * p_f).rem_euclid(p_f);
        let idx = (u.round() as usize) % self.period.max(1);
        self.planted[foot_idx * (self.period + 1) + idx] != 0
    }

    #[inline]
    pub fn sample_lift(&self, foot_idx: usize, phase: f64) -> f64 {
        let p_f = self.period.max(1) as f64;
        let u = (phase * p_f).rem_euclid(p_f);
        let i0 = (u.floor() as usize).min(self.period);
        let i1 = (i0 + 1).min(self.period);
        let frac = u - (i0 as f64);
        let base = foot_idx * (self.period + 1);
        self.foot_lift[base + i0] * (1.0 - frac) + self.foot_lift[base + i1] * frac
    }

    #[inline]
    pub fn sample_v_char(&self, phase: f64) -> f64 {
        let p_f = self.period.max(1) as f64;
        let u = (phase * p_f).rem_euclid(p_f);
        let i0 = (u.floor() as usize).min(self.period);
        let i1 = (i0 + 1).min(self.period);
        let frac = u - (i0 as f64);
        self.v_char[i0] * (1.0 - frac) + self.v_char[i1] * frac
    }
}

fn gait_cache() -> &'static Mutex<HashMap<u64, Arc<GaitData>>> {
    static CACHE: OnceLock<Mutex<HashMap<u64, Arc<GaitData>>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

pub fn gait_cache_put(key: u64, data: GaitData) {
    if key == 0 {
        return;
    }
    if let Ok(mut map) = gait_cache().lock() {
        if map.len() > 256 {
            map.clear();
        }
        map.insert(key, Arc::new(data));
    }
}

pub fn gait_cache_get(key: u64) -> Option<Arc<GaitData>> {
    if key == 0 {
        return None;
    }
    gait_cache().lock().ok()?.get(&key).cloned()
}

pub fn gait_cache_remove(key: u64) {
    if let Ok(mut map) = gait_cache().lock() {
        map.remove(&key);
    }
}

pub fn gait_cache_clear() {
    if let Ok(mut map) = gait_cache().lock() {
        map.clear();
    }
}

#[allow(clippy::too_many_arguments)]
pub fn analyze_cycle(
    sampled_world: &[Mat4], // [n_tracked * (period + 1)]
    rest_world: &[Mat4],    // [n_tracked]
    n_tracked: usize,
    n_feet: usize,
    period: usize,
    src_start: f64,
    src_end: f64,
    fps: f64,
    fwd_arm: Vec3,
    fwd_ref_world: Vec3,
    ankle_rest_offset: f64,
    auto_contact_threshold: bool,
    contact_threshold: f64,
    default_speed: f64,
    unsolved_scalars: Vec<UnsolvedScalarCurve>,
    unsolved_quats: Vec<UnsolvedQuatCurve>,
) -> GaitData {
    let stride_t = period + 1;
    let mut min_foot_anim_z = f64::INFINITY;
    for f_i in 0..n_feet {
        let base = (1 + f_i) * stride_t;
        for k in 0..stride_t {
            min_foot_anim_z = min_foot_anim_z.min(sampled_world[base + k].translation().z);
        }
    }
    if !min_foot_anim_z.is_finite() {
        min_foot_anim_z = 0.0;
    }
    let floor_z_src = min_foot_anim_z - ankle_rest_offset;

    let root0 = sampled_world[0].translation();
    let root_n = sampled_world[period].translation();
    let root_disp_xy = (root_n.x - root0.x).hypot(root_n.y - root0.y);

    let mut foot_disp_x = 0.0;
    let mut foot_disp_y = 0.0;
    for f_i in 0..n_feet {
        let base = (1 + f_i) * stride_t;
        let p0 = sampled_world[base].translation();
        let pn = sampled_world[base + period].translation();
        foot_disp_x += pn.x - p0.x;
        foot_disp_y += pn.y - p0.y;
    }
    let fn_denom = (n_feet.max(1)) as f64;
    let foot_disp_xy = (foot_disp_x / fn_denom).hypot(foot_disp_y / fn_denom);
    let root_moves = root_disp_xy > 0.05;
    let translating_source = root_moves || (foot_disp_xy > 0.15);

    let mut l_char = vec![Mat4::IDENTITY; n_tracked * stride_t];
    let f_ref_0_inv = crate::math::make_character_frame(
        Vec3::new(root0.x, root0.y, floor_z_src),
        fwd_ref_world,
        0.0,
        0.0,
    )
    .inverse();

    for idx in 0..stride_t {
        let f_inv = if translating_source {
            let c_xy = if root_moves {
                sampled_world[idx].translation()
            } else {
                let mut sx = 0.0;
                let mut sy = 0.0;
                for f_i in 0..n_feet {
                    let p = sampled_world[(1 + f_i) * stride_t + idx].translation();
                    sx += p.x;
                    sy += p.y;
                }
                Vec3::new(sx / fn_denom, sy / fn_denom, 0.0)
            };
            crate::math::make_character_frame(
                Vec3::new(c_xy.x, c_xy.y, floor_z_src),
                fwd_ref_world,
                0.0,
                0.0,
            )
            .inverse()
        } else {
            f_ref_0_inv
        };

        for b in 0..n_tracked {
            l_char[b * stride_t + idx] = f_inv.mul(sampled_world[b * stride_t + idx]);
        }
    }

    let mut l_stand = vec![Mat4::IDENTITY; n_tracked];
    for b in 0..n_tracked {
        let mut m = f_ref_0_inv.mul(rest_world[b]);
        if b >= 1 && b <= n_feet {
            let p = m.translation();
            let z_rest_foot = p.z.max(ankle_rest_offset);
            m = m.with_translation(Vec3::new(p.x, p.y, z_rest_foot));
        }
        l_stand[b] = m;
    }

    let mut z_clearance = vec![0.0; n_feet];
    let mut foot_lift = vec![0.0; n_feet * stride_t];
    let mut planted = vec![0u8; n_feet * stride_t];
    let mut v_back_all = vec![0.0; n_feet * stride_t];
    let mut max_lift_span = 0.0f64;

    for f_i in 0..n_feet {
        let b_idx = 1 + f_i;
        let lc_base = b_idx * stride_t;
        let f_base = f_i * stride_t;

        let mut z_min_k = f64::INFINITY;
        let mut z_max_k = f64::NEG_INFINITY;
        for idx in 0..stride_t {
            let z = l_char[lc_base + idx].translation().z;
            z_min_k = z_min_k.min(z);
            z_max_k = z_max_k.max(z);
        }
        let lift_span = (z_max_k - z_min_k).max(0.0);
        max_lift_span = max_lift_span.max(lift_span);
        z_clearance[f_i] = z_min_k;
        for idx in 0..stride_t {
            foot_lift[f_base + idx] = l_char[lc_base + idx].translation().z - z_min_k;
        }

        let mut max_vb = 0.05f64;
        for idx in 0..stride_t {
            let i0 = idx.saturating_sub(1);
            let i1 = (idx + 1).min(period);
            let dt_s = ((i1 - i0).max(1) as f64) / fps;
            let y0 = l_char[lc_base + i0].translation().y;
            let y1 = l_char[lc_base + i1].translation().y;
            let vb = -(y1 - y0) / dt_s;
            v_back_all[f_base + idx] = vb;
            max_vb = max_vb.max(vb.abs());
        }

        let thresh = if auto_contact_threshold {
            (0.08 * lift_span.max(0.005)).max(0.005)
        } else {
            contact_threshold
        };

        for idx in 0..stride_t {
            let flag = if lift_span < 0.002 {
                true
            } else {
                foot_lift[f_base + idx] <= thresh && v_back_all[f_base + idx] >= -0.25 * max_vb
            };
            planted[f_base + idx] = if flag { 1 } else { 0 };
        }
        if period >= 4 {
            let pl_orig: Vec<u8> = planted[f_base..f_base + stride_t].to_vec();
            for idx in 0..period {
                let ip = (idx + period - 1) % period;
                let inxt = (idx + 1) % period;
                if pl_orig[ip] != 0 && pl_orig[inxt] != 0 && pl_orig[idx] == 0 {
                    planted[f_base + idx] = 1;
                }
            }
            planted[f_base + period] = planted[f_base];
        }
    }

    let mut raw_v: Vec<Option<f64>> = vec![None; period];
    let mut pos_speeds = Vec::with_capacity(period);
    for idx in 0..period {
        let mut sum_s = 0.0;
        let mut cnt_s = 0usize;
        for f_i in 0..n_feet {
            let off = f_i * stride_t + idx;
            if planted[off] != 0 && v_back_all[off] > 0.02 {
                sum_s += v_back_all[off];
                cnt_s += 1;
            }
        }
        if cnt_s > 0 {
            let mv = sum_s / (cnt_s as f64);
            raw_v[idx] = Some(mv);
            pos_speeds.push(mv);
        }
    }

    let _is_static = max_lift_span < 0.002 && pos_speeds.is_empty();
    let fallback_speed = if !pos_speeds.is_empty() {
        pos_speeds.iter().sum::<f64>() / (pos_speeds.len() as f64)
    } else {
        default_speed
    };

    let mut v_char = vec![fallback_speed; stride_t];
    if !pos_speeds.is_empty() {
        let known: Vec<usize> = raw_v.iter().enumerate().filter_map(|(i, v)| v.map(|_| i)).collect();
        for idx in 0..period {
            if let Some(val) = raw_v[idx] {
                v_char[idx] = val;
            } else {
                let mut best_prev = known[0];
                let mut d_prev = usize::MAX;
                let mut best_next = known[0];
                let mut d_next = usize::MAX;
                for &j in &known {
                    let dp = (idx + period - j) % period;
                    if dp < d_prev {
                        d_prev = dp;
                        best_prev = j;
                    }
                    let dn = (j + period - idx) % period;
                    if dn < d_next {
                        d_next = dn;
                        best_next = j;
                    }
                }
                let tot = d_prev + d_next;
                if tot > 0 {
                    let w = (d_prev as f64) / (tot as f64);
                    v_char[idx] = (1.0 - w) * raw_v[best_prev].unwrap() + w * raw_v[best_next].unwrap();
                } else {
                    v_char[idx] = fallback_speed;
                }
            }
        }
        let mut sm = vec![0.0; stride_t];
        for idx in 0..period {
            let ip = (idx + period - 1) % period;
            let inxt = (idx + 1) % period;
            sm[idx] = 0.25 * v_char[ip] + 0.50 * v_char[idx] + 0.25 * v_char[inxt];
        }
        sm[period] = sm[0];
        v_char = sm;
    }
    let avg_speed = v_char[..period].iter().sum::<f64>() / (period.max(1) as f64);

    let mut min_fy = f64::INFINITY;
    let mut max_fy = f64::NEG_INFINITY;
    for f_i in 0..n_feet {
        let y = l_stand[1 + f_i].translation().y;
        min_fy = min_fy.min(y);
        max_fy = max_fy.max(y);
    }
    let wheelbase = if n_feet >= 2 { max_fy - min_fy } else { 0.0 };

    let mut max_r2f = 0.0f64;
    for f_i in 0..n_feet {
        let fb = (1 + f_i) * stride_t;
        for idx in 0..stride_t {
            let d = l_char[fb + idx].translation().sub(l_char[idx].translation()).length();
            max_r2f = max_r2f.max(d);
        }
    }
    let leg_reach = (max_r2f * 1.03).max(0.2);

    GaitData {
        period,
        src_start,
        src_end,
        fps,
        avg_speed,
        wheelbase,
        leg_reach,
        fwd_ref_world,
        fwd_arm,
        n_tracked,
        n_feet,
        l_char,
        l_stand,
        z_clearance,
        planted,
        foot_lift,
        v_char,
        unsolved_scalars,
        unsolved_quats,
    }
}

// ============================================================================
// Analytical Generic Biped/Quad/Creature Cycle Synthesis
// ============================================================================

#[inline]
fn eval_generic_foot_cycle_offset(
    u: f64,
    duty: f64,
    stride: f64,
    step_height: f64,
    pitch_amp: f64,
) -> (f64, f64, f64) {
    if u < duty {
        let s = u / duty.max(1e-5);
        let fwd_off = (0.5 - s) * stride;
        let pitch = if s < 0.16 {
            pitch_amp * (1.0 - s / 0.16)
        } else if s > 0.80 {
            -pitch_amp * ((s - 0.80) / 0.20)
        } else {
            0.0
        };
        return (fwd_off, 0.0, pitch);
    }
    let w = (u - duty) / (1.0 - duty).max(1e-5);
    let slope_ratio = ((1.0 - duty) / duty.max(0.2)).min(0.6);
    let m = -slope_ratio * stride;
    let w2 = w * w;
    let w3 = w2 * w;
    let h00 = 2.0 * w3 - 3.0 * w2 + 1.0;
    let h10 = w3 - 2.0 * w2 + w;
    let h01 = -2.0 * w3 + 3.0 * w2;
    let h11 = w3 - w2;
    let fwd_off = h00 * (-0.5 * stride) + h10 * m + h01 * (0.5 * stride) + h11 * m;
    let lift = step_height * (PI * w).sin().max(0.0).powf(1.25);
    let pitch = pitch_amp * (-(PI * w).cos());
    (fwd_off, lift, pitch)
}

#[allow(clippy::too_many_arguments)]
pub fn synthesize_generic_cycle(
    arm_world: Mat4,
    fwd_world: Vec3,
    duty: f64,
    pitch_amp: f64,
    cycle_frames: usize,
    stride: f64,
    step_h: f64,
    bob_amp: f64,
    sway_amp: f64,
    crouch_offset: f64,
    spine_twist_amount: f64,
    n_feet: usize,
    n_poles: usize,
    has_pelvis: bool,
    pelvis_follows_root: bool,
    feet_follow_root: &[bool],
    poles_follow_root: &[bool],
    pole_foot_idx: &[usize],
    foot_phases: &[f64],
    rest_world: &[Mat4], // [root, (pelvis?), feet..., poles...]
    bone_parent_world_rest_inv_mul: &[Mat4], // for FOLLOWS_ARMATURE: parent_world_rest_inv; for FOLLOWS_ROOT: root_offset_inv = (root_rest_w_inv * m_rest)^-1 * parent?
    // Wait: let's store exact m_parent_rest_w for each bone!
    // If FOLLOWS_ARMATURE: parent_w = m_parent_rest_w (const!).
    // If FOLLOWS_ROOT: parent_w(t) = m_root_w(t) * (m_root_rest_w^-1 * m_parent_rest_w)!
    // Wait: even simpler! In BoneSpaceInfo we have:
    //   m_basis = (m_arm_world * c_offset)^-1 * m_target_w   when FOLLOWS_ARMATURE!
    // And when FOLLOWS_ROOT:
    //   m_basis = (m_root_w(t) * (m_root_rest_w^-1 * parent_eff_rest_w))^-1 * m_target_w!
    // Pass `bone_parent_w_rest: &[Mat4]` (which is `arm_world * pb.parent.matrix_local * (pb.parent.bone.matrix_local^-1 * pb.bone.matrix_local)` when no constraints, OR exact `arm_world * parent_offset` from `_probe_bone_spaces`!)
    // Actually: in arm-space, `m_arm_target = arm_world^-1 * m_target_w`, and:
    //   FOLLOWS_ARMATURE: `basis = c_inv * m_arm_target` where `c` IS `space_info.parent_offset`!
    //   FOLLOWS_ROOT:     `basis = (m_arm_root * bspace_parent_offset)^-1 * m_arm_target` where `bspace_parent_offset` IS `space_info.parent_offset`!
) -> (Vec<Mat4>, Vec<Mat4>) {
    let up_world = Vec3::UNIT_Z;
    let right_world = fwd_world.cross(up_world).normalized_or(Vec3::new(-1.0, 0.0, 0.0));
    let n_frames = cycle_frames + 1;
    let n_bones = 1 + usize::from(has_pelvis) + n_feet + n_poles;
    let mut basis_out = vec![Mat4::IDENTITY; n_bones * n_frames];
    let mut world_out = vec![Mat4::IDENTITY; n_bones * n_frames];

    let arm_inv = arm_world.inverse();
    let root_rest_w = rest_world[0];
    let root_c_inv = bone_parent_world_rest_inv_mul[0]; // root c_inv = parent_offset.inverse() in arm space

    for k in 0..n_frames {
        let t = (k as f64) / (cycle_frames as f64);

        // 1. Root
        let root_delta = if !has_pelvis {
            let bob_z = crouch_offset - bob_amp * (4.0 * PI * t).cos();
            let sway_x = sway_amp * (2.0 * PI * t).sin();
            up_world.scale(bob_z).add(right_world.scale(sway_x))
        } else {
            Vec3::ZERO
        };
        let m_root_w = Mat4::from_translation(root_delta).mul(root_rest_w);
        let m_arm_root = arm_inv.mul(m_root_w);
        basis_out[k] = root_c_inv.mul(m_arm_root);
        world_out[k] = m_root_w;

        // 2. Pelvis
        let mut cursor = 1usize;
        if has_pelvis {
            let bob_z = crouch_offset - bob_amp * (4.0 * PI * t).cos();
            let sway_x = sway_amp * (2.0 * PI * t).sin();
            let yaw_rad = 0.05 * spine_twist_amount * (2.0 * PI * t).sin();
            let p_rest = rest_world[cursor];
            let p_pos = p_rest.translation().add(up_world.scale(bob_z)).add(right_world.scale(sway_x));
            let p_rot = Quat::from_axis_angle(up_world, yaw_rad).to_mat3().mul(p_rest.to_mat3());
            let m_pel_w = Mat4::from_loc_rot3(p_pos, p_rot);
            let m_arm_p = arm_inv.mul(m_pel_w);
            let b_p = if pelvis_follows_root {
                m_arm_root.mul(bone_parent_world_rest_inv_mul[cursor]).inverse().mul(m_arm_p)
            } else {
                bone_parent_world_rest_inv_mul[cursor].inverse().mul(m_arm_p)
            };
            basis_out[cursor * n_frames + k] = b_p;
            world_out[cursor * n_frames + k] = m_pel_w;
            cursor += 1;
        }

        // 3. Feet
        let mut foot_deltas = vec![Vec3::ZERO; n_feet];
        for f_i in 0..n_feet {
            let b_idx = cursor + f_i;
            let u = (t + foot_phases[f_i]).rem_euclid(1.0);
            let (fwd_off, lift_z, pitch_rad) =
                eval_generic_foot_cycle_offset(u, duty, stride, step_h, pitch_amp);
            let delta = fwd_world.scale(fwd_off).add(up_world.scale(lift_z));
            foot_deltas[f_i] = delta;
            let f_rest = rest_world[b_idx];
            let f_pos = f_rest.translation().add(delta);
            let f_rot = Quat::from_axis_angle(right_world, pitch_rad).to_mat3().mul(f_rest.to_mat3());
            let m_foot_w = Mat4::from_loc_rot3(f_pos, f_rot);
            let m_arm_f = arm_inv.mul(m_foot_w);
            let b_f = if feet_follow_root[f_i] {
                m_arm_root.mul(bone_parent_world_rest_inv_mul[b_idx]).inverse().mul(m_arm_f)
            } else {
                bone_parent_world_rest_inv_mul[b_idx].inverse().mul(m_arm_f)
            };
            basis_out[b_idx * n_frames + k] = b_f;
            world_out[b_idx * n_frames + k] = m_foot_w;
        }

        // 4. Poles
        for p_i in 0..n_poles {
            let b_idx = cursor + n_feet + p_i;
            let fd = foot_deltas[pole_foot_idx[p_i].min(n_feet.saturating_sub(1))];
            let p_rest = rest_world[b_idx];
            let p_pos = p_rest.translation().add(Vec3::new(fd.x * 0.5, fd.y * 0.5, fd.z * 0.35));
            let m_pole_w = Mat4::from_loc_rot3(p_pos, p_rest.to_mat3());
            let m_arm_p = arm_inv.mul(m_pole_w);
            let b_p = if poles_follow_root[p_i] {
                m_arm_root.mul(bone_parent_world_rest_inv_mul[b_idx]).inverse().mul(m_arm_p)
            } else {
                bone_parent_world_rest_inv_mul[b_idx].inverse().mul(m_arm_p)
            };
            basis_out[b_idx * n_frames + k] = b_p;
            world_out[b_idx * n_frames + k] = m_pole_w;
        }
    }

    (basis_out, world_out)
}

// ============================================================================
// Analytical Rigify Human Biomechanics Cycle Synthesis
// ============================================================================

#[derive(Clone, Copy)]
pub struct RigifyHumanPreset {
    pub duty: f64,
    pub stride_scale: f64,
    pub lift_scale: f64,
    pub bob: f64,
    pub sway: f64,
    pub lean_deg: f64,
    pub hip_tilt_deg: f64,
    pub hip_twist_deg: f64,
    pub chest_twist_deg: f64,
    pub arm_swing_deg: f64,
    pub elbow_base_deg: f64,
    pub elbow_dyn_deg: f64,
    pub heel_strike_deg: f64,
    pub heel_peel_deg: f64,
}

pub fn get_rigify_preset(preset_id: i32) -> (RigifyHumanPreset, bool) {
    // 0=AUTO, 1=BIPED_WALK, 2=HUMAN_STRUT, 3=BIPED_RUN, 4=BIPED_SNEAK
    match preset_id {
        2 => (
            RigifyHumanPreset {
                duty: 0.58, stride_scale: 1.12, lift_scale: 1.05, bob: 0.032, sway: 0.038,
                lean_deg: 1.0, hip_tilt_deg: 6.5, hip_twist_deg: 9.0, chest_twist_deg: 10.0,
                arm_swing_deg: 25.0, elbow_base_deg: 12.0, elbow_dyn_deg: 14.0,
                heel_strike_deg: 18.0, heel_peel_deg: 28.0,
            },
            false,
        ),
        3 => (
            RigifyHumanPreset {
                duty: 0.36, stride_scale: 1.38, lift_scale: 1.75, bob: 0.055, sway: 0.018,
                lean_deg: 11.0, hip_tilt_deg: 4.5, hip_twist_deg: 9.0, chest_twist_deg: 11.5,
                arm_swing_deg: 38.0, elbow_base_deg: 68.0, elbow_dyn_deg: 22.0,
                heel_strike_deg: 12.0, heel_peel_deg: 26.0,
            },
            false,
        ),
        4 => (
            RigifyHumanPreset {
                duty: 0.72, stride_scale: 0.85, lift_scale: 0.75, bob: 0.014, sway: 0.036,
                lean_deg: 14.0, hip_tilt_deg: 2.5, hip_twist_deg: 8.0, chest_twist_deg: 7.0,
                arm_swing_deg: 11.0, elbow_base_deg: 28.0, elbow_dyn_deg: 8.0,
                heel_strike_deg: 8.0, heel_peel_deg: 18.0,
            },
            false,
        ),
        _ => (
            RigifyHumanPreset {
                duty: 0.60, stride_scale: 1.00, lift_scale: 1.00, bob: 0.028, sway: 0.028,
                lean_deg: 2.5, hip_tilt_deg: 4.0, hip_twist_deg: 6.5, chest_twist_deg: 7.5,
                arm_swing_deg: 19.0, elbow_base_deg: 14.0, elbow_dyn_deg: 12.0,
                heel_strike_deg: 16.0, heel_peel_deg: 24.0,
            },
            true,
        ),
    }
}

#[inline]
fn eval_human_foot_trajectory(
    u: f64,
    duty: f64,
    stride: f64,
    step_height: f64,
    heel_strike_rad: f64,
    heel_peel_rad: f64,
) -> (f64, f64, f64, f64) {
    if u < duty {
        let s = u / duty.max(1e-5);
        let fwd_off = (0.5 - s) * stride;
        let heel_rx = if s < 0.18 {
            let t_hs = s / 0.18;
            -heel_strike_rad * 0.5 * (1.0 + (PI * t_hs).cos())
        } else if s <= 0.62 {
            0.0
        } else {
            let t_peel = (s - 0.62) / 0.38;
            heel_peel_rad * 0.5 * (1.0 - (PI * t_peel).cos())
        };
        return (fwd_off, 0.0, heel_rx, 0.0);
    }
    let w = (u - duty) / (1.0 - duty).max(1e-5);
    let slope_ratio = ((1.0 - duty) / duty.max(0.2)).min(0.6);
    let m = -slope_ratio * stride;
    let w2 = w * w;
    let w3 = w2 * w;
    let h00 = 2.0 * w3 - 3.0 * w2 + 1.0;
    let h10 = w3 - 2.0 * w2 + w;
    let h01 = -2.0 * w3 + 3.0 * w2;
    let h11 = w3 - w2;
    let fwd_off = h00 * (-0.5 * stride) + h10 * m + h01 * (0.5 * stride) + h11 * m;
    let w_skew = w.powf(0.85);
    let lift = step_height * (PI * w_skew).sin().max(0.0).powf(1.2);
    let blend = 0.5 * (1.0 - (PI * w).cos());
    let heel_rx = heel_peel_rad * (1.0 - blend) + (-heel_strike_rad) * blend;
    let toe_rx = if w < 0.65 { 0.18 * (PI * w).sin() } else { 0.0 };
    (fwd_off, lift, heel_rx, toe_rx)
}

#[allow(clippy::too_many_arguments)]
pub fn synthesize_rigify_cycle(
    arm_world: Mat4,
    fwd_world: Vec3,
    preset_id: i32,
    cycle_frames: usize,
    user_stride: f64,
    user_step_h: f64,
    user_bob: f64,
    user_sway: f64,
    arm_mode: i32, // 0=FK_SWING, 1=IK_SWING, 2=KEEP
    arm_swing_mult: f64,
    arm_spread_deg: f64,
    roll_mult: f64,
    user_lean_deg: f64,
    step_width_off: f64,
    toe_out_deg: f64,
    crouch_offset: f64,
    spine_twist_amount: f64,
    elbow_bend_deg: f64,
    leg_len: f64,
    rest_leg_span: f64,
    neck_follow: f64,
    head_follow: f64,
    fk_limb_follow_l: f64,
    fk_limb_follow_r: f64,
    hik_follows_torso_l: bool,
    hik_follows_torso_r: bool,
    // Rest world matrices in fixed Rigify slot order:
    // 0: root, 1: torso, 2: hips, 3: chest, 4: neck, 5: head,
    // 6: foot_ik.L, 7: foot_ik.R, 8: heel.L, 9: heel.R, 10: toe.L, 11: toe.R,
    // 12: shoulder.L, 13: shoulder.R, 14: ua_fk.L, 15: ua_fk.R, 16: fa_fk.L, 17: fa_fk.R, 18: ha_fk.L, 19: ha_fk.R,
    // 20: hand_ik.L, 21: hand_ik.R
    rest_world: &[Mat4; 22],
    has_bone: &[u8; 22],
    // Rotation mode per bone (0..5 Euler, 6 QUAT)
    rot_modes: &[u8; 22],
) -> (Vec<Mat4>, Vec<Mat4>) {
    // Outputs:
    // - basis_out: `[22 * (cycle_frames + 1)]`
    // - tracked_world_out: `[3 * (cycle_frames + 1)]` for `[root, foot_ik.L, foot_ik.R]` (matches 3 primary tracked!)
    let (p, is_walk_base) = get_rigify_preset(preset_id);
    let n_frames = cycle_frames + 1;
    let up_world = Vec3::UNIT_Z;
    let right_world = fwd_world.cross(up_world).normalized_or(Vec3::new(-1.0, 0.0, 0.0));
    let left_world = right_world.scale(-1.0);

    let stride = user_stride * p.stride_scale;
    let step_h = user_step_h * p.lift_scale;
    let bob_scale = if is_walk_base { 1.0 } else { p.bob / 0.028 };
    let sway_scale = if is_walk_base { 1.0 } else { p.sway / 0.028 };
    let bob_amp = (user_bob * bob_scale).max(0.0);
    let sway_amp = (user_sway * sway_scale).max(0.0);

    let half_str = 0.5 * stride;
    let max_safe_vert = ((0.990 * leg_len).powi(2) - half_str * half_str).max(0.05).sqrt();
    let min_safe_crouch = (rest_leg_span - max_safe_vert).max(0.0);
    let mut needed_crouch = (rest_leg_span - max_safe_vert).max(0.02 * leg_len).min(0.18 * leg_len);
    if preset_id == 4 {
        needed_crouch = needed_crouch.max(0.14 * leg_len);
    } else if preset_id == 3 {
        needed_crouch = needed_crouch.max(0.06 * leg_len);
    }
    let posture_z = (-needed_crouch + crouch_offset).min(-min_safe_crouch);

    let lean_deg_eff = if is_walk_base {
        user_lean_deg
    } else {
        p.lean_deg + (user_lean_deg - 2.5)
    };
    let lean_rad = lean_deg_eff.to_radians();
    let hip_tilt_rad = (p.hip_tilt_deg * spine_twist_amount).to_radians();
    let hip_twist_rad = (p.hip_twist_deg * spine_twist_amount).to_radians();
    let chest_twist_rad = (p.chest_twist_deg * spine_twist_amount).to_radians();
    let arm_spread_rad = arm_spread_deg.to_radians();
    let arm_swing_rad = p.arm_swing_deg.to_radians() * arm_swing_mult;
    let elbow_base_rad = (p.elbow_base_deg + elbow_bend_deg).clamp(0.0, 135.0).to_radians();
    let elbow_dyn_rad = p.elbow_dyn_deg.to_radians() * arm_swing_mult;
    let heel_strike_rad = p.heel_strike_deg.to_radians() * roll_mult;
    let heel_peel_rad = p.heel_peel_deg.to_radians() * roll_mult;
    let toe_out_rad = toe_out_deg.to_radians();

    let mut basis_out = vec![Mat4::IDENTITY; 22 * n_frames];
    let mut tracked_world_out = vec![Mat4::IDENTITY; 3 * n_frames];

    let m_torso_rest = rest_world[1];
    let m_torso_rest_inv = m_torso_rest.inverse();
    let m_chest_rest = rest_world[3];
    let m_chest_rest_inv = m_chest_rest.inverse();

    let mut m_world_frame = [Mat4::IDENTITY; 22];

    for k in 0..n_frames {
        let t = (k as f64) / (cycle_frames as f64);
        let w2pi = 2.0 * PI * t;

        // 0. Root
        m_world_frame[0] = rest_world[0];
        basis_out[0 * n_frames + k] = Mat4::IDENTITY;
        tracked_world_out[0 * n_frames + k] = m_world_frame[0];

        // 1. Torso
        let mut t_delta = Vec3::ZERO;
        let mut q_torso_delta = Quat::IDENTITY;
        if has_bone[1] != 0 {
            let bob_z = -bob_amp * (2.0 * PI * (2.0 * (t - 0.10))).cos();
            let sway_x = sway_amp * (2.0 * PI * (t - 0.08)).sin();
            let t_pos = m_torso_rest
                .translation()
                .add(up_world.scale(posture_z + bob_z))
                .add(left_world.scale(sway_x));
            q_torso_delta = Quat::from_axis_angle(right_world, lean_rad);
            let t_rot = q_torso_delta.to_mat3().mul(m_torso_rest.to_mat3());
            let m_t_w = Mat4::from_loc_rot3(t_pos, t_rot);
            m_world_frame[1] = m_t_w;
            t_delta = t_pos.sub(m_torso_rest.translation());
            basis_out[1 * n_frames + k] = m_torso_rest_inv.mul(m_t_w);
        } else {
            m_world_frame[1] = m_torso_rest;
        }
        let m_torso_cur = m_world_frame[1];

        // 2. Hips (child of torso)
        let hips_yaw = -hip_twist_rad * w2pi.cos();
        let hips_roll = hip_tilt_rad * (2.0 * PI * (t - 0.05)).sin();
        if has_bone[2] != 0 {
            let h_rest = rest_world[2];
            let h_pos = h_rest.translation().add(t_delta);
            let q_hips = Quat::from_axis_angle(up_world, hips_yaw)
                .mul(Quat::from_axis_angle(fwd_world, hips_roll))
                .to_mat3();
            let m_hips_w = Mat4::from_loc_rot3(h_pos, q_hips.mul(h_rest.to_mat3()));
            m_world_frame[2] = m_hips_w;
            let m_par = m_torso_cur.mul(m_torso_rest_inv.mul(h_rest));
            basis_out[2 * n_frames + k] = m_par.inverse().mul(m_hips_w);
        }

        // 3. Chest (child of torso)
        let chest_yaw = chest_twist_rad * w2pi.cos();
        let chest_roll = -0.6 * hips_roll;
        let q_chest_add = Quat::from_axis_angle(up_world, chest_yaw)
            .mul(Quat::from_axis_angle(fwd_world, chest_roll))
            .mul(Quat::from_axis_angle(right_world, lean_rad * 0.4));
        let mut q_chest_full = q_chest_add;
        if has_bone[3] != 0 {
            let c_pos = m_chest_rest.translation().add(t_delta);
            let m_c_w = Mat4::from_loc_rot3(c_pos, q_chest_add.to_mat3().mul(m_chest_rest.to_mat3()));
            m_world_frame[3] = m_c_w;
            q_chest_full = m_c_w.to_mat3().mul(m_chest_rest.to_mat3().transposed()).to_quat();
            let m_par = m_torso_cur.mul(m_torso_rest_inv.mul(m_chest_rest));
            basis_out[3 * n_frames + k] = m_par.inverse().mul(m_c_w);
        } else {
            m_world_frame[3] = m_chest_rest;
        }
        let m_chest_cur = m_world_frame[3];
        let m_chest_to_child = m_chest_cur.mul(m_chest_rest_inv);

        // 4. Neck (follows chest blended toward torso by neck_follow)
        let mut q_neck_full = q_chest_full.slerp(q_torso_delta, neck_follow.clamp(0.0, 1.0));
        if has_bone[4] != 0 {
            let n_rest = rest_world[4];
            let n_pos = m_chest_to_child.transform_point(n_rest.translation());
            let q_n_par_rot = q_chest_full.slerp(q_torso_delta, neck_follow.clamp(0.0, 1.0));
            let r_n_cur = q_n_par_rot.to_mat3().mul(n_rest.to_mat3());
            let m_n_par = Mat4::from_loc_rot3(n_pos, r_n_cur);
            let q_n_add = Quat::from_axis_angle(up_world, -0.35 * chest_yaw)
                .mul(Quat::from_axis_angle(right_world, -0.35 * lean_rad));
            let m_n_w = Mat4::from_loc_rot3(n_pos, q_n_add.to_mat3().mul(r_n_cur));
            m_world_frame[4] = m_n_w;
            q_neck_full = q_n_add.mul(q_n_par_rot).normalized();
            basis_out[4 * n_frames + k] = m_n_par.inverse().mul(m_n_w);
        }

        // 5. Head (follows torso blended toward neck by head_follow)
        if has_bone[5] != 0 {
            let hd_rest = rest_world[5];
            let m_head_anchor = if has_bone[4] != 0 {
                m_world_frame[4].mul(rest_world[4].inverse())
            } else {
                m_chest_to_child
            };
            let hd_pos = m_head_anchor.transform_point(hd_rest.translation());
            let q_hd_par_rot = q_torso_delta.slerp(q_neck_full, head_follow.clamp(0.0, 1.0));
            let r_hd_cur = q_hd_par_rot.to_mat3().mul(hd_rest.to_mat3());
            let m_hd_par = Mat4::from_loc_rot3(hd_pos, r_hd_cur);
            let q_hd_add = Quat::from_axis_angle(up_world, -0.55 * chest_yaw)
                .mul(Quat::from_axis_angle(right_world, -0.85 * lean_rad));
            let m_hd_w = Mat4::from_loc_rot3(hd_pos, q_hd_add.to_mat3().mul(r_hd_cur));
            m_world_frame[5] = m_hd_w;
            basis_out[5 * n_frames + k] = m_hd_par.inverse().mul(m_hd_w);
        }

        // 6..11 Feet IK, Heel Rocker, Toe IK
        for (side_idx, (phase, sx)) in [(0.0, 1.0), (0.5, -1.0)].into_iter().enumerate() {
            let f_slot = 6 + side_idx;
            let h_slot = 8 + side_idx;
            let t_slot = 10 + side_idx;
            let u = (t + phase).rem_euclid(1.0);
            let (fwd_off, lift_z, heel_rx, toe_rx) = eval_human_foot_trajectory(
                u, p.duty, stride, step_h, heel_strike_rad, heel_peel_rad,
            );
            let f_rest = rest_world[f_slot];
            let f_pos = f_rest
                .translation()
                .add(fwd_world.scale(fwd_off))
                .add(up_world.scale(lift_z))
                .add(left_world.scale(sx * step_width_off));
            let f_rot = Quat::from_axis_angle(up_world, sx * toe_out_rad)
                .to_mat3()
                .mul(f_rest.to_mat3());
            let m_f_w = Mat4::from_loc_rot3(f_pos, f_rot);
            m_world_frame[f_slot] = m_f_w;
            basis_out[f_slot * n_frames + k] = f_rest.inverse().mul(m_f_w);
            tracked_world_out[(1 + side_idx) * n_frames + k] = m_f_w;

            if has_bone[h_slot] != 0 {
                let q_heel = Quat::from_euler([heel_rx, 0.0, 0.0], 4); // ZXY
                basis_out[h_slot * n_frames + k] = Mat4::from_loc_rot3(Vec3::ZERO, q_heel.to_mat3());
            }
            if has_bone[t_slot] != 0 {
                let q_toe = Quat::from_axis_angle(Vec3::UNIT_X, -toe_rx);
                basis_out[t_slot * n_frames + k] = Mat4::from_loc_rot3(Vec3::ZERO, q_toe.to_mat3());
            }
        }

        // 12..21 Arms
        if arm_mode == 0 {
            for (side_idx, (sign_opp, sx, fk_follow)) in [
                (-1.0, 1.0, fk_limb_follow_l),
                (1.0, -1.0, fk_limb_follow_r),
            ]
            .into_iter()
            .enumerate()
            {
                let sh_slot = 12 + side_idx;
                let ua_slot = 14 + side_idx;
                let fa_slot = 16 + side_idx;
                let ha_slot = 18 + side_idx;

                let mut m_sh_parent = m_chest_to_child;
                if has_bone[sh_slot] != 0 {
                    let sh_rest = rest_world[sh_slot];
                    let sh_cur = m_chest_to_child.mul(sh_rest);
                    let sh_pitch = sign_opp * 0.12 * arm_swing_rad * w2pi.cos();
                    let q_sh = Quat::from_axis_angle(up_world, -sx * sh_pitch).to_mat3();
                    let m_sh_w = Mat4::from_loc_rot3(sh_cur.translation(), q_sh.mul(sh_cur.to_mat3()));
                    m_world_frame[sh_slot] = m_sh_w;
                    basis_out[sh_slot * n_frames + k] = sh_cur.inverse().mul(m_sh_w);
                    m_sh_parent = m_sh_w.mul(sh_rest.inverse());
                }

                if has_bone[ua_slot] != 0 && has_bone[fa_slot] != 0 {
                    let ua_rest = rest_world[ua_slot];
                    let ua_pos = m_sh_parent.transform_point(ua_rest.translation());
                    let q_sh_world = m_sh_parent.to_mat3().to_quat();
                    let q_ua_par_rot = q_sh_world.slerp(Quat::IDENTITY, fk_follow.clamp(0.0, 1.0));
                    let m_ua_ref = Mat4::from_loc_rot3(ua_pos, q_ua_par_rot.to_mat3().mul(ua_rest.to_mat3()));

                    let cur_dir = m_ua_ref.transform_vec(Vec3::UNIT_Y).normalized_or(Vec3::UNIT_Y);
                    let down_dir = up_world
                        .scale(-arm_spread_rad.cos())
                        .add(left_world.scale(sx * arm_spread_rad.sin()))
                        .normalized_or(Vec3::new(0.0, 0.0, -1.0));
                    let q_down = Quat::rotation_difference(cur_dir, down_dir);

                    let swing_ang = sign_opp * arm_swing_rad * (2.0 * PI * (t - 0.04)).cos();
                    let q_swing = Quat::from_axis_angle(right_world, swing_ang);
                    let yaw_in = -sx * 0.15 * swing_ang.max(0.0);
                    let q_ua_total = Quat::from_axis_angle(up_world, yaw_in).mul(q_swing).mul(q_down);
                    let m_ua_w = Mat4::from_loc_rot3(ua_pos, q_ua_total.to_mat3().mul(m_ua_ref.to_mat3()));
                    m_world_frame[ua_slot] = m_ua_w;
                    basis_out[ua_slot * n_frames + k] = m_ua_ref.inverse().mul(m_ua_w);

                    // Forearm
                    let fa_rest = rest_world[fa_slot];
                    let m_ua_delta = m_ua_w.mul(ua_rest.inverse());
                    let m_fa_cur = m_ua_delta.mul(fa_rest);
                    let ua_cur_dir = m_ua_w.transform_vec(Vec3::UNIT_Y).normalized_or(Vec3::UNIT_Y);
                    let fa_cur_dir = m_fa_cur.transform_vec(Vec3::UNIT_Y).normalized_or(Vec3::UNIT_Y);
                    let rest_elbow = ua_cur_dir.dot(fa_cur_dir).clamp(-1.0, 1.0).acos();
                    let fwd_factor = 0.5 + 0.5 * sign_opp * (2.0 * PI * (t - 0.09)).cos();
                    let elbow_ang = elbow_base_rad + elbow_dyn_rad * fwd_factor;
                    let extra_elbow = (elbow_ang - rest_elbow).max(-0.25);
                    let q_fa = Quat::from_axis_angle(right_world, extra_elbow).to_mat3();
                    let m_fa_w = Mat4::from_loc_rot3(m_fa_cur.translation(), q_fa.mul(m_fa_cur.to_mat3()));
                    m_world_frame[fa_slot] = m_fa_w;
                    basis_out[fa_slot * n_frames + k] = m_fa_cur.inverse().mul(m_fa_w);

                    // Hand FK
                    if has_bone[ha_slot] != 0 {
                        let ha_rest = rest_world[ha_slot];
                        let m_fa_delta = m_fa_w.mul(fa_rest.inverse());
                        let m_ha_cur = m_fa_delta.mul(ha_rest);
                        let wrist_follow = 0.08 * (2.0 * PI * (t - 0.12)).sin() * sign_opp;
                        let q_ha = Quat::from_axis_angle(right_world, wrist_follow).to_mat3();
                        let m_ha_w = Mat4::from_loc_rot3(m_ha_cur.translation(), q_ha.mul(m_ha_cur.to_mat3()));
                        m_world_frame[ha_slot] = m_ha_w;
                        basis_out[ha_slot * n_frames + k] = m_ha_cur.inverse().mul(m_ha_w);
                    }
                }
            }
        } else if arm_mode == 1 {
            // IK_SWING
            for (side_idx, (sign_opp, sx, hik_torso)) in [
                (-1.0, 1.0, hik_follows_torso_l),
                (1.0, -1.0, hik_follows_torso_r),
            ]
            .into_iter()
            .enumerate()
            {
                let hik_slot = 20 + side_idx;
                if has_bone[hik_slot] == 0 {
                    continue;
                }
                let h_rest = rest_world[hik_slot];
                let swing_y = sign_opp * 0.28 * arm_swing_mult * (2.0 * PI * (t - 0.04)).cos();
                let arc_z = 0.05 * (swing_y / (0.28 * arm_swing_mult).max(0.05)).powi(2);
                let hip_side_w = arm_world
                    .translation()
                    .add(Vec3::new(t_delta.x, t_delta.y, t_delta.z * 0.5))
                    .add(left_world.scale(0.24 * sx * (leg_len / 0.99)))
                    .add(up_world.scale(0.94 * leg_len + arc_z))
                    .add(fwd_world.scale(swing_y));
                let q_hand = Quat::from_axis_angle(right_world, 0.4 * sign_opp * arm_swing_rad * w2pi.cos());
                let m_hik = Mat4::from_loc_rot3(hip_side_w, q_hand.to_mat3().mul(h_rest.to_mat3()));
                let m_par = if hik_torso {
                    m_torso_cur.mul(m_torso_rest_inv.mul(h_rest))
                } else {
                    h_rest
                };
                basis_out[hik_slot * n_frames + k] = m_par.inverse().mul(m_hik);
            }
        }
    }

    let _ = rot_modes;
    (basis_out, tracked_world_out)
}
