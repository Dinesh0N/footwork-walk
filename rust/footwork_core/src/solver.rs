// SPDX-License-Identifier: GPL-3.0-or-later
//! Complete world-space zero-slide walk solver, stairs clearance, foot collision guard,
//! impact weight, multi-gait F-curve blending, and Look-At tracking.

use std::f64::consts::PI;

use crate::curve::CurveSampler;
use crate::gait_synth::GaitData;
use crate::math::{
    align_quat_up, interpolate_matrix, make_character_frame, quintic_ease, Mat3, Mat4, Quat, Vec3,
};
use crate::motion_plan::{build_motion_plan, PathEventSpec};
use crate::terrain::TerrainGrid;

#[derive(Clone, Copy)]
pub struct BoneSolveSpec {
    pub space_mode: i32, // 0=FOLLOWS_ARMATURE, 1=FOLLOWS_ROOT, 2=COMPLEX_DEPSGRAPH
    pub parent_offset: Mat4,
    pub rot_mode: u8,    // 0..=5 Euler, 6=QUAT, 7=AXIS_ANGLE
    pub out_base_ch: usize, // index into out_coords rows: 3 loc + (3|4 rot) + 3 scale
    pub is_foot: bool,
    pub foot_idx: usize,
    pub v_fwd_bone: Vec3,
    pub toe_reach: f64,
    pub heel_reach: f64,
}

#[derive(Clone, Copy)]
pub struct LookAtBoneSpec {
    pub up_local: Vec3,
    pub right_local: Vec3,
    pub yaw_w: f64,
    pub pitch_w: f64,
    pub rot_mode: u8,
    /// Optional existing unsolved channel_id; `u32::MAX` if bone has no F-curves in source
    pub existing_quat_channel_id: u32,
    pub existing_euler_channel_ids: [u32; 3],
    pub out_base_ch: usize,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct FootstepOverlayOut {
    pub pos: [f64; 3],
    pub fwd: [f64; 3],
    pub foot_idx: i32,
    pub frame_start: i32,
    pub frame_end: i32,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct MarkerOverlayOut {
    pub pos: [f64; 3],
    pub fwd: [f64; 3],
    pub marker_type: i32, // 0=PAUSE,1=SPEED,2=GAIT,3=FACING,4=TURN
}

#[allow(clippy::too_many_arguments)]
pub fn solve_walk(
    sampler: &CurveSampler,
    terrain: Option<&TerrainGrid>,
    gaits: &[&GaitData],
    events: &[PathEventSpec],
    arm_world: Mat4,
    bones: &[BoneSolveSpec],
    look_bones: &[LookAtBoneSpec],
    has_head_anticipation: bool,
    head_ant_spec: Option<LookAtBoneSpec>,
    frames: &[i32],
    fps: f64,
    stop_at_end: bool,
    fit_range_mode: bool,
    speed_vals: &[f64],
    facing_vals_deg: &[f64],
    look_target_pts: &[Vec3],
    look_infl_vals: &[f64],
    look_at_active: bool,
    look_at_max_angle_deg: f64,
    look_at_pitch: bool,
    start_offset: f64,
    end_offset: f64,
    settle_len: i32,
    brake_user: f64,
    ease_in: i32,
    delay: i32,
    turn_smoothing: f64,
    bank_into_turns: bool,
    bank_amount: f64,
    align_slope_pitch: bool,
    slope_lean_amount: f64,
    anti_overstretch: bool,
    head_look_into_turns: bool,
    foot_lock_strength: f64,
    preserve_foot_roll: bool,
    ground_mode: i32,
    terrain_foot_conform: f64,
    stair_mode: bool,
    step_clearance: f64,
    _foot_len: f64,
    body_height_smoothing: f64,
    turn_in_place: bool,
    turn_in_place_angle: f64,
    turn_in_place_speed: f64,
    lateral_offset: f64,
    phase_offset: f64,
    adaptive_slope_speed: f64,
    step_impact_weight: f64,
    prevent_foot_collision: bool,
    min_foot_separation: f64,
    ground_offset: f64,
    organic_variation: f64,
    variation_seed: u32,
    exact_depsgraph_bake: bool,
    head_h: f64,
    // Output buffers preallocated by caller:
    // unsolved_scalar_map: channel_id -> out_ch row index (from primary)
    unsolved_scalar_out_rows: &[usize],
    unsolved_quat_out_rows: &[usize],
    out_coords: &mut [f32],       // [n_out_channels * (2 * n_frames)]
    out_chan_active: &mut [u8],   // [n_out_channels]
    out_w_solved: &mut [f64],     // [n_tracked * n_frames * 16] (filled when exact_depsgraph_bake or always)
    out_dist: &mut [f64],         // [n_frames]
) -> (f64, Vec<FootstepOverlayOut>, Vec<MarkerOverlayOut>) {
    let n_frames = frames.len();
    let stride_f = 2 * n_frames;
    let primary = gaits[0];
    let n_g = gaits.len();
    let n_tracked = primary.n_tracked;
    let n_feet = primary.n_feet;
    let base_ground_z = sampler.points.first().map(|p| p.z).unwrap_or(0.0) + ground_offset;

    let plan = build_motion_plan(
        sampler,
        terrain,
        gaits,
        events,
        n_frames,
        fps,
        stop_at_end,
        fit_range_mode,
        speed_vals,
        facing_vals_deg,
        start_offset,
        end_offset,
        settle_len,
        brake_user,
        ease_in,
        delay,
        turn_smoothing,
        turn_in_place,
        turn_in_place_angle,
        turn_in_place_speed,
        phase_offset,
        adaptive_slope_speed,
        ground_mode,
        base_ground_z,
    );

    out_dist[..n_frames].copy_from_slice(&plan.dist);
    let lookahead = turn_smoothing * primary.wheelbase.max(0.4);
    let smooth_win = if stair_mode { body_height_smoothing } else { 0.0 };

    let project_ground = |p: Vec3, fallback_z: f64| -> (f64, Vec3) {
        if ground_mode == 2 {
            if let Some(tg) = terrain {
                if let Some((hz, hn)) = tg.raycast_down(p.x, p.y, p.z) {
                    return (hz + ground_offset, hn);
                }
            }
            return (sampler.nearest_curve_z(p.x, p.y) + ground_offset, Vec3::UNIT_Z);
        }
        if ground_mode == 1 {
            return (sampler.nearest_curve_z(p.x, p.y) + ground_offset, Vec3::UNIT_Z);
        }
        let _ = p;
        (fallback_z, Vec3::UNIT_Z)
    };

    let path_ground = |d_sample: f64, i_frame: usize| -> (f64, Vec3, Vec3, Vec3) {
        let cs_g = sampler.sample(d_sample, stop_at_end, lookahead);
        let mut t_xy = cs_g.tangent_xy;
        if let Some(h) = plan.heading[i_frame] {
            t_xy = Vec3::new(h.cos(), h.sin(), 0.0);
        }
        let right_xy = Vec3::new(t_xy.y, -t_xy.x, 0.0);
        let p = cs_g.position.add(right_xy.scale(lateral_offset));
        let (gz_g, gn_g) = project_ground(p, base_ground_z);
        (gz_g, gn_g, p, t_xy)
    };

    // 1. Character ground frames
    let mut f_char_list = Vec::with_capacity(n_frames);
    let mut char_ground_z = Vec::with_capacity(n_frames);
    let mut head_look_yaws = Vec::with_capacity(n_frames);
    let mut body_fwd_xy = Vec::with_capacity(n_frames);
    let mut body_right_xy = Vec::with_capacity(n_frames);
    let mut prev_tan_xy: Option<Vec3> = None;

    for i in 0..n_frames {
        let cs = sampler.sample(plan.dist[i], stop_at_end, lookahead);
        let mut tan_xy = cs.tangent_xy;
        if let Some(h) = plan.heading[i] {
            tan_xy = Vec3::new(h.cos(), h.sin(), 0.0);
        }
        if let Some(pt) = prev_tan_xy {
            if tan_xy.length_sq() < 1e-8 {
                tan_xy = pt;
            }
        }
        prev_tan_xy = Some(tan_xy);
        let right_xy = Vec3::new(tan_xy.y, -tan_xy.x, 0.0);
        let pos_lane = cs.position.add(right_xy.scale(lateral_offset));
        let (mut gz, _gnorm) = project_ground(pos_lane, base_ground_z);
        if smooth_win > 1e-4 {
            let mut sum_z = gz;
            for k in [-2.0, -1.0, 1.0, 2.0] {
                sum_z += path_ground(plan.dist[i] + k * 0.25 * smooth_win, i).0;
            }
            gz = sum_z / 5.0;
        }
        let origin = Vec3::new(pos_lane.x, pos_lane.y, gz);

        let mut bank_rad = 0.0;
        if bank_into_turns && plan.stand_w[i] < 1.0 {
            bank_rad = (-cs.curvature * bank_amount * (1.0 - plan.stand_w[i]) * plan.stride_f[i])
                .clamp(-0.45, 0.45);
        }

        let mut slope_pitch = 0.0;
        if (align_slope_pitch || slope_lean_amount.abs() > 1e-4) && ground_mode != 0 {
            let mut raw_slope = 0.0;
            let mut has_slope = false;
            if ground_mode == 2 && terrain.is_some() && sampler.total_length > 0.2 {
                let ds = 0.30;
                let s0 = if sampler.cyclic { plan.dist[i] - ds } else { (plan.dist[i] - ds).max(0.0) };
                let s1 = if sampler.cyclic { plan.dist[i] + ds } else { (plan.dist[i] + ds).min(sampler.total_length) };
                let span_s = (s1 - s0).abs();
                if span_s > 0.05 {
                    let z0 = path_ground(s0, i).0;
                    let z1 = path_ground(s1, i).0;
                    raw_slope = (z1 - z0).atan2(span_s);
                    has_slope = true;
                }
            } else if cs.tangent_3d.length_sq() > 1e-8 {
                let horiz = cs.tangent_3d.x.hypot(cs.tangent_3d.y);
                if horiz > 1e-4 {
                    raw_slope = cs.tangent_3d.z.atan2(horiz);
                    has_slope = true;
                }
            }
            if has_slope {
                if align_slope_pitch {
                    slope_pitch += raw_slope * 0.65;
                }
                if slope_lean_amount.abs() > 1e-4 {
                    slope_pitch -= raw_slope * 0.35 * slope_lean_amount;
                }
                slope_pitch = slope_pitch.clamp(-0.45, 0.45);
            }
        }

        let mut yaw_ahead = 0.0;
        if head_look_into_turns && plan.stand_w[i] < 1.0 {
            let cs_a = sampler.sample(plan.dist[i] + 0.9, stop_at_end, lookahead);
            let ax = cs_a.tangent_xy.x;
            let ay = cs_a.tangent_xy.y;
            let cross_z = tan_xy.x * ay - tan_xy.y * ax;
            let dot_xy = (tan_xy.x * ax + tan_xy.y * ay).clamp(-1.0, 1.0);
            yaw_ahead = cross_z.atan2(dot_xy).clamp(-0.35, 0.35) * (1.0 - plan.stand_w[i]);
        }
        head_look_yaws.push(yaw_ahead);

        let fcm = make_character_frame(origin, tan_xy, bank_rad, slope_pitch);
        f_char_list.push(fcm);
        char_ground_z.push(gz);

        let fy = plan.facing[i];
        let bf = if fy.abs() > 1e-6 {
            Quat::from_axis_angle(Vec3::UNIT_Z, fy).rotate_vec(tan_xy)
        } else {
            tan_xy
        }
        .normalized_or(Vec3::new(0.0, -1.0, 0.0));
        body_fwd_xy.push(bf);
        body_right_xy.push(Vec3::new(bf.y, -bf.x, 0.0).normalized_or(Vec3::new(-1.0, 0.0, 0.0)));
    }

    // 2. Evaluate unpinned transforms
    let mut w_solved = vec![Mat4::IDENTITY; n_tracked * n_frames];
    let mut w_unpinned = vec![Mat4::IDENTITY; n_tracked * n_frames];
    let mut l_char_rot = vec![Quat::IDENTITY; n_feet * n_frames];

    for i in 0..n_frames {
        let fc = f_char_list[i];
        let sw = plan.stand_w[i];
        let ph = plan.phase[i];
        let sf = plan.stride_f[i];
        let fy = plan.facing[i];
        let wts = &plan.gait_w[i * n_g..(i + 1) * n_g];
        let has_fy = fy.abs() > 1e-6;
        let rz_q = if has_fy { Quat::from_axis_angle(Vec3::UNIT_Z, fy) } else { Quat::IDENTITY };

        for b in 0..n_tracked {
            let mut l_mat = if n_g == 1 {
                primary.sample_l_char(b, ph)
            } else {
                let mut acc_m: Option<Mat4> = None;
                let mut acc_w = 0.0;
                for g_i in 0..n_g {
                    let wg = wts[g_i];
                    if wg <= 1e-6 {
                        continue;
                    }
                    let m = gaits[g_i].sample_l_char(b, ph);
                    if let Some(prev_m) = acc_m {
                        acc_w += wg;
                        acc_m = Some(interpolate_matrix(prev_m, m, wg / acc_w));
                    } else {
                        acc_m = Some(m);
                        acc_w = wg;
                    }
                }
                acc_m.unwrap_or_else(|| primary.sample_l_char(b, ph))
            };

            if sw > 1e-5 {
                l_mat = interpolate_matrix(l_mat, primary.l_stand[b], sw);
            }
            if sf < 0.9999 || has_fy {
                let y_static = primary.l_stand[b].translation().y;
                let (mut loc, mut rot, scl) = l_mat.decompose();
                let y_dyn = (loc.y - y_static) * sf;
                if has_fy {
                    loc = rz_q
                        .rotate_vec(Vec3::new(loc.x, y_static, loc.z))
                        .add(Vec3::new(0.0, y_dyn, 0.0));
                    rot = rz_q.mul(rot).normalized();
                } else {
                    loc = Vec3::new(loc.x, y_static + y_dyn, loc.z);
                }
                l_mat = Mat4::from_loc_rot_scale(loc, rot, scl);
            }
            if b >= 1 && b <= n_feet {
                let (_, rq, _) = l_mat.decompose();
                l_char_rot[(b - 1) * n_frames + i] = rq.normalized();
            }
            let w_m = fc.mul(l_mat);
            w_unpinned[b * n_frames + i] = w_m;
            w_solved[b * n_frames + i] = w_m;
        }
    }

    // 3. Per-foot zero-slide stance pinning & swing clearance
    let fl_str = foot_lock_strength.clamp(0.0, 1.0);
    let mut max_raw_slide_mm = 0.0f64;
    let mut footsteps_overlay: Vec<FootstepOverlayOut> = Vec::new();
    let mut all_foot_runs: Vec<Vec<(usize, usize)>> = Vec::with_capacity(n_feet);
    let mut all_pl_flags: Vec<bool> = vec![false; n_feet * n_frames];
    let foot_side_signs: Vec<f64> = (0..n_feet)
        .map(|fi| if primary.l_stand[1 + fi].translation().x >= 0.0 { 1.0 } else { -1.0 })
        .collect();
    let has_opp_pair: Vec<bool> = (0..n_feet)
        .map(|fi| {
            let xi = primary.l_stand[1 + fi].translation().x;
            (0..n_feet).any(|o| o != fi && xi * primary.l_stand[1 + o].translation().x < -1e-6)
        })
        .collect();

    for f_i in 0..n_feet {
        let b_idx = 1 + f_i;
        let bspec = &bones[b_idx];
        let z_clear = primary.z_clearance[f_i];

        let mut pl_flags = vec![false; n_frames];
        for i in 0..n_frames {
            let planted = if plan.stand_w[i] >= 0.85 {
                true
            } else {
                let dom_g = gaits[plan.dominant[i]];
                dom_g.sample_planted(f_i, plan.phase[i])
            };
            pl_flags[i] = planted;
            all_pl_flags[f_i * n_frames + i] = planted;
        }

        let mut runs: Vec<(usize, usize)> = Vec::new();
        let mut ii = 0usize;
        while ii < n_frames {
            if !pl_flags[ii] {
                ii += 1;
                continue;
            }
            let st = ii;
            while ii + 1 < n_frames && pl_flags[ii + 1] {
                ii += 1;
            }
            runs.push((st, ii));
            ii += 1;
        }
        all_foot_runs.push(runs.clone());

        let unp_base = b_idx * n_frames;
        let mut unpinned_pos = Vec::with_capacity(n_frames);
        let mut unpinned_rot = Vec::with_capacity(n_frames);
        let mut unpinned_scl = Vec::with_capacity(n_frames);
        for i in 0..n_frames {
            let (p, q, s) = w_unpinned[unp_base + i].decompose();
            unpinned_pos.push(p);
            unpinned_rot.push(q.normalized());
            unpinned_scl.push(s);
        }
        let mut target_pos = unpinned_pos.clone();
        let mut target_rot = unpinned_rot.clone();

        if fl_str > 1e-4 && !runs.is_empty() {
            for (run_idx, &(i_in, i_out)) in runs.iter().enumerate() {
                let i_anc = if i_in == 0 { 0 } else { (i_in + i_out) / 2 };
                let mut p_anc = unpinned_pos[i_anc];
                let mut org_yaw_rad = 0.0;
                if organic_variation > 1e-4 && plan.stand_w[i_anc] < 0.75 {
                    let splitmix = |mut z: u64| -> f64 {
                        z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
                        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                        z ^= z >> 31;
                        ((z >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0
                    };
                    let base_h = (variation_seed as u64)
                        .wrapping_mul(0xD6E8_FEB8_6659_FD93)
                        ^ ((f_i as u64).wrapping_mul(0x9E37_79B1_85EB_CA87))
                        ^ ((run_idx as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F));
                    let r_fwd = splitmix(base_h) * 0.038 * primary.leg_reach * organic_variation;
                    let r_lat = splitmix(base_h.wrapping_add(1)) * 0.025 * primary.leg_reach * organic_variation;
                    org_yaw_rad = splitmix(base_h.wrapping_add(2)) * 4.5f64.to_radians() * organic_variation;
                    let fwd_a = body_fwd_xy[i_anc];
                    let right_a = body_right_xy[i_anc];
                    p_anc.x += fwd_a.x * r_fwd + right_a.x * r_lat;
                    p_anc.y += fwd_a.y * r_fwd + right_a.y * r_lat;
                }
                if prevent_foot_collision && n_feet >= 2 && min_foot_separation > 1e-4 && has_opp_pair[f_i] {
                    let origin_anc = f_char_list[i_anc].translation();
                    let r_out = body_right_xy[i_anc].scale(foot_side_signs[f_i]);
                    let lat_out = (p_anc.x - origin_anc.x) * r_out.x + (p_anc.y - origin_anc.y) * r_out.y;
                    let min_half = 0.5 * min_foot_separation;
                    if lat_out < min_half {
                        let need_lat = min_half - lat_out;
                        p_anc.x += r_out.x * need_lat;
                        p_anc.y += r_out.y * need_lat;
                    }
                }
                let (mut gz, mut gnorm) = project_ground(p_anc, char_ground_z[i_anc]);

                if stair_mode {
                    let sample_offs = [
                        -bspec.heel_reach,
                        -0.5 * bspec.heel_reach,
                        0.0,
                        0.35 * bspec.toe_reach,
                        0.7 * bspec.toe_reach,
                        bspec.toe_reach,
                    ];
                    let fwd_f = body_fwd_xy[i_anc];
                    let mut z_s = [0.0f64; 6];
                    let mut gz_max = f64::NEG_INFINITY;
                    let mut gz_min = f64::INFINITY;
                    for (si, &off) in sample_offs.iter().enumerate() {
                        let (zval, _) = project_ground(p_anc.add(fwd_f.scale(off)), char_ground_z[i_anc]);
                        z_s[si] = zval;
                        gz_max = gz_max.max(zval);
                        gz_min = gz_min.min(zval);
                    }
                    if gz_max > gz + 0.015 {
                        let first_off = sample_offs
                            .iter()
                            .zip(z_s.iter())
                            .find(|(_, &zv)| zv >= gz_max - 0.005)
                            .map(|(&o, _)| o)
                            .unwrap_or(0.0);
                        if first_off > 0.0 {
                            let p_cand = p_anc.add(fwd_f.scale(first_off + 0.03));
                            let (z_cand_ank, n_cand) = project_ground(p_cand, char_ground_z[i_anc]);
                            let (z_cand_toe, _) = project_ground(p_cand.add(fwd_f.scale(bspec.toe_reach)), char_ground_z[i_anc]);
                            if (z_cand_ank - gz_max).abs() < 0.015 && z_cand_toe <= gz_max + 0.015 {
                                p_anc = p_cand;
                                gz = z_cand_ank;
                                gnorm = n_cand;
                            } else {
                                gz = gz_max;
                            }
                        } else {
                            gz = gz_max;
                        }
                    } else if gz_max > gz_min + 0.015 {
                        gz = gz_max;
                    }
                }

                let p_lock = Vec3::new(p_anc.x, p_anc.y, gz + z_clear);
                let q_anc = if org_yaw_rad.abs() > 1e-6 {
                    Quat::from_axis_angle(Vec3::UNIT_Z, org_yaw_rad)
                        .mul(unpinned_rot[i_anc])
                        .normalized()
                } else {
                    unpinned_rot[i_anc]
                };
                let q_lock_base = if ground_mode == 2 {
                    align_quat_up(q_anc, gnorm, terrain_foot_conform)
                } else {
                    q_anc
                };

                for i in i_in..=i_out {
                    let drift_m = (unpinned_pos[i].x - p_lock.x).hypot(unpinned_pos[i].y - p_lock.y);
                    max_raw_slide_mm = max_raw_slide_mm.max(drift_m * 1000.0);
                    target_pos[i] = unpinned_pos[i].lerp(p_lock, fl_str);
                    if preserve_foot_roll {
                        let q_delta = l_char_rot[f_i * n_frames + i_anc]
                            .conj()
                            .mul(l_char_rot[f_i * n_frames + i]);
                        let q_rolled = q_lock_base.mul(q_delta).normalized();
                        target_rot[i] = unpinned_rot[i].slerp(q_rolled, fl_str);
                    } else {
                        target_rot[i] = unpinned_rot[i].slerp(q_lock_base, fl_str);
                    }
                }

                let pos_ground = Vec3::new(p_lock.x, p_lock.y, p_lock.z - z_clear);
                let fstep = body_fwd_xy[i_anc];
                footsteps_overlay.push(FootstepOverlayOut {
                    pos: [pos_ground.x, pos_ground.y, pos_ground.z],
                    fwd: [fstep.x, fstep.y, 0.0],
                    foot_idx: f_i as i32,
                    frame_start: frames[i_in],
                    frame_end: frames[i_out],
                });
            }

            // Swing gaps
            for r_idx in 0..runs.len().saturating_sub(1) {
                let (_, i_out) = runs[r_idx];
                let (i_next, _) = runs[r_idx + 1];
                let gap = i_next - i_out;
                if gap <= 1 {
                    continue;
                }
                let dp_out = target_pos[i_out].sub(unpinned_pos[i_out]);
                let dp_in = target_pos[i_next].sub(unpinned_pos[i_next]);
                let dq_out = target_rot[i_out].mul(unpinned_rot[i_out].conj()).normalized();
                let mut dq_in = target_rot[i_next].mul(unpinned_rot[i_next].conj()).normalized();
                if dq_out.dot(dq_in) < 0.0 {
                    dq_in = dq_in.neg();
                }

                for i in (i_out + 1)..i_next {
                    let s = ((i - i_out) as f64) / (gap as f64);
                    let alpha = quintic_ease(s);
                    let mut p_blend = unpinned_pos[i].add(dp_out.lerp(dp_in, alpha));
                    let dq = dq_out.slerp(dq_in, alpha);
                    let q_sw = dq.mul(unpinned_rot[i]).normalized();

                    let dom_g = gaits[plan.dominant[i]];
                    let src_lift = dom_g.sample_lift(f_i, plan.phase[i]);

                    if stair_mode {
                        let step_up_dz = (target_pos[i_next].z - target_pos[i_out].z).max(0.0);
                        let sin_s = (PI * s).sin();
                        if step_up_dz > 0.01 {
                            let early_alpha = 1.0 - (1.0 - s).powf(2.4);
                            p_blend.z += (early_alpha - alpha).max(0.0) * step_up_dz + step_clearance * sin_s;
                        }
                        let fwd_tilted = q_sw.rotate_vec(bspec.v_fwd_bone);
                        let fwd_xy = body_fwd_xy[i];
                        let arc_clear = step_clearance * sin_s;
                        let tilt_ramp = (3.5 * sin_s).min(1.0);
                        for off_m in [-bspec.heel_reach, 0.0, 0.5 * bspec.toe_reach, bspec.toe_reach] {
                            let p_pt = p_blend.add(fwd_xy.scale(off_m));
                            let (gz_pt, _) = project_ground(p_pt, char_ground_z[i]);
                            let tilt_drop = (-fwd_tilted.z * off_m).max(0.0) * tilt_ramp;
                            let lift_term = (if off_m.abs() < 1e-4 { 0.85 } else { 0.25 }) * src_lift + arc_clear;
                            let req_z = gz_pt + z_clear + tilt_drop + lift_term;
                            if p_blend.z < req_z {
                                p_blend.z = req_z;
                            }
                        }
                    } else if ground_mode == 1 || ground_mode == 2 {
                        let (gz_sw, _) = project_ground(p_blend, char_ground_z[i]);
                        let min_sw_z = gz_sw + z_clear + 0.9 * src_lift;
                        if p_blend.z < min_sw_z {
                            p_blend.z = min_sw_z;
                        }
                    }

                    target_pos[i] = p_blend;
                    target_rot[i] = q_sw;
                }
            }

            // Leading swing before first stance
            let first_in = runs[0].0;
            if first_in > 0 {
                let dp_in = target_pos[first_in].sub(unpinned_pos[first_in]);
                let mut dq_in = target_rot[first_in].mul(unpinned_rot[first_in].conj()).normalized();
                let id_q = Quat::IDENTITY;
                if id_q.dot(dq_in) < 0.0 {
                    dq_in = dq_in.neg();
                }
                for i in 0..first_in {
                    let alpha = quintic_ease((i as f64) / (first_in.max(1) as f64));
                    target_pos[i] = unpinned_pos[i].add(dp_in.scale(alpha));
                    target_rot[i] = id_q.slerp(dq_in, alpha).mul(unpinned_rot[i]).normalized();
                }
            }

            // Trailing swing after last stance
            let last_out = runs[runs.len() - 1].1;
            if last_out + 1 < n_frames {
                let dp_out = target_pos[last_out].sub(unpinned_pos[last_out]);
                let mut dq_out = target_rot[last_out].mul(unpinned_rot[last_out].conj()).normalized();
                let id_q = Quat::IDENTITY;
                if dq_out.dot(id_q) < 0.0 {
                    dq_out = dq_out.neg();
                }
                let span = (n_frames - 1 - last_out).max(1) as f64;
                for i in (last_out + 1)..n_frames {
                    let alpha = quintic_ease(((i - last_out) as f64) / span);
                    target_pos[i] = unpinned_pos[i].add(dp_out.scale(1.0 - alpha));
                    target_rot[i] = dq_out.slerp(id_q, alpha).mul(unpinned_rot[i]).normalized();
                }
            }
        }

        for i in 0..n_frames {
            w_solved[unp_base + i] = Mat4::from_loc_rot_scale(target_pos[i], target_rot[i], unpinned_scl[i]);
        }
    }

    // 3b. Foot-to-Foot Crossover Collision Guard (only shifts SWING frames laterally, 0.0mm stance drift!)
    if prevent_foot_collision && n_feet >= 2 && min_foot_separation > 1e-4 {
        for f_i in 0..n_feet {
            let b_idx = 1 + f_i;
            for i in 0..n_frames {
                if all_pl_flags[f_i * n_frames + i] {
                    continue;
                }
                let mut p_sw = w_solved[b_idx * n_frames + i].translation();
                let r_out = body_right_xy[i].scale(foot_side_signs[f_i]);
                for other_f in 0..n_feet {
                    if other_f == f_i {
                        continue;
                    }
                    if foot_side_signs[f_i] * foot_side_signs[other_f] > 0.0
                        && (primary.l_stand[1 + f_i].translation().y - primary.l_stand[1 + other_f].translation().y).abs() > 0.25
                    {
                        continue;
                    }
                    let p_other = w_solved[(1 + other_f) * n_frames + i].translation();
                    let dx = p_sw.x - p_other.x;
                    let dy = p_sw.y - p_other.y;
                    let d_xy = dx.hypot(dy);
                    if d_xy < min_foot_separation {
                        let b = dx * r_out.x + dy * r_out.y;
                        let c = d_xy * d_xy - min_foot_separation * min_foot_separation;
                        let t = (-b + (b * b - c).max(0.0).sqrt()).max(0.0);
                        p_sw.x += r_out.x * t;
                        p_sw.y += r_out.y * t;
                    }
                }
                w_solved[b_idx * n_frames + i] = w_solved[b_idx * n_frames + i].with_translation(p_sw);
            }
        }
    }

    // 4. Step-Impact Pelvis Weight Cushion + Anti-Overstretch Root Drop
    let mut step_drops = vec![0.0f64; n_frames];
    if step_impact_weight > 1e-4 && primary.leg_reach > 0.1 {
        let max_imp = 0.032 * primary.leg_reach * step_impact_weight;
        let dur_frames = (0.28 * fps).max(3.0);
        for runs in &all_foot_runs {
            for &(i_in, _i_out) in runs {
                if i_in == 0 {
                    continue;
                }
                let end_k = (i_in + dur_frames.ceil() as usize).min(n_frames);
                for i in i_in..end_k {
                    let dt_s = ((i - i_in) as f64) / fps.max(1.0);
                    let tau = dt_s / 0.075;
                    let fade = 1.0 - quintic_ease(((i - i_in) as f64) / dur_frames);
                    let d = max_imp * tau * (1.0 - tau).exp() * fade * (1.0 - plan.stand_w[i]) * plan.stride_f[i];
                    step_drops[i] = step_drops[i].max(d);
                }
            }
        }
    }

    if anti_overstretch && primary.leg_reach > 0.1 {
        let max_drop = (if stair_mode { 0.28 } else { 0.15 }) * primary.leg_reach;
        for i in 0..n_frames {
            let mut drop = step_drops[i];
            let root_p = w_solved[i].translation().sub(Vec3::new(0.0, 0.0, drop));
            let mut worst_excess = 0.0f64;
            for f_i in 0..n_feet {
                let d_leg = root_p.sub(w_solved[(1 + f_i) * n_frames + i].translation()).length();
                if d_leg > primary.leg_reach {
                    worst_excess = worst_excess.max(d_leg - primary.leg_reach);
                }
            }
            if worst_excess > 1e-4 {
                drop += (worst_excess * 1.15).min(max_drop);
            }
            if drop > 1e-5 {
                let rp = w_solved[i].translation();
                w_solved[i] = w_solved[i].with_translation(Vec3::new(rp.x, rp.y, rp.z - drop));
                for sb in (1 + n_feet)..n_tracked {
                    let sp = w_solved[sb * n_frames + i].translation();
                    w_solved[sb * n_frames + i] =
                        w_solved[sb * n_frames + i].with_translation(Vec3::new(sp.x, sp.y, sp.z - drop));
                }
            }
        }
    } else if step_impact_weight > 1e-4 {
        for i in 0..n_frames {
            let drop = step_drops[i];
            if drop > 1e-5 {
                let rp = w_solved[i].translation();
                w_solved[i] = w_solved[i].with_translation(Vec3::new(rp.x, rp.y, rp.z - drop));
                for sb in (1 + n_feet)..n_tracked {
                    let sp = w_solved[sb * n_frames + i].translation();
                    w_solved[sb * n_frames + i] =
                        w_solved[sb * n_frames + i].with_translation(Vec3::new(sp.x, sp.y, sp.z - drop));
                }
            }
        }
    }

    // 5. Export w_solved matrices only for depsgraph bake; convert basis straight into out_coords
    let need_dg_bake = exact_depsgraph_bake || bones.iter().any(|b| b.space_mode == 2);
    if need_dg_bake && out_w_solved.len() >= n_tracked * n_frames * 16 {
        for b in 0..n_tracked {
            for i in 0..n_frames {
                let off = (b * n_frames + i) * 16;
                out_w_solved[off..off + 16].copy_from_slice(&w_solved[b * n_frames + i].d);
            }
        }
    }

    if !need_dg_bake && !bones.is_empty() {
        let arm_inv = arm_world.inverse();
        let root_c_inv = bones[0].parent_offset.inverse();
        let mut basis_root = vec![Mat4::IDENTITY; n_frames];
        let mut arm_root_seq = vec![Mat4::IDENTITY; n_frames];
        for i in 0..n_frames {
            let m_arm = arm_inv.mul(w_solved[i]);
            arm_root_seq[i] = m_arm;
            basis_root[i] = root_c_inv.mul(m_arm);
        }
        write_bone_basis_to_f32(&bones[0], &basis_root, frames, out_coords, out_chan_active);

        let mut basis_b = vec![Mat4::IDENTITY; n_frames];
        for b in 1..n_tracked {
            let bspec = &bones[b];
            for i in 0..n_frames {
                let m_arm = arm_inv.mul(w_solved[b * n_frames + i]);
                basis_b[i] = if bspec.space_mode == 0 {
                    bspec.parent_offset.inverse().mul(m_arm)
                } else {
                    arm_root_seq[i].mul(bspec.parent_offset).inverse().mul(m_arm)
                };
            }
            write_bone_basis_to_f32(bspec, &basis_b, frames, out_coords, out_chan_active);
        }
    }

    // 6. Multi-gait Unsolved F-curves (blended, settled, and written into out_coords)
    let mut scalar_buf = vec![0.0f64; n_frames];
    let mut acc_w = vec![0.0f64; n_frames];
    for (s_idx, sc) in primary.unsolved_scalars.iter().enumerate() {
        let out_row = unsolved_scalar_out_rows[s_idx];
        for i in 0..n_frames {
            scalar_buf[i] = sample_unsolved_scalar(sc, plan.phase[i], plan.stand_w[i]);
            acc_w[i] = plan.gait_w[i * n_g];
        }
        if n_g > 1 {
            for g_i in 1..n_g {
                if let Some(other) = gaits[g_i].unsolved_scalars.iter().find(|c| c.channel_id == sc.channel_id) {
                    for i in 0..n_frames {
                        let w = plan.gait_w[i * n_g + g_i];
                        if w <= 1e-6 {
                            continue;
                        }
                        let g_val = sample_unsolved_scalar(other, plan.phase[i], plan.stand_w[i]);
                        if sc.is_custom_prop {
                            if plan.dominant[i] == g_i {
                                scalar_buf[i] = g_val;
                            }
                        } else {
                            let alpha = w / (acc_w[i] + w).max(1e-9);
                            scalar_buf[i] = scalar_buf[i] * (1.0 - alpha) + g_val * alpha;
                        }
                        acc_w[i] += w;
                    }
                }
            }
        }
        out_chan_active[out_row] = 1;
        let row = &mut out_coords[out_row * stride_f..(out_row + 1) * stride_f];
        for i in 0..n_frames {
            row[i * 2] = frames[i] as f32;
            row[i * 2 + 1] = scalar_buf[i] as f32;
        }
    }

    let mut quat_buf = vec![Quat::IDENTITY; n_frames];
    let mut vec4_acc = vec![[0.0f64; 4]; n_frames];
    for (q_idx, qc) in primary.unsolved_quats.iter().enumerate() {
        let out_row_base = unsolved_quat_out_rows[q_idx];
        for i in 0..n_frames {
            let q0 = sample_unsolved_quat(qc, plan.phase[i], plan.stand_w[i]);
            quat_buf[i] = q0;
            vec4_acc[i] = [q0.w, q0.x, q0.y, q0.z];
            acc_w[i] = plan.gait_w[i * n_g];
        }
        if n_g > 1 {
            for g_i in 1..n_g {
                if let Some(other) = gaits[g_i].unsolved_quats.iter().find(|c| c.channel_id == qc.channel_id) {
                    for i in 0..n_frames {
                        let w = plan.gait_w[i * n_g + g_i];
                        if w <= 1e-6 {
                            continue;
                        }
                        let mut qg = sample_unsolved_quat(other, plan.phase[i], plan.stand_w[i]);
                        let cur_v = vec4_acc[i];
                        let dot = cur_v[0] * qg.w + cur_v[1] * qg.x + cur_v[2] * qg.y + cur_v[3] * qg.z;
                        if dot < 0.0 {
                            qg = qg.neg();
                        }
                        let alpha = w / (acc_w[i] + w).max(1e-9);
                        vec4_acc[i] = [
                            cur_v[0] * (1.0 - alpha) + qg.w * alpha,
                            cur_v[1] * (1.0 - alpha) + qg.x * alpha,
                            cur_v[2] * (1.0 - alpha) + qg.y * alpha,
                            cur_v[3] * (1.0 - alpha) + qg.z * alpha,
                        ];
                        acc_w[i] += w;
                    }
                }
            }
            for i in 0..n_frames {
                let v = vec4_acc[i];
                quat_buf[i] = Quat::new(v[0], v[1], v[2], v[3]).normalized();
            }
        }
        write_quat_seq_to_f32(&quat_buf, frames, out_row_base, out_coords, out_chan_active);
    }

    // 7. Look-At OR Head Turn Anticipation overlaid cleanly in out_coords
    if look_at_active && !look_bones.is_empty() && look_target_pts.len() == n_frames {
        apply_look_at(
            n_frames,
            frames,
            &f_char_list,
            &plan.facing,
            look_target_pts,
            look_infl_vals,
            look_at_max_angle_deg,
            look_at_pitch,
            head_h,
            look_bones,
            out_coords,
            out_chan_active,
        );
    } else if has_head_anticipation && head_look_into_turns {
        if let Some(ref spec) = head_ant_spec {
            let max_y = head_look_yaws.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
            if max_y > 1e-3 {
                apply_head_turn_anticipation(n_frames, frames, &head_look_yaws, spec, out_coords, out_chan_active);
            }
        }
    }

    // 8. Markers
    let mut markers_out = Vec::with_capacity(plan.markers.len() + plan.corners.len());
    for &(m_type, d_m) in &plan.markers {
        let (gz_m, _, p_m, t_m) = path_ground(d_m, 0);
        markers_out.push(MarkerOverlayOut {
            pos: [p_m.x, p_m.y, gz_m],
            fwd: [t_m.x, t_m.y, 0.0],
            marker_type: m_type,
        });
    }
    for c in &plan.corners {
        let (gz_m, _, p_m, t_m) = path_ground(c.distance, 0);
        markers_out.push(MarkerOverlayOut {
            pos: [p_m.x, p_m.y, gz_m],
            fwd: [t_m.x, t_m.y, 0.0],
            marker_type: 4, // TURN
        });
    }

    (max_raw_slide_mm, footsteps_overlay, markers_out)
}

#[inline]
fn sample_unsolved_scalar(sc: &crate::gait_synth::UnsolvedScalarCurve, phase: f64, stand_w: f64) -> f64 {
    let n = sc.samples.len();
    if n == 0 {
        return 0.0;
    }
    if n == 1 {
        return sc.samples[0];
    }
    let u = phase.rem_euclid(1.0) * ((n - 1) as f64);
    let i0 = (u.floor() as usize).min(n - 1);
    let i1 = (i0 + 1).min(n - 1);
    let frac = u - (i0 as f64);
    let mut val = if sc.is_custom_prop {
        sc.samples[(u.round() as usize).min(n - 1)]
    } else {
        sc.samples[i0] * (1.0 - frac) + sc.samples[i1] * frac
    };
    if !sc.is_custom_prop && stand_w > 1e-5 {
        let neut = if sc.is_rocker {
            if sc.is_scale { 1.0 } else { 0.0 }
        } else {
            sc.neutral
        };
        val = val * (1.0 - stand_w) + neut * stand_w;
    }
    val
}

#[inline]
fn sample_unsolved_quat(qc: &crate::gait_synth::UnsolvedQuatCurve, phase: f64, stand_w: f64) -> Quat {
    let n = qc.samples.len();
    if n == 0 {
        return Quat::IDENTITY;
    }
    let mut q = if n == 1 {
        qc.samples[0]
    } else {
        let u = phase.rem_euclid(1.0) * ((n - 1) as f64);
        let i0 = (u.floor() as usize).min(n - 1);
        let i1 = (i0 + 1).min(n - 1);
        let frac = u - (i0 as f64);
        qc.samples[i0].slerp(qc.samples[i1], frac)
    };
    if stand_w > 1e-5 {
        let nq = if qc.is_rocker { Quat::IDENTITY } else { qc.neutral };
        q = q.slerp(nq, stand_w);
    }
    q
}

fn write_quat_seq_to_f32(
    quats: &[Quat],
    frames: &[i32],
    out_row_base: usize,
    out_coords: &mut [f32],
    out_chan_active: &mut [u8],
) {
    let n = frames.len();
    let stride_f = 2 * n;
    let mut prev_q: Option<Quat> = None;
    for k in 0..4 {
        out_chan_active[out_row_base + k] = 1;
    }
    for i in 0..n {
        let mut q = quats[i].normalized();
        if let Some(pq) = prev_q {
            if pq.dot(q) < 0.0 {
                q = q.neg();
            }
        }
        prev_q = Some(q);
        let f32_t = frames[i] as f32;
        let comps = [q.w, q.x, q.y, q.z];
        for (k, &c) in comps.iter().enumerate() {
            let r = (out_row_base + k) * stride_f + i * 2;
            out_coords[r] = f32_t;
            out_coords[r + 1] = c as f32;
        }
    }
}

fn write_bone_basis_to_f32(
    bspec: &BoneSolveSpec,
    mats: &[Mat4],
    frames: &[i32],
    out_coords: &mut [f32],
    out_chan_active: &mut [u8],
) {
    let n = frames.len();
    let stride_f = 2 * n;
    let base = bspec.out_base_ch;
    let rot_cnt = if bspec.rot_mode == 6 || bspec.rot_mode == 7 { 4 } else { 3 };
    let scl_base = base + 3 + rot_cnt;

    for k in 0..(3 + rot_cnt) {
        out_chan_active[base + k] = 1;
    }

    let mut prev_q: Option<Quat> = None;
    let mut prev_e: Option<[f64; 3]> = None;
    let mut prev_ax: Option<Vec3> = None;
    let mut scale_deviates = false;

    for i in 0..n {
        let (loc, rot, scl) = mats[i].decompose();
        if (scl.x - 1.0).abs() > 1e-4 || (scl.y - 1.0).abs() > 1e-4 || (scl.z - 1.0).abs() > 1e-4 {
            scale_deviates = true;
        }
        let f32_t = frames[i] as f32;
        let lv = [loc.x, loc.y, loc.z];
        for (k, &val) in lv.iter().enumerate() {
            let idx = (base + k) * stride_f + i * 2;
            out_coords[idx] = f32_t;
            out_coords[idx + 1] = val as f32;
        }

        let rbase = base + 3;
        if bspec.rot_mode == 6 {
            let mut q = rot.normalized();
            if let Some(pq) = prev_q {
                if pq.dot(q) < 0.0 {
                    q = q.neg();
                }
            }
            prev_q = Some(q);
            for (k, &val) in [q.w, q.x, q.y, q.z].iter().enumerate() {
                let idx = (rbase + k) * stride_f + i * 2;
                out_coords[idx] = f32_t;
                out_coords[idx + 1] = val as f32;
            }
        } else if bspec.rot_mode == 7 {
            let (mut ax, mut ang) = rot.to_axis_angle();
            if let Some(pax) = prev_ax {
                if pax.dot(ax) < 0.0 {
                    ax = ax.scale(-1.0);
                    ang = -ang;
                }
            }
            prev_ax = Some(ax);
            for (k, &val) in [ang, ax.x, ax.y, ax.z].iter().enumerate() {
                let idx = (rbase + k) * stride_f + i * 2;
                out_coords[idx] = f32_t;
                out_coords[idx + 1] = val as f32;
            }
        } else {
            let e = rot.to_euler(bspec.rot_mode, prev_e);
            prev_e = Some(e);
            for (k, &val) in e.iter().enumerate() {
                let idx = (rbase + k) * stride_f + i * 2;
                out_coords[idx] = f32_t;
                out_coords[idx + 1] = val as f32;
            }
        }

        for (k, &val) in [scl.x, scl.y, scl.z].iter().enumerate() {
            let idx = (scl_base + k) * stride_f + i * 2;
            out_coords[idx] = f32_t;
            out_coords[idx + 1] = val as f32;
        }
    }

    if scale_deviates {
        for k in 0..3 {
            out_chan_active[scl_base + k] = 1;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_look_at(
    n_frames: usize,
    frames: &[i32],
    f_char_list: &[Mat4],
    facing_rads: &[f64],
    target_pts: &[Vec3],
    infl_vals: &[f64],
    max_angle_deg: f64,
    use_pitch: bool,
    head_h_in: f64,
    look_bones: &[LookAtBoneSpec],
    out_coords: &mut [f32],
    out_chan_active: &mut [u8],
) {
    let head_h = head_h_in.max(0.2);
    let max_yaw = max_angle_deg.max(10.0).to_radians();
    let fade_end = PI.min(max_yaw + 55.0f64.to_radians());
    let max_pitch = 50.0f64.to_radians();

    let mut yaws = vec![0.0; n_frames];
    let mut pitches = vec![0.0; n_frames];

    for i in 0..n_frames {
        let d_fc = f_char_list[i].inverse().transform_point(target_pts[i]);
        let fy = facing_rads[i];
        let d_body = if fy.abs() > 1e-6 {
            Quat::from_axis_angle(Vec3::UNIT_Z, -fy).rotate_vec(d_fc)
        } else {
            d_fc
        };
        let horiz = d_body.x.hypot(d_body.y);
        if horiz < 1e-4 && (d_body.z - head_h).abs() < 1e-4 {
            continue;
        }
        let raw_yaw = (-d_body.x).atan2(d_body.y);
        let ay = raw_yaw.abs();
        let (fade, clamped_yaw) = if ay <= max_yaw {
            (1.0, raw_yaw)
        } else if ay >= fade_end || fade_end <= max_yaw + 1e-5 {
            (0.0, 0.0)
        } else {
            let tf = (ay - max_yaw) / (fade_end - max_yaw);
            let fd = 0.5 * (1.0 + (PI * tf).cos());
            (fd, max_yaw.copysign(raw_yaw) * fd)
        };
        let raw_pitch = if use_pitch {
            (d_body.z - head_h).atan2(horiz.max(0.05))
        } else {
            0.0
        };
        let clamped_pitch = raw_pitch.clamp(-max_pitch, max_pitch) * fade;
        let infl = infl_vals[i];
        yaws[i] = clamped_yaw * infl;
        pitches[i] = clamped_pitch * infl;
    }

    for _ in 0..2 {
        if n_frames < 3 {
            break;
        }
        let mut ys = yaws.clone();
        let mut ps = pitches.clone();
        for i in 1..(n_frames - 1) {
            ys[i] = 0.25 * yaws[i - 1] + 0.50 * yaws[i] + 0.25 * yaws[i + 1];
            ps[i] = 0.25 * pitches[i - 1] + 0.50 * pitches[i] + 0.25 * pitches[i + 1];
        }
        yaws = ys;
        pitches = ps;
    }

    let stride_f = 2 * n_frames;
    for lb in look_bones {
        let base = lb.out_base_ch;
        let rot_cnt = if lb.rot_mode == 6 || lb.rot_mode == 7 { 4 } else { 3 };
        let had_data = out_chan_active[base] != 0;

        if lb.rot_mode == 6 {
            let mut prev_q: Option<Quat> = None;
            for k in 0..4 {
                out_chan_active[base + k] = 1;
            }
            for i in 0..n_frames {
                let q_base = if had_data {
                    Quat::new(
                        out_coords[base * stride_f + i * 2 + 1] as f64,
                        out_coords[(base + 1) * stride_f + i * 2 + 1] as f64,
                        out_coords[(base + 2) * stride_f + i * 2 + 1] as f64,
                        out_coords[(base + 3) * stride_f + i * 2 + 1] as f64,
                    )
                    .normalized()
                } else {
                    Quat::IDENTITY
                };
                let q_add = Quat::from_axis_angle(lb.up_local, lb.yaw_w * yaws[i])
                    .mul(Quat::from_axis_angle(lb.right_local, lb.pitch_w * pitches[i]));
                let mut q_out = q_add.mul(q_base).normalized();
                if let Some(pq) = prev_q {
                    if pq.dot(q_out) < 0.0 {
                        q_out = q_out.neg();
                    }
                }
                prev_q = Some(q_out);
                let ft = frames[i] as f32;
                for (k, &v) in [q_out.w, q_out.x, q_out.y, q_out.z].iter().enumerate() {
                    let idx = (base + k) * stride_f + i * 2;
                    out_coords[idx] = ft;
                    out_coords[idx + 1] = v as f32;
                }
            }
        } else if lb.rot_mode == 7 {
            let mut prev_ax: Option<Vec3> = None;
            for k in 0..4 {
                out_chan_active[base + k] = 1;
            }
            for i in 0..n_frames {
                let q_base = if had_data {
                    let ang = out_coords[base * stride_f + i * 2 + 1] as f64;
                    let ax = Vec3::new(
                        out_coords[(base + 1) * stride_f + i * 2 + 1] as f64,
                        out_coords[(base + 2) * stride_f + i * 2 + 1] as f64,
                        out_coords[(base + 3) * stride_f + i * 2 + 1] as f64,
                    );
                    Quat::from_axis_angle(ax, ang)
                } else {
                    Quat::IDENTITY
                };
                let q_add = Quat::from_axis_angle(lb.up_local, lb.yaw_w * yaws[i])
                    .mul(Quat::from_axis_angle(lb.right_local, lb.pitch_w * pitches[i]));
                let q_out = q_add.mul(q_base).normalized();
                let (mut ax, mut ang) = q_out.to_axis_angle();
                if let Some(pax) = prev_ax {
                    if pax.dot(ax) < 0.0 {
                        ax = ax.scale(-1.0);
                        ang = -ang;
                    }
                }
                prev_ax = Some(ax);
                let ft = frames[i] as f32;
                for (k, &v) in [ang, ax.x, ax.y, ax.z].iter().enumerate() {
                    let idx = (base + k) * stride_f + i * 2;
                    out_coords[idx] = ft;
                    out_coords[idx + 1] = v as f32;
                }
            }
        } else {
            let mut prev_e: Option<[f64; 3]> = None;
            for k in 0..rot_cnt {
                out_chan_active[base + k] = 1;
            }
            for i in 0..n_frames {
                let q_base = if had_data {
                    let e = [
                        out_coords[base * stride_f + i * 2 + 1] as f64,
                        out_coords[(base + 1) * stride_f + i * 2 + 1] as f64,
                        out_coords[(base + 2) * stride_f + i * 2 + 1] as f64,
                    ];
                    Quat::from_euler(e, lb.rot_mode)
                } else {
                    Quat::IDENTITY
                };
                let q_add = Quat::from_axis_angle(lb.up_local, lb.yaw_w * yaws[i])
                    .mul(Quat::from_axis_angle(lb.right_local, lb.pitch_w * pitches[i]));
                let q_out = q_add.mul(q_base).normalized();
                let e_out = q_out.to_euler(lb.rot_mode, prev_e);
                prev_e = Some(e_out);
                let ft = frames[i] as f32;
                for (k, &v) in e_out.iter().enumerate() {
                    let idx = (base + k) * stride_f + i * 2;
                    out_coords[idx] = ft;
                    out_coords[idx + 1] = v as f32;
                }
            }
        }
    }
    let _ = Mat3::IDENTITY;
}

fn apply_head_turn_anticipation(
    n_frames: usize,
    frames: &[i32],
    head_look_yaws: &[f64],
    spec: &LookAtBoneSpec,
    out_coords: &mut [f32],
    out_chan_active: &mut [u8],
) {
    if spec.rot_mode != 6 {
        return;
    }
    let stride_f = 2 * n_frames;
    let base = spec.out_base_ch;
    let had_data = out_chan_active[base] != 0;
    for k in 0..4 {
        out_chan_active[base + k] = 1;
    }
    let mut prev_q: Option<Quat> = None;
    for i in 0..n_frames {
        let q_base = if had_data {
            Quat::new(
                out_coords[base * stride_f + i * 2 + 1] as f64,
                out_coords[(base + 1) * stride_f + i * 2 + 1] as f64,
                out_coords[(base + 2) * stride_f + i * 2 + 1] as f64,
                out_coords[(base + 3) * stride_f + i * 2 + 1] as f64,
            )
            .normalized()
        } else {
            Quat::IDENTITY
        };
        let q_add = Quat::from_axis_angle(spec.up_local, head_look_yaws[i]);
        let mut q_out = q_add.mul(q_base).normalized();
        if let Some(pq) = prev_q {
            if pq.dot(q_out) < 0.0 {
                q_out = q_out.neg();
            }
        }
        prev_q = Some(q_out);
        let ft = frames[i] as f32;
        for (k, &v) in [q_out.w, q_out.x, q_out.y, q_out.z].iter().enumerate() {
            let idx = (base + k) * stride_f + i * 2;
            out_coords[idx] = ft;
            out_coords[idx + 1] = v as f32;
        }
    }
}
