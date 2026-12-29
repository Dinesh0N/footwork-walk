// SPDX-License-Identifier: GPL-3.0-or-later
//! FootWork Core Native Engine — C-ABI bindings + native unit tests.

#![allow(clippy::missing_safety_doc)]

pub mod curve;
pub mod gait_synth;
pub mod math;
pub mod motion_plan;
pub mod rdp;
pub mod solver;
pub mod terrain;

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;

use crate::curve::CurveSampler;
use crate::gait_synth::{
    analyze_cycle, gait_cache_clear, gait_cache_get, gait_cache_put, gait_cache_remove,
    synthesize_generic_cycle, synthesize_rigify_cycle, UnsolvedQuatCurve, UnsolvedScalarCurve,
};
use crate::math::{Mat4, Quat, Vec3};
use crate::motion_plan::PathEventSpec;
use crate::rdp::{rdp_indices_2d, smooth_and_simplify_3d};
use crate::solver::{
    solve_walk, BoneSolveSpec, FootstepOverlayOut, LookAtBoneSpec, MarkerOverlayOut,
};
use crate::terrain::{cache_clear as terrain_cache_clear, cache_contains, cache_get, cache_put};

#[no_mangle]
pub extern "C" fn fw_abi_version() -> i32 {
    200
}

#[no_mangle]
pub unsafe extern "C" fn fw_terrain_has(key: u64) -> i32 {
    if cache_contains(key) { 1 } else { 0 }
}

#[no_mangle]
pub unsafe extern "C" fn fw_terrain_put(
    key: u64,
    verts_ptr: *const f64,
    n_verts: i32,
    tris_ptr: *const i32,
    n_tris: i32,
) -> i32 {
    if verts_ptr.is_null() || tris_ptr.is_null() || n_verts <= 0 || n_tris <= 0 {
        return 0;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let verts = slice::from_raw_parts(verts_ptr, (n_verts as usize) * 3);
        let tris = slice::from_raw_parts(tris_ptr, (n_tris as usize) * 3);
        if cache_put(key, verts, tris) { 1 } else { 0 }
    }))
    .unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn fw_terrain_clear() {
    terrain_cache_clear();
}

#[no_mangle]
pub extern "C" fn fw_gait_clear() {
    gait_cache_clear();
}

#[no_mangle]
pub extern "C" fn fw_gait_remove(key: u64) {
    gait_cache_remove(key);
}

#[no_mangle]
pub unsafe extern "C" fn fw_gait_has(key: u64) -> i32 {
    if gait_cache_get(key).is_some() { 1 } else { 0 }
}

/// Analyze sampled world matrices and store cached `GaitData` under `key`.
/// Writes `[avg_speed, wheelbase, leg_reach]` into `out_metrics[0..3]`.
#[no_mangle]
pub unsafe extern "C" fn fw_gait_analyze_and_cache(
    key: u64,
    sampled_world_ptr: *const f64, // [n_tracked * (period + 1) * 16]
    rest_world_ptr: *const f64,    // [n_tracked * 16]
    n_tracked: i32,
    n_feet: i32,
    period: i32,
    src_start: f64,
    src_end: f64,
    fps: f64,
    fwd_arm_ptr: *const f64,
    fwd_ref_ptr: *const f64,
    ankle_rest_offset: f64,
    auto_contact_threshold: i32,
    contact_threshold: f64,
    default_speed: f64,
    // Pre-sampled unsolved curves:
    n_scalars: i32,
    n_scalar_samples: i32,
    scalar_ids_ptr: *const u32,
    scalar_flags_ptr: *const u8,     // bit0=rocker, bit1=custom_prop, bit2=is_scale
    scalar_neutrals_ptr: *const f64,
    scalar_vals_ptr: *const f64,     // [n_scalars * n_scalar_samples]
    n_quats: i32,
    n_quat_samples: i32,
    quat_ids_ptr: *const u32,
    quat_rocker_ptr: *const u8,
    quat_neutrals_ptr: *const f64,   // [n_quats * 4]
    quat_vals_ptr: *const f64,       // [n_quats * n_quat_samples * 4]
    out_metrics: *mut f64,           // [3]: avg_speed, wheelbase, leg_reach
) -> i32 {
    if sampled_world_ptr.is_null() || rest_world_ptr.is_null() || fwd_arm_ptr.is_null() || fwd_ref_ptr.is_null() {
        return 0;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let nt = n_tracked.max(1) as usize;
        let nf = n_feet.max(1) as usize;
        let per = period.max(1) as usize;
        let sw_raw = slice::from_raw_parts(sampled_world_ptr, nt * (per + 1) * 16);
        let rw_raw = slice::from_raw_parts(rest_world_ptr, nt * 16);
        let sampled_world: Vec<Mat4> = (0..(nt * (per + 1)))
            .map(|i| Mat4::from_slice(&sw_raw[i * 16..]))
            .collect();
        let rest_world: Vec<Mat4> = (0..nt).map(|i| Mat4::from_slice(&rw_raw[i * 16..])).collect();

        let fa = slice::from_raw_parts(fwd_arm_ptr, 3);
        let fr = slice::from_raw_parts(fwd_ref_ptr, 3);
        let fwd_arm = Vec3::new(fa[0], fa[1], fa[2]);
        let fwd_ref_world = Vec3::new(fr[0], fr[1], fr[2]);

        let ns = n_scalars.max(0) as usize;
        let nss = n_scalar_samples.max(1) as usize;
        let mut u_scalars = Vec::with_capacity(ns);
        if ns > 0 && !scalar_ids_ptr.is_null() && !scalar_flags_ptr.is_null() && !scalar_neutrals_ptr.is_null() && !scalar_vals_ptr.is_null() {
            let ids = slice::from_raw_parts(scalar_ids_ptr, ns);
            let flags = slice::from_raw_parts(scalar_flags_ptr, ns);
            let neuts = slice::from_raw_parts(scalar_neutrals_ptr, ns);
            let vals = slice::from_raw_parts(scalar_vals_ptr, ns * nss);
            for i in 0..ns {
                u_scalars.push(UnsolvedScalarCurve {
                    channel_id: ids[i],
                    is_rocker: (flags[i] & 1) != 0,
                    is_custom_prop: (flags[i] & 2) != 0,
                    is_scale: (flags[i] & 4) != 0,
                    neutral: neuts[i],
                    samples: vals[i * nss..(i + 1) * nss].to_vec(),
                });
            }
        }

        let nq = n_quats.max(0) as usize;
        let nqs = n_quat_samples.max(1) as usize;
        let mut u_quats = Vec::with_capacity(nq);
        if nq > 0 && !quat_ids_ptr.is_null() && !quat_rocker_ptr.is_null() && !quat_neutrals_ptr.is_null() && !quat_vals_ptr.is_null() {
            let ids = slice::from_raw_parts(quat_ids_ptr, nq);
            let rks = slice::from_raw_parts(quat_rocker_ptr, nq);
            let neuts = slice::from_raw_parts(quat_neutrals_ptr, nq * 4);
            let vals = slice::from_raw_parts(quat_vals_ptr, nq * nqs * 4);
            for i in 0..nq {
                let mut qs = Vec::with_capacity(nqs);
                for k in 0..nqs {
                    let b = (i * nqs + k) * 4;
                    qs.push(Quat::new(vals[b], vals[b + 1], vals[b + 2], vals[b + 3]).normalized());
                }
                u_quats.push(UnsolvedQuatCurve {
                    channel_id: ids[i],
                    is_rocker: rks[i] != 0,
                    neutral: Quat::new(neuts[i * 4], neuts[i * 4 + 1], neuts[i * 4 + 2], neuts[i * 4 + 3]).normalized(),
                    samples: qs,
                });
            }
        }

        let data = analyze_cycle(
            &sampled_world,
            &rest_world,
            nt,
            nf,
            per,
            src_start,
            src_end,
            fps,
            fwd_arm,
            fwd_ref_world,
            ankle_rest_offset,
            auto_contact_threshold != 0,
            contact_threshold,
            default_speed,
            u_scalars,
            u_quats,
        );
        if !out_metrics.is_null() {
            let m = slice::from_raw_parts_mut(out_metrics, 3);
            m[0] = data.avg_speed;
            m[1] = data.wheelbase;
            m[2] = data.leg_reach;
        }
        gait_cache_put(key, data);
        1
    }))
    .unwrap_or(0)
}

#[no_mangle]
pub unsafe extern "C" fn fw_synthesize_generic_cycle(
    arm_world_ptr: *const f64,
    fwd_world_ptr: *const f64,
    duty: f64,
    pitch_amp: f64,
    cycle_frames: i32,
    stride: f64,
    step_h: f64,
    bob_amp: f64,
    sway_amp: f64,
    crouch_offset: f64,
    spine_twist_amount: f64,
    n_feet: i32,
    n_poles: i32,
    has_pelvis: i32,
    pelvis_follows_root: i32,
    feet_follow_root_ptr: *const u8,
    poles_follow_root_ptr: *const u8,
    pole_foot_idx_ptr: *const i32,
    foot_phases_ptr: *const f64,
    rest_world_ptr: *const f64,
    parent_offsets_ptr: *const f64,
    out_basis_ptr: *mut f64, // [n_bones * (cycle_frames + 1) * 16]
    out_world_ptr: *mut f64, // [n_bones * (cycle_frames + 1) * 16]
) -> i32 {
    if arm_world_ptr.is_null() || fwd_world_ptr.is_null() || rest_world_ptr.is_null() || parent_offsets_ptr.is_null() || out_basis_ptr.is_null() {
        return 0;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let cf = cycle_frames.max(2) as usize;
        let nf = n_feet.max(1) as usize;
        let np = n_poles.max(0) as usize;
        let hp = has_pelvis != 0;
        let nb = 1 + usize::from(hp) + nf + np;

        let arm_world = Mat4::from_slice(slice::from_raw_parts(arm_world_ptr, 16));
        let fw = slice::from_raw_parts(fwd_world_ptr, 3);
        let fwd_world = Vec3::new(fw[0], fw[1], fw[2]);

        let ffr: Vec<bool> = slice::from_raw_parts(feet_follow_root_ptr, nf).iter().map(|&v| v != 0).collect();
        let pfr: Vec<bool> = if np > 0 && !poles_follow_root_ptr.is_null() {
            slice::from_raw_parts(poles_follow_root_ptr, np).iter().map(|&v| v != 0).collect()
        } else {
            Vec::new()
        };
        let pfi: Vec<usize> = if np > 0 && !pole_foot_idx_ptr.is_null() {
            slice::from_raw_parts(pole_foot_idx_ptr, np).iter().map(|&v| v.max(0) as usize).collect()
        } else {
            Vec::new()
        };
        let fph = slice::from_raw_parts(foot_phases_ptr, nf);
        let rw_raw = slice::from_raw_parts(rest_world_ptr, nb * 16);
        let po_raw = slice::from_raw_parts(parent_offsets_ptr, nb * 16);
        let rw: Vec<Mat4> = (0..nb).map(|i| Mat4::from_slice(&rw_raw[i * 16..])).collect();
        let po: Vec<Mat4> = (0..nb).map(|i| Mat4::from_slice(&po_raw[i * 16..])).collect();

        let (basis, world) = synthesize_generic_cycle(
            arm_world, fwd_world, duty, pitch_amp, cf, stride, step_h, bob_amp, sway_amp,
            crouch_offset, spine_twist_amount,
            nf, np, hp, pelvis_follows_root != 0, &ffr, &pfr, &pfi, fph, &rw, &po,
        );
        let out_b = slice::from_raw_parts_mut(out_basis_ptr, nb * (cf + 1) * 16);
        for (i, m) in basis.iter().enumerate() {
            out_b[i * 16..i * 16 + 16].copy_from_slice(&m.d);
        }
        if !out_world_ptr.is_null() {
            let out_w = slice::from_raw_parts_mut(out_world_ptr, nb * (cf + 1) * 16);
            for (i, m) in world.iter().enumerate() {
                out_w[i * 16..i * 16 + 16].copy_from_slice(&m.d);
            }
        }
        1
    }))
    .unwrap_or(0)
}

#[no_mangle]
pub unsafe extern "C" fn fw_synthesize_rigify_cycle(
    arm_world_ptr: *const f64,
    fwd_world_ptr: *const f64,
    preset_id: i32,
    cycle_frames: i32,
    user_stride: f64,
    user_step_h: f64,
    user_bob: f64,
    user_sway: f64,
    arm_mode: i32,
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
    hik_follows_torso_l: i32,
    hik_follows_torso_r: i32,
    rest_world_ptr: *const f64,  // [22 * 16]
    has_bone_ptr: *const u8,     // [22]
    rot_modes_ptr: *const u8,    // [22]
    out_basis_ptr: *mut f64,     // [22 * (cycle_frames + 1) * 16]
    out_tracked_world_ptr: *mut f64, // [3 * (cycle_frames + 1) * 16]
) -> i32 {
    if arm_world_ptr.is_null() || fwd_world_ptr.is_null() || rest_world_ptr.is_null() || has_bone_ptr.is_null() || out_basis_ptr.is_null() {
        return 0;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let cf = cycle_frames.max(2) as usize;
        let arm_world = Mat4::from_slice(slice::from_raw_parts(arm_world_ptr, 16));
        let fw = slice::from_raw_parts(fwd_world_ptr, 3);
        let fwd_world = Vec3::new(fw[0], fw[1], fw[2]);

        let rw_raw = slice::from_raw_parts(rest_world_ptr, 22 * 16);
        let mut rw = [Mat4::IDENTITY; 22];
        for i in 0..22 {
            rw[i] = Mat4::from_slice(&rw_raw[i * 16..]);
        }
        let hb_s = slice::from_raw_parts(has_bone_ptr, 22);
        let mut hb = [0u8; 22];
        hb.copy_from_slice(hb_s);
        let rm_s = slice::from_raw_parts(rot_modes_ptr, 22);
        let mut rm = [6u8; 22];
        rm.copy_from_slice(rm_s);

        let (basis, tracked_w) = synthesize_rigify_cycle(
            arm_world, fwd_world, preset_id, cf, user_stride, user_step_h, user_bob, user_sway,
            arm_mode, arm_swing_mult, arm_spread_deg, roll_mult, user_lean_deg, step_width_off,
            toe_out_deg, crouch_offset, spine_twist_amount, elbow_bend_deg,
            leg_len, rest_leg_span, neck_follow, head_follow, fk_limb_follow_l,
            fk_limb_follow_r, hik_follows_torso_l != 0, hik_follows_torso_r != 0, &rw, &hb, &rm,
        );
        let out_b = slice::from_raw_parts_mut(out_basis_ptr, 22 * (cf + 1) * 16);
        for (i, m) in basis.iter().enumerate() {
            out_b[i * 16..i * 16 + 16].copy_from_slice(&m.d);
        }
        if !out_tracked_world_ptr.is_null() {
            let out_tw = slice::from_raw_parts_mut(out_tracked_world_ptr, 3 * (cf + 1) * 16);
            for (i, m) in tracked_w.iter().enumerate() {
                out_tw[i * 16..i * 16 + 16].copy_from_slice(&m.d);
            }
        }
        1
    }))
    .unwrap_or(0)
}

#[no_mangle]
pub unsafe extern "C" fn fw_rdp_indices_2d(
    xs_ptr: *const f32,
    ys_ptr: *const f32,
    n: i32,
    tol: f64,
    out_keep: *mut u8,
) -> i32 {
    if xs_ptr.is_null() || ys_ptr.is_null() || out_keep.is_null() || n <= 0 {
        return 0;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let nu = n as usize;
        let xs = slice::from_raw_parts(xs_ptr, nu);
        let ys = slice::from_raw_parts(ys_ptr, nu);
        let keep = rdp_indices_2d(xs, ys, tol);
        let dst = slice::from_raw_parts_mut(out_keep, nu);
        dst.copy_from_slice(&keep);
        1
    }))
    .unwrap_or(0)
}

#[no_mangle]
pub unsafe extern "C" fn fw_smooth_simplify_3d(
    pts_ptr: *const f64,
    n: i32,
    smooth_iters: i32,
    tol: f64,
    out_pts_ptr: *mut f64,
) -> i32 {
    if pts_ptr.is_null() || out_pts_ptr.is_null() || n <= 0 {
        return 0;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let nu = n as usize;
        let raw = slice::from_raw_parts(pts_ptr, nu * 3);
        let pts: Vec<Vec3> = (0..nu).map(|i| Vec3::new(raw[i * 3], raw[i * 3 + 1], raw[i * 3 + 2])).collect();
        let out = smooth_and_simplify_3d(&pts, smooth_iters.max(0) as usize, tol);
        let dst = slice::from_raw_parts_mut(out_pts_ptr, nu * 3);
        for (i, p) in out.iter().enumerate() {
            dst[i * 3] = p.x;
            dst[i * 3 + 1] = p.y;
            dst[i * 3 + 2] = p.z;
        }
        out.len() as i32
    }))
    .unwrap_or(0)
}

#[no_mangle]
pub unsafe extern "C" fn fw_solve_walk(
    // Curve
    spline_type: i32,
    spline_cyclic: i32,
    spline_order_u: i32,
    spline_endpoint_u: i32,
    curve_mw_ptr: *const f64,
    spline_pts_ptr: *const f64,
    n_spline_pts_len: i32, // float count in spline_pts_ptr
    samples_per_segment: i32,
    // Caches
    terrain_key: u64,
    n_gaits: i32,
    gait_keys_ptr: *const u64,
    // Armature & Tracked Bones
    arm_world_ptr: *const f64,
    n_tracked: i32,
    bone_space_modes_ptr: *const i32,
    bone_parent_offsets_ptr: *const f64, // [n_tracked * 16]
    bone_rot_modes_ptr: *const u8,       // [n_tracked]
    bone_out_base_ch_ptr: *const i32,    // [n_tracked]
    bone_v_fwd_ptr: *const f64,          // [n_tracked * 3]
    bone_reaches_ptr: *const f64,        // [n_tracked * 2] (toe_reach, heel_reach)
    // Events
    n_events: i32,
    ev_types_ptr: *const i32,
    ev_factors_ptr: *const f64,
    ev_pause_ptr: *const i32,
    ev_vals_ptr: *const f64,
    ev_gait_idx_ptr: *const i32,
    ev_blends_ptr: *const f64,
    // Timeline & Per-Frame arrays
    n_frames: i32,
    frames_ptr: *const i32,
    speed_vals_ptr: *const f64,
    facing_vals_ptr: *const f64,
    look_pts_ptr: *const f64,      // [n_frames * 3]
    look_infl_ptr: *const f64,     // [n_frames]
    // Look-at bones
    n_look_bones: i32,
    look_up_ptr: *const f64,       // [n_look_bones * 3]
    look_right_ptr: *const f64,    // [n_look_bones * 3]
    look_weights_ptr: *const f64,  // [n_look_bones * 2] (yaw, pitch)
    look_rot_modes_ptr: *const u8,
    look_out_base_ch_ptr: *const i32,
    has_head_ant: i32,
    head_up_ptr: *const f64,       // [3]
    head_rot_mode: u8,
    head_out_base_ch: i32,
    // Unsolved channel output row indices matching primary.unsolved_*
    unsolved_scalar_out_rows_ptr: *const i32,
    unsolved_quat_out_rows_ptr: *const i32,
    // Params block [28 f64] + flags block [8 i32]
    f64_params_ptr: *const f64,
    i32_params_ptr: *const i32,
    // Output buffers
    n_out_channels: i32,
    out_coords_ptr: *mut f32,        // [n_out_channels * 2 * n_frames]
    out_chan_active_ptr: *mut u8,    // [n_out_channels]
    out_w_solved_ptr: *mut f64,      // [n_tracked * n_frames * 16]
    out_dist_ptr: *mut f64,          // [n_frames]
    max_footsteps_cap: i32,
    out_footsteps_ptr: *mut FootstepOverlayOut,
    max_markers_cap: i32,
    out_markers_ptr: *mut MarkerOverlayOut,
    out_summary_ptr: *mut f64,       // [4]: path_len, raw_slide_mm, n_steps, n_markers
) -> i32 {
    if curve_mw_ptr.is_null() || spline_pts_ptr.is_null() || gait_keys_ptr.is_null() || frames_ptr.is_null() || out_coords_ptr.is_null() || out_chan_active_ptr.is_null() {
        return 0;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let curve_mw = Mat4::from_slice(slice::from_raw_parts(curve_mw_ptr, 16));
        let spts = slice::from_raw_parts(spline_pts_ptr, n_spline_pts_len.max(0) as usize);
        let Some(sampler) = CurveSampler::from_blender_spline(
            spline_type,
            spline_cyclic != 0,
            spline_order_u,
            spline_endpoint_u != 0,
            curve_mw,
            spts,
            samples_per_segment.max(8) as usize,
        ) else {
            return 0;
        };

        let tg = cache_get(terrain_key);
        let ng = n_gaits.max(1) as usize;
        let gkeys = slice::from_raw_parts(gait_keys_ptr, ng);
        let mut g_arcs = Vec::with_capacity(ng);
        for &gk in gkeys {
            let Some(gd) = gait_cache_get(gk) else {
                return 0;
            };
            g_arcs.push(gd);
        }
        let gait_refs: Vec<&gait_synth::GaitData> = g_arcs.iter().map(|a| a.as_ref()).collect();

        let arm_world = Mat4::from_slice(slice::from_raw_parts(arm_world_ptr, 16));
        let nt = n_tracked.max(1) as usize;
        let b_modes = slice::from_raw_parts(bone_space_modes_ptr, nt);
        let b_po = slice::from_raw_parts(bone_parent_offsets_ptr, nt * 16);
        let b_rm = slice::from_raw_parts(bone_rot_modes_ptr, nt);
        let b_och = slice::from_raw_parts(bone_out_base_ch_ptr, nt);
        let b_vf = slice::from_raw_parts(bone_v_fwd_ptr, nt * 3);
        let b_rc = slice::from_raw_parts(bone_reaches_ptr, nt * 2);
        let nf_feet = gait_refs[0].n_feet;

        let mut bone_specs = Vec::with_capacity(nt);
        for b in 0..nt {
            let is_f = b >= 1 && b <= nf_feet;
            bone_specs.push(BoneSolveSpec {
                space_mode: b_modes[b],
                parent_offset: Mat4::from_slice(&b_po[b * 16..]),
                rot_mode: b_rm[b],
                out_base_ch: b_och[b].max(0) as usize,
                is_foot: is_f,
                foot_idx: if is_f { b - 1 } else { 0 },
                v_fwd_bone: Vec3::new(b_vf[b * 3], b_vf[b * 3 + 1], b_vf[b * 3 + 2]),
                toe_reach: b_rc[b * 2],
                heel_reach: b_rc[b * 2 + 1],
            });
        }

        let ne = n_events.max(0) as usize;
        let mut events = Vec::with_capacity(ne);
        if ne > 0 {
            let et = slice::from_raw_parts(ev_types_ptr, ne);
            let ef = slice::from_raw_parts(ev_factors_ptr, ne);
            let ep = slice::from_raw_parts(ev_pause_ptr, ne);
            let evv = slice::from_raw_parts(ev_vals_ptr, ne);
            let eg = slice::from_raw_parts(ev_gait_idx_ptr, ne);
            let eb = slice::from_raw_parts(ev_blends_ptr, ne);
            for i in 0..ne {
                events.push(PathEventSpec {
                    event_type: et[i],
                    path_factor: ef[i],
                    pause_frames: ep[i],
                    value: evv[i],
                    gait_idx: eg[i].max(0) as usize,
                    blend_distance: eb[i],
                });
            }
        }

        let nf = n_frames.max(1) as usize;
        let frames = slice::from_raw_parts(frames_ptr, nf);
        let speed_vals = slice::from_raw_parts(speed_vals_ptr, nf);
        let facing_vals = slice::from_raw_parts(facing_vals_ptr, nf);
        let look_infl = slice::from_raw_parts(look_infl_ptr, nf);
        let look_raw = slice::from_raw_parts(look_pts_ptr, nf * 3);
        let look_pts: Vec<Vec3> = (0..nf)
            .map(|i| Vec3::new(look_raw[i * 3], look_raw[i * 3 + 1], look_raw[i * 3 + 2]))
            .collect();

        let nlb = n_look_bones.max(0) as usize;
        let mut look_specs = Vec::with_capacity(nlb);
        if nlb > 0 {
            let lu = slice::from_raw_parts(look_up_ptr, nlb * 3);
            let lr = slice::from_raw_parts(look_right_ptr, nlb * 3);
            let lw = slice::from_raw_parts(look_weights_ptr, nlb * 2);
            let lrm = slice::from_raw_parts(look_rot_modes_ptr, nlb);
            let loch = slice::from_raw_parts(look_out_base_ch_ptr, nlb);
            for i in 0..nlb {
                look_specs.push(LookAtBoneSpec {
                    up_local: Vec3::new(lu[i * 3], lu[i * 3 + 1], lu[i * 3 + 2]),
                    right_local: Vec3::new(lr[i * 3], lr[i * 3 + 1], lr[i * 3 + 2]),
                    yaw_w: lw[i * 2],
                    pitch_w: lw[i * 2 + 1],
                    rot_mode: lrm[i],
                    existing_quat_channel_id: u32::MAX,
                    existing_euler_channel_ids: [u32::MAX; 3],
                    out_base_ch: loch[i].max(0) as usize,
                });
            }
        }
        let head_spec = if has_head_ant != 0 && !head_up_ptr.is_null() {
            let hu = slice::from_raw_parts(head_up_ptr, 3);
            Some(LookAtBoneSpec {
                up_local: Vec3::new(hu[0], hu[1], hu[2]),
                right_local: Vec3::UNIT_X,
                yaw_w: 1.0,
                pitch_w: 0.0,
                rot_mode: head_rot_mode,
                existing_quat_channel_id: u32::MAX,
                existing_euler_channel_ids: [u32::MAX; 3],
                out_base_ch: head_out_base_ch.max(0) as usize,
            })
        } else {
            None
        };

        let us_len = gait_refs[0].unsolved_scalars.len();
        let uq_len = gait_refs[0].unsolved_quats.len();
        let us_rows: Vec<usize> = if us_len > 0 && !unsolved_scalar_out_rows_ptr.is_null() {
            slice::from_raw_parts(unsolved_scalar_out_rows_ptr, us_len)
                .iter()
                .map(|&v| v.max(0) as usize)
                .collect()
        } else {
            Vec::new()
        };
        let uq_rows: Vec<usize> = if uq_len > 0 && !unsolved_quat_out_rows_ptr.is_null() {
            slice::from_raw_parts(unsolved_quat_out_rows_ptr, uq_len)
                .iter()
                .map(|&v| v.max(0) as usize)
                .collect()
        } else {
            Vec::new()
        };

        let fp = slice::from_raw_parts(f64_params_ptr, 24);
        let ip = slice::from_raw_parts(i32_params_ptr, 16);

        let exact_bake = (ip[15] & 2) != 0 || bone_specs.iter().any(|b| b.space_mode == 2);
        let noch = n_out_channels.max(1) as usize;
        let out_coords = slice::from_raw_parts_mut(out_coords_ptr, noch * 2 * nf);
        let out_active = slice::from_raw_parts_mut(out_chan_active_ptr, noch);
        let out_w = if exact_bake && !out_w_solved_ptr.is_null() {
            slice::from_raw_parts_mut(out_w_solved_ptr, nt * nf * 16)
        } else {
            &mut []
        };
        let out_dist = slice::from_raw_parts_mut(out_dist_ptr, nf);

        // f64 params layout (22):
        //  0: fps, 1: look_at_max_angle_deg, 2: start_offset, 3: end_offset, 4: brake_user,
        //  5: turn_smoothing, 6: bank_amount, 7: slope_lean_amount, 8: foot_lock_strength,
        //  9: terrain_foot_conform, 10: step_clearance, 11: foot_len, 12: body_height_smoothing,
        // 13: turn_in_place_angle, 14: turn_in_place_speed, 15: lateral_offset, 16: phase_offset,
        // 17: adaptive_slope_speed, 18: step_impact_weight, 19: min_foot_separation, 20: head_h
        // i32 params layout (16):
        //  0: stop_at_end, 1: fit_range_mode, 2: look_at_active, 3: look_at_pitch, 4: settle_len,
        //  5: ease_in, 6: delay, 7: bank_into_turns, 8: align_slope_pitch, 9: anti_overstretch,
        // 10: head_look_into_turns, 11: preserve_foot_roll, 12: ground_mode, 13: stair_mode,
        // 14: turn_in_place, 15: prevent_foot_collision (bit0) | exact_depsgraph_bake (bit1)
        let prevent_coll = (ip[15] & 1) != 0;
        let variation_seed = ((ip[15] >> 2) & 0xFFFF) as u32;

        let (raw_slide, steps, markers) = solve_walk(
            &sampler,
            tg.as_deref(),
            &gait_refs,
            &events,
            arm_world,
            &bone_specs,
            &look_specs,
            has_head_ant != 0,
            head_spec,
            frames,
            fp[0],
            ip[0] != 0 && !sampler.cyclic,
            ip[1] != 0,
            speed_vals,
            facing_vals,
            &look_pts,
            look_infl,
            ip[2] != 0,
            fp[1],
            ip[3] != 0,
            fp[2],
            fp[3],
            ip[4],
            fp[4],
            ip[5],
            ip[6],
            fp[5],
            ip[7] != 0,
            fp[6],
            ip[8] != 0,
            fp[7],
            ip[9] != 0,
            ip[10] != 0,
            fp[8],
            ip[11] != 0,
            ip[12],
            fp[9],
            ip[13] != 0,
            fp[10],
            fp[11],
            fp[12],
            ip[14] != 0,
            fp[13],
            fp[14],
            fp[15],
            fp[16],
            fp[17],
            fp[18],
            prevent_coll,
            fp[19],
            fp[21],
            fp[22],
            variation_seed,
            exact_bake,
            fp[20],
            &us_rows,
            &uq_rows,
            out_coords,
            out_active,
            out_w,
            out_dist,
        );

        let n_st = steps.len().min(max_footsteps_cap.max(0) as usize);
        if n_st > 0 && !out_footsteps_ptr.is_null() {
            let dst = slice::from_raw_parts_mut(out_footsteps_ptr, n_st);
            dst.copy_from_slice(&steps[..n_st]);
        }
        let n_mk = markers.len().min(max_markers_cap.max(0) as usize);
        if n_mk > 0 && !out_markers_ptr.is_null() {
            let dst = slice::from_raw_parts_mut(out_markers_ptr, n_mk);
            dst.copy_from_slice(&markers[..n_mk]);
        }
        if !out_summary_ptr.is_null() {
            let sm = slice::from_raw_parts_mut(out_summary_ptr, 4);
            sm[0] = sampler.total_length;
            sm[1] = raw_slide;
            sm[2] = steps.len() as f64;
            sm[3] = markers.len() as f64;
        }
        1
    }))
    .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn test_math_euler_roundtrip_and_continuity() {
        for order in 0..6u8 {
            let mut prev: Option<[f64; 3]> = None;
            for step in 0..36 {
                let yaw = -3.0 + (step as f64) * 0.18;
                let q = Quat::from_euler([0.2, -0.15, yaw], order);
                let e = q.to_euler(order, prev);
                if let Some(p) = prev {
                    assert!((e[2] - p[2]).abs() < 0.35, "euler jump at order {order}: {e:?} vs {p:?}");
                }
                let q2 = Quat::from_euler(e, order);
                assert!(q.dot(q2).abs() > 0.99999);
                prev = Some(e);
            }
        }
        let m = Mat4::from_loc_rot_scale(
            Vec3::new(1.2, -3.4, 0.5),
            Quat::from_axis_angle(Vec3::new(0.3, 0.7, 0.5), 1.1),
            Vec3::new(1.0, 1.0, 1.0),
        );
        let prod = m.mul(m.inverse());
        for i in 0..4 {
            for j in 0..4 {
                let exp = if i == j { 1.0 } else { 0.0 };
                assert!((prod.d[i * 4 + j] - exp).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn test_terrain_grid_and_solver_benchmark() {
        // 3200-tri grid (40x40 quads x 2)
        let mut verts = Vec::with_capacity(41 * 41 * 3);
        let mut tris = Vec::with_capacity(40 * 40 * 6);
        for iy in 0..41 {
            for ix in 0..41 {
                let x = -5.0 + (ix as f64) * 0.25;
                let y = 2.0 - (iy as f64) * 0.25;
                let z = 0.05 * x + 0.03 * (-y);
                verts.extend_from_slice(&[x, y, z]);
            }
        }
        for iy in 0..40i32 {
            for ix in 0..40i32 {
                let a = iy * 41 + ix;
                let b = a + 1;
                let c = a + 41;
                let d = c + 1;
                tris.extend_from_slice(&[a, b, d, a, d, c]);
            }
        }
        assert!(cache_put(12345, &verts, &tris));
        let tg = cache_get(12345).unwrap();
        let (hz, _hn) = tg.raycast_down(0.0, -3.0, 1.0).unwrap();
        assert!((hz - 0.09).abs() < 1e-6);

        // Curve 8m Bezier
        let pts = [
            0.0, 0.0, 0.0, -0.5, 0.8, 0.0, 0.5, -0.8, 0.0,
            1.2, -3.0, 0.1, 0.6, -2.1, 0.05, 1.5, -3.8, 0.15,
            -0.8, -6.0, 0.25, -0.1, -5.0, 0.2, -1.2, -7.0, 0.3,
            -2.0, -9.0, 0.4, -1.7, -8.2, 0.35, -2.3, -9.8, 0.45,
        ];
        let sampler = CurveSampler::from_blender_spline(0, false, 4, true, Mat4::IDENTITY, &pts, 64).unwrap();
        assert!(sampler.total_length > 9.0);

        // Synthesize 24-frame biped cycle
        let rest_world = [
            Mat4::IDENTITY,
            Mat4::from_translation(Vec3::new(-0.11, 0.0, 0.0)),
            Mat4::from_translation(Vec3::new(0.11, 0.0, 0.0)),
        ];
        let po = [
            Mat4::IDENTITY,
            Mat4::from_translation(Vec3::new(-0.11, 0.0, 0.0)),
            Mat4::from_translation(Vec3::new(0.11, 0.0, 0.0)),
        ];
        let (_basis, sworld) = synthesize_generic_cycle(
            Mat4::IDENTITY, Vec3::new(0.0, -1.0, 0.0), 0.60, 0.14, 24, 0.72, 0.14, 0.03, 0.025,
            0.0, 1.0,
            2, 0, false, false, &[true, true], &[], &[], &[0.0, 0.5], &rest_world, &po,
        );
        let gd = analyze_cycle(
            &sworld, &rest_world, 3, 2, 24, 1.0, 25.0, 24.0,
            Vec3::new(0.0, -1.0, 0.0), Vec3::new(0.0, -1.0, 0.0),
            0.0, true, 0.015, 1.2, Vec::new(), Vec::new(),
        );

        let frames: Vec<i32> = (1..=240).collect();
        let speed_vals = vec![1.0; 240];
        let facing_vals = vec![0.0; 240];
        let look_pts = vec![Vec3::new(2.0, -3.0, 1.8); 240];
        let look_infl = vec![1.0; 240];
        let bspecs = [
            BoneSolveSpec { space_mode: 0, parent_offset: Mat4::IDENTITY, rot_mode: 6, out_base_ch: 0, is_foot: false, foot_idx: 0, v_fwd_bone: Vec3::new(0.0, -1.0, 0.0), toe_reach: 0.2, heel_reach: 0.08 },
            BoneSolveSpec { space_mode: 1, parent_offset: po[1], rot_mode: 6, out_base_ch: 10, is_foot: true, foot_idx: 0, v_fwd_bone: Vec3::new(0.0, -1.0, 0.0), toe_reach: 0.2, heel_reach: 0.08 },
            BoneSolveSpec { space_mode: 1, parent_offset: po[2], rot_mode: 6, out_base_ch: 20, is_foot: true, foot_idx: 1, v_fwd_bone: Vec3::new(0.0, -1.0, 0.0), toe_reach: 0.2, heel_reach: 0.08 },
        ];
        let mut out_coords = vec![0.0f32; 30 * 480];
        let mut out_active = vec![0u8; 30];
        let mut out_w = vec![0.0f64; 3 * 240 * 16];
        let mut out_dist = vec![0.0f64; 240];

        let t0 = Instant::now();
        let (_raw, steps, _mks) = solve_walk(
            &sampler, Some(tg.as_ref()), &[&gd], &[], Mat4::IDENTITY, &bspecs, &[], false, None,
            &frames, 24.0, true, false, &speed_vals, &facing_vals, &look_pts, &look_infl,
            false, 80.0, true, 0.0, 0.0, 8, 0.0, 0, 0, 0.85, true, 0.14, false, 0.0, true, true,
            1.0, true, 2, 1.0, true, 0.04, 0.25, 0.6, false, 70.0, 120.0, 0.0, 0.0, 0.0, 0.05, true, 0.13,
            0.0, 0.0, 1,
            false, 1.7, &[], &[], &mut out_coords, &mut out_active, &mut out_w, &mut out_dist,
        );
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert!(steps.len() >= 10);
        assert!(elapsed_ms < 10.0, "Native solve took {elapsed_ms:.2}ms");
    }
}

