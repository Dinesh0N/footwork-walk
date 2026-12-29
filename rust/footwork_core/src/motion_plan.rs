// SPDX-License-Identifier: GPL-3.0-or-later
//! Motion planner: ease-in/delay/braking state machine, pauses, gait & facing blends,
//! corner turn-in-place, and terrain/curve adaptive slope pacing.

use crate::curve::{Corner, CurveSampler};
use crate::gait_synth::GaitData;
use crate::math::{quintic_ease, smoothstep};
use crate::terrain::TerrainGrid;

#[derive(Clone, Copy, Debug)]
pub struct PathEventSpec {
    pub event_type: i32, // 0=PAUSE, 1=SPEED, 2=GAIT, 3=FACING
    pub path_factor: f64,
    pub pause_frames: i32,
    pub value: f64, // speed_multiplier or facing_deg
    pub gait_idx: usize,
    pub blend_distance: f64,
}

#[derive(Clone, Copy)]
struct StopPoint {
    d: f64,
    kind: i32, // 0=PAUSE, 1=TURN, 2=END
    hold: i32,
    corner_idx: usize,
}

pub struct MotionPlan {
    pub dist: Vec<f64>,
    pub phase: Vec<f64>,
    pub stand_w: Vec<f64>,
    pub stride_f: Vec<f64>,
    pub facing: Vec<f64>,
    pub heading: Vec<Option<f64>>,
    pub gait_w: Vec<f64>, // flat [i * n_g + g]
    pub dominant: Vec<usize>,
    pub corners: Vec<Corner>,
    pub markers: Vec<(i32, f64)>, // (type, distance)
}

#[inline]
fn blend_scalar(d: f64, base: f64, evs: &[(f64, f64, f64)]) -> f64 {
    let mut v = base;
    for &(d_e, val, b) in evs {
        let a = smoothstep((d - (d_e - 0.5 * b)) / b.max(1e-6));
        if a > 0.0 {
            v = v * (1.0 - a) + val * a;
        }
    }
    v
}

#[inline]
fn blend_gait(d: f64, n_g: usize, evs: &[(f64, usize, f64)], out_w: &mut [f64]) {
    out_w.fill(0.0);
    out_w[0] = 1.0;
    for &(d_e, g_idx, b) in evs {
        let a = smoothstep((d - (d_e - 0.5 * b)) / b.max(1e-6));
        if a > 0.0 {
            for x in out_w.iter_mut() {
                *x *= 1.0 - a;
            }
            if g_idx < n_g {
                out_w[g_idx] += a;
            }
        }
    }
}

#[inline]
fn eval_slope_speed_factor(
    d_now: f64,
    adaptive_slope_speed: f64,
    sampler: &CurveSampler,
    ground_mode: i32, // 0=FLAT, 1=CURVE_Z, 2=TERRAIN_MESH
    terrain: Option<&TerrainGrid>,
    stop_at_end: bool,
    lookahead: f64,
    base_ground_z: f64,
) -> f64 {
    if adaptive_slope_speed <= 1e-4 || ground_mode == 0 || sampler.total_length <= 0.2 {
        return 1.0;
    }
    let ds = 0.35;
    let s0 = if sampler.cyclic { d_now - ds } else { (d_now - ds).max(0.0) };
    let s1 = if sampler.cyclic { d_now + ds } else { (d_now + ds).min(sampler.total_length) };
    let span = (s1 - s0).abs();
    if span < 0.05 {
        return 1.0;
    }
    let cs0 = sampler.sample(s0, stop_at_end, lookahead);
    let cs1 = sampler.sample(s1, stop_at_end, lookahead);
    let mut z0 = cs0.position.z;
    let mut z1 = cs1.position.z;
    if ground_mode == 2 {
        if let Some(tg) = terrain {
            if let Some((hz0, _)) = tg.raycast_down(cs0.position.x, cs0.position.y, cs0.position.z) {
                z0 = hz0;
            }
            if let Some((hz1, _)) = tg.raycast_down(cs1.position.x, cs1.position.y, cs1.position.z) {
                z1 = hz1;
            }
        }
    } else if ground_mode == 0 {
        z0 = base_ground_z;
        z1 = base_ground_z;
    }
    let grade = (z1 - z0) / span; // positive uphill, negative downhill
    // Uphill slows more strongly than gentle downhill; keep within [0.45, 1.15]
    let penalty = if grade >= 0.0 {
        (-2.2 * adaptive_slope_speed * grade).exp()
    } else {
        (-1.1 * adaptive_slope_speed * grade.abs()).exp()
    };
    penalty.clamp(0.45, 1.15)
}

#[allow(clippy::too_many_arguments)]
pub fn build_motion_plan(
    sampler: &CurveSampler,
    terrain: Option<&TerrainGrid>,
    gaits: &[&GaitData],
    events: &[PathEventSpec],
    n_frames: usize,
    fps: f64,
    stop_at_end: bool,
    fit_range_mode: bool,
    speed_vals: &[f64],
    facing_vals_deg: &[f64],
    start_offset: f64,
    end_offset: f64,
    settle_len: i32,
    brake_user: f64,
    ease_in: i32,
    delay: i32,
    turn_smoothing: f64,
    turn_in_place: bool,
    turn_in_place_angle: f64,
    turn_in_place_speed: f64,
    phase_offset: f64,
    adaptive_slope_speed: f64,
    ground_mode: i32,
    base_ground_z: f64,
) -> MotionPlan {
    let l = sampler.total_length;
    let n_g = gaits.len().max(1);

    let mut pauses: Vec<(f64, i32)> = Vec::new();
    let mut speed_evs: Vec<(f64, f64, f64)> = Vec::new();
    let mut gait_evs: Vec<(f64, usize, f64)> = Vec::new();
    let mut facing_evs: Vec<(f64, f64, f64)> = Vec::new();
    let mut markers: Vec<(i32, f64)> = Vec::new();

    for ev in events {
        let d_e = ev.path_factor * l;
        markers.push((ev.event_type, d_e));
        match ev.event_type {
            0 => pauses.push((d_e, ev.pause_frames.max(1))),
            1 => speed_evs.push((d_e, ev.value, ev.blend_distance.max(0.05))),
            2 => {
                if ev.gait_idx < n_g {
                    gait_evs.push((d_e, ev.gait_idx, ev.blend_distance.max(0.05)));
                }
            }
            3 => facing_evs.push((d_e, ev.value, ev.blend_distance.max(0.05))),
            _ => {}
        }
    }
    speed_evs.sort_by(|a, b| a.0.total_cmp(&b.0));
    gait_evs.sort_by(|a, b| a.0.total_cmp(&b.0));
    facing_evs.sort_by(|a, b| a.0.total_cmp(&b.0));

    if fit_range_mode {
        let end_d = if sampler.cyclic {
            start_offset + (l - start_offset - end_offset.max(0.0)).max(0.0)
        } else {
            start_offset.max(l - end_offset.max(0.0))
        };
        if end_d <= start_offset + 1e-5 || n_frames <= 1 {
            return simulate_motion_state_machine(
                sampler, terrain, gaits, &pauses, &speed_evs, &gait_evs, &facing_evs, &markers,
                n_frames, fps, stop_at_end, speed_vals, facing_vals_deg, start_offset, end_offset,
                settle_len, brake_user, ease_in, delay, turn_smoothing, turn_in_place,
                turn_in_place_angle, turn_in_place_speed, phase_offset, adaptive_slope_speed,
                ground_mode, base_ground_z, 1.0,
            );
        }
        let target_idx = if stop_at_end && !sampler.cyclic {
            (n_frames - 1).saturating_sub(settle_len.max(0) as usize).max(1)
        } else {
            n_frames - 1
        };
        let mut lo = 0.002f64;
        let mut hi = 200.0f64;
        for _ in 0..20 {
            let mid = 0.5 * (lo + hi);
            let cand = simulate_motion_state_machine(
                sampler, terrain, gaits, &pauses, &speed_evs, &gait_evs, &facing_evs, &markers,
                n_frames, fps, stop_at_end, speed_vals, facing_vals_deg, start_offset, end_offset,
                settle_len, brake_user, ease_in, delay, turn_smoothing, turn_in_place,
                turn_in_place_angle, turn_in_place_speed, phase_offset, adaptive_slope_speed,
                ground_mode, base_ground_z, mid,
            );
            if stop_at_end && !sampler.cyclic {
                if cand.dist[target_idx] < end_d - 1e-4 {
                    lo = mid;
                } else {
                    hi = mid;
                }
            } else if cand.dist[target_idx] < end_d {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        return simulate_motion_state_machine(
            sampler, terrain, gaits, &pauses, &speed_evs, &gait_evs, &facing_evs, &markers,
            n_frames, fps, stop_at_end, speed_vals, facing_vals_deg, start_offset, end_offset,
            settle_len, brake_user, ease_in, delay, turn_smoothing, turn_in_place,
            turn_in_place_angle, turn_in_place_speed, phase_offset, adaptive_slope_speed,
            ground_mode, base_ground_z, 0.5 * (lo + hi),
        );
    }

    simulate_motion_state_machine(
        sampler, terrain, gaits, &pauses, &speed_evs, &gait_evs, &facing_evs, &markers,
        n_frames, fps, stop_at_end, speed_vals, facing_vals_deg, start_offset, end_offset,
        settle_len, brake_user, ease_in, delay, turn_smoothing, turn_in_place,
        turn_in_place_angle, turn_in_place_speed, phase_offset, adaptive_slope_speed,
        ground_mode, base_ground_z, 1.0,
    )
}

#[allow(clippy::too_many_arguments)]
fn simulate_motion_state_machine(
    sampler: &CurveSampler,
    terrain: Option<&TerrainGrid>,
    gaits: &[&GaitData],
    pauses: &[(f64, i32)],
    speed_evs: &[(f64, f64, f64)],
    gait_evs: &[(f64, usize, f64)],
    facing_evs: &[(f64, f64, f64)],
    markers: &[(i32, f64)],
    n_frames: usize,
    fps: f64,
    stop_at_end: bool,
    speed_vals: &[f64],
    facing_vals_deg: &[f64],
    start_offset: f64,
    end_offset: f64,
    settle_len: i32,
    brake_user: f64,
    ease_in: i32,
    delay: i32,
    turn_smoothing: f64,
    turn_in_place: bool,
    turn_in_place_angle: f64,
    turn_in_place_speed: f64,
    phase_offset: f64,
    adaptive_slope_speed: f64,
    ground_mode: i32,
    base_ground_z: f64,
    speed_mult: f64,
) -> MotionPlan {
    let dt = 1.0 / fps.max(1.0);
    let l = sampler.total_length;
    let n_g = gaits.len().max(1);
    let primary = gaits[0];
    let mut gait_w = vec![0.0; n_frames * n_g];
    for i in 0..n_frames {
        gait_w[i * n_g] = 1.0;
    }

    let mut plan = MotionPlan {
        dist: vec![0.0; n_frames],
        phase: vec![0.0; n_frames],
        stand_w: vec![0.0; n_frames],
        stride_f: vec![1.0; n_frames],
        facing: vec![0.0; n_frames],
        heading: vec![None; n_frames],
        gait_w,
        dominant: vec![0; n_frames],
        corners: Vec::new(),
        markers: markers.to_vec(),
    };

    let corners = if turn_in_place {
        sampler.detect_corners(turn_in_place_angle, 0.5)
    } else {
        Vec::new()
    };
    plan.corners = corners.clone();

    let mut stops: Vec<StopPoint> = Vec::new();
    for &(d_p, hold) in pauses {
        if d_p > start_offset + 1e-4 && (sampler.cyclic || d_p < l - 1e-4) {
            stops.push(StopPoint { d: d_p, kind: 0, hold, corner_idx: 0 });
        }
    }
    for (ci, c) in corners.iter().enumerate() {
        if c.distance > start_offset + 0.05 {
            let tf = (c.angle.abs() / turn_in_place_speed.max(10.0).to_radians() * fps).ceil() as i32;
            let tf = tf.max((0.6 * (primary.period as f64)).round() as i32);
            stops.push(StopPoint { d: c.distance, kind: 1, hold: tf, corner_idx: ci });
        }
    }
    if stop_at_end {
        let end_d = start_offset.max(l - end_offset.max(0.0));
        stops.retain(|s| s.d < end_d - 1e-4);
        stops.push(StopPoint { d: end_d, kind: 2, hold: 1_000_000_000, corner_idx: 0 });
    }
    stops.sort_by(|a, b| a.d.total_cmp(&b.d));

    let lookahead = turn_smoothing * primary.wheelbase.max(0.4);
    let corner_zone = 0.5 * lookahead + 0.1;
    let resume_len = ease_in.max(settle_len).max(6);

    let mut cur_d = start_offset;
    let mut phi = phase_offset;
    let mut stop_ptr = 0usize;
    let mut state = if delay > 0 { 0i32 } else if ease_in > 0 { 1 } else { 2 }; // 0=DELAY, 1=RAMP, 2=WALK, 3=HOLD, 4=TURN
    let mut counter = 0i32;
    let mut ramp_len = if ease_in > 0 { ease_in } else { resume_len };
    let mut ramp_stand0 = 1.0;
    let mut ramp_from_turn = false;
    let mut hold_stop: Option<StopPoint> = None;
    let mut hold_stand;
    let mut entry_stand = 0.0;
    let mut finished_corners = vec![false; corners.len()];
    let mut tmp_w = vec![0.0; n_g];

    for i in 0..n_frames {
        let d_now = cur_d;
        plan.dist[i] = d_now;
        plan.phase[i] = phi;
        if !gait_evs.is_empty() {
            blend_gait(d_now, n_g, gait_evs, &mut tmp_w);
            let dst = &mut plan.gait_w[i * n_g..(i + 1) * n_g];
            dst.copy_from_slice(&tmp_w);
            let mut dom = 0usize;
            for (g_i, &wv) in tmp_w.iter().enumerate() {
                if wv > tmp_w[dom] {
                    dom = g_i;
                }
            }
            plan.dominant[i] = dom;
        } else {
            tmp_w[0] = 1.0;
            for g in 1..n_g {
                tmp_w[g] = 0.0;
            }
        }
        plan.facing[i] = blend_scalar(d_now, facing_vals_deg[i], facing_evs).to_radians();
        let slope_k = eval_slope_speed_factor(
            d_now,
            adaptive_slope_speed,
            sampler,
            ground_mode,
            terrain,
            stop_at_end,
            lookahead,
            base_ground_z,
        );
        let spd = speed_vals[i] * speed_mult * slope_k * if !speed_evs.is_empty() {
            blend_scalar(d_now, 1.0, speed_evs)
        } else {
            1.0
        };

        for (c_idx, c) in corners.iter().enumerate() {
            if c.distance - corner_zone <= d_now && d_now < c.distance - 1e-6 && !finished_corners[c_idx] {
                plan.heading[i] = Some(c.heading_in);
            } else if c.distance - 1e-6 <= d_now && d_now <= c.distance + corner_zone {
                plan.heading[i] = Some(if finished_corners[c_idx] { c.heading_out } else { c.heading_in });
            }
        }

        let mut k_state = 1.0;
        let mut stand = 0.0;
        let mut stride = 1.0;
        let mut advance_phase = true;
        let mut mv = true;

        match state {
            0 => {
                // DELAY
                stand = 1.0;
                k_state = 0.0;
                advance_phase = false;
                mv = false;
                counter += 1;
                if counter >= delay {
                    state = 1;
                    counter = 0;
                    ramp_len = if ease_in > 0 { ease_in } else { resume_len };
                    ramp_stand0 = 1.0;
                    ramp_from_turn = false;
                }
            }
            1 => {
                // RAMP
                let a = quintic_ease((counter as f64) / (ramp_len.max(1) as f64));
                stand = ramp_stand0 * (1.0 - a);
                k_state = a.max(0.02);
                stride = if ramp_from_turn { a } else { 1.0 };
                counter += 1;
                if counter > ramp_len {
                    state = 2;
                }
            }
            3 => {
                // HOLD
                let eff_settle = if let Some(hs) = hold_stop {
                    if hs.kind == 0 { settle_len.min((hs.hold / 2).max(1)) } else { settle_len }
                } else {
                    settle_len
                };
                let a_hold = if eff_settle > 0 {
                    quintic_ease((counter as f64) / (eff_settle as f64))
                } else {
                    1.0
                };
                hold_stand = entry_stand + (1.0 - entry_stand) * a_hold;
                stand = hold_stand;
                k_state = 0.0;
                advance_phase = false;
                mv = false;
                counter += 1;
                if let Some(hs) = hold_stop {
                    if hs.kind == 0 && counter >= hs.hold {
                        state = 1;
                        counter = 0;
                        ramp_len = resume_len;
                        ramp_stand0 = hold_stand;
                        ramp_from_turn = false;
                    }
                }
            }
            4 => {
                // TURN
                if let Some(hs) = hold_stop {
                    let c = corners[hs.corner_idx];
                    let a = quintic_ease((counter as f64) / (hs.hold.max(1) as f64));
                    plan.heading[i] = Some(c.heading_in + c.angle * a);
                    stride = 0.0;
                    k_state = 0.0;
                    mv = false;
                    counter += 1;
                    if counter >= hs.hold {
                        finished_corners[hs.corner_idx] = true;
                        state = 1;
                        counter = 0;
                        ramp_len = resume_len;
                        ramp_stand0 = 0.0;
                        ramp_from_turn = true;
                    }
                }
            }
            _ => {}
        }

        let mut k_brake = 1.0;
        let next_stop = stops.get(stop_ptr).copied();
        if mv {
            if let Some(ns) = next_stop {
                let brake = if ns.kind == 1 { brake_user.max(0.45) } else { brake_user };
                let r = ns.d - d_now;
                if brake > 1e-4 && r < brake {
                    k_brake = (r.max(0.0) / brake).sqrt().max(0.12);
                    if ns.kind == 1 {
                        stride = stride.min(k_brake);
                    }
                }
            }
        }

        plan.stand_w[i] = stand;
        plan.stride_f[i] = stride;

        let phi_now = phi;
        let cadence_k = (k_state * k_brake).max(0.0).sqrt();
        let mut inv_period = 0.0;
        for g in 0..n_g {
            inv_period += tmp_w[g] * gaits[g].fps / (gaits[g].period.max(1) as f64);
        }
        if state == 4 {
            phi += speed_vals[i] * inv_period * dt;
        } else if advance_phase {
            phi += spd * cadence_k * inv_period * dt;
        }

        if mv {
            let mut v_inst = 0.0;
            for g in 0..n_g {
                if tmp_w[g] > 1e-5 {
                    v_inst += tmp_w[g] * gaits[g].sample_v_char(phi_now);
                }
            }
            let v_world = (v_inst * spd).max(0.01) * k_state * k_brake;
            let mut new_d = cur_d + v_world * dt;
            if let Some(ns) = next_stop {
                if new_d >= ns.d {
                    new_d = ns.d;
                    stop_ptr += 1;
                    hold_stop = Some(ns);
                    entry_stand = stand;
                    counter = 0;
                    state = if ns.kind == 1 { 4 } else { 3 };
                }
            }
            cur_d = new_d;
        }
    }

    plan
}
