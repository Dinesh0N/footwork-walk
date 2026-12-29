# SPDX-License-Identifier: GPL-3.0-or-later
"""Per-frame motion planning: speed ramps, pauses, gait blends, facing and turn-in-place."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Optional

import bpy

from . import compat
from .properties import facing_mode_to_degrees


@dataclass
class Corner:
    distance: float
    heading_in: float
    heading_out: float
    angle: float


@dataclass
class MotionPlan:
    dist: list[float]
    phase: list[float]  # continuous cycle phase in cycles (1.0 = one full cycle)
    stand_w: list[float]  # 0 = walking, 1 = fully settled standing pose
    stride_f: list[float]  # 1 = full stride, 0 = stepping in place
    facing: list[float]  # body yaw offset (rad, CCW) relative to travel direction
    heading: list[Optional[float]]  # absolute world heading override (rad) or None
    gait_w: list[list[float]]  # per-frame weights aligned with gait list
    dominant: list[int]
    corners: list[Corner] = field(default_factory=list)
    markers: list[dict] = field(default_factory=list)  # resolved event markers for overlay


def _smoothstep(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * (3.0 - 2.0 * x)


def _quintic(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * x * (10.0 + x * (-15.0 + 6.0 * x))


def _wrap_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def sample_animated_setup_prop(
    scene: bpy.types.Scene,
    setup,
    prop_name: str,
    frames: list[int],
) -> Optional[list[float]]:
    """Evaluate a keyframed setup property (e.g. ``speed_scale``) per frame, or ``None``."""
    ad = scene.animation_data
    if ad is None or ad.action is None:
        return None
    try:
        data_path = f"{setup.path_from_id()}.{prop_name}"
    except Exception:
        return None
    slot = ad.action_slot
    if slot is None:
        slots = [s for s in ad.action.slots if s.target_id_type == "SCENE"]
        slot = slots[0] if slots else None
    bag = compat.get_channelbag(ad.action, slot)
    if bag is None:
        return None
    fc = bag.fcurves.find(data_path)
    if fc is None or len(fc.keyframe_points) == 0:
        return None
    return [float(fc.evaluate(float(f))) for f in frames]


def _heading_at(sampler, s: float) -> float:
    _pos, tan, _curv = sampler._eval_raw(s)
    return math.atan2(tan.y, tan.x)


def detect_corners(sampler, min_angle_deg: float, window: float = 0.5) -> list[Corner]:
    """Find sharp heading changes (> ``min_angle_deg`` within ``window`` metres) along the path."""
    L = sampler.total_length
    if L < max(1.0, 2.0 * window):
        return []
    step = 0.04
    half = 0.5 * window
    thresh = math.radians(min_angle_deg)
    s_vals = []
    s = half
    while s <= L - half:
        s_vals.append(s)
        s += step

    deltas = []
    for s in s_vals:
        d = _wrap_pi(_heading_at(sampler, s + half) - _heading_at(sampler, s - half))
        deltas.append(d)

    corners: list[Corner] = []
    i = 0
    n = len(s_vals)
    while i < n:
        if abs(deltas[i]) < thresh:
            i += 1
            continue
        j = i
        max_d = abs(deltas[i])
        while j + 1 < n and abs(deltas[j + 1]) >= thresh:
            j += 1
            if abs(deltas[j]) > max_d:
                max_d = abs(deltas[j])
        peak_ks = [k for k in range(i, j + 1) if abs(deltas[k]) >= 0.98 * max_d]
        s_c = sum(s_vals[k] for k in peak_ks) / float(len(peak_ks))
        if 0.3 <= s_c <= L - 0.3:
            h_in = _heading_at(sampler, max(0.0, s_c - window))
            h_out = _heading_at(sampler, min(L, s_c + window))
            ang = _wrap_pi(h_out - h_in)
            if abs(ang) >= thresh * 0.9:
                if not corners or s_c - corners[-1].distance > 2.0 * window:
                    corners.append(Corner(s_c, h_in, h_out, ang))
        i = j + 1
    return corners


def _blend_scalar(d: float, base: float, evs: list[tuple[float, float, float]]) -> float:
    v = base
    for d_e, val, b in evs:
        a = _smoothstep((d - (d_e - 0.5 * b)) / max(1e-6, b))
        if a > 0.0:
            v = v * (1.0 - a) + val * a
    return v


def _blend_gait(d: float, n_g: int, evs: list[tuple[float, int, float]]) -> list[float]:
    w = [0.0] * n_g
    w[0] = 1.0
    for d_e, g_idx, b in evs:
        a = _smoothstep((d - (d_e - 0.5 * b)) / max(1e-6, b))
        if a > 0.0:
            w = [x * (1.0 - a) for x in w]
            w[g_idx] += a
    return w


def build_motion_plan(
    scene: bpy.types.Scene,
    setup,
    sampler,
    gait_list: list,
    frames: list[int],
    fps: float,
    stop_at_end: bool,
) -> MotionPlan:
    """Simulate the character's travel along ``sampler`` and return a per-frame plan."""
    from . import gait_library

    n = len(frames)
    dt = 1.0 / fps
    L = sampler.total_length
    primary = gait_list[0][1]
    n_g = len(gait_list)
    key_to_idx = {key: i for i, (key, _a) in enumerate(gait_list)}

    speed_scale_base = max(0.05, float(setup.speed_scale))
    speed_anim = sample_animated_setup_prop(scene, setup, "speed_scale", frames)
    speed_vals = [max(0.05, v) for v in speed_anim] if speed_anim else [speed_scale_base] * n

    base_facing_deg = facing_mode_to_degrees(setup.facing_mode, setup.facing_angle)
    facing_anim = None
    if setup.facing_mode == "CUSTOM":
        facing_anim = sample_animated_setup_prop(scene, setup, "facing_angle", frames)

    start_offset = max(0.0, float(setup.start_offset))
    settle_len = max(0, int(setup.settle_frames))

    # Resolve path events
    pauses: list[tuple[float, int]] = []
    speed_evs: list[tuple[float, float, float]] = []
    gait_evs: list[tuple[float, int, float]] = []
    facing_evs: list[tuple[float, float, float]] = []
    markers: list[dict] = []
    for ev in setup.path_events:
        if not ev.enabled:
            continue
        d_e = float(ev.path_factor) * L
        markers.append({"type": ev.event_type, "distance": d_e})
        if ev.event_type == "PAUSE":
            pauses.append((d_e, int(ev.pause_frames)))
        elif ev.event_type == "SPEED":
            speed_evs.append((d_e, float(ev.speed_multiplier), float(ev.blend_distance)))
        elif ev.event_type == "GAIT":
            key = gait_library.gait_key_for_event(ev)
            if key in key_to_idx:
                gait_evs.append((d_e, key_to_idx[key], float(ev.blend_distance)))
        elif ev.event_type == "FACING":
            deg = facing_mode_to_degrees(ev.facing_mode, ev.facing_angle)
            facing_evs.append((d_e, deg, float(ev.blend_distance)))
    for lst in (speed_evs, gait_evs, facing_evs):
        lst.sort(key=lambda e: e[0])

    plan = MotionPlan(
        dist=[0.0] * n,
        phase=[0.0] * n,
        stand_w=[0.0] * n,
        stride_f=[1.0] * n,
        facing=[0.0] * n,
        heading=[None] * n,
        gait_w=[[1.0] + [0.0] * (n_g - 1) for _ in range(n)],
        dominant=[0] * n,
        markers=markers,
    )

    def facing_at(i: int, d: float) -> float:
        base = facing_anim[i] if facing_anim is not None else base_facing_deg
        return math.radians(_blend_scalar(d, base, facing_evs))

    corners: list[Corner] = []
    if setup.turn_in_place:
        corners = detect_corners(sampler, float(setup.turn_in_place_angle))

    stops: list[dict] = []
    for d_p, hold in pauses:
        if d_p > start_offset + 1e-4 and (sampler.cyclic or d_p < L - 1e-4):
            stops.append({"d": d_p, "kind": "PAUSE", "hold": hold})
    for c in corners:
        if c.distance > start_offset + 0.05:
            turn_frames = int(
                math.ceil(abs(c.angle) / math.radians(max(10.0, setup.turn_in_place_speed)) * fps)
            )
            turn_frames = max(turn_frames, int(round(0.6 * primary.period)))
            stops.append({"d": c.distance, "kind": "TURN", "hold": turn_frames, "corner": c})
    end_d: Optional[float] = None
    if stop_at_end:
        end_d = max(start_offset, L - max(0.0, float(setup.end_offset)))
        stops = [s for s in stops if s["d"] < end_d - 1e-4]
        stops.append({"d": end_d, "kind": "END", "hold": 10 ** 9})
    stops.sort(key=lambda s: s["d"])

    brake_user = max(0.0, float(setup.brake_distance))
    lookahead = float(setup.turn_smoothing) * max(primary.wheelbase, 0.4)
    corner_zone = 0.5 * lookahead + 0.1

    ease_in = max(0, int(setup.ease_in_frames))
    delay = max(0, int(setup.start_delay_frames))
    resume_len = max(ease_in, settle_len, 6)

    def _simulate_motion(speed_mult: float) -> MotionPlan:
        mp = MotionPlan(
            dist=[0.0] * n,
            phase=[0.0] * n,
            stand_w=[0.0] * n,
            stride_f=[1.0] * n,
            facing=[0.0] * n,
            heading=[None] * n,
            gait_w=[[1.0] + [0.0] * (n_g - 1) for _ in range(n)],
            dominant=[0] * n,
            markers=markers,
            corners=corners,
        )
        cur_d = start_offset
        phi = float(setup.phase_offset)
        stop_ptr = 0
        if delay > 0:
            state = "DELAY"
        elif ease_in > 0:
            state = "RAMP"
        else:
            state = "WALK"
        counter = 0
        ramp_len = ease_in if ease_in > 0 else resume_len
        ramp_stand0 = 1.0
        ramp_from_turn = False
        hold_stop: Optional[dict] = None
        hold_stand = 0.0
        entry_stand = 0.0
        finished_corners: set[int] = set()

        for i in range(n):
            d_now = cur_d
            mp.dist[i] = d_now
            mp.phase[i] = phi
            w = _blend_gait(d_now, n_g, gait_evs) if gait_evs else mp.gait_w[i]
            mp.gait_w[i] = w
            mp.dominant[i] = max(range(n_g), key=lambda k: w[k])
            mp.facing[i] = facing_at(i, d_now)
            spd = speed_vals[i] * speed_mult * (_blend_scalar(d_now, 1.0, speed_evs) if speed_evs else 1.0)

            for c_idx, c in enumerate(corners):
                if c.distance - corner_zone <= d_now < c.distance - 1e-6 and c_idx not in finished_corners:
                    mp.heading[i] = c.heading_in
                elif c.distance - 1e-6 <= d_now <= c.distance + corner_zone:
                    mp.heading[i] = c.heading_out if c_idx in finished_corners else c.heading_in

            k_state = 1.0
            stand = 0.0
            stride = 1.0
            advance_phase = True
            move = True

            if state == "DELAY":
                stand = 1.0
                k_state = 0.0
                advance_phase = False
                move = False
                counter += 1
                if counter >= delay:
                    state, counter, ramp_len, ramp_stand0 = "RAMP", 0, (ease_in or resume_len), 1.0
                    ramp_from_turn = False
            elif state == "RAMP":
                a = _quintic(counter / float(max(1, ramp_len)))
                stand = ramp_stand0 * (1.0 - a)
                k_state = max(a, 0.02)
                stride = a if ramp_from_turn else 1.0
                counter += 1
                if counter > ramp_len:
                    state = "WALK"
            elif state == "HOLD":
                if hold_stop is not None and hold_stop["kind"] == "PAUSE":
                    eff_settle = min(settle_len, max(1, hold_stop["hold"] // 2))
                else:
                    eff_settle = settle_len
                a_hold = _quintic(counter / float(eff_settle)) if eff_settle > 0 else 1.0
                hold_stand = entry_stand + (1.0 - entry_stand) * a_hold
                stand = hold_stand
                k_state = 0.0
                advance_phase = False
                move = False
                counter += 1
                if hold_stop is not None and hold_stop["kind"] == "PAUSE" and counter >= hold_stop["hold"]:
                    state, counter, ramp_len, ramp_stand0 = "RAMP", 0, resume_len, hold_stand
                    ramp_from_turn = False
            elif state == "TURN":
                c = hold_stop["corner"]
                a = _quintic(counter / float(max(1, hold_stop["hold"])))
                mp.heading[i] = c.heading_in + c.angle * a
                stride = 0.0
                k_state = 0.0
                move = False
                counter += 1
                if counter >= hold_stop["hold"]:
                    finished_corners.add(corners.index(c))
                    state, counter, ramp_len, ramp_stand0 = "RAMP", 0, resume_len, 0.0
                    ramp_from_turn = True

            k_brake = 1.0
            next_stop = stops[stop_ptr] if stop_ptr < len(stops) else None
            if move and next_stop is not None:
                brake = brake_user
                if next_stop["kind"] == "TURN":
                    brake = max(brake, 0.45)
                r = next_stop["d"] - d_now
                if brake > 1e-4 and r < brake:
                    k_brake = max(0.12, math.sqrt(max(0.0, r) / brake))
                    if next_stop["kind"] == "TURN":
                        stride = min(stride, k_brake)

            mp.stand_w[i] = stand
            mp.stride_f[i] = stride

            phi_now = phi
            cadence_k = math.sqrt(max(0.0, k_state * k_brake))
            inv_period = sum(
                w[g] * gait_list[g][1].fps / float(gait_list[g][1].period) for g in range(n_g)
            )
            if state == "TURN":
                phi += speed_vals[i] * inv_period * dt
            elif advance_phase:
                phi += spd * cadence_k * inv_period * dt

            if move:
                v_inst = 0.0
                for g in range(n_g):
                    if w[g] > 1e-5:
                        ana = gait_list[g][1]
                        u = (phi_now * ana.period) % float(ana.period)
                        i0 = int(math.floor(u))
                        i1 = min(ana.period, i0 + 1)
                        fr = u - i0
                        v_inst += w[g] * (ana.v_char[i0] * (1.0 - fr) + ana.v_char[i1] * fr)
                v_world = max(0.01, v_inst * spd) * k_state * k_brake
                new_d = cur_d + v_world * dt
                if next_stop is not None and new_d >= next_stop["d"]:
                    new_d = next_stop["d"]
                    stop_ptr += 1
                    hold_stop = next_stop
                    entry_stand = stand
                    counter = 0
                    state = "TURN" if next_stop["kind"] == "TURN" else "HOLD"
                cur_d = new_d

        return mp

    if setup.timing_mode == "FIT_RANGE":
        target_end = end_d if end_d is not None else L
        if target_end <= start_offset + 1e-4 or n <= 1:
            return _simulate_motion(1.0)
        lo, hi = 0.002, 200.0
        for _ in range(20):
            mid = 0.5 * (lo + hi)
            cand = _simulate_motion(mid)
            if cand.dist[-1] < target_end - 1e-3:
                lo = mid
            else:
                hi = mid
        return _simulate_motion(hi)

    return _simulate_motion(1.0)

