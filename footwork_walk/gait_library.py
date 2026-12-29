# SPDX-License-Identifier: GPL-3.0-or-later
"""Gait variant library: walk → run → sneak (or custom cycle) blending along the path."""

from __future__ import annotations

import math
from typing import Optional

import bpy
from mathutils import Quaternion

from . import compat, procedural_gait, rig_analyzer

PRIMARY_KEY = "__PRIMARY__"
_GAIT_SIG_PROP = "footwork_gait_sig"

# (stride scale, lift scale, cycle-length scale) applied to the user's gait settings.
# Rigify Human presets already scale stride/lift internally, so only cadence is scaled there.
_VARIANT_SCALES = {
    "BIPED_WALK": (1.00, 1.00, 1.00),
    "HUMAN_STRUT": (1.08, 1.05, 1.00),
    "BIPED_RUN": (1.45, 1.60, 0.66),
    "BIPED_SNEAK": (0.80, 0.75, 1.35),
    "QUAD_WALK": (1.00, 1.00, 1.00),
    "QUAD_TROT": (1.20, 1.30, 0.75),
    "MULTI_ALT": (1.00, 1.00, 1.00),
}


def gait_key_for_event(event) -> Optional[str]:
    """Return the gait library key for a GAIT path event (``None`` if unusable)."""
    if event.gait == "CUSTOM_ACTION":
        if event.gait_action is None:
            return None
        return "ACTION:" + event.gait_action.name
    return "PRESET:" + event.gait


def _variant_signature(arm_obj: bpy.types.Object, setup, preset: str) -> str:
    feet = tuple(s.bone_name for s in setup.foot_bones)
    return repr(
        (
            preset,
            round(float(setup.stride_length), 4),
            round(float(setup.step_height), 4),
            int(setup.cycle_frames),
            round(float(setup.hip_bob), 4),
            round(float(setup.hip_sway), 4),
            round(float(getattr(setup, "crouch_offset", 0.0)), 4),
            round(float(getattr(setup, "spine_twist_amount", 1.0)), 3),
            round(float(getattr(setup, "elbow_bend_deg", 0.0)), 3),
            setup.rigify_arm_mode,
            round(float(setup.arm_swing_amount), 3),
            round(float(setup.arm_spread_deg), 3),
            round(float(setup.foot_roll_amount), 3),
            round(float(setup.torso_lean_deg), 3),
            round(float(setup.step_width_offset), 4),
            round(float(setup.toe_out_deg), 3),
            setup.root_bone,
            feet,
            setup.forward_axis,
            tuple(round(arm_obj.matrix_world[r][c], 4) for r in range(4) for c in range(4)),
        )
    )


def invalidate_rig_variants(arm_obj: Optional[bpy.types.Object]) -> None:
    """Clear cached signature tags on procedural variant actions so live slider edits rebuild them."""
    if arm_obj is None:
        return
    suffix = f"_{arm_obj.name}"
    for act in bpy.data.actions:
        if getattr(act, "library", None) is None and act.name.startswith("FW_Gait_") and act.name.endswith(suffix):
            try:
                if _GAIT_SIG_PROP in act:
                    del act[_GAIT_SIG_PROP]
            except Exception:
                pass


def ensure_variant_action(
    scene: bpy.types.Scene,
    arm_obj: bpy.types.Object,
    setup,
    preset: str,
    force_write_fcurves: bool = False,
) -> bpy.types.Action:
    """Generate (or reuse a cached) procedural cycle for ``preset`` without touching the source."""
    name = f"FW_Gait_{preset}_{arm_obj.name}"
    sig = _variant_signature(arm_obj, setup, preset)
    act = bpy.data.actions.get((name, None))
    if act is not None and getattr(act, "library", None) is not None:
        act = None
    had_curves = False
    if act is not None:
        slot = compat.find_object_slot(act, arm_obj)
        bag = compat.get_channelbag(act, slot)
        had_curves = bag is not None and len(bag.fcurves) > 0
        if had_curves and (not force_write_fcurves) and act.get(_GAIT_SIG_PROP) == sig:
            return act

    is_rigify = rig_analyzer.is_rigify_human_rig(arm_obj)
    s_stride, s_lift, s_cycle = _VARIANT_SCALES.get(preset, (1.0, 1.0, 1.0))

    saved = {
        "gait_preset": setup.gait_preset,
        "stride_length": setup.stride_length,
        "step_height": setup.step_height,
        "cycle_frames": setup.cycle_frames,
    }
    saved_src = setup.source_action
    ad = arm_obj.animation_data
    saved_act = ad.action if ad is not None else None
    saved_slot = ad.action_slot if ad is not None else None

    from . import live_handlers

    live_handlers.push_suppress()
    try:
        setup.gait_preset = preset
        if not is_rigify:
            setup.stride_length = min(10.0, float(saved["stride_length"]) * s_stride)
            setup.step_height = min(3.0, float(saved["step_height"]) * s_lift)
        setup.cycle_frames = max(8, min(240, int(round(int(saved["cycle_frames"]) * s_cycle))))
        act = procedural_gait.generate_procedural_walk_action(
            scene,
            arm_obj,
            setup,
            action_name=name,
            assign_as_source=False,
            prime_cache_name=f"{arm_obj.name}::PRESET:{preset}",
            write_action_fcurves=(force_write_fcurves or not had_curves),
        )
    finally:
        for key, val in saved.items():
            setattr(setup, key, val)
        setup.source_action = saved_src
        if ad is not None and (ad.action != saved_act or ad.action_slot != saved_slot):
            compat.assign_action_to_object(arm_obj, saved_act, slot=saved_slot)
        live_handlers.pop_suppress()

    act[_GAIT_SIG_PROP] = sig
    act.use_fake_user = True
    return act


def collect_gait_analyses(scene: bpy.types.Scene, setup, primary_analysis) -> list:
    """Return ``[(key, analysis)]`` with the primary cycle first, then every gait used by events."""
    from . import footwork_solver

    result = [(PRIMARY_KEY, primary_analysis)]

    arm_obj = setup.armature_object
    seen = {PRIMARY_KEY}
    for ev in setup.path_events:
        if not ev.enabled or ev.event_type != "GAIT":
            continue
        key = gait_key_for_event(ev)
        if key is None or key in seen:
            continue
        seen.add(key)
        if key.startswith("ACTION:"):
            action = ev.gait_action
        else:
            action = ensure_variant_action(scene, arm_obj, setup, key.split(":", 1)[1])
        if action is None:
            continue
        ana = footwork_solver.analyze_source_cycle(
            scene,
            setup,
            source_action=action,
            cache_name=f"{arm_obj.name}::{key}",
            forced_sibling_names=list(primary_analysis.sibling_names),
        )
        result.append((key, ana))
    return result


def _read_fcurve_values(fc, n: int) -> list[float]:
    coords = [0.0] * (2 * len(fc.keyframe_points))
    fc.keyframe_points.foreach_get("co", coords)
    vals = coords[1::2]
    if len(vals) != n:
        return []
    return list(vals)


def _write_fcurve_values(fc, vals: list[float]) -> None:
    coords = [0.0] * (2 * len(fc.keyframe_points))
    fc.keyframe_points.foreach_get("co", coords)
    coords[1::2] = vals
    fc.keyframe_points.foreach_set("co", coords)
    fc.update()


def blend_unsolved_gait_fcurves(
    arm_obj: bpy.types.Object,
    solved_bag,
    solved_set: set[str],
    gait_list: list,
    gait_weights: list[list[float]],
    dominant: list[int],
    phases: list[float],
    frames: list[int],
    settle_weights: list[float],
) -> None:
    """Blend upper-body / prop F-curves of secondary gaits into ``solved_bag`` by per-frame weight."""
    n = len(frames)
    if n == 0 or len(gait_list) < 2:
        return

    # Read primary values (already written into solved_bag)
    acc: dict[tuple[str, int], list[float]] = {}
    fcs: dict[tuple[str, int], object] = {}
    for fc in solved_bag.fcurves:
        bname, suffix = compat.extract_pose_bone_from_data_path(fc.data_path)
        if bname in solved_set and suffix in compat.TRANSFORM_SUFFIXES:
            continue
        vals = _read_fcurve_values(fc, n)
        if vals:
            acc[(fc.data_path, fc.array_index)] = vals
            fcs[(fc.data_path, fc.array_index)] = fc
    if not acc:
        return

    acc_w = [gait_weights[i][0] for i in range(n)]

    for g_idx in range(1, len(gait_list)):
        if max(gait_weights[i][g_idx] for i in range(n)) <= 1e-4:
            continue
        ana = gait_list[g_idx][1]
        g_action = bpy.data.actions.get((ana.action_name, None)) or bpy.data.actions.get(ana.action_name)
        if g_action is None:
            continue
        g_slot = compat.find_object_slot(g_action, arm_obj)
        g_bag = compat.get_channelbag(g_action, g_slot)
        if g_bag is None:
            continue

        tmp_action = bpy.data.actions.new("FW_TMP_GaitBlend")
        try:
            tmp_slot = tmp_action.slots.new("OBJECT", arm_obj.name)
            tmp_bag = compat.ensure_channelbag(tmp_action, tmp_slot)
            per = float(ana.period)
            src_times = [float(ana.src_start) + ((phases[i] * per) % per) for i in range(n)]
            compat.copy_and_loop_unsolved_fcurves(
                g_bag,
                tmp_bag,
                solved_set,
                ana.src_start,
                ana.src_end,
                frames,
                src_times=src_times,
                settle_weights=settle_weights,
                interpolation="LINEAR",
            )
            g_vals: dict[tuple[str, int], list[float]] = {}
            for fc in tmp_bag.fcurves:
                vals = _read_fcurve_values(fc, n)
                if vals:
                    g_vals[(fc.data_path, fc.array_index)] = vals
        finally:
            bpy.data.actions.remove(tmp_action)

        # Quaternion sign alignment per data_path before blending
        quat_paths = {
            dp for (dp, _idx) in acc.keys() if dp.endswith(".rotation_quaternion")
        }
        for dp in quat_paths:
            keys = [(dp, k) for k in range(4)]
            if not all(k in acc and k in g_vals for k in keys):
                continue
            for i in range(n):
                dot = sum(acc[k][i] * g_vals[k][i] for k in keys)
                if dot < 0.0:
                    for k in keys:
                        g_vals[k][i] = -g_vals[k][i]

        for key, vals in acc.items():
            gv = g_vals.get(key)
            if gv is None:
                continue
            is_custom_prop = "[" in key[0].rsplit(".", 1)[-1] or key[0].endswith("]")
            for i in range(n):
                w = gait_weights[i][g_idx]
                if w <= 1e-6:
                    continue
                if is_custom_prop:
                    if dominant[i] == g_idx:
                        vals[i] = gv[i]
                    continue
                alpha = w / max(1e-9, acc_w[i] + w)
                vals[i] = vals[i] * (1.0 - alpha) + gv[i] * alpha

        for i in range(n):
            acc_w[i] += gait_weights[i][g_idx]

    # Re-normalize blended quaternions
    quat_paths = {dp for (dp, _idx) in acc.keys() if dp.endswith(".rotation_quaternion")}
    for dp in quat_paths:
        keys = [(dp, k) for k in range(4)]
        if not all(k in acc for k in keys):
            continue
        prev: Optional[Quaternion] = None
        for i in range(n):
            q = Quaternion([acc[k][i] for k in keys])
            mag = math.sqrt(q.dot(q))
            if mag > 1e-9:
                q = Quaternion([c / mag for c in q])
            else:
                q = Quaternion((1.0, 0.0, 0.0, 0.0))
            if prev is not None and prev.dot(q) < 0.0:
                q = -q
            prev = q
            for c_idx, k in enumerate(keys):
                acc[k][i] = q[c_idx]

    for key, vals in acc.items():
        _write_fcurve_values(fcs[key], vals)
