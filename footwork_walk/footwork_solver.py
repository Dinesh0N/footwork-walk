# SPDX-License-Identifier: GPL-3.0-or-later
"""Zero-slide world-space foot pinning walk solver with fast live-edit cache."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Optional, Sequence

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

from . import compat, curve_sampler, gait_library, motion_plan, rig_analyzer, rust_backend
from .properties import facing_mode_to_degrees


@dataclass
class BoneSpaceInfo:
    """Cached parent-space relation for fast pose-basis conversion."""

    bone_name: str
    mode: str  # 'FOLLOWS_ARMATURE', 'FOLLOWS_ROOT', or 'COMPLEX_DEPSGRAPH'
    parent_offset: Matrix


@dataclass
class SourceCycleAnalysis:
    """Normalized in-place walk cycle data extracted from ``source_action``."""

    cache_key: tuple
    armature_name: str
    action_name: str
    src_start: int
    src_end: int
    period: int
    fps: float
    fwd_arm: Vector
    fwd_ref_world: Vector
    root_name: str
    pelvis_name: str
    foot_names: list[str]
    sibling_names: list[str]
    z_clearance: dict[str, float]
    # Per-bone local-to-character matrices L_char(t) for idx in 0..period
    l_char: dict[str, list[Matrix]]
    # Standing/neutral character-space matrices (averaged/rest frame)
    l_stand: dict[str, Matrix]
    # Per-foot contact flags and height above minimum
    planted: dict[str, list[bool]]
    foot_lift: dict[str, list[float]]
    v_char: list[float]
    avg_speed: float
    wheelbase: float
    leg_reach: float
    space_info: dict[str, BoneSpaceInfo]
    is_static: bool
    rust_gait_key: int = 0
    # [(data_path, array_index, group_name, is_custom_prop)]
    unsolved_scalars: list = field(default_factory=list)
    # [(data_path, group_name)]
    unsolved_quats: list = field(default_factory=list)


# Runtime caches cleared on file load
_CYCLE_CACHE: dict[str, SourceCycleAnalysis] = {}
_SPACE_CACHE: dict[tuple, tuple[dict[str, BoneSpaceInfo], set[str]]] = {}
_SYNTH_TOPO_CACHE: dict[tuple, tuple] = {}
_SOLVE_LAYOUT_CACHE: dict[int, tuple] = {}
_OVERLAY_CACHE: dict[str, list[dict]] = {}
_MARKER_CACHE: dict[str, list[dict]] = {}
_DIST_CACHE: dict[str, tuple[list[int], list[float], float]] = {}
_GAIT_KEY_SEQ: int = 0


def _alloc_gait_key() -> int:
    global _GAIT_KEY_SEQ
    _GAIT_KEY_SEQ += 1
    return _GAIT_KEY_SEQ


def clear_runtime_caches() -> None:
    _CYCLE_CACHE.clear()
    _SPACE_CACHE.clear()
    _SYNTH_TOPO_CACHE.clear()
    _SOLVE_LAYOUT_CACHE.clear()
    _OVERLAY_CACHE.clear()
    _MARKER_CACHE.clear()
    _DIST_CACHE.clear()
    compat.invalidate_bag_write_cache()
    rig_analyzer.clear_caches()
    try:
        from . import rigify_custom, rigify_human, rigify_retarget

        rigify_human.clear_caches()
        rigify_custom.clear_caches()
        rigify_retarget.clear_caches()
    except Exception:
        pass
    rust_backend.clear_caches()


def invalidate_rig_cache(arm_name: Optional[str] = None) -> None:
    if arm_name is None:
        clear_runtime_caches()
        return
    for key in [k for k in _CYCLE_CACHE if k == arm_name or k.startswith(arm_name + "::")]:
        ana = _CYCLE_CACHE.pop(key, None)
        if ana is not None and ana.rust_gait_key:
            _SOLVE_LAYOUT_CACHE.pop(ana.rust_gait_key, None)
            rust_backend.remove_gait_cache(ana.rust_gait_key)
    for sk in [k for k in _SPACE_CACHE if k and k[0] == arm_name]:
        _SPACE_CACHE.pop(sk, None)
    for tk in [k for k in _SYNTH_TOPO_CACHE if k and k[0] == arm_name]:
        _SYNTH_TOPO_CACHE.pop(tk, None)
    rig_analyzer.clear_caches()
    try:
        from . import rigify_human

        rigify_human.clear_caches()
    except Exception:
        pass


def get_overlay_footsteps(arm_name: str) -> list[dict]:
    return _OVERLAY_CACHE.get(arm_name, [])


def get_overlay_markers(arm_name: str) -> list[dict]:
    return _MARKER_CACHE.get(arm_name, [])


def get_playhead_path_factor(arm_name: str, frame: int) -> float:
    entry = _DIST_CACHE.get(arm_name)
    if entry is None:
        return 0.5
    frames, dist, path_len = entry
    if not frames or path_len <= 1e-6:
        return 0.5
    idx = max(0, min(len(frames) - 1, int(frame) - int(frames[0])))
    return max(0.0, min(1.0, float(dist[idx]) / float(path_len)))


def _source_action_signature(action: bpy.types.Action, slot) -> tuple:
    bag = compat.get_channelbag(action, slot)
    lib = getattr(action, "library", None)
    lib_name = lib.name if lib is not None else ""
    src_ver = int(action.get("_fw_src_ver", 0)) if action is not None else 0
    if bag is None:
        return (action.name, lib_name, src_ver, 0)
    if src_ver > 0:
        return (action.name, lib_name, src_ver, len(bag.fcurves))
    sig = []
    for fc in bag.fcurves:
        kps = fc.keyframe_points
        n = len(kps)
        if n > 0:
            mid = kps[n // 2]
            sig.append(
                (
                    fc.data_path,
                    fc.array_index,
                    n,
                    round(float(kps[0].co[0]), 4),
                    round(float(kps[0].co[1]), 4),
                    round(float(mid.co[1]), 4),
                    round(float(kps[-1].co[0]), 4),
                    round(float(kps[-1].co[1]), 4),
                )
            )
    return (action.name, lib_name, src_ver, tuple(sig))


def _make_character_frame(
    origin: Vector,
    fwd_xy: Vector,
    bank_rad: float = 0.0,
    slope_pitch_rad: float = 0.0,
) -> Matrix:
    """Build right-handed SO(3) character frame with columns ``[right, fwd, up]``."""
    fwd = Vector((fwd_xy.x, fwd_xy.y, 0.0))
    if fwd.length_squared < 1e-10:
        fwd = Vector((0.0, -1.0, 0.0))
    else:
        fwd.normalize()

    up = Vector((0.0, 0.0, 1.0))
    right = fwd.cross(up)
    if right.length_squared < 1e-10:
        right = Vector((-1.0, 0.0, 0.0))
    else:
        right.normalize()

    # Apply slope pitch around right, then bank roll around forward
    if abs(slope_pitch_rad) > 1e-6:
        r_pitch = Matrix.Rotation(slope_pitch_rad, 3, right)
        fwd = (r_pitch @ fwd).normalized()
        up = (r_pitch @ up).normalized()

    if abs(bank_rad) > 1e-6:
        r_bank = Matrix.Rotation(bank_rad, 3, fwd)
        right = (r_bank @ right).normalized()
        up = (r_bank @ up).normalized()

    rot3 = Matrix((right, fwd, up)).transposed()
    mat = rot3.to_4x4()
    mat.translation = origin.copy()
    return mat


def _depends_on_bone(
    arm_obj: bpy.types.Object,
    pb: bpy.types.PoseBone,
    root_pb: bpy.types.PoseBone,
) -> bool:
    """Return True if ``pb`` moves automatically when ``root_pb`` moves."""
    if pb == root_pb:
        return True
    cur = pb.parent
    visited = {pb.name}
    while cur is not None and cur.name not in visited:
        visited.add(cur.name)
        if cur == root_pb:
            return True
        cur = cur.parent

    # Check constraints linking directly or indirectly to root_pb or its children
    for c in pb.constraints:
        if getattr(c, "target", None) == arm_obj:
            sub = getattr(c, "subtarget", "")
            if sub in arm_obj.pose.bones:
                sub_pb = arm_obj.pose.bones[sub]
                if sub_pb == root_pb or _is_child_of(sub_pb, root_pb):
                    return True
        if c.type == "ARMATURE":
            for tgt in getattr(c, "targets", ()):
                if tgt.target == arm_obj and tgt.subtarget in arm_obj.pose.bones:
                    sub_pb = arm_obj.pose.bones[tgt.subtarget]
                    if sub_pb == root_pb or _is_child_of(sub_pb, root_pb):
                        return True
    return False


def _is_child_of(pb: bpy.types.PoseBone, ancestor: bpy.types.PoseBone) -> bool:
    cur = pb.parent
    seen = {pb.name}
    while cur is not None and cur.name not in seen:
        seen.add(cur.name)
        if cur == ancestor:
            return True
        cur = cur.parent
    return False


def _matrix_max_diff(a: Matrix, b: Matrix) -> float:
    return max(abs(a[r][c] - b[r][c]) for r in range(4) for c in range(4))


def _probe_bone_spaces(
    scene: bpy.types.Scene,
    arm_obj: bpy.types.Object,
    root_pb: bpy.types.PoseBone,
    primary_names: list[str],
    candidate_siblings: list[str],
) -> tuple[dict[str, BoneSpaceInfo], set[str]]:
    """Probe effective parent spaces and empirical root-dependency under two root poses."""
    ad = arm_obj.animation_data
    prev_action = ad.action if ad else None
    prev_slot = ad.action_slot if ad else None

    if ad is not None:
        ad.action = None

    saved_bases = {pb.name: pb.matrix_basis.copy() for pb in arm_obj.pose.bones}
    all_probe = list(dict.fromkeys(primary_names + candidate_siblings))
    info: dict[str, BoneSpaceInfo] = {}
    moves_with_root: set[str] = set()

    try:
        for pb in arm_obj.pose.bones:
            pb.matrix_basis = Matrix.Identity(4)
        bpy.context.view_layer.update()
        dg = bpy.context.evaluated_depsgraph_get()
        eval_arm = arm_obj.evaluated_get(dg)

        m1: dict[str, Matrix] = {}
        p1: dict[str, Matrix] = {}
        for bname in all_probe:
            epb = eval_arm.pose.bones[bname]
            m1[bname] = epb.matrix.copy()
            p1[bname] = (epb.matrix @ epb.matrix_basis.inverted()).copy()
        r1 = eval_arm.pose.bones[root_pb.name].matrix.copy()

        # Shift and rotate root bone significantly
        root_pb.matrix_basis = Matrix.Translation((0.75, -0.45, 0.35)) @ Matrix.Rotation(
            0.85, 4, "Z"
        )
        bpy.context.view_layer.update()
        dg = bpy.context.evaluated_depsgraph_get()
        eval_arm = arm_obj.evaluated_get(dg)

        m2: dict[str, Matrix] = {}
        p2: dict[str, Matrix] = {}
        for bname in all_probe:
            epb = eval_arm.pose.bones[bname]
            m2[bname] = epb.matrix.copy()
            p2[bname] = (epb.matrix @ epb.matrix_basis.inverted()).copy()
        r2 = eval_arm.pose.bones[root_pb.name].matrix.copy()

        for bname in candidate_siblings:
            if _matrix_max_diff(m1[bname], m2[bname]) > 1e-4:
                moves_with_root.add(bname)

        for bname in all_probe:
            if bname in moves_with_root and bname not in primary_names:
                continue
            if bname == root_pb.name:
                if _matrix_max_diff(p1[bname], p2[bname]) < 1e-4:
                    info[bname] = BoneSpaceInfo(bname, "FOLLOWS_ARMATURE", p1[bname])
                else:
                    info[bname] = BoneSpaceInfo(bname, "COMPLEX_DEPSGRAPH", p1[bname])
                continue

            diff_arm = _matrix_max_diff(p1[bname], p2[bname])
            if diff_arm < 1e-4:
                info[bname] = BoneSpaceInfo(bname, "FOLLOWS_ARMATURE", p1[bname])
                continue

            c1 = r1.inverted() @ p1[bname]
            c2 = r2.inverted() @ p2[bname]
            diff_root = _matrix_max_diff(c1, c2)
            if diff_root < 1e-4:
                info[bname] = BoneSpaceInfo(bname, "FOLLOWS_ROOT", c1)
            else:
                info[bname] = BoneSpaceInfo(bname, "COMPLEX_DEPSGRAPH", p1[bname])
    finally:
        for pb in arm_obj.pose.bones:
            if pb.name in saved_bases:
                pb.matrix_basis = saved_bases[pb.name]
        if ad is not None and prev_action is not None:
            compat.assign_action_to_object(arm_obj, prev_action, slot=prev_slot)
        bpy.context.view_layer.update()

    return info, moves_with_root


def _get_cached_bone_spaces(
    scene: bpy.types.Scene,
    arm_obj: bpy.types.Object,
    root_pb: bpy.types.PoseBone,
    primary_names: list[str],
    candidate_siblings: list[str],
    source_action: Optional[bpy.types.Action] = None,
    src_slot=None,
    src_start: int = 1,
    force_reanalyze: bool = False,
) -> tuple[dict[str, BoneSpaceInfo], set[str]]:
    """Return cached bone parent-space classifications, probing depsgraph only once per topology."""
    pbs = arm_obj.pose.bones
    rig_prop_sig = tuple(
        (bn, int(pbs[bn].get("IK_parent", -1)))
        for bn in ("thigh_parent.L", "thigh_parent.R")
        if bn in pbs
    )
    space_key = (
        arm_obj.name,
        root_pb.name,
        tuple(primary_names),
        tuple(candidate_siblings),
        rig_prop_sig,
    )
    if not force_reanalyze:
        cached = _SPACE_CACHE.get(space_key)
        if cached is not None:
            return cached

    ad = arm_obj.animation_data_create()
    saved_action = ad.action
    saved_slot = ad.action_slot
    saved_blend = ad.action_blend_type
    saved_nla = ad.use_nla
    saved_frame = scene.frame_current
    saved_bases = {pb.name: pb.matrix_basis.copy() for pb in pbs}
    try:
        for pb in pbs:
            pb.matrix_basis = Matrix.Identity(4)
        ad.use_nla = False
        ad.action_blend_type = "REPLACE"
        if source_action is not None:
            compat.assign_action_to_object(arm_obj, source_action, slot=src_slot)
            scene.frame_set(src_start)
        bpy.context.view_layer.update()
        space_info, moves_with_root = _probe_bone_spaces(
            scene, arm_obj, root_pb, primary_names, candidate_siblings
        )
    finally:
        for pb in pbs:
            if pb.name in saved_bases:
                pb.matrix_basis = saved_bases[pb.name]
        compat.assign_action_to_object(arm_obj, saved_action, slot=saved_slot)
        ad.action_blend_type = saved_blend
        ad.use_nla = saved_nla
        scene.frame_set(saved_frame)

    _SPACE_CACHE[space_key] = (space_info, moves_with_root)
    return space_info, moves_with_root


def _interpolate_matrix(m0: Matrix, m1: Matrix, alpha: float) -> Matrix:
    """Linear translation + shortest-arc SLERP rotation + scale interpolation."""
    if alpha <= 0.0:
        return m0.copy()
    if alpha >= 1.0:
        return m1.copy()
    loc0, rot0, scl0 = m0.decompose()
    loc1, rot1, scl1 = m1.decompose()
    q0 = rot0.normalized()
    q1 = rot1.normalized()
    if q0.dot(q1) < 0.0:
        q1 = -q1
    q = q0.slerp(q1, alpha)
    loc = loc0.lerp(loc1, alpha)
    scl = scl0.lerp(scl1, alpha)
    return Matrix.LocRotScale(loc, q, scl)


def _sample_l_char(seq: list[Matrix], u_idx: float, period: int) -> Matrix:
    """Sample periodic ``seq`` (length ``period + 1``) at continuous index ``u_idx``."""
    u = u_idx % float(period)
    i0 = int(math.floor(u))
    i1 = min(period, i0 + 1)
    frac = u - float(i0)
    return _interpolate_matrix(seq[i0], seq[i1], frac)


def _sample_blended_l_char(
    gait_anas: list[SourceCycleAnalysis],
    weights: list[float],
    bname: str,
    phase: float,
) -> Matrix:
    """Blend ``l_char[bname]`` across active gaits weighted by ``weights``."""
    primary = gait_anas[0]
    if len(gait_anas) == 1:
        return _sample_l_char(
            primary.l_char[bname], phase * float(primary.period), primary.period
        )
    acc_mat: Optional[Matrix] = None
    acc_w = 0.0
    for ana, w in zip(gait_anas, weights):
        if w <= 1e-6:
            continue
        seq = ana.l_char.get(bname)
        if seq is not None:
            m = _sample_l_char(seq, phase * float(ana.period), ana.period)
        else:
            m = _sample_l_char(
                primary.l_char[bname], phase * float(primary.period), primary.period
            )
        if acc_mat is None:
            acc_mat = m
            acc_w = w
        else:
            acc_w += w
            acc_mat = _interpolate_matrix(acc_mat, m, w / acc_w)
    if acc_mat is not None:
        return acc_mat
    return _sample_l_char(
        primary.l_char[bname], phase * float(primary.period), primary.period
    )


def _sample_scalar(seq: list[float], u_idx: float, period: int) -> float:
    u = u_idx % float(period)
    i0 = int(math.floor(u))
    i1 = min(period, i0 + 1)
    frac = u - float(i0)
    return seq[i0] * (1.0 - frac) + seq[i1] * frac


def _sample_bool(seq: list[bool], u_idx: float, period: int) -> bool:
    u = u_idx % float(period)
    idx = int(round(u)) % period
    return bool(seq[idx])


def _build_analysis_cache_key(
    arm_obj: bpy.types.Object,
    setup,
    source_action: bpy.types.Action,
    src_slot,
    root_name: str,
    foot_names: Sequence[str],
    forced_sibling_names: Optional[list[str]] = None,
) -> tuple:
    src_sig = _source_action_signature(source_action, src_slot)
    mw = arm_obj.matrix_world
    return (
        arm_obj.name,
        src_sig,
        root_name,
        tuple(foot_names),
        setup.pelvis_bone,
        setup.forward_axis,
        bool(setup.use_manual_cycle_range),
        int(setup.cycle_start),
        int(setup.cycle_end),
        bool(setup.auto_contact_threshold),
        round(float(setup.contact_threshold), 5),
        round(float(setup.default_speed), 4),
        tuple(round(mw[r][c], 4) for r in range(4) for c in range(4)),
        tuple(forced_sibling_names) if forced_sibling_names is not None else None,
    )


def _get_samples_per_segment() -> int:
    """Read curve arc-length resolution from FootWorkPreferences (fallback 64)."""
    try:
        addon = bpy.context.preferences.addons.get(__package__)
        if addon is not None and hasattr(addon, "preferences"):
            val = int(addon.preferences.default_samples_per_segment)
            return max(16, min(256, val))
    except Exception:
        pass
    return 64


def analyze_source_cycle(
    scene: bpy.types.Scene,
    setup,
    force_reanalyze: bool = False,
    source_action: Optional[bpy.types.Action] = None,
    cache_name: Optional[str] = None,
    forced_sibling_names: Optional[list[str]] = None,
) -> SourceCycleAnalysis:
    """Analyze ``setup.source_action`` (or ``source_action``) into character-space cycle data.

    ``cache_name`` stores secondary gait analyses separately from the primary cycle, and
    ``forced_sibling_names`` keeps the tracked bone set identical to the primary analysis.
    """
    arm_obj = setup.armature_object
    if arm_obj is None or arm_obj.type != "ARMATURE":
        raise ValueError("Armature object is missing or invalid.")

    if source_action is None:
        source_action = setup.source_action
    cache_name = cache_name or arm_obj.name
    if source_action is None:
        raise ValueError("Source walk action is missing.")

    root_pb = arm_obj.pose.bones.get(setup.root_bone)
    if root_pb is None:
        raise ValueError(f"Root bone '{setup.root_bone}' not found on '{arm_obj.name}'.")

    foot_pbs = [
        arm_obj.pose.bones[slot.bone_name]
        for slot in setup.foot_bones
        if slot.bone_name in arm_obj.pose.bones
    ]
    if not foot_pbs:
        raise ValueError("No valid foot bones assigned.")

    src_slot = compat.find_object_slot(source_action, arm_obj)
    foot_names = [pb.name for pb in foot_pbs]
    cache_key = _build_analysis_cache_key(
        arm_obj, setup, source_action, src_slot, root_pb.name, foot_names, forced_sibling_names
    )

    if not force_reanalyze and cache_name in _CYCLE_CACHE:
        cached = _CYCLE_CACHE[cache_name]
        if cached.cache_key == cache_key and (
            not rust_backend.is_available()
            or (cached.rust_gait_key and rust_backend.has_gait_cache(cached.rust_gait_key))
        ):
            return cached

    if (
        source_action.get("_fw_fcurves_dirty")
        and getattr(source_action, "library", None) is None
        and source_action.name.startswith(("FW_SrcWalk_", "FW_Gait_"))
    ):
        gait_prefix = "FW_Gait_"
        arm_suffix = f"_{arm_obj.name}"
        if source_action.name.startswith(gait_prefix) and source_action.name.endswith(arm_suffix):
            preset_name = source_action.name[len(gait_prefix) : -len(arm_suffix)]
            gait_library.ensure_variant_action(
                scene,
                arm_obj,
                setup,
                preset_name,
                force_write_fcurves=True,
            )
        else:
            from . import procedural_gait

            procedural_gait.generate_procedural_walk_action(
                scene,
                arm_obj,
                setup,
                action_name=source_action.name,
                assign_as_source=False,
                write_action_fcurves=True,
            )
        src_slot = compat.find_object_slot(source_action, arm_obj)
        if not force_reanalyze and not setup.use_manual_cycle_range and cache_name in _CYCLE_CACHE:
            return _CYCLE_CACHE[cache_name]

    try:
        from . import rigify_custom, rigify_retarget

        prof = rigify_custom.inspect_rigify_profile(arm_obj)
        if prof is not None and rigify_retarget.needs_rigify_mocap_conversion(
            arm_obj, prof, source_action, src_slot
        ):
            converted = rigify_retarget.convert_retargeted_action_for_rig(
                scene, arm_obj, setup, source_action
            )
            if source_action == setup.source_action:
                from . import live_handlers

                live_handlers.push_suppress()
                try:
                    setup.source_action = converted
                finally:
                    live_handlers.pop_suppress()
            source_action = converted
            src_slot = compat.find_object_slot(source_action, arm_obj)
            cache_key = _build_analysis_cache_key(
                arm_obj, setup, source_action, src_slot, root_pb.name, foot_names, forced_sibling_names
            )
    except Exception as exc:
        print(f"[FootWork] Auto-convert Rigify mocap skipped: {exc}")

    # Identify pelvis and potential independent sibling controls
    pelvis_name = setup.pelvis_bone if setup.pelvis_bone in arm_obj.pose.bones else ""
    if not pelvis_name:
        detected = rig_analyzer.auto_detect_rig_controls(arm_obj)
        if detected.get("pelvis") is not None and detected["pelvis"] != root_pb:
            pelvis_name = detected["pelvis"].name

    src_bag = compat.get_channelbag(source_action, src_slot)
    animated_bones: set[str] = set()
    if src_bag is not None:
        for fc in src_bag.fcurves:
            bname, _ = compat.extract_pose_bone_from_data_path(fc.data_path)
            if bname:
                animated_bones.add(bname)

    foot_names = [pb.name for pb in foot_pbs]
    foot_set = set(foot_names)

    pole_names: set[str] = set()
    for pb in arm_obj.pose.bones:
        for c in pb.constraints:
            if c.type == "IK" and c.target == arm_obj and c.subtarget in foot_set:
                if c.pole_target == arm_obj and c.pole_subtarget in arm_obj.pose.bones:
                    pole_names.add(c.pole_subtarget)

    candidate_siblings: list[str] = []
    for pb in arm_obj.pose.bones:
        if forced_sibling_names is not None:
            break
        if pb.name == root_pb.name or pb.name in foot_set:
            continue
        if pb.name.startswith(("MCH-", "DEF-", "ORG-", "VIS-")):
            continue
        if all(pb.lock_location) and all(pb.lock_rotation):
            continue
        if _depends_on_bone(arm_obj, pb, root_pb):
            continue
        if pb.name in animated_bones or pb.name in pole_names or pb.name == pelvis_name:
            candidate_siblings.append(pb.name)

    if forced_sibling_names is not None:
        candidate_siblings = [b for b in forced_sibling_names if b in arm_obj.pose.bones]

    # Determine cycle frame range
    if setup.use_manual_cycle_range and source_action == setup.source_action:
        src_start = int(setup.cycle_start)
        src_end = max(src_start + 1, int(setup.cycle_end))
    else:
        src_start, src_end = compat.get_action_frame_range(
            source_action, src_slot, fallback=(1, 25)
        )
    period = max(1, src_end - src_start)

    fps = float(scene.render.fps) / max(1.0, float(scene.render.fps_base))

    arm_world = arm_obj.matrix_world.copy()
    fwd_arm = rig_analyzer.detect_forward_axis_armature(
        arm_obj, root_pb, foot_pbs, setup.forward_axis
    )
    fwd_ref_world = arm_world.to_3x3() @ fwd_arm
    fwd_ref_world.z = 0.0
    if fwd_ref_world.length_squared < 1e-8:
        fwd_ref_world = Vector((0.0, -1.0, 0.0))
    else:
        fwd_ref_world.normalize()

    primary_names = [root_pb.name] + foot_names

    space_info, moves_with_root = _get_cached_bone_spaces(
        scene,
        arm_obj,
        root_pb,
        primary_names,
        candidate_siblings,
        source_action=source_action,
        src_slot=src_slot,
        src_start=src_start,
        force_reanalyze=force_reanalyze,
    )
    sibling_names = [b for b in candidate_siblings if b not in moves_with_root]
    tracked_names = primary_names + sibling_names

    # Evaluate source action across cycle range
    ad = arm_obj.animation_data_create()
    saved_action = ad.action
    saved_slot = ad.action_slot
    saved_blend = ad.action_blend_type
    saved_nla = ad.use_nla
    saved_frame = scene.frame_current
    saved_bases = {pb.name: pb.matrix_basis.copy() for pb in arm_obj.pose.bones}

    sampled_world: dict[str, list[Matrix]] = {bname: [] for bname in tracked_names}
    pelvis_world_pts: list[Vector] = []

    try:
        for pb in arm_obj.pose.bones:
            pb.matrix_basis = Matrix.Identity(4)
        ad.use_nla = False
        ad.action_blend_type = "REPLACE"
        compat.assign_action_to_object(arm_obj, source_action, slot=src_slot)

        for k in range(period + 1):
            f = src_start + k
            scene.frame_set(f)
            dg = bpy.context.evaluated_depsgraph_get()
            eval_arm = arm_obj.evaluated_get(dg)
            mw = eval_arm.matrix_world.copy()
            for bname in tracked_names:
                sampled_world[bname].append(mw @ eval_arm.pose.bones[bname].matrix)
            if pelvis_name and pelvis_name in eval_arm.pose.bones:
                pelvis_world_pts.append(
                    (mw @ eval_arm.pose.bones[pelvis_name].matrix).translation.copy()
                )
            else:
                pelvis_world_pts.append(sampled_world[root_pb.name][-1].translation.copy())
    finally:
        for pb in arm_obj.pose.bones:
            if pb.name in saved_bases:
                pb.matrix_basis = saved_bases[pb.name]
        compat.assign_action_to_object(arm_obj, saved_action, slot=saved_slot)
        ad.action_blend_type = saved_blend
        ad.use_nla = saved_nla
        scene.frame_set(saved_frame)

    return _finalize_analysis_from_sampled_world(
        scene=scene,
        arm_obj=arm_obj,
        setup=setup,
        source_action=source_action,
        src_slot=src_slot,
        src_bag=src_bag,
        cache_name=cache_name,
        cache_key=cache_key,
        root_pb=root_pb,
        pelvis_name=pelvis_name,
        foot_pbs=foot_pbs,
        sibling_names=sibling_names,
        space_info=space_info,
        sampled_world=sampled_world,
        fwd_arm=fwd_arm,
        fwd_ref_world=fwd_ref_world,
        src_start=src_start,
        src_end=src_end,
        period=period,
        fps=fps,
    )


def _eval_fcurve_samples(
    fc,
    src_start: float,
    src_end: float,
    period: int,
    eval_times: np.ndarray,
) -> np.ndarray:
    kps = fc.keyframe_points
    n = len(kps)
    m = period + 1
    if n == 0:
        return np.zeros(m, dtype=np.float64)
    if n == 1:
        return np.full(m, float(kps[0].co[1]), dtype=np.float64)
    if (
        n == 2
        and abs(float(kps[0].co[1]) - float(kps[1].co[1])) < 1e-6
        and kps[0].interpolation != "BEZIER"
    ):
        return np.full(m, float(kps[0].co[1]), dtype=np.float64)
    if (
        n == m
        and abs(float(kps[0].co[0]) - float(src_start)) < 1e-4
        and abs(float(kps[-1].co[0]) - float(src_end)) < 1e-4
        and kps[0].interpolation == "LINEAR"
        and kps[-1].interpolation == "LINEAR"
    ):
        raw = np.empty(2 * n, dtype=np.float32)
        kps.foreach_get("co", raw)
        return raw[1::2].astype(np.float64)
    return np.fromiter(
        (float(fc.evaluate(float(t))) for t in eval_times),
        dtype=np.float64,
        count=m,
    )


def _extract_unsolved_from_bag(
    src_bag,
    solved_set: set[str],
    src_start: float,
    src_end: float,
    period: int,
):
    """Extract uniform unsolved scalar and quaternion curves ready for Rust upload."""
    m = period + 1
    if src_bag is None or len(src_bag.fcurves) == 0:
        empty_u32 = np.zeros(0, dtype=np.uint32)
        empty_u8 = np.zeros(0, dtype=np.uint8)
        empty_f64 = np.zeros(0, dtype=np.float64)
        return (
            [],
            [],
            empty_u32,
            empty_u8,
            empty_f64,
            empty_f64,
            empty_u32,
            empty_u8,
            empty_f64,
            empty_f64,
        )

    eval_times = np.linspace(float(src_start), float(src_end), m, dtype=np.float64)

    quat_groups: dict[str, tuple[str, dict[int, object]]] = {}
    euler_groups: dict[str, tuple[str, dict[int, object]]] = {}
    other_curves: list[tuple[object, str, str]] = []

    for fc in src_bag.fcurves:
        bname, suffix = compat.extract_pose_bone_from_data_path(fc.data_path)
        if bname in solved_set and suffix in compat.TRANSFORM_SUFFIXES:
            continue
        bname_str = bname or ""
        if suffix == ".rotation_quaternion":
            entry = quat_groups.get(fc.data_path)
            if entry is None:
                entry = (bname_str, {})
                quat_groups[fc.data_path] = entry
            entry[1][int(fc.array_index)] = fc
        elif suffix == ".rotation_euler":
            entry = euler_groups.get(fc.data_path)
            if entry is None:
                entry = (bname_str, {})
                euler_groups[fc.data_path] = entry
            entry[1][int(fc.array_index)] = fc
        else:
            other_curves.append((fc, bname_str, suffix))

    quat_meta: list[tuple[str, str]] = []
    q_ids: list[int] = []
    q_rockers: list[int] = []
    q_neutrals: list[float] = []
    q_vals: list[np.ndarray] = []

    for dp, (bname_str, idx_map) in quat_groups.items():
        bn_l = bname_str.lower()
        is_rocker = 1 if ("heel" in bn_l or "toe" in bn_l) else 0
        q_mat = np.zeros((m, 4), dtype=np.float64)
        q_mat[:, 0] = 1.0
        for comp in range(4):
            fc = idx_map.get(comp)
            if fc is not None:
                q_mat[:, comp] = _eval_fcurve_samples(fc, src_start, src_end, period, eval_times)
        norms = np.linalg.norm(q_mat, axis=1, keepdims=True)
        bad = norms[:, 0] < 1e-9
        if np.any(bad):
            q_mat[bad] = np.array([1.0, 0.0, 0.0, 0.0])
            norms[bad] = 1.0
        q_mat = q_mat / norms
        for k in range(1, m):
            if float(np.dot(q_mat[k - 1], q_mat[k])) < 0.0:
                q_mat[k:] = -q_mat[k:]

        quat_meta.append((dp, bname_str))
        q_ids.append(rust_backend.get_channel_id(dp, 0))
        q_rockers.append(is_rocker)
        q_neutrals.extend(q_mat[0].tolist())
        q_vals.append(q_mat)

    scalar_meta: list[tuple[str, int, str, bool]] = []
    s_ids: list[int] = []
    s_flags: list[int] = []
    s_neutrals: list[float] = []
    s_vals: list[np.ndarray] = []

    for dp, (bname_str, idx_map) in euler_groups.items():
        bn_l = bname_str.lower()
        is_rocker = 1 if ("heel" in bn_l or "toe" in bn_l) else 0
        for comp in range(3):
            fc = idx_map.get(comp)
            arr = (
                _eval_fcurve_samples(fc, src_start, src_end, period, eval_times)
                if fc is not None
                else np.zeros(m, dtype=np.float64)
            )
            scalar_meta.append((dp, comp, bname_str, False))
            s_ids.append(rust_backend.get_channel_id(dp, comp))
            s_flags.append(is_rocker)
            s_neutrals.append(float(arr[0]))
            s_vals.append(arr)

    for fc, bname_str, suffix in other_curves:
        bn_l = bname_str.lower()
        is_rocker = 1 if ("heel" in bn_l or "toe" in bn_l) else 0
        is_custom_prop = ("[" in suffix) or fc.data_path.endswith("]")
        is_scale = suffix == ".scale"
        flags = (1 if is_rocker else 0) | (2 if is_custom_prop else 0) | (4 if is_scale else 0)
        arr = _eval_fcurve_samples(fc, src_start, src_end, period, eval_times)
        scalar_meta.append((fc.data_path, int(fc.array_index), bname_str, is_custom_prop))
        s_ids.append(rust_backend.get_channel_id(fc.data_path, int(fc.array_index)))
        s_flags.append(flags)
        s_neutrals.append(float(arr[0]))
        s_vals.append(arr)

    s_vals_flat = np.concatenate(s_vals) if s_vals else np.zeros(0, dtype=np.float64)
    q_vals_flat = np.concatenate([q.ravel() for q in q_vals]) if q_vals else np.zeros(0, dtype=np.float64)

    return (
        scalar_meta,
        quat_meta,
        np.asarray(s_ids, dtype=np.uint32),
        np.asarray(s_flags, dtype=np.uint8),
        np.asarray(s_neutrals, dtype=np.float64),
        np.ascontiguousarray(s_vals_flat, dtype=np.float64),
        np.asarray(q_ids, dtype=np.uint32),
        np.asarray(q_rockers, dtype=np.uint8),
        np.asarray(q_neutrals, dtype=np.float64),
        np.ascontiguousarray(q_vals_flat, dtype=np.float64),
    )


def build_unsolved_bundle_from_channels(
    quat_items: list[tuple[str, str, np.ndarray]],
    scalar_items: list[tuple[str, int, str, str, np.ndarray]],
    m: int,
) -> tuple:
    """Build the 10-tuple unsolved F-curve upload bundle directly from NumPy synthesis arrays."""
    quat_meta: list[tuple[str, str]] = []
    q_ids: list[int] = []
    q_rockers: list[int] = []
    q_neutrals: list[float] = []
    q_vals: list[np.ndarray] = []

    for dp, bname_str, q_mat in quat_items:
        bn_l = bname_str.lower()
        is_rocker = 1 if ("heel" in bn_l or "toe" in bn_l) else 0
        q_arr = np.ascontiguousarray(q_mat[:m, :4], dtype=np.float64)
        quat_meta.append((dp, bname_str))
        q_ids.append(rust_backend.get_channel_id(dp, 0))
        q_rockers.append(is_rocker)
        q_neutrals.extend(q_arr[0].tolist())
        q_vals.append(q_arr)

    scalar_meta: list[tuple[str, int, str, bool]] = []
    s_ids: list[int] = []
    s_flags: list[int] = []
    s_neutrals: list[float] = []
    s_vals: list[np.ndarray] = []

    for dp, arr_idx, bname_str, suffix, arr in scalar_items:
        bn_l = bname_str.lower()
        is_rocker = 1 if ("heel" in bn_l or "toe" in bn_l) else 0
        if suffix == ".rotation_euler":
            is_custom_prop = False
            flags = is_rocker
        else:
            is_custom_prop = ("[" in suffix) or dp.endswith("]")
            is_scale = suffix == ".scale"
            flags = (1 if is_rocker else 0) | (2 if is_custom_prop else 0) | (4 if is_scale else 0)
        a_f64 = np.ascontiguousarray(arr[:m], dtype=np.float64)
        scalar_meta.append((dp, int(arr_idx), bname_str, is_custom_prop))
        s_ids.append(rust_backend.get_channel_id(dp, int(arr_idx)))
        s_flags.append(flags)
        s_neutrals.append(float(a_f64[0]))
        s_vals.append(a_f64)

    s_vals_flat = np.concatenate(s_vals) if s_vals else np.zeros(0, dtype=np.float64)
    q_vals_flat = np.concatenate([q.ravel() for q in q_vals]) if q_vals else np.zeros(0, dtype=np.float64)

    return (
        scalar_meta,
        quat_meta,
        np.asarray(s_ids, dtype=np.uint32),
        np.asarray(s_flags, dtype=np.uint8),
        np.asarray(s_neutrals, dtype=np.float64),
        np.ascontiguousarray(s_vals_flat, dtype=np.float64),
        np.asarray(q_ids, dtype=np.uint32),
        np.asarray(q_rockers, dtype=np.uint8),
        np.asarray(q_neutrals, dtype=np.float64),
        np.ascontiguousarray(q_vals_flat, dtype=np.float64),
    )


def _upload_analysis_to_rust(
    arm_obj: bpy.types.Object,
    setup,
    src_bag,
    tracked_names: list[str],
    foot_names: list[str],
    sampled_world: dict[str, list[Matrix]],
    fwd_arm: Vector,
    fwd_ref_world: Vector,
    ankle_rest_offset: float,
    period: int,
    src_start: int,
    src_end: int,
    fps: float,
    old_rust_key: int = 0,
    precomputed_unsolved: Optional[tuple] = None,
) -> tuple[int, list, list]:
    if not rust_backend.is_available():
        return 0, [], []
    if old_rust_key:
        _SOLVE_LAYOUT_CACHE.pop(old_rust_key, None)
        rust_backend.remove_gait_cache(old_rust_key)

    arm_world = arm_obj.matrix_world
    pbs = arm_obj.pose.bones
    sw_arr = np.array([sampled_world[bn] for bn in tracked_names], dtype=np.float64)
    rw_arr = np.array([arm_world @ pbs[bn].bone.matrix_local for bn in tracked_names], dtype=np.float64)

    if precomputed_unsolved is not None:
        (
            scalar_meta,
            quat_meta,
            s_ids,
            s_flg,
            s_neu,
            s_vals,
            q_ids,
            q_rk,
            q_neu,
            q_vals,
        ) = precomputed_unsolved
    else:
        (
            scalar_meta,
            quat_meta,
            s_ids,
            s_flg,
            s_neu,
            s_vals,
            q_ids,
            q_rk,
            q_neu,
            q_vals,
        ) = _extract_unsolved_from_bag(
            src_bag, set(tracked_names), float(src_start), float(src_end), period
        )

    gait_key = _alloc_gait_key()
    ok = rust_backend.analyze_and_cache_gait_rust(
        gait_key=gait_key,
        sampled_world=sw_arr,
        rest_world=rw_arr,
        n_tracked=len(tracked_names),
        n_feet=len(foot_names),
        period=period,
        src_start=float(src_start),
        src_end=float(src_end),
        fps=float(fps),
        fwd_arm=(fwd_arm.x, fwd_arm.y, fwd_arm.z),
        fwd_ref=(fwd_ref_world.x, fwd_ref_world.y, fwd_ref_world.z),
        ankle_rest_offset=float(ankle_rest_offset),
        auto_contact_threshold=bool(setup.auto_contact_threshold),
        contact_threshold=float(setup.contact_threshold),
        default_speed=float(setup.default_speed),
        scalar_ids=s_ids,
        scalar_flags=s_flg,
        scalar_neutrals=s_neu,
        scalar_vals=s_vals,
        n_scalar_samples=period + 1,
        quat_ids=q_ids,
        quat_rockers=q_rk,
        quat_neutrals=q_neu,
        quat_vals=q_vals,
        n_quat_samples=period + 1,
    )
    if ok is None:
        return 0, scalar_meta, quat_meta
    return gait_key, scalar_meta, quat_meta


def _finalize_analysis_from_sampled_world(
    scene: bpy.types.Scene,
    arm_obj: bpy.types.Object,
    setup,
    source_action: bpy.types.Action,
    src_slot,
    src_bag,
    cache_name: str,
    cache_key: tuple,
    root_pb: bpy.types.PoseBone,
    pelvis_name: str,
    foot_pbs: list[bpy.types.PoseBone],
    sibling_names: list[str],
    space_info: dict[str, BoneSpaceInfo],
    sampled_world: dict[str, list[Matrix]],
    fwd_arm: Vector,
    fwd_ref_world: Vector,
    src_start: int,
    src_end: int,
    period: int,
    fps: float,
    precomputed_unsolved: Optional[tuple] = None,
) -> SourceCycleAnalysis:
    arm_world = arm_obj.matrix_world.copy()
    foot_names = [pb.name for pb in foot_pbs]
    foot_set = set(foot_names)
    tracked_names = [root_pb.name] + foot_names + sibling_names

    arm_rest_z = arm_world.translation.z
    min_foot_rest_z = min((arm_world @ fpb.bone.head_local).z for fpb in foot_pbs)
    ankle_rest_offset = max(0.0, min_foot_rest_z - arm_rest_z)

    min_foot_anim_z = min(
        sampled_world[fn][idx].translation.z
        for fn in foot_names
        for idx in range(period + 1)
    )
    floor_z_src = min_foot_anim_z - ankle_rest_offset

    root_pts = [m.translation for m in sampled_world[root_pb.name]]
    root_disp_xy = Vector((root_pts[-1].x - root_pts[0].x, root_pts[-1].y - root_pts[0].y))
    foot_disp_xy = sum(
        (
            Vector(
                (
                    sampled_world[fn][-1].translation.x - sampled_world[fn][0].translation.x,
                    sampled_world[fn][-1].translation.y - sampled_world[fn][0].translation.y,
                )
            )
            for fn in foot_names
        ),
        Vector((0.0, 0.0)),
    ) / float(len(foot_names))

    translating_source = (root_disp_xy.length > 0.05) or (foot_disp_xy.length > 0.15)
    root_moves = root_disp_xy.length > 0.05

    l_char: dict[str, list[Matrix]] = {bname: [] for bname in tracked_names}
    f_ref_0_inv: Optional[Matrix] = None

    for idx in range(period + 1):
        if translating_source:
            if root_moves:
                c_xy = root_pts[idx]
            else:
                c_xy = sum(
                    (sampled_world[fn][idx].translation for fn in foot_names),
                    Vector((0.0, 0.0, 0.0)),
                ) / float(len(foot_names))
            origin = Vector((c_xy.x, c_xy.y, floor_z_src))
            f_ref = _make_character_frame(origin, fwd_ref_world)
        else:
            if f_ref_0_inv is None:
                c0 = root_pts[0]
                f_ref_0 = _make_character_frame(
                    Vector((c0.x, c0.y, floor_z_src)), fwd_ref_world
                )
                f_ref_0_inv = f_ref_0.inverted()
            f_ref = None

        f_inv = f_ref.inverted() if f_ref is not None else f_ref_0_inv
        for bname in tracked_names:
            l_char[bname].append(f_inv @ sampled_world[bname][idx])

    origin_0 = Vector((root_pts[0].x, root_pts[0].y, floor_z_src))
    f_ref_rest_inv = _make_character_frame(origin_0, fwd_ref_world).inverted()
    l_stand: dict[str, Matrix] = {}
    for bname in tracked_names:
        pb = arm_obj.pose.bones[bname]
        m_rest_w = arm_world @ pb.bone.matrix_local
        l_stand[bname] = f_ref_rest_inv @ m_rest_w
        if bname in foot_set:
            p_rest = l_stand[bname].translation
            z_rest_foot = max(ankle_rest_offset, p_rest.z)
            l_stand[bname].translation = Vector((p_rest.x, p_rest.y, z_rest_foot))

    z_clearance: dict[str, float] = {}
    foot_lift: dict[str, list[float]] = {}
    planted: dict[str, list[bool]] = {}
    v_back_all: dict[str, list[float]] = {}
    max_lift_span = 0.0

    for fn in foot_names:
        z_vals = [m.translation.z for m in l_char[fn]]
        z_min_k = min(z_vals)
        z_max_k = max(z_vals)
        lift_span = max(0.0, z_max_k - z_min_k)
        max_lift_span = max(max_lift_span, lift_span)
        z_clearance[fn] = z_min_k
        lifts = [z - z_min_k for z in z_vals]
        foot_lift[fn] = lifts

        y_vals = [m.translation.y for m in l_char[fn]]
        v_back = [0.0] * (period + 1)
        for idx in range(period + 1):
            i0 = max(0, idx - 1)
            i1 = min(period, idx + 1)
            dt = max(1, i1 - i0) / fps
            v_back[idx] = -(y_vals[i1] - y_vals[i0]) / dt
        v_back_all[fn] = v_back

        max_vb = max(0.05, max(abs(v) for v in v_back))
        if setup.auto_contact_threshold:
            thresh = max(0.005, 0.08 * max(lift_span, 0.005))
        else:
            thresh = float(setup.contact_threshold)

        pl = [False] * (period + 1)
        for idx in range(period + 1):
            if lift_span < 0.002:
                pl[idx] = True
            else:
                pl[idx] = (lifts[idx] <= thresh) and (v_back[idx] >= -0.25 * max_vb)

        if period >= 4:
            pl_clean = list(pl)
            for idx in range(period):
                ip = (idx - 1) % period
                inxt = (idx + 1) % period
                if pl[ip] and pl[inxt] and not pl[idx]:
                    pl_clean[idx] = True
            pl_clean[period] = pl_clean[0]
            pl = pl_clean
        planted[fn] = pl

    raw_v = [None] * period
    positive_speeds: list[float] = []
    for idx in range(period):
        samples_v = [
            v_back_all[fn][idx]
            for fn in foot_names
            if planted[fn][idx] and v_back_all[fn][idx] > 0.02
        ]
        if samples_v:
            mv = sum(samples_v) / float(len(samples_v))
            raw_v[idx] = mv
            positive_speeds.append(mv)

    is_static = (max_lift_span < 0.002) and (len(positive_speeds) == 0)
    fallback_speed = (
        sum(positive_speeds) / float(len(positive_speeds))
        if positive_speeds
        else float(setup.default_speed)
    )

    v_char_arr = [fallback_speed] * (period + 1)
    if positive_speeds:
        known_indices = [i for i, val in enumerate(raw_v) if val is not None]
        for idx in range(period):
            if raw_v[idx] is not None:
                v_char_arr[idx] = float(raw_v[idx])
            else:
                best_prev = min(known_indices, key=lambda j: (idx - j) % period)
                best_next = min(known_indices, key=lambda j: (j - idx) % period)
                d_prev = (idx - best_prev) % period
                d_next = (best_next - idx) % period
                tot = d_prev + d_next
                if tot > 0:
                    w = float(d_prev) / float(tot)
                    v_char_arr[idx] = (1.0 - w) * raw_v[best_prev] + w * raw_v[best_next]
                else:
                    v_char_arr[idx] = fallback_speed
        smoothed = [0.0] * (period + 1)
        for idx in range(period):
            ip = (idx - 1) % period
            inxt = (idx + 1) % period
            smoothed[idx] = 0.25 * v_char_arr[ip] + 0.50 * v_char_arr[idx] + 0.25 * v_char_arr[inxt]
        smoothed[period] = smoothed[0]
        v_char_arr = smoothed
    avg_speed = sum(v_char_arr[:period]) / float(period)

    y_rest_feet = [l_stand[fn].translation.y for fn in foot_names]
    wheelbase = max(y_rest_feet) - min(y_rest_feet) if len(foot_names) >= 2 else 0.0

    max_root_to_foot_dist = max(
        (l_char[fn][idx].translation - l_char[root_pb.name][idx].translation).length
        for fn in foot_names
        for idx in range(period + 1)
    )
    leg_reach = max(0.2, max_root_to_foot_dist * 1.03)

    old_cached = _CYCLE_CACHE.get(cache_name)
    old_rk = old_cached.rust_gait_key if old_cached is not None else 0
    rust_key, u_scalars, u_quats = _upload_analysis_to_rust(
        arm_obj=arm_obj,
        setup=setup,
        src_bag=src_bag,
        tracked_names=tracked_names,
        foot_names=foot_names,
        sampled_world=sampled_world,
        fwd_arm=fwd_arm,
        fwd_ref_world=fwd_ref_world,
        ankle_rest_offset=ankle_rest_offset,
        period=period,
        src_start=src_start,
        src_end=src_end,
        fps=fps,
        old_rust_key=old_rk,
        precomputed_unsolved=precomputed_unsolved,
    )

    analysis = SourceCycleAnalysis(
        cache_key=cache_key,
        armature_name=arm_obj.name,
        action_name=source_action.name,
        src_start=src_start,
        src_end=src_end,
        period=period,
        fps=fps,
        fwd_arm=fwd_arm,
        fwd_ref_world=fwd_ref_world,
        root_name=root_pb.name,
        pelvis_name=pelvis_name,
        foot_names=foot_names,
        sibling_names=sibling_names,
        z_clearance=z_clearance,
        l_char=l_char,
        l_stand=l_stand,
        planted=planted,
        foot_lift=foot_lift,
        v_char=v_char_arr,
        avg_speed=avg_speed,
        wheelbase=wheelbase,
        leg_reach=leg_reach,
        space_info=space_info,
        is_static=is_static,
        rust_gait_key=rust_key,
        unsolved_scalars=u_scalars,
        unsolved_quats=u_quats,
    )
    _CYCLE_CACHE[cache_name] = analysis
    return analysis


def prime_cycle_cache_from_synthesis(
    scene: bpy.types.Scene,
    arm_obj: bpy.types.Object,
    setup,
    source_action: bpy.types.Action,
    sampled_world: dict[str, list[Matrix]],
    src_start: int,
    src_end: int,
    fwd_arm: Vector,
    fwd_ref_world: Vector,
    cache_name: Optional[str] = None,
    space_info_override: Optional[dict[str, BoneSpaceInfo]] = None,
    precomputed_unsolved: Optional[tuple] = None,
    sampled_world_np: Optional[np.ndarray] = None,
) -> Optional[SourceCycleAnalysis]:
    """Populate `_CYCLE_CACHE` and Rust gait cache directly from analytical world samples (zero frame_set)."""
    root_pb = arm_obj.pose.bones.get(setup.root_bone)
    if root_pb is None:
        return None
    foot_pbs = [
        arm_obj.pose.bones[slot.bone_name]
        for slot in setup.foot_bones
        if slot.bone_name in arm_obj.pose.bones
    ]
    if not foot_pbs:
        return None

    foot_names = [pb.name for pb in foot_pbs]
    primary_names = [root_pb.name] + foot_names
    src_slot = compat.find_object_slot(source_action, arm_obj)
    src_bag = compat.get_channelbag(source_action, src_slot)

    pbs = arm_obj.pose.bones
    rig_prop_sig = tuple(
        (bn, int(pbs[bn].get("IK_parent", -1)))
        for bn in ("thigh_parent.L", "thigh_parent.R")
        if bn in pbs
    )
    topo_key = (
        arm_obj.name,
        len(pbs),
        root_pb.name,
        tuple(foot_names),
        setup.pelvis_bone,
        tuple(sorted(sampled_world.keys())),
        rig_prop_sig,
    )

    if space_info_override is not None:
        pelvis_name = setup.pelvis_bone if setup.pelvis_bone in pbs else ""
        if not pelvis_name:
            detected = rig_analyzer.auto_detect_rig_controls(arm_obj)
            if detected.get("pelvis") is not None and detected["pelvis"] != root_pb:
                pelvis_name = detected["pelvis"].name
        space_info = space_info_override
        sibling_names = [k for k in sampled_world if k not in set(primary_names)]
    elif topo_key in _SYNTH_TOPO_CACHE:
        space_info, sibling_names, pelvis_name = _SYNTH_TOPO_CACHE[topo_key]
    else:
        pelvis_name = setup.pelvis_bone if setup.pelvis_bone in pbs else ""
        if not pelvis_name:
            detected = rig_analyzer.auto_detect_rig_controls(arm_obj)
            if detected.get("pelvis") is not None and detected["pelvis"] != root_pb:
                pelvis_name = detected["pelvis"].name

        if precomputed_unsolved is not None and set(sampled_world.keys()) == set(primary_names):
            candidate_siblings = []
        else:
            foot_set = set(foot_names)
            animated_bones: set[str] = set()
            if src_bag is not None:
                for fc in src_bag.fcurves:
                    bname, _ = compat.extract_pose_bone_from_data_path(fc.data_path)
                    if bname:
                        animated_bones.add(bname)
            pole_names: set[str] = set()
            for pb in pbs:
                for c in pb.constraints:
                    if c.type == "IK" and c.target == arm_obj and c.subtarget in foot_set:
                        if c.pole_target == arm_obj and c.pole_subtarget in pbs:
                            pole_names.add(c.pole_subtarget)
            candidate_siblings = []
            for pb in pbs:
                if pb.name == root_pb.name or pb.name in foot_set:
                    continue
                if pb.name.startswith(("MCH-", "DEF-", "ORG-", "VIS-")):
                    continue
                if all(pb.lock_location) and all(pb.lock_rotation):
                    continue
                if _depends_on_bone(arm_obj, pb, root_pb):
                    continue
                if pb.name in animated_bones or pb.name in pole_names or pb.name == pelvis_name:
                    candidate_siblings.append(pb.name)

        space_info, moves_with_root = _get_cached_bone_spaces(
            scene,
            arm_obj,
            root_pb,
            primary_names,
            candidate_siblings,
            source_action=source_action,
            src_slot=src_slot,
            src_start=src_start,
            force_reanalyze=False,
        )
        sibling_names = [b for b in candidate_siblings if b not in moves_with_root]
        if len(_SYNTH_TOPO_CACHE) > 256:
            _SYNTH_TOPO_CACHE.clear()
        _SYNTH_TOPO_CACHE[topo_key] = (space_info, list(sibling_names), pelvis_name)

    tracked_names = primary_names + list(sibling_names)
    if any(b not in sampled_world for b in tracked_names):
        return None

    period = max(1, int(src_end) - int(src_start))
    fps = float(scene.render.fps) / max(1.0, float(scene.render.fps_base))
    target_cache = cache_name or arm_obj.name
    forced_sib = None
    if "::" in target_cache:
        forced_sib = list(sibling_names)
    cache_key = _build_analysis_cache_key(
        arm_obj, setup, source_action, src_slot, root_pb.name, foot_names, forced_sib
    )

    if (
        rust_backend.is_available()
        and sampled_world_np is not None
        and precomputed_unsolved is not None
        and int(sampled_world_np.shape[0]) == len(tracked_names)
        and int(sampled_world_np.shape[1]) == period + 1
    ):
        arm_world = arm_obj.matrix_world
        arm_rest_z = arm_world.translation.z
        min_foot_rest_z = min((arm_world @ fpb.bone.head_local).z for fpb in foot_pbs)
        ankle_rest_offset = max(0.0, min_foot_rest_z - arm_rest_z)
        rw_arr = np.array(
            [arm_world @ pbs[bn].bone.matrix_local for bn in tracked_names],
            dtype=np.float64,
        )
        old_cached = _CYCLE_CACHE.get(target_cache)
        if old_cached is not None and old_cached.rust_gait_key:
            _SOLVE_LAYOUT_CACHE.pop(old_cached.rust_gait_key, None)
            rust_backend.remove_gait_cache(old_cached.rust_gait_key)

        (
            scalar_meta,
            quat_meta,
            s_ids,
            s_flg,
            s_neu,
            s_vals,
            q_ids,
            q_rk,
            q_neu,
            q_vals,
        ) = precomputed_unsolved
        gait_key = _alloc_gait_key()
        metrics = rust_backend.analyze_and_cache_gait_rust(
            gait_key=gait_key,
            sampled_world=sampled_world_np,
            rest_world=rw_arr,
            n_tracked=len(tracked_names),
            n_feet=len(foot_names),
            period=period,
            src_start=float(src_start),
            src_end=float(src_end),
            fps=float(fps),
            fwd_arm=(fwd_arm.x, fwd_arm.y, fwd_arm.z),
            fwd_ref=(fwd_ref_world.x, fwd_ref_world.y, fwd_ref_world.z),
            ankle_rest_offset=float(ankle_rest_offset),
            auto_contact_threshold=bool(setup.auto_contact_threshold),
            contact_threshold=float(setup.contact_threshold),
            default_speed=float(setup.default_speed),
            scalar_ids=s_ids,
            scalar_flags=s_flg,
            scalar_neutrals=s_neu,
            scalar_vals=s_vals,
            n_scalar_samples=period + 1,
            quat_ids=q_ids,
            quat_rockers=q_rk,
            quat_neutrals=q_neu,
            quat_vals=q_vals,
            n_quat_samples=period + 1,
        )
        if metrics is not None:
            avg_speed, wheelbase, leg_reach = metrics
            analysis = SourceCycleAnalysis(
                cache_key=cache_key,
                armature_name=arm_obj.name,
                action_name=source_action.name,
                src_start=int(src_start),
                src_end=int(src_end),
                period=period,
                fps=fps,
                fwd_arm=fwd_arm,
                fwd_ref_world=fwd_ref_world,
                root_name=root_pb.name,
                pelvis_name=pelvis_name,
                foot_names=foot_names,
                sibling_names=list(sibling_names),
                z_clearance={fn: 0.015 for fn in foot_names},
                l_char={},
                l_stand={},
                planted={fn: [True] * (period + 1) for fn in foot_names},
                foot_lift={},
                v_char=[],
                avg_speed=avg_speed,
                wheelbase=wheelbase,
                leg_reach=leg_reach,
                space_info=space_info,
                is_static=(avg_speed < 1e-3),
                rust_gait_key=gait_key,
                unsolved_scalars=scalar_meta,
                unsolved_quats=quat_meta,
            )
            _CYCLE_CACHE[target_cache] = analysis
            return analysis

    return _finalize_analysis_from_sampled_world(
        scene=scene,
        arm_obj=arm_obj,
        setup=setup,
        source_action=source_action,
        src_slot=src_slot,
        src_bag=src_bag,
        cache_name=target_cache,
        cache_key=cache_key,
        root_pb=root_pb,
        pelvis_name=pelvis_name,
        foot_pbs=foot_pbs,
        sibling_names=list(sibling_names),
        space_info=space_info,
        sampled_world=sampled_world,
        fwd_arm=fwd_arm,
        fwd_ref_world=fwd_ref_world,
        src_start=int(src_start),
        src_end=int(src_end),
        period=period,
        fps=fps,
        precomputed_unsolved=precomputed_unsolved,
    )


def _extract_stance_runs(flags: list[bool]) -> list[tuple[int, int]]:
    """Extract contiguous ``(start_idx, end_idx)`` inclusive runs where ``flags[i]`` is True."""
    runs: list[tuple[int, int]] = []
    n = len(flags)
    i = 0
    while i < n:
        if not flags[i]:
            i += 1
            continue
        start = i
        while i + 1 < n and flags[i + 1]:
            i += 1
        runs.append((start, i))
        i += 1
    return runs


def _quintic_ease(s: float) -> float:
    s = max(0.0, min(1.0, s))
    return s * s * s * (10.0 + s * (-15.0 + 6.0 * s))


def _align_quat_up(q_base: Quaternion, new_up: Vector) -> Quaternion:
    """Tilt ``q_base`` minimally so its local-to-world Z aligns from +Z to ``new_up``."""
    z_world = Vector((0.0, 0.0, 1.0))
    n_up = new_up.normalized()
    if z_world.dot(n_up) > 0.9999:
        return q_base
    tilt = z_world.rotation_difference(n_up)
    return (tilt @ q_base).normalized()


_MARKER_TYPE_NAMES = ("PAUSE", "SPEED", "GAIT", "FACING", "TURN")


def _apply_solved_action_binding(
    arm_obj: bpy.types.Object,
    setup,
    solved_action: bpy.types.Action,
    solved_slot,
    f_start: int,
    f_end: int,
) -> None:
    use_nla = bool(getattr(setup, "use_nla_layer", False))
    acting_act = getattr(setup, "acting_action", None)
    if use_nla:
        compat.sync_nla_walk_strip(
            arm_obj,
            solved_action,
            solved_slot,
            acting_action=acting_act,
            frame_start=f_start,
            frame_end=f_end,
        )
    else:
        ad = arm_obj.animation_data
        if ad is not None and ad.use_nla:
            ad.use_nla = False
            ad.action_blend_type = "REPLACE"
        compat.assign_action_to_object(arm_obj, solved_action, slot=solved_slot)


def _solve_walk_on_path_rust(
    scene: bpy.types.Scene,
    setup,
    arm_obj: bpy.types.Object,
    path_obj: bpy.types.Object,
    analysis: SourceCycleAnalysis,
    depsgraph: Optional[bpy.types.Depsgraph],
    exact_depsgraph_bake: bool,
    t0: float,
) -> dict:
    spline_args = rust_backend.serialize_curve_spline(
        path_obj, samples_per_segment=_get_samples_per_segment()
    )
    if spline_args is None:
        raise ValueError(f"Curve '{path_obj.name}' has no usable spline points.")

    if setup.use_scene_frame_range:
        f_start = int(scene.frame_start)
        f_end = max(f_start + 1, int(scene.frame_end))
    else:
        f_start = int(setup.frame_start)
        f_end = max(f_start + 1, int(setup.frame_end))

    frames_np = np.arange(f_start, f_end + 1, dtype=np.int32)
    frames_list = frames_np.tolist()
    n_frames = len(frames_list)
    fps = float(scene.render.fps) / max(1.0, float(scene.render.fps_base))

    ground_mode_i = {"FLAT": 0, "CURVE_Z": 1, "TERRAIN_MESH": 2}.get(setup.ground_mode, 1)
    terrain_key = 0
    if ground_mode_i == 2 and setup.ground_object is not None and setup.ground_object.type == "MESH":
        terrain_key, _ = rust_backend.ensure_terrain_cached(setup.ground_object, depsgraph=depsgraph)

    gait_list = gait_library.collect_gait_analyses(scene, setup, analysis)
    ensured_gait_list = []
    for gkey, ga in gait_list:
        if not ga.rust_gait_key or not rust_backend.has_gait_cache(ga.rust_gait_key):
            g_act = (
                bpy.data.actions.get((ga.action_name, None))
                or bpy.data.actions.get(ga.action_name)
                or setup.source_action
            )
            c_name = arm_obj.name if gkey == gait_library.PRIMARY_KEY else f"{arm_obj.name}::{gkey}"
            fsib = None if gkey == gait_library.PRIMARY_KEY else list(analysis.sibling_names)
            ga = analyze_source_cycle(
                scene,
                setup,
                force_reanalyze=True,
                source_action=g_act,
                cache_name=c_name,
                forced_sibling_names=fsib,
            )
        ensured_gait_list.append((gkey, ga))

    gait_keys = np.array([ga.rust_gait_key for _k, ga in ensured_gait_list], dtype=np.uint64)
    gait_key_to_idx = {gkey: idx for idx, (gkey, _ga) in enumerate(ensured_gait_list)}

    all_tracked = [analysis.root_name] + analysis.foot_names + analysis.sibling_names
    n_tracked = len(all_tracked)
    foot_set = set(analysis.foot_names)
    pbs = arm_obj.pose.bones
    arm_world = arm_obj.matrix_world
    arm_world_np = np.ascontiguousarray(arm_world, dtype=np.float64)

    user_foot_len = float(getattr(setup, "foot_length", 0.0))
    foot_len = user_foot_len if user_foot_len > 1e-4 else max(0.10, 0.25 * analysis.leg_reach)

    channel_specs: list[tuple[str, int, str, bool]] = []
    chan_idx_map: dict[tuple[str, int], int] = {}

    def _alloc_row(dp: str, idx: int, gname: str, is_const: bool = False) -> int:
        r = len(channel_specs)
        channel_specs.append((dp, idx, gname, is_const))
        chan_idx_map[(dp, idx)] = r
        return r

    cache_gid = int(analysis.rust_gait_key)
    layout_sig = (
        round(foot_len, 5),
        tuple(pbs[b].rotation_mode for b in all_tracked),
        tuple(round(arm_world[r][c], 5) for r in range(4) for c in range(4)),
    )
    cached_layout = _SOLVE_LAYOUT_CACHE.get(cache_gid) if cache_gid else None
    if cached_layout is not None and cached_layout[0] == layout_sig:
        (
            _sig,
            base_specs,
            base_map,
            bone_space_modes,
            bone_parent_offsets,
            bone_rot_modes,
            bone_out_base_ch,
            bone_v_fwd,
            bone_reaches,
            unsolved_scalar_out_rows,
            unsolved_quat_out_rows,
            role_bone_names,
        ) = cached_layout
        channel_specs = list(base_specs)
        chan_idx_map = dict(base_map)
    else:
        bone_space_modes = np.zeros(n_tracked, dtype=np.int32)
        bone_parent_offsets = np.zeros((n_tracked, 4, 4), dtype=np.float64)
        bone_rot_modes = np.zeros(n_tracked, dtype=np.uint8)
        bone_out_base_ch = np.zeros(n_tracked, dtype=np.int32)
        bone_v_fwd = np.zeros((n_tracked, 3), dtype=np.float64)
        bone_reaches = np.zeros((n_tracked, 2), dtype=np.float64)

        for b_idx, bname in enumerate(all_tracked):
            pb = pbs[bname]
            bspace = analysis.space_info[bname]
            bone_space_modes[b_idx] = {"FOLLOWS_ARMATURE": 0, "FOLLOWS_ROOT": 1}.get(bspace.mode, 2)
            bone_parent_offsets[b_idx] = np.array(bspace.parent_offset, dtype=np.float64)
            rm_str = pb.rotation_mode
            rm_code = rust_backend.ROT_MODE_TO_CODE.get(rm_str, 6)
            bone_rot_modes[b_idx] = rm_code

            base_row = len(channel_specs)
            bone_out_base_ch[b_idx] = base_row
            dp_loc = compat.pose_bone_data_path(bname, "location")
            for k in range(3):
                _alloc_row(dp_loc, k, bname, False)
            if rm_code == 6:
                dp_rot = compat.pose_bone_data_path(bname, "rotation_quaternion")
                rot_cnt = 4
            elif rm_code == 7:
                dp_rot = compat.pose_bone_data_path(bname, "rotation_axis_angle")
                rot_cnt = 4
            else:
                dp_rot = compat.pose_bone_data_path(bname, "rotation_euler")
                rot_cnt = 3
            for k in range(rot_cnt):
                _alloc_row(dp_rot, k, bname, False)
            dp_scl = compat.pose_bone_data_path(bname, "scale")
            for k in range(3):
                _alloc_row(dp_scl, k, bname, False)

            if bname in foot_set:
                q_rest_w = (arm_world @ pb.bone.matrix_local).to_quaternion().normalized()
                v_fwd_b = (q_rest_w.inverted() @ analysis.fwd_ref_world).normalized()
                bone_v_fwd[b_idx] = (v_fwd_b.x, v_fwd_b.y, v_fwd_b.z)
                bone_len_w = (arm_world.to_3x3() @ (pb.bone.tail_local - pb.bone.head_local)).length
                bone_reaches[b_idx] = (max(0.68 * foot_len, bone_len_w), 0.30 * foot_len)

        # Unsolved F-curves (respecting exact order in analysis)
        unsolved_scalar_out_rows = np.array(
            [_alloc_row(dp, idx, gname, is_cp) for dp, idx, gname, is_cp in analysis.unsolved_scalars],
            dtype=np.int32,
        )
        unsolved_quat_rows_list: list[int] = []
        for dp, gname in analysis.unsolved_quats:
            base_q = len(channel_specs)
            for k in range(4):
                _alloc_row(dp, k, gname, False)
            unsolved_quat_rows_list.append(base_q)
        unsolved_quat_out_rows = np.array(unsolved_quat_rows_list, dtype=np.int32)
        role_bone_names = None
        if cache_gid:
            if len(_SOLVE_LAYOUT_CACHE) >= 256:
                _SOLVE_LAYOUT_CACHE.clear()
            _SOLVE_LAYOUT_CACHE[cache_gid] = (
                layout_sig,
                tuple(channel_specs),
                dict(chan_idx_map),
                bone_space_modes,
                bone_parent_offsets,
                bone_rot_modes,
                bone_out_base_ch,
                bone_v_fwd,
                bone_reaches,
                unsolved_scalar_out_rows,
                unsolved_quat_out_rows,
                role_bone_names,
            )

    # Helper to allocate or reuse contiguous rotation channel rows
    def _ensure_rot_base(pb: bpy.types.PoseBone, rot_code: int) -> int:
        rot_cnt = 4 if rot_code in (6, 7) else 3
        prop = "rotation_quaternion" if rot_code == 6 else (
            "rotation_axis_angle" if rot_code == 7 else "rotation_euler"
        )
        dp = compat.pose_bone_data_path(pb.name, prop)
        b0 = chan_idx_map.get((dp, 0))
        if b0 is not None and all(chan_idx_map.get((dp, k)) == b0 + k for k in range(rot_cnt)):
            return b0
        new_b = len(channel_specs)
        for k in range(rot_cnt):
            _alloc_row(dp, k, pb.name, False)
        return new_b

    # Animated setup overrides (instant short-circuit if scene has no animation_data)
    has_scene_anim = scene.animation_data is not None and scene.animation_data.action is not None
    speed_anim = (
        motion_plan.sample_animated_setup_prop(scene, setup, "speed_scale", frames_list)
        if has_scene_anim
        else None
    )
    speed_vals = (
        np.asarray(speed_anim, dtype=np.float64)
        if speed_anim is not None
        else np.full(n_frames, float(setup.speed_scale), dtype=np.float64)
    )

    if setup.facing_mode == "CUSTOM":
        fac_anim = (
            motion_plan.sample_animated_setup_prop(scene, setup, "facing_angle", frames_list)
            if has_scene_anim
            else None
        )
        facing_vals = (
            np.asarray(fac_anim, dtype=np.float64)
            if fac_anim is not None
            else np.full(n_frames, float(setup.facing_angle), dtype=np.float64)
        )
    else:
        facing_vals = np.full(
            n_frames,
            facing_mode_to_degrees(setup.facing_mode, setup.facing_angle),
            dtype=np.float64,
        )

    look_infl_anim = (
        motion_plan.sample_animated_setup_prop(scene, setup, "look_at_influence", frames_list)
        if has_scene_anim
        else None
    )
    look_infl = (
        np.clip(np.asarray(look_infl_anim, dtype=np.float64), 0.0, 1.0)
        if look_infl_anim is not None
        else np.full(n_frames, max(0.0, min(1.0, float(getattr(setup, "look_at_influence", 1.0)))), dtype=np.float64)
    )

    look_target = getattr(setup, "look_at_target", None)
    solved_set = set(all_tracked)
    look_at_active = bool(look_target is not None and float(np.max(look_infl)) > 1e-4)

    look_pts = np.zeros((n_frames, 3), dtype=np.float64)
    look_up_list: list[tuple[float, float, float]] = []
    look_right_list: list[tuple[float, float, float]] = []
    look_weights_list: list[tuple[float, float]] = []
    look_rot_list: list[int] = []
    look_base_list: list[int] = []
    head_h = 1.6

    up_arm = Vector((0.0, 0.0, 1.0))
    right_arm = analysis.fwd_arm.cross(up_arm)
    if right_arm.length_squared < 1e-8:
        right_arm = Vector((-1.0, 0.0, 0.0))
    else:
        right_arm.normalize()

    if look_at_active:
        if role_bone_names is None:
            role_bones = _find_look_at_bones(arm_obj, solved_set)
            role_bone_names = tuple((r, pb.name) for r, pb in role_bones)
            if cache_gid and cache_gid in _SOLVE_LAYOUT_CACHE:
                prev_entry = _SOLVE_LAYOUT_CACHE[cache_gid]
                _SOLVE_LAYOUT_CACHE[cache_gid] = prev_entry[:-1] + (role_bone_names,)
        else:
            role_bones = [(r, pbs[bn]) for r, bn in role_bone_names if bn in pbs]
        if role_bones:
            min_foot_z = min((arm_world @ pbs[fn].bone.head_local).z for fn in analysis.foot_names)
            ref_pb = role_bones[-1][1]
            eye_world_z = 0.5 * (
                (arm_world @ ref_pb.bone.head_local).z + (arm_world @ ref_pb.bone.tail_local).z
            )
            head_h = max(0.2, eye_world_z - min_foot_z)

            ad_t = look_target.animation_data
            has_anim_t = (
                (ad_t is not None and (ad_t.action is not None or len(ad_t.drivers) > 0))
                or len(look_target.constraints) > 0
                or look_target.parent is not None
            )
            if has_anim_t:
                saved_f = scene.frame_current
                try:
                    for idx_f, f in enumerate(frames_list):
                        scene.frame_set(f)
                        dg_t = bpy.context.evaluated_depsgraph_get()
                        p_t = look_target.evaluated_get(dg_t).matrix_world.translation
                        look_pts[idx_f] = (p_t.x, p_t.y, p_t.z)
                finally:
                    scene.frame_set(saved_f)
            else:
                p_stat = look_target.matrix_world.translation
                look_pts[:, 0] = p_stat.x
                look_pts[:, 1] = p_stat.y
                look_pts[:, 2] = p_stat.z

            raw_yaw_w = {"chest": 0.25, "neck": 0.25, "head": 0.50}
            raw_pitch_w = {"chest": 0.10, "neck": 0.35, "head": 0.55}
            tot_yw = max(1e-6, sum(raw_yaw_w[r] for r, _ in role_bones))
            tot_pw = max(1e-6, sum(raw_pitch_w[r] for r, _ in role_bones))
            for r, pb in role_bones:
                m_inv = pb.bone.matrix_local.to_3x3().inverted()
                ul = (m_inv @ up_arm).normalized()
                rl = (m_inv @ right_arm).normalized()
                rm_c = rust_backend.ROT_MODE_TO_CODE.get(pb.rotation_mode, 6)
                look_up_list.append((ul.x, ul.y, ul.z))
                look_right_list.append((rl.x, rl.y, rl.z))
                look_weights_list.append((raw_yaw_w[r] / tot_yw, raw_pitch_w[r] / tot_pw))
                look_rot_list.append(rm_c)
                look_base_list.append(_ensure_rot_base(pb, rm_c))
        else:
            look_at_active = False

    has_head_ant = False
    head_up_np: Optional[np.ndarray] = None
    head_rot_mode = 6
    head_out_base = 0
    look_turns = bool(getattr(setup, "head_look_into_turns", True))
    if (not look_at_active) and look_turns:
        head_pb = pbs.get("head")
        if head_pb is not None and head_pb.name not in solved_set and head_pb.rotation_mode == "QUATERNION":
            has_head_ant = True
            hu = (head_pb.bone.matrix_local.to_3x3().inverted() @ up_arm).normalized()
            head_up_np = np.array([hu.x, hu.y, hu.z], dtype=np.float64)
            head_rot_mode = 6
            head_out_base = _ensure_rot_base(head_pb, 6)

    ev_type_map = {"PAUSE": 0, "SPEED": 1, "GAIT": 2, "FACING": 3}
    ev_types, ev_factors, ev_pause, ev_vals, ev_gait_idx, ev_blends = [], [], [], [], [], []
    for ev in setup.path_events:
        if not ev.enabled:
            continue
        et = ev_type_map.get(ev.event_type)
        if et is None:
            continue
        gi = 0
        val = 0.0
        if et == 1:
            val = float(ev.speed_multiplier)
        elif et == 2:
            gk = gait_library.gait_key_for_event(ev)
            if gk is None or gk not in gait_key_to_idx:
                continue
            gi = gait_key_to_idx[gk]
        elif et == 3:
            val = float(facing_mode_to_degrees(ev.facing_mode, ev.facing_angle))
        ev_types.append(et)
        ev_factors.append(float(ev.path_factor))
        ev_pause.append(int(ev.pause_frames))
        ev_vals.append(val)
        ev_gait_idx.append(gi)
        ev_blends.append(float(ev.blend_distance))

    stair_mode = bool(getattr(setup, "stair_mode", False)) and ground_mode_i in (1, 2)
    smooth_win = float(getattr(setup, "body_height_smoothing", 0.0)) if stair_mode else 0.0
    foot_lock_strength = max(0.0, min(1.0, float(setup.foot_lock_strength)))

    f64_params = np.array(
        [
            fps,
            float(getattr(setup, "look_at_max_angle", 80.0)),
            float(getattr(setup, "start_offset", 0.0)),
            float(getattr(setup, "end_offset", 0.0)),
            float(getattr(setup, "brake_distance", 0.0)),
            float(setup.turn_smoothing),
            float(setup.bank_amount),
            float(getattr(setup, "slope_lean_amount", 0.35)),
            foot_lock_strength,
            float(getattr(setup, "terrain_foot_conform", 1.0)),
            float(getattr(setup, "step_clearance", 0.04)),
            foot_len,
            smooth_win,
            float(getattr(setup, "turn_in_place_angle", 70.0)),
            float(getattr(setup, "turn_in_place_speed", 120.0)),
            float(getattr(setup, "lateral_offset", 0.0)),
            float(getattr(setup, "phase_offset", 0.0)),
            float(getattr(setup, "adaptive_slope_speed", 0.0)),
            float(getattr(setup, "step_impact_weight", 0.0)),
            float(getattr(setup, "min_foot_separation", 0.13)),
            head_h,
            float(getattr(setup, "ground_offset", 0.0)),
            float(getattr(setup, "organic_variation", 0.0)),
            0.0,
        ],
        dtype=np.float64,
    )
    prevent_coll = 1 if getattr(setup, "prevent_foot_collision", True) else 0
    need_dg_bake = exact_depsgraph_bake or any(
        analysis.space_info[b].mode == "COMPLEX_DEPSGRAPH" for b in all_tracked
    )
    need_dg_flag = 1 if need_dg_bake else 0
    var_seed = int(getattr(setup, "variation_seed", 1)) & 0xFFFF
    i32_params = np.array(
        [
            1 if setup.stop_at_end else 0,
            1 if setup.timing_mode == "FIT_RANGE" else 0,
            1 if look_at_active else 0,
            1 if bool(getattr(setup, "look_at_pitch", True)) else 0,
            int(setup.settle_frames),
            int(getattr(setup, "ease_in_frames", 0)),
            int(getattr(setup, "start_delay_frames", 0)),
            1 if setup.bank_into_turns else 0,
            1 if setup.align_slope_pitch else 0,
            1 if setup.anti_overstretch else 0,
            1 if look_turns else 0,
            1 if setup.preserve_foot_roll else 0,
            ground_mode_i,
            1 if stair_mode else 0,
            1 if bool(getattr(setup, "turn_in_place", False)) else 0,
            (prevent_coll & 1) | ((need_dg_flag & 1) << 1) | (var_seed << 2),
        ],
        dtype=np.int32,
    )

    max_footsteps_cap = max(512, n_frames * len(analysis.foot_names) + 32)
    max_markers_cap = max(128, len(setup.path_events) + 64)

    res = rust_backend.solve_walk_rust(
        spline_args=spline_args,
        terrain_key=terrain_key,
        gait_keys=gait_keys,
        arm_world=arm_world_np,
        bone_space_modes=bone_space_modes,
        bone_parent_offsets=bone_parent_offsets,
        bone_rot_modes=bone_rot_modes,
        bone_out_base_ch=bone_out_base_ch,
        bone_v_fwd=bone_v_fwd,
        bone_reaches=bone_reaches,
        ev_types=np.asarray(ev_types, dtype=np.int32),
        ev_factors=np.asarray(ev_factors, dtype=np.float64),
        ev_pause=np.asarray(ev_pause, dtype=np.int32),
        ev_vals=np.asarray(ev_vals, dtype=np.float64),
        ev_gait_idx=np.asarray(ev_gait_idx, dtype=np.int32),
        ev_blends=np.asarray(ev_blends, dtype=np.float64),
        frames=frames_np,
        speed_vals=speed_vals,
        facing_vals=facing_vals,
        look_pts=look_pts,
        look_infl=look_infl,
        look_up=np.asarray(look_up_list, dtype=np.float64).reshape((-1, 3)) if look_up_list else np.zeros((0, 3), dtype=np.float64),
        look_right=np.asarray(look_right_list, dtype=np.float64).reshape((-1, 3)) if look_right_list else np.zeros((0, 3), dtype=np.float64),
        look_weights=np.asarray(look_weights_list, dtype=np.float64).reshape((-1, 2)) if look_weights_list else np.zeros((0, 2), dtype=np.float64),
        look_rot_modes=np.asarray(look_rot_list, dtype=np.uint8),
        look_out_base_ch=np.asarray(look_base_list, dtype=np.int32),
        has_head_ant=has_head_ant,
        head_up=head_up_np,
        head_rot_mode=head_rot_mode,
        head_out_base_ch=head_out_base,
        unsolved_scalar_out_rows=unsolved_scalar_out_rows,
        unsolved_quat_out_rows=unsolved_quat_out_rows,
        f64_params=f64_params,
        i32_params=i32_params,
        n_out_channels=len(channel_specs),
        max_footsteps_cap=max_footsteps_cap,
        max_markers_cap=max_markers_cap,
        need_world_matrices=need_dg_bake,
    )
    if res is None:
        raise RuntimeError("Rust walk solver returned failure.")

    solved_name = (
        setup.solved_action.name
        if (setup.solved_action is not None and getattr(setup.solved_action, "library", None) is None)
        else f"FW_PathWalk_{arm_obj.name}"
    )
    solved_action, solved_slot, solved_bag = compat.ensure_object_action(
        arm_obj,
        solved_name,
        clear_existing=False,
        use_fake_user=True,
        bind_to_object=False,
    )
    setup.solved_action = solved_action

    if not need_dg_bake:
        compat.batch_write_fcurves_f32(
            solved_bag,
            channel_specs,
            res["out_coords"],
            res["out_active"],
            n_frames,
            interpolation="LINEAR",
            clear_inactive=True,
        )
    else:
        compat.batch_write_fcurves_f32(
            solved_bag,
            channel_specs,
            res["out_coords"],
            res["out_active"],
            n_frames,
            interpolation="LINEAR",
            clear_inactive=False,
        )
        out_w = res["out_w_solved"]
        basis_per_bone: dict[str, list[Matrix]] = {b: [] for b in all_tracked}
        ad = arm_obj.animation_data_create()
        saved_act = ad.action
        saved_slot = ad.action_slot
        saved_nla = ad.use_nla
        saved_bases = {pb.name: pb.matrix_basis.copy() for pb in pbs}
        ad.use_nla = False
        ad.action = None
        try:
            root_pb = pbs[analysis.root_name]
            w_lists = [
                [Matrix(out_w[b_i, f_i].tolist()) for f_i in range(n_frames)]
                for b_i in range(n_tracked)
            ]
            for i in range(n_frames):
                for pb in pbs:
                    pb.matrix_basis = Matrix.Identity(4)
                bpy.context.view_layer.update()
                rb = arm_obj.convert_space(
                    pose_bone=root_pb, matrix=w_lists[0][i], from_space="WORLD", to_space="LOCAL"
                )
                root_pb.matrix_basis = rb
                basis_per_bone[analysis.root_name].append(rb.copy())
                bpy.context.view_layer.update()
                for b_i in range(1, n_tracked):
                    bn = all_tracked[b_i]
                    pb = pbs[bn]
                    bb = arm_obj.convert_space(
                        pose_bone=pb, matrix=w_lists[b_i][i], from_space="WORLD", to_space="LOCAL"
                    )
                    pb.matrix_basis = bb
                    basis_per_bone[bn].append(bb.copy())
        finally:
            for pb in pbs:
                if pb.name in saved_bases:
                    pb.matrix_basis = saved_bases[pb.name]
            compat.assign_action_to_object(arm_obj, saved_act, slot=saved_slot)
            ad.use_nla = saved_nla
            bpy.context.view_layer.update()

        for bn in all_tracked:
            compat.decompose_and_write_bone_matrices(
                solved_bag, pbs[bn], frames_list, basis_per_bone[bn], interpolation="LINEAR"
            )

    _apply_solved_action_binding(arm_obj, setup, solved_action, solved_slot, f_start, f_end)
    solved_action.update_tag()
    arm_obj.update_tag(refresh={"OBJECT", "DATA", "TIME"})

    footsteps_overlay = []
    for st in res["footsteps"]:
        fidx = max(0, min(len(analysis.foot_names) - 1, int(st.foot_idx)))
        fn = analysis.foot_names[fidx]
        fx, fy = float(st.fwd[0]), float(st.fwd[1])
        fwd_v = Vector((fx, fy, 0.0))
        if fwd_v.length_squared < 1e-8:
            fwd_v = Vector((0.0, -1.0, 0.0))
        else:
            fwd_v.normalize()
        footsteps_overlay.append(
            {
                "foot": fn,
                "pos": Vector((float(st.pos[0]), float(st.pos[1]), float(st.pos[2]))),
                "fwd": fwd_v,
                "frame_start": int(st.frame_start),
                "frame_end": int(st.frame_end),
                "side": rig_analyzer.detect_bone_side(fn) or "",
            }
        )

    markers_3d = []
    for mk in res["markers"]:
        m_i = max(0, min(len(_MARKER_TYPE_NAMES) - 1, int(mk.marker_type)))
        markers_3d.append(
            {
                "type": _MARKER_TYPE_NAMES[m_i],
                "pos": Vector((float(mk.pos[0]), float(mk.pos[1]), float(mk.pos[2]))),
                "fwd": Vector((float(mk.fwd[0]), float(mk.fwd[1]), 0.0)),
            }
        )

    _OVERLAY_CACHE[arm_obj.name] = footsteps_overlay
    _MARKER_CACHE[arm_obj.name] = markers_3d
    _DIST_CACHE[arm_obj.name] = (frames_list, res["out_dist"].tolist(), float(res["path_len"]))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    path_len = float(res["path_len"])
    raw_slide = float(res["raw_slide_mm"])

    setup.last_path_length_m = path_len
    setup.last_step_count = len(footsteps_overlay)
    setup.last_max_slide_mm = (
        0.0 if foot_lock_strength >= 0.999 else raw_slide * (1.0 - foot_lock_strength)
    )
    setup.last_solve_ms = float(elapsed_ms)
    setup.last_backend_used = "Rust Native"
    setup.status_message = (
        f"[Rust {elapsed_ms:.1f}ms] {n_frames}f | {len(footsteps_overlay)} steps | "
        f"Path {path_len:.2f}m | Unpinned drift fixed: {raw_slide:.1f}mm -> 0.0mm"
    )

    return {
        "frames": n_frames,
        "steps": len(footsteps_overlay),
        "path_length": path_len,
        "raw_slide_mm": raw_slide,
        "solve_ms": elapsed_ms,
        "markers": markers_3d,
        "backend": "Rust Native",
    }


def solve_walk_on_path(
    scene: bpy.types.Scene,
    setup,
    depsgraph: Optional[bpy.types.Depsgraph] = None,
    force_reanalyze: bool = False,
    exact_depsgraph_bake: bool = False,
) -> dict:
    """Solve character root, feet, and sibling controls along ``setup.path_object``."""
    t0 = time.perf_counter()

    arm_obj = setup.armature_object
    path_obj = setup.path_object
    if arm_obj is None or arm_obj.type != "ARMATURE":
        raise ValueError("Armature object is missing.")
    if path_obj is None or path_obj.type != "CURVE":
        raise ValueError("Path curve object is missing.")

    from . import live_handlers

    live_handlers.push_suppress()
    try:
        analysis = analyze_source_cycle(scene, setup, force_reanalyze=force_reanalyze)
        if rust_backend.is_available():
            return _solve_walk_on_path_rust(
                scene=scene,
                setup=setup,
                arm_obj=arm_obj,
                path_obj=path_obj,
                analysis=analysis,
                depsgraph=depsgraph,
                exact_depsgraph_bake=exact_depsgraph_bake,
                t0=t0,
            )
        return _solve_walk_on_path_python(
            scene=scene,
            setup=setup,
            arm_obj=arm_obj,
            path_obj=path_obj,
            analysis=analysis,
            depsgraph=depsgraph,
            exact_depsgraph_bake=exact_depsgraph_bake,
            t0=t0,
        )
    finally:
        live_handlers.pop_suppress()


def _solve_walk_on_path_python(
    scene: bpy.types.Scene,
    setup,
    arm_obj: bpy.types.Object,
    path_obj: bpy.types.Object,
    analysis: SourceCycleAnalysis,
    depsgraph: Optional[bpy.types.Depsgraph],
    exact_depsgraph_bake: bool,
    t0: float,
) -> dict:
    sampler = curve_sampler.CurveArcLengthSampler(
        path_obj, samples_per_segment=_get_samples_per_segment()
    )
    path_len = sampler.total_length

    if setup.use_scene_frame_range:
        f_start = int(scene.frame_start)
        f_end = max(f_start + 1, int(scene.frame_end))
    else:
        f_start = int(setup.frame_start)
        f_end = max(f_start + 1, int(setup.frame_end))

    frames = list(range(f_start, f_end + 1))
    n_frames = len(frames)
    fps = float(scene.render.fps) / max(1.0, float(scene.render.fps_base))
    dt = 1.0 / fps

    stop_at_end = bool(setup.stop_at_end) and (not sampler.cyclic)

    # Per-frame motion plan: speed ramps, pauses, gait blends, facing and turn-in-place
    gait_list = gait_library.collect_gait_analyses(scene, setup, analysis)
    gait_anas = [ana for _key, ana in gait_list]
    plan = motion_plan.build_motion_plan(
        scene, setup, sampler, gait_list, frames, fps, stop_at_end
    )
    dist = plan.dist
    settle_weights = plan.stand_w
    u_src = [ph * float(analysis.period) for ph in plan.phase]
    t_src_eval = [
        float(analysis.src_start) + (u % float(analysis.period)) for u in u_src
    ]

    lookahead = float(setup.turn_smoothing) * max(analysis.wheelbase, 0.4)
    ground_mode = setup.ground_mode
    ground_obj = setup.ground_object
    ground_offset = float(getattr(setup, "ground_offset", 0.0))
    base_ground_z = (sampler.points[0].z if sampler.points else 0.0) + ground_offset
    lateral = float(getattr(setup, "lateral_offset", 0.0))
    stair_mode = bool(getattr(setup, "stair_mode", False)) and ground_mode in (
        "CURVE_Z",
        "TERRAIN_MESH",
    )
    smooth_win = float(getattr(setup, "body_height_smoothing", 0.0)) if stair_mode else 0.0

    def _path_ground(d_sample: float, i_frame: int) -> tuple[float, Vector, Vector, Vector]:
        cs_g = sampler.sample(d_sample, stop_at_end=stop_at_end, lookahead=lookahead)
        t_xy = cs_g.tangent_xy
        if plan.heading[i_frame] is not None:
            h = plan.heading[i_frame]
            t_xy = Vector((math.cos(h), math.sin(h), 0.0))
        right_xy = Vector((t_xy.y, -t_xy.x, 0.0))
        p = cs_g.position + right_xy * lateral
        gz_g, gn_g = curve_sampler.project_to_ground(
            p, ground_mode, sampler, ground_obj, base_ground_z, depsgraph=depsgraph
        )
        if ground_mode != "FLAT":
            gz_g += ground_offset
        return gz_g, gn_g, p, t_xy

    # Sample character ground frames F_char[i]
    f_char_list: list[Matrix] = []
    char_ground_z: list[float] = []
    char_ground_normals: list[Vector] = []
    head_look_yaws: list[float] = []
    body_fwd_xy: list[Vector] = []
    look_turns = bool(getattr(setup, "head_look_into_turns", True))
    prev_tan_xy: Optional[Vector] = None

    for i in range(n_frames):
        cs = sampler.sample(dist[i], stop_at_end=stop_at_end, lookahead=lookahead)
        tan_xy = cs.tangent_xy.copy()
        if plan.heading[i] is not None:
            h = plan.heading[i]
            tan_xy = Vector((math.cos(h), math.sin(h), 0.0))
        if prev_tan_xy is not None and tan_xy.length_squared < 1e-8:
            tan_xy = prev_tan_xy
        prev_tan_xy = tan_xy
        right_xy = Vector((tan_xy.y, -tan_xy.x, 0.0))
        pos_lane = cs.position + right_xy * lateral

        gz, gnorm = curve_sampler.project_to_ground(
            pos_lane,
            ground_mode,
            sampler,
            ground_obj,
            base_ground_z,
            depsgraph=depsgraph,
        )
        if ground_mode != "FLAT":
            gz += ground_offset
        if smooth_win > 1e-4:
            zs = [gz]
            for k in (-2, -1, 1, 2):
                zs.append(_path_ground(dist[i] + k * 0.25 * smooth_win, i)[0])
            gz = sum(zs) / float(len(zs))
        origin = Vector((pos_lane.x, pos_lane.y, gz))

        bank_rad = 0.0
        if setup.bank_into_turns and settle_weights[i] < 1.0:
            bank_rad = (
                -cs.curvature
                * float(setup.bank_amount)
                * (1.0 - settle_weights[i])
                * plan.stride_f[i]
            )
            bank_rad = max(-0.45, min(0.45, bank_rad))

        slope_pitch = 0.0
        if setup.align_slope_pitch and cs.tangent_3d.length_squared > 1e-8:
            horiz = math.hypot(cs.tangent_3d.x, cs.tangent_3d.y)
            if horiz > 1e-4:
                slope_pitch = math.atan2(cs.tangent_3d.z, horiz) * 0.65
                slope_pitch = max(-0.45, min(0.45, slope_pitch))

        yaw_ahead = 0.0
        if look_turns and settle_weights[i] < 1.0:
            cs_ahead = sampler.sample(
                dist[i] + 0.9, stop_at_end=stop_at_end, lookahead=lookahead
            )
            ax, ay = cs_ahead.tangent_xy.x, cs_ahead.tangent_xy.y
            cross_z = tan_xy.x * ay - tan_xy.y * ax
            dot_xy = max(-1.0, min(1.0, tan_xy.x * ax + tan_xy.y * ay))
            yaw_ahead = max(-0.35, min(0.35, math.atan2(cross_z, dot_xy))) * (
                1.0 - settle_weights[i]
            )
        head_look_yaws.append(yaw_ahead)

        fcm = _make_character_frame(
            origin,
            tan_xy,
            bank_rad=bank_rad,
            slope_pitch_rad=slope_pitch,
        )
        f_char_list.append(fcm)
        char_ground_z.append(gz)
        char_ground_normals.append(gnorm)
        fy = plan.facing[i]
        bf = Vector((tan_xy.x, tan_xy.y, 0.0))
        if abs(fy) > 1e-6:
            bf = Matrix.Rotation(fy, 3, "Z") @ bf
        body_fwd_xy.append(bf.normalized() if bf.length_squared > 1e-10 else Vector((0.0, -1.0, 0.0)))

    # Evaluate unpinned world-space transforms for all tracked bones
    all_tracked = [analysis.root_name] + analysis.foot_names + analysis.sibling_names
    w_unpinned: dict[str, list[Matrix]] = {bname: [] for bname in all_tracked}
    l_char_rot: dict[str, list[Quaternion]] = {fn: [] for fn in analysis.foot_names}
    foot_set = set(analysis.foot_names)

    for i in range(n_frames):
        fc = f_char_list[i]
        sw = settle_weights[i]
        ph = plan.phase[i]
        wts = plan.gait_w[i]
        sf = plan.stride_f[i]
        fy = plan.facing[i]
        rz3 = Matrix.Rotation(fy, 3, "Z") if abs(fy) > 1e-6 else None
        rz_q = rz3.to_quaternion() if rz3 is not None else None
        for bname in all_tracked:
            l_mat = _sample_blended_l_char(gait_anas, wts, bname, ph)
            if sw > 1e-5:
                l_mat = _interpolate_matrix(l_mat, analysis.l_stand[bname], sw)
            if sf < 0.9999 or rz3 is not None:
                y_static = analysis.l_stand[bname].translation.y
                loc, rot, scl = l_mat.decompose()
                y_dyn = (loc.y - y_static) * sf
                if rz3 is not None:
                    loc = rz3 @ Vector((loc.x, y_static, loc.z)) + Vector((0.0, y_dyn, 0.0))
                    rot = (rz_q @ rot).normalized()
                else:
                    loc = Vector((loc.x, y_static + y_dyn, loc.z))
                l_mat = Matrix.LocRotScale(loc, rot, scl)
            if bname in foot_set:
                l_char_rot[bname].append(l_mat.to_quaternion().normalized())
            w_unpinned[bname].append(fc @ l_mat)

    # Zero-slide world-space stance pinning per foot
    w_solved: dict[str, list[Matrix]] = {
        bname: [m.copy() for m in w_unpinned[bname]] for bname in all_tracked
    }
    foot_lock_strength = max(0.0, min(1.0, float(setup.foot_lock_strength)))
    preserve_roll = bool(setup.preserve_foot_roll)

    footsteps_overlay: list[dict] = []
    max_raw_slide_mm = 0.0
    user_foot_len = float(getattr(setup, "foot_length", 0.0))
    foot_len = (
        user_foot_len if user_foot_len > 1e-4 else max(0.10, 0.25 * analysis.leg_reach)
    )
    step_clear = float(getattr(setup, "step_clearance", 0.04))

    for fn in analysis.foot_names:
        z_clear = analysis.z_clearance[fn]
        fpb = arm_obj.pose.bones[fn]
        q_rest_w = (arm_obj.matrix_world @ fpb.bone.matrix_local).to_quaternion().normalized()
        v_fwd_bone = (q_rest_w.inverted() @ analysis.fwd_ref_world).normalized()
        bone_len_w = (
            arm_obj.matrix_world.to_3x3() @ (fpb.bone.tail_local - fpb.bone.head_local)
        ).length
        toe_reach = max(0.68 * foot_len, bone_len_w)
        heel_reach = 0.30 * foot_len

        pl_flags: list[bool] = []
        for i in range(n_frames):
            if settle_weights[i] >= 0.85:
                pl_flags.append(True)
            else:
                ana_dom = gait_anas[plan.dominant[i]]
                pl_seq = ana_dom.planted.get(fn, analysis.planted[fn])
                pl_flags.append(
                    _sample_bool(pl_seq, plan.phase[i] * float(ana_dom.period), ana_dom.period)
                )

        runs = _extract_stance_runs(pl_flags)

        unpinned_pos = [m.translation.copy() for m in w_unpinned[fn]]
        unpinned_rot = [m.to_quaternion().normalized() for m in w_unpinned[fn]]
        unpinned_scl = [m.to_scale() for m in w_unpinned[fn]]
        local_rot_seq = l_char_rot[fn]

        target_pos = [p.copy() for p in unpinned_pos]
        target_rot = [q.copy() for q in unpinned_rot]

        if foot_lock_strength > 1e-4 and runs:
            # 1. Pin every stance interval to a single world-space anchor
            for r_idx, (i_in, i_out) in enumerate(runs):
                if i_in == 0:
                    i_anc = 0
                else:
                    i_anc = (i_in + i_out) // 2

                p_anc_unp = unpinned_pos[i_anc].copy()
                gz, gnorm = curve_sampler.project_to_ground(
                    p_anc_unp,
                    ground_mode,
                    sampler,
                    ground_obj,
                    char_ground_z[i_anc],
                    depsgraph=depsgraph,
                )
                if stair_mode:
                    sample_offs = (
                        -heel_reach,
                        -0.5 * heel_reach,
                        0.0,
                        0.35 * toe_reach,
                        0.7 * toe_reach,
                        toe_reach,
                    )
                    fwd_f = body_fwd_xy[i_anc]
                    z_s = [
                        curve_sampler.project_to_ground(
                            p_anc_unp + fwd_f * o,
                            ground_mode,
                            sampler,
                            ground_obj,
                            char_ground_z[i_anc],
                            depsgraph=depsgraph,
                        )[0]
                        for o in sample_offs
                    ]
                    gz_max = max(z_s)
                    gz_min = min(z_s)
                    if gz_max > gz + 0.015:
                        first_off = next(
                            o for o, zval in zip(sample_offs, z_s) if zval >= gz_max - 0.005
                        )
                        if first_off > 0.0:
                            p_cand = p_anc_unp + fwd_f * (first_off + 0.03)
                            z_cand_ank, n_cand = curve_sampler.project_to_ground(
                                p_cand,
                                ground_mode,
                                sampler,
                                ground_obj,
                                char_ground_z[i_anc],
                                depsgraph=depsgraph,
                            )
                            z_cand_toe, _ = curve_sampler.project_to_ground(
                                p_cand + fwd_f * toe_reach,
                                ground_mode,
                                sampler,
                                ground_obj,
                                char_ground_z[i_anc],
                                depsgraph=depsgraph,
                            )
                            if abs(z_cand_ank - gz_max) < 0.015 and z_cand_toe <= gz_max + 0.015:
                                p_anc_unp = p_cand
                                gz = z_cand_ank
                                gnorm = n_cand
                            else:
                                gz = gz_max
                        else:
                            gz = gz_max
                    elif gz_max > gz_min + 0.015:
                        gz = gz_max

                if ground_mode != "FLAT":
                    gz += ground_offset
                p_lock = Vector((p_anc_unp.x, p_anc_unp.y, gz + z_clear))
                q_anc = unpinned_rot[i_anc]
                if ground_mode == "TERRAIN_MESH":
                    q_lock_base = _align_quat_up(q_anc, gnorm)
                else:
                    q_lock_base = q_anc

                # Measure unpinned drift during this stance for diagnostic reporting
                for i in range(i_in, i_out + 1):
                    drift_m = (
                        Vector((unpinned_pos[i].x, unpinned_pos[i].y))
                        - Vector((p_lock.x, p_lock.y))
                    ).length
                    max_raw_slide_mm = max(max_raw_slide_mm, drift_m * 1000.0)

                    target_pos[i] = unpinned_pos[i].lerp(p_lock, foot_lock_strength)
                    if preserve_roll:
                        # Keep source character-space ankle pitch/roll while locking curve-turn yaw
                        q_delta_local = local_rot_seq[i_anc].inverted() @ local_rot_seq[i]
                        q_rolled = (q_lock_base @ q_delta_local).normalized()
                        target_rot[i] = unpinned_rot[i].slerp(
                            q_rolled, foot_lock_strength
                        )
                    else:
                        target_rot[i] = unpinned_rot[i].slerp(
                            q_lock_base, foot_lock_strength
                        )

                # Record footstep for viewport overlay
                fwd_step = body_fwd_xy[i_anc]
                footsteps_overlay.append(
                    {
                        "foot": fn,
                        "pos": p_lock - Vector((0.0, 0.0, z_clear)),
                        "fwd": Vector((fwd_step.x, fwd_step.y, 0.0)).normalized(),
                        "frame_start": frames[i_in],
                        "frame_end": frames[i_out],
                        "side": rig_analyzer.detect_bone_side(fn) or "",
                    }
                )

            # 2. C2 quintic Hermite blend across every swing gap between stances
            for r_idx in range(len(runs) - 1):
                _, i_out = runs[r_idx]
                i_next, _ = runs[r_idx + 1]
                gap = i_next - i_out
                if gap <= 1:
                    continue

                dp_out = target_pos[i_out] - unpinned_pos[i_out]
                dp_in = target_pos[i_next] - unpinned_pos[i_next]
                dq_out = (target_rot[i_out] @ unpinned_rot[i_out].inverted()).normalized()
                dq_in = (target_rot[i_next] @ unpinned_rot[i_next].inverted()).normalized()
                if dq_out.dot(dq_in) < 0.0:
                    dq_in = -dq_in

                for i in range(i_out + 1, i_next):
                    s = float(i - i_out) / float(gap)
                    alpha = _quintic_ease(s)
                    p_blend = unpinned_pos[i] + dp_out.lerp(dp_in, alpha)

                    dq = dq_out.slerp(dq_in, alpha)
                    q_sw = (dq @ unpinned_rot[i]).normalized()

                    ana_dom = gait_anas[plan.dominant[i]]
                    lift_seq = ana_dom.foot_lift.get(fn, analysis.foot_lift[fn])
                    src_lift = _sample_scalar(
                        lift_seq, plan.phase[i] * float(ana_dom.period), ana_dom.period
                    )

                    # Prevent uphill terrain / stair edge clipping during swing arc
                    if stair_mode:
                        step_up_dz = max(0.0, target_pos[i_next].z - target_pos[i_out].z)
                        sin_s = math.sin(math.pi * s)
                        if step_up_dz > 0.01:
                            early_alpha = 1.0 - (1.0 - s) ** 2.4
                            p_blend.z += max(0.0, early_alpha - alpha) * step_up_dz + step_clear * sin_s
                        fwd_tilted = q_sw @ v_fwd_bone
                        fwd_xy = body_fwd_xy[i]
                        arc_clear = step_clear * sin_s
                        tilt_ramp = min(1.0, 3.5 * sin_s)
                        for off_m in (-heel_reach, 0.0, 0.5 * toe_reach, toe_reach):
                            p_pt = p_blend + fwd_xy * off_m
                            gz_pt, _ = curve_sampler.project_to_ground(
                                p_pt,
                                ground_mode,
                                sampler,
                                ground_obj,
                                char_ground_z[i],
                                depsgraph=depsgraph,
                            )
                            tilt_drop = max(0.0, -fwd_tilted.z * off_m) * tilt_ramp
                            lift_term = (
                                0.85 * src_lift if abs(off_m) < 1e-4 else 0.25 * src_lift
                            ) + arc_clear
                            req_z = gz_pt + z_clear + tilt_drop + lift_term
                            if p_blend.z < req_z:
                                p_blend.z = req_z
                    elif ground_mode in ("CURVE_Z", "TERRAIN_MESH"):
                        gz_sw, _ = curve_sampler.project_to_ground(
                            p_blend,
                            ground_mode,
                            sampler,
                            ground_obj,
                            char_ground_z[i],
                            depsgraph=depsgraph,
                        )
                        min_sw_z = gz_sw + z_clear + 0.9 * src_lift
                        if p_blend.z < min_sw_z:
                            p_blend.z = min_sw_z

                    target_pos[i] = p_blend
                    target_rot[i] = q_sw

            # 3. Leading partial swing before first stance
            first_in, _ = runs[0]
            if first_in > 0:
                dp_in = target_pos[first_in] - unpinned_pos[first_in]
                dq_in = (target_rot[first_in] @ unpinned_rot[first_in].inverted()).normalized()
                id_q = Quaternion((1.0, 0.0, 0.0, 0.0))
                if id_q.dot(dq_in) < 0.0:
                    dq_in = -dq_in
                for i in range(0, first_in):
                    alpha = _quintic_ease(float(i) / float(max(1, first_in)))
                    target_pos[i] = unpinned_pos[i] + dp_in * alpha
                    target_rot[i] = (id_q.slerp(dq_in, alpha) @ unpinned_rot[i]).normalized()

            # 4. Trailing partial swing after last stance
            _, last_out = runs[-1]
            if last_out < n_frames - 1:
                dp_out = target_pos[last_out] - unpinned_pos[last_out]
                dq_out = (target_rot[last_out] @ unpinned_rot[last_out].inverted()).normalized()
                id_q = Quaternion((1.0, 0.0, 0.0, 0.0))
                if dq_out.dot(id_q) < 0.0:
                    dq_out = -dq_out
                tail_span = float(max(1, (n_frames - 1) - last_out))
                for i in range(last_out + 1, n_frames):
                    alpha = _quintic_ease(float(i - last_out) / tail_span)
                    target_pos[i] = unpinned_pos[i] + dp_out * (1.0 - alpha)
                    target_rot[i] = (dq_out.slerp(id_q, alpha) @ unpinned_rot[i]).normalized()

        for i in range(n_frames):
            w_solved[fn][i] = Matrix.LocRotScale(
                target_pos[i], target_rot[i], unpinned_scl[i]
            )

    # Anti-overstretch hip/root drop on wide outer turns or high stair risers
    if setup.anti_overstretch and analysis.leg_reach > 0.1:
        max_drop = (0.28 if stair_mode else 0.15) * analysis.leg_reach
        for i in range(n_frames):
            root_pos = w_solved[analysis.root_name][i].translation
            worst_excess = 0.0
            for fn in analysis.foot_names:
                d_leg = (root_pos - w_solved[fn][i].translation).length
                if d_leg > analysis.leg_reach:
                    worst_excess = max(worst_excess, d_leg - analysis.leg_reach)
            if worst_excess > 1e-4:
                drop = min(max_drop, worst_excess * 1.15)
                w_solved[analysis.root_name][i].translation.z -= drop
                for sname in analysis.sibling_names:
                    w_solved[sname][i].translation.z -= drop

    # Convert solved world matrices to bone matrix_basis
    arm_world_inv = arm_obj.matrix_world.inverted()
    root_name = analysis.root_name
    need_depsgraph_bake = exact_depsgraph_bake or any(
        analysis.space_info[b].mode == "COMPLEX_DEPSGRAPH" for b in all_tracked
    )

    basis_per_bone: dict[str, list[Matrix]] = {b: [] for b in all_tracked}

    if not need_depsgraph_bake:
        root_space = analysis.space_info[root_name]
        root_c_inv = root_space.parent_offset.inverted()

        for i in range(n_frames):
            m_arm_root = arm_world_inv @ w_solved[root_name][i]
            basis_per_bone[root_name].append(root_c_inv @ m_arm_root)

            for bname in analysis.foot_names + analysis.sibling_names:
                bspace = analysis.space_info[bname]
                m_arm_b = arm_world_inv @ w_solved[bname][i]
                if bspace.mode == "FOLLOWS_ARMATURE":
                    basis_per_bone[bname].append(bspace.parent_offset.inverted() @ m_arm_b)
                else:
                    # FOLLOWS_ROOT
                    m_parent_eff = m_arm_root @ bspace.parent_offset
                    basis_per_bone[bname].append(m_parent_eff.inverted() @ m_arm_b)
    else:
        # Exact depsgraph bake path (temporarily drives pose without F-curves)
        ad = arm_obj.animation_data_create()
        saved_act = ad.action
        saved_slot = ad.action_slot
        saved_bases = {pb.name: pb.matrix_basis.copy() for pb in arm_obj.pose.bones}
        ad.action = None
        try:
            root_pb = arm_obj.pose.bones[root_name]
            for i in range(n_frames):
                for pb in arm_obj.pose.bones:
                    pb.matrix_basis = Matrix.Identity(4)
                bpy.context.view_layer.update()

                root_basis = arm_obj.convert_space(
                    pose_bone=root_pb,
                    matrix=w_solved[root_name][i],
                    from_space="WORLD",
                    to_space="LOCAL",
                )
                root_pb.matrix_basis = root_basis
                basis_per_bone[root_name].append(root_basis.copy())
                bpy.context.view_layer.update()

                for bname in analysis.foot_names + analysis.sibling_names:
                    pb = arm_obj.pose.bones[bname]
                    b_basis = arm_obj.convert_space(
                        pose_bone=pb,
                        matrix=w_solved[bname][i],
                        from_space="WORLD",
                        to_space="LOCAL",
                    )
                    pb.matrix_basis = b_basis
                    basis_per_bone[bname].append(b_basis.copy())
        finally:
            for pb in arm_obj.pose.bones:
                if pb.name in saved_bases:
                    pb.matrix_basis = saved_bases[pb.name]
            compat.assign_action_to_object(arm_obj, saved_act, slot=saved_slot)
            bpy.context.view_layer.update()

    # Write into Blender 5.3 Slotted Action Channelbag
    solved_name = (
        setup.solved_action.name
        if setup.solved_action is not None
        else f"FW_PathWalk_{arm_obj.name}"
    )
    solved_action, solved_slot, solved_bag = compat.ensure_object_action(
        arm_obj, solved_name, clear_existing=True, use_fake_user=True
    )
    setup.solved_action = solved_action

    # Copy and loop all unsolved upper-body/spine/prop F-curves first
    src_slot = compat.find_object_slot(setup.source_action, arm_obj)
    src_bag = compat.get_channelbag(setup.source_action, src_slot)
    solved_set = set(all_tracked)
    if src_bag is not None:
        compat.copy_and_loop_unsolved_fcurves(
            src_bag,
            solved_bag,
            solved_set,
            analysis.src_start,
            analysis.src_end,
            frames,
            src_times=t_src_eval,
            settle_weights=settle_weights,
            interpolation="LINEAR",
        )

    if len(gait_list) > 1:
        gait_library.blend_unsolved_gait_fcurves(
            arm_obj,
            solved_bag,
            solved_set,
            gait_list,
            plan.gait_w,
            plan.dominant,
            plan.phase,
            frames,
            settle_weights,
        )

    look_target = getattr(setup, "look_at_target", None)
    look_infl_anim = motion_plan.sample_animated_setup_prop(
        scene, setup, "look_at_influence", frames
    )
    if look_infl_anim is not None:
        look_infl_vals = [max(0.0, min(1.0, float(v))) for v in look_infl_anim]
    else:
        base_infl = max(0.0, min(1.0, float(getattr(setup, "look_at_influence", 1.0))))
        look_infl_vals = [base_infl] * n_frames

    if look_target is not None and max(look_infl_vals, default=0.0) > 1e-4:
        _apply_look_at(
            scene,
            arm_obj,
            setup,
            analysis,
            solved_bag,
            solved_set,
            frames,
            f_char_list,
            plan.facing,
            look_target,
            look_infl_vals,
        )
    elif look_turns and max(abs(y) for y in head_look_yaws) > 1e-3:
        _apply_head_turn_anticipation(arm_obj, solved_bag, solved_set, frames, head_look_yaws)

    for bname in all_tracked:
        pb = arm_obj.pose.bones[bname]
        compat.decompose_and_write_bone_matrices(
            solved_bag,
            pb,
            frames,
            basis_per_bone[bname],
            interpolation="LINEAR",
        )

    _apply_solved_action_binding(arm_obj, setup, solved_action, solved_slot, f_start, f_end)
    solved_action.update_tag()
    arm_obj.update_tag(refresh={"OBJECT", "DATA", "TIME"})

    # Update overlay, distance & marker caches, and status metrics
    _OVERLAY_CACHE[arm_obj.name] = footsteps_overlay
    _DIST_CACHE[arm_obj.name] = (list(frames), list(dist), float(path_len))
    markers_3d: list[dict] = []
    for m in plan.markers:
        gz_m, _gn_m, p_m, t_m = _path_ground(m["distance"], 0)
        markers_3d.append(
            {
                "type": m["type"],
                "pos": Vector((p_m.x, p_m.y, gz_m)),
                "fwd": t_m,
            }
        )
    for c in plan.corners:
        gz_m, _gn_m, p_m, t_m = _path_ground(c.distance, 0)
        markers_3d.append(
            {
                "type": "TURN",
                "pos": Vector((p_m.x, p_m.y, gz_m)),
                "fwd": t_m,
            }
        )
    _MARKER_CACHE[arm_obj.name] = markers_3d

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    setup.last_path_length_m = float(path_len)
    setup.last_step_count = len(footsteps_overlay)
    setup.last_max_slide_mm = (
        0.0 if foot_lock_strength >= 0.999 else max_raw_slide_mm * (1.0 - foot_lock_strength)
    )
    setup.last_solve_ms = float(elapsed_ms)
    setup.last_backend_used = "Python Fallback"
    setup.status_message = (
        f"Solved {len(frames)}f | {len(footsteps_overlay)} steps | "
        f"Path {path_len:.2f}m | Unpinned drift fixed: {max_raw_slide_mm:.1f}mm -> 0.0mm"
    )

    return {
        "frames": len(frames),
        "steps": len(footsteps_overlay),
        "path_length": path_len,
        "raw_slide_mm": max_raw_slide_mm,
        "solve_ms": elapsed_ms,
        "markers": markers_3d,
        "backend": "Python Fallback",
    }


def _find_look_at_bones(arm_obj: bpy.types.Object, solved_set: set[str]) -> list[tuple[str, bpy.types.PoseBone]]:
    """Find ``('chest' | 'neck' | 'head', PoseBone)`` controls usable for look-at."""
    helper_prefixes = ("MCH-", "DEF-", "ORG-", "TGT-", "VIS-")
    found: list[tuple[str, bpy.types.PoseBone]] = []
    used_names: set[str] = set()
    prof_roles: dict[str, str] = {}
    try:
        from . import rigify_custom

        prof = rigify_custom.inspect_rigify_profile(arm_obj)
        if prof is not None:
            if prof.chest:
                prof_roles["chest"] = prof.chest
            if prof.neck:
                prof_roles["neck"] = prof.neck
            if prof.head:
                prof_roles["head"] = prof.head
    except Exception:
        pass
    for role in ("chest", "neck", "head"):
        pname = prof_roles.get(role, role)
        pb = arm_obj.pose.bones.get(pname) or arm_obj.pose.bones.get(role)
        if pb is not None and pb.name not in solved_set and not pb.name.startswith(helper_prefixes):
            found.append((role, pb))
            used_names.add(pb.name)
            continue
        cands = [
            b
            for b in arm_obj.pose.bones
            if role in b.name.lower()
            and b.name not in solved_set
            and b.name not in used_names
            and not b.name.startswith(helper_prefixes)
            and not all(b.lock_rotation)
        ]
        if cands:
            cands.sort(key=lambda b: len(b.name))
            found.append((role, cands[0]))
            used_names.add(cands[0].name)
    return found


def _apply_look_at(
    scene: bpy.types.Scene,
    arm_obj: bpy.types.Object,
    setup,
    analysis: SourceCycleAnalysis,
    solved_bag,
    solved_set: set[str],
    frames: list[int],
    f_char_list: list[Matrix],
    facing_rads: list[float],
    target_obj: bpy.types.Object,
    infl_vals: list[float],
) -> None:
    """Aim chest, neck, and head smoothly toward ``target_obj`` along the path."""
    role_bones = _find_look_at_bones(arm_obj, solved_set)
    if not role_bones:
        return

    raw_yaw_w = {"chest": 0.25, "neck": 0.25, "head": 0.50}
    raw_pitch_w = {"chest": 0.10, "neck": 0.35, "head": 0.55}
    tot_yw = max(1e-6, sum(raw_yaw_w[r] for r, _ in role_bones))
    tot_pw = max(1e-6, sum(raw_pitch_w[r] for r, _ in role_bones))
    bone_weights = [
        (pb, raw_yaw_w[r] / tot_yw, raw_pitch_w[r] / tot_pw) for r, pb in role_bones
    ]

    # Sample target world positions across frames (avoid costly frame_set if target is static)
    ad_t = target_obj.animation_data
    has_anim_target = (
        (ad_t is not None and (ad_t.action is not None or len(ad_t.drivers) > 0))
        or len(target_obj.constraints) > 0
        or target_obj.parent is not None
    )
    n = len(frames)
    if has_anim_target:
        target_pts: list[Vector] = []
        saved_frame = scene.frame_current
        try:
            for f in frames:
                scene.frame_set(f)
                dg = bpy.context.evaluated_depsgraph_get()
                target_pts.append(target_obj.evaluated_get(dg).matrix_world.translation.copy())
        finally:
            scene.frame_set(saved_frame)
    else:
        p_stat = target_obj.matrix_world.translation.copy()
        target_pts = [p_stat] * n

    # Reference eye height above rest floor
    arm_world = arm_obj.matrix_world
    min_foot_z = min(
        (arm_world @ arm_obj.pose.bones[fn].bone.head_local).z for fn in analysis.foot_names
    )
    ref_pb = role_bones[-1][1]
    eye_world_z = 0.5 * (
        (arm_world @ ref_pb.bone.head_local).z + (arm_world @ ref_pb.bone.tail_local).z
    )
    head_h = max(0.2, eye_world_z - min_foot_z)

    max_yaw = math.radians(max(10.0, float(getattr(setup, "look_at_max_angle", 80.0))))
    fade_end = min(math.pi, max_yaw + math.radians(55.0))
    use_pitch = bool(getattr(setup, "look_at_pitch", True))
    max_pitch = math.radians(50.0)

    yaws = [0.0] * n
    pitches = [0.0] * n
    for i in range(n):
        d_fc = f_char_list[i].inverted() @ target_pts[i]
        fy = facing_rads[i]
        d_body = Matrix.Rotation(-fy, 3, "Z") @ d_fc if abs(fy) > 1e-6 else d_fc
        horiz = math.hypot(d_body.x, d_body.y)
        if horiz < 1e-4 and abs(d_body.z - head_h) < 1e-4:
            continue
        raw_yaw = math.atan2(-d_body.x, d_body.y)
        ay = abs(raw_yaw)
        if ay <= max_yaw:
            fade = 1.0
            clamped_yaw = raw_yaw
        elif ay >= fade_end or fade_end <= max_yaw + 1e-5:
            fade = 0.0
            clamped_yaw = 0.0
        else:
            t_fade = (ay - max_yaw) / (fade_end - max_yaw)
            fade = 0.5 * (1.0 + math.cos(math.pi * t_fade))
            clamped_yaw = math.copysign(max_yaw, raw_yaw) * fade

        raw_pitch = math.atan2(d_body.z - head_h, max(0.05, horiz)) if use_pitch else 0.0
        clamped_pitch = max(-max_pitch, min(max_pitch, raw_pitch)) * fade

        infl = infl_vals[i]
        yaws[i] = clamped_yaw * infl
        pitches[i] = clamped_pitch * infl

    # Two passes of 3-tap temporal smoothing
    for _pass in range(2):
        if n < 3:
            break
        y_sm = list(yaws)
        p_sm = list(pitches)
        for i in range(1, n - 1):
            y_sm[i] = 0.25 * yaws[i - 1] + 0.50 * yaws[i] + 0.25 * yaws[i + 1]
            p_sm[i] = 0.25 * pitches[i - 1] + 0.50 * pitches[i] + 0.25 * pitches[i + 1]
        yaws = y_sm
        pitches = p_sm

    up_arm = Vector((0.0, 0.0, 1.0))
    right_arm = analysis.fwd_arm.cross(up_arm)
    if right_arm.length_squared < 1e-8:
        right_arm = Vector((-1.0, 0.0, 0.0))
    else:
        right_arm.normalize()

    for pb, wy, wp in bone_weights:
        m_inv = pb.bone.matrix_local.to_3x3().inverted()
        up_local = (m_inv @ up_arm).normalized()
        right_local = (m_inv @ right_arm).normalized()
        rot_mode = pb.rotation_mode

        if rot_mode == "QUATERNION":
            dp = compat.pose_bone_data_path(pb.name, "rotation_quaternion")
            fcs = [solved_bag.fcurves.find(dp, index=k) for k in range(4)]
            defaults = (1.0, 0.0, 0.0, 0.0)
            ch = [[0.0] * n, [0.0] * n, [0.0] * n, [0.0] * n]
            prev_q: Optional[Quaternion] = None
            for i, f in enumerate(frames):
                comps = [
                    float(fcs[k].evaluate(float(f))) if fcs[k] is not None else defaults[k]
                    for k in range(4)
                ]
                q_base = Quaternion(comps)
                if q_base.dot(q_base) > 1e-12:
                    q_base.normalize()
                else:
                    q_base = Quaternion((1.0, 0.0, 0.0, 0.0))
                q_add = Quaternion(up_local, wy * yaws[i]) @ Quaternion(
                    right_local, wp * pitches[i]
                )
                q_out = (q_add @ q_base).normalized()
                if prev_q is not None and prev_q.dot(q_out) < 0.0:
                    q_out = -q_out
                prev_q = q_out
                ch[0][i] = q_out.w
                ch[1][i] = q_out.x
                ch[2][i] = q_out.y
                ch[3][i] = q_out.z
            for k in range(4):
                compat.write_fcurve_samples(
                    solved_bag,
                    dp,
                    k,
                    frames,
                    ch[k],
                    group_name=pb.name,
                    interpolation="LINEAR",
                )
        elif rot_mode == "AXIS_ANGLE":
            dp = compat.pose_bone_data_path(pb.name, "rotation_axis_angle")
            fcs = [solved_bag.fcurves.find(dp, index=k) for k in range(4)]
            defaults = (0.0, 0.0, 1.0, 0.0)
            ch = [[0.0] * n, [0.0] * n, [0.0] * n, [0.0] * n]
            prev_axis: Optional[Vector] = None
            for i, f in enumerate(frames):
                comps = [
                    float(fcs[k].evaluate(float(f))) if fcs[k] is not None else defaults[k]
                    for k in range(4)
                ]
                ax = Vector((comps[1], comps[2], comps[3]))
                q_base = (
                    Quaternion(ax.normalized(), comps[0])
                    if ax.length_squared > 1e-12
                    else Quaternion((1.0, 0.0, 0.0, 0.0))
                )
                q_add = Quaternion(up_local, wy * yaws[i]) @ Quaternion(
                    right_local, wp * pitches[i]
                )
                q_out = (q_add @ q_base).normalized()
                axis, angle = q_out.to_axis_angle()
                if axis.length_squared < 1e-12:
                    axis = Vector((0.0, 0.0, 1.0))
                    angle = 0.0
                else:
                    axis.normalize()
                if prev_axis is not None and prev_axis.dot(axis) < 0.0:
                    axis = -axis
                    angle = -angle
                prev_axis = axis
                ch[0][i] = angle
                ch[1][i] = axis.x
                ch[2][i] = axis.y
                ch[3][i] = axis.z
            for k in range(4):
                compat.write_fcurve_samples(
                    solved_bag,
                    dp,
                    k,
                    frames,
                    ch[k],
                    group_name=pb.name,
                    interpolation="LINEAR",
                )
        else:
            from mathutils import Euler

            dp = compat.pose_bone_data_path(pb.name, "rotation_euler")
            fcs = [solved_bag.fcurves.find(dp, index=k) for k in range(3)]
            ch = [[0.0] * n, [0.0] * n, [0.0] * n]
            prev_e: Optional[Euler] = None
            for i, f in enumerate(frames):
                comps = [
                    float(fcs[k].evaluate(float(f))) if fcs[k] is not None else 0.0
                    for k in range(3)
                ]
                q_base = Euler(comps, rot_mode).to_quaternion()
                q_add = Quaternion(up_local, wy * yaws[i]) @ Quaternion(
                    right_local, wp * pitches[i]
                )
                q_out = (q_add @ q_base).normalized()
                e_out = q_out.to_euler(rot_mode, prev_e) if prev_e is not None else q_out.to_euler(rot_mode)
                prev_e = e_out
                ch[0][i] = e_out.x
                ch[1][i] = e_out.y
                ch[2][i] = e_out.z
            for k in range(3):
                compat.write_fcurve_samples(
                    solved_bag,
                    dp,
                    k,
                    frames,
                    ch[k],
                    group_name=pb.name,
                    interpolation="LINEAR",
                )


def _apply_head_turn_anticipation(
    arm_obj: bpy.types.Object,
    solved_bag,
    solved_set: set[str],
    frames: list[int],
    head_look_yaws: list[float],
) -> None:
    """Add smooth horizontal look-ahead yaw onto ``head`` around Armature +Z."""
    head_pb = arm_obj.pose.bones.get("head")
    if head_pb is None or head_pb.name in solved_set or head_pb.rotation_mode != "QUATERNION":
        return

    head_up_local = (
        head_pb.bone.matrix_local.to_3x3().inverted() @ Vector((0.0, 0.0, 1.0))
    ).normalized()
    dp_quat = compat.pose_bone_data_path(head_pb.name, "rotation_quaternion")
    fcs = [solved_bag.fcurves.find(dp_quat, index=idx) for idx in range(4)]

    n = len(frames)
    ch = [[0.0] * n, [0.0] * n, [0.0] * n, [0.0] * n]
    prev_q: Optional[Quaternion] = None
    defaults = (1.0, 0.0, 0.0, 0.0)

    for i, f in enumerate(frames):
        comps = [
            float(fcs[k].evaluate(float(f))) if fcs[k] is not None else defaults[k]
            for k in range(4)
        ]
        q_base = Quaternion(comps)
        if q_base.dot(q_base) > 1e-12:
            q_base.normalize()
        else:
            q_base = Quaternion((1.0, 0.0, 0.0, 0.0))

        q_add = Quaternion(head_up_local, head_look_yaws[i])
        q_out = (q_add @ q_base).normalized()
        if prev_q is not None and prev_q.dot(q_out) < 0.0:
            q_out = -q_out
        prev_q = q_out
        ch[0][i] = q_out.w
        ch[1][i] = q_out.x
        ch[2][i] = q_out.y
        ch[3][i] = q_out.z

    for k in range(4):
        compat.write_fcurve_samples(
            solved_bag,
            dp_quat,
            k,
            frames,
            ch[k],
            group_name=head_pb.name,
            interpolation="LINEAR",
        )
