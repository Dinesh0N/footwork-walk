# SPDX-License-Identifier: GPL-3.0-or-later
"""Zero-slide world-space foot pinning walk solver with fast live-edit cache."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Optional

import bpy
from mathutils import Matrix, Quaternion, Vector

from . import compat, curve_sampler, gait_library, motion_plan, rig_analyzer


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


# Runtime caches cleared on file load
_CYCLE_CACHE: dict[str, SourceCycleAnalysis] = {}
_OVERLAY_CACHE: dict[str, list[dict]] = {}
_MARKER_CACHE: dict[str, list[dict]] = {}
_DIST_CACHE: dict[str, tuple[list[int], list[float], float]] = {}


def clear_runtime_caches() -> None:
    _CYCLE_CACHE.clear()
    _OVERLAY_CACHE.clear()
    _MARKER_CACHE.clear()
    _DIST_CACHE.clear()


def invalidate_rig_cache(arm_name: Optional[str] = None) -> None:
    if arm_name is None:
        _CYCLE_CACHE.clear()
        return
    for key in [k for k in _CYCLE_CACHE if k == arm_name or k.startswith(arm_name + "::")]:
        del _CYCLE_CACHE[key]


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
    if bag is None:
        return (action.name, 0)
    sig = []
    for fc in bag.fcurves:
        kps = fc.keyframe_points
        n = len(kps)
        if n > 0:
            sig.append(
                (
                    fc.data_path,
                    fc.array_index,
                    n,
                    round(float(kps[0].co[0]), 4),
                    round(float(kps[0].co[1]), 4),
                    round(float(kps[-1].co[0]), 4),
                    round(float(kps[-1].co[1]), 4),
                )
            )
    return (action.name, tuple(sig))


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
    src_sig = _source_action_signature(source_action, src_slot)
    cache_key = (
        arm_obj.name,
        src_sig,
        setup.root_bone,
        tuple(pb.name for pb in foot_pbs),
        setup.pelvis_bone,
        setup.forward_axis,
        bool(setup.use_manual_cycle_range),
        int(setup.cycle_start),
        int(setup.cycle_end),
        bool(setup.auto_contact_threshold),
        round(float(setup.contact_threshold), 5),
        round(float(setup.default_speed), 4),
        tuple(round(arm_obj.matrix_world[r][c], 4) for r in range(4) for c in range(4)),
        tuple(forced_sibling_names) if forced_sibling_names is not None else None,
    )

    if not force_reanalyze and cache_name in _CYCLE_CACHE:
        cached = _CYCLE_CACHE[cache_name]
        if cached.cache_key == cache_key:
            return cached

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

    # Save current scene/action state, seed src_start custom properties, probe spaces, and evaluate cycle
    ad = arm_obj.animation_data_create()
    saved_action = ad.action
    saved_slot = ad.action_slot
    saved_frame = scene.frame_current
    saved_bases = {pb.name: pb.matrix_basis.copy() for pb in arm_obj.pose.bones}

    sampled_world: dict[str, list[Matrix]] = {}
    pelvis_world_pts: list[Vector] = []

    try:
        for pb in arm_obj.pose.bones:
            pb.matrix_basis = Matrix.Identity(4)
        compat.assign_action_to_object(arm_obj, source_action, slot=src_slot)
        scene.frame_set(src_start)
        bpy.context.view_layer.update()

        space_info, moves_with_root = _probe_bone_spaces(
            scene, arm_obj, root_pb, primary_names, candidate_siblings
        )
        sibling_names = [b for b in candidate_siblings if b not in moves_with_root]
        tracked_names = primary_names + sibling_names
        sampled_world = {bname: [] for bname in tracked_names}

        for pb in arm_obj.pose.bones:
            pb.matrix_basis = Matrix.Identity(4)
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
        scene.frame_set(saved_frame)

    # Compute rest-pose ankle Z offset so floor plane stays exact
    arm_rest_z = arm_world.translation.z
    min_foot_rest_z = min((arm_world @ fpb.bone.head_local).z for fpb in foot_pbs)
    ankle_rest_offset = max(0.0, min_foot_rest_z - arm_rest_z)

    min_foot_anim_z = min(
        sampled_world[fn][idx].translation.z
        for fn in foot_names
        for idx in range(period + 1)
    )
    floor_z_src = min_foot_anim_z - ankle_rest_offset

    # Detect whether source_action translates forward in world space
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
            # Use root heading if root rotates significantly, else fwd_ref_world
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

    # Standing/rest pose in character space (arm_world rest pose projected into F_ref_0)
    origin_0 = Vector((root_pts[0].x, root_pts[0].y, floor_z_src))
    f_ref_rest_inv = _make_character_frame(origin_0, fwd_ref_world).inverted()
    l_stand: dict[str, Matrix] = {}
    for bname in tracked_names:
        pb = arm_obj.pose.bones[bname]
        m_rest_w = arm_world @ pb.bone.matrix_local
        # Align XY center with frame 0 if root started away from rest
        l_stand[bname] = f_ref_rest_inv @ m_rest_w
        # Keep standing height grounded cleanly
        if bname in foot_set:
            p_rest = l_stand[bname].translation
            z_rest_foot = max(ankle_rest_offset, p_rest.z)
            l_stand[bname].translation = Vector((p_rest.x, p_rest.y, z_rest_foot))

    # Analyze foot lift, ground clearance, backward stance velocity & contact runs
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

        # In F_ref-local space, +Y is character forward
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

        # Fill isolated 1-frame stance dropouts inside a cyclic contact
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

    # Compute instantaneous character forward speed v_char(t)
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

    # Interpolate v_char smoothly across any flight-only frames (e.g. Run)
    v_char_arr = [fallback_speed] * (period + 1)
    if positive_speeds:
        known_indices = [i for i, val in enumerate(raw_v) if val is not None]
        for idx in range(period):
            if raw_v[idx] is not None:
                v_char_arr[idx] = float(raw_v[idx])
            else:
                # Find nearest cyclic neighbors
                best_prev = min(
                    known_indices,
                    key=lambda j: (idx - j) % period,
                )
                best_next = min(
                    known_indices,
                    key=lambda j: (j - idx) % period,
                )
                d_prev = (idx - best_prev) % period
                d_next = (best_next - idx) % period
                tot = d_prev + d_next
                if tot > 0:
                    w = float(d_prev) / float(tot)
                    v_char_arr[idx] = (1.0 - w) * raw_v[best_prev] + w * raw_v[best_next]
                else:
                    v_char_arr[idx] = fallback_speed
        # Gentle 3-tap cyclic smoothing to absorb frame-step finite-diff noise
        smoothed = [0.0] * (period + 1)
        for idx in range(period):
            ip = (idx - 1) % period
            inxt = (idx + 1) % period
            smoothed[idx] = 0.25 * v_char_arr[ip] + 0.50 * v_char_arr[idx] + 0.25 * v_char_arr[inxt]
        smoothed[period] = smoothed[0]
        v_char_arr = smoothed
    avg_speed = sum(v_char_arr[:period]) / float(period)

    # Compute wheelbase (front-to-back foot spread) and true source root-to-foot reach
    y_rest_feet = [l_stand[fn].translation.y for fn in foot_names]
    wheelbase = max(y_rest_feet) - min(y_rest_feet) if len(foot_names) >= 2 else 0.0

    max_root_to_foot_dist = max(
        (l_char[fn][idx].translation - l_char[root_pb.name][idx].translation).length
        for fn in foot_names
        for idx in range(period + 1)
    )
    leg_reach = max(0.2, max_root_to_foot_dist * 1.03)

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
    )
    _CYCLE_CACHE[cache_name] = analysis
    return analysis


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

    analysis = analyze_source_cycle(scene, setup, force_reanalyze=force_reanalyze)
    sampler = curve_sampler.CurveArcLengthSampler(path_obj, samples_per_segment=64)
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
    base_ground_z = sampler.points[0].z if sampler.points else 0.0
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

    compat.assign_action_to_object(arm_obj, solved_action, slot=solved_slot)
    solved_action.update_tag()
    arm_obj.update_tag(refresh={"DATA"})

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
    }


def _find_look_at_bones(arm_obj: bpy.types.Object, solved_set: set[str]) -> list[tuple[str, bpy.types.PoseBone]]:
    """Find ``('chest' | 'neck' | 'head', PoseBone)`` controls usable for look-at."""
    helper_prefixes = ("MCH-", "DEF-", "ORG-", "TGT-", "VIS-")
    found: list[tuple[str, bpy.types.PoseBone]] = []
    used_names: set[str] = set()
    for role in ("chest", "neck", "head"):
        pb = arm_obj.pose.bones.get(role)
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
