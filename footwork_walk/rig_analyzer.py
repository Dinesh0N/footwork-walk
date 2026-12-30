# SPDX-License-Identifier: GPL-3.0-or-later
"""Universal rig structure analyzer and Pose Mode selection classifier."""

from __future__ import annotations

import re
from typing import Optional

import bpy
from mathutils import Vector


_FWD_AXIS_CACHE: dict[tuple, Vector] = {}


def clear_caches() -> None:
    """Clear cached per-rig static topology detections."""
    _FWD_AXIS_CACHE.clear()


_SIDE_L_RE = re.compile(r"(?:^|[._-])(l|left)(?:[._-]\d+)?$", re.IGNORECASE)
_SIDE_R_RE = re.compile(r"(?:^|[._-])(r|right)(?:[._-]\d+)?$", re.IGNORECASE)
_CAMEL_L_RE = re.compile(r"(?:Left|left)(?:[A-Z_.]|$)")
_CAMEL_R_RE = re.compile(r"(?:Right|right)(?:[A-Z_.]|$)")

_ROOT_TOKENS = (
    "root",
    "master",
    "traj",
    "c_traj",
    "torso",
    "hips",
    "hip",
    "pelvis",
    "cog",
    "body",
    "center",
    "base",
)

_MASTER_ROOT_TOKENS = ("root", "master", "traj", "c_traj")
_PELVIS_TOKENS = ("torso", "hips", "pelvis", "cog", "body", "c_root")

_FOOT_TOKENS = (
    "foot",
    "feet",
    "hoof",
    "paw",
    "toe",
    "ankle",
    "heel",
    "claw",
    "leg_ik",
    "legik",
    "ik_foot",
    "ikfoot",
    "ik_leg",
    "foot_target",
    "hoof_ik",
    "paw_ik",
)

_NON_FOOT_TOKENS = (
    "hand",
    "wrist",
    "finger",
    "thumb",
    "palm",
    "arm",
    "elbow",
    "shoulder",
    "clavicle",
    "head",
    "neck",
    "jaw",
    "eye",
    "ear",
    "spine",
    "chest",
    "rib",
    "tail",
    "wing",
)

FORWARD_ENUM_MAP = {
    "-Y": Vector((0.0, -1.0, 0.0)),
    "+Y": Vector((0.0, 1.0, 0.0)),
    "-X": Vector((-1.0, 0.0, 0.0)),
    "+X": Vector((1.0, 0.0, 0.0)),
}


def detect_bone_side(name: str) -> Optional[str]:
    """Return ``'L'``, ``'R'``, or ``None`` for a bone name."""
    if _SIDE_L_RE.search(name) or _CAMEL_L_RE.search(name):
        return "L"
    if _SIDE_R_RE.search(name) or _CAMEL_R_RE.search(name):
        return "R"
    low = name.lower()
    if low.startswith(("l_", "l.", "left_", "left.")):
        return "L"
    if low.startswith(("r_", "r.", "right_", "right.")):
        return "R"
    return None


def _has_any_token(name: str, tokens: tuple[str, ...]) -> bool:
    low = name.lower()
    return any(tok in low for tok in tokens)


def is_root_like_name(name: str) -> bool:
    return _has_any_token(name, _ROOT_TOKENS)


def is_foot_like_name(name: str) -> bool:
    if _has_any_token(name, _NON_FOOT_TOKENS) and not _has_any_token(
        name, ("foot", "hoof", "paw")
    ):
        return False
    return _has_any_token(name, _FOOT_TOKENS)


def _is_helper_name(name: str) -> bool:
    return name.startswith(("MCH-", "DEF-", "ORG-", "TGT-", "VIS-"))


def is_rigify_rig(arm_obj: Optional[bpy.types.Object]) -> bool:
    """Return True if ``arm_obj`` is any generated Rigify rig."""
    from . import rigify_custom

    return rigify_custom.inspect_rigify_profile(arm_obj) is not None


def is_rigify_human_rig(arm_obj: Optional[bpy.types.Object]) -> bool:
    """Return True if ``arm_obj`` is a generated Rigify biped (2-leg) rig."""
    from . import rigify_custom

    prof = rigify_custom.inspect_rigify_profile(arm_obj)
    return bool(prof is not None and prof.is_biped)


def is_rigify_metarig(arm_obj: Optional[bpy.types.Object]) -> bool:
    """Return True if ``arm_obj`` appears to be an un-generated Rigify Meta-Rig."""
    if arm_obj is None or arm_obj.type != "ARMATURE" or arm_obj.data is None:
        return False
    if is_rigify_rig(arm_obj):
        return False
    if "heel.02.L" in arm_obj.data.bones or "heel.02.R" in arm_obj.data.bones:
        return True
    return any(bool(getattr(pb, "rigify_type", "")) for pb in arm_obj.pose.bones)


def normalize_foot_control(
    arm_obj: bpy.types.Object,
    pb: bpy.types.PoseBone,
) -> bpy.types.PoseBone:
    """Promote child/rocker sub-controls (e.g. ``foot_heel_ik.L``, custom ``boot_heel_ik.L``) to master foot IK."""
    pbs = arm_obj.pose.bones
    from . import rigify_custom

    prof = rigify_custom.inspect_rigify_profile(arm_obj)
    if prof is not None:
        mapped = prof.subcontrol_to_end_ik.get(pb.name)
        if mapped and mapped in pbs:
            return pbs[mapped]

    for prefix in ("foot_heel_ik.", "foot_spin_ik.", "toe_ik.", "foot_fk.", "toe_fk."):
        if pb.name.startswith(prefix):
            suffix = pb.name[len(prefix) :]
            cand = pbs.get(f"foot_ik.{suffix}")
            if cand is not None:
                return cand
            side = detect_bone_side(pb.name)
            if side is not None:
                cand2 = pbs.get(f"foot_ik.{side}")
                if cand2 is not None:
                    return cand2

    cur = pb
    for _ in range(4):
        par = cur.parent
        if par is None or _is_helper_name(par.name) or is_root_like_name(par.name):
            break
        if all(cur.lock_location) or is_foot_like_name(par.name):
            cur = par
            continue
        break
    return cur


def _resolve_control_bone(
    arm_obj: bpy.types.Object,
    pb: bpy.types.PoseBone,
    depth: int = 0,
) -> bpy.types.PoseBone:
    """Trace helper bones (e.g. Rigify MCH/DEF) back to an animator control bone."""
    if depth > 4 or not _is_helper_name(pb.name):
        return pb

    for c in pb.constraints:
        if (
            c.type in ("COPY_TRANSFORMS", "COPY_LOCATION", "ARMATURE", "CHILD_OF")
            and getattr(c, "target", None) == arm_obj
        ):
            sub = getattr(c, "subtarget", "")
            if sub and sub in arm_obj.pose.bones and not _is_helper_name(sub):
                return arm_obj.pose.bones[sub]
        if c.type == "ARMATURE":
            for tgt in getattr(c, "targets", ()):
                if tgt.target == arm_obj and tgt.subtarget in arm_obj.pose.bones:
                    if not _is_helper_name(tgt.subtarget):
                        return arm_obj.pose.bones[tgt.subtarget]

    parent = pb.parent
    while parent is not None:
        if not _is_helper_name(parent.name):
            return parent
        parent = parent.parent
    return pb


def _is_bone_ancestor(
    arm_obj: bpy.types.Object,
    candidate: bpy.types.PoseBone,
    other: bpy.types.PoseBone,
) -> bool:
    """Return True if ``candidate`` is a hierarchy or constraint ancestor of ``other``."""
    cur = other.parent
    visited = {other.name}
    while cur is not None and cur.name not in visited:
        visited.add(cur.name)
        if cur.name == candidate.name:
            return True
        cur = cur.parent

    for c in other.constraints:
        if getattr(c, "target", None) == arm_obj and getattr(c, "subtarget", "") == candidate.name:
            return True
        if c.type == "ARMATURE":
            for tgt in getattr(c, "targets", ()):
                if tgt.target == arm_obj and tgt.subtarget == candidate.name:
                    return True
    return False


def _is_ancestor_of_any(
    arm_obj: bpy.types.Object,
    candidate: bpy.types.PoseBone,
    others: list[bpy.types.PoseBone],
) -> bool:
    return any(
        _is_bone_ancestor(arm_obj, candidate, other)
        for other in others
        if other.name != candidate.name
    )


def sort_feet_by_layout(
    arm_obj: bpy.types.Object,
    foot_pbs: list[bpy.types.PoseBone],
    fwd_arm: Vector,
) -> list[bpy.types.PoseBone]:
    """Sort foot bones front-to-back along ``fwd_arm``, then Left-to-Right."""
    fwd = Vector((fwd_arm.x, fwd_arm.y, 0.0))
    if fwd.length_squared < 1e-8:
        fwd = Vector((0.0, -1.0, 0.0))
    else:
        fwd.normalize()
    # Character's Right = fwd x +Z (Left = -Right)
    right = fwd.cross(Vector((0.0, 0.0, 1.0)))

    def _key(pb: bpy.types.PoseBone):
        pos = pb.bone.head_local
        front_score = round(float(pos.dot(fwd)), 2)
        right_score = float(pos.dot(right))
        return (-front_score, right_score, pb.name)

    return sorted(foot_pbs, key=_key)


def detect_forward_axis_armature(
    arm_obj: bpy.types.Object,
    root_pb: Optional[bpy.types.PoseBone],
    foot_pbs: list[bpy.types.PoseBone],
    forward_enum: str = "AUTO",
) -> Vector:
    """Detect or return the character's forward horizontal axis in Armature space."""
    if forward_enum in FORWARD_ENUM_MAP:
        return FORWARD_ENUM_MAP[forward_enum].copy()

    cache_key = (
        arm_obj.name,
        len(arm_obj.data.bones),
        root_pb.name if root_pb is not None else "",
        tuple(pb.name for pb in foot_pbs),
    )
    cached_fwd = _FWD_AXIS_CACHE.get(cache_key)
    if cached_fwd is not None:
        return cached_fwd.copy()

    score = Vector((0.0, 0.0, 0.0))

    # 1. Inspect IK chains and pole targets pointing to selected feet
    foot_names = {pb.name for pb in foot_pbs}
    for pb in arm_obj.pose.bones:
        for c in pb.constraints:
            if c.type != "IK" or c.target != arm_obj:
                continue
            resolved_sub = c.subtarget
            if resolved_sub in arm_obj.pose.bones:
                ctrl_sub = _resolve_control_bone(arm_obj, arm_obj.pose.bones[resolved_sub]).name
            else:
                ctrl_sub = resolved_sub
            if c.subtarget not in foot_names and ctrl_sub not in foot_names:
                continue

            # Pole vector relative to shin/knee midpoint (for biped/front-knee rigs)
            chain_len = c.chain_count if c.chain_count > 0 else 2
            top_pb = pb
            for _ in range(max(0, chain_len - 1)):
                if top_pb.parent is not None:
                    top_pb = top_pb.parent
            knee_pos = pb.bone.head_local
            line_mid = 0.5 * (top_pb.bone.head_local + pb.bone.tail_local)
            knee_bend = knee_pos - line_mid
            knee_xy = Vector((knee_bend.x, knee_bend.y, 0.0))

            if c.pole_target == arm_obj and c.pole_subtarget in arm_obj.pose.bones:
                pole_pb = arm_obj.pose.bones[c.pole_subtarget]
                pole_vec = pole_pb.bone.head_local - line_mid
                pole_xy = Vector((pole_vec.x, pole_vec.y, 0.0))
                if pole_xy.length_squared > 1e-6:
                    # Quadruped front knees/elbows point rear while rear knees point front;
                    # only add pole/knee vote strongly when >=2 feet share consistent direction
                    score += pole_xy.normalized() * 0.5
            elif knee_xy.length_squared > 1e-6:
                score += knee_xy.normalized() * 0.4

    # 2. Quadruped / creature axial layout: head/neck/chest vs pelvis/hips/tail
    head_pts: list[Vector] = []
    tail_pts: list[Vector] = []
    for bone in arm_obj.data.bones:
        low = bone.name.lower()
        if any(k in low for k in ("head", "snout", "nose", "muzzle", "jaw")):
            head_pts.append(bone.head_local)
        elif any(k in low for k in ("pelvis", "hips", "tail_01", "tail")):
            tail_pts.append(bone.head_local)
    if head_pts and tail_pts:
        avg_head = sum(head_pts, Vector((0.0, 0.0, 0.0))) / len(head_pts)
        avg_tail = sum(tail_pts, Vector((0.0, 0.0, 0.0))) / len(tail_pts)
        delta_xy = Vector((avg_head.x - avg_tail.x, avg_head.y - avg_tail.y, 0.0))
        if delta_xy.length > 0.15:
            score += delta_xy.normalized() * 2.0

    # 3. Toe / front-foot offset relative to ankle/foot head
    for bone in arm_obj.data.bones:
        low = bone.name.lower()
        if "toe" in low and not _is_helper_name(bone.name):
            d_xy = Vector(
                (bone.tail_local.x - bone.head_local.x, bone.tail_local.y - bone.head_local.y, 0.0)
            )
            if d_xy.length > 1e-4:
                score += d_xy.normalized() * 1.5

    # 3b. Rigify heel->foot_ik and foot_ik->toe_ik directional votes
    try:
        from . import rigify_custom

        prof = rigify_custom.inspect_rigify_profile(arm_obj)
        if prof is not None and prof.leg_limbs:
            db = arm_obj.data.bones
            for leg in prof.leg_limbs:
                end_b = db.get(leg.end_ik)
                if end_b is None:
                    continue
                if leg.heel_ctrl and leg.heel_ctrl in db:
                    dv = end_b.head_local - db[leg.heel_ctrl].head_local
                    dv_xy = Vector((dv.x, dv.y, 0.0))
                    if dv_xy.length > 1e-4:
                        score += dv_xy.normalized() * 2.5
                if leg.toe_ik and leg.toe_ik in db:
                    dv = db[leg.toe_ik].tail_local - end_b.head_local
                    dv_xy = Vector((dv.x, dv.y, 0.0))
                    if dv_xy.length > 1e-4:
                        score += dv_xy.normalized() * 2.0
    except Exception:
        pass

    # Snap to nearest cardinal Armature XY axis if clear, else default -Y
    if score.length < 0.1:
        res = Vector((0.0, -1.0, 0.0))
    elif abs(score.y) >= abs(score.x):
        res = Vector((0.0, 1.0 if score.y > 0.0 else -1.0, 0.0))
    else:
        res = Vector((1.0 if score.x > 0.0 else -1.0, 0.0, 0.0))

    if len(_FWD_AXIS_CACHE) > 128:
        _FWD_AXIS_CACHE.clear()
    _FWD_AXIS_CACHE[cache_key] = res.copy()
    return res


def classify_pose_selection(
    arm_obj: bpy.types.Object,
    selected_pose_bones: list[bpy.types.PoseBone],
    active_pose_bone: Optional[bpy.types.PoseBone],
) -> tuple[Optional[bpy.types.PoseBone], list[bpy.types.PoseBone], str]:
    """Classify selected PoseBones into ``(root_pb, foot_pbs, error_message)``."""
    unique_sel: list[bpy.types.PoseBone] = []
    seen: set[str] = set()
    for pb in selected_pose_bones:
        if pb is not None and pb.name not in seen:
            seen.add(pb.name)
            unique_sel.append(pb)

    if len(unique_sel) < 2:
        return (
            None,
            [],
            "Select at least 1 foot/hoof control and 1 root control in Pose Mode.",
        )

    active = active_pose_bone if active_pose_bone in unique_sel else unique_sel[-1]
    root_pb: Optional[bpy.types.PoseBone] = None

    active_side = detect_bone_side(active.name)
    active_is_foot = is_foot_like_name(active.name)
    active_is_root = is_root_like_name(active.name) and active_side is None

    others = [pb for pb in unique_sel if pb != active]
    active_is_ancestor = _is_ancestor_of_any(arm_obj, active, others)

    if (active_side is None and not active_is_foot) or active_is_root or active_is_ancestor:
        root_pb = active
    else:
        # User may have selected root first and a foot last; look for single clear root among others.
        candidates: list[tuple[int, bpy.types.PoseBone]] = []
        for pb in unique_sel:
            side = detect_bone_side(pb.name)
            if side is not None or is_foot_like_name(pb.name):
                continue
            pts = 0
            if is_root_like_name(pb.name):
                pts += 4
            if _is_ancestor_of_any(arm_obj, pb, [x for x in unique_sel if x != pb]):
                pts += 3
            if pts > 0:
                candidates.append((pts, pb))

        if candidates:
            candidates.sort(key=lambda item: item[0], reverse=True)
            root_pb = candidates[0][1]
        else:
            root_pb = active

    excluded_from_feet: set[bpy.types.PoseBone] = set()
    if root_pb is not None:
        excluded_from_feet.add(root_pb)

    # On Rigify rigs, if the user picked torso/hips alongside IK feet, promote to master 'root'
    # so root-parented IK feet, poles, and constraints travel cohesively.
    if is_rigify_rig(arm_obj) and root_pb is not None:
        from . import rigify_custom

        prof = rigify_custom.inspect_rigify_profile(arm_obj)
        if (
            prof is not None
            and root_pb.name in (prof.torso, prof.hips)
            and prof.root
            and prof.root in arm_obj.pose.bones
        ):
            root_pb = arm_obj.pose.bones[prof.root]
            excluded_from_feet.add(root_pb)
        elif root_pb.name in ("torso", "hips") and "root" in arm_obj.pose.bones:
            root_pb = arm_obj.pose.bones["root"]
            excluded_from_feet.add(root_pb)

    raw_feet = [pb for pb in unique_sel if pb not in excluded_from_feet]
    if not raw_feet:
        return None, [], "Could not separate root and foot controls from selection."

    foot_pbs: list[bpy.types.PoseBone] = []
    foot_seen: set[str] = set()
    for pb in raw_feet:
        norm_pb = normalize_foot_control(arm_obj, pb)
        if norm_pb != root_pb and norm_pb.name not in foot_seen:
            foot_seen.add(norm_pb.name)
            foot_pbs.append(norm_pb)

    if not foot_pbs:
        return None, [], "Could not separate root and foot controls from selection."

    fwd = detect_forward_axis_armature(arm_obj, root_pb, foot_pbs, "AUTO")
    foot_pbs = sort_feet_by_layout(arm_obj, foot_pbs, fwd)
    return root_pb, foot_pbs, ""


def auto_detect_rig_controls(arm_obj: bpy.types.Object) -> dict:
    """Structurally inspect ``arm_obj`` to locate root, pelvis, IK feet, and pole bones."""
    bones = list(arm_obj.data.bones)
    if not bones:
        return {"root": None, "pelvis": None, "feet": [], "poles": [], "ik_chains": {}}

    # Universal deterministic path for ANY generated Rigify rig (custom biped, dwarf, wolf, cat, horse, bird)
    from . import rigify_custom

    prof = rigify_custom.inspect_rigify_profile(arm_obj)
    if prof is not None and prof.root and prof.leg_limbs:
        pbs = arm_obj.pose.bones
        root_pb = pbs.get(prof.root)
        pelvis_pb = pbs.get(prof.torso) if prof.torso else None
        feet = [pbs[l.end_ik] for l in prof.leg_limbs if l.end_ik in pbs]
        poles = [pbs[l.pole_ctrl] for l in prof.leg_limbs if l.pole_ctrl and l.pole_ctrl in pbs]
        ik_chains = {}
        for l in prof.leg_limbs:
            chain = [pbs[n] for n in l.ik_bones[:2] if n in pbs]
            if chain:
                ik_chains[l.end_ik] = chain
        if root_pb is not None and feet:
            fwd = detect_forward_axis_armature(arm_obj, root_pb, feet, "AUTO")
            feet = sort_feet_by_layout(arm_obj, feet, fwd)
            return {
                "root": root_pb,
                "pelvis": pelvis_pb,
                "feet": feet,
                "poles": poles,
                "ik_chains": ik_chains,
            }

    z_vals = [b.head_local.z for b in bones] + [b.tail_local.z for b in bones]
    z_min = min(z_vals)
    z_max = max(z_vals)
    z_span = max(0.01, z_max - z_min)

    feet: list[bpy.types.PoseBone] = []
    feet_seen: set[str] = set()
    poles: list[bpy.types.PoseBone] = []
    poles_seen: set[str] = set()
    ik_chains: dict[str, list[bpy.types.PoseBone]] = {}

    # 1. Structural IK pass
    for pb in arm_obj.pose.bones:
        for c in pb.constraints:
            if c.type != "IK" or c.target != arm_obj or not c.subtarget:
                continue
            raw_target = arm_obj.pose.bones.get(c.subtarget)
            if raw_target is None:
                continue
            ctrl_target = normalize_foot_control(
                arm_obj, _resolve_control_bone(arm_obj, raw_target)
            )
            low = ctrl_target.name.lower()

            if _has_any_token(low, _NON_FOOT_TOKENS) and not _has_any_token(
                low, ("foot", "hoof", "paw")
            ):
                continue

            head_rel_z = (ctrl_target.bone.head_local.z - z_min) / z_span
            if head_rel_z <= 0.45 or is_foot_like_name(ctrl_target.name):
                if ctrl_target.name not in feet_seen:
                    feet_seen.add(ctrl_target.name)
                    feet.append(ctrl_target)
                chain_len = c.chain_count if c.chain_count > 0 else 2
                chain = [pb]
                cur = pb.parent
                for _ in range(max(0, chain_len - 1)):
                    if cur is not None:
                        chain.append(cur)
                        cur = cur.parent
                ik_chains[ctrl_target.name] = chain

                if c.pole_target == arm_obj and c.pole_subtarget in arm_obj.pose.bones:
                    pole_pb = _resolve_control_bone(
                        arm_obj, arm_obj.pose.bones[c.pole_subtarget]
                    )
                    if pole_pb.name not in poles_seen:
                        poles_seen.add(pole_pb.name)
                        poles.append(pole_pb)

    # 2. Naming fallback if structural pass found fewer than 2 feet
    if len(feet) < 2:
        for pb in arm_obj.pose.bones:
            if pb.name in feet_seen or _is_helper_name(pb.name):
                continue
            if is_foot_like_name(pb.name):
                head_rel_z = (pb.bone.head_local.z - z_min) / z_span
                if head_rel_z <= 0.45:
                    norm_pb = normalize_foot_control(arm_obj, pb)
                    if norm_pb.name not in feet_seen:
                        feet_seen.add(norm_pb.name)
                        feet.append(norm_pb)

    # 3. Root & Pelvis discovery
    root_pb: Optional[bpy.types.PoseBone] = None
    pelvis_pb: Optional[bpy.types.PoseBone] = None

    # Exact common root names first
    for cand_name in ("root", "Root", "c_traj", "c_root_master.x", "master", "Master"):
        if cand_name in arm_obj.pose.bones:
            root_pb = arm_obj.pose.bones[cand_name]
            break

    if root_pb is None:
        best_score = -1
        for pb in arm_obj.pose.bones:
            if _is_helper_name(pb.name) or pb.name in feet_seen or pb.name in poles_seen:
                continue
            if detect_bone_side(pb.name) is not None:
                continue
            sc = 0
            low = pb.name.lower()
            if any(tok in low for tok in _MASTER_ROOT_TOKENS):
                sc += 6
            elif is_root_like_name(pb.name):
                sc += 3
            if pb.parent is None:
                sc += 2
            if feet and _is_ancestor_of_any(arm_obj, pb, feet):
                sc += 4
            if (pb.bone.head_local.z - z_min) / z_span < 0.2:
                sc += 2
            if sc > best_score:
                best_score = sc
                root_pb = pb

    for cand_name in ("torso", "hips", "Hips", "pelvis", "Pelvis", "c_root.x", "cog", "COG"):
        if cand_name in arm_obj.pose.bones:
            pb = arm_obj.pose.bones[cand_name]
            if pb != root_pb:
                pelvis_pb = pb
                break

    if pelvis_pb is None:
        for pb in arm_obj.pose.bones:
            if pb == root_pb or _is_helper_name(pb.name) or pb.name in feet_seen:
                continue
            if detect_bone_side(pb.name) is None and _has_any_token(pb.name, _PELVIS_TOKENS):
                pelvis_pb = pb
                break

    if root_pb is None and pelvis_pb is not None:
        root_pb = pelvis_pb

    fwd = detect_forward_axis_armature(arm_obj, root_pb, feet, "AUTO")
    feet = sort_feet_by_layout(arm_obj, feet, fwd)

    return {
        "root": root_pb,
        "pelvis": pelvis_pb,
        "feet": feet,
        "poles": poles,
        "ik_chains": ik_chains,
    }
