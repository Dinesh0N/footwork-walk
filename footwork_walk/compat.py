# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender 5.0–5.3 Slotted Action & Channelbag compatibility layer."""

from __future__ import annotations

import re
from typing import Iterable, Optional, Sequence

import bpy
from bpy_extras import anim_utils
from mathutils import Euler, Matrix, Quaternion, Vector


_POSE_BONE_PATH_RE = re.compile(
    r'^pose\.bones\[(?:"((?:\\.|[^"\\])*)"|\'((?:\\.|[^\'\\])*)\')\](.*)$'
)

TRANSFORM_SUFFIXES = (
    ".location",
    ".rotation_quaternion",
    ".rotation_euler",
    ".rotation_axis_angle",
    ".scale",
)


def extract_pose_bone_from_data_path(data_path: str) -> tuple[Optional[str], str]:
    """Parse ``pose.bones["Name"].prop`` into ``(bone_name, '.prop')``."""
    m = _POSE_BONE_PATH_RE.match(data_path)
    if not m:
        return None, ""
    raw_name = m.group(1) if m.group(1) is not None else m.group(2)
    bone_name = raw_name.replace('\\"', '"').replace("\\'", "'").replace("\\\\", "\\")
    return bone_name, m.group(3)


def pose_bone_data_path(bone_name: str, prop: str) -> str:
    """Build safe RNA data_path for a pose bone property."""
    escaped = bone_name.replace("\\", "\\\\").replace('"', '\\"')
    return f'pose.bones["{escaped}"].{prop}'


def get_channelbag(
    action: Optional[bpy.types.Action],
    slot: Optional[bpy.types.ActionSlot],
):
    """Return existing ActionChannelbag for ``(action, slot)`` or ``None``."""
    if action is None or slot is None:
        return None
    return anim_utils.action_get_channelbag_for_slot(action, slot)


def ensure_channelbag(
    action: bpy.types.Action,
    slot: bpy.types.ActionSlot,
):
    """Return existing ActionChannelbag for ``(action, slot)``, creating layer/strip if needed."""
    return anim_utils.action_ensure_channelbag_for_slot(action, slot)


def find_object_slot(
    action: Optional[bpy.types.Action],
    obj: Optional[bpy.types.Object],
) -> Optional[bpy.types.ActionSlot]:
    """Find the most appropriate ``OBJECT`` slot on ``action`` for ``obj``."""
    if action is None:
        return None

    slots = list(action.slots)
    if not slots:
        return None

    if obj is not None:
        ad = obj.animation_data
        if ad is not None and ad.action == action and ad.action_slot is not None:
            if ad.action_slot in slots and ad.action_slot.target_id_type == "OBJECT":
                return ad.action_slot

    obj_slots = [s for s in slots if s.target_id_type == "OBJECT"]
    if not obj_slots:
        return None

    if obj is not None:
        expected_id = f"OB{obj.name}"
        for s in obj_slots:
            if s.name_display == obj.name or s.identifier == expected_id:
                return s

    if len(obj_slots) == 1:
        return obj_slots[0]

    for s in obj_slots:
        bag = get_channelbag(action, s)
        if bag is not None and len(bag.fcurves) > 0:
            return s

    return obj_slots[0]


def get_or_create_object_slot(
    action: bpy.types.Action,
    obj: bpy.types.Object,
) -> bpy.types.ActionSlot:
    """Find an ``OBJECT`` slot matching ``obj`` or create a new one."""
    expected_id = f"OB{obj.name}"
    for s in action.slots:
        if s.target_id_type == "OBJECT" and (
            s.name_display == obj.name or s.identifier == expected_id
        ):
            return s

    obj_slots = [s for s in action.slots if s.target_id_type == "OBJECT"]
    if len(obj_slots) == 1 and obj_slots[0].name_display in ("", "Legacy Slot"):
        return obj_slots[0]

    return action.slots.new("OBJECT", obj.name)


def assign_action_to_object(
    obj: bpy.types.Object,
    action: Optional[bpy.types.Action],
    slot: Optional[bpy.types.ActionSlot] = None,
) -> Optional[bpy.types.ActionSlot]:
    """Assign ``action`` and an explicit ``OBJECT`` slot onto ``obj.animation_data``."""
    ad = obj.animation_data_create()
    if action is None:
        ad.action = None
        return None

    ad.action = action
    resolved_slot = slot
    if resolved_slot is None or resolved_slot not in list(action.slots):
        resolved_slot = find_object_slot(action, obj)
    if resolved_slot is None:
        resolved_slot = action.slots.new("OBJECT", obj.name)
    ad.action_slot = resolved_slot
    return resolved_slot


def ensure_object_action(
    obj: bpy.types.Object,
    action_name: str,
    clear_existing: bool = False,
    use_fake_user: bool = True,
) -> tuple[bpy.types.Action, bpy.types.ActionSlot, object]:
    """Create or reuse ``action_name``, bind slot for ``obj``, and return ``(action, slot, bag)``."""
    action = bpy.data.actions.get(action_name)
    if action is None:
        action = bpy.data.actions.new(action_name)

    action.use_fake_user = use_fake_user
    slot = get_or_create_object_slot(action, obj)
    bag = ensure_channelbag(action, slot)

    if clear_existing:
        for fc in list(bag.fcurves):
            bag.fcurves.remove(fc)

    assign_action_to_object(obj, action, slot=slot)
    return action, slot, bag


def get_action_frame_range(
    action: Optional[bpy.types.Action],
    slot: Optional[bpy.types.ActionSlot],
    fallback: tuple[int, int] = (1, 25),
) -> tuple[int, int]:
    """Compute integer ``(start, end)`` range from the F-curves in ``(action, slot)``."""
    bag = get_channelbag(action, slot)
    if bag is None or len(bag.fcurves) == 0:
        return fallback

    min_f = float("inf")
    max_f = float("-inf")
    found = False
    for fc in bag.fcurves:
        kps = fc.keyframe_points
        if not kps:
            continue
        found = True
        for kp in kps:
            x = kp.co[0]
            if x < min_f:
                min_f = x
            if x > max_f:
                max_f = x

    if not found:
        return fallback
    s = int(round(min_f))
    e = int(round(max_f))
    if e <= s:
        e = s + 1
    return s, e


def clear_bone_transform_fcurves(channelbag, bone_names: set[str]) -> None:
    """Remove transform F-curves for any bone in ``bone_names`` from ``channelbag``."""
    if channelbag is None or not bone_names:
        return
    to_remove = []
    for fc in channelbag.fcurves:
        bname, suffix = extract_pose_bone_from_data_path(fc.data_path)
        if bname in bone_names and suffix in TRANSFORM_SUFFIXES:
            to_remove.append(fc)
    for fc in to_remove:
        channelbag.fcurves.remove(fc)


def write_fcurve_samples(
    channelbag,
    data_path: str,
    index: int,
    frames: Sequence[float],
    values: Sequence[float],
    group_name: str = "",
    interpolation: str = "LINEAR",
) -> None:
    """Create/replace an F-curve in ``channelbag`` with batched keyframe coordinates."""
    fc = channelbag.fcurves.ensure(data_path, index=index, group_name=group_name)
    fc.keyframe_points.clear()
    n = len(frames)
    if n == 0:
        return

    fc.keyframe_points.add(n)
    coords = [0.0] * (2 * n)
    coords[0::2] = frames
    coords[1::2] = values
    fc.keyframe_points.foreach_set("co", coords)

    for kp in fc.keyframe_points:
        kp.interpolation = interpolation
        if interpolation == "BEZIER":
            kp.handle_left_type = "AUTO_CLAMPED"
            kp.handle_right_type = "AUTO_CLAMPED"

    fc.update()


def decompose_and_write_bone_matrices(
    channelbag,
    pose_bone: bpy.types.PoseBone,
    frames: Sequence[float],
    basis_matrices: Sequence[Matrix],
    interpolation: str = "LINEAR",
    write_scale: Optional[bool] = None,
) -> None:
    """Decompose ``matrix_basis`` matrices and batch-write location/rotation/scale F-curves."""
    n = len(frames)
    if n == 0 or len(basis_matrices) != n:
        return

    loc_x = [0.0] * n
    loc_y = [0.0] * n
    loc_z = [0.0] * n
    scl_x = [1.0] * n
    scl_y = [1.0] * n
    scl_z = [1.0] * n

    rot_mode = pose_bone.rotation_mode
    if rot_mode == "QUATERNION":
        rot_channels = ([0.0] * n, [0.0] * n, [0.0] * n, [0.0] * n)
    elif rot_mode == "AXIS_ANGLE":
        rot_channels = ([0.0] * n, [0.0] * n, [0.0] * n, [0.0] * n)
    else:
        rot_channels = ([0.0] * n, [0.0] * n, [0.0] * n)

    prev_q: Optional[Quaternion] = None
    prev_euler: Optional[Euler] = None
    prev_axis: Optional[Vector] = None
    scale_deviates = False

    for i, mat in enumerate(basis_matrices):
        loc, rot, scl = mat.decompose()
        loc_x[i] = loc.x
        loc_y[i] = loc.y
        loc_z[i] = loc.z
        scl_x[i] = scl.x
        scl_y[i] = scl.y
        scl_z[i] = scl.z
        if (
            abs(scl.x - 1.0) > 1e-4
            or abs(scl.y - 1.0) > 1e-4
            or abs(scl.z - 1.0) > 1e-4
        ):
            scale_deviates = True

        q = rot.normalized()
        if rot_mode == "QUATERNION":
            if prev_q is not None and prev_q.dot(q) < 0.0:
                q = -q
            prev_q = q
            rot_channels[0][i] = q.w
            rot_channels[1][i] = q.x
            rot_channels[2][i] = q.y
            rot_channels[3][i] = q.z
        elif rot_mode == "AXIS_ANGLE":
            axis, angle = q.to_axis_angle()
            if axis.length_squared < 1e-12:
                axis = Vector((0.0, 0.0, 1.0))
                angle = 0.0
            else:
                axis.normalize()
            if prev_axis is not None and prev_axis.dot(axis) < 0.0:
                axis = -axis
                angle = -angle
            prev_axis = axis
            rot_channels[0][i] = angle
            rot_channels[1][i] = axis.x
            rot_channels[2][i] = axis.y
            rot_channels[3][i] = axis.z
        else:
            if prev_euler is not None:
                e = q.to_euler(rot_mode, prev_euler)
            else:
                e = q.to_euler(rot_mode)
            prev_euler = e
            rot_channels[0][i] = e.x
            rot_channels[1][i] = e.y
            rot_channels[2][i] = e.z

    bname = pose_bone.name
    loc_path = pose_bone_data_path(bname, "location")
    for idx, vals in enumerate((loc_x, loc_y, loc_z)):
        write_fcurve_samples(
            channelbag,
            loc_path,
            idx,
            frames,
            vals,
            group_name=bname,
            interpolation=interpolation,
        )

    if rot_mode == "QUATERNION":
        rot_path = pose_bone_data_path(bname, "rotation_quaternion")
    elif rot_mode == "AXIS_ANGLE":
        rot_path = pose_bone_data_path(bname, "rotation_axis_angle")
    else:
        rot_path = pose_bone_data_path(bname, "rotation_euler")

    for idx, vals in enumerate(rot_channels):
        write_fcurve_samples(
            channelbag,
            rot_path,
            idx,
            frames,
            vals,
            group_name=bname,
            interpolation=interpolation,
        )

    should_write_scale = scale_deviates if write_scale is None else write_scale
    if should_write_scale:
        scl_path = pose_bone_data_path(bname, "scale")
        for idx, vals in enumerate((scl_x, scl_y, scl_z)):
            write_fcurve_samples(
                channelbag,
                scl_path,
                idx,
                frames,
                vals,
                group_name=bname,
                interpolation=interpolation,
            )


def _is_subfoot_rocker_bone(bone_name: Optional[str]) -> bool:
    if not bone_name:
        return False
    low = bone_name.lower()
    return low.startswith(
        ("foot_heel_ik", "foot_spin_ik", "toe_ik", "foot_roll", "mch-foot_roll")
    )


def copy_and_loop_unsolved_fcurves(
    src_bag,
    dst_bag,
    solved_bone_names: set[str],
    src_start: float,
    src_end: float,
    dst_frames: Sequence[float],
    src_times: Optional[Sequence[float]] = None,
    settle_weights: Optional[Sequence[float]] = None,
    interpolation: str = "LINEAR",
) -> int:
    """Copy and loop all F-curves in ``src_bag`` not owned by ``solved_bone_names``.

    If ``src_times`` is supplied, it specifies the exact source evaluation frame
    for each destination frame. If ``settle_weights`` (0..1) is supplied,
    upper-body transforms blend smoothly toward their cycle-mean standing pose
    while foot rockers blend to identity and custom properties stay constant.
    """
    if src_bag is None or dst_bag is None or not dst_frames:
        return 0

    period = max(1.0, float(src_end) - float(src_start))
    if src_times is None:
        eval_times = [
            float(src_start) + ((float(f) - float(src_start)) % period)
            for f in dst_frames
        ]
    else:
        eval_times = [float(t) for t in src_times]

    has_settle = settle_weights is not None and any(w > 1e-5 for w in settle_weights)
    cycle_probe_times = [
        float(src_start) + period * (j / 24.0) for j in range(24)
    ]

    # Group quaternion curves so we preserve antipodal sign continuity across loops.
    quat_groups: dict[str, dict[int, object]] = {}
    other_fcurves = []

    for fc in src_bag.fcurves:
        bname, suffix = extract_pose_bone_from_data_path(fc.data_path)
        if bname in solved_bone_names and suffix in TRANSFORM_SUFFIXES:
            continue
        if suffix == ".rotation_quaternion" and fc.array_index in (0, 1, 2, 3):
            quat_groups.setdefault(fc.data_path, {})[fc.array_index] = fc
        else:
            other_fcurves.append((fc, bname or "", suffix))

    copied_count = 0

    for fc, group_name, suffix in other_fcurves:
        is_custom_prop = suffix.startswith("[")
        vals = [float(fc.evaluate(t)) for t in eval_times]

        if has_settle and not is_custom_prop and suffix in TRANSFORM_SUFFIXES:
            if _is_subfoot_rocker_bone(group_name):
                neutral_val = 1.0 if suffix == ".scale" else 0.0
            else:
                neutral_val = sum(float(fc.evaluate(t)) for t in cycle_probe_times) / float(
                    len(cycle_probe_times)
                )
            for i, sw in enumerate(settle_weights):
                if sw > 1e-5:
                    vals[i] = vals[i] * (1.0 - sw) + neutral_val * sw

        grp = fc.group.name if fc.group is not None else group_name
        fc_interp = "CONSTANT" if is_custom_prop else interpolation
        write_fcurve_samples(
            dst_bag,
            fc.data_path,
            fc.array_index,
            dst_frames,
            vals,
            group_name=grp,
            interpolation=fc_interp,
        )
        copied_count += 1

    for data_path, idx_map in quat_groups.items():
        bname, _ = extract_pose_bone_from_data_path(data_path)
        default_vals = [1.0, 0.0, 0.0, 0.0]
        n = len(eval_times)

        neutral_q = Quaternion((1.0, 0.0, 0.0, 0.0))
        if has_settle and not _is_subfoot_rocker_bone(bname):
            # Compute consistent cycle-mean quaternion
            q_acc = Vector((0.0, 0.0, 0.0, 0.0))
            ref_q: Optional[Quaternion] = None
            for t in cycle_probe_times:
                comps = [
                    float(idx_map[k].evaluate(t)) if k in idx_map else default_vals[k]
                    for k in range(4)
                ]
                qc = Quaternion(comps)
                if qc.dot(qc) > 1e-12:
                    qc.normalize()
                else:
                    qc = Quaternion((1.0, 0.0, 0.0, 0.0))
                if ref_q is None:
                    ref_q = qc
                elif ref_q.dot(qc) < 0.0:
                    qc = -qc
                q_acc += Vector((qc.w, qc.x, qc.y, qc.z))
            if q_acc.length_squared > 1e-12:
                neutral_q = Quaternion(q_acc).normalized()

        ch = [[0.0] * n, [0.0] * n, [0.0] * n, [0.0] * n]
        prev_q: Optional[Quaternion] = None
        for i, t in enumerate(eval_times):
            comps = [
                float(idx_map[k].evaluate(t)) if k in idx_map else default_vals[k]
                for k in range(4)
            ]
            q = Quaternion(comps)
            if q.dot(q) > 1e-12:
                q.normalize()
            else:
                q = Quaternion((1.0, 0.0, 0.0, 0.0))
            if has_settle:
                sw = settle_weights[i]
                if sw > 1e-5:
                    nq = neutral_q
                    if q.dot(nq) < 0.0:
                        nq = -nq
                    q = q.slerp(nq, sw).normalized()
            if prev_q is not None and prev_q.dot(q) < 0.0:
                q = -q
            prev_q = q
            ch[0][i] = q.w
            ch[1][i] = q.x
            ch[2][i] = q.y
            ch[3][i] = q.z

        for k in sorted(idx_map.keys()):
            src_fc = idx_map[k]
            grp = src_fc.group.name if src_fc.group is not None else (bname or "")
            write_fcurve_samples(
                dst_bag,
                data_path,
                k,
                dst_frames,
                ch[k],
                group_name=grp,
                interpolation=interpolation,
            )
            copied_count += 1

    return copied_count


def _rdp_indices(points: Sequence[tuple[float, float]], tol: float) -> list[int]:
    """Return sorted indices kept by Ramer-Douglas-Peucker vertical error simplification."""
    n = len(points)
    if n <= 2:
        return list(range(n))

    keep = [False] * n
    keep[0] = True
    keep[n - 1] = True
    stack = [(0, n - 1)]

    while stack:
        i0, i1 = stack.pop()
        if i1 - i0 <= 1:
            continue
        x0, y0 = points[i0]
        x1, y1 = points[i1]
        dx = x1 - x0
        max_err = -1.0
        max_idx = -1
        for i in range(i0 + 1, i1):
            xi, yi = points[i]
            if abs(dx) > 1e-9:
                y_lin = y0 + (y1 - y0) * ((xi - x0) / dx)
            else:
                y_lin = y0
            err = abs(yi - y_lin)
            if err > max_err:
                max_err = err
                max_idx = i

        if max_err > tol and max_idx > i0:
            keep[max_idx] = True
            stack.append((i0, max_idx))
            stack.append((max_idx, i1))

    return [i for i, flag in enumerate(keep) if flag]


def reduce_channelbag_keyframes(
    channelbag,
    bone_names: Optional[Iterable[str]] = None,
    pos_tol: float = 1e-4,
    rot_tol: float = 5e-4,
) -> tuple[int, int]:
    """Simplify dense keyframes in ``channelbag`` using RDP vertical error tolerance.

    Returns ``(keys_before, keys_after)``.
    """
    if channelbag is None:
        return 0, 0

    filter_bones = set(bone_names) if bone_names is not None else None
    before_total = 0
    after_total = 0

    for fc in channelbag.fcurves:
        kps = fc.keyframe_points
        n = len(kps)
        before_total += n
        if n <= 2:
            after_total += n
            continue

        bname, suffix = extract_pose_bone_from_data_path(fc.data_path)
        if filter_bones is not None and bname not in filter_bones:
            after_total += n
            continue

        tol = rot_tol if "rotation" in suffix else pos_tol
        pts = [(float(kp.co[0]), float(kp.co[1])) for kp in kps]
        kept = _rdp_indices(pts, tol)
        if len(kept) >= n:
            after_total += n
            continue

        kept_frames = [pts[i][0] for i in kept]
        kept_vals = [pts[i][1] for i in kept]
        interp = kps[0].interpolation

        fc.keyframe_points.clear()
        fc.keyframe_points.add(len(kept))
        coords = [0.0] * (2 * len(kept))
        coords[0::2] = kept_frames
        coords[1::2] = kept_vals
        fc.keyframe_points.foreach_set("co", coords)
        for kp in fc.keyframe_points:
            kp.interpolation = interp
            if interp == "BEZIER":
                kp.handle_left_type = "AUTO_CLAMPED"
                kp.handle_right_type = "AUTO_CLAMPED"
        fc.update()
        after_total += len(kept)

    return before_total, after_total
