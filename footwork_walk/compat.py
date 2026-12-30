# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender 5.0–5.3 Slotted Action & Channelbag compatibility layer."""

from __future__ import annotations

import functools
import re
from typing import Iterable, Optional, Sequence

import bpy
import numpy as np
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


@functools.lru_cache(maxsize=4096)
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
    if prop.startswith("[") or prop.startswith("."):
        return f'pose.bones["{escaped}"]{prop}'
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


_BAG_WRITE_CACHE: dict[int, dict] = {}


def invalidate_bag_write_cache(channelbag=None) -> None:
    """Invalidate cached F-curve write metadata for a channelbag or all channelbags."""
    if channelbag is None:
        _BAG_WRITE_CACHE.clear()
        return
    try:
        _BAG_WRITE_CACHE.pop(int(channelbag.as_pointer()), None)
    except Exception:
        _BAG_WRITE_CACHE.clear()


def assign_action_to_object(
    obj: bpy.types.Object,
    action: Optional[bpy.types.Action],
    slot: Optional[bpy.types.ActionSlot] = None,
) -> Optional[bpy.types.ActionSlot]:
    """Assign ``action`` and an explicit ``OBJECT`` slot onto ``obj.animation_data``."""
    ad = obj.animation_data
    if (
        ad is not None
        and action is not None
        and ad.action == action
        and ad.action_slot is not None
        and (slot is None or ad.action_slot == slot)
    ):
        return ad.action_slot

    ad = obj.animation_data_create()
    if action is None:
        ad.action = None
        return None

    if ad.action != action:
        ad.action = action
    resolved_slot = slot
    if resolved_slot is None or resolved_slot not in list(action.slots):
        resolved_slot = find_object_slot(action, obj)
    if resolved_slot is None and getattr(action, "library", None) is None:
        resolved_slot = action.slots.new("OBJECT", obj.name)
    if resolved_slot is not None and ad.action_slot != resolved_slot:
        ad.action_slot = resolved_slot
    return resolved_slot


def ensure_object_action(
    obj: bpy.types.Object,
    action_name: str,
    clear_existing: bool = False,
    use_fake_user: bool = True,
    bind_to_object: bool = True,
) -> tuple[bpy.types.Action, bpy.types.ActionSlot, object]:
    """Create or reuse local ``action_name``, bind slot for ``obj``, and return ``(action, slot, bag)``."""
    action = bpy.data.actions.get((action_name, None))
    if action is not None and getattr(action, "library", None) is not None:
        action = None
    if action is None:
        action = bpy.data.actions.new(action_name)

    if action.use_fake_user != use_fake_user:
        action.use_fake_user = use_fake_user
    slot = get_or_create_object_slot(action, obj)
    bag = ensure_channelbag(action, slot)

    if clear_existing:
        invalidate_bag_write_cache(bag)
        for fc in list(bag.fcurves):
            bag.fcurves.remove(fc)

    if bind_to_object:
        assign_action_to_object(obj, action, slot=slot)
    return action, slot, bag


def sync_nla_walk_strip(
    obj: bpy.types.Object,
    walk_action: bpy.types.Action,
    walk_slot: Optional[bpy.types.ActionSlot],
    acting_action: Optional[bpy.types.Action] = None,
    track_name: str = "FootWork_Base",
    frame_start: Optional[int] = None,
    frame_end: Optional[int] = None,
) -> None:
    """Layer ``walk_action`` in an NLA base track with optional additive ``acting_action`` on top."""
    ad = obj.animation_data_create()
    ad.use_nla = True
    if walk_slot is None:
        walk_slot = find_object_slot(walk_action, obj)

    f_s, f_e = get_action_frame_range(walk_action, walk_slot, fallback=(1, 25))
    if frame_start is not None:
        f_s = int(frame_start)
    if frame_end is not None:
        f_e = max(f_s + 1, int(frame_end))

    track = None
    for tr in ad.nla_tracks:
        if tr.name == track_name:
            track = tr
            break
    if track is None:
        track = ad.nla_tracks.new()
        track.name = track_name

    strip = None
    for st in track.strips:
        if st.name == "FootWork_Walk" or st.action == walk_action:
            strip = st
            break

    if strip is None:
        for st in list(track.strips):
            track.strips.remove(st)
        strip = track.strips.new("FootWork_Walk", f_s, walk_action)
    else:
        strip.action = walk_action

    strip.frame_start = float(f_s)
    strip.frame_end = float(f_e)
    strip.action_frame_start = float(f_s)
    strip.action_frame_end = float(f_e)
    strip.blend_type = "REPLACE"
    if walk_slot is not None and hasattr(strip, "action_slot"):
        try:
            strip.action_slot = walk_slot
        except Exception:
            pass

    # If user picked an additive acting action on top, assign it with COMBINE blend mode.
    if acting_action is not None and acting_action != walk_action:
        ad.action = acting_action
        act_slot = find_object_slot(acting_action, obj)
        if act_slot is None and getattr(acting_action, "library", None) is None:
            act_slot = get_or_create_object_slot(acting_action, obj)
        if act_slot is not None:
            ad.action_slot = act_slot
        ad.action_blend_type = "COMBINE"
        ad.action_influence = 1.0
    else:
        ad.action = None
        ad.action_blend_type = "REPLACE"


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


_INTERP_ENUM_CACHE: dict[str, int] = {}


def _interp_enum_value(interp: str) -> int:
    code = _INTERP_ENUM_CACHE.get(interp)
    if code is not None:
        return code
    try:
        enum_items = bpy.types.Keyframe.bl_rna.properties["interpolation"].enum_items
        for item in enum_items:
            _INTERP_ENUM_CACHE[item.identifier] = int(item.value)
    except Exception:
        _INTERP_ENUM_CACHE.setdefault("CONSTANT", 0)
        _INTERP_ENUM_CACHE.setdefault("LINEAR", 1)
        _INTERP_ENUM_CACHE.setdefault("BEZIER", 2)
    return _INTERP_ENUM_CACHE.get(interp, 1)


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
    n = len(frames)
    if n == 0:
        fc.keyframe_points.clear()
        return

    kps = fc.keyframe_points
    coords = np.empty(2 * n, dtype=np.float32)
    coords[0::2] = frames
    coords[1::2] = values

    fast_reuse = (
        len(kps) == n
        and interpolation != "BEZIER"
        and n >= 2
        and abs(float(kps[0].co.x) - float(frames[0])) < 1e-4
        and abs(float(kps[-1].co.x) - float(frames[-1])) < 1e-4
        and kps[0].interpolation == interpolation
        and kps[-1].interpolation == interpolation
    )
    if fast_reuse:
        kps.foreach_set("co", coords)
        return

    if len(kps) != n:
        kps.clear()
        kps.add(n)

    kps.foreach_set("co", coords)
    if interpolation == "BEZIER":
        for kp in kps:
            kp.interpolation = "BEZIER"
            kp.handle_left_type = "AUTO_CLAMPED"
            kp.handle_right_type = "AUTO_CLAMPED"
    else:
        interp_arr = np.full(n, _interp_enum_value(interpolation), dtype=np.int32)
        kps.foreach_set("interpolation", interp_arr)

    fc.update()


def batch_write_fcurves_f32(
    channelbag,
    channel_specs: Sequence[tuple[str, int, str, bool]],
    out_coords: np.ndarray,
    out_active: np.ndarray,
    n_frames: int,
    interpolation: str = "LINEAR",
    clear_inactive: bool = True,
) -> int:
    """Write all active ``out_coords`` rows to ``channelbag`` via fixed-size RNA foreach_set.

    Each entry in ``channel_specs`` is ``(data_path, array_index, group_name, is_constant)``.
    Returns the number of F-curves updated.
    """
    if channelbag is None or n_frames <= 0:
        return 0

    n_rows = min(len(channel_specs), int(out_active.shape[0]), int(out_coords.shape[0]))
    if n_rows <= 0:
        return 0

    active_np = np.asarray(out_active[:n_rows], dtype=bool)
    active_indices = np.flatnonzero(active_np)
    active_count = int(active_indices.size)
    if active_count == 0:
        if clear_inactive and len(channelbag.fcurves) > 0:
            invalidate_bag_write_cache(channelbag)
            for fc in list(channelbag.fcurves):
                channelbag.fcurves.remove(fc)
        return 0

    coords_src = out_coords[:n_rows, : 2 * n_frames]
    if coords_src.dtype != np.float32:
        coords_view = np.asarray(coords_src, dtype=np.float32)
    else:
        coords_view = coords_src

    r0 = int(active_indices[0])
    f0 = float(coords_view[r0, 0]) if n_frames >= 1 else 0.0
    fn = float(coords_view[r0, 2 * n_frames - 2]) if n_frames >= 2 else f0

    bag_ptr = int(channelbag.as_pointer())
    if clear_inactive and len(channelbag.fcurves) > active_count:
        active_key_set = {(channel_specs[int(r)][0], channel_specs[int(r)][1]) for r in active_indices}
        removed_any = False
        for fc_old in list(channelbag.fcurves):
            if (fc_old.data_path, fc_old.array_index) not in active_key_set:
                channelbag.fcurves.remove(fc_old)
                removed_any = True
        if removed_any:
            _BAG_WRITE_CACHE.pop(bag_ptr, None)

    specs_key = tuple(channel_specs[:n_rows])
    cache_entry = _BAG_WRITE_CACHE.get(bag_ptr)
    cache_hit = False
    cached_fcs: dict[int, object] = {}
    flat_vals: dict[int, float] = {}
    if (
        cache_entry is not None
        and cache_entry["specs_key"] == specs_key
        and cache_entry["n_frames"] == n_frames
        and cache_entry["f0"] == f0
        and cache_entry["fn"] == fn
        and cache_entry["interpolation"] == interpolation
        and cache_entry["n_fcurves"] == len(channelbag.fcurves)
    ):
        cache_hit = True
        cached_fcs = cache_entry["fcs"]
        flat_vals = cache_entry["flat_vals"]
    else:
        existing = {(fc.data_path, fc.array_index): fc for fc in channelbag.fcurves}

    if n_frames >= 3:
        ys = coords_view[:, 1::2]
        is_flat_arr = (np.max(ys, axis=1) - np.min(ys, axis=1)) <= 1e-6
        y0_arr = ys[:, 0]
    else:
        is_flat_arr = np.zeros(n_rows, dtype=bool)
        y0_arr = np.zeros(n_rows, dtype=np.float32)

    interp_std_arr = None
    interp_const_arr = None
    interp_2_std = None
    interp_2_const = None
    std_code = _interp_enum_value(interpolation)
    const_code = _interp_enum_value("CONSTANT")

    if not cache_hit:
        if len(_BAG_WRITE_CACHE) > 256:
            _BAG_WRITE_CACHE.clear()
        cached_fcs = {}
        flat_vals = {}

    written = 0
    for r_np in active_indices:
        r = int(r_np)
        data_path, arr_idx, group_name, is_const = channel_specs[r]
        target_interp = "CONSTANT" if is_const else interpolation

        fc = cached_fcs.get(r) if cache_hit else None
        if fc is not None:
            try:
                kps = fc.keyframe_points
                kps_len = len(kps)
            except ReferenceError:
                cache_hit = False
                existing = {(c.data_path, c.array_index): c for c in channelbag.fcurves}
                fc = existing.get((data_path, arr_idx))
                if fc is None:
                    fc = channelbag.fcurves.ensure(data_path, index=arr_idx, group_name=group_name)
                cached_fcs[r] = fc
                kps = fc.keyframe_points
                kps_len = len(kps)
        else:
            if cache_hit:
                existing = {(c.data_path, c.array_index): c for c in channelbag.fcurves}
                cache_hit = False
            fc = existing.get((data_path, arr_idx))
            if fc is None:
                fc = channelbag.fcurves.ensure(data_path, index=arr_idx, group_name=group_name)
            cached_fcs[r] = fc
            kps = fc.keyframe_points
            kps_len = len(kps)

        if bool(is_flat_arr[r]) and target_interp != "BEZIER":
            v0 = float(y0_arr[r])
            if cache_hit and kps_len == 2 and r in flat_vals and abs(flat_vals[r] - v0) <= 1e-7:
                written += 1
                continue
            flat_buf = np.array([f0, v0, fn, v0], dtype=np.float32)
            if kps_len != 2:
                kps.clear()
                kps.add(2)
            kps.foreach_set("co", flat_buf)
            if is_const:
                if interp_2_const is None:
                    interp_2_const = np.full(2, const_code, dtype=np.int32)
                kps.foreach_set("interpolation", interp_2_const)
            else:
                if interp_2_std is None:
                    interp_2_std = np.full(2, std_code, dtype=np.int32)
                kps.foreach_set("interpolation", interp_2_std)
            fc.update()
            flat_vals[r] = v0
            written += 1
            continue

        row_slice = coords_view[r]
        row_buf = row_slice if row_slice.flags.c_contiguous else np.ascontiguousarray(row_slice, dtype=np.float32)

        if cache_hit and r not in flat_vals and target_interp != "BEZIER" and kps_len == n_frames:
            kps.foreach_set("co", row_buf)
            written += 1
            continue

        flat_vals.pop(r, None)
        fast_reuse = (
            kps_len == n_frames
            and target_interp != "BEZIER"
            and n_frames >= 2
            and abs(float(kps[0].co[0]) - f0) < 1e-4
            and abs(float(kps[-1].co[0]) - fn) < 1e-4
            and kps[0].interpolation == target_interp
            and kps[-1].interpolation == target_interp
        )
        if fast_reuse:
            kps.foreach_set("co", row_buf)
            written += 1
            continue

        if kps_len != n_frames:
            kps.clear()
            kps.add(n_frames)

        kps.foreach_set("co", row_buf)
        if target_interp == "BEZIER":
            for kp in kps:
                kp.interpolation = "BEZIER"
                kp.handle_left_type = "AUTO_CLAMPED"
                kp.handle_right_type = "AUTO_CLAMPED"
        else:
            if is_const:
                if interp_const_arr is None:
                    interp_const_arr = np.full(n_frames, const_code, dtype=np.int32)
                kps.foreach_set("interpolation", interp_const_arr)
            else:
                if interp_std_arr is None:
                    interp_std_arr = np.full(n_frames, std_code, dtype=np.int32)
                kps.foreach_set("interpolation", interp_std_arr)

        fc.update()
        written += 1

    _BAG_WRITE_CACHE[bag_ptr] = {
        "specs_key": specs_key,
        "n_frames": n_frames,
        "f0": f0,
        "fn": fn,
        "interpolation": interpolation,
        "n_fcurves": len(channelbag.fcurves),
        "fcs": cached_fcs,
        "flat_vals": flat_vals,
    }
    return written


def decompose_and_write_bone_matrices(
    channelbag,
    pose_bone: bpy.types.PoseBone,
    frames: Sequence[float],
    basis_matrices: Sequence[Matrix],
    interpolation: str = "LINEAR",
    write_scale: Optional[bool] = None,
    skip_zero_location: bool = False,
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
    loc_deviates = False

    for i, mat in enumerate(basis_matrices):
        loc, rot, scl = mat.decompose()
        loc_x[i] = loc.x
        loc_y[i] = loc.y
        loc_z[i] = loc.z
        if abs(loc.x) > 1e-5 or abs(loc.y) > 1e-5 or abs(loc.z) > 1e-5:
            loc_deviates = True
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
    if skip_zero_location and (not loc_deviates) and pose_bone.location.length_squared <= 1e-10:
        for idx in range(3):
            fc_loc = channelbag.fcurves.find(loc_path, index=idx)
            if fc_loc is not None:
                channelbag.fcurves.remove(fc_loc)
    else:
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


def rot_matrices_to_quats_np(rot_3x3: np.ndarray) -> np.ndarray:
    """Vectorized conversion of ``(M, 3, 3)`` rotation matrices to ``(M, 4)`` continuous unit quaternions."""
    m_cnt = int(rot_3x3.shape[0])
    q = np.empty((m_cnt, 4), dtype=np.float64)
    if m_cnt == 0:
        return q

    m00 = rot_3x3[:, 0, 0]
    m01 = rot_3x3[:, 0, 1]
    m02 = rot_3x3[:, 0, 2]
    m10 = rot_3x3[:, 1, 0]
    m11 = rot_3x3[:, 1, 1]
    m12 = rot_3x3[:, 1, 2]
    m20 = rot_3x3[:, 2, 0]
    m21 = rot_3x3[:, 2, 1]
    m22 = rot_3x3[:, 2, 2]

    tr = m00 + m11 + m22
    c0 = tr > 0.0
    c1 = (~c0) & (m00 > m11) & (m00 > m22)
    c2 = (~c0) & (~c1) & (m11 > m22)
    c3 = (~c0) & (~c1) & (~c2)

    if np.any(c0):
        s = np.sqrt(np.maximum(tr[c0] + 1.0, 1e-16)) * 2.0
        q[c0, 0] = 0.25 * s
        q[c0, 1] = (m21[c0] - m12[c0]) / s
        q[c0, 2] = (m02[c0] - m20[c0]) / s
        q[c0, 3] = (m10[c0] - m01[c0]) / s
    if np.any(c1):
        s = np.sqrt(np.maximum(1.0 + m00[c1] - m11[c1] - m22[c1], 1e-16)) * 2.0
        q[c1, 0] = (m21[c1] - m12[c1]) / s
        q[c1, 1] = 0.25 * s
        q[c1, 2] = (m01[c1] + m10[c1]) / s
        q[c1, 3] = (m02[c1] + m20[c1]) / s
    if np.any(c2):
        s = np.sqrt(np.maximum(1.0 + m11[c2] - m00[c2] - m22[c2], 1e-16)) * 2.0
        q[c2, 0] = (m02[c2] - m20[c2]) / s
        q[c2, 1] = (m01[c2] + m10[c2]) / s
        q[c2, 2] = 0.25 * s
        q[c2, 3] = (m12[c2] + m21[c2]) / s
    if np.any(c3):
        s = np.sqrt(np.maximum(1.0 + m22[c3] - m00[c3] - m11[c3], 1e-16)) * 2.0
        q[c3, 0] = (m10[c3] - m01[c3]) / s
        q[c3, 1] = (m02[c3] + m20[c3]) / s
        q[c3, 2] = (m12[c3] + m21[c3]) / s
        q[c3, 3] = 0.25 * s

    norms = np.linalg.norm(q, axis=1, keepdims=True)
    bad = norms[:, 0] < 1e-12
    if np.any(bad):
        q[bad] = np.array([1.0, 0.0, 0.0, 0.0])
        norms[bad] = 1.0
    q /= norms

    for k in range(1, m_cnt):
        if float(np.dot(q[k - 1], q[k])) < 0.0:
            q[k:] = -q[k:]
    return q


def rot_matrices_to_quats_batch_np(rot_km33: np.ndarray) -> np.ndarray:
    """Vectorized branchless conversion of ``(K, M, 3, 3)`` rotation matrices to ``(K, M, 4)`` continuous unit quaternions."""
    k_cnt = int(rot_km33.shape[0])
    m_cnt = int(rot_km33.shape[1]) if k_cnt > 0 else 0
    if k_cnt == 0 or m_cnt == 0:
        return np.empty((k_cnt, m_cnt, 4), dtype=np.float64)

    n_tot = k_cnt * m_cnt
    r = rot_km33.reshape((n_tot, 3, 3))
    m00, m01, m02 = r[:, 0, 0], r[:, 0, 1], r[:, 0, 2]
    m10, m11, m12 = r[:, 1, 0], r[:, 1, 1], r[:, 1, 2]
    m20, m21, m22 = r[:, 2, 0], r[:, 2, 1], r[:, 2, 2]

    t0 = 1.0 + m00 + m11 + m22
    t1 = 1.0 + m00 - m11 - m22
    t2 = 1.0 - m00 + m11 - m22
    t3 = 1.0 - m00 - m11 + m22

    d21_12 = m21 - m12
    d02_20 = m02 - m20
    d10_01 = m10 - m01
    s01_10 = m01 + m10
    s02_20 = m02 + m20
    s12_21 = m12 + m21

    cands = np.empty((4, n_tot, 4), dtype=np.float64)
    cands[0, :, 0] = t0
    cands[0, :, 1] = d21_12
    cands[0, :, 2] = d02_20
    cands[0, :, 3] = d10_01
    cands[1, :, 0] = d21_12
    cands[1, :, 1] = t1
    cands[1, :, 2] = s01_10
    cands[1, :, 3] = s02_20
    cands[2, :, 0] = d02_20
    cands[2, :, 1] = s01_10
    cands[2, :, 2] = t2
    cands[2, :, 3] = s12_21
    cands[3, :, 0] = d10_01
    cands[3, :, 1] = s02_20
    cands[3, :, 2] = s12_21
    cands[3, :, 3] = t3

    best = np.argmax(np.stack((t0, t1, t2, t3), axis=0), axis=0)
    q = cands[best, np.arange(n_tot)]
    q *= 1.0 / np.sqrt(np.maximum(np.sum(q * q, axis=1, keepdims=True), 1e-24))
    q = q.reshape((k_cnt, m_cnt, 4))
    if m_cnt > 1:
        flips = np.sum(q[:, :-1] * q[:, 1:], axis=2) < 0.0
        signs = np.where(np.logical_xor.accumulate(flips, axis=1), -1.0, 1.0)
        q[:, 1:] *= signs[:, :, None]
    return q


def batch_write_synthesized_bone_arrays(
    channelbag,
    slot_pbs: Sequence[Optional[bpy.types.PoseBone]],
    basis_arr: np.ndarray,
    frames_f32: np.ndarray,
    prop_specs_and_vals: Sequence[tuple[str, int, str, float]],
    interpolation: str = "LINEAR",
    skip_zero_location: bool = True,
    solved_set: Optional[set[str]] = None,
    write_to_bag: bool = True,
) -> tuple[list[tuple[str, str, np.ndarray]], list[tuple[str, int, str, str, np.ndarray]]]:
    """Batch-write Rust synthesized bone matrices + prop keys and return unsolved curve data."""
    m = int(frames_f32.size)
    if (write_to_bag and channelbag is None) or m <= 0:
        return [], []

    solved = solved_set or set()
    channel_specs: list[tuple[str, int, str, bool]] = []
    val_rows: list[np.ndarray] = []
    quat_items: list[tuple[str, str, np.ndarray]] = []
    scalar_items: list[tuple[str, int, str, str, np.ndarray]] = []

    for dp, arr_idx, gname, const_val in prop_specs_and_vals:
        arr = np.full(m, float(const_val), dtype=np.float64)
        if write_to_bag:
            channel_specs.append((dp, int(arr_idx), gname, True))
            val_rows.append(arr)
        if gname not in solved:
            scalar_items.append((dp, int(arr_idx), gname, '["prop"]', arr))

    if write_to_bag:
        active_slots = [(s_i, pb) for s_i, pb in enumerate(slot_pbs) if pb is not None]
    else:
        active_slots = [
            (s_i, pb)
            for s_i, pb in enumerate(slot_pbs)
            if pb is not None and pb.name not in solved
        ]
    if active_slots:
        slot_indices = [s_i for s_i, _pb in active_slots]
        all_quats = rot_matrices_to_quats_batch_np(basis_arr[slot_indices, :m, :3, :3])
    else:
        all_quats = np.empty((0, m, 4), dtype=np.float64)

    for a_i, (s_i, pb) in enumerate(active_slots):
        bname = pb.name
        locs = basis_arr[s_i, :m, :3, 3]
        loc_dev = bool(np.max(np.abs(locs)) > 1e-5)
        if not (skip_zero_location and (not loc_dev) and pb.location.length_squared <= 1e-10):
            dp_loc = pose_bone_data_path(bname, "location")
            is_unsolved = bname not in solved
            for k in range(3):
                arr_k = np.ascontiguousarray(locs[:, k], dtype=np.float64)
                if write_to_bag:
                    channel_specs.append((dp_loc, k, bname, False))
                    val_rows.append(arr_k)
                if is_unsolved:
                    scalar_items.append((dp_loc, k, bname, ".location", arr_k))

        quats = all_quats[a_i]
        rm = pb.rotation_mode
        is_unsolved = bname not in solved
        if rm == "QUATERNION":
            dp_rot = pose_bone_data_path(bname, "rotation_quaternion")
            if write_to_bag:
                for k in range(4):
                    channel_specs.append((dp_rot, k, bname, False))
                    val_rows.append(quats[:, k])
            if is_unsolved:
                quat_items.append((dp_rot, bname, quats))
        elif rm == "AXIS_ANGLE":
            dp_rot = pose_bone_data_path(bname, "rotation_axis_angle")
            aa_mat = np.empty((4, m), dtype=np.float64)
            prev_ax: Optional[Vector] = None
            for k in range(m):
                ax, ang = Quaternion((quats[k, 0], quats[k, 1], quats[k, 2], quats[k, 3])).to_axis_angle()
                if ax.length_squared < 1e-12:
                    ax = Vector((0.0, 0.0, 1.0))
                    ang = 0.0
                else:
                    ax.normalize()
                if prev_ax is not None and prev_ax.dot(ax) < 0.0:
                    ax = -ax
                    ang = -ang
                prev_ax = ax
                aa_mat[0, k] = ang
                aa_mat[1, k] = ax.x
                aa_mat[2, k] = ax.y
                aa_mat[3, k] = ax.z
            for k in range(4):
                if write_to_bag:
                    channel_specs.append((dp_rot, k, bname, False))
                    val_rows.append(aa_mat[k])
                if is_unsolved:
                    scalar_items.append((dp_rot, k, bname, ".rotation_axis_angle", aa_mat[k]))
        else:
            dp_rot = pose_bone_data_path(bname, "rotation_euler")
            eu_fast = None
            if rm == "XYZ":
                rmat = basis_arr[s_i, :m, :3, :3]
                cy = np.hypot(rmat[:, 0, 0], rmat[:, 1, 0])
                if bool(np.all(cy > 1e-6)):
                    eu_fast = np.empty((3, m), dtype=np.float64)
                    eu_fast[0] = np.unwrap(np.arctan2(rmat[:, 2, 1], rmat[:, 2, 2]))
                    eu_fast[1] = np.unwrap(np.arctan2(-rmat[:, 2, 0], cy))
                    eu_fast[2] = np.unwrap(np.arctan2(rmat[:, 1, 0], rmat[:, 0, 0]))
            if eu_fast is not None:
                eu_mat = eu_fast
            else:
                eu_mat = np.empty((3, m), dtype=np.float64)
                prev_e: Optional[Euler] = None
                for k in range(m):
                    qv = Quaternion((quats[k, 0], quats[k, 1], quats[k, 2], quats[k, 3]))
                    e = qv.to_euler(rm, prev_e) if prev_e is not None else qv.to_euler(rm)
                    prev_e = e
                    eu_mat[0, k] = e.x
                    eu_mat[1, k] = e.y
                    eu_mat[2, k] = e.z
            for k in range(3):
                if write_to_bag:
                    channel_specs.append((dp_rot, k, bname, False))
                    val_rows.append(eu_mat[k])
                if is_unsolved:
                    scalar_items.append((dp_rot, k, bname, ".rotation_euler", eu_mat[k]))

    if not write_to_bag:
        return quat_items, scalar_items

    n_ch = len(channel_specs)
    if n_ch == 0:
        for fc in list(channelbag.fcurves):
            channelbag.fcurves.remove(fc)
        invalidate_bag_write_cache(channelbag)
        return quat_items, scalar_items

    bag_ptr = int(channelbag.as_pointer())
    specs_key = tuple(channel_specs)
    cache_entry = _BAG_WRITE_CACHE.get(bag_ptr)
    if (
        len(channelbag.fcurves) > 0
        and (cache_entry is None or cache_entry["specs_key"] != specs_key)
    ):
        valid_keys = {(s[0], s[1]) for s in channel_specs}
        for fc_old in list(channelbag.fcurves):
            if (fc_old.data_path, fc_old.array_index) not in valid_keys:
                channelbag.fcurves.remove(fc_old)
        _BAG_WRITE_CACHE.pop(bag_ptr, None)

    out_coords = np.empty((n_ch, 2 * m), dtype=np.float32)
    out_coords[:, 0::2] = frames_f32[None, :]
    out_coords[:, 1::2] = np.asarray(val_rows, dtype=np.float32)
    out_active = np.ones(n_ch, dtype=np.uint8)
    batch_write_fcurves_f32(
        channelbag,
        channel_specs,
        out_coords,
        out_active,
        m,
        interpolation=interpolation,
        clear_inactive=True,
    )
    return quat_items, scalar_items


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
    """Simplify dense keyframes in ``channelbag`` using Rust/Python RDP vertical error tolerance.

    Returns ``(keys_before, keys_after)``.
    """
    if channelbag is None:
        return 0, 0

    invalidate_bag_write_cache(channelbag)
    from . import rust_backend

    filter_bones = set(bone_names) if bone_names is not None else None
    before_total = 0
    after_total = 0
    use_rust = rust_backend.is_available()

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
        raw_coords = np.empty(2 * n, dtype=np.float32)
        kps.foreach_get("co", raw_coords)
        xs = raw_coords[0::2]
        ys = raw_coords[1::2]

        kept: Optional[list[int]] = None
        if use_rust:
            kept = rust_backend.rdp_indices_2d_rust(xs, ys, tol)
        if kept is None:
            pts = list(zip(xs.tolist(), ys.tolist()))
            kept = _rdp_indices(pts, tol)

        if len(kept) >= n:
            after_total += n
            continue

        kept_idx = np.asarray(kept, dtype=np.int32)
        interp = kps[0].interpolation
        nk = int(kept_idx.size)
        out_coords = np.empty(2 * nk, dtype=np.float32)
        out_coords[0::2] = xs[kept_idx]
        out_coords[1::2] = ys[kept_idx]

        kps.clear()
        kps.add(nk)
        kps.foreach_set("co", out_coords)
        if interp == "BEZIER":
            for kp in kps:
                kp.interpolation = "BEZIER"
                kp.handle_left_type = "AUTO_CLAMPED"
                kp.handle_right_type = "AUTO_CLAMPED"
        else:
            interp_arr = np.full(nk, _interp_enum_value(interp), dtype=np.int32)
            kps.foreach_set("interpolation", interp_arr)
        fc.update()
        after_total += nk

    return before_total, after_total
