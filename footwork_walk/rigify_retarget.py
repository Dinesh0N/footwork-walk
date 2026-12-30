# SPDX-License-Identifier: GPL-3.0-or-later
"""B_retarget_rigify mocap library, FK->IK/stabilization converter, and universal armature retargeter."""

from __future__ import annotations

import math
from pathlib import Path
import re
from typing import Optional

import bpy
import numpy as np
from mathutils import Euler, Matrix, Quaternion, Vector

from . import compat, library_rigs, live_handlers, rig_analyzer, rigify_custom


_ASSET_NPZ_PATH = Path(__file__).resolve().parent / "assets" / "b_retarget_rigify.npz"
_CANON_LEG_LEN = 0.985

MOCAP_PRESET_ITEMS = [
    ("NONE", "None (Procedural)", "Use procedural gait synthesis or custom Source Walk Action"),
    ("STANDARD_WALK", "Standard Walk", "B_retarget_rigify: rig_Standard_Walk (29f)"),
    ("WALKING", "Walking", "B_retarget_rigify: rig_Walking (25f)"),
    ("WALKING_ALT", "Walking Alt", "B_retarget_rigify: rig_Walking__1_ (22f)"),
    ("HAPPY_WALK", "Happy Walk", "B_retarget_rigify: rig_Happy_Walk (27f)"),
    ("BRUTAL_TO_HAPPY", "Brutal to Happy", "B_retarget_rigify: rig_Brutal_To_Happy_Walking (30f)"),
    ("CATWALK", "Catwalk", "B_retarget_rigify: rig_Catwalk_Walk_Forward_03 (27f)"),
    ("SWAGGER_WALK", "Swagger Walk", "B_retarget_rigify: rig_Swagger_Walk (68f)"),
    ("DWARF_WALK", "Dwarf Walk", "B_retarget_rigify: rig_Dwarf_Walk (29f)"),
    ("DWARF_WALK_ALT", "Dwarf Walk Alt", "B_retarget_rigify: rig_Dwarf_Walk__1_ (27f)"),
    ("BRIEFCASE_WALK", "Briefcase Walk", "B_retarget_rigify: rig_Walk_With_Briefcase (26f)"),
    ("WALK_ARC_RIGHT", "Walk Arc Right", "B_retarget_rigify: rig_Walk_Forward_Arc_Right (36f)"),
    ("WALK_LEFT_TURN", "Walk Left Turn", "B_retarget_rigify: rig_Walking_Left_Turn (29f)"),
]

_PRESET_TO_CLIP_NAME = {
    "STANDARD_WALK": "rig_Standard_Walk",
    "WALKING": "rig_Walking",
    "WALKING_ALT": "rig_Walking__1_",
    "HAPPY_WALK": "rig_Happy_Walk",
    "BRUTAL_TO_HAPPY": "rig_Brutal_To_Happy_Walking",
    "CATWALK": "rig_Catwalk_Walk_Forward_03",
    "SWAGGER_WALK": "rig_Swagger_Walk",
    "DWARF_WALK": "rig_Dwarf_Walk",
    "DWARF_WALK_ALT": "rig_Dwarf_Walk__1_",
    "BRIEFCASE_WALK": "rig_Walk_With_Briefcase",
    "WALK_ARC_RIGHT": "rig_Walk_Forward_Arc_Right",
    "WALK_LEFT_TURN": "rig_Walking_Left_Turn",
}

_NPZ_CACHE: Optional[dict] = None

_CANON_FINGER_RE = re.compile(
    r"^(thumb|f_index|f_middle|f_ring|f_pinky)\.0*([123])\.(L|R)$",
    re.IGNORECASE,
)


def clear_caches() -> None:
    """Clear in-memory mocap asset cache."""
    global _NPZ_CACHE
    _NPZ_CACHE = None


def _load_npz_library() -> dict:
    global _NPZ_CACHE
    if _NPZ_CACHE is not None:
        return _NPZ_CACHE
    if not _ASSET_NPZ_PATH.exists():
        raise FileNotFoundError(f"Bundled mocap archive missing: {_ASSET_NPZ_PATH}")
    with np.load(str(_ASSET_NPZ_PATH), allow_pickle=False) as data:
        count = int(data["count"][0])
        names = [str(n) for n in data["names"]]
        ranges = data["ranges"].astype(np.int32)
        clips: dict[str, dict] = {}
        for i in range(count):
            clip_name = names[i]
            f_start, f_end = int(ranges[i, 0]), int(ranges[i, 1])
            paths = [str(p) for p in data[f"paths_{i}"]]
            vals = data[f"vals_{i}"].astype(np.float32)
            clips[clip_name] = {
                "name": clip_name,
                "start": f_start,
                "end": f_end,
                "paths": paths,
                "vals": vals,
            }
    _NPZ_CACHE = {"clips": clips, "names": names}
    return _NPZ_CACHE


def list_mocap_clip_names() -> list[str]:
    """Return names of all bundled B_retarget_rigify mocap clips."""
    return list(_load_npz_library()["names"])


def _estimate_profile_leg_len(
    arm_obj: bpy.types.Object,
    profile: rigify_custom.RigifyRigProfile,
) -> float:
    pbs = arm_obj.pose.bones
    mw = arm_obj.matrix_world
    leg = next((lg for lg in profile.leg_limbs if lg.side == "L"), None) or (
        profile.leg_limbs[0] if profile.leg_limbs else None
    )
    if leg is not None:
        for pair in (leg.fk_bones, leg.ik_bones):
            if len(pair) >= 2:
                u_cand, l_cand = pair[0], pair[1]
                u_org = "ORG-" + u_cand.replace("_fk", "").replace("_ik", "")
                l_org = "ORG-" + l_cand.replace("_fk", "").replace("_ik", "")
                if u_org in pbs and l_org in pbs:
                    return max(
                        0.15,
                        (mw @ pbs[u_org].bone.tail_local - mw @ pbs[u_org].bone.head_local).length
                        + (mw @ pbs[l_org].bone.tail_local - mw @ pbs[l_org].bone.head_local).length,
                    )
                if u_cand in pbs and l_cand in pbs:
                    return max(
                        0.15,
                        (mw @ pbs[u_cand].bone.tail_local - mw @ pbs[u_cand].bone.head_local).length
                        + (mw @ pbs[l_cand].bone.tail_local - mw @ pbs[l_cand].bone.head_local).length,
                    )
        end_pb = pbs.get(leg.end_ik)
        top_pb = pbs.get(profile.torso or "") or pbs.get(profile.hips or "")
        if end_pb is not None and top_pb is not None:
            return max(
                0.15,
                (mw @ top_pb.bone.head_local).z - (mw @ end_pb.bone.head_local).z,
            )
    return _CANON_LEG_LEN


def _build_canon_to_profile_bone_map(
    arm_obj: bpy.types.Object,
    profile: rigify_custom.RigifyRigProfile,
) -> dict[str, str]:
    """Map canonical Rigify Human bone names onto a target custom Rigify profile."""
    pbs = arm_obj.pose.bones
    bmap: dict[str, str] = {}

    def _put(canon: str, target: Optional[str]) -> None:
        if target and target in pbs:
            bmap[canon] = target

    _put("root", profile.root)
    _put("torso", profile.torso)
    _put("hips", profile.hips)
    _put("chest", profile.chest)
    _put("neck", profile.neck)
    _put("head", profile.head)

    for side in ("L", "R"):
        leg = next((lg for lg in profile.leg_limbs if lg.side == side), None)
        if leg is not None:
            _put(f"thigh_parent.{side}", leg.prop_bone)
            if len(leg.fk_bones) >= 1:
                _put(f"thigh_fk.{side}", leg.fk_bones[0])
            if len(leg.fk_bones) >= 2:
                _put(f"shin_fk.{side}", leg.fk_bones[1])
            if len(leg.fk_bones) >= 3:
                _put(f"foot_fk.{side}", leg.fk_bones[2])
            if len(leg.fk_bones) >= 4:
                _put(f"toe_fk.{side}", leg.fk_bones[3])
            _put(f"foot_ik.{side}", leg.end_ik)
            _put(f"foot_heel_ik.{side}", leg.heel_ctrl)
            _put(f"foot_spin_ik.{side}", leg.spin_ctrl)
            _put(f"toe_ik.{side}", leg.toe_ik)
            _put(f"thigh_ik.{side}", leg.upper_ik)
            _put(f"thigh_ik_target.{side}", leg.pole_ctrl)

        arm = next((ar for ar in profile.arm_limbs if ar.side == side), None)
        if arm is not None:
            _put(f"upper_arm_parent.{side}", arm.prop_bone)
            _put(f"shoulder.{side}", arm.shoulder_ctrl)
            if len(arm.fk_bones) >= 1:
                _put(f"upper_arm_fk.{side}", arm.fk_bones[0])
            if len(arm.fk_bones) >= 2:
                _put(f"forearm_fk.{side}", arm.fk_bones[1])
            if len(arm.fk_bones) >= 3:
                _put(f"hand_fk.{side}", arm.fk_bones[2])
            _put(f"hand_ik.{side}", arm.end_ik)
            _put(f"upper_arm_ik.{side}", arm.upper_ik)
            _put(f"upper_arm_ik_target.{side}", arm.pole_ctrl)

    for (side, canon_f, seg_idx), dst_name in profile.finger_bones.items():
        _put(f"{canon_f}.0{seg_idx}.{side}", dst_name)

    return bmap


def _convert_rot_samples(
    samples_dict: dict[int, np.ndarray],
    src_suffix: str,
    dst_pb: bpy.types.PoseBone,
    n_frames: int,
) -> tuple[str, list[np.ndarray]]:
    """Convert canonical Euler/Quat channel samples to match ``dst_pb.rotation_mode``."""
    dst_mode = dst_pb.rotation_mode
    quats: list[Quaternion] = []
    if src_suffix == ".rotation_quaternion":
        for k in range(n_frames):
            w = float(samples_dict[0][k]) if 0 in samples_dict else 1.0
            x = float(samples_dict[1][k]) if 1 in samples_dict else 0.0
            y = float(samples_dict[2][k]) if 2 in samples_dict else 0.0
            z = float(samples_dict[3][k]) if 3 in samples_dict else 0.0
            q = Quaternion((w, x, y, z))
            if q.magnitude < 1e-8:
                q = Quaternion((1.0, 0.0, 0.0, 0.0))
            else:
                q.normalize()
            quats.append(q)
    else:
        for k in range(n_frames):
            ex = float(samples_dict[0][k]) if 0 in samples_dict else 0.0
            ey = float(samples_dict[1][k]) if 1 in samples_dict else 0.0
            ez = float(samples_dict[2][k]) if 2 in samples_dict else 0.0
            quats.append(Euler((ex, ey, ez), "XYZ").to_quaternion())

    if dst_mode == "QUATERNION":
        arr = np.empty((n_frames, 4), dtype=np.float32)
        prev = None
        for k, q in enumerate(quats):
            if prev is not None and prev.dot(q) < 0.0:
                q = -q
            arr[k] = (q.w, q.x, q.y, q.z)
            prev = q
        return ".rotation_quaternion", [arr[:, i] for i in range(4)]

    arr = np.empty((n_frames, 3), dtype=np.float32)
    prev_e: Optional[Euler] = None
    for k, q in enumerate(quats):
        e = q.to_euler(dst_mode, prev_e) if prev_e is not None else q.to_euler(dst_mode)
        arr[k] = (e.x, e.y, e.z)
        prev_e = e
    return ".rotation_euler", [arr[:, i] for i in range(3)]


def remap_canonical_rigify_channels_to_profile(
    arm_obj: bpy.types.Object,
    profile: rigify_custom.RigifyRigProfile,
    clip_data: dict,
    out_action_name: str,
    auto_scale: bool = True,
) -> bpy.types.Action:
    """Instantiate a bundled B_retarget_rigify clip onto any custom Rigify biped action."""
    f_start = int(clip_data["start"])
    f_end = int(clip_data["end"])
    paths: list[str] = clip_data["paths"]
    vals: np.ndarray = clip_data["vals"]
    n_frames = vals.shape[1]
    frames = [float(f_start + k) for k in range(n_frames)]

    bmap = _build_canon_to_profile_bone_map(arm_obj, profile)
    pbs = arm_obj.pose.bones

    scale_ratio = (_estimate_profile_leg_len(arm_obj, profile) / _CANON_LEG_LEN) if auto_scale else 1.0

    # Group source channels by (src_bone, suffix)
    grouped: dict[tuple[str, str], dict[int, np.ndarray]] = {}
    for ch_idx, raw_p in enumerate(paths):
        dp, idx_s = raw_p.rsplit("|", 1)
        arr_idx = int(idx_s)
        src_bn, sfx = compat.extract_pose_bone_from_data_path(dp)
        if not src_bn:
            continue
        grouped.setdefault((src_bn, sfx), {})[arr_idx] = vals[ch_idx]

    action, _slot, bag = compat.ensure_object_action(
        arm_obj,
        out_action_name,
        clear_existing=True,
        use_fake_user=True,
        bind_to_object=False,
    )

    for (src_bn, sfx), ch_map in grouped.items():
        dst_bn = bmap.get(src_bn)
        if dst_bn is None:
            if src_bn in pbs and not src_bn.startswith(("MCH-", "DEF-", "ORG-")):
                dst_bn = src_bn
            else:
                continue
        dst_pb = pbs[dst_bn]

        if sfx == ".location":
            for arr_idx, arr in ch_map.items():
                scaled = (arr * scale_ratio).astype(np.float32) if abs(scale_ratio - 1.0) > 1e-4 else arr
                dp = compat.pose_bone_data_path(dst_bn, ".location")
                compat.write_fcurve_samples(
                    bag, dp, arr_idx, frames, scaled, group_name=dst_bn, interpolation="LINEAR"
                )
        elif sfx in (".rotation_quaternion", ".rotation_euler"):
            # Skip redundant mismatched rotation curves when source has both
            if src_bn == "root":
                continue
            dst_sfx, conv_arrs = _convert_rot_samples(ch_map, sfx, dst_pb, n_frames)
            dp = compat.pose_bone_data_path(dst_bn, dst_sfx)
            for arr_idx, arr in enumerate(conv_arrs):
                compat.write_fcurve_samples(
                    bag, dp, arr_idx, frames, arr, group_name=dst_bn, interpolation="LINEAR"
                )
        elif sfx == ".scale":
            for arr_idx, arr in ch_map.items():
                dp = compat.pose_bone_data_path(dst_bn, ".scale")
                compat.write_fcurve_samples(
                    bag, dp, arr_idx, frames, arr, group_name=dst_bn, interpolation="LINEAR"
                )
        elif sfx.startswith('["'):
            prop_key = sfx[2:-2] if sfx.endswith('"]') else ""
            if prop_key and prop_key in dst_pb:
                dp = compat.pose_bone_data_path(dst_bn, sfx)
                for arr_idx, arr in ch_map.items():
                    compat.write_fcurve_samples(
                        bag, dp, arr_idx, frames, arr, group_name=dst_bn, interpolation="CONSTANT"
                    )

    # Clear custom prop flag so converter handles FK->IK and root stabilization cleanly
    if "_fw_retarget_ready" in action:
        del action["_fw_retarget_ready"]
    action["_fw_clip_name"] = str(clip_data["name"])
    return action


def needs_rigify_mocap_conversion(
    arm_obj: Optional[bpy.types.Object],
    profile: Optional[rigify_custom.RigifyRigProfile],
    action: Optional[bpy.types.Action],
    slot=None,
) -> bool:
    """Return True if ``action`` uses FK legs or significant root motion on a Rigify rig."""
    if arm_obj is None or profile is None or action is None or not profile.leg_limbs:
        return False
    if action.get("_fw_retarget_ready"):
        return False
    if action.name.startswith("FW_Walk_"):
        return False

    if slot is None:
        slot = compat.find_object_slot(action, arm_obj)
    bag = compat.get_channelbag(action, slot)
    if bag is None or len(bag.fcurves) == 0:
        return False

    leg_props = {lg.prop_bone for lg in profile.leg_limbs}
    torso_bn = profile.torso or profile.hips or ""
    root_bn = profile.root or ""
    torso_loc_ranges: dict[int, float] = {}
    root_loc_ranges: dict[int, float] = {}

    for fc in bag.fcurves:
        bn, sfx = compat.extract_pose_bone_from_data_path(fc.data_path)
        if not bn:
            continue
        kps = fc.keyframe_points
        if len(kps) == 0:
            continue
        if bn in leg_props and sfx == '["IK_FK"]':
            ys = [float(kp.co[1]) for kp in kps]
            if max(ys) > 0.5:
                return True
        elif bn == torso_bn and sfx == ".location" and fc.array_index in (0, 1, 2):
            ys = [float(kp.co[1]) for kp in kps]
            torso_loc_ranges[fc.array_index] = max(ys) - min(ys)
        elif bn == root_bn and sfx == ".location" and fc.array_index in (0, 1, 2):
            ys = [float(kp.co[1]) for kp in kps]
            root_loc_ranges[fc.array_index] = max(ys) - min(ys)

    if torso_loc_ranges:
        span_t = math.sqrt(sum(v * v for v in torso_loc_ranges.values()))
        if span_t > 0.25:
            return True
    if root_loc_ranges:
        span_r = math.sqrt(sum(v * v for v in root_loc_ranges.values()))
        if span_r > 0.25:
            return True
    return False


def _compute_stabilization_transforms(
    torso_mats: list[Matrix],
    fwd_arm: Vector,
) -> list[Matrix]:
    """Compute per-frame rigid horizontal Euclidean transforms ``S_k`` removing walk/turn drift.

    Applying the exact same ``S_k`` to both torso and all leg joints preserves limb lengths,
    knee angles, lateral hip sway, vertical bounce, and instantaneous planted-foot speed.
    """
    n = len(torso_mats)
    if n < 2:
        return [Matrix.Identity(4) for _ in range(n)]

    pts = [Vector((m.translation.x, m.translation.y, 0.0)) for m in torso_mats]
    yaws_raw: list[float] = []
    for m in torso_mats:
        fv = m.to_3x3() @ fwd_arm
        fv.z = 0.0
        if fv.length_squared < 1e-8:
            yaws_raw.append(yaws_raw[-1] if yaws_raw else 0.0)
        else:
            yaws_raw.append(math.atan2(fv.y, fv.x))

    # Unwrap yaw continuously across frames
    yaws = [yaws_raw[0]]
    for k in range(1, n):
        dy = yaws_raw[k] - yaws_raw[k - 1]
        while dy > math.pi:
            dy -= 2.0 * math.pi
        while dy < -math.pi:
            dy += 2.0 * math.pi
        yaws.append(yaws[-1] + dy)

    total_disp = (pts[-1] - pts[0]).length
    total_yaw = yaws[-1] - yaws[0]
    do_pos_stab = total_disp > 0.05
    do_yaw_stab = abs(total_yaw) > 0.15

    if not do_pos_stab and not do_yaw_stab:
        return [Matrix.Identity(4) for _ in range(n)]

    # Quadratic arc residual fit anchored strictly at pts[0] and pts[-1]:
    # p_drift(t) = p0 + t*(p1 - p0) + c * 4*t*(1-t)
    # Fits curved arcs (Left Turn / Arc Right) without stripping 1-2Hz cyclic hip sway.
    c_bow = Vector((0.0, 0.0, 0.0))
    if do_pos_stab and do_yaw_stab and n >= 5:
        num = Vector((0.0, 0.0, 0.0))
        den = 0.0
        for k in range(n):
            t = float(k) / float(n - 1)
            w = 4.0 * t * (1.0 - t)
            lin = pts[0].lerp(pts[-1], t)
            num += (pts[k] - lin) * w
            den += w * w
        if den > 1e-8:
            c_bow = num / den

    s_mats: list[Matrix] = []
    for k in range(n):
        t = float(k) / float(n - 1)
        if do_pos_stab:
            w = 4.0 * t * (1.0 - t)
            p_drift = pts[0].lerp(pts[-1], t) + c_bow * w
        else:
            p_drift = pts[0]
        yaw_drift = (total_yaw * t) if do_yaw_stab else 0.0
        rot_k = Matrix.Rotation(-yaw_drift, 3, "Z")
        trans_k = pts[0] - (rot_k @ p_drift)
        s_mats.append(Matrix.Translation(trans_k) @ rot_k.to_4x4())
    return s_mats


def _compute_pole_world(
    hip: Vector,
    knee: Vector,
    ankle: Vector,
    fallback_dir: Vector,
    pole_dist: float,
) -> Vector:
    chord = ankle - hip
    clen = chord.length
    if clen > 1e-5:
        chord_n = chord / clen
        mid = (hip + ankle) * 0.5
        bend = knee - mid
        perp = bend - chord_n * bend.dot(chord_n)
        if perp.length > 1e-4:
            pdir = perp.normalized()
        else:
            fb_p = fallback_dir - chord_n * fallback_dir.dot(chord_n)
            pdir = fb_p.normalized() if fb_p.length > 1e-4 else fallback_dir.normalized()
    else:
        pdir = fallback_dir.normalized()
    return knee + pdir * pole_dist


def _enforce_seamless_loop_world(
    torso_stab: list[Matrix],
    leg_targets: dict[str, dict[str, list[Matrix]]],
    leg_has_toe: dict[str, bool],
) -> None:
    """Close small residual start/end gaps without disturbing flat stance Z plateaus."""
    n = len(torso_stab)
    if n < 3:
        return

    # 1. Close torso translation & rotation gently across the cycle
    dp_t = torso_stab[0].translation - torso_stab[-1].translation
    q0 = torso_stab[0].to_quaternion().normalized()
    q_end = torso_stab[-1].to_quaternion().normalized()
    if q0.dot(q_end) < 0.0:
        q_end = -q_end
    q_err = q0 @ q_end.inverted()
    if dp_t.length > 1e-5 or abs(q_err.angle) > 1e-5:
        id_q = Quaternion((1.0, 0.0, 0.0, 0.0))
        for k in range(n):
            t = float(k) / float(n - 1)
            pos = torso_stab[k].translation + dp_t * t
            rot = (id_q.slerp(q_err, t) @ torso_stab[k].to_quaternion()).to_matrix()
            torso_stab[k] = Matrix.Translation(pos) @ rot.to_4x4()

    # 2. Close legs cleanly while strictly keeping flat stance Z unchanged
    for end_ik, data in leg_targets.items():
        end_list = data["end"]
        zs = [m.translation.z for m in end_list]
        z_min = min(zs)
        z_span = max(1e-4, max(zs) - z_min)
        flat_thresh = max(0.008, 0.08 * z_span)

        dp_end = end_list[0].translation - end_list[-1].translation
        dp_end_xy = Vector((dp_end.x, dp_end.y, 0.0))
        dp_end_z = dp_end.z
        qe0 = end_list[0].to_quaternion().normalized()
        qe1 = end_list[-1].to_quaternion().normalized()
        if qe0.dot(qe1) < 0.0:
            qe1 = -qe1
        qe_err = qe0 @ qe1.inverted()
        dp_pole = data["pole"][0].translation - data["pole"][-1].translation
        id_q = Quaternion((1.0, 0.0, 0.0, 0.0))

        for k in range(n):
            t = float(k) / float(n - 1)
            lift = zs[k] - z_min
            z_weight = max(0.0, min(1.0, (lift - flat_thresh) / max(0.01, 0.25 * z_span)))
            # Apply XY/rot closure smoothly only near loop end (last 20%) so mid-cycle stance velocity stays exact
            end_blend = max(0.0, (t - 0.80) / 0.20)
            end_blend = end_blend * end_blend * (3.0 - 2.0 * end_blend)
            w_xy = end_blend * z_weight if k < n - 1 else 1.0
            w_z = end_blend * z_weight if k < n - 1 else (1.0 if lift > flat_thresh else 0.0)
            if w_xy > 1e-6 or w_z > 1e-6:
                pos = end_list[k].translation + dp_end_xy * w_xy + Vector((0.0, 0.0, dp_end_z * w_z))
                rot = (id_q.slerp(qe_err, w_xy) @ end_list[k].to_quaternion()).to_matrix()
                end_list[k] = Matrix.Translation(pos) @ rot.to_4x4()
                data["pole"][k] = Matrix.Translation(data["pole"][k].translation + dp_pole * w_xy) @ data["pole"][k].to_3x3().to_4x4()
            if leg_has_toe.get(end_ik):
                qt0 = data["toe"][0].to_quaternion().normalized()
                qt1 = data["toe"][-1].to_quaternion().normalized()
                if qt0.dot(qt1) < 0.0:
                    qt1 = -qt1
                qt_err = qt0 @ qt1.inverted()
                if w_xy > 1e-6:
                    t_rot = (id_q.slerp(qt_err, w_xy) @ data["toe"][k].to_quaternion()).to_matrix()
                    data["toe"][k] = Matrix.Translation(data["toe"][k].translation) @ t_rot.to_4x4()


def _copy_non_leg_fcurves(
    src_bag,
    dst_bag,
    skip_bones: set[str],
    skip_prop_keys: set[tuple[str, int]],
    frames_filter: Optional[tuple[int, int]] = None,
) -> None:
    """Copy upper-body/spine/arm/finger F-curves verbatim from ``src_bag`` to ``dst_bag``."""
    if src_bag is None:
        return
    for fc in src_bag.fcurves:
        bn, sfx = compat.extract_pose_bone_from_data_path(fc.data_path)
        if not bn:
            continue
        if bn in skip_bones and sfx in compat.TRANSFORM_SUFFIXES:
            continue
        if (fc.data_path, int(fc.array_index)) in skip_prop_keys:
            continue
        # Skip IK/FK props on legs that we override explicitly
        if sfx in ('["IK_FK"]', '["IK_parent"]', '["IK_Stretch"]', '["pole_vector"]'):
            continue
        kps = fc.keyframe_points
        if len(kps) == 0:
            continue
        fs: list[float] = []
        vs: list[float] = []
        for kp in kps:
            fx = float(kp.co[0])
            if frames_filter is not None and (fx < frames_filter[0] - 1e-3 or fx > frames_filter[1] + 1e-3):
                continue
            fs.append(fx)
            vs.append(float(kp.co[1]))
        if not fs:
            continue
        interp = kps[0].interpolation if kps[0].interpolation in ("CONSTANT", "LINEAR", "BEZIER") else "LINEAR"
        compat.write_fcurve_samples(
            dst_bag,
            fc.data_path,
            int(fc.array_index),
            fs,
            vs,
            group_name=bn,
            interpolation=interp,
        )


def convert_retargeted_action_for_rig(
    scene: bpy.types.Scene,
    arm_obj: bpy.types.Object,
    setup,
    source_action: bpy.types.Action,
    seamless_loop: Optional[bool] = None,
    output_action_name: Optional[str] = None,
) -> bpy.types.Action:
    """Convert any FK-leg / root-motion Rigify action into an in-place, IK-leg FootWork source clip."""
    profile = rigify_custom.inspect_rigify_profile(arm_obj)
    if profile is None or not profile.leg_limbs:
        raise ValueError(f"Armature '{arm_obj.name}' is not a supported Rigify rig.")

    src_slot = compat.find_object_slot(source_action, arm_obj)
    src_bag = compat.get_channelbag(source_action, src_slot)
    if src_bag is None or len(src_bag.fcurves) == 0:
        raise ValueError(f"Action '{source_action.name}' has no F-curves for '{arm_obj.name}'.")

    f_start, f_end = compat.get_action_frame_range(source_action, src_slot, fallback=(1, 25))
    n_frames = max(2, f_end - f_start + 1)
    frames = [float(f_start + k) for k in range(n_frames)]

    do_loop = bool(getattr(setup, "retarget_seamless_loop", True)) if seamless_loop is None else bool(seamless_loop)
    pbs = arm_obj.pose.bones
    arm_world = arm_obj.matrix_world.copy()
    root_pb = pbs.get(profile.root or "") or pbs.get(setup.root_bone or "")
    torso_pb = pbs.get(profile.torso or "") or pbs.get(profile.hips or "") or root_pb
    if root_pb is None or torso_pb is None:
        raise ValueError("Rigify root or torso bone not found.")

    foot_pbs_all = [pbs[lg.end_ik] for lg in profile.leg_limbs if lg.end_ik in pbs]
    fwd_arm = rig_analyzer.detect_forward_axis_armature(
        arm_obj, root_pb, foot_pbs_all, getattr(setup, "forward_axis", "AUTO")
    )

    library_rigs.ensure_rigify_props_overridable(arm_obj)

    ad = arm_obj.animation_data_create()
    saved_action = ad.action
    saved_slot = ad.action_slot
    saved_blend = ad.action_blend_type
    saved_nla = ad.use_nla
    saved_frame = scene.frame_current
    saved_bases = {pb.name: pb.matrix_basis.copy() for pb in pbs}

    # Capture rest transforms cleanly
    rest_w: dict[str, Matrix] = {}
    leg_rel: dict[str, dict] = {}
    leg_has_toe: dict[str, bool] = {}

    try:
        ad.use_nla = False
        ad.action_blend_type = "REPLACE"
        compat.assign_action_to_object(arm_obj, None)
        for pb in pbs:
            pb.matrix_basis = Matrix.Identity(4)
        bpy.context.view_layer.update()

        rest_w[root_pb.name] = (arm_world @ root_pb.bone.matrix_local).copy()
        rest_w[torso_pb.name] = (arm_world @ torso_pb.bone.matrix_local).copy()
        leg_len_est = _estimate_profile_leg_len(arm_obj, profile)

        for lg in profile.leg_limbs:
            end_pb = pbs[lg.end_ik]
            r_end = (arm_world @ end_pb.bone.matrix_local).copy()
            rest_w[lg.end_ik] = r_end
            pole_pb = pbs.get(lg.pole_ctrl) if lg.pole_ctrl else None
            toe_pb = pbs.get(lg.toe_ik) if lg.toe_ik else None
            fk_u = pbs.get(lg.fk_bones[0]) if len(lg.fk_bones) >= 1 else None
            fk_l = pbs.get(lg.fk_bones[1]) if len(lg.fk_bones) >= 2 else None
            fk_e = pbs.get(lg.fk_bones[2]) if len(lg.fk_bones) >= 3 else None
            fk_t = pbs.get(lg.fk_bones[3]) if len(lg.fk_bones) >= 4 else None

            if fk_e is not None:
                r_fke = (arm_world @ fk_e.bone.matrix_local).copy()
                foot_rel_m = r_fke.inverted() @ r_end
            else:
                foot_rel_m = Matrix.Identity(4)

            if toe_pb is not None and fk_t is not None:
                r_fkt = (arm_world @ fk_t.bone.matrix_local).copy()
                r_toe = (arm_world @ toe_pb.bone.matrix_local).copy()
                toe_rel_m = r_fkt.inverted() @ r_toe
                leg_has_toe[lg.end_ik] = True
            else:
                toe_rel_m = Matrix.Identity(4)
                leg_has_toe[lg.end_ik] = False

            pole_dist = max(0.30 * leg_len_est, 0.45)
            fallback_dir = (arm_world.to_3x3() @ fwd_arm).normalized()
            if pole_pb is not None and fk_l is not None:
                r_pole = (arm_world @ pole_pb.bone.matrix_local).copy()
                r_knee = (arm_world @ fk_l.bone.matrix_local).translation
                diff = r_pole.translation - r_knee
                if diff.length > 0.05:
                    pole_dist = diff.length
                    fallback_dir = diff.normalized()

            leg_rel[lg.end_ik] = {
                "spec": lg,
                "fk_u": fk_u,
                "fk_l": fk_l,
                "fk_e": fk_e,
                "fk_t": fk_t,
                "foot_rel_m": foot_rel_m,
                "toe_rel_m": toe_rel_m,
                "pole_dist": pole_dist,
                "fallback_dir": fallback_dir,
            }

        # Evaluate raw source action frame-by-frame
        compat.assign_action_to_object(arm_obj, source_action, slot=src_slot)
        torso_raw: list[Matrix] = []
        leg_raw: dict[str, dict[str, list[Matrix]]] = {
            lg.end_ik: {"end": [], "pole": [], "toe": []} for lg in profile.leg_limbs
        }

        for k in range(n_frames):
            scene.frame_set(f_start + k)
            dg = bpy.context.evaluated_depsgraph_get()
            eval_arm = arm_obj.evaluated_get(dg)
            mw = eval_arm.matrix_world.copy()
            epbs = eval_arm.pose.bones

            torso_raw.append((mw @ epbs[torso_pb.name].matrix).copy())
            for lg in profile.leg_limbs:
                info = leg_rel[lg.end_ik]
                prop_pb = epbs.get(lg.prop_bone)
                is_fk = bool(prop_pb is not None and float(prop_pb.get("IK_FK", 0.0)) > 0.5)
                if is_fk and info["fk_u"] is not None and info["fk_l"] is not None and info["fk_e"] is not None:
                    m_u = mw @ epbs[info["fk_u"].name].matrix
                    m_l = mw @ epbs[info["fk_l"].name].matrix
                    m_e = mw @ epbs[info["fk_e"].name].matrix
                    end_w = m_e @ info["foot_rel_m"]
                    fb_dir = info["fallback_dir"]
                    pole_pos = _compute_pole_world(
                        m_u.translation,
                        m_l.translation,
                        end_w.translation,
                        fb_dir,
                        info["pole_dist"],
                    )
                    pole_w = Matrix.Translation(pole_pos)
                    if info["fk_t"] is not None and leg_has_toe[lg.end_ik]:
                        m_t = mw @ epbs[info["fk_t"].name].matrix
                        toe_w = m_t @ info["toe_rel_m"]
                    else:
                        toe_w = Matrix.Identity(4)
                else:
                    end_w = (mw @ epbs[lg.end_ik].matrix).copy()
                    if lg.pole_ctrl and lg.pole_ctrl in epbs:
                        pole_w = (mw @ epbs[lg.pole_ctrl].matrix).copy()
                    else:
                        pole_w = Matrix.Translation(end_w.translation + info["fallback_dir"] * info["pole_dist"])
                    if lg.toe_ik and lg.toe_ik in epbs and leg_has_toe[lg.end_ik]:
                        toe_w = (mw @ epbs[lg.toe_ik].matrix).copy()
                    else:
                        toe_w = Matrix.Identity(4)
                leg_raw[lg.end_ik]["end"].append(end_w)
                leg_raw[lg.end_ik]["pole"].append(pole_w)
                leg_raw[lg.end_ik]["toe"].append(toe_w)

        # Compute rigid Euclidean horizontal stabilization S_k
        s_mats = _compute_stabilization_transforms(torso_raw, fwd_arm)
        torso_stab = [s_mats[k] @ torso_raw[k] for k in range(n_frames)]
        leg_stab: dict[str, dict[str, list[Matrix]]] = {}
        for lg in profile.leg_limbs:
            en = lg.end_ik
            leg_stab[en] = {
                "end": [s_mats[k] @ leg_raw[en]["end"][k] for k in range(n_frames)],
                "pole": [s_mats[k] @ leg_raw[en]["pole"][k] for k in range(n_frames)],
                "toe": [s_mats[k] @ leg_raw[en]["toe"][k] for k in range(n_frames)],
            }

        if do_loop:
            _enforce_seamless_loop_world(torso_stab, leg_stab, leg_has_toe)

        # Convert stabilized world poses into local basis matrices on target rig
        compat.assign_action_to_object(arm_obj, None)
        for pb in pbs:
            pb.matrix_basis = Matrix.Identity(4)
        bpy.context.view_layer.update()

        written_bones: list[bpy.types.PoseBone] = [root_pb, torso_pb]
        basis_out: dict[str, list[Matrix]] = {
            root_pb.name: [Matrix.Identity(4) for _ in range(n_frames)],
            torso_pb.name: [],
        }

        for lg in profile.leg_limbs:
            end_pb = pbs[lg.end_ik]
            written_bones.append(end_pb)
            basis_out[end_pb.name] = []
            if lg.pole_ctrl and lg.pole_ctrl in pbs:
                p_pb = pbs[lg.pole_ctrl]
                written_bones.append(p_pb)
                basis_out[p_pb.name] = []
            if lg.heel_ctrl and lg.heel_ctrl in pbs:
                h_pb = pbs[lg.heel_ctrl]
                written_bones.append(h_pb)
                basis_out[h_pb.name] = [Matrix.Identity(4) for _ in range(n_frames)]
            if lg.spin_ctrl and lg.spin_ctrl in pbs:
                s_pb = pbs[lg.spin_ctrl]
                written_bones.append(s_pb)
                basis_out[s_pb.name] = [Matrix.Identity(4) for _ in range(n_frames)]
            if lg.toe_ik and lg.toe_ik in pbs and leg_has_toe[lg.end_ik]:
                t_pb = pbs[lg.toe_ik]
                written_bones.append(t_pb)
                basis_out[t_pb.name] = []

        for k in range(n_frames):
            root_pb.matrix_basis = Matrix.Identity(4)
            t_b = arm_obj.convert_space(
                pose_bone=torso_pb,
                matrix=torso_stab[k],
                from_space="WORLD",
                to_space="LOCAL",
            )
            torso_pb.matrix_basis = t_b
            basis_out[torso_pb.name].append(t_b.copy())
            bpy.context.view_layer.update()

            for lg in profile.leg_limbs:
                end_pb = pbs[lg.end_ik]
                if lg.heel_ctrl and lg.heel_ctrl in pbs:
                    pbs[lg.heel_ctrl].matrix_basis = Matrix.Identity(4)
                if lg.spin_ctrl and lg.spin_ctrl in pbs:
                    pbs[lg.spin_ctrl].matrix_basis = Matrix.Identity(4)
                e_b = arm_obj.convert_space(
                    pose_bone=end_pb,
                    matrix=leg_stab[lg.end_ik]["end"][k],
                    from_space="WORLD",
                    to_space="LOCAL",
                )
                end_pb.matrix_basis = e_b
                basis_out[end_pb.name].append(e_b.copy())

                if lg.pole_ctrl and lg.pole_ctrl in pbs:
                    p_pb = pbs[lg.pole_ctrl]
                    p_cur = arm_obj.convert_space(
                        pose_bone=p_pb,
                        matrix=Matrix.Translation(leg_stab[lg.end_ik]["pole"][k].translation)
                        @ rest_w.get(p_pb.name, arm_world @ p_pb.bone.matrix_local).to_3x3().to_4x4(),
                        from_space="WORLD",
                        to_space="LOCAL",
                    )
                    p_pb.matrix_basis = p_cur
                    basis_out[p_pb.name].append(p_cur.copy())

            bpy.context.view_layer.update()

            for lg in profile.leg_limbs:
                if lg.toe_ik and lg.toe_ik in pbs and leg_has_toe[lg.end_ik]:
                    t_pb = pbs[lg.toe_ik]
                    t_b = arm_obj.convert_space(
                        pose_bone=t_pb,
                        matrix=leg_stab[lg.end_ik]["toe"][k],
                        from_space="WORLD",
                        to_space="LOCAL",
                    )
                    t_pb.matrix_basis = t_b
                    basis_out[t_pb.name].append(t_b.copy())

        out_name = output_action_name or f"FW_Retarget_{source_action.name}"
        out_action, _out_slot, out_bag = compat.ensure_object_action(
            arm_obj,
            out_name,
            clear_existing=True,
            use_fake_user=True,
            bind_to_object=False,
        )

        # Configure IK legs with pole_vector=True and IK_Stretch=0.0
        prop_keys = rigify_custom.configure_profile_limb_switches(
            arm_obj,
            profile,
            out_bag,
            frames,
            arm_mode="KEEP",
            disable_ik_stretch=True,
            write_fcurves=True,
            action=out_action,
            set_leg_pole_vector=True,
        )

        # Preserve arm FK/IK state from source action (copy upper-body curves verbatim)
        skip_bones = {pb.name for pb in written_bones}
        for lg in profile.leg_limbs:
            skip_bones.update(lg.fk_bones)
            skip_bones.update(lg.ctrl_bones)
            skip_bones.add(lg.end_ik)
            if lg.heel_ctrl:
                skip_bones.add(lg.heel_ctrl)
            if lg.spin_ctrl:
                skip_bones.add(lg.spin_ctrl)
            if lg.toe_ik:
                skip_bones.add(lg.toe_ik)
            if lg.pole_ctrl:
                skip_bones.add(lg.pole_ctrl)

        _copy_non_leg_fcurves(src_bag, out_bag, skip_bones, prop_keys, frames_filter=(f_start, f_end))

        # Write stabilized root, torso, and IK leg controls
        for pb in written_bones:
            compat.decompose_and_write_bone_matrices(
                out_bag,
                pb,
                frames,
                basis_out[pb.name],
                interpolation="LINEAR",
                skip_zero_location=(pb.name != torso_pb.name),
            )

        out_action["_fw_retarget_ready"] = 1
        out_action["_fw_src_ver"] = int(out_action.get("_fw_src_ver", 0)) + 1
        out_action["_fw_fcurves_dirty"] = 0
        if source_action.get("_fw_clip_name"):
            out_action["_fw_clip_name"] = str(source_action.get("_fw_clip_name"))
    finally:
        for pb in pbs:
            if pb.name in saved_bases:
                pb.matrix_basis = saved_bases[pb.name]
        compat.assign_action_to_object(arm_obj, saved_action, slot=saved_slot)
        ad.action_blend_type = saved_blend
        ad.use_nla = saved_nla
        scene.frame_set(saved_frame)
        # Apply leg IK switch values on the live rig after restoring saved action
        for lg in profile.leg_limbs:
            tp = pbs.get(lg.prop_bone)
            if tp is not None:
                rigify_custom.set_rigify_custom_prop_safe(tp, "IK_FK", 0.0)
                rigify_custom.set_rigify_custom_prop_safe(tp, "IK_parent", lg.root_ik_parent_index)
                rigify_custom.set_rigify_custom_prop_safe(tp, "IK_Stretch", 0.0)
                rigify_custom.set_rigify_custom_prop_safe(tp, "pole_vector", True)
        bpy.context.view_layer.update()

    return out_action


def generate_mocap_preset_action(
    scene: bpy.types.Scene,
    arm_obj: bpy.types.Object,
    setup,
    preset_key: str,
) -> bpy.types.Action:
    """Load a bundled B_retarget_rigify clip, remap onto any Rigify biped, stabilize, and IK-snap."""
    clip_name = _PRESET_TO_CLIP_NAME.get(preset_key)
    if not clip_name:
        raise ValueError(f"Unknown mocap preset: {preset_key}")
    profile = rigify_custom.inspect_rigify_profile(arm_obj)
    if profile is None or not profile.is_biped:
        raise ValueError("Bundled B_retarget_rigify mocap presets require a generated Rigify biped rig.")

    lib = _load_npz_library()
    clip_data = lib["clips"].get(clip_name)
    if clip_data is None:
        raise ValueError(f"Clip '{clip_name}' not found in bundled archive.")

    auto_scale = bool(getattr(setup, "retarget_auto_scale", True))
    seamless_loop = bool(getattr(setup, "retarget_seamless_loop", True))

    temp_name = f"_FW_MocapRaw_{arm_obj.name}_{preset_key}"
    raw_action = remap_canonical_rigify_channels_to_profile(
        arm_obj,
        profile,
        clip_data,
        out_action_name=temp_name,
        auto_scale=auto_scale,
    )
    out_name = f"FW_Mocap_{arm_obj.name}_{preset_key}"
    try:
        out_action = convert_retargeted_action_for_rig(
            scene,
            arm_obj,
            setup,
            raw_action,
            seamless_loop=seamless_loop,
            output_action_name=out_name,
        )
    finally:
        if raw_action.name in bpy.data.actions and raw_action.users <= 1:
            bpy.data.actions.remove(raw_action, do_unlink=True)

    # Preserve arm FK_SWING/IK_SWING state implied by the mocap clip (FK = 1.0)
    for ar in profile.arm_limbs:
        ap = arm_obj.pose.bones.get(ar.prop_bone)
        if ap is not None:
            rigify_custom.set_rigify_custom_prop_safe(ap, "IK_FK", 1.0)

    out_action["_fw_mocap_preset"] = preset_key
    live_handlers.push_suppress()
    try:
        setup.source_action = out_action
    finally:
        live_handlers.pop_suppress()
    return out_action


# --- Universal External Armature (Mixamo / UE / Unity / BVH / VRM) -> Custom Rigify ---

_EXT_SIDE_L_RE = re.compile(r"(?:^|[._:\-\s])(l|left)(?:[._:\-\s\d]|$)|Left", re.IGNORECASE)
_EXT_SIDE_R_RE = re.compile(r"(?:^|[._:\-\s])(r|right)(?:[._:\-\s\d]|$)|Right", re.IGNORECASE)
_EXT_PREFIX_RE = re.compile(r"^(?:mixamorig\d*:|cc_base_|bip\d+[\s_]*|valvebiped\.|def-|org-)", re.IGNORECASE)


def _norm_ext_token(name: str) -> tuple[str, str]:
    s = _EXT_PREFIX_RE.sub("", name).strip()
    side = ""
    if "Left" in s or s.lower().startswith("left") or s.lower().endswith((".l", "_l", "-l")):
        side = "L"
    elif "Right" in s or s.lower().startswith("right") or s.lower().endswith((".r", "_r", "-r")):
        side = "R"
    elif _EXT_SIDE_L_RE.search(s):
        side = "L"
    elif _EXT_SIDE_R_RE.search(s):
        side = "R"
    low = re.sub(r"[^a-z0-9]", "", s.lower())
    low = re.sub(r"(?:left|right)$", "", low)
    low = re.sub(r"^(?:left|right)", "", low)
    return low, side


def _match_ext_role(name: str) -> tuple[str, str]:
    """Classify an external armature bone into ``(canonical_role, side)``."""
    tok, side = _norm_ext_token(name)
    # Fingers first (more specific than 'hand')
    for fkey, pats in (
        ("thumb", ("handthumb", "thumb")),
        ("f_index", ("handindex", "findex", "indexfinger", "index")),
        ("f_middle", ("handmiddle", "fmiddle", "middlefinger", "middle")),
        ("f_ring", ("handring", "fring", "ringfinger", "ring")),
        ("f_pinky", ("handpinky", "fpinky", "pinkyfinger", "littlefinger", "pinky", "little")),
    ):
        for pat in pats:
            if tok.startswith(pat):
                m_num = re.search(r"([1234])", tok[len(pat):])
                seg = int(m_num.group(1)) if m_num else 1
                if seg <= 3:
                    return f"{fkey}.{seg}", side
    if tok in ("hips", "pelvis", "torso", "roothips", "hip"):
        return "hips", ""
    if tok in ("spine", "spine01", "spine1", "abdomen", "waist", "lowerback"):
        return "spine1", ""
    if tok in ("spine2", "spine02", "chest", "upperchest", "spine03", "spine3", "ribcage", "thorax"):
        return "chest", ""
    if tok in ("neck", "neck1", "neck01"):
        return "neck", ""
    if tok in ("head", "skull"):
        return "head", ""
    if tok in ("shoulder", "clavicle", "collar", "collarbone"):
        return "shoulder", side
    if tok in ("arm", "upperarm", "uarm", "uparm"):
        return "upper_arm", side
    if tok in ("forearm", "lowerarm", "elbow"):
        return "forearm", side
    if tok in ("hand", "wrist"):
        return "hand", side
    if tok in ("upleg", "thigh", "upperleg", "hipleg"):
        return "thigh", side
    if tok in ("leg", "shin", "calf", "lowerleg", "knee"):
        return "shin", side
    if tok in ("foot", "ankle"):
        return "foot", side
    if tok in ("toebase", "toe", "toes", "ball", "foottoe"):
        return "toe", side
    return "", side


def _map_external_bones_to_rigify(
    src_arm: bpy.types.Object,
    dst_arm: bpy.types.Object,
    profile: rigify_custom.RigifyRigProfile,
) -> dict[str, tuple[str, str]]:
    """Return ``{role_key: (src_bone_name, dst_bone_name)}`` for external -> Rigify retargeting."""
    src_roles: dict[tuple[str, str], str] = {}
    for pb in src_arm.pose.bones:
        role, side = _match_ext_role(pb.name)
        if not role:
            continue
        key = (role, side)
        if key not in src_roles:
            src_roles[key] = pb.name

    dst_pbs = dst_arm.pose.bones
    out: dict[str, tuple[str, str]] = {}

    def _pair(role_key: str, src_key: tuple[str, str], dst_name: Optional[str]) -> None:
        src_bn = src_roles.get(src_key)
        if src_bn and dst_name and dst_name in dst_pbs:
            out[role_key] = (src_bn, dst_name)

    _pair("torso", ("hips", ""), profile.torso or profile.hips)
    if profile.chest and profile.chest != (profile.torso or profile.hips):
        _pair("chest", ("chest", ""), profile.chest)
    elif profile.spine_fks:
        _pair("chest", ("chest", ""), profile.spine_fks[-1])
    if profile.hips and profile.hips != (profile.torso or profile.hips):
        _pair("hips_sub", ("spine1", ""), profile.hips)
    _pair("neck", ("neck", ""), profile.neck)
    _pair("head", ("head", ""), profile.head)

    for side in ("L", "R"):
        leg = next((lg for lg in profile.leg_limbs if lg.side == side), None)
        if leg is not None:
            if len(leg.fk_bones) >= 1:
                _pair(f"thigh.{side}", ("thigh", side), leg.fk_bones[0])
            if len(leg.fk_bones) >= 2:
                _pair(f"shin.{side}", ("shin", side), leg.fk_bones[1])
            if len(leg.fk_bones) >= 3:
                _pair(f"foot.{side}", ("foot", side), leg.fk_bones[2])
            if len(leg.fk_bones) >= 4:
                _pair(f"toe.{side}", ("toe", side), leg.fk_bones[3])

        arm = next((ar for ar in profile.arm_limbs if ar.side == side), None)
        if arm is not None:
            _pair(f"shoulder.{side}", ("shoulder", side), arm.shoulder_ctrl)
            if len(arm.fk_bones) >= 1:
                _pair(f"upper_arm.{side}", ("upper_arm", side), arm.fk_bones[0])
            if len(arm.fk_bones) >= 2:
                _pair(f"forearm.{side}", ("forearm", side), arm.fk_bones[1])
            if len(arm.fk_bones) >= 3:
                _pair(f"hand.{side}", ("hand", side), arm.fk_bones[2])

        for fkey in ("thumb", "f_index", "f_middle", "f_ring", "f_pinky"):
            for seg in (1, 2, 3):
                dst_f = profile.finger_bones.get((side, fkey, seg))
                _pair(f"{fkey}.{seg}.{side}", (f"{fkey}.{seg}", side), dst_f)

    return out


def retarget_external_armature_to_rigify(
    scene: bpy.types.Scene,
    src_arm: bpy.types.Object,
    dst_arm: bpy.types.Object,
    setup,
    auto_scale: Optional[bool] = None,
    seamless_loop: Optional[bool] = None,
) -> bpy.types.Action:
    """Retarget any external humanoid armature animation (Mixamo T-Pose, UE, Unity, BVH, VRM) to Custom Rigify."""
    if src_arm is None or src_arm.type != "ARMATURE":
        raise ValueError("Select a valid source Armature to retarget from.")
    profile = rigify_custom.inspect_rigify_profile(dst_arm)
    if profile is None or not profile.is_biped:
        raise ValueError("Destination armature must be a generated Rigify biped rig.")
    src_ad = src_arm.animation_data
    if src_ad is None or src_ad.action is None:
        raise ValueError(f"Source armature '{src_arm.name}' has no active Action.")

    src_action = src_ad.action
    src_slot = src_ad.action_slot or compat.find_object_slot(src_action, src_arm)
    f_start, f_end = compat.get_action_frame_range(src_action, src_slot, fallback=(1, 25))
    n_frames = max(2, f_end - f_start + 1)
    frames = [float(f_start + k) for k in range(n_frames)]

    do_scale = bool(getattr(setup, "retarget_auto_scale", True)) if auto_scale is None else bool(auto_scale)
    do_loop = bool(getattr(setup, "retarget_seamless_loop", True)) if seamless_loop is None else bool(seamless_loop)

    role_map = _map_external_bones_to_rigify(src_arm, dst_arm, profile)
    if "torso" not in role_map:
        raise ValueError(f"Could not find a hips/pelvis bone on '{src_arm.name}'.")

    src_mw = src_arm.matrix_world.copy()
    dst_mw = dst_arm.matrix_world.copy()
    dst_pbs = dst_arm.pose.bones
    src_pbs = src_arm.pose.bones

    saved_frame = scene.frame_current
    saved_src_nla = src_ad.use_nla
    saved_dst_ad = dst_arm.animation_data_create()
    saved_dst_action = saved_dst_ad.action
    saved_dst_slot = saved_dst_ad.action_slot
    saved_dst_bases = {pb.name: pb.matrix_basis.copy() for pb in dst_pbs}
    saved_src_bases = {pb.name: pb.matrix_basis.copy() for pb in src_pbs}

    # Capture rest transforms + T-Pose->A-Pose Q_align direction correction per mapped bone
    src_rest_w: dict[str, Matrix] = {}
    dst_rest_w: dict[str, Matrix] = {}
    q_align_map: dict[str, Quaternion] = {}
    leg_rel: dict[str, dict] = {}
    leg_has_toe: dict[str, bool] = {}

    library_rigs.ensure_rigify_props_overridable(dst_arm)

    try:
        saved_dst_ad.use_nla = False
        compat.assign_action_to_object(dst_arm, None)
        for pb in dst_pbs:
            pb.matrix_basis = Matrix.Identity(4)

        for role_k, (s_bn, d_bn) in role_map.items():
            s_m = (src_mw @ src_pbs[s_bn].bone.matrix_local).copy()
            d_m = (dst_mw @ dst_pbs[d_bn].bone.matrix_local).copy()
            src_rest_w[role_k] = s_m
            dst_rest_w[role_k] = d_m
            s_dir = (s_m.to_3x3() @ Vector((0.0, 1.0, 0.0))).normalized()
            d_dir = (d_m.to_3x3() @ Vector((0.0, 1.0, 0.0))).normalized()
            q_align_map[role_k] = d_dir.rotation_difference(s_dir)

        # Estimate leg scale ratio (source hips-to-ankle height vs Rigify leg height)
        scale_ratio = 1.0
        if do_scale:
            dst_leg_len = _estimate_profile_leg_len(dst_arm, profile)
            src_hip_z = src_rest_w["torso"].translation.z
            src_foot_key = "foot.L" if "foot.L" in src_rest_w else ("foot.R" if "foot.R" in src_rest_w else "")
            if src_foot_key:
                src_leg_len = max(0.10, src_hip_z - src_rest_w[src_foot_key].translation.z)
                scale_ratio = dst_leg_len / src_leg_len

        dst_root_pb = dst_pbs[profile.root]
        dst_torso_pb = dst_pbs[role_map["torso"][1]]
        dst_feet_all = [dst_pbs[lg.end_ik] for lg in profile.leg_limbs if lg.end_ik in dst_pbs]
        fwd_dst_arm = rig_analyzer.detect_forward_axis_armature(
            dst_arm, dst_root_pb, dst_feet_all, getattr(setup, "forward_axis", "AUTO")
        )
        fwd_src_world = (src_mw.to_3x3() @ Vector((0.0, 0.0, 1.0))).normalized()
        if "foot.L" in src_rest_w and "toe.L" in src_rest_w:
            fv_cand = src_rest_w["toe.L"].translation - src_rest_w["foot.L"].translation
            fv_cand.z = 0.0
            if fv_cand.length > 1e-4:
                fwd_src_world = fv_cand.normalized()
        fwd_dst_world = (dst_mw.to_3x3() @ fwd_dst_arm)
        fwd_dst_world.z = 0.0
        fwd_dst_world = fwd_dst_world.normalized() if fwd_dst_world.length > 1e-6 else Vector((0.0, -1.0, 0.0))
        q_facing = fwd_src_world.rotation_difference(fwd_dst_world)
        for role_k in role_map:
            s_dir = (src_rest_w[role_k].to_3x3() @ Vector((0.0, 1.0, 0.0))).normalized()
            d_dir = (dst_rest_w[role_k].to_3x3() @ Vector((0.0, 1.0, 0.0))).normalized()
            q_align_map[role_k] = d_dir.rotation_difference(q_facing @ s_dir)

        leg_len_est = _estimate_profile_leg_len(dst_arm, profile)
        for lg in profile.leg_limbs:
            end_pb = dst_pbs[lg.end_ik]
            r_end = (dst_mw @ end_pb.bone.matrix_local).copy()
            pole_pb = dst_pbs.get(lg.pole_ctrl) if lg.pole_ctrl else None
            toe_pb = dst_pbs.get(lg.toe_ik) if lg.toe_ik else None
            pole_dist = max(0.30 * leg_len_est, 0.45)
            fb_dir = fwd_dst_world.copy()
            if pole_pb is not None and len(lg.fk_bones) >= 2 and lg.fk_bones[1] in dst_pbs:
                r_p = (dst_mw @ pole_pb.bone.matrix_local).translation
                r_k = (dst_mw @ dst_pbs[lg.fk_bones[1]].bone.matrix_local).translation
                if (r_p - r_k).length > 0.05:
                    pole_dist = (r_p - r_k).length
                    fb_dir = (r_p - r_k).normalized()
            leg_has_toe[lg.end_ik] = bool(toe_pb is not None and f"toe.{lg.side}" in role_map)
            leg_rel[lg.end_ik] = {
                "spec": lg,
                "r_end": r_end,
                "r_toe": (dst_mw @ toe_pb.bone.matrix_local).copy() if toe_pb is not None else Matrix.Identity(4),
                "pole_dist": pole_dist,
                "fb_dir": fb_dir,
            }

        # Evaluate source armature across frames
        src_ad.use_nla = False
        src_hip_rest_p = src_rest_w["torso"].translation
        dst_torso_rest_m = dst_rest_w["torso"]
        torso_raw: list[Matrix] = []
        leg_raw: dict[str, dict[str, list[Matrix]]] = {
            lg.end_ik: {"end": [], "pole": [], "toe": []} for lg in profile.leg_limbs
        }
        fk_world_rot: dict[str, list[Matrix]] = {
            role_k: []
            for role_k in role_map
            if role_k != "torso" and not role_k.startswith(("thigh.", "shin.", "foot.", "toe."))
        }

        for k in range(n_frames):
            scene.frame_set(f_start + k)
            dg = bpy.context.evaluated_depsgraph_get()
            esrc = src_arm.evaluated_get(dg)
            emw = esrc.matrix_world.copy()
            epbs = esrc.pose.bones

            s_hip_m = emw @ epbs[role_map["torso"][0]].matrix
            hip_delta = q_facing.to_matrix() @ ((s_hip_m.translation - src_hip_rest_p) * scale_ratio)
            q_hip_delta = q_facing @ (s_hip_m.to_quaternion() @ src_rest_w["torso"].to_quaternion().inverted()) @ q_facing.inverted()
            t_pos = dst_torso_rest_m.translation + hip_delta
            t_rot = (q_hip_delta @ dst_torso_rest_m.to_quaternion()).to_matrix()
            torso_raw.append(Matrix.Translation(t_pos) @ t_rot.to_4x4())

            for lg in profile.leg_limbs:
                side = lg.side
                info = leg_rel[lg.end_ik]
                if f"thigh.{side}" in role_map and f"shin.{side}" in role_map and f"foot.{side}" in role_map:
                    p_u_s = (emw @ epbs[role_map[f"thigh.{side}"][0]].matrix).translation
                    p_l_s = (emw @ epbs[role_map[f"shin.{side}"][0]].matrix).translation
                    m_f_s = emw @ epbs[role_map[f"foot.{side}"][0]].matrix
                    u_pos = dst_torso_rest_m.translation + q_facing.to_matrix() @ ((p_u_s - src_hip_rest_p) * scale_ratio)
                    l_pos = dst_torso_rest_m.translation + q_facing.to_matrix() @ ((p_l_s - src_hip_rest_p) * scale_ratio)
                    e_pos = dst_torso_rest_m.translation + q_facing.to_matrix() @ ((m_f_s.translation - src_hip_rest_p) * scale_ratio)
                    q_f_delta = q_facing @ (m_f_s.to_quaternion() @ src_rest_w[f"foot.{side}"].to_quaternion().inverted()) @ q_facing.inverted()
                    e_rot = (q_f_delta @ info["r_end"].to_quaternion()).to_matrix()
                    end_w = Matrix.Translation(e_pos) @ e_rot.to_4x4()
                    pole_pos = _compute_pole_world(u_pos, l_pos, e_pos, info["fb_dir"], info["pole_dist"])
                    pole_w = Matrix.Translation(pole_pos)
                    if leg_has_toe[lg.end_ik]:
                        m_t_s = emw @ epbs[role_map[f"toe.{side}"][0]].matrix
                        q_t_delta = q_facing @ (m_t_s.to_quaternion() @ src_rest_w[f"toe.{side}"].to_quaternion().inverted()) @ q_facing.inverted()
                        t_rot_w = (q_t_delta @ info["r_toe"].to_quaternion()).to_matrix()
                        toe_w = Matrix.Translation(e_pos) @ t_rot_w.to_4x4()
                    else:
                        toe_w = Matrix.Identity(4)
                else:
                    end_w = info["r_end"].copy()
                    pole_w = Matrix.Translation(end_w.translation + info["fb_dir"] * info["pole_dist"])
                    toe_w = info["r_toe"].copy()
                leg_raw[lg.end_ik]["end"].append(end_w)
                leg_raw[lg.end_ik]["pole"].append(pole_w)
                leg_raw[lg.end_ik]["toe"].append(toe_w)

            # Upper-body & arm FK bones with T-Pose -> A-Pose Q_align correction!
            for role_k in fk_world_rot:
                s_bn, _d_bn = role_map[role_k]
                s_cur_m = emw @ epbs[s_bn].matrix
                q_s_delta = q_facing @ (
                    s_cur_m.to_quaternion() @ src_rest_w[role_k].to_quaternion().inverted()
                ) @ q_facing.inverted()
                # Align destination rest bone axis onto source rest bone axis before applying delta
                q_target = q_s_delta @ q_align_map[role_k] @ dst_rest_w[role_k].to_quaternion()
                fk_world_rot[role_k].append(q_target.to_matrix().to_4x4())

        # Rigid horizontal stabilization S_k + optional seamless loop closure
        s_mats = _compute_stabilization_transforms(torso_raw, fwd_dst_arm)
        torso_stab = [s_mats[k] @ torso_raw[k] for k in range(n_frames)]
        leg_stab: dict[str, dict[str, list[Matrix]]] = {}
        for lg in profile.leg_limbs:
            en = lg.end_ik
            leg_stab[en] = {
                "end": [s_mats[k] @ leg_raw[en]["end"][k] for k in range(n_frames)],
                "pole": [s_mats[k] @ leg_raw[en]["pole"][k] for k in range(n_frames)],
                "toe": [s_mats[k] @ leg_raw[en]["toe"][k] for k in range(n_frames)],
            }
        if do_loop:
            _enforce_seamless_loop_world(torso_stab, leg_stab, leg_has_toe)

        # Write onto destination Rigify rig using world->local basis conversion
        for pb in dst_pbs:
            pb.matrix_basis = Matrix.Identity(4)
        bpy.context.view_layer.update()

        written_pbs: list[bpy.types.PoseBone] = [dst_root_pb, dst_torso_pb]
        basis_out: dict[str, list[Matrix]] = {
            dst_root_pb.name: [Matrix.Identity(4) for _ in range(n_frames)],
            dst_torso_pb.name: [],
        }

        for lg in profile.leg_limbs:
            end_pb = dst_pbs[lg.end_ik]
            written_pbs.append(end_pb)
            basis_out[end_pb.name] = []
            if lg.pole_ctrl and lg.pole_ctrl in dst_pbs:
                written_pbs.append(dst_pbs[lg.pole_ctrl])
                basis_out[lg.pole_ctrl] = []
            if lg.heel_ctrl and lg.heel_ctrl in dst_pbs:
                written_pbs.append(dst_pbs[lg.heel_ctrl])
                basis_out[lg.heel_ctrl] = [Matrix.Identity(4) for _ in range(n_frames)]
            if lg.spin_ctrl and lg.spin_ctrl in dst_pbs:
                written_pbs.append(dst_pbs[lg.spin_ctrl])
                basis_out[lg.spin_ctrl] = [Matrix.Identity(4) for _ in range(n_frames)]
            if lg.toe_ik and lg.toe_ik in dst_pbs and leg_has_toe[lg.end_ik]:
                written_pbs.append(dst_pbs[lg.toe_ik])
                basis_out[lg.toe_ik] = []

        ordered_fk_roles = [
            rk
            for rk in (
                "hips_sub", "chest", "neck", "head",
                "shoulder.L", "upper_arm.L", "forearm.L", "hand.L",
                "shoulder.R", "upper_arm.R", "forearm.R", "hand.R",
            )
            if rk in fk_world_rot
        ] + [
            rk
            for rk in fk_world_rot
            if rk not in (
                "hips_sub", "chest", "neck", "head",
                "shoulder.L", "upper_arm.L", "forearm.L", "hand.L",
                "shoulder.R", "upper_arm.R", "forearm.R", "hand.R",
            )
        ]
        for rk in ordered_fk_roles:
            d_pb = dst_pbs[role_map[rk][1]]
            if d_pb not in written_pbs:
                written_pbs.append(d_pb)
                basis_out[d_pb.name] = []

        for k in range(n_frames):
            for pb in written_pbs:
                pb.matrix_basis = Matrix.Identity(4)
            t_b = dst_arm.convert_space(
                pose_bone=dst_torso_pb, matrix=torso_stab[k], from_space="WORLD", to_space="LOCAL"
            )
            dst_torso_pb.matrix_basis = t_b
            basis_out[dst_torso_pb.name].append(t_b.copy())
            bpy.context.view_layer.update()

            # Remove horizontal drift yaw from upper-body orientation delta so torso+arms align cleanly
            s_rot_k = s_mats[k].to_3x3()

            for rk in ordered_fk_roles:
                d_pb = dst_pbs[role_map[rk][1]]
                cur_pos = (dst_mw @ d_pb.matrix).translation
                target_rot = s_rot_k @ fk_world_rot[rk][k].to_3x3()
                m_w = Matrix.Translation(cur_pos) @ target_rot.to_4x4()
                b = dst_arm.convert_space(
                    pose_bone=d_pb, matrix=m_w, from_space="WORLD", to_space="LOCAL"
                )
                d_pb.matrix_basis = b
                basis_out[d_pb.name].append(b.copy())
                bpy.context.view_layer.update()

            for lg in profile.leg_limbs:
                end_pb = dst_pbs[lg.end_ik]
                e_b = dst_arm.convert_space(
                    pose_bone=end_pb, matrix=leg_stab[lg.end_ik]["end"][k], from_space="WORLD", to_space="LOCAL"
                )
                end_pb.matrix_basis = e_b
                basis_out[end_pb.name].append(e_b.copy())
                if lg.pole_ctrl and lg.pole_ctrl in dst_pbs:
                    p_pb = dst_pbs[lg.pole_ctrl]
                    r_p = dst_mw @ p_pb.bone.matrix_local
                    p_w = Matrix.Translation(leg_stab[lg.end_ik]["pole"][k].translation) @ r_p.to_3x3().to_4x4()
                    p_b = dst_arm.convert_space(
                        pose_bone=p_pb, matrix=p_w, from_space="WORLD", to_space="LOCAL"
                    )
                    p_pb.matrix_basis = p_b
                    basis_out[p_pb.name].append(p_b.copy())

            bpy.context.view_layer.update()
            for lg in profile.leg_limbs:
                if lg.toe_ik and lg.toe_ik in dst_pbs and leg_has_toe[lg.end_ik]:
                    t_pb = dst_pbs[lg.toe_ik]
                    cur_t_pos = (dst_mw @ t_pb.matrix).translation
                    t_rot_s = s_mats[k].to_3x3() @ leg_raw[lg.end_ik]["toe"][k].to_3x3()
                    t_w = Matrix.Translation(cur_t_pos) @ t_rot_s.to_4x4()
                    t_b = dst_arm.convert_space(
                        pose_bone=t_pb, matrix=t_w, from_space="WORLD", to_space="LOCAL"
                    )
                    t_pb.matrix_basis = t_b
                    basis_out[t_pb.name].append(t_b.copy())

        out_name = f"FW_Retarget_{src_arm.name}_{src_action.name}"
        out_action, _slot, out_bag = compat.ensure_object_action(
            dst_arm, out_name, clear_existing=True, use_fake_user=True, bind_to_object=False
        )
        rigify_custom.configure_profile_limb_switches(
            dst_arm,
            profile,
            out_bag,
            frames,
            arm_mode="FK_SWING",
            disable_ik_stretch=True,
            write_fcurves=True,
            action=out_action,
            set_leg_pole_vector=True,
        )
        for pb in written_pbs:
            compat.decompose_and_write_bone_matrices(
                out_bag,
                pb,
                frames,
                basis_out[pb.name],
                interpolation="LINEAR",
                skip_zero_location=(pb.name != dst_torso_pb.name),
            )
        out_action["_fw_retarget_ready"] = 1
        out_action["_fw_src_ver"] = int(out_action.get("_fw_src_ver", 0)) + 1
        out_action["_fw_fcurves_dirty"] = 0
    finally:
        src_ad.use_nla = saved_src_nla
        for pb in src_pbs:
            if pb.name in saved_src_bases:
                pb.matrix_basis = saved_src_bases[pb.name]
        for pb in dst_pbs:
            if pb.name in saved_dst_bases:
                pb.matrix_basis = saved_dst_bases[pb.name]
        compat.assign_action_to_object(dst_arm, saved_dst_action, slot=saved_dst_slot)
        scene.frame_set(saved_frame)
        for lg in profile.leg_limbs:
            tp = dst_pbs.get(lg.prop_bone)
            if tp is not None:
                rigify_custom.set_rigify_custom_prop_safe(tp, "IK_FK", 0.0)
                rigify_custom.set_rigify_custom_prop_safe(tp, "IK_parent", lg.root_ik_parent_index)
                rigify_custom.set_rigify_custom_prop_safe(tp, "IK_Stretch", 0.0)
                rigify_custom.set_rigify_custom_prop_safe(tp, "pole_vector", True)
        for ar in profile.arm_limbs:
            ap = dst_pbs.get(ar.prop_bone)
            if ap is not None:
                rigify_custom.set_rigify_custom_prop_safe(ap, "IK_FK", 1.0)
        bpy.context.view_layer.update()

    live_handlers.push_suppress()
    try:
        setup.source_action = out_action
    finally:
        live_handlers.pop_suppress()
    return out_action
