# SPDX-License-Identifier: GPL-3.0-or-later
"""Dedicated Rigify Human Rig biomechanics walk generator and Rigify spawner."""

from __future__ import annotations

import math
from typing import Optional

import bpy
import numpy as np
from mathutils import Euler, Matrix, Quaternion, Vector

from . import compat, library_rigs, rig_analyzer, rigify_custom, rust_backend


_HUMAN_PRESETS = {
    "AUTO": {
        "duty": 0.60,
        "stride_scale": 1.00,
        "lift_scale": 1.00,
        "bob": 0.028,
        "sway": 0.028,
        "lean_deg": 2.5,
        "hip_tilt_deg": 4.0,
        "hip_twist_deg": 6.5,
        "chest_twist_deg": 7.5,
        "arm_swing_deg": 19.0,
        "elbow_base_deg": 14.0,
        "elbow_dyn_deg": 12.0,
        "heel_strike_deg": 16.0,
        "heel_peel_deg": 24.0,
    },
    "BIPED_WALK": {
        "duty": 0.60,
        "stride_scale": 1.00,
        "lift_scale": 1.00,
        "bob": 0.028,
        "sway": 0.028,
        "lean_deg": 2.5,
        "hip_tilt_deg": 4.0,
        "hip_twist_deg": 6.5,
        "chest_twist_deg": 7.5,
        "arm_swing_deg": 19.0,
        "elbow_base_deg": 14.0,
        "elbow_dyn_deg": 12.0,
        "heel_strike_deg": 16.0,
        "heel_peel_deg": 24.0,
    },
    "HUMAN_STRUT": {
        "duty": 0.58,
        "stride_scale": 1.12,
        "lift_scale": 1.05,
        "bob": 0.032,
        "sway": 0.038,
        "lean_deg": 1.0,
        "hip_tilt_deg": 6.5,
        "hip_twist_deg": 9.0,
        "chest_twist_deg": 10.0,
        "arm_swing_deg": 25.0,
        "elbow_base_deg": 12.0,
        "elbow_dyn_deg": 14.0,
        "heel_strike_deg": 18.0,
        "heel_peel_deg": 28.0,
    },
    "BIPED_RUN": {
        "duty": 0.36,
        "stride_scale": 1.38,
        "lift_scale": 1.75,
        "bob": 0.055,
        "sway": 0.018,
        "lean_deg": 11.0,
        "hip_tilt_deg": 4.5,
        "hip_twist_deg": 9.0,
        "chest_twist_deg": 11.5,
        "arm_swing_deg": 38.0,
        "elbow_base_deg": 68.0,
        "elbow_dyn_deg": 22.0,
        "heel_strike_deg": 12.0,
        "heel_peel_deg": 26.0,
    },
    "BIPED_SNEAK": {
        "duty": 0.72,
        "stride_scale": 0.85,
        "lift_scale": 0.75,
        "bob": 0.014,
        "sway": 0.036,
        "lean_deg": 14.0,
        "hip_tilt_deg": 2.5,
        "hip_twist_deg": 8.0,
        "chest_twist_deg": 7.0,
        "arm_swing_deg": 11.0,
        "elbow_base_deg": 28.0,
        "elbow_dyn_deg": 8.0,
        "heel_strike_deg": 8.0,
        "heel_peel_deg": 18.0,
    },
}


def _hermite_fwd(w: float, stride: float, duty: float) -> float:
    slope_ratio = min(0.6, (1.0 - duty) / max(duty, 0.2))
    m = -slope_ratio * stride
    w2 = w * w
    w3 = w2 * w
    h00 = 2.0 * w3 - 3.0 * w2 + 1.0
    h10 = w3 - 2.0 * w2 + w
    h01 = -2.0 * w3 + 3.0 * w2
    h11 = w3 - w2
    return h00 * (-0.5 * stride) + h10 * m + h01 * (0.5 * stride) + h11 * m


def _eval_human_foot_trajectory(
    u: float,
    duty: float,
    stride: float,
    step_height: float,
    heel_strike_rad: float,
    heel_peel_rad: float,
) -> tuple[float, float, float, float]:
    """Return ``(fwd_off, lift_z, heel_rocker_rx, toe_curl_rx)`` for phase ``u in [0, 1)``."""
    if u < duty:
        s = u / max(duty, 1e-5)
        fwd_off = (0.5 - s) * stride
        lift = 0.0
        if s < 0.18:
            # Heel strike -> flat sole
            t_hs = s / 0.18
            heel_rx = -heel_strike_rad * 0.5 * (1.0 + math.cos(math.pi * t_hs))
        elif s <= 0.62:
            # Full mid-stance flat planted sole
            heel_rx = 0.0
        else:
            # Heel peel / push-off while ball & toe stay planted on floor
            t_peel = (s - 0.62) / 0.38
            heel_rx = heel_peel_rad * 0.5 * (1.0 - math.cos(math.pi * t_peel))
        toe_rx = 0.0
        return fwd_off, lift, heel_rx, toe_rx

    w = (u - duty) / max(1.0 - duty, 1e-5)
    fwd_off = _hermite_fwd(w, stride, duty)
    # Asymmetric swing clearance peaking slightly before mid-swing (w ~ 0.42)
    w_skew = w ** 0.85
    lift = step_height * (math.sin(math.pi * w_skew) ** 1.2)
    # Smooth recovery from push-off (+heel_peel_rad) to heel-strike (-heel_strike_rad)
    blend = 0.5 * (1.0 - math.cos(math.pi * w))
    heel_rx = heel_peel_rad * (1.0 - blend) + (-heel_strike_rad) * blend
    toe_rx = 0.18 * math.sin(math.pi * w) if w < 0.65 else 0.0
    return fwd_off, lift, heel_rx, toe_rx


_RIGIFY_REST_CACHE: dict[tuple, dict] = {}


def clear_caches() -> None:
    """Clear cached Rigify rest-bone layout data."""
    _RIGIFY_REST_CACHE.clear()


def configure_rigify_limb_switches(
    arm_obj: bpy.types.Object,
    channelbag,
    frames: list[float],
    arm_mode: str = "FK_SWING",
    disable_ik_stretch: bool = True,
    write_fcurves: bool = True,
    return_specs: bool = False,
    action: Optional[bpy.types.Action] = None,
):
    """Set and key ``CONSTANT`` Rigify IK/FK, parent, and IK_Stretch custom properties."""
    prof = rigify_custom.inspect_rigify_profile(arm_obj)
    if prof is not None:
        return rigify_custom.configure_profile_limb_switches(
            arm_obj,
            prof,
            channelbag,
            frames,
            arm_mode=arm_mode,
            disable_ik_stretch=disable_ik_stretch,
            write_fcurves=write_fcurves,
            return_specs=return_specs,
            action=action,
        )

    written_keys: set[tuple[str, int]] = set()
    prop_specs: list[tuple[str, int, str, float]] = []
    if not frames:
        return (written_keys, prop_specs) if return_specs else written_keys

    sw_sig = f"{arm_mode}:{int(disable_ik_stretch)}"
    need_rig_set = action is None or action.get("_fw_rigify_sw_sig") != sw_sig
    if need_rig_set:
        library_rigs.ensure_rigify_props_overridable(arm_obj)

    pbs = arm_obj.pose.bones
    first_f = [frames[0], frames[-1]] if len(frames) > 1 else [frames[0]]

    def _safe_set_prop(pb, key: str, val) -> None:
        if not need_rig_set:
            return
        rigify_custom.set_rigify_custom_prop_safe(pb, key, val)

    for side in ("L", "R"):
        tp = pbs.get(f"thigh_parent.{side}")
        if tp is not None:
            if "IK_FK" in tp:
                _safe_set_prop(tp, "IK_FK", 0.0)
                dp = compat.pose_bone_data_path(tp.name, '["IK_FK"]')
                written_keys.add((dp, 0))
                prop_specs.append((dp, 0, tp.name, 0.0))
                if write_fcurves:
                    compat.write_fcurve_samples(
                        channelbag, dp, 0, first_f, [0.0] * len(first_f),
                        group_name=tp.name, interpolation="CONSTANT",
                    )
            if "IK_parent" in tp:
                _safe_set_prop(tp, "IK_parent", 1)
                dp = compat.pose_bone_data_path(tp.name, '["IK_parent"]')
                written_keys.add((dp, 0))
                prop_specs.append((dp, 0, tp.name, 1.0))
                if write_fcurves:
                    compat.write_fcurve_samples(
                        channelbag, dp, 0, first_f, [1.0] * len(first_f),
                        group_name=tp.name, interpolation="CONSTANT",
                    )
            if "IK_Stretch" in tp:
                stretch_val = 0.0 if disable_ik_stretch else 1.0
                _safe_set_prop(tp, "IK_Stretch", stretch_val)
                dp = compat.pose_bone_data_path(tp.name, '["IK_Stretch"]')
                written_keys.add((dp, 0))
                prop_specs.append((dp, 0, tp.name, stretch_val))
                if write_fcurves:
                    compat.write_fcurve_samples(
                        channelbag, dp, 0, first_f, [stretch_val] * len(first_f),
                        group_name=tp.name, interpolation="CONSTANT",
                    )

        ap = pbs.get(f"upper_arm_parent.{side}")
        if ap is not None and arm_mode in ("FK_SWING", "IK_SWING"):
            ik_fk_val = 1.0 if arm_mode == "FK_SWING" else 0.0
            if "IK_FK" in ap:
                _safe_set_prop(ap, "IK_FK", ik_fk_val)
                dp = compat.pose_bone_data_path(ap.name, '["IK_FK"]')
                written_keys.add((dp, 0))
                prop_specs.append((dp, 0, ap.name, ik_fk_val))
                if write_fcurves:
                    compat.write_fcurve_samples(
                        channelbag, dp, 0, first_f, [ik_fk_val] * len(first_f),
                        group_name=ap.name, interpolation="CONSTANT",
                    )
            if arm_mode == "IK_SWING" and "IK_parent" in ap:
                _safe_set_prop(ap, "IK_parent", 2)
                dp = compat.pose_bone_data_path(ap.name, '["IK_parent"]')
                written_keys.add((dp, 0))
                prop_specs.append((dp, 0, ap.name, 2.0))
                if write_fcurves:
                    compat.write_fcurve_samples(
                        channelbag, dp, 0, first_f, [2.0] * len(first_f),
                        group_name=ap.name, interpolation="CONSTANT",
                    )

    if need_rig_set:
        reset_names: list[str] = []
        if arm_mode in ("KEEP", "IK_SWING"):
            for side in ("L", "R"):
                reset_names.extend((f"shoulder.{side}", f"upper_arm_fk.{side}", f"forearm_fk.{side}", f"hand_fk.{side}"))
        if arm_mode in ("KEEP", "FK_SWING"):
            for side in ("L", "R"):
                reset_names.append(f"hand_ik.{side}")
        id4 = Matrix.Identity(4)
        for bname in reset_names:
            rpb = pbs.get(bname)
            if rpb is not None:
                try:
                    rpb.matrix_basis = id4
                except Exception:
                    pass

    if action is not None and need_rig_set:
        action["_fw_rigify_sw_sig"] = sw_sig

    if return_specs:
        return written_keys, prop_specs
    return written_keys


_RIGIFY_PRESET_ID = {
    "AUTO": 0,
    "BIPED_WALK": 1,
    "HUMAN_STRUT": 2,
    "BIPED_RUN": 3,
    "BIPED_SNEAK": 4,
}


def generate_rigify_human_walk_action(
    scene: bpy.types.Scene,
    arm_obj: bpy.types.Object,
    setup,
    action_name: Optional[str] = None,
    assign_as_source: bool = True,
    prime_cache_name: Optional[str] = None,
    write_action_fcurves: bool = True,
    profile: Optional[rigify_custom.RigifyRigProfile] = None,
) -> bpy.types.Action:
    """Generate a full-body anatomical walk cycle tailored to a Rigify Human Rig."""
    from . import footwork_solver, live_handlers

    pbs = arm_obj.pose.bones
    prof = profile if profile is not None else rigify_custom.inspect_rigify_profile(arm_obj)

    def _pb_opt(name: Optional[str]) -> Optional[bpy.types.PoseBone]:
        return pbs.get(name) if name else None

    root_pb = (
        _pb_opt(setup.root_bone)
        or _pb_opt(prof.root if prof else "root")
        or pbs.get("root")
    )
    if root_pb is None:
        raise ValueError("Rigify root control not found.")

    torso_pb = _pb_opt(prof.torso) if prof is not None else pbs.get("torso")
    hips_pb = _pb_opt(prof.hips) if prof is not None else pbs.get("hips")
    chest_pb = _pb_opt(prof.chest) if prof is not None else pbs.get("chest")
    neck_pb = _pb_opt(prof.neck) if prof is not None else pbs.get("neck")
    head_pb = _pb_opt(prof.head) if prof is not None else pbs.get("head")

    leg_l = None
    leg_r = None
    if prof is not None and len(prof.leg_limbs) >= 2:
        leg_l = next((lg for lg in prof.leg_limbs if lg.side == "L"), None)
        leg_r = next((lg for lg in prof.leg_limbs if lg.side == "R"), None)
        if leg_l is None or leg_r is None:
            sorted_legs = sorted(
                prof.leg_limbs[:2],
                key=lambda lg: pbs[lg.end_ik].bone.head_local.x,
                reverse=True,
            )
            leg_l, leg_r = sorted_legs[0], sorted_legs[1]

    foot_l = _pb_opt(leg_l.end_ik) if leg_l is not None else pbs.get("foot_ik.L")
    foot_r = _pb_opt(leg_r.end_ik) if leg_r is not None else pbs.get("foot_ik.R")
    if foot_l is None or foot_r is None:
        raise ValueError("Rigify foot IK controls not found.")

    heel_l = _pb_opt(leg_l.heel_ctrl) if leg_l is not None else pbs.get("foot_heel_ik.L")
    heel_r = _pb_opt(leg_r.heel_ctrl) if leg_r is not None else pbs.get("foot_heel_ik.R")
    toe_l = _pb_opt(leg_l.toe_ik) if leg_l is not None else pbs.get("toe_ik.L")
    toe_r = _pb_opt(leg_r.toe_ik) if leg_r is not None else pbs.get("toe_ik.R")

    arm_l = None
    arm_r = None
    arm_limbs = prof.arm_limbs if prof is not None else ()
    if arm_limbs:
        arm_l = next((ar for ar in arm_limbs if ar.side == "L"), None)
        arm_r = next((ar for ar in arm_limbs if ar.side == "R"), None)

    arm_mode = getattr(setup, "rigify_arm_mode", "FK_SWING")
    disable_stretch = bool(getattr(setup, "rigify_disable_ik_stretch", True))

    preset_name = setup.gait_preset if setup.gait_preset in _HUMAN_PRESETS else "BIPED_WALK"
    p = _HUMAN_PRESETS[preset_name]
    duty = p["duty"]

    arm_world = arm_obj.matrix_world.copy()
    fwd_arm = rig_analyzer.detect_forward_axis_armature(
        arm_obj, root_pb, [foot_l, foot_r], setup.forward_axis
    )
    fwd_world = arm_world.to_3x3() @ fwd_arm
    fwd_world.z = 0.0
    if fwd_world.length_squared < 1e-8:
        fwd_world = Vector((0.0, -1.0, 0.0))
    else:
        fwd_world.normalize()
    up_world = Vector((0.0, 0.0, 1.0))
    right_world = fwd_world.cross(up_world).normalized()
    left_world = -right_world

    # Ensure L/R assignment matches character left_world if sides were ambiguous
    if (arm_world @ foot_l.bone.head_local).dot(left_world) < (arm_world @ foot_r.bone.head_local).dot(left_world):
        foot_l, foot_r = foot_r, foot_l
        heel_l, heel_r = heel_r, heel_l
        toe_l, toe_r = toe_r, toe_l
        leg_l, leg_r = leg_r, leg_l

    use_canon_rust = bool(
        rust_backend.is_available() and (prof is None or prof.is_canonical_22_layout)
    )
    bones = arm_obj.data.bones
    mw_sig = tuple(round(arm_world[r][c], 5) for r in range(4) for c in range(4))
    rest_key = (
        arm_obj.name,
        len(bones),
        bones[0].name if len(bones) else "",
        bones[-1].name if len(bones) else "",
        arm_mode,
        mw_sig,
        bool(prof.is_canonical_22_layout) if prof is not None else True,
    )
    rest_cached = _RIGIFY_REST_CACHE.get(rest_key)
    if rest_cached is not None:
        leg_len = rest_cached["leg_len"]
        rest_leg_span = rest_cached["rest_leg_span"]
        slot_names = rest_cached["slot_names"]
        slot_pbs = [pbs.get(sn) if sn is not None else None for sn in slot_names]
        rest_w_22 = rest_cached["rest_w_22"]
        has_bone_22 = rest_cached["has_bone_22"]
        rot_modes_22 = rest_cached["rot_modes_22"]
    else:
        thigh_l = None
        shin_l = None
        if leg_l is not None:
            for fk_pair in (leg_l.fk_bones, leg_l.ik_bones):
                if len(fk_pair) >= 2:
                    u_cand, l_cand = fk_pair[0], fk_pair[1]
                    # Prefer ORG-* deform-exact rest bone lengths when derivable
                    u_org = "ORG-" + u_cand.replace("_fk", "").replace("_ik", "")
                    l_org = "ORG-" + l_cand.replace("_fk", "").replace("_ik", "")
                    if u_org in pbs and l_org in pbs:
                        thigh_l, shin_l = pbs[u_org], pbs[l_org]
                        break
                    if u_cand in pbs and l_cand in pbs:
                        thigh_l, shin_l = pbs[u_cand], pbs[l_cand]
                        break
        if thigh_l is None or shin_l is None:
            thigh_l = pbs.get("ORG-thigh.L") or pbs.get("thigh_fk.L") or pbs.get("thigh_ik.L")
            shin_l = pbs.get("ORG-shin.L") or pbs.get("shin_fk.L") or pbs.get("MCH-shin_ik.L")

        if thigh_l is not None and shin_l is not None:
            leg_len = (
                (arm_world @ thigh_l.bone.tail_local - arm_world @ thigh_l.bone.head_local).length
                + (arm_world @ shin_l.bone.tail_local - arm_world @ shin_l.bone.head_local).length
            )
            hip_z = (arm_world @ thigh_l.bone.head_local).z
            ankle_z = (arm_world @ foot_l.bone.head_local).z
            rest_leg_span = max(0.05, hip_z - ankle_z)
        else:
            ref_top = torso_pb or hips_pb
            if ref_top is not None:
                est = max(0.15, (arm_world @ ref_top.bone.head_local).z - (arm_world @ foot_l.bone.head_local).z)
                leg_len = est
                rest_leg_span = est * 0.99
            else:
                leg_len = 0.99
                rest_leg_span = 0.985

        def _arm_fk(ar, idx: int) -> Optional[bpy.types.PoseBone]:
            if arm_mode != "FK_SWING":
                return None
            if ar is not None and len(ar.fk_bones) > idx:
                return pbs.get(ar.fk_bones[idx])
            return None

        sh_l = _pb_opt(arm_l.shoulder_ctrl) if (arm_mode == "FK_SWING" and arm_l is not None) else (pbs.get("shoulder.L") if (arm_mode == "FK_SWING" and prof is None) else None)
        sh_r = _pb_opt(arm_r.shoulder_ctrl) if (arm_mode == "FK_SWING" and arm_r is not None) else (pbs.get("shoulder.R") if (arm_mode == "FK_SWING" and prof is None) else None)
        ua_l = _arm_fk(arm_l, 0) if prof is not None else (pbs.get("upper_arm_fk.L") if arm_mode == "FK_SWING" else None)
        ua_r = _arm_fk(arm_r, 0) if prof is not None else (pbs.get("upper_arm_fk.R") if arm_mode == "FK_SWING" else None)
        fa_l = _arm_fk(arm_l, 1) if prof is not None else (pbs.get("forearm_fk.L") if arm_mode == "FK_SWING" else None)
        fa_r = _arm_fk(arm_r, 1) if prof is not None else (pbs.get("forearm_fk.R") if arm_mode == "FK_SWING" else None)
        ha_l = _arm_fk(arm_l, 2) if prof is not None else (pbs.get("hand_fk.L") if arm_mode == "FK_SWING" else None)
        ha_r = _arm_fk(arm_r, 2) if prof is not None else (pbs.get("hand_fk.R") if arm_mode == "FK_SWING" else None)
        hik_l = _pb_opt(arm_l.end_ik) if (arm_mode == "IK_SWING" and arm_l is not None) else (pbs.get("hand_ik.L") if (arm_mode == "IK_SWING" and prof is None) else None)
        hik_r = _pb_opt(arm_r.end_ik) if (arm_mode == "IK_SWING" and arm_r is not None) else (pbs.get("hand_ik.R") if (arm_mode == "IK_SWING" and prof is None) else None)

        slot_pbs = [
            root_pb,
            torso_pb,
            hips_pb,
            chest_pb,
            neck_pb,
            head_pb,
            foot_l,
            foot_r,
            heel_l,
            heel_r,
            toe_l,
            toe_r,
            sh_l,
            sh_r,
            ua_l,
            ua_r,
            fa_l,
            fa_r,
            ha_l,
            ha_r,
            hik_l,
            hik_r,
        ]
        slot_names = [spb.name if spb is not None else None for spb in slot_pbs]
        rest_w_22 = np.zeros((22, 4, 4), dtype=np.float64)
        has_bone_22 = np.zeros(22, dtype=np.uint8)
        rot_modes_22 = np.full(22, 6, dtype=np.uint8)
        for s_i, spb in enumerate(slot_pbs):
            if spb is not None:
                has_bone_22[s_i] = 1
                rest_w_22[s_i] = np.array(arm_world @ spb.bone.matrix_local, dtype=np.float64)
                rot_modes_22[s_i] = rust_backend.ROT_MODE_TO_CODE.get(spb.rotation_mode, 6)
            else:
                rest_w_22[s_i] = np.eye(4, dtype=np.float64)

        if len(_RIGIFY_REST_CACHE) > 128:
            _RIGIFY_REST_CACHE.clear()
        _RIGIFY_REST_CACHE[rest_key] = {
            "leg_len": leg_len,
            "rest_leg_span": rest_leg_span,
            "slot_names": slot_names,
            "rest_w_22": rest_w_22,
            "has_bone_22": has_bone_22,
            "rot_modes_22": rot_modes_22,
        }

    user_stride = float(setup.stride_length)
    user_step_h = float(setup.step_height)
    user_bob = float(setup.hip_bob)
    user_sway = float(setup.hip_sway)
    crouch_off = float(getattr(setup, "crouch_offset", 0.0))
    spine_twist_mult = float(getattr(setup, "spine_twist_amount", 1.0))
    elbow_bend_deg = float(getattr(setup, "elbow_bend_deg", 0.0))

    leg_scale = leg_len / 0.99
    stride = user_stride * p["stride_scale"]
    step_h = user_step_h * p["lift_scale"]
    # Bug A fix: scale proportionally from user bob/sway so setting 0.0 really yields 0.0
    bob_scale = p["bob"] / 0.032 if 0.032 > 1e-6 else 1.0
    sway_scale = p["sway"] / 0.025 if 0.025 > 1e-6 else 1.0
    bob_amp = user_bob * bob_scale * leg_scale
    sway_amp = user_sway * sway_scale * leg_scale

    half_str = 0.5 * stride
    max_safe_vert = math.sqrt(max(0.05, (0.990 * leg_len) ** 2 - half_str ** 2))
    needed_crouch = min(
        0.18 * leg_len,
        max(0.02 * leg_len, rest_leg_span - max_safe_vert),
    )
    if preset_name == "BIPED_SNEAK":
        needed_crouch = max(needed_crouch, 0.14 * leg_len)
    elif preset_name == "BIPED_RUN":
        needed_crouch = max(needed_crouch, 0.06 * leg_len)
    posture_z = max(-0.45 * leg_len, min(0.20 * leg_len, crouch_off))

    user_lean_deg = float(getattr(setup, "torso_lean_deg", p["lean_deg"]))
    # Bug B fix: offset preset lean by user deviation from default 2.5 deg
    is_walk_base = preset_name in ("AUTO", "BIPED_WALK")
    lean_deg_eff = user_lean_deg if is_walk_base else (p["lean_deg"] + (user_lean_deg - 2.5))
    lean_rad = math.radians(lean_deg_eff)
    hip_tilt_rad = math.radians(p["hip_tilt_deg"])
    hip_twist_rad = math.radians(p["hip_twist_deg"]) * spine_twist_mult
    chest_twist_rad = math.radians(p["chest_twist_deg"]) * spine_twist_mult

    arm_swing_mult = float(getattr(setup, "arm_swing_amount", 1.0))
    arm_spread_deg = float(getattr(setup, "arm_spread_deg", 9.0))
    arm_spread_rad = math.radians(arm_spread_deg)
    arm_swing_rad = math.radians(p["arm_swing_deg"]) * arm_swing_mult
    elbow_base_rad = math.radians(p["elbow_base_deg"] + elbow_bend_deg)
    elbow_dyn_rad = math.radians(p["elbow_dyn_deg"]) * arm_swing_mult

    roll_mult = float(getattr(setup, "foot_roll_amount", 1.0))
    heel_strike_rad = math.radians(p["heel_strike_deg"]) * roll_mult
    heel_peel_rad = math.radians(p["heel_peel_deg"]) * roll_mult

    step_width_off = float(getattr(setup, "step_width_offset", 0.0))
    toe_out_deg = float(getattr(setup, "toe_out_deg", 5.0))
    toe_out_rad = math.radians(toe_out_deg)

    action_name = action_name or f"FW_SrcWalk_{arm_obj.name}"
    action, _slot, bag = compat.ensure_object_action(
        arm_obj,
        action_name,
        clear_existing=False,
        use_fake_user=True,
        bind_to_object=bool(assign_as_source and getattr(setup, "path_object", None) is None),
    )

    cycle_frames = max(8, int(setup.cycle_frames))
    frames = [float(1 + k) for k in range(cycle_frames + 1)]

    if use_canon_rust:
        if prof is not None:
            prop_keys, prop_specs = rigify_custom.configure_profile_limb_switches(
                arm_obj,
                prof,
                bag,
                frames,
                arm_mode=arm_mode,
                disable_ik_stretch=disable_stretch,
                write_fcurves=False,
                return_specs=True,
                action=action,
            )
        else:
            prop_keys, prop_specs = configure_rigify_limb_switches(
                arm_obj,
                bag,
                frames,
                arm_mode=arm_mode,
                disable_ik_stretch=disable_stretch,
                write_fcurves=False,
                return_specs=True,
                action=action,
            )
        neck_follow = float(torso_pb.get("neck_follow", 0.5)) if torso_pb is not None else 0.5
        head_follow = float(torso_pb.get("head_follow", 0.0)) if torso_pb is not None else 0.0
        uap_l = _pb_opt(arm_l.prop_bone) if arm_l is not None else pbs.get("upper_arm_parent.L")
        uap_r = _pb_opt(arm_r.prop_bone) if arm_r is not None else pbs.get("upper_arm_parent.R")
        fk_l = float(uap_l.get("FK_limb_follow", 0.0)) if uap_l is not None else 0.0
        fk_r = float(uap_r.get("FK_limb_follow", 0.0)) if uap_r is not None else 0.0
        t_idx_l = arm_l.torso_ik_parent_index if arm_l is not None else 2
        t_idx_r = arm_r.torso_ik_parent_index if arm_r is not None else 2
        hik_t_l = (int(uap_l.get("IK_parent", t_idx_l)) == t_idx_l) if uap_l is not None else True
        hik_t_r = (int(uap_r.get("IK_parent", t_idx_r)) == t_idx_r) if uap_r is not None else True

        synth = rust_backend.synthesize_rigify_cycle_rust(
            arm_world=np.array(arm_world, dtype=np.float64),
            fwd_world=np.array([fwd_world.x, fwd_world.y, fwd_world.z], dtype=np.float64),
            preset_id=_RIGIFY_PRESET_ID.get(preset_name, 1),
            cycle_frames=cycle_frames,
            user_stride=user_stride,
            user_step_h=user_step_h,
            user_bob=user_bob,
            user_sway=user_sway,
            arm_mode={"FK_SWING": 0, "IK_SWING": 1, "KEEP": 2}.get(arm_mode, 0),
            arm_swing_mult=arm_swing_mult,
            arm_spread_deg=arm_spread_deg,
            roll_mult=roll_mult,
            user_lean_deg=user_lean_deg,
            step_width_off=step_width_off,
            toe_out_deg=toe_out_deg,
            crouch_offset=crouch_off,
            spine_twist_amount=spine_twist_mult,
            elbow_bend_deg=elbow_bend_deg,
            leg_len=leg_len,
            rest_leg_span=rest_leg_span,
            neck_follow=neck_follow,
            head_follow=head_follow,
            fk_limb_follow_l=fk_l,
            fk_limb_follow_r=fk_r,
            hik_follows_torso_l=hik_t_l,
            hik_follows_torso_r=hik_t_r,
            rest_world_22=rest_w_22,
            has_bone_22=has_bone_22,
            rot_modes_22=rot_modes_22,
        )
        if synth is not None:
            basis_arr, tracked_w = synth
            frames_f32 = np.arange(1, cycle_frames + 2, dtype=np.float32)
            solved_tracked = {root_pb.name, foot_l.name, foot_r.name}
            do_write_bag = bool(
                write_action_fcurves
                or len(bag.fcurves) == 0
                or getattr(setup, "path_object", None) is None
            )
            quat_items, scalar_items = compat.batch_write_synthesized_bone_arrays(
                bag,
                slot_pbs,
                basis_arr,
                frames_f32,
                prop_specs,
                interpolation="LINEAR",
                skip_zero_location=True,
                solved_set=solved_tracked,
                write_to_bag=do_write_bag,
            )
            precomputed_unsolved = footwork_solver.build_unsolved_bundle_from_channels(
                quat_items, scalar_items, cycle_frames + 1
            )
            sampled_world_for_cache = {
                root_pb.name: [],
                foot_l.name: [],
                foot_r.name: [],
            }
            action["_fw_src_ver"] = int(action.get("_fw_src_ver", 0)) + 1
            action["_fw_fcurves_dirty"] = 0 if do_write_bag else 1
            if assign_as_source:
                live_handlers.push_suppress()
                try:
                    setup.source_action = action
                finally:
                    live_handlers.pop_suppress()
            footwork_solver.prime_cycle_cache_from_synthesis(
                scene=scene,
                arm_obj=arm_obj,
                setup=setup,
                source_action=action,
                sampled_world=sampled_world_for_cache,
                src_start=1,
                src_end=1 + cycle_frames,
                fwd_arm=fwd_arm,
                fwd_ref_world=fwd_world,
                cache_name=prime_cache_name,
                precomputed_unsolved=precomputed_unsolved,
                sampled_world_np=tracked_w,
            )
            return action

    prop_keys = configure_rigify_limb_switches(
        arm_obj,
        bag,
        frames,
        arm_mode=arm_mode,
        disable_ik_stretch=disable_stretch,
        write_fcurves=True,
        action=action,
    )

    keyed_pbs: list[bpy.types.PoseBone] = [root_pb]
    for pb in (torso_pb, hips_pb, chest_pb, neck_pb, head_pb, foot_l, foot_r, heel_l, heel_r, toe_l, toe_r):
        if pb is not None and pb not in keyed_pbs:
            keyed_pbs.append(pb)

    spine_fk_pbs: list[bpy.types.PoseBone] = []
    if prof is not None and prof.spine_fks:
        for sname in prof.spine_fks:
            spb = pbs.get(sname)
            if spb is not None:
                spine_fk_pbs.append(spb)
                if spb not in keyed_pbs:
                    keyed_pbs.append(spb)

    def _is_descendant(pb: Optional[bpy.types.PoseBone], anc: Optional[bpy.types.PoseBone]) -> bool:
        if pb is None or anc is None:
            return False
        cur = pb.parent
        while cur is not None:
            if cur == anc:
                return True
            cur = cur.parent
        return False

    chained_spine = bool(
        spine_fk_pbs
        and (
            hips_pb in spine_fk_pbs
            or chest_pb in spine_fk_pbs
            or (hips_pb is None and chest_pb is None)
            or _is_descendant(chest_pb, hips_pb)
        )
    )

    arm_fk_pbs: list[tuple[str, int, bpy.types.PoseBone, bpy.types.PoseBone, Optional[bpy.types.PoseBone], Optional[bpy.types.PoseBone]]] = []
    arm_ik_pbs: list[tuple[str, int, bpy.types.PoseBone]] = []
    if arm_mode == "FK_SWING":
        if prof is not None and arm_limbs:
            side_counts: dict[str, int] = {"L": 0, "R": 0, "": 0}
            for ar in arm_limbs:
                if len(ar.fk_bones) < 2:
                    continue
                ua = pbs.get(ar.fk_bones[0])
                fa = pbs.get(ar.fk_bones[1])
                ha = pbs.get(ar.fk_bones[2]) if len(ar.fk_bones) > 2 else None
                sh = _pb_opt(ar.shoulder_ctrl)
                if ua is not None and fa is not None:
                    skey = ar.side if ar.side in ("L", "R") else ""
                    pidx = side_counts[skey]
                    side_counts[skey] += 1
                    eff_side = ar.side or ("L" if (arm_world @ ua.bone.head_local).dot(left_world) >= 0.0 else "R")
                    arm_fk_pbs.append((eff_side, pidx, ua, fa, ha, sh))
                    for pb in (sh, ua, fa, ha):
                        if pb is not None and pb not in keyed_pbs:
                            keyed_pbs.append(pb)
        else:
            for side in ("L", "R"):
                ua = pbs.get(f"upper_arm_fk.{side}")
                fa = pbs.get(f"forearm_fk.{side}")
                ha = pbs.get(f"hand_fk.{side}")
                sh = pbs.get(f"shoulder.{side}")
                if ua is not None and fa is not None:
                    arm_fk_pbs.append((side, 0, ua, fa, ha, sh))
                    for pb in (sh, ua, fa, ha):
                        if pb is not None and pb not in keyed_pbs:
                            keyed_pbs.append(pb)
    elif arm_mode == "IK_SWING":
        if prof is not None and arm_limbs:
            side_counts = {"L": 0, "R": 0, "": 0}
            for ar in arm_limbs:
                hik = pbs.get(ar.end_ik)
                if hik is not None:
                    skey = ar.side if ar.side in ("L", "R") else ""
                    pidx = side_counts[skey]
                    side_counts[skey] += 1
                    eff_side = ar.side or ("L" if (arm_world @ hik.bone.head_local).dot(left_world) >= 0.0 else "R")
                    arm_ik_pbs.append((eff_side, pidx, hik))
                    if hik not in keyed_pbs:
                        keyed_pbs.append(hik)
        else:
            for side in ("L", "R"):
                hik = pbs.get(f"hand_ik.{side}")
                if hik is not None:
                    arm_ik_pbs.append((side, 0, hik))
                    if hik not in keyed_pbs:
                        keyed_pbs.append(hik)

    use_canon_local_roll = (prof is None) or bool(prof.is_canonical_22_layout)
    used_rust = False
    sampled_world_for_cache: dict[str, list[Matrix]] = {
        root_pb.name: [],
        foot_l.name: [],
        foot_r.name: [],
    }
    basis_records: dict[str, list[Matrix]] = {pb.name: [] for pb in keyed_pbs}

    if not used_rust:
        saved_bases = {pb.name: pb.matrix_basis.copy() for pb in arm_obj.pose.bones}
        for pb in arm_obj.pose.bones:
            pb.matrix_basis = Matrix.Identity(4)
        bpy.context.view_layer.update()

        rest_world = {
            pb.name: (arm_world @ pb.bone.matrix_local).copy() for pb in keyed_pbs
        }

        def _set_world_basis(pb: bpy.types.PoseBone, m_world: Matrix) -> Matrix:
            b = arm_obj.convert_space(
                pose_bone=pb, matrix=m_world, from_space="WORLD", to_space="LOCAL"
            )
            pb.matrix_basis = b
            basis_records[pb.name].append(b.copy())
            return b

        hips_follows_torso = _is_descendant(hips_pb, torso_pb)
        chest_follows_torso = _is_descendant(chest_pb, torso_pb)

        try:
            for k in range(cycle_frames + 1):
                for pb in keyed_pbs:
                    pb.matrix_basis = Matrix.Identity(4)
                bpy.context.view_layer.update()

                t = float(k) / float(cycle_frames)
                w2pi = 2.0 * math.pi * t

                _set_world_basis(root_pb, rest_world[root_pb.name])

                t_delta = Vector((0.0, 0.0, 0.0))
                if torso_pb is not None:
                    bob_z = -bob_amp * math.cos(2.0 * math.pi * (2.0 * (t - 0.10)))
                    sway_x = sway_amp * math.sin(2.0 * math.pi * (t - 0.08))
                    t_rest = rest_world[torso_pb.name]
                    t_pos = (
                        t_rest.translation
                        + up_world * (-needed_crouch + posture_z + bob_z)
                        + left_world * sway_x
                    )
                    t_rot = Matrix.Rotation(lean_rad, 3, right_world) @ t_rest.to_3x3()
                    _set_world_basis(torso_pb, Matrix.Translation(t_pos) @ t_rot.to_4x4())
                    bpy.context.view_layer.update()
                    t_delta = (arm_world @ torso_pb.matrix).translation - t_rest.translation

                hips_yaw = -hip_twist_rad * math.cos(w2pi)
                hips_roll = hip_tilt_rad * math.sin(2.0 * math.pi * (t - 0.05))
                chest_yaw = chest_twist_rad * math.cos(w2pi)
                chest_roll = -0.6 * hips_roll

                if chained_spine:
                    n_sp = len(spine_fk_pbs)
                    for s_i, spb in enumerate(spine_fk_pbs):
                        sp_cur = arm_world @ spb.matrix
                        if n_sp == 1:
                            yaw_i = chest_yaw
                            roll_i = chest_roll
                            pitch_i = lean_rad * 0.4
                        elif s_i == 0:
                            yaw_i = hips_yaw
                            roll_i = hips_roll
                            pitch_i = 0.0
                        else:
                            frac = 1.0 / float(max(1, n_sp - 1))
                            yaw_i = (chest_yaw - hips_yaw) * frac
                            roll_i = (chest_roll - hips_roll) * frac
                            pitch_i = lean_rad * 0.4 * frac
                        q_sp = (
                            Quaternion(up_world, yaw_i)
                            @ Quaternion(fwd_world, roll_i)
                            @ Quaternion(right_world, pitch_i)
                        ).to_matrix()
                        sp_pos = sp_cur.translation if _is_descendant(spb, torso_pb) else (rest_world[spb.name].translation + t_delta)
                        _set_world_basis(spb, Matrix.Translation(sp_pos) @ (q_sp @ sp_cur.to_3x3()).to_4x4())
                        bpy.context.view_layer.update()
                    # Ensure hips/chest if separate from spine_fks still get recorded cleanly
                    for extra_pb in (hips_pb, chest_pb):
                        if extra_pb is not None and extra_pb not in spine_fk_pbs:
                            ex_cur = arm_world @ extra_pb.matrix
                            _set_world_basis(extra_pb, ex_cur)
                else:
                    if hips_pb is not None:
                        h_rest = rest_world[hips_pb.name]
                        h_pos = (arm_world @ hips_pb.matrix).translation if hips_follows_torso else (h_rest.translation + t_delta)
                        q_hips = (
                            Quaternion(up_world, hips_yaw)
                            @ Quaternion(fwd_world, hips_roll)
                        ).to_matrix()
                        m_hips = Matrix.Translation(h_pos) @ (q_hips @ h_rest.to_3x3()).to_4x4()
                        _set_world_basis(hips_pb, m_hips)

                    if chest_pb is not None:
                        c_rest = rest_world[chest_pb.name]
                        c_pos = (arm_world @ chest_pb.matrix).translation if chest_follows_torso else (c_rest.translation + t_delta)
                        q_chest = (
                            Quaternion(up_world, chest_yaw)
                            @ Quaternion(fwd_world, chest_roll)
                            @ Quaternion(right_world, lean_rad * 0.4)
                        ).to_matrix()
                        m_chest = Matrix.Translation(c_pos) @ (q_chest @ c_rest.to_3x3()).to_4x4()
                        _set_world_basis(chest_pb, m_chest)

                    bpy.context.view_layer.update()

                if neck_pb is not None:
                    n_cur = arm_world @ neck_pb.matrix
                    q_n = (
                        Quaternion(up_world, -0.35 * chest_yaw)
                        @ Quaternion(right_world, -0.35 * lean_rad)
                    ).to_matrix()
                    m_n = Matrix.Translation(n_cur.translation) @ (q_n @ n_cur.to_3x3()).to_4x4()
                    _set_world_basis(neck_pb, m_n)
                    bpy.context.view_layer.update()

                if head_pb is not None:
                    hd_cur = arm_world @ head_pb.matrix
                    q_hd = (
                        Quaternion(up_world, -0.55 * chest_yaw)
                        @ Quaternion(right_world, -0.85 * lean_rad)
                    ).to_matrix()
                    m_hd = Matrix.Translation(hd_cur.translation) @ (q_hd @ hd_cur.to_3x3()).to_4x4()
                    _set_world_basis(head_pb, m_hd)

                foot_step_data = []
                for side, phase, foot_pb, heel_pb, toe_pb, sx in (
                    ("L", 0.0, foot_l, heel_l, toe_l, 1.0),
                    ("R", 0.5, foot_r, heel_r, toe_r, -1.0),
                ):
                    u = (t + phase) % 1.0
                    fwd_off, lift_z, heel_rx, toe_rx = _eval_human_foot_trajectory(
                        u, duty, stride, step_h, heel_strike_rad, heel_peel_rad
                    )
                    f_rest = rest_world[foot_pb.name]
                    f_pos = (
                        f_rest.translation
                        + fwd_world * fwd_off
                        + up_world * lift_z
                        + left_world * (sx * step_width_off)
                    )
                    yaw_sign = sx * toe_out_rad
                    f_rot = Matrix.Rotation(yaw_sign, 3, up_world) @ f_rest.to_3x3()
                    _set_world_basis(foot_pb, Matrix.Translation(f_pos) @ f_rot.to_4x4())
                    foot_step_data.append((foot_pb, heel_pb, toe_pb, heel_rx, toe_rx))

                bpy.context.view_layer.update()
                sampled_world_for_cache[root_pb.name].append((arm_world @ root_pb.matrix).copy())
                sampled_world_for_cache[foot_l.name].append((arm_world @ foot_l.matrix).copy())
                sampled_world_for_cache[foot_r.name].append((arm_world @ foot_r.matrix).copy())

                for _foot_pb, heel_pb, toe_pb, heel_rx, toe_rx in foot_step_data:
                    if heel_pb is not None:
                        if use_canon_local_roll:
                            b_heel = Euler((heel_rx, 0.0, 0.0), "ZXY").to_matrix().to_4x4()
                            heel_pb.matrix_basis = b_heel
                            basis_records[heel_pb.name].append(b_heel.copy())
                        else:
                            h_cur = arm_world @ heel_pb.matrix
                            h_rot = Matrix.Rotation(-heel_rx, 3, right_world) @ h_cur.to_3x3()
                            _set_world_basis(heel_pb, Matrix.Translation(h_cur.translation) @ h_rot.to_4x4())

                    if toe_pb is not None:
                        if use_canon_local_roll:
                            t_basis = Matrix.Rotation(-toe_rx, 4, "X")
                            toe_pb.matrix_basis = t_basis
                            basis_records[toe_pb.name].append(t_basis.copy())
                        else:
                            t_cur = arm_world @ toe_pb.matrix
                            t_rot = Matrix.Rotation(-toe_rx, 3, right_world) @ t_cur.to_3x3()
                            _set_world_basis(toe_pb, Matrix.Translation(t_cur.translation) @ t_rot.to_4x4())

                if arm_mode == "FK_SWING" and arm_fk_pbs:
                    for side, pidx, ua, fa, ha, sh in arm_fk_pbs:
                        pair_sign = 1.0 if (pidx % 2 == 0) else -1.0
                        sign_opp = (-1.0 if side == "L" else 1.0) * pair_sign
                        sx = 1.0 if side == "L" else -1.0

                        if sh is not None:
                            sh_cur = arm_world @ sh.matrix
                            sh_pitch = sign_opp * 0.12 * arm_swing_rad * math.cos(w2pi)
                            q_sh = Quaternion(up_world, -sx * sh_pitch).to_matrix()
                            _set_world_basis(
                                sh,
                                Matrix.Translation(sh_cur.translation) @ (q_sh @ sh_cur.to_3x3()).to_4x4(),
                            )
                            bpy.context.view_layer.update()

                        m_ua_ref = arm_world @ ua.matrix
                        cur_dir = (m_ua_ref.to_3x3() @ Vector((0.0, 1.0, 0.0))).normalized()
                        down_dir = (
                            up_world * (-math.cos(arm_spread_rad))
                            + left_world * (sx * math.sin(arm_spread_rad))
                        ).normalized()
                        q_down = cur_dir.rotation_difference(down_dir)

                        swing_ang = sign_opp * arm_swing_rad * math.cos(2.0 * math.pi * (t - 0.04))
                        q_swing = Quaternion(right_world, swing_ang)
                        yaw_in = -sx * 0.15 * max(0.0, swing_ang)
                        q_ua_total = Quaternion(up_world, yaw_in) @ q_swing @ q_down

                        m_ua_w = (
                            Matrix.Translation(m_ua_ref.translation)
                            @ (q_ua_total.to_matrix() @ m_ua_ref.to_3x3()).to_4x4()
                        )
                        _set_world_basis(ua, m_ua_w)
                        bpy.context.view_layer.update()

                        ua_cur_dir = ((arm_world @ ua.matrix).to_3x3() @ Vector((0.0, 1.0, 0.0))).normalized()
                        fa_cur = arm_world @ fa.matrix
                        fa_cur_dir = (fa_cur.to_3x3() @ Vector((0.0, 1.0, 0.0))).normalized()
                        rest_elbow = math.acos(max(-1.0, min(1.0, ua_cur_dir.dot(fa_cur_dir))))

                        fwd_factor = 0.5 + 0.5 * sign_opp * math.cos(2.0 * math.pi * (t - 0.09))
                        elbow_ang = elbow_base_rad + elbow_dyn_rad * fwd_factor
                        extra_elbow = max(-0.25, elbow_ang - rest_elbow)

                        q_fa = Quaternion(right_world, extra_elbow).to_matrix()
                        m_fa_w = (
                            Matrix.Translation(fa_cur.translation)
                            @ (q_fa @ fa_cur.to_3x3()).to_4x4()
                        )
                        _set_world_basis(fa, m_fa_w)
                        bpy.context.view_layer.update()

                        if ha is not None:
                            ha_cur = arm_world @ ha.matrix
                            wrist_follow = 0.08 * math.sin(2.0 * math.pi * (t - 0.12)) * sign_opp
                            q_ha = Quaternion(right_world, wrist_follow).to_matrix()
                            m_ha_w = (
                                Matrix.Translation(ha_cur.translation)
                                @ (q_ha @ ha_cur.to_3x3()).to_4x4()
                            )
                            _set_world_basis(ha, m_ha_w)

                elif arm_mode == "IK_SWING" and arm_ik_pbs:
                    reach_sc = leg_len / 0.99
                    for side, pidx, hik in arm_ik_pbs:
                        pair_sign = 1.0 if (pidx % 2 == 0) else -1.0
                        sign_opp = (-1.0 if side == "L" else 1.0) * pair_sign
                        sx = 1.0 if side == "L" else -1.0
                        h_rest = rest_world[hik.name]
                        swing_y = sign_opp * 0.28 * arm_swing_mult * reach_sc * math.cos(2.0 * math.pi * (t - 0.04))
                        arc_z = 0.05 * reach_sc * (swing_y / max(0.05 * reach_sc, 0.28 * arm_swing_mult * reach_sc)) ** 2
                        hip_side_w = (
                            arm_world.translation
                            + Vector((t_delta.x, t_delta.y, t_delta.z * 0.5))
                            + left_world * (0.24 * sx * reach_sc)
                            + up_world * (0.94 * leg_len + arc_z)
                            + fwd_world * swing_y
                        )
                        q_hand = Quaternion(right_world, 0.4 * sign_opp * arm_swing_rad * math.cos(w2pi))
                        m_hik = (
                            Matrix.Translation(hip_side_w)
                            @ (q_hand.to_matrix() @ h_rest.to_3x3()).to_4x4()
                        )
                        _set_world_basis(hik, m_hik)
        finally:
            for pb in arm_obj.pose.bones:
                if pb.name in saved_bases:
                    pb.matrix_basis = saved_bases[pb.name]
            bpy.context.view_layer.update()

    keep_bones = {pb.name for pb in keyed_pbs}
    for fc in list(bag.fcurves):
        bn, sfx = compat.extract_pose_bone_from_data_path(fc.data_path)
        if (bn, fc.array_index) == (None, 0):
            continue
        if (fc.data_path, fc.array_index) in prop_keys:
            continue
        if bn not in keep_bones or sfx not in compat.TRANSFORM_SUFFIXES:
            bag.fcurves.remove(fc)

    interp = "LINEAR" if used_rust else "BEZIER"
    for pb in keyed_pbs:
        compat.decompose_and_write_bone_matrices(
            bag,
            pb,
            frames,
            basis_records[pb.name],
            interpolation=interp,
            skip_zero_location=True,
        )

    action["_fw_src_ver"] = int(action.get("_fw_src_ver", 0)) + 1
    action["_fw_fcurves_dirty"] = 0

    if assign_as_source:
        live_handlers.push_suppress()
        try:
            setup.source_action = action
        finally:
            live_handlers.pop_suppress()

    if sampled_world_for_cache is not None:
        footwork_solver.prime_cycle_cache_from_synthesis(
            scene=scene,
            arm_obj=arm_obj,
            setup=setup,
            source_action=action,
            sampled_world=sampled_world_for_cache,
            src_start=1,
            src_end=1 + cycle_frames,
            fwd_arm=fwd_arm,
            fwd_ref_world=fwd_world,
            cache_name=prime_cache_name,
        )

    return action


def _ensure_rigify_enabled() -> None:
    if "rigify" not in bpy.context.preferences.addons:
        bpy.ops.preferences.addon_enable(module="rigify")


def convert_metarig_to_rigify_human(
    context: bpy.types.Context,
    metarig_obj: bpy.types.Object,
) -> bpy.types.Object:
    """Generate a Rigify rig from ``metarig_obj``, remove the metarig, and select controls."""
    _ensure_rigify_enabled()
    if context.active_object is not None and context.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")

    for ob in context.view_layer.objects:
        if ob is not None:
            ob.select_set(False)
    metarig_obj.select_set(True)
    context.view_layer.objects.active = metarig_obj

    bpy.ops.pose.rigify_generate()
    rig = context.active_object
    if rig is None or rig == metarig_obj:
        raise RuntimeError("Rigify generation did not produce a rig object.")

    # Cleanly remove temporary metarig so only the generated Rigify rig remains
    metarig_data = metarig_obj.data
    bpy.data.objects.remove(metarig_obj, do_unlink=True)
    if metarig_data is not None and metarig_data.users == 0:
        bpy.data.armatures.remove(metarig_data)

    for ob in context.view_layer.objects:
        if ob is not None:
            ob.select_set(False)
    rig.select_set(True)
    context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="POSE")

    for pb in rig.pose.bones:
        pb.select = False
    prof = rigify_custom.inspect_rigify_profile(rig)
    sel_names: list[str] = []
    if prof is not None:
        sel_names.extend(lg.end_ik for lg in prof.leg_limbs)
        if prof.root:
            sel_names.append(prof.root)
    else:
        sel_names.extend(("foot_ik.L", "foot_ik.R", "root"))
    for bname in sel_names:
        if bname in rig.pose.bones:
            rig.pose.bones[bname].select = True
    root_sel = prof.root if (prof is not None and prof.root) else "root"
    if root_sel in rig.data.bones:
        rig.data.bones.active = rig.data.bones[root_sel]

    bpy.context.view_layer.update()
    return rig


def spawn_rigify_human_rig(context: bpy.types.Context) -> bpy.types.Object:
    """Add Blender's Rigify Human Metarig, generate the full rig, and select feet + root."""
    _ensure_rigify_enabled()
    if context.active_object is not None and context.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")

    before_objs = set(bpy.data.objects)
    bpy.ops.object.armature_human_metarig_add()
    new_objs = [o for o in bpy.data.objects if o not in before_objs]
    metarig = context.active_object or (new_objs[0] if new_objs else None)
    if metarig is None or metarig.type != "ARMATURE":
        raise RuntimeError("Failed to add Rigify Human Metarig.")

    return convert_metarig_to_rigify_human(context, metarig)


def spawn_rigify_quadruped_rig(context: bpy.types.Context) -> bpy.types.Object:
    """Add Blender's Rigify Wolf Metarig (or Basic Quadruped), generate, and select feet + root."""
    _ensure_rigify_enabled()
    if context.active_object is not None and context.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")

    before_objs = set(bpy.data.objects)
    if hasattr(bpy.ops.object, "armature_wolf_metarig_add"):
        bpy.ops.object.armature_wolf_metarig_add()
    elif hasattr(bpy.ops.object, "armature_basic_quadruped_metarig_add"):
        bpy.ops.object.armature_basic_quadruped_metarig_add()
    else:
        raise RuntimeError("No Rigify quadruped metarig operator available.")
    new_objs = [o for o in bpy.data.objects if o not in before_objs]
    metarig = context.active_object or (new_objs[0] if new_objs else None)
    if metarig is None or metarig.type != "ARMATURE":
        raise RuntimeError("Failed to add Rigify Quadruped Metarig.")

    return convert_metarig_to_rigify_human(context, metarig)
