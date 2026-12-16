# SPDX-License-Identifier: GPL-3.0-or-later
"""Dedicated Rigify Human Rig biomechanics walk generator and Rigify spawner."""

from __future__ import annotations

import math
from typing import Optional

import bpy
from mathutils import Euler, Matrix, Quaternion, Vector

from . import compat, rig_analyzer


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


def configure_rigify_limb_switches(
    arm_obj: bpy.types.Object,
    channelbag,
    frames: list[float],
    arm_mode: str = "FK_SWING",
    disable_ik_stretch: bool = True,
) -> None:
    """Set and key ``CONSTANT`` Rigify IK/FK, parent, and IK_Stretch custom properties."""
    if not frames:
        return
    pbs = arm_obj.pose.bones
    first_f = [frames[0], frames[-1]] if len(frames) > 1 else [frames[0]]

    for side in ("L", "R"):
        tp = pbs.get(f"thigh_parent.{side}")
        if tp is not None:
            if "IK_FK" in tp:
                tp["IK_FK"] = 0.0
                compat.write_fcurve_samples(
                    channelbag,
                    compat.pose_bone_data_path(tp.name, '["IK_FK"]'),
                    0,
                    first_f,
                    [0.0] * len(first_f),
                    group_name=tp.name,
                    interpolation="CONSTANT",
                )
            if "IK_parent" in tp:
                tp["IK_parent"] = 1  # root
                compat.write_fcurve_samples(
                    channelbag,
                    compat.pose_bone_data_path(tp.name, '["IK_parent"]'),
                    0,
                    first_f,
                    [1.0] * len(first_f),
                    group_name=tp.name,
                    interpolation="CONSTANT",
                )
            if disable_ik_stretch and "IK_Stretch" in tp:
                tp["IK_Stretch"] = 0.0
                compat.write_fcurve_samples(
                    channelbag,
                    compat.pose_bone_data_path(tp.name, '["IK_Stretch"]'),
                    0,
                    first_f,
                    [0.0] * len(first_f),
                    group_name=tp.name,
                    interpolation="CONSTANT",
                )

        ap = pbs.get(f"upper_arm_parent.{side}")
        if ap is not None and arm_mode in ("FK_SWING", "IK_SWING"):
            ik_fk_val = 1.0 if arm_mode == "FK_SWING" else 0.0
            if "IK_FK" in ap:
                ap["IK_FK"] = ik_fk_val
                compat.write_fcurve_samples(
                    channelbag,
                    compat.pose_bone_data_path(ap.name, '["IK_FK"]'),
                    0,
                    first_f,
                    [ik_fk_val] * len(first_f),
                    group_name=ap.name,
                    interpolation="CONSTANT",
                )
            if arm_mode == "IK_SWING" and "IK_parent" in ap:
                ap["IK_parent"] = 2  # torso
                compat.write_fcurve_samples(
                    channelbag,
                    compat.pose_bone_data_path(ap.name, '["IK_parent"]'),
                    0,
                    first_f,
                    [2.0] * len(first_f),
                    group_name=ap.name,
                    interpolation="CONSTANT",
                )


def generate_rigify_human_walk_action(
    scene: bpy.types.Scene,
    arm_obj: bpy.types.Object,
    setup,
    action_name: Optional[str] = None,
    assign_as_source: bool = True,
) -> bpy.types.Action:
    """Generate a full-body anatomical walk cycle tailored to a Rigify Human Rig."""
    pbs = arm_obj.pose.bones
    root_pb = pbs.get(setup.root_bone or "root") or pbs["root"]
    torso_pb = pbs.get("torso")
    hips_pb = pbs.get("hips")
    chest_pb = pbs.get("chest")
    neck_pb = pbs.get("neck")
    head_pb = pbs.get("head")

    foot_l = pbs.get("foot_ik.L")
    foot_r = pbs.get("foot_ik.R")
    if foot_l is None or foot_r is None:
        raise ValueError("Rigify foot_ik.L / foot_ik.R controls not found.")

    heel_l = pbs.get("foot_heel_ik.L")
    heel_r = pbs.get("foot_heel_ik.R")
    toe_l = pbs.get("toe_ik.L")
    toe_r = pbs.get("toe_ik.R")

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

    # Measure actual un-subdivided limb dimensions (avoid DEF-* B-bone half segments)
    thigh_l = pbs.get("ORG-thigh.L") or pbs.get("thigh_fk.L") or pbs.get("thigh_ik.L")
    shin_l = pbs.get("ORG-shin.L") or pbs.get("shin_fk.L") or pbs.get("MCH-shin_ik.L")
    if thigh_l is not None and shin_l is not None:
        leg_len = (
            (arm_world @ thigh_l.bone.tail_local - arm_world @ thigh_l.bone.head_local).length
            + (arm_world @ shin_l.bone.tail_local - arm_world @ shin_l.bone.head_local).length
        )
        hip_z = (arm_world @ thigh_l.bone.head_local).z
        ankle_z = (arm_world @ foot_l.bone.head_local).z
        rest_leg_span = max(0.2, hip_z - ankle_z)
    else:
        leg_len = 0.99
        rest_leg_span = 0.985

    stride = float(setup.stride_length) * p["stride_scale"]
    step_h = float(setup.step_height) * p["lift_scale"]
    bob_amp = max(float(setup.hip_bob), p["bob"] * (leg_len / 0.99))
    sway_amp = max(float(setup.hip_sway), p["sway"] * (leg_len / 0.99))

    # Geometric crouch so extended contact stance never straight-leg pops!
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

    lean_rad = math.radians(
        getattr(setup, "torso_lean_deg", p["lean_deg"])
        if preset_name in ("AUTO", "BIPED_WALK")
        else p["lean_deg"]
    )
    hip_tilt_rad = math.radians(p["hip_tilt_deg"])
    hip_twist_rad = math.radians(p["hip_twist_deg"])
    chest_twist_rad = math.radians(p["chest_twist_deg"])

    arm_swing_mult = float(getattr(setup, "arm_swing_amount", 1.0))
    arm_spread_rad = math.radians(float(getattr(setup, "arm_spread_deg", 9.0)))
    arm_swing_rad = math.radians(p["arm_swing_deg"]) * arm_swing_mult
    elbow_base_rad = math.radians(p["elbow_base_deg"])
    elbow_dyn_rad = math.radians(p["elbow_dyn_deg"]) * arm_swing_mult

    roll_mult = float(getattr(setup, "foot_roll_amount", 1.0))
    heel_strike_rad = math.radians(p["heel_strike_deg"]) * roll_mult
    heel_peel_rad = math.radians(p["heel_peel_deg"]) * roll_mult

    step_width_off = float(getattr(setup, "step_width_offset", 0.0))
    toe_out_rad = math.radians(float(getattr(setup, "toe_out_deg", 5.0)))

    action_name = action_name or f"FW_SrcWalk_{arm_obj.name}"
    action, _slot, bag = compat.ensure_object_action(
        arm_obj, action_name, clear_existing=True, use_fake_user=True
    )

    cycle_frames = max(8, int(setup.cycle_frames))
    frames = [float(1 + k) for k in range(cycle_frames + 1)]

    configure_rigify_limb_switches(
        arm_obj,
        bag,
        frames,
        arm_mode=arm_mode,
        disable_ik_stretch=disable_stretch,
    )

    # Collect bones to key
    keyed_pbs: list[bpy.types.PoseBone] = [root_pb]
    for pb in (torso_pb, hips_pb, chest_pb, neck_pb, head_pb, foot_l, foot_r, heel_l, heel_r, toe_l, toe_r):
        if pb is not None and pb not in keyed_pbs:
            keyed_pbs.append(pb)

    arm_fk_pbs: list[tuple[str, bpy.types.PoseBone, bpy.types.PoseBone, Optional[bpy.types.PoseBone], Optional[bpy.types.PoseBone]]] = []
    arm_ik_pbs: list[tuple[str, bpy.types.PoseBone]] = []
    if arm_mode == "FK_SWING":
        for side in ("L", "R"):
            ua = pbs.get(f"upper_arm_fk.{side}")
            fa = pbs.get(f"forearm_fk.{side}")
            ha = pbs.get(f"hand_fk.{side}")
            sh = pbs.get(f"shoulder.{side}")
            if ua is not None and fa is not None:
                arm_fk_pbs.append((side, ua, fa, ha, sh))
                for pb in (sh, ua, fa, ha):
                    if pb is not None and pb not in keyed_pbs:
                        keyed_pbs.append(pb)
    elif arm_mode == "IK_SWING":
        for side in ("L", "R"):
            hik = pbs.get(f"hand_ik.{side}")
            if hik is not None:
                arm_ik_pbs.append((side, hik))
                if hik not in keyed_pbs:
                    keyed_pbs.append(hik)

    saved_bases = {pb.name: pb.matrix_basis.copy() for pb in arm_obj.pose.bones}
    for pb in arm_obj.pose.bones:
        pb.matrix_basis = Matrix.Identity(4)
    bpy.context.view_layer.update()

    rest_world = {
        pb.name: (arm_world @ pb.bone.matrix_local).copy() for pb in keyed_pbs
    }

    basis_records: dict[str, list[Matrix]] = {pb.name: [] for pb in keyed_pbs}

    def _set_world_basis(pb: bpy.types.PoseBone, m_world: Matrix) -> Matrix:
        b = arm_obj.convert_space(
            pose_bone=pb, matrix=m_world, from_space="WORLD", to_space="LOCAL"
        )
        pb.matrix_basis = b
        basis_records[pb.name].append(b.copy())
        return b

    try:
        for k in range(cycle_frames + 1):
            for pb in keyed_pbs:
                pb.matrix_basis = Matrix.Identity(4)
            bpy.context.view_layer.update()

            t = float(k) / float(cycle_frames)
            w2pi = 2.0 * math.pi * t

            # 1. Root stays at rest in place
            _set_world_basis(root_pb, rest_world[root_pb.name])

            # 2. Torso: crouch, vertical bob, lateral weight shift, forward lean
            t_delta = Vector((0.0, 0.0, 0.0))
            if torso_pb is not None:
                bob_z = -bob_amp * math.cos(2.0 * math.pi * (2.0 * (t - 0.10)))
                sway_x = sway_amp * math.sin(2.0 * math.pi * (t - 0.08))
                t_rest = rest_world[torso_pb.name]
                t_pos = (
                    t_rest.translation
                    + up_world * (-needed_crouch + bob_z)
                    + left_world * sway_x
                )
                t_rot = Matrix.Rotation(lean_rad, 3, right_world) @ t_rest.to_3x3()
                _set_world_basis(torso_pb, Matrix.Translation(t_pos) @ t_rot.to_4x4())
                bpy.context.view_layer.update()
                t_delta = (arm_world @ torso_pb.matrix).translation - t_rest.translation

            # 3. Hips: lateral drop toward swing side + pelvic yaw
            hips_yaw = -hip_twist_rad * math.cos(w2pi)
            hips_roll = hip_tilt_rad * math.sin(2.0 * math.pi * (t - 0.05))
            if hips_pb is not None:
                h_rest = rest_world[hips_pb.name]
                h_pos = h_rest.translation + t_delta
                q_hips = (
                    Quaternion(up_world, hips_yaw)
                    @ Quaternion(fwd_world, hips_roll)
                ).to_matrix()
                m_hips = Matrix.Translation(h_pos) @ (q_hips @ h_rest.to_3x3()).to_4x4()
                _set_world_basis(hips_pb, m_hips)

            # 4. Chest: counter-twist and counter-roll
            chest_yaw = chest_twist_rad * math.cos(w2pi)
            chest_roll = -0.6 * hips_roll
            if chest_pb is not None:
                c_rest = rest_world[chest_pb.name]
                c_pos = c_rest.translation + t_delta
                q_chest = (
                    Quaternion(up_world, chest_yaw)
                    @ Quaternion(fwd_world, chest_roll)
                    @ Quaternion(right_world, lean_rad * 0.4)
                ).to_matrix()
                m_chest = Matrix.Translation(c_pos) @ (q_chest @ c_rest.to_3x3()).to_4x4()
                _set_world_basis(chest_pb, m_chest)

            bpy.context.view_layer.update()

            # 5. Neck & Head stabilization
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

            # 6. Feet IK + Foot-Heel Rocker + Toe IK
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

                if heel_pb is not None:
                    b_heel = Euler((heel_rx, 0.0, 0.0), "ZXY").to_matrix().to_4x4()
                    heel_pb.matrix_basis = b_heel
                    basis_records[heel_pb.name].append(b_heel.copy())

                if toe_pb is not None:
                    t_basis = Matrix.Rotation(-toe_rx, 4, "X")
                    toe_pb.matrix_basis = t_basis
                    basis_records[toe_pb.name].append(t_basis.copy())

            # 7. Arms (opposing leg swing!)
            if arm_mode == "FK_SWING" and arm_fk_pbs:
                for side, ua, fa, ha, sh in arm_fk_pbs:
                    sign_opp = -1.0 if side == "L" else 1.0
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

                    # upper_arm_fk basis is Identity here -> m_ua_ref has chest/shoulder pose + rest arm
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

                    # Measure current rest elbow angle so total bend equals elbow_ang cleanly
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
                for side, hik in arm_ik_pbs:
                    sign_opp = -1.0 if side == "L" else 1.0
                    sx = 1.0 if side == "L" else -1.0
                    h_rest = rest_world[hik.name]
                    swing_y = sign_opp * 0.28 * arm_swing_mult * math.cos(2.0 * math.pi * (t - 0.04))
                    arc_z = 0.05 * (swing_y / max(0.05, 0.28 * arm_swing_mult)) ** 2
                    hip_side_w = (
                        arm_world.translation
                        + Vector((t_delta.x, t_delta.y, t_delta.z * 0.5))
                        + left_world * (0.24 * sx * (leg_len / 0.99))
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

    for pb in keyed_pbs:
        compat.decompose_and_write_bone_matrices(
            bag, pb, frames, basis_records[pb.name], interpolation="BEZIER"
        )

    if assign_as_source:
        setup.source_action = action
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

    for ob in context.scene.objects:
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

    for ob in context.scene.objects:
        ob.select_set(False)
    rig.select_set(True)
    context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="POSE")

    for pb in rig.pose.bones:
        pb.select = False
    for bname in ("foot_ik.L", "foot_ik.R", "root"):
        if bname in rig.pose.bones:
            rig.pose.bones[bname].select = True
    if "root" in rig.data.bones:
        rig.data.bones.active = rig.data.bones["root"]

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
