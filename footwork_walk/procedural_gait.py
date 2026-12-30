# SPDX-License-Identifier: GPL-3.0-or-later
"""Procedural biped/quadruped/multi-leg walk cycle generator and demo rigs."""

from __future__ import annotations

import math
from typing import Optional

import bpy
import numpy as np
from mathutils import Matrix, Vector

from . import compat, rig_analyzer, rigify_custom, rust_backend


_GAIT_PARAMS = {
    "BIPED_WALK": {"duty": 0.60, "pitch_amp": 0.14},
    "HUMAN_STRUT": {"duty": 0.58, "pitch_amp": 0.16},
    "BIPED_RUN": {"duty": 0.36, "pitch_amp": 0.22},
    "BIPED_SNEAK": {"duty": 0.72, "pitch_amp": 0.08},
    "QUAD_WALK": {"duty": 0.72, "pitch_amp": 0.12},
    "QUAD_TROT": {"duty": 0.46, "pitch_amp": 0.18},
    "MULTI_ALT": {"duty": 0.58, "pitch_amp": 0.10},
}


def resolve_gait_preset(gait_preset: str, n_feet: int) -> str:
    """Resolve ``'AUTO'`` into a concrete gait preset based on foot count."""
    if gait_preset != "AUTO":
        return gait_preset
    if n_feet == 4:
        return "QUAD_WALK"
    if n_feet == 2:
        return "BIPED_WALK"
    return "MULTI_ALT"


def compute_foot_phases(
    arm_obj: bpy.types.Object,
    foot_pbs: list[bpy.types.PoseBone],
    fwd_arm: Vector,
    preset: str,
) -> list[float]:
    """Assign normalized ``[0, 1)`` gait phase offsets to sorted ``foot_pbs``."""
    n = len(foot_pbs)
    if n == 0:
        return []
    if n == 1:
        return [0.0]

    fwd = Vector((fwd_arm.x, fwd_arm.y, 0.0))
    if fwd.length_squared < 1e-8:
        fwd = Vector((0.0, -1.0, 0.0))
    else:
        fwd.normalize()
    right = fwd.cross(Vector((0.0, 0.0, 1.0)))

    # Order indices front-to-back
    indexed = list(enumerate(foot_pbs))
    indexed.sort(key=lambda item: -float(item[1].bone.head_local.dot(fwd)))

    phases = [0.0] * n

    if preset in ("QUAD_WALK", "QUAD_TROT") and n == 4:
        front_pair = sorted(
            indexed[:2], key=lambda item: float(item[1].bone.head_local.dot(right))
        )
        rear_pair = sorted(
            indexed[2:], key=lambda item: float(item[1].bone.head_local.dot(right))
        )
        fl_idx, fr_idx = front_pair[0][0], front_pair[1][0]
        rl_idx, rr_idx = rear_pair[0][0], rear_pair[1][0]
        if preset == "QUAD_WALK":
            # 4-beat lateral sequence horse walk: RL -> FL -> RR -> FR
            phases[rl_idx] = 0.00
            phases[fl_idx] = 0.25
            phases[rr_idx] = 0.50
            phases[fr_idx] = 0.75
        else:
            # 2-beat diagonal trot: (FL + RR) vs (FR + RL)
            phases[fl_idx] = 0.00
            phases[rr_idx] = 0.00
            phases[fr_idx] = 0.50
            phases[rl_idx] = 0.50
        return phases

    if preset in ("BIPED_WALK", "HUMAN_STRUT", "BIPED_RUN", "BIPED_SNEAK") and n == 2:
        pair = sorted(
            indexed, key=lambda item: float(item[1].bone.head_local.dot(right))
        )
        phases[pair[0][0]] = 0.0
        phases[pair[1][0]] = 0.5
        return phases

    # Multi-legged alternating wave/tripod gait grouped front-to-back in L/R pairs
    for rank, (orig_idx, pb) in enumerate(indexed):
        pair_idx = rank // 2
        side_slot = 0 if float(pb.bone.head_local.dot(right)) < 0.0 else 1
        if rank % 2 == 1 and side_slot == (
            0 if float(indexed[rank - 1][1].bone.head_local.dot(right)) < 0.0 else 1
        ):
            side_slot = 1 - side_slot
        phases[orig_idx] = (0.5 * ((pair_idx + side_slot) % 2)) % 1.0
    return phases


def _eval_foot_cycle_offset(
    u: float,
    duty: float,
    stride: float,
    step_height: float,
    pitch_amp: float,
) -> tuple[float, float, float]:
    """Evaluate ``(forward_offset, lift_z, pitch_rad)`` at cycle phase ``u in [0, 1)``."""
    if u < duty:
        s = u / max(duty, 1e-5)
        fwd_off = (0.5 - s) * stride
        lift = 0.0
        if s < 0.16:
            pitch = pitch_amp * (1.0 - s / 0.16)
        elif s > 0.80:
            pitch = -pitch_amp * ((s - 0.80) / 0.20)
        else:
            pitch = 0.0
        return fwd_off, lift, pitch

    w = (u - duty) / max(1.0 - duty, 1e-5)
    # C1 Hermite progression from -0.5*stride to +0.5*stride
    slope_ratio = min(0.6, (1.0 - duty) / max(duty, 0.2))
    m = -slope_ratio * stride
    w2 = w * w
    w3 = w2 * w
    h00 = 2.0 * w3 - 3.0 * w2 + 1.0
    h10 = w3 - 2.0 * w2 + w
    h01 = -2.0 * w3 + 3.0 * w2
    h11 = w3 - w2
    fwd_off = h00 * (-0.5 * stride) + h10 * m + h01 * (0.5 * stride) + h11 * m

    lift = step_height * (math.sin(math.pi * w) ** 1.25)
    # Transition smoothly from toe-off pitch (-pitch_amp) to heel-strike (+pitch_amp)
    pitch = pitch_amp * (-math.cos(math.pi * w))
    return fwd_off, lift, pitch


def _find_associated_pole(
    arm_obj: bpy.types.Object,
    foot_pb: bpy.types.PoseBone,
) -> Optional[tuple[bpy.types.PoseBone, list[bpy.types.PoseBone]]]:
    """Return ``(pole_pb, chain_pbs)`` if an IK constraint targets ``foot_pb``."""
    for pb in arm_obj.pose.bones:
        for c in pb.constraints:
            if c.type == "IK" and c.target == arm_obj and c.subtarget == foot_pb.name:
                if c.pole_target == arm_obj and c.pole_subtarget in arm_obj.pose.bones:
                    pole_pb = arm_obj.pose.bones[c.pole_subtarget]
                    chain = [pb]
                    cur = pb.parent
                    for _ in range(max(0, (c.chain_count or 2) - 1)):
                        if cur is not None:
                            chain.append(cur)
                            cur = cur.parent
                    return pole_pb, chain
    return None


def generate_procedural_walk_action(
    scene: bpy.types.Scene,
    arm_obj: bpy.types.Object,
    setup,
    action_name: Optional[str] = None,
    assign_as_source: bool = True,
    prime_cache_name: Optional[str] = None,
    write_action_fcurves: bool = True,
) -> bpy.types.Action:
    """Create/overwrite an in-place cyclic walk Slotted Action for ``arm_obj``.

    ``action_name`` overrides the default ``FW_SrcWalk_<rig>`` name (used for gait
    variants). When ``assign_as_source`` is False, ``setup.source_action`` is left untouched.
    """
    rigify_prof = rigify_custom.inspect_rigify_profile(arm_obj)
    if rigify_prof is not None and rigify_prof.is_biped:
        from . import rigify_human

        return rigify_human.generate_rigify_human_walk_action(
            scene,
            arm_obj,
            setup,
            action_name=action_name,
            assign_as_source=assign_as_source,
            prime_cache_name=prime_cache_name,
            write_action_fcurves=write_action_fcurves,
            profile=rigify_prof,
        )

    from . import footwork_solver, live_handlers

    root_pb = arm_obj.pose.bones.get(setup.root_bone)
    if root_pb is None:
        raise ValueError("Root bone is not assigned or missing from armature.")

    foot_pbs = [
        arm_obj.pose.bones[slot.bone_name]
        for slot in setup.foot_bones
        if slot.bone_name in arm_obj.pose.bones
    ]
    if not foot_pbs:
        raise ValueError("No valid foot bones assigned.")

    fwd_arm = rig_analyzer.detect_forward_axis_armature(
        arm_obj, root_pb, foot_pbs, setup.forward_axis
    )
    arm_world = arm_obj.matrix_world.copy()
    fwd_world = (arm_world.to_3x3() @ fwd_arm)
    fwd_world.z = 0.0
    if fwd_world.length_squared < 1e-8:
        fwd_world = Vector((0.0, -1.0, 0.0))
    else:
        fwd_world.normalize()
    up_world = Vector((0.0, 0.0, 1.0))
    right_world = fwd_world.cross(up_world).normalized()

    preset = resolve_gait_preset(setup.gait_preset, len(foot_pbs))
    params = _GAIT_PARAMS.get(preset, _GAIT_PARAMS["BIPED_WALK"])
    duty = params["duty"]
    pitch_amp = params["pitch_amp"]

    phases = compute_foot_phases(arm_obj, foot_pbs, fwd_arm, preset)

    pelvis_pb: Optional[bpy.types.PoseBone] = None
    if setup.pelvis_bone and setup.pelvis_bone in arm_obj.pose.bones:
        pelvis_pb = arm_obj.pose.bones[setup.pelvis_bone]
    elif rigify_prof is not None and rigify_prof.torso and rigify_prof.torso in arm_obj.pose.bones:
        pelvis_pb = arm_obj.pose.bones[rigify_prof.torso]
    else:
        detected = rig_analyzer.auto_detect_rig_controls(arm_obj)
        pelvis_pb = detected.get("pelvis")

    pole_infos = []
    seen_poles: set[str] = set()
    for i, fpb in enumerate(foot_pbs):
        found = _find_associated_pole(arm_obj, fpb)
        if found is not None:
            pole_pb, _chain = found
            if pole_pb.name not in seen_poles and pole_pb != root_pb and pole_pb != pelvis_pb:
                seen_poles.add(pole_pb.name)
                pole_infos.append((i, fpb, pole_pb))

    action_name = action_name or f"FW_SrcWalk_{arm_obj.name}"
    action, _slot, bag = compat.ensure_object_action(
        arm_obj, action_name, clear_existing=False, use_fake_user=True
    )

    tracked_pbs = [root_pb]
    has_pelvis = pelvis_pb is not None and pelvis_pb != root_pb
    if has_pelvis:
        tracked_pbs.append(pelvis_pb)
    tracked_pbs.extend(foot_pbs)
    tracked_pbs.extend([p[2] for p in pole_infos])

    cycle_frames = max(8, int(setup.cycle_frames))
    frames = [float(1 + k) for k in range(cycle_frames + 1)]

    prop_keys: set[tuple[str, int]] = set()
    prop_specs: list[tuple[str, int, str, float]] = []
    if rigify_prof is not None:
        prop_keys, prop_specs = rigify_custom.configure_profile_limb_switches(
            arm_obj,
            rigify_prof,
            bag,
            frames,
            arm_mode="KEEP",
            disable_ik_stretch=bool(getattr(setup, "rigify_disable_ik_stretch", True)),
            write_fcurves=False,
            return_specs=True,
            action=action,
        )
    stride = float(setup.stride_length)
    step_h = float(setup.step_height)
    bob_amp = float(setup.hip_bob)
    sway_amp = float(setup.hip_sway)
    crouch_off = float(getattr(setup, "crouch_offset", 0.0))
    spine_twist_mult = float(getattr(setup, "spine_twist_amount", 1.0))

    used_rust = False
    sampled_world_for_cache: Optional[dict[str, list[Matrix]]] = None
    foot_names = [pb.name for pb in foot_pbs]
    primary_names = [root_pb.name] + foot_names
    sib_candidates = [pb.name for pb in tracked_pbs if pb.name not in set(primary_names)]

    if rust_backend.is_available():
        space_info, moves_with_root = footwork_solver._get_cached_bone_spaces(
            scene,
            arm_obj,
            root_pb,
            primary_names,
            sib_candidates,
            source_action=None,
            force_reanalyze=False,
        )
        has_complex = any(
            (pb.name in space_info and space_info[pb.name].mode == "COMPLEX_DEPSGRAPH")
            for pb in tracked_pbs
        )
        if not has_complex:
            nb = len(tracked_pbs)
            rest_w_arr = np.empty((nb, 4, 4), dtype=np.float64)
            parent_off_arr = np.empty((nb, 4, 4), dtype=np.float64)
            follows_root_list: list[bool] = []
            root_local_inv = root_pb.bone.matrix_local.inverted()

            for bi, pb in enumerate(tracked_pbs):
                rest_w_arr[bi] = np.array(arm_world @ pb.bone.matrix_local, dtype=np.float64)
                if bi == 0:
                    po = space_info[pb.name].parent_offset.inverted()
                    parent_off_arr[bi] = np.array(po, dtype=np.float64)
                    follows_root_list.append(False)
                else:
                    bs = space_info.get(pb.name)
                    if bs is not None:
                        follows_root_list.append(bs.mode == "FOLLOWS_ROOT")
                        parent_off_arr[bi] = np.array(bs.parent_offset, dtype=np.float64)
                    else:
                        fr = footwork_solver._depends_on_bone(arm_obj, pb, root_pb) or (
                            pb.name in moves_with_root
                        )
                        follows_root_list.append(fr)
                        po_m = (
                            root_local_inv @ pb.bone.matrix_local
                            if fr
                            else pb.bone.matrix_local
                        )
                        parent_off_arr[bi] = np.array(po_m, dtype=np.float64)

            p_off_idx = 1 if has_pelvis else 0
            nf = len(foot_pbs)
            feet_fr = follows_root_list[1 + p_off_idx : 1 + p_off_idx + nf]
            poles_fr = follows_root_list[1 + p_off_idx + nf :]
            pelvis_fr = follows_root_list[1] if has_pelvis else False
            pole_fidx = [p[0] for p in pole_infos]

            synth = rust_backend.synthesize_generic_cycle_rust(
                arm_world=np.array(arm_world, dtype=np.float64),
                fwd_world=np.array([fwd_world.x, fwd_world.y, fwd_world.z], dtype=np.float64),
                duty=duty,
                pitch_amp=pitch_amp,
                cycle_frames=cycle_frames,
                stride=stride,
                step_h=step_h,
                bob_amp=bob_amp,
                sway_amp=sway_amp,
                n_feet=nf,
                n_poles=len(pole_infos),
                has_pelvis=has_pelvis,
                pelvis_follows_root=pelvis_fr,
                feet_follow_root=feet_fr,
                poles_follow_root=poles_fr,
                pole_foot_idx=pole_fidx,
                foot_phases=phases,
                rest_world=rest_w_arr,
                parent_offsets=parent_off_arr,
                crouch_offset=crouch_off,
                spine_twist_amount=spine_twist_mult,
            )
            if synth is not None:
                basis_arr, world_arr = synth
                used_rust = True
                frames_f32 = np.arange(1, cycle_frames + 2, dtype=np.float32)
                solved_tracked = {pb.name for pb in tracked_pbs}
                do_write_bag = bool(
                    write_action_fcurves
                    or len(bag.fcurves) == 0
                    or getattr(setup, "path_object", None) is None
                )
                quat_items, scalar_items = compat.batch_write_synthesized_bone_arrays(
                    bag,
                    tracked_pbs,
                    basis_arr,
                    frames_f32,
                    prop_specs,
                    interpolation="LINEAR",
                    skip_zero_location=False,
                    solved_set=solved_tracked,
                    write_to_bag=do_write_bag,
                )
                precomputed_unsolved = footwork_solver.build_unsolved_bundle_from_channels(
                    quat_items, scalar_items, cycle_frames + 1
                )
                # Reorder world_arr into [root, feet..., siblings...] order if pelvis is present
                sib_order = [pb.name for pb in tracked_pbs if pb.name not in set(primary_names)]
                ordered_names = primary_names + sib_order
                name_to_idx = {pb.name: bi for bi, pb in enumerate(tracked_pbs)}
                order_idx = [name_to_idx[nm] for nm in ordered_names]
                ordered_world_np = np.ascontiguousarray(world_arr[order_idx], dtype=np.float64)
                sampled_world_for_cache = {nm: [] for nm in ordered_names}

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
                    space_info_override=space_info,
                    precomputed_unsolved=precomputed_unsolved,
                    sampled_world_np=ordered_world_np,
                )
                return action

    if not used_rust:
        saved_bases = {pb.name: pb.matrix_basis.copy() for pb in arm_obj.pose.bones}
        for pb in arm_obj.pose.bones:
            pb.matrix_basis = Matrix.Identity(4)
        bpy.context.view_layer.update()

        rest_world = {
            pb.name: (arm_world @ pb.bone.matrix_local).copy() for pb in tracked_pbs
        }
        basis_records = {pb.name: [] for pb in tracked_pbs}

        try:
            for k in range(cycle_frames + 1):
                t_norm = float(k) / float(cycle_frames)

                root_delta = Vector((0.0, 0.0, 0.0))
                if pelvis_pb is None or pelvis_pb == root_pb:
                    bob_z = crouch_off - bob_amp * math.cos(4.0 * math.pi * t_norm)
                    sway_x = sway_amp * math.sin(2.0 * math.pi * t_norm)
                    root_delta = up_world * bob_z + right_world * sway_x

                m_root_w = Matrix.Translation(root_delta) @ rest_world[root_pb.name]
                root_basis = arm_obj.convert_space(
                    pose_bone=root_pb,
                    matrix=m_root_w,
                    from_space="WORLD",
                    to_space="LOCAL",
                )
                root_pb.matrix_basis = root_basis
                basis_records[root_pb.name].append(root_basis.copy())

                if has_pelvis:
                    bob_z = crouch_off - bob_amp * math.cos(4.0 * math.pi * t_norm)
                    sway_x = sway_amp * math.sin(2.0 * math.pi * t_norm)
                    yaw_rad = 0.05 * spine_twist_mult * math.sin(2.0 * math.pi * t_norm)
                    p_rest = rest_world[pelvis_pb.name]
                    p_pos = p_rest.translation + up_world * bob_z + right_world * sway_x
                    p_rot = Matrix.Rotation(yaw_rad, 3, up_world) @ p_rest.to_3x3()
                    m_pelvis_w = Matrix.Translation(p_pos) @ p_rot.to_4x4()
                    bpy.context.view_layer.update()
                    pelvis_basis = arm_obj.convert_space(
                        pose_bone=pelvis_pb,
                        matrix=m_pelvis_w,
                        from_space="WORLD",
                        to_space="LOCAL",
                    )
                    pelvis_pb.matrix_basis = pelvis_basis
                    basis_records[pelvis_pb.name].append(pelvis_basis.copy())

                bpy.context.view_layer.update()

                foot_deltas: dict[int, Vector] = {}
                for i, fpb in enumerate(foot_pbs):
                    u = (t_norm + phases[i]) % 1.0
                    fwd_off, lift_z, pitch_rad = _eval_foot_cycle_offset(
                        u, duty, stride, step_h, pitch_amp
                    )
                    delta = fwd_world * fwd_off + up_world * lift_z
                    foot_deltas[i] = delta
                    f_rest = rest_world[fpb.name]
                    f_pos = f_rest.translation + delta
                    f_rot = Matrix.Rotation(pitch_rad, 3, right_world) @ f_rest.to_3x3()
                    m_foot_w = Matrix.Translation(f_pos) @ f_rot.to_4x4()
                    foot_basis = arm_obj.convert_space(
                        pose_bone=fpb,
                        matrix=m_foot_w,
                        from_space="WORLD",
                        to_space="LOCAL",
                    )
                    basis_records[fpb.name].append(foot_basis.copy())

                for foot_idx, _fpb, pole_pb in pole_infos:
                    fd = foot_deltas[foot_idx]
                    p_rest = rest_world[pole_pb.name]
                    p_pos = p_rest.translation + Vector((fd.x * 0.5, fd.y * 0.5, fd.z * 0.35))
                    m_pole_w = Matrix.Translation(p_pos) @ p_rest.to_3x3().to_4x4()
                    pole_basis = arm_obj.convert_space(
                        pose_bone=pole_pb,
                        matrix=m_pole_w,
                        from_space="WORLD",
                        to_space="LOCAL",
                    )
                    basis_records[pole_pb.name].append(pole_basis.copy())
        finally:
            for pb in arm_obj.pose.bones:
                if pb.name in saved_bases:
                    pb.matrix_basis = saved_bases[pb.name]
            bpy.context.view_layer.update()

    keep_bones = {pb.name for pb in tracked_pbs}
    for fc in list(bag.fcurves):
        bn, sfx = compat.extract_pose_bone_from_data_path(fc.data_path)
        if (fc.data_path, fc.array_index) in prop_keys:
            continue
        if bn not in keep_bones or sfx not in compat.TRANSFORM_SUFFIXES:
            bag.fcurves.remove(fc)

    if prop_specs:
        first_f = [frames[0], frames[-1]] if len(frames) > 1 else [frames[0]]
        for dp, arr_idx, gname, fval in prop_specs:
            compat.write_fcurve_samples(
                bag,
                dp,
                arr_idx,
                first_f,
                [fval] * len(first_f),
                group_name=gname,
                interpolation="CONSTANT",
            )

    interp = "LINEAR" if used_rust else "BEZIER"
    for pb in tracked_pbs:
        compat.decompose_and_write_bone_matrices(
            bag, pb, frames, basis_records[pb.name], interpolation=interp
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


def _set_ik_pole_angle_towards(
    arm_obj: bpy.types.Object,
    chain_pb_name: str,
    pole_head_local: Vector,
) -> None:
    """Compute exact IK ``pole_angle`` so the chain bends cleanly toward ``pole_head_local``."""
    pb = arm_obj.pose.bones[chain_pb_name]
    ik_con = next(c for c in pb.constraints if c.type == "IK")
    # Evaluate bone local X vs direction from parent head to pole
    root_bone = pb.parent.bone if pb.parent is not None else pb.bone
    bone_mat = root_bone.matrix_local
    p_dir = (pole_head_local - root_bone.head_local)
    chain_axis = (pb.bone.tail_local - root_bone.head_local).normalized()
    p_proj = p_dir - chain_axis * p_dir.dot(chain_axis)
    if p_proj.length_squared < 1e-8:
        return
    p_proj.normalize()
    x_axis = (bone_mat.to_3x3() @ Vector((1.0, 0.0, 0.0))).normalized()
    z_axis = (bone_mat.to_3x3() @ Vector((0.0, 0.0, 1.0))).normalized()
    # Signed angle from bone local X to pole direction around chain_axis
    x_proj = (x_axis - chain_axis * x_axis.dot(chain_axis)).normalized()
    dot_val = max(-1.0, min(1.0, x_proj.dot(p_proj)))
    cross_val = x_proj.cross(p_proj).dot(chain_axis)
    ik_con.pole_angle = math.atan2(cross_val, dot_val)


def create_demo_rig(
    context: bpy.types.Context,
    rig_kind: str = "BIPED",
) -> bpy.types.Object:
    """Create a complete ready-to-walk IK rig (BIPED or QUADRUPED) and select controls."""
    scene = context.scene
    if context.active_object is not None and context.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")

    if rig_kind == "QUADRUPED":
        name = "FW_Demo_Horse"
    else:
        name = "FW_Demo_Biped"

    arm_data = bpy.data.armatures.new(name=name)
    arm_data.display_type = "OCTAHEDRAL"
    arm_obj = bpy.data.objects.new(name=name, object_data=arm_data)
    target_coll = context.collection if context.collection is not None else scene.collection
    target_coll.objects.link(arm_obj)

    for obj in scene.objects:
        obj.select_set(False)
    arm_obj.select_set(True)
    context.view_layer.objects.active = arm_obj

    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_data.edit_bones

    def _add_bone(bname: str, head, tail, parent=None, connected=False):
        b = eb.new(bname)
        b.head = Vector(head)
        b.tail = Vector(tail)
        if parent is not None:
            b.parent = parent
            b.use_connect = connected
        return b

    ik_setups = []
    foot_names = []

    if rig_kind == "QUADRUPED":
        b_root = _add_bone("root", (0.0, 0.0, 0.0), (0.0, -0.50, 0.0))
        b_pelvis = _add_bone("pelvis", (0.0, 0.60, 1.12), (0.0, 0.25, 1.15), b_root)
        b_spine = _add_bone("spine", (0.0, 0.25, 1.15), (0.0, -0.20, 1.17), b_pelvis, True)
        b_chest = _add_bone("chest", (0.0, -0.20, 1.17), (0.0, -0.58, 1.22), b_spine, True)
        b_neck = _add_bone("neck", (0.0, -0.58, 1.22), (0.0, -0.92, 1.62), b_chest, True)
        _add_bone("head", (0.0, -0.92, 1.62), (0.0, -1.24, 1.46), b_neck, True)
        _add_bone("tail", (0.0, 0.60, 1.12), (0.0, 1.05, 0.80), b_pelvis)

        for side, sx in (("L", -0.22), ("R", 0.22)):
            # Front leg (elbow bends slightly backward +Y)
            uf = _add_bone(
                f"front_upper.{side}",
                (sx, -0.55, 1.10),
                (sx, -0.50, 0.58),
                b_chest,
            )
            lf = _add_bone(
                f"front_lower.{side}",
                (sx, -0.50, 0.58),
                (sx, -0.55, 0.04),
                uf,
                True,
            )
            _add_bone(
                f"hoof_ik_front.{side}",
                (sx, -0.55, 0.0),
                (sx, -0.72, 0.0),
                None,
            )
            pf = _add_bone(
                f"pole_front.{side}",
                (sx, -0.20, 0.58),
                (sx, -0.10, 0.58),
                b_root,
            )
            ik_setups.append((lf.name, f"hoof_ik_front.{side}", pf.name, pf.head.copy()))
            foot_names.append(f"hoof_ik_front.{side}")

            # Rear leg (stifle/knee bends forward -Y)
            ur = _add_bone(
                f"rear_upper.{side}",
                (sx, 0.58, 1.10),
                (sx, 0.48, 0.60),
                b_pelvis,
            )
            lr = _add_bone(
                f"rear_lower.{side}",
                (sx, 0.48, 0.60),
                (sx, 0.58, 0.04),
                ur,
                True,
            )
            _add_bone(
                f"hoof_ik_rear.{side}",
                (sx, 0.58, 0.0),
                (sx, 0.41, 0.0),
                None,
            )
            pr = _add_bone(
                f"pole_rear.{side}",
                (sx, 0.15, 0.60),
                (sx, 0.05, 0.60),
                b_root,
            )
            ik_setups.append((lr.name, f"hoof_ik_rear.{side}", pr.name, pr.head.copy()))
            foot_names.append(f"hoof_ik_rear.{side}")
    else:
        b_root = _add_bone("root", (0.0, 0.0, 0.0), (0.0, -0.35, 0.0))
        b_pelvis = _add_bone("pelvis", (0.0, 0.0, 0.96), (0.0, 0.0, 1.12), b_root)
        b_spine = _add_bone("spine", (0.0, 0.0, 1.12), (0.0, 0.0, 1.34), b_pelvis, True)
        b_chest = _add_bone("chest", (0.0, 0.0, 1.34), (0.0, 0.0, 1.54), b_spine, True)
        _add_bone("head", (0.0, 0.0, 1.54), (0.0, 0.0, 1.78), b_chest, True)

        for side, sx in (("L", -0.11), ("R", 0.11)):
            th = _add_bone(
                f"thigh.{side}",
                (sx, 0.0, 0.96),
                (sx, -0.04, 0.50),
                b_pelvis,
            )
            sh = _add_bone(
                f"shin.{side}",
                (sx, -0.04, 0.50),
                (sx, 0.0, 0.05),
                th,
                True,
            )
            _add_bone(
                f"foot_deform.{side}",
                (sx, 0.0, 0.05),
                (sx, -0.18, 0.0),
                sh,
                True,
            )
            _add_bone(
                f"foot_ik.{side}",
                (sx, 0.0, 0.0),
                (sx, -0.20, 0.0),
                None,
            )
            kp = _add_bone(
                f"knee_pole.{side}",
                (sx, -0.45, 0.50),
                (sx, -0.55, 0.50),
                b_root,
            )
            ik_setups.append((sh.name, f"foot_ik.{side}", kp.name, kp.head.copy()))
            foot_names.append(f"foot_ik.{side}")

    bpy.ops.object.mode_set(mode="POSE")

    for lower_name, target_name, pole_name, pole_head in ik_setups:
        pb = arm_obj.pose.bones[lower_name]
        con = pb.constraints.new("IK")
        con.target = arm_obj
        con.subtarget = target_name
        con.pole_target = arm_obj
        con.pole_subtarget = pole_name
        con.chain_count = 2
        _set_ik_pole_angle_towards(arm_obj, lower_name, pole_head)

    # Select feet + root active in Pose Mode (Blender 5.0+ uses PoseBone.select)
    for pb in arm_obj.pose.bones:
        pb.select = False
    for fn in foot_names:
        arm_obj.pose.bones[fn].select = True
    root_pb = arm_obj.pose.bones["root"]
    root_pb.select = True
    arm_data.bones.active = root_pb.bone

    bpy.context.view_layer.update()
    return arm_obj
