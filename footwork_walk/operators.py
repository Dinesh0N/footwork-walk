# SPDX-License-Identifier: GPL-3.0-or-later
"""Operators for FootWork Walk Path."""

from __future__ import annotations

import math

import bpy
from mathutils import Vector

from . import (
    compat,
    crowd,
    curve_sampler,
    footwork_solver,
    library_rigs,
    live_handlers,
    path_draw,
    procedural_gait,
    properties,
    rig_analyzer,
    rigify_custom,
    rigify_human,
    rigify_retarget,
)


def _is_rig_or_linked_instance(obj: bpy.types.Object | None) -> bool:
    if obj is None:
        return False
    if obj.type == "ARMATURE":
        return True
    if obj.type == "EMPTY" and getattr(obj, "instance_type", "") == "COLLECTION":
        return library_rigs.find_armature_in_linked_instance(obj) is not None
    return False


def _resolve_rig_candidate(context: bpy.types.Context) -> bpy.types.Object | None:
    obj = context.active_object
    if _is_rig_or_linked_instance(obj):
        return obj
    for ob in getattr(context, "selected_objects", ()):
        if _is_rig_or_linked_instance(ob):
            return ob
    setup = properties.get_active_setup(context.scene)
    if setup is not None and setup.armature_object is not None:
        return setup.armature_object
    return None


def _resolve_target_armature(context: bpy.types.Context) -> bpy.types.Object | None:
    return _resolve_rig_candidate(context)


def _populate_feet_collection(setup, foot_pbs: list[bpy.types.PoseBone]) -> None:
    setup.foot_bones.clear()
    for pb in foot_pbs:
        item = setup.foot_bones.add()
        item.bone_name = pb.name
    setup.active_foot_index = 0


def _auto_fit_gait_scale(arm_obj: bpy.types.Object, setup) -> None:
    """Scale procedural stride and lift sensibly to the rig's leg height."""
    foot_pbs = [
        arm_obj.pose.bones[s.bone_name]
        for s in setup.foot_bones
        if s.bone_name in arm_obj.pose.bones
    ]
    if not foot_pbs:
        return
    min_fz = min((arm_obj.matrix_world @ pb.bone.head_local).z for pb in foot_pbs)
    pelvis_pb = (
        arm_obj.pose.bones.get(setup.pelvis_bone)
        if setup.pelvis_bone
        else None
    )
    if pelvis_pb is None:
        pelvis_pb = arm_obj.pose.bones.get(setup.root_bone)

    if pelvis_pb is not None:
        pz = (arm_obj.matrix_world @ pelvis_pb.bone.head_local).z
        leg_h = pz - min_fz
        if leg_h < 0.25:
            # Root is on floor; estimate from highest non-root lower-body bone
            zs = [
                (arm_obj.matrix_world @ b.head_local).z
                for b in arm_obj.data.bones
                if (arm_obj.matrix_world @ b.head_local).z - min_fz > 0.25
            ]
            leg_h = min(zs) - min_fz if zs else 0.95
    else:
        leg_h = 0.95

    leg_h = max(0.25, min(6.0, leg_h))
    setup.stride_length = round(0.73 * leg_h, 3)
    setup.step_height = round(0.14 * leg_h, 3)
    setup.hip_bob = round(0.032 * leg_h, 4)
    setup.hip_sway = round(0.025 * leg_h, 4)


def _action_has_animation(action: bpy.types.Action | None, arm_obj: bpy.types.Object) -> bool:
    if action is None:
        return False
    slot = compat.find_object_slot(action, arm_obj)
    bag = compat.get_channelbag(action, slot)
    if bag is None:
        return False
    for fc in bag.fcurves:
        kps = fc.keyframe_points
        if len(kps) < 2:
            continue
        ys = [float(kp.co[1]) for kp in kps]
        if (max(ys) - min(ys)) > 1e-5:
            return True
    return False


class FOOTWORK_OT_quick_walk_path(bpy.types.Operator):
    """Create or update a zero-slide walk path from selected feet and root"""

    bl_idname = "footwork.quick_walk_path"
    bl_label = "Create Walk Path"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return _resolve_target_armature(context) is not None

    def execute(self, context: bpy.types.Context) -> set[str]:
        scene = context.scene
        sel_curves = [
            ob for ob in getattr(context, "selected_objects", ()) if ob.type == "CURVE"
        ]
        cand = _resolve_rig_candidate(context)
        if cand is None:
            self.report({"ERROR"}, "Select an Armature, Linked Rig Instance, or Pose Bones first.")
            return {"CANCELLED"}

        arm_obj = library_rigs.ensure_editable_armature(context, cand)
        if arm_obj is None:
            self.report({"ERROR"}, "Could not create an editable Library Override for this rig.")
            return {"CANCELLED"}

        # If user selected a Rigify Meta-Rig, generate the Rigify rig automatically
        if rig_analyzer.is_rigify_metarig(arm_obj):
            try:
                arm_obj = rigify_human.convert_metarig_to_rigify_human(context, arm_obj)
            except Exception as exc:
                self.report({"ERROR"}, f"Rigify generation failed: {exc}")
                return {"CANCELLED"}

        state = scene.footwork_state
        is_new_setup = all(s.armature_object != arm_obj for s in state.setups)
        live_handlers.push_suppress()
        live_handlers._IS_SOLVING = True
        try:
            setup = properties.find_or_create_setup(scene, arm_obj)

            # If user selected a Curve object alongside the Rig, attach it
            if len(sel_curves) == 1:
                setup.path_object = sel_curves[0]

            # Classify Pose Mode selection if >= 2 bones are selected
            if context.mode == "POSE" and context.active_object == arm_obj:
                sel_pbs = list(context.selected_pose_bones or [])
                if len(sel_pbs) >= 2:
                    root_pb, foot_pbs, err = rig_analyzer.classify_pose_selection(
                        arm_obj, sel_pbs, context.active_pose_bone
                    )
                    if err:
                        self.report({"ERROR"}, err)
                        return {"CANCELLED"}
                    setup.root_bone = root_pb.name
                    _populate_feet_collection(setup, foot_pbs)
                    if not setup.pelvis_bone or setup.pelvis_bone not in arm_obj.pose.bones:
                        det = rig_analyzer.auto_detect_rig_controls(arm_obj)
                        if det.get("pelvis") is not None and det["pelvis"] != root_pb:
                            setup.pelvis_bone = det["pelvis"].name

            # Fallback to structural auto-detection when controls aren't configured yet
            if not setup.root_bone or len(setup.foot_bones) == 0:
                det = rig_analyzer.auto_detect_rig_controls(arm_obj)
                if det["root"] is None or not det["feet"]:
                    self.report(
                        {"ERROR"},
                        "Select the IK feet + root control in Pose Mode, then click Create Walk Path.",
                    )
                    return {"CANCELLED"}
                setup.root_bone = det["root"].name
                if det.get("pelvis") is not None and det["pelvis"] != det["root"]:
                    setup.pelvis_bone = det["pelvis"].name
                _populate_feet_collection(setup, det["feet"])

            if rig_analyzer.is_rigify_rig(arm_obj) and not setup.pelvis_bone:
                prof = rigify_custom.inspect_rigify_profile(arm_obj)
                if prof is not None and prof.torso and prof.torso in arm_obj.pose.bones:
                    setup.pelvis_bone = prof.torso
                elif "torso" in arm_obj.pose.bones:
                    setup.pelvis_bone = "torso"

            if is_new_setup:
                _auto_fit_gait_scale(arm_obj, setup)

            # Preserve any existing animated action on the rig as source_action
            ad = arm_obj.animation_data
            if ad is not None and ad.action is not None and ad.action != setup.solved_action:
                if _action_has_animation(ad.action, arm_obj):
                    setup.source_action = ad.action

            # If still no animated source walk exists, generate a procedural gait cycle
            if not _action_has_animation(setup.source_action, arm_obj):
                procedural_gait.generate_procedural_walk_action(scene, arm_obj, setup)

            analysis = footwork_solver.analyze_source_cycle(
                scene, setup, force_reanalyze=True
            )

            # Create path curve if missing
            if setup.path_object is None or setup.path_object.name not in bpy.data.objects:
                arm_w = arm_obj.matrix_world
                root_pb = arm_obj.pose.bones[setup.root_bone]
                foot_pbs = [
                    arm_obj.pose.bones[s.bone_name]
                    for s in setup.foot_bones
                    if s.bone_name in arm_obj.pose.bones
                ]
                root_pos_w = arm_w @ root_pb.bone.head_local
                min_foot_w_z = min((arm_w @ f.bone.head_local).z for f in foot_pbs)
                arm_z = arm_w.translation.z
                ankle_off = max(0.0, min_foot_w_z - arm_z)
                start_z = min_foot_w_z - ankle_off
                start_pos = Vector((root_pos_w.x, root_pos_w.y, start_z))

                fps = float(scene.render.fps) / max(1.0, float(scene.render.fps_base))
                f_span = (
                    max(24, scene.frame_end - scene.frame_start)
                    if setup.use_scene_frame_range
                    else max(24, setup.frame_end - setup.frame_start)
                )
                est_len = max(
                    4.0,
                    analysis.avg_speed * min(120.0, float(f_span)) / fps,
                )
                setup.path_object = curve_sampler.create_walk_path_curve(
                    context,
                    f"FW_Path_{arm_obj.name}",
                    start_pos,
                    analysis.fwd_ref_world,
                    est_len,
                )

            res = footwork_solver.solve_walk_on_path(
                scene, setup, force_reanalyze=False
            )
            live_handlers.record_setup_signatures(setup, scene=scene)
        except Exception as exc:
            self.report({"ERROR"}, f"FootWork solve failed: {exc}")
            return {"CANCELLED"}
        finally:
            live_handlers._IS_SOLVING = False
            live_handlers.pop_suppress()

        self.report(
            {"INFO"},
            f"FootWork: {res['steps']} steps along {res['path_length']:.2f}m "
            f"(0.0mm slide, {res['solve_ms']:.1f}ms)",
        )
        return {"FINISHED"}


class FOOTWORK_OT_assign_from_selection(bpy.types.Operator):
    """Assign Root and Foot bones from current Pose Mode selection"""

    bl_idname = "footwork.assign_from_selection"
    bl_label = "Assign Selected Bones"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return (
            context.mode == "POSE"
            and context.active_object is not None
            and context.active_object.type == "ARMATURE"
            and len(context.selected_pose_bones or []) >= 2
        )

    def execute(self, context: bpy.types.Context) -> set[str]:
        arm_obj = context.active_object
        root_pb, foot_pbs, err = rig_analyzer.classify_pose_selection(
            arm_obj, list(context.selected_pose_bones), context.active_pose_bone
        )
        if err:
            self.report({"ERROR"}, err)
            return {"CANCELLED"}

        setup = properties.find_or_create_setup(context.scene, arm_obj)
        live_handlers.push_suppress()
        try:
            setup.root_bone = root_pb.name
            _populate_feet_collection(setup, foot_pbs)
            det = rig_analyzer.auto_detect_rig_controls(arm_obj)
            if det.get("pelvis") is not None and det["pelvis"] != root_pb:
                setup.pelvis_bone = det["pelvis"].name
            footwork_solver.invalidate_rig_cache(arm_obj.name)
        finally:
            live_handlers.pop_suppress()
        if setup.live_update and setup.path_object is not None:
            live_handlers.schedule_or_solve_setup(context.scene, setup, regen_gait=True)
        setup.status_message = f"Assigned root '{root_pb.name}' + {len(foot_pbs)} feet"
        self.report({"INFO"}, setup.status_message)
        return {"FINISHED"}


class FOOTWORK_OT_auto_detect_rig(bpy.types.Operator):
    """Automatically detect Root, Pelvis, and IK Foot controls on the Armature"""

    bl_idname = "footwork.auto_detect_rig"
    bl_label = "Auto-Detect Rig"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return _resolve_target_armature(context) is not None

    def execute(self, context: bpy.types.Context) -> set[str]:
        cand = _resolve_rig_candidate(context)
        if cand is None:
            return {"CANCELLED"}
        arm_obj = library_rigs.ensure_editable_armature(context, cand)
        if arm_obj is None:
            self.report({"ERROR"}, "Could not create an editable Library Override for this rig.")
            return {"CANCELLED"}

        det = rig_analyzer.auto_detect_rig_controls(arm_obj)
        if det["root"] is None or not det["feet"]:
            self.report(
                {"WARNING"},
                "Auto-detection incomplete; select feet + root in Pose Mode manually.",
            )
            return {"CANCELLED"}

        setup = properties.find_or_create_setup(context.scene, arm_obj)
        live_handlers.push_suppress()
        try:
            setup.root_bone = det["root"].name
            setup.pelvis_bone = det["pelvis"].name if det["pelvis"] is not None else ""
            _populate_feet_collection(setup, det["feet"])
            _auto_fit_gait_scale(arm_obj, setup)
            footwork_solver.invalidate_rig_cache(arm_obj.name)
        finally:
            live_handlers.pop_suppress()
        if setup.live_update and setup.path_object is not None:
            live_handlers.schedule_or_solve_setup(context.scene, setup, regen_gait=True)
        setup.status_message = (
            f"Detected '{setup.root_bone}' + {len(det['feet'])} IK feet"
        )
        self.report({"INFO"}, setup.status_message)
        return {"FINISHED"}


class FOOTWORK_OT_add_foot_slot(bpy.types.Operator):
    """Add active Pose Bone (or empty slot) to the Foot list"""

    bl_idname = "footwork.add_foot_slot"
    bl_label = "Add Foot Bone"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return properties.get_active_setup(context.scene) is not None

    def execute(self, context: bpy.types.Context) -> set[str]:
        setup = properties.get_active_setup(context.scene)
        if setup is None:
            return {"CANCELLED"}
        live_handlers.push_suppress()
        try:
            slot = setup.foot_bones.add()
            if (
                context.mode == "POSE"
                and context.active_pose_bone is not None
                and context.active_object == setup.armature_object
            ):
                slot.bone_name = context.active_pose_bone.name
            setup.active_foot_index = len(setup.foot_bones) - 1
            footwork_solver.invalidate_rig_cache(
                setup.armature_object.name if setup.armature_object else None
            )
        finally:
            live_handlers.pop_suppress()
        if setup.live_update and setup.path_object is not None and setup.armature_object is not None:
            live_handlers.schedule_or_solve_setup(context.scene, setup, regen_gait=True)
        return {"FINISHED"}


class FOOTWORK_OT_remove_foot_slot(bpy.types.Operator):
    """Remove selected foot bone from the Foot list"""

    bl_idname = "footwork.remove_foot_slot"
    bl_label = "Remove Foot Bone"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        setup = properties.get_active_setup(context.scene)
        return setup is not None and len(setup.foot_bones) > 0

    def execute(self, context: bpy.types.Context) -> set[str]:
        setup = properties.get_active_setup(context.scene)
        if setup is None or len(setup.foot_bones) == 0:
            return {"CANCELLED"}
        live_handlers.push_suppress()
        try:
            idx = max(0, min(setup.active_foot_index, len(setup.foot_bones) - 1))
            setup.foot_bones.remove(idx)
            setup.active_foot_index = max(0, min(idx, len(setup.foot_bones) - 1))
            footwork_solver.invalidate_rig_cache(
                setup.armature_object.name if setup.armature_object else None
            )
        finally:
            live_handlers.pop_suppress()
        if setup.live_update and setup.path_object is not None and setup.armature_object is not None and len(setup.foot_bones) > 0:
            live_handlers.schedule_or_solve_setup(context.scene, setup, regen_gait=True)
        return {"FINISHED"}


class FOOTWORK_OT_generate_procedural_cycle(bpy.types.Operator):
    """Generate a procedural walk/trot/run cycle as the Source Walk Action"""

    bl_idname = "footwork.generate_procedural_cycle"
    bl_label = "Generate Walk Cycle"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        setup = properties.get_active_setup(context.scene)
        return (
            setup is not None
            and setup.armature_object is not None
            and bool(setup.root_bone)
            and len(setup.foot_bones) > 0
        )

    def execute(self, context: bpy.types.Context) -> set[str]:
        scene = context.scene
        setup = properties.get_active_setup(scene)
        if setup is None or setup.armature_object is None:
            return {"CANCELLED"}

        live_handlers._IS_SOLVING = True
        try:
            action = procedural_gait.generate_procedural_walk_action(
                scene, setup.armature_object, setup
            )
            footwork_solver.invalidate_rig_cache(setup.armature_object.name)
            if setup.path_object is not None:
                footwork_solver.solve_walk_on_path(scene, setup, force_reanalyze=True)
                live_handlers.record_setup_signatures(setup, scene=bpy.context.scene)
        except Exception as exc:
            self.report({"ERROR"}, f"Procedural gait failed: {exc}")
            return {"CANCELLED"}
        finally:
            live_handlers._IS_SOLVING = False

        self.report({"INFO"}, f"Generated walk cycle '{action.name}'.")
        return {"FINISHED"}


class FOOTWORK_OT_update_walk_path(bpy.types.Operator):
    """Re-analyze Source Walk Action and re-solve the character along the Path Curve"""

    bl_idname = "footwork.update_walk_path"
    bl_label = "Update Walk Path"
    bl_options = {"REGISTER", "UNDO"}

    exact_depsgraph_bake: bpy.props.BoolProperty(
        name="Exact Depsgraph Bake",
        default=False,
    )

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        setup = properties.get_active_setup(context.scene)
        return (
            setup is not None
            and setup.armature_object is not None
            and setup.path_object is not None
            and setup.source_action is not None
        )

    def execute(self, context: bpy.types.Context) -> set[str]:
        setup = properties.get_active_setup(context.scene)
        if setup is None:
            return {"CANCELLED"}
        live_handlers._IS_SOLVING = True
        try:
            res = footwork_solver.solve_walk_on_path(
                context.scene,
                setup,
                force_reanalyze=True,
                exact_depsgraph_bake=self.exact_depsgraph_bake,
            )
            live_handlers.record_setup_signatures(setup, scene=bpy.context.scene)
        except Exception as exc:
            self.report({"ERROR"}, f"Update failed: {exc}")
            return {"CANCELLED"}
        finally:
            live_handlers._IS_SOLVING = False

        self.report(
            {"INFO"},
            f"Updated walk path ({res['steps']} steps, {res['solve_ms']:.1f}ms).",
        )
        return {"FINISHED"}


class FOOTWORK_OT_toggle_edit_path(bpy.types.Operator):
    """Toggle between editing the Walk Path Curve and posing the Armature"""

    bl_idname = "footwork.toggle_edit_path"
    bl_label = "Edit Path Curve"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        setup = properties.get_active_setup(context.scene)
        return (
            setup is not None
            and setup.path_object is not None
            and setup.armature_object is not None
        )

    def execute(self, context: bpy.types.Context) -> set[str]:
        setup = properties.get_active_setup(context.scene)
        if setup is None:
            return {"CANCELLED"}
        path_obj = setup.path_object
        arm_obj = setup.armature_object

        if context.active_object == path_obj and context.mode == "EDIT_CURVE":
            bpy.ops.object.mode_set(mode="OBJECT")
            for obj in context.view_layer.objects:
                obj.select_set(False)
            arm_obj.select_set(True)
            context.view_layer.objects.active = arm_obj
            bpy.ops.object.mode_set(mode="POSE")
        else:
            if context.active_object is not None and context.mode != "OBJECT":
                bpy.ops.object.mode_set(mode="OBJECT")
            for obj in context.view_layer.objects:
                obj.select_set(False)
            path_obj.select_set(True)
            context.view_layer.objects.active = path_obj
            bpy.ops.object.mode_set(mode="EDIT")
        return {"FINISHED"}


class FOOTWORK_OT_bake_and_unlink(bpy.types.Operator):
    """Exact-bake solved walk action, optionally reduce keys, and freeze live updates"""

    bl_idname = "footwork.bake_and_unlink"
    bl_label = "Bake & Finalize"
    bl_options = {"REGISTER", "UNDO"}

    exact_depsgraph_bake: bpy.props.BoolProperty(
        name="Exact Depsgraph Bake",
        description="Use full Blender depsgraph convert_space per frame",
        default=True,
    )
    reduce_keys: bpy.props.BoolProperty(
        name="Reduce Redundant Keys",
        description="Simplify flat stance plateaus and collinear curves",
        default=True,
    )
    unlink_setup: bpy.props.BoolProperty(
        name="Remove Path Setup Link",
        description="Remove FootWork setup entry while keeping the baked Action",
        default=False,
    )

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        setup = properties.get_active_setup(context.scene)
        return (
            setup is not None
            and setup.armature_object is not None
            and setup.path_object is not None
            and setup.source_action is not None
        )

    def execute(self, context: bpy.types.Context) -> set[str]:
        scene = context.scene
        setup = properties.get_active_setup(scene)
        if setup is None:
            return {"CANCELLED"}
        arm_obj = setup.armature_object

        live_handlers._IS_SOLVING = True
        try:
            footwork_solver.solve_walk_on_path(
                scene,
                setup,
                force_reanalyze=True,
                exact_depsgraph_bake=self.exact_depsgraph_bake,
            )
            msg = "Baked walk action"
            if self.reduce_keys and setup.solved_action is not None:
                slot = compat.find_object_slot(setup.solved_action, arm_obj)
                bag = compat.get_channelbag(setup.solved_action, slot)
                if bag is not None:
                    before_k, after_k = compat.reduce_channelbag_keyframes(bag)
                    msg = f"Baked & reduced keys ({before_k} -> {after_k})"
            setup.live_update = False
            setup.status_message = msg
            live_handlers.record_setup_signatures(setup, scene=bpy.context.scene)

            if self.unlink_setup:
                state = scene.footwork_state
                idx = max(0, min(state.active_setup_index, len(state.setups) - 1))
                state.setups.remove(idx)
                state.active_setup_index = max(0, min(idx, len(state.setups) - 1))
        except Exception as exc:
            self.report({"ERROR"}, f"Bake failed: {exc}")
            return {"CANCELLED"}
        finally:
            live_handlers._IS_SOLVING = False

        self.report({"INFO"}, msg)
        return {"FINISHED"}


class FOOTWORK_OT_restore_original(bpy.types.Operator):
    """Restore the original Source Walk Action onto the Armature non-destructively"""

    bl_idname = "footwork.restore_original"
    bl_label = "Restore Original Walk"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        setup = properties.get_active_setup(context.scene)
        return (
            setup is not None
            and setup.armature_object is not None
            and setup.source_action is not None
        )

    def execute(self, context: bpy.types.Context) -> set[str]:
        setup = properties.get_active_setup(context.scene)
        if setup is None or setup.armature_object is None:
            return {"CANCELLED"}

        arm_obj = setup.armature_object
        live_handlers._IS_SOLVING = True
        try:
            src_act = setup.source_action
            if (
                src_act.get("_fw_fcurves_dirty")
                and getattr(src_act, "library", None) is None
                and src_act.name.startswith("FW_SrcWalk_")
            ):
                procedural_gait.generate_procedural_walk_action(
                    context.scene,
                    arm_obj,
                    setup,
                    action_name=src_act.name,
                    assign_as_source=False,
                    write_action_fcurves=True,
                )
            compat.assign_action_to_object(arm_obj, src_act)
            setup.live_update = False
            footwork_solver._OVERLAY_CACHE.pop(arm_obj.name, None)
            footwork_solver._MARKER_CACHE.pop(arm_obj.name, None)
            footwork_solver._DIST_CACHE.pop(arm_obj.name, None)
            setup.status_message = f"Restored '{setup.source_action.name}'"
            arm_obj.update_tag(refresh={"DATA"})
        finally:
            live_handlers._IS_SOLVING = False

        self.report({"INFO"}, f"Restored original action '{setup.source_action.name}'.")
        return {"FINISHED"}


class FOOTWORK_OT_create_demo_rig(bpy.types.Operator):
    """Spawn a ready-to-animate Rigify Human, Demo Biped, or Horse IK rig"""

    bl_idname = "footwork.create_demo_rig"
    bl_label = "Spawn Demo Rig"
    bl_options = {"REGISTER", "UNDO"}

    rig_kind: bpy.props.EnumProperty(
        name="Rig Type",
        items=[
            ("RIGIFY_HUMAN", "Rigify Human", "Generated Blender Rigify Human rig"),
            ("RIGIFY_QUAD", "Rigify Wolf (Quad)", "Generated Blender Rigify Wolf quadruped rig"),
            ("BIPED", "Demo Biped", "Lightweight two-legged IK rig"),
            ("QUADRUPED", "Demo Horse", "Four-legged quadruped IK rig"),
        ],
        default="RIGIFY_HUMAN",
    )

    def execute(self, context: bpy.types.Context) -> set[str]:
        if self.rig_kind == "RIGIFY_HUMAN":
            try:
                arm_obj = rigify_human.spawn_rigify_human_rig(context)
            except Exception as exc:
                self.report({"ERROR"}, f"Could not spawn Rigify Human: {exc}")
                return {"CANCELLED"}
        elif self.rig_kind == "RIGIFY_QUAD":
            try:
                arm_obj = rigify_human.spawn_rigify_quadruped_rig(context)
            except Exception as exc:
                self.report({"ERROR"}, f"Could not spawn Rigify Quadruped: {exc}")
                return {"CANCELLED"}
        else:
            arm_obj = procedural_gait.create_demo_rig(context, rig_kind=self.rig_kind)

        det = rig_analyzer.auto_detect_rig_controls(arm_obj)
        setup = properties.find_or_create_setup(context.scene, arm_obj)
        if det["root"] is not None:
            setup.root_bone = det["root"].name
        if det.get("pelvis") is not None and det["pelvis"] != det["root"]:
            setup.pelvis_bone = det["pelvis"].name
        _populate_feet_collection(setup, det["feet"])
        _auto_fit_gait_scale(arm_obj, setup)
        setup.status_message = (
            f"Created '{arm_obj.name}' ({len(det['feet'])} feet selected). Click Create Walk Path!"
        )
        self.report({"INFO"}, setup.status_message)
        return {"FINISHED"}


class FOOTWORK_OT_generate_from_metarig(bpy.types.Operator):
    """Generate Rigify Rig from active Meta-Rig and immediately create a Walk Path"""

    bl_idname = "footwork.generate_from_metarig"
    bl_label = "Generate Rigify Rig & Walk Path"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        obj = _resolve_target_armature(context)
        return obj is not None and rig_analyzer.is_rigify_metarig(obj)

    def execute(self, context: bpy.types.Context) -> set[str]:
        return bpy.ops.footwork.quick_walk_path()


class FOOTWORK_OT_add_path_event(bpy.types.Operator):
    """Add a Pause, Speed, Gait, or Facing marker along the walk path"""

    bl_idname = "footwork.add_path_event"
    bl_label = "Add Path Event"
    bl_options = {"REGISTER", "UNDO"}

    event_type: bpy.props.EnumProperty(
        name="Event Type",
        items=[
            ("PAUSE", "Pause & Idle", "Decelerate, stop and stand, then walk on"),
            ("SPEED", "Speed Change", "Change travel speed smoothly from this point"),
            ("GAIT", "Gait Change", "Blend into another gait from this point"),
            ("FACING", "Facing Change", "Walk backwards, strafe, or custom angle from this point"),
        ],
        default="PAUSE",
    )
    at_playhead: bpy.props.BoolProperty(
        name="At Current Frame",
        description="Place marker at the character's position on the current timeline frame",
        default=False,
    )

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return properties.get_active_setup(context.scene) is not None

    def execute(self, context: bpy.types.Context) -> set[str]:
        scene = context.scene
        setup = properties.get_active_setup(scene)
        if setup is None:
            return {"CANCELLED"}

        prev_solving = live_handlers._IS_SOLVING
        live_handlers._IS_SOLVING = True
        try:
            ev = setup.path_events.add()
            ev.event_type = self.event_type
            if self.at_playhead and setup.armature_object is not None:
                ev.path_factor = footwork_solver.get_playhead_path_factor(
                    setup.armature_object.name, scene.frame_current
                )
            else:
                ev.path_factor = 0.5
            setup.active_event_index = len(setup.path_events) - 1

            if (
                setup.live_update
                and setup.armature_object is not None
                and setup.path_object is not None
                and setup.source_action is not None
            ):
                footwork_solver.solve_walk_on_path(scene, setup, force_reanalyze=False)
                live_handlers.record_setup_signatures(setup, scene=bpy.context.scene)
        except Exception as exc:
            self.report({"ERROR"}, f"Add event failed: {exc}")
            return {"CANCELLED"}
        finally:
            live_handlers._IS_SOLVING = prev_solving

        return {"FINISHED"}


class FOOTWORK_OT_remove_path_event(bpy.types.Operator):
    """Remove the selected path event"""

    bl_idname = "footwork.remove_path_event"
    bl_label = "Remove Path Event"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        setup = properties.get_active_setup(context.scene)
        return setup is not None and len(setup.path_events) > 0

    def execute(self, context: bpy.types.Context) -> set[str]:
        scene = context.scene
        setup = properties.get_active_setup(scene)
        if setup is None or len(setup.path_events) == 0:
            return {"CANCELLED"}

        prev_solving = live_handlers._IS_SOLVING
        live_handlers._IS_SOLVING = True
        try:
            idx = max(0, min(setup.active_event_index, len(setup.path_events) - 1))
            setup.path_events.remove(idx)
            setup.active_event_index = max(0, min(idx, len(setup.path_events) - 1))
            if (
                setup.live_update
                and setup.armature_object is not None
                and setup.path_object is not None
                and setup.source_action is not None
            ):
                footwork_solver.solve_walk_on_path(scene, setup, force_reanalyze=False)
                live_handlers.record_setup_signatures(setup, scene=bpy.context.scene)
        finally:
            live_handlers._IS_SOLVING = prev_solving

        return {"FINISHED"}


class FOOTWORK_OT_move_path_event(bpy.types.Operator):
    """Reorder the active path event in the list"""

    bl_idname = "footwork.move_path_event"
    bl_label = "Move Path Event"
    bl_options = {"REGISTER", "UNDO"}

    direction: bpy.props.EnumProperty(
        name="Direction",
        items=[("UP", "Up", ""), ("DOWN", "Down", "")],
        default="UP",
    )

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        setup = properties.get_active_setup(context.scene)
        return setup is not None and len(setup.path_events) > 1

    def execute(self, context: bpy.types.Context) -> set[str]:
        setup = properties.get_active_setup(context.scene)
        if setup is None or len(setup.path_events) < 2:
            return {"CANCELLED"}
        idx = max(0, min(setup.active_event_index, len(setup.path_events) - 1))
        target = idx - 1 if self.direction == "UP" else idx + 1
        if 0 <= target < len(setup.path_events):
            setup.path_events.move(idx, target)
            setup.active_event_index = target
            if (
                setup.live_update
                and setup.armature_object is not None
                and setup.path_object is not None
                and setup.source_action is not None
            ):
                live_handlers.schedule_or_solve_setup(context.scene, setup)
        return {"FINISHED"}


class FOOTWORK_OT_create_crowd(bpy.types.Operator):
    """Duplicate this character into a multi-character crowd along the same path"""

    bl_idname = "footwork.create_crowd"
    bl_label = "Create Crowd"
    bl_options = {"REGISTER", "UNDO"}

    count: bpy.props.IntProperty(
        name="Total Characters",
        description="Total characters in the crowd (including this character)",
        default=3,
        min=2,
        max=50,
    )
    formation: bpy.props.EnumProperty(
        name="Formation",
        items=[
            ("SINGLE_FILE", "Single File", "Space characters sequentially along the path"),
            ("SIDE_BY_SIDE", "Parallel Lanes", "Walk side-by-side in parallel lanes along the path"),
            ("GRID", "Column & Row Grid", "Combine multiple parallel lanes with row spacing"),
        ],
        default="SINGLE_FILE",
    )
    spacing: bpy.props.FloatProperty(
        name="Path Spacing",
        description="Forward spacing between rows in meters",
        default=1.3,
        min=0.2,
        max=50.0,
        unit="LENGTH",
    )
    lane_spacing: bpy.props.FloatProperty(
        name="Lane Spacing",
        description="Sideways spacing between parallel lanes in meters",
        default=1.0,
        min=0.2,
        max=50.0,
        unit="LENGTH",
    )
    columns: bpy.props.IntProperty(
        name="Columns (Grid)",
        default=2,
        min=1,
        max=20,
    )
    speed_variation: bpy.props.FloatProperty(
        name="Speed Variation",
        description="Randomize individual walking speeds slightly to de-sync the crowd",
        default=0.06,
        min=0.0,
        max=0.5,
        subtype="FACTOR",
    )
    random_phase: bpy.props.BoolProperty(
        name="De-Sync Stride Phases",
        default=True,
    )
    seed: bpy.props.IntProperty(name="Seed", default=42, min=0, max=100000)

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        setup = properties.get_active_setup(context.scene)
        return (
            setup is not None
            and setup.armature_object is not None
            and setup.path_object is not None
            and setup.source_action is not None
        )

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context: bpy.types.Context) -> set[str]:
        setup = properties.get_active_setup(context.scene)
        if setup is None:
            return {"CANCELLED"}
        try:
            setups = crowd.create_crowd(
                context,
                setup,
                count=self.count,
                formation=self.formation,
                spacing=self.spacing,
                lane_spacing=self.lane_spacing,
                columns=self.columns,
                speed_variation=self.speed_variation,
                random_phase=self.random_phase,
                seed=self.seed,
            )
        except Exception as exc:
            self.report({"ERROR"}, f"Crowd creation failed: {exc}")
            return {"CANCELLED"}

        self.report(
            {"INFO"},
            f"Created {len(setups)}-character crowd ({self.formation}).",
        )
        return {"FINISHED"}


class FOOTWORK_OT_update_all_setups(bpy.types.Operator):
    """Re-solve all FootWork characters in the scene (updates entire crowd)"""

    bl_idname = "footwork.update_all_setups"
    bl_label = "Update All Characters"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        state = getattr(context.scene, "footwork_state", None)
        if state is None:
            return False
        return any(
            s.armature_object is not None
            and s.path_object is not None
            and s.source_action is not None
            for s in state.setups
        )

    def execute(self, context: bpy.types.Context) -> set[str]:
        scene = context.scene
        state = scene.footwork_state
        solved = 0
        prev_solving = live_handlers._IS_SOLVING
        live_handlers._IS_SOLVING = True
        try:
            for s in state.setups:
                if (
                    s.armature_object is None
                    or s.path_object is None
                    or s.source_action is None
                ):
                    continue
                footwork_solver.solve_walk_on_path(scene, s, force_reanalyze=False)
                live_handlers.record_setup_signatures(s, scene=scene)
                solved += 1
        except Exception as exc:
            self.report({"ERROR"}, f"Update all failed: {exc}")
            return {"CANCELLED"}
        finally:
            live_handlers._IS_SOLVING = prev_solving

        self.report({"INFO"}, f"Updated {solved} FootWork character(s).")
        return {"FINISHED"}


def _resolve_curve_and_setup(context: bpy.types.Context):
    setup = properties.get_active_setup(context.scene)
    if setup is not None and setup.path_object is not None and setup.path_object.type == "CURVE":
        return setup.path_object, setup
    obj = context.active_object
    if obj is not None and obj.type == "CURVE":
        for s in context.scene.footwork_state.setups:
            if s.path_object == obj:
                return obj, s
        return obj, setup
    return None, setup


def _resolve_after_curve_edit(scene: bpy.types.Scene, setup, curve_obj: bpy.types.Object) -> None:
    state = getattr(scene, "footwork_state", None)
    if state is None:
        return
    targets = [
        s
        for s in state.setups
        if s.path_object == curve_obj
        and s.armature_object is not None
        and s.source_action is not None
        and (s == setup or s.live_update)
    ]
    if not targets:
        return
    live_handlers.push_suppress()
    try:
        for s in targets:
            footwork_solver.solve_walk_on_path(scene, s, force_reanalyze=False)
            live_handlers.record_setup_signatures(s, scene=scene)
    finally:
        live_handlers.pop_suppress()
    live_handlers.tag_redraw_all_views()


class FOOTWORK_OT_make_override_and_walk(bpy.types.Operator):
    """Create an editable Library Override from a linked rig/instance and set up FootWork walk."""

    bl_idname = "footwork.make_override_and_walk"
    bl_label = "Make Library Override & Walk"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        target = _resolve_rig_candidate(context)
        if target is None:
            self.report({"ERROR"}, "Select a linked rig, collection instance, or armature.")
            return {"CANCELLED"}

        arm_obj = library_rigs.ensure_editable_armature(context, target)
        if arm_obj is None:
            self.report({"ERROR"}, f"Could not create an editable Library Override from '{target.name}'.")
            return {"CANCELLED"}

        vl_objs = context.view_layer.objects
        for ob in list(getattr(context, "selected_objects", ())):
            if ob.name in vl_objs:
                ob.select_set(False)
        if arm_obj.name in vl_objs:
            arm_obj.select_set(True)
            vl_objs.active = arm_obj

        existing = None
        for idx, s in enumerate(context.scene.footwork_state.setups):
            if s.armature_object == arm_obj:
                existing = (idx, s)
                break

        if existing is not None and existing[1].path_object is not None:
            idx, setup = existing
            context.scene.footwork_state.active_setup_index = idx
            live_handlers.push_suppress()
            try:
                footwork_solver.solve_walk_on_path(context.scene, setup, force_reanalyze=False)
                live_handlers.record_setup_signatures(setup, scene=bpy.context.scene)
            finally:
                live_handlers.pop_suppress()
            self.report({"INFO"}, f"Override ready: solved walk for '{arm_obj.name}'.")
            return {"FINISHED"}

        res = bpy.ops.footwork.quick_walk_path()
        if "FINISHED" in res:
            self.report({"INFO"}, f"Override ready: created walk path for '{arm_obj.name}'.")
        return res


class FOOTWORK_OT_push_to_nla(bpy.types.Operator):
    """Assign the solved FootWork action onto a 'FootWork_Base' NLA strip for additive acting layers."""

    bl_idname = "footwork.push_to_nla"
    bl_label = "Push Walk to NLA Strip"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        setup = properties.get_active_setup(context.scene)
        if setup is None or setup.armature_object is None:
            self.report({"ERROR"}, "No active FootWork character setup selected.")
            return {"CANCELLED"}
        if setup.path_object is None or setup.source_action is None:
            self.report({"ERROR"}, "Setup needs both a walk path and a source walk action.")
            return {"CANCELLED"}

        live_handlers.push_suppress()
        try:
            setup.use_nla_layer = True
            footwork_solver.solve_walk_on_path(context.scene, setup, force_reanalyze=False)
            live_handlers.record_setup_signatures(setup, scene=bpy.context.scene)
        except Exception as exc:
            self.report({"ERROR"}, f"Push to NLA failed: {exc}")
            return {"CANCELLED"}
        finally:
            live_handlers.pop_suppress()

        self.report(
            {"INFO"},
            f"Pushed '{setup.armature_object.name}' walk onto NLA track 'FootWork_Base'.",
        )
        return {"FINISHED"}


class FOOTWORK_OT_reverse_path(bpy.types.Operator):
    """Reverse the walk path spline direction and re-solve the character walk."""

    bl_idname = "footwork.reverse_path"
    bl_label = "Reverse Walk Path"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        curve_obj, setup = _resolve_curve_and_setup(context)
        if curve_obj is None or not curve_obj.data.splines:
            self.report({"ERROR"}, "No walk path curve found.")
            return {"CANCELLED"}

        restore_edit = getattr(curve_obj, "mode", "OBJECT") == "EDIT"
        if restore_edit:
            bpy.ops.object.mode_set(mode="OBJECT")

        try:
            for spline in curve_obj.data.splines:
                if spline.type == "BEZIER":
                    bps = spline.bezier_points
                    snap = [
                        (
                            bp.co.copy(),
                            bp.handle_left.copy(),
                            bp.handle_right.copy(),
                            bp.handle_left_type,
                            bp.handle_right_type,
                            float(bp.tilt),
                            float(bp.radius),
                        )
                        for bp in bps
                    ]
                    rev = list(reversed(snap))
                    for bp in bps:
                        bp.handle_left_type = "FREE"
                        bp.handle_right_type = "FREE"
                    for bp, (co, hl, hr, _hl_t, _hr_t, tilt, rad) in zip(bps, rev):
                        bp.co = co
                        bp.handle_left = hr
                        bp.handle_right = hl
                        bp.tilt = tilt
                        bp.radius = rad
                    for bp, (_co, _hl, _hr, hl_t, hr_t, _tilt, _rad) in zip(bps, rev):
                        bp.handle_left_type = hr_t
                        bp.handle_right_type = hl_t
                else:
                    pts = spline.points
                    snap = [
                        (pt.co.copy(), float(pt.tilt), float(pt.radius), float(pt.weight))
                        for pt in pts
                    ]
                    for pt, (co, tilt, rad, weight) in zip(pts, reversed(snap)):
                        pt.co = co
                        pt.tilt = tilt
                        pt.radius = rad
                        pt.weight = weight

            curve_obj.data.update_tag()
            _resolve_after_curve_edit(context.scene, setup, curve_obj)
        finally:
            if restore_edit and curve_obj.name in context.view_layer.objects:
                context.view_layer.objects.active = curve_obj
                bpy.ops.object.mode_set(mode="EDIT")

        self.report({"INFO"}, f"Reversed curve '{curve_obj.name}'.")
        return {"FINISHED"}


class FOOTWORK_OT_snap_path_to_ground(bpy.types.Operator):
    """Project all control points of the walk path onto the terrain mesh (or ground level)."""

    bl_idname = "footwork.snap_path_to_ground"
    bl_label = "Snap Path to Ground"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        curve_obj, setup = _resolve_curve_and_setup(context)
        if curve_obj is None or not curve_obj.data.splines:
            self.report({"ERROR"}, "No walk path curve found.")
            return {"CANCELLED"}

        restore_edit = getattr(curve_obj, "mode", "OBJECT") == "EDIT"
        if restore_edit:
            bpy.ops.object.mode_set(mode="OBJECT")

        try:
            mw = curve_obj.matrix_world.copy()
            mw_inv = mw.inverted()
            ground_obj = (
                setup.ground_object
                if (setup is not None and setup.ground_object is not None and setup.ground_object.type == "MESH")
                else None
            )
            eval_ground = None
            gmw = None
            gmw_inv = None
            if ground_obj is not None:
                dg = context.evaluated_depsgraph_get()
                eval_ground = ground_obj.evaluated_get(dg)
                gmw = eval_ground.matrix_world.copy()
                gmw_inv = gmw.inverted()
            fallback_z = float(getattr(setup, "ground_level", 0.0)) if setup is not None else 0.0

            def _project_local(local_co: Vector) -> Vector:
                w_pt = mw @ local_co
                if eval_ground is not None:
                    ray_orig_w = Vector((w_pt.x, w_pt.y, w_pt.z + 50.0))
                    ray_end_w = Vector((w_pt.x, w_pt.y, w_pt.z - 150.0))
                    ray_orig_l = gmw_inv @ ray_orig_w
                    ray_vec_l = (gmw_inv @ ray_end_w) - ray_orig_l
                    ray_len = ray_vec_l.length
                    if ray_len > 1e-8:
                        ok, hit_loc, _hit_n, _fi = eval_ground.ray_cast(
                            ray_orig_l, ray_vec_l / ray_len, distance=ray_len
                        )
                        if ok:
                            w_hit = gmw @ hit_loc
                            return mw_inv @ w_hit
                w_flat = Vector((w_pt.x, w_pt.y, fallback_z))
                return mw_inv @ w_flat

            snapped = 0
            for spline in curve_obj.data.splines:
                if spline.type == "BEZIER":
                    bps = spline.bezier_points
                    types = [(bp.handle_left_type, bp.handle_right_type) for bp in bps]
                    for bp in bps:
                        bp.handle_left_type = "FREE"
                        bp.handle_right_type = "FREE"
                    for bp in bps:
                        old_co = bp.co.copy()
                        new_co = _project_local(old_co)
                        delta = new_co - old_co
                        bp.co = new_co
                        bp.handle_left = bp.handle_left + delta
                        bp.handle_right = bp.handle_right + delta
                        snapped += 1
                    for bp, (hl_t, hr_t) in zip(bps, types):
                        bp.handle_left_type = hl_t
                        bp.handle_right_type = hr_t
                else:
                    for pt in spline.points:
                        old_co = Vector((pt.co.x, pt.co.y, pt.co.z))
                        new_co = _project_local(old_co)
                        pt.co = (new_co.x, new_co.y, new_co.z, pt.co.w)
                        snapped += 1

            curve_obj.data.update_tag()
            _resolve_after_curve_edit(context.scene, setup, curve_obj)
        finally:
            if restore_edit and curve_obj.name in context.view_layer.objects:
                context.view_layer.objects.active = curve_obj
                bpy.ops.object.mode_set(mode="EDIT")

        self.report({"INFO"}, f"Snapped {snapped} control point(s) on '{curve_obj.name}'.")
        return {"FINISHED"}


class FOOTWORK_OT_smooth_path(bpy.types.Operator):
    """Smooth the walk path control points using the native Rust smoother."""

    bl_idname = "footwork.smooth_path"
    bl_label = "Smooth Walk Path"
    bl_options = {"REGISTER", "UNDO"}

    iterations: bpy.props.IntProperty(
        name="Iterations",
        default=2,
        min=1,
        max=10,
    )

    def execute(self, context: bpy.types.Context) -> set[str]:
        curve_obj, setup = _resolve_curve_and_setup(context)
        if curve_obj is None or not curve_obj.data.splines:
            self.report({"ERROR"}, "No walk path curve found.")
            return {"CANCELLED"}

        restore_edit = getattr(curve_obj, "mode", "OBJECT") == "EDIT"
        if restore_edit:
            bpy.ops.object.mode_set(mode="OBJECT")

        try:
            smoothed_count = 0
            for spline in curve_obj.data.splines:
                if spline.type == "BEZIER":
                    bps = spline.bezier_points
                    n = len(bps)
                    if n < 3:
                        continue
                    coords = [bp.co.copy() for bp in bps]
                    if spline.use_cyclic_u:
                        new_coords = [c.copy() for c in coords]
                        for _ in range(self.iterations):
                            nxt = []
                            for i in range(n):
                                nxt.append(
                                    0.25 * new_coords[(i - 1) % n]
                                    + 0.5 * new_coords[i]
                                    + 0.25 * new_coords[(i + 1) % n]
                                )
                            new_coords = nxt
                    else:
                        new_coords = path_draw.smooth_points_3d(coords, iterations=self.iterations)

                    types = [(bp.handle_left_type, bp.handle_right_type) for bp in bps]
                    for bp in bps:
                        bp.handle_left_type = "FREE"
                        bp.handle_right_type = "FREE"
                    for bp, nc in zip(bps, new_coords):
                        delta = nc - bp.co
                        bp.co = nc
                        bp.handle_left = bp.handle_left + delta
                        bp.handle_right = bp.handle_right + delta
                        smoothed_count += 1
                    for bp, (hl_t, hr_t) in zip(bps, types):
                        bp.handle_left_type = hl_t
                        bp.handle_right_type = hr_t
                else:
                    pts = spline.points
                    n = len(pts)
                    if n < 3:
                        continue
                    coords = [Vector((pt.co.x, pt.co.y, pt.co.z)) for pt in pts]
                    if spline.use_cyclic_u:
                        new_coords = [c.copy() for c in coords]
                        for _ in range(self.iterations):
                            nxt = []
                            for i in range(n):
                                nxt.append(
                                    0.25 * new_coords[(i - 1) % n]
                                    + 0.5 * new_coords[i]
                                    + 0.25 * new_coords[(i + 1) % n]
                                )
                            new_coords = nxt
                    else:
                        new_coords = path_draw.smooth_points_3d(coords, iterations=self.iterations)
                    for pt, nc in zip(pts, new_coords):
                        pt.co = (nc.x, nc.y, nc.z, pt.co.w)
                        smoothed_count += 1

            curve_obj.data.update_tag()
            _resolve_after_curve_edit(context.scene, setup, curve_obj)
        finally:
            if restore_edit and curve_obj.name in context.view_layer.objects:
                context.view_layer.objects.active = curve_obj
                bpy.ops.object.mode_set(mode="EDIT")

        self.report({"INFO"}, f"Smoothed {smoothed_count} control point(s) on '{curve_obj.name}'.")
        return {"FINISHED"}


_STYLE_PRESETS = {
    "CASUAL": {
        "gait_preset": "BIPED_WALK",
        "cycle_frames": 26,
        "stride_length": 0.68,
        "step_height": 0.12,
        "hip_bob": 0.028,
        "hip_sway": 0.024,
        "crouch_offset": 0.0,
        "spine_twist_amount": 1.0,
        "elbow_bend_deg": 0.0,
        "arm_swing_amount": 0.95,
        "arm_spread_deg": 9.0,
        "foot_roll_amount": 1.0,
        "torso_lean_deg": 2.0,
        "step_width_offset": 0.0,
        "toe_out_deg": 5.0,
        "step_impact_weight": 0.15,
        "speed_scale": 1.0,
    },
    "ENERGETIC": {
        "gait_preset": "BIPED_WALK",
        "cycle_frames": 20,
        "stride_length": 0.82,
        "step_height": 0.15,
        "hip_bob": 0.038,
        "hip_sway": 0.022,
        "crouch_offset": 0.0,
        "spine_twist_amount": 1.25,
        "elbow_bend_deg": 14.0,
        "arm_swing_amount": 1.35,
        "arm_spread_deg": 8.0,
        "foot_roll_amount": 1.15,
        "torso_lean_deg": 5.0,
        "step_width_offset": 0.0,
        "toe_out_deg": 4.0,
        "step_impact_weight": 0.20,
        "speed_scale": 1.18,
    },
    "SNEAKY": {
        "gait_preset": "BIPED_SNEAK",
        "cycle_frames": 34,
        "stride_length": 0.56,
        "step_height": 0.16,
        "hip_bob": 0.018,
        "hip_sway": 0.030,
        "crouch_offset": -0.10,
        "spine_twist_amount": 0.85,
        "elbow_bend_deg": 28.0,
        "arm_swing_amount": 0.45,
        "arm_spread_deg": 14.0,
        "foot_roll_amount": 0.65,
        "torso_lean_deg": 10.0,
        "step_width_offset": 0.03,
        "toe_out_deg": 8.0,
        "step_impact_weight": 0.05,
        "speed_scale": 0.72,
    },
    "HEAVY": {
        "gait_preset": "BIPED_WALK",
        "cycle_frames": 30,
        "stride_length": 0.62,
        "step_height": 0.10,
        "hip_bob": 0.042,
        "hip_sway": 0.040,
        "crouch_offset": -0.04,
        "spine_twist_amount": 0.75,
        "elbow_bend_deg": 10.0,
        "arm_swing_amount": 0.70,
        "arm_spread_deg": 13.0,
        "foot_roll_amount": 0.85,
        "torso_lean_deg": 6.0,
        "step_width_offset": 0.04,
        "toe_out_deg": 7.0,
        "step_impact_weight": 0.65,
        "speed_scale": 0.82,
    },
    "STRUT": {
        "gait_preset": "HUMAN_STRUT",
        "cycle_frames": 24,
        "stride_length": 0.78,
        "step_height": 0.14,
        "hip_bob": 0.036,
        "hip_sway": 0.038,
        "crouch_offset": 0.015,
        "spine_twist_amount": 1.45,
        "elbow_bend_deg": 8.0,
        "arm_swing_amount": 1.40,
        "arm_spread_deg": 10.0,
        "foot_roll_amount": 1.20,
        "torso_lean_deg": -1.5,
        "step_width_offset": -0.02,
        "toe_out_deg": 6.0,
        "step_impact_weight": 0.15,
        "speed_scale": 1.05,
    },
    "RUN": {
        "gait_preset": "BIPED_RUN",
        "cycle_frames": 16,
        "stride_length": 1.05,
        "step_height": 0.22,
        "hip_bob": 0.055,
        "hip_sway": 0.018,
        "crouch_offset": -0.03,
        "spine_twist_amount": 1.35,
        "elbow_bend_deg": 48.0,
        "arm_swing_amount": 1.55,
        "arm_spread_deg": 7.0,
        "foot_roll_amount": 1.25,
        "torso_lean_deg": 11.0,
        "step_width_offset": -0.01,
        "toe_out_deg": 3.0,
        "step_impact_weight": 0.35,
        "speed_scale": 1.45,
    },
}

_LENGTH_SCALED_PRESET_KEYS = {
    "stride_length",
    "step_height",
    "hip_bob",
    "hip_sway",
    "crouch_offset",
    "step_width_offset",
}


def _compute_rig_leg_scale(setup) -> float:
    arm = getattr(setup, "armature_object", None)
    if arm is None or arm.type != "ARMATURE":
        return 1.0
    mw = arm.matrix_world
    pbs = arm.pose.bones
    foot_zs = [
        (mw @ pbs[s.bone_name].bone.head_local).z
        for s in setup.foot_bones
        if s.bone_name in pbs
    ]
    if not foot_zs:
        return 1.0
    min_foot_z = min(foot_zs)
    hip_pb = pbs.get(setup.pelvis_bone) if setup.pelvis_bone else None
    if hip_pb is None:
        hip_pb = pbs.get("torso") or pbs.get("hips") or pbs.get("DEF-spine")
    if hip_pb is None and setup.root_bone in pbs:
        hip_pb = pbs[setup.root_bone]
    if hip_pb is None:
        return 1.0
    rest_hip_z = (mw @ hip_pb.bone.head_local).z - min_foot_z
    if rest_hip_z < 0.15:
        return 1.0
    return max(0.35, min(3.0, rest_hip_z / 0.98))


class FOOTWORK_OT_apply_style_preset(bpy.types.Operator):
    """Apply a 1-click walk style preset and immediately re-solve"""

    bl_idname = "footwork.apply_style_preset"
    bl_label = "Apply Walk Style Preset"
    bl_options = {"REGISTER", "UNDO"}

    style: bpy.props.EnumProperty(
        name="Style",
        items=[
            ("CASUAL", "Casual", "Relaxed natural everyday walk"),
            ("ENERGETIC", "Energetic", "Brisk purposeful walk with lively bounce and arm swing"),
            ("SNEAKY", "Sneaky", "Low-crouch careful stealth walk"),
            ("HEAVY", "Heavy", "Grounded heavy-footed walk with deep step impact"),
            ("STRUT", "Strut", "Confident expressive hip-twist and arm swing strut"),
            ("RUN", "Run", "Fast athletic run with flight phase and forward lean"),
        ],
        default="CASUAL",
    )

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        setup = properties.get_active_setup(context.scene)
        return setup is not None and setup.armature_object is not None

    def execute(self, context: bpy.types.Context) -> set[str]:
        setup = properties.get_active_setup(context.scene)
        if setup is None or setup.armature_object is None:
            return {"CANCELLED"}
        preset = _STYLE_PRESETS.get(self.style)
        if preset is None:
            return {"CANCELLED"}

        leg_scale = _compute_rig_leg_scale(setup)
        was_mocap = (getattr(setup, "mocap_preset", "NONE") != "NONE") or (
            setup.source_action is not None
            and setup.source_action.name.startswith(("FW_Mocap_", "FW_Retarget_"))
        )
        live_handlers.push_suppress()
        try:
            setup.mocap_preset = "NONE"
            for key, val in preset.items():
                if key in _LENGTH_SCALED_PRESET_KEYS:
                    setattr(setup, key, float(val) * leg_scale)
                else:
                    setattr(setup, key, val)
        finally:
            live_handlers.pop_suppress()

        if was_mocap:
            procedural_gait.generate_procedural_walk_action(
                context.scene, setup.armature_object, setup
            )
            footwork_solver.invalidate_rig_cache(setup.armature_object.name)
            if setup.path_object is not None:
                live_handlers._solve_under_lock(context.scene, setup, regen_gait=False)
        elif setup.path_object is not None:
            live_handlers._solve_under_lock(context.scene, setup, regen_gait=True)
        else:
            procedural_gait.generate_procedural_walk_action(
                context.scene, setup.armature_object, setup
            )
        live_handlers.tag_redraw_all_views()
        self.report({"INFO"}, f"Applied '{self.style.title()}' walk style preset.")
        return {"FINISHED"}


class FOOTWORK_OT_reset_gait_defaults(bpy.types.Operator):
    """Reset walk cycle and biomechanics sliders back to clean rig defaults"""

    bl_idname = "footwork.reset_gait_defaults"
    bl_label = "Reset Gait Defaults"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        setup = properties.get_active_setup(context.scene)
        return setup is not None and setup.armature_object is not None

    def execute(self, context: bpy.types.Context) -> set[str]:
        setup = properties.get_active_setup(context.scene)
        if setup is None or setup.armature_object is None:
            return {"CANCELLED"}

        was_mocap = (getattr(setup, "mocap_preset", "NONE") != "NONE") or (
            setup.source_action is not None
            and setup.source_action.name.startswith(("FW_Mocap_", "FW_Retarget_"))
        )
        live_handlers.push_suppress()
        try:
            setup.mocap_preset = "NONE"
            setup.gait_preset = "AUTO"
            setup.cycle_frames = 24
            setup.stride_length = 0.70
            setup.step_height = 0.13
            setup.hip_bob = 0.03
            setup.hip_sway = 0.025
            _auto_fit_gait_scale(setup.armature_object, setup)
            setup.crouch_offset = 0.0
            setup.spine_twist_amount = 1.0
            setup.elbow_bend_deg = 0.0
            setup.arm_swing_amount = 1.0
            setup.arm_spread_deg = 9.0
            setup.foot_roll_amount = 1.0
            setup.torso_lean_deg = 2.5
            setup.step_width_offset = 0.0
            setup.toe_out_deg = 5.0
            setup.step_impact_weight = 0.0
            setup.organic_variation = 0.0
            setup.speed_scale = 1.0
        finally:
            live_handlers.pop_suppress()

        if was_mocap:
            procedural_gait.generate_procedural_walk_action(
                context.scene, setup.armature_object, setup
            )
            footwork_solver.invalidate_rig_cache(setup.armature_object.name)
            if setup.path_object is not None:
                live_handlers._solve_under_lock(context.scene, setup, regen_gait=False)
        elif setup.path_object is not None:
            live_handlers._solve_under_lock(context.scene, setup, regen_gait=True)
        else:
            procedural_gait.generate_procedural_walk_action(
                context.scene, setup.armature_object, setup
            )
        live_handlers.tag_redraw_all_views()
        self.report({"INFO"}, "Reset gait & biomechanics to defaults.")
        return {"FINISHED"}


class FOOTWORK_OT_apply_path_preset(bpy.types.Operator):
    """Replace the active walk path curve with a 1-click shape preset"""

    bl_idname = "footwork.apply_path_preset"
    bl_label = "Apply Path Shape Preset"
    bl_options = {"REGISTER", "UNDO"}

    shape: bpy.props.EnumProperty(
        name="Shape",
        items=[
            ("LINE", "Line", "Straight walking line"),
            ("S_CURVE", "S-Curve", "Smooth weaving S-curve"),
            ("TURN_90", "90° Turn", "Smooth 90-degree corner turn"),
            ("U_TURN", "U-Turn", "Wide U-turn returning opposite direction"),
            ("CIRCLE", "Circle Loop", "Exact cyclic circular walk loop"),
            ("FIGURE_8", "Figure-8 Loop", "Cyclic figure-8 walk loop"),
        ],
        default="S_CURVE",
    )
    scale: bpy.props.FloatProperty(
        name="Size (m)",
        description="Overall size/span of the path preset in meters",
        default=6.0,
        min=1.0,
        max=200.0,
        unit="LENGTH",
    )

    def execute(self, context: bpy.types.Context) -> set[str]:
        curve_obj, setup = _resolve_curve_and_setup(context)
        if curve_obj is None or curve_obj.data is None:
            self.report({"ERROR"}, "No walk path curve found.")
            return {"CANCELLED"}

        restore_edit = getattr(curve_obj, "mode", "OBJECT") == "EDIT"
        if restore_edit:
            bpy.ops.object.mode_set(mode="OBJECT")

        try:
            mw = curve_obj.matrix_world.copy()
            mw_inv = mw.inverted()
            up = Vector((0.0, 0.0, 1.0))

            # Preserve current curve start point in world space
            p0 = mw.translation.copy()
            if curve_obj.data.splines:
                sp0 = curve_obj.data.splines[0]
                if sp0.type == "BEZIER" and len(sp0.bezier_points) > 0:
                    p0 = mw @ sp0.bezier_points[0].co
                elif len(sp0.points) > 0:
                    p = sp0.points[0].co
                    p0 = mw @ Vector((p.x, p.y, p.z))

            # Preserve initial horizontal facing heading
            fwd = Vector((0.0, -1.0, 0.0))
            if setup is not None and setup.armature_object is not None:
                arm = setup.armature_object
                cached = footwork_solver._CYCLE_CACHE.get(arm.name)
                if cached is not None:
                    fv = cached.fwd_ref_world.copy()
                    fv.z = 0.0
                    if fv.length_squared > 1e-8:
                        fwd = fv.normalized()
                else:
                    fv = arm.matrix_world.to_3x3() @ Vector((0.0, -1.0, 0.0))
                    fv.z = 0.0
                    if fv.length_squared > 1e-8:
                        fwd = fv.normalized()
            right = fwd.cross(up)
            if right.length_squared < 1e-8:
                right = Vector((1.0, 0.0, 0.0))
            else:
                right.normalize()

            S = max(1.0, float(self.scale))
            curve_obj.data.splines.clear()
            spline = curve_obj.data.splines.new(type="BEZIER")

            if self.shape == "CIRCLE":
                R = max(1.0, 0.35 * S)
                C = p0 + right * R
                k = 0.55228475 * R
                pts_spec = [
                    (C - right * R, -fwd * k, fwd * k),
                    (C + fwd * R, -right * k, right * k),
                    (C + right * R, fwd * k, -fwd * k),
                    (C - fwd * R, right * k, -right * k),
                ]
                spline.bezier_points.add(len(pts_spec) - 1)
                spline.use_cyclic_u = True
                for bp, (co_w, hl_off, hr_off) in zip(spline.bezier_points, pts_spec):
                    bp.handle_left_type = "FREE"
                    bp.handle_right_type = "FREE"
                    bp.co = mw_inv @ co_w
                    bp.handle_left = mw_inv @ (co_w + hl_off)
                    bp.handle_right = mw_inv @ (co_w + hr_off)
            else:
                if self.shape == "LINE":
                    pts_w = [p0, p0 + fwd * (0.5 * S), p0 + fwd * S]
                    cyclic = False
                elif self.shape == "S_CURVE":
                    pts_w = [
                        p0,
                        p0 + fwd * (0.33 * S) + right * (0.24 * S),
                        p0 + fwd * (0.67 * S) - right * (0.24 * S),
                        p0 + fwd * S,
                    ]
                    cyclic = False
                elif self.shape == "TURN_90":
                    pts_w = [
                        p0,
                        p0 + fwd * (0.45 * S),
                        p0 + fwd * (0.65 * S) + right * (0.20 * S),
                        p0 + fwd * (0.65 * S) + right * (0.65 * S),
                    ]
                    cyclic = False
                elif self.shape == "U_TURN":
                    pts_w = [
                        p0,
                        p0 + fwd * (0.6 * S),
                        p0 + fwd * (0.85 * S) + right * (0.25 * S),
                        p0 + fwd * (0.6 * S) + right * (0.50 * S),
                        p0 + right * (0.50 * S),
                    ]
                    cyclic = False
                else:  # FIGURE_8
                    R = max(1.0, 0.28 * S)
                    pts_w = [
                        p0,
                        p0 + fwd * R + right * (0.8 * R),
                        p0 + fwd * (2.0 * R),
                        p0 + fwd * R - right * (0.8 * R),
                        p0,
                        p0 - fwd * R + right * (0.8 * R),
                        p0 - fwd * (2.0 * R),
                        p0 - fwd * R - right * (0.8 * R),
                    ]
                    cyclic = True

                spline.bezier_points.add(len(pts_w) - 1)
                spline.use_cyclic_u = cyclic
                for bp, co_w in zip(spline.bezier_points, pts_w):
                    bp.co = mw_inv @ co_w
                    bp.handle_left_type = "AUTO"
                    bp.handle_right_type = "AUTO"

            curve_obj.data.update_tag()
            _resolve_after_curve_edit(context.scene, setup, curve_obj)
        finally:
            if restore_edit and curve_obj.name in context.view_layer.objects:
                context.view_layer.objects.active = curve_obj
                bpy.ops.object.mode_set(mode="EDIT")

        self.report({"INFO"}, f"Applied '{self.shape}' path preset.")
        return {"FINISHED"}


class FOOTWORK_OT_subdivide_path(bpy.types.Operator):
    """Subdivide every segment of the walk path while preserving its exact shape"""

    bl_idname = "footwork.subdivide_path"
    bl_label = "Subdivide Walk Path"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        curve_obj, setup = _resolve_curve_and_setup(context)
        if curve_obj is None or not curve_obj.data.splines:
            self.report({"ERROR"}, "No walk path curve found.")
            return {"CANCELLED"}

        restore_edit = getattr(curve_obj, "mode", "OBJECT") == "EDIT"
        if restore_edit:
            bpy.ops.object.mode_set(mode="OBJECT")

        try:
            total_new = 0
            for spline in curve_obj.data.splines:
                if spline.type == "BEZIER":
                    bps = spline.bezier_points
                    n = len(bps)
                    if n < 2:
                        continue
                    cyclic = bool(spline.use_cyclic_u)
                    n_segs = n if cyclic else (n - 1)
                    old = [
                        (
                            bp.co.copy(),
                            bp.handle_left.copy(),
                            bp.handle_right.copy(),
                            float(bp.tilt),
                            float(bp.radius),
                        )
                        for bp in bps
                    ]
                    out_pts: list[list] = [
                        [co.copy(), hl.copy(), hr.copy(), tilt, rad]
                        for (co, hl, hr, tilt, rad) in old
                    ]
                    interleaved: list[list] = []
                    for i in range(n_segs):
                        j = (i + 1) % n
                        p0, _hl0, p1, t0, r0 = out_pts[i]
                        p3, p2, _hr3, t1, r1 = out_pts[j]
                        # Exact De Casteljau subdivision at t = 0.5
                        p01 = 0.5 * (p0 + p1)
                        p12 = 0.5 * (p1 + p2)
                        p23 = 0.5 * (p2 + p3)
                        p012 = 0.5 * (p01 + p12)
                        p123 = 0.5 * (p12 + p23)
                        p0123 = 0.5 * (p012 + p123)
                        out_pts[i][2] = p01
                        out_pts[j][1] = p23
                        interleaved.append(out_pts[i])
                        interleaved.append(
                            [p0123, p012, p123, 0.5 * (t0 + t1), 0.5 * (r0 + r1)]
                        )
                    if not cyclic:
                        interleaved.append(out_pts[n - 1])
                    bps.add(len(interleaved) - n)
                    for bp in bps:
                        bp.handle_left_type = "FREE"
                        bp.handle_right_type = "FREE"
                    for bp, (co, hl, hr, tilt, rad) in zip(bps, interleaved):
                        bp.co = co
                        bp.handle_left = hl
                        bp.handle_right = hr
                        bp.tilt = tilt
                        bp.radius = rad
                    total_new += len(interleaved)
                else:
                    pts = spline.points
                    n = len(pts)
                    if n < 2:
                        continue
                    cyclic = bool(spline.use_cyclic_u)
                    n_segs = n if cyclic else (n - 1)
                    old = [
                        (pt.co.copy(), float(pt.tilt), float(pt.radius))
                        for pt in pts
                    ]
                    interleaved_p = []
                    for i in range(n_segs):
                        j = (i + 1) % n
                        c0, t0, r0 = old[i]
                        c1, t1, r1 = old[j]
                        interleaved_p.append((c0, t0, r0))
                        cm = (
                            0.5 * (c0[0] + c1[0]),
                            0.5 * (c0[1] + c1[1]),
                            0.5 * (c0[2] + c1[2]),
                            0.5 * (c0[3] + c1[3]),
                        )
                        interleaved_p.append((cm, 0.5 * (t0 + t1), 0.5 * (r0 + r1)))
                    if not cyclic:
                        interleaved_p.append(old[n - 1])
                    pts.add(len(interleaved_p) - n)
                    for pt, (co, tilt, rad) in zip(pts, interleaved_p):
                        pt.co = co
                        pt.tilt = tilt
                        pt.radius = rad
                    total_new += len(interleaved_p)

            curve_obj.data.update_tag()
            _resolve_after_curve_edit(context.scene, setup, curve_obj)
        finally:
            if restore_edit and curve_obj.name in context.view_layer.objects:
                context.view_layer.objects.active = curve_obj
                bpy.ops.object.mode_set(mode="EDIT")

        self.report({"INFO"}, f"Subdivided path ({total_new} control points).")
        return {"FINISHED"}


class FOOTWORK_OT_toggle_cyclic_path(bpy.types.Operator):
    """Toggle open/closed cyclic loop on the active walk path curve"""

    bl_idname = "footwork.toggle_cyclic_path"
    bl_label = "Toggle Loop Path"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        curve_obj, setup = _resolve_curve_and_setup(context)
        if curve_obj is None or not curve_obj.data.splines:
            self.report({"ERROR"}, "No walk path curve found.")
            return {"CANCELLED"}
        for spline in curve_obj.data.splines:
            spline.use_cyclic_u = not bool(spline.use_cyclic_u)
        is_cyclic = bool(curve_obj.data.splines[0].use_cyclic_u)
        curve_obj.data.update_tag()
        _resolve_after_curve_edit(context.scene, setup, curve_obj)
        self.report(
            {"INFO"},
            f"Path '{curve_obj.name}' is now {'Cyclic Loop' if is_cyclic else 'Open Path'}.",
        )
        return {"FINISHED"}


class FOOTWORK_OT_fit_timeline_to_path(bpy.types.Operator):
    """Adjust timeline end frame to match the natural walk duration along the path"""

    bl_idname = "footwork.fit_timeline_to_path"
    bl_label = "Fit Timeline to Walk"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        setup = properties.get_active_setup(context.scene)
        return (
            setup is not None
            and setup.armature_object is not None
            and setup.path_object is not None
            and setup.source_action is not None
        )

    def execute(self, context: bpy.types.Context) -> set[str]:
        scene = context.scene
        setup = properties.get_active_setup(scene)
        if setup is None or setup.path_object is None:
            return {"CANCELLED"}
        try:
            analysis = footwork_solver.analyze_source_cycle(scene, setup)
            sampler = curve_sampler.CurveArcLengthSampler(
                setup.path_object,
                samples_per_segment=footwork_solver._get_samples_per_segment(),
            )
            stop_at_end = bool(setup.stop_at_end) and (not sampler.cyclic)
            travel_dist = max(
                0.1,
                sampler.total_length
                - float(setup.start_offset)
                - (float(setup.end_offset) if stop_at_end else 0.0),
            )
            speed = max(0.1, float(analysis.avg_speed) * float(setup.speed_scale))
            fps = float(scene.render.fps) / max(1.0, float(scene.render.fps_base))
            pause_sum = sum(
                int(ev.pause_frames)
                for ev in setup.path_events
                if ev.enabled and ev.event_type == "PAUSE"
            )
            walk_frames = (
                int(math.ceil((travel_dist / speed) * fps))
                + int(getattr(setup, "start_delay_frames", 0))
                + int(round(0.5 * int(getattr(setup, "ease_in_frames", 0))))
                + (int(setup.settle_frames) if stop_at_end else 0)
                + pause_sum
            )
            walk_frames = max(12, walk_frames)
            live_handlers.push_suppress()
            try:
                if setup.use_scene_frame_range:
                    f_start = int(scene.frame_start)
                    scene.frame_end = f_start + walk_frames
                    f_end = scene.frame_end
                else:
                    f_start = int(setup.frame_start)
                    setup.frame_end = f_start + walk_frames
                    f_end = setup.frame_end
                footwork_solver.solve_walk_on_path(scene, setup, force_reanalyze=False)
                live_handlers.record_setup_signatures(setup, scene=scene)
            finally:
                live_handlers.pop_suppress()
        except Exception as exc:
            self.report({"ERROR"}, f"Fit timeline failed: {exc}")
            return {"CANCELLED"}

        live_handlers.tag_redraw_all_views()
        self.report({"INFO"}, f"Fit timeline range to frames {f_start}–{f_end}.")
        return {"FINISHED"}


class FOOTWORK_OT_remove_setup(bpy.types.Operator):
    """Remove the active character setup from FootWork (keeps rig, curve, and actions)"""

    bl_idname = "footwork.remove_setup"
    bl_label = "Remove Setup"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        state = getattr(context.scene, "footwork_state", None)
        return state is not None and len(state.setups) > 0

    def execute(self, context: bpy.types.Context) -> set[str]:
        state = context.scene.footwork_state
        if len(state.setups) == 0:
            return {"CANCELLED"}
        idx = max(0, min(state.active_setup_index, len(state.setups) - 1))
        arm_obj = state.setups[idx].armature_object
        arm_name = arm_obj.name if arm_obj is not None else None
        state.setups.remove(idx)
        state.active_setup_index = max(0, min(idx, len(state.setups) - 1))
        if arm_name and not any(
            s.armature_object is not None and s.armature_object.name == arm_name
            for s in state.setups
        ):
            footwork_solver.invalidate_rig_cache(arm_name)
        live_handlers.tag_redraw_all_views()
        self.report({"INFO"}, "Removed FootWork setup entry.")
        return {"FINISHED"}


class FOOTWORK_OT_select_setup_target(bpy.types.Operator):
    """Quickly select the active setup's armature rig or path curve"""

    bl_idname = "footwork.select_setup_target"
    bl_label = "Select Rig or Path"
    bl_options = {"REGISTER", "UNDO"}

    target: bpy.props.EnumProperty(
        name="Target",
        items=[("RIG", "Rig", "Select character armature in Pose Mode"), ("PATH", "Path", "Select walk path curve")],
        default="RIG",
    )

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        setup = properties.get_active_setup(context.scene)
        return setup is not None

    def execute(self, context: bpy.types.Context) -> set[str]:
        setup = properties.get_active_setup(context.scene)
        if setup is None:
            return {"CANCELLED"}
        obj = setup.armature_object if self.target == "RIG" else setup.path_object
        if obj is None or obj.name not in context.view_layer.objects:
            self.report({"WARNING"}, f"Setup has no accessible {self.target.lower()} object.")
            return {"CANCELLED"}
        if context.active_object is not None and context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        for ob in context.view_layer.objects:
            ob.select_set(False)
        obj.select_set(True)
        context.view_layer.objects.active = obj
        if self.target == "RIG" and obj.type == "ARMATURE":
            bpy.ops.object.mode_set(mode="POSE")
        return {"FINISHED"}


class FOOTWORK_OT_apply_mocap_preset(bpy.types.Operator):
    """Apply a bundled B_retarget_rigify walk mocap clip (auto-scaled, stabilized, IK-snapped)"""

    bl_idname = "footwork.apply_mocap_preset"
    bl_label = "Apply Mocap Walk Clip"
    bl_options = {"REGISTER", "UNDO"}

    preset: bpy.props.EnumProperty(
        name="Mocap Clip",
        items=rigify_retarget.MOCAP_PRESET_ITEMS,
        default="STANDARD_WALK",
    )

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        setup = properties.get_active_setup(context.scene)
        return setup is not None and setup.armature_object is not None

    def execute(self, context: bpy.types.Context) -> set[str]:
        scene = context.scene
        setup = properties.get_active_setup(scene)
        if setup is None or setup.armature_object is None:
            return {"CANCELLED"}
        arm_obj = setup.armature_object

        prev_solving = live_handlers._IS_SOLVING
        live_handlers._IS_SOLVING = True
        live_handlers.push_suppress()
        try:
            setup.mocap_preset = self.preset
            if self.preset == "NONE":
                act = procedural_gait.generate_procedural_walk_action(scene, arm_obj, setup)
                footwork_solver.invalidate_rig_cache(arm_obj.name)
                if setup.path_object is not None:
                    footwork_solver.solve_walk_on_path(scene, setup, force_reanalyze=False)
                    live_handlers.record_setup_signatures(setup, scene=scene)
            else:
                act = rigify_retarget.generate_mocap_preset_action(scene, arm_obj, setup, self.preset)
                footwork_solver.invalidate_rig_cache(arm_obj.name)
                if setup.path_object is not None:
                    footwork_solver.solve_walk_on_path(scene, setup, force_reanalyze=True)
                    live_handlers.record_setup_signatures(setup, scene=scene)
            setup.status_message = f"Loaded mocap '{act.name}'"
        except Exception as exc:
            self.report({"ERROR"}, f"Mocap clip failed: {exc}")
            return {"CANCELLED"}
        finally:
            live_handlers.pop_suppress()
            live_handlers._IS_SOLVING = prev_solving

        live_handlers.tag_redraw_all_views()
        self.report({"INFO"}, setup.status_message)
        return {"FINISHED"}


class FOOTWORK_OT_convert_retargeted_action(bpy.types.Operator):
    """Convert raw FK-leg or root-motion Rigify walk action to in-place IK legs for zero-slide paths"""

    bl_idname = "footwork.convert_retargeted_action"
    bl_label = "Convert FK / Root-Motion Walk"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        setup = properties.get_active_setup(context.scene)
        if setup is None or setup.armature_object is None:
            return False
        if not rig_analyzer.is_rigify_rig(setup.armature_object):
            return False
        src = setup.source_action or (
            setup.armature_object.animation_data.action
            if setup.armature_object.animation_data is not None
            else None
        )
        return src is not None

    def execute(self, context: bpy.types.Context) -> set[str]:
        scene = context.scene
        setup = properties.get_active_setup(scene)
        if setup is None or setup.armature_object is None:
            return {"CANCELLED"}
        arm_obj = setup.armature_object
        src = setup.source_action or (
            arm_obj.animation_data.action if arm_obj.animation_data is not None else None
        )
        if src is None:
            self.report({"ERROR"}, "No source Action assigned or active on rig.")
            return {"CANCELLED"}

        prev_solving = live_handlers._IS_SOLVING
        live_handlers._IS_SOLVING = True
        live_handlers.push_suppress()
        try:
            converted = rigify_retarget.convert_retargeted_action_for_rig(
                scene, arm_obj, setup, src
            )
            setup.mocap_preset = "NONE"
            setup.source_action = converted
            footwork_solver.invalidate_rig_cache(arm_obj.name)
            if setup.path_object is not None:
                footwork_solver.solve_walk_on_path(scene, setup, force_reanalyze=True)
                live_handlers.record_setup_signatures(setup, scene=scene)
            setup.status_message = f"Converted '{converted.name}' to in-place IK"
        except Exception as exc:
            self.report({"ERROR"}, f"Action conversion failed: {exc}")
            return {"CANCELLED"}
        finally:
            live_handlers.pop_suppress()
            live_handlers._IS_SOLVING = prev_solving

        live_handlers.tag_redraw_all_views()
        self.report({"INFO"}, setup.status_message)
        return {"FINISHED"}


class FOOTWORK_OT_import_blend_walk_action(bpy.types.Operator):
    """Import a walk Action from an external .blend file (auto-converts Rigify FK/root-motion)"""

    bl_idname = "footwork.import_blend_walk_action"
    bl_label = "Import .blend Walk Action"
    bl_options = {"REGISTER", "UNDO"}

    filepath: bpy.props.StringProperty(
        name="Blend File",
        subtype="FILE_PATH",
        default="",
    )
    filter_glob: bpy.props.StringProperty(
        default="*.blend",
        options={"HIDDEN"},
    )
    action_name: bpy.props.StringProperty(
        name="Action Name",
        description="Optional specific Action name to import from the .blend file",
        default="",
    )

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        setup = properties.get_active_setup(context.scene)
        return setup is not None and setup.armature_object is not None

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        if self.filepath:
            return self.execute(context)
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        import os

        scene = context.scene
        setup = properties.get_active_setup(scene)
        if setup is None or setup.armature_object is None:
            return {"CANCELLED"}
        arm_obj = setup.armature_object
        abs_path = bpy.path.abspath(self.filepath)
        if not abs_path or not os.path.isfile(abs_path):
            self.report({"ERROR"}, f"Blend file not found: {self.filepath}")
            return {"CANCELLED"}

        loaded_actions: list[bpy.types.Action] = []
        try:
            with bpy.data.libraries.load(abs_path, link=False) as (data_from, data_to):
                avail = list(data_from.actions)
                if not avail:
                    self.report({"ERROR"}, "No Actions found inside selected .blend file.")
                    return {"CANCELLED"}
                if self.action_name and self.action_name in avail:
                    data_to.actions = [self.action_name]
                else:
                    data_to.actions = [avail[0]]
            loaded_actions = [a for a in data_to.actions if a is not None]
        except Exception as exc:
            self.report({"ERROR"}, f"Failed to read .blend file: {exc}")
            return {"CANCELLED"}

        if not loaded_actions:
            self.report({"ERROR"}, "Could not load Action from .blend file.")
            return {"CANCELLED"}

        src_act = loaded_actions[0]
        src_act.use_fake_user = True
        prev_solving = live_handlers._IS_SOLVING
        live_handlers._IS_SOLVING = True
        live_handlers.push_suppress()
        try:
            prof = rigify_custom.inspect_rigify_profile(arm_obj)
            src_slot = compat.find_object_slot(src_act, arm_obj)
            final_act = src_act
            if prof is not None and rigify_retarget.needs_rigify_mocap_conversion(
                arm_obj, prof, src_act, src_slot
            ):
                final_act = rigify_retarget.convert_retargeted_action_for_rig(
                    scene, arm_obj, setup, src_act
                )
            setup.mocap_preset = "NONE"
            setup.source_action = final_act
            footwork_solver.invalidate_rig_cache(arm_obj.name)
            if setup.path_object is not None:
                footwork_solver.solve_walk_on_path(scene, setup, force_reanalyze=True)
                live_handlers.record_setup_signatures(setup, scene=scene)
            setup.status_message = f"Imported '{final_act.name}'"
        except Exception as exc:
            self.report({"ERROR"}, f"Import walk failed: {exc}")
            return {"CANCELLED"}
        finally:
            live_handlers.pop_suppress()
            live_handlers._IS_SOLVING = prev_solving

        live_handlers.tag_redraw_all_views()
        self.report({"INFO"}, setup.status_message)
        return {"FINISHED"}


class FOOTWORK_OT_retarget_to_rigify(bpy.types.Operator):
    """Retarget an external animated armature (Mixamo T-Pose, UE, Unity, BVH, VRM) onto this Custom Rigify rig"""

    bl_idname = "footwork.retarget_to_rigify"
    bl_label = "Retarget Armature to Rigify"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        setup = properties.get_active_setup(context.scene)
        if setup is None or setup.armature_object is None:
            return False
        if setup.retarget_source_armature is None or setup.retarget_source_armature == setup.armature_object:
            return False
        return rig_analyzer.is_rigify_human_rig(setup.armature_object)

    def execute(self, context: bpy.types.Context) -> set[str]:
        scene = context.scene
        setup = properties.get_active_setup(scene)
        if setup is None or setup.armature_object is None or setup.retarget_source_armature is None:
            return {"CANCELLED"}
        prev_solving = live_handlers._IS_SOLVING
        live_handlers._IS_SOLVING = True
        live_handlers.push_suppress()
        try:
            out_act = rigify_retarget.retarget_external_armature_to_rigify(
                scene,
                setup.retarget_source_armature,
                setup.armature_object,
                setup,
            )
            setup.mocap_preset = "NONE"
            setup.source_action = out_act
            footwork_solver.invalidate_rig_cache(setup.armature_object.name)
            if setup.path_object is not None:
                footwork_solver.solve_walk_on_path(scene, setup, force_reanalyze=True)
                live_handlers.record_setup_signatures(setup, scene=scene)
            setup.status_message = f"Retargeted '{out_act.name}'"
        except Exception as exc:
            self.report({"ERROR"}, f"Retarget failed: {exc}")
            return {"CANCELLED"}
        finally:
            live_handlers.pop_suppress()
            live_handlers._IS_SOLVING = prev_solving

        live_handlers.tag_redraw_all_views()
        self.report({"INFO"}, setup.status_message)
        return {"FINISHED"}


CLASSES = (
    FOOTWORK_OT_quick_walk_path,
    FOOTWORK_OT_assign_from_selection,
    FOOTWORK_OT_auto_detect_rig,
    FOOTWORK_OT_add_foot_slot,
    FOOTWORK_OT_remove_foot_slot,
    FOOTWORK_OT_generate_procedural_cycle,
    FOOTWORK_OT_update_walk_path,
    FOOTWORK_OT_toggle_edit_path,
    FOOTWORK_OT_bake_and_unlink,
    FOOTWORK_OT_restore_original,
    FOOTWORK_OT_create_demo_rig,
    FOOTWORK_OT_generate_from_metarig,
    FOOTWORK_OT_add_path_event,
    FOOTWORK_OT_remove_path_event,
    FOOTWORK_OT_move_path_event,
    FOOTWORK_OT_create_crowd,
    FOOTWORK_OT_update_all_setups,
    FOOTWORK_OT_make_override_and_walk,
    FOOTWORK_OT_push_to_nla,
    FOOTWORK_OT_reverse_path,
    FOOTWORK_OT_snap_path_to_ground,
    FOOTWORK_OT_smooth_path,
    FOOTWORK_OT_apply_style_preset,
    FOOTWORK_OT_reset_gait_defaults,
    FOOTWORK_OT_apply_path_preset,
    FOOTWORK_OT_subdivide_path,
    FOOTWORK_OT_toggle_cyclic_path,
    FOOTWORK_OT_fit_timeline_to_path,
    FOOTWORK_OT_remove_setup,
    FOOTWORK_OT_select_setup_target,
    FOOTWORK_OT_apply_mocap_preset,
    FOOTWORK_OT_convert_retargeted_action,
    FOOTWORK_OT_import_blend_walk_action,
    FOOTWORK_OT_retarget_to_rigify,
    path_draw.FOOTWORK_OT_draw_walk_path,
)
