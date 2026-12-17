# SPDX-License-Identifier: GPL-3.0-or-later
"""Operators for FootWork Walk Path."""

from __future__ import annotations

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
    rigify_human,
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
                if "torso" in arm_obj.pose.bones:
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
            live_handlers.record_setup_signatures(setup)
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
        setup.root_bone = root_pb.name
        _populate_feet_collection(setup, foot_pbs)
        det = rig_analyzer.auto_detect_rig_controls(arm_obj)
        if det.get("pelvis") is not None and det["pelvis"] != root_pb:
            setup.pelvis_bone = det["pelvis"].name
        footwork_solver.invalidate_rig_cache(arm_obj.name)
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
        setup.root_bone = det["root"].name
        setup.pelvis_bone = det["pelvis"].name if det["pelvis"] is not None else ""
        _populate_feet_collection(setup, det["feet"])
        _auto_fit_gait_scale(arm_obj, setup)
        footwork_solver.invalidate_rig_cache(arm_obj.name)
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
        idx = max(0, min(setup.active_foot_index, len(setup.foot_bones) - 1))
        setup.foot_bones.remove(idx)
        setup.active_foot_index = max(0, min(idx, len(setup.foot_bones) - 1))
        footwork_solver.invalidate_rig_cache(
            setup.armature_object.name if setup.armature_object else None
        )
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
                live_handlers.record_setup_signatures(setup)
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
            live_handlers.record_setup_signatures(setup)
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
            for obj in context.scene.objects:
                obj.select_set(False)
            arm_obj.select_set(True)
            context.view_layer.objects.active = arm_obj
            bpy.ops.object.mode_set(mode="POSE")
        else:
            if context.active_object is not None and context.mode != "OBJECT":
                bpy.ops.object.mode_set(mode="OBJECT")
            for obj in context.scene.objects:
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
            live_handlers.record_setup_signatures(setup)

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
                live_handlers.record_setup_signatures(setup)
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
                live_handlers.record_setup_signatures(setup)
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
                live_handlers.record_setup_signatures(s)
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
    if (
        setup is not None
        and setup.path_object == curve_obj
        and setup.armature_object is not None
        and setup.source_action is not None
    ):
        live_handlers.push_suppress()
        try:
            footwork_solver.solve_walk_on_path(scene, setup, force_reanalyze=False)
            live_handlers.record_setup_signatures(setup)
        finally:
            live_handlers.pop_suppress()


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
                live_handlers.record_setup_signatures(setup)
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
            live_handlers.record_setup_signatures(setup)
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
    path_draw.FOOTWORK_OT_draw_walk_path,
)
