# SPDX-License-Identifier: GPL-3.0-or-later
"""3D Viewport Sidebar UI panels and lists for FootWork Walk Path."""

from __future__ import annotations

import bpy

from . import library_rigs, properties, rig_analyzer, rust_backend


class FOOTWORK_UL_setup_list(bpy.types.UIList):
    """List of FootWork character setups in the active scene."""

    def draw_item(
        self,
        context,
        layout,
        data,
        item,
        icon,
        active_data,
        active_propname,
        index,
    ):
        arm = item.armature_object
        label = arm.name if arm is not None else item.setup_label
        if self.layout_type in {"DEFAULT", "COMPACT"}:
            row = layout.row(align=True)
            row.label(text=label, icon="ARMATURE_DATA")
            row.label(text=f"{len(item.foot_bones)}f", icon="POSE_HLT")
        elif self.layout_type == "GRID":
            layout.alignment = "CENTER"
            layout.label(text=label, icon="ARMATURE_DATA")


class FOOTWORK_UL_foot_list(bpy.types.UIList):
    """List of foot/hoof/paw IK target bones for the active setup."""

    def draw_item(
        self,
        context,
        layout,
        data,
        item,
        icon,
        active_data,
        active_propname,
        index,
    ):
        setup = data
        arm = setup.armature_object
        if self.layout_type in {"DEFAULT", "COMPACT"}:
            row = layout.row(align=True)
            if arm is not None and arm.data is not None:
                row.prop_search(item, "bone_name", arm.data, "bones", text="")
            else:
                row.prop(item, "bone_name", text="")
        elif self.layout_type == "GRID":
            layout.alignment = "CENTER"
            layout.label(text=item.bone_name or "Foot", icon="BONE_DATA")


class FOOTWORK_UL_event_list(bpy.types.UIList):
    """List of Pause, Speed, Gait, and Facing events placed along the walk path."""

    _ICONS = {
        "PAUSE": "PAUSE",
        "SPEED": "DRIVER_DISTANCE",
        "GAIT": "POSE_HLT",
        "FACING": "ORIENTATION_LOCAL",
    }

    def draw_item(
        self,
        context,
        layout,
        data,
        item,
        icon,
        active_data,
        active_propname,
        index,
    ):
        pct = int(round(item.path_factor * 100.0))
        if item.event_type == "PAUSE":
            detail = f"Pause {item.pause_frames}f"
        elif item.event_type == "SPEED":
            detail = f"Speed {item.speed_multiplier:.2f}x"
        elif item.event_type == "GAIT":
            detail = item.gait_action.name if item.gait == "CUSTOM_ACTION" and item.gait_action else item.gait
        else:
            detail = f"{item.facing_angle:.0f}deg" if item.facing_mode == "CUSTOM" else item.facing_mode
        title = item.label or detail
        ev_icon = self._ICONS.get(item.event_type, "MARKER")

        if self.layout_type in {"DEFAULT", "COMPACT"}:
            row = layout.row(align=True)
            row.prop(item, "enabled", text="")
            row.label(text=f"{pct}% | {title}", icon=ev_icon)
        elif self.layout_type == "GRID":
            layout.alignment = "CENTER"
            layout.label(text=f"{pct}%", icon=ev_icon)


class FOOTWORK_PT_main(bpy.types.Panel):
    """Main FootWork Walk Path panel in the 3D Viewport sidebar."""

    bl_label = "FootWork Walk Path"
    bl_idname = "FOOTWORK_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "FootWork"

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        scene = context.scene
        state = getattr(scene, "footwork_state", None)
        if state is None:
            return

        setup = properties.get_active_setup(scene)

        # Engine performance badge
        eng_row = layout.row(align=True)
        if rust_backend.is_available():
            if setup is not None and setup.last_step_count > 0:
                eng_row.label(
                    text=f"Rust Native v2.0 • {setup.last_solve_ms:.2f} ms",
                    icon="LIGHT_SUN",
                )
            else:
                eng_row.label(text="Rust Native Engine v2.0 Active", icon="LIGHT_SUN")
        else:
            eng_row.label(text="Python Fallback Solver", icon="INFO")

        active_obj = context.active_object
        if active_obj is not None and rig_analyzer.is_rigify_metarig(active_obj):
            col = layout.column(align=True)
            col.scale_y = 1.4
            col.operator(
                "footwork.generate_from_metarig",
                text="Generate Rigify Rig & Walk Path",
                icon="ARMATURE_DATA",
            )
            return

        link_info = library_rigs.inspect_rig_link_status(active_obj)
        if link_info["needs_override"]:
            box_ov = layout.box()
            box_ov.label(text=link_info["label"], icon="LINK_BLEND")
            col_ov = box_ov.column(align=True)
            col_ov.scale_y = 1.25
            col_ov.operator(
                "footwork.make_override_and_walk",
                text="Make Override & Walk Path",
                icon="LIBRARY_DATA_OVERRIDE",
            )

        # Primary 1-click CTA + Draw Path CTA
        col = layout.column(align=True)
        col.scale_y = 1.4
        col.operator(
            "footwork.quick_walk_path",
            text="Create Walk Path",
            icon="CURVE_PATH",
        )
        layout.operator(
            "footwork.draw_walk_path",
            text="Draw Walk Path",
            icon="GREASEPENCIL",
        )

        if len(state.setups) > 1:
            layout.template_list(
                "FOOTWORK_UL_setup_list",
                "",
                state,
                "setups",
                state,
                "active_setup_index",
                rows=2,
            )

        if setup is None:
            box = layout.box()
            box.label(text="Rigify Human / Biped / Creature:", icon="INFO")
            box.label(text="1. Select Feet + Root (or Linked Rig)")
            box.label(text="2. Click 'Create Walk Path' above")
            col_rig = layout.column(align=True)
            op_r = col_rig.operator(
                "footwork.create_demo_rig",
                text="Spawn Rigify Human",
                icon="USER",
            )
            op_r.rig_kind = "RIGIFY_HUMAN"
            row = col_rig.row(align=True)
            op_b = row.operator(
                "footwork.create_demo_rig", text="Demo Biped", icon="OUTLINER_OB_ARMATURE"
            )
            op_b.rig_kind = "BIPED"
            op_h = row.operator(
                "footwork.create_demo_rig", text="Demo Horse", icon="OUTLINER_OB_ARMATURE"
            )
            op_h.rig_kind = "QUADRUPED"
            return

        if setup.armature_object is not None:
            if getattr(setup.armature_object, "override_library", None) is not None:
                row_ov = layout.row(align=True)
                row_ov.label(text="Library Override Rig (Editable)", icon="LIBRARY_DATA_OVERRIDE")
            if rig_analyzer.is_rigify_human_rig(setup.armature_object):
                row_badge = layout.row(align=True)
                row_badge.label(text="Rigify Human Rig Detected", icon="CHECKBOX_HLT")

        row = layout.row(align=True)
        in_edit = (
            setup.path_object is not None
            and context.active_object == setup.path_object
            and context.mode == "EDIT_CURVE"
        )
        row.operator(
            "footwork.toggle_edit_path",
            text="Back to Pose Mode" if in_edit else "Edit Path Curve",
            icon="POSE_HLT" if in_edit else "EDITMODE_HLT",
            depress=in_edit,
        )
        row.operator(
            "footwork.update_walk_path",
            text="",
            icon="FILE_REFRESH",
        )

        # Quick path utility row
        if setup.path_object is not None:
            p_row = layout.row(align=True)
            p_row.operator("footwork.reverse_path", text="Reverse", icon="ARROW_LEFTRIGHT")
            p_row.operator("footwork.smooth_path", text="Smooth", icon="SMOOTHCURVE")
            p_row.operator("footwork.snap_path_to_ground", text="Snap Ground", icon="SNAP_FACE")

        # Status & metrics box
        box = layout.box()
        box.label(text=setup.status_message or "Ready", icon="CHECKMARK")
        if setup.last_step_count > 0:
            sub = box.row(align=True)
            sub.label(text=f"Len: {setup.last_path_length_m:.2f}m")
            sub.label(text=f"Steps: {setup.last_step_count}")
            sub.label(text=f"Slide: {setup.last_max_slide_mm:.1f}mm")


class FOOTWORK_PT_rig_bones(bpy.types.Panel):
    """Rig, root, pelvis, and foot IK bone assignments."""

    bl_label = "Rig & Foot Controls"
    bl_idname = "FOOTWORK_PT_rig_bones"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "FootWork"
    bl_parent_id = "FOOTWORK_PT_main"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return properties.get_active_setup(context.scene) is not None

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        setup = properties.get_active_setup(context.scene)
        if setup is None:
            return

        layout.use_property_split = True
        layout.use_property_decorate = False

        layout.prop(setup, "armature_object")
        arm = setup.armature_object
        if arm is not None and arm.data is not None:
            layout.prop_search(setup, "root_bone", arm.data, "bones", text="Root")
            layout.prop_search(setup, "pelvis_bone", arm.data, "bones", text="Pelvis / Torso")
        else:
            layout.prop(setup, "root_bone", text="Root")
            layout.prop(setup, "pelvis_bone", text="Pelvis / Torso")

        layout.prop(setup, "forward_axis")

        row = layout.row()
        row.template_list(
            "FOOTWORK_UL_foot_list",
            "",
            setup,
            "foot_bones",
            setup,
            "active_foot_index",
            rows=3,
        )
        col = row.column(align=True)
        col.operator("footwork.add_foot_slot", icon="ADD", text="")
        col.operator("footwork.remove_foot_slot", icon="REMOVE", text="")

        row2 = layout.row(align=True)
        row2.operator("footwork.assign_from_selection", text="From Selection", icon="RESTRICT_SELECT_OFF")
        row2.operator("footwork.auto_detect_rig", text="Auto-Detect", icon="VIEWZOOM")


class FOOTWORK_PT_gait(bpy.types.Panel):
    """Source walk action and procedural gait / Rigify biomechanics generator."""

    bl_label = "Walk Cycle & Rigify Gait"
    bl_idname = "FOOTWORK_PT_gait"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "FootWork"
    bl_parent_id = "FOOTWORK_PT_main"

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return properties.get_active_setup(context.scene) is not None

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        setup = properties.get_active_setup(context.scene)
        if setup is None:
            return

        layout.use_property_split = True
        layout.use_property_decorate = False

        layout.prop(setup, "source_action")
        layout.prop(setup, "use_manual_cycle_range")
        if setup.use_manual_cycle_range:
            row = layout.row(align=True)
            row.prop(setup, "cycle_start")
            row.prop(setup, "cycle_end")

        layout.separator()
        layout.prop(setup, "gait_preset")
        layout.prop(setup, "cycle_frames")
        layout.prop(setup, "stride_length")
        layout.prop(setup, "step_height")
        layout.prop(setup, "hip_bob")
        layout.prop(setup, "hip_sway")

        if setup.armature_object is not None and rig_analyzer.is_rigify_human_rig(
            setup.armature_object
        ):
            layout.separator()
            layout.prop(setup, "rigify_arm_mode")
            if setup.rigify_arm_mode != "KEEP":
                layout.prop(setup, "arm_swing_amount")
                if setup.rigify_arm_mode == "FK_SWING":
                    layout.prop(setup, "arm_spread_deg")
            layout.prop(setup, "foot_roll_amount")
            layout.prop(setup, "torso_lean_deg")
            layout.prop(setup, "step_width_offset")
            layout.prop(setup, "toe_out_deg")
            layout.prop(setup, "rigify_disable_ik_stretch")

        layout.operator(
            "footwork.generate_procedural_cycle",
            text="Generate Walk Cycle",
            icon="ANIM",
        )


class FOOTWORK_PT_path_solving(bpy.types.Panel):
    """Path curve, timing, zero-slide pinning, and terrain snapping."""

    bl_label = "Path, Zero-Slide & Terrain"
    bl_idname = "FOOTWORK_PT_path_solving"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "FootWork"
    bl_parent_id = "FOOTWORK_PT_main"

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return properties.get_active_setup(context.scene) is not None

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        setup = properties.get_active_setup(context.scene)
        if setup is None:
            return

        layout.use_property_split = True
        layout.use_property_decorate = False

        layout.prop(setup, "path_object")
        layout.prop(setup, "timing_mode")
        layout.prop(setup, "speed_scale")
        layout.prop(setup, "start_offset")

        layout.prop(setup, "use_scene_frame_range")
        if not setup.use_scene_frame_range:
            row = layout.row(align=True)
            row.prop(setup, "frame_start")
            row.prop(setup, "frame_end")

        layout.prop(setup, "stop_at_end")
        if setup.stop_at_end:
            layout.prop(setup, "settle_frames")

        layout.separator()
        layout.prop(setup, "foot_lock_strength")
        layout.prop(setup, "preserve_foot_roll")
        layout.prop(setup, "turn_smoothing")
        layout.prop(setup, "bank_into_turns")
        if setup.bank_into_turns:
            layout.prop(setup, "bank_amount")
        layout.prop(setup, "align_slope_pitch")
        if setup.align_slope_pitch:
            layout.prop(setup, "slope_lean_amount")
        layout.prop(setup, "adaptive_slope_speed")
        layout.prop(setup, "anti_overstretch")
        layout.prop(setup, "step_impact_weight")
        layout.prop(setup, "prevent_foot_collision")
        if setup.prevent_foot_collision:
            layout.prop(setup, "min_foot_separation")
        layout.prop(setup, "head_look_into_turns")

        layout.separator()
        layout.prop(setup, "ground_mode")
        if setup.ground_mode == "TERRAIN_MESH":
            layout.prop(setup, "ground_object")
            layout.prop(setup, "terrain_foot_conform")

        layout.prop(setup, "auto_contact_threshold")
        if not setup.auto_contact_threshold:
            layout.prop(setup, "contact_threshold")

        layout.separator()
        row = layout.row(align=True)
        row.prop(setup, "live_update", toggle=True)
        row.prop(setup, "show_footstep_overlay", toggle=True)


class FOOTWORK_PT_speed_events(bpy.types.Panel):
    """Speed ramps, start delay/ease-in, braking, pauses, and gait/facing markers."""

    bl_label = "Speed Ramps, Pauses & Gait Events"
    bl_idname = "FOOTWORK_PT_speed_events"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "FootWork"
    bl_parent_id = "FOOTWORK_PT_main"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return properties.get_active_setup(context.scene) is not None

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        setup = properties.get_active_setup(context.scene)
        if setup is None:
            return

        layout.use_property_split = True

        # Allow direct keyframe decoration on speed_scale
        col_s = layout.column()
        col_s.use_property_decorate = True
        col_s.prop(setup, "speed_scale")

        layout.use_property_decorate = False
        layout.prop(setup, "start_delay_frames")
        layout.prop(setup, "ease_in_frames")
        layout.prop(setup, "brake_distance")
        layout.prop(setup, "end_offset")

        layout.separator()
        layout.label(text="Path Events (Pause / Speed / Gait / Facing):", icon="MARKER_HLT")

        row = layout.row()
        row.template_list(
            "FOOTWORK_UL_event_list",
            "",
            setup,
            "path_events",
            setup,
            "active_event_index",
            rows=3,
        )
        col = row.column(align=True)
        op_add = col.operator("footwork.add_path_event", icon="ADD", text="")
        op_add.at_playhead = False
        col.operator("footwork.remove_path_event", icon="REMOVE", text="")
        col.separator()
        op_up = col.operator("footwork.move_path_event", icon="TRIA_UP", text="")
        op_up.direction = "UP"
        op_dn = col.operator("footwork.move_path_event", icon="TRIA_DOWN", text="")
        op_dn.direction = "DOWN"

        row_add = layout.row(align=True)
        for ev_t, lbl, ic in (
            ("PAUSE", "Pause", "PAUSE"),
            ("SPEED", "Speed", "DRIVER_DISTANCE"),
            ("GAIT", "Gait", "POSE_HLT"),
            ("FACING", "Facing", "ORIENTATION_LOCAL"),
        ):
            op = row_add.operator("footwork.add_path_event", text=lbl, icon=ic)
            op.event_type = ev_t
            op.at_playhead = True

        if len(setup.path_events) > 0:
            idx = max(0, min(setup.active_event_index, len(setup.path_events) - 1))
            ev = setup.path_events[idx]
            box = layout.box()
            box.use_property_split = True
            box.use_property_decorate = False
            box.prop(ev, "label")
            box.prop(ev, "event_type")
            box.prop(ev, "path_factor")
            if ev.event_type == "PAUSE":
                box.prop(ev, "pause_frames")
            elif ev.event_type == "SPEED":
                box.prop(ev, "speed_multiplier")
                box.prop(ev, "blend_distance")
            elif ev.event_type == "GAIT":
                box.prop(ev, "gait")
                if ev.gait == "CUSTOM_ACTION":
                    box.prop(ev, "gait_action")
                box.prop(ev, "blend_distance")
            elif ev.event_type == "FACING":
                box.prop(ev, "facing_mode")
                if ev.facing_mode == "CUSTOM":
                    box.prop(ev, "facing_angle")
                box.prop(ev, "blend_distance")


class FOOTWORK_PT_facing_turns(bpy.types.Panel):
    """Backwards walking, strafing, custom body angle, and corner turn-in-place."""

    bl_label = "Facing, Strafe & Turn-in-Place"
    bl_idname = "FOOTWORK_PT_facing_turns"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "FootWork"
    bl_parent_id = "FOOTWORK_PT_main"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return properties.get_active_setup(context.scene) is not None

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        setup = properties.get_active_setup(context.scene)
        if setup is None:
            return

        layout.use_property_split = True
        layout.use_property_decorate = False

        layout.prop(setup, "facing_mode")
        if setup.facing_mode == "CUSTOM":
            col_ang = layout.column()
            col_ang.use_property_decorate = True
            col_ang.prop(setup, "facing_angle")

        layout.separator()
        layout.prop(setup, "turn_in_place")
        if setup.turn_in_place:
            layout.prop(setup, "turn_in_place_angle")
            layout.prop(setup, "turn_in_place_speed")


class FOOTWORK_PT_stairs(bpy.types.Panel):
    """Stairs and ledge step-up detection, toe/heel swing clearance, and height smoothing."""

    bl_label = "Stairs & Step-Up Detection"
    bl_idname = "FOOTWORK_PT_stairs"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "FootWork"
    bl_parent_id = "FOOTWORK_PT_main"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return properties.get_active_setup(context.scene) is not None

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        setup = properties.get_active_setup(context.scene)
        if setup is None:
            return

        layout.use_property_split = True
        layout.use_property_decorate = False

        layout.prop(setup, "stair_mode")
        if setup.stair_mode:
            layout.prop(setup, "step_clearance")
            layout.prop(setup, "foot_length")
            layout.prop(setup, "body_height_smoothing")


class FOOTWORK_PT_look_at(bpy.types.Panel):
    """Aim head, neck, and chest smoothly toward a target object while walking."""

    bl_label = "Look-At Target"
    bl_idname = "FOOTWORK_PT_look_at"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "FootWork"
    bl_parent_id = "FOOTWORK_PT_main"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return properties.get_active_setup(context.scene) is not None

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        setup = properties.get_active_setup(context.scene)
        if setup is None:
            return

        layout.use_property_split = True
        layout.use_property_decorate = False

        layout.prop(setup, "look_at_target")
        col_i = layout.column()
        col_i.use_property_decorate = True
        col_i.prop(setup, "look_at_influence")
        layout.prop(setup, "look_at_max_angle")
        layout.prop(setup, "look_at_pitch")


class FOOTWORK_PT_crowd(bpy.types.Panel):
    """Multi-character crowds sharing a path with spacing, lanes, and phase offsets."""

    bl_label = "Multi-Character Crowd"
    bl_idname = "FOOTWORK_PT_crowd"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "FootWork"
    bl_parent_id = "FOOTWORK_PT_main"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return properties.get_active_setup(context.scene) is not None

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        setup = properties.get_active_setup(context.scene)
        if setup is None:
            return

        layout.use_property_split = True
        layout.use_property_decorate = False

        layout.prop(setup, "lateral_offset")
        layout.prop(setup, "phase_offset")
        layout.prop(setup, "sync_crowd_live")
        if setup.crowd_group:
            layout.prop(setup, "crowd_group")

        layout.separator()
        col = layout.column(align=True)
        col.operator("footwork.create_crowd", text="Create Crowd from Setup", icon="COMMUNITY")
        col.operator("footwork.update_all_setups", text="Update All Characters", icon="FILE_REFRESH")


class FOOTWORK_PT_bake_tools(bpy.types.Panel):
    """Exact bake, key reduction, non-destructive restore, and demo rigs."""

    bl_label = "Bake, Restore & Demo Rigs"
    bl_idname = "FOOTWORK_PT_bake_tools"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "FootWork"
    bl_parent_id = "FOOTWORK_PT_main"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        setup = properties.get_active_setup(context.scene)

        if setup is not None:
            nla_box = layout.box()
            nla_box.label(text="NLA & Acting Layer", icon="NLA")
            nla_box.prop(setup, "use_nla_layer")
            sub = nla_box.column(align=True)
            sub.enabled = setup.use_nla_layer
            sub.prop(setup, "acting_action")
            nla_box.operator(
                "footwork.push_to_nla",
                text="Push Walk to NLA Strip",
                icon="NLA_PUSHDOWN",
            )

            col = layout.column(align=True)
            op_exact = col.operator(
                "footwork.update_walk_path",
                text="Exact Depsgraph Solve",
                icon="KEYFRAME_HLT",
            )
            op_exact.exact_depsgraph_bake = True

            op_bake = col.operator(
                "footwork.bake_and_unlink",
                text="Bake & Reduce Keys",
                icon="ACTION",
            )
            op_bake.exact_depsgraph_bake = True
            op_bake.reduce_keys = True
            op_bake.unlink_setup = False

            col.operator(
                "footwork.restore_original",
                text="Restore Original Walk",
                icon="LOOP_BACK",
            )

        layout.separator()
        col_rig = layout.column(align=True)
        op_r = col_rig.operator(
            "footwork.create_demo_rig",
            text="Spawn Rigify Human",
            icon="USER",
        )
        op_r.rig_kind = "RIGIFY_HUMAN"
        row = col_rig.row(align=True)
        op_b = row.operator(
            "footwork.create_demo_rig", text="Demo Biped", icon="OUTLINER_OB_ARMATURE"
        )
        op_b.rig_kind = "BIPED"
        op_h = row.operator(
            "footwork.create_demo_rig", text="Demo Horse", icon="OUTLINER_OB_ARMATURE"
        )
        op_h.rig_kind = "QUADRUPED"


CLASSES = (
    FOOTWORK_UL_setup_list,
    FOOTWORK_UL_foot_list,
    FOOTWORK_UL_event_list,
    FOOTWORK_PT_main,
    FOOTWORK_PT_rig_bones,
    FOOTWORK_PT_gait,
    FOOTWORK_PT_path_solving,
    FOOTWORK_PT_speed_events,
    FOOTWORK_PT_facing_turns,
    FOOTWORK_PT_stairs,
    FOOTWORK_PT_look_at,
    FOOTWORK_PT_crowd,
    FOOTWORK_PT_bake_tools,
)
