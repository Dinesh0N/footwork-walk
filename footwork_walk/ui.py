# SPDX-License-Identifier: GPL-3.0-or-later
"""3D Viewport Sidebar UI panels and lists for FootWork Walk Path v2.2.0."""

from __future__ import annotations

import bpy

from . import library_rigs, properties, rig_analyzer, rigify_custom, rust_backend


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
            status_ic = "PLAY" if item.live_update else "PAUSE"
            row.label(text=f"{item.last_step_count}st", icon=status_ic)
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
            detail = (
                item.gait_action.name
                if item.gait == "CUSTOM_ACTION" and item.gait_action
                else item.gait
            )
        else:
            detail = (
                f"{item.facing_angle:.0f}°"
                if item.facing_mode == "CUSTOM"
                else item.facing_mode
            )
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
    """Main FootWork Walk Path command center in the 3D Viewport sidebar."""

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

        # 1. Top Status Bar (engine badge + live/overlay toggles)
        bar = layout.row(align=True)
        if rust_backend.is_available():
            if setup is not None and setup.last_step_count > 0:
                bar.label(
                    text=f"Rust v2.2 • {setup.last_solve_ms:.2f} ms",
                    icon="LIGHT_SUN",
                )
            else:
                bar.label(text="Rust Native v2.2", icon="LIGHT_SUN")
        else:
            bar.label(text="Python Fallback", icon="INFO")

        if setup is not None:
            toggles = bar.row(align=True)
            toggles.prop(setup, "live_update", text="Live", icon="PLAY", toggle=True)
            toggles.prop(
                setup,
                "show_footstep_overlay",
                text="Steps",
                icon="SNAP_INCREMENT",
                toggle=True,
            )

        # 2. Smart Context Onboarding (Meta-Rig / Linked Rig Override / Primary CTA)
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

        cta_row = layout.row(align=True)
        cta_row.scale_y = 1.35
        cta_row.operator(
            "footwork.quick_walk_path",
            text="Create Walk Path",
            icon="CURVE_PATH",
        )
        cta_row.operator(
            "footwork.draw_walk_path",
            text="Draw Path",
            icon="GREASEPENCIL",
        )

        # 3. Empty-state Quick Start & Demo Rigs
        if setup is None:
            box = layout.box()
            box.label(text="Quick Start:", icon="INFO")
            box.label(text="1. Select Feet + Root (or Linked Rig)")
            box.label(text="2. Click 'Create Walk Path' above")
            col_rig = layout.column(align=True)
            rr_rig = col_rig.row(align=True)
            op_r = rr_rig.operator(
                "footwork.create_demo_rig",
                text="Rigify Human",
                icon="USER",
            )
            op_r.rig_kind = "RIGIFY_HUMAN"
            op_rq = rr_rig.operator(
                "footwork.create_demo_rig",
                text="Rigify Wolf",
                icon="OUTLINER_OB_ARMATURE",
            )
            op_rq.rig_kind = "RIGIFY_QUAD"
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

        # 4. Active Character Switcher & Badges
        if len(state.setups) > 1:
            sw_row = layout.row()
            sw_row.template_list(
                "FOOTWORK_UL_setup_list",
                "",
                state,
                "setups",
                state,
                "active_setup_index",
                rows=2,
            )
            sw_col = sw_row.column(align=True)
            op_sel_r = sw_col.operator("footwork.select_setup_target", text="", icon="ARMATURE_DATA")
            op_sel_r.target = "RIG"
            op_sel_p = sw_col.operator("footwork.select_setup_target", text="", icon="CURVE_DATA")
            op_sel_p.target = "PATH"
            sw_col.separator()
            sw_col.operator("footwork.remove_setup", text="", icon="X")
        elif setup.armature_object is not None:
            id_row = layout.row(align=True)
            rprof = rigify_custom.inspect_rigify_profile(setup.armature_object)
            if rprof is not None:
                badge = f"Rigify {len(rprof.leg_limbs)}L/{len(rprof.arm_limbs)}A" if rprof.arm_limbs else f"Rigify {len(rprof.leg_limbs)}L"
                id_row.label(text=f"{setup.armature_object.name} ({badge})", icon="CHECKBOX_HLT")
            elif getattr(setup.armature_object, "override_library", None) is not None:
                id_row.label(
                    text=f"{setup.armature_object.name} (Override)",
                    icon="LIBRARY_DATA_OVERRIDE",
                )
            else:
                id_row.label(text=setup.armature_object.name, icon="ARMATURE_DATA")
            op_sel_r = id_row.operator("footwork.select_setup_target", text="", icon="ARMATURE_DATA")
            op_sel_r.target = "RIG"
            op_sel_p = id_row.operator("footwork.select_setup_target", text="", icon="CURVE_DATA")
            op_sel_p.target = "PATH"
            id_row.operator("footwork.remove_setup", text="", icon="X")

        # 5. Path Quick-Edit & Presets Card
        path_box = layout.box()
        edit_row = path_box.row(align=True)
        in_edit = (
            setup.path_object is not None
            and context.active_object == setup.path_object
            and context.mode == "EDIT_CURVE"
        )
        edit_row.operator(
            "footwork.toggle_edit_path",
            text="Back to Pose Mode" if in_edit else "Edit Path Curve",
            icon="POSE_HLT" if in_edit else "EDITMODE_HLT",
            depress=in_edit,
        )
        edit_row.operator("footwork.update_walk_path", text="", icon="FILE_REFRESH")

        if setup.path_object is not None:
            g_col = path_box.column(align=True)
            r1 = g_col.row(align=True)
            for shp, lbl in (("LINE", "Line"), ("S_CURVE", "S-Curve"), ("TURN_90", "90° Turn")):
                op = r1.operator("footwork.apply_path_preset", text=lbl)
                op.shape = shp
            r2 = g_col.row(align=True)
            for shp, lbl in (("U_TURN", "U-Turn"), ("CIRCLE", "Circle"), ("FIGURE_8", "Fig-8")):
                op = r2.operator("footwork.apply_path_preset", text=lbl)
                op.shape = shp

            is_cyclic = bool(
                setup.path_object.data is not None
                and setup.path_object.data.splines
                and setup.path_object.data.splines[0].use_cyclic_u
            )
            u_row = path_box.row(align=True)
            u_row.operator("footwork.reverse_path", text="Reverse", icon="ARROW_LEFTRIGHT")
            u_row.operator("footwork.smooth_path", text="Smooth", icon="SMOOTHCURVE")
            u_row.operator("footwork.subdivide_path", text="Subdiv", icon="MOD_SUBSURF")
            u_row.operator(
                "footwork.toggle_cyclic_path",
                text="Loop",
                icon="FILE_REFRESH",
                depress=is_cyclic,
            )
            u_row.operator("footwork.snap_path_to_ground", text="Snap", icon="SNAP_FACE")

        # 6. Compact Live Telemetry Footer
        tel_box = layout.box()
        if setup.last_step_count > 0:
            sub = tel_box.row(align=True)
            sub.label(text=f"Len: {setup.last_path_length_m:.2f}m")
            sub.label(text=f"Steps: {setup.last_step_count}")
            sub.label(text=f"Slide: {setup.last_max_slide_mm:.2f}mm")
        else:
            tel_box.label(text=setup.status_message or "Ready", icon="CHECKMARK")


class FOOTWORK_PT_gait(bpy.types.Panel):
    """1. Walk style presets, biomechanics, naturalness, and source cycle."""

    bl_label = "1. Walk Style & Biomechanics"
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

        # 1-Click Walk Style Presets
        p_box = layout.box()
        hdr = p_box.row(align=True)
        hdr.label(text="Quick Style Presets", icon="PRESET")
        hdr.operator("footwork.reset_gait_defaults", text="Reset", icon="LOOP_BACK")
        p_col = p_box.column(align=True)
        r1 = p_col.row(align=True)
        for st_id, lbl in (("CASUAL", "Casual"), ("ENERGETIC", "Energetic"), ("SNEAKY", "Sneaky")):
            op = r1.operator("footwork.apply_style_preset", text=lbl)
            op.style = st_id
        r2 = p_col.row(align=True)
        for st_id, lbl in (("HEAVY", "Heavy"), ("STRUT", "Strut"), ("RUN", "Run")):
            op = r2.operator("footwork.apply_style_preset", text=lbl)
            op.style = st_id

        layout.use_property_split = True
        layout.use_property_decorate = False

        # Core Stride & Rhythm
        core_box = layout.box()
        core_box.label(text="Core Stride & Posture", icon="POSE_HLT")
        core_box.prop(setup, "gait_preset")
        core_box.prop(setup, "cycle_frames")
        core_box.prop(setup, "stride_length")
        core_box.prop(setup, "step_height")
        core_box.prop(setup, "hip_bob")
        core_box.prop(setup, "hip_sway")
        core_box.prop(setup, "crouch_offset")
        core_box.prop(setup, "spine_twist_amount")

        # Rigify Human Biomechanics
        rprof = (
            rigify_custom.inspect_rigify_profile(setup.armature_object)
            if setup.armature_object is not None
            else None
        )
        if rprof is not None and rprof.is_biped:
            rf_box = layout.box()
            rf_box.label(text="Rigify Human Controls", icon="ARMATURE_DATA")
            rf_box.prop(setup, "rigify_arm_mode")
            if setup.rigify_arm_mode != "KEEP":
                rf_box.prop(setup, "arm_swing_amount")
                if setup.rigify_arm_mode == "FK_SWING":
                    rf_box.prop(setup, "arm_spread_deg")
                    rf_box.prop(setup, "elbow_bend_deg")
            rf_box.prop(setup, "foot_roll_amount")
            rf_box.prop(setup, "torso_lean_deg")
            rf_box.prop(setup, "step_width_offset")
            rf_box.prop(setup, "toe_out_deg")
            rf_box.prop(setup, "rigify_disable_ik_stretch")

        if rprof is not None:
            m_box = layout.box()
            m_box.label(text="Mocap Walk Library & Retarget", icon="POSE_HLT")
            if rprof.is_biped:
                m_box.prop(setup, "mocap_preset")
                m_row1 = m_box.row(align=True)
                for mk, lbl in (("STANDARD_WALK", "Standard"), ("CATWALK", "Catwalk"), ("HAPPY_WALK", "Happy")):
                    op_m = m_row1.operator("footwork.apply_mocap_preset", text=lbl)
                    op_m.preset = mk
                m_row2 = m_box.row(align=True)
                for mk, lbl in (("SWAGGER_WALK", "Swagger"), ("DWARF_WALK", "Dwarf"), ("BRIEFCASE_WALK", "Briefcase")):
                    op_m = m_row2.operator("footwork.apply_mocap_preset", text=lbl)
                    op_m.preset = mk
            m_box.prop(setup, "retarget_auto_scale")
            m_box.prop(setup, "retarget_seamless_loop")
            c_row = m_box.row(align=True)
            c_row.operator(
                "footwork.convert_retargeted_action",
                text="Convert FK Walk",
                icon="CONSTRAINT_BONE",
            )
            c_row.operator(
                "footwork.import_blend_walk_action",
                text="Import .blend",
                icon="FILE_BLEND",
            )
            if rprof.is_biped:
                m_box.prop(setup, "retarget_source_armature")
                m_box.operator(
                    "footwork.retarget_to_rigify",
                    text="Retarget Armature to Rigify",
                    icon="MOD_ARMATURE",
                )

        # Organic Naturalness & Foot Pinning
        nat_box = layout.box()
        nat_box.label(text="Naturalness & Anti-Slide", icon="FORCE_TURBULENCE")
        nat_box.prop(setup, "organic_variation")
        if setup.organic_variation > 0.0:
            nat_box.prop(setup, "variation_seed")
        nat_box.prop(setup, "step_impact_weight")
        nat_box.prop(setup, "foot_lock_strength")
        nat_box.prop(setup, "preserve_foot_roll")
        nat_box.prop(setup, "prevent_foot_collision")
        if setup.prevent_foot_collision:
            nat_box.prop(setup, "min_foot_separation")
        nat_box.prop(setup, "anti_overstretch")

        # Custom Source Action
        src_box = layout.box()
        src_box.label(text="Source Walk Action", icon="ACTION")
        src_box.prop(setup, "source_action")
        src_box.prop(setup, "use_manual_cycle_range")
        if setup.use_manual_cycle_range:
            rr = src_box.row(align=True)
            rr.prop(setup, "cycle_start")
            rr.prop(setup, "cycle_end")
        src_box.prop(setup, "auto_contact_threshold")
        if not setup.auto_contact_threshold:
            src_box.prop(setup, "contact_threshold")
        src_box.prop(setup, "default_speed")
        src_box.operator(
            "footwork.generate_procedural_cycle",
            text="Generate Walk Cycle",
            icon="ANIM",
        )


class FOOTWORK_PT_speed_events(bpy.types.Panel):
    """2. Path assignment, timing mode, easing, and path events."""

    bl_label = "2. Speed, Timing & Path Events"
    bl_idname = "FOOTWORK_PT_speed_events"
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

        # Path & Timeline
        t_box = layout.box()
        t_box.use_property_decorate = False
        t_box.label(text="Path & Timeline", icon="TIME")
        t_box.prop(setup, "path_object")
        t_box.prop(setup, "timing_mode")

        col_s = t_box.column()
        col_s.use_property_decorate = True
        col_s.prop(setup, "speed_scale")

        t_box.use_property_decorate = False
        t_box.prop(setup, "use_scene_frame_range")
        if not setup.use_scene_frame_range:
            rr = t_box.row(align=True)
            rr.prop(setup, "frame_start")
            rr.prop(setup, "frame_end")
        t_box.operator(
            "footwork.fit_timeline_to_path",
            text="Fit Timeline to Walk",
            icon="PREVIEW_RANGE",
        )

        # Start / Stop & Easing
        e_box = layout.box()
        e_box.use_property_decorate = False
        e_box.label(text="Start / Stop & Easing", icon="IPO_EASE_IN_OUT")
        e_box.prop(setup, "start_offset")
        e_box.prop(setup, "end_offset")
        e_box.prop(setup, "stop_at_end")
        if setup.stop_at_end:
            e_box.prop(setup, "settle_frames")
        e_box.prop(setup, "start_delay_frames")
        e_box.prop(setup, "ease_in_frames")
        e_box.prop(setup, "brake_distance")

        # Path Events
        ev_box = layout.box()
        ev_box.use_property_decorate = False
        ev_box.label(text="Path Events (Pause / Speed / Gait / Facing)", icon="MARKER_HLT")

        row = ev_box.row()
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

        row_add = ev_box.row(align=True)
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
            ibox = ev_box.box()
            ibox.use_property_split = True
            ibox.use_property_decorate = False
            ibox.prop(ev, "label")
            ibox.prop(ev, "event_type")
            ibox.prop(ev, "path_factor")
            if ev.event_type == "PAUSE":
                ibox.prop(ev, "pause_frames")
            elif ev.event_type == "SPEED":
                ibox.prop(ev, "speed_multiplier")
                ibox.prop(ev, "blend_distance")
            elif ev.event_type == "GAIT":
                ibox.prop(ev, "gait")
                if ev.gait == "CUSTOM_ACTION":
                    ibox.prop(ev, "gait_action")
                ibox.prop(ev, "blend_distance")
            elif ev.event_type == "FACING":
                ibox.prop(ev, "facing_mode")
                if ev.facing_mode == "CUSTOM":
                    ibox.prop(ev, "facing_angle")
                ibox.prop(ev, "blend_distance")


class FOOTWORK_PT_terrain_stairs(bpy.types.Panel):
    """3. Ground projection, slopes, and stairs/step-up detection."""

    bl_label = "3. Terrain, Slopes & Stairs"
    bl_idname = "FOOTWORK_PT_terrain_stairs"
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

        g_box = layout.box()
        g_box.label(text="Ground Projection", icon="MESH_GRID")
        g_box.prop(setup, "ground_mode")
        g_box.prop(setup, "ground_offset")
        if setup.ground_mode == "TERRAIN_MESH":
            g_box.prop(setup, "ground_object")
            g_box.prop(setup, "terrain_foot_conform")

        s_box = layout.box()
        s_box.label(text="Slope Response", icon="RNDCURVE")
        s_box.prop(setup, "adaptive_slope_speed")
        s_box.prop(setup, "align_slope_pitch")
        if setup.align_slope_pitch:
            s_box.prop(setup, "slope_lean_amount")

        st_box = layout.box()
        st_box.label(text="Stairs & Ledge Step-Up", icon="MOD_ARRAY")
        st_box.prop(setup, "stair_mode")
        if setup.stair_mode:
            st_box.prop(setup, "step_clearance")
            st_box.prop(setup, "foot_length")
            st_box.prop(setup, "body_height_smoothing")


class FOOTWORK_PT_direction_look(bpy.types.Panel):
    """4. Facing direction, corner turns, banking, and look-at target."""

    bl_label = "4. Facing, Turns & Look-At"
    bl_idname = "FOOTWORK_PT_direction_look"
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

        f_box = layout.box()
        f_box.label(text="Facing & Corners", icon="ORIENTATION_LOCAL")
        f_box.prop(setup, "facing_mode")
        if setup.facing_mode == "CUSTOM":
            col_ang = f_box.column()
            col_ang.use_property_decorate = True
            col_ang.prop(setup, "facing_angle")
        f_box.prop(setup, "turn_smoothing")
        f_box.prop(setup, "bank_into_turns")
        if setup.bank_into_turns:
            f_box.prop(setup, "bank_amount")
        f_box.prop(setup, "head_look_into_turns")
        f_box.prop(setup, "turn_in_place")
        if setup.turn_in_place:
            f_box.prop(setup, "turn_in_place_angle")
            f_box.prop(setup, "turn_in_place_speed")

        l_box = layout.box()
        l_box.label(text="Look-At Target", icon="TRACKING")
        l_box.prop(setup, "look_at_target")
        col_i = l_box.column()
        col_i.use_property_decorate = True
        col_i.prop(setup, "look_at_influence")
        l_box.prop(setup, "look_at_max_angle")
        l_box.prop(setup, "look_at_pitch")


class FOOTWORK_PT_crowd(bpy.types.Panel):
    """5. Multi-character crowds sharing a path with spacing, lanes, and phase offsets."""

    bl_label = "5. Multi-Character Crowd"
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
    """6. Rig control mapping, NLA acting layers, exact bake, restore, and demo rigs."""

    bl_label = "6. Rig Controls, NLA & Bake"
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
            # Rig & Foot Control Mapping
            r_box = layout.box()
            r_box.use_property_split = True
            r_box.use_property_decorate = False
            r_box.label(text="Rig & Foot Control Mapping", icon="BONE_DATA")
            r_box.prop(setup, "armature_object")
            arm = setup.armature_object
            if arm is not None and arm.data is not None:
                r_box.prop_search(setup, "root_bone", arm.data, "bones", text="Root")
                r_box.prop_search(setup, "pelvis_bone", arm.data, "bones", text="Pelvis / Torso")
            else:
                r_box.prop(setup, "root_bone", text="Root")
                r_box.prop(setup, "pelvis_bone", text="Pelvis / Torso")
            r_box.prop(setup, "forward_axis")

            fl_row = r_box.row()
            fl_row.template_list(
                "FOOTWORK_UL_foot_list",
                "",
                setup,
                "foot_bones",
                setup,
                "active_foot_index",
                rows=3,
            )
            fl_col = fl_row.column(align=True)
            fl_col.operator("footwork.add_foot_slot", icon="ADD", text="")
            fl_col.operator("footwork.remove_foot_slot", icon="REMOVE", text="")
            fl_btn = r_box.row(align=True)
            fl_btn.operator(
                "footwork.assign_from_selection",
                text="From Selection",
                icon="RESTRICT_SELECT_OFF",
            )
            fl_btn.operator("footwork.auto_detect_rig", text="Auto-Detect", icon="VIEWZOOM")

            # NLA & Additive Acting Layer
            nla_box = layout.box()
            nla_box.label(text="NLA & Additive Acting Layer", icon="NLA")
            nla_box.prop(setup, "use_nla_layer")
            sub = nla_box.column(align=True)
            sub.enabled = setup.use_nla_layer
            sub.prop(setup, "acting_action")
            nla_box.operator(
                "footwork.push_to_nla",
                text="Push Walk to NLA Strip",
                icon="NLA_PUSHDOWN",
            )

            # Finalize & Non-Destructive Bake
            b_box = layout.box()
            b_box.label(text="Finalize & Restore", icon="ACTION")
            col = b_box.column(align=True)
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

        # Demo Rig Spawners
        d_box = layout.box()
        d_box.label(text="Spawn Test Rigs", icon="OUTLINER_OB_ARMATURE")
        col_rig = d_box.column(align=True)
        rr_rig = col_rig.row(align=True)
        op_r = rr_rig.operator(
            "footwork.create_demo_rig",
            text="Rigify Human",
            icon="USER",
        )
        op_r.rig_kind = "RIGIFY_HUMAN"
        op_rq = rr_rig.operator(
            "footwork.create_demo_rig",
            text="Rigify Wolf",
            icon="OUTLINER_OB_ARMATURE",
        )
        op_rq.rig_kind = "RIGIFY_QUAD"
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
    FOOTWORK_PT_gait,
    FOOTWORK_PT_speed_events,
    FOOTWORK_PT_terrain_stairs,
    FOOTWORK_PT_direction_look,
    FOOTWORK_PT_crowd,
    FOOTWORK_PT_bake_tools,
)
