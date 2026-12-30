# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender 5.3 PropertyGroups and AddonPreferences for FootWork Walk Path."""

from __future__ import annotations

import bpy


def _poll_armature(self, obj: bpy.types.Object) -> bool:
    return obj.type == "ARMATURE"


def _poll_curve(self, obj: bpy.types.Object) -> bool:
    return obj.type == "CURVE"


def _poll_mesh(self, obj: bpy.types.Object) -> bool:
    return obj.type == "MESH"


def _on_live_param_changed(self, context: bpy.types.Context) -> None:
    if not getattr(self, "live_update", False):
        return
    if self.armature_object is None or self.path_object is None or self.source_action is None:
        return
    from . import live_handlers

    if live_handlers.is_solving():
        return
    scene = context.scene if context is not None else bpy.context.scene
    if scene is not None:
        live_handlers.schedule_or_solve_setup(scene, self)


def _on_gait_param_changed(self, context: bpy.types.Context) -> None:
    if not getattr(self, "live_update", False):
        return
    if self.armature_object is None or self.path_object is None:
        return
    from . import live_handlers

    if live_handlers.is_solving():
        return
    scene = context.scene if context is not None else bpy.context.scene
    if scene is not None:
        live_handlers.schedule_or_solve_setup(scene, self, regen_gait=True)


def _owner_setup_of_foot_slot(slot) -> "FootWorkRigSetup | None":
    try:
        path = slot.path_from_id()
        owner_path = path.rsplit(".foot_bones", 1)[0]
        return slot.id_data.path_resolve(owner_path)
    except Exception:
        return None


def _on_overlay_changed(self, context: bpy.types.Context) -> None:
    from . import live_handlers

    live_handlers.tag_redraw_all_views()


def _on_prefs_samples_changed(self, context: bpy.types.Context) -> None:
    from . import live_handlers

    if live_handlers.is_solving():
        return
    scene = context.scene if context is not None else bpy.context.scene
    if scene is None:
        return
    state = getattr(scene, "footwork_state", None)
    if state is None:
        return
    for s in state.setups:
        if s.live_update and s.armature_object is not None and s.path_object is not None and s.source_action is not None:
            live_handlers.schedule_or_solve_setup(scene, s)
    live_handlers.tag_redraw_all_views()


def _on_foot_slot_changed(self, context: bpy.types.Context) -> None:
    setup = _owner_setup_of_foot_slot(self)
    if setup is None or not getattr(setup, "live_update", False):
        return
    from . import footwork_solver, live_handlers

    if live_handlers.is_solving():
        return
    if setup.armature_object is not None:
        footwork_solver.invalidate_rig_cache(setup.armature_object.name)
    scene = context.scene if context is not None else bpy.context.scene
    if scene is not None and setup.armature_object is not None and setup.path_object is not None:
        live_handlers.schedule_or_solve_setup(scene, setup, regen_gait=True)


def _on_rig_mapping_changed(self, context: bpy.types.Context) -> None:
    if not getattr(self, "live_update", False):
        return
    from . import footwork_solver, live_handlers

    if live_handlers.is_solving():
        return
    if self.armature_object is not None:
        footwork_solver.invalidate_rig_cache(self.armature_object.name)
    scene = context.scene if context is not None else bpy.context.scene
    if scene is not None and self.armature_object is not None and self.path_object is not None:
        live_handlers.schedule_or_solve_setup(scene, self, regen_gait=True)


def _on_armature_changed(self, context: bpy.types.Context) -> None:
    from . import footwork_solver, live_handlers, rig_analyzer

    if live_handlers.is_solving():
        return
    arm = self.armature_object
    if arm is None or arm.type != "ARMATURE":
        return
    pbs = arm.pose.bones
    need_detect = (
        not self.root_bone
        or self.root_bone not in pbs
        or len(self.foot_bones) == 0
        or any(s.bone_name not in pbs for s in self.foot_bones)
    )
    live_handlers.push_suppress()
    try:
        if need_detect:
            det = rig_analyzer.auto_detect_rig_controls(arm)
            if det.get("root") is not None:
                self.root_bone = det["root"].name
            if det.get("pelvis") is not None and det["pelvis"] != det.get("root"):
                self.pelvis_bone = det["pelvis"].name
            if det.get("feet"):
                self.foot_bones.clear()
                for fpb in det["feet"]:
                    slot = self.foot_bones.add()
                    slot.bone_name = fpb.name
                self.active_foot_index = 0
        footwork_solver.invalidate_rig_cache(arm.name)
    finally:
        live_handlers.pop_suppress()
    if self.live_update and self.path_object is not None:
        scene = context.scene if context is not None else bpy.context.scene
        if scene is not None:
            live_handlers.schedule_or_solve_setup(scene, self, regen_gait=True)


def _on_source_action_changed(self, context: bpy.types.Context) -> None:
    from . import footwork_solver, live_handlers

    if live_handlers.is_solving():
        return
    if self.armature_object is not None:
        footwork_solver.invalidate_rig_cache(self.armature_object.name)
    _on_live_param_changed(self, context)


def _on_live_update_toggled(self, context: bpy.types.Context) -> None:
    from . import live_handlers

    if self.live_update and not live_handlers.is_solving():
        if self.armature_object is not None and self.path_object is not None and self.source_action is not None:
            scene = context.scene if context is not None else bpy.context.scene
            if scene is not None:
                live_handlers.schedule_or_solve_setup(scene, self)
    live_handlers.tag_redraw_all_views()


def _on_sync_crowd_toggled(self, context: bpy.types.Context) -> None:
    from . import live_handlers

    if self.sync_crowd_live and self.live_update and not live_handlers.is_solving():
        if self.armature_object is not None and self.path_object is not None and self.source_action is not None:
            scene = context.scene if context is not None else bpy.context.scene
            if scene is not None:
                live_handlers.schedule_or_solve_setup(scene, self)


def _on_mocap_preset_changed(self, context: bpy.types.Context) -> None:
    from . import footwork_solver, live_handlers, procedural_gait, rigify_retarget

    if live_handlers.is_solving():
        return
    if self.armature_object is None:
        return
    scene = context.scene if context is not None else bpy.context.scene
    if scene is None:
        return
    preset = getattr(self, "mocap_preset", "NONE")
    prev_solving = live_handlers._IS_SOLVING
    live_handlers._IS_SOLVING = True
    try:
        if preset == "NONE":
            procedural_gait.generate_procedural_walk_action(scene, self.armature_object, self)
            footwork_solver.invalidate_rig_cache(self.armature_object.name)
            if self.path_object is not None and self.live_update:
                footwork_solver.solve_walk_on_path(scene, self, force_reanalyze=False)
                live_handlers.record_setup_signatures(self, scene=scene)
        else:
            rigify_retarget.generate_mocap_preset_action(scene, self.armature_object, self, preset)
            footwork_solver.invalidate_rig_cache(self.armature_object.name)
            if self.path_object is not None and self.live_update:
                footwork_solver.solve_walk_on_path(scene, self, force_reanalyze=True)
                live_handlers.record_setup_signatures(self, scene=scene)
    except Exception as exc:
        self.status_message = f"Mocap load failed: {exc}"
    finally:
        live_handlers._IS_SOLVING = prev_solving
    live_handlers.tag_redraw_all_views()


def _on_mocap_option_changed(self, context: bpy.types.Context) -> None:
    if getattr(self, "mocap_preset", "NONE") != "NONE":
        _on_mocap_preset_changed(self, context)


class FootWorkFootSlot(bpy.types.PropertyGroup):
    """Single foot/hoof/paw IK target bone slot."""

    bone_name: bpy.props.StringProperty(
        name="Bone",
        description="Name of the IK foot/hoof/paw bone on the armature",
        default="",
        update=_on_foot_slot_changed,
    )


GAIT_EVENT_ITEMS = [
    ("BIPED_WALK", "Walk", "Natural walk"),
    ("HUMAN_STRUT", "Strut", "Confident strut with strong hip twist and arm swing"),
    ("BIPED_RUN", "Run", "Run with flight phase"),
    ("BIPED_SNEAK", "Sneak", "Low careful sneak"),
    ("QUAD_WALK", "Quad Walk", "Quadruped 4-beat walk"),
    ("QUAD_TROT", "Quad Trot", "Quadruped diagonal trot"),
    ("MULTI_ALT", "Creature Alternating", "Multi-legged alternating gait"),
    ("CUSTOM_ACTION", "Custom Action", "Blend into a user-authored in-place cycle action"),
]

FACING_ITEMS = [
    ("FORWARD", "Forward", "Face along the path direction"),
    ("BACKWARD", "Backward", "Walk backwards along the path"),
    ("STRAFE_LEFT", "Strafe Left", "Side-step to the character's left along the path"),
    ("STRAFE_RIGHT", "Strafe Right", "Side-step to the character's right along the path"),
    ("CUSTOM", "Custom Angle", "Body yaw offset relative to the path direction"),
]


def facing_mode_to_degrees(mode: str, custom_deg: float) -> float:
    """Convert a facing mode into a body yaw offset (degrees, CCW from travel direction)."""
    if mode == "BACKWARD":
        return 180.0
    if mode == "STRAFE_LEFT":
        # Travel goes to the character's left => body faces 90 deg clockwise of travel
        return -90.0
    if mode == "STRAFE_RIGHT":
        return 90.0
    if mode == "CUSTOM":
        return float(custom_deg)
    return 0.0


def _owner_setup_of_event(event) -> "FootWorkRigSetup | None":
    try:
        path = event.path_from_id()
        owner_path = path.rsplit(".path_events", 1)[0]
        return event.id_data.path_resolve(owner_path)
    except Exception:
        return None


def _on_event_changed(self, context: bpy.types.Context) -> None:
    setup = _owner_setup_of_event(self)
    if setup is not None:
        _on_live_param_changed(setup, context)


class FootWorkPathEvent(bpy.types.PropertyGroup):
    """Pause / speed / gait / facing marker placed at a position along the walk path."""

    label: bpy.props.StringProperty(name="Label", default="", update=_on_overlay_changed)
    enabled: bpy.props.BoolProperty(name="Enabled", default=True, update=_on_event_changed)
    event_type: bpy.props.EnumProperty(
        name="Type",
        items=[
            ("PAUSE", "Pause & Idle", "Decelerate, stop and stand for a number of frames, then walk on"),
            ("SPEED", "Speed Change", "Change travel speed from this point on (smoothly blended)"),
            ("GAIT", "Gait Change", "Blend into another gait (walk/run/sneak/custom) from this point on"),
            ("FACING", "Facing Change", "Walk backwards / strafe / custom body angle from this point on"),
        ],
        default="PAUSE",
        update=_on_event_changed,
    )
    path_factor: bpy.props.FloatProperty(
        name="Position",
        description="Position along the path (0 = start, 1 = end)",
        default=0.5,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
        update=_on_event_changed,
    )
    pause_frames: bpy.props.IntProperty(
        name="Pause Frames",
        description="Frames to stand still at this point",
        default=24,
        min=1,
        max=2000,
        update=_on_event_changed,
    )
    speed_multiplier: bpy.props.FloatProperty(
        name="Speed",
        description="Travel speed multiplier from this point on",
        default=0.6,
        min=0.1,
        max=4.0,
        update=_on_event_changed,
    )
    gait: bpy.props.EnumProperty(
        name="Gait",
        items=GAIT_EVENT_ITEMS,
        default="BIPED_RUN",
        update=_on_event_changed,
    )
    gait_action: bpy.props.PointerProperty(
        name="Cycle Action",
        type=bpy.types.Action,
        description="In-place cycle action to blend into (Custom Action gait)",
        update=_on_event_changed,
    )
    facing_mode: bpy.props.EnumProperty(
        name="Facing",
        items=FACING_ITEMS,
        default="BACKWARD",
        update=_on_event_changed,
    )
    facing_angle: bpy.props.FloatProperty(
        name="Angle (°)",
        description="Custom body yaw offset in degrees (CCW from travel direction)",
        default=45.0,
        min=-360.0,
        max=360.0,
        update=_on_event_changed,
    )
    blend_distance: bpy.props.FloatProperty(
        name="Blend Distance",
        description="Distance over which speed / gait / facing transitions blend",
        default=1.0,
        min=0.05,
        max=50.0,
        unit="LENGTH",
        update=_on_event_changed,
    )


class FootWorkRigSetup(bpy.types.PropertyGroup):
    """Per-character FootWork walk path configuration."""

    setup_label: bpy.props.StringProperty(
        name="Setup Label",
        description="Display label for this rig setup",
        default="Character Walk",
    )
    armature_object: bpy.props.PointerProperty(
        name="Armature",
        type=bpy.types.Object,
        poll=_poll_armature,
        update=_on_armature_changed,
    )
    path_object: bpy.props.PointerProperty(
        name="Path Curve",
        type=bpy.types.Object,
        poll=_poll_curve,
        update=_on_live_param_changed,
    )
    ground_object: bpy.props.PointerProperty(
        name="Ground Mesh",
        type=bpy.types.Object,
        poll=_poll_mesh,
        update=_on_live_param_changed,
    )
    source_action: bpy.props.PointerProperty(
        name="Source Walk Action",
        type=bpy.types.Action,
        description="Original walk cycle action preserved non-destructively",
        update=_on_source_action_changed,
    )
    solved_action: bpy.props.PointerProperty(
        name="Solved Walk Action",
        type=bpy.types.Action,
        description="Generated path-following walk action",
    )

    root_bone: bpy.props.StringProperty(
        name="Root Bone",
        description="Master root or hips bone moved along the path",
        default="",
        update=_on_rig_mapping_changed,
    )
    pelvis_bone: bpy.props.StringProperty(
        name="Pelvis / Torso",
        description="Optional pelvis/torso bone for hip bob, sway, and reach checking",
        default="",
        update=_on_rig_mapping_changed,
    )
    foot_bones: bpy.props.CollectionProperty(
        name="Feet / Hooves",
        type=FootWorkFootSlot,
    )
    active_foot_index: bpy.props.IntProperty(
        name="Active Foot Index",
        default=0,
        min=0,
    )

    forward_axis: bpy.props.EnumProperty(
        name="Forward Axis",
        description="Local armature horizontal axis the character faces in rest pose",
        items=[
            ("AUTO", "Auto Detect", "Automatically infer character forward axis"),
            ("-Y", "-Y (Blender Front)", "Character faces -Y in Armature space"),
            ("+Y", "+Y", "Character faces +Y in Armature space"),
            ("-X", "-X", "Character faces -X in Armature space"),
            ("+X", "+X", "Character faces +X in Armature space"),
        ],
        default="AUTO",
        update=_on_rig_mapping_changed,
    )

    # Procedural gait settings
    gait_preset: bpy.props.EnumProperty(
        name="Gait Preset",
        description="Gait pattern used when generating a walk cycle",
        items=[
            ("AUTO", "Auto (2=Human/Biped, 4=Horse)", "Pick gait automatically from rig and foot count"),
            ("BIPED_WALK", "Human Natural Walk", "Two-legged alternating walk cycle"),
            ("HUMAN_STRUT", "Human Confident Strut", "Expressive hip-twist and strong arm swing walk"),
            ("BIPED_RUN", "Human / Biped Run", "Two-legged run with flight phase"),
            ("BIPED_SNEAK", "Human / Biped Sneak", "Low-crouch long-stance careful walk"),
            ("QUAD_WALK", "Horse / Quadruped Walk (4-Beat)", "RL -> FL -> RR -> FR 4-beat walk"),
            ("QUAD_TROT", "Horse / Quadruped Trot (2-Beat)", "Diagonal pair 2-beat trot"),
            ("MULTI_ALT", "Creature Alternating", "Multi-legged alternating tripod/wave gait"),
        ],
        default="AUTO",
        update=_on_gait_param_changed,
    )
    cycle_frames: bpy.props.IntProperty(
        name="Cycle Length",
        description="Frames per single walk cycle",
        default=24,
        min=8,
        max=240,
        update=_on_gait_param_changed,
    )
    stride_length: bpy.props.FloatProperty(
        name="Stride Length",
        description="Foot forward-to-back stride span in meters",
        default=0.70,
        min=0.05,
        max=10.0,
        unit="LENGTH",
        update=_on_gait_param_changed,
    )
    step_height: bpy.props.FloatProperty(
        name="Step Height",
        description="Maximum swing foot lift above ground in meters",
        default=0.13,
        min=0.01,
        max=3.0,
        unit="LENGTH",
        update=_on_gait_param_changed,
    )
    hip_bob: bpy.props.FloatProperty(
        name="Hip Bob",
        description="Vertical pelvis oscillation amplitude",
        default=0.03,
        min=0.0,
        max=0.5,
        unit="LENGTH",
        update=_on_gait_param_changed,
    )
    hip_sway: bpy.props.FloatProperty(
        name="Hip Sway",
        description="Lateral weight-shift oscillation amplitude",
        default=0.025,
        min=0.0,
        max=0.5,
        unit="LENGTH",
        update=_on_gait_param_changed,
    )

    # Rigify Human biomechanics tuning
    rigify_arm_mode: bpy.props.EnumProperty(
        name="Rigify Arm Mode",
        description="How arms are driven when generating a Rigify Human walk cycle",
        items=[
            ("FK_SWING", "FK Natural Arm Swing", "Switch arms to FK, lower from A-pose, and swing naturally"),
            ("IK_SWING", "IK Hand Swing", "Keep arms in IK and swing hand_ik beside hips"),
            ("KEEP", "Keep Existing Arms", "Do not modify arm pose or IK/FK switches"),
        ],
        default="FK_SWING",
        update=_on_gait_param_changed,
    )
    rigify_disable_ik_stretch: bpy.props.BoolProperty(
        name="Disable Leg IK Stretch",
        description="Set IK_Stretch = 0.0 on Rigify legs to prevent rubber-hose leg stretching",
        default=True,
        update=_on_gait_param_changed,
    )
    mocap_preset: bpy.props.EnumProperty(
        name="Mocap Clip (B_retarget)",
        description="Bundled B_retarget_rigify walk mocap clip auto-converted to in-place IK legs",
        items=[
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
        ],
        default="NONE",
        update=_on_mocap_preset_changed,
    )
    retarget_source_armature: bpy.props.PointerProperty(
        name="Source Armature",
        type=bpy.types.Object,
        poll=_poll_armature,
        description="External animated armature (Mixamo, UE, Unity, BVH, VRM, Rigify) to retarget onto this Rigify rig",
    )
    retarget_auto_scale: bpy.props.BoolProperty(
        name="Auto Scale to Rig",
        description="Scale root/torso motion to match the target Rigify rig's leg length",
        default=True,
        update=_on_mocap_option_changed,
    )
    retarget_seamless_loop: bpy.props.BoolProperty(
        name="Seamless Loop Closure",
        description="Close minor start/end loop gaps without disturbing flat stance Z plateaus",
        default=True,
        update=_on_mocap_option_changed,
    )
    arm_swing_amount: bpy.props.FloatProperty(
        name="Arm Swing",
        description="Multiplier on natural opposing arm swing amplitude",
        default=1.0,
        min=0.0,
        max=2.5,
        update=_on_gait_param_changed,
    )
    arm_spread_deg: bpy.props.FloatProperty(
        name="Arm Relax Angle",
        description="Outward angle of relaxed arms beside the body in degrees",
        default=9.0,
        min=2.0,
        max=35.0,
        update=_on_gait_param_changed,
    )
    foot_roll_amount: bpy.props.FloatProperty(
        name="Heel-Toe Roll",
        description="Multiplier on Rigify foot_heel_ik heel-strike and push-off rocker",
        default=1.0,
        min=0.0,
        max=2.0,
        update=_on_gait_param_changed,
    )
    torso_lean_deg: bpy.props.FloatProperty(
        name="Forward Lean (°)",
        description="Forward torso pitch angle during natural walking",
        default=2.5,
        min=-15.0,
        max=30.0,
        update=_on_gait_param_changed,
    )
    step_width_offset: bpy.props.FloatProperty(
        name="Step Width Offset",
        description="Lateral stance widening/narrowing offset for feet",
        default=0.0,
        min=-0.25,
        max=0.40,
        unit="LENGTH",
        update=_on_gait_param_changed,
    )
    toe_out_deg: bpy.props.FloatProperty(
        name="Toe Out Angle (°)",
        description="Natural outward foot yaw angle in degrees",
        default=5.0,
        min=-15.0,
        max=25.0,
        update=_on_gait_param_changed,
    )
    crouch_offset: bpy.props.FloatProperty(
        name="Crouch / Posture Z",
        description="Vertical posture adjustment (negative = crouch lower, positive = stand taller)",
        default=0.0,
        min=-0.45,
        max=0.20,
        unit="LENGTH",
        update=_on_gait_param_changed,
    )
    spine_twist_amount: bpy.props.FloatProperty(
        name="Hip / Spine Twist",
        description="Multiplier on counter-rotating hip and chest yaw twist",
        default=1.0,
        min=0.0,
        max=2.5,
        update=_on_gait_param_changed,
    )
    elbow_bend_deg: bpy.props.FloatProperty(
        name="Elbow Bend Offset (°)",
        description="Additional base elbow bend angle for Rigify FK arms",
        default=0.0,
        min=-30.0,
        max=80.0,
        update=_on_gait_param_changed,
    )
    ground_offset: bpy.props.FloatProperty(
        name="Ground Height Offset",
        description="Vertical clearance offset applied to feet and body (useful for thick shoes or carpets)",
        default=0.0,
        min=-2.0,
        max=2.0,
        unit="LENGTH",
        update=_on_live_param_changed,
    )
    organic_variation: bpy.props.FloatProperty(
        name="Organic Variation",
        description="Subtle deterministic foot placement and yaw micro-variation so steps feel human",
        default=0.0,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
        update=_on_live_param_changed,
    )
    variation_seed: bpy.props.IntProperty(
        name="Variation Seed",
        description="Seed controlling deterministic organic footstep variation",
        default=1,
        min=0,
        max=10000,
        update=_on_live_param_changed,
    )

    # Source cycle range & contact detection
    use_manual_cycle_range: bpy.props.BoolProperty(
        name="Manual Cycle Range",
        description="Override detected frame range of Source Walk Action",
        default=False,
        update=_on_live_param_changed,
    )
    cycle_start: bpy.props.IntProperty(
        name="Cycle Start",
        default=1,
        update=_on_live_param_changed,
    )
    cycle_end: bpy.props.IntProperty(
        name="Cycle End",
        default=25,
        update=_on_live_param_changed,
    )
    auto_contact_threshold: bpy.props.BoolProperty(
        name="Auto Contact Threshold",
        description="Automatically determine planted-foot height threshold from foot lift",
        default=True,
        update=_on_live_param_changed,
    )
    contact_threshold: bpy.props.FloatProperty(
        name="Contact Threshold",
        description="Max foot clearance above lowest cycle Z considered planted",
        default=0.015,
        min=0.001,
        max=0.5,
        unit="LENGTH",
        update=_on_live_param_changed,
    )
    default_speed: bpy.props.FloatProperty(
        name="Fallback Speed (m/s)",
        description="Travel speed if source action has zero stride velocity",
        default=1.2,
        min=0.05,
        max=20.0,
        update=_on_live_param_changed,
    )

    # Target timeline & path solve options
    use_scene_frame_range: bpy.props.BoolProperty(
        name="Use Scene Range",
        description="Solve across Scene Start/End frames",
        default=True,
        update=_on_live_param_changed,
    )
    frame_start: bpy.props.IntProperty(
        name="Start Frame",
        default=1,
        update=_on_live_param_changed,
    )
    frame_end: bpy.props.IntProperty(
        name="End Frame",
        default=120,
        update=_on_live_param_changed,
    )
    timing_mode: bpy.props.EnumProperty(
        name="Timing Mode",
        items=[
            (
                "STRIDE_MATCH",
                "Stride Speed (Zero Slide)",
                "Walk at natural stride speed so foot cycles match travel distance",
            ),
            (
                "FIT_RANGE",
                "Fit Full Curve to Frame Range",
                "Scale cycle cadence so start-to-end frames cover the entire curve",
            ),
        ],
        default="STRIDE_MATCH",
        update=_on_live_param_changed,
    )
    speed_scale: bpy.props.FloatProperty(
        name="Speed Scale",
        description="Multiplier on natural walk speed and cycle cadence",
        default=1.0,
        min=0.1,
        max=5.0,
        update=_on_live_param_changed,
    )
    start_offset: bpy.props.FloatProperty(
        name="Start Distance",
        description="Starting offset along the curve in meters",
        default=0.0,
        min=0.0,
        max=500.0,
        unit="LENGTH",
        update=_on_live_param_changed,
    )
    stop_at_end: bpy.props.BoolProperty(
        name="Stop at Path End",
        description="Stop and settle into a standing pose when reaching the end of an open curve",
        default=True,
        update=_on_live_param_changed,
    )
    settle_frames: bpy.props.IntProperty(
        name="Settle Frames",
        description="Frames to smoothly plant all feet upon reaching the end of the path",
        default=8,
        min=0,
        max=60,
        update=_on_live_param_changed,
    )

    # Anti-slide & turn quality
    foot_lock_strength: bpy.props.FloatProperty(
        name="Foot Lock",
        description="World-space foot pinning strength during stance (1.0 = zero foot sliding)",
        default=1.0,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
        update=_on_live_param_changed,
    )
    preserve_foot_roll: bpy.props.BoolProperty(
        name="Preserve Heel/Toe Roll",
        description="Keep local ankle pitch roll while locking planted world position and heading",
        default=True,
        update=_on_live_param_changed,
    )
    turn_smoothing: bpy.props.FloatProperty(
        name="Turn Lookahead",
        description="Smooth heading across wheelbase around sharp turns",
        default=0.85,
        min=0.0,
        max=3.0,
        update=_on_live_param_changed,
    )
    bank_into_turns: bpy.props.BoolProperty(
        name="Bank Into Turns",
        description="Subtly lean the body inward around tight turns",
        default=True,
        update=_on_live_param_changed,
    )
    bank_amount: bpy.props.FloatProperty(
        name="Bank Strength",
        default=0.14,
        min=0.0,
        max=1.0,
        update=_on_live_param_changed,
    )
    align_slope_pitch: bpy.props.BoolProperty(
        name="Align Slope Pitch",
        description="Tilt character slightly along uphill/downhill curve slopes",
        default=False,
        update=_on_live_param_changed,
    )
    slope_lean_amount: bpy.props.FloatProperty(
        name="Slope Lean Strength",
        description="Forward/back pitch intensity when walking up or down steep terrain slopes",
        default=0.35,
        min=-1.0,
        max=2.0,
        update=_on_live_param_changed,
    )
    adaptive_slope_speed: bpy.props.FloatProperty(
        name="Adaptive Slope Speed",
        description="Automatically modulate walk speed slower uphill and slightly brisker downhill",
        default=0.0,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
        update=_on_live_param_changed,
    )
    anti_overstretch: bpy.props.BoolProperty(
        name="Anti-Overstretch Drop",
        description="Lower root slightly on tight outer turns to avoid leg IK popping",
        default=True,
        update=_on_live_param_changed,
    )
    step_impact_weight: bpy.props.FloatProperty(
        name="Step Impact Cushion",
        description="Subtle pelvis weight absorption settle right after each foot contact",
        default=0.0,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
        update=_on_live_param_changed,
    )
    prevent_foot_collision: bpy.props.BoolProperty(
        name="Foot Collision Guard",
        description="Push swing feet apart laterally around tight turns so left/right feet never cross",
        default=True,
        update=_on_live_param_changed,
    )
    min_foot_separation: bpy.props.FloatProperty(
        name="Min Foot Separation",
        description="Minimum lateral clearance maintained between left and right feet",
        default=0.13,
        min=0.02,
        max=1.0,
        unit="LENGTH",
        update=_on_live_param_changed,
    )
    head_look_into_turns: bpy.props.BoolProperty(
        name="Head Look Into Turns",
        description="Subtly turn the head ahead toward upcoming corners",
        default=True,
        update=_on_live_param_changed,
    )

    ground_mode: bpy.props.EnumProperty(
        name="Ground Mode",
        items=[
            ("FLAT", "Flat Floor", "Keep steps level with path start Z"),
            ("CURVE_Z", "Follow Curve Z", "Follow 3D elevation of the path curve"),
            ("TERRAIN_MESH", "Snap to Ground Mesh", "Raycast planted feet onto Ground Mesh"),
        ],
        default="CURVE_Z",
        update=_on_live_param_changed,
    )
    terrain_foot_conform: bpy.props.FloatProperty(
        name="Terrain Foot Conform",
        description="Align planted foot sole orientation to terrain surface normal slopes",
        default=1.0,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
        update=_on_live_param_changed,
    )

    # --- Speed ramps, start/stop easing & path events -----------------------------
    start_delay_frames: bpy.props.IntProperty(
        name="Start Delay",
        description="Frames to stand still at the start before walking off",
        default=0,
        min=0,
        max=2000,
        update=_on_live_param_changed,
    )
    ease_in_frames: bpy.props.IntProperty(
        name="Ease-In Frames",
        description="Accelerate from a standing pose over this many frames (0 = start at full speed)",
        default=0,
        min=0,
        max=240,
        update=_on_live_param_changed,
    )
    brake_distance: bpy.props.FloatProperty(
        name="Brake Distance",
        description="Decelerate smoothly over this distance before pauses and the path end (0 = instant stop)",
        default=0.0,
        min=0.0,
        max=20.0,
        unit="LENGTH",
        update=_on_live_param_changed,
    )
    end_offset: bpy.props.FloatProperty(
        name="Stop Before End",
        description="Stop this distance before the end of the path (useful for crowds)",
        default=0.0,
        min=0.0,
        max=500.0,
        unit="LENGTH",
        update=_on_live_param_changed,
    )
    path_events: bpy.props.CollectionProperty(
        name="Path Events",
        type=FootWorkPathEvent,
    )
    active_event_index: bpy.props.IntProperty(name="Active Event", default=0, min=0)

    # --- Facing, backwards / strafe walking & turn-in-place -------------------------
    facing_mode: bpy.props.EnumProperty(
        name="Facing",
        description="Body facing relative to the travel direction",
        items=FACING_ITEMS,
        default="FORWARD",
        update=_on_live_param_changed,
    )
    facing_angle: bpy.props.FloatProperty(
        name="Facing Angle (°)",
        description="Custom body yaw offset in degrees (CCW from travel direction)",
        default=45.0,
        min=-360.0,
        max=360.0,
        update=_on_live_param_changed,
    )
    turn_in_place: bpy.props.BoolProperty(
        name="Turn In Place at Corners",
        description="Stop at sharp corners and pivot with small in-place steps before walking on",
        default=False,
        update=_on_live_param_changed,
    )
    turn_in_place_angle: bpy.props.FloatProperty(
        name="Corner Angle (°)",
        description="Minimum heading change (within ~0.5m of path) that triggers a turn-in-place",
        default=70.0,
        min=20.0,
        max=180.0,
        update=_on_live_param_changed,
    )
    turn_in_place_speed: bpy.props.FloatProperty(
        name="Pivot Speed (°/s)",
        description="Rotation speed while pivoting in place",
        default=120.0,
        min=10.0,
        max=720.0,
        update=_on_live_param_changed,
    )

    # --- Stairs & step-up detection ---------------------------------------------------
    stair_mode: bpy.props.BoolProperty(
        name="Stairs / Step-Up Detection",
        description=(
            "Snap whole foot (heel to toe) onto ledges, lift swing feet over step edges and "
            "smooth the body height across steps (works with Ground Mesh / Curve Z)"
        ),
        default=False,
        update=_on_live_param_changed,
    )
    step_clearance: bpy.props.FloatProperty(
        name="Edge Clearance",
        description="Extra toe clearance above step edges during swing",
        default=0.04,
        min=0.0,
        max=1.0,
        unit="LENGTH",
        update=_on_live_param_changed,
    )
    foot_length: bpy.props.FloatProperty(
        name="Foot Length",
        description="Heel-to-toe length used for footprint ground sampling (0 = auto)",
        default=0.0,
        min=0.0,
        max=3.0,
        unit="LENGTH",
        update=_on_live_param_changed,
    )
    body_height_smoothing: bpy.props.FloatProperty(
        name="Body Height Smoothing",
        description="Distance window used to smooth body height over stairs and bumps",
        default=0.6,
        min=0.0,
        max=5.0,
        unit="LENGTH",
        update=_on_live_param_changed,
    )

    # --- Look-at target ---------------------------------------------------------------
    look_at_target: bpy.props.PointerProperty(
        name="Look At",
        type=bpy.types.Object,
        description="Head, neck and chest track this object while walking",
        update=_on_live_param_changed,
    )
    look_at_influence: bpy.props.FloatProperty(
        name="Look Influence",
        default=1.0,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
        update=_on_live_param_changed,
    )
    look_at_max_angle: bpy.props.FloatProperty(
        name="Max Head Turn (°)",
        description="Maximum combined chest+neck+head yaw toward the target",
        default=80.0,
        min=10.0,
        max=150.0,
        update=_on_live_param_changed,
    )
    look_at_pitch: bpy.props.BoolProperty(
        name="Look Up / Down",
        description="Also pitch the head toward targets above or below eye level",
        default=True,
        update=_on_live_param_changed,
    )

    # --- Crowd lane & phase offsets ---------------------------------------------------
    lateral_offset: bpy.props.FloatProperty(
        name="Lane Offset",
        description="Walk parallel to the path at this sideways offset (+ = right)",
        default=0.0,
        min=-100.0,
        max=100.0,
        unit="LENGTH",
        update=_on_live_param_changed,
    )
    phase_offset: bpy.props.FloatProperty(
        name="Cycle Phase Offset",
        description="Start the walk cycle at this fraction of the cycle (de-syncs crowds)",
        default=0.0,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
        update=_on_live_param_changed,
    )
    crowd_group: bpy.props.StringProperty(
        name="Crowd Group",
        description="Name of the crowd this setup belongs to",
        default="",
    )
    sync_crowd_live: bpy.props.BoolProperty(
        name="Sync Crowd Live",
        description="Propagate live gait and path updates to crowd siblings in real time",
        default=True,
        update=_on_sync_crowd_toggled,
    )

    use_nla_layer: bpy.props.BoolProperty(
        name="Push to NLA Layer",
        description="Keep solved walk in an NLA FootWork_Base track so additive acting layers stack non-destructively",
        default=False,
        update=_on_live_param_changed,
    )
    acting_action: bpy.props.PointerProperty(
        name="Additive Acting Layer",
        type=bpy.types.Action,
        description="Optional additive animation clip layered on top of FootWork_Base NLA track",
        update=_on_live_param_changed,
    )

    live_update: bpy.props.BoolProperty(
        name="Live Path Update",
        description="Automatically re-solve walk whenever the path curve is edited",
        default=True,
        update=_on_live_update_toggled,
    )
    show_footstep_overlay: bpy.props.BoolProperty(
        name="Show Footstep Overlay",
        description="Display solved footstep anchors in the 3D Viewport",
        default=True,
        update=_on_overlay_changed,
    )

    # Read-only diagnostics
    last_path_length_m: bpy.props.FloatProperty(name="Path Length", default=0.0)
    last_step_count: bpy.props.IntProperty(name="Step Count", default=0)
    last_max_slide_mm: bpy.props.FloatProperty(name="Max Slide (mm)", default=0.0)
    last_solve_ms: bpy.props.FloatProperty(name="Solve Time (ms)", default=0.0)
    last_backend_used: bpy.props.StringProperty(name="Solver Backend", default="Rust Native")
    status_message: bpy.props.StringProperty(
        name="Status",
        default="Select feet + root in Pose Mode and click Create Walk Path",
    )


class FootWorkSceneState(bpy.types.PropertyGroup):
    """Scene-level container of all character FootWork setups."""

    setups: bpy.props.CollectionProperty(
        name="Walk Setups",
        type=FootWorkRigSetup,
    )
    active_setup_index: bpy.props.IntProperty(
        name="Active Setup",
        default=0,
        min=0,
        update=_on_overlay_changed,
    )


class FootWorkPreferences(bpy.types.AddonPreferences):
    """Addon preferences stored per Blender installation."""

    bl_idname = __package__

    default_samples_per_segment: bpy.props.IntProperty(
        name="Curve Samples / Segment",
        description="Resolution used for arc-length sampling",
        default=64,
        min=16,
        max=256,
        update=_on_prefs_samples_changed,
    )
    overlay_left_color: bpy.props.FloatVectorProperty(
        name="Left Step Color",
        subtype="COLOR",
        size=4,
        default=(0.15, 0.85, 0.95, 0.85),
        min=0.0,
        max=1.0,
        update=_on_overlay_changed,
    )
    overlay_right_color: bpy.props.FloatVectorProperty(
        name="Right Step Color",
        subtype="COLOR",
        size=4,
        default=(1.0, 0.55, 0.15, 0.85),
        min=0.0,
        max=1.0,
        update=_on_overlay_changed,
    )

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        layout.prop(self, "default_samples_per_segment")
        row = layout.row(align=True)
        row.prop(self, "overlay_left_color")
        row.prop(self, "overlay_right_color")


def get_active_setup(scene: bpy.types.Scene) -> FootWorkRigSetup | None:
    state = getattr(scene, "footwork_state", None)
    if state is None or len(state.setups) == 0:
        return None
    idx = max(0, min(state.active_setup_index, len(state.setups) - 1))
    return state.setups[idx]


def find_or_create_setup(
    scene: bpy.types.Scene,
    arm_obj: bpy.types.Object,
) -> FootWorkRigSetup:
    state = scene.footwork_state
    for i, s in enumerate(state.setups):
        if s.armature_object == arm_obj:
            state.active_setup_index = i
            return s

    setup = state.setups.add()
    setup.setup_label = arm_obj.name
    setup.armature_object = arm_obj
    state.active_setup_index = len(state.setups) - 1
    return setup


CLASSES = (
    FootWorkFootSlot,
    FootWorkPathEvent,
    FootWorkRigSetup,
    FootWorkSceneState,
    FootWorkPreferences,
)
