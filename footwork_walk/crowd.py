# SPDX-License-Identifier: GPL-3.0-or-later
"""Multi-character crowd duplication, formation spacing, and de-synced solving."""

from __future__ import annotations

import math
import random

import bpy

from . import curve_sampler, footwork_solver, live_handlers, properties


_SKIP_COPY_PROPS = {
    "name",
    "setup_label",
    "armature_object",
    "solved_action",
    "foot_bones",
    "active_foot_index",
    "path_events",
    "active_event_index",
    "last_path_length_m",
    "last_step_count",
    "last_max_slide_mm",
    "last_solve_ms",
    "status_message",
}


def copy_setup_settings(src_setup, dst_setup) -> None:
    """Copy configuration, foot slots, and path events from ``src_setup`` to ``dst_setup``."""
    for prop in src_setup.bl_rna.properties:
        pid = prop.identifier
        if pid in _SKIP_COPY_PROPS or prop.is_readonly:
            continue
        setattr(dst_setup, pid, getattr(src_setup, pid))

    dst_setup.solved_action = None

    dst_setup.foot_bones.clear()
    for slot in src_setup.foot_bones:
        item = dst_setup.foot_bones.add()
        item.bone_name = slot.bone_name
    dst_setup.active_foot_index = 0

    dst_setup.path_events.clear()
    for ev in src_setup.path_events:
        nev = dst_setup.path_events.add()
        for ep in ev.bl_rna.properties:
            eid = ep.identifier
            if eid == "name" or ep.is_readonly:
                continue
            setattr(nev, eid, getattr(ev, eid))
    dst_setup.active_event_index = 0


def duplicate_rig_hierarchy(
    context: bpy.types.Context,
    src_arm: bpy.types.Object,
) -> bpy.types.Object:
    """Duplicate ``src_arm`` and all dependent child / Armature-deformed objects."""
    scene = context.scene
    if context.active_object is not None and context.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")

    rig_objs = {src_arm}
    changed = True
    vl_objs = list(context.view_layer.objects)
    while changed:
        changed = False
        for ob in vl_objs:
            if ob in rig_objs:
                continue
            if ob.parent in rig_objs:
                rig_objs.add(ob)
                changed = True
                continue
            for mod in getattr(ob, "modifiers", ()):
                if mod.type == "ARMATURE" and mod.object == src_arm:
                    rig_objs.add(ob)
                    changed = True
                    break

    for ob in context.view_layer.objects:
        try:
            ob.select_set(ob in rig_objs)
        except Exception:
            pass
    context.view_layer.objects.active = src_arm

    res = bpy.ops.object.duplicate(linked=False)
    if res != {"FINISHED"}:
        raise RuntimeError(f"Failed to duplicate armature '{src_arm.name}': {res}")

    new_arm = context.active_object
    if new_arm is None or new_arm.type != "ARMATURE" or new_arm == src_arm:
        cands = [o for o in context.selected_objects if o.type == "ARMATURE" and o != src_arm]
        if not cands:
            raise RuntimeError("Duplicated armature was not found in selection.")
        new_arm = cands[0]

    from . import library_rigs

    for o in context.selected_objects:
        ov = getattr(o, "override_library", None)
        if ov is not None:
            try:
                ov.is_system_override = False
            except Exception:
                pass
    library_rigs.ensure_rigify_props_overridable(new_arm)
    return new_arm


def create_crowd(
    context: bpy.types.Context,
    leader_setup,
    count: int = 3,
    formation: str = "SINGLE_FILE",
    spacing: float = 1.3,
    lane_spacing: float = 1.0,
    columns: int = 2,
    speed_variation: float = 0.06,
    random_phase: bool = True,
    seed: int = 42,
) -> list:
    """Spawn ``count - 1`` duplicates of ``leader_setup`` in formation and solve all characters."""
    scene = context.scene
    if leader_setup is None:
        raise ValueError("No active FootWork setup.")
    src_arm = leader_setup.armature_object
    path_obj = leader_setup.path_object
    if src_arm is None or path_obj is None or leader_setup.source_action is None:
        raise ValueError("Create a Walk Path for the character first.")

    count = max(2, int(count))
    samples_per_seg = footwork_solver._get_samples_per_segment()
    sampler = curve_sampler.CurveArcLengthSampler(path_obj, samples_per_segment=samples_per_seg)
    path_len = sampler.total_length
    stop_at_end = bool(leader_setup.stop_at_end) and (not sampler.cyclic)

    base_start = float(leader_setup.start_offset)
    base_end = float(leader_setup.end_offset)
    base_lat = float(leader_setup.lateral_offset)
    base_phase = float(leader_setup.phase_offset)
    base_speed = float(leader_setup.speed_scale)
    group_name = leader_setup.crowd_group or f"Crowd_{src_arm.name}"

    saved_active = context.view_layer.objects.active
    saved_mode = context.mode
    prev_solving = live_handlers._IS_SOLVING
    live_handlers._IS_SOLVING = True
    try:
        setups = [leader_setup]
        for idx in range(1, count):
            dup_arm = duplicate_rig_hierarchy(context, src_arm)
            dup_setup = properties.find_or_create_setup(scene, dup_arm)
            copy_setup_settings(leader_setup, dup_setup)
            dup_setup.setup_label = f"{leader_setup.setup_label} ({idx + 1})"
            setups.append(dup_setup)

        if formation == "SIDE_BY_SIDE":
            for i, s in enumerate(setups):
                s.start_offset = base_start
                s.end_offset = base_end
                s.lateral_offset = base_lat + (float(i) - 0.5 * float(count - 1)) * float(
                    lane_spacing
                )
        elif formation == "GRID":
            cols = max(1, int(columns))
            n_rows = int(math.ceil(float(count) / float(cols)))
            eff_spacing = float(spacing)
            if stop_at_end and n_rows > 1:
                avail = max(0.0, path_len - base_start - base_end)
                eff_spacing = min(eff_spacing, 0.75 * avail / float(n_rows - 1))
            for i, s in enumerate(setups):
                row = i // cols
                col = i % cols
                s.start_offset = base_start + float(n_rows - 1 - row) * eff_spacing
                s.end_offset = base_end + float(row) * eff_spacing
                s.lateral_offset = base_lat + (float(col) - 0.5 * float(cols - 1)) * float(
                    lane_spacing
                )
        else:
            # SINGLE_FILE: leader (i=0) leads farthest ahead along the path
            eff_spacing = float(spacing)
            if stop_at_end:
                avail = max(0.0, path_len - base_start - base_end)
                eff_spacing = min(eff_spacing, 0.75 * avail / float(max(1, count - 1)))
            for i, s in enumerate(setups):
                s.start_offset = base_start + float(count - 1 - i) * eff_spacing
                s.end_offset = base_end + float(i) * eff_spacing
                s.lateral_offset = base_lat

        rng = random.Random(int(seed))
        for i, s in enumerate(setups):
            s.crowd_group = group_name
            if i >= 1:
                s.variation_seed = (int(seed) + i * 17) % 10001
                if random_phase:
                    s.phase_offset = (
                        base_phase + (float(i) / float(count)) + rng.uniform(-0.10, 0.10)
                    ) % 1.0
                if speed_variation > 1e-4:
                    s.speed_scale = max(
                        0.1, base_speed * (1.0 + rng.uniform(-speed_variation, speed_variation))
                    )

        for s in setups:
            footwork_solver.solve_walk_on_path(scene, s, force_reanalyze=False)
            live_handlers.record_setup_signatures(s, scene=scene)

        # Keep leader selected as active setup & restore active armature
        state = scene.footwork_state
        for idx, st in enumerate(state.setups):
            if st == leader_setup:
                state.active_setup_index = idx
                break
        if context.active_object is not None and context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        for ob in context.view_layer.objects:
            ob.select_set(ob == src_arm)
        context.view_layer.objects.active = src_arm
        if saved_mode == "POSE" and saved_active == src_arm:
            bpy.ops.object.mode_set(mode="POSE")
    finally:
        live_handlers._IS_SOLVING = prev_solving

    return setups
