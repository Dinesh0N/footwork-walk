# SPDX-License-Identifier: GPL-3.0-or-later
"""Live curve-edit dependency handlers and Vulkan-safe 3D Viewport GPU overlay."""

from __future__ import annotations

from typing import Optional

import bpy
from bpy.app.handlers import persistent
from mathutils import Vector

from . import compat, curve_sampler, footwork_solver


_IS_SOLVING: bool = False
_CURVE_SIGS: dict[str, tuple] = {}
_GROUND_SIGS: dict[str, tuple] = {}
_TARGET_SIGS: dict[str, tuple] = {}
_PENDING_QUEUE: list[tuple[str, str]] = []  # (scene_name, arm_name)
_TIMER_REGISTERED: bool = False
_DRAW_HANDLE = None

_MARKER_COLORS = {
    "PAUSE": (1.0, 0.32, 0.32, 0.9),
    "SPEED": (1.0, 0.82, 0.2, 0.9),
    "GAIT": (0.25, 0.95, 0.45, 0.9),
    "FACING": (0.75, 0.4, 1.0, 0.9),
    "TURN": (0.2, 0.9, 1.0, 0.9),
}


def is_solving() -> bool:
    return _IS_SOLVING


def _compute_target_signature(target_obj: Optional[bpy.types.Object]) -> tuple:
    """Signature for look-at target that stays constant during normal playback scrubbing."""
    if target_obj is None:
        return ()
    ad = target_obj.animation_data
    if ad is not None and ad.action is not None:
        slot = compat.find_object_slot(ad.action, target_obj)
        return ("ANIM", footwork_solver._source_action_signature(ad.action, slot))
    mw = target_obj.matrix_world
    return ("MAT", tuple(round(mw[r][c], 5) for r in range(4) for c in range(4)))


def record_setup_signatures(setup) -> None:
    """Snapshot curve, ground & target signatures after a solve so we don't re-trigger."""
    if setup.path_object is not None:
        _CURVE_SIGS[setup.path_object.name] = curve_sampler.compute_curve_signature(
            setup.path_object
        )
    if setup.ground_object is not None:
        mw = setup.ground_object.matrix_world
        _GROUND_SIGS[setup.ground_object.name] = tuple(
            round(mw[r][c], 5) for r in range(4) for c in range(4)
        )
    target_obj = getattr(setup, "look_at_target", None)
    if target_obj is not None:
        _TARGET_SIGS[target_obj.name] = _compute_target_signature(target_obj)


def _solve_under_lock(scene: bpy.types.Scene, setup) -> None:
    global _IS_SOLVING
    if _IS_SOLVING:
        return
    _IS_SOLVING = True
    try:
        record_setup_signatures(setup)
        footwork_solver.solve_walk_on_path(scene, setup, force_reanalyze=False)
        record_setup_signatures(setup)
    except Exception as exc:
        setup.status_message = f"Solve error: {exc}"
    finally:
        _IS_SOLVING = False


def _timer_flush_pending():
    global _TIMER_REGISTERED
    _TIMER_REGISTERED = False
    items = list(_PENDING_QUEUE)
    _PENDING_QUEUE.clear()

    seen: set[tuple[str, str]] = set()
    for scene_name, arm_name in items:
        if (scene_name, arm_name) in seen:
            continue
        seen.add((scene_name, arm_name))
        scene = bpy.data.scenes.get(scene_name)
        if scene is None:
            continue
        state = getattr(scene, "footwork_state", None)
        if state is None:
            continue
        for setup in state.setups:
            if (
                setup.armature_object is not None
                and setup.armature_object.name == arm_name
                and setup.live_update
                and setup.path_object is not None
                and setup.source_action is not None
            ):
                _solve_under_lock(scene, setup)
                break

    # Tag 3D viewports for redraw
    wm = getattr(bpy.context, "window_manager", None)
    if wm is not None:
        for win in wm.windows:
            for area in win.screen.areas:
                if area.type == "VIEW_3D":
                    area.tag_redraw()
    return None


def schedule_or_solve_setup(scene: bpy.types.Scene, setup) -> None:
    """Solve immediately in headless mode or coalesce via 30ms timer in UI."""
    if setup.armature_object is None:
        return
    if bpy.app.background:
        _solve_under_lock(scene, setup)
        return

    global _TIMER_REGISTERED
    pair = (scene.name, setup.armature_object.name)
    if pair not in _PENDING_QUEUE:
        _PENDING_QUEUE.append(pair)
    if not _TIMER_REGISTERED:
        _TIMER_REGISTERED = True
        bpy.app.timers.register(_timer_flush_pending, first_interval=0.03)


@persistent
def on_depsgraph_update_post(scene, depsgraph=None) -> None:
    """Detect curve, ground, or look-at target edits and re-solve affected setups."""
    if _IS_SOLVING or scene is None:
        return

    state = getattr(scene, "footwork_state", None)
    if state is None or len(state.setups) == 0:
        return

    updated_ids = set()
    if depsgraph is not None:
        for upd in depsgraph.updates:
            if upd.id is not None:
                updated_ids.add(upd.id.original)

    for setup in state.setups:
        if (
            not setup.live_update
            or setup.armature_object is None
            or setup.path_object is None
            or setup.source_action is None
        ):
            continue

        path_obj = setup.path_object
        if path_obj.type != "CURVE" or path_obj.data is None:
            continue

        ground_obj = setup.ground_object
        curve_touched = (
            path_obj in updated_ids or path_obj.data in updated_ids
        )
        ground_touched = (
            setup.ground_mode == "TERRAIN_MESH"
            and ground_obj is not None
            and (ground_obj in updated_ids or ground_obj.data in updated_ids)
        )

        # Also check lightweight geometry/transform signature when small enough
        new_sig = curve_sampler.compute_curve_signature(path_obj)
        sig_changed = new_sig != _CURVE_SIGS.get(path_obj.name)

        ground_sig_changed = False
        if setup.ground_mode == "TERRAIN_MESH" and ground_obj is not None:
            mw = ground_obj.matrix_world
            gsig = tuple(round(mw[r][c], 5) for r in range(4) for c in range(4))
            ground_sig_changed = gsig != _GROUND_SIGS.get(ground_obj.name)

        target_obj = getattr(setup, "look_at_target", None)
        target_sig_changed = False
        if target_obj is not None:
            tsig = _compute_target_signature(target_obj)
            target_sig_changed = tsig != _TARGET_SIGS.get(target_obj.name)

        if (
            curve_touched
            or sig_changed
            or ground_touched
            or ground_sig_changed
            or target_sig_changed
        ):
            schedule_or_solve_setup(scene, setup)


@persistent
def on_load_post(_dummy=None) -> None:
    """Clear volatile runtime caches whenever a .blend file is loaded."""
    _CURVE_SIGS.clear()
    _GROUND_SIGS.clear()
    _TARGET_SIGS.clear()
    _PENDING_QUEUE.clear()
    footwork_solver.clear_runtime_caches()


def _draw_footsteps_3d() -> None:
    """Vulkan/OpenGL-safe 3D Viewport overlay drawing planted footsteps & event markers."""
    if bpy.app.background:
        return
    context = bpy.context
    scene = getattr(context, "scene", None)
    if scene is None:
        return
    state = getattr(scene, "footwork_state", None)
    if state is None or len(state.setups) == 0:
        return

    idx = max(0, min(state.active_setup_index, len(state.setups) - 1))
    setup = state.setups[idx]
    if not setup.show_footstep_overlay or setup.armature_object is None:
        return

    steps = footwork_solver.get_overlay_footsteps(setup.armature_object.name)
    markers = footwork_solver.get_overlay_markers(setup.armature_object.name)
    if not steps and not markers:
        return

    import gpu
    from gpu_extras.batch import batch_for_shader

    left_col = (0.15, 0.85, 0.95, 0.85)
    right_col = (1.0, 0.55, 0.15, 0.85)
    neutral_col = (0.85, 0.95, 0.35, 0.85)

    addon_entry = context.preferences.addons.get(__package__)
    if addon_entry is not None and hasattr(addon_entry, "preferences"):
        prefs = addon_entry.preferences
        left_col = tuple(prefs.overlay_left_color)
        right_col = tuple(prefs.overlay_right_color)

    batches_by_color: dict[tuple, list[Vector]] = {
        left_col: [],
        right_col: [],
        neutral_col: [],
    }
    for mc in _MARKER_COLORS.values():
        batches_by_color.setdefault(mc, [])

    up = Vector((0.0, 0.0, 1.0))

    for st in steps:
        pos = st["pos"] + Vector((0.0, 0.0, 0.008))
        fwd = st["fwd"]
        if fwd.length_squared < 1e-8:
            fwd = Vector((0.0, -1.0, 0.0))
        else:
            fwd = fwd.normalized()
        right = fwd.cross(up).normalized()

        half_l = 0.09
        half_w = 0.045
        c0 = pos + fwd * half_l - right * half_w
        c1 = pos + fwd * half_l + right * half_w
        c2 = pos - fwd * half_l + right * half_w
        c3 = pos - fwd * half_l - right * half_w
        tip = pos + fwd * (half_l + 0.05)

        side = st.get("side", "")
        col = left_col if side == "L" else (right_col if side == "R" else neutral_col)
        pts = batches_by_color[col]
        pts.extend((c0, c1, c1, c2, c2, c3, c3, c0, pos, tip))

    for mk in markers:
        pos = mk["pos"] + Vector((0.0, 0.0, 0.02))
        col = _MARKER_COLORS.get(mk.get("type", ""), neutral_col)
        r = 0.14
        dx = Vector((r, 0.0, 0.0))
        dy = Vector((0.0, r, 0.0))
        p_n = pos + dy
        p_e = pos + dx
        p_s = pos - dy
        p_w = pos - dx
        top = pos + Vector((0.0, 0.0, 0.35))
        pts = batches_by_color.setdefault(col, [])
        pts.extend((p_n, p_e, p_e, p_s, p_s, p_w, p_w, p_n, pos, top))

    shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    gpu.state.blend_set("ALPHA")
    gpu.state.line_width_set(2.0)
    try:
        shader.bind()
        for col, pts in batches_by_color.items():
            if not pts:
                continue
            shader.uniform_float("color", col)
            batch = batch_for_shader(shader, "LINES", {"pos": pts})
            batch.draw(shader)
    finally:
        gpu.state.line_width_set(1.0)
        gpu.state.blend_set("NONE")


def register() -> None:
    global _DRAW_HANDLE
    if on_depsgraph_update_post not in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.append(on_depsgraph_update_post)
    if on_load_post not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(on_load_post)

    if not bpy.app.background and _DRAW_HANDLE is None:
        _DRAW_HANDLE = bpy.types.SpaceView3D.draw_handler_add(
            _draw_footsteps_3d, (), "WINDOW", "POST_VIEW"
        )


def unregister() -> None:
    global _DRAW_HANDLE, _TIMER_REGISTERED
    if _DRAW_HANDLE is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_DRAW_HANDLE, "WINDOW")
        _DRAW_HANDLE = None

    if bpy.app.timers.is_registered(_timer_flush_pending):
        bpy.app.timers.unregister(_timer_flush_pending)
    _TIMER_REGISTERED = False
    _PENDING_QUEUE.clear()

    if on_depsgraph_update_post in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.remove(on_depsgraph_update_post)
    if on_load_post in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(on_load_post)

    _CURVE_SIGS.clear()
    _GROUND_SIGS.clear()
    _TARGET_SIGS.clear()
    footwork_solver.clear_runtime_caches()
