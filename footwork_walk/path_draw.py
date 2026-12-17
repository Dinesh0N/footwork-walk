# SPDX-License-Identifier: GPL-3.0-or-later
"""Viewport Draw Path tool and Ramer-Douglas-Peucker spline simplification."""

from __future__ import annotations

from collections import Counter
from typing import Optional

import bpy
from mathutils import Matrix, Vector
from mathutils.geometry import intersect_line_plane

from . import footwork_solver, live_handlers, properties


def smooth_points_3d(points: list[Vector], iterations: int = 1) -> list[Vector]:
    """Laplacian-smooth interior polyline vertices while pinning endpoints."""
    pts = [p.copy() for p in points]
    n = len(pts)
    if n < 3 or iterations <= 0:
        return pts
    from . import rust_backend

    if rust_backend.is_available():
        arr = rust_backend.smooth_simplify_3d_rust(
            [(p.x, p.y, p.z) for p in pts],
            smooth_iters=int(iterations),
            tol=0.0,
        )
        if arr is not None and len(arr) >= 2:
            return [Vector((float(r[0]), float(r[1]), float(r[2]))) for r in arr]

    for _ in range(iterations):
        nxt = [pts[0].copy()]
        for i in range(1, n - 1):
            nxt.append(pts[i - 1] * 0.25 + pts[i] * 0.50 + pts[i + 1] * 0.25)
        nxt.append(pts[-1].copy())
        pts = nxt
    return pts


def _point_to_segment_dist(p: Vector, a: Vector, b: Vector) -> float:
    ab = b - a
    len2 = ab.length_squared
    if len2 <= 1e-12:
        return (p - a).length
    t = max(0.0, min(1.0, (p - a).dot(ab) / len2))
    proj = a + ab * t
    return (p - proj).length


def simplify_points_3d(points: list[Vector], tolerance: float = 0.08) -> list[Vector]:
    """Simplify a 3D polyline via Rust/Python Ramer-Douglas-Peucker while keeping endpoints."""
    n = len(points)
    if n <= 2:
        return [p.copy() for p in points]

    tol = max(1e-4, float(tolerance))
    from . import rust_backend

    if rust_backend.is_available():
        arr = rust_backend.smooth_simplify_3d_rust(
            [(p.x, p.y, p.z) for p in points],
            smooth_iters=0,
            tol=tol,
        )
        if arr is not None and len(arr) >= 2:
            return [Vector((float(r[0]), float(r[1]), float(r[2]))) for r in arr]

    keep = [False] * n
    keep[0] = True
    keep[n - 1] = True
    stack = [(0, n - 1)]

    while stack:
        i0, i1 = stack.pop()
        if i1 - i0 <= 1:
            continue
        a = points[i0]
        b = points[i1]
        max_d = -1.0
        max_idx = -1
        for i in range(i0 + 1, i1):
            d = _point_to_segment_dist(points[i], a, b)
            if d > max_d:
                max_d = d
                max_idx = i
        if max_d > tol and max_idx > i0:
            keep[max_idx] = True
            stack.append((i0, max_idx))
            stack.append((max_idx, i1))

    out = [points[i].copy() for i, flag in enumerate(keep) if flag]
    if len(out) < 2:
        return [points[0].copy(), points[-1].copy()]
    return out


def build_bezier_curve_from_points(
    context: bpy.types.Context,
    name: str,
    ctrl_pts: list[Vector],
    existing_curve: Optional[bpy.types.Object] = None,
    closed: bool = False,
) -> bpy.types.Object:
    """Create or replace a 3D Bezier Curve object with smooth tangent handles."""
    if len(ctrl_pts) < 2:
        raise ValueError("Need at least 2 control points to build a walk curve.")

    if (
        existing_curve is not None
        and existing_curve.name in bpy.data.objects
        and existing_curve.type == "CURVE"
        and existing_curve.data is not None
    ):
        curve_obj = existing_curve
        curve_data = curve_obj.data
        curve_obj.matrix_world = Matrix.Identity(4)
        curve_data.splines.clear()
    else:
        curve_data = bpy.data.curves.new(name=name, type="CURVE")
        curve_obj = bpy.data.objects.new(name=name, object_data=curve_data)
        target_coll = (
            context.collection
            if getattr(context, "collection", None) is not None
            else context.scene.collection
        )
        target_coll.objects.link(curve_obj)

    curve_data.dimensions = "3D"
    curve_data.resolution_u = 32
    curve_data.use_path = False

    spline = curve_data.splines.new(type="BEZIER")
    n = len(ctrl_pts)
    spline.bezier_points.add(n - 1)
    spline.use_cyclic_u = bool(closed)

    for i, co in enumerate(ctrl_pts):
        spline.bezier_points[i].co = co.copy()

    # Pre-populate smooth Catmull-Rom Bezier handles so immediate sampling is smooth
    for i in range(n):
        bp = spline.bezier_points[i]
        p = ctrl_pts[i]
        if closed and n > 2:
            p_prev = ctrl_pts[(i - 1) % n]
            p_next = ctrl_pts[(i + 1) % n]
        elif i == 0:
            p_prev = p - (ctrl_pts[1] - p)
            p_next = ctrl_pts[1]
        elif i == n - 1:
            p_prev = ctrl_pts[-2]
            p_next = p + (p - ctrl_pts[-2])
        else:
            p_prev = ctrl_pts[i - 1]
            p_next = ctrl_pts[i + 1]

        d_prev = (p - p_prev).length
        d_next = (p_next - p).length
        chord = p_next - p_prev
        if chord.length_squared > 1e-10:
            dir_u = chord.normalized()
            base_len = chord.length / 6.0
            hl_len = min(d_prev * 0.42, base_len)
            hr_len = min(d_next * 0.42, base_len)
            bp.handle_left = p - dir_u * hl_len
            bp.handle_right = p + dir_u * hr_len
        else:
            bp.handle_left = p - (p - p_prev) / 3.0
            bp.handle_right = p + (p_next - p) / 3.0

        bp.handle_left_type = "AUTO"
        bp.handle_right_type = "AUTO"

    curve_data.update_tag()
    if getattr(context, "view_layer", None) is not None:
        context.view_layer.update()
    return curve_obj


def apply_drawn_path(
    context: bpy.types.Context,
    setup_or_arm,
    points_world: list[Vector],
    hit_ground_obj: Optional[bpy.types.Object] = None,
    tolerance: float = 0.08,
    closed: bool = False,
) -> bpy.types.Object:
    """Simplify drawn world points into a Bezier walk curve and solve the character on it."""
    if len(points_world) < 2:
        raise ValueError("Drawn path needs at least 2 points.")

    total_len = sum(
        (points_world[i] - points_world[i - 1]).length for i in range(1, len(points_world))
    )
    if total_len < 0.15:
        raise ValueError("Drawn path is too short (< 0.15 m).")

    scene = context.scene
    if isinstance(setup_or_arm, bpy.types.Object):
        arm_obj = setup_or_arm
        setup = properties.find_or_create_setup(scene, arm_obj)
    else:
        setup = setup_or_arm
        arm_obj = setup.armature_object

    if arm_obj is None or arm_obj.type != "ARMATURE":
        raise ValueError("Valid armature object is required before applying a drawn path.")

    pts = [Vector(p) for p in points_world]
    if len(pts) >= 5:
        pts = smooth_points_3d(pts, iterations=1)
    ctrl_pts = simplify_points_3d(pts, tolerance=tolerance)
    if len(ctrl_pts) < 2:
        ctrl_pts = [pts[0], pts[-1]]

    prev_solving = live_handlers._IS_SOLVING
    live_handlers._IS_SOLVING = True
    try:
        curve_obj = build_bezier_curve_from_points(
            context,
            f"FW_Path_{arm_obj.name}",
            ctrl_pts,
            existing_curve=setup.path_object,
            closed=closed,
        )
        setup.path_object = curve_obj

        zs = [p.z for p in ctrl_pts]
        z_span = max(zs) - min(zs)
        if hit_ground_obj is not None and hit_ground_obj.type == "MESH":
            setup.ground_mode = "TERRAIN_MESH"
            setup.ground_object = hit_ground_obj
        elif z_span > 0.02 and setup.ground_mode == "FLAT":
            setup.ground_mode = "CURVE_Z"

        if (
            setup.source_action is not None
            and bool(setup.root_bone)
            and len(setup.foot_bones) > 0
        ):
            footwork_solver.solve_walk_on_path(scene, setup, force_reanalyze=False)
            live_handlers.record_setup_signatures(setup)
        else:
            # Auto-detect rig controls and generate initial walk cycle cleanly
            if context.active_object is not None and context.mode != "OBJECT":
                bpy.ops.object.mode_set(mode="OBJECT")
            context.view_layer.objects.active = arm_obj
            live_handlers._IS_SOLVING = False
            bpy.ops.footwork.quick_walk_path()
    finally:
        live_handlers._IS_SOLVING = prev_solving

    return curve_obj


def _rig_hierarchy_objects(scene: bpy.types.Scene, arm_obj: Optional[bpy.types.Object]) -> set:
    if arm_obj is None:
        return set()
    rig_objs = {arm_obj}
    changed = True
    while changed:
        changed = False
        for ob in scene.objects:
            if ob in rig_objs:
                continue
            if ob.parent in rig_objs:
                rig_objs.add(ob)
                changed = True
                continue
            for mod in getattr(ob, "modifiers", ()):
                if mod.type == "ARMATURE" and mod.object == arm_obj:
                    rig_objs.add(ob)
                    changed = True
                    break
    return rig_objs


def _raycast_viewport_stroke(
    context: bpy.types.Context,
    coord: tuple[float, float],
    rig_objs: set,
    fallback_z: float,
) -> tuple[Optional[Vector], Optional[bpy.types.Object]]:
    from bpy_extras import view3d_utils

    region = context.region
    rv3d = context.region_data
    if region is None or rv3d is None:
        return None, None

    origin = view3d_utils.region_2d_to_origin_3d(region, rv3d, coord)
    direction = view3d_utils.region_2d_to_vector_3d(region, rv3d, coord).normalized()
    dg = context.evaluated_depsgraph_get()
    scene = context.scene

    ray_orig = origin
    remaining = 2000.0
    for _ in range(8):
        hit, loc, _norm, _fidx, obj, _mw = scene.ray_cast(
            dg, ray_orig, direction, distance=remaining
        )
        if not hit:
            break
        if obj is not None and obj.original in rig_objs:
            step = (loc - ray_orig).length + 0.02
            if step >= remaining:
                break
            ray_orig = ray_orig + direction * step
            remaining -= step
            continue
        return loc.copy(), (obj.original if obj is not None else None)

    plane_pt = intersect_line_plane(
        origin, origin + direction, Vector((0.0, 0.0, fallback_z)), Vector((0.0, 0.0, 1.0))
    )
    if plane_pt is not None and (plane_pt - origin).dot(direction) > 0.0:
        return plane_pt, None
    return None, None


class FOOTWORK_OT_draw_walk_path(bpy.types.Operator):
    """Draw a freehand walk path directly in the 3D Viewport (snaps onto scene terrain)"""

    bl_idname = "footwork.draw_walk_path"
    bl_label = "Draw Walk Path"
    bl_options = {"REGISTER", "UNDO"}

    tolerance: bpy.props.FloatProperty(
        name="Simplify Tolerance",
        description="Ramer-Douglas-Peucker simplification tolerance for Bezier control points",
        default=0.08,
        min=0.01,
        max=1.0,
        unit="LENGTH",
    )

    _points: list[Vector]
    _hit_counts: Counter
    _drawing: bool
    _draw_handle = None
    _rig_objs: set
    _fallback_z: float
    _arm_obj: Optional[bpy.types.Object]

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        setup = properties.get_active_setup(context.scene)
        if setup is not None and setup.armature_object is not None:
            return True
        obj = context.active_object
        return obj is not None and obj.type == "ARMATURE"

    def _remove_handler(self) -> None:
        if self._draw_handle is not None:
            bpy.types.SpaceView3D.draw_handler_remove(self._draw_handle, "WINDOW")
            self._draw_handle = None

    def _draw_preview(self) -> None:
        if len(self._points) < 2:
            return
        import gpu
        from gpu_extras.batch import batch_for_shader

        pts = [p + Vector((0.0, 0.0, 0.02)) for p in self._points]
        shader = gpu.shader.from_builtin("UNIFORM_COLOR")
        gpu.state.blend_set("ALPHA")
        gpu.state.line_width_set(3.0)
        try:
            shader.bind()
            shader.uniform_float("color", (0.2, 0.95, 0.65, 0.95))
            batch = batch_for_shader(shader, "LINE_STRIP", {"pos": pts})
            batch.draw(shader)
        finally:
            gpu.state.line_width_set(1.0)
            gpu.state.blend_set("NONE")

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        if context.area is None or context.area.type != "VIEW_3D":
            self.report({"ERROR"}, "Draw Walk Path must be run in the 3D Viewport.")
            return {"CANCELLED"}

        setup = properties.get_active_setup(context.scene)
        arm_obj = (
            setup.armature_object
            if setup is not None and setup.armature_object is not None
            else context.active_object
        )
        if arm_obj is None or arm_obj.type != "ARMATURE":
            self.report({"ERROR"}, "Select an Armature first.")
            return {"CANCELLED"}

        self._arm_obj = arm_obj
        self._rig_objs = _rig_hierarchy_objects(context.scene, arm_obj)
        self._fallback_z = float(arm_obj.matrix_world.translation.z)
        self._points = []
        self._hit_counts = Counter()
        self._drawing = False
        self._draw_handle = bpy.types.SpaceView3D.draw_handler_add(
            FOOTWORK_OT_draw_walk_path._draw_preview, (self,), "WINDOW", "POST_VIEW"
        )
        context.window_manager.modal_handler_add(self)
        context.workspace.status_text_set(
            "FootWork Draw Path: Drag LMB to sketch path | Enter to apply | Esc / RMB to cancel"
        )
        context.area.tag_redraw()
        return {"RUNNING_MODAL"}

    def _finish_stroke(self, context: bpy.types.Context) -> set[str]:
        self._remove_handler()
        context.workspace.status_text_set(None)
        if context.area is not None:
            context.area.tag_redraw()

        if len(self._points) < 2:
            self.report({"WARNING"}, "Draw Walk Path cancelled (stroke too short).")
            return {"CANCELLED"}

        hit_mesh = None
        if self._hit_counts:
            top_obj, top_n = self._hit_counts.most_common(1)[0]
            if top_obj is not None and top_obj.type == "MESH" and top_n >= len(self._points) // 2:
                hit_mesh = top_obj

        setup = properties.get_active_setup(context.scene)
        target = setup if (setup is not None and setup.armature_object == self._arm_obj) else self._arm_obj
        try:
            curve_obj = apply_drawn_path(
                context,
                target,
                self._points,
                hit_ground_obj=hit_mesh,
                tolerance=self.tolerance,
            )
        except Exception as exc:
            self.report({"ERROR"}, f"Draw Walk Path failed: {exc}")
            return {"CANCELLED"}

        self.report({"INFO"}, f"Created drawn walk path '{curve_obj.name}'.")
        return {"FINISHED"}

    def modal(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        if context.area is not None:
            context.area.tag_redraw()

        if event.type in {"RIGHTMOUSE", "ESC"}:
            self._remove_handler()
            context.workspace.status_text_set(None)
            return {"CANCELLED"}

        if event.type in {"RET", "NUMPAD_ENTER", "SPACE"} and event.value == "PRESS":
            return self._finish_stroke(context)

        if event.type == "LEFTMOUSE":
            if event.value == "PRESS":
                self._drawing = True
                pt, hit_obj = _raycast_viewport_stroke(
                    context,
                    (event.mouse_region_x, event.mouse_region_y),
                    self._rig_objs,
                    self._fallback_z,
                )
                if pt is not None:
                    self._points = [pt]
                    self._hit_counts.clear()
                    if hit_obj is not None:
                        self._hit_counts[hit_obj] += 1
                return {"RUNNING_MODAL"}
            if event.value == "RELEASE" and self._drawing:
                self._drawing = False
                return self._finish_stroke(context)

        if event.type == "MOUSEMOVE" and self._drawing:
            pt, hit_obj = _raycast_viewport_stroke(
                context,
                (event.mouse_region_x, event.mouse_region_y),
                self._rig_objs,
                self._fallback_z,
            )
            if pt is not None and (
                not self._points or (pt - self._points[-1]).length >= 0.05
            ):
                self._points.append(pt)
                if hit_obj is not None:
                    self._hit_counts[hit_obj] += 1
            return {"RUNNING_MODAL"}

        if event.type in {"MIDDLEMOUSE", "WHEELUPMOUSE", "WHEELDOWNMOUSE"}:
            return {"PASS_THROUGH"}

        return {"RUNNING_MODAL"}
