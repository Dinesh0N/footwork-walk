# SPDX-License-Identifier: GPL-3.0-or-later
"""Exact Euclidean arc-length curve sampling and terrain projection."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from typing import Optional

import bpy
from mathutils import Vector
from mathutils.geometry import interpolate_bezier


@dataclass(frozen=True)
class CurveSample:
    """Evaluated frame on a path curve at a given arc-length distance."""

    position: Vector
    tangent_xy: Vector
    tangent_3d: Vector
    up_normal: Vector
    curvature: float
    distance: float
    progress: float
    at_end: bool


def _eval_nurbs_point(
    ctrl_homog: list[tuple[float, float, float, float]],
    knots: list[float],
    degree: int,
    u: float,
) -> Vector:
    """Evaluate a rational B-spline point at parameter ``u`` using Cox-de-Boor."""
    n_ctrl = len(ctrl_homog)
    # Clamp u into valid domain
    u_min = knots[degree]
    u_max = knots[n_ctrl]
    if u <= u_min:
        span = degree
        u = u_min
    elif u >= u_max:
        span = n_ctrl - 1
        u = u_max
    else:
        span = bisect_right(knots, u, degree, n_ctrl) - 1
        span = max(degree, min(span, n_ctrl - 1))

    # de Boor algorithm in homogeneous 4D space
    d = [list(ctrl_homog[span - degree + j]) for j in range(degree + 1)]
    for r in range(1, degree + 1):
        for j in range(degree, r - 1, -1):
            ki = span - degree + j
            denom = knots[ki + degree + 1 - r] - knots[ki]
            alpha = (u - knots[ki]) / denom if abs(denom) > 1e-12 else 0.0
            one_m = 1.0 - alpha
            for c in range(4):
                d[j][c] = one_m * d[j - 1][c] + alpha * d[j][c]

    hx, hy, hz, hw = d[degree]
    if abs(hw) < 1e-12:
        return Vector((hx, hy, hz))
    inv_w = 1.0 / hw
    return Vector((hx * inv_w, hy * inv_w, hz * inv_w))


def _sample_nurbs_spline(
    spline: bpy.types.Spline,
    matrix_world,
    samples_per_segment: int,
) -> list[Vector]:
    """Sample a Blender NURBS spline in world space."""
    pts = list(spline.points)
    n = len(pts)
    if n == 0:
        return []
    if n == 1:
        return [matrix_world @ pts[0].co.xyz]

    degree = max(1, min(spline.order_u - 1, n - 1))
    cyclic = bool(spline.use_cyclic_u)

    def _to_homog(pt) -> tuple[float, float, float, float]:
        w = float(pt.co.w) if abs(pt.co.w) > 1e-8 else 1.0
        p = matrix_world @ pt.co.xyz
        return (p.x * w, p.y * w, p.z * w, w)

    homog = [_to_homog(pt) for pt in pts]

    if cyclic:
        ctrl = homog + homog[:degree]
        m = len(ctrl)
        knots = [float(i) for i in range(m + degree + 1)]
        u_start = float(degree)
        u_end = float(n + degree)
        seg_count = n
    else:
        ctrl = homog
        m = len(ctrl)
        if spline.use_endpoint_u:
            span_count = max(1, m - degree)
            knots = (
                [0.0] * (degree + 1)
                + [float(i) for i in range(1, span_count)]
                + [float(span_count)] * (degree + 1)
            )
            u_start = 0.0
            u_end = float(span_count)
        else:
            knots = [float(i) for i in range(m + degree + 1)]
            u_start = float(degree)
            u_end = float(m)
        seg_count = max(1, m - degree)

    total_steps = max(16, seg_count * max(8, samples_per_segment // 2))
    result: list[Vector] = []
    for i in range(total_steps + 1):
        t = i / total_steps
        u = u_start + (u_end - u_start) * t
        result.append(_eval_nurbs_point(ctrl, knots, degree, u))
    return result


def _sample_spline_world(
    spline: bpy.types.Spline,
    matrix_world,
    samples_per_segment: int = 64,
) -> tuple[list[Vector], bool]:
    """Return ``(world_points, is_cyclic)`` along a Blender Curve spline."""
    cyclic = bool(spline.use_cyclic_u)
    stype = spline.type

    if stype == "BEZIER":
        bps = list(spline.bezier_points)
        n = len(bps)
        if n == 0:
            return [], cyclic
        if n == 1:
            return [matrix_world @ bps[0].co], cyclic

        world_co = [matrix_world @ bp.co for bp in bps]
        world_hr = [matrix_world @ bp.handle_right for bp in bps]
        world_hl = [matrix_world @ bp.handle_left for bp in bps]

        points: list[Vector] = []
        seg_count = n if cyclic else n - 1
        res = max(8, samples_per_segment)
        for seg in range(seg_count):
            i0 = seg
            i1 = (seg + 1) % n
            pts = interpolate_bezier(
                world_co[i0],
                world_hr[i0],
                world_hl[i1],
                world_co[i1],
                res,
            )
            if seg > 0 and pts:
                pts = pts[1:]
            points.extend(pts)
        return points, cyclic

    if stype == "POLY":
        raw_pts = [matrix_world @ pt.co.xyz for pt in spline.points]
        n = len(raw_pts)
        if n <= 1:
            return raw_pts, cyclic
        sub = max(4, samples_per_segment // 4)
        points = []
        seg_count = n if cyclic else n - 1
        for seg in range(seg_count):
            p0 = raw_pts[seg]
            p1 = raw_pts[(seg + 1) % n]
            start_k = 0 if seg == 0 else 1
            for k in range(start_k, sub + 1):
                points.append(p0.lerp(p1, k / sub))
        return points, cyclic

    if stype == "NURBS":
        return _sample_nurbs_spline(spline, matrix_world, samples_per_segment), cyclic

    # Fallback
    raw_pts = [matrix_world @ pt.co.xyz for pt in spline.points]
    return raw_pts, cyclic


def compute_curve_signature(curve_obj: Optional[bpy.types.Object]) -> tuple:
    """Return a hashable signature reflecting control points and world transform."""
    if curve_obj is None or curve_obj.type != "CURVE" or curve_obj.data is None:
        return ()

    mat = curve_obj.matrix_world
    mat_sig = tuple(round(mat[r][c], 5) for r in range(4) for c in range(4))
    spline_sigs = []
    for sp in curve_obj.data.splines:
        if sp.type == "BEZIER":
            pts_sig = tuple(
                (
                    round(bp.co.x, 5),
                    round(bp.co.y, 5),
                    round(bp.co.z, 5),
                    round(bp.handle_left.x, 5),
                    round(bp.handle_left.y, 5),
                    round(bp.handle_left.z, 5),
                    round(bp.handle_right.x, 5),
                    round(bp.handle_right.y, 5),
                    round(bp.handle_right.z, 5),
                )
                for bp in sp.bezier_points
            )
        else:
            pts_sig = tuple(
                (
                    round(pt.co.x, 5),
                    round(pt.co.y, 5),
                    round(pt.co.z, 5),
                    round(pt.co.w, 5),
                )
                for pt in sp.points
            )
        spline_sigs.append(
            (sp.type, bool(sp.use_cyclic_u), int(sp.order_u), bool(sp.use_endpoint_u), pts_sig)
        )
    return (mat_sig, tuple(spline_sigs))


class CurveArcLengthSampler:
    """Exact arc-length parameterized sampler for a Blender Curve object."""

    def __init__(
        self,
        curve_obj: bpy.types.Object,
        samples_per_segment: int = 64,
    ) -> None:
        if curve_obj is None or curve_obj.type != "CURVE" or curve_obj.data is None:
            raise ValueError("Path object must be a valid Curve object.")

        splines = list(curve_obj.data.splines)
        if not splines:
            raise ValueError(f"Curve '{curve_obj.name}' contains no splines.")

        # Prefer active spline if valid, else first non-empty spline
        target_spline = splines[0]
        if curve_obj.data.splines.active is not None:
            target_spline = curve_obj.data.splines.active

        raw_pts, cyclic = _sample_spline_world(
            target_spline,
            curve_obj.matrix_world,
            samples_per_segment=samples_per_segment,
        )
        if not raw_pts:
            raise ValueError(f"Curve '{curve_obj.name}' has no points.")

        # Deduplicate coincident consecutive samples while keeping closure on cyclic
        pts: list[Vector] = [raw_pts[0].copy()]
        for p in raw_pts[1:]:
            if (p - pts[-1]).length > 1e-7:
                pts.append(p.copy())
        if cyclic and len(pts) > 2 and (pts[-1] - pts[0]).length > 1e-7:
            pts.append(pts[0].copy())

        self.cyclic: bool = cyclic
        self.points: list[Vector] = pts
        n = len(pts)

        cum_s: list[float] = [0.0] * n
        for i in range(1, n):
            cum_s[i] = cum_s[i - 1] + (pts[i] - pts[i - 1]).length

        self.arc_lengths: list[float] = cum_s
        self.total_length: float = cum_s[-1]

        # Precompute unit 3D tangents and horizontal signed curvature
        tangents: list[Vector] = []
        for i in range(n):
            if cyclic and n > 2:
                i_prev = (i - 1) if i > 0 else (n - 2)
                i_next = (i + 1) if i < n - 1 else 1
            else:
                i_prev = max(0, i - 1)
                i_next = min(n - 1, i + 1)
            vec = pts[i_next] - pts[i_prev]
            if vec.length_squared < 1e-12:
                vec = Vector((0.0, -1.0, 0.0))
            else:
                vec.normalize()
            tangents.append(vec)
        self.tangents: list[Vector] = tangents

        curvatures: list[float] = [0.0] * n
        for i in range(n):
            if cyclic and n > 2:
                i_prev = (i - 1) if i > 0 else (n - 2)
                i_next = (i + 1) if i < n - 1 else 1
                ds = (cum_s[i] - cum_s[i_prev] if i > 0 else cum_s[-1] - cum_s[-2]) + (
                    cum_s[i_next] - cum_s[i] if i < n - 1 else cum_s[1]
                )
            else:
                i_prev = max(0, i - 1)
                i_next = min(n - 1, i + 1)
                ds = cum_s[i_next] - cum_s[i_prev]

            t0 = Vector((tangents[i_prev].x, tangents[i_prev].y, 0.0))
            t1 = Vector((tangents[i_next].x, tangents[i_next].y, 0.0))
            if t0.length_squared > 1e-10 and t1.length_squared > 1e-10 and ds > 1e-6:
                t0.normalize()
                t1.normalize()
                cross_z = t0.x * t1.y - t0.y * t1.x
                curvatures[i] = max(-5.0, min(5.0, cross_z / ds))
        self.curvatures: list[float] = curvatures

    def _eval_raw(self, s: float) -> tuple[Vector, Vector, float]:
        """Evaluate ``(position, tangent_3d, curvature)`` at clamped arc-length ``s``."""
        n = len(self.points)
        if n == 1 or self.total_length <= 1e-7:
            return self.points[0].copy(), Vector((0.0, -1.0, 0.0)), 0.0

        s_clamped = max(0.0, min(s, self.total_length))
        idx = bisect_right(self.arc_lengths, s_clamped) - 1
        idx = max(0, min(idx, n - 2))

        s0 = self.arc_lengths[idx]
        s1 = self.arc_lengths[idx + 1]
        seg = s1 - s0
        alpha = (s_clamped - s0) / seg if seg > 1e-9 else 0.0

        pos = self.points[idx].lerp(self.points[idx + 1], alpha)
        tan = self.tangents[idx].lerp(self.tangents[idx + 1], alpha)
        if tan.length_squared < 1e-12:
            tan = self.points[idx + 1] - self.points[idx]
        if tan.length_squared < 1e-12:
            tan = Vector((0.0, -1.0, 0.0))
        else:
            tan.normalize()
        curv = self.curvatures[idx] * (1.0 - alpha) + self.curvatures[idx + 1] * alpha
        return pos, tan, curv

    def sample(
        self,
        distance: float,
        stop_at_end: bool = True,
        lookahead: float = 0.0,
    ) -> CurveSample:
        """Sample curve position, smoothed XY heading, and curvature at ``distance``."""
        L = self.total_length
        if L <= 1e-7:
            pos = self.points[0].copy()
            tan3 = Vector((0.0, -1.0, 0.0))
            return CurveSample(
                position=pos,
                tangent_xy=tan3.copy(),
                tangent_3d=tan3,
                up_normal=Vector((0.0, 0.0, 1.0)),
                curvature=0.0,
                distance=0.0,
                progress=1.0,
                at_end=True,
            )

        at_end = False
        extrapolated_pos: Optional[Vector] = None
        if self.cyclic:
            d = distance % L
        elif distance <= 0.0:
            d = 0.0
        elif distance >= L:
            at_end = True
            d = L
            if not stop_at_end:
                end_pos, end_tan, _ = self._eval_raw(L)
                extrapolated_pos = end_pos + end_tan * (distance - L)
        else:
            d = distance

        pos, tan3, curv = self._eval_raw(d)
        if extrapolated_pos is not None:
            pos = extrapolated_pos

        # Compute smoothed horizontal tangent over [d - 0.5*lookahead, d + 0.5*lookahead]
        if lookahead > 1e-4 and L > 1e-4:
            half = 0.5 * min(lookahead, L)
            if self.cyclic:
                d_a = (d - half) % L
                d_b = (d + half) % L
                p_a, _, _ = self._eval_raw(d_a)
                p_b, _, _ = self._eval_raw(d_b)
                chord = p_b - p_a
            else:
                d_a = max(0.0, d - half)
                d_b = min(L, d + half)
                p_a, _, _ = self._eval_raw(d_a)
                p_b, _, _ = self._eval_raw(d_b)
                chord = p_b - p_a
            tan_xy = Vector((chord.x, chord.y, 0.0))
        else:
            tan_xy = Vector((tan3.x, tan3.y, 0.0))

        if tan_xy.length_squared < 1e-10:
            tan_xy = Vector((tan3.x, tan3.y, 0.0))
        if tan_xy.length_squared < 1e-10:
            tan_xy = Vector((0.0, -1.0, 0.0))
        else:
            tan_xy.normalize()

        return CurveSample(
            position=pos,
            tangent_xy=tan_xy,
            tangent_3d=tan3,
            up_normal=Vector((0.0, 0.0, 1.0)),
            curvature=curv,
            distance=distance if not stop_at_end else d,
            progress=min(1.0, max(0.0, d / L)),
            at_end=at_end,
        )

    def nearest_curve_z(self, world_xy: Vector) -> float:
        """Return world Z of the closest curve sample in XY."""
        n = len(self.points)
        if n == 0:
            return 0.0
        if n == 1:
            return float(self.points[0].z)

        qx, qy = float(world_xy.x), float(world_xy.y)
        best_d2 = float("inf")
        best_z = float(self.points[0].z)

        for i in range(n - 1):
            a = self.points[i]
            b = self.points[i + 1]
            dx = b.x - a.x
            dy = b.y - a.y
            len2 = dx * dx + dy * dy
            if len2 > 1e-12:
                t = ((qx - a.x) * dx + (qy - a.y) * dy) / len2
                t = max(0.0, min(1.0, t))
            else:
                t = 0.0
            px = a.x + dx * t
            py = a.y + dy * t
            d2 = (qx - px) ** 2 + (qy - py) ** 2
            if d2 < best_d2:
                best_d2 = d2
                best_z = a.z + (b.z - a.z) * t

        return float(best_z)


def project_to_ground(
    world_pos: Vector,
    ground_mode: str,
    sampler: Optional[CurveArcLengthSampler],
    ground_obj: Optional[bpy.types.Object],
    base_ground_z: float,
    depsgraph: Optional[bpy.types.Depsgraph] = None,
) -> tuple[float, Vector]:
    """Resolve ``(ground_z, ground_normal_world)`` for an XY world position."""
    up = Vector((0.0, 0.0, 1.0))

    if ground_mode == "TERRAIN_MESH" and ground_obj is not None and ground_obj.type == "MESH":
        eval_obj = ground_obj.evaluated_get(depsgraph) if depsgraph is not None else ground_obj
        mw = eval_obj.matrix_world
        try:
            mw_inv = mw.inverted()
            ray_origin_w = Vector((world_pos.x, world_pos.y, world_pos.z + 10.0))
            ray_dir_w = Vector((0.0, 0.0, -1.0))
            orig_local = mw_inv @ ray_origin_w
            dir_local = mw_inv.to_3x3() @ ray_dir_w
            hit, loc_local, norm_local, _face_idx = eval_obj.ray_cast(
                orig_local, dir_local, distance=50.0
            )
            if hit:
                hit_w = mw @ loc_local
                norm_w = (mw_inv.transposed().to_3x3() @ norm_local)
                if norm_w.length_squared > 1e-10:
                    norm_w.normalize()
                    if norm_w.z < 0.0:
                        norm_w = -norm_w
                else:
                    norm_w = up.copy()
                return float(hit_w.z), norm_w
        except Exception:
            pass

    if ground_mode in ("CURVE_Z", "TERRAIN_MESH") and sampler is not None:
        return sampler.nearest_curve_z(world_pos), up

    return float(base_ground_z), up


def create_walk_path_curve(
    context: bpy.types.Context,
    name: str,
    start_pos: Vector,
    forward_dir: Vector,
    total_length: float,
) -> bpy.types.Object:
    """Create an editable 4-point 3D Bezier curve extending forward from ``start_pos``."""
    fwd = Vector((forward_dir.x, forward_dir.y, 0.0))
    if fwd.length_squared < 1e-8:
        fwd = Vector((0.0, -1.0, 0.0))
    else:
        fwd.normalize()

    length = max(float(total_length), 2.0)

    curve_data = bpy.data.curves.new(name=name, type="CURVE")
    curve_data.dimensions = "3D"
    curve_data.resolution_u = 32
    curve_data.use_path = False

    spline = curve_data.splines.new(type="BEZIER")
    n_pts = 4
    spline.bezier_points.add(n_pts - 1)
    seg_len = length / float(n_pts - 1)
    handle_offset = fwd * (seg_len / 3.0)

    for i in range(n_pts):
        bp = spline.bezier_points[i]
        p = start_pos + fwd * (seg_len * i)
        bp.co = p
        bp.handle_left = p - handle_offset
        bp.handle_right = p + handle_offset
        bp.handle_left_type = "AUTO"
        bp.handle_right_type = "AUTO"

    curve_obj = bpy.data.objects.new(name=name, object_data=curve_data)
    target_coll = context.collection if context.collection is not None else context.scene.collection
    target_coll.objects.link(curve_obj)
    return curve_obj
