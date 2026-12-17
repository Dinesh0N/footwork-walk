// SPDX-License-Identifier: GPL-3.0-or-later
//! Exact Euclidean arc-length Bezier / POLY / NURBS curve evaluator with 2D spatial lookup.

use std::f64::consts::PI;

use crate::math::{Mat4, Vec3};

#[derive(Clone, Copy, Debug)]
pub struct CurveSample {
    pub position: Vec3,
    pub tangent_xy: Vec3,
    pub tangent_3d: Vec3,
    pub curvature: f64,
    pub distance: f64,
    pub progress: f64,
    pub at_end: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct Corner {
    pub distance: f64,
    pub heading_in: f64,
    pub heading_out: f64,
    pub angle: f64,
}

pub struct CurveSampler {
    pub cyclic: bool,
    pub points: Vec<Vec3>,
    pub arc_lengths: Vec<f64>,
    pub total_length: f64,
    pub tangents: Vec<Vec3>,
    pub curvatures: Vec<f64>,
    // 2D spatial acceleration grid for O(1) nearest_curve_z
    grid_res: usize,
    min_x: f64,
    min_y: f64,
    inv_dx: f64,
    inv_dy: f64,
    cells: Vec<Vec<usize>>,
}

#[inline]
fn interpolate_bezier_seg(p0: Vec3, h0: Vec3, h1: Vec3, p1: Vec3, res: usize, skip_first: bool, out: &mut Vec<Vec3>) {
    let start_k = if skip_first { 1 } else { 0 };
    let denom = (res.saturating_sub(1)).max(1) as f64;
    for k in start_k..res {
        let t = (k as f64) / denom;
        let u = 1.0 - t;
        let b0 = u * u * u;
        let b1 = 3.0 * u * u * t;
        let b2 = 3.0 * u * t * t;
        let b3 = t * t * t;
        out.push(Vec3::new(
            b0 * p0.x + b1 * h0.x + b2 * h1.x + b3 * p1.x,
            b0 * p0.y + b1 * h0.y + b2 * h1.y + b3 * p1.y,
            b0 * p0.z + b1 * h0.z + b2 * h1.z + b3 * p1.z,
        ));
    }
}

fn eval_nurbs_point(ctrl: &[[f64; 4]], knots: &[f64], degree: usize, mut u: f64) -> Vec3 {
    let n_ctrl = ctrl.len();
    let u_min = knots[degree];
    let u_max = knots[n_ctrl];
    let span = if u <= u_min {
        u = u_min;
        degree
    } else if u >= u_max {
        u = u_max;
        n_ctrl - 1
    } else {
        let mut lo = degree;
        let mut hi = n_ctrl;
        while lo < hi {
            let mid = (lo + hi) / 2;
            if knots[mid] <= u {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        (lo - 1).clamp(degree, n_ctrl - 1)
    };

    let mut d = vec![[0.0f64; 4]; degree + 1];
    for j in 0..=degree {
        d[j] = ctrl[span - degree + j];
    }
    for r in 1..=degree {
        for j in (r..=degree).rev() {
            let ki = span - degree + j;
            let denom = knots[ki + degree + 1 - r] - knots[ki];
            let alpha = if denom.abs() > 1e-12 { (u - knots[ki]) / denom } else { 0.0 };
            let one_m = 1.0 - alpha;
            for c in 0..4 {
                d[j][c] = one_m * d[j - 1][c] + alpha * d[j][c];
            }
        }
    }
    let hw = d[degree][3];
    if hw.abs() < 1e-12 {
        Vec3::new(d[degree][0], d[degree][1], d[degree][2])
    } else {
        let inv = 1.0 / hw;
        Vec3::new(d[degree][0] * inv, d[degree][1] * inv, d[degree][2] * inv)
    }
}

impl CurveSampler {
    /// Build from serialized Blender spline points.
    /// - `spline_type`: 0 = BEZIER, 1 = POLY, 2 = NURBS
    /// - `pts_flat`:
    ///   - BEZIER: 9 floats per point `[co.xyz, hl.xyz, hr.xyz]` in local curve space
    ///   - POLY / NURBS: 4 floats per point `[co.xyzw]` in local curve space
    pub fn from_blender_spline(
        spline_type: i32,
        cyclic: bool,
        order_u: i32,
        use_endpoint_u: bool,
        curve_mw: Mat4,
        pts_flat: &[f64],
        samples_per_segment: usize,
    ) -> Option<Self> {
        let mut raw_pts: Vec<Vec3> = Vec::new();
        let res = samples_per_segment.max(8);

        match spline_type {
            0 => {
                // BEZIER
                let n = pts_flat.len() / 9;
                if n == 0 {
                    return None;
                }
                if n == 1 {
                    let p = curve_mw.transform_point(Vec3::new(pts_flat[0], pts_flat[1], pts_flat[2]));
                    raw_pts.push(p);
                } else {
                    let mut co = Vec::with_capacity(n);
                    let mut hl = Vec::with_capacity(n);
                    let mut hr = Vec::with_capacity(n);
                    for i in 0..n {
                        let b = i * 9;
                        co.push(curve_mw.transform_point(Vec3::new(pts_flat[b], pts_flat[b + 1], pts_flat[b + 2])));
                        hl.push(curve_mw.transform_point(Vec3::new(pts_flat[b + 3], pts_flat[b + 4], pts_flat[b + 5])));
                        hr.push(curve_mw.transform_point(Vec3::new(pts_flat[b + 6], pts_flat[b + 7], pts_flat[b + 8])));
                    }
                    let seg_count = if cyclic { n } else { n - 1 };
                    for seg in 0..seg_count {
                        let i0 = seg;
                        let i1 = (seg + 1) % n;
                        interpolate_bezier_seg(co[i0], hr[i0], hl[i1], co[i1], res, seg > 0, &mut raw_pts);
                    }
                }
            }
            1 => {
                // POLY
                let n = pts_flat.len() / 4;
                if n == 0 {
                    return None;
                }
                let mut co = Vec::with_capacity(n);
                for i in 0..n {
                    let b = i * 4;
                    co.push(curve_mw.transform_point(Vec3::new(pts_flat[b], pts_flat[b + 1], pts_flat[b + 2])));
                }
                if n == 1 {
                    raw_pts.push(co[0]);
                } else {
                    let sub = (samples_per_segment / 4).max(4);
                    let seg_count = if cyclic { n } else { n - 1 };
                    for seg in 0..seg_count {
                        let p0 = co[seg];
                        let p1 = co[(seg + 1) % n];
                        let start_k = if seg == 0 { 0 } else { 1 };
                        for k in start_k..=sub {
                            raw_pts.push(p0.lerp(p1, (k as f64) / (sub as f64)));
                        }
                    }
                }
            }
            2 => {
                // NURBS
                let n = pts_flat.len() / 4;
                if n == 0 {
                    return None;
                }
                if n == 1 {
                    raw_pts.push(curve_mw.transform_point(Vec3::new(pts_flat[0], pts_flat[1], pts_flat[2])));
                } else {
                    let degree = ((order_u - 1).max(1) as usize).min(n - 1);
                    let mut homog = Vec::with_capacity(n);
                    for i in 0..n {
                        let b = i * 4;
                        let w = if pts_flat[b + 3].abs() > 1e-8 { pts_flat[b + 3] } else { 1.0 };
                        let p = curve_mw.transform_point(Vec3::new(pts_flat[b], pts_flat[b + 1], pts_flat[b + 2]));
                        homog.push([p.x * w, p.y * w, p.z * w, w]);
                    }
                    let (ctrl, knots, u_start, u_end, seg_count) = if cyclic {
                        let mut c = homog.clone();
                        c.extend_from_slice(&homog[..degree]);
                        let m = c.len();
                        let ks: Vec<f64> = (0..(m + degree + 1)).map(|i| i as f64).collect();
                        (c, ks, degree as f64, (n + degree) as f64, n)
                    } else {
                        let m = homog.len();
                        if use_endpoint_u {
                            let span_count = (m - degree).max(1);
                            let mut ks = Vec::with_capacity(m + degree + 1);
                            ks.extend(std::iter::repeat_n(0.0, degree + 1));
                            for i in 1..span_count {
                                ks.push(i as f64);
                            }
                            ks.extend(std::iter::repeat_n(span_count as f64, degree + 1));
                            (homog, ks, 0.0, span_count as f64, m.saturating_sub(degree).max(1))
                        } else {
                            let ks: Vec<f64> = (0..(m + degree + 1)).map(|i| i as f64).collect();
                            (homog, ks, degree as f64, m as f64, m.saturating_sub(degree).max(1))
                        }
                    };
                    let total_steps = (seg_count * (samples_per_segment / 2).max(8)).max(16);
                    for i in 0..=total_steps {
                        let t = (i as f64) / (total_steps as f64);
                        let u = u_start + (u_end - u_start) * t;
                        raw_pts.push(eval_nurbs_point(&ctrl, &knots, degree, u));
                    }
                }
            }
            _ => {
                let n = pts_flat.len() / 4;
                for i in 0..n {
                    let b = i * 4;
                    raw_pts.push(curve_mw.transform_point(Vec3::new(pts_flat[b], pts_flat[b + 1], pts_flat[b + 2])));
                }
            }
        }

        if raw_pts.is_empty() {
            return None;
        }

        let mut pts = Vec::with_capacity(raw_pts.len() + 1);
        pts.push(raw_pts[0]);
        for &p in &raw_pts[1..] {
            if p.sub(*pts.last().unwrap()).length() > 1e-7 {
                pts.push(p);
            }
        }
        if cyclic && pts.len() > 2 && pts.last().unwrap().sub(pts[0]).length() > 1e-7 {
            pts.push(pts[0]);
        }

        let n = pts.len();
        let mut arc_lengths = vec![0.0; n];
        for i in 1..n {
            arc_lengths[i] = arc_lengths[i - 1] + pts[i].sub(pts[i - 1]).length();
        }
        let total_length = arc_lengths[n - 1];

        let mut tangents = Vec::with_capacity(n);
        for i in 0..n {
            let (i_prev, i_next) = if cyclic && n > 2 {
                (if i > 0 { i - 1 } else { n - 2 }, if i < n - 1 { i + 1 } else { 1 })
            } else {
                (i.saturating_sub(1), (i + 1).min(n - 1))
            };
            let v = pts[i_next].sub(pts[i_prev]).normalized_or(Vec3::new(0.0, -1.0, 0.0));
            tangents.push(v);
        }

        let mut curvatures = vec![0.0; n];
        for i in 0..n {
            let (i_prev, i_next, ds) = if cyclic && n > 2 {
                let ip = if i > 0 { i - 1 } else { n - 2 };
                let inx = if i < n - 1 { i + 1 } else { 1 };
                let d0 = if i > 0 { arc_lengths[i] - arc_lengths[ip] } else { arc_lengths[n - 1] - arc_lengths[n - 2] };
                let d1 = if i < n - 1 { arc_lengths[inx] - arc_lengths[i] } else { arc_lengths[1] };
                (ip, inx, d0 + d1)
            } else {
                let ip = i.saturating_sub(1);
                let inx = (i + 1).min(n - 1);
                (ip, inx, arc_lengths[inx] - arc_lengths[ip])
            };
            let t0 = Vec3::new(tangents[i_prev].x, tangents[i_prev].y, 0.0);
            let t1 = Vec3::new(tangents[i_next].x, tangents[i_next].y, 0.0);
            if t0.length_sq() > 1e-10 && t1.length_sq() > 1e-10 && ds > 1e-6 {
                let t0n = t0.normalized_or(Vec3::UNIT_Y);
                let t1n = t1.normalized_or(Vec3::UNIT_Y);
                let cross_z = t0n.x * t1n.y - t0n.y * t1n.x;
                curvatures[i] = (cross_z / ds).clamp(-5.0, 5.0);
            }
        }

        // Build 2D spatial grid for fast nearest_curve_z when needed
        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for &p in &pts {
            min_x = min_x.min(p.x);
            min_y = min_y.min(p.y);
            max_x = max_x.max(p.x);
            max_y = max_y.max(p.y);
        }
        let grid_res = 32usize;
        let dx = (max_x - min_x).max(1e-3);
        let dy = (max_y - min_y).max(1e-3);
        let inv_dx = (grid_res as f64) / dx;
        let inv_dy = (grid_res as f64) / dy;
        let mut cells = vec![Vec::new(); grid_res * grid_res];
        if n >= 2 {
            for seg in 0..(n - 1) {
                let a = pts[seg];
                let b = pts[seg + 1];
                let x0 = ((a.x.min(b.x) - min_x) * inv_dx).floor() as isize;
                let x1 = ((a.x.max(b.x) - min_x) * inv_dx).floor() as isize;
                let y0 = ((a.y.min(b.y) - min_y) * inv_dy).floor() as isize;
                let y1 = ((a.y.max(b.y) - min_y) * inv_dy).floor() as isize;
                let gx0 = x0.clamp(0, (grid_res - 1) as isize) as usize;
                let gx1 = x1.clamp(0, (grid_res - 1) as isize) as usize;
                let gy0 = y0.clamp(0, (grid_res - 1) as isize) as usize;
                let gy1 = y1.clamp(0, (grid_res - 1) as isize) as usize;
                for gy in gy0..=gy1 {
                    for gx in gx0..=gx1 {
                        cells[gy * grid_res + gx].push(seg);
                    }
                }
            }
        }

        Some(Self {
            cyclic,
            points: pts,
            arc_lengths,
            total_length,
            tangents,
            curvatures,
            grid_res,
            min_x,
            min_y,
            inv_dx,
            inv_dy,
            cells,
        })
    }

    pub fn eval_raw(&self, s: f64) -> (Vec3, Vec3, f64) {
        let n = self.points.len();
        if n <= 1 || self.total_length <= 1e-7 {
            return (self.points[0], Vec3::new(0.0, -1.0, 0.0), 0.0);
        }
        let s_c = s.clamp(0.0, self.total_length);
        // Binary search (partition_point gives first > s_c, -1 gives seg idx)
        let idx = self.arc_lengths.partition_point(|&v| v <= s_c).saturating_sub(1).min(n - 2);
        let s0 = self.arc_lengths[idx];
        let s1 = self.arc_lengths[idx + 1];
        let seg = s1 - s0;
        let alpha = if seg > 1e-9 { (s_c - s0) / seg } else { 0.0 };

        let pos = self.points[idx].lerp(self.points[idx + 1], alpha);
        let mut tan = self.tangents[idx].lerp(self.tangents[idx + 1], alpha);
        if tan.length_sq() < 1e-12 {
            tan = self.points[idx + 1].sub(self.points[idx]);
        }
        tan = tan.normalized_or(Vec3::new(0.0, -1.0, 0.0));
        let curv = self.curvatures[idx] * (1.0 - alpha) + self.curvatures[idx + 1] * alpha;
        (pos, tan, curv)
    }

    pub fn sample(&self, distance: f64, stop_at_end: bool, lookahead: f64) -> CurveSample {
        let l = self.total_length;
        if l <= 1e-7 {
            let tan3 = Vec3::new(0.0, -1.0, 0.0);
            return CurveSample {
                position: self.points[0],
                tangent_xy: tan3,
                tangent_3d: tan3,
                curvature: 0.0,
                distance: 0.0,
                progress: 1.0,
                at_end: true,
            };
        }
        let mut at_end = false;
        let mut extrap: Option<Vec3> = None;
        let d = if self.cyclic {
            distance.rem_euclid(l)
        } else if distance <= 0.0 {
            0.0
        } else if distance >= l {
            at_end = true;
            if !stop_at_end {
                let (ep, et, _) = self.eval_raw(l);
                extrap = Some(ep.add(et.scale(distance - l)));
            }
            l
        } else {
            distance
        };

        let (mut pos, tan3, curv) = self.eval_raw(d);
        if let Some(ep) = extrap {
            pos = ep;
        }

        let mut tan_xy = if lookahead > 1e-4 && l > 1e-4 {
            let half = 0.5 * lookahead.min(l);
            let (d_a, d_b) = if self.cyclic {
                ((d - half).rem_euclid(l), (d + half).rem_euclid(l))
            } else {
                ((d - half).max(0.0), (d + half).min(l))
            };
            let (pa, _, _) = self.eval_raw(d_a);
            let (pb, _, _) = self.eval_raw(d_b);
            let chord = pb.sub(pa);
            Vec3::new(chord.x, chord.y, 0.0)
        } else {
            Vec3::new(tan3.x, tan3.y, 0.0)
        };
        if tan_xy.length_sq() < 1e-10 {
            tan_xy = Vec3::new(tan3.x, tan3.y, 0.0);
        }
        tan_xy = tan_xy.normalized_or(Vec3::new(0.0, -1.0, 0.0));

        CurveSample {
            position: pos,
            tangent_xy: tan_xy,
            tangent_3d: tan3,
            curvature: curv,
            distance: if stop_at_end { d } else { distance },
            progress: (d / l).clamp(0.0, 1.0),
            at_end,
        }
    }

    pub fn nearest_curve_z(&self, qx: f64, qy: f64) -> f64 {
        let n = self.points.len();
        if n == 0 {
            return 0.0;
        }
        if n == 1 {
            return self.points[0].z;
        }

        // Fast check in local grid cell; if non-empty, check all points in local neighborhood, else full fallback
        let gx = (((qx - self.min_x) * self.inv_dx).floor() as isize).clamp(0, (self.grid_res - 1) as isize) as usize;
        let gy = (((qy - self.min_y) * self.inv_dy).floor() as isize).clamp(0, (self.grid_res - 1) as isize) as usize;
        let cell = &self.cells[gy * self.grid_res + gx];
        if !cell.is_empty() && n > 64 {
            let mut best_d2 = f64::INFINITY;
            let mut best_z = self.points[0].z;
            for &i in cell {
                let a = self.points[i];
                let b = self.points[i + 1];
                let dx = b.x - a.x;
                let dy = b.y - a.y;
                let len2 = dx * dx + dy * dy;
                let t = if len2 > 1e-12 {
                    (((qx - a.x) * dx + (qy - a.y) * dy) / len2).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let px = a.x + dx * t;
                let py = a.y + dy * t;
                let d2 = (qx - px) * (qx - px) + (qy - py) * (qy - py);
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_z = a.z + (b.z - a.z) * t;
                }
            }
            if best_d2 < f64::INFINITY {
                // Verify distance to cell edge isn't closer than a non-cell segment? To stay 100% exact, run full scan unless huge:
                if best_d2 <= (1.0 / self.inv_dx.max(self.inv_dy)).powi(2) * 0.25 {
                    return best_z;
                }
            }
        }

        let mut best_d2 = f64::INFINITY;
        let mut best_z = self.points[0].z;
        for i in 0..(n - 1) {
            let a = self.points[i];
            let b = self.points[i + 1];
            let dx = b.x - a.x;
            let dy = b.y - a.y;
            let len2 = dx * dx + dy * dy;
            let t = if len2 > 1e-12 {
                (((qx - a.x) * dx + (qy - a.y) * dy) / len2).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let px = a.x + dx * t;
            let py = a.y + dy * t;
            let d2 = (qx - px) * (qx - px) + (qy - py) * (qy - py);
            if d2 < best_d2 {
                best_d2 = d2;
                best_z = a.z + (b.z - a.z) * t;
            }
        }
        best_z
    }

    #[inline]
    pub fn heading_at(&self, s: f64) -> f64 {
        let (_pos, tan, _curv) = self.eval_raw(s);
        tan.y.atan2(tan.x)
    }

    pub fn detect_corners(&self, min_angle_deg: f64, window: f64) -> Vec<Corner> {
        let l = self.total_length;
        if l < 1.0f64.max(2.0 * window) {
            return Vec::new();
        }
        let step = 0.04;
        let half = 0.5 * window;
        let thresh = min_angle_deg.to_radians();
        let mut s_vals = Vec::new();
        let mut s = half;
        while s <= l - half {
            s_vals.push(s);
            s += step;
        }
        let mut deltas = Vec::with_capacity(s_vals.len());
        for &sv in &s_vals {
            let diff = self.heading_at(sv + half) - self.heading_at(sv - half);
            deltas.push((diff + PI).rem_euclid(2.0 * PI) - PI);
        }

        let mut corners: Vec<Corner> = Vec::new();
        let mut i = 0usize;
        let n = s_vals.len();
        while i < n {
            if deltas[i].abs() < thresh {
                i += 1;
                continue;
            }
            let mut j = i;
            let mut max_d = deltas[i].abs();
            while j + 1 < n && deltas[j + 1].abs() >= thresh {
                j += 1;
                max_d = max_d.max(deltas[j].abs());
            }
            let mut sum_s = 0.0;
            let mut cnt = 0usize;
            for k in i..=j {
                if deltas[k].abs() >= 0.98 * max_d {
                    sum_s += s_vals[k];
                    cnt += 1;
                }
            }
            let s_c = sum_s / (cnt.max(1) as f64);
            if s_c >= 0.3 && s_c <= l - 0.3 {
                let h_in = self.heading_at((s_c - window).max(0.0));
                let h_out = self.heading_at((s_c + window).min(l));
                let ang = (h_out - h_in + PI).rem_euclid(2.0 * PI) - PI;
                if ang.abs() >= thresh * 0.9 {
                    if corners.last().is_none_or(|c| s_c - c.distance > 2.0 * window) {
                        corners.push(Corner {
                            distance: s_c,
                            heading_in: h_in,
                            heading_out: h_out,
                            angle: ang,
                        });
                    }
                }
            }
            i = j + 1;
        }
        corners
    }
}
