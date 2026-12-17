// SPDX-License-Identifier: GPL-3.0-or-later
//! Ramer-Douglas-Peucker simplification for dense F-curves and 3D Viewport stroke curves.

use crate::math::Vec3;

pub fn rdp_indices_2d(xs: &[f32], ys: &[f32], tol: f64) -> Vec<u8> {
    let n = xs.len().min(ys.len());
    let mut keep = vec![0u8; n];
    if n <= 2 {
        for v in &mut keep {
            *v = 1;
        }
        return keep;
    }
    keep[0] = 1;
    keep[n - 1] = 1;
    let mut stack = Vec::with_capacity(64);
    stack.push((0usize, n - 1));
    while let Some((i0, i1)) = stack.pop() {
        if i1 <= i0 + 1 {
            continue;
        }
        let x0 = xs[i0] as f64;
        let y0 = ys[i0] as f64;
        let x1 = xs[i1] as f64;
        let y1 = ys[i1] as f64;
        let dx = x1 - x0;
        let dy = y1 - y0;
        let mut max_err = -1.0f64;
        let mut max_idx = 0usize;
        for i in (i0 + 1)..i1 {
            let xi = xs[i] as f64;
            let yi = ys[i] as f64;
            let y_lin = if dx.abs() > 1e-9 {
                y0 + dy * ((xi - x0) / dx)
            } else {
                y0
            };
            let err = (yi - y_lin).abs();
            if err > max_err {
                max_err = err;
                max_idx = i;
            }
        }
        if max_err > tol && max_idx > i0 {
            keep[max_idx] = 1;
            stack.push((i0, max_idx));
            stack.push((max_idx, i1));
        }
    }
    keep
}

pub fn smooth_and_simplify_3d(pts: &[Vec3], smooth_iters: usize, tol: f64) -> Vec<Vec3> {
    let n = pts.len();
    if n <= 2 {
        return pts.to_vec();
    }
    let mut work = pts.to_vec();
    for _ in 0..smooth_iters {
        if work.len() < 3 {
            break;
        }
        let mut nxt = Vec::with_capacity(work.len());
        nxt.push(work[0]);
        for i in 1..(work.len() - 1) {
            nxt.push(work[i - 1].scale(0.25).add(work[i].scale(0.50)).add(work[i + 1].scale(0.25)));
        }
        nxt.push(work[work.len() - 1]);
        work = nxt;
    }

    let m = work.len();
    let tol = tol.max(1e-4);
    let mut keep = vec![false; m];
    keep[0] = true;
    keep[m - 1] = true;
    let mut stack = vec![(0usize, m - 1)];
    while let Some((i0, i1)) = stack.pop() {
        if i1 <= i0 + 1 {
            continue;
        }
        let a = work[i0];
        let b = work[i1];
        let ab = b.sub(a);
        let len2 = ab.length_sq();
        let mut max_d = -1.0f64;
        let mut max_idx = 0usize;
        for (i, &p) in work.iter().enumerate().take(i1).skip(i0 + 1) {
            let d = if len2 <= 1e-12 {
                p.sub(a).length()
            } else {
                let t = (p.sub(a).dot(ab) / len2).clamp(0.0, 1.0);
                p.sub(a.add(ab.scale(t))).length()
            };
            if d > max_d {
                max_d = d;
                max_idx = i;
            }
        }
        if max_d > tol && max_idx > i0 {
            keep[max_idx] = true;
            stack.push((i0, max_idx));
            stack.push((max_idx, i1));
        }
    }
    let mut out: Vec<Vec3> = work
        .into_iter()
        .enumerate()
        .filter_map(|(i, p)| if keep[i] { Some(p) } else { None })
        .collect();
    if out.len() < 2 {
        out = vec![pts[0], pts[pts.len() - 1]];
    }
    out
}
