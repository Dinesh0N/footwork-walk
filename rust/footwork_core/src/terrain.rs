// SPDX-License-Identifier: GPL-3.0-or-later
//! Accelerated 2D XY terrain grid raycaster (exact match to Blender vertical ground raycasts).

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use crate::math::Vec3;

#[derive(Clone, Copy)]
struct Tri2D {
    ax: f64,
    ay: f64,
    az: f64,
    abx: f64,
    aby: f64,
    abz: f64,
    acx: f64,
    acy: f64,
    acz: f64,
    inv_denom: f64,
    normal_up: Vec3,
    min_x: f64,
    max_x: f64,
    min_y: f64,
    max_y: f64,
}

pub struct TerrainGrid {
    tris: Vec<Tri2D>,
    nx: usize,
    ny: usize,
    min_x: f64,
    min_y: f64,
    inv_dx: f64,
    inv_dy: f64,
    cells: Vec<Vec<u32>>,
}

impl TerrainGrid {
    pub fn build(verts: &[f64], tri_indices: &[i32]) -> Option<Self> {
        let n_verts = verts.len() / 3;
        let n_tris = tri_indices.len() / 3;
        if n_verts == 0 || n_tris == 0 {
            return None;
        }

        let mut g_min_x = f64::INFINITY;
        let mut g_min_y = f64::INFINITY;
        let mut g_max_x = f64::NEG_INFINITY;
        let mut g_max_y = f64::NEG_INFINITY;
        let mut tris = Vec::with_capacity(n_tris);

        for t in 0..n_tris {
            let b = t * 3;
            let ia = tri_indices[b] as usize;
            let ib = tri_indices[b + 1] as usize;
            let ic = tri_indices[b + 2] as usize;
            if ia >= n_verts || ib >= n_verts || ic >= n_verts {
                continue;
            }
            let va = Vec3::new(verts[ia * 3], verts[ia * 3 + 1], verts[ia * 3 + 2]);
            let vb = Vec3::new(verts[ib * 3], verts[ib * 3 + 1], verts[ib * 3 + 2]);
            let vc = Vec3::new(verts[ic * 3], verts[ic * 3 + 1], verts[ic * 3 + 2]);

            let ab = vb.sub(va);
            let ac = vc.sub(va);
            let denom = ab.x * ac.y - ab.y * ac.x;
            if denom.abs() <= 1e-12 {
                continue; // vertical wall / degenerate in XY
            }
            let mut nrm = ab.cross(ac).normalized_or(Vec3::UNIT_Z);
            if nrm.z < 0.0 {
                nrm = Vec3::new(-nrm.x, -nrm.y, -nrm.z);
            }
            if nrm.z <= 1e-6 {
                continue;
            }
            let t_min_x = va.x.min(vb.x).min(vc.x);
            let t_max_x = va.x.max(vb.x).max(vc.x);
            let t_min_y = va.y.min(vb.y).min(vc.y);
            let t_max_y = va.y.max(vb.y).max(vc.y);
            g_min_x = g_min_x.min(t_min_x);
            g_max_x = g_max_x.max(t_max_x);
            g_min_y = g_min_y.min(t_min_y);
            g_max_y = g_max_y.max(t_max_y);

            tris.push(Tri2D {
                ax: va.x,
                ay: va.y,
                az: va.z,
                abx: ab.x,
                aby: ab.y,
                abz: ab.z,
                acx: ac.x,
                acy: ac.y,
                acz: ac.z,
                inv_denom: 1.0 / denom,
                normal_up: nrm,
                min_x: t_min_x,
                max_x: t_max_x,
                min_y: t_min_y,
                max_y: t_max_y,
            });
        }

        if tris.is_empty() {
            return None;
        }
        let side = ((tris.len() as f64).sqrt().ceil() as usize).clamp(4, 128);
        let nx = side;
        let ny = side;
        let dx = (g_max_x - g_min_x).max(1e-4);
        let dy = (g_max_y - g_min_y).max(1e-4);
        let inv_dx = (nx as f64) / dx;
        let inv_dy = (ny as f64) / dy;

        let mut cells = vec![Vec::new(); nx * ny];
        for (ti, tri) in tris.iter().enumerate() {
            let gx0 = (((tri.min_x - g_min_x) * inv_dx).floor() as isize).clamp(0, (nx - 1) as isize) as usize;
            let gx1 = (((tri.max_x - g_min_x) * inv_dx).floor() as isize).clamp(0, (nx - 1) as isize) as usize;
            let gy0 = (((tri.min_y - g_min_y) * inv_dy).floor() as isize).clamp(0, (ny - 1) as isize) as usize;
            let gy1 = (((tri.max_y - g_min_y) * inv_dy).floor() as isize).clamp(0, (ny - 1) as isize) as usize;
            for gy in gy0..=gy1 {
                for gx in gx0..=gx1 {
                    cells[gy * nx + gx].push(ti as u32);
                }
            }
        }

        Some(Self {
            tris,
            nx,
            ny,
            min_x: g_min_x,
            min_y: g_min_y,
            inv_dx,
            inv_dy,
            cells,
        })
    }

    #[inline]
    pub fn raycast_down(&self, x: f64, y: f64, z_ref: f64) -> Option<(f64, Vec3)> {
        let fx = (x - self.min_x) * self.inv_dx;
        let fy = (y - self.min_y) * self.inv_dy;
        if fx < -1e-4 || fy < -1e-4 || fx > (self.nx as f64) + 1e-4 || fy > (self.ny as f64) + 1e-4 {
            return None;
        }
        let gx = (fx.floor() as isize).clamp(0, (self.nx - 1) as isize) as usize;
        let gy = (fy.floor() as isize).clamp(0, (self.ny - 1) as isize) as usize;
        let cell = &self.cells[gy * self.nx + gx];
        if cell.is_empty() {
            return None;
        }

        let z_top = z_ref + 10.0;
        let z_bot = z_ref - 40.0;
        let mut best_z = f64::NEG_INFINITY;
        let mut best_n = Vec3::UNIT_Z;
        let mut hit_any = false;

        for &ti in cell {
            let t = &self.tris[ti as usize];
            if x < t.min_x - 1e-5 || x > t.max_x + 1e-5 || y < t.min_y - 1e-5 || y > t.max_y + 1e-5 {
                continue;
            }
            let px = x - t.ax;
            let py = y - t.ay;
            let u = (px * t.acy - py * t.acx) * t.inv_denom;
            if u < -1e-6 || u > 1.0 + 1e-6 {
                continue;
            }
            let v = (t.abx * py - t.aby * px) * t.inv_denom;
            if v < -1e-6 || u + v > 1.0 + 1e-6 {
                continue;
            }
            let z = t.az + u * t.abz + v * t.acz;
            if z <= z_top && z >= z_bot && z > best_z {
                best_z = z;
                best_n = t.normal_up;
                hit_any = true;
            }
        }
        if hit_any {
            Some((best_z, best_n))
        } else {
            None
        }
    }
}

fn terrain_cache() -> &'static Mutex<HashMap<u64, Arc<TerrainGrid>>> {
    static CACHE: OnceLock<Mutex<HashMap<u64, Arc<TerrainGrid>>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

pub fn cache_contains(key: u64) -> bool {
    if key == 0 {
        return false;
    }
    terrain_cache().lock().map(|g| g.contains_key(&key)).unwrap_or(false)
}

pub fn cache_put(key: u64, verts: &[f64], tris: &[i32]) -> bool {
    if key == 0 {
        return false;
    }
    if let Some(grid) = TerrainGrid::build(verts, tris) {
        if let Ok(mut map) = terrain_cache().lock() {
            // Keep cache bounded cleanly
            if map.len() > 64 {
                map.clear();
            }
            map.insert(key, Arc::new(grid));
            return true;
        }
    }
    false
}

pub fn cache_get(key: u64) -> Option<Arc<TerrainGrid>> {
    if key == 0 {
        return None;
    }
    terrain_cache().lock().ok()?.get(&key).cloned()
}

pub fn cache_clear() {
    if let Ok(mut map) = terrain_cache().lock() {
        map.clear();
    }
}
