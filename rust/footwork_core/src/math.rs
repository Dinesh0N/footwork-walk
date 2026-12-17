// SPDX-License-Identifier: GPL-3.0-or-later
//! Exact 3D math primitives matching Blender `mathutils` (row-major 4x4 matrices, WXYZ quaternions, Euler unwrapping).

use std::f64::consts::PI;

#[derive(Clone, Copy, Debug, Default)]
pub struct Vec3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Vec3 {
    pub const ZERO: Self = Self { x: 0.0, y: 0.0, z: 0.0 };
    pub const UNIT_X: Self = Self { x: 1.0, y: 0.0, z: 0.0 };
    pub const UNIT_Y: Self = Self { x: 0.0, y: 1.0, z: 0.0 };
    pub const UNIT_Z: Self = Self { x: 0.0, y: 0.0, z: 1.0 };

    #[inline]
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }

    #[inline]
    pub fn add(self, o: Self) -> Self {
        Self::new(self.x + o.x, self.y + o.y, self.z + o.z)
    }

    #[inline]
    pub fn sub(self, o: Self) -> Self {
        Self::new(self.x - o.x, self.y - o.y, self.z - o.z)
    }

    #[inline]
    pub fn scale(self, s: f64) -> Self {
        Self::new(self.x * s, self.y * s, self.z * s)
    }

    #[inline]
    pub fn dot(self, o: Self) -> f64 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }

    #[inline]
    pub fn cross(self, o: Self) -> Self {
        Self::new(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )
    }

    #[inline]
    pub fn length_sq(self) -> f64 {
        self.dot(self)
    }

    #[inline]
    pub fn length(self) -> f64 {
        self.length_sq().sqrt()
    }

    #[inline]
    pub fn normalized_or(self, fallback: Self) -> Self {
        let l2 = self.length_sq();
        if l2 > 1e-18 {
            let inv = 1.0 / l2.sqrt();
            self.scale(inv)
        } else {
            fallback
        }
    }

    #[inline]
    pub fn lerp(self, o: Self, t: f64) -> Self {
        Self::new(
            self.x + (o.x - self.x) * t,
            self.y + (o.y - self.y) * t,
            self.z + (o.z - self.z) * t,
        )
    }

    #[inline]
    pub fn xy_dist(self, o: Self) -> f64 {
        (self.x - o.x).hypot(self.y - o.y)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Quat {
    pub w: f64,
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Default for Quat {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Quat {
    pub const IDENTITY: Self = Self { w: 1.0, x: 0.0, y: 0.0, z: 0.0 };

    #[inline]
    pub const fn new(w: f64, x: f64, y: f64, z: f64) -> Self {
        Self { w, x, y, z }
    }

    #[inline]
    pub fn dot(self, o: Self) -> f64 {
        self.w * o.w + self.x * o.x + self.y * o.y + self.z * o.z
    }

    #[inline]
    pub fn neg(self) -> Self {
        Self::new(-self.w, -self.x, -self.y, -self.z)
    }

    #[inline]
    pub fn normalized(self) -> Self {
        let d = self.dot(self);
        if d > 1e-18 {
            let inv = 1.0 / d.sqrt();
            Self::new(self.w * inv, self.x * inv, self.y * inv, self.z * inv)
        } else {
            Self::IDENTITY
        }
    }

    #[inline]
    pub fn conj(self) -> Self {
        Self::new(self.w, -self.x, -self.y, -self.z)
    }

    #[inline]
    pub fn mul(self, o: Self) -> Self {
        Self::new(
            self.w * o.w - self.x * o.x - self.y * o.y - self.z * o.z,
            self.w * o.x + self.x * o.w + self.y * o.z - self.z * o.y,
            self.w * o.y - self.x * o.z + self.y * o.w + self.z * o.x,
            self.w * o.z + self.x * o.y - self.y * o.x + self.z * o.w,
        )
    }

    #[inline]
    pub fn rotate_vec(self, v: Vec3) -> Vec3 {
        let qv = Vec3::new(self.x, self.y, self.z);
        let t = qv.cross(v).scale(2.0);
        v.add(t.scale(self.w)).add(qv.cross(t))
    }

    #[inline]
    pub fn from_axis_angle(axis: Vec3, angle: f64) -> Self {
        let a = axis.normalized_or(Vec3::UNIT_Z);
        let half = 0.5 * angle;
        let (s, c) = half.sin_cos();
        Self::new(c, a.x * s, a.y * s, a.z * s).normalized()
    }

    pub fn to_axis_angle(self) -> (Vec3, f64) {
        let q = self.normalized();
        let w = q.w.clamp(-1.0, 1.0);
        let s = (1.0 - w * w).max(0.0).sqrt();
        if s < 1e-8 {
            (Vec3::UNIT_Z, 0.0)
        } else {
            let angle = 2.0 * w.acos();
            (Vec3::new(q.x / s, q.y / s, q.z / s).normalized_or(Vec3::UNIT_Z), angle)
        }
    }

    pub fn rotation_difference(from: Vec3, to: Vec3) -> Self {
        let f = from.normalized_or(Vec3::UNIT_Z);
        let t = to.normalized_or(Vec3::UNIT_Z);
        let d = f.dot(t).clamp(-1.0, 1.0);
        if d > 0.9999999 {
            return Self::IDENTITY;
        }
        if d < -0.9999999 {
            let mut ortho = Vec3::UNIT_X.cross(f);
            if ortho.length_sq() < 1e-8 {
                ortho = Vec3::UNIT_Y.cross(f);
            }
            return Self::from_axis_angle(ortho, PI);
        }
        let c = f.cross(t);
        Self::new(1.0 + d, c.x, c.y, c.z).normalized()
    }

    #[inline]
    pub fn slerp(self, mut target: Self, alpha: f64) -> Self {
        if alpha <= 0.0 {
            return self.normalized();
        }
        if alpha >= 1.0 {
            let mut t = target.normalized();
            if self.dot(t) < 0.0 {
                t = t.neg();
            }
            return t;
        }
        let a = self.normalized();
        target = target.normalized();
        let mut dot = a.dot(target);
        if dot < 0.0 {
            target = target.neg();
            dot = -dot;
        }
        dot = dot.clamp(-1.0, 1.0);
        if dot > 0.9995 {
            return Self::new(
                a.w + (target.w - a.w) * alpha,
                a.x + (target.x - a.x) * alpha,
                a.y + (target.y - a.y) * alpha,
                a.z + (target.z - a.z) * alpha,
            )
            .normalized();
        }
        let theta_0 = dot.acos();
        let theta = theta_0 * alpha;
        let sin_theta_0 = theta_0.sin();
        let sin_theta = theta.sin();
        let s0 = (theta.cos() - dot * sin_theta / sin_theta_0).max(-1.0);
        let s1 = sin_theta / sin_theta_0;
        Self::new(
            s0 * a.w + s1 * target.w,
            s0 * a.x + s1 * target.x,
            s0 * a.y + s1 * target.y,
            s0 * a.z + s1 * target.z,
        )
        .normalized()
    }

    pub fn to_mat3(self) -> Mat3 {
        let q = self.normalized();
        let x2 = q.x + q.x;
        let y2 = q.y + q.y;
        let z2 = q.z + q.z;
        let xx = q.x * x2;
        let xy = q.x * y2;
        let xz = q.x * z2;
        let yy = q.y * y2;
        let yz = q.y * z2;
        let zz = q.z * z2;
        let wx = q.w * x2;
        let wy = q.w * y2;
        let wz = q.w * z2;
        Mat3 {
            m: [
                [1.0 - (yy + zz), xy - wz, xz + wy],
                [xy + wz, 1.0 - (xx + zz), yz - wx],
                [xz - wy, yz + wx, 1.0 - (xx + yy)],
            ],
        }
    }

    pub fn from_euler(e: [f64; 3], order: u8) -> Self {
        let qx = Self::from_axis_angle(Vec3::UNIT_X, e[0]);
        let qy = Self::from_axis_angle(Vec3::UNIT_Y, e[1]);
        let qz = Self::from_axis_angle(Vec3::UNIT_Z, e[2]);
        // Extrinsic order ABC corresponds to intrinsic (right-to-left or reverse? Blender XYZ is intrinsic Z*Y*X = qz * qy * qx)
        match order {
            0 => qz.mul(qy).mul(qx), // XYZ
            1 => qy.mul(qz).mul(qx), // XZY
            2 => qz.mul(qx).mul(qy), // YXZ
            3 => qx.mul(qz).mul(qy), // YZX
            4 => qy.mul(qx).mul(qz), // ZXY
            5 => qx.mul(qy).mul(qz), // ZYX
            _ => qz.mul(qy).mul(qx),
        }
        .normalized()
    }

    pub fn to_euler(self, order: u8, prev: Option<[f64; 3]>) -> [f64; 3] {
        self.to_mat3().to_euler(order, prev)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Mat3 {
    pub m: [[f64; 3]; 3],
}

impl Default for Mat3 {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Mat3 {
    pub const IDENTITY: Self = Self {
        m: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    };

    pub fn mul(self, o: Self) -> Self {
        let mut r = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                r[i][j] = self.m[i][0] * o.m[0][j] + self.m[i][1] * o.m[1][j] + self.m[i][2] * o.m[2][j];
            }
        }
        Self { m: r }
    }

    pub fn mul_vec(self, v: Vec3) -> Vec3 {
        Vec3::new(
            self.m[0][0] * v.x + self.m[0][1] * v.y + self.m[0][2] * v.z,
            self.m[1][0] * v.x + self.m[1][1] * v.y + self.m[1][2] * v.z,
            self.m[2][0] * v.x + self.m[2][1] * v.y + self.m[2][2] * v.z,
        )
    }

    pub fn transposed(self) -> Self {
        Self {
            m: [
                [self.m[0][0], self.m[1][0], self.m[2][0]],
                [self.m[0][1], self.m[1][1], self.m[2][1]],
                [self.m[0][2], self.m[1][2], self.m[2][2]],
            ],
        }
    }

    pub fn to_quat(self) -> Quat {
        let m = self.m;
        let tr = m[0][0] + m[1][1] + m[2][2];
        let q = if tr > 0.0 {
            let s = (tr + 1.0).sqrt() * 2.0;
            Quat::new(0.25 * s, (m[2][1] - m[1][2]) / s, (m[0][2] - m[2][0]) / s, (m[1][0] - m[0][1]) / s)
        } else if m[0][0] > m[1][1] && m[0][0] > m[2][2] {
            let s = (1.0 + m[0][0] - m[1][1] - m[2][2]).sqrt() * 2.0;
            Quat::new((m[2][1] - m[1][2]) / s, 0.25 * s, (m[0][1] + m[1][0]) / s, (m[0][2] + m[2][0]) / s)
        } else if m[1][1] > m[2][2] {
            let s = (1.0 + m[1][1] - m[0][0] - m[2][2]).sqrt() * 2.0;
            Quat::new((m[0][2] - m[2][0]) / s, (m[0][1] + m[1][0]) / s, 0.25 * s, (m[1][2] + m[2][1]) / s)
        } else {
            let s = (1.0 + m[2][2] - m[0][0] - m[1][1]).sqrt() * 2.0;
            Quat::new((m[1][0] - m[0][1]) / s, (m[0][2] + m[2][0]) / s, (m[1][2] + m[2][1]) / s, 0.25 * s)
        };
        q.normalized()
    }

    /// Extract Blender-compatible intrinsic Euler triple `(e.x, e.y, e.z)` matching `order` (`0..=5`)
    /// with optional `prev` continuity unwrapping.
    pub fn to_euler(self, order: u8, prev: Option<[f64; 3]>) -> [f64; 3] {
        // Order axis triple (i, j, k) + parity: even = (0,1,2),(1,2,0),(2,0,1); odd = (0,2,1),(1,0,2),(2,1,0)
        // Blender stores angles indexed by axis: e[0]=X, e[1]=Y, e[2]=Z regardless of order!
        let (i, j, k, parity) = match order {
            0 => (0usize, 1usize, 2usize, false), // XYZ
            1 => (0, 2, 1, true),                // XZY
            2 => (1, 0, 2, true),                // YXZ
            3 => (1, 2, 0, false),               // YZX
            4 => (2, 0, 1, false),               // ZXY
            5 => (2, 1, 0, true),                // ZYX
            _ => (0, 1, 2, false),
        };
        let m = self.m;
        let cy = m[i][i].hypot(m[j][i]);
        let mut e1 = [0.0f64; 3];
        let mut e2 = [0.0f64; 3];
        if cy > 16.0 * f64::EPSILON {
            e1[i] = m[k][j].atan2(m[k][k]);
            e1[j] = (-m[k][i]).atan2(cy);
            e1[k] = m[j][i].atan2(m[i][i]);

            e2[i] = (-m[k][j]).atan2(-m[k][k]);
            e2[j] = (-m[k][i]).atan2(-cy);
            e2[k] = (-m[j][i]).atan2(-m[i][i]);
        } else {
            e1[i] = (-m[j][k]).atan2(m[j][j]);
            e1[j] = (-m[k][i]).atan2(cy);
            e1[k] = 0.0;
            e2 = e1;
        }
        if parity {
            e1 = [-e1[0], -e1[1], -e1[2]];
            e2 = [-e2[0], -e2[1], -e2[2]];
        }
        if let Some(p) = prev {
            let wrap_near = |val: f64, ref_v: f64| -> f64 {
                let d = (val - ref_v + PI).rem_euclid(2.0 * PI) - PI;
                ref_v + d
            };
            let w1 = [wrap_near(e1[0], p[0]), wrap_near(e1[1], p[1]), wrap_near(e1[2], p[2])];
            let w2 = [wrap_near(e2[0], p[0]), wrap_near(e2[1], p[1]), wrap_near(e2[2], p[2])];
            let d1 = (w1[0] - p[0]).abs() + (w1[1] - p[1]).abs() + (w1[2] - p[2]).abs();
            let d2 = (w2[0] - p[0]).abs() + (w2[1] - p[1]).abs() + (w2[2] - p[2]).abs();
            if d2 < d1 { w2 } else { w1 }
        } else {
            e1
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Mat4 {
    /// Row-major 4x4 matrix matching numpy(blender_matrix).
    pub d: [f64; 16],
}

impl Default for Mat4 {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Mat4 {
    pub const IDENTITY: Self = Self {
        d: [
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ],
    };

    #[inline]
    pub fn from_slice(s: &[f64]) -> Self {
        let mut d = [0.0; 16];
        d.copy_from_slice(&s[..16]);
        Self { d }
    }

    #[inline]
    pub fn translation(self) -> Vec3 {
        Vec3::new(self.d[3], self.d[7], self.d[11])
    }

    #[inline]
    pub fn with_translation(mut self, t: Vec3) -> Self {
        self.d[3] = t.x;
        self.d[7] = t.y;
        self.d[11] = t.z;
        self
    }

    #[inline]
    pub fn from_translation(t: Vec3) -> Self {
        Self {
            d: [
                1.0, 0.0, 0.0, t.x,
                0.0, 1.0, 0.0, t.y,
                0.0, 0.0, 1.0, t.z,
                0.0, 0.0, 0.0, 1.0,
            ],
        }
    }

    #[inline]
    pub fn mul(self, o: Self) -> Self {
        let a = &self.d;
        let b = &o.d;
        let mut r = [0.0; 16];
        for i in 0..4 {
            let row = i * 4;
            for j in 0..4 {
                r[row + j] = a[row] * b[j]
                    + a[row + 1] * b[4 + j]
                    + a[row + 2] * b[8 + j]
                    + a[row + 3] * b[12 + j];
            }
        }
        Self { d: r }
    }

    #[inline]
    pub fn transform_point(self, p: Vec3) -> Vec3 {
        Vec3::new(
            self.d[0] * p.x + self.d[1] * p.y + self.d[2] * p.z + self.d[3],
            self.d[4] * p.x + self.d[5] * p.y + self.d[6] * p.z + self.d[7],
            self.d[8] * p.x + self.d[9] * p.y + self.d[10] * p.z + self.d[11],
        )
    }

    #[inline]
    pub fn transform_vec(self, v: Vec3) -> Vec3 {
        Vec3::new(
            self.d[0] * v.x + self.d[1] * v.y + self.d[2] * v.z,
            self.d[4] * v.x + self.d[5] * v.y + self.d[6] * v.z,
            self.d[8] * v.x + self.d[9] * v.y + self.d[10] * v.z,
        )
    }

    pub fn from_loc_rot3(loc: Vec3, r: Mat3) -> Self {
        Self {
            d: [
                r.m[0][0], r.m[0][1], r.m[0][2], loc.x,
                r.m[1][0], r.m[1][1], r.m[1][2], loc.y,
                r.m[2][0], r.m[2][1], r.m[2][2], loc.z,
                0.0, 0.0, 0.0, 1.0,
            ],
        }
    }

    pub fn from_loc_rot_scale(loc: Vec3, rot: Quat, scl: Vec3) -> Self {
        let r = rot.to_mat3().m;
        Self {
            d: [
                r[0][0] * scl.x, r[0][1] * scl.y, r[0][2] * scl.z, loc.x,
                r[1][0] * scl.x, r[1][1] * scl.y, r[1][2] * scl.z, loc.y,
                r[2][0] * scl.x, r[2][1] * scl.y, r[2][2] * scl.z, loc.z,
                0.0, 0.0, 0.0, 1.0,
            ],
        }
    }

    pub fn to_mat3(self) -> Mat3 {
        Mat3 {
            m: [
                [self.d[0], self.d[1], self.d[2]],
                [self.d[4], self.d[5], self.d[6]],
                [self.d[8], self.d[9], self.d[10]],
            ],
        }
    }

    pub fn decompose(self) -> (Vec3, Quat, Vec3) {
        let loc = self.translation();
        let c0 = Vec3::new(self.d[0], self.d[4], self.d[8]);
        let c1 = Vec3::new(self.d[1], self.d[5], self.d[9]);
        let c2 = Vec3::new(self.d[2], self.d[6], self.d[10]);
        let mut sx = c0.length();
        let sy = c1.length();
        let sz = c2.length();
        let r_raw = self.to_mat3();
        let det3 = r_raw.m[0][0] * (r_raw.m[1][1] * r_raw.m[2][2] - r_raw.m[1][2] * r_raw.m[2][1])
            - r_raw.m[0][1] * (r_raw.m[1][0] * r_raw.m[2][2] - r_raw.m[1][2] * r_raw.m[2][0])
            + r_raw.m[0][2] * (r_raw.m[1][0] * r_raw.m[2][1] - r_raw.m[1][1] * r_raw.m[2][0]);
        if det3 < 0.0 {
            sx = -sx;
        }
        let u0 = if sx.abs() > 1e-12 { c0.scale(1.0 / sx) } else { Vec3::UNIT_X };
        let u1 = if sy.abs() > 1e-12 { c1.scale(1.0 / sy) } else { Vec3::UNIT_Y };
        let u2 = if sz.abs() > 1e-12 { c2.scale(1.0 / sz) } else { Vec3::UNIT_Z };
        let rot3 = Mat3 {
            m: [
                [u0.x, u1.x, u2.x],
                [u0.y, u1.y, u2.y],
                [u0.z, u1.z, u2.z],
            ],
        };
        (loc, rot3.to_quat(), Vec3::new(sx, sy, sz))
    }

    pub fn inverse(self) -> Self {
        let m = &self.d;
        let mut inv = [0.0f64; 16];
        inv[0] = m[5] * m[10] * m[15] - m[5] * m[11] * m[14] - m[9] * m[6] * m[15]
            + m[9] * m[7] * m[14] + m[13] * m[6] * m[11] - m[13] * m[7] * m[10];
        inv[4] = -m[4] * m[10] * m[15] + m[4] * m[11] * m[14] + m[8] * m[6] * m[15]
            - m[8] * m[7] * m[14] - m[12] * m[6] * m[11] + m[12] * m[7] * m[10];
        inv[8] = m[4] * m[9] * m[15] - m[4] * m[11] * m[13] - m[8] * m[5] * m[15]
            + m[8] * m[7] * m[13] + m[12] * m[5] * m[11] - m[12] * m[7] * m[9];
        inv[12] = -m[4] * m[9] * m[14] + m[4] * m[10] * m[13] + m[8] * m[5] * m[14]
            - m[8] * m[6] * m[13] - m[12] * m[5] * m[10] + m[12] * m[6] * m[9];
        inv[1] = -m[1] * m[10] * m[15] + m[1] * m[11] * m[14] + m[9] * m[2] * m[15]
            - m[9] * m[3] * m[14] - m[13] * m[2] * m[11] + m[13] * m[3] * m[10];
        inv[5] = m[0] * m[10] * m[15] - m[0] * m[11] * m[14] - m[8] * m[2] * m[15]
            + m[8] * m[3] * m[14] + m[12] * m[2] * m[11] - m[12] * m[3] * m[10];
        inv[9] = -m[0] * m[9] * m[15] + m[0] * m[11] * m[13] + m[8] * m[1] * m[15]
            - m[8] * m[3] * m[13] - m[12] * m[1] * m[11] + m[12] * m[3] * m[9];
        inv[13] = m[0] * m[9] * m[14] - m[0] * m[10] * m[13] - m[8] * m[1] * m[14]
            + m[8] * m[2] * m[13] + m[12] * m[1] * m[10] - m[12] * m[2] * m[9];
        inv[2] = m[1] * m[6] * m[15] - m[1] * m[7] * m[14] - m[5] * m[2] * m[15]
            + m[5] * m[3] * m[14] + m[13] * m[2] * m[7] - m[13] * m[3] * m[6];
        inv[6] = -m[0] * m[6] * m[15] + m[0] * m[7] * m[14] + m[4] * m[2] * m[15]
            - m[4] * m[3] * m[14] - m[12] * m[2] * m[7] + m[12] * m[3] * m[6];
        inv[10] = m[0] * m[5] * m[15] - m[0] * m[7] * m[13] - m[4] * m[1] * m[15]
            + m[4] * m[3] * m[13] + m[12] * m[1] * m[7] - m[12] * m[3] * m[5];
        inv[14] = -m[0] * m[5] * m[14] + m[0] * m[6] * m[13] + m[4] * m[1] * m[14]
            - m[4] * m[2] * m[13] - m[12] * m[1] * m[6] + m[12] * m[2] * m[5];
        inv[3] = -m[1] * m[6] * m[11] + m[1] * m[7] * m[10] + m[5] * m[2] * m[11]
            - m[5] * m[3] * m[10] - m[9] * m[2] * m[7] + m[9] * m[3] * m[6];
        inv[7] = m[0] * m[6] * m[11] - m[0] * m[7] * m[10] - m[4] * m[2] * m[11]
            + m[4] * m[3] * m[10] + m[8] * m[2] * m[7] - m[8] * m[3] * m[6];
        inv[11] = -m[0] * m[5] * m[11] + m[0] * m[7] * m[9] + m[4] * m[1] * m[11]
            - m[4] * m[3] * m[9] - m[8] * m[1] * m[7] + m[8] * m[3] * m[5];
        inv[15] = m[0] * m[5] * m[10] - m[0] * m[6] * m[9] - m[4] * m[1] * m[10]
            + m[4] * m[2] * m[9] + m[8] * m[1] * m[6] - m[8] * m[2] * m[5];

        let det = m[0] * inv[0] + m[1] * inv[4] + m[2] * inv[8] + m[3] * inv[12];
        if det.abs() < 1e-18 {
            return Self::IDENTITY;
        }
        let inv_det = 1.0 / det;
        for v in &mut inv {
            *v *= inv_det;
        }
        Self { d: inv }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Transform {
    pub loc: Vec3,
    pub rot: Quat,
    pub scl: Vec3,
}

impl Transform {
    #[inline]
    pub fn from_mat4(m: Mat4) -> Self {
        let (loc, rot, scl) = m.decompose();
        Self { loc, rot, scl }
    }

    #[inline]
    pub fn to_mat4(self) -> Mat4 {
        Mat4::from_loc_rot_scale(self.loc, self.rot, self.scl)
    }

    #[inline]
    pub fn interpolate(self, o: Self, alpha: f64) -> Self {
        if alpha <= 0.0 {
            return self;
        }
        if alpha >= 1.0 {
            return o;
        }
        Self {
            loc: self.loc.lerp(o.loc, alpha),
            rot: self.rot.slerp(o.rot, alpha),
            scl: self.scl.lerp(o.scl, alpha),
        }
    }
}

#[inline]
pub fn interpolate_matrix(m0: Mat4, m1: Mat4, alpha: f64) -> Mat4 {
    if alpha <= 0.0 {
        return m0;
    }
    if alpha >= 1.0 {
        return m1;
    }
    Transform::from_mat4(m0).interpolate(Transform::from_mat4(m1), alpha).to_mat4()
}

#[inline]
pub fn quintic_ease(s: f64) -> f64 {
    let s = s.clamp(0.0, 1.0);
    s * s * s * (10.0 + s * (-15.0 + 6.0 * s))
}

#[inline]
pub fn smoothstep(s: f64) -> f64 {
    let s = s.clamp(0.0, 1.0);
    s * s * (3.0 - 2.0 * s)
}

#[inline]
pub fn make_character_frame(origin: Vec3, fwd_xy: Vec3, bank_rad: f64, slope_pitch_rad: f64) -> Mat4 {
    let mut fwd = Vec3::new(fwd_xy.x, fwd_xy.y, 0.0);
    fwd = fwd.normalized_or(Vec3::new(0.0, -1.0, 0.0));
    let mut up = Vec3::UNIT_Z;
    let mut right = fwd.cross(up).normalized_or(Vec3::new(-1.0, 0.0, 0.0));

    if slope_pitch_rad.abs() > 1e-6 {
        let q_p = Quat::from_axis_angle(right, slope_pitch_rad);
        fwd = q_p.rotate_vec(fwd).normalized_or(fwd);
        up = q_p.rotate_vec(up).normalized_or(up);
    }
    if bank_rad.abs() > 1e-6 {
        let q_b = Quat::from_axis_angle(fwd, bank_rad);
        right = q_b.rotate_vec(right).normalized_or(right);
        up = q_b.rotate_vec(up).normalized_or(up);
    }
    Mat4 {
        d: [
            right.x, fwd.x, up.x, origin.x,
            right.y, fwd.y, up.y, origin.y,
            right.z, fwd.z, up.z, origin.z,
            0.0, 0.0, 0.0, 1.0,
        ],
    }
}

#[inline]
pub fn align_quat_up(q_base: Quat, new_up: Vec3, weight: f64) -> Quat {
    if weight <= 1e-4 {
        return q_base;
    }
    let n_up = new_up.normalized_or(Vec3::UNIT_Z);
    if Vec3::UNIT_Z.dot(n_up) > 0.9999 {
        return q_base;
    }
    let tilt = Quat::rotation_difference(Vec3::UNIT_Z, n_up);
    let full = tilt.mul(q_base).normalized();
    if weight >= 0.9999 {
        full
    } else {
        q_base.slerp(full, weight)
    }
}
