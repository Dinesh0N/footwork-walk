# SPDX-License-Identifier: GPL-3.0-or-later
"""ctypes bridge to the compiled ``footwork_core`` Rust native engine."""

from __future__ import annotations

import ctypes
import hashlib
import platform
import sys
from ctypes import (
    CDLL,
    POINTER,
    Structure,
    c_double,
    c_float,
    c_int32,
    c_uint8,
    c_uint32,
    c_uint64,
)
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np


EXPECTED_ABI_VERSION = 200

ROT_MODE_TO_CODE: dict[str, int] = {
    "XYZ": 0,
    "XZY": 1,
    "YXZ": 2,
    "YZX": 3,
    "ZXY": 4,
    "ZYX": 5,
    "QUATERNION": 6,
    "AXIS_ANGLE": 7,
}

SPLINE_TYPE_TO_CODE: dict[str, int] = {
    "BEZIER": 0,
    "POLY": 1,
    "NURBS": 2,
}


class FootstepOverlayC(Structure):
    _fields_ = [
        ("pos", c_double * 3),
        ("fwd", c_double * 3),
        ("foot_idx", c_int32),
        ("frame_start", c_int32),
        ("frame_end", c_int32),
    ]


class MarkerOverlayC(Structure):
    _fields_ = [
        ("pos", c_double * 3),
        ("fwd", c_double * 3),
        ("marker_type", c_int32),
    ]


_LIB: Optional[CDLL] = None
_LOAD_ATTEMPTED: bool = False
_LIB_PATH: Optional[Path] = None

# Deterministic monotonic uint32 IDs so unsolved F-curves match identically across gaits.
_CHANNEL_ID_MAP: dict[tuple[str, int], int] = {}
_TERRAIN_KEY_CACHE: dict[str, tuple[tuple, int]] = {}


def _candidate_library_paths() -> list[Path]:
    bin_dir = Path(__file__).resolve().parent / "bin"
    sys_name = platform.system().lower()
    if sys_name == "windows" or sys.platform.startswith("win"):
        names = ("footwork_core.dll", "libfootwork_core.dll")
    elif sys_name == "darwin":
        names = ("libfootwork_core.dylib", "footwork_core.dylib")
    else:
        names = ("libfootwork_core.so", "footwork_core.so")
    return [bin_dir / n for n in names]


def _configure_signatures(lib: CDLL) -> None:
    lib.fw_abi_version.argtypes = []
    lib.fw_abi_version.restype = c_int32

    lib.fw_terrain_has.argtypes = [c_uint64]
    lib.fw_terrain_has.restype = c_int32

    lib.fw_terrain_put.argtypes = [
        c_uint64,
        POINTER(c_double),
        c_int32,
        POINTER(c_int32),
        c_int32,
    ]
    lib.fw_terrain_put.restype = c_int32

    lib.fw_terrain_clear.argtypes = []
    lib.fw_terrain_clear.restype = None

    lib.fw_gait_clear.argtypes = []
    lib.fw_gait_clear.restype = None

    lib.fw_gait_remove.argtypes = [c_uint64]
    lib.fw_gait_remove.restype = None

    lib.fw_gait_has.argtypes = [c_uint64]
    lib.fw_gait_has.restype = c_int32

    lib.fw_gait_analyze_and_cache.argtypes = [
        c_uint64,
        POINTER(c_double),
        POINTER(c_double),
        c_int32,
        c_int32,
        c_int32,
        c_double,
        c_double,
        c_double,
        POINTER(c_double),
        POINTER(c_double),
        c_double,
        c_int32,
        c_double,
        c_double,
        c_int32,
        c_int32,
        POINTER(c_uint32),
        POINTER(c_uint8),
        POINTER(c_double),
        POINTER(c_double),
        c_int32,
        c_int32,
        POINTER(c_uint32),
        POINTER(c_uint8),
        POINTER(c_double),
        POINTER(c_double),
        POINTER(c_double),
    ]
    lib.fw_gait_analyze_and_cache.restype = c_int32

    lib.fw_synthesize_generic_cycle.argtypes = [
        POINTER(c_double),
        POINTER(c_double),
        c_double,
        c_double,
        c_int32,
        c_double,
        c_double,
        c_double,
        c_double,
        c_double,
        c_double,
        c_int32,
        c_int32,
        c_int32,
        c_int32,
        POINTER(c_uint8),
        POINTER(c_uint8),
        POINTER(c_int32),
        POINTER(c_double),
        POINTER(c_double),
        POINTER(c_double),
        POINTER(c_double),
        POINTER(c_double),
    ]
    lib.fw_synthesize_generic_cycle.restype = c_int32

    lib.fw_synthesize_rigify_cycle.argtypes = [
        POINTER(c_double),
        POINTER(c_double),
        c_int32,
        c_int32,
        c_double,
        c_double,
        c_double,
        c_double,
        c_int32,
        c_double,
        c_double,
        c_double,
        c_double,
        c_double,
        c_double,
        c_double,
        c_double,
        c_double,
        c_double,
        c_double,
        c_double,
        c_double,
        c_double,
        c_double,
        c_int32,
        c_int32,
        POINTER(c_double),
        POINTER(c_uint8),
        POINTER(c_uint8),
        POINTER(c_double),
        POINTER(c_double),
    ]
    lib.fw_synthesize_rigify_cycle.restype = c_int32

    lib.fw_rdp_indices_2d.argtypes = [
        POINTER(c_float),
        POINTER(c_float),
        c_int32,
        c_double,
        POINTER(c_uint8),
    ]
    lib.fw_rdp_indices_2d.restype = c_int32

    lib.fw_smooth_simplify_3d.argtypes = [
        POINTER(c_double),
        c_int32,
        c_int32,
        c_double,
        POINTER(c_double),
    ]
    lib.fw_smooth_simplify_3d.restype = c_int32

    lib.fw_solve_walk.argtypes = [
        c_int32,
        c_int32,
        c_int32,
        c_int32,
        POINTER(c_double),
        POINTER(c_double),
        c_int32,
        c_int32,
        c_uint64,
        c_int32,
        POINTER(c_uint64),
        POINTER(c_double),
        c_int32,
        POINTER(c_int32),
        POINTER(c_double),
        POINTER(c_uint8),
        POINTER(c_int32),
        POINTER(c_double),
        POINTER(c_double),
        c_int32,
        POINTER(c_int32),
        POINTER(c_double),
        POINTER(c_int32),
        POINTER(c_double),
        POINTER(c_int32),
        POINTER(c_double),
        c_int32,
        POINTER(c_int32),
        POINTER(c_double),
        POINTER(c_double),
        POINTER(c_double),
        POINTER(c_double),
        c_int32,
        POINTER(c_double),
        POINTER(c_double),
        POINTER(c_double),
        POINTER(c_uint8),
        POINTER(c_int32),
        c_int32,
        POINTER(c_double),
        c_uint8,
        c_int32,
        POINTER(c_int32),
        POINTER(c_int32),
        POINTER(c_double),
        POINTER(c_int32),
        c_int32,
        POINTER(c_float),
        POINTER(c_uint8),
        POINTER(c_double),
        POINTER(c_double),
        c_int32,
        POINTER(FootstepOverlayC),
        c_int32,
        POINTER(MarkerOverlayC),
        POINTER(c_double),
    ]
    lib.fw_solve_walk.restype = c_int32


def get_lib() -> Optional[CDLL]:
    """Load the compiled Rust shared library lazily and verify ABI v200."""
    global _LIB, _LOAD_ATTEMPTED, _LIB_PATH
    if _LOAD_ATTEMPTED:
        return _LIB
    _LOAD_ATTEMPTED = True
    for candidate in _candidate_library_paths():
        if not candidate.is_file():
            continue
        try:
            lib = ctypes.CDLL(str(candidate))
            _configure_signatures(lib)
            if int(lib.fw_abi_version()) != EXPECTED_ABI_VERSION:
                continue
            _LIB = lib
            _LIB_PATH = candidate
            return _LIB
        except Exception:
            _LIB = None
    return None


def reload_library() -> bool:
    """Retry loading the native Rust library (useful after rebuilding binaries)."""
    global _LOAD_ATTEMPTED, _LIB, _LIB_PATH
    _LOAD_ATTEMPTED = False
    _LIB = None
    _LIB_PATH = None
    return get_lib() is not None


def is_available() -> bool:
    """Return True if the compiled Rust native backend is loaded and ABI-compatible."""
    return get_lib() is not None


def abi_version() -> int:
    lib = get_lib()
    return int(lib.fw_abi_version()) if lib is not None else 0


def library_path() -> Optional[Path]:
    get_lib()
    return _LIB_PATH


def clear_caches() -> None:
    """Clear Rust-side terrain and gait caches and Python channel/terrain keys."""
    _TERRAIN_KEY_CACHE.clear()
    lib = get_lib()
    if lib is not None:
        lib.fw_terrain_clear()
        lib.fw_gait_clear()


def remove_gait_cache(key: int) -> None:
    lib = get_lib()
    if lib is not None and key:
        lib.fw_gait_remove(c_uint64(key))


def has_gait_cache(key: int) -> bool:
    lib = get_lib()
    if lib is None or not key:
        return False
    return bool(lib.fw_gait_has(c_uint64(key)))


def u64_key(label: str) -> int:
    """Return deterministic non-zero unsigned 64-bit key for ``label``."""
    digest = hashlib.blake2b(label.encode("utf-8"), digest_size=8).digest()
    val = int.from_bytes(digest, "little")
    return val if val != 0 else 1


def get_channel_id(data_path: str, array_index: int) -> int:
    """Return deterministic session-unique uint32 ID for ``(data_path, array_index)``."""
    key = (data_path, int(array_index))
    cid = _CHANNEL_ID_MAP.get(key)
    if cid is None:
        cid = len(_CHANNEL_ID_MAP) + 1
        _CHANNEL_ID_MAP[key] = cid
    return cid


def _ptr_f64(arr: Optional[np.ndarray]):
    if arr is None or arr.size == 0:
        return POINTER(c_double)()
    return arr.ctypes.data_as(POINTER(c_double))


def _ptr_f32(arr: Optional[np.ndarray]):
    if arr is None or arr.size == 0:
        return POINTER(c_float)()
    return arr.ctypes.data_as(POINTER(c_float))


def _ptr_i32(arr: Optional[np.ndarray]):
    if arr is None or arr.size == 0:
        return POINTER(c_int32)()
    return arr.ctypes.data_as(POINTER(c_int32))


def _ptr_u32(arr: Optional[np.ndarray]):
    if arr is None or arr.size == 0:
        return POINTER(c_uint32)()
    return arr.ctypes.data_as(POINTER(c_uint32))


def _ptr_u8(arr: Optional[np.ndarray]):
    if arr is None or arr.size == 0:
        return POINTER(c_uint8)()
    return arr.ctypes.data_as(POINTER(c_uint8))


def _ptr_u64(arr: Optional[np.ndarray]):
    if arr is None or arr.size == 0:
        return POINTER(c_uint64)()
    return arr.ctypes.data_as(POINTER(c_uint64))


def invalidate_terrain_cache(obj_name: Optional[str] = None) -> None:
    """Drop cached terrain signature so next solve refreshes geometry from Blender."""
    if obj_name is None:
        _TERRAIN_KEY_CACHE.clear()
    else:
        _TERRAIN_KEY_CACHE.pop(obj_name, None)


def ensure_terrain_cached(
    ground_obj,
    depsgraph=None,
) -> tuple[int, tuple]:
    """Extract triangles from ``ground_obj`` (when modified) and upload to Rust spatial grid."""
    lib = get_lib()
    if lib is None or ground_obj is None:
        return 0, ()

    fast_sig: Optional[tuple] = None
    no_mods = (
        depsgraph is None
        and getattr(ground_obj, "type", "") == "MESH"
        and len(getattr(ground_obj, "modifiers", ())) == 0
        and getattr(ground_obj, "data", None) is not None
    )
    if no_mods:
        base_mesh = ground_obj.data
        nv_raw = len(base_mesh.vertices)
        np_raw = len(base_mesh.polygons)
        if nv_raw <= 0 or np_raw <= 0:
            return 0, ()
        mw_obj = ground_obj.matrix_world
        mw_sig = tuple(round(mw_obj[r][c], 5) for r in range(4) for c in range(4))
        vs = base_mesh.vertices
        v_quick = (
            (round(vs[0].co[0], 5), round(vs[0].co[1], 5), round(vs[0].co[2], 5)),
            (round(vs[nv_raw // 3].co[0], 5), round(vs[nv_raw // 3].co[1], 5), round(vs[nv_raw // 3].co[2], 5)),
            (round(vs[(2 * nv_raw) // 3].co[0], 5), round(vs[(2 * nv_raw) // 3].co[1], 5), round(vs[(2 * nv_raw) // 3].co[2], 5)),
            (round(vs[nv_raw - 1].co[0], 5), round(vs[nv_raw - 1].co[1], 5), round(vs[nv_raw - 1].co[2], 5)),
        )
        fast_sig = ("FAST", ground_obj.name, nv_raw, np_raw, mw_sig, v_quick)
        cached = _TERRAIN_KEY_CACHE.get(ground_obj.name)
        if cached is not None and cached[0] == fast_sig and lib.fw_terrain_has(c_uint64(cached[1])):
            return cached[1], fast_sig

    if depsgraph is None and not no_mods:
        try:
            import bpy

            depsgraph = bpy.context.evaluated_depsgraph_get()
        except Exception:
            depsgraph = None

    if depsgraph is not None:
        try:
            obj_eval = ground_obj.evaluated_get(depsgraph)
            mesh = obj_eval.to_mesh(preserve_all_data_layers=False, depsgraph=depsgraph)
        except Exception:
            obj_eval = ground_obj
            mesh = obj_eval.to_mesh()
    else:
        obj_eval = ground_obj
        mesh = obj_eval.to_mesh()

    if mesh is None:
        return 0, ()

    try:
        mesh.calc_loop_triangles()
        nv = len(mesh.vertices)
        nt = len(mesh.loop_triangles)
        if nv <= 0 or nt <= 0:
            return 0, ()

        mw = np.array(obj_eval.matrix_world, dtype=np.float64)
        mw_tuple = tuple(round(float(x), 5) for x in mw.ravel())

        v_local = np.empty(nv * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", v_local)
        t_idx = np.empty(nt * 3, dtype=np.int32)
        mesh.loop_triangles.foreach_get("vertices", t_idx)

        # Include fast vertex digest so mesh edits or modifier changes always invalidate.
        step = max(1, (nv * 3) // 96)
        v_digest = hashlib.blake2b(v_local[::step].tobytes(), digest_size=8).digest()
        sig = fast_sig if fast_sig is not None else (ground_obj.name, nv, nt, mw_tuple, v_digest)

        cached = _TERRAIN_KEY_CACHE.get(ground_obj.name)
        if cached is not None and cached[0] == sig and lib.fw_terrain_has(c_uint64(cached[1])):
            return cached[1], sig

        v3 = v_local.reshape((nv, 3)).astype(np.float64)
        verts_w = np.ascontiguousarray(v3 @ mw[:3, :3].T + mw[:3, 3], dtype=np.float64)
        tris_c = np.ascontiguousarray(t_idx, dtype=np.int32)

        key = u64_key(f"TERRAIN::{ground_obj.name}::{nv}::{nt}::{v_digest.hex()}::{hash(mw_tuple)}")
        ok = lib.fw_terrain_put(
            c_uint64(key),
            _ptr_f64(verts_w),
            c_int32(nv),
            _ptr_i32(tris_c),
            c_int32(nt),
        )
        if ok:
            _TERRAIN_KEY_CACHE[ground_obj.name] = (sig, key)
            return key, sig
        return 0, sig
    finally:
        try:
            obj_eval.to_mesh_clear()
        except Exception:
            pass


def serialize_curve_spline(
    curve_obj,
    samples_per_segment: int = 64,
) -> Optional[tuple[int, int, int, int, np.ndarray, np.ndarray, int]]:
    """Serialize active spline of ``curve_obj`` for zero-copy ``fw_solve_walk`` transfer."""
    if curve_obj is None or curve_obj.data is None:
        return None
    splines = curve_obj.data.splines
    if not splines:
        return None
    spline = splines.active or splines[0]
    stype = SPLINE_TYPE_TO_CODE.get(spline.type, 1)
    cyclic = 1 if spline.use_cyclic_u else 0
    order_u = int(getattr(spline, "order_u", 4))
    endpoint_u = 1 if getattr(spline, "use_endpoint_u", True) else 0
    curve_mw = np.ascontiguousarray(curve_obj.matrix_world, dtype=np.float64).ravel()

    if stype == 0:
        n = len(spline.bezier_points)
        if n <= 0:
            return None
        co = np.empty(n * 3, dtype=np.float32)
        hl = np.empty(n * 3, dtype=np.float32)
        hr = np.empty(n * 3, dtype=np.float32)
        spline.bezier_points.foreach_get("co", co)
        spline.bezier_points.foreach_get("handle_left", hl)
        spline.bezier_points.foreach_get("handle_right", hr)
        packed = np.empty((n, 9), dtype=np.float64)
        packed[:, 0:3] = co.reshape((n, 3))
        packed[:, 3:6] = hl.reshape((n, 3))
        packed[:, 6:9] = hr.reshape((n, 3))
        flat = np.ascontiguousarray(packed.ravel(), dtype=np.float64)
    else:
        n = len(spline.points)
        if n <= 0:
            return None
        co4 = np.empty(n * 4, dtype=np.float32)
        spline.points.foreach_get("co", co4)
        flat = np.ascontiguousarray(co4, dtype=np.float64)

    return stype, cyclic, order_u, endpoint_u, curve_mw, flat, int(samples_per_segment)


def analyze_and_cache_gait_rust(
    gait_key: int,
    sampled_world: np.ndarray,
    rest_world: np.ndarray,
    n_tracked: int,
    n_feet: int,
    period: int,
    src_start: float,
    src_end: float,
    fps: float,
    fwd_arm: Sequence[float],
    fwd_ref: Sequence[float],
    ankle_rest_offset: float,
    auto_contact_threshold: bool,
    contact_threshold: float,
    default_speed: float,
    scalar_ids: np.ndarray,
    scalar_flags: np.ndarray,
    scalar_neutrals: np.ndarray,
    scalar_vals: np.ndarray,
    n_scalar_samples: int,
    quat_ids: np.ndarray,
    quat_rockers: np.ndarray,
    quat_neutrals: np.ndarray,
    quat_vals: np.ndarray,
    n_quat_samples: int,
) -> Optional[tuple[float, float, float]]:
    """Analyze sampled world matrices and unsolved curves in Rust and store under ``gait_key``."""
    lib = get_lib()
    if lib is None:
        return None

    sw_c = np.ascontiguousarray(sampled_world, dtype=np.float64)
    rw_c = np.ascontiguousarray(rest_world, dtype=np.float64)
    fa_c = np.ascontiguousarray(fwd_arm, dtype=np.float64)
    fr_c = np.ascontiguousarray(fwd_ref, dtype=np.float64)

    s_ids = np.ascontiguousarray(scalar_ids, dtype=np.uint32)
    s_flg = np.ascontiguousarray(scalar_flags, dtype=np.uint8)
    s_neu = np.ascontiguousarray(scalar_neutrals, dtype=np.float64)
    s_val = np.ascontiguousarray(scalar_vals, dtype=np.float64)

    q_ids = np.ascontiguousarray(quat_ids, dtype=np.uint32)
    q_rk = np.ascontiguousarray(quat_rockers, dtype=np.uint8)
    q_neu = np.ascontiguousarray(quat_neutrals, dtype=np.float64)
    q_val = np.ascontiguousarray(quat_vals, dtype=np.float64)

    out_metrics = np.zeros(3, dtype=np.float64)
    ok = lib.fw_gait_analyze_and_cache(
        c_uint64(gait_key),
        _ptr_f64(sw_c),
        _ptr_f64(rw_c),
        c_int32(n_tracked),
        c_int32(n_feet),
        c_int32(period),
        c_double(src_start),
        c_double(src_end),
        c_double(fps),
        _ptr_f64(fa_c),
        _ptr_f64(fr_c),
        c_double(ankle_rest_offset),
        c_int32(1 if auto_contact_threshold else 0),
        c_double(contact_threshold),
        c_double(default_speed),
        c_int32(int(s_ids.size)),
        c_int32(max(1, int(n_scalar_samples))),
        _ptr_u32(s_ids),
        _ptr_u8(s_flg),
        _ptr_f64(s_neu),
        _ptr_f64(s_val),
        c_int32(int(q_ids.size)),
        c_int32(max(1, int(n_quat_samples))),
        _ptr_u32(q_ids),
        _ptr_u8(q_rk),
        _ptr_f64(q_neu),
        _ptr_f64(q_val),
        _ptr_f64(out_metrics),
    )
    if not ok:
        return None
    return float(out_metrics[0]), float(out_metrics[1]), float(out_metrics[2])


def synthesize_generic_cycle_rust(
    arm_world: np.ndarray,
    fwd_world: np.ndarray,
    duty: float,
    pitch_amp: float,
    cycle_frames: int,
    stride: float,
    step_h: float,
    bob_amp: float,
    sway_amp: float,
    n_feet: int,
    n_poles: int,
    has_pelvis: bool,
    pelvis_follows_root: bool,
    feet_follow_root: Sequence[bool],
    poles_follow_root: Sequence[bool],
    pole_foot_idx: Sequence[int],
    foot_phases: Sequence[float],
    rest_world: np.ndarray,
    parent_offsets: np.ndarray,
    crouch_offset: float = 0.0,
    spine_twist_amount: float = 1.0,
) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """Synthesize procedural generic biped/quadruped cycle in Rust.

    Returns ``(basis_mats[nb, cf+1, 4, 4], world_mats[nb, cf+1, 4, 4])``.
    """
    lib = get_lib()
    if lib is None:
        return None

    cf = max(2, int(cycle_frames))
    nb = 1 + int(bool(has_pelvis)) + int(n_feet) + int(n_poles)
    aw_c = np.ascontiguousarray(arm_world, dtype=np.float64).ravel()
    fw_c = np.ascontiguousarray(fwd_world, dtype=np.float64).ravel()
    ffr_c = np.ascontiguousarray([1 if v else 0 for v in feet_follow_root], dtype=np.uint8)
    pfr_c = np.ascontiguousarray([1 if v else 0 for v in poles_follow_root], dtype=np.uint8)
    pfi_c = np.ascontiguousarray(pole_foot_idx, dtype=np.int32)
    fph_c = np.ascontiguousarray(foot_phases, dtype=np.float64)
    rw_c = np.ascontiguousarray(rest_world, dtype=np.float64).ravel()
    po_c = np.ascontiguousarray(parent_offsets, dtype=np.float64).ravel()

    out_b = np.empty(nb * (cf + 1) * 16, dtype=np.float64)
    out_w = np.empty(nb * (cf + 1) * 16, dtype=np.float64)

    ok = lib.fw_synthesize_generic_cycle(
        _ptr_f64(aw_c),
        _ptr_f64(fw_c),
        c_double(duty),
        c_double(pitch_amp),
        c_int32(cf),
        c_double(stride),
        c_double(step_h),
        c_double(bob_amp),
        c_double(sway_amp),
        c_double(crouch_offset),
        c_double(spine_twist_amount),
        c_int32(n_feet),
        c_int32(n_poles),
        c_int32(1 if has_pelvis else 0),
        c_int32(1 if pelvis_follows_root else 0),
        _ptr_u8(ffr_c),
        _ptr_u8(pfr_c),
        _ptr_i32(pfi_c),
        _ptr_f64(fph_c),
        _ptr_f64(rw_c),
        _ptr_f64(po_c),
        _ptr_f64(out_b),
        _ptr_f64(out_w),
    )
    if not ok:
        return None
    return out_b.reshape((nb, cf + 1, 4, 4)), out_w.reshape((nb, cf + 1, 4, 4))


def synthesize_rigify_cycle_rust(
    arm_world: np.ndarray,
    fwd_world: np.ndarray,
    preset_id: int,
    cycle_frames: int,
    user_stride: float,
    user_step_h: float,
    user_bob: float,
    user_sway: float,
    arm_mode: int,
    arm_swing_mult: float,
    arm_spread_deg: float,
    roll_mult: float,
    user_lean_deg: float,
    step_width_off: float,
    toe_out_deg: float,
    leg_len: float,
    rest_leg_span: float,
    neck_follow: float,
    head_follow: float,
    fk_limb_follow_l: float,
    fk_limb_follow_r: float,
    hik_follows_torso_l: bool,
    hik_follows_torso_r: bool,
    rest_world_22: np.ndarray,
    has_bone_22: Sequence[int],
    rot_modes_22: Sequence[int],
    crouch_offset: float = 0.0,
    spine_twist_amount: float = 1.0,
    elbow_bend_deg: float = 0.0,
) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """Synthesize full 22-bone Rigify Human biomechanical walk cycle in Rust.

    Returns ``(basis_mats[22, cf+1, 4, 4], tracked_world_mats[3, cf+1, 4, 4])``.
    """
    lib = get_lib()
    if lib is None:
        return None

    cf = max(2, int(cycle_frames))
    aw_c = np.ascontiguousarray(arm_world, dtype=np.float64).ravel()
    fw_c = np.ascontiguousarray(fwd_world, dtype=np.float64).ravel()
    rw_c = np.ascontiguousarray(rest_world_22, dtype=np.float64).ravel()
    hb_c = np.ascontiguousarray(has_bone_22, dtype=np.uint8)
    rm_c = np.ascontiguousarray(rot_modes_22, dtype=np.uint8)

    out_b = np.empty(22 * (cf + 1) * 16, dtype=np.float64)
    out_tw = np.empty(3 * (cf + 1) * 16, dtype=np.float64)

    ok = lib.fw_synthesize_rigify_cycle(
        _ptr_f64(aw_c),
        _ptr_f64(fw_c),
        c_int32(preset_id),
        c_int32(cf),
        c_double(user_stride),
        c_double(user_step_h),
        c_double(user_bob),
        c_double(user_sway),
        c_int32(arm_mode),
        c_double(arm_swing_mult),
        c_double(arm_spread_deg),
        c_double(roll_mult),
        c_double(user_lean_deg),
        c_double(step_width_off),
        c_double(toe_out_deg),
        c_double(crouch_offset),
        c_double(spine_twist_amount),
        c_double(elbow_bend_deg),
        c_double(leg_len),
        c_double(rest_leg_span),
        c_double(neck_follow),
        c_double(head_follow),
        c_double(fk_limb_follow_l),
        c_double(fk_limb_follow_r),
        c_int32(1 if hik_follows_torso_l else 0),
        c_int32(1 if hik_follows_torso_r else 0),
        _ptr_f64(rw_c),
        _ptr_u8(hb_c),
        _ptr_u8(rm_c),
        _ptr_f64(out_b),
        _ptr_f64(out_tw),
    )
    if not ok:
        return None
    return out_b.reshape((22, cf + 1, 4, 4)), out_tw.reshape((3, cf + 1, 4, 4))


def rdp_indices_2d_rust(xs: np.ndarray, ys: np.ndarray, tol: float) -> Optional[list[int]]:
    """Run Rust 2D Ramer-Douglas-Peucker simplification returning kept indices."""
    lib = get_lib()
    if lib is None or xs.size == 0:
        return None
    xs_c = np.ascontiguousarray(xs, dtype=np.float32)
    ys_c = np.ascontiguousarray(ys, dtype=np.float32)
    keep = np.zeros(int(xs_c.size), dtype=np.uint8)
    ok = lib.fw_rdp_indices_2d(
        _ptr_f32(xs_c),
        _ptr_f32(ys_c),
        c_int32(int(xs_c.size)),
        c_double(tol),
        _ptr_u8(keep),
    )
    if not ok:
        return None
    return np.flatnonzero(keep).tolist()


def smooth_simplify_3d_rust(
    pts: Sequence[Sequence[float]] | np.ndarray,
    smooth_iters: int = 3,
    tol: float = 0.04,
) -> Optional[np.ndarray]:
    """Smooth and simplify 3D path stroke points natively in Rust."""
    lib = get_lib()
    if lib is None:
        return None
    pts_arr = np.ascontiguousarray(pts, dtype=np.float64)
    if pts_arr.ndim != 2 or pts_arr.shape[0] <= 0 or pts_arr.shape[1] < 3:
        return None
    n = int(pts_arr.shape[0])
    pts_flat = np.ascontiguousarray(pts_arr[:, :3].ravel(), dtype=np.float64)
    out_buf = np.empty(n * 3, dtype=np.float64)
    out_n = int(
        lib.fw_smooth_simplify_3d(
            _ptr_f64(pts_flat),
            c_int32(n),
            c_int32(int(smooth_iters)),
            c_double(float(tol)),
            _ptr_f64(out_buf),
        )
    )
    if out_n <= 0:
        return None
    return out_buf[: out_n * 3].reshape((out_n, 3))


_SOLVE_SCRATCH: dict[str, Any] = {}


def _as_contig(arr: Optional[np.ndarray], dtype, ravel: bool = False) -> np.ndarray:
    if arr is None:
        return np.zeros(0, dtype=dtype)
    if isinstance(arr, np.ndarray) and arr.dtype == dtype and arr.flags.c_contiguous:
        return arr.ravel() if ravel else arr
    out = np.ascontiguousarray(arr, dtype=dtype)
    return out.ravel() if ravel else out


def _get_solve_scratch(noch: int, nf: int, max_steps: int, max_markers: int):
    sc = _SOLVE_SCRATCH
    need_floats = noch * 2 * nf
    cur_c = sc.get("coords")
    if cur_c is None or cur_c.size < need_floats:
        cur_c = np.zeros(need_floats, dtype=np.float32)
        sc["coords"] = cur_c

    cur_a = sc.get("active")
    if cur_a is None or cur_a.size < noch:
        cur_a = np.zeros(noch, dtype=np.uint8)
        sc["active"] = cur_a

    cur_d = sc.get("dist")
    if cur_d is None or cur_d.size < nf:
        cur_d = np.empty(nf, dtype=np.float64)
        sc["dist"] = cur_d

    cur_st = sc.get("steps")
    if cur_st is None or sc.get("steps_cap", 0) < max_steps:
        cur_st = (FootstepOverlayC * max_steps)()
        sc["steps"] = cur_st
        sc["steps_cap"] = max_steps

    cur_mk = sc.get("markers")
    if cur_mk is None or sc.get("markers_cap", 0) < max_markers:
        cur_mk = (MarkerOverlayC * max_markers)()
        sc["markers"] = cur_mk
        sc["markers_cap"] = max_markers

    cur_sm = sc.get("summary")
    if cur_sm is None:
        cur_sm = np.zeros(4, dtype=np.float64)
        sc["summary"] = cur_sm

    out_coords = cur_c[:need_floats].reshape((noch, 2 * nf))
    out_active = cur_a[:noch]
    out_active.fill(0)
    out_dist = cur_d[:nf]
    cur_sm.fill(0.0)
    return out_coords, out_active, out_dist, cur_st, cur_mk, cur_sm


def solve_walk_rust(
    spline_args: tuple[int, int, int, int, np.ndarray, np.ndarray, int],
    terrain_key: int,
    gait_keys: np.ndarray,
    arm_world: np.ndarray,
    bone_space_modes: np.ndarray,
    bone_parent_offsets: np.ndarray,
    bone_rot_modes: np.ndarray,
    bone_out_base_ch: np.ndarray,
    bone_v_fwd: np.ndarray,
    bone_reaches: np.ndarray,
    ev_types: np.ndarray,
    ev_factors: np.ndarray,
    ev_pause: np.ndarray,
    ev_vals: np.ndarray,
    ev_gait_idx: np.ndarray,
    ev_blends: np.ndarray,
    frames: np.ndarray,
    speed_vals: np.ndarray,
    facing_vals: np.ndarray,
    look_pts: np.ndarray,
    look_infl: np.ndarray,
    look_up: np.ndarray,
    look_right: np.ndarray,
    look_weights: np.ndarray,
    look_rot_modes: np.ndarray,
    look_out_base_ch: np.ndarray,
    has_head_ant: bool,
    head_up: Optional[np.ndarray],
    head_rot_mode: int,
    head_out_base_ch: int,
    unsolved_scalar_out_rows: np.ndarray,
    unsolved_quat_out_rows: np.ndarray,
    f64_params: np.ndarray,
    i32_params: np.ndarray,
    n_out_channels: int,
    max_footsteps_cap: int = 512,
    max_markers_cap: int = 128,
    need_world_matrices: bool = False,
) -> Optional[dict[str, Any]]:
    """Invoke the complete native Rust walk solver returning F-curve coords and overlays."""
    lib = get_lib()
    if lib is None:
        return None

    stype, cyclic, order_u, endpoint_u, curve_mw, spts_flat, seg_samples = spline_args
    nf = int(frames.size)
    nt = int(bone_space_modes.size)
    noch = max(1, int(n_out_channels))

    gk_c = _as_contig(gait_keys, np.uint64)
    aw_c = _as_contig(arm_world, np.float64, ravel=True)

    bsm_c = _as_contig(bone_space_modes, np.int32)
    bpo_c = _as_contig(bone_parent_offsets, np.float64, ravel=True)
    brm_c = _as_contig(bone_rot_modes, np.uint8)
    boch_c = _as_contig(bone_out_base_ch, np.int32)
    bvf_c = _as_contig(bone_v_fwd, np.float64, ravel=True)
    brc_c = _as_contig(bone_reaches, np.float64, ravel=True)

    ne = int(ev_types.size)
    et_c = _as_contig(ev_types, np.int32)
    ef_c = _as_contig(ev_factors, np.float64)
    ep_c = _as_contig(ev_pause, np.int32)
    evv_c = _as_contig(ev_vals, np.float64)
    eg_c = _as_contig(ev_gait_idx, np.int32)
    eb_c = _as_contig(ev_blends, np.float64)

    fr_c = _as_contig(frames, np.int32)
    sp_c = _as_contig(speed_vals, np.float64)
    fc_c = _as_contig(facing_vals, np.float64)
    lp_c = _as_contig(look_pts, np.float64, ravel=True)
    li_c = _as_contig(look_infl, np.float64)

    nlb = int(look_rot_modes.size)
    lu_c = _as_contig(look_up, np.float64, ravel=True)
    lr_c = _as_contig(look_right, np.float64, ravel=True)
    lw_c = _as_contig(look_weights, np.float64, ravel=True)
    lrm_c = _as_contig(look_rot_modes, np.uint8)
    loch_c = _as_contig(look_out_base_ch, np.int32)

    hu_c = (
        _as_contig(head_up, np.float64, ravel=True)
        if (has_head_ant and head_up is not None)
        else _as_contig(None, np.float64)
    )
    us_c = _as_contig(unsolved_scalar_out_rows, np.int32)
    uq_c = _as_contig(unsolved_quat_out_rows, np.int32)

    fp_c = _as_contig(f64_params, np.float64)
    ip_c = _as_contig(i32_params, np.int32)

    out_coords, out_active, out_dist, out_steps, out_markers, out_summary = _get_solve_scratch(
        noch, nf, max_footsteps_cap, max_markers_cap
    )
    out_coords.fill(0.0)
    out_w = np.empty((nt, nf, 4, 4), dtype=np.float64) if need_world_matrices else None

    ok = lib.fw_solve_walk(
        c_int32(stype),
        c_int32(cyclic),
        c_int32(order_u),
        c_int32(endpoint_u),
        _ptr_f64(curve_mw),
        _ptr_f64(spts_flat),
        c_int32(int(spts_flat.size)),
        c_int32(seg_samples),
        c_uint64(terrain_key),
        c_int32(int(gk_c.size)),
        _ptr_u64(gk_c),
        _ptr_f64(aw_c),
        c_int32(nt),
        _ptr_i32(bsm_c),
        _ptr_f64(bpo_c),
        _ptr_u8(brm_c),
        _ptr_i32(boch_c),
        _ptr_f64(bvf_c),
        _ptr_f64(brc_c),
        c_int32(ne),
        _ptr_i32(et_c),
        _ptr_f64(ef_c),
        _ptr_i32(ep_c),
        _ptr_f64(evv_c),
        _ptr_i32(eg_c),
        _ptr_f64(eb_c),
        c_int32(nf),
        _ptr_i32(fr_c),
        _ptr_f64(sp_c),
        _ptr_f64(fc_c),
        _ptr_f64(lp_c),
        _ptr_f64(li_c),
        c_int32(nlb),
        _ptr_f64(lu_c),
        _ptr_f64(lr_c),
        _ptr_f64(lw_c),
        _ptr_u8(lrm_c),
        _ptr_i32(loch_c),
        c_int32(1 if has_head_ant else 0),
        _ptr_f64(hu_c),
        c_uint8(int(head_rot_mode)),
        c_int32(int(head_out_base_ch)),
        _ptr_i32(us_c),
        _ptr_i32(uq_c),
        _ptr_f64(fp_c),
        _ptr_i32(ip_c),
        c_int32(noch),
        _ptr_f32(out_coords),
        _ptr_u8(out_active),
        _ptr_f64(out_w),
        _ptr_f64(out_dist),
        c_int32(max_footsteps_cap),
        out_steps,
        c_int32(max_markers_cap),
        out_markers,
        _ptr_f64(out_summary),
    )
    if not ok:
        return None

    n_steps = min(max_footsteps_cap, int(round(float(out_summary[2]))))
    n_markers = min(max_markers_cap, int(round(float(out_summary[3]))))

    return {
        "out_coords": out_coords,
        "out_active": out_active,
        "out_w_solved": out_w,
        "out_dist": out_dist,
        "footsteps": out_steps[:n_steps],
        "markers": out_markers[:n_markers],
        "path_len": float(out_summary[0]),
        "raw_slide_mm": float(out_summary[1]),
    }
