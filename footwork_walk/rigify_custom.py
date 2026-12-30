# SPDX-License-Identifier: GPL-3.0-or-later
"""Universal topology discovery and safe switch control for any Custom Rigify rig."""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
import re
from typing import Optional

import bpy
from mathutils import Matrix, Vector

from . import compat, library_rigs


_HELPER_PREFIXES = ("MCH-", "DEF-", "ORG-", "TGT-", "VIS-")
_RIGIFY_UI_PROP_KEYS = ("IK_FK", "IK_Stretch", "FK_limb_follow", "IK_parent", "pole_vector")

_SIDE_SUFFIX_RE = re.compile(r"([._-](?:L|R|l|r|left|right|Left|Right)(?:[._-]\d+)?)$")
_FINGER_NAME_PATTERNS = (
    ("thumb", re.compile(r"thumb", re.IGNORECASE)),
    ("f_index", re.compile(r"(?:f_index|index)", re.IGNORECASE)),
    ("f_middle", re.compile(r"(?:f_middle|middle)", re.IGNORECASE)),
    ("f_ring", re.compile(r"(?:f_ring|ring)", re.IGNORECASE)),
    ("f_pinky", re.compile(r"(?:f_pinky|pinky|little)", re.IGNORECASE)),
)
_SEG_NUM_RE = re.compile(r"(?:[._-]0*([123]))(?:[._-]|$)")

_RIG_ID_BLOCK_RE = re.compile(
    r"props\s*=\s*\w+\.operator\(\s*['\"]pose\.(rigify_limb_ik2fk|rigify_leg_roll_ik2fk|rigify_switch_parent)_[^'\"]+['\"]"
)
_PROP_ASSIGN_RE = re.compile(r"props\.(\w+)\s*=\s*(['\"])(.*?)\2")


@dataclass(frozen=True)
class RigifyLimbSpec:
    """Resolved control metadata for a single Rigify limb (leg or arm)."""

    prop_bone: str
    side: str  # "L", "R", or ""
    is_leg: bool
    fk_bones: tuple[str, ...]
    ik_bones: tuple[str, ...]
    ctrl_bones: tuple[str, ...]
    end_ik: str
    pole_ctrl: Optional[str]
    upper_ik: Optional[str]
    heel_ctrl: Optional[str]
    spin_ctrl: Optional[str]
    toe_ik: Optional[str]
    shoulder_ctrl: Optional[str]
    root_ik_parent_index: int = 1
    torso_ik_parent_index: int = 2


@dataclass(frozen=True)
class RigifyRigProfile:
    """Complete control-bone profile for any generated Rigify rig."""

    armature_name: str
    root: Optional[str]
    torso: Optional[str]
    hips: Optional[str]
    chest: Optional[str]
    spine_fks: tuple[str, ...]
    neck: Optional[str]
    head: Optional[str]
    tail_ctrls: tuple[str, ...]
    leg_limbs: tuple[RigifyLimbSpec, ...]
    arm_limbs: tuple[RigifyLimbSpec, ...]
    finger_bones: dict[tuple[str, str, int], str]
    is_biped: bool
    is_canonical_22_layout: bool
    subcontrol_to_end_ik: dict[str, str]


_PROFILE_CACHE: dict[tuple, Optional[RigifyRigProfile]] = {}


def clear_caches() -> None:
    """Clear cached Rigify profiles."""
    _PROFILE_CACHE.clear()


def _is_helper(name: str) -> bool:
    return name.startswith(_HELPER_PREFIXES)


def _detect_side(name: str) -> str:
    low = name.lower()
    m = _SIDE_SUFFIX_RE.search(name)
    if m:
        tok = m.group(1).lower()
        if "left" in tok or tok.startswith((".l", "_l", "-l")):
            return "L"
        if "right" in tok or tok.startswith((".r", "_r", "-r")):
            return "R"
    if re.search(r"(?:^|[._-])(l|left)(?:[._-]|$)", low):
        return "L"
    if re.search(r"(?:^|[._-])(r|right)(?:[._-]|$)", low):
        return "R"
    if "Left" in name:
        return "L"
    if "Right" in name:
        return "R"
    return ""


def _split_parent_stem(prop_bone_name: str) -> tuple[str, str]:
    """Split e.g. ``leg_up_parent.L`` -> ``('leg_up', '.L')``."""
    m = _SIDE_SUFFIX_RE.search(prop_bone_name)
    if m:
        side_sfx = m.group(1)
        base = prop_bone_name[: m.start()]
    else:
        side_sfx = ""
        base = prop_bone_name
    for tag in ("_parent", ".parent", "-parent", "parent"):
        if base.lower().endswith(tag) and len(base) > len(tag):
            base = base[: -len(tag)]
            break
    return base, side_sfx


def _safe_json_list(raw: str) -> list[str]:
    try:
        data = json.loads(raw)
        if isinstance(data, list):
            return [str(x) for x in data]
    except Exception:
        pass
    return []


def _find_rig_ui_text(arm_obj: bpy.types.Object) -> Optional[bpy.types.Text]:
    rig_ui = arm_obj.data.get("rig_ui")
    if isinstance(rig_ui, bpy.types.Text):
        return rig_ui
    rig_id = str(arm_obj.data.get("rig_id", "") or "")
    if not rig_id:
        return None
    for txt in bpy.data.texts:
        try:
            content = txt.as_string()
        except Exception:
            continue
        if rig_id in content:
            return txt
    return None


def _parse_rig_ui_limbs(
    arm_obj: bpy.types.Object,
) -> tuple[dict[str, dict], dict[str, dict]]:
    """Parse limb IK/FK and IK_parent switch metadata from embedded ``rig_ui.py``."""
    txt = _find_rig_ui_text(arm_obj)
    if txt is None:
        return {}, {}
    try:
        lines = txt.as_string().splitlines()
    except Exception:
        return {}, {}

    pbs = arm_obj.pose.bones
    limb_data: dict[str, dict] = {}
    parent_data: dict[str, dict] = {}

    i = 0
    n = len(lines)
    while i < n:
        line = lines[i].strip()
        m_op = _RIG_ID_BLOCK_RE.match(line)
        if not m_op:
            i += 1
            continue
        op_kind = m_op.group(1)
        kv: dict[str, str] = {}
        j = i + 1
        while j < n and j <= i + 14:
            sub = lines[j].strip()
            if not sub.startswith("props."):
                break
            mp = _PROP_ASSIGN_RE.match(sub)
            if mp:
                kv[mp.group(1)] = mp.group(3)
            j += 1
        i = j

        prop_bone = kv.get("prop_bone", "")
        if not prop_bone or prop_bone not in pbs:
            continue

        if op_kind == "rigify_switch_parent":
            prop_id = kv.get("prop_id", "")
            if prop_id == "IK_parent":
                pnames = _safe_json_list(kv.get("parent_names", "[]"))
                if pnames:
                    parent_data[prop_bone] = {
                        "parent_names": pnames,
                        "bone": kv.get("bone", ""),
                    }
        else:
            fk_list = [b for b in _safe_json_list(kv.get("fk_bones", "[]")) if b in pbs]
            ik_list = [b for b in _safe_json_list(kv.get("ik_bones", "[]")) if b in pbs]
            ctrl_list = [b for b in _safe_json_list(kv.get("ctrl_bones", "[]")) if b in pbs]
            tail_list = [b for b in _safe_json_list(kv.get("tail_bones", "[]")) if b in pbs]
            extra_list = [b for b in _safe_json_list(kv.get("extra_ctrls", "[]")) if b in pbs]
            heel = kv.get("heel_control", "")
            if heel and heel not in pbs:
                heel = ""

            if not ctrl_list:
                continue
            prev = limb_data.get(prop_bone)
            if prev is None or (heel and not prev.get("heel_control")) or len(fk_list) > len(prev.get("fk_bones", ())):
                limb_data[prop_bone] = {
                    "fk_bones": fk_list,
                    "ik_bones": ik_list,
                    "ctrl_bones": ctrl_list,
                    "tail_bones": tail_list,
                    "extra_ctrls": extra_list,
                    "heel_control": heel,
                }

    return limb_data, parent_data


def _trace_fk_chain(arm_obj: bpy.types.Object, start_pb: bpy.types.PoseBone) -> list[str]:
    chain = [start_pb.name]
    cur = start_pb
    visited = {start_pb.name}
    for _ in range(5):
        fk_children = [
            ch
            for ch in cur.children
            if ch.name not in visited
            and not _is_helper(ch.name)
            and "fk" in ch.name.lower()
        ]
        if not fk_children:
            break
        fk_children.sort(key=lambda b: b.bone.head_local.z, reverse=True)
        nxt = fk_children[0]
        visited.add(nxt.name)
        chain.append(nxt.name)
        cur = nxt
    return chain


def _trace_ik_end_from_chain(
    arm_obj: bpy.types.Object,
    upper_ik_pb: bpy.types.PoseBone,
) -> tuple[list[str], Optional[str], Optional[str]]:
    """Trace Rigify IK chain bones -> ``(ik_bones, end_ik_name, pole_ctrl_name)``."""
    pbs = arm_obj.pose.bones
    ik_bones = [upper_ik_pb.name]
    end_ik: Optional[str] = None
    pole_ctrl: Optional[str] = None
    cur = upper_ik_pb
    visited = {upper_ik_pb.name}

    for _ in range(4):
        for c in cur.constraints:
            if c.type == "IK" and c.target == arm_obj and c.subtarget in pbs:
                sub = pbs[c.subtarget]
                if c.pole_target == arm_obj and c.pole_subtarget in pbs:
                    p_cand = c.pole_subtarget
                    if not _is_helper(p_cand):
                        pole_ctrl = p_cand
                    else:
                        pp = pbs[p_cand]
                        while pp is not None and _is_helper(pp.name):
                            pp = pp.parent
                        if pp is not None:
                            pole_ctrl = pp.name
                # Resolve MCH target back to animator control bone
                tgt_pb = sub
                for _d in range(5):
                    if not _is_helper(tgt_pb.name):
                        end_ik = tgt_pb.name
                        break
                    moved = False
                    for tc in tgt_pb.constraints:
                        if tc.type in ("COPY_TRANSFORMS", "COPY_LOCATION", "ARMATURE") and getattr(tc, "target", None) == arm_obj:
                            if getattr(tc, "subtarget", "") in pbs:
                                tgt_pb = pbs[tc.subtarget]
                                moved = True
                                break
                    if not moved and tgt_pb.parent is not None:
                        tgt_pb = tgt_pb.parent
                        moved = True
                    if not moved:
                        break
        # Follow child bone in IK chain
        children = [
            ch
            for ch in cur.children
            if ch.name not in visited and ("ik" in ch.name.lower())
        ]
        if not children:
            break
        children.sort(key=lambda b: (0 if "shin" in b.name.lower() or "forearm" in b.name.lower() or "lo" in b.name.lower() else 1, b.name))
        nxt = children[0]
        visited.add(nxt.name)
        ik_bones.append(nxt.name)
        cur = nxt

    return ik_bones, end_ik, pole_ctrl


def _find_end_ik_subcontrols(
    arm_obj: bpy.types.Object,
    end_ik_name: str,
    side_sfx: str,
) -> tuple[Optional[str], Optional[str], Optional[str]]:
    """Locate ``(heel_ctrl, spin_ctrl, toe_ik)`` associated with ``end_ik_name``."""
    pbs = arm_obj.pose.bones
    end_pb = pbs.get(end_ik_name)
    if end_pb is None:
        return None, None, None
    heel = None
    spin = None
    toe = None

    # Walk descendants of end_ik (heel/spin/toe are typically nested under foot_ik)
    queue = list(end_pb.children)
    seen = {end_ik_name}
    while queue:
        b = queue.pop(0)
        if b.name in seen:
            continue
        seen.add(b.name)
        low = b.name.lower()
        if not _is_helper(b.name):
            if heel is None and "heel" in low:
                heel = b.name
            elif spin is None and "spin" in low:
                spin = b.name
            elif toe is None and "toe" in low and "ik" in low:
                toe = b.name
        queue.extend(b.children)

    # Stem sibling fallback
    stem = end_ik_name
    if side_sfx and stem.endswith(side_sfx):
        stem = stem[: -len(side_sfx)]
    if stem.lower().endswith("_ik"):
        stem_base = stem[:-3]
        if heel is None and f"{stem_base}_heel_ik{side_sfx}" in pbs:
            heel = f"{stem_base}_heel_ik{side_sfx}"
        if spin is None and f"{stem_base}_spin_ik{side_sfx}" in pbs:
            spin = f"{stem_base}_spin_ik{side_sfx}"
        if toe is None and f"{stem_base}_toe_ik{side_sfx}" in pbs:
            toe = f"{stem_base}_toe_ik{side_sfx}"

    return heel, spin, toe


_DRV_PROP_RE = re.compile(r"pose\.bones\[['\"]([^'\"]+)['\"]\]\[['\"]([^'\"]+)['\"]\]")
_DRV_CON_INF_RE = re.compile(r"^pose\.bones\[['\"]([^'\"]+)['\"]\]\.constraints\[['\"]([^'\"]+)['\"]\]\.influence$")
_DRV_SWITCH_TGT_RE = re.compile(r"^pose\.bones\[['\"]([^'\"]+)['\"]\]\.constraints\[['\"]([^'\"]+)['\"]\]\.targets\[(\d+)\]\.weight$")
_DRV_HIDE_RE = re.compile(r"^pose\.bones\[['\"]([^'\"]+)['\"]\]\.hide$")
_DRV_CON_MUTE_RE = re.compile(r"^pose\.bones\[['\"]([^'\"]+)['\"]\]\.constraints\[['\"]([^'\"]+)['\"]\]\.mute$")


def _index_rigify_drivers(arm_obj: bpy.types.Object) -> dict[str, list[tuple[str, str]]]:
    """Index driver target references ``prop_bone -> [(prop_key, driven_data_path), ...]``."""
    drv_map: dict[str, list[tuple[str, str]]] = {}
    ad = arm_obj.animation_data
    if ad is None or not ad.drivers:
        return drv_map
    for fc in ad.drivers:
        fc_dp = fc.data_path or ""
        drv = getattr(fc, "driver", None)
        if drv is None:
            continue
        for var in drv.variables:
            for tgt in var.targets:
                tdp = tgt.data_path or ""
                if not tdp:
                    continue
                m = _DRV_PROP_RE.search(tdp)
                if m:
                    p_bone, p_key = m.group(1), m.group(2)
                    drv_map.setdefault(p_bone, []).append((p_key, fc_dp))
    return drv_map


def _bone_depth(pb: bpy.types.PoseBone) -> int:
    d = 0
    cur = pb.parent
    while cur is not None and d < 64:
        d += 1
        cur = cur.parent
    return d


def _discover_limb_structural(
    arm_obj: bpy.types.Object,
    prop_bone_name: str,
    drv_entries: list[tuple[str, str]] | tuple[tuple[str, str], ...] = (),
) -> Optional[dict]:
    """Discover a limb's FK, IK, pole, heel, spin, and toe bones without ``rig_ui.py``."""
    pbs = arm_obj.pose.bones
    prop_pb = pbs.get(prop_bone_name)
    if prop_pb is None:
        return None
    stem, side_sfx = _split_parent_stem(prop_bone_name)

    fk_bones: list[str] = []
    ik_bones: list[str] = []
    upper_ik_name: Optional[str] = None
    end_ik: Optional[str] = None
    pole_ctrl: Optional[str] = None
    toe_ik: Optional[str] = None
    parent_subtargets: list[str] = []

    # 1. Rename-proof driver-assisted discovery
    if drv_entries:
        org_ikfk_pairs: list[tuple[int, bpy.types.PoseBone, str]] = []
        seen_org_con: set[tuple[str, str]] = set()
        for p_key, fc_dp in drv_entries:
            if p_key == "IK_FK":
                m_inf = _DRV_CON_INF_RE.match(fc_dp)
                if m_inf:
                    oname, cname = m_inf.group(1), m_inf.group(2)
                    opb = pbs.get(oname)
                    if opb is not None and (oname, cname) not in seen_org_con:
                        seen_org_con.add((oname, cname))
                        org_ikfk_pairs.append((_bone_depth(opb), opb, cname))
            elif p_key == "IK_parent":
                m_sw = _DRV_SWITCH_TGT_RE.match(fc_dp)
                if m_sw:
                    mch_name, cname = m_sw.group(1), m_sw.group(2)
                    mch_par = pbs.get(mch_name)
                    if mch_par is not None:
                        if end_ik is None:
                            non_helpers = [ch.name for ch in mch_par.children if not _is_helper(ch.name)]
                            if non_helpers:
                                end_ik = non_helpers[0]
                        if not parent_subtargets:
                            con = mch_par.constraints.get(cname)
                            if con is not None and hasattr(con, "targets"):
                                parent_subtargets = [getattr(t, "subtarget", "") for t in con.targets]
            elif p_key == "pole_vector":
                if pole_ctrl is None:
                    m_hide = _DRV_HIDE_RE.match(fc_dp)
                    if m_hide:
                        cand = m_hide.group(1)
                        if cand in pbs and not _is_helper(cand) and not cand.upper().startswith("VIS"):
                            pole_ctrl = cand
                if pole_ctrl is None:
                    m_mute = _DRV_CON_MUTE_RE.match(fc_dp)
                    if m_mute:
                        bname, cname = m_mute.group(1), m_mute.group(2)
                        bpb = pbs.get(bname)
                        con = bpb.constraints.get(cname) if bpb is not None else None
                        psub = getattr(con, "pole_subtarget", "") if con is not None else ""
                        if psub and psub in pbs and not _is_helper(psub):
                            pole_ctrl = psub

        if org_ikfk_pairs:
            org_ikfk_pairs.sort(key=lambda item: (item[0], item[1].name))
            ik_subtargets: list[str] = []
            for _depth, opb, driven_cname in org_ikfk_pairs:
                for c in opb.constraints:
                    if c.type != "COPY_TRANSFORMS" or getattr(c, "target", None) != arm_obj:
                        continue
                    sub = getattr(c, "subtarget", "")
                    if not sub or sub not in pbs:
                        continue
                    if c.name == driven_cname:
                        if sub not in ik_subtargets:
                            ik_subtargets.append(sub)
                    else:
                        if not _is_helper(sub) and sub not in fk_bones:
                            fk_bones.append(sub)
            if ik_subtargets:
                if not _is_helper(ik_subtargets[0]):
                    upper_ik_name = ik_subtargets[0]
                ik_bones = [b for b in ik_subtargets[:3] if b in pbs]
                if len(ik_subtargets) >= 4 and not _is_helper(ik_subtargets[3]):
                    toe_ik = ik_subtargets[3]

    # 2. Stem-based fallback for any missing pieces
    if not fk_bones:
        fk_root = pbs.get(f"{stem}_fk{side_sfx}")
        if fk_root is None:
            for pb in pbs:
                if not _is_helper(pb.name) and pb.name.lower().startswith(stem.lower()) and "fk" in pb.name.lower():
                    if not side_sfx or pb.name.endswith(side_sfx):
                        fk_root = pb
                        break
        fk_bones = _trace_fk_chain(arm_obj, fk_root) if fk_root is not None else []

    upper_ik_pb = pbs.get(upper_ik_name) if upper_ik_name else None
    if upper_ik_pb is None and ik_bones and ik_bones[0] in pbs:
        upper_ik_pb = pbs[ik_bones[0]]
    if upper_ik_pb is None:
        upper_ik_pb = pbs.get(f"{stem}_ik{side_sfx}")
    if upper_ik_pb is None:
        for pb in pbs:
            if not _is_helper(pb.name) and pb.name.lower().startswith(stem.lower()) and pb.name.lower().endswith(f"_ik{side_sfx.lower()}"):
                upper_ik_pb = pb
                break

    if (end_ik is None or not ik_bones or pole_ctrl is None) and upper_ik_pb is not None:
        traced_ik, traced_end, traced_pole = _trace_ik_end_from_chain(arm_obj, upper_ik_pb)
        if not ik_bones:
            ik_bones = traced_ik
        if end_ik is None:
            end_ik = traced_end
        if pole_ctrl is None:
            pole_ctrl = traced_pole

    if end_ik is None:
        return None

    if pole_ctrl is None:
        cand_pole = f"{stem}_ik_target{side_sfx}"
        if cand_pole in pbs:
            pole_ctrl = cand_pole

    # Walk up from end_ik to make sure we didn't grab heel/spin instead of master end_ik
    end_pb = pbs[end_ik]
    for _ in range(3):
        if ("heel" in end_pb.name.lower() or "spin" in end_pb.name.lower()) and end_pb.parent is not None and not _is_helper(end_pb.parent.name):
            end_pb = end_pb.parent
        else:
            break
    end_ik = end_pb.name

    heel, spin, found_toe = _find_end_ik_subcontrols(arm_obj, end_ik, side_sfx)
    if toe_ik is None:
        toe_ik = found_toe

    # Ensure MCH-* subtarget at end of IK chain is represented in ik_bones when available
    if len(ik_bones) == 2 and f"MCH-{stem}_ik_target{side_sfx}" in pbs:
        ik_bones.append(f"MCH-{stem}_ik_target{side_sfx}")

    ctrl_bones: list[str] = []
    if upper_ik_pb is not None:
        ctrl_bones.append(upper_ik_pb.name)
    elif ik_bones:
        ctrl_bones.append(ik_bones[0])
    if pole_ctrl and pole_ctrl not in ctrl_bones:
        ctrl_bones.append(pole_ctrl)
    if end_ik not in ctrl_bones:
        ctrl_bones.append(end_ik)
    extra_ctrls = [b for b in (heel, spin) if b]
    tail_bones = [toe_ik] if toe_ik else []

    return {
        "fk_bones": fk_bones,
        "ik_bones": ik_bones,
        "ctrl_bones": ctrl_bones,
        "tail_bones": tail_bones,
        "extra_ctrls": extra_ctrls,
        "heel_control": heel or "",
        "parent_subtargets": parent_subtargets,
    }


def _find_shoulder_for_arm(
    arm_obj: bpy.types.Object,
    prop_bone_name: str,
    side: str,
) -> Optional[str]:
    pbs = arm_obj.pose.bones
    if side:
        for nm in (f"shoulder.{side}", f"clavicle.{side}", f"shoulder_{side}", f"clavicle_{side}"):
            if nm in pbs and not _is_helper(nm):
                return nm
    prop_pb = pbs.get(prop_bone_name)
    if prop_pb is None:
        return None
    cur = prop_pb.parent
    visited = {prop_bone_name}
    for _ in range(5):
        if cur is None or cur.name in visited:
            break
        visited.add(cur.name)
        for c in cur.constraints:
            if c.type in ("COPY_TRANSFORMS", "ARMATURE") and getattr(c, "target", None) == arm_obj:
                sub = getattr(c, "subtarget", "")
                if sub in pbs and not _is_helper(sub) and _detect_side(sub) == side:
                    low = sub.lower()
                    if any(k in low for k in ("shoulder", "clav", "collar", "scap")):
                        return sub
        if not _is_helper(cur.name) and _detect_side(cur.name) == side:
            low = cur.name.lower()
            if any(k in low for k in ("shoulder", "clav", "collar", "scap")):
                return cur.name
        cur = cur.parent
    return None


def _is_foot_like_local(name: str) -> bool:
    low = name.lower()
    if any(k in low for k in ("hand", "wrist", "finger", "thumb")) and not any(
        k in low for k in ("foot", "hoof", "paw")
    ):
        return False
    return any(k in low for k in ("foot", "hoof", "paw", "ankle", "heel", "toe", "claw"))


def _resolve_parent_index(
    parent_info: Optional[dict],
    label: str,
    fallback: int,
) -> int:
    if not parent_info:
        return fallback
    pnames = parent_info.get("parent_names", [])
    low_target = label.lower()
    for idx, pname in enumerate(pnames):
        if str(pname).strip().lower() == low_target:
            return idx
    for idx, pname in enumerate(pnames):
        if low_target in str(pname).strip().lower():
            return idx
    return fallback


def _is_direct_transform_child(
    arm_obj: bpy.types.Object,
    child_name: str,
    parent_name: str,
) -> bool:
    """Return True if ``child_name`` moves rigidly with ``parent_name`` (direct or MCH-only)."""
    pbs = arm_obj.pose.bones
    pb = pbs.get(child_name)
    if pb is None or parent_name not in pbs:
        return False
    cur = pb.parent
    for _ in range(4):
        if cur is None:
            return False
        if cur.name == parent_name:
            return True
        if not _is_helper(cur.name):
            return False
        cur = cur.parent
    return False


def _detect_canonical_22_layout(
    arm_obj: bpy.types.Object,
    root: Optional[str],
    torso: Optional[str],
    hips: Optional[str],
    chest: Optional[str],
    neck: Optional[str],
    head: Optional[str],
    leg_limbs: tuple[RigifyLimbSpec, ...],
    arm_limbs: tuple[RigifyLimbSpec, ...],
) -> bool:
    """Return True when the fast Rust 22-slot Rigify synthesizer matches exact bone topology/rolls."""
    if not root or not torso or len(leg_limbs) != 2 or len(arm_limbs) > 2:
        return False
    pbs = arm_obj.pose.bones
    if hips and not _is_direct_transform_child(arm_obj, hips, torso):
        return False
    if chest and not _is_direct_transform_child(arm_obj, chest, torso):
        return False
    # If hips/chest are actually chained spine_fk bones, chest won't be direct child of torso.
    if neck and chest and neck in pbs and not _is_direct_transform_child(arm_obj, neck, chest):
        pass  # neck can follow torso via neck_follow (standard Rigify)
    if head and neck and head in pbs and not _is_direct_transform_child(arm_obj, head, neck):
        pass

    # Verify legs are distinct Left/Right sides
    leg_l = next((lg for lg in leg_limbs if lg.side == "L"), None)
    leg_r = next((lg for lg in leg_limbs if lg.side == "R"), None)
    if leg_l is None or leg_r is None:
        return False

    # Check leg end_ik bones are parented under root (or MCH-parented to root)
    for leg in (leg_l, leg_r):
        end_pb = pbs.get(leg.end_ik)
        if end_pb is None:
            return False
        if end_pb.parent is not None and not _is_direct_transform_child(arm_obj, leg.end_ik, root):
            # Allow standard Rigify MCH-foot_ik.parent.* which uses Armature constraint to root
            par = end_pb.parent
            if not (par.name.startswith("MCH-") and any(c.type == "ARMATURE" for c in par.constraints)):
                return False

    # Estimate horizontal right/left axes in armature space from leg_L -> leg_R
    # In standard Rigify (-Y forward): L is +X, R is -X, so right_arm = (-1,0,0), left_arm = (+1,0,0)
    l_pos = pbs[leg_l.end_ik].bone.head_local
    r_pos = pbs[leg_r.end_ik].bone.head_local
    span_xy = Vector((r_pos.x - l_pos.x, r_pos.y - l_pos.y, 0.0))
    if span_xy.length < 1e-4:
        return False
    right_arm = span_xy.normalized()
    left_arm = -right_arm

    # gait_synth.rs applies Euler(heel_rx, 0, 0, 'ZXY') on heel (expects local X == left_arm)
    # and Matrix.Rotation(-toe_rx, 4, 'X') on toe (expects local X == right_arm).
    for leg in (leg_l, leg_r):
        if leg.heel_ctrl and leg.heel_ctrl in pbs:
            hpb = pbs[leg.heel_ctrl]
            hx = (hpb.bone.matrix_local.to_3x3() @ Vector((1.0, 0.0, 0.0))).normalized()
            if hx.dot(left_arm) < 0.85:
                return False
            if hpb.rotation_mode not in ("ZXY", "QUATERNION", "XYZ"):
                return False
        if leg.toe_ik and leg.toe_ik in pbs:
            tpb = pbs[leg.toe_ik]
            tx = (tpb.bone.matrix_local.to_3x3() @ Vector((1.0, 0.0, 0.0))).normalized()
            if tx.dot(right_arm) < 0.85:
                return False

    # Arm FK swings are computed in world space inside gait_synth.rs, so arbitrary upper-arm
    # bone rolls are valid. Standard Rigify parents shoulder.* under ORG-spine.003 or chest/torso.
    for arm in arm_limbs:
        if arm.shoulder_ctrl and arm.shoulder_ctrl in pbs:
            spb = pbs[arm.shoulder_ctrl]
            par = spb.parent
            if par is not None and not _is_helper(par.name):
                if par.name not in (chest, torso):
                    return False

    return True


def _is_generated_rigify_candidate(arm_obj: Optional[bpy.types.Object]) -> bool:
    if arm_obj is None or arm_obj.type != "ARMATURE" or arm_obj.data is None:
        return False
    if "rig_id" in arm_obj.data or "rig_ui" in arm_obj.data:
        return True
    pbs = arm_obj.pose.bones
    for pb in pbs:
        if "IK_FK" in pb and any(k in pb for k in ("IK_Stretch", "FK_limb_follow", "IK_parent")):
            return True
    return False


def inspect_rigify_profile(arm_obj: Optional[bpy.types.Object]) -> Optional[RigifyRigProfile]:
    """Return a cached ``RigifyRigProfile`` for any generated Rigify rig (or ``None``)."""
    if not _is_generated_rigify_candidate(arm_obj):
        return None
    assert arm_obj is not None

    bones = arm_obj.data.bones
    n_bones = len(bones)
    if n_bones == 0:
        return None
    cache_key = (
        arm_obj.name,
        n_bones,
        str(arm_obj.data.get("rig_id", "")),
        bones[0].name,
        bones[n_bones // 2].name,
        bones[-1].name,
    )
    if cache_key in _PROFILE_CACHE:
        return _PROFILE_CACHE[cache_key]

    pbs = arm_obj.pose.bones
    ui_limbs, ui_parents = _parse_rig_ui_limbs(arm_obj)

    # Collect all candidate limb property bones (union of rig_ui.py and live IK_FK bones)
    prop_bone_names: list[str] = list(ui_limbs.keys())
    for pb in pbs:
        if "IK_FK" in pb and pb.name not in prop_bone_names and not _is_helper(pb.name):
            prop_bone_names.append(pb.name)

    drv_map: dict[str, list[tuple[str, str]]] = {}
    if len(ui_limbs) < len(prop_bone_names):
        drv_map = _index_rigify_drivers(arm_obj)

    z_vals = [b.head_local.z for b in bones] + [b.tail_local.z for b in bones]
    z_min = min(z_vals)
    z_max = max(z_vals)
    z_span = max(0.01, z_max - z_min)

    leg_list: list[RigifyLimbSpec] = []
    arm_list: list[RigifyLimbSpec] = []
    sub_to_end: dict[str, str] = {}
    seen_end_iks: set[str] = set()
    limb_parent_subtargets: dict[str, list[str]] = {}

    for prop_name in prop_bone_names:
        info = ui_limbs.get(prop_name)
        if info is None:
            info = _discover_limb_structural(arm_obj, prop_name, drv_map.get(prop_name, ()))
        if not info:
            continue
        p_subs = info.get("parent_subtargets") or []
        if p_subs:
            limb_parent_subtargets[prop_name] = list(p_subs)
        ctrl_bones = [b for b in info.get("ctrl_bones", ()) if b in pbs]
        if not ctrl_bones:
            continue
        end_ik = ctrl_bones[-1]
        if end_ik in seen_end_iks:
            continue
        seen_end_iks.add(end_ik)

        fk_bones = tuple(b for b in info.get("fk_bones", ()) if b in pbs)
        ik_bones = tuple(b for b in info.get("ik_bones", ()) if b in pbs)
        tail_bones = [b for b in info.get("tail_bones", ()) if b in pbs]
        extra_ctrls = [b for b in info.get("extra_ctrls", ()) if b in pbs]

        heel_ctrl = info.get("heel_control") or None
        if heel_ctrl and heel_ctrl not in pbs:
            heel_ctrl = None
        spin_ctrl = None
        for ex in extra_ctrls:
            if ex != heel_ctrl and "spin" in ex.lower():
                spin_ctrl = ex
            elif heel_ctrl is None and "heel" in ex.lower():
                heel_ctrl = ex

        toe_ik = tail_bones[0] if tail_bones else None
        upper_ik = ctrl_bones[0] if len(ctrl_bones) >= 1 else None
        pole_ctrl = ctrl_bones[1] if len(ctrl_bones) >= 3 else None

        side = _detect_side(end_ik) or _detect_side(prop_name)
        rel_z = (pbs[end_ik].bone.head_local.z - z_min) / z_span
        is_leg = (
            (heel_ctrl is not None)
            or (rel_z <= 0.30)
            or (_is_foot_like_local(end_ik) and rel_z <= 0.45)
        )

        # Fallback heel/spin/toe discovery if rig_ui.py lacked them
        if is_leg and (heel_ctrl is None or spin_ctrl is None or toe_ik is None):
            _stem, side_sfx = _split_parent_stem(prop_name)
            fh, fs, ft = _find_end_ik_subcontrols(arm_obj, end_ik, side_sfx)
            heel_ctrl = heel_ctrl or fh
            spin_ctrl = spin_ctrl or fs
            toe_ik = toe_ik or ft

        shoulder_ctrl = None if is_leg else _find_shoulder_for_arm(arm_obj, prop_name, side)
        p_info = ui_parents.get(prop_name)
        root_idx = _resolve_parent_index(p_info, "Root", 1)
        torso_idx = _resolve_parent_index(p_info, "Torso", 2)

        spec = RigifyLimbSpec(
            prop_bone=prop_name,
            side=side,
            is_leg=is_leg,
            fk_bones=fk_bones,
            ik_bones=ik_bones,
            ctrl_bones=tuple(ctrl_bones),
            end_ik=end_ik,
            pole_ctrl=pole_ctrl,
            upper_ik=upper_ik,
            heel_ctrl=heel_ctrl,
            spin_ctrl=spin_ctrl,
            toe_ik=toe_ik,
            shoulder_ctrl=shoulder_ctrl,
            root_ik_parent_index=root_idx,
            torso_ik_parent_index=torso_idx,
        )
        if is_leg:
            leg_list.append(spec)
            for sc in (heel_ctrl, spin_ctrl, toe_ik, pole_ctrl, upper_ik, prop_name, *fk_bones):
                if sc:
                    sub_to_end[sc] = end_ik
        else:
            arm_list.append(spec)

    # Spine / Root / Torso / Neck / Head / Tail / Fingers
    root_name: Optional[str] = "root" if "root" in pbs else None
    if root_name is None:
        root_cands = [
            pb
            for pb in pbs
            if pb.parent is None and not _is_helper(pb.name) and not _detect_side(pb.name)
        ]
        if root_cands:
            root_cands.sort(key=lambda b: (0 if "root" in b.name.lower() or "master" in b.name.lower() else 1, b.bone.head_local.z))
            root_name = root_cands[0].name

    torso_name: Optional[str] = None
    for pb in pbs:
        if not _is_helper(pb.name) and any(k in pb for k in ("torso_parent", "neck_follow", "head_follow")):
            torso_name = pb.name
            break
    if torso_name is None:
        for nm in ("torso", "hips", "pelvis", "cog"):
            if nm in pbs and not _is_helper(nm):
                torso_name = nm
                break

    # Patch IK parent indices from Armature SWITCH_PARENT constraint targets when rig_ui.py is absent
    def _patch_parent_indices(specs: list[RigifyLimbSpec]) -> list[RigifyLimbSpec]:
        patched: list[RigifyLimbSpec] = []
        for sp in specs:
            if sp.prop_bone in ui_parents or sp.prop_bone not in limb_parent_subtargets:
                patched.append(sp)
                continue
            psubs = limb_parent_subtargets[sp.prop_bone]
            r_idx = sp.root_ik_parent_index
            t_idx = sp.torso_ik_parent_index
            for idx, sub_bn in enumerate(psubs):
                if root_name and sub_bn == root_name:
                    r_idx = idx + 1
                if torso_name and sub_bn == torso_name:
                    t_idx = idx + 1
            if r_idx != sp.root_ik_parent_index or t_idx != sp.torso_ik_parent_index:
                patched.append(replace(sp, root_ik_parent_index=r_idx, torso_ik_parent_index=t_idx))
            else:
                patched.append(sp)
        return patched

    leg_list = _patch_parent_indices(leg_list)
    arm_list = _patch_parent_indices(arm_list)

    spine_fk_pbs = [
        pb
        for pb in pbs
        if not _is_helper(pb.name)
        and not _detect_side(pb.name)
        and (
            pb.name.lower().startswith("spine_fk")
            or ("spine" in pb.name.lower() and "fk" in pb.name.lower())
        )
    ]
    spine_fk_pbs.sort(key=lambda b: (b.bone.head_local.z, b.name))
    spine_fks = tuple(pb.name for pb in spine_fk_pbs)

    hips_name: Optional[str] = "hips" if "hips" in pbs else None
    if hips_name is None:
        for pb in pbs:
            if not _is_helper(pb.name) and not _detect_side(pb.name) and pb.name != torso_name:
                if "hips" in pb.name.lower() or "pelvis" in pb.name.lower():
                    hips_name = pb.name
                    break
    if hips_name is None and len(spine_fks) >= 2:
        hips_name = spine_fks[0]

    chest_name: Optional[str] = "chest" if "chest" in pbs else None
    if chest_name is None:
        for pb in pbs:
            if not _is_helper(pb.name) and not _detect_side(pb.name) and pb.name != torso_name:
                if "chest" in pb.name.lower() or "rib" in pb.name.lower():
                    chest_name = pb.name
                    break
    if chest_name is None and spine_fks and spine_fks[-1] != hips_name:
        chest_name = spine_fks[-1]

    neck_name: Optional[str] = "neck" if "neck" in pbs else None
    if neck_name is None:
        for pb in pbs:
            if not _is_helper(pb.name) and not _detect_side(pb.name):
                if pb.parent is not None and pb.parent.name.startswith("MCH-ROT-neck"):
                    neck_name = pb.name
                    break
                if "neck" in pb.name.lower() and "tweak" not in pb.name.lower() and "bend" not in pb.name.lower():
                    neck_name = pb.name

    head_name: Optional[str] = "head" if "head" in pbs else None
    if head_name is None:
        for pb in pbs:
            if not _is_helper(pb.name) and not _detect_side(pb.name):
                if pb.parent is not None and pb.parent.name.startswith("MCH-ROT-head"):
                    head_name = pb.name
                    break
                if pb.name.lower() == "head" or ("head" in pb.name.lower() and "forehead" not in pb.name.lower() and "tweak" not in pb.name.lower()):
                    head_name = pb.name

    tail_ctrls = tuple(
        pb.name
        for pb in pbs
        if not _is_helper(pb.name) and "tail_master" in pb.name.lower()
    )

    finger_bones: dict[tuple[str, str, int], str] = {}
    master_finger_bones: dict[tuple[str, str, int], str] = {}
    for pb in pbs:
        if _is_helper(pb.name):
            continue
        side = _detect_side(pb.name)
        if side not in ("L", "R"):
            continue
        is_master = "master" in pb.name.lower()
        target_dict = master_finger_bones if is_master else finger_bones
        for canon_f, pat in _FINGER_NAME_PATTERNS:
            if pat.search(pb.name):
                m_seg = _SEG_NUM_RE.search(pb.name)
                if m_seg:
                    seg_idx = int(m_seg.group(1))
                    if (side, canon_f, seg_idx) not in target_dict:
                        target_dict[(side, canon_f, seg_idx)] = pb.name
                break
    for fkey, fname in master_finger_bones.items():
        if fkey not in finger_bones:
            finger_bones[fkey] = fname

    # Sort legs front-to-back (-Y forward approx via head_local.y ascending), then L before R
    def _leg_sort_key(sp: RigifyLimbSpec):
        pos = pbs[sp.end_ik].bone.head_local
        side_ord = 0 if sp.side == "L" else (1 if sp.side == "R" else 2)
        return (round(pos.y, 2), side_ord, -pos.x, sp.end_ik)

    leg_list.sort(key=_leg_sort_key)
    arm_list.sort(key=lambda sp: (-round(pbs[sp.end_ik].bone.head_local.z, 2), 0 if sp.side == "L" else 1, sp.end_ik))

    leg_limbs = tuple(leg_list)
    arm_limbs = tuple(arm_list)
    is_biped = len(leg_limbs) == 2 and root_name is not None
    is_canon = _detect_canonical_22_layout(
        arm_obj,
        root_name,
        torso_name,
        hips_name,
        chest_name,
        neck_name,
        head_name,
        leg_limbs,
        arm_limbs,
    )

    profile = RigifyRigProfile(
        armature_name=arm_obj.name,
        root=root_name,
        torso=torso_name,
        hips=hips_name,
        chest=chest_name,
        spine_fks=spine_fks,
        neck=neck_name,
        head=head_name,
        tail_ctrls=tail_ctrls,
        leg_limbs=leg_limbs,
        arm_limbs=arm_limbs,
        finger_bones=finger_bones,
        is_biped=is_biped,
        is_canonical_22_layout=is_canon,
        subcontrol_to_end_ik=sub_to_end,
    )
    if len(_PROFILE_CACHE) > 128:
        _PROFILE_CACHE.clear()
    _PROFILE_CACHE[cache_key] = profile
    return profile


def set_rigify_custom_prop_safe(pb: bpy.types.PoseBone, key: str, val) -> None:
    """Assign ``key`` on ``pb`` matching existing IDProperty type (bool/int/float)."""
    if key not in pb:
        return
    try:
        cur = pb[key]
        if isinstance(cur, bool):
            pb[key] = bool(val)
        elif isinstance(cur, int):
            pb[key] = int(round(float(val)))
        else:
            pb[key] = float(val)
    except Exception:
        pass


def configure_profile_limb_switches(
    arm_obj: bpy.types.Object,
    profile: RigifyRigProfile,
    channelbag,
    frames: list[float],
    arm_mode: str = "FK_SWING",
    disable_ik_stretch: bool = True,
    write_fcurves: bool = True,
    return_specs: bool = False,
    action: Optional[bpy.types.Action] = None,
    set_leg_pole_vector: Optional[bool] = None,
):
    """Set and key ``CONSTANT`` IK/FK, parent, pole_vector, and IK_Stretch props across any Rigify profile."""
    written_keys: set[tuple[str, int]] = set()
    prop_specs: list[tuple[str, int, str, float]] = []
    if not frames:
        return (written_keys, prop_specs) if return_specs else written_keys

    pv_tag = "none" if set_leg_pole_vector is None else str(int(bool(set_leg_pole_vector)))
    sw_sig = f"{arm_mode}:{int(disable_ik_stretch)}:{pv_tag}"
    need_rig_set = action is None or action.get("_fw_rigify_sw_sig") != sw_sig
    if need_rig_set:
        library_rigs.ensure_rigify_props_overridable(arm_obj)

    pbs = arm_obj.pose.bones
    first_f = [frames[0], frames[-1]] if len(frames) > 1 else [frames[0]]

    def _emit(pb, key: str, val) -> None:
        if key not in pb:
            return
        if need_rig_set:
            set_rigify_custom_prop_safe(pb, key, val)
        fval = 1.0 if (isinstance(val, bool) and val) else (0.0 if isinstance(val, bool) else float(val))
        dp = compat.pose_bone_data_path(pb.name, f'["{key}"]')
        written_keys.add((dp, 0))
        prop_specs.append((dp, 0, pb.name, fval))
        if write_fcurves and channelbag is not None:
            compat.write_fcurve_samples(
                channelbag,
                dp,
                0,
                first_f,
                [fval] * len(first_f),
                group_name=pb.name,
                interpolation="CONSTANT",
            )

    for leg in profile.leg_limbs:
        tp = pbs.get(leg.prop_bone)
        if tp is None:
            continue
        _emit(tp, "IK_FK", 0.0)
        _emit(tp, "IK_parent", int(leg.root_ik_parent_index))
        _emit(tp, "IK_Stretch", 0.0 if disable_ik_stretch else 1.0)
        if set_leg_pole_vector is not None:
            _emit(tp, "pole_vector", bool(set_leg_pole_vector))

    if arm_mode in ("FK_SWING", "IK_SWING"):
        ik_fk_val = 1.0 if arm_mode == "FK_SWING" else 0.0
        for arm in profile.arm_limbs:
            ap = pbs.get(arm.prop_bone)
            if ap is None:
                continue
            _emit(ap, "IK_FK", ik_fk_val)
            if arm_mode == "IK_SWING":
                _emit(ap, "IK_parent", int(arm.torso_ik_parent_index))

    if need_rig_set:
        reset_names: list[str] = []
        if arm_mode in ("KEEP", "IK_SWING"):
            for arm in profile.arm_limbs:
                if arm.shoulder_ctrl:
                    reset_names.append(arm.shoulder_ctrl)
                reset_names.extend(arm.fk_bones)
        if arm_mode in ("KEEP", "FK_SWING"):
            for arm in profile.arm_limbs:
                reset_names.append(arm.end_ik)
        id4 = Matrix.Identity(4)
        for bname in reset_names:
            rpb = pbs.get(bname)
            if rpb is not None:
                try:
                    rpb.matrix_basis = id4
                except Exception:
                    pass

    if action is not None and need_rig_set:
        action["_fw_rigify_sw_sig"] = sw_sig

    if return_specs:
        return written_keys, prop_specs
    return written_keys
