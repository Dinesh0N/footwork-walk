# SPDX-License-Identifier: GPL-3.0-or-later
"""Linked rig & Library Override conversion helpers for Blender 5.0–5.3."""

from __future__ import annotations

from typing import Optional

import bpy
from mathutils import Matrix, Vector

from . import rig_analyzer


_RIGIFY_OVERRIDE_PROPS = (
    "IK_FK",
    "IK_Stretch",
    "IK_parent",
    "pole_vector",
    "pole_parent",
    "FK_limb_follow",
    "neck_follow",
    "head_follow",
    "torso_parent",
)

_RIGIFY_OVERRIDE_BONES = (
    "root",
    "torso",
    "neck",
    "head",
    "thigh_parent.L",
    "thigh_parent.R",
    "upper_arm_parent.L",
    "upper_arm_parent.R",
)


def find_armature_in_collection(
    collection: Optional[bpy.types.Collection],
) -> Optional[bpy.types.Object]:
    """Return the primary Rigify or largest armature inside ``collection`` hierarchy."""
    if collection is None:
        return None
    arms = [o for o in collection.all_objects if o.type == "ARMATURE"]
    if not arms:
        return None
    for a in arms:
        if rig_analyzer.is_rigify_rig(a):
            return a
    arms.sort(key=lambda o: len(o.data.bones) if o.data is not None else 0, reverse=True)
    return arms[0]


def find_armature_in_linked_instance(
    obj: Optional[bpy.types.Object],
) -> Optional[bpy.types.Object]:
    """Return the armature referenced inside a Collection Instance Empty."""
    if obj is None or obj.type != "EMPTY":
        return None
    if getattr(obj, "instance_type", "") != "COLLECTION" or obj.instance_collection is None:
        return None
    return find_armature_in_collection(obj.instance_collection)


def inspect_rig_link_status(obj: Optional[bpy.types.Object]) -> dict:
    """Inspect whether ``obj`` is local, a linked collection instance, linked armature, or override."""
    if obj is None:
        return {
            "kind": "UNSUPPORTED",
            "armature": None,
            "library_filepath": "",
            "needs_override": False,
            "is_linked_instance": False,
            "is_linked_armature": False,
            "is_override": False,
            "label": "No Object Selected",
        }

    if obj.type == "EMPTY" and getattr(obj, "instance_type", "") == "COLLECTION":
        lcol = obj.instance_collection
        arm = find_armature_in_collection(lcol)
        if arm is not None:
            lib_fp = ""
            if lcol.library is not None:
                lib_fp = lcol.library.filepath
            elif arm.library is not None:
                lib_fp = arm.library.filepath
            return {
                "kind": "LINKED_INSTANCE",
                "armature": arm,
                "library_filepath": lib_fp,
                "needs_override": True,
                "is_linked_instance": True,
                "is_linked_armature": False,
                "is_override": False,
                "label": f"Linked Collection ({lcol.name})",
            }

    if obj.type == "ARMATURE":
        if obj.library is not None:
            return {
                "kind": "LINKED_ARMATURE",
                "armature": obj,
                "library_filepath": obj.library.filepath,
                "needs_override": True,
                "is_linked_instance": False,
                "is_linked_armature": True,
                "is_override": False,
                "label": f"Linked Armature ({obj.library.name})",
            }
        ov = getattr(obj, "override_library", None)
        if ov is not None:
            lib_fp = ov.reference.library.filepath if (ov.reference and ov.reference.library) else ""
            if getattr(ov, "is_system_override", False):
                return {
                    "kind": "SYSTEM_OVERRIDE",
                    "armature": obj,
                    "library_filepath": lib_fp,
                    "needs_override": True,
                    "is_linked_instance": False,
                    "is_linked_armature": False,
                    "is_override": True,
                    "label": "System Override Armature",
                }
            return {
                "kind": "EDITABLE_OVERRIDE",
                "armature": obj,
                "library_filepath": lib_fp,
                "needs_override": False,
                "is_linked_instance": False,
                "is_linked_armature": False,
                "is_override": True,
                "label": "Library Override Rig (Editable)",
            }
        return {
            "kind": "LOCAL_ARMATURE",
            "armature": obj,
            "library_filepath": "",
            "needs_override": False,
            "is_linked_instance": False,
            "is_linked_armature": False,
            "is_override": False,
            "label": "Local Armature",
        }

    return {
        "kind": "UNSUPPORTED",
        "armature": None,
        "library_filepath": "",
        "needs_override": False,
        "is_linked_instance": False,
        "is_linked_armature": False,
        "is_override": False,
        "label": "Not a Rig / Linked Instance",
    }


def _clear_system_override_flag(obj: Optional[bpy.types.Object]) -> None:
    if obj is None:
        return
    ov = getattr(obj, "override_library", None)
    if ov is not None:
        try:
            ov.is_system_override = False
        except Exception:
            pass
    for ch in getattr(obj, "children", ()):
        _clear_system_override_flag(ch)


def ensure_rigify_props_overridable(arm_obj: Optional[bpy.types.Object]) -> None:
    """Mark Rigify FK/IK switch custom properties overridable on override armatures."""
    if arm_obj is None or arm_obj.type != "ARMATURE":
        return
    ov = getattr(arm_obj, "override_library", None)
    if ov is None:
        return

    _clear_system_override_flag(arm_obj)
    if getattr(ov, "hierarchy_root", None) is not None:
        _clear_system_override_flag(ov.hierarchy_root)

    pbs = arm_obj.pose.bones
    for bname in _RIGIFY_OVERRIDE_BONES:
        pb = pbs.get(bname)
        if pb is None:
            continue
        for prop_key in _RIGIFY_OVERRIDE_PROPS:
            if prop_key not in pb:
                continue
            try:
                pb.property_overridable_library_set(f'["{prop_key}"]', True)
            except Exception:
                pass


def _select_only_object(context: bpy.types.Context, obj: bpy.types.Object) -> None:
    try:
        for o in list(context.view_layer.objects):
            o.select_set(o == obj)
    except Exception:
        try:
            obj.select_set(True)
        except Exception:
            pass
    try:
        context.view_layer.objects.active = obj
    except Exception:
        pass


def ensure_editable_armature(
    context: bpy.types.Context,
    obj: Optional[bpy.types.Object],
) -> Optional[bpy.types.Object]:
    """Ensure ``obj`` resolves to an editable local or Library Override Armature."""
    if obj is None:
        return None
    status = inspect_rig_link_status(obj)
    kind = status["kind"]

    if kind == "LOCAL_ARMATURE":
        return obj

    if kind in ("SYSTEM_OVERRIDE", "EDITABLE_OVERRIDE"):
        ensure_rigify_props_overridable(obj)
        _select_only_object(context, obj)
        return obj

    scene = context.scene
    view_layer = context.view_layer

    if kind == "LINKED_INSTANCE":
        lcol = obj.instance_collection
        if lcol is None:
            return None
        inst_offset = Vector(getattr(lcol, "instance_offset", (0.0, 0.0, 0.0)))
        inst_xf = obj.matrix_world.copy() @ Matrix.Translation(-inst_offset)
        before_ov_cols = {
            c.name for c in bpy.data.collections if getattr(c, "override_library", None) is not None
        }

        ov_col = None
        try:
            ov_col = lcol.override_hierarchy_create(
                scene,
                view_layer,
                reference=obj,
                do_fully_editable=True,
            )
        except TypeError:
            ov_col = lcol.override_hierarchy_create(scene, view_layer, reference=obj)

        if ov_col is None or not isinstance(ov_col, bpy.types.Collection):
            for c in bpy.data.collections:
                if (
                    c.name not in before_ov_cols
                    and getattr(c, "override_library", None) is not None
                    and c.override_library.reference == lcol
                ):
                    ov_col = c
                    break

        if ov_col is None:
            return None

        col_objs = list(ov_col.all_objects)
        col_obj_set = set(col_objs)
        for o in col_objs:
            _clear_system_override_flag(o)
        if getattr(ov_col, "override_library", None) is not None:
            try:
                ov_col.override_library.is_system_override = False
            except Exception:
                pass

        for o in col_objs:
            if o.parent is None or o.parent not in col_obj_set:
                try:
                    o.matrix_world = inst_xf @ o.matrix_world
                except Exception:
                    pass

        try:
            bpy.data.objects.remove(obj, do_unlink=True)
        except Exception:
            for uc in list(obj.users_collection):
                try:
                    uc.objects.unlink(obj)
                except Exception:
                    pass

        ov_arm = find_armature_in_collection(ov_col)
        if ov_arm is None:
            return None

        ensure_rigify_props_overridable(ov_arm)
        try:
            view_layer.update()
        except Exception:
            pass
        _select_only_object(context, ov_arm)
        return ov_arm

    if kind == "LINKED_ARMATURE":
        orig_mw = obj.matrix_world.copy()
        orig_cols = list(obj.users_collection)
        before_ov_arms = {
            o.name
            for o in bpy.data.objects
            if o.type == "ARMATURE" and getattr(o, "override_library", None) is not None
        }

        ov_arm = None
        try:
            ov_arm = obj.override_hierarchy_create(
                scene,
                view_layer,
                do_fully_editable=True,
            )
        except TypeError:
            ov_arm = obj.override_hierarchy_create(scene, view_layer)

        if ov_arm is None or ov_arm.type != "ARMATURE":
            for o in bpy.data.objects:
                if (
                    o.name not in before_ov_arms
                    and o.type == "ARMATURE"
                    and getattr(o, "override_library", None) is not None
                    and o.override_library.reference == obj
                ):
                    ov_arm = o
                    break

        if ov_arm is None:
            return None

        _clear_system_override_flag(ov_arm)
        try:
            ov_arm.matrix_world = orig_mw
        except Exception:
            pass

        for c in orig_cols:
            if obj.name in c.objects:
                try:
                    c.objects.unlink(obj)
                except Exception:
                    pass

        ensure_rigify_props_overridable(ov_arm)
        try:
            view_layer.update()
        except Exception:
            pass
        _select_only_object(context, ov_arm)
        return ov_arm

    return None
