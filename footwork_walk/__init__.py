# SPDX-License-Identifier: GPL-3.0-or-later
"""FootWork Walk Path — Blender 5.3 extension for zero-slide path locomotion."""

from __future__ import annotations

import bpy

from . import live_handlers, operators, properties, ui


CLASSES = (
    *properties.CLASSES,
    *operators.CLASSES,
    *ui.CLASSES,
)

_register_classes, _unregister_classes = bpy.utils.register_classes_factory(CLASSES)


def register() -> None:
    _register_classes()
    bpy.types.Scene.footwork_state = bpy.props.PointerProperty(
        type=properties.FootWorkSceneState
    )
    live_handlers.register()


def unregister() -> None:
    live_handlers.unregister()
    if hasattr(bpy.types.Scene, "footwork_state"):
        del bpy.types.Scene.footwork_state
    _unregister_classes()


if __name__ == "__main__":
    register()
