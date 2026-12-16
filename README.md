# FootWork Walk Path — Blender 5.3 Extension

A complete Blender 5.0–5.3 Extension (`footwork_walk`) for making **Rigify Human rigs, bipeds, quadrupeds (horses), and multi-legged creatures** walk along editable 3D paths with **zero foot sliding** on curves, slopes, stairs, and terrain meshes.

## Installation (Blender 5.3)

1. Open **Blender 5.3**.
2. Go to **Edit → Preferences → Get Extensions** (or **Add-ons**).
3. Click the top-right dropdown (`⌄`) → **Install from Disk...**.
4. Select `footwork_walk-1.0.0.zip` (also at `dist/footwork_walk-1.0.0.zip`).
5. Ensure **FootWork Walk Path** is enabled.

Alternatively, via CLI:
```bash
blender --command extension install-file -r user_default --enable footwork_walk-1.0.0.zip
```

## Quick Start (1-Click & Rigify Human Workflow)

1. Open the **3D Viewport Sidebar (`N`) → `FootWork`** tab.
2. Choose one of two starting paths:
   - **Rigify Meta-Rig or Generated Rigify Human Rig**: Select an un-generated Rigify Human Meta-Rig (shows **Generate Rigify Rig & Walk Path**) or a generated Rigify rig (`foot_ik.L`/`foot_ik.R` or sub-controls such as `foot_heel_ik`/`foot_spin_ik` + `torso`/`root`, auto-normalized cleanly).
   - **Any Custom Biped / Quadruped / Creature IK Rig**: In **Pose Mode**, select the **IK feet / hooves / paws** and Shift-select the **Root** control bone last (any selection order is auto-classified).
3. Click **Create Walk Path** (or **Draw Walk Path** to sketch freehand directly in the viewport):
   - Existing walk cycles are preserved non-destructively (`source_action`) while upper-body/spine/arm/tail animation loops cleanly across the path.
   - If the rig has no walk animation yet, a procedural gait cycle is generated automatically — for **Rigify Human**, this configures FK/IK arm lowering and opposing swing, `IK_Stretch = 0.0` non-stretching legs, heel-strike to push-off `foot_heel_ik` rocker roll, geometric crouch prevention, and chest/hip counter-motion.
4. Click **Edit Path Curve** to reshape the route in Curve Edit Mode — the walk re-solves live with zero foot sliding.

> Want to test right away? Click **Spawn Rigify Human**, **Demo Biped**, or **Demo Horse** in the `FootWork` panel.

## Core & Advanced Features

- **Blender 5.0–5.3 Slotted Action & Channelbag API**: Native `ActionSlot` + `ActionChannelbag` storage (zero legacy `action.fcurves` or `bgl`), Vulkan-safe `gpu` 3D Viewport overlay for footsteps and event markers, and read-only `PropertyGroup.name` safety.
- **Zero-Slide World-Space Foot Pinning**: Locks planted feet in world space (`< 0.001 mm` evaluated depsgraph drift) with C² quintic Hermite swing blending and heel/toe roll preservation across Bezier, `POLY`, and `NURBS` (open or cyclic) paths.
- **Draw Walk Path Mode** (`FootWork` Main Panel): Freehand viewport stroke tool that raycasts onto scene meshes (skipping the character hierarchy) or ground plane, smooths and simplifies the polyline with Ramer-Douglas-Peucker, builds an editable Bezier curve, auto-binds hit terrain meshes, and solves the walk immediately.
- **Speed Ramps, Pauses & Keyframeable Speed** (`Speed Ramps, Pauses & Gait Events` subpanel):
  - Keyframeable `Speed Scale` evaluated smoothly over time via timeline F-curves.
  - `Start Delay`, `Ease-In Frames`, `Brake Distance`, and `Stop Before End`.
  - Event list (`Pause & Idle`, `Speed Change`) with 1-click **At Playhead** placement and 3D Viewport diamond markers.
- **Gait Blending Along the Path** (`GAIT` path events): Seamlessly transition between `Walk`, `Strut`, `Run`, `Sneak`, `Quad Walk`, `Quad Trot`, `Creature Alternating`, or any `Custom Action` at chosen path fractions with blended contact detection, stride/lift interpolation, and upper-body/quaternion F-curve blending.
- **Facing, Backwards, Strafe & Turn-in-Place** (`Facing, Strafe & Turn-in-Place` subpanel + `FACING` events): Walk `Forward`, `Backward`, `Strafe Left`, `Strafe Right`, or a keyframeable `Custom Angle` (changing facing mid-path via events), plus automatic sharp-corner **Turn In Place** with in-place pivot stepping (`Corner Angle`, `Pivot Speed`).
- **Stairs & Step-Up Detection** (`Stairs & Step-Up Detection` subpanel): Samples the full heel-to-toe footprint so feet snap cleanly onto stair treads, computes early step-up trajectories and tilted toe/heel edge clearance during swing (`Edge Clearance`, `Foot Length`), and smooths body height (`Body Height Smoothing`).
- **Look-At Target** (`Look-At Target` subpanel): Smoothly aims `chest`, `neck`, and `head` yaw/pitch toward a static or animated target object with max turn clamping, behind-back cosine fade, and keyframeable `Look Influence` (triggers live updates when the target moves).
- **Multi-Character Crowds** (`Multi-Character Crowd` subpanel): Duplicate a character setup along the same path in **Single File**, **Parallel Lanes**, or **Column & Row Grid** formations with configurable spacing, lane offsets, de-synced cycle `Phase Offset`, subtle speed variation, and 1-click **Update All Characters**.
- **Non-Destructive Bake & Restore**: One-click **Exact Depsgraph Solve**, **Bake & Reduce Keys** (glTF-ready RDP keyframe simplification), and **Restore Original Walk**.

## Verification

Run the automated headless verification suite against Blender 5.3.1:
```bash
blender -b --factory-startup --python-exit-code 1 -P tests/test_footwork_53.py
```

Verified test coverage (**Lifecycle + Tests A–O**, all passing with `0.0000–0.0010 mm` max stance drift):
- **Lifecycle**: Double `register()` / `unregister()` symmetry with zero leaked properties.
- **Tests A–F**: 1-click Biped, root-parented `FOLLOWS_ROOT` 3D S-curve & upper-body preservation, Horse 4-beat quadruped & reverse bone selection, terrain mesh raycasting, non-destructive restore/bake/RDP reduction + GLB export, cyclic `NURBS`/`POLY`/Euler continuity & UI RNA/operator verification.
- **Tests G–H**: Full 706-bone **Rigify Human** workflow (`IK_Stretch = 0.0`, FK/IK arm swing, `foot_heel_ik` strike/peel settle, `< 0.001 mm` drift, sub-foot/torso normalization, and direct Meta-Rig auto-conversion).
- **Tests I–O**: Speed ramps/pauses/keyframed `speed_scale`, Walk→Run→Sneak gait blending (Biped & Rigify), Backward/Strafe/90° Turn-in-Place, Stairs tread snapping & 0.00mm swing clearance, Look-At head/neck/chest tracking, Parallel-Lane & Single-File Crowds, and `apply_drawn_path` viewport curve creation.
