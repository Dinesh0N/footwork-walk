# FootWork Walk Path — Blender 5.3 Extension (`v2.1.0`)

A complete Blender 5.0–5.3 Extension (`footwork_walk`) for making **Rigify Human rigs, Linked/Override rigs, bipeds, quadrupeds (horses), and multi-legged creatures** walk along editable 3D paths with **zero foot sliding** on curves, slopes, stairs, and terrain meshes — accelerated by a **native Rust backend (`libfootwork_core`)** with **100% real-time live input updates**.

## Performance Highlights (`v2.1.0`)

- **115.1× faster walk solving**: `5.427 ms` mean (`5.180 ms` min) vs. `624.73 ms` pure-Python baseline on a 240-frame, 706-bone **Rigify Human** rig over a 3,200-triangle terrain mesh with Stair Detection, `Walk → Run` gait blending, and Look-At target tracking.
- **Full Real-Time Live Editing**: `10.54 ms` mean (`11.64 ms` max) end-to-end procedural Rigify gait regeneration + 240-frame world-space solve on live slider drags — synchronous Rust solves preserve Blender's native `Ctrl+Z` Undo stack while immediately updating pose, viewport, and animation editors.
- **Zero Foot Sliding**: `0.0000–0.0011 mm` max evaluated depsgraph stance drift across all 22 automated verification suites, with automatic pure-Python fallback if a matching native binary is unavailable.

## Installation (Blender 5.3)

1. Open **Blender 5.3**.
2. Go to **Edit → Preferences → Get Extensions** (or **Add-ons**).
3. Click the top-right dropdown (`⌄`) → **Install from Disk...**.
4. Select `footwork_walk-2.1.0.zip` (also at `dist/footwork_walk-2.1.0.zip`).
5. Ensure **FootWork Walk Path** is enabled.

Alternatively, via CLI:
```bash
blender --command extension install-file -r user_default --enable footwork_walk-2.1.0.zip
```

## Quick Start (Local, Linked & Rigify Human Workflow)

1. Open the **3D Viewport Sidebar (`N`) → `FootWork`** tab.
2. Choose one starting workflow:
   - **Linked Character Collection Instance / Linked Armature**: Select the linked instance or linked rig and click **Make Override & Walk Path** — FootWork converts it into a clean editable Library Override hierarchy (preserving world placement and unlocking Rigify FK/IK custom properties), keeps linked actions immutable, and sets up the walk path immediately.
   - **Rigify Meta-Rig or Generated Rigify Human Rig**: Select an un-generated Rigify Human Meta-Rig (shows **Generate Rigify Rig & Walk Path**) or a generated Rigify rig (`foot_ik.L`/`foot_ik.R` or sub-controls such as `foot_heel_ik`/`foot_spin_ik` + `torso`/`root`, auto-normalized cleanly).
   - **Any Custom Biped / Quadruped / Creature IK Rig**: In **Pose Mode**, select the **IK feet / hooves / paws** and Shift-select the **Root** control bone last (any selection order is auto-classified).
3. Click **Create Walk Path** (or **Draw Path** to sketch freehand directly in the viewport):
   - Existing walk cycles are preserved non-destructively (`source_action`) while upper-body/spine/arm/tail animation loops cleanly across the path.
   - If the rig has no walk animation yet, a procedural gait cycle is synthesized — for **Rigify Human**, this configures FK/IK arm lowering and opposing swing, `IK_Stretch = 0.0` non-stretching legs, heel-strike to push-off `foot_heel_ik` rocker roll, geometric crouch prevention, and chest/hip counter-motion.
4. Pick a 1-click **Walk Style Preset** or **Path Shape Preset**, click **Edit Path Curve**, or drag any Biomechanics, Timing, Terrain, Facing, Look-At, or Crowd control — **every single input updates live in real time**.

> Want to test right away? Click **Spawn Rigify Human**, **Demo Biped**, or **Demo Horse** in the `FootWork` panel.

## What's New in `v2.1.0`

- **100% Real-Time Live Inputs Everywhere**: Every slider, enum, toggle, bone/action/object pointer, foot slot, path event, curve edit, modifier-evaluated terrain mesh, look-at target, armature transform, and scene timeline range (`use_scene_frame_range`) triggers instant synchronous Rust re-solves (preserving `Ctrl+Z` Undo), immediate `OBJECT`/`DATA`/`TIME` depsgraph refreshes, multi-editor redraw (`VIEW_3D`, `DOPESHEET_EDITOR`, `GRAPH_EDITOR`, `NLA_EDITOR`, `PROPERTIES`), and an automatic `save_pre` F-curve flush so deferred source action writes always persist cleanly into `.blend` files.
- **Rearranged Studio Sidebar UX (`ui.py`)**:
  - **Command Center (`FootWork Walk Path`)**: Rust `v2.1` latency badge with compact `Live` and `Steps` toggles, context-aware Meta-Rig/Linked Override onboarding, 1-click `Create Walk Path` + `Draw Path`, Character Switcher with quick `Rig`/`Path` selection & `Remove Setup`, **Path Quick-Edit & Presets Card** (`Reverse`, `Smooth`, `Subdiv`, `Loop`, `Snap`), and compact telemetry footer (`Len`, `Steps`, `Slide`).
  - **1. Walk Style & Biomechanics** *(open)* — style presets, core stride/posture, Rigify controls, naturalness & pinning, source action.
  - **2. Speed, Timing & Path Events** *(open)* — path/timeline, `Fit Timeline to Walk`, easing, and path event inspector.
  - **3. Terrain, Slopes & Stairs** — ground mode/offset, slope response, and stair step-up detection.
  - **4. Facing, Turns & Look-At** — facing mode, banking, corner turn-in-place, and head/neck/chest look-at tracking.
  - **5. Multi-Character Crowd** — lane/phase offsets, `Sync Crowd Live` (expanded to all gait & solve settings), and formation spawner.
  - **6. Rig Controls, NLA & Bake** — rig/foot slot mapping, NLA `FootWork_Base` + additive acting layer, exact depsgraph solve, key reduction, restore, and demo rig spawners.
- **1-Click Walk Style Presets & Path Tools (`operators.py`)**:
  - **Walk Style Presets**: `Casual`, `Energetic`, `Sneaky`, `Heavy`, `Strut`, `Run` (automatically scaled to rig leg height) + `Reset Gait Defaults`.
  - **Path Shape Presets**: `Line`, `S-Curve`, `90° Turn`, `U-Turn`, `Circle Loop`, `Figure-8 Loop`.
  - **Path & Timeline Utilities**: Exact De Casteljau `Subdivide`, `Loop` (`use_cyclic_u`) toggle, `Fit Timeline to Walk`, `Select Rig/Path`, and `Remove Setup`.
- **New Biomechanics & Organic Naturalness Controls**:
  - `crouch_offset`: Vertical posture adjustment (crouch lower / stand taller) for both Rigify and generic rigs.
  - `spine_twist_amount`: Multiplier on counter-rotating hip and chest yaw twist.
  - `elbow_bend_deg`: Additional base elbow bend offset for Rigify FK arms.
  - `ground_offset`: Global vertical height offset for thick footwear, rugs, or raised floors.
  - `organic_variation` + `variation_seed`: Deterministic SplitMix64 foot placement & yaw micro-variation per stance (unique seed per crowd member) with zero added foot slide.
- **Bug Fixes**:
  - Proportional `hip_bob` / `hip_sway` scaling so setting `0.0` eliminates oscillation cleanly (`0.0000 m`).
  - `torso_lean_deg` now offsets non-walk presets (e.g., `BIPED_RUN`, `BIPED_SNEAK`, `HUMAN_STRUT`).
  - Switching `rigify_arm_mode` cleanly resets orphaned FK/IK arm pose bones.
  - Real `±0.30 m` terrain slope sampling for `slope_lean_amount` (supporting negative lean values) and evaluated depsgraph modifier support in terrain caching.
  - `FIT_RANGE` 20-step bisection solver preserving pauses, speed/gait events, start delay, ease-in, braking, and `end_offset`.
  - Multi-setup curve-edit re-solving, `view_layer.objects` safety for linked/hidden scenes, and preset-preserving dirty flush for `FW_Gait_*` variant actions.

## Core Studio Features

- **Native Rust Compute Engine (`rust/footwork_core`)**: `cdylib` (`ABI 200`) executing curve arc-length/curvature sampling, mesh BVH/spatial grid terrain projection, Rigify and generic walk cycle synthesis, zero-slide stance pinning, crossover collision guard, multi-gait blending, Look-At solving, and path smoothing natively in Rust with automatic Python fallback.
- **Linked & Library-Override Rig Support (`library_rigs.py`)**: 1-click **Make Override & Walk Path** (`footwork.make_override_and_walk`) handling Linked Collection Instances, Linked Armatures, and System Overrides, plus editable override crowd duplication.
- **Non-Destructive NLA & Additive Acting Layers**: **Push Walk to NLA Strip** (`footwork.push_to_nla`) / `use_nla_layer` stacks solved walks on a `FootWork_Base` NLA track with an optional `Additive Acting Layer` (`acting_action`) composited via Blender's quaternion-safe `COMBINE` blend mode.
- **Slope Biomechanics, Terrain Foot Conforming, Impact Cushion & Crossover Guard**: `adaptive_slope_speed`, `slope_lean_amount`, `terrain_foot_conform`, `step_impact_weight`, and `prevent_foot_collision` + `min_foot_separation`.
- **Live Crowd Sync (`Multi-Character Crowd`)**: Duplicate local or overridden rigs in **Single File**, **Parallel Lanes**, or **Grid** formations with `sync_crowd_live` propagating shared live gait and solver settings in real time.
- **Blender 5.0–5.3 Slotted Action & Channelbag API**: Native `ActionSlot` + `ActionChannelbag` storage, Vulkan-safe `gpu` 3D Viewport overlay, speed ramps, pauses, keyframeable `speed_scale`, `GAIT` blending, Backward/Strafe/Turn-in-Place, Stairs & Step-Up Detection, Look-At Target tracking, Bake & Reduce Keys, and glTF 2.0 `.glb` export.

## Building & Testing the Native Rust Core

Linux `x86_64` binary (`footwork_walk/bin/libfootwork_core.so`) is pre-bundled. To rebuild or run Rust unit tests locally:
```bash
cd rust/footwork_core
cargo test --release
cargo build --release
cp target/release/libfootwork_core.so ../../footwork_walk/bin/libfootwork_core.so
```
Windows (`.dll`) and macOS (`.dylib`) builds are also automated via `.github/workflows/build-rust.yml`.

## Verification

Run the automated headless verification suite against Blender 5.3.1:
```bash
blender -b --factory-startup --python-exit-code 1 -P tests/test_footwork_53.py
```

Verified test coverage (**Lifecycle + Tests A–U**, all **22 suites** passing with `0.0000–0.0011 mm` max evaluated stance drift):
- **Lifecycle**: Double `register()` / `unregister()` symmetry with zero leaked Scene properties.
- **Tests A–F**: 1-click Biped, root-parented `FOLLOWS_ROOT` 3D S-curve & upper-body preservation, Horse 4-beat quadruped & reverse bone selection, terrain mesh raycasting, non-destructive restore/bake/RDP reduction + GLB export, cyclic `NURBS`/`POLY`/Euler continuity & UI RNA/operator AST verification.
- **Tests G–H**: Full 706-bone **Rigify Human** workflow (`IK_Stretch = 0.0`, FK/IK arm swing, `foot_heel_ik` strike/peel settle, sub-foot/torso normalization, and direct Meta-Rig auto-conversion).
- **Tests I–O**: Speed ramps/pauses/keyframed `speed_scale`, Walk→Run→Sneak gait blending (Biped & Rigify), Backward/Strafe/90° Turn-in-Place, Stairs tread snapping & `0.00 mm` swing clearance, Look-At head/neck/chest tracking, Parallel-Lane & Single-File Crowds, and `Draw Walk Path`.
- **Test P**: **Rust Native Benchmark & Real-Time Sliders** — `5.427 ms` mean (`5.180 ms` min, `115.1×` vs `624.73 ms` Python baseline), `10.54 ms` live slider mean (`11.64 ms` max), `0.0010 mm` evaluated stance drift.
- **Test Q**: **Linked Collection Instances & Library Overrides** — auto-override preservation of world origin & FK/IK switches, linked library action immutability, override crowds & `sync_crowd_live`, `0.0010–0.0011 mm` drift.
- **Test R**: **NLA `FootWork_Base` + Additive Acting Layer & Path Utilities** — `+31.5°` quaternion `COMBINE` blend, `FootWork_Base` strip, `reverse_path`, `snap_path_to_ground`, `smooth_path`, `0.0000 mm` drift.
- **Test S**: **Adaptive Slope Speed/Lean/Conform, Impact Cushion & Foot Collision Guard** — uphill travel `4.74 → 2.40 m`, `8.9°` conform pitch & `9.0°` lean, `11.8 mm` heel-strike cushion dip, `0.087 → 0.240 m` crossover separation guard, `0.0005 mm` drift.
- **Test T**: **All Inputs Real-Time Live, New Biomechanics & Bug Fixes** — `crouch_offset` (`0.150 m`), `hip_bob=0` span (`0.0000 m`), `BIPED_RUN` `torso_lean_deg` delta (`27.0°`), `elbow_bend_deg` delta (`49.6°`) + clean `KEEP` FK reset, `spine_twist_amount` chest yaw (`0.000 → 0.524 rad`), `ground_offset` (`0.250 m`), `organic_variation` seed diff (`9.6 mm`, drift `0.0005 mm`), `FIT_RANGE` + `PAUSE` bisection (`30` still frames, `0.000 m` end error), and live scene range watch (`150` frames).
- **Test U**: **Style Presets, Path Presets & UX Operators** — all 6 walk styles (`max drift 0.0005 mm`) + `reset_gait_defaults`, all 6 path presets (`LINE` `6.00 m`, `S_CURVE` `8.90 m`, `TURN_90` `7.22 m`, `U_TURN` `11.83 m`, `CIRCLE` `13.20 m`, `FIGURE_8` `18.47 m`), exact De Casteljau `subdivide_path` (`4 → 7 pts`, `8.90 → 8.90 m`), `toggle_cyclic_path`, `fit_timeline_to_path` (`188`), `select_setup_target`, and `remove_setup`.
