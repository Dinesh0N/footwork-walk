# FootWork Walk Path — Blender 5.3 Extension (`v2.0.0`)

A complete Blender 5.0–5.3 Extension (`footwork_walk`) for making **Rigify Human rigs, Linked/Override rigs, bipeds, quadrupeds (horses), and multi-legged creatures** walk along editable 3D paths with **zero foot sliding** on curves, slopes, stairs, and terrain meshes — accelerated by a **native Rust backend (`libfootwork_core`)**.

## Performance Highlights (`v2.0.0`)

- **125.1× faster walk solving**: `4.994 ms` mean (`4.797 ms` min) vs. `624.73 ms` pure-Python baseline on a 240-frame, 706-bone **Rigify Human** rig over a 3,200-triangle terrain mesh with Stair Detection, `Walk → Run` gait blending, and Look-At target tracking.
- **Full Real-Time Slider Editing**: `9.78 ms` mean (`11.09 ms` max) end-to-end procedural Rigify gait regeneration + 240-frame world-space solve on live biomechanics slider drags (`stride_length`, `step_height`, `arm_swing_amount`, `foot_roll_amount`, `torso_lean_deg`).
- **Zero Foot Sliding**: `0.0000–0.0011 mm` max evaluated depsgraph stance drift across every scenario, with automatic pure-Python fallback if a matching native binary is unavailable.

## Installation (Blender 5.3)

1. Open **Blender 5.3**.
2. Go to **Edit → Preferences → Get Extensions** (or **Add-ons**).
3. Click the top-right dropdown (`⌄`) → **Install from Disk...**.
4. Select `footwork_walk-2.0.0.zip` (also at `dist/footwork_walk-2.0.0.zip`).
5. Ensure **FootWork Walk Path** is enabled.

Alternatively, via CLI:
```bash
blender --command extension install-file -r user_default --enable footwork_walk-2.0.0.zip
```

## Quick Start (Local, Linked & Rigify Human Workflow)

1. Open the **3D Viewport Sidebar (`N`) → `FootWork`** tab.
2. Choose one starting workflow:
   - **Linked Character Collection Instance / Linked Armature**: Select the linked instance or linked rig and click **Make Override & Walk Path** — FootWork converts it into a clean editable Library Override hierarchy (preserving world placement and unlocking Rigify FK/IK custom properties), keeps linked actions immutable, and sets up the walk path immediately.
   - **Rigify Meta-Rig or Generated Rigify Human Rig**: Select an un-generated Rigify Human Meta-Rig (shows **Generate Rigify Rig & Walk Path**) or a generated Rigify rig (`foot_ik.L`/`foot_ik.R` or sub-controls such as `foot_heel_ik`/`foot_spin_ik` + `torso`/`root`, auto-normalized cleanly).
   - **Any Custom Biped / Quadruped / Creature IK Rig**: In **Pose Mode**, select the **IK feet / hooves / paws** and Shift-select the **Root** control bone last (any selection order is auto-classified).
3. Click **Create Walk Path** (or **Draw Walk Path** to sketch freehand directly in the viewport):
   - Existing walk cycles are preserved non-destructively (`source_action`) while upper-body/spine/arm/tail animation loops cleanly across the path.
   - If the rig has no walk animation yet, a procedural gait cycle is synthesized — for **Rigify Human**, this configures FK/IK arm lowering and opposing swing, `IK_Stretch = 0.0` non-stretching legs, heel-strike to push-off `foot_heel_ik` rocker roll, geometric crouch prevention, and chest/hip counter-motion.
4. Click **Edit Path Curve** or tweak any Biomechanics, Terrain, Facing, Crowd, or Timing slider — everything re-solves live in real time.

> Want to test right away? Click **Spawn Rigify Human**, **Demo Biped**, or **Demo Horse** in the `FootWork` panel.

## Core & `v2.0.0` Studio Features

- **Native Rust Compute Engine (`rust/footwork_core`)**: `cdylib` (`ABI 200`) executing curve arc-length/curvature sampling, mesh BVH/spatial grid terrain projection, Rigify walk cycle synthesis, zero-slide stance pinning, crossover collision guard, multi-gait blending, Look-At solving, and path smoothing natively in Rust with automatic Python fallback.
- **Linked & Library-Override Rig Support (`library_rigs.py`)**: 1-click **Make Override & Walk Path** (`footwork.make_override_and_walk`) handling Linked Collection Instances, Linked Armatures, and System Overrides, plus editable override crowd duplication.
- **Non-Destructive NLA & Additive Acting Layers**: Click **Push Walk to NLA Strip** (`footwork.push_to_nla`) or toggle `Push to NLA Layer` (`use_nla_layer`) to stack solved walks on a `FootWork_Base` NLA track with an optional `Additive Acting Layer` (`acting_action`) composited via Blender's quaternion-safe `COMBINE` blend mode.
- **Slope Biomechanics, Terrain Foot Conforming, Impact Cushion & Crossover Guard**:
  - `adaptive_slope_speed` scales traversal pace naturally on steep uphill/downhill terrain.
  - `slope_lean_amount` tilts upper body pitch into climbs and descents.
  - `terrain_foot_conform` tilts planted feet cleanly to match terrain surface normals.
  - `step_impact_weight` adds smooth pelvis impact cushioning at heel strike.
  - `prevent_foot_collision` + `min_foot_separation` guards against left/right crossover collisions while maintaining `0.0000–0.0010 mm` stance drift.
- **Path Tools & Draw Mode**: Freehand **Draw Walk Path** viewport sketching plus **Reverse Walk Path** (`footwork.reverse_path`), **Snap Path to Ground** (`footwork.snap_path_to_ground`), and native Rust **Smooth Walk Path** (`footwork.smooth_path`).
- **Live Crowd Sync (`Multi-Character Crowd`)**: Duplicate local or overridden rigs in **Single File**, **Parallel Lanes**, or **Grid** formations with `Sync Crowd Live` (`sync_crowd_live`) propagating shared live settings to siblings in real time.
- **Blender 5.0–5.3 Slotted Action & Channelbag API**: Native `ActionSlot` + `ActionChannelbag` storage, Vulkan-safe `gpu` 3D Viewport overlay, speed ramps, pauses, keyframeable `speed_scale`, `GAIT` blending (`Walk`, `Strut`, `Run`, `Sneak`, `Quad Walk`, `Quad Trot`, `Creature Alternating`, `Custom Action`), Backward/Strafe/Turn-in-Place, Stairs & Step-Up Detection, Look-At Target tracking, Bake & Reduce Keys, and glTF 2.0 `.glb` export.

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

Verified test coverage (**Lifecycle + Tests A–S**, all 20 suites passing with `0.0000–0.0011 mm` max evaluated stance drift):
- **Lifecycle**: Double `register()` / `unregister()` symmetry with zero leaked properties.
- **Tests A–F**: 1-click Biped, root-parented `FOLLOWS_ROOT` 3D S-curve & upper-body preservation, Horse 4-beat quadruped & reverse bone selection, terrain mesh raycasting, non-destructive restore/bake/RDP reduction + GLB export, cyclic `NURBS`/`POLY`/Euler continuity & UI RNA/operator verification.
- **Tests G–H**: Full 706-bone **Rigify Human** workflow (`IK_Stretch = 0.0`, FK/IK arm swing, `foot_heel_ik` strike/peel settle, sub-foot/torso normalization, and direct Meta-Rig auto-conversion).
- **Tests I–O**: Speed ramps/pauses/keyframed `speed_scale`, Walk→Run→Sneak gait blending (Biped & Rigify), Backward/Strafe/90° Turn-in-Place, Stairs tread snapping & 0.00mm swing clearance, Look-At head/neck/chest tracking, Parallel-Lane & Single-File Crowds, and `Draw Walk Path`.
- **Test P**: **Rust Native Benchmark & Real-Time Sliders** — `4.994 ms` mean (`4.797 ms` min, `125.1×` vs `624.73 ms` Python baseline), `9.78 ms` live slider mean (`11.09 ms` max), `0.0010 mm` evaluated stance drift.
- **Test Q**: **Linked Collection Instances & Library Overrides** — auto-override preservation of world origin & FK/IK switches, linked library action immutability, override crowds & `sync_crowd_live`, `0.0010–0.0011 mm` drift.
- **Test R**: **NLA `FootWork_Base` + Additive Acting Layer & Path Utilities** — `+31.5°` quaternion `COMBINE` blend, `FootWork_Base` strip, `reverse_path`, `snap_path_to_ground`, `smooth_path`, `0.0000 mm` drift.
- **Test S**: **Adaptive Slope Speed/Lean/Conform, Impact Cushion & Foot Collision Guard** — uphill pace slowdown, terrain pitch conforming, `11.8 mm` heel-strike cushion dip, `0.084 → 0.240 m` crossover separation guard, `0.0002–0.0005 mm` drift.
