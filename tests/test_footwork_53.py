# SPDX-License-Identifier: GPL-3.0-or-later
"""Comprehensive headless verification suite for FootWork Walk Path on Blender 5.3.1."""

import math
import os
import sys
import tempfile

import bpy
from mathutils import Matrix, Vector

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import footwork_walk
from footwork_walk import compat, footwork_solver


def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = 24
    scene.render.fps_base = 1.0
    scene.frame_start = 1
    scene.frame_end = 96
    return scene


def measure_evaluated_stance_drift(scene, arm_obj, foot_names, frame_start, frame_end, planted_thresh=0.008):
    """Evaluate world-space foot positions via Blender's real depsgraph across all frames
    and measure maximum horizontal/vertical drift within contiguous low-height stance intervals.
    """
    saved_frame = scene.frame_current
    world_pos = {fn: [] for fn in foot_names}
    world_rot = {fn: [] for fn in foot_names}
    root_pos = []
    root_rot = []

    try:
        for f in range(frame_start, frame_end + 1):
            scene.frame_set(f)
            dg = bpy.context.evaluated_depsgraph_get()
            eval_arm = arm_obj.evaluated_get(dg)
            mw = eval_arm.matrix_world
            for fn in foot_names:
                m = mw @ eval_arm.pose.bones[fn].matrix
                world_pos[fn].append(m.translation.copy())
                world_rot[fn].append(m.to_quaternion().normalized())
            if "root" in eval_arm.pose.bones:
                mr = mw @ eval_arm.pose.bones["root"].matrix
                root_pos.append(mr.translation.copy())
                root_rot.append(mr.to_quaternion().normalized())
    finally:
        scene.frame_set(saved_frame)

    max_drift_m = 0.0
    stance_counts = {}
    swing_peak_frames = {}

    for fn in foot_names:
        pts = world_pos[fn]
        # Identify contiguous stance frames where foot vertical motion and height are stationary
        # Compare consecutive frames where |dz| < 0.001 and not near high swing
        z_min = min(p.z for p in pts)
        z_max = max(p.z for p in pts)
        swing_peak_frames[fn] = max(range(len(pts)), key=lambda i: pts[i].z)

        # Use the solver's actual stance classification (re-checked geometrically against Z/velocity)
        # Specifically: consecutive pairs where speed < 0.02 m/f or within stable stance plateau
        # Better: inspect frame-to-frame delta during stance runs where z <= local_ground + planted_thresh
        # Note: on 3D sloped hills, local_ground varies per step, so detect stance by small frame-to-frame |dp|!
        # Wait: during stance in our zero-slide solver, dp between consecutive stance frames is < 1e-4 m!
        # And during swing, foot moves > 0.02 m/frame. So let's verify BOTH:
        # 1) Find runs using solver's analysis, AND verify evaluated depsgraph dp inside every run < 1mm!
        analysis = footwork_solver._CYCLE_CACHE.get(arm_obj.name)
        in_run_drift = 0.0
        runs = 0
        if analysis is not None and fn in analysis.planted:
            # Map each frame using the exact same stance flags saved on overlay footsteps
            steps = footwork_solver.get_overlay_footsteps(arm_obj.name)
            foot_steps = [s for s in steps if s["foot"] == fn]
            runs = len(foot_steps)
            for st in foot_steps:
                i0 = st["frame_start"] - frame_start
                i1 = st["frame_end"] - frame_start
                if i1 <= i0:
                    continue
                p_anchor = pts[i0]
                for idx in range(i0, i1 + 1):
                    d = (pts[idx] - p_anchor).length
                    if d > in_run_drift:
                        in_run_drift = d
        else:
            # Geometric fallback
            for i in range(1, len(pts)):
                if pts[i].z <= z_min + planted_thresh and pts[i - 1].z <= z_min + planted_thresh:
                    d = (pts[i] - pts[i - 1]).length
                    if d > in_run_drift:
                        in_run_drift = d

        stance_counts[fn] = runs
        if in_run_drift > max_drift_m:
            max_drift_m = in_run_drift

    return max_drift_m, stance_counts, swing_peak_frames, root_pos, root_rot, world_pos


def test_lifecycle():
    print("[Test Lifecycle] Testing double register/unregister cycle...")
    # Start clean: unregister if currently registered
    try:
        footwork_walk.unregister()
    except Exception:
        pass

    assert not hasattr(bpy.types.Scene, "footwork_state"), "footwork_state leaked before register"
    for cycle in range(2):
        footwork_walk.register()
        assert hasattr(bpy.types.Scene, "footwork_state"), f"Missing Scene.footwork_state on cycle {cycle}"
        footwork_walk.unregister()
        assert not hasattr(bpy.types.Scene, "footwork_state"), f"Leaked Scene.footwork_state after unregister cycle {cycle}"

    footwork_walk.register()
    print("  PASS: 2x register/unregister cycles clean, zero leaked Scene properties.")


def test_a_static_biped_quick_walk():
    print("[Test A] 1-Click Static Biped -> Walk Path...")
    scene = reset_scene()
    res = bpy.ops.footwork.create_demo_rig(rig_kind="BIPED")
    assert res == {"FINISHED"}, f"create_demo_rig failed: {res}"
    arm = bpy.context.active_object
    assert arm is not None and arm.type == "ARMATURE"
    assert bpy.context.mode == "POSE"

    res = bpy.ops.footwork.quick_walk_path()
    assert res == {"FINISHED"}, f"quick_walk_path failed: {res}"

    setup = scene.footwork_state.setups[0]
    assert setup.path_object is not None and setup.path_object.type == "CURVE"
    assert setup.source_action is not None
    assert setup.solved_action is not None
    assert arm.animation_data.action == setup.solved_action
    assert arm.animation_data.action_slot is not None

    max_drift, counts, _peaks, root_pos, _rrot, _fpos = measure_evaluated_stance_drift(
        scene, arm, ["foot_ik.L", "foot_ik.R"], 1, 96
    )
    travel = (root_pos[-1] - root_pos[0]).length
    print(f"  Travel: {travel:.3f}m | Stance runs: {counts} | Max stance drift: {max_drift*1000:.4f}mm")
    assert travel > 2.5, f"Expected > 2.5m travel, got {travel:.3f}m"
    assert max_drift < 0.001, f"Stance drift too high: {max_drift*1000:.3f}mm"
    print("  PASS: Test A")


def test_b_root_parented_existing_cycle_live_scurve_3d():
    print("[Test B] Root-parented IK rig + existing cycle + arm swing + live 3D S-curve & U-turn...")
    scene = reset_scene()

    arm_data = bpy.data.armatures.new("RigifyStyleArm")
    arm_obj = bpy.data.objects.new("RigifyStyleRig", arm_data)
    scene.collection.objects.link(arm_obj)
    bpy.context.view_layer.objects.active = arm_obj
    arm_obj.select_set(True)

    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_data.edit_bones

    def add_b(name, h, t, parent=None, conn=False):
        b = eb.new(name)
        b.head = Vector(h)
        b.tail = Vector(t)
        if parent is not None:
            b.parent = parent
            b.use_connect = conn
        return b

    b_root = add_b("root", (0, 0, 0), (0, -0.35, 0))
    b_pelvis = add_b("pelvis", (0, 0, 0.95), (0, 0, 1.15), b_root)
    b_chest = add_b("chest", (0, 0, 1.15), (0, 0, 1.50), b_pelvis, True)
    b_arm_l = add_b("arm.L", (-0.22, 0, 1.45), (-0.22, 0, 1.10), b_chest)
    for side, sx in (("L", -0.11), ("R", 0.11)):
        th = add_b(f"thigh.{side}", (sx, 0, 0.95), (sx, -0.04, 0.50), b_pelvis)
        sh = add_b(f"shin.{side}", (sx, -0.04, 0.50), (sx, 0, 0.05), th, True)
        # Parented under root! Tests FOLLOWS_ROOT space conversion
        add_b(f"foot_ik.{side}", (sx, 0, 0.0), (sx, -0.18, 0.0), b_root)

    bpy.ops.object.mode_set(mode="POSE")
    for side in ("L", "R"):
        pb_sh = arm_obj.pose.bones[f"shin.{side}"]
        con = pb_sh.constraints.new("IK")
        con.target = arm_obj
        con.subtarget = f"foot_ik.{side}"
        con.chain_count = 2

    arm_obj.pose.bones["arm.L"].rotation_mode = "XYZ"

    # Author existing 24-frame in-place walk cycle (frames 1..25)
    act, slot, bag = compat.ensure_object_action(arm_obj, "CustomWalkSrc", clear_existing=True)
    frames_src = list(range(1, 26))
    for k, f in enumerate(frames_src):
        t = k / 24.0
        # Pelvis bob
        pb_pel = arm_obj.pose.bones["pelvis"]
        pb_pel.location = (0.0, -0.03 * math.cos(4.0 * math.pi * t), 0.0)
        pb_pel.keyframe_insert("location", frame=f)

        # Arm swing (upper-body animation to verify looping & preservation)
        pb_arm = arm_obj.pose.bones["arm.L"]
        pb_arm.rotation_euler = (0.55 * math.sin(2.0 * math.pi * t), 0.0, 0.0)
        pb_arm.keyframe_insert("rotation_euler", frame=f)

        # Foot IK alternating stance/swing in local bone space (bone points -Y so +Y local is forward/back? Let's use world->local convert_space)
        for side, phase in (("L", 0.0), ("R", 0.5)):
            u = (t + phase) % 1.0
            duty = 0.60
            stride = 0.68
            if u < duty:
                s = u / duty
                y_off = (0.5 - s) * (-stride)  # forward is -Y: +0.5*stride along -Y is -0.34, moves toward +0.34
                z_off = 0.0
            else:
                w = (u - duty) / (1.0 - duty)
                y_off = (-0.5 + w) * (-stride)
                z_off = 0.14 * math.sin(math.pi * w)
            pb_f = arm_obj.pose.bones[f"foot_ik.{side}"]
            m_w = Matrix.Translation((0.0, y_off, z_off)) @ pb_f.bone.matrix_local
            pb_f.matrix_basis = arm_obj.convert_space(
                pose_bone=pb_f, matrix=m_w, from_space="WORLD", to_space="LOCAL"
            )
            pb_f.keyframe_insert("location", frame=f)
            pb_f.keyframe_insert("rotation_quaternion", frame=f)

    # Select feet + root active in Pose Mode
    for pb in arm_obj.pose.bones:
        pb.select = False
    arm_obj.pose.bones["foot_ik.L"].select = True
    arm_obj.pose.bones["foot_ik.R"].select = True
    arm_obj.pose.bones["root"].select = True
    arm_data.bones.active = arm_obj.data.bones["root"]

    res = bpy.ops.footwork.quick_walk_path()
    assert res == {"FINISHED"}, f"quick_walk_path failed on Test B: {res}"

    setup = scene.footwork_state.setups[0]
    assert setup.source_action == act, "Did not preserve existing source_action!"
    assert setup.solved_action != act

    # Edit the Bezier curve points into a sharp S-curve + 220-deg turn + 1.2m 3D elevation climb!
    path_obj = setup.path_object
    sp = path_obj.data.splines[0]
    pts = sp.bezier_points
    pts[0].co = Vector((0.0, 0.0, 0.0))
    pts[1].co = Vector((2.2, -1.8, 0.4))
    pts[2].co = Vector((0.2, -3.6, 0.9))
    pts[3].co = Vector((-2.4, -2.2, 1.2))
    # Set smooth tangent handles manually for deterministic geometry
    for idx in range(4):
        p_prev = pts[max(0, idx - 1)].co
        p_next = pts[min(3, idx + 1)].co
        tan = (p_next - p_prev) * 0.28
        pts[idx].handle_left_type = "FREE"
        pts[idx].handle_right_type = "FREE"
        pts[idx].handle_left = pts[idx].co - tan
        pts[idx].handle_right = pts[idx].co + tan

    # Extend timeline to 220 frames so character walks the entire 9.1m S-curve & climbs +1.2m hill
    scene.frame_end = 220
    path_obj.data.update_tag()
    bpy.context.view_layer.update()  # Triggers on_depsgraph_update_post synchronously in -b!

    # Check live update re-solved automatically
    assert setup.last_path_length_m > 5.0, f"Live update did not recompute path length: {setup.last_path_length_m}"

    max_drift, counts, _peaks, root_pos, root_rot, _fpos = measure_evaluated_stance_drift(
        scene, arm_obj, ["foot_ik.L", "foot_ik.R"], 1, 220
    )

    # Check 3D climb Z, shortest-arc rotation continuity, and raw quaternion F-curve sign continuity
    max_z = max(p.z for p in root_pos)
    max_rot_step_deg = 0.0
    for i in range(1, len(root_rot)):
        q_a = root_rot[i - 1]
        q_b = root_rot[i]
        if q_a.dot(q_b) < 0.0:
            q_b = -q_b
        ang_deg = math.degrees(q_a.rotation_difference(q_b).angle)
        if ang_deg > max_rot_step_deg:
            max_rot_step_deg = ang_deg

    # Verify raw root quaternion property never flips antipodally across the >200 deg turn
    min_raw_quat_dot = 1.0
    prev_raw_q = None
    for f in range(1, 221):
        scene.frame_set(f)
        rq = arm_obj.pose.bones["root"].rotation_quaternion.copy()
        if prev_raw_q is not None:
            min_raw_quat_dot = min(min_raw_quat_dot, prev_raw_q.dot(rq))
        prev_raw_q = rq

    # Check arm.L upper-body animation still runs around frame 160-190!
    arm_x_vals = []
    for f in range(160, 195):
        scene.frame_set(f)
        arm_x_vals.append(arm_obj.pose.bones["arm.L"].rotation_euler.x)
    arm_span = max(arm_x_vals) - min(arm_x_vals)

    print(
        f"  PathLen: {setup.last_path_length_m:.2f}m | MaxZ: {max_z:.2f}m | "
        f"MaxRotStep: {max_rot_step_deg:.2f}deg | MinQuatDot: {min_raw_quat_dot:.4f} | "
        f"ArmSpan@160-195: {arm_span:.3f}rad | Max stance drift: {max_drift*1000:.4f}mm"
    )
    assert max_z > 1.1, f"Root did not climb 3D curve hill (max_z={max_z})"
    assert min_raw_quat_dot > 0.9, f"Quaternion F-curve antipodal flip detected: min_dot={min_raw_quat_dot}"
    assert max_rot_step_deg < 20.0, f"Rotation flip/pop detected: {max_rot_step_deg} deg"
    assert arm_span > 0.6, f"Upper-body arm swing lost after path solve: span={arm_span}"
    assert max_drift < 0.001, f"Root-parented curve stance drift too high: {max_drift*1000:.3f}mm"
    print("  PASS: Test B")


def test_c_horse_quadruped_reverse_selection():
    print("[Test C] Horse / Quadruped 4-Foot Creature + Reverse Selection Order...")
    scene = reset_scene()
    bpy.ops.footwork.create_demo_rig(rig_kind="QUADRUPED")
    arm = bpy.context.active_object

    # Deliberately select root FIRST and a hoof active LAST!
    for pb in arm.pose.bones:
        pb.select = False
    hooves = ["hoof_ik_front.L", "hoof_ik_front.R", "hoof_ik_rear.L", "hoof_ik_rear.R"]
    arm.pose.bones["root"].select = True
    for h in hooves:
        arm.pose.bones[h].select = True
    arm.data.bones.active = arm.data.bones["hoof_ik_rear.R"]

    res = bpy.ops.footwork.quick_walk_path()
    assert res == {"FINISHED"}

    setup = scene.footwork_state.setups[0]
    assert setup.root_bone == "root", f"Classifier failed reverse order: got root='{setup.root_bone}'"
    assert len(setup.foot_bones) == 4

    # Curve the horse path into a sweeping arc
    sp = setup.path_object.data.splines[0]
    sp.bezier_points[1].co += Vector((1.2, 0.0, 0.0))
    sp.bezier_points[2].co += Vector((1.6, 0.4, 0.0))
    sp.bezier_points[3].co += Vector((0.5, 0.9, 0.0))
    setup.path_object.data.update_tag()
    bpy.context.view_layer.update()

    max_drift, counts, _peaks, _rpos, _rrot, fpos = measure_evaluated_stance_drift(
        scene, arm, hooves, 1, 96
    )

    # Verify 4-beat phase alternation: find first local swing peak frame for each hoof in frames 1..30
    first_peaks = {}
    for h in hooves:
        zs = [p.z for p in fpos[h][:28]]
        first_peaks[h] = max(range(len(zs)), key=lambda i: zs[i])

    distinct_peaks = len(set(first_peaks.values()))
    print(f"  4-Hoof Stance Counts: {counts} | First Peaks: {first_peaks} | Max drift: {max_drift*1000:.4f}mm")
    assert distinct_peaks >= 3, f"Expected 4-beat staggered gait phases, got {first_peaks}"
    assert max_drift < 0.001, f"Quadruped stance drift too high: {max_drift*1000:.3f}mm"
    print("  PASS: Test C")


def test_d_terrain_mesh_snapping():
    print("[Test D] Terrain Mesh Raycast Snapping...")
    scene = reset_scene()
    bpy.ops.footwork.create_demo_rig(rig_kind="BIPED")
    arm = bpy.context.active_object

    # Create sloped terrain mesh rising along -Y (Z = 0.0 at y=1, rising to Z = 1.0 at y=-5)
    bpy.ops.object.mode_set(mode="OBJECT")
    mesh_data = bpy.data.meshes.new("TerrainMesh")
    verts = [
        (-4.0, 2.0, -0.1),
        (4.0, 2.0, -0.1),
        (4.0, -8.0, 1.4),
        (-4.0, -8.0, 1.4),
    ]
    mesh_data.from_pydata(verts, [], [(0, 1, 2, 3)])
    mesh_data.update()
    terrain_obj = bpy.data.objects.new("FW_TerrainMesh", mesh_data)
    scene.collection.objects.link(terrain_obj)

    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="POSE")
    bpy.ops.footwork.quick_walk_path()

    setup = scene.footwork_state.setups[0]
    setup.ground_mode = "TERRAIN_MESH"
    setup.ground_object = terrain_obj
    bpy.ops.footwork.update_walk_path()

    max_drift, _counts, _peaks, root_pos, _rrot, fpos = measure_evaluated_stance_drift(
        scene, arm, ["foot_ik.L", "foot_ik.R"], 1, 96
    )

    # Check planted foot at final frame matches terrain plane height Z(y) = -0.1 + 1.5 * ((2.0 - y) / 10.0)
    last_l = fpos["foot_ik.L"][-1]
    expected_z = -0.1 + 1.5 * ((2.0 - last_l.y) / 10.0)
    z_err = abs(last_l.z - expected_z)
    print(f"  Final Foot L pos={tuple(round(v, 3) for v in last_l)} | Expected Terrain Z={expected_z:.3f} | Err={z_err*1000:.2f}mm | Drift={max_drift*1000:.4f}mm")
    assert z_err < 0.005, f"Foot Z missed terrain surface by {z_err:.4f}m"
    assert max_drift < 0.001, f"Terrain stance drift too high: {max_drift*1000:.3f}mm"
    print("  PASS: Test D")


def test_e_restore_bake_reduce_and_gltf():
    print("[Test E] Restore Original, Bake & Reduce Keys, and glTF 2.0 Export...")
    scene = reset_scene()
    bpy.ops.footwork.create_demo_rig(rig_kind="BIPED")
    arm = bpy.context.active_object
    bpy.ops.footwork.quick_walk_path()

    setup = scene.footwork_state.setups[0]
    src_act = setup.source_action
    solved_act = setup.solved_action

    # 1. Restore Original Walk
    res = bpy.ops.footwork.restore_original()
    assert res == {"FINISHED"}
    assert arm.animation_data.action == src_act
    assert arm.animation_data.action_slot is not None

    # 2. Re-solve then Bake & Reduce Keys
    bpy.ops.footwork.update_walk_path()
    slot = compat.find_object_slot(solved_act, arm)
    bag = compat.get_channelbag(solved_act, slot)
    keys_before = sum(len(fc.keyframe_points) for fc in bag.fcurves)

    res = bpy.ops.footwork.bake_and_unlink(
        exact_depsgraph_bake=True, reduce_keys=True, unlink_setup=False
    )
    assert res == {"FINISHED"}
    keys_after = sum(len(fc.keyframe_points) for fc in bag.fcurves)
    assert keys_after < keys_before, f"Expected key reduction ({keys_before} -> {keys_after})"

    max_drift, _counts, _peaks, root_pos, _rrot, _fpos = measure_evaluated_stance_drift(
        scene, arm, ["foot_ik.L", "foot_ik.R"], 1, 96
    )
    assert (root_pos[-1] - root_pos[0]).length > 2.5
    assert max_drift < 0.0015, f"Baked/reduced stance drift too high: {max_drift*1000:.3f}mm"

    # 3. Export to glTF (.glb) cleanly
    glb_path = os.path.join(tempfile.gettempdir(), "footwork_test_export.glb")
    if os.path.exists(glb_path):
        os.remove(glb_path)
    bpy.ops.object.mode_set(mode="OBJECT")
    for ob in scene.objects:
        ob.select_set(ob == arm)
    res_exp = bpy.ops.export_scene.gltf(filepath=glb_path, export_format="GLB", use_selection=True)
    assert res_exp == {"FINISHED"}, f"glTF export failed: {res_exp}"
    assert os.path.exists(glb_path) and os.path.getsize(glb_path) > 1000
    glb_size = os.path.getsize(glb_path)
    os.remove(glb_path)
    print(f"  Keys reduced: {keys_before} -> {keys_after} | Drift: {max_drift*1000:.4f}mm | GLB size: {glb_size} bytes")
    print("  PASS: Test E")


def test_f_nurbs_poly_euler_and_ui_integrity():
    print("[Test F] NURBS cyclic loop, POLY curve, Euler root continuity, and UI RNA check...")
    scene = reset_scene()
    bpy.ops.footwork.create_demo_rig(rig_kind="BIPED")
    arm = bpy.context.active_object
    # Test Euler XYZ rotation mode on root
    arm.pose.bones["root"].rotation_mode = "XYZ"

    # Build a cyclic NURBS circular loop (~2.0m radius -> circumference ~12.5m)
    curve_data = bpy.data.curves.new("NURBSLoop", type="CURVE")
    curve_data.dimensions = "3D"
    sp = curve_data.splines.new("NURBS")
    pts_circle = [
        (0.0, 0.0, 0.0, 1.0),
        (2.0, -2.0, 0.0, 1.0),
        (0.0, -4.0, 0.0, 1.0),
        (-2.0, -2.0, 0.0, 1.0),
    ]
    sp.points.add(len(pts_circle) - 1)
    for i, co in enumerate(pts_circle):
        sp.points[i].co = co
    sp.use_cyclic_u = True
    sp.order_u = 4
    nurbs_obj = bpy.data.objects.new("FW_NURBSLoop", curve_data)
    scene.collection.objects.link(nurbs_obj)

    setup = scene.footwork_state.setups[0]
    setup.path_object = nurbs_obj
    scene.frame_end = 180
    bpy.ops.footwork.quick_walk_path()

    max_drift, counts, _peaks, root_pos, root_rot, _fpos = measure_evaluated_stance_drift(
        scene, arm, ["foot_ik.L", "foot_ik.R"], 1, 180
    )
    max_euler_jump = 0.0
    prev_z = None
    for f in range(1, 181):
        scene.frame_set(f)
        ez = arm.pose.bones["root"].rotation_euler.z
        if prev_z is not None:
            max_euler_jump = max(max_euler_jump, abs(ez - prev_z))
        prev_z = ez
    assert setup.last_path_length_m > 7.0, f"Cyclic NURBS length too short: {setup.last_path_length_m}"
    assert max_euler_jump < 0.35, f"Euler Z wrap discontinuity detected: {max_euler_jump:.3f} rad"
    assert max_drift < 0.001, f"NURBS cyclic stance drift too high: {max_drift*1000:.3f}mm"

    # Also test POLY curve
    poly_data = bpy.data.curves.new("PolyPath", type="CURVE")
    poly_data.dimensions = "3D"
    psp = poly_data.splines.new("POLY")
    psp.points.add(2)
    psp.points[0].co = (0.0, 0.0, 0.0, 1.0)
    psp.points[1].co = (0.0, -2.5, 0.0, 1.0)
    psp.points[2].co = (2.5, -4.5, 0.5, 1.0)
    poly_obj = bpy.data.objects.new("FW_PolyPath", poly_data)
    scene.collection.objects.link(poly_obj)
    setup.path_object = poly_obj
    bpy.ops.footwork.update_walk_path()
    assert setup.last_path_length_m > 5.0

    # Verify all RNA property names & operators referenced in ui.py exist
    import ast
    with open(os.path.join(REPO_ROOT, "footwork_walk", "ui.py"), "r", encoding="utf-8") as fh:
        tree = ast.parse(fh.read())
    setup_props = {p.identifier for p in setup.bl_rna.properties}
    slot_props = {p.identifier for p in setup.foot_bones[0].bl_rna.properties}
    event_props = {
        p.identifier for p in footwork_walk.properties.FootWorkPathEvent.bl_rna.properties
    }
    state_props = {p.identifier for p in scene.footwork_state.bl_rna.properties}
    valid_props = setup_props | slot_props | event_props | state_props
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in ("prop", "prop_search") and len(node.args) >= 2:
                arg1 = node.args[1]
                if isinstance(arg1, ast.Constant) and isinstance(arg1.value, str):
                    assert arg1.value in valid_props, f"UI references missing property '{arg1.value}'"
            elif node.func.attr == "operator" and len(node.args) >= 1:
                arg0 = node.args[0]
                if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str) and arg0.value.startswith("footwork."):
                    op_name = arg0.value.split(".", 1)[1]
                    assert hasattr(bpy.ops.footwork, op_name), f"UI references missing operator '{arg0.value}'"

    print(
        f"  NURBS len={setup.last_path_length_m:.2f}m | EulerMaxStep={math.degrees(max_euler_jump):.2f}deg | "
        f"Drift={max_drift*1000:.4f}mm | UI RNA/Operators verified"
    )
    print("  PASS: Test F")


def test_g_rigify_human_full_workflow():
    print("[Test G] Real Rigify Human Rig -> S-Curve Walk, Biomechanics, No-Stretch & Natural Stop...")
    scene = reset_scene()
    res = bpy.ops.footwork.create_demo_rig(rig_kind="RIGIFY_HUMAN")
    assert res == {"FINISHED"}, f"create_demo_rig(RIGIFY_HUMAN) failed: {res}"
    arm = bpy.context.active_object
    assert arm is not None and arm.type == "ARMATURE"
    assert "rig_id" in arm.data, "Missing Rigify rig_id custom property"
    assert len(arm.data.bones) > 500, f"Expected full 706-bone Rigify rig, got {len(arm.data.bones)}"

    res = bpy.ops.footwork.quick_walk_path()
    assert res == {"FINISHED"}, f"quick_walk_path failed on Rigify Human rig: {res}"

    setup = scene.footwork_state.setups[0]
    assert setup.root_bone == "root", f"Expected root_bone='root', got {setup.root_bone!r}"
    assert setup.pelvis_bone == "torso", f"Expected pelvis_bone='torso', got {setup.pelvis_bone!r}"
    foot_names = [s.bone_name for s in setup.foot_bones]
    assert foot_names == ["foot_ik.L", "foot_ik.R"], f"Unexpected foot bones: {foot_names}"
    assert arm.pose.bones["thigh_parent.L"]["IK_Stretch"] == 0.0
    assert arm.pose.bones["thigh_parent.R"]["IK_Stretch"] == 0.0
    assert arm.pose.bones["upper_arm_parent.L"]["IK_FK"] == 1.0

    analysis = footwork_solver._CYCLE_CACHE.get(arm.name)
    assert analysis is not None, "Missing cycle analysis for Rigify rig"
    assert len(analysis.sibling_names) == 0, (
        f"Expected sibling_names==[] on Rigify rig (ARMATURE parented to root), got {analysis.sibling_names}"
    )

    # Edit walk path into a curved S-turn with mild 0.35m climb and extend timeline to finish walk + settle
    path_obj = setup.path_object
    sp = path_obj.data.splines[0]
    pts = sp.bezier_points
    pts[0].co = Vector((0.0, 0.0, 0.0))
    pts[1].co = Vector((1.6, -1.6, 0.05))
    pts[2].co = Vector((-0.4, -3.4, 0.22))
    pts[3].co = Vector((-1.8, -5.0, 0.35))
    for idx in range(len(pts)):
        p_prev = pts[max(0, idx - 1)].co
        p_next = pts[min(len(pts) - 1, idx + 1)].co
        tan = (p_next - p_prev) * 0.28
        pts[idx].handle_left_type = "FREE"
        pts[idx].handle_right_type = "FREE"
        pts[idx].handle_left = pts[idx].co - tan
        pts[idx].handle_right = pts[idx].co + tan

    scene.frame_end = 210
    path_obj.data.update_tag()
    bpy.context.view_layer.update()

    max_drift, counts, _peaks, root_pos, _root_rot, _fpos = measure_evaluated_stance_drift(
        scene, arm, ["foot_ik.L", "foot_ik.R"], 1, 210
    )
    travel = (root_pos[-1] - root_pos[0]).length
    assert travel > 5.0, f"Expected > 5.0m travel along Rigify S-curve, got {travel:.3f}m"
    assert counts["foot_ik.L"] >= 2 and counts["foot_ik.R"] >= 2, f"Expected >=2 stance runs: {counts}"
    assert max_drift < 0.001, f"Rigify Human stance drift too high: {max_drift*1000:.4f}mm"

    # Measure rest ORG leg length (avoiding subdivided B-bone DEF-thigh/DEF-shin segments)
    org_th = arm.data.bones["ORG-thigh.L"]
    org_sh = arm.data.bones["ORG-shin.L"]
    rest_leg_len = (org_th.head_local - org_th.tail_local).length + (org_sh.head_local - org_sh.tail_local).length
    rest_torso_z = (arm.matrix_world @ arm.data.bones["torso"].head_local).z

    hand_zs = []
    hand_local_ys = []
    torso_zs = []
    heel_xs = []
    min_toe_above_root = 999.0
    max_eval_leg_len = 0.0

    saved_frame = scene.frame_current
    try:
        for f in range(1, 211):
            scene.frame_set(f)
            dg = bpy.context.evaluated_depsgraph_get()
            eval_arm = arm.evaluated_get(dg)
            mw = eval_arm.matrix_world

            mr = mw @ eval_arm.pose.bones["root"].matrix
            mt = mw @ eval_arm.pose.bones["torso"].matrix
            mh_l = mw @ eval_arm.pose.bones["DEF-hand.L"].matrix
            m_org_th = mw @ eval_arm.pose.bones["ORG-thigh.L"].matrix
            m_org_sh = mw @ eval_arm.pose.bones["ORG-shin.L"].matrix
            ankle_world = mw @ eval_arm.pose.bones["ORG-shin.L"].tail

            hand_zs.append(mh_l.translation.z - mr.translation.z)
            hand_local_ys.append((mr.inverted() @ mh_l.translation).y)
            torso_zs.append(mt.translation.z - mr.translation.z)

            leg_dist = (m_org_th.translation - ankle_world).length
            if leg_dist > max_eval_leg_len:
                max_eval_leg_len = leg_dist

            heel_pb = eval_arm.pose.bones["foot_heel_ik.L"]
            heel_xs.append(heel_pb.matrix_basis.to_euler("ZXY").x)

            toe_tail_z = (mw @ eval_arm.pose.bones["DEF-toe.L"].tail).z
            toe_rel = toe_tail_z - mr.translation.z
            if toe_rel < min_toe_above_root:
                min_toe_above_root = toe_rel
    finally:
        scene.frame_set(saved_frame)

    hand_swing_span = max(hand_local_ys) - min(hand_local_ys)
    min_torso_rel = min(torso_zs)
    end_hand_z = hand_zs[-1]
    end_heel_deg = math.degrees(heel_xs[-1])
    min_heel_deg = math.degrees(min(heel_xs))
    max_heel_deg = math.degrees(max(heel_xs))

    print(
        f"  Rigify Travel={travel:.2f}m | Drift={max_drift*1000:.4f}mm | "
        f"HandZ(min={min(hand_zs):.2f}, max={max(hand_zs):.2f}, end={end_hand_z:.2f}, swingY={hand_swing_span:.2f}m) | "
        f"TorsoZ(rest={rest_torso_z:.2f}, min={min_torso_rel:.2f}, end={torso_zs[-1]:.2f}) | "
        f"Heel({min_heel_deg:.1f}..{max_heel_deg:.1f}deg, end={end_heel_deg:.2f}deg) | "
        f"LegLen={max_eval_leg_len:.3f}/{rest_leg_len:.3f}m | ToeMinZ={min_toe_above_root:.4f}m"
    )

    assert max(hand_zs) < 1.22, f"Arms remained near A-pose height: max hand_rel_z={max(hand_zs):.3f}"
    assert min(hand_zs) > 0.70, f"Arms collapsed/squatted too low: min hand_rel_z={min(hand_zs):.3f}"
    assert 0.72 < end_hand_z < 1.18, f"Settled end hand Z unnatural (A-pose or squat): {end_hand_z:.3f}"
    assert hand_swing_span > 0.12, f"Expected noticeable FK arm swing, got {hand_swing_span:.3f}m"
    assert min_torso_rel > rest_torso_z * 0.72, f"Rig over-crouched: min torso_z={min_torso_rel:.3f} vs rest={rest_torso_z:.3f}"
    assert max_eval_leg_len <= rest_leg_len * 1.008, (
        f"Leg stretched past ORG rest length: {max_eval_leg_len:.4f} > {rest_leg_len:.4f}"
    )
    assert min_heel_deg < -5.0 and max_heel_deg > 5.0, (
        f"Expected foot_heel_ik strike & peel rocker, got {min_heel_deg:.1f}..{max_heel_deg:.1f} deg"
    )
    assert abs(end_heel_deg) < 1.5, f"foot_heel_ik did not settle flat at end: {end_heel_deg:.2f} deg"
    assert min_toe_above_root > -0.015, f"Toe penetrated ground plane: {min_toe_above_root:.4f}m"
    print("  PASS: Test G")


def test_h_rigify_human_edge_cases():
    print("[Test H] Rigify Selection Normalization, IK Arm Swing Mode, and Direct Metarig Conversion...")
    from footwork_walk import rigify_human

    # 1. Selection normalization (foot_heel_ik.L + foot_spin_ik.R + torso -> foot_ik.L/R + root)
    scene = reset_scene()
    res = bpy.ops.footwork.create_demo_rig(rig_kind="RIGIFY_HUMAN")
    assert res == {"FINISHED"}
    arm = bpy.context.active_object
    for pb in arm.pose.bones:
        pb.select = False
    arm.pose.bones["foot_heel_ik.L"].select = True
    arm.pose.bones["foot_spin_ik.R"].select = True
    arm.pose.bones["torso"].select = True
    arm.data.bones.active = arm.data.bones["torso"]

    res = bpy.ops.footwork.quick_walk_path()
    assert res == {"FINISHED"}, f"quick_walk_path failed with sub-foot+torso selection: {res}"
    setup = scene.footwork_state.setups[0]
    assert setup.root_bone == "root", f"Expected promoted root='root', got {setup.root_bone!r}"
    assert setup.pelvis_bone == "torso", f"Expected pelvis='torso', got {setup.pelvis_bone!r}"
    assert [s.bone_name for s in setup.foot_bones] == ["foot_ik.L", "foot_ik.R"]

    max_drift_norm, _c, _p, _rp, _rr, _fp = measure_evaluated_stance_drift(
        scene, arm, ["foot_ik.L", "foot_ik.R"], 1, 96
    )
    assert max_drift_norm < 0.001, f"Normalized selection drift too high: {max_drift_norm*1000:.4f}mm"

    # 2. Switch to HUMAN_STRUT + IK_SWING arm mode, regenerate cycle + update walk path
    setup.gait_preset = "HUMAN_STRUT"
    setup.rigify_arm_mode = "IK_SWING"
    res = bpy.ops.footwork.generate_procedural_cycle()
    assert res == {"FINISHED"}, f"generate_procedural_cycle failed in IK_SWING: {res}"
    res = bpy.ops.footwork.update_walk_path()
    assert res == {"FINISHED"}, f"update_walk_path failed in IK_SWING: {res}"

    assert arm.pose.bones["upper_arm_parent.L"]["IK_FK"] == 0.0, "Expected IK arm mode (IK_FK=0.0)"
    max_drift_ik, _c2, _p2, _rp2, _rr2, hand_pos = measure_evaluated_stance_drift(
        scene, arm, ["foot_ik.L", "foot_ik.R", "hand_ik.L", "hand_ik.R"], 1, 96
    )
    hand_ik_travel = (hand_pos["hand_ik.L"][-1] - hand_pos["hand_ik.L"][0]).length
    assert hand_ik_travel > 2.5, f"hand_ik.L did not follow walk path in IK_SWING: {hand_ik_travel:.3f}m"
    # Verify stance drift on feet specifically
    max_drift_ik_feet, _cf, _pf, _rpf, _rrf, _fpf = measure_evaluated_stance_drift(
        scene, arm, ["foot_ik.L", "foot_ik.R"], 1, 96
    )
    assert max_drift_ik_feet < 0.001, f"IK_SWING foot stance drift too high: {max_drift_ik_feet*1000:.4f}mm"

    # 3. Direct quick_walk_path on un-generated Rigify Human Metarig
    scene2 = reset_scene()
    rigify_human._ensure_rigify_enabled()
    bpy.ops.object.armature_human_metarig_add()
    metarig = bpy.context.active_object
    assert metarig is not None and "rig_id" not in metarig.data
    metarig_name = metarig.name

    res = bpy.ops.footwork.quick_walk_path()
    assert res == {"FINISHED"}, f"quick_walk_path failed directly on metarig: {res}"
    gen_rig = bpy.context.active_object
    assert gen_rig is not None and "rig_id" in gen_rig.data, "Metarig was not auto-converted to Rigify rig"
    assert metarig_name not in scene2.objects, "Temporary metarig should have been cleaned up"

    max_drift_meta, _cm, _pm, root_m, _rrm, _fpm = measure_evaluated_stance_drift(
        scene2, gen_rig, ["foot_ik.L", "foot_ik.R"], 1, 96
    )
    meta_travel = (root_m[-1] - root_m[0]).length
    assert meta_travel > 2.5, f"Metarig auto-walk travel too short: {meta_travel:.3f}m"
    assert max_drift_meta < 0.001, f"Metarig auto-walk drift too high: {max_drift_meta*1000:.4f}mm"

    print(
        f"  NormalizedDrift={max_drift_norm*1000:.4f}mm | IK_SwingHandTravel={hand_ik_travel:.2f}m "
        f"(FootDrift={max_drift_ik_feet*1000:.4f}mm) | MetarigAutoTravel={meta_travel:.2f}m "
        f"(Drift={max_drift_meta*1000:.4f}mm)"
    )
    print("  PASS: Test H")


def test_i_speed_ramps_pauses_and_keyframed_speed():
    print("[Test I] Speed Ramps, Ease-In/Brake, Pause & Idle Event, and Keyframed Speed Scale...")
    scene = reset_scene()
    scene.frame_end = 180
    bpy.ops.footwork.create_demo_rig(rig_kind="BIPED")
    arm = bpy.context.active_object
    bpy.ops.footwork.quick_walk_path()
    setup = scene.footwork_state.setups[0]

    # Straight 8.0m path along -Y
    pts = setup.path_object.data.splines[0].bezier_points
    for idx in range(4):
        p = Vector((0.0, -8.0 * (idx / 3.0), 0.0))
        pts[idx].co = p
        pts[idx].handle_left_type = "AUTO"
        pts[idx].handle_right_type = "AUTO"
    setup.path_object.data.update_tag()

    setup.ease_in_frames = 14
    setup.brake_distance = 0.8
    bpy.ops.footwork.update_walk_path()

    # Verify Add Event at Playhead places event at frame 40's current progress
    scene.frame_set(40)
    expected_pf = footwork_solver.get_playhead_path_factor(arm.name, 40)
    res_ev = bpy.ops.footwork.add_path_event(event_type="PAUSE", at_playhead=True)
    assert res_ev == {"FINISHED"}
    ev = setup.path_events[0]
    assert abs(ev.path_factor - expected_pf) < 1e-4 and 0.05 < ev.path_factor < 0.95

    ev.path_factor = 0.45
    ev.pause_frames = 24
    bpy.ops.footwork.update_walk_path()

    max_drift, _counts, _peaks, root_pos, _rrot, fpos = measure_evaluated_stance_drift(
        scene, arm, ["foot_ik.L", "foot_ik.R"], 1, 180
    )

    # Measure pause plateau (stationary root XY mid-timeline around 45% of 8m = -3.6m)
    pause_indices = [
        i
        for i in range(15, 160)
        if (root_pos[i] - root_pos[i - 1]).xy.length < 1e-4
        and abs(root_pos[i].y + 3.6) < 0.25
    ]
    assert len(pause_indices) >= 14, f"Expected >=14 stationary pause frames near -3.6m, got {len(pause_indices)}"
    mid_pause = pause_indices[len(pause_indices) // 2]
    assert fpos["foot_ik.L"][mid_pause].z < 0.005 and fpos["foot_ik.R"][mid_pause].z < 0.005, (
        "Feet did not settle flat during pause"
    )
    ease_disp = (root_pos[3] - root_pos[0]).length
    walk_step = (root_pos[30] - root_pos[27]).length
    assert ease_disp < 0.55 * walk_step, f"Ease-in did not ramp slowly: {ease_disp:.3f} vs {walk_step:.3f}"
    assert abs(root_pos[-1].y) > 5.0, f"Character did not resume walking after pause: y={root_pos[-1].y:.2f}"
    assert max_drift < 0.001, f"Pause/ramp stance drift too high: {max_drift*1000:.4f}mm"

    # Keyframed speed_scale (0.5x vs ramping 0.5 -> 1.8)
    scene2 = reset_scene()
    scene2.frame_end = 96
    bpy.ops.footwork.create_demo_rig(rig_kind="BIPED")
    arm2 = bpy.context.active_object
    bpy.ops.footwork.quick_walk_path()
    setup2 = scene2.footwork_state.setups[0]
    pts2 = setup2.path_object.data.splines[0].bezier_points
    for idx in range(4):
        pts2[idx].co = Vector((0.0, -9.0 * (idx / 3.0), 0.0))
        pts2[idx].handle_left_type = "AUTO"
        pts2[idx].handle_right_type = "AUTO"
    setup2.path_object.data.update_tag()

    setup2.speed_scale = 0.5
    bpy.ops.footwork.update_walk_path()
    _d0, _c0, _p0, rp_const, _rr0, _fp0 = measure_evaluated_stance_drift(
        scene2, arm2, ["foot_ik.L", "foot_ik.R"], 1, 96
    )
    travel_const = (rp_const[-1] - rp_const[0]).length

    setup2.speed_scale = 0.5
    scene2.keyframe_insert("footwork_state.setups[0].speed_scale", frame=1)
    setup2.speed_scale = 1.8
    scene2.keyframe_insert("footwork_state.setups[0].speed_scale", frame=48)
    scene2.keyframe_insert("footwork_state.setups[0].speed_scale", frame=96)
    bpy.ops.footwork.update_walk_path()

    max_drift_kf, _ckf, _pkf, rp_kf, _rrkf, _fpkf = measure_evaluated_stance_drift(
        scene2, arm2, ["foot_ik.L", "foot_ik.R"], 1, 96
    )
    travel_kf = (rp_kf[-1] - rp_kf[0]).length

    print(
        f"  PauseFrames={len(pause_indices)} | EndY={root_pos[-1].y:.2f}m | Drift={max_drift*1000:.4f}mm | "
        f"KF Speed Travel={travel_const:.2f}m->{travel_kf:.2f}m (Drift={max_drift_kf*1000:.4f}mm)"
    )
    assert travel_kf > travel_const + 1.2, f"Keyframed speed_scale did not accelerate walk ({travel_const:.2f} -> {travel_kf:.2f})"
    assert max_drift_kf < 0.001, f"Keyframed speed drift too high: {max_drift_kf*1000:.4f}mm"
    print("  PASS: Test I")


def test_j_gait_blending_walk_run_sneak():
    print("[Test J] Gait Blending (Walk -> Run -> Sneak) on Biped and Rigify Human...")
    scene = reset_scene()
    scene.frame_end = 180
    bpy.ops.footwork.create_demo_rig(rig_kind="BIPED")
    arm = bpy.context.active_object
    bpy.ops.footwork.quick_walk_path()
    setup = scene.footwork_state.setups[0]

    pts = setup.path_object.data.splines[0].bezier_points
    for idx in range(4):
        pts[idx].co = Vector((0.0, -10.0 * (idx / 3.0), 0.0))
        pts[idx].handle_left_type = "AUTO"
        pts[idx].handle_right_type = "AUTO"
    setup.path_object.data.update_tag()

    ev1 = setup.path_events.add()
    ev1.event_type = "GAIT"
    ev1.path_factor = 0.25
    ev1.gait = "BIPED_RUN"
    ev1.blend_distance = 0.8

    ev2 = setup.path_events.add()
    ev2.event_type = "GAIT"
    ev2.path_factor = 0.68
    ev2.gait = "BIPED_SNEAK"
    ev2.blend_distance = 0.8

    bpy.ops.footwork.update_walk_path()

    assert f"FW_Gait_BIPED_RUN_{arm.name}" in bpy.data.actions
    assert f"FW_Gait_BIPED_SNEAK_{arm.name}" in bpy.data.actions

    max_drift, _counts, _peaks, root_pos, _rrot, fpos = measure_evaluated_stance_drift(
        scene, arm, ["foot_ik.L", "foot_ik.R"], 1, 180
    )
    assert max_drift < 0.001, f"Gait blending stance drift too high: {max_drift*1000:.4f}mm"

    walk_idxs = [i for i in range(1, len(root_pos)) if 0.2 < -root_pos[i].y < 1.8]
    run_idxs = [i for i in range(1, len(root_pos)) if 3.2 < -root_pos[i].y < 6.0]
    sneak_idxs = [i for i in range(1, len(root_pos)) if 7.6 < -root_pos[i].y < 9.5]

    walk_spd = sum((root_pos[i] - root_pos[i - 1]).length for i in walk_idxs) / max(1, len(walk_idxs)) * 24.0
    run_spd = sum((root_pos[i] - root_pos[i - 1]).length for i in run_idxs) / max(1, len(run_idxs)) * 24.0
    sneak_spd = sum((root_pos[i] - root_pos[i - 1]).length for i in sneak_idxs) / max(1, len(sneak_idxs)) * 24.0
    run_lift = max(fpos["foot_ik.L"][i].z for i in run_idxs)
    sneak_lift = max(fpos["foot_ik.L"][i].z for i in sneak_idxs)

    assert run_spd > walk_spd * 1.15, f"Expected run speed > walk speed ({run_spd:.2f} vs {walk_spd:.2f})"
    assert run_spd > sneak_spd * 1.35, f"Expected run speed > sneak speed ({run_spd:.2f} vs {sneak_spd:.2f})"
    assert run_lift > sneak_lift * 1.25, f"Expected run lift > sneak lift ({run_lift:.3f} vs {sneak_lift:.3f})"

    # Rigify Human gait blend sanity check
    scene2 = reset_scene()
    scene2.frame_end = 130
    bpy.ops.footwork.create_demo_rig(rig_kind="RIGIFY_HUMAN")
    rig = bpy.context.active_object
    bpy.ops.footwork.quick_walk_path()
    rsetup = scene2.footwork_state.setups[0]
    rpts = rsetup.path_object.data.splines[0].bezier_points
    for idx in range(4):
        rpts[idx].co = Vector((0.0, -7.0 * (idx / 3.0), 0.0))
        rpts[idx].handle_left_type = "AUTO"
        rpts[idx].handle_right_type = "AUTO"
    rsetup.path_object.data.update_tag()
    rev = rsetup.path_events.add()
    rev.event_type = "GAIT"
    rev.path_factor = 0.35
    rev.gait = "BIPED_RUN"
    rev.blend_distance = 0.8
    bpy.ops.footwork.update_walk_path()
    assert f"FW_Gait_BIPED_RUN_{rig.name}" in bpy.data.actions
    rig_drift, _rc, _rp, _rrp, _rrr, _rfp = measure_evaluated_stance_drift(
        scene2, rig, ["foot_ik.L", "foot_ik.R"], 1, 130
    )
    assert rig_drift < 0.001, f"Rigify gait blend drift too high: {rig_drift*1000:.4f}mm"

    print(
        f"  Walk={walk_spd:.2f}m/s Run={run_spd:.2f}m/s Sneak={sneak_spd:.2f}m/s | "
        f"RunLift={run_lift:.3f}m SneakLift={sneak_lift:.3f}m | BipedDrift={max_drift*1000:.4f}mm RigifyDrift={rig_drift*1000:.4f}mm"
    )
    print("  PASS: Test J")


def test_k_facing_backward_strafe_and_turn_in_place():
    print("[Test K] Backward Walking, Strafing, and Corner Turn-in-Place...")
    scene = reset_scene()
    bpy.ops.footwork.create_demo_rig(rig_kind="BIPED")
    arm = bpy.context.active_object
    bpy.ops.footwork.quick_walk_path()
    setup = scene.footwork_state.setups[0]
    travel_dir = Vector((0.0, -1.0, 0.0))

    # 1. Backward walking
    setup.facing_mode = "BACKWARD"
    bpy.ops.footwork.update_walk_path()
    drift_bk, _c, _p, rpos_bk, rrot_bk, _fp = measure_evaluated_stance_drift(
        scene, arm, ["foot_ik.L", "foot_ik.R"], 1, 96
    )
    fwd_bk = (rrot_bk[48] @ Vector((0.0, 1.0, 0.0))).normalized()
    assert (rpos_bk[-1] - rpos_bk[0]).length > 2.5
    assert fwd_bk.dot(travel_dir) < -0.95, f"Backward facing mismatch: {fwd_bk}"
    assert drift_bk < 0.001, f"Backward drift too high: {drift_bk*1000:.4f}mm"

    # 2. Strafe left
    setup.facing_mode = "STRAFE_LEFT"
    bpy.ops.footwork.update_walk_path()
    drift_st, _c, _p, rpos_st, rrot_st, _fp = measure_evaluated_stance_drift(
        scene, arm, ["foot_ik.L", "foot_ik.R"], 1, 96
    )
    fwd_st = (rrot_st[48] @ Vector((0.0, 1.0, 0.0))).normalized()
    assert (rpos_st[-1] - rpos_st[0]).length > 2.5
    assert abs(fwd_st.dot(travel_dir)) < 0.15 and fwd_st.x < -0.9, f"Strafe Left facing mismatch: {fwd_st}"
    assert drift_st < 0.001, f"Strafe drift too high: {drift_st*1000:.4f}mm"

    # 3. Sharp 90-degree POLY corner with Turn-In-Place
    poly_data = bpy.data.curves.new("SharpCornerPoly", type="CURVE")
    poly_data.dimensions = "3D"
    psp = poly_data.splines.new("POLY")
    psp.points.add(2)
    psp.points[0].co = (0.0, 0.0, 0.0, 1.0)
    psp.points[1].co = (0.0, -2.6, 0.0, 1.0)
    psp.points[2].co = (2.8, -2.6, 0.0, 1.0)
    poly_obj = bpy.data.objects.new("FW_SharpCorner", poly_data)
    scene.collection.objects.link(poly_obj)

    scene.frame_end = 180
    setup.path_object = poly_obj
    setup.facing_mode = "FORWARD"
    setup.turn_in_place = True
    setup.turn_in_place_angle = 65.0
    setup.turn_in_place_speed = 120.0
    bpy.ops.footwork.update_walk_path()

    markers = footwork_solver.get_overlay_markers(arm.name)
    assert any(m["type"] == "TURN" for m in markers), f"Expected TURN marker at 90deg corner, got {markers}"

    drift_tn, _c, _p, rpos_tn, rrot_tn, _fp = measure_evaluated_stance_drift(
        scene, arm, ["foot_ik.L", "foot_ik.R"], 1, 180
    )
    corner_pt = Vector((0.0, -2.6, 0.0))
    corner_indices = [i for i, p in enumerate(rpos_tn) if (p - corner_pt).xy.length < 0.06]
    assert len(corner_indices) >= 10, f"Expected stationary corner turn frames, got {len(corner_indices)}"
    fwd_enter = (rrot_tn[corner_indices[0]] @ Vector((0.0, 1.0, 0.0))).normalized()
    fwd_exit = (rrot_tn[corner_indices[-1]] @ Vector((0.0, 1.0, 0.0))).normalized()
    pivot_deg = math.degrees(fwd_enter.angle(fwd_exit))

    assert pivot_deg > 60.0, f"Turn-in-place did not pivot at corner: {pivot_deg:.1f}deg"
    assert rpos_tn[-1].x > 1.2, f"Character did not walk down post-corner leg (+X): end={rpos_tn[-1]}"
    assert drift_tn < 0.001, f"Turn-in-place drift too high: {drift_tn*1000:.4f}mm"

    print(
        f"  BackwardDot={fwd_bk.dot(travel_dir):.3f} | StrafeFwd=({fwd_st.x:.2f},{fwd_st.y:.2f}) | "
        f"CornerPivot={pivot_deg:.1f}deg ({len(corner_indices)}f) EndX={rpos_tn[-1].x:.2f}m | "
        f"Drifts=({drift_bk*1000:.4f}, {drift_st*1000:.4f}, {drift_tn*1000:.4f})mm"
    )
    print("  PASS: Test K")


def test_l_stairs_and_step_up_detection():
    print("[Test L] Stairs & Step-Up Detection...")
    import bmesh

    scene = reset_scene()
    scene.frame_end = 160
    bpy.ops.footwork.create_demo_rig(rig_kind="BIPED")
    arm = bpy.context.active_object
    bpy.ops.footwork.quick_walk_path()
    setup = scene.footwork_state.setups[0]

    # Build solid stepped staircase rising along -Y:
    # floor y in [-0.9, +1.5] z=0; steps at -0.9..-1.4 (0.16), -1.4..-1.9 (0.32), -1.9..-2.4 (0.48), -2.4..-6.0 (0.64)
    def expected_stair_z(y: float) -> float:
        if y > -0.9:
            return 0.0
        if y > -1.4:
            return 0.16
        if y > -1.9:
            return 0.32
        if y > -2.4:
            return 0.48
        return 0.64

    bm = bmesh.new()
    slabs = [
        (-0.9, 1.5, 0.0),
        (-1.4, -0.9, 0.16),
        (-1.9, -1.4, 0.32),
        (-2.4, -1.9, 0.48),
        (-6.0, -2.4, 0.64),
    ]
    for y_min, y_max, z_top in slabs:
        cx = 0.0
        cy = 0.5 * (y_min + y_max)
        sx = 2.0
        sy = (y_max - y_min) * 0.5
        h_half = 0.5
        cz = z_top - h_half
        mat = Matrix.Translation((cx, cy, cz)) @ Matrix.Diagonal((sx, sy, h_half, 1.0))
        bmesh.ops.create_cube(bm, size=2.0, matrix=mat)

    mesh = bpy.data.meshes.new("FW_Staircase")
    bm.to_mesh(mesh)
    bm.free()
    stairs_obj = bpy.data.objects.new("FW_Staircase", mesh)
    scene.collection.objects.link(stairs_obj)

    pts = setup.path_object.data.splines[0].bezier_points
    pts[0].co = Vector((0.0, 0.0, 0.0))
    pts[1].co = Vector((0.0, -1.5, 0.24))
    pts[2].co = Vector((0.0, -2.6, 0.64))
    pts[3].co = Vector((0.0, -5.0, 0.64))
    for bp in pts:
        bp.handle_left_type = "AUTO"
        bp.handle_right_type = "AUTO"
    setup.path_object.data.update_tag()

    setup.ground_mode = "TERRAIN_MESH"
    setup.ground_object = stairs_obj
    setup.stair_mode = True
    setup.step_clearance = 0.04
    bpy.ops.footwork.update_walk_path()

    max_drift, _counts, _peaks, root_pos, _rrot, fpos = measure_evaluated_stance_drift(
        scene, arm, ["foot_ik.L", "foot_ik.R"], 1, 160
    )

    # Check landed stair elevations and zero ankle / swing-toe penetration
    steps = footwork_solver.get_overlay_footsteps(arm.name)
    landed_zs = sorted({round(s["pos"].z, 2) for s in steps})
    stance_set = {
        (s["foot"], f)
        for s in steps
        for f in range(s["frame_start"], s["frame_end"] + 1)
    }
    worst_ankle_pen_m = 0.0
    worst_swing_toe_pen_m = 0.0
    saved_f = scene.frame_current
    try:
        for f in range(1, 161):
            scene.frame_set(f)
            dg = bpy.context.evaluated_depsgraph_get()
            ea = arm.evaluated_get(dg)
            mw = ea.matrix_world
            for fn in ("foot_ik.L", "foot_ik.R"):
                pb = ea.pose.bones[fn]
                hw = mw @ pb.head
                tw = mw @ pb.tail
                worst_ankle_pen_m = max(worst_ankle_pen_m, expected_stair_z(hw.y) - hw.z)
                if (fn, f) not in stance_set:
                    worst_swing_toe_pen_m = max(
                        worst_swing_toe_pen_m, expected_stair_z(tw.y) - tw.z
                    )
    finally:
        scene.frame_set(saved_f)

    final_foot_z = fpos["foot_ik.L"][-1].z
    print(
        f"  TreadZs={landed_zs} | EndRootZ={root_pos[-1].z:.3f}m | FinalFootZ={final_foot_z:.3f}m | "
        f"AnklePen={worst_ankle_pen_m*1000:.2f}mm SwingToePen={worst_swing_toe_pen_m*1000:.2f}mm | "
        f"Drift={max_drift*1000:.4f}mm"
    )
    assert landed_zs == [0.0, 0.16, 0.32, 0.48, 0.64], f"Missed stair treads: {landed_zs}"
    assert root_pos[-1].z > 0.58, f"Character did not climb stairs: end z={root_pos[-1].z:.3f}"
    assert abs(final_foot_z - 0.64) < 0.008, f"Final foot Z {final_foot_z:.3f} missed top tread 0.64"
    assert worst_ankle_pen_m < 0.005, f"Ankle clipped into staircase by {worst_ankle_pen_m*1000:.2f}mm"
    assert worst_swing_toe_pen_m < 0.005, f"Swinging toe clipped into staircase by {worst_swing_toe_pen_m*1000:.2f}mm"
    assert max_drift < 0.001, f"Stairs stance drift too high: {max_drift*1000:.4f}mm"
    print("  PASS: Test L")


def test_m_look_at_target():
    print("[Test M] Look-At Target (Head, Neck & Chest Tracking)...")
    scene = reset_scene()
    scene.frame_end = 120
    bpy.ops.footwork.create_demo_rig(rig_kind="BIPED")
    arm = bpy.context.active_object
    bpy.ops.footwork.quick_walk_path()
    setup = scene.footwork_state.setups[0]

    empty = bpy.data.objects.new("FW_LookTarget", None)
    empty.location = Vector((2.2, -2.5, 2.2))
    scene.collection.objects.link(empty)

    head_pb = arm.pose.bones["head"]
    v_head_fwd_local = (
        head_pb.bone.matrix_local.to_3x3().inverted() @ Vector((0.0, -1.0, 0.0))
    ).normalized()

    def sample_head_gaze(frame: int) -> tuple[Vector, Vector]:
        saved_f = scene.frame_current
        try:
            scene.frame_set(frame)
            dg = bpy.context.evaluated_depsgraph_get()
            ea = arm.evaluated_get(dg)
            mw = ea.matrix_world
            mh = mw @ ea.pose.bones["head"].matrix
            return mh.translation.copy(), (mh.to_3x3() @ v_head_fwd_local).normalized()
        finally:
            scene.frame_set(saved_f)

    _hp0, gaze_off = sample_head_gaze(55)
    assert gaze_off.y < -0.9 and abs(gaze_off.x) < 0.25

    setup.look_at_target = empty
    setup.look_at_influence = 1.0
    setup.look_at_pitch = True
    bpy.ops.footwork.update_walk_path()

    max_drift, _c, _p, _rp, _rr, _fp = measure_evaluated_stance_drift(
        scene, arm, ["foot_ik.L", "foot_ik.R"], 1, 120
    )

    hpos, gaze_on = sample_head_gaze(55)
    to_tgt = (empty.location - hpos)
    to_tgt_xy = Vector((to_tgt.x, to_tgt.y)).normalized()
    gaze_xy = Vector((gaze_on.x, gaze_on.y)).normalized()
    aim_dot = gaze_xy.dot(to_tgt_xy)
    yaw_turned_deg = math.degrees(gaze_xy.angle(Vector((gaze_off.x, gaze_off.y)).normalized()))

    print(
        f"  YawTurned={yaw_turned_deg:.1f}deg | AimXYDot={aim_dot:.3f} | "
        f"HeadGazeZ={gaze_on.z:.3f} | Drift={max_drift*1000:.4f}mm"
    )
    assert yaw_turned_deg > 40.0, f"Head did not turn noticeably toward target: {yaw_turned_deg:.1f}deg"
    assert aim_dot > 0.85, f"Head gaze did not align toward target: dot={aim_dot:.3f}"
    assert gaze_on.z > 0.10, f"Head did not pitch up toward elevated target: z={gaze_on.z:.3f}"
    assert max_drift < 0.001, f"Look-at stance drift too high: {max_drift*1000:.4f}mm"
    print("  PASS: Test M")


def test_n_multi_character_crowd():
    print("[Test N] Multi-Character Crowd (Parallel Lanes & Single-File Spacing)...")
    # 1. Parallel Lanes
    scene = reset_scene()
    scene.frame_end = 140
    bpy.ops.footwork.create_demo_rig(rig_kind="BIPED")
    bpy.ops.footwork.quick_walk_path()
    setup = scene.footwork_state.setups[0]
    pts = setup.path_object.data.splines[0].bezier_points
    for idx in range(4):
        pts[idx].co = Vector((0.0, -9.0 * (idx / 3.0), 0.0))
        pts[idx].handle_left_type = "AUTO"
        pts[idx].handle_right_type = "AUTO"
    setup.path_object.data.update_tag()
    bpy.ops.footwork.update_walk_path()

    res = bpy.ops.footwork.create_crowd(
        count=3, formation="SIDE_BY_SIDE", lane_spacing=1.1, speed_variation=0.05, seed=42
    )
    assert res == {"FINISHED"}
    assert len(scene.footwork_state.setups) == 3

    arms = [s.armature_object for s in scene.footwork_state.setups]
    actions = {s.solved_action.name for s in scene.footwork_state.setups}
    assert len(set(arms)) == 3 and len(actions) == 3, "Crowd members must have distinct armatures & solved actions"
    phases = {round(s.phase_offset, 3) for s in scene.footwork_state.setups}
    assert len(phases) == 3, f"Expected de-synced crowd phases, got {phases}"

    xs_start = []
    max_lane_drift = 0.0
    for arm_c in arms:
        d_c, _c, _p, rp_c, _rr, _fp = measure_evaluated_stance_drift(
            scene, arm_c, ["foot_ik.L", "foot_ik.R"], 1, 140
        )
        max_lane_drift = max(max_lane_drift, d_c)
        xs_start.append(rp_c[0].x)
        assert (rp_c[-1] - rp_c[0]).length > 4.0
    xs_start.sort()
    assert abs((xs_start[1] - xs_start[0]) - 1.1) < 0.08 and abs((xs_start[2] - xs_start[1]) - 1.1) < 0.08

    # 2. Single-File + update_all_setups
    scene2 = reset_scene()
    scene2.frame_end = 140
    bpy.ops.footwork.create_demo_rig(rig_kind="BIPED")
    bpy.ops.footwork.quick_walk_path()
    setup2 = scene2.footwork_state.setups[0]
    pts2 = setup2.path_object.data.splines[0].bezier_points
    for idx in range(4):
        pts2[idx].co = Vector((0.0, -9.0 * (idx / 3.0), 0.0))
        pts2[idx].handle_left_type = "AUTO"
        pts2[idx].handle_right_type = "AUTO"
    setup2.path_object.data.update_tag()
    bpy.ops.footwork.update_walk_path()

    res2 = bpy.ops.footwork.create_crowd(
        count=3, formation="SINGLE_FILE", spacing=1.1, speed_variation=0.0, seed=7
    )
    assert res2 == {"FINISHED"}
    res_upd = bpy.ops.footwork.update_all_setups()
    assert res_upd == {"FINISHED"}

    ys_start, ys_end = [], []
    max_sf_drift = 0.0
    for s in scene2.footwork_state.setups:
        d_c, _c, _p, rp_c, _rr, _fp = measure_evaluated_stance_drift(
            scene2, s.armature_object, ["foot_ik.L", "foot_ik.R"], 1, 140
        )
        max_sf_drift = max(max_sf_drift, d_c)
        ys_start.append(rp_c[0].y)
        ys_end.append(rp_c[-1].y)

    # Leader (i=0) started and finished farthest along -Y
    assert ys_start[0] < ys_start[1] - 0.8 < ys_start[2] - 1.6, f"Single-file start spacing wrong: {ys_start}"
    assert ys_end[0] < ys_end[1] - 0.8 < ys_end[2] - 1.6, f"Single-file end spacing wrong: {ys_end}"
    assert max_lane_drift < 0.001 and max_sf_drift < 0.001

    print(
        f"  LanesX={[round(x, 2) for x in xs_start]} (Drift={max_lane_drift*1000:.4f}mm) | "
        f"SingleFileEndY={[round(y, 2) for y in ys_end]} (Drift={max_sf_drift*1000:.4f}mm)"
    )
    print("  PASS: Test N")


def test_o_draw_walk_path():
    print("[Test O] Draw Walk Path (Polyline Smoothing, Simplification & Ground Auto-Bind)...")
    from footwork_walk import path_draw

    scene = reset_scene()
    scene.frame_end = 120
    bpy.ops.footwork.create_demo_rig(rig_kind="BIPED")
    arm = bpy.context.active_object

    # Create sloped terrain mesh
    bpy.ops.object.mode_set(mode="OBJECT")
    mesh_data = bpy.data.meshes.new("DrawnGround")
    verts = [(-4.0, 2.0, 0.0), (4.0, 2.0, 0.0), (4.0, -7.0, 0.9), (-4.0, -7.0, 0.9)]
    mesh_data.from_pydata(verts, [], [(0, 1, 2, 3)])
    mesh_data.update()
    ground_obj = bpy.data.objects.new("FW_DrawnGround", mesh_data)
    scene.collection.objects.link(ground_obj)

    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="POSE")

    # 45 noisy freehand points along a curved path over the sloped ground
    pts = []
    for k in range(45):
        t = k / 44.0
        x = 0.9 * math.sin(math.pi * t) + (0.015 if k % 2 else -0.015)
        y = -5.5 * t
        z = 0.9 * ((2.0 - y) / 9.0)
        pts.append(Vector((x, y, z)))

    curve_obj = path_draw.apply_drawn_path(
        bpy.context, arm, pts, hit_ground_obj=ground_obj, tolerance=0.08
    )
    setup = scene.footwork_state.setups[0]
    n_ctrl = len(curve_obj.data.splines[0].bezier_points)
    assert n_ctrl < 18, f"RDP did not simplify 45 raw points enough: {n_ctrl} control points"
    assert setup.path_object == curve_obj
    assert setup.ground_mode == "TERRAIN_MESH" and setup.ground_object == ground_obj

    max_drift, _c, _p, root_pos, _rr, _fp = measure_evaluated_stance_drift(
        scene, arm, ["foot_ik.L", "foot_ik.R"], 1, 120
    )
    travel = (root_pos[-1] - root_pos[0]).length
    assert travel > 2.5, f"Drawn path walk travel too short: {travel:.2f}m"
    assert max_drift < 0.001, f"Drawn path stance drift too high: {max_drift*1000:.4f}mm"

    print(f"  Raw45 -> {n_ctrl} BezierPts | Travel={travel:.2f}m | EndZ={root_pos[-1].z:.2f}m | Drift={max_drift*1000:.4f}mm")
    print("  PASS: Test O")


if __name__ == "__main__":
    test_lifecycle()
    test_a_static_biped_quick_walk()
    test_b_root_parented_existing_cycle_live_scurve_3d()
    test_c_horse_quadruped_reverse_selection()
    test_d_terrain_mesh_snapping()
    test_e_restore_bake_reduce_and_gltf()
    test_f_nurbs_poly_euler_and_ui_integrity()
    test_g_rigify_human_full_workflow()
    test_h_rigify_human_edge_cases()
    test_i_speed_ramps_pauses_and_keyframed_speed()
    test_j_gait_blending_walk_run_sneak()
    test_k_facing_backward_strafe_and_turn_in_place()
    test_l_stairs_and_step_up_detection()
    test_m_look_at_target()
    test_n_multi_character_crowd()
    test_o_draw_walk_path()
    print("\nALL FOOTWORK BLENDER 5.3.1 TESTS PASSED SUCCESSFULLY!")
