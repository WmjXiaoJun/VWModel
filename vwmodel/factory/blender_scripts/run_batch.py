"""Runs inside blender.exe: build SceneSpecs, step the rigid body world, export npz.

Called as:
    blender -b --factory-startup --python run_batch.py -- <job.json>

job.json = {"specs": [...], "out_dir": "...", "workdir": "..."}

This file must stay free of randomness: everything is baked into the spec so
that two runs of the same job produce byte-identical trajectories.
"""
import json
import os
import sys
import traceback

import bpy
import numpy as np

SHAPE_OPS = {
    "box": lambda: bpy.ops.mesh.primitive_cube_add(size=2.0),
    "sphere": lambda: bpy.ops.mesh.primitive_uv_sphere_add(radius=1.0, segments=20, ring_count=12),
    "cylinder": lambda: bpy.ops.mesh.primitive_cylinder_add(radius=1.0, depth=2.0, vertices=24),
}

COLLISION_SHAPE = {"box": "BOX", "sphere": "SPHERE", "cylinder": "CYLINDER"}


def reset_scene(spec):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.fps = int(spec["fps"])
    sc.frame_start = 1
    sc.frame_end = int(spec["n_frames"])
    sc.use_gravity = bool(spec.get("use_gravity", True))
    sc.gravity = tuple(spec["gravity"])
    bpy.ops.rigidbody.world_add()
    rbw = sc.rigidbody_world
    rbw.substeps_per_frame = int(spec.get("substeps", 10))
    rbw.solver_iterations = int(spec.get("iterations", 20))
    rbw.time_scale = 1.0
    if rbw.point_cache is not None:
        rbw.point_cache.frame_start = 1
        rbw.point_cache.frame_end = int(spec["n_frames"])
    return sc


def force_linear(obj):
    """Keyframes default to BEZIER; actuator motion must be constant speed."""
    ad = obj.animation_data
    if ad is None or ad.action is None:
        return
    action = ad.action
    fcurves = []
    try:
        fcurves = list(action.fcurves)
    except Exception:
        fcurves = []
    if not fcurves:
        try:
            for layer in action.layers:
                for strip in layer.strips:
                    for bag in strip.channelbags:
                        fcurves.extend(list(bag.fcurves))
        except Exception:
            fcurves = []
    for fc in fcurves:
        for kp in fc.keyframe_points:
            kp.interpolation = "LINEAR"
        fc.update()


def build_entity(e, acts_by_eid, n_frames, fps):
    SHAPE_OPS[e["shape"]]()
    ob = bpy.context.object
    ob.name = e["name"]
    ob.scale = tuple(e["half"])
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    ob.location = tuple(e["pos"])
    q = e.get("quat", (1.0, 0.0, 0.0, 0.0))
    if tuple(q) != (1.0, 0.0, 0.0, 0.0):
        ob.rotation_mode = "QUATERNION"
        ob.rotation_quaternion = tuple(q)

    rb_type = "PASSIVE" if e["etype"] == "static" else "ACTIVE"
    bpy.ops.rigidbody.object_add(type=rb_type)
    rb = ob.rigid_body
    rb.mass = float(e["mass"]) if e["etype"] != "static" else 1.0
    rb.friction = float(e["friction"])
    rb.restitution = float(e["restitution"])
    rb.linear_damping = float(e["lin_damp"])
    rb.angular_damping = float(e["ang_damp"])
    rb.collision_shape = COLLISION_SHAPE[e["shape"]]
    rb.use_margin = False
    rb.use_deactivation = False
    rb.kinematic = e["etype"] == "kinematic"

    act = acts_by_eid.get(e["eid"])
    if act is not None and e["etype"] == "kinematic":
        start = np.asarray(e["pos"], float)
        d = np.asarray(act["direction"], float)
        d = d / max(np.linalg.norm(d), 1e-9)
        travel = float(act["speed"]) * (int(act["end_frame"]) - int(act["start_frame"])) / fps
        end = start + d * travel
        keys = [(1, start), (int(act["start_frame"]), start),
                (int(act["end_frame"]), end), (int(n_frames), end)]
        ob.rotation_mode = "QUATERNION"
        for f, loc in keys:
            ob.location = tuple(float(x) for x in loc)
            ob.keyframe_insert("location", frame=f)
        force_linear(ob)
    return ob


def export(spec, objects, acts_by_eid):
    n_frames = int(spec["n_frames"])
    n = len(objects)
    pos = np.zeros((n_frames, n, 3), np.float32)
    quat = np.zeros((n_frames, n, 4), np.float32)
    sc = bpy.context.scene
    for f in range(1, n_frames + 1):
        sc.frame_set(f)
        dg = bpy.context.evaluated_depsgraph_get()
        for i, ob in enumerate(objects):
            mw = ob.evaluated_get(dg).matrix_world
            loc = mw.to_translation()
            q = mw.to_quaternion()
            pos[f - 1, i] = (loc.x, loc.y, loc.z)
            quat[f - 1, i] = (q.w, q.x, q.y, q.z)
    return pos, quat


def action_series(spec, entity_index, n_frames, fps):
    action = np.zeros((n_frames, len(entity_index), 6), np.float32)
    acts = {a["eid"]: a for a in spec["actions"]}
    for name, idx in entity_index.items():
        a = acts.get(name)
        if a is None:
            continue
        d = np.asarray(a["direction"], float)
        d = d / max(np.linalg.norm(d), 1e-9)
        f0, f1 = int(a["start_frame"]), int(a["end_frame"])
        action[f0 - 1:f1, idx, 0:3] = (d * float(a["speed"])).astype(np.float32)
    return action


def run_spec(spec, workdir):
    sys.path.insert(0, workdir)
    from vwmodel import geom, schema

    fps = float(spec["fps"])
    dt = 1.0 / fps
    n_frames = int(spec["n_frames"])
    acts_by_eid = {a["eid"]: a for a in spec["actions"]}

    reset_scene(spec)
    objects = []
    entity_index = {}
    for i, e in enumerate(spec["entities"]):
        objects.append(build_entity(e, acts_by_eid, n_frames, fps))
        entity_index[e["eid"]] = i

    pos, quat = export(spec, objects, acts_by_eid)

    dt_arr = np.full(n_frames, dt, np.float64)
    linvel = np.gradient(pos.astype(np.float64), dt, axis=0)
    angvel = np.zeros_like(pos)
    if n_frames >= 3:
        angvel[1:-1] = geom.angular_velocity(quat[:-2], quat[2:], 2 * dt)
        angvel[0] = geom.angular_velocity(quat[0], quat[1], dt)
        angvel[-1] = geom.angular_velocity(quat[-2], quat[-1], dt)

    n = len(spec["entities"])
    static = np.stack([
        schema.build_static(
            mass=e["mass"], friction=e["friction"], restitution=e["restitution"],
            lin_damp=e["lin_damp"], ang_damp=e["ang_damp"],
            etype=e["etype"], half=tuple(e["half"]), shape=e["shape"],
        ) for e in spec["entities"]
    ]).astype(np.float32)

    action = action_series(spec, entity_index, n_frames, fps)

    gravity = np.asarray(spec["gravity"], np.float64)
    use_gravity = bool(spec.get("use_gravity", True))
    glob = np.stack([
        schema.build_glob(gravity, dt, use_gravity, (t + 1) / n_frames, n / schema.MAX_ENTITIES)
        for t in range(n_frames)
    ]).astype(np.float32)

    mask = (
        (np.abs(pos[:, :, 0]) < 14.5)
        & (np.abs(pos[:, :, 1]) < 14.5)
        & (pos[:, :, 2] > -1.0)
    )

    meta = {
        "family": spec["family"],
        "seed": spec["seed"],
        "n_ent": n,
        "action_mode": spec.get("action_mode", "geom_actuator"),
        "backend": "blender",
        "fps": int(spec["fps"]),
        "substeps": int(spec.get("substeps", 10)),
        "iterations": int(spec.get("iterations", 20)),
        "pair_id": spec.get("pair_id", ""),
        "variant": spec.get("variant", "ref"),
        "schema_version": schema.SCHEMA_VERSION,
    }
    return {
        "static": static,
        "pos": pos,
        "quat": quat,
        "linvel": linvel.astype(np.float32),
        "angvel": angvel.astype(np.float32),
        "action": action,
        "glob": glob,
        "mask": mask,
        "meta_json": np.array(json.dumps(meta)),
    }


def main():
    argv = sys.argv[sys.argv.index("--") + 1:]
    with open(argv[0], "r", encoding="utf-8") as fh:
        job = json.load(fh)
    workdir = job["workdir"]
    if workdir not in sys.path:
        sys.path.insert(0, workdir)
    ok, failed = 0, 0
    for path in job["specs"]:
        with open(path, "r", encoding="utf-8") as fh:
            spec = json.load(fh)
        out = os.path.join(job["out_dir"], os.path.basename(path).replace(".json", ".npz"))
        try:
            arrays = run_spec(spec, workdir)
            np.savez(out, **arrays)
            ok += 1
        except Exception:
            failed += 1
            print("SCENE_FAILED", os.path.basename(path))
            traceback.print_exc()
    print(f"BLENDER_BATCH_DONE ok={ok} failed={failed}")


main()
