"""Runs inside blender.exe: keyframe two trajectory arrays and render an mp4."""
import json
import math
import os
import sys

import bpy
import numpy as np

def _make_capsule():
    """Cylinder with hemispherical caps, joined into one object (unit radius)."""
    bpy.ops.mesh.primitive_cylinder_add(radius=1.0, depth=2.0, vertices=16)
    cyl = bpy.context.object
    for z in (1.0, -1.0):
        bpy.ops.mesh.primitive_uv_sphere_add(radius=1.0, segments=16, ring_count=8,
                                             location=(0.0, 0.0, z))
        sph = bpy.context.object
        cyl.select_set(True)
        sph.select_set(True)
        bpy.context.view_layer.objects.active = cyl
        bpy.ops.object.join()
    bpy.context.view_layer.objects.active = cyl
    return cyl


SHAPES = {
    "box": lambda: bpy.ops.mesh.primitive_cube_add(size=2.0),
    "sphere": lambda: bpy.ops.mesh.primitive_uv_sphere_add(radius=1.0, segments=16, ring_count=10),
    "cylinder": lambda: bpy.ops.mesh.primitive_cylinder_add(radius=1.0, depth=2.0, vertices=20),
    # Blender 5 reports having a capsule primitive but the operator is not
    # registered in background mode, so build one from a cylinder plus two spheres
    "capsule": _make_capsule,
}


def make_material(name, rgba):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = rgba
        bsdf.inputs["Roughness"].default_value = 0.6
    return mat


def clear():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def build(job):
    d = np.load(job["npz"], allow_pickle=False)
    static = d["static"]
    if static.ndim == 3:                       # [2, N, 14]
        static_gt, static_pr = static[0], static[1]
        pos_gt, pos_pr = d["pos"][0], d["pos"][1]
        quat_gt, quat_pr = d["quat"][0], d["quat"][1]
    else:
        raise ValueError("npz needs static/pos/quat with a leading 2 for gt/pred")
    clear()
    sc = bpy.context.scene
    sc.render.fps = int(job["fps"])
    sc.render.resolution_x, sc.render.resolution_y = job["res"]
    sc.render.resolution_percentage = 100
    engine = job.get("engine", "BLENDER_EEVEE")
    try:
        sc.render.engine = engine
    except TypeError:
        sc.render.engine = "BLENDER_EEVEE"
    frames_dir = os.path.join(job["frames_dir"], "f_")
    os.makedirs(job["frames_dir"], exist_ok=True)
    sc.render.filepath = frames_dir
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGB"
    n_frames = int(pos_gt.shape[0])
    if job.get("max_frames"):
        n_frames = min(n_frames, int(job["max_frames"]))
    sc.frame_start, sc.frame_end = 1, n_frames

    # lights + world
    bpy.ops.object.light_add(type="SUN", location=(4, -6, 8))
    bpy.context.object.data.energy = 4.0
    bpy.context.scene.world = bpy.data.worlds.new("W")
    bpy.context.scene.world.use_nodes = True
    bg = bpy.context.scene.world.node_tree.nodes["Background"]
    bg.inputs[0].default_value = (0.05, 0.06, 0.08, 1.0)
    bg.inputs[1].default_value = 1.0

    gt_mat = make_material("gt", (0.25, 0.55, 0.95, 1.0))
    pr_mat = make_material("pred", (0.95, 0.45, 0.2, 1.0))

    names = ("box", "sphere", "cylinder", "capsule")
    parts_path = job.get("parts_path")
    parts = np.load(parts_path) if parts_path else None

    def build_side(stat, pos, quat, y_off, mat, tag):
        objs = []
        for i in range(stat.shape[0]):
            half = stat[i, 8:11] * 16.0
            idx = int(np.argmax(stat[i, 11:11 + len(names)]))
            shape = names[idx]
            if shape == "box" and half.max() > 5.0:
                continue                       # skip the ground, added separately
            SHAPES[shape]()
            ob = bpy.context.object
            ob.name = f"{tag}{i}"
            ob.scale = tuple(float(x) for x in half)
            bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
            ob.data.materials.append(mat)
            ob.rotation_mode = "QUATERNION"
            objs.append(ob)
        # rigidly attached parts (table legs etc.): static decoration, placed from
        # the parent's first frame and never animated
        built_parts = []
        if parts is not None:
            for i in range(min(parts.shape[0], stat.shape[0])):
                for k in range(parts.shape[1]):
                    row = parts[i, k]
                    if row[0] < 0:                 # -1 marks an empty slot
                        continue
                    p_half = np.abs(row[1:4])
                    if p_half.max() <= 0:
                        continue
                    SHAPES[names[int(row[0])]]()
                    ob = bpy.context.object
                    ob.name = f"{tag}part{i}{k}"
                    ob.scale = tuple(float(x) for x in p_half)
                    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
                    ob.data.materials.append(mat)
                    ob.rotation_mode = "QUATERNION"
                    base = pos[0, i].astype(float)
                    q0 = quat[0, i].astype(float)
                    off_v = row[4:7].astype(float)
                    from mathutils import Quaternion, Vector as V
                    off_v = Quaternion((q0[0], q0[1], q0[2], q0[3])) @ V(off_v)
                    ob.location = (float(base[0] + off_v.x), float(base[1] + y_off),
                                   float(base[2] + off_v.z))
                    ob.rotation_quaternion = (q0[0], q0[1], q0[2], q0[3])
                    built_parts.append(ob)
        return objs, built_parts

    def build_ground(y_off):
        bpy.ops.mesh.primitive_cube_add(size=2.0)
        g = bpy.context.object
        g.scale = (7.0, 3.2, 0.05)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        g.location = (0.0, y_off, -0.05)
        g.data.materials.append(make_material(f"floor{y_off}", (0.18, 0.18, 0.2, 1.0)))

    layout = job.get("layout", "side")
    off = 0.0 if layout == "overlay" else 2.4
    if layout == "overlay":
        build_ground(0.0)
        pr_mat = make_material("pred2", (0.95, 0.45, 0.2, 0.55))
    else:
        build_ground(-off)
        build_ground(off)
    objs_gt, parts_gt = build_side(static_gt, pos_gt, quat_gt, -off, gt_mat, "gt")
    objs_pr, parts_pr = build_side(static_pr, pos_pr, quat_pr, off, pr_mat, "pr")
    for ob in parts_gt + parts_pr:
        ob.keyframe_insert("location", frame=1)

    # keyframes (entity index -> object), skipping the ground entries
    idx_gt = [i for i in range(static_gt.shape[0]) if not (static_gt[i, 8:11].max() * 16.0 > 5.0)]
    idx_pr = [i for i in range(static_pr.shape[0]) if not (static_pr[i, 8:11].max() * 16.0 > 5.0)]
    for f in range(n_frames):
        for k, i in enumerate(idx_gt):
            ob = objs_gt[k]
            p = pos_gt[f, i].astype(float)
            ob.location = (float(p[0]), float(p[1] - off), float(p[2]))
            q = quat_gt[f, i].astype(float)
            ob.rotation_quaternion = (float(q[0]), float(q[1]), float(q[2]), float(q[3]))
            ob.keyframe_insert("location", frame=f + 1)
            ob.keyframe_insert("rotation_quaternion", frame=f + 1)
        for k, i in enumerate(idx_pr):
            ob = objs_pr[k]
            p = pos_pr[f, i].astype(float)
            ob.location = (float(p[0]), float(p[1] + off + (0.03 if off == 0.0 else 0.0)), float(p[2]))
            q = quat_pr[f, i].astype(float)
            ob.rotation_quaternion = (float(q[0]), float(q[1]), float(q[2]), float(q[3]))
            ob.keyframe_insert("location", frame=f + 1)
            ob.keyframe_insert("rotation_quaternion", frame=f + 1)

    from mathutils import Vector

    # auto-frame: fit both rows (gt at y-2.4, pred at y+2.4) over the whole clip so
    # the objects are actually visible in the rendered comparison
    pts = pos_gt.reshape(-1, 3).astype(float)
    lo = pts.min(axis=0)
    hi = pts.max(axis=0)
    cx = float((lo[0] + hi[0]) / 2)
    cz = float((lo[2] + hi[2]) / 2)
    extent_y = float(hi[1] - lo[1]) + 2 * off
    extent_x = float(hi[0] - lo[0])
    radius = max(0.5 * max(extent_x, extent_y) + 0.8, 1.8)   # keep a sane minimum frame
    target = Vector((cx, 0.0, cz))
    direction = Vector((0.75, -0.45, 0.55)).normalized()
    cam_loc = target + direction * (2.2 * radius)
    bpy.ops.object.camera_add(location=cam_loc)
    cam = bpy.context.object
    cam.rotation_euler = (target - cam_loc).to_track_quat("-Z", "Y").to_euler()
    cam.data.lens = 35
    sc.camera = cam
    bpy.ops.render.render(animation=True)
    print("RENDER_DONE", job["frames_dir"])


def main():
    argv = sys.argv[sys.argv.index("--") + 1:]
    with open(argv[0], "r", encoding="utf-8") as fh:
        job = json.load(fh)
    build(job)


main()
