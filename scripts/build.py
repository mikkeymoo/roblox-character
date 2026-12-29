"""Build and export characters: blender -b --factory-startup -P scripts/build.py -- [slug ...]"""
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cast import CAST  # noqa: E402

ROOT = HERE.parent


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.unit_settings.system = "NONE"  # 1 Blender unit = 1 stud
    s.frame_start = s.frame_end = 1


def select(objs):
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]


def fbx(path, objs):
    select(objs)
    bpy.ops.export_scene.fbx(
        filepath=str(path), use_selection=True, object_types={"ARMATURE", "MESH"}, apply_scale_options="FBX_SCALE_UNITS",
        axis_forward="-Z", axis_up="Y", add_leaf_bones=False, bake_anim=False, use_custom_props=True,
        path_mode="COPY", embed_textures=True, mesh_smooth_type="OFF", use_armature_deform_only=False)


def glb(path, objs):
    select(objs)
    bpy.ops.export_scene.gltf(filepath=str(path), use_selection=True, export_format="GLB", export_animations=False,
                              export_yup=True, export_def_bones=False)


def stage(objs):
    s = bpy.context.scene
    s.render.engine = "BLENDER_EEVEE"
    s.eevee.taa_render_samples = 16  # default 64 takes ~10 s a frame on a small GPU
    s.view_settings.view_transform = "Standard"
    s.render.image_settings.file_format = "PNG"
    w = bpy.data.worlds.new("w")
    s.world = w
    w.use_nodes = True
    bg = next(n for n in w.node_tree.nodes if n.type == "BACKGROUND")
    bg.inputs[0].default_value = (.62, .72, .86, 1)
    bg.inputs[1].default_value = .75
    for rot, e in (((.8, .1, .5), 2.4), ((1.1, 0, -1.0), .7), ((-1.0, 0, 2.6), 1.0)):
        ld = bpy.data.lights.new("l", "SUN")
        ld.energy, ld.angle = e, .2
        lo = bpy.data.objects.new("l", ld)
        lo.rotation_euler = rot
        s.collection.objects.link(lo)
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    s.collection.objects.link(cam)
    s.camera = cam
    cam.data.type = "ORTHO"
    return cam


def shoot(cam, path, yaw, center, size, res=(640, 800), pitch=.1):
    s = bpy.context.scene
    s.render.resolution_x, s.render.resolution_y = res
    d = Vector((math.sin(yaw) * math.cos(pitch), -math.cos(yaw) * math.cos(pitch), math.sin(pitch)))
    cam.location = center + d * 12
    cam.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()
    cam.data.ortho_scale = size
    s.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


def bounds(objs):
    pts = [o.matrix_world @ v.co for o in objs for v in o.data.vertices]
    lo = Vector([min(p[i] for p in pts) for i in range(3)])
    return lo, Vector([max(p[i] for p in pts) for i in range(3)])


def main(slugs):
    for slug in slugs or CAST:
        out = ROOT / "characters" / slug
        prev = out / "previews"
        prev.mkdir(parents=True, exist_ok=True)
        tex = str(out / f"{slug}-texture.png")
        for dressed in (True, False):
            reset()
            c = CAST[slug](dressed)
            arm, objs = c.build(tex)
            stem = slug if dressed else slug + "-body"
            fbx(out / f"{stem}.fbx", [arm] + objs)
            glb(out / f"{stem}.glb", [arm] + objs)
            pieces = {}
            if dressed:
                for old in (out / "clothing").glob("*.fbx"):
                    old.unlink()
                for name in c.pieces():
                    if name == "shirt":
                        continue
                    ob = c.build_piece(name)
                    fbx(out / "clothing" / f"{name}.fbx", [ob])
                    ob.hide_render = True
                    pieces[name] = ob
                if "shirt" in c.pieces():
                    inner = CAST[slug](True, undershirt=True)
                    extra, hidden = inner.build(tex)
                    ob = inner.build_piece("shirt")
                    for o in [*hidden, extra]:
                        bpy.data.objects.remove(o)
                    fbx(out / "clothing" / "shirt.fbx", [ob])
                    ob.hide_render = True
                    pieces["shirt"] = ob
            lo, hi = bounds(objs)
            mid, size = (lo + hi) / 2, max(hi.z - lo.z, (hi.x - lo.x) * 1.25) * 1.12
            cam = stage(objs)
            if dressed:
                shoot(cam, prev / "front.png", .35, mid, size)
                shoot(cam, prev / "back.png", math.pi + .35, mid, size)
                arm.pose.bones["LeftUpperArm"].rotation_mode = "XYZ"
                for b, r in (("LeftUpperArm", (0, 0, 2.0)), ("LeftLowerArm", (0, 0, .5)), ("RightUpperArm", (-.7, 0, 0)),
                             ("RightLowerArm", (-1.1, 0, 0)), ("LeftUpperLeg", (-.75, 0, 0)), ("LeftLowerLeg", (.9, 0, 0)),
                             ("RightUpperLeg", (.35, 0, 0)), ("RightLowerLeg", (.4, 0, 0)), ("UpperTorso", (0, .2, 0)),
                             ("Head", (0, -.2, .12))):
                    p = arm.pose.bones[b]
                    p.rotation_mode = "XYZ"
                    p.rotation_euler = r
                shoot(cam, prev / "action.png", .45, mid + Vector((0, 0, .15)), size * 1.12)
                for o in objs:
                    o.hide_render = True
                for name, ob in pieces.items():
                    ob.hide_render = False
                    a, b = bounds([ob])
                    shoot(cam, prev / f"item-{name}.png", .5, (a + b) / 2, max(b - a) * 1.25, (360, 360), .35)
                    ob.hide_render = True
            else:
                shoot(cam, prev / "body.png", .35, mid, size)
            tris = {o.name: sum(len(p.vertices) - 2 for p in o.data.polygons) for o in objs}
            print("BUILT", stem, "tris", sum(tris.values()), "size", tuple(round(v, 2) for v in hi - lo), list(pieces))


main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
