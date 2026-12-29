"""Build and export characters: blender -b --factory-startup -P scripts/build.py -- [--quick | --export] [slug ...]   (--export writes models and textures but skips the GPU renders)"""
import json
import math
import sys
import tempfile
from pathlib import Path

import bpy
from mathutils import Vector

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cast import CAST  # noqa: E402
from kit import PARENT, Image  # noqa: E402  (Pillow from .deps)
import numpy as np  # noqa: E402

ROOT = HERE.parent
EXPORT_ONLY = "--export" in sys.argv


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


def joints_are_identity(objs):
    """Roblox animations assume unrotated joints. glTF states node rotations plainly, so check them there."""
    select(objs)
    with tempfile.TemporaryDirectory() as t:
        p = Path(t) / "x.gltf"
        bpy.ops.export_scene.gltf(filepath=str(p), use_selection=True, export_format="GLTF_SEPARATE", export_animations=False, export_yup=True,
                                  export_def_bones=False, export_materials="NONE")
        nodes = json.loads(p.read_text())["nodes"]
    names = {n.get("name"): n for n in nodes}
    return all(b in names and all(abs(q) < 1e-3 for q in names[b].get("rotation", [0, 0, 0, 1])[:3]) for b in PARENT)


def stage():
    s = bpy.context.scene
    s.render.engine = "BLENDER_EEVEE"
    s.eevee.taa_render_samples = 24
    s.view_settings.view_transform = "Standard"
    s.render.image_settings.file_format = "PNG"
    w = bpy.data.worlds.new("w")
    s.world = w
    w.use_nodes = True
    bg = next(n for n in w.node_tree.nodes if n.type == "BACKGROUND")
    bg.inputs[0].default_value = (.80, .84, .95, 1)
    bg.inputs[1].default_value = .62
    for rot, e, col in (((.75, .1, .55), 2.3, (1, .96, .9)), ((1.15, 0, -1.0), .6, (.8, .86, 1)), ((-1.0, 0, 2.6), 1.5, (.9, .92, 1))):
        ld = bpy.data.lights.new("l", "SUN")
        ld.energy, ld.angle, ld.color = e, .15, col
        lo = bpy.data.objects.new("l", ld)
        lo.rotation_euler = rot
        s.collection.objects.link(lo)
    s.render.film_transparent = True
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    s.collection.objects.link(cam)
    s.camera = cam
    cam.data.type = "ORTHO"
    return cam


def shoot(cam, path, yaw, center, size, res=(800, 1000), pitch=.12, floor=None):
    if EXPORT_ONLY:
        return
    s = bpy.context.scene
    s.render.resolution_x, s.render.resolution_y = res
    d = Vector((math.sin(yaw) * math.cos(pitch), -math.cos(yaw) * math.cos(pitch), math.sin(pitch)))
    cam.location = center + d * 14
    cam.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()
    cam.data.ortho_scale = size
    with tempfile.TemporaryDirectory() as t:
        s.render.filepath = t + "/x.png"
        bpy.ops.render.render(write_still=True)
        im = Image.open(t + "/x.png").convert("RGBA")
    w, h = res
    y, x = np.mgrid[0:h, 0:w]
    g = np.clip(np.hypot((x / w - .5) * 1.1, y / h - .42) * 1.25, 0, 1)[..., None]
    bg = np.array([236, 240, 250]) * (1 - g) + np.array([150, 162, 198]) * g
    if floor is not None:  # soft contact shadow
        px = max(w, h) / size
        cy = h / 2 + (center.z - floor) * px * math.cos(pitch)
        a = np.asarray(im)[..., 3]
        cols = np.where(a[int(h * .55):].max(0) > 40)[0]
        cx, rx = (cols.min() + cols.max()) / 2, (cols.max() - cols.min()) * .55 + 1
        bg = bg * (1 - .5 * np.exp(-(((x - cx) / rx) ** 2 + ((y - cy + 4) / (rx * .2)) ** 2) * 1.6))[..., None]
    out = Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8)).convert("RGBA")
    out.alpha_composite(im)
    out.convert("RGB").save(path, quality=88)


def bounds(objs):
    pts = [o.matrix_world @ v.co for o in objs for v in o.data.vertices]
    return Vector([min(p[i] for p in pts) for i in range(3)]), Vector([max(p[i] for p in pts) for i in range(3)])


POSE = {"LeftUpperArm": (0, 0, 1.9), "LeftLowerArm": (0, 0, .6), "RightUpperArm": (-.7, 0, 0), "RightLowerArm": (-1.0, 0, 0),
        "LeftUpperLeg": (-.7, 0, 0), "LeftLowerLeg": (.8, 0, 0), "RightUpperLeg": (.35, 0, 0), "RightLowerLeg": (.4, 0, 0),
        "UpperTorso": (0, .2, 0), "Head": (0, -.2, .12)}


def main(slugs, quick):
    for slug in slugs or CAST:
        out = ROOT / "characters" / slug
        prev = out / "previews"
        prev.mkdir(parents=True, exist_ok=True)
        (out / "clothing").mkdir(exist_ok=True)
        for dressed in (True, False):
            reset()
            stem = slug if dressed else slug + "-body"
            c = CAST[slug](dressed)
            color, normal = c.bake()
            tex, nrm = out / f"{stem}-texture.jpg", out / f"{stem}-normal.jpg"
            if not dressed:
                color, normal = (m.resize((1024, 1024), 1) for m in (color, normal))
            color.save(tex, quality=92)
            normal.resize((1024, 1024), 1).save(nrm, quality=90)
            mat = c.material(tex, nrm)
            arm, objs = c.build(mat)
            pieces = {}
            if not quick:
                fbx(out / f"{stem}.fbx", [arm] + objs)
                assert joints_are_identity([arm] + objs), "rotated joints"
            if dressed and not quick:
                for old in (out / "clothing").glob("*.fbx"):
                    old.unlink()
                small = out / "clothing" / "texture.jpg"  # 1024 is the usual size for a single item
                color.resize((1024, 1024), 1).save(small, quality=84)
                light = c.material(small, None)
                c.classic().save(out / "clothing" / "classic-shirt.png")
                c.classic(True).save(out / "clothing" / "classic-pants.png")
                for name in c.pieces():
                    ob = c.build_piece(name, light)
                    fbx(out / "clothing" / f"{name}.fbx", [ob])
                    ob.hide_render = True
                    pieces[name] = ob
            lo, hi = bounds(objs)
            mid, size = (lo + hi) / 2, max(hi.z - lo.z, (hi.x - lo.x) * 1.25) * 1.12
            cam = stage()
            if dressed:
                shoot(cam, prev / "front.jpg", .4, mid, size, floor=lo.z)
                shoot(cam, prev / "back.jpg", math.pi + .4, mid, size, floor=lo.z)
                head = c.joints["Head"]
                shoot(cam, prev / "face.jpg", .12, Vector((0, 0, head.z + .5)), 2.5, (800, 800), .04)
                for b, r in POSE.items():
                    p = arm.pose.bones[b]
                    p.rotation_mode, p.rotation_euler = "XYZ", r
                shoot(cam, prev / "action.jpg", .45, mid + Vector((0, 0, .15)), size * 1.12)
                for o in objs:
                    o.hide_render = True
                for name, ob in pieces.items():
                    ob.hide_render = False
                    a, b = bounds([ob])
                    shoot(cam, prev / f"item-{name}.jpg", .5, (a + b) / 2, max(b - a) * 1.3, (400, 400), .3)
                    ob.hide_render = True
            else:
                shoot(cam, prev / "body.jpg", .4, mid, size, floor=lo.z)
            tris = sum(len(p.vertices) - 2 for o in objs for p in o.data.polygons)
            print("BUILT", stem, "tris", tris, "size", tuple(round(v, 2) for v in hi - lo), "texture fit", round(c.fit, 2), json.dumps(list(pieces)))
            if quick:  # one sheet to judge the look at a glance
                ims = [Image.open(prev / f"{n}.jpg") for n in ("front", "back", "action")]
                face = Image.open(prev / "face.jpg").resize((1000, 1000))
                sheet = Image.new("RGB", (3400, 1000))
                for i, im in enumerate([*ims, face]):
                    sheet.paste(im, (800 * i, 0))
                sheet.resize((2040, 600), 1).save(prev / "sheet.jpg", quality=88)
                break


args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
main([a for a in args if not a.startswith("--")], "--quick" in args)
