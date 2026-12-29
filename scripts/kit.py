"""Mesh kit for Roblox R15 characters. Blender space: Z up, facing -Y, character's left is +X.

Exports as Y up / facing +Z, which is what Roblox requires. LowerTorso sits at the origin.
"""
import math
import random
from collections import defaultdict

import bpy
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

V = Vector
PARENT = {
    "Root": None, "HumanoidRootNode": "Root", "LowerTorso": "HumanoidRootNode",
    "UpperTorso": "LowerTorso", "Head": "UpperTorso",
}
for _s in ("Left", "Right"):
    PARENT.update({
        f"{_s}UpperArm": "UpperTorso", f"{_s}LowerArm": f"{_s}UpperArm", f"{_s}Hand": f"{_s}LowerArm",
        f"{_s}UpperLeg": "LowerTorso", f"{_s}LowerLeg": f"{_s}UpperLeg", f"{_s}Foot": f"{_s}LowerLeg",
    })
PARTS = [b for b in PARENT if b not in ("Root", "HumanoidRootNode")]
COLUMNS = 32
VIEWS = {  # U, V, ray direction; U x V points back at the viewer
    "front": (V((1, 0, 0)), V((0, 0, 1)), V((0, 1, 0))),
    "back": (V((-1, 0, 0)), V((0, 0, 1)), V((0, -1, 0))),
    "left": (V((0, 1, 0)), V((0, 0, 1)), V((-1, 0, 0))),
    "right": (V((0, -1, 0)), V((0, 0, 1)), V((1, 0, 0))),
}


def smooth(x):
    x = max(0.0, min(1.0, x))
    return x * x * (3 - 2 * x)


def spow(x, p):
    return math.copysign(abs(x) ** p, x)


def side_name(s):
    return "Left" if s > 0 else "Right"


def sample(keys, count):
    """Catmull-Rom through key tuples; returns `count` evenly spaced tuples."""
    if len(keys) < 3 or count <= len(keys) and count < 3:
        a, b = keys[0], keys[-1]
        return [tuple(p + (q - p) * i / (count - 1) for p, q in zip(a, b)) for i in range(count)]
    out = []
    for i in range(count):
        t = i / (count - 1) * (len(keys) - 1)
        j = min(int(t), len(keys) - 2)
        f = t - j
        p1, p2 = keys[j], keys[j + 1]
        p0 = keys[j - 1] if j else p1
        p3 = keys[j + 2] if j + 2 < len(keys) else p2
        out.append(tuple(
            0.5 * (2 * b + (c - a) * f + (2 * a - 5 * b + 4 * c - d) * f * f + (3 * b - a - 3 * c + d) * f ** 3)
            for a, b, c, d in zip(p0, p1, p2, p3)))
    return out


class Character:
    def __init__(self, name, palette):
        self.name = name
        self.colors = list(palette)
        self.palette = palette
        assert len(self.colors) <= COLUMNS
        self.parts = {p: ([], []) for p in PARTS}  # verts, faces(idx, color|uvs, group, piece, kind)
        self.joints = {"Root": V((0, 0, 0)), "HumanoidRootNode": V((0, 0, 0)), "LowerTorso": V((0, 0, 0))}
        self.limbs = {}
        self.waist = (0.5, 0.2)
        self._group = 0
        self.piece = "body"  # clothing item that new geometry belongs to
        self.uvs = {}

    # ---------------------------------------------------------------- mesh primitives
    def group(self):
        self._group += 1
        return self._group

    def add(self, part, verts, faces, color, group=None, pieces=None, kinds=None):
        """color: name, list of names per face, or list of per-corner uv lists."""
        group = group or self.group()
        vs, fs = self.parts[part]
        base = len(vs)
        vs.extend(V(v) for v in verts)
        for i, f in enumerate(faces):
            c = color if isinstance(color, str) else color[i]
            fs.append((tuple(base + k for k in f), c, group, pieces[i] if pieces else self.piece,
                       kinds[i] if kinds else "solid"))

    def loft(self, part, rings, cols, segs=16, splits=(), caps=None, frame=None):
        """Closed tube. ring = (center, rx, r_front, r_back, exponent). splits = [(ring index, next part)].

        cols holds one color or (color, piece) per interval between rings.
        """
        X, Y = frame or (V((1, 0, 0)), V((0, 1, 0)))
        pts = []
        for c, rx, rf, rb, n in rings:
            ring = []
            for k in range(segs):
                a = 2 * math.pi * (k + 0.5) / segs
                x, y = spow(math.cos(a), 2 / n), spow(math.sin(a), 2 / n)
                ring.append(V(c) + X * (x * rx) + Y * (y * (rf if y < 0 else rb)))
            pts.append(ring)
        cuts = [0] + [i for i, _ in splits] + [len(rings) - 1]
        names = [part] + [p for _, p in splits]
        grp = self.group()
        cols = [c if isinstance(c, tuple) else (c, self.piece) for c in cols]
        capcol = [(c, self.piece) for c in caps] if caps else (cols[0], cols[-1])
        for m, pname in enumerate(names):
            lo, hi = cuts[m], cuts[m + 1]
            verts = [p for r in pts[lo:hi + 1] for p in r]
            faces, fc, kinds = [], [], []
            for i in range(hi - lo):
                for k in range(segs):
                    k2 = (k + 1) % segs
                    faces.append((i * segs + k, i * segs + k2, (i + 1) * segs + k2, (i + 1) * segs + k))
                    fc.append(cols[lo + i])
                    kinds.append("shell")
            for end, ring in ((0, lo), (1, hi)):
                verts.append(sum(pts[ring], V()) / segs)
                ci, off = len(verts) - 1, (hi - lo) * segs * end
                color = capcol[end] if ring in (0, len(rings) - 1) else fc[0 if end == 0 else -1]
                for k in range(segs):
                    k2 = (k + 1) % segs
                    faces.append((off + k, off + k2, ci) if end else (off + k2, off + k, ci))
                    fc.append(color)
                    kinds.append("cap")
            self.add(pname, verts, faces, [f[0] for f in fc], grp, [f[1] for f in fc], kinds)

    def ball(self, part, c, r, color, segs=12, rows=8, rot=None, n=2.0):
        r = (r, r, r) if isinstance(r, (int, float)) else r
        rot = rot or Matrix.Identity(3)
        verts = [rot @ V((0, 0, -r[2])) + V(c)]
        for i in range(1, rows):
            ph = -math.pi / 2 + math.pi * i / rows
            for k in range(segs):
                a = 2 * math.pi * k / segs
                q = spow(math.cos(ph), 2 / n)
                verts.append(rot @ V((r[0] * q * spow(math.cos(a), 2 / n), r[1] * q * spow(math.sin(a), 2 / n),
                                      r[2] * spow(math.sin(ph), 2 / n))) + V(c))
        verts.append(rot @ V((0, 0, r[2])) + V(c))
        faces = []
        top = len(verts) - 1
        for k in range(segs):
            k2 = (k + 1) % segs
            faces.append((0, 1 + k2, 1 + k))
            for i in range(rows - 2):
                a = 1 + i * segs
                faces.append((a + k, a + k2, a + segs + k2, a + segs + k))
            faces.append((top - segs + k, top - segs + k2, top))
        self.add(part, verts, faces, color)

    def tube(self, part, path, radius, color, segs=6, closed=False, flat=1.0):
        """Round tube along a path; radius may be a list. Closed paths make a torus."""
        path = [V(p) for p in path]
        n = len(path)
        rad = radius if isinstance(radius, (list, tuple)) else [radius] * n
        verts, faces, up = [], [], None
        for i, p in enumerate(path):
            a = path[(i - 1) % n] if closed or i else p
            b = path[(i + 1) % n] if closed or i < n - 1 else p
            t = (b - a).normalized()
            if up is None:
                up = V((0, 0, 1)) if abs(t.z) < 0.9 else V((0, 1, 0))
            x = up.cross(t).normalized()
            up = t.cross(x).normalized()
            for k in range(segs):
                an = 2 * math.pi * k / segs
                verts.append(p + (x * math.cos(an) + up * math.sin(an) * flat) * rad[i])
        for i in range(n if closed else n - 1):
            j = (i + 1) % n
            for k in range(segs):
                k2 = (k + 1) % segs
                faces.append((i * segs + k, i * segs + k2, j * segs + k2, j * segs + k))
        if not closed:
            for end, i, p in ((0, 0, path[0]), (1, n - 1, path[-1])):
                verts.append(p)
                ci = len(verts) - 1
                for k in range(segs):
                    a, b = i * segs + k, i * segs + (k + 1) % segs
                    faces.append((a, b, ci) if end else (b, a, ci))
        self.add(part, verts, faces, color)

    # ---------------------------------------------------------------- surface patches
    def bvh(self, parts):
        vs, fs = [], []
        for p in [parts] if isinstance(parts, str) else parts:
            pv, pf = self.parts[p]
            fs += [tuple(len(vs) + i for i in f[0]) for f in pf]
            vs += pv
        return BVHTree.FromPolygons(vs, fs)

    def hit(self, onto, u, v, view="front"):
        U, W, D = VIEWS[view]
        tree = onto if isinstance(onto, BVHTree) else self.bvh(onto)
        o = U * u + W * v - D * 10
        loc, nor, _, _ = tree.ray_cast(o, D)
        if loc is None:
            loc, nor, _, _ = tree.find_nearest(U * u + W * v - D * 1.0)
        return loc, nor

    def patch(self, part, fn, color, nu=6, nv=2, lift=0.03, view="front", onto=None, region=None,
              flat=False):
        """Thin closed slab that hugs a surface. fn(s, t) with s, t in 0..1 gives (u, v) in the view plane.

        flat bridges folds: every column sits at its outermost point.
        """
        D = VIEWS[view][2]
        tree = self.bvh(onto or part)
        front, back = [], []
        for j in range(nv + 1):
            for i in range(nu + 1):
                loc, _ = self.hit(tree, *fn(i / nu, j / nv), view)
                front.append(loc - D * lift)
                back.append(loc + D * 0.05)
        w = nu + 1
        if flat:
            for i in range(w):
                out = min(front[j * w + i].dot(D) for j in range(nv + 1))
                for j in range(nv + 1):
                    front[j * w + i] += D * (out - front[j * w + i].dot(D))
        off = len(front)
        faces, uvs = [], []

        def uv(i, j):
            x0, x1 = region or (0, 1)
            e = 0.012
            return (x0 + e + (x1 - x0 - 2 * e) * i / nu, e + (0.5 - 2 * e) * j / nv)

        for j in range(nv):
            for i in range(nu):
                a = j * w + i
                faces.append((a, a + 1, a + w + 1, a + w))
                uvs.append([uv(i, j), uv(i + 1, j), uv(i + 1, j + 1), uv(i, j + 1)])
        nf = len(faces)
        faces += [tuple(off + k for k in reversed(f)) for f in faces[:nf]]
        rim = [i for i in range(w)] + [j * w + nu for j in range(1, nv + 1)]
        rim += [nv * w + i for i in range(nu - 1, -1, -1)] + [j * w for j in range(nv - 1, 0, -1)]
        for a, b in zip(rim, rim[1:] + rim[:1]):
            faces.append((off + a, off + b, b, a))
        cols = (uvs + [color] * (len(faces) - nf)) if region else color
        self.add(part, front + back, faces, cols)

    def rect(self, part, u, v, w, h, color, view="front", nu=4, nv=3, lift=0.03, onto=None, region=None, tilt=0.0,
             round_=0.0, flat=False):
        def fn(s, t):
            x, y = (s - 0.5) * 2, (t - 0.5) * 2
            if round_:
                x, y = x * math.sqrt(1 - round_ * y * y / 2), y * math.sqrt(1 - round_ * x * x / 2)
            x, y = x * w / 2, y * h / 2
            return u + x * math.cos(tilt) - y * math.sin(tilt), v + x * math.sin(tilt) + y * math.cos(tilt)
        self.patch(part, fn, color, nu, nv, lift, view, onto, region, flat)

    # ---------------------------------------------------------------- skinning
    def weights(self, part, p):
        if part == "Head":
            return {"Head": 1.0}
        if "Torso" in part:
            z, b = self.waist
            u = smooth((p.z - z + b) / (2 * b))
            return {"UpperTorso": u, "LowerTorso": 1 - u}
        side = "Left" if part.startswith("Left") else "Right"
        kind = "Arm" if ("Arm" in part or "Hand" in part) else "Leg"
        o, d, s1, s2, b = self.limbs[side + kind]
        s = (p - o).dot(d)
        hi = smooth((s - s1 + b) / (2 * b))
        b2 = b * 0.6
        end = smooth((s - s2 + b2) / (2 * b2))
        tip = "Hand" if kind == "Arm" else "Foot"
        return {f"{side}Upper{kind}": 1 - hi, f"{side}Lower{kind}": hi * (1 - end), side + tip: hi * end}

    # ---------------------------------------------------------------- finish
    def build(self, image_path):
        arm = self._armature()
        tree = self.bvh(PARTS)
        normals = self._normals()
        rays = self._rays(36)
        img = bpy.data.images.load(image_path)
        mat = bpy.data.materials.new(self.name + "_Mat")
        mat.use_nodes = True
        bsdf = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
        tex = mat.node_tree.nodes.new("ShaderNodeTexImage")
        tex.image = img
        mat.node_tree.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        bsdf.inputs["Roughness"].default_value = 0.75
        objs = []
        for part in PARTS:
            vs, fs = self.parts[part]
            me = bpy.data.meshes.new(part + "_Geo")
            me.from_pydata(vs, [], [f[0] for f in fs])
            uvl = me.uv_layers.new(name="UVMap")
            loop_normals, cache = [], {}
            for poly, (idx, color, *_), fn in zip(me.polygons, fs, normals[part]):
                poly.use_smooth = True
                for corner, (li, vi) in enumerate(zip(poly.loop_indices, idx)):
                    n = fn[corner]
                    loop_normals.append(n)
                    if isinstance(color, str):
                        key = (vi, round(n.x, 1), round(n.y, 1), round(n.z, 1))
                        if key not in cache:
                            cache[key] = self._shade(tree, vs[vi], n, rays)
                        uvl.data[li].uv = ((self.colors.index(color) + 0.5) / COLUMNS, 0.51 + 0.48 * cache[key])
                    else:
                        uvl.data[li].uv = color[corner]
            self.uvs[part] = [[tuple(uvl.data[i].uv) for i in q.loop_indices] for q in me.polygons]
            me.normals_split_custom_set(loop_normals)
            me.materials.append(mat)
            ob = bpy.data.objects.new(part + "_Geo", me)
            bpy.context.scene.collection.objects.link(ob)
            groups = {}
            for i, v in enumerate(vs):
                for bone, w in self.weights(part, v).items():
                    if w > 0.001:
                        if bone not in groups:
                            groups[bone] = ob.vertex_groups.new(name=bone)
                        groups[bone].add([i], w, "REPLACE")
            ob.parent = arm
            ob.modifiers.new("Armature", "ARMATURE").object = arm
            objs.append(ob)
        self.material = mat
        return arm, objs

    def pieces(self):
        return sorted({f[3] for _, fs in self.parts.values() for f in fs} - {"body"})

    def build_piece(self, piece, thickness=0.05):
        """One clothing item as a single mesh in wearing position. Fabric tubes become open shells with an inner wall."""
        verts, faces, uvs, index, shell = [], [], [], {}, []
        for part, (vs, fs) in self.parts.items():
            for (idx, _, grp, pc, kind), uv in zip(fs, self.uvs[part]):
                if pc != piece or kind == "cap":
                    continue
                ids = []
                for i in idx:
                    key = (grp, *(round(c, 4) for c in vs[i]))
                    if key not in index:
                        index[key] = len(verts)
                        verts.append(vs[i].copy())
                    ids.append(index[key])
                if len(set(ids)) < 3:
                    continue
                if kind == "shell":
                    shell.append(len(faces))
                faces.append(tuple(ids))
                uvs.append(uv)
        normal, edges = defaultdict(V), {}
        for fi in shell:
            f = faces[fi]
            n = V()
            for a, b in zip(f, f[1:] + f[:1]):
                n += verts[a].cross(verts[b])
                edges[(a, b)] = fi
            for i in f:
                normal[i] += n
        inner = {}
        for i, n in normal.items():
            inner[i] = len(verts)
            verts.append(verts[i] - n.normalized() * thickness)
        for fi in shell:
            faces.append(tuple(inner[i] for i in reversed(faces[fi])))
            uvs.append([(u, 0.51 + (v - 0.51) * 0.55) for u, v in reversed(uvs[fi])])
        for (a, b), fi in edges.items():
            if (b, a) not in edges:
                uv = uvs[fi][faces[fi].index(a)]
                faces.append((b, a, inner[a], inner[b]))
                uvs.append([uv] * 4)
        name = f"{self.name}_{piece}"
        me = bpy.data.meshes.new(name)
        me.from_pydata(verts, [], faces)
        uvl = me.uv_layers.new(name="UVMap")
        for poly, uv in zip(me.polygons, uvs):
            poly.use_smooth = True
            for li, c in zip(poly.loop_indices, uv):
                uvl.data[li].uv = c
        me.set_sharp_from_angle(angle=math.radians(52))
        me.materials.append(self.material)
        ob = bpy.data.objects.new(name, me)
        bpy.context.scene.collection.objects.link(ob)
        return ob

    def _armature(self):
        data = bpy.data.armatures.new(self.name + "_Rig")
        arm = bpy.data.objects.new("Armature", data)
        bpy.context.scene.collection.objects.link(arm)
        bpy.context.view_layer.objects.active = arm
        bpy.ops.object.mode_set(mode="EDIT")
        for name, parent in PARENT.items():
            b = data.edit_bones.new(name)
            b.head = self.joints[name]
            # Every bone points straight up so its exported rotation is identity, like Roblox's own R15 joints.
            b.tail = b.head + V((0, 0, 0.3))
            b.roll = 0
            b.use_deform = name not in ("Root", "HumanoidRootNode")
            if parent:
                b.parent = data.edit_bones[parent]
        bpy.ops.object.mode_set(mode="OBJECT")
        return arm

    def _normals(self, limit=math.cos(math.radians(52))):
        """Corner normals merged by position across parts, so seams between body parts stay invisible."""
        near = defaultdict(list)
        flat = {}
        for part, (vs, fs) in self.parts.items():
            flat[part] = []
            for idx, _, grp, *_ in fs:
                n = V()
                for a, b in zip(idx, idx[1:] + idx[:1]):
                    n += vs[a].cross(vs[b])
                flat[part].append(n)
                for i in idx:
                    near[(grp, *(round(c, 4) for c in vs[i]))].append(n)
        out = {}
        for part, (vs, fs) in self.parts.items():
            out[part] = []
            for (idx, _, grp, *_), n in zip(fs, flat[part]):
                nn = n.normalized() if n.length > 1e-12 else V((0, 0, 1))
                row = []
                for i in idx:
                    s = V()
                    for m in near[(grp, *(round(c, 4) for c in vs[i]))]:
                        if m.length > 1e-12 and m.normalized().dot(nn) > limit:
                            s += m
                    row.append(s.normalized() if s.length > 1e-12 else nn)
                out[part].append(row)
        return out

    @staticmethod
    def _rays(count):
        rng = random.Random(7)
        out = []
        for i in range(count):
            r, a = math.sqrt((i + rng.random()) / count), 2 * math.pi * i * 0.618034
            out.append(V((r * math.cos(a), r * math.sin(a), math.sqrt(max(0, 1 - r * r)))))
        return out

    @staticmethod
    def _shade(tree, p, n, rays, reach=0.7):
        q = V((0, 0, 1)).rotation_difference(n)
        occ = 0.0
        for r in rays:
            _, _, _, d = tree.ray_cast(p + n * 0.025, q @ r, reach)
            if d is not None:
                occ += 1 - d / reach
        return max(0.0, 1 - 1.15 * occ / len(rays)) * (0.88 + 0.12 * (n.z * 0.5 + 0.5))
