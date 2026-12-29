"""Re-import every export and check it against Roblox's published R15 body rules."""
import json
import struct
import sys
from collections import Counter
from pathlib import Path

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kit import PARENT, PARTS  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
LIMB = lambda s, k: [f"{s}Upper{k}", f"{s}Lower{k}", s + ("Hand" if k == "Arm" else "Foot")]  # noqa: E731
ASSETS = {"Head": (["Head"], 4000, (3, 3, 3)), "Torso": (["UpperTorso", "LowerTorso"], 1750, (4, 4, 4))}
for _s in ("Left", "Right"):
    ASSETS[_s + "Arm"] = (LIMB(_s, "Arm"), 1248, None)
    ASSETS[_s + "Leg"] = (LIMB(_s, "Leg"), 1248, None)
MESH_LIMIT = 20000  # Studio's per-mesh import ceiling
ITEM_LIMIT = 4000   # avatar accessory and layered clothing budget


def tris(me):
    return sum(len(p.vertices) - 2 for p in me.polygons)


def shells(me):
    """(open edges, inside-out component count) after welding split vertices by position."""
    ids, key = {}, []
    for v in me.vertices:
        key.append(ids.setdefault(tuple(round(c, 5) for c in v.co), len(ids)))
    root = list(range(len(me.vertices)))

    def find(i):
        while root[i] != i:
            root[i] = root[root[i]]
            i = root[i]
        return i

    edges = Counter()
    for p in me.polygons:
        vs = list(p.vertices)
        for a, b in zip(vs, vs[1:] + vs[:1]):
            root[find(a)] = find(b)
            if key[a] != key[b]:
                edges[(key[a], key[b])] += 1
    vol = Counter()
    for p in me.polygons:
        vs = [me.vertices[i].co for i in p.vertices]
        for i in range(1, len(vs) - 1):
            vol[find(p.vertices[0])] += vs[0].dot(vs[i].cross(vs[i + 1])) / 6
    return sum(1 for (a, b), n in edges.items() if edges[(b, a)] != n), sum(1 for x in vol.values() if x < -1e-6)


def load(path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=str(path))
    return [o for o in bpy.data.objects if o.type == "MESH"], [o for o in bpy.data.objects if o.type == "ARMATURE"]


def extent(objs):
    pts = [o.matrix_world @ v.co for o in objs for v in o.data.vertices]
    return [(min(p[i] for p in pts), max(p[i] for p in pts)) for i in range(3)]


def character(path, body):
    bad = []
    objs, arms = load(path)
    names = {o.name: o for o in objs}
    if set(names) != {p + "_Geo" for p in PARTS}:
        return [f"mesh names {sorted(names)}"], ""
    if len(arms) != 1 or {b.name: b.parent.name if b.parent else None for b in arms[0].data.bones} != PARENT:
        bad.append("bone hierarchy")
    for o in objs:
        gap, flipped = shells(o.data)
        if gap:
            bad.append(f"{o.name} open edges {gap}")
        if flipped:
            bad.append(f"{o.name} inside-out pieces {flipped}")
        for v in o.data.vertices:
            w = [g.weight for g in v.groups if g.weight > 0]
            if not 1 <= len(w) <= 4 or abs(sum(w) - 1) > 0.01:
                bad.append(f"{o.name} weights {w}")
                break
        if not any(n.type == "TEX_IMAGE" and n.image and n.image.size[0] == 1024 for n in o.data.materials[0].node_tree.nodes):
            bad.append(f"{o.name} texture")
        if tris(o.data) > MESH_LIMIT:
            bad.append(f"{o.name} tris")
    total = extent(objs)
    size = [b - a for a, b in total]
    if body:
        for asset, (parts, budget, cap) in ASSETS.items():
            group = [names[p + "_Geo"] for p in parts]
            n = sum(tris(o.data) for o in group)
            if n > budget:
                bad.append(f"{asset} {n} tris > {budget}")
            if cap and any(b - a > c for (a, b), c in zip(extent(group), cap)):
                bad.append(f"{asset} too large")
        if not (1 <= size[0] <= 8 and .5 <= size[1] <= 4 and 4 <= size[2] <= 10):
            bad.append(f"size {size}")
    # Facing: sneakers and toes reach further forward (-Y in Blender, +Z in Roblox) than back.
    fy = extent([names["LeftFoot_Geo"]])[1]
    if -fy[0] <= fy[1]:
        bad.append("facing backwards")
    if extent([names["LeftHand_Geo"]])[0][0] <= 0:
        bad.append("left/right swapped")
    with open(path.with_suffix(".glb"), "rb") as f:
        f.seek(12)
        nodes = json.loads(f.read(struct.unpack("<I4s", f.read(8))[0]))["nodes"]
    turned = [n["name"] for n in nodes if n.get("name") in PARENT and any(abs(q) > 1e-3 for q in n.get("rotation", [0, 0, 0, 1])[:3])]
    if turned:
        bad.append(f"rotated joints {turned}")
    return bad, f"{sum(tris(o.data) for o in objs)} tris, {size[0]:.2f} x {size[2]:.2f} x {size[1]:.2f} studs"


def main():
    failed = 0
    for d in sorted((ROOT / "characters").iterdir()):
        jobs = [(d / f"{d.name}.fbx", False), (d / f"{d.name}-body.fbx", True)]
        for path, body in jobs:
            bad, info = character(path, body)
            failed += bool(bad)
            print("FAIL" if bad else "OK", path.name, info, "; ".join(bad))
        for path in sorted((d / "clothing").glob("*.fbx")):
            objs, _ = load(path)
            gap, flipped = shells(objs[0].data)
            n = tris(objs[0].data)
            bad = [m for t, m in ((len(objs) != 1, "not one mesh"), (gap, f"open edges {gap}"), (flipped, f"inside-out {flipped}"),
                                  (n > ITEM_LIMIT, "over 4000 tris")) if t]
            failed += bool(bad)
            print("FAIL" if bad else "OK", f"{d.name}/{path.name}", n, "tris", "; ".join(bad))
    print("ALL PASSED" if not failed else f"FAIL total {failed}")
    sys.exit(bool(failed))


main()
