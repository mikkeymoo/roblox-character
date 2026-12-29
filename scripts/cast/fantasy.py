"""Fantasy originals. Each function takes dressed=True for the full look, False for the plain body."""
import math
from contextlib import contextmanager
from functools import lru_cache

import numpy as np
from fabric import *  # noqa: F403
from figure import Figure, ring_angles
from kit import V, interp, over, rgb, smooth, ss, unit
from wardrobe import *  # noqa: F403

TAU = 2 * math.pi
UP = np.array((0, 0, 1.0))


# ==================================================================== rig
def _key(v):
    return (round(v[0], 4), round(v[1], 4), round(v[2], 4))


class Fig(Figure):
    """Props and long garments need their own skinning; position-along-the-arm weights would bend a sword."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.custom = {}

    def weights(self, part, p):
        fn = self.custom.get(_key(p))
        return fn(p) if fn else super().weights(part, p)


@contextmanager
def skinned(c, fn):
    seen = {p: len(v[0]) for p, v in c.parts.items()}
    yield
    for p, (vs, _) in c.parts.items():
        for v in vs[seen[p]:]:
            c.custom[_key(v)] = fn


def rigid(c, bone):
    return skinned(c, lambda p: {bone: 1.0})


def skirt_rig(c, hip, knee, wide=.35, most=.85):
    """Long cloth follows the legs, so a raised knee carries the hem instead of punching through it."""
    def fn(p):
        t = smooth((hip - p.z) / max(hip - knee, .1)) * most
        low = smooth((knee + .15 - p.z) / .5)
        left = smooth((p.x + wide) / (2 * wide))
        w = {"LowerTorso": 1 - t, "LeftUpperLeg": t * left * (1 - low), "RightUpperLeg": t * (1 - left) * (1 - low),
             "LeftLowerLeg": t * left * low, "RightLowerLeg": t * (1 - left) * low}
        if p.z > c.waist[0] - c.waist[1]:
            u = smooth((p.z - c.waist[0] + c.waist[1]) / (2 * c.waist[1]))
            return {"UpperTorso": u, "LowerTorso": 1 - u}
        top = sorted(w.items(), key=lambda kv: -kv[1])[:4]
        n = sum(v for _, v in top)
        return {k: v / n for k, v in top}
    return skinned(c, fn)


def neck_rig(c, z, blend=.35):
    def fn(p):
        u = smooth((p.z - z + blend) / (2 * blend))
        w = {"Head": u, "UpperTorso": 1 - u}
        return w
    return skinned(c, fn)


@contextmanager
def piece(c, name):
    c.on(name)
    yield
    c.on("body")


# ==================================================================== geometry
def loft(c, part, rows, paint, **kw):
    """Closed surface from cross sections, wound outward whichever way the sections travel."""
    P = np.array(rows, float)
    Q = np.concatenate([P, P[:, :1]], 1)
    a, b, d, e = Q[:-1, :-1], Q[:-1, 1:], Q[1:, 1:], Q[1:, :-1]
    vol = (a * np.cross(b, d)).sum() + (a * np.cross(d, e)).sum()
    for i, flip in ((0, True), (-1, False)):
        m = P[i].mean(0)
        u, v = Q[i, :-1], Q[i, 1:]
        if flip:
            u, v = v, u
        vol += (u * np.cross(v, m)).sum()
    if vol < 0:
        P = P[:, ::-1]
    return c.surf(part, P, paint, **{"kind": "solid", **kw})


def slab(c, part, outline, origin, U, W, th, paint, bulge=0.0, centre=(0, 0), **kw):
    """A flat or domed cut-out with thickness. outline: (u, w) points, star shaped around centre."""
    o, U, W = np.array(origin, float), unit(np.array(U, float)), unit(np.array(W, float))
    N = unit(np.cross(U, W))
    pts, mid = np.array(outline, float), np.array(centre, float)
    reach = np.linalg.norm(pts - mid, axis=1).max()
    levels = [(.03, 1), (.4, 1), (.75, 1), (.93, 1), (1, .7), (1, -.7), (.93, -1), (.75, -1), (.4, -1), (.03, -1)]
    if reach < .34:  # leaves, petals and studs repeat dozens of times
        levels = [(.05, 1), (.6, 1), (1, .5), (1, -.5), (.6, -1), (.05, -1)]
    rows = []
    for k, s in levels:
        q = mid + (pts - mid) * k
        r = np.linalg.norm(q - mid, axis=1) / reach
        z = s * th / 2 + bulge * (1 - r ** 2)
        rows.append(o + q[:, :1] * U + q[:, 1:] * W + z[:, None] * N)
    return loft(c, part, rows, paint, **{"bump": .4, **kw})


def smooth_path(pts, n):
    """Catmull-Rom through the control points."""
    p = np.array(pts, float)
    p = np.concatenate([[2 * p[0] - p[1]], p, [2 * p[-1] - p[-2]]])
    out = []
    for t in np.linspace(0, len(p) - 3, n):
        i = min(int(t), len(p) - 4)
        f = t - i
        a, b, cc, d = p[i:i + 4]
        out.append(.5 * (2 * b + (cc - a) * f + (2 * a - 5 * b + 4 * cc - d) * f * f + (3 * b - a - 3 * cc + d) * f ** 3))
    return np.array(out)


def curve(c, part, ctrl, radii, paint, segs=9, n=14, **kw):
    rad = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(radii)), radii)
    return c.tube(part, smooth_path(ctrl, n), rad, paint, segs, **kw)


def sheet(c, part, keys, paint, mid=math.pi / 2, th=.05, segs=22, rings=14, wave=0.0, folds=9, **kw):
    """A curved panel: cape, tabard, collar. keys: (z, rx, ry, half angle[, y shift]) from bottom to top."""
    z0, z1 = keys[0][0], keys[-1][0]
    rows = []
    for i in range(rings):
        t = i / (rings - 1)
        z = z0 + (z1 - z0) * t
        k = interp(keys, z)
        rx, ry, half = k[:3]
        dy = k[3] if len(k) > 3 else 0
        a = mid + np.linspace(-half, half, segs)
        w = 1 + wave * np.sin((a - mid) * folds) * (1 - t * .8)
        row = []
        for o, aa, ww in ((th, a, w), (0, a[::-1], w[::-1])):
            row.append(np.stack([(rx + o) * np.cos(aa) * ww, (ry + o) * np.sin(aa) * ww + dy, np.full(segs, z)], 1))
        rows.append(np.concatenate(row))
    return c.surf(part, rows, paint, cap="strip", kind="solid", **kw)


def head_shell(c, z0, z1, gap, off, th, paint, part="Head", rings=8, segs=24, **kw):
    """Headwear that wraps the skull but leaves the face open."""
    rows = []
    for i in range(rings):
        t = i / (rings - 1)
        z = z0 + (z1 - z0) * t
        g = gap(t) if callable(gap) else gap
        a = -math.pi / 2 + np.linspace(g, TAU - g, segs)
        rows.append(np.concatenate([c.head_ring(z, a, off + th), c.head_ring(z, a[::-1], off)]))
    return c.surf(part, rows, paint, cap="strip", kind="solid", **kw)


def head_dome(c, z0, off, paint, rise=0.0, segs=30, rows=9, tilt=0.0, part="Head", flare=0.0, **kw):
    cz, rz = c.h[0], c.h[4]
    a = ring_angles(segs)
    top = cz + rz * .97
    P = []
    for i in range(rows):
        t = i / (rows - 1)
        z = z0 + (top - z0) * math.sin(t * math.pi / 2)
        r = c.head_ring(z, a, off + flare * (1 - t) ** 6)
        r[:, 2] += rise * t - tilt * r[:, 1] * (1 - t)
        P.append(r)
    m = P[-1].mean(0)
    for k, dz in ((.65, .06), (.3, .09), (.04, .1)):
        P.append(m + (P[-1] - m) * k + (0, 0, dz))
    return loft(c, part, P, paint, **kw)


def project(img, a, b, cx, cy, w):
    """Sample flat artwork by two world coordinates. Returns color, alpha."""
    s = np.asarray(img.convert("RGBA"), float) / 255
    ih, iw = s.shape[:2]
    h = w * ih / iw
    px = ((a - cx) / w + .5) * iw - .5
    py = (.5 - (b - cy) / h) * ih - .5
    ok = (px >= 0) & (py >= 0) & (px < iw - 1.01) & (py < ih - 1.01)
    i, j = np.where(ok, py, 0).astype(int), np.where(ok, px, 0).astype(int)
    fy, fx = (py - i)[..., None], (px - j)[..., None]
    q = (s[i, j] * (1 - fx) + s[i, j + 1] * fx) * (1 - fy) + (s[i + 1, j] * (1 - fx) + s[i + 1, j + 1] * fx) * fy
    return q[..., :3], q[..., 3] * ok


def star_points(r0, r1, n=5, turn=math.pi / 2):
    return [((r0 if i % 2 == 0 else r1) * math.cos(turn + i * math.pi / n), (r0 if i % 2 == 0 else r1) * math.sin(turn + i * math.pi / n))
            for i in range(2 * n)]


@lru_cache(None)
def star_art(fill="#ffd54a", edge="#8a5a10"):
    im, d = art(200)
    pts = [(100 + x, 100 - y) for x, y in star_points(92, 40)]
    d.polygon(pts, fill=fill, outline=edge, width=8)
    d.polygon([(100 + x * .45, 100 - y * .45) for x, y in star_points(92, 40)], fill="#fff2b0")
    return im


def moon_art():
    im, d = art(200)
    d.ellipse((20, 20, 180, 180), fill="#fbe7a0", outline="#8a6a20", width=7)
    d.ellipse((65, 5, 205, 145), fill=(0, 0, 0, 0))
    return im


# ==================================================================== materials
def plate(base="#9ba6ba", trim="#c9a14a", seed=0, rivet=.17, edge=.075, dents=6, gloss=.3, extra=None):
    """Beaten steel: painted reflections, brushing, dents, scratches, grime, a raised trim with rivets."""
    def paint(c):
        c.shade, c.gloss = .85, gloss
        L, W = c.L, c.W
        r = np.random.default_rng(seed + 5)
        col = metal_ramp(c, base)
        col = col * (1 + (c.noise(.014, .45, seed + 1) - .5)[..., None] * .14 + (c.noise(.3, .3, seed + 2, 3) - .5)[..., None] * .3)
        h = (c.noise(.18, .18, seed + 3, 2) - .5) * .018
        for _ in range(dents):
            x, y, q = r.uniform(-W / 2, W / 2), r.uniform(.15, .85) * L, r.uniform(.035, .085)
            a, b = c.dx(x), c.Y - y
            d = np.hypot(a, b * 1.3) / q
            h = h - .028 * np.exp(-d ** 2)
            lit = np.exp(-((d - .75) / .3) ** 2) * np.clip(-b / q, 0, 1)
            col = col * (1 - .28 * np.exp(-d ** 2) * np.clip(b / q + .5, 0, 1))[..., None]
            col = over(col, "#f4f7ff", lit * .6)
        for _ in range(int(W * L * 7) + 5):
            x, y, t, ln = r.uniform(-W / 2, W / 2), r.uniform(0, L), r.uniform(.3, 1.2), r.uniform(.04, .16)
            d, _ = c.seg(x, y, x + ln * math.cos(t), y + ln * math.sin(t))
            col = over(col, "#eef1fa", c.aa(d - .0035) * .65)
            col = over(col, "#3a3c4a", c.aa(np.abs(d - .009) - .003) * .35)
        e = np.minimum(c.Y, L - c.Y)
        grime = np.clip((c.noise(.12, .12, seed + 8, 3) - .45) * 3, 0, 1) * (1 - ss(edge, edge + .2, e))
        col = over(col, "#4a3628", grime * .65)
        if extra:
            col, h = extra(c, col, h)
        if edge:
            m = c.aa(e - edge)
            band = metal_ramp(c, trim) * (1 + (c.noise(.05, .05, seed + 9) - .5)[..., None] * .25)
            col = over(col, band, m)
            h = h + .022 * ss(.012, -.012, e - edge)
            col = col * (1 - .55 * np.exp(-((e - edge - .006) / .008) ** 2))[..., None]
            col = over(col, "#ffffff", np.exp(-((e - edge + .014) / .007) ** 2) * .4)
            if rivet:
                n = max(3, round(W / rivet))
                for y in (edge / 2, L - edge / 2):
                    a = (c.X + W / 2) % (W / n) - W / n / 2
                    d = np.hypot(a, c.Y - y)
                    q = edge * .34
                    col = over(col, "#35281c", c.aa(d - q - .008) * .8)
                    col = over(col, metal_ramp(c, trim) * 1.1, c.aa(d - q))
                    col = over(col, "#fffbe8", c.aa(np.hypot(a + q * .3, c.Y - y - q * .3) - q * .35))
                    h = h + .022 * np.sqrt(np.clip(1 - (d / q) ** 2, 0, 1))
        return np.clip(col, 0, 1), h
    return paint


def chainmail(base="#8f98ab"):
    def paint(c):
        c.shade = .6
        p = .05
        row = np.floor(c.Y / (p * .72))
        a = (c.X + (row % 2) * p / 2) % p - p / 2
        b = c.Y % (p * .72) - p * .36
        d = np.abs(np.hypot(a, b * 1.15) - p * .34)
        m = np.clip(1 - d / (p * .2), 0, 1)
        return metal_ramp(c, base) * (.45 + .7 * m[..., None]), m * .01
    return paint


def leather(base="#7a4a2c", seed=0, stitched=True, edge=.04, studs=0.0, stud="#d9b25a", crease=1.0, extra=None):
    def paint(c):
        L, W = c.L, c.W
        h = drape(c, 14, .4, .35, .035, .014 * crease, seed=seed) + (c.noise(.035, .035, seed + 1) - .5) * .008
        col = weave(c, base, .05, seed)
        col = col * (1 + (c.noise(.35, .35, seed + 2, 3) - .5)[..., None] * .5)
        col = over(col, np.clip(rgb(base) * 1.6 + .06, 0, 1), np.clip((c.noise(.09, .07, seed + 3, 3) - .58) * 3.5, 0, 1) * .5)
        col = col * (1 - .28 * (c.noise(.022, .022, seed + 4) > .7))[..., None]
        e = np.minimum(c.Y, L - c.Y)
        if extra:
            col, h = extra(c, col, h)
        if edge:
            m = c.aa(e - edge)
            col = over(col, rgb(base) * .55, m)
            h = h + .014 * ss(.01, -.01, e - edge)
        if stitched:
            for y in (edge + .028, L - edge - .028):
                col, h = stitch(c, col, h, -W / 2, y, W / 2, y, "#e8c98e")
        if studs:
            n = max(3, round(W / studs))
            for y in (edge + .075, L - edge - .075):
                a = (c.X + W / 2) % (W / n) - W / n / 2
                d = np.hypot(a, c.Y - y)
                col = over(col, "#2a1a10", c.aa(d - .033))
                col = over(col, metal_ramp(c, stud), c.aa(d - .025))
                h = h + .022 * np.sqrt(np.clip(1 - (d / .025) ** 2, 0, 1))
        return np.clip(col, 0, 1), h
    return paint


def motif(c, a, b, p):
    """A damask flower repeated on a diamond grid."""
    row = np.floor(b / (p * .6))
    x = (a + (row % 2) * p / 2) % p - p / 2
    y = b % (p * .6) - p * .3
    r, t = np.hypot(x, y * 1.25), np.arctan2(y, x)
    flower = c.aa(np.abs(r - p * (.16 + .08 * np.cos(4 * t))) - p * .035)
    return np.maximum(flower, c.aa(r - p * .05))


def fabric_(base, seed=0, folds=1.0, pattern=None, ink=None, p=.3, hem=0.0, hem_color="#d9a93c", hem_ink="#6a1f2a", top=0.0, extra=None, sheen=0.0):
    """Heavy cloth with drape, optional woven pattern and an embroidered hem."""
    def paint(c):
        c.gloss = sheen
        L, W = c.L, c.W
        h = drape(c, int(10 + W * 4), 1.45, min(L * .7, .9), .08, .03 * folds, .0, .8, jitter=.2, seed=seed)
        h += drape(c, 14, .5, .4, .045, .016 * folds, .2, .95, seed=seed + 1)
        col = weave(c, base, .045, seed)
        if pattern == "damask":
            col = over(col, ink, motif(c, c.X, c.Y, p) * .75)
        for y0, size, on in ((hem / 2, hem, hem), (L - top / 2, top, top)):
            if on:
                d = np.abs(c.Y - y0) - size / 2
                m = c.aa(d)
                col = over(col, rgb(hem_color) * (1 + c.grain(.09, seed)[..., None]), m)
                a = (c.X % (size * .9)) - size * .45
                dia = np.abs(a) + np.abs(c.Y - y0) - size * .27
                col = over(col, hem_ink, c.aa(dia))
                col = over(col, "#fff0c0", c.aa(dia + size * .14))
                col = over(col, hem_ink, c.aa(np.abs(d + size * .1) - .006))
                col = over(col, "#fff0c0", c.aa(np.abs(d + .004) - .006) * ((c.X % .04) < .028))
                h = h * (1 - m) + m * .018
        if extra:
            col, h = extra(c, col, h)
        return np.clip(col, 0, 1), h
    return paint


def fur_trim(base, tip, dark, seed=0):
    return fur(base, tip, dark, seed, None, .12)


def fur_band(c, part, path, rad, base, tip, dark, ln=.16, n=60, closed=False, down=-.6, seed=0, segs=9, flat=1.0):
    """A thick fur roll with tufts breaking its outline."""
    path = np.array(path, float)
    c.tube(part, path, rad, fur_trim(base, tip, dark, seed), segs, closed=closed, bump=1, flat=flat)
    spike = lambda q: (over(over(q.flat(dark), base, ss(0, .45, q.v)), tip, ss(.45, 1, q.v)), q.zero)  # noqa: E731
    r = np.random.default_rng(seed)
    mid = path.mean(0)
    rads = np.broadcast_to(rad, (len(path),))
    pts, out, wide = [], [], []
    for i in range(n):
        t = i / n * (len(path) - (0 if closed else 1))
        k, f = int(t), t % 1
        p = path[k % len(path)] * (1 - f) + path[(k + 1) % len(path)] * f
        d = unit(unit((p - mid) * (1, 1, 0)) * .8 + r.normal(0, .5, 3) + (0, 0, down))
        pts.append(p + d * rads[k % len(path)] * .75)
        out.append(d)
    c.fringe(pts, out, spike, ln, .05, "tuft" + dark, part, .5, seed)


def gem(color, glow=1.0):
    def paint(c):
        c.shade, c.gloss = 0.0, .9
        facet = np.floor(c.u * 9) % 2
        col = c.flat(color) * (.7 + .45 * facet + .25 * (np.floor(c.v * 4) % 2))[..., None]
        core = np.clip(-c.N[..., 1], 0, 1) ** 3 * glow
        col = over(col, np.clip(rgb(color) + .55, 0, 1), core * .8)
        return np.clip(col, 0, 1), c.zero
    return paint


def gold(base="#e6b23c"):
    def paint(c):
        c.shade, c.gloss = .7, .4
        col = metal_ramp(c, base) * (1 + (c.noise(.06, .06, 3, 2) - .5)[..., None] * .3)
        return np.clip(col, 0, 1), (c.noise(.04, .04, 4) - .5) * .006
    return paint


def wood(base="#7a4c28", seed=0):
    def paint(c):
        s = c.noise(.018, c.L * .6, seed) * .65 + c.noise(.05, .25, seed + 1) * .35
        col = c.flat(base) * (.6 + .8 * s)[..., None]
        for i in range(5):
            r = np.random.default_rng(seed + i)
            d = np.hypot(c.dx(r.uniform(-c.W / 2, c.W / 2)) * 2.4, c.Y - r.uniform(0, c.L))
            col = over(col, "#3a2010", np.exp(-((d - .05) / .02) ** 2) * .7)
        return np.clip(col, 0, 1), s * .014
    return paint


def wrap(base="#4a2b1c", pitch=.09):
    """Cord or strap wound around a grip."""
    def paint(c):
        t = ((c.Y + c.X * .35) / pitch) % 1
        col = weave(c, base, .06) * (.65 + .6 * np.sin(t * math.pi))[..., None]
        return col, np.sin(t * math.pi) * .012
    return paint


def scales(base, hi, lo, size=.11, seed=0, belly=None):
    """Overlapping rounded scales, each lit at its tip."""
    def paint(c):
        rows = c.Y / (size * .62)
        best_d, edge = np.full(c.X.shape, 9.0), c.zero.copy()
        for k in (1, 0):
            row = np.floor(rows) + k
            n = max(3, round(c.W / size))
            s = c.W / n
            a = (c.X + (row % 2) * s / 2) % s - s / 2
            b = c.Y - row * size * .62
            d = np.hypot(a / (s * .62), b / (size * .8))
            inside = (d < 1) & (best_d > 1)
            best_d = np.where(inside, d, best_d)
            edge = np.where(inside, d, edge)
        inside = best_d < 9
        t = np.where(inside, edge, 1.0)
        col = weave(c, base, .05, seed)
        col = col * (1 + (c.noise(.3, .3, seed + 1, 3) - .5)[..., None] * .55)
        col = over(col, hi, np.clip((t - .45) * 2, 0, 1) * (t < .9) * .75)
        col = over(col, lo, ss(.82, 1.0, t))
        h = (1 - t ** 2) * .022
        if belly is not None:
            col, h = belly(c, col, h)
        c.gloss = .12
        return np.clip(col, 0, 1), h
    return paint


def ridged(base, tip, rings=.1):
    """Horn and claw: growth ridges, dark root, pale point."""
    def paint(c):
        c.gloss = .25
        col = c.flat(base) * (1 - ss(.3, 1, c.v))[..., None] + c.flat(tip) * ss(.3, 1, c.v)[..., None]
        t = (c.Y / rings + .25 * c.noise(.1, .1, 2)) % 1
        col = col * (.72 + .4 * np.sqrt(t))[..., None] * (1 + (c.noise(.02, .2, 5) - .5)[..., None] * .3)
        return np.clip(col, 0, 1), t * .016
    return paint


def leafpaint(a, b, vein="#cfe58a", seed=0):
    def paint(c):
        col = c.flat(a) * (1 - ss(.05, .45, np.minimum(c.v, 1 - c.v)))[..., None] + c.flat(b) * ss(.05, .45, np.minimum(c.v, 1 - c.v))[..., None]
        col = col * (1 + (c.noise(.07, .07, seed, 3) - .5)[..., None] * .35)
        mid = np.minimum(np.minimum(c.u, 1 - c.u), np.abs(c.u - .5))
        col = over(col, vein, np.clip(1 - mid / .03, 0, 1) * .85)
        side = np.clip(1 - np.abs(((c.u * 14 + np.minimum(c.v, 1 - c.v) * 5) % 2) - 1) / .22, 0, 1)
        col = over(col, vein, side * .3)
        return np.clip(col, 0, 1), np.clip(1 - mid / .04, 0, 1) * .014
    return paint


def leaf_outline(ln, w, n=14):
    """Stem at (0, 0), point at (0, -ln)."""
    t = np.linspace(0, TAU, n, endpoint=False)
    y = -(1 - np.cos(t)) / 2
    x = np.sin(t) * np.abs(np.sin(t)) ** -.15 if False else np.sin(t)
    return [(x[i] * w * (1 + .35 * (-y[i] < .5) * -y[i]) * (1 - .25 * (-y[i]) ** 3), y[i] * ln) for i in range(n)]


def leaf(c, part, at, out, ln, w, paint, share, droop=1.0, roll=0.0):
    out = unit(np.array(out, float))
    U = unit(np.cross(UP, out))
    W = unit(UP + out * (-.45 * droop))
    U = unit(U * math.cos(roll) + W * math.sin(roll))
    W = unit(np.cross(out, U))
    if W[2] < 0:
        W = -W
    slab(c, part, leaf_outline(ln, w, 10), at, U, W, .025, paint, bulge=.025, centre=(0, -ln * .5), share=share)


# ==================================================================== hair and accessories
def braid(c, part, ctrl, r, base, tip, dark, n=12, tie="#d9a93c", share="braid"):
    """Interlocking lobes along a path, tied off with a tassel."""
    path = smooth_path(ctrl, n)
    lock = strand(base, tip, dark)
    for i in range(n - 1):
        p, q = path[i], path[i + 1]
        t = unit(q - p)
        side = unit(np.cross(t, (0, -1, 0)))
        k = 1 - .35 * i / n
        s = 1 if i % 2 else -1
        a = p + side * s * r * .5 * k - t * r * .35
        b = q - side * s * r * .25 * k + t * r * .25
        c.tube(part, smooth_path([a, (a + b) / 2 + side * s * r * .22, b], 6), np.array([.3, .8, 1, .95, .7, .25]) * r * k, lock, 8, share=share)
    end = path[-1]
    d = unit(end - path[-2])
    c.tube(part, [end - d * .04, end + d * .06], r * .55, leather(tie, edge=0, stitched=False), 8, share=share + "tie")
    r_ = np.random.default_rng(4)
    for i in range(9):
        c.clump(end + d * .05 + r_.normal(0, .02, 3), d + r_.normal(0, .25, 3), r * 2.4, r * .28, .2, .5, share + "tassel", lock, part, up=(0, -1, 0))


def lock_row(c, share, lock, spec, part="Head", seed=0):
    """spec: (root, direction, length, width, sag)."""
    r = np.random.default_rng(seed)
    for root, way, ln, w, sag in spec:
        c.clump(root, way, ln * r.uniform(.9, 1.1), w * r.uniform(.9, 1.1), sag, .45, share, lock, part, n=6, up=(0, -1, 0.001))


def sweep(c, lock, share, az0, z0, az1, z1, w, off=.07, droop=0.0, n=10):
    """A lock combed across the skull: it follows the surface instead of spiking away from it."""
    pts = []
    for t in np.linspace(0, 1, 5):
        z = z0 + (z1 - z0) * t ** 1.7
        pts.append(c.head_point(az0 + (az1 - az0) * t, z, off + droop * t * t)[0])
    curve(c, "Head", pts, [w * .55, w, w * .85, .006], lock, 8, n, flat=.42, up=(0, -1, .001), share=share)


def cap_hair(c, base, dark, lo_back=-.4, hairline=.55, off=.04, paint=None, streak=.5, part_x=None):
    """Smooth scalp shell with combed streaks."""
    cz, rz = c.h[0], c.h[4]
    a = ring_angles(30)
    down = .5 - .5 * np.sin(a)
    rows = []
    for q in (0, .15, .35, .55, .75, .9):
        lo = np.where(down > .5, hairline - (hairline - .05) * np.clip(1 - (down - .5) * 2.6, 0, 1), lo_back + (.05 - lo_back) * down * 2)
        z = cz + rz * (lo + (.96 - lo) * q)
        rows.append(np.stack([c.head_ring(zz, np.array([aa]), off + .03 * math.sin(q * 3))[0] for zz, aa in zip(z, a)]))
    m = rows[-1].mean(0)
    for k, dz in ((.65, .05), (.3, .09), (.04, .1)):
        rows.append(m + (rows[-1] - m) * k + (0, 0, dz))

    def combed(q):
        s = q.noise(.022, .7, 4) * .65 + q.noise(.06, .5, 6) * .35
        col = q.flat(dark) * (1 - ss(.35, .7, s))[..., None] + q.flat(base) * ss(.35, .7, s)[..., None]
        band = np.exp(-((q.P[..., 2] - (cz + rz * .78) - (s - .5) * .25) / .07) ** 2)
        col = over(col, np.clip(rgb(base) * 1.7 + .15, 0, 1), band * streak * (s > .45))
        if part_x is not None:
            col = over(col, dark, np.exp(-((q.P[..., 0] - part_x) / .025) ** 2))
        return col, s * .022
    loft(c, "Head", rows, paint or combed)


def belt(c, z, h, color, buckle="#e6b23c", off=.1, studs=.16, segs=30):
    c.torso(z - h / 2, z + h / 2, off, leather(color, edge=.03, studs=studs), 5, segs, rim=(True, True), bump=1)
    p = np.array(c.front(0, z))
    ring = [(x, p[1] - .035, z + zz) for x, zz in ((-h * .7, -h * .55), (h * .7, -h * .55), (h * .7, h * .55), (-h * .7, h * .55))]
    c.tube("LowerTorso", ring, .04, gold(buckle), 8, closed=True)
    c.tube("LowerTorso", [(0, p[1] - .05, z), (h * .7, p[1] - .06, z)], .025, gold(buckle), 6)


def boots(c, x, floor, L, W, H, upper, sole="#2a1c14", toe_up=0.0, turn=.16, y=.02, cap=None):
    """Lofted foot with its own sole; the shaft is a limb added by the caller."""
    prof = [(0, .9, .92, .92), (.04, 1.02, 1.02, 1.02), (.17, 1.03, 1.03, 1.03), (.2, .96, .97, .96), (.36, .97, .96, .96), (.5, .93, .86, .94),
            (.66, .84, .66, .9), (.82, .76, .48, .87), (.96, .72, .34, .88), (1.05, .6, .25, .8)]

    def boot(q):
        col, h = upper(q)
        z = q.P[..., 2] - floor
        m = q.aa(z - H * .19)
        col = over(col, weave(q, sole, .08), m)
        h = h * (1 - m) + m * (.01 + .008 * np.sin(q.X * 90))
        col = over(col, "#c9a86a", q.aa(np.abs(z - H * .23) - .008) * ((q.X % .05) < .034))
        if cap:
            cc, ch = cap(q)
            k = q.aa((q.P[..., 1] - y) + L * .34) * q.aa(H * .19 - z)
            col, h = over(col, cc, k), h * (1 - k) + (ch + .02) * k
        return col, h

    for s in (1, -1):
        X, Y = c.foot_frame(s, x, turn)
        o = np.array((x * s, y, floor))
        a = ring_angles(22)
        sn = np.sin(a)
        rows = []
        for z, w, f, b in prof:
            row = o + X * (W / 2 * w * np.sign(np.cos(a)) * np.abs(np.cos(a)) ** .8)[:, None] + Y * (
                np.where(sn < 0, L * .64 * f, L * .36 * b) * np.sign(sn) * np.abs(sn) ** .85)[:, None] + np.array((0, 0, H * z))
            row[:, 2] += toe_up * H * np.clip(-sn, 0, 1) ** 4
            rows.append(row)
        c.surf(side_name(s) + "Foot", rows, boot, kind="solid", scale=1.3, bump=.6)


def side_name(s):
    return "Left" if s > 0 else "Right"


def arm_at(c, s, d, off=(0, 0, 0)):
    o, axis, *_ = c.limbs[side_name(s) + "Arm"]
    return np.array(o) + np.array(axis) * d + np.array(off)


def leg_at(c, s, d, off=(0, 0, 0)):
    o, axis, *_ = c.limbs[side_name(s) + "Leg"]
    return np.array(o) + np.array(axis) * d + np.array(off)


def band(c, kind, s, d, ln, keys, paint, extra=.05, segs=16, rings=5):
    """A cuff or vambrace hugging part of a limb."""
    c.limb(kind, d, d + ln, keys, paint, off=extra, rings=rings, segs=segs, rim=(True, True), sides=(s,), bump=1)


def ring_path(c, z, off, n=24, a0=0.0, a1=TAU, dz=None):
    rx, rf, rb, p = interp(c.tkeys, z)
    out = []
    for i in range(n):
        a = a0 + (a1 - a0) * i / (n if a1 - a0 >= TAU - 1e-6 else n - 1)
        co, si = math.cos(a), math.sin(a)
        out.append(((rx + off) * math.copysign(abs(co) ** (2 / p), co), ((rf if si < 0 else rb) + off) * math.copysign(abs(si) ** (2 / p), si),
                    z + (dz(a) if dz else 0)))
    return out


def strap(c, pts, w, paint, lift=.035, part="UpperTorso", back=False, n=14, parts=("UpperTorso", "LowerTorso")):
    """A flat strap laid across the chest or back through (x, z) points."""
    tree = c.bvh(parts)
    k = np.linspace(0, 1, len(pts))
    t = np.linspace(0, 1, n)
    path = []
    for x, z in zip(np.interp(t, k, [p[0] for p in pts]), np.interp(t, k, [p[1] for p in pts])):
        h = np.array(c.front(x, z, back=back, tree=tree))
        path.append(h + (0, lift if back else -lift, 0))
    c.tube(part, path, w, paint, 8, flat=.35, up=(0, 1, 0), bump=.5)


# ==================================================================== sir dentworth
def sir_dentworth(dressed):
    tone, blush = "#f4bd98", "#e2695a"
    c = Fig("sir-dentworth", dressed, tone, blush, 190)
    keys = [(-.5, .7, .55, .58, 2.6), (-.2, .9, .82, .74, 2.4), (.2, 1.04, 1.08, .82, 2.2), (.55, 1.02, 1.02, .82, 2.2),
            (1.0, .95, .78, .74, 2.4), (1.4, .86, .62, .62, 2.6), (1.64, .56, .46, .46, 2.3), (1.8, .34, .34, .36, 2)]
    c.set_torso(keys, .4, 1.8, .2)
    c.set_limb("Arm", (.92, 0, 1.28), .34, .54, 1.04, .17)
    c.set_limb("Leg", (.46, 0, -.3), .05, .5, .98, .15)
    ak = [(-.2, .12, .12), (-.08, .27, .28), (.2, .29, .3), (.54, .23, .24), (.8, .24, .25), (1.04, .17, .18), (1.16, .16, .17)]
    lk = [(-.3, .34, .36), (.05, .4, .42), (.5, .28, .3), (.75, .28, .3), (.98, .2, .22), (1.12, .2, .22)]

    def draw(f):
        for s in (1, -1):
            f.glow(s * .36, -.2, .14, .1, "#ff6150", .6)
        f.eye(1, .22, .05, .15, .165, "#3f7ac9", (-.015, -.01), .2, .03, .04, .52, .022, tone, .02)
        f.eye(-1, .22, .05, .15, .165, "#3f7ac9", (.015, -.01), .2, .03, .04, .52, .022, tone, .02)
        f.stroke([(.08, .27), (.23, .34), (.39, .29)], [.025, .045, .012], "#8a4a20", .05)
        f.stroke([(-.08, .3), (-.24, .4), (-.39, .34)], [.025, .045, .012], "#8a4a20", .05)
        f.mouth(0, -.36, .3, -.01, -.13, .3, .5, .02, gap=.035)
        for s in (1, -1):
            f.stroke([(0, -.2), (s * .13, -.25), (s * .3, -.22), (s * .41, -.12)], [.055, .06, .035, .004], "#9a4f22", .05)
            f.stroke([(s * .03, -.21), (s * .18, -.235), (s * .32, -.19)], [.008, .016, .004], "#d98a45")
        for x, z in ((.3, -.05), (.38, -.09), (-.33, -.07), (-.27, -.11)):
            f.ink("#c9704a", f.aa(np.hypot(f.x - x, f.z - z) - .012) * .7)

    c.head(2.3, .62, .57, .56, .64, draw, 2.4, 2.5, 1.12, neck=(1.6, .25))
    c.ears(2.26, .16)
    c.nose(2.22, (.13, .12, .11))
    if not dressed:
        c.nude(1.82, ak, 1.14, lk, 1.05, (.51, -1.68, .86, .48, .4), hand=.21, unitard=True)
        return c

    mail = chainmail()
    with piece(c, "mail"):
        c.torso(-.4, 1.76, .01, mail, 14, 30, rim=(False, True))
        c.limb("Arm", -.1, 1.0, ak, mail, off=.0, rings=10, segs=14)
    with piece(c, "bottom"):
        c.limb("Leg", -.2, 1.0, lk, mail, rings=8, segs=14, rim=(False, False))
    with piece(c, "gauntlets"):
        c.hands(.24, plate("#8d98ae", edge=0, dents=1, seed=31), share="gauntlet")
        for s in (1, -1):
            band(c, "Arm", s, .72, .38, [(.7, .3, .31), (.82, .27, .28), (1.1, .2, .21)], plate(seed=12, dents=2, edge=.055, rivet=.13))
    with piece(c, "cuirass"):
        c.torso(.22, 1.62, .1, plate(seed=2, dents=9, edge=.09, rivet=.2), 14, 36, bump=1, flare=lambda t: .025 * math.sin(math.pi * t), scale=1.15)
        for i, (z0, z1) in enumerate(((-.02, .3), (-.24, .06), (-.46, -.16))):
            c.torso(z0, z1, .12 + .012 * i, plate("#8a95ab", seed=4 + i, dents=3, edge=.05, rivet=.22), 5, 32, bump=1,
                    flare=lambda t: .07 * (1 - t))
        for z, off, rad in ((1.6, .11, .085), (1.72, .09, .075)):
            c.tube("UpperTorso", ring_path(c, z, off, 24), rad, plate("#a5b0c4", seed=80, dents=2, edge=0, rivet=0), 9, closed=True, share=None)
    with piece(c, "tabard"):
        crest = tabard_crest()
        red = "#b4262f"

        def tab(q):
            col, h = fabric_(red, 6, .8)(q)
            x, z = q.P[..., 0], q.P[..., 2]
            front = q.P[..., 1] < 0
            chk = ((np.floor(x / .17) + np.floor(z / .17)) % 2) * (z < -.2)
            col = col * (1 - .24 * chk)[..., None]
            k = np.clip(np.abs(x) / .56, 0, 1.2)
            bottom = -1.15 + .14 * np.abs(((x / .28) % 1) - .5) * 2
            d = np.minimum(.475 - np.abs(x) - .0 * k, z - bottom)
            trim = q.aa(np.abs(d - .06) - .045)
            col = over(col, metal_ramp(q, "#e6b23c"), trim)
            col = over(col, "#5a1018", q.aa(np.abs(d - .115) - .008))
            art_, a = project(crest, x, z, 0, .62, .72)
            col = over(col, art_, a * front)
            return col, h + .014 * trim + .012 * a * front
        skirt = [(-1.12, 1.06, 1.2, .5), (-.6, 1.08, 1.27, .5), (-.1, 1.1, 1.32, .47), (.2, 1.14, 1.32, .47), (.65, 1.1, 1.22, .48),
                 (1.0, 1.03, 1.0, .48), (1.38, .94, .8, .48), (1.6, .68, .66, .5)]
        with skirt_rig(c, -.35, -.9, most=.7):
            sheet(c, "LowerTorso", skirt, tab, -math.pi / 2, .04, 20, 26, scale=1.4)
            sheet(c, "LowerTorso", [(-1.05, .9, 1.0, .55), (0, 1.1, .98, .5), (.6, 1.12, .96, .5), (1.2, 1.0, .88, .5), (1.6, .7, .66, .55)], tab,
                  math.pi / 2, .04, 16, 18)
    with piece(c, "belt"):
        with skirt_rig(c, -.35, -.9, most=.2):
            pts = []
            for i in range(30):
                a = TAU * i / 30
                pts.append((1.14 * math.cos(a), (1.33 if math.sin(a) < 0 else 1.02) * math.sin(a), .02 - .08 * max(0, -math.sin(a))))
            c.tube("LowerTorso", pts, .085, leather("#4a2a1a", edge=0, stitched=False), 9, closed=True, flat=.8)
            c.ball("LowerTorso", (0, -1.4, -.07), (.2, .07, .17), gold(), 16, 9, n=3)
            c.ball("LowerTorso", (0, -1.46, -.07), (.08, .045, .07), gem("#4ad0ff"), 9, 6)
            loft(c, "LowerTorso", [[(.95 + r * math.cos(a), -.55 + r * math.sin(a), z) for a in ring_angles(14)]
                                   for z, r in ((-.6, .06), (-.55, .2), (-.4, .23), (-.25, .15), (-.14, .1), (-.06, .13))], leather("#8a5a30", 5))
    with piece(c, "pauldrons"):
        for s in (1, -1):
            d = unit(np.array((s * .62, 0, .78)))
            for i, (k, r) in enumerate(((.02, .5), (.16, .43), (.3, .37))):
                o = arm_at(c, s, k, (s * .1, 0, .06 - .02 * i))
                e1 = unit(np.cross((0, 1, 0), d))
                e2 = np.cross(d, e1)
                rows = []
                for ph, rr in ((-.05, .9), (-.02, 1.0), (.25, .99), (.55, .88), (.85, .68), (1.15, .42), (1.4, .18), (1.55, .03)):
                    a = ring_angles(20)
                    rows.append(o + (e1 * np.cos(a)[:, None] + e2 * np.sin(a)[:, None] * 1.04) * r * rr + d * r * .78 * math.sin(ph))
                loft(c, side_name(s) + "UpperArm", rows, plate("#9ca8bd", seed=20 + i + (s > 0) * 5, dents=4, edge=.07, rivet=.17), scale=1.2)
            tip = arm_at(c, s, .02, (s * .1, 0, .06)) + d * .36
            c.ball(side_name(s) + "UpperArm", tip, .09, gold(), 12, 7)
            c.ball(side_name(s) + "LowerArm", arm_at(c, s, .54, (s * .06, -.02, 0)), (.3, .31, .2), plate("#9ca8bd", seed=40, dents=1, edge=.04, rivet=0),
                   14, 8)
    with piece(c, "greaves"):
        for s in (1, -1):
            c.ball(side_name(s) + "LowerLeg", leg_at(c, s, .5, (0, -.17, 0)), (.24, .2, .21), plate("#a5b0c4", seed=50, dents=2, edge=.05, rivet=0), 14, 9)
            c.ball(side_name(s) + "LowerLeg", leg_at(c, s, .5, (0, -.36, 0)), .07, gold(), 10, 6)
            band(c, "Leg", s, .6, .42, [(.6, .31, .33), (.8, .3, .32), (1.02, .22, .24)], plate(seed=55 + s, dents=4, edge=.06, rivet=.14), .045)
    with piece(c, "shoes"):
        def lames(q, col, h):
            t = (q.P[..., 1] / .13) % 1
            col = col * (1 - .4 * np.exp(-((t - .5) / .07) ** 2))[..., None]
            return col, h + t * .016
        boots(c, .51, -1.7, 1.02, .6, .52, plate("#8d98ae", seed=60, dents=3, edge=.05, rivet=.16, extra=lames), "#33241a")

    cz = 2.3
    helm = plate("#9aa5ba", seed=70, dents=7, edge=.07, rivet=.15)
    with piece(c, "helmet"):
        head_dome(c, cz + .42, .09, helm, rise=.04, flare=.04, scale=1.2)
        head_shell(c, cz - .5, cz + .5, lambda t: 1.2 + .12 * (1 - t), .05, .07, plate("#8f9ab0", seed=71, dents=3, edge=.055, rivet=.16), rings=10)
        a = -math.pi / 2 + np.linspace(-1.5, 1.5, 17)
        brow = c.head_ring(cz + .45, a, .17)
        brow[:, 2] += .05 * np.cos(np.linspace(-1.5, 1.5, 17)) ** 2
        c.tube("Head", brow, .06, gold(), 9)
        crest = [(0, -.6, cz + .5), (0, -.58, cz + .72), (0, -.34, cz + .76), (0, .02, cz + .8), (0, .36, cz + .76), (0, .6, cz + .5)]
        curve(c, "Head", crest, [.04, .055, .06, .06, .055, .04], gold(), 8, 18)
        for s in (1, -1):
            p = np.array((s * .7, -.1, cz + .12))
            c.ball("Head", p, (.07, .16, .16), plate("#a5b0c4", seed=72, dents=0, edge=.03, rivet=0), 14, 8)
            c.ball("Head", p + (s * .07, 0, 0), .055, gold(), 10, 6)
        c.tube("Head", [(0, .04, cz + .74), (0, .04, cz + .98)], [.1, .07], gold(), 10)
    with piece(c, "plume"):
        lock = strand("#d8323c", "#ff8a6a", "#6e0f1c")
        r = np.random.default_rng(8)
        for i in range(34):
            a = i * 2.4
            root = np.array((.05 * math.cos(a), .05 + .05 * math.sin(a), cz + .95 + r.uniform(0, .06)))
            way = (.5 * math.cos(a), .9 + .4 * math.sin(a), 1.1 + r.uniform(-.3, .5))
            c.clump(root, way, r.uniform(.6, .95), r.uniform(.08, .12), 2.6, .55, "plume", lock, n=7, up=(0, -1, .3))

    # sword, held point up and out to the side
    g = np.array(c.grip(-1)) + (0, -.02, .02)
    d = unit(np.array((-.33, -.12, 1.0)))
    side = unit(np.cross(d, (0, -1, 0)))
    with piece(c, "sword"), rigid(c, "RightHand"):
        c.tube("RightHand", [g - d * .24, g + d * .22], .07, wrap("#5a2f1c"), 9)
        c.ball("RightHand", g - d * .31, .11, gold(), 12, 8)
        c.ball("RightHand", g - d * .31 + (0, -.1, 0), .05, gem("#ff4a5a"), 8, 6)
        guard = g + d * .26
        curve(c, "RightHand", [guard - side * .36 + d * .1, guard - side * .2, guard, guard + side * .2, guard + side * .36 + d * .1],
              [.05, .07, .09, .07, .05], gold(), 9, 13)
        ln = 1.75
        out = [(-.15, 0), (-.155, ln * .25), (-.14, ln * .42), (-.09, ln * .47), (-.142, ln * .52), (-.135, ln * .8), (-.08, ln * .93), (0, ln),
               (.08, ln * .93), (.135, ln * .8), (.14, ln * .55), (.15, ln * .25), (.15, 0)]

        def blade(q):
            q.shade, q.gloss = .6, .45
            rel = q.P - (guard + d * .05)
            u, v = rel @ side, rel @ d
            col = metal_ramp(q, "#c3ccdc") * (1 + (q.noise(.02, .5, 3) - .5)[..., None] * .14)
            col = over(col, "#eef3ff", q.aa(np.abs(np.abs(u) - .12) - .022))
            full = q.aa(np.abs(u) - .03) * (v < ln * .75)
            col = over(col, "#59627a", full * .85)
            for k in range(5):
                col = over(col, "#ffd76a", q.aa(np.abs(np.abs(u) + np.abs(v - .18 - .14 * k) - .03) - .007))
            col = over(col, "#8a5030", np.clip((q.noise(.08, .08, 9, 3) - .66) * 5, 0, 1) * .5)
            return np.clip(col, 0, 1), -full * .012
        slab(c, "RightHand", out, guard + d * .05, side, d, .07, blade, centre=(0, ln * .5), scale=1.3)
    with piece(c, "shield"), rigid(c, "LeftLowerArm"):
        o = np.array(c.grip(1)) + (.32, -.26, .12)
        U = unit(np.array((.8, .6, 0)))
        N = unit(np.cross(U, UP))
        outline = [(-.56, .62), (-.28, .68), (0, .66), (.28, .68), (.56, .62), (.58, .3), (.53, -.05), (.4, -.4), (.22, -.64), (0, -.82),
                   (-.22, -.64), (-.4, -.4), (-.53, -.05), (-.58, .3)]
        acorn = tabard_crest()

        def face(q):
            rel = q.P - o
            u, v = rel @ U, rel[..., 2]
            front = (q.N @ N) > .1
            pts = np.array(outline)
            dist = np.full(u.shape, 9.0)
            for i in range(len(pts)):
                a, b = pts[i], pts[(i + 1) % len(pts)]
                e = b - a
                t = np.clip(((u - a[0]) * e[0] + (v - a[1]) * e[1]) / (e @ e), 0, 1)
                dist = np.minimum(dist, np.hypot(u - a[0] - e[0] * t, v - a[1] - e[1] * t))
            paint_ = np.where(((u > 0) ^ (v > .02))[..., None], rgb("#b4262f"), rgb("#f0e2bd"))
            paint_ = paint_ * (1 + (q.noise(.25, .25, 5, 3) - .5)[..., None] * .35)
            chip = q.noise(.06, .06, 6, 3) + .25 * np.exp(-dist / .14)
            steel = metal_ramp(q, "#8d98ae")
            col = over(paint_, steel, np.clip((chip - .72) * 12, 0, 1))
            h = -.012 * np.clip((chip - .72) * 12, 0, 1)
            art_, a = project(acorn, u, v, 0, .06, .66)
            col = over(col, art_, a)
            r = np.random.default_rng(3)
            for _ in range(9):
                x0, y0, t = r.uniform(-.4, .4), r.uniform(-.55, .55), r.uniform(.4, 1.1)
                for k in range(2):
                    px, py = u - x0 - k * .045, v - y0
                    s = np.clip((px * math.cos(t) + py * math.sin(t)) / .24, 0, 1)
                    dd = np.hypot(px - .24 * s * math.cos(t), py - .24 * s * math.sin(t)) - .008 * (1 - .7 * s)
                    col = over(col, "#dfe5f2", q.aa(dd))
                    h = h - .008 * q.aa(dd)
            rim = q.aa(dist - .09)
            col = over(col, metal_ramp(q, "#c9a14a") * (1 + (q.noise(.05, .05, 8) - .5)[..., None] * .3), rim)
            h = h + .025 * rim
            col = col * (1 - .5 * np.exp(-((dist - .098) / .01) ** 2))[..., None]
            for p in pts:
                p = p * .9
                dd = np.hypot(u - p[0], v - p[1])
                col = over(col, "#3a2a18", q.aa(dd - .045))
                col = over(col, metal_ramp(q, "#e9c766"), q.aa(dd - .033))
                col = over(col, "#fffbe8", q.aa(np.hypot(u - p[0] + .012, v - p[1] - .012) - .01))
                h = h + .02 * np.sqrt(np.clip(1 - (dd / .035) ** 2, 0, 1))
            wood_ = q.flat("#7a4c28") * (.7 + .6 * q.noise(.6, .03, 4))[..., None]
            col = np.where(front[..., None], col, wood_)
            return np.clip(col, 0, 1), np.where(front, h, 0)
        slab(c, "LeftLowerArm", outline, o, U, UP, .09, face, bulge=.16, scale=1.7)
    return c


@lru_cache(None)
def tabard_crest():
    """A golden acorn under three stars."""
    im, d = art(600)
    ink = "#4a2408"
    d.ellipse((165, 235, 435, 560), fill="#f0b93a", outline=ink, width=18)
    d.polygon([(300, 585), (262, 530), (338, 530)], fill="#f0b93a", outline=ink)
    d.pieslice((120, 130, 480, 440), 180, 360, fill="#a86420", outline=ink, width=18)
    d.rounded_rectangle((120, 268, 480, 318), 24, fill="#c47c2a", outline=ink, width=16)
    for y in (180, 225):
        for x in range(170, 440, 52):
            d.arc((x, y, x + 44, y + 40), 20, 160, fill=ink, width=10)
    d.rounded_rectangle((284, 85, 316, 150), 12, fill="#7a4416", outline=ink, width=10)
    d.arc((195, 315, 385, 520), 110, 185, fill="#ffe89a", width=26)
    for x, y, r in ((95, 130, 52), (505, 130, 52), (300, 42, 40)):
        d.polygon([(x + a, y - b) for a, b in star_points(r, r * .45)], fill="#ffe27a", outline=ink)
    return im


# ==================================================================== elf willow
def elf_willow(dressed):
    tone, blush = "#f7d0b0", "#ee7d78"
    c = Fig("elf-willow", dressed, tone, blush, 230)
    keys = [(-.45, .4, .29, .34, 2.4), (-.15, .44, .31, .36, 2.4), (.3, .3, .24, .25, 2.3), (.75, .39, .31, .29, 2.4), (1.0, .46, .31, .31, 2.5),
            (1.22, .36, .25, .27, 2.3), (1.38, .16, .17, .18, 2)]
    c.set_torso(keys, .28, 1.38, .15)
    c.set_limb("Arm", (.45, 0, 1.08), .3, .58, 1.08, .13)
    c.set_limb("Leg", (.23, 0, -.25), .03, .7, 1.4, .13)
    ak = [(-.14, .06, .07), (0, .12, .125), (.58, .09, .095), (1.08, .068, .072), (1.2, .068, .072)]
    lk = [(-.2, .2, .23), (.1, .21, .25), (.7, .125, .135), (.95, .13, .14), (1.4, .08, .09), (1.55, .08, .09)]

    def draw(f):
        for s in (1, -1):
            f.eye(s, .23, -.04, .155, .15, "#3fae62", (0, -.005), .24, .05, .13, .56, .025, tone, .1)
            f.stroke([(s * .09, .17), (s * .24, .245), (s * .42, .25)], [.012, .022, .004], "#8a4a18", .025)
            f.glow(s * .34, -.2, .13, .07, "#ff6f70", .45)
            f.stroke([(s * .36, -.2), (s * .43, -.17)], [.004, .009, .003], "#4f9a58")
            f.stroke([(s * .34, -.245), (s * .42, -.235)], [.004, .009, .003], "#4f9a58")
        f.stroke([(-.015, -.19), (.005, -.205), (.03, -.19)], [.003, .009, .003], rgb(tone) * .6)
        f.mouth(.01, -.32, .2, .006, -.065, .42, .4, .025, lip="#e8808a", line=.01)

    c.head(2.0, .55, .52, .52, .61, draw, 2.35, 2.4, .9, neck=(1.22, .13))
    for s in (1, -1):
        curve(c, "Head", [(s * .5, .04, 1.93), (s * .7, .06, 2.0), (s * .9, .12, 2.14), (s * 1.08, .2, 2.34)], [.13, .12, .07, .004],
              skin(tone, blush, amount=.9), 10, 10, flat=.42, up=(0, 1, 0))
        curve(c, "Head", [(s * .55, -.01, 1.95), (s * .7, -.005, 2.02), (s * .86, .07, 2.14)], [.05, .04, .006],
              skin("#e8a590", "#d8605a"), 6, 7, flat=.3, up=(0, 1, 0))
    c.nose(1.86, (.055, .06, .05), amount=.7)
    if not dressed:
        c.nude(1.42, ak, 1.2, lk, 1.55, (.29, -1.94, .66, .3, .28), hand=.14, unitard=True)
        return c

    c.hands(.14)
    green, dgreen, hide = "#3d7a4a", "#23482f", "#7a4526"
    with piece(c, "bottom"):
        leg = fabric_("#4a3a2c", 9, .7)
        hipc = fabric_("#4a3a2c", 9, .7)
        c.trousers(.3, lk, 1.0, hipc, leg, rings=14, segs=16, rim=(False, True), piece="bottom")
    c.on("shoes")
    for s in (1, -1):
        band(c, "Leg", s, .86, .62, [(.86, .14, .155), (1.1, .12, .135), (1.48, .1, .115)], leather("#6a3a20", 11 + s, studs=0), .025, 18, 8)
        fold = [leg_at(c, s, .88, (.17 * math.cos(a), .19 * math.sin(a), .0)) for a in np.linspace(0, TAU, 14, endpoint=False)]
        c.tube(side_name(s) + "LowerLeg", fold, .055, leather("#9a5a2e", 12, edge=0), 8, closed=True, flat=1.3, up=(0, 0, 1))
        leaf(c, side_name(s) + "LowerLeg", leg_at(c, s, .86, (s * .1, -.2, .03)), (s * .4, -1, 0), .28, .1,
             leafpaint("#2f6a3a", "#9ccf52"), "bootleaf", .4)
    boots(c, .29, -1.95, .74, .36, .34, leather("#6a3a20", 13, stitched=False, edge=0), toe_up=.25)
    c.on("tunic")
    tunic = [(-.66, .66, .56, .6, 2.1), (-.4, .57, .46, .5, 2.2), (-.1, .48, .36, .41, 2.3), (.34, .32, .26, .27, 2.3), (.7, .41, .33, .31, 2.4),
             (1.0, .48, .33, .33, 2.5), (1.22, .38, .27, .29, 2.3), (1.34, .2, .2, .21, 2)]

    def jagged(q):
        col, h = fabric_(green, 2, 1.2, hem=0, extra=None)(q)
        t = np.abs(((q.u * 14) % 1) - .5) * 2
        edge = q.Y - .08 - .09 * t
        col = over(col, "#d9c05a", q.aa(np.abs(edge - .035) - .018))
        col = over(col, dgreen, q.aa(edge))
        return col, h
    with skirt_rig(c, -.25, -.75):
        c.torso(-.66, 1.33, .005, jagged, 18, 34, keys=tunic, flare=lambda t: .02 * math.sin(t * 40) * (1 - min(1, t * 4)))
    c.limb("Arm", -.14, .7, [(-.14, .08, .09), (.02, .16, .17), (.35, .17, .18), (.62, .15, .16), (.7, .11, .12)],
           fabric_("#e9ddb8", 5, 1.3, hem=.08, hem_color="#3d7a4a", hem_ink="#e9ddb8"), rings=11, segs=14)
    with piece(c, "vambraces"):
        for s in (1, -1):
            band(c, "Arm", s, .66, .42, [(.66, .1, .105), (1.1, .075, .08)], leather(hide, 14 + s, studs=.1), .03, 14, 7)
            for k in range(3):
                leaf(c, side_name(s) + "LowerArm", arm_at(c, s, .66 + .1 * k, (s * .13, -.05 + .05 * k, 0)), (s, -.4, 0), .2, .065,
                     leafpaint("#2f6a3a", "#9ccf52"), "armleaf", .9)
    with piece(c, "corset"):
        def lacing(q, col, h):
            x, z = q.P[..., 0], q.P[..., 2]
            front = q.P[..., 1] < 0
            col = over(col, "#2a160c", q.aa(np.abs(x) - .065) * front)
            t = (z / .11) % 1
            cross = np.minimum(np.abs(x - (t - .5) * .14), np.abs(x + (t - .5) * .14))
            col = over(col, "#e9d08a", q.aa(cross - .011) * (np.abs(x) < .085) * front)
            for s in (-1, 1):
                d = np.hypot(x - s * .085, (t - .5) * .11)
                col = over(col, "#e6c15a", q.aa(d - .022) * front)
                col = over(col, "#e8c98e", q.aa(np.abs(np.abs(x - s * (.22 + .06 * (z - .4))) - .0) - .007) * ((z % .05) < .034))
                vine = np.abs(np.abs(x) - .14 - .05 * np.sin(z * 14)) - .006
                col = over(col, "#cfa040", q.aa(vine) * (np.abs(x) > .09))
            return col, h
        c.torso(-.02, .86, .045, leather(hide, 3, studs=0, extra=lacing), 11, 34, bump=.8, scale=1.5,
                flare=lambda t: .015 * (abs(t - .5) * 2) ** 2)
        belt(c, .0, .15, "#3a2214", off=.085, studs=.12)
        for x, ln in ((-.34, .42), (-.16, .34), (.3, .46)):
            p = np.array(c.front(x, .02)) + (0, -.09, -.05)
            leaf(c, "LowerTorso", p, (x, -1, 0), ln, .12, leafpaint("#2a5a34", "#86bd4a"), "beltleaf", .1)
        loft(c, "LowerTorso", [[(.55 + r * math.cos(a) * .8, -.2 + r * math.sin(a), z) for a in ring_angles(12)]
                               for z, r in ((-.42, .04), (-.38, .14), (-.2, .15), (-.08, .1), (-.02, .11))], leather("#9a6434", 6))
        c.ball("LowerTorso", (.66, -.26, -.14), .035, gold(), 8, 6)

    r = np.random.default_rng(3)
    pal = [("#1f4a2c", "#4f9a44"), ("#2f6a34", "#a8cf4a"), ("#3a5a20", "#c9b23c")]
    paints = [leafpaint(a, b, seed=i) for i, (a, b) in enumerate(pal)]
    with piece(c, "cloak"):
        sheet(c, "UpperTorso", [(-.85, .66, .66, 1.05), (-.2, .56, .54, 1.05), (.5, .48, .44, 1.0), (1.0, .56, .42, 1.05), (1.3, .4, .34, 1.2)],
              fabric_(dgreen, 7, 1.0), th=.03, segs=18, rings=12, wave=.06, folds=8)
    with piece(c, "cloakleaves"):
        rows = [(-.6, .7, .68, 9), (-.3, .65, .63, 8), (0, .6, .57, 8), (.32, .54, .5, 7), (.66, .54, .46, 7), (.98, .6, .46, 7)]
        for j, (z, rx, ry, n) in enumerate(rows):
            for i in range(n):
                a = math.pi / 2 + ((i + .5 * (j % 2)) / (n - .5) - .5) * 2.3
                k = int(r.integers(0, 3))
                leaf(c, "UpperTorso", (rx * math.cos(a), ry * math.sin(a) + .02, z + r.uniform(-.05, .05)), (math.cos(a), math.sin(a), 0),
                     r.uniform(.38, .5), .14, paints[k], f"cloakleaf{k}", .7, r.uniform(-.25, .25))
    with piece(c, "mantle"):
        for j, (z, rx, ry, n, ln) in enumerate(((1.16, .66, .42, 16, .34), (1.3, .46, .34, 13, .27))):
            for i in range(n):
                a = TAU * (i + .5 * j) / n
                if math.sin(a) < -.72:
                    continue
                k = (i + j) % 3
                leaf(c, "UpperTorso", (rx * math.cos(a) * .92, ry * math.sin(a) * .95 + .02, z), (math.cos(a), math.sin(a), .5), ln, .12,
                     paints[k], f"cloakleaf{k}", 1.3, r.uniform(-.2, .2))
        p = np.array(c.front(0, 1.16))
        for x in (-.09, .09):
            leaf(c, "UpperTorso", p + (x, -.06, .05), (x * 3, -1, 0), .2, .08, leafpaint("#b8902c", "#ffe27a", "#fff6c0"), "clasp", 0, -x * 9)
        c.ball("UpperTorso", p + (0, -.1, .02), .07, gem("#54e08a"), 10, 7)

    with piece(c, "quiver"), rigid(c, "UpperTorso"):
        a0, a1 = np.array((.1, .66, -.05)), np.array((-.45, .66, 1.35))
        d = unit(a1 - a0)
        e1 = unit(np.cross(d, (0, 1, 0)))
        e2 = np.cross(d, e1)

        def tooled(q, col, h):
            t = q.P[..., 2]
            for z in (.2, .85):
                col = over(col, metal_ramp(q, "#d9a93c"), q.aa(np.abs(t - z) - .035))
            col = over(col, "#2f6a34", motif(q, q.X, q.Y, .22) * ((t > .3) & (t < .75)))
            return col, h
        rows = [a0 + d * t + (e1 * np.cos(ring_angles(16))[:, None] + e2 * np.sin(ring_angles(16))[:, None]) * rr
                for t, rr in ((0, .1), (.03, .15), (.5, .16), (1.0, .18), (1.4, .2), (1.52, .21), (1.53, .17))]
        loft(c, "UpperTorso", rows, leather("#6a3a20", 21, edge=.05, extra=tooled))
        for i, (u, v, ln) in enumerate(((-.09, -.04, .5), (.02, .05, .62), (.11, -.02, .46), (-.02, -.08, .55), (.06, .09, .4))):
            base = a0 + d * 1.45 + e1 * u + e2 * v
            tip = base + d * ln + e1 * u * .9
            c.tube("UpperTorso", [base, tip], .018, wood("#c9a068", 2), 6, share="shaft")
            ad = unit(tip - base)
            for k in range(3):
                w = unit(e1 * math.cos(k * TAU / 3 + i) + e2 * math.sin(k * TAU / 3 + i))
                slab(c, "UpperTorso", [(0, 0), (.09, .05), (.1, .2), (.02, .28), (0, .25)], tip - ad * .25, w, ad, .012,
                     plain("#e9404a" if i % 2 else "#f4ecd8", .1, .1), centre=(.045, .14), share=f"fletch{i % 2}")
            c.ball("UpperTorso", tip + ad * .03, .028, gold(), 8, 5, share="nock")
    strap(c, [(-.36, 1.24), (-.08, .92), (.22, .48), (.33, .14)], .055, leather("#4a2814", 30, edge=0), .05)

    with piece(c, "bow"), rigid(c, "LeftHand"):
        g = np.array(c.grip(1)) + (0, -.04, .02)
        D = unit(np.array((.28, -.22, 1.0)))
        B = unit(np.array((.55, -.8, 0)))
        pts = [g + D * t + B * b for t, b in ((-1.45, -.12), (-1.3, -.2), (-.95, .02), (-.5, .12), (0, .02), (.5, .12), (.95, .02), (1.3, -.2), (1.45, -.12))]
        curve(c, "LeftHand", pts, [.014, .034, .055, .065, .06, .065, .055, .034, .014], wood("#8a5328", 4), 9, 33)
        c.tube("LeftHand", [g - D * .2, g + D * .2], .078, wrap("#2f6a34", .06), 10)
        for s in (-1, 1):
            c.tube("LeftHand", [g + D * s * .24, g + D * s * .34], .075, gold(), 10, share="bowring")
            leaf(c, "LeftHand", g + D * s * .92 + B * .05, B + (.4, 0, 0), .26, .09, leafpaint("#2f6a34", "#a8cf4a"), "bowleaf", .2, .9 * s)
        c.tube("LeftHand", [pts[0], g + B * -.3, pts[-1]], .008, plain("#f4f0dc", .2, .02), 5)

    hair = ("#d9822e", "#ffd27a", "#7a3612")
    with piece(c, "hair"):
        cz = 2.0
        cap_hair(c, hair[0], hair[2], -.45, .66, .04, part_x=-.12)
        lock = strand(*hair)
        top = cz + .6
        for i, (a1, z1) in enumerate(((.15, .2), (.42, .27), (.75, .2), (1.05, .02), (1.3, -.22))):
            sweep(c, lock, "hair", -.3 + .03 * i, top - .02 * i, a1, cz + z1, .13, .075 + .004 * i, .02)
        for i, (a1, z1) in enumerate(((-.62, .26), (-.92, .1), (-1.22, -.2))):
            sweep(c, lock, "hair", -.2 - .04 * i, top - .02 * i, a1, cz + z1, .12, .075, .02)
        for i in range(13):
            az = 1.5 + i / 12 * (TAU - 3.0)
            sweep(c, lock, "hairback", math.pi + (az - math.pi) * .35, top, az, cz - .36 - .08 * (i % 2), .17, .055, .03)
    with piece(c, "braids"):
        with neck_rig(c, 1.3, .3):
            for s in (1, -1):
                braid(c, "Head", [(s * .42, .24, 1.95), (s * .55, -.02, 1.6), (s * .52, -.32, 1.25), (s * .4, -.45, .85), (s * .36, -.45, .55)], .12,
                      *hair, n=13, tie="#3d7a4a")
        c.on("hair")
    with piece(c, "circlet"):
        for s in (1, -1):
            pts = [c.head_point(s * a, 2.0 + .36 + .1 * (a / 1.6), .1)[0] for a in np.linspace(0, 1.55, 10)]
            c.tube("Head", pts, .022, gold(), 7)
            for k, i in enumerate((2, 4, 6, 8)):
                p, n = c.head_point(s * i * .17, 2.0 + .36 + .1 * i * .17 / 1.6, .12)
                leaf(c, "Head", p + (0, 0, .1), n, .16, .06, leafpaint("#b8902c", "#ffe27a", "#fff6c0"), "goldleaf", 0, s * (.9 + .1 * k))
        p, _ = c.head_point(0, 2.36, .13)
        c.ball("Head", p, (.065, .045, .085), gem("#54e08a"), 10, 7)
    return c


# ==================================================================== wizard fizzwick
def wizard_fizzwick(dressed):
    tone, blush = "#eebc9c", "#d9606a"
    c = Fig("wizard-fizzwick", dressed, tone, blush, 200)
    keys = [(-.45, .48, .36, .42, 2.4), (-.15, .52, .42, .46, 2.3), (.3, .46, .4, .42, 2.2), (.75, .5, .38, .46, 2.3), (1.05, .54, .34, .5, 2.4),
            (1.28, .38, .28, .4, 2.3), (1.42, .18, .18, .2, 2)]
    c.set_torso(keys, .3, 1.4, .16)
    c.set_limb("Arm", (.5, 0, 1.08), .36, .52, 1.0, .14)
    c.set_limb("Leg", (.24, 0, -.3), .03, .55, 1.08, .13)
    ak = [(-.14, .07, .08), (0, .15, .16), (.52, .11, .12), (1.0, .08, .085), (1.14, .08, .085)]
    lk = [(-.2, .22, .24), (.1, .22, .25), (.55, .13, .14), (1.08, .09, .1), (1.22, .09, .1)]
    hz = 1.86

    def draw(f):
        for s in (1, -1):
            f.glow(s * .3, -.14, .13, .09, "#e05060", .55)
            f.glow(s * .2, .06, .2, .14, "#8a4a50", .28)
            f.eye(s, .2, .06, .125, .12, "#4a9ad8", (-s * .012, -.012), .3, .1, -.12, .6, .018, tone, .0)
            for k in range(3):
                f.stroke([(s * .34, .07 - .045 * k), (s * (.42 + .01 * k), .09 - .07 * k)], [.009, .001], "#8a5040")
            f.stroke([(s * .08, -.075), (s * .2, -.11), (s * .34, -.06)], [.003, .01, .002], "#a86a58")
        for k, z in enumerate((.31, .37)):
            f.stroke([(-.24 + .04 * k, z - .02), (0, z + .012), (.24 - .04 * k, z - .02)], [.002, .009, .002], "#a86a58")

    c.head(hz, .52, .5, .5, .58, draw, 2.4, 2.4, .95, neck=(1.3, .15))
    c.ears(1.84, .17)
    with rigid(c, "Head"):
        c.nose(1.77, (.13, .15, .13), droop=.02, amount=1.3)
    if not dressed:
        c.nude(1.44, ak, 1.14, lk, 1.22, (.28, -1.66, .7, .34, .3), hand=.16, unitard=True)
        return c

    c.hands(.17)
    robe, deep, goldc = "#3a3a9a", "#232263", "#e8b83c"
    stars = star_art()
    moon = moon_art()

    def starry(q, col, h, n=14, size=.17, seed=1):
        r = np.random.default_rng(seed)
        for i in range(n):
            x = ((i * .618) % 1 - .5) * q.W
            y = (.12 + .8 * ((i + .5) / n)) * q.L
            im, a = q.stamp(moon if i % 5 == 2 else stars, x, y, size * r.uniform(.6, 1.15))
            col, h = over(col, im, a), h + a * .008
        dots = q.noise(.022, .022, seed + 4) > .9
        col = over(col, "#c9d0ff", dots * .55)
        return col, h

    with piece(c, "bottom"):
        c.limb("Leg", -.15, 1.05, lk, fabric_(deep, 3), rings=9, segs=12)
    with piece(c, "shoes"):
        boots(c, .28, -1.68, .82, .4, .34, leather("#7a2f4a", 3, stitched=False, edge=0), toe_up=.9)
        for s in (1, -1):
            X, Y = c.foot_frame(s, .28, .16)
            p = np.array((.28 * s, .02, -1.68)) - Y * .53 + (0, 0, .42)
            c.ball(side_name(s) + "Foot", p, .07, gold(), 10, 7)
    with piece(c, "robe"):
        gown = [(-1.6, .86, .74, .82, 2.0), (-1.1, .72, .6, .68, 2.1), (-.5, .58, .46, .54, 2.2), (-.1, .54, .45, .49, 2.3), (.3, .48, .42, .44, 2.2),
                (.75, .52, .4, .48, 2.3), (1.05, .56, .36, .52, 2.4), (1.28, .4, .3, .42, 2.3), (1.4, .2, .2, .22, 2)]

        def gownpaint(q):
            col, h = fabric_(robe, 4, 1.2, hem=.3, hem_color=goldc, hem_ink=deep)(q)
            col, h = starry(q, col, h, 24, .19, 2)
            x = q.P[..., 0]
            fr = (q.P[..., 1] < 0) * (q.Y > .3)
            d = np.abs(x) - .12
            col = over(col, deep, q.aa(d) * fr)
            for s in (-1, 1):
                col = over(col, metal_ramp(q, goldc), q.aa(np.abs(x - s * .13) - .028) * fr)
            zz = (q.P[..., 2] % .17) - .085
            col = over(col, "#ffe08a", q.aa(np.abs(x) + np.abs(zz) - .05) * fr)
            return col, h
        with skirt_rig(c, -.35, -1.0, most=.8):
            c.torso(-1.6, 1.38, .02, gownpaint, 26, 40, keys=gown, scale=.9,
                    flare=lambda t: .02 * math.sin(t * 25) * max(0, 1 - t * 3))
        sl = [(-.14, .08, .09), (0, .18, .19), (.4, .18, .19), (.7, .23, .25), (.95, .31, .34, .04), (1.06, .33, .37, .06)]
        c.limb("Arm", -.14, 1.04, sl, fabric_(robe, 6, 1.3, hem=.17, hem_color=goldc, hem_ink=deep), rings=15, segs=18, rim=(False, True))
    with piece(c, "sash"):
        belt(c, .02, .2, "#7a2f4a", off=.085, studs=.13)
        for x, col_ in ((.34, "#54e08a"), (-.36, "#ff5a8a")):
            p = np.array(c.front(x, 0)) + (0, -.12, -.3)
            c.tube("LowerTorso", [p + (0, .03, .26), p + (0, 0, .08)], .014, plain("#e8d9a8"), 5)
            c.ball("LowerTorso", p, (.1, .1, .11), gem(col_), 12, 8)
            c.tube("LowerTorso", [p + (0, 0, .08), p + (0, 0, .17)], .035, wood("#c9a068"), 8)
    with piece(c, "mantle"):
        def capelet(q):
            col, h = fabric_(deep, 8, .8, hem=.13, hem_color=goldc, hem_ink=deep)(q)
            col, h = starry(q, col, h, 9, .13, 9)
            return col, h
        c.torso(.82, 1.4, .02, capelet, 8, 30, keys=[(.82, .82, .52, .66, 2), (1.0, .72, .46, .6, 2.1), (1.25, .5, .34, .46, 2.2), (1.4, .24, .24, .27, 2)],
                flare=lambda t: .03 * math.sin(t * 9) * (1 - t))

    white = ("#e9e6f2", "#ffffff", "#9d97b8")
    lock = strand(*white)
    r = np.random.default_rng(12)
    with piece(c, "beard"), neck_rig(c, 1.3, .25):
        def under(q):
            s = q.noise(.02, .9, 3) * .6 + q.noise(.07, .6, 4) * .4
            col = q.flat("#aaa4c4") * (1 - ss(.3, .7, s))[..., None] + q.flat("#eeebf6") * ss(.3, .7, s)[..., None]
            return col, s * .04
        rows = []
        for z, w, y, d in ((-1.35, .05, -.82, .03), (-1.0, .17, -.8, .07), (-.55, .24, -.74, .1), (-.1, .32, -.68, .12), (.4, .34, -.6, .13),
                           (.85, .39, -.55, .15), (1.2, .45, -.45, .17), (1.45, .48, -.37, .16), (1.62, .42, -.3, .12), (1.68, .2, -.28, .05)):
            a = ring_angles(20)
            rows.append(np.stack([w * np.cos(a), y + d * np.sin(a) - .08 * np.cos(a) ** 2 * 0 + .12 * np.cos(a) ** 2, np.full(20, z)], 1))
        loft(c, "Head", rows, under)
        tiers = [(1.66, .46, -.38, 9, .6), (1.42, .46, -.5, 8, .7), (1.05, .4, -.62, 7, .72), (.62, .33, -.69, 6, .72), (.18, .3, -.76, 5, .7),
                 (-.26, .24, -.82, 4, .66), (-.7, .17, -.87, 3, .64)]
        for j, (z, w, y, n, ln) in enumerate(tiers):
            for i in range(n):
                u = (i + .5) / n * 2 - 1
                u += r.uniform(-.06, .06)
                c.clump((u * w, y + .14 * u * u + r.uniform(-.02, .02), z - .06 * (1 - u * u) + r.uniform(-.05, .05)), (u * .3 + r.uniform(-.1, .1), -.1, -1),
                        ln * r.uniform(.85, 1.15), .12 * r.uniform(.85, 1.15), .2, .5, "beard", lock, n=6, up=(u * .4, -1, 0.001))
    with piece(c, "mustache"), rigid(c, "Head"):
        for s in (1, -1):
            curve(c, "Head", [(s * .02, -.56, 1.69), (s * .2, -.58, 1.62), (s * .42, -.5, 1.5), (s * .58, -.42, 1.56)], [.07, .1, .065, .006], lock, 10,
                  14, flat=.6, share="stache")
            curve(c, "Head", [(s * .04, -.57, 1.66), (s * .18, -.62, 1.5), (s * .27, -.62, 1.3), (s * .25, -.62, 1.12)], [.05, .065, .04, .004], lock, 8,
                  10, flat=.6, share="stache2")
    with piece(c, "hair"):
        with rigid(c, "Head"):
            for s in (1, -1):
                p0, _ = c.head_point(s * .12, hz + .18, .05)
                curve(c, "Head", [p0, c.head_point(s * .48, hz + .27, .11)[0], c.head_point(s * .82, hz + .22, .1)[0] + (s * .1, -.03, .02)],
                      [.05, .085, .004], lock, 9, 10, flat=.65, share="brow")
        for i in range(26):
            az = 1.25 + (i / 25) * (TAU - 2.5)
            p, n = c.head_point(az, hz + r.uniform(.05, .3), .03)
            c.clump(p, n * .35 + np.array((0, 0, -1)), r.uniform(.7, 1.05), r.uniform(.11, .15), -.1 if abs(math.sin(az)) > .9 else .1, .45, "hair",
                    lock, n=6)
    hatc = "#34348e"
    with piece(c, "hat"), rigid(c, "Head"):
        base = 2.24
        tilt = .12

        def brim(q):
            col, h = fabric_(hatc, 11, .5)(q)
            x, y = q.P[..., 0], q.P[..., 1]
            d = np.hypot(x / 1.12, (y - .06) / 1.02)
            col = over(col, metal_ramp(q, goldc), q.aa(np.abs(d - .91) - .05))
            col = over(col, deep, q.aa(np.abs(d - .91) - .012) * (((np.arctan2(y, x) * 14) % 1) < .5))
            for k in range(14):
                a = TAU * k / 14
                im, al = project(stars, x, y, .84 * math.cos(a), .76 * math.sin(a) + .06, .15)
                col = over(col, im, al)
            return col, h
        ring = [(1.12 * math.cos(a) * (1 + .03 * math.sin(a * 3)), 1.02 * math.sin(a)) for a in ring_angles(36)]
        slab(c, "Head", ring, (0, .06, base), (1, 0, 0), (0, math.cos(tilt), math.sin(tilt)), .07, brim, bulge=.04, scale=1.1)
        path = smooth_path([(0, .04, base - .02), (0, .06, base + .4), (0, .08, base + .8), (.08, .14, base + 1.18), (.3, .26, base + 1.42),
                            (.62, .34, base + 1.38), (.78, .32, base + 1.14)], 20)
        rad = np.interp(np.linspace(0, 1, 20), [0, .15, .4, .62, .8, 1], [.66, .55, .38, .23, .13, .02])

        def cone(q):
            col, h = fabric_(hatc, 12, 1.0)(q)
            col, h = starry(q, col, h, 15, .24, 5)
            for y0 in (.55, .9):
                col = col * (1 - .2 * np.exp(-((q.Y - y0 - .04 * np.sin(q.X * 6)) / .03) ** 2))[..., None]
            return col, h - .035 * (np.exp(-((q.Y - .6) / .05) ** 2) + np.exp(-((q.Y - 1.0) / .05) ** 2))
        c.tube("Head", path, rad, cone, 24, bump=1, scale=1.2)
        c.tube("Head", [path[0] + (0, 0, .03), path[0] + (0, 0, .2)], [.68, .62], leather("#7a2f4a", 7, studs=.2), 30)
        p = np.array((0, -.61, base + .13))
        slab(c, "Head", star_points(.17, .08), p, (1, 0, 0), (0, 0, 1), .06, gold(), bulge=.02)
        c.ball("Head", p + (0, -.06, 0), .06, gem("#6ae8ff"), 10, 7)
        end = path[-1]
        slab(c, "Head", star_points(.2, .09), end + (0, 0, -.18), (1, 0, 0), (0, 0, 1), .08, gold("#ffd24a"), bulge=.02)

    with piece(c, "staff"), rigid(c, "RightHand"):
        g = np.array(c.grip(-1))
        top = g + (-.22, -.12, 1.85)
        foot = g + (.04, -.0, -1.55)
        pts = [foot, g * .5 + foot * .5 + (.05, 0, 0), g, g * .5 + top * .5 + (.08, -.02, 0), top]
        curve(c, "RightHand", pts, [.055, .07, .085, .09, .12], wood("#6e4426", 9), 10, 24)
        for t in (-.22, .22):
            c.tube("RightHand", [g + (0, -.005, t - .03), g + (0, -.005, t + .03)], .1, gold(), 10, share="staffring")
        head = top + (0, 0, .34)
        for k in range(4):
            a = TAU * k / 4 + .6
            o = np.array((math.cos(a), math.sin(a), 0))
            curve(c, "RightHand", [top - (0, 0, .06), top + o * .22 + (0, 0, .1), head + o * .27 + (0, 0, .03), head + o * .13 + (0, 0, .34)],
                  [.07, .055, .035, .006], wood("#8a5a30", 10), 7, 12, share="claw")

        def crystal(out, ln, w, col_, share):
            out = unit(np.array(out, float))
            e1 = unit(np.cross(out, (0, 1, 0) if abs(out[1]) < .9 else (1, 0, 0)))
            e2 = np.cross(out, e1)
            a = ring_angles(6)
            rows = [head + out * t * ln + (e1 * np.cos(a)[:, None] + e2 * np.sin(a)[:, None]) * w * rr
                    for t, rr in ((-.4, .05), (-.12, .85), (.25, 1.0), (.55, .8), (.85, .04))]
            loft(c, "RightHand", rows, gem(col_, 1.2), share=share)
        crystal((0, 0, 1), .62, .17, "#52e6ff", "crystal")
        for k, (dx, dy) in enumerate(((.7, -.2), (-.65, -.3), (.1, .7))):
            crystal((dx, dy, .75), .36, .075, "#8a7cff", "shard")
        for i, o in enumerate(((.42, -.1, .2), (-.4, 0, .42), (.3, .1, .62), (-.36, -.15, .02))):
            slab(c, "RightHand", star_points(.085 - .008 * i, .025, 4), head + o, (1, 0, 0), (0, 0, 1), .03, gem("#d8faff", 1.5), share="spark")
    return c


# ==================================================================== barbarian gruna
def barb_gruna(dressed):
    tone, blush = "#c98a62", "#b04a40"
    c = Fig("barb-gruna", dressed, tone, blush, 210)
    keys = [(-.45, .58, .4, .46, 2.5), (-.15, .62, .43, .48, 2.4), (.3, .46, .34, .34, 2.3), (.8, .64, .42, .4, 2.5), (1.15, .76, .42, .44, 2.6),
            (1.4, .54, .34, .38, 2.4), (1.55, .24, .24, .25, 2)]
    c.set_torso(keys, .3, 1.55, .16)
    c.set_limb("Arm", (.76, 0, 1.18), .36, .6, 1.15, .14)
    c.set_limb("Leg", (.33, 0, -.25), .06, .66, 1.3, .14)
    ak = [(-.14, .1, .11), (0, .22, .23), (.2, .23, .24), (.6, .14, .15), (.78, .165, .17), (1.15, .1, .11), (1.28, .1, .11)]
    lk = [(-.2, .28, .31), (.15, .31, .34), (.66, .18, .19), (.9, .19, .21), (1.3, .12, .13), (1.45, .12, .13)]

    def draw(f):
        paint_ = "#2f9fb8"
        for s in (1, -1):
            for k in range(2):
                f.stroke([(s * .16, -.15 - .085 * k), (s * .3, -.14 - .085 * k), (s * .47, -.08 - .085 * k)], [.012, .03, .004], paint_, .01)
        f.stroke([(0, .5), (0, .36), (0, .24)], [.035, .026, .004], paint_, .01)
        for s in (1, -1):
            f.eye(s, .22, .03, .15, .125, "#d98a20", (-s * .008, 0), .32, .08, .18, .55, .028, tone, .07)
            f.stroke([(s * .08, .175), (s * .23, .265), (s * .43, .23)], [.03, .042, .008], "#3a1c10", .035)
            f.glow(s * .34, -.19, .12, .08, "#a8302c", .35)
        for x, z in ((-.05, -.11), (.0, -.125), (.05, -.11), (-.1, -.135), (.1, -.135)):
            f.ink("#7a4428", f.aa(np.hypot(f.x - x, f.z - z) - .007) * .8)
        f.mouth(.02, -.31, .3, .012, -.085, .42, .45, .045, lip="#a85048", gap=.0)
        f.stroke([(.3, .34), (.27, .2)], [.004, .012], rgb(tone) * .68)

    c.head(2.14, .55, .52, .52, .6, draw, 2.6, 2.6, 1.05, neck=(1.4, .2))
    c.ears(2.1, .13)
    c.nose(2.02, (.085, .085, .072), amount=.8)
    if not dressed:
        c.nude(1.58, ak, 1.28, lk, 1.45, (.41, -1.9, .84, .44, .36), hand=.19, unitard=True)
        return c

    def abs_(q, col, h):
        x, z = q.P[..., 0], q.P[..., 2]
        fr = q.P[..., 1] < 0
        mid = np.exp(-(x / .022) ** 2) * ((z > -.02) & (z < .55)) * fr
        for zz in (.14, .32):
            mid = np.maximum(mid, np.exp(-((z - zz + .5 * x * x) / .018) ** 2) * (np.abs(x) < .2) * fr * .6)
        d = np.hypot(x, (z - .03) * 1.4) - .028
        col = col * (1 - .2 * mid - .5 * q.aa(d) * fr)[..., None]
        return col, h - .014 * mid
    c.torso(-.3, 1.54, 0, skin(tone, blush, abs_), 16, 32, rim=(False, False), scale=.9)

    def warbands(q, col, h):
        d = arm_dist(q)
        for d0, w in ((.3, .045), (.41, .022)):
            col = over(col, "#2f9fb8", q.aa(np.abs(d - d0 + .03 * np.abs(((q.u * 9) % 1) - .5)) - w) * (.75 + .25 * q.noise(.02, .02, 3)))
        return col, h

    def arm_dist(q):
        out = None
        for s in (1, -1):
            o, axis, *_ = c.limbs[side_name(s) + "Arm"]
            d = (q.P - np.array(o)) @ np.array(axis)
            if s == q.side or out is None:
                out = d
        return np.abs(out)
    for s in (1, -1):
        o, axis, *_ = c.limbs[side_name(s) + "Arm"]

        def paint(q, o=np.array(o), axis=np.array(axis)):
            col, h = skin(tone, blush)(q)
            d = (q.P - o) @ axis
            for d0, w in ((.34, .045), (.45, .02)):
                col = over(col, "#2f9fb8", q.aa(np.abs(d - d0 + .04 * np.abs(((q.u * 9) % 1) - .5)) - w) * (.8 + .2 * q.noise(.02, .02, 3)))
            return col, h
        c.limb("Arm", -.1, 1.2, ak, paint, rings=14, segs=16, rim=(False, False), sides=(s,))
    c.hands(.2)
    hide, dark, furc = "#7a4628", "#4a2818", ("#b39478", "#fff4e0", "#55402c")
    with piece(c, "bottom"):
        legs = leather("#5a3a2a", 4, edge=0, crease=2.0)
        c.trousers(.1, lk, .98, leather("#5a3a2a", 4, edge=0), legs, rings=13, segs=18, piece="bottom")
    with piece(c, "shoes"):
        for s in (1, -1):
            band(c, "Leg", s, .9, .55, [(.9, .21, .23), (1.15, .18, .2), (1.45, .15, .17)], leather(hide, 8 + s, studs=0, edge=0), .03, 18, 8)
            for k, d in enumerate((1.08, 1.28)):
                rr = .235 - .03 * k
                c.tube(side_name(s) + "LowerLeg", [leg_at(c, s, d + .03 * math.cos(a), (rr * math.cos(a), rr * 1.08 * math.sin(a), 0))
                                                   for a in np.linspace(0, TAU, 16, endpoint=False)], .032, wrap("#c9a06a", .06), 7, closed=True,
                       share="bootcord")
            path = [leg_at(c, s, .9, (.22 * math.cos(a), .24 * math.sin(a), 0)) for a in np.linspace(0, TAU, 14, endpoint=False)]
            fur_band(c, side_name(s) + "LowerLeg", path, .085, *furc, .13, 36, True, -.9, 4, 8)
        boots(c, .41, -1.92, .92, .5, .42, leather(hide, 9, stitched=False, edge=0))
    with piece(c, "harness"):
        def braidline(q, col, h):
            x, z = q.P[..., 0], q.P[..., 2]
            fr = q.P[..., 1] < 0
            for s in (-1, 1):
                col = over(col, "#2a160c", q.aa(np.abs(x - s * .07) - .012) * fr)
            t = (z / .12) % 1
            cross = np.minimum(np.abs(x - (t - .5) * .13), np.abs(x + (t - .5) * .13))
            col = over(col, "#d9b27a", q.aa(cross - .013) * fr)
            return col, h
        c.torso(.6, 1.2, .05, leather(hide, 3, studs=.17, extra=braidline), 9, 34, bump=.8, scale=1.3)
        for s in (-1, 1):
            strap(c, [(s * .5, 1.42), (s * .3, 1.14)], .09, leather(dark, 5, edge=0), .02, parts=("UpperTorso",))
    with piece(c, "belt"):
        belt(c, .03, .26, dark, "#b9bfcc", .09, .16)
        c.ball("LowerTorso", (0, -.57, .03), (.17, .06, .17), plate("#8d98ae", seed=9, edge=.04, rivet=.08, dents=1), 16, 9)
        c.ball("LowerTorso", (0, -.63, .03), .07, gem("#2fd0c0"), 10, 7)
    with piece(c, "warskirt"), skirt_rig(c, -.2, -.85, most=.85):
        r = np.random.default_rng(5)
        n = 12
        for i in range(n):
            a = -math.pi / 2 + TAU * i / n
            top = np.array((.68 * math.cos(a), .5 * math.sin(a), -.05))
            out = unit(np.array((math.cos(a), math.sin(a), 0)))
            U = unit(np.cross(UP, out))
            W = unit(UP - out * .22)
            ln = .72 + .14 * (i % 2)
            slab(c, "LowerTorso", [(-.15, 0), (.15, 0), (.19, -ln * .75), (.0, -ln), (-.19, -ln * .75)], top + out * .03 * (i % 2), U, W, .045,
                 leather(hide if i % 2 else "#9a5e34", 20 + i % 3, edge=0, studs=0, extra=lambda q, col, h: (col, h)), centre=(0, -ln * .5),
                 share=f"flap{i % 2}")
            c.ball("LowerTorso", top + out * .09 - (0, 0, .12), .045, gold("#c9ced8"), 8, 6, share="flapstud")
        path = [(.7 * math.cos(a), .52 * math.sin(a), -.08) for a in np.linspace(.25, math.pi - .25, 12)]
        fur_band(c, "LowerTorso", path, .1, *furc, .24, 34, False, -1.2, 7, 8)
    with piece(c, "mantle"):
        path = [(.8 * math.cos(a), .47 * math.sin(a) + .03, 1.38 + .12 * math.sin(a) - .12 * max(0, -math.sin(a)) - .06 * abs(math.cos(a)))
                for a in np.linspace(-math.pi / 2, 3 * math.pi / 2, 24, endpoint=False)]
        rad = [.12 + .08 * abs(math.cos(a)) + .06 * max(0, math.sin(a)) for a in np.linspace(-math.pi / 2, 3 * math.pi / 2, 24, endpoint=False)]
        fur_band(c, "UpperTorso", path, rad, *furc, .24, 130, True, -.5, 2, 10)
        sheet(c, "UpperTorso", [(-.75, .86, .78, .9), (-.08, .8, .72, .85), (.22, .66, .52, .85), (.9, .76, .48, .95), (1.4, .66, .46, 1.1)],
              fur("#c99a68", "#f6e2c0", "#5a3c24", 6, leopard("#3a2010", "#8a5830", 2, .34), .22), th=.06, segs=20, rings=12, wave=.08,
              folds=7, bump=1.5)
        for k, x in enumerate((-.22, 0, .22)):
            p = np.array(c.front(x, 1.2 - .05 * (x == 0))) + (0, -.07, 0)
            curve(c, "UpperTorso", [p, p + (0, -.04, -.11), p + (.03, -.01, -.22)], [.045, .032, .003], ridged("#d9c9a0", "#fff6dc", .05), 8, 8)
        pts = [np.array(c.front(x, z)) + (0, -.05, 0) for x, z in ((-.4, 1.32), (-.22, 1.2), (0, 1.13), (.22, 1.2), (.4, 1.32))]
        curve(c, "UpperTorso", pts, [.018] * 5, wrap("#3a2214", .05), 6, 16)
    with piece(c, "vambraces"):
        for s in (1, -1):
            band(c, "Arm", s, .76, .38, [(.76, .18, .19), (1.16, .11, .12)], leather(dark, 14 + s, studs=.11), .03, 16, 7)
            c.tube(side_name(s) + "UpperArm", [arm_at(c, s, .2, (.245 * math.cos(a), .255 * math.sin(a), 0))
                                               for a in np.linspace(0, TAU, 18, endpoint=False)], .035, gold(), 8, closed=True, share="armring")

    hair = ("#b4421e", "#ff9a50", "#5a170a")
    with piece(c, "hair"):
        cap_hair(c, hair[0], hair[2], -.55, .62, .045, part_x=0.0)
        lock = strand(*hair)
        spec = []
        for s in (1, -1):
            for i in range(5):
                root = (s * (.03 + .08 * i), -.54 + .05 * i, 2.14 + .52 - .025 * i)
                spec.append((root, (s * (.7 + .1 * i), -.15, -.15 - .1 * i), .42 + .09 * i, .1, 1.7))
        lock_row(c, "hair", lock, spec, seed=2)
        r = np.random.default_rng(6)
        for i in range(18):
            az = 1.9 + i / 17 * (TAU - 3.8)
            p, n = c.head_point(az, 2.14 + r.uniform(.0, .25), .05)
            c.clump(p, n * .5 + np.array((0, 0, -1)), r.uniform(.8, 1.1), r.uniform(.14, .18), .2, .45, "hair", lock, n=6)
    with piece(c, "braids"), neck_rig(c, 1.5, .3):
        for s in (1, -1):
            braid(c, "Head", [(s * .52, .08, 2.14), (s * .68, -.16, 1.8), (s * .62, -.45, 1.42), (s * .5, -.58, 1.02), (s * .48, -.6, .68)], .175, *hair,
                  n=12, tie="#2f9fb8")
            c.tube("Head", [(s * .66, -.22, 1.73), (s * .65, -.3, 1.63)], .175, gold(), 12, share="braidring")
    with piece(c, "headband"), rigid(c, "Head"):
        pts = [c.head_point(a, 2.14 + .34 - .06 * abs(math.sin(a / 2)), .09)[0] for a in np.linspace(0, TAU, 30, endpoint=False)]
        c.tube("Head", pts, .05, leather(dark, 6, edge=0), 8, closed=True, flat=1.3, up=(0, 0, 1))
        p, _ = c.head_point(0, 2.48, .16)
        c.ball("Head", p, (.08, .05, .1), gem("#2fd0c0"), 10, 7)
        for s in (1, -1):
            p, n = c.head_point(s * 1.25, 2.45, .12)
            for k, (col_, ln) in enumerate((("#f4ecd8", .62), ("#2f9fb8", .48))):
                leaf(c, "Head", p + (0, .06 * k, .42 - .1 * k), n, ln, .09, leafpaint(col_, "#3a2a20" if k == 0 else "#9ae8f0", "#8a6a40"),
                     f"feather{k}", -.3, s * (.45 + .4 * k))

    with piece(c, "axe"), rigid(c, "RightHand"):
        g = np.array(c.grip(-1))
        D = unit(np.array((-.24, -.1, 1.0)))
        side = unit(np.cross(D, (0, -1, 0)))
        foot, top = g - D * 1.0, g + D * 2.1
        curve(c, "RightHand", [foot, g - D * .1, g + D * 1.0 + side * .02, top], [.085, .075, .08, .085], wood("#6a3e20", 5), 10, 20)
        c.tube("RightHand", [g - D * .3, g + D * .26], .095, wrap("#3a2014", .07), 10)
        c.ball("RightHand", foot, .13, plate("#8d98ae", seed=4, edge=0, dents=1), 12, 8)
        hc = g + D * 1.72
        for s in (1, -1):
            k = 1.0 if s * side[0] < 0 else .82
            o_ = [(0, .2), (.2, .24), (.46, .46), (.66, .56), (.78, .34), (.83, .05), (.78, -.26), (.62, -.55), (.44, -.4), (.22, -.22), (0, -.2)]

            def blade(q, U=side * s, k=k):
                q.shade, q.gloss = .7, .4
                rel = q.P - hc
                u, v = (rel @ U) / k, (rel @ D) / k
                col = metal_ramp(q, "#8b95ab") * (1 + (q.noise(.25, .25, 3, 3) - .5)[..., None] * .4)
                rad = np.hypot(u - .05, v)
                edge = ss(.62, .68, rad) * (u > .35)
                col = over(col, "#e8eefc", edge * .85)
                col = col * (1 - .4 * np.exp(-((rad - .62) / .014) ** 2) * (u > .35))[..., None]
                run = np.abs(np.hypot(u - .05, v) - .42 - .035 * np.sign(np.sin(np.arctan2(v, u - .05) * 16)))
                m = q.aa(run - .016) * (u > .2)
                col = over(col, "#5ae8f0", m)
                col = over(col, "#7a4a30", np.clip((q.noise(.1, .1, 7, 3) - .66) * 5, 0, 1) * .55 * (1 - edge))
                for x, y in ((.1, .1), (.1, -.1), (.26, 0)):
                    d = np.hypot(u - x, v - y)
                    col = over(col, "#2a2430", q.aa(d - .05))
                    col = over(col, metal_ramp(q, "#d9b25a"), q.aa(d - .038))
                return np.clip(col, 0, 1), -.015 * m
            slab(c, "RightHand", [(u * k, v * k) for u, v in o_], hc, side * s, D, .075, blade, centre=(.3 * k, 0), scale=1.3, share=None)
        c.tube("RightHand", [hc - D * .26, hc + D * .26], .13, plate("#7d879d", seed=5, edge=.05, rivet=.09, dents=1), 12)
        curve(c, "RightHand", [top, top + D * .2, top + D * .42], [.09, .06, .004], metal("#c9d2e4"), 8, 8)
    return c


# ==================================================================== count crimson
def count_crimson(dressed):
    tone, blush = "#e4dbea", "#b07aa8"
    c = Fig("count-crimson", dressed, tone, blush, 230)
    keys = [(-.45, .38, .26, .3, 2.6), (-.15, .42, .28, .32, 2.6), (.35, .36, .25, .27, 2.5), (.85, .5, .34, .31, 2.6), (1.2, .62, .33, .34, 2.8),
            (1.44, .46, .27, .3, 2.5), (1.6, .2, .19, .21, 2)]
    c.set_torso(keys, .35, 1.6, .15)
    c.set_limb("Arm", (.6, 0, 1.28), .26, .66, 1.26, .14)
    c.set_limb("Leg", (.23, 0, -.25), .03, .82, 1.66, .14)
    ak = [(-.15, .08, .09), (0, .16, .17), (.66, .11, .115), (1.26, .075, .08), (1.4, .075, .08)]
    lk = [(-.2, .2, .22), (.2, .2, .22), (.82, .125, .135), (1.1, .12, .13), (1.66, .08, .09), (1.8, .08, .09)]
    hz = 2.24

    def draw(f):
        for s in (1, -1):
            f.glow(s * .21, .07, .19, .14, "#6a3a80", .45)
            f.glow(s * .34, -.25, .1, .2, "#8a70a0", .3)
            f.eye(s, .21, .02, .15, .115, "#e0203a", (-s * .008, 0), .34 if s > 0 else .42, .06, .22, .56, .028, tone, .09, .4, "#f4eef8")
        f.stroke([(.07, .17), (.23, .31), (.43, .27)], [.014, .03, .004], "#1a1020")
        f.stroke([(-.07, .15), (-.23, .22), (-.43, .23)], [.014, .03, .004], "#1a1020")
        f.stroke([(.025, .0), (.045, -.13), (.0, -.165)], [.002, .008, .004], rgb(tone) * .7)
        f.mouth(.01, -.3, .34, -.005, -.075, .28, 0, .045, lip="#8a2a48", line=.012)
        for s in (1, -1):
            x0 = .01 + s * .085
            zt = -.308 + s * .012
            f.stroke_poly([(x0, zt), (x0 + .003, zt - .045), (x0 + .006, zt - .1)], [.034, .022, .001], "#4a1a30")
            f.stroke_poly([(x0, zt), (x0 + .003, zt - .043), (x0 + .006, zt - .092)], [.027, .016, .001], "#ffffff")

    c.head(hz, .49, .47, .48, .62, draw, 2.3, 2.4, .8, neck=(1.45, .14))
    for s in (1, -1):
        curve(c, "Head", [(s * .44, .03, hz - .06), (s * .55, .05, hz + .02), (s * .66, .1, hz + .18)], [.11, .08, .004], skin(tone, blush, amount=.9),
              10, 9, flat=.45, up=(0, 1, 0))
    c.nose(hz - .13, (.06, .085, .09), amount=.25)
    if not dressed:
        c.nude(1.62, ak, 1.38, lk, 1.8, (.29, -2.16, .8, .34, .3), hand=.15, unitard=True)
        return c

    black, red, wine = "#24202c", "#c0142c", "#6e0f26"
    c.hands(.16)
    with piece(c, "bottom"):
        def stripes(q, col, h):
            t = np.abs(((q.X / .085) % 1) - .5)
            col = over(col, "#6a6478", np.clip(1 - np.abs(t - .25) / .06, 0, 1) * .5)
            return col, h + .012 * np.exp(-(q.X / .012) ** 2)
        pant = fabric_("#2c2836", 3, .6, extra=stripes)
        c.trousers(.2, lk, 1.55, pant, pant, rings=15, segs=18, piece="bottom")
    with piece(c, "shoes"):
        boots(c, .29, -2.17, 1.02, .38, .36, plain("#17141d", .7, .02), "#3a1018", toe_up=.12)
        for s in (1, -1):
            band(c, "Leg", s, 1.42, .34, [(1.42, .11, .12), (1.8, .1, .11)], plain("#17141d", .6, .02), .02, 16, 5)
            X, Y = c.foot_frame(s, .29, .16)
            p = np.array((.29 * s, .02, -2.17)) - Y * .42 + (0, 0, .3)
            c.tube(side_name(s) + "Foot", [p + X * u + np.array((0, 0, v)) for u, v in ((-.1, -.02), (.1, -.02), (.1, .09), (-.1, .09))], .022,
                   gold("#cfd3dc"), 7, closed=True)
    with piece(c, "waistcoat"):
        def brocade(q):
            x, z = q.P[..., 0], q.P[..., 2]
            fr = q.P[..., 1] < 0
            col, h = fabric_("#8a1430", 5, .5, "damask", "#e0a83c", .2, sheen=.25)(q)
            col = over(col, black, q.aa(np.abs(x) - .02) * fr)
            for s in (-1, 1):
                col = over(col, metal_ramp(q, "#d9a93c"), q.aa(np.abs(x - s * .045) - .013) * fr)
            v = (np.abs(x) - (z - .7) * .34)
            col = over(col, "#f4f0f6", q.aa(v) * (z > .7) * fr)
            col = over(col, metal_ramp(q, "#d9a93c"), q.aa(np.abs(v - .015) - .015) * (z > .7) * fr)
            for zz in (.12, .3, .48, .64):
                d = np.hypot(x - .075, z - zz)
                col = over(col, "#3a2408", q.aa(d - .038))
                col = over(col, metal_ramp(q, "#e8bc4c"), q.aa(d - .028))
                h = h + .022 * q.aa(d - .03)
            return col, h
        c.torso(-.02, 1.56, .03, brocade, 16, 34, scale=1.3)
        belt(c, -.0, .11, "#17141d", off=.05, studs=0)
    with piece(c, "coat"):
        def coatp(q):
            col, h = fabric_(black, 7, 1.0, "damask", "#4a3a5c", .3, sheen=.2)(q)
            front = np.minimum(np.abs(q.u - .0), np.abs(q.u - .5))
            col = over(col, metal_ramp(q, "#c99a34"), (np.abs(front - .018) < .006) * 1.0)
            col = over(col, metal_ramp(q, "#c99a34"), q.aa(np.abs(q.Y - .08) - .02))
            col = over(col, red, (q.u > .5) * 1.0)
            return col, h
        with skirt_rig(c, -.25, -.9, most=.75):
            tails = [(-1.3, .62, .52, 1.05), (-.6, .52, .42, .9), (-.1, .48, .36, .85), (.2, .42, .32, .7)]
            sheet(c, "LowerTorso", tails, coatp, th=.04, segs=22, rings=13, wave=.05, folds=7)
        c.coat(.18, 1.5, .11, coatp, 13, 29, gap=lambda t: .75 + .2 * t * t, thick=.05)
        sl = [(-.15, .08, .09), (0, .18, .19), (.66, .13, .14), (1.0, .12, .13), (1.14, .13, .14)]
        c.limb("Arm", -.14, 1.1, sl, fabric_(black, 8, 1.2, "damask", "#4a3a5c", .3, sheen=.2), rings=14, segs=16)
        for s in (1, -1):
            band(c, "Arm", s, .9, .24, [(.9, .135, .145), (1.14, .165, .175)], fabric_(wine, 9, .3, hem=.06, hem_color="#c99a34", hem_ink=wine), .02, 18, 5)
            for k in range(3):
                c.ball(side_name(s) + "LowerArm", arm_at(c, s, .96 + .07 * k, (s * .13, -.11, 0)), .03, gold(), 8, 5, share="cuffbtn")
            path = [arm_at(c, s, 1.15, (.115 * math.cos(a), .12 * math.sin(a), .0)) for a in np.linspace(0, TAU, 16, endpoint=False)]
            c.tube(side_name(s) + "LowerArm", [p + (0, 0, .018 * math.sin(i * math.pi)) for i, p in enumerate(path)], .05,
                   fabric_("#f4f0f8", 2, .5), 8, closed=True, share="lacecuff")
            for i, p in enumerate(path[::2]):
                c.ball(side_name(s) + "LowerArm", p - (0, 0, .045), (.045, .045, .05), plain("#f8f4fc", .1, .04), 7, 5, share="frill")
            c.ball(side_name(s) + "UpperArm", arm_at(c, s, -.01, (s * .09, 0, .08)), (.2, .2, .055), gold("#c99a34"), 16, 7)
            for i in range(9):
                a = -math.pi / 2 + (i - 4) * .36
                p = arm_at(c, s, .04, (s * (.11 + .17 * math.cos(a * .5)), .18 * math.sin(a * 1.2), .06))
                c.tube(side_name(s) + "UpperArm", [p, p + (s * .02, 0, -.14)], [.026, .018], gold(), 6, share="epaulet")
    with piece(c, "cravat"):
        white = "#f8f4fc"
        front = np.array(c.front(0, 1.3))
        r = np.random.default_rng(2)
        for j, (z, w, ln) in enumerate(((1.42, .25, .24), (1.26, .21, .24), (1.1, .15, .24))):
            y = c.front(0, z - .08)[1]
            pts = []
            for i in range(17):
                u = i / 16 * 2 - 1
                pts.append((u * w, 0, -ln * (1 - .45 * u * u) - .035 * (i % 2)))
            outline = [(-w * .6, .02), (w * .6, .02)] + [(p[0], p[2]) for p in pts[::-1]]

            def frill(q, w=w):
                col, h = weave(q, white, .02), q.zero.copy()
                ridge = np.sin(q.P[..., 0] / w * 13 + np.sin(q.P[..., 2] * 20))
                col = col * (1 - .2 * ss(.0, -1, ridge))[..., None]
                return col, ridge * .012
            slab(c, "UpperTorso", outline, (0, y - .1 - .012 * j, z), (1, 0, 0), (0, -.12, 1), .045, frill, bulge=.06, centre=(0, -ln * .4))
        y = c.front(0, 1.36)[1]
        c.tube("UpperTorso", [(.19 * math.sin(a), -.19 * math.cos(a) * 1.1 + .01, 1.52) for a in np.linspace(0, TAU, 18, endpoint=False)], .065,
               fabric_(white, 3, .4), 8, closed=True)
        c.ball("UpperTorso", (0, y - .22, 1.38), (.095, .05, .11), gold(), 14, 9)
        c.ball("UpperTorso", (0, y - .26, 1.38), (.062, .045, .076), gem("#ff1a3c"), 10, 8)
    with piece(c, "cape"):
        def capep(q):
            inside = q.u > .5
            col, h = fabric_(black, 13, 1.2, sheen=.25)(q)
            lin = weave(q, red, .03) * (1 + (q.noise(.09, .9, 4) - .5)[..., None] * .5)
            col = over(col, lin, inside * 1.0)
            edge = np.minimum(np.minimum(q.u, np.abs(q.u - .5)), 1 - q.u)
            col = over(col, red, (edge < .014) * 1.0)
            col = over(col, metal_ramp(q, "#c99a34"), (np.abs(edge - .022) < .005) * 1.0)
            return col, h
        with skirt_rig(c, -.3, -1.2, most=.35):
            keys_ = [(-1.85, 1.3, .82, 1.45), (-.9, 1.06, .64, 1.45), (0, .9, .54, 1.4), (.8, .84, .47, 1.45), (1.3, .76, .43, 1.6), (1.56, .44, .36, 1.75)]
            sheet(c, "UpperTorso", keys_, capep, th=.04, segs=34, rings=22, wave=.085, folds=11, scale=.9)
    with piece(c, "collar"), neck_rig(c, 1.35, .3):
        def collarp(q):
            inside = q.u > .5
            col, h = fabric_(black, 14, .3, sheen=.3)(q)
            lin, h2 = fabric_(red, 15, .4, "damask", "#8a0a20", .18, sheen=.3)(q)
            col = over(col, lin, inside * 1.0)
            edge = np.minimum(np.minimum(q.u, np.abs(q.u - .5)), 1 - q.u)
            tip = q.aa(q.L - .045 - q.Y)
            col = over(col, metal_ramp(q, "#d9a93c"), np.maximum(tip, (edge < .012) * 1.0))
            return col, np.where(inside, h2, h)
        rings, segs = 12, 30
        a = math.pi / 2 + np.linspace(-2.15, 2.15, segs)
        t_ = np.linspace(-1, 1, segs)
        peak = .42 + .58 * np.exp(-((np.abs(t_) - .5) / .24) ** 2)
        rows = []
        for i in range(rings):
            t = i / (rings - 1)
            row = []
            for o, order in ((.05, slice(None)), (0, slice(None, None, -1))):
                aa, pk = a[order], peak[order]
                rx = .4 + .6 * t ** 1.2 * pk + o
                ry = .3 + .34 * t ** 1.2 * pk + o
                z = 1.38 + 1.22 * t * pk
                row.append(np.stack([rx * np.cos(aa), ry * np.sin(aa) + .05, z], 1))
            rows.append(np.concatenate(row))
        c.surf("UpperTorso", rows, collarp, cap="strip", kind="solid", scale=1.2)
        for s in (1, -1):
            c.ball("UpperTorso", (s * .36, -.3, 1.45), (.085, .05, .085), gold(), 12, 8)
            c.ball("UpperTorso", (s * .36, -.34, 1.45), .04, gem("#ff1a3c"), 8, 6)
        curve(c, "UpperTorso", [(-.36, -.34, 1.43), (-.18, -.46, 1.24), (0, -.5, 1.18), (.18, -.46, 1.24), (.36, -.34, 1.43)], [.024] * 5,
              gold(), 7, 18)
    with piece(c, "hair"):
        h0, hd, hl = "#2c2440", "#0e0a18", "#8a78b8"

        def slick(q):
            x, y, z = q.P[..., 0], q.P[..., 1], q.P[..., 2]
            flow = np.arctan2(x, z - hz + .15) + .35 * y
            s = .5 + .5 * np.sin(flow * 34 + 3 * q.noise(.2, .2, 3))
            col = q.flat(hd) * (1 - s)[..., None] + q.flat(h0) * s[..., None]
            gl = np.exp(-((z - hz - .66 + .25 * x * x) / .06) ** 2)
            col = over(col, hl, gl * (.35 + .65 * s))
            q.gloss = .3
            return col, s * .02
        cz, rz = hz, .62
        a = ring_angles(34)
        down = .5 - .5 * np.sin(a)
        ang = np.abs(((a + math.pi / 2 + math.pi) % TAU) - math.pi)
        lo = np.interp(ang, [0, .25, .55, .85, 1.15, 1.5, 2.0, math.pi], [.5, .7, .76, .42, .05, .22, -.35, -.55])
        rows = []
        for q_ in (0, .14, .3, .5, .7, .88):
            z = cz + rz * (lo + (.95 - lo) * q_)
            puff = .045 + .07 * math.sin(q_ * math.pi * .9) * np.clip(down * 1.5, .3, 1)
            row = np.stack([c.head_ring(zz, np.array([aa]), pp)[0] for zz, aa, pp in zip(z, a, puff)])
            row[:, 2] += .16 * math.sin(q_ * math.pi * .75) * np.clip(down * 1.6 - .5, 0, 1)
            rows.append(row)
        m = rows[-1].mean(0)
        for k, dz in ((.65, .09), (.3, .13), (.04, .14)):
            rows.append(m + (rows[-1] - m) * k + (0, .03, dz))
        loft(c, "Head", rows, slick)
        lock = strand("#3a3054", "#a090d0", "#100a1c")
        for s in (1, -1):
            for i in range(3):
                curve(c, "Head", [(s * (.04 + .1 * i), -.44 + .04 * i, hz + .5), (s * (.14 + .13 * i), -.44 + .09 * i, hz + .79 - .02 * i),
                                  (s * (.3 + .1 * i), -.08 + .1 * i, hz + .76 - .08 * i), (s * (.36 + .08 * i), .42, hz + .48 - .14 * i)],
                      [.05, .075, .065, .008], lock, 8, 12, flat=.55, share="slick")
            curve(c, "Head", [(s * .47, -.16, hz + .28), (s * .5, -.2, hz + .02), (s * .45, -.3, hz - .18)], [.06, .05, .004], lock, 8, 8, flat=.45,
                  share="burn")
    return c


# ==================================================================== fairy pip
def fairy_pip(dressed):
    tone, blush = "#ffd5bd", "#ff6f88"
    c = Fig("fairy-pip", dressed, tone, blush, 240)
    keys = [(-.4, .32, .25, .28, 2.3), (-.15, .35, .27, .3, 2.3), (.2, .26, .22, .22, 2.2), (.52, .3, .25, .24, 2.3), (.74, .32, .23, .24, 2.4),
            (.9, .23, .19, .2, 2.2), (1.02, .12, .13, .14, 2)]
    c.set_torso(keys, .16, 1.02, .12)
    c.set_limb("Arm", (.31, 0, .76), .42, .4, .76, .1)
    c.set_limb("Leg", (.19, 0, -.22), .05, .52, 1.02, .11)
    ak = [(-.1, .05, .055), (0, .095, .1), (.4, .072, .076), (.76, .056, .06), (.86, .056, .06)]
    lk = [(-.18, .16, .18), (.08, .17, .19), (.52, .105, .115), (.7, .11, .12), (1.02, .072, .08), (1.14, .072, .08)]
    hz = 1.79

    def draw(f):
        for s in (1, -1):
            f.glow(s * .37, -.24, .14, .08, "#ff4f78", .6)
            f.eye(s, .25, -.04, .17, .2, "#19b6c9", (-s * .012, -.008), .08, .02, .03, .62, .027, tone, .08, .46)
            f.ink("#ffffff", f.aa(np.hypot(f.x - s * .2, f.z + .11) - .02))
            f.stroke([(s * .1, .24), (s * .25, .3), (s * .41, .26)], [.008, .016, .004], "#c0602a")
        r = np.random.default_rng(9)
        for s in (1, -1):
            for i in range(11):
                x, z = s * .33 + r.normal(0, .08), -.21 + r.normal(0, .04)
                f.ink("#b8603c", f.aa(np.hypot(f.x - x, f.z - z) - r.uniform(.007, .013)) * .85)
        for x in (-.05, .0, .05):
            f.ink("#b8603c", f.aa(np.hypot(f.x - x, f.z + .18 + .02 * (x == 0)) - .006) * .7)
        f.mouth(0, -.33, .24, .005, -.115, .3, .55, 0, lip="#f4909c", line=.011)

    c.head(hz, .63, .58, .58, .66, draw, 2.3, 2.35, .9, neck=(.9, .11))
    for s in (1, -1):
        curve(c, "Head", [(s * .58, .04, hz - .09), (s * .72, .06, hz - .04), (s * .86, .12, hz + .1)], [.1, .075, .004], skin(tone, blush, amount=1),
              10, 9, flat=.45, up=(0, 1, 0))
    c.nose(hz - .15, (.048, .05, .042), amount=1.0)
    if not dressed:
        c.nude(1.04, ak, .88, lk, 1.14, (.25, -1.57, .54, .26, .25), hand=.12, unitard=True)
        return c

    c.hands(.12)
    c.torso(.45, 1.0, 0, skin(tone, blush), 6, 24, rim=(False, False))
    c.limb("Arm", -.08, .8, ak, skin(tone, blush), rings=9, segs=12, rim=(False, False))
    pink, rose, mint = "#ff86b4", "#d93a7c", "#7fd8a8"
    with piece(c, "bottom"):
        def legg(q):
            col, h = weave(q, "#5fb98a", .04), q.zero.copy()
            t = ((q.Y + .1 * np.sin(q.u * TAU * 2)) / .19) % 1
            col = over(col, "#d8ffd0", np.clip(1 - np.abs(t - .5) / .09, 0, 1) * .8)
            col = over(col, "#2f7a5a", motif(q, q.X, q.Y, .17) * .7)
            return col, h
        c.trousers(.14, lk, 1.0, legg, legg, rings=13, segs=14, piece="bottom")

    def petal(a, b, edge="#fff0f7", seed=0):
        def paint(q):
            t = ss(.0, .5, np.minimum(q.v, 1 - q.v))
            col = q.flat(a) * (1 - t)[..., None] + q.flat(b) * t[..., None]
            streak = q.noise(.018, q.L, seed + 3)
            col = col * (.86 + .28 * streak)[..., None]
            col = over(col, edge, np.exp(-((np.minimum(q.v, 1 - q.v) - .47) / .05) ** 2) * .8)
            mid = np.minimum(np.minimum(q.u, 1 - q.u), np.abs(q.u - .5))
            col = over(col, edge, np.clip(1 - mid / .025, 0, 1) * .45)
            q.gloss = .15
            return np.clip(col, 0, 1), streak * .014
        return paint

    def ring_of_petals(n, z, rx, ry, ln, w, flare, paint, share, phase=0.0, part="LowerTorso"):
        for i in range(n):
            a = -math.pi / 2 + TAU * (i + phase) / n
            out = unit(np.array((math.cos(a), math.sin(a), 0)))
            U = unit(np.cross(UP, out))
            W = unit(UP - out * flare)
            o = (rx * math.cos(a), ry * math.sin(a), z)
            outline = [(-w * .35, .03), (w * .35, .03), (w * .8, -ln * .3), (w, -ln * .62), (w * .65, -ln * .9), (.0, -ln * 1.04),
                       (-w * .65, -ln * .9), (-w, -ln * .62), (-w * .8, -ln * .3)]
            slab(c, part, outline, o, U, W, .03, paint, bulge=.07, centre=(0, -ln * .52), share=share)

    with piece(c, "skirt"), skirt_rig(c, -.1, -.55, most=.75):
        ring_of_petals(8, .14, .29, .25, .84, .24, .85, petal(rose, "#ff9ac4"), "petalc", .5)
        ring_of_petals(8, .18, .31, .27, .62, .2, .95, petal(pink, "#ffc6de", seed=2), "petalb")
        c.torso(-.3, .2, .01, fabric_(rose, 3, .6), 6, 24, keys=[(-.3, .42, .34, .37, 2.2), (.2, .27, .23, .23, 2.2)])
    with piece(c, "bodice"):
        def bodice(q):
            col, h = fabric_(pink, 4, .4)(q)
            x, z = q.P[..., 0], q.P[..., 2]
            t = np.abs(((np.arctan2(x, -q.P[..., 1]) * 2.6) % 1) - .5) * 2
            col = over(col, "#ffd0e4", ss(.3, .9, t) * ss(.35, .65, z) * .8)
            col = col * (1 - .35 * ss(.86, 1.0, t))[..., None]
            vine = np.abs(x - .08 * np.sin(z * 16)) - .009
            col = over(col, "#3f9a5a", q.aa(vine) * (q.P[..., 1] < 0))
            return col, h
        c.torso(.12, .68, .025, bodice, 9, 32, scale=1.3)
        ring_of_petals(10, .73, .31, .245, .2, .11, -.35, petal("#ff6aa4", "#ffc6de", seed=4), "petaltop", .5, "UpperTorso")
        for i in range(10):
            a = -math.pi / 2 + TAU * i / 10
            leaf(c, "LowerTorso", (.3 * math.cos(a), .25 * math.sin(a), .18), (math.cos(a), math.sin(a), .1), .28, .095,
                 leafpaint("#2f7a4a", "#9ad860"), "waistleaf", .2, 0)
        c.tube("LowerTorso", ring_path(c, .16, .06, 22), .045, wrap("#3f9a5a", .06), 8, closed=True)
        for s in (1, -1):
            strap(c, [(s * .2, .68), (s * .17, .9)], .03, plain("#3f9a5a", 0, .05), .02, parts=("UpperTorso",))

    def flower(part, at, face, r, color, centre="#ffd23a", share="fl"):
        face = unit(np.array(face, float))
        U = unit(np.cross(UP if abs(face[2]) < .9 else np.array((0, -1.0, 0)), face))
        W = np.cross(face, U)
        outline = []
        for i in range(30):
            a = TAU * i / 30
            rr = r * (.62 + .38 * abs(math.cos(a * 2.5)) ** .6)
            outline.append((rr * math.cos(a), rr * math.sin(a)))

        def bloom(q):
            t = ss(.05, .42, np.minimum(q.v, 1 - q.v))
            col = q.flat(centre) * (1 - t)[..., None] + q.flat(color) * t[..., None]
            line = np.abs(((q.u * 5) % 1) - .5)
            col = col * (1 - .22 * np.clip(1 - line / .06, 0, 1) * t)[..., None]
            return col, q.zero
        slab(c, part, outline, at, U, W, .025, bloom, bulge=.035, share=share + color)
        c.ball(part, np.array(at) + face * .05, r * .28, plain(centre, .2, .12), 8, 6, share=share + "eye" + centre)

    with piece(c, "shoes"):
        boots(c, .25, -1.58, .62, .3, .28, leather("#5a9a5a", 3, stitched=False, edge=0), "#3a5a30", toe_up=.75)
        for s in (1, -1):
            for i in range(7):
                a = TAU * i / 7
                leaf(c, side_name(s) + "LowerLeg", leg_at(c, s, .86, (.09 * math.cos(a), .1 * math.sin(a), 0)), (math.cos(a), math.sin(a), 0),
                     .24, .065, leafpaint("#3f8a4a", "#b8e86a"), "ankleleaf", .8)
            X, Y = c.foot_frame(s, .25, .16)
            flower(side_name(s) + "Foot", np.array((.25 * s, .02, -1.58)) - Y * .26 + (0, 0, .32), (s * .2, -.6, .8), .12, "#ff86b4")
    with piece(c, "bracelets"):
        for s in (1, -1):
            pts = [arm_at(c, s, .68, (.072 * math.cos(a), .076 * math.sin(a), 0)) for a in np.linspace(0, TAU, 12, endpoint=False)]
            c.tube(side_name(s) + "LowerArm", pts, .022, wrap("#3f9a5a", .04), 6, closed=True, share="vine")
            flower(side_name(s) + "LowerArm", arm_at(c, s, .68, (s * .09, -.03, 0)), (s, -.5, 0), .085, "#fff3a0", "#ff8a2a")

    hair = ("#8a5ad8", "#ffb8f0", "#3a1f7a")
    with piece(c, "hair"):
        cap_hair(c, hair[0], hair[2], -.35, .62, .04)
        lock = strand(*hair)
        spec = []
        for i in range(8):
            x = -.34 + .11 * i
            spec.append(((x * .6 + .08, -.56 + .2 * x * x, hz + .58), (x * 1.5 - .35, -.42, -.2), .5 - .06 * abs(i - 3), .11, 1.6))
        lock_row(c, "hair", lock, spec, seed=3)
        r = np.random.default_rng(4)
        for i in range(30):
            az = 1.15 + i / 29 * (TAU - 2.3)
            p, n = c.head_point(az, hz + r.uniform(-.05, .35), .05)
            tan = unit(np.cross(UP, n))
            c.clump(p, n * .55 + np.array((0, 0, -.8)) + tan * r.uniform(-.3, .3), r.uniform(.55, .75), r.uniform(.12, .17), -.55, .45, "hair",
                    lock, n=6)
        for s in (1, -1):
            curve(c, "Head", [(s * .5, -.3, hz + .3), (s * .64, -.34, hz - .1), (s * .56, -.4, hz - .42), (s * .66, -.42, hz - .52)],
                  [.09, .085, .06, .004], lock, 8, 12, flat=.5, share="side")
        buns = [(s * .42, .14, hz + .72) for s in (1, -1)]
        for p in buns:
            c.ball("Head", p, (.23, .23, .22), lock, 14, 10)
            for i in range(7):
                a = TAU * i / 7
                curve(c, "Head", [np.array(p) + (0, 0, .2), np.array(p) + (.22 * math.cos(a), .22 * math.sin(a), .1),
                                  np.array(p) + (.24 * math.cos(a + .9), .24 * math.sin(a + .9), -.06)], [.02, .07, .006], lock, 7, 8, flat=.4,
                      share="bun")
    with piece(c, "flowercrown"), rigid(c, "Head"):
        z = hz + .46
        pts = [c.head_point(a, z - .05 * math.cos(a) + .06, .13)[0] for a in np.linspace(0, TAU, 30, endpoint=False)]
        c.tube("Head", pts, .035, wrap("#3f8a4a", .05), 7, closed=True)
        colors = ["#ffffff", "#ff86b4", "#ffd23a", "#7ac8ff"]
        for i, a in enumerate(np.linspace(-1.9, 1.9, 9)):
            p, n = c.head_point(a, z - .05 * math.cos(a) + .07, .17)
            big = 1.0 if i % 2 == 0 else .72
            flower("Head", p, n + (0, 0, .35), .15 * big, colors[i % 4], "#ffd23a" if i % 4 != 2 else "#ff7a2a", "cr")
            p2, n2 = c.head_point(a + .22, z - .05 * math.cos(a) + .03, .14)
            leaf(c, "Head", p2 + (0, 0, .08), n2, .19, .07, leafpaint("#3f8a4a", "#a8e060"), "crownleaf", .2, .8 if i % 2 else -.8)

    stem = np.array((0, .34, .66))
    with piece(c, "wings"), rigid(c, "UpperTorso"):
        upper = [(.04, .04), (.22, .5), (.55, .98), (.98, 1.3), (1.38, 1.36), (1.55, 1.12), (1.48, .74), (1.22, .42), (.88, .2), (.45, .06), (.1, -.06)]
        lower = [(.06, -.02), (.45, -.06), (.85, -.2), (1.05, -.46), (1.0, -.74), (.8, -.88), (.68, -1.12), (.48, -1.02), (.28, -.66), (.1, -.3)]
        for outline, mid, tag in ((upper, (.78, .62), "wu"), (lower, (.5, -.42), "wl")):
            dense = smooth_path(outline + [outline[0]], 48)[:-1]
            for s in (1, -1):
                U = unit(np.array((s, .42, 0)))

                def wing(q, U=U, mid=mid, dense=dense, up=tag == "wu"):
                    rel = q.P - stem
                    u, v = rel @ U, rel[..., 2]
                    rad = np.hypot(u, v)
                    far = math.hypot(*mid) * 1.8
                    t = np.clip(rad / far, 0, 1)
                    col = q.flat("#e8fbff")
                    col = over(col, "#8fe4ff", ss(.1, .45, t))
                    col = over(col, "#b79cff", ss(.45, .72, t))
                    col = over(col, "#ff9ad0", ss(.72, .95, t))
                    cell = q.noise(.14, .14, 5, 2)
                    col = col * (.92 + .22 * cell)[..., None]
                    dist = np.full(u.shape, 9.0)
                    for i in range(len(dense)):
                        a, b = dense[i], dense[(i + 1) % len(dense)]
                        e = b - a
                        k = np.clip(((u - a[0]) * e[0] + (v - a[1]) * e[1]) / (e @ e + 1e-9), 0, 1)
                        dist = np.minimum(dist, np.hypot(u - a[0] - e[0] * k, v - a[1] - e[1] * k))
                    ang = np.arctan2(v, u)
                    spread = np.abs(((ang * (7 if up else 6) + .5 * np.sin(rad * 5)) % 1) - .5)
                    vein = q.aa((0.5 - spread) * rad / 6 - .009) * (rad < far * .86)
                    cross = q.aa(np.abs(((rad - .08 * np.sin(ang * 14)) % .3) - .15) - .006) * ss(.3, .5, t)
                    col = over(col, "#ffffff", np.maximum(vein, cross * .7) * .9)
                    for du, dv, rr in ((mid[0] * 1.45, mid[1] * 1.6, .13), (mid[0] * 1.6, mid[1] * 1.05, .07)):
                        d = np.hypot(u - du, v - dv) - rr
                        col = over(col, "#fff6b0", q.aa(d))
                        col = over(col, "#ff5fb0", q.aa(np.abs(d) - .022))
                        col = over(col, "#ffffff", q.aa(np.hypot(u - du + rr * .3, v - dv - rr * .3) - rr * .25))
                    col = over(col, "#6a48c8", q.aa(dist - .045))
                    dots = q.aa(np.hypot((ang * 16 % 1) - .5, (dist - .095) * 9) - .22)
                    col = over(col, "#ffffff", dots * (t > .4))
                    q.shade, q.gloss = .15, .5
                    return np.clip(col, 0, 1), vein * .008
                slab(c, "UpperTorso", [tuple(p) for p in dense], stem + (s * .03, 0, 0), U, UP, .025, wing, centre=mid, scale=1.2, bump=.2)
        c.ball("UpperTorso", stem + (0, -.04, 0), (.11, .09, .16), gem("#b79cff"), 10, 8)
    with piece(c, "wand"), rigid(c, "RightHand"):
        g = np.array(c.grip(-1)) + (0, 0, .08)
        D = unit(np.array((-.45, -.25, 1.0)))
        c.tube("RightHand", [g - D * .2, g + D * .55], .028, wrap("#3f8a4a", .06), 8)
        p = g + D * .72
        slab(c, "RightHand", star_points(.21, .1), p, (1, 0, 0), (0, 0, 1), .08, gold("#ffd24a"), bulge=.03)
        c.ball("RightHand", p + (0, -.07, 0), .055, gem("#ff7ac0"), 9, 7)
        for o in ((.24, 0, .12), (-.25, 0, .02), (.1, 0, .3)):
            slab(c, "RightHand", star_points(.055, .016, 4), p + o, (1, 0, 0), (0, 0, 1), .02, gem("#fff6b0", 1.5), share="pspark")
    return c


# ==================================================================== dragon ember
def dragon_ember(dressed):
    tone, blush = "#c6462e", "#8a1c22"
    c = Fig("dragon-ember", dressed, tone, blush, 200)
    cream, crimson, deep = "#f2c46a", "#c6462e", "#6e1a22"
    keys = [(-.45, .5, .36, .42, 2.6), (-.15, .54, .4, .44, 2.5), (.35, .48, .36, .36, 2.4), (.85, .68, .46, .42, 2.6), (1.2, .78, .44, .46, 2.7),
            (1.46, .56, .36, .4, 2.4), (1.62, .28, .28, .3, 2)]
    c.set_torso(keys, .35, 1.62, .16)
    c.set_limb("Arm", (.78, 0, 1.24), .34, .62, 1.18, .15)
    c.set_limb("Leg", (.32, 0, -.25), .06, .68, 1.34, .14)
    ak = [(-.14, .1, .11), (0, .22, .23), (.2, .23, .24), (.62, .15, .16), (.8, .18, .19), (1.18, .11, .12), (1.3, .11, .12)]
    lk = [(-.2, .26, .29), (.15, .29, .32), (.68, .18, .19), (.92, .19, .21), (1.34, .12, .13), (1.48, .12, .13)]
    hz = 2.28

    def bellyP(q, col, h):
        x, z = q.P[..., 0], q.P[..., 2]
        w = .3 + .1 * ss(.3, 1.2, z)
        m = q.aa(np.abs(x) - w) * (q.P[..., 1] < 0)
        t = ((z + .25 * x * x) / .17) % 1
        plate_ = q.flat(cream) * (.68 + .42 * np.sqrt(t))[..., None]
        col = over(col, plate_, m)
        return col, h * (1 - m) + m * t * .028

    skinp = scales(crimson, "#ff8a4a", deep, .12, belly=bellyP)
    armskin = scales(crimson, "#ff8a4a", deep, .1)

    def muzzle(q):
        col, h = scales(crimson, "#ff8a4a", deep, .085)(q)
        x, y, z = q.P[..., 0], q.P[..., 1], q.P[..., 2]
        under = ss(.02, -.03, z - (hz - .3 + .1 * np.clip((y + .5) * 1.6, 0, 1) + .03 * np.abs(x)))
        jaw = q.flat(cream) * (.85 + .25 * q.noise(.06, .06, 3))[..., None]
        col = over(col, jaw, under)
        line = z - (hz - .3 + .1 * np.clip((y + .5) * 1.6, 0, 1) + .03 * np.abs(x))
        col = over(col, "#3a0a10", q.aa(np.abs(line) - .014) * (y < -.4))
        for i, xx in enumerate((-.2, -.12, .12, .2)):
            zt = hz - .3 + .1 * np.clip((y + .5) * 1.6, 0, 1) + .03 * np.abs(x)
            d = np.abs(x - xx) - .034 * np.clip(1 - (zt - z) / .09, 0, 1)
            col = over(col, "#fff8e8", q.aa(d) * ((z < zt) & (z > zt - .09)) * (y < -.6))
        for s in (-1, 1):
            d = np.hypot((x - s * .11) * 1.0, (z - (hz - .1)) * 1.7) - .05
            col = over(col, "#ff9a52", q.aa(d - .025) * (y < -.8) * .8)
            col = over(col, "#2a060c", q.aa(d) * (y < -.8))
        ridge = np.exp(-(x / .07) ** 2) * (z > hz - .12)
        col = over(col, "#ffa45a", ridge * .35)
        return col, h

    def draw(f):
        for s in (1, -1):
            f.glow(s * .29, .1, .22, .17, "#4a0a14", .7)
            f.eye(s, .29, .09, .165, .15, "#ffb01a", (-s * .012, -.008), .3, .08, .28, .7, .03, "#c6462e", .1, .42, "#fff0a0", False)
            f.ink("#180810", f.aa(f.ell(s * .29 - s * .012, .082, .024, .1)) * f.aa(f.ell(s * .29, .08, .1, .1)))
            f.ink("#ffffff", f.aa(np.hypot(f.x - s * .29 + .04, f.z - .13) - .022))
            f.stroke([(s * .09, .2), (s * .27, .33), (s * .5, .32)], [.04, .06, .014], "#5a0e16")
            f.stroke([(s * .11, .235), (s * .27, .36), (s * .46, .36)], [.01, .022, .004], "#ff8a4a")

    # scale pattern sits under the painted eyes
    def headpaint(q):
        col, h = scales(crimson, "#ff8a4a", deep, .11)(q)
        f = Face(q, col, hz)
        draw(f)
        under = ss(-.36, -.46, f.z)
        f.col = over(f.col, cream, under * f.mask * .9)
        return f.col, h

    c.h = (hz, .6, .52, .56, .62, 2.3, 2.4, .9)
    zs = hz - .62 * np.cos(math.pi * np.clip(np.arange(23) / 22, .02, .98))
    loft(c, "Head", [c.head_ring(z, ring_angles(32)) for z in zs], headpaint, scale=1.7, bump=.5)
    c.tube("Head", [(0, .06, 1.45 + .5 * i / 4) for i in range(5)], .24, skinp, 16)
    snout = []
    for y, w, ht, zc in ((-.3, .4, .27, -.2), (-.55, .36, .23, -.23), (-.76, .3, .2, -.235), (-.93, .265, .185, -.21), (-1.06, .23, .16, -.2),
                         (-1.13, .14, .1, -.2), (-1.15, .03, .02, -.2)):
        a = ring_angles(22)
        ca, sa = np.cos(a), np.sin(a)
        snout.append(np.stack([w * np.sign(ca) * np.abs(ca) ** .8, np.full(22, y), hz + zc + ht * np.sign(sa) * np.abs(sa) ** .85], 1))
    loft(c, "Head", snout, muzzle, scale=1.8, bump=.6)
    for s in (1, -1):
        c.ball("Head", (s * .12, -1.02, hz - .065), (.075, .085, .055), scales(crimson, "#ff8a4a", deep, .07), 10, 7, share="nostril")
        for k, (y, z, ln) in enumerate(((.02, .16, .34), (.1, -.04, .4), (.08, -.24, .3))):
            curve(c, "Head", [(s * .52, y, hz + z), (s * .72, y + .1, hz + z + .02), (s * (.82 + ln * .25), y + .26, hz + z + .1)], [.13, .07, .004],
                  scales("#d9603a", "#ffc46a", deep, .09), 8, 9, flat=.3, up=(0, 1, 0), share=f"frill{k}")
    if not dressed:
        c.on("body")
        u = "#2b2430"

        def tp(q):
            col, h = skinp(q)
            m = q.aa(q.P[..., 2] - .12)
            return over(col, weave(q, u, .04), m), h * (1 - m)
        c.torso(-.5, 1.62, 0, tp, 16, 24, rim=(False, False))
        c.limb("Arm", -.14, 1.3, ak, armskin, rings=13, segs=14, rim=(False, False))

        def lp(q):
            col, h = armskin(q)
            m = q.aa(q.Y - .62)
            return over(col, weave(q, u, .04), m), h * (1 - m)
        c.limb("Leg", -.2, 1.48, lk, lp, rings=12, segs=14, rim=(False, False))
        c.hands(.21, armskin, share="dhand")
        dragon_feet(c, armskin)
        return c

    c.torso(-.3, 1.6, 0, skinp, 16, 32, rim=(False, False), scale=.9)
    c.limb("Arm", -.1, 1.22, ak, armskin, rings=14, segs=16, rim=(False, False))
    c.hands(.21, armskin, share="dhand")
    dragon_feet(c, armskin)
    for s in (1, -1):
        o, axis, _, end, _ = c.limbs[side_name(s) + "Arm"]
        for i in range(4):
            p = o + axis * (end + .42) + V((-s * .05, (i - 1.5) * .105, 0))
            curve(c, side_name(s) + "Hand", [p, p + V((-s * .03, 0, -.08)), p + V((-s * .09, 0, -.12))], [.032, .024, .002], ridged("#3a2a30", "#fff0c8", .04),
                  6, 7, share="claw")

    armor, trim = "#4a4660", "#d9a93c"
    gx, gz = 0.0, 1.02

    def glowing(q, col, h):
        x, z = q.P[..., 0], q.P[..., 2]
        fr = (q.P[..., 1] < 0)
        d = np.hypot(x - gx, z - gz)
        ang = np.arctan2(z - gz, x - gx)
        for k in range(8):
            a = -math.pi + k * TAU / 8 + .2
            da = np.angle(np.exp(1j * (ang - a - .12 * np.sin(d * 22))))
            vein = q.aa(np.abs(da) * d - .012 * np.clip(1 - d / .65, 0, 1)) * (d < .65) * fr
            col = over(col, "#ffb03a", vein)
        col = over(col, "#ff7a1a", np.exp(-((d - .14) / .12) ** 2) * fr * .75)
        col = over(col, "#ffe08a", np.exp(-((d - .1) / .05) ** 2) * fr * .8)
        return col, h

    with piece(c, "breastplate"):
        c.torso(.66, 1.45, .07, plate(armor, trim, seed=5, dents=2, edge=.085, rivet=.19, extra=glowing), 12, 36, bump=1, scale=1.3,
                flare=lambda t: .05 * math.sin(math.pi * t))
        for i, z in enumerate((.42, .2)):
            c.torso(z, z + .3, .06 - .004 * i, plate("#3f3b54", trim, seed=8 + i, dents=1, edge=.045, rivet=.2), 5, 34, bump=1,
                    flare=lambda t: .05 * (1 - t))
        front = c.front(0, gz)
        c.ball("UpperTorso", (0, front[1] - .02, gz), (.2, .07, .22), gold(), 8, 9)
        c.ball("UpperTorso", (0, front[1] - .09, gz), (.12, .09, .145), gem("#ff8a14", 1.6), 8, 9)
        for k in range(6):
            a = TAU * k / 6 + math.pi / 6
            p = np.array((.19 * math.cos(a), front[1] - .05, gz + .21 * math.sin(a)))
            c.ball("UpperTorso", p, .035, gold("#ffd060"), 8, 5, share="gemstud")
    with piece(c, "pauldrons"):
        for s in (1, -1):
            d = unit(np.array((s * .66, 0, .75)))
            e1 = unit(np.cross((0, 1, 0), d))
            e2 = np.cross(d, e1)
            for i, (k, rr_) in enumerate(((0, .42), (.17, .34), (.32, .28))):
                o = arm_at(c, s, k, (s * .08, 0, .05))
                rows = [o + (e1 * np.cos(ring_angles(18))[:, None] + e2 * np.sin(ring_angles(18))[:, None]) * rr_ * rr + d * rr_ * .8 * math.sin(ph)
                        for ph, rr in ((-.05, .9), (-.02, 1.0), (.3, .98), (.65, .83), (1.0, .57), (1.3, .28), (1.55, .03))]
                loft(c, side_name(s) + "UpperArm", rows, plate(armor, trim, seed=30 + i + (s > 0) * 4, dents=1, edge=.06, rivet=.15), scale=1.2)
            top = arm_at(c, s, 0, (s * .08, 0, .05)) + d * .3
            for k, (off_, ln) in enumerate(((-.17, .28), (0, .46), (.17, .3))):
                p = top + np.array((0, off_, 0))
                curve(c, side_name(s) + "UpperArm", [p - d * .04, p + d * ln * .6 + (s * .02, 0, 0), p + d * ln + (s * .1, off_ * .3, .04)], [.075, .045, .003],
                      ridged("#5a2a28", "#ffe4a8", .07), 8, 8, share="spike")
    with piece(c, "vambraces"):
        for s in (1, -1):
            band(c, "Arm", s, .74, .42, [(.74, .2, .21), (1.18, .12, .13)], plate(armor, trim, seed=40 + s, dents=1, edge=.055, rivet=.11), .035, 18, 8)
    with piece(c, "bottom"):
        cloth_ = leather("#3a2630", 6, edge=0, crease=1.5)
        c.trousers(.16, lk, 1.02, cloth_, cloth_, rings=13, segs=16, piece="bottom")
    with piece(c, "greaves"):
        for s in (1, -1):
            band(c, "Leg", s, .8, .48, [(.8, .23, .25), (1.3, .15, .17)], plate(armor, trim, seed=50 + s, dents=2, edge=.055, rivet=.13), .03, 18, 8)
            c.ball(side_name(s) + "LowerLeg", leg_at(c, s, .7, (0, -.2, 0)), (.16, .13, .17), plate(armor, trim, seed=52, edge=.035, rivet=0, dents=0), 14, 9)
            c.ball(side_name(s) + "LowerLeg", leg_at(c, s, .7, (0, -.32, 0)), .045, gem("#ff9a1a"), 8, 6)
    with piece(c, "belt"):
        belt(c, .06, .22, "#2a1a20", trim, .09, .15)
        c.ball("LowerTorso", (0, -.52, .06), .065, gem("#ff8a14", 1.4), 10, 7)
    with piece(c, "tasset"), skirt_rig(c, -.2, -.85, most=.8):
        def loin(q):
            col, h = fabric_("#8a1c22", 9, 1.0, hem=.13, hem_color=trim, hem_ink="#4a0c14")(q)
            x, z = q.P[..., 0], q.P[..., 2]
            d = np.abs(x) * 1.3 + np.abs(z + .48)
            col = over(col, metal_ramp(q, trim), q.aa(np.abs(d - .2) - .022))
            col = over(col, "#ff9a2a", q.aa(d - .09))
            return col, h
        sheet(c, "LowerTorso", [(-1.02, .6, .66, .28), (-.5, .62, .6, .33), (.04, .56, .52, .4)], loin, -math.pi / 2, .04, 14, 12, scale=1.4)
        for s in (1, -1):
            for i, (z, ln) in enumerate(((.02, .36), (-.2, .36))):
                o = np.array((s * (.6 + .06 * i), 0, z))
                slab(c, "LowerTorso", [(-.25, 0), (.25, 0), (.23, -ln * .7), (0, -ln), (-.23, -ln * .7)], o, (0, s, 0), (-s * .3, 0, 1), .05,
                     plate(armor, trim, seed=60, edge=0, rivet=0, dents=1), bulge=.06, centre=(0, -ln * .5), share="tas")
                c.ball("LowerTorso", o + (s * .15, 0, -.07), .04, gold(), 8, 5, share="tasstud")

    with piece(c, "tail"), skirt_rig(c, -.4, -1.4, most=.0):
        ctrl = [(0, .3, -.15), (.0, .85, -.45), (.12, 1.25, -1.05), (.5, 1.4, -1.45), (1.0, 1.25, -1.48), (1.35, .95, -1.18), (1.45, .75, -.78)]
        path = smooth_path(ctrl, 30)
        rad = np.interp(np.linspace(0, 1, 30), [0, .25, .55, .8, 1], [.3, .25, .17, .1, .03])
        c.tube("LowerTorso", path, rad, scales(crimson, "#ff8a4a", deep, .11, belly=lambda q, col, h: (
            over(col, q.flat(cream) * (.7 + .4 * np.sqrt((q.Y / .13) % 1))[..., None], ss(.2, .7, -q.N[..., 2])), h)), 16, bump=1)
        for i in range(2, 27, 2):
            d = unit(path[i + 1] - path[i - 1])
            up = unit(UP - d * (UP @ d))
            p = path[i] + up * rad[i] * .82
            curve(c, "LowerTorso", [p, p + up * rad[i] * .65 - d * .02, p + up * rad[i] * .95 + d * .1], [rad[i] * .34, rad[i] * .18, .003],
                  ridged("#7a2a22", "#ffd88a", .05), 7, 6, share="tailspike")
        end, d = path[-1], unit(path[-1] - path[-3])
        side = unit(np.cross(d, (0, 1, 0)))
        slab(c, "LowerTorso", [(0, -.05), (.15, .08), (.24, .02), (.16, .28), (0, .52), (-.16, .28), (-.24, .02), (-.15, .08)], end - d * .05, side, d,
             .06, ridged("#a83024", "#ffc45a", .09), bulge=.03, centre=(0, .18))

    with piece(c, "cape"), skirt_rig(c, -.3, -1.2, most=.25):
        def capep(q):
            col, h = fabric_("#7a1626", 15, 1.3, hem=.18, hem_color=trim, hem_ink="#4a0c14")(q)
            lin = weave(q, "#e0742a", .03)
            col = over(col, lin, (q.u > .5) * 1.0)
            x, z = q.P[..., 0], q.P[..., 2]
            d = np.hypot(x, (z - .25) * .9) - .34
            out = (q.u < .5) * 1.0
            col = over(col, metal_ramp(q, trim), q.aa(np.abs(d) - .03) * out)
            fl = np.abs(x) - .2 * np.clip((.55 - z) / .55, 0, 1) ** .6 * (1 + .3 * np.sin(z * 17))
            col = over(col, "#ffb02a", q.aa(fl) * ((z > .02) & (z < .55)) * out)
            tear = q.noise(.05, .05, 8, 2)
            col = col * (1 - .25 * (tear > .7) * (z < -.8))[..., None]
            return col, h
        sheet(c, "UpperTorso", [(-1.45, .95, .86, 1.0), (-.7, .82, .72, .95), (.1, .66, .58, .9), (.8, .72, .53, .95), (1.3, .72, .54, 1.05),
                                (1.54, .5, .46, 1.3)], capep, th=.04, segs=28, rings=20, wave=.08, folds=10)
        for s in (1, -1):
            p = (s * .4, -.36, 1.45)
            c.ball("UpperTorso", p, (.1, .055, .1), gold(), 12, 8)
            curve(c, "UpperTorso", [p, (s * .52, -.18, 1.6), (s * .5, .16, 1.62)], [.045, .04, .035], gold(), 8, 10)
        c.tube("UpperTorso", [(.3 * math.sin(a), -.3 * math.cos(a) + .04, 1.6) for a in np.linspace(0, TAU, 20, endpoint=False)], .075,
               plate(armor, trim, seed=70, edge=.0, rivet=0, dents=0), 9, closed=True)

    with piece(c, "horns"), rigid(c, "Head"):
        horn = ridged("#4a2226", "#ffe8b0", .09)
        for s in (1, -1):
            curve(c, "Head", [(s * .34, -.06, hz + .46), (s * .56, .12, hz + .82), (s * .7, .48, hz + .98), (s * .74, .86, hz + .94),
                              (s * .78, 1.08, hz + 1.12)], [.18, .15, .11, .07, .006], horn, 12, 20, share="bighorn")
            curve(c, "Head", [(s * .5, .12, hz + .28), (s * .74, .36, hz + .36), (s * .86, .64, hz + .28)], [.1, .065, .004], horn, 8, 10, share="horn2")
            for k in range(3):
                p, n = c.head_point(s * (.18 + .24 * k), hz + .42 - .015 * k, .0)
                curve(c, "Head", [p - n * .02, p + n * .08 + (0, 0, .04), p + n * .1 + (0, .04, .11)], [.055, .033, .002], horn, 7, 7, share="brow")
        for i, (y, z, k) in enumerate(((-.3, .56, .7), (-.06, .64, 1.0), (.22, .6, 1.1), (.46, .42, .95), (.56, .14, .75), (.54, -.14, .6))):
            p = np.array((0, y, hz + z))
            out = unit(np.array((0, y, z + .02)))
            slab(c, "Head", [(-.13 * k, -.05), (.13 * k, -.05), (.1 * k, .08), (-.02, .3 * k), (-.04, .1)], p, unit(np.cross(out, (1, 0, 0))), out,
                 .05, ridged("#b03a22", "#ffc45a", .06), centre=(0, .07), share="crest")
        for s in (1, -1):
            curve(c, "Head", [(s * .11, -.98, hz - .06), (s * .12, -1.0, hz + .04), (s * .13, -.95, hz + .1)], [.04, .025, .002], horn, 7, 6, share="nhorn")
    return c


def dragon_feet(c, skinp):
    """Three thick toes and claws on each foot."""
    for s in (1, -1):
        part = side_name(s) + "Foot"
        x, floor = .41, -1.92
        o = np.array((x * s, 0, floor))
        c.ball(part, o + (0, -.02, .19), (.23, .3, .2), skinp, 14, 9, share="dfoot", bump=.5)
        c.tube(part, [o + (0, .04, .2), leg_at(c, s, 1.3)], [.17, .14], skinp, 10, share="ankle")
        for i in (-1, 0, 1):
            d = unit(np.array((i * .45 + s * .12, -1, 0)))
            p = o + (i * .12, -.12, .12)
            c.tube(part, [p, p + d * .2, p + d * .36 - (0, 0, .02)], [.12, .11, .085], skinp, 9, share="dtoe")
            curve(c, part, [p + d * .38, p + d * .48 + (0, 0, 0), p + d * .55 - (0, 0, .09)], [.06, .04, .003], ridged("#3a2a30", "#fff0c8", .04), 7, 7,
                  share="toeclaw")


GENRE = "Fantasy"
CAST = {"sir-dentworth": sir_dentworth, "elf-willow": elf_willow, "wizard-fizzwick": wizard_fizzwick, "barb-gruna": barb_gruna,
        "count-crimson": count_crimson, "fairy-pip": fairy_pip, "dragon-ember": dragon_ember}
