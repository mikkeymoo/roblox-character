"""Sci-Fi originals. Each function takes dressed=True for the full look, False for the plain body."""
import math

import numpy as np
from fabric import *  # noqa: F403
from figure import Figure, ring_angles
from kit import V, interp, over, rgb, side_name, spow, ss, unit
from wardrobe import *  # noqa: F403

TAU = 2 * math.pi


# -------------------------------------------------------------------- painters
def glow_mark(c, col, d, color, w=.016, halo=.45):
    """Fake emission: a soft coloured spill, a saturated tube and a near-white core. d is distance to the centre line."""
    col = over(col, color, np.exp(-(np.maximum(d - w, 0) / (w * 2.2)) ** 2) * halo)
    col = over(col, color, c.aa(d - w))
    return over(col, rgb(color) * .35 + .65, c.aa(d - w * .42))


def hard(base, gloss=.35, wear=.5, lines=(), plates=(), bolts=(), glows=(), hazard=(), decals=(), edge=True, seed=0, extra=None):
    """Painted hard surface. x is a fraction of the girth (0 = front, .5 = back), y a fraction of the length."""
    def paint(c):
        c.gloss, c.shade = gloss, .85
        W, L = c.W, c.L
        col = c.flat(base) * (1 + (c.noise(.35, .35, seed, 2) - .5)[..., None] * .14 + c.grain(.018, seed)[..., None])
        h = c.zero.copy()
        near = np.full(h.shape, 9.0)
        for fx, fy, fw, fh, color, lift in plates:
            d = c.box(fx * W, fy * L, fw * W, fh * L, min(.04, fw * W * .25, fh * L * .25))
            h = h + lift * ss(.014, -.014, d) - .012 * np.exp(-(d / .012) ** 2)
            if color:
                col = over(col, color, c.aa(d))
            col = col * (1 - .45 * np.exp(-((d - .006) / .008) ** 2))[..., None]
            col = over(col, rgb(color or base) * 1.45 + .08, np.exp(-((d + .016) / .006) ** 2) * .55)
            near = np.minimum(near, np.abs(d))
        for x0, y0, x1, y1 in lines:
            d, _ = c.seg(x0 * W, y0 * L, x1 * W, y1 * L)
            h = h - .014 * np.exp(-(d / .01) ** 2)
            col = col * (1 - .55 * np.exp(-(d / .008) ** 2))[..., None]
            col = over(col, rgb(base) * 1.4 + .08, np.exp(-((d - .017) / .006) ** 2) * .5)
            near = np.minimum(near, d)
        for x0, x1, y0, y1 in hazard:
            d = np.maximum(np.maximum(y0 * L - c.Y, c.Y - y1 * L), np.abs(c.dx((x0 + x1) / 2 * W)) - (x1 - x0) / 2 * W)
            stripe = ((c.X + c.Y) % .17) < .085
            col = over(col, np.where(stripe[..., None], rgb("#ffc21c"), rgb("#1c1a22")), c.aa(d))
            h = h + .012 * ss(.008, -.008, d)
            near = np.minimum(near, np.abs(d))
        if edge:
            near = np.minimum(near, np.minimum(c.Y, L - c.Y) + .004)
        if wear:
            chip = np.clip((c.noise(.05, .04, seed + 3, 2) - .56) * 6, 0, 1) * np.exp(-(near / .035) ** 2)
            scr = (np.abs(c.noise(.18, .015, seed + 8) - .5) < .025) * (c.noise(.22, .22, seed + 9) > .68)
            col = over(col, rgb(base) * .5 + .5, np.clip(chip + scr * .7, 0, 1) * wear)
            col = col * (1 - np.clip(c.noise(.22, .3, seed + 12, 3) - .55, 0, 1)[..., None] * wear * .9)
        for fx, fy in bolts:
            d = np.hypot(c.dx(fx * W), c.Y - fy * L) - .024
            col = col * (1 - .4 * np.exp(-(np.maximum(d, 0) / .01) ** 2) * (d > 0))[..., None]
            col = over(col, rgb(base) * .45 + .45, c.aa(d))
            col = over(col, "#1c1a22", c.aa(np.abs(c.Y - fy * L) - .004) * c.aa(d + .008))
            h = h + .014 * ss(.01, -.01, d)
        for x0, y0, x1, y1, color, w in glows:
            d, _ = c.seg(x0 * W, y0 * L, x1 * W, y1 * L)
            h = h - .008 * np.exp(-(d / (w * 1.6)) ** 2)
            col = over(col, "#15131c", c.aa(d - w * 1.7) * .85)
            col = glow_mark(c, col, d, color, w)
        for img, fx, fy, w in decals:
            q, a = c.stamp(img, fx * W, fy * L, w)
            col = over(col, q, a)
        if extra:
            col, h = extra(c, col, h)
        return col, h
    return paint


def lamp(color):
    def paint(c):
        c.gloss, c.shade = .5, .3
        k = np.clip(-c.N[..., 1] * .6 + c.N[..., 2] * .4, 0, 1)
        return over(c.flat(color), "#ffffff", k ** 3 * .75), c.zero
    return paint


def bitmap(x, z, rows, px):
    """Mask of a tiny pixel drawing centred on (0, 0), with a gap between pixels."""
    h, w = len(rows), len(rows[0])
    g = np.array([[ch == "#" for ch in r] for r in rows])
    i, j = np.floor(h / 2 - z / px).astype(int), np.floor(x / px + w / 2).astype(int)
    ok = (i >= 0) & (i < h) & (j >= 0) & (j < w)
    cell = (np.abs((x / px + w / 2) % 1 - .5) < .42) & (np.abs((h / 2 - z / px) % 1 - .5) < .42)
    return (g[np.clip(i, 0, h - 1), np.clip(j, 0, w - 1)] & ok & cell) * 1.0


def patch_art(kind, ring, fill):
    im, d = art()
    d.ellipse((20, 20, 680, 680), fill=ring)
    d.ellipse((80, 80, 620, 620), fill=fill)
    if kind == "planet":
        d.ellipse((230, 230, 470, 470), fill="#ff8a3d")
        d.arc((130, 270, 570, 430), -20, 200, fill="#ffffff", width=30)
    elif kind == "rocket":
        d.polygon([(350, 130), (430, 270), (430, 450), (270, 450), (270, 270)], fill="#ffffff")
        d.polygon([(270, 360), (190, 500), (270, 470)], fill="#ff5a4d")
        d.polygon([(430, 360), (510, 500), (430, 470)], fill="#ff5a4d")
        d.ellipse((310, 260, 390, 340), fill="#2a7fff")
        d.polygon([(300, 460), (350, 580), (400, 460)], fill="#ffc21c")
    else:
        pts = [(350 + r * math.sin(k * math.pi / 5), 350 - r * math.cos(k * math.pi / 5)) for k in range(10) for r in [(210, 90)[k % 2]]]
        d.polygon(pts, fill="#ffd93b")
    return im


# -------------------------------------------------------------------- meshes
def rot(x=0.0, y=0.0, z=0.0):
    cx, sx, cy, sy, cz, sz = math.cos(x), math.sin(x), math.cos(y), math.sin(y), math.cos(z), math.sin(z)
    Rx = np.array(((1, 0, 0), (0, cx, -sx), (0, sx, cx)))
    Ry = np.array(((cy, 0, sy), (0, 1, 0), (-sy, 0, cy)))
    Rz = np.array(((cz, -sz, 0), (sz, cz, 0), (0, 0, 1)))
    return Rz @ Ry @ Rx


def slab(c, part, center, size, paint, r=None, bevel=None, R=None, taper=1.0, k=3, **kw):
    """A bevelled box. Front face sits at texture x = 0. taper scales the top face."""
    w, d, h = (s / 2 for s in size)
    r = min(w, d) * .35 if r is None else min(r, w * .98, d * .98)
    b = min(w, d, h) * .28 if bevel is None else bevel

    def ring(inset, z, s):
        ww, dd = max(w * s - inset, .004), max(d * s - inset, .004)
        rr = max(min(r - inset * .5, ww * .98, dd * .98), .002)  # a full radius merges corner points and opens the cap
        pts = [(0, dd)]
        for cx, cy, a0 in ((-1, 1, .5), (-1, -1, 1.0), (1, -1, 1.5), (1, 1, 0.0)):
            if cx == 1 and cy == -1:
                pts.append((0, -dd))
            for i in range(k):
                a = (a0 + .5 * i / (k - 1)) * math.pi
                pts.append((cx * (ww - rr) + rr * math.cos(a), cy * (dd - rr) + rr * math.sin(a)))
        return np.array([(x, y, z) for x, y in pts])

    top = min(w, d) * taper
    prof = [(top * 0 + min(w, d) * .7, -h, 1), (b, -h, 1), (0, -h + b, 1), (0, 0, (1 + taper) / 2), (0, h - b, taper), (b, h, taper),
            (top * .5, h + .002, taper), (top * .85, h + .004, taper)]
    P = np.stack([ring(*p) for p in prof])
    if R is not None:
        P = P @ np.array(R).T
    return c.surf(part, P + np.array(center), paint, **{"kind": "solid", "bump": 0, **kw})


def shell(c, part, ring, zs, az, paint, off, thick, segs=18, flare=None, **kw):
    """A curved plate with real thickness. ring(z, angles, offset) gives points; az = (from, to) with 0 = front."""
    P = []
    for i, z in enumerate(zs):
        t = i / (len(zs) - 1)
        a0, a1 = az(t) if callable(az) else az
        a = -math.pi / 2 + np.linspace(a0, a1, segs)
        o = off + (flare(t) if flare else 0)
        P.append(np.concatenate([ring(z, a, o), ring(z, a, o - thick)[::-1]]))
    return c.surf(part, P, paint, cap="strip", **{"kind": "solid", "bump": 0, **kw})


def torso_at(c):
    def ring(z, a, off):
        rx, rf, rb, n = interp(c.tkeys, z)
        cs, sn = np.cos(a), np.sin(a)
        return np.stack([(rx + off) * spow(cs, 2 / n), np.where(sn < 0, rf + off, rb + off) * spow(sn, 2 / n), np.full(len(a), z)], 1)
    return ring


def head_at(c, floor_z=None):
    """floor_z keeps the radius of that height for everything below, so curtains hang instead of hugging the chin."""
    def ring(z, a, off):
        p = c.head_ring(z if floor_z is None else max(z, floor_z), a, off)
        p[:, 2] = z
        return p
    return ring


def band(c, part, z0, z1, off, paint, thick=.05, az=(-math.pi, math.pi), rings=3, segs=22, **kw):
    return shell(c, part, torso_at(c), np.linspace(z0, z1, rings), az, paint, off, thick, segs, **kw)


def torus(c, part, center, rx, ry, r, paint, n=24, R=None, segs=8, **kw):
    a = np.linspace(0, TAU, n, endpoint=False)
    pts = np.stack([rx * np.cos(a), ry * np.sin(a), np.zeros(n)], 1)
    if R is not None:
        pts = pts @ np.array(R).T
    return c.tube(part, pts + np.array(center), r, paint, segs, closed=True, **kw)


def ribbed(c, part, path, radius, paint, n=26, depth=.3, segs=8, **kw):
    path = np.array(path, float)
    t = np.linspace(0, 1, len(path))
    q = np.linspace(0, 1, n)
    # Catmull-Rom style smoothing keeps hoses from kinking at their control points
    m = np.gradient(path, axis=0)
    i = np.clip((q * (len(path) - 1)).astype(int), 0, len(path) - 2)
    u = (q - t[i]) * (len(path) - 1)
    u = u[:, None]
    pts = ((2 * u ** 3 - 3 * u * u + 1) * path[i] + (u ** 3 - 2 * u * u + u) * m[i] + (-2 * u ** 3 + 3 * u * u) * path[i + 1]
           + (u ** 3 - u * u) * m[i + 1])
    rad = radius * (1 - depth * (np.arange(n) % 2))
    c.tube(part, pts, rad, paint, segs, **kw)


def limb_point(c, s, kind, x):
    o, d, *_ = c.limbs[side_name(s) + kind]
    return np.array(o + d * x)


def hand(c, s, r, paint, curl=.35, share="hand"):
    o, d, _, end, _ = c.limbs[side_name(s) + "Arm"]
    part = side_name(s) + "Hand"
    p0 = o + d * (end + r * .8)
    X = V((0, 1, 0)).cross(d)
    inward = X if s > 0 else -X
    R = np.array((X, V((0, 1, 0)), d)).T
    c.ball(part, p0, (r * .56, r * .98, r), paint, 10, 6, R, 2.6, share=share + "palm")
    for i in range(4):
        y = (i - 1.5) * r * .5
        ln = r * (1.02, 1.16, 1.1, .85)[i]
        p = p0 + d * r * .62 + V((0, y, 0))
        c.tube(part, [p, p + d * ln * .5 + inward * ln * curl * .15, p + d * ln * 1.02 + inward * ln * curl * .9], [r * .27, r * .28, r * .14], paint, 6,
               share=share + "finger")
    t = p0 - V((0, r * .62, 0)) - d * r * .25
    c.tube(part, [t, t + V((0, -r * .45, 0)) + d * r * .5, t + V((0, -r * .5, 0)) + d * r * 1.0 + inward * r * .2], [r * .31, r * .3, r * .14], paint, 6,
           share=share + "thumb")


def scalp(c, color, stripe=None, front=.55, back=-.3, off=.025, piece="hair", cuts=True):
    c.on(piece)
    cz, rz = c.h[0], c.h[4]
    a = ring_angles(24)
    down = .5 - .5 * np.sin(a)  # 0 at the back, 1 at the front
    P = []
    for q in (0, .2, .42, .64, .84, .97):
        lo = np.where(down > .5, .15 + (front - .15) * np.clip((down - .5) * 2.6, 0, 1), back + (.15 - back) * down * 2)
        z = cz + rz * (lo + (.97 - lo) * q)
        P.append(np.stack([c.head_ring(zz, np.array([aa]), off)[0] for zz, aa in zip(z, a)]))
    top = P[-1].mean(0)
    P += [top + (P[-1] - top) * k + (0, 0, dz) for k, dz in ((.7, .025), (.35, .04), (.05, .045))]

    def paint(q):
        col = weave(q, color, .14) * (.75 + .5 * q.noise(.012, .03, 4))[..., None]
        if stripe and cuts:
            for dz in (.02, .16):
                d = np.abs(q.P[..., 2] - cz - dz - .1 * q.P[..., 1])
                col = over(col, stripe, q.aa(d - .014) * (np.abs(q.N[..., 0]) > .55))
        return col, q.zero
    c.surf("Head", P, paint, kind="solid")
    c.on("body")


def locks(c, paint, roots, piece="hair", flat=.45, sag=.8, seed=0):
    """roots: (azimuth, height fraction, direction, length, width)."""
    c.on(piece)
    cz, rz = c.h[0], c.h[4]
    r = np.random.default_rng(seed)
    for az, hf, way, ln, w in roots:
        p, n = c.head_point(az, cz + rz * hf, .02)
        way = np.array(way, float) + r.normal(0, .08, 3)
        c.clump(p, way, ln * r.uniform(.9, 1.12), w * r.uniform(.9, 1.15), sag, flat, piece, paint, n=6, up=n, segs=6)
    c.on("body")


def tech_leg(base, seam_col, glow=None, knee=.45, seed=0, stack=1.0):
    def paint(c):
        L, W = c.L, c.W
        h = drape(c, 14, .5, .45, .05, .022, .0, .3, seed=seed) + drape(c, 16, .3, .45, .05, .026, knee - .1, knee + .16, seed=seed + 1)
        h += drape(c, 14, 1.1, .7, .06, .018, .3, .8, jitter=.3, seed=seed + 2) + stacks(c, L * .86, L * .065, .038 * stack, 5, .05, seed)
        col = weave(c, base, .06, seed)
        o = c.side
        for x in (o * W * .25, -o * W * .25, W / 2):
            h = seam(c, h, x, 0, x, L)
            col, h = stitch(c, col, h, x + .035, 0, x + .035, L, seam_col)
        d = c.box(0, L * knee, W * .28, L * .14, .05)
        h = panel(c, h, d, .022)
        col = over(col, rgb(base) * .65, c.aa(d))
        for k in range(5):
            col, h = stitch(c, col, h, -W * .13, L * (knee - .05 + .025 * k), W * .13, L * (knee - .05 + .025 * k), seam_col)
        if glow:
            d, _ = c.seg(o * W * .25 - .05, L * .06, o * W * .25 - .05, L * (knee - .1))
            col = glow_mark(c, col, d, glow, .012)
        return col, h
    return paint


def thigh_strap(c, s, x, r, color, buckle="#cfd3dc"):
    p = limb_point(c, s, "Leg", x)
    part = side_name(s) + ("UpperLeg" if x < c.limbs[side_name(s) + "Leg"][2] else "LowerLeg")
    torus(c, part, p, r, r * 1.05, .032, hard(color, .1, 0, edge=False), 18, segs=6)
    slab(c, part, p + (0, -r * 1.08, 0), (.11, .05, .1), metal(buckle), bevel=.012, share="buckle")


def boot(c, x, floor, L, W, H, upper, sole, accent, turn=.14, glow=False):
    """Chunky lugged boot built from bevelled blocks."""
    c.on("shoes")
    for s in (1, -1):
        part = side_name(s) + "Foot"
        R = rot(z=turn * s)
        o = np.array((x * s, -L * .14, floor))

        def at(p, o=o, R=R):
            return o + R @ np.array(p, float)

        def tread(q):
            col, h = q.flat(sole) * (1 + q.grain(.04)[..., None]), q.zero.copy()
            g = (np.abs((q.X % .13) - .065) < .028) * (q.Y < q.L * .5)
            col = col * (1 - .4 * g)[..., None]
            return col, h - .012 * g
        slab(c, part, at((0, 0, H * .13)), (W * 1.1, L * 1.04, H * .26), tread, W * .34, R=R)
        slab(c, part, at((0, -L * .03, H * .46)), (W, L * .92, H * .46), hard(upper, .3, .35, lines=[(-.2, 0, -.2, 1), (.2, 0, .2, 1)],
             plates=[(0, .42, .24, .42, accent, .012)], seed=5), W * .36, R=R, taper=.82)
        slab(c, part, at((0, L * .1, H * .9)), (W * .84, L * .6, H * .5), hard(upper, .3, .35, plates=[(0, .5, .3, .5, None, .02)],
             bolts=[(-.25, .5), (.25, .5)], glows=[(-.14, .75, .14, .75, accent, .012)] if glow else (), seed=6), W * .3, R=R, taper=.9)
    c.on("body")


# -------------------------------------------------------------------- shared humanoid frame
SLIM = [(-.4, .4, .28, .3, 2.6), (-.1, .42, .3, .32, 2.6), (.35, .36, .26, .28, 2.6), (.85, .47, .32, .33, 2.7), (1.15, .52, .32, .33, 2.7),
        (1.34, .4, .27, .3, 2.4), (1.46, .2, .19, .21, 2)]
AK = [(-.14, .07, .08), (0, .14, .15), (.2, .145, .155), (.65, .115, .12), (1.22, .09, .095), (1.4, .09, .095)]
LK = [(-.2, .19, .22), (.2, .2, .22), (.8, .14, .155), (1.6, .1, .115), (1.75, .1, .115)]


def frame(slug, dressed, tone, blush, keys=SLIM, density=235):
    c = Figure(slug, dressed, tone, blush, density)
    c.set_torso(keys, .42, 1.46, .16)
    c.set_limb("Arm", (.54, 0, 1.13), .22, .66, 1.24, .14)
    c.set_limb("Leg", (.23, 0, -.2), .045, .8, 1.6, .14)
    return c


# ==================================================================== neon-vex
def neon_vex(dressed):
    tone, blush, cyan, pink = "#e8b394", "#e0606a", "#29f0ff", "#ff2fae"
    c = frame("neon-vex", dressed, tone, blush)

    def draw(f):
        for s in (-1, 1):
            f.eye(s, .19, .04, .12, .11, "#22c8e8", (0, -.01), .34, .05, .1, .5, .019, tone)
            f.stroke([(s * .06, .21), (s * .2, .25), (s * .33, .2)], [.018, .024, .007], "#3a1230")
            f.glow(s * .31, -.14, .1, .05, "#e0506a", .4)
        f.stroke([(-.02, -.1), (.02, -.128), (.055, -.11)], [.005, .012, .004], rgb(tone) * .55)
        f.mouth(.03, -.27, .24, -.012, -.085, .5, 0, .035, lip="#b8456a")
        f.ink(cyan, f.aa(np.abs(f.z + .14 + .5 * (f.x - .28)) - .008) * (np.abs(f.x - .3) < .08))
        f.ink(cyan, f.aa(np.hypot(f.x - .22, f.z + .11) - .016))
    c.head(2.04, .53, .5, .5, .57, draw, 2.6, 2.6, .9, neck=(1.34, .15))
    c.ears(2.0, .14)
    c.nose(1.95, (.05, .05, .045))
    if not dressed:
        c.nude(1.5, AK, 1.4, LK, 1.75, (.3, -2.2, .7, .34, .34), hand=.15, unitard=True)
        return c

    black, char, grey = "#24232e", "#353543", "#6c6c80"
    # trousers
    c.trousers(.1, [(-.2, .22, .25), (.2, .25, .28), (.8, .2, .23), (1.25, .23, .26), (1.5, .2, .23), (1.66, .14, .16)], 1.66,
               jeans_hip(char, "#585868", grey, "#111018", seed=4, fly=False), tech_leg(char, "#8a8aa0", pink, .48, 3), rings=20, segs=18)
    c.on("belt")
    for s in (1, -1):
        for x, r in ((.3, .285), (.55, .25)) if s < 0 else ((.42, .272),):
            thigh_strap(c, s, x, r, "#15141c")
        p = limb_point(c, s, "Leg", .5) + (s * .25, -.03, 0)
        slab(c, "LeftUpperLeg" if s > 0 else "RightUpperLeg", p, (.14, .3, .34), hard(black, .1, .2, plates=[(.25 * s, .78, .3, .34, "#44445a", .015)],
             glows=[(.25 * s - .1, .4, .25 * s + .1, .4, cyan, .01)]), bevel=.03)
    c.on("body")
    boot(c, .29, -2.2, .72, .4, .5, "#2b2a36", "#eceef5", pink, glow=True)

    # robot arm (character's left)
    c.on("robot-arm")
    steel = hard("#aeb6c8", .55, .5, lines=[(-.25, 0, -.25, 1), (.25, 0, .25, 1)], plates=[(0, .5, .2, .7, "#5a6074", .014)],
                 bolts=[(-.14, .14), (.14, .14), (-.14, .86), (.14, .86)], glows=[(0, .25, 0, .75, cyan, .016)], seed=9)
    dark = hard("#34343f", .5, .2, edge=False)
    c.limb("Arm", -.02, .5, [(-.02, .16, .17), (.2, .16, .17), (.5, .12, .125)], steel, rings=6, segs=14, sides=(1,), rim=(True, True))
    c.limb("Arm", .48, .84, [(.48, .07, .07), (.84, .07, .07)], dark, rings=5, segs=10, sides=(1,), rim=(True, True))
    c.ball("LeftLowerArm", limb_point(c, 1, "Arm", .66), .12, dark, 12, 8)
    for x in (.6, .72):
        c.ball("LeftLowerArm", limb_point(c, 1, "Arm", x) + (0, -.1, 0), (.028, .045, .028), lamp(pink), 8, 5, share="led")
    c.limb("Arm", .8, 1.22, [(.8, .12, .13), (.92, .17, .18), (1.16, .13, .14), (1.22, .1, .1)], steel, rings=7, segs=14, sides=(1,), rim=(True, True))
    for y in (-.11, .11):
        c.tube("LeftLowerArm", [limb_point(c, 1, "Arm", x) + (k, y, 0) for x, k in ((.4, .06), (.66, .14), (.9, .12))], .022, lamp(cyan), 6, share="wire")
    c.ball("LeftUpperArm", limb_point(c, 1, "Arm", .06) + (.06, 0, .02), (.18, .2, .17), hard("#ff2fae", .5, .4, lines=[(-.5, .5, .5, .5)], seed=2), 14, 9, n=2.8)
    hand(c, 1, .16, hard("#7e879c", .6, .4, edge=False), share="robo")

    # skin that still shows
    c.on("body")
    hand(c, -1, .155, skin(tone, blush), share="skin")
    c.limb("Arm", .95, 1.34, [(.95, .085, .09), (1.34, .085, .09)], skin(tone, blush), rings=7, segs=12, sides=(-1,), rim=(False, False))  # wrist

    c.on("shirt")
    c.torso(.0, 1.44, .02, cloth("#3a3a48", folds=.5, seed=12, rib=0), 10, 24, rim=(False, True))

    c.on("jacket")

    def jacket(q):
        L, W = q.L, q.W
        h = drape(q, 26, .7, .45, .055, .028, .05, .8, seed=5) + stacks(q, L * .12, L * .05, .028, 5, .05, 6)
        col = weave(q, black, .07, 5)
        # the outer face is the left half of the texture: -.5 left front edge, -.25 centre back, 0 right front edge
        for x in (-.415, -.085):
            d = q.box(x * W, L * .34, W * .075, L * .22, .03)
            h = panel(q, h, d, .03)
            col = over(col, "#3a3a4c", q.aa(d))
            col, h = zip_line(q, col, h, "#aab0bd", x * W, .016)
        for pts in (((-.498, .9), (-.47, .9), (-.44, .5), (-.44, .0)), ((-.002, .9), (-.03, .9), (-.06, .5), (-.06, .0)),
                    ((-.44, .19), (-.06, .19)), ((-.34, .9), (-.3, .78), (-.2, .78), (-.16, .9))):
            for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
                d, _ = q.seg(x0 * W, y0 * L, x1 * W, y1 * L)
                col = glow_mark(q, col, d, cyan, .013)
        for fx, fy, wd, text in ((-.25, .52, .7, ["VX", "//07"]), (-.453, .72, .2, ["07"])):
            im, a = q.stamp(words(text, pink, w=600), fx * W, L * fy, wd)
            col = over(col, im, a)
        q.gloss = .1
        return col, h
    c.coat(-.02, 1.36, .085, jacket, 18, 30, gap=lambda t: .24 + .1 * t ** 3, thick=.06, flare=lambda t: .045 * math.exp(-(t / .2) ** 2), bump=1)
    c.limb("Arm", -.12, 1.16, [(-.12, .09, .1), (0, .17, .18), (.3, .17, .18), (.66, .16, .17), (.95, .18, .19), (1.16, .12, .13)],
           sleeve(black, "#41414f", 7, 1.5, .1, stripes=lambda q, col: glow_mark(q, col, np.abs(q.Y - q.L * .27), cyan, .014)), off=.035, rings=18, segs=16,
           sides=(-1,), bump=1.2)
    # high collar
    shell(c, "UpperTorso", lambda z, a, o: np.stack([(.3 + o) * np.cos(a), .02 + (.28 + o) * np.sin(a), z + .12 * np.sin(a)], 1),
          np.linspace(1.32, 1.6, 4), (.6, TAU - .6), hard(black, .15, 0, glows=[(-.5, .86, .5, .86, cyan, .013)], edge=False), .06, .05, 22,
          flare=lambda t: .05 * t)
    c.on("straps")
    strap = hard("#111018", .15, .3, lines=[(-.5, .5, .5, .5)], edge=False)
    tree = c.bvh(("UpperTorso", "LowerTorso"))
    pts = [np.array(c.front(.34 - .68 * t, 1.26 - .92 * t, tree=tree)) + (0, -.035, 0) for t in np.linspace(0, 1, 12)]
    c.tube("UpperTorso", pts, .065, strap, 8, flat=.35, up=(0, -1, 0))
    mid = pts[5]
    slab(c, "UpperTorso", mid + (0, -.03, 0), (.15, .06, .17), metal("#d8dce6"), bevel=.015, R=rot(y=-.75))
    slab(c, "UpperTorso", pts[8] + (0, -.04, 0), (.22, .1, .26), hard("#ff2fae", .3, .3, plates=[(0, .66, .3, .26, "#c01e82", .012)], seed=3), bevel=.025)
    band(c, "LowerTorso", .06, .2, .12, hard("#111018", .2, .3, bolts=[(x / 12, .5) for x in range(-5, 6, 2)]), az=(-math.pi + .02, math.pi - .02), segs=30)
    slab(c, "LowerTorso", (0, -.43, .13), (.2, .08, .17), hard("#c9ced9", .6, .3, plates=[(0, .5, .2, .5, "#29f0ff", .01)]), bevel=.02)
    for x, w in ((.36, .2), (-.32, .24)):
        slab(c, "LowerTorso", (x, -.37, .06), (w, .15, .26), hard(black, .15, .3, plates=[(0, .72, .28, .3, "#41414f", .012)], bolts=[(0, .66)]), bevel=.03)

    # visor
    c.on("visor")
    cz = 2.06

    def led(q):
        q.gloss, q.shade = .25, .3
        x, z = q.P[..., 0], q.P[..., 2] - cz
        col = q.flat("#1a1230") * (1 + .25 * (((q.P[..., 2] % .022) < .009))[..., None])
        col = over(col, "#5a3aa0", ss(.0, .12, z - .5 * x) * .35)
        m = q.zero
        for s in (1, -1):
            m = m + bitmap(x - s * .19, z, ["..##..", ".####.", "##..##", "#....#"], .036) * (q.N[..., 1] < -.2)
        col = glow_mark(q, col, np.where(m > 0, 0, .5), cyan, .02)
        for dz in (.085, -.085):
            col = glow_mark(q, col, np.abs(z - dz), pink, .007)
        return col, q.zero
    shell(c, "Head", head_at(c), np.linspace(cz - .11, cz + .11, 6), (-1.25, 1.25), led, .075, .045, 34, scale=1.8)
    for s in (1, -1):
        p, _ = c.head_point(s * 1.3, cz, .08)
        c.ball("Head", p, (.07, .14, .13), hard("#aeb6c8", .5, .4, glows=[(-.5, .5, .5, .5, cyan, .012)]), 12, 8, n=3)
    c.on("body")

    # undercut: shaved sides, heavy sweep over the top
    scalp(c, "#3a1f52", cyan, .56, -.25)
    lock = strand("#ff2fae", "#38f2ff", "#5a0a66")
    roots = []
    for i, az in enumerate(np.linspace(-.95, .75, 8)):
        roots.append((az, .74 - .03 * (i % 2), (.75, -.34, .36 - .05 * i), .76 + .02 * i, .15))
    for i, az in enumerate(np.linspace(-1.5, 1.3, 7)):
        roots.append((az, .9, (.55, -.25 + .06 * i, .5), .66, .17))
    for az in np.linspace(1.9, 4.4, 7):
        roots.append((az, .84, (.3 * math.sin(az), .75, .22), .56, .16))
    for az in (-.2, .25, .7):
        roots.append((az, .7, (.55, -.45, -.3), .62, .11))
    locks(c, lock, roots, sag=1.0, seed=3)
    return c


# ==================================================================== astro-juno
def astro_juno(dressed):
    tone, blush = "#a0653f", "#c2463a"
    keys = [(-.42, .44, .32, .34, 2.6), (-.1, .5, .38, .38, 2.5), (.35, .46, .35, .36, 2.5), (.85, .56, .39, .4, 2.6), (1.15, .6, .38, .4, 2.7),
            (1.34, .46, .31, .34, 2.4), (1.46, .24, .22, .24, 2)]
    c = frame("astro-juno", dressed, tone, blush, keys)
    c.set_limb("Arm", (.6, 0, 1.1), .3, .64, 1.2, .14)
    c.set_limb("Leg", (.27, 0, -.2), .06, .78, 1.55, .14)

    def draw(f):
        for s in (-1, 1):
            f.eye(s, .2, -.0, .13, .16, "#7a3d18", (0, .005), .1, .0, -.04, .6, .026, tone, .08)
            f.stroke([(s * .08, .22), (s * .21, .28), (s * .35, .22)], [.014, .022, .006], "#24120e")
            f.glow(s * .34, -.17, .11, .07, "#e0484a", .5)
        for x, z in ((-.3, -.11), (-.25, -.13), (.27, -.12), (.32, -.1)):
            f.ink("#5a2c1e", f.aa(np.hypot(f.x - x, f.z - z) - .008) * .7)
        f.mouth(0, -.22, .3, .0, -.15, .42, .5, 0, lip="#a84a46")
    c.head(2.04, .55, .52, .52, .57, draw, 2.5, 2.5, .94, neck=(1.34, .17))
    c.ears(2.0, .13)
    c.nose(1.95, (.07, .06, .055))
    if not dressed:
        c.nude(1.5, AK, 1.35, LK, 1.72, (.33, -2.2, .72, .36, .34), hand=.16, unitard=True)
        return c

    white, orange, blue = "#e9ebf2", "#ff7a1f", "#2257d6"

    def quilt(q, col, h, ys, color):
        for y0, y1 in ys:
            m = (q.Y > y0 * q.L) & (q.Y < y1 * q.L)
            col = over(col, color, m * 1.0)
            for y in (y0, y1):
                h = seam(q, h, -q.W / 2, y * q.L, q.W / 2, y * q.L, .016)
        return col, h

    def suit_leg(q):
        L, W = q.L, q.W
        h = drape(q, 20, .25, .45, .06, .03, .05, .85, seed=3) + stacks(q, L * .5, L * .05, .05, 6, .06, 4) + stacks(q, L * .86, L * .05, .045, 5, .05, 5)
        col = weave(q, white, .03, 1)
        col, h = quilt(q, col, h, ((.6, .66), (.68, .7)), orange)
        for x in (q.side * W * .25, W / 2):
            h = seam(q, h, x, 0, x, L)
            col, h = stitch(q, col, h, x + .035, 0, x + .035, L, "#9aa0b4")
        d = q.box(q.side * W * .2, L * .27, W * .27, L * .2, .04)
        h = panel(q, h, d, .032)
        col = over(col, "#d2d6e2", q.aa(d))
        col, h = stitch(q, col, h, q.side * W * .2 - W * .12, L * .22, q.side * W * .2 + W * .12, L * .22, "#777d92", True)
        col, h = snap(q, col, h, q.side * W * .2, L * .2)
        return col, h

    def suit_hip(q):
        L = q.L
        h = drape(q, 18, .35, .45, .06, .03, .0, .8, seed=6)
        col = weave(q, white, .03, 2)
        col, h = quilt(q, col, h, ((.8, 1.0),), blue)
        h = seam(q, h, 0, 0, 0, L)
        return col, h
    c.trousers(.08, [(-.2, .26, .29), (.25, .3, .33), (.75, .22, .25), (.95, .27, .3), (1.3, .27, .3), (1.55, .2, .22), (1.6, .18, .2)], 1.56, suit_hip,
               suit_leg, rings=24, segs=20, bump=1.3, rim=(False, True))

    def suit_top(q):
        L, W = q.L, q.W
        h = drape(q, 26, .7, .5, .065, .03, .0, .75, seed=8) + stacks(q, L * .1, L * .05, .032, 6, .06, 9)
        col = weave(q, white, .03, 3)
        for x in (-.26, .26, .5):
            h = seam(q, h, x * W, 0, x * W, L)
            col, h = stitch(q, col, h, x * W + .035, 0, x * W + .035, L, "#9aa0b4")
        for y in (.72, .76):
            d, _ = q.seg(-W * .5, L * y, W * .5, L * y)
            col = over(col, orange if y > .74 else blue, q.aa(d - .028))
        col, h = zip_line(q, col, h, "#b6bccb", 0, .03)
        im, a = q.stamp(words(["JUNO"], "#ffffff", "#1c2c66", w=600), -W * .17, L * .85, .3)
        col = over(col, "#1c2c66", q.aa(q.box(-W * .17, L * .85, .36, .14, .03)))
        col, h = over(col, im, a), h + a * .004
        im, a = q.stamp(patch_art("planet", "#ff7a1f", "#1c2c66"), W * .18, L * .86, .25)
        col, h = over(col, im, a), h + a * .012
        return col, h
    c.on("suit")
    c.torso(-.02, 1.42, .06, suit_top, 18, 32, flare=lambda t: .05 * math.exp(-((t - .08) / .09) ** 2), bump=1.2)

    def suit_arm(s):
        def paint(q):
            L = q.L
            h = drape(q, 14, .3, .4, .05, .026, .05, .9, seed=11 + s) + stacks(q, L * .47, L * .045, .05, 6, .05, 12) + stacks(q, L * .83, .05, .04, 4, .04, 13)
            col = weave(q, white, .03, 4)
            col, h = quilt(q, col, h, ((.33, .38),), orange)
            col, h = quilt(q, col, h, ((.9, 1.0),), blue)
            h = seam(q, h, q.W / 2, 0, q.W / 2, L)
            x = q.side * q.W * .25
            im, a = q.stamp(patch_art("rocket" if s > 0 else "star", "#ffffff" if s > 0 else "#ff7a1f", "#2257d6"), x, L * .22, .3)
            col, h = over(col, im, a), h + a * .014
            return col, h
        return paint
    suit_arm.sided = True
    c.limb("Arm", -.14, 1.18, [(-.14, .1, .11), (0, .2, .21), (.35, .2, .21), (.64, .155, .165), (.85, .2, .21), (1.05, .18, .19), (1.18, .13, .14)], suit_arm,
           off=.02, rings=24, segs=18, bump=1.3)
    for s in (1, -1):
        torus(c, side_name(s) + "LowerArm", limb_point(c, s, "Arm", 1.17), .14, .15, .045, metal("#d5d9e4"), 16, R=rot(y=-.3 * s), share="cuff")
    c.on("gloves")
    hand(c, 1, .19, plain("#2b63e0", .25, .06), share="glove")
    hand(c, -1, .19, plain("#2b63e0", .25, .06), share="glove")

    c.on("belt")
    band(c, "LowerTorso", .0, .17, .14, hard(orange, .25, .25, bolts=[(x / 10, .5) for x in (-4, -2, 2, 4, 5)]), az=(-math.pi + .02, math.pi - .02), segs=30)
    slab(c, "LowerTorso", (0, -.54, .09), (.25, .1, .2), hard("#d5d9e4", .5, .2, plates=[(0, .5, .2, .55, blue, .015)]), bevel=.025)

    # chest control unit
    c.on("control-panel")
    zc = .68

    def face_panel(q):
        q.gloss, q.shade = .25, .7
        x, z = q.P[..., 0], q.P[..., 2] - zc
        col, h = q.flat("#aab1c4") * (1 + q.grain(.03)[..., None]), q.zero.copy()
        fr = q.N[..., 1] < -.6
        rect = lambda cx, cz, w, ht: np.maximum(np.abs(x - cx) - w / 2, np.abs(z - cz) - ht / 2)  # noqa: E731
        col = over(col, "#10283a", q.aa(rect(-.07, .065, .24, .11)) * fr)
        wave = np.abs(z - .065 - .025 * np.sin(x * 62) * np.exp(-((x + .07) / .09) ** 2))
        col = over(col, "#4dffb0", q.aa(wave - .008) * q.aa(rect(-.07, .065, .22, .1)) * fr)
        for cx, color in ((-.15, "#ff4d4d"), (-.07, "#ffc21c"), (.01, "#3ddc6a")):
            d = np.hypot(x - cx, z + .06) - .028
            col = over(col, "#2a2c38", q.aa(d - .012) * fr)
            col = over(col, color, q.aa(d) * fr)
            col = over(col, "#ffffff", q.aa(np.hypot(x - cx + .009, z + .05) - .008) * fr)
            h = h + .02 * ss(.008, -.008, d) * fr
        d = np.hypot(x - .13, z - .02) - .065
        col = over(col, "#2a2c38", q.aa(d - .014) * fr)
        col = over(col, "#f4f5f9", q.aa(d) * fr)
        for k in range(7):
            a = -.3 + k * .6
            col = over(col, "#2a2c38", q.aa(np.hypot(x - .13 - .047 * math.cos(a), z - .02 - .047 * math.sin(a)) - .006) * fr)
        col = over(col, "#e2323e", q.aa(np.abs((z - .02) - (x - .13) * 1.1) - .006) * q.aa(d) * (x > .128) * fr)
        for k in range(4):
            col = over(col, "#2a2c38", q.aa(rect(.13, -.075 - .022 * k + .02, .11, .008)) * fr)
        return col, h
    slab(c, "UpperTorso", (0, -.5, zc), (.52, .18, .3), face_panel, .05, scale=2.2)
    c.tube("UpperTorso", [(.2, -.56, zc + .15), (.2, -.56, zc + .2)], .035, metal("#d5d9e4"), 8)
    c.ball("UpperTorso", (.2, -.56, zc + .22), .045, lamp("#ff3b3b"), 10, 6)

    c.on("life-support")
    pack = hard("#dfe2ec", .3, .35, plates=[(.5, .55, .2, .55, "#c3c8d8", .03), (0, .5, .3, .6, None, .01)], lines=[(-.3, 0, -.3, 1), (.3, 0, .3, 1)],
                bolts=[(.38, .9), (-.38, .9), (.38, .1), (-.38, .1)], hazard=[(.38, .62, .06, .16)],
                decals=[(patch_art("rocket", "#ff7a1f", "#1c2c66"), .5, .55, .34)], seed=3)
    slab(c, "UpperTorso", (0, .62, .86), (.92, .42, 1.12), pack, .14)
    for s in (1, -1):
        x = s * .3
        c.tube("UpperTorso", [(x, .9, .36), (x, .9, .42), (x, .9, 1.3), (x, .9, 1.38)], [.08, .14, .14, .07],
               hard(orange, .5, .3, lines=[(-.5, .25, .5, .25), (-.5, .8, .5, .8)]), 12)
        c.ball("UpperTorso", (x, .9, 1.43), (.05, .05, .06), metal("#d5d9e4"), 8, 5, share="valve")
        ribbed(c, "UpperTorso", [(s * .24, -.53, zc - .06), (s * .52, -.5, .46), (s * .66, -.05, .4), (s * .52, .45, .48), (s * .35, .66, .55)], .06,
               plain("#4a5068", .35, .04) if s > 0 else plain(orange, .3, .04), 34, .28, 8)
        c.ball("UpperTorso", (s * .25, -.53, zc - .06), (.07, .07, .07), metal("#d5d9e4"), 10, 6, share="fit")

    c.on("collar-ring")
    torus(c, "UpperTorso", (0, .02, 1.42), .46, .41, .085, hard("#cfd4e2", .65, .3, lines=[(-.5, .5, .5, .5)], edge=False), 30, segs=10)
    torus(c, "UpperTorso", (0, .02, 1.5), .42, .37, .032, metal(orange), 30, segs=6)
    for a in np.linspace(0, TAU, 8, endpoint=False) + .4:
        c.ball("UpperTorso", (.53 * math.cos(a), .02 + .48 * math.sin(a), 1.43), .035, metal("#f0f2f8"), 8, 5, share="knob")
    c.on("body")

    # moon boots
    c.on("shoes")
    for s in (1, -1):
        torus(c, side_name(s) + "LowerLeg", limb_point(c, s, "Leg", 1.52), .2, .22, .06, hard(blue, .3, .2, edge=False), 18, share="bootring")
    c.on("body")
    boot(c, .33, -2.2, .76, .46, .58, "#e4e7f0", "#444a60", orange)

    # comms headset, then puffs
    scalp(c, "#1d100c", None, .6, -.3)
    c.on("hair")
    fuzz = fur("#3b2016", "#8a5a3c", "#120806", 2, ln=.07)
    for s in (1, -1):
        p = np.array((s * .43, .09, 2.56))
        c.ball("Head", p, (.27, .26, .26), fuzz, 16, 11, bump=1.4)
        r = np.random.default_rng(4 + s)
        for d in unit(r.normal(0, 1, (26, 3))):
            c.ball("Head", p + d * np.array((.23, .22, .22)), .085, fuzz, 7, 5, share="curl")
        torus(c, "Head", p - np.array((s * .15, .02, .17)), .13, .13, .038, plain(orange, .2), 16, R=rot(y=s * .75), share="tie")
    lock = strand("#3b2016", "#8a5a3c", "#120806")
    r = np.random.default_rng(8)
    for az in np.linspace(-.8, .8, 9):
        p, n = c.head_point(az, 2.04 + .57 * .76, .03)
        c.ball("Head", p, (.1, .085, .08), fuzz, 9, 6, share="bang")
    for s in (1, -1):
        c.clump(c.head_point(s * .92, 2.3, .05)[0], (s * .25, -.25, -1), .42, .05, .1, .5, "hair", lock)
    c.on("headset")
    torus_pts = [(.6 * math.cos(k), .0, 2.0 + .63 * math.sin(k)) for k in np.linspace(.0, math.pi, 17)]
    c.tube("Head", torus_pts, .032, plain("#e4e7f0", .4), 7)
    for s in (1, -1):
        c.ball("Head", (s * .59, .02, 2.0), (.09, .16, .18), hard("#e4e7f0", .4, .2, plates=[(0, .5, .4, .5, orange, .01)]), 14, 9, n=2.8)
    c.tube("Head", [(.62, -.05, 1.94), (.56, -.36, 1.78), (.3, -.54, 1.72)], .018, plain("#2a2c38", .3), 6)
    c.ball("Head", (.27, -.55, 1.72), (.06, .045, .045), plain("#2a2c38", .2, .1), 8, 6)

    # helmet carried at the hip
    c.on("helmet")
    g = np.array(c.grip(-1)) + (-.26, -.1, -.2)
    R = rot(y=-.25, z=-.35)

    def helm(q):
        col, h = q.flat("#e9ebf2") * (1 + q.grain(.02)[..., None]), q.zero.copy()
        q.gloss = .55
        p = (q.P - g) @ R
        vis = (np.sqrt((p[..., 0] / .33) ** 2 + ((p[..., 2] - .03) / .25) ** 2) - 1) * .25
        front = p[..., 1] < -.15
        m = q.aa(vis) * front
        gold = over(q.flat("#c2661a"), "#ffd86b", ss(-.2, .22, p[..., 2]))
        gold = over(gold, "#ffffff", ((np.abs(p[..., 0] * .7 + p[..., 2] - .06) < .035) | (np.abs(p[..., 0] * .7 + p[..., 2] + .04) < .012)) * .75)
        col = over(col, gold, m)
        col = over(col, "#2257d6", q.aa(np.abs(vis - .035) - .03) * front)
        h = h + .02 * np.exp(-((vis - .035) / .03) ** 2) * front
        col = over(col, "#ff7a1f", q.aa(np.abs(p[..., 0]) - .05) * (p[..., 2] > .28))
        col = over(col, "#2a2c38", q.aa(p[..., 2] + .3))
        return col, h
    c.ball("RightHand", g, (.45, .45, .43), helm, 24, 16, R, 2.2, scale=1.3, bump=.5)
    torus(c, "RightHand", g + R @ (0, 0, -.33), .34, .34, .06, metal("#cfd4e2"), 22, R=R)
    for s in (1, -1):
        c.ball("RightHand", g + R @ (s * .43, .03, 0), (.06, .12, .12), hard(orange, .4, .2, bolts=[(0, .5)]), 12, 8, R, 3, share="hcap")
    c.on("body")
    return c


# ==================================================================== bolt-3000
def bolt_3000(dressed):
    teal, cream, red, brass = "#2bb8a8", "#f4ead2", "#e8483a", "#e8a735"
    c = Figure("bolt-3000", dressed, teal, "#1d8f84", 220)
    keys = [(-.45, .4, .3, .3, 5), (-.2, .46, .36, .36, 5), (.25, .4, .33, .33, 5), (.45, .56, .42, .42, 6), (1.3, .66, .46, .44, 6), (1.46, .5, .36, .36, 4),
            (1.52, .24, .22, .22, 2.4)]
    c.set_torso(keys, .36, 1.5, .08)
    c.set_limb("Arm", (.82, 0, 1.14), .24, .62, 1.22, .08)
    c.set_limb("Leg", (.29, 0, -.3), .03, .7, 1.42, .08)
    hz, hy = 2.22, -.02

    def draw(f):
        q = f.c
        x, z = q.P[..., 0], q.P[..., 2] - hz
        front = q.N[..., 1] < -.55

        def rrect(cx, cz, w, ht, r):
            a, b = np.abs(x - cx) - w / 2 + r, np.abs(z - cz) - ht / 2 + r
            return np.hypot(np.maximum(a, 0), np.maximum(b, 0)) + np.minimum(np.maximum(a, b), 0) - r
        col, h = f.col, f.h
        col = col * (1 + (q.noise(.3, .3, 3, 2) - .5)[..., None] * .12)
        d = rrect(0, -.01, 1.28, .94, .2)
        col = over(col, cream, q.aa(d) * front)
        h = h + .03 * ss(.014, -.014, d) * front
        col = col * (1 - .35 * np.exp(-(d / .012) ** 2) * front)[..., None]
        s = rrect(0, -.02, 1.08, .76, .14)
        screen = q.aa(s) * front
        glass = over(q.flat("#0c2233"), "#1b4a66", np.exp(-((x / .6) ** 2 + (z / .45) ** 2)) * .8)
        glass = glass * (1 - .22 * ((q.P[..., 2] % .03) < .012))[..., None]
        col = over(col, "#08141d", q.aa(s - .03) * front)
        col = over(col, glass, screen)
        h = h - .03 * ss(.014, -.014, s) * front
        ink = q.zero
        eye = [".###.", "#####", "##.##", "#####", ".###."]
        for sx in (-1, 1):
            ink = ink + bitmap(x - sx * .24, z - .09, eye, .048)
        ink = ink + bitmap(x, z + .22, ["#.........#", "##.......##", ".#########.", "..#######.."], .045)
        ink = np.clip(ink, 0, 1) * screen
        halo = np.zeros_like(x)
        for sx, zz, w in ((-.24, .09, .15), (.24, .09, .15), (0, -.22, .22)):
            halo = halo + np.exp(-(((x - sx) / w) ** 2 + ((z - zz) / .13) ** 2))
        col = over(col, "#2ee6ff", np.clip(halo, 0, 1) * screen * .2)
        col = over(col, "#7ffaff", ink)
        for sx in (-1, 1):
            col = over(col, "#ff6f9c", bitmap(x - sx * .39, z + .1, ["###", "###"], .04) * screen)
        col = over(col, "#ffffff", q.aa(np.abs(x * .8 + z - .42) - .03) * screen * .18)
        # casing seams and rivets
        fz = q.P[..., 2] - hz
        for d in (np.abs(fz - .56), np.abs(fz + .55)):
            col = col * (1 - .4 * np.exp(-(d / .009) ** 2))[..., None]
            h = h - .012 * np.exp(-(d / .012) ** 2)
        for px in (-.6, -.2, .2, .6):
            for pz in (.62, -.61):
                d = np.hypot(x - px, fz - pz) - .03
                col = over(col, brass, q.aa(d) * front)
                col = over(col, "#fff3c4", q.aa(np.hypot(x - px + .009, fz - pz - .009) - .009) * front)
                h = h + .016 * ss(.01, -.01, d) * front
        f.col, f.h = col, h
    c.head(hz, .84, .56, .56, .72, draw, 7, 6, 1.0, segs=36, rows=24, neck=None)
    brassp = hard(brass, .6, .35, lines=[(-.5, .5, .5, .5)], edge=False)
    for s in (1, -1):
        c.ball("Head", (s * .84, hy, hz), (.1, .25, .25), hard(cream, .4, .3, bolts=[(0, .5)]), 16, 9, n=3, share="ear")
        c.ball("Head", (s * .93, hy, hz), (.07, .13, .13), brassp, 12, 7, share="earc")
    c.tube("Head", [(0, 0, 1.42), (0, 0, 1.52), (0, 0, 1.6)], [.2, .17, .2], brassp, 12)

    hose = hard("#8d95a8", .55, .25, edge=False)
    casing = lambda **kw: hard(teal, .45, .5, **kw)  # noqa: E731
    front_bolts = [(x, y) for x in (-.19, -.07, .07, .19) for y in (.07,)]
    c.torso(.34, 1.5, 0, casing(lines=[(-.27, 0, -.27, 1), (.27, 0, .27, 1), (-.5, .16, .5, .16), (.5, 0, .5, 1)],
                                bolts=front_bolts + [(-.32, .9), (.32, .9), (-.32, .24), (.32, .24), (-.45, .55), (.45, .55)],
                                plates=[(.5, .55, .24, .55, None, .02)], seed=4), 16, 32, rim=(False, False))
    c.torso(-.45, .3, 0, hard("#4a5064", .5, .4, lines=[(-.5, .5, .5, .5), (0, 0, 0, .5)], bolts=[(x / 8, .75) for x in range(-4, 4)], seed=6), 7, 28,
            rim=(False, False))
    ribs_n, hose_segs, joint_segs = (20, 10, 12) if dressed else (14, 8, 10)  # plain body: 1248 tris per leg
    for s in (1, -1):
        part = side_name(s)
        c.ball(part + "UpperArm", limb_point(c, s, "Arm", .02), (.21, .22, .21), casing(lines=[(-.5, .5, .5, .5)], bolts=[(.25 * s, .72), (.25 * s, .3)], seed=7), 12, 8)
        for a, b in ((.1, .62), (.62, 1.04)):
            keys_ = [(a, .11, .11), (b, .11, .11)]
            n = 12
            xs = np.linspace(a, b, n)
            ribs = [(x, .125 if i % 2 else .09, .125 if i % 2 else .09) for i, x in enumerate(xs)]
            c.limb("Arm", a, b, ribs if ribs else keys_, hose, rings=n, segs=9, rim=(False, False), sides=(s,), ao=False)
        c.limb("Arm", .96, 1.26, [(.96, .12, .13), (1.02, .18, .19), (1.2, .2, .21), (1.26, .14, .15)],
               casing(lines=[(-.5, .5, .5, .5)], glows=[(-.08, .25, .08, .25, "#ffd23b", .014)], bolts=[(.25 * s, .72)], seed=8), rings=6, segs=12,
               sides=(s,), rim=(True, True))
        o, d, _, end, _ = c.limbs[part + "Arm"]
        w = np.array(o + d * (end + .08))
        d = np.array(d)
        x = np.cross((0, 1, 0), d) * s  # across the palm
        c.ball(part + "Hand", w, (.12, .12, .12), brassp, 10, 7, share="wrist")
        for k in (-1, 1):
            p = [w + d * u + x * k * v for u, v in ((.04, .08), (.17, .2), (.32, .17), (.4, .05))]
            c.tube(part + "Hand", p, [.065, .072, .06, .03], hard(red, .5, .4, edge=False), 8, share="claw")
        # legs
        c.ball(part + "UpperLeg", limb_point(c, s, "Leg", .02), (.17, .17, .17), brassp, joint_segs, 8 if dressed else 7, share="hip")
        xs = np.linspace(.08, 1.1, ribs_n)
        c.limb("Leg", .08, 1.1, [(x, .135 if i % 2 else .1, .135 if i % 2 else .1) for i, x in enumerate(xs)], hose, rings=ribs_n, segs=hose_segs, rim=(False, False),
               sides=(s,), ao=False)
        c.limb("Leg", .98, 1.52, [(.98, .17, .18), (1.08, .2, .22), (1.52, .25, .27)],
               casing(lines=[(-.5, .25, .5, .25)], plates=[(0, .62, .22, .45, cream, .02)], bolts=[(-.07, .14), (.07, .14)], seed=9), rings=5, segs=12,
               sides=(s,), rim=(True, True))
        slab(c, part + "Foot", (s * .34, -.17, -2.05), (.5, .84, .3), casing(plates=[(0, .5, .2, .5, cream, .014)], bolts=[(-.12, .5), (.12, .5)], seed=10),
             .15, R=rot(z=.1 * s))
        slab(c, part + "Foot", (s * .34, -.17, -2.2), (.56, .9, .12), hard("#3a3f52", .4, .4), .16, R=rot(z=.1 * s))
        c.ball(part + "Foot", (s * .33, .0, -1.88), (.2, .2, .1), brassp, joint_segs, 7 if dressed else 6, share="ankle")
    if not dressed:
        return c

    c.on("chest-plate")
    zc = .93

    def dash(q):
        q.gloss, q.shade = .35, .7
        x, z = q.P[..., 0], q.P[..., 2] - zc
        fr = q.N[..., 1] < -.6
        col, h = q.flat(cream) * (1 + (q.noise(.2, .2, 2) - .5)[..., None] * .12 + q.grain(.02)[..., None]), q.zero.copy()

        def rect(cx, cz, w, ht):
            return np.maximum(np.abs(x - cx) - w / 2, np.abs(z - cz) - ht / 2)

        def disc(cx, cz, r, color, lift=.012):
            nonlocal col, h
            d = np.hypot(x - cx, z - cz) - r
            col = over(col, "#2a2c38", q.aa(d - .016) * fr)
            col = over(col, color, q.aa(d) * fr)
            h = h + lift * ss(.008, -.008, d) * fr
        col = over(col, teal, q.aa(-rect(0, 0, .74, .6)) * fr)
        for cx, needle in ((-.2, 2.3), (.2, .9)):
            disc(cx, .09, .125, "#fdfbf4")
            for k in range(9):
                a = -.35 + k * .48
                col = over(col, "#2a2c38", q.aa(np.hypot(x - cx - .095 * math.cos(a), z - .09 - .095 * math.sin(a)) - .008) * fr)
            col = over(col, red, q.aa(np.abs(np.hypot(x - cx, z - .09) - .09) - .012) * (x - cx > .02) * (z > .09) * fr)
            t = np.clip((x - cx) * math.cos(needle) + (z - .09) * math.sin(needle), 0, .1)
            col = over(col, red, q.aa(np.hypot(x - cx - t * math.cos(needle), z - .09 - t * math.sin(needle)) - .01) * fr)
            disc(cx, .09, .02, "#2a2c38", .02)
        for cx, color in ((-.24, red), (-.12, "#ffc21c"), (0, "#4bd86a")):
            disc(cx, -.13, .044, color, .024)
            col = over(col, "#ffffff", q.aa(np.hypot(x - cx + .013, z + .116) - .012) * fr)
        col = over(col, "#2a2c38", q.aa(rect(.19, -.13, .2, .13)) * fr)
        for k in range(5):
            col = over(col, "#7ffaff" if k < 3 else "#1d5a66", q.aa(rect(.12 + .036 * k, -.13, .022, .085)) * fr)
        col = over(col, "#2a2c38", q.aa(rect(0, .2, .12, .02)) * fr)
        for sx in (-.31, .31):
            for sz in (-.24, .24):
                disc(sx, sz, .022, brass)
        return col, h
    slab(c, "UpperTorso", (0, -.47, zc), (.84, .14, .64), dash, .06, .03, scale=2.0)
    c.on("shoulders")
    for s in (1, -1):
        c.ball(side_name(s) + "UpperArm", limb_point(c, s, "Arm", .0) + (s * .06, 0, .1), (.28, .29, .2),
               hard(red, .55, .5, lines=[(-.5, .42, .5, .42)], bolts=[(.25 * s, .6), (.02 * s, .6), (.48 * s, .6)], seed=11), 18, 11, n=3)
    c.on("belt")
    band(c, "LowerTorso", .2, .4, .03, hard(red, .4, .4, bolts=[(x / 12, .5) for x in range(-5, 6, 2)]), az=(-math.pi + .02, math.pi - .02), segs=34)
    slab(c, "LowerTorso", (0, -.43, .29), (.24, .08, .2), hard(brass, .6, .3, plates=[(0, .5, .2, .5, "#fdfbf4", .012)]), bevel=.02)
    c.on("bow-tie")
    bow = hard(red, .3, .1, glows=(), edge=False)
    for s in (1, -1):
        slab(c, "UpperTorso", (s * .14, -.47, 1.36), (.22, .1, .2), bow, .04, .03, R=rot(y=s * 1.5708), taper=1.9)
    c.ball("UpperTorso", (0, -.5, 1.36), (.065, .06, .075), bow, 10, 7)
    c.on("backpack")
    slab(c, "UpperTorso", (0, .54, .95), (.66, .22, .66), hard("#4a5064", .4, .4, plates=[(.5, .5, .26, .6, red, .02)], bolts=[(.33, .8), (-.33, .8)]), .1)
    # wind-up key
    c.tube("UpperTorso", [(0, .62, .95), (0, .86, .95)], .06, metal(brass), 10)
    for s in (1, -1):
        torus(c, "UpperTorso", (s * .17, .9, .95), .15, .15, .048, metal(brass), 18, R=rot(x=1.5708))
    c.on("antenna")
    c.tube("Head", [(0, 0, 2.9), (0, 0, 2.99)], [.17, .09], brassp, 14)
    c.tube("Head", [(0, 0, 2.95), (.03, 0, 3.1), (-.02, 0, 3.22), (.03, 0, 3.34)], .03, metal("#cfd4e2"), 8)
    c.ball("Head", (.03, 0, 3.42), .12, lamp("#ff5036"), 16, 10)
    torus(c, "Head", (.03, 0, 3.42), .18, .18, .018, metal(brass), 20, R=rot(x=.35, y=.3))
    for s in (1, -1):
        c.tube("Head", [(s * .44, .05, 2.9), (s * .47, .05, 3.02)], .045, brassp, 10, share="nub")
        c.ball("Head", (s * .47, .05, 3.05), .065, lamp("#ffd23b"), 10, 7, share="nublamp")
    c.on("body")
    return c


# ==================================================================== zorp
def zorp(dressed):
    tone, blush, spot = "#8fe05a", "#3fae6c", "#2f9e78"
    keys = [(-.42, .36, .27, .29, 2.5), (-.1, .39, .29, .31, 2.5), (.3, .33, .26, .27, 2.4), (.7, .41, .3, .3, 2.5), (.95, .43, .29, .3, 2.6),
            (1.12, .31, .23, .25, 2.3), (1.22, .16, .15, .16, 2)]
    c = Figure("zorp", dressed, tone, blush, 225)
    c.set_torso(keys, .3, 1.2, .14)
    c.set_limb("Arm", (.46, 0, .93), .34, .54, 1.04, .12)
    c.set_limb("Leg", (.22, 0, -.22), .06, .6, 1.2, .12)
    ak = [(-.12, .06, .07), (0, .115, .12), (.54, .085, .09), (1.04, .065, .07), (1.18, .065, .07)]
    lk = [(-.2, .17, .2), (.2, .17, .19), (.6, .11, .12), (1.2, .08, .09), (1.32, .08, .09)]
    hz = 2.14

    def freckle(P, seed=3):
        r = np.random.default_rng(seed)
        m = np.full(P.shape[:2], 9.0)
        for u in unit(r.normal(0, 1, (70, 3))):
            if u[1] < -.25 and abs(u[2]) < .65:
                continue
            p = u * (1.06, .8, .92) + (0, 0, hz)
            m = np.minimum(m, np.linalg.norm(P - p, axis=-1) - r.uniform(.05, .13))
        return m

    def draw(f):
        q = f.c
        d = freckle(q.P)
        f.col = over(f.col, spot, q.aa(d) * .85)
        f.col = over(f.col, "#c6f58a", q.aa(np.abs(d + .03) - .008) * (d < 0) * .7)
        f.h = f.h + .018 * ss(.02, -.02, d)
        # pale muzzle
        f.glow(0, -.45, .42, .25, "#d8ff9e", .65)
        for s in (-1, 1):
            cx, cz = s * .43, -.02
            out = f.ell(cx, cz, .34, .27, s * .32, 2.15)
            f.ink("#4f9e3a", f.aa(out - .05) * .8)
            f.ink("#140a24", f.aa(out - .022))
            eye = f.aa(out)
            a, b = (f.x - cx) * math.cos(s * .32) + (f.z - cz) * math.sin(s * .32), (f.z - cz) * math.cos(s * .32) - (f.x - cx) * math.sin(s * .32)
            g = np.clip((-b + .06) / .28, 0, 1)
            f.col = over(f.col, over(over(f.c.flat("#1a0b33"), "#5a22b8", ss(.0, .7, g)), "#21d6d0", ss(.55, 1.0, g)), eye)
            f.ink("#0b0516", f.aa(f.ell(cx - s * .03, cz + .025, .15, .15)) * eye)
            f.ink("#ffffff", f.aa(f.ell(cx - .11, cz + .1, .085, .075, .5)) * eye)
            f.ink("#ffffff", f.aa(f.ell(cx + .11, cz - .09, .038, .038)) * eye)
            f.ink("#ffffff", f.aa(f.ell(cx + .14, cz + .02, .018, .018)) * eye * .9)
            for k in range(14):
                r = np.random.default_rng(k + 20)
                f.ink("#c9b0ff", f.aa(np.hypot(f.x - cx - r.uniform(-.25, .25), f.z - cz - r.uniform(-.18, .1)) - .007) * eye * .8)
            f.stroke([(s * .13, .26), (s * .4, .37), (s * .72, .24)], [.012, .03, .006], "#2f7a3a")
            f.glow(s * .52, -.34, .14, .08, "#ff6f9c", .55)
            f.ink("#3f8a3a", f.aa(np.hypot(f.x - s * .035, f.z + .25) - .016))
        f.mouth(.02, -.43, .42, .012, -.17, .3, .55, .03, lip="#4fae4a")
    c.head(hz, 1.06, .8, .82, .92, draw, 2.15, 2.25, .62, segs=40, rows=28, neck=(1.1, .13))
    if not dressed:
        c.nude(1.22, ak, 1.04, lk, 1.2, (.27, -1.72, .68, .34, .3), hand=.15, unitard=True, under="#3b2a66")
        return c

    purple, lime, white = "#6a35d9", "#c6ff3a", "#f6f4ff"

    def track(c_):
        L, W = c_.L, c_.W
        h = drape(c_, 20, .7, .45, .05, .028, .05, .75, seed=4) + stacks(c_, L * .2, L * .05, .03, 6, .05, 5)
        col = weave(c_, purple, .04, 2)
        yoke = L * .68 + .09 * np.abs(np.sin(c_.X * math.pi / W * 2))
        col = over(col, white, c_.aa(yoke - c_.Y))
        col = over(col, lime, c_.aa(np.abs(c_.Y - yoke + .045) - .035))
        h = seam(c_, h, W / 2, 0, W / 2, L)
        for x in (-.25, .25):
            d = c_.seg(x * W - .05, L * .18, x * W + .05, L * .42)[0]
            col = over(col, "#2a1660", c_.aa(d - .028))
            col = over(col, lime, c_.aa(d - .008))
        col, h = zip_line(c_, col, h, "#e8ecf5", 0, .034)
        im, a = c_.stamp(patch_art("planet", "#c6ff3a", "#2a1660"), W * .16, L * .66, .27)
        col, h = over(col, im, a), h + a * .012
        im, a = c_.stamp(words(["ZORP"], "#c6ff3a", "#2a1660", w=700), W / 2, L * .5, .6)
        col = over(col, im, a)
        m = c_.aa(c_.Y - .13)
        r = np.sin(c_.X * TAU / .05)
        col = over(col, rgb("#2a1660") * (1 + .12 * r[..., None]), m)
        col = over(col, lime, c_.aa(np.abs(c_.Y - .075) - .012))
        c_.gloss = .18
        return col, h * (1 - m) + m * (.006 + .008 * r)

    def stripes(q, col):
        x = q.side * q.W * .25
        for off, color in ((-.065, lime), (0, white), (.065, lime)):
            col = over(col, color, q.aa(np.abs(q.dx(x + off)) - .024))
        return col

    c.on("jacket")
    c.torso(-.06, 1.2, .07, track, 18, 30, flare=lambda t: .045 * (1 - ss(.05, .25, t)) - .02 * (t < .08), bump=1.2)
    c.limb("Arm", -.12, .98, [(-.12, .08, .09), (0, .16, .17), (.3, .15, .16), (.6, .14, .15), (.82, .17, .18), (.98, .09, .1)],
           sleeve(purple, "#2a1660", 5, 1.5, .12, stripes=stripes), off=.02, rings=18, segs=18, bump=1.2)
    shell(c, "UpperTorso", lambda z, a, o: np.stack([(.24 + o) * np.cos(a), .01 + (.23 + o) * np.sin(a), z + .04 * np.sin(a)], 1),
          np.linspace(1.12, 1.33, 4), (.45, TAU - .45), hard(white, .1, 0, lines=[(-.5, .3, .5, .3)], edge=False), .05, .05, 20, flare=lambda t: .04 * t)
    c.on("body")
    hand(c, 1, .16, skin(tone, blush), share="skin")
    hand(c, -1, .16, skin(tone, blush), share="skin")
    c.limb("Arm", .8, 1.18, [(.8, .085, .09), (1.18, .085, .09)], skin(tone, blush), rings=7, segs=12, rim=(False, False))  # wrists

    def joggers(q):
        L = q.L
        h = drape(q, 16, .5, .45, .05, .024, .1, .7, seed=8) + stacks(q, L * .8, L * .05, .045, 6, .05, 9)
        col = stripes(q, weave(q, purple, .04, 3))
        m = q.aa(L - .14 - q.Y)
        r = np.sin(q.X * TAU / .05)
        col = over(col, rgb("#2a1660") * (1 + .12 * r[..., None]), m)
        q.gloss = .18
        return col, h * (1 - m) + m * (-.01 + .008 * r)
    c.trousers(.08, [(-.2, .2, .23), (.2, .22, .25), (.7, .19, .21), (1.0, .2, .22), (1.14, .11, .12), (1.2, .1, .11)], 1.2,
               jeans_hip(purple, "#8f62f0", lime, seed=2, fly=False), joggers, rings=20, segs=18)
    c.sneakers(.29, -1.74, 1.02, .56, .58, dict(sole="#ffffff", upper="#c6ff3a", toe="#ffffff", panel="#6a35d9", stripe="#ff4fa8", lace="#ffffff",
                                               tongue="#ff4fa8", tread="#2a1660"))
    c.on("chain")
    low = c.chain(1.14, .34, .42, .03, "#ffd24a")
    c.medal(low + (0, 0, -.09), .12, patch_art("star", "#ff4fa8", "#2a1660"), "#ffd24a")

    c.on("antennae")
    for s in (1, -1):
        base = np.array((s * .42, .02, hz + .78))
        path = [base, base + (s * .1, -.02, .26), base + (s * .26, -.05, .42), base + (s * .42, -.12, .46)]
        c.tube("Head", path, [.1, .065, .05, .045], skin(tone, spot), 10, share="stalk")
        tip = path[-1] + (s * .06, -.02, .0)
        c.ball("Head", tip, .15, lamp("#ff4fa8"), 16, 11, share="bulb")
        torus(c, "Head", base + (s * .06, -.01, .16), .085, .085, .025, metal("#ffd24a"), 14, R=rot(y=s * .4), share="ring")
    c.on("headphones")
    torus(c, "UpperTorso", (0, .05, 1.25), .4, .36, .045, plain("#f6f4ff", .4), 24)
    for s in (1, -1):
        c.ball("UpperTorso", (s * .38, -.13, 1.19), (.14, .1, .15), hard("#ff4fa8", .5, .2, plates=[(0, .5, .35, .5, white, .012)]), 14, 9, n=2.8, share="cup")

    c.on("ray-gun")
    d = np.array(c.limbs["RightArm"][1])
    g = np.array(c.grip(-1)) + (-.04, -.08, .02)
    f = np.array((-.22, -.97, -.05))
    f = f / np.linalg.norm(f)
    chrome = hard("#d5dbea", .8, .2, lines=[(-.5, .5, .5, .5)], edge=False)
    redp = hard("#ff3f5f", .65, .25, lines=[(-.5, .3, .5, .3)], edge=False)
    c.tube("RightHand", [g - f * .28, g - f * .2, g - f * .02, g + f * .18, g + f * .3], [.04, .14, .17, .13, .07], redp, 16)
    c.tube("RightHand", [g + f * .26, g + f * .64], .05, chrome, 12)
    q_ = math.atan2(f[0], -f[1])
    for k, r in ((.36, .13), (.46, .11), (.56, .09)):
        torus(c, "RightHand", g + f * k, r, r, .024, lamp("#35f0ff") if k == .46 else chrome, 18, R=rot(z=q_) @ rot(x=1.5708))
    c.ball("RightHand", g + f * .7, .085, lamp("#c6ff3a"), 14, 9)
    c.ball("RightHand", g - f * .02 + (0, 0, .18), (.08, .1, .08), lamp("#35f0ff"), 12, 8)
    slab(c, "RightHand", g - f * .12 + (0, 0, -.2), (.1, .15, .3), chrome, R=rot(x=-.3, z=q_))
    for s in (1, -1):
        c.tube("RightHand", [g - f * .12 + (s * .1, 0, 0), g - f * .28 + (s * .27, 0, 0), g - f * .38 + (s * .3, 0, 0)], [.07, .05, .012], chrome, 8, flat=.35)
    c.on("body")
    return c


# ==================================================================== mech-trooper-kai
def mech_trooper_kai(dressed):
    tone, blush = "#d9a072", "#c05a48"
    navy, orange, cyan, gun = "#3b5578", "#ff8a1c", "#35ecff", "#3a3f4e"
    keys = [(-.45, .46, .34, .36, 2.8), (-.1, .48, .36, .38, 2.8), (.3, .42, .32, .34, 2.6), (.85, .66, .44, .44, 2.9), (1.2, .76, .44, .46, 3),
            (1.4, .58, .36, .4, 2.6), (1.52, .3, .26, .28, 2)]
    c = Figure("mech-trooper-kai", dressed, tone, blush, 220)
    c.set_torso(keys, .42, 1.52, .14)
    c.set_limb("Arm", (.86, 0, 1.14), .26, .66, 1.26, .1)
    c.set_limb("Leg", (.34, 0, -.25), .08, .8, 1.55, .1)
    ak = [(-.14, .09, .1), (0, .17, .18), (.66, .14, .15), (1.26, .11, .12), (1.42, .11, .12)]
    lk = [(-.2, .22, .25), (.2, .22, .24), (.8, .16, .18), (1.55, .12, .13), (1.7, .12, .13)]
    hz = 2.12

    def draw(f):
        for s in (-1, 1):
            f.eye(s, .2, .03, .125, .11, "#3a8ad8", (.0, -.01), .3, .06, .22, .56, .022, tone, .04)
        f.stroke([(.06, .16), (.2, .22), (.36, .2)], [.024, .034, .012], "#2a1a14", .02)
        f.stroke([(-.06, .15), (-.2, .21), (-.36, .19)], [.024, .034, .012], "#2a1a14", .02)
        f.stroke([(-.02, -.11), (.02, -.14), (.06, -.12)], [.006, .014, .005], rgb(tone) * .55)
        f.mouth(.02, -.27, .28, -.012, -.11, .55, 0, .04)
        f.ink("#e8d2c0", f.aa(np.abs(f.x - .29 + .4 * (f.z + .1)) - .014) * (np.abs(f.z + .1) < .11))
        for s in (-1, 1):
            f.ink(orange, f.aa(np.abs(f.z + .14 + .02 * s * 0) - .016) * (np.abs(f.x - s * .34) < .07))
    c.head(hz, .53, .5, .5, .56, draw, 2.6, 2.6, 1.0, neck=(1.4, .2))
    c.nose(2.03, (.065, .055, .05))
    if not dressed:
        c.ears(2.08, .14)
        c.nude(1.56, ak, 1.4, lk, 1.7, (.42, -2.28, .8, .42, .4), hand=.18, unitard=True)
        return c

    under = lambda q: (weave(q, "#23252f", .07) * (1 + .18 * (np.sin(q.Y * TAU / .07) > .5))[..., None], .008 * np.sin(q.Y * TAU / .07))  # noqa: E731
    c.on("undersuit")
    c.torso(-.3, 1.52, -.02, under, 14, 24, rim=(False, False))
    c.limb("Arm", -.1, 1.26, ak, under, rings=14, segs=12, rim=(False, False))
    c.trousers(0, lk, 1.6, under, under, rings=12, segs=14, hip_rings=6)
    c.on("gauntlets")
    for s in (1, -1):
        hand(c, s, .22, hard(gun, .45, .4, edge=False), share="gaunt")

    def plate(base=navy, **kw):
        return hard(base, .4, .75, **kw)

    c.on("chest-armor")
    for s in (1, -1):
        band(c, "UpperTorso", .9, 1.4, .09, plate(lines=[(-.5, .2, .5, .2)], bolts=[(.36 * s, .76), (-.36 * s, .76), (.36 * s, .36)],
             plates=[(0, .55, .5, .42, None, .016)], seed=2 + s), .08, (.04, 1.15) if s > 0 else (-1.15, -.04), 5, 12)
    band(c, "UpperTorso", .58, .88, .075, plate(gun, lines=[(-.5, .5, .5, .5)], seed=5), .07, (-1.0, 1.0), 4, 18)
    band(c, "UpperTorso", .33, .57, .1, plate(orange, lines=[(0, 0, 0, 1)], bolts=[(-.3, .5), (.3, .5)], seed=6), .08, (-.9, .9), 3, 18)
    band(c, "UpperTorso", .62, 1.4, .09, plate(lines=[(0, 0, 0, 1), (-.5, .5, .5, .5)], hazard=[(-.3, .3, .66, .82)],
         glows=[(-.2, .25, -.2, .42, cyan, .02), (.2, .25, .2, .42, cyan, .02)], seed=7), .09, (1.2, TAU - 1.2), 6, 26)
    # reactor core
    core = np.array(c.front(0, .84)) + (0, -.13, 0)
    R = rot(x=1.5708)
    torus(c, "UpperTorso", core, .2, .2, .06, plate(orange, bolts=[(0, .5)]), 22, R=R)
    torus(c, "UpperTorso", core + (0, -.035, 0), .125, .125, .025, metal("#d5dbea"), 20, R=R)

    def reactor(q):
        q.shade = .15
        x, z = q.P[..., 0] - core[0], q.P[..., 2] - core[2]
        d = np.hypot(x, z)
        col = over(q.flat("#0d5b86"), cyan, np.exp(-(d / .12) ** 2))
        col = over(col, "#ffffff", np.exp(-(d / .055) ** 2))
        a = np.arctan2(z, x)
        col = col * (1 - .55 * (q.aa(np.abs(d - .08) - .007) + (np.abs(np.sin(a * 3)) < .12) * (d > .05) * (d < .14)))[..., None]
        return np.clip(col, 0, 1), q.zero
    c.ball("UpperTorso", core + (0, .02, 0), (.15, .06, .15), reactor, 20, 12, scale=1.8, ao=False)
    c.on("pauldrons")
    for s in (1, -1):
        part = side_name(s) + "UpperArm"
        p = limb_point(c, s, "Arm", .04) + (s * .08, 0, .08)
        R = rot(y=s * .32)
        slab(c, part, p, (.64, .72, .46), plate(lines=[(-.5, .42, .5, .42), (.25 * s, 0, .25 * s, 1)], hazard=[(-.5, .5, .12, .34)],
             bolts=[(-.18, .74), (.18, .74)], seed=8), .2, .09, R, .78)
        slab(c, part, p + R @ (s * .02, 0, .25), (.4, .5, .13), plate(orange, plates=[(0, .5, .2, .6, "#d8dde8", .012)], seed=9), .12, .05, R, .8)
    c.on("arm-armor")
    for s in (1, -1):
        c.limb("Arm", .24, .54, [(.24, .19, .2), (.54, .18, .19)], plate(lines=[(-.5, .5, .5, .5)], bolts=[(.25 * s, .24)], seed=10), rings=4,
               segs=14, sides=(s,), rim=(True, True))
        c.ball(side_name(s) + "LowerArm", limb_point(c, s, "Arm", .66), (.19, .2, .17), plate(gun, bolts=[(.25 * s, .5)]), 12, 8, n=2.8)
        c.limb("Arm", .78, 1.24, [(.78, .17, .18), (.92, .25, .26), (1.18, .23, .24), (1.24, .16, .17)],
               plate(lines=[(-.25, 0, -.25, 1), (.25, 0, .25, 1), (-.5, .78, .5, .78)], plates=[(.25 * s, .45, .22, .5, orange, .022)],
                     glows=[(.25 * s, .3, .25 * s, .6, cyan, .018)], bolts=[(-.1, .12), (.1, .12)], seed=11), rings=9, segs=18, sides=(s,), rim=(True, True))
    c.on("belt")
    band(c, "LowerTorso", .08, .3, .08, plate("#2c303c", lines=[(-.5, .5, .5, .5)], bolts=[(x / 14, .72) for x in range(-6, 7, 2)]), .07,
         (-math.pi + .02, math.pi - .02), 3, 30)
    slab(c, "LowerTorso", (0, -.47, .13), (.34, .15, .3), plate(orange, plates=[(0, .5, .2, .5, "#d8dde8", .014)], bolts=[(-.1, .8), (.1, .8)]), .05)
    slab(c, "LowerTorso", (0, -.4, -.22), (.26, .13, .38), plate(hazard=[(-.2, .2, .1, .34)]), .05, taper=1.35)
    for s in (1, -1):
        slab(c, "LowerTorso", (s * .53, 0, -.04), (.17, .48, .4), plate(seed=12), .06, R=rot(y=-s * .28))
        slab(c, "LowerTorso", (s * .38, -.36, .05), (.22, .14, .3), plate(gun, plates=[(0, .72, .3, .3, orange, .012)]), .04)
    c.on("leg-armor")
    for s in (1, -1):
        side = side_name(s)
        c.limb("Leg", .16, .62, [(.16, .27, .29), (.3, .29, .31), (.62, .23, .26)],
               plate(lines=[(0, 0, 0, 1), (-.5, .72, .5, .72)], hazard=[(.25 * s - .12, .25 * s + .12, .14, .4)], bolts=[(-.1, .86), (.1, .86)], seed=13),
               rings=6, segs=18, sides=(s,), rim=(True, True))
        knee = limb_point(c, s, "Leg", .8)
        slab(c, side + "LowerLeg", knee + (0, -.23, 0), (.3, .18, .34), plate(orange, bolts=[(0, .5)], lines=[(-.5, .76, .5, .76)]), .1, .06)
        c.limb("Leg", .94, 1.6, [(.94, .2, .22), (1.14, .27, .3), (1.42, .27, .3), (1.6, .2, .23)],
               plate(lines=[(-.28, 0, -.28, 1), (.28, 0, .28, 1), (-.5, .2, .5, .2)], plates=[(0, .55, .24, .56, "#d8dde8", .022)],
                     glows=[(0, .42, 0, .68, cyan, .018), (.5, .35, .5, .7, cyan, .016)], seed=14), rings=10, segs=20, sides=(s,), rim=(True, True))
    c.on("body")
    boot(c, .45, -2.28, .9, .56, .62, navy, "#2a2c36", orange, .1, True)

    c.on("launchers")
    for s in (1, -1):
        p = np.array((s * .66, .42, 1.95))
        R = rot(x=.06, z=s * .08)
        c.tube("UpperTorso", [(s * .42, .42, 1.2), (s * .6, .46, 1.55), p + (0, .05, -.22)], .09, plate(gun), 10)
        slab(c, "UpperTorso", p, (.46, .62, .44), plate(hazard=[(.28, .72, .08, .92)] if False else (), lines=[(-.27, 0, -.27, 1), (.27, 0, .27, 1)],
             plates=[(.5 * 0 + .25 * s, .5, .2, .6, orange, .018)], bolts=[(.25 * s, .86), (.25 * s, .14)], seed=15), .08, .05, R)
        for dx in (-.1, .1):
            for dz in (-.095, .095):
                q = p + R @ (dx, -.31, dz)
                torus(c, "UpperTorso", q, .065, .065, .022, metal("#c9cfdd"), 12, R=rot(x=1.5708), share="muzzle")
                c.ball("UpperTorso", q + (0, -.005, 0), (.052, .06, .052), lamp("#ff3b30"), 10, 6, share="rocket")
    slab(c, "UpperTorso", (0, .66, .92), (.74, .34, .8), plate(gun, plates=[(.5, .55, .2, .6, orange, .02)], glows=[(.34, .2, .34, .75, cyan, .02),
         (-.34, .2, -.34, .75, cyan, .02)], bolts=[(.42, .9), (-.42, .9)]), .12)
    for s in (1, -1):
        c.tube("UpperTorso", [(s * .22, .72, .55), (s * .22, .74, .38), (s * .22, .76, .3)], [.13, .11, .14], plate("#2c303c"), 12, share="jet")

    c.on("helmet")
    helm = hard(navy, .5, .65, lines=[(-.3, 0, -.3, 1), (.3, 0, .3, 1)], bolts=[(.4, .5), (-.4, .5)], seed=16)
    cz, rz = hz, .56
    brow = cz + .28
    shell(c, "Head", head_at(c, cz), np.linspace(cz - .46, brow + .03, 8), (1.12, TAU - 1.12), helm, .13, .1, 24, flare=lambda t: .02 * (1 - t))
    a = ring_angles(30)
    P = [c.head_ring(brow, a, .04)]
    P += [c.head_ring(z, a, .14) for z in np.linspace(brow, cz + rz * .97, 6)]
    top = P[-1].mean(0)
    P += [top + (P[-1] - top) * k + (0, 0, d) for k, d in ((.55, .03), (.08, .045))]
    c.surf("Head", P, hard(navy, .5, .65, lines=[(-.12, 0, -.12, 1), (.12, 0, .12, 1), (-.5, .22, .5, .22)], plates=[(0, .55, .24, .9, orange, .012)],
           seed=17), kind="solid")

    def visor(q):
        q.gloss, q.shade = .7, .4
        x = q.P[..., 0]
        col = over(q.flat("#b83a0c"), "#ffc83a", ss(cz + .34, cz + .58, q.P[..., 2]))
        col = over(col, "#ffffff", ((np.abs(x + (q.P[..., 2] - brow) * .9 + .12) < .045) | (np.abs(x + (q.P[..., 2] - brow) * .9 - .02) < .014)) * .7)
        return col, q.zero
    shell(c, "Head", head_at(c), np.linspace(cz + .31, cz + .48, 4), (-1.0, 1.0), visor, .24, .07, 22)
    for s in (1, -1):
        p = np.array((s * .66, -.02, cz - .02))
        c.ball("Head", p, (.13, .23, .23), plate(orange, bolts=[(.25 * s, .5)]), 16, 10, n=2.8)
        c.ball("Head", p + (s * .11, 0, 0), (.05, .1, .1), lamp(cyan), 12, 8, share="earlamp")
        c.tube("Head", [p + (s * .03, .08, .15), p + (s * .09, .16, .55)], [.035, .018], plate(gun), 8, share="aerial")
        c.ball("Head", p + (s * .09, .16, .58), .04, lamp("#ff3b30"), 8, 6, share="tip")
    shell(c, "Head", head_at(c), np.linspace(cz - .52, cz - .39, 3), (-1.2, 1.2), plate(gun, lines=[(-.06, 0, -.06, 1), (.06, 0, .06, 1)],
          glows=[(-.3, .5, -.2, .5, cyan, .014), (.2, .5, .3, .5, cyan, .014)]), .11, .08, 22)
    c.on("collar")
    torus(c, "UpperTorso", (0, .03, 1.48), .42, .38, .1, plate("#2c303c", lines=[(-.5, .5, .5, .5)]), 26)
    c.on("body")
    return c


# ==================================================================== captain-nova
def long_coat(c, top, hem, paint, off=.11, flare=.3, z_hip=-.2, rings=26, segs=33, gap=lambda z: .42, thick=.055):
    """Open coat that carries on past the hips. hem(azimuth) sets the ragged, lopsided bottom edge."""
    ring = torso_at(c)
    az = np.linspace(0, 1, segs)
    P, zs = [], []
    for i in range(rings):
        t = i / (rings - 1)
        outer, inner = [], []
        for u in az:
            g0 = gap(hem(.5))
            zb = hem(g0 + u * (TAU - 2 * g0))
            z = zb + (top - zb) * t
            g = gap(z)
            a = g + u * (TAU - 2 * g)
            fl = flare * max(0, z_hip - z) / max(z_hip - zb, .1) * (.35 + .65 * (1 - math.cos(a)) / 2)
            ripple = .045 * math.sin(a * 9) * float(ss(z_hip + .5, z_hip - .8, z))
            for o, store in ((off + fl + ripple, outer), (off + fl + ripple - thick, inner)):
                p = ring(max(z, z_hip), np.array([a - math.pi / 2]), o)[0]
                p[2] = z
                store.append(p)
        P.append(np.array(outer + inner[::-1]))
        zs.append(float(np.mean([p[2] for p in outer])))
    part, splits = c._split(zs, [(c.waist[0], "UpperTorso")], "LowerTorso")
    return c.surf(part, P, paint, splits=splits, cap="strip", kind="solid", bump=1, tag=("torso", zs, gap(.5)))


def captain_nova(dressed):
    tone, blush = "#f2c3a2", "#e2606a"
    c = frame("captain-nova", dressed, tone, blush)

    def draw(f):
        f.eye(-1, .2, .02, .135, .13, "#19b88a", (.02, -.005), .28, .02, .2, .54, .026, tone, .08)
        f.stroke([(-.07, .2), (-.21, .27), (-.37, .22)], [.018, .028, .008], "#5a1430", .02)
        f.stroke([(.08, .22), (.22, .25), (.36, .2)], [.018, .026, .008], "#5a1430", .02)
        for k in range(3):
            f.ink("#b06048", f.aa(np.hypot(f.x + .25 + .05 * k, f.z + .13 + .02 * (k % 2)) - .009) * .8)
            f.ink("#b06048", f.aa(np.hypot(f.x - .24 - .05 * k, f.z + .14 - .02 * (k % 2)) - .009) * .8)
        f.glow(-.32, -.17, .1, .06, "#e8506a", .45)
        f.stroke([(-.02, -.12), (.02, -.145), (.055, -.125)], [.005, .013, .004], rgb(tone) * .6)
        f.mouth(.02, -.255, .3, -.005, -.12, .45, .4, .045, lip="#c23a58", gold=1)
    c.head(2.04, .53, .5, .5, .57, draw, 2.55, 2.55, .9, neck=(1.34, .15))
    c.ears(2.0, .13)
    c.nose(1.95, (.055, .05, .048))
    if not dressed:
        c.nude(1.5, AK, 1.4, LK, 1.75, (.3, -2.2, .7, .34, .34), hand=.15, unitard=True)
        return c

    wine, gold, teal, leather = "#a3163f", "#f4bc3c", "#19c9b4", "#4a2a1e"
    c.on("shirt")

    def shirt(q):
        L, W = q.L, q.W
        h = drape(q, 22, .9, .45, .05, .026, .1, .85, seed=3)
        col = weave(q, "#f3e8d4", .04, 4)
        v = (q.Y > L * .62) & (np.abs(q.X) < (q.Y - L * .62) * .42)
        col = over(col, skin_tone, v * 1.0)
        col = over(col, "#c8b89a", q.aa(np.abs(np.abs(q.X) - (q.Y - L * .62) * .42) - .02) * (q.Y > L * .6))
        for k in range(4):
            y = L * (.64 + .06 * k)
            wd = (y - L * .62) * .42
            for s in (-1, 1):
                d, _ = q.seg(-wd, y, wd, y + s * L * .055)
                col = over(col, leather, q.aa(d - .007))
        col, h = stitch(q, col, h, 0, 0, 0, L * .6, "#a8977a")
        return col, h
    skin_tone = tone
    c.torso(.05, 1.43, .02, shirt, 14, 28, rim=(False, True))
    c.on("body")
    hand(c, 1, .155, skin(tone, blush), share="skin")
    hand(c, -1, .155, skin(tone, blush), share="skin")

    c.trousers(.1, [(-.2, .2, .23), (.2, .22, .25), (.8, .14, .16), (1.0, .14, .16), (1.3, .13, .15), (1.62, .11, .12)], 1.3,
               jeans_hip("#23314f", "#4a5c86", gold, seed=7, fly=False), tech_leg("#23314f", "#7d8fbd", None, .5, 9, .5), rings=16, segs=16)

    # tall boots
    c.on("shoes")
    hide = hard(leather, .35, .45, lines=[(-.25, 0, -.25, 1), (.25, 0, .25, 1)], seed=21)
    for s in (1, -1):
        c.limb("Leg", .9, 1.62, [(.9, .19, .21), (1.1, .165, .19), (1.45, .15, .17), (1.62, .14, .16)], hide, rings=10, segs=16, sides=(s,),
               rim=(True, True))
        c.limb("Leg", .84, 1.02, [(.84, .25, .27), (1.02, .2, .22)], hard("#6b3d28", .3, .5, lines=[(-.5, .65, .5, .65)], seed=22), rings=4, segs=18,
               sides=(s,), rim=(True, True))
        for x in (1.16, 1.42):
            thigh_strap(c, s, x, .185 - .02 * (x > 1.3), "#2a160e", gold)
    boot(c, .28, -2.2, .7, .38, .46, leather, "#22160f", "#6b3d28")

    def coat(q):
        L, W = q.L, q.W
        h = drape(q, 34, 1.25, .8, .07, .03, .0, .7, jitter=.3, seed=8) + drape(q, 18, .5, .4, .05, .022, .55, .9, seed=9)
        col = weave(q, wine, .07, 6)
        inner = q.u > .5
        lining = over(weave(q, "#12696a", .05, 7), teal, (((q.X + q.Y) % .2 < .02) | ((q.X - q.Y) % .2 < .02)) * .55)
        u = np.where(inner, 1 - q.u, q.u) * 2  # 0..1 around the outer face, mirrored for the lining
        hemd = q.Y
        col = over(col, lining, inner * 1.0)
        for d, w_ in ((hemd - .09, .035), (np.minimum(u, 1 - u) * W / 2 - .09, .032)):
            col = over(col, gold, q.aa(np.abs(d) - w_) * (~inner))
            col = over(col, "#6a0c28", q.aa(np.abs(np.abs(d) - w_) - .008) * (~inner))
            h = h + .012 * ss(.01, -.01, np.abs(d) - w_)
        col, h = stitch(q, col, h, -W / 2, .17, W / 2, .17, gold)
        for x in (-.125, .125):
            h = seam(q, h, x * W, 0, x * W, L)
        return col, h

    def hem(a):
        base = -1.22 - .42 * math.sin(a / 2) ** 2 * (a > .1)  # longest behind
        if a > math.pi:
            base = -1.5 + .95 * min(1, (a - math.pi) / 1.8)
        return base + .09 * abs(math.sin(a * 5))
    c.on("coat")
    long_coat(c, 1.37, hem, coat, .1, .34, gap=lambda z: .5 + .5 * float(ss(.2, -1.2, z)) + .06 * float(ss(.9, 1.35, z)))
    c.limb("Arm", -.13, 1.12, [(-.13, .09, .1), (0, .18, .19), (.35, .165, .175), (.66, .13, .14), (.95, .16, .17), (1.12, .17, .18)],
           sleeve(wine, wine, 11, 1.4, 0), off=.03, rings=17, segs=16, bump=1.2)
    for s in (1, -1):
        c.limb("Arm", .96, 1.18, [(.96, .2, .21), (1.18, .24, .25)],
               hard("#6a0c28", .2, .1, lines=[(-.5, .5, .5, .5)], bolts=[(.25 * s, .5), (.14 * s, .5), (.36 * s, .5)],
                    glows=[(-.5, .9, .5, .9, gold, .022)], edge=False), rings=4, segs=18, sides=(s,), rim=(True, True))
        for x, r in ((.0, .0),):
            p = limb_point(c, s, "Arm", .02) + (s * .07, 0, .14)
            c.ball(side_name(s) + "UpperArm", p, (.24, .24, .09), metal(gold), 16, 9, rot(y=s * .4), 2.6)
            for a in np.linspace(-1.3, 1.3, 9):
                q_ = p + (s * .21 * math.cos(a), .21 * math.sin(a), -.06)
                c.tube(side_name(s) + "UpperArm", [q_, q_ + (s * .05, 0, -.16)], [.025, .018], metal(gold), 6, share="tassel")
    shell(c, "UpperTorso", lambda z, a, o: np.stack([(.33 + o) * np.cos(a), .04 + (.31 + o) * np.sin(a), z + .2 * np.clip(np.sin(a), -.2, 1)], 1),
          np.linspace(1.26, 1.56, 4), (.75, TAU - .75), hard(wine, .1, 0, glows=[(-.5, .9, .5, .9, gold, .018)], edge=False), .08, .06, 24,
          flare=lambda t: .12 * t)
    for s in (1, -1):
        for z in (.5, .76, 1.02):
            p = np.array(c.front(s * .3, z)) + (0, -.06, 0)
            c.ball("UpperTorso", p, (.05, .035, .05), metal(gold), 10, 6, share="button")

    c.on("belt")
    band(c, "LowerTorso", .05, .26, .15, hard(leather, .3, .5, lines=[(-.5, .2, .5, .2), (-.5, .8, .5, .8)], bolts=[(x / 14, .5) for x in (-6, -4, -2, 2, 4, 6)]),
         .06, (-math.pi + .02, math.pi - .02), 3, 30)
    slab(c, "LowerTorso", (0, -.46, .16), (.3, .1, .26), hard(gold, .7, .2, plates=[(0, .5, .2, .55, "#19c9b4", .02)]), .05)
    tree = c.bvh(("LowerTorso",))
    pts = []
    for t in np.linspace(0, 1, 11):
        p = c.front(.42 - .84 * t, .34 - .36 * t, tree=tree)
        pts.append(np.array(p) + (0, -.05, 0))
    c.tube("LowerTorso", pts, .055, hard("#6b3d28", .3, .4, edge=False), 8, flat=.45, up=(0, -1, 0))
    p = limb_point(c, -1, "Leg", .5) + (-.22, -.1, 0)
    slab(c, "RightUpperLeg", p, (.18, .24, .42), hard(leather, .3, .5, plates=[(0, .7, .25, .3, "#6b3d28", .012)], bolts=[(0, .7)]), .06, taper=1.2)
    c.tube("RightUpperLeg", [p + (0, -.02, .16), p + (-.02, -.08, .34), p + (-.03, -.2, .36)], [.06, .065, .05], metal("#8a92a8"), 10)
    thigh_strap(c, -1, .52, .235, "#2a160e", gold)

    c.on("eye-patch")
    p, n = c.head_point(math.atan2(.2, .5), 2.07, .035)
    R = rot(z=math.atan2(n[0], -n[1]))

    def lens(q):
        q.gloss, q.shade = .45, .6
        d = q.P - p
        x, z = (d @ R)[..., 0], d[..., 2]
        r = np.hypot(x, z)
        col = q.flat("#9aa2b8") * (1 + q.grain(.04)[..., None])
        col = over(col, "#23212c", q.aa(r - .12))
        col = over(col, gold, q.aa(np.abs(r - .125) - .012))
        col = over(col, "#ff2d3f", q.aa(r - .065))
        col = over(col, "#ffd0c0", q.aa(r - .025))
        col = over(col, "#ff2d3f", np.exp(-(r / .12) ** 2) * .4)
        col = over(col, "#ffffff", q.aa(np.hypot(x + .03, z - .03) - .012))
        col = over(col, "#23212c", q.aa(np.abs(np.abs(x) - np.abs(z)) - .006) * (r > .08) * (r < .115))
        return col, -q.aa(np.abs(r - .09) - .008) * .008
    c.ball("Head", p, (.16, .06, .16), lens, 22, 14, R, 2.8, scale=2.6)
    torus(c, "Head", p + R @ (0, -.05, 0), .085, .085, .022, metal("#c9cfdd"), 18, R=R @ rot(x=1.5708))
    strap = []
    for a in np.linspace(0, TAU, 30, endpoint=False):
        z = 2.07 + .24 * math.sin(a + .25) - .03
        strap.append(c.head_point(a, z, .045)[0])
    c.tube("Head", strap, .026, plain("#23212c", .2), 6, closed=True)
    c.on("body")

    # wild mane with a tall crest
    scalp(c, "#5a0c3a", None, .62, -.35, cuts=False)
    lock = strand("#ff3f6a", "#ffb03a", "#4a0636")
    roots = []
    for az, hf, up, ln in ((0.0, .74, .85, .62), (0.0, .92, 1.0, .75), (math.pi, .95, 1.0, .78), (math.pi, .76, .8, .72), (math.pi, .52, .4, .7)):
        back = -math.cos(az)
        for s in (-.14, 0, .14):
            roots.append((az + s, hf, (s * 1.4, -.45 if back < 0 else .55 * back + .25, up), ln, .15))
    for az in np.linspace(1.35, 2 * math.pi - 1.35, 13):
        roots.append((az, .46, (.75 * math.sin(az), -.75 * math.cos(az), -.15), .95 + .35 * (abs(az - math.pi) < 1), .17))
    for az in np.linspace(1.6, 2 * math.pi - 1.6, 9):
        roots.append((az, .08, (.55 * math.sin(az), -.55 * math.cos(az), -.55), .85, .15))
    for az, hf, way, ln in ((.55, .72, (.8, -.35, .15), .6), (-.45, .75, (-.8, -.35, .2), .55), (-.85, .62, (-.6, -.25, -.4), .9),
                            (.95, .6, (.6, -.2, -.4), .75)):
        roots.append((az, hf, way, ln, .12))
    locks(c, lock, roots, sag=1.0, seed=6)

    c.on("cutlass")
    g = np.array(c.grip(-1)) + (0, -.05, .04)
    f = unit(np.array((-.3, -.62, .72)))
    side = unit(np.cross(f, (1, 0, 0)))
    c.tube("RightHand", [g - f * .24, g + f * .16], .065, hard("#2a160e", .2, .2, lines=[(-.5, x, .5, x) for x in (.25, .5, .75)]), 10)
    c.ball("RightHand", g - f * .28, .085, metal(gold), 12, 8)
    torus(c, "RightHand", g + f * .19, .17, .1, .032, metal(gold), 20, R=np.array((np.cross(side, f), side, f)).T)
    path = [g + f * (.2 + 1.25 * t) + side * (.22 * t * t) for t in np.linspace(0, 1, 12)]
    width = [.1, .13, .13, .135, .14, .145, .15, .155, .15, .125, .08, .008]

    def plasma(q):
        q.shade = .15
        k = np.abs(np.sin(q.u * TAU))
        col = over(q.flat("#1ee6ff"), "#e8ffff", ss(.55, .95, k) * .0 + np.exp(-((q.u % .5 - .25) / .1) ** 2))
        col = over(col, "#8a5bff", np.clip(q.noise(.08, .18, 4, 2) - .55, 0, 1) * 1.8)
        return np.clip(col, 0, 1), q.zero
    c.tube("RightHand", path, width, plasma, 10, flat=.22, up=tuple(side), ao=False)
    c.tube("RightHand", [p_ - side * w * .24 for p_, w in zip(path[:-1], width[:-1])], .032, hard("#3a3f52", .6, .3, edge=False), 8)
    c.on("body")
    return c


# ==================================================================== android-iris
def android_iris(dressed):
    tone, blush, glow, violet = "#e9e6ee", "#e79ab8", "#27e6ff", "#8a6cff"
    c = frame("android-iris", dressed, tone, blush, density=240)

    def seams(P, N):
        x, y, z = P[..., 0], P[..., 1], P[..., 2]
        return np.minimum.reduce([np.abs(z - .24), np.abs(z - .98 - .5 * np.abs(x)), np.abs(x) + 9 * (y > 0) + 9 * (z > .95) + 9 * (z < .24)])

    def porcelain(q, col, h):
        q.gloss = .3
        d = seams(q.P, q.N)
        col = col * (1 - .4 * np.exp(-(d / .008) ** 2))[..., None]
        return col, h - .012 * np.exp(-(d / .01) ** 2)

    def draw(f):
        q = f.c
        q.gloss = .2
        for s in (-1, 1):
            f.eye(s, .205, -.02, .14, .165, "#19cfe8", (0, 0), .14, .0, .03, .64, .024, tone, .08, .46, star=False)
            r = np.hypot(f.x - s * .205, f.z + .02)
            f.ink("#d8ffff", f.aa(np.abs(r - .068) - .004) * f.aa(f.ell(s * .205, -.02, .13, .13)) * .9)
            for k in range(8):
                a = k * math.pi / 4
                f.ink("#d8ffff", f.aa(np.hypot(f.x - s * .205 - .068 * math.cos(a), f.z + .02 - .068 * math.sin(a)) - .009))
            f.stroke([(s * .08, .2), (s * .21, .245), (s * .35, .2)], [.008, .016, .005], "#5b4a86")
            f.glow(s * .32, -.19, .1, .055, "#ff7fae", .42)
        f.mouth(0, -.29, .17, -.006, -.05, 0, 0, .018, lip="#d9789c")
        seam_ = []
        for s in (-1, 1):
            seam_.append(f.stroke_poly([(s * .5, .02), (s * .33, -.14), (s * .27, -.3), (s * .12, -.5)], [.006, .006], "#8d88a8"))
        f.stroke_poly([(0, .5), (0, .3)], [.006, .006], "#8d88a8")
        f.stroke_poly([(.34, -.15), (.42, -.2), (.42, -.31)], [.009, .009], glow)
        f.ink(glow, f.aa(np.hypot(f.x - .42, f.z + .32) - .022))
        f.stroke_poly([(-.1, .36), (0, .31), (.1, .36)], [.008, .008], glow)
    c.head(2.04, .54, .5, .5, .57, draw, 2.5, 2.5, .88, neck=(1.34, .12))
    c.nose(1.95, (.042, .042, .036), amount=.4)
    if not dressed:
        c.nude(1.5, AK, 1.4, LK, 1.75, (.3, -2.2, .7, .34, .34), hand=.15, unitard=True, under="#3b3560", torso_fn=porcelain)
        return c

    shellp = lambda **kw: hard(tone, .6, 0, edge=False, **kw)  # noqa: E731
    joint = hard("#4a4660", .5, .15, lines=[(-.5, .5, .5, .5)], edge=False)
    c.on("body")
    c.torso(-.05, 1.43, -.01, skin(tone, blush, porcelain), 10, 24, rim=(False, False))
    for i, z in enumerate((1.4, 1.47, 1.54)):
        torus(c, "Head", (0, .04, z), .128, .128, .022, joint if i != 1 else lamp(glow), 16, share=f"neck{i}")
    for s in (1, -1):
        side = side_name(s)
        hand(c, s, .15, hard(tone, .55, 0, lines=[(-.5, .45, .5, .45)], edge=False), share="pore")
        c.limb("Arm", .9, 1.19, [(.9, .1, .105), (1.19, .085, .09)], shellp(glows=[(0, .15, 0, .85, glow, .01)]), rings=4, segs=12, sides=(s,), rim=(True, True))
        c.ball(side + "Hand", limb_point(c, s, "Arm", 1.23), .085, joint, 10, 7, share="wristj")
        # legs: two porcelain shells around a dark knee ball
        c.limb("Leg", -.1, .72, [(-.1, .18, .2), (.2, .2, .215), (.72, .125, .14)],
               shellp(lines=[(-.5, .72, .5, .72), (.25 * s, 0, .25 * s, 1)], glows=[(.25 * s - .04, .2, .25 * s - .04, .66, glow, .01)]), rings=10, segs=16,
               sides=(s,), rim=(True, True))
        c.ball(side + "LowerLeg", limb_point(c, s, "Leg", .8), .125, joint, 14, 10, share="knee")
        torus(c, side + "LowerLeg", limb_point(c, s, "Leg", .8) + (0, -.115, 0), .055, .055, .016, lamp(glow), 14, R=rot(x=1.5708), share="kneering")
        c.limb("Leg", .9, 1.62, [(.9, .13, .145), (1.08, .15, .175), (1.62, .085, .1)], shellp(lines=[(0, 0, 0, 1)]), rings=8, segs=16, sides=(s,),
               rim=(True, True))

    navy, deep = "#2c2862", "#1c1a45"

    def circuit(q, col):
        for pts in (((-.06, .62), (-.06, .8), (-.14, .88)), ((.06, .46), (.17, .56), (.17, .74)), ((-.17, .18), (-.17, .42), (-.06, .52)),
                    ((.06, .14), (.06, .34))):
            for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
                d, _ = q.seg(x0 * q.W, y0 * q.L, x1 * q.W, y1 * q.L)
                col = glow_mark(q, col, d, glow, .01)
            x, y = pts[-1]
            col = glow_mark(q, col, np.abs(np.hypot(q.dx(x * q.W), q.Y - y * q.L) - .03), glow, .008)
        return col

    def suit(q):
        col = weave(q, navy, .04, 3)
        h = drape(q, 12, .6, .4, .045, .015, .1, .6, seed=5)
        col = circuit(q, col)
        h = seam(q, h, 0, 0, 0, q.L)
        for y in (.9, .06):
            d = np.abs(q.Y - q.L * y)
            col = over(col, "#c9c6e8", q.aa(d - .03))
        q.gloss = .25
        return col, h
    c.on("top")
    c.torso(.14, 1.28, .025, suit, 14, 30)
    c.on("bottom")
    flare_ = [(-.42, .53, .41, .43, 2.4), (-.1, .48, .36, .38, 2.5), (.2, .41, .3, .32, 2.5)]

    def skirt(q):
        t = (q.u * 18) % 1
        col = weave(q, deep, .04, 4)
        col = over(col, "#3f37a0", (t > .5) * .55)
        col = col * (1 - .3 * (t < .07))[..., None]
        col = glow_mark(q, col, np.abs(q.Y - .09), glow, .012)
        col = over(col, "#c9c6e8", q.aa(np.abs(q.Y - q.L + .12) - .05))
        q.gloss = .3
        return col, ss(0, 1, t) * .022
    c.torso(-.4, .22, .03, skirt, 7, 54, keys=flare_, rim=(True, True))
    c.on("belt")
    band(c, "LowerTorso", .14, .24, .075, hard("#c9c6e8", .6, 0, glows=[(x / 16, .5, x / 16 + .02, .5, violet, .012) for x in range(-7, 8, 2)], edge=False),
         .05, (-math.pi + .02, math.pi - .02), 3, 30)

    # translucent-look raincoat: the suit's circuit glow is repeated faintly on the film so it reads as see-through
    def film(q):
        L, W = q.L, q.W
        h = drape(q, 30, 1.2, .7, .06, .032, .0, .75, jitter=.35, seed=12) + drape(q, 16, .5, .4, .045, .022, .55, .9, seed=13)
        t = ss(.0, 1.0, q.noise(.55, .5, 14, 2) * 1.6 - .3)[..., None]
        col = rgb("#9fd8ff") * (1 - t) + rgb("#d3b4ff") * t
        col = over(col, "#5a55a8", ss(.5, .75, q.noise(.35, .7, 15, 2)) * .4)
        col = col * (1 + q.grain(.015)[..., None])
        glint = np.abs(q.noise(.14, .7, 16, 2) - .5)
        col = over(col, "#ffffff", np.clip(1 - glint * 16, 0, 1) * .75)
        u = np.where(q.u > .5, 1 - q.u, q.u) * 2
        for d, w_ in ((q.Y - .07, .032), (np.minimum(u, 1 - u) * W / 2 - .06, .028)):
            col = over(col, "#f8fbff", q.aa(np.abs(d) - w_))
            col = over(col, "#5550a0", q.aa(np.abs(np.abs(d) - w_) - .006))
            h = h + .014 * ss(.01, -.01, np.abs(d) - w_)
        col, h = stitch(q, col, h, -W / 2, .135, W / 2, .135, "#6a64b8")
        for x in (-.125, .125):
            d, _ = q.seg(x * W - .09, L * .42, x * W + .09, L * .42)
            h = h + .02 * np.exp(-(d / .025) ** 2)
            col = over(col, "#5550a0", q.aa(d - .012))
        q.gloss, q.shade = .75, .8
        return col, h
    c.on("raincoat")
    long_coat(c, 1.34, lambda a: -.98 - .14 * math.sin(a / 2) ** 2, film, .12, .2, rings=22, gap=lambda z: .62 + .25 * float(ss(.4, -.9, z)))

    def film_sleeve(q):
        col, h = film(q)
        return col, h + stacks(q, q.L * .8, .08, .035, 5, .05, 3)
    c.limb("Arm", -.13, 1.0, [(-.13, .09, .1), (0, .18, .19), (.4, .16, .17), (.75, .17, .18), (1.0, .2, .21)], film_sleeve, off=.015, rings=16, segs=18,
           bump=1.2, rim=(False, True))
    for s in (1, -1):
        torus(c, side_name(s) + "LowerArm", limb_point(c, s, "Arm", .99), .19, .2, .026, hard("#f2f7ff", .6, 0, edge=False), 18, R=rot(y=-.22 * s), share="hemc")
    shell(c, "UpperTorso", lambda z, a, o: np.stack([(.3 + o) * np.cos(a), .05 + (.28 + o) * np.sin(a), z + .12 * np.sin(a)], 1),
          np.linspace(1.28, 1.52, 4), (.8, TAU - .8), film, .07, .05, 24, flare=lambda t: .09 * t)
    for z in (1.08, .86, .64):
        for s in (-1,):
            p = np.array(c.front(s * .34, z)) + (0, -.12, 0)
            c.ball("UpperTorso", p, (.045, .03, .045), lamp(violet), 10, 6, share="snap")
    c.on("shoes")
    for s in (1, -1):
        c.limb("Leg", 1.28, 1.64, [(1.28, .17, .19), (1.45, .13, .15), (1.64, .12, .14)], hard("#8a6cff", .7, 0, glows=[(-.5, .1, .5, .1, glow, .016)], edge=False),
               rings=8, segs=16, sides=(s,), rim=(True, True))
    c.on("body")
    boot(c, .29, -2.2, .68, .37, .46, "#8a6cff", "#f2f7ff", "#27e6ff", glow=True)

    # blunt bob: a hanging curtain with a straight edge, a crown and straight bangs
    def gloss_hair(q):
        s = q.noise(.016, q.L * 1.5, 5) * .6 + q.noise(.05, q.L, 9) * .4
        z = q.P[..., 2]
        col = q.flat("#2b1f5c") * (.65 + .75 * s[..., None])
        col = over(col, "#8f6cff", np.exp(-((z - 2.36 - .05 * s) / .07) ** 2) * .85)
        col = over(col, "#d9c8ff", np.exp(-((z - 2.37 - .08 * s) / .025) ** 2) * (s > .5) * .7)
        col = over(col, glow, ss(1.82, 1.62, z + .09 * s))
        q.gloss = .3
        return np.clip(col, 0, 1), s * .014
    c.on("hair")
    cz, rz = 2.04, .57
    brow = cz + .24
    shell(c, "Head", head_at(c, cz), np.linspace(cz - .48, brow + .06, 10), lambda t: (1.0 + .12 * (1 - t), TAU - 1.0 - .12 * (1 - t)), gloss_hair,
          .15, .11, 30, flare=lambda t: .06 * (1 - t) ** 2 - .01, bump=1)
    a = ring_angles(32)
    P = [c.head_ring(brow, a, .03)]
    P += [c.head_ring(z, a, .1) for z in np.linspace(brow, cz + rz * .97, 6)]
    top = P[-1].mean(0)
    P += [top + (P[-1] - top) * k + (0, 0, d) for k, d in ((.55, .04), (.08, .055))]
    c.surf("Head", P, gloss_hair, kind="solid", bump=1)
    shell(c, "Head", head_at(c), np.linspace(cz + .2, cz + .34, 4), (-1.05, 1.05), gloss_hair, .125, .09, 26, bump=1)
    c.on("headset")
    for s in (1, -1):
        p = np.array((s * .69, -.04, cz - .03))
        c.ball("Head", p, (.07, .17, .17), shellp(lines=[(-.5, .5, .5, .5)]), 16, 10, n=2.6)
        torus(c, "Head", p + (s * .065, 0, 0), .1, .1, .022, lamp(glow), 18, R=rot(y=1.5708), share="earring")
        c.tube("Head", [p + (0, .04, .14), p + (s * .03, .2, .42)], [.03, .006], shellp(), 8, flat=.4, share="fin")
    c.on("body")
    return c


GENRE = "Sci-Fi"
CAST = {"neon-vex": neon_vex, "astro-juno": astro_juno, "bolt-3000": bolt_3000, "zorp": zorp, "mech-trooper-kai": mech_trooper_kai,
        "captain-nova": captain_nova, "android-iris": android_iris}
