"""Anime originals. Each function takes dressed=True for the full look, False for the plain body."""
import math

import numpy as np
from fabric import *  # noqa: F403
from figure import Figure, ring_angles, sided
from kit import V, interp, over, rgb, ss, unit
from wardrobe import *  # noqa: F403


class Hero(Figure):
    """Figure whose props follow one bone; positional limb weights would bend a long weapon in half."""

    def __init__(self, *a):
        super().__init__(*a)
        self.pinned = {}

    def pin(self, part, bone, build):
        start = len(self.parts[part][0])
        build()
        for v in self.parts[part][0][start:]:
            self.pinned[id(v)] = bone

    def weights(self, part, p):
        bone = self.pinned.get(id(p))
        return {bone: 1.0} if bone else super().weights(part, p)

    # Coarser round shapes keep the layered outfits inside the 20,000 triangle budget.
    def ball(self, part, c, r, paint, segs=14, rows=9, *shape, **kw):
        return super().ball(part, c, r, paint, round(segs * .8) if segs > 9 else segs, round(rows * .8) if rows > 6 else rows, *shape, **kw)

    def limb(self, kind, a, b, keys, paint, off=0.0, rings=12, segs=16, **kw):
        if self.dressed:
            rings, segs = max(5, round(rings * .7)), min(segs, 14)
        super().limb(kind, a, b, keys, paint, off, rings, segs, **kw)


# ------------------------------------------------------------------------ bodies
BOY = dict(
    keys=[(-.42, .42, .29, .31, 2.6), (-.12, .44, .31, .33, 2.6), (.38, .4, .28, .3, 2.6), (.82, .49, .33, .33, 2.7), (1.14, .55, .32, .33, 2.7),
          (1.36, .42, .26, .29, 2.4), (1.5, .19, .18, .2, 2)],
    waist=.42, neck=1.5, arm=((.55, 0, 1.19), .22, .64, 1.2), leg=((.24, 0, -.22), .045, .82, 1.62),
    ak=[(-.15, .08, .09), (0, .16, .17), (.2, .155, .165), (.66, .12, .125), (1.2, .09, .095), (1.34, .09, .095)],
    lk=[(-.2, .2, .22), (.15, .21, .24), (.82, .14, .15), (1.62, .095, .11), (1.76, .095, .11)],
    head=(2.1, .6, .56, .56, .63), neckrod=(1.34, .15), ear=2.05, floor=-2.12, hand=.17)
GIRL = dict(
    keys=[(-.45, .44, .32, .37, 2.4), (-.15, .47, .34, .39, 2.4), (.25, .34, .26, .27, 2.3), (.7, .41, .32, .29, 2.4), (.95, .43, .3, .3, 2.5),
          (1.14, .32, .23, .25, 2.3), (1.26, .15, .15, .16, 2)],
    waist=.25, neck=1.26, arm=((.43, 0, 1.0), .3, .55, 1.03), leg=((.23, 0, -.25), .035, .72, 1.45),
    ak=[(-.14, .06, .07), (0, .12, .128), (.55, .095, .1), (1.03, .075, .08), (1.16, .075, .08)],
    lk=[(-.2, .2, .23), (.1, .215, .25), (.72, .135, .145), (1.45, .095, .105), (1.6, .095, .105)],
    head=(1.92, .62, .57, .57, .65), neckrod=(1.12, .13), ear=1.83, floor=-1.98, hand=.145)


def hero(slug, dressed, b, tone, blush, draw):
    c = Hero(slug, dressed, tone, blush, 235)
    c.b = b
    c.set_torso(b["keys"], b["waist"], b["neck"], .16)
    c.set_limb("Arm", *b["arm"], .13)
    c.set_limb("Leg", *b["leg"], .14)
    cz, rx, rf, rb, rz = b["head"]
    c.head(cz, rx, rf, rb, rz, draw, 2.4, 2.5, .9, neck=b["neckrod"], segs=28, rows=18)
    c.ears(b["ear"], .125)
    p, _ = c.head_point(0, cz - .15)
    c.ball("Head", p + np.array((0, .005, 0)), (.034, .03, .028), skin(tone, blush, amount=.4), 8, 5, ao=False)
    return c


def plain_body(c):
    b = c.b
    c.nude(b["neck"] + .04, b["ak"], b["arm"][3] + .1, b["lk"], b["leg"][3] + .12,
           (b["leg"][0][0] + .07, b["floor"], .7, .36, .32), hand=b["hand"], unitard=b is GIRL, z_low=b["keys"][0][0] - .05)
    return c


def anime_eyes(f, iris, tone, x=.245, z=-.03, rx=.155, rz=.165, lid=.16, tilt=.0, look=(0, 0), lash=.027, low=.02):
    for s in (1, -1):
        f.eye(s, x, z, rx, rz, iris, (look[0], look[1]), lid, low, tilt, .76, lash, tone, .075, .46)


def brows(f, z, color, inner=0.0, outer=0.0, w=.022, x0=.11, x1=.39):
    for s in (1, -1):
        f.stroke([(s * x0, z + inner), (s * (x0 + x1) / 2, z + .045 + (inner + outer) / 2), (s * x1, z + outer)], [w * .8, w, .004], color, .012)


def blushes(f, color="#ff5f7f", a=.45, z=-.24, x=.36):
    for s in (-1, 1):
        f.glow(s * x, z, .11, .055, color, a)
        for k in range(3):
            f.stroke_poly([(s * (x - .06 + .05 * k), z - .02), (s * (x - .03 + .05 * k), z + .025)], [.004, .006], "#e0637a")


# ------------------------------------------------------------------------ paint
def fab(base, seed=0, folds=1.0, fx=None, gloss=0.0, lining=None, amount=.035, coat=False):
    """Woven cloth with folds. fx(c, col, h) adds pattern and trim in world or surface coordinates."""
    def paint(c):
        h = drape(c, 9, .5, .5, .055, .016 * folds, .05, .95, seed=seed) + drape(c, 6, 1.3, .65, .07, .013 * folds, .1, .9, seed=seed + 3)
        col = weave(c, base, amount, seed)
        c.gloss = gloss
        if fx:
            col, h = fx(c, col, h)
        if lining is not None:
            col = over(col, weave(c, lining, .03), ((c.u if coat else c.v) > .515) * 1.0)
        return col, h
    return paint


def band(c, col, h, d, color, lift=.012, edge=True):
    """Raised trim wherever the signed distance d is negative, with a stitched border."""
    m = c.aa(d)
    col = over(col, rgb(color) * (1 + c.grain(.03, 3)[..., None]), m)
    h = h * (1 - m) + lift * m
    if edge:
        col = col * (1 - .3 * np.exp(-(d / .009) ** 2))[..., None]
        col = over(col, np.clip(rgb(color) * .55, 0, 1), c.aa(np.abs(d + .022) - .004) * ((c.X % .045) < .028) * .8)
    return col, h


def waves(c, col, h, mask, color, s=.15):
    """Overlapping half rings, the old sea-wave cloth print."""
    a, b = c.X / s, c.P[..., 2] / (s * .5)
    best = np.full(a.shape, 9.0)
    for j in (1, 0, -1):
        row = np.floor(b) + j
        cx = np.round(a - .5 * (row % 2)) + .5 * (row % 2)
        d = np.hypot(a - cx, (b - row) * .5)
        best = np.where((d < .55) & (best > 8), d, best)
    lines = ((np.abs(best - .5) < .05) | (np.abs(best - .32) < .04) | (np.abs(best - .14) < .04)) & (best < 8)
    col = over(col, color, lines * mask * .95)
    return col, h + lines * mask * .004


def flames(c, col, h, z0, height, outer, inner, n=11):
    z, x = c.P[..., 2], c.X
    t = x / c.W * n
    lick = z0 + height * (.35 + .65 * np.abs(np.sin(t * math.pi)) ** 2.2 * (.75 + .25 * np.sin(np.floor(t) * 2.7))) + .03 * np.sin(x * 22 + z * 14)
    col = over(col, outer, c.aa(z - lick))
    col = over(col, inner, c.aa(z - z0 - (lick - z0) * .55))
    col = over(col, "#fff1b8", c.aa(np.abs(z - lick) - .006) * .8)
    return col, h + c.aa(z - lick) * .006


def sparkle(c, col, color, size=.2, seed=0, r=.035, chance=.7):
    """Four-point stars scattered on a jittered grid."""
    g = np.random.default_rng(seed + 3)
    nx, ny = max(2, int(c.W / size)), max(1, int(c.L / size))
    for i in range(nx):
        for j in range(ny):
            if g.random() > chance:
                continue
            a = c.dx((i + .5 * (j % 2) + g.uniform(-.2, .2)) / nx * c.W - c.W / 2)
            b = c.Y - (j + .5 + g.uniform(-.2, .2)) / ny * c.L
            k = r * g.uniform(.6, 1.3)
            d = (np.sqrt(np.abs(a) / k) + np.sqrt(np.abs(b) / k) - 1) * k * .5
            col = over(col, color, c.aa(d))
    return col


def decal(c, col, h, img, cx, cz, w, back=False, lift=.012):
    """Art projected straight onto the front or back, placed in world studs."""
    a = np.asarray(img.convert("RGBA"), float) / 255
    ih, iw = a.shape[:2]
    hh = w * ih / iw
    u = (c.P[..., 0] - cx) * (-1 if back else 1) / w + .5
    v = .5 - (c.P[..., 2] - cz) / hh
    ok = (u > 0) & (u < 1) & (v > 0) & (v < 1) & ((c.N[..., 1] > .2) if back else (c.N[..., 1] < -.2)) & (c.u < .53)
    q = a[np.clip((v * ih).astype(int), 0, ih - 1), np.clip((u * iw).astype(int), 0, iw - 1)]
    m = q[..., 3] * ok
    thread = 1 + .14 * np.sin((c.P[..., 0] + c.P[..., 2]) * 210)
    return over(col, q[..., :3] * thread[..., None], m), h + m * lift


def edges(c):
    """Distance in studs from the two front edges of an open coat."""
    return np.minimum(np.minimum(np.abs(c.u), np.abs(c.u - .5)), np.abs(c.u - 1)) * c.C


def shiny(base, glitter=None, gloss=.6, fx=None, seed=0):
    def paint(c):
        c.gloss = gloss
        col, h = weave(c, base, .012, seed), (c.noise(.18, .18, seed, 2) - .5) * .008
        if glitter:
            g = c.noise(.018, .018, seed + 4)
            col = over(col, glitter, ss(.7, .82, g))
            col = over(col, "#ffffff", ss(.8, .86, c.noise(.02, .02, seed + 9)))
            col = sparkle(c, col, "#ffffff", .16, seed, .04, .5)
        if fx:
            col, h = fx(c, col, h)
        return col, h
    return paint


def wrap(base, seed=0, step=.085):
    """Cloth tape wound on a slant."""
    def paint(c):
        t = ((c.Y + c.X * .45) / step) % 1
        col = weave(c, base, .07, seed) * (.82 + .3 * np.sin(t * math.pi))[..., None]
        col = col * (1 - .45 * (t < .09))[..., None]
        return col, np.sin(t * math.pi) * .014
    return paint


def straw(base="#d9b66a"):
    def paint(c):
        x, y = c.u * c.W / .05, c.v * c.L / .045
        a = (np.floor(x) + np.floor(y)) % 2
        h = np.where(a > 0, np.sin((x % 1) * math.pi), np.sin((y % 1) * math.pi)) * .012
        col = weave(c, base, .1, 4) * (.78 + h * 22 + .1 * a)[..., None]
        for t in (.3, .62, .66):
            col = col * (1 - .3 * np.exp(-((c.v - t) / .012) ** 2))[..., None]
        return col, h
    return paint


def wood(base, seed=0):
    def paint(c):
        g = c.noise(.03, .5, seed, 2)
        col = weave(c, base, .04, seed) * (.72 + .55 * g)[..., None]
        c.gloss = .25
        return col, g * .008
    return paint


def hairc(base, tip, dark):
    return strand(base, tip, dark)


# ------------------------------------------------------------------------ geometry
def rot_to(axis):
    z = unit(np.array(axis, float))
    x = unit(np.cross((0, 1, 0) if abs(z[1]) < .9 else (0, 0, 1), z))
    return np.stack([x, np.cross(z, x), z], 1)


def lathe(c, part, at, prof, paint, axis=(0, 0, 1), segs=20, squash=1.0, **kw):
    """Solid of revolution. prof: (radius, height) from the bottom pole out and up to the top pole."""
    a = ring_angles(segs)
    R = rot_to(axis)
    P = [np.stack([r * np.cos(a), r * squash * np.sin(a), np.full(segs, z)], 1) @ R.T + np.array(at) for r, z in prof]
    return c.surf(part, P, paint, **{"kind": "solid", "bump": 0, **kw})


def slab(c, part, pts, y, d, paint, **kw):
    """Flat shape cut from a front-view outline (x, z), counter-clockwise."""
    p = np.array(pts, float)
    mid = p.mean(0)
    rows = []
    for k, dy in ((.86, d), (1, d * .55), (1, -d * .55), (.86, -d)):
        q = mid + (p - mid) * k
        rows.append(np.stack([q[:, 0], np.full(len(p), y + dy), q[:, 1]], 1))
    return c.surf(part, rows, paint, **{"kind": "solid", "bump": 0, **kw})


def star_pts(x, z, r, inner=.46, n=5, turn=math.pi / 2):
    return [(x + (r if i % 2 == 0 else r * inner) * math.cos(turn + i * math.pi / n), z + (r if i % 2 == 0 else r * inner) * math.sin(turn + i * math.pi / n))
            for i in range(2 * n)]


def curve(pts, n=12):
    """Smooth path through control points."""
    p = np.array(pts, float)
    p = np.concatenate([[2 * p[0] - p[1]], p, [2 * p[-1] - p[-2]]])
    out = []
    for t in np.linspace(0, len(p) - 3, n):
        i = min(int(t), len(p) - 4)
        u = t - i
        a, b, c_, d = p[i:i + 4]
        out.append(.5 * (2 * b + (c_ - a) * u + (2 * a - 5 * b + 4 * c_ - d) * u * u + (3 * b - a - 3 * c_ + d) * u ** 3))
    return np.array(out)


def ribbon(c, part, pts, w, paint, up=(0, -1, 0), thick=.022, n=12, taper=None, **kw):
    n = max(6, round(n * .65))
    path = curve(pts, n)
    rad = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(taper)), taper) * w if taper else np.full(n, w)
    c.tube(part, path, rad, paint, 6, flat=thick / w, up=up, **{"bump": .4, **kw})


def shell(c, part, rows, thick, paint, **kw):
    """Double-walled skirt or collar from outer rings given bottom to top."""
    outer = [np.array(r, float) for r in rows]
    inner = []
    for r in outer:
        d = (r - r.mean(0)) * (1, 1, 0)
        inner.append(r - unit(d) * thick)
    return c.surf(part, outer + inner[::-1] + [outer[0]], paint, cap=None, loop=True, kind="solid", **{"bump": .6, **kw})


def skirt(c, z_top, z_low, r_top, r_low, paint, pleats=12, amp=.06, segs=48, rows=4, part="LowerTorso", low_fn=None, thick=.035, y=.02):
    a = ring_angles(segs)
    out = []
    for i in range(rows):
        t = i / (rows - 1)  # 0 at the hem
        low = z_low + (low_fn(a) if low_fn else 0)
        z = low + (z_top - low) * t
        f = (1 - t) ** .8
        rx, ry = r_low[0] + (r_top[0] - r_low[0]) * t ** .75, r_low[1] + (r_top[1] - r_low[1]) * t ** .75
        wob = amp * f * np.sin((a - math.pi / 2) * pleats)
        out.append(np.stack([(rx + wob) * np.cos(a), y + (ry + wob) * np.sin(a), z + 0 * a], 1))
    return shell(c, part, out, thick, paint)


def sleeve_shape(c, s, a, b, keys, paint, kind="Arm", drop=None, wave=0, n=0, rings=12, segs=18, open_=True, bump=1.0):
    """Limb tube with a hanging pouch or pleats. drop: (distance, extra hang) pairs along the limb."""
    rings, segs = max(6, round(rings * .75)), min(segs, 26 if n else 16)
    side = "Left" if s > 0 else "Right"
    o, d, mid, end, _ = c.limbs[side + kind]
    o, d = np.array(o), np.array(d)
    Y = np.array((0, 1, 0))
    X = np.cross(Y, d)
    an = ring_angles(segs)

    def ring(x, k=1.0):
        r = interp(keys, x)
        hang = np.interp(x, *zip(*drop)) if drop else 0.0
        w = 1 + wave * np.sin((an - math.pi / 2) * n) * min(1, max(0, (x - a) / (b - a)) * 2) if n else 1.0
        p = o + d * x + Y * (r[2] if len(r) > 2 else 0) + (X * np.cos(an)[:, None] * r[0] + Y * np.sin(an)[:, None] * r[1]) * np.atleast_1d(w * k)[:, None]
        back = np.clip(.35 + .65 * np.sin(an), 0, 1) ** 1.5
        return p - np.array((0, 0, 1)) * (hang * k * back)[:, None]

    at = list(np.linspace(a, b, rings))
    P = [ring(x) for x in at]
    P.insert(0, ring(a, .7))
    at.insert(0, a)
    if open_:
        P += [ring(b, .86), ring(b - .16, .72)]
        at += [b, b]
    tip = side + ("Hand" if kind == "Arm" else "Foot")
    # A sleeve that stops short of the wrist must not hand its turned-in cuff to the hand mesh: alone, that cup is inside out.
    joints = [(mid, f"{side}Lower{kind}")] + ([(end, tip)] if b > end + .1 else [])
    part, splits = c._split(at, joints, f"{side}Upper{kind}")
    return c.surf(part, P, paint, splits=splits, side=-s, tag=((kind, side), at, None), limb_end=end + .1, bump=bump)


def limb_ring(c, side, kind, x, r, color, part, thick=.025, paint=None):
    o, d, *_ = c.limbs[side + kind]
    o, d = np.array(o), np.array(d)
    X, Y = np.cross((0, 1, 0), d), np.array((0, 1, 0))
    c.tube(part, [o + d * x + X * r[0] * math.cos(k) + Y * r[1] * math.sin(k) for k in np.linspace(0, 2 * math.pi, 14, endpoint=False)],
           thick, paint or metal(color), 5, closed=True)


def neck_ring(c, z, r, rad, paint, part="UpperTorso", n=20, dip=0.0, y=.02, **kw):
    c.tube(part, [(r * math.cos(k), y + r * .92 * math.sin(k), z - dip * max(0, -math.sin(k)) ** 2) for k in np.linspace(0, 2 * math.pi, n, endpoint=False)],
           rad, paint, 9, closed=True, **{"bump": 1, **kw})


def chest_path(c, pts, off=.035):
    tree = c.bvh(("UpperTorso", "LowerTorso"))
    return [np.array(c.front(x, z, tree=tree)) + (0, -off, 0) for x, z in pts]


def lapels(c, z_top, z_cross, color, trim, w=.085, spread=.19, off=.03, z_end=None):
    """Crossed kimono collar, left over right."""
    ze = z_end if z_end is not None else z_cross - .12
    for s, o in ((-1, off), (1, off + .025)):
        def fx(q, col, h, trim=trim):
            for u in (-.5, .5):
                col = over(col, trim, q.aa(np.abs(q.X - u * w * 2.1) - .018))
            return col, h
        pts = chest_path(c, [(s * spread, z_top - .02), (s * spread * .62, (z_top + z_cross) / 2), (0, z_cross), (-s * .13, ze)], o)
        pts = [np.array((s * spread * .9, .02, z_top + .08))] + pts
        ribbon(c, "UpperTorso", pts, w, fab(color, 5, .5, fx), thick=.028, n=14)


def boots(c, x, floor, L, W, H, paint, sole, turn=.14):
    prof = [(0, .9, .94, .93), (.04, 1.03, 1.04, 1.03), (.17, 1.03, 1.04, 1.03), (.19, .98, .98, .98), (.4, .95, .93, .96), (.55, .86, .76, .92),
            (.7, .78, .55, .88), (.85, .74, .42, .86), (1.0, .72, .38, .86), (1.02, .6, .3, .7)]
    for s in (1, -1):
        X, Y = c.foot_frame(s, x, turn)
        o = np.array((x * s, .02, floor))
        a = ring_angles(22)
        P = [o + X * (W / 2 * w * spow(np.cos(a), .8))[:, None] + Y * (np.where(np.sin(a) < 0, L * .64 * f, L * .36 * b) * spow(np.sin(a), .85))[:, None]
             + np.array((0, 0, H * z)) for z, w, f, b in prof]

        def p(q):
            col, h = paint(q)
            z = q.P[..., 2] - floor
            m = q.aa(z - H * .18)
            col = over(col, sole, m)
            col = col * (1 - .4 * np.exp(-((z - H * .18) / .012) ** 2))[..., None]
            col = over(col, "#ffffff", q.aa(np.abs(z - H * .14) - .006) * ((q.X % .05) < .03) * .5)
            return col, h * (1 - m) + m * .008 * np.sin(q.X * 2 * math.pi / .06)
        c.surf("LeftFoot" if s > 0 else "RightFoot", P, p, kind="solid", scale=1.3, bump=.6)


def spow(x, p):
    return np.sign(x) * np.abs(x) ** p


def sandals(c, floor, x, tone, wood_c, strap_c, high=False, L=.66, W=.36):
    """Bare or socked foot on a wooden sole with a thong."""
    lift = .17 if high else .07
    c.on("body")
    c.barefoot(x, floor + lift, L * .92, W * .88, .27)
    c.on("shoes")
    for s in (1, -1):
        part = "LeftFoot" if s > 0 else "RightFoot"
        X, Y = c.foot_frame(s, x, .16)
        o = np.array((x * s, .02, floor))
        a = ring_angles(20)

        def ring(z, k):
            return o + X * (W * .55 * k * spow(np.cos(a), .7))[:, None] + Y * (np.where(np.sin(a) < 0, L * .6, L * .4) * k * spow(np.sin(a), .7))[:, None] + (0, 0, z)
        z0 = lift - .055
        c.surf(part, [ring(z0, .92), ring(z0 + .012, 1), ring(lift, 1), ring(lift + .012, .94)], wood(wood_c, 3), kind="solid")
        for f in (-.24, .16):
            m = o - Y * L * f
            h = z0 if high else .02
            c.surf(part, [np.array([m + X * W * .5 * i + Y * .05 * j + (0, 0, z) for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]) for z in (0, h + .01)],
                   wood(wood_c, 5), kind="solid")
        toe = o - Y * L * .4 + (0, 0, lift + .14)
        for k in (-1, 1):
            c.tube(part, curve([o + X * k * W * .48 - Y * L * .02 + (0, 0, lift + .03), o + X * k * W * .28 - Y * L * .2 + (0, 0, lift + .19), toe], 8), .03,
                   fab(strap_c, 2, .3), 6)
    c.on("body")


def tail(c, ctrl, radii, paint, n=13, seed=0, share="tail", part="Head", core=True):
    """A bundle of locks around a core, for ponytails."""
    N = 10
    path = curve(ctrl, N)
    rad = np.interp(np.linspace(0, 1, N), np.linspace(0, 1, len(radii)), radii)
    if core:
        c.tube(part, path, rad * .72, paint, 8, share=share + "core")
    g = np.random.default_rng(seed)
    t = unit(np.gradient(path, axis=0))
    for i in range(n):
        a = 2 * math.pi * i / n + g.uniform(-.2, .2)
        end = g.uniform(.82, 1.12)
        pts = []
        for k in range(N):
            x = unit(np.cross((0, 1, .01), t[k]))
            y = np.cross(t[k], x)
            tw = a + k * .13
            off = (x * math.cos(tw) + y * math.sin(tw)) * rad[k] * (.68 + .5 * (k / (N - 1)) ** 3)
            pts.append(path[0] + (path[k] - path[0]) * (end if k > N * .6 else 1) + off)
        w = np.interp(np.linspace(0, 1, N), [0, .25, .7, 1], [.55, 1, .8, .06]) * max(radii) * .55
        c.tube(part, pts, w, paint, 5, flat=.55, share=share)


def locks(c, spec, paint, share="bang", sag=.7, flat=.35):
    """Hand-placed fringe: (azimuth, root height as a fraction, length, width, sideways sweep)."""
    cz, rz = c.h[0], c.h[4]
    for az, hz, ln, w, sweep in spec:
        p, nrm = c.head_point(az, cz + rz * hz, .06)
        side = unit(np.cross((0, 0, 1), nrm))
        c.clump(p, nrm * .32 + side * sweep + np.array((0, 0, -.62)), ln, w, sag, flat, share, paint, up=nrm, n=6)


def cord_bow(c, part, at, size, paint, up=(0, -1, 0), tails=1.0, droop=0.0):
    at = np.array(at, float)
    for s in (1, -1):
        ribbon(c, part, [at, at + (s * size * .55, -.02, size * .42 - droop), at + (s * size, 0, size * .12 - droop), at + (s * size * .62, -.01, -size * .24),
                         at + (s * .04, -.02, -.03)], size * .2, paint, up, .03, 16, [.45, 1, 1, 1, .45])
        if tails:
            ribbon(c, part, [at + (s * .03, .01, -.02), at + (s * size * .34, -.01, -size * .55 * tails), at + (s * size * .5, 0, -size * 1.15 * tails)],
                   size * .17, paint, up, .025, 9, [.55, .9, 1.2])
    c.ball(part, at + (0, -.02, 0), (size * .17, size * .13, size * .17), paint, 12, 8)


# ------------------------------------------------------------------------ ronin
def ronin_kaze(dressed):
    tone, blush = "#eab08a", "#c96a50"

    def draw(f):
        anime_eyes(f, "#d98a1f", tone, .24, -.02, .15, .12, .28, .09, (0, 0), .028, .08)
        brows(f, .15, "#141018", -.045, .03, .034)
        f.stroke([(.2, -.14), (.3, -.22), (.4, -.27)], [.004, .012, .003], "#a8463c")
        for k in (.25, .33):
            f.stroke_poly([(k - .01, -.21 - (k - .25) * .6), (k + .035, -.17 - (k - .25) * .6)], [.006, .003], "#a8463c")
        f.stroke([(-.09, -.31), (.03, -.325), (.15, -.27)], [.006, .015, .004], "#3a1712")
        f.stroke([(-.03, -.375), (.05, -.38)], [.008, .003], rgb(tone) * .65)

    c = hero("ronin-kaze", dressed, BOY, tone, blush, draw)
    if not dressed:
        return plain_body(c)
    indigo, deep, red, cream = "#2b4a86", "#1b2b52", "#c23a30", "#f2e8d2"
    c.hands(.175)

    def top_fx(q, col, h):
        z = q.P[..., 2]
        return waves(q, col, h, q.aa(z - .62) * .9, "#8fb4e0")
    c.on("shirt")
    c.torso(.2, 1.46, .045, fab(indigo, 2, 1.2, top_fx), 11, 26)
    lapels(c, 1.45, .78, cream, red, .075, .2, .04, .46)
    lapels(c, 1.45, .7, deep, "#d8b35a", .06, .3, .05, .46)
    for s in (1, -1):
        def cuff(q, col, h, s=s):
            o, d, *_ = c.limbs[("Left" if s > 0 else "Right") + "Arm"]
            x = (q.P - np.array(o)) @ np.array(d)
            col, h = waves(q, col, h, q.aa(.66 - x), "#8fb4e0")
            return band(q, col, h, .96 - x, red)
        sleeve_shape(c, s, -.12, 1.06, [(-.12, .1, .11), (.06, .21, .2), (.45, .22, .23), (1.06, .3, .31)], fab(indigo, 7 + s, 1.3, cuff),
                     drop=[(-.12, 0), (.45, .06), (1.06, .42)], rings=13, segs=20)
        side = "Left" if s > 0 else "Right"
        o, d, *_ = c.limbs[side + "Arm"]
        c.limb("Arm", .82, 1.24, BOY["ak"], wrap(cream, 3), off=.02, rings=6, sides=(s,))

    def pleats(q, col, h):
        t = (q.X / q.C * 7) % 1
        fold = ss(0, .75, t) * .045 - (t > .9) * .012
        col = col * (1 - .34 * ((t > .88) | (t < .05)))[..., None]
        z = q.P[..., 2]
        for k in np.linspace(-.5, .5, 9):
            col = over(col, "#8b8794", q.aa(np.abs(q.X / q.C - k) * q.C - .004) * .35)
        return col, h + fold
    hak = [(-.2, .21, .25), (.12, .24, .29), (.7, .25, .28), (1.2, .29, .3), (1.55, .33, .33, -.01), (1.66, .32, .33, -.01)]
    hp = fab("#45424e", 11, .9, pleats)
    c.trousers(.26, hak, 1.62, hp, hp, rings=13, segs=22, start=-.2)

    c.on("belt")
    obi = fab(red, 4, .5, lambda q, col, h: (sparkle(q, col, "#f0c96a", .17, 2, .04, 1.0), h))
    c.torso(.19, .46, .085, obi, 6, 30)
    for z in (.27, .38):
        c.tube("LowerTorso", c.torso_ring(z, .1, 30), .018, fab(cream, 1, .1), 6, closed=True)
    knot = chest_path(c, [(-.2, .31)], .1)[0]
    cord_bow(c, "LowerTorso", knot, .22, fab(red, 6, .4), tails=2.0, droop=.06)

    c.on("sword")

    def katana():
        a, b = np.array((.66, -.5, .46)), np.array((.62, .95, -.72))
        u = unit(b - a)
        path = curve([a, a + (b - a) * .5 + (.03, 0, .07), b], 14)

        def saya(q):
            col, h = shiny("#5b1a22", None, .7)(q)
            for t in (.07, .15, .94):
                col, h = band(q, col, h, np.abs(q.v - t) * q.L - .035, "#d8b35a", .012, False)
            return col, h
        c.tube("LowerTorso", path, [.065] * 13 + [.045], saya, 8, flat=.62)

        def grip_p(q):
            col, h = weave(q, "#e9e2d0", .06), q.zero.copy()
            x, y = q.X / .07, q.Y / .1
            dia = (np.abs((x + y) % 1 - .5) < .3) | (np.abs((x - y) % 1 - .5) < .3)
            col = over(col, "#1d1a26", dia * 1.0)
            return col, dia * .012
        tip = a - u * .52
        c.tube("LowerTorso", [a, a - u * .26, tip], [.058, .055, .06], grip_p, 8, flat=.7)
        lathe(c, "LowerTorso", a, [(.01, -.02), (.13, -.02), (.14, 0), (.13, .02), (.01, .02)], metal("#d8b35a"), u, 16)
        c.ball("LowerTorso", tip, .068, metal("#d8b35a"), 10, 6)
        c.tube("LowerTorso", curve([a + u * .12, a + u * .1 + (.12, -.02, -.2), a + u * .02 + (.14, 0, -.46)], 8), .022, fab(cream, 2, .2), 6)
    c.pin("LowerTorso", "LowerTorso", katana)

    c.on("hat")
    R = [(.01, -.04), (.45, -.015), (.88, .0), (.9, .035), (.66, .13), (.4, .25), (.18, .34), (.01, .37)]
    c.pin("UpperTorso", "UpperTorso", lambda: lathe(c, "UpperTorso", (.05, .56, 1.06), R, straw(), (.1, 1, .12), 34, scale=1.2))
    c.tube("UpperTorso", [(.05 + .9 * math.cos(k), .59 - .09 * math.cos(k) - .1 * math.sin(k) * .12, 1.06 + .9 * math.sin(k)) for k in
                          np.linspace(0, 2 * math.pi, 34, endpoint=False)], .028, fab("#6b4526", 3, .2), 6, closed=True)
    for s in (1, -1):
        c.tube("UpperTorso", curve([(s * .46, .4, 1.3)] + chest_path(c, [(s * .34, 1.22), (s * .17, 1.06), (0, .96)], .12), 12), .022, fab(red, 1, .2), 6)

    sandals(c, BOY["floor"], .31, tone, "#b98a55", red)

    messy_hair(c, "#2c3050", "#6a78b0", "#10101c", 46, .46, .14, 8, False, .45, -.2, .9, spike=.12)
    c.on("hair")
    lock = hairc("#2c3050", "#6a78b0", "#10101c")
    locks(c, [(-.95, .72, .72, .15, -.18), (-.55, .82, .46, .17, -.42), (-.2, .86, .38, .16, -.3), (.1, .88, .4, .17, .55), (.45, .84, .44, .17, .5),
              (.78, .76, .5, .15, .35), (1.05, .66, .82, .12, .1)], lock)
    cz = c.h[0]
    tail(c, [(0, .34, cz + .56), (.04, .76, cz + .78), (.24, 1.04, cz + .4), (.5, 1.02, cz - .28)], [.1, .25, .2, .03], lock, 11, 3)
    c.tube("Head", [(.14 * math.cos(k), .42 + .08 * math.sin(k), cz + .61 - .13 * math.sin(k)) for k in np.linspace(0, 2 * math.pi, 16, endpoint=False)], .05,
           fab(red, 2, .2), 6, closed=True)
    for s in (1, -1):
        ribbon(c, "Head", [(s * .05, .46, cz + .62), (s * .3, .72, cz + .46), (s * .42, .84, cz + .08)], .06, fab(red, 3, .3), (0, 1, .3))
    mouth = c.head_point(.22, cz - .3)[0]
    c.tube("Head", curve([mouth + (-.02, .05, 0), mouth + (.14, -.18, -.02), mouth + (.34, -.28, .05)], 8), .014, fab("#7fae4a", 1, .1), 5)
    c.ball("Head", mouth + (.37, -.29, .07), (.06, .025, .03), fab("#d8c25a", 1, .1), 8, 5)
    c.on("body")
    return c


# ------------------------------------------------------------------------ magical girl
def starlight_mimi(dressed):
    tone, blush = "#ffd5bd", "#ff6f8d"

    def draw(f):
        anime_eyes(f, "#d93f9a", tone, .245, -.04, .158, .182, .1, -.04, (0, .0), .028)
        brows(f, .22, "#b86a5a", -.01, -.02, .015)
        blushes(f)
        f.mouth(0, -.31, .2, .012, -.11, .24, .62, 0, lip="#f7a0ab")
        for s in (1, -1):
            f.ink("#ffe06a", f.aa(f.ell(s * .42, -.17, .03, .03, n=.6)))

    c = hero("starlight-mimi", dressed, GIRL, tone, blush, draw)
    if not dressed:
        return plain_body(c)
    pink, hot, white, violet, gold = "#ff8ec2", "#e8378f", "#fff6fb", "#8d6ae8", "#ffc93d"
    lk = GIRL["lk"]
    c.limb("Leg", .15, 1.0, lk, skin(tone, blush), rings=8, segs=14, rim=(False, False))
    c.limb("Arm", .1, .52, GIRL["ak"], skin(tone, blush), rings=5, segs=12, rim=(False, False))

    c.on("top")

    def bodice(q, col, h):
        x, z = q.P[..., 0], q.P[..., 2]
        fr = q.N[..., 1] < 0
        col, h = band(q, col, h, np.where(fr, np.abs(x) - (.06 + .2 * np.clip(z - .25, 0, 1)), 9.0), white, .016)
        for k in range(4):
            col, h = stitch(q, col, h, -.09, .14 + .11 * k, .09, .21 + .11 * k, gold)
            col, h = stitch(q, col, h, .09, .14 + .11 * k, -.09, .21 + .11 * k, gold)
        col, h = band(q, col, h, z - .3, violet)
        col, h = band(q, col, h, np.abs(z - .3) - .022, gold, .018, False)
        col = sparkle(q, col, "#ffffff", .2, 4, .028, .6)
        return col, h
    c.torso(.12, 1.22, .03, fab(pink, 1, .8, bodice, .25), 11, 26)
    neck_ring(c, 1.21, .22, .032, metal(gold), dip=.1)
    for s in (1, -1):
        def puff(q, col, h, s=s):
            o, d, *_ = c.limbs[("Left" if s > 0 else "Right") + "Arm"]
            x = (q.P - np.array(o)) @ np.array(d)
            col = col * (1 + .1 * np.sin(q.u * 2 * math.pi * 9) * ss(.15, .35, x))[..., None]
            return band(q, col, h, .29 - x, gold, .018)
        sleeve_shape(c, s, -.14, .37, [(-.14, .09, .1), (0, .23, .22), (.13, .27, .26), (.28, .19, .19), (.37, .125, .13)],
                     fab(white, 3 + s, 1.3, puff, .2), wave=.07, n=9, rings=11, segs=36, open_=False)

    c.on("gloves")

    def glove(q, col, h):
        z = q.P[..., 2]
        return sparkle(q, col, "#ffb3d9", .16, 7, .022, .5), h
    c.hands(.15, fab(white, 2, .2, gloss=.35))
    for s in (1, -1):
        side = "Left" if s > 0 else "Right"
        c.limb("Arm", .43, 1.13, GIRL["ak"], fab(white, 5, .7, glove, .35), off=.022, rings=11, segs=14, sides=(s,))
        limb_ring(c, side, "Arm", .45, (.135, .14), gold, side + "UpperArm", .03)
        limb_ring(c, side, "Arm", 1.02, (.1, .105), pink, side + "LowerArm", .034, fab(hot, 1, .1))
        o, d, *_ = c.limbs[side + "Arm"]
        p = np.array(o) + np.array(d) * 1.0 + (0, -.14, 0)
        c.pin(side + "LowerArm", side + "LowerArm",
              lambda: slab(c, side + "LowerArm", star_pts(p[0], p[2], .085), p[1], .03, metal(gold)))

    c.on("shorts")
    shorts = [(-.2, .21, .25), (.1, .24, .27), (.42, .19, .2)]
    sp = fab(violet, 6, .5)
    c.trousers(.2, shorts, .4, sp, sp, start=-.15, rings=7, segs=18, off=.02)
    c.on("bottom")

    def tier(base, trim, edge, z_low, stars=None, seed=0):
        def fx(q, col, h):
            z = q.P[..., 2]
            col = col * (1 - .16 * ss(-.2, -1, np.sin(np.arctan2(q.P[..., 0], -q.P[..., 1]) * 14)))[..., None]
            col, h = band(q, col, h, z - z_low - .075, trim, .014)
            col, h = band(q, col, h, np.abs(z - z_low - .12) - .012, edge, .012, False)
            if stars:
                col = sparkle(q, col, stars, .22, seed, .045, .7)
            return col, h
        return fab(base, seed, .5, fx, .15, lining=rgb(base) * .7)
    skirt(c, .24, -.66, (.38, .31), (1.0, .9), tier(violet, white, gold, -.66, "#ffe680", 2), 12, .075, 48, 5)
    skirt(c, .25, -.45, (.39, .32), (.91, .8), tier(white, pink, gold, -.45, "#ff9ccb", 3), 12, -.07, 48, 5)
    skirt(c, .27, -.22, (.4, .33), (.79, .68), tier(pink, white, hot, -.22, "#ffffff", 4), 10, .065, 44, 4)

    c.on("belt")
    c.torso(.2, .34, .11, fab(hot, 1, .3, lambda q, col, h: band(q, col, h, np.abs(q.P[..., 2] - .27) - .018, gold, .014, False), .3), 5, 30)
    back = np.array((0, .46, .3))
    c.pin("LowerTorso", "LowerTorso", lambda: cord_bow(c, "LowerTorso", back, .6, fab(hot, 8, .7, gloss=.3), up=(0, 1, 0), tails=1.25))

    c.on("bow")
    at = chest_path(c, [(0, .92)], .08)[0]
    cord_bow(c, "UpperTorso", at, .38, fab(hot, 9, .6, lambda q, col, h: (col, h), .35), tails=.8, droop=.02)
    lathe(c, "UpperTorso", at + (0, -.08, 0), [(.01, -.02), (.12, -.01), (.125, .02), (.01, .03)], metal(gold), (0, -1, 0), 20)
    slab(c, "UpperTorso", star_pts(at[0], at[2], .098), at[1] - .125, .028, shiny("#7ff0ff", "#ffffff", .9))

    c.on("socks")
    for s in (1, -1):
        c.limb("Leg", .93, 1.55, lk, shiny(white, None, .3, lambda q, col, h: band(q, col, h, np.abs(q.Y - .05) - .045, gold, .02)), off=.05,
               rings=10, segs=16, rim=(True, True), sides=(s,))
        side = "Left" if s > 0 else "Right"
        o, d, *_ = c.limbs[side + "Leg"]
        p = np.array(o) + np.array(d) * 1.0
        slab(c, side + "LowerLeg", star_pts(p[0], p[2], .1), p[1] - .2, .035, metal(gold))
        for k in (1, -1):
            for i, (dz, ln) in enumerate(((.02, .26), (-.07, .2), (-.14, .14))):
                q = np.array(o) + np.array(d) * 1.45
                base = q + (s * .13 * (k == s) - s * .13 * (k != s), .02, 0)
                if k == s:
                    ribbon(c, side + "LowerLeg", [base, base + (s * ln * .7, .06, dz + .08), base + (s * ln * 1.15, .1, dz + .2)], .055,
                           fab(white, 1, .2), (0, -1, 0), .025, 7, [.6, 1, .1])
    c.on("shoes")
    boots(c, .28, GIRL["floor"], .66, .4, .46, shiny(hot, None, .6, lambda q, col, h: (sparkle(q, col, "#ffffff", .2, 3, .03, .5), h)), white)

    lock, hi = hairc("#ffcf5a", "#fff2b8", "#c9762c"), "#ffcf5a"
    messy_hair(c, "#ffcf5a", "#fff2b8", "#c9762c", 40, .44, .15, 4, False, .1, .0, 1.5)
    c.on("hair")
    locks(c, [(-.9, .74, .8, .12, -.1), (-.62, .83, .44, .16, -.3), (-.34, .87, .39, .17, -.12), (-.05, .9, .42, .18, .16), (.26, .87, .39, .17, .3),
              (.57, .83, .44, .16, .35), (.92, .74, .8, .12, .1)], lock)
    cz = c.h[0]
    for s in (1, -1):
        tail(c, [(s * .5, .12, cz + .45), (s * .98, .2, cz + .58), (s * 1.12, .24, cz - .15), (s * .98, .2, cz - .9), (s * 1.3, .12, cz - 1.55)],
             [.1, .24, .23, .15, .03], lock, 11, 2 + s, "twin" + str(s))
    c.on("ribbons")
    for s in (1, -1):
        cord_bow(c, "Head", (s * .66, .02, cz + .56), .3, fab(hot, 2, .4, gloss=.35), tails=1.0)
        slab(c, "Head", star_pts(s * .66, cz + .56, .085), -.09, .035, metal(gold))
    c.on("tiara")
    pts = [c.head_point(a, cz + .47, .15)[0] for a in np.linspace(-.85, .85, 13)]
    c.tube("Head", pts, .028, metal(gold), 6)
    p = c.head_point(0, cz + .49, .19)[0]
    slab(c, "Head", star_pts(0, p[2] + .08, .16), p[1], .04, metal(gold))
    c.ball("Head", (0, p[1] - .05, p[2] + .075), (.042, .03, .042), shiny("#ff4fa8", None, .9), 10, 7)

    c.on("wand")

    def wand():
        g = np.array(c.grip(-1)) + (0, -.05, .06)
        u = unit(np.array((-.34, -.14, .93)))
        a, b = g - u * .3, g + u * 1.0

        def stripes(q):
            t = ((q.Y * 6 + q.u * 2) % 1) < .5
            c_ = over(weave(q, white, .02), pink, t * 1.0)
            q.gloss = .5
            return c_, q.zero
        c.tube("RightHand", [a, g, b], .036, stripes, 8)
        c.ball("RightHand", a, .07, metal(gold), 10, 7)
        top = b + u * .26
        slab(c, "RightHand", star_pts(top[0], top[2], .34, .5), top[1], .075, metal(gold))
        slab(c, "RightHand", star_pts(top[0], top[2], .17, .5), top[1] - .075, .04, shiny("#ff5fb0", "#ffd0ea", .9))
        c.tube("RightHand", [top + (.38 * math.cos(k), 0, .38 * math.sin(k)) for k in np.linspace(math.pi * 1.1, math.pi * 1.9, 14)],
               [.008] + [.026] * 12 + [.008], metal(pink), 6)
        for k in (1, -1):
            ribbon(c, "RightHand", [b, b + (k * .2, 0, -.18), b + (k * .16, -.02, -.5)], .055, fab(hot, 3, .3), (0, -1, 0))
    c.pin("RightHand", "RightHand", wand)
    c.on("body")
    return c


# ------------------------------------------------------------------------ ninja
def shadow_kage(dressed):
    tone, blush = "#d99a72", "#b4583e"

    def draw(f):
        anime_eyes(f, "#2fd8c8", tone, .24, .0, .158, .13, .24, .17, (0, 0), .032, .06)
        brows(f, .16, "#2a2a38", -.075, .045, .032)
        f.stroke([(-.33, .26), (-.27, .05), (-.29, -.14)], [.004, .016, .004], "#8e3f36")
        f.stroke([(-.08, -.32), (.02, -.33), (.11, -.31)], [.004, .013, .004], "#3a1712")

    c = hero("shadow-kage", dressed, BOY, tone, blush, draw)
    if not dressed:
        return plain_body(c)
    navy, black, red, steel, strap = "#323a5c", "#1c1e2c", "#d22c3c", "#aab4c6", "#57402f"
    cz = c.h[0]
    c.hands(.17)

    def mesh(q, col, h):
        x, z = q.P[..., 0], q.P[..., 2]
        v = (q.N[..., 1] < 0) & (np.abs(x) < (z - .86) * .46)
        net = (np.abs((x + z) / .06 % 1 - .5) > .38) | (np.abs((x - z) / .06 % 1 - .5) > .38)
        col = over(col, "#4a3a40", v * 1.0)
        col = over(col, "#8b8fa6", (net & v) * 1.0)
        return col, h + net * v * .006
    c.on("shirt")
    c.torso(.14, 1.47, .04, fab(navy, 3, 1.2, mesh), 11, 26)
    lapels(c, 1.45, .7, black, red, .085, .24, .045, .38)
    for s in (1, -1):
        c.limb("Arm", -.14, .72, BOY["ak"], fab(navy, 5 + s, 1.4, lambda q, col, h: band(q, col, h, np.abs(q.Y - q.L + .08) - .05, red)), off=.06, rings=12,
               sides=(s,))
        c.limb("Arm", .66, 1.26, BOY["ak"], wrap(black, 2), off=.022, rings=9, sides=(s,))
    c.on("armor")

    def plate(q):
        col, h = shiny("#59627c", None, .7)(q)
        col = col * (.85 + .3 * q.noise(.02, .4, 3))[..., None]
        for y in (.06, .5, .92):
            col, h = band(q, col, h, np.abs(q.Y - q.L * y) - .025, red, .014, False)
        for y in (.15, .84):
            for x in (-.1, .1):
                d = np.hypot(q.dx(x), q.Y - q.L * y) - .022
                col = over(col, "#e6ebf5", q.aa(d))
                h = h + q.aa(d) * .012
        return col, h
    for s in (1, -1):
        sleeve_shape(c, s, .7, 1.18, [(.7, .17, .175), (.8, .18, .185), (1.18, .13, .135)], plate, rings=8, segs=16)
    for k, (z, r, x) in enumerate(((.0, .25, .0), (-.06, .2, .08))):
        o, d, *_ = c.limbs["LeftArm"]
        p = np.array(o) + np.array(d) * z + np.array((.08 + x, 0, .09 - .13 * k))
        c.ball("LeftUpperArm", p, (r, r * 1.05, r * .48), plate, 16, 8, rot=[[.82, 0, .57], [0, 1, 0], [-.57, 0, .82]], n=2.5)

    def leg_fx(q, col, h):
        z = q.P[..., 2]
        col, h = stitch(q, col, h, -q.W * .25, 0, -q.W * .25, q.L, "#6a7090", True)
        return col, h + stacks(q, q.L * .72, q.L * .05, .03, 5, .05, 4)
    bag = [(-.2, .21, .25), (.12, .25, .29), (.6, .25, .27), (.9, .2, .22), (1.06, .25, .26), (1.18, .13, .14)]
    lp = fab(navy, 9, 1.2, leg_fx)
    c.trousers(.2, bag, 1.16, lp, lp, rings=13, segs=18)
    c.on("socks")
    c.limb("Leg", 1.08, 1.72, [(1.08, .15, .16), (1.3, .14, .15), (1.72, .11, .125)], wrap(black, 5, .1), rings=12, segs=18, rim=(True, True))
    for s in (1, -1):
        side = "Left" if s > 0 else "Right"
        for x in (1.2, 1.55):
            r = interp([(1.08, .15, .16), (1.72, .11, .125)], x)
            limb_ring(c, side, "Leg", x, (r[0] + .012, r[1] + .012), red, side + "LowerLeg", .022, fab(red, 1, .2))
        for x in (.36, .52):
            limb_ring(c, side, "Leg", x, (.27, .29), None, side + "UpperLeg", .028, fab(strap, 2, .2)) if s < 0 else None
    o, d, *_ = c.limbs["RightLeg"]
    p = np.array(o) + np.array(d) * .45 + (-.28, -.05, 0)
    c.on("pouch")
    c.ball("RightUpperLeg", p, (.11, .17, .2), fab(strap, 3, .5, lambda q, col, h: band(q, col, h, q.P[..., 2] * -1 + p[2] + .06, "#3a2a20")), 14, 9, n=3.5)
    for k in (-.06, .06):
        c.tube("RightUpperLeg", [p + (0, k, .14), p + (-.02, k, .36)], .025, wrap(black, 1, .05), 6)
        c.ball("RightUpperLeg", p + (-.02, k, .39), .045, metal(steel), 8, 6)
    c.on("shoes")
    boots(c, .31, BOY["floor"], .66, .38, .42, fab(black, 4, .5, lambda q, col, h: (col * (1 - .6 * q.aa(np.abs(q.P[..., 0] - .31 * np.sign(q.P[..., 0])) - .012) * (q.P[..., 1] < -.2))[..., None], h)), "#0e0e14")

    c.on("belt")
    c.torso(.16, .4, .08, fab(red, 4, .9), 7, 30)
    c.torso(.22, .3, .1, fab(black, 4, .2), 4, 30)
    for x in (-.3, .28):
        q = chest_path(c, [(x, .22)], .12)[0]
        c.ball("LowerTorso", q, (.11, .07, .13), fab(strap, 6, .3, lambda a, col, h: band(a, col, h, .25 - a.P[..., 2], "#3a2a20")), 12, 8, n=3.5)
        c.ball("LowerTorso", q + (0, -.075, .03), .025, metal(steel), 8, 6)
    c.on("straps")
    ribbon(c, "UpperTorso", chest_path(c, [(.4, 1.3), (.16, 1.0), (-.16, .7), (-.36, .45)], .1), .055, fab(strap, 2, .3, lambda q, col, h: stitch(q, col, h, 0, 0, 0, q.L, "#d8b98a")),
           thick=.03)
    q = chest_path(c, [(.02, .86)], .135)[0]
    lathe(c, "UpperTorso", q, [(.01, -.02), (.1, -.01), (.1, .015), (.05, .03), (.01, .035)], metal(steel), (0, -1, 0), 12)

    c.on("mask")
    mask_band(c, cz - .64, cz - .17, 1.75, fab(black, 6, .6, lambda q, col, h: (col * (1 + .09 * np.sin(q.P[..., 2] * 170))[..., None],
                                                                              h - .012 * np.exp(-((q.P[..., 2] - cz + .34) / .012) ** 2))))

    c.on("scarf")

    def scarf(q, col, h):
        col = col * (1 + .07 * np.sin(q.X * 130) * np.sin(q.Y * 130))[..., None]
        col, h = stitch(q, col, h, -q.W * .2, 0, -q.W * .2, q.L, "#ff8a80")
        return col, h

    def tail_fx(q, col, h):
        col = col * (1 + .07 * np.sin(q.X * 130) * np.sin(q.Y * 130))[..., None]
        col, h = band(q, col, h, np.abs(q.Y - q.L * .86) - .045, black, .012)
        col, h = band(q, col, h, np.abs(q.Y - q.L * .76) - .018, "#f2e8d2", .012, False)
        return col, h
    neck_ring(c, 1.44, .34, .14, fab(red, 7, 1.6, scarf), dip=.14)
    neck_ring(c, 1.57, .25, .11, fab(red, 8, 1.6, scarf), dip=.05)

    def tails():
        ribbon(c, "UpperTorso", [(.1, .28, 1.5), (-.6, .55, 1.62), (-1.25, .6, 1.25), (-1.8, .5, 1.45), (-2.35, .48, 1.05)], .2, fab(red, 9, 1.3, tail_fx),
               (.1, -1, .2), .035, 26, [.55, .85, 1, 1.05, .8])
        ribbon(c, "UpperTorso", [(0, .32, 1.42), (-.45, .75, 1.05), (-1.0, .85, .5), (-1.45, .7, .42), (-1.75, .72, -.05)], .17, fab(red, 10, 1.3, tail_fx),
               (.2, -1, .2), .035, 24, [.55, .9, 1, .8])
    c.pin("UpperTorso", "UpperTorso", tails)

    messy_hair(c, "#cfd6e8", "#ffffff", "#6b7396", 46, .5, .14, 12, False, .42, -.2, .8, spike=.14)
    c.on("hair")
    lock = hairc("#cfd6e8", "#ffffff", "#6b7396")
    locks(c, [(-1.0, .72, .66, .13, -.2), (-.62, .82, .44, .17, -.35), (-.3, .88, .38, .17, -.55), (.02, .9, .46, .18, -.55), (.34, .87, .58, .18, -.35),
              (.68, .8, .5, .16, .4), (1.0, .72, .7, .13, .2)], lock)
    tail(c, [(0, .4, cz + .52), (.05, .82, cz + .72), (.1, 1.05, cz + .3), (.0, .98, cz - .2)], [.09, .19, .14, .02], lock, 10, 5)
    c.tube("Head", [(.12 * math.cos(k), .47 + .08 * math.sin(k), cz + .57 - .11 * math.sin(k)) for k in np.linspace(0, 2 * math.pi, 14, endpoint=False)], .045,
           fab(red, 2, .2), 6, closed=True)

    c.on("kunai")

    def kunai():
        g = np.array(c.grip(-1)) + (0, -.06, .03)
        u = unit(np.array((-.3, -.55, -.78)))
        side = unit(np.cross(u, (0, 1, 0)))
        flat = unit(np.cross(side, u))
        c.tube("RightHand", [g - u * .24, g + u * .2], .045, wrap(red, 1, .06), 8)
        c.tube("RightHand", [g - u * .34 + (side * math.cos(k) + u * math.sin(k)) * .09 for k in np.linspace(0, 2 * math.pi, 14, endpoint=False)], .025,
               metal(steel), 6, closed=True)
        c.tube("RightHand", [g + u * .19 - side * .1, g + u * .19 + side * .1], .035, metal("#59627c"), 6)
        c.tube("RightHand", [g + u * d for d in (.2, .36, .54, .72, .86)], [.05, .17, .11, .05, .004], metal("#c9d2e2"), 4, flat=.26, up=flat)
    c.pin("RightHand", "RightHand", kunai)
    c.on("body")
    return c


def mask_band(c, z0, z1, A, paint, off=.05, thick=.04):
    """Cloth over the lower face, open at the back."""
    cz, rz = c.h[0], c.h[4]
    az = np.linspace(-A, A, 27)
    rows = []
    zs = np.linspace(max(z0, cz - rz * .985), z1, 9)
    for i, z in enumerate(zs):
        row = []
        for o in (off, off - thick):
            lift = .07 * np.exp(-(az / .3) ** 2) * (i / 8) ** 2
            row.append(np.stack([c.head_ring(z + l, np.array([a - math.pi / 2]), o + .03 * math.exp(-(a / .2) ** 2) * (i / 8))[0]
                                 for a, l in zip(az, lift)]))
        rows.append(np.concatenate([row[0], row[1][::-1]]))
    c.surf("Head", rows, paint, cap="strip", kind="solid", bump=.5)


# ------------------------------------------------------------------------ oni
def oni_rei(dressed):
    tone, blush = "#f6c3ae", "#e0485a"

    def draw(f):
        anime_eyes(f, "#f02c3c", tone, .245, -.02, .155, .14, .2, .14, (0, 0), .032, .04)
        brows(f, .17, "#8d86a8", -.05, .04, .024)
        for s in (1, -1):
            f.stroke([(s * .3, -.2), (s * .39, -.225), (s * .47, -.2)], [.004, .019, .003], "#c81f36")
            f.stroke([(s * .31, -.265), (s * .38, -.285), (s * .44, -.265)], [.003, .014, .003], "#c81f36")
            f.glow(s * .34, -.2, .1, .06, "#ff5a6a", .35)
            f.stroke([(s * .05, .31), (s * .025, .39)], [.022, .003], "#c81f36")
        f.mouth(.01, -.29, .25, .008, -.09, .12, .5, .03, lip="#d85a6a")
        for s in (1, -1):
            f.stroke_poly([(s * .065 + .01, -.287), (s * .06 + .01, -.355)], [.028, .002], "#3a1018")
            f.stroke_poly([(s * .065 + .01, -.287), (s * .06 + .01, -.347)], [.021, .001], "#fffaf0")

    c = hero("oni-rei", dressed, BOY, tone, blush, draw)
    if not dressed:
        return plain_body(c)
    black, crimson, gold, cream, ash = "#26212e", "#b5202f", "#f0b83c", "#efe6d6", "#3d3748"
    cz = c.h[0]
    c.hands(.18)

    c.on("shirt")
    c.torso(.2, 1.46, .035, fab(crimson, 2, 1.0, lambda q, col, h: (sparkle(q, col, "#e8626a", .2, 3, .04, .8), h)), 11, 26)
    lapels(c, 1.45, .66, cream, gold, .07, .2, .03, .42)
    for s in (1, -1):
        c.limb("Arm", .55, 1.26, BOY["ak"], wrap(ash, 4), off=.022, rings=10, sides=(s,))
        side = "Left" if s > 0 else "Right"
        for x in (.98, 1.18):
            r = interp(BOY["ak"], x)
            limb_ring(c, side, "Arm", x, (r[0] + .035, r[1] + .035), gold, side + "LowerArm", .025)

    c.on("jacket")

    def haori_fx(q, col, h):
        z = q.P[..., 2]
        col, h = flames(q, col, h, -.86, .78, crimson, gold, 14)
        d = edges(q)
        col, h = band(q, col, h, d - .13, cream, .018)
        col, h = band(q, col, h, np.abs(d - .19) - .016, gold, .016, False)
        for x, zz, r in ((.3, .98, .12), (-.3, .98, .12)):
            a, b = q.P[..., 0] - x, z - zz
            rr = np.hypot(a, b)
            ok = q.N[..., 1] < -.2
            col = over(col, cream, q.aa(np.abs(rr - r) - .014) * ok)
            col = over(col, cream, q.aa(rr - r * .62) * (np.sin(np.arctan2(b, a) * 3 + rr * 38) > .1) * ok)
        crest, dd = art(600)
        dd.ellipse((30, 30, 570, 570), outline=gold, width=34)
        for k in range(3):
            a = k * 2 * math.pi / 3 - math.pi / 2
            x, y = 300 + 105 * math.cos(a), 300 + 105 * math.sin(a)
            dd.ellipse((x - 82, y - 82, x + 82, y + 82), fill=crimson)
            dd.arc((x - 150, y - 150, x + 150, y + 150), math.degrees(a) + 10, math.degrees(a) + 110, fill=crimson, width=46)
            dd.ellipse((x - 26, y - 26, x + 26, y + 26), fill=cream)
        return decal(q, col, h, crest, 0, .72, .66, back=True)
    c.coat(-.86, 1.45, .12, fab(black, 6, 1.1, haori_fx, lining=crimson, coat=True), 17, 27, gap=lambda t: .7 - .08 * t, thick=.06,
           flare=lambda t: .3 * (1 - t) ** 1.6 + .02, bump=.7)
    neck_ring_open(c, 1.47, .3, .06, fab(cream, 1, .3))
    for s in (1, -1):
        def cuff(q, col, h, s=s):
            o, d, *_ = c.limbs[("Left" if s > 0 else "Right") + "Arm"]
            x = (q.P - np.array(o)) @ np.array(d)
            t = q.X / q.W * 8
            lick = .68 - .2 * np.abs(np.sin(t * math.pi)) ** 2 - .03 * np.sin(q.X * 25)
            col = over(col, crimson, q.aa(lick - x))
            col = over(col, gold, q.aa(lick + .14 - x))
            return band(q, col, h, .96 - x, cream)
        sleeve_shape(c, s, -.14, 1.06, [(-.14, .12, .13), (.04, .27, .26), (.45, .28, .29), (1.06, .35, .37)], fab(black, 8 + s, 1.3, cuff),
                     drop=[(-.14, 0), (.45, .08), (1.06, .52)], rings=13, segs=20)

    def pleats(q, col, h):
        t = (q.X / q.C * 6) % 1
        col = col * (1 - .3 * ((t > .88) | (t < .05)))[..., None]
        col, h = flames(q, col, h, -1.85, .36, crimson, gold, 9)
        return col, h + ss(0, .75, t) * .04
    hak = [(-.2, .21, .25), (.12, .24, .29), (.8, .24, .27), (1.25, .29, .31), (1.5, .28, .3), (1.6, .15, .17)]
    hp = fab("#554c66", 11, 1.0, pleats)
    c.trousers(.26, hak, 1.58, hp, hp, rings=13, segs=20)
    c.on("socks")
    c.limb("Leg", 1.48, 1.76, BOY["lk"], fab(cream, 3, .4), off=.025, rings=6, segs=16, rim=(True, True))

    c.on("belt")
    c.torso(.18, .46, .07, fab(ash, 4, .6), 7, 30)

    def rope(q):
        t = (q.Y / .11 + q.u * 3) % 1
        col = weave(q, "#e6d3a0", .12) * (.7 + .4 * np.sin(t * math.pi))[..., None]
        return col, np.sin(t * math.pi) * .02
    c.tube("LowerTorso", c.torso_ring(.32, .1, 40), .06, rope, 8, closed=True, bump=1, scale=1.3)
    knot = chest_path(c, [(0, .32)], .12)[0]
    cord_bow(c, "LowerTorso", knot, .2, rope, tails=0)
    for x, ln in ((-.09, .5), (.09, .42)):
        ribbon(c, "LowerTorso", [knot + (x * .3, -.03, -.03), knot + (x, -.14, -.25), knot + (x * 1.4, -.18, -ln)], .035, rope, thick=.035, n=8)
        c.ball("LowerTorso", knot + (x * 1.4, -.18, -ln - .06), (.055, .055, .1), fab(crimson, 2, .3, lambda q, col, h: (col * (1 + .2 * np.sin(q.X * 190))[..., None], h)), 10, 8)

    sandals(c, BOY["floor"], .31, tone, "#5b3a2a", crimson, high=True)

    long_hair(c, "#ece8f6", "#ffffff", "#8f86b4", 1.55, .19, 6, 24, False)
    c.on("hair")
    lock = hairc("#ece8f6", "#ffffff", "#8f86b4")
    locks(c, [(-.92, .76, 1.2, .13, -.05), (-.66, .84, .5, .17, -.3), (-.36, .86, .38, .15, -.45), (.34, .86, .4, .16, .5), (.66, .84, .5, .17, .3),
              (.92, .76, 1.2, .13, .05), (-.06, .9, .46, .13, .28)], lock)
    c.on("horns")

    def horn(q):
        k = ss(.1, .75, q.v)
        col = rgb("#f2dcc0") * (1 - k[..., None]) + rgb(crimson) * k[..., None]
        col = over(col, "#3a0c18", ss(.75, .98, q.v))
        ridge = np.abs(np.sin(q.Y * 40)) ** .3
        col = col * (.72 + .3 * ridge)[..., None]
        q.gloss = .4
        return col, ridge * .012 * (1 - q.v)
    for s in (1, -1):
        root = c.head_point(s * .5, cz + .42, -.03)[0]
        path = curve([root, root + (s * .14, -.2, .24), root + (s * .28, -.2, .55), root + (s * .22, -.06, .8)], 14)
        c.tube("Head", path, np.interp(np.linspace(0, 1, 14), [0, .5, 1], [.135, .09, .006]), horn, 10, bump=1, scale=1.3)
        c.tube("Head", [root + (s * .04, -.055, .07) + np.array((math.cos(k) * .12, math.sin(k) * .12, -s * math.cos(k) * .06)) for k in np.linspace(0, 2 * math.pi, 14, endpoint=False)],
               .03, metal(gold), 6, closed=True)
    for s in (1, -1):
        p = c.head_point(s * 1.62, cz - .2, .08)[0]
        c.tube("Head", [p + (0, .0, .045 * math.sin(k)) + (0, .045 * math.cos(k), 0) for k in np.linspace(0, 2 * math.pi, 12, endpoint=False)], .016, metal(gold), 5,
               closed=True)
        lathe(c, "Head", p + (0, 0, -.27), [(.005, 0), (.05, .02), (.04, .2), (.005, .23)], fab(crimson, 1, .2), segs=8)

    c.on("club")

    def club():
        g = np.array(c.grip(-1)) + (-.03, -.08, 0)
        u = unit(np.array((-.3, -.1, .95)))
        a = g - u * .42

        def at(d):
            return a + u * d
        c.tube("RightHand", [at(0), at(.72)], .062, wrap(crimson, 3, .08), 8)
        c.ball("RightHand", at(0), .1, metal(gold), 10, 8)

        def iron(q):
            col, h = shiny("#4a4658", None, .55)(q)
            col = col * (.8 + .4 * q.noise(.06, .06, 5, 3))[..., None]
            for t in (.02, .97):
                col, h = band(q, col, h, np.abs(q.v - t) * q.L - .05, gold, .02, False)
            return col, h
        prof = [(.005, 0), (.09, .01), (.13, .22), (.2, .7), (.26, 1.35), (.25, 1.52), (.17, 1.6), (.005, 1.62)]
        lathe(c, "RightHand", at(.68), prof, iron, u, 8)
        R = rot_to(u)
        for row, (d, r) in enumerate(((.55, .185), (.8, .215), (1.05, .235), (1.3, .255))):
            for i in range(6):
                k = 2 * math.pi * (i + .5 * (row % 2)) / 6
                out = R @ np.array((math.cos(k), math.sin(k), 0))
                p = at(.68 + d) + out * r * .93
                c.tube("RightHand", [p, p + out * .15], [.065, .004], metal(gold), 6, share="stud")
        for d in (.66, .76):
            c.tube("RightHand", [at(d) + R @ np.array((math.cos(k) * .11, math.sin(k) * .11, 0)) for k in np.linspace(0, 2 * math.pi, 14, endpoint=False)], .03,
                   metal(gold), 6, closed=True)
    c.pin("RightHand", "RightHand", club)
    c.on("body")
    return c


def neck_ring_open(c, z, r, rad, paint):
    """Collar that stops short of the throat."""
    c.tube("UpperTorso", [(r * math.cos(k), .02 + r * .9 * math.sin(k), z + .04 * math.sin(k)) for k in np.linspace(-.6, math.pi + .6, 18)], rad, paint, 8, flat=.7)


# ------------------------------------------------------------------------ mecha pilot
def pilot_hana(dressed):
    tone, blush = "#f3c09c", "#e06a5c"

    def draw(f):
        anime_eyes(f, "#1f8fe8", tone, .245, -.035, .155, .165, .15, .05, (0, 0), .028)
        brows(f, .2, "#4a2018", -.035, .015, .02)
        blushes(f, a=.3)
        f.mouth(.015, -.31, .2, .005, -.085, .34, .5, .028, lip="#e88c88")
        f.ink("#ffffff", f.aa(f.ell(-.34, -.25, .075, .032, .5, 6)))
        f.ink("#c8cbd8", f.aa(np.abs(f.ell(-.34, -.25, .075, .032, .5, 6)) - .004))

    c = hero("pilot-hana", dressed, GIRL, tone, blush, draw)
    if not dressed:
        return plain_body(c)
    white, orange, navy, cyan, steel = "#eef1f8", "#ff6a1f", "#27304f", "#4ff2ff", "#aeb8ca"
    cz = c.h[0]

    def glow(q, col, h, d):
        col = over(col, navy, q.aa(np.abs(d) - .034))
        col = over(col, cyan, q.aa(np.abs(d) - .016))
        col = over(col, "#e8ffff", q.aa(np.abs(d) - .005))
        return col, h - q.aa(np.abs(d) - .03) * .008

    def lines(q, col, h, d, dark=True):
        col = col * (1 - .45 * np.exp(-(d / .008) ** 2))[..., None]
        col = over(col, "#ffffff", np.exp(-((d - .018) / .006) ** 2) * .5)
        return col, h - np.exp(-(d / .012) ** 2) * .014

    def suit(q, col, h):
        x, z = q.P[..., 0], q.P[..., 2]
        side = np.abs(x) - np.where(z < .18, .37, .18 + .2 * np.abs(z - .35))
        col, h = band(q, col, h, -side, navy, .006)
        col, h = band(q, col, h, np.abs(z - (.02 + .3 * np.abs(x))) - .022, orange, .012, False)
        col, h = band(q, col, h, np.maximum(.86 + .42 * np.abs(x) - z, z - 1.02 - .42 * np.abs(x)), orange, .018)
        col, h = lines(q, col, h, z - (.5 + .2 * np.abs(x)))
        col, h = lines(q, col, h, np.where(z < .5, np.abs(x) - .12, 9.0))
        col, h = glow(q, col, h, np.abs(side + .05) + (z > .8) * 9 + (z < .2) * 9)
        return col, h
    sp = shiny(white, None, .55, suit)
    c.on("suit")
    c.torso(.08, 1.25, .025, sp, 13, 28, rim=(False, True))
    for s in (1, -1):
        side = "Left" if s > 0 else "Right"

        def arm_fx(q, col, h):
            col, h = band(q, col, h, .34 - q.Y, navy)
            col, h = lines(q, col, h, q.Y - .52)
            col, h = glow(q, col, h, q.dx(0) + (q.Y < .4) * 9)
            return col, h
        c.limb("Arm", -.14, 1.14, GIRL["ak"], shiny(white, None, .55, arm_fx), off=.022, rings=17, segs=18, sides=(s,))

    def leg_fx(s):
        def fx(q, col, h):
            col, h = band(q, col, h, np.abs(q.dx(s * q.W * .25)) - .07, navy, .008)
            col, h = glow(q, col, h, np.abs(q.dx(s * q.W * .25)) - .1 + (q.Y < .2) * 9)
            col, h = band(q, col, h, np.abs(q.Y - .42) - .035, orange, .012, False)
            col, h = lines(q, col, h, q.Y - .55)
            col, h = lines(q, col, h, q.Y - .9 + np.abs(q.X) * .4)
            return col, h
        return fx
    leg = [(-.2, .19, .23), (.1, .2, .24), (.72, .13, .14), (1.0, .14, .155), (1.55, .1, .11)]
    hip = shiny(white, None, .55, suit)
    c.on("bottom")
    c.trousers(.12, leg, 1.02, hip, sided(lambda s: shiny(white, None, .55, leg_fx(s))), rings=13, segs=20, bump=.8)

    c.on("collar")

    def collar(q):
        col, h = shiny(navy, None, .7)(q)
        z = q.P[..., 2]
        col, h = glow(q, col, h, z - 1.27)
        t = (q.X / .11) % 1
        col = over(col, orange, ((t < .3) & (z > 1.31)) * 1.0)
        return col, h
    shell(c, "UpperTorso", [c.torso_ring(1.2, .12, 36), c.torso_ring(1.25, .14, 36), np.array(c.torso_ring(1.25, .1, 36)) * (.95, .95, 1) + (0, 0, .1),
                            np.array(c.torso_ring(1.25, .09, 36)) * (1, 1, 1) + (0, 0, .15)], .05, collar)
    for s in (1, -1):
        c.ball("UpperTorso", (s * .31, -.12, 1.3), (.07, .07, .09), shiny(orange, None, .7), 12, 8, n=3)
        c.ball("UpperTorso", (s * .31, -.19, 1.31), (.028, .02, .028), shiny(cyan, None, .9), 8, 6)
    q = chest_path(c, [(0, .72)], .02)[0]
    c.on("core")
    lathe(c, "UpperTorso", q, [(.01, -.02), (.15, -.01), (.15, .03), (.11, .05), (.01, .05)], metal(steel), (0, -1, 0), 6)
    lathe(c, "UpperTorso", q + (0, -.055, 0), [(.005, -.01), (.082, 0), (.06, .035), (.005, .048)], shiny(cyan, "#ffffff", .9), (0, -1, 0), 14)

    c.on("armor")

    def pad(base, stripe):
        def fx(q, col, h):
            d = np.abs(q.v - .55) * q.L - .035
            col, h = band(q, col, h, d, stripe, .012, False)
            col, h = lines(q, col, h, (q.v - .32) * q.L)
            return col, h
        return shiny(base, None, .7, fx)
    for s in (1, -1):
        side = "Left" if s > 0 else "Right"
        o, d, *_ = c.limbs[side + "Arm"]
        p = np.array(o) + np.array(d) * .02 + (s * .08, 0, .08)
        c.ball(side + "UpperArm", p, (.22, .23, .11), pad(orange, white), 18, 9, rot=[[.8, 0, s * .6], [0, 1, 0], [-s * .6, 0, .8]], n=2.6)
        sleeve_shape(c, s, .62, 1.04, [(.62, .15, .155), (.72, .16, .165), (1.04, .115, .12)], pad(orange, white), rings=7, segs=18)
        limb_ring(c, side, "Arm", .68, (.163, .168), navy, side + "LowerArm", .022, shiny(navy, None, .6))
        o, d, *_ = c.limbs[side + "Leg"]
        p = np.array(o) + np.array(d) * .74 + (0, -.13, 0)
        c.ball(side + "LowerLeg", p, (.13, .09, .17), pad(orange, white), 14, 9, n=2.8)
        c.ball(side + "LowerLeg", p + (0, -.08, 0), (.045, .03, .045), shiny(cyan, None, .9), 10, 7)
    c.on("gloves")
    c.hands(.145, shiny(navy, None, .45))
    for s in (1, -1):
        side = "Left" if s > 0 else "Right"
        limb_ring(c, side, "Arm", 1.04, (.12, .125), cyan, side + "LowerArm", .025, shiny(cyan, None, .9))

    c.on("vest")

    def vest_fx(q, col, h):
        d = edges(q)
        col, h = band(q, col, h, d - .06, white, .016)
        col, h = band(q, col, h, q.P[..., 2] - .72, white, .016)
        col, h = band(q, col, h, np.abs(q.P[..., 2] - .8) - .022, navy, .014, False)
        tag = words(["07"], "#ffffff", "#27304f", w=400)
        return decal(q, col, h, tag, 0, .98, .42, back=True)
    c.coat(.62, 1.2, .1, fab(orange, 4, .9, vest_fx, .2, lining=navy, coat=True), 10, 27, gap=lambda t: .75 + .2 * t, thick=.055, flare=lambda t: .06 * (1 - t), bump=.7)

    c.on("belt")
    c.torso(.12, .26, .06, shiny(navy, None, .4, lambda q, col, h: band(q, col, h, np.abs(q.P[..., 2] - .19) - .012, orange, .012, False)), 5, 30)
    q = chest_path(c, [(0, .19)], .08)[0]
    c.ball("LowerTorso", q, (.12, .05, .09), metal(steel), 14, 8, n=4)
    for s in (1, -1):
        c.ball("LowerTorso", (s * .48, -.06, .06), (.09, .17, .17), shiny(navy, None, .5, lambda a, col, h: band(a, col, h, .1 - a.P[..., 2], orange)), 14, 9, n=4)
        c.ball("LowerTorso", (s * .575, -.09, .09), (.02, .03, .03), shiny(cyan, None, .9), 8, 6)

    c.on("shoes")
    boots(c, .28, GIRL["floor"], .68, .42, .42, pad(white, orange), navy)
    c.limb("Leg", 1.14, 1.56, [(1.14, .17, .18), (1.3, .17, .19), (1.56, .14, .15)],
           shiny(white, None, .6, lambda q, col, h: glow(q, *band(q, col, h, q.Y - .09, orange, .02), q.Y - .2)), rings=8, segs=18, rim=(True, True))

    lock = hairc("#c8402c", "#ff9a5a", "#6e1a20")
    messy_hair(c, "#c8402c", "#ff9a5a", "#6e1a20", 40, .4, .16, 9, False, .08, .1, 1.3)
    c.on("hair")
    g = np.random.default_rng(3)
    for row, (hz, ln, off) in enumerate(((.62, .8, .1), (.42, .66, .05), (.55, .76, .16))):
        for i in range(17):
            az = 1.12 + (i + .5 * (row % 2)) / 17 * (2 * math.pi - 2.24)
            p, nrm = c.head_point(az, cz + c.h[4] * hz, .02)
            end = c.head_point(az, cz - .38, off + .07)[0]
            mid = c.head_point(az, cz + .06, off + .14)[0]
            tip = end + (-nrm * .15 + (0, 0, -.1)) * (1, 1, 1)
            path = curve([p, mid, end, tip], 9)
            c.tube("Head", path, np.interp(np.linspace(0, 1, 9), [0, .3, .75, 1], [.09, .17, .13, .01]) * g.uniform(.85, 1.1), lock, 5, flat=.42,
                   up=unit(nrm + 1e-6), share="bob")
    locks(c, [(-1.02, .66, .95, .13, .02), (-.66, .82, .46, .16, .16), (-.38, .87, .4, .17, .3), (-.08, .9, .45, .18, .45), (.24, .88, .4, .17, .55),
              (.6, .83, .42, .16, .35), (1.02, .66, .95, .13, -.02)], lock)

    c.on("headset")
    hs = shiny(white, None, .7)
    pts = [((c.h[1] + .12) * math.cos(k), .08, cz + (c.h[4] + .13) * math.sin(k) ** .8) for k in np.linspace(0, math.pi, 17)]
    c.tube("Head", pts, .055, shiny(navy, None, .6), 8, flat=1.4, up=(0, 1, 0))
    for s in (1, -1):
        x = s * (c.h[1] + .12)
        lathe(c, "Head", (x - s * .06, .04, cz - .06), [(.01, -.02), (.2, -.01), (.22, .08), (.18, .14), (.01, .15)], hs, (s, 0, 0), 18)
        lathe(c, "Head", (x + s * .08, .04, cz - .06), [(.01, -.01), (.13, 0), (.11, .045), (.01, .055)], shiny(orange, None, .7), (s, 0, 0), 18)
        lathe(c, "Head", (x + s * .135, .04, cz - .06), [(.005, -.01), (.055, 0), (.04, .025), (.005, .03)], shiny(cyan, "#ffffff", .9), (s, 0, 0), 12)
        c.tube("Head", [(x + s * .02, .1, cz + .05), (x + s * .12, .28, cz + .3), (x + s * .16, .4, cz + .46)], [.1, .075, .012], shiny(orange, None, .7), 6, flat=.35,
               up=(1, 0, 0))
    a = np.array((c.h[1] + .12, -.08, cz - .14))
    b = c.head_point(.4, cz - .38, .12)[0]
    c.tube("Head", curve([a, (.6, -.45, cz - .36), b], 12), .024, shiny(navy, None, .6), 6)
    c.ball("Head", b, (.06, .045, .045), shiny(orange, None, .7), 10, 7)
    c.on("body")
    return c


# ------------------------------------------------------------------------ idol
def idol_yuzu(dressed):
    tone, blush = "#c98a66", "#e0505f"

    def draw(f):
        f.eye(1, .245, -.035, .158, .18, "#e8930f", (0, 0), .12, .03, -.03, .76, .029, tone, .08, .46)
        x = -.245
        f.stroke([(x - .15, -.075), (x - .02, .035), (x + .14, -.05)], [.014, .033, .012], "#1d1018")
        for k in range(3):
            f.stroke_poly([(x - .12 + .02 * k, -.045 + .04 * k), (x - .2 + .02 * k, -.02 + .055 * k)], [.012, .002])
        brows(f, .22, "#3a1a10", -.02, -.01, .017)
        blushes(f, a=.45)
        f.mouth(.0, -.29, .28, .015, -.155, .24, .55, .02, lip="#e8707c")

    c = hero("idol-yuzu", dressed, GIRL, tone, blush, draw)
    if not dressed:
        return plain_body(c)
    yellow, mint, white, plum, gold = "#ffd21f", "#3fd9b4", "#fffaf0", "#5b2a7a", "#ffc23d"
    cz = c.h[0]
    lk, ak = GIRL["lk"], GIRL["ak"]
    c.limb("Arm", .2, 1.1, ak, skin(tone, blush), rings=9, segs=12, rim=(False, False))
    c.hands(.148)

    c.on("top")

    def top_fx(q, col, h):
        x, z = q.P[..., 0], q.P[..., 2]
        col = over(col, mint, (np.abs((x / .11) % 1 - .5) < .2) * 1.0)
        col, h = band(q, col, h, np.abs(z - .3) - .05, plum)
        return col, h
    c.torso(.14, 1.2, .02, fab(white, 2, .9, top_fx), 12, 28)
    neck_ring(c, 1.21, .2, .04, fab(plum, 1, .2), y=.0, dip=.03)

    c.on("jacket")

    def jacket_fx(q, col, h):
        x, z = q.P[..., 0], q.P[..., 2]
        d = edges(q)
        col, h = band(q, col, h, d - .065, white, .018)
        col, h = band(q, col, h, z - .6, plum, .018)
        col, h = band(q, col, h, np.abs(z - .66) - .012, gold, .016, False)
        for zz in (.74, .9, 1.06):
            for s in (-1, 1):
                a = np.hypot(np.abs(d - .13), z - zz) - .032
                col = over(col, gold, q.aa(a) * (q.N[..., 1] < 0))
                h = h + q.aa(a) * (q.N[..., 1] < 0) * .018
        col = sparkle(q, col, "#fff6bd", .17, 5, .03, .6)
        note, dd = art(600)
        dd.polygon([(300 + (250 if i % 2 == 0 else 105) * math.cos(-math.pi / 2 + i * math.pi / 5), 300 + (250 if i % 2 == 0 else 105) * math.sin(-math.pi / 2 + i * math.pi / 5))
                    for i in range(10)], fill=white, outline=plum, width=22)
        return decal(q, col, h, note, 0, .92, .44, back=True)
    c.coat(.52, 1.23, .09, fab(yellow, 5, .9, jacket_fx, .2, lining=plum, coat=True), 11, 27, gap=lambda t: .66 + .12 * t, thick=.055, flare=lambda t: .09 * (1 - t) ** 1.5, bump=.7)
    for z, off, g, amp in ((.52, .19, .66, .045), (.45, .19, .66, .0),):
        if amp:
            a = -math.pi / 2 + np.linspace(g, 2 * math.pi - g, 64)
            rx, rf, rb, n = interp(c.tkeys, z)
            pts = np.stack([(rx + off) * spow(np.cos(a), 2 / n), np.where(np.sin(a) < 0, rf + off, rb + off) * spow(np.sin(a), 2 / n), z + amp * np.sin(np.arange(64) * 1.55)], 1)
            c.tube("UpperTorso", pts, .04, fab(white, 1, .1), 6, flat=.6)
    for s in (1, -1):
        side = "Left" if s > 0 else "Right"

        def puff(q, col, h):
            col = col * (1 + .09 * np.sin(q.u * 2 * math.pi * 8))[..., None]
            return band(q, col, h, q.L - .13 - q.Y, plum, .018)
        sleeve_shape(c, s, -.14, .48, [(-.14, .09, .1), (0, .2, .2), (.16, .24, .23), (.36, .17, .17), (.48, .125, .13)],
                     fab(yellow, 7 + s, 1.1, puff, .25), wave=.06, n=8, rings=11, segs=32, open_=False)
        o, d, *_ = c.limbs[side + "Arm"]
        p = np.array(o) + np.array(d) * -.02 + (s * .09, 0, .17)
        c.ball(side + "UpperArm", p, (.19, .2, .05), metal(gold), 18, 8, rot=[[.82, 0, s * .57], [0, 1, 0], [-s * .57, 0, .82]], n=2.6)
        for i in range(9):
            k = -1.4 + i * .35
            q = p + (s * .17 * math.cos(k), .18 * math.sin(k), -.09 * math.cos(k))
            c.tube(side + "UpperArm", [q, q + (s * .03, 0, -.13)], .022, metal(gold), 5, share="tassel")
        sleeve_shape(c, s, .83, 1.08, [(.83, .15, .155), (.9, .11, .115), (1.08, .095, .1)], fab(white, 2, .5, lambda q, col, h: band(q, col, h, q.Y - .06, gold, .014)),
                     wave=.1, n=8, rings=7, segs=32, open_=False)
        limb_ring(c, side, "Arm", 1.02, (.1, .105), plum, side + "LowerArm", .025, fab(plum, 1, .1))

    c.on("socks")

    def tights(q, col, h):
        x, z = q.X / .13, q.Y / .13
        d = np.hypot((x + np.floor(z) * .5) % 1 - .5, z % 1 - .5) * .13 - .022
        return over(col, white, q.aa(d) * .85), h * .3
    c.limb("Leg", -.05, 1.3, lk, fab(plum, 4, .4, tights), off=.012, rings=15, segs=18, rim=(False, True))
    c.on("bottom")
    sp = fab(plum, 6, .4)
    c.trousers(.2, [(-.2, .21, .25), (.1, .235, .27), (.4, .185, .195)], .38, sp, sp, start=-.15, rings=7, segs=18, off=.02, piece="shorts")

    def slant(a):
        return -.34 * np.cos(a) - .06 * np.sin(a)

    def skirt_fx(base, trim, z_low):
        def fx(q, col, h):
            a = np.arctan2(q.P[..., 1] - .02, q.P[..., 0])
            low = z_low + slant(a)
            z = q.P[..., 2]
            col, h = band(q, col, h, z - low - .085, trim, .016)
            col, h = band(q, col, h, np.abs(z - low - .14) - .014, gold, .014, False)
            col = sparkle(q, col, "#ffffff", .21, 8, .036, .6)
            return col, h
        return fab(base, 3, .5, fx, .2, lining=rgb(base) * .65)
    c.on("skirt")
    skirt(c, .24, -.66, (.38, .31), (.9, .8), skirt_fx(mint, white, -.66), 12, .07, 48, 5, low_fn=slant)
    skirt(c, .27, -.36, (.39, .32), (.77, .68), skirt_fx(yellow, plum, -.36), 10, .055, 44, 4, low_fn=slant)

    c.on("belt")
    c.torso(.2, .34, .1, shiny(plum, "#c98ae8", .4), 5, 30)
    at = chest_path(c, [(.3, .27)], .14)[0]
    cord_bow(c, "LowerTorso", at, .27, fab(white, 5, .4, lambda q, col, h: (sparkle(q, col, gold, .15, 2, .03, .7), h), .3), tails=1.8)
    slab(c, "LowerTorso", star_pts(at[0], at[2], .105), at[1] - .085, .035, metal(gold))
    c.on("bow")
    at = chest_path(c, [(0, 1.04)], .09)[0]
    cord_bow(c, "UpperTorso", at, .24, fab(plum, 9, .4, gloss=.3), tails=1.2)
    slab(c, "UpperTorso", star_pts(at[0], at[2], .09), at[1] - .07, .03, metal(gold))

    c.on("shoes")
    boot = shiny(gold, "#fff2a8", .8)
    boots(c, .28, GIRL["floor"], .66, .4, .46, boot, white)
    for s in (1, -1):
        side = "Left" if s > 0 else "Right"
        c.limb("Leg", 1.0, 1.55, lk, boot, off=.045, rings=9, segs=18, rim=(True, True), sides=(s,))
        limb_ring(c, side, "Leg", 1.02, (.175, .185), white, side + "LowerLeg", .045, fab(white, 1, .2))
        o, d, *_ = c.limbs[side + "Leg"]
        p = np.array(o) + np.array(d) * 1.14 + (0, -.19, 0)
        cord_bow(c, side + "LowerLeg", p, .16, fab(mint, 3, .3, gloss=.3), tails=.8)

    lock = hairc("#4a2a78", "#38d8c0", "#1c1038")
    messy_hair(c, "#4a2a78", "#6a48a8", "#1c1038", 40, .42, .15, 14, False, .1, .0, 1.4)
    c.on("hair")
    locks(c, [(-.95, .72, .9, .13, -.02), (-.66, .83, .46, .16, -.25), (-.34, .88, .4, .18, .2), (0, .89, .42, .18, .42), (.34, .86, .44, .17, .5),
              (.64, .82, .48, .15, .35), (.95, .72, .86, .12, .05)], lock)
    tail(c, [(.46, .14, cz + .52), (1.0, .2, cz + .82), (1.36, .16, cz + .2), (1.16, .05, cz - .55), (1.45, -.02, cz - 1.2)], [.13, .35, .34, .22, .03], lock, 14, 4, "side")
    c.on("scrunchie")
    ring = []
    u, v_ = unit(np.array((0, 1.0, 0))), unit(np.array((-.45, 0, .89)))
    for i in range(36):
        k = 2 * math.pi * i / 36
        rr = .17 + .025 * math.sin(k * 9)
        ring.append(np.array((.66, .15, cz + .66)) + u * rr * math.cos(k) + v_ * rr * math.sin(k))
    c.tube("Head", ring, .075, fab(yellow, 2, .5, gloss=.3), 8, closed=True)
    slab(c, "Head", star_pts(.68, cz + .84, .17), -.06, .04, metal(gold))
    for a, z, r, col_ in ((-.72, .5, .12, mint), (-.92, .34, .085, yellow)):
        p = c.head_point(a, cz + z, .2)[0]
        slab(c, "Head", star_pts(p[0], p[2], r), p[1], .035, shiny(col_, "#ffffff", .7))

    c.on("headset")
    hs = shiny(white, None, .6)
    for s in (1, -1):
        lathe(c, "Head", (s * (c.h[1] + .02), .02, cz - .09), [(.01, -.02), (.13, -.01), (.13, .05), (.09, .09), (.01, .1)], hs, (s, 0, 0), 16)
        slab_p = (s * (c.h[1] + .13), .02, cz - .09)
        c.ball("Head", slab_p, (.035, .065, .065), shiny(mint, "#ffffff", .8), 10, 7)
    a = np.array((-(c.h[1] + .08), -.08, cz - .13))
    b = c.head_point(-.38, cz - .39, .11)[0]
    c.tube("Head", curve([a, (-.6, -.45, cz - .36), b], 12), .022, hs, 6)
    c.ball("Head", b, (.06, .045, .045), shiny(plum, None, .5), 10, 7)
    c.on("body")
    return c


# ------------------------------------------------------------------------ delinquent
def phoenix_art():
    """Back embroidery: a spread-winged gold bird over a sunburst."""
    im, d = art(800)
    for i in range(24):
        a = i * math.pi / 12
        d.line((400 + 130 * math.cos(a), 330 + 130 * math.sin(a), 400 + 215 * math.cos(a), 330 + 215 * math.sin(a)), fill="#c2303c", width=20)
    for s in (1, -1):
        for i in range(6):
            x, y = 400 + s * (95 + 48 * i), 300 - 30 * i
            d.polygon([(400 + s * 30, 330 + i * 8), (x, y - 40), (x + s * 62, y - 95 + i * 4), (x + s * 22, y + 40), (x - s * 20, y + 95 - i * 6),
                       (400 + s * 30, 420)], fill=["#ffd24a", "#f0a624"][i % 2], outline="#8a4a10", width=7)
    d.polygon([(400, 190), (455, 300), (440, 430), (400, 470), (360, 430), (345, 300)], fill="#ffd24a", outline="#8a4a10", width=8)
    d.ellipse((358, 150, 442, 250), fill="#ffd24a", outline="#8a4a10", width=8)
    d.polygon([(380, 160), (400, 70), (420, 160)], fill="#f0a624")
    for s in (1, -1):
        d.ellipse((400 + s * 22 - 8, 190, 400 + s * 22 + 8, 210), fill="#7a1420")
        d.polygon([(400, 440), (400 + s * 120, 560), (400 + s * 55, 545), (400 + s * 40, 600), (400 + s * 8, 500)], fill="#f0a624", outline="#8a4a10", width=6)
    d.polygon([(388, 222), (412, 222), (400, 256)], fill="#f07818")
    t = words(["NEVER LATE"], "#ffd24a", "#8a1822", w=800)
    im.alpha_composite(t.resize((760, int(t.height * .95))), (20, 800 - int(t.height * .95) - 8))
    return im


def delinquent_riku(dressed):
    tone, blush = "#efb890", "#c8604a"

    def draw(f):
        anime_eyes(f, "#8a5a2a", tone, .245, -.02, .145, .115, .3, .15, (.03, .0), .03, .07)
        brows(f, .14, "#1a1014", -.06, .045, .036)
        f.stroke([(-.14, -.3), (-.01, -.325), (.1, -.3), (.17, -.255)], [.006, .017, .012, .004], "#3a1712")
        f.stroke([(-.04, -.385), (.04, -.39)], [.008, .004], rgb(tone) * .68)
        a = f.ell(0, -.145, .14, .052, .05, 6)
        f.ink("#9a7a66", f.aa(a - .012))
        f.ink("#f6dfc0", f.aa(a))
        f.ink("#e8c8a2", f.aa(np.maximum(np.abs(f.x) - .055, np.abs(f.z + .145) - .045)))
        for s in (1, -1):
            for k in range(2):
                f.ink("#b08a68", f.aa(np.hypot(f.x - s * (.09 + .025 * k), f.z + .135 + .025 * k) - .006))

    c = hero("delinquent-riku", dressed, BOY, tone, blush, draw)
    if not dressed:
        return plain_body(c)
    black, red, gold, white, grey = "#24232f", "#c2262f", "#ffc23d", "#f4efe6", "#2a2a3a"
    cz = c.h[0]
    c.hands(.18)

    c.on("shirt")
    bolt = words(["RIKU"], gold, "#3a0a10", w=600)
    c.torso(.16, 1.44, .03, cloth(red, "#8e1a22", folds=1.0, seed=5, rib=0, top_rib=.07, graphics=[(bolt, 0, .58, .46)]), 13, 28)
    neck_ring(c, 1.48, .2, .028, metal(gold), dip=.22, y=-.04, bump=0)

    c.on("jacket")

    def coat_fx(q, col, h):
        z = q.P[..., 2]
        d = edges(q)
        col, h = band(q, col, h, d - .05, "#17161f", .016)
        col = over(col, gold, q.aa(np.abs(d - .075) - .007) * (q.u < .53))
        col = over(col, gold, q.aa(np.abs(z + .9) - .009) * (q.u < .53))
        for zz in (.34, .6, .86, 1.12):
            a = np.hypot(q.u * q.C - .14, z - zz) - .042
            col = over(col, "#8a5a10", q.aa(a - .008))
            col = over(col, gold, q.aa(a))
            col = over(col, "#fff6c0", q.aa(a + .025))
            h = h + q.aa(a) * .02
        col = over(col, "#14131c", q.aa(np.maximum(np.abs(z - .06) - .012, np.abs(np.abs(q.P[..., 0]) - .34) - .13)) * (q.N[..., 1] < 0))
        return decal(q, col, h, phoenix_art(), 0, .46, 1.04, back=True, lift=.02)
    c.coat(-.96, 1.44, .115, fab(black, 7, 1.0, coat_fx, lining=red, amount=.06, coat=True), 19, 29, gap=lambda t: .62 + .2 * t, thick=.055,
           flare=lambda t: .24 * (1 - t) ** 1.5 + .015, bump=.7, scale=1.25)
    for s in (1, -1):
        def cuff(q, col, h):
            col, h = band(q, col, h, q.L - .22 - q.Y, "#17161f", .016)
            col = over(col, gold, q.aa(np.abs(q.Y - q.L + .26) - .008))
            for k in range(3):
                a = np.hypot(q.dx(q.W * .28 * s), q.Y - q.L + .06 + .055 * k) - .022
                col = over(col, gold, q.aa(a))
                h = h + q.aa(a) * .014
            return col, h
        c.limb("Arm", -.15, 1.2, [(-.15, .1, .11), (0, .2, .2), (.4, .18, .19), (.9, .15, .16), (1.2, .14, .15)], fab(black, 9 + s, 1.5, cuff, amount=.06), off=.02,
               rings=16, segs=18, sides=(s,), bump=1.2)

        def collar_fx(q, col, h):
            col, h = band(q, col, h, 1.66 - q.P[..., 2], "#17161f", .012)
            return over(col, white, q.aa(np.abs(q.P[..., 2] - 1.66) - .012)), h
    a = -math.pi / 2 + np.linspace(.75, 2 * math.pi - .75, 30)
    rows = []
    for z, o in ((1.38, .0), (1.52, -.02), (1.66, -.0)):
        rows.append([np.stack([(.36 + o + t) * np.cos(a), .03 + (.3 + o + t) * np.sin(a), z + .05 * np.sin(a)], 1) for t in (0, -.05)])
    c.surf("UpperTorso", [np.concatenate([o, i[::-1]]) for o, i in rows], fab(black, 3, .3, lambda q, col, h: (over(col, gold, q.aa(1.66 + .05 * q.P[..., 1] / .3 - q.P[..., 2]) * 1.0), h)),
           cap="strip", kind="solid")
    c.ball("UpperTorso", (.3, -.2, 1.5), .035, metal(gold), 8, 6)

    def press(q, col, h):
        for x in (-.12, .12):
            col, h = lines_(q, col, h, x * 1.0)
        return col, h + stacks(q, q.L * .8, q.L * .05, .035, 5, .055, 6)

    def lines_(q, col, h, x):
        d, _ = q.seg(x, 0, x, q.L)
        col = over(col, "#8a8aa8", q.aa(d - .005) * .7)
        return col, h - np.exp(-(d / .02) ** 2) * .018
    bag = [(-.2, .22, .26), (.15, .28, .32), (.7, .31, .33), (1.15, .29, .31), (1.45, .17, .19), (1.66, .13, .15)]
    lp = fab(grey, 11, 1.2, press)
    c.trousers(.24, bag, 1.64, lp, lp, rings=14, segs=18)

    c.on("belt")
    c.torso(.18, .32, .06, fab(white, 2, .2, lambda q, col, h: (over(col, "#8a8a9a", q.aa(np.hypot((q.X % .1) - .05, q.Y - .07) - .018)), h)), 4, 30)
    q = chest_path(c, [(0, .25)], .08)[0]
    c.ball("LowerTorso", q, (.14, .05, .1), metal(gold), 14, 8, n=4)
    slab(c, "LowerTorso", [(.01, .32), (-.07, .24), (-.01, .245), (-.035, .17), (.07, .27), (.01, .265), (.045, .32)][:], q[1] - .06, .015, fab(red, 1, .1))
    c.tube("LowerTorso", curve([(-.34, -.36, .2), (-.52, -.32, -.25), (-.5, -.05, -.34), (-.45, .2, -.02)], 26), .03, metal("#c9ced8"), 6)

    c.on("socks")
    c.limb("Leg", 1.55, 1.78, BOY["lk"], fab(white, 3, .4), off=.022, rings=5, segs=14, rim=(True, True))
    c.on("shoes")
    boots(c, .31, BOY["floor"], .76, .42, .38, shiny("#4a2418", None, .8, lambda q, col, h: stitch(q, col, h, -q.W / 2, q.L * .6, q.W / 2, q.L * .6, "#c98a4a")), "#171216")

    lock = hairc("#26202c", "#8a6a9a", "#0c0a12")
    messy_hair(c, "#26202c", "#5a4668", "#0c0a12", 36, .26, .13, 21, False, .06, .05, 1.3)
    c.on("hair")
    g = np.random.default_rng(5)
    for i in range(17):
        t = i / 16 * 2 - 1
        az = t * .9
        root = c.head_point(az * 1.05, cz + c.h[4] * .74, .02)[0]
        k = 1 - .45 * abs(t) ** 1.6
        path = curve([root, root + (t * .03, -.24 * k, .34 * k), root + (-t * .06 + .04, -.2 * k, .66 * k), (t * .34 + .06, -.22 * k, cz + .72 + .3 * k),
                      (t * .28 + .02, .3, cz + .64)], 14)
        c.tube("Head", path, np.interp(np.linspace(0, 1, 14), [0, .25, .7, 1], [.07, .13, .12, .03]) * g.uniform(.9, 1.1), lock, 7, flat=.6, share="pomp")
    for s in (1, -1):
        for i in range(6):
            p, nrm = c.head_point(s * (1.05 + .12 * i), cz + .42 - .03 * i, .04)
            path = curve([p, c.head_point(s * (1.6 + .15 * i), cz + .34, .09)[0], c.head_point(s * (2.45 + .1 * i), cz + .1 - .05 * i, .06)[0]], 9)
            c.tube("Head", path, np.interp(np.linspace(0, 1, 9), [0, .4, 1], [.05, .085, .01]), lock, 5, flat=.45, up=unit(nrm + 1e-6), share="slick")
        locks(c, [(s * 1.08, .5, .42, .08, -s * .05)], lock, "burn", .8)
    locks(c, [(-.55, .82, .52, .075, -.15)], lock, "curl", .5)

    c.on("bat")

    def bat():
        g_ = np.array(c.grip(-1)) + (-.02, -.09, 0)
        end = np.array((-1.55, -.55, BOY["floor"] + .14))
        u = unit(end - g_)
        a = g_ - u * .3
        length = np.linalg.norm(end - a)
        prof = [(.005, -.03), (.085, 0), (.05, .05), (.052, .55), (.085, .9), (.13, length - .35), (.135, length - .08), (.1, length), (.005, length + .02)]

        def ash(q):
            col, h = wood("#d9a866", 6)(q)
            y = q.v * q.L
            col = over(col, wrap(white, 2, .07)(q)[0], (y < .62) * 1.0)
            for t, color in ((.74, red), (.79, "#17161f")):
                col = over(col, color, q.aa(np.abs(q.v - t) - .016))
            return col, h
        lathe(c, "RightHand", a, prof, ash, u, 14, scale=1.3)
        R = rot_to(u)
        for d in (length - .28, length - .4):
            r = np.interp(d, [p[1] for p in prof], [p[0] for p in prof])
            c.tube("RightHand", [a + u * d + R @ np.array((math.cos(k) * r, math.sin(k) * r, 0)) for k in np.linspace(0, 2 * math.pi, 16, endpoint=False)], .016,
                   fab("#f4efe6", 1, .1), 6, closed=True)
    c.pin("RightHand", "RightHand", bat)
    c.on("body")
    return c


GENRE = "Anime"
CAST = {"ronin-kaze": ronin_kaze, "starlight-mimi": starlight_mimi, "shadow-kage": shadow_kage, "oni-rei": oni_rei, "pilot-hana": pilot_hana,
        "idol-yuzu": idol_yuzu, "delinquent-riku": delinquent_riku}
