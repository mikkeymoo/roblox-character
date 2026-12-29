"""Spooky-fun originals. Each function takes dressed=True for the full look, False for the plain body."""
import math

import numpy as np
from fabric import *  # noqa: F403
from figure import TORSO, Figure
from kit import V, interp, over, rgb, side_name, spow, ss, unit
from mathutils import Matrix
from wardrobe import long_hair, messy_hair

SLIM = [(-.4, .42, .30, .32, 2.6), (-.1, .44, .32, .34, 2.6), (.4, .39, .28, .30, 2.6), (.85, .50, .33, .34, 2.7), (1.2, .57, .34, .36, 2.7),
        (1.42, .45, .28, .31, 2.4), (1.56, .2, .19, .21, 2)]
ARM = [(-.15, .08, .09), (0, .17, .18), (.2, .17, .18), (.7, .13, .14), (1.32, .1, .105), (1.45, .1, .105)]
LEG = [(-.2, .2, .22), (.2, .21, .23), (.8, .15, .16), (1.62, .11, .12), (1.8, .11, .12)]
FLOOR = -2.24
NECK = 1.56


def rig(slug, dressed, tone, blush, keys=SLIM, density=225, tilt=.2):
    c = Figure(slug, dressed, tone, blush, density)
    c.set_torso(keys, .42, NECK, .16)
    c.set_limb("Arm", (.56, 0, 1.24), tilt, .7, 1.32, .14)
    c.set_limb("Leg", (.24, 0, -.2), .045, .8, 1.62, .14)
    return c


def bare(c, hand=.18, under="#2b2c36", ak=ARM, foot=True):
    c.nude(1.6, ak, 1.45, LEG, 1.8, (.3, FLOOR, .66, .38, .34), hand=hand, under=under)
    return c


# -------------------------------------------------------------------- geometry
def wall(c, part, outer, inner, paint, splits=(), **kw):
    """A sheet with real thickness: rows travel up (or down a limb), inner columns mirror the outer ones."""
    P = [np.concatenate([o, i[::-1]]) for o, i in zip(outer, inner)]
    return c.surf(part, P, paint, splits=splits, cap="strip", kind="solid", **{"bump": .7, **kw})


def teeth(n, depth, count, seed):
    """Zigzag lengths for a torn hem, one value per column."""
    r = np.random.default_rng(seed + 100)
    k = max(2, count)
    at = np.linspace(0, n - 1, 2 * k + 1)
    val = [depth * (r.uniform(.55, 1.0) if i % 2 else r.uniform(0, .2)) for i in range(2 * k + 1)]
    return np.interp(np.arange(n), at, val)


def around(c, z0, z1, off, paint, gap=None, rag=0.0, count=10, seed=0, thick=.035, rings=9, segs=36, flare=None, keys=None, wave=None, **kw):
    """Cloth wrapped around the body with an optional torn hem and open front. z0 is the lowest the hem reaches.

    Without a gap the seam goes to the back.
    """
    keys = keys or c.tkeys
    rings, segs = max(4, round(rings * .65)), round(segs * .8)  # doubled walls eat the triangle budget
    start =-math.pi / 2 if gap else math.pi / 2
    gap = gap or (lambda t: .006)
    base = z0 + rag
    levels = [np.full(segs, q) for q in np.linspace(base, z1, rings)]
    if rag:  # only the last row is torn, so patterns above the hem stay level
        levels.insert(0, base - teeth(segs, rag, count, seed))
    outer, inner, mean = [], [], []
    for z in levels:
        t = float(np.clip((z.mean() - z0) / (z1 - z0), 0, 1))
        a = start + np.linspace(gap(t), 2 * math.pi - gap(t), segs)
        k = np.array([interp(keys, q) for q in z])
        rx, rf, rb, n = k.T
        extra = off + (flare(t) if flare else 0) + (wave(t, a) if wave else 0)
        for rows, o in ((outer, extra), (inner, extra - thick)):
            co, si = np.cos(a), np.sin(a)
            rows.append(np.stack([(rx + o) * spow(co, 2 / n), np.where(si < 0, rf + o, rb + o) * spow(si, 2 / n), z], 1))
        mean.append(float(z.mean()))
    part, splits = c._split(mean, [(c.waist[0], "UpperTorso")], "LowerTorso")
    return wall(c, part, outer, inner, paint, splits, **kw)


def down_limb(c, s, kind, a, b, keys, paint, off=0.0, rag=0.0, count=6, seed=0, thick=.03, rings=9, segs=18, wave=None, **kw):
    side = side_name(s)
    o, d, mid, end, _ = c.limbs[side + kind]
    o, d = np.array(o), np.array(d)
    rings, segs = max(4, round(rings * .7)), max(14, round(segs * .85))
    Y =np.array((0, 1, 0))
    X = np.cross(Y, d)
    an = math.pi / 2 + np.linspace(.006, 2 * math.pi - .006, segs)
    levels = [np.full(segs, q) for q in np.linspace(a, b - rag, rings)]
    if rag:
        levels.append(b - rag + teeth(segs, rag, count, seed))
    outer, inner, mean = [], [], []
    for i, x in enumerate(levels):
        r = np.array([interp(keys, q) for q in x])
        shift = r[:, 2] if r.shape[1] > 2 else 0
        w = wave(i / (rings - 1), an) if wave else 0
        for rows, e in ((outer, off + w), (inner, off + w - thick)):
            rows.append(o + d * x[:, None] + Y * (np.zeros(segs) + shift)[:, None] + X * (np.cos(an) * (r[:, 0] + e))[:, None]
                        + Y * (np.sin(an) * (r[:, 1] + e))[:, None])
        mean.append(float(x.mean()))
    tip = side + ("Hand" if kind == "Arm" else "Foot")
    part, splits = c._split(mean, [(mid, f"{side}Lower{kind}"), (end, tip)], f"{side}Upper{kind}")
    return wall(c, part, outer, inner, paint, splits, side=-s, **kw)


def pants(c, hip, leg, lkeys=None, ends=(1.72, 1.72), rag=0.0, z_waist=.14, off=.03, seed=0, piece="bottom"):
    c.on(piece)
    lkeys = lkeys or [(-.2, .25, .28), (.1, .27, .31), (.8, .25, .28), (1.35, .27, .31), (1.62, .28, .32, -.01), (1.9, .27, .31, -.01)]
    o, d, *_ = c.limbs["LeftLeg"]
    zh = o.z - .22
    r = interp(lkeys, o.z - zh)
    low = (zh, o.x + d.x * (o.z - zh) + r[0] + .012 - off, r[1] + .012 - off, r[1] + .012 - off, 2.7)
    c.torso(zh, z_waist, off, hip, 9, 30, 0, (False, True), keys=[low] + [k for k in c.tkeys if k[0] > zh + .28], bump=.7)
    for s, end in zip((1, -1), ends):
        down_limb(c, s, "Leg", -.2, end, lkeys, leg, rag=rag, count=5, seed=seed + s, rings=20, segs=24, bump=1.1, tag=None)
    c.on("body")


def lathe(c, part, center, profile, paint, segs=28, rot=None, wob=None, **kw):
    """Solid of revolution. profile: (radius, z) from the bottom middle, out and over to the top middle."""
    a = math.pi / 2 + 2 * math.pi * np.arange(segs) / segs
    rows = []
    for i, (r, z) in enumerate(profile):
        rr = r * (wob(i, a) if wob else 1)
        rows.append(np.stack([rr * np.cos(a), rr * np.sin(a), np.full(segs, z)], 1))
    P = np.array(rows)
    if rot is not None:
        P = P @ np.array(rot).T
    return c.surf(part, P + np.array(center), paint, kind="solid", **{"bump": .6, **kw})


def turn(rx=0.0, ry=0.0):
    return np.array(Matrix.Rotation(rx, 3, "X") @ Matrix.Rotation(ry, 3, "Y"))


def spikes(c, part, pts, out, color, tip, ln=.16, w=.03, share="spike", seed=0, jitter=.5):
    paint = lambda q: (over(q.flat(color), tip, ss(.2, 1, q.v)) * (.8 + .4 * q.noise(.01, .2, 3))[..., None], q.zero)  # noqa: E731
    c.fringe(pts, out, paint, ln, w, share, part, jitter, seed, 4)


def ring_of_straw(c, part, center, axis, r, ln, n, seed, share="straw"):
    axis = unit(np.array(axis, float))
    u = unit(np.cross(axis, (0, 1, 0)))
    v = np.cross(axis, u)
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    out = [u * math.cos(k) + v * math.sin(k) for k in a]
    spikes(c, part, [np.array(center) + o * r for o in out], [o * .45 + axis for o in out], "#a9741f", "#ffe58a", ln, .022, share, seed, .8)


# -------------------------------------------------------------------- painters
def mottle(q, color, seed=0, amount=.12):
    return weave(q, color, .05, seed) * (1 + (q.noise(.18, .18, seed + 3, 3) - .5)[..., None] * amount * 2)


def dashes(q, col, mask, color, step=.06):
    return over(col, color, mask * (((q.X + q.Y) % step) < step * .65))


def folds(q, seed, amp=.028, n=24):
    return drape(q, n, .5, .5, .055, amp, .0, 1.0, seed=seed) + stacks(q, q.L * .86, q.L * .07, amp * .9, 4, .05, seed)


def fabric_of(base, seed=0, amp=.028, pattern=None, gloss=0.0, hem=None):
    def paint(q):
        q.gloss = gloss
        h = folds(q, seed, amp)
        col = mottle(q, base, seed, .1)
        if pattern:
            col, h = pattern(q, col, h)
        if hem is not None:
            col = dashes(q, col, q.aa(np.abs(q.P[..., 2] - hem) - .007), rgb(base) * 1.6 + .08)
        return col, h
    return paint


def leather(base, seed=0, wear="#a07a5c", stitchc="#d8b48a", seams=4):
    def paint(q):
        q.gloss = .34
        h = folds(q, seed, .03, 26) + (q.noise(.03, .03, seed, 2) - .5) * .006
        col = mottle(q, base, seed, .22)
        col = over(col, wear, np.clip((q.noise(.16, .22, seed + 5, 3) - .6) * 3.2, 0, 1) * .6)
        for i in range(seams):
            x = (i / seams - .5) * q.W + q.W / seams * .5
            h = seam(q, h, x, 0, x, q.L)
            col = dashes(q, col, q.aa(np.abs(q.dx(x + .035)) - .007), stitchc)
        for y in (.07, q.L - .07):
            col = dashes(q, col, q.aa(np.abs(q.Y - y) - .007), stitchc)
        return col, h
    return paint


def plaid(base, stripe, line, seed=0, per=.3):
    def paint(q):
        h = folds(q, seed, .03)
        col = weave(q, base, .06, seed)
        n = max(3, round(q.W / per))
        step = q.W / n
        for g in (((q.X / step) % 1 - .5) * step, ((q.Y / step) % 1 - .5) * step):
            col = over(col, stripe, q.aa(np.abs(g) - step * .2) * .55)
            col = over(col, line, q.aa(np.abs(np.abs(g) - step * .36) - .008) * .85)
        twill = np.sin((q.X + q.Y) * 2 * math.pi / .024)
        return col * (1 + .07 * twill[..., None]), h
    return paint


def diamonds(one, two, trim, seed=0, per=.34, gold="#ffd34d"):
    def paint(q):
        h = folds(q, seed, .026)
        n = max(3, round(q.W / per))
        a = q.X / q.W * n
        b = q.Y / (q.W / n * 1.35)
        u, v = a + b, a - b
        cell = (np.floor(u) + np.floor(v)) % 2
        col = weave(q, one, .05, seed)
        col = over(col, weave(q, two, .05, seed + 1), cell)
        edge = np.minimum(np.abs(u - np.round(u)), np.abs(v - np.round(v))) * q.W / n * .5
        col = over(col, trim, q.aa(edge - .009))
        h = h - np.exp(-(edge / .012) ** 2) * .009
        dot = np.hypot(u - np.round(u), v - np.round(v)) * q.W / n * .5 - .022
        col = over(col, gold, q.aa(dot))
        return col, h + q.aa(dot) * .012
    return paint


def patched(base, patches, seed=0, thread="#2a1a10"):
    """Burlap with sewn-on patches. patches: (x fraction of width, y fraction of length, w, h, color)."""
    def paint(q):
        h = folds(q, seed, .034)
        col = mottle(q, base, seed, .2)
        for axis in (q.X, q.Y):
            col = col * (1 + .1 * np.sin(axis * 2 * math.pi / .034))[..., None]
        for i, (x, y, w, hh, color) in enumerate(patches):
            d = q.box(x * q.W, y * q.L, w, hh, .025, .18 * (-1) ** i)
            fill = weave(q, color, .1, seed + i)
            check = (((q.X % .08) < .04) ^ ((q.Y % .08) < .04)) * 1.0
            col = over(col, fill * (1 - .16 * check[..., None]), q.aa(d))
            h = h + ss(.008, -.008, d) * .014
            col = over(col, thread, q.aa(np.abs(d) - .012) * ((((q.X - q.Y) % .065) < .022) | (((q.X + q.Y) % .065) < .022)))
        return col, h
    return paint


def torn(paint, holes):
    """Cut painted rips into any fabric. holes: (x, y, z, rx, rz, color seen through)."""
    def wrapped(q):
        col, h = paint(q)
        for i, (x, y, z, rx, rz, color) in enumerate(holes):
            P = q.P
            d = np.sqrt(((P[..., 0] - x) / rx) ** 2 + ((P[..., 1] - y) / .28) ** 2 + ((P[..., 2] - z) / rz) ** 2) - 1
            d = d + (q.noise(.04, .025, i + 9) - .5) * .9
            m = q.aa(d * min(rx, rz))
            col = over(col, color, m)
            threads = m * (q.noise(.3, .008, i + 4) > .66)
            col = over(col, "#e9e1d0", threads * .7)
            col = col * (1 - .45 * np.exp(-((d * min(rx, rz)) / .016) ** 2))[..., None]
            h = h * (1 - m) - m * .012
        return col, h
    return wrapped


def bone(seed=0, color="#efe4c4"):
    def paint(q):
        col = mottle(q, color, seed, .1)
        col = over(col, "#b59a72", np.clip((q.noise(.1, .1, seed + 8, 3) - .56) * 3, 0, 1) * .7)
        col = over(col, "#8a6f52", (np.abs(q.noise(.09, .2, seed + 2, 2) - .5) < .008) * (q.noise(.3, .3, seed) > .55) * .8)
        return col, (q.noise(.05, .05, seed + 1, 2) - .5) * .008
    return paint


def furry(base, tip, dark, seed=0, ln=.14):
    return fur(base, tip, dark, seed, None, ln)


def wood(base, dark):
    def paint(q):
        q.gloss = .25
        g = q.noise(.03, .6, 3, 2)
        return over(q.flat(base), dark, ss(.4, .7, g)), g * .006
    return paint


def glowing(core, edge):
    def paint(q):
        q.shade = .08
        q.gloss = .25
        r = ss(.0, 1.0, q.noise(.18, .2, 5, 2))
        return over(q.flat(core), edge, r), q.zero
    return paint


def stitches(f, pts, color="#2e2038", w=.011, ties=7, size=.035):
    f.stroke(pts, [w, w * 1.2, w], color)
    p = np.array(pts, float)
    k = np.linspace(0, 1, len(p))
    for t in np.linspace(.08, .92, ties):
        a = np.array([np.interp(t, k, p[:, 0]), np.interp(t, k, p[:, 1])])
        b = np.array([np.interp(t + .03, k, p[:, 0]), np.interp(t + .03, k, p[:, 1])])
        n = unit(np.array((a[1] - b[1], b[0] - a[0]))) * size
        f.stroke_poly([a - n, a + n], [w * .7, w * .9, w * .7], color)


def poly(f, pts):
    """Signed distance to a polygon in face space."""
    pts = np.array(pts, float)
    d = np.full(f.x.shape, 9.0)
    inside = np.zeros(f.x.shape, bool)
    for (ax, az), (bx, bz) in zip(pts, np.roll(pts, -1, 0)):
        ex, ez = bx - ax, bz - az
        t = np.clip(((f.x - ax) * ex + (f.z - az) * ez) / (ex * ex + ez * ez + 1e-12), 0, 1)
        d = np.minimum(d, np.hypot(f.x - ax - ex * t, f.z - az - ez * t))
        cross = (az > f.z) != (bz > f.z)
        inside ^= cross & (f.x < ax + (f.z - az) / (ez if ez else 1e-9) * ex)
    return np.where(inside, -d, d)


def boot_shafts(c, color, trim, top=1.2, buckles=2, cuff=None):
    c.on("shoes")
    keys = [(1.0, .17, .19), (1.2, .19, .21), (1.45, .17, .19), (1.72, .18, .2), (1.84, .18, .2)]
    for s in (1, -1):
        down_limb(c, s, "Leg", top, 1.82, keys, leather(color, 5, seams=2), off=.02, rings=9, segs=18, tag=None)
        if cuff:
            down_limb(c, s, "Leg", top - .03, top + .16, keys, leather(cuff, 6, seams=2), off=.055, rings=4, segs=18, tag=None)
        o, d, *_ = c.limbs[side_name(s) + "Leg"]
        for i in range(buckles):
            x = top + .22 + .2 * i
            r = interp(keys, x)
            a = np.linspace(0, 2 * math.pi, 18, endpoint=False)
            mid = o + d * x
            part = side_name(s) + "LowerLeg"
            c.tube(part, [mid + V(((r[0] + .035) * math.cos(k), (r[1] + .035) * math.sin(k), 0)) for k in a], .022, leather(trim, 2, seams=0), 5,
                   closed=True, share="bootstrap")
            c.ball(part, mid + V((0, -r[1] - .055, 0)), (.055, .022, .045), metal("#e8c35a"), 8, 5, n=4.0, share="bootbuckle")
    c.on("body")


def shoes(c, main, accent, sole, x=.3, L=1.0, W=.5, H=.46, other=None):
    def look(m, a, s):
        return dict(sole=s, upper=m, toe=m, panel=a, stripe=a, lace=s, tongue=a, tread=a)
    left = look(main, accent, sole)
    if other:
        right, original = look(*other), Figure._shoe_paint
        c._shoe_paint = lambda c0, X, Y, s, *rest: original(c0, X, Y, s, *rest[:3], left if s > 0 else right)
    c.sneakers(x, FLOOR, L, W, H, left)


# -------------------------------------------------------------------- zombie zed
def zombie_zed(dressed):
    tone, blush = "#93c46a", "#6f7f9a"
    c = rig("zombie-zed", dressed, tone, blush)
    deep = "#31402c"

    def draw(f):
        for s, r in ((1, .25), (-1, .18)):
            f.glow(s * .25, .03, r, r * .9, "#5b5a86", .6)
        f.eye(1, .25, .04, .2, .22, "#e8a21f", (-.015, -.01), .08, .0, .0, .46, .022, tone, .0, .42, white="#fdf6c9")
        f.eye(-1, .24, -.01, .13, .12, "#e8a21f", (.02, 0), .34, .06, -.1, .5, .022, tone, .0, .45, white="#fdf6c9")
        f.stroke([(.08, .3), (.24, .37), (.43, .29)], [.02, .04, .012], "#26301c", .03)
        f.stroke([(-.09, .17), (-.24, .2), (-.38, .25)], [.03, .036, .01], "#26301c", .03)
        f.mouth(.02, -.3, .46, .02, -.18, .28, .5, .045, lip="#5d8a4c", gap=.07)
        stitches(f, [(-.47, -.1), (-.33, -.19), (-.24, -.29)], ties=5)
        stitches(f, [(.0, .43), (.14, .34), (.22, .46)], ties=5, size=.03)
        f.glow(.36, -.2, .09, .06, "#c76b86", .55)
        f.glow(-.3, .3, .1, .08, "#5f8f55", .9)

    c.head(2.18, .62, .56, .56, .62, draw, 2.5, 2.5, .93, neck=(1.4, .17))
    c.ears(2.12, .16)
    c.nose(2.04, (.085, .075, .065))
    if not dressed:
        return bare(c)

    def hide(q):
        col, h = skin(tone, blush)(q)
        col = over(col, "#5f8f55", np.clip((q.noise(.16, .16, 4, 2) - .6) * 4, 0, 1) * .8)
        d = np.abs(q.Y - q.L * .62 - .03 * np.sin(q.X * 9))
        col = over(col, deep, q.aa(d - .009))
        col = over(col, deep, q.aa(np.abs(d) - .045) * ((q.X % .08) < .018))
        return col, h - np.exp(-(d / .02) ** 2) * .01

    c.torso(.0, .8, 0, hide, 9, 30, rim=(False, False))
    c.limb("Arm", .45, 1.4, ARM, hide, rings=9, rim=(False, False))
    c.hands(.19)
    c.limb("Leg", 1.1, 1.78, LEG, hide, rings=6, segs=12, rim=(False, False))
    pants(c, jeans_hip("#3d5578", "#8fa8c8", "#d9a24a", "#2b1d18", seed=4),
          torn(jeans_leg("#3d5578", "#8fa8c8", "#d9a24a", .45, rips=0, seed=8),
               [(.27, -.29, -.98, .17, .2, tone), (-.26, -.28, -1.3, .12, .09, tone), (-.33, -.27, -.62, .1, .07, deep)]),
          ends=(1.74, 1.42), rag=.2, seed=2)

    c.on("shirt")
    logo = words(["BRAINS?", "NO THANKS"], "#4b2a6b")

    def tee(q):
        h = folds(q, 6, .022)
        col = mottle(q, "#e8e0cc", 6, .12)
        u = q.P[..., 0] / 1.0 + .5
        v = .5 - (q.P[..., 2] - .86) / .5
        a = np.asarray(logo, float) / 255
        i = np.clip((v * a.shape[0] * 1.0).astype(int), 0, a.shape[0] - 1)
        j = np.clip(((u - .18) / .64 * a.shape[1]).astype(int), 0, a.shape[1] - 1)
        m = a[i, j, 3] * (q.P[..., 1] < 0) * (np.abs(q.P[..., 0]) < .31) * (v > 0) * (v < 1)
        col = over(col, a[i, j, :3], m)
        col = dashes(q, col, q.aa(np.abs(q.P[..., 2] - 1.45) - .008), "#8c8472")
        return col, h

    around(c, .24, 1.54, .04, torn(tee, [(.19, -.35, .5, .09, .07, tone), (-.24, -.34, 1.2, .07, .09, tone)]), rag=.24, count=7, seed=3, rings=14)

    c.on("jacket")
    wool, cream = "#5a2f82", "#f1e6c8"

    def body(q):
        h = folds(q, 11, .034)
        col = mottle(q, wool, 11, .16)
        z = q.P[..., 2]
        m = (z > .2) & (z < .36)
        col = over(col, "#ff8a1f", m * 1.0)
        col = over(col, cream, (np.abs(z - .28) < .022) * 1.0)
        for y in (1.34,):
            col = dashes(q, col, q.aa(np.abs(z - y) - .008), "#c9a6ec")
        return col, h

    around(c, .02, 1.5, .11, torn(body, [(-.45, .25, .7, .12, .1, "#2a1540")]), gap=lambda t: .42 + .06 * t, rag=.2, count=8, seed=8, thick=.07,
           rings=15, segs=40, flare=lambda t: .06 * (1 - t))
    trim = lambda q: (over(weave(q, "#ff8a1f", .05), cream, (((q.Y / .05) % 1) < .4) * .9), np.sin(q.X * 2 * math.pi / .045) * .007)  # noqa: E731
    pts = [(math.sin(a) * .42, -math.cos(a) * .32 + .02, 1.47 - .1 * max(0, math.cos(a)) ** 3) for a in np.linspace(.6, 2 * math.pi - .6, 26)]
    c.tube("UpperTorso", pts, .085, trim, 9, flat=.55, bump=1)
    z_art, d = art()
    d.polygon([(90, 80), (610, 80), (610, 210), (300, 490), (610, 490), (610, 620), (90, 620), (90, 490), (400, 210), (90, 210)], fill="#ff8a1f", outline="#f6ecd0", width=28)

    def patch(q):
        im, a = q.stamp(z_art, 0, q.L / 2, .27)
        return over(weave(q, cream, .08), im, a), a * .012
    p = c.front(.4, .98, tree=c.bvh(TORSO, ("jacket",)))
    c.ball("UpperTorso", p + V((0, -.012, 0)), (.16, .03, .17), patch, 18, 9, n=3.0, scale=2.0, ao=False)
    down_limb(c, 1, "Arm", -.12, 1.36, ARM, fabric_of(cream, 4, .034, lambda q, col, h: (over(col, "#ff8a1f", (q.Y > q.L - .16) * 1.0), h)),
              off=.07, rings=16, bump=1.2)
    down_limb(c, -1, "Arm", -.12, .82, ARM, fabric_of(cream, 7, .032), off=.075, rag=.26, count=6, seed=4, rings=12, bump=1.2)
    c.on("shoes")
    shoes(c, "#e0413a", "#ffd23f", "#f4efe0", L=1.02, W=.56, H=.5, other=("#5b4632", "#2f9c8f", "#c9b892"))

    c.on("bone")
    at = np.array((.31, -.33, -.99))
    ax = unit((.55, -.15, .82))
    side = unit(np.cross(ax, (0, 1, 0)))
    c.tube("LeftLowerLeg", [at - ax * .17, at, at + ax * .17], [.05, .042, .05], bone(3), 9)
    for e in (-1, 1):
        for k in (-1, 1):
            c.ball("LeftLowerLeg", at + ax * .18 * e + side * .045 * k, .062, bone(4), 9, 7, share="knob")
    c.on("body")
    messy_hair(c, "#3b2f57", "#8f74c4", "#181028", 66, .46, .14, 9, True, .42, -.2, .75, -.2, .12)
    return c


# -------------------------------------------------------------------- bones mcgee
def bones_mcgee(dressed):
    ivory, dim = "#efe4c4", "#a18a68"
    keys = [(-.4, .4, .26, .28, 2.5), (-.1, .42, .28, .3, 2.5), (.3, .25, .2, .24, 2.2), (.75, .46, .31, .33, 2.5), (1.15, .53, .32, .34, 2.6),
            (1.42, .42, .26, .29, 2.4), (1.56, .14, .14, .16, 2)]
    c = rig("bones-mcgee", dressed, ivory, dim, keys)
    ak = [(-.15, .05, .05), (0, .13, .13), (.2, .08, .08), (.55, .065, .065), (.7, .115, .115), (.85, .065, .065), (1.2, .06, .06), (1.34, .1, .09),
          (1.45, .06, .06)]

    def draw(f):
        for s in (1, -1):
            d = f.ell(s * .25, .02, .19, .2 - .012 * s, s * .28, 2.3)
            f.ink("#c3ab83", f.aa(d - .045))
            f.ink("#2a1d33", f.aa(d))
            f.ink("#120c1a", f.aa(d + .05, 6))
            f.glow(s * .23, .0, .075, .075, "#35f0d8", .75)
            f.ink("#59ffe4", f.aa(np.hypot(f.x - s * .23, f.z) - .052))
            f.ink("#ffffff", f.aa(np.hypot(f.x - s * .23 + .018, f.z - .02) - .018))
            f.h = f.h - .05 * f.aa(d, 5)
            f.stroke([(s * .08, .25 + .02 * s), (s * .25, .31 + .03 * s), (s * .45, .24)], [.012, .024, .006], "#7a6248")
        nose = np.minimum(f.ell(-.028, -.19, .032, .055, -.55), f.ell(.028, -.19, .032, .055, .55))
        f.ink("#2a1d33", f.aa(nose))
        curve = -.35 + .5 * f.x ** 2
        f.ink("#2a1d33", f.aa(np.maximum(np.abs(f.z - curve) - .075, np.abs(f.x) - .33)))
        for row in (.036, -.036):
            for i in range(-4, 5):
                tooth = f.ell(i * .072, -.35 + .5 * (i * .072) ** 2 + row, .032, .034, 0, 3.5)
                f.ink("#fffaea" if (i, row) != (2, .036) else "#ffd04a", f.aa(tooth))
        for s in (-1, 1):
            f.stroke([(s * .3, -.31), (s * .39, -.29), (s * .44, -.22)], [.014, .012, .004], "#6e5640")
            f.glow(s * .42, -.17, .1, .09, "#b89a70", .6)
        f.stroke([(.1, .5), (.17, .4), (.12, .34), (.2, .27)], [.004, .012, .009, .003], "#5a4632", .012)
        P = f.c.P
        back = ss(0, .3, f.c.N[..., 1])
        f.col = over(f.col, "#b39c74", np.clip((f.c.noise(.14, .14, 12, 3) - .55) * 3, 0, 1) * .55)
        for x0, z0, x1, z1 in ((0, .58, .05, .36), (.05, .36, -.04, .2), (-.04, .2, .02, .02), (.05, .36, .2, .26), (-.04, .2, -.17, .14),
                               (-.3, -.22, -.1, -.3), (-.1, -.3, .08, -.24), (.08, -.24, .3, -.32)):
            ex, ez = x1 - x0, z1 - z0
            t = np.clip(((f.x - x0) * ex + (f.z - z0) * ez) / (ex * ex + ez * ez), 0, 1)
            d = np.hypot(f.x - x0 - ex * t, f.z - z0 - ez * t) - .009 + (P[..., 1] < 0) * 9
            f.col = over(f.col, "#5a4632", np.clip(.5 - d * f.c.dens, 0, 1) * back)

    def skull(P):
        x, z = P[..., 0], P[..., 2] - 2.18
        k = np.exp(-((z + .28) / .13) ** 2)
        P[..., 0] *= 1 - .1 * k
        low = ss(-.25, -.45, z)
        P[..., 0] *= 1 - .07 * low
        front = P[..., 1] < 0
        for s in (1, -1):
            d = ((x - s * .25) / .2) ** 2 + ((z - .02) / .2) ** 2
            P[..., 1] += np.where(front, .09 * np.clip(1 - d, 0, 1) ** .6, 0)
        return P

    c.head(2.18, .62, .55, .57, .61, draw, 2.4, 2.4, .86, neck=(1.4, .09), shape=skull, segs=36, rows=24)
    if not dressed:
        def bones_on_dark(q):
            col = weave(q, "#2d2838", .05)
            x, y, z = q.P[..., 0], q.P[..., 1], q.P[..., 2]
            ribs = np.zeros_like(x)
            for z0 in (.68, .86, 1.04, 1.22):
                ribs = np.maximum(ribs, q.aa(np.abs(z - z0 + .12 * x * x + .06 * (y < 0) * np.abs(x)) - .045) * (np.abs(x) < .45))
            ribs = np.maximum(ribs, q.aa(np.abs(x) - .06) * (z > -.05) * (z < 1.45))
            ribs = np.maximum(ribs, q.aa(np.hypot(np.abs(x) - .17, (z + .1) * 1.3) - .15))
            return over(col, ivory, ribs), ribs * .025

        c.torso(-.5, 1.6, 0, bones_on_dark, 16, 24, rim=(False, False))
        c.limb("Arm", -.15, 1.45, ak, bone(1), rings=15, segs=12, rim=(False, False))
        c.limb("Leg", -.2, 1.8, [(-.2, .08, .08), (0, .14, .14), (.2, .09, .09), (.65, .08, .08), (.8, .13, .13), (.95, .08, .08), (1.6, .07, .07),
                                (1.8, .09, .09)], bone(2), rings=15, segs=12, rim=(False, False))
        c.hands(.18, bone(5))
        c.barefoot(.3, FLOOR, .62, .34, .3)
        return c

    c.on("body")
    core = lambda q: (mottle(q, "#2b2038", 3, .2), q.zero)  # noqa: E731
    c.torso(-.1, 1.48, -.13, core, 12, 24, rim=(False, False))
    for i in range(9):
        z = .06 + .165 * i
        c.ball("UpperTorso" if z > .42 else "LowerTorso", (0, -interp(keys, z)[1] + .13, z), (.085, .075, .065), bone(7), 8, 5, share="vert")
    for i, z in enumerate((.68, .85, 1.02, 1.19, 1.34)):
        wide = (.9, 1.0, 1.02, .96, .8)[i]
        for s in (1, -1):
            pts = []
            for t in np.linspace(0, 1, 12):
                a = -math.pi / 2 + s * (2.5 - 2.42 * t)
                zz = z + .1 * (1 - t) - .09 * math.sin(t * math.pi * .9)
                rx, rf, rb, n = interp(keys, z)
                co, si = math.cos(a), math.sin(a)
                pts.append(((rx * wide - .02) * spow(co, .8), ((rf if si < 0 else rb) - .02) * spow(si, .8), zz))
            c.tube("UpperTorso", pts, np.linspace(.04, .05, 12), bone(9 + i), 8, share=f"rib{i}{s}")
    front = lambda z: -interp(keys, z)[1] - .005  # noqa: E731
    c.tube("UpperTorso", [(0, front(z), z) for z in np.linspace(.66, 1.4, 7)], [.04, .07, .06, .066, .075, .085, .04], bone(20), 8, flat=.55,
           up=(0, -1, 0))
    for s in (1, -1):
        c.tube("UpperTorso", [(s * .03, front(1.38) - .02, 1.4), (s * .24, -.3, 1.47), (s * .47, -.14, 1.42)], [.05, .032, .055], bone(21), 8)
    c.ball("LowerTorso", (0, -.02, .1), (.34, .2, .13), bone(22), 14, 8, n=2.4)
    c.hands(.19, bone(5))

    jeans = jeans_leg("#2f3140", "#70738a", "#d7d9e4", .5, rips=1, seed=12, stack=1.6)
    bag = [(-.2, .24, .28), (.1, .27, .31), (.8, .27, .31), (1.35, .31, .36), (1.62, .34, .39, -.02), (1.9, .32, .37, -.02)]
    pants(c, jeans_hip("#2f3140", "#70738a", "#d7d9e4", "#6a2c2c", seed=13), jeans, bag, (1.78, 1.78), z_waist=.16)
    c.on("belt")
    pts = [(.3, -.33, .02), (.4, -.36, -.22), (.5, -.26, -.36), (.56, -.04, -.26), (.5, .16, -.02)]
    line = [np.array([np.interp(t, np.linspace(0, 1, 5), [p[k] for p in pts]) for k in range(3)]) for t in np.linspace(0, 1, 26)]
    c.tube("LowerTorso", line, [.028 + .012 * (i % 2) for i in range(26)], metal("#cfd6e6"), 6)

    c.on("jacket")
    hide = leather("#443040", 3, "#9b6f8a", "#e6c7d8", 6)
    around(c, .3, 1.53, .14, hide, gap=lambda t: .78 - .22 * t, thick=.075, rings=15, segs=40, flare=lambda t: .02 * math.sin(t * 3))
    around(c, .24, .42, .18, leather("#2c1f2b", 4, seams=8), gap=lambda t: .76, thick=.09, rings=5, segs=40)
    for s in (1, -1):
        down_limb(c, s, "Arm", -.13, 1.27, [(-.15, .08, .09), (0, .18, .19), (.6, .14, .15), (1.0, .15, .16), (1.3, .1, .11)], hide, off=.045,
                  rings=18, bump=1.2)
        down_limb(c, s, "Arm", 1.14, 1.28, ak, leather("#2c1f2b", 8, seams=2), off=.085, rings=4)
        # lapel
        tree = c.bvh(TORSO, ("jacket",))
        pts = [np.array(c.front(s * x, z, tree=tree)) + (0, -.025, 0) for x, z in ((.3, 1.46), (.38, 1.27), (.4, 1.08), (.37, .86))]
        c.tube("UpperTorso", pts, [.07, .14, .09, .015], leather("#5a3f55", 6, seams=1), 8, flat=.28, up=(0, -1, 0))
        for i, (x, z) in enumerate(((.42, 1.24), (.47, 1.12), (.55, 1.32), (.48, .62), (.56, .62))):
            c.ball("UpperTorso", c.front(s * x, z, tree=tree) + V((0, -.02, 0)), .032, metal("#dfe4f0"), 8, 5, share="stud")
    c.on("bandana")
    red = lambda q: (over(mottle(q, "#d6313c", 4, .1), "#fff2e0", (np.hypot((q.X % .13) - .065, (q.Y % .13) - .065) < .022) * 1.0), folds(q, 2, .02))  # noqa: E731
    pts = [(.24 * math.sin(a), -.22 * math.cos(a) + .01, 1.54 - .07 * max(0, math.cos(a))) for a in np.linspace(0, 2 * math.pi, 22, endpoint=False)]
    c.tube("UpperTorso", pts, .085, red, 9, closed=True, bump=1)
    for s in (1, -1):
        c.tube("UpperTorso", [(s * .02, -.3, 1.42), (s * .1, -.38, 1.27), (s * .13, -.4, 1.12)], [.07, .075, .008], red, 7, flat=.4, up=(0, -1, 0))
    c.ball("UpperTorso", (0, -.31, 1.43), (.09, .07, .075), red, 9, 6)
    c.on("shoes")
    shoes(c, "#2b2a33", "#d6313c", "#f2eee2", L=1.04, W=.56, H=.56)

    c.on("hat")
    rot = turn(-.08, .2)
    felt = lambda q: (mottle(q, "#2d2537", 2, .18), (q.noise(.2, .2, 3) - .5) * .008)  # noqa: E731
    mid = np.array((.04, .03, 2.66))
    lathe(c, "Head", mid, [(.2, -.03), (.62, -.04), (.82, .0), (.84, .045), (.79, .055), (.62, .025), (.47, .05), (.44, .3), (.47, .56), (.5, .66),
                           (.46, .69), (.2, .7)], felt, 32, rot)
    band = lambda q: (over(weave(q, "#d6313c", .06), "#ffd04a", ((np.abs(q.Y - q.L / 2) > q.L * .3)) * 1.0), q.zero)  # noqa: E731
    lathe(c, "Head", mid, [(.45, .06), (.5, .08), (.49, .21), (.44, .22)], band, 32, rot)
    pin = mid + rot @ np.array((.14, -.5, .15))
    c.ball("Head", pin, (.085, .045, .08), bone(30), 10, 7)
    for s in (1, -1):
        c.ball("Head", pin + rot @ np.array((s * .03, -.042, .012)), .019, plain("#2a1d33"), 6, 4, share="pineye")
    for i, col in enumerate(("#35f0d8", "#8d5bff")):
        base = mid + rot @ np.array((-.36 + .1 * i, -.32 - .05 * i, .18))
        tip = base + rot @ np.array((-.22 + .06 * i, -.02, .46 - .1 * i))
        c.tube("Head", [base, (base + tip) / 2 + (-.05, 0, .02), tip], [.03, .075, .006], plain(col, .2, .1), 7, flat=.25, up=(0, -1, 0))
    c.on("body")
    return c


# -------------------------------------------------------------------- jack hollow
def jack_hollow(dressed):
    tone, blush = "#a57a48", "#7a5230"
    c = rig("jack-hollow", dressed, tone, blush, tilt=.24)
    rind = "#f57c14"

    def draw(f):
        az = np.arctan2(f.x, -f.c.P[..., 1])
        groove = np.abs(np.sin(az * 5 + math.pi / 2)) ** .6
        f.col = f.col * (.62 + .38 * groove)[..., None]
        f.glow(.0, .38, .5, .16, "#ffae2e", .6)
        f.col = f.col * (1 + (f.c.noise(.015, .25, 4) - .5) * .18)[..., None]
        f.mask = ss(.02, .14, -f.c.N[..., 1])
        eyes = [poly(f, [(s * .1, -.02), (s * .43, -.04), (s * .34, .23 + .02 * s)]) for s in (1, -1)]
        nose = poly(f, [(-.075, -.13), (.075, -.13), (0, -.01)])
        top = [(-.46, -.15), (-.31, -.24), (-.22, -.2), (-.17, -.31), (-.05, -.27), (.04, -.3), (.09, -.21), (.2, -.27), (.25, -.2), (.33, -.22),
               (.47, -.12)]
        low = [(.37, -.33), (.24, -.42), (.17, -.34), (.07, -.36), (.01, -.46), (-.14, -.44), (-.17, -.38), (-.27, -.4), (-.38, -.3)]
        mouth = poly(f, top + low)
        d = np.minimum(np.minimum(eyes[0], eyes[1]), np.minimum(nose, mouth))
        f.glow(0, -.1, .55, .4, "#ffc23a", .25)
        f.ink("#ffb52e", f.aa(d - .045) * .75)
        f.ink("#5a1d05", f.aa(d - .024))
        inside = f.aa(d)
        f.ink("#ffa61c", inside)
        f.ink("#ffd93d", f.aa(d + .022, 3))
        f.ink("#fff6a8", f.aa(d + .05, 6))
        f.h = f.h - .06 * f.aa(d - .012, 3)
        f.c.shade = .8 - .75 * f.aa(d - .01)

    def gourd(P):
        x, y = P[..., 0], P[..., 1] - .0
        az = np.arctan2(x, -y)
        k = .9 + .12 * np.abs(np.sin(az * 5 + math.pi / 2)) ** .6
        z = (P[..., 2] - 2.2) / .6
        P[..., 0] *= k
        P[..., 1] *= k
        P[..., 2] -= .09 * np.sign(z) * np.clip(np.abs(z) - .55, 0, 1) * np.exp(-((x / .25) ** 2 + (y / .25) ** 2)) * 2
        return P

    c.head(2.2, .7, .62, .62, .6, draw, 2.25, 2.25, 1.0, color=rind, shape=gourd, segs=60, rows=22, neck=(1.4, .15))
    if not dressed:
        return bare(c)

    burlap, dark = "#8a6436", "#4f3a26"
    c.torso(.0, 1.52, .01, patched("#b9925a", []), 12, 28, rim=(False, False))
    c.limb("Arm", .9, 1.36, ARM, patched("#b9925a", []), rings=6, rim=(False, False))
    c.hands(.19, plain("#7a4e2a", .15, .1))
    c.limb("Leg", 1.2, 1.7, LEG, patched("#b9925a", []), rings=5, segs=12, rim=(False, False))
    pants(c, patched("#3f4c66", [(.2, .35, .22, .2, "#8c3b2e")], 8),
          patched("#3f4c66", [(.02, .5, .24, .24, "#c08a2e"), (-.25, .2, .18, .2, "#8c3b2e")], 9), ends=(1.55, 1.5), rag=.18, seed=7)

    c.on("shirt")
    around(c, .14, 1.54, .045, patched("#d9b877", [(.1, .45, .2, .2, "#7c8a4a")], 5), rag=.1, count=9, seed=2)
    c.on("belt")
    rope = lambda q: (over(q.flat("#e0bd74"), "#8a6428", ((q.Y * 3 + q.u * 2) % .16 < .06) * 1.0), np.sin((q.Y * 3 + q.u * 2) * 40) * .008)  # noqa: E731
    pts = [(.53 * spow(math.cos(a), .8), .42 * spow(math.sin(a), .8), .3) for a in np.linspace(0, 2 * math.pi, 34, endpoint=False)]
    c.tube("LowerTorso", pts, .042, rope, 7, closed=True)
    for s in (1, -1):
        c.tube("LowerTorso", [(.12, -.45, .3), (.12 + .08 * s, -.5, .1), (.12 + .12 * s, -.52, -.14 - .05 * s)], [.038, .038, .045], rope, 7)
    c.ball("LowerTorso", (.12, -.45, .3), (.085, .06, .07), rope, 9, 6)

    c.on("coat")
    coat = patched(burlap, [(-.43, .2, .24, .26, "#8c3b2e"), (-.07, .34, .24, .26, "#b8862c"), (-.3, .3, .28, .3, "#4f6b4a"), (-.19, .66, .2, .22, "#8c3b2e")], 3)
    around(c, -1.0, 1.53, .11, coat, gap=lambda t: .42 + .5 * (1 - t) ** 1.5, rag=.34, count=11, seed=6, thick=.06, rings=20, segs=46,
           flare=lambda t: .24 * (1 - t) ** 1.6, bump=1)
    for s in (1, -1):
        down_limb(c, s, "Arm", -.13, 1.18, [(-.15, .08, .09), (0, .18, .19), (.7, .15, .16), (1.3, .19, .2)],
                  patched(burlap, [(.05, .46, .2, .2, "#4f6b4a" if s > 0 else "#8c3b2e")], 4 + s), off=.05, rag=.2, count=6, seed=s + 3, rings=16, bump=1.1)
        tree = c.bvh(TORSO, ("coat",))
        pts = [np.array(c.front(s * x, z, tree=tree)) + (0, -.02, 0) for x, z in ((.24, 1.46), (.33, 1.27), (.35, 1.05), (.37, .82))]
        c.tube("UpperTorso", pts, [.07, .12, .08, .015], patched(dark, [], 6), 8, flat=.28, up=(0, -1, 0))
    for x, z in ((-.42, .66), (-.45, .44)):
        p = c.front(x, z, tree=c.bvh(TORSO, ("coat",)))
        c.ball("LowerTorso" if z < .42 else "UpperTorso", p + V((0, -.02, 0)), (.055, .025, .055), leather("#2a1c12", seams=0), 10, 6)

    c.on("straw")
    for s in (1, -1):
        o, d, *_ = c.limbs[side_name(s) + "Arm"]
        ring_of_straw(c, side_name(s) + "LowerArm", o + d * 1.04, d, .11, .34, 30, s + 2)
        o, d, *_ = c.limbs[side_name(s) + "Leg"]
        ring_of_straw(c, side_name(s) + "LowerLeg", o + d * 1.36, d, .15, .3, 26, s + 5)
    a = np.linspace(0, 2 * math.pi, 48, endpoint=False)
    spikes(c, "UpperTorso", [(.24 * math.sin(k), -.21 * math.cos(k), 1.55) for k in a],
           [(math.sin(k), -math.cos(k), -.25 + .5 * (i % 3 == 0)) for i, k in enumerate(a)], "#a9741f", "#ffe58a", .34, .026, "neckstraw", 4)
    c.on("scarf")
    scarf = fabric_of("#6f8f3a", 3, .025, lambda q, col, h: (over(col, "#e8a82a", (((q.Y / .18) % 1) < .35) * .85), h))
    pts = [(.33 * math.sin(k), -.3 * math.cos(k), 1.5 - .06 * max(0, math.cos(k))) for k in np.linspace(0, 2 * math.pi, 24, endpoint=False)]
    c.tube("UpperTorso", pts, .09, scarf, 9, closed=True, bump=1)
    tree = c.bvh(TORSO, ("coat", "shirt"))
    tail = [np.array(c.front(x, z, tree=tree)) + (0, -.06, 0) for x, z in ((-.12, 1.4), (-.2, 1.15), (-.22, .9), (-.27, .66))]
    c.tube("UpperTorso", tail, [.08, .11, .12, .11], scarf, 9, flat=.3, up=(0, -1, 0))
    for i in range(-2, 3):
        c.tube("UpperTorso", [tail[-1] + (i * .045, 0, .02), tail[-1] + (i * .055, -.01, -.16)], [.022, .006], plain("#e8a82a"), 5, share="tassel")

    c.on("stem")
    stalk = lambda q: (over(mottle(q, "#6f7f2e", 2, .2), "#3f4a1a", (np.sin(q.u * 2 * math.pi * 6) > .4) * .8), np.sin(q.u * 2 * math.pi * 6) * .012)  # noqa: E731
    c.tube("Head", [(0, .02, 2.68), (.01, .02, 2.86), (.09, .0, 3.02), (.2, -.02, 3.08)], [.17, .11, .085, .075], stalk, 12, bump=1)
    vine = [(.05 + .34 * t + .09 * (1 - t * .5) * math.sin(t * 13), -.1 - .1 * t, 2.82 + .06 * math.cos(t * 13) - .16 * t * t) for t in np.linspace(0, 1, 34)]
    c.tube("Head", vine, np.linspace(.028, .012, 34), plain("#6f9a32", .2, .08), 6)

    def leaf(q):
        x = q.P[..., 0] + .27
        vein = np.abs(x * .5 - (q.P[..., 1] + .12) * .8)
        return over(mottle(q, "#4f8f2e", 5, .2), "#a8cf54", q.aa(vein - .008)), q.noise(.08, .08, 3) * .012
    c.tube("Head", [(-.08, -.03, 2.8), (-.22, -.12, 2.88), (-.38, -.2, 2.86), (-.5, -.25, 2.77)], [.03, .15, .13, .008], leaf, 10, flat=.14, up=(0, 0, 1))
    c.on("shoes")
    shoes(c, "#5a3a22", "#2f2016", "#b99a66", L=1.0, W=.52, H=.46)
    boot_shafts(c, "#5a3a22", "#2f2016", 1.45, 1)

    c.on("lantern")
    g = np.array(c.grip(-1)) + (-.03, -.04, -.02)
    part = "RightHand"
    iron = leather("#35313c", 9, "#8a7f8c", "#8a7f8c", 0)
    mid = g + (0, -.02, -.62)
    c.tube(part, [g + (.17 * math.cos(a), -.02, -.2 + .2 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 20, endpoint=False)], .024, iron, 6, closed=True)
    c.ball(part, mid, (.21, .21, .24), glowing("#fff3a0", "#ffa51e"), 18, 11, n=2.6)
    lathe(c, part, mid, [(.05, .17), (.27, .2), (.25, .25), (.1, .36), (.06, .43), (.02, .45)], iron, 16)
    lathe(c, part, mid, [(.05, -.33), (.22, -.32), (.25, -.24), (.2, -.19), (.05, -.18)], iron, 16)
    for a in np.linspace(.4, 2 * math.pi + .4, 6, endpoint=False):
        c.tube(part, [mid + (r * math.cos(a), r * math.sin(a), z) for r, z in ((.19, -.22), (.235, -.08), (.235, .08), (.19, .22))], .019, iron, 5,
               share="bar")
    c.on("body")
    return c


# -------------------------------------------------------------------- ghost bride
def ghost_bride_vesper(dressed):
    tone, blush = "#c4dcf4", "#8f9fe0"
    keys = [(-.4, .42, .3, .33, 2.5), (-.1, .43, .31, .34, 2.5), (.4, .3, .22, .24, 2.4), (.85, .42, .31, .3, 2.5), (1.2, .48, .29, .31, 2.6),
            (1.42, .38, .23, .26, 2.3), (1.56, .15, .15, .17, 2)]
    c = rig("ghost-bride-vesper", dressed, tone, blush, keys, tilt=.36)
    ak = [(-.15, .06, .07), (0, .13, .14), (.3, .11, .12), (.7, .095, .1), (1.32, .075, .08), (1.45, .075, .08)]

    def draw(f):
        for s in (1, -1):
            d = f.ell(s * .25, -.02, .165, .19, s * .1, 2.2)
            f.glow(s * .25, -.02, .23, .25, "#6e79c4", .85)
            f.ink("#23255a", f.aa(d))
            f.ink("#0e0e30", f.aa(d + .045, 8))
            iris = np.hypot(f.x - s * .235, f.z + .035) - .072
            f.ink("#4fb8ff", f.aa(iris))
            f.ink("#d8fbff", f.aa(iris + .028, 4))
            f.ink("#ffffff", f.aa(np.hypot(f.x - s * .235 + .03, f.z - .005) - .024))
            f.ink("#ffffff", f.aa(np.hypot(f.x - s * .235 - .025, f.z + .07) - .011))
            f.stroke_poly([(s * .08, .09), (s * .17, .17), (s * .3, .18), (s * .42, .09), (s * .49, .12)], [.006, .022, .026, .016, .002], "#1b1638")
            for k in range(3):
                f.stroke_poly([(s * (.34 + .035 * k), .14 - .045 * k), (s * (.42 + .035 * k), .2 - .06 * k)], [.012, .002], "#1b1638")
            f.stroke([(s * .1, .27), (s * .25, .33), (s * .4, .29)], [.008, .015, .004], "#6a72b8")
            f.glow(s * .36, -.27, .11, .07, "#9d7fe0", .65)
        f.stroke([(.3, -.2), (.32, -.29), (.31, -.34)], [.004, .012, .018], "#7fd4ff")
        f.ink("#ffffff", f.aa(np.hypot(f.x - .302, f.z + .335) - .007))
        f.stroke([(-.015, -.22), (0, -.235), (.015, -.22)], [.003, .008, .003], "#7a86c4")
        f.stroke([(-.075, -.34), (0, -.318), (.075, -.34)], [.004, .02, .004], "#6c58b4")
        f.stroke([(-.05, -.352), (0, -.368), (.05, -.352)], [.003, .02, .003], "#8f7cd4")

    c.head(2.16, .62, .56, .56, .62, draw, 2.4, 2.4, .9, neck=(1.4, .12))
    c.ears(2.08, .12)
    if not dressed:
        return bare(c, .16, "#5a6090", ak)

    pale = skin(tone, blush)
    c.torso(.95, 1.55, 0, pale, 6, 28, rim=(False, False))
    c.limb("Arm", -.05, 1.4, ak, pale, rings=10, rim=(False, False))
    c.hands(.16)
    c.limb("Leg", -.1, 1.74, LEG, pale, rings=8, segs=10, rim=(False, False))  # hidden by the gown, but R15 needs every leg part

    def gown(q):
        z = q.P[..., 2]
        stops = [-2.2, -1.6, -1.0, -.4, .2, .8, 1.3]
        tint = ["#232c68", "#3d55a0", "#628fc8", "#96bfe4", "#cfe0f6", "#eef3ff", "#f8faff"]
        col = np.stack([np.interp(z, stops, [rgb(t)[k] for t in tint]) for k in range(3)], -1)
        col = col * (1 + (q.noise(.16, .5, 3, 3) - .5) * .22 + q.grain(.025, 2))[..., None]
        h = folds(q, 5, .026, 18)
        a = np.arctan2(q.P[..., 0], -q.P[..., 1])
        h = h + .035 * np.sin(a * 17 + np.sin(z * 5)) * ss(.2, -.4, z)
        return col, h

    def lace(edge):
        def paint(q):
            col, h = gown(q)
            a, b = q.X / .15, q.Y / .15
            b = b + .5 * (np.floor(a) % 2)
            r = np.hypot((a % 1) - .5, (b % 1) - .5)
            motif = (np.abs(r - .28) < .07) | (r < .09)
            net = (np.abs(((q.X + q.Y) / .06) % 1 - .5) < .07) | (np.abs(((q.X - q.Y) / .06) % 1 - .5) < .07)
            col = over(col, "#7488c4", net * .28)
            col = over(col, "#ffffff", motif * edge)
            return col, h * .6 + motif * .009
        return paint

    c.on("dress")
    around(c, .36, 1.2, .035, lace(.85), rings=11, wave=lambda t, a: -.0, thick=.03)
    satin = lambda q: (mottle(q, "#6a55b8", 3, .14) * (1 + .12 * np.sin(q.Y * 70))[..., None], np.sin(q.Y * 70) * .008)  # noqa: E731
    around(c, .32, .52, .075, satin, rings=6, gap=lambda t: .006, thick=.04)
    skirt = [(-2.0, .9, .82, .86, 2.1), (-1.4, .8, .72, .77, 2.1), (-.8, .66, .58, .63, 2.1), (-.2, .53, .44, .48, 2.2), (.2, .39, .31, .34, 2.3),
             (.45, .3, .22, .24, 2.4)]
    pleat = lambda amp: (lambda t, a: amp * (1 - t) * np.sin(a * 11))  # noqa: E731
    around(c, -2.08, .4, .0, gown, keys=skirt, rag=.55, count=13, seed=4, rings=20, segs=72, wave=pleat(.055), bump=.8)
    around(c, -1.35, .42, .07, gown, keys=skirt, rag=.52, count=11, seed=9, rings=15, segs=60, wave=pleat(.06), bump=.8)
    around(c, -.6, .44, .13, lace(.7), keys=skirt, rag=.36, count=10, seed=15, rings=10, segs=52, wave=pleat(.045), bump=.8)
    for s in (1, -1):
        c.limb("Arm", -.12, .34, [(-.12, .08, .09), (.04, .2, .21), (.24, .18, .19), (.34, .11, .12)], lace(.8), off=.02, rings=10, segs=20,
               sides=(s,), rim=(False, False))
        down_limb(c, s, "Arm", .72, 1.34, [(.72, .1, .11), (1.0, .14, .15), (1.4, .27, .28)], lace(.7), rag=.26, count=6, seed=s + 8, rings=10, bump=.8)
    front = c.bvh(TORSO, ("dress",))
    c.on("necklace")
    pts = [(.2 * math.sin(a), -.19 * math.cos(a), 1.49 - .1 * max(0, math.cos(a)) ** 3) for a in np.linspace(0, 2 * math.pi, 30, endpoint=False)]
    c.tube("UpperTorso", pts, .022, metal("#e8edfb"), 6, closed=True)
    c.ball("UpperTorso", c.front(0, 1.26, tree=front) + V((0, -.04, 0)), (.07, .04, .09), glowing("#c8fbff", "#4fb8ff"), 12, 8)
    c.on("shoes")
    shoes(c, "#e4ecff", "#b9c8f2", "#cfdcfa", x=.27, L=.82, W=.42, H=.36)

    long_hair(c, "#e2e6ff", "#a99cf0", "#7a7fc4", 1.15, .15, 4, 24)

    c.on("veil")

    def gauze(q):
        z = q.P[..., 2]
        col = over(weave(q, "#e9f1ff", .04), "#9fb6e8", ss(2.0, .1, z))
        net = (np.abs(((q.X + q.Y) / .075) % 1 - .5) < .06) | (np.abs(((q.X - q.Y) / .075) % 1 - .5) < .06)
        col = over(col, "#ffffff", net * .6)
        col = over(col, "#ffffff", (np.hypot((q.X % .24) - .12, (q.Y % .24) - .12) < .028) * 1.0)
        return col, drape(q, 14, 1.57, 1.4, .08, .035, 0, 1, jitter=.15, seed=3)

    vk = [(-.55, .98, .5, .86, 2.1), (.3, .8, .4, .8, 2.1), (1.2, .76, .42, .76, 2.2), (1.75, .74, .6, .72, 2.3), (2.3, .72, .62, .7, 2.4),
          (2.62, .6, .54, .59, 2.3), (2.8, .42, .38, .42, 2.1), (2.9, .06, .06, .08, 2)]
    around(c, -.55, 2.89, .02, gauze, keys=vk, gap=lambda t: float(np.interp(t, [0, .55, .72, .86, 1], [1.95, 1.75, 1.3, .8, .006])), rag=.35, count=8,
           seed=21, thick=.025, rings=22, segs=40, bump=.8)
    c.on("crown")
    petals = ("#8d7bd8", "#c9b6f4", "#6d9fd8", "#d79ac4")
    for i, az in enumerate(np.linspace(-1.35, 1.35, 7)):
        p, n = c.head_point(az, 2.6, .11)
        rose(c, "Head", p, n, .1 + .03 * (1 - abs(az) / 1.35), petals[i % 4], f"crown{i % 4}")
        if i < 6:
            p, n = c.head_point(az + .22, 2.62, .1)
            c.tube("Head", [p, p + n * .07 + (.03, 0, .04), p + n * .08 + (.08, 0, .07)], [.025, .058, .006], plain("#6f9c98", .1, .1), 6, flat=.25,
                   up=tuple(n))

    c.on("bouquet")
    g = np.array(c.grip(-1)) + (-.02, -.13, .02)
    part = "RightHand"
    r = np.random.default_rng(7)
    stem = plain("#5d6b3a", .1, .1)
    c.tube(part, [g + (.03, .02, -.34), g, g + (-.02, -.03, .16)], [.05, .075, .1], stem, 9)
    for i, (dx, dy, dz) in enumerate(((0, -.08, .36), (-.17, -.02, .3), (.15, -.05, .27), (-.06, -.2, .24), (.04, .08, .3), (-.24, -.13, .06),
                                      (.2, -.18, .03))):
        head = g + (dx, dy, dz)
        bend = g + (dx * .6, dy * .6, dz + (.12 if i >= 5 else 0))
        c.tube(part, [g + (0, 0, .05), bend, head], .018, stem, 5, share="stem")
        way = unit((dx * 2, dy * 2 - .5, -.6 if i >= 5 else .5))
        rose(c, part, head, way, .11, ("#8a3f6e", "#6f5aa8", "#b06f8a")[i % 3], f"bloom{i % 3}")
    for i in range(7):
        a = i * .9
        base = g + (.05 * math.cos(a), .03 * math.sin(a), .12)
        c.tube(part, [base, base + (.16 * math.cos(a), .12 * math.sin(a), .07), base + (.29 * math.cos(a), .2 * math.sin(a), -.07)], [.012, .06, .003],
               plain("#6f7a3c", .05, .16), 6, flat=.2, up=(0, 0, 1), share="leaf")
    for s in (1, -1):
        c.tube(part, [g + (0, -.08, -.05), g + (.09 * s, -.13, -.3), g + (.05 * s, -.1, -.52 - .08 * s)], [.022, .045, .032], satin, 7, flat=.2, up=(0, -1, 0))
    c.on("body")
    return c


def rose(c, part, p, way, r, color, share):
    """A cupped bloom facing `way`, with a painted spiral of petals."""
    w = unit(np.array(way, float))
    u = unit(np.cross((0, 0, 1) if abs(w[2]) < .9 else (0, 1, 0), w))
    rot = np.stack([u, np.cross(w, u), w], 1)

    def paint(q):
        rad = q.v
        a = q.u * 2 * math.pi
        petal = (rad * 4.2 + a / (2 * math.pi) * 1.5) % 1
        col = q.flat(color) * (.55 + .7 * petal)[..., None]
        return over(col, "#f3e6ee", (petal > .86) * .55), petal * .022
    a = math.pi / 2 + 2 * math.pi * np.arange(14) / 14
    prof = [(.15, -.35), (.7, -.2), (1.0, .15), (.95, .45), (.72, .42), (.55, .55), (.3, .5), (.08, .62)]
    rows = [np.stack([r * q * np.cos(a) * (1 + .12 * np.sin(a * 5) * (q > .6)), r * q * np.sin(a) * (1 + .12 * np.sin(a * 5) * (q > .6)), np.full(14, r * z)], 1)
            @ rot.T + p for q, z in prof]
    c.surf(part, rows, paint, kind="solid", bump=.8, share=share)


# -------------------------------------------------------------------- plague doctor
def plague_doc(dressed):
    tone, blush = "#d8a988", "#b06a5a"
    c = rig("plague-doc", dressed, tone, blush, tilt=.24)

    def draw(f):
        for s in (1, -1):
            f.eye(s, .235, .04, .14, .14, "#3f9f8a", (0, 0), .22, .05, .02, .55, .02, tone)
            f.stroke([(s * .1, .24), (s * .23, .28), (s * .38, .24)], [.015, .025, .006], "#3a2a22")
        f.mouth(0, -.32, .2, .005, -.04, 0, 0, .02)

    c.head(2.18, .6, .54, .55, .61, draw, 2.5, 2.5, .92, neck=(1.4, .16))
    c.ears(2.12, .13)
    if not dressed:
        c.nose(2.04, (.08, .07, .06))
        return bare(c)

    black, brown = "#2f2a3a", "#7a4a2c"
    glove = plain("#4a3430", .3, .12)
    c.hands(.2, glove)
    pants(c, fabric_of("#3b3447", 3), fabric_of("#3b3447", 4), [(-.2, .23, .26), (.1, .24, .28), (.8, .18, .2), (1.62, .14, .15), (1.9, .14, .15)],
          (1.7, 1.7))
    c.on("shirt")
    around(c, .12, 1.54, .04, fabric_of("#6e2f3c", 5, .02), rings=12)

    c.on("coat")
    hide = leather("#3b3450", 2, "#8a7a9c", "#c9a66a", 7)
    around(c, -1.62, 1.5, .1, hide, gap=lambda t: float(np.interp(t, [0, .55, .66, 1], [.72, .1, .08, .2])), rag=.07, count=6, seed=3, thick=.065,
           rings=24, segs=48, flare=lambda t: .34 * max(0, .62 - t) ** 1.1, bump=1.1)
    for s in (1, -1):
        down_limb(c, s, "Arm", -.13, 1.3, [(-.15, .08, .09), (0, .18, .19), (.6, .14, .15), (1.3, .13, .14)], hide, off=.05, rings=18, bump=1.2)
        down_limb(c, s, "Arm", 1.02, 1.34, [(1.0, .15, .16), (1.2, .16, .17), (1.36, .18, .19)], leather(brown, 6, seams=3), off=.055, rings=6)
    coat = c.bvh(TORSO, ("coat",))
    brass = metal("#e6bd55")
    def strap(q):
        q.gloss = .3
        col = mottle(q, "#8a5634", 4, .12)
        return dashes(q, col, ((q.u % .25) < .018) | ((q.u % .25) > .232), "#ecd09c", .07), q.zero

    def band(z, piece_part, wide=.052):
        pts = []
        for a in np.linspace(0, 2 * math.pi, 40, endpoint=False):
            d = V((math.sin(a), -math.cos(a), 0))
            hit = coat.ray_cast(V((0, 0, z)) + d * 4, -d)[0]
            pts.append((hit or d * .5 + V((0, 0, z))) + d * .02)
        c.tube(piece_part, pts, wide, strap, 8, closed=True, flat=1.0)
        p = pts[0] + V((0, -wide - .012, 0))
        frame = [p + V((.1 * spow(math.cos(a), .4), 0, .085 * spow(math.sin(a), .4))) for a in np.linspace(0, 2 * math.pi, 20, endpoint=False)]
        c.tube(piece_part, frame, .022, brass, 6, closed=True)
        c.tube(piece_part, [p + V((-.09, -.015, 0)), p + V((.05, -.015, 0))], .014, brass, 5)

    band(.34, "LowerTorso", .065)
    band(.78, "UpperTorso", .04)
    for z in (.98, -.02, -.26):
        for s in (1, -1):
            p = c.front(s * (.11 if z > 0 else .2), z, tree=coat)
            c.ball("UpperTorso" if z > .42 else "LowerTorso", p + V((0, -.02, 0)), (.045, .028, .045), brass, 10, 6, share="button")
    c.on("cape")
    cape = [(.78, .84, .55, .6, 2.3), (1.0, .8, .52, .57, 2.4), (1.25, .7, .46, .5, 2.4), (1.45, .52, .36, .39, 2.3), (1.62, .24, .23, .25, 2.1)]
    around(c, .84, 1.63, .0, leather("#2c2638", 9, "#76688a", "#d9b56e", 6), keys=cape, gap=lambda t: .1 + .3 * (1 - t), rag=.14, count=9, seed=2,
           thick=.05, rings=12, segs=44, wave=lambda t, a: .025 * (1 - t) * np.sin(a * 9))
    pts = [(.3 * math.sin(a), -.27 * math.cos(a), 1.56 + .06 * max(0, -math.cos(a))) for a in np.linspace(.35, 2 * math.pi - .35, 24)]
    c.tube("UpperTorso", pts, .08, leather(brown, 8, seams=2), 9, flat=1.4, up=(0, 0, 1))
    front = c.bvh(TORSO, ("cape", "coat"))
    c.ball("UpperTorso", c.front(0, 1.45, tree=front) + V((0, -.03, 0)), (.085, .05, .085), brass, 14, 8)

    c.on("satchel")
    tree = c.bvh(TORSO, ("coat", "cape"))
    path = [np.array(c.front(x, z, tree=tree)) + (0, -.045, 0) for x, z in ((-.36, 1.22), (-.2, 1.04), (-.02, .86), (.16, .66), (.34, .48), (.48, .26))]
    c.tube("UpperTorso", path + [np.array((.66, -.34, .06))], .055, strap, 8, flat=.45, up=(0, -1, 0))
    at = np.array((.66, -.38, -.18))
    bag = leather("#8a5530", 11, "#c99360", "#f0d49a", 4)
    c.ball("LowerTorso", at, (.27, .17, .25), bag, 18, 11, n=4.0, bump=.8)
    c.ball("LowerTorso", at + (0, -.035, .11), (.29, .17, .15), leather("#6c3f22", 12, "#b8845a", "#f0d49a", 3), 18, 9, n=4.0)
    c.ball("LowerTorso", at + (0, -.215, .03), (.055, .03, .07), brass, 10, 6, n=4.0)
    for k, color in ((-1, "#59ffc4"), (1, "#c67bff")):
        v = at + (k * .11, -.02, .3)
        c.ball("LowerTorso", v, (.065, .065, .095), glowing(color, "#ffffff"), 10, 7)
        c.ball("LowerTorso", v + (0, 0, .11), (.042, .042, .04), wood("#a5713f", "#6a4322"), 8, 5)

    c.on("mask")
    pale = leather("#d9c6a0", 13, "#a88a62", "#6a4a30", 0)
    zs = 2.18 - .61 * np.cos(math.pi * np.linspace(.02, .93, 22))
    a = math.pi / 2 + 2 * math.pi * np.arange(36) / 36
    hood = leather("#2c2638", 14, "#76688a", "#c9a66a", 6)
    c.surf("Head", [c.head_ring(z, a, .045) for z in zs], hood, kind="solid", bump=.8)

    def face_plate(q):
        col, h = pale(q)
        x, z = q.P[..., 0], q.P[..., 2] - 2.18
        d = (np.sqrt((x / .5) ** 2 + ((z + .06) / .42) ** 2) - 1) * .42
        col = dashes(q, col, q.aa(np.abs(d + .05) - .008), "#6a4a30", .05)
        return col, h

    plate = []
    for t in np.linspace(.0, 1, 12):
        zz = 1.73 + .74 * t
        w = math.sin(math.pi * (.1 + .8 * t)) ** .5 * 1.12
        plate.append((zz, np.linspace(-w, w, 26)))
    outer = [np.stack([c.head_ring(z, np.array([-math.pi / 2 + k]), .1)[0] for k in ks]) for z, ks in plate]
    inner = [np.stack([c.head_ring(z, np.array([-math.pi / 2 + k]), .03)[0] for k in ks]) for z, ks in plate]
    wall(c, "Head", outer, inner, face_plate)
    y0 = -c.head_point(0, 1.98, .09)[0][1]

    def beak_paint(q):
        col, h = pale(q)
        top = q.P[..., 2]
        col = dashes(q, col, q.aa(np.abs(q.P[..., 0]) - .008) * (top > 1.95), "#5a3a22", .05)
        col = over(col, "#6a4a30", ss(-1.05, -1.3, q.P[..., 1]) * .75)
        col = col * (1 - .3 * np.exp(-((q.Y - .22) / .018) ** 2))[..., None]
        return col, h

    path = [(0, -y0 + .14, 2.04), (0, -y0 - .08, 2.04), (0, -y0 - .28, 1.99), (0, -y0 - .46, 1.89), (0, -y0 - .6, 1.75), (0, -y0 - .68, 1.57)]
    c.tube("Head", path, [.24, .22, .17, .12, .07, .008], beak_paint, 20, flat=1.08, bump=.8)
    for s in (1, -1):
        c.ball("Head", (s * .08, -y0 - .2, 2.14), (.028, .045, .018), plain("#2a1c14"), 8, 5, share="nostril")
        p, n = c.head_point(s * .44, 2.27, .11)
        n = unit((n[0], n[1], 0))
        u = unit(np.cross((0, 0, 1), n))
        v = np.cross(n, u)
        ring = [p + (u * math.cos(k) + v * math.sin(k)) * .185 + n * .045 for k in np.linspace(0, 2 * math.pi, 26, endpoint=False)]
        c.tube("Head", ring, .048, brass, 8, closed=True)

        def lens(q, s=s, u=u, v=v, p=p):
            q.gloss = .5
            q.shade = .3
            d = q.P - p
            a_, b_ = d @ u, d @ v
            col = over(q.flat("#0f4a50"), "#4ff0c8", ss(.14, -.14, b_))
            col = over(col, "#e6fff8", (np.hypot(a_ + .05, b_ - .055) < .042) * 1.0)
            col = over(col, "#e6fff8", (np.hypot(a_ - .06, b_ + .055) < .018) * 1.0)
            return col, q.zero
        rot = np.stack([-u, n, v], 1)  # right-handed, or the lens turns inside out
        c.ball("Head", p + n * .03, (.17, .06, .17), lens, 18, 9, rot=rot, ao=False)
        for k in range(8):
            a_ = k * math.pi / 4
            c.ball("Head", p + (u * math.cos(a_) + v * math.sin(a_)) * .185 + n * .09, .017, metal("#8a6a2e"), 6, 4, share="rivet")
    for z in (2.33, 2.0):
        pts = [c.head_ring(z - (.05 if z < 2.1 else 0), np.array([k]), .085)[0] for k in np.linspace(-math.pi / 2 + 1.0, -math.pi / 2 + 2 * math.pi - 1.0, 30)]
        c.tube("Head", pts, .035, strap, 6, flat=1.3)

    c.on("hat")
    rot = turn(-.1, -.07)
    mid = np.array((0, .02, 2.62))
    felt = lambda q: (mottle(q, "#2a2434", 4, .2), (q.noise(.2, .2, 3) - .5) * .01)  # noqa: E731
    lathe(c, "Head", mid, [(.2, -.02), (.7, -.04), (1.06, -.07), (1.09, -.035), (1.04, -.015), (.7, .02), (.57, .05), (.55, .3), (.5, .4), (.32, .45),
                           (.1, .46)], felt, 36, rot)
    lathe(c, "Head", mid, [(.55, .06), (.6, .08), (.59, .2), (.54, .21)], strap, 36, rot)
    p = mid + rot @ np.array((.0, -.6, .14))
    c.ball("Head", p, (.11, .035, .085), brass, 12, 8, n=3.0)
    c.ball("Head", p + rot @ np.array((0, -.035, 0)), (.045, .025, .045), glowing("#59ffc4", "#1f8f8a"), 8, 6)

    c.on("shoes")
    shoes(c, "#35273a", "#7a4a2c", "#a8865c", L=1.02, W=.52, H=.48)
    boot_shafts(c, "#35273a", "#7a4a2c", 1.18, 2, "#7a4a2c")

    c.on("cane")
    g = np.array(c.grip(-1)) + (-.02, -.06, -.02)
    foot = np.array((g[0] - .18, g[1] - .22, FLOOR + .03))
    top = g + (-.03, -.05, .4)
    c.tube("RightHand", [foot, g, top], [.035, .048, .052], wood("#6a4028", "#3a2014"), 9)
    for at, rr in ((foot + (top - foot) * .04, .052), (top, .075), (g + (top - g) * .55, .065)):
        c.ball("RightHand", at, (rr, rr, rr * .75), brass, 10, 6)
    head = top + (0, 0, .15)
    c.ball("RightHand", head, .115, glowing("#baffde", "#1fbf9a"), 14, 9)
    for k in range(4):
        a_ = k * math.pi / 2 + .6
        c.tube("RightHand", [top + (0, 0, .02), head + (.14 * math.cos(a_), .14 * math.sin(a_), -.02), head + (.07 * math.cos(a_), .07 * math.sin(a_), .11)],
               [.028, .022, .008], brass, 6, share="claw")
    c.on("body")
    return c


# -------------------------------------------------------------------- jester giggles
def jester_giggles(dressed):
    tone, blush = "#fbf1ee", "#f0708c"
    keys = [(-.4, .46, .34, .36, 2.4), (-.1, .5, .38, .4, 2.4), (.4, .45, .36, .36, 2.3), (.85, .5, .36, .36, 2.4), (1.2, .54, .34, .36, 2.5),
            (1.42, .42, .28, .3, 2.3), (1.56, .18, .18, .2, 2)]
    c = rig("jester-giggles", dressed, tone, blush, keys, tilt=.34)

    def draw(f):
        dia = poly(f, [(.25, .38), (.34, .02), (.25, -.3), (.16, .02)])
        f.ink("#6a2fc0", f.aa(dia))
        star = poly(f, [(-.25 + (.3 if i % 2 == 0 else .13) * math.sin(i * math.pi / 4), .02 + (.3 if i % 2 == 0 else .13) * math.cos(i * math.pi / 4))
                        for i in range(8)])
        f.ink("#12b8c4", f.aa(star))
        for s, lid in ((1, .06), (-1, .14)):
            f.eye(s, .25, .02, .15, .17, "#d9339a" if s > 0 else "#1aa84f", (-.01 * s, .0), lid, .1, .06, .52, .022, "#f4e6ea")
        f.stroke([(.1, .26), (.24, .38), (.42, .31)], [.012, .026, .006], "#2a1640")
        f.stroke([(-.11, .24), (-.25, .29), (-.4, .26)], [.012, .024, .006], "#2a1640")
        for s in (-1, 1):
            f.ink("#ff5f86", f.aa(np.hypot(f.x - s * .39, f.z + .23) - .083) * .85)
            f.ink("#ffffff", f.aa(np.hypot(f.x - s * .39 + .025, f.z + .2) - .018))
        f.mouth(0, -.29, .5, -.015, -.2, .3, .55, .02, lip="#e32b55", line=.014)
        for s in (-1, 1):
            f.stroke([(s * .24, -.29), (s * .31, -.25), (s * .33, -.18)], [.022, .016, .003], "#e32b55")
        f.stroke_poly([(-.34, -.06), (-.33, -.15)], [.002, .014], "#3a1650")

    c.head(2.17, .62, .56, .56, .61, draw, 2.4, 2.4, .97, neck=(1.4, .16))
    c.ears(2.1, .13)
    if not dressed:
        c.nose(2.03, (.11, .1, .1), "#e8304f", amount=.2)
        return bare(c)
    shiny = lambda q: (q.flat("#e8243f") * (1 + (q.noise(.05, .05, 2) - .5) * .1)[..., None], q.zero)  # noqa: E731

    def honk(q):
        q.gloss = .5
        return shiny(q)
    c.on("nose")
    c.ball("Head", c.head_point(0, 2.03)[0] + (0, -.07, 0), .115, honk, 14, 9)
    c.on("body")

    violet, teal, gold = "#5b25a8", "#13a8a8", "#ffd34d"
    suit = diamonds(violet, teal, gold, 3)
    c.hands(.2, fabric_of("#fff6e8", 2, .012))
    lk = [(-.2, .24, .27), (.15, .34, .38), (.7, .37, .41), (1.2, .39, .43), (1.45, .3, .33), (1.6, .15, .16), (1.8, .15, .16)]
    pants(c, suit, diamonds(violet, teal, gold, 6), lk, (1.62, 1.62), z_waist=.24)
    c.on("top")
    around(c, .05, 1.52, .09, diamonds(teal, violet, gold, 4), rag=.16, count=7, seed=1, rings=16, segs=56, bump=1,
           flare=lambda t: .12 * math.exp(-((t - .18) / .22) ** 2))
    for s in (1, -1):
        col = (violet, teal) if s > 0 else (teal, violet)
        down_limb(c, s, "Arm", -.13, 1.18, [(-.15, .08, .09), (0, .2, .21), (.45, .2, .21), (.85, .28, .29), (1.08, .2, .21), (1.2, .1, .11)],
                  diamonds(*col, gold, 5 + s), off=.02, rings=18, segs=26, bump=1.1)
    front = c.bvh(TORSO, ("top",))
    for i, z in enumerate((1.02, .72, .42)):
        p = c.front(0, z, tree=front) + V((0, -.08, 0))
        color = ("#e8243f", gold, "#e8243f")[i]
        c.ball("UpperTorso" if z > .42 else "LowerTorso", p, .11, fur(color, "#ffffff", rgb(color) * .55, i, None, .06), 14, 9, bump=1)

    def frill(base, edge):
        def paint(q):
            r = np.hypot(q.P[..., 0], q.P[..., 1])
            col = weave(q, base, .04)
            col = col * (1 - .3 * ss(.55, .25, r))[..., None]
            return col, q.zero
        return paint

    def ruffle(part, center, axis, r0, r1, sag, n, amp, color, edge, segs=72, share=None):
        axis = unit(np.array(axis, float))
        u = unit(np.cross((0, 1, 0), axis))
        v = np.cross(axis, u)
        a = np.linspace(0, 2 * math.pi, segs, endpoint=False)
        base = weave
        prof = [(r0, .02, 0), ((r0 + r1) / 2, .05 - sag * .4, .6), (r1, -sag, 1), (r1 + .012, -sag - .03, 1), (r1 - .02, -sag - .05, 1),
                ((r0 + r1) / 2, -sag * .4 - .04, .6), (r0, -.06, 0)]
        rows = []
        for r, dz, k in prof[::-1]:  # the outer edge must climb the axis or the frill is inside out
            wave = np.sin(a * n) * amp * k
            rows.append(np.array(center) + u * (np.cos(a) * r)[:, None] + v * (np.sin(a) * r)[:, None] + axis * (dz + wave)[:, None])

        def paint(q):
            d = np.linalg.norm(q.P - np.array(center), axis=-1)
            col = base(q, color, .04)
            col = col * (.7 + .3 * ss(r0, r1, d))[..., None]
            col = over(col, edge, q.aa(np.abs(d - (r1 - .05)) - .022))
            return col, q.zero
        c.surf(part, rows, paint, kind="solid", ao=True, share=share)

    c.on("collar")
    ruffle("UpperTorso", (0, .01, 1.49), (0, -.06, 1), .17, .72, .2, 11, .07, "#fff6ec", "#e8243f", 88)
    ruffle("UpperTorso", (0, .01, 1.57), (0, -.1, 1), .17, .48, .08, 9, .055, gold, "#5b25a8", 72)
    c.on("cuffs")
    for s in (1, -1):
        o, d, *_ = c.limbs[side_name(s) + "Arm"]
        ruffle(side_name(s) + "LowerArm", o + d * 1.19, -d, .09, .3, -.02, 8, .045, "#fff6ec", "#e8243f", 48)
        o, d, *_ = c.limbs[side_name(s) + "Leg"]
        ruffle(side_name(s) + "LowerLeg", o + d * 1.6, -d, .12, .34, .03, 8, .05, "#fff6ec", "#5b25a8", 48)

    c.on("shoes")
    shoes(c, "#e8243f", "#ffd34d", "#2a1640", x=.33, L=1.34, W=.64, H=.56, other=("#ffd34d", "#e8243f", "#2a1640"))
    for s in (1, -1):
        X, Y = c.foot_frame(s, .33, .16)
        base = np.array((.33 * s, .02, FLOOR)) - Y * .74
        tip = [base + (0, 0, .14), base - Y * .2 + (0, 0, .19), base - Y * .31 + (0, 0, .34), base - Y * .25 + (0, 0, .46)]
        part = side_name(s) + "Foot"
        color = "#e8243f" if s > 0 else "#ffd34d"
        c.tube(part, tip, [.18, .11, .065, .045], plain(color, .45, .05), 12)
        c.ball(part, tip[-1] + (0, .01, .045), .095, metal("#ffd34d" if s > 0 else "#e8edfb"), 12, 8)

    c.on("hat")
    cz = 2.17
    rows, a = [], math.pi / 2 + 2 * math.pi * np.arange(36) / 36
    lo = lambda off: np.stack([c.head_ring(cz + .61 * (.56 - .22 * (.5 + .5 * math.sin(k))), np.array([k]), off)[0] for k in a])  # noqa: E731
    base = lo(.075)
    top_c = np.array((0, .04, cz + .61 + .12))
    rows = [lo(.02), base]
    for t in (.3, .6, .85, .97):
        rows.append(base * (1 - t ** 2) + top_c * t ** 2 + (base - base.mean(0)) * np.array((1, 1, 0)) * (t * (1 - t)) * .9)

    def motley(q):
        h = folds(q, 8, .018)
        col = over(weave(q, violet, .05), weave(q, "#e8243f", .05, 3), (q.P[..., 0] > 0) * 1.0)
        col = dashes(q, col, q.aa(np.abs(q.P[..., 0]) - .012), gold)
        return col, h
    c.surf("Head", rows, motley, kind="solid", bump=.8)
    c.tube("Head", list(base) , .06, fabric_of(gold, 2, .01, lambda q, col, h: (over(col, "#e8243f", ((q.Y % .24) < .1) * 1.0), h)), 9, closed=True)
    horns = [("#e8243f", [(.3, .03, 2.66), (.66, .02, 2.96), (1.02, -.02, 2.98), (1.2, -.06, 2.72), (1.22, -.08, 2.52)]),
             (violet, [(-.3, .03, 2.66), (-.66, .02, 2.96), (-1.02, -.02, 2.98), (-1.2, -.06, 2.72), (-1.22, -.08, 2.52)]),
             (teal, [(0, .1, 2.74), (.02, .16, 3.12), (.1, .08, 3.38), (.28, -.1, 3.44), (.4, -.24, 3.28)])]
    for i, (color, pts) in enumerate(horns):
        k = np.linspace(0, 1, len(pts))
        t = np.linspace(0, 1, 16)
        path = np.stack([np.interp(t, k, [p[j] for p in pts]) for j in range(3)], 1)
        for _ in range(2):
            path[1:-1] = (path[:-2] + 2 * path[1:-1] + path[2:]) / 4
        horn = fabric_of(color, i + 3, .012, lambda q, col, h: (over(col, gold, q.aa(np.abs((q.Y % .26) - .13) - .025)), h))
        c.tube("Head", path, np.linspace(.27, .035, 16), horn, 14, bump=.8)
        end = path[-1] + unit(path[-1] - path[-2]) * .11
        c.ball("Head", end, .12, metal("#ffcf3d"), 14, 9)
        c.tube("Head", [end + (.122 * math.cos(q), .122 * math.sin(q), 0) for q in np.linspace(0, 2 * math.pi, 18, endpoint=False)], .016,
               metal("#b8862c"), 5, closed=True)
        c.ball("Head", end + (0, -.11, -.04), (.035, .025, .05), plain("#5a3a10"), 8, 5)
    c.on("body")
    return c


# -------------------------------------------------------------------- wolf fang
def wolf_fang(dressed):
    pelt, tip, dark, cream = "#8a7466", "#d9c9b4", "#43332e", "#ead9bd"
    keys = [(-.4, .44, .32, .34, 2.6), (-.1, .45, .33, .35, 2.6), (.4, .42, .32, .32, 2.6), (.85, .57, .39, .38, 2.7), (1.2, .66, .39, .4, 2.7),
            (1.42, .52, .32, .35, 2.4), (1.56, .25, .23, .25, 2)]
    c = Figure("wolf-fang", dressed, pelt, "#a06a5a", 225)
    c.set_torso(keys, .42, NECK, .16)
    c.set_limb("Arm", (.64, 0, 1.24), .27, .7, 1.32, .14)
    c.set_limb("Leg", (.26, 0, -.2), .06, .8, 1.62, .14)
    ak = [(-.15, .09, .1), (0, .2, .21), (.25, .2, .21), (.7, .14, .15), (1.0, .17, .18), (1.32, .11, .12), (1.45, .11, .12)]
    wolf = furry(pelt, tip, dark, 2)

    def draw(f):
        n = f.c.noise(.018, .09, 3) * .6 + f.c.noise(.05, .14, 8) * .4
        f.col = f.col * (.72 + .56 * n)[..., None]
        f.h = f.h + (n - .5) * .03
        f.glow(0, .46, .16, .26, dark, .85)
        muzzle = f.ell(0, -.24, .38, .3)
        f.ink(cream, f.aa(muzzle + (n - .5) * .16, 3))
        for s in (1, -1):
            f.ink(dark, f.aa(f.ell(s * .25, .08, .2, .15, s * .35) + (n - .5) * .08, 4) * .85)
            f.glow(s * .5, -.2, .15, .14, cream, .9)
            f.eye(s, .245, .05, .15, .125, "#ffb81f", (-.02 * s, -.005), .24, .05, .16, .66, .026, pelt, .07, .34, white="#fff2b8")
            f.stroke([(s * .07, .19), (s * .24, .27), (s * .45, .29)], [.042, .048, .006], "#2c201e", .04)

    c.head(2.2, .64, .55, .57, .6, draw, 2.4, 2.4, 1.02, neck=(1.4, .24))

    def muzzle_paint(q):
        col, h = furry(pelt, tip, dark, 4, .08)(q)
        z, x = q.P[..., 2], q.P[..., 0]
        light = ss(2.06, 1.98, z + .5 * x * x)
        col = over(col, weave(q, cream, .1), light)
        col = col * (1 + (q.noise(.015, .06, 9) - .5) * .25)[..., None]
        return col, h * .6

    c.tube("Head", [(0, -.34, 2.03), (0, -.66, 2.01), (0, -.9, 2.01), (0, -1.02, 2.02)], [.3, .22, .17, .115], muzzle_paint, 18, flat=.8, up=(0, 0, 1),
           bump=.6)
    for s in (1, -1):
        c.tube("Head", [(0, -.99, 1.93), (s * .08, -.92, 1.885), (s * .17, -.76, 1.905), (s * .23, -.62, 1.96)], [.014, .018, .016, .006],
               plain("#2a1a1c"), 6, share="lip")

    def jaw_paint(q):
        col = weave(q, cream, .08) * (1 + (q.noise(.015, .06, 7) - .5) * .3)[..., None]
        return col, q.zero
    c.tube("Head", [(0, -.36, 1.82), (0, -.66, 1.77), (0, -.88, 1.8)], [.19, .15, .07], jaw_paint, 12, flat=.55, up=(0, 0, 1))
    c.tube("Head", [(0, -.4, 1.88), (0, -.68, 1.85), (0, -.87, 1.855)], [.17, .13, .045], plain("#4a1824", .1), 12, flat=.32, up=(0, 0, 1))
    c.tube("Head", [(0, -.6, 1.855), (0, -.8, 1.84), (0, -.95, 1.855)], [.08, .085, .02], plain("#f07a8a", .35, .06), 10, flat=.3, up=(0, 0, 1))
    ivory = plain("#fffaf0", .3, .02)
    for s in (1, -1):
        c.tube("Head", [(s * .125, -.83, 1.95), (s * .135, -.86, 1.79)], [.046, .004], ivory, 6, share="fang")
        c.tube("Head", [(s * .06, -.93, 1.945), (s * .06, -.945, 1.88)], [.028, .003], ivory, 5, share="fang")

    def nose_paint(q):
        q.gloss = .5
        return mottle(q, "#2a1f26", 3, .1), q.noise(.02, .02, 5) * .004
    c.ball("Head", (0, -1.035, 2.09), (.12, .08, .08), nose_paint, 14, 9, n=2.4)

    for s in (1, -1):
        base = np.array((s * .4, .05, 2.62))
        top = np.array((s * .68, .08, 3.15))
        mid = (base + top) / 2 + (s * .01, 0, 0)
        c.tube("Head", [base, mid, top], [.24, .165, .008], wolf, 10, flat=.45, up=(0, -1, 0), bump=.5, share="ear")

        def inner(q, b=base, t=top):
            k = np.clip((q.P - b) @ unit(t - b) / np.linalg.norm(t - b), 0, 1)
            col = over(q.flat("#d8848c"), "#7a3f4c", ss(.45, .0, k))
            return col * (1 + (q.noise(.012, .08, 3) - .5) * .35)[..., None], q.zero
        c.tube("Head", [base + (0, -.085, .06), mid + (0, -.07, .02), top + (-s * .05, -.03, -.09)], [.13, .095, .004], inner, 9, flat=.25, up=(0, -1, 0))

    def claws(part_side):
        for s in (1, -1):
            o, d, _, end, _ = c.limbs[side_name(s) + "Arm"]
            inward = V((0, 1, 0)).cross(d) * (1 if s > 0 else -1)
            r = .22
            base = o + d * (end + r * .8)
            for i in range(4):
                ln = r * (1.02, 1.16, 1.1, .85)[i]
                p = base + d * r * .62 + V((0, (i - 1.5) * r * .5, 0))
                t = p + d * ln * 1.05 + inward * ln * .33
                c.tube(side_name(s) + "Hand", [t, t + d * .07 + inward * .03, t + d * .12 + inward * .085], [.034, .022, .003], plain("#efe6d2", .4, .06), 4,
                       share="claw")

    pad = lambda q: (mottle(q, "#6a5248", 2, .2) * (1 + (q.noise(.012, .08, 3) - .5) * .4)[..., None], (q.noise(.02, .06, 4) - .5) * .02)  # noqa: E731
    if not dressed:
        c.nude(1.6, ak, 1.45, LEG, 1.8, (.32, FLOOR, .7, .42, .36), hand=.22, under="#35303c")
        claws(1)
        return c

    c.torso(-.05, 1.55, 0, furry(pelt, tip, dark, 6), 12, 30, rim=(False, False))

    def chest(q):
        col, h = furry("#d8c4a4", "#f7ecd6", "#8a7058", 8, .12)(q)
        return col, h
    c.limb("Arm", .35, 1.36, ak, wolf, rings=10, segs=18, rim=(False, False))
    c.hands(.22, pad)
    claws(1)
    c.limb("Leg", 1.1, 1.8, [(1.0, .17, .19), (1.4, .15, .17), (1.8, .14, .16)], wolf, rings=6, segs=14, rim=(False, False))

    c.on("chestfur")
    tree = c.bvh(TORSO)
    r = np.random.default_rng(5)
    for row, (z, half, n) in enumerate(((1.45, .26, 11), (1.35, .25, 10), (1.23, .22, 10), (1.11, .18, 8), (.98, .13, 6), (.85, .08, 4))):
        pts = [np.array(c.front(x + r.uniform(-.02, .02), z, tree=tree)) + (0, -.01, .04) for x in np.linspace(-half, half, n)]
        spikes(c, "UpperTorso", pts, [(p[0] * .5, -.2, -1) for p in pts], "#a89074", "#efe0c4", .18, .05, "chest", row, .5)
    jag = np.linspace(0, 1, 8)
    for x0 in (-1, 1):
        pts = [np.array(c.front(x0 * (.02 + .28 * q), 1.0 + .48 * q, tree=tree)) + (0, -.01, 0) for q in jag]
        spikes(c, "UpperTorso", pts, [(x0, -.3, -.6) for _ in pts], "#8a7466", "#d9c9b4", .16, .045, "chestedge", 3, .6)

    pants(c, jeans_hip("#34506e", "#86a3c0", "#d9a24a", "#4a2a18", seed=16),
          torn(jeans_leg("#34506e", "#86a3c0", "#d9a24a", .45, seed=17),
               [(.3, -.3, -.95, .17, .13, "#8a7466"), (-.32, -.3, -1.15, .12, .17, "#8a7466"), (-.25, -.3, -.55, .1, .06, "#2a2230")]),
          [(-.2, .25, .28), (.1, .29, .32), (.8, .23, .26), (1.3, .24, .27), (1.6, .2, .22)], (1.46, 1.4), rag=.22, seed=4)

    c.on("shirt")
    flannel = plaid("#c8283a", "#3a1424", "#f6d27a", 3)
    around(c, .12, 1.52, .085, flannel, gap=lambda t: float(np.interp(t, [0, .45, 1], [.34, .42, .78])), rag=.3, count=10, seed=12, thick=.045,
           rings=16, segs=48, flare=lambda t: .05 * (1 - t), bump=1)
    for s in (1, -1):
        down_limb(c, s, "Arm", -.13, .92 if s > 0 else .66, [(-.15, .09, .1), (0, .24, .25), (.3, .22, .23), (.7, .18, .19), (1.0, .2, .21)], flannel,
                  off=.03, rag=.3, count=6, seed=s + 5, rings=14, segs=28, bump=1.2)
        tree = c.bvh(TORSO, ("shirt",))
        pts = [np.array(c.front(s * x, z, tree=tree)) + (0, -.02, 0) for x, z in ((.32, 1.47), (.46, 1.36), (.47, 1.2), (.44, 1.04))]
        c.tube("UpperTorso", pts, [.06, .13, .075, .01], plaid("#a81f30", "#3a1424", "#f6d27a", 5, .14), 8, flat=.25, up=(0, -1, 0))
        for i, z in enumerate((.82, .6, .38)):
            hit = tree.ray_cast(V((s * (.25 - .03 * i), -5, z)), V((0, 1, 0)))[0]
            if hit and s < 0:
                c.ball("UpperTorso" if z > .42 else "LowerTorso", hit + V((0, -.015, 0)), (.04, .02, .04), wood("#e8c99a", "#b08a58"), 8, 5, share="btn")
    c.on("belt")
    strap = leather("#4a2c1c", 4, "#9a6a44", "#e0b880", 0)
    pts = [(.53 * spow(math.cos(a), .8), .41 * spow(math.sin(a), .8), .08) for a in np.linspace(0, 2 * math.pi, 36, endpoint=False)]
    c.tube("LowerTorso", pts, .065, strap, 8, closed=True)
    moon, d = art()
    d.ellipse((60, 60, 640, 640), fill="#fff3c0")
    d.ellipse((240, 10, 760, 530), fill=(0, 0, 0, 0))
    c.medal((0, -.45, .08), .15, moon, "#aeb8cc", "belt", "Head", .05)

    c.on("fur")
    a = np.linspace(0, 2 * math.pi, 30, endpoint=False)
    for z, off, ln, seed in ((1.6, .02, .22, 2),):
        spikes(c, "UpperTorso", [(.3 * math.sin(k), -.27 * math.cos(k) + .02, z) for k in a if abs(math.sin(k / 2)) > .25],
               [(math.sin(k), -math.cos(k), -.7) for k in a if abs(math.sin(k / 2)) > .25], dark, tip, ln, .06, "ruff", seed, .4)
    for s in (1, -1):
        pts, out = [], []
        for az, z in [(s * q, z) for q, z in ((1.2, 2.02), (1.35, 1.9), (1.0, 1.86), (1.55, 2.04), (1.25, 1.76), (1.7, 1.9), (1.05, 2.12))]:
            p, n = c.head_point(az, z, -.02)
            pts.append(p)
            out.append((n[0] + s * .5, n[1] * .5, -.45))
        spikes(c, "Head", pts, out, pelt, tip, .3, .09, "cheek", 3 + s, .2)
        o, d, *_ = c.limbs[side_name(s) + "Arm"]
        ring = [np.array((math.cos(k) * .13, math.sin(k) * .14, 0)) for k in np.linspace(0, 2 * math.pi, 16, endpoint=False)]
        spikes(c, side_name(s) + "LowerArm", [np.array(o + d * .98) + q for q in ring], [unit(q) * .8 + np.array(d) for q in ring], dark, tip, .2, .045,
               "armfur", s + 4, .4)
    lock = strand(pelt, tip, dark)
    for i, (x, ln, w) in enumerate(((0, .46, .13), (-.16, .36, .11), (.17, .38, .11), (-.3, .28, .09), (.31, .27, .09))):
        p, n = c.head_point(math.asin(x / .7), 2.7 - .2 * abs(x), .0)
        c.clump(p - (0, 0, .02), (x * 1.1, -.55, .75), ln, w, 1.0, .45, "tuft", lock, up=(0, -1, .5))
    for i in range(16):
        az = 1.7 + (i % 8) / 7 * (2 * math.pi - 3.4)
        p, n = c.head_point(az, 2.55 - .38 * (i // 8), .0)
        c.clump(p, n * .7 + np.array((0, 0, -.5)), .42, .13, .8, .45, "tuft", lock, up=tuple(n))

    c.on("tail")
    path = np.array([(0, .3, .02), (.14, .62, -.14), (.42, .88, -.18), (.74, 1.0, .0), (.94, 1.0, .34), (.98, .96, .7)])
    k = np.linspace(0, 1, len(path))
    t = np.linspace(0, 1, 18)
    line = np.stack([np.interp(t, k, path[:, j]) for j in range(3)], 1)
    rad = np.interp(t, [0, .25, .65, .85, 1], [.1, .2, .29, .22, .02])

    def tail_paint(q):
        col, h = furry(pelt, tip, dark, 9, .2)(q)
        col = over(col, weave(q, cream, .12), ss(.74, .84, q.v + (q.noise(.05, .2, 4) - .5) * .25))
        return col, h
    c.tube("LowerTorso", line, rad, tail_paint, 16, bump=1.2)
    tufts, ways = [], []
    r = np.random.default_rng(11)
    for i in range(3, 17):
        along = unit(line[min(i + 1, 17)] - line[i - 1])
        u = unit(np.cross(along, (1, 0, 0)))
        v = np.cross(along, u)
        for ang in r.uniform(0, 2 * math.pi, 4):
            o = u * math.cos(ang) + v * math.sin(ang)
            tufts.append(line[i] + o * rad[i] * .82)
            ways.append(along + o * .5)
    half = len(tufts) * 3 // 4
    spikes(c, "LowerTorso", tufts[:half], ways[:half], pelt, tip, .25, .07, "tailfur", 2, .2)
    spikes(c, "LowerTorso", tufts[half:], ways[half:], cream, "#fff6e4", .22, .065, "tailtip", 3, .2)

    c.on("shoes")
    for s in (1, -1):
        X, Y = c.foot_frame(s, .32, .16)
        base = np.array((.32 * s, .02, FLOOR))
        part = side_name(s) + "Foot"
        rot = np.stack([X, Y, (0, 0, 1)], 1)
        c.ball(part, base - Y * .12 + (0, 0, .2), (.26, .42, .2), wolf, 18, 11, rot=rot, n=2.3, bump=.8)
        c.ball(part, base + Y * .06 + (0, 0, .34), (.17, .2, .2), wolf, 12, 8, rot=rot)
        for i in range(3):
            p = base + X * (i - 1) * .155 - Y * (.48 + .05 * (i == 1)) + (0, 0, .11)
            c.ball(part, p, (.095, .14, .105), wolf, 10, 7, rot=rot, share="toe")
            c.tube(part, [p - Y * .1 + (0, 0, .03), p - Y * .2 + (0, 0, .0), p - Y * .25 + (0, 0, -.08)], [.04, .026, .003], plain("#efe6d2", .4, .06), 5,
                   share="toeclaw")
    c.on("body")
    return c


GENRE = "Spooky"
CAST = {"zombie-zed": zombie_zed, "bones-mcgee": bones_mcgee, "jack-hollow": jack_hollow, "ghost-bride-vesper": ghost_bride_vesper,
        "plague-doc": plague_doc, "jester-giggles": jester_giggles, "wolf-fang": wolf_fang}
