"""Silly and adventure originals. Each function takes dressed=True for the full look, False for the plain body."""
import math
from contextlib import contextmanager

import numpy as np
from fabric import *  # noqa: F403
from figure import Figure, ring_angles
from kit import interp, over, rgb, spow, ss, unit
from wardrobe import *  # noqa: F403

TAU = 2 * math.pi
BOTH = (1, -1)


class Goof(Figure):
    """Figure whose hand-held props stay rigid instead of being skinned by their distance down the arm."""

    def __init__(self, *args):
        super().__init__(*args)
        self.stiff = set()

    @contextmanager
    def rigid(self, part):
        start = len(self.parts[part][0])
        yield
        self.stiff.update((part, tuple(round(v, 4) for v in p)) for p in self.parts[part][0][start:])

    def weights(self, part, p):
        if (part, tuple(round(v, 4) for v in p)) in self.stiff:
            return {part: 1.0}
        return super().weights(part, p)


# ------------------------------------------------------------------ painters
def mat(base, fn=None, gloss=0.0, folds=0, seed=0, amount=.03, shade=1.0):
    """Woven surface with optional folds, then fn(q, color, height) for the print."""
    def paint(q):
        q.gloss, q.shade = gloss, shade
        col = weave(q, base, amount, seed)
        h = drape(q, folds, .7, .5, .055, .022, seed=seed) if folds else q.zero.copy()
        if fn:
            col, h = fn(q, col, h)
        return col, h
    return paint


def xyz(q):
    return q.P[..., 0], q.P[..., 1], q.P[..., 2]


def line(q, col, h, d, color, w=.012, lift=.006):
    """Raised stripe where the signed distance d is near zero."""
    m = q.aa(np.abs(d) - w)
    return over(col, color, m), h + m * lift


def stitched(q, col, h, d, color="#f4e3b0"):
    m = q.aa(np.abs(d) - .007) * (((q.X + q.Y) % .06) < .038)
    return over(col, color, m), h + m * .004


def decal(q, col, h, img, cx, cz, w, back=False, lift=.008):
    """Project art straight onto the front (or back) of whatever surface this is."""
    a = np.asarray(img.convert("RGBA"), float) / 255
    ih, iw = a.shape[:2]
    x, y, z = xyz(q)
    hh = w * ih / iw
    u = (x - cx) * (-1 if back else 1) / w + .5
    v = .5 - (z - cz) / hh
    ok = (u > 0) & (u < 1) & (v > 0) & (v < 1) & ((q.N[..., 1] > .15) if back else (q.N[..., 1] < -.15))
    t = a[np.clip((v * ih).astype(int), 0, ih - 1), np.clip((u * iw).astype(int), 0, iw - 1)]
    al = t[..., 3] * ok
    return over(col, t[..., :3], al), h + al * lift


def streaks(base, tip, seed=0):
    """Hair and whiskers: fine strands running along a tube."""
    def paint(q):
        s = q.noise(.022, q.L * 1.2 + .1, seed + 3) * .65 + q.noise(.05, q.L + .1, seed + 8) * .35
        col = q.flat(base) * (.6 + .8 * s[..., None])
        col = over(col, tip, np.clip(s - .58, 0, 1) * 2.4)
        return np.clip(col, 0, 1), s * .022
    return paint


def leather(base, seed=0, gloss=.18, stitch_rows=False, thread="#e8c98a"):
    def paint(q):
        q.gloss = gloss
        n = q.noise(.14, .14, seed, 3)
        col = weave(q, base, .05, seed) * (.8 + .42 * n[..., None])
        h = (q.noise(.035, .035, seed + 4, 2) - .5) * .012 + drape(q, 8, .5, .4, .05, .016, seed=seed)
        if stitch_rows:
            for y in (.05, q.L - .05):
                col, h = stitched(q, col, h, q.Y - y, thread)
        return col, h
    return paint


# ------------------------------------------------------------------ geometry
def sheet(c, part, fn, nt, ns, paint, thick=.04, **kw):
    """A closed slab from fn(t, s). s runs left to right as seen from the outer face, t upward."""
    P = np.array([[fn(t, s) for s in np.linspace(0, 1, ns)] for t in np.linspace(0, 1, nt)], float)
    N = unit(np.cross(np.gradient(P, axis=1), np.gradient(P, axis=0)))
    rows = np.concatenate([P, (P - N * thick)[:, ::-1]], 1)
    return c.surf(part, rows, paint, cap="strip", kind="solid", **kw)


def around(c, z, az, off=0.0):
    """Point on the torso shell. az 0 = front, positive toward the character's left."""
    rx, rf, rb, n = interp(c.tkeys, z)
    a = -math.pi / 2 + az
    cs, sn = math.cos(a), math.sin(a)
    return np.array((float((rx + off) * spow(cs, 2 / n)), float((rf + off if sn < 0 else rb + off) * spow(sn, 2 / n)), z))


def loft(c, part, levels, paint, segs=28, cy=0.0, wob=None, **kw):
    """Stack of ellipses (z, rx, ry[, y shift]) from bottom to top. wob(angle, level) scales each point."""
    a = ring_angles(segs)
    rows = []
    for i, lv in enumerate(levels):
        z, rx, ry = lv[:3]
        k = wob(a, i) if wob else 1
        rows.append(np.stack([rx * k * np.cos(a), cy + (lv[3] if len(lv) > 3 else 0) + ry * k * np.sin(a), np.full(segs, z)], 1))
    return c.surf(part, rows, paint, kind="solid", **kw)


def limb_point(c, kind, s, x, a, r):
    """a = 3pi/2 is the front of the limb."""
    o, d, *_ = c.limbs[("Left" if s > 0 else "Right") + kind]
    o, d = np.array(o), np.array(d)
    y = np.array((0, 1, 0))
    return o + d * x + np.cross(y, d) * math.cos(a) * r + y * math.sin(a) * r


def rounds(c, part, pts, r, paint, share, flat=1.0, segs=10):
    for p in pts:
        c.ball(part, p, (r, r * flat, r), paint, segs, 6, share=share, ao=False)


def buttons(c, spots, r, color, part="UpperTorso", share="button"):
    tree = c.bvh(("UpperTorso", "LowerTorso"))
    for x, z in spots:
        p = c.front(x, z, tree=tree)
        c.ball(part, (p[0], p[1] - r * .25, p[2]), (r, r * .5, r), metal(color), 10, 6, share=share, ao=False)


def moustache(c, z, span, curl, thick, base, tip, seed=0, droop=0.0):
    """Two thick handles that leave from under the nose and curl at the ends."""
    c.on("moustache")
    for s in BOTH:
        pts, rad = [], []
        for i in range(8):
            t = i / 7
            x = s * (.02 + span * t)
            zz = z - .06 * math.sin(t * math.pi) - droop * t * t
            y = c.head_point(math.asin(max(-.9, min(.9, x / c.h[1]))), zz)[0][1] - thick * .75
            pts.append((x, y, zz))
            rad.append(thick * (.7 + .7 * math.sin(min(t * 1.5, 1) * math.pi * .7)) * (1 - .45 * t))
        end = np.array(pts[-1])
        for i in range(1, 9):
            a = -math.pi / 2 + i / 8 * 4.4
            k = curl * (1 - .55 * i / 8)
            pts.append(tuple(end + (s * k * math.cos(a), -.004 * i, curl + k * math.sin(a))))
            rad.append(max(.008, rad[7] * (1 - i / 9)))
        c.tube("Head", pts, rad, streaks(base, tip, seed), 8, share="tache", bump=1)
    c.on("body")


def locks(c, piece, spec, paint, share):
    """spec: (azimuth, height fraction, direction (x, y, z), length, width)."""
    c.on(piece)
    cz, rz = c.h[0], c.h[4]
    for az, hf, way, ln, w in spec:
        p, n = c.head_point(az, cz + rz * hf, .02)
        c.clump(p, np.array(way, float), ln, w, .7, .45, share, paint, up=n)
    c.on("body")


def brim(c, piece, z, outer, inner, paint, thick=.05, ns=40, part="Head"):
    """Hat brim. outer(az) -> (half width, half depth, rise); inner = (half width, half depth)."""
    c.on(piece)

    def fn(t, s):
        az = -math.pi + TAU * s
        a = -math.pi / 2 + az
        ox, oy, dz = outer(az)
        k = 1 - t
        x, y = inner[0] + (ox - inner[0]) * k, inner[1] + (oy - inner[1]) * k
        return (x * math.cos(a), y * math.sin(a), z + dz * k ** 2)
    sheet(c, part, fn, 6, ns, paint, thick)


def foot_shell(c, x, floor, L, W, H, paint, turn=.14, y=.02, prof=None):
    """A rounded shoe body on both feet."""
    prof = prof or [(0, .9, .93, .93), (.05, 1, 1, 1), (.3, 1, 1, 1), (.45, .95, .9, .96), (.6, .9, .7, .94), (.75, .82, .5, .92),
                    (.9, .76, .38, .9), (1.0, .66, .28, .82)]
    for s in BOTH:
        part = ("Left" if s > 0 else "Right") + "Foot"
        X, Y = c.foot_frame(s, x, turn)
        o = np.array((x * s, y, floor))
        a = ring_angles(22)
        sn = np.sin(a)
        P = [o + X * (W / 2 * w * spow(np.cos(a), 2 / 2.5))[:, None]
             + Y * (np.where(sn < 0, L * .64 * f, L * .36 * b) * spow(sn, 2 / 2.35))[:, None] + (0, 0, H * z) for z, w, f, b in prof]
        c.surf(part, P, paint, share="shoe" + part, kind="solid", scale=1.4, tag=(("Shoe", part[:-4]), [0, 1], None))


def boot(c, x, floor, L, W, color, sole, top, keys, H=.5, sole_h=.12, sole2=None, trim=None, gloss=.3, seed=2):
    """Leather boot: foot, heel and a shaft up the shin that starts `top` studs below the hip."""
    c.on("shoes")

    def paint(q):
        col, h = leather(color, seed, gloss)(q)
        z = q.P[..., 2] - floor
        col, h = stitched(q, col, h, z - sole_h - .035, trim or "#d9b477")
        col, h = line(q, col, h, z - H * .62 - .5 * np.abs(q.N[..., 0]) * .1, rgb(color) * .6, .008, -.008)
        m = q.aa(z - sole_h)
        col = over(col, weave(q, sole, .08, 5), m)
        if sole2:
            for k in (.3, .66):
                col = over(col, sole2, q.aa(np.abs(z - sole_h * k) - sole_h * .1))
        h = h * (1 - m) + m * (.018 + .006 * np.sin(q.X * TAU / .07))
        return col, h
    foot_shell(c, x, floor, L, W, H, paint)
    end = c.limbs["LeftLeg"][3]

    def shaft(q):
        col, h = leather(color, seed + 1, gloss)(q)
        h = h + stacks(q, q.L * .82, .08, .03, 4, .05, seed)
        col, h = stitched(q, col, h, q.Y - .09, trim or "#d9b477")
        col, h = line(q, col, h, q.Y - .035, trim or rgb(color) * .55, .022, .016)
        col, h = stitched(q, col, h, q.X, trim or "#d9b477")
        return col, h
    c.limb("Leg", top, end + .06, keys, shaft, rings=9, segs=18, rim=(True, False), bump=1)
    c.on("body")


def sole_slab(c, x, floor, L, W, th, paint, turn=.14, y=.02):
    foot_shell(c, x, floor, L, W, th, paint, turn, y, [(0, .92, .95, .95), (.2, 1, 1, 1), (.8, 1, 1, 1), (1, .94, .96, .96)])


# ------------------------------------------------------------------ face
def features(f, tone, iris, eye=(.23, .02, .13, .14), brow=None, lid=(.2, .2), look=(0, 0), cheeks="#e8705f", skip=None, lash=.02,
             brows=((.36, .4, .34), (.34, .37, .33)), bw=.04, wing=.02):
    ex, ez, rx, rz = eye
    for s, ld, tilt in ((1, lid[0], .05), (-1, lid[1], -.05)):
        if s != skip:
            f.eye(s, ex, ez, rx, rz, iris, look, ld, .04, tilt, .56, lash, tone, wing)
    if brow:
        for s, b in zip(BOTH, brows):
            f.stroke([(s * (ex - .14), ez - eye[1] + b[0] - .12), (s * ex, ez - eye[1] + b[1] - .12), (s * (ex + .16), ez - eye[1] + b[2] - .13)],
                     [bw * .7, bw, bw * .25], brow, .03)
    for s in BOTH:
        f.glow(s * (ex + .13), ez - rz - .06, .11, .065, cheeks, .5)


def stubble(f, color, z=-.18, a=.45):
    m = ss(z + .06, z - .1, f.z)
    f.ink(color, m * (.1 + a * (f.c.noise(.012, .012, 5) > .6)))


# ------------------------------------------------------------------ builds
def build(slug, dressed, tone, blush, keys, waist, neck, arm, ak, leg, lk, density=215):
    c = Goof(slug, dressed, tone, blush, density)
    c.set_torso(keys, waist, neck, .18)
    c.set_limb("Arm", *arm)
    c.set_limb("Leg", *leg)
    c.ak, c.lk = ak, lk
    return c


MAN = [(-.45, .5, .34, .38, 2.5), (-.1, .52, .36, .4, 2.5), (.35, .48, .34, .36, 2.5), (.85, .58, .39, .39, 2.7), (1.2, .64, .39, .4, 2.7),
       (1.42, .52, .32, .36, 2.4), (1.56, .24, .22, .24, 2)]
MAN_AK = [(-.15, .09, .1), (0, .19, .2), (.3, .175, .185), (.6, .14, .148), (1.14, .105, .11), (1.3, .105, .11)]
MAN_LK = [(-.2, .24, .27), (.2, .235, .265), (.66, .165, .175), (1.0, .17, .185), (1.34, .115, .125), (1.5, .115, .125)]


def arm_skin(c, a=.6, b=1.18, paint=None):
    c.limb("Arm", a, b, c.ak, paint or skin(c.tone, c.blush), rings=6, segs=14, rim=(False, False))


def bare_hands(c, r, paint=None, skip_left=False):
    c.hands(r, paint, share="glove" if paint else "hand")
    if skip_left:
        c.parts["LeftHand"] = ([], [])


def belt(c, z, color, buckle=None, off=.075, size=.16, width=.14, n=2.0):
    c.on("belt")
    c.torso(z, z + width, off, leather(color, 9, .3, True), 4, 30, rim=(True, True))
    if buckle:
        c.medal((0, -.4, z + width / 2), size, buckle[0], buckle[1], "belt", "LowerTorso", .06, n)
    c.on("body")


# ------------------------------------------------------------------ banana brian
def sticker():
    im, d = art()
    d.ellipse((10, 130, 690, 570), fill="#1f4fbf")
    d.ellipse((35, 155, 665, 545), outline="#ffffff", width=16)
    t = words(["TOP", "BANANA"], "#ffe84a", "#14285e", w=500)
    k = min(520 / t.width, 320 / t.height)
    t = t.resize((int(t.width * k), int(t.height * k)), Image.LANCZOS)
    im.alpha_composite(t, ((700 - t.width) // 2, (700 - t.height) // 2))
    return im


def peel_paint(q):
    """Banana skin with ridges, freckles and bruises."""
    q.gloss = .18
    ridge = np.abs(np.sin(np.arctan2(q.P[..., 0], -q.P[..., 1]) * 3))
    col = weave(q, "#ffd427", .025, 3)
    col = over(col, "#f2a900", ss(.25, 0, ridge) * .75)
    col = over(col, "#fff06a", ss(.8, 1, ridge) * .45)
    col = over(col, "#6b4312", np.clip((q.noise(.07, .07, 7) - .76) * 7, 0, 1) * .8)
    col = over(col, "#a9741a", np.clip((q.noise(.3, .35, 21, 3) - .62) * 3.5, 0, 1) * .6)
    h = ridge * .022 + drape(q, 8, .4, .6, .06, .016, seed=2)
    return col, h


def banana_brian(dressed):
    tone, blush = "#f2bd95", "#de6b58"
    c = build("banana-brian", dressed, tone, blush, MAN, .4, 1.56, ((.68, 0, 1.22), .22, .6, 1.14, .15), MAN_AK,
              ((.3, 0, -.25), .03, .66, 1.3, .14), MAN_LK)

    def draw(f):
        features(f, tone, "#3b83c4", (.22, .03, .13, .15), "#8a4f22", (.14, .34), (.02, 0), brows=((.42, .48, .42), (.34, .34, .3)))
        stubble(f, "#a5705a", -.24, .35)
        f.mouth(.02, -.27, .4, .015, -.19, .3, .55, .04, buck=True)
    c.head(2.14, .56, .54, .54, .6, draw, 2.4, 2.5, 1.04, neck=(1.45, .2))
    c.ears(2.12, .15)
    c.nose(2.1, (.11, .11, .11))
    if not dressed:
        c.nude(1.62, c.ak, 1.16, c.lk, 1.36, (.31, -1.9, .72, .38, .34), hand=.18)
        return c
    bare_hands(c, .18)
    arm_skin(c, .3, 1.18)
    legs = skin(tone, blush)

    def hairy(q):
        col, h = legs(q)
        col = over(col, "#6a3f22", ((q.noise(.011, .07, 13) > .74) & (q.Y > .1)) * .75)
        col = over(col, rgb(blush), np.exp(-((q.Y - .42) / .1) ** 2) * (q.N[..., 1] < -.3) * .4)
        return col, h
    c.on("body")
    c.limb("Leg", .45, 1.34, c.lk, hairy, rings=13, segs=16, rim=(False, False))
    r = np.random.default_rng(3)
    for s in BOTH:
        for _ in range(34):
            x, a = r.uniform(.56, .95), r.uniform(.55, 1.45) * math.pi if s < 0 else r.uniform(1.55, 2.45) * math.pi
            rad = interp(c.lk, x)[0]
            p, q = limb_point(c, "Leg", s, x, a, rad - .01), limb_point(c, "Leg", s, x + .02, a, rad + r.uniform(.04, .08))
            c.tube(("Left" if s > 0 else "Right") + ("UpperLeg" if x < .66 else "LowerLeg"), [p, q], [.007, .001],
                   plain("#5a3418"), 3, share="leghair")

    def shorts(q):
        col, h = weave(q, "#2f7d8c", .05, 2), drape(q, 12, .6, .4, .05, .024, seed=3)
        x, _, z = xyz(q)
        for period, wd, color in ((.2, .035, "#1d4f66"), (.2, .006, "#ffd427")):
            for g in (((q.X % period) - period / 2), ((z % period) - period / 2)):
                col = over(col, color, q.aa(np.abs(g) - wd) * .6)
        return col, h
    c.trousers(.08, [(-.2, .26, .29), (.1, .28, .31), (.45, .24, .26), (.56, .25, .27)], .56, shorts,
               mat("#2f7d8c", lambda q, col, h: stitched(q, *shorts(q)[:1], shorts(q)[1], q.Y - q.L + .07), folds=6),
               rings=9, segs=18, rim=(False, True))

    c.on("socks")

    def sock(q):
        col, h = knit("#f7f4ea", 3)(q)
        z = q.P[..., 2]
        for zz, color in ((-1.0, "#e8433d"), (-1.1, "#2b59c3")):
            col = over(col, color, q.aa(np.abs(z - zz) - .03))
        return col, h
    c.limb("Leg", .88, 1.34, [(.88, .19, .205), (1.0, .2, .215), (1.34, .14, .15)], sock, rings=10, segs=18, rim=(True, False))
    foot_shell(c, .32, -1.86, .7, .4, .36, sock)
    c.on("shoes")
    sole_slab(c, .32, -1.93, .82, .5, .11, leather("#7a4a26", 4, .05, True))
    for s in BOTH:
        X, Y = c.foot_frame(s, .32, .14)
        o = np.array((.32 * s, .02, -1.86))
        part = ("Left" if s > 0 else "Right") + "Foot"
        for f, top in ((.34, .24), (.08, .36)):
            pts = [o + X * .23 * math.cos(a) - Y * f + (0, 0, top * math.sin(a) ** .6) for a in np.linspace(.04, math.pi - .04, 9)]
            c.tube(part, pts, .06, leather("#8c5a2e", 6, .15, True), 7, flat=.35, up=(0, 0, 1), share="strap")
            c.ball(part, o - Y * f + X * .1 * s + (0, 0, top + .02), .035, metal("#e0b64a"), 8, 5, share="stud")

    c.on("banana")

    def banana(t, s, z0, z1, gap):
        z = z0 + (z1 - z0) * t
        az = gap(z) + (TAU - 2 * gap(z)) * s
        a = -math.pi / 2 + az
        rx = np.interp(z, [-.1, .4, 1.2, 1.6, 2.1, 2.55, 2.85, 3.15, 3.45], [.62, .68, .8, .76, .74, .68, .53, .3, .14])
        ry = np.interp(z, [-.1, .4, 1.2, 1.6, 2.1, 2.55, 2.85, 3.15, 3.45], [.47, .5, .53, .6, .66, .66, .52, .3, .14])
        lean = np.interp(z, [2.4, 3.45], [0, .3])
        return (rx * spow(math.cos(a), .85), ry * spow(math.sin(a), .85) + lean, z)
    hole = lambda z: float(np.interp(z, [-.1, 1.42, 1.62, 1.85, 2.2, 2.45, 2.62, 2.78], [.04, .05, .55, .94, 1.02, .82, .45, .012]))  # noqa: E731
    logo = sticker()

    def skin_fn(q):
        col, h = peel_paint(q)
        col, h = decal(q, col, h, logo, .34, .86, .52)
        inner = q.u > .5
        col = np.where(inner[..., None], weave(q, "#fff0bd", .04), col)
        rim = (q.u < .014) | (np.abs(q.u - .5) < .014) | (q.u > .986)
        col = over(col, "#fff3c4", rim * 1.0)
        return col, np.where(inner, 0, h)
    zs = [-.1, .2, .5, .85, 1.2, 1.42, 1.55, 1.64, 1.75, 1.85, 2.0, 2.2, 2.35, 2.45, 2.55, 2.62, 2.7, 2.8, 2.95, 3.1, 3.25, 3.45]
    sheet(c, "UpperTorso", lambda t, s: banana(0, s, zs[int(round(t * (len(zs) - 1)))], 0, hole), len(zs), 30, skin_fn, .06,
          scale=1.1)
    for s in BOTH:
        c.limb("Arm", -.12, .46, [(-.12, .1, .11), (0, .24, .25), (.25, .22, .23), (.46, .19, .2)], peel_paint, rings=8, segs=16,
               sides=(s,), bump=1)
    c.on("banana-stem")
    stem = [(0, .3, 3.4), (0, .34, 3.58), (.03, .42, 3.74), (.09, .52, 3.83)]
    c.tube("Head", stem, [.14, .1, .085, .095], mat("#8a7a24", lambda q, col, h: (
        over(col, "#3d2a0c", ss(.6, .95, q.v)), h + np.sin(q.u * TAU * 7) * .012)), 10)

    c.on("banana-peels")
    for i, az in enumerate((.62, -.62, 2.25, -2.25)):
        a = -math.pi / 2 + az
        out = np.array((math.cos(a), math.sin(a), 0))
        base = np.array((.6 * math.cos(a), .46 * math.sin(a), .12))
        k = 1 if i % 2 else .82
        pts = [base, base + out * .22 + (0, 0, -.06), base + out * .4 + (0, 0, -.3 * k), base + out * .48 + (0, 0, -.64 * k),
               base + out * .62 + (0, 0, -.86 * k), base + out * .76 + (0, 0, -.82 * k)]

        def flap(q):
            col, h = peel_paint(q)
            inner = q.u < .5
            cream = weave(q, "#fff0bd", .05)
            cream = over(cream, "#e9c766", ((np.sin(q.u * TAU * 14) > .8)) * .55)
            return np.where(inner[..., None], cream, col), h
        c.tube("LowerTorso", pts, [.27, .32, .29, .23, .14, .02], flap, 14, flat=.2, up=tuple(out + (0, 0, .5)), bump=1, kind="solid")
    c.on("body")
    return c


# ------------------------------------------------------------------ chef gusto
def chef_gusto(dressed):
    tone, blush = "#eaa97f", "#d2554a"
    keys = [(-.5, .8, .66, .66, 2.4), (-.2, .96, .86, .76, 2.3), (.3, 1.08, 1.08, .82, 2.2), (.75, 1.02, .94, .8, 2.3),
            (1.15, .9, .68, .68, 2.4), (1.42, .68, .5, .54, 2.4), (1.62, .34, .3, .34, 2)]
    ak = [(-.2, .12, .12), (0, .27, .28), (.3, .26, .27), (.6, .22, .23), (1.12, .16, .17), (1.28, .16, .17)]
    lk = [(-.25, .36, .4), (.2, .34, .38), (.6, .25, .27), (1.1, .18, .2), (1.3, .18, .2)]
    c = build("chef-gusto", dressed, tone, blush, keys, .45, 1.6, ((1.0, 0, 1.18), .3, .58, 1.1, .18), ak,
              ((.45, 0, -.3), .04, .56, 1.1, .14), lk, 205)

    def draw(f):
        for s in BOTH:  # eyes squeezed shut with joy
            f.stroke([(s * .12, .06), (s * .24, .15), (s * .37, .06)], [.014, .032, .012], "#2a1710")
            f.stroke([(s * .37, .06), (s * .43, .07)], [.012, .002], "#2a1710")
            f.glow(s * .38, -.1, .14, .09, "#e2503f", .62)
        f.stroke([(.08, .25), (.25, .35), (.42, .27)], [.028, .05, .014], "#3a2012", .035)
        f.stroke([(-.08, .25), (-.25, .35), (-.42, .27)], [.028, .05, .014], "#3a2012", .035)
        f.mouth(0, -.3, .38, -.01, -.2, .28, .62, 0, lip="#c9705c")
    c.head(2.22, .66, .6, .58, .66, draw, 2.4, 2.5, 1.14, neck=(1.5, .3))
    c.ears(2.2, .17)
    c.nose(2.16, (.19, .17, .15), amount=1.5)
    if not dressed:
        c.nude(1.66, ak, 1.14, lk, 1.14, (.47, -1.78, .84, .5, .34), hand=.21)
        return c
    bare_hands(c, .21)
    arm_skin(c, .7, 1.16)

    def check(q):
        col, h = weave(q, "#f2f0ea", .03), drape(q, 16, .6, .5, .06, .025, seed=4)
        a, b = (q.X / .11) % 2 < 1, (q.P[..., 2] / .11) % 2 < 1
        col = over(col, "#23232b", (a & b) * 1.0)
        col = over(col, "#77767e", (a ^ b) * 1.0)
        return col, h
    c.trousers(.0, [(-.25, .42, .47), (.2, .4, .45), (.7, .3, .32), (1.12, .26, .29)], 1.12, check, check, rings=12, segs=18)
    boot(c, .47, -1.78, .84, .52, "#2a2730", "#14131a", .94, [(.94, .26, .29), (1.16, .22, .24)], .42, .1, trim="#55505c")

    c.on("jacket")

    def jacket(q):
        col, h = weave(q, "#fbf8f0", .02, 3), stacks(q, .2, .09, .032, 6, .06, 5) + drape(q, 16, 1.2, .6, .07, .02, .3, .9, seed=6)
        x, y, z = xyz(q)
        front = q.N[..., 1] < 0
        flap = .36 - .06 * np.clip(.6 - z, 0, 1)
        d = np.where(front, x - flap, 9)
        h = h + ss(.012, -.012, d) * front * .022
        col = over(col, "#c9302f", q.aa(np.abs(d) - .022))
        col, h = stitched(q, col, h, d + .06, "#b9b2a6")
        for zz in (.02, 1.5):
            col, h = stitched(q, col, h, z - zz, "#b9b2a6")
        for sx, sz, r, color in ((-.55, .35, .09, "#b8341f"), (.62, .72, .06, "#c98a1c"), (-.3, 1.0, .035, "#7b9a2c")):
            d = np.hypot(x - sx, z - sz) - r + (q.noise(.05, .05, 31, 2) - .5) * .09
            col = over(col, color, q.aa(d) * front * .8)
        return col, h
    c.torso(-.08, 1.62, .06, jacket, 16, 36)
    c.limb("Arm", -.2, .8, ak, mat("#fbf8f0", lambda q, col, h: (col, h + stacks(q, q.L - .15, .07, .03, 5, .05, 2)), folds=14, seed=8),
           off=.05, rings=12, segs=18, bump=1.2)
    c.limb("Arm", .7, .9, ak, mat("#fbf8f0", lambda q, col, h: line(q, *stitched(q, col, h, q.Y - .05, "#b9b2a6"), q.Y - q.L + .05,
                                                                      "#c9302f", .02)), off=.1, rings=5, segs=18, rim=(True, True))
    buttons(c, [(x, z) for x in (-.26, .26) for z in (.62, .9, 1.17)], .07, "#d6a02e")

    c.on("neckerchief")
    scarf = mat("#d8322f", lambda q, col, h: (over(col, "#ffffff", q.aa(np.hypot((q.X % .12) - .06, (q.Y % .12) - .06) - .016)), h), folds=10)
    c.tube("UpperTorso", [(.46 * math.sin(a), -.4 * math.cos(a), 1.58 - .06 * math.cos(a)) for a in np.linspace(0, TAU, 20, endpoint=False)],
           .1, scarf, 9, closed=True, bump=1)
    for s in BOTH:
        p = c.front(s * .1, 1.34)
        c.tube("UpperTorso", [(0, p[1] - .06, 1.5), (s * .11, p[1] - .09, 1.34), (s * .19, p[1] - .08, 1.14)], [.07, .11, .02], scarf, 8,
               flat=.35, up=(0, -1, 0))
    c.ball("UpperTorso", (0, c.front(0, 1.5)[1] - .09, 1.5), (.11, .08, .09), scarf, 12, 8)

    c.on("apron")
    apron_art = words(["MAMMA", "YUM!"], "#c9302f", w=600)

    def apron(q):
        col, h = weave(q, "#e9d9b5", .06, 9), drape(q, 14, 1.4, .7, .06, .024, seed=12)
        x, y, z = xyz(q)
        for k in (-1, 1):
            col, h = stitched(q, col, h, np.abs(x) - .72 + .1 * np.clip(z, 0, 1), "#8a6a3a")
        col, h = line(q, col, h, z + .9, "#c9302f", .035)
        col, h = line(q, col, h, z + .78, "#c9302f", .012)
        d = np.maximum(np.abs(x + .28) - .27, np.abs(z + .38) - .2)
        col, h = stitched(q, col, h + ss(.012, -.012, d) * .02, d + .03, "#8a6a3a")
        col, h = decal(q, col, h, apron_art, .2, -.08, .66)
        for sx, sz, r, color in ((-.42, .1, .14, "#b8341f"), (.45, -.58, .1, "#c98a1c"), (.05, -.7, .07, "#6b3f1f"), (-.62, -.62, .06, "#b8341f")):
            d = np.hypot(x - sx, (z - sz) * 1.2) - r + (q.noise(.05, .06, 41, 2) - .5) * .14
            col = over(col, color, q.aa(d) * .85)
        return col, h

    def apron_pos(t, s):
        z = -1.0 + 1.42 * t
        az = (2 * s - 1) * (1.08 - .2 * t)
        p = around(c, max(z, -.2), az, .13)
        p[2] = z
        if z < -.2:
            p[1] -= (-.2 - z) * .06
        return p
    sheet(c, "LowerTorso", apron_pos, 12, 24, apron, .035, scale=1.15)
    tie = mat("#c9302f", lambda q, col, h: stitched(q, col, h, q.Y - .06, "#f3d9b0"), folds=8)
    c.torso(.36, .48, .15, tie, 4, 36)
    knot = around(c, .42, math.pi, .18)
    c.ball("LowerTorso", knot, (.11, .08, .09), tie, 12, 8)
    for s in BOTH:
        c.tube("LowerTorso", [knot, knot + (s * .22, .1, .12), knot + (s * .3, .06, -.04), knot], [.03, .09, .07, .02], tie, 8, flat=.45,
               up=(0, 1, 0))
        c.tube("LowerTorso", [knot, knot + (s * .12, .1, -.24), knot + (s * .2, .1, -.55)], [.04, .07, .085], tie, 8, flat=.3,
               up=(0, 1, 0))
    c.on("body")
    locks(c, "hair", [(az, hf, (math.sin(az) * .5, -math.cos(az) * .5, -.8), .3, .12) for az in np.linspace(1.35, TAU - 1.35, 15)
                      for hf in (-.02, .26)], strand("#3b2214", "#8a5a30", "#180c06"), "hair")

    c.on("toque")
    top = 2.22 + .66

    def band(q):
        col, h = weave(q, "#fbf9f3", .02), np.abs(np.sin(q.u * math.pi * 22)) ** .6 * .016
        col, h = line(q, col, h, q.Y - .05, "#c9302f", .018)
        col, h = stitched(q, col, h, q.Y - q.L + .04, "#b9b2a6")
        return col, h
    loft(c, "Head", [(top - .24, .62, .58), (top - .2, .65, .61), (top + .14, .61, .57), (top + .18, .55, .52)], band, 36)

    def puff(q):
        a = np.arctan2(q.P[..., 1], q.P[..., 0])
        pleat = np.abs(np.sin(a * 8 + q.noise(.3, .3, 3) * 2))
        col = weave(q, "#fdfbf6", .02, 4)
        col = over(col, "#cfd2e2", ss(.35, 0, pleat) * ss(.85, .1, q.v) * .8)
        return col, pleat ** .5 * .04 * ss(1, .4, q.v) + drape(q, 12, 1.4, .5, .08, .025, seed=2)
    loft(c, "Head", [(top + .1, .55, .52), (top + .3, .66, .62), (top + .52, .86, .8), (top + .74, .9, .84, .04), (top + .92, .76, .7, .07),
                     (top + 1.02, .46, .42, .09), (top + 1.05, .08, .08, .1)], puff, 40,
         wob=lambda a, i: 1 + (0, .02, .1, .12, .1, .05, 0)[i] * np.abs(np.sin(a * 4)) ** .6, bump=1.2)

    c.on("body")
    moustache(c, 2.03, .48, .14, .085, "#3b2214", "#8a5a30", 2)

    c.on("spoon")
    g = np.array(c.grip(-1)) + (-.03, -.04, .04)
    d = unit(np.array((-.3, -.12, 1.0)))
    wood = mat("#c98d4b", lambda q, col, h: (over(col, "#8a5524", (np.sin(q.X * 90 + q.noise(.2, .5, 3) * 9) > .6) * .5), h), gloss=.3)
    with c.rigid("RightHand"):
        c.tube("RightHand", [g - d * .4, g - d * .2, g + d * .6, g + d * 1.35], [.07, .085, .065, .085], wood, 10, ao=False)
        head = g + d * 1.7
        yaw = math.atan2(d[0], d[2])
        rot = ((math.cos(yaw), 0, math.sin(yaw)), (0, 1, 0), (-math.sin(yaw), 0, math.cos(yaw)))

        def bowl(q):
            col, h = wood(q)
            x, y, z = xyz(q)
            r = np.hypot((x - head[0]) / .28, (z - head[2]) / .4)
            front = y < head[1]
            sauce = front * q.aa(r - .72 + (q.noise(.08, .08, 8, 2) - .5) * .35, .02)
            col = over(col, "#c5301c", sauce)
            col = over(col, "#3f8f3a", sauce * (q.noise(.03, .03, 12) > .75))
            return col, h - front * ss(1, .3, r) * .04 + sauce * .03
        c.ball("RightHand", head, (.3, .11, .42), bowl, 18, 12, rot=rot, bump=1, ao=False)
        c.tube("RightHand", [g - d * .02, g + d * .14], .098, leather("#c9302f", 3, .3, True), 10, ao=False)
    c.on("body")
    return c


# ------------------------------------------------------------------ captain barnacle
def skull_art():
    im, d = art()
    for a, b in (((110, 470), (590, 640)), ((590, 470), (110, 640))):
        d.line((*a, *b), fill="#f6efe0", width=62)
        for p in (a, b):
            d.ellipse((p[0] - 46, p[1] - 46, p[0] + 46, p[1] + 46), fill="#f6efe0")
    d.ellipse((140, 40, 560, 440), fill="#f6efe0")
    d.rounded_rectangle((250, 340, 450, 530), 40, fill="#f6efe0")
    for x in (255, 445):
        d.ellipse((x - 65, 200, x + 65, 325), fill="#17141d")
    d.polygon([(350, 330), (318, 395), (382, 395)], fill="#17141d")
    for x in (300, 350, 400):
        d.line((x, 445, x, 530), fill="#17141d", width=16)
    return im


def captain_barnacle(dressed):
    tone, blush = "#d99a72", "#b84a3a"
    keys = [(-.45, .6, .44, .46, 2.5), (-.1, .62, .48, .48, 2.5), (.35, .64, .52, .46, 2.4), (.85, .74, .52, .48, 2.6),
            (1.2, .8, .46, .46, 2.7), (1.42, .64, .38, .42, 2.4), (1.58, .3, .26, .28, 2)]
    ak = [(-.18, .1, .11), (0, .23, .24), (.3, .21, .22), (.6, .18, .19), (1.12, .13, .14), (1.3, .13, .14)]
    c = build("captain-barnacle", dressed, tone, blush, keys, .4, 1.58, ((.83, 0, 1.2), .24, .6, 1.12, .15), ak,
              ((.34, 0, -.28), .04, .6, 1.2, .14), MAN_LK, 205)

    def draw(f):
        features(f, tone, "#2f9e8f", (.23, .04, .13, .14), "#4a2c1a", (.3, .3), (-.02, 0), skip=-1,
                 brows=((.41, .39, .46), (.34, .4, .42)), bw=.055)
        f.stroke([(-.4, .27), (-.33, .12)], [.004, .012, .004], "#8a3a2a")
        f.stroke([(-.4, -.04), (-.44, -.14)], [.004, .012, .004], "#8a3a2a")
        f.mouth(.03, -.25, .34, .0, -.15, .4, .4, .07, gold=1, gap=.04)
    c.head(2.16, .6, .56, .56, .62, draw, 2.4, 2.5, 1.12, neck=(1.45, .25))
    c.ears(2.14, .16)
    c.nose(2.12, (.15, .14, .15), amount=1.4)
    if not dressed:
        c.nude(1.64, ak, 1.16, MAN_LK, 1.24, (.35, -1.86, .84, .46, .34), hand=.2)
        return c
    bare_hands(c, .2, skip_left=True)

    def stripes(q, col, h):
        z = q.P[..., 2]
        col = over(col, "#c8332d", q.aa(np.abs((z % .22) - .11) - .055))
        return col, h
    c.on("shirt")
    c.torso(.1, 1.56, .0, mat("#f3ead6", stripes, folds=14, seed=2), 14, 32)

    c.on("bottom")
    c.trousers(.12, [(-.2, .3, .34), (.2, .31, .35), (.62, .24, .26), (.8, .28, .3), (.92, .18, .2)], .9,
               mat("#3b3350", folds=14, seed=4), mat("#3b3350", lambda q, col, h: (
                   col, h + stacks(q, q.L - .12, .07, .032, 5, .05, 3)), folds=18, seed=5), rings=12, segs=18)
    boot(c, .36, -1.88, .88, .5, "#4a2a1a", "#1d130d", .74, [(.74, .29, .31), (.82, .25, .27), (1.0, .2, .22), (1.26, .17, .19)],
         .46, .11, trim="#e3b347")
    for s in BOTH:
        c.on("shoes")
        c.limb("Leg", .72, .88, [(.72, .34, .36), (.88, .27, .29)], leather("#6a3d22", 8, .25, True), rings=5, segs=18, rim=(True, True),
               sides=(s,))
    belt(c, .1, "#2a1a12", (skull_art(), "#e7b23c"), .085, .17, .18, 3.0)

    c.on("sash")
    c.torso(.26, .46, .05, mat("#c8332d", folds=26, seed=9, gloss=.15), 6, 32)

    c.on("coat")
    navy = "#1f3566"
    gold = "#e9b63f"

    def braid(q, col, h, d, w=.05):
        m = q.aa(np.abs(d) - w)
        twist = np.abs(np.sin((q.X + q.Y) * 55))
        col = over(col, rgb(gold) * (.65 + .55 * twist)[..., None], m)
        return col, h + m * (.014 + .008 * twist)

    def gap(z):
        return float(np.interp(z, [-1.15, -.1, .4, 1.1, 1.56], [.82, .52, .46, .52, .75]))

    def coat_pos(t, s):
        z = -1.15 + 2.71 * t
        az = gap(z) + (TAU - 2 * gap(z)) * s
        p = around(c, max(z, -.1), az, .11)
        if z < -.1:
            k = (-.1 - z)
            fl = 1 + k * .22 + .06 * math.sin(az * 9) * k
            p[0] *= fl
            p[1] *= fl
        p[2] = z
        return p

    def coat(q):
        col, h = weave(q, navy, .06, 6), drape(q, 20, .2, .8, .06, .02, 0, .5, seed=8)
        x, y, z = xyz(q)
        inner = q.u > .5
        for edge in (.018, .482):
            col, h = braid(q, col, h, (q.u - edge) * q.W, .045)
        col, h = braid(q, col, h, z + 1.07, .045)
        col, h = stitched(q, col, h, z + .95, gold)
        col, h = stitched(q, col, h, x * (y > 0), "#4c66a0")
        for s in BOTH:
            d = np.maximum(np.abs(x - s * .66) - .17, np.abs(z + .22) - .08) + (q.N[..., 1] > 0)
            col, h = braid(q, col, h + ss(.01, -.01, d) * .025, d, .02)
        col = np.where(inner[..., None], weave(q, "#a8262c", .05), col)
        return col, np.where(inner, 0, h)
    sheet(c, "UpperTorso", coat_pos, 22, 34, coat, .06, scale=1.1)
    for s in BOTH:  # turned back lapels
        def lapel(t, u, s=s):
            z = .5 + 1.0 * t
            w = .1 + .24 * t
            a0 = gap(z)
            az = s * (a0 + w * (u if s > 0 else 1 - u) / .7)
            return around(c, z, az, .18)
        sheet(c, "UpperTorso", lapel, 8, 6, mat("#a8262c", lambda q, col, h: braid(q, col, h, np.minimum(np.abs(q.u - .02), np.abs(q.u - .48))
                                                                                   * q.W, .025)), .04)
    buttons(c, [(s * x, z) for s in BOTH for x, z in ((.45, .7), (.5, .95), (.56, 1.2))], .065, gold)

    def cuff(q):
        col, h = weave(q, "#a8262c", .05), q.zero.copy()
        col, h = braid(q, col, h, q.Y - .05, .03)
        col, h = braid(q, col, h, q.Y - q.L + .05, .03)
        return col, h
    for s in BOTH:
        c.limb("Arm", -.18, .86, ak, mat(navy, lambda q, col, h: (col, h + stacks(q, q.L * .9, .06, .025, 4, .05, 2)), folds=16, seed=10,
                                          amount=.06), off=.06, rings=13, segs=18, sides=(s,), bump=1.1)
        c.limb("Arm", .72, 1.02, [(.72, .25, .26), (1.02, .29, .3)], cuff, rings=6, segs=18, rim=(True, True), sides=(s,))
        for i in range(3):
            c.ball(("Left" if s > 0 else "Right") + "LowerArm", limb_point(c, "Arm", s, .8 + .07 * i, 3 * math.pi / 2, .28 + .01 * i), .035,
                   metal(gold), 8, 5, share="cuffbtn")
        c.limb("Arm", .95, 1.1, [(.95, .15, .16), (1.1, .2, .21)], mat("#f3ead6", lambda q, col, h: (
            col, h + np.sin(q.u * TAU * 12) * .02)), rings=4, segs=18, rim=(True, True), sides=(s,))
        p = around(c, 1.4, s * math.pi / 2, .14)
        top = (p[0] * 1.02, 0, 1.45)
        c.ball("UpperTorso", top, (.3, .26, .1), metal(gold), 16, 8)
        for a in np.linspace(-1.5, 1.5, 11):
            q0 = np.array(top) + (s * .26 * math.cos(a), .24 * math.sin(a), -.02)
            c.tube("UpperTorso", [q0, q0 + (s * .06, 0, -.2)], [.026, .022], metal(gold), 5, share="tassel")

    c.on("hook")
    with c.rigid("LeftHand"):
        o, d, _, end, _ = c.limbs["LeftArm"]
        o, d = np.array(o), np.array(d)
        c.tube("LeftHand", [o + d * (end - .08), o + d * (end + .06), o + d * (end + .16)], [.17, .15, .1], leather("#5a3018", 2, .3, True), 14)
        p = o + d * (end + .14)
        pts = [p, p + d * .16] + [p + d * .3 + np.array((0, -.17, 0)) + np.array((0, math.cos(a) * .17, 0)) + d * math.sin(a) * .17
                                  for a in np.linspace(0, math.pi * 1.35, 10)]
        c.tube("LeftHand", pts, [.055] * 10 + [.045, .006], metal("#d9dde6"), 9, ao=False)
    c.on("body")

    c.on("eyepatch")
    p, _ = c.head_point(math.atan2(-.23, .56), 2.2)
    c.ball("Head", (p[0], p[1] - .005, p[2]), (.17, .06, .16), leather("#19161c", 4, .35), 18, 9, n=2.4)
    a = -math.atan2(.23, .56)
    strap = [c.head_point(az, 2.2 + .36 * math.sin((az - a) / 2) ** 2 * (1 if math.sin(az - a) > 0 else -.25), .025)[0]
             for az in np.linspace(a, a + TAU, 28, endpoint=False)]
    c.tube("Head", strap, .026, leather("#19161c", 5, .3), 6, closed=True)
    c.on("body")

    c.on("beard")
    hair = strand("#c4581f", "#f29b45", "#6a2408")
    r = np.random.default_rng(5)
    for hf, n, span, ln in ((-.5, 13, 1.75, .36), (-.7, 11, 1.4, .48), (-.86, 7, .9, .56)):
        for i in range(n):
            az = (i / (n - 1) * 2 - 1) * span
            p, nrm = c.head_point(az, 2.16 + .62 * hf, .02)
            c.clump(p, nrm * .35 + np.array((0, -.12, -1)), ln * r.uniform(.8, 1.2), .12, .35, .55, "beard", hair, up=nrm)
    for i in (-1, 0, 1):
        tip = np.array((i * .24, -.72, 1.2 + abs(i) * .12))
        c.ball("Head", tip, .05, metal("#e7b23c"), 8, 5, share="bead")
    c.on("body")
    moustache(c, 2.0, .42, .09, .085, "#b34c18", "#f29b45", 4, .08)
    locks(c, "hair", [(az, hf, (math.sin(az) * .55, -math.cos(az) * .55, -.8), .52 + .1 * (i % 2), .13)
                      for i, az in enumerate(np.linspace(1.3, TAU - 1.3, 15)) for hf in (.05, .4)], hair, "beard")

    c.on("tricorn")
    z = 2.16 + .62 * .6
    felt = "#211c2a"

    def outer(az):
        corner = math.cos(3 * az)
        k = 1 + .2 * corner
        return .95 * k, .9 * k, .04 + .5 * ((1 - corner) / 2) ** 1.3

    def hatp(q):
        col, h = weave(q, felt, .08, 3), (q.noise(.2, .2, 4, 2) - .5) * .02
        inner_face = q.u > .5
        t = q.Y / q.L
        m = ss(.2, .13, t)
        col = over(col, rgb(gold) * (.7 + .5 * np.abs(np.sin(q.X * 40)))[..., None], m)
        return col, h + m * .025 * ~inner_face
    brim(c, "tricorn", z, outer, (.5, .48), hatp, .055, 48)
    loft(c, "Head", [(z - .06, .64, .6), (z + .2, .6, .57), (z + .42, .52, .5), (z + .54, .34, .32), (z + .58, .06, .06)],
         mat(felt, lambda q, col, h: line(q, *decal(q, col, h, skull_art(), 0, z + .27, .44), q.P[..., 2] - z - .07, gold, .03),
             amount=.08), 32, scale=1.5)
    c.tube("Head", [(.42, -.25, z + .3), (.62, -.05, z + .68), (.74, .25, z + .92), (.72, .6, z + .9)], [.03, .17, .14, .01],
           streaks("#d92f3a", "#ff9a8a", 6), 9, flat=.18, up=(1, -.4, 0))
    c.on("body")
    return c


# ------------------------------------------------------------------ cowboy dusty
def star_art(fill="#8a5a12", bg=None):
    im, d = art()
    if bg:
        d.ellipse((20, 20, 680, 680), outline=bg, width=40)
    pts = [(350 + (290 if i % 2 == 0 else 125) * math.sin(i * math.pi / 5), 355 - (290 if i % 2 == 0 else 125) * math.cos(i * math.pi / 5))
           for i in range(10)]
    d.polygon(pts, fill=fill)
    return im


def cowboy_dusty(dressed):
    tone, blush = "#c98a62", "#a8503a"
    keys = [(-.4, .4, .28, .3, 2.6), (-.1, .42, .3, .32, 2.6), (.4, .39, .28, .3, 2.6), (.85, .5, .33, .34, 2.7), (1.2, .58, .33, .35, 2.7),
            (1.42, .45, .28, .31, 2.4), (1.56, .2, .19, .21, 2)]
    ak = [(-.15, .08, .09), (0, .16, .17), (.2, .155, .165), (.66, .12, .125), (1.28, .095, .1), (1.42, .095, .1)]
    lk = [(-.2, .2, .22), (.2, .2, .22), (.8, .14, .15), (1.62, .105, .115), (1.8, .105, .115)]
    c = build("cowboy-dusty", dressed, tone, blush, keys, .42, 1.56, ((.58, 0, 1.24), .2, .68, 1.28, .14), ak,
              ((.25, 0, -.2), .05, .82, 1.62, .14), lk)

    def draw(f):
        features(f, tone, "#6b8f3a", (.19, .0, .11, .11), "#5a3418", (.34, .34), (.03, 0), brows=((.33, .34, .34), (.33, .38, .34)), bw=.035)
        stubble(f, "#6e4530", -.14, .5)
        for i in range(9):
            f.ink("#8a4a2a", f.aa(np.hypot(f.x - (-.28 + .07 * i + .02 * (i % 2)), f.z + .09 + .025 * (i % 3)) - .008) * (abs(i - 4) > 1))
        f.mouth(.04, -.27, .3, .0, -.1, .45, .3, .055)
    c.head(2.14, .48, .46, .47, .57, draw, 2.6, 2.6, 1.0, neck=(1.42, .15))
    c.ears(2.12, .15)
    c.nose(2.08, (.1, .13, .14))
    if not dressed:
        c.nude(1.6, ak, 1.3, lk, 1.66, (.3, -2.2, .82, .4, .36), hand=.18)
        return c
    bare_hands(c, .18)

    def plaid(q):
        col, h = weave(q, "#b83a2c", .05, 3), drape(q, 14, .7, .4, .05, .022, seed=5)
        for period, off, wd, color, a in ((.24, 0, .05, "#5e1a16", .7), (.24, .12, .008, "#f2d9a8", .8)):
            for g in ((q.X + off) % period - period / 2, (q.P[..., 2] + off) % period - period / 2):
                col = over(col, color, q.aa(np.abs(g) - wd) * a)
        return col, h
    c.on("shirt")
    c.torso(.0, 1.54, .02, plaid, 14, 30)
    c.limb("Arm", -.15, 1.24, ak, lambda q: (lambda col, h: (col, h + stacks(q, q.L - .14, .08, .025, 4, .04, 3)))(*plaid(q)),
           off=.035, rings=16, segs=16, bump=1)
    for s in BOTH:
        c.limb("Arm", 1.14, 1.26, ak, mat("#e9d6b0", lambda q, col, h: stitched(q, col, h, q.Y - .06, "#8a5a2a")), off=.055, rings=4,
               segs=16, rim=(True, True), sides=(s,))
    buttons(c, [(0, z) for z in (.22, .46, .7, .94)], .032, "#f0e6d0")

    c.on("bottom")
    c.trousers(.0, [(-.2, .24, .27), (.3, .24, .26), (.82, .17, .18), (1.4, .14, .155), (1.62, .14, .155)], 1.5,
               jeans_hip("#33507c", "#8fadd0", "#d9a24a", None, seed=8), jeans_leg("#33507c", "#8fadd0", "#d9a24a", .5, seed=9, stack=.8),
               rings=18, segs=18)
    hide = leather("#8a5226", 11, .2)

    def chaps(q):
        col, h = hide(q)
        x, y, z = xyz(q)
        for edge in (.02, .48):
            col, h = stitched(q, col, h, (q.u - edge) * q.W, "#f0d9a0")
        col, h = line(q, col, h, (q.u - .25) * q.W, "#5a3014", .035, .012)
        col, h = stitched(q, col, h, (q.u - .25) * q.W, "#f0d9a0")
        for zz in (-.55, -.85, -1.15, -1.45):
            d = np.hypot((q.u - .25) * q.W, z - zz) - .045
            col = over(col, metal_ramp(q, "#d9dde6"), q.aa(d))
            h = h + q.aa(d) * .02
        inner = q.u > .5
        col = np.where(inner[..., None], weave(q, "#b9854e", .06), col)
        return col, h
    c.on("chaps")
    for s in BOTH:
        def chap(t, u, s=s):
            x = 1.56 - 1.46 * t
            r = np.interp(x, [.1, .5, .82, 1.2, 1.56], [.3, .27, .21, .25, .3])
            mid = TAU * .875 if s < 0 else TAU * .625
            return limb_point(c, "Leg", s, x, mid - 2.25 + 4.5 * u, r)
        part = "LeftUpperLeg" if s > 0 else "RightUpperLeg"
        for lo, hi, name in ((.82, 1.56, ("Left" if s > 0 else "Right") + "LowerLeg"), (.1, .82, part)):
            sheet(c, name, lambda t, u: chap((1.56 - (hi - (hi - lo) * t)) / 1.46, u), 9, 18, chaps, .03)
        outer = math.pi if s > 0 else TAU
        for i in range(24):
            x = .3 + i * .052
            r = np.interp(x, [.1, .5, .82, 1.2, 1.56], [.3, .27, .21, .25, .3])
            a = limb_point(c, "Leg", s, x, outer, r - .01)
            c.tube(part if x < .82 else part.replace("Upper", "Lower"), [a, a + np.array((s * .1, 0, -.19))], [.032, .014],
                   leather("#d9a564", 12), 4, share="chapfringe", flat=.5)

    boot(c, .3, -2.2, .86, .42, "#6e3a1c", "#2a160c", 1.3, [(1.3, .2, .22), (1.45, .17, .19), (1.66, .15, .17)], .46, .1,
         trim="#f0c46a")
    for s in BOTH:
        c.on("shoes")
        part = ("Left" if s > 0 else "Right") + "Foot"
        X, Y = c.foot_frame(s, .3, .14)
        o = np.array((.3 * s, .02, -2.2))
        ring = [o + X * .22 * math.sin(a) + Y * (.33 * math.cos(a)) + (0, 0, .24) for a in np.linspace(-1.7, 1.7, 11)]
        c.tube(part, ring, .03, metal("#cfd3dc"), 6, share="spurband")
        hub = o + Y * .42 + (0, 0, .22)  # further back than the toe reaches forward reads as facing backwards
        c.tube(part, [o + Y * .31 + (0, 0, .24), hub], .028, metal("#cfd3dc"), 6, share="spurneck")
        for i in range(8):
            a = TAU * i / 8
            c.tube(part, [hub, hub + Y * .1 * math.cos(a) + (0, 0, .1 * math.sin(a))], [.035, .003], metal("#e8c050"), 4, share="rowel")
    belt(c, -.02, "#3a1e0e", (star_art("#8a5a12", "#8a5a12"), "#f3bd35"), .09, .2, .14, 2.6)

    c.on("vest")

    def vgap(t):
        return float(np.interp(t, [0, .5, .85, 1], [.34, .42, .72, 1.0]))

    def vest_pos(t, s):
        z = .3 + 1.2 * t
        return around(c, z, vgap(t) + (TAU - 2 * vgap(t)) * s, .11)

    def vest(q):
        col, h = leather("#a86a32", 14, .15)(q)
        x, y, z = xyz(q)
        for edge in (.012, .488):
            col, h = stitched(q, col, h, (q.u - edge) * q.W, "#fbe3ac")
        col, h = line(q, col, h, z - .38, "#5a3014", .025)
        col, h = stitched(q, col, h, z - 1.18 + .12 * np.abs(np.sin(x * 9)) * (y > 0), "#fbe3ac")
        col, h = decal(q, col, h, star_art("#f0c33c"), .33, 1.05, .22, lift=.02)
        col, h = decal(q, col, h, star_art("#5a3014"), 0, .86, .44, back=True)
        col = np.where((q.u > .5)[..., None], weave(q, "#d8b47c", .08), col)
        return col, h
    sheet(c, "UpperTorso", vest_pos, 14, 34, vest, .045, scale=1.2)
    for i in range(46):
        s = (i + .5) / 46
        p = vest_pos(0, s)
        out = unit(np.array((p[0], p[1], 0)))
        c.tube("UpperTorso", [p + out * -.01 + (0, 0, .03), p + out * .05 + (0, 0, -.2 - .04 * (i % 2))], [.02, .009],
               leather("#c08a4e", 12), 4, share="vestfringe")

    c.on("bandana")

    def bandana_pos(t, s):
        az = (2 * s - 1) * 1.5
        low = 1.54 - .5 * max(0, 1 - abs(2 * s - 1)) ** 1.3
        z = low + (1.6 - low) * t
        p = around(c, min(z, 1.5), az, .14 + .025 * math.sin(s * 26) * (1 - t))
        p[2] = z
        if z > 1.42:
            p[:2] = p[:2] * (1 - (z - 1.42) * 1.2)
            p[1] -= (z - 1.42) * .5
        return p

    def paisley(q, col, h):
        a, b = (q.X % .16) - .08, (q.Y % .16) - .08
        col = over(col, "#ffffff", q.aa(np.abs(np.hypot(a, b) - .035) - .008))
        col = over(col, "#1b1420", q.aa(np.hypot(a, b) - .012))
        col, h = stitched(q, col, h, q.P[..., 2] - 1.55, "#ffd9a0")
        return col, h
    sheet(c, "UpperTorso", bandana_pos, 9, 23, mat("#2a63b8", paisley, folds=12, seed=3), .045, scale=1.3)
    c.tube("UpperTorso", [(.34 * math.sin(a), .03 - .3 * math.cos(a), 1.57) for a in np.linspace(0, TAU, 18, endpoint=False)], .09,
           mat("#2a63b8", paisley, folds=12), 8, closed=True, bump=1)

    c.on("body")
    locks(c, "hair", [(az, hf, (math.sin(az) * .4, -math.cos(az) * .4, -.8), .46, .11)
                      for hf in (.12, .42) for az in np.linspace(1.35, TAU - 1.35, 13)]
          + [(az, .62, (math.sin(az) * .2 + .4, -math.cos(az) * .3 - .2, -.45), .34, .09) for az in (-.55, -.2, .15)],
          strand("#7a4a22", "#c08a48", "#32180a"), "hair")

    c.on("hat")
    z = 2.14 + .57 * .62
    tan = "#c9924f"

    def outer(az):
        side = math.sin(az) ** 2
        return 1.12 - .14 * side, 1.02, .42 * side ** 2.2 - .1 * math.cos(az) ** 4

    def straw(q):
        col, h = leather(tan, 17, .12)(q)
        t = q.Y / q.L
        col, h = line(q, col, h, (t - .06) * q.L, "#6a3f1c", .03)
        col, h = stitched(q, col, h, (t - .18) * q.L, "#f6dfae")
        return col, h
    brim(c, "hat", z, outer, (.46, .45), straw, .05, 44)

    def crown(q):
        col, h = leather(tan, 18, .15)(q)
        x, y, zz = xyz(q)
        m = q.aa(np.abs(zz - z - .11) - .075)
        col = over(col, weave(q, "#4a2410", .1), m)
        h = h + m * .02
        for a in np.linspace(-math.pi, math.pi, 13):
            d = np.hypot((np.arctan2(x, -y) - a) * .5, zz - z - .11) - .034
            col = over(col, metal_ramp(q, "#d9dde6"), q.aa(d))
            h = h + q.aa(d) * .015
        h = h - .09 * np.exp(-(x / .1) ** 2) * ss(z + .4, z + .62, zz)
        return col, h
    loft(c, "Head", [(z - .06, .55, .54), (z + .2, .5, .5), (z + .44, .47, .47), (z + .6, .42, .43), (z + .66, .26, .3), (z + .68, .04, .05)],
         crown, 34, bump=1.4, scale=1.3)
    c.tube("Head", [(.1, -.46, 1.87), (.22, -.56, 1.82), (.4, -.64, 1.84), (.52, -.68, 1.89)], [.014, .016, .014, .01],
           mat("#d9b44a"), 6)
    c.ball("Head", (.53, -.68, 1.91), (.035, .035, .07), mat("#e8c964"), 8, 6)
    c.on("body")
    return c


# ------------------------------------------------------------------ blaze brooks
def badge_art():
    im, d = art()
    d.polygon([(350, 20), (640, 130), (590, 500), (350, 680), (110, 500), (60, 130)], fill="#f4c63d")
    d.polygon([(350, 80), (585, 170), (545, 475), (350, 620), (155, 475), (115, 170)], fill="#b21f22")
    f = font(330)
    d.text((350, 330), "7", font=f, fill="#fff6d8", anchor="mm")
    return im


def hiviz(q, col, h, d, w=.085):
    """Turnout trim: lime borders around a silver retroreflective core."""
    m = q.aa(np.abs(d) - w)
    col = over(col, "#d7f531", m)
    core = q.aa(np.abs(d) - w * .42)
    sparkle = (.82 + .3 * q.noise(.018, .018, 3))[..., None]
    col = over(col, rgb("#dfe6ee") * sparkle, core)
    col, h = stitched(q, col, h, np.abs(d) - w + .018, "#6f7f1c")
    return col, h + m * .018


def blaze_brooks(dressed):
    tone, blush = "#a8694a", "#8a3428"
    keys = [(-.45, .54, .38, .42, 2.5), (-.1, .54, .38, .42, 2.5), (.35, .46, .33, .35, 2.5), (.85, .56, .4, .39, 2.6),
            (1.18, .62, .37, .39, 2.7), (1.4, .5, .31, .34, 2.4), (1.54, .22, .2, .23, 2)]
    ak = [(-.15, .09, .1), (0, .18, .19), (.3, .165, .175), (.58, .135, .14), (1.08, .1, .105), (1.24, .1, .105)]
    c = build("blaze-brooks", dressed, tone, blush, keys, .38, 1.54, ((.66, 0, 1.2), .24, .57, 1.08, .15), ak,
              ((.3, 0, -.28), .04, .62, 1.22, .14), MAN_LK)

    def draw(f):
        features(f, tone, "#8a4a18", (.23, .0, .13, .15), "#241008", (.16, .16), (.01, 0), lash=.028, wing=.06,
                 brows=((.37, .42, .37), (.35, .38, .34)), bw=.034)
        for x, z, rx, rz, a in ((.36, -.17, .14, .08, .85), (-.3, .34, .12, .06, .7), (-.42, -.28, .1, .1, .6), (.05, -.06, .045, .035, .75)):
            m = np.exp(-(((f.x - x) / rx) ** 2 + ((f.z - z) / rz) ** 2) ** 2)
            f.ink("#2c2628", m * a * (.45 + .75 * f.c.noise(.03, .03, 9, 2)))
        for i in range(3):
            f.stroke_poly([(.27 + .05 * i, -.12), (.36 + .05 * i, -.2)], [.003, .012, .003], "#2c2628")
        f.mouth(.02, -.28, .34, .0, -.15, .36, .5, .05, lip="#b4564c")
    c.head(2.1, .57, .54, .54, .6, draw, 2.35, 2.4, .96, neck=(1.4, .17))
    c.ears(2.06, .14)
    c.nose(2.03, (.09, .09, .09))
    if not dressed:
        c.nude(1.58, ak, 1.12, MAN_LK, 1.24, (.32, -1.88, .8, .44, .34), hand=.17, unitard=True)
        return c
    bare_hands(c, .2, leather("#8a5a30", 21, .08))
    base = "#b98e52"

    def cargo(q):
        col, h = weave(q, base, .08, 5), drape(q, 20, .6, .5, .065, .03, seed=7)
        col = col * (1 - .28 * np.clip(q.noise(.4, .4, 33, 3) - .45, 0, 1) * 3)[..., None]
        return col, h

    def pants_leg(q):
        col, h = cargo(q)
        col, h = hiviz(q, col, h, q.P[..., 2] + 1.3, .09)
        d = np.maximum(np.abs(q.X - (q.side * q.W * .22)) - .15, np.abs(q.Y - q.L * .4) - .17)
        h = h + ss(.012, -.012, d) * .03
        col, h = stitched(q, col, h, d + .025, "#6a4a22")
        d = np.maximum(np.abs(q.X) - .15, np.abs(q.P[..., 2] + .92) - .14) - .03
        col = over(col, rgb("#4a3a2c") * (.8 + .4 * q.noise(.03, .03, 4))[..., None], q.aa(d))
        col, h = stitched(q, col, h + q.aa(d) * .02, d + .02, "#c9a36a")
        return col, h
    c.trousers(.02, [(-.2, .3, .34), (.2, .29, .33), (.66, .22, .24), (1.1, .23, .25), (1.3, .22, .24)], 1.2, cargo, pants_leg,
               rings=18, segs=20)
    boot(c, .33, -1.88, .86, .52, "#1f1d22", "#0e0d10", 1.08, [(1.08, .25, .27), (1.26, .21, .23)], .44, .12, "#e8c32c",
         trim="#e8c32c")

    c.on("coat")

    def coat(q):
        col, h = cargo(q)
        x, y, z = xyz(q)
        col, h = hiviz(q, col, h, z + .2, .085)
        col, h = hiviz(q, col, h, z - .77, .08)
        front = q.N[..., 1] < 0
        flap = np.where(front, np.abs(x - .03) - .09, 9)
        h = h + ss(.012, -.012, flap) * .025
        col, h = stitched(q, col, h, flap + .02, "#6a4a22")
        for zz in (.05, .38, 1.05):
            d = np.maximum(np.abs(x - .03) - .1, np.abs(z - zz) - .055) + ~front
            col = over(col, metal_ramp(q, "#3c3b44"), q.aa(d))
            col = over(col, "#c9ccd4", q.aa(np.maximum(np.abs(x - .03) - .05, np.abs(z - zz) - .015) + ~front))
            h = h + q.aa(d) * .025
        col, h = decal(q, col, h, words(["BROOKS"], "#f4ff6a", "#2a1c10"), 0, .1, .78, back=True)
        d = np.maximum(np.abs(x - .34) - .14, np.abs(z - 1.08) - .11) + ~front
        h = h + ss(.012, -.012, d) * .025
        col, h = stitched(q, col, h, d + .022, "#6a4a22")
        return col, h
    c.torso(-.42, 1.5, .09, coat, 18, 36, flare=lambda t: .06 * (1 - t) ** 3)
    for s in BOTH:
        def sleeve_p(q):
            col, h = cargo(q)
            col, h = hiviz(q, col, h, q.Y - q.L + .2, .08)
            return col, h + stacks(q, q.L * .7, .07, .03, 4, .05, 4)
        c.limb("Arm", -.16, 1.1, ak, sleeve_p, off=.075, rings=18, segs=18, sides=(s,), bump=1.1, rim=(False, True))
        c.on("gloves")
        c.limb("Arm", 1.0, 1.16, [(1.0, .15, .16), (1.16, .14, .15)], leather("#3a2a1a", 23, .2, True), rings=4, segs=16, rim=(True, True),
               sides=(s,))
        c.on("coat")
    collar = lambda t, s: around(c, 1.4 + .28 * t, .55 + (TAU - 1.1) * s, -.02 + .04 * t)  # noqa: E731

    def collar_pos(t, s):
        a = -math.pi / 2 + .6 + (TAU - 1.2) * s
        r = .34 + .09 * t
        return (r * 1.12 * math.cos(a), r * math.sin(a) + .02, 1.42 + .24 * t - .06 * (1 - math.sin(a)) * t)
    sheet(c, "UpperTorso", collar_pos, 6, 26, mat("#5a3b24", lambda q, col, h: stitched(q, col, h, q.Y - q.L + .05), folds=8), .06)

    c.on("tank")
    strap = leather("#232028", 25, .15, True)
    for s in BOTH:
        pts = []
        for z, y_back in ((.45, True), (.9, True), (1.3, True)):
            p = c.front(s * .34, z)
            pts.append((p[0], p[1] - .05, z))
        pts = [(s * .42, .46, .5), (s * .42, -.02, .28)] + pts + [(s * .36, -.14, 1.56), (s * .3, .3, 1.55), (s * .24, .56, 1.3)]
        pts = [pts[1]] + pts[2:]
        c.tube("UpperTorso", pts, .075, strap, 8, flat=.35, up=(0, -1, 0))
        p = c.front(s * .34, 1.02)
        c.ball("UpperTorso", (p[0], p[1] - .09, 1.02), (.09, .045, .07), metal("#d9dde6"), 10, 6, n=3, share="clip")

    def tank(q):
        q.gloss = .5
        z = q.P[..., 2]
        col = weave(q, "#f2b51d", .02)
        col, h = line(q, col, q.zero.copy(), z - .55, "#3c3b44", .06, .025)
        col, h = line(q, col, h, z - 1.25, "#3c3b44", .06, .025)
        col, h = decal(q, col, h, words(["AIR"], "#1d1a20"), 0, .9, .4, back=True)
        col = over(col, "#ffffff", np.clip(q.noise(.02, .08, 5) - .72, 0, 1) * 2)
        return col, h
    loft(c, "UpperTorso", [(.2, .06, .06), (.24, .24, .2), (.34, .3, .25), (1.38, .3, .25), (1.52, .23, .19), (1.6, .09, .08)], tank, 24,
         cy=.69, scale=1.4)
    c.tube("UpperTorso", [(0, .69, 1.58), (0, .69, 1.74)], [.09, .075], metal("#cfd3dc"), 10)
    c.tube("UpperTorso", [(.12, .69, 1.72), (-.12, .69, 1.72)], [.05, .05], metal("#c9302f"), 8)
    c.tube("UpperTorso", [(0, .69, 1.68), (-.4, .62, 1.78), (-.62, .2, 1.45), (-.52, -.3, 1.1), (-.34, -.52, .8)], .055,
           mat("#26232b", lambda q, col, h: (col, h + np.sin(q.Y * 90) * .012), gloss=.3), 8, bump=1)
    c.ball("UpperTorso", (-.34, -.54, .74), (.12, .09, .11), metal("#cfd3dc"), 14, 8)

    c.on("body")
    hair = strand("#2a140c", "#7a4024", "#100604")
    locks(c, "hair", [(az, hf, (math.sin(az) * .35, -math.cos(az) * .35, -.8), .5, .13)
                      for hf in (.2, .5) for az in np.linspace(1.3, TAU - 1.3, 12)]
          + [(az, .68, (w, -.55, -.5), .42, .11) for az, w in ((-.6, -.6), (-.25, -.35), (.45, .7), (.75, .6))], hair, "hair")
    c.on("hair")
    for i, dx in enumerate((-.14, 0, .14, -.07, .07)):
        c.clump((dx, .6, 1.95 + .04 * (i > 2)), (dx * .8, .6, -.6), .95, .18, 1.0, .5, "hair", hair)
    c.tube("Head", [(0, .56, 1.98), (0, .66, 1.93)], .14, plain("#d92f3a", .2), 10)

    c.on("helmet")
    z = 2.1 + .6 * .52
    red = "#c4222a"

    def shell(q):
        q.gloss = .6
        col = weave(q, red, .02)
        x, y, zz = xyz(q)
        col = over(col, "#201418", np.clip((q.noise(.3, .2, 44, 3) - .58) * 4, 0, 1) * .55)
        col = over(col, "#ffd9d0", np.clip(q.noise(.012, .09, 8) - .78, 0, 1) * 3)
        col, h = line(q, col, q.zero.copy(), zz - z - .08, "#d7f531", .035, .012)
        return col, h

    def outer(az):
        back = (1 - math.cos(az)) / 2
        return .78 + .03 * back, .72 + .42 * back, -.05 - .2 * back ** 2
    brim(c, "helmet", z, outer, (.55, .53), shell, .06, 36)
    loft(c, "Head", [(z - .08, .66, .65), (z + .16, .66, .66), (z + .38, .58, .59), (z + .54, .42, .44), (z + .63, .2, .22), (z + .65, .03, .03)],
         shell, 30, cy=.02, scale=1.2)
    for a in (0, -.75, .75):
        pts = [(math.sin(a) * r, -math.cos(a) * r * (1 if k else .9), z + h) for r, h, k in ((.66, .14, 1), (.57, .42, 1), (.4, .58, 1), (.03, .67, 1))]
        pts += [(-math.sin(a) * r, math.cos(a) * r, z + h) for r, h in ((.4, .57), (.6, .38), (.69, .1))]
        c.tube("Head", pts, .045, shell, 7)
    badge = badge_art()
    face = mat("#f4c63d", lambda q, col, h: decal(q, col, h, badge, 0, z + .25, .5, lift=.02), gloss=.4)

    def plate(t, s):
        hw = np.interp(t, [0, .25, .7, 1], [.03, .2, .25, .17])
        zz = z - .0 + .52 * t
        return (hw * (2 * s - 1), np.interp(t, [0, .3, .7, 1], [-.74, -.73, -.68, -.6]) + .06 * (2 * s - 1) ** 2, zz)
    sheet(c, "Head", plate, 9, 11, face, .06, scale=2.2)
    c.on("body")
    return c


# ------------------------------------------------------------------ boba bella
def cute_face_art():
    im, d = art()
    for x in (200, 500):
        d.ellipse((x - 62, 210, x + 62, 350), fill="#3a1f18")
        d.ellipse((x - 30, 228, x + 8, 272), fill="#ffffff")
    for x in (110, 590):
        d.ellipse((x - 70, 350, x + 70, 420), fill="#ff8f9c")
    d.chord((285, 290, 415, 440), 0, 180, fill="#3a1f18")
    return im


def pearl(q):
    q.gloss = .65
    col = weave(q, "#32160f", .06)
    col = over(col, "#8a4a2a", ss(.6, .1, q.v) * .6)
    return col, q.zero


def boba_bella(dressed):
    tone, blush = "#f7c9a8", "#f06f86"
    keys = [(-.45, .46, .34, .4, 2.4), (-.15, .48, .35, .41, 2.4), (.25, .36, .28, .29, 2.3), (.7, .44, .34, .31, 2.4), (.95, .46, .32, .32, 2.5),
            (1.14, .34, .24, .27, 2.3), (1.26, .16, .16, .17, 2)]
    ak = [(-.14, .06, .07), (0, .125, .13), (.5, .1, .105), (.95, .08, .085), (1.08, .08, .085)]
    lk = [(-.2, .22, .25), (.1, .23, .27), (.62, .15, .16), (1.22, .11, .12), (1.4, .11, .12)]
    c = build("boba-bella", dressed, tone, blush, keys, .25, 1.26, ((.47, 0, 1.0), .34, .5, .95, .13), ak,
              ((.24, 0, -.25), .03, .62, 1.22, .13), lk, 230)

    def draw(f):
        features(f, tone, "#9a5a2a", (.25, -.04, .16, .2), None, (.08, .08), (0, .004), "#ff6f86", lash=.028, wing=.08)
        for s in BOTH:
            f.stroke([(s * .12, .25), (s * .26, .31), (s * .4, .25)], [.012, .018, .004], "#7a3f28")
            for i in range(3):
                f.ink("#ffffff", f.aa(np.hypot(f.x - s * (.35 + .045 * i), f.z + .27 - .012 * i) - .011) * .9)
        f.mouth(.0, -.31, .2, .01, -.12, .24, .8, 0, lip="#f7909f")
    c.head(1.95, .62, .58, .58, .66, draw, 2.35, 2.4, .95, neck=(1.12, .14))
    c.ears(1.86, .13)
    c.nose(1.82, (.055, .055, .05))
    if not dressed:
        c.nude(1.3, ak, 1.08, lk, 1.4, (.27, -1.76, .7, .34, .3), hand=.15, unitard=True)
        return c
    bare_hands(c, .15)
    arm_skin(c, .25, 1.02)

    def leggings(q):
        col, h = knit("#ffd9c2", 2)(q)
        z = q.P[..., 2]
        col = over(col, "#7a3f2a", q.aa(np.abs((z % .26) - .13) - .06))
        return col, h * .5
    c.on("bottom")
    c.trousers(.1, [(-.2, .24, .28), (.1, .25, .29), (.62, .17, .18), (1.22, .13, .14)], 1.22, leggings, leggings, off=.015, rings=16,
               segs=16, rim=(False, False))
    boot(c, .28, -1.76, .76, .46, "#ff8fb1", "#fff4ea", 1.02, [(1.02, .19, .2), (1.24, .17, .18)], .42, .14, "#8a4a2a",
         trim="#fff4ea")
    for s in BOTH:
        c.on("shoes")
        c.limb("Leg", .98, 1.08, [(.98, .2, .21), (1.08, .2, .21)], knit("#fff4ea", 4), rings=4, segs=18, rim=(True, True), sides=(s,))
        rounds(c, ("Left" if s > 0 else "Right") + "Foot", [(s * .3, -.42, -1.4), (s * .38, -.4, -1.44), (s * .22, -.4, -1.44)], .05,
               pearl, "toepearl")

    skirt = [(-.66, .8, .74, .76, 2.1), (-.45, .7, .62, .66, 2.1), (-.1, .55, .43, .47, 2.3), (.24, .42, .34, .36, 2.3)]
    c.on("skirt")

    def tapioca(q):
        col, h = weave(q, "#d99a62", .05, 3), np.abs(np.sin(q.u * math.pi * 14)) ** .5 * .03 * (1 - q.v)
        col = col * (.86 + .28 * np.abs(np.sin(q.u * math.pi * 14)))[..., None]
        z = q.P[..., 2]
        for row in range(5):
            zz = -.6 + .17 * row
            n = 26
            k = (q.u * n + .5 * (row % 2)) % 1 - .5
            d = np.hypot(k * q.C / n, z - zz) - (.078 - .011 * row)
            m = q.aa(d)
            col = over(col, "#3a1a10", m)
            col = over(col, "#c9875a", q.aa(np.hypot(k * q.C / n + .025, z - zz - .025) - .016) * m)
            h = h * (1 - m) + m * (.028 + .02 * np.clip(-d * 20, 0, 1))
        col, h = line(q, col, h, z - .17, "#fff4ea", .04, .014)
        col, h = line(q, col, h, z + .645, "#fff4ea", .025, .014)
        return col, h
    c.torso(-.66, .24, .02, tapioca, 12, 48, keys=skirt)
    belt(c, .17, "#ff6f91", None, .06, width=.09)

    c.on("cup-top")
    face = cute_face_art()

    def cup(q):
        x, y, z = xyz(q)
        q.gloss = .3
        t = np.clip((z - .3) / .96, 0, 1)
        col = q.flat("#c88a56") * (1 - t[..., None]) + rgb("#f6d9b4") * t[..., None]
        swirl = np.sin(x * 9 + z * 13 + q.noise(.25, .25, 4, 2) * 7)
        col = over(col, "#fbeacb", ss(.55, 1, swirl) * ss(.45, .9, z) * .75)
        h = drape(q, 8, 1.3, .5, .07, .016, seed=3)
        for row, (zz, r) in enumerate(((.39, .058), (.5, .048))):
            k = (q.u * 22 + .5 * row) % 1 - .5
            d = np.hypot(k * q.C / 22, z - zz) - r
            col = over(col, "#3a1a10", q.aa(d))
            col = over(col, "#d99a72", q.aa(np.hypot(k * q.C / 22 + .018, z - zz - .018) - .012))
            h = h + q.aa(d) * .025
        col, h = decal(q, col, h, face, 0, .78, .48)
        col = over(col, "#ffffff", ((np.abs(x + .3 - .1 * z) < .03) & (q.N[..., 1] < 0) & (z > .55)) * .55)
        for zz in (1.14, .31):
            col, h = line(q, col, h, z - zz, "#fff4ea", .035, .02)
        return col, h
    c.torso(.29, 1.18, .085, cup, 12, 36, flare=lambda t: .1 * t - .03)
    pink = knit("#ff8fb1", 6)
    for s in BOTH:
        c.limb("Arm", -.13, .3, [(-.13, .08, .09), (.02, .2, .21), (.18, .2, .21), (.3, .12, .13)], mat("#fff4ea", lambda q, col, h: (
            over(col, "#ff8fb1", q.aa(np.abs((q.Y % .12) - .06) - .025)), h), folds=8), off=.02, rings=9, segs=16, sides=(s,), bump=1)
        c.limb("Arm", .74, .96, [(.74, .14, .15), (.96, .12, .13)], pink, rings=6, segs=16, rim=(True, True), sides=(s,))
    c.tube("UpperTorso", [(.22 * math.sin(a), .02 - .2 * math.cos(a), 1.21) for a in np.linspace(0, TAU, 16, endpoint=False)], .055, pink, 8,
           closed=True)

    c.on("backpack")
    bub = mat("#ffb3c9", lambda q, col, h: (over(col, "#ffffff", np.clip(q.noise(.14, .14, 6) - .6, 0, 1) * 2), h), gloss=.8)

    def pack(q):
        q.gloss = .8
        x, y, z = xyz(q)
        col = weave(q, "#bfe9f5", .02)
        col = over(col, "#e2b184", q.aa(z - .72 - .025 * np.sin(x * 16)))
        for row in range(4):
            for i in range(-4, 5):
                px, pz = (i + .5 * (row % 2)) * .115, .33 + .1 * row
                d = np.hypot(x - px, z - pz) - .052
                col = over(col, "#3a1a10", q.aa(d) * (y > .55))
                col = over(col, "#c98a68", q.aa(np.hypot(x - px - .016, z - pz - .018) - .012) * (y > .55))
        col = over(col, "#ffffff", ((np.abs(x - .25 + .15 * z) < .025) & (z > .55)) * .8)
        return col, q.zero
    c.ball("UpperTorso", (0, .63, .7), (.44, .3, .46), pack, 24, 14, n=2.2, scale=1.7)
    for p, r in (((.46, .6, 1.02), .15), ((-.48, .62, .52), .18), ((-.42, .6, 1.1), .11), ((.44, .66, .34), .11), ((.6, .58, .76), .08),
                 ((-.63, .6, .82), .075)):
        c.ball("UpperTorso", p, r, bub, 14, 9, share="bubble")
    for s in BOTH:
        pts = []
        for z in (.62, .86, 1.08):
            p = c.front(s * .35, z)
            pts.append((p[0], p[1] - .035, z))
        pts += [(s * .32, -.14, 1.27), (s * .3, .2, 1.27), (s * .28, .44, 1.0)]
        c.tube("UpperTorso", pts, .06, leather("#ff6f91", 4, .3, True), 8, flat=.35, up=(0, -1, 0))

    c.on("body")
    shades = ("#6e3822", "#c98457", "#321308")
    hair = strand(*shades)
    messy_hair(c, *shades, 52, .4, .15, 4, True, .04, -.3, 1.6, .25)
    locks(c, "hair", [(az, hf, (.2 * math.sin(az), -.2 * math.cos(az), -1), .5, .17)
                      for az in np.linspace(2.3, TAU - 2.3, 8) for hf in (-.1, .25)], hair, "hair")
    c.on("hair-buns")
    for s in BOTH:
        p = np.array((s * .84, .06, 1.58))
        c.ball("Head", p, .28, hair, 16, 11, share="bun")
        c.tube("Head", [p + (-s * .14, .2 * math.cos(a), .2 * math.sin(a)) for a in np.linspace(0, TAU, 12, endpoint=False)], .06,
               plain("#ff6f91", .3), 7, closed=True, share="tie")
        for i in range(5):
            a = TAU * i / 5
            c.clump(p + np.array((s * .06, .14 * math.cos(a), -.18)), (s * .25, math.cos(a) * .3, -1), .5, .11, .8, .5, "hair", hair)
        c.ball("Head", p + np.array((s * .17, -.2, .08)), .12, pearl, 12, 8, share="hairpearl")

    c.on("cup-lid")
    z = 1.95 + .66 * .66

    def lid(q):
        q.gloss = .8
        x, y, zz = xyz(q)
        col = weave(q, "#fff6ee", .015)
        col = over(col, "#ffc4d6", ss(z + .2, z + .55, zz) * .65)
        col, h = line(q, col, q.zero.copy(), zz - z - .21, "#ff8fb1", .022, .016)
        col = over(col, "#ffffff", (np.abs(np.arctan2(x, -y) + .7 + (zz - z) * .5) < .09) * (zz > z + .18) * .8)
        return col, h
    loft(c, "Head", [(z - .03, .74, .72), (z + .02, .81, .79), (z + .1, .81, .79), (z + .13, .74, .72), (z + .2, .72, .7),
                     (z + .36, .64, .62), (z + .49, .49, .47), (z + .56, .28, .27), (z + .58, .06, .06)], lid, 40, scale=1.3)
    c.tube("Head", [(.81 * math.cos(a), .79 * math.sin(a), z + .06) for a in np.linspace(0, TAU, 36, endpoint=False)], .04,
           plain("#ff8fb1", .6), 7, closed=True)

    def straw(q):
        q.gloss = .6
        col = weave(q, "#ff5f8f", .02)
        col = over(col, "#ffffff", ((q.v * q.L + q.u * .16) % .24 < .09) * 1.0)
        col = over(col, "#7a1f3a", (q.v > .985) * 1.0)
        return col, q.zero
    c.tube("Head", [(.14, .04, z + .45), (.27, .02, z + .95), (.4, 0, z + 1.4), (.44, -.01, z + 1.52)], .13, straw, 16, scale=1.6)
    for p, r in (((-.62, -.3, z + .5), .09), ((-.44, -.46, z + .34), .06), ((-.74, -.1, z + .7), .055)):
        c.ball("Head", p, r, bub, 10, 7, share="bubble")
    c.on("body")
    return c


# ------------------------------------------------------------------ captain mullet
def emblem_art():
    im, d = art()
    d.polygon([(30, 130), (350, 20), (670, 130), (590, 500), (350, 690), (110, 500)], fill="#ffd23c")
    d.polygon([(85, 170), (350, 80), (615, 170), (545, 470), (350, 620), (155, 470)], fill="#d7262f")
    pts = [(350 + (235 if i % 2 == 0 else 100) * math.sin(i * math.pi / 5), 325 - (235 if i % 2 == 0 else 100) * math.cos(i * math.pi / 5))
           for i in range(10)]
    d.polygon(pts, fill="#fff3c4")
    for s in (-1, 1):
        x = lambda v: 350 + s * v  # noqa: E731
        d.polygon([(x(0), 345), (x(60), 320), (x(130), 345), (x(190), 320), (x(215), 285), (x(225), 370), (x(150), 420), (x(70), 410),
                   (x(0), 385)], fill="#3a2010")
    return im


def captain_mullet(dressed):
    tone, blush = "#efb28c", "#d4584a"
    keys = [(-.45, .5, .38, .4, 2.5), (-.15, .58, .58, .44, 2.4), (.2, .72, 1.08, .46, 2.1), (.5, .7, 1.0, .44, 2.2), (.82, .68, .56, .44, 2.5),
            (1.15, .82, .48, .48, 2.7), (1.42, .66, .38, .42, 2.4), (1.6, .3, .27, .3, 2)]
    ak = [(-.18, .11, .12), (0, .25, .26), (.3, .22, .23), (.6, .15, .16), (.85, .16, .17), (1.12, .11, .12), (1.28, .11, .12)]
    lk = [(-.2, .26, .29), (.2, .25, .28), (.64, .15, .16), (.95, .15, .165), (1.34, .1, .11), (1.5, .1, .11)]
    c = build("captain-mullet", dressed, tone, blush, keys, .35, 1.6, ((.9, 0, 1.2), .24, .6, 1.14, .16), ak,
              ((.31, 0, -.28), .05, .66, 1.3, .14), lk)

    def draw(f):
        features(f, tone, "#4a7fc0", (.22, .03, .12, .12), "#8a5a22", (.38, .38), (.0, -.01), brows=((.3, .4, .42), (.3, .4, .42)), bw=.055)
        for s in BOTH:
            f.stroke([(s * .12, -.1), (s * .22, -.14), (s * .34, -.11)], [.003, .012, .003], "#a5685a")
        stubble(f, "#8a5a48", -.2, .55)
        f.mouth(.04, -.32, .3, .01, -.12, .42, .35, .08)
    c.head(2.2, .55, .53, .53, .61, draw, 2.6, 2.6, 1.18, neck=(1.5, .27))
    c.ears(2.18, .15)
    c.nose(2.16, (.13, .13, .12), amount=1.2)
    if not dressed:
        c.nude(1.64, ak, 1.16, lk, 1.36, (.34, -1.94, .82, .44, .34), hand=.2)
        return c
    bare_hands(c, .21, leather("#d7262f", 31, .4, True))
    suit, red, gold = "#1f9fb0", "#d7262f", "#ffd23c"
    emblem = emblem_art()

    def span(q):
        q.gloss = .4
        col = weave(q, suit, .025, 2)
        h = drape(q, 10, .3, .45, .045, .015, seed=4)
        return col, h

    def body(q):
        col, h = span(q)
        x, y, z = xyz(q)
        front = q.N[..., 1] < 0
        h = h + (stacks(q, q.L * .32, .06, .018, 3, .04, 6))
        col, h = decal(q, col, h, emblem, 0, 1.0, .66, lift=.02)
        side = np.abs(x) - (.34 + .3 * np.clip((z - .1) / 1.3, 0, 1))
        col, h = line(q, col, h, np.where(front, side - .1, 9), gold, .035, .008)
        d = np.hypot(x - .02, z - .27)
        col = over(col, rgb(suit) * .45, q.aa(d - .04) * front)
        h = h - ss(.09, 0, d) * front * .05
        stain = np.hypot(x + .24, (z - .55) * 1.2) - .1 + (q.noise(.05, .05, 21, 2) - .5) * .12
        col = over(col, "#6a4a20", q.aa(stain) * front * .6)
        for s in BOTH:
            d = np.abs(np.hypot(x - s * .3, z - 1.2) - .34) - .006
            col = over(col, rgb(suit) * .65, q.aa(d) * front * (z < 1.05) * .5)
        col, h = decal(q, col, h, words(["STILL", "GOT IT"], gold, "#123a44"), 0, .35, .7, back=True)
        return col, h
    c.on("suit")
    c.torso(-.2, 1.56, .02, body, 26, 40)
    for s in BOTH:
        c.limb("Arm", -.18, 1.14, ak, lambda q: line(q, *span(q), q.X - q.side * q.W * .25, gold, .03), off=.012, rings=18, segs=18,
               sides=(s,))
        c.limb("Arm", .84, 1.14, [(.84, .2, .21), (.9, .185, .195), (1.14, .13, .14)], leather(red, 32, .4, True), rings=7, segs=18,
               rim=(True, True), sides=(s,))

    def briefs(q):
        q.gloss = .35
        col = weave(q, red, .03)
        h = drape(q, 8, .2, .5, .04, .012, seed=5)
        col, h = stitched(q, col, h, q.Y - q.L + .08, gold)
        return col, h
    c.trousers(-.04, [(-.2, .27, .3), (.2, .26, .29), (.66, .175, .19), (1.1, .17, .185), (1.32, .13, .14)], 1.2,
               mat(suit, gloss=.4), span, rings=14, segs=18, off=.012, rim=(False, False))
    c.on("boxers")
    c.torso(-.34, -.02, .055, briefs, 7, 34, keys=[(-.34, .42, .3, .34, 2.6), (-.15, .6, .6, .45, 2.4), (.2, .72, 1.08, .46, 2.1)],
            rim=(True, True))
    belt(c, -.08, "#e8a81c", (emblem, "#f3bd35"), .09, .17, .15)
    boot(c, .34, -1.94, .86, .48, red, "#7a1218", .78, [(.78, .22, .23), (.95, .2, .215), (1.14, .17, .185), (1.34, .15, .165)], .46, .1,
         trim=gold, gloss=.5)
    for s in BOTH:
        c.on("shoes")
        c.limb("Leg", .74, .88, [(.74, .26, .27), (.88, .2, .21)], leather(gold, 33, .4, True), rings=5, segs=18, rim=(True, True),
               sides=(s,))

    c.on("cape")

    def cape_pos(t, s):
        z = -1.35 + 2.84 * t
        u = 1 - 2 * s
        w = np.interp(t, [0, .4, .75, .93, 1], [1.2, .98, .78, .7, .5])
        fold = math.sin(u * 11 + t * 2) * .09 * (1 - t) ** .6
        y = np.interp(t, [0, .35, .6, .8, .93, 1], [.95, .82, .62, .6, .55, .3]) + fold - .28 * u * u * t ** 2
        ragged = .14 * abs(math.sin(u * 9.3)) * max(0, 1 - t * 8)
        return (w * u, y, z + ragged)

    def cape(q):
        q.gloss = .2
        x, y, z = xyz(q)
        col = weave(q, "#c01f2c", .06, 8)
        h = drape(q, 16, 1.5, .9, .07, .025, seed=9)
        col = col * (1 + .22 * np.sin((x / (1.2 - .2 * z) * 11 + z) + 1.6))[..., None]
        inner = q.u <= .5
        col, h = line(q, col, h, z + 1.14, gold, .04)
        col, h = decal(q, col, h, emblem, 0, .45, .8, back=True)
        d = np.maximum(np.abs(x - .4) - .16, np.abs(z + .65) - .14)
        col = over(col, weave(q, "#3f7a3a", .1), q.aa(d))
        col, h = stitched(q, col, h, d + .025, "#f6efd0")
        return col, h

    def cape_both(t, s):
        return cape_pos(t, s)
    sheet(c, "UpperTorso", cape_both, 20, 30, cape, .04, scale=1.1)
    for s in BOTH:
        pts = [(s * .4, .46, 1.44), (s * .5, .15, 1.6), (s * .46, -.3, 1.45), (s * .34, -.46, 1.34)]
        c.tube("UpperTorso", pts, [.09, .085, .07, .06], mat("#c01f2c", folds=6, gloss=.2), 9)
        p = c.front(s * .36, 1.36)
        c.ball("UpperTorso", (p[0], p[1] - .05, 1.36), (.11, .06, .11), metal(gold), 14, 8)

    c.on("body")
    hair = strand("#c98a2c", "#ffe08a", "#6a3c0c")
    locks(c, "mullet", [(az, hf, (math.sin(az) * .25, -math.cos(az) * .25 + .15, -1), ln, .16)
                        for az in np.linspace(1.5, TAU - 1.5, 13) for hf, ln in ((-.2, 1.05), (.2, 1.0), (.55, .8))]
          + [(az, .7, (math.sin(az) * .8, -math.cos(az) * .3 + .5, .25), .4, .13) for az in np.linspace(1.0, TAU - 1.0, 11)]
          + [(az, .84, (.25 * math.sin(az), .75, .75), .62, .17) for az in (-.75, -.45, -.15, .15, .45, .75)]
          + [(az, .9, (.5 * math.sin(az), .9, .4), .55, .17) for az in (-2.4, -1.5, -.5, .5, 1.5, 2.4, math.pi)], hair, "mullet")
    c.on("mullet")
    loft(c, "Head", [(2.2 + .61 * .7, .52, .5), (2.2 + .61 * .9, .43, .42), (2.2 + .61 * 1.04, .24, .24), (2.2 + .61 * 1.08, .04, .04)],
         streaks("#b87a22", "#ffd870", 3), 26, cy=.03)
    c.clump((-.05, -.48, 2.68), (-.45, -.5, .1), .5, .09, 1.8, .5, "mullet", hair)
    c.on("body")
    moustache(c, 2.0, .34, .055, .09, "#a96f1c", "#ffd870", 6, .14)

    c.on("mask")

    def mask_pos(t, s):
        az = (2 * s - 1) * 1.25
        x = az / 1.25
        lo = 2.085 + .05 * math.exp(-(x / .12) ** 2) + .06 * abs(x) ** 3
        hi = 2.385 - .06 * math.exp(-(x / .12) ** 2) + .09 * abs(x) ** 3
        return c.head_point(az, lo + (hi - lo) * t, .028)[0]

    def mask(q):
        x, y, z = xyz(q)
        col = weave(q, "#241a44", .06)
        h = q.zero.copy()
        col, h = stitched(q, col, h, q.Y - .035, "#8a7ac0")
        for s in BOTH:
            d = np.hypot((x - s * .22) / 1.15, z - 2.225) - .112
            eye = q.aa(d)
            col = over(col, "#f6f2ee", eye)
            col = over(col, "#3a78c4", q.aa(np.hypot(x - s * .21, z - 2.21) - .056) * eye)
            col = over(col, "#120d18", q.aa(np.hypot(x - s * .21, z - 2.21) - .028) * eye)
            col = over(col, "#ffffff", q.aa(np.hypot(x - s * .21 + .02, z - 2.232) - .016) * eye)
            col = over(col, "#efb28c", q.aa(2.265 - z) * eye)
            col = over(col, "#120d18", q.aa(np.abs(z - 2.265) - .013) * eye)
            col, h = line(q, col, h, d, "#5b4a94", .01, .008)
        return col, h
    sheet(c, "Head", mask_pos, 7, 36, mask, .02, scale=2.4)
    c.on("body")
    return c


# ------------------------------------------------------------------ disco dante
def disco_dante(dressed):
    tone, blush = "#7a4a30", "#5e2418"
    keys = [(-.4, .4, .28, .3, 2.6), (-.1, .42, .3, .33, 2.6), (.4, .38, .27, .29, 2.6), (.85, .5, .34, .34, 2.7), (1.2, .58, .34, .35, 2.7),
            (1.42, .46, .29, .31, 2.4), (1.56, .2, .19, .21, 2)]
    ak = [(-.15, .08, .09), (0, .16, .17), (.25, .15, .16), (.64, .115, .12), (1.2, .09, .095), (1.34, .09, .095)]
    lk = [(-.2, .2, .22), (.2, .2, .22), (.72, .14, .15), (1.42, .1, .11), (1.6, .1, .11)]
    c = build("disco-dante", dressed, tone, blush, keys, .42, 1.56, ((.58, 0, 1.24), .24, .64, 1.2, .14), ak,
              ((.25, 0, -.2), .05, .72, 1.42, .14), lk)

    def draw(f):
        features(f, tone, "#7a4a18", (.23, .02, .12, .13), "#140a08", (.4, .14), (.02, 0), "#8a2c1c",
                 brows=((.33, .35, .34), (.38, .46, .4)), bw=.042)
        f.mouth(.03, -.24, .4, .0, -.17, .38, .45, .08, lip="#8a3c30")
        f.stroke([(-.06, -.47), (.0, -.49), (.06, -.47)], [.02, .045, .02], "#140a08", .03)
    c.head(2.14, .52, .5, .5, .59, draw, 2.4, 2.5, .97, neck=(1.42, .15))
    c.ears(2.1, .14)
    c.nose(2.06, (.12, .11, .1))
    if not dressed:
        c.nude(1.6, ak, 1.22, lk, 1.48, (.29, -2.02, .76, .38, .34), hand=.17)
        return c
    bare_hands(c, .17)

    def sequins(q):
        q.gloss = .55
        size = .062
        row = np.floor(q.Y / size)
        n = np.maximum(np.round(q.C / size), 6)
        k = q.u * n + .5 * (row % 2)
        a, b = (k % 1 - .5) * size, (q.Y % size) - size / 2
        rnd = (np.sin(np.floor(k) % n * 12.9898 + row * 78.233) * 43758.5453) % 1
        pal = np.array([rgb(h) for h in ("#8a2be2", "#c13ddb", "#6a1fc4", "#ff4fb0", "#4b2bb8", "#35c8f0")])
        col = pal[(rnd * 5.6).astype(int)]
        d = np.hypot(a, b) - size * .55
        col = col * (.55 + .45 * q.aa(d))[..., None] * (1 + 2.2 * b)[..., None]
        col = over(col, "#ffffff", (rnd > .9) * q.aa(np.hypot(a + .008, b - .008) - .019))
        col = over(col, "#ffe9ff", ((rnd > .975) & ((np.abs(a) < .005) | (np.abs(b) < .005))) * 1.0)
        return np.clip(col, 0, 1), q.aa(d) * .008 + (rnd - .5) * .006

    def shirt(q):
        col, h = sequins(q)
        x, y, z = xyz(q)
        v = np.abs(x) - (z - .72) * .3
        m = q.aa(v) * (q.N[..., 1] < 0) * (z > .72)
        col = over(col, weave(q, tone, .02), m)
        col = over(col, rgb(tone) * .65, np.exp(-((np.abs(x) - .09) ** 2 + (z - 1.22) ** 2 * 8) / .004) * m * .7)
        col = over(col, "#1b0e0a", m * (q.noise(.012, .03, 8) > .78) * ss(1.35, 1.05, z) * (np.abs(x) < .12) * .8)
        h = h * (1 - m) - m * .012
        col, h = line(q, col, h, np.where(q.N[..., 1] < 0, v - .012, 9) + (z < .72), "#ffd23c", .018, .012)
        d = np.where((z < .72) & (q.N[..., 1] < 0), x, 9)
        col, h = line(q, col, h, d, "#ffd23c", .016, .01)
        return col, h
    c.on("shirt")
    c.torso(.06, 1.54, .025, shirt, 20, 36)
    for s in BOTH:
        c.limb("Arm", -.15, 1.16, [(-.15, .08, .09), (0, .17, .18), (.6, .13, .14), (.9, .17, .18), (1.1, .19, .2), (1.16, .12, .13)],
               sequins, off=.015, rings=18, segs=18, sides=(s,), bump=1)
        c.limb("Arm", 1.08, 1.18, [(1.08, .13, .14), (1.18, .12, .13)], mat("#ffd23c", gloss=.5), rings=4, segs=16, rim=(True, True),
               sides=(s,))
    for s in BOTH:
        def collar(t, u, s=s):
            u = u if s > 0 else 1 - u
            top = np.array((s * .13, -.29, 1.53))
            shoulder = np.array((s * .48, -.3, 1.45))
            point = np.array((s * .56, -.46, .98))
            inner = np.array((s * .12, -.43, 1.18))
            p = (inner * (1 - u) + point * u) * (1 - t) + (top * (1 - u) + shoulder * u) * t
            z = p[2]
            p[1] = min(p[1], around(c, min(z, 1.5), math.asin(max(-1, min(1, p[0] / (.62 if z < 1.4 else .5)))) , 0)[1] - .07)
            return p
        sheet(c, "UpperTorso", collar, 8, 8, mat("#fdf6e8", lambda q, col, h: stitched(q, col, h, np.minimum(
            np.abs(q.u - .03), np.abs(q.u - .47)) * q.W, "#d9a81c"), gloss=.2), .035, scale=1.5)
    low = c.chain(1.55, .24, .72, .032, "#ffcf3f")
    im, d = art()
    d.ellipse((40, 40, 660, 660), outline="#8a5a12", width=46)
    im.alpha_composite(star_art("#8a5a12").resize((520, 520)), (90, 90))
    c.medal(low + (0, 0, -.1), .13, im, "#ffcf3f")
    low = c.chain(1.56, .2, .42, .022, "#ffcf3f", piece="chain")

    white = "#f8f2e4"

    def hip_pockets(q, col, h):
        x, y, z = xyz(q)
        col, h = stitched(q, col, h, q.X, "#c9b79a")
        for s in BOTH:
            d = np.maximum(np.abs(x - s * .17) - .1, np.abs(z + .14) - .1) + (y < 0)
            h = h + ss(.012, -.012, d) * .02
            col, h = stitched(q, col, h, d + .02, "#b9963a")
            col, h = decal(q, col, h, star_art("#8a2be2"), s * .17, -.14, .11, back=True)
        return col, h

    def flare_leg(q):
        col, h = weave(q, white, .03, 4), drape(q, 12, .4, .5, .05, .018, 0, .6, seed=6)
        o = q.side
        x = q.X - o * q.W * .25
        col, h = line(q, col, h, x, "#ffb72b", .034)
        col, h = line(q, col, h, x - o * .065, "#e8467c", .018)
        col, h = line(q, col, h, x + o * .065, "#8a2be2", .018)
        col, h = stitched(q, col, h, q.X, "#c9b79a")
        h = h - np.exp(-(q.X / .014) ** 2) * .02
        gore = np.abs(q.X) - (q.Y - q.L * .66) * .2
        m = q.aa(gore) * (q.Y > q.L * .66)
        col = over(col, sequins(q)[0], m)
        col, h = stitched(q, col, h, q.Y - q.L + .08, "#c9b79a")
        return col, h
    c.trousers(.1, [(-.2, .23, .26), (.2, .22, .25), (.72, .15, .16), (.95, .17, .185), (1.25, .28, .3), (1.55, .4, .42)], 1.55,
               mat(white, hip_pockets, folds=10), flare_leg, rings=22, segs=20)
    belt(c, .04, "#3a1e6a", (star_art("#8a5a12"), "#ffcf3f"), .075, .15, .13, 2.4)
    boot(c, .32, -2.14, .82, .44, "#f3c12f", "#7a2bd0", 1.22, [(1.22, .16, .17), (1.5, .14, .15)], .6, .3, "#ffb72b", trim="#ffffff",
         gloss=.6)

    c.on("body")
    c.on("afro")
    center = np.array((0, .2, 2.68))
    radius = np.array((.9, .72, .72))

    def curls(q):
        n = q.noise(.045, .045, 4)
        coil = ss(.3, .72, n)
        col = q.flat("#1c0e0a") * (.7 + .9 * coil)[..., None]
        col = over(col, "#8a4a2a", np.clip(coil - .72, 0, 1) * 2 * ss(-.2, .8, q.N[..., 2]))
        return col, coil * .025
    c.ball("Head", center, radius * .93, curls, 26, 18, bump=1.3, scale=1.2)
    n = 104
    for i in range(n):
        y = 1 - 2 * (i + .5) / n
        r = math.sqrt(1 - y * y)
        a = i * 2.399963
        p = center + radius * .94 * np.array((r * math.cos(a), r * math.sin(a), y))
        if (p[1] < -.12 and p[2] < 2.58 and abs(p[0]) < .5) or p[2] < 2.02:
            continue
        c.ball("Head", p, .175 + .03 * (i % 3), curls, 8, 5, share=f"curl{i % 4}", bump=1.6)

    c.on("pick")
    base = center + radius * np.array((.62, -.2, .62))
    pink = plain("#ff4fb0", .5)
    up = unit(np.array((.6, -.1, .8)))
    side = unit(np.cross(up, (0, 1, 0)))
    bar = base + up * .3
    c.tube("Head", [bar - side * .2, bar, bar + side * .2], [.045, .055, .045], pink, 8)
    for k in np.linspace(-.17, .17, 5):
        c.tube("Head", [bar + side * k, base + side * k * .8 - up * .05], [.026, .014], pink, 6, share="tine")
    c.tube("Head", [bar, bar + up * .22, bar + up * .36], [.055, .045, .075], pink, 8)

    c.on("shades")
    y0 = c.head_point(0, 2.16)[0][1] - .09
    for s in BOTH:
        def star(k, dy, s=s):
            a = TAU * k / 10
            r = .31 if k % 2 == 0 else .185
            x = s * .235 + r * math.sin(a)
            return (x, y0 + dy + .14 * (abs(x) / .52) ** 2, 2.16 + r * math.cos(a))
        pts = []
        for k in range(10):
            p0, p1 = np.array(star(k, 0)), np.array(star(k + 1, 0))
            pts += [p0 + (p1 - p0) * f for f in (0, .08, .5, .92)]
        c.tube("Head", pts, .04, metal("#ffcf3f"), 7, closed=True, share="starrim")
        c.tube("Head", [(s * .5, y0 + .12, 2.22), (s * .56, -.2, 2.21), (s * .54, .08, 2.18)], .025, metal("#ffcf3f"), 6, share="templ")
    c.tube("Head", [(-.08, y0 - .01, 2.18), (0, y0 - .03, 2.22), (.08, y0 - .01, 2.18)], .025, metal("#ffcf3f"), 6)
    c.on("body")
    moustache(c, 1.95, .3, .035, .05, "#180c08", "#5a3424", 8, .12)
    return c


# ------------------------------------------------------------------ king pudding
def ermine(q):
    col, h = fur("#f7f2e8", "#ffffff", "#cfc4b4", 5, None, .12)(q)
    x, y, z = xyz(q)
    a = (np.arctan2(x, -y) * .75) % .24 - .12
    zz = (z + .07 * (np.floor(np.arctan2(x, -y) * .75 / .24) % 2)) % .17 - .085
    d = np.hypot(a / .55, zz / (1 + np.clip(-zz * 8, 0, .8))) - .048
    col = over(col, "#19141a", q.aa(d))
    return col, h


def king_pudding(dressed):
    tone, blush = "#f6bf9e", "#e8605c"
    keys = [(-.5, .66, .56, .56, 2.3), (-.2, .86, .78, .66, 2.2), (.2, .94, .92, .72, 2.1), (.6, .86, .76, .68, 2.2),
            (.95, .7, .52, .54, 2.4), (1.16, .48, .36, .4, 2.3), (1.3, .26, .24, .26, 2)]
    ak = [(-.16, .1, .1), (0, .21, .22), (.3, .2, .21), (.5, .17, .18), (.86, .13, .14), (1.0, .13, .14)]
    lk = [(-.2, .3, .33), (.2, .28, .31), (.45, .2, .22), (.82, .15, .17), (1.0, .15, .17)]
    c = build("king-pudding", dressed, tone, blush, keys, .3, 1.3, ((.78, 0, .88), .42, .44, .84, .14), ak,
              ((.36, 0, -.35), .04, .42, .84, .12), lk)

    def draw(f):
        features(f, tone, "#3f8fd0", (.24, .08, .15, .17), "#d9d2c4", (.12, .12), (0, .0), "#f0544f",
                 brows=((.44, .5, .42), (.44, .5, .42)), bw=.06)
        f.mouth(0, -.36, .3, .0, -.17, .3, .7, 0, buck=False, gap=.06)
    c.head(2.05, .72, .66, .64, .7, draw, 2.3, 2.3, 1.1, neck=(1.2, .3))
    c.ears(2.02, .2)
    c.nose(1.98, (.16, .14, .13), amount=1.6)
    if not dressed:
        c.nude(1.34, ak, .88, lk, .86, (.38, -1.55, .74, .46, .34), hand=.19)
        return c
    bare_hands(c, .19)
    velvet, red, gold = "#5a2a9a", "#b8202e", "#ffcb3d"

    def tunic(q):
        col, h = weave(q, velvet, .08, 3), drape(q, 14, 1.3, .5, .06, .022, seed=4)
        q.gloss = .12
        x, y, z = xyz(q)
        k = np.abs(((x / .24 + z / .24) % 1) - .5)
        j = np.abs(((x / .24 - z / .24) % 1) - .5)
        col = over(col, "#8d5ad0", q.aa((.5 - np.maximum(k, j)) * .24 - .006) * .8)
        front = q.N[..., 1] < 0
        col, h = line(q, col, h, np.where(front, x, 9), gold, .06, .016)
        col, h = line(q, col, h, z + .16, gold, .05, .016)
        return col, h
    c.on("tunic")
    c.torso(-.3, 1.3, .03, tunic, 16, 36)
    for s in BOTH:
        c.limb("Arm", -.16, .84, [(-.16, .1, .1), (0, .24, .25), (.3, .27, .28), (.55, .2, .21), (.84, .15, .16)],
               mat(velvet, lambda q, col, h: (over(col, gold, q.aa(np.abs((q.X % .2) - .1) - .016)), h), folds=14, amount=.08), off=.02,
               rings=13, segs=18, sides=(s,), bump=1)
        c.limb("Arm", .72, .9, [(.72, .17, .18), (.9, .19, .2)], ermine, rings=6, segs=18, rim=(True, True), sides=(s,), bump=1)
    buttons(c, [(0, z) for z in (.1, .38, .66, .94)], .065, "#ff4f6a", share="ruby")
    belt(c, -.14, "#e8a81c", (star_art("#b8202e"), gold), .085, .17, .15)

    def puffy(q):
        col, h = weave(q, red, .08), drape(q, 8, .2, .5, .05, .02, seed=7)
        rib = np.abs(np.sin(q.u * math.pi * 10))
        col = over(col, gold, q.aa((rib - .2) * .1))
        return col, h + rib * .025
    c.trousers(-.12, [(-.2, .36, .42), (.15, .38, .43), (.36, .3, .33), (.44, .18, .2)], .44, puffy, puffy, rings=9, segs=20)
    c.on("socks")
    c.limb("Leg", .38, .86, lk, knit("#f6f0e2", 5), off=.018, rings=10, segs=16, rim=(True, False))
    boot(c, .38, -1.55, .8, .5, "#3a1a50", "#1c0c28", .66, [(.66, .2, .22), (.88, .18, .2)], .4, .1, trim=gold, gloss=.5)
    for s in BOTH:
        c.on("shoes")
        part = ("Left" if s > 0 else "Right") + "Foot"
        X, Y = c.foot_frame(s, .38, .14)
        o = np.array((.38 * s, .02, -1.55))
        c.tube(part, [o - Y * .4 + (0, 0, .2), o - Y * .57 + (0, 0, .22), o - Y * .66 + (0, 0, .36), o - Y * .6 + (0, 0, .48)],
               [.12, .09, .055, .015], leather("#3a1a50", 3, .5), 9, share="curltoe")
        c.ball(part, o - Y * .59 + (0, 0, .5), .065, metal(gold), 10, 7, share="bell")
        c.ball(part, o - Y * .34 + (0, 0, .42), (.12, .09, .09), metal(gold), 12, 7, n=3, share="shoebuckle")

    c.on("robe")

    def gap(z):
        return float(np.interp(z, [-1.5, -.2, .5, 1.24], [1.2, 1.12, .98, .72]))

    def robe_at(z, az, extra=0.0):
        p = around(c, min(max(z, .0), 1.22), az, .15 + extra)
        if z < .0:
            k = 1 + (-z) * .26
            p[0] *= k
            p[1] *= k if p[1] > 0 else 1
        p[2] = z
        return p

    def robe_pos(t, s):
        z = -1.42 + 2.66 * t
        az = gap(z) + (TAU - 2 * gap(z)) * s
        fold = .07 * math.sin(az * 10) * max(0, .5 - z) * .7
        return robe_at(z, az, fold)

    def robe(q):
        q.gloss = .15
        x, y, z = xyz(q)
        col = weave(q, red, .09, 9)
        a = np.arctan2(x, -y)
        col = col * (1 + .22 * np.sin(a * 10 + 1.6) * np.clip(.6 - z, 0, 1))[..., None]
        h = drape(q, 18, 1.5, .8, .08, .025, 0, .7, seed=10)
        for edge in (.035, .465):
            col, h = stitched(q, col, h, (q.u - edge) * q.W, gold)
        col, h = decal(q, col, h, star_art(gold), 0, .1, .7, back=True)
        for cx, cz in ((-.6, -.6), (.6, -.6), (-.35, -.95), (.35, -.95), (0, -.55)):
            col, h = decal(q, col, h, star_art(gold), cx, cz, .16, back=True)
        col = np.where((q.u > .5)[..., None], weave(q, "#f3d9e6", .04), col)
        return col, h
    sheet(c, "UpperTorso", robe_pos, 16, 28, robe, .06, scale=1.1)
    hem = [robe_at(-1.4, gap(-1.4) + (TAU - 2 * gap(-1.4)) * s, .07 * math.sin((gap(-1.4) + (TAU - 2 * gap(-1.4)) * s) * 10) * 1.3)
           for s in np.linspace(0, 1, 40)]
    c.tube("LowerTorso", hem, .12, ermine, 8, bump=1)
    for s in BOTH:
        pts = [robe_at(z, s * gap(z), .02) for z in np.linspace(-1.4, 1.2, 18)]
        c.tube("UpperTorso", pts, .11, ermine, 8, bump=1)

    c.on("mantle")

    def mantle(t, s):
        a = -math.pi / 2 + .42 + (TAU - .84) * s
        front = max(0, -math.sin(a))
        rx = np.interp(t, [0, .4, .75, 1], [1.0, .9, .66, .36])
        ry = np.interp(t, [0, .4, .75, 1], [.84, .72, .55, .36])
        z = np.interp(t, [0, .4, .75, 1], [.88, 1.1, 1.3, 1.4]) - .06 * front * (1 - t)
        return (rx * math.cos(a), ry * math.sin(a), z)
    sheet(c, "UpperTorso", mantle, 8, 34, ermine, .07, scale=1.3)
    c.ball("UpperTorso", (0, -.83, .93), (.13, .07, .13), metal(gold), 14, 8)
    c.ball("UpperTorso", (0, -.9, .93), (.07, .045, .07), plain("#35c8f0", .8), 10, 7)

    c.on("ruff")

    def ruff(q):
        col = weave(q, "#fffaf0", .02)
        col = over(col, "#d9c9e8", ss(.5, -.4, np.sin(np.arctan2(q.P[..., 0], -q.P[..., 1]) * 16)) * .5)
        col, h = line(q, col, q.zero.copy(), (q.u - .05) * q.W, gold, .012)
        return col, h
    a = np.linspace(0, TAU, 80, endpoint=False)
    rows = []
    for r, zz, wave in ((.3, 1.34, 0), (.52, 1.36, .5), (.7, 1.38, 1.0), (.72, 1.355, 1.0), (.5, 1.31, .5), (.3, 1.27, 0)):
        k = r * (1 + .05 * wave * np.cos(a * 16))
        rows.append(np.stack([k * np.cos(a), k * np.sin(a) * .95, zz + .085 * wave * np.sin(a * 16)], 1))
    c.surf("UpperTorso", rows[::-1], ruff, cap="fan", kind="solid", scale=1.3)

    c.on("body")
    white = strand("#eee8dc", "#ffffff", "#a89e90")
    moustache(c, 1.82, .46, .1, .085, "#e9e2d4", "#ffffff", 9, .06)
    locks(c, "curls", [(az, hf, (math.sin(az) * .6, -math.cos(az) * .6, -.7), .5, .17)
                       for hf in (-.05, .28) for az in np.linspace(1.35, TAU - 1.35, 13)], white, "curls")
    c.on("beard")
    for az in (-.34, -.12, .12, .34):
        p, n = c.head_point(az, 1.5, .02)
        c.clump(p, n * .4 + np.array((0, 0, -1)), .34 - abs(az) * .3, .11, .2, .6, "curls", white, up=n)

    c.on("crown")
    z = 2.05 + .7 * .6
    R = .64

    def crown_pos(t, s):
        az = -math.pi + TAU * s
        a = -math.pi / 2 + az
        peak = max(0, 1 - abs(((az / TAU * 6 + .5) % 1) - .5) * 2) ** 1.4
        hh = .34 + .42 * peak
        r = R * (1 + .2 * t)
        return (r * math.cos(a), r * math.sin(a), z + hh * t)

    def gold_p(q):
        q.gloss, q.shade = .5, .8
        col = metal_ramp(q, gold)
        x, y, zz = xyz(q)
        h = q.zero.copy()
        for d in (zz - z - .05, zz - z - .27):
            col, h = line(q, col, h, d, "#c9891a", .03, .03)
        k = (np.arctan2(x, -y) / TAU * 12) % 1 - .5
        d = np.hypot(k * .34, zz - z - .16) - .055
        jewel = q.aa(d)
        col = over(col, np.where((((np.floor(np.arctan2(x, -y) / TAU * 12) % 2) == 0))[..., None], rgb("#e82f52"), rgb("#2fbfe8")), jewel)
        col = over(col, "#ffffff", q.aa(np.hypot(k * .34 + .018, zz - z - .178) - .015))
        return col, h + jewel * .035
    sheet(c, "Head", crown_pos, 6, 49, gold_p, .06, scale=1.4)
    for i in range(6):
        az = TAU * i / 6
        a = -math.pi / 2 + az
        c.ball("Head", (R * 1.2 * math.cos(a), R * 1.2 * math.sin(a), z + .8), .085, metal(gold), 9, 6, share="orb")
    loft(c, "Head", [(z - .02, .5, .5), (z + .24, .6, .6), (z + .46, .52, .52), (z + .6, .3, .3), (z + .64, .04, .04)],
         mat(velvet, folds=12, amount=.1, gloss=.15), 30)
    c.ball("Head", (0, 0, z + .72), .12, metal(gold), 14, 9)

    c.on("sceptre")
    g = np.array(c.grip(-1)) + (-.02, -.05, .02)
    d = unit(np.array((-.22, -.16, 1.0)))
    with c.rigid("RightHand"):
        c.tube("RightHand", [g - d * .5, g - d * .1, g + d * 1.15], [.05, .065, .055], metal(gold), 12, ao=False)
        for k, r in ((-.5, .1), (-.14, .09), (.16, .09), (1.12, .13)):
            c.ball("RightHand", g + d * k, (r, r, r * .65), metal(gold), 12, 8, ao=False)
        top = g + d * 1.2
        x0, y0, z0 = top

        def disc(q):
            q.gloss = .4
            return metal_ramp(q, gold), q.zero

        def lvl(dz, r):
            return (z0 + dz, r, r)
        a = ring_angles(32)

        def stack(levels, paint, wob=None):
            rows = []
            for i, (zz, rx, ry) in enumerate(levels):
                k = wob(a, i) if wob else 1
                rows.append(np.stack([x0 + rx * k * np.cos(a), y0 + ry * k * np.sin(a), np.full(32, zz)], 1))
            c.surf("RightHand", rows, paint, kind="solid", scale=1.7, ao=False)
        stack([lvl(0, .05), lvl(.04, .42), lvl(.08, .44), lvl(.1, .36)], disc)

        def flan(q):
            q.gloss = .5
            ang = np.arctan2(q.P[..., 1] - y0, q.P[..., 0] - x0)
            zz = q.P[..., 2] - z0
            col = weave(q, "#ffd45e", .03)
            col = over(col, "#e8a12c", ss(.45, .1, zz) * .6)
            drip = .36 - .13 * np.abs(np.sin(ang * 4 + 1)) ** 4 - .06 * np.abs(np.sin(ang * 7)) ** 6
            m = q.aa(drip - zz)
            col = over(col, "#8a3c0c", m)
            col = over(col, "#c9701c", q.aa(drip - zz + .035) * q.aa(zz - drip - .045))
            return col, m * .02 + np.sin(ang * 14) * .008 * (1 - m)
        stack([lvl(.09, .3), lvl(.13, .34), lvl(.3, .28), lvl(.43, .23), lvl(.47, .18), lvl(.48, .03)], flan,
              lambda a, i: 1 + .05 * np.abs(np.sin(a * 6)) if i < 4 else 1)
        cream = mat("#fffaf0", gloss=.3)
        for i, (r, zz) in enumerate(((.1, .5), (.075, .57), (.05, .62))):
            c.ball("RightHand", (x0, y0, z0 + zz), (r, r, r * .6), cream, 14, 8, share="cream", ao=False)
        c.ball("RightHand", (x0, y0, z0 + .7), .085, plain("#d1122c", .8), 14, 9, ao=False)
        c.tube("RightHand", [(x0, y0, z0 + .76), (x0 + .04, y0, z0 + .86), (x0 + .11, y0, z0 + .9)], .013, plain("#4a7a1c"), 6, ao=False)
    c.on("body")
    return c


GENRE = "Silly & Adventure"
CAST = {"banana-brian": banana_brian, "chef-gusto": chef_gusto, "captain-barnacle": captain_barnacle,
        "cowboy-dusty": cowboy_dusty, "blaze-brooks": blaze_brooks, "boba-bella": boba_bella,
        "captain-mullet": captain_mullet, "disco-dante": disco_dante, "king-pudding": king_pudding}
