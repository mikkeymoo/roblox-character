"""Streetwear Legends. Original designs; dressed=False gives the plain body."""
import math

import numpy as np
from fabric import *  # noqa: F403
from figure import TORSO, Figure, ring_angles
from kit import V, interp, over, rgb, spow, ss, unit
from mathutils import Matrix
from wardrobe import *  # noqa: F403


# -------------------------------------------------------------------- shared helpers
class Shifted(Figure):
    """A head carried forward of the spine, for hunched or billed characters."""
    head_y = 0.0

    def head_ring(self, z, a, off=0.0):
        return super().head_ring(z, a, off) + np.array((0, self.head_y, 0))


def band(c, part, z0, z1, ring, paint, rings=6, **kw):
    """A closed belt or headband: outer wall up, inner wall down. ring(z, off) returns a loop of points."""
    zs = np.linspace(z0, z1, rings)
    rows = [ring(z, .045) for z in zs] + [ring(z, -.01) for z in zs[::-1]]
    rows.append(rows[0])
    return c.surf(part, rows, paint, cap=None, loop=True, kind="solid", **kw)


def beads(c, pts, r, paint, part="UpperTorso", share="bead", segs=8, rows=5):
    for p in pts:
        c.ball(part, p, r, paint, segs, rows, share=share)


def walk(pts, n):
    pts = np.array(pts, float)
    d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    t = np.linspace(0, d[-1], n)
    return np.stack([np.interp(t, d, pts[:, k]) for k in range(3)], 1)


def mound(x, z, cx, cz, rx, rz, rot=0.0, n=2.0):
    """Normalized radius of an ellipse: below 1 is inside."""
    a, b = x - cx, z - cz
    if rot:
        a, b = a * math.cos(rot) + b * math.sin(rot), b * math.cos(rot) - a * math.sin(rot)
    return (np.abs(a / rx) ** n + np.abs(b / rz) ** n) ** (1 / n)


def dome(r, p=.55):
    return np.clip(1 - r * r, 0, 1) ** p


def fluff(base, tip):
    return lambda q: (over(q.flat(base), tip, ss(.15, 1, q.v)), q.zero)


# -------------------------------------------------------------------- granny gertie
def velour(base, seed=0, stripe=None, zipper=False, folds=1.0, cuff=False):
    def paint(c):
        L = c.L
        h = drape(c, 16, .7, .45, .06, .02 * folds, .1, .9, seed=seed) + stacks(c, L * .84, L * .08, .03 * folds, 5, .05, seed)
        nap = c.noise(.09, .3, seed + 2, 2) - .5
        sheen = np.clip(np.abs(c.N[..., 0]) * 1.1 - .25, 0, 1)
        col = weave(c, base, .06, seed) * (1 + .3 * nap)[..., None]
        col = over(col, "#ffc4e2", sheen * .45 + np.clip(h * 9, 0, .35))
        if stripe:
            x = stripe(c)
            for off, w in ((-.045, .022), (.045, .022)):
                m = c.aa(np.abs(x - off) - w)
                col = over(col, "#fff6fa", m)
                h = h + m * .008
        if zipper:
            col, h = zip_line(c, col, h, "#ffd45c", w=.04)
        if cuff:
            m = ss(-.008, .008, c.Y - L + .14)
            r = np.sin(c.X * 2 * math.pi / .05)
            col = over(col, rgb(base) * .82 * (1 + .1 * r[..., None]), m)
            h = h * (1 - m) + m * (.006 + .008 * r)
        return col, h
    return paint


def curler(c, p, axis, ln, color):
    p, axis = np.array(p, float), unit(np.array(axis, float))

    def body(q):
        stripes_ = (np.sin(q.X * 2 * math.pi / .045) > .55) * 1.0
        col = over(q.flat(color), rgb(color) * .55, stripes_)
        hair = q.aa(np.abs(q.v - .5) * q.L - q.L * .2)
        streak = q.noise(.012, .3, 4)
        col = over(col, rgb("#c9c6d4") * (.75 + .5 * streak)[..., None], hair)
        q.gloss = .2
        return col, stripes_ * -.006 + hair * (.014 + .012 * streak)
    c.tube("Head", [p - axis * ln / 2 + axis * ln * i / 6 for i in range(7)], .075, body, 9, share="curler" + color, bump=1)
    for s in (1, -1):
        c.ball("Head", p + axis * s * ln / 2, (.078, .078, .078), plain(color, .5), 7, 4, share="curlercap" + color)


def granny_gertie(dressed):
    tone, blush = "#f2c4a4", "#e2737a"
    c = Shifted("granny-gertie", dressed, tone, blush, 225)
    c.head_y = -.12
    keys = [(-.4, .45, .34, .37, 2.5), (-.1, .48, .37, .4, 2.5), (.3, .43, .34, .42, 2.4), (.65, .47, .32, .56, 2.3), (.9, .48, .3, .6, 2.3),
            (1.1, .38, .27, .48, 2.2), (1.28, .18, .18, .22, 2)]
    c.set_torso(keys, .35, 1.28, .15)
    c.set_limb("Arm", (.5, -.02, 1.0), .34, .52, 1.0, .13)
    c.set_limb("Leg", (.24, 0, -.2), .03, .52, 1.05, .13)
    ak = [(-.14, .07, .08), (0, .13, .14), (.5, .1, .11), (1.0, .08, .085), (1.14, .08, .085)]
    lk = [(-.2, .21, .23), (.1, .21, .24), (.55, .14, .15), (1.05, .1, .11), (1.2, .1, .11)]
    wrinkle = rgb(tone) * .62

    def draw(f):
        for s in (1, -1):
            f.eye(s, .235, .07, .115, .1, "#5f8fc9", (-.008 * s, -.005), .22 if s > 0 else .34, .12, .04, .55, .017, tone, .05)
            f.stroke([(s * .11, .24), (s * .23, .3 + .025 * (s > 0)), (s * .36, .25)], [.012, .019, .006], "#a9a5b8", .025)
            for k, dz in enumerate((.05, -.005, -.06)):
                f.stroke([(s * .385, .07 + dz * .5), (s * .46, .07 + dz)], [.007, .002], wrinkle)
            f.stroke([(s * .14, -.04), (s * .23, -.07), (s * .32, -.04)], [.002, .006, .002], wrinkle)
            f.stroke([(s * .14, -.17), (s * .24, -.25), (s * .25, -.36)], [.003, .009, .002], wrinkle)
            f.glow(s * .34, -.17, .11, .07, "#ee5f74", .6)
        f.stroke([(-.14, .37), (0, .39), (.14, .37)], [.002, .007, .002], wrinkle)
        f.stroke([(-.11, .43), (0, .445), (.11, .43)], [.002, .006, .002], wrinkle)
        f.mouth(.01, -.285, .28, .012, -.11, .34, .5, .022, lip="#d23a5e", gap=.02)
        f.ink("#6b3a2a", f.aa(np.hypot(f.x - .2, f.z + .27) - .016))
    c.head(1.92, .6, .55, .56, .6, draw, 2.4, 2.45, 1.04, neck=(1.15, .14))
    c.ears(1.86, .13, -.08)
    c.nose(1.87, (.1, .1, .085))
    if not dressed:
        c.nude(1.32, ak, 1.0, lk, 1.2, (.27, -1.52, .66, .34, .28), hand=.15, unitard=True)
        return c
    c.hands(.15)
    c.on("tracksuit")
    c.torso(-.02, 1.26, .035, velour("#ef5fa6", 3, zipper=True, folds=.8), 14, 30, rim=(False, True))
    c.limb("Arm", -.12, 1.02, ak, velour("#ef5fa6", 5, lambda q: q.dx(q.side * q.W * .25), cuff=True), off=.035, rings=14, segs=16)

    def hip(q):
        col, h = velour("#e8559d", 7, lambda q: np.abs(q.X) - q.W * .25, folds=.6)(q)
        m = ss(-.008, .008, q.Y - q.L + .11)
        r = np.sin(q.X * 2 * math.pi / .045)
        col = over(col, rgb("#c23f82") * (1 + .1 * r[..., None]), m)
        return col, h * (1 - m) + m * (.006 + .008 * r)
    c.trousers(.08, [(-.2, .24, .27), (.2, .25, .28), (.55, .21, .23), (.9, .22, .26, .03), (1.02, .24, .28, .035), (1.12, .13, .14)], 1.12, hip,
               velour("#ef5fa6", 9, lambda q: q.dx(q.side * q.W * .25), folds=1.5, cuff=True), rings=18, segs=18)
    c.sneakers(.28, -1.52, .86, .5, .52, dict(sole="#fdf7ee", upper="#fffaf4", toe="#fffaf4", panel="#ff8cc4", stripe="#f3b52c", lace="#ff5fa2",
                                              tongue="#ff8cc4", tread="#f3b52c"))

    c.on("coat")
    coat = fur("#c08440", "#e8c684", "#80522a", 5, leopard("#1f100a", "#8a4f1e", 2, .23), .09)
    gap = lambda t: .66 - .12 * t  # noqa: E731
    flare = lambda t: .12 * (1 - t) ** 2  # noqa: E731
    c.coat(-.52, 1.16, .13, coat, 18, 27, gap=gap, thick=.08, flare=flare, bump=1)
    c.limb("Arm", -.14, .84, [(-.14, .08, .09), (0, .17, .18), (.45, .17, .18), (.84, .2, .21), (1.0, .2, .21)], coat, off=.035, rings=13,
           segs=18, bump=1)
    trim = fur("#7a4a26", "#d9a866", "#2e180c", 9, ln=.07)
    r = np.random.default_rng(6)

    def edge(z, t, side, o):
        rx, rf, rb, n = interp(keys, z)
        a = -math.pi / 2 + side * gap(t)
        co, si = math.cos(a), math.sin(a)
        return np.array(((rx + o) * spow(co, 2 / n), ((rf if si < 0 else rb) + o) * spow(si, 2 / n), z))

    tuft = fluff("#80522a", "#f4d9a0")
    for side in (1, -1):
        line = np.array([edge(z, (z + .52) / 1.68, side, .1 + flare((z + .52) / 1.68)) for z in np.linspace(-.5, 1.14, 20)])
        c.tube("UpperTorso", line, .085, trim, 9, bump=1, scale=.8)
        fine = walk(line, 40)
        d = r.normal(0, 1, (40, 3))
        c.fringe(fine + unit(d) * .05, d, tuft, .085, .028, "coattuft", "UpperTorso")
    hem = c.torso_ring(-.5, .2, 40)
    hem_a = ring_angles(40)
    keep = np.abs((hem_a + math.pi / 2 + math.pi) % (2 * math.pi) - math.pi) > .72
    hem = hem[keep]
    hem = walk(hem, 48)
    c.fringe(hem, np.stack([hem[:, 0], hem[:, 1], -.45 - 0 * hem[:, 0]], 1), tuft, .11, .034, "coattuft", "LowerTorso")
    a = np.linspace(-.95, math.pi + .95, 22)
    collar = np.stack([.4 * np.cos(a), .08 + .42 * np.sin(a), 1.11 + .2 * np.clip(np.sin(a), 0, 1) - .1 * np.clip(-np.sin(a), 0, 1)], 1)
    c.tube("UpperTorso", collar, .09 + .05 * np.sin(np.linspace(0, math.pi, 22)), trim, 10, bump=1)
    fine = walk(collar, 56)
    d = r.normal(0, 1, (56, 3)) + (0, 0, .5)
    c.fringe(fine + unit(d) * .09, d, tuft, .09, .032, "coattuft", "UpperTorso")
    for s in (1, -1):
        o, dv, _, _, _ = c.limbs[("Left" if s > 0 else "Right") + "Arm"]
        an = np.linspace(0, 2 * math.pi, 18, endpoint=False)
        xv = V((0, 1, 0)).cross(dv)
        ring = [np.array(o + dv * .85 + xv * (.215 * math.cos(k)) + V((0, .225 * math.sin(k), 0))) for k in an]
        c.tube(("Left" if s > 0 else "Right") + "LowerArm", ring, .06, trim, 8, closed=True, share="cufftrim", bump=1)

    c.on("pearls")
    tree = c.bvh(TORSO, piece=("tracksuit",))
    for drop, rr, n in ((.24, .24, 24), (.46, .28, 32)):
        pts = []
        for i in range(n):
            a = 2 * math.pi * i / n - math.pi / 2
            f = max(0, -math.sin(a)) ** 2
            x, z = rr * math.cos(a), 1.2 - drop * f
            front = math.sin(a) < .2
            p = c.front(x, z, back=not front, tree=tree)
            pts.append((x, p[1] - .03 if front else p[1] + .02, z))
        beads(c, pts, .036, plain("#fbf1e6", .7, .02), share="pearl", segs=6, rows=3)

    c.on("belt")

    def strap(q):
        col, h = weave(q, "#5b2a86", .06), q.zero.copy()
        col, h = stitch(q, col, h, -q.W / 2, q.L * .25, q.W / 2, q.L * .25, "#ffd45c")
        return col, h
    band(c, "LowerTorso", -.03, .09, lambda z, o: c.torso_ring(z, .1 + o * .6, 30), strap, 4)

    def pouch(q):
        x, z = q.P[..., 0], q.P[..., 2]
        front = q.N[..., 1] < -.3
        quilt = np.abs(np.sin((x + z) * math.pi / .1)) ** .5 * np.abs(np.sin((x - z) * math.pi / .1)) ** .5
        col = weave(q, "#35c4b5", .04)
        h = quilt * .018
        zipd = np.abs(z - .09 + .1 * x * x)
        col = over(col, "#2a1740", q.aa(zipd - .028) * front)
        col = over(col, "#ffd45c", q.aa(zipd - .016) * ((q.P[..., 0] % .035) < .022) * front)
        heart = ((x / .075) ** 2 + ((z + .055) / .068) ** 2 - 1) ** 3 - (x / .075) ** 2 * ((z + .055) / .068) ** 3
        m = np.clip(.5 - heart * 8, 0, 1) * front
        col = over(col, "#ff4f9a", m)
        q.gloss = .25
        return col, h * (1 - m) + m * .02
    y = c.front(0, .03, tree=c.bvh(TORSO, piece=("coat", "tracksuit")))[1]
    c.ball("LowerTorso", (0, y - .08, .02), (.26, .14, .17), pouch, 20, 12, n=2.8, bump=1, scale=1.8)
    c.tube("LowerTorso", [(.11, y - .22, .08), (.14, y - .24, .02), (.15, y - .235, -.04)], [.012, .012, .035], metal(), 6)

    c.on("hair")
    cz, rz = c.h[0], c.h[4]
    a = ring_angles(26)
    down = .5 - .5 * np.sin(a)
    P = []
    for q in (0, .2, .42, .64, .84, .97):
        lo = np.where(down > .5, .62 + .05 * np.cos(a * 9), -.32 + 1.88 * down)
        z = cz + rz * (lo + (.97 - lo) * q)
        P.append(np.stack([c.head_ring(zz, np.array([aa]), .045)[0] for zz, aa in zip(z, a)]))
    top = P[-1].mean(0)
    P += [top + (P[-1] - top) * k + (0, 0, dz) for k, dz in ((.6, .025), (.06, .04))]

    def perm(q):
        wav = np.sin((q.X + .09 * np.sin(q.Y * 24)) * 2 * math.pi / .1 + 6 * q.noise(.2, .2, 3))
        col = weave(q, "#b9b5c6", .08) * (.95 + .07 * wav)[..., None]
        return col, wav * .007 + q.noise(.1, .1, 8) * .025
    c.surf("Head", P, perm, kind="solid", bump=1.4)

    def curl(q):
        wav = np.sin((q.u * 3 + q.v * 2.2) * 2 * math.pi)
        col = weave(q, "#c6c2d4", .08) * (.93 + .1 * wav)[..., None]
        return col, wav * .01
    r = np.random.default_rng(12)
    for hz, n, az0 in ((-.28, 7, 1.9), (-.02, 10, 1.55), (.24, 11, 1.35), (.5, 10, 1.15)):
        for i in range(n):
            az = az0 + (i + .5) / n * (2 * math.pi - 2 * az0) + r.uniform(-.08, .08)
            p, nrm = c.head_point(az, cz + rz * (hz + r.uniform(-.05, .05)), .08)
            c.ball("Head", p, r.uniform(.11, .14), curl, 8, 5, share="curl", bump=1)
    cols = ("#ff6fb5", "#6fe0d2")
    for row, (hz, azs) in enumerate(((.8, (-.62, 0, .62)), (.93, (-1.7, 1.7)), (.72, (2.55, -2.55)))):
        for i, az in enumerate(azs):
            p, nrm = c.head_point(az, cz + rz * hz, .12)
            axis = np.cross((0, 0, 1), nrm) if row != 1 else (0, 1, 0)
            curler(c, p, axis, .24, cols[(i + row) % 2])
    curler(c, (0, c.head_y, cz + rz + .11), (1, 0, 0), .3, cols[1])
    c.glasses(1.985, .235, .2, .165, .036, "#c22a5c", None, 2.5, "glasses", .1)
    c.on("glasses")
    for s in (1, -1):
        c.ball("Head", (s * .43, c.head_point(0, 1.99)[0][1] - .02, 2.14), (.05, .03, .035), metal(), 8, 5, share="gem")
        p, _ = c.head_point(s * 1.62, 1.72, .02)
        c.ball("Head", p, .055, plain("#fbf1e6", .8), 10, 7, share="earring")
    c.on("body")
    return c


# -------------------------------------------------------------------- sir quacks
def feathers(f, base, fade):
    c = f.c
    x, y, z = c.P[..., 0], c.P[..., 1], c.P[..., 2]
    az = np.arctan2(x, -(y + .02))
    rows = z / .15
    row = np.floor(rows)
    u = az * .62 / .18 + .5 * (row % 2)
    a = (u % 1) - .5
    edge = (rows - row) - .55 * (a * 2) ** 2  # scallop lip of each feather
    # everything has to fade out at the row boundary, or each row draws a straight line round the head
    under = ss(1.0, .65, rows - row)
    lip = np.exp(-((edge - .12) / .14) ** 2) * ss(0, .1, rows - row)
    shaft = np.exp(-(a / .06) ** 2) * (edge > .2) * under
    front = 1 - fade
    f.col = f.col * (1 - .1 * lip * front - .03 * shaft * front)[..., None]
    f.col = over(f.col, "#fff3a0", np.clip(edge - .25, 0, 1) * .35 * under * front)
    f.h = f.h + (np.clip(edge, 0, 1) * .008 * under - lip * .003) * front


def bill(base, dark, upper):
    def paint(c):
        x, y = c.P[..., 0], c.P[..., 1]
        col = weave(c, base, .02)
        col = over(col, dark, np.clip((c.noise(.3, .3, 4, 2) - .55) * 1.6, 0, 1) * .35)
        tip = ss(-1.02, -1.2, y)
        col = over(col, "#ffd05a", tip * .55)
        h = c.zero.copy()
        if upper:
            top = c.N[..., 2] > .2
            for s in (1, -1):
                d = mound(x, y, s * .085, -.86, .032, .07, -.35 * s)
                m = np.clip((1 - d) * 3, 0, 1) * top
                col = over(col, "#7a3510", m)
                h = h - .025 * m + .012 * np.exp(-((d - 1.35) / .3) ** 2) * top
            ridge = np.exp(-(x / .07) ** 2) * top * ss(-.98, -.6, y)
            h = h + .018 * ridge
        lip = np.exp(-(((c.u % .5) - .25) / .02) ** 2)
        col = col * (1 - .12 * lip)[..., None]
        c.gloss = .28
        return col, h
    return paint


def crown(c, at, r, tilt):
    n = 40
    a = ring_angles(n)
    k = np.arange(n) % 8
    peak = np.array([1.0, .62, .25, .0, .0, .0, .25, .62])[k]  # five points
    ox, oy = np.cos(a), np.sin(a)
    rot = np.array(Matrix.Rotation(tilt, 3, "Y"))

    def ring(rad, z):
        return np.stack([rad * ox, rad * oy, np.broadcast_to(z, n)], 1) @ rot.T + at
    top = .2 + .2 * peak
    rows = [ring(r, 0), ring(r * 1.04, .05), ring(r * 1.03, .12), ring(r * 1.1, top), ring(r * .96, top), ring(r * .92, .1), ring(r * .9, 0)]
    rows.append(rows[0])

    def gold(q):
        q.gloss, q.shade = .5, .7
        col = metal_ramp(q, "#ffc52e")
        h = q.zero.copy()
        for v in (.06, .26):
            m = np.exp(-((q.v - v) / .014) ** 2)
            h = h + m * .014
        col = col * (1 - .2 * np.exp(-((q.v - .1) / .012) ** 2))[..., None]
        return col, h
    c.surf("Head", rows, gold, cap=None, loop=True, kind="solid", scale=2, ao=False)
    for i in range(5):
        j = (8 * i) % n
        c.ball("Head", rows[3][j] + np.array((0, 0, .03)), .042, metal("#ffd964"), 8, 5, share="crownknob")
    for i in range(5):
        j = 8 * i + 4
        color = ("#e0214e", "#2fb6ff", "#e0214e", "#39d07a", "#2fb6ff")[i]
        c.ball("Head", (rows[1][j] + rows[2][j]) / 2 + (rows[1][j] - at) * unit(np.array((1, 1, 0.0))) * .06, (.042, .042, .052),
               plain(color, .9, .02), 9, 6, ao=False)


def loaf_art():
    im, d = art()
    d.rounded_rectangle((90, 210, 610, 640), 70, fill="#a85a1e")
    for x0 in (60, 340):
        d.ellipse((x0, 70, x0 + 300, 370), fill="#a85a1e")
    d.rounded_rectangle((135, 240, 565, 595), 50, fill="#f7d999")
    for x0 in (105, 345):
        d.ellipse((x0, 115, x0 + 250, 355), fill="#f7d999")
    for x in (260, 440):
        d.ellipse((x - 26, 320, x + 26, 390), fill="#3a1d0c")
    d.arc((270, 340, 430, 480), 20, 160, fill="#3a1d0c", width=24)
    return im


def pond_art():
    im, d = art()
    d.polygon([(130, 270), (110, 90), (240, 185), (350, 50), (460, 185), (590, 90), (570, 270)], fill="#ffd23c", outline="#fff3cf", width=12)
    t = words(["QUACK", "ROYALTY"], "#ffd23c", "#fff3cf", w=640)
    t = t.resize((640, int(640 * t.height / t.width)))
    im.alpha_composite(t, (30, 300))
    return im


def sir_quacks(dressed):
    yellow, blush = "#ffd42a", "#ff9a1f"
    c = Figure("sir-quacks", dressed, yellow, blush, 215)
    keys = [(-.42, .46, .34, .36, 2.5), (-.1, .48, .38, .38, 2.5), (.35, .47, .36, .38, 2.5), (.8, .54, .37, .38, 2.6), (1.15, .58, .35, .38, 2.6),
            (1.36, .44, .28, .32, 2.4), (1.52, .2, .2, .22, 2)]
    c.set_torso(keys, .4, 1.52, .16)
    c.set_limb("Arm", (.58, 0, 1.2), .27, .62, 1.16, .14)
    c.set_limb("Leg", (.27, 0, -.22), .04, .64, 1.28, .14)
    ak = [(-.15, .08, .09), (0, .16, .17), (.6, .12, .125), (1.16, .095, .1), (1.3, .095, .1)]
    lk = [(-.2, .22, .24), (.15, .22, .25), (.64, .15, .16), (1.28, .11, .12), (1.44, .11, .12)]

    def draw(f):
        eyes = np.minimum(mound(f.x, f.z, .235, .16, .24, .22), mound(f.x, f.z, -.235, .16, .24, .22))
        feathers(f, yellow, ss(1.3, .8, eyes) * f.mask)
        for s in (1, -1):
            f.ink("#fff0a8", f.aa(f.ell(s * .235, .15, .195, .2)) * .9)
            f.eye(s, .23, .15, .15, .165, "#3b8f6a", (-.012 * s, -.025), .36 if s > 0 else .26, .02, .05 * s, .62, .024, "#f5b81f", .04, .55)
            f.glow(s * .42, -.04, .13, .1, "#ff7b1c", .45)
        f.stroke([(.09, .36), (.23, .45), (.4, .38)], [.02, .036, .01], "#8a4a10", .02)
        f.stroke([(-.08, .31), (-.23, .34), (-.4, .34)], [.022, .034, .01], "#8a4a10", .02)
    c.head(2.14, .6, .54, .58, .63, draw, 2.3, 2.35, 1.1, color=yellow, neck=(1.4, .19))
    path = [(0, -.38, 1.97), (0, -.58, 1.965), (0, -.76, 1.93), (0, -.93, 1.91), (0, -1.08, 1.915), (0, -1.19, 1.935), (0, -1.25, 1.95)]
    c.tube("Head", path, [.3, .31, .25, .25, .3, .23, .09], bill("#ff8a14", "#d9560a", True), 24, flat=.42, up=(0, 0, 1), bump=1, scale=1.8)
    low = [(0, -.38, 1.8), (0, -.6, 1.765), (0, -.8, 1.75), (0, -.99, 1.76), (0, -1.09, 1.775)]
    c.tube("Head", low, [.25, .23, .2, .2, .08], bill("#ea6c0c", "#b84706", False), 18, flat=.34, up=(0, 0, 1), scale=1.4)
    c.tube("Head", [(-.27, -.5, 1.905), (-.22, -.66, 1.855), (-.1, -.8, 1.842), (.06, -.83, 1.845), (.17, -.74, 1.868), (.25, -.58, 1.93),
                    (.285, -.5, 1.975)], [.012, .02, .022, .022, .02, .018, .012], plain("#5a1e08"), 7)
    if not dressed:
        c.nude(1.56, ak, 1.3, lk, 1.44, (.33, -1.82, .86, .5, .34), hand=.18)
        return c
    c.hands(.18)
    lock = strand("#ffd42a", "#fff6a8", "#e89a0c")
    c.on("hair")
    r = np.random.default_rng(3)
    for s in (1, -1):
        for k, hz in enumerate((-.12, -.34, -.54)):
            p, nrm = c.head_point(s * (1.45 + .05 * k), 2.14 + .63 * hz, -.02)
            for j in range(3):
                way = nrm * .8 + np.array((0, .25 * j, -.25 - .2 * k))
                c.clump(p + (0, .07 * j - .05, 0), way, .25 + .04 * r.random(), .09, .5, .4, "tuft", lock)
    for i in range(10):
        az = math.pi + (i - 4.5) * .22
        p, nrm = c.head_point(az, 2.14 - .63 * .3, -.02)
        c.clump(p, nrm * .7 + np.array((0, 0, -.6)), .3, .11, .6, .4, "tuft", lock)
    for i, (x, ln) in enumerate(((.16, .34), (.25, .44), (.34, .3))):
        c.clump((x, -.12 + .05 * i, 2.71 - .06 * i), (.55 + .2 * i, -.3 + .2 * i, .8), ln, .085, .9, .45, "tuft", lock, up=(0, -1, .3))
    c.on("crown")
    crown(c, np.array((-.17, .04, 2.68)), .24, -.34)

    purple, deep = "#5b33a8", "#43237f"
    c.on("hoodie")
    c.torso(-.14, 1.5, .1, cloth(purple, deep, pocket=True, seed=4, folds=1.3, rib=.15, graphics=[(pond_art(), 0, .56, .74), (words(["BREAD", "WINNER"], "#ffd23c", "#fff3cf"), "back", .42, .82)]),
            18, 32, flare=lambda t: .05 * math.exp(-((t - .16) / .12) ** 2))

    def stripe(q, col):
        for k in (0, 1):
            col = over(col, "#ffd23c", q.aa(np.abs(q.Y - q.L * .2 - .13 * k) - .035))
        return col
    c.limb("Arm", -.14, 1.18, [(-.14, .09, .1), (.02, .2, .21), (.55, .18, .19), (.95, .23, .24), (1.06, .21, .22), (1.18, .11, .12)],
           sleeve(purple, deep, 6, 1.5, .13, stripes=stripe), off=.05, rings=18, segs=18, bump=1.3)
    hood_down(c, 1.46, .5, purple, seed=2, fat=.2)
    drawstrings(c, 1.34, .2, .38, "#fff3cf")

    c.trousers(.04, [(-.2, .25, .29), (.15, .27, .31), (.64, .25, .29), (1.0, .28, .33), (1.28, .32, .37, -.02), (1.4, .29, .34, -.02)], 1.4,
               jeans_hip("#3f6da8", "#a9c9ea", "#e0a645", "#3a2418", seed=8), jeans_leg("#3f6da8", "#a9c9ea", "#e0a645", .46, rips=1, seed=11, stack=1.4),
               rings=22, segs=20)
    c.sneakers(.34, -1.82, 1.1, .64, .62, dict(sole="#fff8e8", upper="#fdfaf3", toe="#ff9a1f", panel="#ff8a14", stripe="#5b33a8", lace="#ffd23c",
                                               tongue="#ffd23c", tread="#ff8a14"))
    low_pt = c.chain(1.47, .37, .22, .045)
    c.medal(low_pt + (0, 0, -.12), .15, loaf_art(), piece="chain")
    return c


# -------------------------------------------------------------------- buff bruno
def lines(x, z, pts, w):
    best = np.full(x.shape, 9.0)
    for (ax, az), (bx, bz) in zip(pts, pts[1:]):
        t = np.clip(((x - ax) * (bx - ax) + (z - az) * (bz - az)) / ((bx - ax) ** 2 + (bz - az) ** 2), 0, 1)
        best = np.minimum(best, np.hypot(x - ax - (bx - ax) * t, z - az - (bz - az) * t))
    return np.exp(-(best / w) ** 2)


def physique(q):
    """Height in studs and a cavity mask for Bruno's torso."""
    x, z = q.P[..., 0], q.P[..., 2]
    front = ss(.05, .55, -q.N[..., 1])
    back = ss(.05, .55, q.N[..., 1])
    h, cav = q.zero.copy(), q.zero.copy()
    wob = .012 * np.sin(x * 17)
    for s in (1, -1):
        r = mound(x, z, s * .46, 1.27, .47, .31, .12 * s, 2.6)
        h += .1 * dome(r, .45) * front
        cav += np.exp(-((r - 1.02) / .09) ** 2) * ss(1.34, 1.12, z) * front
        for zz, w in ((.82, .15), (.6, .14), (.38, .13)):
            r = mound(x, z, s * .14, zz + .012 * s, .128, .11, 0, 3)
            h += .05 * dome(r, .5) * front
            cav += .7 * np.exp(-((r - 1.04) / .14) ** 2) * front
        for i in range(3):  # serratus fingers
            r = mound(x, z, s * (.56 - .05 * i), .9 - .17 * i, .15, .05, -.55 * s)
            h += .03 * dome(r) * front
            cav += .5 * np.exp(-((r - 1.05) / .25) ** 2) * front
        ob = lines(x, z, [(s * .5, .66), (s * .34, .34), (s * .13, .1)], .024)
        h -= .022 * ob * front
        cav += .6 * ob * front
        r = mound(x, z, s * .55, 1.02, .42, .55, -.45 * s)
        h += .08 * dome(r) * back
        cav += .6 * np.exp(-((r - 1.0) / .09) ** 2) * back
        r = mound(x, z, s * .3, 1.45, .3, .24, .5 * s)
        h += .05 * dome(r) * back
        r = mound(x, z, s * .34, 1.66, .34, .13, -.45 * s)
        h += .055 * dome(r)
    mid = np.exp(-((x - wob * .3) / .026) ** 2)
    h -= .035 * mid * ss(1.62, 1.5, z) * ss(.14, .3, z) * (front + back)
    cav += mid * ss(1.55, 1.45, z) * ss(.2, .35, z) * (front * .8 + back * .6)
    navel = np.exp(-(mound(x, z, 0, .16, .028, .036) ** 4))
    h -= .03 * navel * front
    cav += navel * front
    return h, np.clip(cav, 0, 1)


def vein(x, z, pts, seed=0):
    r = np.random.default_rng(seed)
    path = [pts[0]]
    for (ax, az), (bx, bz) in zip(pts, pts[1:]):
        for t in (.33, .66, 1):
            j = r.normal(0, .018, 2) if t < 1 else (0, 0)
            path.append((ax + (bx - ax) * t + j[0], az + (bz - az) * t + j[1]))
    return lines(x, z, path, .011)


def muscle_skin(tone, blush):
    def extra(q, col, h):
        dh, cav = physique(q)
        x, z = q.P[..., 0], q.P[..., 2]
        front = ss(.2, .6, -q.N[..., 1])
        col = over(col, rgb(tone) * np.array((.66, .52, .5)), cav * .55)
        col = over(col, "#ffd9b0", np.clip(dh * 6 - .2, 0, 1) * .3)
        v = np.zeros_like(x)
        for s in (1, -1):
            v = np.maximum(v, vein(x, z, [(s * .8, 1.5), (s * .55, 1.38), (s * .42, 1.45), (s * .3, 1.38)], 3 + s))
            v = np.maximum(v, vein(x, z, [(s * .1, .12), (s * .2, .3), (s * .3, .36)], 8 + s))
        col = over(col, "#8a5f74", v * front * .3)
        col = over(col, blush, np.exp(-((z - 1.3) / .25) ** 2) * front * .1)
        return col, h + dh + v * front * .016
    return skin(tone, blush, extra, amount=.35)


def arm_skin(tone, blush):
    def paint(q):
        def extra(q, col, h):
            d = q.Y - .3
            a = q.X / q.C * 2 * math.pi
            x = q.X
            delt = np.exp(-((d - .35 + .13 * np.cos(a)) / .026) ** 2)
            bic = np.zeros_like(x)
            for off in (-.23, .23):
                bic = np.maximum(bic, np.exp(-((q.dx(off * q.W)) / .024) ** 2) * ss(.3, .42, d) * ss(.8, .66, d))
            elbow = np.exp(-((d - .8 - .03 * np.cos(a * 2)) / .022) ** 2)
            fore = np.exp(-((q.dx(.1 * q.W) - .05 * np.sin(d * 7)) / .02) ** 2) * ss(.88, 1.0, d) * ss(1.45, 1.25, d)
            cav = np.clip(delt + .8 * bic + .5 * elbow + .7 * fore, 0, 1)
            v = np.maximum(vein(x, d, [(.02, .42), (-.06, .55), (.03, .68), (-.02, .84), (.08, 1.0), (.0, 1.18), (.05, 1.4)], 5),
                           vein(x, d, [(-.02, .84), (-.14, .98), (-.12, 1.14), (-.18, 1.3)], 9))
            v = np.maximum(v, vein(x, d, [(.03, .2), (.16, .3), (.14, .42)], 2))
            col = over(col, rgb(tone) * np.array((.68, .54, .52)), cav * .5)
            col = over(col, "#7d6688", v * .42)
            return col, h - cav * .022 + v * .026
        return skin(tone, blush, extra, amount=.35)(q)
    return paint


def dumbbell(c, s):
    c.on("dumbbell")
    part = ("Left" if s > 0 else "Right") + "Hand"
    o, d, _, end, _ = c.limbs[("Left" if s > 0 else "Right") + "Arm"]
    inward = V((0, 1, 0)).cross(d)
    if s < 0:
        inward = -inward
    g = np.array(o + d * (end + .29) + inward * .07)
    Y = np.array((0, 1, 0.0))
    c.tube(part, [g + Y * t for t in np.linspace(-.42, .42, 7)], .055, metal("#c3c9d6"), 10, share="dbbar")

    def iron(q):
        q.gloss = .4
        col = weave(q, "#2b2d38", .06)
        col = over(col, "#e23b35", q.aa(np.abs(q.v - .5) * q.L - .07))
        return col, q.noise(.05, .05, 2) * .006
    for k in (1, -1):
        for off, rad, th in ((.38, .27, .13), (.51, .2, .1)):
            p = g + Y * off * k
            c.tube(part, [p - Y * th / 2, p - Y * th / 2 + Y * .015, p + Y * th / 2 - Y * .015, p + Y * th / 2], [rad * .84, rad, rad, rad * .84],
                   iron, 6, share="plate" + str(rad), scale=1.4)
        c.ball(part, g + Y * .58 * k, (.085, .05, .085), metal("#dfe3ea"), 10, 6, share="dbcap")
    c.on("body")


def buff_bruno(dressed):
    tone, blush = "#d99467", "#c05a44"
    c = Figure("buff-bruno", dressed, tone, blush, 210)
    keys = [(-.35, .4, .3, .32, 2.6), (-.05, .44, .32, .34, 2.6), (.28, .43, .31, .31, 2.4), (.65, .65, .43, .41, 2.4), (1.05, .93, .55, .53, 2.5),
            (1.4, 1.04, .55, .56, 2.5), (1.68, .8, .44, .52, 2.3), (1.95, .32, .3, .34, 2)]
    c.set_torso(keys, .55, 1.95, .2)
    c.set_limb("Arm", (1.1, 0, 1.46), .36, .8, 1.5, .16)
    c.set_limb("Leg", (.25, 0, -.14), .04, .52, 1.04, .12)
    ak = [(-.3, .1, .11), (-.16, .31, .33), (.04, .42, .43), (.24, .36, .37), (.34, .29, .31), (.55, .37, .4), (.8, .23, .24), (1.02, .3, .29),
          (1.28, .21, .2), (1.5, .14, .15), (1.66, .14, .15)]
    lk = [(-.2, .19, .21), (.1, .2, .22), (.52, .12, .13), (.72, .145, .17), (1.04, .085, .095), (1.2, .085, .095)]

    def draw(f):
        jaw = ss(-.14, -.26, f.z)
        f.ink("#7a4a3c", jaw * (.12 + .3 * (f.c.noise(.012, .012, 5) > .6)))
        for s in (1, -1):
            f.eye(s, .175, .03, .1, .092, "#6b4a2a", (-.006 * s, 0), .42, .06, .2 if s > 0 else .1, .55, .018, tone, .03)
            f.stroke([(s * .045, .13 + .02 * (s < 0)), (s * .17, .19 + .03 * (s > 0)), (s * .31, .17 + .02 * (s > 0))], [.038, .042, .016], "#2a150c", .025)
        f.stroke([(-.015, .12), (-.005, .17)], [.007, .002], rgb(tone) * .6)
        f.mouth(.02, -.265, .27, .0, -.1, .42, .25, .03, gap=0)
        f.stroke([(-.02, -.39), (0, -.4), (.02, -.39)], [.005, .009, .005], rgb(tone) * .6)
    c.head(2.42, .46, .44, .46, .5, draw, 2.9, 2.9, 1.06, neck=(1.75, .3))
    c.ears(2.4, .12)
    c.nose(2.33, (.095, .095, .08))
    if not dressed:
        c.torso(-.3, 1.92, 0, lambda q: _trunks(muscle_skin(tone, blush), q), 22, 32, rim=(False, False))
        c.limb("Arm", -.3, 1.6, ak, arm_skin(tone, blush), rings=14, segs=16, rim=(False, False))
        # the thighs are wider than the hips, so they need the trunks too or bare skin cuts into them
        c.limb("Leg", -.2, 1.2, lk, lambda q: _trunks(skin(tone, blush), q, q.aa(-.31 - q.P[..., 2])), rings=12, segs=14, rim=(False, False))
        c.hands(.25)
        c.barefoot(.3, -1.45, .66, .36, .28)
        return c
    c.torso(.02, 1.92, 0, muscle_skin(tone, blush), 34, 44, rim=(False, False))
    c.limb("Arm", -.3, 1.6, ak, arm_skin(tone, blush), rings=28, segs=22, rim=(False, False))
    c.limb("Leg", .2, 1.12, lk, skin(tone, blush), rings=12, segs=14, rim=(False, False))
    c.hands(.25)

    c.on("tank")
    n = 48
    a = ring_angles(n)
    az = np.abs((a + math.pi / 2 + math.pi) % (2 * math.pi) - math.pi)  # 0 front, pi back
    top = np.interp(az, [0, .22, .48, .66, .95, 1.4, 1.9, 2.4, 2.75, 3.15], [.98, 1.1, 1.45, 1.45, 1.05, .62, .7, 1.15, 1.05, 1.0])
    rows = []
    zs_t = np.linspace(0, 1, 24)
    for t in np.concatenate([zs_t, [1.0]]):
        z = .1 + (top - .1) * t
        off = .032 if len(rows) < len(zs_t) else -.02
        rows.append(np.stack([c.torso_ring(zz, off, n)[i] for i, zz in enumerate(z)]))

    def rib(q):
        dh, cav = physique(q)
        r = np.sin(q.X * 2 * math.pi / .055)
        col = weave(q, "#f4f1ea", .03) * (1 + .045 * r)[..., None]
        col = col * (1 - .2 * cav)[..., None]
        edge = (q.v > .93) | (q.v < .045)
        col = over(col, "#d7263d", edge * 1.0)
        logo = words(["IRON", "NOODLE"], "#d7263d", "#2b2d38", arch=.06)
        im, al = q.stamp(logo, 0, q.L * .47, .56)
        # fill the grooves under the logo so they do not cut the letters; never lower, or the abs poke through
        calm = ss(1.3, .9, mound(q.P[..., 0], q.P[..., 2], 0, .52, .34, .22, 0, 4)) * (q.N[..., 1] < 0)
        col, h = over(col, im, al), np.maximum(dh, .056 * calm) + r * .004 + al * .004
        im, al = q.stamp(words(["NO SKIP", "ARM DAY"], "#2b2d38"), q.W / 2, q.L * .55, .62)
        return over(col, im, al), h + edge * .012
    c.surf("LowerTorso", rows, rib, splits=((9, "UpperTorso"),), tag=("torso", list(np.linspace(.1, 1.2, 25)), None))
    tree = c.bvh(TORSO)
    for s in (1, -1):
        pts = []
        for z in np.linspace(1.4, 1.74, 5):
            pts.append(np.array(c.front(s * .46, z, tree=tree)) + (0, -.025, 0))
        for yy in (-.2, .0, .2):
            hit = tree.ray_cast(V((s * .46, yy, 5)), V((0, 0, -1)))[0]
            pts.append(np.array(hit) + (0, 0, .025))
        for z in np.linspace(1.74, 1.1, 6):
            pts.append(np.array(c.front(s * .46, z, back=True, tree=tree)) + (0, .025, 0))
        c.tube("UpperTorso", pts, .075, plain("#d7263d", .1, .06), 8, flat=.3, up=(0, 1, .2))

    def shorts(q):
        h = drape(q, 16, .5, .4, .045, .02, .1, .9, seed=4)
        col = weave(q, "#1f56c4", .06)
        return col, h

    def short_leg(q):
        h = drape(q, 12, .6, .35, .04, .016, .1, .8, seed=5)
        col = weave(q, "#1f56c4", .06)
        x = q.dx(q.side * q.W * .25)
        for off in (-.045, .045):
            col = over(col, "#ffffff", q.aa(np.abs(x - off) - .022))
        hem = ss(-.008, .008, q.Y - q.L + .08)
        col = over(col, "#ffffff", hem)
        return col, h + hem * .014

    def waist(q):
        col, h = shorts(q)
        m = ss(-.008, .008, q.Y - q.L + .13)
        r = np.sin(q.X * 2 * math.pi / .04)
        col = over(col, rgb("#f4f1ea") * (1 + .08 * r[..., None]), m)
        col = over(col, "#d7263d", q.aa(np.abs(q.Y - q.L + .065) - .022))
        for s in (1, -1):
            d, _ = q.seg(s * .02, q.L - .13, s * .09, q.L - .32)
            col = over(col, "#f4f1ea", q.aa(d - .018))
        return col, h * (1 - m) + m * (.012 + .004 * r)
    c.trousers(.14, [(-.2, .21, .24), (.1, .235, .26), (.4, .22, .245)], .4, waist, short_leg, rings=9, segs=20, rim=(False, True))

    def sock(q):
        r = np.sin(q.X * 2 * math.pi / .045)
        col = weave(q, "#f7f5ee", .05) * (1 + .06 * r)[..., None]
        for y, color in ((.07, "#d7263d"), (.15, "#1f56c4")):
            col = over(col, color, q.aa(np.abs(q.Y - y) - .025))
        return col, r * .007 + stacks(q, q.L * .75, .06, .022, 5)
    c.on("socks")
    c.limb("Leg", .66, 1.14, [(.66, .175, .2), (.75, .17, .195), (1.04, .115, .125), (1.18, .11, .12)], sock, rings=10, segs=16, rim=(True, True))
    c.sneakers(.31, -1.45, .76, .48, .5, dict(sole="#ffffff", upper="#d7263d", toe="#d7263d", panel="#f4f1ea", stripe="#1f56c4", lace="#ffffff",
                                             tongue="#1f56c4", tread="#2b2d38"))
    c.on("wristbands")
    c.limb("Arm", 1.33, 1.52, [(1.33, .215, .205), (1.52, .165, .175)], sock_band, rings=5, segs=18, rim=(True, True))
    c.on("headband")

    def sweat(q):
        r = np.sin(q.X * 2 * math.pi / .04)
        col = weave(q, "#d7263d", .07) * (1 + .07 * r)[..., None]
        for v in (.17, .3):
            col = over(col, "#f7f5ee", q.aa(np.abs(q.v - v / 1.0) * q.L - .012))
        return col, r * .005
    band(c, "Head", 2.6, 2.76, lambda z, o: c.head_ring(z, ring_angles(30), o + .012), sweat, 6)
    for k, (dx, ln) in enumerate(((0, .36), (.09, .29))):
        p, _ = c.head_point(math.pi - .35 + dx, 2.66, .06)
        c.tube("Head", [p, p + (.08 + dx, .12, -.07), p + (.14 + dx, .17, -ln)], [.05, .06, .04], sweat, 7, flat=.3, share="tail", up=(0, 1, 0))

    c.on("hair")
    a = ring_angles(26)
    front = .5 - .5 * np.sin(a)
    P = []
    for q in (0, .25, .5, .75, .95):
        lo = np.where(front > .5, .5, -.15 + 1.3 * front)
        z = 2.42 + .5 * (lo + (.97 - lo) * q)
        P.append(np.stack([c.head_ring(zz, np.array([aa]), .02)[0] for zz, aa in zip(z, a)]) + (0, 0, .05 * q ** 3))
    top_ = P[-1].mean(0)
    P += [top_ + (P[-1] - top_) * k + (0, 0, dz) for k, dz in ((.65, .03), (.06, .04))]

    def buzz(q):
        n = q.noise(.014, .03, 4)
        return weave(q, "#2c170d", .12) * (.7 + .7 * n)[..., None], n * .018
    c.surf("Head", P, buzz, kind="solid", bump=.5)
    r = np.random.default_rng(2)
    lock = strand("#3b2012", "#7a4a2a", "#1a0c06")
    for i in range(9):
        x = (i - 4) * .06
        c.clump((x, -.3 + .02 * abs(i - 4), 2.86), (x * .5 + .15, -.5, .8), .26 + .05 * r.random(), .07, 1.3, .5, "quiff", lock, up=(0, -1, .5))
    c.on("moustache")
    y = c.head_point(0, 2.24)[0][1]
    for s in (1, -1):
        pts = [(s * .0, y - .065, 2.245), (s * .09, y - .065, 2.235), (s * .19, y - .02, 2.195), (s * .285, y + .045, 2.19), (s * .34, y + .075, 2.235),
               (s * .33, y + .065, 2.28)]
        c.tube("Head", pts, [.055, .062, .048, .032, .02, .006], strand("#331b0e", "#6b3f22", "#1a0c06"), 9, flat=.7, up=(0, 0, 1), share="stache")
    dumbbell(c, -1)
    return c


def _trunks(painter, q, m=None):
    col, h = painter(q)
    m = q.aa(q.P[..., 2] - .12) if m is None else m
    return over(col, weave(q, "#2b2c36", .04), m), h * (1 - m) + m * .012


def sock_band(q):
    r = np.sin(q.X * 2 * math.pi / .035)
    col = weave(q, "#1f56c4", .08) * (1 + .08 * r)[..., None]
    col = over(col, "#f7f5ee", q.aa(np.abs(q.v - .5) * q.L - .028))
    return col, r * .006


# -------------------------------------------------------------------- cone carl
def reflective(c, col, h, mask):
    cell = ((np.abs(((c.X + c.Y) / .045) % 1 - .5) + np.abs(((c.X - c.Y) / .045) % 1 - .5)))
    silver = rgb("#cdd6e0") * (.86 + .22 * cell)[..., None] + (c.noise(.25, .25, 6) - .5)[..., None] * .18
    return over(col, np.clip(silver, 0, 1), mask), h + mask * (.014 + cell * .002)


ORANGE = "#ff5f12"


def cone_radius(z):
    return np.interp(z, [1.52, 1.64, 1.8, 3.34, 3.44, 3.48], [.66, .72, .69, .2, .17, .12])


def cone_carl(dressed):
    tone, blush = "#e2a076", "#c8604a"
    c = Figure("cone-carl", dressed, tone, blush, 215)
    keys = [(-.45, .46, .34, .36, 2.6), (-.1, .48, .36, .38, 2.6), (.4, .47, .34, .36, 2.6), (.85, .58, .38, .39, 2.7), (1.2, .64, .37, .39, 2.7),
            (1.42, .5, .31, .34, 2.4), (1.58, .24, .22, .24, 2)]
    c.set_torso(keys, .42, 1.55, .16)
    c.set_limb("Arm", (.66, 0, 1.22), .25, .66, 1.24, .14)
    c.set_limb("Leg", (.28, 0, -.22), .04, .78, 1.55, .14)
    ak = [(-.16, .09, .1), (0, .19, .2), (.25, .18, .19), (.66, .14, .15), (1.24, .11, .115), (1.4, .11, .115)]
    lk = [(-.2, .23, .25), (.2, .23, .26), (.78, .16, .17), (1.55, .12, .13), (1.7, .12, .13)]
    c.h = (2.3, .5, .5, .5, .9, 2, 2, 1)

    def draw(f):
        x, z = f.c.P[..., 0], f.c.P[..., 2]
        seamline = np.exp(-((np.abs(x) - .0) / .008) ** 2) * (f.c.P[..., 1] > 0)
        f.col = f.col * (1 - .2 * seamline)[..., None]
        scuff = np.clip((f.c.noise(.14, .05, 31, 2) - .66) * 3.5, 0, 1)
        f.col = over(f.col, "#ffc29a", scuff * .55)
        f.col = over(f.col, "#6a2c14", np.clip((f.c.noise(.1, .1, 8, 3) - .62) * 2.4, 0, 1) * ss(2.1, 1.6, z) * .6)
        for z0, z1 in ((2.7, 3.02), (1.73, 1.9)):
            m = f.c.aa(np.maximum(z0 - z, z - z1))
            f.col, f.h = reflective(f.c, f.col, f.h, m)
            for e in (z0, z1):
                f.col = over(f.col, "#8a2f06", f.c.aa(np.abs(z - e) - .012) * .7)
        for s in (1, -1):
            f.eye(s, .18, .1, .125, .14, "#3a2a20", (-.015 * s, -.01), .1 if s > 0 else .2, .03, .02, .62, .022, "#f4752a", .04, .6)
            f.glow(s * .33, -.09, .09, .06, "#d8201a", .55)
        f.stroke([(.06, .29), (.18, .355), (.31, .31)], [.022, .036, .012], "#3a1406", .015)
        f.stroke([(-.06, .27), (-.18, .3), (-.3, .27)], [.022, .036, .012], "#3a1406", .015)
        f.mouth(0, -.16, .36, .0, -.17, .32, .5, .018, gap=.035)
        a, b = f.x - .31, f.z + .02
        for rot in (.6, -.6):
            u, v = a * math.cos(rot) + b * math.sin(rot), b * math.cos(rot) - a * math.sin(rot)
            m = f.aa(np.maximum(np.abs(u) - .075, np.abs(v) - .022))
            f.ink("#f3cf9a", m)
            f.h = f.h + m * f.mask * .012

    def shell_(q):
        col, h = weave(q, ORANGE, .03), q.zero.copy()
        f = Face(q, col, 2.3)
        draw(f)
        q.gloss = .22
        return f.col, f.h
    a = ring_angles(34)
    zs = np.concatenate([np.linspace(1.52, 1.8, 5), np.linspace(1.86, 3.34, 22), [3.42, 3.48]])
    P = [np.stack([cone_radius(z) * np.cos(a), cone_radius(z) * np.sin(a), np.full(34, z)], 1) for z in zs]
    c.surf("Head", P, shell_, kind="solid", scale=1.7)

    def plate(q):
        col = weave(q, "#e84e08", .05)
        col = over(col, "#3a2018", np.clip((q.noise(.15, .06, 12, 2) - .62) * 3, 0, 1) * .5)
        q.gloss = .2
        return col, q.noise(.04, .04, 3) * .008
    base = [(z, w) for z, w in ((1.44, .68), (1.46, .74), (1.55, .74), (1.57, .7))]
    P = [np.stack([w * np.sign(np.cos(a)) * np.abs(np.cos(a)) ** .3, w * .92 * np.sign(np.sin(a)) * np.abs(np.sin(a)) ** .3, np.full(34, z)], 1)
         for z, w in base]
    c.surf("Head", P, plate, kind="solid")
    c.tube("Head", [(.14 * math.cos(k), .14 * math.sin(k), 3.485) for k in np.linspace(0, 2 * math.pi, 20, endpoint=False)], .045,
           plain("#ff7a30", .3), 8, closed=True)
    c.ball("Head", (0, 0, 3.478), (.12, .12, .012), plain("#2a0c02"), 16, 5)
    c.tube("Head", [(0, .02, 1.3), (0, .02, 1.5)], .19, plain("#e84e08", .1), 12)
    if not dressed:
        c.nude(1.62, ak, 1.36, lk, 1.7, (.34, -2.1, .92, .48, .36), hand=.19)
        return c
    glove = plain("#4a4f5c", .1, .1, lambda q, col, h: (over(col, "#ffb31c", (np.sin(q.Y * 2 * math.pi / .09) > .6) * .8), h))
    c.hands(.2, glove)

    c.on("shirt")
    c.torso(-.02, 1.5, .03, cloth("#3b3f4a", "#2b2e37", folds=.9, seed=3, rib=0, top_rib=.08,
                                  graphics=[(words(["ROAD", "WORKS", "ON ME"], "#ffd21e"), 0, .62, .6)]), 14, 28)

    def hivis(extra_bands):
        def extra(q, col, h):
            for y in extra_bands(q):
                m = q.aa(np.abs(q.Y - y) - .07)
                col, h = reflective(q, col, h, m)
                for e in (-.085, .085):
                    col = over(col, "#ff7a12", q.aa(np.abs(q.Y - y - e) - .016))
            return col, h
        return extra
    lime = "#c9f000"
    coat = puffer(lime, .27, 3, .35, trim=("#2b2e37", .09), zipper=[-.045], tall=.065, extra=hivis(lambda q: (q.L * .38,)))
    c.on("jacket")
    c.coat(.0, 1.42, .15, coat, 26, 27, gap=lambda t: .42 + .22 * t, thick=.09, flare=lambda t: .035 * math.sin(t * math.pi), bump=1)
    c.limb("Arm", -.16, 1.2, ak, puffer(lime, .27, 5, .35, trim=("#2b2e37", .08), tall=.06, extra=hivis(lambda q: (q.L * .7,))), off=.07,
           rings=24, segs=18, bump=1)
    n = 20
    a = np.linspace(-.75, math.pi + .75, n)
    lift_ = np.clip(np.sin(a), 0, 1)
    pts = np.stack([.45 * np.cos(a), .06 + .43 * np.sin(a), 1.39 + .1 * lift_], 1)
    c.tube("UpperTorso", pts, .09 + .06 * np.sin(np.linspace(0, math.pi, n)), puffer("#2b2e37", .3, 8, .3, tall=.03), 10, bump=1)

    tan, light = "#8a5a2c", "#c89558"

    def knee(q, col, h):
        L, W = q.L, q.W
        d = q.box(0, L * .5, W * .36, L * .27, .05)
        h = panel(q, h, d, .026)
        col = over(col, rgb(tan) * (.82 + .3 * q.noise(.05, .05, 5))[..., None], q.aa(d))
        for off in (-.02, -.05):
            col = over(col, "#f0c274", q.aa(np.abs(d - off) - .006) * (((q.X + q.Y) % .05) < .034))
        for x in (-.15, .15):
            for y in (-.12, .12):
                col, h = snap(q, col, h, x * W, L * .5 + y * L, .024, "#c98a3c")
        loop = q.box(q.side * W * .28, L * .36, .06, L * .14, .02)
        h = panel(q, h, loop, .022)
        col = col * (1 - .3 * np.exp(-(np.abs(loop) / .012) ** 2))[..., None]
        return col, h
    c.trousers(.08, [(-.2, .25, .28), (.15, .27, .3), (.78, .22, .25), (1.2, .23, .26), (1.46, .25, .29), (1.58, .22, .25)], 1.58,
               jeans_hip(tan, light, "#f0c274", seed=4), jeans_leg(tan, light, "#f0c274", .5, patch=knee, seed=9, stack=1.3), rings=24, segs=20)

    look = dict(sole="#3a261a", upper="#d99a3e", toe="#c07f2c", panel="#b4742a", stripe="#4a2c18", lace="#ffd21e", tongue="#8a5a2a", tread="#201610")
    c.sneakers(.35, -2.1, 1.08, .64, .7, look)
    c.on("shoes")

    def shaft(q):
        h = stacks(q, q.L * .55, .06, .03, 5)
        col = weave(q, "#d99a3e", .08) * (1 + (q.noise(.12, .12, 4, 2) - .5) * .25)[..., None]
        m = q.aa(.1 - q.Y)
        col = over(col, "#6b4222", m)
        col, h = stitch(q, col, h, -q.W / 2, .14, q.W / 2, .14, "#ffe2a8", True)
        return col, h + m * .03
    c.limb("Leg", 1.36, 1.66, [(1.36, .2, .22), (1.66, .18, .2)], shaft, rings=7, segs=18, rim=(True, True))

    c.on("belt")

    def leather(base):
        def paint(q):
            col = weave(q, base, .06) * (1 + (q.noise(.1, .1, 7, 3) - .5) * .4)[..., None]
            h = q.noise(.03, .03, 9) * .006
            for y in (.035, q.L - .035):
                col, h = stitch(q, col, h, -q.W / 2, y, q.W / 2, y, "#f0c274")
            q.gloss = .12
            return col, h
        return paint
    band(c, "LowerTorso", -.07, .13, lambda z, o: c.torso_ring(z, .12 + o * .7, 32), leather("#5a3418"), 6)
    y = c.torso_ring(.02, .17, 32)[:, 1].min()
    c.ball("LowerTorso", (0, y - .01, .03), (.13, .03, .11), metal("#c9ced8"), 16, 7, n=5)
    c.ball("LowerTorso", (0, y - .035, .03), (.075, .02, .058), plain("#3a2010"), 12, 6, n=5)
    for s in (1, -1):
        px, py = s * .48, -.33

        def pouch(q, s=s):
            col, h = leather("#7a4a22")(q)
            x, z = q.P[..., 0] - px, q.P[..., 2] + .18
            front = q.N[..., 1] < -.35
            flap = q.aa(.06 - z) * front
            col = over(col, rgb("#5a3418") * (.85 + .3 * q.noise(.05, .05, 2))[..., None], flap)
            col = over(col, "#f0c274", q.aa(np.abs(z - .085) - .006) * front * ((x % .045) < .03))
            d = np.hypot(x, z - .07) - .028
            col = over(col, "#e4c07a", q.aa(d) * front)
            return col, h + flap * .018 + q.aa(d) * front * .012
        c.ball("LowerTorso", (px, py, -.17), (.17, .11, .21), pouch, 18, 12, n=3.6, bump=1, scale=1.4)
    for i, col_ in enumerate(("#e23b35", "#1f7ae0", "#ffd21e")):
        x = -.56 + .08 * i
        c.tube("LowerTorso", [(x, -.33, .0), (x - .01, -.34, .16)], [.028, .028], plain(col_, .4), 7)
        c.tube("LowerTorso", [(x - .01, -.34, .15), (x - .012, -.342, .28)], [.012, .006], metal("#c9ced8"), 6)

    def tape(q):
        col = weave(q, "#ffd21e", .03)
        d = np.hypot(q.P[..., 0] - .2, q.P[..., 2] + .06) - .065
        col = over(col, "#23232b", q.aa(d))
        col = over(col, "#c9ced8", q.aa(np.abs(d + .03) - .008))
        q.gloss = .4
        return col, q.aa(d) * .012
    c.ball("LowerTorso", (.2, y - .045, -.06), (.11, .075, .11), tape, 18, 10, n=3.4, scale=1.6)
    hx, hy = .66, -.12
    c.tube("LowerTorso", [(hx, hy, .12), (hx + .03, hy, -.3), (hx + .05, hy, -.52)], [.035, .038, .042], plain("#c98a4a", .2, .12), 8)
    c.tube("LowerTorso", [(hx + .042, hy, -.36), (hx + .056, hy, -.55)], [.052, .056], plain("#23232b", .15), 8)
    c.tube("LowerTorso", [(hx, hy - .16, .15), (hx, hy - .07, .15), (hx, hy + .07, .15), (hx, hy + .17, .12)], [.062, .058, .052, .012],
           metal("#aab2c0"), 8)
    c.on("body")
    return c


# -------------------------------------------------------------------- skater sky
def skateboard(c, x, y, z0, z1, part="RightHand"):
    c.on("skateboard")
    W, T = .56, .07
    zc, half = (z0 + z1) / 2, (z1 - z0) / 2
    n = 26
    a = np.linspace(0, 2 * math.pi, 721)
    outline = np.stack([np.sign(np.cos(a)) * np.abs(np.cos(a)) ** .35 * W / 2, np.sign(np.sin(a)) * np.abs(np.sin(a)) ** .35 * T / 2, 0 * a], 1)
    # even spacing: points bunched at the corners starve the middle of the deck art of texels
    px_, py_, _ = walk(outline, 33)[:-1].T

    def kick(u):
        return -.16 * max(0, abs(u) - .7) ** 2 / .09

    rows = []
    for i in range(n + 1):
        u = -1 + 2 * i / n
        end = max(0, (abs(u) - (1 - W * .55 / half)) / (W * .55 / half))
        w = W / 2 * max(.12, math.sqrt(max(0, 1 - end ** 2)))
        yy = y + kick(u)
        rows.append(np.stack([x + px_ * w / (W / 2), yy + py_, np.full(32, zc + half * u)], 1))

    def deck(q):
        px, pz = q.P[..., 0] - x, q.P[..., 2] - zc
        front = q.N[..., 1] < 0
        ply = (np.sin(q.P[..., 1] * 2 * math.pi / .018) > 0) * 1.0
        col = over(q.flat("#e0b06a"), "#a8642c", ply)
        art_ = over(q.flat("#2a1b52"), "#ff5d8f", q.aa((pz + .35 * half) - .12 * np.sin(px * 11)))
        art_ = over(art_, "#ffb13c", q.aa((pz + .6 * half) - .12 * np.sin(px * 11 + 2)))
        art_ = over(art_, "#35d0c0", q.aa((pz + .8 * half) - .1 * np.sin(px * 9 + 4)))
        r = np.random.default_rng(5)
        for _ in range(26):
            d = np.hypot(px - r.uniform(-.26, .26), pz - r.uniform(0, half * .95)) - r.uniform(.006, .016)
            art_ = over(art_, "#fdf6e3", q.aa(d))
        sun = np.hypot(px, pz - half * .34) - .17
        art_ = over(art_, "#ffe27a", q.aa(sun))
        for s in (1, -1):  # sleepy moon face
            d = np.abs(np.hypot(px - s * .06, pz - half * .34 - .01) - .03) - .007
            art_ = over(art_, "#2a1b52", q.aa(d) * (pz < half * .34 + .01))
        art_ = over(art_, "#2a1b52", q.aa(np.abs(np.hypot(px, pz - half * .34 + .035) - .05) - .007) * (pz < half * .34 - .05))
        t, al = q_stamp(q, words(["SKY HIGH"], "#fdf6e3", "#2a1b52"), px, pz + .06, .48)
        art_ = over(art_, t, al)
        face = q.aa(np.abs(px) - W / 2 + .03)
        col = over(col, art_, face * front)
        grip = weave(q, "#23232b", .1) + (q.grain(.14, 3) > .11)[..., None] * .3
        col = over(col, grip, face * (~front))
        q.gloss = .2
        return col, q.zero
    c.surf(part, rows, deck, kind="solid", scale=1.6, ao=False)
    for u in (-.62, .62):
        zz = zc + half * u
        yf = y - T / 2
        c.ball(part, (x, yf - .04, zz), (.13, .045, .08), metal("#c3c9d6"), 10, 6, n=4, share="truck")
        c.tube(part, [(x - .3, yf - .1, zz), (x + .3, yf - .1, zz)], .03, metal("#aab2c0"), 8, share="axle")
        for s in (1, -1):
            wx = x + s * .24
            c.tube(part, [(wx - .065, yf - .1, zz), (wx - .045, yf - .1, zz), (wx + .045, yf - .1, zz), (wx + .065, yf - .1, zz)],
                   [.07, .095, .095, .07], plain("#35d0c0", .5), 14, share="wheel")
            c.ball(part, (wx + s * .068, yf - .1, zz), (.012, .035, .035), metal("#dfe3ea"), 8, 5, share="hub")
    c.on("body")


def q_stamp(q, img, px, pz, w):
    """Stamp in front-view coordinates, for flat props whose texture wraps around an edge."""
    a = np.asarray(img, float) / 255
    ih, iw = a.shape[:2]
    h = w * ih / iw
    i = np.clip(((.5 - pz / h) * ih).astype(int), 0, ih - 1)
    j = np.clip(((px / w + .5) * iw).astype(int), 0, iw - 1)
    s = a[i, j]
    return s[..., :3], s[..., 3] * ((np.abs(px) < w / 2) & (np.abs(pz) < h / 2))


def cloud_art():
    im, d = art()
    for x, y, r in ((230, 300, 130), (370, 240, 160), (500, 320, 110), (340, 340, 130)):
        d.ellipse((x - r - 20, y - r - 20, x + r + 20, y + r + 20), fill="#2a1b52")
    for x, y, r in ((230, 300, 130), (370, 240, 160), (500, 320, 110), (340, 340, 130)):
        d.ellipse((x - r, y - r, x + r, y + r), fill="#ffffff")
    for x in (290, 430):
        d.ellipse((x - 22, 280, x + 22, 335), fill="#2a1b52")
    d.arc((325, 310, 395, 370), 20, 160, fill="#2a1b52", width=16)
    for x in (245, 475):
        d.ellipse((x - 30, 340, x + 30, 372), fill="#ff8fb0")
    d.polygon([(360, 450), (290, 570), (350, 570), (310, 680), (440, 530), (375, 530), (420, 450)], fill="#ffd23c", outline="#2a1b52", width=12)
    return im


def skater_sky(dressed):
    tone, blush = "#c98d68", "#e0645c"
    c = Figure("skater-sky", dressed, tone, blush, 220)
    keys = [(-.4, .4, .28, .3, 2.6), (-.1, .42, .3, .32, 2.6), (.35, .38, .28, .29, 2.5), (.8, .46, .31, .32, 2.6), (1.12, .5, .3, .32, 2.6),
            (1.32, .38, .26, .28, 2.3), (1.46, .18, .18, .19, 2)]
    c.set_torso(keys, .36, 1.46, .15)
    c.set_limb("Arm", (.52, 0, 1.15), .28, .6, 1.14, .14)
    c.set_limb("Leg", (.24, 0, -.2), .04, .74, 1.48, .14)
    ak = [(-.14, .07, .08), (0, .14, .145), (.6, .1, .105), (1.14, .075, .08), (1.26, .075, .08)]
    lk = [(-.2, .2, .22), (.2, .2, .22), (.74, .13, .14), (1.48, .095, .1), (1.62, .095, .1)]

    def draw(f):
        for s in (1, -1):
            f.eye(s, .21, .0, .135, .145, "#2f9fb0", (-.008, -.012), .26, .02, .06, .6, .024, tone, .07)
            f.glow(s * .34, -.18, .1, .06, "#e85560", .45)
        f.stroke([(.08, .19), (.22, .25), (.36, .22)], [.016, .022, .007], "#3a1c14", .02)
        f.stroke([(-.08, .17), (-.22, .2), (-.36, .19)], [.016, .022, .007], "#3a1c14", .02)
        for i, (x, z) in enumerate(((-.12, -.13), (-.18, -.155), (-.075, -.165), (.11, -.14), (.17, -.12), (.155, -.17), (-.23, -.13), (.22, -.16))):
            f.ink(rgb(tone) * .62, f.aa(np.hypot(f.x - x, f.z - z) - .009))
        f.stroke([(-.025, -.14), (0, -.155), (.03, -.14)], [.004, .01, .004], rgb(tone) * .6)
        f.mouth(.015, -.27, .25, .006, -.085, .4, .45, .035, lip="#c4616a", gap=.022)
    c.head(2.06, .56, .52, .53, .6, draw, 2.45, 2.55, .96, neck=(1.33, .14))
    c.ears(2.0, .13)
    c.nose(1.99, (.07, .075, .058), amount=.8)
    if not dressed:
        c.nude(1.5, ak, 1.2, lk, 1.62, (.3, -2.0, .8, .4, .32), hand=.16, unitard=True)
        return c
    c.hands(.17)

    def stripes_(q, col):
        m = (((q.Y + .03) % .2) < .09) * 1.0
        return over(col, weave(q, "#2a1b52", .04), m)
    c.on("longsleeve")
    c.limb("Arm", .36, 1.17, ak, sleeve("#f4efe2", "#2a1b52", 7, 1.2, .11, stripes=stripes_), off=.035, rings=15, segs=16, bump=1.2)
    c.on("tee")
    teal = "#24b8a8"
    c.torso(-.16, 1.42, .065, cloth(teal, "#1d9488", seed=6, folds=1.4, rib=0, top_rib=.075, graphics=[(cloud_art(), 0, .6, .68), (words(["STAY", "RADICAL"], "#ffffff", "#2a1b52"), "back", .6, .66)]),
            17, 30, flare=lambda t: .07 * (1 - t) ** 2)
    c.limb("Arm", -.13, .48, [(-.13, .08, .09), (0, .17, .175), (.3, .165, .17), (.48, .17, .175)],
           sleeve(teal, seed=8, folds=1.1, rib=0, hem=True, elbow=.3), off=.035, rings=11, segs=18)

    wash, base = "#b9d6f2", "#4a78b8"

    def patches(q, col, h):
        L, W = q.L, q.W
        if q.side > 0:
            return col, h
        d = q.box(-W * .06, L * .68, W * .17, L * .11, .03, .2)
        check = ((np.floor(q.X / .06) + np.floor(q.Y / .06)) % 2)
        col = over(col, over(q.flat("#e8495f"), "#2a1b52", check * .65), q.aa(d))
        col = over(col, "#fdf6e3", q.aa(np.abs(d + .022) - .006) * (((q.X + q.Y) % .05) < .032))
        return col, panel(q, h, d, .016)
    c.trousers(.06, [(-.2, .24, .29), (.2, .26, .32), (.74, .26, .31), (1.15, .31, .36, -.02), (1.48, .36, .42, -.04), (1.62, .33, .38, -.04)], 1.62,
               jeans_hip(base, wash, "#e0a645", "#23232b", seed=12),
               jeans_leg(base, wash, "#e0a645", .48, rips=2, seed=14, stack=1.6, patch=patches), rings=26, segs=20)
    c.sneakers(.31, -2.0, 1.04, .58, .56, dict(sole="#fff8e8", upper="#2a1b52", toe="#2a1b52", panel="#e8495f", stripe="#ffd23c", lace="#fff8e8",
                                              tongue="#e8495f", tread="#c98a4a"))

    c.on("walletchain")
    tree = c.bvh(("LowerTorso", "LeftUpperLeg", "LeftLowerLeg"))

    def side_pt(y, z):
        hit = tree.ray_cast(V((3, y, z)), V((-1, 0, 0)))[0]
        return np.array(((hit.x if hit else .5) + .06, y, z))
    for drop, y0, y1 in ((.66, -.24, .25), (.44, -.18, .2)):
        pts = walk([side_pt(y0 + (y1 - y0) * t, -.04 - drop * math.sin(math.pi * t) ** .8) for t in np.linspace(0, 1, 11)], 22)
        for i, p in enumerate(pts[:-1]):
            t_ = unit(pts[i + 1] - p)
            side_ = unit(np.cross(t_, (1, 0, 0) if i % 2 else (0, 1, 0)))
            ring = [(p + pts[i + 1]) / 2 + t_ * .04 * math.cos(k) + side_ * .026 * math.sin(k) for k in np.linspace(0, 2 * math.pi, 8, endpoint=False)]
            c.tube("LowerTorso", ring, .01, metal("#dfe4ee"), 4, closed=True, share="link")

    c.on("hair")
    cz, rz = c.h[0], c.h[4]
    base_, tip, dark = "#7a3fb0", "#48d6d0", "#2a1445"
    lock = strand(base_, tip, dark)
    a = ring_angles(26)
    front = .5 - .5 * np.sin(a)
    P = []
    for q in (0, .25, .5, .75, .95):
        lo = np.where(front > .5, .42, -.45 + 1.7 * front)
        z = cz + rz * (lo + (.9 - lo) * q)
        P.append(np.stack([c.head_ring(zz, np.array([aa]), .03)[0] for zz, aa in zip(z, a)]))
    top_ = P[-1].mean(0)
    P += [top_ + (P[-1] - top_) * k + (0, 0, dz) for k, dz in ((.6, .03), (.06, .05))]

    def scalp(q):
        s_ = q.noise(.02, .5, 9)
        return weave(q, dark, .08) * (.8 + .6 * s_)[..., None], s_ * .012
    c.surf("Head", P, scalp, kind="solid")
    r = np.random.default_rng(9)
    for layer, (hz, n, ln, off) in enumerate(((.38, 16, 1.28, .09), (.2, 12, 1.05, .1))):
        for i in range(n):
            az = 1.15 + (i + .5) / n * (2 * math.pi - 2.3)
            p, nrm = c.head_point(az, cz + rz * (hz + r.uniform(-.08, .08)), off - .04)
            c.clump(p, nrm * .22 + np.array((0, 0, -1)), ln * r.uniform(.82, 1.1), .14 * r.uniform(.85, 1.2), .25, .42, "hair", lock, n=6)
    for s in (1, -1):
        for j, (az, ln) in enumerate(((.98, 1.1), (1.12, .8))):
            p, nrm = c.head_point(s * az, cz + rz * .42, .09)
            c.clump(p, nrm * .2 + np.array((s * .12, -.08, -1)), ln, .11, .2, .42, "hair", lock, n=6)
    for i, (az, ln, sw) in enumerate(((-.8, .5, -.3), (-.55, .42, .25), (-.28, .38, .5), (.0, .33, .55), (.3, .28, .6), (.62, .3, .5), (.85, .46, .3))):
        p, nrm = c.head_point(az, cz + rz * .56, .07)
        side_ = np.cross((0, 0, 1), nrm)
        c.clump(p, nrm * .3 + side_ * sw + np.array((0, 0, -.6)), ln, .105, .5, .35, "hair", lock, up=nrm)
    beanie(c, cz + rz * .5, "#ff8a1f", "#e86a0c", tall=.26)
    c.on("hat")

    def tag(q):
        col = weave(q, "#fdf6e3", .04)
        im, al = q_stamp(q, words(["SKY"], "#2a1b52"), q.P[..., 0] - .2, q.P[..., 2] - (cz + rz * .66), .15)
        return over(col, im, al * (q.N[..., 1] < -.4)), q.zero
    y = c.head_point(.36, cz + rz * .66, .13)[0][1]
    c.ball("Head", (.2, y, cz + rz * .66), (.105, .03, .072), tag, 16, 9, n=5, scale=2.5)
    c.on("body")
    o, d, _, end, _ = c.limbs["RightArm"]
    hand = o + d * (end + .2)
    skateboard(c, hand.x - .15, hand.y + .02, -2.0, hand.z + .22)
    return c


GENRE = "Streetwear Legends"
CAST = {"granny-gertie": granny_gertie, "sir-quacks": sir_quacks, "buff-bruno": buff_bruno, "cone-carl": cone_carl, "skater-sky": skater_sky}