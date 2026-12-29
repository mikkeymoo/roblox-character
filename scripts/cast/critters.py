"""Animal originals. Each function takes dressed=True for the full look, False for the plain body."""
import math

import numpy as np
from fabric import *  # noqa: F403
from figure import TORSO, Figure
from kit import V, over, rgb, ss, unit
from wardrobe import *  # noqa: F403


# -------------------------------------------------------------------- pelt and markings
def blob(c, col, center, radii, color, wob=.16, soft=1.0):
    """A wobbly patch placed in world space, so it carries across separate surfaces."""
    P = c.P
    q = np.linalg.norm((P - np.array(center)) / np.array(radii), axis=-1)
    q = q + wob * np.sin(13 * P[..., 0] + 7 * P[..., 2]) * np.sin(11 * P[..., 1] - 9 * P[..., 2] + 1) - 1
    return over(col, color, np.clip(.5 - q * min(radii) * c.dens / soft, 0, 1))


def pelt(base, marks=None, face=None, cz=0.0, streak=.13, seed=0, gloss=0.0):
    """Short fur (or wet skin with streak=0) with markings, and optionally a face projected from the front."""
    def paint(c):
        col = weave(c, base, .01, seed)
        if marks:
            col = marks(c, col)
        s = c.noise(.016, .075, seed + 5) - .5
        col = over(col, np.clip(col * 1.12 + .03, 0, 1), np.clip(c.noise(.3, .3, seed + 2, 2) - .45, 0, 1))
        col = col * (1 + s * streak)[..., None]
        h = s * streak * .03
        if face:
            f = Face(c, col, cz)
            f.mask = ss(-.3, .02, -c.N[..., 1]) * ss(.02, -.12, c.P[..., 1])
            face(f)
            col = f.col
        c.shade, c.gloss = .7, gloss
        return col, h
    return paint


def fill(f, pts, color, mask=None):
    """Filled convex polygon in the face's front view; points run counter-clockwise."""
    d = np.full(f.x.shape, -9.0)
    for (ax, az), (bx, bz) in zip(pts, pts[1:] + pts[:1]):
        nx, nz = bz - az, ax - bx
        n = math.hypot(nx, nz)
        d = np.maximum(d, ((f.x - ax) * nx + (f.z - az) * nz) / n)
    m = f.aa(d)
    f.ink(color, m if mask is None else m * mask)


def button_eye(f, s, x, z, r, iris, fur_, lid=0.0, tilt=0.0):
    """Big glossy animal eye: mostly iris, two highlights, optional flat lid."""
    cx = x * s
    d = f.ell(cx, z, r, r * 1.14)
    cut = z + r * 1.14 * (1 - 2 * lid) + tilt * (f.x - cx) * s
    open_ = np.maximum(d, f.z - cut)
    f.ink(rgb(fur_) * .7, f.aa(d - .024))
    f.ink("#1a1018", f.aa(open_ - .012))
    g = np.clip((z + r * .3 - f.z) / (r * 1.3), 0, 1)
    iris_ = f.ell(cx, z - r * .06, r * .8, r * .93)
    f.col = over(f.col, rgb(iris) * (.45 + .9 * g)[..., None] + .12 * (g ** 2)[..., None], f.aa(np.maximum(iris_, open_)) * f.mask)
    f.ink("#120c16", f.aa(np.maximum(f.ell(cx, z - r * .02, r * .48, r * .6), open_)))
    f.ink("#ffffff", f.aa(np.maximum(f.ell(cx - r * .3, z + r * .42, r * .27, r * .33), open_ - .02)))
    f.ink("#ffffff", f.aa(np.maximum(f.ell(cx + r * .34, z - r * .46, r * .13, r * .13), open_)) * .9)
    if lid:
        f.stroke_poly([(cx + s * r * q * 1.08, z + r * 1.14 * (1 - 2 * lid) + tilt * r * q - .012 * q * q) for q in (-1, -.5, 0, .5, 1.12)],
                      [.016, .027, .03, .027, .008])
    else:
        f.stroke_poly([(cx + s * r * math.cos(a) * 1.04, z + r * 1.17 * math.sin(a)) for a in np.linspace(2.75, .3, 9)],
                      [.008, .024, .032, .03, .012])


# -------------------------------------------------------------------- anatomy
class Critter(Figure):
    head_surfs = ()

    def surf(self, part, *args, **kw):
        s = super().surf(part, *args, **kw)
        if part == "Head":
            self.head_surfs = [*self.head_surfs, s]
        return s

    def finish(self, k, chin):
        """Enlarge everything on the head about the chin and seat the chin at the given height."""
        pivot = np.array((0, 0, self.h[0] - self.h[4]))
        to = np.array((0, 0, chin))
        verts = self.parts["Head"][0]
        for i, v in enumerate(verts):
            verts[i] = V((np.array(v) - pivot) * k + to)
        for s in self.head_surfs:
            s.grid = ((s.grid[0] - pivot) * k + to, s.grid[1])
        return self


def rig(slug, dressed, tone, keys, waist, neck, arm, leg, density=230, blush="#f07f8a"):
    c = Critter(slug, dressed, tone, blush, density)
    c.set_torso(keys, waist, neck, .16)
    c.set_limb("Arm", *arm, .13)
    c.set_limb("Leg", *leg, .13)
    return c


def head(c, cz, rx, rf, rb, rz, paint, n=2.4, p=2.4, jaw=1.0, shape=None, neck=None, segs=38, rows=28):
    c.h = (cz, rx, rf, rb, rz, n, p, jaw)
    zs = cz - rz * np.cos(math.pi * np.clip(np.arange(rows + 1) / rows, .02, .98))
    P = np.stack([c.head_ring(z, ring_angles(segs)) for z in zs])
    if shape:
        P = shape(P)
    if neck:
        z0, r, npaint = neck
        c.tube("Head", [(0, .04, z0 + (cz - rz * .55 - z0) * i / 4) for i in range(5)], r, npaint, 14)
    c.face_piece = c.surf("Head", P, paint, scale=1.75, bump=1, kind="solid")


def pointed_ear(c, base, tip, w, outer, inner, tips=None, bend=(0, 0, 0), flat=.42):
    base, tip = np.array(base, float), np.array(tip, float)
    axis = tip - base
    path = [base + axis * t + np.array(bend) * math.sin(t * math.pi) for t in (0, .2, .42, .64, .84, 1)]

    def paint(q):
        col, h = pelt(outer)(q)
        rel = q.P - base
        t = np.clip(rel @ axis / (axis @ axis), 0, 1)
        off = np.abs(rel[..., 0] - axis[0] * t) / (w * np.interp(t, [0, .2, .42, .64, .84, 1], [1, .95, .76, .52, .27, .05]) + 1e-6)
        front = ss(.3, .7, -q.N[..., 1])
        m = front * ss(.72, .6, off) * ss(.72, .62, t) * ss(.06, .14, t)
        col = over(col, inner, m)
        col = over(col, rgb(inner) * .72, m * ss(.45, .1, off) * ss(.5, .2, t))
        h = h - m * .02
        if tips:
            col = over(col, tips, ss(.6, .68, t + .03 * np.sin(q.u * 60)))
        return col, h
    c.tube("Head", path, [w, w * .95, w * .76, w * .52, w * .27, .012], paint, 14, flat=flat, up=(0, -1, 0), bump=1)


def tufts(c, part, pts, ways, color, ln=.14, w=.05, share="tuft", tip=None):
    paint = lambda q: (over(q.flat(color), tip or color, ss(.3, 1, q.v)) * (.94 + .1 * q.v)[..., None], q.zero)  # noqa: E731
    for p, way in zip(pts, ways):
        d = unit(np.array(way, float))
        p = np.array(p, float)
        c.tube(part, [p - d * .04, p + d * ln * .5, p + d * ln], [w, w * .65, .004], paint, 5, share=share, ao=False)


def whiskers(c, x, y, z, color, ln=.34, n=3):
    for s in (1, -1):
        for i in range(n):
            a = np.array((s * x, y, z - .055 * i))
            d = np.array((s, 0, .2 - .2 * i))
            c.tube("Head", [a, a + d * ln * .5 + (0, -.02, .015), a + d * ln + (0, .02, -.02)], [.009, .006, .002], plain(color), 4, share="whisker")


def bare(c, z_top, akeys, a1, lkeys, l1, foot, paint, hand, under="#2b2c36", bib=False):
    u = rgb(under)

    def tp(q):
        col, h = paint(q)
        m = q.aa(q.P[..., 2] - (z_top - .3 if bib else .12))
        return over(col, weave(q, u, .04), m), h * (1 - m) + m * .012

    def lp(q):
        col, h = paint(q)
        m = q.aa(q.Y - .55)
        return over(col, weave(q, u, .04), m), h * (1 - m) + m * .012
    c.torso(-.5, z_top, 0, tp, 16, 24, rim=(False, False))
    c.limb("Arm", akeys[0][0], a1, akeys, paint, rings=13, segs=14, rim=(False, False))
    c.limb("Leg", lkeys[0][0], l1, lkeys, lp, rings=12, segs=14, rim=(False, False))
    c.hands(hand, paint)
    c.barefoot(*foot)


# -------------------------------------------------------------------- builders
def spline(pts, n=18):
    p = np.array(pts, float)
    p = np.concatenate([[2 * p[0] - p[1]], p, [2 * p[-1] - p[-2]]])
    out = []
    for t in np.linspace(0, len(p) - 3, n):
        i = min(int(t), len(p) - 4)
        u = t - i
        a, b, d, e = p[i:i + 4]
        out.append(.5 * (2 * b + (d - a) * u + (2 * a - 5 * b + 4 * d - e) * u * u + (3 * b - a - 3 * d + e) * u ** 3))
    return np.array(out)


def resample(vals, n):
    return np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(vals)), vals)


def lathe(c, part, center, prof, paint, segs=26, squash=1.0, tilt=0.0, **kw):
    """Revolve (radius, height) pairs, listed from the inner underside out and back to the crown."""
    a = ring_angles(segs)
    ct, st = math.cos(tilt), math.sin(tilt)
    rows = []
    for r, z in prof:
        x, y = r * np.cos(a), r * np.sin(a) * squash
        rows.append(np.stack([x, y * ct - z * st, y * st + z * ct], 1) + np.array(center))
    return c.surf(part, rows, paint, kind="solid", **kw)


def part_at(c, z):
    return "UpperTorso" if z > c.waist[0] else "LowerTorso"


def stud(c, x, z, r, paint, back=False, tree=None, depth=.6, share=None):
    p = c.front(x, z, back=back, tree=tree)
    c.ball(part_at(c, z), (x, p.y + (.012 if back else -.012), z), (r, r * depth, r), paint, 10, 7, share=share)
    return p.y


def band(c, z, h, off, paint, segs=34, part=None, keys=None, rings=5, bulge=.015):
    """A belt or sash: a closed hoop with its own thickness."""
    c.torso(z - h / 2, z + h / 2, off, paint, rings, segs, keys=keys, flare=lambda t: bulge * math.sin(t * math.pi), rim=(True, True))


def ribbed(color, seed=0, pitch=.05):
    def paint(q):
        r = np.sin(q.u * 2 * math.pi * max(6, round(q.W / pitch)))
        return weave(q, color, .04, seed) * (1 + .1 * r)[..., None], r * .008
    return paint


def hoop(c, part, z, rx, ry, rad, paint, y=0.0, dip=0.0, n=22, segs=9, **kw):
    a = 2 * math.pi * np.arange(n) / n - math.pi / 2
    pts = [(rx * math.cos(k), y + ry * math.sin(k), z - dip * ((1 - math.sin(k)) / 2) ** 2) for k in a]
    c.tube(part, pts, rad, paint, segs, closed=True, bump=1, **kw)


def flat_strip(c, part, pts, width, paint, thick=.16, up=None, segs=10, n=14, **kw):
    path = spline(pts, n)
    c.tube(part, path, resample(width, n) if np.ndim(width) else width, paint, segs, flat=thick, up=up or (0, -1, 0), bump=1, **kw)


def strap(c, x, z0, z1, paint, w=.075, tree=None):
    """A shoulder strap from the chest, over the top of the shoulder and down the back."""
    tree = tree or c.bvh(TORSO)
    front = [np.array(c.front(x, z, tree=tree)) + (0, -.035, 0) for z in np.linspace(z0, z1 - .14, 6)]
    top = []
    y0, y1 = front[-1][1], c.front(x, z1 - .14, back=True, tree=tree).y
    for y in np.linspace(y0, y1, 7)[1:-1]:
        hit = tree.ray_cast(V((x, y, 10)), V((0, 0, -1)))[0]
        top.append((x, y, (hit.z if hit else z1) + .04))
    back = [np.array(c.front(x, z, back=True, tree=tree)) + (0, .035, 0) for z in np.linspace(z1 - .14, z0, 6)]
    c.tube("UpperTorso", front + top + back, w, paint, 8, flat=.35, bump=1)


def boots(c, x, floor, L, W, H, color, sole, top, z_top, shaft=(.2, .22), trim=None, turn=.14, gloss=.45, cuff=None):
    """Pull-on boots: a rounded foot, a separate sole slab and a shaft up the shin."""
    c.on("shoes")
    o, d, _, end, _ = c.limbs["LeftLeg"]
    prof = [(.1, .97, .98, .98), (.22, 1.0, 1.0, 1.0), (.4, .98, .97, .98), (.6, .92, .86, .95), (.8, .8, .64, .92), (.95, .7, .42, .9), (1.05, .5, .26, .8)]
    for s in (1, -1):
        part = ("Left" if s > 0 else "Right") + "Foot"
        X, Y = c.foot_frame(s, x, turn)
        base = np.array((x * s, .02, floor))
        a = ring_angles(22)
        sn = np.sin(a)

        def ring(z, w, f, b, grow=0.0):
            return (base + X * ((W / 2 + grow) * w * np.sign(np.cos(a)) * np.abs(np.cos(a)) ** .8)[:, None]
                    + Y * (np.where(sn < 0, (L * .63 + grow) * f, (L * .37 + grow) * b) * np.sign(sn) * np.abs(sn) ** .85)[:, None] + (0, 0, z))

        def paint(q):
            c_ = weave(q, color, .02, 3)
            h = (q.noise(.14, .1, 7) - .5) * .014
            z = q.P[..., 2] - floor
            c_ = over(c_, rgb(color) * .7, np.exp(-((z - H * .42) / .012) ** 2))
            if trim:
                c_ = over(c_, trim, q.aa(np.abs(z - H * .32) - .018))
            q.gloss = gloss
            return c_, h
        c.surf(part, [ring(H * z, w, f, b) for z, w, f, b in prof], paint, kind="solid", bump=1)

        def tread(q):
            z = q.P[..., 2] - floor
            col = weave(q, sole, .05)
            ridge = (np.sin(q.X * 2 * math.pi / .08) > 0) * (z < .07)
            col = col * (1 - .25 * ridge)[..., None]
            col = over(col, rgb(sole) * 1.25 + .05, q.aa(np.abs(z - .1) - .008))
            return col, ridge * -.012
        c.surf(part, [ring(z, 1, 1, 1, g) for z, g in ((.0, .0), (.02, .035), (.11, .04), (.14, .005))], tread, kind="solid")
    z_hip = o.z
    a0 = z_hip - z_top
    keys = [(a0, shaft[0] * 1.08, shaft[1] * 1.08), (a0 + .12, shaft[0], shaft[1]), (end, shaft[0] * .9, shaft[1] * .92), (end + .2, shaft[0] * .86, shaft[1] * .88)]

    def shaft_paint(q):
        col = weave(q, color, .02, 4)
        h = drape(q, 6, .15, .35, .04, .016, .35, 1, seed=2)
        col = over(col, cuff or top, q.aa(q.Y - .09))
        h = h + q.aa(q.Y - .09) * .018
        col = over(col, rgb(color) * .65, q.aa(np.abs(q.Y - .11) - .008))
        q.gloss = gloss
        return col, h
    c.limb("Leg", a0, z_hip - floor - H * .7, keys, shaft_paint, rings=8, segs=16, rim=(True, False), bump=1)
    c.on("body")


def toothless_smile(f, z, w, depth, color="#2a1018", lift=.04):
    pts = [(-w / 2, z + lift), (-w * .25, z - depth * .7), (0, z - depth), (w * .25, z - depth * .7), (w / 2, z + lift)]
    f.stroke_poly(pts, [.008, .017, .019, .017, .008], color)


def look(sole, upper, panel, stripe, lace="#ffffff", tongue=None, tread=None, toe=None):
    return dict(sole=sole, upper=upper, toe=toe or upper, panel=panel, stripe=stripe, lace=lace, tongue=tongue or panel, tread=tread or stripe)


def paw_print(color, size=300):
    im, d = art(size)
    k = size / 100
    d.ellipse((24 * k, 44 * k, 76 * k, 90 * k), fill=color)
    for x, y in ((8, 34), (27, 10), (53, 10), (72, 34)):
        d.ellipse((x * k, y * k, (x + 20) * k, (y + 27) * k), fill=color)
    return im


# -------------------------------------------------------------------- mochi the calico
def mochi_cat(dressed):
    white, orange, black = "#fdf1e2", "#e98c3a", "#45323a"
    keys = [(-.45, .4, .3, .34, 2.4), (-.15, .44, .33, .36, 2.4), (.25, .35, .27, .28, 2.3), (.7, .42, .31, .3, 2.4), (.95, .44, .3, .3, 2.5),
            (1.14, .33, .24, .26, 2.3), (1.3, .18, .18, .19, 2)]
    c = rig("mochi-cat", dressed, white, keys, .25, 1.3, ((.43, 0, 1.0), .34, .47, .9), ((.23, 0, -.25), .03, .6, 1.18), 240)
    ak = [(-.14, .06, .07), (0, .125, .13), (.47, .105, .11), (.9, .09, .095), (1.03, .09, .095)]
    lk = [(-.2, .21, .23), (.1, .22, .25), (.6, .15, .16), (1.18, .11, .12), (1.34, .11, .12)]
    cz = 2.08

    def coat_(q, col):
        col = blob(q, col, (.52, -.2, cz + .45), (.52, .7, .46), orange)
        col = blob(q, col, (.3, .5, cz - .05), (.42, .45, .4), black)
        col = blob(q, col, (-.55, .05, cz + .42), (.45, .6, .42), black)
        col = blob(q, col, (-.3, .55, cz - .2), (.4, .4, .35), orange)
        col = blob(q, col, (.72, .0, .55), (.26, .4, .3), orange)
        col = blob(q, col, (-.85, .0, .1), (.28, .4, .3), black)
        col = blob(q, col, (-.25, -.1, -.7), (.22, .4, .2), orange)
        return blob(q, col, (.3, .1, -1.1), (.24, .4, .2), black)

    def draw(f):
        for s in (1, -1):
            button_eye(f, s, .28, .08, .165, "#57b84a", white)
            f.stroke([(s * .14, .34), (s * .27, .39), (s * .4, .34)], [.008, .018, .006], "#8a5a4a")
            f.glow(s * .43, -.17, .1, .06, "#ff6f86", .65)
            for k in range(3):
                f.ink("#c98f8a", f.aa(np.hypot(f.x - s * (.1 + .045 * k), f.z + .205 + .025 * (k % 2)) - .009))
        f.stroke([(0, -.175), (0, -.25)], [.011, .009], "#7a4048")
        for s in (-1, 1):
            f.stroke([(0, -.25), (s * .055, -.295), (s * .125, -.245)], [.01, .015, .007], "#4a2030")
        fill(f, [(-.05, -.29), (0, -.37), (.05, -.29)], "#7a2038")
        f.ink("#f4788c", f.aa(f.ell(0, -.325, .03, .03)))

    fp = pelt(white, coat_, draw, cz)
    head(c, cz, .7, .58, .58, .6, fp, 2.4, 2.4, 1.06, neck=(1.15, .16, pelt(white, coat_)),
         segs=38 if dressed else 36, rows=28 if dressed else 27)
    for s in (1, -1):
        c.ball("Head", (s * .125, -.555, cz - .245), (.165, .12, .125), fp, 16, 10)
    c.ball("Head", (0, -.54, cz - .36), (.11, .09, .07), fp, 12, 8)
    c.ball("Head", (0, -.665, cz - .16), (.062, .042, .042), plain("#f2788a", .35), 12, 8, n=2.2)
    pointed_ear(c, (.4, 0, cz + .4), (.68, .02, cz + .98), .27, orange, "#ffa9b4")
    pointed_ear(c, (-.4, 0, cz + .4), (-.68, .02, cz + .96), .27, black, "#ffa9b4")
    for s in (1, -1):
        col = orange if s > 0 else black
        tufts(c, "Head", [(s * .62, -.12, cz - .14 - .1 * i) for i in range(3)], [(s, -.1, .1 - .3 * i) for i in range(3)],
              col if s > 0 else white, .17, .065, "cheek" + str(s))
    whiskers(c, .24, -.62, cz - .2, "#8a7468", .46)
    if not dressed:
        bare(c, 1.34, ak, 1.0, lk, 1.34, (.27, -1.72, .66, .34, .3), pelt(white, coat_), .16, bib=True)
        return c.finish(1.13, 1.33)
    pf = pelt(white, coat_)
    c.limb("Leg", .3, 1.22, lk, pf, rings=10, segs=14, rim=(False, False))
    c.hands(.16, pf)
    c.on("socks")
    stripes = lambda q: (over(ribbed("#ffffff", 3)(q)[0], "#ff8f70", q.aa(np.abs(q.Y - .09) - .022) + q.aa(np.abs(q.Y - .17) - .022)), ribbed("#ffffff")(q)[1])  # noqa: E731
    c.limb("Leg", .76, 1.22, [(.76, .165, .175), (.95, .14, .15), (1.22, .14, .15)], stripes, rings=8, segs=16, rim=(True, True))
    c.sneakers(.27, -1.74, .86, .5, .5, look("#fff7ea", "#fff7ea", "#ff8f70", "#3f8f8a", tread="#c98a4a"))

    def pleats(base, k0):
        def paint(q):
            t = (q.u * k0) % 1
            h = np.sin(t * 2 * math.pi) * .016
            col = weave(q, base, .05, 4) * (1 + .1 * np.sin(t * 2 * math.pi))[..., None]
            col = col * (1 - .3 * ((t > .93) | (t < .03)))[..., None]
            col = over(col, "#f6c9a0", q.aa(np.abs(q.L - q.Y - .09) - .012) if k0 < 20 else q.zero)
            return col, h
        return paint
    c.trousers(.3, [(-.2, .23, .28), (.1, .26, .31), (.46, .25, .29)], .46, pleats("#3f7d85", 12), pleats("#3f7d85", 8), rim=(False, True), rings=9, segs=24, hip_rings=7)

    c.on("sweater")

    def cables(q, col, h, x_, width):
        for x0 in x_:
            a = q.dx(x0)
            for ph in (0, math.pi):
                d = np.abs(a - .045 * np.sin(q.Y * 2 * math.pi / .24 + ph))
                m = np.exp(-(d / .022) ** 2) * (np.abs(a) < width)
                h = h + m * .022
                col = col * (1 + .09 * m)[..., None]
            col = col * (1 - .2 * np.exp(-((np.abs(a) - width) / .012) ** 2))[..., None]
        return col, h

    def sweater(q):
        col, h = knit("#ff9e80", 2)(q)
        col = col * .45 + weave(q, "#f39478", .05, 2) * .55
        h = h * .6 + stacks(q, .3, .06, .03, 5, .06, 1) + drape(q, 12, 1.2, .6, .07, .022, .2, .7, jitter=.3, seed=3)
        col, h = cables(q, col, h, (-.3, .3, q.W / 2 - .3, -q.W / 2 + .3), .09)
        yoke = q.aa(np.abs(q.Y - q.L * .64) - .13)
        col = over(col, weave(q, "#fff2dc", .06) * (col.mean(2) / .7)[..., None], yoke)
        zz = np.abs((q.X / .12) % 1 - .5) * .09
        for dy in (.18, -.18):
            col = over(col, "#3f7d85", q.aa(np.abs(q.Y - q.L * .64 - dy - zz + .02) - .018))
        for i in range(-3, 4):
            if i:
                a, al = q.stamp(paw_print("#e8724f"), i * .19, q.L * .64, .12)
                col = over(col, a, al)
        a, al = q.stamp(paw_print("#e8724f"), 0, q.L * .64, .2)
        col = over(col, a, al)
        rib = q.aa(q.Y - .15)
        col = over(col, ribbed("#e8724f")(q)[0], rib)
        return col, h * (1 - rib) + rib * ribbed("#ffffff")(q)[1]
    c.torso(.06, 1.24, .11, sweater, 17, 34, flare=lambda t: .1 * math.exp(-((t - .12) / .14) ** 2) - .03 * math.exp(-(t / .05) ** 2) - .03 * t)

    def sweater_arm(q):
        col, h = knit("#ff9e80", 2)(q)
        col = col * .45 + weave(q, "#f39478", .05, 2) * .55
        h = h * .6 + drape(q, 8, .5, .4, .05, .02, .3, .6, seed=6) + stacks(q, q.L - .24, .06, .03, 4, .05, 2)
        col, h = cables(q, col, h, (0,), .075)
        for y in (.24, .34):
            col = over(col, "#fff2dc", q.aa(np.abs(q.Y - y) - .028))
        rib = q.aa(q.L - .15 - q.Y)
        col = over(col, ribbed("#e8724f")(q)[0], rib)
        return col, h * (1 - rib) + rib * ribbed("#ffffff")(q)[1]
    c.limb("Arm", -.14, 1.0, [(-.14, .08, .09), (.04, .2, .21), (.5, .19, .2), (.82, .22, .23), (.93, .14, .15), (1.0, .135, .145)],
           sweater_arm, rings=18, segs=18)
    hoop(c, "UpperTorso", 1.24, .29, .27, .075, ribbed("#e8724f"), .01, .02)

    c.on("collar")
    hoop(c, "UpperTorso", 1.355, .225, .24, .038, plain("#c8323f", .3), .02, .03)
    gold = metal("#ffc43a")
    c.ball("UpperTorso", (0, -.33, 1.19), .11, gold, 14, 10)
    c.tube("UpperTorso", [(-.095, -.375, 1.17), (0, -.44, 1.17), (.095, -.375, 1.17)], .016, plain("#6a4410"), 5)
    c.ball("UpperTorso", (0, -.428, 1.125), .026, plain("#3a2408"), 8, 6)
    c.tube("UpperTorso", [(0, -.25, 1.32), (0, -.32, 1.28)], .025, gold, 7)

    c.on("backpack")

    def bag(q):
        col = weave(q, "#3f7d85", .07, 6)
        h = (q.noise(.18, .18, 4) - .5) * .02
        x, y, z = q.P[..., 0], q.P[..., 1], q.P[..., 2]
        d = np.abs(np.maximum(np.abs(x) - .24, np.abs(z - .48) - .16))
        col = over(col, "#2c5a61", q.aa(d - .014) * (y > .5))
        h = h + .03 * ss(.02, -.02, np.maximum(np.abs(x) - .23, np.abs(z - .48) - .15)) * (y > .5)
        col = over(col, "#fff2dc", q.aa(np.abs(z - .68) - .014) * (np.abs(x) < .24) * (y > .5))
        col = over(col, "#2c5a61", q.aa(np.abs(y - .47) - .012))
        return col, h
    c.ball("UpperTorso", (0, .52, .7), (.4, .24, .46), bag, 24, 16, n=3.2, bump=1)
    c.ball("UpperTorso", (0, .73, .5), (.24, .09, .17), plain("#ff9e80", .05, .08), 16, 10, n=3)
    c.ball("UpperTorso", (.0, .84, .5), (.1, .02, .1), lambda q: (over(q.flat("#fff2dc"), "#e8724f", q.aa(np.hypot(q.P[..., 0], q.P[..., 2] - .49) - .04)), q.zero), 14, 8)
    tree = c.bvh(TORSO)
    for s in (1, -1):
        strap(c, s * .27, .62, 1.24, plain("#2c5a61", .05, .08), .075, tree)
    c.tube("UpperTorso", [(-.13, .5, 1.12), (0, .52, 1.26), (.13, .5, 1.12)], .03, plain("#2c5a61"), 7)

    c.on("tail")
    path = spline([(0, .34, -.18), (.3, .72, -.3), (.72, .82, .05), (.9, .72, .6), (.78, .62, 1.02), (.62, .6, 1.08)], 24)

    def tail_marks(q, col):
        col = blob(q, col, (.6, .8, -.1), (.35, .4, .32), orange)
        col = blob(q, col, (.95, .72, .55), (.25, .3, .24), black)
        return blob(q, col, (.68, .6, 1.1), (.28, .3, .24), orange)
    c.tube("LowerTorso", path, resample([.085, .11, .13, .14, .13, .08], 24), pelt(white, tail_marks, streak=.3), 14, bump=1)
    c.on("hairpin")
    pin = plain("#ff5a7a", .3)
    for s in (1, -1):
        c.ball("Head", (-.42 + s * .1, -.45, cz + .43 + s * .03), (.11, .05, .075), pin, 12, 8, n=2.4)
    c.ball("Head", (-.42, -.48, cz + .43), .045, plain("#ffd23f", .4), 10, 7)
    c.on("body")
    return c.finish(1.13, 1.33)


# -------------------------------------------------------------------- chomp the shark
def chomp_shark(dressed):
    blue, belly = "#4f86b4", "#f3f6f4"
    keys = [(-.45, .42, .3, .33, 2.4), (-.15, .46, .33, .35, 2.4), (.25, .4, .31, .31, 2.3), (.7, .47, .36, .34, 2.4), (.98, .48, .35, .35, 2.5),
            (1.18, .38, .29, .3, 2.3), (1.36, .27, .25, .26, 2)]
    c = rig("chomp-shark", dressed, blue, keys, .3, 1.36, ((.57, 0, 1.03), .42, .52, .98), ((.25, 0, -.25), .04, .62, 1.22), 235)
    ak = [(-.14, .08, .09), (0, .15, .155), (.5, .12, .125), (.98, .095, .1), (1.1, .095, .1)]
    lk = [(-.2, .22, .25), (.1, .23, .27), (.62, .16, .17), (1.22, .12, .13), (1.4, .12, .13)]
    cz = 2.06
    zline = lambda x: cz - .14 + .16 * (np.abs(x) / .7) ** 2  # noqa: E731

    def two_tone(q, col):
        x, y, z = q.P[..., 0], q.P[..., 1], q.P[..., 2]
        edge = np.where(z > 1.3, zline(x) + .022 * np.sin(x * 19) - np.clip(y, 0, 1) * .9, -9)
        m = q.aa(z - edge) * (z > 1.3)
        m = np.maximum(m, q.aa(np.abs(x) - .3 + .02 * np.sin(z * 17)) * (y < 0) * (z <= 1.45))
        col = blob(q, col, (.2, .2, cz + .7), (.16, .2, .12), "#3d6b96", .2)
        col = blob(q, col, (-.3, .35, cz + .55), (.1, .16, .1), "#3d6b96", .2)
        return over(col, belly, m)

    def draw(f):
        for s in (1, -1):
            button_eye(f, s, .39, .17, .135, "#e8a21c", blue, .2 if s > 0 else .2, .22)
            for k in range(3):
                x0 = s * (.6 + .06 * k)
                f.stroke([(x0, .0), (x0 + s * .025, -.1), (x0 - s * .005, -.2)], [.004, .014, .004], "#2e5274")
            f.glow(s * .46, -.04, .09, .05, "#ff7a8a", .6)
            f.ink("#2c4a68", f.aa(f.ell(s * .09, .05, .016, .03, s * -.5)))
        f.stroke([(.22, .36), (.37, .44), (.55, .38)], [.014, .034, .008], "#24405c")
        f.stroke([(-.22, .31), (-.37, .34), (-.55, .4)], [.014, .034, .008], "#24405c")
        top = lambda x: -.19 + .11 * (x / .46) ** 2  # noqa: E731
        bot = lambda x: -.47 + .39 * (x / .46) ** 2  # noqa: E731
        inside = np.maximum(np.maximum(f.z - top(f.x), bot(f.x) - f.z), np.abs(f.x) - .46)
        f.ink("#142231", f.aa(inside - .022))
        f.ink("#8c1c34", f.aa(inside))
        f.ink("#f0687c", f.aa(np.maximum(inside, f.ell(.04, -.46, .22, .12))))
        f.ink("#c9485e", f.aa(np.abs(f.x - .04) - .006) * f.aa(np.maximum(inside, f.ell(.04, -.46, .2, .09))))
        m = f.aa(inside)
        for i in range(8):
            x0, x1 = -.46 + i * .115, -.46 + (i + 1) * .115
            tip = (x0 + x1) / 2
            fill(f, [(x0, top(x0) + .02), (tip, top(tip) - .105), (x1, top(x1) + .02)], "#ffffff", m)
        for i in range(7):
            x0, x1 = -.40 + i * .115, -.40 + (i + 1) * .115
            tip = (x0 + x1) / 2
            fill(f, [(x1, bot(x1) - .02), (tip, bot(tip) + .085), (x0, bot(x0) - .02)], "#fbf7ee", m)

    def snout(P):
        x, z = P[..., 0], P[..., 2] - cz
        front = ss(.05, -.35, P[..., 1])
        P[..., 1] -= .24 * np.exp(-(x / .36) ** 2 - ((z - .0) / .2) ** 2) * front
        P[..., 1] += .05 * np.exp(-((z + .52) / .18) ** 2) * front
        return P

    fp = pelt(blue, two_tone, draw, cz, 0, gloss=.14)
    body = pelt(blue, two_tone, streak=0, gloss=.14)
    head(c, cz, .76, .6, .62, .64, fp, 2.3, 2.3, 1.02, snout, neck=(1.2, .24, body), segs=44, rows=34 if dressed else 32)

    def fin_paint(q):
        col, h = pelt(blue, streak=0, gloss=.14)(q)
        col = over(col, "#3d6b96", ss(.55, 1, q.v))
        return col, h
    flat_strip(c, "Head", [(0, .14, cz + .52), (0, .2, cz + .82), (0, .38, cz + 1.04), (0, .62, cz + 1.14)], [.34, .24, .13, .012], fin_paint, .22, (1, 0, 0), 14)
    for s in (1, -1):
        flat_strip(c, "Head", [(s * .66, .08, cz - .08), (s * .9, .18, cz - .2), (s * 1.06, .36, cz - .4)], [.2, .14, .012], fin_paint, .25, (0, 0, 1), 12, 10)
    if not dressed:
        bare(c, 1.4, ak, 1.08, lk, 1.4, (.28, -1.74, .76, .42, .32), body, .18, "#27364e")
        return c.finish(1.1, 1.38)
    c.hands(.18, body)
    c.limb("Arm", .3, 1.1, ak, body, rings=9, segs=14, rim=(False, False))
    c.on("shirt")

    def rash(q):
        col = weave(q, "#ffd23f", .03)
        h = stacks(q, .3, .06, .02, 5, .05, 3) + drape(q, 10, 1.2, .5, .06, .018, .2, .8, seed=2)
        col = over(col, "#ff6b4a", q.aa(np.abs(q.Y - q.L * .52) - .05))
        col = over(col, "#ffffff", q.aa(np.abs(q.Y - q.L * .52 + .09) - .018))
        m = q.aa(q.L - .1 - q.Y)
        col = over(col, ribbed("#1d2c48")(q)[0], m)
        return col, h
    c.torso(.14, 1.33, .03, rash, 13, 28)
    c.limb("Arm", -.14, .34, ak, sleeve("#ffd23f", "#1d2c48", 3, 1.0, .09), off=.035, rings=8, segs=16, rim=(False, True))

    c.on("socks")

    def legging(q):
        col = weave(q, "#1d2c48", .04)
        h = drape(q, 8, .3, .35, .04, .012, .3, .8, seed=5)
        col = over(col, "#3fd0c9", q.aa(np.abs(q.dx(q.side * q.W * .25)) - .025))
        col = over(col, "#ffffff", q.aa(np.abs(q.dx(q.side * (q.W * .25) - .055)) - .007))
        return col, h
    c.trousers(.16, [(-.2, .2, .22), (.1, .21, .24), (.62, .15, .16), (1.22, .12, .13), (1.36, .12, .13)], 1.36, plain("#1d2c48", .1),
               legging, rings=16, segs=18, piece="socks", off=.012)

    def swim(q):
        col = weave(q, "#ff6b4a", .05, 3)
        h = drape(q, 10, .5, .4, .05, .024, .1, .9, seed=8)
        nx = max(4, round(q.W / .27))
        for i in range(nx):
            for j in range(4):
                x = (i + .5 * (j % 2)) / nx * q.W - q.W / 2
                y = .1 + .2 * j
                a, b = q.dx(x), q.Y - y
                body_ = np.hypot(a / 1.6, b) - .032
                tail_ = np.maximum(np.abs(b) - (a - .045) * .8, a - .09)
                col = over(col, "#fff2dc", q.aa(np.minimum(body_, np.maximum(tail_, .045 - a))))
                col = over(col, "#1d2c48", q.aa(np.hypot(a + .025, b - .006) - .007))
        col, h = stitch(q, col, h, -q.W / 2, q.L - .06, q.W / 2, q.L - .06, "#fff2dc", True)
        return col, h
    def swim_hip(q):
        col, h = swim(q)
        band_ = q.aa(q.L - .13 - q.Y)
        col = over(col, ribbed("#1d2c48")(q)[0], band_)
        for s in (1, -1):
            d, _ = q.seg(s * .03, q.L - .08, s * .1, q.L - .36)
            col = over(col, "#ffffff", q.aa(d - .016))
            h = h + q.aa(d - .016) * .02
        return col, h
    c.trousers(.27, [(-.2, .25, .3), (.1, .28, .32), (.4, .27, .3)], .4, swim_hip, swim, rings=10, segs=20, off=.055)

    boots(c, .29, -1.76, .86, .48, .42, "#27b3b0", "#1d2c48", "#ff6b4a", -1.08, (.19, .21), trim="#ffd23f")

    c.on("vest")

    def fin_logo(q, col, h):
        z, x = q.P[..., 2], q.P[..., 0]
        d = np.hypot(x - .33, z - .84) - .085
        col = over(col, "#fff2dc", q.aa(d) * (q.P[..., 1] < 0))
        tri = np.maximum(np.maximum(.8 - z, (z - .8) * .55 + (.33 - x)), (x - .4) + (z - .8) * .1)
        col = over(col, "#4f86b4", q.aa(np.maximum(tri, d)) * (q.P[..., 1] < 0))
        return col, h + q.aa(d) * .012 * (q.P[..., 1] < 0)
    vest = puffer("#1f3a63", .22, 4, .5, trim=("#ffd23f", .07), extra=fin_logo, tall=.042)
    c.coat(.33, 1.3, .1, vest, 25, 27, gap=lambda t: .42 + .3 * t * t, thick=.06, flare=lambda t: .02 * math.sin(t * math.pi), bump=1)
    hoop(c, "UpperTorso", 1.31, .3, .29, .065, puffer("#1f3a63", .3, 2, .5), .03, .1)
    tree = c.bvh(TORSO)
    for s in (1, -1):
        for z in (.45, 1.0):
            p = c.front(s * .24, z, tree=tree)
            c.ball(part_at(c, z), (s * .25, p.y - .01, z), (.035, .025, .035), metal("#e8ebf0"), 10, 6, share="snap")

    c.on("fin")
    back = c.front(0, .85, back=True).y
    flat_strip(c, "UpperTorso", [(0, back - .1, .7), (0, back + .18, .92), (0, back + .36, 1.2), (0, back + .56, 1.34)], [.34, .22, .12, .012],
               fin_paint, .2, (1, 0, 0), 14)
    c.on("tail")

    def tail_marks(q, col):
        return over(col, belly, q.aa(q.P[..., 2] - (-.3 + .55 * np.clip(q.P[..., 1] - .5, 0, 1) ** 1.5)))
    path = spline([(0, .28, -.1), (0, .7, -.42), (0, 1.12, -.4), (0, 1.4, -.12)], 16)
    c.tube("LowerTorso", path, resample([.25, .2, .13, .08], 16), pelt(blue, tail_marks, streak=0, gloss=.14), 16, bump=1)
    flat_strip(c, "LowerTorso", [(0, 1.3, -.2), (0, 1.55, .08), (0, 1.65, .44), (0, 1.86, .66)], [.19, .17, .1, .01], fin_paint, .2, (1, 0, 0), 12)
    flat_strip(c, "LowerTorso", [(0, 1.3, -.14), (0, 1.55, -.34), (0, 1.76, -.52)], [.17, .1, .01], fin_paint, .22, (1, 0, 0), 12, 10)
    c.on("body")
    return c.finish(1.1, 1.38)


# -------------------------------------------------------------------- ribbit frank
def ribbit_frank(dressed):
    green, cream = "#72bf4a", "#f2eda8"
    keys = [(-.45, .5, .38, .4, 2.3), (-.15, .6, .5, .46, 2.3), (.25, .63, .55, .46, 2.2), (.65, .57, .47, .42, 2.3), (.95, .48, .37, .36, 2.4),
            (1.14, .36, .28, .3, 2.3), (1.3, .26, .24, .25, 2)]
    c = rig("ribbit-frank", dressed, green, keys, .3, 1.3, ((.6, 0, .98), .4, .45, .86), ((.29, 0, -.3), .05, .52, 1.02), 230)
    ak = [(-.14, .08, .09), (0, .15, .16), (.45, .11, .12), (.86, .09, .095), (1.0, .09, .095)]
    lk = [(-.2, .25, .27), (.1, .28, .31), (.52, .17, .18), (1.02, .11, .12), (1.18, .11, .12)]
    cz = 1.92
    ex, ez, er = .43, .5, .285

    def spots(q, col):
        for p, r in (((.66, .1, cz + .12), .15), ((.5, .42, cz + .3), .2), ((-.62, .25, cz - .02), .18), ((-.2, .55, cz + .22), .14),
                     ((.15, .6, cz - .15), .11), ((-.72, -.15, cz - .12), .08), ((.78, -.1, cz - .14), .07)):
            col = blob(q, col, p, (r, r, r), "#4a9436", .12)
        x, z = q.P[..., 0], q.P[..., 2]
        chin = cz - .17 + .12 * (x / .8) ** 2
        return over(col, cream, q.aa(z - chin) * (q.P[..., 1] < .15) * (np.abs(x) < .95) * (z > 1.0) * ss(.15, -.1, q.P[..., 1]))

    def draw(f):
        top = lambda x: -.1 + .15 * (x / .7) ** 4 + .06 * (x / .7) ** 2  # noqa: E731
        low = lambda x: -.42 + .5 * (x / .7) ** 2  # noqa: E731
        inside = np.maximum(np.maximum(f.z - top(f.x), low(f.x) - f.z), np.abs(f.x) - .64)
        f.ink("#2a4a1c", f.aa(inside - .024))
        f.ink("#86203a", f.aa(inside))
        f.ink("#f4788c", f.aa(np.maximum(inside, f.ell(.08, -.42, .3, .16))))
        f.ink("#cc5068", f.aa(np.abs(f.x - .08) - .007) * f.aa(np.maximum(inside, f.ell(.08, -.42, .26, .12))))
        f.stroke_poly([(x, top(x)) for x in np.linspace(-.71, .71, 15)], [.008, .016, .02, .016, .008], "#2a4a1c")
        for s in (-1, 1):
            f.stroke_poly([(s * .66, top(.66) + .08), (s * .73, top(.73) + .01), (s * .7, top(.7) - .06)], [.006, .02, .006], "#2a4a1c")
            f.glow(s * .66, -.04, .11, .07, "#ff6a7c", .75)
            f.ink("#2f5a20", f.aa(f.ell(s * .08, .12, .018, .028, -s * .5)))
    fp = pelt(green, spots, draw, cz, 0, gloss=.16)
    body = pelt(green, spots, streak=0, gloss=.16)
    head(c, cz, .84, .6, .6, .56, fp, 2.3, 2.3, 1.08, neck=(1.15, .24, body),
         rows=28 if dressed else 27)
    for s in (1, -1):
        def eyeball(q, s=s):
            col, h = pelt(green, streak=0, gloss=.16)(q)
            f = Face(q, col, cz)
            f.mask = ss(-.05, .2, -q.N[..., 1])
            button_eye(f, s, ex, ez - .02, .205, "#f0a81e", green)
            return f.col, h
        c.ball("Head", (s * ex, -.2, cz + ez), (er, er * 1.02, er), eyeball, 22, 15, scale=1.8, bump=1)
        lid = [(s * ex + .3 * math.cos(a), -.2 - .22, cz + ez - .0 + .29 * math.sin(a)) for a in np.linspace(.35, 2.8, 9)]
        c.tube("Head", lid, [.015, .04, .055, .06, .062, .06, .055, .04, .015], body, 8)
    if not dressed:
        bare(c, 1.34, ak, .98, lk, 1.18, (.34, -1.56, .72, .44, .26), body, .19, "#3b5a7a", bib=False)
        return c.finish(1.14, 1.29)
    c.hands(.19, body)
    yellow, dark = "#ffcb2b", "#d98a12"
    boots(c, .34, -1.6, .84, .52, .42, "#e2483c", "#7a1f22", "#fff2c9", -.82, (.2, .22), trim="#fff2c9")

    c.on("shorts")
    c.trousers(.0, [(-.2, .25, .28), (.1, .27, .3), (.55, .19, .2)], .55, plain("#35577d", .05, .08), sleeve("#35577d", "#2a4663", 2, 1.0, .09),
               rings=8, segs=18, off=.01)

    c.on("raincoat")
    coatkeys = [(-.56, .73, .66, .62, 2.2), (-.3, .69, .62, .57, 2.2), (.0, .66, .57, .5, 2.2), (.25, .65, .57, .48, 2.2), (.65, .59, .49, .44, 2.3),
                (.95, .5, .39, .38, 2.4), (1.14, .39, .3, .32, 2.3), (1.27, .3, .27, .28, 2)]

    def slick(q):
        col = weave(q, yellow, .015, 2)
        h = drape(q, 18, 1.25, .7, .08, .026, .05, .7, jitter=.3, seed=4) + stacks(q, q.L * .42, .06, .02, 4, .05, 2)
        h = h + (q.noise(.2, .25, 3, 2) - .5) * .018
        x, z, y = q.P[..., 0], q.P[..., 2], q.P[..., 1]
        front = y < 0
        flapx = np.abs(x) - .09
        col = col * (1 - .25 * np.exp(-((flapx) / .012) ** 2) * front)[..., None]
        h = h + .025 * ss(.01, -.01, flapx) * front
        for s in (-1, 1):
            d = np.maximum(np.abs(x - s * .36) - .15, np.abs(z - .02) - .13)
            col = over(col, dark, q.aa(np.abs(d) - .009) * front)
            h = h + .02 * ss(.01, -.01, d) * front
            flap = np.maximum(np.abs(x - s * .36) - .17, np.abs(z - .17) - .045)
            col = over(col, "#ffdc5c", q.aa(flap) * front)
            col = over(col, dark, q.aa(np.abs(flap) - .008) * front)
            h = h + .025 * ss(.01, -.01, flap) * front
        for zz in (-.5, -.46):
            col = over(col, dark, q.aa(np.abs(z - zz) - .006) * ((q.X % .05) < .033))
        col = over(col, "#d8e6ee", q.aa(np.abs(z + .36) - .035))
        col = over(col, "#8fb6c8", q.aa(np.abs(z + .36) - .012))
        q.gloss = .55
        return col, h
    c.torso(-.56, 1.27, .045, slick, 24, 40, keys=coatkeys)

    def slick_arm(q):
        col = weave(q, yellow, .015, 2)
        h = drape(q, 14, .5, .45, .05, .028, .3, .75, seed=6) + stacks(q, q.L - .2, .05, .03, 4, .05, 3)
        col = over(col, "#d8e6ee", q.aa(np.abs(q.Y - (q.L - .2)) - .03))
        col = over(col, dark, q.aa(q.L - .1 - q.Y))
        h = h + q.aa(q.L - .1 - q.Y) * .015
        q.gloss = .55
        return col, h
    c.limb("Arm", -.14, .88, [(-.14, .09, .1), (.05, .21, .22), (.45, .17, .18), (.88, .17, .18)], slick_arm, rings=16, segs=16)
    hoop(c, "UpperTorso", 1.25, .35, .33, .09, plain("#f2b51c", .45, .03), .02, .08)
    tree = c.bvh(TORSO)
    for z in (-.14, .2, .54, .88):
        y = c.front(0, z, tree=tree).y
        c.ball(part_at(c, z), (0, y - .02, z), (.065, .035, .065), plain("#2f8f7a", .5), 12, 8, share="snap")
        for s in (1, -1):
            c.ball(part_at(c, z), (s * .02, y - .058, z), (.012, .008, .012), plain("#12463a"), 6, 5, share="hole")

    c.on("hat")

    def bucket(q):
        col = weave(q, yellow, .02, 8)
        h = (q.noise(.2, .2, 9) - .5) * .015
        z = (q.P[..., 1] - .2) * math.sin(.3) * -1 + (q.P[..., 2] - (cz + .55)) * math.cos(.3)
        col = over(col, "#2f8f7a", q.aa(np.abs(z - .12) - .05))
        for k in range(3):
            r = np.hypot(q.P[..., 0], q.P[..., 1] - .2)
            col = over(col, dark, q.aa(np.abs(r - (.55 + .065 * k)) - .006) * (z < .06))
        q.gloss = .5
        return col, h
    lathe(c, "Head", (0, .2, cz + .55),
          [(.34, -.02), (.55, -.08), (.76, -.13), (.78, -.09), (.62, -.035), (.46, .03), (.44, .17), (.4, .35), (.28, .43), (.12, .45), (.02, .45)],
          bucket, 30, .92, -.3, bump=1)

    c.on("umbrella")
    g = np.array(c.grip(-1))
    hand = g + (-.02, -.02, -.02)
    apex = np.array((-1.45, .2, 3.45))
    axis = unit(apex - hand)
    pole = plain("#8a5a34", .25, .06)
    c.tube("RightHand", [hand - axis * .12, apex + axis * .06], .048, pole, 8)
    hook = [hand - axis * .08, hand - axis * .3, hand - axis * .42 + (0, -.07, 0), hand - axis * .38 + (0, -.17, 0), hand - axis * .26 + (0, -.19, 0)]
    c.tube("RightHand", spline(hook, 12), .045, plain("#e2483c", .4), 8)
    a = ring_angles(32)
    e1 = unit(np.cross(axis, (0, 1, 0)))
    e2 = np.cross(axis, e1)
    R, H = 1.05, .85
    scal = np.abs(np.sin(a * 4))
    rows = []
    for r, z, sc in ((.04, -.1, 0), (.5, -.24, .3), (.95, -.5, 1), (1.0, -.53, 1), (.9, -.37, .7), (.66, -.17, .3), (.36, -.04, 0), (.03, 0, 0)):
        rad = R * r * (1 - .03 * sc * (1 - scal))
        rows.append(apex + (e1 * np.cos(a)[:, None] + e2 * np.sin(a)[:, None]) * rad[:, None] + axis * (H * (z + .09 * sc * (1 - scal) * (r > .8)))[:, None])

    def canopy(q):
        rel = q.P - apex
        ang = np.arctan2(rel @ e2, rel @ e1)
        k = ((ang + math.pi / 32) / (math.pi / 4)) % 2
        col = weave(q, "#2f9a86", .02)
        col = over(col, "#fff2c9", (k < 1) * 1.0)
        rib = np.abs(((ang / (math.pi / 4)) + .5) % 1 - .5) * np.linalg.norm(rel, axis=-1)
        col = col * (1 - .3 * np.exp(-(rib / .025) ** 2))[..., None]
        h = np.exp(-(rib / .03) ** 2) * .02
        r = np.linalg.norm(rel - (rel @ axis)[..., None] * axis, axis=-1)
        col = over(col, "#e2483c", q.aa(np.abs(r - .88) - .04))
        q.gloss = .35
        return col, h
    c.surf("RightHand", rows, canopy, kind="solid", ao=False, scale=1.1)
    c.tube("RightHand", [apex, apex + axis * .18], [.05, .012], plain("#e2483c", .4), 8)
    c.on("body")
    return c.finish(1.14, 1.29)


# -------------------------------------------------------------------- bamboo bao
def bamboo_bao(dressed):
    white, black = "#f8f3e8", "#2e2830"
    keys = [(-.5, .62, .46, .5, 2.4), (-.2, .76, .64, .62, 2.3), (.2, .84, .74, .64, 2.2), (.65, .82, .68, .6, 2.3), (1.0, .72, .54, .52, 2.4),
            (1.28, .54, .4, .42, 2.3), (1.5, .32, .3, .31, 2)]
    c = rig("bamboo-bao", dressed, white, keys, .35, 1.5, ((.78, 0, 1.12), .38, .55, 1.02), ((.38, 0, -.35), .05, .52, 1.05), 215)
    ak = [(-.18, .1, .1), (0, .23, .24), (.5, .19, .2), (1.02, .14, .15), (1.15, .14, .15)]
    lk = [(-.2, .33, .35), (.1, .36, .39), (.52, .25, .26), (1.05, .18, .19), (1.22, .18, .19)]
    cz = 2.3

    def draw(f):
        for s in (1, -1):
            f.ink(black, f.aa(f.ell(s * .34, .02, .2, .25, s * .62, 2.2)))
            button_eye(f, s, .31, .06, .125, "#7a4a2a", black)
            f.stroke([(s * .2, .37), (s * .32, .42), (s * .44, .37)], [.012, .026, .008], "#4a3c40")
            f.glow(s * .52, -.24, .1, .065, "#ff7a8a", .75)
        f.stroke([(0, -.2), (0, -.27)], [.012, .01], "#3a2028")
        inside = np.maximum(np.maximum(f.z - (-.28 + .03 * (f.x / .15) ** 2), -.43 + .15 * (f.x / .15) ** 2 - f.z), np.abs(f.x) - .15)
        f.ink("#2a1018", f.aa(inside - .016))
        f.ink("#86203a", f.aa(inside))
        f.ink("#f4788c", f.aa(np.maximum(inside, f.ell(.02, -.43, .09, .07))))
        fill(f, [(-.075, -.27), (-.055, -.325), (-.035, -.272)], "#ffffff")

    def patches(q, col):
        z = q.P[..., 2]
        x = q.P[..., 0]
        band_ = (np.abs(x) > .6) | ((z > .72) & (z < 1.52))
        col = over(col, black, q.aa(.0 - 1.0 * band_ + .5) * (z < 1.6))
        return over(col, black, (z < -.45) * 1.0)
    fp = pelt(white, None, draw, cz)
    head(c, cz, .86, .68, .66, .72, fp, 2.3, 2.35, 1.12, neck=(1.35, .3, pelt(black)),
         segs=38 if dressed else 34, rows=28 if dressed else 26)
    c.ball("Head", (0, -.62, cz - .28), (.34, .18, .22), fp, *((24, 16) if dressed else (18, 12)), n=2.2, scale=1.8)
    c.ball("Head", (0, -.795, cz - .15), (.105, .06, .066), plain("#34262e", .5), 14, 9, n=2.4)
    for s in (1, -1):
        def ear(q, s=s):
            col, h = pelt(black)(q)
            d = np.hypot(q.P[..., 0] - s * .66, q.P[..., 2] - (cz + .6))
            m = q.aa(d - .12) * (q.P[..., 1] < 0)
            return over(col, "#5a4a54", m), h - m * .02
        c.ball("Head", (s * .66, .02, cz + .6), (.27, .15, .26), ear, 18, 12, bump=1)
        tufts(c, "Head", [(s * .8, -.2, cz - .25 - .1 * i) for i in range(3)], [(s, -.2, -.15 - .3 * i) for i in range(3)], white, .11, .08, "cheek")
    tufts(c, "Head", [(.02 * i, -.4, cz + .66) for i in (-2, 0, 2)], [(i * .2, -.6, .8) for i in (-2, 0, 2)], white, .13, .06, "crest")
    dark = pelt(black)
    if not dressed:
        bare(c, 1.52, ak, 1.12, lk, 1.22, (.44, -1.7, .84, .54, .32), pelt(white, patches), .25, "#3a3440")
        return c.finish(1.06, 1.49)
    c.hands(.25, dark)
    red, gold = "#c4312f", "#f4c14d"

    def brocade(q, col, amount=.55):
        nx = max(6, round(q.W / .34))
        for i in range(nx):
            for j in range(int(q.L / .2) + 1):
                x = (i + .5 * (j % 2)) / nx * q.W - q.W / 2
                a, b = q.dx(x), q.Y - (.12 + .2 * j)
                d = np.hypot(a, b)
                pet = np.abs(d - .048 * (1 + .22 * np.cos(5 * np.arctan2(b, a)))) - .007
                col = over(col, "#e06a45", q.aa(np.minimum(pet, d - .012)) * amount)
        return col

    c.on("trousers")

    def silk(q):
        col = weave(q, "#3a3550", .04, 2)
        h = drape(q, 14, .8, .6, .06, .03, .1, .9, seed=3) + stacks(q, q.L - .22, .07, .035, 5, .06, 4)
        col = over(col, gold, q.aa(np.abs(q.Y - q.L + .15) - .018))
        col = over(col, red, q.aa(q.L - .12 - q.Y))
        q.gloss = .18
        return col, h
    c.trousers(.1, [(-.2, .34, .37), (.1, .39, .42), (.55, .34, .36), (.9, .36, .38), (1.08, .2, .21)], 1.1, silk, silk, rings=18, segs=22)

    c.on("shoes")
    for s in (1, -1):
        part = ("Left" if s > 0 else "Right") + "Foot"
        X, Y = c.foot_frame(s, .44, .16)
        base = np.array((.44 * s, .02, -1.72))
        a = ring_angles(22)
        sn = np.sin(a)
        ring = lambda z, w, f, b: (base + X * (.27 * w * np.cos(a))[:, None] + Y * (np.where(sn < 0, .56 * f, .33 * b) * sn)[:, None] + (0, 0, z))  # noqa: E731

        def slipper(q):
            z = q.P[..., 2] + 1.72
            col = weave(q, "#2c2834", .05)
            col = over(col, "#f4eee0", q.aa(z - .1))
            col = over(col, "#8a7a68", q.aa(np.abs(z - .06) - .006) * ((q.X % .05) < .033))
            col = over(col, red, q.aa(np.abs(z - .125) - .018))
            return col, q.aa(z - .1) * .012
        c.surf(part, [ring(*r) for r in ((0, .9, .92, .92), (.03, 1.03, 1.03, 1.03), (.11, 1.03, 1.03, 1.03), (.125, .97, .98, .98), (.22, .96, .94, .97),
                                         (.32, .86, .76, .93), (.4, .72, .5, .88), (.45, .5, .3, .72))], slipper, kind="solid")
    c.on("body")

    c.on("jacket")
    jk = [(-.12, .83, .72, .66, 2.3), (.2, .86, .76, .66, 2.2), (.65, .84, .7, .62, 2.3), (1.0, .74, .56, .54, 2.4), (1.28, .56, .42, .44, 2.3),
          (1.48, .35, .33, .34, 2)]

    def jacket(q):
        col = weave(q, red, .025, 4)
        col = brocade(q, col)
        h = drape(q, 14, 1.2, .7, .08, .022, .1, .6, jitter=.3, seed=7) + stacks(q, q.L * .24, .05, .025, 4, .05, 6)
        x, z, y = q.P[..., 0], q.P[..., 2], q.P[..., 1]
        front = y < 0
        col = over(col, gold, q.aa(np.abs(x) - .022) * front)
        h = h + .015 * ss(.03, 0, np.abs(x)) * front
        for edge in (q.Y - .07, q.L - .06 - q.Y):
            m = q.aa(edge)
            col = over(col, gold, m)
            h = h + m * .012
        col = over(col, gold, q.aa(np.abs(q.Y - .12) - .008))
        q.gloss = .15
        return col, h
    c.torso(-.12, 1.45, .05, jacket, 22, 40, keys=jk, flare=lambda t: .05 * math.exp(-(t / .1) ** 2))

    def jsleeve(q):
        col = brocade(q, weave(q, red, .025, 4))
        h = drape(q, 14, .55, .5, .06, .03, .25, .75, seed=8) + stacks(q, q.L - .3, .07, .03, 4, .06, 9)
        cuff_ = q.aa(q.L - .2 - q.Y)
        col = over(col, weave(q, "#f8f0dc", .03), cuff_)
        col = over(col, gold, q.aa(np.abs(q.Y - q.L + .21) - .02))
        h = h * (1 - cuff_) + cuff_ * .012
        q.gloss = .15
        return col, h
    c.limb("Arm", -.2, .98, [(-.2, .12, .13), (.04, .29, .3), (.5, .25, .26), (.98, .24, .25)], jsleeve, rings=18, segs=18)
    collar = plain(gold, .25, .04)
    a = np.linspace(-1.15, math.pi + 1.15, 17)
    c.tube("UpperTorso", [(.37 * math.cos(k), .02 + .36 * math.sin(k), 1.47) for k in a], .065, plain(red, .15, .05), 9, bump=1)
    c.tube("UpperTorso", [(.37 * math.cos(k), .02 + .36 * math.sin(k), 1.535) for k in a], .022, collar, 6)
    tree = c.bvh(TORSO)
    knot = plain(gold, .35, .08)
    for z in (1.18, .9, .62):
        y = c.front(0, z, tree=tree).y
        c.ball("UpperTorso", (0, y - .035, z), (.055, .045, .055), knot, 12, 8, share="knot")
        for s in (1, -1):
            pts = [(s * x_, c.front(s * x_, z + dz, tree=tree).y - .025, z + dz) for x_, dz in
                   ((.04, .012), (.12, .05), (.21, .03), (.24, -.012), (.19, -.045), (.11, -.022), (.04, -.008))]
            c.tube("UpperTorso", pts, .019, knot, 6, share="loop")

    c.on("belt")

    def sash(q):
        col = weave(q, "#2f7d5c", .05, 9)
        h = np.zeros_like(q.X)
        for y_ in (.1, .2):
            h = h - .018 * np.exp(-((q.Y - y_ - .02 * np.sin(q.X * 4)) / .02) ** 2)
        col = over(col, gold, q.aa(np.abs(q.Y - .035) - .012) + q.aa(np.abs(q.Y - q.L + .035) - .012))
        return col, h
    band(c, .18, .3, .11, sash, 40, keys=jk)
    y = c.front(.3, .18).y
    c.ball("LowerTorso", (.3, y - .03, .18), (.13, .09, .12), sash, 14, 10, n=2.6)
    for dx, ln in ((.0, .72), (.14, .6)):
        flat_strip(c, "LowerTorso", [(.3 + dx * .3, y - .08, .14), (.32 + dx, y - .14, -.1), (.36 + dx * 1.4, y - .06, .18 - ln)],
                   [.07, .095, .1], sash, .18)

    c.on("bamboo")
    g = np.array(c.grip(-1))
    a0, a1 = g + (.08, -.16, -1.28), g + (-.34, -.2, 2.42)
    axis = a1 - a0

    def cane(q):
        t = (q.P - a0) @ axis / (axis @ axis) * 6
        d = np.abs(t - np.round(t)) * np.linalg.norm(axis) / 6
        col = weave(q, "#86b83f", .04, 3)
        col = over(col, "#5f9430", np.clip(q.noise(.02, .5, 4) * 2 - .8, 0, 1) * .6)
        col = over(col, "#d8e48a", np.exp(-((d - .05) / .03) ** 2) * .8)
        col = over(col, "#4a6a22", q.aa(d - .022))
        q.gloss = .3
        return col, np.zeros_like(t)
    pts, rad = [], []
    for i in range(6):
        for t, r in ((0, .125), (.035, .1), (.5, .092), (.965, .1)):
            pts.append(a0 + axis * (i + t) / 6)
            rad.append(r)
    pts.append(a1)
    rad.append(.12)
    c.tube("RightHand", pts, rad, cane, 12)
    leaf = lambda q: (over(over(q.flat("#4f9a34"), "#8fcb4a", ss(.2, 1, q.v)), "#2f6a1e", q.aa(np.abs(q.dx(0)) - .006)), q.zero)  # noqa: E731
    for t, d in ((.985, (-.5, -.1, .3)), (.97, (.25, -.2, .5)), (.83, (-.55, -.15, .05)), (.82, (-.4, -.1, -.28)), (.66, (-.45, -.2, .12))):
        p = a0 + axis * t
        d = np.array(d)
        flat_strip(c, "RightHand", [p, p + d * .5 + (0, 0, .07), p + d + (0, 0, -.07)], [.02, .11, .075, .004], leaf, .15, (0, -1, 0), 10, 9)

    c.on("tail")
    back = c.front(0, -.2, back=True).y
    c.ball("LowerTorso", (0, back + .08, -.2), (.22, .2, .2), pelt(black, streak=.3), 18, 12, bump=1)
    c.on("body")
    return c.finish(1.06, 1.49)


# -------------------------------------------------------------------- foxy rue
def foxy_rue(dressed):
    orange, white, sock = "#e8742c", "#fff4e4", "#3a2420"
    keys = [(-.5, .34, .24, .28, 2.4), (-.18, .38, .27, .3, 2.4), (.3, .3, .23, .25, 2.3), (.8, .42, .3, .3, 2.4), (1.1, .46, .3, .31, 2.5),
            (1.32, .34, .24, .26, 2.3), (1.48, .17, .17, .18, 2)]
    c = rig("foxy-rue", dressed, orange, keys, .3, 1.48, ((.45, 0, 1.17), .3, .55, 1.04), ((.21, 0, -.25), .03, .72, 1.4), 235)
    ak = [(-.14, .06, .07), (0, .12, .125), (.55, .095, .1), (1.04, .075, .08), (1.18, .075, .08)]
    lk = [(-.2, .18, .2), (.1, .19, .22), (.72, .13, .14), (1.4, .095, .1), (1.56, .095, .1)]
    cz = 2.24

    def mask_(q, col):
        x, y, z = q.P[..., 0], q.P[..., 1], q.P[..., 2]
        edge = cz - .12 + .17 * ss(.12, .55, np.abs(x)) - .12 * ss(.55, .8, np.abs(x)) + .02 * np.sin(x * 34)
        col = over(col, white, q.aa(z - edge) * ss(.2, -.1, y) * (z > 1.3))
        col = blob(q, col, (0, -.6, cz + .08), (.085, .3, .26), "#f4923e", .05)
        col = blob(q, col, (0, .2, cz + .62), (.3, .5, .2), "#c9561c")
        return over(col, white, q.aa(np.abs(x) - .15) * (y < 0) * (z <= 1.3))

    def draw(f):
        for s in (1, -1):
            button_eye(f, s, .27, .09, .135, "#e0a018", orange, .3, .3)
            f.ink(sock, f.aa(f.ell(s * .415, .14, .06, .016, s * .55)))
            f.glow(s * .46, -.14, .08, .05, "#ff5a5a", .45)
            for k in range(3):
                f.ink("#8a5a48", f.aa(np.hypot(f.x - s * (.1 + .04 * k), f.z + .225 + .022 * (k % 2)) - .008))
        f.stroke([(.15, .34), (.28, .43), (.42, .39)], [.01, .026, .006], "#7a3014")
        f.stroke([(-.15, .29), (-.28, .31), (-.42, .3)], [.012, .026, .008], "#7a3014")
        f.stroke([(-.13, -.305), (-.02, -.345), (.09, -.33), (.19, -.265)], [.006, .017, .015, .006], "#3a1420")
        fill(f, [(.09, -.325), (.115, -.37), (.14, -.308)], "#ffffff")

    fp = pelt(orange, mask_, draw, cz)
    head(c, cz, .68, .54, .56, .58, fp, 2.3, 2.3, 1.02, neck=(1.35, .15, pelt(orange, mask_)))
    n = 8
    ys = np.linspace(-.34, -.92, n)
    c.tube("Head", [(0, y, cz - .22 + .02 * (i / (n - 1))) for i, y in enumerate(ys)], [.3, .27, .215, .17, .135, .11, .085, .04], fp, 20, flat=.72,
           up=(0, 0, 1), scale=1.8)
    c.ball("Head", (0, -.935, cz - .165), (.075, .055, .055), plain("#2c1a1e", .55), 14, 9, n=2.3)
    for s in (1, -1):
        pointed_ear(c, (s * .36, .02, cz + .4), (s * .7, .04, cz + 1.16), .27, orange, white, sock, (s * .03, 0, 0))
        tufts(c, "Head", [(s * .58, -.14, cz - .16 - .09 * i) for i in range(4)], [(s, -.05, -.05 - .28 * i) for i in range(4)], white,
              .15, .085, "cheek", None)
    tufts(c, "Head", [(x, -.3, cz + .52) for x in (-.08, .02, .12)], [(.3, -.7, .7), (.55, -.6, .75), (.9, -.5, .45)], "#f4923e", .17, .06, "crest")
    whiskers(c, .12, -.78, cz - .24, "#6a4030", .4, 2)
    hand_fur = pelt(sock)
    if not dressed:
        arms_ = lambda q: (lambda r: (over(r[0], sock, q.aa(1.62 - np.abs(q.P[..., 0]) * 0 - q.P[..., 2] - 1.2)), r[1]))(pelt(orange, mask_)(q))  # noqa: E731
        bare(c, 1.52, ak, 1.16, lk, 1.55, (.25, -1.96, .7, .32, .3), arms_, .15, "#2e3346")
        return c.finish(1.12, 1.5)
    c.hands(.155, hand_fur)

    c.on("trousers")

    def tweed(q):
        col = weave(q, "#3c4a5c", .14, 7)
        h = drape(q, 12, .6, .5, .05, .02, .25, .9, seed=2) + stacks(q, q.L - .2, .06, .025, 4, .05, 3)
        col = over(col, "#c9a870", q.aa(np.abs((q.X % .16) - .08) - .004) * .45)
        col = over(col, "#c9a870", q.aa(np.abs((q.Y % .16) - .08) - .004) * .35)
        h = seam(q, h, 0, 0, 0, q.L)
        return col, h
    c.trousers(.24, [(-.2, .18, .21), (.1, .19, .23), (.72, .13, .145), (1.3, .125, .135), (1.44, .125, .135)], 1.42, tweed, tweed, rings=18, segs=18)

    boots(c, .26, -1.98, .76, .38, .36, "#6e3f24", "#2a1a14", "#8a5530", -1.3, (.14, .155), trim="#e8b04a", gloss=.35, cuff="#8a5530")

    c.on("shirt")

    def waistcoat(q):
        x, z, y = q.P[..., 0], q.P[..., 2], q.P[..., 1]
        col = weave(q, "#7a2e38", .12, 3)
        h = drape(q, 8, 1.2, .5, .06, .015, .1, .5, seed=5)
        front = y < 0
        vee = (np.abs(x) - (z - .72) * .38) * front + (~front) * 1.0
        shirt = q.aa(vee)
        col = over(col, weave(q, "#f4ecd8", .03), shirt)
        col = over(col, "#e8b04a", q.aa(np.abs(vee) - .014))
        tie = np.maximum(np.abs(x) - (.035 + .06 * ss(1.3, .9, z)), np.maximum(.82 - z + np.abs(x) * .9, z - 1.3))
        col = over(col, "#2f6e62", q.aa(tie) * front)
        col = over(col, "#e8b04a", q.aa(tie) * front * ((z * 1.6 + x) % .11 < .022))
        h = h + q.aa(tie) * front * .025
        col = col * (1 - .3 * np.exp(-(np.abs(tie) / .012) ** 2) * front)[..., None]
        for zz in (.45, .6, .74):
            d = np.hypot(x - .02, z - zz) - .026
            col = over(col, "#e8b04a", q.aa(d) * front)
        return col, h
    c.torso(.16, 1.46, .04, waistcoat, 16, 34)

    c.on("trenchcoat")
    tan, tan_d = "#c9a06a", "#96703f"
    saved = c.tkeys
    c.tkeys = [(-1.05, .6, .46, .5, 2.3), (-.5, .5, .37, .43, 2.4), (-.18, .46, .33, .37, 2.4), (.3, .36, .27, .29, 2.3), (.8, .47, .34, .33, 2.4),
               (1.1, .5, .34, .34, 2.5), (1.32, .38, .28, .29, 2.3), (1.46, .25, .23, .24, 2)]

    def trench(q):
        col = weave(q, tan, .045, 2)
        col = col * (1 + .05 * np.sin((q.X + q.Y) * q.dens * 2 * math.pi / 5))[..., None]
        z, x, y = q.P[..., 2], q.P[..., 0], q.P[..., 1]
        h = drape(q, 26, 1.45, .8, .08, .03, .02, .55, jitter=.18, seed=9) + drape(q, 10, .7, .4, .05, .02, .6, .9, seed=4)
        for zz in (-.93, -.9):
            col = over(col, tan_d, q.aa(np.abs(z - zz) - .006) * ((q.X % .05) < .033))
        for s in (-1, 1):
            d = np.maximum(np.abs(x - s * .37) - .1, np.abs(z + .2 + s * x * .12 - .04) - .03)
            col = over(col, tan_d, q.aa(np.abs(d) - .008) * (y < .1))
            h = h + .03 * ss(.01, -.01, d) * (y < .1)
        h = seam(q, h, -q.W / 4, 0, -q.W / 4, q.L)
        col = over(col, tan_d, q.aa(np.abs(y - .0) - .007) * (np.abs(x) > .2) * (z < .2))
        inner = q.u > .5
        col = np.where(inner[..., None], weave(q, "#7a2e38", .05, 1), col)
        return col, h
    c.coat(-1.02, 1.42, .11, trench, 30, 33, gap=lambda t: .52 - .3 * math.sin(min(t / .62, 1) * math.pi / 2) + .42 * max(0, t - .72) / .28,
           thick=.05, bump=1)
    band(c, .3, .15, .14, plain(tan_d, .1, .08, lambda q, col, h: (over(col, "#c9a06a", q.aa(np.abs(np.abs(q.Y - q.L / 2) - .045) - .006)), h)), 36)
    c.tkeys = saved

    def cloth_tan(q):
        col = weave(q, tan, .045, 2)
        h = drape(q, 12, .55, .45, .05, .026, .3, .75, seed=3) + stacks(q, q.L - .22, .06, .025, 4, .05, 5)
        col = over(col, tan_d, q.aa(np.abs(q.Y - q.L + .16) - .045))
        h = h + q.aa(np.abs(q.Y - q.L + .16) - .045) * .018
        return col, h
    c.limb("Arm", -.14, 1.02, [(-.14, .07, .08), (.03, .17, .18), (.55, .14, .15), (1.02, .15, .16)], cloth_tan, rings=18, segs=16)
    for s in (1, -1):
        hand = ("Left" if s > 0 else "Right") + "LowerArm"
        o, d, _, end, _ = c.limbs[("Left" if s > 0 else "Right") + "Arm"]
        c.ball(hand, o + d * (end - .14) + V((s * .14, -.08, 0)), (.03, .03, .03), metal("#e8b04a"), 8, 6, share="cuffbtn")
    tree = c.bvh(TORSO)
    buckle = metal("#e8b04a")
    y = c.front(0, .3, tree=tree).y
    for dz, dx, w_, h_ in ((.085, 0, .11, 0), (-.085, 0, .11, 0), (0, .1, 0, .085), (0, -.1, 0, .085)):
        c.tube("LowerTorso", [(dx - w_, y - .025, .3 + dz - h_), (dx + w_, y - .025, .3 + dz + h_)], .022, buckle, 6, share="buckle")
    for s in (1, -1):
        pts = [(s * x_, c.front(s * x_, z_, tree=tree).y - .045, z_) for x_, z_ in ((.24, 1.3), (.23, 1.1), (.18, .86), (.12, .66))]
        flat_strip(c, "UpperTorso", pts, [.075, .13, .1, .012], plain("#b8905a", .05, .06), .22, (0, -1, 0))
        for z in (.55, .06):
            p = c.front(s * .19, z, tree=tree)
            c.ball(part_at(c, z), (s * .2, p.y - .02, z), (.045, .03, .045), plain("#5a3820", .4), 10, 7, share="coatbtn")

    c.on("scarf")

    def plaid(q):
        col = weave(q, "#2f7a6c", .09, 4)
        for per, w, color in ((.2, .05, "#e8b04a"), (.2, .012, "#fff4e4")):
            for g in (((q.Y + .05) % per) - per / 2, (q.X % per) - per / 2):
                col = over(col, color, q.aa(np.abs(g) - w / 2) * .55)
        rib = np.sin(q.u * 2 * math.pi * 40)
        return col, (q.noise(.15, .1, 3) - .5) * .03 + rib * .004
    hoop(c, "UpperTorso", 1.44, .27, .27, .1, plaid, .0, .08)
    hoop(c, "UpperTorso", 1.54, .2, .21, .075, plaid, .02, .02)
    y = c.front(.2, 1.2).y
    flat_strip(c, "UpperTorso", [(.12, -.33, 1.38), (.22, y - .12, 1.12), (.27, y - .14, .76), (.3, y - .1, .52)], [.1, .13, .14, .15], plaid, .22)
    for i in range(6):
        x = .19 + i * .045
        c.tube("UpperTorso", [(x, y - .1, .53), (x + .008, y - .1, .4)], [.016, .006], plain("#e8b04a"), 4, share="tassel")

    c.on("magnifier")
    g = np.array(c.grip(-1))
    a = g + (0, -.1, -.08)
    top = a + (-.2, -.06, .42)
    c.tube("RightHand", [a + (.07, 0, -.14), top], [.05, .042], plain("#6e3f24", .4, .06), 8)
    center = top + unit(top - a) * .25
    u_ = unit(np.cross(top - a, (0, 1, 0)))
    v_ = unit(top - a)
    c.tube("RightHand", [center + (u_ * math.cos(k) + v_ * math.sin(k)) * .26 for k in np.linspace(0, 2 * math.pi, 22, endpoint=False)], .045,
           metal("#e8b04a"), 9, closed=True)

    def lens(q):
        rel = q.P - center
        k = rel @ unit(u_ + v_)
        col = over(q.flat("#a8d8e8"), "#ffffff", (np.abs(k + .07) < .035) * .8 + (np.abs(k - .05) < .014) * .8)
        q.gloss = .5
        return col, q.zero
    c.ball("RightHand", center, (.24, .025, .24), lens, 20, 9, ao=False)

    c.on("tail")
    path = spline([(0, .34, -.3), (.2, .8, -.66), (.72, 1.02, -.7), (1.16, .96, -.28), (1.28, .86, .34), (1.1, .8, .8)], 30)
    rad = resample([.09, .2, .33, .37, .3, .18, .02], 30)
    tip_at = path[-1]

    def brush(q):
        col, h = fur(orange, "#ffa54a", "#b84a14", 5, None, .2)(q)
        w = fur("#fdf0dc", "#ffffff", "#d8c4a8", 6, None, .2)(q)[0]
        m = ss(.76, .8, q.v + .035 * np.sin(q.u * 50))
        col = col * (1 - m[..., None]) + w * m[..., None]
        return col, h * .8
    c.tube("LowerTorso", path, rad, brush, 18, bump=1)
    r = np.random.default_rng(4)
    for i in range(4, 29):
        t = unit(path[min(i + 1, 29)] - path[i - 1])
        side = unit(np.cross(t, (0, 0, 1)))
        for k in range(3):
            a = k * math.pi * 2 / 3 + i * .7 + r.uniform(-.3, .3)
            out = side * math.cos(a) + np.cross(side, t) * math.sin(a)
            white_ = i / 29 > .78
            tufts(c, "LowerTorso", [path[i] + out * rad[i] * .82], [out * .45 + t], "#fff4e4" if white_ else "#d8641e", .24, .07,
                  "tailw" if white_ else "tailo", "#ffffff" if white_ else "#f58a34")
    tufts(c, "LowerTorso", [tip_at] * 3, [(-.6, -.1, .6), (-.3, .1, .9), (-.8, 0, .3)], "#fff4e4", .26, .08, "tailw")
    c.on("body")
    return c.finish(1.12, 1.5)


# -------------------------------------------------------------------- capy pete
def capy_pete(dressed):
    brown, nose_b = "#b5824f", "#8a5c38"
    keys = [(-.5, .52, .4, .44, 2.5), (-.2, .57, .46, .48, 2.4), (.25, .56, .48, .45, 2.3), (.75, .6, .44, .43, 2.4), (1.05, .56, .38, .4, 2.5),
            (1.25, .42, .32, .34, 2.3), (1.4, .28, .27, .28, 2)]
    c = rig("capy-pete", dressed, brown, keys, .3, 1.4, ((.57, 0, 1.06), .34, .5, .94), ((.27, 0, -.35), .03, .55, 1.08), 230)
    ak = [(-.14, .08, .09), (0, .16, .17), (.5, .13, .14), (.94, .105, .11), (1.08, .105, .11)]
    lk = [(-.2, .25, .27), (.1, .26, .29), (.55, .18, .19), (1.08, .13, .14), (1.24, .13, .14)]
    cz = 2.08

    def tones(q, col):
        col = blob(q, col, (0, -.75, cz - .25), (.5, .42, .4), "#9a6c43", .08, 14)
        col = blob(q, col, (0, .2, cz + .7), (.6, .7, .3), "#9e6e40", .15, 8)
        x, z, y = q.P[..., 0], q.P[..., 2], q.P[..., 1]
        return over(col, "#d3a873", q.aa(np.abs(x) - .32) * (y < 0) * (z < 1.45))

    def draw(f):
        for s in (1, -1):
            f.glow(s * .44, .14, .17, .14, "#8a5c38", .6)
            button_eye(f, s, .43, .15, .11, "#5a341e", brown, .5)
            f.stroke([(s * .3, .32), (s * .43, .325), (s * .57, .31)], [.012, .024, .01], "#6a4224")
            f.ink("#3a2016", f.aa(f.ell(s * .14, -.14, .042, .065, s * .5)))
            f.glow(s * .52, -.08, .09, .055, "#e8605a", .5)
        f.stroke([(0, -.2), (0, -.34)], [.012, .012], "#4a2a18")
        f.stroke([(-.15, -.385), (0, -.345), (.15, -.385)], [.006, .017, .006], "#4a2a18")
        for i in range(7):
            f.ink("#6a4428", f.aa(np.hypot(np.abs(f.x) - (.1 + .045 * (i % 4)), f.z + .24 + .033 * (i // 4)) - .008))

    fp = pelt(brown, tones, draw, cz, .2)
    head(c, cz, .72, .52, .6, .66, fp, 3.0, 2.8, 1.04, neck=(1.25, .26, pelt(brown, tones, streak=.2)),
         segs=38 if dressed else 34, rows=28 if dressed else 26)
    c.ball("Head", (0, -.46, cz - .2), (.46, .3, .34), fp, *((26, 18) if dressed else (20, 14)), n=3.0, scale=1.6)
    c.ball("Head", (0, -.752, cz - .075), (.19, .05, .085), plain("#6e4630", .3, .08), 16, 10, n=3)
    for s in (1, -1):
        def ear(q, s=s):
            col, h = pelt(nose_b, streak=.2)(q)
            d = np.hypot(q.P[..., 0] - s * .6, (q.P[..., 2] - (cz + .6)) * .8)
            m = q.aa(d - .075) * (q.P[..., 1] < .02)
            return over(col, "#5a3220", m), h - m * .02
        c.ball("Head", (s * .6, .06, cz + .59), (.15, .09, .17), ear, 14, 10, bump=1)
        tufts(c, "Head", [(s * .66, -.1, cz - .25 - .09 * i) for i in range(3)], [(s, -.1, -.4 - .2 * i) for i in range(3)], brown, .12, .06, "cheek")
    whiskers(c, .3, -.72, cz - .24, "#f0dcc0", .3, 3)
    body = pelt(brown, tones, streak=.2)
    if not dressed:
        bare(c, 1.44, ak, 1.04, lk, 1.25, (.3, -1.72, .78, .46, .32), body, .2, "#3a6a78")
        return c.finish(1.1, 1.38)
    c.hands(.2, body)
    c.torso(.85, 1.4, .012, body, 7, 26, rim=(False, False))
    c.limb("Leg", .2, 1.27, lk, body, rings=10, segs=16, rim=(False, False))
    c.barefoot(.3, -1.66, .76, .44, .3)

    c.on("shoes")
    for s in (1, -1):
        part = ("Left" if s > 0 else "Right") + "Foot"
        X, Y = c.foot_frame(s, .3, .16)
        base = np.array((.3 * s, .02, -1.78))
        a = ring_angles(22)
        sn = np.sin(a)
        ring = lambda z, g: (base + X * ((.26 + g) * np.sign(np.cos(a)) * np.abs(np.cos(a)) ** .75)[:, None]  # noqa: E731
                             + Y * (np.where(sn < 0, .5 + g, .33 + g) * np.sign(sn) * np.abs(sn) ** .75)[:, None] + (0, 0, z))

        def foam(q):
            z = q.P[..., 2] + 1.78
            col = weave(q, "#3fa7a0", .03)
            col = over(col, "#fff2dc", q.aa(np.abs(z - .065) - .022))
            return col, (q.noise(.03, .03, 2) - .5) * .008
        c.surf(part, [ring(z, g) for z, g in ((.0, -.02), (.02, .015), (.11, .015), (.135, -.015))], foam, kind="solid")
        arch = []
        for k in np.linspace(-1.35, 1.35, 11):
            arch.append(base + X * .27 * math.sin(k) - Y * .24 + (0, 0, .1 + .24 * math.cos(k) ** .8 if abs(k) < 1.34 else .1))

        def slide_strap(q):
            col = weave(q, "#2f8f8a", .04)
            d = np.abs(((q.Y + .03) % .12) - .06)
            col = over(col, "#fff2dc", q.aa(d - .014) * (q.Y > .2) * (q.Y < q.L - .2))
            q.gloss = .2
            return col, q.zero
        c.tube(part, arch, .13, slide_strap, 10, flat=.28, up=(0, 1, 0))
    c.on("body")

    c.on("robe")
    robe_c, stripe, trim = "#f2eadc", "#3fa7a0", "#e8893a"
    rk = [(-.72, .68, .6, .62, 2.4), (-.3, .63, .54, .54, 2.4), (.25, .6, .53, .49, 2.3), (.75, .64, .48, .47, 2.4), (1.05, .6, .42, .44, 2.5),
          (1.25, .46, .37, .38, 2.3), (1.4, .33, .32, .33, 2)]

    def terry(q):
        col = weave(q, robe_c, .06, 3)
        h = (q.noise(.035, .035, 5) - .5) * .022 + drape(q, 20, 1.3, .7, .08, .032, .02, .55, jitter=.3, seed=2)
        a = q.dx(0)
        for off, w in ((0, .055), (.095, .013), (-.095, .013)):
            col = over(col, stripe, q.aa(np.abs(((a - off + .17) % .34) - .17) - w))
        return col, h

    def robe(q):
        col, h = terry(q)
        x, z, y = q.P[..., 0], q.P[..., 2], q.P[..., 1]
        front = y < 0
        vee = np.abs(x + .02 * (z < .3)) - np.clip((z - .42) * .34, 0, 1)
        h = seam(q, h, 0, 0, 0, q.L * .5)
        for s in (-1, 1):
            d = np.maximum(np.abs(x - s * .36) - .16, np.abs(z + .12) - .16)
            col = over(col, trim, q.aa(np.abs(z - .02) - .025) * q.aa(np.abs(x - s * .36) - .16) * front)
            col = col * (1 - .28 * np.exp(-(np.abs(d) / .014) ** 2) * front)[..., None]
            h = h + .03 * ss(.015, -.015, d) * front
        col = over(col, trim, q.aa(z + .63))
        chest = q.aa(vee) * front * (z > .42)
        col = over(col, pelt(brown, tones, streak=.2)(q)[0], chest)
        return col, h * (1 - chest)
    c.torso(-.72, 1.34, .045, robe, 26, 40, keys=rk)

    def robe_arm(q):
        col, h = terry(q)
        h = h + stacks(q, q.L - .3, .07, .03, 4, .06, 4)
        m = q.aa(q.L - .15 - q.Y)
        col = over(col, weave(q, trim, .06), m)
        return col, h + m * .02
    c.limb("Arm", -.14, .9, [(-.14, .09, .1), (.04, .22, .23), (.5, .19, .2), (.9, .22, .23)], robe_arm, rings=16, segs=18)
    tree = c.bvh(TORSO)
    shawl = plain(trim, .02, .1, lambda q, col, h: (col, (q.noise(.03, .03, 8) - .5) * .02))
    for s in (1, -1):
        pts = [(s * x_, c.front(s * x_, z_, tree=tree).y - .04, z_) for x_, z_ in ((.29, 1.22), (.24, 1.0), (.14, .72), (.02, .44), (-.05, .34))]
        flat_strip(c, "UpperTorso", [(s * .31, .1, 1.39), (s * .34, -.2, 1.34)] + pts, [.09, .11, .12, .1, .06, .035, .03], shawl, .4, (0, -1, 0), 10, 18)
    c.tube("UpperTorso", [(-.31, .1, 1.39), (-.22, .3, 1.36), (0, .37, 1.34), (.22, .3, 1.36), (.31, .1, 1.39)], .09, shawl, 8)

    c.on("belt")
    cord = plain(trim, .02, .1, lambda q, col, h: (col * (1 - .2 * (np.abs(q.Y - q.L / 2) < .012))[..., None], h))
    band(c, .24, .16, .09, cord, 40, keys=rk)
    y = c.front(0, .24).y
    c.ball("LowerTorso", (.02, y - .04, .24), (.11, .075, .09), cord, 14, 10)
    for x, z1, k in ((-.11, -.32, -1), (.13, -.22, 1)):
        flat_strip(c, "LowerTorso", [(.02, y - .09, .2), (x * .8, y - .14, -.02), (x * 1.2, y - .1, z1)], [.05, .065, .07], cord, .3)
        for i in range(-2, 3):
            c.tube("LowerTorso", [(x * 1.2 + i * .022, y - .1, z1), (x * 1.2 + i * .035, y - .1, z1 - .12)], [.014, .006], cord, 4, share="fray")

    c.on("towel")

    def towel(q):
        col = weave(q, "#ffffff", .05, 6)
        h = (q.noise(.03, .03, 9) - .5) * .02
        x = q.P[..., 0]
        for x0, w in ((.22, .035), (.3, .013), (-.22, .035), (-.3, .013)):
            col = over(col, stripe, q.aa(np.abs(x - x0) - w))
        col = col * (1 - .18 * np.exp(-((q.P[..., 2] - (cz + .72)) / .012) ** 2))[..., None]
        return col, h
    c.ball("Head", (0, -.02, cz + .72), (.4, .32, .085), towel, 26, 12, n=4.0, bump=1)
    c.on("orange")

    def peel(q):
        col = weave(q, "#ff9a1f", .05, 2)
        pit = np.clip(q.noise(.025, .025, 3) * 4 - 2.4, 0, 1)
        col = over(col, "#e0780f", pit)
        q.gloss = .3
        return col, -pit * .012
    oz = cz + 1.02
    c.ball("Head", (0, -.04, oz), (.26, .26, .23), peel, 20, 14, n=2.2, bump=1)
    c.ball("Head", (0, -.04, oz + .23), (.035, .035, .025), plain("#5a7a2a"), 8, 6)
    leaf = lambda q: (over(over(q.flat("#4f9a34"), "#8fcb4a", ss(.3, 1, q.v)), "#2f6a1e", q.aa(np.abs(q.dx(0)) - .006)), q.zero)  # noqa: E731
    flat_strip(c, "Head", [(0, -.04, oz + .24), (.14, -.08, oz + .33), (.3, -.1, oz + .27)], [.02, .1, .008], leaf, .15, (0, 0, 1), 10, 9)

    c.on("mug")
    g = np.array(c.grip(-1))
    m = g + (-.08, -.24, -.02)

    def ceramic(q):
        z = q.P[..., 2] - m[2]
        col = weave(q, "#d84a3c", .015)
        col = over(col, "#fff2dc", q.aa(np.abs(z - .12) - .018) + q.aa(np.abs(z + .12) - .018))
        ang = np.arctan2(q.P[..., 0] - m[0], -(q.P[..., 1] - m[1]))
        a, b = ang * .2, z
        d = np.hypot(a, b) - .065
        col = over(col, "#fff2dc", q.aa(d))
        col = over(col, "#d84a3c", q.aa(np.minimum(np.hypot(np.abs(a) - .026, b - .016) - .011, np.maximum(np.abs(np.hypot(a, b - .01) - .032) - .006, b + .012))))
        coffee = (q.N[..., 2] > .7) * (z > .1) * (np.hypot(q.P[..., 0] - m[0], q.P[..., 1] - m[1]) < .17)
        col = over(col, "#5a3018", coffee * 1.0)
        q.gloss = .45
        return col, q.zero
    lathe(c, "RightHand", m, [(.03, -.21), (.17, -.22), (.195, -.19), (.2, .19), (.19, .22), (.17, .21), (.16, .15), (.03, .15)], ceramic, 22, bump=0)
    c.tube("RightHand", spline([m + (.17, .02, .13), m + (.3, .05, .08), m + (.3, .05, -.08), m + (.17, .02, -.13)], 10), .038, plain("#d84a3c", .45), 8)
    for dx in (-.06, .07):
        c.tube("RightHand", spline([m + (dx, 0, .27), m + (dx + .07, 0, .38), m + (dx - .03, 0, .5), m + (dx + .03, 0, .62)], 10),
               resample([.012, .032, .03, .004], 10), plain("#f8f4ee"), 6, ao=False)
    c.on("body")
    return c.finish(1.1, 1.38)


# -------------------------------------------------------------------- axo lottie
def axo_lottie(dressed):
    pink, gill, deep = "#ffb3c4", "#ff5c8a", "#d8346a"
    keys = [(-.45, .39, .29, .33, 2.4), (-.15, .43, .32, .35, 2.4), (.25, .34, .27, .27, 2.3), (.7, .4, .3, .29, 2.4), (.95, .42, .29, .29, 2.5),
            (1.12, .31, .23, .25, 2.3), (1.28, .18, .18, .19, 2)]
    c = rig("axo-lottie", dressed, pink, keys, .28, 1.28, ((.41, 0, .99), .34, .46, .9), ((.22, 0, -.25), .03, .6, 1.18), 240)
    ak = [(-.14, .06, .07), (0, .11, .115), (.46, .095, .1), (.9, .08, .085), (1.03, .08, .085)]
    lk = [(-.2, .2, .22), (.1, .21, .24), (.6, .14, .15), (1.18, .11, .12), (1.34, .11, .12)]
    cz = 1.98

    def freckle(q, col):
        x, z, y = q.P[..., 0], q.P[..., 2], q.P[..., 1]
        col = over(col, "#ffe0e6", q.aa(z - (cz - .24 + .1 * (x / .7) ** 2)) * ss(.1, -.2, y) * (z > 1.3))
        for p, r in (((.1, -.5, cz + .46), .05), ((-.04, -.52, cz + .52), .032), ((-.14, -.5, cz + .43), .026), ((.55, .3, cz + .3), .06), ((-.4, .45, cz + .1), .07)):
            col = blob(q, col, p, (r, r, r), "#ff8aa8", .08)
        return col

    def draw(f):
        for s in (1, -1):
            button_eye(f, s, .42, .05, .135, "#7a3cc0", pink)
            f.stroke([(s * .32, .28), (s * .42, .32), (s * .52, .28)], [.006, .018, .006], "#c04a74")
            f.glow(s * .52, -.17, .1, .06, "#ff4f80", .75)
            for k in range(3):
                x0 = s * (.47 + .055 * k)
                f.stroke([(x0 + s * .012, -.135), (x0 - s * .012, -.2)], [.006, .006], "#e8487a")
        inside = np.maximum(np.maximum(f.z - (-.15 + .05 * (f.x / .23) ** 2), -.34 + .22 * (f.x / .23) ** 2 - f.z), np.abs(f.x) - .23)
        f.ink("#8a2048", f.aa(inside - .016))
        f.ink("#a8244c", f.aa(inside))
        f.ink("#ff7f9a", f.aa(np.maximum(inside, f.ell(.02, -.34, .13, .09))))
        f.ink("#d85878", f.aa(np.abs(f.x - .02) - .006) * f.aa(np.maximum(inside, f.ell(.02, -.34, .11, .07))))
        for s in (-1, 1):
            f.stroke_poly([(s * .21, -.085), (s * .25, -.11), (s * .235, -.15)], [.004, .012, .004], "#8a2048")
            f.ink("#c04a74", f.aa(f.ell(s * .07, -.05, .012, .018)))
    fp = pelt(pink, freckle, draw, cz, .03, gloss=.1)
    skin_ = pelt(pink, freckle, streak=.03, gloss=.1)
    head(c, cz, .78, .55, .55, .56, fp, 2.5, 2.3, 1.08, neck=(1.12, .17, skin_),
         segs=38 if dressed else 32, rows=28 if dressed else 24)
    frill = lambda q: (over(over(q.flat(deep), gill, ss(.0, .5, q.v)), "#ff9cba", ss(.55, 1, q.v)), q.zero)  # noqa: E731

    def stalk(q):
        col = weave(q, pink, .02)
        col = over(col, gill, ss(.15, .7, q.v))
        return col, (q.noise(.04, .04, 3) - .5) * .012
    for s in (1, -1):
        for i, (z0, dz, ln) in enumerate(((.3, .5, .62), (.08, .12, .68), (-.16, -.22, .56))):
            root = np.array((s * .66, .06, cz + z0))
            d = unit(np.array((s * .78, .14, dz)))
            path = spline([root, root + d * ln * .5 + (0, 0, .07), root + d * ln + (0, 0, .02 if i < 2 else -.02)], 8)
            c.tube("Head", path, resample([.11, .085, .035], 8), stalk, 8 if dressed else 7, bump=1)
            for j in range(1, 8):
                t = unit(path[min(j + 1, 7)] - path[j - 1])
                nrm = unit(np.cross(t, (0, 1, 0)))
                for k in (-1, 1):
                    out = unit(nrm * k + t * .65)
                    ll = .13 * (1 - .35 * abs(j - 4) / 4)
                    c.tube("Head", [path[j], path[j] + out * ll * .55, path[j] + out * ll], [.042, .038, .022], frill, 5 if dressed else 3, share="frill", ao=False)
    if not dressed:
        bare(c, 1.32, ak, 1.0, lk, 1.34, (.26, -1.72, .66, .34, .28), skin_, .155, "#7a5ac0", bib=True)
        return c.finish(1.07, 1.31)
    c.hands(.155, skin_)
    c.limb("Leg", .25, 1.2, lk, skin_, rings=10, segs=14, rim=(False, False))
    mint, lilac, cream, butter = "#8ee0cd", "#a78be8", "#fff6ea", "#ffe27a"

    def stripy(q):
        col = weave(q, cream, .03, 2)
        t = (q.Y / .2) % 1
        col = over(col, lilac, q.aa((np.abs(t - .25) - .2) * .2))
        col = over(col, "#ff9cb8", q.aa((np.abs(t - .75) - .05) * .2))
        h = drape(q, 10, .6, .4, .05, .02, .2, .8, seed=4)
        return col, h

    c.on("shirt")
    c.torso(.2, 1.26, .04, stripy, 14, 30)

    def stripy_arm(q):
        col, h = stripy(q)
        h = h + stacks(q, q.L - .2, .05, .028, 4, .05, 3)
        m = q.aa(q.L - .1 - q.Y)
        col = over(col, ribbed(lilac)(q)[0], m)
        return col, h
    c.limb("Arm", -.14, .92, [(-.14, .07, .08), (.03, .16, .17), (.46, .13, .14), (.8, .14, .15), (.92, .105, .11)], stripy_arm, rings=16, segs=16)
    hoop(c, "UpperTorso", 1.27, .22, .225, .048, ribbed(lilac), .015)

    c.on("socks")
    ruffle = lambda q: (over(ribbed(cream, 2)(q)[0], lilac, q.aa(np.abs(q.Y - .08) - .02)), ribbed(cream)(q)[1] * 1.6)  # noqa: E731
    c.limb("Leg", .84, 1.2, [(.84, .155, .165), (.92, .135, .145), (1.2, .135, .145)], ruffle, rings=8, segs=16, rim=(True, True))
    hoop_z = -.25 - .84
    for s in (1, -1):
        part = ("Left" if s > 0 else "Right") + "LowerLeg"
        ring = [(s * .248 + .158 * math.cos(k), .168 * math.sin(k), hoop_z + .012 * math.sin(k * 9)) for k in np.linspace(0, 2 * math.pi, 27)[:-1]]
        c.tube(part, ring, .03, plain(cream), 6, closed=True, share="frillsock")
    c.sneakers(.26, -1.74, .86, .5, .5, look("#ffffff", "#fff6ea", "#8ee0cd", "#a78be8", "#ff9cb8", "#ffe27a", "#ff9cb8", "#ffc4d4"))

    def denim_(q, seed=0):
        col = weave(q, mint, .05, seed)
        col = col * (1 + .05 * np.sin((q.X * .8 + q.Y) * q.dens * 2 * math.pi / 4.6))[..., None]
        return col

    c.on("bottom")
    bubble = [(-.6, .47, .4, .42, 2.3), (-.52, .66, .58, .6, 2.2), (-.32, .73, .65, .67, 2.2), (-.06, .62, .53, .56, 2.3), (.2, .43, .36, .37, 2.3),
              (.36, .4, .33, .33, 2.3)]

    def puff(q):
        col = denim_(q, 2)
        k = q.u * 20
        w = np.exp(-(((k % 1) - .5) / .14) ** 2)
        hem = ss(.3, .02, q.v)
        top = ss(.55, .9, q.v)
        h = w * (hem + top) * .035 - .5 * .035 * (hem + top) + drape(q, 16, 1.4, .5, .07, .025, .15, .75, jitter=.3, seed=6)
        col = col * (1 - .12 * ((1 - w) * (hem + top)))[..., None]
        for i in range(22):
            x = (i + .5 * (i % 2)) / 22 * q.W - q.W / 2
            y = q.L * (.34 + .2 * (i % 2))
            a, b = q.dx(x), q.Y - y
            d = np.hypot(a, b) - .034 * (1 + .35 * np.cos(5 * np.arctan2(b, a)))
            col = over(col, cream, q.aa(d))
            col = over(col, butter, q.aa(np.hypot(a, b) - .013))
        col = over(col, lilac, q.aa(np.abs(q.Y - .09) - .022))
        col, h = stitch(q, col, h, -q.W / 2, .14, q.W / 2, .14, cream)
        return col, h
    c.torso(-.6, .34, .03, puff, 18, 48, keys=bubble)
    band(c, .33, .14, .085, plain(lilac, .05, .07, lambda q, col, h: (stitch(q, col, h, -q.W / 2, q.L / 2, q.W / 2, q.L / 2, cream))), 36)

    def bib(q):
        col = denim_(q, 3)
        h = drape(q, 6, .4, .4, .05, .012, .1, .9, seed=2)
        x, z, y = q.P[..., 0], q.P[..., 2], q.P[..., 1]
        d = np.maximum(np.abs(x) - .17, np.abs(z - .6) - .12)
        col = over(col, cream, q.aa(np.abs(d) - .008) * (y < 0))
        h = h + .02 * ss(.01, -.01, d) * (y < 0)
        col = over(col, cream, q.aa(np.abs(z - .84) - .006) * ((q.X % .05) < .033) * (np.abs(x) < .28) * (y < 0))
        heart_x, heart_z = x / .085, (z - .6) / .085
        hd = (heart_x ** 2 + heart_z ** 2 - 1) ** 3 - heart_x ** 2 * heart_z ** 3
        col = over(col, "#ff7fa4", np.clip(.5 - hd * 3, 0, 1) * (y < 0))
        return col, h
    c.on("bib")
    bk = c.tkeys
    seg_ = 16
    for back, z1 in ((False, .9), (True, .72)):
        rows = []
        for z in np.linspace(.34, z1, 7):
            w = .29 - .03 * (z - .34)
            xs = np.linspace(-w, w, seg_)[::-1 if back else 1]
            outer = [np.array((x, c.front(x, z, back=back).y + (.035 if back else -.035), z)) for x in xs]
            inner = [p + (0, -.035 if back else .035, 0) for p in outer]
            rows.append(np.array(outer + inner[::-1]))
        c.surf("UpperTorso", rows, bib, cap="strip", kind="solid")
    tree = c.bvh(TORSO)
    for s in (1, -1):
        strap(c, s * .22, .82, 1.22, plain(mint, .05, .07), .06, tree)
        p = c.front(s * .22, .84, tree=tree)
        c.ball("UpperTorso", (s * .22, p.y - .045, .84), (.05, .032, .05), plain(butter, .5), 12, 8, share="dbtn")

    c.on("tail")
    path = spline([(0, .34, -.2), (.22, .82, -.55), (.66, 1.0, -.55), (1.02, .92, -.22), (1.14, .86, .22)], 20)

    def fin(q):
        col = weave(q, "#ff86a8", .02)
        rays = np.abs(np.sin(q.Y * 2 * math.pi / .34 + np.abs(q.dx(0)) * 7))
        col = over(col, deep, np.clip(1 - rays * 3, 0, 1) * .22)
        col = over(col, "#ffd0dc", ss(.75, 1, q.v))
        return col, rays * .006
    core = resample([.15, .13, .1, .065, .02], 20)
    c.tube("LowerTorso", path, core, skin_, 14, bump=1)
    c.tube("LowerTorso", path + (0, 0, .02), resample([.09, .2, .28, .23, .02], 20), fin, 14, flat=.2, up=(.3, -1, 0), bump=1, share=None)

    c.on("bow")
    pin = plain(butter, .25, .05)
    for s in (1, -1):
        c.ball("Head", (.36 + s * .13, -.4, cz + .48 - s * .035), (.14, .07, .1), pin, 14, 9, n=2.5)
        flat_strip(c, "Head", [(.36, -.45, cz + .46), (.36 + s * .07, -.5, cz + .36), (.36 + s * .13, -.52, cz + .25)], [.04, .055, .03], pin, .25, (0, -1, 0), 8, 8)
    c.ball("Head", (.36, -.46, cz + .48), .06, plain("#ff9cb8", .35), 12, 8)
    c.on("body")
    return c.finish(1.08, 1.31)


GENRE = "Critters"
CAST = {"mochi-cat": mochi_cat, "chomp-shark": chomp_shark, "ribbit-frank": ribbit_frank, "bamboo-bao": bamboo_bao, "foxy-rue": foxy_rue, "capy-pete": capy_pete, "axo-lottie": axo_lottie}
