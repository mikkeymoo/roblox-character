"""Shared anatomy and clothing builders, then one function per character."""
import math

from kit import Character, V, side_name, smooth
from looks import LOOKS
from mathutils import Matrix

FRONT = V((0, -1, 0))


def interp(keys, x):
    """Monotone-ish Hermite through (x, a, b, ...) keys."""
    if x <= keys[0][0]:
        return keys[0][1:]
    if x >= keys[-1][0]:
        return keys[-1][1:]
    j = max(i for i, k in enumerate(keys) if k[0] <= x)
    a, b = keys[j], keys[j + 1]
    h = b[0] - a[0]
    t = (x - a[0]) / h

    def slope(i, c):
        if i in (0, len(keys) - 1):
            return 0.0 if 0 < i else (keys[1][c] - keys[0][c]) / (keys[1][0] - keys[0][0])
        d0 = (keys[i][c] - keys[i - 1][c]) / (keys[i][0] - keys[i - 1][0])
        d1 = (keys[i + 1][c] - keys[i][c]) / (keys[i + 1][0] - keys[i][0])
        return 0.0 if d0 * d1 <= 0 else 2 * d0 * d1 / (d0 + d1)

    out = []
    for c in range(1, len(a)):
        m0, m1 = slope(j, c), slope(j + 1, c)
        out.append((2 * t ** 3 - 3 * t * t + 1) * a[c] + (t ** 3 - 2 * t * t + t) * h * m0
                   + (3 * t * t - 2 * t ** 3) * b[c] + (t ** 3 - t * t) * h * m1)
    return tuple(out)


def stack(layers, make):
    """layers: (from, to, offset, color, piece, rings). Returns rings, colors and ring positions."""
    rings, cols, at = [], [], []
    for a, b, off, color, piece, count in layers:
        for i in range(count):
            x = a + (b - a) * i / (count - 1)
            if rings:
                cols.append((color, piece))
            rings.append(make(x, off))
            at.append(x)
    return rings, cols, at


def nearest(at, x):
    return min(range(1, len(at) - 1), key=lambda i: abs(at[i] - x))


class Figure(Character):
    def __init__(self, slug, dressed, undershirt=False):
        super().__init__(slug, LOOKS[slug]["palette"])
        self.dressed = dressed
        self.undershirt = undershirt  # skip the vest so the shirt under it has a full torso

    # ------------------------------------------------------------ body
    def torso(self, keys, layers, waist, neck, blend=0.2, segs=20):
        """keys: (z, half width, front depth, back depth, exponent)."""
        self.tkeys = keys
        if self.undershirt:
            layers = [l for l in layers if l[4] == "bottom"] + [(.2, keys[-1][0], .05, "shirt", "shirt", 12)]

        def make(z, off):
            rx, rf, rb, n = interp(keys, z)
            return (V((0, 0, z)), rx + off, rf + off, rb + off, n)

        rings, cols, at = stack(layers, make)
        cut = nearest(at, waist)
        self.waist = (at[cut], blend)
        self.joints["UpperTorso"] = V((0, 0, at[cut]))
        self.joints["Head"] = V((0, 0, neck))
        self.loft("LowerTorso", rings, cols, segs, [(cut, "UpperTorso")])

    def limb(self, kind, s, origin, tilt, keys, layers, mid, end, blend=0.16, segs=12):
        """keys: (distance from joint, half width, half depth)."""
        side = side_name(s)
        o = V((origin[0] * s, origin[1], origin[2]))
        d = V((math.sin(tilt) * s, 0, -math.cos(tilt)))
        Y = V((0, 1, 0))
        X = Y.cross(d)

        def make(x, off):
            r = interp(keys, x)
            return (o + d * x, r[0] + off, r[1] + off, r[1] + off, 2.0)

        rings, cols, at = stack(layers, make)
        a, b = nearest(at, mid), nearest(at, end)
        assert a < b < len(at) - 1, (at, a, b)
        names = [f"{side}{p}{kind}" for p in ("Upper", "Lower")] + [side + ("Hand" if kind == "Arm" else "Foot")]
        for n, x in zip(names, (0, at[a], at[b])):
            self.joints[n] = o + d * x
        self.limbs[side + kind] = (o, d, at[a], at[b], blend)
        self.loft(names[0], rings, cols, segs, [(a, names[1]), (b, names[2])], frame=(X, Y))
        return o, d, X

    def arms(self, origin, tilt, keys, layers, mid, end, hand=0.2, color="skin", blend=0.16):
        for s in (1, -1):
            o, d, X = self.limb("Arm", s, origin, tilt, keys, layers, mid, end, blend)
            self.hand(s, o + d * (end + hand * 0.75), d, hand, color)

    def hand(self, s, c, d, r, color):
        part = side_name(s) + "Hand"
        X = V((0, 1, 0)).cross(d)
        rot = Matrix((X, V((0, 1, 0)), d)).transposed()
        if self.dressed and color == "glove":
            self.piece = "gloves"
        self.ball(part, c, (r * 0.62, r * 0.95, r * 0.95), color, 10, 6, rot)
        for i in range(4):
            y = (i - 1.5) * r * 0.46
            ln = r * (1.0 if i in (1, 2) else 0.82)
            p = c + d * r * 0.55 + V((0, y, 0))
            curl = V((-s, 0, 0)) * r * 0.22
            self.tube(part, [p, p + d * ln * 0.6, p + d * ln + curl, p + d * ln * 1.12 + curl * 1.3],
                      [r * 0.24, r * 0.25, r * 0.22, r * 0.1], color, 6)
        t = c + FRONT * r * 0.6 - d * r * 0.1
        self.tube(part, [t, t + FRONT * r * 0.5 + d * r * 0.3, t + FRONT * r * 0.62 + d * r * 0.72],
                  [r * 0.26, r * 0.25, r * 0.15], color, 6)
        self.piece = "body"

    def legs(self, origin, keys, layers, mid, end, blend=0.14, splay=0.0):
        # Run the thigh up inside the hips so trousers read as trousers, not briefs over leggings.
        keys = [(-.34, keys[1][1] * .8, keys[1][2] * .8), (-.12, keys[1][1] * .97, keys[1][2] * .97)] + keys[1:]
        layers = [(-.34, *layers[0][1:5], layers[0][5] + 2)] + layers[1:]
        for s in (1, -1):
            self.limb("Leg", s, origin, splay, keys, layers, mid, end, blend)

    def feet(self, x, floor, length, width, height, lace="white", upper="shoe", turn=0.14):
        """Chunky sneakers when dressed, bare feet otherwise. Built as stacked footprints."""
        for s in (1, -1):
            part = side_name(s) + "Foot"
            L, W = length, width / 2
            if not self.dressed:
                L, W = L * 0.86, W * 0.8
            Y = V((math.sin(turn) * s, math.cos(turn), 0))
            X = V((Y.y, -Y.x, 0))
            h = height
            if self.dressed:
                self.piece = "shoes"
                prof = [(0, .92, .94, "sole"), (.05, 1, 1, "sole"), (.24, 1, 1, "sole"), (.27, .93, .94, "sole"),
                        (.29, .9, .92, upper), (.42, .9, .88, upper), (.55, .84, .7, upper), (.68, .74, .46, upper),
                        (.82, .66, .3, upper), (.95, .66, .27, upper), (1, .6, .24, upper)]
            else:
                prof = [(0, .85, .9, "skin"), (.06, .97, .98, "skin"), (.25, 1, .97, "skin"), (.42, .9, .72, "skin"),
                        (.6, .72, .42, "skin"), (.85, .6, .28, "skin"), (1, .55, .24, "skin")]
            c = V((x * s, 0.02, floor))
            rings = [(c + V((0, 0, h * z)), W * w, L * 0.66 * f, L * 0.34 * min(1, 0.72 + 0.28 * w), 2.6)
                     for z, w, f, _ in prof]
            self.loft(part, rings, [p[3] for p in prof[1:]], 16, frame=(X, Y))
            if self.dressed:
                tree = self.bvh(part)
                for i in range(3):
                    path = []
                    for u in (-.5, 0, .5):
                        q = c + X * W * u - Y * L * (0.2 + 0.11 * i)
                        hit = tree.ray_cast(q + V((0, 0, 3)), V((0, 0, -1)))[0]
                        path.append((hit or q) + V((0, 0, .012)))
                    self.tube(part, path, 0.028, lace, 5)
                for u in (-1, 1):  # side flash
                    path = []
                    for t in (0.05, 0.3, 0.55):
                        q = c - Y * L * (t - 0.2) + V((0, 0, h * (0.36 + 0.22 * (0.55 - t))))
                        hit = tree.ray_cast(q + X * u * 2, X * -u)[0]
                        path.append((hit or q))
                    self.tube(part, path, [.015, .035, .02], "sole", 5)
            else:
                for i in range(5):
                    u = (i - 2) / 2.4
                    r = W * (0.27 if i != (0 if s > 0 else 4) else 0.36)
                    p = c + X * W * u * 0.95 - Y * L * (0.62 - 0.1 * abs(u)) + V((0, 0, r * 0.95))
                    self.ball(part, p, r, "skin", 7, 5)
            self.piece = "body"

    # ------------------------------------------------------------ head
    def head(self, cz, rx, rf, rb, rz, n=2.3, jaw=1.0, color="skin", neck=None, segs=24, rows=15):
        """jaw widens (>1) or narrows (<1) the lower half."""
        self.h = (cz, rx, rf, rb, rz, n, jaw)
        rings = [self.head_ring(cz - rz * math.cos(math.pi * i / rows)) for i in range(1, rows)]
        if neck:
            z0, r = neck
            self.loft("Head", [(V((0, 0.03, z0 + (cz - rz * .6 - z0) * i / 3)), r, r, r, 2) for i in range(4)],
                      [color] * 3, 12)
        self.loft("Head", rings, [color] * (len(rings) - 1), segs)

    def head_ring(self, z, off=0.0):
        cz, rx, rf, rb, rz, n, jaw = self.h
        t = max(-1, min(1, (z - cz) / rz))
        q = max(0.02, 1 - abs(t) ** 2.4) ** (1 / 2.2)
        j = 1 + (jaw - 1) * smooth(-t * 1.2 + 0.2)
        return (V((0, 0, z)), rx * q * j + off, rf * q * (1 + (j - 1) * .5) + off, rb * q + off, n)

    def eyes(self, x, z, r, look=(0, 0), lid=0.0, iris="iris", brow=None, brow_tilt=0.0, wonky=0.0, onto="Head"):
        """lid 0..1 lowers a skin-colored eyelid. wonky points the eyes apart."""
        for s in (1, -1):
            rr = r * (1 + wonky * 0.18 * s)
            p, _ = self.hit(onto, x * s, z)
            c = p + V((0, rr * 0.42, 0))
            self.ball("Head", c, rr, "white", 14, 9)
            d = V((look[0] + wonky * 0.35 * s, -1, look[1] + wonky * 0.2 * s)).normalized()
            q = V((0, 0, 1)).rotation_difference(d).to_matrix()
            self.ball("Head", c + d * rr * 0.80, (rr * .52, rr * .52, rr * .24), iris, 12, 6, q)
            self.ball("Head", c + d * rr * 0.93, (rr * .3, rr * .3, rr * .16), "black", 10, 6, q)
            self.ball("Head", c + d * rr * 1.04 + V((-.13, 0, .16)) * rr, rr * .11, "white", 6, 4)
            if lid:
                self.ball("Head", c + V((0, rr * 0.06, rr * (0.95 - 0.75 * lid))), (rr * 1.12, rr * 1.1, rr * 0.8),
                          "skin", 14, 7)
            if brow:
                w, t = brow
                self.rect("Head", x * s, z + r * 1.45 + wonky * 0.05 * s, w, t, "hair", nu=5, nv=2, lift=0.07,
                          tilt=brow_tilt * s, round_=0.9, onto=onto)

    def smile(self, z, w, h, curve=0.12, teeth=True, tongue=False, lift=0.02, gap=False, onto=None):
        def shape(top, low, k=1.0):
            def fn(s, t):
                u = (s - 0.5) * 2 * k
                hi = z + curve * u * u - top * h
                lo = z + curve * u * u - low * h * max(0.04, 1 - u * u)
                lo = min(lo, hi - 0.004)
                return u * w / 2, lo + (hi - lo) * t
            return fn
        self.patch("Head", shape(0, 1), "mouth", 10, 3, lift, onto=onto)
        if teeth:
            self.patch("Head", shape(0.02, 0.36, 0.8), "white", 8, 1, lift + 0.025, onto=onto)
            if gap:
                self.rect("Head", 0, z - h * .15, w * .1, h * .28, "mouth", nu=1, nv=1, lift=lift + .034, onto=onto)
        if tongue:
            p, _ = self.hit(onto or "Head", w * 0.12, z - h * 0.75)
            self.ball("Head", p + V((0, -0.05, -h * 0.12)), (w * 0.19, 0.1, h * 0.42), "tongue", 10, 6)

    def nose(self, z, r, color="blush"):
        p, _ = self.hit("Head", 0, z)
        r = (r, r, r) if isinstance(r, (int, float)) else r
        self.ball("Head", p + V((0, -r[1] * 0.35, 0)), r, color, 12, 8)

    def ears(self, z, r):
        for s in (1, -1):
            _, rx, *_ = self.head_ring(z)
            self.ball("Head", (s * (rx + r * 0.15), 0.05, z), (r * 0.5, r * 0.75, r), "skin", 10, 6)
            self.ball("Head", (s * (rx + r * 0.42), -0.02, z), (r * 0.3, r * 0.45, r * 0.62), "blush", 8, 5)

    def moustache(self, z, w, t, droop=0.1, curl=0.12):
        for s in (1, -1):
            path = []
            for i in range(7):
                f = i / 6
                p, _ = self.hit("Head", s * w * f, z - droop * math.sin(f * math.pi) + curl * f ** 3)
                path.append(p + V((0, -t * 0.55, 0)))
            self.tube("Head", path, [t * k for k in (.75, 1.1, 1.15, .95, .7, .42, .12)], "hair", 7)

    # ------------------------------------------------------------ clothing
    def hood(self, z, r, color="top", inner="topdark"):
        self.piece = "top"
        pts = []
        for i in range(16):
            a = 2 * math.pi * i / 16
            back = 0.5 + 0.5 * math.sin(a)
            pts.append((r * math.cos(a) * 1.05, r * math.sin(a) + 0.1 * back, z + 0.14 * back))
        self.tube("UpperTorso", pts, [0.11 + 0.05 * (0.5 + 0.5 * math.sin(2 * math.pi * i / 16)) for i in range(16)],
                  color, 7, closed=True)
        rb = interp(self.tkeys, z - 0.25)[2]
        self.ball("UpperTorso", (0, max(rb, r) + 0.03, z - 0.12), (r * 0.95, 0.2, 0.24), inner, 12, 7)
        self.piece = "body"

    def strings(self, z, x, ln, color="white"):
        self.piece = "top"
        for s in (1, -1):
            path = []
            for i in range(5):
                p, _ = self.hit("UpperTorso", s * (x + 0.02 * i), z - ln * i / 4 * (1 if s > 0 else 0.82))
                path.append(p + V((0, -0.03, 0)))
            self.tube("UpperTorso", path, [.028, .028, .028, .034, .04], color, 5)
        self.piece = "body"

    def prints(self, z, size, back_z, back_size, part="UpperTorso"):
        self.piece = "top"
        self.rect(part, 0, z, size, size, "top", nu=8, nv=6, lift=0.012, region=(0, 0.5))
        self.rect("UpperTorso", 0, back_z, back_size, back_size, "top", "back", 8, 6, 0.012, region=(0.5, 1))
        self.piece = "body"

    def cargo(self, z, w, h, y=0.0):
        self.piece = "bottom"
        for s, view in ((1, "left"), (-1, "right")):
            part = side_name(s) + "UpperLeg"
            self.rect(part, y * s, z, w, h, "pantsdark", view, 3, 2, 0.045)
            self.rect(part, y * s, z + h * .38, w * 1.1, h * .34, "pants", view, 3, 1, 0.03, flat=True)
        self.piece = "body"

    def drawstring(self, z, part="LowerTorso", ln=0.2):
        self.piece = "bottom"
        for s in (1, -1):
            path = [self.hit(part, s * (.05 + .03 * i), z - ln * i / 2)[0] + V((0, -.025, 0)) for i in range(3)]
            self.tube(part, path, .024, "white", 5)
        self.piece = "body"

    def chain(self, z, r, drop, front, bead=0.055, color="gold", count=18, piece="chain"):
        """Beaded chain that hangs on the chest; returns the lowest point."""
        self.piece = piece
        low, points = None, []
        tree = self.bvh("UpperTorso")
        for i in range(count):
            a = 2 * math.pi * i / count - math.pi / 2
            f = 0.5 - 0.5 * math.sin(a)
            x, y, zz = r * math.cos(a), r * 0.95 * math.sin(a), z - drop * f ** 1.6
            if math.sin(a) < 0.3:
                hit, *_ = tree.ray_cast(V((x, -10, zz)), V((0, 1, 0)))
                if hit:
                    y = min(y, hit.y - bead * 0.5)
            p = V((x, y, zz))
            points.append(p)
            self.ball("UpperTorso", p, bead, color, 6, 4)
            if i == 0:
                low = p
        self.tube("UpperTorso", points, bead * 0.45, color, 4, closed=True)
        self.piece = "body"
        return low


def plain(lo, chest, hi, count=(9, 5)):
    """Undressed torso: colored underlayer to the chest, skin above."""
    chest = hi - .12
    return [(lo, chest, 0, "under", "body", count[0]), (chest + 0.01, hi, 0, "skin", "body", count[1])]


def plain_limb(start, under, end, joint_rings=9):
    if under is None:
        return [(start, end, 0, "skin", "body", joint_rings + 4)]
    return [(start, under, 0.015, "under", "body", 5), (under + 0.01, end, 0, "skin", "body", joint_rings)]


# ==================================================================== characters
def big_benny(d):
    c = Figure("big-benny", d)
    keys = [(-.5, .55, .5, .5, 2.2), (-.3, 1.0, .95, .8, 2.2), (.1, 1.36, 1.5, .98, 2.1), (.55, 1.48, 1.72, 1.02, 2.05),
            (1.0, 1.36, 1.5, .98, 2.1), (1.45, 1.1, 1.02, .84, 2.2), (1.8, .8, .66, .66, 2.2), (2.02, .42, .42, .46, 2)]
    dressed = [(-.5, .0, .05, "pants", "bottom", 5), (.0, .1, .09, "pantsdark", "bottom", 2),
               (.1, .62, 0, "skin", "body", 5), (.6, .72, .09, "topdark", "top", 2), (.74, 2.02, .05, "top", "top", 9)]
    c.torso(keys, dressed if d else plain(-.5, 1.45, 2.02, (11, 5)), .55, 2.0, .25, 22)
    ak = [(-.22, .16, .16), (-.08, .3, .3), (.2, .36, .36), (.6, .31, .31), (1.0, .27, .27), (1.32, .19, .19), (1.45, .17, .17)]
    c.arms((1.0, 0, 1.55), .72, ak, [(-.22, 1.12, .05, "top", "top", 10), (1.12, 1.25, .07, "topdark", "top", 2),
                                     (1.25, 1.45, 0, "skin", "body", 3)] if d else plain_limb(-.22, None, 1.45), .62, 1.32, .25)
    lk = [(-.1, .4, .42), (.1, .5, .52), (.5, .42, .44), (.85, .32, .34), (1.15, .26, .27)]
    c.legs((.56, 0, -.3), lk, [(-.1, .8, .05, "pants", "bottom", 8), (.8, .92, .09, "pantsdark", "bottom", 2),
                               (.92, 1.15, 0, "white", "body", 3)] if d else plain_limb(-.1, .4, 1.15), .42, .93)
    c.feet(.6, -1.62, 1.15, .72, .62)
    c.head(2.62, .66, .62, .6, .7, 2.2, 1.28)
    c.ears(2.62, .2)
    c.eyes(.25, 2.76, .2, (0, .05), .12, brow=(.34, .1), brow_tilt=-.22, wonky=.55)
    c.nose(2.58, (.17, .16, .14))
    c.smile(2.36, .62, .24, .1, tongue=True, gap=True)
    c.moustache(2.44, .42, .1, .02, .16)
    for s in (1, -1):
        c.rect("Head", .46 * s, 2.5, .2, .13, "blush", lift=.012, round_=.9, nu=4, nv=3)
    # chin roll
    c.tube("Head", [(.5 * math.sin(a), .06 - .5 * math.cos(a), 2.0 + .05 * math.cos(a)) for a in
                    [(-1.4 + 2.8 * i / 10) for i in range(11)]], [.05, .1, .13, .15, .16, .16, .16, .15, .13, .1, .05], "skin", 8)
    if d:
        p, _ = c.hit("LowerTorso", 0, .4)
        c.ball("LowerTorso", p + V((0, .012, 0)), (.075, .03, .095), "blush", 8, 5)
        c.ball("LowerTorso", p + V((0, -.004, 0)), (.045, .025, .06), "mouth", 8, 5)
        c.prints(1.2, .82, 1.14, .84)
        c.hood(1.98, .56)
        c.strings(1.72, .16, .34)
        c.cargo(-.66, .5, .4)
        c.piece = "hat"
        z = 3.24
        ring = lambda zz, off: c.head_ring(min(zz, 3.05), off)
        c.loft("Head", [(V((0, .02, zz)), *[q + e for q, e in zip(ring(zz, 0)[1:4], (o, o, o))], 2.2) for zz, o in
                        [(z - .16, .36), (z - .12, .37), (z, .12), (z + .06, .07), (z + .3, .05), (z + .42, .0), (z + .46, -.16)]],
               ["hatdark", "hat", "hat", "hatdark", "hat", "hat"], 22)
        p, _ = c.hit("Head", 0, z + .22)
        c.tube("Head", [p + V((.1 * math.cos(a), -.03, .1 * math.sin(a))) for a in [i * math.pi / 5 for i in range(10)]],
               .05, "icing", 6, closed=True)
        low = c.chain(1.95, .52, .42, .8)
        c.piece = "chain"
        o = low + V((0, -.09, -.2))
        circle = [i * math.pi / 7 for i in range(14)]
        c.tube("UpperTorso", [o + V((.15 * math.cos(a), 0, .15 * math.sin(a))) for a in circle], .085, "dough", 8, closed=True)
        c.tube("UpperTorso", [o + V((.15 * math.cos(a), -.03, .15 * math.sin(a))) for a in circle], .078, "icing", 8, closed=True)
        c.piece = "body"
    return c


def noodle_nate(d, undershirt=False):
    c = Figure("noodle-nate", d, undershirt)
    keys = [(-.35, .28, .22, .24, 2.2), (-.15, .42, .3, .32, 2.3), (.2, .4, .29, .3, 2.3), (.7, .43, .3, .3, 2.3),
            (1.15, .52, .32, .33, 2.4), (1.42, .46, .28, .3, 2.3), (1.56, .18, .18, .2, 2)]
    dressed = [(-.35, .1, .04, "pants", "bottom", 5), (.1, .2, .06, "pantsdark", "bottom", 2)]
    z, puffs = .16, 5
    for i in range(puffs):  # puffer vest: each quilted tube bulges
        a, b = z + i * .25, z + (i + 1) * .25
        dressed += [(a, a + .05, .1, "topdark" if i else "top", "top", 2), (a + .09, b - .05, .2, "top", "top", 2)]
    dressed += [(1.45, 1.56, .08, "shirt", "shirt", 2)]
    c.torso(keys, dressed if d else plain(-.35, 1.2, 1.56, (9, 5)), .46, 2.02, .16)
    ak = [(-.14, .07, .07), (-.04, .15, .15), (.15, .15, .15), (.7, .115, .115), (.82, .125, .125), (1.4, .09, .09), (1.6, .085, .085)]
    c.arms((.5, 0, 1.3), .2, ak, [(-.14, 1.36, .035, "shirt", "shirt", 12), (1.36, 1.47, .05, "topdark", "shirt", 2),
                                  (1.47, 1.6, 0, "skin", "body", 3)] if d else plain_limb(-.14, None, 1.6, 10), .8, 1.5, .19, blend=.13)
    lk = [(-.1, .18, .19), (.1, .21, .22), (.9, .14, .15), (1.05, .15, .16), (1.9, .1, .11), (2.15, .1, .11)]
    c.legs((.24, 0, -.2), lk, [(-.1, 1.78, .045, "pants", "bottom", 13), (1.78, 1.9, .07, "pantsdark", "bottom", 2),
                               (1.9, 2.15, .02, "white", "body", 3)] if d else plain_limb(-.1, .45, 2.15, 10), 1.0, 1.93, .13)
    c.feet(.3, -2.6, 1.45, .62, .6, "black")
    # long neck, narrow head
    c.head(2.55, .42, .44, .46, .62, 2.3, .86, neck=(1.45, .15))
    c.ball("Head", (0, -.13, 1.86), (.05, .06, .07), "skin", 8, 5)
    c.ears(2.5, .2)
    c.eyes(.17, 2.63, .155, (.0, -.12), .62, brow=(.24, .06), brow_tilt=.12)
    c.nose(2.45, (.075, .13, .16))
    c.smile(2.24, .34, .09, .04, teeth=False)
    if d:
        c.piece = "top"
        c.tube("UpperTorso", [(.3 * math.cos(a), .02 + .28 * math.sin(a), 1.5 + .03 * math.sin(a)) for a in
                              [i * math.pi / 7 for i in range(14)]], .12, "top", 8, closed=True)
        c.rect("UpperTorso", 0, 1.0, .06, .92, "white", nu=1, nv=8, lift=.03)
        c.rect("UpperTorso", .33, 1.12, .24, .2, "white", nu=2, nv=2, lift=.03, region=(0, .5))
        c.rect("UpperTorso", 0, .92, .72, .72, "top", "back", 7, 6, .03, region=(.5, 1), flat=True)
        c.piece = "body"
        c.cargo(-.95, .26, .34)
        c.drawstring(.1)
        c.piece = "hat"
        base = c.head_ring(2.8)
        c.loft("Head", [(V((0, .03 + max(0, zz - 3.1) * .4, zz)), base[1] * k + .08, base[2] * k + .08, base[3] * k + .08, 2.1)
                        for zz, k in [(2.76, .98), (2.78, 1.04), (2.96, 1.04), (2.98, .98), (3.1, .97), (3.22, .84), (3.33, .55), (3.38, .2)]],
               ["hatdark", "hatdark", "hatdark", "hat", "hat", "hat", "hat"], 20)
        c.ball("Head", (0, .16, 3.44), .15, "white", 10, 7)
        # headphones around the neck
        c.piece = "headphones"
        c.tube("UpperTorso", [(.34 * math.sin(a), .06 + .36 * math.cos(a), 1.66) for a in [-2 + 4 * i / 12 for i in range(13)]],
               .045, "black", 6)
        for s in (1, -1):
            c.ball("UpperTorso", (.32 * s, -.13, 1.66), (.09, .16, .17), "hat", 10, 6)
        c.piece = "body"
    return c


def granny_gertie(d):
    c = Figure("granny-gertie", d)
    keys = [(-.4, .42, .36, .4, 2.2), (-.15, .66, .5, .62, 2.2), (.2, .62, .52, .52, 2.2), (.7, .62, .56, .5, 2.2),
            (1.1, .56, .46, .5, 2.3), (1.32, .42, .32, .42, 2.2), (1.46, .22, .22, .26, 2)]
    c.torso(keys, [(-.4, .16, .05, "pants", "bottom", 6), (.14, .25, .1, "topdark", "top", 2), (.28, 1.36, .06, "top", "top", 9),
                   (1.36, 1.5, .1, "topdark", "top", 2)] if d else plain(-.4, 1.12, 1.46), .46, 1.44, .18)
    ak = [(-.16, .1, .1), (-.04, .2, .2), (.2, .21, .21), (.6, .17, .17), (1.0, .13, .13), (1.2, .11, .11)]
    c.arms((.58, 0, 1.14), .36, ak, [(-.16, .92, .05, "top", "top", 10), (.92, 1.03, .06, "topdark", "top", 2),
                                     (1.03, 1.2, 0, "skin", "body", 3)] if d else plain_limb(-.16, None, 1.2), .52, 1.07, .19)
    lk = [(-.1, .27, .3), (.1, .31, .34), (.6, .23, .25), (1.0, .17, .18), (1.3, .15, .16)]
    c.legs((.34, 0, -.25), lk, [(-.1, .98, .05, "pants", "bottom", 9), (.98, 1.08, .06, "pantsdark", "bottom", 2),
                                (1.08, 1.3, .01, "white", "body", 3)] if d else plain_limb(-.1, .4, 1.3), .55, 1.1)
    c.feet(.37, -1.75, 1.0, .56, .52, "top" if d else "white")
    c.head(2.1, .56, .54, .54, .62, 2.2, 1.04)
    c.ears(2.05, .17)
    c.eyes(.22, 2.17, .15, (0, 0), .3, brow=(.26, .06), brow_tilt=-.3)
    c.nose(2.0, (.09, .11, .08))
    c.smile(1.86, .36, .13, .06, gap=True)
    for s in (1, -1):
        c.rect("Head", .36 * s, 1.95, .17, .12, "blush", lift=.012, round_=.9)
    # curls and bun
    for i in range(11):
        a = math.pi * (i / 10) * 1.24 - .12 * math.pi
        x, y = math.cos(a), math.sin(a)
        r = c.head_ring(2.38)
        c.ball("Head", (x * r[1] * .98, y * r[3] * .9 + .02, 2.4 + .05 * math.sin(i * 2.2)), .215, "hair", 6, 5)
    for i in range(6):
        x = (i - 2.5) / 2.5
        c.ball("Head", (x * .36, -.32 + .12 * x * x, 2.56 - .06 * x * x), .165, "hair", 6, 5)
    c.ball("Head", (0, .06, 2.5), (.5, .48, .32), "hair", 10, 5)
    c.ball("Head", (0, .12, 2.92), (.27, .27, .24), "hair", 9, 6)
    if d:
        for part, kind in (("Arm", "top"), ("Leg", "bottom")):  # track stripes
            c.piece = kind
            for s, view in ((1, "left"), (-1, "right")):
                o, dr, s1, s2, _ = c.limbs[side_name(s) + part]
                for name, a, b in (("Upper", .06, s1 - .02), ("Lower", s1 + .02, s2 - .16)):
                    for y in (-.055, .055):
                        p, q = o + dr * a, o + dr * b
                        c.rect(side_name(s) + name + part, y, (p.z + q.z) / 2, .055, abs(p.z - q.z), "stripe", view, 1, 5, .012)
        c.prints(.9, .62, .82, .78)
        c.piece = "fanny-pack"
        ringz = interp(keys, .22)
        c.tube("LowerTorso", [((ringz[0] + .13) * math.cos(a), (ringz[1 if math.sin(a) < 0 else 2] + .13) * math.sin(a), .22 - .05 * math.sin(a))
                              for a in [i * math.pi / 10 for i in range(20)]], .06, "packdark", 6, closed=True, flat=1.0)
        c.ball("LowerTorso", (.12, -.7, .2), (.36, .18, .2), "pack", 14, 8, n=2.8)
        c.tube("LowerTorso", [(-.12, -.86, .27), (.12, -.885, .28), (.36, -.86, .27)], .022, "gold", 5)
        c.ball("LowerTorso", (.38, -.88, .2), (.03, .03, .06), "gold", 6, 4)
        c.piece = "glasses"
        for s in (1, -1):
            p, _ = c.hit("Head", .23 * s, 2.17)
            o = V((.235 * s, p.y - .1, 2.17))
            c.tube("Head", [o + V((.2 * math.cos(a), .03 * abs(math.cos(a)), .19 * math.sin(a))) for a in [i * math.pi / 9 for i in range(18)]],
                   .035, "frame", 6, closed=True)
            c.tube("Head", [o + V((.2 * s, .02, .04)), (s * .6, -.2, 2.2), (s * .62, .1, 2.18)], .026, "frame", 5)
        c.tube("Head", [(-.05, -.68, 2.2), (0, -.7, 2.22), (.05, -.68, 2.2)], .03, "frame", 5)
        c.chain(1.44, .37, .2, .5, .052, "pearl", 20, "pearls")
    return c


def sir_quacks(d):
    c = Figure("sir-quacks", d)
    keys = [(-.4, .4, .34, .42, 2.2), (-.1, .66, .55, .66, 2.1), (.35, .7, .64, .6, 2.1), (.8, .6, .52, .5, 2.2),
            (1.1, .46, .38, .42, 2.2), (1.3, .26, .26, .28, 2)]
    c.torso(keys, [(-.4, .02, .05, "pants", "bottom", 5), (.0, .14, .11, "topdark", "top", 2), (.17, 1.3, .07, "top", "top", 10)]
            if d else plain(-.4, .95, 1.3), .4, 1.28, .18)
    ak = [(-.16, .1, .1), (-.04, .19, .19), (.2, .21, .21), (.6, .19, .19), (.95, .14, .14), (1.15, .12, .12)]
    c.arms((.56, 0, 1.0), .5, ak, [(-.16, .88, .06, "top", "top", 10), (.88, 1.0, .06, "topdark", "top", 2),
                                   (1.0, 1.15, 0, "skin", "body", 3)] if d else plain_limb(-.16, None, 1.15), .48, 1.03, .22)
    lk = [(-.1, .27, .29), (.1, .31, .33), (.45, .26, .28), (.6, .17, .18), (1.0, .13, .14), (1.35, .13, .14)]
    c.legs((.33, 0, -.25), lk, [(-.1, .56, .09, "pants", "bottom", 7), (.52, .62, .0, "beak", "body", 2), (.66, .82, 0, "beak", "body", 3),
                                (.84, 1.1, .05, "sock", "shoes", 4), (1.12, 1.35, .04, "sock", "shoes", 3)]
           if d else plain_limb(-.1, .4, 1.35), .6, 1.13)
    c.feet(.36, -1.8, 1.2, .62, .56, "hat" if d else "white")
    c.head(2.0, .64, .6, .62, .78, 2.05, 1.12)
    c.eyes(.27, 2.24, .2, (.1, .08), .15, wonky=.3)
    for s in (1, -1):
        c.rect("Head", .46 * s, 1.92, .2, .14, "blush", lift=.012, round_=.9)
    # bill: upper and lower lofted forward from the face
    def bill(z, w, ln, th, color, droop):
        rows = [(0, .8, 1), (.25, .92, .95), (.55, 1.08, .75), (.8, 1.1, .55), (.95, .85, .4), (1, .45, .2)]
        X, Y = V((1, 0, 0)), V((0, 0, 1))
        c.loft("Head", [(V((0, .42 * -1 - ln * t, z + droop * t * t)), w * a, th * b, th * b, 2.2) for t, a, b in rows],
               [color] * 5, 14, frame=(X, Y))
    bill(1.97, .36, .66, .13, "beak", .07)
    bill(1.78, .3, .5, .08, "beakdark", -.06)
    c.ball("Head", (0, -.56, 1.86), (.27, .28, .07), "mouth", 10, 6)
    c.ball("Head", (.03, -.72, 1.86), (.14, .22, .05), "tongue", 8, 5)
    for s in (1, -1):
        c.ball("Head", (.09 * s, -.75, 2.115), (.03, .05, .02), "beakdark", 6, 4)
    if not d:
        for i, (x, y) in enumerate(((0, 0), (.09, .08), (-.08, .1))):
            c.tube("Head", [(x * .4, .05, 2.72), (x, .08 + y, 2.92), (x * 1.8, .22 + y, 3.0)], [.08, .06, .02], "hair", 6)
    if d:
        c.prints(.74, .62, .7, .54)
        c.hood(1.24, .44)
        c.strings(1.06, .13, .28)
        c.drawstring(-.02, ln=.16)
        c.piece = "hat"  # backwards cap
        zs = [2.4, 2.44, 2.54, 2.64, 2.73, 2.8, 2.84]
        k = [1.05, 1.07, 1.03, .92, .72, .42, .16]
        r = c.head_ring(2.4)
        c.loft("Head", [(V((0, .02, z)), r[1] * q + .03, r[2] * q + .03, r[3] * q + .03, 2.05) for z, q in zip(zs, k)],
               ["hatdark", "hat", "hat", "hat", "hat", "hat"], 20)
        c.ball("Head", (0, .02, 2.86), .05, "hatdark", 8, 5)
        rows = [(0, 1), (.3, 1), (.6, .9), (.85, .68), (1, .35)]
        c.loft("Head", [(V((0, .5 + .5 * t, 2.43 - .1 * t * t)), .46 * w, .03, .03, 2.4) for t, w in rows], ["hatdark"] * 4, 12,
               frame=(V((-1, 0, 0)), V((0, 0, 1))))
        c.chain(1.3, .42, .3, .6, .05)
        c.piece = "body"
    return c


def buff_bruno(d):
    c = Figure("buff-bruno", d)
    keys = [(-.3, .3, .26, .3, 2.3), (-.1, .44, .34, .4, 2.3), (.25, .46, .36, .36, 2.3), (.7, .7, .5, .48, 2.4),
            (1.2, 1.12, .74, .64, 2.6), (1.6, 1.2, .74, .72, 2.6), (1.95, .86, .5, .66, 2.3), (2.2, .42, .36, .44, 2)]
    c.torso(keys, [(-.3, .1, .05, "pants", "bottom", 5), (.08, .2, .08, "pantsdark", "bottom", 2), (.2, 1.72, .045, "top", "top", 11),
                   (1.74, 2.2, 0, "skin", "body", 5)] if d else plain(-.3, 1.72, 2.2, (10, 5)), .42, 2.12, .18, 22)
    ak = [(-.3, .22, .22), (-.1, .42, .42), (.15, .46, .46), (.5, .4, .44), (.85, .29, .31), (1.1, .38, .38), (1.45, .27, .27), (1.7, .2, .2), (1.85, .2, .2)]
    c.arms((1.2, .0, 1.62), .42, ak, [(-.3, 1.42, 0, "skin", "body", 13), (1.44, 1.64, .04, "hat", "wristbands", 3),
                                      (1.66, 1.85, 0, "skin", "body", 3)] if d else plain_limb(-.3, None, 1.85, 12), .85, 1.7, .32, blend=.2)
    lk = [(-.1, .17, .19), (.08, .2, .22), (.45, .15, .16), (.65, .13, .15), (1.0, .1, .11), (1.25, .1, .11)]
    c.legs((.22, 0, -.15), lk, [(-.1, .46, .09, "pants", "bottom", 6), (.44, .5, 0, "skin", "body", 2), (.55, .82, 0, "skin", "body", 4),
                                (.84, 1.02, .04, "sock", "shoes", 3), (1.04, 1.25, .03, "sock", "shoes", 3)]
           if d else plain_limb(-.1, .35, 1.25), .55, 1.03)
    c.feet(.26, -1.6, .82, .42, .42)
    c.head(2.62, .44, .46, .46, .54, 2.7, 1.22)
    c.ears(2.6, .14)
    c.eyes(.16, 2.68, .105, (0, 0), .35, brow=(.27, .1), brow_tilt=.3)
    c.nose(2.54, (.1, .12, .1))
    c.smile(2.33, .4, .11, .07)
    c.moustache(2.43, .38, .095, .03, .2)
    r = c.head_ring(2.9)  # flat-top hair
    c.loft("Head", [(V((0, .03, z)), r[1] * k + .05, r[2] * k + .02, r[3] * k + .08, 3.2) for z, k in
                    [(2.84, 1.08), (2.95, 1.12), (3.2, 1.16), (3.32, 1.14), (3.35, 1.05)]], ["hair"] * 4, 18)
    if d:
        c.piece = "top"
        for s in (1, -1):  # tank straps
            path = []
            for i in range(9):
                t = i / 8
                y, z = -.72 + 1.42 * t, 1.66 + .42 * math.sin(math.pi * t)
                hit = c.bvh("UpperTorso").find_nearest(V((.5 * s, y, z)))[0]
                path.append(hit + (hit - V((.3 * s, 0, 1.5))).normalized() * .01)
            c.tube("UpperTorso", path, .075, "top", 7)
        c.prints(1.3, .92, 1.22, 1.0)
        c.piece = "body"
        c.drawstring(.12, ln=.2)
        c.piece = "headband"
        c.loft("Head", [(V((0, .0, z)), *(q + o for q in c.head_ring(z)[1:4]), 2.7) for z, o in
                        [(2.8, .03), (2.82, .06), (2.92, .06), (2.94, .03)]], ["hat", "hatdark", "hat"], 22)
        c.piece = "body"
    return c


def cone_carl(d, undershirt=False):
    c = Figure("cone-carl", d, undershirt)
    keys = [(-.35, .34, .28, .32, 2.3), (-.12, .52, .38, .44, 2.4), (.25, .52, .4, .4, 2.4), (.8, .62, .44, .43, 2.5),
            (1.2, .64, .4, .44, 2.6), (1.42, .46, .32, .38, 2.3), (1.56, .22, .22, .24, 2)]
    c.torso(keys, [(-.35, .12, .05, "pants", "bottom", 5), (.1, .22, .08, "pantsdark", "bottom", 2), (.2, .32, .12, "topdark", "top", 2),
                   (.32, .56, .11, "top", "top", 3), (.56, .72, .125, "tape", "top", 2), (.72, 1.4, .11, "top", "top", 6),
                   (1.42, 1.56, .07, "shirt", "shirt", 2)] if d else plain(-.35, 1.2, 1.56), .46, 1.54, .16)
    ak = [(-.16, .1, .1), (-.04, .2, .2), (.2, .21, .21), (.62, .17, .18), (.8, .18, .18), (1.15, .13, .13), (1.35, .12, .12)]
    c.arms((.66, 0, 1.2), .3, ak, [(-.16, 1.0, .05, "shirt", "shirt", 10), (1.0, 1.12, .07, "topdark", "shirt", 2),
                                   (1.14, 1.35, .05, "glove", "gloves", 3)] if d else plain_limb(-.16, None, 1.35), .66, 1.2, .22,
           "glove" if d else "skin")
    lk = [(-.1, .24, .26), (.1, .27, .29), (.7, .21, .22), (1.2, .17, .18), (1.55, .15, .16)]
    c.legs((.29, 0, -.22), lk, [(-.1, 1.2, .06, "pants", "bottom", 11), (1.2, 1.32, .1, "pantsdark", "bottom", 2),
                                (1.32, 1.55, .02, "black", "body", 3)] if d else plain_limb(-.1, .42, 1.55), .68, 1.35)
    c.feet(.34, -2.02, 1.12, .6, .62, "gold")
    # cone head: square rubber base, then a banded cone
    c.loft("Head", [(V((0, 0, z)), r, r, r, 7) for z, r in [(1.6, .74), (1.63, .8), (1.75, .8), (1.79, .72)]], ["skin"] * 3, 28)
    prof = [(1.76, .62), (1.95, .56), (2.2, .48), (2.44, .405), (2.45, .405), (2.72, .32), (2.73, .32), (2.86, .275), (2.87, .275), (3.02, .225),
            (3.03, .225), (3.2, .17), (3.26, .12), (3.27, .04)]
    band = ["skin"] * 4 + ["band"] + ["skin"] * 3 + ["band"] + ["skin"] * 4
    band = ["skin", "skin", "skin", "skin", "band", "skin", "skin", "skin", "band", "skin", "skin", "blush", "blush"]
    c.loft("Head", [(V((0, 0, z)), r, r, r, 2) for z, r in prof], band, 24)
    c.eyes(.17, 2.4, .165, (-.05, .05), .1, brow=(.24, .075), brow_tilt=-.25, wonky=.35)
    c.smile(2.1, .5, .2, .09, tongue=True)
    if d:
        c.piece = "top"
        for s in (1, -1):  # vertical tape and zip
            c.rect("UpperTorso", .36 * s, 1.05, .14, .6, "tape", nu=2, nv=6, lift=.02)
            c.rect("UpperTorso", .36 * s, 1.05, .14, .6, "tape", "back", 2, 6, .02)
        c.rect("UpperTorso", 0, .95, .05, .84, "topdark", nu=1, nv=8, lift=.03)
        c.rect("UpperTorso", 0, 1.0, .5, .5, "top", "back", 6, 5, .03, region=(.5, 1))
        c.piece = "body"
        c.cargo(-.95, .34, .36)
        c.piece = "whistle"
        low = c.chain(1.54, .34, .34, .5, .035, "black", 22, "whistle")
        c.piece = "whistle"
        c.ball("UpperTorso", low + V((0, -.05, -.1)), (.1, .06, .08), "gold", 8, 6)
        c.ball("UpperTorso", low + V((.12, -.05, -.07)), (.08, .04, .035), "gold", 8, 5)
        c.piece = "body"
    return c


CAST = {"big-benny": big_benny, "noodle-nate": noodle_nate, "granny-gertie": granny_gertie,
        "sir-quacks": sir_quacks, "buff-bruno": buff_bruno, "cone-carl": cone_carl}
