"""Anatomy and garment builders shared by every character."""
import math

import numpy as np
from fabric import (Face, face_skin, font, fur, metal, metal_ramp, over, plain, skin, ss, stitch, strand, weave)
from kit import Character, V, interp, rgb, side_name, spow, unit
from mathutils import Matrix
from PIL import Image, ImageDraw

TORSO = ("LowerTorso", "UpperTorso")


def ring_angles(segs):
    """Start at the back so the texture seam hides there and the front is dead center."""
    return math.pi / 2 + 2 * math.pi * np.arange(segs) / segs


class Figure(Character):
    def __init__(self, slug, dressed, tone, blush="#d8705a", density=230):
        super().__init__(slug, density)
        self.dressed, self.tone, self.blush = dressed, tone, blush

    def on(self, piece):
        self.piece = piece

    # ------------------------------------------------------------ torso
    def set_torso(self, keys, waist, neck, blend=.2):
        """keys: (z, half width, front depth, back depth, squareness)."""
        self.tkeys = keys
        self.waist = (waist, blend)
        self.classic_span = (keys[0][0], neck)
        self.joints["UpperTorso"], self.joints["Head"] = V((0, 0, waist)), V((0, 0, neck))

    def torso_ring(self, z, off=0.0, segs=28, tilt=0.0, widen=(0, 0)):
        rx, rf, rb, n = interp(self.tkeys, z)
        a = ring_angles(segs)
        c, s = np.cos(a), np.sin(a)
        x = (rx + off + widen[0]) * spow(c, 2 / n)
        y = np.where(s < 0, rf + off + widen[1], rb + off + widen[1]) * spow(s, 2 / n)
        return np.stack([x, y, z + tilt * y], 1)

    def torso(self, z0, z1, off, paint, rings=14, segs=28, tilt=0.0, rim=(True, True), flare=None, keys=None, **kw):
        """A garment (or skin) wrapped around the torso between two heights. rim rolls the open edges inward."""
        saved = self.tkeys
        self.tkeys = keys or saved
        zs = np.linspace(z0, z1, rings)
        P = [self.torso_ring(z, off + (flare(i / (rings - 1)) if flare else 0), segs, tilt) for i, z in enumerate(zs)]
        at = list(zs)
        if rim[0]:
            P.insert(0, self.torso_ring(z0 + .02, off + (flare(0) if flare else 0) - .055, segs, tilt))
            at.insert(0, z0)
        if rim[1]:
            P.append(self.torso_ring(z1 - .02, off + (flare(1) if flare else 0) - .055, segs, tilt))
            at.append(z1)
        self.tkeys = saved
        part, splits = self._split(at, [(self.waist[0], "UpperTorso")], "LowerTorso")
        return self.surf(part, P, paint, splits=splits, tag=("torso", at, None), **kw)

    def coat(self, z0, z1, off, paint, rings=14, segs=25, gap=lambda t: .3, thick=.09, flare=None, **kw):
        """Open-front jacket: a C-shaped section with real thickness. Outer face is the left half of its texture."""
        P, zs = [], np.linspace(z0, z1, rings)
        for i, z in enumerate(zs):
            t = i / (rings - 1)
            rx, rf, rb, n = interp(self.tkeys, z)
            a = -math.pi / 2 + np.linspace(gap(t), 2 * math.pi - gap(t), segs)
            row = []
            for o in (off + (flare(t) if flare else 0), off + (flare(t) if flare else 0) - thick):
                c, s = np.cos(a), np.sin(a)
                row.append(np.stack([(rx + o) * spow(c, 2 / n), np.where(s < 0, rf + o, rb + o) * spow(s, 2 / n), np.full(segs, z)], 1))
            P.append(np.concatenate([row[0], row[1][::-1]]))
        part, splits = self._split(list(zs), [(self.waist[0], "UpperTorso")], "LowerTorso")
        return self.surf(part, P, paint, splits=splits, cap="strip", kind="solid", tag=("torso", list(zs), gap(.5)), **kw)

    @staticmethod
    def _split(at, joints, first):
        """Cut a run of rings at the joints it crosses. Returns (first part, [(ring, part)])."""
        name, cuts = first, []
        last = len(at) - 1
        for pos, nxt in joints:
            i = min(range(len(at)), key=lambda k: abs(at[k] - pos))
            if at[0] >= pos - 1e-6 or i <= (cuts[-1][0] if cuts else 0):
                if not cuts:
                    name = nxt
                else:
                    cuts[-1] = (cuts[-1][0], nxt)
            elif i < last - 1:  # never leave a sliver made only of the rolled rim
                cuts.append((max(i, 2), nxt))
        return name, cuts

    # ------------------------------------------------------------ limbs
    def set_limb(self, kind, origin, tilt, mid, end, blend=.16):
        for s in (1, -1):
            side = side_name(s)
            o = V((origin[0] * s, origin[1], origin[2]))
            d = V((math.sin(tilt) * s, 0, -math.cos(tilt)))
            self.limbs[side + kind] = (o, d, mid, end, blend)
            for n, x in zip((f"{side}Upper{kind}", f"{side}Lower{kind}", side + ("Hand" if kind == "Arm" else "Foot")), (0, mid, end)):
                self.joints[n] = o + d * x

    def limb(self, kind, a, b, keys, paint, off=0.0, rings=12, segs=16, rim=(False, True), bend=None, sides=(1, -1), **kw):
        """keys: (distance from the joint, half width, half depth[, y shift])."""
        for s in sides:
            side = side_name(s)
            o, d, mid, end, _ = self.limbs[side + kind]
            Y = np.array((0, 1, 0))
            X = np.cross(Y, d)
            o, d = np.array(o), np.array(d)
            an = ring_angles(segs)
            at, P = list(np.linspace(a, b, rings)), []

            def ring(x, extra=0.0, shift=0.0):
                r = interp(keys, x)
                c = o + d * (x + shift) + Y * (r[2] if len(r) > 2 else 0)
                return c + X * np.cos(an)[:, None] * (r[0] + off + extra) + Y * np.sin(an)[:, None] * (r[1] + off + extra)

            P = [ring(x) for x in at]
            if rim[0]:
                P.insert(0, ring(a, -.05, .015))
                at.insert(0, a)
            if rim[1]:
                P.append(ring(b, -.05, -.015))
                at.append(b)
            tip = side + ("Hand" if kind == "Arm" else "Foot")
            part, splits = self._split(at, [(mid, f"{side}Lower{kind}"), (end, tip)], f"{side}Upper{kind}")
            self.surf(part, P, paint(s) if getattr(paint, "sided", False) else paint, splits=splits, side=-s, tag=((kind, side), at, None), limb_end=end + .1, **kw)

    def hands(self, r=.2, paint=None, curl=.35, share="hand"):
        paint = paint or skin(self.tone, self.blush, amount=.7)
        for s in (1, -1):
            o, d, _, end, _ = self.limbs[side_name(s) + "Arm"]
            part = side_name(s) + "Hand"
            c = o + d * (end + r * .8)
            X = V((0, 1, 0)).cross(d)  # points at the body for the left hand
            inward = X if s > 0 else -X
            rot = Matrix((X, V((0, 1, 0)), d)).transposed()
            self.ball(part, c, (r * .56, r * .98, r * 1.0), paint, 12, 7, rot, 2.6, share=share + "palm")
            for i in range(4):
                y = (i - 1.5) * r * .5
                ln = r * (1.02, 1.16, 1.1, .85)[i]
                p = c + d * r * .62 + V((0, y, 0))
                self.tube(part, [p, p + d * ln * .45 + inward * ln * curl * .1, p + d * ln * .85 + inward * ln * curl * .45,
                                 p + d * ln * 1.08 + inward * ln * curl * .95],
                          [r * .27, r * .29, r * .27, r * .13], paint, 6, share=share + "finger")
            t = c - V((0, r * .62, 0)) - d * r * .25
            self.tube(part, [t, t + V((0, -r * .42, 0)) + d * r * .3, t + V((0, -r * .55, 0)) + d * r * .72 + inward * r * .1,
                             t + V((0, -r * .5, 0)) + d * r * 1.0 + inward * r * .2],
                      [r * .3, r * .32, r * .28, r * .13], paint, 6, share=share + "thumb")

    def grip(self, s=-1):
        o, d, _, end, _ = self.limbs[side_name(s) + "Arm"]
        return o + d * (end + .28)

    def trousers(self, z_waist, lkeys, end, hip_paint, leg_paint, z_hip=None, start=-.2, tilt=0.0, off=.03, segs=20, rings=16, bump=1.2, hip_rings=9,
                 piece="bottom", flare=.0, rim=(False, True)):
        """Hips plus two legs. The hip shell ends in exactly the outline of the two thighs, so there is no brief line.

        lkeys: (distance below the hip joint, half width, half depth[, y shift]).
        """
        self.on(piece)
        o, d, *_ = self.limbs["LeftLeg"]
        z_hip = z_hip if z_hip is not None else o.z - .22
        x = o.x + d.x * (o.z - z_hip)
        r = interp(lkeys, o.z - z_hip)
        low = (z_hip, x + r[0] + .012 - off, r[1] + .012 - off, r[1] + .012 - off, 2.7)
        keep = [k for k in self.tkeys if k[0] > z_hip + .28]
        self.torso(z_hip, z_waist, off, hip_paint, hip_rings, 30, tilt, (False, True), keys=[low] + keep, bump=.7)
        self.limb("Leg", start, end, lkeys, leg_paint, rings=rings, segs=segs, bump=bump, rim=rim)
        self.on("body")

    # ------------------------------------------------------------ feet
    def foot_frame(self, s, x, turn):
        Y = V((math.sin(turn) * s, math.cos(turn), 0))
        return np.array(V((Y.y, -Y.x, 0))), np.array(Y)

    def sneakers(self, x, floor, L, W, H, look, turn=.16, y=0.02):
        """look: sole, upper, toe, panel, stripe, lace, tongue colors."""
        self.on("shoes")
        prof = [(0, .88, .93, .92), (.035, .99, 1, 1), (.12, 1.01, 1.01, 1.01), (.21, 1, 1, 1), (.245, .95, .965, .96), (.262, .9, .92, .92),
                (.34, .92, .915, .93), (.43, .9, .85, .91), (.52, .85, .72, .88), (.62, .79, .56, .85), (.73, .74, .4, .84), (.86, .71, .28, .86),
                (.96, .7, .22, .88), (1.0, .63, .17, .81), (.9, .5, .1, .68)]
        for s in (1, -1):
            part = side_name(s) + "Foot"
            X, Y = self.foot_frame(s, x, turn)
            c = np.array((x * s, y, floor))
            a = ring_angles(22)
            P = []
            for z, w, f, b in prof:
                sn = np.sin(a)
                P.append(c + X * (W / 2 * w * spow(np.cos(a), 2 / 2.5))[:, None]
                         + Y * (np.where(sn < 0, L * .64 * f, L * .36 * b) * spow(sn, 2 / 2.35))[:, None] + np.array((0, 0, H * z)))
            self.surf(part, P, self._shoe_paint(c, X, Y, s, L, W, H, look), scale=1.25, bump=.6, kind="solid",
                      tag=(("Shoe", side_name(s)), [0, 1], None))
            tree = self.bvh(part)

            def top(u, f):
                q = c + X * W * u - Y * L * f
                hit = tree.ray_cast(V(q) + V((0, 0, 3)), V((0, 0, -1)))[0]
                return np.array(hit or q)

            lace = plain(look["lace"], .1, .12, seed=3)
            self.tube(part, [top(0, .33) + (0, 0, .0), top(0, .25) + (0, 0, .045), top(0, .15) + (0, 0, .07), c - Y * L * .06 + (0, 0, H * 1.0),
                             c - Y * L * .02 + (0, 0, H * 1.14)], [W * .1, W * .2, W * .22, W * .23, W * .2],
                      plain(look["tongue"], .1, fn=lambda q, col, h: (stitch(q, col, h, -q.W / 2, q.L * .9, q.W / 2, q.L * .9, look["lace"]))), 8,
                      flat=.28, up=(0, 0, 1), share="tongue")
            for i in range(4):
                f0, f1 = .33 - .075 * i, .33 - .075 * (i + 1) + .02
                for k in (-1, 1):
                    pts = [top(-k * .24, f0), top(-k * .08, f0 * .7 + f1 * .3) + (0, 0, .06), top(k * .08, f0 * .3 + f1 * .7) + (0, 0, .06), top(k * .24, f1)]
                    self.tube(part, pts, .02, lace, 4, share="lace")
        self.on("body")

    @staticmethod
    def _shoe_paint(c0, X, Y, s, L, W, H, look):
        def paint(c):
            q = c.P - c0
            f, r, z = -(q @ Y) / L, (q @ X) / (W / 2) * s, q[..., 2] / H
            px = c.dens
            aa = lambda d: np.clip(.5 - d * px, 0, 1)  # noqa: E731  (d in studs)
            col = weave(c, look["upper"], .03, 2)
            col = col * (1 + (c.noise(.02, .02, 8) - .5)[..., None] * .07)
            h = c.zero.copy()
            up = aa((.25 - z) * H)
            toe = np.maximum((.3 - f) * L + .05 * np.abs(r), (z - .5) * H) + .012 * np.sin(r * 5)
            mud = np.maximum((z - (.40 + .05 * np.cos(f * 14))) * H, -9)
            stay = np.maximum(np.maximum(-(z - .5) * H, (f - .37) * L), (-.02 - f) * L)
            heel = np.maximum((f + .2) * L, (z - .93) * H)
            for d, color, lift in ((mud, look["panel"], .012), (toe, look["toe"], .014), (stay, look["panel"], .014), (heel, look["stripe"], .014)):
                m = aa(d) * up
                col = over(col, rgb(color) * (1 + c.grain(.025, 4)[..., None]), m)
                h = h + lift * ss(.012, -.012, d) * up
                ln = aa(np.abs(d + .028) - .005) * up * (((c.X + c.Y) % .045) < .03)
                col = over(col, look["lace"], ln * .8)
                col = col * (1 - .3 * np.exp(-(np.abs(d) / .01) ** 2) * up)[..., None]
            side = np.abs(r) > .35  # flash: two slanted bars and a dot
            for x0, z0, x1, z1, w in ((-.12, .62, .22, .36, .03), (-.17, .5, .12, .33, .018)):
                a, b = (f - x0) * L, (z - z0) * H
                ux, uz = (x1 - x0) * L, (z1 - z0) * H
                n = math.hypot(ux, uz)
                t = np.clip((a * ux + b * uz) / n / n, 0, 1)
                d = np.hypot(a - ux * t, b - uz * t) - w * (1.2 - .8 * t)
                m = aa(d) * side * up
                col = over(col, look["stripe"], m)
                h = h + .012 * ss(.01, -.01, d) * side * up
            for i in range(4):  # vents on the toe box
                for j in range(-2, 3):
                    d = np.hypot((f - .37 - .035 * i) * L, r * W / 2 - j * .05) - .011
                    m = aa(d) * (z > .4)
                    col = over(col, rgb(look["toe"]) * .3, m)
                    h = h - m * .01
            sole = aa((z - .245) * H)
            col = over(col, look["sole"], sole)
            rib = np.sin(c.X * 2 * math.pi / .045)
            tread = aa((z - .07) * H)
            col = over(col, look.get("tread", look["stripe"]), tread)
            col = over(col, rgb(look["sole"]) * .72, aa(np.abs(z - .17) * H - .005))
            col = over(col, look["stripe"], aa(np.abs(z - .205) * H - .006))
            h = h * (1 - sole) + sole * (.012 + .006 * rib * (z > .07) * (z < .15))
            ln = aa(np.abs(z - .235) * H - .005) * ((c.X % .045) < .03)
            col = over(col, "#ffffff", ln * .7)
            col = col * (1 - .45 * np.exp(-(np.abs(z - .25) * H / .012) ** 2))[..., None]
            inside = (c.v > .955) * 1.0
            col = over(col, rgb(look["panel"]) * .45, inside)
            col = over(col, "#8a7a66", np.clip((c.noise(.2, .1, 21, 2) - .62) * 3, 0, 1) * sole * .35)  # scuffs
            return col, h
        return paint

    def barefoot(self, x, floor, L, W, H, turn=.16, y=0.02):
        prof = [(0, .86, .9, .9), (.06, .98, .99, 1), (.2, 1, 1, 1), (.38, .93, .82, .96), (.58, .78, .52, .9), (.8, .66, .32, .86), (1, .6, .26, .8)]
        for s in (1, -1):
            X, Y = self.foot_frame(s, x, turn)
            c = np.array((x * s, y, floor))
            a = ring_angles(18)
            P = [c + X * (W / 2 * w * np.cos(a))[:, None] + Y * (np.where(np.sin(a) < 0, L * .56 * f, L * .38 * b) * np.sin(a))[:, None]
                 + np.array((0, 0, H * z)) for z, w, f, b in prof]
            self.surf(side_name(s) + "Foot", P, skin(self.tone, self.blush), kind="solid")
            for i in range(5):
                u = (i - 2) / 2.35 * s
                r = W * (.17 if i == 0 else .115)
                p = c + X * W / 2 * u * .92 - Y * L * (.55 - .1 * abs(u) ** 1.5) + np.array((0, 0, r * .95))
                self.ball(side_name(s) + "Foot", p, (r, r * 1.25, r), skin(self.tone, self.blush, amount=1), 8, 5, share="toe")

    # ------------------------------------------------------------ head
    def head(self, cz, rx, rf, rb, rz, draw, n=2.7, p=2.7, jaw=1.0, color=None, segs=30, rows=20, neck=None, shape=None):
        """A smooth head with a painted face. draw(face) inks features in front view around (0, cz)."""
        self.h = (cz, rx, rf, rb, rz, n, p, jaw)
        zs = cz - rz * np.cos(math.pi * np.clip(np.arange(rows + 1) / rows, .02, .98))
        a = ring_angles(segs)
        P = np.stack([self.head_ring(z, a) for z in zs])
        if shape:
            P = shape(P)
        if neck:
            z0, r = neck
            path = [(0, .04, z0 + (cz - rz * .55 - z0) * i / 4) for i in range(5)]
            self.tube("Head", path, r, skin(color or self.tone, self.blush), 14)
        self.face_piece = self.surf("Head", P, face_skin(color or self.tone, self.blush, cz, draw), scale=1.75, bump=1, kind="solid")

    def head_ring(self, z, a, off=0.0):
        cz, rx, rf, rb, rz, n, p, jaw = self.h
        t = np.clip((z - cz) / rz, -1, 1)
        q = max(1e-3, 1 - abs(t) ** p) ** (1 / p)
        j = 1 + (jaw - 1) * float(ss(.25, -.6, t))
        c, s = np.cos(a), np.sin(a)
        return np.stack([(rx * q * j + off) * spow(c, 2 / n), np.where(s < 0, rf * q * (1 + (j - 1) * .5) + off, rb * q + off) * spow(s, 2 / n),
                         np.full(np.shape(a), z)], -1)

    def head_point(self, az, z, off=0.0):
        """az 0 = front, positive toward the character's left. Returns point and outward normal."""
        a = -math.pi / 2 + az
        p = self.head_ring(z, np.array([a, a + .02]), off)
        q = self.head_ring(min(z + .02, self.h[0] + self.h[4] * .995), np.array([a]), off)[0]
        return p[0], unit(np.cross(p[1] - p[0], q - p[0]))

    def ears(self, z, r, y=.03):
        def paint(c):
            col, h = skin(self.tone, self.blush, amount=.6)(c)
            d = np.hypot(c.N[..., 1] + .55, c.N[..., 2] * .8)
            return over(col, rgb(self.blush) * .7, np.clip(1 - d * 1.5, 0, 1) * .8), h
        for s in (1, -1):
            a = np.array([0.0 if s > 0 else math.pi])
            x = self.head_ring(z, a)[0][0]
            self.ball("Head", (x + s * r * .12, y, z), (r * .42, r * .72, r), paint, 12, 8)

    def nose(self, z, r, color=None, droop=0.0, amount=1.0):
        r = (r, r, r) if isinstance(r, (int, float)) else r
        p, _ = self.head_point(0, z)

        def paint(c):
            col, h = skin(color or self.tone, self.blush, amount=.5)(c)
            col = over(col, self.blush, np.clip(-c.N[..., 1], 0, 1) ** 2 * .55 * amount)
            c.gloss = .12
            return col, h
        self.ball("Head", p + np.array((0, -r[1] * .3, -droop)), r, paint, 14, 9, ao=False)

    def clump(self, root, way, ln, w, sag=.5, flat=.42, share="hair", paint=None, part="Head", n=5, up=None, segs=5):
        """One tapered lock. It leaves along `way`, then gravity takes over."""
        way = unit(np.array(way, float))
        pts, p, d = [], np.array(root, float), way
        for i in range(n):
            pts.append(p.copy())
            p = p + d * ln / (n - 1)
            d = unit(d + np.array((0, 0, -sag)) / (n - 1))
        prof = np.interp(np.linspace(0, 1, n), [0, .3, .7, 1], [.75, 1, .72, .06]) * w
        out = up if up is not None else np.array(root) - np.array((0, 0, self.h[0]))
        self.tube(part, pts, prof, paint, segs, flat=flat, up=unit(np.array(out, float) + 1e-6), share=share)

    def fringe(self, path, outward, paint, ln=.16, w=.045, share="fur", part="UpperTorso", jitter=.5, seed=0, segs=3):
        """Fur spikes that break up a silhouette."""
        r = np.random.default_rng(seed)
        for p, o in zip(path, outward):
            d = unit(np.array(o, float) + r.normal(0, jitter, 3) * .5)
            p = np.array(p, float)
            k = ln * r.uniform(.7, 1.3)
            self.tube(part, [p - d * .03, p + d * k], [w, .003], paint, segs, share=share)

    # ------------------------------------------------------------ jewelry and props
    def chain(self, z, r, drop, bead=.045, color="#f3b52c", piece="chain", n=30, pull=.0, y=0.0):
        """Rope chain resting on whatever is on the chest. Returns its lowest point."""
        self.on(piece)
        tree = self.bvh(TORSO)
        pts = []
        for i in range(n):
            a = 2 * math.pi * i / n - math.pi / 2
            f = (1 - math.sin(a)) / 2
            x, yy, zz = r * math.cos(a) * (1 - pull * f), r * .95 * math.sin(a) + y, z - drop * f ** 1.7
            hit = tree.ray_cast(V((x, -10 if math.sin(a) < .25 else 10, zz)), V((0, 1 if math.sin(a) < .25 else -1, 0)))[0]
            if hit:
                yy = min(yy, hit.y - bead * .6) if math.sin(a) < .25 else max(yy, hit.y + bead * .6)
            pts.append((x, yy, zz))

        def links(c):
            c.shade, c.gloss = 1.0, .4
            t = c.Y / (bead * 1.55)
            w = np.abs(np.sin((t + .22 * np.sin(c.u * 2 * math.pi)) * math.pi))
            return metal_ramp(c, color) * (.62 + .42 * w[..., None] ** .5), w ** .6 * bead * .3
        self.tube("UpperTorso", pts, bead, links, 7, closed=True, scale=1.1, ao=False)
        self.on("body")
        return np.array(pts[0])

    def medal(self, at, r, image, color="#f3b52c", piece="chain", part="UpperTorso", depth=.05, n=2.0):
        self.on(piece)

        def paint(c):
            c.shade = .9
            q, a = c.stamp(image, 0, c.L / 2, r * 2.05)
            col = metal_ramp(c, color)
            return over(col, q, a), a * .012
        y = self.front(at[0], at[2])[1] if part in TORSO else at[1]
        at = (at[0], min(at[1], y) - depth * .7, at[2])
        self.ball(part, at, (r, depth, r), paint, 20, 10, n=n, scale=2.2, ao=False)
        self.on("body")

    def glasses(self, z, x, rx, rz, w=.03, frame="#17141d", lens=None, n=2.6, piece="glasses", gap=.05, tint=None):
        """Real frames sitting on the face. lens: color or None for open rims."""
        self.on(piece)
        a = np.linspace(0, 2 * math.pi, 22, endpoint=False)
        fp = plain(frame, .7, .01)
        ex = {}
        for s in (1, -1):
            p, _ = self.head_point(math.atan2(x * s, self.h[2]), z)
            y0 = self.head_point(0, z)[0][1] - gap
            bow = lambda px: y0 + .16 * (abs(px) / self.h[1]) ** 2  # noqa: E731
            pts = [(x * s + rx * spow(math.cos(k), 2 / n), 0, z + rz * spow(math.sin(k), 2 / n)) for k in a]
            pts = [(q[0], bow(q[0]), q[2]) for q in pts]
            self.tube("Head", pts, w, fp, 6, closed=True, share="rim" + piece)
            if lens:
                def glass(c):
                    c.gloss = .5
                    col = c.flat(lens)
                    k = ((c.P[..., 0] * .8 + c.P[..., 2]) % .42) < .1
                    col = over(col, "#ffffff", k * .3)
                    if tint:
                        col = over(col, tint, ss(.3, .9, c.v) * .8)
                    return col, c.zero
                self.ball("Head", (x * s, bow(x * s) - .005, z), (rx * .98, .022, rz * .98), glass, 18, 8, n=n, ao=False)
            hinge = (x * s + rx * s, bow(x + rx), z + rz * .3)
            self.tube("Head", [hinge, (self.h[1] * s * 1.05, y0 + .3, z + rz * .28), (self.h[1] * s * 1.05, .1, z + rz * .15)], w * .85, fp, 5,
                      share="arm" + piece)
            ex[s] = hinge
        self.tube("Head", [(-x + rx * .95, y0, z + rz * .25), (0, y0 - .02, z + rz * .4), (x - rx * .95, y0, z + rz * .25)], w * .9, fp, 5)
        self.on("body")

    # ------------------------------------------------------------ plain body for the Marketplace route
    def nude(self, z_top, akeys, a1, lkeys, l1, foot, under="#2b2c36", unitard=False, hand=.2, torso_fn=None, z_low=-.5):
        """Skin over the whole body with an opaque underlayer painted on."""
        u = rgb(under)

        def tp(c):
            col, h = skin(self.tone, self.blush, torso_fn)(c)
            y = c.P[..., 2]
            m = c.aa(y - (z_top - .28 if unitard else .12))
            col = over(col, weave(c, u, .04), m)
            return col, h + m * .012

        def lp(c):
            col, h = skin(self.tone, self.blush)(c)
            m = c.aa(c.Y - .62)
            return over(col, weave(c, u, .04), m), h + m * .012
        self.torso(z_low, z_top, 0, tp, 16, 24, rim=(False, False))
        self.limb("Arm", akeys[0][0], a1, akeys, skin(self.tone, self.blush), rings=13, segs=14, rim=(False, False))
        self.limb("Leg", lkeys[0][0], l1, lkeys, lp, rings=12, segs=14, rim=(False, False))
        self.hands(hand)
        self.barefoot(*foot)


def sided(fn):
    """Mark a painter factory that needs to know which side it is on (+1 left, -1 right)."""
    fn.sided = True
    return fn


__all__ = ["Figure", "sided", "TORSO", "Face", "fur", "metal", "strand", "Image", "ImageDraw", "font", "ring_angles"]
