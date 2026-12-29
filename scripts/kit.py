"""Surface kit for Roblox R15 characters.

Blender space: Z up, facing -Y, character's left is +X, LowerTorso at the origin, 1 unit = 1 stud.
Exports as Y up / facing +Z, which is what Roblox requires.

Every surface is a grid that owns a rectangle of the character's texture. Its painter returns color plus a
height map in studs. Heights dent the mesh, shade the color map and become the normal map, so folds, stitching
and quilting line up in all three.
"""
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

sys.path.append(str(Path(__file__).resolve().parent.parent / ".deps"))
from PIL import Image  # noqa: E402

V = Vector
PARENT = {
    "Root": None, "HumanoidRootNode": "Root", "LowerTorso": "HumanoidRootNode",
    "UpperTorso": "LowerTorso", "Head": "UpperTorso",
}
for _s in ("Left", "Right"):
    PARENT.update({
        f"{_s}UpperArm": "UpperTorso", f"{_s}LowerArm": f"{_s}UpperArm", f"{_s}Hand": f"{_s}LowerArm",
        f"{_s}UpperLeg": "LowerTorso", f"{_s}LowerLeg": f"{_s}UpperLeg", f"{_s}Foot": f"{_s}LowerLeg",
    })
PARTS = [b for b in PARENT if b not in ("Root", "HumanoidRootNode")]
ATLAS = 2048
PAD = 4


def smooth(x):
    x = max(0.0, min(1.0, x))
    return x * x * (3 - 2 * x)


def ss(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def spow(x, p):
    return np.sign(x) * np.abs(x) ** p


def side_name(s):
    return "Left" if s > 0 else "Right"


def rgb(h):
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], float) / 255 if isinstance(h, str) else np.array(h, float)


def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-9)


def interp(keys, x):
    """Monotone Hermite through (x, a, b, ...) keys."""
    if len({len(k) for k in keys}) > 1:  # optional trailing values default to 0
        m = max(len(k) for k in keys)
        keys = [tuple(k) + (0,) * (m - len(k)) for k in keys]
    if x <= keys[0][0]:
        return keys[0][1:]
    if x >= keys[-1][0]:
        return keys[-1][1:]
    j = max(i for i, k in enumerate(keys) if k[0] <= x)
    a, b = keys[j], keys[j + 1]
    h = b[0] - a[0]
    t = (x - a[0]) / h

    def slope(i, c):
        if i == 0:
            return (keys[1][c] - keys[0][c]) / (keys[1][0] - keys[0][0])
        if i == len(keys) - 1:
            return (keys[-1][c] - keys[-2][c]) / (keys[-1][0] - keys[-2][0])
        d0 = (keys[i][c] - keys[i - 1][c]) / (keys[i][0] - keys[i - 1][0])
        d1 = (keys[i + 1][c] - keys[i][c]) / (keys[i + 1][0] - keys[i][0])
        return 0.0 if d0 * d1 <= 0 else 2 * d0 * d1 / (d0 + d1)

    return tuple((2 * t ** 3 - 3 * t * t + 1) * a[c] + (t ** 3 - 2 * t * t + t) * h * slope(j, c)
                 + (3 * t * t - 2 * t ** 3) * b[c] + (t ** 3 - t * t) * h * slope(j + 1, c) for c in range(1, len(a)))


def lift(grid, vs, h, w):
    """Bilinear upsample of an (R, C[, k]) grid whose rows sit at vs (0..1) to texel centers."""
    grid = np.asarray(grid, float)
    R, C = grid.shape[:2]
    y = np.interp((np.arange(h) + .5) / h, vs, np.arange(R))
    x = (np.arange(w) + .5) / w * (C - 1)
    i, j = np.clip(y.astype(int), 0, R - 2), np.clip(x.astype(int), 0, C - 2)
    fy, fx = y - i, x - j
    if grid.ndim == 3:
        fy, fx = fy[:, None, None], fx[None, :, None]
    else:
        fy, fx = fy[:, None], fx[None, :]
    I, J = i[:, None], j[None, :]
    return (grid[I, J] * (1 - fy) + grid[I + 1, J] * fy) * (1 - fx) + (grid[I, J + 1] * (1 - fy) + grid[I + 1, J + 1] * fy) * fx


def blur(a, px):
    """Gaussian blur, periodic across, clamped along."""
    n = a.shape[0]
    p = min(int(px * 3) + 1, n)
    b = np.pad(a, ((p, p), (0, 0)), mode="edge")
    fy, fx = np.fft.fftfreq(b.shape[0])[:, None], np.fft.rfftfreq(b.shape[1])[None]
    g = np.exp(-2 * (math.pi * px) ** 2 * (fy ** 2 + fx ** 2))
    return np.fft.irfft2(np.fft.rfft2(b) * g, s=b.shape)[p:p + n]


class Ctx:
    """What a painter sees. X, Y are studs along the surface: X = 0 at the front, Y from the first ring."""

    def __init__(self, P, N, X, Y, vs, dens, seed, side, scale):
        L, W = Y[-1].mean(), (X[:, -1] - X[:, 0]).mean()
        self.h = int(np.clip(L * dens, 8, 1300))
        self.w = int(np.clip(W * dens, 8, 1500))
        self.dens, self.L, self.W, self.side = min(self.h / L, self.w / W), L, W, side
        self.P, self.X, self.Y = (lift(g, vs, self.h, self.w) for g in (P, X, Y))
        self.N = unit(lift(N, vs, self.h, self.w))
        self.C = lift(np.repeat((X[:, -1:] - X[:, :1]), 2, 1), vs, self.h, self.w)
        self.v = ((np.arange(self.h) + .5) / self.h)[:, None] * np.ones((1, self.w))
        self.u = ((np.arange(self.w) + .5) / self.w)[None] * np.ones((self.h, 1))
        self.rng = np.random.default_rng(seed)
        self.gloss = 0.0
        self.shade = 1.0
        self.zero = np.zeros((self.h, self.w))

    def flat(self, color):
        return np.ones((self.h, self.w, 3)) * rgb(color)

    # shapes: signed distance in studs, turned into soft masks
    def aa(self, d, soft=1.0):
        return np.clip(.5 - d * self.dens / soft, 0, 1)

    def dx(self, x):
        d = self.X - x * self.C / self.W  # anchors keep their share of the girth, so seams stay vertical on tapers
        return (d + self.C / 2) % self.C - self.C / 2

    def box(self, x, y, w, h, r=0.02, rot=0.0):
        a, b = self.dx(x), self.Y - y
        if rot:
            a, b = a * math.cos(rot) + b * math.sin(rot), b * math.cos(rot) - a * math.sin(rot)
        a, b = np.abs(a) - w / 2 + r, np.abs(b) - h / 2 + r
        return np.hypot(np.maximum(a, 0), np.maximum(b, 0)) + np.minimum(np.maximum(a, b), 0) - r

    def seg(self, x0, y0, x1, y1):
        a, b = self.dx(x0), self.Y - y0
        ux, uy = x1 - x0, y1 - y0
        n = math.hypot(ux, uy)
        t = np.clip((a * ux + b * uy) / n / n, 0, 1)
        return np.hypot(a - ux * t, b - uy * t), t * n

    def noise(self, sx, sy=None, seed=0, oct=1):
        """Smooth noise in 0..1 with features about sx by sy studs, seamless around."""
        sy = sy or sx
        out, amp, tot = self.zero.copy(), 1.0, 0.0
        for o in range(oct):
            r = np.random.default_rng(seed + 101 * o + 7)
            nx, ny = max(2, round(self.W / sx * 2 ** o)), max(2, round(self.L / sy * 2 ** o))
            g = r.random((ny + 2, nx))
            y, x = self.v * ny, self.u * nx
            i, j = y.astype(int), x.astype(int)
            fy, fx = y - i, x - j
            fy, fx = fy * fy * (3 - 2 * fy), fx * fx * (3 - 2 * fx)
            j, k = j % nx, (j + 1) % nx
            out += amp * ((g[i, j] * (1 - fx) + g[i, k] * fx) * (1 - fy) + (g[i + 1, j] * (1 - fx) + g[i + 1, k] * fx) * fy)
            tot += amp
            amp *= .5
        return out / tot

    def grain(self, amount, seed=0):
        return (np.random.default_rng(seed + 5).random((self.h, self.w)) - .5) * 2 * amount

    def fold(self, x, y, ang, ln, w, amp, bend=0.0):
        """One cloth fold: a tapered ridge, crisp underneath and soft on top."""
        a, b = self.dx(x), self.Y - y
        c, s = math.cos(ang), math.sin(ang)
        t = (a * c + b * s) / ln + .5
        d = b * c - a * s + bend * ((t - .5) ** 2 * 4 - 1)
        m = (t > 0) & (t < 1)
        out = np.zeros_like(a)
        tt, dd = t[m], d[m]
        ww = np.where(dd > 0, w * .55, w * 1.25)
        out[m] = amp * np.sin(math.pi * tt) ** .8 * (np.exp(-(dd / ww) ** 2) - .45 * np.exp(-((dd - w * .95) / (w * .5)) ** 2))
        return out

    def stamp(self, img, x, y, w, h=None, flip=False):
        """Alpha image laid on the surface. Returns color, alpha."""
        a = np.asarray(img.convert("RGBA"), float) / 255
        ih, iw = a.shape[:2]
        h = h or w * ih / iw
        dx = self.dx(x) * (-1 if flip else 1)
        px = (dx / w + .5) * iw - .5
        py = (.5 + (self.Y - y) / h if flip else .5 - (self.Y - y) / h) * ih - .5
        ok = (px >= 0) & (py >= 0) & (px < iw - 1.01) & (py < ih - 1.01)
        i, j = np.where(ok, py, 0).astype(int), np.where(ok, px, 0).astype(int)
        fy, fx = (py - i)[..., None], (px - j)[..., None]
        q = (a[i, j] * (1 - fx) + a[i, j + 1] * fx) * (1 - fy) + (a[i + 1, j] * (1 - fx) + a[i + 1, j + 1] * fx) * fy
        return q[..., :3], q[..., 3] * ok


def over(base, color, mask):
    return base * (1 - mask[..., None]) + (color if isinstance(color, np.ndarray) and color.ndim == 3 else rgb(color)) * mask[..., None]


class Surf:
    pass


class Character:
    def __init__(self, name, density=230):
        self.name, self.density = name, density
        self.parts = {p: ([], []) for p in PARTS}  # verts, faces(idx, uvs, group, piece, kind)
        self.joints = {"Root": V((0, 0, 0)), "HumanoidRootNode": V((0, 0, 0)), "LowerTorso": V((0, 0, 0))}
        self.limbs = {}
        self.waist = (0.4, 0.2)
        self.classic_span = (-.5, 1.8)
        self.surfs = []
        self.shared = {}
        self.piece = "body"
        self._group = 0

    # ---------------------------------------------------------------- surfaces
    def surf(self, part, P, paint, closed=True, splits=(), cap="fan", scale=1.0, share=None, side=1, bump=1.0, tag=None,
             kind="shell", ao=True, limb_end=1.0, loop=False):
        """P: (rings, columns, 3). Closed grids wrap around. splits = [(ring index, next part)].

        share reuses one texture island between copies (hair strands, laces, fingers).
        """
        P = np.asarray(P, float)
        if closed:
            P = np.concatenate([P, P[:, :1]], 1)
        R, C = P.shape[:2]
        step = np.linalg.norm(np.diff(P, axis=1), axis=2)
        X = np.concatenate([np.zeros((R, 1)), np.cumsum(step, 1)], 1)
        X -= X[:, C // 2][:, None] if C % 2 else (X[:, C // 2 - 1] + X[:, C // 2])[:, None] / 2
        rise = np.linalg.norm(np.diff(P, axis=0), axis=2).mean(1)
        y = np.concatenate([[0], np.cumsum(np.maximum(rise, 1e-4))])
        vs = y / y[-1]
        Y = np.repeat(y[:, None], C, 1)
        Q = np.concatenate([P[:, -2:-1], P, P[:, 1:2]], 1) if closed else P
        du = (Q[:, 2:] - Q[:, :-2]) if closed else np.gradient(P, axis=1)
        dv = np.gradient(P, axis=0)
        N = np.cross(du, dv)
        weak = np.linalg.norm(N, axis=2) < 1e-9
        N = unit(N)
        N[weak] = 0
        if loop:
            N[0] = N[-1] = unit(N[0] + N[-1])
        if share is not None and share in self.shared:
            s = self.shared[share]
        else:
            s = Surf()
            s.ctx = Ctx(P, N, X, Y, vs, self.density * scale, 1000 + len(self.surfs), side, scale)
            s.color, s.height = paint(s.ctx)
            s.vs, s.shared, s.tag, s.ao = vs, share is not None or not ao, tag, None
            s.id, s.piece, s.limb_end = len(self.surfs), self.piece, limb_end
            self.surfs.append(s)
            if share is not None:
                self.shared[share] = s
        if bump:
            hh, ww = s.height.shape
            i = np.clip((vs * hh).astype(int), 0, hh - 1)
            j = np.clip((np.linspace(0, 1, C) * ww).astype(int), 0, ww - 1)
            d = blur(s.height, s.ctx.dens * .02)[np.ix_(i, j)]
            if closed:
                d[:, -1] = d[:, 0]
            if loop:
                d[-1] = d[0]
            P = P + N * d[..., None] * bump
        s.grid = (P, N)
        self._mesh(part, P, vs, s, closed, splits, cap, kind)
        return s

    def _mesh(self, part, P, vs, s, closed, splits, cap, kind):
        R, C = P.shape[:2]
        S = C - 1 if closed else C
        self._group += 1
        cuts = [0] + [i for i, _ in splits] + [R - 1]
        for (lo, hi), name in zip(zip(cuts, cuts[1:]), [part] + [p for _, p in splits]):
            verts, faces = self.parts[name]
            base = len(verts)
            verts.extend(V(P[i, k]) for i in range(lo, hi + 1) for k in range(S))
            at = lambda i, k: base + (i - lo) * S + k % S  # noqa: E731
            uv = lambda i, k: (s.id, k / (C - 1), vs[i])  # noqa: E731
            for i in range(lo, hi):
                for k in range(C - 1):
                    q = [(i, k), (i, k + 1), (i + 1, k + 1), (i + 1, k)]
                    faces.append((tuple(at(*c) for c in q), [uv(*c) for c in q], self._group, self.piece, kind))
            for top, i in ((0, lo), (1, hi)):
                inner = "cap" if kind == "shell" or 0 < i < R - 1 else "endcap"  # joint cuts vanish in one-piece items
                if cap == "fan":
                    if np.ptp(P[i], axis=0).max() < 1e-6:
                        continue
                    ci = len(verts)
                    verts.append(V(P[i, :S].mean(0)))
                    for k in range(C - 1):
                        a, b = (k, k + 1) if top else (k + 1, k)
                        faces.append(((at(i, a), at(i, b), ci), [uv(i, a), uv(i, b), uv(i, (a + b) / 2)], self._group, self.piece, inner))
                elif cap == "strip":  # C-shaped section: columns k and S-1-k face each other
                    for k in range(S // 2 - 1):
                        a, b = (k, k + 1) if top else (k + 1, k)
                        q = [a, b, S - 1 - b, S - 1 - a]
                        faces.append((tuple(at(i, c) for c in q), [uv(i, c) for c in q], self._group, self.piece, inner))

    def ball(self, part, c, r, paint, segs=14, rows=9, rot=None, n=2.0, **kw):
        r = (r, r, r) if isinstance(r, (int, float)) else r
        ph = -math.pi / 2 + math.pi * np.clip(np.arange(rows + 1) / rows, .012, .988)
        a = math.pi / 2 + 2 * math.pi * np.arange(segs) / segs
        q = spow(np.cos(ph), 2 / n)[:, None]
        P = np.stack([r[0] * q * spow(np.cos(a), 2 / n), r[1] * q * spow(np.sin(a), 2 / n),
                      r[2] * spow(np.sin(ph), 2 / n)[:, None] * np.ones(segs)], 2)
        if rot is not None:
            P = P @ np.array(rot).T
        return self.surf(part, P + np.array(c), paint, kind="solid", **{"bump": 0, **kw})

    def tube(self, part, path, radius, paint, segs=7, closed=False, flat=1.0, up=None, **kw):
        """Tube along a path. radius may be a list; flat squashes it along the up direction."""
        path = np.array([tuple(p) for p in path], float)
        n = len(path)
        rad = np.broadcast_to(np.asarray(radius, float), (n,))
        t = unit((np.roll(path, -1, 0) - np.roll(path, 1, 0)) if closed else np.gradient(path, axis=0))
        u = np.array(up if up is not None else ((0, 0, 1) if abs(t[0][2]) < .9 else (0, 1, 0)), float)
        rows = []
        a = 2 * math.pi * np.arange(segs) / segs
        for i in range(n):
            x = unit(np.cross(u, t[i]))
            u = np.cross(t[i], x)
            rows.append(path[i] + (x * np.cos(a)[:, None] + u * np.sin(a)[:, None] * flat) * rad[i])
        if closed:
            rows.append(rows[0])
        kw = {"bump": 0, "kind": "solid", **kw}
        return self.surf(part, rows, paint, cap=None if closed else "fan", loop=closed, **kw)

    # ---------------------------------------------------------------- surface queries
    def bvh(self, parts, piece=None):
        vs, fs = [], []
        for p in [parts] if isinstance(parts, str) else parts:
            pv, pf = self.parts[p]
            fs += [tuple(len(vs) + i for i in f[0]) for f in pf if piece is None or f[3] in piece]
            vs += pv
        return BVHTree.FromPolygons(vs, fs)

    def front(self, x, z, parts=("UpperTorso", "LowerTorso"), back=False, tree=None):
        s = 1 if back else -1
        tree = tree or self.bvh(parts)
        loc = tree.ray_cast(V((x, s * 10, z)), V((0, -s, 0)))[0]
        return loc or tree.find_nearest(V((x, s, z)))[0]

    # ---------------------------------------------------------------- skinning
    def weights(self, part, p):
        if part == "Head":
            return {"Head": 1.0}
        if "Torso" in part:
            z, b = self.waist
            u = smooth((p.z - z + b) / (2 * b))
            return {"UpperTorso": u, "LowerTorso": 1 - u}
        side = "Left" if part.startswith("Left") else "Right"
        kind = "Arm" if ("Arm" in part or "Hand" in part) else "Leg"
        o, d, s1, s2, b = self.limbs[side + kind]
        s = (p - o).dot(d)
        hi = smooth((s - s1 + b) / (2 * b))
        b2 = b * 0.6
        end = smooth((s - s2 + b2) / (2 * b2))
        tip = "Hand" if kind == "Arm" else "Foot"
        return {f"{side}Upper{kind}": 1 - hi, f"{side}Lower{kind}": hi * (1 - end), side + tip: hi * end}

    # ---------------------------------------------------------------- texture
    def bake(self):
        """Light every island from its heights and nearby geometry, pack them, return color and normal images."""
        tree = self.bvh(PARTS)
        rays = [V((math.sqrt(q) * math.cos(a), math.sqrt(q) * math.sin(a), math.sqrt(1 - q))) for q, a in
                (((i + .5) / 32, i * 2.399963) for i in range(32))]
        done = []
        for s in self.surfs:
            c = s.ctx
            h, w = s.height.shape
            if s.shared:
                ao = np.ones((h, w))
            else:
                P, N = s.grid
                g = np.ones(P.shape[:2])
                for i in range(P.shape[0]):
                    for j in range(P.shape[1]):
                        if N[i, j].any():
                            q = V((0, 0, 1)).rotation_difference(V(N[i, j]))
                            o = V(P[i, j] + N[i, j] * .03)
                            hit = (tree.ray_cast(o, q @ r, .8)[3] for r in rays)
                            g[i, j] = 1 - sum(1 - d / .8 for d in hit if d is not None) / 32
                ao = np.clip(blur(lift(g, s.vs, h, w), c.dens * .05), 0, 1)
            ht = s.height
            px = c.dens
            hy = np.gradient(ht, axis=0) * px
            hx = (np.roll(ht, -1, 1) - np.roll(ht, 1, 1)) * px / 2
            T = np.gradient(c.P, axis=1)
            B = np.gradient(c.P, axis=0)
            T, B = unit(T), unit(B)
            light = unit(np.array([-.45, -.25, .85]))
            tilt = -(hx * (T @ light) + hy * (B @ light))  # how far this texel leans into the light
            cav = ht - blur(ht, px * .035)
            wide = ht - blur(ht, px * .11)
            k = c.shade * (1 - .5 * ss(.45, .95, s.color.mean(2)))  # pale cloth shows softer folds
            lum = 1 + k * (.62 * np.tanh(tilt * 1.1) + np.clip(cav * 11, -.3, .16) + np.clip(wide * 4, -.22, .12))
            lum *= (.36 + .64 * ao ** .85) * (.93 + .1 * c.N[..., 2])
            if c.gloss:
                n = unit(c.N - (T * hx[..., None] + B * hy[..., None]))
                for d, p, a in (((-.4, -.7, .6), 24, 1), ((.7, .3, .45), 14, .45), ((.1, -.9, -.2), 30, .25)):
                    lum = lum + c.gloss * a * np.clip(n @ unit(np.array(d)), 0, 1) ** p * ao
            lum = np.clip(lum, .1, 1.7)[..., None]
            dark = np.clip(1 - lum, 0, 1)
            col = np.minimum(s.color, .95) * lum + np.clip(lum - 1, 0, 1) * .22  # highlights lift toward white
            col = col * (1 - dark * np.array([.10, .22, .02]))  # shadows drift to a warm violet
            normal = unit(np.dstack([-hx * .8, -hy * .8, np.ones_like(hx)]))
            s.final = np.clip(col, 0, 1)
            s.color = None
            done.append((s, s.final, normal * .5 + .5))
        # shelf pack, shrinking everything a little until it fits
        f = 1.0
        while True:
            boxes, x, y, row = {}, 0, 0, 0
            for s, col, _ in sorted(done, key=lambda d: -d[1].shape[0]):
                h, w = (max(4, int(q * f)) for q in col.shape[:2])
                if x + w + 2 * PAD > ATLAS:
                    x, y, row = 0, y + row, 0
                boxes[s.id] = (x + PAD, y + PAD, w, h)
                x, row = x + w + 2 * PAD, max(row, h + 2 * PAD)
            if y + row <= ATLAS and all(b[2] + 2 * PAD <= ATLAS for b in boxes.values()):
                break
            f *= .97
        self.fit = f
        out = [np.ones((ATLAS, ATLAS, 3)) * .5, np.ones((ATLAS, ATLAS, 3)) * np.array([.5, .5, 1])]
        for s, *maps in done:
            x, y, w, h = boxes[s.id]
            for img, m in zip(out, maps):
                if m.shape[:2] != (h, w):
                    m = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).resize((w, h), Image.LANCZOS), float) / 255
                img[y - PAD:y + h + PAD, x - PAD:x + w + PAD] = np.pad(m, ((PAD, PAD), (PAD, PAD), (0, 0)), mode="edge")
        self.boxes = boxes
        return [Image.fromarray((np.clip(m[::-1], 0, 1) * 255 + .5).astype(np.uint8)) for m in out]

    def classic(self, pants=False):
        """Flatten the finished garments onto Roblox's 585x559 classic clothing template."""
        out = np.zeros((559, 585, 4))
        z0, z1 = self.classic_span
        body = ("bottom", "boxers", "belt", "shoes", "socks")
        if not pants:  # a cropped top still fills the whole classic torso
            z0 = min([min(s.tag[1]) for s in self.surfs if s.tag and s.tag[0] == "torso" and s.piece not in (*body, "body")], default=z0)

        def put(x, y, col, a):
            h, w = a.shape
            box = out[y:y + h, x:x + w]
            box[..., :3] = box[..., :3] * (1 - a[..., None]) + col * a[..., None]
            box[..., 3] = np.maximum(box[..., 3], a)

        def pick(s, v, u, ok):
            f = s.final
            i = np.clip((v * f.shape[0]).astype(int), 0, f.shape[0] - 1)
            j = np.clip((u % 1 * f.shape[1]).astype(int), 0, f.shape[1] - 1)
            return f[i, j], ok * 1.0

        for s in self.surfs:
            if not s.tag or s.piece == "body" or (s.piece in body) != pants:
                continue
            kind, at, gap = s.tag
            lo, hi = min(at), max(at)
            if kind == "torso":
                for x, w, mid in ((165, 64, -96), (231, 128, 0), (361, 64, 96), (427, 128, 192)):
                    z = z1 - (np.arange(128) + .5) / 128 * (z1 - z0)
                    ang = (mid + np.arange(w) - w / 2 + .5) / 384 * 2 * math.pi  # 0 = front, + = character's left
                    ang = (ang + math.pi) % (2 * math.pi) - math.pi
                    v = np.interp(z, at, s.vs)[:, None] * np.ones((1, w))
                    if gap is None:
                        u, ok = ang / (2 * math.pi) + .5, np.ones(w)
                    else:
                        t = ang % (2 * math.pi)
                        u, ok = (t - gap) / (2 * math.pi - 2 * gap) * .5, (t > gap) & (t < 2 * math.pi - gap)
                    ok = ((z >= lo) & (z <= hi))[:, None] * ok[None]
                    put(x, 74, *pick(s, v, np.repeat(u[None], 128, 0), ok))
            else:
                side, end, foot = kind[1], s.limb_end, kind[0] == "Shoe"
                order = {"Right": (("F", 217), ("L", 19), ("B", 85), ("R", 151)), "Left": (("F", 308), ("L", 374), ("B", 440), ("R", 506))}[side]
                for q, (_, x) in enumerate(order):
                    u = .5 - (q + (np.arange(64) + .5) / 64 - .5) / 4
                    if foot:
                        v, ok, y, n = 1 - (np.arange(22) + .5) / 22 * .98, np.ones(22), 461, 22
                        u = 1 - u
                    else:
                        d = (np.arange(128) + .5) / 128 * end
                        v, ok, y, n = np.interp(d, at, s.vs), (d >= lo) & (d <= hi), 355, 128
                    put(x, y, *pick(s, v[:, None] * np.ones((1, 64)), np.repeat(u[None], n, 0), ok[:, None] * np.ones((1, 64))))
        for x, y, w, h, sx, sy in ((231, 8, 128, 64, 231, 76), (231, 204, 128, 64, 231, 199), (217, 289, 64, 64, 217, 357), (308, 289, 64, 64, 308, 357),
                                   (217, 485, 64, 64, 217, 480), (308, 485, 64, 64, 308, 480)):
            row = out[sy, sx:sx + w]
            if row[:, 3].mean() > .5:
                out[y:y + h, x:x + w] = (*np.median(row[row[:, 3] > .5][:, :3], 0), 1)
        return Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8), "RGBA")

    def _uv(self, c):
        x, y, w, h = self.boxes[c[0]]
        return (x + .5 + c[1] * (w - 1)) / ATLAS, (y + .5 + c[2] * (h - 1)) / ATLAS

    # ---------------------------------------------------------------- Blender objects
    def material(self, color_path, normal_path):
        mat = bpy.data.materials.new(self.name + "_Mat")
        mat.use_nodes = True
        nt = mat.node_tree
        bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = bpy.data.images.load(str(color_path))
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        if normal_path:
            nrm = nt.nodes.new("ShaderNodeTexImage")
            nrm.image = bpy.data.images.load(str(normal_path))
            nrm.image.colorspace_settings.name = "Non-Color"
            nm = nt.nodes.new("ShaderNodeNormalMap")
            nt.links.new(nrm.outputs["Color"], nm.inputs["Color"])
            nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
        bsdf.inputs["Roughness"].default_value = 0.8
        return mat

    def build(self, mat):
        arm = self._armature()
        normals = self._normals()
        objs = []
        for part in PARTS:
            vs, fs = self.parts[part]
            me = bpy.data.meshes.new(part + "_Geo")
            me.from_pydata(vs, [], [f[0] for f in fs])
            uvl = me.uv_layers.new(name="UVMap")
            loop_normals = []
            for poly, f, fn in zip(me.polygons, fs, normals[part]):
                poly.use_smooth = True
                loop_normals += fn
                for li, c in zip(poly.loop_indices, f[1]):
                    uvl.data[li].uv = self._uv(c)
            me.normals_split_custom_set(loop_normals)
            me.materials.append(mat)
            ob = bpy.data.objects.new(part + "_Geo", me)
            bpy.context.scene.collection.objects.link(ob)
            groups = {}
            for i, v in enumerate(vs):
                for bone, w in self.weights(part, v).items():
                    if w > 0.001:
                        if bone not in groups:
                            groups[bone] = ob.vertex_groups.new(name=bone)
                        groups[bone].add([i], w, "REPLACE")
            ob.parent = arm
            ob.modifiers.new("Armature", "ARMATURE").object = arm
            objs.append(ob)
        return arm, objs

    def pieces(self):
        return sorted({f[3] for _, fs in self.parts.values() for f in fs} - {"body"})

    def build_piece(self, piece, mat, thickness=0.045):
        """One clothing item as a single mesh in wearing position. Fabric tubes become open shells with an inner wall."""
        verts, faces, uvs, index, shell = [], [], [], {}, []
        for vs, fs in self.parts.values():
            for idx, uv, grp, pc, kind in fs:
                if pc != piece or kind == "cap":
                    continue
                ids = []
                for i in idx:
                    key = (grp, *(round(c, 4) for c in vs[i]))
                    if key not in index:
                        index[key] = len(verts)
                        verts.append(vs[i].copy())
                    ids.append(index[key])
                if len(set(ids)) < 3:
                    continue
                if kind == "shell":
                    shell.append(len(faces))
                faces.append(tuple(ids))
                uvs.append([self._uv(c) for c in uv])
        normal, edges = defaultdict(V), {}
        for fi in shell:
            f = faces[fi]
            n = V()
            for a, b in zip(f, f[1:] + f[:1]):
                n += verts[a].cross(verts[b])
                edges[(a, b)] = fi
            for i in f:
                normal[i] += n
        inner = {}
        for i, n in normal.items():
            inner[i] = len(verts)
            verts.append(verts[i] - n.normalized() * thickness)
        for fi in shell:
            faces.append(tuple(inner[i] for i in reversed(faces[fi])))
            uvs.append(list(reversed(uvs[fi])))
        for (a, b), fi in edges.items():
            if (b, a) not in edges:
                uv = uvs[fi][faces[fi].index(a)]
                faces.append((b, a, inner[a], inner[b]))
                uvs.append([uv] * 4)
        name = f"{self.name}_{piece}"
        me = bpy.data.meshes.new(name)
        me.from_pydata(verts, [], faces)
        uvl = me.uv_layers.new(name="UVMap")
        for poly, uv in zip(me.polygons, uvs):
            poly.use_smooth = True
            for li, c in zip(poly.loop_indices, uv):
                uvl.data[li].uv = c
        me.materials.append(mat)
        ob = bpy.data.objects.new(name, me)
        bpy.context.scene.collection.objects.link(ob)
        tris = sum(len(p.vertices) - 2 for p in me.polygons)
        if tris > 3950:  # Roblox allows 4,000 triangles per wearable item
            m = ob.modifiers.new("fit", "DECIMATE")
            m.ratio, m.use_collapse_triangulate = 3850 / tris, True
            bpy.context.view_layer.objects.active = ob
            bpy.ops.object.modifier_apply(modifier="fit")
            me = ob.data
        me.set_sharp_from_angle(angle=math.radians(60))
        return ob

    def _armature(self):
        data = bpy.data.armatures.new(self.name + "_Rig")
        arm = bpy.data.objects.new("Armature", data)
        bpy.context.scene.collection.objects.link(arm)
        bpy.context.view_layer.objects.active = arm
        bpy.ops.object.mode_set(mode="EDIT")
        for name, parent in PARENT.items():
            b = data.edit_bones.new(name)
            b.head = self.joints[name]
            # Every bone points straight up so its exported rotation is identity, like Roblox's own R15 joints.
            b.tail = b.head + V((0, 0, 0.3))
            b.roll = 0
            b.use_deform = name not in ("Root", "HumanoidRootNode")
            if parent:
                b.parent = data.edit_bones[parent]
        bpy.ops.object.mode_set(mode="OBJECT")
        return arm

    def _normals(self, limit=math.cos(math.radians(60))):
        """Corner normals merged by position across parts, so seams between body parts stay invisible."""
        near, flat, out = defaultdict(list), {}, {}
        for part, (vs, fs) in self.parts.items():
            flat[part] = []
            for idx, _, grp, _, kind in fs:
                n = V()
                for a, b in zip(idx, idx[1:] + idx[:1]):
                    n += vs[a].cross(vs[b])
                flat[part].append(n)
                if "cap" not in kind:
                    for i in idx:
                        near[(grp, *(round(c, 4) for c in vs[i]))].append(n)
        for part, (vs, fs) in self.parts.items():
            out[part] = []
            for (idx, _, grp, _, kind), n in zip(fs, flat[part]):
                nn = n.normalized() if n.length > 1e-12 else V((0, 0, 1))
                row = []
                for i in idx:
                    s = V()
                    if "cap" not in kind:
                        for m in near[(grp, *(round(c, 4) for c in vs[i]))]:
                            if m.length > 1e-12 and m.normalized().dot(nn) > limit:
                                s += m
                    row.append(s.normalized() if s.length > 1e-12 else nn)
                out[part].append(row)
        return out
