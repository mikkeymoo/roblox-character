"""Reusable clothes, hats, hair and props built on Figure. Every function takes the figure first."""
import math

import numpy as np
from fabric import *  # noqa: F403
from figure import TORSO, ring_angles
from kit import V, over, rgb, ss, unit

def hood_down(c, z, r, color, seed=0, lining=None, part="UpperTorso", fat=.17):
    """A hood lying on the shoulders, with a crossed collar at the throat."""
    n = 18
    pts, rad = [], []
    for i in range(n):
        a = -math.pi / 2 + 2 * math.pi * i / n
        b = .5 + .5 * math.sin(a)
        pts.append((r * math.cos(a) * (1.02 + .06 * b), (r * .96) * math.sin(a) + .14 * b, z + .16 * b - .05 * (1 - b)))
        rad.append(.1 + fat * .55 * b)

    def paint(q):
        h = drape(q, 26, .3, .4, .04, .024, 0, 1, seed=seed) + (q.noise(.2, .3, seed) - .5) * .02
        return weave(q, color, .03, seed), h
    c.tube(part, pts, rad, paint, 9, closed=True, bump=1)
    y = max(p[1] for p in pts)

    def bag(q):
        h = drape(q, 16, .9, .4, .045, .03, .1, .9, seed=seed + 2)
        h = seam(q, h, 0, 0, 0, q.L)
        return weave(q, color, .03, seed), h
    c.ball(part, (0, y + .02, z - .12), (r * .92, .2 + fat * .4, .3), bag, 16, 9, bump=1, n=2.3)


def drawstrings(c, z, x, ln, color, part="UpperTorso"):
    tree = c.bvh(TORSO)
    for s in (1, -1):
        k = ln * (1 if s > 0 else .8)
        pts = [np.array(c.front(s * (x + .03 * math.sin(i * 1.1)), z - k * i / 5, tree=tree)) + (0, -.03, 0) for i in range(6)]
        c.tube(part, pts, .026, plain(color, .05, .15), 6, share="cord")
        c.tube(part, [pts[-1] + (0, 0, .01), pts[-1] + (0, -.005, -.09)], .034, metal("#cfd3dc"), 6, share="aglet")


def fuzzy_bucket(c, z, base, tip, dark, spots=None, piece="hat", part="Head"):
    c.on(piece)
    prof = [(-.27, .33), (-.22, .37), (-.1, .24), (.0, .13), (.1, .1), (.24, .08), (.33, .03), (.375, -.12), (.38, -.4)]
    a = ring_angles(26)
    P = [c.head_ring(min(z, c.h[0] + c.h[4] * .5), a, o) * (1, 1, 0) + (0, .02, z + dz) for dz, o in prof]
    P.insert(0, c.head_ring(min(z, c.h[0] + c.h[4] * .5), a, .16) * (1, 1, 0) + (0, .02, z - .14))
    f = fur(base, tip, dark, 3, spots, .12)
    c.surf(part, P, f, kind="solid", bump=1.2)
    spike = lambda q: (over(over(q.flat(dark), base, ss(0, .4, q.v)), tip, ss(.4, 1, q.v)), q.zero)  # noqa: E731
    rim, crown = np.array(P[2]), np.array(P[7])
    for row, up, ln in ((rim, -.35, .13), (crown, .9, .1)):
        mid = row.mean(0)
        idx = np.linspace(0, len(row), 38, endpoint=False)
        pts = [row[int(i)] * (1 - i % 1) + row[(int(i) + 1) % len(row)] * (i % 1) for i in idx]
        c.fringe(pts, [unit(p - mid) + (0, 0, up) for p in pts], spike, ln, .042, "furtip" + piece, part)
    c.on("body")


def pizza(c, s):
    """A drooping slice, held out in the hand."""
    c.on("pizza")
    part = "RightHand" if s < 0 else "LeftHand"
    g = np.array(c.grip(s)) + (.02 * s, -.16, -.02)
    rows = []
    for i in range(8):
        t = i / 7
        w, th = .34 * (1 - t) + .012, .035
        m = g + (0, -.02 - .72 * t, .1 * math.sin(t * 2.2) - .16 * t * t)
        rows.append([m + (w * k, 0, th * q - .05 * (1 - t) * k * k * 0) for k, q in
                     ((0, -1), (.6, -1), (1, 0), (.6, 1), (0, 1), (-.6, 1), (-1, 0), (-.6, -1))])
    # columns run counter-clockwise around the direction of travel (-Y)

    def paint(q):
        x, y = q.P[..., 0] - g[0], -(q.P[..., 1] - g[1])
        col = weave(q, "#ffc34d", .06)
        col = over(col, "#e2592b", np.clip(q.noise(.12, .12, 3, 2) * 2.6 - 1.45, 0, 1) * .8)
        h = q.noise(.1, .1, 8, 2) * .02
        top = ss(.1, .4, q.N[..., 2])
        for px, py, r in ((-.1, .16, .085), (.12, .24, .08), (.0, .42, .07), (-.03, .58, .035)):
            d = np.hypot(x - px, y - py) - r
            m = np.clip(.5 - d * q.dens, 0, 1) * top
            col = over(col, "#c22f22", m)
            col = over(col, "#8e1a16", np.clip(.5 - (np.abs(d) - .01) * q.dens, 0, 1) * top)
            h = h + m * .018
        for i in range(9):
            r = np.random.default_rng(i)
            d = np.hypot(x - r.uniform(-.15, .15), y - r.uniform(.05, .6)) - .018
            col = over(col, "#3f8f3a", np.clip(.5 - d * q.dens, 0, 1) * top)
        col = over(col, "#d99143", 1 - top)
        q.gloss = .2
        return col, h
    c.surf(part, np.array(rows), paint, kind="solid", scale=1.6, ao=False)
    c.tube(part, [g + (x, .0 + .05 * (1 - (x / .34) ** 2) * 0, .02 + 0 * x) for x in np.linspace(-.38, .38, 9)],
           [.05, .08, .09, .092, .09, .092, .09, .08, .05],
           plain("#d98c3a", .1, .08, lambda q, col, h: (over(col, "#8a4a1c", np.clip(q.noise(.12, .12, 6, 2) * 2.4 - 1.3, 0, 1)), h + q.noise(.1, .1, 2) * .02)), 8)
    c.on("body")


def messy_hair(c, base, tip, dark, n=62, ln=.5, w=.13, seed=0, bangs=True, lift=.35, low=-.25, sag=.9, part_az=.3, spike=.0, piece="hair"):
    """Layered anime-style hair: a scalp cap, then rows of tapered locks from the nape up, with choppy bangs."""
    c.on(piece)
    cz, rx, rf, rb, rz, *_ = c.h
    lock = strand(base, tip, dark)
    a = ring_angles(22)
    down = .5 - .5 * np.sin(a)  # 0 at the back, 1 at the front
    P = []
    for q in (0, .2, .42, .64, .84, .97):
        lo = np.where(down > .5, .5 + .1 * (down - .5), -.25 + 1.5 * down)  # nape to hairline
        z = cz + rz * (lo + (.97 - lo) * q)
        P.append(np.stack([c.head_ring(zz, np.array([aa]), .035)[0] for zz, aa in zip(z, a)]) + (0, 0, .045 * q))
    top = P[-1].mean(0)
    P += [top + (P[-1] - top) * k + (0, 0, dz) for k, dz in ((.75, .03), (.4, .05), (.06, .06))]
    scalp = lambda q: (over(weave(q, dark, .08), base, q.noise(.03, .5, 3, 2) * .8) * (.7 + .5 * q.noise(.02, .5, 9))[..., None], q.zero)  # noqa: E731
    c.surf("Head", P, scalp, kind="solid")
    r = np.random.default_rng(seed)
    rows = [(low, .28), (.05, .26), (.3, .22), (.6, .14), (.86, .05)]
    for (h, f), k in zip(rows, (.24, .22, .2, .2, .16)):
        m = int(n * k)
        for i in range(m):
            az = (i + r.uniform(-.3, .3)) / m * 2 * math.pi
            front = abs((az + math.pi) % (2 * math.pi) - math.pi) < 1.0
            if front and h < .7:
                continue
            p, nrm = c.head_point(az, cz + rz * min(h + r.uniform(-.06, .06), .93), .02)
            tan = unit(np.cross((0, 0, 1), nrm + 1e-6))
            way = nrm * (1, 1, .25) * (lift + f * 1.6 + spike) + np.array((0, 0, -.55 + h * .35 + spike)) + tan * r.uniform(-.55, .55)
            c.clump(p, way, ln * r.uniform(.75, 1.25), w * r.uniform(.8, 1.25), sag * r.uniform(.7, 1.3), paint=lock, share=piece)
    if bangs:
        for i in range(11):
            t = (i + .5) / 11 * 2 - 1
            az = t * 1.05
            p, nrm = c.head_point(az, cz + rz * .82, .045)
            side = np.cross((0, 0, 1), nrm) * (1 if az > part_az else -1)
            way = nrm * .42 + side * .5 + np.array((0, 0, -.55))
            c.clump(p, way, rz * r.uniform(.72, .98), w * r.uniform(1.0, 1.35), .75, .35, piece, lock, up=nrm)
    c.on("body")


def long_hair(c, base, tip, dark, ln=1.3, w=.15, seed=0, n=30, bangs=True, piece="hair"):
    """Straight curtain of locks down the back and sides, over the same cap and bangs."""
    messy_hair(c, base, tip, dark, 34, .42, w, seed, bangs, .1, .25, 1.4, piece=piece)
    c.on(piece)
    cz, rz = c.h[0], c.h[4]
    lock = strand(base, tip, dark)
    r = np.random.default_rng(seed + 1)
    for i in range(n):
        az = .95 + (i + .5) / n * (2 * math.pi - 1.9)
        p, nrm = c.head_point(az, cz + rz * r.uniform(.2, .55), .05)
        c.clump(p, nrm * .28 + np.array((0, 0, -1)), ln * r.uniform(.8, 1.12), w * r.uniform(.9, 1.25), .5, .4, piece, lock, n=6)
    c.on("body")


def headphones(c, z, color, pad, neck=False, piece="headphones"):
    """Over the ears, or resting on the collar with neck=True."""
    c.on(piece)
    shell = plain(color, .5, .01)
    cz, rx, *_ , = c.h
    if neck:
        a = np.linspace(-2.1, 2.1, 15)
        c.tube("UpperTorso", [(.42 * math.sin(k), .06 + .42 * math.cos(k), z) for k in a], .05, shell, 7, flat=.6)
        cups = [((s * .37, -.2, z), "UpperTorso") for s in (1, -1)]
    else:
        top = cz + c.h[4] + .07
        a = np.linspace(0, math.pi, 15)
        c.tube("Head", [((rx + .1) * math.cos(k), .02, z + (top - z) * math.sin(k) ** .8) for k in a], .055, shell, 7, flat=1.5, up=(0, 1, 0))
        cups = [((s * (rx + .08), .0, z), "Head") for s in (1, -1)]
    for (p, part) in cups:
        s = 1 if p[0] > 0 else -1
        r = (.17, .1, .17) if neck else (.1, .2, .23)
        c.ball(part, p, r, shell, 14, 8, n=2.6)
        q = np.array(p) + ((0, .07, 0) if neck else (-s * .06, 0, 0))
        c.ball(part, q, np.array(r) * (.86, .9, .86), plain(pad, .1, .06), 12, 7)
        ring = np.array(p) + ((0, -.09, 0) if neck else (s * .09, 0, 0))
        c.ball(part, ring, np.array(r) * ((.55, .25, .55) if neck else (.25, .55, .55)), metal("#dfe3ea"), 12, 6)
    c.on("body")


def cap(c, z, color, brim, logo=None, back=False, seed=0, piece="hat"):
    """Curved-brim baseball cap with panel seams, eyelets and a button."""
    c.on(piece)
    s = 1 if back else -1
    cz, rx, rf, rb, rz, *_ = c.h
    a = ring_angles(26)
    top = cz + rz + .06
    P = [c.head_ring(min(z, cz + rz * .3), a, .02) * (1, 1, 0) + (0, .01, z + .01)]
    for t in np.linspace(0, 1, 9):
        k = max(.03, (1 - t ** 2.5)) ** .5
        ring = c.head_ring(min(z, cz + rz * .3), a, .07)
        P.append(ring * (k, k, 0) + (0, .01, z + (top - z) * t))

    def paint(q):
        h = (q.noise(.3, .3, seed) - .5) * .012
        col = weave(q, color, .04, seed)
        for i in range(6):
            x = (i / 6 - .5) * q.W
            h = seam(q, h, x, 0, x, q.L)
            col, h = stitch(q, col, h, x + .03, .06, x + .03, q.L * .9, rgb(color) * .7 + .06)
            d = np.hypot(q.dx(x + q.W / 12), q.Y - q.L * .55) - .02
            col = over(col, "#17151c", q.aa(d))
        if logo is not None:
            im, al = q.stamp(logo, q.W / 2 * back, q.L * .32, .5)
            col, h = over(col, im, al), h + al * .012
        return col, h
    c.surf("Head", P, paint, kind="solid", bump=.8)
    rows = []
    y0 = (rb if back else rf)
    for t in (0, .2, .45, .7, .88, 1):
        w = rx * (1.0 - .62 * t ** 3)
        n = 15
        u = np.linspace(-1, 1, n)
        yy = lambda k: s * (y0 * (1 - .32 * k * k) * .97 + t * (.52 - .16 * k * k))  # noqa: E731
        zz = z + .05 - .05 * t - .13 * u * u - .05 * t * t
        up = np.stack([u * w * 1.02, [yy(k) for k in u], zz + .018], 1)
        dn = np.stack([u * w * 1.02, [yy(k) for k in u], zz - .018], 1)
        rows.append(np.concatenate([up, dn[::-1]]) if back else np.concatenate([dn, up[::-1]]))

    def visor(q):
        col, h = weave(q, brim, .04), q.zero.copy()
        for k in range(5):
            y = q.L * (.3 + .15 * k)
            col, h = stitch(q, col, h, -q.W / 2, y, q.W / 2, y, rgb(brim) * .65 + .05)
        return col, h
    c.surf("Head", rows, visor, kind="solid", ao=True)
    c.ball("Head", (0, .01, top + .005), (.05, .05, .03), plain(brim), 8, 5)
    c.on("body")


def beanie(c, z, color, cuff, pom=None, seed=0, tall=.2, piece="hat"):
    c.on(piece)
    cz, rx, rf, rb, rz, *_ = c.h
    a = ring_angles(26)
    base = min(z, cz + rz * .3)
    prof = [(-.02, .02, 1), (0, .12, 1), (.09, .135, 1), (.2, .12, 1), (.22, .07, 1)]
    P = [c.head_ring(base, a, o) * (1, 1, 0) + (0, .01, z + d) for d, o, _ in prof]
    top = cz + rz + tall
    for t in np.linspace(.12, 1, 9):
        k = max(.02, 1 - t ** 2.6) ** .5
        P.append(c.head_ring(base, a, .085) * (k, k, 0) + (0, .01 + .12 * t * t, z + .22 + (top - z - .22) * t))

    def paint(q):
        rib = np.abs(np.sin(q.u * math.pi * round(q.W / .075))) ** .7
        h = rib * .02 + (q.noise(.25, .25, seed, 2) - .5) * .03
        col = weave(q, color, .06, seed) * (.78 + .26 * rib[..., None])
        m = (q.Y < .36) * 1.0
        col = over(col, weave(q, cuff, .06, seed + 1) * (.78 + .26 * rib[..., None]), m)
        return col, h
    c.surf("Head", P, paint, kind="solid", bump=.8)
    if pom:
        f = fur(pom, "#ffffff", rgb(pom) * .55, 2, ln=.1)
        p = np.array((0, .14, top + .1))
        c.ball("Head", p, .16, f, 12, 8, bump=1)
        r = np.random.default_rng(3)
        d = unit(r.normal(0, 1, (34, 3)))
        c.fringe(p + d * .14, d, lambda q: (over(q.flat(rgb(pom) * .75), "#ffffff", ss(.2, 1, q.v) * .7), q.zero), .07, .035, "pomtip", "Head")
    c.on("body")
