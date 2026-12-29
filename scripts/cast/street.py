"""Streetwear originals. Each function takes dressed=True for the full look, False for the plain body."""
import math

import numpy as np
from fabric import *  # noqa: F403
from figure import Figure
from kit import over, rgb, ss
from wardrobe import *  # noqa: F403


def donut_art():
    im, d = art()
    r = 330
    d.ellipse((20, 20, 680, 680), fill="#d99343")
    pts = [(350 + (292 + 18 * math.sin(a * 7)) * math.cos(a), 350 + (292 + 18 * math.sin(a * 7)) * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 120)]
    d.polygon(pts, fill="#ff6fb5")
    d.ellipse((230, 230, 470, 470), fill="#d99343")
    d.ellipse((250, 250, 450, 450), fill="#7a3f1c")
    rng = np.random.default_rng(2)
    for i in range(46):
        a, q = i * 2.4, rng.uniform(150, 265)
        x, y, t = 350 + q * math.cos(a), 350 + q * math.sin(a), rng.uniform(0, 3.1)
        d.line((x, y, x + 34 * math.cos(t), y + 34 * math.sin(t)), fill=["#fff6c9", "#53d8ff", "#ffe14a", "#8d5bff"][i % 4], width=13)
    d.arc((90, 90, 610, 610), 200, 260, fill="#ffffff", width=20)
    return im


def big_benny(dressed):
    tone, blush = "#f0b58e", "#e0705c"
    c = Figure("big-benny", dressed, tone, blush, 200)
    keys = [(-.55, .92, .8, .82, 2.5), (-.3, 1.12, 1.02, .96, 2.4), (.05, 1.4, 1.52, 1.06, 2.2), (.42, 1.52, 1.76, 1.08, 2.1),
            (.85, 1.42, 1.58, 1.04, 2.1), (1.3, 1.14, 1.08, .92, 2.3), (1.62, .86, .74, .74, 2.4), (1.86, .5, .5, .54, 2.1)]
    c.set_torso(keys, .5, 1.86, .28)
    c.set_limb("Arm", (1.06, 0, 1.4), .66, .56, 1.12, .2)
    c.set_limb("Leg", (.56, 0, -.35), .05, .46, .95, .15)
    ak = [(-.22, .12, .12), (-.1, .25, .26), (.15, .35, .36), (.56, .31, .31), (.9, .25, .25), (1.12, .19, .2), (1.24, .18, .19)]
    lk = [(-.3, .46, .48), (.0, .52, .54), (.45, .4, .42), (.8, .3, .31), (1.15, .26, .27)]

    def draw(f):
        f.glow(.4, -.17, .2, .13, "#ff6f61", .55)
        f.glow(-.4, -.17, .2, .13, "#ff6f61", .55)
        jaw = ss(-.12, -.3, f.z + .06 * np.cos(f.x * 5)) * (1 - ss(.0, .06, .3 - np.hypot(f.x * .9, f.z + .32)) * .0)
        f.ink("#8a5a48", jaw * (.16 + .4 * (f.c.noise(.012, .012, 5) > .62)))
        f.eye(1, .235, .14, .19, .215, "#4fae4a", (.03, .02), .2, .04, .12, .46, .022, tone)
        f.eye(-1, .235, .12, .17, .18, "#4fae4a", (-.05, .05), .36, .1, -.1, .5, .022, tone)
        f.stroke([(.08, .39), (.25, .47), (.43, .4)], [.03, .042, .012], "#4a2a18", .035)
        f.stroke([(-.08, .33), (-.24, .36), (-.43, .29)], [.034, .04, .012], "#4a2a18", .035)
        f.mouth(.02, -.27, .52, .03, -.24, .3, .6, .035, gap=.05, gold=1)
        for s in (-1, 1):
            f.glow(s * .2, .0, .1, .05, "#b06a78", .35)

    def shape(P):  # jowls and a heavy chin
        z = (P[..., 2] - 2.42) / .72
        k = np.exp(-((z + .55) / .32) ** 2)
        P[..., 0] *= 1 + .16 * k
        P[..., 1] *= 1 + .1 * k
        return P
    c.head(2.42, .66, .62, .6, .72, draw, 2.5, 2.6, 1.12, shape=shape)
    c.ears(2.4, .19)
    c.nose(2.38, (.15, .13, .12), droop=.0)
    c.tube("Head", [(.62 * math.sin(a), .08 - .6 * math.cos(a), 1.84 + .06 * math.cos(a)) for a in np.linspace(-1.9, 1.9, 15)],
           [.06, .11, .14, .16, .17, .18, .185, .19, .185, .18, .17, .16, .14, .11, .06], skin(tone, blush), 9)

    def belly(q, col, h):
        z = q.P[..., 2]
        x = q.P[..., 0]
        fr = ss(.2, .6, -q.N[..., 1])
        d = np.hypot(x / 1.1, (z - .36)) - .05
        h = h - .06 * ss(.03, -.03, d) * fr + .02 * np.exp(-((d - .035) / .03) ** 2) * fr
        col = over(col, rgb(blush) * .55, ss(.025, -.03, d) * fr * .9)
        r = np.random.default_rng(4)
        for i in range(26):  # a proud treasure trail
            x0, z0 = r.normal(0, .06), r.uniform(.42, .95) if i % 3 else r.uniform(.02, .3)
            a, b = x - x0 - .25 * (z - z0) * r.choice([-1, 1]), z - z0
            col = over(col, "#6b4028", np.clip(.5 - (np.maximum(np.abs(a) - .004, np.abs(b) - .035)) * q.dens, 0, 1) * fr * .8)
        for zz, k in ((.08, 1), (.7, .6)):
            h = h - .03 * k * np.exp(-((z - zz - .05 * np.cos(x * 2)) / .03) ** 2) * fr
        return over(col, blush, np.exp(-((x / .5) ** 2 + ((z - .4) / .35) ** 2)) * fr * .22), h

    if not dressed:
        c.nude(1.9, ak, 1.24, lk, 1.15, (.62, -1.62, .98, .56, .42), hand=.23, torso_fn=belly)
        return c

    c.torso(.04, .86, 0, skin(tone, blush, belly), 9, 30, rim=(False, False))
    c.limb("Arm", .8, 1.24, ak, skin(tone, blush), rings=5, rim=(False, False))
    c.hands(.23)
    wash = "#a9c6e2"
    bag = [(-.2, .5, .54), (.0, .54, .6), (.3, .56, .62), (.6, .52, .57), (.95, .5, .54), (1.14, .5, .56, -.02)]
    c.trousers(-.02, bag, 1.14, jeans_hip("#4a6f9f", wash, "#d9a24a", "#3a2418", seed=3),
               jeans_leg("#4a6f9f", wash, "#d9a24a", .6, rips=1, seed=5), tilt=.1)
    c.on("boxers")
    c.torso(-.06, .1, .01, boxers("#fff4f6", "#f0486e", "BENNY", "#f0486e"), 5, 30, tilt=.1, rim=(False, True))
    c.on("top")
    slogan = words(["SNACK", "BOSS"], "#ff5fae", "#fff3cf", arch=.08)
    back = words(["FEED ME", "PIZZA"], "#ff5fae", "#fff3cf")
    c.torso(.72, 1.86, .06, cloth("#2c2b33", "#24232a", seed=8, folds=1.35, rib=.13, graphics=[(slogan, 0, .36, 1.1), (back, "back", .38, 1.15)]),
            14, 30, flare=lambda t: .05 * math.exp(-(t / .12) ** 2))
    c.limb("Arm", -.22, .86, ak, sleeve("#2c2b33", "#24232a", seed=9, folds=1.4, elbow=.5), off=.07, rings=13, segs=18, bump=1.3)
    hood_down(c, 1.8, .6, "#2c2b33", seed=4)
    drawstrings(c, 1.66, .17, .42, "#fff3cf")
    c.sneakers(.63, -1.72, 1.24, .74, .66, dict(sole="#fbf3e2", upper="#fdfaf3", toe="#fdfaf3", panel="#e2323e", stripe="#e2323e", lace="#fdfaf3",
                                              tongue="#e2323e", tread="#c98a4a"))
    low = c.chain(1.84, .5, .2, .045)
    c.medal(low + (0, 0, -.13), .16, donut_art())
    fuzzy_bucket(c, 3.16, "#ff8cc6", "#ffd3ea", "#c2407f")
    pizza(c, -1)
    return c



def noodle_nate(dressed):
    tone, blush = "#8a5638", "#6e3226"
    c = Figure("noodle-nate", dressed, tone, blush, 235)
    keys = [(-.4, .4, .28, .3, 2.6), (-.1, .42, .3, .32, 2.6), (.4, .4, .28, .3, 2.6), (.85, .48, .32, .33, 2.7), (1.2, .54, .32, .34, 2.7),
            (1.42, .42, .27, .3, 2.4), (1.56, .2, .19, .21, 2)]
    c.set_torso(keys, .42, 1.56, .16)
    c.set_limb("Arm", (.52, 0, 1.24), .22, .72, 1.36, .14)
    c.set_limb("Leg", (.23, 0, -.2), .04, .9, 1.78, .14)
    ak = [(-.15, .08, .09), (0, .16, .17), (.2, .16, .17), (.72, .125, .13), (1.36, .095, .1), (1.5, .095, .1)]
    lk = [(-.2, .2, .22), (.2, .2, .22), (.9, .14, .15), (1.78, .1, .11), (1.95, .1, .11)]

    def draw(f):
        f.eye(1, .19, .02, .135, .125, "#e8a53a", (.0, -.015), .4, .05, -.12, .46, .02, tone)
        f.eye(-1, .19, .02, .135, .125, "#e8a53a", (.0, -.015), .4, .05, -.12, .46, .02, tone)
        f.stroke([(.06, .15), (.2, .21), (.35, .17)], [.02, .028, .006], "#17100f", .02)
        f.stroke([(-.06, .17), (-.2, .25), (-.35, .2)], [.02, .028, .006], "#17100f", .02)
        f.ink(rgb(tone) * .55, f.aa(np.abs(f.x + .27) - .012) * (f.z > .15) * (f.z < .27))  # brow slit
        f.stroke([(-.03, -.13), (.0, -.155), (.045, -.13)], [.006, .014, .006], rgb(tone) * .5)
        f.stroke([(-.13, -.3), (.02, -.325), (.17, -.26)], [.006, .016, .005], "#2a1210")
        f.stroke([(-.06, -.385), (.02, -.395), (.09, -.375)], [.003, .012, .003], rgb(tone) * .62)
        for s in (-1, 1):
            f.glow(s * .3, -.14, .11, .06, "#b8452f", .4)
    c.head(2.2, .5, .47, .48, .58, draw, 2.6, 2.7, .92, neck=(1.4, .17))
    c.ears(2.18, .15)
    if not dressed:
        c.nude(1.6, ak, 1.5, lk, 1.95, (.31, -2.3, .92, .4, .36), hand=.17)
        return c
    c.hands(.17)
    c.on("shirt")
    logo = words(["NOODLE", "CLUB"], "#ff5a1f", "#1b1a22")
    c.torso(-.12, 1.52, .07, cloth("#f1eee6", folds=.8, seed=2, rib=0, top_rib=.07, graphics=[(logo, 0, .55, .62)]), 13, 26)
    bag = [(-.2, .26, .29), (.1, .29, .33), (.8, .29, .32), (1.4, .31, .35), (1.8, .34, .4, -.02), (1.92, .33, .39, -.02)]
    c.trousers(.1, bag, 1.92, jeans_hip("#23242c", "#5b5e6c", "#c9ccd6", "#111016", seed=6),
               jeans_leg("#23242c", "#5b5e6c", "#c9ccd6", .46, cargo=True, seed=7, stack=1.2), rings=22, segs=18)
    c.sneakers(.31, -2.4, 1.16, .56, .56, dict(sole="#ffffff", upper="#f4f4f0", toe="#f4f4f0", panel="#a6f032", stripe="#17161c", lace="#17161c",
                                              tongue="#a6f032", tread="#17161c"))
    c.on("jacket")
    coat = puffer("#ff6a1c", .24, 3, .55, trim=("#1b1a22", .09), zipper=[-.045], tall=.075)
    c.coat(-.02, 1.42, .16, coat, 25, 23, gap=lambda t: .5 + .25 * t, thick=.1, flare=lambda t: .04 * math.sin(t * math.pi), bump=1)
    c.limb("Arm", -.15, 1.34, ak, puffer("#ff6a1c", .23, 5, .55, trim=("#1b1a22", .08), tall=.07), off=.1, rings=25, segs=16, bump=1)
    n = 15
    a = np.linspace(-.5, math.pi + .5, n)
    lift_ = np.sin(np.clip(a, 0, math.pi))
    pts = np.stack([.42 * np.cos(a), .1 + .4 * np.sin(a), 1.44 + .24 * lift_], 1)
    c.tube("UpperTorso", pts, .1 + .12 * lift_, puffer("#ff6a1c", .3, 8, .5), 9, bump=1)
    ridge = pts + np.stack([.04 * np.cos(a), .1 * lift_, .08 + .13 * lift_], 1)
    c.tube("UpperTorso", ridge, .07 + .03 * lift_, fur("#c79a63", "#f3dcae", "#5a3a20", 4, ln=.1), 8, bump=1)
    big = np.linspace(0, 1, 64)
    line = np.stack([np.interp(big, np.linspace(0, 1, n), ridge[:, k]) for k in range(3)], 1)
    r = np.random.default_rng(1)
    c.fringe(line, np.stack([np.cos(np.interp(big, np.linspace(0, 1, n), a)), np.sin(np.interp(big, np.linspace(0, 1, n), a)), r.uniform(-.2, 1.6, 64)], 1),
             lambda q: (over(over(q.flat("#7a5230"), "#c79a63", ss(0, .4, q.v)), "#f3dcae", ss(.4, 1, q.v)), q.zero), .17, .045, "furtip")
    messy_hair(c, "#2a2030", "#7a5a86", "#0e0a12", 58, .5, .13, 5)
    headphones(c, 2.2, "#f4f4f0", "#a6f032")
    return c


def luna_pop(dressed):
    tone, blush = "#ffd9c2", "#ff7f93"
    c = Figure("luna-pop", dressed, tone, blush, 240)
    keys = [(-.45, .46, .34, .4, 2.4), (-.15, .5, .36, .42, 2.4), (.25, .36, .28, .29, 2.3), (.7, .44, .35, .31, 2.4), (.95, .46, .32, .32, 2.5),
            (1.14, .34, .24, .27, 2.3), (1.26, .16, .16, .17, 2)]
    c.set_torso(keys, .25, 1.26, .15)
    c.set_limb("Arm", (.44, 0, 1.0), .32, .5, .95, .13)
    c.set_limb("Leg", (.25, 0, -.25), .03, .62, 1.22, .13)
    ak = [(-.14, .06, .07), (0, .125, .13), (.5, .1, .105), (.95, .08, .085), (1.08, .08, .085)]
    lk = [(-.2, .22, .25), (.1, .23, .27), (.62, .15, .16), (1.22, .11, .12), (1.4, .11, .12)]

    def draw(f):
        for s in (1, -1):
            f.eye(s, .245, -.06, .165, .215, "#8f5bff", (0, .005), .1, .0, -.06, .42, .026, tone, .09)
            for k in range(3):
                f.stroke_poly([(s * (.36 + .025 * k), .05 - .05 * k), (s * (.45 + .02 * k), .09 - .055 * k)], [.012, .002])
            f.glow(s * .37, -.27, .12, .07, "#ff5f7f", .6)
            for k in range(3):
                f.ink("#ff8fa3", f.aa(np.hypot(f.x - s * (.3 + .06 * k), f.z + .25 + .02 * (k % 2)) - .009) * .8)
            f.stroke([(s * .1, .26), (s * .25, .31), (s * .4, .26)], [.012, .016, .004], "#a45a86")
            f.ink("#ffffff", f.aa(f.ell(s * .42, -.2, .02, .02)) * .9)
        f.stroke([(-.02, -.21), (0, -.222), (.02, -.21)], [.004, .009, .004], rgb(blush) * .8)
        f.mouth(0, -.315, .19, .012, -.1, .22, .7, 0, lip="#f7a0ab")
    c.head(1.95, .62, .58, .58, .66, draw, 2.35, 2.4, .95, neck=(1.12, .14))
    c.ears(1.86, .13)
    if not dressed:
        c.nude(1.3, ak, 1.08, lk, 1.4, (.28, -1.72, .72, .34, .3), hand=.15, unitard=True)
        return c
    c.torso(-.2, .5, 0, skin(tone, blush), 7, 24, rim=(False, False))
    c.limb("Leg", 0, 1.3, lk, skin(tone, blush), rings=10, segs=14, rim=(False, False))
    c.hands(.15)
    c.on("top")
    heart = words(["pop!"], "#ffffff", "#ff4f9a", w=600)
    c.torso(.42, 1.24, .07, cloth("#ff9ccb", "#ffffff", folds=1.1, seed=4, rib=.09, top_rib=.06, graphics=[(heart, 0, .55, .5)]), 11, 26,
            flare=lambda t: .06 * (1 - t))
    c.limb("Arm", -.14, .98, [(-.14, .08, .09), (.05, .19, .2), (.6, .2, .21), (.85, .23, .24), (.98, .1, .11)],
           sleeve("#ffffff", "#ff9ccb", 5, 1.2, .1), off=.03, rings=14, segs=16)
    c.on("bottom")
    flare_ = [(-.62, .74, .7, .72, 2.1), (-.4, .66, .58, .62, 2.1), (-.1, .54, .42, .46, 2.3), (.2, .42, .33, .35, 2.3)]

    def pleats(q):
        k = q.X / q.C * 26
        t = (k % 1)
        h = ss(0, .8, t) * .05 * ss(1.0, .5, q.v) - (t > .93) * .01
        col = weave(q, "#6b5bd6", .04)
        for (per, w, color) in ((.24, .07, "#ff9ccb"), (.24, .012, "#ffffff")):
            for g in (((q.Y + .06) % per) - per / 2, ((k / 26 * q.W + .06) % per) - per / 2):
                col = over(col, color, q.aa(np.abs(g) - w / 2) * .5)
        m = q.aa(q.L - .1 - q.Y)
        col = over(col, "#352a80", m)
        return col * (1 - .35 * ((t > .9) | (t < .04)))[..., None], h * (1 - m)
    c.torso(-.62, .2, .02, pleats, 9, 52, keys=flare_, rim=(True, True))
    c.on("socks")
    c.limb("Leg", .78, 1.36, [(.78, .2, .21), (.95, .24, .25), (1.2, .27, .28), (1.36, .2, .22, -.02)], knit("#ffffff", 3), off=0, rings=10, segs=18, rim=(True, True))
    c.sneakers(.29, -1.78, .98, .54, .56, dict(sole="#ffffff", upper="#ffffff", toe="#ffffff", panel="#ff9ccb", stripe="#8f5bff", lace="#ffffff",
                                             tongue="#c8b6ff", tread="#ff9ccb"))
    long_hair(c, "#ff86c8", "#ffe0f2", "#a83a86", 1.35, .16, 3)
    glasses(c)
    return c


def glasses(c):
    c.glasses(2.42, .24, .19, .13, .028, "#ffffff", "#ff7ad1", 2.2, "shades", .16, "#8f5bff")


GENRE = "Streetwear"
CAST = {"big-benny": big_benny, "noodle-nate": noodle_nate, "luna-pop": luna_pop}
