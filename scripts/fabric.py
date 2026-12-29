"""Painters: each returns fn(ctx) -> (color, height in studs)."""
import math
from pathlib import Path

import numpy as np
from kit import over, rgb, ss, unit
from PIL import Image, ImageDraw, ImageFont

FONTS = ["/usr/share/fonts/google-noto-vf/NotoSans[wght].ttf", "/run/host/fonts/google-noto-vf/NotoSans[wght].ttf"]


# -------------------------------------------------------------------- artwork
def font(px, weight=900):
    for f in FONTS:
        if Path(f).exists():
            t = ImageFont.truetype(f, px)
            t.set_variation_by_axes([weight] + [100] * (len(t.get_variation_axes()) - 1))
            return t
    raise FileNotFoundError("Noto Sans variable font: " + FONTS[0])


def words(lines, ink, outline=None, w=900, arch=0.0, gap=.98):
    """Heavy slogan art, each line stretched to the same width like a real screen print."""
    rows = []
    for s in lines:
        f = font(220)
        b = f.getbbox(s, stroke_width=14 if outline else 0)
        im = Image.new("RGBA", (b[2] - b[0] + 8, b[3] - b[1] + 8), (0, 0, 0, 0))
        ImageDraw.Draw(im).text((4 - b[0], 4 - b[1]), s, font=f, fill=ink, stroke_width=14 if outline else 0, stroke_fill=outline)
        k = min(w / im.width, 1.9)
        rows.append(im.resize((int(im.width * k), int(min(im.height * k, w * .5))), Image.LANCZOS))
    H = int(sum(r.height * gap + 14 for r in rows)) + int(abs(arch) * w) + 10
    out = Image.new("RGBA", (w, H), (0, 0, 0, 0))
    y = 0
    for r in rows:
        out.alpha_composite(r, ((w - r.width) // 2, y))
        y += int(r.height * gap + 14)
    if arch:
        a = np.asarray(out)
        b = np.zeros_like(a)
        for x in range(w):
            d = int(arch * w * ((x / w - .5) * 2) ** 2)
            b[d:, x] = a[:H - d, x]
        out = Image.fromarray(b)
    return out


def art(size=700):
    im = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    return im, ImageDraw.Draw(im)


# -------------------------------------------------------------------- cloth structure
def drape(c, n, ang, ln, w, amp, y0=0.0, y1=1.0, x=None, jitter=.45, bend=.05, seed=0):
    """Scatter folds over a band of the surface (y0..y1 as fractions)."""
    r = np.random.default_rng(seed + 11)
    h = np.zeros_like(c.X)
    for i in range(n):
        px = r.uniform(-c.W / 2, c.W / 2) if x is None else r.normal(x[0], x[1])
        h += c.fold(px, r.uniform(y0, y1) * c.L, ang * r.choice([-1, 1]) + r.normal(0, jitter), ln * r.uniform(.6, 1.35),
                    w * r.uniform(.7, 1.3), amp * r.uniform(.5, 1.2), r.normal(0, bend))
    return h


def stacks(c, y, spread, amp, n=7, w=.05, seed=0):
    """Bunched rings of cloth, as where a long hem lands on a shoe or cuff."""
    r = np.random.default_rng(seed + 23)
    h = np.zeros_like(c.X)
    for i in range(n * 3):
        yy = y + r.normal(0, spread)
        h += c.fold(r.uniform(-c.W / 2, c.W / 2), yy, r.normal(0, .16), c.W * r.uniform(.28, .6), w * r.uniform(.7, 1.4),
                    amp * r.uniform(.5, 1.15), r.normal(0, .06))
    return h


def stitch(c, col, h, x0, y0, x1, y1, color, double=False, w=.011):
    for off in ((-.022, .022) if double else (0,)):
        nx, ny = (y1 - y0), -(x1 - x0)
        n = math.hypot(nx, ny)
        d, t = c.seg(x0 + nx / n * off, y0 + ny / n * off, x1 + nx / n * off, y1 + ny / n * off)
        m = c.aa(d - w * .6) * ((t % .052) < .036)
        col = over(col, color, m * .95)
        h = h + m * .004 - np.exp(-(d / .016) ** 2) * .004
    return col, h


def seam(c, h, x0, y0, x1, y1, depth=.012, w=.014):
    d, _ = c.seg(x0, y0, x1, y1)
    return h - np.exp(-(d / w) ** 2) * depth + np.exp(-((d - w * 2.2) / (w * 1.4)) ** 2) * depth * .45


def panel(c, h, d, lift=.018, soft=.012):
    """Raise everything inside the signed distance d, with a rounded lip."""
    return h + lift * ss(soft, -soft, d)


# -------------------------------------------------------------------- fabrics
def weave(c, base, amount=.035, seed=0):
    col = c.flat(base)
    t = c.grain(amount, seed) + (c.noise(.05, .05, seed + 3) - .5) * amount * 1.3 + (c.noise(.5, .5, seed + 9, 2) - .5) * amount * 2
    return col * (1 + t[..., None])


def denim(c, base, wash, h, fade=1.0, seed=0):
    """Twill, slub, and wear that follows the raised folds, thighs and knees."""
    d = c.dens
    twill = np.sin((c.X * .8 + c.Y) * d * 2 * math.pi / 4.6)
    slub = c.noise(.012, .35, seed + 1) - .5
    worn = np.clip((h - h.mean()) / (h.std() * 2.2 + 1e-6), -1, 1) * .28 + (c.noise(.35, .5, seed + 4, 3) - .5) * .7
    worn = np.clip(worn + fade, 0, 1)
    col = rgb(base) * (1 - worn[..., None]) + rgb(wash) * worn[..., None]
    return col * (1 + (.055 * twill + .13 * slub + c.grain(.045, seed))[..., None])


def jeans_leg(base, wash, thread="#c98a3c", knee=.42, rips=0, patch=None, cargo=False, seed=0, stack=1.0, tag=None):
    def paint(c):
        o = c.side  # outward is +x on the left leg
        L, W = c.L, c.W
        h = drape(c, 16, .5, .5, .06, .022, .0, .35, seed=seed) + drape(c, 14, .3, .45, .05, .024, knee - .1, knee + .14, seed=seed + 1)
        h += drape(c, 18, 1.1, .8, .07, .02, .3, .85, jitter=.3, seed=seed + 2)
        h += stacks(c, L * .84, L * .075, .042 * stack, 6, .055, seed)
        worn = np.exp(-((c.X - 0) / (W * .17)) ** 2) * (np.exp(-((c.Y / L - .2) / .17) ** 2) * .55 + np.exp(-((c.Y / L - knee) / .1) ** 2) * .5)
        col = denim(c, base, wash, h, .12 + worn, seed)
        for k in range(5):  # whiskers
            d, t = c.seg(-o * W * .2, L * (.05 + .035 * k), o * W * .1, L * (.0 + .055 * k))
            col = over(col, wash, np.exp(-(d / .018) ** 2) * .4)
        for x in (o * W * .25, -o * W * .25):
            h = seam(c, h, x, 0, x, L)
            col, h = stitch(c, col, h, x + .035 * o, 0, x + .035 * o, L, thread)
        if cargo:
            d = c.box(o * W * .25, L * .43, W * .27, L * .24, .03)
            h = panel(c, h, d, .035)
            flap = c.box(o * W * .25, L * .33, W * .3, L * .08, .02)
            h = panel(c, h, flap, .03)
            col = col * (1 - (.2 * np.exp(-(np.minimum(np.abs(d), np.abs(flap)) / .012) ** 2))[..., None])
            for q in (d, flap):
                m = c.aa(np.abs(q + .03) - .006) * (((c.X + c.Y) % .05) < .034)
                col = over(col, thread, m * .9)
            col, h = snap(c, col, h, o * W * .25, L * .345)
        for k in range(rips):
            y = L * (knee - .06 + .1 * k)
            d = c.box(o * .03 * (-1) ** k, y, W * (.24 - .03 * k), .11, .05) + (c.noise(.05, .02, seed + 60 + k) - .5) * .06
            m = c.aa(d)
            threads = (c.noise(.2, .012, seed + 70 + k) > .5) * 1.0
            hole = over(c.flat("#2a2430"), wash, threads * .9)
            col = over(col, hole, m)
            col = over(col, wash, np.exp(-(d / .015) ** 2) * .8)
            h = h * (1 - m) + (threads * .012 - .03) * m
        if patch:
            col, h = patch(c, col, h)
        d = np.abs(c.Y - L + .07)
        h = h - np.exp(-(d / .012) ** 2) * .012
        m = c.aa(d - .02 - .006) * c.aa(.02 - d - .006) * ((c.X % .05) < .034)
        col = over(col, thread, m)
        return col, h
    return paint


def snap(c, col, h, x, y, r=.028, metal="#c9ccd4"):
    d = np.hypot(c.dx(x), c.Y - y) - r
    m = c.aa(d)
    col = over(col, rgb(metal) * .55, c.aa(d - .008))
    col = over(col, metal, m)
    col = over(col, "#ffffff", c.aa(np.hypot(c.dx(x) + r * .3, c.Y - y - r * .3) - r * .3) * .8)
    return col, h + m * .02


def jeans_hip(base, wash, thread="#c98a3c", belt=None, seed=0, fly=True, y_top=None):
    """Runs from crotch up to the waistband."""
    def paint(c):
        L, W = c.L, c.W
        h = drape(c, 18, .35, .5, .05, .02, .0, .75, seed=seed)
        for s in (-1, 1):
            for k in range(4):
                h += c.fold(s * W * .1, L * (.12 + .1 * k), s * .55, .42, .045, .022, .03)
        col = denim(c, base, wash, h, .16 + .3 * np.exp(-((np.abs(c.X) - W * .13) / (W * .07)) ** 2) * (c.Y < L * .7), seed)
        band = .15
        top = L - band
        if fly:
            h = seam(c, h, 0, 0, 0, top)
            col, h = stitch(c, col, h, .11, top, .11, L * .42, thread, True)
            col, h = stitch(c, col, h, .11, L * .42, 0, L * .28, thread, True)
        h = seam(c, h, W / 2, 0, W / 2, top)
        for s in (-1, 1):
            h = seam(c, h, s * W * .25, 0, s * W * .25, top)
            col, h = stitch(c, col, h, s * W * .25 + .03, 0, s * W * .25 + .03, top, thread)
            e = np.hypot((c.dx(s * W * .235)) / (W * .115), (c.Y - top) / (L * .27)) - 1  # curved front pocket
            m = c.aa(e * .2)
            h = h - m * .01
            col = over(col, rgb(base) * .7, m * .45)
            for q in (.02, .05):
                ln = c.aa(np.abs(e * W * .115 - q) - .006) * (c.Y < top) * (((c.X * 1.3 + c.Y) % .05) < .034)
                col = over(col, thread, ln)
            d = c.box(s * W * .375, L * .47, W * .15, L * .38, .03)  # back pocket
            h = panel(c, h, d, .014)
            col = over(col, wash, np.exp(-(np.abs(d) / .02) ** 2) * .3)
            m = c.aa(np.abs(d + .025) - .006) * (((c.X + c.Y) % .05) < .034)
            col = over(col, thread, m)
        d = c.Y - top
        h = h + ss(-.01, .01, d) * .02
        col, h = stitch(c, col, h, -W / 2, top + .022, W / 2, top + .022, thread)
        col, h = stitch(c, col, h, -W / 2, L - .03, W / 2, L - .03, thread)
        for x in (-.36, -.13, .13, .36, .5):
            d = c.box(x * W, L - band / 2, .06, band * 1.15, .01)
            h = panel(c, h, d, .02)
            col = col * (1 - .25 * np.exp(-(np.abs(d) / .01) ** 2))[..., None]
        if belt:
            d = np.abs(c.Y - (L - band / 2)) - .055
            m = c.aa(d)
            col = over(col, rgb(belt) * (1 + c.grain(.05)[..., None]), m)
            h = h + m * .02
            for s in (-1, 1):
                col, h = stitch(c, col, h, -W / 2, L - band / 2 + s * .04, W / 2, L - band / 2 + s * .04, rgb(belt) * 1.7 + .08)
            b = c.box(0, L - band / 2, .24, .17, .03)
            ring = c.aa(np.abs(b + .02) - .02)
            col = over(col, metal_ramp(c, "#d4d8e2"), ring)
            col = over(col, metal_ramp(c, "#d4d8e2"), c.aa(c.box(.03, L - band / 2, .14, .022, .01)))
            h = h + ring * .03
        else:
            col, h = snap(c, col, h, 0, L - band / 2, .042)
        return col, h
    return paint


def cloth(base, hem=None, text=None, back=None, folds=1.0, seed=0, stripes=None, pocket=None, zipper=None, extra=None,
          rib=.13, top_rib=.0, gather=1.0, graphics=()):
    """Sweatshirt or tee torso. graphics: (image, x, y fraction, width) with x = 'back' for the back."""
    hem = hem or base

    def paint(c):
        L, W = c.L, c.W
        h = stacks(c, L * .13 + rib, L * .055, .03 * folds * gather, 6, .06, seed)
        for s in (-1, 1):  # pulls from the armpits, and long vertical drape
            for k in range(5):
                h += c.fold(s * W * .2, L * (.78 - .09 * k), s * (.9 - .12 * k), .55, .055, .026 * folds, .05 * s)
                h += c.fold(W / 2 + s * W * .18, L * (.8 - .1 * k), -s * (.8 - .1 * k), .5, .055, .024 * folds, -.04 * s)
        h += drape(c, 16, 1.25, .75, .08, .02 * folds, .2, .75, jitter=.25, seed=seed + 5)
        col = weave(c, base, .03, seed)
        for g in graphics:
            q, a = c.stamp(g[0], W / 2 if g[1] == "back" else g[1], L * g[2], g[3])
            crack = 1 - .35 * (c.noise(.03, .03, seed + 40, 2) > .68)
            col = over(col, q, a * crack)
            h = h + a * .004
        if stripes:
            col = stripes(c, col)
        if pocket:
            y0, y1, w0, w1 = rib + .04, L * .44, W * .2, W * .13
            t = np.clip((c.Y - y0) / (y1 - y0), 0, 1)
            d = np.maximum(np.maximum(y0 - c.Y, c.Y - y1), np.abs(c.X) - (w0 + (w1 - w0) * ss(.25, 1, t)))
            h = panel(c, h, d, .03)
            col = col * (1 - .22 * np.exp(-(np.abs(d) / .014) ** 2))[..., None]
            m = c.aa(np.abs(d + .035) - .005) * (((c.X + c.Y) % .05) < .034)
            col = over(col, rgb(base) * 1.25, m)
        if zipper:
            col, h = zip_line(c, col, h, zipper)
        if extra:
            col, h = extra(c, col, h)
        for lo, hi, on in ((0, rib, rib), (L - top_rib, L, top_rib)):
            if on:
                m = ss(-.008, .008, c.Y - lo + (.02 if lo == 0 else 0)) * ss(-.008, .008, hi - c.Y + (.02 if lo else 0))
                r = np.sin(c.X * 2 * math.pi / .05)
                col = over(col, rgb(hem) * (1 + .08 * r[..., None]), m)
                h = h * (1 - m) + m * (.006 + .008 * r)
        return col, h
    return paint


def zip_line(c, col, h, metal="#d5d8df", x=0.0, w=.05):
    d = np.abs(c.dx(x))
    col = over(col, "#1b1a20", c.aa(d - w * .8))
    teeth = c.aa(d - w * .42) * ((c.Y % .04) < .024)
    col = over(col, metal, teeth)
    return col, h - np.exp(-(d / w) ** 2) * .012 + teeth * .02 + np.exp(-((d - w * 1.3) / (w * .5)) ** 2) * .015


def sleeve(base, cuff=None, seed=0, folds=1.0, rib=.14, elbow=.45, stripes=None, hem=False):
    cuff = cuff or base

    def paint(c):
        L, W = c.L, c.W
        h = drape(c, 14, .55, .45, .05, .028 * folds, max(elbow - .16, 0), elbow + .16, seed=seed)
        h += drape(c, 10, .9, .6, .06, .02 * folds, .05, .4, seed=seed + 1) + stacks(c, L - rib - .12, .09, .034 * folds, 5, .05, seed)
        col = weave(c, base, .03, seed)
        if stripes:
            col = stripes(c, col)
        if rib:
            m = ss(-.008, .008, c.Y - L + rib)
            r = np.sin(c.X * 2 * math.pi / .05)
            col = over(col, rgb(cuff) * (1 + .08 * r[..., None]), m)
            h = h * (1 - m) + m * (-.012 + .008 * r)
        elif hem:
            col, h = stitch(c, col, h, -W / 2, L - .06, W / 2, L - .06, rgb(base) * .72, True)
        return col, h
    return paint


def puffer(base, baffle, seed=0, gloss=.5, along=0.0, trim=None, zipper=None, extra=None, tall=.055, limit=None):
    """Down jacket: pillows between stitched channels, with pinch wrinkles running off every seam."""
    def paint(c):
        y = c.Y + along
        t = (y / baffle) % 1
        pil = np.clip(1 - np.abs(2 * t - 1) ** 2.6, 0, 1) ** .55
        h = pil * tall
        r = np.random.default_rng(seed + 31)
        for k in range(int(c.L / baffle) + 2):
            for _ in range(int(c.W / .16)):
                for s in (-1, 1):
                    h += c.fold(r.uniform(-c.W / 2, c.W / 2), k * baffle - along + s * baffle * .2, math.pi / 2 + r.normal(0, .3), baffle * .42,
                                .022, .013 * r.uniform(.4, 1.2))
        h += (c.noise(.18, .12, seed, 2) - .5) * .02
        c.gloss = gloss
        col = c.flat(base) * (1 + (c.noise(.4, .3, seed + 2) - .5)[..., None] * .08)
        d = np.abs(t - np.round(t)) * baffle
        col = col * (1 - .5 * np.exp(-(d / .012) ** 2))[..., None]
        m = c.aa(d - .005) * ((c.X % .045) < .03)
        col = over(col, rgb(base) * 1.6 + .04, m * .7)
        if trim:
            for lo in (c.Y < trim[1], c.Y > c.L - trim[1]):
                col = over(col, trim[0], lo * 1.0)
                h = np.where(lo, np.sin(c.X * 2 * math.pi / .05) * .008, h)
        if zipper:
            for x in zipper:
                col, h = zip_line(c, col, h, x=x)
        if extra:
            col, h = extra(c, col, h)
        return col, h
    return paint


def fur(base, tip, dark, seed=0, spots=None, ln=.16):
    """Layered strokes: long noise dragged along the hair direction."""
    def paint(c):
        warp = (c.noise(.35, .35, seed, 2) - .5) * .3
        a = np.zeros_like(c.X)
        for i, (sx, k) in enumerate(((.016, .55), (.03, .25), (.009, .3))):
            n = c.noise(sx, ln * (1 + i * .4), seed + i * 13)
            sh = (np.roll(n, 3 * (i + 1), 1) + n) / 2
            a += k * sh
        a = np.clip((a + warp * .5 - .32) * 1.75, 0, 1)
        clump = c.noise(.11, .15, seed + 77, 2)
        a = np.clip(a * .7 + clump * .4, 0, 1)
        c.shade = .55
        col = rgb(dark) * (1 - a[..., None]) + rgb(base) * a[..., None]
        col = over(col, tip, np.clip(a - .62, 0, 1) * 1.7)
        if spots is not None:
            col = spots(c, col)
        return col, a * .045
    return paint


def leopard(ink="#2b1710", mid="#a8662c", seed=0, size=.2):
    def spots(c, col):
        r = np.random.default_rng(seed + 3)
        nx, ny = max(3, int(c.W / size)), max(2, int(c.L / size))
        wob = (c.noise(.06, .06, seed + 9, 2) - .5) * .06
        for i in range(nx):
            for j in range(ny + 1):
                x = (i + (.5 if j % 2 else 0) + r.uniform(-.2, .2)) / nx * c.W - c.W / 2
                y = (j + r.uniform(-.2, .2)) / ny * c.L
                a, b = c.dx(x), c.Y - y
                d = np.hypot(a, b) - size * r.uniform(.2, .32) + wob
                if (d < .1).any():
                    an = np.arctan2(b, a) + r.uniform(0, 6)
                    col = over(col, mid, c.aa(d) * .75)
                    col = over(col, ink, c.aa(np.abs(d) - .022) * (np.sin(an * 3) > -.55))
        return col
    return spots


def knit(base, seed=0, rib=0.0, fold=0.0, gloss=0):
    def paint(c):
        f = .062
        col_ = c.X / f + (np.abs(((c.Y / f) % 1) - .5)) * .9
        v = np.abs(np.sin(col_ * math.pi)) ** .7
        w = np.abs(np.sin(c.Y / f * math.pi)) ** .5
        h = v * .016 + w * .006 + (c.noise(.3, .3, seed) - .5) * .01
        col = weave(c, base, .05, seed) * (.8 + .22 * v[..., None])
        return col, h
    return paint


def metal_ramp(c, base="#f3b52c"):
    """Painted reflections: sky, a hard horizon, bounce."""
    n = c.N[..., 2] * .8 - c.N[..., 0] * .3
    stops = [(-1, .35), (-.55, .75), (-.15, .42), (.05, .5), (.2, 1.25), (.5, 1.0), (.8, 1.5), (1, 1.25)]
    k = np.interp(n, [s[0] for s in stops], [s[1] for s in stops])[..., None]
    col = rgb(base) * k
    return np.clip(col + np.clip(k - 1.15, 0, 1) * .75, 0, 1)


def metal(base="#f3b52c"):
    def paint(c):
        c.shade = .6
        c.gloss = .35
        return metal_ramp(c, base), c.zero
    return paint


def plain(base, gloss=0.0, amount=.025, fn=None, seed=0):
    def paint(c):
        c.gloss = gloss
        col, h = weave(c, base, amount, seed), c.zero.copy()
        if fn:
            col, h = fn(c, col, h)
        return col, h
    return paint


def skin(base, blush="#d8705a", fn=None, seed=0, amount=.5):
    def paint(c):
        col = weave(c, base, .012, seed)
        patchy = np.clip(c.noise(.45, .45, seed + 4, 2) - .45, 0, 1)
        col = over(col, blush, patchy * amount * .5)
        h = c.zero.copy()
        if fn:
            col, h = fn(c, col, h)
        return col, h
    return paint


def strand(base, tip, dark):
    """Shared island for hair clumps: root (v=0) dark, bright band, fine streaks."""
    def paint(c):
        s = c.noise(.02, c.L * 1.4, 5) * .6 + c.noise(.045, c.L, 9) * .4
        band = np.exp(-((c.v - .42 - .1 * (s - .5)) / .1) ** 2)
        k = ss(.0, .35, c.v)
        col = rgb(dark) * (1 - k[..., None]) + rgb(base) * k[..., None]
        col = over(col, tip, ss(.55, 1.0, c.v) * .7)
        col = col * (.72 + .56 * s[..., None])
        col = over(col, np.clip(rgb(tip) * 1.3 + .12, 0, 1), band * .45 * (s > .42))
        return np.clip(col, 0, 1), s * .012
    return paint


def boxers(base, ink, word, dots=None):
    def paint(c):
        L, W = c.L, c.W
        h = drape(c, 12, .2, .5, .04, .012, 0, .6, seed=4)
        col = weave(c, base, .03)
        if dots:
            nx = max(6, int(W / .2))
            for i in range(nx):
                for j in range(3):
                    x, y = (i + (j % 2) * .5) / nx * W - W / 2, L * (.05 + .3 * j)
                    a, b = c.dx(x) / .05, (c.Y - y) / .05
                    d = (a * a + b * b - 1) ** 3 - a * a * b ** 3  # hearts
                    col = over(col, dots, np.clip(.5 - d * 2, 0, 1))
        band = .15
        m = ss(-.006, .006, c.Y - L + band)
        r = np.sin(c.X * 2 * math.pi / .03)
        col = over(col, ink, m)
        t = words([word + "  " + word + "  " + word], "#ffffff", w=1200)
        n = max(2, round(W / 1.5))
        for i in range(n):
            q, a = c.stamp(t, (i + .5) / n * W - W / 2, L - band / 2, W / n * .92)
            col = over(col, q, a)
        return col, h * (1 - m) + m * (.012 + .003 * r)
    return paint


# -------------------------------------------------------------------- painted faces, drawn in front view (x, z)
class Face:
    def __init__(self, c, col, cz):
        self.c, self.col = c, col
        self.x, self.z = c.P[..., 0], c.P[..., 2] - cz
        self.mask = ss(.12, .3, -c.N[..., 1])
        self.h = c.zero.copy()

    def aa(self, d, soft=1.0):
        return np.clip(.5 - d * self.c.dens / soft, 0, 1) * self.mask

    def ink(self, color, m):
        self.col = over(self.col, color, np.clip(m, 0, 1) * self.mask)

    def ell(self, x, z, rx, rz, rot=0.0, n=2.0):
        a, b = self.x - x, self.z - z
        if rot:
            a, b = a * math.cos(rot) + b * math.sin(rot), b * math.cos(rot) - a * math.sin(rot)
        return ((np.abs(a / rx) ** n + np.abs(b / rz) ** n) ** (1 / n) - 1) * min(rx, rz)

    def glow(self, x, z, rx, rz, color, a=.5):
        self.ink(color, np.exp(-(((self.x - x) / rx) ** 2 + ((self.z - z) / rz) ** 2)) * a)

    def stroke(self, pts, w, color="#241a24", hair=0.0):
        """Tapered brush stroke through (x, z) points; w is the half width profile."""
        pts = np.array(pts, float)
        t = np.linspace(0, 1, 40)
        k = np.linspace(0, 1, len(pts))
        co = [np.polynomial.polynomial.polyfit(k, pts[:, i], min(len(pts) - 1, 3)) for i in (0, 1)]
        px, pz = (np.polynomial.polynomial.polyval(t, q) for q in co)
        ww = np.interp(t, np.linspace(0, 1, len(w)), w)
        best = np.full(self.x.shape, 9.0)
        m = (self.x > px.min() - .2) & (self.x < px.max() + .2) & (self.z > pz.min() - .2) & (self.z < pz.max() + .2)
        X, Z = self.x[m], self.z[m]
        b = best[m]
        for i in range(39):
            ax, az, bx, bz = px[i], pz[i], px[i + 1], pz[i + 1]
            q = np.clip(((X - ax) * (bx - ax) + (Z - az) * (bz - az)) / ((bx - ax) ** 2 + (bz - az) ** 2 + 1e-12), 0, 1)
            b = np.minimum(b, np.hypot(X - ax - (bx - ax) * q, Z - az - (bz - az) * q) - (ww[i] + (ww[i + 1] - ww[i]) * q))
        best[m] = b
        if hair:
            best = best + (self.c.noise(.02, .06, 91) - .5) * hair
        self.ink(color, self.aa(best))
        return best

    def eye(self, s, x, z, rx, rz, iris, look=(0, 0), lid=.25, low=.0, tilt=0.0, size=.62, lash=.02, skin="#e0a080", wing=.05, pupil=.5,
            white="#ffffff", star=True):
        """s = +1 for the character's left eye. lid / low cut the top and bottom of the eye opening."""
        cx = x * s
        a = (self.x - cx) * s
        eye = self.ell(cx, z, rx, rz, n=2.35)
        cut = z + rz * (1 - 2 * lid) + tilt * a - .22 * rz * (a / rx) ** 2
        base = z - rz * (1 - 2 * low) + .18 * rz * (a / rx) ** 2
        open_ = np.maximum(np.maximum(eye, self.z - cut), base - self.z)
        self.ink(rgb(skin) * .8, self.aa(np.abs(self.ell(cx, z, rx * 1.12, rz * 1.12, n=2.35)) - .006) * (self.z > z) * .7)  # crease
        self.ink(rgb(skin) * .93, self.aa(eye))
        self.ink(white, self.aa(open_))
        self.ink("#9aa0c4", self.aa(open_) * ss(rz * .75, 0, cut - self.z) * .55)
        r = min(rx, rz) * size
        ix, iz = cx + look[0], z + look[1]
        d = np.hypot(self.x - ix, self.z - iz)
        in_ = self.aa(open_)
        self.ink(rgb(iris) * .32, self.aa(d - r) * in_)
        g = np.clip((iz + r - self.z) / (2 * r), 0, 1)[..., None]
        self.col = over(self.col, rgb(iris) * (.55 + .95 * g) + .10 * g, self.aa(d - r * .88) * in_)
        rays = .5 + .5 * np.sin(np.arctan2(self.z - iz, self.x - ix) * 22)
        self.ink(rgb(iris) * 1.5 + .1, self.aa(d - r * .8) * in_ * rays * .22 * (d > r * pupil))
        self.ink("#120d18", self.aa(d - r * pupil) * in_)
        self.ink("#ffffff", self.aa(self.ell(ix - r * .32, iz + r * .38, r * .26, r * .3)) * in_)
        if star:
            self.ink("#ffffff", self.aa(np.hypot(self.x - ix - r * .38, self.z - iz + r * .4) - r * .12) * in_ * .85)
        n = 17
        up = []
        for i in range(n):
            q = -1 + 2 * i / (n - 1)
            xx = rx * q * 1.02
            top = min(z + rz * (1 - 2 * lid) + tilt * xx - .22 * rz * q * q, z + rz * max(0, 1 - abs(q) ** 2.35) ** (1 / 2.35))
            up.append((cx + xx * s, top))
        up.append((cx + (rx * 1.02 + wing) * s, up[-1][1] + wing * .55))
        self.stroke_poly(up, [lash * .55, lash, lash * 1.15, lash * 1.2, .004])
        lo = [(cx + rx * q * s * .9, max(z - rz * (1 - 2 * low) + .18 * rz * q * q, z - rz * max(0, 1 - abs(q * .9) ** 2.35) ** (1 / 2.35))) for q in
              np.linspace(-1, 1, 21)]
        self.stroke_poly(lo, [.003, .008, .004], rgb(skin) * .45)

    def stroke_poly(self, pts, w, color="#1d1420"):
        pts = np.array(pts, float)
        k = np.linspace(0, 1, len(pts))
        t = np.linspace(0, 1, 40)
        dense = np.stack([np.interp(t, k, pts[:, 0]), np.interp(t, k, pts[:, 1])], 1)
        ww = np.interp(t, np.linspace(0, 1, len(w)), w)
        best = np.full(self.x.shape, 9.0)
        lo, hi = dense.min(0) - .12, dense.max(0) + .12
        m = (self.x > lo[0]) & (self.x < hi[0]) & (self.z > lo[1]) & (self.z < hi[1])
        X, Z, b = self.x[m], self.z[m], best[m]
        for i in range(39):
            (ax, az), (bx, bz) = dense[i], dense[i + 1]
            q = np.clip(((X - ax) * (bx - ax) + (Z - az) * (bz - az)) / ((bx - ax) ** 2 + (bz - az) ** 2 + 1e-12), 0, 1)
            b = np.minimum(b, np.hypot(X - ax - (bx - ax) * q, Z - az - (bz - az) * q) - ww[i])
        best[m] = b
        self.ink(color, self.aa(best))

    def mouth(self, x, z, w, top, low, teeth=.35, tongue=.45, skew=0.0, lip=None, gap=0, line=.013, buck=False, gold=None):
        """top and low are curve heights at the center; corners sit at z. Positive skew lifts the left side."""
        u = (self.x - x) / (w / 2)
        q = np.clip(1 - u * u, 0, 1)
        base = z + skew * u
        hi, lo = base + top * q, base + low * q ** .75
        d = np.maximum(np.maximum(self.z - hi, lo - self.z), (np.abs(u) - 1) * w / 2)
        if lip:
            self.ink(lip, self.aa(d - .035))
        self.ink("#1d1018", self.aa(d - line))
        self.ink("#54121f", self.aa(d))
        inside = self.aa(d + .004)
        if tongue:
            t = self.ell(x + w * .05, z + low * 1.02, w * .27, abs(low - top) * tongue)
            self.ink("#ec6a78", self.aa(t) * inside)
            self.ink("#c94a5e", self.aa(np.abs(self.x - x - w * .05) - .006) * self.aa(t + .02) * inside)
        if teeth:
            depth = (hi - lo) * teeth
            m = self.aa(hi - depth - self.z) * inside
            self.ink("#fbf7ee", m)
            n = 6
            for i in range(-n // 2, n // 2 + 1):
                self.ink("#c9b9a8", self.aa(np.abs(self.x - x - i * w / n * .8) - .004) * m)
            if gap:
                self.ink("#54121f", self.aa(np.abs(self.x - x) - gap / 2) * m)
            if gold is not None:
                gx = x + gold * w / n * .8
                self.ink("#ffc933", self.aa(np.abs(self.x - gx - w / n * .4) - w / n * .38) * m)
        if buck:
            for s in (-1, 1):
                b = np.maximum(np.abs(self.x - x - s * .05) - .045, np.abs(self.z - (z + top * .75 - .05)) - .075) - .008
                self.ink("#1d1018", self.aa(b - .008))
                self.ink("#fffaf0", self.aa(b))
        for s in (-1, 1):  # dimples
            self.stroke_poly([(x + s * w * .5, z + skew * s - .03), (x + s * (w * .5 + .035), z + skew * s + .005), (x + s * (w * .5 + .02), z + skew * s + .05)],
                             [.004, .011, .004])


def face_skin(base, blush, cz, draw, seed=0):
    def paint(c):
        c.shade = .8
        col = weave(c, base, .008, seed)
        f = Face(c, col, cz)
        draw(f)
        return f.col, f.h
    return paint


__all__ = [n for n in dir() if not n.startswith("_")]
_ = unit
