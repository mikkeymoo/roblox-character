"""Paint each character's 1024px atlas and the classic 585x559 shirt and pants templates.

Atlas: top half is one light-to-dark ramp per palette color; bottom half is the front and back print.
"""
import math
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).parent))
from looks import LOOKS  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FONT = "/usr/share/fonts/google-noto-vf/NotoSans[wght].ttf"
SIZE, COLUMNS = 1024, 32


def rgb(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


def mix(a, b, t):
    return tuple(round(x + (y - x) * t) for x, y in zip(a, b))


def dark(c):
    """Shadows shift toward purple rather than plain black."""
    return mix(tuple(round(x * 0.42) for x in c), (48, 24, 72), 0.3)


def font(px):
    f = ImageFont.truetype(FONT, px)
    f.set_variation_by_axes([900] + [100] * (len(f.get_variation_axes()) - 1))
    return f


def text(d, lines, box, ink):
    x0, y0, x1, y1 = box
    row = (y1 - y0) / len(lines)
    for i, s in enumerate(lines):
        px = 400
        while px > 4:
            b = d.textbbox((0, 0), s, font=font(px))
            if b[2] - b[0] <= x1 - x0 and b[3] - b[1] <= row * 0.86:
                break
            px = int(px * 0.94)
        d.text(((x0 + x1 - b[0] - b[2]) / 2, y0 + row * (i + 0.5) - (b[1] + b[3]) / 2), s, font=font(px), fill=ink)


def motif(d, kind, cx, cy, r, look):
    a, ink = rgb(look["accent"]), rgb(look["ink"])
    if kind == "donut":
        d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=rgb("#d99a4e"))
        d.ellipse((cx - r * .86, cy - r * .86, cx + r * .86, cy + r * .86), fill=a)
        d.ellipse((cx - r * .3, cy - r * .3, cx + r * .3, cy + r * .3), fill=rgb(look["palette"]["top"]))
        for i in range(14):
            an, q = i * 2.4, r * (.45 + .28 * (i % 3) / 2)
            x, y = cx + q * math.cos(an), cy + q * math.sin(an)
            c = [ink, (90, 200, 250), (255, 240, 90)][i % 3]
            d.line((x, y, x + r * .13 * math.cos(an * 2), y + r * .13 * math.sin(an * 2)), fill=c, width=max(1, int(r * .08)))
    elif kind == "wave":
        for j in range(3):
            y = cy + (j - 1) * r * .55
            pts = [(cx - r * 1.6 + r * 3.2 * i / 40, y + math.sin(i / 40 * 6 * math.pi) * r * .18) for i in range(41)]
            d.line(pts, fill=a, width=max(1, int(r * .2)), joint="curve")
    elif kind == "dots":
        for i, c in enumerate([a, (47, 198, 214), (255, 255, 255)]):
            x = cx + (i - 1) * r * 1.3
            d.ellipse((x - r * .55, cy - r * .55, x + r * .55, cy + r * .55), fill=c, outline=rgb("#2b2140"), width=max(1, int(r * .08)))
    elif kind == "bread":
        d.rounded_rectangle((cx - r * .8, cy - r * .4, cx + r * .8, cy + r * .85), r * .2, fill=rgb("#b8692c"))
        d.ellipse((cx - r, cy - r * .85, cx + r, cy + r * .25), fill=rgb("#b8692c"))
        d.rounded_rectangle((cx - r * .65, cy - r * .4, cx + r * .65, cy + r * .7), r * .15, fill=rgb("#f6d79a"))
        d.ellipse((cx - r * .82, cy - r * .68, cx + r * .82, cy + r * .12), fill=rgb("#f6d79a"))
    elif kind == "bolt":
        p = [(.2, -1), (-.6, .15), (-.05, .15), (-.25, 1), (.6, -.25), (.05, -.25)]
        d.polygon([(cx + x * r, cy + y * r) for x, y in p], fill=a)
    elif kind == "hazard":
        w = r * 1.7
        d.rectangle((cx - w, cy - r * .4, cx + w, cy + r * .4), fill=a)
        for i in range(-2, 3):
            x = cx + i * w * .42
            d.polygon([(x - r * .1, cy - r * .4), (x + r * .3, cy - r * .4), (x + r * .05, cy + r * .4), (x - r * .35, cy + r * .4)], fill=ink)


def print_art(look, which, size=512, tone=1.0):
    im = Image.new("RGB", (size, size), rgb(look["palette"]["shirt" if which == "front" and "shirt" in look["palette"] and look["motif"] == "wave" else "top"]))
    c = im.getpixel((0, 0))
    im.paste(mix(dark(c), c, tone), (0, 0, size, size))  # match the shaded fabric around the print
    d = ImageDraw.Draw(im)
    if which == "front":
        motif(d, look["motif"], size / 2, size * .27, size * .2, look)
        text(d, look["front"], (size * .07, size * .5, size * .93, size * .95), look["ink"])
    else:
        text(d, look["back"], (size * .06, size * .16, size * .94, size * .78), look["ink"])
        d.rounded_rectangle((size * .12, size * .84, size * .88, size * .89), 8, fill=look["accent"])
    return im


def atlas(look):
    im = Image.new("RGB", (SIZE, SIZE))
    px = im.load()
    w = SIZE // COLUMNS
    cols = list(look["palette"].values())
    for i in range(COLUMNS):
        c = rgb(cols[i % len(cols)])
        for y in range(SIZE // 2):
            t = 1 - y / (SIZE // 2 - 1)
            v = mix(dark(c), c, t ** 0.85)
            for x in range(w):
                px[i * w + x, y] = v
    im.paste(print_art(look, "front", tone=0.93), (0, 512))
    im.paste(print_art(look, "back", tone=0.93), (512, 512))
    return im


# Classic template regions: x, y, w, h.
TORSO = {"F": (231, 74, 128, 128), "R": (165, 74, 64, 128), "L": (361, 74, 64, 128), "B": (427, 74, 128, 128),
         "U": (231, 8, 128, 64), "D": (231, 204, 128, 64)}
LIMBS = [{"L": (19, 355), "B": (85, 355), "R": (151, 355), "F": (217, 355), "U": (217, 289), "D": (217, 485)},
         {"F": (308, 355), "L": (374, 355), "B": (440, 355), "R": (506, 355), "U": (308, 289), "D": (308, 485)}]


def panel(w, h, c, fade=0.3):
    im = Image.new("RGBA", (w, h))
    px = im.load()
    for y in range(h):
        for x in range(w):
            edge = abs(x / (w - 1) - 0.5) * 2
            px[x, y] = (*mix(c, dark(c), fade * (0.45 * edge ** 3 + 0.55 * (y / h) ** 2)), 255)
    return im


def shirt(look):
    p = {k: rgb(v) for k, v in look["palette"].items()}
    im = Image.new("RGBA", (585, 559), (0, 0, 0, 0))
    vest = "shirt" in p
    for f, (x, y, w, h) in TORSO.items():
        t = panel(w, h, p["top"])
        d = ImageDraw.Draw(t)
        if f in "FB":
            if f == "F" and vest:
                d.rectangle((40, 0, 88, h), fill=p["shirt"])
                d.line((40, 0, 40, h), fill=p["topdark"], width=3)
                d.line((88, 0, 88, h), fill=p["topdark"], width=3)
                text(d, look["front"], (43, 40, 85, 64), look["ink"] if look["motif"] == "wave" else look["accent"])
            else:
                art = print_art(look, "front" if f == "F" else "back", 512).resize((84, 84), Image.LANCZOS)
                mask = Image.new("L", art.size, 0)
                bg = rgb(look["palette"]["top"])
                raw = art.tobytes()
                mask.putdata([255 if max(abs(a - b) for a, b in zip(raw[i:i + 3], bg)) > 24 else 0
                              for i in range(0, len(raw), 3)])
                t.paste(art, (22, 24), mask)
        if f in "FBRL":
            if look["motif"] == "hazard":
                d.rectangle((0, 97, w, 110), fill=p["tape"])
            if look["motif"] == "wave":
                for q in range(20, h, 22):
                    if f == "F":
                        d.line((0, q, 38, q), fill=p["topdark"], width=2)
                        d.line((90, q, w, q), fill=p["topdark"], width=2)
                    else:
                        d.line((0, q, w, q), fill=p["topdark"], width=2)
            d.rectangle((0, h - 9, w, h), fill=(*p["topdark"], 255))
        if f == "F" and look["motif"] in ("donut", "bread"):
            for q in (54, 74):
                d.line((q, 0, q, 24), fill=p["white"], width=3)
            d.rounded_rectangle((34, 104, 94, 121), 5, outline=p["topdark"], width=2)
        if f == "U":
            d.ellipse((38, 12, 90, 52), fill=p["topdark"])
        im.paste(t, (x, y))
    if look["sleeves"] != "none":
        sleeve = p["shirt"] if vest else p["top"]
        for limb in LIMBS:
            for f, (x, y) in limb.items():
                h = 128 if f in "LBRF" else 64
                if f == "D":
                    continue
                t = panel(64, h, sleeve)
                d = ImageDraw.Draw(t)
                if h == 128:
                    t = t.crop((0, 0, 64, 108))
                    d = ImageDraw.Draw(t)
                    d.rectangle((0, 98, 64, 108), fill=dark(sleeve) if vest else p["topdark"])
                    if "stripe" in p and f in "LR":
                        d.rectangle((22, 0, 28, 98), fill=p["stripe"])
                        d.rectangle((36, 0, 42, 98), fill=p["stripe"])
                im.paste(t, (x, y))
    return im


def pants(look):
    p = {k: rgb(v) for k, v in look["palette"].items()}
    im = Image.new("RGBA", (585, 559), (0, 0, 0, 0))
    for f in "FRLB":
        x, y, w, h = TORSO[f]
        t = panel(w, 26, p["pants"], 0.1)
        d = ImageDraw.Draw(t)
        d.rectangle((0, 0, w, 6), fill=p["pantsdark"])
        if f == "F":
            for q in (56, 70):
                d.line((q, 4, q, 20), fill=p["white"], width=2)
        im.paste(t, (x, y + h - 26))
    x, y, w, h = TORSO["D"]
    im.paste(panel(w, h, p["pants"]), (x, y))
    length = 72 if look["legs"] == "short" else 104
    for limb in LIMBS:
        for f, (x, y) in limb.items():
            if f == "U":
                im.paste(panel(64, 64, p["pants"]), (x, y))
                continue
            if f == "D":
                im.paste(panel(64, 64, p["sole"], 0), (x, y))
                continue
            t = panel(64, length, p["pants"])
            d = ImageDraw.Draw(t)
            if "stripe" in p:
                if f in "LR":
                    d.rectangle((22, 0, 28, length), fill=p["stripe"])
                    d.rectangle((36, 0, 42, length), fill=p["stripe"])
            elif f in "LR" and look["legs"] == "long":
                d.rounded_rectangle((12, 40, 52, 74), 4, fill=p["pantsdark"])
                d.rectangle((10, 38, 54, 48), fill=p["pants"], outline=p["pantsdark"])
            d.rectangle((0, length - 6, 64, length), fill=p["pantsdark"])
            im.paste(t, (x, y))
            if "sock" in p:
                im.paste(panel(64, 18, p["sock"], 0.1), (x, y + 90))
            shoe = panel(64, 20, p["shoe"], 0.15)
            d = ImageDraw.Draw(shoe)
            d.rectangle((0, 14, 64, 20), fill=p["sole"])
            if f == "F":
                for q in (3, 8):
                    d.line((20, q, 44, q), fill=p["white"] if p["shoe"] != p["white"] else p["black"], width=2)
            im.paste(shoe, (x, y + 108))
    return im


if __name__ == "__main__":
    for slug, look in LOOKS.items():
        out = ROOT / "characters" / slug
        (out / "clothing").mkdir(parents=True, exist_ok=True)
        atlas(look).save(out / f"{slug}-texture.png")
        shirt(look).save(out / "clothing" / "classic-shirt.png")
        pants(look).save(out / "clothing" / "classic-pants.png")
        print("painted", slug)
