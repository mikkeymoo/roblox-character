"""Rebuild README.md, the overview banner and one page per character from the preview renders. Run: python3 scripts/gallery.py"""
import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ORDER = ["Streetwear", "Streetwear Legends", "Anime", "Fantasy", "Spooky", "Sci-Fi", "Critters", "Silly & Adventure"]
REPO = "mikkeymoo/roblox-character"


def genres():
    """Read GENRE and CAST keys without importing Blender code."""
    out = {}
    for f in (ROOT / "scripts" / "cast").glob("*.py"):
        found = {}
        for node in ast.parse(f.read_text()).body:
            if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") in ("GENRE", "CAST"):
                v = node.value
                found[node.targets[0].id] = [k.value for k in v.keys] if isinstance(v, ast.Dict) else v.value
        if "GENRE" in found:
            out[found["GENRE"]] = found["CAST"]
    return dict(sorted(out.items(), key=lambda kv: ORDER.index(kv[0]) if kv[0] in ORDER else 99))


def title(slug):
    return " ".join(w.capitalize() for w in slug.split("-"))


def anchor(name):
    return re.sub(r"[^a-z0-9 -]", "", name.lower()).replace(" ", "-")


def main():
    if "--list" in sys.argv:  # build.sh asks for every slug; needs no Pillow
        return print("\n".join(s for v in genres().values() for s in v))
    from PIL import Image

    all_ = {g: [s for s in slugs if (ROOT / "characters" / s / "previews" / "front.jpg").exists()] for g, slugs in genres().items()}
    every = [s for v in all_.values() for s in v]
    missing = [s for v in genres().values() for s in v if s not in every]
    if missing:
        sys.exit(f"no renders for {missing}")
    cols, w, h = 10, 240, 300
    rows = -(-len(every) // cols)
    banner = Image.new("RGB", (cols * w, rows * h), (200, 208, 228))
    for i, s in enumerate(every):
        im = Image.open(ROOT / "characters" / s / "previews" / "front.jpg").resize((w, h), Image.LANCZOS)
        banner.paste(im, (i % cols * w, i // cols * h))
    banner.save(ROOT / "overview.jpg", quality=88)

    md = [f"# Roblox characters\n\n![All {len(every)} characters](overview.jpg)\n",
          f"{len(every)} original R15 characters in {len(all_)} genres, each with separate 3D clothing, accessories and classic shirt and pants templates. "
          "Click any picture for the back view, face, pose and every item.\n",
          "Jump to: " + " · ".join(f"[{g}](#{anchor(g)}) ({len(v)})" for g, v in all_.items()) + " · [How to use them](#how-to-use-them)\n"]
    for g, slugs in all_.items():
        md.append(f"## {g}\n\n<table>")
        for i in range(0, len(slugs), 4):
            md.append("<tr>")
            for s in slugs[i:i + 4]:
                md.append(f'<td align="center" width="25%"><a href="characters/{s}/README.md"><img src="characters/{s}/previews/front.jpg" width="210" '
                          f'alt="{title(s)}"></a><br><b>{title(s)}</b></td>')
            md.append("</tr>")
        md.append("</table>\n")
    md.append(HOWTO)
    (ROOT / "README.md").write_text("\n".join(md))

    for g, slugs in all_.items():
        for s in slugs:
            d = ROOT / "characters" / s
            items = sorted((d / "clothing").glob("*.fbx"))
            page = [f"# {title(s)}\n\n[All characters](../../README.md) · {g}\n",
                    "| Front | Back |\n| --- | --- |\n| ![Front](previews/front.jpg) | ![Back](previews/back.jpg) |\n",
                    "| In motion | Face |\n| --- | --- |\n| ![Pose](previews/action.jpg) | ![Face](previews/face.jpg) |\n",
                    "## Clothing and accessories\n\n<table>"]
            for i in range(0, len(items), 4):
                page.append("<tr>" + "".join(
                    f'<td align="center"><img src="previews/item-{f.stem}.jpg" width="190" alt="{f.stem}"><br><a href="clothing/{f.name}">{f.stem}.fbx</a></td>'
                    for f in items[i:i + 4]) + "</tr>")
            page += ["</table>\n", "| Classic shirt | Classic pants |\n| --- | --- |\n| ![Shirt](clothing/classic-shirt.png) | ![Pants](clothing/classic-pants.png) |\n",
                     "## Plain body\n", '<img src="previews/body.jpg" width="320" alt="Body without clothes">\n',
                     f"Files: [`{s}.fbx`]({s}.fbx) dressed, [`{s}-body.fbx`]({s}-body.fbx) plain body, "
                     f"[color]({s}-texture.jpg) and [normal]({s}-normal.jpg) maps.\n"]
            (d / "README.md").write_text("\n".join(page))
    print(len(every), "characters,", len(all_), "genres")


HOWTO = f"""## How to use them

Pictures are Blender renders of the exported models. Studio lighting will look slightly different.

Each folder in `characters/` holds:

| File | Use |
| --- | --- |
| `<name>.fbx` | Rigged R15 character with everything on, for your own games |
| `<name>-body.fbx` | Rigged body without clothes, the starting point for a Marketplace body |
| `clothing/*.fbx` | Each garment and accessory as one mesh, at most 4,000 triangles |
| `clothing/classic-shirt.png`, `classic-pants.png` | Classic 585x559 templates |
| `<name>-texture.jpg`, `<name>-normal.jpg` | Color and normal maps, if Studio does not pick them up from the FBX |

### Get them on another PC

Roblox Studio needs Windows or macOS.

```
gh repo clone {REPO}
```

### Play as a character in your own game

1. In Studio, choose **Import** on the Home tab and pick, for example, `characters/big-benny/big-benny.fbx`.
2. Under File Geometry set **Scale Unit** to **Stud**. Under Rig General set the rig type to **R15**. Benny should be about 5.3 studs tall.
3. Select **Import**. If he arrives untextured, upload the color map and set it as `TextureID`, or add a `SurfaceAppearance` with both maps.
4. Rename the model to `StarterCharacter` and drag it into **StarterPlayer**.
5. Press **Play**.

### Wear the look across Roblox

**Classic clothing is the simplest route.** Upload the two classic PNGs on the Creator Dashboard, then wear them on your normal avatar. Roblox charges for uploads.

**The full body is more work.** Roblox does not allow clothing on Marketplace bodies, so body and clothes go up separately:

1. Import `<name>-body.fbx`, then run Studio's **Avatar Setup** on it. That adds the cages, attachments and facial animation these files do not contain.
2. Import pieces from `clothing/` and run Avatar Setup on them together with the body.
3. Fix whatever validation reports, then right-click and choose **Save to Roblox**.

As of December 2026 Roblox asks for ID verification (or a linked verified parent account) and 80 to 500 Robux per upload. Publishing also needs 2-step verification, a publishing advance, and Roblox Plus or Premium 1000/2200. See the [Marketplace policy](https://create.roblox.com/docs/marketplace/marketplace-policy).

### Change or rebuild

Needs Blender 5.x and the Noto Sans variable font.

```
./preview.sh big-benny     # quick look: characters/big-benny/previews/sheet.jpg
./build.sh --export         # models only, two at a time, no GPU
./build.sh big-benny       # export and check one character
./build.sh                 # everyone, one at a time on the GPU
python3 scripts/gallery.py # refresh this page (needs Pillow)
```

Characters live in `scripts/cast/`, one file per genre. [scripts/cast/GUIDE.md](scripts/cast/GUIDE.md) explains how to add more. The build re-imports every FBX and checks names, bones, weights, closed meshes, triangle budgets and body size.
"""

if __name__ == "__main__":
    main()
