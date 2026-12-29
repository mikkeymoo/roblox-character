# Roblox characters

![All 3 characters](overview.jpg)

3 original R15 characters in 1 genres, each with separate 3D clothing, accessories and classic shirt and pants templates. Click any picture for the back view, face, pose and every item.

Jump to: [Streetwear](#streetwear) (3) · [How to use them](#how-to-use-them)

## Streetwear

<table>
<tr>
<td align="center" width="25%"><a href="characters/big-benny/README.md"><img src="characters/big-benny/previews/front.jpg" width="210" alt="Big Benny"></a><br><b>Big Benny</b></td>
<td align="center" width="25%"><a href="characters/noodle-nate/README.md"><img src="characters/noodle-nate/previews/front.jpg" width="210" alt="Noodle Nate"></a><br><b>Noodle Nate</b></td>
<td align="center" width="25%"><a href="characters/luna-pop/README.md"><img src="characters/luna-pop/previews/front.jpg" width="210" alt="Luna Pop"></a><br><b>Luna Pop</b></td>
</tr>
</table>

## How to use them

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
gh repo clone mikkeymoo/roblox-character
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
./build.sh big-benny       # export and check one character
./build.sh                 # everyone, three at a time
python3 scripts/gallery.py # refresh this page (needs Pillow)
```

Characters live in `scripts/cast/`, one file per genre. [scripts/cast/GUIDE.md](scripts/cast/GUIDE.md) explains how to add more. The build re-imports every FBX and checks names, bones, weights, closed meshes, triangle budgets and body size.
