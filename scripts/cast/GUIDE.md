# Adding characters

Each file in this folder is a genre: `GENRE = "Title"` and `CAST = {"slug": function}`. A function takes `dressed` and returns a `Figure`.
Start from `street.py`. Look at a character with `./preview.sh slug` and open `characters/slug/previews/sheet.jpg`. Export and check with `./build.sh slug`.

## Space
Z up, facing -Y, the character's left is +X, hips at the origin, 1 unit = 1 stud. Total height 4 to 6.5 studs (limits: 4 to 10 tall, 8 wide, 4 deep).

## Order inside a function
1. `Figure(slug, dressed, skin, blush, density)`, `set_torso(keys, waist, neck)`, `set_limb("Arm"...)`, `set_limb("Leg"...)`
2. Head, ears, nose. These are part of the body, so they exist in both versions
3. `if not dressed: c.nude(...); return c`
4. Skin only where it shows, then garments from the inside out. Call `c.on("piece-name")` before each one so it exports as its own item, `c.on("body")` after

## Rules the checker enforces
- Body version: head at most 4,000 triangles, torso 1,750, each arm and leg 1,248. Head no larger than 3 studs. Hair, hats, horns, glasses and clothes are pieces, never body
- Dressed version: aim for 9,000 to 20,000 triangles
- Every surface is closed. Columns run counter-clockwise seen from the end the rings travel toward, or the piece is inside out
- Pieces named `bottom`, `boxers`, `belt`, `shoes`, `socks` go to the classic pants template, the rest to the shirt

## What makes it look professional
- Silhouette first: exaggerate proportions, oversize the clothes, layer at least three garments or accessories
- Every cloth surface needs folds, seams, stitching or a pattern. Never leave a flat color
- Painted faces with a clear expression and asymmetry. Hair in clumps
- One strong accent color, one dark, one light. One signature prop or accessory
- Original designs only: no brands, no existing characters
