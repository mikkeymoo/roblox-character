"""Colors, prints and classic-clothing recipes. Plain data: read by both Blender and the texture script."""

BASE = {"white": "#f4f1ea", "black": "#1d1c24", "mouth": "#5a1420", "tongue": "#f0708a", "gold": "#f2b51d"}


def pal(**k):
    return {**BASE, **k}


LOOKS = {
    "big-benny": dict(
        title="Big Benny",
        palette=pal(skin="#f2b48c", blush="#ee9478", under="#5b7fd1", hair="#6b3a1e", iris="#4a7f3a",
                    top="#13a89e", topdark="#0c7f7c", pants="#b99a63", pantsdark="#94784a", shoe="#e23b3b",
                    sole="#fbf7ee", hat="#ff8a1f", hatdark="#d9660a", icing="#ff7fc0", dough="#d99a4e"),
        front=("SNACK", "BOSS"), back=("FEED", "ME"), ink="#fff3c4", accent="#ff7fc0", motif="donut",
        sleeves="long", legs="long"),
    "noodle-nate": dict(
        title="Noodle Nate",
        palette=pal(skin="#8d5a3b", blush="#7a4a30", under="#48525f", hair="#2a1a14", iris="#6b4a2a",
                    top="#ff6a1f", topdark="#d94f0a", shirt="#e9edf2", pants="#2d3142", pantsdark="#1f2230",
                    shoe="#7be03b", sole="#ffffff", hat="#b6f02c", hatdark="#8fc71a"),
        front=("NOODLE",), back=("EXTRA", "LONG"), ink="#2d3142", accent="#ff6a1f", motif="wave",
        sleeves="long", legs="long"),
    "granny-gertie": dict(
        title="Granny Gertie",
        palette=pal(skin="#f5cbb0", blush="#f0a09a", under="#7a6fb0", hair="#d9dbe6", iris="#3f7fc0",
                    top="#d81e78", topdark="#a81259", stripe="#fff2fa", pants="#d81e78", pantsdark="#a81259",
                    shoe="#ffffff", sole="#ffd23f", frame="#2b2140", lens="#bfe6f5", pack="#2fc6d6", packdark="#1b97a8",
                    pearl="#fbf3e6", lips="#e0304f"),
        front=("BINGO", "CREW"), back=("OG", "SINCE 1941"), ink="#ffffff", accent="#ffd23f", motif="dots",
        sleeves="long", legs="long"),
    "sir-quacks": dict(
        title="Sir Quacks",
        palette=pal(skin="#ffd93b", blush="#ffb52e", under="#e8a417", hair="#fff0a0", iris="#1d1c24", beak="#ff8c1a",
                    beakdark="#d96c08", top="#6a3fd1", topdark="#4f2ba6", pants="#3a4a6b", pantsdark="#2b3852",
                    shoe="#ffffff", sole="#ff4f7a", sock="#ffffff", hat="#ff4f7a", hatdark="#d62f5b"),
        front=("QUACK",), back=("BREAD", "PLEASE"), ink="#ffe45c", accent="#ff8c1a", motif="bread",
        sleeves="long", legs="short"),
    "buff-bruno": dict(
        title="Buff Bruno",
        palette=pal(skin="#d9925f", blush="#c97c4c", under="#40607a", hair="#23160f", iris="#5a3a1a",
                    top="#e02836", topdark="#b01522", pants="#23263a", pantsdark="#161828", shoe="#2f7bff",
                    sole="#ffffff", sock="#ffffff", hat="#ffffff", hatdark="#e02836"),
        front=("NEVER", "LEG DAY"), back=("SWOLE", "PATROL"), ink="#ffffff", accent="#ffd23f", motif="bolt",
        sleeves="none", legs="short"),
    "cone-carl": dict(
        title="Cone Carl",
        palette=pal(skin="#ff6b14", blush="#d95207", band="#fbfbf5", under="#35507a", hair="#d95207", iris="#1d1c24",
                    top="#c9f230", topdark="#9cc216", shirt="#454c5c", pants="#2f4a7d", pantsdark="#22375f",
                    shoe="#c98a3d", sole="#3b2a1c", tape="#e6e9ee", glove="#f4f1ea"),
        front=("DETOUR",), back=("KEEP", "LEFT"), ink="#22262f", accent="#ff6b14", motif="hazard",
        sleeves="long", legs="long"),
}
