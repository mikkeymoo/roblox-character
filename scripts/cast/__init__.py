"""Every module in this folder adds a genre. Each one defines CAST = {slug: function} and GENRE = "Title"."""
import importlib
import pkgutil
import traceback

CAST, GENRES = {}, {}
for _m in sorted(m.name for m in pkgutil.iter_modules(__path__)):
    try:
        _mod = importlib.import_module(f"cast.{_m}")
    except Exception:  # one broken genre must not stop the others; asking for its characters still fails
        print(f"Error: genre {_m} skipped")
        traceback.print_exc()
        continue
    CAST.update(_mod.CAST)
    GENRES[getattr(_mod, "GENRE", _m.title())] = list(_mod.CAST)
