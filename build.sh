#!/usr/bin/env bash
# Build, export and check characters. Usage: ./build.sh [slug ...]   (no slugs = everyone, three at a time)
set -uo pipefail
root="$(cd "$(dirname "$0")" && pwd)"
if command -v blender >/dev/null; then blender=(blender); else blender=(flatpak run "--filesystem=$root" org.blender.Blender); fi
if [ ! -d "$root/.deps/PIL" ]; then  # Pillow for Blender's own Python
  "${blender[@]}" -b --factory-startup --python-expr "import glob,subprocess,sys; subprocess.check_call([glob.glob(sys.prefix+'/bin/python3*')[0],'-m','pip','install','--only-binary',':all:','--target','$root/.deps','pillow'])" >/dev/null || exit 1
fi
if [ $# -gt 0 ]; then slugs=("$@"); else mapfile -t slugs < <(python3 "$root/scripts/gallery.py" --list); fi
[ ${#slugs[@]} -gt 0 ] || { echo "no characters found" >&2; exit 1; }
one() {
  while :; do
    for slot in 1 2 3; do
      exec 9>"/tmp/roblox-character-slot-$slot"
      if flock -n 9; then
        "${blender[@]}" -b --factory-startup --python-exit-code 1 -P "$root/scripts/build.py" -- "$1" 2>&1 | grep -E 'BUILT|Error|line [0-9]' | tail -12
        "${blender[@]}" -b --factory-startup --python-exit-code 1 -P "$root/scripts/verify.py" -- "$1" 2>&1 | grep -E '^(OK|FAIL|ALL)|Error|line [0-9]' | sed "s/^ALL PASSED/ALL PASSED $1/"
        return
      fi
    done
    sleep 2
  done
}
for slug in "${slugs[@]}"; do one "$slug" & done
wait
