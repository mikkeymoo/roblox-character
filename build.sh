#!/usr/bin/env bash
# Build, export and check characters. Usage: ./build.sh [--export] [slug ...]   (no slugs = everyone)
# --export skips the preview renders, so it needs no GPU and runs two at a time. Full builds run one at a time: Eevee fills a 2 GB card.
set -uo pipefail
root="$(cd "$(dirname "$0")" && pwd)"
taskset -cp "${ROBLOX_CPUS:-0,1,4,5}" $$ >/dev/null 2>&1  # leave half the laptop free
if command -v blender >/dev/null; then blender=(nice -n 15 blender); else blender=(nice -n 15 flatpak run "--filesystem=$root" org.blender.Blender); fi
if [ ! -d "$root/.deps/PIL" ]; then  # Pillow for Blender's own Python
  "${blender[@]}" -b --factory-startup --python-expr "import glob,subprocess,sys; subprocess.check_call([glob.glob(sys.prefix+'/bin/python3*')[0],'-m','pip','install','--only-binary',':all:','--target','$root/.deps','pillow'])" >/dev/null || exit 1
fi
mode=() kind=slot slots=(1)
if [ "${1:-}" = --export ]; then mode=(--export) kind=cpu slots=(1 2); shift; fi
if [ $# -gt 0 ]; then slugs=("$@"); else mapfile -t slugs < <(python3 "$root/scripts/gallery.py" --list); fi
[ ${#slugs[@]} -gt 0 ] || { echo "no characters found" >&2; exit 1; }
one() {
  while :; do
    for slot in "${slots[@]}"; do
      exec 9>"/tmp/roblox-character-$kind-$slot"
      if flock -n 9; then
        "${blender[@]}" -b --factory-startup --python-exit-code 1 -P "$root/scripts/build.py" -- "${mode[@]}" "$1" 2>&1 | grep -E 'BUILT|Error|line [0-9]' | tail -12 | sed "s/^/$1: /"
        if [ "${PIPESTATUS[0]}" -ne 0 ]; then echo "BUILD FAILED $1"; return; fi  # do not verify stale files
        "${blender[@]}" -b --factory-startup --python-exit-code 1 -P "$root/scripts/verify.py" -- "$1" 2>&1 | grep -E '^(OK|FAIL|ALL)|Error|line [0-9]' | sed -E "s/^(ALL PASSED|FAIL total.*)/\1 $1/"
        return
      fi
    done
    sleep 2
  done
}
for slug in "${slugs[@]}"; do one "$slug" & done
wait
