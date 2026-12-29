#!/usr/bin/env bash
# Fast look at characters without exporting. Usage: ./preview.sh slug [slug ...]
# Writes characters/<slug>/previews/sheet.jpg. At most 3 Blender runs happen at once on this machine.
set -uo pipefail
root="$(cd "$(dirname "$0")" && pwd)"
if command -v blender >/dev/null; then blender=(blender); else blender=(flatpak run "--filesystem=$root" org.blender.Blender); fi
one() {
  while :; do
    for slot in 1 2 3; do
      exec 9>"/tmp/roblox-character-slot-$slot"
      if flock -n 9; then
        "${blender[@]}" -b --factory-startup --python-exit-code 1 -P "$root/scripts/build.py" -- --quick "$1" 2>&1 | grep -E 'BUILT|Error|line [0-9]' | tail -12
        return
      fi
    done
    sleep 2
  done
}
for slug in "$@"; do one "$slug" & done
wait
