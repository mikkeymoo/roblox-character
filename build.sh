#!/usr/bin/env bash
# Rebuild textures, models and previews, then check them. Usage: ./build.sh [slug ...]
set -euo pipefail
root="$(cd "$(dirname "$0")" && pwd)"
if command -v blender >/dev/null; then blender=(blender); else blender=(flatpak run "--filesystem=$root" org.blender.Blender); fi
python3 "$root/scripts/textures.py"
"${blender[@]}" -b --factory-startup --python-exit-code 1 -P "$root/scripts/build.py" -- "$@" | grep -E 'BUILT|Error|line [0-9]'
if [ -f "$root/scripts/verify.py" ]; then
  "${blender[@]}" -b --factory-startup --python-exit-code 1 -P "$root/scripts/verify.py" | grep -E '^(OK|FAIL|ALL)|Error|line [0-9]'
fi
