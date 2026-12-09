#!/usr/bin/env bash
# Builds Pict2Obj PC (windows/) inside the pinned Brush checkout prepared by build_brush.sh,
# so that Brush's dependency pins and patches apply.
# Usage: build_windows.sh [prepare|build]. On Windows (Git Bash) it produces Pict2Obj-PC.exe.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC="${BRUSH_SRC:-$ROOT/build/brush-src}"

"$ROOT/tools/build_brush.sh" prepare
rm -rf "$SRC/apps/pict2obj-pc"
cp -r "$ROOT/windows" "$SRC/apps/pict2obj-pc"
grep -q '"apps/pict2obj-pc"' "$SRC/Cargo.toml" ||
  sed -i 's#^members = \[#members = [\n    "apps/pict2obj-pc",#' "$SRC/Cargo.toml"

[ "${1:-build}" = "prepare" ] && exit 0
cd "$SRC"
cargo build --release -p pict2obj-pc
