#!/usr/bin/env bash
# Builds libpict2obj_brush.so (GPU Gaussian Splatting trainer, from Brush) for the app.
# Brush is checked out at a pinned commit and our small C entry point (native/brush-train) is
# built inside its workspace, so Brush's own dependency pins and patches apply.
# Needs: rustup target aarch64-linux-android, cargo-ndk, ANDROID_NDK_HOME.
set -euo pipefail
BRUSH_REPO=https://github.com/ArthurBrussee/brush
BRUSH_REV=d43bd1e6b232c4d85112bdf7ad1c317b3973915e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC="${BRUSH_SRC:-$ROOT/build/brush-src}"
OUT="$ROOT/app/src/main/jniLibs"

if [ ! -d "$SRC/.git" ]; then
  git init -q "$SRC"
  git -C "$SRC" remote add origin "$BRUSH_REPO"
fi
git -C "$SRC" fetch -q --depth 1 origin "$BRUSH_REV"
git -C "$SRC" checkout -q --force FETCH_HEAD

rm -rf "$SRC/apps/pict2obj-brush"
cp -r "$ROOT/native/brush-train" "$SRC/apps/pict2obj-brush"
grep -q '"apps/pict2obj-brush"' "$SRC/Cargo.toml" ||
  sed -i 's#^members = \[#members = [\n    "apps/pict2obj-brush",#' "$SRC/Cargo.toml"

cd "$SRC"
if [ "${1:-android}" = "host" ]; then
  cargo build --release -p pict2obj-brush
else
  cargo ndk -t arm64-v8a -P 26 -o "$OUT" build --release -p pict2obj-brush
  ls -la "$OUT/arm64-v8a"
fi
