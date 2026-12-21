#!/usr/bin/env bash
# Fetch the two onnxruntime-web files the page needs into docs/vendor/.
#
# They are not tracked: 14.8 MB of someone else's compiled binary does not belong in this
# repo's history, and npm is a fine source for it. Run this once after cloning, before
# serving docs/ or deploying it to GitHub Pages.
#
# See docs/vendor/README.md for why these files are self-hosted rather than loaded from
# a CDN, and why this particular build of the four in the package.
set -euo pipefail

VERSION="1.31.1"
TGZ_SHA="bdccdb9fbb9ab537247c0c734e9b1d2b1b338b4f2a09faa58f0dc1cfa27c312c"
JS_SHA="b8a78c408c40da65fdc8ba0846f7b2948e92a4c6d6b23cc8e4165e428ad95443"
WASM_SHA="4b884c203b0fa48d057be3332c65513ff85aa3c5bddd6946acc0fab7ecda001d"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
DEST="$ROOT/docs/vendor"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

echo "fetching onnxruntime-web@$VERSION from npm ..."
curl -fsSL --max-time 300 \
  "https://registry.npmjs.org/onnxruntime-web/-/onnxruntime-web-$VERSION.tgz" \
  -o "$WORK/ort.tgz"

echo "$TGZ_SHA  $WORK/ort.tgz" | sha256sum -c - \
  || { echo "ERROR: tarball checksum mismatch -- refusing to install it." >&2; exit 1; }

tar xzf "$WORK/ort.tgz" -C "$WORK" \
  package/dist/ort.wasm.min.js \
  package/dist/ort-wasm-simd-threaded.wasm

mkdir -p "$DEST"
cp "$WORK/package/dist/ort.wasm.min.js" "$WORK/package/dist/ort-wasm-simd-threaded.wasm" "$DEST/"

( cd "$DEST" && printf '%s  %s\n%s  %s\n' \
    "$JS_SHA" ort.wasm.min.js "$WASM_SHA" ort-wasm-simd-threaded.wasm | sha256sum -c - ) \
  || { echo "ERROR: extracted files do not match the recorded checksums." >&2; exit 1; }

ls -lh "$DEST"/ort.wasm.min.js "$DEST"/ort-wasm-simd-threaded.wasm
echo "ok"
