#!/usr/bin/env bash
# Fetch the three onnxruntime-web files the page needs into docs/vendor/.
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
# ort.wasm.bundle.min.mjs is vendored as .js: the extension does not change ESM
# semantics, but GitHub Pages is only guaranteed to serve .js as a JavaScript MIME
# type, and a module import of a file served as octet-stream is rejected outright.
BUNDLE_SHA="51bd7168175767324ab0acfcfc4ca94a096a3826e3ebac9ccc4f195eb865f8dd"
GLUE_SHA="30ed0b5cd1182ede931fea448afb567d4dc705ec957af09f108a2be5f770dac3"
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
  package/dist/ort.wasm.bundle.min.mjs \
  package/dist/ort-wasm-simd-threaded.mjs \
  package/dist/ort-wasm-simd-threaded.wasm

mkdir -p "$DEST"
cp "$WORK/package/dist/ort.wasm.bundle.min.mjs" "$DEST/ort.wasm.bundle.min.js"
cp "$WORK/package/dist/ort-wasm-simd-threaded.mjs" \
   "$WORK/package/dist/ort-wasm-simd-threaded.wasm" "$DEST/"

( cd "$DEST" && printf '%s  %s\n%s  %s\n%s  %s\n' \
    "$BUNDLE_SHA" ort.wasm.bundle.min.js \
    "$GLUE_SHA"   ort-wasm-simd-threaded.mjs \
    "$WASM_SHA"   ort-wasm-simd-threaded.wasm | sha256sum -c - ) \
  || { echo "ERROR: extracted files do not match the recorded checksums." >&2; exit 1; }

ls -lh "$DEST"/ort.wasm.bundle.min.js "$DEST"/ort-wasm-simd-threaded.mjs \
       "$DEST"/ort-wasm-simd-threaded.wasm
echo "ok"
