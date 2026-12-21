# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for the MRESeeker desktop launcher.
Build:  pyinstaller --clean --noconfirm src/desktop/mreseeker.spec

A .spec rather than a command line because --add-data uses a different separator on
Windows (';') than elsewhere (':'), which makes the one-liner unportable, and because the
payload has to be located relative to the spec rather than the working directory.

The bundle carries docs/ whole: the page, the gene database, the ONNX graph and the
onnxruntime runtime. Nothing in it is imported by Python -- it is all served to a browser.
"""
from pathlib import Path

ROOT = Path(SPECPATH).resolve().parent.parent      # src/desktop/ -> repo root
DOCS = ROOT / "docs"

if not (DOCS / "index.html").is_file():
    raise SystemExit(f"docs/index.html not found under {DOCS}. "
                     "Run src/webapp/fetch_vendor.sh and the build scripts first.")
if not (DOCS / "vendor" / "ort-wasm-simd-threaded.wasm").is_file():
    raise SystemExit("docs/vendor/ort-wasm-simd-threaded.wasm is missing. "
                     "Run src/webapp/fetch_vendor.sh.")

# Everything in docs/ except the base64 fallbacks: a local server has no trouble with
# .bin or .onnx, so shipping those too would add 14 MB of the same bytes twice.
datas = []
for p in sorted(DOCS.rglob("*")):
    if not p.is_file():
        continue
    if p.name.endswith(".b64.txt"):
        continue
    datas.append((str(p), str(Path("docs") / p.parent.relative_to(DOCS))))

a = Analysis(
    [str(Path(SPECPATH) / "launcher.py")],
    pathex=[],
    binaries=[],
    datas=datas,
    hiddenimports=[],
    hookspath=[],
    runtime_hooks=[],
    # The launcher is stdlib-only; keep the heavy scientific stack out even if it happens
    # to be importable in the build environment.
    excludes=["torch", "numpy", "pandas", "matplotlib", "scipy", "sklearn",
              "PIL", "tkinter", "test", "unittest", "pydoc_data"],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz, a.scripts, a.binaries, a.datas, [],
    name="MRESeeker",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    # Console on purpose: it shows the URL, and closing it is how the user stops the
    # server. A windowed build would give no feedback and no way to quit but Task Manager.
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
