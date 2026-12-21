# `src/desktop/` — downloadable executables

A single-file executable per platform that opens the MRESeeker 3'UTR scan. Built by
`.github/workflows/desktop.yml` on GitHub's runners; there is nothing to build by hand
unless you want a local copy.

## What the executable actually is

It is **the same page as `docs/`**, not a second implementation. `launcher.py` serves the
bundled `docs/` tree over HTTP on 127.0.0.1 and opens it in whatever browser the user
already has; the model still runs in that browser through onnxruntime-web.

That is a deliberate choice. The web app's scores are checked against
`src/cnn/predict_cnn.py` by the page's own self-test. A native GUI that re-did the
unpacking, tiling, encoding or scoring in Python would be a second code path to keep
correct, and nothing on screen would reveal which of the two had drifted.

Consequences worth knowing:

* The window that opens is a browser tab, not a native app window.
* A console window stays open behind it. That is where the URL is printed, and closing it
  is how the server stops. A windowed build would give no feedback and no way to quit
  short of Task Manager.
* No Python is needed on the target machine; PyInstaller bundles an interpreter.

## Why a local server rather than opening the file

Opening `index.html` from disk does not work and fails opaquely: browsers refuse to start
a Web Worker from a `file://` URL and block `fetch` of sibling files as cross-origin. A
loopback server is the smallest thing that makes the page legal.

It binds `127.0.0.1` explicitly, never `0.0.0.0`, so nobody else on the network can reach
it, and takes an ephemeral port by default so two copies do not collide.

## Size

About 35 MB per platform: the onnxruntime wasm engine (14.8 MB), the packed 3'UTR database
(8.5 MB), the model (2.3 MB), the gene index (1.3 MB) and a Python interpreter. The
base64 fallback copies are excluded from the bundle — a local server has no trouble
serving `.bin` or `.onnx`, so shipping those too would carry 14 MB of the same bytes twice.

## Building

```sh
pip install pyinstaller==6.11.1
bash src/webapp/fetch_vendor.sh                 # docs/vendor/ must be populated first
pyinstaller --clean --noconfirm src/desktop/mreseeker.spec
./dist/MRESeeker --no-browser --port 8799       # smoke test
```

PyInstaller **cannot cross-compile**: a Windows `.exe` must be built on Windows and a Mac
binary on macOS. That is what the workflow matrix is for — `windows-latest`,
`macos-latest` (Apple silicon), `macos-13` (Intel) and `ubuntu-latest`. Run it from the
Actions tab, or push a tag `desktop-v*` to get a release with all four zips attached.

## Code signing

**The binaries are not signed**, and this is the main thing that will confuse users:

* **macOS** — Gatekeeper refuses to open an unsigned, un-notarized binary downloaded from
  the web. Right-click the file and choose Open, or run
  `xattr -dr com.apple.quarantine ./MRESeeker`. Fixing it properly needs an Apple
  Developer account ($99/yr) and a notarization step in the workflow.
* **Windows** — SmartScreen warns on an unknown publisher. "More info" then "Run anyway".
  Fixing it properly needs an Authenticode certificate.

Anyone who would rather not run an unsigned binary can use
https://rafailtn.github.io/mreseeker/ instead, which needs no download at all.

## Verified

The Linux build was made and run from this repo: the frozen binary serves the payload with
the right MIME types, and driving `docs/scan-worker.js` against it reproduces
`src/cnn/predict_cnn.py` on all seven self-test pairs to 5.87e-07. The Windows and macOS
builds have never been run — nobody has built them yet. Whoever first does should run the
self-test harness described in `src/webapp/README.md` against the frozen binary's URL
before trusting a score; the workflow's smoke test only checks that the payload is served.
