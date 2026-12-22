# Vendored onnxruntime-web 1.31.1

Taken unmodified from the npm package `onnxruntime-web@1.31.1` (`package/dist/`), MIT
licensed, (c) Microsoft Corporation. See https://github.com/microsoft/onnxruntime.
`src/webapp/fetch_vendor.sh` re-fetches all three and verifies their checksums.

| file | from | size |
|---|---|---|
| `ort.wasm.bundle.min.js` | `ort.wasm.bundle.min.mjs` | 76 KB |
| `ort-wasm-simd-threaded.mjs` | same name | 25 KB |
| `ort-wasm-simd-threaded.wasm` | same name | 14.8 MB |

## Why self-hosted

A host whose content security policy blocks `fetch` to other origins breaks a CDN-hosted
runtime: onnxruntime fetches its `.wasm` engine at startup, so the page would load the
loader and then fail to load the engine. One of this page's two hosts is such a host. Self-hosting also means the page keeps working
offline once the browser has cached it.

## Why the bundled ESM, and why renamed to `.js`

`ort.wasm.min.js` — the obvious choice, and the smaller one — does **not** contain the
WebAssembly loader glue. It resolves it with a dynamic `import()` at startup, and that
import is resolved against the page rather than against the runtime, so it requests
`ort-wasm-simd-threaded.mjs` from the *site root* and fails with `no available backend
found: TypeError: Failed to fetch dynamically imported module`. Setting
`env.wasm.wasmPaths` to pin only the `.wasm` does not help, because the glue is a separate
request.

`ort.wasm.bundle.min.mjs` embeds that glue and returns it instead of importing anything.
It is an ES module, so `scan-worker.js` is started with `{ type: "module" }`.

It is vendored with a `.js` extension because the extension does not change ESM semantics
but does change the MIME type a host reports, and a module import of a file served as
`application/octet-stream` is rejected outright. GitHub Pages is only guaranteed to serve
`.js` as JavaScript.

`ort-wasm-simd-threaded.mjs` is shipped even though the bundle should never import it, so
that the fallback resolves to a real file at the default location beside the runtime.

**Do not name it in `env.wasm.wasmPaths.mjs`.** The loader reads

```js
let o = io && !(r || t);     // io = the embedded glue, r = wasmPaths.mjs
if (o) return [void 0, io];
```

so setting that key switches the embedded copy *off* and takes the dynamic-import branch,
where the specifier resolves against the bundle's own URL in `vendor/` — turning
`vendor/ort-wasm-simd-threaded.mjs` into `vendor/vendor/…` and 404ing. Only `wasm` is set,
and it is built with `new URL("./vendor/…", import.meta.url)` so it is absolute and
resolved against the worker rather than against whatever page loaded it.

## Why the non-JSEP, non-threaded binary

`ort-wasm-simd-threaded.wasm` (14.8 MB) is the smallest of the four binaries in the
package; the JSEP build is 29.5 MB and buys WebGPU the page has no use for.
`scan-worker.js` sets `numThreads = 1`, so the threading this build supports is never
engaged — which matters because neither GitHub Pages nor the artifact frame is
cross-origin isolated, leaving `SharedArrayBuffer` unavailable.

## Upgrading

Replace all three from the same package version, update the checksums in
`src/webapp/fetch_vendor.sh`, and re-run the page's self-test, which compares browser
scores against `src/cnn/predict_cnn.py`.
