# Vendored onnxruntime-web 1.31.1

`ort.wasm.min.js` and `ort-wasm-simd-threaded.wasm` are taken unmodified from the npm
package `onnxruntime-web@1.31.1` (`package/dist/`), MIT licensed, (c) Microsoft
Corporation. See https://github.com/microsoft/onnxruntime.

They are vendored rather than loaded from a CDN because the artifact host's content
security policy blocks `fetch` to other origins. onnxruntime fetches its `.wasm` binary at
startup, so a CDN-hosted runtime would load its loader and then fail to load its engine.
Self-hosting also means the page keeps working offline once the browser has cached it.

`ort.wasm.min.js` is the wasm-backend-only bundle (54 KB) rather than the full `ort.min.js`
(372 KB): the page has no use for the WebGL or WebGPU backends. The non-JSEP
`ort-wasm-simd-threaded.wasm` (14.8 MB) is the smallest of the four binaries in the
package; `scan-worker.js` sets `numThreads = 1`, so the threading this build supports is
never engaged, which matters because the artifact frame is not cross-origin isolated and
`SharedArrayBuffer` is therefore unavailable.

To upgrade, replace both files from the same package version and re-run the page's
self-test, which compares browser scores against `src/cnn/predict_cnn.py`.
