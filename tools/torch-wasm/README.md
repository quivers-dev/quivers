# Run Quivers and PyTorch in a browser worker

This experimental build runs Quivers under CPython on WebAssembly. It lets a reader edit a QVR program, fit it to new data and draw posterior samples after the page has finished loading. The host serves static files. All model execution takes place in a dedicated worker on the CPU.

The [standalone compiler](../../docs/api/wasm.md) remains available for exporting a fixed computation to a small module. Use this build when the browser needs the QVR parser, type checker, PyTorch autograd or Python inference APIs.

## Build and run

From the Quivers repository root, use Python 3.14, Git, Rust with the Emscripten target and an active Emscripten SDK with `emcc` and `em++` on the path. The build reads Panproto from a Git checkout that contains the v0.79.0 commit. It leaves that checkout untouched.

```sh
rustup target add wasm32-unknown-emscripten
git clone --branch v0.79.0 --depth 1 https://github.com/panproto/panproto.git .venv/panproto
python3.14 tools/torch-wasm/build.py .venv/browser --panproto .venv/panproto
python3.14 -m http.server 8765 --bind 127.0.0.1 --directory .venv/browser
```

Open <http://127.0.0.1:8765/>. Once the worker is ready, disconnect the network and select **Fit and sample**. Change the second observation from 2 to −2. For the displayed model, the posterior mean of the slope changes from 5/6 to −1/2. The two estimates will vary around those values. Editing the program also changes the model that the worker compiles.

The build checks the hashes in `lock.json` and the repository's `uv.lock`. After the first successful build, use `--offline` to reuse the archive and Cargo caches. Keep the Emscripten cache available. Only the output directory goes on the host. Use a server that serves `.mjs` as JavaScript and `.wasm` as `application/wasm`.

## What runs in the worker

* [runtime.js](runtime.js) initializes pyjs, CPython, NumPy, LibTorch and PyTorch using the files in the build directory. A module worker can call `await loadQuivers()` and run trusted Python with the resulting runtime. Treat worker code and model packages as trusted application code.
* [worker.js](worker.js) passes the program and observations as JSON arguments to [example.py](example.py). The latter calls the ordinary Quivers loader, scores a trace, fits an automatic normal guide with Adam and samples with the No-U-Turn Sampler. The example assumes the interface in [example.qvr](example.qvr), including a latent slope named `b` and two observations.
* [build.py](build.py) compiles Quivers' grammar and C++ operators from the sources used by the native wheel. It also builds the locked Python BLAKE3 extension for CPython.
* [panproto_build.py](panproto_build.py) compiles the parser registry and theory operations from Panproto's Rust crates and PyO3 bindings. The [v0.79.0 JavaScript API](https://github.com/panproto/panproto/blob/v0.79.0/crates/panproto-wasm/src/api/gat.rs) reports whether a morphism checks. [Quivers](../../src/quivers/gat/engine.py) also needs the witnesses for individual equations. The bridge registers the upstream Python operations that return those witnesses. Source selections in the build script depend on the pinned commit. Review them when upgrading Panproto.
* Tree-sitter 0.26.13 selects its own C library for all targets starting with `wasm32-unknown`. That allocator grows linear memory without updating the JavaScript views in pyjs. The build changes the target check in a temporary copy of Tree-sitter's build script so the parser shares Emscripten's allocator with CPython. The Cargo registry and parser sources stay unchanged.

## Verify the build

The browser check uses the Playwright installation already pinned for the package index. It serves files from the build directory through Playwright, blocks external requests, then blocks all requests before fitting. The check also changes the prior and submits malformed QVR to test recovery.

```sh
npm ci --prefix tools/package-index
tools/package-index/node_modules/.bin/playwright install chromium
node tools/torch-wasm/check.mjs .venv/browser
```

With Chrome installed, set `CHROME_CHANNEL=chrome` to use it instead. Run `python tools/torch-wasm/check.py` in the native Quivers development environment for the same theory, effect, special function and attention checks. The attention check compares the forward computation and every floating-point input gradient with the repository's PyTorch reference.

This build uses a prerelease Emscripten port of PyTorch. It does not include GPU execution, distributed workers, the full Panproto grammar catalogue or arbitrary native Python extensions. Applications that import additional QVR packages need to make them available in the worker filesystem. The checks cover a single chain and a small variational fit. They do not establish parity across all native inference methods, browsers or model sizes.
