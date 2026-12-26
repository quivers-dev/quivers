# Run Quivers and PyTorch in a browser worker

This experimental build runs Quivers under CPython on WebAssembly. It lets a reader edit a QVR program, fit it to new data and draw posterior samples after the page has finished loading. The host serves static files. All model execution takes place in a dedicated worker on the CPU.

The [standalone compiler](../../docs/api/wasm.md) remains available for exporting a fixed computation to a small module. Use this build when the browser needs the QVR parser, type checker, PyTorch autograd or Python inference APIs.

## Build and run

From the Quivers repository root, use Python 3.14, Git, Node.js, Rust with the Emscripten target and an active Emscripten SDK with `emcc` and `em++` on the path. The build reads Panproto from a Git checkout that contains the v0.79.0 commit. It leaves that checkout untouched.

```sh
npm ci --prefix tools/package-index --ignore-scripts --no-audit --no-fund
rustup target add wasm32-unknown-emscripten
git clone --branch v0.79.0 --depth 1 https://github.com/panproto/panproto.git .venv/panproto
python3.14 tools/torch-wasm/build.py .venv/browser --panproto .venv/panproto
python3.14 -m http.server 8765 --bind 127.0.0.1 --directory .venv/browser
```

Open <http://127.0.0.1:8765/>. Once the worker is ready, disconnect the network and select **Fit and sample**. Change the second observation from 2 to −2. For the displayed model, the posterior mean of the slope changes from 5/6 to −1/2. The two estimates will vary around those values. Editing the program also changes the model that the worker compiles.

The build checks the hashes in `lock.json` and the repository's `uv.lock`. After the first successful build, use `--offline` to reuse the archive and Cargo caches. Keep the Emscripten cache available. Only the output directory goes on the host. Use a server that serves `.mjs` as JavaScript and `.wasm` as `application/wasm`.

## What runs in the worker

* [runtime.js](runtime.js) initializes pyjs, CPython, NumPy, LibTorch and PyTorch using the files in the build directory. A module worker can call `await loadQuivers()` and run trusted Python with the resulting runtime. Treat worker code and model packages as trusted application code.
* The installer mounts shared libraries of at least 1 MiB from immutable Blobs using the SDK's WORKERFS. The [builder](worker_files.py) writes `modules.json` and the compressed `module-*.bin` assets. It stores Python files, parser sources and TorchInductor’s browser sysroot in `sources.bin.gz` and records their byte ranges in `sources.json`. WORKERFS reads each range from the shared archive on demand. Serve these files as written. Each interpreter sees the original paths. Chain workers share the source archive and the compiled PyTorch modules after the browser disconnects. Each worker links its own instance and owns its linear memory. The loader releases the synchronous linker’s file buffer only on the pinned, single-threaded runtime. The [table index](assembler/worker_table.rs) lets the linker register imported and exported functions when it loads LibTorch. It creates JavaScript wrappers for private callbacks on first use. Modules with other table layouts use the SDK’s ordinary registration procedure.
* To migrate older programs, pass `{migrations: true}` to `loadQuivers` at startup. The separate `migrations.tar.gz` contains the same Panproto repository, historical parser sources and manifests as the native wheel, with libraries compiled for Emscripten. Workers that only fit current programs can omit this archive.
* For multi-chain fits, invoke the Python entry point with `await run.callPromising(...)` so pyjs can suspend the caller. [runtime.js](runtime.js) shares the compiled CPython module and package blobs with one [worker](chains.js) per assignment. Each worker runs the native chain entry point in a separate interpreter. A failure stops the remaining workers. This requires module workers and permission to create workers from blob URLs. Each worker needs memory for its own Python heap and tensors.
* Parallel lockfile checks use the same worker pool. Each interpreter receives the resolved package manifests and module sources, checks its assigned modules and returns the pins. The parent reproduces failed checks in request order to report the original diagnostic.
* [worker.js](worker.js) passes the program and observations as JSON arguments to [example.py](example.py). The latter calls the ordinary Quivers loader, scores a trace, fits an automatic normal guide with Adam and samples with the No-U-Turn Sampler. The example assumes the interface in [example.qvr](example.qvr), including a latent slope named `b` and two observations.
* [build.py](build.py) compiles Quivers' grammar and C++ operators from the sources used by the native wheel. It also builds the Python extensions for BLAKE3 and ArcWeight from the sources pinned in `uv.lock`.
* [panproto_build.py](panproto_build.py) compiles the parser registry and theory operations from Panproto's Rust crates and PyO3 bindings. The [v0.79.0 JavaScript API](https://github.com/panproto/panproto/blob/v0.79.0/crates/panproto-wasm/src/api/gat.rs) reports whether a morphism checks. [Quivers](../../src/quivers/gat/engine.py) also needs the witnesses for individual equations. The bridge registers the upstream Python operations that return those witnesses. Source selections in the build script depend on the pinned commit. Review them when upgrading Panproto.
* In wasm32, recursive destructors can use browser call frames without allocating any space on the Emscripten data stack. CPython 3.14 measures the latter. The [worker build](assembler/worker_stack.rs) also counts nested calls to `_Py_Dealloc` and asks CPython to defer cleanup at depth 64. The build checks the input image digest, the margin calculation and both exits. Changing the pyjs release requires reviewing these checks. The browser smoke test releases two 20,000-cell chains and checks the lifetime of a shared tail.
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

An editor can call `createLanguageServer(runtime)` from `runtime.js` once for each workspace. Pass one complete Language Server Protocol request or notification to `server.exchange(frame)`, including the `Content-Length` header and the blank line. Compute the length in UTF-8 bytes. The return value contains the response and any notifications in the same format. After the client sends `exit`, `server.exitCode` is zero if the client first sent `shutdown` and one otherwise. The interpreter remains available for fitting and inference.

For notebooks, import `QuiversKernel` from the optional `notebook.js` module in a dedicated worker. Construct it with the loaded runtime and the JupyterLite kernel options (`id`, `name`, `location` and `sendMessage`). Pass shell messages to `kernel.handleMessage(message)` in order. JupyterLite routes replies and status updates. Quivers handles cell execution, inspection and completion in one persistent REPL session. The browser uses message passing in place of the native kernel's ZeroMQ sockets. Widgets and interactive stdin requests are outside this adapter.

## Run the suite on GitHub Actions

The [WASM parity workflow](../../.github/workflows/wasm-parity.yml) builds the runtime once and runs the tests on hosted Linux runners. It starts on pull requests that change the workflow, browser tools, WASM target or its QIEC tests. Once the workflow is on the default branch, select **Run workflow** to test another revision. The runner fetches the gallery packages before collecting tests. The [native planner](../verification.py) assigns tests to the same groups on both platforms. Each browser runner executes tests serially, so the planner divides long groups into smaller jobs using the recorded native durations. It budgets 30 minutes of native test time per job on average.

A separate step in the build compares the complete sets of pytest IDs. Each subsequent job runs its assigned IDs in offline Chromium and records each test's outcome in a `wasm-results-*` artifact. The summary counts a test as passed only when its call succeeded and neither setup nor teardown failed or skipped. An interrupted job leaves its outstanding tests unresolved. The same [skip policy](../../.config/verification.toml) applies on both platforms. One migration test removes the prebuilt parser from its fixture. Its worker sends a digest of the immutable sources to the hosted runner, which compiles the matching checkout snapshot with the pinned Emscripten SDK. The browser loads the resulting parser and checks its syntax tree. This counts as an external comparison. Deployed workers use the bundled revision libraries and do not include a C compiler.

The Stan syntax tests use the JavaScript build of the stanc3 release pinned in native CI. Both compilers must reject an undeclared model variable. The Pyro driver evaluates each emitted model in a fresh namespace and parameter store, restoring validation settings, random states and tensor defaults afterwards. PyMC uses a separate interpreter. WebPPL runs its 0.9.15 browser compiler in a separate worker. If compilation exceeds the JavaScript stack, CI records an external comparison and retries with the native suite’s WebPPL compiler and stack size. The probe still has to compute the joint scores and any requested exports. The browser also emits programs for target languages that require a separate installation. For these comparisons, the hosted test driver sends the emitted bytes and inputs to the native suite's assigned Stan, JAGS, BUGS, NumPyro, Edward2, Julia or Chez Scheme container. It checks the probe script against the checkout and disables container networking. The browser compares the returned measurement with the QVR result. CI reports these tests separately from browser-only passes. The deployed worker has no such connection. A missing comparison tool remains a failure.

Two checks need files from outside the checkout. The CI builder captures the original Git objects from the v0.72.0 tag and runs Tree-sitter 0.26.7 on the checked-out grammar. The browser scans the released source and compares the generator inputs and outputs byte for byte. The report counts the grammar check as an external comparison.

The build and reports expire after three days. To inspect a failure, open the corresponding job and its report. The JSON files include pytest diagnostics and the logs retain the order of execution.

## Reproduce a browser test locally

The test archive requires the v0.72.0 Git tag and Tree-sitter CLI 0.26.7. Use one checkout for the native environment, browser build and test archive. The test archive includes the local tests and their fixtures, optional dependencies and a snapshot of the file lists that the grammar and documentation checks obtain from Git. Keep it local. The gallery examples use the lockfiles and extracted packages that Quivers prepares before the worker goes offline. Run the gallery command in a disposable checkout if you need to preserve existing example locks.

```sh
python tools/fetch_gallery_packages.py
python tools/torch-wasm/suite.py .venv/browser-tests --gallery docs/examples/source
python -m pytest --runslow --collect-only --color=no -q tests > .venv/native.txt
node tools/torch-wasm/suite.mjs .venv/browser .venv/browser-tests \
    --runslow --collect-only -p no:terminal tests > .venv/collection.log 2>&1
python tools/torch-wasm/report.py --collect-only .venv/native.txt \
    .venv/collection.log .venv/collection.json
```

The test archive uses the WebAssembly packages pinned in `test-lock.json` and the Python packages in `uv.lock`. Hypothesis ships a CPython 3.14 WebAssembly wheel in the repository lock. The archive also disables the background progress refresh in its copy of MNE. The final progress update, the permutation calculation and the comparison against Quivers all run in the worker.

The launcher accepts pytest arguments after the two directories. With no arguments it runs the whole suite, including the slow tests. A single worker runs the tests in order. For a shorter run, pass individual files or pytest node IDs.

```sh
node tools/torch-wasm/suite.mjs .venv/browser .venv/browser-tests \
    tests/qiec/test_computation_substitution.py \
    tests/test_formulas.py::TestDataFrameLibraryParity
node tools/torch-wasm/suite.mjs .venv/browser .venv/browser-tests > .venv/browser.log 2>&1
python tools/torch-wasm/report.py .venv/native.txt .venv/browser.log .venv/browser.json
```

Run the report even if pytest exits with an error. Each worker writes its collection and results to the log as it runs. The report compares node IDs and lists missing, additional, interrupted, unstarted, skipped, failed and passing cases. A missing exit event indicates an incomplete run. The collection check says only which cases pytest discovered. It makes no claim about execution.

The worker can execute QVR cells with `QuiversKernel(publish=callback)`. The callback receives the message kind and content. Jupyter process startup and socket transport require a separate host. The worker uses the same Rust `wat` assembler as the Wasmtime version in `uv.lock`. Chrome validates and executes the exported modules. The tests exercise the same inputs, memory offsets and assertions on both engines. The loader tests import the generated JavaScript modules from local blobs in Chrome, with JSPM’s browser build of Node’s strict assertions. On the host, Node runs the same assertions. The same distinction applies to tests that execute external language tools. The worker sets `QUIVERS_SKIP_DOCKER=1` to disable Docker provisioning. An attempt to execute a missing tool still fails.
