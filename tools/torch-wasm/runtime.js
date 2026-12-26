// Import this module inside a dedicated module worker. All resources are local.
import {startInterpreter} from "./interpreter.js";
import {compileRuntime} from "./package/dist/wasm32.js";

const asset = name => new URL(name, import.meta.url).href;
const assetsUrl = asset("package/assets/");
let bootstrap;

async function prepare({onProgress, print, printErr, archives = [], migrations = false}) {
  const assets = new Map();
  const fetchLocal = self.fetch.bind(self);
  // Capture the actual packages pyjs reads, including the Python standard
  // library. Blob references can be shared with workers without copying.
  self.fetch = async (input, options) => {
    const response = await fetchLocal(input, options);
    if (!response.ok) return response;
    // Workers share the compiled module itself. Let compileStreaming consume
    // its response directly, without retaining a second copy of the binary.
    const url = new Request(input).url;
    if (new URL(url).pathname.endsWith(".wasm")) return response;
    const blob = await response.blob();
    assets.set(url, blob);
    return new Response(blob, {headers: response.headers, status: response.status});
  };
  try {
    const response = await fetchLocal(asset("packages.json"));
    if (!response.ok) throw Error("Package manifest returned " + response.status);
    const packages = await response.json();
    const worker = await fetchLocal(asset("chains.js"));
    if (!worker.ok) throw Error("Chain worker returned " + worker.status);
    const source = new Blob([await worker.blob()], {type: "text/javascript"});
    const site = "/lib/python3.14/site-packages";
    // Keep the offline bytes in shareable Blobs. Child workers receive the
    // same immutable libraries even when the host is already disconnected.
    const manifest = await fetchLocal(asset("modules.json"));
    if (!manifest.ok) throw Error("Library manifest returned " + manifest.status);
    const index = await fetchLocal(asset("sources.json"));
    if (!index.ok) throw Error("Source manifest returned " + index.status);
    const ranges = await index.json();
    async function unpack(path) {
      const response = await fetchLocal(asset(path));
      if (!response.ok) throw Error(path + " returned " + response.status);
      const stream = response.body.pipeThrough(new DecompressionStream("gzip"));
      return new Response(stream).blob();
    }
    const sources = {ranges, blob: await unpack("sources.bin.gz")};
    const libraries = [];
    for (const [name, path] of Object.entries(await manifest.json())) {
      const data = await unpack(path);
      // PyTorch needs both DSOs on every import. Compile each once, outside
      // the synchronous linker, and share its module with offline workers.
      const library = {name: name.slice(1), data};
      if (name.endsWith("/libtorch_cpu.so") || name.endsWith("/libtorch_python.so")) {
        library.module = await WebAssembly.compileStreaming(
          new Response(data, {headers: {"Content-Type": "application/wasm"}})
        );
      }
      libraries.push(library);
    }
    const options = {
      sources, libraries,
      assetsUrl, cdnFallback: false, cache: false,
      wasmModule: await compileRuntime({assetsUrl, cdnFallback: false}),
      urls: packages.map(asset),
      archives: [
        {url: asset("quivers.tar.gz"), path: site},
        ...(migrations ? [{url: asset("migrations.tar.gz"), path: site}] : []),
        ...archives,
      ],
    };
    const runtime = await startInterpreter({...options, onProgress, print, printErr});
    bootstrap = {source, options, assets};
    return runtime;
  } finally {
    self.fetch = fetchLocal;
  }
}

async function assignments(bundle, request, operation) {
  const {recipes, threads, paths, snapshot} = JSON.parse(request);
  const url = URL.createObjectURL(bundle.source);
  const workers = [];
  try {
    const records = await Promise.all(recipes.map((recipe, index) =>
      new Promise((resolve, reject) => {
        const worker = new Worker(url, {type: "module"});
        workers.push(worker);
        const fail = message => reject({index, error: String(message)});
        worker.onerror = event => fail(event.message);
        worker.onmessageerror = () => fail("Unreadable worker records");
        worker.onmessage = ({data}) => {
          if (data.error) fail(data.error);
          else if (data.code) reject({index, records: data.records});
          else resolve(data.records);
        };
        worker.postMessage({assets: bundle.assets, options: bundle.options, recipe, threads, paths, operation, snapshot});
      })
    ));
    return JSON.stringify({results: records});
  } catch (failure) {
    if (!Number.isInteger(failure.index)) throw failure;
    return JSON.stringify(failure);
  } finally {
    for (const worker of workers) worker.terminate();
    URL.revokeObjectURL(url);
  }
}

function parallelServices(bundle) {
  return {
    quiversChains: request => assignments(bundle, request, "chains"),
    quiversLockChecks: request => assignments(bundle, request, "lock"),
  };
}

export async function runIsolated(python, services = {}) {
  if (!bootstrap) throw Error("Call loadQuivers before running an isolated script");
  // Isolated scripts may themselves fit parallel chains. Launch the
  // assignments from the owner of the compiled module and offline assets.
  const bundle = bootstrap;
  services = {...services, ...parallelServices(bundle)};
  const {source, options, assets} = bundle;
  const url = URL.createObjectURL(source);
  let worker, timer;
  try {
    worker = new Worker(url, {type: "module"});
    return await new Promise((ok, fail) => {
      // Loading the offline filesystem and linking PyTorch are worker setup.
      // Bound startup separately from the caller's script budget.
      timer = setTimeout(() => fail(Error("Interpreter startup timeout")), 180000);
      worker.onerror = event => fail(Error(event.message));
      worker.onmessageerror = () => fail(Error("Unreadable interpreter response"));
      worker.onmessage = async ({data, ports}) => {
        if (data.ready) {
          clearTimeout(timer);
          if (python.timeout) timer = setTimeout(() => fail(Error("Interpreter timeout")), python.timeout * 1000);
        } else if (ports.length && Object.hasOwn(services, data.service)) {
          try {
            ports[0].postMessage({result: await services[data.service](data.request)});
          } catch (error) {
            ports[0].postMessage({error: String(error)});
          } finally {
            ports[0].close();
          }
        } else if (data.error) fail(Error(data.error));
        else ok(data.result);
      };
      worker.postMessage({assets, options, python, services: Object.keys(services)});
    });
  } finally {
    clearTimeout(timer);
    worker?.terminate();
    URL.revokeObjectURL(url);
  }
}

export async function createInterpreter({onProgress, print, printErr, beforeImport} = {}) {
  if (!bootstrap) throw Error("Call loadQuivers before requesting another interpreter");
  const {options, assets} = bootstrap;
  const saved = self.fetch;
  self.fetch = async input => {
    const url = new Request(input).url;
    if (!assets.has(url)) throw Error("Missing offline interpreter asset " + url);
    return new Response(assets.get(url));
  };
  try {
    const runtime = await startInterpreter({...options, onProgress, print, printErr});
    await beforeImport?.(runtime);
    return runtime;
  } finally {
    self.fetch = saved;
  }
}

export async function loadQuivers(options = {}) {
  const runtime = await prepare(options);
  await options.beforeImport?.(runtime);
  runtime.runPython("import quivers, torch\nfrom quivers.dsl import loads");
  Object.assign(self, parallelServices(bootstrap));
  return runtime;
}

// Send one complete UTF-8 Content-Length frame per call. The result may
// contain multiple reply frames, or none for a notification.
export function createLanguageServer(runtime) {
  runtime.runPython(`
import json as _json
from quivers.lsp._worker import _WorkerSession
def _qvr_lsp(frame, session=_WorkerSession()):
    result = session.exchange(frame.encode("utf-8"))
    return _json.dumps([session.exit_code, result.decode("utf-8")])
`);
  const exchange = runtime.runPython("_qvr_lsp");
  let exitCode = null;
  return {
    get exitCode() { return exitCode; },
    exchange(frame) {
      const [code, output] = JSON.parse(exchange(frame));
      exitCode = code;
      return output;
    }
  };
}
