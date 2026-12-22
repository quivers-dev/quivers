// Import this module inside a dedicated module worker. All resources are local.
import initialize from "./package/dist/wasm32.js";

const asset = name => new URL(name, import.meta.url).href;

export async function createInterpreter({onProgress, print, printErr, beforeImport} = {}) {
  const response = await fetch(asset("packages.json"));
  if (!response.ok) throw new Error(`Package manifest returned ${response.status}`);
  const packages = await response.json();
  const runtime = await initialize({
    assetsUrl: asset("package/assets/"),
    cdnFallback: false,
    cache: false,
    urls: packages.map(asset),
    archives: [{url: asset("quivers.tar.gz"), path: "/lib/python3.14/site-packages"}],
    onProgress, print, printErr,
  });
  // Optional dependencies are detected when Quivers modules first load.
  await beforeImport?.(runtime);
  return runtime;
}

export async function loadQuivers(options) {
  const runtime = await createInterpreter(options);
  runtime.runPython("import quivers, torch\nfrom quivers.dsl import loads");
  return runtime;
}
