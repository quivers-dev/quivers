// One interpreter per assignment. The parent sends the same opaque recipe
// and reads the same records as the native Python entry point.
import initialize from "./package/dist/wasm32.js";

self.onmessage = async ({data}) => {
  const {assets, options, recipe, threads, paths} = data;
  self.fetch = async input => {
    const url = new Request(input).url;
    if (!assets.has(url)) throw Error("Missing offline chain asset " + url);
    return new Response(assets.get(url));
  };
  try {
    const py = await initialize(options);
    py.runPython(`
import base64, json, sys
from pathlib import Path
def run_chain(encoded, threads, paths):
    sys.path[:0] = json.loads(paths)
    from quivers.inference.mcmc._chain_process import main
    Path("recipe").write_bytes(base64.b64decode(encoded))
    code = main(("recipe", "records", str(threads)))
    return json.dumps([code, base64.b64encode(Path("records").read_bytes()).decode()])
`);
    const run = py.runPython("run_chain");
    const [code, records] = JSON.parse(run(recipe, threads, JSON.stringify(paths)));
    self.postMessage({code, records});
  } catch (e) {
    self.postMessage({error: String(e)});
  }
};
