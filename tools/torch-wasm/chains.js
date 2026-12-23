// One interpreter per assignment. The parent sends the same opaque recipe
// and reads the same records as the native Python entry point.
import {startInterpreter} from "./interpreter.js";

self.onmessage = async ({data}) => {
  const {assets, options, recipe, threads, paths} = data;
  self.fetch = async input => {
    const url = new Request(input).url;
    if (!assets.has(url)) throw Error("Missing offline chain asset " + url);
    return new Response(assets.get(url));
  };
  try {
    if (data.python) {
      self.postMessage({result: await runPython(options, data.python, data.services)});
      return;
    }
    const py = await startInterpreter(options);
    if (data.operation === "lock") {
      py.runPython("from quivers.packages._lock_workers import _check_snapshot");
      const records = py.runPython("_check_snapshot")(data.snapshot, recipe);
      self.postMessage({records});
      return;
    }
    if (data.operation !== "chains") throw Error("Unknown worker operation");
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

// A fresh interpreter must release its whole WASM memory on exit. Repeated
// module initialization in one global scope retains dynamic linker state.
async function runPython(options, {setup, source, outputs}, services) {
  let stdout = "", stderr = "", returncode = 0;
  const py = await startInterpreter({...options,
    print: s => { stdout += s + "\n"; },
    printErr: s => { stderr += s + "\n"; },
  });
  // The caller explicitly names any JS services available in the child.
  for (const service of services) {
    self[service] = request => new Promise((ok, fail) => {
      const channel = new MessageChannel();
      channel.port1.onmessage = ({data}) => {
        channel.port1.close();
        if (data.error) fail(Error(data.error));
        else ok(data.result);
      };
      self.postMessage({service, request}, [channel.port2]);
    });
  }
  py.runPython(setup);
  self.postMessage({ready: true});
  try {
    py.runPython(`
def execute_script(code):
    import sys
    try:
        exec(code, globals())
    except SystemExit as exc:
        if exc.code is None:
            return 0
        if isinstance(exc.code, int):
            return exc.code & 255
        print(exc.code, file=sys.stderr)
        return 1
    return 0
`);
    returncode = await py.runPython("execute_script").callPromising(source);
  } catch (error) {
    returncode = 1;
    stderr += String(error);
  }
  const files = {};
  if (outputs.length) {
    py.runPython("from pathlib import Path");
    const read = py.runPython("lambda p: Path(p).read_text() if Path(p).is_file() else None");
    for (const path of outputs) {
      const text = read(path);
      if (typeof text === "string") files[path] = text;
    }
  }
  return JSON.stringify({returncode, stdout, stderr, files});
}
