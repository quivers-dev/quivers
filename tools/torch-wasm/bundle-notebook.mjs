// Keep notebook support out of the model worker's startup path. The full
// @jupyterlab/services entry point also imports DOM and network clients.
import {createRequire} from "node:module";
import {resolve} from "node:path";
import {fileURLToPath} from "node:url";
const require = createRequire(new URL("../package-index/package.json", import.meta.url));
const {build} = require("esbuild");
const source = resolve(process.argv[2]);
await build({
  entryPoints: [fileURLToPath(new URL("notebook.js", import.meta.url))],
  outfile: resolve(process.argv[3], "notebook.js"),
  bundle: true,
  format: "esm",
  loader: {".py": "text"},
  alias: {
    "@jupyterlite/services/kernel/base": resolve(source, "jupyterlite.js"),
    "@lumino/signaling": resolve(source, "signaling.js"),
    "@lumino/coreutils": resolve(source, "coreutils.js"),
    "@lumino/algorithm": resolve(source, "algorithm.js"),
  },
  plugins: [{
    name: "kernel-messages",
    setup(build) {
      build.onResolve({filter: /^@jupyterlab\/services$/}, () => ({
        path: "messages", namespace: "kernel"
      }));
      build.onLoad({filter: /.*/, namespace: "kernel"}, () => ({
        contents: 'import * as KernelMessage from "./jupyterlab.js"; export {KernelMessage}',
        resolveDir: source,
      }));
    }
  }],
});
