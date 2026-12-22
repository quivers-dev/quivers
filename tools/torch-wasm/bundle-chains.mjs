// Bundle the pinned pyjs loader with its own Emscripten glue so a nested
// worker can boot from a Blob after the network has been disconnected.
import {createRequire} from "node:module";
import {resolve} from "node:path";
import {readFile} from "node:fs/promises";
const require = createRequire(new URL("../package-index/package.json", import.meta.url));
const {build} = require("esbuild");
const root = resolve(process.argv[2]);
await build({
  stdin: {
    contents: await readFile(new URL("./chains.js", import.meta.url), "utf8"),
    resolveDir: root,
    sourcefile: "chain-entry.js",
  },
  bundle: true,
  format: "esm",
  outfile: resolve(root, "chains.js"),
  plugins: [{
    name: "offline-pyjs",
    setup(build) {
      // pyjs ordinarily imports this URL at runtime. Both files belong
      // to the same integrity-checked package.
      build.onLoad({filter: /[/]dist[/]load-runtime\.js$/}, () => ({
        contents: 'export default () => import("../assets/wasm32/pyjs_runtime_browser.mjs")',
        resolveDir: resolve(root, "package/dist"),
      }));
    },
  }],
});
