// Use pyjs's package installer for every interpreter. The all-at-once
// initializer keeps the download promises alive until all archives have
// been extracted. Release each large input before fetching the next one.
import {workerFS} from "./workerfs.js";
import initialize from "./package/dist/wasm32.js";

export async function startInterpreter({urls, archives, libraries, ...options}) {
  const runtime = await initialize(options);
  for (const url of urls) await runtime.installPackages([url]);
  for (const archive of archives) await runtime.unpackArchive(archive);
  const fs = runtime.FS;
  const root = "/qvr-libraries";
  fs.mkdir(root);
  fs.mount(workerFS(runtime), {blobs: libraries}, root);
  for (const {name} of libraries) {
    const path = "/" + name;
    fs.mkdirTree(path.slice(0, path.lastIndexOf("/")));
    fs.symlink(root + path, path);
  }
  return runtime;
}
