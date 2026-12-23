// Use pyjs's package installer for every interpreter. The all-at-once
// initializer keeps the download promises alive until all archives have
// been extracted. Release each large input before fetching the next one.
import {workerFS} from "./workerfs.js";
import initialize from "./package/dist/wasm32.js";

export async function startInterpreter({urls, archives, sources, libraries, ...options}) {
  const runtime = await initialize(options);
  // A .pyc in this worker would duplicate the live code and disappear on exit.
  runtime.runPython('import sys; sys.dont_write_bytecode = True');
  for (const url of urls) await runtime.installPackages([url]);
  for (const archive of archives) await runtime.unpackArchive(archive);
  const fs = runtime.FS;
  const root = "/qvr-libraries";
  fs.mkdir(root);
  const files = workerFS(runtime);
  fs.mount(files, {blobs: libraries}, root);
  // Source paths must resolve inside their packages. Leave directories
  // writable so additional archives can still extend installed packages.
  for (const [path, [start, end]] of Object.entries(sources.ranges)) {
    const slash = path.lastIndexOf("/");
    const parent = path.slice(0, slash);
    fs.mkdirTree(parent);
    files.attach(fs.lookupPath(parent, {follow: true}).node,
                 path.slice(slash + 1), sources.blob.slice(start, end));
  }
  const modules = new WeakMap();
  fs.qvrModuleFor = path => {
    try {
      return modules.get(fs.lookupPath(path, {follow: true}).node.contents);
    } catch (error) {
      if (!(error instanceof fs.ErrnoError)) throw error;
    }
  };
  for (const {name, data, module} of libraries) {
    if (module) modules.set(data, module);
    const path = "/" + name;
    fs.mkdirTree(path.slice(0, path.lastIndexOf("/")));
    fs.symlink(root + path, path);
  }
  return runtime;
}
