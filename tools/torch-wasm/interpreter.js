// Use pyjs's package installer for every interpreter. The all-at-once
// initializer keeps the download promises alive until all archives have
// been extracted. Release each large input before fetching the next one.
import {workerFS} from "./workerfs.js";
import initialize from "./package/dist/wasm32.js";

// WORKERFS needs the file size at mount time and a Blob slice at read
// time. Defer slicing until a file is opened. In particular, a short
// read at EOF must never return a byte of the following file.
class FileRange {
  constructor(blob, start, end) {
    this.blob = blob;
    this.start = start;
    this.size = end - start;
  }

  slice(position, end) {
    return this.blob.slice(this.start + position, this.start + Math.min(this.size, end));
  }
}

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
  const parents = new Map();
  for (const [path, [start, end]] of Object.entries(sources.ranges)) {
    const slash = path.lastIndexOf("/");
    const parent = path.slice(0, slash);
    if (!parents.has(parent)) {
      fs.mkdirTree(parent);
      parents.set(parent, fs.lookupPath(parent, {follow: true}).node);
    }
    files.attach(parents.get(parent), path.slice(slash + 1),
                 new FileRange(sources.blob, start, end));
  }
  const modules = new WeakMap();
  const tableSlots = new WeakMap();
  fs.qvrTableSlots = module => tableSlots.get(module);
  fs.qvrModuleFor = path => {
    try {
      return modules.get(fs.lookupPath(path, {follow: true}).node.contents);
    } catch (error) {
      if (!(error instanceof fs.ErrnoError)) throw error;
    }
  };
  for (const {name, data, module} of libraries) {
    if (module) {
      modules.set(data, module);
      const [index] = WebAssembly.Module.customSections(module, "quivers.table.v1");
      if (index) tableSlots.set(module, new Uint32Array(index));
    }
    const path = "/" + name;
    fs.mkdirTree(path.slice(0, path.lastIndexOf("/")));
    fs.symlink(root + path, path);
  }
  return runtime;
}
