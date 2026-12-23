// Use pyjs's package installer for every interpreter. The all-at-once
// initializer keeps the download promises alive until all archives have
// been extracted. Release each large input before fetching the next one.
import initialize from "./package/dist/wasm32.js";

export async function startInterpreter({urls, archives, ...options}) {
  const runtime = await initialize(options);
  for (const url of urls) await runtime.installPackages([url]);
  for (const archive of archives) await runtime.unpackArchive(archive);
  runtime.runPython("import qvr_browser_stack");
  return runtime;
}
