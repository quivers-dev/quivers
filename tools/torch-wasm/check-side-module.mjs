// Check the packaged DSO with the same WebAssembly API as the worker.
// The linker uses the dylink section to reserve memory and table slots.
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";

function inspect(path) {
  const module = new WebAssembly.Module(readFileSync(path));
  const metadata = WebAssembly.Module.customSections(module, "dylink.0");
  assert.equal(metadata.length, 1);
  const imports = WebAssembly.Module.imports(module).map(
    ({module, name, kind}) => JSON.stringify([module, name, kind])
  );
  const exports = WebAssembly.Module.exports(module).map(
    ({name, kind}) => JSON.stringify([name, kind])
  );
  return {metadata, imports: new Set(imports), exports: new Set(exports)};
}

const original = inspect(process.argv[2]);
const compact = inspect(process.argv[3]);
assert.deepEqual(compact.metadata, original.metadata);
assert.deepEqual(compact.exports, original.exports);
for (const symbol of compact.imports) {
  assert(original.imports.has(symbol), "Unexpected DSO import " + symbol);
}
