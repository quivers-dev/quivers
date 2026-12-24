"""Mount immutable libraries using the Emscripten SDK's own WORKERFS."""

import gzip
import hashlib
import json
from pathlib import Path
import shutil
from typing import BinaryIO


def bundle_filesystem(out: Path) -> None:
    """Bind the SDK library to the current pyjs instance's filesystem."""
    compiler = shutil.which("emcc")
    if not compiler:
        raise FileNotFoundError("emcc")
    sdk = Path(compiler).resolve().parent
    source = (sdk / "src/lib/libworkerfs.js").read_text()
    license = source[: source.index("#if")]
    implementation = source.split("  $WORKERFS: ", 1)[1].rsplit("\n  },\n});", 1)
    if len(implementation) != 2:
        raise ValueError("Review the Emscripten WORKERFS module")
    # pyjs exposes FS but omits this optional backend. Keep the actual mount,
    # node and stream operations from the same SDK that links the extensions.
    (out / "workerfs.js").write_text(
        license
        + """
export function workerFS(runtime) {
  const FS = runtime.FS;
  const ENVIRONMENT_IS_WORKER = typeof FileReaderSync === "function";
  const assert = value => { if (!value) throw Error("WORKERFS requires a dedicated worker"); };
  const WORKERFS_DIR_MODE = 0o40777, WORKERFS_FILE_MODE = 0o100777;
  const SEEK_CUR = 1, SEEK_END = 2;
  const [ENOENT, EPERM, EIO, EINVAL] = ["ENOENT","EPERM","EIO","EINVAL"].map(
    name => runtime.runPython('__import__("errno").' + name)
  );
  const WORKERFS = """
        + implementation[0]
        + """
  };
  WORKERFS.attach = (parent, name, blob) =>
    WORKERFS.createNode(parent, name, WORKERFS_FILE_MODE, 0, blob);
  return WORKERFS;
}
"""
    )
    shutil.copyfile(sdk / "LICENSE", out / "workerfs.LICENSE")


def adapt_linker(glue: Path) -> None:
    """Pass precompiled DSOs to the SDK linker, without caching mutable paths."""
    data = glue.read_bytes()
    expected = "c00778715e40441d4ca545cb721fe4c011233dd8353bb57be4bb751878b65359"
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Review pyjs dlopen and struct dso before updating")
    source = data.decode()
    # loadWebAssemblyModule already accepts WebAssembly.Module. The synchronous
    # FS branch normally reads a Blob into a second, temporary Uint8Array.
    # Key by the actual WORKERFS contents. A replaced file takes the normal path.
    read = 'var libData=FS.readFile(f,{encoding:"binary"})'
    copy = "var libData=HEAP8.slice(data,data+dataSize)"
    # libc retains file_data for late pthread dlopen synchronization. Each
    # Quivers worker owns its interpreter and has no pthreads. Once the sync
    # loader returns, no other thread can use these bytes (dynlink.c, 7.0.2).
    load = "return dlopenInternal(handle,{loadAsync:false})"
    table = "updateTableMap(tableBase,metadata.tableSize);"
    lookup = "wasmTableMirror[funcPtr]=func=wasmTable.get(funcPtr)"
    if any(source.count(part) != 1 for part in (read, copy, load, table, lookup)):
        raise ValueError("Unexpected pyjs dynamic linker")
    # dlopen by path may have read the file into linear memory already.
    # Synchronous compilation consumes the view before a dependency can grow
    # that memory. Keep the SDK's snapshot for asynchronous loads.
    source = (
        source.replace(
            copy,
            """var libData=flags.loadAsync?HEAP8.slice(data,data+dataSize):
        FS.qvrModuleFor?.(libName)??new WebAssembly.Module(HEAPU8.subarray(data,data+dataSize))""",
        )
        .replace(
            read, 'var libData=FS.qvrModuleFor?.(f)??FS.readFile(f,{encoding:"binary"})'
        )
        .replace(
            load,
            """try { return dlopenInternal(handle,{loadAsync:false}) }
        finally {
          if (HEAPU8.buffer instanceof ArrayBuffer) {
            const index=(handle+28)>>>2;
            const data=HEAPU32[index];
            if (data && HEAPU32[index+1]) {
              HEAPU32[index]=HEAPU32[index+1]=0;
              _free(data);
            }
          }
        }""",
        )
    )
    # Only the exact precompiled module carries an index. Keep the SDK
    # fallback for all other layouts. Emscripten's reverse lookup must
    # still see private function pointers handed to JS as callbacks.
    source = source.replace(
        table,
        """const slots=FS.qvrTableSlots?.(module);
        if (slots && slots[0]===metadata.tableSize && functionsInTableMap) {
          for(let i=1;i<slots.length;i++) {
            const slot=tableBase+slots[i];
            const fn=getWasmTableEntry(slot);
            if(fn) functionsInTableMap.set(fn,slot);
          }
        } else { updateTableMap(tableBase,metadata.tableSize); }""",
    ).replace(
        lookup,
        lookup
        + ";if(func && functionsInTableMap && !functionsInTableMap.has(func))functionsInTableMap.set(func,funcPtr)",
    )
    # Every dlopen checks the entire global offset table. Iterate the
    # same own keys without allocating one key/value array per symbol.
    entries = "for(var[symName,entry]of Object.entries(GOT)){"
    if source.count(entries) != 1:
        raise ValueError("Review the SDK undefined-symbol check")
    source = source.replace(
        entries,
        "for(var symName in GOT){if(!Object.hasOwn(GOT,symName))continue;var entry=GOT[symName];",
    )
    glue.write_text(source)


class WorkerFiles:
    """Write large side modules as standalone compressed browser assets."""

    def __init__(self, out: Path):
        self.out = out
        self.files: dict[str, str] = {}
        self.sources: dict[str, tuple[int, int]] = {}
        self.offset = 0

    def source(self, name: str, data: BinaryIO) -> None:
        """Concatenate installed sources for random access via Blob.slice."""
        if not name.startswith("/") or ".." in Path(name).parts or name in self.sources:
            raise ValueError(f"Invalid worker source path {name}")
        start = self.offset
        with (self.out / "sources.bin").open("ab" if start else "wb") as stream:
            shutil.copyfileobj(data, stream)
            self.offset = stream.tell()
        self.sources[name] = start, self.offset

    def store(self, name: str, data: BinaryIO) -> None:
        """Record an absolute destination in the worker's POSIX filesystem."""
        path = Path(name)
        if not path.is_absolute() or ".." in path.parts or name in self.files:
            raise ValueError(f"Invalid worker library path {name}")
        filename = f"module-{len(self.files)}.bin"
        with gzip.GzipFile(
            self.out / filename, "wb", compresslevel=5, mtime=0
        ) as stream:
            shutil.copyfileobj(data, stream)
        self.files[name] = filename

    def finish(self) -> None:
        """Publish the mapping only when every archive is complete."""
        if self.sources:
            path = self.out / "sources.bin"
            with (
                path.open("rb") as sources,
                gzip.GzipFile(
                    self.out / "sources.bin.gz", "wb", compresslevel=5, mtime=0
                ) as stream,
            ):
                shutil.copyfileobj(sources, stream)
            path.unlink()
        (self.out / "sources.json").write_text(json.dumps(self.sources))
        (self.out / "modules.json").write_text(json.dumps(self.files))
