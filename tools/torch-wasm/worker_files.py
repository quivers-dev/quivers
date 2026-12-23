"""Mount immutable libraries using the Emscripten SDK's own WORKERFS."""

import gzip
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
        + "\n  };\n  return WORKERFS;\n}\n"
    )
    shutil.copyfile(sdk / "LICENSE", out / "workerfs.LICENSE")


class WorkerFiles:
    """Write large side modules as standalone compressed browser assets."""

    def __init__(self, out: Path):
        self.out = out
        self.files: dict[str, str] = {}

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
        (self.out / "modules.json").write_text(json.dumps(self.files))
