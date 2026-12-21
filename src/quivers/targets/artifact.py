"""Requests and executable products at the checked-program boundary."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from quivers._atomic import atomic_output


@dataclass(frozen=True, slots=True)
class Export:
    """Request a specialization under a distinct external name.

    Parameters
    ----------
    name
        QVR computation name.
    static_arguments
        Complete NAME=TERM assignments, as in Program.compile_tensor.
    alias
        Optional name in the compiled interface.
    """

    name: str
    static_arguments: tuple[str, ...] = ()
    alias: str | None = None


@dataclass(frozen=True, slots=True)
class WasmArtifact:
    """Keep validated machine code and its generated interface together.

    Parameters
    ----------
    binary, manifest, loader, declarations
        Module bytes, JSON frame descriptions, ECMAScript module and types.
    """

    binary: bytes
    manifest: str
    loader: str
    declarations: str

    def write(self, path: Path) -> None:
        """Publish each file by atomic replacement, writing the loader last.

        Parameters
        ----------
        path
            Output name ending in .wasm. Siblings use .json, .mjs and .d.mts.

        Raises
        ------
        ValueError
            The output extension is ambiguous.
        """
        if path.suffix != ".wasm":
            raise ValueError("expected a .wasm output path")
        path.parent.mkdir(parents=True, exist_ok=True)
        for suffix, data in (
            (".wasm", self.binary),
            (".json", self.manifest.encode()),
            (".d.mts", self.declarations.encode()),
            (".mjs", self.loader.encode()),
        ):
            with atomic_output(path.with_suffix(suffix)) as tmp:
                tmp.write_bytes(data)


__all__ = ["Export", "WasmArtifact"]
