"""Requests and executable products at the checked-program boundary."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from quivers._atomic import atomic_output


ITERATIVE = ("chain", "fit", "hmc", "nuts", "svi", "search", "importance", "gibbs")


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
    mode
        Select automatic lowering, residual execution or a program driver.
    condition
        Sample labels replayed from position instead of drawing new values.
    steps
        Static number of transitions, particles or optimizer updates.
    trace_capacity
        Maximum number of scalar events in a trace.
    leapfrog_steps
        Number of leapfrog steps per Hamiltonian proposal.
    unconstrained
        Interpret program positions in unconstrained coordinates. SVI and NUTS always do so.
    warmup, max_tree_depth, target_accept
        Discarded adaptation iterations, doubling limit and target acceptance
        probability for NUTS. Set warmup to zero to fix the step size.
    mass_matrix
        NUTS metric structure, identity, diagonal or dense.
    adaptation
        NUTS warmup schedule, either single or windowed.
    string_bytes
        Maximum encoded UTF-8 bytes per string in a residual computation.
    address_capacity
        Maximum number of dynamic path components across all recorded events.
    tape_bytes
        Storage limit for the reverse sweep through residual control.
    fuel, stack_bytes
        Maximum control transfers and stack bytes for a residual call.
    """

    name: str
    static_arguments: tuple[str, ...] = ()
    alias: str | None = None
    mode: str = "auto"
    steps: int = 1
    fuel: int = 1_000_000
    stack_bytes: int = 1024 * 1024
    condition: tuple[str, ...] = ()
    leapfrog_steps: int = 5
    trace_capacity: int = 256
    tape_bytes: int = 1024 * 1024
    unconstrained: bool = False
    warmup: int = 0
    max_tree_depth: int = 10
    target_accept: float = 0.8
    address_capacity: int = 4096
    string_bytes: int = 4096
    adaptation: str = "single"
    mass_matrix: str = "diagonal"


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
