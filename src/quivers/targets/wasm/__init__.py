"""Compile closed numerical computations into WebAssembly."""

from quivers.targets.artifact import Export, WasmArtifact
from ._module import compile_wasm

__all__ = ["Export", "WasmArtifact", "compile_wasm"]
