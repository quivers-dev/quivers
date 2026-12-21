"""Link checked numerical kernels under the versioned wasm32 frame ABI."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict
from hashlib import sha256
import json
import re

from quivers.qiec._tensor_plan import TensorCompileError, TensorPlan
from quivers.qiec._tensor_records import Decision
from quivers.qiec.module import QiecModule
from quivers.targets._prepare import Prepared, prepare
from quivers.qiec.serialization import fingerprint
from quivers.targets.artifact import Export, WasmArtifact

from ._kernels import I, Region, fail, loop
from ._layout import MAX_BYTES, PAGE, Frame, input_frame, outputs
from ._loader import loader, declarations

ABI = "qvr.wasm32.f64.v1"
STATUS = {
    1: "invalid frame",
    2: "invalid Boolean",
    3: "index outside axis",
    4: "zero divisor",
    5: "negative square root",
}


def _guards(inputs: Frame, result: Frame, scratch: int) -> str:
    """Check caller-provided ranges before any memory access.

    Parameters
    ----------
    inputs, result, scratch
        Two packed layouts and the required scratch allocation.

    Returns
    -------
    str
        Bounds, alignment, disjointness and Boolean checks.
    """
    code = []
    capacity = "(i32.shl (memory.size) (i32.const 16))"
    ranges = []
    for frame, size in (("in", inputs.size), ("out", result.size), ("tmp", scratch)):
        if not size:
            continue
        ptr = f"(local.get ${frame})"
        # Subtract from a known capacity before adding to an untrusted offset.
        end = f"(i32.add {ptr} (i32.const {size}))"
        code.append(
            f"(if (i32.or (i32.and {ptr} (i32.const 7)) (i32.gt_u {ptr} (i32.sub {capacity} (i32.const {size})))) (then (return (i32.const 1))))"
        )
        for start, stop in ranges:
            code.append(
                f"(if (i32.and (i32.lt_u {ptr} {stop}) (i32.lt_u {start} {end})) (then (return (i32.const 1))))"
            )
        ranges.append((ptr, end))
    for i, v in enumerate(inputs.leaves):
        if v.kind == "truth":
            value = f"(i32.load8_u offset={v.offset} (i32.add (local.get $in) {I}))"
            code.append(
                loop("i", v.size, fail(f"(i32.gt_u {value} (i32.const 1))", i, 2))
            )
    return "".join(code)


class _Entry:
    """Share the frame interface across all branches of a specialization.

    Parameters
    ----------
    inputs, imports
        Parameter layout and the module's accumulating math requirements.
    """

    def __init__(self, inputs: Frame, imports: set[str]):
        self.inputs = inputs
        self.imports = imports
        self.result: Frame | None = None
        self.scratch = 0
        self.origins: list[str] = []

    def body(self, tree: TensorPlan | Decision) -> str:
        """Reuse scratch after each decision without evaluating an untaken arm.

        Parameters
        ----------
        tree
            Shared compiler plans.

        Returns
        -------
        str
            Structured control with a commit on each successful path.

        Raises
        ------
        TensorCompileError
            Branches disagree on the result interface.
        """
        plan = tree.test if isinstance(tree, Decision) else tree
        region = Region(plan, self.inputs, len(self.origins), self.imports)
        self.origins.extend(x.op for x in plan.nodes)
        self.scratch = max(self.scratch, region.layout.size)
        code = region.code()
        if isinstance(tree, Decision):
            test = region.get(plan.result, "(i32.const 0)")
            return (
                code
                + f"(if {test} (then {self.body(tree.yes)}) (else {self.body(tree.no)}))"
            )
        layout = Frame.pack((path, plan.nodes[i]) for path, i in outputs(plan))
        if self.result is not None and self.result != layout:
            raise TensorCompileError("incompatible branch outputs")
        self.result = layout
        return code + region.commit(layout)


def compile_wasm(
    module: QiecModule,
    exports: str | Export | Sequence[str | Export],
    *,
    max_memory: int = 256 * 1024 * 1024,
) -> WasmArtifact:
    """Compile a complete set of checked value exports into one Wasm module.

    Parameters
    ----------
    module, exports
        Checked program and closed specializations.
    max_memory
        Byte limit for the module, rounded down to whole Wasm pages.

    Returns
    -------
    WasmArtifact
        Validated module, interface, browser loader and declarations.

    Raises
    ------
    TensorCompileError
        A required effect, instruction or layout cannot be implemented.
    ImportError
        The optional Wasmtime assembler is missing.
    """
    if type(max_memory) is not int or not PAGE <= max_memory <= MAX_BYTES:
        raise TensorCompileError(
            f"max_memory must be between {PAGE} and {MAX_BYTES} bytes"
        )
    if isinstance(exports, (str, Export)):
        exports = (exports,)
    if not 1 <= len(exports) <= 128:
        raise TensorCompileError("expected 1 to 128 explicit exports")
    requests = tuple(Export(x) if isinstance(x, str) else x for x in exports)
    aliases = []
    for spec in requests:
        alias = spec.name if spec.alias is None else spec.alias
        if (
            not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]{0,127}", alias)
            or alias in ("memory", "__proto__")
            or alias in aliases
        ):
            raise TensorCompileError(f"invalid, reserved or duplicate export {alias!r}")
        aliases.append(alias)
    kernels = prepare(module, requests)
    return link(
        dict(zip(aliases, kernels, strict=True)), fingerprint(module), max_memory
    )


def link(kernels: dict[str, Prepared], source: str, max_memory: int) -> WasmArtifact:
    """Link verified numerical regions without access to QVR source or values.

    Parameters
    ----------
    kernels, source, max_memory
        Trusted export table, checked source identity and memory limit in bytes.

    Returns
    -------
    WasmArtifact
        A module callable with frames owned by the host or a residual evaluator.

    Raises
    ------
    ImportError
        The optional Wasmtime dependency is absent.
    TensorCompileError
        A specialization exceeds the profile's resource or operation limits.
    """
    try:
        import wasmtime
    except ImportError as exc:
        raise ImportError("install quivers[wasm] to compile WebAssembly") from exc
    imports: set[str] = set()
    entries = {}
    compiled = {}
    pages = 1
    text = []
    budget = 32 * 1024 * 1024
    for alias, kernel in kernels.items():
        key = id(kernel)
        try:
            if key not in compiled:
                symbol = f"$f{len(compiled)}"
                frame = input_frame(dict(kernel.roots), kernel.inputs)
                target = _Entry(frame, imports)
                code = target.body(kernel.tree)
                result = target.result
                assert result is not None
                needed = frame.size + result.size + target.scratch
                pages = max(pages, (needed + PAGE - 1) // PAGE)
                if pages > max_memory // PAGE:
                    raise TensorCompileError(
                        f"needs {needed} bytes, exceeds memory budget"
                    )
                text.append(f"""(func {symbol} (param $in i32) (param $out i32) (param $tmp i32) (result i32)
                    (local $i i32) (local $j i32) (local $k i32)
                    (local $acc f64) (local $peak f64) (local $total f64)
                    {_guards(frame, result, target.scratch)} {code} (i32.const 0))""")
                budget -= len(text[-1])
                if budget < 0:
                    raise TensorCompileError("WebAssembly instruction budget exceeded")
                metadata = dict(
                    name=kernel.name,
                    static=sorted(kernel.static),
                    module=kernel.origin.module,
                    line=kernel.origin.line,
                    column=kernel.origin.column,
                    inputs=asdict(frame),
                    outputs=asdict(result),
                    scratch=target.scratch,
                    instructions=target.origins,
                )
                compiled[key] = symbol, metadata
            symbol, metadata = compiled[key]
            entries[alias] = metadata
            text.append(f'(export "{alias}" (func {symbol}))')
        except TensorCompileError as exc:
            raise TensorCompileError(
                f"{alias} ({kernel.name}, {kernel.origin.module}:{kernel.origin.line}): {exc}"
            ) from exc
    math = sorted(imports)
    prelude = "".join(
        f'(import "math" "{op}" (func ${op} (param f64) (result f64)))' for op in math
    )
    wat = (
        f'(module {prelude}(memory (export "memory") {pages} {max_memory // PAGE})'
        + "".join(text)
        + ")"
    )
    if len(wat) > 32 * 1024 * 1024:
        raise TensorCompileError("WebAssembly instruction budget exceeded")
    binary = bytes(wasmtime.wat2wasm(wat))
    wasmtime.Module.validate(wasmtime.Engine(), binary)
    manifest = (
        json.dumps(
            dict(
                abi=ABI,
                source=source,
                sha256=sha256(binary).hexdigest(),
                pages=pages,
                maximum=max_memory // PAGE,
                imports=math,
                status=STATUS,
                exports=entries,
            ),
            sort_keys=True,
            ensure_ascii=True,
            separators=(",", ":"),
        )
        + "\n"
    )
    return WasmArtifact(binary, manifest, loader(manifest), declarations(manifest))
