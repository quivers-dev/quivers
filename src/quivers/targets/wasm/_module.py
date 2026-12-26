"""Link checked numerical kernels under the versioned wasm32 frame ABI."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, replace
from hashlib import sha256
from importlib import import_module
import json
import re
import sys

from quivers.qiec._tensor_plan import TensorCompileError, TensorPlan
from quivers.qiec._tensor_records import Decision
from quivers.qiec.module import QiecModule, validate_module
from quivers.qiec.elimination import first_order_module
from quivers.targets._prepare import Prepared, prepare
from quivers.qiec.serialization import fingerprint
from quivers.targets.artifact import Export, WasmArtifact

from ._runtime import Machine
from . import _activations, _inference, _text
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
    6: "control budget exhausted",
    7: "runtime arena exhausted",
    8: "unhandled operation",
    9: "invalid resumption",
    10: "negative loop count",
    11: "expected positive scale or learning rate",
    12: "invalid log joint",
    13: "invalid seed or uniform draw",
    14: "no matching constructor branch",
    15: "invalid probability",
    16: "trace capacity exceeded",
    17: "no finite importance weight",
    18: "logarithm outside real domain",
    19: "reverse tape exhausted",
    20: "invalid UTF-8 or string capacity exceeded",
    21: "invalid scalar argument or integer overflow",
    22: "argument outside real domain",
    23: "no finite Gibbs conditional",
    24: "replay address or trace length mismatch",
    25: "replayed value outside sample support",
    26: "step size initialization out of range",
    27: "inverse mass must be positive definite",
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
        if v.kind == "string":
            code.append(
                _text.validate(
                    f"(i32.add (local.get $in) (i32.const {v.offset}))", v.size - 4
                )
            )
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

    kernels: dict[str, Prepared | Export] = {}
    cache = {}
    for spec in requests:
        if (
            type(spec.tape_bytes) is not int
            or not 8 <= spec.tape_bytes <= MAX_BYTES
            or spec.tape_bytes % 8
        ):
            raise TensorCompileError("expected aligned tape_bytes >= 8")
        if (
            type(spec.string_bytes) is not int
            or not 0 < spec.string_bytes <= MAX_BYTES - 8
        ):
            raise TensorCompileError("string_bytes must fit the wasm32 address limit")
        if (
            type(spec.address_capacity) is not int
            or not 0 < spec.address_capacity <= MAX_BYTES // 16
            or (spec.address_capacity != 4096 and spec.mode not in ("trace", "replay"))
        ):
            raise TensorCompileError(
                "address_capacity must be positive and applies only to trace and replay"
            )
        if (
            type(spec.trace_capacity) is not int
            or not 0 < spec.trace_capacity <= 0xFFFFFFFF
            or (spec.trace_capacity != 256 and spec.mode not in ("trace", "replay"))
        ):
            raise TensorCompileError(
                "trace_capacity must be positive and applies only to trace and replay"
            )
        if (
            type(spec.fuel) is not int
            or not 0 < spec.fuel <= 0xFFFFFFFF
            or type(spec.stack_bytes) is not int
            or spec.stack_bytes < 32
            or spec.stack_bytes % 8
        ):
            raise TensorCompileError(
                "expected positive wasm32 fuel and aligned stack_bytes >= 32"
            )
        if (
            type(spec.steps) is not int
            or not 1 <= spec.steps <= spec.fuel
            or (spec.mode not in _inference.ITERATIVE and spec.steps != 1)
        ):
            raise TensorCompileError(
                "steps must fit the budget and apply only to iterative inference"
            )
        if (
            type(spec.leapfrog_steps) is not int
            or spec.leapfrog_steps < 1
            or (spec.mode == "hmc" and spec.steps * spec.leapfrog_steps > spec.fuel)
            or (spec.mode != "hmc" and spec.leapfrog_steps != 5)
        ):
            raise TensorCompileError("leapfrog_steps must fit the HMC budget")
        if (
            type(spec.warmup) is not int
            or spec.warmup < 0
            or spec.mass_matrix not in ("identity", "diagonal", "dense")
            or (spec.mode != "nuts" and spec.mass_matrix != "diagonal")
            or spec.adaptation not in ("single", "windowed")
            or (spec.adaptation == "windowed" and not spec.warmup)
            or type(spec.max_tree_depth) is not int
            or not 1 <= spec.max_tree_depth <= 30
            or type(spec.target_accept) not in (int, float)
            or not 0 < spec.target_accept < 1
            or (
                spec.mode != "nuts"
                and (
                    spec.warmup
                    or spec.max_tree_depth != 10
                    or spec.target_accept != 0.8
                )
            )
            or (spec.mode == "nuts" and spec.steps + spec.warmup > spec.fuel)
        ):
            raise TensorCompileError("invalid NUTS adaptation or tree budget")
        if type(spec.unconstrained) is not bool or (
            spec.unconstrained
            and (
                spec.mode
                not in (
                    "joint",
                    "gibbs",
                    "gradient",
                    "fit",
                    "chain",
                    "transition",
                    "hmc",
                    "nuts",
                    "search",
                    "svi",
                )
                or not any(e.name == spec.name for e in module.entries)
            )
        ):
            raise TensorCompileError(
                "unconstrained coordinates require program inference"
            )
        if spec.condition and (
            spec.mode != "sample" or len(set(spec.condition)) != len(spec.condition)
        ):
            raise TensorCompileError(
                "condition requires distinct labels in sample mode"
            )
        if spec.mode not in ("auto", "runtime", "vjp", *_inference.MODES):
            raise TensorCompileError(f"unknown Wasm mode {spec.mode!r}")
    from quivers.targets._pullback import pullback

    lowering = [replace(s, mode="auto") if s.mode == "vjp" else s for s in requests]
    for alias, spec, kernel in zip(
        aliases, requests, prepare(module, lowering), strict=True
    ):
        if isinstance(kernel, Prepared):
            key = (id(kernel), spec.mode)
            if key not in cache:
                cache[key] = pullback(kernel) if spec.mode == "vjp" else kernel
        else:
            kernel = spec
            key = (
                spec.name,
                tuple(spec.static_arguments),
                spec.mode,
                spec.steps,
                spec.leapfrog_steps,
                spec.trace_capacity,
                spec.address_capacity,
                spec.string_bytes,
                spec.tape_bytes,
                spec.unconstrained,
                spec.warmup,
                spec.max_tree_depth,
                spec.target_accept,
                spec.adaptation,
                spec.mass_matrix,
                spec.fuel,
                spec.stack_bytes,
                tuple(spec.condition),
            )
            cache.setdefault(key, spec)
        kernels[alias] = cache[key]
    return link(kernels, module, max_memory)


def function(symbol: str, code: str, locals_: str = "") -> str:
    return f"""(func {symbol} (param $in i32) (param $out i32) (param $tmp i32) (result i32)
                    (local $i i32) (local $j i32) (local $k i32)
                    (local $acc f64) (local $peak f64) (local $total f64)
                    {locals_} {code} (i32.const 0))"""


def _assemble(wat: str) -> bytes:
    """Assemble with Wasmtime's wat crate and validate on the target engine."""
    if sys.platform == "emscripten":
        binary = bytes(import_module("_qvr_wat").wat2wasm(wat))
        if not import_module("js").WebAssembly.validate(
            import_module("pyjs").to_js(binary)
        ):
            raise ValueError("Browser rejected the generated WebAssembly module")
        return binary
    try:
        import wasmtime
    except ImportError as exc:
        raise ImportError("install quivers[wasm] to compile WebAssembly") from exc
    binary = bytes(wasmtime.wat2wasm(wat))
    wasmtime.Module.validate(wasmtime.Engine(), binary)
    return binary


def link(
    kernels: dict[str, Prepared | Export], module: QiecModule, max_memory: int
) -> WasmArtifact:
    """Link verified numerical regions and residual machine entries."""
    source = fingerprint(module)
    imports: set[str] = set()
    entries = {}
    compiled = {}
    pages = 1
    text = []
    budget = 32 * 1024 * 1024
    first_order = None
    declarations_by_name = {f.name: f for f in module.computations}
    for alias, kernel in kernels.items():
        decl = declarations_by_name[kernel.name]
        origin = decl.origin
        key = id(kernel)
        try:
            if key not in compiled:
                machine = None
                symbol = f"$f{len(compiled)}"
                if isinstance(kernel, Export):
                    static = kernel.static_arguments
                    driver = kernel.mode in _inference.MODES
                    builder = _inference.Driver if driver else Machine
                    machine = builder(module, kernel, symbol, imports)
                    try:
                        frame, result, scratch, code = machine.build()
                    except TensorCompileError:
                        # Higher-order and open-row calls may need QIEC's own
                        # closure conversion. Keep the caller's type intact.
                        if first_order is None:
                            first_order = first_order_module(module)
                        rewritten = next(
                            (
                                c
                                for c in first_order.computations
                                if c.name == kernel.name
                            ),
                            None,
                        )
                        if (
                            rewritten is None
                            or rewritten == decl
                            or rewritten.type != decl.type
                            or rewritten.parameters != decl.parameters
                        ):
                            raise
                        validate_module(first_order)
                        machine = builder(first_order, kernel, symbol, imports)
                        frame, result, scratch, code = machine.build()
                    origins = machine.origins
                    text.extend(machine.helpers)
                    locals_ = (
                        machine.locals
                        if isinstance(machine, Machine)
                        else machine.locals
                    )
                    mode = kernel.mode if driver or kernel.mode == "vjp" else "runtime"
                else:
                    origin = kernel.origin
                    static = kernel.static
                    frame = input_frame(dict(kernel.roots), kernel.inputs)
                    target = _Entry(frame, imports)
                    code = target.body(kernel.tree)
                    result = target.result
                    assert result is not None
                    scratch = target.scratch
                    origins = target.origins
                    locals_ = ""
                    mode = kernel.mode
                needed = frame.size + result.size + scratch
                pages = max(pages, (needed + PAGE - 1) // PAGE)
                if pages > max_memory // PAGE:
                    raise TensorCompileError(
                        f"needs {needed} bytes, exceeds memory budget"
                    )
                text.append(
                    function(symbol, _guards(frame, result, scratch) + code, locals_)
                )
                budget -= len(text[-1])
                if budget < 0:
                    raise TensorCompileError("WebAssembly instruction budget exceeded")
                metadata = dict(
                    name=kernel.name,
                    static=sorted(static),
                    module=origin.module,
                    line=origin.line,
                    column=origin.column,
                    inputs=asdict(frame),
                    outputs=asdict(result),
                    scratch=scratch,
                    mode=mode,
                    instructions=origins,
                    **(
                        dict(coordinates="unconstrained")
                        if isinstance(kernel, Export)
                        and (
                            kernel.unconstrained
                            or (
                                mode in ("svi", "nuts")
                                and any(e.name == kernel.name for e in module.entries)
                            )
                        )
                        else {}
                    ),
                    **(
                        dict(
                            events=machine.events,
                            fuel=kernel.fuel,
                            stack_bytes=kernel.stack_bytes,
                        )
                        if isinstance(kernel, Export)
                        and isinstance(machine, _inference.Driver)
                        and mode in ("trace", "importance", "replay")
                        else {}
                    ),
                    **(
                        dict(
                            fuel=kernel.fuel,
                            stack_bytes=kernel.stack_bytes,
                            **(
                                {"tape_bytes": kernel.tape_bytes}
                                if mode == "vjp"
                                else {}
                            ),
                        )
                        if isinstance(kernel, Export) and mode in ("runtime", "vjp")
                        else {}
                    ),
                    **(
                        dict(
                            steps=kernel.steps,
                            **(
                                dict(
                                    warmup=kernel.warmup,
                                    adaptation=kernel.adaptation,
                                    mass_matrix=kernel.mass_matrix,
                                    max_tree_depth=kernel.max_tree_depth,
                                    target_accept=kernel.target_accept,
                                    fuel=kernel.fuel,
                                )
                                if mode == "nuts"
                                else {}
                            ),
                            **(
                                {"leapfrog_steps": kernel.leapfrog_steps}
                                if mode == "hmc"
                                else {}
                            ),
                        )
                        if isinstance(kernel, Export) and mode in _inference.ITERATIVE
                        else {}
                    ),
                )
                compiled[key] = symbol, metadata
            symbol, metadata = compiled[key]
            entries[alias] = metadata
            text.append(f'(export "{alias}" (func {symbol}))')
        except TensorCompileError as exc:
            raise TensorCompileError(
                f"{alias} ({kernel.name}, {origin.module}:{origin.line}): {exc}"
            ) from exc
    if "_draw_gamma" in imports:
        from ._sampling import log_gamma_draw

        imports.remove("_draw_gamma")
        text.append(log_gamma_draw())
    for order in range(3):
        key = f"_gamma{order}"
        if key in imports:
            from ._gamma import kernel as gamma_kernel

            imports.remove(key)
            text.append(gamma_kernel(order))
    if "_gauss" in imports:
        imports.remove("_gauss")
        text.append(_activations.GAUSS)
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
    binary = _assemble(wat)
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
