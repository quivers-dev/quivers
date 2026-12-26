"""Emit structured WebAssembly loops over one verified numerical region.

Only static dimensions, value numbers, and compiler-selected operators occur
in the text. User names and source strings stay outside the instruction stream.
"""

from __future__ import annotations

from math import prod, sqrt

from quivers.qiec._tensor_plan import (
    ACTIVATIONS,
    COMPARISONS,
    TRANSCENDENTAL,
    Shape,
    TensorCompileError,
    TensorPlan,
)

from ._activations import activation
from ._layout import WIDTH, Frame, Layout, outputs

I = "(local.get $i)"
J = "(local.get $j)"
K = "(local.get $k)"
ACC = "(local.get $acc)"
PEAK = "(local.get $peak)"
TOTAL = "(local.get $total)"
LOAD = {"real": "f64.load", "integer": "i64.load", "truth": "i32.load8_u"}
STORE = {"real": "f64.store", "integer": "i64.store", "truth": "i32.store8"}
BINARY = {
    "mul_real": "f64.mul",
    "add_real": "f64.add",
    "sub_real": "f64.sub",
    **{op: "f64." + op[:2] for op in COMPARISONS},
    "host:and": "i32.and",
    "host:or": "i32.or",
    "host:eq_int": "i64.eq",
    "host:ne_int": "i64.ne",
    "host:sub_int": "i64.sub",
    "host:add_int": "i64.add",
    "host:gt_int": "i64.gt_s",
    "host:ge_int": "i64.ge_s",
    "host:lt_int": "i64.lt_s",
    "host:le_int": "i64.le_s",
}


def loop(var: str, count: int, body: str) -> str:
    """Emit a positive, statically bounded counted loop.

    Parameters
    ----------
    var, count, body
        Local name, trip count and instruction sequence.

    Returns
    -------
    str
        Structured loop with the index initially zero.
    """
    return f"""(local.set ${var} (i32.const 0))
    (loop {body}
      (br_if 0 (i32.lt_u (local.tee ${var} (i32.add (local.get ${var}) (i32.const 1))) (i32.const {count}))))"""


def category_draw(width, mass, dst, uniform_value):
    """Invert a checked row of probabilities with one uniform draw."""
    step = f"""(local.set $acc (f64.add (local.get $acc) {mass}))
             (if (i32.eqz (f64.ge (local.get $acc) (f64.const 0))) (then (return (i32.const 15))))
             (if (f64.lt (local.get $total) (local.get $acc))
                (then (i64.store {dst} (i64.extend_i32_u (local.get $j))) (br $selected)))"""
    draw = f"""(local.set $total {uniform_value})(local.set $acc (f64.const 0))
        (i64.store {dst} (i64.const {width - 1}))
        (block $selected {loop("j", width, step)})"""
    return draw


def stride(index: str, width: int, col: str = "") -> str:
    """Compute a linear offset from an outer and inner index.

    Parameters
    ----------
    index, width, col
        Outer index, inner stride and optional inner index.

    Returns
    -------
    str
        Flattened index.
    """
    base = index if width == 1 else f"(i32.mul {index} (i32.const {width}))"
    return f"(i32.add {base} {col})" if col else base


def axis(index: str, inner: int, width: int) -> str:
    """Recover an axis from a flattened index.

    Parameters
    ----------
    index, inner, width
        Index expression, trailing extent and selected extent.

    Returns
    -------
    str
        Unsigned coordinate.
    """
    if width == 1:
        return "(i32.const 0)"
    if inner != 1:
        index = f"(i32.div_u {index} (i32.const {inner}))"
    return f"(i32.rem_u {index} (i32.const {width}))"


def broadcast(index: str, dest: Shape, src: Shape) -> str:
    """Map an output index back to a broadcast operand.

    Parameters
    ----------
    index, dest, src
        Linear index and the two verified shapes.

    Returns
    -------
    str
        Source index after dropping expanded axes.
    """
    if src == dest:
        return index
    if not src:
        return "(i32.const 0)"
    if dest[-len(src) :] == src:
        return axis(index, 1, prod(src))
    result = "(i32.const 0)"
    for n, d in enumerate(src, start=len(dest) - len(src)):
        if d != 1:
            result = stride(result, d, axis(index, prod(dest[n + 1 :]), d))
    return result


def fail(test: str, node: int, status: int) -> str:
    """Return before copying any output if a guard fails.

    Parameters
    ----------
    test, node, status
        Failure predicate, origin number and failure class.

    Returns
    -------
    str
        Conditional exit, with zero reserved for success.
    """
    return f"(if {test} (then (return (i32.const {((node + 1) << 8) | status}))))"


def logarithm(op: str, x: str) -> str:
    """Handle the endpoint in Wasm so a host log never sees zero mass."""
    bound = -1 if op == "log1p" else 0
    return f"(if (result f64) (f64.eq {x} (f64.const {bound})) (then (f64.const -inf)) (else (call ${op} {x})))"


class Region:
    """Generate code for a single selected path.

    Parameters
    ----------
    plan, inputs, base, imports
        Verified operations, input slots, first diagnostic ID and math imports.
    """

    def __init__(self, plan: TensorPlan, inputs: Frame, base: int, imports: set[str]):
        self.plan = plan
        self.nodes = plan.nodes
        self.inputs = inputs
        self.base = base
        self.layout = Layout.allocate(plan)
        self.imports = imports

    def pointer(self, n: int, index: str = "") -> str:
        """Locate an input or a scratch value.

        Parameters
        ----------
        n, index
            Value number and optional element offset.

        Returns
        -------
        str
            Absolute address in linear memory.
        """
        if n < self.plan.input_count:
            frame, offset = "in", self.inputs.leaves[n].offset
        else:
            frame, offset = "tmp", self.layout.slots[n]
        addr = f"(i32.add (local.get ${frame}) (i32.const {offset}))"
        if index:
            addr = f"(i32.add {addr} {stride(index, WIDTH[self.nodes[n].kind])})"
        return addr

    def get(self, n: int, index: str = I) -> str:
        """Read one packed element.

        Parameters
        ----------
        n, index
            Operand number and element index.

        Returns
        -------
        str
            Load of the correct scalar type.
        """
        return f"({LOAD[self.nodes[n].kind]} {self.pointer(n, index)})"

    def put(self, n: int, value: str, index: str = I) -> str:
        """Store one computed element.

        Parameters
        ----------
        n, value, index
            Result number, scalar computation and element index.

        Returns
        -------
        str
            Typed store into scratch.
        """
        return f"({STORE[self.nodes[n].kind]} {self.pointer(n, index)} {value})"

    def element(self, n: int, args: tuple[int, ...]) -> str:
        """Emit one pointwise or indexing operation at a time.

        Parameters
        ----------
        n, args
            Result and scheduled operands.

        Returns
        -------
        str
            Guards followed by a store for each result element.

        Raises
        ------
        TensorCompileError
            The target lacks an implementation for this instruction.
        """
        x = self.nodes[n]
        op = x.op
        check = ""
        a = args[0] if args else 0
        shape = self.nodes[a].shape
        at = self.get
        if op == "range":
            value = f"(i64.extend_i32_u {I})"
        elif op == "category_draw":
            width = shape[-1]
            row = broadcast(I, x.shape, shape[:-1])
            mass = at(a, stride(row, width, J))
            return loop(
                "i",
                prod(x.shape),
                category_draw(width, mass, self.pointer(n, I), at(args[1])),
            )
        elif op == "log_odds":
            self.imports.add("log")
            p = at(a)
            value = f"(call $log (f64.div {p} (f64.sub (f64.const 1) {p})))"
        elif op == "gather":
            index = at(args[1], "(i32.const 0)")
            check = fail(f"(i64.ge_u {index} (i64.const {shape[0]}))", self.base + n, 3)
            value = at(a, stride(f"(i32.wrap_i64 {index})", prod(shape[1:]), I))
        elif op == "log_weights":
            self.imports.add("log")
            check = fail(
                f"(i32.eqz (i32.and (f64.ge {at(a)} (f64.const 0)) (f64.lt {at(a)} (f64.const inf))))",
                self.base + n,
                15,
            )
            value = logarithm("log", at(a))
        elif op in ("lgamma", "digamma", "trigamma"):
            order = ("lgamma", "digamma", "trigamma").index(op)
            self.imports.update(
                ("log", "tan" if order == 1 else "sin", f"_gamma{order}")
            )
            if order == 1:
                check = fail(
                    f"(i32.and (f64.lt {at(a)} (f64.const 0)) (f64.eq {at(a)} (f64.trunc {at(a)})))",
                    self.base + n,
                    22,
                )
            value = f"(call $gamma{order} {at(a)})"
        elif op == "positive_log":
            self.imports.add("log")
            check = fail(f"(i32.eqz (f64.gt {at(a)} (f64.const 0)))", self.base + n, 11)
            value = f"(call $log {at(a)})"
        elif op == "fill_metadata":
            value = at(a, "(i32.const 0)")
        elif op == "slice_first":
            offset = int(x.number) * prod(shape[1:])
            value = at(a, f"(i32.add {I} (i32.const {offset}))")
        elif op == "concat_first":
            pivot = prod(shape)
            kind = {"truth": "i32", "real": "f64", "integer": "i64"}[x.kind]
            right = at(args[1], f"(i32.sub {I} (i32.const {pivot}))")
            value = f"(if (result {kind}) (i32.lt_u {I} (i32.const {pivot})) (then {at(a)}) (else {right}))"
        elif op == "literal" or op == "structure:fill":
            if x.kind == "integer":
                value = f"(i64.const {x.number})"
            elif x.kind == "truth":
                value = f"(i32.const {int(x.number)})"
            else:
                value = f"(f64.const {float(x.number).hex()})"
        elif op in ("copy", "column", "structure:row", "expand_bank", "reshape"):
            value = at(a)
        elif op == "structure:mask":
            value = at(args[1])
        elif op == "structure:write":
            _, slot, item = args
            dim = int(x.number)
            tail = prod(shape[dim + 1 :])
            selected = axis(I, tail, shape[dim])
            pos = stride(
                f"(i32.div_u {I} (i32.const {shape[dim] * tail}))",
                tail,
                axis(I, 1, tail),
            )
            value = f"(select {at(item, pos)} {at(a)} (i64.eq (i64.extend_i32_u {selected}) {at(slot, '(i32.const 0)')}))"
        elif op == "fixed_column":
            value = at(a, stride(I, shape[1], f"(i32.const {x.number})"))
        elif op == "transpose":
            rows, cols = shape[-2:]
            block = f"(i32.div_u {I} (i32.const {rows * cols}))"
            value = at(
                a,
                stride(
                    stride(block, rows, axis(I, 1, rows)), cols, axis(I, rows, cols)
                ),
            )
        elif op in ("select_rows", "select_columns", "mapped_select"):
            dim = 0 if op == "select_rows" else 1
            tail = prod(shape[dim + 1 :])
            width = 1 if op == "select_columns" else self.nodes[args[1]].shape[0]
            index = at(args[1], I if op == "select_columns" else axis(I, tail, width))
            check = fail(
                f"(i64.ge_u {index} (i64.const {shape[dim]}))", self.base + n, 3
            )
            outer = f"(i32.div_u {I} (i32.const {width * tail}))"
            row = stride(outer, shape[dim], f"(i32.wrap_i64 {index})")
            value = at(a, stride(row, tail, axis(I, 1, tail)))
        else:
            values = [at(v, broadcast(I, x.shape, self.nodes[v].shape)) for v in args]
            u = values[0] if values else f"(f64.const {float(x.number).hex()})"
            if op in BINARY:
                value = f"({BINARY[op]} {u} {values[1]})"
            elif op in ("select_real", "host:select_int"):
                value = f"(select {values[1]} {values[2]} {u})"
            elif op == "host:not":
                value = f"(i32.eqz {u})"
            elif op in ("div_real", "masked_softmax"):
                if op == "div_real":
                    check = fail(
                        f"(f64.eq {values[1]} (f64.const 0))", self.base + n, 4
                    )
                value = f"(f64.div {u} {values[1]})"
            elif op in ("sqrt", "literal_sqrt"):
                check = fail(f"(f64.lt {u} (f64.const 0))", self.base + n, 5)
                value = f"(f64.sqrt {u})"
            elif op == "bernoulli_log_prob":
                self.imports.update(("log", "log1p"))
                p = values[1]
                check = fail(
                    f"(i32.eqz (i32.and (f64.ge {p} (f64.const 0)) (f64.le {p} (f64.const 1))))",
                    self.base + n,
                    15,
                )
                yes = logarithm("log", p)
                no = logarithm("log1p", f"(f64.neg {p})")
                value = f"(if (result f64) {u} (then {yes}) (else {no}))"
            elif op in ("min_real", "max_real"):
                # QVR routes ties to the first operand, including signed zero.
                test = "le" if op == "min_real" else "ge"
                value = f"(select {u} {values[1]} (f64.{test} {u} {values[1]}))"
            elif op in ("reciprocal", "rsqrt"):
                check = fail(f"(f64.eq {u} (f64.const 0))", self.base + n, 4)
                if op == "rsqrt":
                    check += fail(f"(f64.lt {u} (f64.const 0))", self.base + n, 5)
                    u = f"(f64.sqrt {u})"
                value = f"(f64.div (f64.const 1) {u})"
            elif op in ("floor", "round", "ceil", "trunc"):
                name = "nearest" if op == "round" else op
                value = f"(f64.{name} {u})"
            elif op == "square":
                value = f"(f64.mul {u} {u})"
            elif op == "sign":
                value = f"(select (f64.copysign (f64.const 1) {u}) (f64.const 0) (f64.gt (f64.abs {u}) (f64.const 0)))"
            elif op in ACTIVATIONS or op in ("erf", "erfc"):
                value = activation(op, u, self.imports)
            elif op in TRANSCENDENTAL:
                self.imports.add(op)
                value = f"(call ${op} {u})"
                if op in ("asin", "acos", "atanh"):
                    check = fail(
                        f"(f64.gt (f64.abs {u}) (f64.const 1))", self.base + n, 22
                    )
                elif op in ("log2", "log10", "acosh"):
                    bound = int(op == "acosh")
                    check = fail(f"(f64.lt {u} (f64.const {bound}))", self.base + n, 22)
                    if not bound:
                        value = logarithm(op, u)
                elif op in ("sin", "cos", "tan"):
                    check = fail(
                        f"(f64.eq (f64.abs {u}) (f64.const inf))", self.base + n, 22
                    )
                if op == "atanh":
                    value = f"(if (result f64) (f64.eq (f64.abs {u}) (f64.const 1)) (then (f64.copysign (f64.const inf) {u})) (else {value}))"
            elif op in ("abs", "abs_real"):
                value = f"(f64.abs {u})"
            elif op in ("log", "log1p"):
                self.imports.add(op)
                bound = -1 if op == "log1p" else 0
                check = fail(f"(f64.lt {u} (f64.const {bound}))", self.base + n, 18)
                value = logarithm(op, u)
            elif op == "neg_real":
                value = f"(f64.neg {u})"
            elif op == "relu":
                value = f"(select (f64.const 0) {u} (f64.lt {u} (f64.const 0)))"
            elif op in ("exp", "sigmoid", "softplus"):
                self.imports.add("exp")
                value = f"(call $exp {u})"
                if op == "sigmoid":
                    # Keep exp's argument nonpositive on both branches.
                    check = f"(local.set $acc (call $exp (f64.neg (f64.abs {u}))))"
                    numerator = (
                        f"(select {ACC} (f64.const 1) (f64.lt {u} (f64.const 0)))"
                    )
                    value = f"(f64.div {numerator} (f64.add (f64.const 1) {ACC}))"
                if op == "softplus":
                    self.imports.add("log1p")
                    value = f"(if (result f64) (f64.gt {u} (f64.const 20)) (then {u}) (else (call $log1p {value})))"
            else:
                raise TensorCompileError(f"no wasm kernel at instruction {n} ({op})")
        return loop("i", prod(x.shape), check + self.put(n, value))

    def contraction(self, n: int, a: int, b: int) -> str:
        """Emit a batched matrix product with singleton batch expansion.

        Parameters
        ----------
        n, a, b
            Result, left and right value numbers.

        Returns
        -------
        str
            Output loop and inner dot product.
        """
        shape = self.nodes[n].shape
        left, right = self.nodes[a].shape, self.nodes[b].shape
        rows, cols = shape[-2:]
        width = left[-1]
        batch = f"(i32.div_u {I} (i32.const {rows * cols}))"
        outer = broadcast(batch, shape[:-2], left[:-2])
        row = stride(outer, rows, axis(I, cols, rows))
        bank = broadcast(batch, shape[:-2], right[:-2])
        x = self.get(a, stride(row, width, K))
        y = self.get(b, stride(stride(bank, width, K), cols, axis(I, 1, cols)))
        dot = loop("k", width, f"(local.set $acc (f64.add {ACC} (f64.mul {x} {y})))")
        return loop(
            "i", prod(shape), f"(local.set $acc (f64.const 0)){dot}" + self.put(n, ACC)
        )

    def reduction(self, n: int, a: int) -> str:
        """Reduce the specified axis in increasing coordinate order.

        Parameters
        ----------
        n, a
            Result and operand value numbers.

        Returns
        -------
        str
            One accumulator per output element.
        """
        x = self.nodes[n]
        shape = self.nodes[a].shape
        dim = {"mapped_sum": 1, "sum_first": 0}.get(x.op, len(shape) - 1)
        width = shape[dim]
        tail = prod(shape[dim + 1 :])
        outer = f"(i32.div_u {I} (i32.const {tail}))"
        value = self.get(a, stride(stride(outer, width, K), tail, axis(I, 1, tail)))
        op, init = {"amin": ("min", "inf"), "amax": ("max", "-inf")}.get(
            x.op, ("add", "0")
        )
        run = loop("k", width, f"(local.set $acc (f64.{op} {ACC} {value}))")
        result = f"(f64.div {ACC} (f64.const {width}))" if x.op == "mean" else ACC
        return loop(
            "i",
            prod(x.shape),
            f"(local.set $acc (f64.const {init})){run}" + self.put(n, result),
        )

    def normalize(self, n: int, args: tuple[int, ...]) -> str:
        """Normalize each row using a shared accumulator.

        Parameters
        ----------
        n, args
            Output and source with optional gain.

        Returns
        -------
        str
            RMS normalization, softmax or log softmax.
        """
        x = self.nodes[n]
        width = x.shape[-1]
        index = stride(I, width, J)
        v = self.get(args[0], index)
        if x.op in ("rms", "mapped_rms"):
            body = "(local.set $total (f64.const 0))" + loop(
                "j", width, f"(local.set $total (f64.add {TOTAL} (f64.mul {v} {v})))"
            )
            body += f"(local.set $total (f64.sqrt (f64.add (f64.div {TOTAL} (f64.const {width})) (f64.const {float(x.number).hex()}))))"
            out = f"(f64.div {v} {TOTAL})"
            if len(args) == 2:
                out = f"(f64.mul {out} {self.get(args[1], J)})"
        else:
            self.imports.add("exp")
            body = "(local.set $peak (f64.const -inf))" + loop(
                "j", width, f"(local.set $peak (f64.max {PEAK} {v}))"
            )
            if self.nodes[args[0]].op == "log_weights":
                body += fail(f"(f64.eq {PEAK} (f64.const -inf))", self.base + n, 15)
            diff = f"(f64.sub {v} {PEAK})"
            mass = f"(call $exp {diff})"
            body += "(local.set $total (f64.const 0))" + loop(
                "j", width, f"(local.set $total (f64.add {TOTAL} {mass}))"
            )
            if x.op == "log_softmax_axis":
                self.imports.add("log")
                body += f"(local.set $total (call $log {TOTAL}))"
                out = f"(f64.sub {diff} {TOTAL})"
            else:
                out = f"(f64.div {mass} {TOTAL})"
        return loop(
            "i", prod(x.shape[:-1]), body + loop("j", width, self.put(n, out, index))
        )

    def attention(self, n: int, args: tuple[int, ...]) -> str:
        """Use one score row per query, including fully masked queries.

        Parameters
        ----------
        n, args
            Result, queries, keys, values and an optional visibility mask.

        Returns
        -------
        str
            Scaled dot products, stable normalization and value readout.
        """
        self.imports.add("exp")
        q, k, v, *mask = args
        shape = self.nodes[q].shape
        rows, width = shape[-2:]
        keys = self.nodes[k].shape[-2]
        cols = self.nodes[v].shape[-1]
        bank = f"(i32.div_u {I} (i32.const {rows}))"
        key = stride(bank, keys, J)
        left = self.get(q, stride(I, width, K))
        right = self.get(k, stride(key, width, K))
        slot = f"(i32.add (local.get $tmp) {stride(J, 8)})"
        store = f"f64.store offset={self.layout.work} {slot}"
        score = f"(f64.load offset={self.layout.work} {slot})"
        dot = loop(
            "k", width, f"(local.set $acc (f64.add {ACC} (f64.mul {left} {right})))"
        )
        body = loop(
            "j",
            keys,
            f"(local.set $acc (f64.const 0)){dot}({store} (f64.div {ACC} (f64.const {sqrt(width).hex()})))",
        )
        peak = score
        mass = f"(call $exp (f64.sub {score} {PEAK}))"
        if mask:
            test = self.get(
                mask[0],
                broadcast(
                    stride(I, keys, J), (*shape[:-1], keys), self.nodes[mask[0]].shape
                ),
            )
            body += "(local.set $acc (f64.const inf))" + loop(
                "j", keys, f"(local.set $acc (f64.min {ACC} {score}))"
            )
            peak = f"(select {score} {ACC} {test})"
            mass = f"(if (result f64) {test} (then {mass}) (else (f64.const 0)))"
        body += "(local.set $peak (f64.const -inf))" + loop(
            "j", keys, f"(local.set $peak (f64.max {PEAK} {peak}))"
        )
        body += "(local.set $total (f64.const 0))" + loop(
            "j", keys, f"({store} {mass})(local.set $total (f64.add {TOTAL} {score}))"
        )
        if mask:
            body += f"(local.set $total (select {TOTAL} (f64.const 1) (f64.gt {TOTAL} (f64.const 0))))"
        body += loop("j", keys, f"({store} (f64.div {score} {TOTAL}))")
        value = self.get(v, stride(key, cols, K))
        weighted = loop(
            "j", keys, f"(local.set $acc (f64.add {ACC} (f64.mul {score} {value})))"
        )
        body += loop(
            "k",
            cols,
            "(local.set $acc (f64.const 0))"
            + weighted
            + self.put(n, ACC, stride(I, cols, K)),
        )
        return loop("i", prod(shape[:-1]), body)

    def code(self) -> str:
        """Emit exactly the live schedule, including strict checks.

        Returns
        -------
        str
            Operations that only write into scratch.
        """
        code = []
        for n, args in self.plan.schedule(reference=True):
            op = self.nodes[n].op
            if op == "record":
                continue
            if op in ("matmul", "mapped_matmul"):
                code.append(self.contraction(n, args[0], args[1]))
            elif op in ("prefix_exclusive", "suffix_exclusive"):
                shape = self.nodes[n].shape
                width = shape[-1]
                col = (
                    J
                    if op == "prefix_exclusive"
                    else f"(i32.sub (i32.const {width - 1}) {J})"
                )
                pos = stride(I, width, col)
                step = (
                    self.put(n, ACC, pos)
                    + f"(local.set $acc (f64.add {ACC} {self.get(args[0], pos)}))"
                )
                code.append(
                    loop(
                        "i",
                        prod(shape[:-1]),
                        "(local.set $acc (f64.const 0))" + loop("j", width, step),
                    )
                )
            elif op in ("sum_first", "mapped_sum", "sum_axis", "amin", "amax", "mean"):
                code.append(self.reduction(n, args[0]))
            elif op in ("rms", "mapped_rms", "softmax_axis", "log_softmax_axis"):
                code.append(self.normalize(n, args))
            elif op in ("scatter_rows", "scatter_columns"):
                # Repeated gather indices must add to the same adjoint.
                _, indices, updates = args
                x = self.nodes[n]
                if op == "scatter_columns":
                    row = self.get(indices, I)
                    extent = x.shape[1]
                    dest = stride(I, extent, f"(i32.wrap_i64 {row})")
                else:
                    tail = prod(x.shape[1:])
                    row = self.get(indices, f"(i32.div_u {I} (i32.const {tail}))")
                    dest = stride(f"(i32.wrap_i64 {row})", tail, axis(I, 1, tail))
                    extent = x.shape[0]
                check = fail(f"(i64.ge_u {row} (i64.const {extent}))", self.base + n, 3)
                code.append(
                    f"(memory.fill {self.pointer(n)} (i32.const 0) (i32.const {prod(x.shape) * 8}))"
                )
                code.append(
                    loop(
                        "i",
                        prod(self.nodes[updates].shape),
                        check
                        + self.put(
                            n,
                            f"(f64.add {self.get(n, dest)} {self.get(updates)})",
                            dest,
                        ),
                    )
                )
            elif op == "attention":
                code.append(self.attention(n, args))
            else:
                code.append(self.element(n, args))
        return "\n".join(code)

    def commit(self, frame: Frame) -> str:
        """Copy all result leaves after the final guard.

        Parameters
        ----------
        frame
            Output layout shared by all paths.

        Returns
        -------
        str
            Memory transfers into caller-owned storage.
        """
        return "".join(
            f"(memory.copy (i32.add (local.get $out) (i32.const {leaf.offset})) {self.pointer(i)} (i32.const {leaf.size}))"
            for leaf, (_, i) in zip(frame.leaves, outputs(self.plan), strict=True)
        )
