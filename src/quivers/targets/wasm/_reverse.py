"""Differentiate the executed path of a residual computation.

Each real lane has a shadow slot containing an address into the adjoint
arena. A copied continuation thus shares its predecessors' adjoints, while
each execution of its body allocates fresh ones. A tape record holds the
region inputs, output adjoints, input adjoint pointers and a size-tagged
footer. The ordinary numerical compiler emits each region's pullback.
"""

from __future__ import annotations

from dataclasses import replace

from quivers.qiec._tensor_plan import TensorCompileError, _Expr, build_plan
from quivers.qiec._tensor_records import Decision
from quivers.targets._pullback import _gradients, _record, expressions
from . import _stack
from ._kernels import loop
from ._layout import Frame, aligned, outputs
from ._runtime import addr, copy


def _reverse(tree, inputs, seeds):
    extended = (*inputs, *seeds.values())
    real = {str(i): x for i, x in enumerate(inputs) if x.kind == "real"}

    def expand(plan, back):
        exprs = expressions(plan, inputs)
        value = exprs[plan.result]
        if back:
            gradients = _gradients(
                [(exprs[i], seeds[path]) for path, i in outputs(plan) if path in seeds],
                real,
            )
            value = _record(gradients)
        return build_plan(extended, value, strict=tuple(exprs[i] for i in plan.strict))

    def visit(node):
        if isinstance(node, Decision):
            return Decision(expand(node.test, False), visit(node.yes), visit(node.no))
        return expand(node, True)

    return visit(tree)


def _shadow(at):
    return f"(i32.add (local.get $shadow) {at})"


def _lane(at):
    return f"(i32.add {at} (i32.mul (local.get $i) (i32.const 8)))"


def _point(dst, src, size):
    target = _lane(src) if src else "(i32.const 0)"
    return loop("i", size // 8, f"(i32.store {_lane(_shadow(dst))} {target})")


def _add_to(pointers, values, size):
    g = f"(f64.load {_lane(values)})" if values else "(f64.const 1)"
    return loop(
        "i",
        size // 8,
        f"""
        (if (local.tee $adj (i32.load {_lane(pointers)}))
            (then (f64.store (local.get $adj)
                   (f64.add (f64.load (local.get $adj)) {g}))))""",
    )


class Tape:
    """Emit record and replay instructions within one machine invocation."""

    locals = "".join(
        f"(local ${name} i32)" for name in "shadow grad tape begin limit adj".split()
    )

    def __init__(self, spec, frame, result, potential, *, objective=None):
        self.frame = frame
        self.seeds = []
        if potential:
            if objective:
                y = next(x for x in result.leaves if x.path == (objective,))
                fields = list(result.leaves)
            else:
                if len(result.leaves) != 1 or result.leaves[0].path:
                    raise TensorCompileError("expected a scalar log density")
                y = result.leaves[0]
                fields = [replace(y, path=("log_joint",))]
            if y.kind != "real" or y.shape:
                raise TensorCompileError("expected a scalar log density")
            self.seeds.append((y.offset, None, y.size))
        else:
            if any(x.path[0] == "cotangent" for x in frame.leaves):
                raise TensorCompileError("vjp reserves cotangent")
            fields = [replace(x, path=("value", *x.path)) for x in result.leaves]
            args = list(frame.leaves)
            offset = frame.size
            for leaf in result.leaves:
                if leaf.kind == "real":
                    args.append(
                        replace(leaf, path=("cotangent", *leaf.path), offset=offset)
                    )
                    self.seeds.append((leaf.offset, addr("in", offset), leaf.size))
                    offset = aligned(offset + leaf.size)
            if not self.seeds:
                raise TensorCompileError("vjp expects a real output leaf")
            self.frame = Frame(tuple(args), offset)
        self.primal_size = result.size
        size = result.size
        self.slots = {}
        for x in frame.leaves:
            if objective == "value":
                if x.kind != "real" or x.path[0] == "noise":
                    continue
            elif x.kind != "real" or (potential and x.path[0] != "position"):
                continue
            self.slots[x.path] = addr("grad", size)
            path = x.path[1:] if potential and objective != "value" else x.path
            fields.append(replace(x, path=("gradient", *path), offset=size))
            size = aligned(size + x.size)
        if not self.slots:
            raise TensorCompileError("no real input to differentiate")
        self.result = Frame(tuple(fields), size)
        self.capacity = spec.tape_bytes
        self.init = ""
        self.blocks = []

    def bind(self, name, layout, offset, *, bank="mail", prefix=None):
        for x in layout.leaves:
            if x.kind == "real":
                self.init += _point(
                    addr(bank, offset + x.offset),
                    self.slots.get((*(prefix or (name,)), *x.path)),
                    x.size,
                )

    def constant(self, dst):
        return _point(dst, None, 8)

    def transfer(self, dst, src, width):
        return _stack.transfer(_shadow(dst), _shadow(src), width)

    def region(self, machine, tree, inputs, frame, result, start, dst):
        from ._module import _Entry, function

        real = [x for x in result.leaves if x.kind == "real"]
        if not real:
            return ""
        if not any(x.kind == "real" for x in inputs):
            return (
                f"(memory.fill {_shadow(dst)} (i32.const 0) (i32.const {result.size}))"
            )
        seeds = {x.path: _Expr("parameter", x.shape) for x in real}
        extended = Frame.pack(
            ((str(i),), x) for i, x in enumerate((*inputs, *seeds.values()))
        )
        target = _Entry(extended, machine.imports)
        target.origins = machine.origins
        body = target.body(_reverse(tree, inputs, seeds))
        assert target.result is not None
        helper = f"{machine.symbol}_b{len(machine.helpers)}"
        machine.helpers.append(function(helper, body))
        machine.work = max(machine.work, aligned(target.result.size + target.scratch))
        extent = aligned(extended.size + target.result.size + 8)
        save = f"""
          (if (i32.lt_u (i32.sub (local.get $limit) (local.get $tape)) (i32.const {extent}))
              (then (return (i32.const 19))))
          {copy(addr("tape"), addr("work"), frame.size)}
          (memory.fill {addr("tape", frame.size)} (i32.const 0) (i32.const {extended.size - frame.size}))"""
        reverse = f"""
          (if (local.tee $status (call {helper} (local.get $tape) (local.get $work) {addr("work", target.result.size)}))
            (then (return (local.get $status))))"""
        for g in target.result.leaves:
            x = frame.leaves[int(g.path[0])]
            pointers = addr("tape", extended.size + g.offset)
            save += copy(pointers, _shadow(addr("regs", start[x.path])), g.size)
            reverse += _add_to(pointers, addr("work", g.offset), g.size)
        for x, seed in zip(real, extended.leaves[len(inputs) :], strict=True):
            save += _point(
                f"(i32.add {dst} (i32.const {x.offset}))",
                addr("tape", seed.offset),
                x.size,
            )
        save += f"""
          (i32.store {addr("tape", extent - 8)} (i32.const {len(self.blocks)}))
          (i32.store {addr("tape", extent - 4)} (i32.const {extent}))
          (local.set $tape {addr("tape", extent)})"""
        check = loop(
            "i",
            (extended.size - frame.size) // 8,
            f"(br_if $active (f64.ne (f64.load {_lane(addr('tape', frame.size))}) (f64.const 0)))",
        )
        self.blocks.append(f"(block $active {check} (br $back)) {reverse} (br $back)")
        return save

    def finish(self, total):
        scratch = aligned(2 * total + self.result.size + self.capacity)
        before = f"""
          (local.set $shadow (i32.const {total}))
          (local.set $grad {addr("tmp", 2 * total)})
          (local.set $begin {addr("grad", self.result.size)})
          (local.set $tape (local.get $begin))
          (local.set $limit {addr("begin", self.capacity)})
          (memory.fill (local.get $grad) (i32.const 0) (i32.const {self.result.size}))
          {self.init}"""
        commit = copy(addr("grad"), addr("mail"), self.primal_size)
        for offset, seed, width in self.seeds:
            commit += _add_to(_shadow(addr("mail", offset)), seed, width)
        if self.blocks:
            commit += f"""
              (block $finish (loop $back
                (br_if $finish (i32.eq (local.get $begin) (local.get $tape)))
                (local.set $pc (i32.load {addr("tape", -8)}))
                (local.set $tape (i32.sub (local.get $tape) (i32.load {addr("tape", -4)})))
                {_stack._dispatch(self.blocks)}
                (return (i32.const 19))))"""
        commit += copy(addr("out"), addr("grad"), self.result.size)
        return self.frame, self.result, scratch, before, commit
