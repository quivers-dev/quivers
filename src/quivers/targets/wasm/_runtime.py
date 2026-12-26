"""Compile residual QIEC control to a bounded, stack-independent Wasm machine."""

from __future__ import annotations

from dataclasses import replace
from collections.abc import Sequence
from functools import lru_cache

from quivers.qiec import terms as t
from quivers.qiec._tensor_lower import _literal
from quivers.qiec._tensor_plan import TensorCompileError
from quivers.qiec._tensor_records import flatten_inputs, lower_product
from quivers.qiec.elimination import free_locals
from quivers.qiec.effects import ResumptionGrade
from quivers.qiec.identifiers import DynamicAddressFrame, SiteId
from quivers.qiec.evaluator import Evaluator, _instantiate_computation
from quivers.qiec.execution import parse_static_arguments
from quivers.qiec.loops import _value_type
from quivers.qiec.module import QiecModule, _return_observes_address
from quivers.qiec.substitution import instantiate_telescope, substitute_type
from quivers.qiec.primitives import primitive
from quivers.qiec.types import (
    STRING,
    RecordType,
    UNIT,
    TypeExpr,
    TypeApplication,
    VariantType,
)
from quivers.qiec.axes import product_components
from quivers.targets.artifact import Export
from . import _addresses, _discrete, _stack, _text
from ._layout import Frame, Leaf, aligned, input_frame
from ._stack import jump

type Env = dict[t.Local, int]


def addr(name: str, offset: int = 0) -> str:
    return f"(i32.add (local.get ${name}) (i32.const {offset}))"


def copy(dst: str, src: str, size: int) -> str:
    return f"(memory.copy {dst} {src} (i32.const {size}))" if size else ""


@lru_cache(maxsize=512)
def shape(ty: TypeExpr, string_bytes: int = 4096) -> Frame:
    """Give every internal product a canonical order independent of metadata."""
    if ty == STRING:
        return Frame(
            (Leaf((), "string", (), 0, string_bytes + 4),), aligned(string_bytes + 4)
        )
    if isinstance(ty, RecordType) and ty.row.tail is None:
        return _fields(
            ((x.label, x.type) for x in sorted(ty.row.fields, key=lambda f: f.label)),
            string_bytes,
        )
    if ty == UNIT:
        return Frame((), 0)
    env, inputs, _, _ = flatten_inputs((t.Local(name="v", type=ty),), scalar_reals=True)
    f = input_frame({p.name: x for p, x in env.items()}, inputs)
    leaves = []
    off = 0
    for leaf in sorted(f.leaves, key=lambda l: l.path):
        leaves.append(replace(leaf, path=leaf.path[1:], offset=off))
        off = aligned(off + leaf.size)
    return Frame(tuple(leaves), off)


def _fields(fields, string_bytes):
    leaves = []
    off = 0
    for name, ty in fields:
        child = shape(ty, string_bytes)
        leaves.extend(
            replace(v, path=(name, *v.path), offset=off + v.offset)
            for v in child.leaves
        )
        off = aligned(off + child.size)
    return Frame(tuple(leaves), off)


def move(
    frame: Frame, ty: TypeExpr, name: str, dst: str, string_bytes: int = 4096
) -> str:
    sources = {x.path[1:]: x for x in frame.leaves if x.path[0] == name}
    return "".join(
        copy(
            f"(i32.add {dst} (i32.const {leaf.offset}))",
            addr("in", sources[leaf.path].offset),
            leaf.size,
        )
        for leaf in shape(ty, string_bytes).leaves
    )


class Machine:
    """Compile one entry with private registers and reusable numerical scratch."""

    def __init__(
        self, module: QiecModule, spec: Export, symbol: str, imports: set[str]
    ):
        self.module = module
        self.spec = spec
        self.symbol = symbol
        self.imports = imports
        self.tape = None
        self.trace = False
        self.return_ids = {}
        self.locals = _stack.LOCALS
        self.blocks = [_stack.pop()]
        self.origins = ["return"]
        self.block_origins = [0]
        self.calls = {}
        self.functions = {f.id: f for f in module.computations}
        self.handlers = {h.id: h for h in module.handlers}
        self.instances = {}
        self.clauses = []
        self.tables = 0
        self.families = {f.type_constructor for f in module.families if f.closed}
        self.tags: dict[object, int] = {
            c.id: i + 1 for i, c in enumerate(module.constructors)
        }
        self.requests = []
        self.helpers = []
        self.regs = self.mail = self.work = 0

    def transfer(self, dst, src, width):
        code = _stack.transfer(dst, src, width)
        if self.tape is not None:
            code += self.tape.transfer(dst, src, width)
        return code

    def copy(self, dst, src, size):
        return self.transfer(dst, src, f"(i32.const {size})") if size else ""

    def width(self, ty: TypeExpr) -> int:
        if ty in (t._CALL_ADDRESS, t._INSTANCE_ADDRESS, t._RETURN_ADDRESS):
            return 8
        # Internal constructor references cannot cross the external frame ABI.
        if isinstance(ty, VariantType) or (
            isinstance(ty, TypeApplication) and ty.constructor in self.families
        ):
            return 8
        components = product_components(ty)
        if components is not None:
            return aligned(sum(self.width(part) for part in components))
        return shape(ty, self.spec.string_bytes).size

    def variant(self, label: str) -> int:
        return self.tags.setdefault(label, len(self.tags) + 1)

    def pack(self, values, env):
        parts = []
        size = 0
        for v in values:
            ty = _value_type(v)
            if ty is None:
                raise TensorCompileError(f"untyped payload {v.tag}")
            parts.append((v, size))
            size += self.width(ty)
        start = self.reserve(size)
        code = "".join(
            self.value(v, env, addr("regs", start + offset)) for v, offset in parts
        )
        return start, size, code

    def construct(self, tag, fields, env, dst):
        start, size, code = self.pack(fields, env)
        extent = aligned(8 + size)
        # The immutable heap and the downward stack share a bounded arena.
        # Copying a continuation never invalidates pointers in another shot.
        return (
            code
            + f"""
          (if (i32.lt_u (i32.sub (local.get $sp) (local.get $base)) (i32.const {extent}))
              (then (return (i32.const 7))))
          (i32.store (local.get $base) (i32.const {tag}))
          {self.copy(addr("base", 8), addr("regs", start), size)}
          (i32.store {dst} (local.get $base))
          (local.set $base {addr("base", extent)})"""
        )

    def case(self, c, env, ty):
        ptr = addr("regs", self.reserve(8))
        code = self.value(c.scrutinee, env, ptr)
        for branch in c.branches:
            if isinstance(branch, t.CaseBranch):
                if branch.static_arguments:
                    raise TensorCompileError("case requires dynamic type witnesses")
                tag = self.tags[branch.constructor]
                fields = branch.fields
            else:
                tag = self.variant(branch.label)
                fields = (branch.binder,)
            local = env.copy()
            offset = 8
            unpack = ""
            for field in fields:
                width = self.width(field.type)
                local[field] = self.reserve(width)
                unpack += self.copy(
                    addr("regs", local[field]),
                    f"(i32.add (i32.load {ptr}) (i32.const {offset}))",
                    width,
                )
                offset += width
            code += f"(if (i32.eq (i32.load (i32.load {ptr})) (i32.const {tag})) (then {unpack} {jump(self.term(branch.body, local, ty))}))"
        if isinstance(c, t.Case) and c.otherwise is not None:
            # The checked default binds no constructor fields. All missing
            # constructors can jump to one copy in the original environment.
            return code + jump(self.term(c.otherwise, env, ty))
        return code + "(return (i32.const 14))"

    def reserve(self, n: int) -> int:
        start = self.regs
        self.regs = aligned(start + n)
        return start

    def block(self, name: str, code: str = "") -> int:
        if len(self.blocks) >= 4096:
            raise TensorCompileError("residual control exceeds 4096 blocks")
        self.block_origins.append(len(self.origins))
        self.origins.append(name)
        self.blocks.append(code)
        return len(self.blocks) - 1

    def instance(self, key) -> int:
        return self.instances.setdefault(key, len(self.instances) + 1)

    def params(self, ps: Sequence[t.Local]) -> tuple[Env, str]:
        slots = {}
        size = 0
        for p in ps:
            slots[p] = self.reserve(self.width(p.type))
            size += self.width(p.type)
        self.mail = max(size, self.mail)
        return slots, self.copy(addr("regs", self.regs - size), addr("mail"), size)

    def region(self, term: t.Computation, env: Env, ty: TypeExpr, dst: str) -> str:
        """Call the same verified region emitter as a direct numerical export."""
        if isinstance(term, t.Return) and isinstance(term.value, t.Var):
            return self.copy(dst, addr("regs", env[term.value.local]), self.width(ty))
        ps = free_locals(term)
        roots, inputs, _, _ = flatten_inputs(ps, scalar_reals=True)
        like = next((v for v in inputs if v.kind == "real"), _literal(0.0))
        tree = lower_product(self.module, term, roots, inputs, like, values_only=True)
        return self.emit_region(tree, roots, inputs, env, ty, dst)

    def emit_region(self, tree, roots, inputs, env, ty, dst):
        from ._module import _Entry, function

        names = {f"p{i}": p for i, p in enumerate(roots)}
        frame = input_frame({k: roots[p] for k, p in names.items()}, inputs)
        target = _Entry(frame, self.imports)
        target.origins = self.origins
        body = target.body(tree)
        if target.result != shape(ty):
            raise TensorCompileError("residual result layout mismatch")
        self.work = max(self.work, aligned(frame.size + target.scratch))
        helper = f"{self.symbol}_r{len(self.helpers)}"
        self.helpers.append(function(helper, body))
        start: dict[tuple[str, ...], int] = {
            (name, *x.path): env[p] + x.offset
            for name, p in names.items()
            for x in shape(p.type).leaves
        }
        pack = "".join(
            copy(addr("work", x.offset), addr("regs", start[x.path]), x.size)
            for x in frame.leaves
        )
        code = (
            pack
            + f"(if (local.tee $status (call {helper} {addr('work')} {dst} {addr('work', frame.size)})) (then (return (local.get $status))))"
        )
        if self.tape is not None:
            code += self.tape.region(
                self, tree, inputs, frame, target.result, start, dst
            )
        return code

    def value(self, v: t.Value, env: Env, dst: str) -> str:
        ty = _value_type(v)
        if ty is None:
            raise TensorCompileError(f"unsupported runtime value {v.tag}")
        if isinstance(v, t.LiteralValue) and ty == STRING:
            return _text.literal(v.value, dst, self.spec.string_bytes)
        if isinstance(v, (t.PrimitiveApplication, t.RecordValue, t.FieldProjection)):
            try:
                return self.region(t.Return(value=v), env, ty, dst)
            except TensorCompileError:
                # Split only where the shared numerical compiler cannot lower
                # the whole expression. Keep the original fast path intact.
                pass
        if isinstance(v, t.PrimitiveApplication):
            if v.primitive != primitive(v.name).id:
                raise TensorCompileError("nonstandard primitive")
            start, _, code = self.pack(v.arguments, env)
            ptrs = []
            slots = {}
            for i, arg in enumerate(v.arguments):
                argtype = _value_type(arg)
                assert argtype is not None
                ptrs.append(addr("regs", start))
                slots[t.Local(name=f"arg{i}", type=argtype)] = start
                start += self.width(argtype)
            if v.name in _text.OPS:
                return code + _text.emit(v.name, ptrs, dst, self.spec.string_bytes)
            if v.name in _discrete.OPS and all(
                not shape(p.type).leaves[0].shape for p in slots
            ):
                code += _discrete.emit(v.name, ptrs, dst)
                if self.tape is not None and v.name in ("int_to_real", "bool_to_real"):
                    code += self.tape.constant(dst)
                return code
            single = t.PrimitiveApplication(
                name=v.name,
                primitive=v.primitive,
                result_type=ty,
                origin=v.origin,
                arguments=tuple(t.Var(local=p) for p in slots),
            )
            return code + self.region(t.Return(value=single), slots, ty, dst)
        if isinstance(v, t.RecordValue):
            fields = sorted(v.fields, key=lambda f: f.label)
            start, size, code = self.pack(tuple(f.value for f in fields), env)
            return code + self.copy(dst, addr("regs", start), size)
        if isinstance(v, t.FieldProjection):
            source = _value_type(v.record)
            if isinstance(source, RecordType) and source.row.tail is None:
                start, _, code = self.pack((v.record,), env)
                for field in sorted(source.row.fields, key=lambda f: f.label):
                    if field.label == v.label:
                        return code + self.copy(
                            dst, addr("regs", start), self.width(ty)
                        )
                    start += self.width(field.type)
        if isinstance(v, t.LiteralValue) and ty == UNIT:
            return ""
        if isinstance(v, t.ConstructorValue):
            return self.construct(self.tags[v.constructor], v.fields, env, dst)
        if isinstance(v, t.VariantInjection):
            return self.construct(self.variant(v.label), (v.payload,), env, dst)
        if isinstance(v, t.VariantEmbed):
            return self.value(v.variant, env, dst)
        if isinstance(v, t.TensorValue):
            # Tensor slices are contiguous even when a row of booleans
            # occupies fewer bytes than an aligned machine register.
            (leaf,) = shape(ty).leaves
            if not v.items or len(v.items) != leaf.shape[0]:
                raise TensorCompileError(
                    "tensor construction needs a fixed outer extent"
                )
            width = leaf.size // len(v.items)
            start, size, code = self.pack(v.items, env)
            if size != aligned(width) * len(v.items):
                raise TensorCompileError("inconsistent tensor slice width")
            if width == aligned(width):
                return code + self.copy(dst, addr("regs", start), size)
            return code + "".join(
                self.copy(
                    f"(i32.add {dst} (i32.const {i * width}))",
                    addr("regs", start + i * aligned(width)),
                    width,
                )
                for i in range(len(v.items))
            )
        if isinstance(v, t.TupleValue):
            start, size, code = self.pack(v.items, env)
            return code + self.copy(dst, addr("regs", start), size)
        if isinstance(v, t.Projection):
            source = _value_type(v.value)
            parts = product_components(source) if source is not None else None
            if parts is None:
                raise TensorCompileError("projection needs a closed product")
            start, _, code = self.pack((v.value,), env)
            field = start + sum(self.width(a) for a in parts[: v.position])
            return code + self.copy(dst, addr("regs", field), self.width(ty))
        if isinstance(v, t.ConditionalValue):
            cond = self.reserve(8)
            return (
                self.value(v.condition, env, addr("regs", cond))
                + f"(if (i32.load8_u {addr('regs', cond)}) (then {self.value(v.then, env, dst)}) (else {self.value(v.otherwise, env, dst)}))"
            )
        return self.region(t.Return(value=v), env, ty, dst)

    def arguments(
        self, vs: Sequence[t.Value], env: Env, base: str = "mail", offset: int = 0
    ) -> tuple[str, int]:
        code = ""
        size = 0
        for v in vs:
            ty = _value_type(v)
            if ty is None:
                raise TensorCompileError(f"unsupported argument {v.tag}")
            code += self.value(v, env, addr(base, offset + size))
            size += self.width(ty)
        if base == "mail":
            self.mail = max(self.mail, size)
        return code, size

    def call(self, f, static) -> int:
        key = (f.id, static)
        if key not in self.calls:
            ps, body = _instantiate_computation(f, static)
            pc = self.block(f.name)
            self.calls[key] = pc
            env, unpack = self.params(ps)
            ty = substitute_type(
                f.type.result, instantiate_telescope(f.telescope, static)
            )
            try:
                self.blocks[pc] = unpack + jump(self.term(body, env, ty))
            except TensorCompileError as exc:
                raise TensorCompileError(
                    f"{f.name} ({f.origin.module}:{f.origin.line}): {exc}"
                ) from exc
        return self.calls[key]

    def trace_label(self, key):
        label = len(self.origins)
        self.origins.append(str(key))
        return label

    def restored_clause(self, clause, env):
        def component(tag, value):
            return _addresses.frame(_addresses.COMPONENT, value, tag)

        key = clause.key if isinstance(clause, DynamicAddressFrame) else clause.site
        code = component(-3, f"(i64.const {self.trace_label(key)})")
        if isinstance(clause, t.HandlerClauseAddress):
            for part in clause.captured:
                if isinstance(part, SiteId):
                    code += component(-2, f"(i64.const {self.trace_label(part)})")
                else:
                    ptr = addr("regs", env[part.local])
                    code += component(
                        f"(i32.load {ptr})", f"(i64.load32_u offset=4 {ptr})"
                    )
        return code + component(0, "(i64.const 0)")

    def return_address(self, handler):
        if handler not in self.return_ids:
            self.return_ids[handler] = len(self.origins)
            self.origins.append(str(handler))
        label = self.return_ids[handler]
        return -7 - label, _addresses.next_serial(f"return_{label}")

    def handle(self, c: t.Handle, env: Env) -> str:
        h = Evaluator._instantiate_handler_definition(
            self.handlers[c.handler], c.static_arguments
        )
        if h.implementation != "authored":
            raise TensorCompileError(f"unavailable runtime provider {h.name}")
        ident = self.instance(c.instance)
        self.tables += 1
        table = self.tables
        args, size = self.arguments(c.arguments, env)
        state = self.reserve(size)
        slots = {}
        cursor = state
        for p in h.parameters:
            slots[p] = cursor
            cursor += self.width(p.type)
        ret = 0
        if h.return_clause is not None:
            rc = h.return_clause
            marker = ""
            if self.trace and _return_observes_address(h):
                label, serial = self.return_address(h.id)
                at = addr("regs", self.reserve(8))
                # Number the installation once. Its return clause can run
                # repeatedly on different copies of the same continuation.
                args += f"(i64.store {at} {serial})"
                marker = _addresses.frame(
                    _addresses.RESTORED, f"(i64.load {at})", label
                )
            slot, unpack = self.params((rc.binder,))
            ret = self.block(
                h.name + ".return",
                marker + unpack + jump(self.term(rc.body, slots | slot, h.output_type)),
            )
        for clause in h.clauses:
            if clause.body is None:
                raise TensorCompileError(f"missing clause in {h.name}")
            slot, unpack = self.params(clause.parameters)
            pc = self.block(h.name + ".clause")
            self.clauses.append((ident, clause.operation, table, pc, clause.grade))
            self.blocks[pc] = unpack + jump(
                self.term(clause.body, slots | slot, h.output_type)
            )
        return (
            args
            + self.copy(addr("regs", state), addr("mail"), size)
            + _stack.push(ret, ident, table, state, move=self.transfer)
            + jump(self.term(c.computation, env, h.input_type))
        )

    def loop(self, c: t.Loop | t.Traverse, env: Env) -> str:
        from quivers.qiec.types import IndexLiteral

        idx = self.reserve(8)
        limit = self.reserve(8)
        static = c.extent
        init = f"(i64.store {addr('regs', idx)} (i64.const 0))"
        if (
            isinstance(static, IndexLiteral)
            and type(static.value) is int
            and 0 <= static.value < 2**63
        ):
            init += f"(i64.store {addr('regs', limit)} (i64.const {static.value}))"
        elif isinstance(c, t.Loop) and c.count is not None:
            init += self.value(c.count, env, addr("regs", limit))
            init += f"(if (i64.lt_s (i64.load {addr('regs', limit)}) (i64.const 0)) (then (return (i32.const 10))))"
        else:
            raise TensorCompileError("unresolved loop extent")
        collect = isinstance(c, t.Traverse) or c.collect
        if isinstance(c, t.Loop):
            state, binder = c.binders
            ty = state.type
            cell = self.reserve(self.width(ty))
            init += self.value(c.initial, env, addr("regs", cell))
            env = {**env, state: cell}
        else:
            from quivers.qiec.canonical import tensor_shape
            from quivers.qiec.canonical import tensor_type

            dims = tensor_shape(c.result_type)
            if dims is None:
                raise TensorCompileError("traversal needs a dense result")
            element, dims = dims
            ty = tensor_type(element, dims[1:]) if len(dims) > 1 else element
            binder = c.binder
            cell = self.reserve(self.width(ty))
        check = self.block("loop.test")
        body = self.term(c.body, {**env, binder: idx}, ty)
        after = self.copy(addr("regs", cell), addr("mail"), self.width(ty))
        result = cell
        if collect:
            total = shape(c.result_type)
            row = shape(ty)
            if (
                not isinstance(static, IndexLiteral)
                or len(total.leaves) != 1
                or len(row.leaves) != 1
                or total.leaves[0].size != static.value * row.leaves[0].size
            ):
                raise TensorCompileError("expected static dense scan")
            result = self.reserve(total.size)
            width = row.leaves[0].size
            after += self.copy(
                f"(i32.add {addr('regs', result)} (i32.mul (i32.const {width}) (i32.wrap_i64 (i64.load {addr('regs', idx)}))))",
                addr("mail"),
                width,
            )
        step = self.block(
            "loop.step",
            after
            + f"(i64.store {addr('regs', idx)} (i64.add (i64.load {addr('regs', idx)}) (i64.const 1)))"
            + jump(check),
        )
        marker = ""
        if self.trace:
            marker = _addresses.frame(
                _addresses.LOOP if isinstance(c, t.Loop) else _addresses.TRAVERSE,
                f"(i64.load {addr('regs', idx)})",
            )
        self.blocks[check] = (
            f"(if (i64.lt_s (i64.load {addr('regs', idx)}) (i64.load {addr('regs', limit)})) (then {_stack.push(step, move=self.transfer)} {marker} {jump(body)}))"
            + self.copy(addr("mail"), addr("regs", result), self.width(c.result_type))
            + jump(0)
        )
        return init + jump(check)

    def term(self, c: t.Computation, env: Env, ty: TypeExpr) -> int:
        self.mail = max(self.mail, self.width(ty))
        pc = self.block(c.tag)
        self.blocks[pc] = self.code(c, env, ty)
        return pc

    def code(self, c: t.Computation, env: Env, ty: TypeExpr) -> str:
        if isinstance(c, t.Return) and isinstance(c.value, (t.IndexFold, t.IndexScan)):
            v = c.value
            return self.loop(
                t.Loop(
                    binders=v.binders,
                    extent=v.extent,
                    initial=v.initial,
                    body=t.Return(value=v.body),
                    collect=isinstance(v, t.IndexScan),
                    result_type=v.result_type,
                ),
                env,
            )
        if isinstance(c, t.Return):
            return self.value(c.value, env, addr("mail")) + jump(0)
        if isinstance(c, t.Bind):
            slot, unpack = self.params((c.binder,))
            after = self.term(c.then, env | slot, ty)
            if isinstance(c.first, t.Return) and not isinstance(
                c.first.value, (t.IndexScan, t.IndexFold)
            ):
                return self.value(
                    c.first.value, env, addr("regs", slot[c.binder])
                ) + jump(after)
            then = self.block("bind.next", unpack + jump(after))
            return _stack.push(then, move=self.transfer) + jump(
                self.term(c.first, env, c.binder.type)
            )
        if isinstance(c, t.If):
            cond = addr("regs", self.reserve(8))
            return (
                self.value(c.condition, env, cond)
                + f"(if (i32.load8_u {cond}) (then {jump(self.term(c.then, env, ty))}) (else {jump(self.term(c.otherwise, env, ty))}))"
            )
        if isinstance(c, (t.CallAddress, t.InstanceAddress, t.HandlerReturnAddress)):
            if not self.trace:
                return "(i64.store (local.get $mail) (i64.const 0))" + jump(0)
            if isinstance(c, t.CallAddress):
                label = len(self.origins)
                self.origins.append(self.functions[c.callee].name)
                serial = _addresses.next_serial("calls")
            elif isinstance(c, t.InstanceAddress):
                label, serial = _addresses.INSTANCE, _addresses.next_serial("instances")
            else:
                label, serial = self.return_address(c.handler)
            return f"""(i32.store (local.get $mail) (i32.const {label}))
                    (i32.store offset=4 (local.get $mail) (i32.wrap_i64 {serial}))""" + jump(
                0
            )
        if isinstance(c, t.WithTraceAddresses):
            markers = ""
            if self.trace:
                markers += _addresses.frame(_addresses.BOUNDARY, "(i64.const 0)")
                for clause in c.clauses:
                    markers += self.restored_clause(clause, env)
                if c.resumptions:
                    markers += _stack.restored_shots(
                        c.resumptions, self.spec.trace_capacity
                    )
                for binding in c.addresses:
                    at = addr("regs", env[binding.local])
                    markers += _addresses.frame(
                        _addresses.RESTORED,
                        f"(i64.load32_u offset=4 {at})",
                        f"(i32.load {at})",
                    )
            return markers + jump(self.term(c.body, env, ty))
        if isinstance(c, t.Call):
            if self.trace:
                # Inlining an ordinary call would lose an activation ordinal.
                args, _ = self.arguments(c.arguments, env)
                pc = self.call(self.functions[c.callee], c.static_arguments)
                return (
                    args
                    + _addresses.frame(
                        _addresses.CALL,
                        _addresses.next_serial("calls"),
                        self.block_origins[pc],
                        site=self.trace_label(c.origin.site_id()),
                    )
                    + jump(pc)
                )
            try:
                return self.region(c, env, ty, addr("mail")) + jump(0)
            except TensorCompileError:
                args, _ = self.arguments(c.arguments, env)
                return args + jump(
                    self.call(self.functions[c.callee], c.static_arguments)
                )
        if isinstance(c, (t.Case, t.VariantCase)):
            return self.case(c, env, ty)
        if isinstance(c, t.Handle):
            return self.handle(c, env)
        if isinstance(c, t.Perform):
            r = c.request
            args, _ = self.arguments(r.arguments, env)
            pc = self.block(
                f"{r.effect.name} at {r.origin.origin.module}:{r.origin.origin.line}"
            )
            self.requests.append(
                (pc, self.instance(r.instance), r.operation, r.origin.static_site)
            )
            return args + jump(pc)
        if isinstance(c, t.Resume):
            code, _ = self.arguments((c.value,), env)
            start, size, updates = self.pack(c.arguments, env)
            if size:
                code += updates
                updates = self.copy(
                    "(i32.add (i32.add (local.get $fp) (i32.const 32)) (i32.load offset=28 (local.get $fp)))",
                    addr("regs", start),
                    size,
                )
            return code + _stack.resume(
                updates,
                move=self.transfer,
                capacity=self.spec.trace_capacity if self.trace else 0,
            )
        if isinstance(c, t.Mask):
            return _stack.push(
                0, -self.instance(c.instance), move=self.transfer
            ) + jump(self.term(c.body, env, ty))
        if isinstance(c, t.NewInstance):
            marker = (
                _addresses.frame(
                    _addresses.INSTANCE, _addresses.next_serial("instances")
                )
                if self.trace
                else ""
            )
            return marker + jump(self.term(c.body, env, ty))
        if isinstance(c, (t.Loop, t.Traverse)):
            return self.loop(c, env)
        raise TensorCompileError(f"unsupported residual operation {c.tag}")

    def check_effects(self, row):
        if row.entries or row.tail:
            raise TensorCompileError("residual effect row needs a runtime provider")

    def build(self, *, potential=False):
        f = next(f for f in self.module.computations if f.name == self.spec.name)
        self.check_effects(f.type.effects)
        static = parse_static_arguments(
            self.module, self.spec.name, self.spec.static_arguments
        )
        ps, _ = _instantiate_computation(f, static)
        frame = _fields(((p.name, p.type) for p in ps), self.spec.string_bytes)
        result = shape(
            substitute_type(f.type.result, instantiate_telescope(f.telescope, static)),
            self.spec.string_bytes,
        )
        if self.spec.mode == "vjp" or (
            potential and len(result.leaves) == 1 and not result.leaves[0].path
        ):
            self.differentiate(frame, result, potential)
        start = self.call(f, static)
        init = ""
        size = 0
        for p in ps:
            init += move(
                frame, p.type, p.name, addr("mail", size), self.spec.string_bytes
            )
            if self.tape is not None:
                self.tape.bind(p.name, shape(p.type, self.spec.string_bytes), size)
            size += self.width(p.type)
        return self.assemble(frame, result, start, init)

    def differentiate(self, frame, result, potential, *, objective=None):
        from ._reverse import Tape

        self.tape = Tape(self.spec, frame, result, potential, objective=objective)
        self.locals += self.tape.locals
        self.blocks[0] = _stack.pop(self.transfer)

    def assemble(self, frame, result, start, init, collect=""):
        for pc, ident, op, site in self.requests:
            trigger = (
                _addresses.frame(
                    _addresses.CLAUSE, f"(i64.const {self.trace_label(site)})"
                )
                if self.trace
                else ""
            )
            cases = "".join(
                f"(if (i32.eq (i32.load offset=12 (local.get $fp)) (i32.const {table})) (then {_stack.capture(target, grade, move=self.transfer, trace=self.trace, marker=trigger if grade is ResumptionGrade.LINEAR else '')}))"
                for inst, operation, table, target, grade in self.clauses
                if inst == ident and op == operation
            )
            if not cases:
                raise TensorCompileError(
                    f"unhandled request {self.origins[self.block_origins[pc]]}"
                )
            self.blocks[pc] = _stack.perform(ident, cases, trace=self.trace)
        total = aligned(self.regs + self.mail + self.work + self.spec.stack_bytes)
        commit = copy(addr("out"), addr("mail"), result.size)
        if self.tape is not None:
            frame, result, total, before, commit = self.tape.finish(total)
            init = before + init
        body = _stack.machine(
            self.blocks,
            start,
            self.regs,
            self.mail,
            self.work,
            self.spec.stack_bytes,
            self.spec.fuel,
            init,
            collect + commit,
        )
        return frame, result, total, body
