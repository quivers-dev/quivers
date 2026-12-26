"""Interpret open Random and Score instances on the residual QIEC machine."""

from __future__ import annotations

from dataclasses import replace
from math import prod
from quivers.qiec import terms as t
from quivers.qiec._tensor_plan import Element, TensorCompileError, _Expr, build_plan
from quivers.qiec._tensor_records import flatten_inputs, _Split
from quivers.qiec._tensor_verify import _broadcast
from quivers.qiec.builtins import RANDOM, RANDOM_SAMPLE, SCORE, SCORE_ADD
from quivers.qiec.elimination import free_locals
from quivers.qiec.families import FAMILIES
from quivers.qiec.loops import _value_type
from quivers.qiec.numbers import static_shape
from quivers.qiec.types import REAL
from quivers.targets._laws import Scoring
from quivers.targets._posterior import transform_draw
from . import _addresses, _stack, _sampling
from ._runtime import Machine, addr, copy
from ._layout import Frame, Leaf, aligned
from ._kernels import category_draw, I, broadcast, loop, stride
from ._inference import standard_noise, uniform, positive, real, index


def offset(base, idx, width=8):
    return f"(i32.add {base} {stride(idx, width)})"


class Particle(Machine):
    """One prior execution. The outer driver owns the stream and the output."""

    def check_effects(self, row):
        if row.tail or any(e.effect not in (RANDOM, SCORE) for e in row.entries):
            raise TensorCompileError("expected closed Random and Score instances")
        self.providers = {e.instance: e.effect for e in row.entries}
        self.events = []
        self.replay = self.spec.mode == "replay"
        self.trace = self.spec.mode in ("trace", "replay")
        if self.trace:
            self.blocks[0] = _stack.pop(trace=True)

    def record(self, r, name, value):
        event = self.event(r, name, value)
        return f"(if (i32.eqz (local.get $private)) (then {event}))"

    def event(self, r, name, value):
        if not self.trace:
            return "(local.set $count (i32.add (local.get $count) (i32.const 1)))"
        _, declared, _ = r.origin.dynamic_key()
        self.events.append(
            dict(
                prefix=[
                    dict(scope=k, key=v)
                    for k, v in declared
                    if r.origin.parents or k != "handler-clause"
                ],
                suffix=[
                    dict(scope=k, key=v)
                    for k, v in declared
                    if not r.origin.parents and k == "handler-clause"
                ],
                label=name,
                provenance=r.origin.to_data(),
                module=r.origin.origin.module,
                line=r.origin.origin.line,
                kind=r.effect.name,
            )
        )
        n = "(local.get $count)"
        ptr = "(local.get $events)"
        return f"""
          (if (i32.ge_u {n} (i32.const {self.spec.trace_capacity})) (then (return (i32.const 16))))
          {_addresses.record(self.spec.address_capacity)}
          (i64.store {offset(ptr, n)} (i64.const {len(self.events)}))
          (f64.store {offset(addr("events", 8 * self.spec.trace_capacity), n)} {value})
          (i64.store {offset(addr("events", 16 * self.spec.trace_capacity), n)} (i64.extend_i32_u (local.get $shot)))
          (local.set $count (i32.add {n} (i32.const 1)))"""

    def read_draw(self, dst, family, args=None, width=None):
        """Consume one recorded scalar without drawing from the stream."""
        i = "(local.get $count)"
        x = real(offset("(local.get $given)", i))
        code = f"""(if (i32.or (i32.ge_u {i} (i32.const {self.spec.trace_capacity}))
               (i64.ge_u (i64.extend_i32_u {i}) (local.get $expected))) (then (return (i32.const 24))))"""

        def require(test):
            return f"(if (i32.eqz {test}) (then (return (i32.const 25))))"

        code += require(f"(f64.lt (f64.abs {x}) (f64.const inf))")
        if family == "Bernoulli":
            code += require(
                f"(i32.or (f64.eq {x} (f64.const 0)) (f64.eq {x} (f64.const 1)))"
            )
            return code + f"(i32.store8 {dst} (i32.trunc_f64_u {x}))"
        if family == "Categorical":
            code += require(
                f"(i32.and (f64.eq {x} (f64.trunc {x})) (i32.and (f64.ge {x} (f64.const 0)) (f64.lt {x} (f64.const {width}))))"
            )
            return code + f"(i64.store {dst} (i64.trunc_f64_u {x}))"
        support = FAMILIES[family].support
        if support == "positive":
            code += require(f"(f64.gt {x} (f64.const 0))")
        if support == "unit_interval":
            code += require(
                f"(i32.and (f64.gt {x} (f64.const 0)) (f64.lt {x} (f64.const 1)))"
            )
        if family == "Dirichlet":
            code += require(
                f"(i32.and (f64.ge {x} (f64.const 0)) (f64.le {x} (f64.const 1)))"
            )
        if support == "nonnegative":
            code += require(f"(f64.ge {x} (f64.const 0))")
        if family == "Uniform":
            assert args is not None
            code += require(
                f"(i32.and (f64.ge {x} {args['low']}) (f64.lt {x} {args['high']}))"
            )
        return code + f"(f64.store {dst} {x})"

    def code(self, c, env, ty):
        if isinstance(c, (t.Handle, t.Mask)) and c.instance in self.providers:
            raise TensorCompileError("cannot shadow a provider instance")
        if not isinstance(c, t.Perform) or c.request.instance not in self.providers:
            return super().code(c, env, ty)
        r = c.request
        if r.operation == SCORE_ADD:
            weight = r.arguments[0]
            roots, inputs, _, _ = flatten_inputs(free_locals(weight), scalar_reals=True)
            lower = Scoring(self.module)
            try:
                score = lower.weight(weight, roots)
            except _Split:
                raise TensorCompileError("dynamic decision inside a score") from None
            target = addr("regs", self.reserve(8))
            code = self.emit_region(
                build_plan(inputs, score, strict=tuple(lower.strict)),
                roots,
                inputs,
                env,
                REAL,
                target,
            )
            return (
                code
                + f"(local.set $weight (f64.add (local.get $weight) {real(target)}))"
                + self.record(r, "score", real(target))
                + _stack.jump(0)
            )
        if r.operation != RANDOM_SAMPLE:
            raise TensorCompileError("unsupported random operation")
        site, d = r.arguments
        if (
            not isinstance(site, t.SiteValue)
            or not isinstance(d, t.DistributionValue)
            or (d.plate.event and d.name != "Dirichlet")
        ):
            raise TensorCompileError("expected a named scalar or plated draw")
        dims = static_shape(ty)
        if dims is None or any(x <= 0 for x in dims):
            raise TensorCompileError("draw requires static positive extents")
        declared = next(
            (f for f in self.module.declared_families if f.contract.id == d.family),
            None,
        )
        if declared is not None:
            if self.replay:
                raise TensorCompileError(
                    "trace replay needs a support check for the declared family"
                )
            member = declared.member("sample")
            if (
                member is None
                or declared.telescope
                or dims
                or declared.value_type != REAL
            ):
                raise TensorCompileError(f"need a scalar QVR sampler for {d.name}")
            sampler = self.functions[member]
            if any(e.effect != RANDOM for e in sampler.type.effects.entries):
                raise TensorCompileError("unsupported effect in a declared sampler")
            self.providers.update(
                (e.instance, e.effect) for e in sampler.type.effects.entries
            )
            args = dict(d.arguments)
            start, _ = self.arguments(
                tuple(args[k] for k in declared.contract.parameter_names), env
            )
            for i, param in enumerate(declared.contract.parameters):
                if param.rank or param.constraint not in ("real", "positive"):
                    raise TensorCompileError(
                        f"unsupported parameter in sampler {d.name}"
                    )
                if param.constraint == "positive":
                    start += positive(real(addr("mail", 8 * i)))
            # Preserve the outer site's identity. The sampler's internal draws
            # advance the same stream but are private to the declaration.
            after = self.block(
                d.name + ".sample.return",
                "(local.set $private (i32.sub (local.get $private) (i32.const 1)))"
                + self.record(r, site.label, real(addr("mail")))
                + _stack.jump(0),
            )
            return (
                start
                + _stack.push(after)
                + "(local.set $private (i32.add (local.get $private) (i32.const 1)))"
                + _stack.jump(self.call(sampler, ()))
            )
        family = FAMILIES.get(d.name)
        if family is None or d.family != family.id:
            raise TensorCompileError(f"unsupported sampler {d.name}")
        if d.name == "Categorical":
            # Use the same checked normalization as the observation score.
            roots, inputs, _, _ = flatten_inputs(free_locals(d), scalar_reals=True)
            lower = Scoring(self.module)
            probs = lower.categorical(lower.parameters(d, roots), False)
            if not probs.shape or _broadcast(probs.shape[:-1], dims) != dims:
                raise TensorCompileError("incompatible categorical batch")
            argtype = _value_type(d.arguments[0][1])
            if argtype is None:
                raise TensorCompileError("unknown category axis")
            target = addr("regs", self.reserve(self.width(argtype)))
            code = self.emit_region(
                build_plan(inputs, probs, strict=tuple(lower.strict)),
                roots,
                inputs,
                env,
                argtype,
                target,
            )
            width = probs.shape[-1]
            row = broadcast(I, dims, probs.shape[:-1])
            idx = stride(row, width, "(local.get $j)")
            mass = real(offset(target, idx))
            dst = offset(addr("mail"), I)
            draw = (
                self.read_draw(dst, d.name, width=width)
                if self.replay
                else category_draw(width, mass, dst, uniform())
            )
            return (
                code
                + loop(
                    "i",
                    prod(dims),
                    draw
                    + self.record(
                        r, site.label, f"(f64.convert_i64_s (i64.load {dst}))"
                    ),
                )
                + _stack.jump(0)
            )
        if d.name in _sampling.SHAPE_DRAWS:
            if not self.replay:
                dst = addr("mail")
                record = self.record(r, site.label, real(_sampling.offset(dst)))
                return _sampling.sample(self, d, env, dims, dst, record) + _stack.jump(
                    0
                )
        elif d.name != "Bernoulli":
            if not self.replay:
                return self.continuous_draw(d, r, site, env, ty, dims)
            standard_noise(d.name, set())
        code, args = _sampling.arguments(self, d, env, dims)
        check = ""
        u = uniform()
        if d.name == "Bernoulli":
            if "probs" in args:
                p = args["probs"]
                check = f"(if (i32.eqz (i32.and (f64.ge {p} (f64.const 0)) (f64.le {p} (f64.const 1)))) (then (return (i32.const 15))))"
                choice = f"(f64.lt {u} {p})"
            else:
                if not self.replay:
                    self.imports.add("log")
                    check = f"(local.set $acc {u})"
                choice = f"(f64.lt (call $log (f64.div (local.get $acc) (f64.sub (f64.const 1) (local.get $acc)))) {args['logits']})"
            dst = offset(addr("mail"), I, 1)
            draw = (
                self.read_draw(dst, d.name)
                if self.replay
                else f"(i32.store8 {dst} {choice})"
            )
            value = f"(f64.convert_i32_u (i32.load8_u {dst}))"
        else:
            assert self.replay
            dst = offset(addr("mail"), I)
            draw = self.read_draw(dst, d.name, args)
            if d.name == "Dirichlet":
                width = dims[-1]
                draw += f"""(if (i32.eqz (i32.rem_u {I} (i32.const {width}))) (then (local.set $ga (f64.const 0))))
                  (local.set $ga (f64.add (local.get $ga) {real(dst)}))
                  (if (i32.and (i32.eq (i32.rem_u {I} (i32.const {width})) (i32.const {width - 1}))
                       (f64.ge (f64.abs (f64.sub (local.get $ga) (f64.const 1))) (f64.const 1e-6)))
                    (then (return (i32.const 25))))"""
            check = (
                positive(f"(f64.sub {args['high']} {args['low']})")
                if d.name == "Uniform"
                else "".join(
                    positive(args[p.name])
                    for p in family.parameters
                    if p.constraint == "positive"
                )
            )
            value = real(dst)
        return (
            code
            + loop("i", prod(dims), check + draw + self.record(r, site.label, value))
            + _stack.jump(0)
        )

    def continuous_draw(self, d, r, site, env, ty, dims):
        """Generate base noise once and call the prediction kernel for the draw."""
        from quivers.targets._pullback import _op

        before, z = standard_noise(d.name, self.imports)
        noise = t.Local(name="$base_noise", type=ty)
        params = (*free_locals(d), noise)
        roots, inputs, _, _ = flatten_inputs(params, scalar_reals=True)
        lower = Scoring(self.module)
        arguments = lower.parameters(d, roots)
        for p in FAMILIES[d.name].parameters:
            if p.constraint == "positive":
                term = arguments[p.name]
                lower.strict.append(_Expr("positive_log", term.shape, (term,)))
        if d.name == "Uniform":
            width = _op("sub_real", arguments["high"], arguments["low"])
            lower.strict.append(_Expr("positive_log", width.shape, (width,)))
        sample = transform_draw(d.name, arguments, roots[noise])
        slot = self.reserve(self.width(ty))
        source = offset(addr("regs", slot), I)
        draw = self.emit_region(
            build_plan(inputs, sample, strict=tuple(lower.strict)),
            roots,
            inputs,
            {**env, noise: slot},
            ty,
            addr("mail"),
        )
        return (
            loop("i", prod(dims), before + f"(f64.store {source} {z})")
            + draw
            + loop(
                "i",
                prod(dims),
                self.record(r, site.label, real(offset(addr("mail"), I))),
            )
            + _stack.jump(0)
        )


def particles(driver):
    from ._module import function

    spec = driver.spec
    replay = spec.mode == "replay"
    trace = spec.mode in ("trace", "replay")
    steps = spec.steps
    symbol = driver.symbol + "_particle"
    machine = Particle(driver.module, spec, symbol, driver.imports)
    data, result, space, body = machine.build()
    driver.events = machine.events
    driver.origins = machine.origins
    driver.helpers.extend(machine.helpers)
    if any(x.path[0] == "seed" for x in data.leaves):
        raise TensorCompileError("seed is reserved by the random provider")
    seed = _Expr("metadata", (), kind="integer")
    inputs = Frame.pack(
        iter(
            [
                *((x.path, x) for x in data.leaves),
                (("seed",), seed),
            ]
        )
    )
    outputs: list[tuple[tuple[str, ...], _Expr | Leaf]] = [(("seed",), seed)]
    if trace:
        outputs.extend(
            [
                (("count",), seed),
                (("log_weight",), _Expr("parameter", ())),
                (
                    ("sites",),
                    _Expr("parameter", (spec.trace_capacity,), kind="integer"),
                ),
                (("events",), _Expr("parameter", (spec.trace_capacity,))),
                (
                    ("shots",),
                    _Expr("parameter", (spec.trace_capacity,), kind="integer"),
                ),
                (
                    ("paths",),
                    _Expr("parameter", (spec.trace_capacity, 2), kind="integer"),
                ),
                (
                    ("address_ends",),
                    _Expr("parameter", (spec.trace_capacity,), kind="integer"),
                ),
                (
                    ("addresses",),
                    _Expr("parameter", (spec.address_capacity, 2), kind="integer"),
                ),
            ]
        )
    else:
        kinds: list[tuple[str, Element]] = [
            ("seeds", "integer"),
            ("counts", "integer"),
            ("log_weights", "real"),
            ("weights", "real"),
        ]
        for k, kind in kinds:
            outputs.append(((k,), _Expr("parameter", (steps,), kind=kind)))
    for x in result.leaves:
        outputs.append(
            (
                (("value" if trace else "draws"), *x.path),
                x
                if trace
                else replace(x, shape=(steps, *x.shape), size=x.size * steps),
            )
        )
    answers = Frame.pack(iter(outputs))
    if replay:
        if any(x.path[0] == "trace" for x in data.leaves):
            raise TensorCompileError("trace is reserved by replay")
        inputs = Frame.pack(
            iter(
                [
                    *((x.path, x) for x in data.leaves),
                    *(
                        (("trace", *x.path), x)
                        for x in answers.leaves
                        if x.path[0] not in ("value", "log_weight")
                    ),
                ]
            )
        )
    src = index(inputs, "in")
    if replay:
        src["seed",] = src["trace", "seed"]
    staged = index(answers, "tmp")
    # The child writes only private storage. No partial trace escapes on failure.
    base = answers.size
    out = addr("tmp", base)
    workspace = base + result.size + 24
    space = aligned(workspace + space)
    pre = "(local.set $seed (i64.load (local.get $out)))"
    if replay:
        pre += f"(local.set $expected (i64.load {src['trace', 'count']}))"
        pre += f"(local.set $given {src['trace', 'events']})"
    if trace:
        for local, field in (("bounds", "address_ends"), ("addresses", "addresses")):
            pre += f"(local.set ${local} (i32.sub (local.get $out) (i32.const {base - src_offset(answers, field)})))"
        pre += f"(local.set $events (i32.sub (local.get $out) (i32.const {base - src_offset(answers, 'sites')})))"
        pre += f"(local.set $row (i32.sub (local.get $out) (i32.const {base - src_offset(answers, 'paths')})))"
    post = f"""
      (i64.store {addr("out", result.size)} (local.get $seed))
      (i64.store {addr("out", result.size + 8)} (i64.extend_i32_u (local.get $count)))
      (f64.store {addr("out", result.size + 16)} (local.get $weight))"""
    driver.helpers.append(
        function(
            symbol,
            pre + body + post,
            _stack.LOCALS
            + _sampling.LOCALS
            + (
                "".join(f"(local $return_{i} i32)" for i in machine.return_ids.values())
                + _addresses.LOCALS
                + "(local $outside i32)(local $shot i32)(local $paths i32)(local $row i32)"
                if trace
                else ""
            )
            + "(local $weight f64)(local $count i32)(local $events i32)(local $private i32)(local $given i32)(local $expected i64)(local $seed i64)",
        )
    )
    code = f"""
      (local.set $seed (i64.load {src["seed",]}))
      (if (i64.ge_u (i64.sub (local.get $seed) (i64.const 1)) (i64.const 2147483646)) (then (return (i32.const 13))))
      (memory.fill (local.get $tmp) (i32.const 0) (i32.const {answers.size}))"""
    step = f"""(i64.store {out} (local.get $seed))
      (if (local.tee $status (call {symbol} (local.get $in) {out} {addr("tmp", workspace)}))
          (then (return (local.get $status))))
      (local.set $seed (i64.load {addr("tmp", base + result.size)}))
      (local.set $score (f64.load {addr("tmp", base + result.size + 16)}))
      (if (i32.eqz (f64.lt (local.get $score) (f64.const inf))) (then (return (i32.const 12))))"""
    for leaf in result.leaves:
        dst = staged[("value" if trace else "draws", *leaf.path)]
        step += copy(
            dst if trace else offset(dst, I, leaf.size),
            addr("tmp", base + leaf.offset),
            leaf.size,
        )
    count = addr("tmp", base + result.size + 8)
    if trace:
        code += (
            step
            + copy(staged["count",], count, 8)
            + f"(f64.store {staged['log_weight',]} (local.get $score))"
        )
    else:
        driver.imports.add("exp")
        logs = offset(staged["log_weights",], I)
        mass = offset(staged["weights",], I)
        step = (
            f"(i64.store {offset(staged['seeds',], I)} (local.get $seed))"
            + step
            + copy(offset(staged["counts",], I), count, 8)
        )
        step += f"(f64.store {logs} (local.get $score))(local.set $peak (f64.max (local.get $peak) (local.get $score)))"
        code += "(local.set $peak (f64.const -inf))" + loop("i", steps, step)
        code += "(if (f64.eq (local.get $peak) (f64.const -inf)) (then (return (i32.const 17))))"
        code += loop(
            "i",
            steps,
            f"(f64.store {mass} (call $exp (f64.sub {real(logs)} (local.get $peak)))) (local.set $total (f64.add (local.get $total) {real(mass)}))",
        )
        code += loop(
            "i", steps, f"(f64.store {mass} (f64.div {real(mass)} (local.get $total)))"
        )
    if replay:
        # Compare canonical zero-padded address arrays before the atomic commit.
        # Never dereference an offset or follow a link from the input trace.
        for field in answers.leaves:
            if field.path[0] in (
                "sites",
                "address_ends",
                "addresses",
                "shots",
                "paths",
                "count",
            ):
                expected = offset(src[("trace", *field.path)], I)
                actual = offset(staged[field.path], I)
                code += loop(
                    "i",
                    field.size // 8,
                    f"(if (i64.ne (i64.load {actual}) (i64.load {expected})) (then (return (i32.const 24))))",
                )
    code += f"(i64.store {staged['seed',]} (local.get $seed))" + copy(
        addr("out"), addr("tmp"), answers.size
    )
    return inputs, answers, space, code


def src_offset(frame, name):
    return next(x.offset for x in frame.leaves if x.path == (name,))
