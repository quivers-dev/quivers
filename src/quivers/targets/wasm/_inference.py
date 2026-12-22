"""Run portable samplers and optimizer steps against the same scored region."""

from __future__ import annotations

from math import prod
from quivers.qiec._tensor_plan import TensorCompileError, _Expr
from quivers.targets.artifact import ITERATIVE
from ._potential import compile_potential
from ._layout import Frame, aligned
from ._kernels import loop
from ._runtime import addr, copy


MODES = (
    "trace",
    "replay",
    "joint",
    "sample",
    "transition",
    "gradient",
    "pathwise",
    *ITERATIVE,
)
LOCALS = "(local $seed i64)(local $previous f64)(local $score f64)(local $status i32)(local $accepted i32)(local $u f64)(local $kinetic f64)(local $delta f64)(local $z f64)"


def uniform() -> str:
    """Advance a Park–Miller stream and produce an open-interval variate."""
    return """(f64.div (f64.convert_i64_u (local.tee $seed
      (i64.rem_u (i64.mul (local.get $seed) (i64.const 48271)) (i64.const 2147483647))))
      (f64.const 2147483647))"""


def gaussian() -> str:
    return f"""(f64.mul (f64.sqrt (f64.mul (f64.const -2) (call $log {uniform()})))
                         (call $cos (f64.mul (f64.const 6.283185307179586) {uniform()})))"""


def standard_noise(family, imports):
    """Emit the same parameter-free draw for tracing and posterior prediction."""
    from .._transforms import BASE

    family = BASE.get(family, family)
    u = uniform()
    before = ""
    if family in ("Uniform", "Categorical", "Bernoulli"):
        return before, u
    if family == "Exponential":
        imports.add("log")
        return before, f"(f64.neg (call $log {u}))"
    if family in ("Normal", "HalfNormal"):
        imports.update(("log", "cos"))
        z = gaussian()
    elif family in ("Cauchy", "HalfCauchy"):
        imports.add("tan")
        z = f"(call $tan (f64.mul (f64.const 3.141592653589793) (f64.sub {u} (f64.const 0.5))))"
    elif family in ("Gumbel", "Laplace", "Logistic"):
        imports.add("log")
        before = f"(local.set $acc {u})"
        a = "(local.get $acc)"
        if family == "Gumbel":
            z = f"(f64.neg (call $log (f64.neg (call $log {a}))))"
        elif family == "Logistic":
            z = f"(call $log (f64.div {a} (f64.sub (f64.const 1) {a})))"
        else:
            z = f"(if (result f64) (f64.lt {a} (f64.const 0.5)) (then (call $log (f64.mul (f64.const 2) {a}))) (else (f64.neg (call $log (f64.mul (f64.const 2) (f64.sub (f64.const 1) {a}))))))"
    else:
        raise TensorCompileError(f"unsupported sampler {family}")
    return before, z


def index(frame: Frame, name: str):
    return {x.path: addr(name, x.offset) for x in frame.leaves}


def real(at: str) -> str:
    return f"(f64.load {at})"


def element(ptr: str) -> str:
    return f"(i32.add {ptr} (i32.mul (local.get $j) (i32.const 8)))"


def leapfrog(each, param, momentum, grad, rate, evaluate, project=None):
    """Emit a shared symmetric step and twice its kinetic energy."""

    def velocity(k):
        return real(momentum(k)) if project is None else project(k)

    energy = each(
        lambda k: (
            f"(local.set $kinetic (f64.add (local.get $kinetic) (f64.mul {real(momentum(k))} {velocity(k)})))"
        )
    )
    kick = each(
        lambda k: add_to(
            momentum(k), f"(f64.mul (f64.mul (f64.const 0.5) {rate}) {grad(k)})"
        )
    )
    drift = each(lambda k: add_to(param(k), f"(f64.mul {rate} {velocity(k)})"))
    return energy, kick + drift + evaluate + kick


class Driver:
    """Link a checked program with one explicit inference entry point."""

    def __init__(self, module, spec, symbol, imports):
        self.locals = LOCALS
        self.spec = spec
        self.symbol = symbol
        self.imports = imports
        self.module = module
        self.helpers = []
        self.origins: list[str] = []
        self.events: list[dict] = []
        self.families: dict[str, str] = {}
        self.supports: dict[str, int] = {}
        self.sample_stream = False

    def build(self):
        from ._module import function

        if self.spec.mode in ("trace", "importance", "replay"):
            from ._particles import particles

            return particles(self)

        frame, result, space, code, locals_ = compile_potential(self)
        mode = self.spec.mode
        if mode in ("joint", "gradient", "pathwise"):
            if locals_:
                self.helpers.append(function(self.symbol + "_invoke", code, locals_))
                code = f"(return (call {self.symbol}_invoke (local.get $in) (local.get $out) (local.get $tmp)))"
            return frame, result, space, code

        helper = self.symbol + "_score"
        self.helpers.append(function(helper, code, locals_))
        steps = self.spec.steps
        settings = []
        output = []
        scalar = _Expr("parameter", ())
        seed = _Expr("metadata", (), kind="integer")
        position = [
            (x.path, _Expr("parameter", x.shape))
            for x in frame.leaves
            if x.path[0] == "position" and x.kind == "real"
        ]
        data = [
            (x.path, x)
            for x in frame.leaves
            if x.path[0] != "position" or x.kind != "real"
        ]
        if mode == "gibbs":
            from . import _gibbs

            data = [(x.path, x) for x in frame.leaves]
            output.extend((x.path, x) for x in frame.leaves if x.path[0] == "position")
            output.extend(_gibbs.outputs(frame, steps))
            output.append((("log_joint",), scalar))
        elif mode != "sample":
            if not position:
                raise TensorCompileError("no continuous sites")
            data.extend(position)
            output.extend(position)
            output.extend(
                (x.path, x)
                for x in frame.leaves
                if x.path[0] == "position" and x.kind != "real"
            )
            output.append((("log_joint",), scalar))
        if mode in ("chain", "sample", "hmc", "nuts", "search", "svi", "gibbs"):
            if mode not in ("sample", "gibbs"):
                self.imports.update(("log", "cos"))
            settings.append((("seed",), seed))
            output.append((("seed",), seed))
        if mode == "sample":
            data.extend((k, v) for k, v in position if k[1] in self.spec.condition)
            output.extend((x.path, x) for x in result.leaves)
        if mode in ("fit", "hmc", "nuts", "svi"):
            settings.append((("rate",), scalar))
        if mode == "svi":
            self.imports.add("exp")
            params = [(("log_scale", *k[1:]), v) for k, v in position]
            settings.extend(params)
            output.extend(params)
        if mode in ("chain", "search"):
            settings.append((("scale",), scalar))
        if mode in ("chain", "hmc", "nuts"):
            output.extend(
                (("draws", *k[1:]), _Expr("parameter", (steps, *v.shape)))
                for k, v in position
            )
        if mode == "nuts":
            from . import _nuts

            self.locals += _nuts.LOCALS
            self.imports.update(("exp", "log1p"))
            output.extend(_nuts.outputs(position, steps, self.spec.mass_matrix))
        if mode == "transition":
            settings.extend((("proposal", *k[1:]), v) for k, v in position)
            settings.append((("uniform",), scalar))
        if mode in ("transition", "chain", "hmc", "nuts"):
            self.imports.add("log")
            output.append(
                (
                    ("accepted",),
                    _Expr(
                        "parameter",
                        (steps,) if mode != "transition" else (),
                        kind="truth",
                    ),
                )
            )
        if {x.path[0] for x in frame.leaves} & {path[0] for path, _ in settings}:
            raise TensorCompileError("model input collides with inference settings")
        inputs = Frame.pack(iter([*data, *settings]))
        answers = Frame.pack(iter(output))
        src = index(inputs, "in")
        staged = index(answers, "tmp")
        base = answers.size
        args = {x.path: addr("tmp", base + x.offset) for x in frame.leaves}
        ret = {x.path: addr("tmp", base + frame.size + x.offset) for x in result.leaves}
        scratch = aligned(base + frame.size + result.size + space)
        aux = {}
        if mode in ("hmc", "nuts", "svi"):
            for key, v in position:
                aux[key] = addr("tmp", scratch)
                scratch = aligned(scratch + 8 * prod(v.shape))
        code = "".join(
            copy(args[x.path], src[x.path], x.size)
            for x in frame.leaves
            if x.path in src
        )
        evaluate = f"""
          (if (local.tee $status (call {helper} {addr("tmp", base)} {addr("tmp", base + frame.size)} {addr("tmp", base + frame.size + result.size)}))
            (then (return (local.get $status))))
          (local.set $score {real(ret["log_joint",])})
          (if (f64.ne (local.get $score) (local.get $score)) (then (return (i32.const 12))))
        """
        if mode in ("chain", "sample", "hmc", "nuts", "search", "svi", "gibbs"):
            code += f"""
             (local.set $seed (i64.load {src["seed",]}))
             (if (i64.ge_u (i64.sub (local.get $seed) (i64.const 1)) (i64.const 2147483646))
                 (then (return (i32.const 13))))"""
        if mode == "gibbs":
            from . import _gibbs

            scan, scratch = _gibbs.sweep(self, frame, staged, args, evaluate, scratch)
            code += scan
        elif mode == "sample":
            if self.sample_stream:
                # The helper owns this private output and workspace during
                # the evaluation. Reuse its first scratch word on return.
                code += (
                    f"(i64.store {addr('tmp', base + frame.size)} (local.get $seed))"
                )
                evaluate += f"(local.set $seed (i64.load {addr('tmp', base + frame.size + result.size)}))"
            else:
                for k, v in position:
                    if k[1] not in self.spec.condition:
                        before, z = standard_noise(self.families[k[1]], self.imports)
                        code += loop(
                            "j",
                            prod(v.shape),
                            before + f"(f64.store {element(args[k])} {z})",
                        )
            code += evaluate + "".join(
                copy(staged[x.path], ret[x.path], x.size) for x in result.leaves
            )
        else:
            code += evaluate
            code += "".join(
                copy(staged[x.path], args[x.path], x.size)
                for x in frame.leaves
                if x.path[0] == "position" and x.kind != "real"
            )
            code += "(local.set $previous (local.get $score))"
            code += "".join(
                copy(staged[k], args[k], 8 * prod(v.shape)) for k, v in position
            )

            def each(body):
                return "".join(loop("j", prod(v.shape), body(k)) for k, v in position)

            def param(k):
                return element(args[k])

            def grad(k):
                return real(element(ret["gradient", *k[1:]]))

            def save():
                return "".join(
                    copy(staged[k], args[k], 8 * prod(v.shape)) for k, v in position
                )

            rate = scale = ""
            if mode in ("fit", "svi", "hmc", "nuts"):
                rate = real(src["rate",])
                code += positive(rate)
            if mode in ("chain", "search"):
                scale = real(src["scale",])
                code += positive(scale)

            if mode == "nuts":
                from . import _nuts

                body, scratch = _nuts.sampler(
                    self.spec,
                    position,
                    staged,
                    args,
                    aux,
                    grad,
                    each,
                    evaluate,
                    rate,
                    scratch,
                )
                code += body
            elif mode == "fit":
                step = each(lambda k: add_to(param(k), f"(f64.mul {rate} {grad(k)})"))
                code += loop("i", steps, step + evaluate) + save()
                code += "(local.set $previous (local.get $score))"
            elif mode == "svi":
                # Reparameterized diagonal Normal. The entropy derivative with
                # respect to each log standard deviation is exactly one.
                code += "".join(
                    copy(
                        staged["log_scale", *k[1:]],
                        src["log_scale", *k[1:]],
                        8 * prod(v.shape),
                    )
                    for k, v in position
                )

                def perturb(k):
                    sd = f"(call $exp {real(element(staged['log_scale', *k[1:]]))})"
                    return (
                        positive(sd)
                        + f"""
                    (f64.store {element(aux[k])} (f64.mul {sd} {gaussian()}))
                    (f64.store {param(k)} (f64.add {real(element(staged[k]))} {real(element(aux[k]))}))"""
                    )

                def update(k):
                    loc = element(staged[k])
                    log_scale = element(staged["log_scale", *k[1:]])
                    slope = f"(f64.add (f64.const 1) (f64.mul {grad(k)} {real(element(aux[k]))}))"
                    return (
                        add_to(loc, f"(f64.mul {rate} {grad(k)})")
                        + add_to(log_scale, f"(f64.mul {rate} {slope})")
                        + positive(f"(call $exp {real(log_scale)})")
                        + copy(param(k), loc, 8)
                    )

                code += loop("i", steps, each(perturb) + evaluate + each(update))
                code += evaluate + "(local.set $previous (local.get $score))"
            else:
                step = ""
                if mode == "hmc":
                    # Identity mass. Refresh the gradient at the retained
                    # position even after a rejected proposal.
                    def momentum(k):
                        return element(aux[k])

                    energy, integrator = leapfrog(
                        each, param, momentum, grad, rate, evaluate
                    )
                    step += (
                        "".join(
                            copy(args[k], staged[k], 8 * prod(v.shape))
                            for k, v in position
                        )
                        + evaluate
                    )
                    step += each(lambda k: f"(f64.store {momentum(k)} {gaussian()})")
                    step += (
                        "(local.set $kinetic (f64.const 0))"
                        + energy
                        + "(local.set $delta (local.get $kinetic))"
                    )
                    step += loop("k", self.spec.leapfrog_steps, integrator)
                    step += "(local.set $kinetic (f64.const 0))" + energy
                    step += "(local.set $delta (f64.mul (f64.const 0.5) (f64.sub (local.get $delta) (local.get $kinetic))))"
                    u = uniform()
                elif mode in ("chain", "search"):
                    step += each(
                        lambda k: (
                            f"(f64.store {param(k)} (f64.add {real(element(staged[k]))} (f64.mul {scale} {gaussian()})))"
                        )
                    )
                    step += evaluate
                    u = uniform()
                else:
                    for k, v in position:
                        step += copy(
                            args[k], src["proposal", *k[1:]], 8 * prod(v.shape)
                        )
                    u = real(src["uniform",])
                    step += f"(if (i32.eqz (i32.and (f64.gt {u} (f64.const 0)) (f64.lt {u} (f64.const 1)))) (then (return (i32.const 13))))"
                    step += evaluate
                if mode == "search":
                    step += "(local.set $accepted (f64.gt (local.get $score) (local.get $previous)))"
                else:
                    step += f"""
                      (local.set $u {u})
                      (local.set $accepted (f64.lt (call $log (local.get $u))
                         (f64.add (local.get $delta) (f64.sub (local.get $score) (local.get $previous)))))
                      (i32.store8 (i32.add {staged["accepted",]} (local.get $i)) (local.get $accepted))"""
                step += f"(if (local.get $accepted) (then (local.set $previous (local.get $score)) {save()}))"
                if mode in ("chain", "hmc", "nuts"):
                    for k, v in position:
                        size = 8 * prod(v.shape)
                        step += copy(
                            f"(i32.add {staged['draws', *k[1:]]} (i32.mul (local.get $i) (i32.const {size})))",
                            staged[k],
                            size,
                        )
                code += loop("i", steps, step)
            code += f"(f64.store {staged['log_joint',]} (local.get $previous))"
        if mode in ("chain", "sample", "hmc", "nuts", "search", "svi", "gibbs"):
            code += f"(i64.store {staged['seed',]} (local.get $seed))"
        code += copy(addr("out"), addr("tmp"), answers.size)
        return inputs, answers, scratch, code


def positive(x: str) -> str:
    return f"(if (i32.eqz (i32.and (f64.gt {x} (f64.const 0)) (f64.lt {x} (f64.const inf)))) (then (return (i32.const 11))))"


def add_to(ptr, amount):
    return f"(f64.store {ptr} (f64.add {real(ptr)} {amount}))"
