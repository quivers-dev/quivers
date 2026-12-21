"""Run portable samplers and optimizer steps against the same scored region."""

from __future__ import annotations

from math import prod
from quivers.qiec._tensor_plan import _Expr
from quivers.targets._posterior import posterior
from ._layout import Frame, aligned, input_frame
from ._kernels import loop
from ._runtime import addr, copy

MODES = ("joint", "sample", "transition", "chain", "gradient", "fit", "pathwise")
LOCALS = "(local $seed i64)(local $previous f64)(local $score f64)(local $status i32)(local $accepted i32)(local $u f64)"


def uniform() -> str:
    """Advance a Park–Miller stream and produce an open-interval variate."""
    return """(f64.div (f64.convert_i64_u (local.tee $seed
      (i64.rem_u (i64.mul (local.get $seed) (i64.const 48271)) (i64.const 2147483647))))
      (f64.const 2147483647))"""


def gaussian() -> str:
    return f"""(f64.mul (f64.sqrt (f64.mul (f64.const -2) (call $log {uniform()})))
                         (call $cos (f64.mul (f64.const 6.283185307179586) {uniform()})))"""


def index(frame: Frame, name: str):
    return {x.path: addr(name, x.offset) for x in frame.leaves}


def real(at: str) -> str:
    return f"(f64.load {at})"


def element(ptr: str) -> str:
    return f"(i32.add {ptr} (i32.mul (local.get $j) (i32.const 8)))"


class Driver:
    """Link a checked program with one explicit inference entry point."""

    def __init__(self, module, spec, symbol, imports):
        self.spec = spec
        self.symbol = symbol
        self.imports = imports
        self.model = posterior(module, spec)
        self.helpers = []

    def build(self):
        from ._module import _Entry, function

        model = self.model
        frame = input_frame(model.roots, model.inputs)
        target = _Entry(frame, self.imports)
        code = target.body(model.plan)
        result = target.result
        assert result is not None
        self.origins = target.origins
        mode = self.spec.mode
        if mode in ("joint", "gradient", "pathwise"):
            return frame, result, target.scratch, code

        helper = self.symbol + "_score"
        self.helpers.append(function(helper, code))
        steps = self.spec.steps
        settings = []
        output = []
        scalar = _Expr("parameter", ())
        seed = _Expr("metadata", (), kind="integer")
        position = [(("position", k), x) for k, x in model.sites.items()]
        data = [
            (x.path, _Expr("parameter", x.shape, kind=x.kind))
            for x in frame.leaves
            if x.path[0] != "position"
        ]
        if mode != "sample":
            data.extend(position)
            output.extend(position)
            output.append((("log_joint",), scalar))
        if mode in ("chain", "sample"):
            if len(self.spec.condition) < len(position):
                self.imports.update(("log", "cos"))
            settings.append((("seed",), seed))
            output.append((("seed",), seed))
        if mode == "sample":
            data.extend((k, v) for k, v in position if k[1] in self.spec.condition)
            output.extend(
                (x.path, _Expr("parameter", x.shape, kind=x.kind))
                for x in result.leaves
            )
        if mode == "fit":
            settings.append((("rate",), scalar))
        if mode == "chain":
            settings.append((("scale",), scalar))
            output.extend(
                (("draws", k), _Expr("parameter", (steps, *v.shape)))
                for k, v in model.sites.items()
            )
        if mode == "transition":
            settings.extend((("proposal", k), v) for k, v in model.sites.items())
            settings.append((("uniform",), scalar))
        if mode in ("transition", "chain"):
            self.imports.add("log")
            output.append(
                (
                    ("accepted",),
                    _Expr(
                        "parameter", (steps,) if mode == "chain" else (), kind="truth"
                    ),
                )
            )
        inputs = Frame.pack(iter([*data, *settings]))
        answers = Frame.pack(iter(output))
        src = index(inputs, "in")
        staged = index(answers, "tmp")
        base = answers.size
        args = {x.path: addr("tmp", base + x.offset) for x in frame.leaves}
        ret = {x.path: addr("tmp", base + frame.size + x.offset) for x in result.leaves}
        scratch = aligned(base + frame.size + result.size + target.scratch)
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
        if mode in ("chain", "sample"):
            code += f"""
             (local.set $seed (i64.load {src["seed",]}))
             (if (i64.ge_u (i64.sub (local.get $seed) (i64.const 1)) (i64.const 2147483646))
                 (then (return (i32.const 13))))"""
        if mode == "sample":
            code += "".join(
                loop("j", prod(v.shape), f"(f64.store {element(args[k])} {gaussian()})")
                for k, v in position
                if k[1] not in self.spec.condition
            )
            code += evaluate + "".join(
                copy(staged[x.path], ret[x.path], x.size) for x in result.leaves
            )
        else:
            code += evaluate
            code += "(local.set $previous (local.get $score))"
            code += "".join(
                copy(staged[k], args[k], 8 * prod(v.shape)) for k, v in position
            )
            if mode == "fit":
                rate = real(src["rate",])
                code += positive(rate)
                step = ""
                for k, v in position:
                    g = real(element(ret["gradient", k[1]]))
                    step += loop(
                        "j",
                        prod(v.shape),
                        f"(f64.store {element(args[k])} (f64.add {real(element(args[k]))} (f64.mul {rate} {g})))",
                    )
                code += loop("i", steps, step + evaluate)
                code += "".join(
                    copy(staged[k], args[k], 8 * prod(v.shape)) for k, v in position
                )
                code += "(local.set $previous (local.get $score))"
            else:
                step = ""
                if mode == "chain":
                    scale = real(src["scale",])
                    code += positive(scale)
                    for k, v in position:
                        step += loop(
                            "j",
                            prod(v.shape),
                            f"(f64.store {element(args[k])} (f64.add {real(element(staged[k]))} (f64.mul {scale} {gaussian()})))",
                        )
                    u = uniform()
                else:
                    for k, v in position:
                        step += copy(args[k], src["proposal", k[1]], 8 * prod(v.shape))
                    u = real(src["uniform",])
                    code += f"(if (i32.eqz (i32.and (f64.gt {u} (f64.const 0)) (f64.lt {u} (f64.const 1)))) (then (return (i32.const 13))))"
                step += evaluate
                step += f"""
                  (local.set $u {u})
                  (local.set $accepted (f64.lt (call $log (local.get $u))
                     (f64.sub (local.get $score) (local.get $previous))))
                  (i32.store8 (i32.add {staged["accepted",]} (local.get $i)) (local.get $accepted))
                  (if (local.get $accepted) (then
                     (local.set $previous (local.get $score))
                     {"".join(copy(staged[k], args[k], 8 * prod(v.shape)) for k, v in position)}))"""
                if mode == "chain":
                    for k, v in position:
                        size = 8 * prod(v.shape)
                        step += copy(
                            f"(i32.add {staged['draws', k[1]]} (i32.mul (local.get $i) (i32.const {size})))",
                            staged[k],
                            size,
                        )
                code += loop("i", steps, step)
            code += f"(f64.store {staged['log_joint',]} (local.get $previous))"
        if mode in ("chain", "sample"):
            code += f"(i64.store {staged['seed',]} (local.get $seed))"
        code += copy(addr("out"), addr("tmp"), answers.size)
        return inputs, answers, scratch, code


def positive(x: str) -> str:
    return f"(if (i32.eqz (i32.and (f64.gt {x} (f64.const 0)) (f64.lt {x} (f64.const inf)))) (then (return (i32.const 11))))"
