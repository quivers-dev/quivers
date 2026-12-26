"""Use the same potential interface for programs and authored scalar log densities."""

from __future__ import annotations

from dataclasses import replace

from quivers.qiec._tensor_plan import TensorCompileError
from quivers.qiec._tensor_records import Decision
from quivers.targets._posterior import posterior
from quivers.targets._prepare import prepare, Prepared
from quivers.targets._pullback import pullback
from ._layout import Frame, input_frame
from ._runtime import Machine


def compile_potential(driver):
    """Return input, output, workspace, body, and local declarations."""
    from ._module import _Entry

    module, spec = driver.module, driver.spec
    target = None
    if any(e.name == spec.name for e in module.entries):
        try:
            model = posterior(module, spec)
        except TensorCompileError as original:
            from ._replay import replay

            try:
                return replay(driver)
            except TensorCompileError as exc:
                raise TensorCompileError(f"{original}. Residual replay: {exc}") from exc
        driver.families = model.families
        driver.supports = model.supports
        frame = input_frame(model.roots, model.inputs)
        target = _Entry(frame, driver.imports)
        code = target.body(model.plan)
        assert target.result is not None
        driver.origins = target.origins
        return frame, target.result, target.scratch, code, ""

    if spec.mode in ("pathwise", "sample", "gibbs"):
        raise TensorCompileError("expected a program declaration")
    derivative = spec.mode in ("gradient", "fit", "hmc", "nuts", "svi")
    (kernel,) = prepare(module, [replace(spec, mode="auto")])
    if isinstance(kernel, Prepared):
        frame = input_frame(dict(kernel.roots), kernel.inputs)
        tree = kernel.tree
        while isinstance(tree, Decision):
            tree = tree.yes
        if derivative and tree.nodes[tree.result].op != "record":
            kernel = pullback(kernel, potential=True)
        target = _Entry(frame, driver.imports)
        code = target.body(kernel.tree)
        result = target.result
        assert result is not None
        scratch = target.scratch
        locals_ = ""
    else:
        machine = Machine(module, kernel, driver.symbol + "_potential", driver.imports)
        frame, result, scratch, code = machine.build(potential=derivative)
        driver.helpers.extend(machine.helpers)
        target = machine
        locals_ = machine.locals
    driver.origins = target.origins
    position = [x for x in frame.leaves if x.path[0] == "position"]
    if not position:
        raise TensorCompileError(
            "expected a program or a log density with a position record"
        )
    if any(len(x.path) < 2 or x.kind != "real" for x in position):
        raise TensorCompileError("position must be a record of real scalars or tensors")

    # A QVR computation may already implement its pullback. Verify every
    # label and extent before the optimizer reads the generated frame.
    if len(result.leaves) == 1 and not result.leaves[0].path:
        result = Frame((replace(result.leaves[0], path=("log_joint",)),), result.size)
    fields = {x.path: (x.kind, x.shape) for x in result.leaves}
    expected = {("gradient", *x.path[1:]): ("real", x.shape) for x in position}
    if fields.pop(("log_joint",), None) != ("real", ()):
        raise TensorCompileError("expected a scalar log density")
    if (fields or derivative) and fields != expected:
        raise TensorCompileError(
            "expected a gradient matching position or a differentiable numerical plan"
        )
    return frame, result, scratch, code, locals_
