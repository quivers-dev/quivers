"""Mutation tests for the IR-to-renderer contract.

For supported fixture/backend cells, each mutation changes a semantic
field in the lowered [`IRProgram`][quivers.transpile.ir.IRProgram],
such as a family name, argument order, plate dimension, observed flag,
or body node. The renderer must either reject the mutated IR with
[`UnsupportedConstruct`][quivers.transpile.UnsupportedConstruct] or
emit bytes different from the baseline. Byte-identical output means
the renderer did not use the changed field.

These tests exercise the IR/rendering boundary without Docker. Numeric
backend equivalence is tested separately.
"""

from __future__ import annotations

from collections.abc import Callable

import panproto
import pytest

from quivers.dsl.parser import parse
from quivers.transpile import UnsupportedConstruct, transpile
from quivers.transpile._entry import _RENDERERS, _emit_target, _prepare_target
from quivers.transpile.ir import (
    IRArgNumber,
    IRDataInput,
    IRObserve,
    IRProgram,
    IRSample,
    Plate,
)


_FIXTURE_SOURCES: dict[str, str] = {
    "beta_bernoulli": """object Obs : FinSet 30
object Values : Real 1

program beta_bernoulli : Obs -> Values
    let theta <- sample Beta(concentration1=2.0, concentration0=5.0)
    observe y : Obs <- Bernoulli(probs=theta)
    return theta
export beta_bernoulli
""",
    "bayes_linear_regression": """object Obs : FinSet 60
object Values : Real 1

program bayes_linear_regression : Obs -> Values
    let a <- sample Normal(loc=0.0, scale=1.0)
    let b <- sample Normal(loc=0.0, scale=1.0)
    let mu = a + b * x_design
    observe y : Obs <- Normal(loc=mu, scale=0.3)
    return mu
export bayes_linear_regression
""",
}


_BACKENDS: tuple[str, ...] = tuple(_RENDERERS)
"""Every target; a comparison of emitted bytes needs no target installed."""


def _plan(fixture_source: str, backend: str) -> IRProgram:
    """The plan `transpile` renders for a fixture.

    Parameters
    ----------
    fixture_source : str
        The fixture's QVR source.
    backend : str
        The target.

    Returns
    -------
    IRProgram
        The target's plan.
    """
    return _prepare_target(parse(fixture_source), backend)


def _mutate_swap_beta_args(ir: IRProgram) -> IRProgram:
    """Swap the first two positional args of the first
    [`IRSample`][quivers.transpile.ir.IRSample] whose call site has
    two numeric args. For asymmetric families (Beta, Normal, Gamma,
    LogNormal, ...) the swap produces a distinct distribution; any
    backend that emits the right call site must reflect it. Named
    `swap_beta_args` for legacy reasons but applies to every 2-arg
    family with numeric literals at the first two positions."""
    new_body = []
    swapped = False
    for node in ir.body:
        if (
            isinstance(node, IRSample)
            and len(node.args) >= 2
            and isinstance(node.args[0], IRArgNumber)
            and isinstance(node.args[1], IRArgNumber)
            and not swapped
        ):
            new_args = (
                node.args[1],
                node.args[0],
                *node.args[2:],
            )
            new_body.append(
                IRSample(
                    name=node.name,
                    family=node.family,
                    args=new_args,
                    arg_names=node.arg_names,
                    constraint=node.constraint,
                    plate=node.plate,
                )
            )
            swapped = True
            continue
        new_body.append(node)
    if not swapped:
        return ir
    return ir.with_(body=tuple(new_body))


def _mutate_normal_to_cauchy(ir: IRProgram) -> IRProgram:
    """Rename the first sample / observe to a same-arity, same-support
    alternative family. Normal -> Cauchy and Beta -> Kumaraswamy are
    the canonical pairs; any backend that emits the family name must
    reflect the rename. Named `normal_to_cauchy` for legacy reasons
    but applies to every renameable family pair."""
    pairs = {
        "Normal": "Cauchy",
        "Beta": "Kumaraswamy",
        "Gamma": "InverseGamma",
        "Bernoulli": "ContinuousBernoulli",
        "Poisson": "Geometric",
    }
    new_body = []
    changed = False
    for node in ir.body:
        if isinstance(node, IRSample) and node.family in pairs and not changed:
            new_body.append(
                IRSample(
                    name=node.name,
                    family=pairs[node.family],
                    args=node.args,
                    arg_names=node.arg_names,
                    constraint=node.constraint,
                    plate=node.plate,
                )
            )
            changed = True
            continue
        if isinstance(node, IRObserve) and node.family in pairs and not changed:
            new_body.append(
                IRObserve(
                    name=node.name,
                    family=pairs[node.family],
                    args=node.args,
                    arg_names=node.arg_names,
                    constraint=node.constraint,
                    plate=node.plate,
                    via=node.via,
                )
            )
            changed = True
            continue
        new_body.append(node)
    if not changed:
        return ir
    return ir.with_(body=tuple(new_body))


def _mutate_drop_observe(ir: IRProgram) -> IRProgram:
    """Remove the first IRObserve. Any backend that emits the
    observation must reflect the drop (the call site disappears)."""
    new_body = []
    dropped = False
    for node in ir.body:
        if isinstance(node, IRObserve) and not dropped:
            dropped = True
            continue
        new_body.append(node)
    if not dropped:
        return ir
    return ir.with_(body=tuple(new_body))


def _mutate_drop_sample(ir: IRProgram) -> IRProgram:
    """Remove the LAST [`IRSample`][quivers.transpile.ir.IRSample]. The
    dropped name may be read by a later `let`, `observe` or `return`; the
    plan then reads a name it does not declare, which every target
    refuses."""
    body = list(ir.body)
    for i in range(len(body) - 1, -1, -1):
        if isinstance(body[i], IRSample):
            body.pop(i)
            return ir.with_(body=tuple(body))
    return ir


def _mutate_flip_plate_dims(ir: IRProgram) -> IRProgram:
    """Empty the first non-scalar plate's batch_dims AND rename the
    observed variable. Two layered changes so the test catches every
    renderer regardless of whether it reflects plate structure in
    its emit:

    * Backends that emit a per-plate loop (Stan ``for`` / NumPyro
      ``with plate`` / Pyro ``with plate`` / PyMC ``shape=`` / Gen
      ``[i in 1:N]`` / WebPPL ``mapData``) reflect the emptied
      ``batch_dims`` directly in the emitted source.
    * Backends with broadcast-driven emits where the plate shape
      flows from the data tensor at runtime (Edward2's bare
      ``edward2.Distribution(...)``; Turing's
      ``product_distribution(Family.(args))``) do not reflect the
      ``batch_dims`` field at the call site, but they still emit
      the observed variable name in the function signature, the
      call-site LHS, and the ``name=`` kwarg or ``~`` line.
      Renaming the observed variable forces those emits to change.

    Renaming requires editing both the [`IRObserve.name`][quivers.
    transpile.ir.IRObserve] and the matching
    [`IRDataInput.name`][quivers.transpile.ir.IRDataInput]; otherwise
    backends that declare data inputs separately from observed
    variables would dangle a now-unused input.
    """
    flipped_name: str | None = None
    new_body = []
    for node in ir.body:
        if (
            isinstance(node, IRObserve)
            and node.plate.batch_dims
            and flipped_name is None
        ):
            flipped_name = node.name
            new_body.append(
                IRObserve(
                    name=f"{node.name}_mutated",
                    family=node.family,
                    args=node.args,
                    arg_names=node.arg_names,
                    constraint=node.constraint,
                    plate=Plate(event_dims=node.plate.event_dims, batch_dims=()),
                    via=node.via,
                )
            )
            continue
        new_body.append(node)
    if flipped_name is None:
        return ir
    new_inputs = tuple(
        IRDataInput(
            name=f"{inp.name}_mutated",
            constraint=inp.constraint,
            plate=inp.plate,
        )
        if inp.name == flipped_name
        else inp
        for inp in ir.inputs
    )
    return ir.with_(inputs=new_inputs, body=tuple(new_body))


_MUTATIONS: dict[str, Callable[[IRProgram], IRProgram]] = {
    "swap_beta_args": _mutate_swap_beta_args,
    "normal_to_cauchy": _mutate_normal_to_cauchy,
    "drop_observe": _mutate_drop_observe,
    "drop_sample": _mutate_drop_sample,
    "flip_plate_dims": _mutate_flip_plate_dims,
}

_REFUSED: dict[tuple[str, str], list[str]] = {
    ("drop_sample", "beta_bernoulli"): ["program:undeclared-name:beta_bernoulli:theta"],
    ("drop_sample", "bayes_linear_regression"): [
        "program:undeclared-name:bayes_linear_regression:b"
    ],
    ("flip_plate_dims", "bayes_linear_regression"): [
        "program:argument-axes:bayes_linear_regression:y_mutated:loc"
    ],
}
"""The kinds every target refuses a mutated plan under, by mutation and fixture."""

_TARGET_REFUSALS: dict[tuple[str, str, str], list[str]] = {
    ("normal_to_cauchy", "beta_bernoulli", "church"): [
        "family:Kumaraswamy:no-church-target"
    ],
    ("normal_to_cauchy", "beta_bernoulli", "bugs"): [
        "family:Kumaraswamy:no-free-density-term: the density is elementary in "
        "`log` and `pow`, but adding a written-out density to the joint needs a "
        "free log-density term the language has no statement for"
    ],
}
"""The kinds one target alone refuses a mutated plan under.

These two targets have no Kumaraswamy law. A mutation in neither table
leaves a plan the target renders."""


def _outcome(fixture_name: str, backend: str, mutation_name: str) -> list[str]:
    """Check that a target observes a mutation of a fixture's plan.

    The mutated plan is the one `transpile` renders, and goes through the
    same function, so the two sets of bytes differ in the mutation alone.

    Parameters
    ----------
    fixture_name : str
        The fixture.
    backend : str
        The target.
    mutation_name : str
        The mutation.

    Returns
    -------
    list[str]
        The kinds the target refuses the mutated plan under, empty when it
        renders the plan to other bytes.

    Raises
    ------
    AssertionError
        If the mutation leaves the plan as it is, or the target's bytes.
    """
    source = _FIXTURE_SOURCES[fixture_name]
    plan = _plan(source, backend)
    baseline = _emit_target(plan, backend)
    mutated = _MUTATIONS[mutation_name](plan)
    assert mutated is not plan, (
        f"mutation {mutation_name!r} matches no node of {fixture_name!r}"
    )
    try:
        emitted = _emit_target(mutated, backend)
    except UnsupportedConstruct as refused:
        return refused.kinds
    assert emitted != baseline, (
        f"{backend} drops the field {mutation_name!r} changes in "
        f"{fixture_name!r}:\n{baseline.decode()}"
    )
    return []


@pytest.mark.parametrize("backend", _BACKENDS)
def test_a_target_is_rendered_by_the_class_its_module_defines(backend: str) -> None:
    """The renderer under test is the target's own, and no import of its module.

    Parameters
    ----------
    backend : str
        The target.
    """
    renderer = _RENDERERS[backend][0]
    assert renderer.__module__ == f"quivers.transpile.renderers.{backend}"


@pytest.mark.parametrize("fixture_name", sorted(_FIXTURE_SOURCES))
@pytest.mark.parametrize("backend", _BACKENDS)
def test_the_unmutated_plan_is_what_transpile_emits(
    fixture_name: str, backend: str
) -> None:
    """The baseline a mutation is compared with is `transpile`'s own output.

    Parameters
    ----------
    fixture_name : str
        The fixture.
    backend : str
        The target.
    """
    source = _FIXTURE_SOURCES[fixture_name]
    assert _emit_target(_plan(source, backend), backend) == transpile(
        parse(source), target=backend
    )


@pytest.mark.parametrize("fixture_name", sorted(_FIXTURE_SOURCES))
@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("mutation_name", sorted(_MUTATIONS))
def test_a_mutated_plan_is_refused_or_changes_the_program(
    fixture_name: str, backend: str, mutation_name: str
) -> None:
    """A target reads every field a mutation changes.

    Parameters
    ----------
    fixture_name : str
        The fixture.
    backend : str
        The target.
    mutation_name : str
        The mutation.
    """
    refused = _outcome(fixture_name, backend, mutation_name)
    expected = {
        **{
            (*key, target): kinds
            for key, kinds in _REFUSED.items()
            for target in _BACKENDS
        },
        **_TARGET_REFUSALS,
    }
    assert refused == expected.get((mutation_name, fixture_name, backend), [])


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize(
    "mutation_name", ["drop_observe", "flip_plate_dims", "swap_beta_args"]
)
def test_a_renderer_that_ignores_a_mutation_is_caught(
    backend: str, mutation_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The check fails for a target whose renderer renders the unmutated plan.

    Parameters
    ----------
    backend : str
        The target.
    mutation_name : str
        A mutation every target renders.
    monkeypatch : pytest.MonkeyPatch
        Installs the broken renderer.
    """
    renderer, *registered = _RENDERERS[backend]
    unmutated = _plan(_FIXTURE_SOURCES["beta_bernoulli"], backend)

    class Deaf(renderer):
        """The target's renderer, reading the unmutated plan whatever it is given."""

        def render(self, ir: IRProgram) -> panproto.Schema:
            """Render the unmutated plan.

            Parameters
            ----------
            ir : IRProgram
                The plan given, unread.

            Returns
            -------
            panproto.Schema
                The unmutated plan's program.
            """
            return super().render(unmutated)

    monkeypatch.setitem(_RENDERERS, backend, (Deaf, *registered))
    with pytest.raises(AssertionError, match=f"{backend} drops the field"):
        _outcome("beta_bernoulli", backend, mutation_name)


@pytest.mark.parametrize(
    ("source", "name"),
    [
        (
            "let mu = theta + 1.0\n    observe y : Obs <- Normal(loc=mu, scale=1.0)",
            "theta",
        ),
        ("observe y : Obs <- Normal(loc=0.0, scale=1.0)", "theta"),
    ],
    ids=["let", "return"],
)
@pytest.mark.parametrize("backend", _BACKENDS)
def test_every_read_of_an_undeclared_name_is_refused(
    source: str, name: str, backend: str
) -> None:
    """A name read by a let or by the return alone is refused as an argument's is.

    Parameters
    ----------
    source : str
        The steps after the draw the mutation drops.
    name : str
        The name they, or the return, read.
    backend : str
        The target.
    """
    plan = _plan(
        "object Obs : FinSet 30\nobject Values : Real 1\n\n"
        "program reads : Obs -> Values\n"
        "    let theta <- sample Normal(loc=0.0, scale=1.0)\n"
        f"    {source}\n    return theta\n\nexport reads\n",
        backend,
    )
    with pytest.raises(UnsupportedConstruct) as refused:
        _emit_target(_mutate_drop_sample(plan), backend)
    assert refused.value.kinds == [f"program:undeclared-name:reads:{name}"]
