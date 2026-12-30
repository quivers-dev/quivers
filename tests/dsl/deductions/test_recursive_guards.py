"""Rule guards that call recursive computations.

A guard may call a recursive computation when the size-change check proves
it total. The call stays in the guard, the deduction's presentation carries
the recursive computations the guard reaches, and every reader decides the
guard by evaluating those computations: rule search, certificate search and
check, and the kernel, which derives the carried set again from the outer
module and proves it total again instead of trusting the presentation.
"""

import json

import didactic.api as dx
import pytest

from quivers.dsl import loads
from quivers.dsl.parser import parse
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.program import Program
from quivers.qiec import (
    DeductionOutcomes,
    DeductionWitness,
    KernelError,
    QiecModule,
    dumps,
    invoke_entry,
    validate_module,
)
from quivers.qiec import loads as load_core
from quivers.qiec._json import JsonValue
from quivers.qiec.module import NamedComputation
from quivers.qiec.rules import RulePresentation
from quivers.qiec.terms import Call, Var
from quivers.transpile import UnsupportedConstruct, transpile
from quivers.transpile._entry import available_targets
from quivers.transpile.qiec_ir import outcome_capability_diagnostics

SAME_TARGET = """import std.semiring
import std.data as D

object Token : FinSet 2

deduction Same[W = std.semiring.Boolean] : Token -> Token [start=S]
    atoms S, x, y, z, Fwd, Bwd, span, w
    rule backward_same : span(I, K, Fwd(Y, Z)), span(K, J, Bwd(X, Y)) |- span(I, J, Fwd(X, Z)) when target(X) == target(Y)
    lexicon
        "g" : Fwd(Fwd(x, y), z) = w
        "f" : Bwd(Bwd(x, y), Fwd(x, y)) = w
        "h" : Bwd(Bwd(z, y), Fwd(x, y)) = w

define unslash(c : Same.Item) : D.Option[Same.Item * Same.Item] !{} =
    case c
        Same.Fwd(a, b) =>
            return D.Some((a, b))
        Same.Bwd(a, b) =>
            return D.Some((a, b))
        _ =>
            return D.None

#! The category that remains after all of a functor's arguments are taken.
define target(c : Same.Item) : Same.Item !{} =
    let parts <- unslash(c)
    case parts
        D.None =>
            return c
        D.Some((result, _)) =>
            target(result)

define composes(t : String[Fin 2]) : Bool !{} =
    let goal = Same.span(0, 2, Same.Fwd(Same.Bwd(Same.x, Same.y), Same.z))
    let found <- Same.Certificate.search(t, Same.weighted_nil, goal, 1000, 100000, Same.SearchOrder.Earliest)
    case found
        Same.WitnessResult.Proved(proof) =>
            let checked <- Same.Certificate.check(t, Same.weighted_nil, goal, proof)
            case checked
                Same.WitnessResult.Valid =>
                    return true
                _ =>
                    return false
        _ =>
            return false

define composes_same() : Bool !{} =
    composes(["g", "f"])

define composes_different() : Bool !{} =
    composes(["g", "h"])
"""
"""Crossed composition licensed only when both functors share a target."""

DIRECT_TARGET = """
define target(c : Same.Item) : Same.Item !{} =
    case c
        Same.Fwd(a, _) =>
            target(a)
        Same.Bwd(a, _) =>
            target(a)
        _ =>
            return c
"""
"""The same target, recursing on the case's fields without a helper."""

SCORED = (
    SAME_TARGET[: SAME_TARGET.index("define unslash(")]
    .replace("Same[W = std.semiring.Boolean]", "Same")
    .replace("import std.semiring\nimport std.data as D\n", "")
    + DIRECT_TARGET.lstrip("\n")
    + """
object Result : Real 1

define read_mass(rows : Same.Outcomes) : Real !{} =
    case rows motive => Real
        Same.outcome_end =>
            return log(0.0)
        Same.outcome_entry(key, weight, tail) =>
            return weight

program scored : Token -> Result
    let chart = parse(Same, sentence)
    score answer = weight_value(chart)
    return answer

program packed : Token -> Result
    let rows = parse_outcomes(Same, sentence, "item")
    let weight <- read_mass(rows)
    score answer = weight
    return answer

export scored
export packed
"""
)
"""The same deduction with real weights, under a scalar and a packed query."""

WALKING = """import std.semiring

family Crossing : Type deriving (Eq)
    constructor Harmonic : Crossing
    constructor Both : Crossing

family Path : Type deriving (Eq)
    constructor Stop : Crossing -> Path
    constructor Step : Path -> Path

signature Permission
    define permission() : Crossing !{}

module Walking
    export define walk(p : Path) : Crossing !{} =
        case p
            Stop(c) =>
                return c
            Step(rest) =>
                walk(rest)

    export define permission() : Crossing !{} =
        walk(Step(Step(Stop(Harmonic))))

define admits(p : Crossing, crossed : Bool) : Bool !{} =
    case p
        Both =>
            return true
        Harmonic =>
            return crossed == false

object Token : FinSet 2

module Linking(P : Permission)
    export deduction Chart[W = std.semiring.Boolean] : Token -> Token [start=S]
        atoms span, NP, S, Fwd, Bwd
        rule forward : span(I, K, Fwd(X, Y)), span(K, J, Y) |- span(I, J, X) when admits(P.permission(), false)
        rule backward : span(I, K, Y), span(K, J, Bwd(X, Y)) |- span(I, J, X) when admits(P.permission(), true)
        lexicon
            "kim" : NP = NP
            "sleeps" : Bwd(S, NP) = S
            "see" : Fwd(S, NP) = S

module Walked = Linking(Walking)

define proves(t : String[Fin 2]) : Bool !{} =
    let goal = Walked.Chart.span(0, 2, Walked.Chart.S)
    let found <- Walked.Chart.Certificate.search(t, Walked.Chart.weighted_nil, goal, 100, 10000, Walked.Chart.SearchOrder.Earliest)
    case found
        Walked.Chart.WitnessResult.Proved(proof) =>
            let checked <- Walked.Chart.Certificate.check(t, Walked.Chart.weighted_nil, goal, proof)
            case checked
                Walked.Chart.WitnessResult.Valid =>
                    return true
                _ =>
                    return false
        _ =>
            return false

define proves_see_kim() : Bool !{} =
    proves(["see", "kim"])

define proves_kim_sleeps() : Bool !{} =
    proves(["kim", "sleeps"])
"""
"""A module parameter's member that a structural recursion supplies."""

OPAQUE = """import std.semiring

family Path : Type deriving (Eq)
    constructor Stop : Bool -> Path
    constructor Step : Path -> Path

define peel(p : Path) : Path !{} =
    case p
        Stop(_) =>
            return p
        Step(rest) =>
            return rest

define walk(p : Path) : Bool !{} =
    case p
        Stop(b) =>
            return b
        Step(_) =>
            let q <- peel(p)
            walk(q)

object Token : FinSet 2

deduction Chart[W = std.semiring.Boolean] : Token -> Token [start=S]
    atoms span, NP, S, Fwd
    rule forward : span(I, K, Fwd(X, Y)), span(K, J, Y) |- span(I, J, X) when walk(Step(Stop(true)))
    lexicon
        "kim" : NP = NP
        "see" : Fwd(S, NP) = S
"""
"""A decrease that only the body of a called computation could show."""

MUTUAL = """import std.semiring

family Category : Type deriving (Eq)
    constructor Atom : String -> Category
    constructor Back : Category, Category -> Category

define left(c : Category) : String !{} =
    case c
        Atom(name) =>
            return name
        Back(x, y) =>
            right(x)

define right(c : Category) : String !{} =
    case c
        Atom(name) =>
            return name
        Back(x, y) =>
            left(y)

object Token : FinSet 2

deduction Licensed[W = std.semiring.Boolean] : Token -> Token [start=S]
    atoms S, NP, Bwd, Fwd, span
    rule forward : span(I, K, Fwd(X, Y)), span(K, J, Y) |- span(I, J, X) when left(Back(Back(Atom("x"), Atom("forward")), Atom("y"))) == "forward"
    rule backward : span(I, K, Y), span(K, J, Bwd(X, Y)) |- span(I, J, X) when right(Back(Atom("backward"), Atom("y"))) == "backward"
    lexicon
        "kim" : NP = NP
        "sleeps" : Bwd(S, NP) = S
        "see" : Fwd(S, NP) = S

define proved(t : String[Fin 2]) : Bool !{} =
    let goal = Licensed.span(0, 2, Licensed.S)
    let found <- Licensed.Certificate.search(t, Licensed.weighted_nil, goal, 100, 10000, Licensed.SearchOrder.Earliest)
    case found
        Licensed.WitnessResult.Proved(proof) =>
            let checked <- Licensed.Certificate.check(t, Licensed.weighted_nil, goal, proof)
            case checked
                Licensed.WitnessResult.Valid =>
                    return true
                _ =>
                    return false
        _ =>
            return false

define proves_see_kim() : Bool !{} =
    proved(["see", "kim"])

define proves_kim_sleeps() : Bool !{} =
    proved(["kim", "sleeps"])
"""
"""Mutual recursion whose descent passes from one computation to the other."""


def _run(program: Program, query: str) -> bool:
    """Run a zero-argument Bool query of a loaded program.

    Parameters
    ----------
    program : Program
        The loaded program.
    query : str
        The query's name.

    Returns
    -------
    bool
        Its value.
    """
    return bool(invoke_entry(_core(program), query, ()).value)


def _core(program: Program) -> QiecModule:
    """The checked core of a loaded program.

    Parameters
    ----------
    program : Program
        The loaded program.

    Returns
    -------
    QiecModule
        Its QIEC module.
    """
    core = program.qiec
    assert isinstance(core, QiecModule)
    return core


def _same_target(variant: str = "") -> Program:
    """Load the same-target deduction, optionally with another `target`.

    Parameters
    ----------
    variant : str
        A replacement definition of `target`, or empty for the one that
        calls `unslash`.

    Returns
    -------
    Program
        The loaded program.
    """
    source = SAME_TARGET
    if variant:
        start = source.index("#! The category")
        end = source.index("define composes(")
        source = source[:start] + variant.lstrip("\n") + "\n" + source[end:]
    return loads(source)


def _presentation(module: QiecModule) -> tuple[int, RulePresentation]:
    """Find the first deduction handler that carries a presentation.

    Parameters
    ----------
    module : QiecModule
        A checked module with a deduction.

    Returns
    -------
    tuple of int and RulePresentation
        The handler's position and its presentation.
    """
    for position, handler in enumerate(module.handlers):
        foreign = handler.foreign
        if isinstance(foreign, DeductionWitness | DeductionOutcomes):
            presentation = foreign.presentation
            assert isinstance(presentation, RulePresentation)
            return position, presentation
    raise AssertionError("the module has no deduction presentation")


def _with_presentation(
    module: QiecModule, position: int, presentation: RulePresentation
) -> QiecModule:
    """Replace one deduction handler's presentation.

    Parameters
    ----------
    module : QiecModule
        The module.
    position : int
        The handler's position.
    presentation : RulePresentation
        The presentation it should carry.

    Returns
    -------
    QiecModule
        The module with that handler changed and nothing else.
    """
    handler = module.handlers[position]
    foreign = handler.foreign
    assert isinstance(foreign, DeductionWitness | DeductionOutcomes)
    handlers = list(module.handlers)
    handlers[position] = handler.with_(foreign=foreign.with_(presentation=presentation))
    return module.with_(handlers=tuple(handlers))


@pytest.mark.parametrize("variant", ("", DIRECT_TARGET), ids=("unslash", "direct"))
def test_a_guard_composes_functors_with_the_same_target(variant: str):
    program = _same_target(variant)
    assert _run(program, "composes_same")
    assert not _run(program, "composes_different")


def test_the_presentation_carries_exactly_the_recursive_callees():
    module = _core(_same_target())
    _, presentation = _presentation(module)
    assert sorted(item.name for item in presentation.total) == ["target", "unslash"]
    (guard,) = presentation.conditions
    names = {item.name for item in presentation.to_module().computations}
    assert {guard.name, "target", "unslash"} <= names


def _spinning(computation: NamedComputation) -> NamedComputation:
    """The same computation, made to call itself on its own argument.

    Parameters
    ----------
    computation : NamedComputation
        A pure computation of one parameter.

    Returns
    -------
    NamedComputation
        The computation whose body is the call of itself on its unchanged
        parameter.
    """
    (parameter,) = computation.parameters
    return computation.with_(
        body=Call(
            callee=computation.id,
            name=computation.name,
            static_arguments=(),
            arguments=(Var(local=parameter),),
            result_type=computation.type.result,
            effects=computation.type.effects,
            origin=computation.origin,
        )
    )


def test_the_kernel_derives_the_carried_computations_again():
    module = _core(loads(SCORED))
    position, presentation = _presentation(module)
    validate_module(module)
    # A presentation that drops a carried computation no longer resolves
    # its guard's call.
    with pytest.raises(dx.ValidationError, match="unknown computation"):
        presentation.with_(total=())
    (target,) = (item for item in presentation.total if item.name == "target")
    spinning = _spinning(target)
    tampered = _with_presentation(
        module,
        position,
        presentation.with_(
            total=tuple(
                spinning if item.id == target.id else item
                for item in presentation.total
            )
        ),
    )
    with pytest.raises(KernelError, match="must carry exactly the outer module's"):
        validate_module(tampered)
    # The outer module and the presentation agree on a spinning `target`;
    # the kernel proves totality again and refuses.
    outer = tampered.with_(
        computations=tuple(
            _spinning(item) if item.id == target.id else item
            for item in tampered.computations
        )
    )
    with pytest.raises(KernelError, match="cycle with no decrease"):
        validate_module(outer)


def _wire_presentations(module: QiecModule) -> list[frozenset[str]]:
    """The field names of each encoded rule presentation of a module.

    Parameters
    ----------
    module : QiecModule
        A checked module.

    Returns
    -------
    list of frozenset of str
        For every encoded record that has both rules and conditions, the
        names of the fields it encodes, in document order.
    """
    found: list[frozenset[str]] = []
    pending: list[JsonValue] = [json.loads(dumps(module))]
    while pending:
        node = pending.pop(0)
        if isinstance(node, dict):
            fields = node.get("fields")
            if isinstance(fields, list):
                names = frozenset(
                    name
                    for field in fields
                    if isinstance(field, dict)
                    and isinstance(name := field.get("name"), str)
                )
                if {"rules", "conditions"} <= names:
                    found.append(names)
            pending.extend(node.values())
        elif isinstance(node, list):
            pending.extend(node)
    return found


def test_the_carried_computations_survive_the_wire():
    module = _core(_same_target())
    _, presentation = _presentation(module)
    restored = load_core(dumps(module))
    assert isinstance(restored, QiecModule)
    _, again = _presentation(restored)
    assert again.total == presentation.total
    encoded = _wire_presentations(module)
    assert encoded and all("total" in item for item in encoded)


def test_a_presentation_without_recursive_callees_omits_the_field():
    plain = SAME_TARGET.replace("when target(X) == target(Y)", "when X != Y")
    module = _core(loads(plain))
    _, presentation = _presentation(module)
    assert presentation.total == ()
    encoded = _wire_presentations(module)
    assert encoded and not any("total" in item for item in encoded)


def test_a_module_parameters_member_may_recurse_structurally():
    program = loads(WALKING)
    assert _run(program, "proves_see_kim")
    assert not _run(program, "proves_kim_sleeps")


def test_a_decrease_behind_a_call_is_refused():
    with pytest.raises(QiecDiagnosticError) as refusal:
        loads(OPAQUE)
    message = str(refusal.value)
    assert "[qiec-deduction-rule-guard]" in message
    assert "does not prove total by the size-change check" in message
    assert "cycle with no decrease" in message
    assert "walk -> " in message or "walk)" in message


def test_mutual_recursion_that_descends_is_accepted():
    program = loads(MUTUAL)
    assert _run(program, "proves_see_kim")
    assert not _run(program, "proves_kim_sleeps")


def test_a_spinning_target_is_refused_naming_the_call():
    spin = """
define target(c : Same.Item) : Same.Item !{} =
    target(c)
"""
    with pytest.raises(QiecDiagnosticError) as refusal:
        _same_target(spin)
    message = str(refusal.value)
    assert "guard 'Same.when_backward_same' reaches a recursive computation" in message
    assert "calls 'target' in a cycle with no decrease (target -> target)" in message


@pytest.mark.parametrize("target", available_targets())
def test_every_target_refuses_the_recursive_guard_where_it_is_used(target: str):
    module = _core(loads(SCORED))
    (diagnosis,) = (
        item
        for item in outcome_capability_diagnostics(module, target)
        if item.computation == "scored"
    )
    assert diagnosis.kind == "qiec:capability:deduction-rule-guard:scored"
    assert "Same.when_backward_same" in diagnosis.detail
    origin = diagnosis.origin
    assert origin is not None and origin.line is not None
    assert "let chart = parse(" in SCORED.splitlines()[origin.line - 1]
    with pytest.raises(UnsupportedConstruct, match="deduction-rule-guard") as refusal:
        transpile(parse(SCORED), target=target)
    assert target in str(refusal.value)


def test_a_guard_calls_a_recursive_helper_at_a_closed_type():
    helper = DIRECT_TARGET.replace(
        "target(c : Same.Item)", "target_of[A : Type](c : Same.Item, extra : A)"
    ).replace("target(a)", "target_of[A](a, extra)")
    program = _same_target(
        helper
        + """
define target(c : Same.Item) : Same.Item !{} =
    target_of[Int](c, 42)
"""
    )
    assert _run(program, "composes_same")
    assert not _run(program, "composes_different")


def test_a_view_computation_may_return_a_non_boolean_carrier():
    from quivers.qiec._deduction_guards import _check_guard_body
    from quivers.qiec.rules import RuleError

    module = _core(loads("define position(i : Int) : Int !{} =\n    return i\n"))
    position = next(c for c in module.computations if c.name == "position")
    _check_guard_body(position, result=None)
    with pytest.raises(RuleError, match="returns Int"):
        _check_guard_body(position)


def test_a_guard_refuses_a_cycle_at_changing_static_arguments():
    helper = DIRECT_TARGET.replace(
        "target(c : Same.Item)", "target_of[A : Type](c : Same.Item, extra : A)"
    ).replace("target(a)", "target_of[Bool](a, true)")
    with pytest.raises(
        QiecDiagnosticError, match="target_of.*changing static arguments"
    ):
        _same_target(
            helper
            + """
define target(c : Same.Item) : Same.Item !{} =
    target_of[Int](c, 42)
"""
        )
