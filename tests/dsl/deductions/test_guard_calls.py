"""Rule guards that call computations.

A guard may call a pure computation of its module. A call of a
computation that reaches no cycle is inlined, and the inlined body is
checked as one guard: a callee that applies a primitive that is not total
is refused, naming what it does, and a callee that performs effects is
refused by the row check, since a guard's row is empty. A call of a
recursive computation stays when the size-change check proves it total,
as it does for structural recursion; a cycle of calls that does not
decrease is refused, naming the call along it.

A guard may call a member of a module parameter. In the checking program,
which checks a functor's body once at its parameters' signatures, the
member is an abstract computation and the guard is checked relative to it;
each instance discharges the member's totality on the member it supplies.
"""

import didactic.api as dx
import pytest

from quivers.dsl import loads
from quivers.dsl.ast_nodes import Module
from quivers.dsl.meta import expand_meta
from quivers.dsl.modules import MappingLoader, interpret_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.program import Program
from quivers.qiec import invoke_entry
from quivers.testing.runner import check_module
from tests._qvr_outcomes import qvr_outcomes

HEADER = """import std.semiring

object Token : FinSet 2
"""

QUERY = """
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

test "the guard admits the forward step" =
    expect proved(["see", "kim"])

test "the guard refuses the backward step" =
    expect not proved(["kim", "sleeps"])
"""

LICENSED = """
deduction Licensed[W = std.semiring.Boolean] : Token -> Token [start=S]
    atoms S, NP, Bwd, Fwd, span
    rule forward : span(I, K, Fwd(X, Y)), span(K, J, Y) |- span(I, J, X) when {forward}
    rule backward : span(I, K, Y), span(K, J, Bwd(X, Y)) |- span(I, J, X) when {backward}
    lexicon
        "kim" : NP = NP
        "sleeps" : Bwd(S, NP) = S
        "see" : Fwd(S, NP) = S
"""

PERMITTED = """
define permitted(rule : String) : Bool !{} =
    return rule != "backward"
"""

THROUGH = """
define refused(rule : String) : Bool !{} =
    let allowed <- permitted(rule)
    return allowed == false
"""

CROSSING = """
family Crossing : Type deriving (Eq)
    constructor Harmonic : Crossing
    constructor Both : Crossing

define permission() : Crossing !{} =
    return Harmonic

define admits(p : Crossing, crossed : Bool) : Bool !{} =
    case p
        Both =>
            return true
        Harmonic =>
            return crossed == false
"""

ADMITTED = {
    "direct": (PERMITTED, 'permitted("forward")', 'permitted("backward")'),
    "through-a-computation": (
        PERMITTED + THROUGH,
        'refused("forward") == false',
        'refused("backward") == false',
    ),
    "nested-calls": (
        CROSSING,
        "admits(permission(), false)",
        "admits(permission(), true)",
    ),
}

TARGET = """
family Category : Type deriving (Eq)
    constructor Atom : String -> Category
    constructor Back : Category, Category -> Category

define target(c : Category) : Category !{} =
    case c
        Atom(_) =>
            return c
        Back(x, _) =>
            target(x)

define permitted(rule : String) : Bool !{} =
    let t <- target(Back(Atom(rule), Atom("kim")))
    return t == Atom("forward")
"""

ADMITTED["structural-recursion"] = (
    TARGET,
    'permitted("forward")',
    'permitted("backward")',
)


def _source(definitions: str, forward: str, backward: str) -> str:
    """A module whose two rules are guarded by the given conditions.

    Parameters
    ----------
    definitions : str
        The computations the guards call.
    forward, backward : str
        The conditions of the forward and the backward rule.

    Returns
    -------
    str
        The module, with a query that searches and checks a certificate.
    """
    deduction = LICENSED.replace("{forward}", forward).replace("{backward}", backward)
    return HEADER + definitions + deduction + QUERY


def _outcomes(source: str) -> dict[str, str]:
    """Each QVR test's outcome in a source, by title.

    Parameters
    ----------
    source : str
        The module.

    Returns
    -------
    dict of str to str
        The status of each test.
    """
    flat = interpret_source(source, loader=MappingLoader({}))
    expansion = expand_meta(flat.module, module_name="main", file_path="main.qvr")
    checked = check_module(expansion.module, "main.qvr")
    return qvr_outcomes(checked, expansion.module.tests)


@pytest.mark.parametrize(
    ("definitions", "forward", "backward"), ADMITTED.values(), ids=list(ADMITTED)
)
def test_a_guard_calls_a_pure_computation(
    definitions: str, forward: str, backward: str
):
    outcomes = _outcomes(_source(definitions, forward, backward))
    assert outcomes == dict.fromkeys(outcomes, "passed")
    assert len(outcomes) == 2


SPIN = """
family Category : Type deriving (Eq)
    constructor Atom : String -> Category
    constructor Back : Category, Category -> Category

define spin(c : Category) : Category !{} =
    spin(c)

define permitted(rule : String) : Bool !{} =
    let t <- spin(Atom(rule))
    return t == Atom("forward")
"""

MUTUAL = """
define even(n : Int) : Bool !{} =
    if n == 0 then
        return true
    else
        odd(n - 1)

define odd(n : Int) : Bool !{} =
    if n == 0 then
        return false
    else
        even(n - 1)

define permitted(rule : String) : Bool !{} =
    even(2)
"""

EFFECTFUL = """
effect Ask
    ask : String -> Bool

instance asking : Ask

define permitted(rule : String) : Bool !{asking} =
    let answer <- perform asking.ask(rule)
    return answer
"""

PARTIAL = """
define permitted(rule : String) : Bool !{} =
    return 7 % 2 == 1
"""

REFUSED = {
    "no-decrease": (
        SPIN,
        "guard 'Licensed.when_forward' reaches a recursive computation that "
        "Quivers does not prove total by the size-change check: calls 'spin' in "
        "a cycle with no decrease (spin -> spin)",
    ),
    "mutual-recursion-on-integers": (
        MUTUAL,
        "calls 'odd' in a cycle with no decrease (even -> odd -> even)",
    ),
    "partial-primitive": (PARTIAL, "which is not total"),
}


@pytest.mark.parametrize(
    ("definitions", "message"), REFUSED.values(), ids=list(REFUSED)
)
def test_a_guard_may_not_call_what_may_not_terminate(definitions: str, message: str):
    source = _source(definitions, 'permitted("forward")', 'permitted("backward")')
    with pytest.raises(QiecDiagnosticError) as refusal:
        _outcomes(source)
    assert message in str(refusal.value)
    assert "[qiec-deduction-rule-guard]" in str(refusal.value)


def test_a_guard_may_not_call_a_computation_that_performs_effects():
    source = _source(EFFECTFUL, 'permitted("forward")', 'permitted("backward")')
    with pytest.raises(QiecDiagnosticError) as refusal:
        _outcomes(source)
    assert "[qiec-row]" in str(refusal.value)
    assert (
        "computation body has effect row !{asking : Ask}, not declared row !{}"
        in str(refusal.value)
    )


NAMED = """
define permitted(rule : String) : Bool !{} =
    return rule != "backward"

define forward_only(i : Int, k : Int, j : Int) : Bool !{} =
    let allowed <- permitted("forward")
    return allowed

define backward_only(i : Int, k : Int, j : Int) : Bool !{} =
    let allowed <- permitted("backward")
    return allowed

deduction Licensed[W = std.semiring.Boolean] : Token -> Token [start=S]
    atoms S, NP, Bwd, Fwd, span
    rule forward : span(I, K, Fwd(X, Y)), span(K, J, Y) |- span(I, J, X) #[guard=forward_only]
    rule backward : span(I, K, Y), span(K, J, Bwd(X, Y)) |- span(I, J, X) #[guard=backward_only]
    lexicon
        "kim" : NP = NP
        "sleeps" : Bwd(S, NP) = S
        "see" : Fwd(S, NP) = S
"""


def test_a_named_guard_calls_a_pure_computation():
    outcomes = _outcomes(HEADER + NAMED + QUERY)
    assert outcomes == dict.fromkeys(outcomes, "passed")
    assert len(outcomes) == 2


PERMISSION = """import std.semiring

family Crossing : Type deriving (Eq)
    constructor Harmonic : Crossing
    constructor Both : Crossing

signature Permission
    define permission() : Crossing !{}

module Constant
    export define permission() : Crossing !{} =
        return Both

module HarmonicOnly
    export define permission() : Crossing !{} =
        return Harmonic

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
"""

INSTANCE = """
module {name} = Linking({argument})

define {name}_proves_{words}() : Bool !{{}} =
    let t = [{tokens}]
    let goal = {name}.Chart.span(0, 2, {name}.Chart.S)
    let found <- {name}.Chart.Certificate.search(t, {name}.Chart.weighted_nil, goal, 100, 10000, {name}.Chart.SearchOrder.Earliest)
    case found
        {name}.Chart.WitnessResult.Proved(proof) =>
            let checked <- {name}.Chart.Certificate.check(t, {name}.Chart.weighted_nil, goal, proof)
            case checked
                {name}.Chart.WitnessResult.Valid =>
                    return true
                _ =>
                    return false
        _ =>
            return false
"""


def _instance(name: str, argument: str, tokens: tuple[str, str]) -> str:
    """An instance of the linking functor with a query over two words.

    Parameters
    ----------
    name : str
        The instance's name.
    argument : str
        The module it applies the functor to.
    tokens : tuple of str
        The two words the query proves a sentence from.

    Returns
    -------
    str
        The instance and its zero-argument query, which searches for a
        certificate and checks it.
    """
    return INSTANCE.format(
        name=name,
        argument=argument,
        words="_".join(tokens),
        tokens=", ".join(f'"{token}"' for token in tokens),
    )


def _proves(program: Program, query: str) -> bool:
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
    return bool(invoke_entry(program.qiec, query, ()).value)


def test_a_guard_calls_a_module_parameters_member_at_each_instance():
    source = (
        PERMISSION
        + _instance("Permissive", "Constant", ("kim", "sleeps"))
        + _instance("Permissive", "Constant", ("see", "kim")).split("\n", 3)[3]
        + _instance("Restrictive", "HarmonicOnly", ("kim", "sleeps"))
        + _instance("Restrictive", "HarmonicOnly", ("see", "kim")).split("\n", 3)[3]
    )
    program = loads(source)
    assert _proves(program, "Permissive_proves_kim_sleeps")
    assert _proves(program, "Permissive_proves_see_kim")
    assert not _proves(program, "Restrictive_proves_kim_sleeps")
    assert _proves(program, "Restrictive_proves_see_kim")


ARGUMENTS = {
    "recursive": (
        """
module Looping
    export define permission() : Crossing !{} =
        permission()
""",
        "calls 'Looping.permission' in a cycle with no decrease "
        "(Looping.permission -> Looping.permission)",
    ),
    "not-total": (
        """
module Odd
    export define permission() : Crossing !{} =
        if 7 % 2 == 1 then
            return Both
        else
            return Harmonic
""",
        "which is not total",
    ),
}


@pytest.mark.parametrize(
    ("argument", "message"), ARGUMENTS.values(), ids=list(ARGUMENTS)
)
def test_an_instance_discharges_its_members_totality(argument: str, message: str):
    name = argument.split()[1]
    source = PERMISSION + argument + f"\nmodule Bad = Linking({name})\n"
    with pytest.raises(QiecDiagnosticError) as refusal:
        loads(source)
    assert message in str(refusal.value)
    assert "[qiec-deduction-rule-guard]" in str(refusal.value)
    # The instance is named by the module it applies the functor to.
    assert "guard 'Chart.when_" in str(refusal.value)
    assert str(refusal.value).endswith(f"(in the instance Linking({name}))")


def test_only_a_checking_program_states_abstract_computations():
    with pytest.raises(dx.ValidationError) as refusal:
        Module(abstract=("permitted",))
    assert "only a checking program states abstract computations" in str(refusal.value)


def test_only_a_checking_core_has_abstract_computations():
    program = loads(PERMISSION + _instance("Permissive", "Constant", ("see", "kim")))
    core = program.qiec
    assert not core.checking and not core.abstract
    with pytest.raises(dx.ValidationError) as refusal:
        core.with_(abstract=(core.computations[0].id,))
    assert "only a checking program has abstract computations" in str(refusal.value)


def test_a_guard_calls_a_definition_local_to_the_functor():
    from textwrap import indent

    start = PERMISSION.index("define admits(")
    end = PERMISSION.index("object Token")
    inner = indent(PERMISSION[start:end], "    ")
    source = (PERMISSION[:start] + PERMISSION[end:]).replace(
        "    export deduction Chart", inner + "    export deduction Chart"
    )
    program = loads(
        source + _instance("Restrictive", "HarmonicOnly", ("kim", "sleeps"))
    )
    assert not _proves(program, "Restrictive_proves_kim_sleeps")
