"""One proof of totality per computation, and none that outlives what it read.

A computation proved total keeps the proof with the declarations it read.
These tests count the computations the size-change check interprets, require
that equal declarations share one proof, and require that a computation is
judged again as soon as anything its proof read is different.
"""

from collections import Counter, OrderedDict
from collections.abc import Iterator

import pytest

from quivers.dsl import loads
from quivers.qiec import QiecModule
from quivers.qiec import totality
from quivers.qiec.identifiers import ComputationId
from quivers.qiec.module import NamedComputation
from quivers.qiec.terms import Call, Return, Var
from quivers.qiec.totality import SizeChange, TotalityError, prove_total

PATHS = """import std.semiring

family Path : Type deriving (Eq)
    constructor Stop : Bool -> Path
    constructor Step : Path -> Path
"""

WALK = (
    PATHS
    + """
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
        Step(rest) =>
            let q <- peel(rest)
            walk(rest)

define asks(p : Path) : Bool !{} =
    walk(Step(p))
"""
)

GUARDS = (
    PATHS
    + """
define walk(p : Path) : Bool !{} =
    case p
        Stop(b) =>
            return b
        Step(rest) =>
            walk(rest)

define even(p : Path) : Bool !{} =
    case p
        Stop(_) =>
            return true
        Step(rest) =>
            odd(rest)

define odd(p : Path) : Bool !{} =
    case p
        Stop(_) =>
            return false
        Step(rest) =>
            even(rest)

define admits(p : Path) : Bool !{} =
    let e <- even(p)
    let w <- walk(p)
    return e == w

object Token : FinSet 2

deduction Chart[W = std.semiring.Boolean] : Token -> Token [start=S]
    atoms span, NP, S, Fwd, Bwd
    rule forward : span(I, K, Fwd(X, Y)), span(K, J, Y) |- span(I, J, X) when admits(Step(Stop(true)))
    rule backward : span(I, K, Y), span(K, J, Bwd(X, Y)) |- span(I, J, X) when admits(Step(Step(Stop(true))))
    lexicon
        "kim" : NP = NP
        "sleeps" : Bwd(S, NP) = S

deduction Other[W = std.semiring.Boolean] : Token -> Token [start=S]
    atoms span, NP, S, Fwd, Bwd
    rule forward : span(I, K, Fwd(X, Y)), span(K, J, Y) |- span(I, J, X) when admits(Stop(true))
    rule backward : span(I, K, Y), span(K, J, Bwd(X, Y)) |- span(I, J, X) when admits(Step(Stop(false)))
    lexicon
        "kim" : NP = NP
        "sleeps" : Bwd(S, NP) = S

define goal() : Chart.Item !{} =
    return Chart.span(0, 2, Chart.S)

define other_goal() : Other.Item !{} =
    return Other.span(0, 2, Other.S)
"""
)


@pytest.fixture(autouse=True)
def _no_earlier_proof(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the proofs of equal declarations in other tests out of this one.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        The patcher.
    """
    monkeypatch.setattr(totality, "_DECLARATIONS", OrderedDict())


@pytest.fixture
def interpreted(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[NamedComputation]]:
    """Every computation whose body the check interprets for its size changes.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        The patcher.

    Yields
    ------
    list of NamedComputation
        One entry per interpretation, in order; the test may clear it.
    """
    found: list[NamedComputation] = []
    inner = totality._Interpreter.size_changes

    def recorded(
        self: totality._Interpreter, component: frozenset[ComputationId]
    ) -> tuple[SizeChange, ...]:
        """Record the component's computations and interpret them."""
        found.extend(self.computations[identity] for identity in component)
        return inner(self, component)

    monkeypatch.setattr(totality._Interpreter, "size_changes", recorded)
    yield found


def _computations(source: str) -> dict[str, NamedComputation]:
    """The checked computations of a module, by local name.

    Parameters
    ----------
    source : str
        The module.

    Returns
    -------
    dict of str to NamedComputation
        Each computation, by the name after its module prefix.
    """
    core = loads(source).qiec
    assert isinstance(core, QiecModule)
    return {item.name.rsplit(".", 1)[-1]: item for item in core.computations}


def _by_id(
    computations: dict[str, NamedComputation],
) -> dict[ComputationId, NamedComputation]:
    """The computations by identity.

    Parameters
    ----------
    computations : dict of str to NamedComputation
        The computations by name.

    Returns
    -------
    dict of ComputationId to NamedComputation
        The same computations.
    """
    return {item.id: item for item in computations.values()}


def _spinning(computation: NamedComputation) -> NamedComputation:
    """The computation with a body that calls it on its own parameter.

    Parameters
    ----------
    computation : NamedComputation
        A pure computation of one parameter.

    Returns
    -------
    NamedComputation
        The same declaration, which no longer terminates.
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


def _returning_its_first_parameter(computation: NamedComputation) -> NamedComputation:
    """The computation with a body that returns its first parameter.

    Parameters
    ----------
    computation : NamedComputation
        A pure computation, of its first parameter's type.

    Returns
    -------
    NamedComputation
        The same declaration, whose result is no smaller than its argument.
    """
    parameter = computation.parameters[0]
    return computation.with_(body=Return(value=Var(local=parameter)))


def test_a_load_proves_each_declaration_total_once(interpreted: list[NamedComputation]):
    module = loads(GUARDS).qiec
    assert isinstance(module, QiecModule)
    assert {"walk", "even", "odd"} <= {item.name for item in interpreted}
    assert set(Counter(interpreted).values()) == {1}


def test_equal_declarations_share_one_proof(interpreted: list[NamedComputation]):
    first, second = _computations(WALK), _computations(WALK)
    assert first["walk"].body is not second["walk"].body
    assert first["walk"] == second["walk"]
    prove_total((first["asks"],), _by_id(first))
    assert {item.name for item in interpreted} == {"asks", "walk", "peel"}
    interpreted.clear()
    prove_total((second["asks"],), _by_id(second))
    assert not interpreted


def test_the_declarations_held_are_bounded(
    interpreted: list[NamedComputation], monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(totality, "_HELD", 2)
    named = _computations(WALK)
    prove_total((named["asks"],), _by_id(named))
    assert len(totality._DECLARATIONS) == 2
    interpreted.clear()
    again = _computations(WALK)
    prove_total((again["asks"],), _by_id(again))
    assert {item.name for item in interpreted} >= {"peel"}
    stale = {**again, "peel": _spinning(again["peel"])}
    with pytest.raises(TotalityError, match="'peel' in a cycle"):
        prove_total((again["asks"],), _by_id(stale))


def test_another_total_callee_is_a_new_proof(interpreted: list[NamedComputation]):
    named = _computations(WALK)
    prove_total((named["asks"],), _by_id(named))
    interpreted.clear()
    other = {**named, "peel": _returning_its_first_parameter(named["peel"])}
    prove_total((other["asks"],), _by_id(other))
    assert {item.name for item in interpreted} == {"asks", "walk", "peel"}


def test_a_proved_computation_serves_every_caller(
    interpreted: list[NamedComputation],
):
    named = _computations(WALK)
    known = _by_id(named)
    prove_total((named["walk"],), known)
    interpreted.clear()
    prove_total((named["asks"],), known)
    assert [item.name for item in interpreted] == ["asks"]
    interpreted.clear()
    prove_total((named["asks"], named["walk"], named["peel"]), known)
    assert not interpreted


@pytest.mark.parametrize("changed", ("peel", "walk"))
@pytest.mark.parametrize("root", ("walk", "asks"))
def test_a_changed_body_is_refused_after_a_proof(root: str, changed: str):
    named = _computations(WALK)
    prove_total((named[root],), _by_id(named))
    stale = {**named, changed: _spinning(named[changed])}
    with pytest.raises(TotalityError) as refusal:
        prove_total((stale[root],), _by_id(stale))
    assert f"calls {changed!r} in a cycle with no decrease" in str(refusal.value)
    # The computations the proof read are still proved by it.
    prove_total((named[root],), _by_id(named))


def test_a_callee_proved_among_other_bodies_does_not_prove_its_caller():
    named = _computations(WALK)
    stale = {**named, "peel": _spinning(named["peel"])}
    prove_total((named["asks"],), _by_id(named))
    # ``walk`` keeps the body the proof of ``asks`` read, and calls another.
    for _ in range(2):
        with pytest.raises(TotalityError, match="'peel' in a cycle"):
            prove_total((named["asks"],), _by_id(stale))


def test_a_proof_is_not_reused_where_a_callee_is_abstract():
    named = _computations(WALK.replace("walk(rest)", "walk(q)", 1))
    known = _by_id(named)
    prove_total((named["asks"],), known)
    with pytest.raises(TotalityError, match="cycle with no decrease"):
        prove_total((named["asks"],), known, frozenset({named["peel"].id}))
    prove_total((named["asks"],), known)


def test_a_proof_under_an_abstract_callee_needs_it_abstract():
    named = _computations(WALK)
    known = _by_id(named)
    prove_total((named["asks"],), known, frozenset({named["peel"].id}))
    unknown = {key: item for key, item in known.items() if key != named["peel"].id}
    with pytest.raises(TotalityError, match="whose body is not known"):
        prove_total((named["asks"],), unknown)


def test_a_changed_result_of_a_callee_is_read_again():
    named = _computations(
        PATHS
        + """
define part(p : Path, q : Path) : Path !{} =
    case p
        Stop(_) =>
            return q
        Step(rest) =>
            return rest

define walk(p : Path) : Bool !{} =
    case p
        Stop(b) =>
            return b
        Step(rest) =>
            let q <- part(p, rest)
            walk(q)
"""
    )
    prove_total((named["walk"],), _by_id(named))
    changed = {**named, "part": _returning_its_first_parameter(named["part"])}
    with pytest.raises(TotalityError, match="walk -> walk"):
        prove_total((changed["walk"],), _by_id(changed))


def test_a_proof_reads_the_order_of_the_parameters():
    named = _computations(
        PATHS
        + """
define grow(p : Path, q : Path) : Bool !{} =
    case p
        Stop(b) =>
            return b
        Step(rest) =>
            grow(rest, Step(p))

define begins(p : Path) : Bool !{} =
    grow(p, p)
"""
    )
    grow = named["grow"]
    prove_total((named["begins"],), _by_id(named))
    turned = grow.with_(parameters=grow.parameters[::-1])
    with pytest.raises(TotalityError, match="grow -> grow"):
        prove_total((named["begins"],), _by_id({**named, "grow": turned}))


def test_a_proof_reads_the_effects_of_the_type():
    named = _computations(
        WALK
        + """
effect Ask
    ask : String -> Bool

instance asking : Ask

define asked(rule : String) : Bool !{asking} =
    let answer <- perform asking.ask(rule)
    return answer
"""
    )
    prove_total((named["asks"],), _by_id(named))
    walk = named["walk"]
    typed = walk.with_(type=walk.type.with_(effects=named["asked"].type.effects))
    with pytest.raises(TotalityError, match="'walk' performs effects"):
        prove_total((named["asks"],), _by_id({**named, "walk": typed}))


@pytest.mark.parametrize(
    ("first", "second"),
    (("same(rest)", "same(p)"), ("left(rest, p)", "right(rest, p)")),
    ids=("another-argument", "another-helper"),
)
def test_a_result_is_that_of_one_helper_at_its_arguments(first: str, second: str):
    source = (
        PATHS
        + f"""
define same(p : Path) : Path !{{}} =
    return p

define left(p : Path, q : Path) : Path !{{}} =
    return p

define right(p : Path, q : Path) : Path !{{}} =
    return q

define walk(p : Path) : Bool !{{}} =
    case p
        Stop(b) =>
            return b
        Step(rest) =>
            let smaller <- {first}
            let whole <- {second}
            walk(NEXT)
"""
    )
    descending = _computations(source.replace("NEXT", "smaller"))
    prove_total((descending["walk"],), _by_id(descending))
    standing = _computations(source.replace("NEXT", "whole"))
    with pytest.raises(TotalityError, match="walk -> walk"):
        prove_total((standing["walk"],), _by_id(standing))


def test_a_helper_is_interpreted_once_per_argument(monkeypatch: pytest.MonkeyPatch):
    depth = 12
    helpers = "".join(
        f"""
define twice{level}(p : Path) : Path !{{}} =
    let q <- twice{level - 1}(p)
    twice{level - 1}(q)
"""
        for level in range(1, depth + 1)
    )
    named = _computations(
        PATHS
        + """
define twice0(p : Path) : Path !{} =
    case p
        Stop(_) =>
            return p
        Step(rest) =>
            return rest
"""
        + helpers
    )
    calls: Counter[str] = Counter()
    inner = totality._Interpreter.computation

    def counted(self, term, env):
        """Count one step, within a bound linear in the number of helpers.

        Two abstract arguments reach each helper: the parameter and a part
        of it.
        """
        calls["steps"] += 1
        assert calls["steps"] <= 20 * (depth + 1)
        return inner(self, term, env)

    monkeypatch.setattr(totality._Interpreter, "computation", counted)
    prove_total((named[f"twice{depth}"],), _by_id(named))
    assert calls["steps"] > depth
