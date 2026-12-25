"""The default of a case is typed once, at the scrutinee's own indices."""

import pytest

from quivers.dsl import loads
from quivers.qiec import (
    BOOL,
    INT,
    Case,
    CaseBranch,
    Computation,
    KernelError,
    LiteralValue,
    NamedComputation,
    QiecModule,
    Return,
    StaticScopeId,
    run_named,
    validate_module,
)
from quivers.qiec.case_default import expanded_module
from quivers.qiec.content_hash import _fields, alpha_hash
from quivers.qiec.serialization import dumps, fingerprint
from quivers.qiec.terms import Var

_SOURCE = """
index Ty = E | T

family Tm(t : Ty) : Type
    constructor Num : Int -> Tm(E)
    constructor Flag : Bool -> Tm(T)
    constructor Same[u : Ty] : Tm(u) -> Tm(u)
    constructor Hole[u : Ty] : Tm(u)

effect Tick
    tick : Int

instance ticking : Tick

define keep[t : Ty](x : Tm(t)) : Tm(t) !{} =
    case x motive (u : Ty) => Tm(u)
        Num(n) =>
            return (Num(n + 1) : Tm(E))
        Flag(b) =>
            return (Flag(b) : Tm(T))
        Same[u](y) =>
            return (Hole[u]() : Tm(u))
        Hole[u] =>
            return (Hole[u]() : Tm(u))

define weigh[t : Ty](x : Tm(t), y : Tm(t)) : Tm(t) !{} =
    return y

define closed(x : Tm(E)) : Int !{} =
    case x motive (u : Ty) => Int
        Num(n) =>
            return n
        Same[u](y) =>
            return 7
        Hole[u] =>
            return 7

define asks() : Int !{ticking} =
    perform ticking.tick()

define first() : Int !{} =
    closed((Num(4) : Tm(E)))

define second() : Int !{} =
    closed((Hole[E]() : Tm(E)))
"""


@pytest.fixture(scope="module")
def module() -> QiecModule:
    found = loads(_SOURCE).qiec
    assert isinstance(found, QiecModule)
    return found


def _named(module: QiecModule, name: str) -> NamedComputation:
    return next(item for item in module.computations if item.name == name)


def _case(module: QiecModule, name: str) -> Case:
    body = _named(module, name).body
    assert isinstance(body, Case)
    return body


def _with(
    module: QiecModule, name: str, kept: tuple[str, ...], otherwise: Computation
) -> QiecModule:
    """A module where one computation's case names some constructors only.

    Parameters
    ----------
    module
        The module.
    name
        The computation.
    kept
        The constructors the case still names.
    otherwise
        Its default.

    Returns
    -------
    QiecModule
        The module, not yet checked.
    """
    names = {item.id: item.name for item in module.constructors}
    case = _case(module, name)
    body = case.with_(
        branches=tuple(
            branch for branch in case.branches if names[branch.constructor] in kept
        ),
        otherwise=otherwise,
    )
    return module.with_(
        computations=tuple(
            item.with_(body=body) if item.name == name else item
            for item in module.computations
        )
    )


def _seven() -> Computation:
    return Return(value=LiteralValue(value=7, type=INT))


def test_a_default_has_the_scrutinees_index_and_a_branch_its_own(module) -> None:
    keep = _named(module, "keep")
    whole = Return(value=Var(local=keep.parameters[0]))
    defaulted = _with(module, "keep", ("Num",), whole)
    # `Num(n + 1)` has type `Tm(E)`, which the motive at the branch's index
    # asks for; the default returns the scrutinee, of type `Tm(t)`.
    validate_module(defaulted)
    validate_module(expanded_module(defaulted))


def test_a_default_is_given_no_equation_of_an_index(module) -> None:
    (number,) = (
        branch.body
        for branch in _case(module, "keep").branches
        if branch.constructor
        == next(item.id for item in module.constructors if item.name == "Flag")
    )
    literal = LiteralValue(value=True, type=BOOL)
    assert isinstance(number, Return)
    flag = Return(value=number.value.with_(fields=(literal,)))
    # The body checks in the branch of `Flag`, where the index is `T`, and
    # not as a default, even one that stands for `Flag` among others.
    with pytest.raises(KernelError, match="the default of a case returns"):
        validate_module(_with(module, "keep", ("Num", "Same", "Hole"), flag))


def test_a_default_of_another_type_is_refused(module) -> None:
    wrong = Return(value=LiteralValue(value=True, type=BOOL))
    with pytest.raises(KernelError, match="the default of a case returns") as refused:
        validate_module(_with(module, "closed", ("Num",), wrong))
    assert refused.value.code == "qiec-type"


def test_a_default_that_covers_no_constructor_is_refused(module) -> None:
    with pytest.raises(KernelError, match="covers no constructor") as refused:
        validate_module(
            _with(module, "keep", ("Num", "Flag", "Same", "Hole"), _seven())
        )
    assert refused.value.code == "qiec-coverage"


def test_a_default_may_cover_only_constructors_impossible_here(module) -> None:
    # `Flag` cannot build a `Tm(E)`, and a substitution can make it so, so
    # the case stays well typed and its default is still checked.
    kept = ("Num", "Same", "Hole")
    validate_module(_with(module, "closed", kept, _seven()))
    wrong = Return(value=LiteralValue(value=True, type=BOOL))
    with pytest.raises(KernelError, match="the default of a case returns"):
        validate_module(_with(module, "closed", kept, wrong))


def test_the_row_of_a_default_joins_the_case_when_it_can_run(module) -> None:
    asks = _named(module, "asks").body
    with pytest.raises(KernelError, match="effect row|tick"):
        validate_module(_with(module, "closed", ("Num",), asks))
    # No value of `Tm(E)` runs this default, so its request is never made.
    validate_module(_with(module, "closed", ("Num", "Same", "Hole"), asks))


def test_a_constructor_named_twice_is_refused_beside_a_default(module) -> None:
    defaulted = _with(module, "closed", ("Num",), _seven())
    case = _case(defaulted, "closed")
    (number,) = case.branches
    again = number.with_(scope=StaticScopeId.derive("again"))
    twice = case.with_(branches=(number, again))
    with pytest.raises(KernelError, match="duplicates="):
        validate_module(
            defaulted.with_(
                computations=tuple(
                    item.with_(body=twice) if item.name == "closed" else item
                    for item in defaulted.computations
                )
            )
        )


def test_a_default_runs_for_the_constructors_not_named(module) -> None:
    defaulted = _with(module, "closed", ("Num",), _seven())
    assert int(run_named(defaulted, "first", ()).value) == 4
    assert int(run_named(defaulted, "second", ()).value) == 7
    expansion = expanded_module(defaulted)
    assert int(run_named(expansion, "first", ()).value) == 4
    assert int(run_named(expansion, "second", ()).value) == 7


def test_a_default_that_analyzes_a_value_expands_under_scopes_of_its_own(
    module,
) -> None:
    inner = _case(module, "keep")
    with pytest.raises(KernelError, match="globally fresh"):
        validate_module(_with(module, "keep", ("Num",), inner))
    renewed = inner.with_(
        branches=tuple(
            branch.with_(scope=StaticScopeId.derive("inner", position))
            for position, branch in enumerate(inner.branches[:2])
        ),
        otherwise=Return(value=inner.scrutinee),
    )
    nested = _with(module, "keep", ("Num",), renewed)
    validate_module(nested)
    expansion = expanded_module(nested)
    validate_module(expansion)

    def branches(body: Computation) -> list[CaseBranch]:
        """Every branch of a case and of the cases its bodies are."""
        if not isinstance(body, Case):
            return []
        return [
            *body.branches,
            *(item for branch in body.branches for item in branches(branch.body)),
        ]

    found = branches(_named(expansion, "keep").body)
    assert len(found) == 4 + 3 * 4
    assert len({branch.scope for branch in found}) == len(found)


def test_a_module_with_no_default_is_its_own_expansion(module) -> None:
    assert expanded_module(module) is module


def test_an_absent_default_leaves_no_trace_in_a_stored_module(module) -> None:
    assert '"otherwise"' not in dumps(_case(module, "closed"))
    defaulted = _with(module, "closed", ("Num",), _seven())
    assert '"otherwise"' in dumps(_case(defaulted, "closed"))
    assert fingerprint(defaulted) != fingerprint(module)
    assert alpha_hash(_case(defaulted, "closed")) != alpha_hash(
        _case(module, "closed").with_(branches=_case(defaulted, "closed").branches)
    )


def test_an_absent_default_is_no_part_of_a_digest(module) -> None:
    case = _case(module, "closed")
    assert "otherwise" not in dict(_fields(case))
    assert "otherwise" in dict(_fields(case.with_(otherwise=_seven())))
