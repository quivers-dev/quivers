"""Judgments whose rules pass a data value through, on both compile routes.

A judgment with ``rule constant : |- Typed(ctx, Const(n, A), A)`` binds the
data metavariable ``n`` to a constant's name. Its module, which imports
``std.syntax.types``, must load through `quivers.dsl.load` and infer the same
outputs as the systems the QIEC elaboration builds when ``qvr test`` checks
it, since both call `quivers.dsl._object_languages.check_object_languages`.
A rule using ``n`` both as a name and as a term is refused with one message
on both routes, and a mutation that restores the old refusal of every
metavariable at a data position makes the positive check fail on both.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path

import pytest

import quivers.dsl.structural_elaboration as structural_elaboration
import quivers.structural.patterns as patterns
import quivers.structural.theories.judgments as judgments
from quivers.dsl import load
from quivers.dsl.ast_nodes import JudgmentDecl
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.structural.patterns import (
    MetaSort,
    Metavariable,
    PatternApplication,
    PatternArgument,
    PatternError,
)
from quivers.structural.signature import Signature, Term
from quivers.structural.theories.judgments import (
    ContextValue,
    JudgmentFailure,
    JudgmentSystem,
)
from quivers.structural.theories.theory import SignatureTheory
from quivers.testing.runner import check_module, load_program

HERE = Path(__file__).resolve().parent
MODULE = HERE / "data_judgment.qvr"
MIXED = HERE / "data_judgment_mixed.qvr"

LAMBDA = "std.syntax.lambda:"
"""The prefix of the library constructors' names in a flat program."""


def _lambda(op: str, *args: Term | str) -> Term:
    """A term of ``std.syntax.lambda`` in a flat program.

    Parameters
    ----------
    op : str
        The constructor's local name.
    *args : Term or str
        Its arguments.

    Returns
    -------
    Term
        The term.
    """
    return Term(op=LAMBDA + op, args=args)


BASE = _lambda("Base", "e")
APPLIED = _lambda(
    "App",
    _lambda("Const", "f", _lambda("Arrow", BASE, BASE)),
    _lambda("Const", "c", BASE),
)
"""``f c`` for constants ``f : e -> e`` and ``c : e``."""

CONSTANT = patterns.from_term(_lambda("Const", "c", BASE))
"""The constant ``c : e`` as a pattern, for a judgment that unifies it."""


def _outputs(systems: Mapping[str, JudgmentSystem]) -> dict[str, object]:
    """Every inference the module's judgments make on `APPLIED`.

    Parameters
    ----------
    systems : Mapping of str to JudgmentSystem
        The judgments, by name.

    Returns
    -------
    dict of str to object
        The outputs of each goal, or the failure's message.
    """
    empty = ContextValue(entries=())
    found: dict[str, object] = {
        "Typed": systems["Typed"].infer("Typed", empty, APPLIED, None),
        "Head": systems["Head"].infer("Head", patterns.from_term(APPLIED), None),
        "Named": systems["Named"].infer("Named", "c", CONSTANT, None),
    }
    try:
        systems["Named"].infer("Named", "d", CONSTANT, None)
    except JudgmentFailure as error:
        found["Named mismatch"] = str(error)
    return found


def _qiec_systems(
    path: Path, monkeypatch: pytest.MonkeyPatch
) -> dict[str, JudgmentSystem]:
    """The judgments the QIEC route builds when ``qvr test`` checks a module.

    Parameters
    ----------
    path : Path
        The module.
    monkeypatch : pytest.MonkeyPatch
        Used to observe the systems the elaboration builds.

    Returns
    -------
    dict of str to JudgmentSystem
        The systems, by judgment name.
    """
    built: list[dict[str, JudgmentSystem]] = []
    check = structural_elaboration.check_object_languages

    def observed(
        declarations: Sequence[JudgmentDecl],
        statements: Sequence[object],
        signatures: Mapping[str, Signature],
        theories: Mapping[str, SignatureTheory],
    ) -> dict[str, JudgmentSystem]:
        """Run the check and keep what it built.

        Parameters
        ----------
        declarations : Sequence of JudgmentDecl
            The judgments.
        statements : Sequence of object
            The module's statements.
        signatures : Mapping of str to Signature
            Its signatures.
        theories : Mapping of str to SignatureTheory
            Their theories.

        Returns
        -------
        dict of str to JudgmentSystem
            The systems.
        """
        systems = check(declarations, statements, signatures, theories)
        built.append(systems)
        return systems

    with monkeypatch.context() as patched:
        patched.setattr(structural_elaboration, "check_object_languages", observed)
        check_module(load_program(path).module, str(path))
    assert built and all(systems.keys() == built[0].keys() for systems in built)
    return built[-1]


def _loaded(path: Path) -> dict[str, JudgmentSystem]:
    """The judgments `quivers.dsl.load` compiles for a module.

    Parameters
    ----------
    path : Path
        The module.

    Returns
    -------
    dict of str to JudgmentSystem
        The systems, by judgment name.
    """
    systems = load(path).judgments
    assert isinstance(systems, dict)
    return systems


@pytest.fixture(scope="module")
def categorical() -> dict[str, JudgmentSystem]:
    """The fixture module's judgments on the categorical route.

    Returns
    -------
    dict of str to JudgmentSystem
        The systems `quivers.dsl.load` compiles.
    """
    return _loaded(MODULE)


@pytest.fixture(scope="module")
def qiec() -> Iterator[dict[str, JudgmentSystem]]:
    """The fixture module's judgments on the QIEC route.

    Yields
    ------
    dict of str to JudgmentSystem
        The systems the elaboration builds when ``qvr test`` checks it.
    """
    with pytest.MonkeyPatch.context() as monkeypatch:
        yield _qiec_systems(MODULE, monkeypatch)


def _check_positive(
    categorical: Mapping[str, JudgmentSystem], qiec: Mapping[str, JudgmentSystem]
) -> None:
    """Require the judgments to compile and to infer alike on both routes.

    Parameters
    ----------
    categorical, qiec : Mapping of str to JudgmentSystem
        The two routes' systems.
    """
    assert {"Typed", "Head", "Named"} <= set(categorical)
    found = _outputs(categorical)
    assert found["Typed"] == ((patterns.from_term(BASE),),)
    assert found["Head"] == (("f",),)
    assert found["Named"] == ((patterns.from_term(BASE),),)
    assert str(found["Named mismatch"]).startswith(
        "no rule concludes Named from the inputs ['d', "
    )
    assert _outputs(qiec) == found


def test_a_data_metavariable_infers_identically_on_both_routes(
    categorical: dict[str, JudgmentSystem], qiec: dict[str, JudgmentSystem]
) -> None:
    """Require a module importing ``std.syntax.types`` to load and infer alike."""
    _check_positive(categorical, qiec)


def test_a_mixed_sort_rule_is_refused_on_both_routes() -> None:
    """Refuse ``n`` as a name and a term, with one message on both routes."""
    expected = (
        "rule 'confused': metavariable 'n' stands for a term of sort 'Term' here "
        "and for a data value of sort 'Name' elsewhere"
    )
    with pytest.raises(QiecDiagnosticError) as loaded:
        load(MIXED)
    assert expected in str(loaded.value)
    assert loaded.value.code == "qiec-kind"
    assert loaded.value.line == 8
    with pytest.raises(QiecDiagnosticError) as qiec:
        check_module(load_program(MIXED).module, str(MIXED))
    assert expected in str(qiec.value)
    assert qiec.value.code == "qiec-kind"


type SortCheck = Callable[
    [PatternArgument, Signature, tuple[str, ...], str | None, dict[str, MetaSort]],
    str,
]
"""The type of ``check_pattern_sorts``."""


def _old_refusal(check: SortCheck) -> SortCheck:
    """``check_pattern_sorts`` with the old refusal of data metavariables.

    Parameters
    ----------
    check : SortCheck
        The current ``check_pattern_sorts``.

    Returns
    -------
    SortCheck
        A version that refuses any metavariable at a data position.
    """

    def refusing(
        candidate: PatternArgument,
        signature: Signature,
        context: tuple[str, ...],
        sort: str | None,
        metas: dict[str, MetaSort],
    ) -> str:
        """Refuse a metavariable at a data position, then check as before.

        Parameters
        ----------
        candidate : PatternArgument
            The pattern.
        signature : Signature
            The signature.
        context : tuple of str
            The bound variables' sorts.
        sort : str or None
            The required sort.
        metas : dict of str to MetaSort
            The metavariable types.

        Returns
        -------
        str
            The pattern's sort.

        Raises
        ------
        PatternError
            At a metavariable in a data position.
        """
        if isinstance(candidate, PatternApplication):
            constructor = signature.constructors.get(candidate.op)
            if constructor is not None:
                for position, (argument_sort, argument) in enumerate(
                    zip(constructor.domain, candidate.args, strict=True)
                ):
                    if signature.sorts[argument_sort].kind == "data" and isinstance(
                        argument, Metavariable
                    ):
                        raise PatternError(
                            f"{candidate.op!r} takes a data value at position "
                            f"{position}"
                        )
        return check(candidate, signature, context, sort, metas)

    return refusing


@pytest.fixture
def old_refusal(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Restore the refusal of every metavariable at a data position.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Used to install the mutation.

    Yields
    ------
    None
        While the mutation is installed.
    """
    mutated = _old_refusal(patterns.check_pattern_sorts)
    monkeypatch.setattr(patterns, "check_pattern_sorts", mutated)
    monkeypatch.setattr(judgments, "check_pattern_sorts", mutated)
    yield


@pytest.mark.usefixtures("old_refusal")
def test_the_old_refusal_fails_the_judgment_tests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mutation control: the old refusal fails `_check_positive` on both routes."""
    old = "takes a data value at position 0"
    with pytest.raises(QiecDiagnosticError, match=old):
        _check_positive(_loaded(MODULE), {})
    with pytest.raises(QiecDiagnosticError, match=old):
        _check_positive({}, _qiec_systems(MODULE, monkeypatch))
