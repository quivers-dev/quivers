"""Exercise the exported typed lambda constructors and variable aliases."""

from __future__ import annotations

import pytest

from quivers.dsl import loads
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec import QiecModule, run_named
from quivers.qiec.evaluator import RuntimeConstructor

_IMPORT = "import std.syntax.typed_lambda as L\nopen L\n\n"
_BOUND = "Bound(Extend(Base, Extend(Base, Extend(Base, Empty))), Base)"


def _checked(body: str) -> QiecModule:
    module = loads(_IMPORT + body).qiec
    assert module is not None
    return module


@pytest.mark.parametrize(
    ("index", "ordinary", "other"),
    [
        (0, "Here", "There(Here)"),
        (1, "There(Here)", "Here"),
        (2, "There(There(Here))", "There(Here)"),
    ],
)
def test_variable_aliases_construct_and_match_ordinary_values(
    index: int, ordinary: str, other: str
) -> None:
    module = _checked(
        f"""define alias() : {_BOUND} !{{}} =
    return V{index}()
define ordinary() : {_BOUND} !{{}} =
    return {ordinary}
define other() : {_BOUND} !{{}} =
    return {other}
define selects(value : {_BOUND}) : Bool !{{}} =
    case value
        V{index}() =>
            return true
        _ =>
            return false
"""
    )
    ordinary_value = run_named(module, "ordinary").value
    other_value = run_named(module, "other").value
    assert isinstance(ordinary_value, RuntimeConstructor)
    assert run_named(module, "alias").value == ordinary_value
    assert bool(run_named(module, "selects", (ordinary_value,)).value)
    assert not bool(run_named(module, "selects", (other_value,)).value)


def test_variable_can_reach_beyond_the_named_aliases() -> None:
    module = _checked(
        "define deepest() : Term(Empty, Arr(Base, Arr(Next(Base), Arr(Arr(Base, Base), "
        "Arr(Next(Next(Base)), Base))))) !{} =\n"
        "    return Lam(Lam(Lam(Lam(Var(There(There(There(Here))))))))\n"
    )
    names = {
        constructor.id: constructor.name.rsplit(":", 1)[-1]
        for constructor in module.constructors
    }
    value = run_named(module, "deepest").value
    for expected in ("Lam", "Lam", "Lam", "Lam", "Var", "There", "There", "There"):
        assert isinstance(value, RuntimeConstructor)
        assert names[value.constructor] == expected
        (value,) = value.fields
    assert isinstance(value, RuntimeConstructor)
    assert names[value.constructor] == "Here"
    assert value.fields == ()


def test_variable_alias_rejects_missing_outer_binder() -> None:
    with pytest.raises(
        QiecDiagnosticError, match=r"Here.*Bound.*Empty.*expected"
    ) as exc:
        _checked(
            """define bad() : Term(Empty, Arr(Base, Base)) !{} =
    return Lam(Var(V1()))
"""
        )
    assert exc.value.code == "qiec-index"


def test_application_rejects_a_mismatched_argument_type() -> None:
    with pytest.raises(
        QiecDiagnosticError, match=r"Const.*Next.*Base.*expected"
    ) as exc:
        _checked(
            """define bad() : Term(Empty, Base) !{} =
    return App[Empty, Base, Base](Const("f"), Const[Empty, Next(Base)]("n"))
"""
        )
    assert exc.value.code == "qiec-index"
