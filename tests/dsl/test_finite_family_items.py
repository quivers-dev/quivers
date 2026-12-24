"""`family T : FinSet` in a signature states that the type is finite.

Generic code ranges over such a type: as a tensor axis, in a `for`, and as a
plate. Over a `family T : Type` it does not, since nothing says that a
matching module's type is finite, and each application is checked against
what the signature states.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from quivers.cli.check import CheckDiagnostic, check_file
from quivers.dsl import loads
from quivers.dsl.emit import module_to_source
from quivers.dsl import parse
from quivers.dsl.modules import ModuleError
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError

_BODIES = {
    "a plate": (
        "    object Line : Real 1\n"
        "    export program p(y : Real) : Line -> Line\n"
        "        let x : O.State <- sample Normal(loc=0.0, scale=1.0)\n"
        "        return y\n"
    ),
    "a for": (
        "    export define f() : Real !{} =\n        return sum(for s : O.State. 1.0)\n"
    ),
    "a tensor axis": (
        "    export define f(y : Real[O.State]) : Real !{} =\n        return sum(y)\n"
    ),
}

_FINITE = {
    "an enumerated object": ("export object State : {a, b, c}", 3.0),
    "an index sort": ("export index State = Early | Late", 2.0),
    "a positional type": ("export family State : Type = Fin 4", 4.0),
    "Bool": ("export family State : Type = Bool", 2.0),
    "a record": ("export family State : Type = {a : Bool, b : Fin 3}", 6.0),
    "a family with fields": (
        "export family State : Type\n"
        "        constructor One : Bool -> State\n"
        "        constructor Two : State",
        3.0,
    ),
}


def _signature(kind: str, name: str = "Order") -> str:
    return f"signature {name}\n    {kind}\n\n"


def _functor(body: str) -> str:
    return f"module Pass(O : Order)\n{_BODIES[body]}\n"


def _errors(tmp_path: Path, source: str) -> list[CheckDiagnostic]:
    path = tmp_path / "main.qvr"
    path.write_text(source)
    return [
        item for item in check_file(path, roots=(tmp_path,)) if item.severity == "error"
    ]


@pytest.mark.parametrize("body", _BODIES)
def test_generic_code_ranges_over_a_type_stated_finite(
    body: str, tmp_path: Path
) -> None:
    """The same body is refused over `Type`, where it ranges over the type."""
    source = _signature("family State : FinSet") + _functor(body)
    assert _errors(tmp_path, source) == []
    (error,) = _errors(tmp_path, source.replace("FinSet", "Type"))
    assert error.code == "qiec-axis"
    assert error.message == (
        "O.State cannot index a tensor axis: its signature does not state that its "
        "values are finitely many; a signature states that with "
        "`family State : FinSet`"
    )
    text = source.replace("FinSet", "Type").splitlines()[error.line - 1]
    assert "O.State" in text


@pytest.mark.parametrize("argument", _FINITE)
def test_a_finite_type_matches_and_gives_its_size(argument: str) -> None:
    """Each kind of finite type matches, and the sum counts its values."""
    declared, size = _FINITE[argument]
    module = loads(
        _signature("family State : FinSet")
        + _functor("a for")
        + f"module Two\n    {declared}\n\nmodule A = Pass(Two)\n\n"
        + "define total() : Real !{} =\n    A.f()\n"
    )
    assert float(torch.as_tensor(module.run("total").value)) == size


@pytest.mark.parametrize(
    "declared",
    [
        "export family State : Type = Real[Fin 2]",
        "export family State : Type = Int",
        "export family State : Type\n        constructor One : Real -> State",
    ],
)
def test_a_type_that_is_not_finite_is_refused_at_the_application(
    declared: str, tmp_path: Path
) -> None:
    """The application does not satisfy the signature, whatever the body does."""
    source = (
        _signature("family State : FinSet")
        + "module Keep(O : Order)\n"
        + "    export define f(y : O.State) : O.State !{} =\n        return y\n\n"
        + f"module Two\n    {declared}\n\nmodule A = Keep(Two)\n"
    )
    (error,) = _errors(tmp_path, source)
    assert error.code == "signature-mismatch"
    assert "family 'State' is not finite" in error.message
    assert source.splitlines()[error.line - 1] == "module A = Keep(Two)"
    assert _errors(tmp_path, source.replace("FinSet", "Type")) == []


_NESTED = """\
module Use(I : Inner)
    export define g(y : I.State) : I.State !{{}} =
        return y

module Out(O : Order)
    module U = Use(O)
    export define h(y : O.State) : O.State !{{}} =
        U.g(y)

module Two
    export {argument}

module A = Out(Two)
"""


@pytest.mark.parametrize(
    ("required", "given", "accepted"),
    [
        ("family State : FinSet", "family State : FinSet", True),
        ("family State : FinSet", "alphabet State", True),
        ("family State : Type", "family State : FinSet", True),
        ("family State : Type", "alphabet State", True),
        ("family State : FinSet", "family State : Type", False),
        ("alphabet State", "family State : FinSet", False),
    ],
)
def test_what_one_parameter_states_satisfies_what_another_requires(
    required: str, given: str, accepted: bool, tmp_path: Path
) -> None:
    """An alphabet is finite; a finite type need not enumerate its symbols."""
    source = (
        _signature(required, "Inner")
        + _signature(given)
        + _NESTED.format(argument="object State : {a, b}")
    )
    errors = _errors(tmp_path, source)
    if accepted:
        assert errors == []
        return
    (error,) = errors
    assert error.code == "signature-mismatch"
    assert source.splitlines()[error.line - 1] == "    module U = Use(O)"


def test_a_family_with_parameters_is_finite_at_every_argument(tmp_path: Path) -> None:
    """`K[n]` is an axis at each `n`, and a match is finite at each `n`."""
    source = (
        _signature("family K[n : Nat] : FinSet")
        + "module Pass(O : Order)\n"
        + "    export define f[n : Nat](y : Real[O.K[n]]) : Real !{} =\n"
        + "        return sum(y)\n\n"
        + "module Two : Order\n    export family K[n : Nat] : Type = Fin n\n\n"
        + "module A = Pass(Two)\n"
    )
    assert _errors(tmp_path, source) == []
    (error,) = _errors(tmp_path, source.replace("= Fin n", "= Real[Fin n]"))
    assert error.code == "signature-mismatch"
    assert "family 'K' is not finite" in error.message


def test_one_name_is_not_specified_at_two_kinds() -> None:
    """Including `Type` and `FinSet` specifications of one name is refused."""
    with pytest.raises(ModuleError) as raised:
        loads(
            _signature("family State : Type", "Any")
            + "signature Order\n    include Any\n    family State : FinSet\n"
        )
    assert raised.value.code == "signature-item"


def test_the_item_is_written_back_as_it_was_read() -> None:
    """The emitter spells the kind the parser reads."""
    source = "signature Order\n    family State : FinSet\n"
    module = parse(source)
    assert "family State : FinSet" in module_to_source(module)
    assert parse(module_to_source(module)) == module


_BINDER = """\
object Line : Real 1
{declared}
program p[K : FinSet](y : Real) : Line -> Line
    let x : K <- sample Normal(loc=y, scale=1.0)
    return sum(x)

program q(y : Real) : Line -> Line
    let z <- program p[{argument}](y)
    return z
"""


@pytest.mark.parametrize(
    ("declared", "argument"),
    [
        ("object A : FinSet 3", "A"),
        ("object A : {a, b, c}", "A"),
        ("index A = X | Y", "A"),
        ("family A : Type\n    constructor X : A\n    constructor Y : A", "A"),
        ("object A : Bool", "A"),
        ("", "Bool"),
    ],
)
def test_a_program_takes_every_finite_type_at_a_finite_binder(
    declared: str, argument: str
) -> None:
    """`p[K : FinSet]` takes what a `family K : FinSet` item takes."""
    loads(_BINDER.format(declared=declared, argument=argument))


@pytest.mark.parametrize(
    "declared",
    [
        "family A : Type\n    constructor X : Real -> A",
        "family B : Type\n    constructor X : Real -> B\n\nobject A : B",
    ],
)
def test_a_program_refuses_an_infinite_type_at_a_finite_binder(declared: str) -> None:
    """The refusal is the axis judgement's, at the draw."""
    with pytest.raises(QiecDiagnosticError) as raised:
        loads(_BINDER.format(declared=declared, argument="A"))
    assert raised.value.code == "qiec-axis"
    assert "its values are not finitely many" in raised.value.message
