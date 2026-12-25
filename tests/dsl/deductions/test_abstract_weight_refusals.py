"""Refusals of generic code over a deduction's abstract weights.

Under the bound ``module K : Deduction extends S`` the weight ``K.W`` is
abstract: generic code knows only the semiring operations the bound
grants, so a refusal that uses ``K.W`` as a concrete type (adding it to an
``Int``, branching on it, indexing it) is generic code relying on what only
an instance fixes, and is reported as ``module-abstraction``. A refusal
names the weight as source writes it, ``K.W``, never by the name the
module system generates for it. A refusal relating the weights of two
bounds keeps its own code, since an instance may or may not equate them,
and names both as written.
"""

from __future__ import annotations

import pytest

from quivers.dsl.loading import check_module_language
from quivers.dsl.modules import MappingLoader, ModuleError, interpret_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError

#: One core and a deduction extending it, so the bound has an instance.
STEPS = """import std.semiring

object Domain : FinSet 1

deduction signature Steps
    atoms need, done, a
    rule finish : need(a) |- done(a)

deduction B[W = std.semiring.Boolean] : Domain -> Domain
    extends Steps
"""

#: The head every refused body shares: a weight of the bound and a Bool.
HEAD = "define bad(module K : Deduction extends Steps, w : K.W, b : Bool) : "


def _refused(body: str) -> ModuleError | QiecDiagnosticError:
    """The refusal of a program's generic code, as ``qvr check`` reports it.

    Parameters
    ----------
    body : str
        The generic definition appended to ``STEPS``.

    Returns
    -------
    ModuleError | QiecDiagnosticError
        The refusal raised.

    Raises
    ------
    AssertionError
        If the program is accepted.
    """
    flat = interpret_source(STEPS + "\n" + body, loader=MappingLoader({}))
    with pytest.raises((ModuleError, QiecDiagnosticError)) as raised:
        check_module_language(flat, module_name="main", file_path="main.qvr")
    return raised.value


@pytest.mark.parametrize(
    ("body", "written", "reason"),
    [
        pytest.param(
            HEAD + "Int !{} =\n    return w + 1\n",
            "w + 1",
            "operands of `+` have types K.W and Int; both sides must agree",
            id="an operator",
        ),
        pytest.param(
            HEAD + "Int !{} =\n    if b then\n        return w\n    else\n"
            "        return 1\n",
            "if b then",
            "if branches return K.W and Int; both must agree",
            id="two branches",
        ),
        pytest.param(
            HEAD + "Int !{} =\n    if w then\n        return 1\n    else\n"
            "        return 0\n",
            "w then",
            "if condition has type K.W; it must be Bool",
            id="a condition",
        ),
        pytest.param(
            HEAD + "Bool !{} =\n    return not w\n",
            "not w",
            "operand of `not` has type K.W; `not` takes Bool",
            id="a unary operator",
        ),
        pytest.param(
            HEAD + "Real !{} =\n    return sqrt(w)\n",
            "sqrt(w)",
            "builtin 'sqrt' is not defined at (K.W)",
            id="a builtin",
        ),
        pytest.param(
            HEAD + "Int !{} =\n    let xs = [w, 1]\n    return 0\n",
            "[w, 1]",
            "list literal entries have types K.W, Int; a Tensor's entries share "
            "one type",
            id="a list literal",
        ),
        pytest.param(
            HEAD + "Int !{} =\n    let x = w[0]\n    return 0\n",
            "w[0]",
            "the value has type K.W",
            id="an index",
        ),
    ],
)
def test_a_concrete_use_of_the_weight_is_refused_as_written(
    body: str, written: str, reason: str
) -> None:
    """Mutation caught: a refusal that drops the types it compared (it is
    then reported with its own code, not as a concrete use), compares a
    type with itself, or renders the weight by its generated name."""
    refusal = _refused(body)
    assert isinstance(refusal, ModuleError)
    assert refusal.diagnostic.code == "module-abstraction"
    message = str(refusal)
    line, text = next(
        (number, text)
        for number, text in enumerate((STEPS + "\n" + body).splitlines(), start=1)
        if written in text
    )
    assert message.startswith(f"<source>:{line}:{text.index(written)}:")
    assert reason in message
    assert "#" not in message


def test_a_refusal_relating_two_bounds_keeps_its_code_and_names_both() -> None:
    """Two abstract weights are two abstractions: no assumption about one
    relates it to the other, so the refusal is not a concrete use, and it
    names each weight as written."""
    refusal = _refused(
        "define bad(module K : Deduction extends Steps, "
        "module J : Deduction extends Steps, v : K.W, w : J.W) : Int !{} =\n"
        "    return v + w\n"
    )
    assert isinstance(refusal, QiecDiagnosticError)
    assert refusal.code == "qiec-primitive"
    assert "operands of `+` have types K.W and J.W" in str(refusal)
    assert "#" not in str(refusal)
