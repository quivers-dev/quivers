"""The families of a structural step, on deductions with and without laws.

A structural law's step has a position and a substitution. Every deduction
with finite witnesses declares the two families, so an operation of a law's
clause can be stated over a deduction parameter and run at a deduction that
has no laws. Only a deduction with laws records steps, so only it declares
the conversion family and the conversion fields of its certificates.
"""

from __future__ import annotations

import pytest

from quivers.dsl import loads
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec.module import QiecModule
from quivers.qiec.types import render_static
from tests.dsl.deductions.test_deduction_bounds import _outcomes
from tests.dsl.deductions.test_structural_witnesses import source as with_laws

PLAIN = """import std.semiring

object Domain : FinSet 1

deduction signature Core
    atoms a, b
    rule start : |- a
    rule next : a |- b

deduction Plain[W = std.semiring.Boolean] : Domain -> Domain
    extends Core

"""

DEPTH = """define depth(position : Plain.StructuralPosition) : Int !{} =
    case position
        Plain.StructuralPosition.end =>
            return 0
        Plain.StructuralPosition.next(i, rest) =>
            let below <- depth(rest)
            return below + 1

"""

GENERIC = """define depth(module K : Deduction[W = std.semiring.Boolean] extends Core, position : K.StructuralPosition) : Int !{} =
    case position
        K.StructuralPosition.end =>
            return 0
        K.StructuralPosition.next(i, rest) =>
            let below <- depth(K, rest)
            return below + i

define first(module K : Deduction[W = std.semiring.Boolean] extends Core, steps : K.StructuralSubstitution) : K.Item !{} =
    case steps
        K.StructuralSubstitution.end =>
            return K.a
        K.StructuralSubstitution.next(variable, value, rest) =>
            return value

"""

FOLD = """deriving (Fold) for Plain.StructuralPosition

define zero(x : Unit) : Int !{} =
    return 0

define sum(x : Int * Int) : Int !{} =
    let (index, below) = x
    return index + below

"""


def _families(module: QiecModule, deduction: str) -> tuple[str, ...]:
    """The families of a deduction's witness surface, in declaration order.

    Parameters
    ----------
    module : QiecModule
        The checked module.
    deduction : str
        The deduction.

    Returns
    -------
    tuple[str, ...]
        The names below the deduction, from its certificates on.
    """
    names = [
        family.name.removeprefix(f"{deduction}.")
        for family in module.families
        if family.name.startswith(f"{deduction}.")
    ]
    return tuple(names[names.index("Certificate") :])


def test_a_deduction_without_laws_declares_a_step_s_operands() -> None:
    """The type a program names alone brings the surface, and its values
    are built and matched. Mutation caught: the families declared only
    under laws, or missing from the members a program demands."""
    text = PLAIN + DEPTH
    text += (
        'test "depth" =\n'
        "    expect depth(Plain.StructuralPosition.next(4, "
        "Plain.StructuralPosition.next(0, Plain.StructuralPosition.end))) == 2\n"
    )
    assert _outcomes(text, {}) == {"depth": "passed"}


def test_generic_code_builds_and_matches_a_step_s_operands() -> None:
    """A bound states both families with their constructors, so generic
    code runs at a deduction without laws. Mutation caught: a family stated
    abstract, whose constructors generic code could not name, or fields
    stated in another order."""
    text = PLAIN + GENERIC
    text += (
        'test "generic" =\n'
        "    expect depth(Plain, Plain.StructuralPosition.next(4, "
        "Plain.StructuralPosition.next(3, Plain.StructuralPosition.end))) == 7\n"
        "    expect first(Plain, Plain.StructuralSubstitution.next("
        '"x", Plain.b, Plain.StructuralSubstitution.end)) == Plain.b\n'
        "    expect first(Plain, Plain.StructuralSubstitution.end) == Plain.a\n"
    )
    assert _outcomes(text, {}) == {"generic": "passed"}


def test_a_deduction_without_laws_records_no_step() -> None:
    """Its certificates hold no conversion and it has no conversion family.
    Mutation caught: the conversion family declared for every deduction."""
    module = loads(PLAIN + DEPTH).qiec
    assert module is not None
    assert _families(module, "Plain") == (
        "Certificate",
        "CertificatePath",
        "SearchOrder",
        "WitnessResult",
        "StructuralPosition",
        "StructuralSubstitution",
    )
    fields = {
        constructor.name: tuple(field.name for field in constructor.fields)
        for constructor in module.constructors
    }
    assert fields["Plain.Certificate.rule.next"] == ("item", "premise0")
    assert not [name for name in fields if "StructuralConversion" in name]


def test_a_deduction_with_laws_records_its_steps() -> None:
    """Its surface is the plain one with the conversion family after the
    two operand families, and conversions in its rule nodes. Mutation
    caught: the conversion family lost or moved before its operands."""
    module = loads(with_laws("NLP")).qiec
    assert module is not None
    assert _families(module, "D") == (
        "Certificate",
        "CertificatePath",
        "SearchOrder",
        "WitnessResult",
        "StructuralPosition",
        "StructuralSubstitution",
        "StructuralConversion",
    )
    constructors = {item.name: item for item in module.constructors}
    assert [
        (field.name, render_static(field.type))
        for field in constructors["D.StructuralConversion.next"].fields
    ] == [
        ("law", "String"),
        ("direction", "String"),
        ("substitution", "D.StructuralSubstitution"),
        ("position", "D.StructuralPosition"),
        ("tail0", "D.StructuralConversion"),
    ]
    assert [
        field.name for field in constructors["D.Certificate.rule.finish"].fields
    ] == [
        "item",
        "conclusion",
        "conversion0",
        "premise0",
    ]


def test_a_deriving_clause_folds_the_positions_of_a_deduction() -> None:
    """The clause names the family, so it is declared for the clause even
    where no declaration names it. Mutation caught: the clause read
    against the families other declarations demand."""
    text = PLAIN + FOLD
    text += (
        'test "fold" =\n'
        "    expect Plain.StructuralPosition.fold[Int](zero, sum, "
        "Plain.StructuralPosition.next(4, Plain.StructuralPosition.next(3, "
        "Plain.StructuralPosition.end))) == 7\n"
    )
    assert _outcomes(text, {}) == {"fold": "passed"}


def test_a_clause_for_a_family_no_deduction_declares_is_refused() -> None:
    """A deduction without laws has no conversion family to derive for."""
    text = PLAIN + "deriving (Fold) for Plain.StructuralConversion\n"
    with pytest.raises(QiecDiagnosticError) as raised:
        loads(text)
    assert raised.value.code == "qiec-deriving"
    assert "no family is named 'Plain.StructuralConversion'" in raised.value.message
