"""Structure declarations of the checked core: what the kernel accepts and refuses."""

from __future__ import annotations

import didactic.api as dx
import pytest

from quivers.qiec import QiecModule, dumps, loads
from quivers.qiec.content_hash import DeclarationKind
from quivers.qiec.structures import (
    STRUCTURE_KINDS,
    StructureDecl,
    StructureKind,
    TermBinder,
    TermField,
    TermInt,
    TermMapping,
    TermEntry,
    TermName,
    TermNode,
    TermNonFinite,
    TermReal,
    TermRef,
    TermSelf,
    TermSequence,
    TermText,
    structure_references,
)

SOURCE_PROTOCOL = "qvr-source/test"


def declaration(
    module: str,
    kind: StructureKind,
    name: str,
    term: TermNode,
    *,
    occurrence: int = 0,
    order: int | None = None,
) -> StructureDecl:
    """Build a structure declaration with its derived identity.

    Parameters
    ----------
    module : str
        The module name the identity derives from.
    kind : StructureKind
        The declaration's kind.
    name : str
        Its name.
    term : TermNode
        Its term.
    occurrence : int
        How many declarations of the same kind and name precede it.
    order : int or None
        Its export position, for an export.

    Returns
    -------
    StructureDecl
        The declaration.
    """
    return StructureDecl(
        id=StructureDecl.identity(module, kind, name, occurrence),
        kind=kind,
        name=name,
        term=term,
        order=order,
    )


def object_term(size: int) -> TermNode:
    """The term of ``object NAME : FinSet size``.

    Parameters
    ----------
    size : int
        The cardinality.

    Returns
    -------
    TermNode
        A record holding its own name and its size.
    """
    return TermNode(
        head="ObjectDecl",
        fields=(
            TermField(label="names", value=TermSequence(items=(TermSelf(),))),
            TermField(label="size", value=TermInt(value=size)),
        ),
        metadata=(TermField(label="line", value=TermInt(value=1)),),
    )


def test_a_module_with_structures_survives_serialization() -> None:
    source = declaration("m", "object", "Obs", object_term(8))
    program = declaration(
        "m",
        "program",
        "p",
        TermNode(
            head="ProgramDecl",
            fields=(
                TermField(label="name", value=TermSelf()),
                TermField(label="domain", value=TermRef(target=source.id)),
            ),
        ),
    )
    module = QiecModule(
        module="m", source_protocol=SOURCE_PROTOCOL, structures=(source, program)
    )
    assert loads(dumps(module)) == module
    assert structure_references(program.term) == (source.id,)


def test_an_identity_from_another_module_is_refused() -> None:
    item = declaration("other", "object", "Obs", object_term(8))
    with pytest.raises(dx.ValidationError, match="not derived from module 'm'"):
        QiecModule(module="m", source_protocol=SOURCE_PROTOCOL, structures=(item,))


def test_a_repeated_declaration_takes_the_next_occurrence() -> None:
    first = declaration("m", "object", "Obs", object_term(8))
    second = declaration("m", "object", "Obs", object_term(9), occurrence=1)
    QiecModule(module="m", source_protocol=SOURCE_PROTOCOL, structures=(first, second))
    with pytest.raises(dx.ValidationError, match="identities must be distinct"):
        QiecModule(
            module="m", source_protocol=SOURCE_PROTOCOL, structures=(first, first)
        )
    with pytest.raises(dx.ValidationError, match="not derived"):
        QiecModule(
            module="m", source_protocol=SOURCE_PROTOCOL, structures=(second, first)
        )


def test_a_reference_to_an_undeclared_structure_is_refused() -> None:
    missing = StructureDecl.identity("m", "object", "Missing", 0)
    program = declaration(
        "m",
        "program",
        "p",
        TermNode(
            head="ProgramDecl",
            fields=(TermField(label="domain", value=TermRef(target=missing)),),
        ),
    )
    with pytest.raises(dx.ValidationError, match="does not declare"):
        QiecModule(module="m", source_protocol=SOURCE_PROTOCOL, structures=(program,))


def test_exports_and_only_exports_record_their_order() -> None:
    term = TermNode(head="ExportDecl")
    with pytest.raises(dx.ValidationError, match="exactly the export"):
        declaration("m", "export", "0", term)
    with pytest.raises(dx.ValidationError, match="exactly the export"):
        declaration("m", "object", "Obs", object_term(1), order=0)
    out_of_order = declaration("m", "export", "1", term, order=1)
    with pytest.raises(dx.ValidationError, match="in order from zero"):
        QiecModule(
            module="m", source_protocol=SOURCE_PROTOCOL, structures=(out_of_order,)
        )


def test_malformed_terms_are_refused() -> None:
    with pytest.raises(dx.ValidationError, match="repeats a field label"):
        TermNode(
            head="R",
            fields=(TermField(label="a", value=TermInt(value=1)),),
            metadata=(TermField(label="a", value=TermInt(value=2)),),
        )
    with pytest.raises(dx.ValidationError, match="needs a head"):
        TermNode(head="")
    with pytest.raises(dx.ValidationError, match="distinct sorted keys"):
        TermMapping(
            entries=(
                TermEntry(key="b", value=TermText(value="x")),
                TermEntry(key="a", value=TermText(value="y")),
            )
        )
    with pytest.raises(dx.ValidationError, match="finite"):
        TermReal(value=float("inf"))
    with pytest.raises(dx.ValidationError, match="invalid bound name"):
        TermBinder(spelling="two words")
    with pytest.raises(dx.ValidationError, match="invalid name"):
        TermName(spelling="")


def test_every_structure_kind_is_a_hashed_declaration_kind() -> None:
    kinds = set(DeclarationKind.__value__.__args__)
    assert set(STRUCTURE_KINDS) <= kinds
    assert set(STRUCTURE_KINDS) == set(StructureKind.__value__.__args__)


def test_non_finite_reals_cross_the_wire_as_their_own_form() -> None:
    term = TermNode(
        head="OptionNumber",
        fields=(
            TermField(
                label="value",
                value=TermSequence(
                    items=(
                        TermNonFinite(value="infinity"),
                        TermNonFinite(value="negative-infinity"),
                        TermNonFinite(value="nan"),
                    )
                ),
            ),
        ),
    )
    item = declaration("m", "object", "Obs", term)
    module = QiecModule(module="m", source_protocol=SOURCE_PROTOCOL, structures=(item,))
    assert loads(dumps(module)) == module
    with pytest.raises(dx.ValidationError):
        TermNonFinite(value="huge")  # type: ignore[arg-type]
