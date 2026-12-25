"""The certificates of every deduction a deduction bound admits.

A parameter ``K : Deduction[W = I] extends S`` stands for a deduction with at
least the rules and structural laws of ``S``. Each rule of ``S`` is one node
of the argument's certificates, with the bindings and premises ``S`` fixes,
and each law of ``S`` is one of its structural steps, so an interpretation of
``K``'s certificates is checked against them once, with the items and the
slots ``S`` leaves open abstract. `certificate_slots` reads which slots an
interpretation of a composed deduction or signature fills, and
`bound_slots` gives a bound's slots with the types of their nodes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import didactic.api as dx

from quivers.dsl._certificate_interpretations import (
    LEAVES,
    PREMISE,
    BINDING,
    CertificateSlots,
)
from quivers.dsl.ast_nodes import DeductionDecl
from quivers.dsl.ast_nodes.module import DeductionBound
from quivers.dsl.compiler._deduction_positions import has_lexicon
from quivers.dsl.compiler._deduction_presentation import deduction_presentation
from quivers.dsl.deduction_elaboration import _System
from quivers.dsl.semirings.instances import ALGEBRAS, CARRIERS
from quivers.qiec._deduction_terms import DeductionTerms
from quivers.qiec._deduction_witness import (
    CERTIFICATE,
    CONVERSION_STEP,
    FACT,
    LEXICAL,
    STRUCTURAL_POSITION,
    STRUCTURAL_SUBSTITUTION,
    rule_member,
)
from quivers.qiec.declarations import ConstructorDecl, FieldDef
from quivers.qiec.foreign import KernelSemiring
from quivers.qiec.identifiers import ConstructorId, FamilyId
from quivers.qiec.names import (
    MEMBER_SEPARATOR,
    MODULE_SEPARATOR,
    module_qualified,
)
from quivers.qiec.types import (
    INT,
    NAT,
    STRING,
    IndexBinder,
    TypeApplication,
    TypeExpr,
)

if TYPE_CHECKING:
    from quivers.dsl.qiec_lowering import _Elaborator


class LawName(dx.Model):
    """A structural law, as an interpretation and as a diagnostic name it.

    Parameters
    ----------
    local : str
        The name a clause writes, ``exchange``.
    name : str
        The law's name, ``Commutative.exchange``.
    """

    local: str
    name: str


class SlotNames(dx.Model):
    """The clause slots of a deduction's certificates, by name.

    Parameters
    ----------
    rules : tuple[str, ...]
        The source rules, in presentation order.
    laws : tuple[LawName, ...]
        The structural laws, in presentation order.
    lexicon : bool
        Whether the deduction has a lexicon, and so a lexical leaf.
    """

    rules: tuple[str, ...] = ()
    laws: tuple[LawName, ...] = ()
    lexicon: bool = False

    def slots(self) -> tuple[tuple[str, str], ...]:
        """The slots, as the clause kind and name an interpretation writes.

        Returns
        -------
        tuple[tuple[str, str], ...]
            The leaves, the rules, and the laws.
        """
        leaves = sorted(LEAVES) if self.lexicon else [("axiom", "fact")]
        rules = (*self.rules, *(law.local for law in self.laws))
        return (*leaves, *(("rule", name) for name in rules))


def certificate_slots(declaration: DeductionDecl) -> SlotNames:
    """Read the clause slots of a composed deduction or signature.

    Parameters
    ----------
    declaration : DeductionDecl
        The deduction, or a signature as a deduction extending it alone,
        composed and with its data described.

    Returns
    -------
    SlotNames
        The slots.

    Raises
    ------
    DeductionPresentationError
        If its rules have no presentation.
    """
    presentation = deduction_presentation(declaration, defer_guards=True).presentation
    return SlotNames(
        rules=tuple(
            dict.fromkeys(rule.name.split("@")[0] for rule in presentation.rules)
        ),
        laws=tuple(
            LawName(local=law.local, name=law.name) for law in presentation.laws.laws
        ),
        lexicon=has_lexicon(declaration),
    )


def bound_slots(
    elaborator: _Elaborator, bound: DeductionBound
) -> tuple[CertificateSlots, TypeExpr]:
    """The slots of a deduction bound, with the types of their nodes.

    The bindings of a rule are the binders of its presentation, each at the
    type of the item slots it fills, which are read as they are for the
    certificates of a deduction (`DeductionTerms.variable_types`) from the
    parameter's item constructors. The nodes belong to no family of the
    program: generic code cannot name one, and a ``case`` over the
    parameter's certificates needs a last ``_`` case.

    Parameters
    ----------
    elaborator : _Elaborator
        The builder of the checking program, with the parameter's families
        declared.
    bound : DeductionBound
        The parameter's bound.

    Returns
    -------
    tuple[CertificateSlots, TypeExpr]
        The slots, and the parameter's certificate type.
    """

    def family_type(member: str) -> TypeApplication:
        """The type of one of the parameter's families.

        Parameters
        ----------
        member : str
            The family's name below the parameter.

        Returns
        -------
        TypeApplication
            The type.
        """
        family = elaborator.families[module_qualified(bound.name, member)]
        return TypeApplication(constructor=family.type_constructor, arguments=())

    declaration = bound.declaration
    system = _System(
        decl=declaration,
        semiring=KernelSemiring.of(
            ALGEBRAS[bound.algebra], CARRIERS[bound.carrier_name]
        ),
        start=None,
        depth_cell=[None],
    )
    item_family = elaborator.families[module_qualified(bound.name, "Item")]
    system.family_cell[0] = item_family
    for identity in item_family.constructors:
        constructor = elaborator.registry.constructors[identity]
        symbol = constructor.name.removeprefix(bound.name + MODULE_SEPARATOR)
        system.constructors[symbol] = constructor
    elaborator._read_data_types(declaration, system)
    presentation = deduction_presentation(declaration, defer_guards=True).presentation
    terms = DeductionTerms(
        system.item,
        system.term_labels,
        system.data_label_types,
        elaborator.registry.constructors,
        elaborator.registry.families,
    )
    certificate = family_type(CERTIFICATE)
    prefix = CERTIFICATE + MEMBER_SEPARATOR
    owner = FamilyId.owned(
        elaborator.source.module_name, bound.name, "bound", CERTIFICATE
    )

    def node(name: str, fields: tuple[tuple[str, TypeExpr], ...]) -> ConstructorDecl:
        """One node of the bound's certificates.

        Parameters
        ----------
        name : str
            The constructor's member path, as a deduction's own has it.
        fields : tuple[tuple[str, TypeExpr], ...]
            Its fields.

        Returns
        -------
        ConstructorDecl
            The node.
        """
        return ConstructorDecl(
            id=ConstructorId.declared(owner, name),
            family=owner,
            name=name,
            telescope=(),
            fields=tuple(FieldDef(name=label, type=type_) for label, type_ in fields),
            result_indices=(),
        )

    nodes = [node(FACT, (("item", system.item), ("index", INT)))]
    if has_lexicon(declaration):
        nodes.append(
            node(
                LEXICAL,
                (("item", system.item), ("position", INT), ("entry", INT)),
            )
        )
    for rule in presentation.rules:
        types = terms.variable_types(presentation, rule)
        binders = [item for item in rule.telescope if isinstance(item, IndexBinder)]
        nodes.append(
            node(
                rule_member(rule),
                (
                    ("item", system.item),
                    *(
                        (
                            f"{BINDING}{index}",
                            INT if binder.sort == NAT else types[binder.name],
                        )
                        for index, binder in enumerate(binders)
                    ),
                    *(
                        (f"{PREMISE}{index}", certificate)
                        for index in range(rule.arity)
                    ),
                ),
            )
        )
    laws = presentation.laws.laws
    step = (
        node(
            CONVERSION_STEP,
            (
                ("law", STRING),
                ("direction", STRING),
                ("substitution", family_type(STRUCTURAL_SUBSTITUTION)),
                ("position", family_type(STRUCTURAL_POSITION)),
            ),
        )
        if laws
        else None
    )
    return (
        CertificateSlots(
            deduction=bound.name,
            nodes=tuple(nodes),
            prefix=prefix,
            laws=tuple(laws),
            step=step,
            extensible=True,
        ),
        certificate,
    )


__all__ = ["LawName", "SlotNames", "bound_slots", "certificate_slots"]
