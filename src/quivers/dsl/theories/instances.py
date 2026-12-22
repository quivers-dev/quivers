"""One-call checks for instances of signatures that carry equations.

A module signature whose items include an operations-and-equations part is
a theory, and a module that implements the signature is an instance of it:

* `signature_theory` builds the theory of such a signature, from its sorts,
  operations, and equations, checked by the same equation checker as a
  ``theory`` declaration and composed by panproto;
* `check_instance` checks an instance whose sorts are carried by finite QIEC
  types and whose operations are computations, as a model of the theory:
  every law holds at every assignment, or the instance is refused with one;
* `check_instance_view` checks an instance that is another theory, as a
  view from the signature's theory: every law becomes an obligation,
  established, assumed, or refused with the equation and its image.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence

from quivers.dsl.ast_nodes import (
    ViewAssumptionDecl,
    ViewDecl,
    ViewMappingDecl,
)
from quivers.dsl.ast_nodes.structural import EquationDecl
from quivers.dsl.theories.layer import TheoryLayer
from quivers.dsl.theories.models import typed_model
from quivers.dsl.theories.presentation import (
    LocalOperation,
    LocalPart,
    LocalSort,
    assemble,
    check_laws,
    input_names,
    operation_entry,
    signature_of,
    sort_entry,
)
from quivers.dsl.theories.values import (
    CheckedModel,
    CheckedView,
    SymbolInterpretation,
    TheoryError,
    TheoryValue,
)
from quivers.qiec.module import QiecModule
from quivers.qiec.types import TypeExpr, render_static
from quivers.structural.patterns import PatternSyntax


def signature_theory(
    name: str,
    sorts: Sequence[str],
    operations: Sequence[tuple[str, Sequence[str], str]],
    equations: Sequence[EquationDecl],
    registry: Mapping[str, TheoryValue],
    *,
    includes: Sequence[TheoryValue] = (),
    line: int = 0,
    col: int = 0,
) -> TheoryValue:
    """The theory of a signature's sorts, operations, and equations.

    Parameters
    ----------
    name : str
        The theory's origin, the signature's name.
    sorts : sequence of str
        The signature's own sorts.
    operations : sequence of (name, input sorts, output sort)
        Its own operations.
    equations : sequence of EquationDecl
        Its equations and rules, as the parser reads them.
    registry : mapping of str to TheoryValue
        Every theory by origin, for ``includes``.
    includes : sequence of TheoryValue
        Theories the signature includes.
    line, col : int
        Where the signature is declared.

    Returns
    -------
    TheoryValue
        The theory.

    Raises
    ------
    TheoryError
        If a law is ill-sorted, or panproto refuses the composition.
    """
    base = assemble(name, includes, LocalPart(), registry, line=line, col=col)
    signature_part = LocalPart(
        sorts=tuple(
            LocalSort(name=s, serialized=json.dumps(sort_entry(s)), line=line, col=col)
            for s in sorts
        ),
        operations=tuple(
            LocalOperation(
                name=op,
                serialized=json.dumps(
                    operation_entry(
                        op,
                        [
                            (name, sort, False)
                            for name, sort in zip(
                                input_names(len(inputs)), inputs, strict=True
                            )
                        ],
                        output,
                    )
                ),
                line=line,
                col=col,
            )
            for op, inputs, output in operations
        ),
    )
    laws = check_laws(name, equations, signature_of(base, signature_part))
    return assemble(
        name,
        includes,
        signature_part.with_(laws=laws),
        registry,
        line=line,
        col=col,
    )


def check_instance(
    theory: TheoryValue,
    instance: str,
    carriers: Mapping[str, TypeExpr],
    computations: Mapping[str, str],
    module: QiecModule,
    *,
    line: int = 0,
    col: int = 0,
) -> CheckedModel:
    """Check an instance of a signature as a finite model of its theory.

    Parameters
    ----------
    theory : TheoryValue
        The signature's theory.
    instance : str
        The instance's name, for refusals.
    carriers : mapping of str to TypeExpr
        Each sort's carrier type.
    computations : mapping of str to str
        Each operation's computation.
    module : QiecModule
        The checked module the types and computations belong to.
    line, col : int
        Where the instance is declared.

    Returns
    -------
    CheckedModel
        The model, every law of the theory checked at every assignment.

    Raises
    ------
    TheoryError
        If a symbol is not interpreted, a carrier is not finite, a
        computation does not fit its operation, or a law fails, with the
        assignment.
    """
    model = typed_model(
        f"model {instance!r} of {theory.name!r}",
        theory,
        carriers,
        computations,
        module,
        line=line,
        col=col,
    )
    return CheckedModel(
        name=instance,
        theory=theory.name,
        model=model,
        interpretations=(
            *(
                SymbolInterpretation(symbol=sort, value=render_static(type_))
                for sort, type_ in carriers.items()
            ),
            *(
                SymbolInterpretation(symbol=op, value=name)
                for op, name in computations.items()
            ),
        ),
        line=line,
        col=col,
    )


def check_instance_view(
    theory: TheoryValue,
    instance: TheoryValue,
    mapping: Mapping[str, str],
    layer: TheoryLayer,
    *,
    name: str,
    assumed: Sequence[str] = (),
    line: int = 0,
    col: int = 0,
) -> CheckedView:
    """Check an instance that is a theory as a view from the signature's theory.

    Parameters
    ----------
    theory : TheoryValue
        The signature's theory, the view's domain.
    instance : TheoryValue
        The instance, the view's codomain.
    mapping : mapping of str to str
        Each sort and operation of ``theory`` sent to a sort or operation of
        ``instance``; a symbol left out goes to itself when ``instance``
        includes the theory that declares it.
    layer : TheoryLayer
        The layer holding both theories and the models of ``instance``,
        which refute obligations.
    name : str
        The view's name.
    assumed : sequence of str
        The equations the instance assumes.
    line, col : int
        Where the instance is declared.

    Returns
    -------
    CheckedView
        The view, each obligation established or assumed.

    Raises
    ------
    TheoryError
        If the mapping is not a theory morphism, or an obligation is
        refuted by a model or neither established nor assumed.
    """
    for value in (theory, instance):
        if layer.theories.get(value.name) is not value:
            raise TheoryError(
                f"instance {name!r}: theory {value.name!r} is not recorded in the "
                "theory layer; record it with TheoryLayer.add_theory",
                line,
                col,
            )
    declaration = ViewDecl(
        name=name,
        domain=theory.name,
        codomain=instance.name,
        mappings=tuple(
            ViewMappingDecl(
                source=PatternSyntax(kind="name", name=source, line=line, col=col),
                target=PatternSyntax(kind="name", name=target, line=line, col=col),
                line=line,
                col=col,
            )
            for source, target in mapping.items()
        ),
        assumptions=tuple(
            ViewAssumptionDecl(equation=equation, line=line, col=col)
            for equation in assumed
        ),
        line=line,
        col=col,
    )
    return layer.check_view(declaration)


__all__ = ["check_instance", "check_instance_view", "signature_theory"]
