"""Elaborate one pure expression against a checked module.

A tool that reads an expression outside a declaration, such as a test body
or an experiment's binding, types it by the checker's own rules: the module's
elaborator, whose registry is the checked module's, lowers the expression in
a context of typed locals. The result is a computation of those locals that
the reference machine runs as it runs any computation of the module.
"""

from __future__ import annotations

from quivers.dsl import ast_nodes as surface
from quivers.dsl._string_graph_members import refuse_ambiguous_word_text
from quivers.dsl._text_relation_scores import refuse_ambiguous_tape_text
from quivers.dsl.qiec_lowering import QvrQiecSource, _Elaborator
from quivers.qiec._judgment_query import stated_contexts
from quivers.qiec.checking import CheckContext, infer_computation
from quivers.qiec.elimination import free_locals
from quivers.qiec.identifiers import ComputationId
from quivers.qiec.module import NamedComputation, QiecModule, validate_module
from quivers.qiec.terms import Local, Return


def checked_elaborator(
    module: QiecModule, syntax: surface.Module, file_path: str
) -> _Elaborator:
    """The elaborator of a checked module, for expressions read beside it.

    Parameters
    ----------
    module : QiecModule
        The checked module, whose declarations the expressions name.
    syntax : surface.Module
        The source the module was checked from.
    file_path : str
        The source file, for diagnostics.

    Returns
    -------
    _Elaborator
        An elaborator whose registry, index sorts, families, constructors,
        effects, instances, handlers and computation signatures are the
        module's. Its constructors carry the refusals the declarations
        state: a literal outside the vocabulary of its field, and a text
        that an alphabet reads in two ways.
    """
    elaborator = _Elaborator(
        QvrQiecSource(
            syntax=syntax,
            module_name=module.module,
            file_path=file_path,
            distribution_families=module.distribution_families,
        )
    )
    elaborator.registry = validate_module(module)
    elaborator.index_sorts.update((item.name, item) for item in module.index_sorts)
    elaborator.families.update((item.name, item) for item in module.families)
    elaborator.constructors.update((item.name, item) for item in module.constructors)
    elaborator.effects.update((item.ref.name, item) for item in module.effects)
    elaborator.instances.update((item.name, item) for item in module.instances)
    elaborator.handlers.update((item.name, item) for item in module.handlers)
    elaborator.computation_signatures.update(
        (item.name, elaborator.registry.computation(item.id))
        for item in module.computations
    )
    elaborator._explicit_judgments.update(stated_contexts(module.computations))
    elaborator._read_signatures()
    refuse_ambiguous_tape_text(elaborator)
    refuse_ambiguous_word_text(elaborator)
    return elaborator


def elaborated_value(
    elaborator: _Elaborator,
    term: surface.LetExprNode,
    locals_: tuple[Local, ...],
    role: str,
    key: str,
) -> NamedComputation:
    """One pure expression as a computation of the locals it reads.

    Parameters
    ----------
    elaborator : _Elaborator
        The module's elaborator (`checked_elaborator`).
    term : surface.LetExprNode
        The expression.
    locals_ : tuple[Local, ...]
        The names in scope, each at its type.
    role : str
        What reads the expression, such as ``"test-term"``, which names the
        computation's identity.
    key : str
        A key unique to the expression and its locals' types under ``role``.

    Returns
    -------
    NamedComputation
        A computation whose parameters are the locals the expression reads,
        in the order they occur in ``locals_``, and whose body returns the
        expression's value; its type is the checker's.

    Raises
    ------
    QiecDiagnosticError
        If the checker refuses the expression, with the message a
        definition body gets.
    """
    path = (role, key)
    context = CheckContext(locals=locals_)
    value = elaborator._lower_value(term, (), context, None, path)
    body = Return(value=value)
    computation_type = infer_computation(body, elaborator.registry, context)
    read = {local.name for local in free_locals(body)}
    identity = ComputationId.derive(elaborator.source.module_name, role, key)
    return NamedComputation(
        id=identity,
        name=f"__{role.replace('-', '_')}_{identity.digest[:16]}",
        telescope=(),
        parameters=tuple(local for local in locals_ if local.name in read),
        body=body,
        type=computation_type,
        origin=elaborator._origin(term, path, "computation"),
    )


__all__: list[str] = []
