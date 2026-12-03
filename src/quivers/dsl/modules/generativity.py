"""Which declarations allocate, and so which functors are generative.

Instantiating a module is *generative* when it allocates something that
belongs to the instance: a sample site or a learnable parameter. Two
instantiations of such a module must not share what they allocate unless
sharing is declared, so each application of a generative functor is a
module of its own, with its own declarations and its own abstract types.
A functor whose instantiation allocates nothing is *applicative*: an
application is identified by the functor and its arguments, so
``F(X).T`` is one type however often it is written.

Allocation is read off the declarations' effects. A computation allocates
when its declared effect row holds an instance of ``Random`` (it names
sample sites) or of ``Param`` (it reads learnable parameters); a program
performs through the ``random`` instance, so it names sample sites; and a
declaration that owns learnable parameters (a morphism that is neither
``observed`` nor ``let``, a deduction with learnable rule weights or latent
lexical categories, an encoder, a decoder) allocates them.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

from quivers.dsl.ast_nodes import (
    DecoderDecl,
    DeductionDecl,
    EncoderDecl,
    LexiconCategoryFixed,
    MorphismDecl,
    OptionName,
    ProgramDecl,
    QiecComputationDecl,
    Statement,
)

ALLOCATING_EFFECTS = frozenset({"Random", "Param"})
"""The prelude interfaces whose instances name sites or parameters."""

PROGRAM_INSTANCES: Mapping[str, str] = {"random": "Random", "score": "Score"}
"""The built-in instances every probabilistic program performs through."""

_NON_ALLOCATING_ROLES = frozenset({"observed", "let"})


def _morphism_role(statement: MorphismDecl) -> str:
    for option in statement.options:
        if option.key == "role" and isinstance(option.value, OptionName):
            return option.value.value
    return "kernel"


def allocation(statement: Statement, effect_of: Callable[[str], str]) -> str | None:
    """What a declaration allocates, if anything.

    Parameters
    ----------
    statement : Statement
        A walked declaration.
    effect_of : Callable[[str], str]
        The interface name of an effect instance, by the instance's name in
        the flat program.

    Returns
    -------
    str | None
        A description of what it allocates, or ``None`` when it allocates
        nothing.
    """
    if isinstance(statement, QiecComputationDecl):
        for entry in statement.effects.entries:
            effect = effect_of(entry.instance)
            if effect in ALLOCATING_EFFECTS:
                return (
                    f"computation {statement.name} performs {entry.instance} : {effect}"
                )
        return None
    if isinstance(statement, ProgramDecl):
        return f"program {statement.name} names sample sites"
    if isinstance(statement, MorphismDecl):
        role = _morphism_role(statement)
        if role in _NON_ALLOCATING_ROLES:
            return None
        return (
            f"morphism {', '.join(statement.names)} ({role}) owns learnable parameters"
        )
    if isinstance(statement, DeductionDecl):
        learnable_rules = [
            rule.name
            for rule in statement.rules
            if any(option.key in ("learnable", "weight") for option in rule.options)
        ]
        latent = [
            entry
            for entry in statement.lexicon
            if not isinstance(entry.category, LexiconCategoryFixed)
        ]
        if (
            learnable_rules
            or latent
            or any(option.key == "learnable" for option in statement.options)
        ):
            return f"deduction {statement.name} owns learnable weights"
        return None
    if isinstance(statement, EncoderDecl | DecoderDecl):
        return f"{statement.kind.removesuffix('_decl')} {statement.name} owns learnable parameters"
    return None


__all__ = [
    "ALLOCATING_EFFECTS",
    "PROGRAM_INSTANCES",
    "allocation",
]
