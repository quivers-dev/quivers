"""Agenda plans: how the agenda engine runs a deduction it cannot run as written.

Lazy instantiation and lexical rules applied in the chart are ways of
running a deduction, not parts of it. The deduction every reader sees (the
checked elaboration, its item family and the classes derived for it,
proofs, generic code over a signature it extends, and every transpile
target) has every instance of a lazily instantiated entry as an entry of
its lexicon, and every entry a chart lexical rule derives from a lexical
item as an entry too (`LexiconEntry.derived_by` names the rule). The agenda
engine instead runs the deduction's *plan*, which encodes both with atoms
of its own:

* a placeholder atom ``__lazy_<k>_<m>`` stands for the instances of a lazy
  entry at one meaning, and rules specialized to it consume it as each
  instance (`quivers.dsl.lexical.lazy`);
* the wrapper atom ``__lexical_item(C, __lexical_level_<d>)`` marks a
  lexical item that ``d`` chart lexical rule applications derived, which
  only the copies of the chart lexical rules at level ``d`` and the
  generated rule ``__lexical_lift`` read
  (`quivers.dsl.lexical.lexical_rules`).

Those atoms never leave the engine. The plan records what each of them, and
each rule it generates, stands for, and the engine reads every item and
application of a run back through that record before handing it out
(`quivers.stochastic.agenda.ChartReveal`): a placeholder item stands for
its instances, a wrapped item for nothing (the lift's conclusion carries
it), and a specialized application for its source rule's application to
the instance it consumed. Neither the lift nor a chart lexical rule is a
rule of the deduction: a lexical rule concludes a wrapped item, and the
lift's conclusion is an axiom occurrence of the lexical item it unwraps,
a written entry's or one a lexical rule derives.
"""

from __future__ import annotations

from collections.abc import Mapping

import didactic.api as dx

from quivers._values import OPAQUE_BY_VALUE, ValueModel
from quivers.dsl.ast_nodes.declarations import DeductionDecl
from quivers.dsl.ast_nodes.objects import ObjectExpr


class AgendaPlan(ValueModel):
    """The deduction the agenda engine runs in place of one, and what it stands for.

    Parameters
    ----------
    deduction
        The deduction the agenda runs: the written deduction's rules and
        entries, with the placeholder entries, the specialized rules, the
        wrapped lexical items, and the lift added.
    sources
        Each rule the plan adds, mapped to the written rule it stands for:
        a specialized rule to its source, a chart lexical rule specialized
        to a placeholder to the lexical rule. The lift is no entry.
    instances
        Each specialized rule's instance category at each premise position
        that takes a placeholder.
    placeholders
        Each placeholder atom, the instance categories it stands for, and
        the plan's lexicon position of each instance's entry (an entry that
        is no axiom, read under ``normalize=lhs`` as the instance's
        production), whose weights the instance also reads where its
        placeholder is in ``apart``.
    apart
        The placeholders of entries that weigh each instance apart
        (``per_instance``), which weigh nothing themselves.
    wrapper
        The atom wrapping lexical items for chart lexical rules, or empty.
    lift
        The rule unwrapping a lexical item, or empty.
    lexical
        The plan's copies of the chart lexical rules, one per lexical rule
        and level, each concluding a wrapped item the lift reads as an
        entry of the deduction.
    """

    deduction: DeductionDecl = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    sources: Mapping[str, str] = dx.field(
        opaque=True, default_factory=dict, extras=OPAQUE_BY_VALUE
    )
    instances: Mapping[str, Mapping[int, ObjectExpr]] = dx.field(
        opaque=True, default_factory=dict, extras=OPAQUE_BY_VALUE
    )
    placeholders: Mapping[str, tuple[tuple[ObjectExpr, int], ...]] = dx.field(
        opaque=True, default_factory=dict, extras=OPAQUE_BY_VALUE
    )
    apart: tuple[str, ...] = ()
    wrapper: str = ""
    lift: str = ""
    lexical: tuple[str, ...] = ()


__all__ = ["AgendaPlan"]
