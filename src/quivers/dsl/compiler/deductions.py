"""Compiler mixin: deduction systems and lexicon loading."""

from __future__ import annotations

import math
from collections.abc import Callable, Hashable, Mapping
from types import MappingProxyType
from functools import partial
from typing import cast

import didactic.api as dx
import torch
import torch.nn as nn

from quivers._values import HeldValue
from quivers.core.algebras import BOOLEAN
from quivers.dsl.ast_nodes import (
    NAT_FIELD,
    SCALAR_FIELDS,
    DeductionDecl,
    LetExprNode,
    LexiconCategoryFixed,
    LexiconCategoryRestricted,
    LexiconCategoryWildcard,
    Module,
    ObjectExpr,
    TypeName,
)
from quivers.dsl.ast_nodes import (
    LetExprBinOp as _LetBinOp,
)
from quivers.dsl.ast_nodes import (
    LetExprCall as _LetCall,
)
from quivers.dsl.ast_nodes import (
    LetExprIndex as _LetIndex,
)
from quivers.dsl.ast_nodes import (
    LetExprLambda as _LetLambda,
)
from quivers.dsl.ast_nodes import (
    LetExprList as _LetList,
)
from quivers.dsl.ast_nodes import (
    LetExprVar as _LetVar,
)
from quivers.dsl.ast_nodes import (
    LexiconEntry as _LexiconEntryAst,
)
from quivers.dsl.ast_nodes._shared import OptionName as _OptionName
from quivers.dsl._deduction_normal_forms import reads_normal_forms
from quivers.dsl.deduction_schemata import (
    SHARED_OPTION,
    USES_OPTION,
    family_parameter_key,
    shared_weight_key,
)
from quivers.dsl.compiler._deduction_positions import (
    pattern_arguments,
    pattern_symbol,
    position_slots,
)
from quivers.dsl.compiler._deduction_productions import (
    NORMALIZE_OPTION,
    normalization_mode,
    production_groups,
)
from quivers.dsl.compiler._deduction_terms import (
    LET_BOUND_VARIABLES_KEY,
    LET_BINDERS_KEY,
    LET_CONSTRUCTORS_KEY,
    RESERVED_TERM_TAGS,
    TERM_ATOM_TAG,
    TERM_LEAF_TAGS,
    atom_term,
    canonical,
    variable_name,
    variable_term,
)
from quivers.dsl.compiler._options import (
    check_option_keys,
    find_option,
    get_option_flag,
    get_option_float,
    get_option_int,
    get_option_name,
)
from quivers.structural.binding import level_name
from quivers.dsl.compiler._prelude import CompileError
from quivers.dsl.compiler.programs import _ProgramsMixin
from quivers.stochastic.agenda import (
    Bindings,
    Completion,
    Computed,
    DeductionSystem,
    InferenceRule,
    Item,
    Pattern,
    Wildcard,
    cky_agenda,
    depth_first_agenda,
    semi_naive_agenda,
)
from quivers.stochastic.agenda import instantiate as _instantiate
from quivers.stochastic.productions import (
    Production,
    ProductionKey,
    ProductionWeights,
)
from quivers.stochastic.semiring import chart_semiring
from quivers.dsl.semirings.instances import (
    LOG_SEMIRING,
    SemiringError,
    declared_instances,
    deduction_semiring,
)
from quivers.dsl.compiler._lexicon_files import load_lexicon_tsv
from quivers.dsl.compiler._deduction_reveal import generated_items, lexical_reveal
from quivers.dsl.compiler._deduction_operations import (
    ChartGrounds,
    ItemValues,
    rule_computed_weight,
    rule_guard,
    rule_views,
    with_fixed,
)
from quivers.dsl.ast_nodes.plans import AgendaPlan
from quivers.qiec._deduction_guards import GuardScope
from quivers.qiec.axes import constructor_field_types
from quivers.qiec.declarations import ConstructorDecl, FamilyDecl
from quivers.qiec.evaluator import RuntimeConstructor
from quivers.qiec.identifiers import ConstructorId, FamilyId
from quivers.qiec.module import QiecModule
from quivers.qiec.kinds import NAT, IndexBinder
from quivers.qiec.rules import (
    ComputedRuleWeight,
    Judgment,
    UndefinedInstance,
    is_schematic,
    schematic_variables,
)
from quivers.qiec.types import (
    IndexConstructor,
    IndexLiteral,
    IndexTerm,
    IndexVariable,
    TypeApplication,
)
from quivers.dsl.compiler._deduction_presentation import (
    TERM_ITEM,
    DeductionPresentation,
    DeductionPresentationError,
    DeductionRule,
    category_term,
    chart_category,
    deduction_guard_names,
    deduction_view_names,
    deduction_presentation,
)
from quivers.qiec.names import member_name


# Category-side pattern carried by a lexicon entry: either a
# wildcard variable (any identifier not declared as an atom) or a
# nested structural pattern over atoms (the chart spelling of a
# category the deduction's presentation reads).
type LexiconPattern = Wildcard | tuple[str | int | "LexiconPattern", ...]

# Logical-form payload attached to a lexicon entry: the result of
# evaluating the entry's ``lf`` template under the empty
# environment.  The let-expression evaluator can return any value
# the program theory admits at the LF position; the concrete
# union below enumerates the possibilities.
type LexiconLF = (
    torch.Tensor
    | int
    | float
    | bool
    | str
    | tuple["LexiconLF", ...]
    | Callable[[dict[str, "LexiconLF"]], "LexiconLF"]
)

# A lexicon entry quadruple ``(word, category_pattern, lf,
# learnable_flag)``; ``lf`` is None for an entry of a deduction whose
# rules read no logical form, which may omit it.
type LexiconEntry = tuple[str, LexiconPattern, LexiconLF | None, bool]

# Closed option-key sets for the deduction surface. Each set lives
# next to the code that consumes it; `check_option_keys`
# rejects anything outside the set with a did-you-mean diagnostic.
#
# * Deduction blocks read the ``semiring``, the ``axioms`` source,
#   the ``start`` goal symbol, the ``depth`` bound, the Kleene-star
#   ``tolerance``, the agenda ``max_iterations``, the item embedding
#   (``signature`` naming a ``syntax`` declaration, and ``encoder``),
#   and whether the weights are normalized per left-hand side
#   (``normalize``). Native proof
#   queries read the optional unfolded limit ``proof_nodes``.
# * Sequent-rule pragmas read the ``learnable`` / ``bounded`` flags
#   and the ``parent`` composition reference.
# * Lexicon-entry pragmas (inline and ``from "file"``) read only the
#   ``learnable`` flag.
_DEDUCTION_OPTION_KEYS: frozenset[str] = frozenset(
    {
        "semiring",
        "axioms",
        "start",
        "depth",
        "tolerance",
        "max_iterations",
        "signature",
        "encoder",
        "proof_nodes",
        NORMALIZE_OPTION,
    }
)
_SEQUENT_RULE_OPTION_KEYS: frozenset[str] = frozenset(
    {"learnable", "parent", "bounded", "weight", "guard", SHARED_OPTION, USES_OPTION}
)
_LEXICON_ENTRY_OPTION_KEYS: frozenset[str] = frozenset({"entry", "learnable"})


def _binds_over_matches(term: IndexTerm, binders: frozenset[str]) -> bool:
    """Whether a term places a binder over a matched term.

    Parameters
    ----------
    term : IndexTerm
        An argument of a rule's conclusion.
    binders : frozenset[str]
        The deduction's binder constructors.

    Returns
    -------
    bool
        Whether some binder of the term has a pattern variable under it.
    """

    def variables(item: IndexTerm) -> bool:
        """Whether a subterm holds a pattern variable.

        Parameters
        ----------
        item : IndexTerm
            The subterm.

        Returns
        -------
        bool
            Whether a variable occurs in it.
        """
        if isinstance(item, IndexVariable):
            return True
        return isinstance(item, IndexConstructor) and any(
            variables(argument) for argument in item.arguments
        )

    if not isinstance(term, IndexConstructor):
        return False
    if term.name in binders and variables(term):
        return True
    return any(_binds_over_matches(argument, binders) for argument in term.arguments)


def _canonical_conclusion(
    conclusion: Judgment, binders: frozenset[str]
) -> Callable[[Item], Item] | None:
    """The map putting a rule's conclusions in level-canonical form.

    A matched term holds its bound variables at the levels of the item it
    was matched in; a conclusion that places it under a binder must rename
    them to the levels they have there, so that alpha-equivalent items are
    one item.

    Parameters
    ----------
    conclusion : Judgment
        The rule's conclusion.
    binders : frozenset[str]
        The deduction's binder constructors.

    Returns
    -------
    Callable[[Item], Item] or None
        The renaming, or ``None`` for a conclusion that places no binder
        over a matched term, whose instances are already canonical.
    """
    if not any(_binds_over_matches(term, binders) for term in conclusion.arguments):
        return None

    def rename(item: Item) -> Item:
        """Rename an instantiated conclusion's bound variables to their levels.

        Parameters
        ----------
        item : Item
            The conclusion.

        Returns
        -------
        Item
            The level-canonical conclusion.
        """
        renamed = canonical(item, binders)
        assert isinstance(renamed, tuple)
        return renamed

    return rename


def _words_display(entry: _LexiconEntryAst) -> str:
    """Human-readable form of a lexicon entry's word tuple."""
    return ", ".join(repr(w) for w in entry.words)


def _candidate_atoms(
    entry: _LexiconEntryAst,
    decl: DeductionDecl,
    atoms_set: set[str],
) -> tuple[str, ...]:
    """Return the atoms over which a lexicon entry's latent category
    distribution ranges.

    * `LexiconCategoryFixed`     -> empty tuple (caller emits
      a single axiom with the fixed category instead of expanding).
    * `LexiconCategoryWildcard`  -> every atom on the
      enclosing deduction.
    * `LexiconCategoryRestricted`-> the listed atoms; each
      atom must appear in the deduction's atom set or compilation
      raises.
    """
    if isinstance(entry.category, LexiconCategoryFixed):
        return ()
    if isinstance(entry.category, LexiconCategoryWildcard):
        return tuple(decl.atoms)
    if isinstance(entry.category, LexiconCategoryRestricted):
        unknown = [a for a in entry.category.atoms if a not in atoms_set]
        if unknown:
            raise CompileError(
                f"deduction {decl.name!r}: lexicon entry for "
                f"{_words_display(entry)} restricts category to "
                f"{list(entry.category.atoms)!r}, but the atom(s) "
                f"{unknown!r} are not declared on the deduction",
                entry.line,
                entry.col,
            )
        return tuple(entry.category.atoms)
    raise CompileError(
        f"deduction {decl.name!r}: lexicon entry for {_words_display(entry)} "
        f"has an unknown category kind {type(entry.category).__name__!r}",
        entry.line,
        entry.col,
    )


def _category_depth(value: Hashable) -> int:
    """Constructor-tree depth of a chart category or item.

    Atoms, bound variables, integer literals, and positions count as
    depth 0; the tagged pairs ``("atom", "S")``, ``("var", "#v1")``,
    and ``("literal", 3)`` are leaves. A ``span`` item has the depth of
    its category. A product ``("product", (c_1, ..., c_n))`` and any
    other wrapping tuple ``(<ctor>, <args>...)`` count as
    :math:`1 + \\max_i \\text{depth}(\\text{args}_i)`. Used to gate
    rules that would otherwise rewrite ``A`` into ``Dia(A)`` or
    ``Cont(A)`` ad infinitum; the checked QIEC search measures its
    conclusions the same way.

    Parameters
    ----------
    value : Hashable
        A chart item, category, or field of one.

    Returns
    -------
    int
        The depth.
    """
    if not isinstance(value, tuple):
        return 0
    if not value:
        return 0
    head = value[0]
    if head in TERM_LEAF_TAGS or head == "literal":
        return 0
    if head == "product" and len(value) == 2 and isinstance(value[1], tuple):
        return 1 + max((_category_depth(v) for v in value[1]), default=0)
    if head == "span":
        # span(I, J, C, ...): depth of the surrounding span is the
        # depth of its category subterm, ignoring positional
        # indices.
        sub = value[3] if len(value) > 3 else None
        return _category_depth(sub) if sub is not None else 0
    # Generic structural constructor: count one and recurse.
    return 1 + max(
        (_category_depth(v) for v in value[1:]),
        default=0,
    )


class SpanItems(dx.Model):
    """The items of a deduction over spans of an input.

    A span item is ``(head, i, j, category[, form])``: it covers the
    positions ``i`` to ``j`` and derives ``category``. A lexicon builds
    its axioms as span items and a span pattern matches them; any other
    item derives itself.

    Parameters
    ----------
    head : str
        The constructor of span items.
    """

    head: str = "span"

    def spans(self, item: Hashable) -> bool:
        """Whether an item is a span item.

        Parameters
        ----------
        item : Hashable
            A chart item.

        Returns
        -------
        bool
            True for ``(head, i, j, category, ...)`` with integer positions.
        """
        return (
            isinstance(item, tuple)
            and len(item) >= 4
            and item[0] == self.head
            and isinstance(item[1], int)
            and isinstance(item[2], int)
        )

    def extent(self, item: Hashable) -> tuple[int, int] | None:
        """The positions an item covers.

        Parameters
        ----------
        item : Hashable
            A chart item.

        Returns
        -------
        tuple of int or None
            ``(i, j)`` for a span item, ``None`` for any other.
        """
        if not self.spans(item):
            return None
        assert isinstance(item, tuple)
        start, end = item[1], item[2]
        assert isinstance(start, int) and isinstance(end, int)
        return (start, end)

    def category(self, item: Hashable) -> Hashable:
        """What an item derives.

        Parameters
        ----------
        item : Hashable
            A chart item.

        Returns
        -------
        Hashable
            The category of a span item; any other item is its own.
        """
        if self.spans(item):
            assert isinstance(item, tuple)
            return item[3]
        return item


def derives_start(category: Hashable, start: str) -> bool:
    """Whether a category is the start symbol.

    The start symbol is an atom ``(TERM_ATOM_TAG, start)``, or the head of
    a head-keyed item ``(start, ...)``.

    Parameters
    ----------
    category : Hashable
        A category.
    start : str
        The start symbol.

    Returns
    -------
    bool
        Whether it names the start symbol.
    """
    if not isinstance(category, tuple) or not category:
        return False
    if category[0] == TERM_ATOM_TAG:
        return len(category) == 2 and category[1] == start
    return category[0] == start


def goal_of(item_type: SpanItems, start: str | None) -> Callable[[Hashable], bool]:
    """The goal of a deduction: the items that derive the start symbol.

    An item derives it when it is the start atom or keyed by the start
    symbol, or when it is a span item whose category is the start atom.

    Parameters
    ----------
    item_type : SpanItems
        The deduction's items.
    start : str or None
        The start symbol; without one every item is a goal.

    Returns
    -------
    Callable[[Hashable], bool]
        The goal predicate.
    """

    def goal(item: Hashable) -> bool:
        """Whether an item derives the start symbol.

        Parameters
        ----------
        item : Hashable
            A chart item.

        Returns
        -------
        bool
            The decision.
        """
        if start is None:
            return True
        if derives_start(item, start):
            return True
        category = item_type.category(item)
        return category is not item and category == (TERM_ATOM_TAG, start)

    return goal


def _with_depth_guard(rule: InferenceRule, depth_n: int) -> InferenceRule:
    """Wrap ``rule.side_condition`` with a category-depth guard.

    The guard rejects firings whose *conclusion category* would
    have constructor depth strictly greater than ``depth_n`` after
    pattern instantiation. Composes with any pre-existing side
    condition the rule already carries (``AND``).

    Parameters
    ----------
    rule
        The inference rule whose conclusion depth is bounded.
    depth_n
        The largest accepted constructor depth.

    Returns
    -------
    InferenceRule
        A rule carrying the conjunction of both conditions.
    """

    existing = rule.side_condition
    conclusion_pattern = rule.conclusion

    def _depth_ok(bindings: Bindings) -> bool:
        """Check the rule's condition and the instantiated conclusion's depth.

        Parameters
        ----------
        bindings
            The variable bindings from matching the rule's premises.

        Returns
        -------
        bool
            Whether the existing condition and depth bound accept the match.
        """
        if existing is not None and not existing(bindings):
            return False
        try:
            instantiated = _instantiate(conclusion_pattern, bindings)
        except KeyError:
            return True  # let the engine handle the missing binding downstream
        return _category_depth(instantiated) <= depth_n

    return rule.with_(side_condition=_depth_ok)


#: The weight key of a rule binding no non-position variable.
BASE_WEIGHT_KEY = "BASE"


def _bindings_key(bindings: dict) -> str:
    """Stable string key over a binding map.

    PyTorch refuses a dot in the name of a parameter, so a binding map
    is written as a sorted sequence of tagged values joined by
    underscores, in which a text's own underscore is doubled and its dot
    is ``_d``. The function is total over any hashable, JSON-stable
    binding values the runtime emits (atoms as `("atom", "S")`,
    slashed categories as nested tuples, integers, …). The caller
    passes only the non-position bindings; the empty map keys as
    `BASE_WEIGHT_KEY`.

    Parameters
    ----------
    bindings : dict
        The variables to key by and their ground values.

    Returns
    -------
    str
        The key.
    """

    def encode(v) -> str:
        if isinstance(v, tuple):
            return "T" + "_".join(encode(x) for x in v) + "E"
        if isinstance(v, str):
            return "S" + v.replace("_", "__").replace(".", "_d")
        if isinstance(v, int):
            return f"I{v}"
        if isinstance(v, float):
            return f"F{v}"
        return "Q" + repr(v).replace(" ", "")

    items = sorted(bindings.items(), key=lambda kv: kv[0])
    return "_".join(f"{k}_{encode(v)}" for k, v in items) or BASE_WEIGHT_KEY


def _pattern_wildcards(pattern: LexiconPattern | str | int) -> set[str]:
    """The wildcard names an agenda pattern mentions.

    Parameters
    ----------
    pattern : LexiconPattern | str | int
        A converted rule pattern: a `Wildcard`, a ground leaf, or a
        tuple of patterns.

    Returns
    -------
    set[str]
        The names.
    """
    if isinstance(pattern, Wildcard):
        return {pattern.name}
    if isinstance(pattern, Computed):
        return {*pattern.names, *pattern.binds}
    if isinstance(pattern, tuple):
        return {name for part in pattern for name in _pattern_wildcards(part)}
    return set()


def _deferred_premises(
    premises: tuple[Pattern, ...],
) -> tuple[tuple[Pattern, ...], Completion | None]:
    """Premises whose computed positions are bound, and what they owe.

    The agenda matches each premise on its own and joins the matches, so
    a premise cannot compute an instantiation, or solve an abstraction at
    variables, from what another premise binds. Such a position binds a
    wildcard of its own instead. Once the join binds every premise
    variable, the completion solves each deferred abstraction for its
    body and checks each deferred instantiation against its wildcard.

    Parameters
    ----------
    premises : tuple of Pattern
        The rule's premise patterns.

    Returns
    -------
    tuple of tuple of Pattern and Completion or None
        The premises, and their completion, ``None`` when no position is
        deferred.
    """
    solved: dict[str, Computed] = {}
    checked: dict[str, Computed] = {}

    def rewrite(pattern: Pattern | HeldValue, local: set[str]) -> Pattern | HeldValue:
        """Replace the deferred positions of one pattern, left to right.

        Parameters
        ----------
        pattern : Pattern | HeldValue
            A pattern or a part of one.
        local : set of str
            The wildcards the premise binds before this part; extended in
            place by what the part binds.

        Returns
        -------
        Pattern | HeldValue
            The part with each deferred position a wildcard.
        """
        if isinstance(pattern, Wildcard):
            local.add(pattern.name)
            return pattern
        if isinstance(pattern, Computed):
            if pattern.solve is None:
                checked[pattern.key] = pattern
            elif not set(pattern.reads) <= local:
                solved[pattern.key] = pattern
            else:
                local.update(pattern.binds)
                return pattern
            local.add(pattern.key)
            return Wildcard(name=pattern.key)
        if isinstance(pattern, tuple):
            return tuple(rewrite(part, local) for part in pattern)
        return pattern

    rewritten = tuple(rewrite(premise, set()) for premise in premises)
    if not solved and not checked:
        return premises, None
    abstractions, checks = tuple(solved.values()), tuple(checked.values())

    def complete(bindings: Bindings) -> Bindings | None:
        """Solve the deferred abstractions, then check the instantiations.

        Parameters
        ----------
        bindings : Bindings
            The join's bindings of every premise wildcard.

        Returns
        -------
        Bindings or None
            The bindings extended by the bodies the abstractions bind, or
            ``None`` when an abstraction does not match its value or an
            instantiation differs from what its wildcard holds.

        Raises
        ------
        ValueError
            If a deferred position reads a wildcard nothing binds, which
            the presentation's validation excludes.
        """
        out = dict(bindings)
        waiting = list(abstractions)
        while waiting:
            ready = [item for item in waiting if set(item.reads) <= out.keys()]
            if not ready:
                raise ValueError(
                    f"the abstraction {waiting[0].key!r} reads a wildcard no "
                    "premise binds"
                )
            for abstraction in ready:
                assert abstraction.solve is not None
                found = abstraction.solve(out[abstraction.key], out)
                if found is None:
                    return None
                for name, value in found.items():
                    if name in out and out[name] != value:
                        return None
                    out[name] = value
            waiting = [item for item in waiting if item not in ready]
        for check in checks:
            unbound = [name for name in check.names if name not in out]
            if unbound:
                raise ValueError(
                    f"the instantiation {check.key!r} reads {unbound[0]!r}, which "
                    "no premise binds"
                )
            try:
                computed = check.compute(out)
            except UndefinedInstance:
                return None
            if out[check.key] != computed:
                return None
        return out

    binds = tuple(dict.fromkeys(name for item in abstractions for name in item.binds))
    return cast(tuple[Pattern, ...], rewritten), Completion(
        binds=binds, complete=complete
    )


def _in_turn(first: Completion | None, second: Completion | None) -> Completion | None:
    """Two completions of a rule's bindings, the second on what the first binds.

    Parameters
    ----------
    first, second : Completion or None
        The completions; ``None`` owes nothing.

    Returns
    -------
    Completion or None
        Their composite, ``None`` when neither owes anything.
    """
    if first is None or second is None:
        return first or second

    def complete(bindings: Bindings) -> Bindings | None:
        """Run both completions, stopping where one fails.

        Parameters
        ----------
        bindings : Bindings
            The join's bindings.

        Returns
        -------
        Bindings or None
            The bindings both extend, or ``None``.
        """
        extended = first.complete(bindings)
        return None if extended is None else second.complete(extended)

    return Completion(
        binds=tuple(dict.fromkeys((*first.binds, *second.binds))), complete=complete
    )


def _make_rule_weight_fn(
    *,
    rule_name: str,
    positions: frozenset[str],
    rule_parent: dict[str, str],
    rule_param_dicts: dict[str, nn.ParameterDict],
    rule_learnable: dict[str, bool],
    rule_bounded: dict[str, bool],
    n_bounded: int = 1,
    fixed: Mapping[str, Hashable] | None = None,
    transform: Callable[[Hashable], Hashable] | None = None,
) -> Callable:
    """Build the `weight_fn` for a learnable / parented rule.

    Semantics:

    * The rule's conclusion weight is
      ``semiring.times(*premise_weights, rule_log_weight)`` where
      ``rule_log_weight`` is one ``nn.Parameter`` per distinct binding
      of the rule's non-position variables (categories and logical
      forms), keyed by `_bindings_key`. Chart positions never enter
      the key, so the rule has one weight at every position and every
      sentence length; a rule with no non-position variable has
      exactly one weight, under `BASE_WEIGHT_KEY`.
    * If the rule declares ``parent=other``, the parent's
      ``rule_log_weight`` under the same key is added in the log
      semirings (LogProb / Viterbi), and so on up the parent chain.
    * A rule in the chain that is not learnable contributes no weight
      of its own; a bounded rule's raw parameter is mapped below zero
      by its own ``bounded`` flag.

    Parameters
    ----------
    rule_name : str
        The rule.
    positions : frozenset[str]
        The rule's position variables, which the key leaves out.
    rule_parent : dict[str, str]
        Each parented rule's parent.
    rule_param_dicts : dict[str, nn.ParameterDict]
        Each learnable or parented rule's parameters, by key.
    rule_learnable : dict[str, bool]
        Whether each rule declares ``learnable``.
    rule_bounded : dict[str, bool]
        Whether each rule declares ``bounded``.
    n_bounded : int
        The number of bounded rules, whose log divides each bounded
        rule's per-firing factor.
    fixed : Mapping[str, Hashable] | None
        Bindings the key also covers, for a rule specialized from
        ``rule_name`` whose specialization fixed some of the source's
        variables.
    transform : Callable[[Hashable], Hashable] | None
        A map every bound value passes through before it is keyed: the
        forgetful map, for a refinement's rule reading its base rule's
        weight.

    Returns
    -------
    Callable
        The weight function the agenda calls with a firing's bindings,
        its premise weights, and the semiring.

    Raises
    ------
    CompileError
        At firing time, if the parent chain cycles.
    """
    fixed_bindings = dict(fixed or {})
    keyed = transform if transform is not None else (lambda value: value)

    # ``bounded=True`` parameterizes the rule weight as
    # ``-softplus(raw_param) - log(n_bounded)`` where ``n_bounded``
    # counts the deduction's bounded rules. The per-firing factor is
    # then strictly below ``1 / n_bounded``, so the total mass any
    # chart item can push through the deduction's bounded rules is
    # strictly below 1. For cycles built from unary bounded rules
    # (each such rule contributes at most one out-edge per item),
    # this caps the delta-propagation operator's row sums below 1,
    # and the LogProb chart's Kleene-star series converges for every
    # parameter value. A per-rule cap of 1 alone would not suffice:
    # interlocking cycles (e.g. an introduction / elimination pair
    # over nested constructors) can diverge even when every
    # individual cycle's log-weight is negative.
    bounded_log_cap = math.log(n_bounded) if n_bounded > 1 else 0.0

    def _bounded_weight(raw: torch.Tensor) -> torch.Tensor:
        return -torch.nn.functional.softplus(raw) - bounded_log_cap

    def _rule_log_weight(key: str, rule_nm: str) -> torch.Tensor:
        own_dict = rule_param_dicts.get(rule_nm)
        if own_dict is None or not rule_learnable.get(rule_nm, False):
            # No own parameter to add; identity in the additive log
            # semiring (and in LogProb specifically).
            return torch.tensor(0.0)
        existing = own_dict.get(key)
        if existing is None:
            # Initialise ``raw_param`` to zero: for bounded rules the
            # initial log-weight is ``-log(2) - log(n_bounded)``, a
            # mildly sub-stochastic per-firing rate.
            existing = nn.Parameter(torch.zeros(()))
            own_dict[key] = existing
        return _bounded_weight(existing) if rule_bounded[rule_nm] else existing

    def weight_fn(bindings, premise_weights, semiring):
        # 1. Premise product (the default semiring-parsing aggregation).
        if not premise_weights:
            base = semiring.unit_like((), torch.empty(0))
        else:
            base = premise_weights[0]
            for w in premise_weights[1:]:
                base = semiring.times(base, w)
        # 2. Own contribution. A learned weight is a log weight, so only
        # the log semirings read one; the others multiply by their one.
        # The key covers the non-position bindings only.
        key = _bindings_key(
            {
                name: keyed(value)
                for name, value in with_fixed(bindings, fixed_bindings).items()
                if name not in positions
            }
        )
        if semiring.log_weights:
            own_w = _rule_log_weight(key, rule_name)
        else:
            own_w = semiring.unit_like((), base)
        total = semiring.times(base, own_w)
        # 3. Parent chain (additive composition in the LogProb / Viterbi
        # log semirings; semiring-product for general K).
        cur = rule_name
        seen = {cur}
        while cur in rule_parent and semiring.log_weights:
            parent = rule_parent[cur]
            if parent in seen:
                raise CompileError(
                    f"rule {rule_name!r}: parent chain cycles at {parent!r}",
                )
            seen.add(parent)
            # A learnable parent contributes its weight under the same
            # key; a parent that only forwards to its own parent
            # contributes nothing of its own.
            total = semiring.times(total, _rule_log_weight(key, parent))
            cur = parent
        return total

    return weight_fn


def _make_shared_weight_fn(
    *, parameter: nn.Parameter, bounded: bool, n_bounded: int = 1
) -> Callable:
    """Build the `weight_fn` of a rule reading a shared weight family.

    The rule's conclusion weight is the semiring product of its premise
    weights and the one log-weight of the family index it names, whatever
    its bindings, so every rule naming that index reads, and trains, the
    same parameter. A bounded rule maps the parameter below zero as a
    learnable rule does.

    Parameters
    ----------
    parameter : nn.Parameter
        The family index's log-weight.
    bounded : bool
        Whether the rule declares ``bounded``.
    n_bounded : int
        The number of bounded rules, whose log divides the factor.

    Returns
    -------
    Callable
        The weight function the agenda calls with a firing's bindings,
        its premise weights, and the semiring.
    """
    cap = math.log(n_bounded) if n_bounded > 1 else 0.0

    def weight_fn(bindings, premise_weights, semiring):
        if not premise_weights:
            base = semiring.unit_like((), torch.empty(0))
        else:
            base = premise_weights[0]
            for w in premise_weights[1:]:
                base = semiring.times(base, w)
        if not semiring.log_weights:
            return semiring.times(base, semiring.unit_like((), base))
        own = -torch.nn.functional.softplus(parameter) - cap if bounded else parameter
        return semiring.times(base, own)

    return weight_fn


type _WeightSource = Callable[
    [
        str,
        frozenset[str],
        Mapping[str, Hashable],
        Callable[[Hashable], Hashable] | None,
    ],
    Callable | None,
]
"""Builds the weight function of a rule that reads one of a deduction's rule weights."""


def _forget_chart(value: Hashable, images: Mapping[str, str]) -> Hashable:
    """The forgetful image of a chart value: every atom renamed to its image.

    Parameters
    ----------
    value : Hashable
        A category, a meaning, or an item, as the chart holds it.
    images : Mapping[str, str]
        Each refined atom's base atom.

    Returns
    -------
    Hashable
        The value over the base's atoms.
    """
    if not isinstance(value, tuple) or not value:
        return value
    if len(value) == 2 and value[0] == TERM_ATOM_TAG and isinstance(value[1], str):
        return (TERM_ATOM_TAG, images.get(value[1], value[1]))
    head = value[0]
    if isinstance(head, str):
        head = images.get(head, head)
    return (head, *(_forget_chart(part, images) for part in value[1:]))


def _make_transported_weight_fn(
    *,
    sources: Mapping[str, _WeightSource],
    deduction: str,
    rule: str,
    positions: frozenset[str],
    fixed: Mapping[str, Hashable],
    images: Mapping[str, str],
) -> Callable:
    """The weight function of a refinement's rule that reads its base rule's weight.

    The base deduction's parameters are looked up when the rule first
    fires, so the base may be compiled after its refinement.

    Parameters
    ----------
    sources : Mapping[str, _WeightSource]
        Each compiled deduction's rule-weight builder.
    deduction : str
        The base deduction.
    rule : str
        The base rule.
    positions : frozenset[str]
        The rule's position variables.
    fixed : Mapping[str, Hashable]
        Bindings a specialization fixed.
    images : Mapping[str, str]
        Each refined atom's base atom.

    Returns
    -------
    Callable
        The weight function: the premises' product times the base rule's
        weight on the forgotten bindings.

    Raises
    ------
    CompileError
        At firing time, if the base deduction was not compiled.
    """
    built: list[Callable | None] = []

    def weight_fn(bindings, premise_weights, semiring):
        if not built:
            source = sources.get(deduction)
            if source is None:
                raise CompileError(
                    f"rule {rule!r} reads the weight of deduction {deduction!r}, "
                    "which was not compiled"
                )
            built.append(
                source(
                    rule,
                    positions,
                    fixed,
                    lambda value: _forget_chart(value, images),
                )
            )
        inner = built[0]
        if inner is not None:
            return inner(bindings, premise_weights, semiring)
        if not premise_weights:
            return semiring.unit_like((), torch.empty(0))
        total = premise_weights[0]
        for weight in premise_weights[1:]:
            total = semiring.times(total, weight)
        return total

    return weight_fn


def _make_production_weight_fn(
    keys: tuple[ProductionKey, ...], productions: ProductionWeights
) -> Callable:
    """Build the `weight_fn` of a rule whose weight is a production weight.

    The conclusion weight is the semiring product of the premise weights
    and the rule's entries in the production table the run has made
    active: under ``normalize=lhs``, the rule's log-probability among
    the productions of its left-hand side, and for a rule specialized to
    a lazily instantiated entry, its source rule's and the consumed
    instance's.

    Parameters
    ----------
    keys : tuple[ProductionKey, ...]
        The production addresses the rule reads.
    productions : ProductionWeights
        The deduction's production weights.

    Returns
    -------
    Callable
        The weight function the agenda calls with a firing's bindings,
        its premise weights, and the semiring.
    """

    def weight_fn(bindings, premise_weights, semiring):
        total = productions.weight(keys[0])
        for key in keys[1:]:
            total = semiring.times(total, productions.weight(key))
        for weight in premise_weights:
            total = semiring.times(weight, total)
        return total

    return weight_fn


def _times_entry_weights(
    weight_fn: Callable | None, factors: tuple[torch.Tensor, ...]
) -> Callable:
    """A rule's weight function times the weights of the instances it consumes.

    Parameters
    ----------
    weight_fn : Callable | None
        The rule's own weight function, or ``None`` for the product of its
        premise weights.
    factors : tuple[torch.Tensor, ...]
        The consumed instances' learned log weights, which only a semiring
        of log weights reads.

    Returns
    -------
    Callable
        The weight function the agenda calls with a firing's bindings, its
        premise weights, and the semiring.
    """

    def weight(bindings, premise_weights, semiring):
        if weight_fn is not None:
            total = weight_fn(bindings, premise_weights, semiring)
        elif premise_weights:
            total = premise_weights[0]
            for premise_weight in premise_weights[1:]:
                total = semiring.times(total, premise_weight)
        else:
            total = semiring.unit_like((), torch.empty(0))
        if not semiring.log_weights:
            return total
        for factor in factors:
            total = semiring.times(total, factor)
        return total

    return weight


def _conjunction(
    *conditions: Callable[[Bindings], bool] | None,
) -> Callable[[Bindings], bool] | None:
    """The side condition holding when each of several holds.

    Parameters
    ----------
    *conditions : Callable[[Bindings], bool] | None
        The conditions, ``None`` for one that always holds.

    Returns
    -------
    Callable[[Bindings], bool] | None
        Their conjunction, evaluated in order, or ``None`` when none is given.
    """
    present = tuple(condition for condition in conditions if condition is not None)
    if not present:
        return None
    if len(present) == 1:
        return present[0]

    def holds(bindings: Bindings) -> bool:
        """Whether every condition holds of a firing.

        Parameters
        ----------
        bindings : Bindings
            The firing's chart values.

        Returns
        -------
        bool
            The conjunction.
        """
        return all(condition(bindings) for condition in present)

    return holds


def _fixed_value(presented: DeductionPresentation, expr: ObjectExpr) -> Pattern:
    """The chart pattern of a value a specialization fixed.

    A specialization fixes a category variable to a category, and a premise
    that is a bare variable to the item the specialized premise spells, an
    item of the deduction's span family whose positions and meaning are
    variables of the specialized rule.

    Parameters
    ----------
    presented : DeductionPresentation
        The deduction's presentation.
    expr : ObjectExpr
        The fixed value as written.

    Returns
    -------
    Pattern
        The value in the chart representation, with a `Wildcard` per
        variable of the specialized rule.
    """
    symbol = pattern_symbol(expr)
    families = [
        family for family, decl in presented.families.items() if decl.name == symbol
    ]
    if not families:
        return chart_category(presented, expr)
    (family,) = families
    start, end, *rest = pattern_arguments(expr)
    positions = tuple(
        IndexLiteral(value=int(position.name), sort=NAT)
        if position.name.isdigit()
        else IndexVariable(name=position.name, sort=NAT)
        for position in (start, end)
        if isinstance(position, TypeName)
    )
    assert len(positions) == 2
    return presented.chart_pattern(
        Judgment(
            family=family,
            arguments=(
                *positions,
                *(category_term(presented, argument) for argument in rest),
            ),
        )
    )


def _term_premises(
    presented: DeductionPresentation, presented_rule: DeductionRule
) -> Callable[[Bindings], bool] | None:
    """The side condition that a term premise written as a variable takes a term.

    A bare variable item ranges over the term form and the forms whose head
    holds positions, one presented rule per form. At the term form the
    premise's chart pattern is the variable alone, which would match an
    item of a positioned form as well, so that firing would be the
    positioned instance's firing a second time. The condition keeps the
    term instance to terms: a value spelled with a positioned form's head
    is that form's item, since such a head is no term constructor.

    Parameters
    ----------
    presented : DeductionPresentation
        The deduction's presentation.
    presented_rule : DeductionRule
        The presented rule.

    Returns
    -------
    Callable[[Bindings], bool] | None
        The condition, or ``None`` when no premise is a term variable or
        the deduction has no positioned form.
    """
    names = tuple(
        pattern.name
        for premise in presented_rule.rule.premises
        if presented.families[premise.judgment.family].name == TERM_ITEM
        and isinstance(pattern := presented.chart_pattern(premise.judgment), Wildcard)
    )
    heads = frozenset(
        presented.forms[decl.name].text if decl.name in presented.forms else decl.name
        for decl in presented.families.values()
        if decl.name != TERM_ITEM
    )
    if not names or not heads:
        return None

    def holds(bindings: Bindings) -> bool:
        """Whether each term variable premise took a term.

        Parameters
        ----------
        bindings : Bindings
            The firing's chart values.

        Returns
        -------
        bool
            Whether no such premise took a positioned form's item.
        """
        return not any(
            isinstance(value := bindings[name], tuple)
            and bool(value)
            and value[0] in heads
            for name in names
        )

    return holds


def _judgment_forms(presented_rule: DeductionRule) -> tuple[FamilyId, ...]:
    """The judgment forms of a presented rule's premises and conclusion.

    A rule whose premise or conclusion is a bare variable is presented as
    one instance per form the variable takes; a rule specialized from it
    has the forms of exactly one of them.

    Parameters
    ----------
    presented_rule : DeductionRule
        The presented rule.

    Returns
    -------
    tuple[FamilyId, ...]
        The premises' forms in order, then the conclusion's.
    """
    rule = presented_rule.rule
    return (
        *(premise.judgment.family for premise in rule.premises),
        rule.conclusion.family,
    )


def _item_declarations(
    module: QiecModule, deduction: str
) -> tuple[FamilyDecl, tuple[ConstructorDecl, ...]] | None:
    """A deduction's checked item family and its constructors.

    Parameters
    ----------
    module : QiecModule
        The checked module.
    deduction : str
        The deduction.

    Returns
    -------
    tuple[FamilyDecl, tuple[ConstructorDecl, ...]] | None
        The family ``<D>.Item`` and its constructors in family order, or
        ``None`` when the module declares none.
    """
    family_id = FamilyId.owned(
        module.module,
        member_name(deduction, "Item"),
        "family",
        member_name(deduction, "Item"),
    )
    family = next((item for item in module.families if item.id == family_id), None)
    if family is None:
        return None
    constructors = {item.id: item for item in module.constructors}
    return family, tuple(constructors[identity] for identity in family.constructors)


def _guard_scope(module: QiecModule, decl: DeductionDecl) -> GuardScope | None:
    """What a deduction's guards may read, from its checked module.

    The labels of the deduction's terms are read off the checked
    declarations: an item constructor by its name below the deduction, and
    a data constructor by its type's key and name. Each data type's
    applied family is the type of the item field that holds it or the
    result of the view that reads it, and a data type reached only
    through another one is the type of that constructor's field.

    Parameters
    ----------
    module : QiecModule
        The checked module.
    decl : DeductionDecl
        The deduction, with its data described.

    Returns
    -------
    GuardScope or None
        The scope, or ``None`` when the module declares no item family for
        the deduction.
    """
    declarations = _item_declarations(module, decl.name)
    if declarations is None:
        return None
    family, item_constructors = declarations
    prefix = family.name.removesuffix("Item")
    by_symbol = {
        constructor.name.removeprefix(prefix): constructor
        for constructor in item_constructors
    }
    families = {item.id: item for item in module.families}
    named = {(item.family, item.name): item for item in module.constructors}
    types: dict[str, TypeApplication] = {}
    for slot in decl.data_slots:
        field = by_symbol[slot.symbol].fields[slot.slot].type
        if slot.key not in SCALAR_FIELDS and isinstance(field, TypeApplication):
            types[slot.key] = field
    results = {item.name: item.type.result for item in module.computations}
    for rule in decl.rules:
        for item in rule.views:
            # A rule specialized to a lexical entry has its source rule's
            # views, which name the computations.
            if item.view is None or not item.computation:
                continue
            result = results[item.computation]
            if isinstance(result, TypeApplication):
                types.setdefault(item.codomain, result)
    labels: list[tuple[str, ConstructorId]] = [
        (symbol, constructor.id) for symbol, constructor in by_symbol.items()
    ]
    data_types: list[tuple[str, TypeApplication]] = []
    pending = [data for data in decl.data if data.key in types]
    seen: set[str] = set()
    while pending:
        data = pending.pop(0)
        if data.key in seen:
            continue
        seen.add(data.key)
        applied = types[data.key]
        owner = next(
            item
            for item in families.values()
            if item.type_constructor == applied.constructor
        )
        for constructor in data.constructors:
            declared = named[(owner.id, constructor.name)]
            labels.append((data.label(constructor.name), declared.id))
            data_types.append((data.label(constructor.name), applied))
            for key, field in zip(
                constructor.fields,
                constructor_field_types(owner, declared, applied),
                strict=True,
            ):
                if key not in (NAT_FIELD, *SCALAR_FIELDS) and key not in types:
                    assert isinstance(field, TypeApplication)
                    types[key] = field
                    pending.extend(item for item in decl.data if item.key == key)
    return GuardScope(
        item_family=family,
        item_constructors=item_constructors,
        term_labels=tuple(labels),
        data_label_types=tuple(data_types),
        families=module.families,
        constructors=module.constructors,
    )


def _chart_item_value(
    presented: DeductionPresentation,
    name: str,
    module: QiecModule,
    item: tuple[object, ...],
) -> RuntimeConstructor:
    """Read an agenda item as a value of the checked deduction's Item family."""
    declarations = _item_declarations(module, name)
    if declarations is None:
        raise ValueError(f"deduction {name!r} has no checked Item family")
    items = ItemValues(*declarations)
    ground = ChartGrounds(presented, items.constructors).ground(item, depth=0)
    return items.value(ground)


class _DeductionsMixin:
    """Mixin: deduction-block compilation methods.

    The compiler base supplies every environment slot below; the
    annotations let the type checker verify each access from a
    mixin method.
    """

    _morphisms: dict
    _deductions: dict[str, DeductionSystem]
    _module: Module
    _signatures: dict
    _encoders: dict
    _agenda_plans: Mapping[str, AgendaPlan]
    _chart_item_readers: dict[
        str, Callable[[QiecModule, tuple[object, ...]], RuntimeConstructor]
    ]

    def _lex_globals_for_structural(self) -> dict:
        """Provided by `_StructuralMixin`."""
        raise NotImplementedError

    def compile_deduction(self, name: str) -> DeductionSystem:
        """Compile a named standalone deduction using the agenda backend."""
        existing = getattr(self, "_deductions", {}).get(name)
        if existing is not None:
            return existing
        declaration = next(
            (
                item
                for item in self._module.statements
                if isinstance(item, DeductionDecl) and item.name == name
            ),
            None,
        )
        if declaration is None:
            raise CompileError(f"unknown deduction {name!r}")
        self._compile_deduction(declaration)
        return self._deductions[name]

    def _compile_deduction(self, decl: DeductionDecl) -> None:
        """Compile a ``deduction { … }`` block into an agenda-engine
        `DeductionSystem` and register it under ``decl.name``.

        Translates the declarative sequent-style rules into the
        runtime's `InferenceRule` form (an identifier that is neither a
        declared atom nor a numeral is a wildcard variable; an atom's
        name is the atom, and is rejected in a chart-position slot).
        Resolves the
        semiring by name. Wires the axiom source — one of:

        * a ``lexicon { ... }`` block, compiled into a learnable
          dispatch table keyed on the input token at each position;
        * a ``lexicon from "path"`` declaration, loaded from a TSV
          file at compile time and treated identically to the
          inline form;
        * an ``axioms = source_name`` declaration, naming a
          previously-defined morphism whose callable returns a
          list of `(item, weight)` pairs given an input;
        * none of the above — the user supplies axioms directly at
          call time (identity axiom-injector).

        The result is callable as ``parse(NAME, input)`` from
        program bodies, producing a `ChartView`.

        Parameters
        ----------
        decl : DeductionDecl
            The declaration.

        Raises
        ------
        CompileError
            If the deduction is declared twice, an option is unknown or
            malformed, a rule fills a chart-position slot with an atom
            or a structured term, a ``parent`` names no rule, or the
            lexicon, the ``syntax`` declaration its ``signature`` option
            names, or its ``encoder`` does not resolve.
        """
        if not hasattr(self, "_deductions"):
            self._deductions = {}
        # A deduction with a lazily instantiated entry or a lexical rule
        # applied in the chart runs as its agenda plan, whose items the
        # system's reveal reads back as the deduction's.
        plan = self._agenda_plans.get(decl.name)
        if plan is not None:
            decl = plan.deduction

        globals_ = dict(getattr(self, "_deductions", {}))
        # The deduction's declared atomic + complex constructor
        # symbols form the user-controlled free term algebra used
        # by lexicon LF expressions, rule weights, and any other
        # let-expressions evaluated inside this deduction's scope.
        # ``atom`` and ``var`` are the reserved leaf tags; every other
        # constructor symbol remains under the user's control.
        globals_[LET_CONSTRUCTORS_KEY] = frozenset(decl.atoms)
        globals_[LET_BINDERS_KEY] = frozenset(decl.binders)

        if decl.name in self._deductions or decl.name in self._morphisms:
            raise CompileError(
                f"deduction {decl.name!r} already declared",
                decl.line,
                decl.col,
            )
        check_option_keys(
            decl.options,
            _DEDUCTION_OPTION_KEYS,
            owner=f"deduction {decl.name!r}",
            line=decl.line,
            col=decl.col,
        )

        # Pattern-conversion: ObjectExpr -> agenda-engine Pattern.
        # The conversion is fully general; users may use any
        # type-expression shape and the runtime pattern-matcher
        # walks it structurally. Identifiers that match a declared
        # atom name become ground atoms; identifiers NOT in the
        # atoms set are treated as wildcard variables (the standard
        # Prolog / Datalog convention: declared constants are
        # ground; undeclared identifiers in patterns are variables).
        atoms_set = set(decl.atoms)

        reserved_clash = sorted((atoms_set | set(decl.binders)) & RESERVED_TERM_TAGS)
        if reserved_clash:
            names = ", ".join(repr(name) for name in reserved_clash)
            noun = "tag" if len(reserved_clash) == 1 else "tags"
            verb = "is" if len(reserved_clash) == 1 else "are"
            raise CompileError(
                f"deduction {decl.name!r}: {names} {verb} reserved "
                f"as term-algebra {noun}; nullary constants use "
                f"{atom_term('<name>')!r} and bound variables use "
                f"{variable_term('<name>')!r}",
                decl.line,
                decl.col,
            )

        # The one reading of the patterns: the deduction's rule
        # presentation, whose judgments this engine spells as chart
        # items. Identifiers that are not declared atoms are variables
        # (the Prolog and Datalog convention), and a span pattern gains
        # a logical form slot when any rule or the ``binders`` block
        # uses one.
        guard_names = deduction_guard_names(decl) | deduction_view_names(decl)
        module = cast(_ProgramsMixin, self).qiec_module if guard_names else None
        guards = (
            {
                item.name: item
                for item in module.computations
                if item.name in guard_names
            }
            if module is not None
            else None
        )
        item_declarations = (
            _item_declarations(module, decl.name) if module is not None else None
        )
        try:
            presented = deduction_presentation(
                decl,
                guards,
                guard_scope=_guard_scope(module, decl) if module is not None else None,
                abstract=(
                    module.abstract_computations
                    if module is not None
                    else MappingProxyType({})
                ),
                callees=(
                    {item.id: item for item in module.computations}
                    if module is not None
                    else MappingProxyType({})
                ),
            )
        except DeductionPresentationError as refusal:
            raise CompileError(str(refusal), refusal.line, refusal.col) from refusal
        # A rule's computed weight is a checked computation of the module,
        # which the agenda evaluates on each firing's bindings.
        computed_weights = {
            item.rule.weight.operation
            for item in presented.rules
            if isinstance(item.rule.weight, ComputedRuleWeight)
        }
        if computed_weights and module is None:
            module = cast(_ProgramsMixin, self).qiec_module
            if module is None:
                raise CompileError(
                    f"deduction {decl.name!r}: a computed rule weight is a "
                    "computation of the checked module, and the source has none",
                    decl.line,
                    decl.col,
                )
            item_declarations = _item_declarations(module, decl.name)
        operations = (
            {
                item.name: item
                for item in module.computations
                if item.name in computed_weights
            }
            if module is not None and computed_weights
            else {}
        )
        item_values = (
            ItemValues(*item_declarations) if item_declarations is not None else None
        )
        presented_by_name: dict[str, list[DeductionRule]] = {}
        for item in presented.rules:
            presented_by_name.setdefault(item.source.name, []).append(item)
        generated = generated_items(plan, presented) if plan is not None else None
        _uses_lf = presented.uses_forms

        # A deduction's span items are those its lexicon builds and its
        # span patterns match; any other item is its own category.
        item_type = SpanItems()

        # The instance the header names, the log semiring without one; a
        # deduction generic over a theory compiles over the log semiring,
        # whose log weights are what its free chart's generators read.
        try:
            choice = deduction_semiring(
                decl, declared_instances(self._module.statements)
            )
        except SemiringError as error:
            raise CompileError(error.message, error.line, error.col) from error
        semiring = chart_semiring(
            (choice.kernel if choice.kernel is not None else LOG_SEMIRING).member
        )

        inference_rules: list = []
        # Each rule may carry a ``#[learnable]`` pragma. A learnable
        # rule has one log-weight per distinct binding of its
        # non-position variables, owned by a per-deduction
        # ``_rule_module`` so the parameters appear in
        # ``model.parameters()`` automatically. Chart positions are
        # inferred from how the rules use each slot (see
        # `position_slots`) and never enter the key. The conclusion
        # weight is the semiring product of the premise weights and
        # the keyed rule parameter; with no learnable pragma a rule
        # reduces to the standard semiring-parsing default (semiring
        # product of premise weights only).
        slots = position_slots(decl)
        # The productions sharing a left-hand side, when the grouping is
        # fixed at compile time; ``normalize=lhs`` requires it.
        normalize_mode, mode_refusal = normalization_mode(decl)
        if mode_refusal is not None:
            raise CompileError(
                mode_refusal.message, mode_refusal.line, mode_refusal.col
            )
        file_rows: tuple[tuple[str, TypeName, LetExprNode], ...] = (
            tuple(load_lexicon_tsv(decl.lexicon_from_file, decl))
            if decl.lexicon_from_file is not None
            else ()
        )
        analysis = production_groups(
            decl,
            slots,
            tuple((word, category) for word, category, _ in file_rows),
            semiring=choice.kernel if choice.kernel is not None else LOG_SEMIRING,
        )
        if normalize_mode == "lhs" and analysis.refusals:
            first = analysis.refusals[0]
            raise CompileError(
                f"{first.message} (required by normalize=lhs)", first.line, first.col
            )
        lexicon_weights: dict[int, torch.Tensor] = {}

        def _free_weight(production: Production) -> torch.Tensor:
            if production.kind == "rule":
                rule = decl.rules[production.index]
                source = rule.weight_source
                if source is not None and source.deduction:
                    # A rule a refinement inherits is its base's rule, whose
                    # free weight it reads.
                    base = self._rule_free_weights.get(source.deduction)
                    if base is None:
                        raise CompileError(
                            f"rule {rule.name!r} reads the weight of deduction "
                            f"{source.deduction!r}, which was not compiled"
                        )
                    return base(source.rule)
                return _rule_free_weight(rule.name)
            total = (
                lexicon_weights[production.index]
                if production.learnable
                else torch.zeros(())
            )
            for family in production.families:
                total = total + _family(family)
            return total

        def _rule_free_weight(name: str) -> torch.Tensor:
            """One of this deduction's rules' free log-weight.

            Parameters
            ----------
            name : str
                The rule.

            Returns
            -------
            torch.Tensor
                Its shared family, its own weight, or zero when it learns
                none.
            """
            rule = rules_by_name[name]
            if not get_option_flag(rule.options, "learnable"):
                return torch.zeros(())
            shared = shared_weight_key(rule)
            if shared is not None:
                return _family(shared)
            owned = rule_param_dicts.get(name)
            if owned is None:
                owned = nn.ParameterDict()
                rule_param_dicts[name] = owned
                rule_module.add_module(f"rule_{name}", owned)
            if BASE_WEIGHT_KEY not in owned:
                owned[BASE_WEIGHT_KEY] = nn.Parameter(torch.zeros(()))
            return owned[BASE_WEIGHT_KEY]

        productions = (
            None
            if analysis.refusals
            else ProductionWeights(
                analysis.groups, _free_weight, normalize=normalize_mode == "lhs"
            )
        )
        rule_learnable = {
            sr.name: get_option_flag(sr.options, "learnable") for sr in decl.rules
        }
        rule_bounded = {
            sr.name: get_option_flag(sr.options, "bounded") for sr in decl.rules
        }
        rule_module = nn.Module()
        rule_param_dicts: dict[str, nn.ParameterDict] = {}
        # Rules naming one shared weight family index read one parameter.
        families = nn.ParameterDict()
        rule_module.add_module("families", families)

        def _family(key: str) -> nn.Parameter:
            spelled = family_parameter_key(key)
            if spelled not in families:
                families[spelled] = nn.Parameter(torch.zeros(()))
            return families[spelled]

        # ``parent`` pragmas form a directed graph from a
        # specialisation to its parent rule; we resolve weight
        # composition by chaining lookups at run time.
        rule_parent: dict[str, str] = {}
        if not hasattr(self, "_rule_weight_sources"):
            self._rule_weight_sources: dict[str, _WeightSource] = {}
            self._rule_free_weights: dict[str, Callable[[str], torch.Tensor]] = {}
        rules_by_name = {sr.name: sr for sr in decl.rules}

        def _source_weight_fn(
            source: str,
            positions: frozenset[str],
            fixed: Mapping[str, Hashable],
            transform: Callable[[Hashable], Hashable] | None,
        ) -> Callable | None:
            """The weight function of a rule that reads one of this deduction's rule weights.

            Parameters
            ----------
            source : str
                The rule of this deduction whose weight is read.
            positions : frozenset[str]
                The reading rule's position variables.
            fixed : Mapping[str, Hashable]
                Bindings the reading rule fixed.
            transform : Callable[[Hashable], Hashable] | None
                The map bound values pass through before they are keyed.

            Returns
            -------
            Callable | None
                The weight function, or None when the source learns no
                weight.
            """
            source_rule = rules_by_name[source]
            shared = shared_weight_key(source_rule)
            if shared is not None:
                return _make_shared_weight_fn(
                    parameter=_family(shared),
                    bounded=get_option_flag(source_rule.options, "bounded"),
                    n_bounded=max(n_bounded_rules, 1),
                )
            if not (rule_learnable.get(source) or source in rule_parent):
                return None
            if source not in rule_param_dicts:
                param_dict = nn.ParameterDict()
                rule_param_dicts[source] = param_dict
                rule_module.add_module(f"rule_{source}", param_dict)
            return _make_rule_weight_fn(
                rule_name=source,
                positions=positions,
                rule_parent=rule_parent,
                rule_param_dicts=rule_param_dicts,
                rule_learnable=rule_learnable,
                rule_bounded=rule_bounded,
                n_bounded=max(n_bounded_rules, 1),
                fixed=fixed,
                transform=transform,
            )

        rule_names_declared = {sr.name for sr in decl.rules}
        # Count the rules whose weight is bounded-reparameterised: the
        # joint cap divides each bounded rule's per-firing factor by
        # this count so their total out-flow from any item stays
        # below 1 (see `_make_rule_weight_fn`).
        n_bounded_rules = sum(
            1
            for sr in decl.rules
            if get_option_flag(sr.options, "bounded")
            and (
                get_option_flag(sr.options, "learnable")
                or find_option(sr.options, "parent") is not None
                or find_option(sr.options, SHARED_OPTION) is not None
            )
        )
        # A rule whose item is a bare variable is one rule per judgment
        # form it ranges over; its instances share its options and its
        # parameters.
        rule_positions: dict[str, frozenset[str]] = {}
        # A schematic rule concludes items that stand for infinitely many
        # ground ones, which a chart cannot hold: such a deduction compiles
        # without chart rules, and running its chart is refused.
        run_refusal = next(
            (
                f"rule {rule.name!r} concludes with "
                f"{', '.join(schematic_variables(rule))!r}, which no premise "
                "binds; a chart holds ground items, so only its certificate "
                "queries run it"
                for rule in presented.presentation.rules
                if schematic_variables(rule)
            ),
            None,
        )
        budget_reason = presented.budget_reason()
        if run_refusal is None and budget_reason is not None:
            run_refusal = (
                f"{budget_reason}; a chart run supplies no budget, so only its "
                "certificate queries, which take one, run it"
            )
        if run_refusal is None and reads_normal_forms(decl):
            run_refusal = (
                "its item slots read terms by normal form, which the module's "
                "generated normalizers compute, so its queries run it"
            )
        for presented_rule in (
            () if is_schematic(presented.presentation) else presented.rules
        ):
            sr, rule_index = presented_rule.source, presented_rule.index
            check_option_keys(
                sr.options,
                _SEQUENT_RULE_OPTION_KEYS,
                owner=f"deduction {decl.name!r}: rule {sr.name!r}",
                line=sr.line,
                col=sr.col,
            )
            premises, completion = _deferred_premises(
                tuple(
                    presented.chart_pattern(premise.judgment)
                    for premise in presented_rule.rule.premises
                )
            )
            conclusion = presented.chart_pattern(presented_rule.rule.conclusion)
            is_learnable = get_option_flag(sr.options, "learnable")
            parent_entry = find_option(sr.options, "parent")
            parent_name: str | None = None
            if parent_entry is not None:
                if not isinstance(parent_entry.value, _OptionName):
                    raise CompileError(
                        f"deduction {decl.name!r}: rule {sr.name!r}: "
                        f"`parent=` must name another rule "
                        f"(identifier), got {parent_entry.value!r}",
                        sr.line,
                        sr.col,
                    )
                parent_name = parent_entry.value.value
                if parent_name not in rule_names_declared:
                    raise CompileError(
                        f"deduction {decl.name!r}: rule {sr.name!r}: "
                        f"`parent={parent_name}` references unknown rule",
                        sr.line,
                        sr.col,
                    )
                rule_parent[sr.name] = parent_name
            weight_fn: Callable | None = None
            positions = frozenset(
                binder.name
                for binder in presented_rule.rule.telescope
                if isinstance(binder, IndexBinder) and binder.sort == NAT
            )
            # Neither a position, nor a value the rule reads only through a
            # view, nor one it computes for its conclusion distinguishes the
            # applications a learned weight rates.
            positions |= {view.hidden for view in sr.views}
            rule_positions[sr.name] = (
                rule_positions.get(sr.name, frozenset()) | positions
            )
            # A rule the plan specializes to a lazily instantiated entry
            # stands for its source rule with the variables the
            # specialization fixed, so it runs the source rule's guard and
            # computed weight on its own bindings and the fixed ones.
            source_rule = plan.sources.get(sr.name) if plan is not None else None
            operated = presented_rule
            if source_rule is not None:
                (operated,) = [
                    candidate
                    for candidate in presented_by_name[source_rule]
                    if _judgment_forms(candidate) == _judgment_forms(presented_rule)
                ]
            fixed_values: dict[str, Pattern] = (
                {
                    binding.name: _fixed_value(presented, binding.value)
                    for binding in sr.weight_source.bindings
                }
                if sr.weight_source is not None
                else {}
            )
            if operated.rule.views:
                completion = _in_turn(
                    completion, rule_views(presented, operated.rule, fixed_values)
                )
            if isinstance(operated.rule.weight, ComputedRuleWeight):
                assert module is not None and item_values is not None
                weight_fn = rule_computed_weight(
                    presented,
                    operated.rule,
                    operations[operated.rule.weight.operation],
                    module,
                    item_values,
                    fixed_values,
                )
            elif sr.weight_source is not None:
                # A rule specialized to a lazily instantiated entry reads
                # its source rule's weight on the source's own bindings:
                # the ones it matches and the ones the specialization fixed.
                # A rule a refinement inherits reads its base rule's weight
                # on the forgetful images of its bindings, from the base's
                # parameters.
                fixed = fixed_values
                if sr.weight_source.deduction:
                    weight_fn = _make_transported_weight_fn(
                        sources=self._rule_weight_sources,
                        deduction=sr.weight_source.deduction,
                        rule=sr.weight_source.rule,
                        positions=positions,
                        fixed=fixed,
                        images={
                            image.atom: image.image for image in sr.weight_source.images
                        },
                    )
                else:
                    weight_fn = _source_weight_fn(
                        sr.weight_source.rule, positions, fixed, None
                    )
            elif presented_rule.shared is not None:
                weight_fn = _make_shared_weight_fn(
                    parameter=_family(presented_rule.shared),
                    bounded=get_option_flag(sr.options, "bounded"),
                    n_bounded=max(n_bounded_rules, 1),
                )
            elif is_learnable or parent_name is not None:
                if sr.name not in rule_param_dicts:
                    param_dict = nn.ParameterDict()
                    rule_param_dicts[sr.name] = param_dict
                    rule_module.add_module(
                        f"rule_{sr.name}",
                        param_dict,
                    )
                weight_fn = _make_rule_weight_fn(
                    rule_name=sr.name,
                    positions=positions,
                    rule_parent=rule_parent,
                    rule_param_dicts=rule_param_dicts,
                    rule_learnable=rule_learnable,
                    rule_bounded=rule_bounded,
                    n_bounded=max(n_bounded_rules, 1),
                )
            if sr.weight_source is not None and sr.weight_source.entries:
                # A rule specialized to an entry that weighs each instance
                # apart reads the consumed instances' weights, which their
                # placeholder does not carry.
                weight_fn = _times_entry_weights(
                    weight_fn,
                    tuple(
                        _family(family)
                        for entry in sr.weight_source.entries
                        for family in decl.lexicon[entry].weights
                    ),
                )
            if productions is not None and productions.normalize:
                source = sr.weight_source
                if source is not None and not source.deduction:
                    # A rule specialized to a lazily instantiated entry
                    # stands for its source rule applied to the instance
                    # it consumes, so it reads both productions' weights.
                    keys: tuple[ProductionKey, ...] = (
                        (
                            "rule",
                            next(
                                index
                                for index, rule in enumerate(decl.rules)
                                if rule.name == source.rule
                            ),
                        ),
                        *(
                            ("lexicon", index)
                            for entry in source.entries
                            for index in analysis.entries[entry]
                        ),
                    )
                else:
                    keys = (("rule", rule_index),)
                weight_fn = _make_production_weight_fn(keys, productions)
            inference_rules.append(
                InferenceRule(
                    name=sr.name,
                    premises=premises,
                    conclusion=conclusion,
                    weight_fn=weight_fn,
                    completion=completion,
                    side_condition=_conjunction(
                        _term_premises(presented, presented_rule),
                        (
                            generated.exclusion(sr.name, premises)
                            if generated is not None
                            else None
                        ),
                        (
                            rule_guard(presented, operated.rule, fixed_values)
                            if operated.rule.side_condition is not None
                            or operated.rule.scopes
                            else None
                        ),
                    ),
                    canonical=_canonical_conclusion(
                        presented_rule.rule.conclusion, frozenset(decl.binders)
                    ),
                )
            )
        # A rule binding no non-position variable has exactly one weight
        # key, so its parameters (its own and its learnable ancestors')
        # exist before any input is parsed and an optimizer built on
        # ``parameters()`` sees them.
        for rule in inference_rules:
            if rule.name not in rule_param_dicts:
                continue
            variables = {
                name
                for pattern in (*rule.premises, rule.conclusion)
                for name in _pattern_wildcards(pattern)
            }
            if rule.completion is not None:
                variables.update(rule.completion.binds)
            if variables - rule_positions[rule.name]:
                continue
            current: str | None = rule.name
            visited: set[str] = set()
            while current is not None and current not in visited:
                visited.add(current)
                owned = rule_param_dicts.get(current)
                if (
                    owned is not None
                    and rule_learnable[current]
                    and BASE_WEIGHT_KEY not in owned
                ):
                    owned[BASE_WEIGHT_KEY] = nn.Parameter(torch.zeros(()))
                current = rule_parent.get(current)

        # ---- Axiom source ----
        #
        # Resolve in priority order:
        #   1. `axioms = some_morphism` (most general).
        #   2. `lexicon { ... }` or `lexicon from "..."` (sugar
        #      for the label-indexed-lookup case).
        #   3. Identity — input itself is the axiom list.

        axioms_source = get_option_name(
            decl.options,
            "axioms",
            line=decl.line,
            col=decl.col,
        )
        # A system whose axioms come from a lexicon has span items, whose
        # extent the goal has to cover; other systems declare none.
        goal_extent: Callable[[Hashable], tuple[int, int] | None] | None
        goal_extent = None
        if axioms_source is not None:
            # General axiom source — look up the named morphism and
            # invoke it on the input at call time. The morphism may
            # be any callable.
            src_name = axioms_source
            if src_name not in self._morphisms:
                raise CompileError(
                    f"deduction {decl.name!r}: axioms source "
                    f"{src_name!r} is not a declared morphism",
                    decl.line,
                    decl.col,
                )
            morph = self._morphisms[src_name]

            def _morphism_axioms(input_value, _morph=morph):
                # The morphism is expected to be a callable that,
                # given the input, returns a list of (item, weight)
                # pairs.
                return list(_morph(input_value))

            axiom_injector: Callable = _morphism_axioms

            axiom_module = morph if isinstance(morph, nn.Module) else None
        elif decl.lexicon or decl.lexicon_from_file is not None:
            # Lexicon-based axiom source. Build a learnable lookup
            # table keyed on the literal word string; emit one
            # axiom per matching (entry, candidate-category) pair
            # per input position. Wildcard ``*`` and restricted
            # ``{A, B, C}`` category positions expand to one axiom
            # per atom in the candidate set, each carrying its own
            # learnable weight; the Categorical distribution over
            # the entry's possible categories is the softmax over
            # these per-atom weights at fit time.
            entries: list[LexiconEntry] = []
            # The shared weight families each entry also reads, in
            # entry order (`LexiconEntry.weights`): the instances of one
            # polymorphic entry, or entries a compiled lexical rule
            # derives, read one parameter per family.
            entry_families: list[tuple[str, ...]] = []
            # An agenda plan's instance of a lazily instantiated entry is
            # no axiom, its placeholder entry entering the chart for it;
            # under normalize=lhs the instance is a production and the
            # placeholder none.
            entry_roles: list[str] = []
            placeholder_atoms = frozenset(e.stands_for for e in decl.lexicon) - {""}
            binders_set = frozenset(decl.binders)
            if decl.lexicon_from_file is not None:
                check_option_keys(
                    decl.lexicon_from_file_options,
                    _LEXICON_ENTRY_OPTION_KEYS,
                    owner=f"deduction {decl.name!r}: lexicon from file",
                    line=decl.line,
                    col=decl.col,
                )

            # Pre-pass: walk every lexicon entry's LF AST and collect
            # the names of variables bound by any declared binder
            # constructor. These names are then treated as
            # constructor-valued during let-expression compilation
            # (so ``Lam(x, App(bark, Var(x)))`` accepts ``x`` as a
            # bound name without requiring the user to list it in
            # ``atoms``). The subsequent alpha-renaming pass
            # (``_normalise_binders``) replaces every such name with
            # a fresh canonical symbol.

            def _collect_bound_vars(node, acc: set[str]) -> None:
                if isinstance(node, _LetCall):
                    if node.func in binders_set and node.args:
                        first = node.args[0]
                        if isinstance(first, _LetVar):
                            acc.add(first.name)
                    for a in node.args:
                        _collect_bound_vars(a, acc)
                elif isinstance(node, _LetBinOp):
                    _collect_bound_vars(node.left, acc)
                    _collect_bound_vars(node.right, acc)
                elif isinstance(node, _LetList):
                    for it in node.items:
                        _collect_bound_vars(it, acc)
                elif isinstance(node, _LetIndex):
                    _collect_bound_vars(node.array, acc)
                    for idx in node.indices:
                        _collect_bound_vars(idx, acc)
                elif isinstance(node, _LetLambda):
                    _collect_bound_vars(node.body, acc)

            bound_var_names: set[str] = set()
            for entry in decl.lexicon:
                if entry.lf is not None:
                    _collect_bound_vars(entry.lf, bound_var_names)
            for _word, _category, form in file_rows:
                _collect_bound_vars(form, bound_var_names)
            # A file-backed lexicon historically allowed a bare LF symbol
            # that was not repeated in the deduction's ``atoms`` list. Keep
            # accepting that spelling, but give it the same tagged constant
            # representation as every declared atom.
            file_constant_names = {
                form.name
                for _word, _category, form in file_rows
                if isinstance(form, _LetVar)
            }
            lf_atom_names = atoms_set | file_constant_names
            # Extend the constructor set so the LF compiler accepts
            # binder constructors AND references to bound variables.
            # Binder constructors are first-class data constructors
            # (they appear as the head of LF subterms); the bound
            # variable names are constructor-like only inside their
            # scope, but at compile time we expand the set
            # uniformly and rely on the alpha-renaming pass to
            # disambiguate scopes.
            globals_[LET_CONSTRUCTORS_KEY] = (
                frozenset(decl.atoms)
                | frozenset(decl.binders)
                | frozenset(bound_var_names)
                | frozenset(file_constant_names)
            )
            globals_[LET_BOUND_VARIABLES_KEY] = frozenset(bound_var_names)
            # The LF compiler treats binder-applied terms specially:
            # the first argument of any constructor listed in
            # ``binders`` is the bound variable. It is renamed to the
            # canonical name of its de Bruijn level
            # (`quivers.structural.binding.level_name`), so
            # alpha-equivalent logical forms are one term and the chart
            # identifies them.

            def _normalise_binders(term, env: dict, depth: int = 0):
                # Rename bound variables to the canonical names of their
                # levels. ``env`` maps source variable names to canonical
                # names; tagged variable references are substituted and
                # tagged constants are never rewritten.
                if isinstance(term, tuple) and term:
                    head = term[0]
                    if head in binders_set and len(term) >= 3:
                        var_name = variable_name(term[1])
                        if var_name is None:
                            raise CompileError(
                                f"binder {head!r} takes a variable name as its "
                                "first argument"
                            )
                        canonical = level_name(depth)
                        new_env = dict(env)
                        new_env[var_name] = canonical
                        body_norm = tuple(
                            _normalise_binders(x, new_env, depth + 1) for x in term[2:]
                        )
                        return (head, variable_term(canonical), *body_norm)
                    name = variable_name(term)
                    if name is not None:
                        if name in env:
                            return variable_term(env[name])
                        if name in lf_atom_names:
                            return atom_term(name)
                        raise CompileError(
                            f"logical form has unbound variable {name!r}"
                        )
                    return tuple(_normalise_binders(x, env, depth) for x in term)
                return term

            for entry in decl.lexicon:
                check_option_keys(
                    entry.options,
                    _LEXICON_ENTRY_OPTION_KEYS,
                    owner=(
                        f"deduction {decl.name!r}: lexicon entry for "
                        f"{_words_display(entry)}"
                    ),
                    line=entry.line,
                    col=entry.col,
                )
                form = entry.lf
                lf_value = None
                if form is None:
                    if _uses_lf:
                        raise CompileError(
                            f"deduction {decl.name!r}: lexicon entry for "
                            f"{_words_display(entry)} requires a logical form",
                            entry.line,
                            entry.col,
                        )
                else:
                    lf_fn = _ProgramsMixin._compile_let_expr(form, globals_=globals_)
                    # A lexical logical form is a closed expression.
                    try:
                        lf_value = _normalise_binders(lf_fn({}), {})
                    except CompileError as error:
                        raise CompileError(
                            f"deduction {decl.name!r}: lexicon entry for "
                            f"{_words_display(entry)} has unresolved variable: {error}",
                            entry.line,
                            entry.col,
                        ) from error
                # Determine the candidate atom set for this entry.
                # Fixed categories produce a single entry; wildcard
                # expands to every atom declared on the deduction;
                # restricted expands to the listed atoms (after
                # validating each appears in the deduction's atom set).
                candidate_atoms = _candidate_atoms(entry, decl, atoms_set)
                fixed_category = (
                    chart_category(presented, entry.category.category)
                    if isinstance(entry.category, LexiconCategoryFixed)
                    else None
                )
                learnable_flag = get_option_flag(entry.options, "learnable")
                # Plural word entries expand here: each word maps to
                # the same category pattern and logical form, with
                # its own axiom rows (and, for latent categories, its
                # own per-atom learnable weights).
                role = (
                    "instance"
                    if entry.stands_for
                    else "placeholder"
                    if isinstance(entry.category, LexiconCategoryFixed)
                    and getattr(entry.category.category, "name", None)
                    in placeholder_atoms
                    else "axiom"
                )
                for word in entry.words:
                    if fixed_category is not None:
                        entries.append(
                            (
                                word,
                                fixed_category,
                                lf_value,
                                learnable_flag,
                            )
                        )
                        entry_families.append(entry.weights)
                        entry_roles.append(role)
                    else:
                        # Wildcard / restricted: expand to one axiom
                        # per candidate atom. Force learnable=True
                        # since the point of the wildcard is to learn
                        # the distribution; the user's [learnable]
                        # flag additionally controls the LF body's
                        # parameters.
                        for atom in candidate_atoms:
                            entries.append(
                                (
                                    word,
                                    atom_term(atom),
                                    lf_value,
                                    True,
                                )
                            )
                            entry_families.append(entry.weights)
                            entry_roles.append(role)
            # File-loaded lexicon: TSV with `word\tcategory\tlf` rows.
            if file_rows:
                file_globals = self._lex_globals_for_structural()
                file_globals.update(globals_)
                file_learnable = get_option_flag(
                    decl.lexicon_from_file_options,
                    "learnable",
                )
                for word, category, form in file_rows:
                    try:
                        raw_lf_value = _ProgramsMixin._compile_let_expr(
                            form, globals_=file_globals
                        )({})
                        lf_value = _normalise_binders(raw_lf_value, {})
                    except CompileError as error:
                        raise CompileError(
                            f"deduction {decl.name!r}: lexicon file "
                            f"{decl.lexicon_from_file!r} entry for {word!r} "
                            f"has unresolved variable: {error}",
                            decl.line,
                            decl.col,
                        ) from error
                    entries.append(
                        (word, atom_term(category.name), lf_value, file_learnable)
                    )
                    entry_families.append(())
                    entry_roles.append("axiom")
            # Allocate one learnable Parameter per learnable entry.
            # We keep the Parameter list on a small nn.Module so it
            # participates in `.parameters()` of any Program that
            # owns the deduction.
            axiom_module = nn.Module()
            param_list: list = []
            for idx, (_w, _cat, _lf, is_learnable) in enumerate(entries):
                read: list[torch.Tensor] = []
                if is_learnable:
                    p = nn.Parameter(torch.zeros(()))
                    axiom_module.register_parameter(f"lex_weight_{idx}", p)
                    read.append(p)
                    lexicon_weights[idx] = p
                read.extend(_family(family) for family in entry_families[idx])
                param_list.append(tuple(read))
            # Capture the axiom-injector as a closure over the
            # entries + parameter list. The LF side-table is
            # keyed by emitted item; consumers can recover the
            # logical form for any chart span by looking it up.
            entries_local = tuple(entries)
            params_local = tuple(param_list)
            roles_local = tuple(entry_roles)
            _lf_table: dict = {}

            def _lexicon_axioms(
                input_value,
                _entries=entries_local,
                _params=params_local,
                _lf_table=_lf_table,
                _one=semiring.one,
                _productions=productions,
                _roles=roles_local,
            ):
                # `input_value` may be a list/tuple of token strings,
                # OR a list of `(token, position)` pairs. We accept
                # bare-string lists for the common case.
                tokens = list(input_value)
                out: list = []
                for pos, tok in enumerate(tokens):
                    if isinstance(tok, tuple) and len(tok) == 2:
                        tok = tok[0]
                    for idx, (word, cat_pat, lf_val, _learn) in enumerate(_entries):
                        if word != tok or _roles[idx] == "instance":
                            continue
                        weight_params = _params[idx]
                        if _roles[idx] == "placeholder" and (
                            _productions is not None and _productions.normalize
                        ):
                            # The placeholder's instances' production
                            # weights are read by the rules that consume it.
                            weight_tensor = torch.tensor(float(_one))
                        elif _productions is not None and _productions.normalize:
                            # A normalized grammar reads the entry's
                            # log-probability among its category's
                            # productions.
                            weight_tensor = _productions.weight(("lexicon", idx))
                        elif weight_params and semiring.log_weights:
                            # The entry's own weight and each shared
                            # family it reads, multiplied; only a
                            # semiring of log weights reads learned
                            # weights, as on the reference machine.
                            weight_tensor = weight_params[0]
                            for weight_param in weight_params[1:]:
                                weight_tensor = semiring.times(
                                    weight_tensor, weight_param
                                )
                        else:
                            # An entry with no learned weight, or in a
                            # semiring whose elements are not log weights,
                            # contributes the multiplicative identity.
                            weight_tensor = torch.tensor(float(_one))
                        # Span items: 4-tuple ``("span", i, j,
                        # cat)`` when no rule references an LF
                        # slot; 5-tuple ``("span", i, j, cat, lf)``
                        # when at least one rule or the
                        # ``binders`` block makes the LF visible.
                        # The shape is fixed per deduction and
                        # detected once at compile time below.
                        head = item_type.head
                        if _uses_lf:
                            item = (head, pos, pos + 1, cat_pat, lf_val)
                        else:
                            item = (head, pos, pos + 1, cat_pat)
                        out.append((item, weight_tensor))
                        _lf_table[item] = lf_val
                return out

            axiom_injector = _lexicon_axioms
            goal_extent = item_type.extent
        else:
            # Identity injector — input is already a list of axioms.
            def _given_axioms(input_value):
                if isinstance(input_value, list):
                    return input_value
                return list(input_value)

            axiom_injector = _given_axioms

            axiom_module = None

        # Goal: items matching the start symbol's atom form for
        # top-level spans. Users override by composing the parse
        # result with their own predicate.
        start = get_option_name(
            decl.options,
            "start",
            line=decl.line,
            col=decl.col,
        )

        _goal = goal_of(item_type, start)

        # Choose an agenda strategy. Default to CKY for
        # context-free-shaped systems; depth-first for proof
        # search (Boolean semiring with rule-arity-2-or-less);
        # semi-naive for Datalog-shaped (no aggregation needed).
        if semiring is BOOLEAN and any(len(r.premises) == 1 for r in inference_rules):
            agenda_factory = depth_first_agenda
        elif semiring is BOOLEAN:
            agenda_factory = semi_naive_agenda
        else:
            agenda_factory = cky_agenda

        # Optional category-depth bound on the conclusion of every
        # rule. Rules like ``dia_intro : span(I, J, A) |- span(I,
        # J, Dia(A))`` add a constructor layer per firing and would
        # otherwise grow chart categories without bound. We attach
        # a uniform `InferenceRule.side_condition` to every
        # rule that gates firings on the *conclusion category's*
        # constructor-tree depth: items whose depth would exceed
        # the user-supplied ``depth=N`` option are dropped. The
        # measure counts every wrapping ``(<ctor>, ...)`` tuple
        # whose head is a category constructor as one unit of depth.
        depth_bound = get_option_int(
            decl.options,
            "depth",
            line=decl.line,
            col=decl.col,
        )
        if depth_bound is not None:
            depth_n = int(depth_bound)
            inference_rules = [_with_depth_guard(r, depth_n) for r in inference_rules]

        # ``tolerance=epsilon`` option exposes Kleene-star
        # convergence semantics for non-idempotent semirings with
        # cyclic rule graphs: when set, the chart's
        # `insert_or_aggregate` terminates re-firings on an
        # item once successive weight updates fall below ``epsilon``.
        # Convergent cycles (cycle log-weight :math:`< 0`) reach a
        # finite fixed point under this rule; divergent cycles
        # (cycle log-weight :math:`\\ge 0`) fail the agenda's
        # ``max_iterations`` safety net, which is the correct
        # rejection of an ill-posed model.
        tolerance_opt = get_option_float(
            decl.options,
            "tolerance",
            line=decl.line,
            col=decl.col,
        )
        tol = float(tolerance_opt) if tolerance_opt is not None else 0.0
        # Compile-time analysis: a deduction whose rule graph
        # contains a strict cycle on a non-idempotent semiring
        # (LogProb / Counting / Inside) needs a positive tolerance
        # to terminate (or it diverges). We do not infer this
        # automatically — that would mask divergent models. Instead
        # the user opts in via ``tolerance=...``; without it the
        # chart insists on exact equality and either terminates
        # immediately (acyclic) or fails the safety net (cyclic
        # without tolerance), preserving the standard
        # semiring-parsing semantics.
        max_iters_opt = get_option_int(
            decl.options,
            "max_iterations",
            line=decl.line,
            col=decl.col,
        )
        system = DeductionSystem(
            name=decl.name,
            rules=tuple(inference_rules),
            semiring=semiring,
            axiom_injector=axiom_injector,
            goal=_goal,
            goal_extent=goal_extent,
            agenda_factory=agenda_factory,
            max_iterations=(
                int(max_iters_opt) if max_iters_opt is not None else 100_000
            ),
            tolerance=tol,
            mappable=True,
            productions=productions,
            production_refusal=(
                analysis.refusals[0].message if analysis.refusals else None
            ),
            run_refusal=run_refusal,
            presentation=presented.presentation,
            quotient=presented.chart_quotient(),
            reveal=(
                lexical_reveal(plan, presented, analysis.entries, productions, _family)
                if plan is not None
                else None
            ),
        )
        # Stash the axiom-module on the system so Programs that
        # reach it (via `parse(NAME, …)`) can include its
        # parameters in their optimizer.
        if axiom_module is not None:
            system.modules["_axiom_module"] = axiom_module
        self._chart_item_readers[decl.name] = partial(
            _chart_item_value, presented, decl.name
        )
        self._rule_weight_sources[decl.name] = _source_weight_fn
        self._rule_free_weights[decl.name] = _rule_free_weight
        # Stash the rule-weight module so its parameters appear in
        # ``model.parameters()`` of any Program that references
        # this deduction. Empty if no rule declared `#[learnable]`.
        if rule_param_dicts or len(families):
            system.modules["_rule_module"] = rule_module
        # Attach the item syntax and encoder, if declared. The
        # chart-query operations (`chart.embedding(pattern)`) consult
        # this attached encoder to compute on-demand item
        # embeddings.
        item_signature = get_option_name(
            decl.options,
            "signature",
            line=decl.line,
            col=decl.col,
        )
        if item_signature is not None:
            sigs = getattr(self, "_signatures", {})
            if item_signature not in sigs:
                raise CompileError(
                    f"deduction {decl.name!r}: signature={item_signature} "
                    "names no syntax declaration",
                    decl.line,
                    decl.col,
                )
            system = system.with_(item_signature=sigs[item_signature])
        item_encoder = get_option_name(
            decl.options,
            "encoder",
            line=decl.line,
            col=decl.col,
        )
        if item_encoder is not None:
            comps = getattr(self, "_encoders", {})
            if item_encoder not in comps:
                raise CompileError(
                    f"deduction {decl.name!r}: unknown item encoder {item_encoder!r}",
                    decl.line,
                    decl.col,
                )
            system = system.with_(item_encoder=comps[item_encoder])
        self._deductions[decl.name] = system


__all__ = []
