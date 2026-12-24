"""Whether a deduction may derive an item from itself, and what that requires.

A derivation that uses an item to derive the same item can be repeated
without end, so the item's weight is the sum of an infinite series: the
least fixpoint of the rules, when it exists (Abo Khamis et al. 2022).
That fixpoint exists and iteration reaches it in a closed semiring, whose
closure sums every power of a weight, and in an ω-continuous one; in any
other semiring it may not. A deduction whose rules admit such a cycle must
therefore run in an instance of ``std.semiring``'s ``ClosedSemiring`` or
``OmegaContinuousSemiring``, or declare how its iteration stops with the
``tolerance`` option; otherwise it is refused at check time.

The test is on the rules, sound and incomplete. A rule instance is a step
from each premise to the conclusion; one step can follow another when the
first's conclusion unifies with the second's premise. A cycle of items is
a cycle of steps, so a deduction whose step graph has no cycle has none.
A cycle is also ruled out when every step along it strictly grows, or
every step strictly shrinks, a measure of items: lexicographically, the
input an item covers (in a deduction that reads its items off a sentence,
a premise of a rule with several premises covers strictly less than the
conclusion) and then the item's size (a conclusion that contains every
variable of a premise at least as often, and more constructors, is
larger).

Under structural laws an item stands for its class, whose size is that of
its members without units: the permutative laws keep the constructors and
variables that a size counts, and a unit law removes some. A variable that
may be a unit thus makes a pattern stand for items of several shapes, so
each rule is first replaced by its *unit instances* (`unit_instances`),
which partition its instances by the variables that take a unit.

References
----------
Abo Khamis, M., Ngo, H. Q., Pichler, R., Suciu, D., & Wang, Y. R. (2022).
Convergence of Datalog over (pre-)semirings. *PODS*.
[doi:10.1145/3517804.3524140](https://doi.org/10.1145/3517804.3524140)
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Literal, cast

import didactic.api as dx

from quivers._values import OPAQUE_BY_VALUE, HeldValue, ValueModel
from quivers.dsl.ast_nodes import (
    DeductionDecl,
    ObjectEffectApply,
    ObjectExpr,
    TypeName,
)
from quivers.dsl.compiler._deduction_positions import (
    PositionSlots,
    has_lexicon,
    is_pattern_variable,
    pattern_arguments,
    pattern_symbol,
)
from quivers.dsl.compiler._options import find_option
from quivers.dsl.deduction_structure import merge_structures
from quivers.dsl.semirings.instances import SemiringError
from quivers.qiec.structural_laws import (
    PatternHole,
    StructuralQuotient,
    TermPattern,
)
from quivers.stochastic.agenda import Wildcard

type Pattern = tuple[HeldValue, ...] | Wildcard | HeldValue
"""A chart pattern or one of its arguments."""

type Sign = Literal["+", "-", "0", "?"]
"""How a step changes a measure: grows, shrinks, keeps, or unknown."""

STOP_OPTION = "tolerance"
"""The option that declares how a deduction's iteration stops."""


class RulePattern(ValueModel):
    """A rule's premises and conclusion as patterns over the deduction's items.

    Parameters
    ----------
    name : str
        The rule's name.
    premises : tuple of Pattern
        Its premises.
    conclusion : Pattern
        Its conclusion.
    """

    name: str
    premises: tuple[Pattern, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    conclusion: Pattern = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


def _pattern(expr: ObjectExpr, atoms: frozenset[str], fresh: list[int]) -> Pattern:
    """A rule pattern as a term: applications over atoms and variables.

    Parameters
    ----------
    expr : ObjectExpr
        The pattern as written.
    atoms : frozenset of str
        The deduction's atoms.
    fresh : list of int
        A counter for the variables that stand for forms this reading does
        not look inside, extended in place.

    Returns
    -------
    Pattern
        The term. A form that is neither an application, an atom, a
        numeral, nor a variable is read as a fresh variable, which unifies
        with anything, so the reading never hides a cycle.
    """
    if is_pattern_variable(expr, atoms):
        assert isinstance(expr, TypeName)
        return Wildcard(name=expr.name)
    if isinstance(expr, TypeName):
        return int(expr.name) if expr.name.isdigit() else expr.name
    symbol = pattern_symbol(expr)
    if symbol is None:
        fresh[0] += 1
        return Wildcard(name=f"#{fresh[0]}")
    return (
        symbol,
        *(_pattern(argument, atoms, fresh) for argument in pattern_arguments(expr)),
    )


def structural_heads(decl: DeductionDecl) -> frozenset[str]:
    """The heads of the operations a structural law of a deduction relates.

    Parameters
    ----------
    decl : DeductionDecl
        The deduction, as composed.

    Returns
    -------
    frozenset of str
        The head of the image of each operation with inputs under a view
        whose theory states at least one law; empty for a deduction taken
        modulo no law.
    """
    return frozenset(
        operation.template.effect
        for structure in decl.structure
        if structure.laws
        for operation in structure.operations
        if operation.holes and isinstance(operation.template, ObjectEffectApply)
    )


def _with_holes(pattern: Pattern) -> TermPattern:
    """A pattern spelled as a structural quotient reads patterns.

    Parameters
    ----------
    pattern : Pattern
        The pattern.

    Returns
    -------
    TermPattern
        The pattern with each `Wildcard` a `PatternHole`.
    """
    if isinstance(pattern, Wildcard):
        return PatternHole(name=pattern.name)
    if isinstance(pattern, tuple):
        return tuple(_with_holes(item) for item in pattern)
    return cast(TermPattern, pattern)


def _with_wildcards(pattern: TermPattern) -> Pattern:
    """A quotient's pattern spelled as this module's patterns.

    Parameters
    ----------
    pattern : TermPattern
        The pattern.

    Returns
    -------
    Pattern
        The pattern with each `PatternHole` a `Wildcard`.
    """
    if isinstance(pattern, PatternHole):
        return Wildcard(name=pattern.name)
    if isinstance(pattern, tuple):
        return tuple(_with_wildcards(item) for item in pattern)
    return cast(Pattern, pattern)


def unit_instances(
    decl: DeductionDecl, rules: Sequence[RulePattern]
) -> tuple[RulePattern, ...]:
    """The rules under each choice of the variables that take a unit.

    Parameters
    ----------
    decl : DeductionDecl
        The deduction, as composed.
    rules : Sequence of RulePattern
        Its rules.

    Returns
    -------
    tuple of RulePattern
        The rules themselves without unit laws. With them, one rule per
        unit instance of each rule
        (`quivers.qiec.structural_laws.StructuralQuotient.unit_patterns`),
        its patterns reduced, so that an instance whose other variables take
        terms without units is a step between members without units.
    """
    operations, laws = merge_structures(decl.structure)
    if not any(
        isinstance(side, TypeName) for law in laws for side in (law.lhs, law.rhs)
    ):
        return tuple(rules)
    atoms = frozenset(decl.atoms)
    fresh = [0]

    def read(expr: ObjectExpr) -> TermPattern:
        """A template or a law's side as the quotient reads it.

        Parameters
        ----------
        expr : ObjectExpr
            The term.

        Returns
        -------
        TermPattern
            The pattern, spelled as the rules' patterns are.
        """
        return _with_holes(_pattern(expr, atoms, fresh))

    quotient = StructuralQuotient(
        tuple(
            (operation.name, read(operation.template), operation.holes)
            for operation in operations
        ),
        tuple((law.name, read(law.lhs), read(law.rhs)) for law in laws),
    )
    found: list[RulePattern] = []
    for rule in rules:
        # A variable is one term throughout the rule, so the rule's patterns
        # are reduced together.
        joint: TermPattern = (
            "",
            *(_with_holes(item) for item in (rule.conclusion, *rule.premises)),
        )
        for instance in quotient.unit_patterns(joint):
            assert isinstance(instance, tuple)
            conclusion, *premises = (_with_wildcards(item) for item in instance[1:])
            found.append(
                RulePattern(
                    name=rule.name, premises=tuple(premises), conclusion=conclusion
                )
            )
    return tuple(found)


def rule_patterns(decl: DeductionDecl) -> tuple[RulePattern, ...]:
    """A deduction's rules as patterns, read from the declaration.

    Parameters
    ----------
    decl : DeductionDecl
        The deduction.

    Returns
    -------
    tuple of RulePattern
        One per rule, in order.
    """
    atoms = frozenset(decl.atoms)
    fresh = [0]
    return tuple(
        RulePattern(
            name=rule.name,
            premises=tuple(
                _pattern(premise, atoms, fresh) for premise in rule.premises
            ),
            conclusion=_pattern(rule.conclusion, atoms, fresh),
        )
        for rule in decl.rules
    )


def _renamed(pattern: Pattern, side: int) -> Pattern:
    """A pattern with its variables tagged by the side of a comparison.

    Parameters
    ----------
    pattern : Pattern
        The pattern.
    side : int
        ``0`` or ``1``.

    Returns
    -------
    Pattern
        The pattern with every variable renamed apart.
    """
    if isinstance(pattern, Wildcard):
        return Wildcard(name=f"{side}:{pattern.name}")
    if isinstance(pattern, tuple):
        return tuple(_renamed(item, side) for item in pattern)
    return pattern


def _walk(term: Pattern, substitution: dict[str, Pattern]) -> Pattern:
    """Follow a variable through a substitution.

    Parameters
    ----------
    term : Pattern
        A term.
    substitution : dict of str to Pattern
        The bindings so far.

    Returns
    -------
    Pattern
        The term the variable is bound to, or the term itself.
    """
    while isinstance(term, Wildcard) and term.name in substitution:
        term = substitution[term.name]
    return term


def _unify(left: Pattern, right: Pattern, substitution: dict[str, Pattern]) -> bool:
    """Unify two patterns, extending a substitution.

    Parameters
    ----------
    left, right : Pattern
        The patterns, with their variables apart.
    substitution : dict of str to Pattern
        The bindings so far, extended in place.

    Returns
    -------
    bool
        Whether they have a common instance.
    """
    left = _walk(left, substitution)
    right = _walk(right, substitution)
    if isinstance(left, Wildcard):
        if not (isinstance(right, Wildcard) and right.name == left.name):
            substitution[left.name] = right
        return True
    if isinstance(right, Wildcard):
        substitution[right.name] = left
        return True
    if isinstance(left, tuple) and isinstance(right, tuple):
        return len(left) == len(right) and all(
            _unify(a, b, substitution) for a, b in zip(left, right, strict=True)
        )
    return left == right


def unifiable(left: Pattern, right: Pattern) -> bool:
    """Whether two patterns have a common instance.

    Parameters
    ----------
    left, right : Pattern
        The patterns.

    Returns
    -------
    bool
        True when they unify with their variables renamed apart.
    """
    return _unify(_renamed(left, 0), _renamed(right, 1), {})


def _shape(pattern: Pattern) -> tuple[int, Counter[str]]:
    """A pattern's constructor count and the occurrences of each variable.

    Parameters
    ----------
    pattern : Pattern
        The pattern.

    Returns
    -------
    tuple of int and Counter
        The number of non-variable nodes, and each variable's count.
    """
    if isinstance(pattern, Wildcard):
        return 0, Counter({pattern.name: 1})
    if isinstance(pattern, tuple):
        nodes = 1
        variables: Counter[str] = Counter()
        for item in pattern:
            count, inner = _shape(item)
            nodes += count
            variables.update(inner)
        return nodes, variables
    return 1, Counter()


def _size_sign(premise: Pattern, conclusion: Pattern) -> Sign:
    """How a step from a premise to a conclusion changes the size of items.

    Parameters
    ----------
    premise, conclusion : Pattern
        The two sides, without their positions.

    Returns
    -------
    Sign
        ``"+"`` when the conclusion contains every variable of the premise
        at least as often and has more constructors, ``"-"`` for the
        converse, ``"0"`` when both counts agree, ``"?"`` otherwise.
    """
    p_nodes, p_vars = _shape(premise)
    c_nodes, c_vars = _shape(conclusion)
    covers = all(c_vars[name] >= count for name, count in p_vars.items())
    covered = all(p_vars[name] >= count for name, count in c_vars.items())
    if covers and covered and p_nodes == c_nodes:
        return "0"
    if covers and c_nodes > p_nodes:
        return "+"
    if covered and p_nodes > c_nodes:
        return "-"
    return "?"


def _split(
    pattern: Pattern, slots: PositionSlots
) -> tuple[tuple[Pattern, ...], Pattern]:
    """A pattern's position arguments and the rest of it.

    Parameters
    ----------
    pattern : Pattern
        An item pattern.
    slots : PositionSlots
        Which slots of each symbol hold positions.

    Returns
    -------
    tuple
        The position arguments, and the pattern without them.
    """
    if not isinstance(pattern, tuple) or not pattern:
        return (), pattern
    head = pattern[0]
    flags = slots.get(head, []) if isinstance(head, str) else []
    positions = tuple(
        item
        for index, item in enumerate(pattern[1:])
        if index < len(flags) and flags[index]
    )
    rest = (head,) + tuple(
        item
        for index, item in enumerate(pattern[1:])
        if not (index < len(flags) and flags[index])
    )
    return positions, rest


def _step_signs(
    rule: RulePattern, premise: Pattern, slots: PositionSlots, lexical: bool
) -> tuple[Sign, ...]:
    """How one step of a rule changes each measure of items, most significant first.

    Parameters
    ----------
    rule : RulePattern
        The rule.
    premise : Pattern
        One of its premises.
    slots : PositionSlots
        Which slots hold positions.
    lexical : bool
        Whether the deduction reads its items off a sentence, so every item
        covers some input.

    Returns
    -------
    tuple of Sign
        For a lexical deduction, the change of the input an item covers (a
        premise of a rule with several premises covers strictly less than
        the conclusion; a premise with the conclusion's positions, the
        same) and then of the item's size without its positions; otherwise
        the change of its size.
    """
    conclusion = rule.conclusion
    if not lexical:
        return (_size_sign(premise, conclusion),)
    p_positions, p_rest = _split(premise, slots)
    c_positions, c_rest = _split(conclusion, slots)
    if p_positions == c_positions:
        return ("0", _size_sign(p_rest, c_rest))
    others = {
        position
        for other in rule.premises
        if other is not premise
        for position in _split(other, slots)[0]
    }
    if len(rule.premises) > 1 and all(
        position in c_positions or position in others for position in p_positions
    ):
        return ("+", "?")
    return ("?", "?")


def _components(edges: dict[int, list[int]], nodes: int) -> list[list[int]]:
    """The strongly connected components of a graph.

    Parameters
    ----------
    edges : dict of int to list of int
        Successors of each node.
    nodes : int
        The number of nodes.

    Returns
    -------
    list of list of int
        The components.
    """
    index: dict[int, int] = {}
    low: dict[int, int] = {}
    stack: list[int] = []
    on_stack: set[int] = set()
    found: list[list[int]] = []
    counter = 0

    def visit(node: int) -> None:
        nonlocal counter
        index[node] = low[node] = counter
        counter += 1
        stack.append(node)
        on_stack.add(node)
        for successor in edges.get(node, []):
            if successor not in index:
                visit(successor)
                low[node] = min(low[node], low[successor])
            elif successor in on_stack:
                low[node] = min(low[node], index[successor])
        if low[node] == index[node]:
            component: list[int] = []
            while True:
                member = stack.pop()
                on_stack.discard(member)
                component.append(member)
                if member == node:
                    break
            found.append(component)

    for node in range(nodes):
        if node not in index:
            visit(node)
    return found


def _cycle(
    nodes: Sequence[int],
    edges: dict[int, list[int]],
    signs: Sequence[tuple[Sign, ...]],
    measure: int,
) -> list[int] | None:
    """A set of steps that may form a cycle no measure rules out, if there is one.

    A cycle of items is a cycle of steps. Within a strongly connected set
    of steps, when no step decreases a measure, a step that increases it
    lies on no cycle and is dropped, and symmetrically; when every step
    keeps it, the next measure decides. A set whose steps both increase
    and decrease a measure, or change it unknowably, may cycle.

    Parameters
    ----------
    nodes : Sequence of int
        The steps considered.
    edges : dict of int to list of int
        Which step can follow which.
    signs : Sequence of tuple of Sign
        Each step's change of each measure.
    measure : int
        The measure that decides first.

    Returns
    -------
    list of int or None
        The steps of a cycle not ruled out, or ``None``.
    """
    kept = set(nodes)
    restricted = {node: [t for t in edges.get(node, []) if t in kept] for node in kept}
    ordered = sorted(kept)
    index = {node: position for position, node in enumerate(ordered)}
    local = {
        index[node]: [index[target] for target in targets]
        for node, targets in restricted.items()
    }
    for component in _components(local, len(ordered)):
        members = [ordered[position] for position in component]
        if len(members) == 1 and members[0] not in restricted[members[0]]:
            continue
        if measure >= len(signs[members[0]]):
            return members
        values = {signs[node][measure] for node in members}
        if "?" in values or {"+", "-"} <= values:
            return members
        if values == {"0"}:
            found = _cycle(members, edges, signs, measure + 1)
        else:
            strict = "+" if "+" in values else "-"
            found = _cycle(
                [node for node in members if signs[node][measure] != strict],
                edges,
                signs,
                measure,
            )
        if found is not None:
            return found
    return None


def _abstracted(
    pattern: Pattern, structural: frozenset[str], fresh: list[int]
) -> Pattern:
    """A pattern with each application of a structural operation made a variable.

    A structural law rewrites only inside a term built from the
    operations it relates, so two terms equal modulo the laws agree
    outside their maximal subterms headed by those operations. Reading
    each such subterm as a fresh variable thus keeps every pair of
    patterns with a common instance modulo the laws unifiable.

    Parameters
    ----------
    pattern : Pattern
        The pattern.
    structural : frozenset of str
        The heads of the operations a structural law relates.
    fresh : list of int
        A counter for the variables, extended in place.

    Returns
    -------
    Pattern
        The pattern read up to the laws.
    """
    if isinstance(pattern, tuple) and pattern:
        if pattern[0] in structural:
            fresh[0] += 1
            return Wildcard(name=f"~{fresh[0]}")
        return tuple(_abstracted(item, structural, fresh) for item in pattern)
    return pattern


def cycle_reason(
    rules: Sequence[RulePattern],
    slots: PositionSlots,
    lexical: bool,
    structural: frozenset[str] = frozenset(),
) -> str | None:
    """Why a deduction's rules may derive an item from itself, if they may.

    Under structural laws one step follows another when the first's
    conclusion and the second's premise have a common instance modulo
    the laws, which the comparison reads by abstracting the subterms the
    laws rewrite. The measures are unchanged: a permutative law keeps the
    operations and variable occurrences that the size of an item counts,
    and the rules of a deduction with unit laws are its unit instances
    (`unit_instances`).

    Parameters
    ----------
    rules : Sequence of RulePattern
        The rules.
    slots : PositionSlots
        Which slots of each symbol hold positions.
    lexical : bool
        Whether the items are read off a sentence.
    structural : frozenset of str
        The heads of the operations a structural law of the deduction
        relates; empty for a deduction taken modulo no law.

    Returns
    -------
    str or None
        The rules of a cycle no measure rules out, or ``None`` when no
        item can be derived from itself.
    """
    steps = [(rule, premise) for rule in rules for premise in rule.premises]
    fresh = [0]
    read = [
        (
            _abstracted(rule.conclusion, structural, fresh),
            _abstracted(premise, structural, fresh),
        )
        for rule, premise in steps
    ]
    edges: dict[int, list[int]] = {}
    for source, (conclusion, _premise) in enumerate(read):
        for target, (_conclusion, premise) in enumerate(read):
            if unifiable(conclusion, premise):
                edges.setdefault(source, []).append(target)
    signs = [_step_signs(rule, premise, slots, lexical) for rule, premise in steps]
    found = _cycle(range(len(steps)), edges, signs, 0)
    if found is None:
        return None
    names = sorted({steps[node][0].name for node in found})
    return "rules " + ", ".join(repr(name) for name in names)


def require_convergence(
    decl: DeductionDecl,
    slots: PositionSlots,
    *,
    convergent: bool,
    semiring: str,
) -> None:
    """Refuse a cyclic deduction whose semiring guarantees no fixpoint.

    Parameters
    ----------
    decl : DeductionDecl
        The deduction.
    slots : PositionSlots
        Which slots of each symbol hold positions.
    convergent : bool
        Whether its semiring's theory includes ``ClosedSemiring`` or
        ``OmegaContinuousSemiring``.
    semiring : str
        The instance or theory, for the diagnostic.

    Raises
    ------
    SemiringError
        If the rules may derive an item from itself, the semiring does not
        guarantee the fixpoint, and no ``tolerance`` is declared.
    """
    if convergent or find_option(decl.options, STOP_OPTION) is not None:
        return
    rules = unit_instances(decl, rule_patterns(decl))
    lexical = has_lexicon(decl) and all(rule.premises for rule in rules)
    reason = cycle_reason(rules, slots, lexical, structural_heads(decl))
    if reason is None:
        return
    raise SemiringError(
        f"deduction {decl.name!r} may derive an item from itself ({reason} form a "
        f"cycle), and {semiring} guarantees no fixpoint of a cycle; run it in an "
        "instance of std.semiring.ClosedSemiring or "
        "std.semiring.OmegaContinuousSemiring, or declare how its iteration "
        f"stops with `{STOP_OPTION}=...`",
        decl.line,
        decl.col,
    )


__all__ = [
    "RulePattern",
    "STOP_OPTION",
    "cycle_reason",
    "require_convergence",
    "rule_patterns",
    "structural_heads",
    "unit_instances",
    "unifiable",
]
