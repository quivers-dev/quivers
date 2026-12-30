"""Forward search over items with metavariables, for schematic rules.

A rule variable that occurs in the conclusion and in no premise is
schematic: the rule stands for its instances at every value of the
variable, so the items it concludes stand for all their ground instances.
The search here is forward hyperresolution over such items. A rule fires
on admitted items by most general unification of each premise pattern
with an item, standardized apart and with the occurs check; its
conclusion is the conclusion pattern under the unifier; and an item is new
when no admitted item is a variant of it, that is, equal to it up to a
renaming of metavariables. The query states which open item is taken next.

The lifting lemma for hyperresolution makes the closure complete: every
ground item the rules derive from the inputs is an instance of an admitted
item. A goal is therefore proved when an admitted item has it as an
instance, and refuted when the closure is exhausted without one. The proof
of a ground goal is rebuilt from the derivation of the item it is an
instance of: each inference is instantiated top down by the substitution
the goal fixes, and every metavariable the goal leaves open is set to the
least ground term of its sort. The result is a ground proof whose
inferences are instances of the rules, which the certificate checker
replays.

Under structural laws a metavariable has a sort that no law rewrites and
that contains no position a law rewrites (the checker refuses any other).
Matching modulo the laws then separates: the part of a pattern of sorts
the laws touch is matched against the members of the item's class, as for
ground items, and each subterm of an untouched sort, where every
metavariable lies, is unified syntactically. Because the laws commute with
substitution for such metavariables, the class of an instance is the
instance of the class, and this is a complete set of unifiers modulo the
laws.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from typing import cast

from quivers.qiec import _ground_binding
from quivers.qiec._boolean_chart import BooleanInference
from quivers.qiec._ground_values import ground_text, text_ground
from quivers.qiec._deduction_terms import TERM_FORM, DeductionTerms
from quivers.qiec._search_order import SearchOrder, take_open
from quivers.qiec.identifiers import FamilyId
from quivers.qiec.kinds import IndexBinder, BinderDepths, UserIndexSort
from quivers.qiec.rules import (
    Binding,
    Ground,
    Item,
    Rule,
    RulePresentation,
    _variables,
    evaluate_index,
    ground_literal,
    abstraction_indices,
    match_image,
    match_index,
    miller_parameters,
    names_bound_variables,
    parameter_scope,
    schematic_variables,
)
from quivers.qiec.structural_laws import (
    ITEM_ROOT,
    PatternHole,
    StructuralQuotient,
    Term,
    TermPattern,
)
from quivers.qiec.types import (
    INT,
    STRING,
    IndexConstructor,
    IndexInstantiation,
    IndexLiteral,
    IndexProduct,
    IndexSum,
    IndexTerm,
    IndexVariable,
    TypeExpr,
    render_static,
)
from quivers.qiec.phrases import Phrase, mention_static, phrase
from quivers.stochastic.indexed import guard_holds

META = "?"
"""The head of a metavariable occurrence, which is no identifier."""


def metavariable(number: int) -> Ground:
    """A metavariable occurrence.

    Parameters
    ----------
    number : int
        The metavariable.

    Returns
    -------
    Ground
        The term ``(META, number)``, whose head no constructor has.
    """
    return (META, number)


def meta_number(term: Ground) -> int | None:
    """The metavariable a term is, if it is one.

    Parameters
    ----------
    term : Ground
        A term.

    Returns
    -------
    int or None
        Its number, or ``None`` when the term is not a metavariable.
    """
    if isinstance(term, tuple) and len(term) == 2 and term[0] == META:
        number = term[1]
        assert isinstance(number, int)
        return number
    return None


def metavariables(term: Ground) -> Iterator[int]:
    """The metavariables of a term, in first-occurrence order, with repeats.

    Parameters
    ----------
    term : Ground
        A term.

    Yields
    ------
    int
        Each metavariable occurrence's number.
    """
    pending: list[Ground] = [term]
    while pending:
        current = pending.pop()
        number = meta_number(current)
        if number is not None:
            yield number
        elif isinstance(current, tuple):
            pending.extend(reversed(current[1:]))


def is_ground(term: Ground) -> bool:
    """Whether a term has no metavariable.

    Parameters
    ----------
    term : Ground
        A term.

    Returns
    -------
    bool
        True when no subterm is a metavariable.
    """
    return next(metavariables(term), None) is None


def rename(term: Ground, mapping: Callable[[int], int]) -> Ground:
    """Rename the metavariables of a term.

    Parameters
    ----------
    term : Ground
        A term.
    mapping : Callable[[int], int]
        The new number of each metavariable.

    Returns
    -------
    Ground
        The term with every metavariable renamed.
    """
    number = meta_number(term)
    if number is not None:
        return metavariable(mapping(number))
    if isinstance(term, tuple):
        return (term[0], *(rename(part, mapping) for part in term[1:]))
    return term


class Binders:
    """Where the terms of a deduction bind variables, for substitution.

    A deduction holds every term in one sort; when that sort has binders
    (`quivers.qiec.kinds.UserIndexSort.binding_fields`), its terms carry de
    Bruijn indices and the operations here are those of
    `quivers.qiec._ground_binding`. A metavariable stands for a term with
    no variable bound inside the item: an occurrence under ``c`` binders
    is the value moved under them, so every operation that moves a term
    moves its metavariables with it and leaves them as they are.

    Parameters
    ----------
    sort : UserIndexSort or None
        The deduction's sort with binders, or ``None`` when no term binds.
    """

    def __init__(self, sort: UserIndexSort | None) -> None:
        self.sort = sort
        self.root: BinderDepths = () if sort is None else sort.empty_scope
        self.scopes: dict[str, tuple[BinderDepths, ...]] = {}
        self.variables: dict[str, int] = {}
        if sort is not None:
            for constructor, *_ in sort.binding_fields:
                label = sort.constructors[constructor]
                self.scopes[label] = sort.binds(label)
            self.variables = {
                sort.constructors[constructor]: space
                for constructor, space in sort.variable_constructors
            }

    def inside(self, label: str, position: int, depth: BinderDepths) -> BinderDepths:
        """The scope of an argument of a constructor.

        Parameters
        ----------
        label : str
            The constructor.
        position : int
            The argument.
        depth : BinderDepths
            The scope around the constructor.

        Returns
        -------
        BinderDepths
            The scope extended by what the argument binds.
        """
        scopes = self.scopes.get(label)
        return _ground_binding.extend(depth, scopes[position]) if scopes else depth

    def under(self, term: Ground) -> tuple[BinderDepths, ...] | None:
        """The variables each argument of a term's head binds.

        Parameters
        ----------
        term : Ground
            A term.

        Returns
        -------
        tuple of BinderDepths or None
            One scope per argument, or ``None`` when the head binds none.
        """
        if not isinstance(term, tuple) or not term or not isinstance(term[0], str):
            return None
        return self.scopes.get(term[0])

    def shift(self, term: Ground, inner: BinderDepths, outer: BinderDepths) -> Ground:
        """Move a term from one scope to another.

        Parameters
        ----------
        term : Ground
            The term, in ``outer``; it mentions no variable that ``inner``
            lacks.
        inner : BinderDepths
            The scope it moves to.
        outer : BinderDepths
            The scope it is in.

        Returns
        -------
        Ground
            The term with each free variable's index changed by the
            difference of the scopes in its space.
        """
        if self.sort is None or inner == outer:
            return term
        return _ground_binding.shift(
            term, tuple(map(int.__sub__, inner, outer)), self.sort
        )

    def free(self, term: Ground) -> frozenset[tuple[int, int]]:
        """The free variables of a term, its metavariables aside.

        Parameters
        ----------
        term : Ground
            The term.

        Returns
        -------
        frozenset of tuple of int and int
            The space of each and its index counted outside the term.
        """
        if self.sort is None:
            return frozenset()
        return _ground_binding.free_variables(term, self.sort)


type MetaScopes = tuple[tuple[int, int], ...]
"""The scopes of a metavariable: each space with a bound, and the bound."""


class Unifier:
    """A substitution of terms for metavariables, built by unification.

    Bindings are kept triangular: a bound metavariable's value may mention
    other metavariables, which `resolve` follows. Each metavariable has a
    level, the scope of the variables its value may refer to as bound:
    empty for a term of the item, and the variables a scope binds for its
    body or for the subterm at a position under them. Its value is held at
    its level, and an occurrence at a depth stands for the value moved
    under the binders between, so a binding at a depth moves the term out
    from under them and fails when the term mentions a variable the
    metavariable cannot see. A metavariable inside the term that may see
    such a variable is *pruned*: bound to a fresh one whose level is the
    part of its own that the binding's level holds (Miller 1991).

    A metavariable may also have a scope ``n`` in a space: every free
    variable of its value in that space is below ``n``
    (`quivers.qiec.rules.RuleScope`); binding it checks that bound and
    lowers the scopes of the metavariables inside the term to it.

    Parameters
    ----------
    binders : Binders
        Where terms bind variables.
    levels : dict[int, BinderDepths]
        The level of each metavariable whose level is not empty, shared and
        never copied, since a metavariable's level is fixed when it is made;
        pruning adds the levels of the metavariables it makes.
    allocate : Callable[[int], int]
        Reserves fresh metavariable numbers and gives the first.
    restricted : Callable[[], None]
        Called when a unifier may exist that these levels cannot hold, so
        that a search records that its closure is incomplete.
    bindings : Mapping[int, Ground] or None
        Initial bindings, copied.
    scopes : Mapping[int, Mapping[int, int]] or None
        Initial scopes, by metavariable and space, copied.
    pruned : Mapping[int, int] or None
        For each metavariable pruning has made, the one it stands in for,
        copied.
    """

    def __init__(
        self,
        binders: Binders,
        levels: dict[int, BinderDepths],
        allocate: Callable[[int], int],
        restricted: Callable[[], None],
        bindings: Mapping[int, Ground] | None = None,
        scopes: Mapping[int, Mapping[int, int]] | None = None,
        pruned: Mapping[int, int] | None = None,
    ) -> None:
        self.binders = binders
        self.levels = levels
        self.allocate = allocate
        self.restricted = restricted
        self.bindings: dict[int, Ground] = dict(bindings or {})
        self.scopes: dict[int, dict[int, int]] = {
            number: dict(bounds) for number, bounds in (scopes or {}).items()
        }
        self.pruned: dict[int, int] = dict(pruned or {})

    def copy(self) -> Unifier:
        """An independent copy, for a branch of the search.

        Returns
        -------
        Unifier
            The copy.
        """
        return Unifier(
            self.binders,
            self.levels,
            self.allocate,
            self.restricted,
            self.bindings,
            self.scopes,
            self.pruned,
        )

    def level(self, number: int) -> BinderDepths:
        """The level of a metavariable.

        Parameters
        ----------
        number : int
            The metavariable.

        Returns
        -------
        BinderDepths
            The variables its value may refer to as bound.
        """
        return self.levels.get(number, self.binders.root)

    def walk(self, term: Ground, depth: BinderDepths) -> Ground:
        """Follow bindings at the root of a term.

        Parameters
        ----------
        term : Ground
            A term.
        depth : BinderDepths
            The variables bound around its position.

        Returns
        -------
        Ground
            The term, or the value its root metavariable is bound to moved
            to the position, followed until the root is not a bound
            metavariable.
        """
        number = meta_number(term)
        if number is None or number not in self.bindings:
            return term
        level = self.level(number)
        return self.binders.shift(self.walk(self.bindings[number], level), depth, level)

    def resolve(self, term: Ground, depth: BinderDepths | None = None) -> Ground:
        """Apply the substitution throughout a term.

        Parameters
        ----------
        term : Ground
            A term.
        depth : BinderDepths or None
            The variables bound around its position, none when omitted.

        Returns
        -------
        Ground
            The term with every bound metavariable replaced.
        """
        if depth is None:
            depth = self.binders.root
        number = meta_number(term)
        if number is not None:
            if number not in self.bindings:
                return term
            level = self.level(number)
            return self.binders.shift(
                self.resolve(self.bindings[number], level), depth, level
            )
        if not isinstance(term, tuple):
            return term
        scopes = self.binders.under(term)
        return (
            term[0],
            *(
                self.resolve(
                    part,
                    _ground_binding.extend(depth, scopes[index]) if scopes else depth,
                )
                for index, part in enumerate(term[1:])
            ),
        )

    def occurs(self, number: int, term: Ground) -> bool:
        """Whether a metavariable occurs in a resolved term.

        Parameters
        ----------
        number : int
            The metavariable.
        term : Ground
            A term with no bound metavariable.

        Returns
        -------
        bool
            True when binding the metavariable to the term would make a
            cyclic term.
        """
        return number in set(metavariables(term))

    def restrict(self, term: Ground, space: int, bound: int, level: int) -> bool:
        """Require a term's free variables of one space to lie below a bound.

        A scope is held in its metavariable's own counting, which sees the
        variables a value of its level may refer to as bound: the scope
        ``n`` of a term of the item is ``n + level`` for a value whose
        level holds ``level`` variables of the space.

        Parameters
        ----------
        term : Ground
            A resolved term.
        space : int
            The space.
        bound : int
            The bound, counted at the term's level.
        level : int
            The variables of the space the term's level holds.

        Returns
        -------
        bool
            Whether the term's own free variables lie below it; the scope
            of every metavariable in it is lowered to the same bound
            counted at that metavariable's level.
        """
        if any(
            own == space and index >= bound for own, index in self.binders.free(term)
        ):
            return False
        for inner in set(metavariables(term)):
            self.lower(inner, space, bound - level + self.level(inner)[space])
        return True

    def lower(self, number: int, space: int, bound: int) -> None:
        """Lower an unbound metavariable's scope to a bound, if it is higher.

        Parameters
        ----------
        number : int
            The metavariable.
        space : int
            The space.
        bound : int
            The bound, counted at its level.
        """
        bounds = self.scopes.setdefault(number, {})
        bounds[space] = min(bound, bounds.get(space, bound))

    def scope(self, number: int, space: int, bound: int) -> bool:
        """Bound the free variables of a metavariable's value in one space.

        Parameters
        ----------
        number : int
            A metavariable; one whose level holds ``k`` variables of the
            space is the body of a scope that binds them, so the bound
            applies to the abstraction and its value's free variables lie
            below ``bound + k``.
        space : int
            The space.
        bound : int
            The bound, counted outside the item.

        Returns
        -------
        bool
            Whether its value, if it has one, satisfies the bound; when
            unbound, its scope is lowered to the bound.
        """
        level = self.level(number)
        own = bound + level[space]
        if number in self.bindings:
            value = self.resolve(metavariable(number), level)
            return self.restrict(value, space, own, level[space])
        self.lower(number, space, own)
        return True

    def prune(
        self,
        term: Ground,
        depth: BinderDepths,
        seen: BinderDepths,
        around: BinderDepths,
    ) -> bool:
        """Keep a term's metavariables from the variables a binding cannot see.

        The term is at a position under ``around``, and the metavariable it
        is bound to sees only the outer ``seen`` of those variables. A
        metavariable in the term sees the outermost variables of its own
        position, as many as its level holds. One that sees some of the
        hidden variables but none bound inside the term is bound to a fresh
        metavariable that sees the outer ``seen`` alone. One that sees
        variables bound inside the term sees every hidden one as well, and
        no level describes the rest, so the binding is given up.

        Parameters
        ----------
        term : Ground
            A resolved term.
        depth : BinderDepths
            The variables bound around it.
        seen : BinderDepths
            The level of the metavariable being bound.
        around : BinderDepths
            The variables bound around the whole term.

        Returns
        -------
        bool
            Whether every metavariable could be kept from them.
        """
        number = meta_number(term)
        if number is None:
            if not isinstance(term, tuple):
                return True
            scopes = self.binders.under(term)
            return all(
                self.prune(
                    part,
                    _ground_binding.extend(depth, scopes[index]) if scopes else depth,
                    seen,
                    around,
                )
                for index, part in enumerate(term[1:])
            )
        if number in self.bindings:
            return True
        level = self.level(number)
        kept: list[int] = []
        for own, outer, whole in zip(level, seen, around, strict=True):
            if own <= outer or outer == whole:
                kept.append(own)
            elif own <= whole:
                kept.append(outer)
            else:
                return False
        if tuple(kept) != level:
            fresh = self.allocate(1)
            self.levels[fresh] = tuple(kept)
            self.pruned[fresh] = self.pruned.get(number, number)
            for space, bound in self.scopes.get(number, {}).items():
                self.lower(fresh, space, bound - level[space] + kept[space])
            self.bindings[number] = metavariable(fresh)
        return True

    def bind(self, number: int, term: Ground, depth: BinderDepths) -> bool:
        """Bind an unbound metavariable at a position.

        Parameters
        ----------
        number : int
            The metavariable, whose level the depth holds.
        term : Ground
            The term at the position.
        depth : BinderDepths
            The variables bound around the position.

        Returns
        -------
        bool
            Whether the binding exists: the term does not contain the
            metavariable, mentions none of the variables the metavariable
            cannot see, and keeps its scope. A binding that `prune` gives
            up is reported to ``restricted`` and does not exist.
        """
        level = self.level(number)
        term = self.resolve(term, depth)
        if self.occurs(number, term):
            return False
        if level != depth:
            hidden = tuple(map(int.__sub__, depth, level))
            assert min(hidden) >= 0
            if any(index < hidden[space] for space, index in self.binders.free(term)):
                return False
            if not self.prune(term, depth, level, depth):
                self.restricted()
                return False
            term = self.binders.shift(self.resolve(term, depth), level, depth)
        for space, bound in self.scopes.get(number, {}).items():
            if not self.restrict(term, space, bound, level[space]):
                return False
        self.bindings[number] = term
        return True

    def unify(
        self, left: Ground, right: Ground, depth: BinderDepths | None = None
    ) -> bool:
        """Extend the substitution so that two terms are equal.

        Parameters
        ----------
        left : Ground
            A term.
        right : Ground
            A term at the same position.
        depth : BinderDepths or None
            The variables bound around the position, none when omitted.

        Returns
        -------
        bool
            Whether a unifier exists; on failure the substitution may hold
            bindings this call made, so callers unify on a copy.
        """
        pending = [(left, right, self.binders.root if depth is None else depth)]
        while pending:
            a, b, here = pending.pop()
            a, b = self.walk(a, here), self.walk(b, here)
            if a == b:
                continue
            first, second = meta_number(a), meta_number(b)
            if first is not None and (
                second is None or sum(self.level(first)) >= sum(self.level(second))
            ):
                if not self.bind(first, b, here):
                    return False
                continue
            if second is not None:
                if not self.bind(second, a, here):
                    return False
                continue
            if (
                not isinstance(a, tuple)
                or not isinstance(b, tuple)
                or len(a) != len(b)
                or a[0] != b[0]
            ):
                return False
            scopes = self.binders.under(a)
            pending.extend(
                (
                    x,
                    y,
                    _ground_binding.extend(here, scopes[index]) if scopes else here,
                )
                for index, (x, y) in enumerate(zip(a[1:], b[1:], strict=True))
            )
        return True


class SchematicSorts:
    """The sorts of a deduction's positions, as the schematic search needs them.

    Parameters
    ----------
    presentation : RulePresentation
        The deduction's checked rule presentation.
    terms : DeductionTerms
        The types of its term labels.
    """

    def __init__(self, presentation: RulePresentation, terms: DeductionTerms) -> None:
        self.presentation = presentation
        self.terms = terms
        self._arguments: dict[FamilyId, tuple[TypeExpr, ...]] = {}
        for form in presentation.judgments:
            self._arguments[form.id] = (
                (terms.item_type,)
                if form.name == TERM_FORM
                else terms.fields(form.name)
            )
        self._variables: dict[str, dict[str, TypeExpr]] = {}
        self.binders = Binders(_binder_sort(presentation))
        self.least = _least_terms(terms, self.binders)
        self.structural = _structural_types(presentation, terms)

    def arguments(self, family: FamilyId) -> tuple[TypeExpr, ...]:
        """The types of a judgment form's arguments.

        Parameters
        ----------
        family : FamilyId
            The judgment form.

        Returns
        -------
        tuple of TypeExpr
            One type per argument.
        """
        return self._arguments[family]

    def fields(self, label: str) -> tuple[TypeExpr, ...]:
        """The field types of a term label.

        Parameters
        ----------
        label : str
            The label.

        Returns
        -------
        tuple of TypeExpr
            One type per field.
        """
        return self.terms.fields(label)

    def variables(self, rule: Rule) -> Mapping[str, TypeExpr]:
        """The type of each variable of a rule.

        Parameters
        ----------
        rule : Rule
            The rule.

        Returns
        -------
        Mapping of str to TypeExpr
            The type of the positions each variable fills.
        """
        found = self._variables.get(rule.name)
        if found is None:
            found = self.terms.variable_types(self.presentation, rule)
            self._variables[rule.name] = found
        return found

    def least_term(self, type_: TypeExpr) -> Ground:
        """The least ground term of a type.

        Parameters
        ----------
        type_ : TypeExpr
            The type.

        Returns
        -------
        Ground
            The term of fewest constructors, the earliest declared among
            those of equal size.

        Raises
        ------
        ValueError
            If the type has no ground term.
        """
        found = self.least.get(type_)
        if found is None:
            raise ValueError(f"the sort {type_!r} has no ground term")
        return found[1]


def _binder_sort(presentation: RulePresentation) -> UserIndexSort | None:
    """The sort whose terms bind variables, if a deduction has one.

    Parameters
    ----------
    presentation : RulePresentation
        The deduction's rules.

    Returns
    -------
    UserIndexSort or None
        The sort of its rule variables that has binding fields, or ``None``
        when no term binds.

    Raises
    ------
    ValueError
        If two sorts with binders occur, which a deduction, holding every
        term in one sort, does not have.
    """
    found = {
        binder.sort
        for rule in presentation.rules
        for binder in rule.telescope
        if isinstance(binder, IndexBinder)
        and isinstance(binder.sort, UserIndexSort)
        and binder.sort.binding_fields
    }
    if len(found) > 1:
        raise ValueError("a deduction's terms bind variables in two sorts")
    return next(iter(found), None)


def _least_terms(
    terms: DeductionTerms, binders: Binders
) -> dict[TypeExpr, tuple[int, Ground]]:
    """The least closed term of every type that has one, with its size.

    A metavariable is left at the least closed term of its sort when a
    proof is rebuilt: a closed term has no free variable, so it satisfies
    every scope, and it is the same term under any number of binders.
    The least term in each scope that a term's binders reach is found
    alongside, since a binder's body may be a bound variable; a scope
    matters by which spaces have a variable bound.

    Parameters
    ----------
    terms : DeductionTerms
        The types of the deduction's labels.
    binders : Binders
        Where its terms bind variables.

    Returns
    -------
    dict of TypeExpr to tuple of int and Ground
        Each type's least closed term and its number of constructors.
        ``Int`` has ``0`` and ``String`` the empty string.
    """
    spaces = range(len(binders.root))
    everything = frozenset(spaces)
    least: dict[tuple[TypeExpr, frozenset[int]], tuple[int, Ground]] = {}

    def in_scope(type_: TypeExpr, seen: frozenset[int]) -> tuple[int, Ground] | None:
        """The least known term of a type in a scope.

        Parameters
        ----------
        type_ : TypeExpr
            The type.
        seen : frozenset of int
            The spaces with a variable bound.

        Returns
        -------
        tuple of int and Ground, or None
            Its size and the term, if one is known.
        """
        if type_ == INT:
            return 0, 0
        if type_ == STRING:
            return 0, text_ground("")
        return least.get((type_, seen))

    contexts = [frozenset()]
    for seen in contexts:
        for scopes in binders.scopes.values():
            for scope in scopes:
                wider = seen | {space for space in everything if scope[space]}
                if wider not in contexts:
                    contexts.append(wider)
    changed = True
    while changed:
        changed = False
        for label, type_ in terms.types.items():
            fields = terms.fields(label)
            scopes = binders.scopes.get(label, (binders.root,) * len(fields))
            space = binders.variables.get(label)
            for seen in contexts:
                if space is not None:
                    found = (2, (label, 0)) if space in seen else None
                else:
                    parts = [
                        in_scope(field, seen | {s for s in everything if scope[s]})
                        for field, scope in zip(fields, scopes, strict=True)
                    ]
                    known = [part for part in parts if part is not None]
                    found = (
                        (
                            1 + sum(size for size, _ in known),
                            (label, *(term for _, term in known)) if fields else label,
                        )
                        if len(known) == len(parts)
                        else None
                    )
                current = least.get((type_, seen))
                if found is not None and (current is None or found[0] < current[0]):
                    least[(type_, seen)] = found
                    changed = True
    closed = frozenset[int]()
    return {
        INT: (0, 0),
        STRING: (0, text_ground("")),
        **{type_: found for (type_, seen), found in least.items() if seen == closed},
    }


def _structural_types(
    presentation: RulePresentation, terms: DeductionTerms
) -> frozenset[TypeExpr]:
    """The types whose terms a structural law may rewrite in part.

    A type is structural when it is the type of some position of an
    operation's template (its root, a constructor in it, or a hole), or
    when a type reachable from it through constructor fields is.

    Parameters
    ----------
    presentation : RulePresentation
        The presentation, with its laws.
    terms : DeductionTerms
        The types of its labels.

    Returns
    -------
    frozenset of TypeExpr
        The structural types; empty without laws.
    """
    if not presentation.laws:
        return frozenset()
    touched: set[TypeExpr] = set()

    def visit(term: IndexTerm, type_: TypeExpr) -> None:
        """Record the type of every position of a template.

        Parameters
        ----------
        term : IndexTerm
            A template subterm.
        type_ : TypeExpr
            The type of its position.
        """
        touched.add(type_)
        if isinstance(term, IndexConstructor):
            for argument, field in zip(
                term.arguments, terms.fields(term.name), strict=True
            ):
                visit(argument, field)

    for operation in presentation.laws.operations:
        template = operation.template
        label = (
            template.name
            if isinstance(template, IndexConstructor)
            else str(template.value)
            if isinstance(template, IndexLiteral)
            else None
        )
        if label is None:
            continue
        visit(template, terms.types[label])
    structural = set(touched)
    changed = True
    while changed:
        changed = False
        for label, type_ in terms.types.items():
            if type_ in structural:
                continue
            if any(field in structural for field in terms.fields(label)):
                structural.add(type_)
                changed = True
    return frozenset(structural)


def schematic_refusal(sorts: SchematicSorts) -> Phrase | None:
    """Why a deduction's schematic variables are outside what search decides.

    Parameters
    ----------
    sorts : SchematicSorts
        The deduction's sorts, with its presentation.

    Returns
    -------
    Phrase or None
        The first refusal: a schematic variable whose sort has no ground
        term, so the rule stands for no instance; or, under structural
        laws, one whose sort the laws rewrite or contain, for which
        unification modulo the laws does not reduce to syntactic
        unification. ``None`` when every schematic variable is admitted.
    """
    presentation = sorts.presentation
    for rule in presentation.rules:
        types = sorts.variables(rule)
        for name in schematic_variables(rule):
            type_ = types[name]
            if type_ not in sorts.least:
                return phrase(
                    f"rule {rule.name!r} concludes with {name!r}, which no premise "
                    "binds, at ",
                    mention_static(type_),
                    ", which has no closed term; "
                    "a schematic variable stands for every term of its sort in "
                    "its scope, and a closed term is in every scope",
                )
            if type_ in sorts.structural:
                views = ", ".join(map(repr, presentation.laws.views))
                return phrase(
                    f"rule {rule.name!r} concludes with {name!r}, which no premise "
                    "binds, at ",
                    mention_static(type_),
                    ", which the structural laws "
                    f"of {views} rewrite or contain; a schematic variable needs a "
                    "sort the laws leave untouched, so that unification modulo "
                    "the laws reduces to syntactic unification against the "
                    "members of a class",
                )
    return None


class Entry:
    """An admitted item with metavariables and how it was found.

    Parameters
    ----------
    index : int
        Its position in admission order.
    item : Item
        The item, its metavariables numbered from zero in first-occurrence
        order (and, under laws, its arguments canonical).
    sorts : tuple of TypeExpr
        The sort of each of its metavariables.
    scopes : tuple of MetaScopes
        The scope of each of its metavariables, ``None`` for none.
    source : Inference or Ground
        The rule instance that concluded it, or the caller's evidence for
        an input item.
    """

    __slots__ = ("index", "item", "scopes", "sorts", "source")

    def __init__(
        self,
        index: int,
        item: Item,
        sorts: tuple[TypeExpr, ...],
        scopes: tuple[MetaScopes, ...],
        source: Inference | InputSource,
    ) -> None:
        self.index = index
        self.item = item
        self.sorts = sorts
        self.scopes = scopes
        self.source = source


class InputSource:
    """The evidence of an input item, opaque to the search.

    Parameters
    ----------
    evidence : tuple of str and tuple of int
        The caller's occurrence identity.
    """

    __slots__ = ("evidence",)

    def __init__(self, evidence: tuple[str, tuple[int, ...]]) -> None:
        self.evidence = evidence


class Inference:
    """A rule instance under a most general unifier.

    Its metavariables are numbered in one space: the rule's variables and
    the premises' metavariables, each premise's shifted by its offset.

    Parameters
    ----------
    rule : Rule
        The rule.
    premises : tuple of Entry
        The admitted items it used.
    offsets : tuple of int
        The number added to each premise's metavariables.
    variables : Mapping of str to int
        The metavariable that stands for each rule variable.
    unifier : Unifier
        The most general unifier.
    sorts : Mapping of int to TypeExpr
        The sort of every metavariable of the inference.
    local : Mapping of int to int
        For each metavariable of the stored conclusion, its number in the
        concluded entry.
    """

    __slots__ = (
        "local",
        "offsets",
        "premises",
        "rule",
        "sorts",
        "unifier",
        "variables",
    )

    def __init__(
        self,
        rule: Rule,
        premises: tuple[Entry, ...],
        offsets: tuple[int, ...],
        variables: Mapping[str, int],
        unifier: Unifier,
        sorts: Mapping[int, TypeExpr],
        local: Mapping[int, int],
    ) -> None:
        self.rule = rule
        self.premises = premises
        self.offsets = offsets
        self.variables = variables
        self.unifier = unifier
        self.sorts = sorts
        self.local = local


class SchematicSearch:
    """Close a set of ground input items under schematic rules.

    Parameters
    ----------
    presentation : RulePresentation
        The deduction's checked rules.
    sorts : SchematicSorts
        The sorts of its positions.
    quotient : StructuralQuotient or None
        Its structural laws, if any.
    charge : Callable[[], None]
        Charge one unit of work; raises to cut the search off.
    order : SearchOrder
        Which open item to take next.
    """

    def __init__(
        self,
        presentation: RulePresentation,
        sorts: SchematicSorts,
        quotient: StructuralQuotient | None,
        charge: Callable[[], None],
        order: SearchOrder,
    ) -> None:
        self.presentation = presentation
        self.sorts = sorts
        self.quotient = quotient
        self.charge = charge
        self.order: SearchOrder = order
        self.admitted: list[Entry] = []
        self.by_family: dict[FamilyId, list[Entry]] = {}
        self.keys: set[tuple[Item, tuple[MetaScopes, ...]]] = set()
        self.agenda: deque[Entry] = deque()
        self.fresh = 0
        self.binders = sorts.binders
        self.levels: dict[int, BinderDepths] = {}
        self.restricted: str | None = None

    def unifier(self) -> Unifier:
        """An empty unifier over the search's metavariables.

        Returns
        -------
        Unifier
            A unifier with no binding, sharing the levels of the search.
        """
        return Unifier(self.binders, self.levels, self.allocate, self.give_up_binding)

    def give_up_binding(self) -> None:
        """Record that a unifier may have been missed (`Unifier.prune`)."""
        self.restricted = (
            "two terms may be equal through a variable bound around one of "
            "them and one bound inside it, which the search does not derive"
        )

    # -- the closure -------------------------------------------------------

    def discoveries(
        self, inputs: Iterable[tuple[Item, tuple[str, tuple[int, ...]]]]
    ) -> Iterator[Entry]:
        """Admit items in the order of the search, yielding each once.

        Parameters
        ----------
        inputs : Iterable of tuple of Item and evidence
            The ground input items, canonical under the laws, with the
            caller's evidence for each.

        Yields
        ------
        Entry
            Each admitted item, after the items it was concluded from.
        """
        for item, evidence in inputs:
            self.offer(item, (), (), InputSource(evidence))
        for rule in self.presentation.rules:
            if not rule.premises:
                for inference, conclusion in self.instances(rule, -1, None):
                    self.offer_conclusion(inference, conclusion)
        by_premise = self.presentation.rules_by_premise
        while self.agenda:
            self.charge()
            entry = take_open(self.agenda, self.order)
            entry.index = len(self.admitted)
            self.admitted.append(entry)
            self.by_family.setdefault(entry.item.family, []).append(entry)
            yield entry
            for rule, position in by_premise.get(entry.item.family, ()):
                self.charge()
                for inference, conclusion in self.instances(rule, position, entry):
                    self.offer_conclusion(inference, conclusion)

    def offer(
        self,
        item: Item,
        sorts: tuple[TypeExpr, ...],
        scopes: tuple[MetaScopes, ...],
        source: Inference | InputSource,
    ) -> bool:
        """Queue an item unless a variant of it was seen.

        Two items are variants when they are equal up to a renaming of
        metavariables that keeps each metavariable's scope.

        Parameters
        ----------
        item : Item
            The item in its stored form.
        sorts : tuple of TypeExpr
            Its metavariables' sorts.
        scopes : tuple of MetaScopes
            Its metavariables' scopes.
        source : Inference or InputSource
            How it was found.

        Returns
        -------
        bool
            Whether it was new.
        """
        key = (item, scopes)
        if key in self.keys:
            return False
        self.keys.add(key)
        self.agenda.append(Entry(-1, item, sorts, scopes, source))
        return True

    def offer_conclusion(self, inference: Inference, conclusion: Item) -> None:
        """Store a rule's conclusion in its variant form and queue it.

        Parameters
        ----------
        inference : Inference
            The rule instance, whose `local` map this fills.
        conclusion : Item
            The conclusion under the unifier, in the inference's numbering.
        """
        self.charge()
        stored, order = self.stored(conclusion)
        local = {number: position for position, number in enumerate(order)}
        sorts = tuple(inference.sorts[number] for number in order)
        scopes = tuple(
            tuple(sorted(inference.unifier.scopes.get(number, {}).items()))
            for number in order
        )
        self.offer(
            stored,
            sorts,
            scopes,
            Inference(
                inference.rule,
                inference.premises,
                inference.offsets,
                inference.variables,
                inference.unifier,
                inference.sorts,
                local,
            ),
        )

    def stored(self, item: Item) -> tuple[Item, tuple[int, ...]]:
        """The variant form of an item and the metavariables it renumbers.

        Parameters
        ----------
        item : Item
            An item with metavariables.

        Returns
        -------
        tuple of Item and tuple of int
            The item with its metavariables numbered from zero in
            first-occurrence order, its arguments canonical under the laws,
            and the original metavariable that each new number stands for.
        """
        arguments = item.arguments
        if self.quotient is not None:
            root = self.quotient.canonical((ITEM_ROOT, *arguments))
            assert isinstance(root, tuple)
            arguments = cast(tuple[Ground, ...], root[1:])
        order = tuple(dict.fromkeys(metavariables(("", *arguments))))
        position = {number: index for index, number in enumerate(order)}
        renamed = tuple(
            rename(argument, position.__getitem__) for argument in arguments
        )
        return Item(family=item.family, arguments=renamed), order

    # -- rule instances ----------------------------------------------------

    def allocate(self, count: int) -> int:
        """Reserve fresh metavariable numbers.

        Parameters
        ----------
        count : int
            How many.

        Returns
        -------
        int
            The first; the reserved numbers are consecutive.
        """
        first = self.fresh
        self.fresh += count
        return first

    def instances(
        self, rule: Rule, trigger: int, item: Entry | None
    ) -> Iterator[tuple[Inference, Item]]:
        """The instances of a rule that an admitted item completes.

        The item fills premise ``trigger``; premises before it range over
        items admitted strictly before it and premises after it over items
        admitted up to it, so each combination is found once.

        Parameters
        ----------
        rule : Rule
            The rule.
        trigger : int
            The premise the item fills, or ``-1`` for a rule without
            premises.
        item : Entry or None
            The item, or ``None`` for a rule without premises.

        Yields
        ------
        tuple of Inference and Item
            Each instance and its conclusion under the unifier.
        """
        types = self.sorts.variables(rule)
        names = tuple(types)
        base = self.allocate(len(names))
        variables = {name: base + index for index, name in enumerate(names)}
        sorts: dict[int, TypeExpr] = {variables[name]: types[name] for name in names}
        for name, level in _body_levels(rule, self.binders).items():
            self.levels[variables[name]] = level

        def candidates(position: int) -> Sequence[Entry]:
            """The admitted items premise ``position`` may take.

            Parameters
            ----------
            position : int
                The premise.

            Returns
            -------
            Sequence of Entry
                The trigger alone at the trigger's position; otherwise the
                admitted items of the premise's form, admitted strictly
                before the trigger for an earlier premise.
            """
            if position == trigger:
                assert item is not None
                return (item,)
            family = rule.premises[position].judgment.family
            found = self.by_family.get(family, [])
            if item is None:
                return found
            limit = item.index if position < trigger else item.index + 1
            return [entry for entry in found if entry.index < limit]

        def extend(
            position: int,
            unifier: Unifier,
            chosen: tuple[Entry, ...],
            offsets: tuple[int, ...],
            arithmetic: tuple[tuple[int, IndexTerm], ...],
        ) -> Iterator[tuple[Inference, Item]]:
            """Unify the remaining premises, one admitted item at a time.

            Parameters
            ----------
            position : int
                The next premise.
            unifier : Unifier
                The unifier so far.
            chosen : tuple of Entry
                The items of the premises before it.
            offsets : tuple of int
                Their metavariable offsets.
            arithmetic : tuple of tuple of int and IndexTerm
                The sums and products of those premises, each with the
                metavariable that stood for it during unification.

            Yields
            ------
            tuple of Inference and Item
                Each completed instance and its conclusion.
            """
            if position == len(rule.premises):
                completed = self.complete(rule, variables, unifier, arithmetic)
                if completed is None:
                    return
                inference_sorts = dict(sorts)
                for number, term in arithmetic:
                    if not isinstance(term, IndexInstantiation):
                        inference_sorts[number] = INT
                for entry, offset in zip(chosen, offsets, strict=True):
                    for number, sort in enumerate(entry.sorts):
                        inference_sorts[offset + number] = sort
                for number, pruned in completed[0].pruned.items():
                    if pruned in inference_sorts:
                        inference_sorts[number] = inference_sorts[pruned]
                yield (
                    Inference(
                        rule,
                        chosen,
                        offsets,
                        variables,
                        completed[0],
                        inference_sorts,
                        {},
                    ),
                    completed[1],
                )
                return
            pattern = rule.premises[position].judgment
            for entry in candidates(position):
                self.charge()
                offset = self.allocate(len(entry.sorts))
                renamed = tuple(
                    rename(argument, lambda number: number + offset)
                    for argument in entry.item.arguments
                )
                placed: list[tuple[int, IndexTerm]] = []
                left = tuple(
                    self.open(term, variables, placed) for term in pattern.arguments
                )
                start = unifier
                if any(entry.scopes):
                    start = unifier.copy()
                    for number, scope in enumerate(entry.scopes):
                        if scope:
                            start.scopes[offset + number] = dict(scope)
                for extended in self.unify_arguments(
                    pattern.family, left, renamed, start
                ):
                    yield from extend(
                        position + 1,
                        extended,
                        (*chosen, entry),
                        (*offsets, offset),
                        (*arithmetic, *placed),
                    )

        yield from extend(0, self.unifier(), (), (), ())

    def complete(
        self,
        rule: Rule,
        variables: Mapping[str, int],
        unifier: Unifier,
        arithmetic: Sequence[tuple[int, IndexTerm]],
    ) -> tuple[Unifier, Item] | None:
        """Solve a rule's arithmetic, check its guard and build its conclusion.

        Parameters
        ----------
        rule : Rule
            The rule.
        variables : Mapping of str to int
            The metavariable of each rule variable.
        unifier : Unifier
            The unifier of its premises.
        arithmetic : Sequence of tuple of int and IndexTerm
            Each sum, product or instantiation of the premises with the
            metavariable that stood for it.

        Returns
        -------
        tuple of Unifier and Item, or None
            The unifier and the conclusion, or ``None`` when a pattern, an
            arithmetic constraint, a view, a scope or the guard fails.

        Raises
        ------
        ValueError
            If the guard reads a variable that is not ground, or a scope's
            bound is not a number, which the static analysis excludes.
        """
        unifier = unifier.copy()
        patterns = [
            (number, term)
            for number, term in arithmetic
            if isinstance(term, IndexInstantiation) and names_bound_variables(term)
        ]
        abstractions = [
            (number, term)
            for number, term in arithmetic
            if isinstance(term, IndexInstantiation)
            and not names_bound_variables(term)
            and abstraction_indices(term) is not None
        ]
        computed = [
            (number, term)
            for number, term in arithmetic
            if isinstance(term, IndexInstantiation)
            and abstraction_indices(term) is None
        ]
        for number, term in patterns:
            if not self.abstract(number, term, variables, unifier):
                return None
        for number, term in arithmetic:
            if isinstance(term, IndexInstantiation):
                continue
            if not self.solve(term, metavariable(number), variables, unifier):
                return None
        for number, term in abstractions:
            if not self.generalize(rule, number, term, variables, unifier):
                return None
        for number, term in computed:
            value = self.instantiate(term, variables, unifier, term.depth)
            if not unifier.unify(metavariable(number), value, term.depth):
                return None
        if not self.views(rule, variables, unifier):
            return None
        for scope in rule.scopes:
            bound = unifier.resolve(metavariable(variables[scope.bound]))
            if not isinstance(bound, int):
                raise ValueError(
                    f"the scope of {scope.variable!r} in {rule.name!r} is bounded "
                    "by a term a schematic rule left open"
                )
            if not unifier.scope(variables[scope.variable], scope.space, bound):
                return None
        if rule.side_condition is not None:
            binding = self.ground_binding(
                rule.side_condition.arguments, variables, unifier
            )
            if binding is None:
                raise ValueError(
                    f"the guard of {rule.name!r} reads a term a schematic rule left open"
                )
            if not guard_holds(self.presentation, rule, binding):
                return None
        arguments = tuple(
            self.instantiate(term, variables, unifier)
            for term in rule.conclusion.arguments
        )
        return unifier, Item(family=rule.conclusion.family, arguments=arguments)

    def views(self, rule: Rule, variables: Mapping[str, int], unifier: Unifier) -> bool:
        """Match a rule's views on the ground terms its premises matched.

        Parameters
        ----------
        rule : Rule
            The rule.
        variables : Mapping of str to int
            The metavariable of each rule variable.
        unifier : Unifier
            The unifier, extended in place by what each pattern binds.

        Returns
        -------
        bool
            Whether every image matches its pattern.

        Raises
        ------
        ValueError
            If a view reads a term with a metavariable, which the static
            analysis excludes.
        """
        for view in rule.views:
            read = self.ground_binding(view.arguments, variables, unifier)
            if read is None:
                raise ValueError(
                    f"a view of {rule.name!r} reads a term a schematic rule left open"
                )
            image = self.presentation.view_images(
                view, tuple(read[name] for name in view.arguments)
            )
            matched: Binding = {}
            for variable in _variables(view.pattern):
                matched.update(
                    self.ground_binding((variable.name,), variables, unifier) or {}
                )
            if not match_image(view.pattern, image, matched):
                return False
            if not all(
                unifier.unify(metavariable(variables[name]), value)
                for name, value in matched.items()
            ):
                return False
        return True

    def solve(
        self,
        term: IndexTerm,
        position: Ground,
        variables: Mapping[str, int],
        unifier: Unifier,
    ) -> bool:
        """Solve the arithmetic of a premise position against its value.

        Parameters
        ----------
        term : IndexTerm
            A sum or a product of naturals.
        position : Ground
            The metavariable that stood for it during unification.
        variables : Mapping of str to int
            The metavariable of each rule variable.
        unifier : Unifier
            The unifier, extended in place.

        Returns
        -------
        bool
            Whether the value satisfies the term.

        Raises
        ------
        ValueError
            If the value is not a number, which the static analysis of
            schematic rules excludes.
        """
        value = unifier.resolve(position)
        if not isinstance(value, int):
            raise ValueError("an index sum met a term a schematic rule left open")
        binding: Binding = {}
        for name in _sum_variables(term):
            bound = unifier.resolve(metavariable(variables[name]))
            if isinstance(bound, int):
                binding[name] = bound
        if not match_index(term, value, binding, premise=True):
            return False
        return all(
            unifier.unify(metavariable(variables[name]), binding[name])
            for name in _sum_variables(term)
        )

    def ground_binding(
        self,
        names: Sequence[str],
        variables: Mapping[str, int],
        unifier: Unifier,
    ) -> Binding | None:
        """The ground values of some rule variables.

        Parameters
        ----------
        names : Sequence of str
            The variables, which may include value fields the rule does
            not bind.
        variables : Mapping of str to int
            The metavariable of each rule variable.
        unifier : Unifier
            The unifier.

        Returns
        -------
        Binding or None
            The values, or ``None`` when one is not ground.
        """
        binding: Binding = {}
        for name in names:
            if name not in variables:
                continue
            value = unifier.resolve(metavariable(variables[name]))
            if not is_ground(value):
                return None
            binding[name] = value
        return binding

    def abstract(
        self,
        number: int,
        term: IndexInstantiation,
        variables: Mapping[str, int],
        unifier: Unifier,
    ) -> bool:
        """Bind the variable of a premise pattern ``A[x_1, ..., x_k]``.

        Parameters
        ----------
        number : int
            The metavariable that stood for the pattern's position while
            the premises were unified, whose level is the position's depth.
        term : IndexInstantiation
            The pattern, a variable instantiated at distinct variables
            bound around it.
        variables : Mapping of str to int
            The metavariable of each rule variable.
        unifier : Unifier
            The unifier, extended in place.

        Returns
        -------
        bool
            Whether the term at the position mentions no other variable
            bound around it and its body unifies with the variable's value.
        """
        parameters = miller_parameters(term)
        assert parameters is not None and isinstance(term.body, IndexVariable)
        value = unifier.resolve(metavariable(number), term.depth)
        body = _ground_binding.abstract(
            value, parameters, term.parameters, term.depth, term.sort
        )
        if body is None:
            return False
        return unifier.unify(
            metavariable(variables[term.body.name]), body, parameter_scope(term)
        )

    def generalize(
        self,
        rule: Rule,
        number: int,
        term: IndexInstantiation,
        variables: Mapping[str, int],
        unifier: Unifier,
    ) -> bool:
        """Match a premise abstraction at a variable free in the item.

        The abstraction ``A[v(t_1), ..., v(t_n)]`` holds when the term at
        its position is ``A`` instantiated at the variables and ``A`` has
        no free occurrence of them (`quivers.qiec.rules.match_index`). A
        metavariable stands for every term of its sort in its scope, so
        the abstraction of a term with metavariables is exact only when
        none of them may be one of the variables: each has a scope at or
        below the least of them. When the body is bound, the position is
        unified with its instance and the body's own terms are checked;
        otherwise the body is the abstraction of the position's term. A
        metavariable that may be one of the variables has its scope
        lowered to the least of them, so the rule derives only the
        instances that avoid them, and the search records that its closure
        is incomplete (`restricted`), so that no refutation is drawn from
        it.

        Parameters
        ----------
        rule : Rule
            The rule, for the record of an incomplete closure.
        number : int
            The metavariable that stood for the position.
        term : IndexInstantiation
            The abstraction, with a parameter free in the item.
        variables : Mapping of str to int
            The metavariable of each rule variable.
        unifier : Unifier
            The unifier, extended in place.

        Returns
        -------
        bool
            Whether the abstraction holds.

        Raises
        ------
        ValueError
            If an index reads a term a schematic rule left open, which no
            rule variable of a number sort can be.
        """
        assert isinstance(term.body, IndexVariable)
        indices = abstraction_indices(term)
        assert indices is not None
        numbers: list[int] = []
        for index in indices:
            value = self.instantiate(index, variables, unifier)
            if not isinstance(value, int):
                raise ValueError(
                    "an abstraction's index met a term a schematic rule left open"
                )
            numbers.append(value)
        spaces = _ground_binding.variable_spaces(term.sort, term.parameters)
        named = tuple(zip(spaces, numbers, strict=True))
        if any(number < 0 for number in numbers) or len(set(named)) != len(named):
            return False
        inner = parameter_scope(term)
        free = {
            (space, index - term.depth[space])
            for space, index in named
            if index >= term.depth[space]
        }
        body_meta = metavariable(variables[term.body.name])
        body = unifier.resolve(body_meta, inner)
        bound = bool(free) and meta_number(body) is None
        checked = body if bound else unifier.resolve(metavariable(number), term.depth)
        if free:
            confined = self.confine(checked, free, unifier)
            if confined is not True:
                self.restricted = (
                    f"rule {rule.name!r} abstracts {render_static(term)} out of a "
                    "term whose metavariables may stand for one of its variables, "
                    "so the search derived only the instances that avoid them"
                )
                if confined is None:
                    return False
        if bound:
            if {(space, inner[space] + index) for space, index in free} & (
                self.binders.free(body)
            ):
                return False
            value = self.instantiate(term, variables, unifier, term.depth)
            return unifier.unify(metavariable(number), value, term.depth)
        assert self.binders.sort is not None
        value = unifier.resolve(metavariable(number), term.depth)
        abstracted = _ground_binding.abstract(
            value, numbers, term.parameters, term.depth, self.binders.sort
        )
        if abstracted is None:
            return False
        return unifier.unify(body_meta, abstracted, inner)

    def confine(
        self, term: Ground, avoided: set[tuple[int, int]], unifier: Unifier
    ) -> bool | None:
        """Keep the metavariables of a resolved term off the abstracted variables.

        Parameters
        ----------
        term : Ground
            A resolved term.
        avoided : set of tuple of int and int
            The space and index of each abstracted variable, counted
            outside the item.
        unifier : Unifier
            The unifier, whose scopes are lowered in place.

        Returns
        -------
        bool or None
            ``True`` when every metavariable of the term is a term of the
            item whose scope in each space is already at or below the least
            of them there, so it stands for no abstracted variable;
            ``False`` when some scope was lowered to it, which drops the
            instances in which the metavariable is one of them or a later
            variable; ``None`` when
            a metavariable is the body of a scope, whose free variables no
            scope bounds.
        """
        least: dict[int, int] = {}
        for space, index in avoided:
            least[space] = min(index, least.get(space, index))
        exact = True
        for inner in set(metavariables(term)):
            if any(unifier.level(inner)):
                return None
            for space, index in least.items():
                scope = unifier.scopes.get(inner, {}).get(space)
                if scope is None or scope > index:
                    exact = False
                    unifier.scope(inner, space, index)
        return exact

    def instantiate(
        self,
        term: IndexTerm,
        variables: Mapping[str, int],
        unifier: Unifier,
        depth: BinderDepths | None = None,
    ) -> Ground:
        """A conclusion term under the unifier.

        Parameters
        ----------
        term : IndexTerm
            The term.
        variables : Mapping of str to int
            The metavariable of each rule variable.
        unifier : Unifier
            The unifier.
        depth : BinderDepths or None
            The variables bound around the term's position, under which a
            bare variable's value is moved from its level; none when
            omitted.

        Returns
        -------
        Ground
            The term with each variable replaced by its value, a sum
            evaluated.

        Raises
        ------
        ValueError
            If the body of an instantiation is not a rule variable.
        """
        if depth is None:
            depth = self.binders.root
        if isinstance(term, IndexVariable):
            return unifier.resolve(metavariable(variables[term.name]), depth)
        if isinstance(term, IndexLiteral):
            return ground_literal(term)
        if isinstance(term, IndexInstantiation):
            if not isinstance(term.body, IndexVariable):
                raise ValueError("an instantiation's body is a rule variable")
            body = unifier.resolve(
                metavariable(variables[term.body.name]), parameter_scope(term)
            )
            values = tuple(
                self.instantiate(value, variables, unifier, depth)
                for value in term.values
            )
            return _ground_binding.instantiate(
                body, values, term.parameters, term.depth, term.sort
            )
        if isinstance(term, IndexConstructor):
            return (
                term.name,
                *(
                    self.instantiate(
                        part,
                        variables,
                        unifier,
                        self.binders.inside(term.name, index, depth),
                    )
                    for index, part in enumerate(term.arguments)
                ),
            )
        binding: Binding = {}
        for name in _sum_variables(term):
            value = unifier.resolve(metavariable(variables[name]))
            if not isinstance(value, int):
                raise ValueError("an index sum met a term a schematic rule left open")
            binding[name] = value
        return evaluate_index(term, binding)

    # -- unification -------------------------------------------------------

    def open(
        self,
        term: IndexTerm,
        variables: Mapping[str, int],
        arithmetic: list[tuple[int, IndexTerm]],
    ) -> Ground:
        """A premise pattern as a term with the rule's metavariables.

        Parameters
        ----------
        term : IndexTerm
            The pattern.
        variables : Mapping of str to int
            The metavariable of each rule variable.
        arithmetic : list of tuple of int and IndexTerm
            Extended with each sum or product of naturals and each
            instantiation ``A[t_1, ..., t_k]``, which becomes a fresh
            metavariable here, of the level of its position's depth, and is
            solved once every premise is unified (`complete`).

        Returns
        -------
        Ground
            The pattern with each variable a metavariable.
        """
        if isinstance(term, IndexVariable):
            return metavariable(variables[term.name])
        if isinstance(term, IndexLiteral):
            return ground_literal(term)
        if isinstance(term, IndexConstructor):
            return (
                term.name,
                *(self.open(part, variables, arithmetic) for part in term.arguments),
            )
        number = self.allocate(1)
        if isinstance(term, IndexInstantiation):
            self.levels[number] = term.depth
        arithmetic.append((number, term))
        return metavariable(number)

    def unify_arguments(
        self,
        family: FamilyId,
        left: tuple[Ground, ...],
        right: tuple[Ground, ...],
        unifier: Unifier,
    ) -> Iterator[Unifier]:
        """The most general unifiers of two argument lists of one form.

        Parameters
        ----------
        family : FamilyId
            The judgment form.
        left : tuple of Ground
            Arguments with metavariables, matched against the class of
            ``right`` under the laws.
        right : tuple of Ground
            Arguments with metavariables.
        unifier : Unifier
            The unifier so far.

        Yields
        ------
        Unifier
            Each extension.
        """
        if self.quotient is None:
            extended = unifier.copy()
            if extended.unify((ITEM_ROOT, *left), (ITEM_ROOT, *right)):
                yield extended
            return
        yield from self.unify_modulo(
            (ITEM_ROOT, *left),
            (ITEM_ROOT, *right),
            self.sorts.arguments(family),
            unifier,
        )

    def unify_modulo(
        self,
        left: Ground,
        right: Ground,
        types: tuple[TypeExpr, ...],
        unifier: Unifier,
    ) -> Iterator[Unifier]:
        """The unifiers of two item roots modulo the structural laws.

        Parameters
        ----------
        left : Ground
            ``(ITEM_ROOT, *arguments)`` with metavariables.
        right : Ground
            Likewise.
        types : tuple of TypeExpr
            The arguments' types.
        unifier : Unifier
            The unifier so far.

        Yields
        ------
        Unifier
            One extension per distinct match of ``left``'s structural part
            against the class of ``right`` whose other parts unify.
        """
        quotient = self.quotient
        assert quotient is not None
        resolved = unifier.resolve(left)
        assert isinstance(resolved, tuple)
        constraints: list[tuple[str, Ground, BinderDepths]] = []
        skeleton: TermPattern = (
            ITEM_ROOT,
            *(
                self.skeleton(part, type_, constraints, self.binders.root)
                for part, type_ in zip(resolved[1:], types, strict=True)
            ),
        )
        target = unifier.resolve(right)
        for match in quotient.members(skeleton, cast(Term, target)):
            self.charge()
            values = dict(match.bindings)
            extended = unifier.copy()
            if all(
                extended.unify(term, cast(Ground, values[hole]), depth)
                for hole, term, depth in constraints
            ):
                yield extended

    def skeleton(
        self,
        term: Ground,
        type_: TypeExpr,
        constraints: list[tuple[str, Ground, BinderDepths]],
        depth: BinderDepths,
    ) -> TermPattern:
        """The part of a term the laws may rewrite, with holes elsewhere.

        Parameters
        ----------
        term : Ground
            A resolved term.
        type_ : TypeExpr
            Its position's type.
        constraints : list of tuple of str, Ground and BinderDepths
            Extended with each hole, the subterm it replaced and the
            variables bound around it.
        depth : BinderDepths
            The variables bound around the term.

        Returns
        -------
        TermPattern
            The term with each metavariable and each subterm of a type the
            laws do not touch replaced by a fresh hole.
        """
        if type_ not in self.sorts.structural or meta_number(term) is not None:
            name = f"#{len(constraints)}"
            constraints.append((name, term, depth))
            return PatternHole(name=name)
        if not isinstance(term, tuple):
            return term
        label = term[0]
        assert isinstance(label, str)
        return (
            label,
            *(
                self.skeleton(
                    part, field, constraints, self.binders.inside(label, index, depth)
                )
                for index, (part, field) in enumerate(
                    zip(term[1:], self.sorts.fields(label), strict=True)
                )
            ),
        )

    # -- instances of admitted items --------------------------------------

    def instance(self, entry: Entry, goal: Item) -> tuple[Ground, ...] | None:
        """The values that make an admitted item the goal, if it has one.

        Parameters
        ----------
        entry : Entry
            The admitted item.
        goal : Item
            A ground item, canonical under the laws.

        Returns
        -------
        tuple of Ground or None
            A ground value per metavariable of the item, or ``None`` when
            the goal is no instance of it.
        """
        if entry.item.family != goal.family:
            return None
        start = self.unifier()
        for number, scope in enumerate(entry.scopes):
            if scope:
                start.scopes[number] = dict(scope)
        for unifier in self.unify_arguments(
            goal.family, entry.item.arguments, goal.arguments, start
        ):
            return tuple(
                self.ground(unifier.resolve(metavariable(number)), sort)
                for number, sort in enumerate(entry.sorts)
            )
        return None

    def ground(self, term: Ground, sort: TypeExpr) -> Ground:
        """A term with every metavariable left at the least term of its sort.

        Parameters
        ----------
        term : Ground
            A resolved term.
        sort : TypeExpr
            The sort of the term, used when it is itself a metavariable.

        Returns
        -------
        Ground
            A ground term.
        """
        if meta_number(term) is not None:
            return self.sorts.least_term(sort)
        if not isinstance(term, tuple) or ground_text(term) is not None:
            return term
        label = term[0]
        assert isinstance(label, str)
        return (
            label,
            *(
                self.ground(part, field)
                for part, field in zip(term[1:], self.sorts.fields(label), strict=True)
            ),
        )

    # -- ground proofs ------------------------------------------------------

    def evidence(
        self, entry: Entry, values: tuple[Ground, ...]
    ) -> tuple[Item, dict[Item, BooleanInference | tuple[str, tuple[int, ...]]]]:
        """A ground proof of an instance of an admitted item.

        Parameters
        ----------
        entry : Entry
            The admitted item.
        values : tuple of Ground
            A ground value per metavariable of it.

        Returns
        -------
        tuple of Item and dict
            The ground instance, canonical under the laws, and evidence for
            it and every item its proof uses: an input's evidence, or a
            ground rule instance whose premises are canonical items with
            evidence of their own. The evidence has no cycle.

        Raises
        ------
        ValueError
            If a rebuilt inference does not conclude the item it should,
            which would be a defect of the search.
        """
        evidence: dict[Item, BooleanInference | tuple[str, tuple[int, ...]]] = {}
        root = self.instance_item(entry, values)
        # A frame either proves an item from its entry or, once the items
        # its inference uses are proved, records that inference. An item
        # equal to one still being proved, but reached through an earlier
        # entry, is proved on its own; its evidence then stands for both,
        # so every recorded inference uses only items recorded before it.
        pending: list[
            tuple[Entry, tuple[Ground, ...], Item] | tuple[Item, BooleanInference]
        ] = [(entry, values, root)]
        while pending:
            frame = pending.pop()
            if len(frame) == 2:
                item, inference = frame
                evidence.setdefault(item, inference)
                continue
            current, ground, item = frame
            if item in evidence:
                continue
            source = current.source
            if isinstance(source, InputSource):
                evidence[item] = source.evidence
                continue
            inference, children = self.ground_inference(current, source, ground, item)
            pending.append((item, inference))
            pending.extend(reversed(children))
        return root, evidence

    def substitute(
        self, term: Ground, value_of: Callable[[int], Ground], depth: BinderDepths
    ) -> Ground:
        """Replace each metavariable of a term by a ground value.

        Parameters
        ----------
        term : Ground
            A resolved term.
        value_of : Callable[[int], Ground]
            The value of each metavariable, a term with no variable bound
            inside the item.
        depth : BinderDepths
            The variables bound around the term's position.

        Returns
        -------
        Ground
            The ground term, each value moved under the binders around its
            occurrence.
        """
        number = meta_number(term)
        if number is not None:
            return self.binders.shift(value_of(number), depth, self.binders.root)
        if not isinstance(term, tuple):
            return term
        counts = self.binders.under(term)
        return (
            term[0],
            *(
                self.substitute(
                    part,
                    value_of,
                    _ground_binding.extend(depth, counts[index]) if counts else depth,
                )
                for index, part in enumerate(term[1:])
            ),
        )

    def instance_item(self, entry: Entry, values: tuple[Ground, ...]) -> Item:
        """The canonical ground instance of an admitted item.

        Parameters
        ----------
        entry : Entry
            The item.
        values : tuple of Ground
            A ground value per metavariable.

        Returns
        -------
        Item
            The instance, canonical under the laws.
        """
        arguments = tuple(
            self.substitute(argument, values.__getitem__, self.binders.root)
            for argument in entry.item.arguments
        )
        if self.quotient is not None:
            root = self.quotient.canonical((ITEM_ROOT, *arguments))
            assert isinstance(root, tuple)
            arguments = cast(tuple[Ground, ...], root[1:])
        return Item(family=entry.item.family, arguments=arguments)

    def ground_inference(
        self,
        entry: Entry,
        source: Inference,
        values: tuple[Ground, ...],
        item: Item,
    ) -> tuple[BooleanInference, list[tuple[Entry, tuple[Ground, ...], Item]]]:
        """Instantiate the inference that concluded an item.

        Parameters
        ----------
        entry : Entry
            The concluded item.
        source : Inference
            Its inference.
        values : tuple of Ground
            A ground value per metavariable of the item.
        item : Item
            The ground instance those values give.

        Returns
        -------
        tuple of BooleanInference and list
            The ground rule instance, and each premise item with its
            values and ground instance, to prove in turn.

        Raises
        ------
        ValueError
            If the instance does not conclude ``item``.
        """
        unifier = source.unifier
        fixed: dict[int, Ground] = {
            number: values[position] for number, position in source.local.items()
        }

        def value_of(number: int) -> Ground:
            """The value of a metavariable the unifier leaves unbound.

            Parameters
            ----------
            number : int
                The metavariable.

            Returns
            -------
            Ground
                The value the item fixes, or the least closed term of its
                sort.
            """
            if number in fixed:
                return fixed[number]
            return self.sorts.least_term(source.sorts[number])

        def ground(term: Ground, depth: BinderDepths) -> Ground:
            """A term of the inference with every metavariable given a value.

            Parameters
            ----------
            term : Ground
                A term in the inference's numbering.
            depth : BinderDepths
                The variables bound around its position.

            Returns
            -------
            Ground
                The term under the unifier, its free metavariables at the
                values the item fixes or at the least closed terms of their
                sorts.
            """
            return self.substitute(unifier.resolve(term, depth), value_of, depth)

        binding: Binding = {}
        for name, number in source.variables.items():
            value = ground(metavariable(number), unifier.level(number))
            if self.quotient is not None:
                value = cast(Ground, self.quotient.canonical(cast(Term, value)))
            binding[name] = value
        children: list[tuple[Entry, tuple[Ground, ...], Item]] = []
        premises: list[Item] = []
        for premise, offset in zip(source.premises, source.offsets, strict=True):
            premise_values = tuple(
                ground(metavariable(offset + number), self.binders.root)
                for number in range(len(premise.sorts))
            )
            premise_item = self.instance_item(premise, premise_values)
            premises.append(premise_item)
            children.append((premise, premise_values, premise_item))
        concluded = Item(
            family=source.rule.conclusion.family,
            arguments=tuple(
                evaluate_index(term, binding)
                for term in source.rule.conclusion.arguments
            ),
        )
        if self.quotient is not None:
            root = self.quotient.canonical((ITEM_ROOT, *concluded.arguments))
            assert isinstance(root, tuple)
            concluded = Item(
                family=concluded.family,
                arguments=cast(tuple[Ground, ...], root[1:]),
            )
        if concluded != item:
            raise ValueError(
                f"the instance of {source.rule.name!r} rebuilt for {entry.index} "
                "concludes another item"
            )
        return (
            BooleanInference(
                rule=source.rule, binding=binding, premises=tuple(premises)
            ),
            children,
        )


def _body_levels(rule: Rule, binders: Binders) -> dict[str, BinderDepths]:
    """The level of each rule variable that holds a term with bound variables.

    A variable instantiated as ``A[t_1, ..., t_k]`` holds the body of a
    scope with ``k`` variables. A variable written bare under ``d``
    binders is the canonical form of ``A[x_1, ..., x_d]`` at the variables
    of the scopes around it (`quivers.qiec.types.instantiate_indices`), so
    it holds a body of ``d`` variables too.

    Parameters
    ----------
    rule : Rule
        The rule.
    binders : Binders
        Where its terms bind variables.

    Returns
    -------
    dict of str to BinderDepths
        Each variable whose level is not empty, with its level.

    Raises
    ------
    ValueError
        If a variable is given two levels, which the typing of a rule's
        instantiations excludes.
    """
    levels: dict[str, BinderDepths] = {}

    def demand(name: str, level: BinderDepths) -> None:
        """Record one occurrence's level.

        Parameters
        ----------
        name : str
            The variable.
        level : BinderDepths
            The level the occurrence gives it.

        Raises
        ------
        ValueError
            If another occurrence gave it another level.
        """
        known = levels.setdefault(name, level)
        if known != level:
            raise ValueError(
                f"rule {rule.name!r} holds {name!r} as a body of {sum(known)} and of "
                f"{sum(level)} variables"
            )

    pending: list[tuple[IndexTerm, BinderDepths]] = [
        (argument, binders.root)
        for judgment in (
            rule.conclusion,
            *(premise.judgment for premise in rule.premises),
        )
        for argument in judgment.arguments
    ]
    pending.extend((view.pattern, binders.root) for view in rule.views)
    while pending:
        term, depth = pending.pop()
        if isinstance(term, IndexVariable):
            if isinstance(term.sort, UserIndexSort):
                demand(term.name, depth)
        elif isinstance(term, IndexInstantiation):
            if isinstance(term.body, IndexVariable):
                demand(term.body.name, parameter_scope(term))
            pending.extend((value, depth) for value in term.values)
        elif isinstance(term, IndexConstructor):
            pending.extend(
                (part, binders.inside(term.name, index, depth))
                for index, part in enumerate(term.arguments)
            )
        elif isinstance(term, IndexSum):
            pending.extend((part, depth) for part in term.terms)
    return {name: level for name, level in levels.items() if any(level)}


def _sum_variables(term: IndexTerm) -> tuple[str, ...]:
    """The variables of an arithmetic term.

    Parameters
    ----------
    term : IndexTerm
        A sum, a product, or a part of one.

    Returns
    -------
    tuple of str
        Their names in order.
    """
    if isinstance(term, IndexVariable):
        return (term.name,)
    if isinstance(term, IndexSum):
        return tuple(name for part in term.terms for name in _sum_variables(part))
    if isinstance(term, IndexProduct):
        return tuple(part.name for part in term.factors)
    return ()


__all__ = [
    "META",
    "Entry",
    "SchematicSearch",
    "SchematicSorts",
    "Unifier",
    "is_ground",
    "schematic_refusal",
    "meta_number",
    "metavariable",
]
