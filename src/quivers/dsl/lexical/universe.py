"""The categories a deduction attests: the range of an infinite category set.

A category variable over a finite set takes each member of the set. Over
an infinite set it takes the members the grammar attests: the categories
the deduction's rules derive from the categories of its monomorphic
lexical entries, together with every part of one, up to a constructor
depth bound. The derivation is read on categories alone, with positions
and meanings ignored, so the attested categories include every category a
chart over any sentence can hold within the bound.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
import didactic.api as dx

from quivers.dsl.lexical.terms import Node, Term, depth, match, substitute, variables_of


SPAN_HEAD = "span"
"""The head of the items a lexicon yields: ``span(i, j, category[, meaning])``."""


class CategoryRule(dx.Model):
    """A rule read on categories: premise categories to a conclusion category.

    Parameters
    ----------
    name
        The rule.
    premises
        The category of each premise.
    conclusion
        The category of the conclusion.
    """

    name: str
    premises: tuple[Term, ...]
    conclusion: Term


def category_of(item: Term) -> Term | None:
    """The category of a span item, or None for another item.

    Parameters
    ----------
    item : Term
        An item pattern.

    Returns
    -------
    Term | None
        Its category slot.
    """
    if (
        isinstance(item, Node)
        and item.head == SPAN_HEAD
        and item.form == "apply"
        and len(item.args) in (3, 4)
    ):
        return item.args[2]
    return None


def category_rule(
    name: str, premises: Sequence[Term], conclusion: Term
) -> CategoryRule | None:
    """Read a rule on categories, when every item of it is a span.

    Parameters
    ----------
    name : str
        The rule.
    premises : Sequence[Term]
        Its premise items.
    conclusion : Term
        Its conclusion item.

    Returns
    -------
    CategoryRule | None
        The rule on categories, or None when an item is not a span.
    """
    categories = [category_of(p) for p in premises]
    result = category_of(conclusion)
    if result is None or any(c is None for c in categories):
        return None
    return CategoryRule(
        name=name,
        premises=tuple(c for c in categories if c is not None),
        conclusion=result,
    )


def subterms(term: Term) -> Iterable[Term]:
    """A ground term and every part of it.

    Parameters
    ----------
    term : Term
        The term.

    Yields
    ------
    Term
        Each subterm, the term first.
    """
    yield term
    if isinstance(term, Node):
        for a in term.args:
            yield from subterms(a)


def attested_categories(
    seeds: Iterable[Term], rules: Sequence[CategoryRule], bound: int
) -> frozenset[Term]:
    """The categories a grammar attests up to a depth bound.

    Parameters
    ----------
    seeds : Iterable[Term]
        The categories of the monomorphic lexical entries.
    rules : Sequence[CategoryRule]
        The deduction's rules on categories.
    bound : int
        The largest constructor depth of a derived category.

    Returns
    -------
    frozenset[Term]
        Every derived category and every part of one.
    """
    derived: set[Term] = {s for s in seeds if not variables_of(s)}
    changed = True
    while changed:
        changed = False
        snapshot = tuple(derived)
        for rule in rules:
            for found in _conclusions(rule, snapshot):
                if depth(found) <= bound and found not in derived:
                    derived.add(found)
                    changed = True
    return frozenset(part for category in derived for part in subterms(category))


def _conclusions(rule: CategoryRule, categories: Sequence[Term]) -> Iterable[Term]:
    """Every ground conclusion of a rule over some categories.

    Parameters
    ----------
    rule : CategoryRule
        The rule.
    categories : Sequence[Term]
        The categories its premises may take.

    Yields
    ------
    Term
        Each ground conclusion category.
    """

    def extend(position: int, bindings: dict[str, Term]) -> Iterable[Term]:
        if position == len(rule.premises):
            conclusion = substitute(rule.conclusion, bindings)
            if not variables_of(conclusion):
                yield conclusion
            return
        for category in categories:
            found = match(rule.premises[position], category, bindings)
            if found is not None:
                yield from extend(position + 1, found)

    yield from extend(0, {})


__all__ = [
    "SPAN_HEAD",
    "CategoryRule",
    "attested_categories",
    "category_of",
    "category_rule",
    "subterms",
]
