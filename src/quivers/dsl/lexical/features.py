"""Atoms with features: ``atoms NP[num : Num]`` and categories ``NP[sg]``.

A featured atom is a family of atoms, one per assignment of members of its
feature sets, which must be finite sets of atoms: ``NP[sg]`` is the atom
``NP__sg``, and the item family of the deduction has one constructor per
such atom. A rule over feature variables (``NP[n]``) is one rule per
assignment of the variables, named ``r__<value>...``; each variable takes
the members of every feature set it fills. Every occurrence of a featured
atom carries its features, so a featured atom written bare is refused.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from itertools import product

import didactic.api as dx

from quivers._values import OPAQUE_BY_VALUE, ValueModel
from quivers.dsl.ast_nodes import SequentRule
from quivers.dsl.ast_nodes.lexical import AtomFeatures
from quivers.dsl.lexical.categories import CategorySets
from quivers.dsl.lexical.errors import LexicalError
from quivers.dsl.lexical.terms import (
    Node,
    Term,
    Variable,
    from_object,
    render,
    substitute,
    to_object,
)


def featured_name(atom: str, values: Sequence[str]) -> str:
    """The atom a featured atom is at some feature values.

    Parameters
    ----------
    atom : str
        The featured atom.
    values : Sequence[str]
        Its feature values, in order.

    Returns
    -------
    str
        ``atom__value1__value2...``, a hidden name.
    """
    return "__".join((atom, *values))


class Features(ValueModel):
    """The featured atoms of one deduction.

    Parameters
    ----------
    sets
        Each featured atom's feature sets, in order.
    values
        Each featured atom's admissible values at each feature.
    """

    sets: Mapping[str, tuple[str, ...]] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    values: Mapping[str, tuple[tuple[str, ...], ...]] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )

    @property
    def atoms(self) -> frozenset[str]:
        """The featured atoms.

        Returns
        -------
        frozenset[str]
            Their names.
        """
        return frozenset(self.sets)

    def instances(self) -> dict[str, str]:
        """Every atom the featured atoms stand for, with the atom it refines.

        Returns
        -------
        dict[str, str]
            ``NP__sg`` to ``NP``, for each assignment.
        """
        found: dict[str, str] = {}
        for atom, choices in self.values.items():
            for assignment in product(*choices):
                found[featured_name(atom, assignment)] = atom
        return found

    def ground(self, term: Term, where: str, line: int, col: int) -> Term:
        """Replace every featured atom of a ground term by its atom.

        Parameters
        ----------
        term : Term
            A category or item.
        where : str
            Its owner, for diagnostics.
        line : int
            Where it is written.
        col : int
            Where it is written.

        Returns
        -------
        Term
            The term over plain atoms.

        Raises
        ------
        LexicalError
            If a featured atom is written bare, with the wrong number of
            features, or with a value outside its feature's set.
        """
        if isinstance(term, Variable):
            return term
        assert isinstance(term, Node)
        if term.form == "features":
            if term.head not in self.sets:
                raise LexicalError(
                    f"{where}: {term.head!r} is written with features, which its "
                    "atoms line does not declare",
                    line,
                    col,
                )
            choices = self.values[term.head]
            if len(term.args) != len(choices):
                raise LexicalError(
                    f"{where}: {term.head} takes {len(choices)} features, not "
                    f"{len(term.args)}",
                    line,
                    col,
                )
            values: list[str] = []
            for value, allowed, set_name in zip(
                term.args, choices, self.sets[term.head], strict=True
            ):
                if (
                    not isinstance(value, Node)
                    or value.args
                    or value.head not in allowed
                ):
                    raise LexicalError(
                        f"{where}: {render(value)} is no member of {set_name}, the "
                        f"set of a feature of {term.head}",
                        line,
                        col,
                    )
                values.append(value.head)
            return Node(head=featured_name(term.head, values))
        if not term.args and term.form == "atom" and term.head in self.sets:
            raise LexicalError(
                f"{where}: {term.head} has features, so it is written {term.head}[...]",
                line,
                col,
            )
        if not term.args:
            return term
        return term.with_(
            args=tuple(self.ground(a, where, line, col) for a in term.args)
        )

    def variables(self, term: Term) -> dict[str, frozenset[str]]:
        """The feature variables of a term and the values each may take.

        Parameters
        ----------
        term : Term
            A rule's premise or conclusion.

        Returns
        -------
        dict[str, frozenset[str]]
            Each variable filling a feature, with the values of every
            feature it fills.
        """
        found: dict[str, frozenset[str]] = {}

        def visit(t: Term) -> None:
            if not isinstance(t, Node):
                return
            if t.form == "features" and t.head in self.values:
                for value, allowed in zip(t.args, self.values[t.head], strict=False):
                    if isinstance(value, Variable):
                        found[value.name] = found.get(
                            value.name, frozenset(allowed)
                        ) & frozenset(allowed)
            for a in t.args:
                visit(a)

        visit(term)
        return found


def read_features(
    declared: Sequence[AtomFeatures], sets: CategorySets, owner: str
) -> Features:
    """Read a deduction's featured atoms.

    Parameters
    ----------
    declared : Sequence[AtomFeatures]
        The featured atoms of its atoms lines.
    sets : CategorySets
        Its category sets.
    owner : str
        The deduction, for diagnostics.

    Returns
    -------
    Features
        The featured atoms.

    Raises
    ------
    LexicalError
        If a feature's set is undeclared, infinite, or has a member that is
        not an atom, or an atom is declared with features twice.
    """
    feature_sets: dict[str, tuple[str, ...]] = {}
    values: dict[str, tuple[tuple[str, ...], ...]] = {}
    for item in declared:
        if item.atom in feature_sets:
            raise LexicalError(
                f"{owner}: {item.atom} is declared with features twice",
                item.line,
                item.col,
            )
        choices: list[tuple[str, ...]] = []
        for feature in item.features:
            sets.require(feature.set_name, feature.line, feature.col)
            if feature.set_name not in sets.finite:
                raise LexicalError(
                    f"{owner}: feature {feature.name or feature.set_name} of "
                    f"{item.atom} ranges over {feature.set_name}, an infinite set; "
                    "a feature's values are finitely many atoms",
                    feature.line,
                    feature.col,
                )
            members = sets.enumerate(feature.set_name)
            for member in members:
                if not isinstance(member, Node) or member.args:
                    raise LexicalError(
                        f"{owner}: {render(member)} in {feature.set_name} is not an "
                        "atom; a feature's values are atoms",
                        feature.line,
                        feature.col,
                    )
            choices.append(tuple(m.head for m in members if isinstance(m, Node)))
        feature_sets[item.atom] = tuple(f.set_name for f in item.features)
        values[item.atom] = tuple(choices)
    return Features(sets=feature_sets, values=values)


def instantiate_rules(
    rules: Sequence[SequentRule],
    features: Features,
    is_atom: Callable[[str], bool],
    owner: str,
) -> tuple[tuple[SequentRule, ...], dict[str, str]]:
    """Each rule at every assignment of its feature variables.

    Parameters
    ----------
    rules : Sequence[SequentRule]
        The rules.
    features : Features
        The featured atoms.
    is_atom : Callable[[str], bool]
        Whether a name is an atom.
    owner : str
        The deduction, for diagnostics.

    Returns
    -------
    tuple[tuple[SequentRule, ...], dict[str, str]]
        The rules over plain atoms, and each rule's source rule by name.

    Raises
    ------
    LexicalError
        If a featured atom is written bare or with values outside its
        sets, or a feature variable can take no value.
    """
    if not features.sets:
        return tuple(rules), {rule.name: rule.name for rule in rules}
    result: list[SequentRule] = []
    sources: dict[str, str] = {}
    for rule in rules:
        where = f"{owner}: rule {rule.name!r}"
        premises = [from_object(p, is_atom, owner=where) for p in rule.premises]
        conclusion = from_object(rule.conclusion, is_atom, owner=where)
        domains: dict[str, frozenset[str]] = {}
        for term in (*premises, conclusion):
            for name, allowed in features.variables(term).items():
                domains[name] = domains.get(name, allowed) & allowed
        empty = [name for name, allowed in domains.items() if not allowed]
        if empty:
            raise LexicalError(
                f"{where}: feature variable {empty[0]} fills features with no "
                "common value",
                rule.line,
                rule.col,
            )
        names = sorted(domains)
        for assignment in product(*(sorted(domains[n]) for n in names)):
            mapping: dict[str, Term] = {
                n: Node(head=v) for n, v in zip(names, assignment, strict=True)
            }
            name = "__".join((rule.name, *assignment)) if names else rule.name
            written = [
                features.ground(substitute(t, mapping), where, rule.line, rule.col)
                for t in premises
            ]
            concluded = features.ground(
                substitute(conclusion, mapping), where, rule.line, rule.col
            )
            result.append(
                rule.with_(
                    name=name,
                    premises=tuple(to_object(t, rule.line, rule.col) for t in written),
                    conclusion=to_object(concluded, rule.line, rule.col),
                )
            )
            sources[name] = rule.name
    return tuple(result), sources


__all__ = ["Features", "featured_name", "instantiate_rules", "read_features"]
