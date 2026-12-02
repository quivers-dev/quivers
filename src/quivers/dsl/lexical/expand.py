"""Expand a module's deductions into plain ones.

`expand_lexical` runs before the structure layer, the meta phase, and the
compiler, after deduction composition, so every engine and transpile
target reads deductions with no category sets, semantics, templates,
polymorphic entries, lexical rules, featured atoms, or refinements. A
deduction that uses none of them is left exactly as written. For one that
does, expansion:

1. inherits, for a refinement, every part of its base it does not restate;
2. reads its templates and entries as schemas, and instantiates each entry
   at every assignment of its category variables, synthesizing meanings by
   meta computations;
3. checks every meaning against its category's semantic type, when the
   deduction declares semantics;
4. closes the lexicon under its compiled lexical rules;
5. instantiates its rules over feature variables, and writes every
   featured atom as the atom it stands for;
6. adds the entries its lexical rules in chart mode derive, each naming
   its rule;
7. for a refinement, checks that it only restricts its base and generates
   its forgetful map and the transport of the base's derived instances;
8. for a deduction with a lazily instantiated entry or a lexical rule in
   chart mode, builds the agenda plan the agenda engine runs in its place
   (`quivers.dsl.ast_nodes.plans`): the placeholders and the rules
   specialized to them, and the wrapped lexical items with the lift and
   the chart rules. The plan's atoms and rules never leave the engine, so
   the deduction every other reader sees has every instance as an entry.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import didactic.api as dx

from quivers.dsl.ast_nodes import (
    DeductionDecl,
    DerivingClass,
    LetExprNode,
    LetExprVar,
    MetaDecl,
    Module,
    QiecComputationDecl,
    QiecFamilyDecl,
    SequentRule,
    Statement,
    TypeName,
    ObjectExpr,
)
from quivers.dsl.ast_nodes.declarations import LexiconCategoryPolymorphic
from quivers.dsl.ast_nodes._shared import OptionEntry, OptionName
from quivers.dsl.ast_nodes.lexical import AtomImage, SpecializedWeight
from quivers.dsl.ast_nodes.testing import TestDecl
from quivers.dsl.compiler._deduction_positions import pattern_symbol
from quivers.dsl.compiler._options import find_option, get_option_name
from quivers.dsl.lexical.categories import CategorySets
from quivers.dsl.lexical.entries import Instance, instances, schemas
from quivers.dsl.lexical.errors import LexicalError
from quivers.dsl.lexical.features import Features, instantiate_rules, read_features
from quivers.dsl.lexical.lazy import specialize
from quivers.dsl.lexical.lexical_rules import (
    LIFT,
    WRAPPER,
    ReadRule,
    chart_lexicon,
    chart_rules,
    compile_lexical_rules,
    share_weights,
    wrap,
)
from quivers.dsl.ast_nodes.plans import AgendaPlan
from quivers.dsl.lexical.refinement import (
    Refinement,
    check_restriction,
    inherit,
    transport_guard,
    transport_weight,
)
from quivers.dsl.lexical.semantics import SemanticTypes, judgment_systems
from quivers.dsl.lexical.synthesis import SynthesisCall, synthesize
from quivers.dsl.lexical.terms import Node, Term, from_object, render, to_object
from quivers.dsl.lexical.universe import (
    attested_categories,
    category_rule,
)
from quivers.dsl.parser import parse
from quivers.dsl.ast_nodes.qiec import QiecStaticArgument, QiecTypeName
from quivers.qiec.names import member_name

NORMALIZE_OPTION = "normalize"
"""The option whose ``lhs`` reading groups productions by left-hand side."""


class LexicalExpansion(dx.Model):
    """A module with plain deductions, the refinements it declares, and agenda plans.

    Parameters
    ----------
    module
        The module.
    refinements
        The forgetful map of each refined deduction, by name.
    plans
        The deduction the agenda engine runs in place of each deduction
        with a lazily instantiated entry or a lexical rule in chart mode,
        by name.
    """

    module: Module = dx.field(opaque=True)
    refinements: Mapping[str, Refinement] = dx.field(opaque=True, default_factory=dict)
    plans: Mapping[str, AgendaPlan] = dx.field(opaque=True, default_factory=dict)


def uses_lexical_surface(declaration: DeductionDecl) -> bool:
    """Whether a deduction uses anything expansion rewrites.

    Parameters
    ----------
    declaration : DeductionDecl
        The deduction.

    Returns
    -------
    bool
        Whether it declares category sets, semantics, templates, lexical
        rules, featured atoms, or a base, or has a polymorphic entry or an
        entry naming a weight family.
    """
    return bool(
        declaration.category_sets
        or declaration.semantics is not None
        or declaration.templates
        or declaration.lexical_rules
        or declaration.features
        or declaration.refines
        or any(
            isinstance(entry.category, LexiconCategoryPolymorphic)
            or find_option(entry.options, "shared") is not None
            for entry in declaration.lexicon
        )
    )


def expand_lexical(
    module: Module, *, module_name: str, file_path: str
) -> LexicalExpansion:
    """Expand every deduction of a module into a plain one.

    Parameters
    ----------
    module : Module
        The module, its deductions composed.
    module_name : str
        The module's name, for the meta phase.
    file_path : str
        The path recorded on diagnostics.

    Returns
    -------
    LexicalExpansion
        The module, each deduction that used lexical surface replaced by
        its expansion and followed by what its refinement generates, the
        refinements' forgetful maps, and the agenda plans.

    Raises
    ------
    LexicalError
        If any deduction's expansion is refused; the message names the
        deduction, the part refused, and the property it lacks.
    """
    deductions = {
        statement.name: statement
        for statement in module.statements
        if isinstance(statement, DeductionDecl)
    }
    if not any(uses_lexical_surface(d) for d in deductions.values()):
        return LexicalExpansion(module=module)
    expander = _Expander(module, deductions, module_name, file_path)
    statements: list[Statement] = []
    tests: list[TestDecl] = list(module.tests)
    # A refinement is placed after its base, whose generated computations
    # its inherited rules read.
    waiting: dict[str, list[DeductionDecl]] = {}
    placed: set[str] = set()

    def place(statement: Statement) -> None:
        if isinstance(statement, DeductionDecl) and uses_lexical_surface(statement):
            base = statement.refines
            if base and base in deductions and base not in placed:
                waiting.setdefault(base, []).append(statement)
                return
            expanded = expander.expanded(statement.name)
            statements.append(expanded.declaration)
            statements.extend(expanded.generated)
            tests.extend(expanded.tests)
        else:
            statements.append(statement)
        if isinstance(statement, DeductionDecl):
            placed.add(statement.name)
            for refinement in waiting.pop(statement.name, []):
                place(refinement)

    for statement in module.statements:
        place(statement)
    return LexicalExpansion(
        module=module.with_(statements=tuple(statements), tests=tuple(tests)),
        refinements=dict(expander.refinements),
        plans={
            name: done.plan
            for name, done in expander.done.items()
            if done.plan is not None
        },
    )


class _Expanded(dx.Model):
    """One deduction's expansion.

    Parameters
    ----------
    declaration
        The plain deduction.
    generated
        The statements its refinement generates.
    tests
        The tests its refinement generates.
    logical
        The deduction a refinement of it is checked against: its rules with
        the chart rules of its lexical rules, and every instance of its
        entries.
    plan
        The deduction the agenda engine runs in its place, when it has a
        lazily instantiated entry or a lexical rule in chart mode.
    """

    declaration: DeductionDecl = dx.field(opaque=True)
    generated: tuple[Statement, ...] = dx.field(opaque=True, default=())
    tests: tuple[TestDecl, ...] = dx.field(opaque=True, default=())
    logical: DeductionDecl | None = dx.field(opaque=True, default=None)
    plan: AgendaPlan | None = dx.field(opaque=True, default=None)


class _Expander:
    """Expands the deductions of one module, bases before refinements.

    Parameters
    ----------
    module : Module
        The module.
    deductions : Mapping[str, DeductionDecl]
        Its deductions, by name.
    module_name : str
        Its name.
    file_path : str
        Its path.
    """

    def __init__(
        self,
        module: Module,
        deductions: Mapping[str, DeductionDecl],
        module_name: str,
        file_path: str,
    ) -> None:
        self.module = module
        self.deductions = deductions
        self.module_name = module_name
        self.file_path = file_path
        self.done: dict[str, _Expanded] = {}
        self.refinements: dict[str, Refinement] = {}
        self._judgments: Mapping[str, object] | None = None
        self._active: list[str] = []

    def judgments(self) -> Mapping[str, object]:
        """The module's judgments, built once.

        Returns
        -------
        Mapping[str, object]
            Each judgment's system.
        """
        if self._judgments is None:
            self._judgments = judgment_systems(self.module.statements)
        return self._judgments

    def expanded(self, name: str) -> _Expanded:
        """A deduction's expansion, expanding its base first.

        Parameters
        ----------
        name : str
            The deduction.

        Returns
        -------
        _Expanded
            Its expansion.

        Raises
        ------
        LexicalError
            If refinements form a cycle or name an undeclared deduction.
        """
        if name in self.done:
            return self.done[name]
        declaration = self.deductions[name]
        if name in self._active:
            cycle = " -> ".join((*self._active[self._active.index(name) :], name))
            raise LexicalError(
                f"deduction {name!r} refines itself ({cycle})",
                declaration.line,
                declaration.col,
            )
        self._active.append(name)
        try:
            result = self._expand(declaration)
        finally:
            self._active.pop()
        self.done[name] = result
        return result

    def _expand(self, written: DeductionDecl) -> _Expanded:
        """Expand one deduction.

        Parameters
        ----------
        written : DeductionDecl
            The deduction as written.

        Returns
        -------
        _Expanded
            Its expansion.

        Raises
        ------
        LexicalError
            If any step refuses.
        """
        owner = f"deduction {written.name!r}"
        base_written: DeductionDecl | None = None
        base: DeductionDecl | None = None
        if written.refines:
            base_written = self.deductions.get(written.refines)
            if base_written is None:
                raise LexicalError(
                    f"{owner} refines {written.refines!r}, which is not a deduction "
                    "of this module",
                    written.line,
                    written.col,
                )
            base = (
                self.expanded(base_written.name).declaration
                if uses_lexical_surface(base_written)
                else base_written
            )
            if not written.features:
                raise LexicalError(
                    f"{owner} refines {written.refines!r} and declares no atom with "
                    "features; a refinement adds features to atoms of its base",
                    written.line,
                    written.col,
                )
            base_atoms = frozenset(base_written.atoms)
            unknown = [f.atom for f in written.features if f.atom not in base_atoms]
            if unknown:
                raise LexicalError(
                    f"{owner}: {unknown[0]} is not an atom of {written.refines!r}; a "
                    "refinement gives features to its base's atoms",
                    written.line,
                    written.col,
                )
            declaration = inherit(
                written,
                base_written,
                frozenset(f.atom for f in written.features),
                lambda n, a=base_atoms: n in a,
            )
        else:
            declaration = written
        if declaration.lexicon_from_file is not None and (
            declaration.templates or declaration.lexical_rules or declaration.features
        ):
            raise LexicalError(
                f"{owner}: a lexicon read from a file takes no templates, lexical "
                "rules, or features",
                declaration.line,
                declaration.col,
            )
        atoms = frozenset(declaration.atoms)
        templates = {t.name: t for t in declaration.templates}
        clashes = [n for n in templates if n in atoms]
        if clashes:
            raise LexicalError(
                f"{owner}: template {clashes[0]!r} is named like an atom",
                declaration.line,
                declaration.col,
            )

        def is_atom(name: str) -> bool:
            return name in atoms

        sets = CategorySets(declaration.category_sets, is_atom, owner)
        features = read_features(declaration.features, sets, owner)
        refinement: Refinement | None = None
        if base is not None:
            refinement = Refinement(
                name=declaration.name,
                base=base.name,
                atom_images=features.instances(),
                rule_images={},
            )
        depth = _depth(declaration)
        semantics = (
            SemanticTypes(declaration.semantics, is_atom, self.judgments(), owner)  # type: ignore[arg-type]
            if declaration.semantics is not None
            else None
        )
        read_rules = [ReadRule(r, is_atom, owner) for r in declaration.lexical_rules]
        rule_names = {r.name for r in declaration.rules}
        for rule in read_rules:
            if rule.rule.name in rule_names:
                raise LexicalError(
                    f"{owner}: lexical rule {rule.rule.name!r} is named like a rule",
                    rule.rule.line,
                    rule.rule.col,
                )
        compiled = [r for r in read_rules if r.mode == "compile"]
        charted = [r for r in read_rules if r.mode == "chart"]
        written_schemas = schemas(declaration, is_atom, templates, owner)
        monomorphic = [s for s in written_schemas if not s.binders]
        cache: dict[int, frozenset[Term]] = {}

        def attested(bound: int) -> frozenset[Term]:
            if bound not in cache:
                seeds = [
                    _ground_features(s.category, features, owner, s.line, s.col)
                    for s in monomorphic
                ]
                closed = compile_lexical_rules(
                    [
                        Instance(
                            word="",
                            category=seed,
                            meaning=s.meaning,
                            source=s.index,
                        )
                        for seed, s in zip(seeds, monomorphic, strict=True)
                    ],
                    compiled,
                )
                rules = [
                    found
                    for rule in (*declaration.rules, *_unwrapped(charted))
                    if (
                        found := category_rule(
                            rule.name,
                            [
                                _ground_features(
                                    from_object(p, is_atom, owner=owner),
                                    features,
                                    owner,
                                    rule.line,
                                    rule.col,
                                    variables=True,
                                )
                                for p in rule.premises
                            ],
                            _ground_features(
                                from_object(rule.conclusion, is_atom, owner=owner),
                                features,
                                owner,
                                rule.line,
                                rule.col,
                                variables=True,
                            ),
                        )
                    )
                    is not None
                ]
                cache[bound] = attested_categories(
                    [c.category for c in closed], rules, bound
                )
            return cache[bound]

        calls: list[SynthesisCall] = []
        pending: dict[int, LetExprNode] = {}

        def synthesize_later(
            generator: str, category: Term, where: str, line: int, col: int
        ) -> LetExprNode:
            if semantics is None:
                raise LexicalError(
                    f"{where}: synthesizes its meaning by {generator!r} from the "
                    "semantic type of its category, so the deduction declares its "
                    "semantics",
                    line,
                    col,
                )
            argument = semantics.type_of(
                _forget(category, features, refinement), line, col
            )
            calls.append(
                SynthesisCall(
                    generator=generator,
                    argument=argument,
                    owner=where,
                    line=line,
                    col=col,
                )
            )
            marker = len(calls) - 1
            placeholder = _SynthesisMarker.make(marker, line, col)
            pending[marker] = placeholder
            return placeholder

        found: list[Instance] = []
        for schema in written_schemas:
            found.extend(
                instances(
                    schema,
                    _RefinedSets(sets, features) if features.sets else sets,
                    attested,
                    synthesize_later,
                    depth_bound=depth,
                    owner=owner,
                )
            )
        if calls:
            meanings = synthesize(
                self.module,
                calls,
                module_name=self.module_name,
                file_path=self.file_path,
            )
            found = [
                i.with_(meaning=_SynthesisMarker.fill(i.meaning, meanings))
                for i in found
            ]
        found = [
            i.with_(
                category=_ground_features(i.category, features, owner, i.line, i.col)
            )
            for i in found
        ]
        found = list(compile_lexical_rules(found, compiled))
        if semantics is not None:
            for instance in found:
                semantics.check(
                    instance.meaning,
                    _forget(instance.category, features, refinement),
                    owner=f"{owner}: lexicon entry {instance.word!r}",
                )
        rules, sources = instantiate_rules(declaration.rules, features, is_atom, owner)
        generated_atoms: list[str] = list(features.instances())
        clashes = sorted(atoms & frozenset(generated_atoms))
        if clashes:
            raise LexicalError(
                f"{owner}: declares the atom {clashes[0]!r}, which is the name of "
                "an atom at feature values; rename it",
                declaration.line,
                declaration.col,
            )
        all_atoms = atoms | frozenset(generated_atoms)
        normalized = _normalized(declaration)
        if charted and normalized:
            raise LexicalError(
                f"{owner}: applies lexical rule {charted[0].rule.name!r} in the chart "
                "and normalizes its weights per left-hand side; the chart reads a "
                f"lexical item through {LIFT}, a rule whose category is a variable, "
                "so its left-hand side's group is not fixed when the deduction "
                "compiles; compile the lexical rule (mode=compile)",
                charted[0].rule.line,
                charted[0].rule.col,
            )
        lazy_any = any(i.lazy for i in found)
        # An entry a chart lexical rule derives reads its source entry's
        # weight, and a placeholder reads the weight its instances share, so
        # an entry with a weight of its own reads its written entry's family
        # instead, in the deduction and in its agenda plan alike.
        if charted:
            found = list(share_weights(found))
        if lazy_any:
            found = [share_weights((i,))[0] if i.lazy else i for i in found]
        derived = chart_lexicon(found, charted)
        language_entries = (
            *(i.entry() for i in found),
            *(i.entry().with_(derived_by=rule) for i, rule in derived),
        )
        # A feature value names a feature of an atom and nothing else, so it
        # is no atom of the expanded deduction unless a rule or a meaning
        # still mentions it.
        mentioned: dict[str, None] = {}
        for rule in rules:
            for expr in (*rule.premises, rule.conclusion):
                _symbols(expr, mentioned)
        for entry in language_entries:
            _symbols(entry.category.category, mentioned)
            _meaning_symbols(entry.lf, mentioned)
        values = {
            v for choices in features.values.values() for vs in choices for v in vs
        }
        plain_atoms = [
            atom
            for atom in dict.fromkeys((*declaration.atoms, *generated_atoms))
            if atom not in values or atom in mentioned
        ]
        plain = declaration.with_(
            atoms=tuple(plain_atoms),
            rules=tuple(rules),
            lexicon=language_entries,
            category_sets=(),
            semantics=None,
            templates=(),
            lexical_rules=(),
            features=(),
            refines="",
        )
        extra: tuple[SequentRule, ...] = ()
        if charted:
            _check_charted(rules, lambda n: n in all_atoms, owner)
            extra = chart_rules(charted)
            for rule in extra:
                sources[rule.name] = rule.name
        # The deduction a refinement is checked against: its rules with the
        # chart rules of its lexical rules, which a refinement restates or
        # inherits like rules, and every instance of its entries.
        checked_atoms = frozenset((*plain_atoms, *((WRAPPER,) if charted else ())))
        logical = plain.with_(
            atoms=tuple(checked_atoms),
            rules=(*rules, *extra),
            lexicon=tuple((wrap(i) if charted else i).entry() for i in found),
        )
        plan = (
            self._plan(plain, found, rules, extra, charted, owner, normalized)
            if charted or lazy_any
            else None
        )
        if refinement is None or base is None:
            return _Expanded(declaration=plain, logical=logical, plan=plan)
        base_expanded = (
            self.expanded(base.name)
            if base_written is not None and uses_lexical_surface(base_written)
            else _Expanded(declaration=base, logical=base)
        )
        base_logical = base_expanded.logical or base
        images = check_restriction(
            refinement,
            logical.rules,
            logical.lexicon,
            base_logical,
            lambda n: n in checked_atoms,
            lambda n, a=frozenset(base_logical.atoms): n in a,
            sources,
        )
        refinement = refinement.with_(rule_images=images)
        self.refinements[plain.name] = refinement
        inherited = frozenset(r.name for r in declaration.rules) - frozenset(
            r.name for r in written.rules
        )
        plain, transported = self._transport_inherited(
            plain, base, inherited, refinement
        )
        expanded = self._ornament(plain, base, base_written, refinement)
        return expanded.with_(
            generated=(*transported, *expanded.generated),
            logical=logical,
            plan=_inherit_plan(plan, plain) if plan is not None else None,
        )

    def _plan(
        self,
        plain: DeductionDecl,
        found: Sequence[Instance],
        rules: Sequence[SequentRule],
        extra: Sequence[SequentRule],
        charted: Sequence[ReadRule],
        owner: str,
        normalized: bool,
    ) -> AgendaPlan:
        """The deduction the agenda engine runs for one with lazy entries or chart rules.

        The plan lists the deduction's entries at the deduction's own
        positions, so an entry's learned weight has one name in both: a
        lazily instantiated instance is an entry that stands behind its
        placeholder and is no axiom. The placeholder entries follow, and
        the rules specialized to them follow the deduction's rules and the
        chart rules of its lexical rules.

        Parameters
        ----------
        plain : DeductionDecl
            The expanded deduction.
        found : Sequence[Instance]
            Every instance of its entries, in lexicon order.
        rules : Sequence[SequentRule]
            Its rules.
        extra : Sequence[SequentRule]
            The lift and the chart rules of its chart lexical rules.
        charted : Sequence[ReadRule]
            Its lexical rules in chart mode.
        owner : str
            The deduction, for diagnostics.
        normalized : bool
            Whether it normalizes its weights per left-hand side, so each
            word of a lazy entry has a placeholder of its own.

        Returns
        -------
        AgendaPlan
            The plan and what its atoms and rules stand for.

        Raises
        ------
        LexicalError
            If a rule would take a placeholder or a wrapped item whole.
        """
        lazy = [i for i in found if i.lazy]
        atoms = frozenset((*plain.atoms, *((WRAPPER,) if charted else ())))
        if charted and lazy:
            _check_charted(_unwrapped(charted), lambda n: n in atoms, owner)
        ordinary = specialize(
            lazy, rules, lambda n: n in atoms, owner, per_word=normalized
        )
        lexical_wrapped = specialize(
            lazy,
            [r for r in extra if r.name != LIFT],
            lambda n: n in atoms,
            owner,
            wrapper=WRAPPER,
            suffix="lazy_lexical",
            per_word=normalized,
        )
        names = dict(zip((id(i) for i in lazy), ordinary.names, strict=True))
        entries = []
        positions: dict[tuple[str, str, str], int] = {}
        for instance in found:
            item = wrap(instance) if charted else instance
            if instance.lazy:
                name = names[id(instance)]
                positions.setdefault(
                    (name, instance.word, render(instance.category)), len(entries)
                )
                entries.append(item.entry().with_(stands_for=name))
            else:
                entries.append(item.entry())
        entries.extend(
            (wrap(p) if charted else p).entry() for p in ordinary.placeholders
        )
        consumed = {**ordinary.consumed, **lexical_wrapped.consumed}
        specialized = tuple(
            rule.with_(
                weight_source=rule.weight_source.with_(
                    entries=tuple(
                        positions[(name, word, render(category))]
                        for name, word, category in consumed[rule.name]
                    )
                )
            )
            if normalized and rule.weight_source is not None
            else rule
            for rule in (*ordinary.rules, *lexical_wrapped.rules)
        )
        placeholders: dict[str, dict[str, tuple[ObjectExpr, int]]] = {}
        for instance in lazy:
            name = names[id(instance)]
            rendered = render(instance.category)
            placeholders.setdefault(name, {}).setdefault(
                rendered,
                (
                    to_object(instance.category, instance.line, instance.col),
                    positions[(name, instance.word, rendered)],
                ),
            )
        placeholder_atoms = tuple(
            getattr(p.category, "head", "") for p in ordinary.placeholders
        )
        return AgendaPlan(
            deduction=plain.with_(
                atoms=tuple(
                    dict.fromkeys(
                        (
                            *plain.atoms,
                            *((WRAPPER,) if charted else ()),
                            *placeholder_atoms,
                        )
                    )
                ),
                rules=(*rules, *extra, *specialized),
                lexicon=tuple(entries),
            ),
            sources={
                rule.name: rule.weight_source.rule
                for rule in specialized
                if rule.weight_source is not None
            },
            instances={
                rule: {
                    position: to_object(category, plain.line, plain.col)
                    for position, category in held.items()
                }
                for rule, held in {
                    **ordinary.instances,
                    **lexical_wrapped.instances,
                }.items()
            },
            placeholders={
                name: tuple(held.values()) for name, held in placeholders.items()
            },
            wrapper=WRAPPER if charted else "",
            lift=LIFT if charted else "",
            lexical=tuple(rule.name for rule in extra if rule.name != LIFT),
        )

    def _transport_inherited(
        self,
        plain: DeductionDecl,
        base: DeductionDecl,
        inherited: frozenset[str],
        refinement: Refinement,
    ) -> tuple[DeductionDecl, tuple[Statement, ...]]:
        """Make a refinement's inherited rules read the base rule's weight and guard.

        An inherited rule is the base's rule, so it reads the base rule's
        learned weight on the forgetful images of its bindings (it keeps the
        base rule's weighting options, which say how that weight is read,
        and the engines read it from the base's parameters), its guard is
        the base guard transported to refined items, and its computed weight
        is the base weight read on the forgotten items. A rule specialized
        from an inherited rule reads the same base weight. A restated rule
        keeps its own parameters.

        Parameters
        ----------
        plain : DeductionDecl
            The expanded refinement.
        base : DeductionDecl
            The expanded base.
        inherited : frozenset[str]
            The names of the rules the refinement inherits.
        refinement : Refinement
            The forgetful map.

        Returns
        -------
        tuple[DeductionDecl, tuple[Statement, ...]]
            The refinement with its inherited rules rewritten, and the
            transported guards and weights.

        Raises
        ------
        LexicalError
            If a guard or weight an inherited rule names is not a computation
            of the module, or cannot be transported.
        """
        computations = {
            s.name: s
            for s in self.module.statements
            if isinstance(s, QiecComputationDecl)
        }
        preimages: dict[str, list[str]] = {}
        for refined_name, base_name in _constructor_images(
            plain, base.name, refinement
        ):
            preimages.setdefault(base_name[len(base.name) + 1 :], []).append(
                refined_name[len(plain.name) + 1 :]
            )
        images = tuple(
            AtomImage(atom=a, image=i)
            for a, i in sorted(refinement.atom_images.items())
        )
        generated: list[Statement] = []
        made: dict[str, str] = {}
        rewritten: list[SequentRule] = []
        for rule in plain.rules:
            if rule.name not in inherited:
                rewritten.append(rule)
                continue
            options: list[OptionEntry] = []
            reads = False
            for option in rule.options:
                if option.key in _WEIGHTING:
                    reads = True
                if option.key in ("guard", "weight") and isinstance(
                    option.value, OptionName
                ):
                    source = option.value.value
                    declared = computations.get(source)
                    if declared is None:
                        raise LexicalError(
                            f"deduction {plain.name!r} inherits rule {rule.name!r}, "
                            f"whose {option.key} {source!r} is not a computation of "
                            "the module",
                            rule.line,
                            rule.col,
                        )
                    target = f"__lexical_{plain.name}_{option.key}_{source}"
                    if target not in made:
                        made[target] = source
                        if option.key == "guard":
                            generated.append(
                                transport_guard(
                                    declared,
                                    target,
                                    base.name,
                                    plain.name,
                                    {k: tuple(v) for k, v in preimages.items()},
                                )
                            )
                        else:
                            text = transport_weight(
                                declared, target, base.name, plain.name
                            )
                            parsed = parse(
                                "\n" * max(declared.line - 1, 0) + text
                            ).statements
                            generated.extend(parsed)
                    options.append(option.with_(value=OptionName(value=target)))
                    continue
                options.append(option)
            rewritten.append(
                rule.with_(
                    options=tuple(options),
                    weight_source=(
                        SpecializedWeight(
                            rule=rule.name, deduction=base.name, images=images
                        )
                        if reads
                        else rule.weight_source
                    ),
                )
            )
        return plain.with_(rules=tuple(rewritten)), tuple(generated)

    def _ornament(
        self,
        plain: DeductionDecl,
        base: DeductionDecl,
        base_written: DeductionDecl | None,
        refinement: Refinement,
    ) -> _Expanded:
        """A refinement's forgetful map and transported instances.

        Parameters
        ----------
        plain : DeductionDecl
            The expanded refinement.
        base : DeductionDecl
            The expanded base.
        base_written : DeductionDecl | None
            The base as written, whose deriving clause the refinement
            transports.
        refinement : Refinement
            The forgetful map on atoms and rules.

        Returns
        -------
        _Expanded
            The refinement deriving ``Forget`` and the base's classes, the
            table they read, and the transport laws.

        Raises
        ------
        LexicalError
            If the base derives a class with a ``via`` computation that is
            not a signature morphism.
        """
        refined_item = member_name(plain.name, "Item")
        base_item = member_name(base.name, "Item")
        table = f"__lexical_{plain.name}_ornament"
        images = _constructor_images(plain, base.name, refinement)
        clauses = " ".join(
            f'SeqCons(MorphClause("{refined}", ValueVar("{image}")),'
            for refined, image in images
        )
        closing = ")" * len(images)
        text = (
            f"meta define {table} : Morph !{{}} =\n"
            f"    return Morph({clauses} SeqNil{closing})\n"
        )
        line, col = plain.line, plain.col
        classes: list[DerivingClass] = [
            DerivingClass(
                name="Forget",
                static_arguments=(_static(base_item, line, col),),
                morphisms=(table,),
                line=line,
                col=col,
            )
        ]
        laws: list[str] = []
        deriving = base_written.deriving if base_written is not None else base.deriving
        for item in deriving:
            if not item.morphisms:
                classes.append(item.with_(line=line, col=col))
                continue
            transport = {"Quote": "TransportQuote", "Include": "TransportInclude"}
            if item.name not in transport or len(item.morphisms) != 1:
                raise LexicalError(
                    f"deduction {plain.name!r} refines {base.name!r}, which derives "
                    f"{item.name} through a computation; only a signature morphism "
                    "(Quote, Include) is transported along the forgetful map",
                    line,
                    col,
                )
            classes.append(
                DerivingClass(
                    name=transport[item.name],
                    static_arguments=item.static_arguments,
                    morphisms=(*item.morphisms, table),
                    line=line,
                    col=col,
                )
            )
            if item.name == "Quote" and item.static_arguments:
                target = _static_name(item.static_arguments[0])
                if target is not None and self._has_equality(target):
                    laws.append(
                        f'property "{refined_item}.quote transports {base_item}.quote '
                        f'along the forgetful map" forall (x : {refined_item}) =\n'
                        f"    expect {member_name(target, 'eq')}({refined_item}.quote(x), "
                        f"{base_item}.quote({refined_item}.forget(x)))\n"
                    )
        source = "\n" * max(line - 1, 0) + text + "\n" + "\n".join(laws)
        parsed = parse(source)
        generated = tuple(
            statement
            for statement in parsed.statements
            if isinstance(statement, MetaDecl)
        )
        return _Expanded(
            declaration=plain.with_(deriving=tuple(classes)),
            generated=generated,
            tests=tuple(parsed.tests),
        )

    def _has_equality(self, family: str) -> bool:
        """Whether a family has an equality instance.

        Parameters
        ----------
        family : str
            The family.

        Returns
        -------
        bool
            Whether the module derives ``Eq`` for it or declares ``F.eq``.
        """
        method = member_name(family, "eq")
        for statement in self.module.statements:
            if isinstance(statement, QiecFamilyDecl) and statement.name == family:
                if any(c.name == "Eq" for c in statement.deriving):
                    return True
            if isinstance(statement, QiecComputationDecl) and statement.name == method:
                return True
        return False


_WEIGHTING = frozenset({"learnable", "parent", "bounded", "shared"})
"""The options by which a rule learns a weight."""


class _RefinedSets(CategorySets):
    """Category sets read on forgotten categories, for a refinement.

    A category belongs to a set when its forgetful image does, and a
    finite set's members are every refinement of each member.

    Parameters
    ----------
    sets : CategorySets
        The sets as declared.
    features : Features
        The featured atoms.
    """

    def __init__(self, sets: CategorySets, features: Features) -> None:
        self.__dict__.update(sets.__dict__)
        self._features = features
        self._images = features.instances()

    def contains(self, name: str, term: Term) -> bool:
        """Whether a category's forgetful image belongs to a set.

        Parameters
        ----------
        name : str
            The set.
        term : Term
            The category.

        Returns
        -------
        bool
            Membership of its image.
        """
        return super().contains(name, _erase(term, self._images))

    def enumerate(self, name: str) -> tuple[Term, ...]:
        """Every refinement of every member of a finite set.

        Parameters
        ----------
        name : str
            The set.

        Returns
        -------
        tuple[Term, ...]
            The members, each featured atom at each of its values.
        """
        found: dict[Term, None] = {}
        for member in super().enumerate(name):
            for refined in _refinements(member, self._images):
                found.setdefault(refined, None)
        return tuple(found)


def _erase(term: Term, images: Mapping[str, str]) -> Term:
    """Forget the features of a term.

    Parameters
    ----------
    term : Term
        The term.
    images : Mapping[str, str]
        Each featured atom instance's atom.

    Returns
    -------
    Term
        The term over base atoms.
    """
    if not isinstance(term, Node):
        return term
    head = images.get(term.head, term.head)
    if not term.args:
        return Node(head=head) if head != term.head else term
    return term.with_(head=head, args=tuple(_erase(a, images) for a in term.args))


def _refinements(term: Term, images: Mapping[str, str]) -> tuple[Term, ...]:
    """Every term whose features forget to a term.

    Parameters
    ----------
    term : Term
        A base term.
    images : Mapping[str, str]
        Each featured atom instance's atom.

    Returns
    -------
    tuple[Term, ...]
        Its refinements: each featured atom replaced by each instance.
    """
    if not isinstance(term, Node):
        return (term,)
    if not term.args:
        preimages = [refined for refined, atom in images.items() if atom == term.head]
        return tuple(Node(head=p) for p in preimages) if preimages else (term,)
    combos: list[tuple[Term, ...]] = [()]
    for arg in term.args:
        combos = [(*c, r) for c in combos for r in _refinements(arg, images)]
    return tuple(term.with_(args=args) for args in combos)


def _forget(term: Term, features: Features, refinement: Refinement | None) -> Term:
    """A category's base category, for reading its semantic type.

    Parameters
    ----------
    term : Term
        A category of the deduction, its featured atoms written as atoms.
    features : Features
        The featured atoms.
    refinement : Refinement | None
        The refinement, if any.

    Returns
    -------
    Term
        The category with its features forgotten.
    """
    if refinement is not None:
        return refinement.forget(_ground_any(term, features))
    if features.sets:
        return _erase(_ground_any(term, features), features.instances())
    return term


def _ground_any(term: Term, features: Features) -> Term:
    """A category with any featured atom written as the atom it stands for.

    Parameters
    ----------
    term : Term
        The category.
    features : Features
        The featured atoms.

    Returns
    -------
    Term
        The category over plain atoms.
    """
    if not features.sets:
        return term
    return features.ground(term, "category", 0, 0)


def _ground_features(
    term: Term,
    features: Features,
    owner: str,
    line: int,
    col: int,
    *,
    variables: bool = False,
) -> Term:
    """Write featured atoms as plain atoms, when there are featured atoms.

    Parameters
    ----------
    term : Term
        A category, item, or rule pattern.
    features : Features
        The featured atoms.
    owner : str
        The deduction, for diagnostics.
    line : int
        Where the term is written.
    col : int
        Where the term is written.
    variables : bool
        Whether feature variables may remain (a rule read on categories);
        a featured atom at a variable is then left for the universe to
        match through its forgetful image.

    Returns
    -------
    Term
        The term.
    """
    if not features.sets:
        return term
    if variables and features.variables(term):
        return _erase_features_syntax(term)
    return features.ground(term, owner, line, col)


def _erase_features_syntax(term: Term) -> Term:
    """Drop the feature arguments of a rule pattern, keeping the atom.

    Parameters
    ----------
    term : Term
        A pattern with ``NP[n]``.

    Returns
    -------
    Term
        The pattern with ``NP``.
    """
    if not isinstance(term, Node):
        return term
    if term.form == "features":
        return Node(head=term.head)
    if not term.args:
        return term
    return term.with_(args=tuple(_erase_features_syntax(a) for a in term.args))


def _inherit_plan(plan: AgendaPlan, plain: DeductionDecl) -> AgendaPlan:
    """Give a refinement's agenda plan the refinement's inherited rules.

    Each rule of the plan that the refinement has is the refinement's rule,
    with its transported guard and weight and its reading of the base's
    weight; a rule the plan specializes from an inherited rule that reads
    the base's weight reads it too, from the same base and along the same
    forgetful map.

    Parameters
    ----------
    plan : AgendaPlan
        The refinement's plan, built before its inherited rules were read.
    plain : DeductionDecl
        The refinement, its inherited rules rewritten.

    Returns
    -------
    AgendaPlan
        The plan reading the base's weights as the refinement does.
    """
    rewritten = {rule.name: rule for rule in plain.rules}
    rules: list[SequentRule] = []
    for rule in plan.deduction.rules:
        if rule.name in rewritten:
            rules.append(rewritten[rule.name])
            continue
        source = rule.weight_source
        origin = rewritten.get(source.rule) if source is not None else None
        read = origin.weight_source if origin is not None else None
        if source is not None and read is not None and read.deduction:
            rule = rule.with_(
                weight_source=source.with_(deduction=read.deduction, images=read.images)
            )
        rules.append(rule)
    return plan.with_(deduction=plan.deduction.with_(rules=tuple(rules)))


def _unwrapped(charted: Sequence[ReadRule]) -> tuple[SequentRule, ...]:
    """Lexical rules in chart mode read as ordinary rules, for the universe.

    Parameters
    ----------
    charted : Sequence[ReadRule]
        The rules.

    Returns
    -------
    tuple[SequentRule, ...]
        Each as an unwrapped unary rule.
    """
    return tuple(
        SequentRule(
            name=r.rule.name, premises=(r.rule.premise,), conclusion=r.rule.conclusion
        )
        for r in charted
    )


def _check_charted(
    rules: Sequence[SequentRule], is_atom: Callable[[str], bool], owner: str
) -> None:
    """Refuse a rule that could take a lexical item before its lexical rules.

    Parameters
    ----------
    rules : Sequence[SequentRule]
        The deduction's rules.
    is_atom : Callable[[str], bool]
        Whether a name is an atom.
    owner : str
        The deduction, for diagnostics.

    Raises
    ------
    LexicalError
        If a premise's category is a bare variable no other premise
        constrains.
    """
    for rule in rules:
        premises = [from_object(p, is_atom, owner=owner) for p in rule.premises]
        for index, premise in enumerate(premises):
            if (
                not isinstance(premise, Node)
                or premise.head != "span"
                or len(premise.args) < 3
                or isinstance(premise.args[2], Node)
            ):
                continue
            name = render(premise.args[2])
            constrained = any(
                isinstance(other, Node)
                and len(other.args) >= 3
                and isinstance(other.args[2], Node)
                and name in render(other.args[2])
                for position, other in enumerate(premises)
                if position != index
            )
            if not constrained:
                raise LexicalError(
                    f"{owner}: rule {rule.name!r} takes an item whose category is the "
                    f"bare variable {name} with nothing else constraining it, so it "
                    f"would take a lexical item wrapped for the lexical rules in the "
                    f"chart ({WRAPPER}) besides its {LIFT}ed copy; compile the lexical "
                    "rules instead",
                    rule.line,
                    rule.col,
                )


def _normalized(declaration: DeductionDecl) -> bool:
    """Whether a deduction groups its productions' weights by left-hand side.

    Parameters
    ----------
    declaration : DeductionDecl
        The deduction.

    Returns
    -------
    bool
        Whether ``normalize=lhs``.
    """
    return get_option_name(declaration.options, NORMALIZE_OPTION) == "lhs"


def _depth(declaration: DeductionDecl) -> int | None:
    """A deduction's ``depth`` option.

    Parameters
    ----------
    declaration : DeductionDecl
        The deduction.

    Returns
    -------
    int | None
        The bound, or None.
    """
    entry = find_option(declaration.options, "depth")
    if entry is None:
        return None
    value = getattr(entry.value, "value", None)
    return int(value) if isinstance(value, int | float) else None


def _static(name: str, line: int, col: int) -> QiecStaticArgument:
    """A type as a deriving class's static argument.

    Parameters
    ----------
    name : str
        The type.
    line : int
        The line it carries.
    col : int
        The column it carries.

    Returns
    -------
    QiecStaticArgument
        The argument.
    """
    return QiecTypeName(name=name, line=line, col=col)


def _static_name(argument: QiecStaticArgument) -> str | None:
    """The type name a static argument writes, if it is one name.

    Parameters
    ----------
    argument : QiecStaticArgument
        The argument.

    Returns
    -------
    str | None
        The name.
    """
    return argument.name if isinstance(argument, QiecTypeName) else None


def _constructor_images(
    plain: DeductionDecl, base: str, refinement: Refinement
) -> tuple[tuple[str, str], ...]:
    """Each candidate constructor of a refinement's item family and its image.

    Parameters
    ----------
    plain : DeductionDecl
        The expanded refinement.
    base : str
        The base deduction.
    refinement : Refinement
        The forgetful map on atoms.

    Returns
    -------
    tuple[tuple[str, str], ...]
        ``(R.sym, B.image)`` for every atom and applied symbol the
        refinement mentions, a superset of its item family's
        constructors.
    """
    symbols: dict[str, None] = {atom: None for atom in plain.atoms}
    symbols["span"] = None
    symbols["bound"] = None
    for rule in plain.rules:
        for expr in (*rule.premises, rule.conclusion):
            _symbols(expr, symbols)
    for entry in plain.lexicon:
        category = getattr(entry.category, "category", None)
        if category is not None:
            _symbols(category, symbols)
        _meaning_symbols(entry.lf, symbols)
    return tuple(
        (
            member_name(plain.name, symbol),
            member_name(base, refinement.atom_images.get(symbol, symbol)),
        )
        for symbol in symbols
    )


def _pattern_symbol(expr: object) -> str | None:
    """The symbol an object expression applies, or the name it spells.

    Parameters
    ----------
    expr : object
        An object expression.

    Returns
    -------
    str | None
        The applied symbol (``fwd_slash`` for ``/``), the name of a bare
        name, or None.
    """
    if isinstance(expr, TypeName):
        return expr.name
    if isinstance(expr, ObjectExpr):
        return pattern_symbol(expr)
    return None


def _symbols(expr: object, found: dict[str, None]) -> None:
    """Collect the applied symbols of an object expression.

    Parameters
    ----------
    expr : object
        The expression.
    found : dict[str, None]
        The symbols so far, extended in place.
    """
    symbol = _pattern_symbol(expr)
    if symbol is not None:
        found.setdefault(symbol, None)
    for child in (
        *getattr(expr, "args", ()),
        *(
            getattr(expr, name)
            for name in ("result", "argument")
            if hasattr(expr, name)
        ),
        *getattr(expr, "components", ()),
    ):
        _symbols(child, found)


def _meaning_symbols(node: LetExprNode, found: dict[str, None]) -> None:
    """Collect the constructors a meaning applies.

    Parameters
    ----------
    node : LetExprNode
        The meaning.
    found : dict[str, None]
        The symbols so far, extended in place.
    """
    func = getattr(node, "func", None)
    if isinstance(func, str):
        found.setdefault(func, None)
    for arg in getattr(node, "args", ()):
        _meaning_symbols(arg, found)


class _SynthesisMarker:
    """Stands for a synthesized meaning until the meta phase has run."""

    PREFIX = "__lexical_synthesized_"
    """The name a marker meaning spells."""

    @classmethod
    def make(cls, index: int, line: int, col: int) -> LetExprNode:
        """A marker for one synthesis call.

        Parameters
        ----------
        index : int
            The call's position.
        line : int
            Where the call is written.
        col : int
            Where the call is written.

        Returns
        -------
        LetExprNode
            The marker.
        """
        return LetExprVar(name=f"{cls.PREFIX}{index}", line=line, col=col)

    @classmethod
    def fill(cls, meaning: LetExprNode, results: Sequence[LetExprNode]) -> LetExprNode:
        """Replace every marker of a meaning by its synthesized meaning.

        Parameters
        ----------
        meaning : LetExprNode
            The meaning.
        results : Sequence[LetExprNode]
            The synthesized meanings, by call.

        Returns
        -------
        LetExprNode
            The meaning without markers.
        """
        name = getattr(meaning, "name", None)
        if isinstance(name, str) and name.startswith(cls.PREFIX):
            return results[int(name[len(cls.PREFIX) :])]
        args = getattr(meaning, "args", None)
        if isinstance(args, tuple):
            return meaning.with_(args=tuple(cls.fill(a, results) for a in args))  # type: ignore[attr-defined]
        return meaning


__all__ = ["LexicalExpansion", "expand_lexical", "uses_lexical_surface"]
