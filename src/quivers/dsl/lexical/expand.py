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
6. specializes the rules to its lazily instantiated entries, and adds the
   chart rules of its lexical rules in chart mode;
7. for a refinement, checks that it only restricts its base and generates
   its forgetful map and the transport of the base's derived instances.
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
from quivers.dsl.lexical.lazy import (
    OPERATION_OPTIONS,
    specialize,
    specialize_guard,
    specialize_weight,
)
from quivers.dsl.lexical.lexical_rules import (
    LIFT,
    WRAPPER,
    ReadRule,
    chart_rules,
    compile_lexical_rules,
    wrap,
)
from quivers.dsl.lexical.refinement import (
    Refinement,
    check_restriction,
    inherit,
    transport_guard,
    transport_weight,
)
from quivers.dsl.lexical.semantics import SemanticTypes, judgment_systems
from quivers.dsl.lexical.synthesis import SynthesisCall, synthesize
from quivers.dsl.lexical.terms import Node, Term, Variable, from_object, render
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
    """A module with plain deductions, and the refinements it declares.

    Parameters
    ----------
    module
        The module.
    refinements
        The forgetful map of each refined deduction, by name.
    """

    module: Module = dx.field(opaque=True)
    refinements: Mapping[str, Refinement] = dx.field(opaque=True, default_factory=dict)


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
        its expansion and followed by what its refinement generates, and
        the refinements' forgetful maps.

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
        The deduction before lazy specialization: its rules (with the chart
        rules of its lexical rules) and every instance of its entries, the
        grammar a refinement of it is checked against.
    specializations
        Each specialized rule's source rule and the instance category at
        each position that takes a placeholder.
    lazy_instances
        Each placeholder atom's instances, as words and categories.
    """

    declaration: DeductionDecl = dx.field(opaque=True)
    generated: tuple[Statement, ...] = dx.field(opaque=True, default=())
    tests: tuple[TestDecl, ...] = dx.field(opaque=True, default=())
    logical: DeductionDecl | None = dx.field(opaque=True, default=None)
    specializations: Mapping[str, tuple[str, Mapping[int, Term]]] = dx.field(
        opaque=True, default_factory=dict
    )
    lazy_instances: Mapping[str, frozenset[tuple[str, Term]]] = dx.field(
        opaque=True, default_factory=dict
    )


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
            result = self._specialize_operations(self._expand(declaration))
        finally:
            self._active.pop()
        self.done[name] = result
        return result

    def _specialize_operations(self, result: _Expanded) -> _Expanded:
        """Give each rule specialized to a lazy entry its source's guard and weight.

        A guard or computed weight takes the source rule's variables, some of
        which the specialization fixed to ground categories; the specialized
        rule reads the source rule's operation as it now stands (in a
        refinement, transported to refined items) with those variables
        fixed (`specialize_guard`, `specialize_weight`).

        Parameters
        ----------
        result : _Expanded
            A deduction's expansion.

        Returns
        -------
        _Expanded
            The expansion with the specialized operations generated and named
            by the specialized rules.

        Raises
        ------
        LexicalError
            If an operation is not a computation of the module, or cannot be
            read with its variables fixed.
        """
        declaration = result.declaration
        by_name = {rule.name: rule for rule in declaration.rules}
        computations = {
            s.name: s
            for s in (*self.module.statements, *result.generated)
            if isinstance(s, QiecComputationDecl)
        }
        atoms = frozenset(declaration.atoms)
        generated: list[Statement] = []
        rules: list[SequentRule] = []
        changed = False
        for rule in declaration.rules:
            source = rule.weight_source
            if (
                source is None
                or source.rule == rule.name
                or not any(o.key in OPERATION_OPTIONS for o in rule.options)
            ):
                rules.append(rule)
                continue
            changed = True
            origin = by_name[source.rule]
            telescope = _telescope(origin, atoms)
            fixed = {
                binding.name: from_object(
                    binding.value, lambda n: n in atoms, owner=declaration.name
                )
                for binding in source.bindings
            }
            options: list[OptionEntry] = []
            for option in rule.options:
                if option.key not in OPERATION_OPTIONS:
                    options.append(option)
                    continue
                current = find_option(origin.options, option.key)
                assert current is not None and isinstance(current.value, OptionName)
                operation = computations.get(current.value.value)
                if operation is None:
                    raise LexicalError(
                        f"rule {origin.name!r}'s {option.key} "
                        f"{current.value.value!r} is not a computation of the module",
                        origin.line,
                        origin.col,
                    )
                target = f"__lexical_{rule.name}_{option.key}_{operation.name}"
                if option.key == "guard":
                    generated.append(
                        specialize_guard(
                            operation, target, telescope, fixed, declaration.name
                        )
                    )
                else:
                    text = specialize_weight(
                        operation, target, telescope, fixed, declaration.name
                    )
                    generated.extend(
                        parse("\n" * max(operation.line - 1, 0) + text).statements
                    )
                options.append(option.with_(value=OptionName(value=target)))
            rules.append(rule.with_(options=tuple(options)))
        if not changed:
            return result
        return result.with_(
            declaration=declaration.with_(rules=tuple(rules)),
            generated=(*result.generated, *generated),
        )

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
        # An instance at the start category is a goal by itself, which no
        # rule's premise reaches, so it enters the chart as an axiom; the
        # placeholder stands for the entry's other instances only.
        start = get_option_name(declaration.options, "start")
        lazy = [i for i in found if i.lazy and not _is_start(i.category, start)]
        eager = [i for i in found if not i.lazy or _is_start(i.category, start)]
        clashes = sorted(atoms & frozenset(generated_atoms))
        if clashes:
            raise LexicalError(
                f"{owner}: declares the atom {clashes[0]!r}, which is the name of "
                "an atom at feature values; rename it",
                declaration.line,
                declaration.col,
            )
        all_atoms = atoms | frozenset(generated_atoms)
        extra: tuple[SequentRule, ...] = ()
        if charted:
            _check_charted(rules, lambda n: n in all_atoms, owner)
            if lazy:
                _check_charted(_unwrapped(charted), lambda n: n in all_atoms, owner)
            extra = chart_rules(charted)
            generated_atoms.append(WRAPPER)
            for rule in extra:
                sources[rule.name] = rule.name
        logical_rules = (*rules, *extra)
        logical_entries = tuple((wrap(i) if charted else i).entry() for i in found)
        # A grammar normalized per left-hand side reads each consumed
        # instance's production, which is its word's, so each word has a
        # placeholder of its own.
        normalized = _normalized(declaration)
        ordinary = specialize(
            lazy, rules, lambda n: n in all_atoms, owner, per_word=normalized
        )
        lexical_wrapped = specialize(
            lazy,
            [r for r in extra if r.name != LIFT],
            lambda n: n in all_atoms,
            owner,
            wrapper=WRAPPER,
            suffix="lazy_lexical",
            per_word=normalized,
        )
        specialized = (*ordinary.rules, *lexical_wrapped.rules)
        specializations = {
            rule.name: (
                rule.weight_source.rule if rule.weight_source is not None else "",
                {
                    **ordinary.instances,
                    **lexical_wrapped.instances,
                }[rule.name],
            )
            for rule in specialized
        }
        for rule in specialized:
            sources[rule.name] = sources.get(
                getattr(rule.weight_source, "rule", rule.name), rule.name
            )
        placeholders = ordinary.placeholders
        lazy_instances: dict[str, set[tuple[str, Term]]] = {}
        for instance in lazy:
            for found_placeholder in placeholders:
                if (
                    found_placeholder.source == instance.source
                    and found_placeholder.word == instance.word
                    and found_placeholder.weights == instance.weights
                    and found_placeholder.meaning == instance.meaning
                ):
                    head = getattr(found_placeholder.category, "head", "")
                    lazy_instances.setdefault(head, set()).add(
                        (instance.word, instance.category)
                    )
        generated_atoms.extend(
            getattr(p.category, "head", "")
            for p in placeholders
            if isinstance(p.category, Node)
        )
        lexicon = [*eager, *placeholders]
        if charted:
            lexicon = [wrap(i) for i in lexicon]
        entries = [i.entry() for i in lexicon]
        if normalized and lazy:
            # Each instance is a production of its category, which the
            # rules that consume its placeholder read; it is no axiom.
            positions: dict[tuple[str, str, str], int] = {}
            for instance, name in zip(lazy, ordinary.names, strict=True):
                positions[(name, instance.word, render(instance.category))] = len(
                    entries
                )
                entries.append(
                    (wrap(instance) if charted else instance)
                    .entry()
                    .with_(stands_for=name)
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
                if rule.weight_source is not None
                else rule
                for rule in specialized
            )
        rules = (*rules, *extra, *specialized)
        entries = tuple(entries)
        # A feature value names a feature of an atom and nothing else, so it
        # is no atom of the expanded deduction unless a rule or a meaning
        # still mentions it.
        mentioned: dict[str, None] = {}
        for rule in rules:
            for expr in (*rule.premises, rule.conclusion):
                _symbols(expr, mentioned)
        for entry in entries:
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
            lexicon=entries,
            category_sets=(),
            semantics=None,
            templates=(),
            lexical_rules=(),
            features=(),
            refines="",
        )
        logical = plain.with_(rules=logical_rules, lexicon=logical_entries)
        frozen_instances = {k: frozenset(v) for k, v in lazy_instances.items()}
        if refinement is None or base is None:
            return _Expanded(
                declaration=plain,
                logical=logical,
                specializations=specializations,
                lazy_instances=frozen_instances,
            )
        base_expanded = (
            self.expanded(base.name)
            if base_written is not None and uses_lexical_surface(base_written)
            else _Expanded(declaration=base, logical=base)
        )
        base_logical = base_expanded.logical or base
        images = check_restriction(
            refinement,
            logical_rules,
            logical_entries,
            base_logical,
            lambda n: n in plain_atoms,
            lambda n, a=frozenset(base_logical.atoms): n in a,
            sources,
        )
        refinement = refinement.with_(
            atom_images={
                **refinement.atom_images,
                **_placeholder_images(
                    frozen_instances, base_expanded.lazy_instances, refinement, owner
                ),
            }
        )
        images.update(
            _specialized_images(
                specializations,
                base_expanded.specializations,
                images,
                refinement,
                owner,
            )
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
            specializations=specializations,
            lazy_instances=frozen_instances,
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
        weighted: set[str] = set()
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
            if reads:
                weighted.add(rule.name)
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
        final: list[SequentRule] = []
        for rule in rewritten:
            source = rule.weight_source
            if source is not None and not source.deduction and source.rule in weighted:
                rule = rule.with_(
                    weight_source=source.with_(deduction=base.name, images=images)
                )
            final.append(rule)
        return plain.with_(rules=tuple(final)), tuple(generated)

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


def _placeholder_images(
    refined: Mapping[str, frozenset[tuple[str, Term]]],
    base: Mapping[str, frozenset[tuple[str, Term]]],
    refinement: Refinement,
    owner: str,
) -> dict[str, str]:
    """The base placeholder each placeholder of a refinement forgets to.

    A placeholder stands for its instances, so it forgets to the base
    placeholder that stands for their images. When the base instantiates
    the corresponding entry bounded, no base item stands for the instances
    at once, and the forgetful map has no image for the placeholder.

    Parameters
    ----------
    refined : Mapping[str, frozenset[tuple[str, Term]]]
        Each placeholder of the refinement and its instances.
    base : Mapping[str, frozenset[tuple[str, Term]]]
        Each placeholder of the base and its instances.
    refinement : Refinement
        The forgetful map on atoms.
    owner : str
        The refinement, for diagnostics.

    Returns
    -------
    dict[str, str]
        Each refined placeholder's image.

    Raises
    ------
    LexicalError
        If no base placeholder stands for a placeholder's instances.
    """
    images: dict[str, str] = {}
    for name, held_instances in sorted(refined.items()):
        forgotten = {
            (word, refinement.forget(category)) for word, category in held_instances
        }
        candidates = sorted(q for q, held in base.items() if forgotten <= held)
        if not candidates:
            word = sorted(held_instances, key=lambda item: item[0])[0][0]
            raise LexicalError(
                f"{owner}: instantiates the entry for {word!r} lazily, and "
                f"{refinement.base!r} instantiates the entry it refines bounded: no "
                "item of the base stands for the uninstantiated instances at once, "
                "so the forgetful map has no image for the refinement's placeholder; "
                "instantiate the two entries alike"
            )
        images[name] = candidates[0]
    return images


def _specialized_images(
    refined: Mapping[str, tuple[str, Mapping[int, Term]]],
    base: Mapping[str, tuple[str, Mapping[int, Term]]],
    images: Mapping[str, str],
    refinement: Refinement,
    owner: str,
) -> dict[str, str]:
    """The base rule each specialized rule of a refinement forgets to.

    A rule specialized at instances forgets to the base's specialization of
    its source's image at the images of those instances.

    Parameters
    ----------
    refined : Mapping[str, tuple[str, Mapping[int, Term]]]
        Each specialized rule of the refinement, its source, and its
        instances by position.
    base : Mapping[str, tuple[str, Mapping[int, Term]]]
        The same for the base.
    images : Mapping[str, str]
        Each refined rule's base rule.
    refinement : Refinement
        The forgetful map on atoms.
    owner : str
        The refinement, for diagnostics.

    Returns
    -------
    dict[str, str]
        Each specialized rule's base rule.

    Raises
    ------
    LexicalError
        If the base has no such specialization.
    """
    found: dict[str, str] = {}
    for name, (source, at) in refined.items():
        target = (
            images.get(source, source),
            {position: refinement.forget(c) for position, c in at.items()},
        )
        matches = [
            rule
            for rule, (base_source, held) in sorted(base.items())
            if (base_source, dict(held)) == target
        ]
        if not matches:
            raise LexicalError(
                f"{owner}: rule {name!r}, rule {source!r} specialized to lazily "
                f"instantiated instances, has no counterpart among "
                f"{refinement.base!r}'s specializations of {target[0]!r}"
            )
        found[name] = matches[0]
    return found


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


def _telescope(rule: SequentRule, atoms: frozenset[str]) -> tuple[str, ...]:
    """A rule's variables in the order its operations take them.

    Parameters
    ----------
    rule : SequentRule
        The rule.
    atoms : frozenset[str]
        The deduction's atoms.

    Returns
    -------
    tuple[str, ...]
        Each variable at its first occurrence, premises first, left to right.
    """
    order: dict[str, None] = {}

    def walk(term: Term) -> None:
        if isinstance(term, Variable):
            order.setdefault(term.name, None)
            return
        assert isinstance(term, Node)
        for argument in term.args:
            walk(argument)

    for expr in (*rule.premises, rule.conclusion):
        walk(from_object(expr, lambda n: n in atoms, owner=rule.name))
    return tuple(order)


def _is_start(category: Term, start: str | None) -> bool:
    """Whether a category is a deduction's start atom.

    Parameters
    ----------
    category : Term
        A ground category.
    start : str | None
        The deduction's ``start``, if declared.

    Returns
    -------
    bool
        Whether the category is that atom.
    """
    return (
        start is not None
        and isinstance(category, Node)
        and category.head == start
        and not category.args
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
