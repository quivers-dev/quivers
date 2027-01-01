"""Bidirectional elaboration of QIEC values and pattern matches.

Mixed into the QIEC elaborator, this module elaborates:

- constructor applications, where a constructor is an ordinary name. In
  checking mode the expected type selects the family and fixes its static
  arguments; in synthesis mode a name declared by one family selects it,
  and the static arguments are inferred by unification over the
  constructor's telescope. A name two families declare is refused with
  every candidate unless qualified (``F.c``) or checked against a type;
- annotations ``(e : T)``, which check ``e`` against ``T``;
- ``case`` and destructuring ``let``: patterns are resolved against the
  scrutinee's type, checked for coverage and redundancy, compiled to a
  decision tree, and lowered to the core's one-level ``case`` and ``if``.

Nothing here adds a core term. Branch bodies the decision tree would copy
are lowered once each, behind a generated selector family: the tree
returns the selected branch and its bindings as a value, and one flat
``case`` over that value runs the body.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, cast

import didactic.api as dx

from quivers._values import OPAQUE_BY_IDENTITY, OPAQUE_BY_VALUE, ValueModel
from quivers.dsl import ast_nodes as surface
from quivers.dsl._symbol_families import (
    declare_index_constructor_families,
    symbol_family,
)
from quivers.dsl.pure_builtins import HOST_ONLY_BUILTINS, PURE_BUILTINS
from quivers.dsl.static_arguments import value_as_static
from quivers.dsl.patterns.coverage import Clause, Redundancy, check_coverage
from quivers.dsl.patterns.decision import (
    DecisionTree,
    Leaf,
    Occurrence,
    Switch,
    ValueBinding,
    compile_match,
    leaf_counts,
    parse_step,
    step,
)
from quivers.dsl.patterns.resolution import (
    PatternError,
    PatternResolver,
    RAlternative,
    RAs,
    RBinder,
    RLiteral,
    ROr,
    RVariable,
    RWildcard,
    ResolvedPattern,
)
from quivers.dsl.patterns.statics import (
    StaticVariable,
    abstract,
    binder_for,
    free_statics,
)
from quivers.dsl.patterns.structures import (
    Alternative,
    FamilyStructure,
    MatchStructure,
    structure_of,
)
from quivers.dsl.patterns.unification import (
    Solution,
    apply,
    metavariables,
    unify,
    unsolved,
)
from quivers.qiec.phrases import (
    Mention,
    joined,
    mention_name,
    mention_static,
    mention_type,
    phrase,
)
from quivers.qiec.checking import (
    CheckContext,
    ComputationSignature,
    KernelError,
    infer_computation,
)
from quivers.qiec.coverage import (
    IndexEquation,
    apply_unifier,
    constructor_skolems,
    given_equations,
    solve_equations,
)
from quivers.qiec.declarations import ConstructorDecl, FamilyDecl, FieldDef
from quivers.qiec.identifiers import (
    ConstructorId,
    FamilyId,
    StaticScopeId,
    StaticVariableId,
)
from quivers.qiec.kinds import IndexBinder, Telescope, TelescopeBinder
from quivers.qiec.names import (
    MEMBER_SEPARATOR,
    module_qualified,
    split_member,
    split_module,
    value_reading,
    declaration_of,
)
from quivers.qiec.substitution import (
    StaticSubstitution,
    instantiate_telescope,
    substitute_static,
    substitute_type,
)
from quivers.qiec.terms import (
    Bind,
    Case,
    CaseBranch,
    CaseMotive,
    Computation,
    ConstructorValue,
    If,
    LiteralValue,
    Local,
    Ordinal,
    Return,
    Value,
    Var,
)
from quivers.qiec.types import (
    BOOL,
    INT,
    REAL,
    STRING,
    UNIT,
    EffectVariable,
    IndexVariable,
    StaticArgument,
    TypeApplication,
    TypeExpr,
    TypeVariable,
    fin_extent,
)

if TYPE_CHECKING:
    from quivers.dsl.qiec_lowering import _Elaborator


class _MatchClause(ValueModel):
    """One clause of a match as the elaborator sees it.

    Parameters
    ----------
    pattern
        The authored pattern.
    guard
        The authored guard, or ``None``.
    body
        The authored body.
    node
        The authored branch or binding, blamed on failure.
    """

    pattern: surface.QiecPattern
    guard: surface.LetExprNode | None = None
    body: surface.QiecComputation
    node: object = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


class _Arm(ValueModel):
    """What a selector-mode leaf passes to its clause's body.

    Parameters
    ----------
    names
        The value names the clause binds, in a fixed order.
    types
        Their types at the leaf.
    statics
        The static names the clause binds and the static each denotes at
        the leaf.
    minted
        The statics minted inside the selected region that the payload or
        the static names mention, in order; they become the arm
        constructor's telescope.
    """

    names: tuple[str, ...]
    types: tuple[TypeExpr, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    statics: tuple[tuple[str, StaticArgument], ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    minted: tuple[StaticVariable, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    alternatives: tuple[tuple[str, TelescopeBinder], ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )


class _Selector(ValueModel):
    """A generated family carrying a decision tree's result to the bodies.

    Parameters
    ----------
    family
        The family.
    constructors
        Its constructors, by arm.
    parameters
        The statics the family is applied to.
    """

    family: FamilyDecl = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    constructors: dict[int, ConstructorDecl] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    parameters: tuple[StaticArgument, ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )

    @property
    def type(self) -> TypeApplication:
        """The family at its parameters.

        Returns
        -------
        TypeApplication
            The selector's type.
        """
        return TypeApplication(
            constructor=self.family.type_constructor, arguments=self.parameters
        )


class _Region(ValueModel):
    """How the leaves of one part of a tree are lowered.

    Parameters
    ----------
    select
        Whether leaves return a selector value rather than run bodies.
    arms
        In selector mode, what each leaf passed, by clause.
    minted
        The identities of the statics minted inside the region.
    selector
        In the second pass of selector mode, the selector built from the
        first pass.
    start
        The index equations in force where the region begins.
    unshareable
        Marked when a leaf's equations constrain a static variable that
        outlives the region, which a selector value could not carry.
    """

    select: bool = False
    arms: dict[int, _Arm] = dx.field(
        default_factory=dict, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    minted: set[object] = dx.field(
        default_factory=set, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    selector: _Selector | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_VALUE
    )
    start: tuple[IndexEquation, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    unshareable: list[bool] = dx.field(
        default_factory=list, opaque=True, extras=OPAQUE_BY_IDENTITY
    )


class _StageInput(ValueModel):
    """One alternative of a staged family test.

    Parameters
    ----------
    alternative
        The alternative.
    constructor
        Its constructor.
    scope
        The first ``case``'s branch scope for it.
    skolems
        That branch's skolems.
    types
        Its field types at those skolems.
    refined
        The field types with the branch's index equations solved.
    kept
        The skolems the equations leave unsolved.
    unifier
        The solution of the branch's equations with the enclosing ones.
    """

    alternative: Alternative
    constructor: ConstructorDecl = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    scope: StaticScopeId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    skolems: tuple[StaticArgument, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    types: tuple[TypeExpr, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    refined: tuple[TypeExpr, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    kept: tuple[StaticArgument, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    unifier: StaticSubstitution = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


class _Env(ValueModel):
    """What lowering a node of a decision tree needs.

    Parameters
    ----------
    values
        The value at each occurrence reached.
    types
        The type of each occurrence reached.
    skolems
        The statics each tested alternative binds, by occurrence and key.
    alternatives
        The alternative tested at an occurrence, by occurrence and key.
    context
        The value bindings in scope.
    scope
        The static binders in scope.
    static_bindings
        Authored static names in scope and the statics they denote.
    expected
        The type the region's bodies produce, when known.
    prebound
        Names already bound to the value they denote, by a field local
        named after them.
    """

    values: dict[Occurrence, Value] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    types: dict[Occurrence, TypeExpr] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    skolems: dict[tuple[Occurrence, str], tuple[StaticArgument, ...]] = dx.field(
        default_factory=dict, opaque=True, extras=OPAQUE_BY_VALUE
    )
    alternatives: dict[tuple[Occurrence, str], Alternative] = dx.field(
        default_factory=dict, opaque=True, extras=OPAQUE_BY_VALUE
    )
    context: CheckContext = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    scope: Telescope = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    static_bindings: dict[str, StaticArgument] = dx.field(
        default_factory=dict, opaque=True, extras=OPAQUE_BY_VALUE
    )
    expected: TypeExpr | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_VALUE
    )
    prebound: frozenset[str] = frozenset()

    def moved(
        self,
        *,
        values: dict[Occurrence, Value] | None = None,
        types: dict[Occurrence, TypeExpr] | None = None,
        skolems: dict[tuple[Occurrence, str], tuple[StaticArgument, ...]] | None = None,
        alternatives: dict[tuple[Occurrence, str], Alternative] | None = None,
        context: CheckContext | None = None,
        prebound: frozenset[str] | None = None,
    ) -> _Env:
        """This environment with some of its parts replaced.

        Parameters
        ----------
        values : dict[Occurrence, Value] or None
            New occurrence values, or ``None`` to keep these.
        types : dict[Occurrence, TypeExpr] or None
            New occurrence types.
        skolems : dict[tuple[Occurrence, str], tuple[StaticArgument, ...]] or None
            New skolems.
        alternatives : dict[tuple[Occurrence, str], Alternative] or None
            New tested alternatives.
        context : CheckContext or None
            A new context.
        prebound : frozenset[str] or None
            New prebound names.

        Returns
        -------
        _Env
            The new environment; the expected type, scope, and static
            bindings are kept.
        """
        return _Env(
            values=self.values if values is None else values,
            types=self.types if types is None else types,
            skolems=self.skolems if skolems is None else skolems,
            alternatives=self.alternatives if alternatives is None else alternatives,
            context=self.context if context is None else context,
            scope=self.scope,
            static_bindings=self.static_bindings,
            expected=self.expected,
            prebound=self.prebound if prebound is None else prebound,
        )


class _Match(ValueModel):
    """One match being lowered.

    Parameters
    ----------
    tree
        Its decision tree.
    clauses
        Its clauses.
    resolved
        Each clause's resolved pattern.
    path
        The match's structural path.
    shared
        The nodes lowered once although several edges reach them.
    node
        The authored match, blamed on failure.
    """

    tree: DecisionTree
    clauses: tuple[_MatchClause, ...]
    resolved: tuple[ResolvedPattern, ...]
    path: tuple[str | int, ...]
    shared: frozenset[int]
    node: object = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


def _constructor_fold(
    structure: MatchStructure,
    clauses: tuple[_MatchClause, ...],
    patterns: list[ResolvedPattern],
) -> bool:
    """Recognize one flat arm per constructor of a nonindexed family.

    A structural fold maps even a constructor with an empty field. Its arm
    is vacuous until the field's sort acquires inhabitants in an extension.
    Each arm must still typecheck. Indexed, nested, repeated and guarded
    patterns are subject to the ordinary redundancy check.
    """
    if not isinstance(structure, FamilyStructure) or structure.family.indices:
        return False
    if len(patterns) != len(structure.constructors) or any(
        c.telescope for c in structure.constructors
    ):
        return False
    keys = set()
    for clause, pattern in zip(clauses, patterns, strict=True):
        if clause.guard is not None or not isinstance(pattern, RAlternative):
            return False
        if pattern.statics or any(
            not isinstance(arg, RVariable | RWildcard) for arg in pattern.arguments
        ):
            return False
        keys.add(pattern.alternative.key)
    return keys == {str(c.id) for c in structure.constructors}


class _PatternElaboration:
    """Value and pattern elaboration, mixed into the QIEC elaborator."""

    # ------------------------------------------------------------------
    # tables

    def _pattern_synonyms(
        self: _Elaborator,
    ) -> dict[str, surface.QiecPatternSynonymDecl]:
        """The module's pattern synonyms, by name.

        Returns
        -------
        dict[str, surface.QiecPatternSynonymDecl]
            The synonyms.

        Raises
        ------
        QiecDiagnosticError
            If two synonyms share a name, a synonym repeats a parameter,
            or a parameter does not occur in its definition.
        """
        cached = self._synonym_table
        if cached is not None:
            return cached
        table: dict[str, surface.QiecPatternSynonymDecl] = {}
        for statement in self.statements:
            if not isinstance(statement, surface.QiecPatternSynonymDecl):
                continue
            if statement.name in table:
                self._fail(
                    statement,
                    f"duplicate pattern synonym {statement.name!r}",
                    code="qiec-pattern",
                )
            if len(set(statement.parameters)) != len(statement.parameters):
                self._fail(
                    statement,
                    f"pattern synonym {statement.name!r} repeats a parameter",
                    code="qiec-pattern",
                )
            mentioned = _pattern_names(statement.pattern)
            for parameter in statement.parameters:
                if parameter not in mentioned:
                    self._fail(
                        statement,
                        f"pattern synonym {statement.name!r} never uses its "
                        f"parameter {parameter!r}",
                        code="qiec-pattern",
                    )
            table[statement.name] = statement
        self._synonym_table = table
        return table

    def _structure(
        self: _Elaborator, type_: TypeExpr, assumptions: tuple[IndexEquation, ...] = ()
    ) -> MatchStructure:
        """The matching structure of a type in this module.

        Parameters
        ----------
        type_ : TypeExpr
            The type.
        assumptions : tuple[IndexEquation, ...]
            The index equations in force where the type is matched.

        Returns
        -------
        MatchStructure
            Its structure.
        """
        return structure_of(
            type_, self.registry, self.constructor_bindings, assumptions
        )

    def _check_pattern_vocabularies(
        self: _Elaborator, pattern: ResolvedPattern
    ) -> None:
        """Refuse a literal sub-pattern outside the vocabulary of its field.

        A branch on a value a field's vocabulary excludes never matches, so
        it is refused where the literal is written, as a literal outside
        the vocabulary is where a value is built.

        Parameters
        ----------
        pattern : ResolvedPattern
            A resolved case pattern.

        Raises
        ------
        QiecDiagnosticError
            If a literal argument of a syntax constructor lies outside the
            vocabulary of its field.
        """
        if isinstance(pattern, ROr):
            for alternative in pattern.alternatives:
                self._check_pattern_vocabularies(alternative)
            return
        if isinstance(pattern, RAs):
            self._check_pattern_vocabularies(pattern.pattern)
            return
        if isinstance(pattern, RBinder):
            self._check_pattern_vocabularies(pattern.body)
            return
        if not isinstance(pattern, RAlternative):
            return
        checked = next(
            (
                (constructor, families)
                for constructor, families in self.vocabulary_checks.items()
                if str(constructor) == pattern.alternative.key
            ),
            None,
        )
        for position, argument in enumerate(pattern.arguments):
            if checked is not None and isinstance(argument, RLiteral):
                refusal = checked[1].field_refusal(checked[0], position, argument.value)
                if refusal is not None:
                    self._fail(
                        argument,
                        f"field {position + 1} of {pattern.alternative.name!r}: "
                        f"{refusal}, so the branch never matches",
                        code="qiec-pattern",
                    )
            self._check_pattern_vocabularies(argument)

    def _resolver(self: _Elaborator) -> PatternResolver:
        """The pattern resolver of this module.

        Returns
        -------
        PatternResolver
            A resolver over the module's structures and synonyms.
        """
        return PatternResolver(
            structure_of=self._structure, synonyms=self._pattern_synonyms()
        )

    def _constructor_candidates(
        self: _Elaborator, name: str
    ) -> tuple[ConstructorDecl, ...]:
        """The constructors a value-position name may denote.

        Parameters
        ----------
        name : str
            A bare constructor name, or one qualified by its family as
            ``F.c``.

        Returns
        -------
        tuple[ConstructorDecl, ...]
            Every constructor whose name is the entire name, in declaration
            order. Only when there is none is a dotted name read as a
            family-qualified ``F.c``: the constructor of family ``F`` named
            ``c`` in ``F``'s module.
        """
        declare_index_constructor_families(self, name)
        found: list[ConstructorDecl] = []
        for constructor in self.constructors.values():
            if constructor.name == name and constructor not in found:
                found.append(constructor)
        parts = split_member(name)
        if found or parts is None:
            return tuple(found)
        family_name, bare = parts
        family = self.families.get(family_name)
        if family is None:
            symbols = symbol_family(self, family_name)
            if symbols is None:
                return ()
            # a symbol of an enumerated object, `Sigma.a` or `Sigma."tʃ"`,
            # read through any object declared as it
            target = f"{symbols.name}{MEMBER_SEPARATOR}{bare}"
            return tuple(
                constructor
                for constructor in self.constructors.values()
                if constructor.name == target and constructor.family == symbols.id
            )
        module, _ = split_module(family_name)
        target = bare if module is None else module_qualified(module, bare)
        return tuple(
            constructor
            for constructor in self.constructors.values()
            if constructor.name == target and constructor.family == family.id
        )

    def _names_constructor(self: _Elaborator, name: str) -> bool:
        """Whether a value-position name may denote a constructor.

        Parameters
        ----------
        name : str
            The name.

        Returns
        -------
        bool
            Whether `_constructor_candidates` finds one, which
            `quivers.qiec.names.value_reading` reads before a computation.
        """
        return bool(self._constructor_candidates(name))

    def _value_computation(
        self: _Elaborator, name: str, context: CheckContext | None
    ) -> ComputationSignature | None:
        """The computation a name written where a value is read denotes.

        Parameters
        ----------
        name : str
            The name.
        context : CheckContext | None
            The value bindings in scope, when a typing context is available.

        Returns
        -------
        ComputationSignature | None
            The computation's signature when `value_reading` reads the name
            as one: no local binder and no constructor has the name.
        """
        reading = value_reading(
            local=context is not None and context.local_type(name) is not None,
            constructor=self._names_constructor(name),
            computation=name in self.computation_signatures,
        )
        return self.computation_signatures[name] if reading == "computation" else None

    def _names_a_constant(self: _Elaborator, name: str) -> bool:
        """Whether a free name in an expression denotes a value of its own.

        A name a program reads without binding is one of its inputs, unless
        the name is a constructor or a pattern synonym, or names a
        computation, which is a function value wherever a function is
        expected, as an argument to another computation is.

        Parameters
        ----------
        name : str
            The name.

        Returns
        -------
        bool
            True when the name is a constructor, a pattern synonym, or a
            computation.
        """
        return (
            bool(self._constructor_candidates(name))
            or name in self._pattern_synonyms()
            or name in self.computation_signatures
        )

    def _names_family_type(self: _Elaborator, type_: TypeApplication) -> bool:
        """Whether a type application applies a registered family.

        Parameters
        ----------
        type_ : TypeApplication
            The application, possibly mentioning metavariables.

        Returns
        -------
        bool
            True when its constructor is a family's type constructor.
        """
        return self.registry.family_by_type_id(type_.constructor.id) is not None

    def _family_by_id(self: _Elaborator, family: FamilyId) -> FamilyDecl:
        """A registered family by identity.

        Parameters
        ----------
        family : FamilyId
            The identity.

        Returns
        -------
        FamilyDecl
            The family.
        """
        return self.registry.families[family]

    # ------------------------------------------------------------------
    # values

    def _lower_constructor_application(
        self: _Elaborator,
        authored: surface.LetExprNode,
        name: str,
        candidates: tuple[ConstructorDecl, ...],
        statics: tuple[surface.QiecStaticArgument, ...] | None,
        fields: tuple[surface.LetExprNode, ...],
        scope: Telescope,
        context: CheckContext,
        static_bindings: Mapping[str, StaticArgument] | None,
        path: tuple[str | int, ...],
        expected: TypeExpr | None,
    ) -> Value:
        """Elaborate a constructor applied to fields.

        Parameters
        ----------
        authored : surface.LetExprNode
            The application, blamed on failure.
        name : str
            The name written.
        candidates : tuple[ConstructorDecl, ...]
            The constructors the name may denote.
        statics : tuple[surface.QiecStaticArgument, ...] or None
            Explicit static arguments (the family's parameters, then the
            constructor's own telescope), or ``None`` to infer them.
        fields : tuple[surface.LetExprNode, ...]
            The field values.
        scope : Telescope
            Static binders in scope.
        context : CheckContext
            Value bindings in scope.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case.
        path : tuple[str | int, ...]
            Structural path.
        expected : TypeExpr or None
            The type checked against, or ``None`` in synthesis mode.

        Returns
        -------
        Value
            The constructor value.

        Raises
        ------
        QiecDiagnosticError
            If the name is ambiguous, no candidate builds the expected
            type, the static or field counts are wrong, an inferred static
            argument conflicts with an explicit one or with the expected
            type, a field does not check, or a static argument cannot be
            inferred.
        """
        # a generated constructor whose declared property refuses it (the
        # text reading of an alphabet that is not uniquely decodable)
        # names the property where it is applied
        for candidate in candidates:
            refusal = self.refused_constructors.get(candidate.id)
            if refusal is not None:
                self._fail(authored, refusal, code="qiec-relation-word")
        # Inside a branch, types are read under the index equations the
        # branch established, as the checker reads them.
        givens = given_equations(context.givens)
        unifier = solve_equations(givens) if givens else None

        def normal(term: StaticArgument) -> StaticArgument:
            """A term under the branch's index equations.

            Parameters
            ----------
            term : StaticArgument
                The term.

            Returns
            -------
            StaticArgument
                The term with the equations' unifier applied.
            """
            return term if unifier is None else apply_unifier(term, unifier)

        if expected is not None:
            expected = cast(TypeExpr, normal(expected))
        constructor = self._select_constructor(authored, name, candidates, expected)
        family = self._family_by_id(constructor.family)
        binders = (*family.parameters, *constructor.telescope)
        if len(fields) != len(constructor.fields):
            self._fail(
                authored,
                f"constructor {constructor.name!r} takes {len(constructor.fields)} "
                f"field(s), got {len(fields)}",
                code="qiec-call-arity",
            )
        metas = metavariables(
            binders,
            f"{constructor.name}@{getattr(authored, 'line', 0)}:"
            f"{getattr(authored, 'col', 0)}:{len(path)}.",
        )
        solution: Solution = {}
        explicit: dict[str, StaticArgument] = {}
        if statics is not None:
            if len(statics) != len(binders):
                self._fail(
                    authored,
                    f"constructor {constructor.name!r} expects {len(binders)} "
                    "static arguments",
                    code="qiec-call-arity",
                )
            for argument, binder, meta in zip(statics, binders, metas, strict=True):
                lowered = self._lower_static_argument(
                    argument, binder, scope, static_bindings
                )
                explicit[_name_of(meta)] = lowered
        meta_substitution = instantiate_telescope(binders, metas)
        result_type = TypeApplication(
            constructor=family.type_constructor,
            arguments=(
                *metas[: len(family.parameters)],
                *(
                    substitute_static(index, meta_substitution)
                    for index in constructor.result_indices
                ),
            ),
        )
        if expected is not None and not unify(result_type, expected, solution):
            self._fail(
                authored,
                phrase(
                    "constructor ",
                    mention_name(constructor.name, quoted=True),
                    " builds ",
                    *_render_partial(apply(result_type, solution)),
                    ", but ",
                    mention_static(expected),
                    " is expected",
                ),
                code="qiec-index",
            )
        for meta_name, value in explicit.items():
            inferred = solution.get(meta_name)
            if inferred is not None and normal(apply(inferred, solution)) != normal(
                value
            ):
                binder = binders[[_name_of(m) for m in metas].index(meta_name)]
                self._fail(
                    authored,
                    phrase(
                        f"static argument {binder.name!r} of constructor "
                        f"{constructor.name!r} is given as ",
                        mention_static(value),
                        " but inferred as ",
                        mention_static(apply(inferred, solution)),
                        " from the expected type ",
                        mention_static(cast(TypeExpr, expected)),
                    ),
                    code="qiec-index",
                )
            solution[meta_name] = value
        lowered_fields: list[Value] = []
        for position, (field_source, definition) in enumerate(
            zip(fields, constructor.fields, strict=True)
        ):
            declared = substitute_type(definition.type, meta_substitution)
            current = cast(TypeExpr, apply(declared, solution))
            ground = not unsolved(current)
            # A partly solved family type still selects the family of a
            # constructor written in the field, whose own unification then
            # fixes the rest; any other partly solved type is no hint.
            hint = (
                current
                if ground
                or isinstance(current, TypeApplication)
                and self._names_family_type(current)
                else None
            )
            value = self._lower_value(
                field_source,
                scope,
                context,
                static_bindings,
                (*path, position),
                hint,
            )
            actual = cast(
                TypeExpr, normal(self._value_type(value, context, field_source))
            )
            if not unify(cast(TypeExpr, normal(current)), actual, solution):
                self._fail(
                    field_source,
                    phrase(
                        f"field {position + 1} of {constructor.name!r} has type ",
                        mention_static(actual),
                        ", expected ",
                        mention_static(cast(TypeExpr, apply(current, solution))),
                    ),
                    code="qiec-index",
                )
            vocabulary = self.vocabulary_checks.get(constructor.id)
            if (
                vocabulary is not None
                and isinstance(value, LiteralValue)
                and isinstance(value.value, str | int | float)
            ):
                refusal = vocabulary.field_refusal(
                    constructor.id, position, value.value
                )
                if refusal is not None:
                    self._fail(
                        field_source,
                        f"field {position + 1} of {constructor.name!r}: {refusal}",
                        code="qiec-index",
                    )
            lowered_fields.append(value)
        arguments: list[StaticArgument] = []
        for binder, meta in zip(binders, metas, strict=True):
            solved = apply(meta, solution)
            if unsolved(solved):
                written = f"{constructor.name}[...]({'...' if fields else ''})"
                bare = (
                    ""
                    if fields
                    else "; the parentheses can be left out when each argument "
                    "also reads as a value, as a type's name does"
                )
                self._fail(
                    authored,
                    f"cannot infer static argument {binder.name!r} of constructor "
                    f"{constructor.name!r}; annotate the value as (e : T) or write "
                    f"{written} with its static arguments between the brackets{bare}",
                    code="qiec-index",
                )
            arguments.append(solved)
        substitution = instantiate_telescope(binders, tuple(arguments))
        return ConstructorValue(
            constructor=constructor.id,
            static_arguments=tuple(arguments),
            fields=tuple(lowered_fields),
            result_type=TypeApplication(
                constructor=family.type_constructor,
                arguments=(
                    *arguments[: len(family.parameters)],
                    *(
                        substitute_static(index, substitution)
                        for index in constructor.result_indices
                    ),
                ),
            ),
        )

    def _select_constructor(
        self: _Elaborator,
        authored: surface.LetExprNode,
        name: str,
        candidates: tuple[ConstructorDecl, ...],
        expected: TypeExpr | None,
    ) -> ConstructorDecl:
        """Choose the constructor a name denotes, never by guessing.

        Parameters
        ----------
        authored : surface.LetExprNode
            The application, blamed on failure.
        name : str
            The name written.
        candidates : tuple[ConstructorDecl, ...]
            The constructors of that name.
        expected : TypeExpr or None
            The type checked against.

        Returns
        -------
        ConstructorDecl
            The one candidate the expected type selects, or the only
            candidate in synthesis mode.

        Raises
        ------
        QiecDiagnosticError
            If the expected type selects none of them, or the name is
            ambiguous where it is used.
        """
        if expected is not None and isinstance(expected, TypeApplication):
            selected = tuple(
                candidate
                for candidate in candidates
                if self._family_by_id(candidate.family).type_constructor.id
                == expected.constructor.id
            )
            if len(selected) == 1:
                return selected[0]
            if not selected and len(candidates) == 1:
                family = self._family_by_id(candidates[0].family)
                self._fail(
                    authored,
                    phrase(
                        "constructor ",
                        mention_name(name, quoted=True),
                        " builds ",
                        mention_name(family.name),
                        ", but ",
                        mention_type(expected),
                        " is expected",
                    ),
                    code="qiec-index",
                    operand=expected,
                )
        if len(candidates) == 1:
            return candidates[0]
        listing = ", ".join(
            f"{self._family_by_id(candidate.family).name}.{candidate.name}"
            for candidate in candidates
        )
        where_pieces = (
            ("where no type is expected",)
            if expected is None
            else ("against ", mention_static(expected))
        )
        self._fail(
            authored,
            phrase(
                f"constructor {name!r} is ambiguous ",
                *where_pieces,
                ": it is declared as "
                f"{listing}; qualify it or annotate the value as (e : T)",
            ),
            code="qiec-ambiguous",
        )

    def _lower_annotated_value(
        self: _Elaborator,
        authored: surface.QiecAnnotatedValue,
        scope: Telescope,
        context: CheckContext,
        static_bindings: Mapping[str, StaticArgument] | None,
        path: tuple[str | int, ...],
        expected: TypeExpr | None,
    ) -> Value:
        """Elaborate ``(e : T)`` by checking ``e`` against ``T``.

        Parameters
        ----------
        authored : surface.QiecAnnotatedValue
            The annotation.
        scope : Telescope
            Static binders in scope.
        context : CheckContext
            Value bindings in scope.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case.
        path : tuple[str | int, ...]
            Structural path.
        expected : TypeExpr or None
            The type the position expects, which must equal ``T``.

        Returns
        -------
        Value
            The value, of type ``T``.

        Raises
        ------
        QiecDiagnosticError
            If ``e`` does not have type ``T``, or ``T`` is not what the
            position expects.
        """
        annotated = self._lower_type(authored.type_expr, scope, static_bindings)
        value = self._lower_value(
            authored.value, scope, context, static_bindings, path, annotated
        )
        actual = self._value_type(value, context, authored.value)
        if actual != annotated:
            self._fail(
                authored,
                phrase(
                    "the value has type ",
                    mention_static(actual),
                    ", but is annotated ",
                    mention_static(annotated),
                ),
                code="qiec-index",
            )
        if (
            expected is not None
            and expected != annotated
            and not (expected == REAL and annotated == INT)
        ):
            self._fail(
                authored,
                phrase(
                    "the annotation ",
                    mention_static(annotated),
                    " differs from the expected type ",
                    mention_static(expected),
                ),
                code="qiec-index",
            )
        return value

    def _lower_synonym_value(
        self: _Elaborator,
        authored: surface.LetExprNode,
        synonym: surface.QiecPatternSynonymDecl,
        arguments: tuple[surface.LetExprNode, ...],
        scope: Telescope,
        context: CheckContext,
        static_bindings: Mapping[str, StaticArgument] | None,
        path: tuple[str | int, ...],
        expected: TypeExpr | None,
    ) -> Value:
        """Elaborate a pattern synonym used as an expression.

        Parameters
        ----------
        authored : surface.LetExprNode
            The use.
        synonym : surface.QiecPatternSynonymDecl
            The synonym.
        arguments : tuple[surface.LetExprNode, ...]
            The use's arguments, one per parameter.
        scope : Telescope
            Static binders in scope.
        context : CheckContext
            Value bindings in scope.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case.
        path : tuple[str | int, ...]
            Structural path.
        expected : TypeExpr or None
            The type checked against.

        Returns
        -------
        Value
            The value the synonym's definition builds.

        Raises
        ------
        QiecDiagnosticError
            If the use gives the wrong number of arguments, or the
            definition is not an expression (it contains a wildcard, an
            or-pattern, an as-pattern, a binder pattern, or a record
            pattern, none of which builds a value).
        """
        if len(arguments) != len(synonym.parameters):
            self._fail(
                authored,
                f"pattern synonym {synonym.name!r} takes {len(synonym.parameters)} "
                f"argument(s), got {len(arguments)}",
                code="qiec-pattern",
            )
        environment = dict(zip(synonym.parameters, arguments, strict=True))
        expression = self._synonym_expression(synonym, synonym.pattern, environment)
        return self._lower_value(
            expression, scope, context, static_bindings, path, expected
        )

    def _synonym_expression(
        self: _Elaborator,
        synonym: surface.QiecPatternSynonymDecl,
        pattern: surface.QiecPattern,
        environment: Mapping[str, surface.LetExprNode],
    ) -> surface.LetExprNode:
        """The expression a synonym's definition denotes.

        Parameters
        ----------
        synonym : surface.QiecPatternSynonymDecl
            The synonym, named in diagnostics.
        pattern : surface.QiecPattern
            A part of its definition.
        environment : Mapping[str, surface.LetExprNode]
            The use's argument for each parameter.

        Returns
        -------
        surface.LetExprNode
            The expression.

        Raises
        ------
        QiecDiagnosticError
            If the part does not build a value.
        """
        if isinstance(pattern, surface.QiecNamePattern):
            argument = environment.get(pattern.name)
            if argument is not None:
                return argument
            return surface.LetExprVar(
                name=pattern.name, line=pattern.line, col=pattern.col
            )
        if isinstance(pattern, surface.QiecConstructorPattern) and pattern.positions:
            return surface.QiecConstructorValue(
                constructor=pattern.constructor,
                static_arguments=tuple(
                    surface.QiecIndexLiteral(
                        value=position, line=pattern.line, col=pattern.col
                    )
                    for position in pattern.positions
                ),
                fields=tuple(
                    self._synonym_expression(synonym, argument, environment)
                    for argument in pattern.arguments
                ),
                line=pattern.line,
                col=pattern.col,
            )
        if isinstance(pattern, surface.QiecConstructorPattern):
            return surface.LetExprCall(
                func=pattern.constructor,
                args=tuple(
                    self._synonym_expression(synonym, argument, environment)
                    for argument in pattern.arguments
                ),
                line=pattern.line,
                col=pattern.col,
            )
        if isinstance(pattern, surface.QiecLiteralPattern):
            return pattern.value
        if isinstance(pattern, surface.QiecTuplePattern):
            return surface.LetExprTuple(
                items=tuple(
                    self._synonym_expression(synonym, item, environment)
                    for item in pattern.items
                ),
                line=pattern.line,
                col=pattern.col,
            )
        form = {
            "qiec_wildcard_pattern": "a wildcard",
            "qiec_or_pattern": "an or-pattern",
            "qiec_as_pattern": "an as-pattern",
            "qiec_binder_pattern": "a binder pattern",
            "qiec_record_pattern": "a record pattern",
        }.get(str(pattern.kind), str(pattern.kind))
        self._fail(
            pattern,
            f"pattern synonym {synonym.name!r} cannot build a value, because its "
            f"definition contains {form}, which matches without determining a "
            "value; use it only as a pattern",
            code="qiec-pattern",
        )

    def _value_name_candidates(
        self: _Elaborator, name: str
    ) -> tuple[tuple[ConstructorDecl, ...], surface.QiecPatternSynonymDecl | None]:
        """The constructors and the synonym a value-position name may denote.

        Parameters
        ----------
        name : str
            The name.

        Returns
        -------
        tuple[tuple[ConstructorDecl, ...], surface.QiecPatternSynonymDecl or None]
            The constructors of that name and the synonym of that name.
        """
        return self._constructor_candidates(name), self._pattern_synonyms().get(name)

    def _lower_named_application(
        self: _Elaborator,
        authored: surface.LetExprCall,
        candidates: tuple[ConstructorDecl, ...],
        synonym: surface.QiecPatternSynonymDecl | None,
        scope: Telescope,
        context: CheckContext,
        static_bindings: Mapping[str, StaticArgument] | None,
        path: tuple[str | int, ...],
        expected: TypeExpr | None,
    ) -> Value:
        """Elaborate ``c(args)`` where ``c`` names a constructor or a synonym.

        Parameters
        ----------
        authored : surface.LetExprCall
            The application.
        candidates : tuple[ConstructorDecl, ...]
            The constructors the name may denote.
        synonym : surface.QiecPatternSynonymDecl or None
            The synonym of that name.
        scope : Telescope
            Static binders in scope.
        context : CheckContext
            Value bindings in scope.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case.
        path : tuple[str | int, ...]
            Structural path.
        expected : TypeExpr or None
            The type checked against.

        Returns
        -------
        Value
            The constructor value, or the value the synonym builds.

        Raises
        ------
        QiecDiagnosticError
            If the name also denotes a synonym or a builtin, or the
            application passes named arguments.
        """
        meanings: list[str] = []
        if candidates:
            meanings.extend(
                f"constructor {self._family_by_id(item.family).name}.{item.name}"
                for item in candidates
            )
        if synonym is not None:
            meanings.append(f"pattern synonym {synonym.name} (line {synonym.line})")
        builtin = self._builtin_meaning(authored.func)
        if builtin is not None:
            meanings.append(builtin)
        if (candidates and synonym is not None) or builtin is not None:
            self._fail(
                authored,
                f"{authored.func!r} is ambiguous: it names "
                f"{', '.join(meanings)}; rename one, or qualify a constructor "
                "by its family",
                code="qiec-ambiguous",
            )
        if authored.arg_names:
            self._fail(
                authored,
                "named arguments are only admitted for distribution families",
                code="qiec-distribution",
            )
        if synonym is not None:
            return self._lower_synonym_value(
                authored,
                synonym,
                authored.args,
                scope,
                context,
                static_bindings,
                path,
                expected,
            )
        return self._lower_constructor_application(
            authored,
            authored.func,
            candidates,
            None,
            authored.args,
            scope,
            context,
            static_bindings,
            path,
            expected,
        )

    def _builtin_meaning(self: _Elaborator, name: str) -> str | None:
        """What a name denotes among the builtins, if anything.

        Parameters
        ----------
        name : str
            The name.

        Returns
        -------
        str or None
            A description of the builtin, distribution family, or local
            lambda of that name, or ``None``.
        """
        if name in PURE_BUILTINS or name in HOST_ONLY_BUILTINS:
            return f"the builtin {name}"
        if name in self.distribution_families:
            return f"the distribution family {name}"
        if name in self._lambda_macros:
            return f"the local lambda {name}"
        return None

    def _constructor_at_statics(
        self: _Elaborator,
        authored: surface.LetExprNode,
        scope: Telescope,
        context: CheckContext,
        static_bindings: Mapping[str, StaticArgument] | None,
    ) -> surface.QiecConstructorValue | None:
        """The constructor a selection applies to static arguments.

        ``None[Int]`` has the form of a selection from ``None``. Where the name
        is a constructor's, the brackets hold its static arguments, since no
        constructor's value has entries to select.

        Parameters
        ----------
        authored : surface.LetExprNode
            The expression written.
        scope : Telescope
            Static binders in scope.
        context : CheckContext
            Value bindings in scope, whose names hide a constructor's.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case.

        Returns
        -------
        surface.QiecConstructorValue or None
            The constructor at its static arguments, with no fields, or
            ``None`` when the expression is another form or its name is not a
            constructor's.

        Raises
        ------
        QiecDiagnosticError
            If an argument between the brackets spells no type and no size.
        """
        if not (
            isinstance(authored, surface.LetExprIndex)
            and isinstance(authored.array, surface.LetExprVar)
        ):
            return None
        name = authored.array.name
        if (
            context.local_type(name) is not None
            or self._static_element_sort(name, scope, static_bindings) is not None
            or not self._names_constructor(name)
        ):
            return None
        statics: list[surface.QiecStaticArgument] = []
        for position, index in enumerate(authored.indices):
            argument = value_as_static(index)
            if argument is None:
                self._fail(
                    index,
                    f"static argument {position + 1} of constructor {name!r} is "
                    "neither a type nor a size here; a product or sum of more than "
                    "two types is read when parentheses follow the brackets, as in "
                    f"{name}[...]()",
                    code="qiec-index",
                )
            statics.append(argument)
        return surface.QiecConstructorValue(
            constructor=name,
            static_arguments=tuple(statics),
            line=authored.line,
            col=authored.col,
        )

    def _constructor_lambda(
        self: _Elaborator,
        argument: surface.LetExprNode,
        parameters: int,
    ) -> surface.LetExprLambda | None:
        """Eta-expand a constructor passed where a lambda is expected.

        ``map(xs, tvar)`` passes the constructor ``tvar`` as the function
        applied to each item, and ``map(xs, pair(c))`` passes it partially
        applied.

        Parameters
        ----------
        argument : surface.LetExprNode
            The argument written.
        parameters : int
            How many parameters the collection operation's lambda takes.

        Returns
        -------
        surface.LetExprLambda or None
            ``x1 -> ... -> c(args..., x1, ...)``, or ``None`` when the
            argument is not a constructor name or partial application.
        """
        statics: tuple[surface.QiecStaticArgument, ...] = ()
        if isinstance(argument, surface.LetExprVar):
            name, given = argument.name, ()
        elif isinstance(argument, surface.LetExprCall) and not argument.arg_names:
            name, given = argument.func, argument.args
        elif isinstance(argument, surface.QiecConstructorValue):
            name, given = argument.constructor, argument.fields
            statics = argument.static_arguments
        elif isinstance(argument, surface.LetExprIndex) and isinstance(
            argument.array, surface.LetExprVar
        ):
            name, given = argument.array.name, ()
            read = tuple(value_as_static(index) for index in argument.indices)
            statics = tuple(item for item in read if item is not None)
            if len(statics) != len(read):
                return None
        else:
            return None
        candidates = self._constructor_candidates(name)
        if not candidates:
            return None
        arities = {len(candidate.fields) for candidate in candidates}
        if arities != {len(given) + parameters}:
            return None
        names = tuple(
            f"__constructor_argument_{position}" for position in range(parameters)
        )
        fields = (
            *given,
            *(
                surface.LetExprVar(name=item, line=argument.line, col=argument.col)
                for item in names
            ),
        )
        body: surface.LetExprNode = (
            surface.QiecConstructorValue(
                constructor=name,
                static_arguments=statics,
                fields=fields,
                line=argument.line,
                col=argument.col,
            )
            if statics
            else surface.LetExprCall(
                func=name, args=fields, line=argument.line, col=argument.col
            )
        )
        for item in reversed(names):
            body = surface.LetExprLambda(
                param=item, body=body, line=argument.line, col=argument.col
            )
        return cast(surface.LetExprLambda, body)

    # ------------------------------------------------------------------
    # matches

    def _lower_case(
        self: _Elaborator,
        authored: surface.QiecCaseComputation,
        scope: Telescope,
        context: CheckContext,
        path: tuple[str | int, ...],
        static_bindings: Mapping[str, StaticArgument] | None = None,
    ) -> Computation:
        """Lower a ``case``.

        Parameters
        ----------
        authored : surface.QiecCaseComputation
            The authored case.
        scope : Telescope
            Static binders in scope.
        context : CheckContext
            Value bindings in scope.
        path : tuple[str | int, ...]
            Structural path, entering each branch's scope identity.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case.

        Returns
        -------
        Computation
            The lowered match.

        Raises
        ------
        QiecDiagnosticError
            If a pattern does not resolve, the branches do not cover the
            scrutinee's type (with a witness), a branch or or-pattern
            alternative is redundant, or a body fails to check.
        """
        scrutinee = self._lower_value(
            authored.scrutinee, scope, context, static_bindings, (*path, "scrutinee")
        )
        from_kernel = self._value_type(scrutinee, context, authored.scrutinee)
        motive: CaseMotive | None = None
        expected = self._expected_result
        if authored.motive is not None:
            motive, expected = self._lower_motive(
                authored, from_kernel, scope, static_bindings
            )
        if not authored.branches:
            # Structural inclusions and folds may eliminate an empty sort.
            # The decision tree needs a first row, but the kernel can check
            # the empty case directly against its declared motive.
            empty = self._structure(from_kernel)
            if not isinstance(empty, FamilyStructure) or empty.constructors:
                self._fail(
                    authored,
                    "an empty case requires an empty family",
                    code="qiec-coverage",
                )
            if motive is None:
                if expected is None or empty.family.indices:
                    self._fail(
                        authored,
                        "an empty case needs a result motive",
                        code="qiec-type",
                    )
                motive = CaseMotive(indices=(), result_type=expected)
            return Case(scrutinee=scrutinee, motive=motive, branches=())
        clauses = tuple(
            _MatchClause(
                pattern=branch.pattern,
                guard=branch.guard,
                body=branch.body,
                node=branch,
            )
            for branch in authored.branches
        )
        return self._lower_match(
            authored,
            scrutinee,
            from_kernel,
            clauses,
            motive,
            expected,
            scope,
            context,
            path,
            dict(static_bindings or {}),
            subject="case",
        )

    def _lower_motive(
        self: _Elaborator,
        authored: surface.QiecCaseComputation,
        scrutinee_type: TypeExpr,
        scope: Telescope,
        static_bindings: Mapping[str, StaticArgument] | None,
    ) -> tuple[CaseMotive | None, TypeExpr | None]:
        """Lower an explicit motive.

        Parameters
        ----------
        authored : surface.QiecCaseComputation
            The case, whose motive is present.
        scrutinee_type : TypeExpr
            The scrutinee's type.
        scope : Telescope
            Static binders in scope.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case.

        Returns
        -------
        tuple[CaseMotive or None, TypeExpr or None]
            For a family scrutinee, the motive, which the root test uses;
            otherwise no motive and the result type it states.

        Raises
        ------
        QiecDiagnosticError
            If the motive abstracts indices of a scrutinee that is not a
            family value.
        """
        authored_motive = cast(surface.QiecCaseMotive, authored.motive)
        indices = self._lower_telescope(authored_motive.indices, refinable=True)
        bindings = dict(static_bindings or {})
        for binder in indices:
            bindings.pop(binder.name, None)
        result = self._lower_type(
            authored_motive.result_type, (*scope, *indices), bindings
        )
        motive = CaseMotive(indices=indices, result_type=result)
        if isinstance(scrutinee_type, TypeApplication) and isinstance(
            self._structure(scrutinee_type), FamilyStructure
        ):
            return motive, None
        if indices:
            self._fail(
                authored_motive,
                "a motive abstracts indices only of a family value",
                code="qiec-index",
            )
        return None, result

    def _lower_pattern_let(
        self: _Elaborator,
        authored: surface.QiecPatternBinding | surface.QiecPatternBind,
        scope: Telescope,
        context: CheckContext,
        path: tuple[str | int, ...],
        static_bindings: Mapping[str, StaticArgument] | None = None,
    ) -> Computation:
        """Lower a destructuring ``let``.

        Parameters
        ----------
        authored : surface.QiecPatternBinding or surface.QiecPatternBind
            The binding.
        scope : Telescope
            Static binders in scope.
        context : CheckContext
            Value bindings in scope.
        path : tuple[str | int, ...]
            Structural path.
        static_bindings : Mapping[str, StaticArgument] or None
            Bindings from an enclosing case.

        Returns
        -------
        Computation
            The lowered binding.

        Raises
        ------
        QiecDiagnosticError
            If the pattern does not match every value of the bound type
            (with a witness), or the continuation fails to check.
        """
        clause = _MatchClause(
            pattern=authored.pattern, body=authored.then, node=authored
        )
        if isinstance(authored, surface.QiecPatternBinding):
            value = self._lower_value(
                authored.value, scope, context, static_bindings, (*path, "value")
            )
            type_ = self._value_type(value, context, authored.value)
            return self._lower_match(
                authored,
                value,
                type_,
                (clause,),
                None,
                self._expected_result,
                scope,
                context,
                path,
                dict(static_bindings or {}),
                subject="let",
            )
        with self._expect_result(None):
            first = self._lower_computation(
                authored.first, scope, context, (*path, "first"), static_bindings
            )
        try:
            inferred = infer_computation(first, self.registry, context)
        except (KernelError, TypeError, ValueError, dx.ValidationError) as error:
            self._fail_kernel(authored.first, error)
        local = Local(
            name=self._fresh_anf_name("let", context),
            type=inferred.result,
        )
        inner = context.extend(local)
        return Bind(
            binder=local,
            first=first,
            then=self._lower_match(
                authored,
                Var(local=local),
                inferred.result,
                (clause,),
                None,
                self._expected_result,
                scope,
                inner,
                (*path, "then"),
                dict(static_bindings or {}),
                subject="let",
            ),
        )

    def _lower_match(
        self: _Elaborator,
        authored: object,
        scrutinee: Value,
        scrutinee_type: TypeExpr,
        clauses: tuple[_MatchClause, ...],
        motive: CaseMotive | None,
        expected: TypeExpr | None,
        scope: Telescope,
        context: CheckContext,
        path: tuple[str | int, ...],
        static_bindings: dict[str, StaticArgument],
        *,
        subject: str,
    ) -> Computation:
        """Resolve, check, compile, and lower one match.

        Parameters
        ----------
        authored : object
            The authored match, blamed for missing cases.
        scrutinee : Value
            The value matched.
        scrutinee_type : TypeExpr
            Its type.
        clauses : tuple[_MatchClause, ...]
            The clauses, in order.
        motive : CaseMotive or None
            A dependent motive, or ``None``.
        expected : TypeExpr or None
            The type every body produces, when known without a motive.
        scope : Telescope
            Static binders in scope.
        context : CheckContext
            Value bindings in scope.
        path : tuple[str | int, ...]
            Structural path.
        static_bindings : dict[str, StaticArgument]
            Bindings from an enclosing case.
        subject : str
            ``case`` or ``let``, named in diagnostics.

        Returns
        -------
        Computation
            The lowered match.

        Raises
        ------
        QiecDiagnosticError
            As for `_lower_case`.
        """
        resolver = self._resolver()
        resolved: list[ResolvedPattern] = []
        for clause in clauses:
            try:
                resolved.append(resolver.resolve(clause.pattern, scrutinee_type))
            except PatternError as error:
                self._fail(
                    error.node,
                    error.message if error.phrase is None else error.phrase,
                    code=error.code,
                    operand=error.operand,
                )
            self._check_pattern_vocabularies(resolved[-1])
        # An instance of generic code is not judged again: the checking
        # program judged this analysis once, against the bound, which may
        # admit constructors the instance lacks, so a last case the bound
        # requires is never redundant at an instance.
        if not self._cases_decided:
            report = check_coverage(
                tuple(
                    Clause(pattern=pattern, guarded=clause.guard is not None)
                    for pattern, clause in zip(resolved, clauses, strict=True)
                ),
                scrutinee_type,
                self._structure,
                given_equations(context.givens),
            )
            if report.redundant and not _constructor_fold(
                self._structure(scrutinee_type), clauses, resolved
            ):
                self._report_redundancy(
                    report.redundant[0],
                    clauses,
                    resolved,
                    scrutinee_type,
                    given_equations(context.givens),
                )
            unmatched = phrase(
                *(
                    piece
                    for index, witness in enumerate(report.witnesses)
                    for piece in ((", ", witness) if index else (witness,))
                )
            )
            if report.hidden:
                verb = "is" if len(report.hidden) == 1 else "are"
                self._fail(
                    authored,
                    phrase(
                        f"{'the pattern of this let' if subject == 'let' else 'case'} "
                        "is not exhaustive: ",
                        *joined((mention_name(name) for name in report.hidden), ", "),
                        f" {verb} abstract here, so a value built by a constructor no "
                        "client can name reaches no branch; add a wildcard or variable "
                        "arm (no branch matches ",
                        unmatched,
                        ")",
                    ),
                    code="qiec-coverage",
                )
            if report.witnesses:
                if subject == "let":
                    message = phrase(
                        "the pattern of this let does not match every value of ",
                        mention_static(scrutinee_type),
                        "; it misses ",
                        unmatched,
                        ". Use a case with a branch for each",
                    )
                else:
                    message = phrase(
                        "case is not exhaustive: no branch matches ",
                        unmatched,
                        "; add a branch for it",
                    )
                self._fail(authored, message, code="qiec-coverage")
        tree = compile_match(
            tuple(
                (pattern, clause.guard is not None)
                for pattern, clause in zip(resolved, clauses, strict=True)
            ),
            scrutinee_type,
            self._structure,
            given_equations(context.givens),
        )
        shared = _shared_nodes(tree)
        match = _Match(
            tree=tree,
            clauses=clauses,
            resolved=tuple(resolved),
            path=path,
            shared=shared,
            node=authored,
        )
        prologue: Local | None = None
        original = scrutinee
        if not isinstance(scrutinee, Var | LiteralValue) and _root_uses(tree) > 1:
            prologue = Local(name=_fresh("__scrutinee", context), type=scrutinee_type)
            context = context.extend(prologue)
            scrutinee = Var(local=prologue)
        env = _Env(
            values={(): scrutinee},
            types={(): scrutinee_type},
            context=context,
            scope=scope,
            static_bindings=static_bindings,
            expected=expected,
        )
        root = tree.node(tree.root)
        if motive is not None and isinstance(root, Switch):
            lowered, _ = self._lower_switch(match, root, env, _Region(), motive)
        else:
            if motive is not None:
                env = env.with_(
                    expected=_motive_at(motive, scrutinee_type, self._structure)
                )
            lowered, _ = self._lower_region(match, tree.root, env)
        if prologue is None:
            return lowered
        return Bind(binder=prologue, first=Return(value=original), then=lowered)

    def _report_redundancy(
        self: _Elaborator,
        redundancy: Redundancy,
        clauses: tuple[_MatchClause, ...],
        resolved: list[ResolvedPattern],
        scrutinee_type: TypeExpr,
        assumptions: tuple[IndexEquation, ...],
    ) -> None:
        """Refuse a redundant clause or or-pattern alternative.

        A clause no value of the scrutinee's type reaches even on its own
        is unreachable: the index equations its constructors establish
        contradict the scrutinee's indices. Otherwise it is redundant
        behind the earlier clauses.

        Parameters
        ----------
        redundancy : Redundancy
            The first redundancy found.
        clauses : tuple[_MatchClause, ...]
            The clauses.
        resolved : list[ResolvedPattern]
            Their resolved patterns.
        scrutinee_type : TypeExpr
            The type matched.
        assumptions : tuple[IndexEquation, ...]
            The index equations the enclosing matches established.

        Raises
        ------
        QiecDiagnosticError
            Always.
        """
        clause = clauses[redundancy.clause]
        if redundancy.alternative:
            self._fail(
                _or_alternative(clause.pattern, redundancy.alternative),
                "this alternative of the or-pattern is redundant: every value it "
                "matches is matched before it",
                code="qiec-redundant",
            )
        node = clause.node
        line = getattr(node, "line", 0)
        alone = check_coverage(
            (Clause(pattern=resolved[redundancy.clause]),),
            scrutinee_type,
            self._structure,
            assumptions,
        )
        if alone.redundant:
            self._fail(
                node,
                phrase(
                    f"the branch at line {line} is unreachable: the index equations "
                    "its constructors establish contradict ",
                    mention_static(scrutinee_type),
                ),
                code="qiec-unreachable",
            )
        self._fail(
            node,
            f"the branch at line {line} is redundant: every value it matches is "
            "matched by an earlier branch",
            code="qiec-redundant",
        )

    # ------------------------------------------------------------------
    # lowering decision trees

    def _lower_region(
        self: _Elaborator, match: _Match, node: int, env: _Env
    ) -> tuple[Computation, TypeExpr]:
        """Lower a subtree whose bodies share one expected type.

        The subtree is lowered directly when no clause body would be
        lowered twice; otherwise its leaves return a selector value and
        one flat ``case`` over it runs each body once. A leaf whose index
        equations constrain a static variable bound outside the region
        cannot pass them through a selector value, so such a subtree is
        lowered directly.

        Parameters
        ----------
        match : _Match
            The match.
        node : int
            The subtree's root.
        env : _Env
            The environment at the root.

        Returns
        -------
        tuple[Computation, TypeExpr]
            The lowered subtree and the type it produces.
        """
        counts = _subtree_leaf_counts(match.tree, node, match.shared)
        if max(counts.values(), default=0) <= 1:
            return self._lower_node(match, node, env, _Region())
        start = given_equations(env.context.givens)
        gather = _Region(select=True, start=start)
        self._lower_node(match, node, env.with_(expected=UNIT), gather)
        if gather.unshareable:
            return self._lower_node(match, node, env, _Region())
        selector = self._selector_family(match, node, env, gather)
        build = _Region(
            select=True,
            arms=gather.arms,
            minted=gather.minted,
            selector=selector,
            start=start,
        )
        first, _ = self._lower_node(
            match, node, env.with_(expected=selector.type), build
        )
        local = Local(name=_fresh("__selected", env.context), type=selector.type)
        dispatch, result = self._dispatch(match, node, env, gather, selector, local)
        return Bind(binder=local, first=first, then=dispatch), result

    def _lower_node(
        self: _Elaborator, match: _Match, node: int, env: _Env, region: _Region
    ) -> tuple[Computation, TypeExpr]:
        """Lower one decision-tree node.

        Parameters
        ----------
        match : _Match
            The match.
        node : int
            The node.
        env : _Env
            The environment at the node.
        region : _Region
            How leaves are lowered.

        Returns
        -------
        tuple[Computation, TypeExpr]
            The lowered node and the type it produces.
        """
        current = match.tree.node(node)
        if isinstance(current, Leaf):
            return self._lower_leaf(match, current, env, region)
        return self._lower_switch(match, cast(Switch, current), env, region, None)

    def _bindings_at(
        self: _Elaborator, leaf: Leaf, env: _Env
    ) -> tuple[
        list[tuple[ValueBinding, Value, TypeExpr]],
        dict[str, StaticArgument],
        list[TelescopeBinder],
    ]:
        """The values and statics a leaf's clause binds, in its environment.

        Parameters
        ----------
        leaf : Leaf
            The leaf.
        env : _Env
            The environment at the leaf.

        Returns
        -------
        tuple
            Each value binding with its value and type; the static
            bindings by name; and the binders the static names add to the
            scope.

        Raises
        ------
        QiecDiagnosticError
            If an annotated name's value has another type.
        """
        values: list[tuple[ValueBinding, Value, TypeExpr]] = []
        for binding in leaf.values:
            value: Value
            type_: TypeExpr
            if binding.variable is not None:
                index = LiteralValue(value=binding.index, type=INT)
                identity = _constructor_id(self, binding.variable)
                if identity is None:
                    value, type_ = index, INT
                else:
                    constructor = self.registry.constructor(identity)
                    family = self._family_by_id(constructor.family)
                    type_ = TypeApplication(
                        constructor=family.type_constructor,
                        arguments=tuple(constructor.result_indices),
                    )
                    value = ConstructorValue(
                        constructor=constructor.id,
                        static_arguments=(),
                        fields=(index,),
                        result_type=type_,
                    )
            else:
                value = env.values[binding.occurrence]
                type_ = env.types[binding.occurrence]
            values.append((binding, value, type_))
        statics: dict[str, StaticArgument] = {}
        binders: list[TelescopeBinder] = []
        for binding in leaf.statics:
            skolem = env.skolems[(binding.occurrence, binding.key)][binding.position]
            alternative = env.alternatives[(binding.occurrence, binding.key)]
            statics[binding.name] = skolem
            binders.append(
                self._rename_binder(
                    alternative.telescope[binding.position], binding.name
                )
            )
        bound_scope = (*env.scope, *binders)
        merged = {**env.static_bindings, **statics}
        for binding, _value, type_ in values:
            if binding.annotation is None:
                continue
            annotated = self._lower_type(binding.annotation, bound_scope, merged)
            if annotated != type_:
                self._fail(
                    binding,
                    phrase(
                        "branch field has type ",
                        mention_type(annotated),
                        ", expected ",
                        mention_type(type_),
                    ),
                    code="qiec-index",
                    expected=type_,
                    actual=annotated,
                )
        return values, statics, binders

    def _bind_values(
        self: _Elaborator,
        values: list[tuple[ValueBinding, Value, TypeExpr]],
        context: CheckContext,
        prebound: frozenset[str],
    ) -> tuple[list[Local], list[Value], CheckContext]:
        """Introduce locals for a clause's value bindings.

        Parameters
        ----------
        values : list[tuple[ValueBinding, Value, TypeExpr]]
            The bindings with their values and types.
        context : CheckContext
            The context before binding.
        prebound : frozenset[str]
            Names a field local already binds.

        Returns
        -------
        tuple[list[Local], list[Value], CheckContext]
            The locals introduced, the values they are bound to, and the
            extended context.

        Raises
        ------
        QiecDiagnosticError
            If a name is already bound in the context.
        """
        locals_: list[Local] = []
        sources: list[Value] = []
        for binding, value, type_ in values:
            if binding.name in prebound:
                continue
            local = Local(name=binding.name, type=type_)
            try:
                context = context.extend(local)
            except KernelError as error:
                self._fail_kernel(binding, error, fallback="qiec-kind")
            locals_.append(local)
            sources.append(value)
        return locals_, sources, context

    def _lower_leaf(
        self: _Elaborator, match: _Match, leaf: Leaf, env: _Env, region: _Region
    ) -> tuple[Computation, TypeExpr]:
        """Lower a leaf: bind the clause's names, test its guard, run it.

        Parameters
        ----------
        match : _Match
            The match.
        leaf : Leaf
            The leaf.
        env : _Env
            The environment at the leaf.
        region : _Region
            How the leaf is lowered.

        Returns
        -------
        tuple[Computation, TypeExpr]
            The lowered leaf and the type it produces.

        Raises
        ------
        QiecDiagnosticError
            If the guard is not a ``Bool`` or the body fails to check.
        """
        values, statics, binders = self._bindings_at(leaf, env)
        locals_, sources, inner = self._bind_values(values, env.context, env.prebound)
        scope = (*env.scope, *binders)
        bindings = {**env.static_bindings, **statics}
        if region.select:
            values, statics = self._refined_payload(region, env, values, statics)
            self._record_arm(region, leaf, values, statics, binders)
            order = region.arms[leaf.arm].names
            by_name = {item[0].name: item for item in values}
            values = [by_name[name] for name in order]
            payload = [value for _binding, value, _type in values]
            if region.selector is None:
                then: Computation = Return(value=LiteralValue(value=None, type=UNIT))
                then_type: TypeExpr = UNIT
            else:
                constructor = region.selector.constructors[leaf.arm]
                leaf_minted = _leaf_minted(region, values, statics)
                then = Return(
                    value=ConstructorValue(
                        constructor=constructor.id,
                        static_arguments=(*region.selector.parameters, *leaf_minted),
                        fields=tuple(payload),
                        result_type=region.selector.type,
                    )
                )
                then_type = region.selector.type
            if not leaf.guarded:
                return then, then_type
            otherwise, _ = self._lower_node(
                match, cast(int, leaf.otherwise), env, region
            )
            return (
                self._guarded(
                    leaf.arm,
                    scope,
                    env,
                    bindings,
                    locals_,
                    sources,
                    match,
                    then,
                    otherwise,
                ),
                then_type,
            )
        body, body_type = self._lower_body(
            match, leaf.arm, scope, inner, bindings, env.expected
        )
        then = _wrap(locals_, sources, body)
        if not leaf.guarded:
            return then, body_type
        otherwise, other_type = self._lower_node(
            match, cast(int, leaf.otherwise), env, region
        )
        self._agree(match, env, body_type, other_type)
        return (
            self._guarded(
                leaf.arm, scope, env, bindings, locals_, sources, match, then, otherwise
            ),
            body_type,
        )

    def _guarded(
        self: _Elaborator,
        arm: int,
        scope: Telescope,
        env: _Env,
        bindings: dict[str, StaticArgument],
        locals_: list[Local],
        sources: list[Value],
        match: _Match,
        then: Computation,
        otherwise: Computation,
    ) -> Computation:
        """Test a clause's guard, with the clause's names bound only inside it.

        The guard's value is computed where the clause's names are bound
        and returned, so the branch taken when the guard fails never sees
        them.

        Parameters
        ----------
        arm : int
            The index of the authored clause.
        scope : Telescope
            Static binders in scope, including the clause's.
        env : _Env
            The environment at the leaf.
        bindings : dict[str, StaticArgument]
            Static bindings in scope, including the clause's.
        locals_ : list[Local]
            The locals the clause's names are bound to.
        sources : list[Value]
            Their values.
        match : _Match
            The match.
        then : Computation
            Run when the guard holds.
        otherwise : Computation
            Run when it fails.

        Returns
        -------
        Computation
            The guarded computation.

        Raises
        ------
        QiecDiagnosticError
            If the guard is not a ``Bool``.
        """
        guard_node = cast(surface.LetExprNode, match.clauses[arm].guard)
        context = env.context
        for local in locals_:
            context = context.extend(local)
        guard = self._lower_value(
            guard_node,
            scope,
            context,
            bindings,
            (*match.path, "guard", arm),
            BOOL,
        )
        guard_type = self._value_type(guard, context, guard_node)
        if not context.converts(guard_type, BOOL):
            self._fail(
                guard_node,
                phrase(
                    "a guard has type ", mention_static(guard_type), "; it must be Bool"
                ),
                code="qiec-primitive",
            )
        holds = Local(name=_fresh("__guard", env.context), type=BOOL)
        return Bind(
            binder=holds,
            first=_wrap(locals_, sources, Return(value=guard)),
            then=If(condition=Var(local=holds), then=then, otherwise=otherwise),
        )

    def _lower_body(
        self: _Elaborator,
        match: _Match,
        arm: int,
        scope: Telescope,
        context: CheckContext,
        bindings: dict[str, StaticArgument],
        expected: TypeExpr | None,
    ) -> tuple[Computation, TypeExpr]:
        """Lower a clause body once.

        Parameters
        ----------
        match : _Match
            The match.
        arm : int
            The clause.
        scope : Telescope
            Static binders in scope.
        context : CheckContext
            Value bindings in scope.
        bindings : dict[str, StaticArgument]
            Static bindings in scope.
        expected : TypeExpr or None
            The type the body produces, when known.

        Returns
        -------
        tuple[Computation, TypeExpr]
            The body and its type.

        Raises
        ------
        QiecDiagnosticError
            If the body fails to check.
        """
        clause = match.clauses[arm]
        outer = self._expected_result
        if expected is not None:
            self._expected_result = expected
        try:
            body = self._lower_computation(
                clause.body,
                scope,
                context,
                (*match.path, "branch", arm, "body"),
                bindings,
            )
        finally:
            self._expected_result = outer
        if expected is not None:
            return body, expected
        try:
            inferred = infer_computation(body, self.registry, context)
        except (KernelError, TypeError, ValueError, dx.ValidationError) as error:
            self._fail_kernel(clause.body, error)
        return body, inferred.result

    def _refined_payload(
        self: _Elaborator,
        region: _Region,
        env: _Env,
        values: list[tuple[ValueBinding, Value, TypeExpr]],
        statics: dict[str, StaticArgument],
    ) -> tuple[list[tuple[ValueBinding, Value, TypeExpr]], dict[str, StaticArgument]]:
        """A selector leaf's payload with the region's index equations solved.

        The equations the region's tests establish are lost outside the
        region, so the payload types and static names carry their solved
        form instead: a tail of type ``Vec(k)`` under ``S(S(Z)) = S(k)``
        travels at ``Vec(S(Z))``. The core checks the leaf's field values
        against those types modulo the same equations.

        Parameters
        ----------
        region : _Region
            The region, marked unshareable when a solved variable is bound
            outside it.
        env : _Env
            The environment at the leaf.
        values : list[tuple[ValueBinding, Value, TypeExpr]]
            The clause's value bindings.
        statics : dict[str, StaticArgument]
            The clause's static bindings.

        Returns
        -------
        tuple[list[tuple[ValueBinding, Value, TypeExpr]], dict[str, StaticArgument]]
            The bindings at their solved types, and the solved statics.
        """
        equations = given_equations(env.context.givens)
        if len(equations) == len(region.start):
            return values, statics
        unifier = solve_equations(equations)
        before = solve_equations(region.start)
        if unifier is None or before is None:
            return values, statics
        known = {identity for identity, _ in before.rigid}
        named = {name for name, _ in (*before.types, *before.indices, *before.effects)}
        escaped = any(
            identity not in region.minted and identity not in known
            for identity, _ in unifier.rigid
        ) or any(
            name not in named
            for name, _ in (*unifier.types, *unifier.indices, *unifier.effects)
        )
        if escaped:
            region.unshareable.append(True)
            return values, statics
        refined = [
            (binding, value, cast(TypeExpr, apply_unifier(type_, unifier)))
            for binding, value, type_ in values
        ]
        return refined, {
            name: apply_unifier(static, unifier) for name, static in statics.items()
        }

    def _record_arm(
        self: _Elaborator,
        region: _Region,
        leaf: Leaf,
        values: list[tuple[ValueBinding, Value, TypeExpr]],
        statics: dict[str, StaticArgument],
        binders: list[TelescopeBinder],
    ) -> None:
        """Record what a selector-mode leaf passes to its body.

        Parameters
        ----------
        region : _Region
            The region, whose arms are extended in place.
        leaf : Leaf
            The leaf.
        values : list[tuple[ValueBinding, Value, TypeExpr]]
            The clause's value bindings at the leaf.
        statics : dict[str, StaticArgument]
            Its static bindings.
        binders : list[TelescopeBinder]
            The binders its static names add.
        """
        if leaf.arm in region.arms:
            return
        names = tuple(binding.name for binding, _value, _type in values)
        types = tuple(type_ for _binding, _value, type_ in values)
        region.arms[leaf.arm] = _Arm(
            names=names,
            types=types,
            statics=tuple(statics.items()),
            minted=_leaf_minted(region, values, statics),
            alternatives=tuple(zip(statics, binders, strict=True)),
        )

    def _selector_family(
        self: _Elaborator, match: _Match, node: int, env: _Env, region: _Region
    ) -> _Selector:
        """Declare the family a region's leaves select through.

        Parameters
        ----------
        match : _Match
            The match.
        node : int
            The region's root.
        env : _Env
            The environment at the root.
        region : _Region
            The region after its gathering pass.

        Returns
        -------
        _Selector
            The family, one constructor per clause the region selects, and
            the statics in scope it is applied to.
        """
        parameters: list[StaticVariable] = []
        for arm in region.arms.values():
            for type_ in arm.types:
                for variable in free_statics(type_):
                    if _minted(region, variable) or variable in parameters:
                        continue
                    parameters.append(variable)
            for _name, static in arm.statics:
                for variable in free_statics(static):
                    if _minted(region, variable) or variable in parameters:
                        continue
                    parameters.append(variable)
        names = tuple(f"p{position}" for position in range(len(parameters)))
        family_id = FamilyId.owned(
            self.source.module_name,
            declaration_of(match.path),
            "selector",
            match.path,
            node,
        )
        family_name = _generated_name("__select", family_id)
        constructors: dict[int, ConstructorDecl] = {}
        for arm_index in sorted(region.arms):
            arm = region.arms[arm_index]
            local_names = tuple(f"t{position}" for position in range(len(arm.minted)))
            variables = (*parameters, *arm.minted)
            binder_names = (*names, *local_names)
            constructors[arm_index] = ConstructorDecl(
                id=ConstructorId.derive(family_id, "arm", arm_index),
                family=family_id,
                name=f"{family_name}_arm{arm_index}",
                telescope=tuple(
                    binder_for(variable, name)
                    for variable, name in zip(arm.minted, local_names, strict=True)
                ),
                fields=tuple(
                    FieldDef(
                        name=f"arg{position}",
                        type=abstract(type_, variables, binder_names),
                    )
                    for position, type_ in enumerate(arm.types)
                ),
                result_indices=(),
            )
        family = FamilyDecl(
            id=family_id,
            name=family_name,
            parameters=tuple(
                binder_for(variable, name)
                for variable, name in zip(parameters, names, strict=True)
            ),
            indices=(),
            constructors=tuple(constructors[arm].id for arm in sorted(constructors)),
        )
        self._register_generated(family, tuple(constructors.values()), match.node)
        return _Selector(
            family=family, constructors=constructors, parameters=tuple(parameters)
        )

    def _register_generated(
        self: _Elaborator,
        family: FamilyDecl,
        constructors: tuple[ConstructorDecl, ...],
        node: object,
    ) -> None:
        """Register a generated family and its constructors once.

        Parameters
        ----------
        family : FamilyDecl
            The family.
        constructors : tuple[ConstructorDecl, ...]
            Its constructors.
        node : object
            The authored match, blamed if the kernel rejects them.

        Raises
        ------
        QiecDiagnosticError
            If the kernel rejects the declarations.
        """
        self._generated_families.append((family, constructors))
        if family.id in self.registry.families:
            return
        try:
            self.registry.register_family(family)
            for constructor in constructors:
                self.registry.register_constructor(constructor)
        except (KernelError, TypeError, ValueError, dx.ValidationError) as error:
            self._fail_kernel(node, error, fallback="qiec-pattern")
        self.families[family.name] = family
        for constructor in constructors:
            self.constructors[constructor.name] = constructor

    def _dispatch(
        self: _Elaborator,
        match: _Match,
        node: int,
        env: _Env,
        region: _Region,
        selector: _Selector,
        local: Local,
    ) -> tuple[Computation, TypeExpr]:
        """Run each selected body once, by a flat ``case`` on the selector.

        Parameters
        ----------
        match : _Match
            The match.
        node : int
            The region's root.
        env : _Env
            The environment at the root.
        region : _Region
            The gathered region.
        selector : _Selector
            The selector.
        local : Local
            The local the selector value is bound to.

        Returns
        -------
        tuple[Computation, TypeExpr]
            The dispatch and the type every body produces.

        Raises
        ------
        QiecDiagnosticError
            If two bodies produce different types where none is expected.
        """
        context = env.context.extend(local)
        branches: list[CaseBranch] = []
        result: TypeExpr | None = env.expected
        for arm_index in sorted(region.arms):
            arm = region.arms[arm_index]
            constructor = selector.constructors[arm_index]
            scope_id = StaticScopeId.owned(
                self.source.module_name,
                declaration_of(match.path),
                match.path,
                "select",
                node,
                "branch",
                arm_index,
            )
            skolems = constructor_skolems(constructor, scope_id)
            substitution = _selector_substitution(selector, constructor, skolems)
            field_types = tuple(
                substitute_type(field.type, substitution)
                for field in constructor.fields
            )
            fields = tuple(
                Local(name=name, type=type_)
                for name, type_ in zip(arm.names, field_types, strict=True)
            )
            branch_context = context.with_static_scope(scope_id, _identities(skolems))
            for field in fields:
                try:
                    branch_context = branch_context.extend(field)
                except KernelError as error:
                    self._fail_kernel(match.clauses[arm_index].node, error)
            statics: dict[str, StaticArgument] = {}
            for name, static in arm.statics:
                if isinstance(
                    static, TypeVariable | IndexVariable | EffectVariable
                ) and (static in arm.minted):
                    statics[name] = skolems[arm.minted.index(static)]
                else:
                    statics[name] = static
            scope = (*env.scope, *(binder for _name, binder in arm.alternatives))
            body, body_type = self._lower_body(
                match,
                arm_index,
                scope,
                branch_context,
                {**env.static_bindings, **statics},
                env.expected,
            )
            if result is None:
                result = body_type
            elif env.expected is None and body_type != result:
                self._fail(
                    match.clauses[arm_index].node,
                    phrase(
                        "case branches produce ",
                        mention_static(result),
                        " and ",
                        mention_static(body_type),
                        "; both must agree",
                    ),
                    code="qiec-primitive",
                )
            branches.append(
                CaseBranch(
                    constructor=constructor.id,
                    static_arguments=skolems,
                    fields=fields,
                    body=body,
                    scope=scope_id,
                )
            )
        assert result is not None
        return (
            Case(
                scrutinee=Var(local=local),
                motive=CaseMotive(indices=(), result_type=result),
                branches=tuple(branches),
            ),
            result,
        )

    def _lower_switch(
        self: _Elaborator,
        match: _Match,
        switch: Switch,
        env: _Env,
        region: _Region,
        motive: CaseMotive | None,
    ) -> tuple[Computation, TypeExpr]:
        """Lower a test on one occurrence.

        Parameters
        ----------
        match : _Match
            The match.
        switch : Switch
            The switch.
        env : _Env
            The environment at the switch.
        region : _Region
            How leaves are lowered.
        motive : CaseMotive or None
            A dependent motive, for the root test of a case that states
            one; each branch is then its own region.

        Returns
        -------
        tuple[Computation, TypeExpr]
            The lowered test and the type it produces.

        Raises
        ------
        QiecDiagnosticError
            If branches produce different types where none is expected.
        """
        occurrence = switch.occurrence
        value = env.values[occurrence]
        type_ = env.types[occurrence]
        structure = self._structure(type_, given_equations(env.context.givens))
        if structure.lowering == "literal":
            return self._lower_literal_switch(match, switch, env, region, value, type_)
        alternatives = {item.key: item for item in structure.alternatives()}
        if structure.lowering == "boolean":
            arms = {branch.key: branch.target for branch in switch.branches}
            then, then_type = self._lower_node(match, arms["true"], env, region)
            otherwise, other_type = self._lower_node(match, arms["false"], env, region)
            self._agree(match, env, then_type, other_type)
            return If(condition=value, then=then, otherwise=otherwise), then_type
        if structure.lowering == "position":
            return self._lower_position_switch(match, switch, env, region, value, type_)
        if structure.lowering == "product":
            (branch,) = switch.branches
            alternative = alternatives[cast(str, branch.key)]
            types = structure.field_types(alternative, ())
            values = dict(env.values)
            occurrence_types = dict(env.types)
            for position, field_type in enumerate(types):
                child = (*occurrence, step(alternative.key, position))
                values[child] = structure.project(value, alternative, position)
                occurrence_types[child] = field_type
            return self._lower_node(
                match,
                branch.target,
                env.moved(values=values, types=occurrence_types),
                region,
            )
        if structure.lowering == "custom":
            return self._lower_custom_switch(match, switch, env, region, structure)
        return self._lower_family_switch(
            match, switch, env, region, cast(FamilyStructure, structure), motive
        )

    def _agree(
        self: _Elaborator, match: _Match, env: _Env, left: TypeExpr, right: TypeExpr
    ) -> None:
        """Require two branches of a test to produce one type.

        Parameters
        ----------
        match : _Match
            The match, blamed on failure.
        env : _Env
            The environment, whose expected type makes agreement checked
            by the kernel instead.
        left, right : TypeExpr
            The two types.

        Raises
        ------
        QiecDiagnosticError
            If no type is expected and the two differ.
        """
        if env.expected is None and left != right:
            self._fail(
                match.node,
                phrase(
                    "case branches produce ",
                    mention_static(left),
                    " and ",
                    mention_static(right),
                    "; both must agree",
                ),
                code="qiec-primitive",
            )

    def _lower_literal_switch(
        self: _Elaborator,
        match: _Match,
        switch: Switch,
        env: _Env,
        region: _Region,
        value: Value,
        type_: TypeExpr,
    ) -> tuple[Computation, TypeExpr]:
        """Lower a test of a literal domain to a chain of equality tests.

        Parameters
        ----------
        match : _Match
            The match.
        switch : Switch
            The switch.
        env : _Env
            The environment.
        region : _Region
            How leaves are lowered.
        value : Value
            The value tested.
        type_ : TypeExpr
            Its type: ``Int``, ``String``, or ``Fin e``, whose literals are
            positions and are compared with the value's position.

        Returns
        -------
        tuple[Computation, TypeExpr]
            The chain and the type it produces.
        """
        primitive = "eq_string" if type_ == STRING else "eq_int"
        literal_type = STRING if type_ == STRING else INT
        if fin_extent(type_) is not None:
            value = Ordinal(value=value, axis=type_, result_type=INT)
        result, result_type = self._lower_node(
            match, cast(int, switch.default), env, region
        )
        for branch in reversed(switch.branches):
            literal = LiteralValue(value=branch.literal, type=literal_type)
            test = self._primitive(
                primitive,
                (value, literal),
                match.node,
                (*match.path, "literal", switch.id, repr(branch.literal)),
            )
            then, then_type = self._lower_node(match, branch.target, env, region)
            self._agree(match, env, then_type, result_type)
            result = If(condition=test, then=then, otherwise=result)
        return result, result_type

    def _lower_position_switch(
        self: _Elaborator,
        match: _Match,
        switch: Switch,
        env: _Env,
        region: _Region,
        value: Value,
        type_: TypeExpr,
    ) -> tuple[Computation, TypeExpr]:
        """Lower a test of an element of ``Fin n`` to a chain on its position.

        Each branch names one position; the last arm is the default when
        the switch has one, and otherwise the last branch, which every
        element the earlier tests leave is, since coverage lists them all.

        Parameters
        ----------
        match : _Match
            The match.
        switch : Switch
            The switch.
        env : _Env
            The environment.
        region : _Region
            How leaves are lowered.
        value : Value
            The element tested.
        type_ : TypeExpr
            Its type, ``Fin n`` for a number ``n``.

        Returns
        -------
        tuple[Computation, TypeExpr]
            The chain and the type it produces.
        """
        position = Ordinal(value=value, axis=type_, result_type=INT)
        branches = list(switch.branches)
        last = switch.default if switch.default is not None else branches.pop().target
        result, result_type = self._lower_node(match, last, env, region)
        for branch in reversed(branches):
            test = self._primitive(
                "eq_int",
                (position, LiteralValue(value=int(cast(str, branch.key)), type=INT)),
                match.node,
                (*match.path, "position", switch.id, str(branch.key)),
            )
            then, then_type = self._lower_node(match, branch.target, env, region)
            self._agree(match, env, then_type, result_type)
            result = If(condition=test, then=then, otherwise=result)
        return result, result_type

    def _lower_custom_switch(
        self: _Elaborator,
        match: _Match,
        switch: Switch,
        env: _Env,
        region: _Region,
        structure: MatchStructure,
    ) -> tuple[Computation, TypeExpr]:
        """Lower a test a structure provider lowers itself.

        Parameters
        ----------
        match : _Match
            The match.
        switch : Switch
            The switch.
        env : _Env
            The environment.
        region : _Region
            How leaves are lowered.
        structure : MatchStructure
            The provider's structure.

        Returns
        -------
        tuple[Computation, TypeExpr]
            The provider's test and the type it produces.
        """
        occurrence = switch.occurrence
        alternatives = {item.key: item for item in structure.alternatives()}

        def arm(alternative: Alternative, target: int):
            def body(locals_: tuple[Local, ...]) -> tuple[Computation, TypeExpr]:
                context = env.context
                values = dict(env.values)
                types = dict(env.types)
                for position, local in enumerate(locals_):
                    context = context.extend(local)
                    child = (*occurrence, step(alternative.key, position))
                    values[child] = Var(local=local)
                    types[child] = local.type
                return self._lower_node(
                    match,
                    target,
                    env.moved(context=context, values=values, types=types),
                    region,
                )

            return body

        return structure.switch(
            env.values[occurrence],
            tuple(
                (
                    alternatives[cast(str, branch.key)],
                    arm(alternatives[cast(str, branch.key)], branch.target),
                )
                for branch in switch.branches
            ),
        )

    def _lower_family_switch(
        self: _Elaborator,
        match: _Match,
        switch: Switch,
        env: _Env,
        region: _Region,
        structure: FamilyStructure,
        motive: CaseMotive | None,
        stage: bool = True,
    ) -> tuple[Computation, TypeExpr]:
        """Lower a test of a family value to a core ``case``.

        Parameters
        ----------
        match : _Match
            The match.
        switch : Switch
            The switch.
        env : _Env
            The environment.
        region : _Region
            How leaves are lowered.
        structure : FamilyStructure
            The family's structure.
        motive : CaseMotive or None
            A dependent motive for a case's root test.
        stage : bool
            Whether a default subtree several branches share may be
            lowered once through a stage family.

        Returns
        -------
        tuple[Computation, TypeExpr]
            The case and the type it produces.
        """
        occurrence = switch.occurrence
        value = env.values[occurrence]
        alternatives = {item.key: item for item in structure.alternatives()}
        targets = [branch.target for branch in switch.branches]
        staged = (
            stage
            and motive is None
            and any(
                targets.count(target) > 1 and target in match.shared
                for target in targets
            )
        )
        if staged:
            return self._lower_staged_switch(match, switch, env, region, structure)
        branches: list[CaseBranch] = []
        result: TypeExpr | None = None
        for branch in switch.branches:
            alternative = alternatives[cast(str, branch.key)]
            constructor = structure.constructor(alternative)
            scope_id = self._branch_scope(match, switch, alternative, constructor)
            skolems = structure.skolems(alternative, scope_id)
            field_types = structure.field_types(alternative, skolems)
            target = match.tree.node(branch.target)
            names = self._field_names(
                switch, alternative, target, env, region, len(field_types)
            )
            fields = tuple(
                Local(name=name, type=field_type)
                for name, field_type in zip(names, field_types, strict=True)
            )
            context = env.context.with_static_scope(
                scope_id, _identities(skolems)
            ).with_givens(structure.refinement(alternative, skolems).givens)
            for field in fields:
                try:
                    context = context.extend(field)
                except KernelError as error:
                    self._fail_kernel(match.node, error)
            values = dict(env.values)
            types = dict(env.types)
            for position, field in enumerate(fields):
                child = (*occurrence, step(alternative.key, position))
                values[child] = Var(local=field)
                types[child] = field.type
            skolem_map = dict(env.skolems)
            skolem_map[(occurrence, alternative.key)] = skolems
            alternative_map = dict(env.alternatives)
            alternative_map[(occurrence, alternative.key)] = alternative
            prebound = env.prebound | {
                name for name in names if not name.startswith("__match")
            }
            inner = env.moved(
                values=values,
                types=types,
                skolems=skolem_map,
                alternatives=alternative_map,
                context=context,
                prebound=prebound,
            )
            region.minted.update(_identities(skolems))
            if motive is not None:
                inner = inner.with_(
                    expected=_motive_at_constructor(
                        motive, structure, constructor, skolems
                    )
                )
                body, body_type = self._lower_region(match, branch.target, inner)
            else:
                body, body_type = self._lower_node(match, branch.target, inner, region)
            if result is None:
                result = body_type
            elif motive is None:
                self._agree(match, env, result, body_type)
            branches.append(
                CaseBranch(
                    constructor=constructor.id,
                    static_arguments=skolems,
                    fields=fields,
                    body=body,
                    scope=scope_id,
                )
            )
        if motive is not None:
            final_motive = motive
            final_type = _motive_at(motive, env.types[occurrence], self._structure)
        else:
            final_type = env.expected if env.expected is not None else result
            if final_type is None:
                self._fail(
                    match.node,
                    "no branch of this case is reachable and no result type is "
                    "known; write `motive => T`",
                    code="qiec-index",
                )
            final_motive = CaseMotive(
                indices=_fresh_indices(structure.family, final_type),
                result_type=final_type,
            )
        return (
            Case(scrutinee=value, motive=final_motive, branches=tuple(branches)),
            final_type,
        )

    def _lower_staged_switch(
        self: _Elaborator,
        match: _Match,
        switch: Switch,
        env: _Env,
        region: _Region,
        structure: FamilyStructure,
    ) -> tuple[Computation, TypeExpr]:
        """Lower a family test whose default subtree several branches share.

        A first ``case`` returns a stage value: for an alternative some
        clause names, a stage constructor carrying its fields and statics;
        for the others, one shared constructor. A second ``case`` on the
        stage value lowers each named alternative's subtree and the shared
        subtree once each.

        Parameters
        ----------
        match : _Match
            The match.
        switch : Switch
            The switch.
        env : _Env
            The environment.
        region : _Region
            How leaves are lowered.
        structure : FamilyStructure
            The family's structure.

        Returns
        -------
        tuple[Computation, TypeExpr]
            The staged test and the type it produces.
        """
        occurrence = switch.occurrence
        value = env.values[occurrence]
        alternatives = {item.key: item for item in structure.alternatives()}
        targets = [branch.target for branch in switch.branches]
        shared_target = next(target for target in targets if targets.count(target) > 1)
        named = [branch for branch in switch.branches if branch.target != shared_target]
        start = given_equations(env.context.givens)
        before = solve_equations(start)
        known_rigid = set() if before is None else {key for key, _ in before.rigid}
        known_named = (
            set()
            if before is None
            else {key for key, _ in (*before.types, *before.indices, *before.effects)}
        )
        stage_inputs: list[_StageInput] = []
        for branch in switch.branches:
            alternative = alternatives[cast(str, branch.key)]
            constructor = structure.constructor(alternative)
            scope_id = self._branch_scope(match, switch, alternative, constructor)
            skolems = structure.skolems(alternative, scope_id)
            refinement = structure.refinement(alternative, skolems)
            unifier = solve_equations((*start, *given_equations(refinement.givens)))
            own = set(_identities(skolems))
            if (
                unifier is None
                or any(
                    key not in own and key not in known_rigid
                    for key, _ in unifier.rigid
                )
                or any(
                    key not in known_named
                    for key, _ in (*unifier.types, *unifier.indices, *unifier.effects)
                )
            ):
                # The branch's equations constrain a variable bound outside
                # it, which a stage value cannot carry: no sharing here.
                return self._lower_family_switch(
                    match, switch, env, region, structure, None, stage=False
                )
            solved = {key for key, _ in unifier.rigid}
            types = structure.field_types(alternative, skolems)
            stage_inputs.append(
                _StageInput(
                    alternative=alternative,
                    constructor=constructor,
                    scope=scope_id,
                    skolems=skolems,
                    types=types,
                    refined=tuple(
                        cast(TypeExpr, apply_unifier(t, unifier)) for t in types
                    ),
                    kept=tuple(
                        skolem
                        for skolem in skolems
                        if cast(StaticVariable, skolem).identity not in solved
                    ),
                    unifier=unifier,
                )
            )
        minted_ids = {
            identity for item in stage_inputs for identity in _identities(item.skolems)
        }
        parameters: list[StaticVariable] = []
        for item in stage_inputs:
            for field_type in item.refined:
                for variable in free_statics(field_type):
                    if variable.identity in minted_ids or variable in parameters:
                        continue
                    parameters.append(variable)
        names = tuple(f"p{position}" for position in range(len(parameters)))
        family_id = FamilyId.owned(
            self.source.module_name,
            declaration_of(match.path),
            "stage",
            match.path,
            switch.id,
        )
        family_name = _generated_name("__stage", family_id)
        stage_constructors: dict[str, ConstructorDecl] = {}
        default_id = ConstructorId.derive(family_id, "default")
        for item in stage_inputs:
            alternative = item.alternative
            if all(branch.key != alternative.key for branch in named):
                continue
            kept = cast(tuple[StaticVariable, ...], item.kept)
            local_names = tuple(f"t{position}" for position in range(len(kept)))
            variables = (*parameters, *kept)
            stage_constructors[alternative.key] = ConstructorDecl(
                id=ConstructorId.derive(family_id, "alternative", alternative.key),
                family=family_id,
                name=f"{family_name}_{alternative.name}",
                telescope=tuple(
                    binder_for(skolem, name)
                    for skolem, name in zip(kept, local_names, strict=True)
                ),
                fields=tuple(
                    FieldDef(
                        name=f"arg{position}",
                        type=abstract(field_type, variables, (*names, *local_names)),
                    )
                    for position, field_type in enumerate(item.refined)
                ),
                result_indices=(),
            )
        default = ConstructorDecl(
            id=default_id,
            family=family_id,
            name=f"{family_name}_default",
            telescope=(),
            fields=(),
            result_indices=(),
        )
        family = FamilyDecl(
            id=family_id,
            name=family_name,
            parameters=tuple(
                binder_for(variable, name)
                for variable, name in zip(parameters, names, strict=True)
            ),
            indices=(),
            constructors=(
                *(item.id for item in stage_constructors.values()),
                default_id,
            ),
        )
        self._register_generated(
            family, (*stage_constructors.values(), default), match.node
        )
        stage_type = TypeApplication(
            constructor=family.type_constructor, arguments=tuple(parameters)
        )
        first_branches: list[CaseBranch] = []
        for item in stage_inputs:
            constructor, scope_id, skolems = item.constructor, item.scope, item.skolems
            fields = tuple(
                Local(
                    name=_fresh(f"__match_{switch.id}_{position}", env.context),
                    type=field_type,
                )
                for position, field_type in enumerate(item.types)
            )
            stage = stage_constructors.get(item.alternative.key)
            returned = ConstructorValue(
                constructor=default_id if stage is None else stage.id,
                static_arguments=(
                    tuple(parameters) if stage is None else (*parameters, *item.kept)
                ),
                fields=()
                if stage is None
                else tuple(Var(local=field) for field in fields),
                result_type=stage_type,
            )
            first_branches.append(
                CaseBranch(
                    constructor=constructor.id,
                    static_arguments=skolems,
                    fields=fields,
                    body=Return(value=returned),
                    scope=scope_id,
                )
            )
        first = Case(
            scrutinee=value,
            motive=CaseMotive(
                indices=_fresh_indices(structure.family, stage_type),
                result_type=stage_type,
            ),
            branches=tuple(first_branches),
        )
        stage_local = Local(
            name=_fresh(f"__stage_{switch.id}", env.context), type=stage_type
        )
        context = env.context.extend(stage_local)
        second_branches: list[CaseBranch] = []
        result: TypeExpr | None = None
        inputs = {item.alternative.key: item for item in stage_inputs}
        for branch in named:
            alternative = alternatives[cast(str, branch.key)]
            stage = stage_constructors[alternative.key]
            item = inputs[alternative.key]
            scope_id = StaticScopeId.owned(
                self.source.module_name,
                declaration_of(match.path),
                match.path,
                "stage",
                switch.id,
                alternative.key,
            )
            skolems = constructor_skolems(stage, scope_id)
            substitution = StaticSubstitution(
                types=(
                    *instantiate_telescope(family.parameters, tuple(parameters)).types,
                    *instantiate_telescope(stage.telescope, skolems).types,
                ),
                indices=(
                    *instantiate_telescope(
                        family.parameters, tuple(parameters)
                    ).indices,
                    *instantiate_telescope(stage.telescope, skolems).indices,
                ),
                effects=(
                    *instantiate_telescope(
                        family.parameters, tuple(parameters)
                    ).effects,
                    *instantiate_telescope(stage.telescope, skolems).effects,
                ),
            )
            fields = tuple(
                Local(
                    name=_fresh(f"__match_{switch.id}_{position}", context),
                    type=substitute_type(field.type, substitution),
                )
                for position, field in enumerate(stage.fields)
            )
            branch_context = context.with_static_scope(scope_id, _identities(skolems))
            values = dict(env.values)
            types = dict(env.types)
            for position, field in enumerate(fields):
                branch_context = branch_context.extend(field)
                child = (*occurrence, step(alternative.key, position))
                values[child] = Var(local=field)
                types[child] = field.type
            renaming = StaticSubstitution(
                rigid=tuple(
                    (identity, fresh)
                    for identity, fresh in zip(
                        _identities(item.kept), skolems, strict=True
                    )
                )
            )
            skolem_map = dict(env.skolems)
            skolem_map[(occurrence, alternative.key)] = tuple(
                substitute_static(apply_unifier(original, item.unifier), renaming)
                for original in item.skolems
            )
            alternative_map = dict(env.alternatives)
            alternative_map[(occurrence, alternative.key)] = alternative
            region.minted.update(_identities(skolems))
            body, body_type = self._lower_node(
                match,
                branch.target,
                env.moved(
                    values=values,
                    types=types,
                    skolems=skolem_map,
                    alternatives=alternative_map,
                    context=branch_context,
                ),
                region,
            )
            if result is None:
                result = body_type
            else:
                self._agree(match, env, result, body_type)
            second_branches.append(
                CaseBranch(
                    constructor=stage.id,
                    static_arguments=skolems,
                    fields=fields,
                    body=body,
                    scope=scope_id,
                )
            )
        default_scope = StaticScopeId.owned(
            self.source.module_name,
            declaration_of(match.path),
            match.path,
            "stage",
            switch.id,
            "default",
        )
        body, body_type = self._lower_node(
            match,
            shared_target,
            env.moved(context=context.with_static_scope(default_scope, ())),
            region,
        )
        if result is not None:
            self._agree(match, env, result, body_type)
        final_type = env.expected if env.expected is not None else body_type
        second_branches.append(
            CaseBranch(
                constructor=default_id,
                static_arguments=(),
                fields=(),
                body=body,
                scope=default_scope,
            )
        )
        second = Case(
            scrutinee=Var(local=stage_local),
            motive=CaseMotive(indices=(), result_type=final_type),
            branches=tuple(second_branches),
        )
        return Bind(binder=stage_local, first=first, then=second), final_type

    def _branch_scope(
        self: _Elaborator,
        match: _Match,
        switch: Switch,
        alternative: Alternative,
        constructor: ConstructorDecl,
    ) -> StaticScopeId:
        """The static scope of one branch of a family test.

        The root test of a match uses the scope a one-level ``case``
        branch always had, keyed by the first clause naming the
        constructor, so a match written without nested patterns lowers to
        exactly the core term it always did.

        Parameters
        ----------
        match : _Match
            The match.
        switch : Switch
            The test.
        alternative : Alternative
            The branch's alternative.
        constructor : ConstructorDecl
            Its constructor.

        Returns
        -------
        StaticScopeId
            The scope.
        """
        if switch.occurrence == () and switch.id == match.tree.root:
            position = _first_clause(match.resolved, alternative.key)
            return StaticScopeId.owned(
                self.source.module_name,
                declaration_of(match.path),
                match.path,
                "branch",
                position,
                constructor.id,
            )
        return StaticScopeId.owned(
            self.source.module_name,
            declaration_of(match.path),
            match.path,
            "test",
            switch.id,
            "branch",
            constructor.id,
        )

    def _field_names(
        self: _Elaborator,
        switch: Switch,
        alternative: Alternative,
        target: object,
        env: _Env,
        region: _Region,
        count: int,
    ) -> tuple[str, ...]:
        """Names for the locals a family branch binds its fields to.

        When the branch goes straight to a clause that binds a field to a
        name, the field local takes that name, so a one-level ``case``
        lowers as it always did. Other fields get fresh names.

        Parameters
        ----------
        switch : Switch
            The test.
        alternative : Alternative
            The branch's alternative.
        target : object
            The node the branch continues at.
        env : _Env
            The environment.
        region : _Region
            How leaves are lowered.
        count : int
            The number of fields.

        Returns
        -------
        tuple[str, ...]
            One name per field.
        """
        names: list[str] = []
        taken = {local.name for local in env.context.locals}
        direct: dict[int, str] = {}
        if isinstance(target, Leaf) and not target.guarded and not region.select:
            for binding in target.values:
                if (
                    binding.variable is not None
                    or len(binding.occurrence) != len(switch.occurrence) + 1
                ):
                    continue
                if binding.occurrence[:-1] != switch.occurrence:
                    continue
                key, position = parse_step(binding.occurrence[-1])
                if (
                    key == alternative.key
                    and position not in direct
                    and (binding.name not in env.prebound)
                ):
                    direct[position] = binding.name
        for position in range(count):
            name = direct.get(position)
            if name is None or name in taken:
                name = _fresh(f"__match_{switch.id}_{position}", env.context, taken)
            taken.add(name)
            names.append(name)
        return tuple(names)


def _render_partial(term: StaticArgument) -> tuple[str | Mention, ...]:
    """A static term, writing ``_`` for each unsolved metavariable.

    Parameters
    ----------
    term : StaticArgument
        A term that may mention metavariables.

    Returns
    -------
    tuple[str | Mention, ...]
        The one piece of a phrase that mentions it.
    """
    return (mention_static(term, blank_unsolved=True),)


def _name_of(term: StaticArgument) -> str:
    """The name of a static variable.

    Parameters
    ----------
    term : StaticArgument
        A variable.

    Returns
    -------
    str
        Its name.
    """
    assert isinstance(term, TypeVariable | IndexVariable | EffectVariable)
    return term.name


def _fresh(stem: str, context: CheckContext, taken: set[str] | None = None) -> str:
    """A local name not bound in a context.

    Parameters
    ----------
    stem : str
        The preferred name.
    context : CheckContext
        The bindings it must avoid.
    taken : set[str] or None
        Further names to avoid.

    Returns
    -------
    str
        The stem, or the stem with the smallest numeric suffix that is
        free.
    """
    used = {local.name for local in context.locals} | (taken or set())
    name = stem
    suffix = 0
    while name in used:
        suffix += 1
        name = f"{stem}_{suffix}"
    return name


def _generated_name(stem: str, family: FamilyId) -> str:
    """A generated family's name, derived from its identity.

    Parameters
    ----------
    stem : str
        The kind of family.
    family : FamilyId
        Its identity.

    Returns
    -------
    str
        A name no authored identifier spells, since authored names do not
        begin with two underscores followed by these stems and a digest.
    """
    return f"{stem}_{family.digest[:16]}"


def _identities(statics: tuple[StaticArgument, ...]) -> tuple[StaticVariableId, ...]:
    """The identities of rigid variables.

    Parameters
    ----------
    statics : tuple[StaticArgument, ...]
        Skolems.

    Returns
    -------
    tuple
        Their identities, skipping any without one.
    """
    return tuple(
        static.identity
        for static in statics
        if isinstance(static, TypeVariable | IndexVariable | EffectVariable)
        and static.identity is not None
    )


def _minted(region: _Region, variable: StaticVariable) -> bool:
    """Whether a static variable was minted inside a region.

    Parameters
    ----------
    region : _Region
        The region.
    variable : StaticVariable
        The variable.

    Returns
    -------
    bool
        True for a skolem of a test inside the region.
    """
    return variable.identity is not None and variable.identity in region.minted


def _leaf_minted(
    region: _Region,
    values: list[tuple[ValueBinding, Value, TypeExpr]],
    statics: dict[str, StaticArgument],
) -> tuple[StaticVariable, ...]:
    """The region-minted statics a leaf passes to its body.

    Parameters
    ----------
    region : _Region
        The region.
    values : list[tuple[ValueBinding, Value, TypeExpr]]
        The leaf's value bindings.
    statics : dict[str, StaticArgument]
        The leaf's static bindings.

    Returns
    -------
    tuple[StaticVariable, ...]
        In order of first occurrence across the value types and then the
        static names.
    """
    found: list[StaticVariable] = []
    for _binding, _value, type_ in values:
        found.extend(
            variable for variable in free_statics(type_) if _minted(region, variable)
        )
    for static in statics.values():
        found.extend(
            variable for variable in free_statics(static) if _minted(region, variable)
        )
    return tuple(dict.fromkeys(found))


def _selector_substitution(
    selector: _Selector,
    constructor: ConstructorDecl,
    skolems: tuple[StaticArgument, ...],
) -> StaticSubstitution:
    """The substitution instantiating a selector constructor in a branch.

    Parameters
    ----------
    selector : _Selector
        The selector.
    constructor : ConstructorDecl
        One of its constructors.
    skolems : tuple[StaticArgument, ...]
        The branch's skolems for the constructor's telescope.

    Returns
    -------
    StaticSubstitution
        The family parameters at the selector's arguments and the
        telescope at the skolems.
    """
    parameters = instantiate_telescope(selector.family.parameters, selector.parameters)
    local = instantiate_telescope(constructor.telescope, skolems)
    return StaticSubstitution(
        types=(*parameters.types, *local.types),
        indices=(*parameters.indices, *local.indices),
        effects=(*parameters.effects, *local.effects),
    )


def _wrap(locals_: list[Local], sources: list[Value], body: Computation) -> Computation:
    """Bind locals to values around a computation.

    Parameters
    ----------
    locals_ : list[Local]
        The locals, outermost first.
    sources : list[Value]
        Their values.
    body : Computation
        The computation in their scope.

    Returns
    -------
    Computation
        Nested binds of returned values.
    """
    result = body
    for local, source in reversed(list(zip(locals_, sources, strict=True))):
        result = Bind(binder=local, first=Return(value=source), then=result)
    return result


def _first_clause(resolved: tuple[ResolvedPattern, ...], key: str) -> int:
    """The first clause whose root pattern can match an alternative.

    Parameters
    ----------
    resolved : tuple[ResolvedPattern, ...]
        The resolved patterns.
    key : str
        The alternative.

    Returns
    -------
    int
        The position of the first clause naming the alternative at its
        root, else of the first clause whose root matches anything.
    """
    for position, pattern in enumerate(resolved):
        if key in _root_keys(pattern):
            return position
    for position, pattern in enumerate(resolved):
        if _root_irrefutable(pattern):
            return position
    return 0


def _root_keys(pattern: ResolvedPattern) -> tuple[str, ...]:
    """The alternatives a pattern names at its root.

    Parameters
    ----------
    pattern : ResolvedPattern
        The pattern.

    Returns
    -------
    tuple[str, ...]
        The keys.
    """
    if isinstance(pattern, RAlternative):
        return (pattern.alternative.key,)
    if isinstance(pattern, RAs):
        return _root_keys(pattern.pattern)
    if isinstance(pattern, ROr):
        return tuple(key for item in pattern.alternatives for key in _root_keys(item))
    return ()


def _root_irrefutable(pattern: ResolvedPattern) -> bool:
    """Whether a pattern matches any value at its root.

    Parameters
    ----------
    pattern : ResolvedPattern
        The pattern.

    Returns
    -------
    bool
        True for a wildcard or variable, possibly under an as-pattern.
    """
    if isinstance(pattern, RAs):
        return _root_irrefutable(pattern.pattern)
    return not isinstance(pattern, RAlternative | ROr) and not isinstance(
        pattern, RBinder
    )


def _shared_nodes(tree: DecisionTree) -> frozenset[int]:
    """The subtrees worth lowering once although several edges reach them.

    Parameters
    ----------
    tree : DecisionTree
        The tree.

    Returns
    -------
    frozenset[int]
        Every node more than one edge reaches, except a leaf with no
        guard, which a selector-mode lowering copies at no cost.
    """
    shared: set[int] = set()
    for identity, count in tree.references().items():
        if count < 2:
            continue
        node = tree.node(identity)
        if isinstance(node, Leaf) and not node.guarded:
            continue
        shared.add(identity)
    return frozenset(shared)


def _subtree_leaf_counts(
    tree: DecisionTree, root: int, shared: frozenset[int]
) -> dict[int, int]:
    """How often each clause body would be lowered below one node.

    Parameters
    ----------
    tree : DecisionTree
        The tree.
    root : int
        The subtree's root.
    shared : frozenset[int]
        Nodes lowered once.

    Returns
    -------
    dict[int, int]
        Leaf counts per clause in the subtree.
    """
    sub = DecisionTree(nodes=tree.nodes, root=root)
    return leaf_counts(sub, shared)


def _root_uses(tree: DecisionTree) -> int:
    """How many places read the scrutinee itself.

    Parameters
    ----------
    tree : DecisionTree
        The tree.

    Returns
    -------
    int
        Tests of the root occurrence plus clause bindings of it, counted
        once per node.
    """
    uses = 0
    for node in tree.nodes:
        if isinstance(node, Switch) and node.occurrence == ():
            uses += 1
        if isinstance(node, Leaf):
            uses += sum(
                1
                for binding in node.values
                if binding.occurrence == () and binding.variable is None
            )
    return uses


def _constructor_id(elaborator: _Elaborator, key: str) -> ConstructorId | None:
    """The constructor that builds a bound variable.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator.
    key : str
        A constructor identity's text, or the name of an index sort.

    Returns
    -------
    ConstructorId or None
        The identity; ``None`` for an index sort, whose variables are plain
        indices.
    """
    for identity in elaborator.registry.constructors:
        if str(identity) == key:
            return identity
    return None


def _fresh_indices(family: FamilyDecl, result: TypeExpr) -> Telescope:
    """Index binders for a motive that does not depend on them.

    Parameters
    ----------
    family : FamilyDecl
        The family matched.
    result : TypeExpr
        The motive's result type, whose names the binders avoid.

    Returns
    -------
    Telescope
        One binder per family index, of its sort or kind, named so that
        no variable of the result type is captured.
    """
    taken = {variable.name for variable in free_statics(result)}
    binders: list[TelescopeBinder] = []
    for position, binder in enumerate(family.indices):
        name = f"__index_{position}"
        while name in taken:
            name += "_"
        if isinstance(binder, IndexBinder):
            binders.append(IndexBinder(name=name, sort=binder.sort, refinable=True))
        else:
            binders.append(binder.with_(name=name))
    return tuple(binders)


def _motive_at(
    motive: CaseMotive,
    type_: TypeExpr,
    structure_of_type: object,
) -> TypeExpr:
    """A motive's result at a scrutinee type's indices.

    Parameters
    ----------
    motive : CaseMotive
        The motive.
    type_ : TypeExpr
        The scrutinee's type.
    structure_of_type : object
        Unused; the indices are read from the type.

    Returns
    -------
    TypeExpr
        The result type at the scrutinee's indices.
    """
    del structure_of_type
    assert isinstance(type_, TypeApplication)
    count = len(type_.arguments) - len(motive.indices)
    substitution = instantiate_telescope(motive.indices, type_.arguments[count:])
    return substitute_type(motive.result_type, substitution)


def _motive_at_constructor(
    motive: CaseMotive,
    structure: FamilyStructure,
    constructor: ConstructorDecl,
    skolems: tuple[StaticArgument, ...],
) -> TypeExpr:
    """A motive's result at the indices a constructor fixes.

    Parameters
    ----------
    motive : CaseMotive
        The motive.
    structure : FamilyStructure
        The scrutinee's structure.
    constructor : ConstructorDecl
        The constructor.
    skolems : tuple[StaticArgument, ...]
        The branch's skolems.

    Returns
    -------
    TypeExpr
        The branch's expected type.
    """
    count = len(structure.family.parameters)
    parameters = instantiate_telescope(
        structure.family.parameters, structure.type.arguments[:count]
    )
    local = instantiate_telescope(constructor.telescope, skolems)
    substitution = StaticSubstitution(
        types=(*parameters.types, *local.types),
        indices=(*parameters.indices, *local.indices),
        effects=(*parameters.effects, *local.effects),
    )
    indices = tuple(
        substitute_static(index, substitution) for index in constructor.result_indices
    )
    return substitute_type(
        motive.result_type, instantiate_telescope(motive.indices, indices)
    )


def _pattern_names(pattern: surface.QiecPattern) -> set[str]:
    """Every bare name a pattern mentions.

    Parameters
    ----------
    pattern : surface.QiecPattern
        The pattern.

    Returns
    -------
    set[str]
        The names of its name patterns, as-pattern names, and binder
        names.
    """
    if isinstance(pattern, surface.QiecNamePattern):
        return {pattern.name}
    if isinstance(pattern, surface.QiecConstructorPattern):
        return set().union(*(_pattern_names(item) for item in pattern.arguments))
    if isinstance(pattern, surface.QiecTuplePattern):
        return set().union(*(_pattern_names(item) for item in pattern.items))
    if isinstance(pattern, surface.QiecOrPattern):
        return set().union(*(_pattern_names(item) for item in pattern.alternatives))
    if isinstance(pattern, surface.QiecAsPattern):
        return {pattern.name} | _pattern_names(pattern.pattern)
    if isinstance(pattern, surface.QiecBinderPattern):
        return set(pattern.binders) | _pattern_names(pattern.body)
    if isinstance(pattern, surface.QiecRecordPattern):
        names: set[str] = set()
        for field in pattern.fields:
            names |= (
                {field.label}
                if field.pattern is None
                else _pattern_names(field.pattern)
            )
        return names
    return set()


def _or_alternative(
    pattern: surface.QiecPattern, choices: tuple[int, ...]
) -> surface.QiecPattern:
    """The or-pattern alternative a sequence of choices selects first.

    Parameters
    ----------
    pattern : surface.QiecPattern
        The clause's pattern.
    choices : tuple[int, ...]
        Or-pattern choices in left-to-right order.

    Returns
    -------
    surface.QiecPattern
        The alternative chosen by the last choice, for blame.
    """
    found: list[surface.QiecPattern] = []

    def walk(node: surface.QiecPattern) -> None:
        if isinstance(node, surface.QiecOrPattern):
            index = len(found)
            if index < len(choices):
                chosen = node.alternatives[choices[index]]
                found.append(chosen)
                walk(chosen)
            return
        children: tuple[surface.QiecPattern, ...] = ()
        if isinstance(node, surface.QiecConstructorPattern):
            children = node.arguments
        elif isinstance(node, surface.QiecTuplePattern):
            children = node.items
        elif isinstance(node, surface.QiecAsPattern):
            children = (node.pattern,)
        elif isinstance(node, surface.QiecBinderPattern):
            children = (node.body,)
        elif isinstance(node, surface.QiecRecordPattern):
            children = tuple(
                field.pattern for field in node.fields if field.pattern is not None
            )
        for child in children:
            walk(child)

    walk(pattern)
    return found[-1] if found else pattern


__all__: list[str] = []
