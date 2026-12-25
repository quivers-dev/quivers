"""Resolve authored patterns against the types they are checked against.

Patterns are checked, never synthesized: the type a pattern is matched
against selects the alternatives its names refer to. A constructor name is
read among the alternatives of that type, so two families may declare the
same constructor name without a pattern ever being ambiguous; a bare name
is a nullary alternative of that type when it declares one and a variable
otherwise; a literal is admitted only by a type whose values are literals.

Pattern synonyms are expanded during resolution, in the environment of
their use, so coverage and compilation see the patterns they stand for.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Literal

import didactic.api as dx

from quivers._values import OPAQUE_BY_IDENTITY, OPAQUE_BY_VALUE, ValueModel
from quivers.dsl.ast_nodes import (
    LetExprBool,
    LetExprLiteral,
    LetExprString,
    LetExprUnit,
    QiecAsPattern,
    QiecBinderPattern,
    QiecConstructorPattern,
    QiecLiteralPattern,
    QiecNamePattern,
    QiecOrPattern,
    QiecPattern,
    QiecPatternSynonymDecl,
    QiecRecordPattern,
    QiecTuplePattern,
    QiecTypeExpr,
    QiecWildcardPattern,
)
from quivers.dsl.patterns.structures import (
    FALSE,
    TRUE,
    UNIT_VALUE,
    Alternative,
    MatchStructure,
    position_alternative,
)
from quivers.qiec.identifiers import StaticScopeId
from quivers.qiec.names import module_qualified, split_module
from quivers.qiec.types import (
    BOOL,
    INT,
    STRING,
    UNIT,
    TypeApplication,
    TypeExpr,
    fin_extent,
    guaranteed_size,
    render_static,
)
from quivers.qiec.phrases import Mention, Phrase, mention_name, mention_static, phrase


class PatternError(Exception):
    """A pattern that cannot be resolved, located at an authored node.

    Parameters
    ----------
    node : object
        The authored node to blame, carrying ``line`` and ``col``.
    message : str | Phrase
        What is wrong and what to write instead: text, or a phrase that
        keeps the types it mentions.
    code : str
        The diagnostic code.
    operand : TypeExpr | None
        The type matched against, when the pattern names a constructor it
        does not have or has a form its values do not take: matching needs
        that type's constructors known.
    """

    def __init__(
        self,
        node: object,
        message: str | Phrase,
        code: str = "qiec-pattern",
        *,
        operand: TypeExpr | None = None,
    ):
        self.phrase = message if isinstance(message, Phrase) else None
        self.message = message if isinstance(message, str) else message.render()
        super().__init__(self.message)
        self.node = node
        self.code = code
        self.operand = operand


class ResolvedPattern(dx.TaggedUnion, discriminator="kind"):
    """A pattern whose names are resolved against its type."""


class RWildcard(ResolvedPattern):
    """Matches anything and binds nothing.

    Parameters
    ----------
    line, col
        The source position.
    kind
        The discriminator.
    """

    line: int = 0
    col: int = 0
    kind: Literal["wildcard"] = "wildcard"


class RVariable(ResolvedPattern):
    """Matches anything and binds it to a name.

    Parameters
    ----------
    name
        The name bound.
    annotation
        The authored type the value must have, or ``None``.
    line, col
        The source position.
    kind
        The discriminator.
    """

    name: str
    annotation: QiecTypeExpr | None = None
    line: int = 0
    col: int = 0
    kind: Literal["variable"] = "variable"


class RAlternative(ResolvedPattern):
    """Matches values built by one alternative, field by field.

    Parameters
    ----------
    alternative
        The alternative matched.
    statics
        The names given to the alternative's static binders, in order, or
        empty when the pattern names none.
    arguments
        One sub-pattern per field.
    line, col
        The source position.
    kind
        The discriminator.
    """

    alternative: Alternative
    statics: tuple[str, ...] = ()
    arguments: tuple[ResolvedPattern, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["alternative"] = "alternative"


class RLiteral(ResolvedPattern):
    """Matches one literal of an infinite literal domain.

    Parameters
    ----------
    value
        The literal.
    line, col
        The source position.
    kind
        The discriminator.
    """

    value: int | str
    line: int = 0
    col: int = 0
    kind: Literal["literal"] = "literal"


class ROr(ResolvedPattern):
    """Matches when one of its alternatives does, trying them in order.

    Parameters
    ----------
    alternatives
        The alternatives.
    line, col
        The source position.
    kind
        The discriminator.
    """

    alternatives: tuple[ResolvedPattern, ...]
    line: int = 0
    col: int = 0
    kind: Literal["or"] = "or"


class RAs(ResolvedPattern):
    """Matches a pattern and binds the whole value to a name.

    Parameters
    ----------
    pattern
        The pattern matched.
    name
        The name bound to the whole value.
    line, col
        The source position.
    kind
        The discriminator.
    """

    pattern: ResolvedPattern
    name: str
    line: int = 0
    col: int = 0
    kind: Literal["as"] = "as"


class RBinder(ResolvedPattern):
    """Opens a field that binds variables, naming them.

    Parameters
    ----------
    names
        The names given to the bound variables, in binding order.
    variables
        What builds each bound variable: the key of an alternative, or the
        name of an index sort.
    body
        The pattern the field is matched against.
    line, col
        The source position.
    kind
        The discriminator.
    """

    names: tuple[str, ...]
    variables: tuple[str, ...]
    body: ResolvedPattern
    line: int = 0
    col: int = 0
    kind: Literal["binder"] = "binder"


type StructureOf = Callable[[TypeExpr], MatchStructure]
"""Describe the matching structure of a type."""


class _Frame(ValueModel):
    """The environment of a pattern synonym's definition during a use.

    Parameters
    ----------
    synonym
        The synonym being expanded.
    arguments
        The use's sub-pattern for each parameter, with the frame they
        resolve in.
    statics
        The use's name for each of the synonym's static binders.
    """

    synonym: QiecPatternSynonymDecl = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    arguments: dict[str, tuple[QiecPattern, "_Frame | None"]] = dx.field(
        default_factory=dict, opaque=True, extras=OPAQUE_BY_VALUE
    )
    statics: dict[str, str] = dx.field(
        default_factory=dict, opaque=True, extras=OPAQUE_BY_VALUE
    )


def resolution_statics(
    structure: MatchStructure, alternative: Alternative
) -> tuple[TypeExpr, ...]:
    """The field types of an alternative at canonical resolution skolems.

    Parameters
    ----------
    structure : MatchStructure
        The structure of the type matched.
    alternative : Alternative
        One of its alternatives.

    Returns
    -------
    tuple[TypeExpr, ...]
        The field types, with the alternative's statics as rigid
        variables of a scope derived from the type and the alternative.
    """
    scope = StaticScopeId.derive("pattern-resolution", structure.type, alternative.key)
    return structure.field_types(alternative, structure.skolems(alternative, scope))


class PatternResolver(ValueModel):
    """Resolves the authored patterns of one module.

    Parameters
    ----------
    structure_of
        Describes the matching structure of a type.
    synonyms
        The module's pattern synonyms, by name.
    """

    structure_of: StructureOf = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    synonyms: Mapping[str, QiecPatternSynonymDecl] = dx.field(
        default_factory=dict, opaque=True, extras=OPAQUE_BY_VALUE
    )

    def resolve(self, pattern: QiecPattern, type_: TypeExpr) -> ResolvedPattern:
        """Resolve a pattern against the type it is checked against.

        Parameters
        ----------
        pattern : QiecPattern
            The authored pattern.
        type_ : TypeExpr
            The type of the values it matches.

        Returns
        -------
        ResolvedPattern
            The pattern with every name resolved.

        Raises
        ------
        PatternError
            If a name is not an alternative of the type, a constructor is
            given the wrong number of fields or static names, a literal
            does not belong to the type, a binder pattern does not match
            the field's declared binding arity, the alternatives of an
            or-pattern bind different names or types, a name is bound
            twice, or a synonym is used wrongly.
        """
        resolved = self._resolve(pattern, type_, None, ())
        self._check_linear(resolved, pattern)
        return resolved

    def bound_types(
        self, pattern: ResolvedPattern, type_: TypeExpr
    ) -> dict[str, TypeExpr]:
        """The type of every variable a resolved pattern binds.

        Parameters
        ----------
        pattern : ResolvedPattern
            The resolved pattern.
        type_ : TypeExpr
            The type it matches.

        Returns
        -------
        dict[str, TypeExpr]
            The variables and their types at resolution skolems.
        """
        found: dict[str, TypeExpr] = {}
        self._collect_types(pattern, type_, found)
        return found

    def _collect_types(
        self, pattern: ResolvedPattern, type_: TypeExpr, found: dict[str, TypeExpr]
    ) -> None:
        """Accumulate the variables of a pattern and their types.

        Parameters
        ----------
        pattern : ResolvedPattern
            The pattern.
        type_ : TypeExpr
            The type it matches.
        found : dict[str, TypeExpr]
            The bindings found so far, extended in place.
        """
        if isinstance(pattern, RVariable):
            found[pattern.name] = type_
        elif isinstance(pattern, RAs):
            found[pattern.name] = type_
            self._collect_types(pattern.pattern, type_, found)
        elif isinstance(pattern, ROr):
            for alternative in pattern.alternatives:
                self._collect_types(alternative, type_, found)
        elif isinstance(pattern, RBinder):
            self._collect_types(pattern.body, type_, found)
        elif isinstance(pattern, RAlternative):
            structure = self.structure_of(type_)
            fields = resolution_statics(structure, pattern.alternative)
            for argument, field in zip(pattern.arguments, fields, strict=True):
                self._collect_types(argument, field, found)

    def _resolve(
        self,
        pattern: QiecPattern,
        type_: TypeExpr,
        frame: _Frame | None,
        expanding: tuple[str, ...],
    ) -> ResolvedPattern:
        """Resolve one pattern in a synonym frame.

        Parameters
        ----------
        pattern : QiecPattern
            The authored pattern.
        type_ : TypeExpr
            The type it is checked against.
        frame : _Frame or None
            The synonym whose definition the pattern belongs to, or
            ``None`` for a pattern the user wrote at the use site.
        expanding : tuple[str, ...]
            The synonyms being expanded, outermost first, to refuse a
            synonym defined in terms of itself.

        Returns
        -------
        ResolvedPattern
            The resolved pattern.

        Raises
        ------
        PatternError
            As for `resolve`.
        """
        structure = self.structure_of(type_)
        if isinstance(pattern, QiecWildcardPattern):
            return RWildcard(line=pattern.line, col=pattern.col)
        if isinstance(pattern, QiecNamePattern):
            return self._resolve_name(pattern, type_, structure, frame, expanding)
        if isinstance(pattern, QiecConstructorPattern):
            return self._resolve_constructor(
                pattern, type_, structure, frame, expanding
            )
        if isinstance(pattern, QiecLiteralPattern):
            return self._resolve_literal(pattern, type_, structure)
        if isinstance(pattern, QiecTuplePattern):
            choices = structure.alternatives()
            if (
                structure.lowering != "product"
                or len(choices) != 1
                or (
                    choices[0].form != "tuple" or choices[0].arity != len(pattern.items)
                )
            ):
                raise PatternError(
                    pattern,
                    phrase(
                        f"a tuple pattern of {len(pattern.items)} components cannot "
                        "match a value of type ",
                        mention_static(type_),
                    ),
                    operand=type_,
                )
            alternative = choices[0]
            fields = resolution_statics(structure, alternative)
            return RAlternative(
                alternative=alternative,
                arguments=tuple(
                    self._resolve(item, field, frame, expanding)
                    for item, field in zip(pattern.items, fields, strict=True)
                ),
                line=pattern.line,
                col=pattern.col,
            )
        if isinstance(pattern, QiecRecordPattern):
            return self._resolve_record(pattern, type_, structure, frame, expanding)
        if isinstance(pattern, QiecOrPattern):
            alternatives = tuple(
                self._resolve(item, type_, frame, expanding)
                for item in pattern.alternatives
            )
            self._check_or(pattern, alternatives, type_)
            return ROr(alternatives=alternatives, line=pattern.line, col=pattern.col)
        if isinstance(pattern, QiecAsPattern):
            return RAs(
                pattern=self._resolve(pattern.pattern, type_, frame, expanding),
                name=pattern.name,
                line=pattern.line,
                col=pattern.col,
            )
        if isinstance(pattern, QiecBinderPattern):
            raise PatternError(
                pattern,
                "a binder pattern `x. p` opens a constructor field that binds "
                "variables, so it is written only as a constructor argument",
            )
        raise PatternError(pattern, f"unknown pattern form {type(pattern).__name__}")

    def _named(self, structure: MatchStructure, name: str) -> tuple[Alternative, ...]:
        """The alternatives of a structure with a given name.

        Parameters
        ----------
        structure : MatchStructure
            The structure.
        name : str
            The name, possibly qualified by the family as ``F.c``.

        Returns
        -------
        tuple[Alternative, ...]
            The matching alternatives (at most one in a well-formed
            structure).
        """
        named = tuple(
            alternative
            for alternative in structure.alternatives()
            if alternative.name == name and alternative.form in ("constructor", "name")
        )
        if named or "." not in name:
            return named
        qualifier, bare = name.rsplit(".", 1)
        if qualifier != _type_name(structure.type):
            return ()
        module, _ = split_module(qualifier)
        target = bare if module is None else module_qualified(module, bare)
        return tuple(
            alternative
            for alternative in structure.alternatives()
            if alternative.name == target
            and alternative.form in ("constructor", "name")
        )

    def _resolve_name(
        self,
        pattern: QiecNamePattern,
        type_: TypeExpr,
        structure: MatchStructure,
        frame: _Frame | None,
        expanding: tuple[str, ...],
    ) -> ResolvedPattern:
        """Resolve a bare name: a parameter, a nullary alternative, a synonym, or a variable.

        Parameters
        ----------
        pattern : QiecNamePattern
            The name pattern.
        type_ : TypeExpr
            The type checked against.
        structure : MatchStructure
            Its structure.
        frame : _Frame or None
            The synonym frame.
        expanding : tuple[str, ...]
            The synonyms being expanded.

        Returns
        -------
        ResolvedPattern
            The resolution.

        Raises
        ------
        PatternError
            If the name is ambiguous, names an alternative with fields,
            or, inside a synonym's definition, binds a name that is not
            one of the synonym's parameters.
        """
        if frame is not None and pattern.name in frame.arguments:
            argument, outer = frame.arguments[pattern.name]
            return self._resolve(argument, type_, outer, expanding)
        alternatives = self._named(structure, pattern.name)
        synonym = self.synonyms.get(pattern.name)
        if alternatives and synonym is not None:
            raise PatternError(
                pattern,
                phrase(
                    f"{pattern.name!r} is both an alternative of ",
                    mention_static(type_),
                    " and a pattern synonym declared at line "
                    f"{synonym.line}; rename the synonym",
                ),
            )
        if alternatives:
            (alternative,) = alternatives
            if pattern.type_expr is not None:
                raise PatternError(
                    pattern,
                    phrase(
                        f"{pattern.name!r} is a constructor of ",
                        mention_static(type_),
                        ", so it takes no type annotation",
                    ),
                )
            if alternative.arity:
                raise PatternError(
                    pattern,
                    f"branch {alternative.name!r} binds 0 fields; expected "
                    f"{alternative.arity}",
                    code="qiec-coverage",
                )
            return RAlternative(
                alternative=alternative, line=pattern.line, col=pattern.col
            )
        if synonym is not None:
            return self._expand(synonym, (), (), pattern, type_, frame, expanding)
        if "." in pattern.name:
            raise PatternError(
                pattern,
                phrase(
                    f"constructor {pattern.name!r} does not belong to ",
                    *_quoted_type_name(type_),
                    "; a dotted name in a pattern names a constructor and never binds",
                ),
                code="qiec-coverage",
                operand=type_,
            )
        if frame is not None:
            raise PatternError(
                pattern,
                f"pattern synonym {frame.synonym.name!r} binds {pattern.name!r}, "
                "which is not one of its parameters",
            )
        return RVariable(
            name=pattern.name,
            annotation=pattern.type_expr,
            line=pattern.line,
            col=pattern.col,
        )

    def _resolve_constructor(
        self,
        pattern: QiecConstructorPattern,
        type_: TypeExpr,
        structure: MatchStructure,
        frame: _Frame | None,
        expanding: tuple[str, ...],
    ) -> ResolvedPattern:
        """Resolve a constructor applied to sub-patterns, or a synonym use.

        Parameters
        ----------
        pattern : QiecConstructorPattern
            The pattern.
        type_ : TypeExpr
            The type checked against.
        structure : MatchStructure
            Its structure.
        frame : _Frame or None
            The synonym frame.
        expanding : tuple[str, ...]
            The synonyms being expanded.

        Returns
        -------
        ResolvedPattern
            The resolution.

        Raises
        ------
        PatternError
            If the name is no alternative of the type and no synonym, is
            both, or is given the wrong number of fields, static names, or
            bound names, or names an alternative selected by a static
            position without writing the position.
        """
        written = (
            f"{pattern.constructor}[{', '.join(map(str, pattern.positions))}]"
            if pattern.positions
            else pattern.constructor
        )
        alternatives = self._named(structure, written)
        if not alternatives and not pattern.positions:
            positional = [
                alternative.name
                for alternative in structure.alternatives()
                if alternative.name.startswith(f"{pattern.constructor}[")
            ]
            if positional:
                raise PatternError(
                    pattern,
                    phrase(
                        f"{pattern.constructor!r} selects an alternative of ",
                        mention_static(type_),
                        " by a position written in brackets, "
                        f"one of {', '.join(positional)}, as in "
                        f"`{positional[0]}(a)`; a name in the brackets is not a "
                        "position",
                    ),
                    code="qiec-coverage",
                    operand=type_,
                )
        synonym = self.synonyms.get(pattern.constructor)
        if alternatives and synonym is not None:
            raise PatternError(
                pattern,
                phrase(
                    f"{pattern.constructor!r} is both an alternative of ",
                    mention_static(type_),
                    " and a pattern synonym declared at line "
                    f"{synonym.line}; rename the synonym",
                ),
            )
        statics = tuple(
            frame.statics.get(binder.name, binder.name)
            if frame is not None
            else binder.name
            for binder in pattern.static_binders
        )
        if synonym is not None and not alternatives:
            return self._expand(
                synonym,
                statics,
                pattern.arguments,
                pattern,
                type_,
                frame,
                expanding,
            )
        if not alternatives:
            raise PatternError(
                pattern,
                phrase(
                    f"constructor {written!r} does not belong to ",
                    *_quoted_type_name(type_),
                ),
                code="qiec-coverage",
                operand=type_,
            )
        (alternative,) = alternatives
        if statics and len(statics) != len(alternative.telescope):
            raise PatternError(
                pattern,
                f"branch {alternative.name!r} expects {len(alternative.telescope)} "
                "static binders",
                code="qiec-index",
            )
        if len(set(statics)) != len(statics):
            raise PatternError(
                pattern,
                f"duplicate case branch static binder in {alternative.name!r}",
                code="qiec-index",
            )
        if len(pattern.arguments) != alternative.arity:
            raise PatternError(
                pattern,
                f"branch {alternative.name!r} binds {len(pattern.arguments)} "
                f"fields; expected {alternative.arity}",
                code="qiec-coverage",
            )
        fields = resolution_statics(structure, alternative)
        arguments: list[ResolvedPattern] = []
        for position, (argument, field) in enumerate(
            zip(pattern.arguments, fields, strict=True)
        ):
            declared = (
                alternative.binders[position]
                if position < len(alternative.binders)
                else ()
            )
            if isinstance(argument, QiecBinderPattern):
                if len(argument.binders) != len(declared):
                    raise PatternError(
                        argument,
                        f"field {position + 1} of {alternative.name!r} binds "
                        f"{len(declared)} variable(s), so its binder pattern names "
                        f"{len(declared)}, not {len(argument.binders)}",
                    )
                arguments.append(
                    RBinder(
                        names=argument.binders,
                        variables=declared,
                        body=self._resolve(argument.body, field, frame, expanding),
                        line=argument.line,
                        col=argument.col,
                    )
                )
                continue
            arguments.append(self._resolve(argument, field, frame, expanding))
        return RAlternative(
            alternative=alternative,
            statics=statics,
            arguments=tuple(arguments),
            line=pattern.line,
            col=pattern.col,
        )

    def _resolve_literal(
        self,
        pattern: QiecLiteralPattern,
        type_: TypeExpr,
        structure: MatchStructure,
    ) -> ResolvedPattern:
        """Resolve a literal against the type.

        Parameters
        ----------
        pattern : QiecLiteralPattern
            The literal pattern.
        type_ : TypeExpr
            The type checked against.
        structure : MatchStructure
            Its structure.

        Returns
        -------
        ResolvedPattern
            A literal, or the ``Bool``, ``Unit`` or ``Fin n`` alternative it
            names.

        Raises
        ------
        PatternError
            If the literal does not belong to the type (at ``Fin e``, a
            position not below every size ``e`` may take), or is a real
            number, whose equality a pattern does not test.
        """
        value = pattern.value
        if isinstance(value, LetExprBool) and type_ == BOOL:
            return RAlternative(
                alternative=TRUE if value.value else FALSE,
                line=pattern.line,
                col=pattern.col,
            )
        if isinstance(value, LetExprUnit) and type_ == UNIT:
            return RAlternative(
                alternative=UNIT_VALUE, line=pattern.line, col=pattern.col
            )
        if isinstance(value, LetExprLiteral) and not value.integral:
            raise PatternError(
                pattern,
                "a real literal is not a pattern, because matching would test "
                "real numbers for exact equality; bind a variable and compare "
                "in a guard",
            )
        extent = fin_extent(type_)
        if extent is not None and isinstance(value, LetExprLiteral):
            position = int(value.value)
            if not 0 <= position < guaranteed_size(extent):
                raise PatternError(
                    pattern,
                    phrase(
                        f"{position} is not an element of ",
                        mention_static(type_),
                        ", whose elements are the positions below ",
                        mention_static(extent),
                    ),
                )
            if structure.lowering == "position":
                return RAlternative(
                    alternative=position_alternative(position),
                    line=pattern.line,
                    col=pattern.col,
                )
            return RLiteral(value=position, line=pattern.line, col=pattern.col)
        if structure.lowering == "literal":
            if isinstance(value, LetExprLiteral) and type_ == INT:
                return RLiteral(
                    value=int(value.value), line=pattern.line, col=pattern.col
                )
            if isinstance(value, LetExprString) and type_ == STRING:
                return RLiteral(value=value.value, line=pattern.line, col=pattern.col)
        raise PatternError(
            pattern,
            phrase(
                "the literal pattern cannot match a value of type ",
                mention_static(type_),
            ),
            operand=type_,
        )

    def _resolve_record(
        self,
        pattern: QiecRecordPattern,
        type_: TypeExpr,
        structure: MatchStructure,
        frame: _Frame | None,
        expanding: tuple[str, ...],
    ) -> ResolvedPattern:
        """Resolve a record pattern against a labelled alternative.

        Parameters
        ----------
        pattern : QiecRecordPattern
            The pattern.
        type_ : TypeExpr
            The type checked against.
        structure : MatchStructure
            Its structure.
        frame : _Frame or None
            The synonym frame.
        expanding : tuple[str, ...]
            The synonyms being expanded.

        Returns
        -------
        ResolvedPattern
            The record's alternative with one sub-pattern per label.

        Raises
        ------
        PatternError
            If the type has no labelled alternative, a label is unknown or
            repeated, or a label is left out of a closed record pattern.
        """
        records = tuple(
            alternative
            for alternative in structure.alternatives()
            if alternative.form == "record"
        )
        if len(records) != 1 or structure.lowering not in ("product", "custom"):
            raise PatternError(
                pattern,
                phrase(
                    "a record pattern cannot match a value of type ",
                    mention_static(type_),
                ),
                operand=type_,
            )
        (alternative,) = records
        written = {field.label: field for field in pattern.fields}
        if len(written) != len(pattern.fields):
            raise PatternError(pattern, "a record pattern names a label twice")
        unknown = sorted(set(written) - set(alternative.labels))
        if unknown:
            raise PatternError(
                pattern,
                phrase(mention_static(type_), f" has no label {unknown[0]!r}"),
            )
        missing = [label for label in alternative.labels if label not in written]
        if missing and not pattern.open:
            raise PatternError(
                pattern,
                f"the record pattern leaves out {', '.join(missing)}; match them "
                "or end the pattern with `..`",
            )
        fields = resolution_statics(structure, alternative)
        arguments: list[ResolvedPattern] = []
        for label, field in zip(alternative.labels, fields, strict=True):
            item = written.get(label)
            if item is None:
                arguments.append(RWildcard(line=pattern.line, col=pattern.col))
            elif item.pattern is None:
                arguments.append(RVariable(name=label, line=item.line, col=item.col))
            else:
                arguments.append(self._resolve(item.pattern, field, frame, expanding))
        return RAlternative(
            alternative=alternative,
            arguments=tuple(arguments),
            line=pattern.line,
            col=pattern.col,
        )

    def _expand(
        self,
        synonym: QiecPatternSynonymDecl,
        statics: tuple[str, ...],
        arguments: tuple[QiecPattern, ...],
        use: QiecPattern,
        type_: TypeExpr,
        frame: _Frame | None,
        expanding: tuple[str, ...],
    ) -> ResolvedPattern:
        """Resolve a synonym's definition in the environment of a use.

        Parameters
        ----------
        synonym : QiecPatternSynonymDecl
            The synonym.
        statics : tuple[str, ...]
            The static names the use gives.
        arguments : tuple[QiecPattern, ...]
            The use's sub-patterns.
        use : QiecPattern
            The use, blamed on failure.
        type_ : TypeExpr
            The type checked against.
        frame : _Frame or None
            The frame the use itself sits in.
        expanding : tuple[str, ...]
            The synonyms being expanded.

        Returns
        -------
        ResolvedPattern
            The resolved definition.

        Raises
        ------
        PatternError
            If the synonym is defined in terms of itself, or the use gives
            the wrong number of sub-patterns or static names.
        """
        if synonym.name in expanding:
            chain = " -> ".join((*expanding, synonym.name))
            raise PatternError(
                use,
                f"pattern synonym {synonym.name!r} is defined in terms of itself ({chain})",
            )
        if len(arguments) != len(synonym.parameters):
            raise PatternError(
                use,
                f"pattern synonym {synonym.name!r} takes {len(synonym.parameters)} "
                f"sub-pattern(s), got {len(arguments)}",
            )
        if statics and len(statics) != len(synonym.static_binders):
            raise PatternError(
                use,
                f"pattern synonym {synonym.name!r} binds "
                f"{len(synonym.static_binders)} static name(s), got {len(statics)}",
            )
        inner = _Frame(
            synonym=synonym,
            arguments={
                name: (argument, frame)
                for name, argument in zip(synonym.parameters, arguments, strict=True)
            },
            statics={
                binder.name: (
                    statics[position] if statics else f"{synonym.name}#{binder.name}"
                )
                for position, binder in enumerate(synonym.static_binders)
            },
        )
        return self._resolve(synonym.pattern, type_, inner, (*expanding, synonym.name))

    def _check_or(
        self,
        pattern: QiecOrPattern,
        alternatives: tuple[ResolvedPattern, ...],
        type_: TypeExpr,
    ) -> None:
        """Require every alternative of an or-pattern to bind alike.

        Parameters
        ----------
        pattern : QiecOrPattern
            The authored or-pattern.
        alternatives : tuple[ResolvedPattern, ...]
            Its resolved alternatives.
        type_ : TypeExpr
            The type they match.

        Raises
        ------
        PatternError
            If two alternatives bind different names, bind one name at
            different types, or an alternative names static binders.
        """
        first = self.bound_types(alternatives[0], type_)
        for alternative in alternatives:
            if _names_statics(alternative):
                raise PatternError(
                    pattern,
                    "an alternative of an or-pattern cannot name static binders, "
                    "since each alternative brings its own",
                )
            other = self.bound_types(alternative, type_)
            if set(other) != set(first):
                raise PatternError(
                    pattern,
                    "the alternatives of an or-pattern bind different names: "
                    f"{sorted(first)} and {sorted(other)}",
                )
            for name, bound in other.items():
                if bound != first[name]:
                    raise PatternError(
                        pattern,
                        phrase(
                            f"the alternatives of an or-pattern bind {name!r} at ",
                            mention_static(first[name]),
                            " and ",
                            mention_static(bound),
                        ),
                    )

    def _check_linear(self, resolved: ResolvedPattern, pattern: QiecPattern) -> None:
        """Refuse a pattern that binds one name twice.

        Parameters
        ----------
        resolved : ResolvedPattern
            The resolved pattern.
        pattern : QiecPattern
            The authored pattern, blamed on failure.

        Raises
        ------
        PatternError
            If a name is bound twice outside alternatives of one
            or-pattern.
        """
        names = _bound_names(resolved)
        seen: set[str] = set()
        for name in names:
            if name in seen:
                raise PatternError(
                    pattern,
                    f"duplicate case branch field {name!r}",
                    code="qiec-duplicate",
                )
            seen.add(name)


def _bound_names(pattern: ResolvedPattern) -> list[str]:
    """The value and static names a pattern binds, counting an or-pattern once.

    Parameters
    ----------
    pattern : ResolvedPattern
        The pattern.

    Returns
    -------
    list[str]
        The names, in order, with repetitions where the pattern repeats.
    """
    if isinstance(pattern, RVariable):
        return [pattern.name]
    if isinstance(pattern, RAs):
        return [pattern.name, *_bound_names(pattern.pattern)]
    if isinstance(pattern, ROr):
        return _bound_names(pattern.alternatives[0])
    if isinstance(pattern, RBinder):
        return [*pattern.names, *_bound_names(pattern.body)]
    if isinstance(pattern, RAlternative):
        names = list(pattern.statics)
        for argument in pattern.arguments:
            names.extend(_bound_names(argument))
        return names
    return []


def _names_statics(pattern: ResolvedPattern) -> bool:
    """Whether a pattern names any static binder.

    Parameters
    ----------
    pattern : ResolvedPattern
        The pattern.

    Returns
    -------
    bool
        True when some alternative pattern within names its statics.
    """
    if isinstance(pattern, RAlternative):
        return bool(pattern.statics) or any(
            _names_statics(argument) for argument in pattern.arguments
        )
    if isinstance(pattern, RAs):
        return _names_statics(pattern.pattern)
    if isinstance(pattern, ROr):
        return any(_names_statics(item) for item in pattern.alternatives)
    if isinstance(pattern, RBinder):
        return _names_statics(pattern.body)
    return False


def _quoted_type_name(type_: TypeExpr) -> tuple[str | Mention, ...]:
    """The name a diagnostic gives a type's family, in quotes.

    Parameters
    ----------
    type_ : TypeExpr
        The type.

    Returns
    -------
    tuple[str | Mention, ...]
        The pieces of a phrase writing the family's name, or the type
        when it applies no family, between quotes.
    """
    if isinstance(type_, TypeApplication):
        return ("'", mention_name(type_.constructor.name), "'")
    return ("'", mention_static(type_), "'")


def _type_name(type_: TypeExpr) -> str:
    """The name a diagnostic gives a type's family.

    Parameters
    ----------
    type_ : TypeExpr
        The type.

    Returns
    -------
    str
        The type constructor's name for an application, else the
        rendered type.
    """
    if isinstance(type_, TypeApplication):
        return type_.constructor.name
    return render_static(type_)


__all__ = [
    "PatternError",
    "PatternResolver",
    "RAlternative",
    "RAs",
    "RBinder",
    "RLiteral",
    "ROr",
    "RVariable",
    "RWildcard",
    "ResolvedPattern",
    "StructureOf",
    "resolution_statics",
]
