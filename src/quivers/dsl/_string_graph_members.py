"""Generate observation families, records, and queries for string graphs.

A `string_graph` whose variables have enumerated symbol alphabets
generates, for each variable `v`, a nominal family `G.v.Word` of its
observations (`G.v.word(text)`, `G.v.split(text)`, `G.v.any`), a
rendering `G.v.text`, and the conditional log probability `G.v.log_prob`
of its word given the others; the records `G.Observations` (one field per
variable without a fixed word, each defaulting to the unobserved word),
`G.Words`, `G.Weights`, `G.Counts`, `G.Path`, and per variable
`G.v.Ranked`; and the queries `weight`, `expected_counts`, `best`,
`sample`, and `entropy`. A module that imports `std.data` also gets, per
variable, the ranking `G.v.best` of the variable's most probable words and
the pruned beliefs `G.v.beliefs` over candidate words given in the record
`G.Candidates`, both returning a `std.data` list. Each query is a checked
computation that installs one foreign `Compute` handler, served by
`quivers.qiec._string_graph_queries`. A graph with a cycle generates the
same names; each exact query is refused with the cycle when called, and
the beliefs, which need no forest, are served.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import partial
from typing import TYPE_CHECKING, Literal

import didactic.api as dx

from quivers._values import OPAQUE_BY_IDENTITY, OPAQUE_BY_VALUE, ValueModel
from quivers.dsl._relation_expansion import WeightField, WeightSlot
from quivers.dsl._relation_specs import (
    TextRelation,
    _alphabet,
    authored_relation_specs,
)
from quivers.dsl._std_data import StdFamily, std_list, std_option
from quivers.dsl._string_graph_specs import authored_string_graph_specs
from quivers.dsl._text_relation_scores import (
    _field_type,
    _relations,
    _slot_record,
    _split_relations,
    declare_query,
    member_weights,
)
from quivers.dsl.ast_nodes import QiecStringGraphDecl
from quivers.dsl.ast_nodes.declarations import ObjectDecl
from quivers.dsl.program_elaboration import RANDOM_INSTANCE
from quivers.qiec._string_graph_contract import (
    BELIEF_BOUNDS_TYPE,
    BELIEF_SOLVE_DEFAULTS,
    GraphQuery,
    ranked_type,
    string_graph_candidates_type,
    string_graph_query_types,
    string_graph_record_types,
)
from quivers.qiec._symbol_codes import ambiguous_spelling, render_spelling
from quivers.qiec._text_relation_contract import (
    LIMIT_BOUNDS_TYPE,
    LIMIT_SOLVE_DEFAULTS,
    carrier_type,
    weight_fields,
)
from quivers.qiec.checking import ComputationSignature
from quivers.qiec.contracts import ParameterId
from quivers.qiec.coverage import constructor_skolems
from quivers.qiec.declarations import ConstructorDecl, FamilyDecl, FieldDef
from quivers.qiec.effects import EMPTY_ROW
from quivers.qiec.foreign import (
    StringGraphBeliefQuery,
    StringGraphQuery,
    TextRelationQuery,
)
from quivers.qiec.identifiers import (
    ComputationId,
    ConstructorId,
    FamilyId,
    StaticScopeId,
)
from quivers.qiec.module import NamedComputation
from quivers.qiec.names import member_name, declaration_of
from quivers.qiec.relation_cascades import RelationCascadeSpec
from quivers.qiec.relations import RationalRelationSpec
from quivers.qiec.string_graphs import StringFactorGraphSpec
from quivers.qiec.substitution import instantiate_telescope, substitute_type
from quivers.qiec.terms import (
    Bind,
    Case,
    CaseBranch,
    CaseMotive,
    Computation,
    ConstructorValue,
    LiteralValue,
    Local,
    RecordFieldValue,
    RecordValue,
    Return,
    Value,
    Var,
)
from quivers.qiec.types import (
    REAL,
    STRING,
    RecordType,
    RowField,
    TypeApplication,
    TypeExpr,
    TypeRow,
)

if TYPE_CHECKING:
    from quivers.dsl.qiec_lowering import _Elaborator


STRING_GRAPH_QUERIES = ("weight", "expected_counts", "best", "sample", "entropy")
"""The queries of a string graph over all its variables, in declaration order."""

_ROLES = ("word", "split", "any")
"""The observation constructors of a variable, by role."""

_RANKINGS = ("best", "beliefs")
"""The members of a variable that return a list of ranked words."""


class _Graph(ValueModel):
    """A string graph that generates members, with what they are built from.

    Parameters
    ----------
    declaration : QiecStringGraphDecl
        The declaration.
    spec : StringFactorGraphSpec
        Its checked specification.
    alphabet_names : tuple of str
        The alphabet of each variable.
    symbols : tuple of tuple of str
        The symbol names of each variable's alphabet.
    layout : TextRelation
        The union of the factor relations' weights layouts.
    components : tuple
        Each component's relation and the variable on each of its tapes.
    cycle : str or None
        Why the graph has no exact queries, or None.
    """

    declaration: QiecStringGraphDecl = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    spec: StringFactorGraphSpec = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    alphabet_names: tuple[str, ...]
    symbols: tuple[tuple[str, ...], ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    layout: TextRelation = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    components: tuple[
        tuple[RationalRelationSpec | RelationCascadeSpec, tuple[str, ...]], ...
    ] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    cycle: str | None = None

    @property
    def variables(self) -> tuple[str, ...]:
        """The variables, in declaration order."""
        return tuple(name for name, _, _, _ in self.spec.variables)


def string_graph_members(
    variables: tuple[str, ...],
) -> tuple[tuple[str, Literal["family", "constructor", "computation"]], ...]:
    """Name the members a string graph generates.

    Parameters
    ----------
    variables : tuple of str
        The graph's variables.

    Returns
    -------
    tuple of pairs
        Each member's name below the graph and its kind.
    """
    members: list[tuple[str, Literal["family", "constructor", "computation"]]] = []
    for variable in variables:
        members.extend(
            (
                (member_name(variable, "Word"), "family"),
                *((member_name(variable, role), "constructor") for role in _ROLES),
                (member_name(variable, "text"), "computation"),
                (member_name(variable, "option"), "computation"),
                (member_name(variable, "log_prob"), "computation"),
                *(
                    (member_name(variable, ranking), "computation")
                    for ranking in _RANKINGS
                ),
            )
        )
    members.extend((name, "computation") for name in STRING_GRAPH_QUERIES)
    return tuple(members)


def generating_string_graphs(
    statements: tuple[object, ...],
) -> dict[str, tuple[str, ...]]:
    """Select the graphs that generate members, without building them.

    Parameters
    ----------
    statements : tuple
        The module's statements.

    Returns
    -------
    dict
        The variables of each graph whose variables all have enumerated
        alphabets, by name.
    """
    objects = {
        name: statement
        for statement in statements
        if isinstance(statement, ObjectDecl)
        for name in statement.names
    }
    result: dict[str, tuple[str, ...]] = {}
    for statement in statements:
        if not isinstance(statement, QiecStringGraphDecl):
            continue
        try:
            symbols = [
                _alphabet(variable.alphabet, objects)[1]
                for variable in statement.variables
            ]
        except ValueError:
            continue
        if all(item is not None for item in symbols):
            result[statement.name] = tuple(
                variable.name for variable in statement.variables
            )
    return result


def _graphs(elaborator: _Elaborator) -> dict[str, _Graph]:
    """Read the module's member-generating string graphs once per elaboration.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator.

    Returns
    -------
    dict
        Each graph whose variables all have enumerated alphabets, by name.
    """
    cached = getattr(elaborator, "_string_graphs", None)
    if cached is not None:
        return cached
    source = elaborator.source
    generating = generating_string_graphs(source.syntax.statements)
    graphs: dict[str, _Graph] = {}
    if generating:
        concrete, _ = _split_relations(source.syntax)
        specs = authored_string_graph_specs(
            concrete,
            authored_relation_specs(concrete, source.module_name, source.file_path),
            source.file_path,
        )
        relations = _relations(elaborator)
        objects = {
            name: statement
            for statement in source.syntax.statements
            if isinstance(statement, ObjectDecl)
            for name in statement.names
        }
        for statement in source.syntax.statements:
            if (
                not isinstance(statement, QiecStringGraphDecl)
                or statement.name not in generating
            ):
                continue
            graphs[statement.name] = _graph(
                elaborator, statement, specs[statement.name], relations, objects
            )
    elaborator._string_graphs = graphs  # type: ignore[attr-defined]
    return graphs


def _graph(
    elaborator: _Elaborator,
    declaration: QiecStringGraphDecl,
    spec: StringFactorGraphSpec,
    relations: Mapping[str, TextRelation],
    objects: dict[str, ObjectDecl],
) -> _Graph:
    """Gather what one graph's members are built from.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator.
    declaration : QiecStringGraphDecl
        The graph.
    spec : StringFactorGraphSpec
        Its checked specification.
    relations : Mapping
        The module's text relations.
    objects : dict
        The module's object declarations.

    Returns
    -------
    _Graph
        The graph's layout and components.
    """
    names: list[str] = []
    symbols: list[tuple[str, ...]] = []
    for variable in declaration.variables:
        alphabet, named = _alphabet(variable.alphabet, objects)
        assert named is not None
        names.append(alphabet.name)
        symbols.append(named)
    fields: dict[str, WeightField] = {}
    slots: dict[str, WeightSlot] = {}
    for relation, _ in spec.relations:
        text = relations.get(relation)
        if text is None:
            elaborator._fail(
                declaration,
                f"factor relation {relation!r} of string graph "
                f"{declaration.name!r} has no text queries",
                code="qiec-string-graph-declaration",
            )
        for label, field in text.fields.items():
            if not fields.setdefault(label, field).same_layout(field):
                elaborator._fail(
                    declaration,
                    f"weight {label!r} has two shapes among the factors of "
                    f"string graph {declaration.name!r}",
                    code="qiec-string-graph-declaration",
                )
        slots.update(text.slots)
    cycle: str | None = None
    try:
        components = spec.components()
    except ValueError as error:
        cycle = str(error)
        components = ()
    first = spec.relations[0][1]
    layout = TextRelation(
        declaration=declaration,  # type: ignore[arg-type]
        spec=first,
        alphabets=tuple(symbols),
        fields=fields,
        slots=slots,
    )
    return _Graph(
        declaration=declaration,
        spec=spec,
        alphabet_names=tuple(names),
        symbols=tuple(symbols),
        layout=layout,
        components=components,
        cycle=cycle,
    )


def _word_types(
    elaborator: _Elaborator, name: str, graph: _Graph
) -> tuple[TypeApplication, ...]:
    """Return each variable's observation type.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator, after the observation families are declared.
    name : str
        The graph.
    graph : _Graph
        The graph's layout.

    Returns
    -------
    tuple of TypeApplication
        The family `G.v.Word` of each variable.
    """
    return tuple(
        TypeApplication(
            constructor=elaborator.families[
                member_name(name, item, "Word")
            ].type_constructor
        )
        for item in graph.variables
    )


def _words(
    elaborator: _Elaborator, name: str, graph: _Graph
) -> tuple[tuple[ConstructorId, ConstructorId, ConstructorId], ...]:
    """Return each variable's observation constructors.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator, after the observation families are declared.
    name : str
        The graph.
    graph : _Graph
        The graph's layout.

    Returns
    -------
    tuple
        The text, split, and unobserved constructors of each variable.
    """
    return tuple(
        (
            elaborator.constructors[member_name(name, item, "word")].id,
            elaborator.constructors[member_name(name, item, "split")].id,
            elaborator.constructors[member_name(name, item, "any")].id,
        )
        for item in graph.variables
    )


def declare_string_graph_words(elaborator: _Elaborator) -> None:
    """Declare each graph's observation families and records.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator, after the records are declared.

    Raises
    ------
    QiecDiagnosticError
        If a generated name conflicts with a declaration.
    """
    graphs = _graphs(elaborator)
    if graphs:
        # `G.sample` draws its seed on the module's canonical Random instance
        elaborator._program_instance(RANDOM_INSTANCE, "Random")
    ranking = std_list(elaborator)
    for name, graph in graphs.items():
        declaration = graph.declaration
        for index, variable in enumerate(graph.variables):
            _declare_word(elaborator, name, graph, index, variable)
        _refuse(elaborator, name, graph, ranking)
        source = _records_source(elaborator, name, graph, ranking)
        if source is None:
            continue
        records: dict[str, RecordType] = dict(
            zip(
                ("Observations", "Words", "Weights", "Counts", "Path"),
                _user_records(elaborator, graph, source),
                strict=True,
            )
        )
        for variable, word in zip(graph.variables, source.word_types, strict=True):
            records[member_name(variable, "Ranked")] = ranked_type(word)
        if isinstance(source, StringGraphBeliefQuery):
            records["Candidates"] = string_graph_candidates_type(source)
        elif ranking is not None:
            records["Candidates"] = string_graph_candidates_type(
                _belief_adapter(elaborator, name, graph, 0, ranking)
            )
        for member, record in records.items():
            record_name = member_name(name, *member.split("."))
            if (
                record_name in elaborator.record_types
                or record_name in elaborator.families
            ):
                elaborator._fail(
                    declaration,
                    f"string graph record {record_name!r} conflicts with a declaration",
                    code="qiec-string-graph-declaration",
                )
            elaborator.record_types[record_name] = ((), record)
        # an omitted variable is unobserved
        observations = records["Observations"]
        elaborator._record_defaults[member_name(name, "Observations")] = RecordValue(
            fields=tuple(
                RecordFieldValue(
                    label=field.label,
                    value=_unobserved(elaborator, name, field.label, field.type),
                )
                for field in observations.row.fields
            ),
            result_type=observations,
        )
        # an omitted variable has no candidates
        candidates = records.get("Candidates")
        if candidates is not None:
            assert ranking is not None
            elaborator._record_defaults[member_name(name, "Candidates")] = RecordValue(
                fields=tuple(
                    RecordFieldValue(
                        label=field.label,
                        value=_empty(ranking, field.type),
                    )
                    for field in candidates.row.fields
                ),
                result_type=candidates,
            )


def _refuse(
    elaborator: _Elaborator, name: str, graph: _Graph, ranking: StdFamily | None
) -> None:
    """Record why a graph's unavailable members are refused where called.

    A graph with a cycle has no exact query, and a module without
    `std.data` has no list for a ranking to return.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator.
    name : str
        The graph.
    graph : _Graph
        The graph's layout.
    ranking : StdFamily or None
        The list family, when the module imports it.
    """
    refusals: dict[str, str] = {}
    if graph.cycle is not None:
        refusal = f"string graph {name!r} has no exact queries: {graph.cycle}"
        for variable in graph.variables:
            for member in ("log_prob", "best"):
                refusals[member_name(name, variable, member)] = refusal
        for query in STRING_GRAPH_QUERIES:
            refusals[member_name(name, query)] = refusal
    if std_option(elaborator) is None:
        for variable in graph.variables:
            computation = member_name(name, variable, "option")
            refusals.setdefault(
                computation,
                f"{computation} reads a std.data Option; import std.data to use it",
            )
    if ranking is None:
        for variable in graph.variables:
            for member in _RANKINGS:
                computation = member_name(name, variable, member)
                refusals.setdefault(
                    computation,
                    f"{computation} returns a std.data List; import std.data to use it",
                )
    elaborator.refused_computations.update(refusals)


def _records_source(
    elaborator: _Elaborator, name: str, graph: _Graph, ranking: StdFamily | None
) -> GraphQuery | None:
    """Describe the graph whose records the generated members read.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator, after the observation families are declared.
    name : str
        The graph.
    graph : _Graph
        The graph's layout.
    ranking : StdFamily or None
        The list family, when the module imports it.

    Returns
    -------
    GraphQuery or None
        The descriptor of the graph's weight query, or of a belief query
        for a graph with a cycle; None when no query of the graph is
        served.
    """
    if graph.cycle is None:
        return _adapter(elaborator, name, graph, "weight")
    if ranking is None:
        return None
    return _belief_adapter(elaborator, name, graph, 0, ranking)


def _empty(ranking: StdFamily, list_type: object) -> Value:
    """The empty list of a candidates field.

    Parameters
    ----------
    ranking : StdFamily
        The list family.
    list_type : object
        The field's list type.

    Returns
    -------
    Value
        The empty list.
    """
    assert isinstance(list_type, TypeApplication)
    return ConstructorValue(
        constructor=ranking.empty,
        static_arguments=list_type.arguments,
        fields=(),
        result_type=list_type,
    )


def _unobserved(
    elaborator: _Elaborator, name: str, variable: str, word: object
) -> Value:
    """The unobserved word of one variable.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator.
    name : str
        The graph.
    variable : str
        The variable.
    word : object
        The variable's observation type.

    Returns
    -------
    Value
        The value of `G.v.any`.
    """
    constructor = elaborator.constructors[member_name(name, variable, "any")]
    assert isinstance(word, TypeApplication)
    return ConstructorValue(
        constructor=constructor.id,
        static_arguments=(),
        fields=(),
        result_type=word,
    )


def _option(
    elaborator: _Elaborator,
    name: str,
    graph: _Graph,
    variable: str,
    option: StdFamily,
) -> NamedComputation:
    """Declare ``G.v.option``, which reads an optional transcription as a word.

    ``None`` is the unobserved word ``G.v.any``, and ``Some(t)`` is the
    word ``G.v.word(t)`` reads.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator, after the observation families are declared.
    name : str
        The graph.
    graph : _Graph
        The graph's layout.
    variable : str
        The variable.
    option : StdFamily
        The `std.data` option family.

    Returns
    -------
    NamedComputation
        The checked computation.

    Raises
    ------
    QiecDiagnosticError
        If the name conflicts with a declaration.
    """
    module = elaborator.source.module_name
    computation_name = member_name(name, variable, "option")
    path = ("string_graph_queries", name, variable, "option")
    if computation_name in elaborator.computation_signatures:
        elaborator._fail(
            graph.declaration,
            f"duplicate computation {computation_name!r}",
            code="qiec-string-graph-declaration",
        )
    family = elaborator.families[member_name(name, variable, "Word")]
    word = TypeApplication(constructor=family.type_constructor)
    text, _, unobserved = (
        elaborator.constructors[member_name(name, variable, role)] for role in _ROLES
    )
    transcriptions = option.of(STRING)
    transcription = Local(name="transcription", type=transcriptions)
    signature = ComputationSignature(
        id=ComputationId.owned(
            module, computation_name, "computation", computation_name
        ),
        name=computation_name,
        telescope=(),
        parameters=(transcription.type,),
        result=word,
        effects=EMPTY_ROW,
        predicates=(),
    )
    elaborator.registry.register_computation(signature)
    elaborator.computation_signatures[computation_name] = signature
    branches: list[CaseBranch] = []
    for constructor in (
        elaborator.registry.constructor(option.empty),
        elaborator.registry.constructor(option.full),
    ):
        scope = StaticScopeId.owned(module, declaration_of(path), *path, constructor.id)
        skolems = constructor_skolems(constructor, scope)
        # the branch refines the element type to the scrutinee's String
        substitution = instantiate_telescope(
            option.family.parameters, transcriptions.arguments
        )
        fields = tuple(
            Local(name=field.name, type=substitute_type(field.type, substitution))
            for field in constructor.fields
        )
        branches.append(
            CaseBranch(
                constructor=constructor.id,
                static_arguments=skolems,
                fields=fields,
                body=Return(
                    value=ConstructorValue(
                        constructor=(text if fields else unobserved).id,
                        static_arguments=(),
                        fields=tuple(Var(local=field) for field in fields),
                        result_type=word,
                    )
                ),
                scope=scope,
            )
        )
    body = Case(
        scrutinee=Var(local=transcription),
        motive=CaseMotive(indices=(), result_type=word),
        branches=tuple(branches),
    )
    return elaborator._checked_computation(
        signature, (transcription,), body, graph.declaration, path
    )


def _text_ambiguity(graph: _Graph, index: int) -> str | None:
    """Why a variable's text has more than one reading, if it has.

    Parameters
    ----------
    graph : _Graph
        The graph's layout.
    index : int
        The variable's position.

    Returns
    -------
    str | None
        The alphabet and a text it reads twice, or ``None`` when every text
        over the alphabet has at most one reading.
    """
    collision = ambiguous_spelling(graph.symbols[index])
    if collision is None:
        return None
    first, second = collision
    return (
        f"over {graph.alphabet_names[index]!r}, whose symbols are not uniquely "
        f"decodable: {''.join(first)!r} reads as {render_spelling(first)} and "
        f"as {render_spelling(second)}"
    )


def refuse_ambiguous_word_text(elaborator: _Elaborator) -> None:
    """Refuse each variable's text constructor its alphabet gives no one reading.

    Parameters
    ----------
    elaborator : _Elaborator
        An elaborator whose module's word constructors are declared.

    Raises
    ------
    QiecDiagnosticError
        If a string graph is refused.
    """
    for name, graph in _graphs(elaborator).items():
        for index, variable in enumerate(graph.variables):
            ambiguity = _text_ambiguity(graph, index)
            if ambiguity is not None:
                read, split, _ = (member_name(name, variable, role) for role in _ROLES)
                elaborator.refused_constructors[elaborator.constructors[read].id] = (
                    f"{read} reads text {ambiguity}; "
                    f"write the word's symbols with {split}"
                )


def _declare_word(
    elaborator: _Elaborator, name: str, graph: _Graph, index: int, variable: str
) -> None:
    """Declare one variable's observation family and constructors.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator.
    name : str
        The graph.
    graph : _Graph
        The graph's layout.
    index : int
        The variable's position.
    variable : str
        The variable.

    Raises
    ------
    QiecDiagnosticError
        If a generated name conflicts with a declaration.
    """
    family_name = member_name(name, variable, "Word")
    constructor_names = tuple(member_name(name, variable, role) for role in _ROLES)
    if family_name in elaborator.families or any(
        item in elaborator.constructors for item in constructor_names
    ):
        elaborator._fail(
            graph.declaration,
            f"string graph variable {variable!r} conflicts with a declaration",
            code="qiec-string-graph-declaration",
        )
    family_id = FamilyId.owned(
        elaborator.source.module_name, family_name, "family", family_name
    )
    constructors = tuple(
        ConstructorDecl(
            id=ConstructorId.derive(family_id, role),
            family=family_id,
            name=constructor_name,
            telescope=(),
            fields=fields,
            result_indices=(),
        )
        for constructor_name, role, fields in zip(
            constructor_names,
            ("text", "split", "any"),
            (
                (FieldDef(name="text", type=STRING),),
                (FieldDef(name="text", type=STRING),),
                (),
            ),
            strict=True,
        )
    )
    family = FamilyDecl(
        id=family_id,
        name=family_name,
        parameters=(),
        indices=(),
        constructors=tuple(item.id for item in constructors),
    )
    elaborator.families[family_name] = family
    elaborator.registry.register_family(family)
    ambiguity = _text_ambiguity(graph, index)
    if ambiguity is not None:
        option = member_name(name, variable, "option")
        elaborator.refused_computations[option] = (
            f"{option} reads text as {constructor_names[0]} does, {ambiguity}; "
            f"write the word's symbols with {constructor_names[1]}"
        )
    for constructor in constructors:
        elaborator.constructors[constructor.name] = constructor
        elaborator.registry.register_constructor(constructor)


def _adapter(
    elaborator: _Elaborator,
    name: str,
    graph: _Graph,
    operation: str,
    variable: int | None = None,
    ranking: StdFamily | None = None,
) -> StringGraphQuery:
    """Describe one generated exact query or rendering of a graph.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator, after the observation families are declared.
    name : str
        The graph.
    graph : _Graph
        The graph's layout and components; a rendering needs none.
    operation : str
        The query.
    variable : int or None
        The variable of a log probability, ranking, or rendering.
    ranking : StdFamily or None
        The list family a ranking returns.

    Returns
    -------
    StringGraphQuery
        The foreign descriptor.
    """
    variables = graph.variables
    words = _words(elaborator, name, graph)
    word_types = _word_types(elaborator, name, graph)
    position = {item: index for index, item in enumerate(variables)}
    placement: list[tuple[int, int] | None] = [None] * len(variables)
    components: list[TextRelationQuery] = []
    for component, (relation, tapes) in enumerate(graph.components):
        components.append(
            _relation_query(relation, tapes, position, graph.symbols, words)
        )
        for tape, item in enumerate(tapes):
            placement[position[item]] = (component, tape)
    fields, owners = _union(components)
    ranked: tuple[ConstructorId, ConstructorId] | None = None
    ranked_list: TypeApplication | None = None
    if operation == "rank":
        assert ranking is not None and variable is not None
        ranked = (ranking.empty, ranking.full)
        ranked_list = ranking.of(ranked_type(word_types[variable]))
    return StringGraphQuery(
        variables=variables,
        alphabet_names=graph.alphabet_names,
        alphabets=graph.symbols,
        words=words,
        word_types=word_types,
        observed=tuple(word for _, _, _, word in graph.spec.variables),
        components=tuple(components),
        placement=tuple(placement),
        fields=fields,
        owners=owners,
        operation=operation,  # type: ignore[arg-type]
        variable=variable,
        ranked=ranked,
        ranked_list=ranked_list,
    )


def _belief_adapter(
    elaborator: _Elaborator,
    name: str,
    graph: _Graph,
    variable: int,
    ranking: StdFamily,
) -> StringGraphBeliefQuery:
    """Describe the pruned beliefs of one variable of a graph.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator, after the observation families are declared.
    name : str
        The graph.
    graph : _Graph
        The graph's layout.
    variable : int
        The variable whose beliefs the query returns.
    ranking : StdFamily
        The list family the query returns.

    Returns
    -------
    StringGraphBeliefQuery
        The foreign descriptor.
    """
    variables = graph.variables
    words = _words(elaborator, name, graph)
    word_types = _word_types(elaborator, name, graph)
    position = {item: index for index, item in enumerate(variables)}
    relations = dict(graph.spec.relations)
    factors = tuple(
        _relation_query(relations[relation], scope, position, graph.symbols, words)
        for relation, scope in graph.spec.factors
    )
    fields, owners = _union(factors)
    return StringGraphBeliefQuery(
        variables=variables,
        alphabet_names=graph.alphabet_names,
        alphabets=graph.symbols,
        words=words,
        word_types=word_types,
        observed=tuple(word for _, _, _, word in graph.spec.variables),
        factors=factors,
        scopes=tuple(
            tuple(position[item] for item in scope) for _, scope in graph.spec.factors
        ),
        fields=fields,
        owners=owners,
        variable=variable,
        ranked=(ranking.empty, ranking.full),
        ranked_list=ranking.of(ranked_type(word_types[variable])),
    )


def _relation_query(
    relation: RationalRelationSpec | RelationCascadeSpec,
    tapes: tuple[str, ...],
    position: dict[str, int],
    symbols: tuple[tuple[str, ...], ...],
    words: tuple[tuple[ConstructorId, ConstructorId, ConstructorId], ...],
) -> TextRelationQuery:
    """Describe the weight query of one relation over graph variables.

    Parameters
    ----------
    relation : RationalRelationSpec or RelationCascadeSpec
        A component's or factor's relation.
    tapes : tuple of str
        The variable on each of its tapes.
    position : dict
        Each variable's position in the graph.
    symbols : tuple of tuple of str
        Each variable's alphabet.
    words : tuple
        Each variable's observation constructors.

    Returns
    -------
    TextRelationQuery
        The relation's weight query over the variables' observations.
    """
    fields = weight_fields(relation)
    return TextRelationQuery(
        relation=relation,
        alphabets=tuple(symbols[position[item]] for item in tapes),
        words=tuple(words[position[item]] for item in tapes),
        fields=tuple(label for label, _ in fields),
        owners=tuple(owner for _, owner in fields),
        operation="weight",
    )


def _union(
    queries: tuple[TextRelationQuery, ...] | list[TextRelationQuery],
) -> tuple[tuple[str, ...], tuple[ParameterId, ...]]:
    """Return the weights record of several relation queries.

    Parameters
    ----------
    queries : sequence of TextRelationQuery
        The queries.

    Returns
    -------
    tuple
        The union of their fields in canonical order, and each field's
        original weight identity.
    """
    owners = dict(
        (label, owner)
        for query in queries
        for label, owner in zip(query.fields, query.owners, strict=True)
    )
    labels = tuple(sorted(owners))
    return labels, tuple(owners[label] for label in labels)


def _user_records(
    elaborator: _Elaborator, graph: _Graph, adapter: GraphQuery
) -> tuple[RecordType, RecordType, RecordType, RecordType, RecordType]:
    """Return the observations, words, weights, counts, and path records.

    A graph whose slots are its scalar weights has the records of its
    slots. Otherwise a weights field holds a scalar or, for an indexed
    weight, a tensor over the weight's axes, and constants have no field.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator.
    graph : _Graph
        The graph's layout.
    adapter : GraphQuery
        The descriptor of its slots.

    Returns
    -------
    tuple of RecordType
        The records a user reads and writes.
    """
    observations, slot_weights, slot_counts, words, path = string_graph_record_types(
        adapter
    )
    layout = graph.layout
    if layout.flat:
        return observations, words, slot_weights, slot_counts, path
    carrier = carrier_type(layout.spec)
    names = sorted(layout.fields)
    weights = RecordType(
        row=TypeRow(
            fields=tuple(
                RowField(
                    label=item,
                    type=_field_type(elaborator, layout.fields[item], carrier),
                )
                for item in names
            )
        )
    )
    counts = RecordType(
        row=TypeRow(
            fields=tuple(
                RowField(
                    label=item, type=_field_type(elaborator, layout.fields[item], REAL)
                )
                for item in names
            )
        )
    )
    user_path = RecordType(
        row=TypeRow(
            fields=(
                RowField(label="weight", type=carrier),
                RowField(label="counts", type=counts),
                RowField(label="words", type=words),
            )
        )
    )
    return observations, words, weights, counts, user_path


def _slots_helper(
    elaborator: _Elaborator, name: str, graph: _Graph, adapter: GraphQuery
) -> tuple[ComputationSignature, NamedComputation]:
    """Declare the computation that reads a graph's slots from its weights.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator.
    name : str
        The graph.
    graph : _Graph
        The graph's layout.
    adapter : GraphQuery
        The descriptor of its slots.

    Returns
    -------
    tuple
        The computation's signature and its checked body.
    """
    source = elaborator.source
    declaration = graph.declaration
    slot_weights = string_graph_record_types(adapter)[1]
    user_weights = _user_records(elaborator, graph, adapter)[2]
    computation_name = member_name(name, "__slots")
    path = ("string_graph_queries", name, "__slots")
    if computation_name in elaborator.computation_signatures:
        elaborator._fail(
            declaration,
            f"duplicate computation {computation_name!r}",
            code="qiec-string-graph-declaration",
        )
    signature = ComputationSignature(
        id=ComputationId.owned(
            source.module_name, computation_name, "computation", computation_name
        ),
        name=computation_name,
        telescope=(),
        parameters=(user_weights,),
        result=slot_weights,
        effects=EMPTY_ROW,
    )
    elaborator.registry.register_computation(signature)
    elaborator.computation_signatures[computation_name] = signature

    carrier = carrier_type(graph.layout.spec)

    def constant(value: float, label: str) -> Value:
        literal = LiteralValue(value=value, type=REAL)
        if carrier == REAL:
            return literal
        return elaborator._primitive(
            "as_weight", (literal,), declaration, (*path, "constant", label)
        )

    weights = Local(name="weights", type=user_weights)
    members = member_weights(elaborator, graph.layout.slots, carrier, declaration, path)
    body: Computation = Return(
        value=_slot_record(
            elaborator,
            graph.layout,
            Var(local=weights),
            slot_weights,
            constant,
            {member: Var(local=local) for member, (local, _) in members.items()},
        )
    )
    for local, call in reversed(members.values()):
        body = Bind(binder=local, first=call, then=body)
    return signature, elaborator._checked_computation(
        signature, (weights,), body, declaration, path
    )


def declare_string_graph_queries(
    elaborator: _Elaborator,
) -> tuple[NamedComputation, ...]:
    """Declare and check the demanded queries and renderings of string graphs.

    A member is declared when the module names it or a caller asks for it
    (`_Elaborator.demanded_members`); a graph whose weights are not its
    fields also gets the helper that reads its slots, when a demanded query
    reads them.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator, after the observation families are declared.

    Returns
    -------
    tuple of NamedComputation
        The checked computations.
    """
    bodies: list[NamedComputation] = []
    ranking = std_list(elaborator)
    for name, graph in _graphs(elaborator).items():
        declaration = graph.declaration
        source = _records_source(elaborator, name, graph, ranking)
        # a rendering reads one word and needs neither weights nor a forest
        user_weights = RecordType(row=TypeRow())
        user_counts: TypeExpr = user_weights
        user_path: TypeExpr = user_weights
        layout = None
        helper = None
        if source is not None:
            _, _, user_weights, user_counts, user_path = _user_records(
                elaborator, graph, source
            )
        # each member's name and how to build its descriptor, so a member
        # that is not demanded costs nothing
        candidates: list[tuple[str, Callable[[], GraphQuery]]] = []
        for index, variable in enumerate(graph.variables):
            candidates.append(
                (
                    member_name(variable, "text"),
                    partial(_adapter, elaborator, name, graph, "text", index),
                )
            )
            if graph.cycle is None:
                candidates.append(
                    (
                        member_name(variable, "log_prob"),
                        partial(_adapter, elaborator, name, graph, "log_prob", index),
                    )
                )
            if ranking is None:
                continue
            if graph.cycle is None:
                candidates.append(
                    (
                        member_name(variable, "best"),
                        partial(
                            _adapter, elaborator, name, graph, "rank", index, ranking
                        ),
                    )
                )
            candidates.append(
                (
                    member_name(variable, "beliefs"),
                    partial(_belief_adapter, elaborator, name, graph, index, ranking),
                )
            )
        if graph.cycle is None:
            candidates.extend(
                (operation, partial(_adapter, elaborator, name, graph, operation))
                for operation in STRING_GRAPH_QUERIES
            )
        members = [
            (member, build())
            for member, build in candidates
            if member_name(name, *member.split(".")) in elaborator.demanded_members
        ]
        option = std_option(elaborator)
        if option is not None:
            bodies.extend(
                _option(elaborator, name, graph, variable, option)
                for variable in graph.variables
                if member_name(name, variable, "option") in elaborator.demanded_members
                and member_name(name, variable, "option")
                not in elaborator.refused_computations
            )
        if (
            source is not None
            and not graph.layout.flat
            and any(adapter.operation != "text" for _, adapter in members)
        ):
            layout = graph.layout
            helper, body = _slots_helper(elaborator, name, graph, source)
            bodies.append(body)
        for member, adapter in members:
            inputs, result = string_graph_query_types(adapter)
            operation = adapter.operation
            rendering = operation == "text"
            leading = {
                "text": ("word",),
                "rank": ("count", "observations"),
                "beliefs": ("candidates", "observations"),
            }.get(operation, ("observations",))
            user_result = {
                "expected_counts": user_counts,
                "best": user_path,
                "sample": user_path,
            }.get(operation, result)
            belief = isinstance(adapter, StringGraphBeliefQuery)
            bodies.append(
                declare_query(
                    elaborator,
                    declaration,
                    member_name(name, *member.split(".")),
                    ("string_graph_queries", name, member),
                    adapter,
                    inputs,
                    result,
                    observations=leading,
                    rendering=rendering,
                    layout=None if rendering else layout,
                    user_weights=user_weights,
                    user_result=user_result,
                    slots_helper=helper,
                    bounds=BELIEF_BOUNDS_TYPE if belief else LIMIT_BOUNDS_TYPE,
                    settings=BELIEF_SOLVE_DEFAULTS if belief else LIMIT_SOLVE_DEFAULTS,
                )
            )
    return tuple(bodies)


__all__ = [
    "STRING_GRAPH_QUERIES",
    "declare_string_graph_queries",
    "declare_string_graph_words",
    "generating_string_graphs",
    "refuse_ambiguous_word_text",
    "string_graph_members",
]
