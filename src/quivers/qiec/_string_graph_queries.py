"""Reference-machine attachment for the generated queries of string graphs.

A string graph whose variables have enumerated symbol alphabets generates
checked queries over one record of observations, a weights record, and
limits. Each connected component of the graph is a derived relation over
its variables, and each query delegates to that relation's own query of
the same kind: the components are independent given the observations, so
the graph's weight is the product of the components' weights, its expected
counts and path entropy are their sums, and its best or sampled path joins
one path of each component.
"""

from __future__ import annotations

import struct
from collections import OrderedDict
from hashlib import blake2b

import torch

from quivers.core.algebras import LOG_PROB, MARKOV, Semiring
from quivers.core.relations.paths import _conditional_log_ratio
from quivers.qiec._text_relation import (
    LIMITS_TYPE,
    _build_record,
    _query_for,
    _Query,
    _read_record,
    carrier_type,
    decode_word,
    first_order_type,
    record_types,
    relation_layout,
    word_family,
)
from quivers.qiec.builtins import COMPUTE, COMPUTE_APPLY, compute_handler
from quivers.qiec.canonical import LOG_WEIGHT
from quivers.qiec.checking import KernelError, KernelRegistry
from quivers.qiec.effects import EMPTY_ROW, HandlerDef, ResumptionGrade
from quivers.qiec.evaluator import (
    ClauseContext,
    RuntimeConstructor,
    RuntimeHandler,
    RuntimeRecord,
)
from quivers.qiec.foreign import StringGraphQuery
from quivers.qiec.types import (
    REAL,
    STRING,
    RecordType,
    RowField,
    TypeApplication,
    TypeExpr,
    TypeRow,
    product_type,
)

_GRAPHS: OrderedDict[tuple[StringGraphQuery, str], _GraphQuery] = OrderedDict()
_GRAPH_CACHE_SIZE = 64
"""The graph query runtimes kept across runs, most recently used last."""


def string_graph_record_types(
    adapter: StringGraphQuery,
) -> tuple[RecordType, RecordType, RecordType, RecordType, RecordType]:
    """Return the record types a graph's queries read and return.

    Parameters
    ----------
    adapter : StringGraphQuery
        The descriptor of the graph.

    Returns
    -------
    tuple of RecordType
        The observations (one field per variable without a fixed word),
        the weights, the counts, the words (one field per variable), and
        the path (its weight, counts, and words).
    """
    carrier = carrier_type(adapter.components[0].relation)
    observations = RecordType(
        row=TypeRow(
            fields=tuple(
                RowField(label=name, type=word)
                for name, word, fixed in zip(
                    adapter.variables,
                    adapter.word_types,
                    adapter.observed,
                    strict=True,
                )
                if fixed is None
            )
        )
    )
    weights = RecordType(
        row=TypeRow(
            fields=tuple(RowField(label=name, type=carrier) for name in adapter.fields)
        )
    )
    counts = RecordType(
        row=TypeRow(
            fields=tuple(RowField(label=name, type=REAL) for name in adapter.fields)
        )
    )
    words = RecordType(
        row=TypeRow(
            fields=tuple(
                RowField(label=name, type=word)
                for name, word in zip(
                    adapter.variables, adapter.word_types, strict=True
                )
            )
        )
    )
    path = RecordType(
        row=TypeRow(
            fields=(
                RowField(label="weight", type=carrier),
                RowField(label="counts", type=counts),
                RowField(label="words", type=words),
            )
        )
    )
    return observations, weights, counts, words, path


def string_graph_query_types(
    adapter: StringGraphQuery,
) -> tuple[tuple[TypeExpr, ...], TypeExpr]:
    """Return a graph request's argument types and result type.

    Parameters
    ----------
    adapter : StringGraphQuery
        The descriptor of the graph and operation.

    Returns
    -------
    tuple
        The argument types in order and the result type.
    """
    if adapter.operation == "text":
        assert adapter.variable is not None
        return (adapter.word_types[adapter.variable],), STRING
    observations, weights, counts, _, path = string_graph_record_types(adapter)
    inputs: tuple[TypeExpr, ...] = (observations, weights, LIMITS_TYPE)
    if adapter.operation == "sample":
        return (*inputs, REAL), path
    results: dict[str, TypeExpr] = {
        "weight": carrier_type(adapter.components[0].relation),
        "log_prob": LOG_WEIGHT,
        "expected_counts": counts,
        "best": path,
        "entropy": REAL,
    }
    return inputs, results[adapter.operation]


def _component_seed(seed: torch.Tensor, component: int) -> torch.Tensor:
    """Derive the draw of one component from the draw of the graph.

    Parameters
    ----------
    seed : torch.Tensor
        The uniform drawn for the graph.
    component : int
        The component.

    Returns
    -------
    torch.Tensor
        A uniform in [0, 1) that every bit of the graph's draw and the
        component's index determine.
    """
    digest = blake2b(
        struct.pack("<dq", float(seed.detach()), component), digest_size=8
    ).digest()
    value = (int.from_bytes(digest, "little") >> 11) / float(1 << 53)
    return torch.tensor(value, dtype=torch.float64)


class _GraphQuery:
    """Decode a graph's observations and combine its components' queries.

    Parameters
    ----------
    adapter : StringGraphQuery
        The graph, its components, and the operation.
    name : str
        The graph named in diagnostics.
    """

    def __init__(self, adapter: StringGraphQuery, name: str) -> None:
        self.adapter = adapter
        self.name = name
        self.algebra: Semiring = relation_layout(adapter.components[0].relation).algebra
        self.tables = tuple(
            {symbol: index for index, symbol in enumerate(alphabet)}
            for alphabet in adapter.alphabets
        )
        operation = {"log_prob": "weight", "text": "weight"}.get(
            adapter.operation, adapter.operation
        )
        self.components: tuple[_Query, ...] = tuple(
            _query_for(component.with_(operation=operation), name)
            for component in adapter.components
        )
        self.labels = tuple(
            sorted(
                name
                for name, fixed in zip(adapter.variables, adapter.observed, strict=True)
                if fixed is None
            )
        )
        self.tapes: tuple[tuple[int, ...], ...] = tuple(
            tuple(
                next(
                    variable
                    for variable, place in enumerate(adapter.placement)
                    if place == (component, tape)
                )
                for tape in range(len(query.words))
            )
            for component, query in enumerate(adapter.components)
        )

    def decode(self, variable: int, value: object) -> tuple[int, ...] | None:
        """Read one variable's observation as symbol indices.

        Parameters
        ----------
        variable : int
            The variable.
        value : object
            The runtime observation.

        Returns
        -------
        tuple of int or None
            The symbols, or None for an unobserved variable.
        """
        name = self.adapter.variables[variable]
        return decode_word(
            value,
            self.adapter.words[variable],
            self.tables[variable],
            f"variable {name!r}",
            f"variable {name!r} of {self.name!r}",
            self.adapter.alphabet_names[variable],
        )

    def observations(self, record: object) -> list[tuple[int, ...] | None]:
        """Read the observation of every variable.

        Parameters
        ----------
        record : object
            The observations record, or its first-order encoding.

        Returns
        -------
        list
            Each variable's symbols, or None where it is unobserved.
        """
        given = _read_record(record, self.labels)
        return [
            fixed if fixed is not None else self.decode(index, given[name])
            for index, (name, fixed) in enumerate(
                zip(self.adapter.variables, self.adapter.observed, strict=True)
            )
        ]

    def word(self, variable: int, symbols: tuple[int, ...] | None) -> object:
        """Build the observation value of one variable.

        Parameters
        ----------
        variable : int
            The variable.
        symbols : tuple of int or None
            Its symbols, or None for the unobserved word.

        Returns
        -------
        object
            The runtime observation.
        """
        _, split_id, any_id = self.adapter.words[variable]
        if symbols is None:
            return RuntimeConstructor(
                constructor=any_id,
                static_arguments=(),
                fields=(),
                result_type=self.adapter.word_types[variable],
            )
        alphabet = self.adapter.alphabets[variable]
        return RuntimeConstructor(
            constructor=split_id,
            static_arguments=(),
            fields=(" ".join(alphabet[symbol] for symbol in symbols),),
            result_type=self.adapter.word_types[variable],
        )

    def _require_law(self, words: list[tuple[int, ...] | None]) -> None:
        """Refuse a graph with an unobserved variable in no factor.

        Parameters
        ----------
        words : list
            Each variable's symbols, or None where it is unobserved.

        Raises
        ------
        ValueError
            If a variable in no factor is unobserved: every word of it has
            weight one, so the graph's weight is unbounded.
        """
        for name, place, word in zip(
            self.adapter.variables, self.adapter.placement, words, strict=True
        ):
            if place is None and word is None:
                raise ValueError(
                    f"variable {name!r} of {self.name!r} is in no factor and "
                    "unobserved, so the graph has no finite weight"
                )

    def _component_types(self, component: int) -> tuple[RecordType, RecordType]:
        """Return the counts and path record types of one component.

        Parameters
        ----------
        component : int
            The component.

        Returns
        -------
        tuple of RecordType
            Its counts and path records.
        """
        families = tuple(
            self.adapter.word_types[variable] for variable in self.tapes[component]
        )
        _, counts, path = record_types(self.adapter.components[component], families)
        return counts, path

    def _call(
        self,
        component: int,
        words: list[tuple[int, ...] | None],
        weights: dict[str, object],
        limits: object,
        result_type: TypeExpr,
        seed: torch.Tensor | None = None,
    ) -> object:
        """Evaluate one component's query.

        Parameters
        ----------
        component : int
            The component.
        words : list
            Each graph variable's symbols, or None where it is unobserved.
        weights : dict
            The graph's weights by field.
        limits : object
            The limits record.
        result_type : TypeExpr
            The component's result type.
        seed : torch.Tensor or None
            The component's draw, for a sample.

        Returns
        -------
        object
            The component's answer.
        """
        query = self.components[component]
        fields = query.public_fields
        argument = (
            *(
                self.word(variable, words[variable])
                for variable in self.tapes[component]
            ),
            RuntimeRecord(
                labels=fields, values=tuple(weights[label] for label in fields)
            ),
            limits,
            *(() if seed is None else (seed,)),
        )
        return query.evaluate(argument, result_type)

    def _product(self, values: list[torch.Tensor], like: torch.Tensor) -> torch.Tensor:
        """Multiply weights in the graph's algebra.

        Parameters
        ----------
        values : list of torch.Tensor
            The weights.
        like : torch.Tensor
            A tensor whose dtype and device the unit takes.

        Returns
        -------
        torch.Tensor
            The product; the unit for no weights.
        """
        total = self.algebra.unit_like((), like)
        for value in values:
            total = total + value if self.algebra is LOG_PROB else total * value
        return total

    def evaluate(self, argument: object, result_type: TypeExpr) -> object:
        """Evaluate the selected query at the checked runtime arguments.

        Parameters
        ----------
        argument : object
            The observations, weights record, limits, and a sampling draw.
        result_type : TypeExpr
            The checked result type.

        Returns
        -------
        object
            The query's value.

        Raises
        ------
        ValueError
            If the graph has no law under the observations, or a rendered
            variable is unobserved.
        """
        adapter = self.adapter
        assert isinstance(argument, tuple)
        if adapter.operation == "text":
            assert adapter.variable is not None
            (value,) = argument
            symbols = self.decode(adapter.variable, value)
            if symbols is None:
                raise ValueError(
                    f"variable {adapter.variables[adapter.variable]!r} of "
                    f"{self.name!r} is unobserved and has no text"
                )
            alphabet = adapter.alphabets[adapter.variable]
            return "".join(alphabet[symbol] for symbol in symbols)
        words = self.observations(argument[0])
        self._require_law(words)
        weights = _read_record(argument[1], adapter.fields)
        limits = argument[2]
        encoded = not isinstance(result_type, RecordType)
        count = len(self.components)
        operation = adapter.operation
        carrier = carrier_type(adapter.components[0].relation)
        if operation in ("weight", "log_prob"):
            totals = [
                self._call(index, words, weights, limits, carrier)
                for index in range(count)
            ]
            assert all(isinstance(total, torch.Tensor) for total in totals)
            masses = [total for total in totals if isinstance(total, torch.Tensor)]
            if operation == "weight":
                return self._product(masses, masses[0])
            assert adapter.variable is not None
            return self._log_prob(adapter.variable, words, weights, limits, masses)
        if operation == "entropy":
            entropies = [
                self._call(index, words, weights, limits, REAL)
                for index in range(count)
            ]
            assert all(isinstance(item, torch.Tensor) for item in entropies)
            return torch.stack(
                [item for item in entropies if isinstance(item, torch.Tensor)]
            ).sum()
        if operation == "expected_counts":
            counts = self._counts(
                [
                    self._call(
                        index, words, weights, limits, self._component_types(index)[0]
                    )
                    for index in range(count)
                ],
                weights,
            )
            return _build_record(counts, encoded)
        seed = argument[3] if operation == "sample" else None
        assert seed is None or isinstance(seed, torch.Tensor)
        paths = [
            self._call(
                index,
                words,
                weights,
                limits,
                self._component_types(index)[1],
                None if seed is None else _component_seed(seed, index),
            )
            for index in range(count)
        ]
        return self._path(paths, words, weights, encoded)

    def _log_prob(
        self,
        variable: int,
        words: list[tuple[int, ...] | None],
        weights: dict[str, object],
        limits: object,
        masses: list[torch.Tensor],
    ) -> torch.Tensor:
        """The log probability of one variable's word given the others.

        Parameters
        ----------
        variable : int
            The variable.
        words : list
            Each variable's symbols, or None where it is unobserved.
        weights : dict
            The graph's weights by field.
        limits : object
            The limits record.
        masses : list of torch.Tensor
            Each component's weight under the observations.

        Returns
        -------
        torch.Tensor
            The log of the component's weight with the variable's word over
            its weight with the variable unobserved.

        Raises
        ------
        ValueError
            If the variable is in no factor, or the other observations have
            no positive weight.
        """
        name = self.adapter.variables[variable]
        place = self.adapter.placement[variable]
        if place is None:
            raise ValueError(
                f"variable {name!r} of {self.name!r} is in no factor, so its "
                "words have no law"
            )
        component, _ = place
        unobserved = list(words)
        unobserved[variable] = None
        carrier = carrier_type(self.adapter.components[component].relation)
        mass = self._call(component, unobserved, weights, limits, carrier)
        assert isinstance(mass, torch.Tensor)
        normalizers = [
            (index, other) for index, other in enumerate(masses) if index != component
        ]
        for index, other in [(component, mass), *normalizers]:
            if not bool(torch.isfinite(other)) or (
                self.algebra is MARKOV and float(other.detach()) <= 0
            ):
                which = (
                    f"the observations of the other variables of {name!r}'s component"
                    if index == component
                    else f"the observations of component {index}"
                )
                raise ValueError(
                    f"{which} of {self.name!r} have no positive finite weight, "
                    f"so variable {name!r} has no conditional law"
                )
        return _conditional_log_ratio(masses[component], mass, self.algebra)

    def _counts(
        self, answers: list[object], weights: dict[str, object]
    ) -> dict[str, object]:
        """Sum the components' counts by weights field.

        Parameters
        ----------
        answers : list
            Each component's counts record.
        weights : dict
            The graph's weights by field, whose dtype and device a count
            no component has takes.

        Returns
        -------
        dict
            Each field's count.
        """
        totals: dict[str, torch.Tensor] = {}
        for query, answer in zip(self.components, answers, strict=True):
            fields = _read_record(answer, query.public_fields)
            for label, value in fields.items():
                assert isinstance(value, torch.Tensor)
                total = totals.get(label)
                totals[label] = value if total is None else total + value
        result: dict[str, object] = {}
        for label in self.adapter.fields:
            weight = weights[label]
            assert isinstance(weight, torch.Tensor)
            result[label] = totals.get(
                label, torch.zeros((), dtype=torch.float64, device=weight.device)
            )
        return result

    def _path(
        self,
        paths: list[object],
        words: list[tuple[int, ...] | None],
        weights: dict[str, object],
        encoded: bool,
    ) -> object:
        """Join one path of each component into a path of the graph.

        Parameters
        ----------
        paths : list
            Each component's path record.
        words : list
            Each variable's symbols, or None where it is unobserved.
        weights : dict
            The graph's weights by field.
        encoded : bool
            Whether the module encodes records first order.

        Returns
        -------
        object
            The path record: the product of the paths' weights, the sum of
            their counts, and each variable's word.
        """
        masses: list[torch.Tensor] = []
        counts: list[object] = []
        chosen: dict[str, object] = {}
        for component, record in enumerate(paths):
            labels = (
                "counts",
                *(f"tape{tape}" for tape in range(len(self.tapes[component]))),
                "weight",
            )
            fields = _read_record(record, tuple(sorted(labels)))
            weight = fields["weight"]
            assert isinstance(weight, torch.Tensor)
            masses.append(weight)
            counts.append(fields["counts"])
            for tape, variable in enumerate(self.tapes[component]):
                chosen[self.adapter.variables[variable]] = fields[f"tape{tape}"]
        for variable, (name, place) in enumerate(
            zip(self.adapter.variables, self.adapter.placement, strict=True)
        ):
            if place is None:
                chosen[name] = self.word(variable, words[variable])
        return _build_record(
            {
                "weight": self._product(masses, masses[0]),
                "counts": _build_record(self._counts(counts, weights), encoded),
                "words": _build_record(chosen, encoded),
            },
            encoded,
        )


def _graph_for(adapter: StringGraphQuery, name: str) -> _GraphQuery:
    """The shared runtime of a graph query, created on first use.

    Parameters
    ----------
    adapter : StringGraphQuery
        The query descriptor.
    name : str
        The graph named in diagnostics.

    Returns
    -------
    _GraphQuery
        The runtime.
    """
    key = (adapter, name)
    query = _GRAPHS.get(key)
    if query is None:
        query = _GraphQuery(adapter, name)
        _GRAPHS[key] = query
        if len(_GRAPHS) > _GRAPH_CACHE_SIZE:
            _GRAPHS.popitem(last=False)
    else:
        _GRAPHS.move_to_end(key)
    return query


def string_graph_handler(
    definition: HandlerDef, adapter: StringGraphQuery
) -> RuntimeHandler:
    """Serve a generated string graph query on the reference machine.

    Parameters
    ----------
    definition : HandlerDef
        The checked foreign handler to implement.
    adapter : StringGraphQuery
        The descriptor attached to the checked handler.

    Returns
    -------
    RuntimeHandler
        A linear string graph query attachment.
    """
    suffix = 3 if adapter.variable is not None else 2
    name = definition.name.rsplit(".", suffix)[0]
    query = _graph_for(adapter, name)
    result = definition.output_type

    def evaluate(argument: object, _context: ClauseContext) -> object:
        """Evaluate the query at the checked runtime arguments.

        Parameters
        ----------
        argument : object
            The request's argument.
        _context : ClauseContext
            The current handler context, unused by the query.

        Returns
        -------
        object
            The query's value.
        """
        return query.evaluate(argument, result)

    def valid(value: object) -> bool:
        """Check the result's runtime representation against its type.

        Parameters
        ----------
        value : object
            The candidate result.

        Returns
        -------
        bool
            Whether the candidate has the shape of the result type.
        """
        if isinstance(result, RecordType):
            return isinstance(value, RuntimeRecord) and value.labels == (
                result.row.labels
            )
        if result == STRING:
            return isinstance(value, str)
        if isinstance(result, TypeApplication) and result.arguments:
            # a first-order encoding of a counts or path record
            return isinstance(value, tuple) and len(value) == len(result.arguments)
        return (
            isinstance(value, torch.Tensor)
            and value.shape == ()
            and value.is_floating_point()
        )

    runtime = compute_handler(
        evaluate,
        effect=definition.effect,
        result_validator=valid,
        answer_type=result,
        key=definition.name,
    )
    return runtime.with_(definition=definition)


def validate_string_graph(
    definition: HandlerDef, adapter: StringGraphQuery, registry: KernelRegistry
) -> None:
    """Recheck that the portable handler has the exact declared graph contract.

    Parameters
    ----------
    definition : HandlerDef
        The enclosing module's checked handler.
    adapter : StringGraphQuery
        The handler's portable graph semantics.
    registry : KernelRegistry
        The module's resolved declarations.

    Raises
    ------
    KernelError
        The declared handler does not preserve its nominal word and
        Compute types.
    """
    for words, word_type in zip(adapter.words, adapter.word_types, strict=True):
        if word_family(words, registry) != word_type:
            raise KernelError(
                "a string graph variable requires its nominal observation family"
            )
    for component in adapter.components:
        if (
            relation_layout(component.relation).algebra
            is not relation_layout(adapter.components[0].relation).algebra
        ):
            raise KernelError("string graph components require one shared algebra")
    inputs, result = string_graph_query_types(adapter)
    if definition.effect != COMPUTE.with_(arguments=(product_type(*inputs), result)):
        # a first-order module encodes every record of the contract
        inputs = tuple(first_order_type(item) for item in inputs)
        result = first_order_type(result)
    argument = product_type(*inputs)
    if (
        definition.implementation != "foreign"
        or definition.effect != COMPUTE.with_(arguments=(argument, result))
        or definition.input_type != result
        or definition.output_type != result
        or len(definition.clauses) != 1
        or definition.clauses[0].operation != COMPUTE_APPLY
        or definition.clauses[0].grade != ResumptionGrade.LINEAR
        or tuple(local.type for local in definition.clauses[0].parameters)
        != (argument,)
        or definition.parameters
        or definition.telescope
        or definition.introduced != EMPTY_ROW
        or not definition.total
        or definition.forwards_unknown
        or definition.return_clause is not None
    ):
        raise KernelError(
            "string graph query requires its once-resuming Compute signature"
        )


__all__ = [
    "string_graph_handler",
    "string_graph_query_types",
    "string_graph_record_types",
    "validate_string_graph",
]
