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

import math
import struct
import sys
from collections import OrderedDict
from hashlib import blake2b
from itertools import product

import torch

from quivers.core.algebras import LOG_PROB, MARKOV, Semiring
from quivers.core.objects import FinSet, StringSet
from quivers.core.relations.beliefs import (
    FiniteStringBeliefSchedule,
    log_factor_table,
)
from quivers.core.relations.paths import _conditional_log_ratio
from quivers.qiec._text_relation import (
    LIMIT_BOUNDS_TYPE,
    LIMIT_SOLVE_DEFAULTS,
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
from quivers.qiec.foreign import StringGraphBeliefQuery, StringGraphQuery
from quivers.qiec.identifiers import ConstructorId
from quivers.qiec.numbers import host_index
from quivers.qiec.types import (
    INT,
    REAL,
    STRING,
    RecordType,
    RowField,
    TypeApplication,
    TypeExpr,
    TypeRow,
    product_type,
)

type GraphQuery = StringGraphQuery | StringGraphBeliefQuery
"""A foreign descriptor of a generated string graph query."""

_GRAPHS: OrderedDict[tuple[GraphQuery, str], _GraphQuery | _BeliefQuery] = OrderedDict()
_GRAPH_CACHE_SIZE = 64
"""The graph query runtimes kept across runs, most recently used last."""

BELIEF_SOLVE_DEFAULTS: tuple[tuple[str, TypeExpr, float | int], ...] = (
    *LIMIT_SOLVE_DEFAULTS,
    ("damping", REAL, 0.0),
)
"""The settings a belief query's limits may omit, each with its type and default.

Besides the iterative-solve settings of every query, the fraction of the
previous message mixed into each update, which is none by default."""

BELIEF_BOUNDS_TYPE = RecordType(
    row=TypeRow(
        fields=(
            *LIMIT_BOUNDS_TYPE.row.fields,
            RowField(label="beam", type=INT),
            RowField(label="entries", type=INT),
        )
    )
)
"""The fields every belief query's limits have: the bounds of each relation
query, the words each message keeps, and the factor table entries."""

BELIEF_LIMITS_TYPE = RecordType(
    row=TypeRow(
        fields=(
            *BELIEF_BOUNDS_TYPE.row.fields,
            *(
                RowField(label=label, type=type_)
                for label, type_, _ in BELIEF_SOLVE_DEFAULTS
            ),
        )
    )
)
"""The limits a belief request receives: its bounds and every setting."""

_BELIEF_LABELS = tuple(sorted(BELIEF_LIMITS_TYPE.row.labels))
_EPSILON = sys.float_info.epsilon
_QUERY_LABELS = tuple(sorted(LIMITS_TYPE.row.labels))


def _carrier(adapter: GraphQuery) -> TypeExpr:
    """The scalar carrier of a graph's weights.

    Parameters
    ----------
    adapter : GraphQuery
        The descriptor of the graph.

    Returns
    -------
    TypeExpr
        `LogWeight` for LogProb factors and `Real` for Markov ones.
    """
    if isinstance(adapter, StringGraphQuery):
        return carrier_type(adapter.components[0].relation)
    return carrier_type(adapter.factors[0].relation)


def ranked_type(word: TypeApplication) -> RecordType:
    """Return the record of one ranked word of a variable.

    Parameters
    ----------
    word : TypeApplication
        The variable's observation family.

    Returns
    -------
    RecordType
        The word and its conditional log probability.
    """
    return RecordType(
        row=TypeRow(
            fields=(
                RowField(label="log_prob", type=LOG_WEIGHT),
                RowField(label="word", type=word),
            )
        )
    )


def string_graph_candidates_type(adapter: StringGraphBeliefQuery) -> RecordType:
    """Return the record of candidate words a belief query reads.

    Parameters
    ----------
    adapter : StringGraphBeliefQuery
        The descriptor of the graph.

    Returns
    -------
    RecordType
        One field per variable without a fixed word, a list of its words.
    """
    return RecordType(
        row=TypeRow(
            fields=tuple(
                RowField(label=name, type=adapter.ranked_list.with_(arguments=(word,)))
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


def string_graph_record_types(
    adapter: GraphQuery,
) -> tuple[RecordType, RecordType, RecordType, RecordType, RecordType]:
    """Return the record types a graph's queries read and return.

    Parameters
    ----------
    adapter : GraphQuery
        The descriptor of the graph.

    Returns
    -------
    tuple of RecordType
        The observations (one field per variable without a fixed word),
        the weights, the counts, the words (one field per variable), and
        the path (its weight, counts, and words).
    """
    carrier = _carrier(adapter)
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
    adapter: GraphQuery,
) -> tuple[tuple[TypeExpr, ...], TypeExpr]:
    """Return a graph request's argument types and result type.

    Parameters
    ----------
    adapter : GraphQuery
        The descriptor of the graph and operation.

    Returns
    -------
    tuple
        The argument types in order and the result type.
    """
    # a rendering reads one word, so it has a type on a graph with no forest
    if isinstance(adapter, StringGraphQuery) and adapter.operation == "text":
        assert adapter.variable is not None
        return (adapter.word_types[adapter.variable],), STRING
    observations, weights, counts, _, path = string_graph_record_types(adapter)
    if isinstance(adapter, StringGraphBeliefQuery):
        candidates = string_graph_candidates_type(adapter)
        return (
            candidates,
            observations,
            weights,
            BELIEF_LIMITS_TYPE,
        ), adapter.ranked_list
    inputs: tuple[TypeExpr, ...] = (observations, weights, LIMITS_TYPE)
    if adapter.operation == "sample":
        return (*inputs, REAL), path
    if adapter.operation == "rank":
        assert adapter.ranked_list is not None
        return (INT, *inputs), adapter.ranked_list
    results: dict[str, TypeExpr] = {
        "weight": _carrier(adapter),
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


def _ranked_list(
    items: list[object],
    result_type: TypeExpr,
    ranked: tuple[ConstructorId, ConstructorId],
) -> RuntimeConstructor:
    """Build the list a ranking or belief query returns.

    Parameters
    ----------
    items : list
        The ranked records, first to last.
    result_type : TypeExpr
        The list type the handler answers.
    ranked : tuple of ConstructorId
        The list's empty and extending constructors.

    Returns
    -------
    RuntimeConstructor
        The list.
    """
    assert isinstance(result_type, TypeApplication)
    empty, extend = ranked
    value = RuntimeConstructor(
        constructor=empty,
        static_arguments=result_type.arguments,
        fields=(),
        result_type=result_type,
    )
    for item in reversed(items):
        value = RuntimeConstructor(
            constructor=extend,
            static_arguments=result_type.arguments,
            fields=(item, value),
            result_type=result_type,
        )
    return value


def _list_items(
    value: object, ranked: tuple[ConstructorId, ConstructorId]
) -> list[object]:
    """Read the elements of a list value.

    Parameters
    ----------
    value : object
        The runtime list.
    ranked : tuple of ConstructorId
        The list's empty and extending constructors.

    Returns
    -------
    list
        Its elements, first to last.
    """
    empty, extend = ranked
    items: list[object] = []
    while True:
        assert isinstance(value, RuntimeConstructor)
        if value.constructor == empty:
            return items
        assert value.constructor == extend
        head, value = value.fields
        items.append(head)


class _GraphReader:
    """Read the observations of a graph's variables.

    Parameters
    ----------
    adapter : GraphQuery
        The graph's descriptor.
    name : str
        The graph named in diagnostics.
    """

    def __init__(self, adapter: GraphQuery, name: str) -> None:
        self.reader = adapter
        self.name = name
        self.tables = tuple(
            {symbol: index for index, symbol in enumerate(alphabet)}
            for alphabet in adapter.alphabets
        )
        self.labels = tuple(
            sorted(
                name
                for name, fixed in zip(adapter.variables, adapter.observed, strict=True)
                if fixed is None
            )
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
        name = self.reader.variables[variable]
        return decode_word(
            value,
            self.reader.words[variable],
            self.tables[variable],
            f"variable {name!r}",
            f"variable {name!r} of {self.name!r}",
            self.reader.alphabet_names[variable],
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
                zip(self.reader.variables, self.reader.observed, strict=True)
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
        _, split_id, any_id = self.reader.words[variable]
        if symbols is None:
            return RuntimeConstructor(
                constructor=any_id,
                static_arguments=(),
                fields=(),
                result_type=self.reader.word_types[variable],
            )
        alphabet = self.reader.alphabets[variable]
        return RuntimeConstructor(
            constructor=split_id,
            static_arguments=(),
            fields=(" ".join(alphabet[symbol] for symbol in symbols),),
            result_type=self.reader.word_types[variable],
        )


class _GraphQuery(_GraphReader):
    """Decode a graph's observations and combine its components' queries.

    Parameters
    ----------
    adapter : StringGraphQuery
        The graph, its components, and the operation.
    name : str
        The graph named in diagnostics.
    """

    def __init__(self, adapter: StringGraphQuery, name: str) -> None:
        super().__init__(adapter, name)
        self.adapter = adapter
        operation = {"log_prob": "weight", "text": "weight", "rank": "weight"}.get(
            adapter.operation, adapter.operation
        )
        self.components: tuple[_Query, ...] = tuple(
            _query_for(component.with_(operation=operation), name)
            for component in adapter.components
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

    @property
    def algebra(self) -> Semiring:
        """The algebra of the graph's weights, which a rendering never reads.

        Returns
        -------
        Semiring
            Markov or LogProb.
        """
        return relation_layout(self.adapter.components[0].relation).algebra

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
        if adapter.operation == "rank":
            return self._rank(argument, result_type)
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
        self._require_normalizers(
            name,
            component,
            [
                (index, mass if index == component else other)
                for index, other in enumerate(masses)
            ],
        )
        return _conditional_log_ratio(masses[component], mass, self.algebra)

    def _require_normalizers(
        self, name: str, component: int, masses: list[tuple[int, torch.Tensor]]
    ) -> None:
        """Refuse a conditional law of a variable whose normalizers vanish.

        Parameters
        ----------
        name : str
            The variable.
        component : int
            Its component.
        masses : list of pairs
            Each component and its weight, the variable's own component
            with the variable unobserved.

        Raises
        ------
        ValueError
            If a component's weight is not positive and finite.
        """
        for index, other in masses:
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

    def _rank(self, argument: tuple[object, ...], result_type: TypeExpr) -> object:
        """The most probable words of one variable given the other observations.

        Paths of the variable's component, with the variable unobserved, are
        enumerated in decreasing weight, and each new word they spell on its
        tape is scored exactly by the component's weight with that word.
        The ranking stops once it holds the requested number of words and the
        last of them is at least as probable as all the paths not yet
        enumerated together, which bounds every word not yet seen, or once
        the paths are exhausted.

        Parameters
        ----------
        argument : tuple
            The count, observations, weights record, and limits.
        result_type : TypeExpr
            The list type the handler answers.

        Returns
        -------
        object
            The words with their conditional log probabilities, best first,
            ties in the order their first paths were enumerated.

        Raises
        ------
        ValueError
            If the count is negative, the variable has no conditional law,
            its machine is cyclic under the observations, or the words are
            not certain within `work` enumerated paths.
        """
        adapter = self.adapter
        variable = adapter.variable
        assert variable is not None and adapter.ranked is not None
        name = adapter.variables[variable]
        count = host_index(argument[0], "the count of words")
        if count < 0:
            raise ValueError(
                f"the count of words of variable {name!r} of {self.name!r} must be "
                f"nonnegative, got {count}"
            )
        words = self.observations(argument[1])
        weights = _read_record(argument[2], adapter.fields)
        limits = argument[3]
        place = adapter.placement[variable]
        if place is None:
            raise ValueError(
                f"variable {name!r} of {self.name!r} is in no factor, so its "
                "words have no law"
            )
        component, tape = place
        unobserved = list(words)
        unobserved[variable] = None
        self._require_law(unobserved)
        carrier = _carrier(adapter)
        totals = [
            self._call(index, unobserved, weights, limits, carrier)
            for index in range(len(self.components))
        ]
        masses = [total for total in totals if isinstance(total, torch.Tensor)]
        assert len(masses) == len(totals)
        self._require_normalizers(name, component, list(enumerate(masses)))
        mass = masses[component]
        log_mass = float(mass.detach())
        if self.algebra is MARKOV:
            log_mass = math.log(log_mass)
        query = self.components[component]
        fields = query.public_fields
        reading = (
            *(self.word(item, unobserved[item]) for item in self.tapes[component]),
            RuntimeRecord(
                labels=fields, values=tuple(weights[label] for label in fields)
            ),
            limits,
        )
        _, work, _ = _Query.limits(limits)
        scores: dict[tuple[int, ...], torch.Tensor] = {}
        ranked: list[tuple[int, ...]] = []
        requested = min(max(count, 1), work)
        while count:
            paths = query.ranked_paths(reading, requested) if requested else ()
            enumerated = math.fsum(
                math.exp(float(weight.detach()) - log_mass) for _, weight in paths
            )
            for spelled, _ in paths:
                word = spelled[tape]
                if word not in scores:
                    observed = list(unobserved)
                    observed[variable] = word
                    score = self._call(component, observed, weights, limits, carrier)
                    assert isinstance(score, torch.Tensor)
                    scores[word] = _conditional_log_ratio(score, mass, self.algebra)
            # a stable sort keeps ties in the order of their first paths
            ranked = sorted(scores, key=lambda item: -float(scores[item].detach()))
            if requested and len(paths) < requested:
                break
            if len(ranked) >= count:
                last = math.exp(float(scores[ranked[count - 1]].detach()))
                # the unenumerated mass, with the rounding of its sum
                bound = 1.0 - enumerated + 4 * (len(paths) + 2) * _EPSILON
                if last >= bound:
                    break
            if requested >= work:
                raise ValueError(
                    f"the {count} most probable words of variable {name!r} of "
                    f"{self.name!r} are not certain within limit 'work' = {work} "
                    "enumerated paths"
                )
            requested = min(2 * requested, work)
        element = (
            result_type.arguments[0]
            if isinstance(result_type, TypeApplication)
            else None
        )
        encoded = not isinstance(element, RecordType)
        items = [
            _build_record(
                {"log_prob": scores[word], "word": self.word(variable, word)}, encoded
            )
            for word in ranked[:count]
        ]
        return _ranked_list(items, result_type, adapter.ranked)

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


class _BeliefQuery(_GraphReader):
    """Tabulate a graph's factors on candidate words and run pruned messages.

    Parameters
    ----------
    adapter : StringGraphBeliefQuery
        The graph, its factors, and the queried variable.
    name : str
        The graph named in diagnostics.
    """

    def __init__(self, adapter: StringGraphBeliefQuery, name: str) -> None:
        super().__init__(adapter, name)
        self.adapter = adapter
        self.algebra: Semiring = relation_layout(adapter.factors[0].relation).algebra
        self.factors: tuple[_Query, ...] = tuple(
            _query_for(factor, name) for factor in adapter.factors
        )
        self.tapes = {
            variable: StringSet(
                alphabet=FinSet(name=alphabet, cardinality=len(symbols))
            )
            for variable, alphabet, symbols in zip(
                adapter.variables,
                adapter.alphabet_names,
                adapter.alphabets,
                strict=True,
            )
        }

    def supports(
        self, candidates: object, words: list[tuple[int, ...] | None]
    ) -> dict[str, tuple[tuple[int, ...], ...]]:
        """Read each variable's candidate words.

        An observed variable's support is its word; candidates given for it
        must include that word.

        Parameters
        ----------
        candidates : object
            The candidates record, or its first-order encoding.
        words : list
            Each variable's observation, or None where it is unobserved.

        Returns
        -------
        dict
            Each variable's ordered candidates, by name.

        Raises
        ------
        ValueError
            If a candidate is not a word, repeats a word, or omits the
            variable's observation, or an unobserved variable has none.
        """
        adapter = self.adapter
        given = _read_record(candidates, self.labels)
        supports: dict[str, tuple[tuple[int, ...], ...]] = {}
        for index, (name, word) in enumerate(
            zip(adapter.variables, words, strict=True)
        ):
            listed: list[tuple[int, ...]] = []
            for item in (
                _list_items(given[name], adapter.ranked) if name in given else ()
            ):
                symbols = self.decode(index, item)
                if symbols is None:
                    raise ValueError(
                        f"a candidate of variable {name!r} of {self.name!r} is "
                        "unobserved; a candidate is a word"
                    )
                if symbols in listed:
                    raise ValueError(
                        f"the candidates of variable {name!r} of {self.name!r} "
                        "repeat a word"
                    )
                listed.append(symbols)
            if word is not None:
                if listed and word not in listed:
                    raise ValueError(
                        f"the candidates of variable {name!r} of {self.name!r} "
                        "exclude its observation"
                    )
                supports[name] = (word,)
            elif not listed:
                raise ValueError(
                    f"variable {name!r} of {self.name!r} is unobserved and has no "
                    "candidates"
                )
            else:
                supports[name] = tuple(listed)
        return supports

    def evaluate(self, argument: object, result_type: TypeExpr) -> object:
        """Evaluate the beliefs at the checked runtime arguments.

        Parameters
        ----------
        argument : object
            The candidates, observations, weights record, and limits.
        result_type : TypeExpr
            The list type the handler answers.

        Returns
        -------
        object
            Each candidate of the variable with its approximate posterior
            log probability, in candidate order.

        Raises
        ------
        ValueError
            If a setting is out of range, the tables exceed `entries`, the
            schedule empties a support, or it does not converge within
            `iterations` sweeps.
        """
        adapter = self.adapter
        assert isinstance(argument, tuple)
        candidates, observations, weights_record, limits = argument
        words = self.observations(observations)
        supports = self.supports(candidates, words)
        weights = _read_record(weights_record, adapter.fields)
        settings = _read_record(limits, _BELIEF_LABELS)
        beam = host_index(settings["beam"], "limit 'beam'")
        entries = host_index(settings["entries"], "limit 'entries'")
        iterations = host_index(settings["iterations"], "limit 'iterations'")
        tolerance = float(torch.as_tensor(settings["tolerance"]).detach())
        damping = float(torch.as_tensor(settings["damping"]).detach())
        for label, value, valid in (
            ("beam", beam, beam >= 1),
            ("entries", entries, entries >= 0),
            ("iterations", iterations, iterations >= 1),
            ("tolerance", tolerance, math.isfinite(tolerance) and tolerance > 0),
            ("damping", damping, 0 <= damping < 1),
        ):
            if not valid:
                raise ValueError(f"limit {label!r} is out of range, got {value}")
        names = adapter.variables
        scopes = tuple(tuple(names[item] for item in scope) for scope in adapter.scopes)
        size = sum(math.prod(len(supports[item]) for item in scope) for scope in scopes)
        if size > entries:
            raise ValueError(
                f"the factor tables of {self.name!r} have {size} entries, more "
                f"than limit 'entries' = {entries}"
            )
        query_limits = RuntimeRecord(
            labels=_QUERY_LABELS,
            values=tuple(settings[label] for label in _QUERY_LABELS),
        )
        carrier = _carrier(adapter)
        tables = []
        for factor, scope, indices in zip(
            self.factors, scopes, adapter.scopes, strict=True
        ):
            fields = factor.public_fields
            record = RuntimeRecord(
                labels=fields, values=tuple(weights[label] for label in fields)
            )
            values = []
            for combination in product(*(supports[item] for item in scope)):
                value = factor.evaluate(
                    (
                        *(
                            self.word(item, word)
                            for item, word in zip(indices, combination, strict=True)
                        ),
                        record,
                        query_limits,
                    ),
                    carrier,
                )
                assert isinstance(value, torch.Tensor)
                values.append(value)
            table = torch.stack(values).reshape(
                tuple(len(supports[item]) for item in scope)
            )
            tables.append(log_factor_table(table, self.algebra))
        schedule = FiniteStringBeliefSchedule(scopes, supports, self.tapes)
        result = schedule.run_pruned_tables(
            tuple(tables),
            beam=beam,
            max_sweeps=iterations,
            tolerance=tolerance,
            damping=damping,
        )
        name = names[adapter.variable]
        if result.log_marginals is None:
            raise ValueError(
                f"the pruned beliefs of variable {name!r} of {self.name!r} have no "
                f"support: {result.diagnostic}"
            )
        if result.status != "converged":
            raise ValueError(
                f"the pruned beliefs of variable {name!r} of {self.name!r} did not "
                f"converge to limit 'tolerance' = {tolerance} within limit "
                f"'iterations' = {iterations} sweeps"
            )
        beliefs = result.log_marginals[name]
        element = (
            result_type.arguments[0]
            if isinstance(result_type, TypeApplication)
            else None
        )
        encoded = not isinstance(element, RecordType)
        items = [
            _build_record(
                {"log_prob": beliefs[index], "word": self.word(adapter.variable, word)},
                encoded,
            )
            for index, word in enumerate(supports[name])
        ]
        return _ranked_list(items, result_type, adapter.ranked)


def _graph_for(adapter: GraphQuery, name: str) -> _GraphQuery | _BeliefQuery:
    """The shared runtime of a graph query, created on first use.

    Parameters
    ----------
    adapter : GraphQuery
        The query descriptor.
    name : str
        The graph named in diagnostics.

    Returns
    -------
    _GraphQuery or _BeliefQuery
        The runtime.
    """
    key = (adapter, name)
    query = _GRAPHS.get(key)
    if query is None:
        query = (
            _BeliefQuery(adapter, name)
            if isinstance(adapter, StringGraphBeliefQuery)
            else _GraphQuery(adapter, name)
        )
        _GRAPHS[key] = query
        if len(_GRAPHS) > _GRAPH_CACHE_SIZE:
            _GRAPHS.popitem(last=False)
    else:
        _GRAPHS.move_to_end(key)
    return query


def string_graph_handler(definition: HandlerDef, adapter: GraphQuery) -> RuntimeHandler:
    """Serve a generated string graph query on the reference machine.

    Parameters
    ----------
    definition : HandlerDef
        The checked foreign handler to implement.
    adapter : GraphQuery
        The descriptor attached to the checked handler.

    Returns
    -------
    RuntimeHandler
        A linear string graph query attachment.
    """
    per_variable = isinstance(adapter, StringGraphBeliefQuery) or (
        adapter.variable is not None
    )
    name = definition.name.rsplit(".", 3 if per_variable else 2)[0]
    query = _graph_for(adapter, name)
    result = definition.output_type
    listed = adapter.operation in ("rank", "beliefs")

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
        if listed:
            return isinstance(value, RuntimeConstructor) and value.result_type == result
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


def _validate_ranked(
    ranked: tuple[ConstructorId, ConstructorId],
    ranked_list: TypeApplication,
    registry: KernelRegistry,
) -> None:
    """Check that a ranking's list type has the constructors it builds with.

    Parameters
    ----------
    ranked : tuple of ConstructorId
        The empty and the extending constructor.
    ranked_list : TypeApplication
        The list type.
    registry : KernelRegistry
        The module's resolved declarations.

    Raises
    ------
    KernelError
        The family is not a list of the ranked records with those
        constructors.
    """
    try:
        family = registry.family_for_type(ranked_list)
    except (KeyError, ValueError, TypeError) as error:
        raise KernelError("a ranking requires its declared list family") from error
    empty, extend = ranked
    declared = {
        item.id: item
        for item in registry.constructors.values()
        if item.family == family.id
    }
    if (
        set(declared) != {empty, extend}
        or declared[empty].fields
        or len(declared[extend].fields) != 2
        or len(ranked_list.arguments) != 1
    ):
        raise KernelError("a ranking requires a list family of its ranked records")


def validate_string_graph(
    definition: HandlerDef, adapter: GraphQuery, registry: KernelRegistry
) -> None:
    """Recheck that the portable handler has the exact declared graph contract.

    Parameters
    ----------
    definition : HandlerDef
        The enclosing module's checked handler.
    adapter : GraphQuery
        The handler's portable graph semantics.
    registry : KernelRegistry
        The module's resolved declarations.

    Raises
    ------
    KernelError
        The declared handler does not preserve its nominal word, list,
        and Compute types.
    """
    for words, word_type in zip(adapter.words, adapter.word_types, strict=True):
        if word_family(words, registry) != word_type:
            raise KernelError(
                "a string graph variable requires its nominal observation family"
            )
    relations = (
        adapter.factors
        if isinstance(adapter, StringGraphBeliefQuery)
        else adapter.components
    )
    for relation in relations:
        if (
            relation_layout(relation.relation).algebra
            is not relation_layout(relations[0].relation).algebra
        ):
            raise KernelError("string graph factors require one shared algebra")
    if adapter.ranked is not None:
        assert adapter.ranked_list is not None
        _validate_ranked(adapter.ranked, adapter.ranked_list, registry)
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
    "BELIEF_BOUNDS_TYPE",
    "BELIEF_LIMITS_TYPE",
    "BELIEF_SOLVE_DEFAULTS",
    "GraphQuery",
    "ranked_type",
    "string_graph_candidates_type",
    "string_graph_handler",
    "string_graph_query_types",
    "string_graph_record_types",
    "validate_string_graph",
]
