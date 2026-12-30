"""Compile a deduction's chart queries to one indexed kernel.

A deduction whose derivations no search enumerates is settled by its
chart: the weight of every derivable item, summed over its derivations in
the deduction's semiring. The rounds that settle it are the foreign query
`quivers.qiec.foreign.DeductionChart`, evaluated by
`quivers.qiec._weighted_chart`, which reads the rules off the checked
presentation and the semiring as data, so nothing here depends on which
semiring it is.

What stays a computation of the module is each weight that is not the
semiring's unit: ``<D>.$chart_weight<i>`` takes the variables rule ``i``'s
weight reads, and ``<D>.$chart_entry<i>`` is lexical entry ``i``'s weight.
The kernel calls them, so a learned weight is read from the ``Param``
store the query is run under. The query answers its value with whether
the stop certifies it, and the deduction's settlement refuses or reports a
stop that does not.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Literal

from quivers.dsl._deduction_outcomes import _register_query_handler
from quivers.dsl.deduction_interface import FACT_QUERIES, fact_list_names
from quivers.qiec._deduction_terms import DeductionTerms
from quivers.qiec._deduction_witness import weighted_items_family
from quivers.qiec.canonical import tensor_type
from quivers.qiec.declarations import ConstructorDecl, FieldDef
from quivers.qiec.effects import ArgumentDef, EffectRef, EffectRow, OperationDef
from quivers.qiec.foreign import DeductionChart
from quivers.qiec.identifiers import EffectId, OperationId
from quivers.qiec.kinds import NAT, IndexBinder
from quivers.qiec.terms import (
    Computation,
    Handle,
    Local,
    Projection,
    Return,
    TensorValue,
    Value,
    Var,
)
from quivers.qiec.types import (
    BOOL,
    REAL,
    STRING,
    IndexLiteral,
    IndexVariable,
    TypeApplication,
    TypeExpr,
    product_type,
)

if TYPE_CHECKING:
    from quivers.dsl.deduction_elaboration import _Context, _System
    from quivers.dsl.qiec_lowering import _Elaborator
    from quivers.qiec.module import NamedComputation


def fact_listings(elaborator: _Elaborator, system: _System) -> tuple[str, ...]:
    """The listings of the settled chart the program's queries over facts need.

    Parameters
    ----------
    elaborator : _Elaborator
        The module builder, whose demanded members include every dotted
        name the program writes and every member requested from outside it.
    system : _System
        The deduction.

    Returns
    -------
    tuple[str, ...]
        ``"goals"`` when ``goals`` is demanded and ``"items"`` when
        ``closure`` is, in that order.
    """
    return tuple(
        listing
        for query, listing in FACT_QUERIES.items()
        if system.name(query) in elaborator.demanded_members
    )


def demanded_listings(elaborator: _Elaborator, system: _System) -> tuple[str, ...]:
    """The queries over facts the program names, as it names them.

    Parameters
    ----------
    elaborator : _Elaborator
        The module builder, with the program's demanded members.
    system : _System
        The deduction.

    Returns
    -------
    tuple[str, ...]
        ``G.goals`` and ``G.closure``, those demanded, in that order.
    """
    return tuple(
        f"{system.decl.name}.{query}"
        for query, listing in FACT_QUERIES.items()
        if listing in fact_listings(elaborator, system)
    )


def names_weighted_items(elaborator: _Elaborator, system: _System) -> bool:
    """Whether the program needs the deduction's list of weighted facts.

    Parameters
    ----------
    elaborator : _Elaborator
        The module builder, with the program's demanded members.
    system : _System
        The deduction.

    Returns
    -------
    bool
        Whether a query over facts, the list's type, one of its
        constructors, or its fold is demanded.
    """
    return lists_facts(elaborator, system) or any(
        name in elaborator.demanded_members
        for name in fact_list_names(system.decl.name)
    )


def lists_facts(elaborator: _Elaborator, system: _System) -> bool:
    """Whether the program names a query that settles the chart over facts.

    The queries over facts, `FACT_QUERIES`, and the helpers they call are
    generated for a chart deduction only when the program names one, so a
    deduction queried only through its entry elaborates without them.

    Parameters
    ----------
    elaborator : _Elaborator
        The module builder, whose demanded members include every dotted
        name the program writes and every member requested from outside it.
    system : _System
        The deduction.

    Returns
    -------
    bool
        Whether ``goals`` or ``closure`` of the deduction is demanded.
    """
    return bool(fact_listings(elaborator, system))


def declare_fact_list(elaborator: _Elaborator, system: _System) -> None:
    """Declare the deduction's list of weighted items.

    Parameters
    ----------
    elaborator : _Elaborator
        The module builder and declaration registry.
    system : _System
        The deduction whose item and weight types label the entries.
    """
    # The finite witness operations read the same fact list.
    family = weighted_items_family(elaborator.source.module_name, system.decl.name)
    rows = TypeApplication(constructor=family.type_constructor, arguments=())
    elaborator.families[family.name] = family
    elaborator.registry.register_family(family)
    fields = (
        FieldDef(name="item", type=system.item),
        FieldDef(name="weight", type=system.carrier),
        FieldDef(name="tail", type=rows),
    )
    for tag, identity, held in zip(
        ("nil", "cons"), family.constructors, ((), fields), strict=True
    ):
        constructor = ConstructorDecl(
            id=identity,
            family=family.id,
            name=system.name(f"weighted_{tag}"),
            telescope=(),
            fields=held,
            result_indices=(),
        )
        elaborator.constructors[constructor.name] = constructor
        elaborator.registry.register_constructor(constructor)


def rule_variables(
    elaborator: _Elaborator, system: _System
) -> Mapping[int, tuple[tuple[str, TypeExpr], ...]]:
    """The variables the weight of each weighted rule reads, with their types.

    A rule not listed has the semiring's unit. A computed weight takes
    every variable the rule writes. A learned weight is keyed by those that
    are not positions, so it takes them alone, and one computation of it
    serves every position. A normalized production's weight takes none.

    Parameters
    ----------
    elaborator : _Elaborator
        The module builder and declaration registry.
    system : _System
        The deduction.

    Returns
    -------
    Mapping[int, tuple[tuple[str, TypeExpr], ...]]
        By the index of each weighted rule, its weight's parameters.
    """
    presented = system.presentation_cell[0]
    assert presented is not None
    terms = DeductionTerms(
        system.item,
        system.term_labels,
        system.data_label_types,
        elaborator.registry.constructors,
        elaborator.registry.families,
    )
    found: dict[int, tuple[tuple[str, TypeExpr], ...]] = {}
    for index, rule in enumerate(system.rules):
        source = rule.presented.rule
        computed = source.weight is not None
        if system.normalized_cell[0] and not computed:
            found[index] = ()
            continue
        if not computed and not (system.semiring.log_weights and rule.reads_weight):
            continue
        types = terms.variable_types(presented.presentation, source)
        found[index] = tuple(
            (binder.name, types[binder.name])
            for binder in source.written
            if isinstance(binder, IndexBinder)
            and binder.name in types
            and (computed or binder.sort != NAT)
        )
    return found


def weighted_entries(system: _System) -> tuple[int, ...]:
    """The lexical entries whose weight is not the semiring's unit.

    Parameters
    ----------
    system : _System
        The deduction.

    Returns
    -------
    tuple of int
        Their indices.
    """
    return tuple(
        index
        for index, entry in enumerate(system.entries)
        if system.normalized_cell[0]
        or (system.semiring.log_weights and (entry.learnable or entry.families))
    )


class _Chart:
    """Term builders for one deduction's chart queries.

    Parameters
    ----------
    context : _Context
        The deduction's checked term builders and registered signatures.
    """

    def __init__(self, context: _Context) -> None:
        self.c = context
        self.s = context.system
        self.lexical = bool(self.s.entries)
        self.inputs: tuple[str, ...] = (
            ("tokens",) if self.lexical else ("axioms", "weights")
        )
        self.weights = rule_variables(context.elaborator, self.s)
        self.entries = weighted_entries(self.s)

    def build(
        self, suffix: str, names: tuple[str, ...], body: Callable[..., Computation]
    ) -> NamedComputation:
        """Check one computation against its predeclared signature.

        Parameters
        ----------
        suffix : str
            The computation's name after the deduction's.
        names : tuple[str, ...]
            The parameter names.
        body : Callable[..., Computation]
            Builds the body from the parameters.

        Returns
        -------
        NamedComputation
            The checked computation.
        """
        signature = self.c.signatures[self.s.name(suffix)]
        locals_ = tuple(
            Local(name=name, type=type_)
            for name, type_ in zip(names, self.c.inputs(signature), strict=True)
        )
        return self.c.computation(signature, locals_, body(*locals_))

    def weight_computations(self) -> list[NamedComputation]:
        """The computations of the rules' and the entries' weights.

        Returns
        -------
        list of NamedComputation
            One for each weighted rule and each weighted entry.
        """

        def rule_weight(index: int) -> Callable[..., Computation]:
            """The weight of a rule from the variables it reads.

            Parameters
            ----------
            index : int
                The rule's index.

            Returns
            -------
            Callable
                The body over the variables.
            """
            names = tuple(name for name, _ in self.weights[index])
            return lambda *variables: self.c.application_weight(
                index,
                self.s.rules[index],
                dict(zip(names, variables, strict=True)),
                lambda weight: Return(value=weight),
            )

        def entry_weight(index: int) -> Callable[..., Computation]:
            """The weight of a lexical entry.

            Parameters
            ----------
            index : int
                The entry's index.

            Returns
            -------
            Callable
                The body.
            """
            return lambda: self.c.entry_weight(
                index, self.s.entries[index], lambda weight: Return(value=weight)
            )

        return [
            *(
                self.build(
                    f"chart_weight{index}",
                    tuple(name for name, _ in variables),
                    rule_weight(index),
                )
                for index, variables in self.weights.items()
            ),
            *(
                self.build(f"chart_entry{index}", (), entry_weight(index))
                for index in self.entries
            ),
        ]

    def adapter(self, mode: Literal["goal", "goals", "items"]) -> DeductionChart:
        """What one of the deduction's chart queries computes.

        Parameters
        ----------
        mode : str
            What the query answers.

        Returns
        -------
        DeductionChart
            The chart's description.
        """
        system, signatures = self.s, self.c.signatures
        presented = system.presentation_cell[0]
        assert presented is not None
        listed = self.c.elaborator.constructors
        return DeductionChart(
            mode=mode,
            presentation=presented.presentation,
            semiring=system.semiring,
            lexicon=system.ground_lexicon if self.lexical else None,
            entry_weights=tuple(
                (index, signatures[system.name(f"chart_entry{index}")].id)
                for index in self.entries
            ),
            rule_weights=tuple(
                (
                    system.rules[index].presented.rule.name,
                    signatures[system.name(f"chart_weight{index}")].id,
                    tuple(name for name, _ in variables),
                )
                for index, variables in self.weights.items()
            ),
            productions=None if self.c.table is None else len(system.table),
            start=system.start,
            depth=system.depth_cell[0],
            tolerance=system.tolerance_cell[0],
            item_type=system.item,
            item_constructors=system.term_labels,
            data_types=system.data_label_types,
            facts=None
            if mode == "goal"
            else (
                listed[system.name("weighted_nil")].id,
                listed[system.name("weighted_cons")].id,
            ),
        )

    def settled(
        self,
        mode: Literal["goal", "goals", "items"],
        answer: TypeExpr,
        inputs: tuple[Value, ...],
        extent: IndexVariable | IndexLiteral,
    ) -> Handle:
        """Run one of the deduction's chart queries.

        Parameters
        ----------
        mode : str
            What the query answers.
        answer : TypeExpr
            The type of the value it answers.
        inputs : tuple of Value
            The input, and the fact list for a listing.
        extent : IndexVariable or IndexLiteral
            The input's extent.

        Returns
        -------
        Handle
            The handled query, a product of the value, whether its stop
            certifies it, and the distance of the last two charts.
        """
        elaborator, system = self.c.elaborator, self.s
        adapter = self.adapter(mode)
        stem = mode if self.c.table is None else f"weighted_{mode}"
        effect_name = system.interface(f"Chart_{stem}")
        effect = EffectId.owned(
            elaborator.source.module_name, effect_name, "effect", effect_name
        )
        variable = IndexVariable(name="n", sort=NAT)
        types = (
            (
                tensor_type(system.item, (variable,)),
                tensor_type(system.carrier, (variable,)),
            )
            if adapter.lexicon is None
            else (tensor_type(STRING, (variable,)),)
        )
        given = tuple(
            ArgumentDef(name=name, type=type_)
            for name, type_ in zip(self.inputs, types, strict=True)
        )
        if adapter.facts is not None:
            given = (*given, ArgumentDef(name="facts", type=answer))
        if self.c.table is not None:
            given = (*given, ArgumentDef(name="productions", type=self.c.table.type))
            inputs = (*inputs, Var(local=self.c.table))
        operation = OperationDef(
            id=OperationId.derive(effect, "operation", "query"),
            name="query",
            telescope=(IndexBinder(name="n", sort=NAT),),
            arguments=given,
            result_type=product_type(answer, BOOL, REAL),
        )
        introduced = {
            entry.instance: entry
            for computation in adapter.weight_computations
            for entry in elaborator.registry.computations[computation].effects.entries
        }
        instance, handler = _register_query_handler(
            elaborator,
            system.decl,
            EffectRef(id=effect, name=effect_name),
            operation,
            system.interface(f"chart_{stem}_query"),
            system.interface(f"query_chart_{stem}"),
            adapter,
            EffectRow(entries=tuple(introduced.values())),
        )
        elaborator.registry.register_handler(handler)
        return Handle(
            instance=instance.entry.instance,
            handler=handler.id,
            computation=self.c.request(
                instance,
                operation.name,
                (extent,),
                inputs,
                operation.result_type,
                "chart",
                mode,
            ),
            static_arguments=(),
        )

    def stopped(self, chart: Local, value: Value) -> Computation:
        """Stop at a settled chart under the deduction's settlement.

        Parameters
        ----------
        chart : Local
            The query's answer.
        value : Value
            The weight the stop is at.

        Returns
        -------
        Computation
            The weight, when the chart's stop certifies it.
        """
        handlers = self.s.handlers_cell[0]
        assert handlers is not None
        return self.c.settled(
            self.c.stop(
                value,
                Projection(value=Var(local=chart), position=1, result_type=BOOL),
                Projection(value=Var(local=chart), position=2, result_type=REAL),
            ),
            handlers,
        )

    def run(self, *inputs: Local) -> Computation:
        """The goal's weight over an input.

        Parameters
        ----------
        *inputs : Local
            The sentence, or the axioms and their weights.

        Returns
        -------
        Computation
            The settled weight.
        """
        carrier = self.s.carrier
        query = self.settled(
            "goal", carrier, tuple(Var(local=item) for item in inputs), self.c.extent
        )
        return self.c.bind(
            "chart",
            product_type(carrier, BOOL, REAL),
            query,
            lambda chart: self.stopped(
                chart,
                Projection(value=Var(local=chart), position=0, result_type=carrier),
            ),
        )

    def listing(self, mode: Literal["goals", "items"]) -> Callable[..., Computation]:
        """A query over facts.

        Parameters
        ----------
        mode : str
            Whether it lists the goal items or every item.

        Returns
        -------
        Callable[..., Computation]
            The body over the sentence, for a lexical deduction, and the
            facts. A deduction without a lexicon takes its axioms from the
            facts alone.
        """

        def body(*given: Local) -> Computation:
            """List the settled chart over facts.

            Parameters
            ----------
            *given : Local
                The parameters.

            Returns
            -------
            Computation
                The list.
            """
            *tokens, facts = given
            rows = facts.type
            extent: IndexVariable | IndexLiteral = self.c.extent
            inputs: tuple[Value, ...] = tuple(Var(local=item) for item in tokens)
            if not self.lexical:
                extent = IndexLiteral(value=0, sort=NAT)
                inputs = tuple(
                    TensorValue(items=(), result_type=tensor_type(type_, (extent,)))
                    for type_ in (self.s.item, self.s.carrier)
                )
            query = self.settled(mode, rows, (*inputs, Var(local=facts)), extent)
            return self.c.bind(
                "chart",
                product_type(rows, BOOL, REAL),
                query,
                lambda chart: self.c.bind(
                    "certified",
                    self.s.carrier,
                    self.stopped(chart, self.c.element(self.s.semiring.zero())),
                    lambda _: Return(
                        value=Projection(
                            value=Var(local=chart), position=0, result_type=rows
                        )
                    ),
                ),
            )

        return body


def elaborate_chart(context: _Context) -> list[NamedComputation]:
    """Build and check the chart's weights, its entry and its queries over facts.

    Parameters
    ----------
    context : _Context
        The deduction's term builders.

    Returns
    -------
    list[NamedComputation]
        The checked computations. The variant that takes a table of
        production weights has the weights and the entry alone.
    """
    chart = _Chart(context)
    result = [
        *chart.weight_computations(),
        chart.build("run", chart.inputs, chart.run),
    ]
    if context.table is not None:
        return result
    listings = fact_listings(context.elaborator, context.system)
    modes: tuple[Literal["goals", "items"], ...] = ("goals", "items")
    result.extend(
        chart.build(
            query,
            (*(chart.inputs if chart.lexical else ()), "facts"),
            chart.listing(mode),
        )
        for query, listing in FACT_QUERIES.items()
        for mode in modes
        if mode == listing and listing in listings
    )
    return result


__all__ = []
