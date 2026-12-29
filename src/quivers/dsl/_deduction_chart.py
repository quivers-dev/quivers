"""Compile nonlexical deductions to typed weighted-chart fixed points.

After round ``k`` the chart holds, for each item, the sum of the weights
of its derivations of height at most ``k``. Every sum and product is the
deduction's search and collector, which carry the semiring as data, so
nothing here depends on which semiring it is.

A round adds only the derivations of its own height. Write ``W_k`` for
the chart after round ``k`` and ``D_k`` for what round ``k`` added.
``D_1`` holds the axioms, the facts and the premise-free rules. A
derivation of height ``k + 1`` has a premise of height exactly ``k``;
let ``p`` be the first. The premises before ``p`` have height at most
``k - 1``, and those after it at most ``k``, so for each rule and each
``p``, reading ``W_{k-1}`` before ``p``, ``D_k`` at ``p`` and ``W_k``
after it finds every such derivation once. By distributivity their sum
is ``D_{k+1}``, and ``W_{k+1} = W_k + D_{k+1}`` is ``axioms +
rules(W_k)``, the iteration that recomputes every round. No
subtraction is used, so this holds in any semiring.

The iteration stops when a round adds nothing, or when the chart's
weights agree across a round, exactly or within the declared tolerance.
A round whose premises all combine to nothing leaves the next one no new
premise, so no later round adds anything: a certified stop. A deduction
requires a zero-sum-free semiring, so no sum of derivations is lost to
cancellation. Agreeing weights certify only in exact arithmetic, where a fixed point reached from below is the least one; in
rounded arithmetic they are a stop by a control, which the settlement
refuses or reports. No proof-height cutoff is involved; nonconvergent
systems exhaust the caller's execution budget.

The chart lists its items by the round that first added them, and those
of one round by their structural order, so a listing does not depend on
the order in which rules and premises are tried. An item enters in the
first round in which an instance whose premises all have nonzero weights
concludes it with a nonzero weight.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Literal

import didactic.api as dx

from quivers.core.algebras import BOOLEAN
from quivers.dsl._deduction_outcomes import _register_query_handler
from quivers.dsl._deduction_normal_forms import NORMAL_FORM
from quivers.dsl.compiler._deduction_positions import SPAN_SYMBOL
from quivers.dsl.deduction_interface import FACT_QUERIES, fact_list_names
from quivers.qiec.canonical import tensor_type
from quivers.qiec._deduction_witness import weighted_items_family
from quivers.qiec.declarations import ConstructorDecl, FamilyDecl, FieldDef
from quivers._values import OPAQUE_BY_IDENTITY
from quivers.qiec._models import QiecModel
from quivers.qiec.effects import ArgumentDef, EffectRef, HandlerDef, OperationDef
from quivers.qiec.foreign import (
    DeductionBooleanChart,
    DeductionQuotient,
    supports_boolean_chart,
)
from quivers.qiec.identifiers import (
    ConstructorId,
    EffectId,
    FamilyId,
    OperationId,
    StaticScopeId,
)
from quivers.qiec.kinds import NAT, IndexBinder
from quivers.qiec.module import NamedEffectInstance
from quivers.qiec.terms import (
    Case,
    CaseBranch,
    CaseMotive,
    Comprehension,
    Computation,
    ConstructorValue,
    Gather,
    Handle,
    If,
    LiteralValue,
    Local,
    Reduction,
    Return,
    TensorValue,
    Value,
    Var,
)
from quivers.qiec.types import (
    BOOL,
    INT,
    REAL,
    STRING,
    IndexLiteral,
    IndexVariable,
    TypeApplication,
    TypeExpr,
)
from quivers.qiec.names import declaration_of

if TYPE_CHECKING:
    from quivers.dsl.deduction_elaboration import _Context, _System
    from quivers.dsl.qiec_lowering import _Elaborator
    from quivers.qiec.module import NamedComputation


class ChartQuotient(QiecModel):
    """The queries a chart taken modulo structural laws performs.

    Parameters
    ----------
    canonical : tuple[NamedEffectInstance, HandlerDef, OperationDef]
        The instance, handler and operation answering an item's canonical
        member.
    members : tuple[NamedEffectInstance, HandlerDef, OperationDef]
        The instance, handler and operation answering a premise's
        instances against an item's class, one per distinct match.
    members_type : TypeApplication
        The item list a members query answers.
    empty : ConstructorDecl
        The empty item list.
    entry : ConstructorDecl
        An item followed by a list.
    """

    canonical: tuple[NamedEffectInstance, HandlerDef, OperationDef] = dx.field(
        opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    members: tuple[NamedEffectInstance, HandlerDef, OperationDef] = dx.field(
        opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    members_type: TypeApplication = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    empty: ConstructorDecl = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    entry: ConstructorDecl = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)


def declare_quotient(elaborator: _Elaborator, system: _System) -> None:
    """Declare the canonical and members queries of a system under laws.

    A system whose presentation has no structural laws declares nothing.

    Parameters
    ----------
    elaborator : _Elaborator
        The module builder and declaration registry.
    system : _System
        The deduction.
    """
    presented = system.presentation_cell[0]
    assert presented is not None
    if not presented.presentation.laws:
        return
    module = elaborator.source.module_name
    name = system.name("Members")
    identity = FamilyId.owned(module, name, "family", name)
    ids = tuple(ConstructorId.derive(identity, tag) for tag in ("nil", "cons"))
    family = FamilyDecl(
        id=identity, name=name, parameters=(), indices=(), constructors=ids
    )
    members_type = TypeApplication(constructor=family.type_constructor, arguments=())
    elaborator.families[name] = family
    elaborator.registry.register_family(family)
    constructors: list[ConstructorDecl] = []
    for tag, constructor_id, fields in zip(
        ("nil", "cons"),
        ids,
        (
            (),
            (
                FieldDef(name="item", type=system.item),
                FieldDef(name="tail", type=members_type),
            ),
        ),
        strict=True,
    ):
        constructor = ConstructorDecl(
            id=constructor_id,
            family=identity,
            name=system.name(f"members_{tag}"),
            telescope=(),
            fields=fields,
            result_indices=(),
        )
        elaborator.constructors[constructor.name] = constructor
        elaborator.registry.register_constructor(constructor)
        constructors.append(constructor)
    empty, entry = constructors
    queries: list[tuple[NamedEffectInstance, HandlerDef, OperationDef]] = []
    modes: tuple[
        tuple[Literal["canonical", "members"], tuple[ArgumentDef, ...], TypeExpr], ...
    ] = (
        ("canonical", (ArgumentDef(name="item", type=system.item),), system.item),
        (
            "members",
            (
                ArgumentDef(name="item", type=system.item),
                ArgumentDef(name="rule", type=INT),
                ArgumentDef(name="premise", type=INT),
            ),
            members_type,
        ),
    )
    for mode, arguments, result in modes:
        effect_name = system.interface(f"Structural_{mode}")
        effect_id = EffectId.owned(module, effect_name, "effect", effect_name)
        operation = OperationDef(
            id=OperationId.derive(effect_id, "operation", "query"),
            name="query",
            telescope=(),
            arguments=arguments,
            result_type=result,
        )
        adapter = DeductionQuotient(
            mode=mode,
            presentation=presented.presentation,
            item_type=system.item,
            item_constructors=system.term_labels,
            empty=empty.id,
            entry=entry.id,
            data_types=system.data_label_types,
        )
        instance, handler = _register_query_handler(
            elaborator,
            system.decl,
            EffectRef(id=effect_id, name=effect_name),
            operation,
            system.interface(f"structural_{mode}_query"),
            system.interface(f"query_structural_{mode}"),
            adapter,
        )
        queries.append((instance, handler, operation))
    canonical, members = queries
    system.quotient_cell[0] = ChartQuotient(
        canonical=canonical,
        members=members,
        members_type=members_type,
        empty=empty,
        entry=entry,
    )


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


def declare_chart(
    elaborator: _Elaborator, system: _System, *, facts_only: bool = False
) -> None:
    """Declare a recursive list of item-weight entries.

    Parameters
    ----------
    elaborator : _Elaborator
        The module builder and declaration registry.
    system : _System
        The deduction whose item and weight types label entries.
    facts_only : bool
        Declare the public weighted fact list alone.
    """
    layouts = (
        () if facts_only else (("Chart", "chart", (FieldDef(name="count", type=INT),)),)
    )
    if facts_only or names_weighted_items(elaborator, system):
        layouts += (("WeightedItems", "weighted", ()),)
    for name, prefix, count_fields in layouts:
        if name == "WeightedItems":
            # The finite witness operations read the same fact list.
            family = weighted_items_family(
                elaborator.source.module_name, system.decl.name
            )
        else:
            name = system.name(name)
            identity = FamilyId.owned(
                elaborator.source.module_name, name, "family", name
            )
            family = FamilyDecl(
                id=identity,
                name=name,
                parameters=(),
                indices=(),
                constructors=tuple(
                    ConstructorId.derive(identity, tag) for tag in ("nil", "cons")
                ),
            )
        identity, ids, name = family.id, family.constructors, family.name
        tail = TypeApplication(constructor=family.type_constructor, arguments=())
        elaborator.families[name] = family
        elaborator.registry.register_family(family)
        rows = (
            FieldDef(name="item", type=system.item),
            FieldDef(name="weight", type=system.carrier),
            *count_fields,
            FieldDef(name="tail", type=tail),
        )
        for tag, constructor_id, fields in zip(
            ("nil", "cons"), ids, ((), rows), strict=True
        ):
            constructor = ConstructorDecl(
                id=constructor_id,
                family=identity,
                name=system.name(f"{prefix}_{tag}"),
                telescope=(),
                fields=fields,
                result_indices=(),
            )
            elaborator.constructors[constructor.name] = constructor
            elaborator.registry.register_constructor(constructor)


class _Chart:
    """Term builders for a single nonlexical weighted chart.

    Parameters
    ----------
    context : _Context
        The deduction's checked term builders and registered signatures.
    """

    def __init__(self, context: _Context) -> None:
        self.c = context
        self.s = context.system
        self.type = TypeApplication(
            constructor=context.elaborator.families[
                self.s.name("Chart")
            ].type_constructor,
            arguments=(),
        )
        self.nil = context.elaborator.constructors[self.s.name("chart_nil")]
        self.cons = context.elaborator.constructors[self.s.name("chart_cons")]
        self.lexical = bool(self.s.entries)
        self.reader = "chart_lexicon" if self.lexical else "chart_axioms"
        self.inputs: tuple[str, ...] = (
            ("tokens",) if self.lexical else ("axioms", "weights")
        )
        # A query over facts reads the sentence of a lexical system; a
        # system without a lexicon takes its axioms from the facts alone.
        self.public_inputs: tuple[str, ...] = ("tokens",) if self.lexical else ()

    def listed(self, listing: str) -> Callable[..., Computation]:
        """Build the public query that settles a chart over facts and lists it.

        Parameters
        ----------
        listing : str
            ``"goals"`` or ``"items"``, the settled chart's listing.

        Returns
        -------
        Callable[..., Computation]
            The body over the public inputs and the facts. A system without
            a lexicon iterates at extent zero, with no input axioms.
        """

        def body(*arguments: Value) -> Computation:
            if self.lexical:
                return self.seeded(
                    "chart_first_with_facts", f"derive_{listing}", *arguments
                )
            none = IndexLiteral(value=0, sort=NAT)
            return self.seeded(
                "chart_first_with_facts",
                f"derive_{listing}",
                TensorValue(items=(), result_type=tensor_type(self.s.item, (none,))),
                TensorValue(items=(), result_type=tensor_type(self.s.carrier, (none,))),
                *arguments,
                statics=(none,),
            )

        return body

    def seeded(
        self,
        base: str,
        derive: str,
        *inputs: Value,
        statics: tuple[IndexLiteral, ...] | None = None,
    ) -> Computation:
        """Compute the first round and iterate from it.

        Parameters
        ----------
        base : str
            The helper that builds the first round's chart.
        derive : str
            The helper that iterates.
        *inputs : Value
            The first round's inputs.
        statics : tuple[IndexLiteral, ...] or None
            The extent the helpers are called at, or the enclosing one.

        Returns
        -------
        Computation
            The settled iteration.
        """

        def call(suffix: str, *arguments: Value) -> Computation:
            """Call a helper at the extent.

            Parameters
            ----------
            suffix : str
                The helper's name after the deduction's.
            *arguments : Value
                Its arguments.

            Returns
            -------
            Computation
                The call.
            """
            if statics is None:
                return self.call(suffix, *arguments)
            return self.c.call(self.s.name(suffix), arguments, statics=statics)

        return self.c.bind(
            "first",
            self.type,
            call(base, *inputs),
            lambda first: call(
                derive,
                self.empty(),
                Var(local=first),
                Var(local=first),
                self.integer(2),
            ),
        )

    def query(
        self,
        queried: tuple[NamedEffectInstance, HandlerDef, OperationDef],
        arguments: tuple[Value, ...],
        *path: str | int,
    ) -> Computation:
        """Handle one structural query in place.

        Parameters
        ----------
        queried : tuple[NamedEffectInstance, HandlerDef, OperationDef]
            The query's instance, handler and operation.
        arguments : tuple[Value, ...]
            The operation's arguments.
        *path : str | int
            The request's structural path.

        Returns
        -------
        Computation
            The handled request.
        """
        instance, handler, operation = queried
        return Handle(
            instance=instance.entry.instance,
            handler=handler.id,
            computation=self.c.request(
                instance,
                operation.name,
                (),
                arguments,
                operation.result_type,
                *path,
            ),
            static_arguments=(),
        )

    def add_item(
        self, chart: Value, item: Value, weight: Value, count: Value
    ) -> Computation:
        """Merge a contribution into the entry for its item's class.

        An item whose slots read terms by normal form is stored with their
        normal forms. Without structural laws the item is then its own
        class; under them the entry is kept under the class's canonical
        member.

        Parameters
        ----------
        chart : Value
            A chart.
        item : Value
            An item.
        weight : Value
            A weight of the carrier.
        count : Value
            A count of derivations.

        Returns
        -------
        Computation
            The chart with the contribution merged.
        """

        def merge(stored: Value) -> Computation:
            """Merge the contribution under the item's class.

            Parameters
            ----------
            stored : Value
                The item with its slots normalized.

            Returns
            -------
            Computation
                The chart with the contribution merged.
            """
            quotient = self.s.quotient_cell[0]
            if quotient is None:
                return self.call("chart_add", chart, stored, weight, count)
            return self.c.bind(
                "canonical",
                self.s.item,
                self.query(quotient.canonical, (stored,), "canonical"),
                lambda canonical: self.call(
                    "chart_add", chart, Var(local=canonical), weight, count
                ),
            )

        if not self.s.normal_forms:
            return merge(item)
        return self.c.bind(
            "stored",
            self.s.item,
            self.call(NORMAL_FORM, item),
            lambda stored: merge(Var(local=stored)),
        )

    def read(self, position: Value, chart: Value, *inputs: Value) -> Computation:
        """Add the axioms from a position on to a round's chart.

        Parameters
        ----------
        position : Value
            The first input not yet added.
        chart : Value
            The chart so far.
        *inputs : Value
            The axioms and their weights, or the sentence.

        Returns
        -------
        Computation
            The chart with every remaining axiom added.
        """
        if self.lexical:
            return self.lexicon(position, chart, *inputs)
        return self.axioms(position, chart, *inputs)

    def lexicon(self, position: Value, chart: Value, tokens: Value) -> Computation:
        """Add the lexical axioms of the tokens from a position on.

        Each entry whose word is the token at a position is one axiom: the
        span it yields there, with the entry's weight and the count one.

        Parameters
        ----------
        position : Value
            The first token not yet read.
        chart : Value
            The chart so far.
        tokens : Value
            The sentence.

        Returns
        -------
        Computation
            The chart with the axioms of every remaining token added.
        """
        c = self.c
        token = Gather(value=tokens, index=position, result_type=STRING)

        def add(index: int, current: Value) -> Computation:
            entry = self.s.entries[index]
            return If(
                condition=c.primitive(
                    "eq_string", token, LiteralValue(value=entry.word, type=STRING)
                ),
                then=c.entry_weight(
                    index,
                    entry,
                    lambda weight: self.add_item(
                        current,
                        c.lexical_item(index, position),
                        weight,
                        self.integer(1),
                    ),
                ),
                otherwise=Return(value=current),
            )

        read = c.bind(
            "entries",
            self.type,
            self.accumulate(0, len(self.s.entries), chart, add),
            lambda present: self.call(
                "chart_lexicon",
                c.primitive("add_int", position, self.integer(1)),
                Var(local=present),
                tokens,
            ),
        )
        return If(
            condition=c.primitive("lt_int", position, self.length()),
            then=read,
            otherwise=Return(value=chart),
        )

    def accumulate(
        self,
        start: int,
        stop: int,
        initial: Value,
        add: Callable[[int, Value], Computation],
    ) -> Computation:
        """Apply the steps in order with logarithmic nesting in the checked body."""
        if start == stop:
            return Return(value=initial)
        if stop == start + 1:
            return add(start, initial)
        middle = (start + stop) // 2
        return self.c.bind(
            "combined",
            self.type,
            self.accumulate(start, middle, initial, add),
            lambda left: self.accumulate(middle, stop, Var(local=left), add),
        )

    def covers(self, item: Value) -> Computation:
        """Whether a goal item covers the whole input.

        A span of a lexical system has to cover the sentence; any other
        item, and any item of a system without a lexicon, covers it.

        Parameters
        ----------
        item : Value
            An item the start pattern accepts.

        Returns
        -------
        Computation
            A ``Bool``.
        """
        if not self.lexical:
            return Return(value=self.boolean(True))
        c = self.c
        return c.case(
            item,
            BOOL,
            {
                SPAN_SYMBOL: lambda fields: Return(
                    value=c.primitive(
                        "and",
                        c.primitive("eq_int", Var(local=fields[0]), self.integer(0)),
                        c.primitive("eq_int", Var(local=fields[1]), self.length()),
                    )
                )
            },
            lambda: Return(value=self.boolean(True)),
            "chart",
            "goal",
            "extent",
        )

    def integer(self, value: int) -> LiteralValue:
        """Build an integer literal.

        Parameters
        ----------
        value : int
            The value.

        Returns
        -------
        LiteralValue
            The literal.
        """
        return LiteralValue(value=value, type=INT)

    def boolean(self, value: bool) -> LiteralValue:
        """Build a Boolean literal.

        Parameters
        ----------
        value : bool
            The value.

        Returns
        -------
        LiteralValue
            The literal.
        """
        return LiteralValue(value=value, type=BOOL)

    def empty(self) -> ConstructorValue:
        """Build an empty chart.

        Returns
        -------
        ConstructorValue
            The chart with no entry.
        """
        return ConstructorValue(
            constructor=self.nil.id,
            static_arguments=(),
            fields=(),
            result_type=self.type,
        )

    def node(
        self, item: Value, weight: Value, count: Value, tail: Value
    ) -> ConstructorValue:
        """Build one item-weight-count entry followed by a chart.

        Parameters
        ----------
        item : Value
            An item.
        weight : Value
            A weight of the carrier.
        count : Value
            A count of derivations.
        tail : Value
            The rest of the chart.

        Returns
        -------
        ConstructorValue
            The chart.
        """
        return ConstructorValue(
            constructor=self.cons.id,
            static_arguments=(),
            fields=(item, weight, count, tail),
            result_type=self.type,
        )

    def call(self, suffix: str, *args: Value) -> Computation:
        """Call a registered chart helper.

        Parameters
        ----------
        suffix : str
            The helper's name after the deduction's.
        *args : Value
            Its arguments.

        Returns
        -------
        Computation
            The call.
        """
        return self.c.call(self.s.name(suffix), args)

    def zero(self) -> Value:
        """Build the semiring's additive identity.

        Returns
        -------
        Value
            The zero.
        """
        return self.c.element(self.s.semiring.zero())

    def unit(self) -> Value:
        """Build the semiring's multiplicative identity.

        Returns
        -------
        Value
            The unit.
        """
        return self.c.element(self.s.semiring.unit())

    def is_zero(self, weight: Value) -> Value:
        """Whether a weight is the semiring's zero.

        Parameters
        ----------
        weight : Value
            A weight of the carrier.

        Returns
        -------
        Value
            A ``Bool``.
        """
        return self.c.same_weight(weight, self.zero())

    def times(
        self, left: Value, right: Value, then: Callable[[Value], Computation]
    ) -> Computation:
        """Multiply two semiring weights and continue with the product.

        Parameters
        ----------
        left : Value
            The left operand.
        right : Value
            The right operand.
        then : Callable[[Value], Computation]
            What to run with the result.

        Returns
        -------
        Computation
            The product, then the continuation.
        """
        return self.c.bind(
            "product",
            self.s.carrier,
            self.call("chart_times", left, right),
            lambda product: then(Var(local=product)),
        )

    def case(
        self,
        value: Value,
        result: TypeExpr,
        empty: Computation,
        node: Callable[..., Computation],
        *,
        constructors: tuple[ConstructorDecl, ConstructorDecl] | None = None,
    ) -> Case:
        """Eliminate an empty chart or an entry.

        Parameters
        ----------
        value : Value
            The chart eliminated.
        result : TypeExpr
            The type the elimination produces.
        empty : Computation
            The body for the empty chart.
        node
            The body for an entry, given its fields.
        constructors
            The list constructors when eliminating weighted items.

        Returns
        -------
        Case
            The elimination.
        """
        nil, cons = constructors or (self.nil, self.cons)
        fields = tuple(self.s.local(field.name, field.type) for field in cons.fields)
        bodies = (
            (nil, (), empty),
            (cons, fields, node(*(Var(local=f) for f in fields))),
        )
        return Case(
            scrutinee=value,
            motive=CaseMotive(indices=(), result_type=result),
            branches=tuple(
                CaseBranch(
                    constructor=con.id,
                    static_arguments=(),
                    fields=fs,
                    body=body,
                    scope=StaticScopeId.owned(
                        self.c.module,
                        declaration_of(self.c.path),
                        self.c.path,
                        "chart",
                        *(f.name for f in fields),
                        con.id,
                    ),
                )
                for con, fs, body in bodies
            ),
        )

    def build(
        self, suffix: str, names: tuple[str, ...], body: Callable[..., Computation]
    ) -> NamedComputation:
        """Check one helper against its predeclared signature.

        Parameters
        ----------
        suffix : str
            The helper's name after the deduction's.
        names : tuple[str, ...]
            The parameter names.
        body : Callable[..., Computation]
            Builds the body from the parameters.

        Returns
        -------
        NamedComputation
            The checked helper.
        """
        signature = self.c.signatures[self.s.name(suffix)]
        locals_ = tuple(
            Local(name=name, type=type_)
            for name, type_ in zip(names, self.c.inputs(signature), strict=True)
        )
        return self.c.computation(
            signature, locals_, body(*(Var(local=x) for x in locals_))
        )

    def plus(self, left: Value, right: Value) -> Computation:
        """Add two weights by the deduction's search.

        Parameters
        ----------
        left : Value
            The left operand.
        right : Value
            The right operand.

        Returns
        -------
        Computation
            The sum.
        """
        return self.c.semiring_sum((left, right))

    def product(self, left: Value, right: Value) -> Computation:
        """Multiply two weights by the deduction's collector.

        Parameters
        ----------
        left : Value
            The left operand.
        right : Value
            The right operand.

        Returns
        -------
        Computation
            The product.
        """
        return self.c.semiring_product((left, right))

    def add(
        self, chart: Value, item: Value, weight: Value, count: Value
    ) -> Computation:
        """Merge one contribution into a round's additions, kept in item order.

        Parameters
        ----------
        chart : Value
            The round's additions so far, in structural order.
        item : Value
            An item.
        weight : Value
            A weight of the carrier.
        count : Value
            A count of derivations.

        Returns
        -------
        Computation
            The additions with the contribution merged; unchanged by a zero
            weight.
        """
        c = self.c

        def node(
            head: Value, current: Value, counted: Value, tail: Value
        ) -> Computation:
            """Insert before an entry, merge into it, or go past it.

            Parameters
            ----------
            head : Value
                The entry's item.
            current : Value
                The entry's weight.
            counted : Value
                The entry's count.
            tail : Value
                The rest of the additions.

            Returns
            -------
            Computation
                The additions with the contribution merged.
            """

            def placed(order: Local) -> Computation:
                """Continue by how the item compares with the entry's.

                Parameters
                ----------
                order : Local
                    The comparison's result.

                Returns
                -------
                Computation
                    The additions with the contribution merged.
                """
                return If(
                    condition=c.primitive("eq_int", Var(local=order), self.integer(0)),
                    then=self.merged(head, current, weight, counted, count, tail),
                    otherwise=If(
                        condition=c.primitive(
                            "lt_int", Var(local=order), self.integer(0)
                        ),
                        then=Return(value=self.node(item, weight, count, chart)),
                        otherwise=c.bind(
                            "rest",
                            self.type,
                            self.call("chart_add", tail, item, weight, count),
                            lambda rest: Return(
                                value=self.node(head, current, counted, Var(local=rest))
                            ),
                        ),
                    ),
                )

            return c.bind("order", INT, self.call("order", item, head), placed)

        return If(
            condition=self.is_zero(weight),
            then=Return(value=chart),
            otherwise=self.case(
                chart,
                self.type,
                Return(value=self.node(item, weight, count, self.empty())),
                node,
            ),
        )

    def merged(
        self,
        item: Value,
        weight: Value,
        added: Value,
        count: Value,
        counted: Value,
        tail: Value,
    ) -> Computation:
        """Rebuild an entry with a contribution added to it.

        Parameters
        ----------
        item : Value
            The entry's item.
        weight : Value
            The entry's weight.
        added : Value
            The contribution's weight.
        count : Value
            The entry's count.
        counted : Value
            The contribution's count.
        tail : Value
            The rest of the chart.

        Returns
        -------
        Computation
            The chart from this entry on.
        """
        return self.c.bind(
            "sum",
            self.s.carrier,
            self.call("chart_plus", weight, added),
            lambda total: Return(
                value=self.node(
                    item,
                    Var(local=total),
                    self.c.primitive("add_int", count, counted),
                    tail,
                )
            ),
        )

    def join(
        self, chart: Value, item: Value, weight: Value, count: Value
    ) -> Computation:
        """Merge one entry of a round's additions into the chart.

        Parameters
        ----------
        chart : Value
            The chart, in the order its items entered.
        item : Value
            An item.
        weight : Value
            Its weight in the additions.
        count : Value
            Its count in the additions.

        Returns
        -------
        Computation
            The chart with the entry merged, at its end when the item is new.
        """
        c = self.c

        def node(
            head: Value, current: Value, counted: Value, tail: Value
        ) -> Computation:
            """Merge into an entry or go past it.

            Parameters
            ----------
            head : Value
                The entry's item.
            current : Value
                The entry's weight.
            counted : Value
                The entry's count.
            tail : Value
                The rest of the chart.

            Returns
            -------
            Computation
                The chart from this entry on.
            """
            return c.bind(
                "same",
                BOOL,
                self.call("eq", head, item),
                lambda same: If(
                    condition=Var(local=same),
                    then=self.merged(head, current, weight, counted, count, tail),
                    otherwise=c.bind(
                        "rest",
                        self.type,
                        self.call("chart_join", tail, item, weight, count),
                        lambda rest: Return(
                            value=self.node(head, current, counted, Var(local=rest))
                        ),
                    ),
                ),
            )

        return self.case(
            chart,
            self.type,
            Return(value=self.node(item, weight, count, self.empty())),
            node,
        )

    def extend(self, chart: Value, added: Value) -> Computation:
        """Merge a round's additions into the chart, in their order.

        Parameters
        ----------
        chart : Value
            The chart of the previous rounds.
        added : Value
            The round's additions.

        Returns
        -------
        Computation
            The chart after the round.
        """
        return self.case(
            added,
            self.type,
            Return(value=chart),
            lambda item, weight, count, tail: self.c.bind(
                "joined",
                self.type,
                self.call("chart_join", chart, item, weight, count),
                lambda joined: self.call("chart_extend", Var(local=joined), tail),
            ),
        )

    def equal(self, left: Value, right: Value) -> Computation:
        """Whether two charts have one support and every weight agrees.

        Parameters
        ----------
        left : Value
            The left operand.
        right : Value
            The right operand.

        Returns
        -------
        Computation
            A ``Bool``; weights agree exactly or within the declared
            tolerance.
        """

        def node(item: Value, weight: Value, _count: Value, tail: Value) -> Computation:
            """Compare one entry with the right chart's.

            Parameters
            ----------
            item : Value
                The left entry's item.
            weight : Value
                Its weight.
            _count : Value
                Its count, unused.
            tail : Value
                The rest of the left chart.

            Returns
            -------
            Computation
                A ``Bool``.
            """
            return self.case(
                right,
                BOOL,
                Return(value=self.boolean(False)),
                lambda other, value, _counted, rest: self.c.bind(
                    "same",
                    BOOL,
                    self.call("eq", item, other),
                    lambda same_item: If(
                        condition=self.c.primitive(
                            "and",
                            Var(local=same_item),
                            self.c.within_tolerance(weight, value),
                        ),
                        then=self.call("chart_equal", tail, rest),
                        otherwise=Return(value=self.boolean(False)),
                    ),
                ),
            )

        return self.case(
            left,
            BOOL,
            self.case(
                right,
                BOOL,
                Return(value=self.boolean(True)),
                lambda item, weight, count, tail: Return(value=self.boolean(False)),
            ),
            node,
        )

    def residual(self, left: Value, right: Value) -> Computation:
        """The largest distance of two weights of one item in two charts.

        Parameters
        ----------
        left : Value
            The left operand.
        right : Value
            The right operand.

        Returns
        -------
        Computation
            A ``Real``.
        """
        c = self.c
        return self.case(
            left,
            REAL,
            Return(value=LiteralValue(value=0.0, type=REAL)),
            lambda item, weight, count, tail: self.case(
                right,
                REAL,
                Return(value=LiteralValue(value=0.0, type=REAL)),
                lambda other, value, counted, rest: c.bind(
                    "rest",
                    REAL,
                    self.call("chart_residual", tail, rest),
                    lambda farthest: Return(
                        value=c.primitive(
                            "max_real", c.residual(weight, value), Var(local=farthest)
                        )
                    ),
                ),
            ),
        )

    def goal(self, chart: Value) -> Computation:
        """Sum the weights of the items the start pattern accepts that cover the input.

        Parameters
        ----------
        chart : Value
            A chart.

        Returns
        -------
        Computation
            The goal's weight.
        """
        return self.case(
            chart,
            self.s.carrier,
            Return(value=self.zero()),
            lambda item, weight, count, tail: self.c.bind(
                "rest",
                self.s.carrier,
                self.call("chart_goal", tail),
                lambda rest: self.c.bind(
                    "accept",
                    BOOL,
                    self.call("goal", item),
                    lambda accept: self.c.bind(
                        "covers",
                        BOOL,
                        self.covers(item),
                        lambda covers: If(
                            condition=self.c.primitive(
                                "and", Var(local=accept), Var(local=covers)
                            ),
                            then=self.call("chart_plus", weight, Var(local=rest)),
                            otherwise=Return(value=Var(local=rest)),
                        ),
                    ),
                ),
            ),
        )

    def weighted_layout(
        self,
    ) -> tuple[TypeApplication, ConstructorDecl, ConstructorDecl]:
        """Return the lexical query's weighted-item type and constructors."""
        elaborator = self.c.elaborator
        family = elaborator.families[self.s.name("WeightedItems")]
        return (
            TypeApplication(constructor=family.type_constructor, arguments=()),
            elaborator.constructors[self.s.name("weighted_nil")],
            elaborator.constructors[self.s.name("weighted_cons")],
        )

    def weighted_items(self, chart: Value) -> Computation:
        """Return every item of a chart with a nonzero weight, with that weight.

        Parameters
        ----------
        chart : Value
            A chart.

        Returns
        -------
        Computation
            The items in the chart's order, as ``WeightedItems``.
        """
        rows, nil, cons = self.weighted_layout()
        c = self.c

        def row(item: Value, weight: Value, _count: Value, tail: Value) -> Computation:
            return c.bind(
                "items",
                rows,
                self.call("chart_weighted_items", tail),
                lambda rest: If(
                    condition=c.primitive("not", self.is_zero(weight)),
                    then=Return(
                        value=ConstructorValue(
                            constructor=cons.id,
                            static_arguments=(),
                            fields=(item, weight, Var(local=rest)),
                            result_type=rows,
                        )
                    ),
                    otherwise=Return(value=Var(local=rest)),
                ),
            )

        return self.case(
            chart,
            rows,
            Return(
                value=ConstructorValue(
                    constructor=nil.id, static_arguments=(), fields=(), result_type=rows
                )
            ),
            row,
        )

    def weighted_goals(self, chart: Value) -> Computation:
        """Return the supported goal items with their aggregate weights."""
        rows, nil, cons = self.weighted_layout()
        c = self.c

        def row(item: Value, weight: Value, _count: Value, tail: Value) -> Computation:
            return c.bind(
                "goals",
                rows,
                self.call("chart_weighted_goals", tail),
                lambda rest: c.bind(
                    "accept",
                    BOOL,
                    self.call("goal", item),
                    lambda accept: c.bind(
                        "covers",
                        BOOL,
                        self.covers(item),
                        lambda covers: If(
                            condition=c.primitive(
                                "and",
                                Var(local=accept),
                                c.primitive(
                                    "and",
                                    Var(local=covers),
                                    c.primitive("not", self.is_zero(weight)),
                                ),
                            ),
                            then=Return(
                                value=ConstructorValue(
                                    constructor=cons.id,
                                    static_arguments=(),
                                    fields=(item, weight, Var(local=rest)),
                                    result_type=rows,
                                )
                            ),
                            otherwise=Return(value=Var(local=rest)),
                        ),
                    ),
                ),
            )

        return self.case(
            chart,
            rows,
            Return(
                value=ConstructorValue(
                    constructor=nil.id, static_arguments=(), fields=(), result_type=rows
                )
            ),
            row,
        )

    def with_facts(self, chart: Value, facts: Value) -> Computation:
        """Add each weighted fact as one occurrence, preserving duplicates."""
        _, nil, cons = self.weighted_layout()
        return self.case(
            facts,
            self.type,
            Return(value=chart),
            lambda item, weight, tail: self.c.bind(
                "added",
                self.type,
                self.add_item(chart, item, weight, self.integer(1)),
                lambda added: self.call("chart_with_facts", Var(local=added), tail),
            ),
            constructors=(nil, cons),
        )

    def axioms(
        self, position: Value, chart: Value, axioms: Value, weights: Value
    ) -> Computation:
        """Accumulate each input axiom exactly once per round, as one derivation.

        Parameters
        ----------
        position : Value
            The index of the next axiom.
        chart : Value
            A chart.
        axioms : Value
            The input axioms.
        weights : Value
            Their weights.

        Returns
        -------
        Computation
            The chart with the remaining axioms added.
        """
        length = self.length()
        return If(
            condition=self.c.primitive("lt_int", position, length),
            then=self.c.bind(
                "next",
                self.type,
                self.add_item(
                    chart,
                    Gather(value=axioms, index=position, result_type=self.s.item),
                    Gather(value=weights, index=position, result_type=self.s.carrier),
                    self.integer(1),
                ),
                lambda next_: self.call(
                    "chart_axioms",
                    self.c.primitive("add_int", position, self.integer(1)),
                    Var(local=next_),
                    axioms,
                    weights,
                ),
            ),
            otherwise=Return(value=chart),
        )

    def length(self) -> Value:
        """Reify the input tensor extent as a scalar integer.

        Returns
        -------
        Value
            The number of axioms, an ``Int``.
        """
        return Reduction(
            operator="sum",
            value=Comprehension(
                binder=self.s.local("k", INT),
                extent=self.c.extent,
                body=self.integer(1),
                result_type=tensor_type(INT, (self.c.extent,)),
            ),
            result_type=INT,
        )

    def premise(
        self,
        index: int,
        position: int,
        charts: tuple[Value, Value, Value, Value],
        accumulated: Value,
        product: Value,
        count: Value,
        premises: tuple[Value, ...],
        then: Callable[[Value], Computation],
    ) -> Computation:
        """Go on to a rule's next premise, or to its conclusion.

        Parameters
        ----------
        index : int
            The rule's index.
        position : int
            The next premise, or the number of premises at the conclusion.
        charts : tuple[Value, Value, Value, Value]
            The charts before and after the last round, what it added, and
            the pivot.
        accumulated : Value
            The round's additions so far.
        product : Value
            The product of the chosen premises' weights.
        count : Value
            The product of their counts.
        premises : tuple[Value, ...]
            The chosen premise items.
        then : Callable[[Value], Computation]
            What to run with the additions.

        Returns
        -------
        Computation
            The additions with every instance extending the prefix, then the
            continuation.
        """
        c, (older, current, added, pivot) = self.c, charts

        def tried(cursor: Value) -> Computation:
            """Try the entries of one chart at the premise.

            Parameters
            ----------
            cursor : Value
                The chart.

            Returns
            -------
            Computation
                The updated additions, then the continuation.
            """
            return c.bind(
                "next",
                self.type,
                self.call(
                    f"chart_rule{index}_{position}",
                    *charts,
                    cursor,
                    accumulated,
                    product,
                    count,
                    *premises,
                ),
                lambda next_: then(Var(local=next_)),
            )

        if position == len(self.s.rules[index].premises):
            return tried(self.empty())
        return c.bind(
            "entries",
            self.type,
            If(
                condition=c.primitive("eq_int", pivot, self.integer(position)),
                then=Return(value=added),
                otherwise=If(
                    condition=c.primitive("gt_int", pivot, self.integer(position)),
                    then=Return(value=older),
                    otherwise=Return(value=current),
                ),
            ),
            lambda cursor: tried(Var(local=cursor)),
        )

    def rule(
        self,
        index: int,
        position: int,
        older: Value,
        current: Value,
        added: Value,
        pivot: Value,
        cursor: Value,
        accumulated: Value,
        product: Value,
        count: Value,
        *premises: Value,
    ) -> Computation:
        """Add the instances of a rule whose first premise of the last height is ``pivot``.

        A premise before the pivot is read from ``older``, the pivot from
        ``added``, and a premise after it from ``current``.
        ``product`` is the product of the chosen premises' weights and
        ``count`` the product of their counts, the number of derivations
        of the premise tuple. Match each candidate against the prefix
        before exploring another premise, so failed joins do not multiply
        the number of combinations tried.

        Parameters
        ----------
        index : int
            The rule's index.
        position : int
            The premise being chosen.
        older : Value
            The chart before the last round.
        current : Value
            The chart after it.
        added : Value
            What the last round added.
        pivot : Value
            The first premise read from the last round's additions.
        cursor : Value
            The entries still to try at this premise.
        accumulated : Value
            The round's additions so far.
        product : Value
            The product of the chosen premises' weights.
        count : Value
            A count of derivations.
        *premises : Value
            The chosen premise items.

        Returns
        -------
        Computation
            The round's chart with the rule's contributions added.
        """
        c, rule = self.c, self.s.rules[index]

        def choose(bindings: dict[str, Local]) -> Computation:
            def candidate(
                item: Value, weight: Value, counted: Value, tail: Value
            ) -> Computation:
                def advance(updated: Value) -> Computation:
                    return self.call(
                        f"chart_rule{index}_{position}",
                        older,
                        current,
                        added,
                        pivot,
                        tail,
                        updated,
                        product,
                        count,
                        *premises,
                    )

                def matched_candidate(_: dict[str, Local]) -> Computation:
                    return self.times(
                        product,
                        weight,
                        lambda extended: self.premise(
                            index,
                            position + 1,
                            (older, current, added, pivot),
                            accumulated,
                            extended,
                            c.primitive("mul_int", count, counted),
                            (*premises, item),
                            advance,
                        ),
                    )

                quotient = self.s.quotient_cell[0]
                if quotient is not None:
                    # Each member is the premise's instance at one distinct
                    # match against the candidate's class.
                    explored = c.bind(
                        "members",
                        quotient.members_type,
                        self.query(
                            quotient.members,
                            (item, self.integer(index), self.integer(position)),
                            "members",
                            index,
                            position,
                        ),
                        lambda members: c.bind(
                            "matched",
                            self.type,
                            self.call(
                                f"chart_members{index}_{position}",
                                older,
                                current,
                                added,
                                pivot,
                                Var(local=members),
                                accumulated,
                                product,
                                count,
                                weight,
                                counted,
                                *premises,
                            ),
                            lambda updated: advance(Var(local=updated)),
                        ),
                    )
                    return If(
                        condition=self.is_zero(weight),
                        then=advance(accumulated),
                        otherwise=explored,
                    )
                return If(
                    condition=self.is_zero(weight),
                    then=advance(accumulated),
                    otherwise=c.bind(
                        "candidate",
                        self.s.item,
                        Return(value=item),
                        lambda local: c.match(
                            local,
                            rule.premises[position],
                            bindings,
                            self.type,
                            matched_candidate,
                            "chart",
                            index,
                            position,
                            "candidate",
                            failed=lambda: advance(accumulated),
                        ),
                    ),
                )

            return self.case(cursor, self.type, Return(value=accumulated), candidate)

        def matched(bindings: dict[str, Local]) -> Computation:
            """Add the conclusion of a matched premise tuple.

            Parameters
            ----------
            bindings : dict[str, Local]
                The pattern variables bound so far.

            Returns
            -------
            Computation
                The chart with the conclusion added.
            """
            return c.viewed(
                rule,
                bindings,
                self.type,
                lambda: Return(value=accumulated),
                lambda extended: c.computed(
                    rule.conclusion,
                    extended,
                    concluded,
                ),
                "chart",
                index,
            )

        def concluded(bindings: dict[str, Local]) -> Computation:
            """Add the conclusion once its instantiations are computed.

            Parameters
            ----------
            bindings : dict[str, Local]
                The pattern variables and the conclusion's instantiations.

            Returns
            -------
            Computation
                The chart with the conclusion added.
            """
            conclusion = c.instantiate(rule.conclusion, bindings)

            def weighted(weight: Value) -> Computation:
                """Add the conclusion at a rule weight.

                Parameters
                ----------
                weight : Value
                    A weight of the carrier.

                Returns
                -------
                Computation
                    The chart with the conclusion added.
                """
                return self.times(
                    product,
                    weight,
                    lambda total: self.add_item(accumulated, conclusion, total, count),
                )

            result = c.guard_application(
                rule,
                bindings,
                c.application_weight(index, rule, bindings, weighted),
                lambda: Return(value=accumulated),
            )
            bound = self.s.depth_cell[0]
            if bound is None:
                return result
            return c.bind(
                "depth",
                INT,
                self.call("depth", conclusion),
                lambda depth: If(
                    condition=c.primitive(
                        "le_int", Var(local=depth), self.integer(bound)
                    ),
                    then=result,
                    otherwise=Return(value=accumulated),
                ),
            )

        def match(position_: int, bindings: dict[str, Local]) -> Computation:
            """Match the premises from left to right.

            Parameters
            ----------
            position_ : int
                The next premise.
            bindings : dict[str, Local]
                The pattern variables bound so far.

            Returns
            -------
            Computation
                The matches, innermost the conclusion.
            """
            if position_ == len(premises):
                return (
                    matched(bindings)
                    if position == len(rule.premises)
                    else choose(bindings)
                )
            return c.bind(
                "premise",
                self.s.item,
                Return(value=premises[position_]),
                lambda local: c.match(
                    local,
                    rule.premises[position_],
                    bindings,
                    self.type,
                    lambda extended: match(position_ + 1, extended),
                    "chart",
                    index,
                    position_,
                    failed=lambda: Return(value=accumulated),
                ),
            )

        return match(0, {})

    def members(
        self,
        index: int,
        position: int,
        older: Value,
        current: Value,
        added: Value,
        pivot: Value,
        members: Value,
        accumulated: Value,
        product: Value,
        count: Value,
        weight: Value,
        counted: Value,
        *premises: Value,
    ) -> Computation:
        """Extend a premise prefix by each member of one candidate's class.

        Each member is an instance of the premise at one distinct match,
        so a candidate contributes once per match, joined with the prefix
        through the variables they share.

        Parameters
        ----------
        index : int
            The rule's index.
        position : int
            The premise being chosen.
        older : Value
            The chart before the last round.
        current : Value
            The chart after it.
        added : Value
            What the last round added.
        pivot : Value
            The first premise read from the last round's additions.
        members : Value
            The members still to try.
        accumulated : Value
            The round's additions so far.
        product : Value
            The product of the chosen premises' weights.
        count : Value
            A count of derivations.
        weight : Value
            The candidate's weight.
        counted : Value
            The candidate's count.
        *premises : Value
            The chosen premise items.

        Returns
        -------
        Computation
            The round's chart with the contributions of every member.
        """
        c, rule = self.c, self.s.rules[index]
        quotient = self.s.quotient_cell[0]
        assert quotient is not None
        fields = tuple(
            self.s.local(field.name, field.type) for field in quotient.entry.fields
        )

        def rest(updated: Value, tail: Value) -> Computation:
            return self.call(
                f"chart_members{index}_{position}",
                older,
                current,
                added,
                pivot,
                tail,
                updated,
                product,
                count,
                weight,
                counted,
                *premises,
            )

        def matched(member: Value, tail: Value) -> Callable[..., Computation]:
            def extend(_: dict[str, Local]) -> Computation:
                return self.times(
                    product,
                    weight,
                    lambda extended: self.premise(
                        index,
                        position + 1,
                        (older, current, added, pivot),
                        accumulated,
                        extended,
                        c.primitive("mul_int", count, counted),
                        (*premises, member),
                        lambda updated: rest(updated, tail),
                    ),
                )

            return extend

        def prefix(
            position_: int,
            bindings: dict[str, Local],
            member: Value,
            tail: Value,
        ) -> Computation:
            if position_ == len(premises):
                return c.bind(
                    "member",
                    self.s.item,
                    Return(value=member),
                    lambda local: c.match(
                        local,
                        rule.premises[position],
                        bindings,
                        self.type,
                        matched(member, tail),
                        "chart",
                        index,
                        position,
                        "member",
                        failed=lambda: rest(accumulated, tail),
                    ),
                )
            return c.bind(
                "premise",
                self.s.item,
                Return(value=premises[position_]),
                lambda local: c.match(
                    local,
                    rule.premises[position_],
                    bindings,
                    self.type,
                    lambda extended: prefix(position_ + 1, extended, member, tail),
                    "chart",
                    index,
                    position_,
                    "member-prefix",
                    failed=lambda: rest(accumulated, tail),
                ),
            )

        member_field, tail_field = fields
        return Case(
            scrutinee=members,
            motive=CaseMotive(indices=(), result_type=self.type),
            branches=(
                CaseBranch(
                    constructor=quotient.empty.id,
                    static_arguments=(),
                    fields=(),
                    body=Return(value=accumulated),
                    scope=StaticScopeId.owned(
                        c.module,
                        declaration_of(c.path),
                        c.path,
                        "members",
                        quotient.empty.id,
                    ),
                ),
                CaseBranch(
                    constructor=quotient.entry.id,
                    static_arguments=(),
                    fields=fields,
                    body=prefix(0, {}, Var(local=member_field), Var(local=tail_field)),
                    scope=StaticScopeId.owned(
                        c.module,
                        declaration_of(c.path),
                        c.path,
                        "members",
                        *(f.name for f in fields),
                        quotient.entry.id,
                    ),
                ),
            ),
        )

    def base(self, *inputs: Value, facts: Value | None = None) -> Computation:
        """Compute the first round: the axioms, the facts and the premise-free rules.

        Parameters
        ----------
        *inputs : Value
            The axioms and their weights, or the sentence.
        facts : Value or None
            The weighted facts, each one occurrence.

        Returns
        -------
        Computation
            The first round's chart.
        """
        ground = [index for index, rule in enumerate(self.s.rules) if not rule.premises]

        def add_rule(position: int, accumulated: Value) -> Computation:
            """Add one premise-free rule's conclusion.

            Parameters
            ----------
            position : int
                The rule's position among the premise-free ones.
            accumulated : Value
                The chart so far.

            Returns
            -------
            Computation
                The chart with the conclusion added.
            """
            none = self.empty()
            return self.call(
                f"chart_rule{ground[position]}_0",
                none,
                none,
                none,
                self.integer(0),
                none,
                accumulated,
                self.unit(),
                self.integer(1),
            )

        def concluded(chart: Local) -> Computation:
            """Add every premise-free rule's conclusion.

            Parameters
            ----------
            chart : Local
                The chart so far.

            Returns
            -------
            Computation
                The first round's chart.
            """
            return self.accumulate(0, len(ground), Var(local=chart), add_rule)

        def seeded(chart: Local) -> Computation:
            """Add the facts, then the premise-free rules.

            Parameters
            ----------
            chart : Local
                The chart of the axioms.

            Returns
            -------
            Computation
                The first round's chart.
            """
            if facts is None:
                return concluded(chart)
            return self.c.bind(
                "seeded",
                self.type,
                self.call("chart_with_facts", Var(local=chart), facts),
                concluded,
            )

        return self.c.bind(
            "axioms",
            self.type,
            self.call(self.reader, self.integer(0), self.empty(), *inputs),
            seeded,
        )

    def step(self, older: Value, current: Value, added: Value) -> Computation:
        """Compute what a round adds: the derivations one higher than the last round's.

        Parameters
        ----------
        older : Value
            The chart before the last round.
        current : Value
            The chart after it.
        added : Value
            What the last round added.

        Returns
        -------
        Computation
            The round's additions, in structural order.
        """
        pivots = [
            (index, pivot)
            for index, rule in enumerate(self.s.rules)
            for pivot in range(len(rule.premises))
        ]

        def add_rule(position: int, accumulated: Value) -> Computation:
            """Add one rule's instances at one pivot.

            Parameters
            ----------
            position : int
                The position of the rule and its pivot.
            accumulated : Value
                The additions so far.

            Returns
            -------
            Computation
                The additions with the instances' conclusions.
            """
            index, pivot = pivots[position]
            return self.call(
                f"chart_rule{index}_0",
                older,
                current,
                added,
                self.integer(pivot),
                older if pivot else added,
                accumulated,
                self.unit(),
                self.integer(1),
            )

        return self.accumulate(0, len(pivots), self.empty(), add_rule)

    def derive(
        self,
        older: Value,
        current: Value,
        added: Value,
        round_: Value,
        *,
        listing: str | None = None,
    ) -> Computation:
        """Iterate until a round adds nothing or two charts agree, and stop.

        A round that adds nothing stops the iteration with a certificate.
        Agreeing weights stop it in exact arithmetic, where they certify;
        in rounded arithmetic they stop it only once a cycle is shown: what
        round ``k`` adds has height ``k``, and the items on its longest
        path are ``k`` distinct items of the chart when no item derives
        itself, so an addition after more rounds than the chart has items
        shows a cycle, under which rounds never stop adding. Before that
        the iteration goes on, so an acyclic system always settles.

        Parameters
        ----------
        older : Value
            The chart before the last round.
        current : Value
            The chart after it.
        added : Value
            What the last round added.
        round_ : Value
            The number of the round about to be computed, from two.
        listing : str or None
            For a query over facts, which items the settled chart lists:
            ``"goals"``, the goal items covering the input, or ``"items"``,
            every item with a nonzero weight. Otherwise the iteration
            settles the goal's weight.

        Returns
        -------
        Computation
            The stop at the goal's weight, or the settled list.
        """
        c = self.c
        suffix = "derive" if listing is None else f"derive_{listing}"

        def judged(chart: Value, agree: Value, settled: Value) -> Computation:
            """Stop at a chart.

            Parameters
            ----------
            chart : Value
                The chart after the round.
            agree : Value
                Whether the round changed no weight.
            settled : Value
                Whether the round added nothing.

            Returns
            -------
            Computation
                The stop, or the settled list.
            """
            certified = c.certified(agree, settled)
            if listing is not None:
                handlers = self.s.handlers_cell[0]
                assert handlers is not None
                return c.bind(
                    "residual",
                    REAL,
                    self.call("chart_residual", current, chart),
                    lambda residual: c.bind(
                        "certified",
                        self.s.carrier,
                        c.settled(
                            c.stop(self.zero(), certified, Var(local=residual)),
                            handlers,
                        ),
                        lambda _: self.call(f"chart_weighted_{listing}", chart),
                    ),
                )
            return c.bind(
                "goal",
                self.s.carrier,
                self.call("chart_goal", chart),
                lambda goal: c.bind(
                    "residual",
                    REAL,
                    self.call("chart_residual", current, chart),
                    lambda residual: c.stop(
                        Var(local=goal), certified, Var(local=residual)
                    ),
                ),
            )

        def stops(chart: Value, agree: Value) -> Computation:
            """Whether agreeing weights stop the iteration.

            Parameters
            ----------
            chart : Value
                The chart after the round.
            agree : Value
                Whether the round changed no weight.

            Returns
            -------
            Computation
                A ``Bool``.
            """
            if self.s.semiring.exact:
                return Return(value=agree)
            return c.bind(
                "size",
                INT,
                self.call("chart_size", chart),
                lambda size: Return(
                    value=c.primitive(
                        "and",
                        agree,
                        c.primitive("gt_int", round_, Var(local=size)),
                    )
                ),
            )

        def went_on(more: Value) -> Computation:
            """Merge a round's additions, and stop or go on.

            Parameters
            ----------
            more : Value
                The additions, not empty.

            Returns
            -------
            Computation
                The stop, or the next round.
            """
            return c.bind(
                "chart",
                self.type,
                self.call("chart_extend", current, more),
                lambda chart: c.bind(
                    "agree",
                    BOOL,
                    self.call("chart_equal", current, Var(local=chart)),
                    lambda agree: c.bind(
                        "stop",
                        BOOL,
                        stops(Var(local=chart), Var(local=agree)),
                        lambda stop: If(
                            condition=Var(local=stop),
                            then=judged(
                                Var(local=chart), Var(local=agree), self.boolean(False)
                            ),
                            otherwise=self.call(
                                suffix,
                                current,
                                Var(local=chart),
                                more,
                                c.primitive("add_int", round_, self.integer(1)),
                            ),
                        ),
                    ),
                ),
            )

        return c.bind(
            "more",
            self.type,
            self.call("chart_step", older, current, added),
            lambda more: self.case(
                Var(local=more),
                self.s.carrier if listing is None else self.weighted_layout()[0],
                judged(current, self.boolean(True), self.boolean(True)),
                lambda _item, _weight, _count, _tail: went_on(Var(local=more)),
            ),
        )

    def size(self, chart: Value) -> Computation:
        """The number of items of a chart.

        Parameters
        ----------
        chart : Value
            A chart.

        Returns
        -------
        Computation
            An ``Int``.
        """
        return self.case(
            chart,
            INT,
            Return(value=self.integer(0)),
            lambda item, weight, count, tail: self.c.bind(
                "rest",
                INT,
                self.call("chart_size", tail),
                lambda rest: Return(
                    value=self.c.primitive("add_int", Var(local=rest), self.integer(1))
                ),
            ),
        )

    def entry(self, *inputs: Value) -> Computation:
        """Settle the goal weight of the iterated chart.

        Parameters
        ----------
        *inputs : Value
            The axioms and their weights, or the sentence.

        Returns
        -------
        Computation
            The settled iteration.
        """
        handlers = self.s.handlers_cell[0]
        assert handlers is not None
        return self.c.settled(self.seeded("chart_first", "derive", *inputs), handlers)


def _indexed_goals(context: _Context) -> Callable[[Value, Value], Computation] | None:
    """Build the indexed adapter only for ordinary Boolean rule presentations."""
    system = context.system
    presented = system.presentation_cell[0]
    if (
        not system.entries
        or system.semiring.algebra != BOOLEAN.subject
        or system.normalized_cell[0]
        or presented is None
        or not supports_boolean_chart(presented.presentation)
        # The presentation represents embedded numerals, including binder
        # levels, as symbols. The ordinary chart matches their Int values.
        or any(form.kind == "numeral" for form in presented.forms.values())
        or any(
            option.key == "guard"
            for rule in system.rules
            for option in rule.presented.source.options
        )
    ):
        return None
    elaborator = context.elaborator
    output, nil, cons = _Chart(context).weighted_layout()
    words = tuple(entry.word for entry in system.entries)
    terms = tuple(
        context.ground(term)
        for entry in system.entries
        for term in (
            (entry.category, entry.form)
            if system.uses_forms_cell[0] and entry.form is not None
            else (entry.category,)
        )
    )
    term_type = tensor_type(system.item, (IndexLiteral(value=len(terms), sort=NAT),))
    effect_name = system.interface("BooleanChart")
    effect_id = EffectId.owned(
        elaborator.source.module_name, effect_name, "effect", effect_name
    )
    operation = OperationDef(
        id=OperationId.derive(effect_id, "operation", "query"),
        name="query",
        telescope=(IndexBinder(name="n", sort=NAT),),
        arguments=(
            ArgumentDef(
                name="tokens",
                type=tensor_type(STRING, (IndexVariable(name="n", sort=NAT),)),
            ),
            ArgumentDef(name="facts", type=output),
            ArgumentDef(name="lexicon", type=term_type),
        ),
        result_type=output,
    )
    adapter = DeductionBooleanChart(
        presentation=presented.presentation,
        words=words,
        start=system.start,
        depth=system.depth_cell[0],
        item_type=system.item,
        item_constructors=tuple(
            (label, declaration.id)
            for label, declaration in system.constructors.items()
        ),
        empty=nil.id,
        entry=cons.id,
    )
    instance, handler = _register_query_handler(
        elaborator,
        system.decl,
        EffectRef(id=effect_id, name=effect_name),
        operation,
        system.interface("boolean_chart_query"),
        system.interface("query_boolean_chart"),
        adapter,
    )
    elaborator.registry.register_handler(handler)

    def query(tokens: Value, facts: Value) -> Computation:
        return Handle(
            instance=instance.entry.instance,
            handler=handler.id,
            computation=context.request(
                instance,
                operation.name,
                (context.extent,),
                (tokens, facts, TensorValue(items=terms, result_type=term_type)),
                output,
                "goals",
            ),
            static_arguments=(),
        )

    return query


def elaborate_chart(context: _Context) -> list[NamedComputation]:
    """Build and check the chart helpers, fixed point, and public entry.

    Parameters
    ----------
    context : _Context
        The deduction's term builders.

    Returns
    -------
    list[NamedComputation]
        Checked computations using only ordinary kernel terms.
    """
    chart = _Chart(context)
    result = [
        chart.build("chart_plus", ("left", "right"), chart.plus),
        chart.build("chart_times", ("left", "right"), chart.product),
        chart.build("chart_add", ("chart", "item", "weight", "count"), chart.add),
        chart.build("chart_join", ("chart", "item", "weight", "count"), chart.join),
        chart.build("chart_extend", ("chart", "added"), chart.extend),
        chart.build("chart_equal", ("left", "right"), chart.equal),
        chart.build("chart_residual", ("left", "right"), chart.residual),
        chart.build("chart_size", ("chart",), chart.size),
        chart.build("chart_goal", ("chart",), chart.goal),
        chart.build(chart.reader, ("position", "chart", *chart.inputs), chart.read),
        chart.build("chart_first", chart.inputs, chart.base),
        chart.build("chart_step", ("older", "current", "added"), chart.step),
        chart.build("derive", ("older", "current", "added", "round"), chart.derive),
        chart.build("run", chart.inputs, chart.entry),
    ]
    if context.table is not None:
        # The weighted variant elaborates again what reads production
        # weights: the rounds, the iteration and the entry, and the
        # lexicon's axioms.
        result = result[-5:] if chart.lexical else result[-4:]
    elif listings := fact_listings(context.elaborator, context.system):
        listers = {"goals": chart.weighted_goals, "items": chart.weighted_items}
        result.extend(
            (
                chart.build("chart_with_facts", ("chart", "facts"), chart.with_facts),
                *(
                    chart.build(
                        f"chart_weighted_{listing}", ("chart",), listers[listing]
                    )
                    for listing in listings
                ),
                chart.build(
                    "chart_first_with_facts",
                    (*chart.inputs, "facts"),
                    lambda *given: chart.base(*given[:-1], facts=given[-1]),
                ),
                *(
                    chart.build(
                        f"derive_{listing}",
                        ("older", "current", "added", "round"),
                        lambda *given, listing=listing: chart.derive(
                            *given, listing=listing
                        ),
                    )
                    for listing in listings
                ),
                *(
                    chart.build(
                        query,
                        (*chart.public_inputs, "facts"),
                        (query == "goals" and _indexed_goals(context))
                        or chart.listed(listing),
                    )
                    for query, listing in FACT_QUERIES.items()
                    if listing in listings
                ),
            )
        )
    for index, rule in enumerate(context.system.rules):
        for position in range(len(rule.premises) + 1):
            result.append(
                chart.build(
                    f"chart_rule{index}_{position}",
                    (
                        "older",
                        "current",
                        "added",
                        "pivot",
                        "cursor",
                        "accumulated",
                        "product",
                        "count",
                        *(f"premise{k}" for k in range(position)),
                    ),
                    lambda *args, i=index, p=position: chart.rule(i, p, *args),
                )
            )
            if context.system.quotient_cell[0] is not None and position < len(
                rule.premises
            ):
                result.append(
                    chart.build(
                        f"chart_members{index}_{position}",
                        (
                            "older",
                            "current",
                            "added",
                            "pivot",
                            "members",
                            "accumulated",
                            "product",
                            "count",
                            "weight",
                            "counted",
                            *(f"premise{k}" for k in range(position)),
                        ),
                        lambda *args, i=index, p=position: chart.members(i, p, *args),
                    )
                )
    return result


__all__ = []
