"""Generate a signature's rule normalizer as checked QIEC computations.

The oriented rules of a signature's equations compile to computations over
its sort families, next to the term operations of
`quivers.dsl._signature_operations`:

- ``Sig.S.rewrite.r(t)`` for each rule ``r``, and ``Sig.S.rewrite(t)``:
  contract the root by that rule, or by the first rule that matches,
  returning ``Sig.S.Step.some(u)``, or ``Sig.S.Step.none`` when the root is
  not a redex. Matching is a nested case analysis on the rule's left side;
  a repeated metavariable compares with ``eq``, and a metavariable under
  binders it does not take must not use them (``occurs.V``) and is lowered
  out of them (``shift.V`` by a negative amount) at each sort they bind. A data metavariable binds
  the data field at its position, and a repeated one compares with the
  primitive equality of its data.
- ``Sig.S.normalize(t)``: innermost normalization (normalize the
  arguments, then the root, and the contractum again), or leftmost-outermost
  normalization under ``[strategy=outermost]``.
- ``Sig.S.build.C(a_1, ..., a_n)``: under ``[strategy=nodewise]``, a
  constructor that normalizes the node it builds from normal arguments. ``C``
  is the name source writes where ``S`` is expected (`written_member`), so a
  constructor another module declares and a copy have it too. A part of a
  normal term is normal, so the builder assembles the right side of the rule
  that applies with builders and visits no solution of a metavariable again.
  Under this strategy ``normalize`` builds each node with its builder, so
  both recur on parts of their arguments wherever the rules do.
- ``Sig.S.equal_modulo(a, b)``: equality of normal forms.

A right side ``M[N_1, ..., N_k]`` instantiates ``M`` by shifting its free
variables past the right side's binders and substituting the arguments
one at a time with ``subst``. A metavariable on a left side must be applied
to exactly the binders around it, innermost last, or to none of them; other
Miller patterns are decided on the host (`quivers.structural.rewriting`)
and refused here with that reason. A pattern numbers the binders of every
sort together and the generated operations those of each sort on their own,
so the code renumbers a pattern's variables by the sorts of the binders
around them.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable

from quivers.qiec.declarations import ConstructorDecl, FamilyDecl, FieldDef
from quivers.qiec.identifiers import ConstructorId, FamilyId, StaticScopeId
from quivers.qiec.names import declaration_of, hidden_member_name, member_name
from quivers.qiec.terms import (
    Case,
    LiteralValue,
    CaseBranch,
    CaseMotive,
    Computation,
    ConstructorValue,
    If,
    Local,
    Return,
    Value,
    Var,
)
from quivers.qiec.types import BOOL, REAL, TypeApplication, TypeExpr
from quivers.dsl._signature_operations import SignatureOperations
from quivers.dsl.notation.table import written_member
from quivers.structural.binding import argument_context
from quivers.structural.patterns import (
    Metavariable,
    MetaSort,
    PatternApplication,
    PatternArgument,
    PatternVariable,
    argument_index,
)
from quivers.structural.rewriting import Equation, Strategy
from quivers.structural.signature import Constructor
from quivers.structural.theories.theory import SignatureTheory


def _renames(pattern: Metavariable) -> bool:
    """Whether a metavariable's instance only renames its solution's variables.

    A solution applied to distinct bound variables is the solution under
    other names, which is normal when the solution is: no rule names a free
    variable, and a repeated metavariable compares two parts alike before
    and after an injective renaming.

    Parameters
    ----------
    pattern : Metavariable
        A right side's metavariable.

    Returns
    -------
    bool
        True when its arguments are distinct variables, or it has none.
    """
    return all(isinstance(item, PatternVariable) for item in pattern.args) and (
        len(set(pattern.args)) == len(pattern.args)
    )


class NormalizerRefusal(ValueError):
    """A rule set has no QIEC normalizer; the host one still decides it."""


class _Match:
    """The bindings a left side's case analysis has made so far.

    Parameters
    ----------
    solutions : dict of str to tuple
        Each metavariable's local and whether it took the binders around
        it.
    """

    __slots__ = ("solutions",)

    def __init__(self, solutions: dict[str, tuple[Local, bool]] | None = None) -> None:
        self.solutions = dict(solutions or {})


class SignatureNormalizer:
    """The generated normalizer of a theory's oriented rules.

    Parameters
    ----------
    operations : SignatureOperations
        The signature's generated operations, whose helpers and
        registration this uses.
    theory : SignatureTheory
        The checked theory.
    """

    def __init__(
        self, operations: SignatureOperations, theory: SignatureTheory
    ) -> None:
        self.ops = operations
        self.theory = theory
        self.rules: tuple[Equation, ...] = theory.rules.rules
        for rule in self.rules:
            self._check(rule)

    # -- what the QIEC normalizer covers ---------------------------------

    def _check(self, rule: Equation) -> None:
        """Refuse a rule whose metavariables this normalizer cannot solve.

        Parameters
        ----------
        rule : Equation
            The rule.

        Raises
        ------
        NormalizerRefusal
            If a left-side metavariable takes some but not all of the
            binders around it in order.
        """

        def visit(pattern: PatternArgument, around: tuple[str, ...]) -> None:
            """Check the metavariables of a left side.

            Parameters
            ----------
            pattern : PatternArgument
                The pattern.
            around : tuple of str
                The sorts of the binders around it, outermost first.

            Raises
            ------
            NormalizerRefusal
                If an occurrence is not supported.
            """
            if isinstance(pattern, Metavariable):
                every = tuple(
                    PatternVariable(sort=sort, index=argument_index(around, position))
                    for position, sort in enumerate(around)
                )
                if pattern.args and pattern.args != every:
                    raise NormalizerRefusal(
                        f"rule {rule.name!r}: metavariable {pattern.name!r} takes "
                        "some of its binders or reorders them; the generated QIEC "
                        "normalizer solves a metavariable applied to all of its "
                        "binders in order or to none"
                    )
                return
            if isinstance(pattern, PatternApplication):
                for position, argument in enumerate(pattern.args):
                    visit(
                        argument,
                        argument_context(
                            self.ops.signature, pattern.op, position, around
                        ),
                    )

        visit(rule.left, ())

    # -- declarations ----------------------------------------------------

    def step_family(self, sort: str) -> FamilyDecl:
        """The family of rewrite outcomes of a sort.

        Parameters
        ----------
        sort : str
            The sort.

        Returns
        -------
        FamilyDecl
            ``Sig.S.Step`` with ``none`` and ``some``.
        """
        name = self.ops.op(sort, "Step")
        identity = FamilyId.owned(self.ops.module, name, "family", name)
        return FamilyDecl(
            id=identity,
            name=name,
            parameters=(),
            indices=(),
            constructors=(
                ConstructorId.declared(identity, member_name(name, "none")),
                ConstructorId.declared(identity, member_name(name, "some")),
            ),
            closed=True,
        )

    def step_constructors(self, sort: str) -> tuple[ConstructorDecl, ConstructorDecl]:
        """The ``none`` and ``some`` constructors of a sort's outcomes.

        Parameters
        ----------
        sort : str
            The sort.

        Returns
        -------
        tuple of ConstructorDecl
            ``none`` and ``some(term : Sig.S)``.
        """
        family = self.step_family(sort)
        none, some = family.constructors
        return (
            ConstructorDecl(
                id=none,
                family=family.id,
                name=member_name(family.name, "none"),
                telescope=(),
                fields=(),
                result_indices=(),
            ),
            ConstructorDecl(
                id=some,
                family=family.id,
                name=member_name(family.name, "some"),
                telescope=(),
                fields=(FieldDef(name="term", type=self.ops.type_of(sort)),),
                result_indices=(),
            ),
        )

    def _step_type(self, sort: str) -> TypeApplication:
        """The type of a sort's outcomes.

        Parameters
        ----------
        sort : str
            The sort.

        Returns
        -------
        TypeApplication
            ``Sig.S.Step``.
        """
        return TypeApplication(constructor=self.step_family(sort).type_constructor)

    def _none(self, sort: str) -> Return:
        """Return no rewrite.

        Parameters
        ----------
        sort : str
            The sort.

        Returns
        -------
        Return
            ``none``.
        """
        none, _ = self.step_constructors(sort)
        return Return(
            value=ConstructorValue(
                constructor=none.id,
                static_arguments=(),
                fields=(),
                result_type=self._step_type(sort),
            )
        )

    def _some(self, sort: str, value: Value) -> Return:
        """Return a rewrite.

        Parameters
        ----------
        sort : str
            The sort.
        value : Value
            The contractum.

        Returns
        -------
        Return
            ``some(value)``.
        """
        _, some = self.step_constructors(sort)
        return Return(
            value=ConstructorValue(
                constructor=some.id,
                static_arguments=(),
                fields=(value,),
                result_type=self._step_type(sort),
            )
        )

    def _on_step(
        self,
        sort: str,
        outcome: Computation,
        some: Callable[[Local], Computation],
        none: Callable[[], Computation],
        result: TypeExpr,
    ) -> Computation:
        """Branch on an outcome.

        Parameters
        ----------
        sort : str
            The sort.
        outcome : Computation
            The computation producing it.
        result : TypeExpr
            The type both continuations produce.
        some : Callable[[Local], Computation]
            The continuation given a contractum.
        none : Callable[[], Computation]
            The continuation when nothing was rewritten.

        Returns
        -------
        Computation
            The branch.
        """
        none_decl, some_decl = self.step_constructors(sort)
        term = self.ops.local("contractum", self.ops.type_of(sort))

        def branch(outcome_local: Local) -> Computation:
            """Analyze the outcome.

            Parameters
            ----------
            outcome_local : Local
                The outcome.

            Returns
            -------
            Computation
                The case.
            """
            path = self.ops.origin_path("step", next(self.ops._serial))
            return Case(
                scrutinee=Var(local=outcome_local),
                motive=CaseMotive(indices=(), result_type=result),
                branches=(
                    CaseBranch(
                        constructor=none_decl.id,
                        static_arguments=(),
                        fields=(),
                        body=none(),
                        scope=StaticScopeId.owned(
                            self.ops.module,
                            declaration_of(path),
                            path,
                            "branch",
                            0,
                            none_decl.id,
                        ),
                    ),
                    CaseBranch(
                        constructor=some_decl.id,
                        static_arguments=(),
                        fields=(term,),
                        body=some(term),
                        scope=StaticScopeId.owned(
                            self.ops.module,
                            declaration_of(path),
                            path,
                            "branch",
                            1,
                            some_decl.id,
                        ),
                    ),
                ),
            )

        return self.ops.bind("outcome", self._step_type(sort), outcome, branch)

    def declare_all(self) -> None:
        """Declare the rewrite, normalize, build, and equal_modulo computations."""
        strategy = self.theory.strategy
        for sort in self.ops.sorts:
            self._declare_rewrite(sort)
            if strategy is Strategy.OUTERMOST:
                self._declare_outermost(sort)
            else:
                self._declare_innermost(sort)
            if strategy is Strategy.NODEWISE:
                self._declare_builders(sort)
            self._declare_equal_modulo(sort)

    # -- matching and building -------------------------------------------

    def _match(
        self,
        pattern: PatternArgument,
        value: Local,
        sort: str,
        context: tuple[str, ...],
        state: _Match,
        metas: dict[str, MetaSort],
        then: Callable[[_Match], Computation],
        fail: Callable[[], Computation],
        result: TypeExpr,
    ) -> Computation:
        """Match a local against a pattern, continuing on success.

        Parameters
        ----------
        pattern : PatternArgument
            The pattern.
        value : Local
            The value.
        sort : str
            The value's sort.
        context : tuple of str
            The sorts of the pattern's binders around it, outermost first.
        state : _Match
            The bindings so far.
        metas : dict of str to MetaSort
            The rule's metavariable types.
        then : Callable[[_Match], Computation]
            The continuation on success.
        fail : Callable[[], Computation]
            The computation on failure.
        result : TypeExpr
            The type both produce.

        Returns
        -------
        Computation
            The matching code.
        """
        ops = self.ops
        if isinstance(pattern, PatternVariable):
            if pattern.sort != sort:
                return fail()
            named = ops.integer(pattern.index)
            if ops.kind(sort) == "index":
                return If(
                    condition=ops.prim("eq_int", Var(local=value), named),
                    then=then(state),
                    otherwise=fail(),
                )

            def branch(constructor: str, fields: tuple[Local, ...]) -> Computation:
                """Accept only the variable with the pattern's index.

                Parameters
                ----------
                constructor : str
                    The constructor.
                fields : tuple of Local
                    Its fields.

                Returns
                -------
                Computation
                    The test.
                """
                if not ops.is_variable(constructor):
                    return fail()
                return If(
                    condition=ops.prim("eq_int", Var(local=fields[0]), named),
                    then=then(state),
                    otherwise=fail(),
                )

            return ops.case(Var(local=value), sort, result, branch)
        if isinstance(pattern, Metavariable):
            sort = metas[pattern.name].result
            solved = state.solutions.get(pattern.name)
            if ops.signature.sorts[sort].kind == "data":
                if solved is None:
                    return then(
                        _Match({**state.solutions, pattern.name: (value, False)})
                    )
                return ops.bind(
                    "same",
                    BOOL,
                    ops._leaf_equal(solved[0], value),
                    lambda same: If(
                        condition=Var(local=same), then=then(state), otherwise=fail()
                    ),
                )

            def bind(local: Local) -> Computation:
                """Record or compare the solution.

                Parameters
                ----------
                local : Local
                    The solution.

                Returns
                -------
                Computation
                    The continuation.
                """
                if solved is None:
                    extended = _Match(
                        {**state.solutions, pattern.name: (local, bool(pattern.args))}
                    )
                    return then(extended)
                return ops.bind(
                    "same",
                    BOOL,
                    ops.call(
                        ops.op(sort, "eq"), Var(local=solved[0]), Var(local=local)
                    ),
                    lambda same: If(
                        condition=Var(local=same), then=then(state), otherwise=fail()
                    ),
                )

            if pattern.args or not context:
                return bind(value)
            around = Counter(context)
            checks = [
                ops.call(
                    ops.op(sort, "occurs", bound),
                    Var(local=value),
                    ops.integer(index),
                )
                for bound, count in around.items()
                for index in range(count)
            ]
            lowered = ops.weakened(
                Var(local=value),
                sort,
                {bound: -count for bound, count in around.items()},
                lambda moved: Return(value=moved),
            )
            return ops.bind(
                "uses",
                BOOL,
                ops._any(checks),
                lambda uses: If(
                    condition=Var(local=uses),
                    then=fail(),
                    otherwise=ops.bind("solution", ops.type_of(sort), lowered, bind),
                ),
            )
        assert isinstance(pattern, PatternApplication)
        family_sort = ops.signature.codomain_of(pattern.op)

        def node(name: str, fields: tuple[Local, ...]) -> Computation:
            """Match the arguments when the constructor agrees.

            Parameters
            ----------
            name : str
                The constructor.
            fields : tuple of Local
                Its fields.

            Returns
            -------
            Computation
                The matching code.
            """
            if name != pattern.op:
                return fail()

            return self._match_fields(
                pattern, fields, context, state, metas, then, fail, result
            )

        return ops.case(Var(local=value), family_sort, result, node)

    def _match_fields(
        self,
        pattern: PatternApplication,
        fields: tuple[Local, ...],
        context: tuple[str, ...],
        state: _Match,
        metas: dict[str, MetaSort],
        then: Callable[[_Match], Computation],
        fail: Callable[[], Computation],
        result: TypeExpr,
    ) -> Computation:
        """Match a pattern's arguments against the fields of a node of its constructor.

        Parameters
        ----------
        pattern : PatternApplication
            The pattern.
        fields : tuple of Local
            The node's fields.
        context : tuple of str
            The sorts of the pattern's binders around it, outermost first.
        state : _Match
            The bindings so far.
        metas : dict of str to MetaSort
            The rule's metavariable types.
        then : Callable[[_Match], Computation]
            The continuation on success.
        fail : Callable[[], Computation]
            The computation on failure.
        result : TypeExpr
            The type both produce.

        Returns
        -------
        Computation
            The matching code.
        """
        ops = self.ops
        constructor = ops.signature.constructor(pattern.op)

        def argument(position: int, current: _Match) -> Computation:
            """Match the arguments from a position on.

            Parameters
            ----------
            position : int
                The next argument.
            current : _Match
                The bindings so far.

            Returns
            -------
            Computation
                The code.
            """
            if position == len(pattern.args):
                return then(current)
            sub = pattern.args[position]
            field = fields[position]
            inner = argument_context(ops.signature, pattern.op, position, context)
            if isinstance(sub, PatternApplication | Metavariable | PatternVariable):
                return self._match(
                    sub,
                    field,
                    constructor.domain[position],
                    inner,
                    current,
                    metas,
                    lambda found: argument(position + 1, found),
                    fail,
                    result,
                )
            primitive, literal = self._leaf(sub)
            return If(
                condition=ops.prim(primitive, Var(local=field), literal),
                then=argument(position + 1, current),
                otherwise=fail(),
            )

        return argument(0, state)

    def _leaf(self, leaf: PatternArgument) -> tuple[str, Value]:
        """The equality primitive and literal of a pattern's data leaf.

        Parameters
        ----------
        leaf : PatternArgument
            A string, integer, or real leaf.

        Returns
        -------
        tuple of str and Value
            The primitive and the literal.

        Raises
        ------
        NormalizerRefusal
            If the leaf has another type.
        """
        if isinstance(leaf, str):
            return "eq_string", self.ops.text(leaf)
        if isinstance(leaf, bool) or not isinstance(leaf, int | float):
            raise NormalizerRefusal(f"a rule's data leaf {leaf!r} has no literal")
        if isinstance(leaf, int):
            return "eq_int", self.ops.integer(leaf)
        return "eq_real", LiteralValue(type=REAL, value=leaf)

    def _build(
        self,
        pattern: PatternArgument,
        sort: str,
        context: tuple[str, ...],
        state: _Match,
        metas: dict[str, MetaSort],
        then: Callable[[Value], Computation],
        *,
        normal: bool = False,
    ) -> Computation:
        """Build a right side's instance and continue with it.

        Parameters
        ----------
        pattern : PatternArgument
            The right side, or part of it.
        sort : str
            Its sort.
        context : tuple of str
            The sorts of the right side's binders around it, outermost
            first.
        state : _Match
            The left side's bindings.
        metas : dict of str to MetaSort
            The rule's metavariable types.
        then : Callable[[Value], Computation]
            The continuation.
        normal : bool
            Whether to build the instance's normal form from the normal
            solutions of a normal node's match.

        Returns
        -------
        Computation
            The building code.
        """
        ops = self.ops
        if isinstance(pattern, PatternVariable):
            named = ops.integer(pattern.index)
            return then(
                named if ops.kind(sort) == "index" else ops.variable(sort, named)
            )
        if isinstance(pattern, Metavariable):
            local, applied = state.solutions[pattern.name]
            meta = metas[pattern.name]
            if ops.signature.sorts[meta.result].kind == "data":
                return then(Var(local=local))
            taken = Counter(meta.arguments if applied else ())

            def moved(value: Value, around: tuple[tuple[str, int], ...]) -> Computation:
                """Move the solution under the right side's binders.

                Parameters
                ----------
                value : Value
                    The solution so far.
                around : tuple of tuple of str and int
                    The sorts still to move past and their binders.

                Returns
                -------
                Computation
                    The solution, its parameters kept.
                """
                if not around:
                    return Return(value=value)
                (bound, count), *rest = around
                return ops.bind(
                    "moved",
                    ops.type_of(meta.result),
                    ops.call(
                        ops.op(meta.result, "shift", bound),
                        value,
                        ops.integer(taken[bound]),
                        ops.integer(count),
                    ),
                    lambda next_: moved(Var(local=next_), tuple(rest)),
                )

            body = moved(Var(local=local), tuple(Counter(context).items()))

            def substitute(position: int, current: Computation) -> Computation:
                """Substitute the arguments from the innermost out.

                Parameters
                ----------
                position : int
                    The argument replacing the innermost remaining binder.
                current : Computation
                    The body so far.

                Returns
                -------
                Computation
                    The instance, then the continuation.
                """
                if position < 0:
                    return ops.bind(
                        "instance",
                        ops.type_of(meta.result),
                        current,
                        lambda instance: (
                            self._normal_instance(
                                meta.result, Var(local=instance), then
                            )
                            if normal and not _renames(pattern)
                            else then(Var(local=instance))
                        ),
                    )
                argument_sort = meta.arguments[position]

                def with_argument(value: Value) -> Computation:
                    """Substitute one built argument.

                    Parameters
                    ----------
                    value : Value
                        The argument.

                    Returns
                    -------
                    Computation
                        The rest of the substitution.
                    """
                    return ops.bind(
                        "body",
                        ops.type_of(meta.result),
                        current,
                        lambda body_local: ops.weakened(
                            value,
                            argument_sort,
                            Counter(meta.arguments[:position]),
                            lambda lifted: substitute(
                                position - 1,
                                ops.call(
                                    ops.op(meta.result, "subst", argument_sort),
                                    Var(local=body_local),
                                    ops.integer(0),
                                    lifted,
                                ),
                            ),
                        ),
                    )

                return self._build(
                    pattern.args[position],
                    argument_sort,
                    context,
                    state,
                    metas,
                    with_argument,
                    normal=normal,
                )

            return substitute(len(pattern.args) - 1, body)
        if isinstance(pattern, PatternApplication):
            constructor = ops.signature.constructor(pattern.op)

            def argument(position: int, built: tuple[Value, ...]) -> Computation:
                """Build the arguments from a position on.

                Parameters
                ----------
                position : int
                    The next argument.
                built : tuple of Value
                    The arguments built so far.

                Returns
                -------
                Computation
                    The node, then the continuation.
                """
                if position == len(pattern.args):
                    if normal:
                        return self._with_node(pattern.op, built, then)
                    return then(ops.construct(pattern.op, built, constructor.codomain))
                sub = pattern.args[position]
                if not isinstance(
                    sub, PatternApplication | Metavariable | PatternVariable
                ):
                    _, literal = self._leaf(sub)
                    return argument(position + 1, (*built, literal))
                return self._build(
                    sub,
                    constructor.domain[position],
                    argument_context(ops.signature, pattern.op, position, context),
                    state,
                    metas,
                    lambda value: argument(position + 1, (*built, value)),
                    normal=normal,
                )

            return argument(0, ())
        _, literal = self._leaf(pattern)
        return then(literal)

    def _normal_instance(
        self, sort: str, instance: Value, then: Callable[[Value], Computation]
    ) -> Computation:
        """Normalize an instance substitution may have made a redex in.

        Parameters
        ----------
        sort : str
            Its sort.
        instance : Value
            The instance.
        then : Callable[[Value], Computation]
            The continuation with its normal form.

        Returns
        -------
        Computation
            The code.
        """
        return self.ops.bind(
            "normal",
            self.ops.type_of(sort),
            self.ops.call(self.ops.op(sort, "normalize"), instance),
            lambda normal: then(Var(local=normal)),
        )

    def _rules_at(self, name: str) -> tuple[Equation, ...]:
        """The rules whose left side a constructor heads, in declaration order.

        Parameters
        ----------
        name : str
            The constructor.

        Returns
        -------
        tuple of Equation
            The rules that may contract a node it builds.
        """
        return tuple(
            rule
            for rule in self.rules
            if isinstance(rule.left, PatternApplication) and rule.left.op == name
        )

    def _with_node(
        self,
        name: str,
        fields: tuple[Value, ...],
        then: Callable[[Value], Computation],
    ) -> Computation:
        """Build the normal form of a node of normal fields and continue with it.

        A node no rule contracts is normal as it stands.

        Parameters
        ----------
        name : str
            The constructor.
        fields : tuple of Value
            Its fields, each normal.
        then : Callable[[Value], Computation]
            The continuation.

        Returns
        -------
        Computation
            The code.
        """
        ops = self.ops
        constructor = ops.signature.constructor(name)
        sort = constructor.codomain
        if not self._rules_at(name):
            return then(ops.construct(name, fields, sort))
        return ops.bind(
            "node",
            ops.type_of(sort),
            ops.call(self._builder(sort, constructor), *fields),
            lambda node: then(Var(local=node)),
        )

    # -- the computations ------------------------------------------------

    def _attempt(self, sort: str, rule: str) -> str:
        """The computation that tries one rule at the root of a term.

        Parameters
        ----------
        sort : str
            The sort the rule rewrites.
        rule : str
            The rule's name, which its sort qualifies when the sort
            inherits the rule from the sort it extends.

        Returns
        -------
        str
            ``Sig.S.rewrite.rule``, whose path names the sort once.
        """
        return self.ops.op(sort, "rewrite", rule.rpartition(".")[2])

    def _declare_rewrite(self, sort: str) -> None:
        """Declare ``Sig.S.rewrite``: one contraction at the root.

        Parameters
        ----------
        sort : str
            The sort.
        """
        ops = self.ops
        family = ops.type_of(sort)
        step = self._step_type(sort)
        rules = [
            rule
            for rule in self.rules
            if isinstance(rule.left, PatternApplication)
            and ops.signature.codomain_of(rule.left.op) == sort
        ]

        for rule in rules:

            def attempt(
                parameters: tuple[Local, ...], rule: Equation = rule
            ) -> Computation:
                """Contract the root by one rule, or return no rewrite.

                Each rule is its own computation, so a failed match returns
                at once and the case analysis of one rule never repeats
                the others.

                Parameters
                ----------
                parameters : tuple of Local
                    ``t``.
                rule : Equation
                    The rule.

                Returns
                -------
                Computation
                    The outcome.
                """
                (term,) = parameters
                metas = dict(rule.metas)
                return self._match(
                    rule.left,
                    term,
                    sort,
                    (),
                    _Match(),
                    metas,
                    lambda state: self._build(
                        rule.right,
                        sort,
                        (),
                        state,
                        metas,
                        lambda value: self._some(sort, value),
                    ),
                    lambda: self._none(sort),
                    step,
                )

            ops.declare(
                self._attempt(sort, rule.name),
                (family,),
                step,
                attempt,
                ("t",),
            )

        def body(parameters: tuple[Local, ...]) -> Computation:
            """Try the rules in declaration order.

            Parameters
            ----------
            parameters : tuple of Local
                ``t``.

            Returns
            -------
            Computation
                The first rule's outcome that rewrites, or no rewrite.
            """
            (term,) = parameters

            def attempt(index: int) -> Computation:
                """Try the rules from an index on.

                Parameters
                ----------
                index : int
                    The next rule.

                Returns
                -------
                Computation
                    The outcome.
                """
                if index == len(rules):
                    return self._none(sort)
                return self._on_step(
                    sort,
                    ops.call(self._attempt(sort, rules[index].name), Var(local=term)),
                    lambda contractum: self._some(sort, Var(local=contractum)),
                    lambda: attempt(index + 1),
                    step,
                )

            return attempt(0)

        ops.declare(ops.op(sort, "rewrite"), (family,), step, body, ("t",))

    def _normal_fields(
        self,
        name: str,
        fields: tuple[Local, ...],
        then: Callable[[tuple[Value, ...]], Computation],
    ) -> Computation:
        """Normalize a node's object fields and continue with its fields.

        Parameters
        ----------
        name : str
            Its constructor.
        fields : tuple of Local
            Its fields.
        then : Callable[[tuple of Value], Computation]
            The continuation with the fields, the object ones normal.

        Returns
        -------
        Computation
            The code.
        """
        ops = self.ops
        constructor = ops.constructor(name)
        steps: list[tuple[str, TypeExpr, Computation]] = []
        positions: list[int] = []
        for position, (field_sort, local) in enumerate(
            zip(constructor.domain, fields, strict=True)
        ):
            if ops.kind(field_sort) == "object":
                steps.append(
                    (
                        "normal",
                        local.type,
                        ops.call(ops.op(field_sort, "normalize"), Var(local=local)),
                    )
                )
                positions.append(position)

        def finish(results: tuple[Local, ...]) -> Computation:
            """Continue with the normal fields.

            Parameters
            ----------
            results : tuple of Local
                The normalized object fields.

            Returns
            -------
            Computation
                The continuation.
            """
            replaced = dict(zip(positions, results, strict=True))
            return then(
                tuple(
                    Var(local=replaced.get(position, local))
                    for position, local in enumerate(fields)
                )
            )

        return ops.sequence(steps, finish)

    def _reduce_root(self, sort: str, node: Value) -> Computation:
        """Contract a node with normal arguments to its normal form.

        Parameters
        ----------
        sort : str
            Its sort.
        node : Value
            The node.

        Returns
        -------
        Computation
            The normal form.
        """
        ops = self.ops
        family = ops.type_of(sort)
        return ops.bind(
            "node",
            family,
            Return(value=node),
            lambda local: self._on_step(
                sort,
                ops.call(ops.op(sort, "rewrite"), Var(local=local)),
                lambda contractum: ops.call(
                    ops.op(sort, "normalize"), Var(local=contractum)
                ),
                lambda: Return(value=Var(local=local)),
                family,
            ),
        )

    def _declare_innermost(self, sort: str) -> None:
        """Declare innermost ``Sig.S.normalize``.

        Parameters
        ----------
        sort : str
            The sort.
        """
        ops = self.ops
        family = ops.type_of(sort)

        def body(parameters: tuple[Local, ...]) -> Computation:
            """Normalize the arguments, then the root.

            Parameters
            ----------
            parameters : tuple of Local
                ``t``.

            Returns
            -------
            Computation
                The normal form.
            """
            (term,) = parameters

            def branch(name: str, fields: tuple[Local, ...]) -> Computation:
                """Normalize one constructor.

                Parameters
                ----------
                name : str
                    The constructor.
                fields : tuple of Local
                    Its fields.

                Returns
                -------
                Computation
                    The normal form.
                """
                if ops.is_variable(name):
                    return Return(value=Var(local=term))
                if self.theory.strategy is Strategy.NODEWISE:
                    return self._normal_fields(
                        name,
                        fields,
                        lambda values: self._with_node(
                            name, values, lambda node: Return(value=node)
                        ),
                    )
                return self._normal_fields(
                    name,
                    fields,
                    lambda values: self._reduce_root(
                        sort, ops.construct(name, values, sort)
                    ),
                )

            return ops.case(Var(local=term), sort, family, branch)

        ops.declare(ops.op(sort, "normalize"), (family,), family, body, ("t",))

    def _declare_outermost(self, sort: str) -> None:
        """Declare ``Sig.S.step`` and leftmost-outermost ``Sig.S.normalize``.

        Parameters
        ----------
        sort : str
            The sort.
        """
        ops = self.ops
        family = ops.type_of(sort)
        step = self._step_type(sort)

        def step_body(parameters: tuple[Local, ...]) -> Computation:
            """Contract the leftmost-outermost redex.

            Parameters
            ----------
            parameters : tuple of Local
                ``t``.

            Returns
            -------
            Computation
                The outcome.
            """
            (term,) = parameters

            def inside() -> Computation:
                """Look for a redex among the arguments, left to right.

                Returns
                -------
                Computation
                    The outcome.
                """

                def branch(name: str, fields: tuple[Local, ...]) -> Computation:
                    """Step the first argument that has a redex.

                    Parameters
                    ----------
                    name : str
                        The constructor.
                    fields : tuple of Local
                        Its fields.

                    Returns
                    -------
                    Computation
                        The outcome.
                    """
                    if ops.is_variable(name):
                        return self._none(sort)
                    constructor = ops.constructor(name)
                    objects = [
                        position
                        for position, field_sort in enumerate(constructor.domain)
                        if ops.kind(field_sort) == "object"
                    ]

                    def field(index: int) -> Computation:
                        """Step the fields from an index on.

                        Parameters
                        ----------
                        index : int
                            The next object field.

                        Returns
                        -------
                        Computation
                            The outcome.
                        """
                        if index == len(objects):
                            return self._none(sort)
                        position = objects[index]
                        field_sort = constructor.domain[position]

                        def stepped(contractum: Local) -> Computation:
                            """Rebuild with the stepped field.

                            Parameters
                            ----------
                            contractum : Local
                                The field after one step.

                            Returns
                            -------
                            Computation
                                The outcome.
                            """
                            values = tuple(
                                Var(local=contractum if p == position else f)
                                for p, f in enumerate(fields)
                            )
                            return self._some(sort, ops.construct(name, values, sort))

                        return self._on_step(
                            field_sort,
                            ops.call(
                                ops.op(field_sort, "step"), Var(local=fields[position])
                            ),
                            stepped,
                            lambda: field(index + 1),
                            step,
                        )

                    return field(0)

                return ops.case(Var(local=term), sort, step, branch)

            return self._on_step(
                sort,
                ops.call(ops.op(sort, "rewrite"), Var(local=term)),
                lambda contractum: self._some(sort, Var(local=contractum)),
                inside,
                step,
            )

        ops.declare(ops.op(sort, "step"), (family,), step, step_body, ("t",))

        def body(parameters: tuple[Local, ...]) -> Computation:
            """Step until no redex is left.

            Parameters
            ----------
            parameters : tuple of Local
                ``t``.

            Returns
            -------
            Computation
                The normal form.
            """
            (term,) = parameters
            return self._on_step(
                sort,
                ops.call(ops.op(sort, "step"), Var(local=term)),
                lambda contractum: ops.call(
                    ops.op(sort, "normalize"), Var(local=contractum)
                ),
                lambda: Return(value=Var(local=term)),
                family,
            )

        ops.declare(ops.op(sort, "normalize"), (family,), family, body, ("t",))

    def _declare_builders(self, sort: str) -> None:
        """Declare a normalizing builder per constructor of a sort.

        A builder is ``Sig.S.build.C`` for the constructor source writes as
        ``C`` where the sort is expected. An extension whose members share
        such a name is refused, so the names of a sort's builders differ.

        Parameters
        ----------
        sort : str
            The sort.
        """
        ops = self.ops
        family = ops.type_of(sort)
        for constructor in ops.signature.constructors_t:
            if constructor.codomain != sort:
                continue
            declared = ops.families.constructors[constructor.name]
            types = tuple(field.type for field in declared.fields)
            hints = tuple(f"a{i}" for i in range(len(types)))

            rules = self._rules_at(constructor.name)

            def body(
                parameters: tuple[Local, ...],
                name: str = constructor.name,
                rules: tuple[Equation, ...] = rules,
            ) -> Computation:
                """Contract the node by the first rule that matches, or build it.

                Parameters
                ----------
                parameters : tuple of Local
                    The fields, each normal.
                name : str
                    The constructor.
                rules : tuple of Equation
                    The rules that may contract the node.

                Returns
                -------
                Computation
                    The normal node.
                """
                values = tuple(Var(local=p) for p in parameters)

                def attempt(index: int) -> Computation:
                    """Try the rules from an index on.

                    Parameters
                    ----------
                    index : int
                        The next rule.

                    Returns
                    -------
                    Computation
                        The normal node.
                    """
                    if index == len(rules):
                        return Return(value=ops.construct(name, values, sort))
                    return self._on_step(
                        sort,
                        ops.call(self._contraction(sort, rules[index]), *values),
                        lambda contractum: Return(value=Var(local=contractum)),
                        lambda: attempt(index + 1),
                        family,
                    )

                return attempt(0)

            for rule in rules:
                self._declare_contraction(sort, rule, types, hints)
            ops.declare(
                self._builder(sort, constructor),
                types,
                family,
                body,
                hints,
            )

    def _builder(self, sort: str, constructor: Constructor) -> str:
        """The name of a constructor's normalizing builder.

        Parameters
        ----------
        sort : str
            The sort it builds.
        constructor : Constructor
            The constructor.

        Returns
        -------
        str
            ``Sig.S.build.C``.
        """
        return self.ops.op(sort, "build", written_member(constructor))

    def _contraction(self, sort: str, rule: Equation) -> str:
        """The name of a rule's contraction of a node of normal fields.

        Parameters
        ----------
        sort : str
            The sort the rule rewrites.
        rule : Equation
            The rule.

        Returns
        -------
        str
            A name source cannot write.
        """
        return hidden_member_name(self._attempt(sort, rule.name), "normal")

    def _declare_contraction(
        self,
        sort: str,
        rule: Equation,
        types: tuple[TypeExpr, ...],
        hints: tuple[str, ...],
    ) -> None:
        """Declare the contraction of a node of normal fields to its normal form.

        It takes the node's fields, so what a rule passes to a builder is
        seen to be a part of what the builder was given.

        Parameters
        ----------
        sort : str
            The sort the rule rewrites.
        rule : Equation
            The rule.
        types : tuple of TypeExpr
            The types of the fields.
        hints : tuple of str
            Their names.
        """
        left = rule.left
        assert isinstance(left, PatternApplication)
        metas = dict(rule.metas)

        def body(parameters: tuple[Local, ...]) -> Computation:
            """Match the fields and build the right side's normal form.

            Parameters
            ----------
            parameters : tuple of Local
                The fields.

            Returns
            -------
            Computation
                The outcome.
            """
            return self._match_fields(
                left,
                parameters,
                (),
                _Match(),
                metas,
                lambda state: self._build(
                    rule.right,
                    sort,
                    (),
                    state,
                    metas,
                    lambda value: self._some(sort, value),
                    normal=True,
                ),
                lambda: self._none(sort),
                self._step_type(sort),
            )

        self.ops.declare(
            self._contraction(sort, rule), types, self._step_type(sort), body, hints
        )

    def _declare_equal_modulo(self, sort: str) -> None:
        """Declare ``Sig.S.equal_modulo``.

        Parameters
        ----------
        sort : str
            The sort.
        """
        ops = self.ops
        family = ops.type_of(sort)

        def body(parameters: tuple[Local, ...]) -> Computation:
            """Compare normal forms.

            Parameters
            ----------
            parameters : tuple of Local
                ``left``, ``right``.

            Returns
            -------
            Computation
                Their equality.
            """
            left, right = parameters
            return ops.sequence(
                (
                    (
                        "left_normal",
                        family,
                        ops.call(ops.op(sort, "normalize"), Var(local=left)),
                    ),
                    (
                        "right_normal",
                        family,
                        ops.call(ops.op(sort, "normalize"), Var(local=right)),
                    ),
                ),
                lambda normal: ops.call(
                    ops.op(sort, "eq"), Var(local=normal[0]), Var(local=normal[1])
                ),
            )

        ops.declare(
            ops.op(sort, "equal_modulo"),
            (family, family),
            BOOL,
            body,
            ("left", "right"),
        )


__all__ = ["NormalizerRefusal", "SignatureNormalizer"]
