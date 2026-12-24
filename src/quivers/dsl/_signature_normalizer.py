"""Generate a signature's rule normalizer as checked QIEC computations.

The oriented rules of a signature's equations compile to computations over
its sort families, next to the term operations of
`quivers.dsl._signature_operations`:

- ``Sig.S.rewrite.r(t)`` for each rule ``r``, and ``Sig.S.rewrite(t)``:
  contract the root by that rule, or by the first rule that matches,
  returning ``Sig.S.Step.some(u)``, or ``Sig.S.Step.none`` when the root is
  not a redex. Matching is a nested case analysis on the rule's left side;
  a repeated metavariable compares with ``eq``, and a metavariable under
  binders it does not take must not use them (``occurs``) and is lowered
  out of them (``shift`` by a negative amount). A data metavariable binds
  the data field at its position, and a repeated one compares with the
  primitive equality of its data.
- ``Sig.S.normalize(t)``: innermost normalization (normalize the
  arguments, then the root, and the contractum again), or leftmost-outermost
  normalization under ``[strategy=outermost]``.
- ``Sig.S.build.C(a_1, ..., a_n)``: under ``[strategy=nodewise]``, a
  constructor that normalizes the node it builds from normal arguments.
- ``Sig.S.equal_modulo(a, b)``: equality of normal forms.

A right side ``M[N_1, ..., N_k]`` instantiates ``M`` by shifting its free
variables past the right side's binders and substituting the arguments
one at a time with ``subst``. A metavariable on a left side must be applied
to exactly the binders around it, innermost last, or to none of them; other
Miller patterns are decided on the host (`quivers.structural.rewriting`)
and refused here with that reason.
"""

from __future__ import annotations

from collections.abc import Callable

from quivers.qiec.declarations import ConstructorDecl, FamilyDecl, FieldDef
from quivers.qiec.identifiers import ConstructorId, FamilyId, StaticScopeId
from quivers.qiec.names import member_name, declaration_of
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
from quivers.structural.patterns import (
    Metavariable,
    MetaSort,
    PatternApplication,
    PatternArgument,
    PatternVariable,
)
from quivers.structural.rewriting import Equation, Strategy
from quivers.structural.theories.theory import SignatureTheory


class NormalizerRefusal(ValueError):
    """A rule set has no QIEC normalizer; the host one still decides it."""


class _Match:
    """The bindings a left side's case analysis has made so far.

    Parameters
    ----------
    solutions : dict of str to tuple
        Each metavariable's local and the number of binders around it.
    """

    __slots__ = ("solutions",)

    def __init__(self, solutions: dict[str, tuple[Local, int]] | None = None) -> None:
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

        def visit(pattern: PatternArgument, depth: int) -> None:
            """Check the metavariables of a left side.

            Parameters
            ----------
            pattern : PatternArgument
                The pattern.
            depth : int
                The binders around it.

            Raises
            ------
            NormalizerRefusal
                If an occurrence is not supported.
            """
            if isinstance(pattern, Metavariable):
                indices = [
                    a.index for a in pattern.args if isinstance(a, PatternVariable)
                ]
                if indices and indices != list(range(depth - 1, -1, -1)):
                    raise NormalizerRefusal(
                        f"rule {rule.name!r}: metavariable {pattern.name!r} takes "
                        "some of its binders or reorders them; the generated QIEC "
                        "normalizer solves a metavariable applied to all of its "
                        "binders in order or to none"
                    )
                return
            if isinstance(pattern, PatternApplication):
                constructor = self.ops.signature.constructor(pattern.op)
                for position, argument in enumerate(pattern.args):
                    visit(argument, depth + len(constructor.bound_at(position)))

        visit(rule.left, 0)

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
        depth: int,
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
        depth : int
            The pattern binders around it.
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
            sort = value.type
            assert isinstance(sort, TypeApplication)
            family_sort = self._sort_of(sort)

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
                    condition=ops.prim(
                        "eq_int", Var(local=fields[0]), ops.integer(pattern.index)
                    ),
                    then=then(state),
                    otherwise=fail(),
                )

            return ops.case(Var(local=value), family_sort, result, branch)
        if isinstance(pattern, Metavariable):
            sort = metas[pattern.name].result
            solved = state.solutions.get(pattern.name)
            if ops.signature.sorts[sort].kind == "data":
                if solved is None:
                    return then(_Match({**state.solutions, pattern.name: (value, 0)}))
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
                        {**state.solutions, pattern.name: (local, len(pattern.args))}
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

            if pattern.args or depth == 0:
                return bind(value)
            checks = [
                ops.call(ops.op(sort, "occurs"), Var(local=value), ops.integer(index))
                for index in range(depth)
            ]
            lowered = ops.call(
                ops.op(sort, "shift"),
                Var(local=value),
                ops.integer(0),
                ops.integer(-depth),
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
        constructor = ops.signature.constructor(pattern.op)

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
                inner = depth + len(constructor.bound_at(position))
                if isinstance(sub, PatternApplication | Metavariable | PatternVariable):
                    return self._match(
                        sub,
                        field,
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

        return ops.case(Var(local=value), family_sort, result, node)

    def _sort_of(self, type_: TypeApplication) -> str:
        """The sort of a family type.

        Parameters
        ----------
        type_ : TypeApplication
            The type.

        Returns
        -------
        str
            Its sort.
        """
        found = self.ops.families.sort_of_type(type_)
        assert found is not None
        return found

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
        depth: int,
        state: _Match,
        metas: dict[str, MetaSort],
        then: Callable[[Value], Computation],
    ) -> Computation:
        """Build a right side's instance and continue with it.

        Parameters
        ----------
        pattern : PatternArgument
            The right side, or part of it.
        sort : str
            Its sort.
        depth : int
            The right side's binders around it.
        state : _Match
            The left side's bindings.
        metas : dict of str to MetaSort
            The rule's metavariable types.
        then : Callable[[Value], Computation]
            The continuation.

        Returns
        -------
        Computation
            The building code.
        """
        ops = self.ops
        if isinstance(pattern, PatternVariable):
            return then(ops.variable(sort, ops.integer(pattern.index)))
        if isinstance(pattern, Metavariable):
            local, arity = state.solutions[pattern.name]
            meta = metas[pattern.name]
            if ops.signature.sorts[meta.result].kind == "data":
                return then(Var(local=local))
            body: Computation = Return(value=Var(local=local))
            if depth:
                body = ops.call(
                    ops.op(meta.result, "shift"),
                    Var(local=local),
                    ops.integer(arity),
                    ops.integer(depth),
                )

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
                        lambda instance: then(Var(local=instance)),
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
                        lambda body_local: ops.bind(
                            "lifted",
                            ops.type_of(argument_sort),
                            ops.call(
                                ops.op(argument_sort, "shift"),
                                value,
                                ops.integer(0),
                                ops.integer(position),
                            ),
                            lambda lifted: substitute(
                                position - 1,
                                ops.call(
                                    ops.op(meta.result, "subst", argument_sort),
                                    Var(local=body_local),
                                    ops.integer(0),
                                    Var(local=lifted),
                                ),
                            ),
                        ),
                    )

                return self._build(
                    pattern.args[position],
                    argument_sort,
                    depth,
                    state,
                    metas,
                    with_argument,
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
                    depth + len(constructor.bound_at(position)),
                    state,
                    metas,
                    lambda value: argument(position + 1, (*built, value)),
                )

            return argument(0, ())
        _, literal = self._leaf(pattern)
        return then(literal)

    # -- the computations ------------------------------------------------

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
                    0,
                    _Match(),
                    metas,
                    lambda state: self._build(
                        rule.right,
                        sort,
                        0,
                        state,
                        metas,
                        lambda value: self._some(sort, value),
                    ),
                    lambda: self._none(sort),
                    step,
                )

            ops.declare(
                ops.op(sort, "rewrite", rule.name), (family,), step, attempt, ("t",)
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
                    ops.call(
                        ops.op(sort, "rewrite", rules[index].name), Var(local=term)
                    ),
                    lambda contractum: self._some(sort, Var(local=contractum)),
                    lambda: attempt(index + 1),
                    step,
                )

            return attempt(0)

        ops.declare(ops.op(sort, "rewrite"), (family,), step, body, ("t",))

    def _rebuild(
        self,
        sort: str,
        name: str,
        fields: tuple[Local, ...],
        then: Callable[[Value], Computation],
    ) -> Computation:
        """Normalize a node's object fields and rebuild it.

        Parameters
        ----------
        sort : str
            The node's sort.
        name : str
            Its constructor.
        fields : tuple of Local
            Its fields.
        then : Callable[[Value], Computation]
            The continuation with the rebuilt node.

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
            """Construct the node from normal fields.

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
            values = tuple(
                Var(local=replaced.get(position, local))
                for position, local in enumerate(fields)
            )
            return then(ops.construct(name, values, sort))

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
                return self._rebuild(
                    sort, name, fields, lambda node: self._reduce_root(sort, node)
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

            def body(
                parameters: tuple[Local, ...], name: str = constructor.name
            ) -> Computation:
                """Build the node and normalize its root.

                Parameters
                ----------
                parameters : tuple of Local
                    The fields, each normal.
                name : str
                    The constructor.

                Returns
                -------
                Computation
                    The normal node.
                """
                node = ops.construct(
                    name, tuple(Var(local=p) for p in parameters), sort
                )
                return self._reduce_root(sort, node)

            ops.declare(
                ops.op(sort, "build", constructor.name), types, family, body, hints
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
