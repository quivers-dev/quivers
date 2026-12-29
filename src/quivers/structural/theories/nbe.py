"""Typed normalization by evaluation for type-directed laws.

Some laws are not oriented rules: eta for functions, surjective pairing,
and the monad laws are type-directed, since whether ``t`` should become
``Lam(x. App(t, x))`` depends on ``t``'s type. A theory whose laws include
one of the structures below decides them by normalization by evaluation
[@berger1991inverse]: a term is evaluated into a semantic domain and read
back at its type, which yields the beta-eta-long normal form. Computations
use Filinski's residualizing monad [@filinski2001normalization]: a
computation is either a returned value or a neutral computation bound to a
continuation, which validates the three monad laws and eta for the monad.

The structures are *recognized from the declared laws*, never from
constructor names. Each law is matched against the schemas below with the
constructors as unknowns, and a structure is used only when every one of
its laws is declared, since normalizing with an undeclared law would
identify terms the theory does not:

- functions: beta ``A(L(x. M[x]), N) = M[N]`` and eta ``L(x. A(F, x)) = F``;
- products: ``P(Q(A, B)) = A``, ``S(Q(A, B)) = B``, and surjective pairing
  ``Q(P(X), S(X)) = X``;
- a monad: ``B(R(A), x. K[x]) = K[A]``, ``B(M, x. R(x)) = M``, and
  ``B(B(M, x. K[x]), y. L[y]) = B(M, x. B(K[x], y. L[y]))``.

The type former of each structure is read from the typing judgment: the
type its introduction form's typing rule concludes. Types come from a
derivation of the term in that judgment, so the normalizer reads every
constant at the type its occurrence was given.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import didactic.api as dx

from quivers._values import OPAQUE_BY_IDENTITY, OPAQUE_BY_VALUE, ValueModel
from quivers.structural.theories.judgments import (
    Atom,
    ContextValue,
    Derivation,
    JudgmentSystem,
    VariablePattern,
)
from quivers.structural.patterns import (
    Metavariable,
    PatternApplication,
    PatternArgument,
    PatternVariable,
    UnificationProblem,
    from_term,
    render_pattern,
)
from quivers.structural.rewriting import Equation
from quivers.structural.signature import (
    BOUND_VAR,
    Signature,
    Term,
    TermArg,
    bound_var,
    variable_of,
)


class NormalizationError(ValueError):
    """A term cannot be normalized by evaluation."""


# ---------------------------------------------------------------------------
# structures


class FunctionStructure(dx.Model):
    """The constructors of a function type and its type former.

    Parameters
    ----------
    lam, app : str
        Abstraction and application.
    arrow : str
        The function type former, or ``""`` before it is read.
    """

    lam: str
    app: str
    arrow: str = ""


class ProductStructure(dx.Model):
    """The constructors of a product type and its type former.

    Parameters
    ----------
    pair, first, second : str
        Pairing and the projections.
    product : str
        The product type former, or ``""`` before it is read.
    """

    pair: str
    first: str
    second: str
    product: str = ""


class MonadStructure(dx.Model):
    """The constructors of a monad and its type former.

    Parameters
    ----------
    unit, bind : str
        The return and the bind of the monad.
    monad : str
        The computation type former, or ``""`` before it is read.
    """

    unit: str
    bind: str
    monad: str = ""


class TypeDirectedStructure(dx.Model):
    """The type-directed structures a theory's laws declare.

    Parameters
    ----------
    function : FunctionStructure or None
        Functions with beta and eta.
    product : ProductStructure or None
        Products with projections and surjective pairing.
    monad : MonadStructure or None
        A monad with its three laws.
    laws : tuple of str
        The names of the laws the structures account for.
    """

    function: FunctionStructure | None = None
    product: ProductStructure | None = None
    monad: MonadStructure | None = None
    laws: tuple[str, ...] = ()

    @property
    def empty(self) -> bool:
        """Whether no structure was found.

        Returns
        -------
        bool
            ``True`` when there is nothing to normalize by evaluation.
        """
        return self.function is None and self.product is None and self.monad is None


def _app(pattern: PatternArgument, arity: int) -> PatternApplication | None:
    """A constructor application of a given arity, or ``None``.

    Parameters
    ----------
    pattern : PatternArgument
        The pattern.
    arity : int
        The number of arguments.

    Returns
    -------
    PatternApplication or None
        The application.
    """
    if isinstance(pattern, PatternApplication) and len(pattern.args) == arity:
        return pattern
    return None


def _meta(pattern: PatternArgument, arity: int = 0) -> str | None:
    """The name of a metavariable applied to ``arity`` arguments, or ``None``.

    Parameters
    ----------
    pattern : PatternArgument
        The pattern.
    arity : int
        The number of arguments.

    Returns
    -------
    str or None
        Its name.
    """
    if isinstance(pattern, Metavariable) and len(pattern.args) == arity:
        return pattern.name
    return None


def _var(pattern: PatternArgument, index: int) -> bool:
    """Whether a pattern is the bound variable with an index.

    Parameters
    ----------
    pattern : PatternArgument
        The pattern.
    index : int
        The index.

    Returns
    -------
    bool
        ``True`` when it is.
    """
    return isinstance(pattern, PatternVariable) and pattern.index == index


def _applied_to(
    pattern: PatternArgument, name: str, argument: Callable[[PatternArgument], bool]
) -> bool:
    """Whether a pattern is ``name[a]`` with ``argument(a)`` true.

    Parameters
    ----------
    pattern : PatternArgument
        The pattern.
    name : str
        The metavariable.
    argument : Callable[[PatternArgument], bool]
        A test of its one argument.

    Returns
    -------
    bool
        ``True`` when it is.
    """
    return (
        isinstance(pattern, Metavariable)
        and pattern.name == name
        and len(pattern.args) == 1
        and bool(argument(pattern.args[0]))
    )


def _beta(left: PatternArgument, right: PatternArgument) -> tuple[str, str] | None:
    """Recognize ``A(L(x. M[x]), N) = M[N]``.

    Parameters
    ----------
    left, right : PatternArgument
        The sides.

    Returns
    -------
    tuple of str or None
        ``(L, A)``.
    """
    outer = _app(left, 2)
    if outer is None:
        return None
    lam = _app(outer.args[0], 1)
    argument = _meta(outer.args[1])
    if lam is None or argument is None:
        return None
    body = lam.args[0]
    if not isinstance(body, Metavariable) or not _applied_to(
        body, body.name, lambda a: _var(a, 0)
    ):
        return None
    if not _applied_to(right, body.name, lambda a: _meta(a) == argument):
        return None
    return lam.op, outer.op


def _eta(left: PatternArgument, right: PatternArgument) -> tuple[str, str] | None:
    """Recognize ``L(x. A(F, x)) = F``.

    Parameters
    ----------
    left, right : PatternArgument
        The sides.

    Returns
    -------
    tuple of str or None
        ``(L, A)``.
    """
    lam = _app(left, 1)
    if lam is None:
        return None
    inner = _app(lam.args[0], 2)
    function = _meta(right)
    if inner is None or function is None:
        return None
    if _meta(inner.args[0]) != function or not _var(inner.args[1], 0):
        return None
    return lam.op, inner.op


def _projection(
    left: PatternArgument, right: PatternArgument
) -> tuple[str, str, int] | None:
    """Recognize ``P(Q(A, B)) = A`` or ``= B``.

    Parameters
    ----------
    left, right : PatternArgument
        The sides.

    Returns
    -------
    tuple or None
        ``(P, Q, k)`` with ``k`` the component returned.
    """
    projection = _app(left, 1)
    if projection is None:
        return None
    pair = _app(projection.args[0], 2)
    if pair is None:
        return None
    one, two, result = _meta(pair.args[0]), _meta(pair.args[1]), _meta(right)
    if one is None or two is None or one == two or result is None:
        return None
    if result == one:
        return projection.op, pair.op, 0
    if result == two:
        return projection.op, pair.op, 1
    return None


def _surjective(
    left: PatternArgument, right: PatternArgument
) -> tuple[str, str, str] | None:
    """Recognize ``Q(P(X), S(X)) = X``.

    Parameters
    ----------
    left, right : PatternArgument
        The sides.

    Returns
    -------
    tuple of str or None
        ``(Q, P, S)``.
    """
    pair = _app(left, 2)
    whole = _meta(right)
    if pair is None or whole is None:
        return None
    first, second = _app(pair.args[0], 1), _app(pair.args[1], 1)
    if first is None or second is None or first.op == second.op:
        return None
    if _meta(first.args[0]) != whole or _meta(second.args[0]) != whole:
        return None
    return pair.op, first.op, second.op


def _left_unit(left: PatternArgument, right: PatternArgument) -> tuple[str, str] | None:
    """Recognize ``B(R(A), x. K[x]) = K[A]``.

    Parameters
    ----------
    left, right : PatternArgument
        The sides.

    Returns
    -------
    tuple of str or None
        ``(R, B)``.
    """
    bind = _app(left, 2)
    if bind is None:
        return None
    unit = _app(bind.args[0], 1)
    if unit is None:
        return None
    value = _meta(unit.args[0])
    continuation = bind.args[1]
    if value is None or not isinstance(continuation, Metavariable):
        return None
    if not _applied_to(continuation, continuation.name, lambda a: _var(a, 0)):
        return None
    if not _applied_to(right, continuation.name, lambda a: _meta(a) == value):
        return None
    return unit.op, bind.op


def _right_unit(
    left: PatternArgument, right: PatternArgument
) -> tuple[str, str] | None:
    """Recognize ``B(M, x. R(x)) = M``.

    Parameters
    ----------
    left, right : PatternArgument
        The sides.

    Returns
    -------
    tuple of str or None
        ``(R, B)``.
    """
    bind = _app(left, 2)
    if bind is None:
        return None
    computation = _meta(bind.args[0])
    unit = _app(bind.args[1], 1)
    if computation is None or unit is None or not _var(unit.args[0], 0):
        return None
    if _meta(right) != computation:
        return None
    return unit.op, bind.op


def _associative(left: PatternArgument, right: PatternArgument) -> str | None:
    """Recognize ``B(B(M, x. K[x]), y. L[y]) = B(M, x. B(K[x], y. L[y]))``.

    Parameters
    ----------
    left, right : PatternArgument
        The sides.

    Returns
    -------
    str or None
        ``B``.
    """
    outer = _app(left, 2)
    if outer is None:
        return None
    inner = _app(outer.args[0], 2)
    if inner is None or inner.op != outer.op:
        return None
    m = _meta(inner.args[0])
    k = inner.args[1]
    rest = outer.args[1]
    if (
        m is None
        or not isinstance(k, Metavariable)
        or not isinstance(rest, Metavariable)
    ):
        return None
    if not _applied_to(k, k.name, lambda a: _var(a, 0)):
        return None
    if not _applied_to(rest, rest.name, lambda a: _var(a, 0)):
        return None
    target = _app(right, 2)
    if target is None or target.op != outer.op or _meta(target.args[0]) != m:
        return None
    nested = _app(target.args[1], 2)
    if nested is None or nested.op != outer.op:
        return None
    if not _applied_to(nested.args[0], k.name, lambda a: _var(a, 0)):
        return None
    if not _applied_to(nested.args[1], rest.name, lambda a: _var(a, 0)):
        return None
    return outer.op


def recognize(laws: Sequence[Equation]) -> TypeDirectedStructure:
    """Find the complete type-directed structures among a theory's laws.

    Each law is tried in both orientations against each schema. A
    structure is returned only when every one of its laws is present and
    all of them agree on the constructors.

    Parameters
    ----------
    laws : Sequence of Equation
        The unoriented equations.

    Returns
    -------
    TypeDirectedStructure
        The structures and the laws they account for.
    """
    found: dict[str, list[tuple[str, tuple[str, ...]]]] = {}

    def note(kind: str, law: str, roles: tuple[str, ...]) -> None:
        """Record a recognized law.

        Parameters
        ----------
        kind : str
            The schema.
        law : str
            The law's name.
        roles : tuple of str
            The constructors it fixes.
        """
        found.setdefault(kind, []).append((law, roles))

    for law in laws:
        for left, right in ((law.left, law.right), (law.right, law.left)):
            if (roles := _beta(left, right)) is not None:
                note("beta", law.name, roles)
            if (roles := _eta(left, right)) is not None:
                note("eta", law.name, roles)
            if (projection := _projection(left, right)) is not None:
                note(
                    f"proj{projection[2]}",
                    law.name,
                    (projection[0], projection[1]),
                )
            if (pairing := _surjective(left, right)) is not None:
                note("surjective", law.name, pairing)
            if (roles := _left_unit(left, right)) is not None:
                note("left_unit", law.name, roles)
            if (roles := _right_unit(left, right)) is not None:
                note("right_unit", law.name, roles)
            if (bind := _associative(left, right)) is not None:
                note("assoc", law.name, (bind,))
    used: list[str] = []
    function: FunctionStructure | None = None
    for beta_law, (lam, app) in found.get("beta", ()):
        for eta_law, roles in found.get("eta", ()):
            if roles == (lam, app):
                function = FunctionStructure(lam=lam, app=app)
                used += [beta_law, eta_law]
                break
        if function is not None:
            break
    product: ProductStructure | None = None
    for pair_law, (pair, first, second) in found.get("surjective", ()):
        first_law = next(
            (n for n, r in found.get("proj0", ()) if r == (first, pair)), None
        )
        second_law = next(
            (n for n, r in found.get("proj1", ()) if r == (second, pair)), None
        )
        if first_law is not None and second_law is not None:
            product = ProductStructure(pair=pair, first=first, second=second)
            used += [pair_law, first_law, second_law]
            break
    monad: MonadStructure | None = None
    for left_law, (unit, bind) in found.get("left_unit", ()):
        right_law = next(
            (n for n, r in found.get("right_unit", ()) if r == (unit, bind)), None
        )
        assoc_law = next((n for n, r in found.get("assoc", ()) if r == (bind,)), None)
        if right_law is not None and assoc_law is not None:
            monad = MonadStructure(unit=unit, bind=bind)
            used += [left_law, right_law, assoc_law]
            break
    return TypeDirectedStructure(
        function=function,
        product=product,
        monad=monad,
        laws=tuple(dict.fromkeys(used)),
    )


def attach_types(
    structure: TypeDirectedStructure, system: JudgmentSystem, judgment: str
) -> TypeDirectedStructure:
    """Read each structure's type former from the typing judgment's rules.

    The type former of a structure is the head of the type the typing rule
    of its introduction form concludes: abstraction for functions, pairing
    for products, and return for the monad.

    Parameters
    ----------
    structure : TypeDirectedStructure
        The recognized structure.
    system : JudgmentSystem
        The judgments.
    judgment : str
        The typing judgment.

    Returns
    -------
    TypeDirectedStructure
        The structure with its type formers.

    Raises
    ------
    NormalizationError
        If an introduction form has no typing rule, or rules that conclude
        different type formers.
    """

    def former(constructor: str) -> str:
        """The type former a constructor's typing rule concludes.

        Parameters
        ----------
        constructor : str
            The introduction form.

        Returns
        -------
        str
            The head of the concluded type.

        Raises
        ------
        NormalizationError
            If it is missing or ambiguous.
        """
        form = system.forms[judgment]
        scoped = system.scoped_position(form)
        outputs = [i for i, a in enumerate(form.arguments) if a.mode == "out"]
        heads: set[str] = set()
        for rule in system.rules:
            conclusion: Atom = rule.conclusion
            if conclusion.judgment != judgment or scoped is None:
                continue
            term = conclusion.arguments[scoped]
            if isinstance(term, VariablePattern) or not isinstance(
                term, PatternApplication
            ):
                continue
            if term.op != constructor:
                continue
            for position in outputs:
                value = conclusion.arguments[position]
                if isinstance(value, PatternApplication):
                    heads.add(value.op)
        if len(heads) != 1:
            raise NormalizationError(
                f"the typing rules of {constructor!r} in {judgment} conclude "
                f"{sorted(heads) or 'no type former'}; normalization by evaluation "
                "needs exactly one"
            )
        return heads.pop()

    return structure.with_(
        function=(
            structure.function.with_(arrow=former(structure.function.lam))
            if structure.function is not None
            else None
        ),
        product=(
            structure.product.with_(product=former(structure.product.pair))
            if structure.product is not None
            else None
        ),
        monad=(
            structure.monad.with_(monad=former(structure.monad.unit))
            if structure.monad is not None
            else None
        ),
    )


# ---------------------------------------------------------------------------
# the semantic domain


class Residual(ValueModel):
    """Syntax as a function of the depth it is placed at (de Bruijn levels).

    The depth counts the variables of the sort the typing judgment scopes,
    the only sort a value binds.

    Parameters
    ----------
    at : Callable[[int], Term]
        The term at each depth.
    """

    at: Callable[[int], Term] = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)


class SemanticFunction(ValueModel):
    """The value of a term of function type.

    Parameters
    ----------
    apply : Callable
        Application to a value.
    """

    apply: Callable[[SemanticValue], SemanticValue] = dx.field(
        opaque=True, extras=OPAQUE_BY_IDENTITY
    )


class SemanticPair(ValueModel):
    """The value of a term of product type.

    Parameters
    ----------
    first, second : SemanticValue
        The components.
    """

    first: SemanticValue = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    second: SemanticValue = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)


class Returned(ValueModel):
    """A computation that returns a value.

    Parameters
    ----------
    value : SemanticValue
        The value.
    """

    value: SemanticValue = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)


class Pending(ValueModel):
    """A neutral computation bound to a continuation: Filinski's residual bind.

    Parameters
    ----------
    computation : Residual
        The neutral computation.
    result : Term
        The type of the value it returns.
    then : Callable
        The rest of the computation, given that value.
    """

    computation: Residual = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    result: Term = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    then: Callable[[SemanticValue], SemanticComputation] = dx.field(
        opaque=True, extras=OPAQUE_BY_IDENTITY
    )


type SemanticComputation = Returned | Pending
"""The value of a term of computation type."""

type SemanticValue = Residual | SemanticFunction | SemanticPair | Returned | Pending
"""A semantic value."""


def _bind(
    computation: SemanticValue,
    then: Callable[[SemanticValue], SemanticValue],
) -> SemanticComputation:
    """Bind in the residualizing monad, which validates the monad laws.

    Parameters
    ----------
    computation : SemanticValue
        The first computation.
    then : Callable
        The continuation.

    Returns
    -------
    SemanticComputation
        The bound computation.

    Raises
    ------
    NormalizationError
        If either is not a computation.
    """
    if isinstance(computation, Returned):
        result = then(computation.value)
        if not isinstance(result, Returned | Pending):
            raise NormalizationError("a bind's continuation is not a computation")
        return result
    if isinstance(computation, Pending):
        previous = computation.then
        return Pending(
            computation=computation.computation,
            result=computation.result,
            then=lambda value: _bind(previous(value), then),
        )
    raise NormalizationError("a bind's first argument is not a computation")


# ---------------------------------------------------------------------------
# the normalizer


class Normalizer:
    """Normalization by evaluation over a signature's typing judgment.

    Parameters
    ----------
    signature : Signature
        The signature.
    structure : TypeDirectedStructure
        The recognized structures with their type formers.
    system : JudgmentSystem
        The judgments.
    judgment : str
        The typing judgment: a context, the scoped term, and one output
        type.

    Raises
    ------
    NormalizationError
        If the judgment does not have that shape.
    """

    def __init__(
        self,
        signature: Signature,
        structure: TypeDirectedStructure,
        system: JudgmentSystem,
        judgment: str,
    ) -> None:
        form = system.forms.get(judgment)
        if form is None:
            raise NormalizationError(f"judgment {judgment!r} is not declared")
        modes = [a.mode for a in form.arguments]
        if (
            len(form.arguments) != 3
            or not form.arguments[0].context
            or modes != ["in", "in", "out"]
        ):
            raise NormalizationError(
                f"judgment {judgment!r} is not a typing judgment "
                "(ctx : Context[T] in, t : S in, ty : T out)"
            )
        self.signature = signature
        self.structure = structure
        self.system = system
        self.judgment = judgment
        self.sort = form.arguments[1].sort
        roles: dict[str, str] = {}
        if structure.function is not None:
            roles[structure.function.lam] = "lam"
            roles[structure.function.app] = "app"
        if structure.product is not None:
            roles[structure.product.pair] = "pair"
            roles[structure.product.first] = "first"
            roles[structure.product.second] = "second"
        if structure.monad is not None:
            roles[structure.monad.unit] = "unit"
            roles[structure.monad.bind] = "bind"
        self.roles = roles

    # -- entry points ----------------------------------------------------

    def derive(
        self, term: Term, context: Sequence[Term] = ()
    ) -> tuple[Derivation, UnificationProblem]:
        """The unique typing derivation of a term.

        Parameters
        ----------
        term : Term
            The term.
        context : Sequence of Term
            The types of its free variables, outermost first.

        Returns
        -------
        tuple of Derivation and UnificationProblem
            The derivation and the solution of its type variables.

        Raises
        ------
        NormalizationError
            If the term has no typing or more than one.
        """
        goal = self.system.goal(
            self.judgment,
            ContextValue(entries=tuple(from_term(t) for t in context)),
            term,
            None,
        )
        found = self.system.derivations(goal, limit=2)
        if len(found) > 1:
            raise NormalizationError(
                "normalization by evaluation needs a unique typing, and the "
                "term has several"
            )
        return next(iter(found))

    def normalize(self, term: Term, context: Sequence[Term] = ()) -> Term:
        """The beta-eta-long normal form of a term at its principal type.

        Parameters
        ----------
        term : Term
            The term.
        context : Sequence of Term
            The types of its free variables, outermost first.

        Returns
        -------
        Term
            Its normal form.
        """
        derivation, problem = self.derive(term, context)
        type_ = self._type(derivation, problem)
        environment = tuple(
            self.reflect(_variable_at_level(self.sort, level), t)
            for level, t in enumerate(context)
        )
        value = self.evaluate(derivation, problem, environment)
        return self.reify(value, type_, len(context))

    def equal_modulo(
        self, left: Term, right: Term, context: Sequence[Term] = ()
    ) -> bool:
        """Whether two terms are equal modulo the type-directed laws.

        Both are normalized at their unified principal type.

        Parameters
        ----------
        left, right : Term
            The terms.
        context : Sequence of Term
            The types of their free variables.

        Returns
        -------
        bool
            ``True`` when their types unify and their normal forms agree.
        """
        one, one_problem = self.derive(left, context)
        two, two_problem = self.derive(right, context)
        left_type = one_problem.full(one.goal.arguments[2])
        right_type = two_problem.full(two.goal.arguments[2])
        problem = UnificationProblem(self.signature, {})
        if not problem.unify(left_type, right_type):
            return False
        common_type = problem.full(left_type)
        _require_data(common_type, self.signature)
        common = _ground(common_type)
        environment = tuple(
            self.reflect(_variable_at_level(self.sort, level), t)
            for level, t in enumerate(context)
        )
        depth = len(context)
        return self.reify(
            self.evaluate(one, one_problem, environment), common, depth
        ) == self.reify(self.evaluate(two, two_problem, environment), common, depth)

    # -- evaluation ------------------------------------------------------

    def _type(self, derivation: Derivation, problem: UnificationProblem) -> Term:
        """The type a derivation concludes, its free variables made opaque.

        Parameters
        ----------
        derivation : Derivation
            The derivation.
        problem : UnificationProblem
            The solution of its variables.

        Returns
        -------
        Term
            The type.
        """
        return _ground(problem.full(derivation.goal.arguments[2]))

    def evaluate(
        self,
        derivation: Derivation,
        problem: UnificationProblem,
        environment: tuple[SemanticValue, ...],
    ) -> SemanticValue:
        """Evaluate a typed term into the semantic domain.

        Parameters
        ----------
        derivation : Derivation
            The term's typing derivation, which follows its structure.
        problem : UnificationProblem
            The solution of its type variables.
        environment : tuple of SemanticValue
            The values of its free variables, outermost first.

        Returns
        -------
        SemanticValue
            Its value.

        Raises
        ------
        NormalizationError
            If a non-structural constructor binds variables, or a variable
            is outside the environment.
        """
        term = derivation.goal.arguments[1]
        assert isinstance(term, Term)
        if term.op == BOUND_VAR:
            _, index = variable_of(term)
            if not 0 <= index < len(environment):
                raise NormalizationError(
                    f"variable {index} is outside an environment of {len(environment)}"
                )
            return environment[-1 - index]
        role = self.roles.get(term.op)
        premises = [p for p in derivation.premises if p.goal.judgment == self.judgment]
        if role == "lam":
            (body,) = premises
            return SemanticFunction(
                apply=lambda value: self.evaluate(body, problem, (*environment, value))
            )
        if role == "app":
            function, argument = premises
            applied = self.evaluate(function, problem, environment)
            if not isinstance(applied, SemanticFunction):
                raise NormalizationError("an application of a non-function value")
            return applied.apply(self.evaluate(argument, problem, environment))
        if role == "pair":
            first, second = premises
            return SemanticPair(
                first=self.evaluate(first, problem, environment),
                second=self.evaluate(second, problem, environment),
            )
        if role in ("first", "second"):
            (pair,) = premises
            value = self.evaluate(pair, problem, environment)
            if not isinstance(value, SemanticPair):
                raise NormalizationError("a projection of a non-pair value")
            return value.first if role == "first" else value.second
        if role == "unit":
            (value,) = premises
            return Returned(value=self.evaluate(value, problem, environment))
        if role == "bind":
            computation, continuation = premises
            return _bind(
                self.evaluate(computation, problem, environment),
                lambda value: self.evaluate(
                    continuation, problem, (*environment, value)
                ),
            )
        return self._neutral(term, derivation, problem, environment)

    def _neutral(
        self,
        term: Term,
        derivation: Derivation,
        problem: UnificationProblem,
        environment: tuple[SemanticValue, ...],
    ) -> SemanticValue:
        """Reflect a non-structural constructor application at its type.

        Its object arguments are normalized at the types their premises
        give them, in the order the derivation lists them.

        Parameters
        ----------
        term : Term
            The application.
        derivation : Derivation
            Its derivation.
        problem : UnificationProblem
            The solution of its type variables.
        environment : tuple of SemanticValue
            The values of the free variables.

        Returns
        -------
        SemanticValue
            The reflected value.

        Raises
        ------
        NormalizationError
            If the constructor binds variables or its object arguments do
            not match the derivation's premises.
        """
        constructor = self.signature.constructor(term.op)
        if constructor.binds_variables:
            raise NormalizationError(
                f"{term.op!r} binds variables but is not part of a recognized "
                "structure, so it cannot be read back"
            )
        premises = [p for p in derivation.premises if p.goal.judgment == self.judgment]
        objects = [a for a in term.args if isinstance(a, Term)]
        if len(objects) != len(premises):
            raise NormalizationError(
                f"the typing derivation of {term.op!r} does not follow its arguments"
            )
        parts: list[tuple[SemanticValue, Term] | TermArg] = []
        iterator = iter(premises)
        for argument in term.args:
            if isinstance(argument, Term):
                premise = next(iterator)
                parts.append(
                    (
                        self.evaluate(premise, problem, environment),
                        self._type(premise, problem),
                    )
                )
            else:
                parts.append(argument)
        type_ = self._type(derivation, problem)

        def at(depth: int) -> Term:
            """The application with normal arguments at a depth.

            Parameters
            ----------
            depth : int
                The depth.

            Returns
            -------
            Term
                The term.
            """
            built: list[TermArg] = []
            for part in parts:
                if isinstance(part, tuple):
                    value, part_type = part
                    built.append(self.reify(value, part_type, depth))
                else:
                    built.append(part)
            return Term(op=term.op, args=tuple(built))

        return self.reflect(Residual(at=at), type_)

    # -- reading back ----------------------------------------------------

    def reify(self, value: SemanticValue, type_: Term, depth: int) -> Term:
        """Read a value back as a normal term at a type.

        Parameters
        ----------
        value : SemanticValue
            The value.
        type_ : Term
            Its type.
        depth : int
            The number of variables in scope.

        Returns
        -------
        Term
            The beta-eta-long normal form.

        Raises
        ------
        NormalizationError
            If the value does not fit the type.
        """
        function = self.structure.function
        product = self.structure.product
        monad = self.structure.monad
        if function is not None and type_.op == function.arrow:
            domain, codomain = _two(type_)
            if not isinstance(value, SemanticFunction):
                raise NormalizationError("a function type holds a non-function value")
            argument = self.reflect(_variable_at_level(self.sort, depth), domain)
            body = self.reify(value.apply(argument), codomain, depth + 1)
            return Term(op=function.lam, args=(body,))
        if product is not None and type_.op == product.product:
            left, right = _two(type_)
            if not isinstance(value, SemanticPair):
                raise NormalizationError("a product type holds a non-pair value")
            return Term(
                op=product.pair,
                args=(
                    self.reify(value.first, left, depth),
                    self.reify(value.second, right, depth),
                ),
            )
        if monad is not None and type_.op == monad.monad:
            (inner,) = type_.args
            assert isinstance(inner, Term)
            if isinstance(value, Returned):
                return Term(
                    op=monad.unit, args=(self.reify(value.value, inner, depth),)
                )
            if isinstance(value, Pending):
                bound = self.reflect(_variable_at_level(self.sort, depth), value.result)
                rest = value.then(bound)
                return Term(
                    op=monad.bind,
                    args=(
                        value.computation.at(depth),
                        self.reify(rest, type_, depth + 1),
                    ),
                )
            raise NormalizationError("a computation type holds a non-computation value")
        if not isinstance(value, Residual):
            raise NormalizationError(
                f"a value of opaque type {type_.op!r} is not neutral"
            )
        return value.at(depth)

    def reflect(self, neutral: Residual, type_: Term) -> SemanticValue:
        """Turn a neutral term into a value at a type, eta-expanding it.

        Parameters
        ----------
        neutral : Residual
            The neutral term.
        type_ : Term
            Its type.

        Returns
        -------
        SemanticValue
            Its value.
        """
        function = self.structure.function
        product = self.structure.product
        monad = self.structure.monad
        if function is not None and type_.op == function.arrow:
            domain, codomain = _two(type_)
            app = function.app

            def apply(argument: SemanticValue) -> SemanticValue:
                """Apply the neutral function to a value.

                Parameters
                ----------
                argument : SemanticValue
                    The value.

                Returns
                -------
                SemanticValue
                    The reflected application.
                """
                return self.reflect(
                    Residual(
                        at=lambda depth: Term(
                            op=app,
                            args=(
                                neutral.at(depth),
                                self.reify(argument, domain, depth),
                            ),
                        )
                    ),
                    codomain,
                )

            return SemanticFunction(apply=apply)
        if product is not None and type_.op == product.product:
            left, right = _two(type_)
            first, second = product.first, product.second
            return SemanticPair(
                first=self.reflect(
                    Residual(
                        at=lambda depth: Term(op=first, args=(neutral.at(depth),))
                    ),
                    left,
                ),
                second=self.reflect(
                    Residual(
                        at=lambda depth: Term(op=second, args=(neutral.at(depth),))
                    ),
                    right,
                ),
            )
        if monad is not None and type_.op == monad.monad:
            (inner,) = type_.args
            assert isinstance(inner, Term)
            return Pending(computation=neutral, result=inner, then=_returned)
        return neutral


def _returned(value: SemanticValue) -> SemanticComputation:
    """Return a value: the unit of the residualizing monad.

    Parameters
    ----------
    value : SemanticValue
        The value.

    Returns
    -------
    SemanticComputation
        ``Returned(value)``.
    """
    return Returned(value=value)


def _two(type_: Term) -> tuple[Term, Term]:
    """The two arguments of a binary type former.

    Parameters
    ----------
    type_ : Term
        The type.

    Returns
    -------
    tuple of Term
        Its arguments.

    Raises
    ------
    NormalizationError
        If it does not have two type arguments.
    """
    if len(type_.args) != 2:
        raise NormalizationError(f"type former {type_.op!r} takes two types")
    left, right = type_.args
    if not isinstance(left, Term) or not isinstance(right, Term):
        raise NormalizationError(f"type former {type_.op!r} takes two types")
    return left, right


def _variable_at_level(sort: str, level: int) -> Residual:
    """The variable bound at a level, as residual syntax.

    Parameters
    ----------
    sort : str
        The variable's sort.
    level : int
        The de Bruijn level.

    Returns
    -------
    Residual
        ``BoundVar(sort, depth - 1 - level)`` at each depth.
    """
    return Residual(at=lambda depth: bound_var(sort, depth - 1 - level))


OPAQUE_TYPE = "?type"
"""The constructor an unsolved type variable is read as: an opaque base type."""


def _require_data(pattern: PatternArgument, signature: Signature) -> None:
    """Refuse a type with an undetermined data value.

    An unsolved type variable is read as an opaque base type, but a data
    value of a type, such as the name of a base type, has no such reading.

    Parameters
    ----------
    pattern : PatternArgument
        The type.
    signature : Signature
        Its signature.

    Raises
    ------
    NormalizationError
        If a data position of the type holds an unsolved variable.
    """
    if not isinstance(pattern, PatternApplication):
        return
    constructor = signature.constructor(pattern.op)
    for sort, argument in zip(constructor.domain, pattern.args, strict=True):
        if signature.sorts[sort].kind == "data" and isinstance(argument, Metavariable):
            raise NormalizationError(
                f"the type {render_pattern(pattern, signature)} has an undetermined "
                f"data value {argument.name!r} of sort {sort!r}"
            )
        _require_data(argument, signature)


def _ground(pattern: PatternArgument) -> Term:
    """A solved type, its unsolved variables read as opaque base types.

    Parameters
    ----------
    pattern : PatternArgument
        The type.

    Returns
    -------
    Term
        The term.
    """
    if isinstance(pattern, Metavariable):
        return Term(op=OPAQUE_TYPE, args=(pattern.name,))
    if isinstance(pattern, PatternApplication):
        return Term(
            op=pattern.op,
            args=tuple(
                _ground(a)
                if isinstance(a, PatternApplication | Metavariable | PatternVariable)
                else a
                for a in pattern.args
            ),
        )
    raise NormalizationError("a type contains a bound variable")


__all__ = [
    "OPAQUE_TYPE",
    "FunctionStructure",
    "MonadStructure",
    "NormalizationError",
    "Normalizer",
    "Pending",
    "ProductStructure",
    "Residual",
    "Returned",
    "SemanticFunction",
    "SemanticPair",
    "TypeDirectedStructure",
    "attach_types",
    "recognize",
]
