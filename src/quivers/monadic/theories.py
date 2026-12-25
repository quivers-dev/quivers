"""Theories of the typeclass hierarchy, composed by colimit.

Each typeclass of [`quivers.monadic.typeclasses`][quivers.monadic.typeclasses]
has a `TypeclassTheory` here: the sorts, operations, and laws the class
introduces, and the classes it extends. `TypeclassTheory.composition`
builds the class's panproto theory as the
[colimit](https://ncatlab.org/nlab/show/colimit) of a diagram with one
node per class in its extension closure, holding that class's own laws
over its closure's signature, and one node per extended class, holding
that class's signature without laws. Each extension is the span of
[theory inclusions](https://ncatlab.org/nlab/show/morphism+of+theories)
from the parent's signature into the parent and into the child, so the
two are glued along exactly what the parent's closure declares. The
colimit is computed by panproto's engine through
[`quivers.gat`][quivers.gat] in explicit-identity mode, so two classes
share a symbol only when the extension edges relate it, and the
composition's provenance records which class declared each law.
``ThMonadPlus``, for instance, is the colimit of ``ThMonad`` and
``ThAlternative`` glued along ``ThApplicative``, and its provenance sends
each applicative law to the node ``ThApplicative``.

The laws are stated first-order in one universe sort ``U``, in the
combinatory style: functions are elements of ``U``, ``app(f, x)``
applies one, and ``id()``, ``dot()`` (curried composition) and
``applyto(y)`` (the section ``λf. f y``) are combinators with their
defining equations in `ThCombinators`. A law that binds a variable under
a lambda is stated with a combinator that names the lambda, given by
its own defining equation: ``kleisli(k, h)`` for ``λx. bind(k x, h)``,
``unit()`` for ``pure`` as a function, ``liftfn()`` for ``lift`` as a
function.

What the encoding states:

- `ThFunctor`: ``fmap`` with the identity and composition laws.
- `ThApplicative`: ``pure`` and ``apply`` with the identity,
  homomorphism, interchange, and composition laws, and the coherence
  ``fmap(f, v) = apply(pure(f), v)``.
- `ThMonad`: ``bind`` with the left unit, right unit, and associativity
  laws, and ``join`` defined as ``bind(mm, id())``.
- `ThAlternative`: ``empty`` and ``alt`` with the monoid laws.
- `ThMonadPlus`: the left zero law ``bind(empty(), k) = empty()``.
- `ThMonadTrans`: ``lift`` with its two laws, between an inner monad
  (``pure_inner``, ``bind_inner``) and the transformed one
  (``pure_outer``, ``bind_outer``); the monad laws of each are those of
  `ThMonad` along a view, and are not restated.
- `ThFoldable`: ``foldr``, which has no laws of its own.
- `ThTraversable`: ``traverse`` at the identity applicative, with the
  identity law and the coherence of ``traverse`` with ``fmap``. The
  naturality and composition laws quantify over applicative
  transformations and composite applicatives, which a signature with
  one universe sort cannot range over; they are not encoded.

The encoding is untyped: one sort holds plain values, functions, and
values in context alike, so a model may interpret terms the typed
reading would reject. The laws are equations every lawful instance
satisfies under the evident interpretation; registering an instance
does not check them.

The arrow tower in [`quivers.arrows.theories`][quivers.arrows.theories]
is built the same way.
"""

from __future__ import annotations

import functools

import didactic.api as dx
import panproto

from quivers.gat import (
    ComposedTheory,
    CompositionRefused,
    DiagramEdge,
    NameClash,
    SymbolRef,
    compose_diagram,
    composed_theory,
    inclusion_by_names,
)

UNIVERSE = "U"
"""The one sort of the combinatory encoding."""


class Parameter(dx.Model):
    """One input of an operation.

    Parameters
    ----------
    name : str
        The parameter's name, which equations may use as a variable.
    sort : str
        Its sort.
    """

    name: str
    sort: str = UNIVERSE


class OperationDecl(dx.Model):
    """An operation a typeclass theory declares.

    Parameters
    ----------
    name : str
        The operation's name.
    inputs : tuple of Parameter
        Its inputs.
    output : str
        Its output sort.
    """

    name: str
    inputs: tuple[Parameter, ...] = ()
    output: str = UNIVERSE

    def signature(self) -> str:
        """Render as ``name : (p : S), ... -> T``, or ``name : T`` with no inputs.

        Returns
        -------
        str
            The signature, in the surface form of a theory operation.
        """
        if not self.inputs:
            return f"{self.name} : {self.output}"
        inputs = ", ".join(f"({p.name} : {p.sort})" for p in self.inputs)
        return f"{self.name} : {inputs} -> {self.output}"


class LawDecl(dx.Model):
    """A law a typeclass theory declares, as an equation between terms.

    Parameters
    ----------
    name : str
        The law's name.
    lhs : str
        The left-hand side, in the theory-DSL term syntax.
    rhs : str
        The right-hand side.
    """

    name: str
    lhs: str
    rhs: str

    def statement(self) -> str:
        """Render as ``lhs = rhs``.

        Returns
        -------
        str
            The equation.
        """
        return f"{self.lhs} = {self.rhs}"


class TypeclassTheory(dx.Model):
    """The sorts, operations, and laws one typeclass introduces, and what it extends.

    Parameters
    ----------
    name : str
        The theory's name (e.g. ``"ThFunctor"``), also its node label in
        compositions; it contains neither ``.`` nor ``#``.
    sorts : tuple of str
        The sorts the class introduces.
    operations : tuple of OperationDecl
        The operations the class introduces.
    equations : tuple of LawDecl
        The laws the class introduces.
    extends : tuple of TypeclassTheory
        The classes it extends.
    """

    name: str
    sorts: tuple[str, ...] = ()
    operations: tuple[OperationDecl, ...] = ()
    equations: tuple[LawDecl, ...] = ()
    extends: tuple[TypeclassTheory, ...] = ()

    def closure(self) -> tuple[TypeclassTheory, ...]:
        """This class and every class it extends, transitively.

        Returns
        -------
        tuple of TypeclassTheory
            Each class once, ancestors before descendants, in the order
            of a depth-first walk of ``extends``.

        Raises
        ------
        ValueError
            If two different classes of the closure share a name.
        """
        return _closure(self)

    def local_theory(self) -> panproto.Theory:
        """This class's own laws over its closure's signature.

        Returns
        -------
        panproto.Theory
            A theory named after the class whose sorts and operations
            are those every class of its closure declares, and whose
            equations are this class's laws alone.

        Raises
        ------
        CompositionRefused
            If two classes of the closure declare the same name, which
            would identify symbols no extension relates.
        """
        return _local_theory(self)

    def composition(self) -> ComposedTheory:
        """The class's theory as the colimit of its extension diagram.

        Returns
        -------
        ComposedTheory
            The colimit, with one inclusion per class of the closure and
            provenance naming the class that declared each law.

        Raises
        ------
        CompositionRefused
            If panproto refuses the diagram.
        """
        return _composition(self)

    def theory(self) -> panproto.Theory:
        """The class's composed theory.

        Returns
        -------
        panproto.Theory
            The colimit's theory.
        """
        return composed_theory(self.composition())


def _closure(spec: TypeclassTheory) -> tuple[TypeclassTheory, ...]:
    """The extension closure of a class, ancestors first.

    Parameters
    ----------
    spec : TypeclassTheory
        The class.

    Returns
    -------
    tuple of TypeclassTheory
        Each class once.

    Raises
    ------
    ValueError
        If two different classes share a name.
    """
    seen: dict[str, TypeclassTheory] = {}

    def visit(node: TypeclassTheory) -> None:
        """Add a class after its ancestors.

        Parameters
        ----------
        node : TypeclassTheory
            The class.

        Raises
        ------
        ValueError
            If a different class with the same name was already added.
        """
        if node.name in seen:
            if seen[node.name] != node:
                raise ValueError(f"two different classes are named {node.name!r}")
            return
        for parent in node.extends:
            visit(parent)
        seen[node.name] = node

    visit(spec)
    return tuple(seen.values())


@functools.cache
def _local_theory(spec: TypeclassTheory) -> panproto.Theory:
    """Build a class's local theory.

    Parameters
    ----------
    spec : TypeclassTheory
        The class.

    Returns
    -------
    panproto.Theory
        The class's laws over its closure's signature.

    Raises
    ------
    CompositionRefused
        If two classes of the closure declare the same name.
    """
    return _closure_theory(spec, spec.name, spec.equations)


@functools.cache
def _signature_theory(spec: TypeclassTheory) -> panproto.Theory:
    """Build the signature a class offers the classes that extend it.

    Parameters
    ----------
    spec : TypeclassTheory
        The class.

    Returns
    -------
    panproto.Theory
        The sorts and operations of the class's closure, without laws.

    Raises
    ------
    CompositionRefused
        If two classes of the closure declare the same name.
    """
    return _closure_theory(spec, _signature_label(spec), ())


def _signature_label(spec: TypeclassTheory) -> str:
    """The label and theory name of a class's signature node.

    Parameters
    ----------
    spec : TypeclassTheory
        The class.

    Returns
    -------
    str
        ``"<class>Signature"``.
    """
    return f"{spec.name}Signature"


def _closure_theory(
    spec: TypeclassTheory, name: str, laws: tuple[LawDecl, ...]
) -> panproto.Theory:
    """A theory over a class's closure signature with the given laws.

    Parameters
    ----------
    spec : TypeclassTheory
        The class whose closure gives the signature.
    name : str
        The theory's name.
    laws : tuple of LawDecl
        Its equations.

    Returns
    -------
    panproto.Theory
        The theory.

    Raises
    ------
    CompositionRefused
        If two classes of the closure declare the same name.
    """
    declared: dict[tuple[str, str], str] = {}
    builder = panproto.TheoryBuilder(name)
    for node in _closure(spec):
        for sort in node.sorts:
            _claim(declared, "sort", sort, node.name)
            builder.sort(sort)
        for op in node.operations:
            _claim(declared, "op", op.name, node.name)
            builder.op(
                op.name,
                [p.sort for p in op.inputs],
                op.output,
                input_names=[p.name for p in op.inputs],
            )
    for law in laws:
        builder.eq(law.name, law.lhs, law.rhs)
    return builder.build()


def _claim(
    declared: dict[tuple[str, str], str], kind: str, name: str, owner: str
) -> None:
    """Record which class declares a symbol, refusing a second declarer.

    Parameters
    ----------
    declared : dict
        The declarer of each ``(kind, name)`` so far.
    kind : str
        ``"sort"`` or ``"op"``.
    name : str
        The symbol.
    owner : str
        The class declaring it.

    Raises
    ------
    CompositionRefused
        If another class already declares the symbol.
    """
    key = (kind, name)
    previous = declared.get(key)
    if previous is not None and previous != owner:
        conflict = NameClash(
            symbol_kind="sort" if kind == "sort" else "op",
            name=name,
            classes=(
                (SymbolRef(node=previous, name=name),),
                (SymbolRef(node=owner, name=name),),
            ),
        )
        raise CompositionRefused(
            conflict,
            f"{kind} `{name}` is declared by both {previous} and {owner}, "
            "and no extension relates the two",
        )
    declared[key] = owner


@functools.cache
def _composition(spec: TypeclassTheory) -> ComposedTheory:
    """Compose a class's extension diagram.

    The diagram has a node per class of the closure, holding the class's
    own laws over its closure's signature, and a node per extended class
    holding that class's closure signature without laws. Each extension
    ``P <- X`` is the span ``L_P <- Sig_P -> L_X`` of inclusions, so the
    classes are glued along exactly the signature ``P`` offers, and every
    law enters the colimit once, from the class that declared it.

    Parameters
    ----------
    spec : TypeclassTheory
        The class.

    Returns
    -------
    ComposedTheory
        The colimit.

    Raises
    ------
    CompositionRefused
        If panproto refuses the diagram.
    """
    closure = _closure(spec)
    nodes: dict[str, panproto.Theory] = {
        node.name: _local_theory(node) for node in closure
    }
    extended = [node for node in closure if any(node in c.extends for c in closure)]
    for parent in extended:
        nodes[_signature_label(parent)] = _signature_theory(parent)
    edges: list[DiagramEdge] = []
    for parent in extended:
        label = _signature_label(parent)
        signature = nodes[label]
        targets = [parent] + [node for node in closure if parent in node.extends]
        edges.extend(
            DiagramEdge(
                source=label,
                target=target.name,
                morphism=inclusion_by_names(
                    signature, target.name, f"{label}_into_{target.name}"
                ),
            )
            for target in targets
        )
    return compose_diagram(
        nodes,
        edges,
        result_name=spec.name,
        mode="explicit_identity",
        clash="reject",
    )


def operation(name: str, *inputs: str) -> OperationDecl:
    """An operation over the universe sort.

    Parameters
    ----------
    name : str
        The operation.
    *inputs : str
        Its parameter names, each of the universe sort.

    Returns
    -------
    OperationDecl
        The declaration.
    """
    return OperationDecl(name=name, inputs=tuple(Parameter(name=p) for p in inputs))


def law(name: str, lhs: str, rhs: str) -> LawDecl:
    """A law.

    Parameters
    ----------
    name : str
        The law.
    lhs : str
        Its left-hand side.
    rhs : str
        Its right-hand side.

    Returns
    -------
    LawDecl
        The declaration.
    """
    return LawDecl(name=name, lhs=lhs, rhs=rhs)


ThCombinators = TypeclassTheory(
    name="ThCombinators",
    sorts=(UNIVERSE,),
    operations=(
        operation("app", "f", "x"),
        operation("id"),
        operation("dot"),
        operation("applyto", "y"),
    ),
    equations=(
        law("combinator_id", "app(id(), x)", "x"),
        law("combinator_dot", "app(app(app(dot(), g), f), x)", "app(g, app(f, x))"),
        law("combinator_applyto", "app(applyto(y), f)", "app(f, y)"),
    ),
)
"""The combinators every typeclass theory states its laws with."""

ThFunctor = TypeclassTheory(
    name="ThFunctor",
    operations=(operation("fmap", "f", "xs"),),
    equations=(
        law("functor_identity", "fmap(id(), xs)", "xs"),
        law(
            "functor_composition",
            "fmap(app(app(dot(), g), f), xs)",
            "fmap(g, fmap(f, xs))",
        ),
    ),
    extends=(ThCombinators,),
)
"""The theory of `Functor`."""

ThApplicative = TypeclassTheory(
    name="ThApplicative",
    operations=(operation("pure", "x"), operation("apply", "u", "v")),
    equations=(
        law("applicative_identity", "apply(pure(id()), v)", "v"),
        law("applicative_homomorphism", "apply(pure(f), pure(x))", "pure(app(f, x))"),
        law(
            "applicative_interchange", "apply(u, pure(y))", "apply(pure(applyto(y)), u)"
        ),
        law(
            "applicative_composition",
            "apply(apply(apply(pure(dot()), u), v), w)",
            "apply(u, apply(v, w))",
        ),
        law("applicative_fmap", "fmap(f, v)", "apply(pure(f), v)"),
    ),
    extends=(ThFunctor,),
)
"""The theory of `Applicative`."""

ThMonad = TypeclassTheory(
    name="ThMonad",
    operations=(
        operation("bind", "m", "k"),
        operation("unit"),
        operation("kleisli", "k", "h"),
        operation("join", "mm"),
    ),
    equations=(
        law("monad_left_unit", "bind(pure(x), k)", "app(k, x)"),
        law("monad_right_unit", "bind(m, unit())", "m"),
        law("monad_associativity", "bind(bind(m, k), h)", "bind(m, kleisli(k, h))"),
        law("monad_unit", "app(unit(), x)", "pure(x)"),
        law("monad_kleisli", "app(kleisli(k, h), x)", "bind(app(k, x), h)"),
        law("monad_join", "join(mm)", "bind(mm, id())"),
    ),
    extends=(ThApplicative,),
)
"""The theory of `Monad`."""

ThAlternative = TypeclassTheory(
    name="ThAlternative",
    operations=(operation("empty"), operation("alt", "x", "y")),
    equations=(
        law("alternative_left_identity", "alt(empty(), x)", "x"),
        law("alternative_right_identity", "alt(x, empty())", "x"),
        law("alternative_associativity", "alt(alt(x, y), z)", "alt(x, alt(y, z))"),
    ),
    extends=(ThApplicative,),
)
"""The theory of `Alternative`."""

ThMonadPlus = TypeclassTheory(
    name="ThMonadPlus",
    equations=(law("monadplus_left_zero", "bind(empty(), k)", "empty()"),),
    extends=(ThMonad, ThAlternative),
)
"""The theory of `MonadPlus`: `ThMonad` and `ThAlternative` glued along `ThApplicative`."""

ThMonadTrans = TypeclassTheory(
    name="ThMonadTrans",
    operations=(
        operation("pure_inner", "x"),
        operation("bind_inner", "m", "k"),
        operation("pure_outer", "x"),
        operation("bind_outer", "m", "k"),
        operation("lift", "m"),
        operation("liftfn"),
    ),
    equations=(
        law("trans_liftfn", "app(liftfn(), m)", "lift(m)"),
        law("trans_lift_pure", "lift(pure_inner(x))", "pure_outer(x)"),
        law(
            "trans_lift_bind",
            "lift(bind_inner(m, k))",
            "bind_outer(lift(m), app(app(dot(), liftfn()), k))",
        ),
    ),
    extends=(ThCombinators,),
)
"""The theory of `MonadTrans`."""

ThFoldable = TypeclassTheory(
    name="ThFoldable",
    operations=(operation("foldr", "f", "z", "t"),),
    extends=(ThCombinators,),
)
"""The theory of `Foldable`."""

ThTraversable = TypeclassTheory(
    name="ThTraversable",
    operations=(
        operation("traverse", "f", "t"),
        operation("ident", "x"),
        operation("identfn"),
        operation("runident", "i"),
    ),
    equations=(
        law("identity_constructor", "app(identfn(), x)", "ident(x)"),
        law("identity_run", "runident(ident(x))", "x"),
        law("traversable_identity", "traverse(identfn(), t)", "ident(t)"),
        law(
            "traversable_fmap",
            "fmap(f, t)",
            "runident(traverse(app(app(dot(), identfn()), f), t))",
        ),
    ),
    extends=(ThFunctor, ThFoldable),
)
"""The theory of `Traversable`: `ThFunctor` and `ThFoldable` glued along `ThCombinators`."""


__all__ = [
    "UNIVERSE",
    "LawDecl",
    "OperationDecl",
    "Parameter",
    "TypeclassTheory",
    "law",
    "operation",
    "ThCombinators",
    "ThFunctor",
    "ThApplicative",
    "ThMonad",
    "ThAlternative",
    "ThMonadPlus",
    "ThMonadTrans",
    "ThFoldable",
    "ThTraversable",
]
