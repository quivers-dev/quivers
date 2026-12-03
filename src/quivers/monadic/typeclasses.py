"""Haskell-style typeclass hierarchy for compositional effects.

This module defines the abstract interfaces that effect instances
implement. Each typeclass declares a set of operations that an
instance must provide; default derivations are supplied where
Haskell admits them. The class-extension lattice is:

    Functor
    ├── Applicative
    │   ├── Monad
    │   └── Alternative
    │       └── MonadPlus  (also extends Monad)
    └── Traversable      (also extends Foldable)

    Foldable

    MonadTrans   — orthogonal: lifts an inner monad through a stacked
                   transformer; not a sub-class of any of the above.

The [`quivers.stochastic.effect_lifts.class_directed_lifts`][quivers.stochastic.effect_lifts.class_directed_lifts]
schema-lifting machinery dispatches on which classes an effect
inhabits, never on the effect's identity, so user-defined effects
extend the framework automatically.

Each typeclass also has a theory in
[`quivers.monadic.theories`][quivers.monadic.theories], which states the
equations an instance is expected to satisfy. Class extension is realized
there as theory inclusion: a class's theory is the colimit, computed by
panproto, of a diagram of its own laws and those of every class it
extends, glued along the inclusions of their shared ancestors.
Registering an instance does not prove that its operations satisfy those
equations.

References
----------
For applicative programming, see [McBride and Paterson (2008)](<https://www.cambridge.org/core/journals/journal-of-functional-programming/article/applicative-programming-with-effects/C80616ACD5687ABDC86D2B341E83D298>); for arrows,
see [Hughes (2000)](<https://www.sciencedirect.com/science/article/pii/S0167642399000234>). Algebraic effects and handlers are illustrated in
[Bauer and Pretnar (2015)](<https://www.sciencedirect.com/science/article/pii/S2352220814000194>). Their use in natural-language composition is
developed in the forthcoming book [Bumford and Charlow (forthcoming)](<https://www.cambridge.org/core/elements/abs/effectdriven-interpretation/56671E539160AAA1DACF8555B82A2FE4>).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable

import didactic.api as dx

from quivers.core.morphisms import Morphism
from quivers.core.morphisms import identity as id_morph
from quivers.core.objects import SetObject
from quivers.monadic._function_spaces import _curry, _function_space
from quivers.monadic.theories import (
    ThAlternative,
    ThApplicative,
    ThFoldable,
    ThFunctor,
    ThMonad,
    ThMonadPlus,
    ThMonadTrans,
    ThTraversable,
    TypeclassTheory,
)


class Functor(ABC):
    """Functor: an endofunctor on (V-enriched) finite sets.

    A `Functor` instance carries:

    - `fmap_obj` — the type-level action ``F : SetObject → SetObject``.
    - `fmap` — the morphism-level action sending
      ``f : A → B`` to ``F(f) : F(A) → F(B)``.

    Functor laws:

    - identity:    ``F(id_A) = id_{F(A)}``
    - composition: ``F(g ∘ f) = F(g) ∘ F(f)``

    Both laws are documented and runtime-checkable in
    [`quivers.monadic.laws`][quivers.monadic.laws].
    """

    @abstractmethod
    def fmap_obj(self, A: SetObject) -> SetObject:
        """The type-level action ``F(A)``."""

    @abstractmethod
    def fmap(self, A: SetObject, B: SetObject, f: Morphism) -> Morphism:
        """The morphism-level action ``F(f) : F(A) → F(B)``."""


class Applicative(Functor, ABC):
    """Applicative functor: pure + apply.

    Adds:

    - `pure` — the unit ``η_A : A → F(A)``.
    - `apply` — the application combinator
      ``F(A → B) ⊗ F(A) → F(B)``.

    Applicative laws [McBride and Paterson (2008)](<https://www.cambridge.org/core/journals/journal-of-functional-programming/article/applicative-programming-with-effects/C80616ACD5687ABDC86D2B341E83D298>):

    - identity:       ``apply(pure(id), v) = v``
    - homomorphism:   ``apply(pure(f), pure(x)) = pure(f x)``
    - interchange:    ``apply(u, pure(y)) = apply(pure(λf. f y), u)``
    - composition:    ``apply(apply(apply(pure(∘), u), v), w) =
                       apply(u, apply(v, w))``

    The default `fmap` derivation
    ``fmap(f) = apply(pure(f), -)`` is provided.
    """

    @abstractmethod
    def pure(self, A: SetObject) -> Morphism:
        """``η_A : A → F(A)``."""

    def apply(self, A: SetObject, B: SetObject) -> Morphism:
        """``F(A → B) ⊗ F(A) → F(B)``.

        Realised in V-Rel as a parameterized binary operation; the
        concrete construction depends on the instance and on the
        internal-hom representation of the underlying enriched
        category. The default implementation raises
        `NotImplementedError`; concrete instances override.
        """
        raise NotImplementedError(
            f"{type(self).__name__}.apply requires an internal-hom "
            "construction; override on the concrete instance"
        )

    def lift_a2(
        self, A: SetObject, B: SetObject, C: SetObject, f: Morphism
    ) -> Morphism:
        """Apply a binary function under the Applicative.

        Default derivation: ``liftA2 f x y = apply(fmap(curry f, x), y)``,
        where ``curry f : A → [B → C]`` reads ``f`` as a function into the
        finite function space. Concrete instances may override for
        efficiency.

        Parameters
        ----------
        A, B, C : SetObject
            The factors and the codomain of ``f``.
        f : Morphism
            A function ``A × B → C``.

        Returns
        -------
        Morphism
            ``F(A) ⊗ F(B) → F(C)``.

        Raises
        ------
        ValueError
            If ``f`` is not a function, so it has no curried form.
        """
        curried = _curry(f, A, B, C)
        lifted = self.fmap(A, _function_space(B, C), curried)
        return (lifted @ id_morph(self.fmap_obj(B))) >> self.apply(B, C)


class Monad(Applicative, ABC):
    """Monad: pure + join (or bind).

    Adds:

    - `join` — the multiplication ``μ_A : F(F(A)) → F(A)``.

    The `bind` operation is derived via ``bind(m, k) = join(fmap(k)(m))``.

    Monad laws:

    - left unit:     ``bind(pure(a), k) = k(a)``
    - right unit:    ``bind(m, pure) = m``
    - associativity: ``bind(bind(m, k), h) = bind(m, λx. bind(k(x), h))``

    These are equivalent to:

    - ``join ∘ pure_F = id``                       (left unit)
    - ``join ∘ F(pure) = id``                      (right unit)
    - ``join ∘ F(join) = join ∘ join``             (associativity)
    """

    @abstractmethod
    def join(self, A: SetObject) -> Morphism:
        """``μ_A : F(F(A)) → F(A)``."""

    def bind(self, A: SetObject, B: SetObject, k: Morphism) -> Morphism:
        """Monadic bind of a fixed continuation: ``F(A) → F(B)``.

        Default derivation: ``bind(m, k) = join_B(fmap(k)(m))``. Override
        on the concrete instance for a more direct realisation.

        Parameters
        ----------
        A, B : SetObject
            The value types before and after the continuation.
        k : Morphism
            The continuation ``A → F(B)``.

        Returns
        -------
        Morphism
            ``fmap(k) >> join_B``.
        """
        return self.fmap(A, self.fmap_obj(B), k) >> self.join(B)


class Alternative(Applicative, ABC):
    """Alternative: an Applicative with empty + alt.

    Adds:

    - `empty` — the bottom element ``⊥_A : 1 → F(A)``.
    - `alt` — pointwise alternative ``F(A) ⊗ F(A) → F(A)``.

    Alternative laws:

    - identity:    ``alt(empty, x) = x = alt(x, empty)``
    - associativity: ``alt(alt(x, y), z) = alt(x, alt(y, z))``
    - left zero (when also a Monad): ``bind(empty, k) = empty``
    """

    @abstractmethod
    def empty(self, A: SetObject) -> Morphism:
        """``⊥_A : 1 → F(A)``."""

    @abstractmethod
    def alt(self, A: SetObject) -> Morphism:
        """``F(A) ⊗ F(A) → F(A)``."""


class MonadPlus(Monad, Alternative, ABC):
    """Monad + Alternative: a Monad whose ``F`` is also Alternative.

    No new operations; the diamond inheritance picks up both
    `join` (from Monad) and `empty` / `alt`
    (from Alternative). Adds the *left-zero* law:
    ``bind(empty, k) = empty`` (already documented under Alternative).
    """


class Foldable(ABC):
    """Foldable: support a catamorphism-like fold.

    Used by Hamblin-style alternative semantics to collapse a
    structure of alternatives down to a single value. The minimal
    interface is `foldr`; richer combinators are derivable.
    """

    @abstractmethod
    def foldr(self, A: SetObject, B: SetObject) -> Morphism:
        """``(A ⊗ B → B) ⊗ B ⊗ F(A) → B``."""


class Traversable(Functor, Foldable, ABC):
    """Traversable: distribute an Applicative action through a structure.

    Adds `traverse`: given an Applicative ``G`` and a morphism
    ``f : A → G(B)``, produces ``F(A) → G(F(B))``. This supports distributing an effectful computation through a
    traversable structure, including applications to scope and alternatives
    [Bumford and Charlow (forthcoming)](<https://www.cambridge.org/core/elements/abs/effectdriven-interpretation/56671E539160AAA1DACF8555B82A2FE4>).

    The traversal interface is required to satisfy the following laws:

    - naturality:   ``t ∘ traverse(f) = traverse(t ∘ f)``
                    for any applicative natural transformation t.
    - identity:     ``traverse(pure_Identity) = pure_Identity``
    - composition:  ``traverse(Compose ∘ f) =
                     Compose ∘ fmap(traverse(g)) ∘ traverse(f)``
    """

    @abstractmethod
    def traverse(
        self, A: SetObject, B: SetObject, applicative: Applicative, f: Morphism
    ) -> Morphism:
        """``F(A) → G(F(B))`` for an Applicative ``G`` and ``f : A → G(B)``."""


class MonadTrans(ABC):
    """Monad transformer: lift an inner monad to a stacked monad.

    A `MonadTrans` instance ``T`` provides `lift`,
    embedding an inner-monad Kleisli arrow into the transformer.
    The class is orthogonal to the Functor/Applicative/Monad tower:
    transformers are themselves monads (when applied to a base monad),
    but the *transformer* interface is the lift, not the bind.

    Lift laws:

    - ``lift ∘ pure_m = pure_{T(m)}``
    - ``lift(bind_m(x, k)) = bind_{T(m)}(lift(x), lift ∘ k)``
    """

    @abstractmethod
    def lift(self, m: Monad, A: SetObject) -> Morphism:
        """``m(A) → T(m)(A)``."""


# ---------------------------------------------------------------------------
# classes as signatures, instances as matching modules
# ---------------------------------------------------------------------------

type Typeclass = type[Functor] | type[Foldable] | type[MonadTrans]
"""One of the classes of the hierarchy, or a user class extending one."""

_THEORIES: dict[str, TypeclassTheory] = {
    "Functor": ThFunctor,
    "Applicative": ThApplicative,
    "Monad": ThMonad,
    "Alternative": ThAlternative,
    "MonadPlus": ThMonadPlus,
    "Foldable": ThFoldable,
    "Traversable": ThTraversable,
    "MonadTrans": ThMonadTrans,
}


class ClassSignature(dx.Model):
    """A typeclass read as a signature, as QVR reads ``signature S``.

    A class states operations and laws, as a QVR signature states
    computations and effect laws; an instance is an object that matches the
    signature, as a module is. QVR's implicit module parameters and the
    Python classes therefore share one notion of instance: a match, checked
    item by item, found by coherent tabled resolution.

    Attributes
    ----------
    name : str
        The class's name.
    operations : tuple[str, ...]
        Every operation an instance must implement: the class's own
        abstract operations and those of every class it extends, sorted.
    extends : tuple[str, ...]
        The classes it extends directly.
    laws : tuple[str, ...]
        The laws of its theory (`quivers.monadic.theories`), which an
        instance's operations are expected to satisfy; a match records
        them as obligations, assumed rather than checked.
    """

    name: str
    operations: tuple[str, ...] = ()
    extends: tuple[str, ...] = ()
    laws: tuple[str, ...] = ()


class InstanceError(ValueError):
    """A refused match or resolution, with the code QVR uses for the same refusal.

    Parameters
    ----------
    code : str
        ``signature-mismatch``, ``implicit-ambiguous``, or
        ``implicit-missing``.
    message : str
        What was refused, naming the operation, the candidates, or the
        requirement.
    """

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(f"[{code}] {message}")


def signature_of(typeclass: Typeclass) -> ClassSignature:
    """The signature a typeclass states.

    Parameters
    ----------
    typeclass : Typeclass
        The class.

    Returns
    -------
    ClassSignature
        Its operations, the classes it extends, and its theory's laws.
    """
    theory = _THEORIES.get(typeclass.__name__)
    laws: tuple[str, ...] = ()
    if theory is not None:
        closure: list[TypeclassTheory] = []
        pending = [theory]
        while pending:
            spec = pending.pop(0)
            if spec in closure:
                continue
            closure.append(spec)
            pending.extend(spec.extends)
        laws = tuple(
            dict.fromkeys(
                item.name for spec in reversed(closure) for item in spec.equations
            )
        )
    return ClassSignature(
        name=typeclass.__name__,
        operations=tuple(sorted(typeclass.__abstractmethods__)),
        extends=tuple(
            base.__name__
            for base in typeclass.__bases__
            if base is not ABC and issubclass(base, ABC)
        ),
        laws=laws,
    )


def implements(
    candidate: Functor | Foldable | MonadTrans, typeclass: Typeclass
) -> bool:
    """Whether an object matches a typeclass's signature.

    Parameters
    ----------
    candidate : Functor | Foldable | MonadTrans
        The object.
    typeclass : Typeclass
        The class.

    Returns
    -------
    bool
        Whether it implements every operation the class states.
    """
    return not missing_operations(candidate, typeclass)


def missing_operations(
    candidate: Functor | Foldable | MonadTrans, typeclass: Typeclass
) -> tuple[str, ...]:
    """The operations of a class an object does not implement.

    An operation is implemented when the object has a callable of that
    name that is not the class's own abstract declaration.

    Parameters
    ----------
    candidate : Functor | Foldable | MonadTrans
        The object.
    typeclass : Typeclass
        The class.

    Returns
    -------
    tuple[str, ...]
        The missing operations, sorted.
    """
    missing: list[str] = []
    for name in signature_of(typeclass).operations:
        implementation = getattr(type(candidate), name, None)
        if implementation is None or getattr(
            implementation, "__isabstractmethod__", False
        ):
            missing.append(name)
    return tuple(missing)


def match_instance(
    candidate: Functor | Foldable | MonadTrans, typeclass: Typeclass
) -> ClassSignature:
    """Check that an object matches a typeclass, as a module matches a signature.

    Parameters
    ----------
    candidate : Functor | Foldable | MonadTrans
        The object.
    typeclass : Typeclass
        The class.

    Returns
    -------
    ClassSignature
        The class's signature, whose laws the instance now owes.

    Raises
    ------
    InstanceError
        With code ``signature-mismatch`` naming the first missing
        operation.
    """
    missing = missing_operations(candidate, typeclass)
    if missing:
        raise InstanceError(
            "signature-mismatch",
            f"{type(candidate).__name__} does not match class {typeclass.__name__}: "
            f"it implements no operation {missing[0]!r}",
        )
    return signature_of(typeclass)


type Carrier = str
"""What an instance is an instance *at*: the name of the structure it acts on."""

type InstanceBuilder = Callable[..., Functor | Foldable | MonadTrans]
"""Builds an instance from the instances its requirements resolved to."""


def _key(typeclass: Typeclass, carrier: Carrier) -> tuple[str, str]:
    """The table key of a requirement."""
    return (typeclass.__name__, carrier)


class InstanceScope:
    """Implicit instances, resolved as QVR resolves implicit module parameters.

    A scope holds instances, each matched against its class when it is
    added, and rules that build an instance from other instances (the
    counterpart of an implicit functor). `resolve` is coherent (two
    solutions are an error, never a choice), tabled (a requirement met
    again while it is being solved has no solution along that path, so a
    rule that requires itself terminates), and scoped: a scope sees its
    own instances and those of the scopes it imports.

    Parameters
    ----------
    imports : tuple[InstanceScope, ...]
        The scopes whose instances this one sees.
    """

    def __init__(self, imports: tuple[InstanceScope, ...] = ()) -> None:
        self.imports = imports
        self._instances: list[
            tuple[str, Typeclass, Carrier, Functor | Foldable | MonadTrans]
        ] = []
        self._rules: list[
            tuple[
                str,
                Typeclass,
                Carrier,
                tuple[tuple[Typeclass, Carrier], ...],
                InstanceBuilder,
            ]
        ] = []

    def implicit(
        self,
        name: str,
        typeclass: Typeclass,
        carrier: Carrier,
        instance: Functor | Foldable | MonadTrans,
    ) -> None:
        """Add an instance, after matching it against its class.

        Parameters
        ----------
        name : str
            The instance's name, used in diagnostics.
        typeclass : Typeclass
            The class it is an instance of.
        carrier : Carrier
            What it is an instance at.
        instance : Functor | Foldable | MonadTrans
            The instance.

        Raises
        ------
        InstanceError
            If the instance does not match the class.
        """
        match_instance(instance, typeclass)
        self._instances.append((name, typeclass, carrier, instance))

    def implicit_rule(
        self,
        name: str,
        typeclass: Typeclass,
        carrier: Carrier,
        requires: tuple[tuple[Typeclass, Carrier], ...],
        build: InstanceBuilder,
    ) -> None:
        """Add a rule that builds an instance from the instances it requires.

        Parameters
        ----------
        name : str
            The rule's name, used in diagnostics.
        typeclass : Typeclass
            The class of the instance it builds.
        carrier : Carrier
            What the built instance is an instance at.
        requires : tuple[tuple[Typeclass, Carrier], ...]
            The requirements, resolved in the same scope.
        build : InstanceBuilder
            Called with the resolved instances, in order.
        """
        self._rules.append((name, typeclass, carrier, requires, build))

    def _visible(self) -> tuple[InstanceScope, ...]:
        seen: list[InstanceScope] = [self]
        for scope in self.imports:
            if scope not in seen:
                seen.append(scope)
        return tuple(seen)

    def resolve(
        self, typeclass: Typeclass, carrier: Carrier
    ) -> Functor | Foldable | MonadTrans:
        """The unique instance of a class at a carrier.

        Parameters
        ----------
        typeclass : Typeclass
            The class required.
        carrier : Carrier
            What the instance must be an instance at.

        Returns
        -------
        Functor | Foldable | MonadTrans
            The instance; one of a class that extends ``typeclass`` also
            solves the requirement.

        Raises
        ------
        InstanceError
            With code ``implicit-ambiguous`` naming two solutions, or
            ``implicit-missing`` naming the requirement.
        """
        return self._solve(typeclass, carrier, ())

    def _solve(
        self,
        typeclass: Typeclass,
        carrier: Carrier,
        chain: tuple[tuple[str, str], ...],
    ) -> Functor | Foldable | MonadTrans:
        goal = _key(typeclass, carrier)
        requirement = f"{typeclass.__name__} at {carrier}"
        solutions: dict[str, Functor | Foldable | MonadTrans] = {}
        for scope in self._visible():
            for name, declared, at, instance in scope._instances:
                if at == carrier and issubclass(declared, typeclass):
                    solutions.setdefault(name, instance)
            for name, declared, at, requires, build in scope._rules:
                if at != carrier or not issubclass(declared, typeclass):
                    continue
                if any(
                    _key(need, need_at) in (*chain, goal) for need, need_at in requires
                ):
                    continue
                try:
                    built = build(
                        *(
                            self._solve(need, need_at, (*chain, goal))
                            for need, need_at in requires
                        )
                    )
                except InstanceError as error:
                    if error.code == "implicit-missing":
                        continue
                    raise
                match_instance(built, typeclass)
                solutions.setdefault(name, built)
        if not solutions:
            raise InstanceError(
                "implicit-missing",
                f"no implicit instance matches the requirement {requirement}",
            )
        if len(solutions) > 1:
            first, second = sorted(solutions)[:2]
            raise InstanceError(
                "implicit-ambiguous",
                f"the requirement {requirement} is ambiguous: both {first} and {second} "
                "match it; resolution never chooses",
            )
        return next(iter(solutions.values()))


__all__ = [
    "ClassSignature",
    "InstanceError",
    "InstanceScope",
    "implements",
    "match_instance",
    "missing_operations",
    "signature_of",
    "Functor",
    "Applicative",
    "Monad",
    "Alternative",
    "MonadPlus",
    "Foldable",
    "Traversable",
    "MonadTrans",
]
