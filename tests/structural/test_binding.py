"""Generated operations of a binding signature, checked as properties.

Every property runs over random well-scoped terms of the multi-sorted
calculus in `tests.structural.calculus`, with the seed, the number of
samples, and the term depth pinned here, so weakening a check breaks a
test.
"""

from __future__ import annotations

import random

import pytest

from quivers.structural.binding import (
    Abstraction,
    BindingError,
    Name,
    NamedTerm,
    Scoped,
    alpha_equal,
    binder_arity,
    check_term,
    compare,
    content_hash,
    fold,
    free_variables,
    from_named,
    instantiate,
    rebuild,
    rename,
    show,
    sort_key,
    strengthen,
    to_named,
    weaken,
)
from quivers.structural.signature import (
    Substitution,
    SubstitutionError,
    Term,
    bound_var,
    substitute,
)
from tests.structural import calculus
from tests.structural.calculus import SYSTEM_F, HandDeBruijn

SEED = 479
SAMPLES = 300
DEPTH = 5


def _cases(count: int = SAMPLES) -> list[tuple[random.Random, tuple[str, ...], Term]]:
    """Seeded random terms with their contexts.

    Parameters
    ----------
    count : int
        How many.

    Returns
    -------
    list
        ``(rng, context, term)`` triples.
    """
    rng = random.Random(SEED)
    cases = []
    for _ in range(count):
        context = calculus.random_context(rng, rng.randrange(0, 4))
        sort = rng.choice(("Term", "Type"))
        cases.append((rng, context, calculus.random_term(rng, context, sort, DEPTH)))
    return cases


def test_random_terms_are_well_scoped_and_varied() -> None:
    """Require the generator to exercise every binder and both sorts."""
    seen: set[str] = set()
    for _, context, term in _cases():
        check_term(term, SYSTEM_F, context)
        stack = [term]
        while stack:
            node = stack.pop()
            seen.add(node.op)
            stack.extend(a for a in node.args if isinstance(a, Term))
    assert {"Lam", "Let", "Bind", "Split", "TLam", "Forall", "BoundVar"} <= seen


def test_binder_arity_counts_variables_per_argument() -> None:
    """Require one count per argument position."""
    assert binder_arity(SYSTEM_F, "Let") == (0, 1)
    assert binder_arity(SYSTEM_F, "Split") == (0, 2)
    assert binder_arity(SYSTEM_F, "App") == (0, 0)


def test_identity_substitution_is_the_identity() -> None:
    """Require ``t[id] = t``."""
    for _, _, term in _cases():
        assert substitute(term, Substitution(), SYSTEM_F) == term


def test_substitution_composes() -> None:
    """Require ``t[s][u] = t[s ; u]`` for sort-respecting substitutions."""
    for rng, context, term in _cases():
        middle = calculus.random_context(rng, rng.randrange(0, 4))
        target = calculus.random_context(rng, rng.randrange(0, 3))
        first = calculus.random_substitution(rng, context, middle, 2)
        second = calculus.random_substitution(rng, middle, target, 2)
        twice = substitute(substitute(term, first, SYSTEM_F), second, SYSTEM_F)
        once = substitute(term, first.then(second, SYSTEM_F), SYSTEM_F)
        assert twice == once
        check_term(twice, SYSTEM_F, target)


def test_renamings_fuse() -> None:
    """Require two renamings to equal their composite."""
    for rng, context, term in _cases():
        size = len(context)
        first = [rng.randrange(0, size + 2) for _ in range(size)]
        second = [rng.randrange(0, size + 3) for _ in range(size + 2)]
        fused = [second[i] for i in first]
        left = rename(rename(term, first, SYSTEM_F, shift=size + 2), second, SYSTEM_F)
        right = rename(term, fused, SYSTEM_F, shift=size + 3)
        assert left == right


def test_instantiating_a_weakened_term_gives_it_back() -> None:
    """Require ``(weaken t)[u] = t``: a variable that does not occur is dropped."""
    for rng, context, term in _cases():
        value = calculus.random_term(rng, context, "Term", 2)
        assert instantiate(weaken(term, 1, SYSTEM_F), (value,), SYSTEM_F) == term


def test_generic_substitution_matches_the_hand_written_one() -> None:
    """Differential: generic single-variable instantiation equals TAPL's."""
    hand = HandDeBruijn()
    for rng, context, term in _cases():
        sort = "Term" if rng.random() < 0.5 else "Type"
        inner = context + (sort,)
        body = calculus.random_term(rng, inner, rng.choice(("Term", "Type")), DEPTH)
        value = calculus.random_term(rng, context, sort, 3)
        assert instantiate(body, (value,), SYSTEM_F) == hand.subst(body, 0, value)
        assert weaken(term, 2, SYSTEM_F) == hand.shift(term, 2)
        assert free_variables(term, SYSTEM_F) == frozenset(hand.free(term))


def test_generic_substitution_avoids_capture() -> None:
    """Require agreement with named substitution that renames on capture.

    Every binder of the named form takes a name free in the replacements,
    so a naive named substitution would capture; the de Bruijn result must
    equal the oracle's after both are read back as de Bruijn terms.
    """
    for rng, context, term in _cases():
        target = calculus.random_context(rng, rng.randrange(1, 4))
        sigma = calculus.random_substitution(rng, context, target, 3)
        names = tuple(f"s{k}" for k in range(len(context)))
        target_names = tuple(f"t{k}" for k in range(len(target)))
        mapping = {
            names[-1 - i]: calculus.to_named(sigma.image(i), target_names)
            for i in range(len(context))
        }
        named = calculus.to_named(term, names, clashes=target_names)
        expected = calculus.from_named(
            calculus.named_substitute(named, mapping), target_names
        )
        assert substitute(term, sigma, SYSTEM_F) == expected


def test_index_positions_only_accept_renamings() -> None:
    """Refuse a non-variable replacement at an index position, naming it."""
    from quivers.structural.signature import Constructor, Signature, Sort

    signature = Signature(
        name="Ref",
        sorts_t=(Sort(name="T", kind="object"), Sort(name="V", kind="index")),
        constructors_t=(Constructor(name="Ref", domain=("V",), codomain="T"),),
    )
    term = Term(op="Ref", args=(0,))
    replacement = Term(op="Ref", args=(0,))
    with pytest.raises(SubstitutionError, match="index position of 'Ref'"):
        substitute(term, Substitution(replacements=(replacement,)), signature)
    assert substitute(term, Substitution.weakening(2), signature) == Term(
        op="Ref", args=(2,)
    )


def test_named_round_trip_and_alpha_invariance() -> None:
    """Require fresh-name printing to read back to the same term.

    Renaming every binder of a named term to different names gives the same
    de Bruijn term, hash, and ordering key.
    """
    for rng, context, term in _cases():
        names = tuple(f"f{k}" for k in range(len(context)))
        named = to_named(term, SYSTEM_F, names)
        assert from_named(named, SYSTEM_F, names) == term
        variant = _rename_binders(named, rng)
        back = from_named(variant, SYSTEM_F, names)
        assert alpha_equal(back, term)
        assert content_hash(back) == content_hash(term)
        assert sort_key(back) == sort_key(term)


def _rename_binders(
    term: NamedTerm | Name, rng: random.Random, renaming: dict[str, str] | None = None
) -> NamedTerm | Name:
    """Give every binder of a named term a new, distinct name.

    Parameters
    ----------
    term : NamedTerm or Name
        The named term.
    rng : random.Random
        The generator.
    renaming : dict or None
        The renaming of the binders in scope.

    Returns
    -------
    NamedTerm or Name
        An alpha-variant.
    """
    renaming = renaming or {}
    if isinstance(term, Name):
        return Name(name=renaming.get(term.name, term.name))
    arguments = []
    for argument in term.args:
        if isinstance(argument, Abstraction):
            fresh = tuple(f"r{rng.randrange(10**9)}" for _ in argument.names)
            inner = dict(renaming)
            inner.update(zip(argument.names, fresh))
            arguments.append(
                Abstraction(
                    names=fresh, body=_rename_binders(argument.body, rng, inner)
                )
            )
        elif isinstance(argument, NamedTerm | Name):
            arguments.append(_rename_binders(argument, rng, renaming))
        else:
            arguments.append(argument)
    return NamedTerm(op=term.op, args=tuple(arguments))


def test_printing_uses_fresh_names_that_avoid_capture() -> None:
    """Require nested binders and free names to print apart."""
    term = Term(
        op="Lam",
        args=(
            Term(op="Base", args=("a",)),
            Term(
                op="Let",
                args=(bound_var(0), Term(op="App", args=(bound_var(0), bound_var(2)))),
            ),
        ),
    )
    assert show(term, SYSTEM_F, ("x",)) == "Lam(Base('a'), x1. Let(x1, x2. App(x2, x)))"


def test_hash_and_order_distinguish_different_terms() -> None:
    """Require equal keys and hashes exactly for equal terms."""
    terms = [term for _, _, term in _cases(120)]
    for left in terms:
        for right in terms[:40]:
            same = left == right
            assert (sort_key(left) == sort_key(right)) is same
            assert (content_hash(left) == content_hash(right)) is same
            assert (compare(left, right) == 0) is same
            assert compare(left, right) == -compare(right, left)


def test_order_is_transitive() -> None:
    """Require the sorted order to agree with pairwise comparison."""
    terms = sorted((term for _, _, term in _cases(150)), key=sort_key)
    for left, right in zip(terms, terms[1:]):
        assert compare(left, right) <= 0


def test_hash_is_stable_across_processes() -> None:
    """Pin one digest so a change to the encoding is a visible break."""
    term = Term(op="Lam", args=(Term(op="Base", args=("a",)), bound_var(0)))
    assert content_hash(term) == (
        "e1f963f5192ad8b8c9a9de9a038daff9ac4193db154cbc3feb610775fd7ca21c"
    )


def test_data_leaves_compare_by_type() -> None:
    """Require ``1``, ``1.0``, and ``True`` at a data position to differ."""
    leaves = [Term(op="Const", args=(value,)) for value in (1, 1.0, True, "1")]
    keys = {sort_key(term) for term in leaves}
    hashes = {content_hash(term) for term in leaves}
    assert len(keys) == len(hashes) == 4


def test_strengthening_drops_unused_variables_only() -> None:
    """Require strengthening to rename apart unused variables and refuse used ones."""
    term = Term(op="App", args=(bound_var(0), bound_var(2)))
    assert strengthen(term, frozenset({1}), SYSTEM_F) == Term(
        op="App", args=(bound_var(0), bound_var(1))
    )
    assert strengthen(term, frozenset({0}), SYSTEM_F) is None


class _Size:
    """An algebra of sizes: a variable counts as its environment value."""

    def operation(self, op: str, arguments: tuple) -> int:
        """Add the sizes of the arguments.

        Parameters
        ----------
        op : str
            The constructor.
        arguments : tuple
            Its folded arguments.

        Returns
        -------
        int
            One plus the arguments' sizes, a binding argument's evaluated
            with its variables counting one each.
        """
        total = 1
        for argument in arguments:
            if isinstance(argument, Scoped):
                total += argument(*([1] * argument.arity))
            elif isinstance(argument, int) and not isinstance(argument, bool):
                total += argument
        return total


def test_fold_respects_substitution() -> None:
    """Require ``fold(t[s], env) = fold(t, fold(s, env))`` for two algebras."""
    for rng, context, term in _cases():
        target = calculus.random_context(rng, rng.randrange(0, 3))
        sigma = calculus.random_substitution(rng, context, target, 2)
        environment = tuple(rng.randrange(1, 5) for _ in target)
        images = tuple(
            fold(sigma.image(len(context) - 1 - k), SYSTEM_F, _Size(), environment)
            for k in range(len(context))
        )
        left = fold(substitute(term, sigma, SYSTEM_F), SYSTEM_F, _Size(), environment)
        assert left == fold(term, SYSTEM_F, _Size(), images)
        assert rebuild(term, SYSTEM_F, len(context)) == term


def test_scoped_arguments_refuse_the_wrong_arity() -> None:
    """Require a binding argument to take exactly its bound values."""

    class Probe:
        def operation(self, op: str, arguments: tuple) -> int:
            for argument in arguments:
                if isinstance(argument, Scoped):
                    return argument(1, 2, 3)
            return 0

    term = Term(op="Let", args=(Term(op="Const", args=("a",)), bound_var(0)))
    with pytest.raises(BindingError, match="takes 1 values, got 3"):
        fold(term, SYSTEM_F, Probe())


@pytest.mark.parametrize(
    ("term", "context", "message"),
    [
        (bound_var(0), (), "variable 0 is out of scope"),
        (
            Term(op="App", args=(bound_var(0), bound_var(0))),
            ("Type",),
            "variable 0 has sort 'Type' where 'Term' is required",
        ),
        (
            Term(op="Let", args=(Term(op="Const", args=("a",)), bound_var(1))),
            (),
            "variable 1 is out of scope",
        ),
        (Term(op="App", args=(bound_var(0),)), ("Term",), "takes 2 arguments, got 1"),
        (Term(op="Nope"), (), "'Nope' is not a constructor"),
        (
            Term(op="Arr", args=(Term(op="Const", args=("a",)), bound_var(0))),
            ("Type",),
            "constructor 'Const' has sort 'Term' where 'Type' is required",
        ),
    ],
)
def test_check_term_rejects_ill_scoped_and_ill_sorted_terms(
    term: Term, context: tuple[str, ...], message: str
) -> None:
    """Require scope and sort errors to be refused and named."""
    with pytest.raises(BindingError, match=message):
        check_term(term, SYSTEM_F, context)


def test_from_named_refuses_wrong_binding_arity() -> None:
    """Require an abstraction to name exactly the variables its argument binds."""
    let = NamedTerm(
        op="Let",
        args=(
            NamedTerm(op="Const", args=("a",)),
            Abstraction(names=("x", "y"), body=Name(name="x")),
        ),
    )
    with pytest.raises(BindingError, match="binds 1 variables at position 1, got 2"):
        from_named(let, SYSTEM_F)
    bare = NamedTerm(
        op="Let", args=(NamedTerm(op="Const", args=("a",)), Name(name="z"))
    )
    with pytest.raises(BindingError, match="write them as names before a dot"):
        from_named(bare, SYSTEM_F, ("z",))


def _naive_substitute(term: Term, sigma: Substitution, depth: int = 0) -> Term:
    """Substitution that forgets to weaken replacements under binders.

    Parameters
    ----------
    term : Term
        The term.
    sigma : Substitution
        The substitution.
    depth : int
        The binders passed.

    Returns
    -------
    Term
        The result, capturing free variables of the replacements.
    """
    if term.op == "BoundVar":
        index = term.args[0]
        assert isinstance(index, int)
        return term if index < depth else sigma.image(index - depth)
    constructor = SYSTEM_F.constructor(term.op)
    arguments = []
    for position, argument in enumerate(term.args):
        inner = depth + len(constructor.bound_at(position))
        arguments.append(
            _naive_substitute(argument, sigma, inner)
            if isinstance(argument, Term)
            else argument
        )
    return Term(op=term.op, args=tuple(arguments))


def test_the_capture_oracle_detects_capture() -> None:
    """Require the oracle comparison to reject a capturing substitution.

    The naive substitution differs from the oracle on many of the same
    random cases, so `test_generic_substitution_avoids_capture` has teeth.
    """
    disagreements = 0
    for rng, context, term in _cases():
        target = calculus.random_context(rng, rng.randrange(1, 4))
        sigma = calculus.random_substitution(rng, context, target, 3)
        if _naive_substitute(term, sigma) != substitute(term, sigma, SYSTEM_F):
            disagreements += 1
    assert disagreements >= 10
