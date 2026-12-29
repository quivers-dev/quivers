"""Content hashes of checked declarations: what they ignore and what they see.

Every invariance test pairs with a sensitivity test over the same program, so a
hash that ignored everything would fail the second half and a hash that saw
names would fail the first.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import re
import sys
import typing

import didactic.api as dx
import pytest

from quivers.incremental.identity import check_source
from quivers.qiec import content_hash
from quivers.qiec.content_hash import (
    DeclarationKind,
    ContentHashError,
    ModuleContent,
    ModuleHashes,
    canonical_json,
    module_hashes,
)
from quivers.qiec.effects import EffectRow
from quivers.qiec.module import NamedComputation
from quivers.qiec.terms import Local, Var
from quivers.qiec.types import EffectRef, FunctionType, IndexVariable

PROGRAM = """\
object Resp : FinSet 12

object Values : Real 1

program regression : Resp -> Values
    let intercept <- sample Normal(loc=0.0, scale=5.0)
    let slope <- sample Normal(loc=0.0, scale=2.0)
    let sigma <- sample HalfCauchy(scale=2.0)
    let eta = intercept + slope * x
    observe y : Resp <- Normal(loc=eta, scale=sigma)
    return y

export regression
"""

SHAPES = """\
family Shape : Type
    constructor Circle : Real -> Shape
    constructor Square : Real -> Shape

define area(s : Shape) : Real !{} =
    case s
        Circle(r) =>
            let squared = r * r
            return 3.14 * squared
        Square(w) =>
            return w * w

define total(a : Shape, b : Shape) : Real !{} =
    let first <- area(a)
    let second <- area(b)
    return first + second
"""

CONSTRUCTED = """\
family Shape : Type
    constructor Circle : Real -> Shape
    constructor Square : Real -> Shape

define make(r : Real) : Shape !{} =
    return (Circle(r) : Shape)
"""

PARITY = """\
define is_even(n : Int) : Bool !{} =
    if n == 0 then
        return true
    else
        let r <- is_odd(n - 1)
        return r

define is_odd(n : Int) : Bool !{} =
    if n == 0 then
        return false
    else
        let r <- is_even(n - 1)
        return r
"""

HANDLER = """\
effect Robust
    shrink : Real -> Real

instance robust : Robust

handler half_weight for Robust : Real -> Real [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    shrink(x : Real) resumes 1 =>
        resume(0.5 * x)

define robustify(x : Real) : Real !{} =
    handle robust with half_weight in
        let adjusted <- perform robust.shrink(x)
        return adjusted
"""

GRAMMAR = """\
object Term : FinSet 16

deduction PCFG : Term -> Term [start=S, depth=4, normalize=lhs]
    atoms S, NP, VP, Det, N, V, span, the, a, cat, dog, sleeps, runs
    rule s_np_vp : span(I, K, NP), span(K, J, VP) |- span(I, J, S) #[learnable]
    rule np_det_n : span(I, K, Det), span(K, J, N) |- span(I, J, NP) #[learnable]
    rule vp_v : span(I, J, V) |- span(I, J, VP) #[learnable]
    lexicon
        "the"    : Det = the     #[learnable]
        "a"      : Det = a       #[learnable]
        "cat"    : N   = cat     #[learnable]
        "dog"    : N   = dog     #[learnable]
        "sleeps" : V   = sleeps  #[learnable]
        "runs"   : V   = runs    #[learnable]
"""


def hashes(source: str, module_name: str = "m") -> ModuleHashes:
    """Check a source and hash its module.

    Parameters
    ----------
    source : str
        QVR source.
    module_name : str
        The module name identities derive from.

    Returns
    -------
    ModuleHashes
        The hashes.
    """
    module = check_source(
        source.encode(), module_name=module_name, file_path=f"{module_name}.qvr"
    )
    return module_hashes(module)


def rename(source: str, mapping: dict[str, str]) -> str:
    """Rename whole identifiers outside string literals.

    Parameters
    ----------
    source : str
        QVR source.
    mapping : dict[str, str]
        Old name to new name.

    Returns
    -------
    str
        The renamed source.
    """
    pieces = re.split(r'("(?:[^"\\]|\\.)*")', source)
    return "".join(
        piece
        if piece.startswith('"')
        else re.sub(
            r"\b[A-Za-z_][A-Za-z0-9_]*\b",
            lambda match: mapping.get(match.group(0), match.group(0)),
            piece,
        )
        for piece in pieces
    )


def multiset(result: ModuleHashes) -> list[tuple[str, str]]:
    """The kinds and hashes of a module's declarations, sorted.

    Parameters
    ----------
    result : ModuleHashes
        The hashes.

    Returns
    -------
    list[tuple[str, str]]
        Each declaration's kind and hash.
    """
    return sorted((item.kind, item.hash) for item in result.declarations)


def test_hashes_are_deterministic_blake3_digests() -> None:
    first = hashes(PROGRAM)
    second = hashes(PROGRAM)
    assert first == second
    for declaration in first.declarations:
        assert re.fullmatch(r"[0-9a-f]{64}", declaration.hash)
    assert re.fullmatch(r"[0-9a-f]{64}", first.module)


@pytest.mark.parametrize(
    ("source", "mapping"),
    [
        (PROGRAM, {"intercept": "a", "slope": "b", "sigma": "noise", "eta": "mu"}),
        (PROGRAM, {"regression": "linear_model", "Resp": "Rows"}),
        (PROGRAM, {"x": "covariate", "y": "response"}),
        (SHAPES, {"r": "radius", "w": "width", "squared": "sq", "s": "shape"}),
        (SHAPES, {"area": "measure", "total": "sum_of", "first": "u", "second": "v"}),
        (SHAPES, {"Shape": "Figure", "Circle": "Round", "Square": "Box"}),
        (PARITY, {"is_even": "even", "is_odd": "odd", "n": "k", "r": "result"}),
        (HANDLER, {"Robust": "Shrinker", "shrink": "halve", "robust": "rb"}),
        (
            HANDLER,
            {"half_weight": "hw", "robustify": "run", "adjusted": "out", "x": "v"},
        ),
        (
            GRAMMAR,
            {
                "s_np_vp": "r1",
                "np_det_n": "r2",
                "vp_v": "r3",
                "I": "P",
                "J": "Q",
                "K": "R",
            },
        ),
        (GRAMMAR, {"Term": "Token"}),
    ],
)
def test_renaming_preserves_every_hash(source: str, mapping: dict[str, str]) -> None:
    before = hashes(source)
    after = hashes(rename(source, mapping))
    assert multiset(after) == multiset(before)
    assert after.module == before.module


def test_renaming_a_local_in_one_branch_only_preserves_hashes() -> None:
    renamed = SHAPES.replace(
        "Square(w) =>\n            return w * w",
        "Square(side) =>\n            return side * side",
    )
    assert renamed != SHAPES
    assert multiset(hashes(renamed)) == multiset(hashes(SHAPES))


def test_reordering_declarations_preserves_hashes() -> None:
    blocks = PARITY.rstrip("\n").split("\n\n")
    reordered = "\n\n".join(reversed(blocks)) + "\n"
    assert multiset(hashes(reordered)) == multiset(hashes(PARITY))
    blocks = SHAPES.rstrip("\n").split("\n\n")
    reordered = "\n\n".join([blocks[0], blocks[2], blocks[1]]) + "\n"
    assert multiset(hashes(reordered)) == multiset(hashes(SHAPES))


def test_comments_and_formatting_preserve_hashes() -> None:
    formatted = "# a regression\n\n" + PROGRAM.replace("\n    ", "\n      ").replace(
        "loc=0.0, scale=5.0", "loc = 0.0 ,   scale = 5.0"
    ).replace("\n\n", "\n\n# between declarations\n\n").replace(
        "return y", "return y  # the response"
    )
    assert multiset(hashes(formatted)) == multiset(hashes(PROGRAM))


@pytest.mark.parametrize("source", [SHAPES, PROGRAM, HANDLER, GRAMMAR])
def test_the_module_name_is_metadata(source: str) -> None:
    assert hashes(source, "one").module == hashes(source, "another").module


@pytest.mark.parametrize(
    ("source", "old", "new"),
    [
        (PROGRAM, "scale=5.0", "scale=5.5"),
        (PROGRAM, "FinSet 12", "FinSet 13"),
        (PROGRAM, "sample HalfCauchy(scale=2.0)", "sample HalfNormal(scale=2.0)"),
        (PROGRAM, "loc=eta, scale=sigma", "loc=eta, scale=slope"),
        (PROGRAM, "intercept + slope * x", "intercept - slope * x"),
        (SHAPES, "return 3.14 * squared", "return 3.15 * squared"),
        (CONSTRUCTED, "return (Circle(r) : Shape)", "return (Square(r) : Shape)"),
        (
            CONSTRUCTED,
            "constructor Square : Real -> Shape",
            "constructor Square : Int -> Shape",
        ),
        (SHAPES, "return first + second", "return first * second"),
        (
            PARITY,
            "if n == 0 then\n        return true",
            "if n == 1 then\n        return true",
        ),
        (HANDLER, "resume(0.5 * x)", "resume(0.25 * x)"),
        (GRAMMAR, "span(K, J, VP) |- span(I, J, S)", "span(K, J, NP) |- span(I, J, S)"),
        (GRAMMAR, '"cat"    : N   = cat', '"cow"    : N   = cat'),
        (GRAMMAR, '"cat"    : N   = cat', '"cat"    : V   = cat'),
        (GRAMMAR, "depth=4", "depth=5"),
    ],
)
def test_changing_meaning_changes_a_hash(source: str, old: str, new: str) -> None:
    assert old in source
    before = hashes(source)
    after = hashes(source.replace(old, new))
    assert multiset(after) != multiset(before)
    assert after.module != before.module


def test_a_changed_callee_changes_its_callers_but_a_renamed_one_does_not() -> None:
    base = hashes(SHAPES)
    changed = hashes(SHAPES.replace("return w * w", "return w + w"))
    renamed = hashes(rename(SHAPES, {"area": "measure"}))
    assert (
        changed.declaration("computation", "total").hash
        != base.declaration("computation", "total").hash
    )
    assert (
        renamed.declaration("computation", "total").hash
        == base.declaration("computation", "total").hash
    )


def test_mutually_recursive_declarations_form_one_component() -> None:
    result = hashes(PARITY)
    even = result.declaration("computation", "is_even")
    odd = result.declaration("computation", "is_odd")
    assert even.size == odd.size == 2
    assert even.component == odd.component
    assert {even.hash, odd.hash} == {f"{even.component}.0", f"{even.component}.1"}
    swapped = hashes(rename(PARITY, {"is_even": "is_odd", "is_odd": "is_even"}))
    assert swapped.declaration("computation", "is_odd").hash == even.hash
    changed = hashes(PARITY.replace("return false", "return true"))
    assert changed.declaration("computation", "is_even").hash != even.hash
    assert changed.declaration("computation", "is_odd").hash != odd.hash


def test_symmetric_components_are_ordered_canonically() -> None:
    source = """\
define ping(n : Int) : Int !{} =
    if n == 0 then
        return 0
    else
        let r <- pong(n - 1)
        return r

define pong(n : Int) : Int !{} =
    if n == 0 then
        return 0
    else
        let r <- ping(n - 1)
        return r
"""
    result = hashes(source)
    reordered = hashes("\n\n".join(reversed(source.rstrip("\n").split("\n\n"))) + "\n")
    assert multiset(result) == multiset(reordered)
    assert (
        result.declaration("computation", "ping").component
        == result.declaration("computation", "pong").component
    )


TALLY = """\
effect Tally
    tick : Real -> Real

instance left : Tally
instance right : Tally

define both(x : Real) : Real !{left, right} =
    let a <- perform left.tick(x)
    let b <- perform right.tick(a)
    return b
"""


def test_swapping_two_instances_of_one_interface_is_a_renaming() -> None:
    swapped = TALLY.replace("perform left.tick(x)", "perform RIGHT.tick(x)")
    swapped = swapped.replace("perform right.tick(a)", "perform left.tick(a)")
    swapped = swapped.replace("RIGHT", "right")
    assert swapped != TALLY
    assert multiset(hashes(swapped)) == multiset(hashes(TALLY))


def test_effect_instances_are_generative() -> None:
    result = hashes(TALLY)
    assert (
        result.declaration("instance", "left").hash
        == result.declaration("instance", "right").hash
    )
    twice = TALLY.replace("!{left, right}", "!{left}").replace(
        "perform right.tick(a)", "perform left.tick(a)"
    )
    assert (
        hashes(twice).declaration("computation", "both").hash
        != result.declaration("computation", "both").hash
    )


def test_an_entry_reports_its_free_names() -> None:
    entry = hashes(PROGRAM).declaration("entry", "regression")
    assert {"intercept", "slope", "sigma", "x", "y", "Resp"} <= set(entry.names)
    assert "regression" not in entry.names


def test_normal_forms_are_name_free() -> None:
    module = check_source(SHAPES.encode(), module_name="m", file_path="m.qvr")
    text = ModuleContent(module).normal_form("computation", "area")
    for name in ("area", "Circle", "Square", "Shape", "squared"):
        assert f'"{name}"' not in text


def test_a_non_finite_float_has_no_core_form() -> None:
    with pytest.raises(ContentHashError):
        canonical_json({"value": float("inf")})
    with pytest.raises(ContentHashError):
        canonical_json([float("nan")])


CLOSURES = """\
define fold_steps(xs : Real[Fin 3], init : Real, step : Real * Real -> Real !{}) : Real !{} =
    let a <- step(init, xs[0])
    let b <- step(a, xs[1])
    let c <- step(b, xs[2])
    return c

define scaled_sum(xs : Real[Fin 3], scale : Real) : Real !{} =
    let total <- fold_steps(xs, 0.0, p -> p[0] + scale * p[1])
    return total
"""

LOCAL_DEFINITIONS = """\
define parity(n : Int) : Bool !{} =
    let e <- even(n)
    return e
where
    define even(k : Int) : Bool !{} =
        if k == 0 then
            return true
        else
            let o <- odd(k - 1)
            return o
    define odd(k : Int) : Bool !{} =
        if k == 0 then
            return false
        else
            let o <- even(k - 1)
            return o
"""


@pytest.mark.parametrize(
    ("source", "mapping"),
    [
        (
            CLOSURES,
            {"p": "pair", "scale": "factor_of", "step": "combine", "total": "t"},
        ),
        (CLOSURES, {"fold_steps": "fold3", "scaled_sum": "weighted"}),
        (LOCAL_DEFINITIONS, {"even": "is_even", "odd": "is_odd", "k": "m", "o": "r"}),
    ],
)
def test_renaming_closures_and_local_definitions_preserves_hashes(
    source: str, mapping: dict[str, str]
) -> None:
    assert multiset(hashes(rename(source, mapping))) == multiset(hashes(source))


@pytest.mark.parametrize(
    ("source", "old", "new"),
    [
        (CLOSURES, "p -> p[0] + scale * p[1]", "p -> p[0] - scale * p[1]"),
        (CLOSURES, "p -> p[0] + scale * p[1]", "p -> p[1] + scale * p[0]"),
        (LOCAL_DEFINITIONS, "let o <- even(k - 1)", "let o <- odd(k - 1)"),
    ],
)
def test_changing_a_closure_or_local_definition_changes_a_hash(
    source: str, old: str, new: str
) -> None:
    assert multiset(hashes(source.replace(old, new))) != multiset(hashes(source))


# ---------------------------------------------------------------------------
# Structure declarations: what the runtime reads beside the computations
# ---------------------------------------------------------------------------

STRUCTURES = """\
object Resp : FinSet 4
object Rows : FinSet 6

object Values : Real 1
object Chances : Real 1 {low=0.0, high=1.0}

program prog : Resp -> Values
    let theta <- sample Beta(concentration1=2.0, concentration0=2.0)
    observe y <- Bernoulli(probs=theta)
    return theta

loss negloglik [weight=1.0, on=program(prog)]
    -log_prob_sum

export prog
"""

RELATION = """\
object Letters : FinSet 2

relation edit [algebra=markov, states=2]
    input Letters
    output Letters
    initial 0 [weight=one]
    arc 0 -> 1 [labels=(0, 0), weight=same]
    arc 0 -> 1 [labels=(0, 1), weight=different]
    arc 0 -> 1 [labels=(1, 1), weight=same]
    final 1 [weight=one]
"""

SYNTAX = """\
syntax LF
    sorts
        Term : object [dim=16]
    constructors
        App : Term, Term -> Term
encoder enc : LF
    dim Term = 16
decoder dec : LF [depth=4]
    body |-> recursive
object Resp : FinSet 4
object Flags : Bool

program prog : Resp -> Flags
    let x <- sample Bernoulli(probs=0.5)
    return x
export prog
"""

CATEGORIAL = """\
category S, NP, VP
rule fwd_app[X, Y] : NP, VP |- S
rule bwd_app[X, Y] : VP, NP |- S
bundle CCG_rules : [fwd_app, bwd_app]
schema Arrow[X Y : S] : NP -> VP
object A : FinSet 3
object B : FinSet 4
object D : FinSet 5
contraction op_apply (arg1 : A -> B, kernel : B -> D) : A -> D [rule=product_fuzzy]
object Resp : FinSet 4
object Flags : Bool

program prog : Resp -> Flags
    let x <- sample Bernoulli(probs=0.5)
    return x
export prog
"""


@pytest.mark.parametrize(
    ("source", "old", "new", "kind", "name"),
    [
        # A deduction rule's learnability, which only the deduction records.
        (
            GRAMMAR,
            "rule vp_v : span(I, J, V) |- span(I, J, VP) #[learnable]",
            "rule vp_v : span(I, J, V) |- span(I, J, VP)",
            "deduction",
            "PCFG",
        ),
        # The objects a deduction and a program map between.
        (
            GRAMMAR,
            "object Term : FinSet 16",
            "object Term : FinSet 17",
            "object",
            "Term",
        ),
        (
            GRAMMAR,
            "object Term : FinSet 16",
            "object Term : FinSet 17",
            "deduction",
            "PCFG",
        ),
        (STRUCTURES, "FinSet 4", "FinSet 5", "program", "prog"),
        (
            STRUCTURES,
            "prog : Resp -> Values",
            "prog : Resp -> Chances",
            "program",
            "prog",
        ),
        (STRUCTURES, "prog : Resp -> Values", "prog : Rows -> Values", "export", "0"),
        # Relation states, arcs, and labels.
        (RELATION, "states=2", "states=3", "relation", "edit"),
        (RELATION, "labels=(0, 1)", "labels=(1, 0)", "relation", "edit"),
        (
            RELATION,
            "arc 0 -> 1 [labels=(1, 1)",
            "arc 1 -> 1 [labels=(1, 1)",
            "relation",
            "edit",
        ),
        (RELATION, "FinSet 2", "FinSet 3", "relation", "edit"),
        # Losses, encoders, decoders, syntax declarations, and the
        # categorial declarations.
        (STRUCTURES, "weight=1.0", "weight=1.75", "loss", "negloglik"),
        (STRUCTURES, "-log_prob_sum", "-log_prob_mean", "loss", "negloglik"),
        (SYNTAX, "dim Term = 16", "dim Term = 17", "encoder", "enc"),
        (SYNTAX, "[depth=4]", "[depth=5]", "decoder", "dec"),
        (SYNTAX, "object [dim=16]", "object [dim=17]", "syntax", "LF"),
        (
            CATEGORIAL,
            "object D : FinSet 5",
            "object D : FinSet 6",
            "contraction",
            "op_apply",
        ),
        (CATEGORIAL, "rule=product_fuzzy", "rule=godel", "contraction", "op_apply"),
        (CATEGORIAL, "[fwd_app, bwd_app]", "[fwd_app]", "bundle", "CCG_rules"),
        (CATEGORIAL, "NP, VP |- S", "NP, NP |- S", "rule", "fwd_app"),
        (
            CATEGORIAL,
            "schema Arrow[X Y : S] : NP -> VP",
            "schema Arrow[X Y : S] : VP -> NP",
            "schema",
            "Arrow",
        ),
    ],
)
def test_structure_edits_change_their_declaration_hash(
    source: str, old: str, new: str, kind: DeclarationKind, name: str
) -> None:
    assert old in source
    before = hashes(source)
    after = hashes(source.replace(old, new, 1))
    assert after.declaration(kind, name).hash != before.declaration(kind, name).hash
    assert after.module != before.module


@pytest.mark.parametrize(
    ("source", "mapping"),
    [
        (STRUCTURES, {"prog": "model", "Resp": "Rows2", "negloglik": "nll"}),
        (STRUCTURES, {"theta": "p", "y": "observed"}),
        (RELATION, {"Letters": "Alphabet"}),
        (SYNTAX, {"LF": "Lang", "prog": "main", "Resp": "Rows"}),
        (CATEGORIAL, {"fwd_app": "f", "bwd_app": "b", "CCG_rules": "rules", "X": "P"}),
        (CATEGORIAL, {"A": "Left", "B": "Middle", "D": "Right", "arg1": "first"}),
    ],
)
def test_renaming_structure_declarations_preserves_hashes(
    source: str, mapping: dict[str, str]
) -> None:
    before = hashes(source)
    after = hashes(rename(source, mapping))
    assert multiset(after) == multiset(before)
    assert after.module == before.module


def test_reordering_exports_changes_the_primary_entry() -> None:
    second = """
object Values : Real 1

program other : Rows -> Values
    let theta <- sample Beta(concentration1=1.0, concentration0=3.0)
    return theta
"""
    source = STRUCTURES + second + "export other\n"
    swapped = source.replace("export prog\n", "", 1) + "export prog\n"
    assert swapped != source
    assert swapped != source
    assert hashes(swapped).module != hashes(source).module


LAMBDA = """\
syntax Lambda
    sorts
        Term : object
    constructors
        Lam : (x : Term).Term -> Term
        App : Term, Term -> Term
        Pair : Term, Term -> Term
        Fst : Term -> Term
    equations [strategy=innermost]
        beta : App(Lam(x. M[x]), N) ~> M[N]
        fst : Fst(Pair(A, B)) ~> A
        assume terminating

define one() : Int !{} =
    return 1
"""


def test_renaming_the_variables_of_a_syntax_equation_preserves_its_hash() -> None:
    before = hashes(LAMBDA)
    after = hashes(rename(LAMBDA, {"x": "y", "M": "Body", "N": "Arg", "A": "P"}))
    assert after.declaration("syntax", "Lambda").hash == (
        before.declaration("syntax", "Lambda").hash
    )
    changed = hashes(LAMBDA.replace("~> A", "~> B"))
    assert changed.declaration("syntax", "Lambda").hash != (
        before.declaration("syntax", "Lambda").hash
    )


MONOID_THEORY = """\
theory Carrier
    sorts S

theory Monoid
    include Carrier
    operations
        unit : S
        mul : S, S -> S
    equations
        left_unit : mul(unit, x) = x
        assoc : mul(mul(x, y), z) = mul(x, mul(y, z))

theory Commutative
    include Monoid
    equations
        comm : mul(x, y) = mul(y, x)

view flipped : Monoid -> Commutative
    mul(a, b) => mul(b, a)

define one() : Int !{} =
    return 1
"""


def test_renaming_the_variables_of_a_theory_equation_preserves_its_hash() -> None:
    before = hashes(MONOID_THEORY)
    after = hashes(rename(MONOID_THEORY, {"x": "p", "y": "q", "z": "r", "a": "s"}))
    for kind, name in (
        ("theory", "Monoid"),
        ("theory", "Commutative"),
        ("view", "flipped"),
    ):
        assert after.declaration(kind, name).hash == before.declaration(kind, name).hash
    swapped = hashes(MONOID_THEORY.replace("mul(x, y) = mul(y, x)", "mul(x, y) = x"))
    assert swapped.declaration("theory", "Commutative").hash != (
        before.declaration("theory", "Commutative").hash
    )


def test_an_operation_an_equation_names_from_an_included_theory_is_content() -> None:
    source = MONOID_THEORY + (
        "\ntheory Pointed\n    include Carrier\n    operations\n        point : S\n"
        "\ntheory Both\n    include Monoid\n    include Pointed\n    equations\n"
        "        absorb : mul(point, x) = point\n"
    )
    before = hashes(source)
    other_constant = hashes(
        source.replace("absorb : mul(point, x) = point", "absorb : mul(unit, x) = unit")
    )
    assert other_constant.declaration("theory", "Both").hash != (
        before.declaration("theory", "Both").hash
    )


SCORED = (
    GRAMMAR
    + """object LogWeight : Real 1

program score_sentence : Term -> LogWeight
    let chart = parse(PCFG, sentence)
    score log_Z = chart.goal_weight()
    return log_Z

export score_sentence
"""
)


def test_renaming_a_deduction_preserves_its_structure_hash() -> None:
    before = hashes(SCORED)
    after = hashes(rename(SCORED, {"PCFG": "Grammar"}))
    assert (
        after.declaration("deduction", "Grammar").hash
        == before.declaration("deduction", "PCFG").hash
    )
    assert multiset(after) == multiset(before)
    assert after.module == before.module


def test_a_renamed_deduction_stays_observable_to_the_entries_that_learn_it() -> None:
    before = hashes(SCORED).declaration("entry", "score_sentence")
    after = hashes(rename(SCORED, {"PCFG": "Grammar"})).declaration(
        "entry", "score_sentence"
    )
    assert after.hash == before.hash
    assert "PCFG" in before.names and "Grammar" in after.names
    assert before.names != after.names


def _twins(old: str = "", new: str = "") -> str:
    second = GRAMMAR.split("\n", 2)[2].replace("deduction PCFG", "deduction Twin")
    return GRAMMAR + "\n" + second.replace(old, new)


def test_equal_deductions_are_one_content_and_a_changed_rule_is_another() -> None:
    same = hashes(_twins())
    assert (
        same.declaration("deduction", "PCFG").hash
        == same.declaration("deduction", "Twin").hash
    )
    changed = hashes(
        _twins("span(K, J, VP) |- span(I, J, S)", "span(K, J, NP) |- span(I, J, S)")
    )
    assert (
        changed.declaration("deduction", "PCFG").hash
        != changed.declaration("deduction", "Twin").hash
    )


NOMINAL = """\
category S, NP, VP, PP
object A : FinSet 2
object B : FinSet 3
morphism f : A -> B
morphism g : A -> B
object Resp : FinSet 4
object Flags : Bool

program prog : Resp -> Flags
    let x <- sample Bernoulli(probs=0.5)
    return x
export prog
"""


@pytest.mark.parametrize(
    ("kind", "first", "second"), [("category", "S", "NP"), ("morphism", "f", "g")]
)
def test_kinds_identified_by_name_stay_nominal(
    kind: DeclarationKind, first: str, second: str
) -> None:
    result = hashes(NOMINAL)
    assert result.declaration(kind, first).hash != result.declaration(kind, second).hash
    renamed = hashes(rename(NOMINAL, {first: "renamed"}))
    assert (
        renamed.declaration(kind, "renamed").hash
        != result.declaration(kind, first).hash
    )


CYCLE = """\
effect Ask
    ask : Plan -> Int

effect Tell
    tell : Note -> Int

instance asks : Ask
instance tells : Tell

family Plan : Type
    constructor Later : (Int -> Note !{asks, tells}) * Note -> Plan
    constructor Now : Plan -> Plan

family Note : Type
    constructor Blank : Note
    constructor Pinned : Plan -> Note
"""


NESTED_CYCLE = """\
effect Ask
    ask : Plan -> Int

effect Cell[S : Type]
    get : S

instance asks : Ask
instance cell : Cell[Int -> Plan !{asks}]

family Plan : Type
    constructor Later : (Int -> Note !{cell}) * Note -> Plan
    constructor Now : Plan -> Plan

family Note : Type
    constructor Blank : Note
    constructor Pinned : Plan -> Note
"""


@pytest.mark.parametrize(
    ("source", "names", "expected", "component"),
    [
        (
            CYCLE,
            ("Plan", "Note", "Ask", "Tell"),
            # the function's result, its row, and the constructor's other field
            ["Note", "Ask", "Tell", "Note"],
            "3cc144b4b9a520a475e66e96000f8d8f81d148f3f9f3f3f6191bbdcb27eccc25",
        ),
        (
            NESTED_CYCLE,
            ("Plan", "Note", "Ask"),
            # the row's instance is at a function type with a row of its own
            ["Note", "Ask", "Note"],
            "7cbdd7cff44330645737fd11548f1bf1731dfa60a3cce706c828c0d3a0987e0f",
        ),
    ],
    ids=["row", "row-inside-a-row"],
)
def test_references_inside_a_set_keep_their_place_among_the_others(
    monkeypatch: pytest.MonkeyPatch,
    source: str,
    names: tuple[str, ...],
    expected: list[str],
    component: str,
) -> None:
    """The row of `Later` refers to effects of the component it is in."""
    refined: list[dict[str, list[str]]] = []
    original = content_hash.canonical_order

    def recorded(
        members: list[int],
        colors: Mapping[int, str],
        successors: Mapping[int, tuple[int, ...]],
        serialize: Callable[[list[int]], str],
    ) -> list[int]:
        refined.append(
            {names[i]: [names[j] for j in found] for i, found in successors.items()}
        )
        return original(members, colors, successors, serialize)

    monkeypatch.setattr(content_hash, "canonical_order", recorded)
    result = hashes(source)
    assert result.declaration("family", "Plan").size == len(names)
    (successors,) = refined
    others = [name for name in successors["Plan"] if name != "Plan"]
    assert others == expected
    assert result.declaration("family", "Plan").component == component


def test_a_declaration_is_encoded_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Outside a recursive component one pass gives a record its core form."""
    encoded: list[content_hash.QiecDatum] = []
    original = content_hash._Encoder.encode

    def counted(
        self: content_hash._Encoder, value: content_hash.QiecDatum
    ) -> content_hash.CoreJson:
        encoded.append(value)
        return original(self, value)

    monkeypatch.setattr(content_hash._Encoder, "encode", counted)
    module = check_source(SHAPES.encode(), module_name="main", file_path="main.qvr")
    encoded.clear()
    assert all(item.size == 1 for item in module_hashes(module).declarations)
    for record in (*module.computations, *module.families, *module.constructors):
        assert sum(value is record for value in encoded) == 1


def test_a_walk_enters_a_shared_record_once() -> None:
    module = check_source(SHAPES.encode(), module_name="main", file_path="main.qvr")
    shared = module.computations[0]
    once = [id(value) for value in content_hash._walk((shared,))]
    twice = [id(value) for value in content_hash._walk((shared, (shared, shared)))]
    assert twice.count(id(shared)) == 1
    # only the two tuples around it are new
    assert len(twice) == len(once) + 1


def _held_classes(owner: type[dx.Model], name: str) -> set[type]:
    """The classes a field's annotation names, each alias opened once."""
    held: set[type] = set()
    opened: set[typing.TypeAliasType] = set()
    pending: list[typing.TypeForm | str] = [owner.__field_specs__[name].annotation]
    while pending:
        annotation = pending.pop()
        if isinstance(annotation, typing.TypeAliasType):
            if annotation not in opened:
                opened.add(annotation)
                pending.append(annotation.__value__)
        elif isinstance(annotation, typing.ForwardRef):
            pending.append(annotation.__forward_arg__)
        elif isinstance(annotation, str):
            pending.append(eval(annotation, vars(sys.modules[owner.__module__])))
        elif isinstance(annotation, type) and typing.get_origin(annotation) is None:
            held.add(annotation)
        elif typing.get_origin(annotation) is not typing.Literal:
            pending.extend(typing.get_args(annotation))
    return held


def _reached_classes(owner: type[dx.Model], name: str) -> set[type]:
    """Every class a value of a field can hold, at any depth."""
    reached: set[type] = set()
    pending = _held_classes(owner, name)
    while pending:
        class_ = pending.pop()
        if class_ in reached:
            continue
        reached.add(class_)
        if issubclass(class_, dx.Model):
            pending.update(class_.__subclasses__())
            for field in class_.__field_specs__:
                pending |= _held_classes(class_, field)
    return reached


def test_no_set_field_can_hold_a_local() -> None:
    """A set is encoded apart from the locals in scope where it stands."""
    sets = [
        (class_, name)
        for class_, roles in content_hash._FIELD_ROLES.items()
        for name, role in roles.items()
        if role == "set"
    ]
    assert {(class_.__name__, name) for class_, name in sets} == {
        ("EffectRow", "entries"),
        ("RowVariable", "lacks"),
    }
    for class_, name in sets:
        assert not {Var, Local} & _reached_classes(class_, name)
    # the walk does reach what a row's instance is applied to, and finds a
    # local where a field can hold one
    assert {EffectRef, FunctionType, IndexVariable} <= _reached_classes(
        EffectRow, "entries"
    )
    assert {Var, Local} <= _reached_classes(NamedComputation, "body")


def test_an_effect_refuses_a_local_as_its_argument() -> None:
    module = check_source(TALLY.encode(), module_name="main", file_path="main.qvr")
    local = module.computations[0].parameters[0]
    with pytest.raises(dx.ValidationError, match="expected StaticArgument, got Var"):
        module.effects[0].ref.with_(arguments=(Var(local=local),))
