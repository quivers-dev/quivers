"""Derived operations agree with hand-written ones; deriving refuses what it must."""

from __future__ import annotations

import random

import pytest
import torch

from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec.evaluator import RuntimeConstructor
from quivers._values import HeldValue
from quivers.qiec.execution import run_named
from quivers.qiec.module import QiecModule
from quivers.qiec.kinds import UserIndexSort
from quivers.qiec.types import (
    INT,
    IndexConstructor,
    IndexLiteral,
    StaticArgument,
    TypeApplication,
)

from tests.dsl.meta._support import ValueSampler, as_int, compile_source, plain, run

SAMPLES = 120
"""Random pairs each property is checked on."""

DEPTH = 4
"""The constructor depth of a random term."""

TERMS = """family Term : Type deriving (Eq, Ord, Hash, Show, Fold)
    constructor Const : String -> Term
    constructor Num : Int -> Term
    constructor Flag : Bool -> Term
    constructor App : Term * Term -> Term
    constructor Neg : Term -> Term

define term_eq(x : Term, y : Term) : Bool !{} =
    case (x, y)
        (Const(a), Const(b)) =>
            return a == b
        (Num(a), Num(b)) =>
            return a == b
        (Flag(a), Flag(b)) =>
            return a == b
        (App(f, a), App(g, b)) =>
            let same <- term_eq(f, g)
            if same then
                let rest <- term_eq(a, b)
                return rest
            else
                return false
        (Neg(a), Neg(b)) =>
            let same <- term_eq(a, b)
            return same
        _ =>
            return false

define term_tag(x : Term) : Int !{} =
    case x
        Const(_) =>
            return 0
        Num(_) =>
            return 1
        Flag(_) =>
            return 2
        App(_, _) =>
            return 3
        Neg(_) =>
            return 4

define term_ord(x : Term, y : Term) : Int !{} =
    let tx <- term_tag(x)
    let ty <- term_tag(y)
    if tx != ty then
        return select(tx < ty, -1, 1)
    else
        case (x, y)
            (Const(a), Const(b)) =>
                return string_compare(a, b)
            (Num(a), Num(b)) =>
                return select(a < b, -1, select(a > b, 1, 0))
            (Flag(a), Flag(b)) =>
                return int(a) - int(b)
            (App(f, a), App(g, b)) =>
                let first <- term_ord(f, g)
                if first != 0 then
                    return first
                else
                    let second <- term_ord(a, b)
                    return second
            (Neg(a), Neg(b)) =>
                let inner <- term_ord(a, b)
                return inner
            _ =>
                return 0

define term_hash(x : Term) : Int !{} =
    case x
        Const(s) =>
            return (0 * 31 + string_hash(s)) % 2147483647
        Num(n) =>
            return (1 * 31 + n) % 2147483647
        Flag(b) =>
            return (2 * 31 + int(b)) % 2147483647
        App(f, a) =>
            let hf <- term_hash(f)
            let ha <- term_hash(a)
            return (((3 * 31 + hf) % 2147483647) * 31 + ha) % 2147483647
        Neg(a) =>
            let ha <- term_hash(a)
            return (4 * 31 + ha) % 2147483647

define term_show(x : Term) : String !{} =
    case x
        Const(s) =>
            return "Const('" + s + "')"
        Num(n) =>
            return "Num(" + string(n) + ")"
        Flag(b) =>
            if b then
                return "Flag(true)"
            else
                return "Flag(false)"
        App(f, a) =>
            let sf <- term_show(f)
            let sa <- term_show(a)
            return "App(" + sf + ", " + sa + ")"
        Neg(a) =>
            let sa <- term_show(a)
            return "Neg(" + sa + ")"

define term_size(x : Term) : Int !{} =
    case x
        App(f, a) =>
            let sf <- term_size(f)
            let sa <- term_size(a)
            return sf + sa + 1
        Neg(a) =>
            let sa <- term_size(a)
            return sa + 1
        _ =>
            return 1

define size_by_fold(x : Term) : Int !{} =
    let size <- Term.fold[Int](s -> 1, n -> 1, b -> 1, p -> p[0] + p[1] + 1, r -> r + 1, x)
    return size
"""


@pytest.fixture(scope="module")
def terms():
    return compile_source(TERMS)


def _term_pairs(module):
    sampler = ValueSampler(module, seed=20261201)
    pairs = []
    for _ in range(SAMPLES):
        x = sampler.sample("Term", DEPTH)
        y = x if sampler.random.random() < 0.3 else sampler.sample("Term", DEPTH)
        pairs.append((x, y))
    return pairs


def test_derived_eq_agrees_with_the_hand_written_one(terms) -> None:
    equal = 0
    for x, y in _term_pairs(terms):
        derived = bool(run(terms, "Term.eq", x, y))
        assert derived == bool(run(terms, "term_eq", x, y))
        assert derived == (plain(x) == plain(y))
        equal += derived
    assert 0 < equal < SAMPLES


def test_derived_ord_agrees_with_the_hand_written_one(terms) -> None:
    signs = set()
    for x, y in _term_pairs(terms):
        derived = as_int(run(terms, "Term.ord", x, y))
        assert derived == as_int(run(terms, "term_ord", x, y))
        assert -derived == as_int(run(terms, "Term.ord", y, x))
        assert (derived == 0) == bool(run(terms, "Term.eq", x, y))
        signs.add(derived)
    assert signs == {-1, 0, 1}


def test_derived_hash_agrees_with_the_hand_written_one(terms) -> None:
    for x, y in _term_pairs(terms):
        derived = as_int(run(terms, "Term.hash", x))
        assert derived == as_int(run(terms, "term_hash", x))
        if bool(run(terms, "Term.eq", x, y)):
            assert derived == as_int(run(terms, "Term.hash", y))


def test_derived_show_agrees_with_the_hand_written_one(terms) -> None:
    for x, _ in _term_pairs(terms):
        assert run(terms, "Term.show", x) == run(terms, "term_show", x)


def test_derived_fold_agrees_with_hand_written_recursion(terms) -> None:
    for x, _ in _term_pairs(terms):
        assert as_int(run(terms, "size_by_fold", x)) == as_int(
            run(terms, "term_size", x)
        )


VECTORS = """index Nat = Z | S(Nat)

family Vec(n : Nat) : Type deriving (Eq, Ord, Hash, Show)
    constructor VNil : Vec(Z)
    constructor VCons[m : Nat] : Int * Vec(m) -> Vec(S(m))

define vec_eq[n : Nat, k : Nat](x : Vec(n), y : Vec(k)) : Bool !{} =
    case x
        VNil =>
            case y
                VNil =>
                    return true
                _ =>
                    return false
        VCons[m](a, xs) =>
            case y
                VCons[j](b, ys) =>
                    if a == b then
                        let rest <- vec_eq[m, j](xs, ys)
                        return rest
                    else
                        return false
                _ =>
                    return false

define vec_ord[n : Nat, k : Nat](x : Vec(n), y : Vec(k)) : Int !{} =
    case x
        VNil =>
            case y
                VNil =>
                    return 0
                _ =>
                    return -1
        VCons[m](a, xs) =>
            case y
                VCons[j](b, ys) =>
                    if a != b then
                        return select(a < b, -1, 1)
                    else
                        let rest <- vec_ord[m, j](xs, ys)
                        return rest
                _ =>
                    return 1

define vec_hash[n : Nat](x : Vec(n)) : Int !{} =
    case x
        VNil =>
            return 0
        VCons[m](a, xs) =>
            let rest <- vec_hash[m](xs)
            return (((1 * 31 + a) % 2147483647) * 31 + rest) % 2147483647

define vec_show[n : Nat](x : Vec(n)) : String !{} =
    case x
        VNil =>
            return "VNil"
        VCons[m](a, xs) =>
            let rest <- vec_show[m](xs)
            return "VCons(" + string(a) + ", " + rest + ")"
"""


@pytest.fixture(scope="module")
def vectors():
    return compile_source(VECTORS)


def _vector(module, values: list[int]):
    """A ``Vec`` value holding the integers, with its length as its index."""
    (nat,) = (sort for sort in module.index_sorts if sort.name == "Nat")
    family = next(item for item in module.families if item.name == "Vec")
    constructors = {item.name: item for item in module.constructors}

    def length(count: int):
        term = IndexLiteral(value="Z", sort=nat)
        for _ in range(count):
            term = IndexConstructor(name="S", arguments=(term,), sort=nat)
        return term

    def at(count: int) -> TypeApplication:
        return TypeApplication(
            constructor=family.type_constructor, arguments=(length(count),)
        )

    value = RuntimeConstructor(
        constructor=constructors["VNil"].id,
        static_arguments=(),
        fields=(),
        result_type=at(0),
    )
    for count, item in enumerate(reversed(values), start=1):
        value = RuntimeConstructor(
            constructor=constructors["VCons"].id,
            static_arguments=(length(count - 1),),
            fields=(torch.tensor(item, dtype=torch.int64), value),
            result_type=at(count),
        )
    return value, length(len(values))


def _call(
    module: QiecModule,
    name: str,
    statics: tuple[StaticArgument, ...],
    *arguments: HeldValue,
) -> HeldValue:
    return run_named(module, name, tuple(arguments), static_arguments=statics).value


def test_derived_operations_on_an_indexed_family_agree(vectors) -> None:
    assert isinstance(
        next(sort for sort in vectors.index_sorts if sort.name == "Nat"), UserIndexSort
    )
    source = random.Random(7)
    outcomes = set()
    for _ in range(SAMPLES):
        left = [source.randint(-2, 2) for _ in range(source.randint(0, 3))]
        right = (
            list(left)
            if source.random() < 0.3
            else [source.randint(-2, 2) for _ in range(source.randint(0, 3))]
        )
        x, n = _vector(vectors, left)
        y, k = _vector(vectors, right)
        same = bool(_call(vectors, "Vec.eq", (n, k), x, y))
        assert same == bool(_call(vectors, "vec_eq", (n, k), x, y)) == (left == right)
        order = as_int(_call(vectors, "Vec.ord", (n, k), x, y))
        assert order == as_int(_call(vectors, "vec_ord", (n, k), x, y))
        assert order == (left > right) - (left < right)
        assert as_int(_call(vectors, "Vec.hash", (n,), x)) == as_int(
            _call(vectors, "vec_hash", (n,), x)
        )
        assert _call(vectors, "Vec.show", (n,), x) == _call(
            vectors, "vec_show", (n,), x
        )
        outcomes.add((same, order))
    assert {(True, 0), (False, -1), (False, 1)} <= outcomes


PAIRS = """family Pair[A : Type] : Type deriving (Eq, Ord, Hash, Show, Map, Fold)
    constructor Two : A * A -> Pair[A]
    constructor One : A -> Pair[A]

family Holder : Type deriving (Eq, Show)
    constructor Hold : Pair[Int] -> Holder

define int_eq(p : Int * Int) : Bool !{} =
    return p[0] == p[1]

define derived_eq(x : Pair[Int], y : Pair[Int]) : Bool !{} =
    let r <- Pair.eq[Int](int_eq, x, y)
    return r

define derived_ord(x : Pair[Int], y : Pair[Int]) : Int !{} =
    let r <- Pair.ord[Int](p -> select(p[0] < p[1], -1, select(p[0] > p[1], 1, 0)), x, y)
    return r

define derived_hash(x : Pair[Int]) : Int !{} =
    let r <- Pair.hash[Int](a -> a, x)
    return r

define derived_show(x : Pair[Int]) : String !{} =
    let r <- Pair.show[Int](a -> string(a), x)
    return r

define derived_sum(x : Pair[Int]) : Int !{} =
    let doubled <- Pair.map[Int, Int](a -> a * 2, x)
    let r <- Pair.fold[Int, Int](p -> p[0] + p[1], a -> a, doubled)
    return r

define pair_eq(x : Pair[Int], y : Pair[Int]) : Bool !{} =
    case (x, y)
        (Two(a, b), Two(c, d)) =>
            return a == c && b == d
        (One(a), One(c)) =>
            return a == c
        _ =>
            return false

define pair_ord(x : Pair[Int], y : Pair[Int]) : Int !{} =
    case (x, y)
        (Two(a, b), Two(c, d)) =>
            if a != c then
                return select(a < c, -1, 1)
            else
                return select(b < d, -1, select(b > d, 1, 0))
        (One(a), One(c)) =>
            return select(a < c, -1, select(a > c, 1, 0))
        (Two(_, _), One(_)) =>
            return -1
        (One(_), Two(_, _)) =>
            return 1

define pair_hash(x : Pair[Int]) : Int !{} =
    case x
        Two(a, b) =>
            return (((0 * 31 + a) % 2147483647) * 31 + b) % 2147483647
        One(a) =>
            return (1 * 31 + a) % 2147483647

define pair_show(x : Pair[Int]) : String !{} =
    case x
        Two(a, b) =>
            return "Two(" + string(a) + ", " + string(b) + ")"
        One(a) =>
            return "One(" + string(a) + ")"

define pair_sum(x : Pair[Int]) : Int !{} =
    case x
        Two(a, b) =>
            return 2 * a + 2 * b
        One(a) =>
            return 2 * a

define holder_show(a : Int) : String !{} =
    let h = (Hold(One(a)) : Holder)
    let r <- Holder.show(h)
    return r
"""


@pytest.fixture(scope="module")
def pairs():
    return compile_source(PAIRS)


def _pair(module, values: list[int]):
    family = next(item for item in module.families if item.name == "Pair")
    constructors = {item.name: item for item in module.constructors}
    name = "Two" if len(values) == 2 else "One"
    return RuntimeConstructor(
        constructor=constructors[name].id,
        static_arguments=(INT,),
        fields=tuple(torch.tensor(v, dtype=torch.int64) for v in values),
        result_type=TypeApplication(
            constructor=family.type_constructor, arguments=(INT,)
        ),
    )


def test_derived_operations_on_a_parametric_family_agree(pairs) -> None:
    source = random.Random(11)
    for _ in range(SAMPLES):
        left = [source.randint(-2, 2) for _ in range(source.choice((1, 2)))]
        right = (
            list(left)
            if source.random() < 0.3
            else [source.randint(-2, 2) for _ in range(source.choice((1, 2)))]
        )
        x, y = _pair(pairs, left), _pair(pairs, right)
        assert bool(run(pairs, "derived_eq", x, y)) == bool(run(pairs, "pair_eq", x, y))
        assert as_int(run(pairs, "derived_ord", x, y)) == as_int(
            run(pairs, "pair_ord", x, y)
        )
        assert as_int(run(pairs, "derived_hash", x)) == as_int(
            run(pairs, "pair_hash", x)
        )
        assert run(pairs, "derived_show", x) == run(pairs, "pair_show", x)
        assert as_int(run(pairs, "derived_sum", x)) == as_int(run(pairs, "pair_sum", x))


def test_an_instance_at_a_parametric_field_type_is_passed_along(pairs) -> None:
    assert run(pairs, "holder_show", 4) == "Hold(One(4))"


def test_deriving_names_the_field_whose_type_lacks_an_instance() -> None:
    source = """family Weighted : Type deriving (Hash)
    constructor W : Int * Real -> Weighted
"""
    with pytest.raises(QiecDiagnosticError) as raised:
        compile_source(source)
    error = raised.value
    assert error.code == "qiec-deriving"
    assert (error.line, error.column) == (1, 33)
    assert "field arg1 of constructor W has type Real" in error.message
    assert "no hash instance" in error.message
    source = """family Inner : Type
    constructor Inner1 : Int -> Inner

family Outer : Type deriving (Eq)
    constructor Outer1 : Int * Inner -> Outer
"""
    with pytest.raises(QiecDiagnosticError) as raised:
        compile_source(source)
    assert "field arg1 of constructor Outer1 has type Inner" in raised.value.message
    assert "no eq instance (no computation Inner.eq)" in raised.value.message


def test_deriving_an_unknown_class_is_refused() -> None:
    with pytest.raises(
        QiecDiagnosticError, match="no meta computation is named 'Frob'"
    ):
        compile_source("family F : Type deriving (Frob)\n    constructor F1 : F\n")


def test_map_needs_a_type_parameter() -> None:
    with pytest.raises(QiecDiagnosticError, match="family F has no type parameter"):
        compile_source(
            "family F : Type deriving (Map)\n    constructor F1 : Int -> F\n"
        )


SIZE = """meta define Size(d : Desc, instances : Seq[String]) : Seq[SynDecl] !{} =
    case d
        Desc(family, parameters, _, constructors) =>
            let branches <- size_branches(family, constructors)
            let name <- instance_name(family, "size")
            let t <- family_type(family, parameters, (SeqNil : Seq[SynIndex]))
            let declaration : SynDecl = DeclComputation(name, parameters, SeqCons(Param("x", t), SeqNil), TypeName("Int"), RowClosed(SeqNil), CompMatch(ValueVar("x"), branches))
            return SeqCons(declaration, SeqNil)

meta define size_branches(family : String, constructors : Seq[CtorDesc]) : Seq[SynBranch] !{} =
    case constructors
        SeqNil =>
            return SeqNil
        SeqCons(CtorDesc(name, telescope, fields, _, _), tail) =>
            let xs <- field_locals("x", fields)
            let pattern <- constructor_pattern(name, telescope, "_cx", xs)
            let body <- size_fields(family, fields, xs, ValueInt(1))
            let rest <- size_branches(family, tail)
            return SeqCons(Branch(pattern, body), rest)

meta define size_fields(family : String, fields : Seq[FieldDesc], xs : Seq[String], total : SynValue) : SynComp !{} =
    case (fields, xs)
        (SeqCons(FieldDesc(_, _, RoleRecursive), ftail), SeqCons(x, xtail)) =>
            let size = "size_" + x
            let rest <- size_fields(family, ftail, xtail, ValueBinary("+", total, ValueVar(size)))
            let callee <- instance_name(family, "size")
            return CompBind(size, CompCall(callee, SeqNil, SeqCons(ValueVar(x), SeqNil)), rest)
        (SeqCons(_, ftail), SeqCons(_, xtail)) =>
            let rest <- size_fields(family, ftail, xtail, total)
            return rest
        _ =>
            return CompReturn(total)

family Tree : Type deriving (Size)
    constructor Leaf : Int -> Tree
    constructor Node : Tree * Tree -> Tree

define five : Int !{} =
    let t = (Node(Leaf(1), Node(Leaf(2), Leaf(3))) : Tree)
    let n <- Tree.size(t)
    return n
"""


def test_a_deriving_handler_written_in_qvr_derives() -> None:
    module = compile_source(SIZE)
    assert as_int(run(module, "five")) == 5
    assert all(item.name not in ("Size", "size_fields") for item in module.computations)


ARBITRARY = """family Shape : Type deriving (Arbitrary, Eq)
    constructor Dot : Real -> Shape
    constructor Label : String * Bool -> Shape
    constructor Join : Shape * Shape -> Shape

family Box[A : Type] : Type deriving (Arbitrary)
    constructor Box1 : A -> Box[A]

define draw(size : Int, seed : Int) : Shape !{} =
    let drawn <- Shape.arbitrary(size, seed)
    return drawn[0]

define depth(s : Shape) : Int !{} =
    case s
        Join(a, b) =>
            let da <- depth(a)
            let db <- depth(b)
            return 1 + max(da, db)
        _ =>
            return 1

define drawn_depth(size : Int, seed : Int) : Int !{} =
    let s <- draw(size, seed)
    let d <- depth(s)
    return d

define boxed(seed : Int) : Shape !{} =
    let drawn <- Box.arbitrary[Shape](state -> Shape.arbitrary(state[0], state[1]), 2, seed)
    case drawn[0]
        Box1(inner) =>
            return inner
"""


def test_a_derived_generator_is_deterministic_bounded_and_varied() -> None:
    module = compile_source(ARBITRARY)
    drawn = [plain(run(module, "draw", 3, seed)) for seed in range(40)]
    assert drawn == [plain(run(module, "draw", 3, seed)) for seed in range(40)]
    assert len(set(map(repr, drawn))) > 10
    depths = {as_int(run(module, "drawn_depth", 3, seed)) for seed in range(40)}
    assert depths <= {1, 2, 3, 4} and len(depths) > 1
    assert {as_int(run(module, "drawn_depth", 0, seed)) for seed in range(20)} == {1}
    assert plain(run(module, "boxed", 5)) == plain(run(module, "boxed", 5))


def test_a_generator_is_refused_where_no_value_can_be_chosen() -> None:
    with pytest.raises(
        QiecDiagnosticError, match="has a recursive field, so the family"
    ):
        compile_source(
            "family Stream : Type deriving (Arbitrary)\n"
            "    constructor More : Int * Stream -> Stream\n"
        )
    with pytest.raises(QiecDiagnosticError, match="family Vec is indexed"):
        compile_source(
            VECTORS.replace("deriving (Eq, Ord, Hash, Show)", "deriving (Arbitrary)")
        )
