"""A derived fold is the catamorphism of its family's recursive group.

A family's recursive group is the strongly connected component of the
graph of families whose fields mention one another; its fold takes one
carrier per member and one algebra per constructor of every member, and
passes each field through the action of its type on the folds. These tests
compare each derived fold with the hand-written recursion it replaces, and
pin each refusal to a case where no action exists.
"""

from __future__ import annotations

from functools import cache

import pytest

from quivers.dsl import loads
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec.module import QiecModule

from tests.dsl.meta._support import as_int, run


def compile_source(source: str) -> QiecModule:
    """Load a module with its standard-library imports.

    Parameters
    ----------
    source : str
        The module's source.

    Returns
    -------
    QiecModule
        The checked module.
    """
    module = loads(source).qiec
    assert module is not None
    return module


ROWS = """import std.data as D

family Tree : Type deriving (Fold)
    constructor Leaf : Int -> Tree
    constructor Rows : D.List[Int * Tree] -> Tree

define leaves(t : Tree) : Int !{} =
    Tree.fold[Int](leaf, rows, t)
where
    define leaf(n : Int) : Int !{} =
        return 1
    define rows(xs : D.List[Int * Int]) : Int !{} =
        D.List.fold[Int * Int, Int](none, more, xs)
    where
        define none(u : Unit) : Int !{} =
            return 0
        define more(p : (Int * Int) * Int) : Int !{} =
            let (row, rest) = p
            let (key, count) = row
            return count + rest

define keys(t : Tree) : Int !{} =
    Tree.fold[Int](leaf, rows, t)
where
    define leaf(n : Int) : Int !{} =
        return 0
    define rows(xs : D.List[Int * Int]) : Int !{} =
        D.List.fold[Int * Int, Int](none, more, xs)
    where
        define none(u : Unit) : Int !{} =
            return 0
        define more(p : (Int * Int) * Int) : Int !{} =
            let (row, rest) = p
            let (key, inner) = row
            return key + inner + rest

define hand_leaves(t : Tree) : Int !{} =
    case t
        Leaf(_) =>
            return 1
        Rows(xs) =>
            hand_rows(xs)

define hand_rows(xs : D.List[Int * Tree]) : Int !{} =
    case xs
        D.Nil =>
            return 0
        D.Cons(row, rest) =>
            let (key, child) = row
            let here <- hand_leaves(child)
            let more <- hand_rows(rest)
            return here + more

define sample() : Tree !{} =
    return Rows(D.Cons((3, Leaf(1)), D.Cons((4, Rows(D.Cons((5, Leaf(2)), D.Cons((6, Leaf(7)), D.Nil)))), D.Cons((10, Rows(D.Nil)), D.Nil))))

define sample_leaves() : Int !{} =
    let t <- sample()
    leaves(t)

define sample_hand_leaves() : Int !{} =
    let t <- sample()
    hand_leaves(t)

define sample_keys() : Int !{} =
    let t <- sample()
    keys(t)
"""


def test_fold_reaches_the_trees_inside_a_list_of_pairs() -> None:
    module = compile_source(ROWS)
    assert as_int(run(module, "sample_leaves")) == 3
    assert as_int(run(module, "sample_hand_leaves")) == 3
    assert as_int(run(module, "sample_keys")) == 3 + 4 + 5 + 6 + 10


NESTED = """import std.data as D

family Shape : Type deriving (Fold)
    constructor Dot : Shape
    constructor Maybe : D.Option[Shape] -> Shape
    constructor Both : Shape * Shape -> Shape
    constructor Holes : D.List[D.Option[Shape]] -> Shape

define dots(s : Shape) : Int !{} =
    Shape.fold[Int](dot, maybe, both, holes, s)
where
    define dot(u : Unit) : Int !{} =
        return 1
    define maybe(o : D.Option[Int]) : Int !{} =
        case o
            D.None =>
                return 0
            D.Some(n) =>
                return n
    define both(p : Int * Int) : Int !{} =
        let (a, b) = p
        return a + b
    define holes(xs : D.List[D.Option[Int]]) : Int !{} =
        D.List.fold[D.Option[Int], Int](none, more, xs)
    where
        define none(u : Unit) : Int !{} =
            return 0
        define more(p : D.Option[Int] * Int) : Int !{} =
            let (o, rest) = p
            case o
                D.None =>
                    return 100 + rest
                D.Some(n) =>
                    return n + rest

define hand_dots(s : Shape) : Int !{} =
    case s
        Dot =>
            return 1
        Maybe(o) =>
            case o
                D.None =>
                    return 0
                D.Some(inner) =>
                    hand_dots(inner)
        Both(p) =>
            let (a, b) = p
            let x <- hand_dots(a)
            let y <- hand_dots(b)
            return x + y
        Holes(xs) =>
            hand_holes(xs)

define hand_holes(xs : D.List[D.Option[Shape]]) : Int !{} =
    case xs
        D.Nil =>
            return 0
        D.Cons(o, rest) =>
            let more <- hand_holes(rest)
            case o
                D.None =>
                    return 100 + more
                D.Some(inner) =>
                    let here <- hand_dots(inner)
                    return here + more

define sample() : Shape !{} =
    return Holes(D.Cons(D.Some(Both((Dot, Maybe(D.Some(Dot))))), D.Cons(D.None, D.Cons(D.Some(Maybe(D.None)), D.Cons(D.Some(Holes(D.Cons(D.Some(Dot), D.Nil))), D.Nil)))))

define derived() : Int !{} =
    let s <- sample()
    dots(s)

define hand() : Int !{} =
    let s <- sample()
    hand_dots(s)
"""


def test_fold_reaches_options_pairs_and_nested_containers() -> None:
    module = compile_source(NESTED)
    expected = 2 + 100 + 0 + 1
    assert as_int(run(module, "hand")) == expected
    assert as_int(run(module, "derived")) == expected


DENOTATIONS = """import std.data as D

family Ty : Type deriving (Eq)
    constructor Ent : Ty
    constructor Prop : Ty
    constructor Arrow : Ty, Ty -> Ty
    constructor Pair : Ty, Ty -> Ty

family Denotation : Type deriving (Fold)
    constructor Entity : Int -> Denotation
    constructor Proposition : D.List[Bool] -> Denotation
    constructor Graph : D.List[Int * Denotation] -> Denotation
    constructor Couple : Denotation, Denotation -> Denotation
    constructor Point : Denotation
    constructor Closure : D.List[Denotation], String -> Denotation

define fits(d : Denotation, ty : Ty) : Bool !{} =
    let check <- Denotation.fold[Ty -> Bool](entity, proposition, graph, couple, point, closure, d)
    return check(ty)
where
    define entity(e : Int) : Ty -> Bool !{} =
        return (t -> t == Ent : Ty -> Bool)
    define proposition(worlds : D.List[Bool]) : Ty -> Bool !{} =
        return (t -> t == Prop : Ty -> Bool)
    define graph(rows : D.List[Int * (Ty -> Bool)]) : Ty -> Bool !{} =
        return (t -> rows_fit(rows, t) : Ty -> Bool)
    define couple(parts : (Ty -> Bool) * (Ty -> Bool)) : Ty -> Bool !{} =
        let (left, right) = parts
        return (t -> pair_fits(left, right, t) : Ty -> Bool)
    define point(u : Unit) : Ty -> Bool !{} =
        return (t -> false : Ty -> Bool)
    define closure(c : D.List[Ty -> Bool] * String) : Ty -> Bool !{} =
        return (t -> false : Ty -> Bool)

define rows_fit(rows : D.List[Int * (Ty -> Bool)], t : Ty) : Bool !{} =
    case t
        Arrow(a, b) =>
            all_rows(rows, b)
        _ =>
            return false

define all_rows(rows : D.List[Int * (Ty -> Bool)], b : Ty) : Bool !{} =
    case rows
        D.Nil =>
            return true
        D.Cons(row, rest) =>
            let (entity, check) = row
            let here = check(b)
            if here then
                all_rows(rest, b)
            else
                return false

define pair_fits(left : Ty -> Bool, right : Ty -> Bool, t : Ty) : Bool !{} =
    case t
        Pair(a, b) =>
            let x = left(a)
            let y = right(b)
            return x && y
        _ =>
            return false

define hand_fits(d : Denotation, t : Ty) : Bool !{} =
    case d
        Entity(_) =>
            return t == Ent
        Proposition(_) =>
            return t == Prop
        Graph(rows) =>
            case t
                Arrow(a, b) =>
                    hand_rows_fit(rows, b)
                _ =>
                    return false
        Couple(x, y) =>
            case t
                Pair(a, b) =>
                    let l <- hand_fits(x, a)
                    let r <- hand_fits(y, b)
                    return l && r
                _ =>
                    return false
        Point =>
            return false
        Closure(_, _) =>
            return false

define hand_rows_fit(rows : D.List[Int * Denotation], b : Ty) : Bool !{} =
    case rows
        D.Nil =>
            return true
        D.Cons(row, rest) =>
            let (entity, d) = row
            let here <- hand_fits(d, b)
            if here then
                hand_rows_fit(rest, b)
            else
                return false

define relation() : Denotation !{} =
    return Graph(D.Cons((0, Graph(D.Cons((0, Proposition(D.Nil)), D.Cons((1, Proposition(D.Nil)), D.Nil)))), D.Cons((1, Graph(D.Cons((0, Proposition(D.Nil)), D.Nil))), D.Nil)))

define bad() : Denotation !{} =
    return Couple(Entity(0), Graph(D.Cons((0, Entity(1)), D.Nil)))

define relation_type() : Ty !{} =
    return Arrow(Ent, Arrow(Ent, Prop))

define pair_type() : Ty !{} =
    return Pair(Ent, Arrow(Ent, Prop))

define cases() : Int !{} =
    let r <- relation()
    let b <- bad()
    let rt <- relation_type()
    let pt <- pair_type()
    let a <- fits(r, rt)
    let ha <- hand_fits(r, rt)
    let c <- fits(b, pt)
    let hc <- hand_fits(b, pt)
    let e <- fits(r, pt)
    let he <- hand_fits(r, pt)
    let agree = (a == ha) && (c == hc) && (e == he)
    let code = select(a, 1, 0) + select(c, 2, 0) + select(e, 4, 0)
    return select(agree, code, 0 - 1)
"""


def test_fold_into_a_function_carrier_checks_a_denotation_against_a_type() -> None:
    module = compile_source(DENOTATIONS)
    # the relation fits e -> e -> t; the couple does not fit its pair type
    # (its graph's rows are entities); the relation is no pair
    assert as_int(run(module, "cases")) == 1


ADDRESSES = """import std.data as D

family Tree[A : Type] : Type deriving (Fold)
    constructor Tip : A, Int -> Tree[A]
    constructor Node : A, D.List[Tree[A]] -> Tree[A]

define addresses[A : Type](t : Tree[A]) : D.List[D.List[Int]] !{} =
    let at <- Tree.fold[A, D.List[Int] -> D.List[D.List[Int]]](tip, branch, t)
    return at(D.Nil)
where
    define tip(leaf : A * Int) : D.List[Int] -> D.List[D.List[Int]] !{} =
        return (here -> D.Cons(here, D.Nil) : D.List[Int] -> D.List[D.List[Int]])
    define branch(node : A * D.List[D.List[Int] -> D.List[D.List[Int]]]) : D.List[Int] -> D.List[D.List[Int]] !{} =
        let (label, children) = node
        return (here -> children_at(children, here, 0) : D.List[Int] -> D.List[D.List[Int]])

define children_at(children : D.List[D.List[Int] -> D.List[D.List[Int]]], here : D.List[Int], position : Int) : D.List[D.List[Int]] !{} =
    case children
        D.Nil =>
            return D.Nil
        D.Cons(child, rest) =>
            let mine = child(D.Cons(position, here))
            let later <- children_at(rest, here, position + 1)
            D.append[D.List[Int]](mine, later)

define hand_addresses[A : Type](t : Tree[A], here : D.List[Int]) : D.List[D.List[Int]] !{} =
    case t
        Tip(_, _) =>
            return D.Cons(here, D.Nil)
        Node(_, children) =>
            hand_children[A](children, here, 0)

define hand_children[A : Type](children : D.List[Tree[A]], here : D.List[Int], position : Int) : D.List[D.List[Int]] !{} =
    case children
        D.Nil =>
            return D.Nil
        D.Cons(child, rest) =>
            let mine <- hand_addresses[A](child, D.Cons(position, here))
            let later <- hand_children[A](rest, here, position + 1)
            D.append[D.List[Int]](mine, later)

define sample() : Tree[String] !{} =
    return Node("s", D.Cons(Tip("a", 0), D.Cons(Node("b", D.Cons(Tip("c", 1), D.Cons(Tip("d", 2), D.Nil))), D.Nil)))

define agree() : Bool !{} =
    let t <- sample()
    let derived <- addresses[String](t)
    let hand <- hand_addresses[String](t, D.Nil)
    D.List.eq[D.List[Int]](inner, derived, hand)
where
    define inner(p : D.List[Int] * D.List[Int]) : Bool !{} =
        let (a, b) = p
        D.List.eq[Int](same, a, b)
    where
        define same(q : Int * Int) : Bool !{} =
            let (x, y) = q
            return x == y

define count() : Int !{} =
    let t <- sample()
    let derived <- addresses[String](t)
    D.length[D.List[Int]](derived)
"""


def test_fold_threads_an_address_down_a_derivation_tree() -> None:
    module = compile_source(ADDRESSES)
    assert as_int(run(module, "count")) == 3
    assert bool(run(module, "agree"))


MUTUAL = """syntax Terms
    sorts
        Term : object
        Arguments : object
        Formula : object
        Name : data
    constructors
        NoArguments : Arguments
        Argument : Term, Arguments -> Arguments
        Function : Name, Arguments -> Term
        Shift : (x : Term).Term -> Term
        Predicate : Name, Arguments -> Formula
        Not : Formula -> Formula

deriving (Fold) for Terms.Arguments
deriving (Fold) for Terms.Formula

define size(t : Terms.Term) : Int !{} =
    Terms.Term.fold[Int, Int](function, shift, variable, none, argument, t)
where
    define function(name : String, args : Int) : Int !{} =
        return args + 1
    define shift(body : Int) : Int !{} =
        return body + 10
    define variable(i : Int) : Int !{} =
        return 100
    define none(u : Unit) : Int !{} =
        return 0
    define argument(head : Int, rest : Int) : Int !{} =
        return head + rest

define hand_size(t : Terms.Term) : Int !{} =
    case t
        Function(name, args) =>
            let n <- hand_arguments(args)
            return n + 1
        Shift(body) =>
            let n <- hand_size(body)
            return n + 10
        Terms.Term.var(i) =>
            return 100

define hand_arguments(a : Terms.Arguments) : Int !{} =
    case a
        NoArguments =>
            return 0
        Argument(head, rest) =>
            let x <- hand_size(head)
            let y <- hand_arguments(rest)
            return x + y

define atoms(f : Terms.Formula) : Int !{} =
    Terms.Formula.fold[Int](predicate, negation, f)
where
    define predicate(name : String, args : Terms.Arguments) : Int !{} =
        return 1
    define negation(inner : Int) : Int !{} =
        return inner

define sample() : Terms.Term !{} =
    return Function("f", Argument(Shift(Terms.Term.var(0)), Argument(Function("c", NoArguments), NoArguments)))

define derived() : Int !{} =
    let t <- sample()
    size(t)

define hand() : Int !{} =
    let t <- sample()
    hand_size(t)

define formula_atoms() : Int !{} =
    atoms(Not(Not(Predicate("p", NoArguments))))
"""


def test_mutually_recursive_sorts_fold_together() -> None:
    module = compile_source(MUTUAL)
    expected = 1 + (100 + 10) + 1
    assert as_int(run(module, "hand")) == expected
    assert as_int(run(module, "derived")) == expected
    assert as_int(run(module, "formula_atoms")) == 1


def test_a_sort_outside_every_cycle_keeps_its_one_carrier() -> None:
    module = compile_source(MUTUAL)
    fold = next(c for c in module.computations if c.name == "Terms.Formula.fold")
    assert [binder.name for binder in fold.telescope] == ["R"]


def test_the_group_fold_gives_every_member_the_same_algebras() -> None:
    module = compile_source(MUTUAL)
    names = {c.name for c in module.computations}
    assert {"Terms.Term.fold", "Terms.Arguments.fold"} <= names
    term = next(c for c in module.computations if c.name == "Terms.Term.fold")
    arguments = next(c for c in module.computations if c.name == "Terms.Arguments.fold")
    assert [binder.name for binder in term.telescope] == ["R0", "R1"]
    assert [p.type for p in term.parameters][:-1] == [
        p.type for p in arguments.parameters
    ][:-1]


STRUCTURAL = """family Shape : Type deriving (Fold)
    constructor Dot : Shape
    constructor Fan : (Int -> Shape) -> Shape
    constructor Either : Shape + Int -> Shape
    constructor Labeled : {left : Shape, tag : Int} -> Shape
    constructor Choice : <one : Shape, none> -> Shape

define dots(s : Shape) : Int !{} =
    Shape.fold[Int](dot, fan, either, labeled, choice, s)
where
    define dot(u : Unit) : Int !{} =
        return 1
    define fan(k : Int -> Int) : Int !{} =
        let a <- k(0)
        let b <- k(1)
        return a + b
    define either(e : Int + Int) : Int !{} =
        case e
            inj[0](n) =>
                return n
            inj[1](m) =>
                return 0
    define labeled(r : {left : Int, tag : Int}) : Int !{} =
        return r.left + r.tag
    define choice(c : <one : Int, none>) : Int !{} =
        case c
            one(n) =>
                return n
            none =>
                return 0

define hand(s : Shape) : Int !{} =
    case s
        Dot =>
            return 1
        Fan(g) =>
            let a <- hand(g(0))
            let b <- hand(g(1))
            return a + b
        Either(e) =>
            case e
                inj[0](inner) =>
                    hand(inner)
                inj[1](m) =>
                    return 0
        Labeled(r) =>
            let n <- hand(r.left)
            return n + r.tag
        Choice(c) =>
            case c
                one(inner) =>
                    hand(inner)
                none =>
                    return 0

define sample() : Shape !{} =
    let leaf = Labeled({left = Dot, tag = 10})
    let picked = Choice(<one = leaf>)
    let skipped = Choice(<none>)
    let mixed = Either(inj[0](picked))
    return Fan(n -> mixed)

define counted() : Int !{} =
    let s <- sample()
    let n <- dots(s)
    return n

define agree() : Bool !{} =
    let s <- sample()
    let a <- dots(s)
    let b <- hand(s)
    return a == b
"""


def test_fold_acts_through_functions_sums_records_and_variants() -> None:
    module = compile_source(STRUCTURAL)
    assert as_int(run(module, "counted")) == 22
    assert bool(run(module, "agree"))


FUNCTIONS = """import std.data as D

family Game[A : Type] : Type deriving (Fold)
    constructor Won : A -> Game[A]
    constructor Moves : (Int -> D.List[Int * Game[A]]) -> Game[A]
    constructor Paired : D.List[Int -> Game[A]] -> Game[A]
    constructor Nested : (Int -> Int -> Game[A]) -> Game[A]
    constructor Tagged : (Int -> {left : Game[A], tag : Int}) -> Game[A]
    constructor Chosen : (Int -> Game[A] + Int) -> Game[A]

define total(g : Game[Int]) : Int !{} =
    Game.fold[Int, Int](won, moves, paired, nested, tagged, chosen, g)
where
    define won(n : Int) : Int !{} =
        return n
    define moves(k : Int -> D.List[Int * Int]) : Int !{} =
        let xs <- k(2)
        let n <- sum_rows(xs)
        return n
    define paired(ks : D.List[Int -> Int]) : Int !{} =
        let n <- sum_calls(ks)
        return n
    define nested(k : Int -> Int -> Int) : Int !{} =
        let inner <- k(3)
        let n <- inner(4)
        return n
    define tagged(k : Int -> {left : Int, tag : Int}) : Int !{} =
        let r <- k(5)
        return r.left + r.tag
    define chosen(k : Int -> Int + Int) : Int !{} =
        let e <- k(6)
        case e
            inj[0](n) =>
                return n
            inj[1](m) =>
                return 0 - m

define sum_rows(xs : D.List[Int * Int]) : Int !{} =
    case xs
        D.Nil =>
            return 0
        D.Cons(p, tail) =>
            let rest <- sum_rows(tail)
            return p[0] * p[1] + rest

define sum_calls(ks : D.List[Int -> Int]) : Int !{} =
    case ks
        D.Nil =>
            return 0
        D.Cons(k, tail) =>
            let n <- k(7)
            let rest <- sum_calls(tail)
            return n + rest

define moves_total() : Int !{} =
    let g = Moves((n -> D.Cons((n, Won(10)), D.Cons((3, Won(n)), D.Nil)) : Int -> D.List[Int * Game[Int]]))
    let t <- total(g)
    return t

define paired_total() : Int !{} =
    let g = Paired(D.Cons((n -> Won(n) : Int -> Game[Int]), D.Cons((n -> Won(n + 1) : Int -> Game[Int]), D.Nil)))
    let t <- total(g)
    return t

define nested_total() : Int !{} =
    let g = Nested((m -> n -> Won(m * n) : Int -> Int -> Game[Int]))
    let t <- total(g)
    return t

define tagged_total() : Int !{} =
    let g = Tagged[Int]((n -> {left = Won(n), tag = 1} : Int -> {left : Game[Int], tag : Int}))
    let t <- total(g)
    return t

define chosen_total() : Int !{} =
    let g = Chosen[Int]((n -> inj[0](Won(n)) : Int -> Game[Int] + Int))
    let t <- total(g)
    return t
"""


@pytest.mark.parametrize(
    ("entry", "expected"),
    [
        ("moves_total", 26),
        ("paired_total", 15),
        ("nested_total", 12),
        ("tagged_total", 6),
        ("chosen_total", 6),
    ],
)
def test_fold_composes_with_a_function_whatever_its_result_holds(
    entry: str, expected: int
) -> None:
    assert as_int(run(_functions(), entry)) == expected


@cache
def _functions() -> QiecModule:
    """The module of functions into containers, functions, records and sums."""
    return compile_source(FUNCTIONS)


TENSOR = """family Quad[A : Type] : Type deriving (Fold)
    constructor Cell : A -> Quad[A]
    constructor Split : (Quad[A])[Fin 2, Fin 2] -> Quad[A]

define total(q : Quad[Int]) : Int !{} =
    Quad.fold[Int, Int](cell, split, q)
where
    define cell(n : Int) : Int !{} =
        return n
    define split(t : Int[Fin 2, Fin 2]) : Int !{} =
        return sum over i : Fin 2, j : Fin 2. t[i, j]

define four() : Int !{} =
    let q = Split(for i : Fin 2, j : Fin 2. Cell(int(i) + 2 * int(j)))
    let t <- total(q)
    return t
"""

SIDES = """object Side : {left, right}
family Bin : Type deriving (Fold)
    constructor Tip : Int -> Bin
    constructor Fork : Bin[Side] -> Bin

define total(q : Bin) : Int !{} =
    Bin.fold[Int](tip, fork, q)
where
    define tip(n : Int) : Int !{} =
        return n
    define fork(t : Int[Side]) : Int !{} =
        return t[left] + 10 * t[right]

define go() : Int !{} =
    let q = Fork(for s : Side. Tip(int(s) + 1))
    let t <- total(q)
    return t
"""


@pytest.mark.parametrize(
    ("source", "entry", "expected"), [(TENSOR, "four", 6), (SIDES, "go", 21)]
)
def test_fold_acts_on_every_entry_of_a_tensor(
    source: str, entry: str, expected: int
) -> None:
    assert as_int(run(compile_source(source), entry)) == expected


EXPRESSION = """family Expr[A : Type, B : Type] : Type deriving (Fold)
    constructor Atom : String, (A -> B !{}) -> Expr[A, B]
    constructor Compose[M : Type] : Expr[A, M], Expr[M, B] -> Expr[A, B]
    constructor Combine[L : Type, R : Type] : Expr[A, L], Expr[A, R], String, (L * R -> B !{}) -> Expr[A, B]

define count[A : Type, B : Type](term : Expr[A, B]) : Int !{} =
    Expr.fold[A, B, Int](atom, compose, combine, term)
where
    define atom(args : Atom.Fields[Int]) : Int !{} =
        let Atom.fields[X, Y](name, _) = args
        return 1
    define compose(left : Int, right : Int) : Int !{} =
        return 10 + left + right
    define combine(args : Combine.Fields[Int]) : Int !{} =
        let Combine.fields[X, Y, L, R](left, right, name, _) = args
        return 100 + left + right

define larger(x : Int) : Bool !{} =
    return x > 0

define increment(x : Int) : Int !{} =
    return x + 1

define keep(test : Bool, value : Int) : Int !{} =
    return select(test, value, 0)

define go() : Int !{} =
    let test = Atom[Int, Bool]("larger", larger)
    let inc = Atom[Int, Int]("increment", increment)
    let serial = Compose[Int, Bool, Int](inc, test)
    let both = Combine[Int, Int, Bool, Int](serial, inc, "keep", keep)
    count[Int, Int](both)
"""


def test_algebras_bind_the_hidden_types_of_composition_and_combination() -> None:
    """Each atom contributes one, a composition ten and a combination a hundred."""
    assert as_int(run(compile_source(EXPRESSION), "go")) == 113


def test_a_composition_alone_can_change_the_parameter_of_a_recursive_call() -> None:
    """There is no combining function here to force the choice of algebra."""
    source = EXPRESSION.split("    constructor Combine")[0]
    module = compile_source(source)
    assert any(computation.name == "Expr.fold" for computation in module.computations)


def test_a_growing_argument_at_a_bound_variable_is_refused_where_derived() -> None:
    source = EXPRESSION.split("    constructor Combine")[0].replace(
        "Expr[A, M]", "Expr[A, M * M]"
    )
    message = _refusal(source)
    assert "constructor Compose" in message
    assert "field arg0" in message


def _refusal(source: str) -> str:
    with pytest.raises(QiecDiagnosticError) as raised:
        compile_source(source)
    assert raised.value.code == "qiec-deriving"
    return str(raised.value)


def test_a_second_member_of_a_derived_group_is_refused() -> None:
    message = _refusal(
        MUTUAL.replace(
            "deriving (Fold) for Terms.Formula",
            "deriving (Fold) for Terms.Formula\nderiving (Fold) for Terms.Term",
        )
    )
    assert "Terms.Term already has the instance Terms.Term.fold" in message
    assert "derived with the recursive group of Terms.Arguments" in message


def test_a_nested_family_is_refused() -> None:
    message = _refusal(
        """family Nest[A : Type] : Type deriving (Fold)
    constructor Flat : A -> Nest[A]
    constructor Deeper : Nest[A * A] -> Nest[A]
"""
    )
    assert "field" in message and "Deeper" in message
    assert "at arguments other than its parameters" in message


def test_a_container_that_nests_itself_is_refused() -> None:
    message = _refusal(
        """family Nest[A : Type] : Type
    constructor Flat : A -> Nest[A]
    constructor Deeper : Nest[A * A] -> Nest[A]

family Tree : Type deriving (Fold)
    constructor Leaf : Tree
    constructor Many : Nest[Tree] -> Tree
"""
    )
    assert "Many" in message
    assert "inside Nest, whose fields reach ever larger arguments" in message


def test_a_negative_occurrence_is_refused_as_not_strictly_positive() -> None:
    message = _refusal(
        """family Bad : Type deriving (Fold)
    constructor Stop : Bad
    constructor Wrap : (Bad -> Int) -> Bad
"""
    )
    assert "Wrap" in message and "occurs negatively" in message
    assert "not strictly positive" in message


def test_members_with_different_parameters_are_refused() -> None:
    message = _refusal(
        """family Rose[A : Type] : Type deriving (Fold)
    constructor Node : A, Forest -> Rose[A]

family Forest : Type
    constructor Empty : Forest
    constructor Grow : Rose[Int], Forest -> Forest
"""
    )
    assert "mutually recursive but declare different parameters" in message


STATIC_ARGUMENTS = """import std.data as D

family Sized[n : Nat] : Type deriving (Fold)
    constructor Leaf : Real[Fin n] -> Sized[n]
    constructor Both : Sized[n], Sized[n] -> Sized[n]
    constructor All : D.List[Sized[n]] -> Sized[n]

define sized_leaves(t : Sized[2]) : Int !{} =
    Sized.fold[2, Int](leaf, both, every, t)
where
    define leaf(v : Real[Fin 2]) : Int !{} =
        return 1
    define both(p : Int * Int) : Int !{} =
        let (a, b) = p
        return a + b
    define every(xs : D.List[Int]) : Int !{} =
        D.List.fold[Int, Int](none, more, xs)
    where
        define none(u : Unit) : Int !{} =
            return 0
        define more(p : Int * Int) : Int !{} =
            let (a, b) = p
            return a + b

define sized() : Int !{} =
    let leaf = (Leaf([0.0, 1.0]) : Sized[2])
    let total <- sized_leaves(Both(leaf, All(D.Cons(leaf, D.Cons(leaf, D.Nil)))))
    return total

family Shelf[k : Nat, A : Type](m : Nat) : Type
    constructor Bare : Real[Fin k] -> Shelf[k, A](0)
    constructor Put[n : Nat] : A, Shelf[k, A](n) -> Shelf[k, A](n + 1)

family Stack[n : Nat] : Type deriving (Fold)
    constructor Stop : Int -> Stack[n]
    constructor Hold : Shelf[n, Stack[n]](1) -> Stack[n]

define stack_total(t : Stack[1]) : Int !{} =
    Stack.fold[1, Int](stop, hold, t)
where
    define stop(n : Int) : Int !{} =
        return n
    define hold(xs : Shelf[1, Int](1)) : Int !{} =
        case xs
            Put(count, _) =>
                return count + 100

define stack() : Int !{} =
    let total <- stack_total(Hold(Put(Stop(7), Bare([0.0]))))
    return total

family Box[A : Type] : Type
    constructor Pack[B : Type] : A, D.List[B] -> Box[A]

family Tagged[B : Type] : Type deriving (Fold)
    constructor Tag : B -> Tagged[B]
    constructor Boxed : Box[Tagged[B]] -> Tagged[B]

define tag_total(t : Tagged[Int]) : Int !{} =
    Tagged.fold[Int, Int](tag, boxed, t)
where
    define tag(n : Int) : Int !{} =
        return n
    define boxed(b : Box[Int]) : Int !{} =
        case b
            Pack[C](n, _) =>
                return n + 10

define tagged() : Int !{} =
    let total <- tag_total(Boxed(Pack[Tagged[Int], Real](Tag(5), D.Nil)))
    return total

family Swap[A : Type, B : Type] : Type
    constructor Done : Swap[A, B]
    constructor Turn : A, Swap[B, A] -> Swap[A, B]

family Turned : Type deriving (Fold)
    constructor Unit0 : Int -> Turned
    constructor Turns : Swap[Turned, Int] -> Turned

define turn_total(t : Turned) : Int !{} =
    Turned.fold[Int](one, turns, t)
where
    define one(n : Int) : Int !{} =
        return n
    define turns(s : Swap[Int, Int]) : Int !{} =
        let total <- weigh(s)
        return total
    define weigh(s : Swap[Int, Int]) : Int !{} =
        case s
            Done =>
                return 0
            Turn(a, rest) =>
                let later <- weigh(rest)
                return a + 2 * later

define swapped() : Int !{} =
    let total <- turn_total(Turns(Turn(Unit0(1), Turn(10, Turn(Unit0(100), Done)))))
    return total
"""


@cache
def _static_arguments() -> QiecModule:
    return compile_source(STATIC_ARGUMENTS)


@pytest.mark.parametrize(
    ("entry", "expected"),
    [("sized", 3), ("stack", 107), ("tagged", 15), ("swapped", 421)],
)
def test_fold_reads_each_static_argument_at_its_own_binder(
    entry: str, expected: int
) -> None:
    """A family over an index parameter, a container whose index parameter
    precedes its type parameter and whose constructor binds the name an
    argument mentions, a constructor's own type binder of the family
    parameter's name, and a container that exchanges its parameters."""
    assert as_int(run(_static_arguments(), entry)) == expected


@pytest.mark.parametrize(
    "containers",
    [
        """family Nest[A : Type] : Type
    constructor Flat : Nest[A]
    constructor Deeper : A, Other[A * A] -> Nest[A]

family Other[A : Type] : Type
    constructor Back : Nest[A] -> Other[A]
""",
        """family Hold[A : Type] : Type
    constructor Held : A -> Hold[A]

family Nest[A : Type] : Type
    constructor Flat : Nest[A]
    constructor Deeper : Hold[Nest[A * A]] -> Nest[A]
""",
    ],
    ids=["through another container", "inside another's argument"],
)
def test_containers_that_nest_through_each_other_are_refused(containers: str) -> None:
    message = _refusal(
        containers
        + """
family Tree : Type deriving (Fold)
    constructor Leaf : Tree
    constructor Many : Nest[Tree] -> Tree
"""
    )
    assert "Many" in message
    assert "inside Nest, whose fields reach ever larger arguments" in message


@pytest.mark.parametrize(
    "container",
    [
        """family Ghost[A : Type] : Type
    constructor Seen : Ghost[A]

family Nest[A : Type, B : Type] : Type
    constructor Flat : A -> Nest[A, B]
    constructor Deeper : Ghost[Nest[A * A, B]] -> Nest[A, B]
""",
        """family Nest[A : Type, B : Type] : Type
    constructor Flat : A -> Nest[A, B]
    constructor Deeper : A, Nest[Int, B * B] -> Nest[A, B]
""",
    ],
    ids=["an argument no field holds", "arguments free of the group"],
)
def test_a_container_reached_at_finitely_many_types_folds(container: str) -> None:
    """The nesting grows only where the fold does not act: inside an argument
    its family holds no value of, or at arguments that hold no member."""
    source = (
        container
        + """
family Tree : Type deriving (Fold)
    constructor Leaf : Int -> Tree
    constructor Many : Nest[Tree, Int] -> Tree

define total(t : Tree) : Int !{} =
    Tree.fold[Int](leaf, many, t)
where
    define leaf(n : Int) : Int !{} =
        return n
    define many(xs : Nest[Int, Int]) : Int !{} =
        case xs
            Flat(n) =>
                return n + 1
            _ =>
                return 0

define entry() : Int !{} =
    let n <- total(Many(Flat(Leaf(4))))
    return n
"""
    )
    assert as_int(run(compile_source(source), "entry")) == 5
