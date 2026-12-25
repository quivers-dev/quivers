"""Bidirectional elaboration of QIEC values.

Constructors are ordinary names. These tests pin what the elaborator infers,
what it refuses (an ambiguous name in checking and synthesis positions, an
inferred static argument that conflicts with an explicit one, a field of the
wrong type, a non-dependent motive where a dependent one is needed), and that
the annotation form the release migration writes elaborates to exactly the
module the released ``construct ... as`` form did.
"""

from __future__ import annotations

import pytest
import torch

from quivers.dsl import parse
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.dsl.qiec_lowering import lower_qvr_to_qiec
from quivers.qiec import QiecModule, run_named, validate_module
from quivers.qiec.evaluator import RuntimeConstructor
from quivers.qiec.terms import Bind, ConstructorValue, Return, Var
from quivers.qiec.types import IndexConstructor, TypeApplication
from quivers.cli.migrations import v0_97_0_to_v0_98_0 as arity_hop
from quivers.cli.migrations._features import migrate_with
from quivers.cli.migrations.v0_97_0_to_v0_98_0 import arity_lists
from tests.cli._migration_support import migrate_feature


DECLARATIONS = """\
index Nat = Z | S(Nat)

family Vec[A : Type](n : Nat) : Type
    constructor Nil : Vec[A](Z)
    constructor Cons[m : Nat] : A, Vec[A](m) -> Vec[A](S(m))

family Tree : Type
    constructor Leaf : Int -> Tree
    constructor Node : Tree, Tree -> Tree

family Rose : Type
    constructor Leaf : Int -> Rose
    constructor Branch : Rose -> Rose
"""


def _module(body: str, declarations: str = DECLARATIONS) -> QiecModule:
    """Lower declarations and a body, validating the result.

    Parameters
    ----------
    body : str
        Computations written after the declarations.
    declarations : str
        The declarations.

    Returns
    -------
    QiecModule
        The checked module.
    """
    module = lower_qvr_to_qiec(
        parse(declarations + "\n" + body), module_name="values", file_path="v.qvr"
    )
    validate_module(module)
    return module


def _refusal(body: str) -> QiecDiagnosticError:
    """The diagnostic a body is refused with.

    Parameters
    ----------
    body : str
        Computations written after the declarations.

    Returns
    -------
    QiecDiagnosticError
        The refusal.
    """
    with pytest.raises(QiecDiagnosticError) as caught:
        _module(body)
    return caught.value


def _returned(module: QiecModule, name: str) -> ConstructorValue:
    """The constructor value a computation returns directly.

    Parameters
    ----------
    module : QiecModule
        The module.
    name : str
        The computation.

    Returns
    -------
    ConstructorValue
        The returned value.
    """
    body = next(item.body for item in module.computations if item.name == name)
    assert isinstance(body, Return)
    assert isinstance(body.value, ConstructorValue)
    return body.value


def test_the_expected_type_fixes_every_static_argument() -> None:
    module = _module(
        """\
define pair(a : Real, b : Real) : Vec[Real](S(S(Z))) !{} =
    return Cons(a, Cons(b, Nil))
"""
    )
    value = _returned(module, "pair")
    assert isinstance(value.result_type, TypeApplication)
    real, length = value.result_type.arguments
    assert isinstance(length, IndexConstructor) and length.name == "S"
    inner = value.fields[1]
    assert isinstance(inner, ConstructorValue)
    assert inner.static_arguments[0] == real
    result = run_named(
        module,
        "pair",
        (
            torch.tensor(1.0, dtype=torch.float64),
            torch.tensor(2.0, dtype=torch.float64),
        ),
    ).value
    assert isinstance(result, RuntimeConstructor)


def test_fields_infer_static_arguments_where_no_type_is_expected() -> None:
    module = _module(
        """\
define sum2(a : Real, b : Real) : Real !{} =
    let v = Cons(a, Cons(b, Nil))
    let Cons(x, rest) = v
    case rest
        Cons(y, _) =>
            return x + y
"""
    )
    total = run_named(
        module,
        "sum2",
        (
            torch.tensor(1.5, dtype=torch.float64),
            torch.tensor(2.0, dtype=torch.float64),
        ),
    ).value
    assert float(total) == 3.5


def test_explicit_static_arguments_need_no_expected_type() -> None:
    module = _module(
        """\
define one(a : Real) : Real !{} =
    let v = Cons[Real, Z](a, Nil)
    case v
        Cons(x, _) =>
            return x
"""
    )
    assert (
        float(run_named(module, "one", (torch.tensor(4.0, dtype=torch.float64),)).value)
        == 4.0
    )


@pytest.mark.parametrize(
    ("body", "where"),
    [
        (
            "define f(n : Int) : Int !{} =\n    let t = Leaf(n)\n    return n\n",
            "where no type is expected",
        ),
        (
            "define f[A : Type](n : Int, a : A) : A !{} =\n    return Leaf(n)\n",
            "against A",
        ),
        (
            "define f(n : Int) : Int !{} =\n    let t = (Leaf(n) : Int)\n    return n\n",
            "against Int",
        ),
    ],
)
def test_a_name_two_families_declare_is_ambiguous_and_lists_both(
    body: str, where: str
) -> None:
    error = _refusal(body)
    assert error.code == "qiec-ambiguous"
    message = str(error)
    assert where in message
    assert "Tree.Leaf" in message and "Rose.Leaf" in message


def test_the_expected_family_or_a_qualification_selects_the_constructor() -> None:
    module = _module(
        """\
define tree(n : Int) : Tree !{} =
    return Leaf(n)

define rose(n : Int) : Rose !{} =
    return Branch(Leaf(n))

define qualified(n : Int) : Int !{} =
    let t = Tree.Leaf(n)
    case t
        Leaf(k) =>
            return k
        Node(_, _) =>
            return 0
"""
    )
    tree, rose = _returned(module, "tree"), _returned(module, "rose")
    assert tree.constructor != rose.constructor
    inner = rose.fields[0]
    assert isinstance(inner, ConstructorValue)
    assert inner.constructor != tree.constructor
    assert int(run_named(module, "qualified", (torch.tensor(9),)).value) == 9


def test_patterns_are_never_ambiguous_because_the_scrutinee_selects() -> None:
    module = _module(
        """\
define size(t : Rose) : Int !{} =
    case t
        Leaf(n) =>
            return n
        Branch(inner) =>
            let k <- size(inner)
            return k + 1

define probe(n : Int) : Int !{} =
    let s <- size(Branch(Branch(Leaf(n))))
    return s
"""
    )
    assert int(run_named(module, "probe", (torch.tensor(5),)).value) == 7


def test_an_inferred_static_argument_conflicting_with_an_explicit_one_is_refused() -> (
    None
):
    error = _refusal(
        """\
define f(x : Real) : Vec[Int](S(Z)) !{} =
    return (Cons[Real, Z](x, Nil) : Vec[Int](S(Z)))
"""
    )
    assert error.code == "qiec-index"
    message = str(error)
    assert "given as Real" in message
    assert "inferred as Int" in message


def test_a_field_of_the_wrong_type_is_refused_with_both_types() -> None:
    error = _refusal(
        """\
define f(x : Real) : Vec[Real](S(Z)) !{} =
    return Cons[Real, Z](true, Nil)
"""
    )
    assert "field 1 of 'Cons' has type Bool, expected Real" in str(error)


def test_a_constructor_of_another_family_is_refused_against_the_expected_type() -> None:
    error = _refusal(
        """\
define f(n : Int) : Vec[Int](Z) !{} =
    return Branch(Leaf(n))
"""
    )
    assert "constructor 'Branch' builds Rose, but Vec[Int, Z] is expected" in str(error)


def test_an_unconstrained_static_argument_is_refused() -> None:
    error = _refusal(
        """\
define f(n : Int) : Int !{} =
    let v = Nil
    return n
"""
    )
    assert "cannot infer static argument 'A' of constructor 'Nil'" in str(error)


def test_an_inferred_motive_is_read_under_each_branchs_equations() -> None:
    """Without a motive, each branch produces the expected type, read under
    the index equations the branch establishes: ``Vec[Real](n)`` is
    ``Vec[Real](Z)`` in the ``Nil`` branch."""
    module = _module(
        """\
define copy[n : Nat](xs : Vec[Real](n)) : Vec[Real](n) !{} =
    case xs
        Nil =>
            return Nil
        Cons(x, rest) =>
            return Cons(x, rest)

define probe(a : Real) : Real !{} =
    let ys <- copy[S(Z)](Cons(a, Nil))
    case ys
        Cons(y, _) =>
            return y
"""
    )
    assert (
        float(
            run_named(module, "probe", (torch.tensor(2.5, dtype=torch.float64),)).value
        )
        == 2.5
    )


def test_an_expected_type_the_branch_equations_contradict_is_refused() -> None:
    error = _refusal(
        """\
define wrong[n : Nat](xs : Vec[Real](n)) : Vec[Real](n) !{} =
    case xs
        Nil =>
            return Cons(1.0, Nil)
        Cons(x, rest) =>
            return Cons(x, rest)
"""
    )
    assert "builds Vec[Real, S(_)], but Vec[Real, Z] is expected" in str(error)


def test_a_case_without_a_motive_is_checked_against_the_result_type() -> None:
    module = _module(
        """\
define h(t : Tree) : Int !{} =
    case t
        Leaf(k) =>
            return k
        Node(l, _) =>
            let left <- h(l)
            return left - 1

define probe(n : Int) : Int !{} =
    let r <- h(Node(Node(Leaf(n), Leaf(0)), Leaf(1)))
    return r
"""
    )
    assert int(run_named(module, "probe", (torch.tensor(10),)).value) == 8


def test_constructors_are_partially_applied_in_collection_lambdas() -> None:
    module = _module(
        """\
define leaves(xs : Int[Fin 3]) : Int !{} =
    let ts = map(xs, Leaf)
    return 0
""",
        declarations="""\
family Tree : Type
    constructor Leaf : Int -> Tree
    constructor Node : Tree, Tree -> Tree
""",
    )
    assert any(item.name == "leaves" for item in module.computations)


# ---------------------------------------------------------------------------
# The release migration's annotation form elaborates as construct did.
# ---------------------------------------------------------------------------

_RELEASED = """\
index Nat = Z | S(Nat)

family Vec[A : Type](n : Nat) : Type
    constructor Nil : Vec[A](Z)
    constructor Cons[m : Nat] : A * Vec[A](m) -> Vec[A](S(m))

define length[A : Type, n : Nat](xs : Vec[A](n)) : Int !{} =
    case xs motive (m : Nat) => Int
        Nil =>
            return 0
        Cons[k](head, tail) =>
            let rest <- length[A, k](tail)
            return 1 + rest

define fold[n : Nat](xs : Vec[Real](n), acc : Real) : Real !{} =
    case xs motive (m : Nat) => Real
        Nil =>
            return acc
        Cons[k](head, tail) =>
            let rest <- fold[k](tail, acc + head)
            return rest

define triple(a : Real, b : Real, c : Real) : Vec[Real](S(S(S(Z)))) !{} =
    let last = construct Cons[Real, Z](c, construct Nil[Real]() as Vec[Real](Z)) as Vec[Real](S(Z))
    let pair = construct Cons[Real, S(Z)](b, last) as Vec[Real](S(S(Z)))
    return construct Cons[Real, S(S(Z))](a, pair) as Vec[Real](S(S(S(Z))))

define total(a : Real, b : Real, c : Real) : Real !{} =
    let xs <- triple(a, b, c)
    let count <- length[Real, S(S(S(Z)))](xs)
    let sum <- fold[S(S(S(Z)))](xs, 0.0)
    return sum + count
"""

_IDIOMATIC = _RELEASED.replace(
    """    let last = construct Cons[Real, Z](c, construct Nil[Real]() as Vec[Real](Z)) as Vec[Real](S(Z))
    let pair = construct Cons[Real, S(Z)](b, last) as Vec[Real](S(S(Z)))
    return construct Cons[Real, S(S(Z))](a, pair) as Vec[Real](S(S(S(Z))))""",
    """    return Cons(a, Cons(b, Cons(c, Nil)))""",
)


def _comma_arities(source: str) -> str:
    """A source whose constructor arities are written as the current comma lists.

    Parameters
    ----------
    source : str
        A source of the v0.97.0 surface, where ``A * B -> C`` was a
        constructor of two fields.

    Returns
    -------
    str
        The source with each such arity rewritten by the hop's
        `arity_lists` feature, so the current compiler reads two fields.
    """
    return migrate_with(
        (arity_lists.FEATURE,),
        source.encode("utf-8"),
        source_revision=arity_hop.SOURCE_REVISION,
        target_revision=arity_hop.TARGET_REVISION,
    ).decode("utf-8")


def test_the_migrated_annotation_form_elaborates_to_the_released_module() -> None:
    migrated = migrate_feature("construct_annotations", _RELEASED).decode("utf-8")
    assert "construct" not in migrated.replace("constructor", "")
    assert "(Cons[Real, S(S(Z))](a, pair) : Vec[Real](S(S(S(Z)))))" in migrated
    module = lower_qvr_to_qiec(
        parse(_comma_arities(migrated)), module_name="golden", file_path="g.qvr"
    )
    validate_module(module)
    arguments = tuple(torch.tensor(x, dtype=torch.float64) for x in (1.0, 2.0, 3.0))
    assert float(run_named(module, "total", arguments).value) == 9.0
    idiomatic = lower_qvr_to_qiec(
        parse(_comma_arities(_IDIOMATIC)), module_name="golden", file_path="g.qvr"
    )
    assert float(run_named(idiomatic, "total", arguments).value) == 9.0
    released_triple = next(c for c in module.computations if c.name == "triple")
    idiomatic_triple = next(c for c in idiomatic.computations if c.name == "triple")
    assert _returned_value(idiomatic_triple.body) == _final_value(released_triple.body)


def _returned_value(body: object) -> object:
    """The value a ``return`` returns.

    Parameters
    ----------
    body : object
        A computation that is a ``return``.

    Returns
    -------
    object
        The returned value.
    """
    assert isinstance(body, Return)
    return body.value


def _final_value(body: object) -> object:
    """The value the last ``return`` of a chain of pure binds returns, inlined.

    Parameters
    ----------
    body : object
        A chain of ``let x = v`` binds ending in a ``return``.

    Returns
    -------
    object
        The returned value with every bound local replaced by its value.
    """
    bindings: dict[str, object] = {}
    while isinstance(body, Bind):
        assert isinstance(body.first, Return)
        bindings[body.binder.name] = body.first.value
        body = body.then
    assert isinstance(body, Return)
    return _inline(body.value, bindings)


def _inline(value: object, bindings: dict[str, object]) -> object:
    """Replace references to bound locals in a constructor value.

    Parameters
    ----------
    value : object
        A value built of constructors, variables, and locals.
    bindings : dict[str, object]
        The bound values.

    Returns
    -------
    object
        The value with locals inlined.
    """
    if isinstance(value, Var):
        bound = bindings.get(value.local.name)
        return value if bound is None else _inline(bound, bindings)
    if isinstance(value, ConstructorValue):
        return value.with_(fields=tuple(_inline(f, bindings) for f in value.fields))
    return value


@pytest.mark.parametrize(
    "call",
    ["kept(p.copy)", "by_record({copy = p.copy})"],
    ids=["projection", "record"],
)
def test_an_extent_binder_is_read_off_a_tensor_argument_s_shape(call: str) -> None:
    module = _module(
        f"""\
record Weights {{copy : Real[Fin 3]}}

define kept[s : Nat](copy : Real[Fin s]) : Real[Fin s] !{{}} =
    return copy

define by_record[s : Nat](r : {{copy : Real[Fin s]}}) : Real[Fin s] !{{}} =
    return r.copy

define made() : Weights !{{}} =
    return {{copy = [0.1, 0.2, 0.3]}}

define main() : Real[Fin 3] !{{}} =
    let p <- made()
    let t <- {call}
    return t
""",
        declarations="",
    )
    # main checks at Real[Fin 3] only if the call solved s = 3
    value = run_named(module, "main", ()).value
    assert isinstance(value, torch.Tensor)
    assert value.tolist() == pytest.approx([0.1, 0.2, 0.3])


def test_an_extent_binder_read_off_two_shapes_must_agree() -> None:
    with pytest.raises(QiecDiagnosticError) as raised:
        _module(
            """\
define paired[s : Nat](a : Real[Fin s], b : Real[Fin s]) : Real !{} =
    return 0.0

define main() : Real !{} =
    let t <- paired([1.0, 2.0], [1.0, 2.0, 3.0])
    return t
""",
            declarations="",
        )
    # the first argument fixes s = 2, so the second, checked against
    # Real[Fin 2], is refused at its own literal
    assert (
        "list literal has 3 entries where Real[Fin 2] is expected"
        in raised.value.message
    )
    assert ":6:32:" in str(raised.value)
