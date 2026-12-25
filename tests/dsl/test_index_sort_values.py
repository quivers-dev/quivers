"""The elements of a finite index sort as values of the type it names.

An index sort whose constructors take no arguments, ``index Dir = Fwd |
Bwd``, is a finite set, and in a type position it denotes the closed family
of its constructors, as an enumerated object denotes the family of its
symbols. A binder over ``Dir`` is then a value of ``Dir`` by the rule every
finite type follows, and ``Dir`` is a part of sums, products, records,
variants, signatures and ``concat`` results as any finite type is. The
static index term ``Fwd`` and the value ``Fwd`` are one element in two
phases: the same name and the same position in declared order.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from quivers.cli import main
from quivers.dsl import Compiler, loads, parse
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec.axes import axis_elements, axis_size
from quivers.qiec.erasure import erase_axes
from quivers.qiec.axis_data import ModuleDeclarations
from quivers.qiec.canonical import tensor_shape
from quivers.qiec.content_hash import alpha_hash
from quivers.qiec.evaluator import RuntimeConstructor
from quivers.qiec.index_sort_types import index_sort_family, index_sort_type
from quivers.qiec.kinds import NAT, UserIndexSort
from tests.packages._support import isolate_git, package_manifest, write_package

from quivers.qiec.types import (
    AxisExtent,
    IndexLiteral,
    TypeApplication,
)

DIR = "index Dir = Fwd | Bwd\n\n"

DIRECTIONS = (
    DIR
    + """define directions() : Int !{} =
    return length(for d : Dir. d)

define all() : Dir[Dir] !{} =
    return for d : Dir. d
"""
)


def _value(source: str, entry: str, *arguments: object) -> object:
    """Run one computation of a module on the reference evaluator.

    Parameters
    ----------
    source : str
        The module.
    entry : str
        The computation.
    *arguments : object
        Its host arguments.

    Returns
    -------
    object
        Its value.
    """
    return loads(source).run(entry, *arguments).value  # type: ignore[arg-type]


def _refusal(source: str) -> QiecDiagnosticError:
    """The diagnostic a module is refused with.

    Parameters
    ----------
    source : str
        The module.

    Returns
    -------
    QiecDiagnosticError
        The refusal.
    """
    with pytest.raises(QiecDiagnosticError) as raised:
        loads(source)
    return raised.value


def _constructor_name(value: object) -> str:
    """The source name of a fieldless constructor value.

    Parameters
    ----------
    value : object
        A run's value.

    Returns
    -------
    str
        The constructor's name.
    """
    assert isinstance(value, RuntimeConstructor)
    assert value.fields == ()
    module = Compiler(parse(DIR + "define one() : Dir !{} =\n    return Fwd\n"))
    names = {item.id: item.name for item in module.qiec_module.constructors}
    built = index_sort_family(UserIndexSort(name="Dir", constructors=("Fwd", "Bwd")))
    names.update((item.id, item.name) for item in built.constructors)
    return names[value.constructor]


def test_a_binder_over_an_index_sort_is_a_value_of_it() -> None:
    assert int(_value(DIRECTIONS, "directions")) == 2  # type: ignore[call-overload]


def test_the_identity_tabulation_over_an_index_sort_is_its_elements_in_order() -> None:
    elements = _value(DIRECTIONS, "all")
    assert isinstance(elements, tuple)
    assert [_constructor_name(item) for item in elements] == ["Fwd", "Bwd"]
    module = Compiler(parse(DIRECTIONS)).qiec_module
    (all_,) = (item for item in module.computations if item.name == "all")
    split = tensor_shape(all_.type.result)
    assert split is not None
    element, (dimension,) = split
    assert isinstance(element, TypeApplication) and element.constructor.name == "Dir"
    assert isinstance(dimension, AxisExtent) and dimension.axis == element


def test_the_axis_over_an_index_sort_ranges_over_its_type_and_keeps_its_labels() -> (
    None
):
    module = Compiler(parse(DIRECTIONS)).qiec_module
    (all_,) = (item for item in module.computations if item.name == "all")
    split = tensor_shape(all_.type.result)
    assert split is not None
    (dimension,) = split[1]
    assert isinstance(dimension, AxisExtent)
    assert not isinstance(dimension.axis, UserIndexSort)
    elements = axis_elements(dimension.axis, ModuleDeclarations(module))
    assert [item.label for item in elements] == ["Fwd", "Bwd"]


TAKES_AND_RETURNS = (
    DIR
    + """define flip(d : Dir) : Dir !{} =
    return from_int[Dir](1 - int(d))

define pick() : Dir !{} =
    return Bwd

define main() : Int !{} =
    let p <- pick()
    let q <- flip(p)
    let r <- flip(Dir.Bwd)
    return 10 * int(p) + int(q) + 100 * int(r)
"""
)


def test_a_computation_takes_and_returns_an_element_of_an_index_sort() -> None:
    # pick is Bwd at 1, flip(Bwd) is Fwd at 0, and flip(Dir.Bwd) is Fwd again
    assert int(_value(TAKES_AND_RETURNS, "main")) == 10  # type: ignore[call-overload]


RECORD_AND_SUMMAND = (
    DIR
    + """family Seen : Type = <dir : Dir, flag : Bool>

define best() : {best : Dir, score : Real} !{} =
    let scores = for d : Dir. real(int(d)) + 0.5
    return {best = argmax(scores), score = 2.0}

define payload() : Int !{} =
    let read = case { dir(d) => 10 + int(d), flag(b) => 20 }
    let all = for s : Seen. read(s)
    return all[<dir = Bwd>] + 100 * all[<flag = true>]

define summand() : Int !{} =
    let read : Dir + Bool -> Int = case { inj[0](d) => int(d), inj[1](b) => 5 }
    let first = read(inj[0](Bwd))
    let second = read(inj[1](false))
    return first + 10 * second

define main() : Int !{} =
    let r <- best()
    return int(r.best)
"""
)


def test_a_record_field_holds_an_element_of_an_index_sort() -> None:
    assert int(_value(RECORD_AND_SUMMAND, "main")) == 1  # type: ignore[call-overload]


def test_a_variant_payload_over_an_index_sort_binds_a_value_of_it() -> None:
    assert int(_value(RECORD_AND_SUMMAND, "payload")) == 11 + 2000  # type: ignore[call-overload]


def test_a_sum_summand_over_an_index_sort_binds_a_value_of_it() -> None:
    assert int(_value(RECORD_AND_SUMMAND, "summand")) == 1 + 50  # type: ignore[call-overload]


ITEM = "index Item = Easy | Hard\n\n"

SUMMANDS = (
    ITEM
    + """define joined() : Real[Item + Bool] !{} =
    let x = for i : Item. real(int(i)) + 1.0
    let y = for b : Bool. 10.0
    return concat(x, y)

define paired() : Real[Item * Bool] !{} =
    return for p : Item * Bool. 1.0"""
)


def _result_type(source: str, name: str) -> object:
    """A computation's declared result type.

    Parameters
    ----------
    source : str
        The module.
    name : str
        The computation.

    Returns
    -------
    object
        Its result type.
    """
    module = Compiler(parse(source)).qiec_module
    (computation,) = (item for item in module.computations if item.name == name)
    return computation.type.result


def test_an_index_sort_is_a_summand_with_the_coproducts_size_and_labels() -> None:
    module = Compiler(parse(SUMMANDS)).qiec_module
    split = tensor_shape(_result_type(SUMMANDS, "joined"))  # type: ignore[arg-type]
    assert split is not None
    (dimension,) = split[1]
    assert isinstance(dimension, AxisExtent) and dimension.value == 4
    labels = [
        item.label for item in axis_elements(dimension.axis, ModuleDeclarations(module))
    ]
    assert labels == ["inj[0](Easy)", "inj[0](Hard)", "inj[1](false)", "inj[1](true)"]
    value = _value(SUMMANDS, "joined")
    assert isinstance(value, torch.Tensor)
    assert value.tolist() == [1.0, 2.0, 10.0, 10.0]


def test_concat_of_an_index_sort_axis_has_the_sum_type_by_content_hash() -> None:
    written = (
        ITEM
        + """define joined() : Real[Item + Bool] !{} =
    return for s : Item + Bool. 0.0
"""
    )
    assert alpha_hash(_result_type(SUMMANDS, "joined")) == alpha_hash(  # type: ignore[arg-type]
        _result_type(written, "joined")
    )


def test_an_index_sort_is_a_factor_of_a_product() -> None:
    split = tensor_shape(_result_type(SUMMANDS, "paired"))  # type: ignore[arg-type]
    assert split is not None
    (dimension,) = split[1]
    assert isinstance(dimension, AxisExtent) and dimension.value == 4


def test_a_binder_over_a_sum_with_an_index_sort_compares_with_another_binder() -> None:
    source = (
        ITEM
        + """define diagonal() : Int !{} =
    return sum over a : Item + Bool. sum over b : Item + Bool. select(a == b, 1, 0)
"""
    )
    assert int(_value(source, "diagonal")) == 4  # type: ignore[call-overload]


FUNCTOR = """signature Parts
    alphabet Words
    alphabet Slots

module Concrete : Parts
    export index Words = Short | Long
    export object Slots : {left, right, middle}

module Join(S : Parts)
    export define size() : Int !{} =
        return length(for w : S.Words + S.Slots. w)

module Joined = Join(Concrete)

define main() : Int !{} =
    let n <- Joined.size()
    return n
"""


def test_a_functor_joins_an_alphabet_realized_by_an_index_sort() -> None:
    assert int(_value(FUNCTOR, "main")) == 5  # type: ignore[call-overload]


def test_a_recursive_index_sort_is_refused_at_the_type_former() -> None:
    refusal = _refusal(
        "index N = Z | S(N)\n\ndefine f(x : Real[N]) : Real !{} =\n    return 0.0\n"
    )
    assert refusal.code == "qiec-kind"
    assert (refusal.line, refusal.column) == (3, 18)
    assert refusal.message == (
        "the index sort N is recursive: its constructor S takes an argument of N, "
        "so N is not finite and has no value type; N indexes a family as a static "
        "argument"
    )


def test_an_index_sort_and_its_type_have_one_size() -> None:
    three = "index Dir = Fwd | Up | Bwd\n\n"
    family = index_sort_family(
        UserIndexSort(name="Dir", constructors=("Fwd", "Up", "Bwd"))
    )
    module = Compiler(
        parse(three + "define f() : Real[Dir] !{} =\n    return [1.0, 2.0, 3.0]\n")
    )
    declarations = ModuleDeclarations(module.qiec_module)
    size = axis_size(
        TypeApplication(constructor=family.family.type_constructor), declarations
    )
    assert size == IndexLiteral(value=3, sort=size.sort)


def test_the_element_type_of_one_sort_is_one_type_in_every_module() -> None:
    first = Compiler(parse(DIR + "define f() : Dir !{} =\n    return Fwd\n"))
    second = Compiler(
        parse(DIR + "define g(d : Dir) : Int !{} =\n    return int(d)\n"),
        module_name="other",
    )
    (f,) = (item for item in first.qiec_module.computations if item.name == "f")
    (g,) = (item for item in second.qiec_module.computations if item.name == "g")
    assert f.type.result == g.parameters[0].type


def test_erasure_reads_an_index_sort_axis_as_an_enumerated_objects() -> None:
    def erased(source: str) -> tuple[object, object]:
        module = erase_axes(Compiler(parse(source)).qiec_module)
        (all_,) = (item for item in module.computations if item.name == "all")
        split = tensor_shape(all_.type.result)
        assert split is not None
        element, (dimension,) = split
        assert isinstance(element, TypeApplication)
        return element.constructor.name, dimension

    enumerated = DIRECTIONS.replace(DIR, "object Dir : {Fwd, Bwd}\n\n")
    sort_element, sort_dimension = erased(DIRECTIONS)
    object_element, object_dimension = erased(enumerated)
    assert sort_dimension == object_dimension == IndexLiteral(value=2, sort=NAT)
    assert sort_element == object_element == "Int"


STATIC = (
    DIR
    + """family Box(d : Dir) : Type
    constructor fwd_box : Box(Fwd)
    constructor bwd_box : Box(Bwd)

define tag[d : Dir](b : Box(d)) : Int !{} =
    return 1

define main() : Int !{} =
    let a <- tag[Dir.Fwd](fwd_box)
    let b <- tag[Fwd](fwd_box)
    let all = for e : Dir. int(e)
    return a + b + 10 * all[Fwd] + 100 * all[Dir.Bwd]
"""
)


def test_a_static_constructor_and_its_value_are_one_element() -> None:
    # the static argument is written bare or qualified; the value Fwd is at
    # position 0 and Dir.Bwd at 1, the positions of the sort's constructors
    assert int(_value(STATIC, "main")) == 2 + 100  # type: ignore[call-overload]


CHECKED = (
    DIRECTIONS
    + """
define two() : Bool !{} =
    let n <- directions()
    return n == 2

test "a binder over an index sort is a value of it" =
    expect two()
"""
)


@pytest.mark.parametrize("command", ["check", "test"])
def test_check_and_test_accept_a_binder_over_an_index_sort(
    command: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    module = tmp_path / "directions.qvr"
    module.write_text(CHECKED)
    arguments = [command, str(module)]
    if command == "test":
        arguments.append("--no-cache")
    assert main(arguments) == 0, capsys.readouterr()
    assert "__axis_" not in capsys.readouterr().out


DIRECTION_LIBRARY = (
    "export "
    + DIR
    + """export define flip(d : Dir) : Dir !{} =
    let all = for e : Dir. e
    return all[from_int[Dir](1 - int(d))]

export define count() : Int !{} =
    return length(for d : Dir. d)
"""
)

DIRECTION_USER = """import directions.lib as D

define main() : Int !{} =
    let e <- D.flip(D.Bwd)
    let n <- D.count()
    return 10 * n + int(e)
"""


def test_a_package_builds_and_imports_the_type_of_an_index_sort(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    isolate_git(monkeypatch, tmp_path)
    root = write_package(
        tmp_path / "directions",
        package_manifest(
            "directions", "0.1.0", modules=("directions.lib", "directions.user")
        ),
        {"directions.lib": DIRECTION_LIBRARY, "directions.user": DIRECTION_USER},
    )
    monkeypatch.chdir(root)
    assert main(["lock"]) == 0, capsys.readouterr()
    assert main(["build", "--offline"]) == 0, capsys.readouterr()


def test_a_bare_constructor_is_a_value_where_nothing_names_its_type() -> None:
    source = (
        "index Dir = Fwd | Bwd | Up\n\n"
        "define main() : Int !{} =\n    let d = Up\n    return int(d)\n"
    )
    value = loads(source).run("main").value
    assert isinstance(value, torch.Tensor)
    assert int(value.item()) == 2


def test_a_program_observes_labeled_data_over_an_object_of_the_sort() -> None:
    source = (
        "index Dir = Fwd | Bwd | Up\n\nobject Row : Dir\nobject Out : Real 1\n\n"
        "program p : Row -> Out\n"
        "    let mu <- sample Normal(loc=0.0, scale=1.0)\n"
        "    observe y : Row <- Normal(loc=mu, scale=1.0)\n"
        "    return y\nexport p\n"
    )
    run = loads(source).run(
        "p",
        data={
            "y": {
                "dims": ["Dir"],
                "coords": {"Dir": ["Up", "Fwd", "Bwd"]},
                "data": [3.0, 1.0, 2.0],
            }
        },
        sites={"mu": torch.tensor(0.0)},
        seed=0,
    )
    assert isinstance(run.value, torch.Tensor)
    assert run.value.tolist() == [1.0, 2.0, 3.0]


def test_a_module_s_declarations_order_a_sort_its_code_never_types() -> None:
    module = Compiler(
        parse("index Dir = Fwd | Bwd | Up\n\ndefine f() : Int !{} =\n    return 0\n")
    ).qiec_module
    sort = next(item for item in module.index_sorts if item.name == "Dir")
    declarations = ModuleDeclarations(module)
    assert axis_size(index_sort_type(sort), declarations) == IndexLiteral(
        value=3, sort=NAT
    )
