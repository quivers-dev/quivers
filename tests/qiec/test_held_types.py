"""What values of a type hold, against the closure of its instances.

The reading of declarations is compared with the instances themselves:
starting from one closed application, every constructor's fields are read at
its arguments, and so on until nothing new is met or far more instances are
met than a finite closure of these small declarations can have.
"""

from __future__ import annotations

from collections.abc import Callable
from random import Random

import pytest

from quivers.qiec._deduction_guards import GuardCarriers
from quivers.qiec._held_types import HeldTypes, OpenedFamily
from quivers.qiec.axes import (
    constructor_field_types,
    enumerated_types,
    product_components,
)
from quivers.qiec.erasure import ModuleFamilies
from quivers.qiec.host_values import host_sum
from quivers.qiec.module import QiecModule, declaration_registry
from quivers.qiec.types import BOOL, TypeApplication, TypeExpr, render_static
from tests.dsl.meta._support import compile_source

_LIMIT = 400
"""More instances than a finite closure of three small families has."""

_WIDEST = 5000
"""More applications than an argument has when no cycle of arguments grows:
at most six parameters, each at most quadrupled once."""


def _size(type_: TypeExpr) -> int:
    """The number of applications in a type."""
    if not isinstance(type_, TypeApplication):
        return 1
    return 1 + sum(
        _size(item) for item in type_.arguments if isinstance(item, TypeApplication)
    )


def _probe(declarations: str, type_: str) -> tuple[QiecModule, TypeApplication]:
    """A module and one closed application of its families.

    Parameters
    ----------
    declarations : str
        The declarations.
    type_ : str
        The application, as written.

    Returns
    -------
    tuple[QiecModule, TypeApplication]
        The checked module and the lowered type.
    """
    module = compile_source(
        f"{declarations}\ndefine probe(x : {type_}) : Real !{{}} =\n    return 1.0\n"
    )
    (probe,) = [item for item in module.computations if item.name.endswith("probe")]
    found = probe.parameters[0].type
    assert isinstance(found, TypeApplication)
    return module, found


def _outermost(type_: TypeExpr) -> tuple[TypeApplication, ...]:
    """The families applied in a type outside any other family's arguments."""
    components = product_components(type_)
    if components is not None:
        return tuple(item for part in components for item in _outermost(part))
    return (type_,) if isinstance(type_, TypeApplication) else ()


def _closure(
    module: QiecModule, start: TypeApplication
) -> tuple[set[TypeApplication], bool]:
    """The family instances held below one, and whether they are all of them."""
    by_type = {item.type_constructor: item for item in module.families}
    constructors = {item.id: item for item in module.constructors}
    found: set[TypeApplication] = set()
    pending = [start]
    while pending and len(found) < _LIMIT:
        current = pending.pop(0)
        family = by_type.get(current.constructor)
        if family is None:
            continue
        for identity in family.constructors:
            for field in constructor_field_types(
                family, constructors[identity], current
            ):
                for instance in _outermost(field):
                    if instance.constructor not in by_type:
                        continue
                    if _size(instance) > _WIDEST:
                        return found, False
                    if instance not in found:
                        found.add(instance)
                        pending.append(instance)
    return found, not pending


def _declarations(random: Random) -> str:
    """Three families of one or two parameters with random fields."""
    arity = {f"F{index}": random.choice((1, 1, 2)) for index in range(3)}

    def type_(depth: int, parameters: str) -> str:
        """A random type over some parameters."""
        kind = random.random()
        if depth == 0 or kind < 0.45:
            return random.choice((*parameters, *parameters, "Bool"))
        if kind < 0.6:
            return f"({type_(depth - 1, parameters)} * {type_(depth - 1, parameters)})"
        name = random.choice(tuple(arity))
        arguments = ", ".join(type_(depth - 1, parameters) for _ in range(arity[name]))
        return f"{name}[{arguments}]"

    lines: list[str] = []
    for name, count in arity.items():
        parameters = "AB"[:count]
        binders = ", ".join(f"{item} : Type" for item in parameters)
        applied = f"{name}[{', '.join(parameters)}]"
        lines += [
            f"family {name}[{binders}] : Type",
            f"    constructor Stop{name} : {applied}",
        ]
        if random.random() < 0.8:
            fields = ", ".join(
                type_(2, parameters) for _ in range(random.choice((1, 2)))
            )
            lines.append(f"    constructor Hold{name} : {fields} -> {applied}")
        lines.append("")
    start = ", ".join(["Bool"] * arity["F0"])
    lines += ["family Start : Type", f"    constructor Begin : F0[{start}] -> Start"]
    return "\n".join(lines) + "\n"


def test_the_reading_agrees_with_the_closure_of_instances() -> None:
    """Families held, recursion and growth, each read off the instances."""
    answers: set[tuple[bool, bool]] = set()
    for seed in range(120):
        declarations = _declarations(Random(seed))
        module, start = _probe(declarations, "Start")
        held = enumerated_types(ModuleFamilies(module))
        declared = {item.type_constructor: item for item in module.families}
        instances, finite = _closure(module, start)
        read = {
            item
            for item in held.types_in(start)
            if isinstance(item, TypeApplication) and item.constructor in declared
        }
        assert {item.constructor for item in read} == {
            start.constructor,
            *(item.constructor for item in instances),
        }, declarations
        assert any(map(held.holds_ever_larger, read)) is not finite, declarations
        for constructor, family in declared.items():
            # Bool holds no family, so what is met is the declaration's own.
            plain = TypeApplication(
                constructor=constructor, arguments=(BOOL,) * len(family.parameters)
            )
            below, _ = _closure(module, plain)
            recursive = constructor in {item.constructor for item in below}
            assert held.is_recursive(plain) is recursive, declarations
            answers.add((recursive, held.holds_ever_larger(plain)))
    assert answers == {(False, False), (True, False), (True, True)}


_NEST = """\
family Nest[A : Type] : Type
    constructor Flat : A -> Nest[A]
    constructor Deeper : Nest[A * A] -> Nest[A]
"""

_OPTION = """\
family Option[A : Type] : Type
    constructor None : Option[A]
    constructor Some : A -> Option[A]
"""

_LATER = """\
family Later[A : Type, B : Type] : Type
    constructor Now : A -> Later[A, B]
    constructor Next : Later[B, Int + Bool] -> Later[A, B]
"""

_GHOST = """\
family Ghost[A : Type] : Type
    constructor Seen : Ghost[A]
"""


@pytest.mark.parametrize(
    ("declarations", "type_", "found"),
    [
        (_NEST, "Nest[Bool]", None),
        (_NEST, "Nest[Bool + Int]", "(Bool + Int)"),
        (_OPTION, "Option[Option[Bool + Int]]", "(Bool + Int)"),
        (_LATER, "Later[Bool, Bool]", "(Int + Bool)"),
        (_GHOST, "Ghost[Bool + Int]", None),
    ],
    ids=["growing", "growing-over-a-sum", "applied-to-itself", "exchanged", "ghost"],
)
def test_the_sum_a_host_value_would_hold_is_found(
    declarations: str, type_: str, found: str | None
) -> None:
    """The search ends for a family that holds ever larger ones."""
    module, applied = _probe(declarations, type_)
    sum_ = host_sum(declaration_registry(module), applied)
    assert (None if sum_ is None else render_static(sum_)) == found


@pytest.mark.parametrize(
    ("type_", "culprit"),
    [
        ("Nest[Bool]", None),
        ("Nest[Option[Int]]", None),
        ("Nest[Real]", "Real"),
        ("Nest[Option[Real]]", "Real"),
    ],
)
def test_a_guard_decides_a_family_that_holds_ever_larger_ones(
    type_: str, culprit: str | None
) -> None:
    module, applied = _probe(_NEST + "\n" + _OPTION, type_)
    reason = GuardCarriers.of(module.families, module.constructors).refusal(applied)
    assert (reason is None) is (culprit is None), reason
    assert reason is None or f"{culprit}, whose equality a guard" in reason


def test_a_guard_reads_the_arguments_a_growing_family_exchanges() -> None:
    """``Real`` is held only at the second application met."""
    module, applied = _probe(
        """\
family Later[A : Type, B : Type] : Type
    constructor Now : A -> Later[A, B]
    constructor Next : Later[B, Real * A] -> Later[A, B]
""",
        "Later[Bool, Bool]",
    )
    reason = GuardCarriers.of(module.families, module.constructors).refusal(applied)
    assert reason is not None and "Real, whose equality a guard" in reason


def test_a_guard_keeps_no_answer_that_rested_on_a_refused_type() -> None:
    """``Inner`` is met while ``Outer`` is assumed to be a carrier."""
    module, outer = _probe(
        """\
family Outer : Type
    constructor Wrap : Inner, Real -> Outer

family Inner : Type
    constructor Leaf : Inner
    constructor Back : Outer -> Inner
""",
        "Outer",
    )
    inner = next(
        TypeApplication(constructor=item.type_constructor)
        for item in module.families
        if item.name.endswith("Inner")
    )
    carriers = GuardCarriers.of(module.families, module.constructors)
    assert carriers.refusal(outer) is not None
    assert carriers.refusal(inner) is not None


def test_a_family_is_opened_only_when_its_values_are_held() -> None:
    """A reader that declares what it opens is asked for nothing else."""
    module, applied = _probe(
        _GHOST + "\n" + _NEST + "\n" + _OPTION, "Option[Option[Ghost[Nest[Bool]]]]"
    )
    asked: list[str] = []
    enumerated = enumerated_types(ModuleFamilies(module))

    def recorded(type_: TypeApplication) -> OpenedFamily | None:
        """The family, noting that it was asked for."""
        asked.append(type_.constructor.name.split(":")[-1])
        return enumerated.open_family(type_)

    assert len(list(HeldTypes(recorded).types_in(applied))) == 3
    assert asked == ["Option", "Ghost"]


_INDEXED = """\
index Scale = Metric | Ordinal

index Depth = Zero | Succ(Depth)

family Row[A : Type] : Type
    constructor Empty : Row[A]
    constructor Cell : A, Row[A] -> Row[A]

family Clock[C : Type](k : Scale) : Type
    constructor MetricClock : C -> Clock[C](Metric)

family Tower[C : Type](d : Depth) : Type
    constructor Base : C -> Tower[C](Zero)
    constructor Raise : C -> Tower[C](Succ(Zero))

family Sized[C : Type](n : Nat) : Type
    constructor Three : C -> Sized[C](3)

family Climb[d : Depth] : Type
    constructor Stop : Climb[d]
    constructor Up : Climb[Succ(d)] -> Climb[d]

family Level[d : Depth] : Type
    constructor Same : Row[Level[d]] -> Level[d]

family Clocks[C : Type] : Type
    constructor Clocks : Row[Clock[C](Metric)] -> Clocks[C]

family Towers[C : Type] : Type
    constructor Towers : Row[Tower[C](Succ(Zero))] -> Towers[C]

family Sizes[C : Type] : Type
    constructor Sizes : Row[Sized[C](3)] -> Sizes[C]

family Nested[C : Type] : Type
    constructor Nested : Row[Clock[Nested[C]](Metric)] -> Nested[C]
"""
"""Families applied at indices of a sort with constructors and at a number."""


def _every_family(
    module: QiecModule,
) -> Callable[[TypeApplication], OpenedFamily | None]:
    """A reader that opens all the constructors of every family, indexed or not."""
    families = {item.type_constructor.id: item for item in module.families}
    constructors = {item.id: item for item in module.constructors}

    def opened(type_: TypeApplication) -> OpenedFamily | None:
        """The family a type applies, with its constructors."""
        family = families.get(type_.constructor.id)
        if family is None:
            return None
        return OpenedFamily(
            family=family,
            constructors=tuple(constructors[item] for item in family.constructors),
        )

    return opened


@pytest.mark.parametrize(
    ("type_", "recursive", "larger", "holds"),
    [
        ("Clocks[Bool]", False, False, ["Bool", "Clock", "Clocks", "Row"]),
        ("Towers[Bool]", False, False, ["Bool", "Row", "Tower", "Towers"]),
        ("Sizes[Bool]", False, False, ["Bool", "Row", "Sized", "Sizes"]),
        ("Nested[Bool]", True, False, ["Clock", "Nested", "Row"]),
        ("Climb[Zero]", True, True, ["Climb"]),
        ("Level[Zero]", True, False, ["Level", "Row"]),
    ],
)
def test_an_argument_applied_at_an_index_is_read(
    type_: str, recursive: bool, larger: bool, holds: list[str]
) -> None:
    """The names and arities an index's sort records are no part of a type."""
    module, applied = _probe(_INDEXED, type_)
    held = HeldTypes(_every_family(module))
    assert held.is_recursive(applied) is recursive
    assert held.holds_ever_larger(applied) is larger
    names = {
        item.constructor.name.split(":")[-1]
        for item in held.types_in(applied)
        if isinstance(item, TypeApplication)
    }
    assert sorted(names) == holds
