"""Functors, application, sealing, and the effects that make them generative.

Generic code is checked once at its parameters' signatures, and each
application is its body with the arguments substituted. An applicative
functor applied twice to one argument is one module, so its types agree; a
generative one (its instantiation allocates parameters or sample sites) is
a module of its own each time. Sealing hides what a signature leaves
abstract. The two-experiment example builds from one generic module and
two world models and agrees with the monolithic program everywhere.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from quivers.dsl import Compiler, load, loads
from quivers.dsl.modules import ModuleError, interpret_source
from quivers.dsl.ast_nodes import MorphismDecl, QiecComputationDecl
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec import invoke_entry

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "functor_modules"

CARRIER = """\
signature Carrier
    family T : Type
    define make(n : Int) : T !{}

module Ints
    export family T : Type
        constructor Box : Int -> T
    export define make(n : Int) : T !{} =
        return Box(n)
"""

WORLD_MODEL = """\
signature WorldModel
    family World : Type
    define pick(n : Int) : World !{}
    define holds(n : Int, w : World) : Bool !{}

module Boolean
    export family World : Type
        constructor Here : World
        constructor There : World
    export define pick(n : Int) : World !{} =
        if n > 0 then
            return Here
        else
            return There
    export define holds(n : Int, w : World) : Bool !{} =
        case w motive => Bool
            Here =>
                return n > 2
            There =>
                return false
"""


def _value(program, name: str, *arguments: int) -> float:
    return float(invoke_entry(program.qiec, name, arguments).value)


def test_an_application_runs_the_body_at_the_argument() -> None:
    program = loads(
        WORLD_MODEL
        + """
module Discourse(W : WorldModel)
    export define truth(n : Int) : Bool !{} =
        let w <- W.pick(n)
        W.holds(n, w)

module A = Discourse(Boolean)

define main(n : Int) : Bool !{} =
    A.truth(n)
"""
    )
    assert [_value(program, "main", n) for n in (-3, 1, 3)] == [0.0, 0.0, 1.0]


def test_generic_code_is_checked_at_its_parameters_even_unapplied() -> None:
    with pytest.raises(ModuleError) as caught:
        loads(
            WORLD_MODEL
            + """
module Discourse(W : WorldModel)
    export define bad(n : Int) : Bool !{} =
        W.holds(n, Boolean.Here)
"""
        )
    assert caught.value.code == "module-abstraction"
    message = str(caught.value)
    assert (
        "constructor 'main.Boolean:Here' builds main.Boolean:World, "
        "but main.Discourse#W:World is expected"
    ) in message


def test_generic_code_cannot_inspect_an_abstract_family() -> None:
    with pytest.raises(ModuleError) as caught:
        loads(
            WORLD_MODEL
            + """
module Discourse(W : WorldModel)
    export define bad(n : Int) : Bool !{} =
        let w <- W.pick(n)
        case w motive => Bool
            Boolean.Here =>
                return true
            Boolean.There =>
                return false
"""
        )
    assert caught.value.code == "module-abstraction"


def test_a_sealed_abstract_family_cannot_be_used_concretely() -> None:
    with pytest.raises(ModuleError) as caught:
        loads(
            WORLD_MODEL
            + """
module Sealed = Boolean :> WorldModel

define leak(n : Int) : Bool !{} =
    Sealed.holds(n, Boolean.Here)
"""
        )
    assert caught.value.code == "module-abstraction"
    assert "(main.Boolean:>main.WorldModel)#main.Sealed:World" in str(caught.value)


def test_a_sealed_module_runs_through_its_signature() -> None:
    program = loads(
        WORLD_MODEL
        + """
module Sealed = Boolean :> WorldModel

define fine(n : Int) : Bool !{} =
    let w <- Sealed.pick(n)
    Sealed.holds(n, w)
"""
    )
    assert _value(program, "fine", 3) == 1.0
    assert _value(program, "fine", -3) == 0.0


def test_transparent_ascription_exports_only_the_signature() -> None:
    with pytest.raises(ModuleError) as caught:
        loads(
            WORLD_MODEL
            + """
module Restricted : WorldModel = Boolean

define main() : Bool !{} =
    let w = Restricted.Here
    return true
"""
        )
    assert caught.value.code == "name-unknown"
    assert "exports no 'Here'" in str(caught.value)


def test_two_applications_of_an_applicative_functor_share_types() -> None:
    source = (
        CARRIER
        + """
module Wrap(C : Carrier)
    export family Item : Type
        constructor Hold : C.T -> Item
    export define wrap(n : Int) : Item !{} =
        let t <- C.make(n)
        return Hold(t)
    export define same(i : Item) : Item !{} =
        return i

module A1 = Wrap(Ints)
module A2 = Wrap(Ints)

define main(n : Int) : Int !{} =
    let i <- A1.wrap(n)
    let j <- A2.same(i)
    return n
"""
    )
    flat = interpret_source(source)
    names = [
        statement.name
        for statement in flat.module.statements
        if isinstance(statement, QiecComputationDecl)
    ]
    assert names.count("main.Wrap(main.Ints):wrap") == 1
    assert _value(loads(source), "main", 3) == 3.0


PRIOR = (
    CARRIER
    + """
instance store : Param

module Prior(C : Carrier)
    export family Item : Type
        constructor Hold : C.T -> Item
    export define draw(n : Int) : Item !{} =
        let t <- C.make(n)
        return Hold(t)
    export define weight() : Real !{store} =
        perform store.get[Real]("w")
    export define same(i : Item) : Item !{} =
        return i

module G1 = Prior(Ints)
module G2 = Prior(Ints)
"""
)


def test_two_applications_of_a_generative_functor_are_distinct_modules() -> None:
    flat = interpret_source(PRIOR)
    names = {
        statement.name
        for statement in flat.module.statements
        if isinstance(statement, QiecComputationDecl)
    }
    assert {
        "main.Prior(main.Ints)#main.G1:weight",
        "main.Prior(main.Ints)#main.G2:weight",
    } <= names
    with pytest.raises(QiecDiagnosticError, match="expected main.Prior"):
        loads(
            PRIOR
            + """
define main(n : Int) : Int !{} =
    let i <- G1.draw(n)
    let j <- G2.same(i)
    return n
"""
        )


def test_generative_instantiations_allocate_distinct_parameters() -> None:
    source = """\
object A : FinSet 2
object B : FinSet 3

signature Shape
    object Input : FinSet 2

module Shapes
    export object Input : FinSet 2

module Layer(S : Shape)
    export morphism f : S.Input -> B

module L1 = Layer(Shapes)
module L2 = Layer(Shapes)
"""
    flat = interpret_source(source)
    morphisms = [
        name
        for statement in flat.module.statements
        if isinstance(statement, MorphismDecl)
        for name in statement.names
    ]
    assert morphisms == [
        "main.Layer(main.Shapes)#main.L1:f",
        "main.Layer(main.Shapes)#main.L2:f",
    ]
    compiler = Compiler(flat.module, module_name="layers")
    compiler.compile()
    first = list(compiler.morphisms[morphisms[0]].module().parameters())
    second = list(compiler.morphisms[morphisms[1]].module().parameters())
    assert first and second
    assert all(left is not right for left in first for right in second), (
        "two generative instances share a parameter tensor"
    )
    assert isinstance(first[0], torch.nn.Parameter)


def test_applying_a_non_functor_is_refused() -> None:
    with pytest.raises(ModuleError) as caught:
        loads(WORLD_MODEL + "\nmodule X = Boolean(Boolean)\n")
    assert caught.value.code == "module-application"
    assert "is not a functor" in str(caught.value)


def test_an_application_with_the_wrong_arity_is_refused() -> None:
    with pytest.raises(ModuleError) as caught:
        loads(
            WORLD_MODEL
            + """
module F(W : WorldModel)
    export define x() : Int !{} =
        return 1

module X = F(Boolean, Boolean)
"""
        )
    assert caught.value.code == "module-application"
    assert "takes 1 module argument(s) (W); 2 given" in str(caught.value)


def test_a_functor_member_needs_an_application() -> None:
    with pytest.raises(ModuleError) as caught:
        loads(
            WORLD_MODEL
            + """
module F(W : WorldModel)
    export define x() : Int !{} =
        return 1

define main() : Int !{} =
    F.x()
"""
        )
    assert caught.value.code == "module-application"
    assert "must be applied before its members are named" in str(caught.value)


def test_modules_defined_in_terms_of_themselves_are_refused() -> None:
    with pytest.raises(ModuleError) as caught:
        loads(WORLD_MODEL + "\nmodule A = B\nmodule B = A\n")
    assert caught.value.code == "module-recursion"
    assert "main.A -> main.B -> main.A" in str(caught.value)


def test_effects_in_a_signature_link_by_installation() -> None:
    program = loads(
        """\
signature Worlds
    effect World
        holds : Int -> Bool
    instance world : World

module Interfaces : Worlds
    export effect World
        holds : Int -> Bool
    export instance world : World

module Discourse(W : Worlds)
    export define truth(n : Int) : Bool !{W.world} =
        perform W.world.holds(n)

module D = Discourse(Interfaces)

handler parity for Interfaces.World : Bool -> Bool [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    holds(n : Int) resumes 1 =>
        let half = n / 2
        resume(2 * half == n)

define main(n : Int) : Bool !{} =
    handle Interfaces.world with parity in
        D.truth(n)
"""
    )
    assert _value(program, "main", 4) == 1.0
    assert _value(program, "main", 3) == 0.0


@pytest.mark.parametrize(
    ("experiment", "flags"),
    [("experiment_parity.qvr", (0, 2, 0)), ("experiment_threshold.qvr", (1, 2, 1))],
)
def test_the_two_experiments_agree_with_the_monolithic_program(
    experiment: str, flags: tuple[int, int, int]
) -> None:
    modular = load(FIXTURES / experiment, roots=(FIXTURES,))
    monolithic = load(FIXTURES / "monolithic.qvr", roots=(FIXTURES,))
    points = [(a, b) for a in range(-2, 6) for b in range(-2, 6)]
    assert len(points) == 64
    for a, b in points:
        assert _value(modular, "rate", a, b) == _value(
            monolithic, "rate", *flags, a, b
        ), (experiment, a, b)
