"""Signature items beyond families and computations.

A signature states a program by its header and the type of its value, a
morphism by its type and options, a nested module by the signature it
matches, and any other declaration in full; ``include S`` makes the items
of ``S`` its own. Each test proves what a match accepts and what it
refuses, and the functor tests run the applied module end to end.
"""

from __future__ import annotations

import pytest
import torch

from quivers.dsl import loads
from quivers.dsl.modules import ModuleError
from quivers.dsl.parser import ParseError
from quivers.qiec import invoke_entry

_Y = (0.1, 0.2, -0.3, 0.4)

DRAWING = """\
object Row : FinSet 4
object Values : Real 1

signature Drawing
    program draw(scale : Real) : Row -> Values [effects = [Sample]] returns Real
"""

MODEL = """
module Model : Drawing
    export program draw(scale : Real) : Row -> Values
        let z <- sample Normal(loc=0.0, scale=scale)
        return z
"""

USE = """
module Use(D : Drawing)
    export program top : Row -> Values
        let a <- D.draw(2.0)
        observe y : Row <- Normal(loc=a, scale=1.0)
        return y

module Applied = Use(Model)

program main : Row -> Values
    let r <- Applied.top()
    return r

export main
"""


def _refused(source: str) -> ModuleError:
    with pytest.raises(ModuleError) as caught:
        loads(source)
    return caught.value


def _oracle(z: float) -> float:
    """The joint of ``z ~ Normal(0, 2)`` and four ``y ~ Normal(z, 1)``."""
    prior = torch.distributions.Normal(0.0, 2.0).log_prob(
        torch.tensor(z, dtype=torch.float64)
    )
    likelihood = torch.distributions.Normal(
        torch.tensor(z, dtype=torch.float64), 1.0
    ).log_prob(torch.tensor(_Y, dtype=torch.float64))
    return float(prior + likelihood.sum())


def _joint(source: str, z: float) -> float:
    """The reference machine's log joint of ``main`` at the site value ``z``."""
    run = loads(source).run(
        "main",
        data={"y": torch.tensor(_Y, dtype=torch.float64)},
        sites={"z": torch.tensor(z, dtype=torch.float64)},
        seed=0,
    )
    assert run.log_joint is not None
    return float(run.log_joint)


def _invoked(source: str, entry: str, *arguments: torch.Tensor) -> float:
    """The number an entry of a loaded source returns."""
    module = loads(source).qiec
    assert module is not None
    value = invoke_entry(module, entry, arguments).value
    assert isinstance(value, torch.Tensor | int | float)
    return float(value)


def test_a_functor_draws_from_its_parameters_program() -> None:
    source = DRAWING + MODEL + USE
    for z in (0.5, -1.25):
        assert _joint(source, z) == pytest.approx(_oracle(z), rel=1e-9)
    # Another site value moves the prior and every residual.
    assert _joint(source, 0.5) != pytest.approx(_oracle(0.6), rel=1e-3)


def test_a_program_performing_an_unlisted_effect_is_refused() -> None:
    error = _refused(
        DRAWING
        + """
module Model : Drawing
    export program draw(scale : Real) : Row -> Values
        let z <- sample Normal(loc=0.0, scale=scale)
        observe y : Row <- Normal(loc=z, scale=1.0)
        return z
"""
    )
    assert error.code == "signature-mismatch"
    assert "program 'draw' performs Score" in str(error)
    assert "effects list Sample" in str(error)


def test_a_pure_program_item_refuses_a_sampling_program() -> None:
    error = _refused(
        """\
object Row : FinSet 4
object Values : Real 1

signature Fixed
    program draw(scale : Real) : Row -> Values [effects = Pure] returns Real

module Model : Fixed
    export program draw(scale : Real) : Row -> Values
        let z <- sample Normal(loc=0.0, scale=scale)
        return z
"""
    )
    assert error.code == "signature-mismatch"
    assert "performs Sample" in str(error)


def test_a_called_computation_contributes_its_row_to_the_effects() -> None:
    error = _refused(
        """\
object Row : FinSet 4

instance random : Random

define jitter(x : Real) : Real !{random} =
    let z <- perform random.sample[Real](site("z"), Normal(loc=x, scale=0.5))
    return z
object Values : Real 1

signature Scoring
    program draw(scale : Real) : Row -> Values [effects = [Score]] returns Real

module Model : Scoring
    export program draw(scale : Real) : Row -> Values
        let z <- jitter(scale)
        return z
"""
    )
    assert error.code == "signature-mismatch"
    assert "performs Sample" in str(error)


def test_a_program_returning_another_type_is_refused() -> None:
    error = _refused(
        """\
object Row : FinSet 4
object Values : Real 1

signature Drawing
    program draw(scale : Real) : Row -> Values returns Bool
"""
        + MODEL
    )
    assert error.code == "signature-mismatch"
    assert "program 'draw' does not return a value of the specified type" in str(error)
    assert "expected Bool, got Real" in str(error)


def test_a_program_with_another_header_is_refused() -> None:
    error = _refused(
        DRAWING
        + """
object Col : FinSet 3

module Model : Drawing
    export program draw(scale : Real) : Col -> Values
        let z <- sample Normal(loc=0.0, scale=scale)
        return z
"""
    )
    assert error.code == "signature-mismatch"
    assert "program 'draw' has another header" in str(error)


def test_a_missing_program_is_named() -> None:
    error = _refused(
        DRAWING
        + """
module Model : Drawing
    export define draw(scale : Real) : Real !{} =
        return scale
"""
    )
    assert error.code == "signature-mismatch"
    assert "'draw' is a computation, and the signature specifies a program" in str(
        error
    )


def test_a_program_specification_outside_a_signature_is_refused() -> None:
    error = _refused(
        """\
object Row : FinSet 4

program draw(scale : Real) : Row -> Row returns Real
"""
    )
    assert error.code == "signature-item"
    assert "a program without a body" in str(error)


def test_a_signature_computation_takes_static_naturals() -> None:
    source = """\
signature Sizes
    define total[n : Nat](x : Real[Fin n]) : Real !{}

module Impl : Sizes
    export define total[n : Nat](x : Real[Fin n]) : Real !{} =
        return sum(x)

module Use(S : Sizes)
    export define go(x : Real[Fin 3]) : Real !{} =
        S.total[3](x)

module Applied = Use(Impl)

define main(x : Real[Fin 3]) : Real !{} =
    Applied.go(x)
"""
    value = _invoked(source, "main", torch.tensor([1.0, 2.0, 4.5]))
    assert float(value) == pytest.approx(7.5, rel=1e-12)


CARRIER = """\
signature Carrier
    family T : Type
    define zero() : T !{}
"""


def test_an_included_signatures_items_are_the_signatures_own() -> None:
    source = (
        CARRIER
        + """
signature Monoid
    include Carrier
    define plus(a : T, b : T) : T !{}

module Ints : Monoid
    export family T : Type = Int
    export define zero() : T !{} =
        return 3
    export define plus(a : T, b : T) : T !{} =
        return a + b

module Twice(M : Monoid)
    export define two() : M.T !{} =
        let z <- M.zero()
        M.plus(z, z)

module Applied = Twice(Ints)

define main() : Int !{} =
    Applied.two()
"""
    )
    assert int(_invoked(source, "main")) == 6


def test_a_module_missing_an_included_item_is_refused() -> None:
    error = _refused(
        CARRIER
        + """
signature Monoid
    include Carrier
    define plus(a : T, b : T) : T !{}

module Partial : Monoid
    export family T : Type = Int
    export define plus(a : T, b : T) : T !{} =
        return a + b
"""
    )
    assert error.code == "signature-mismatch"
    assert "exports no computation 'zero'" in str(error)


def test_two_includes_share_an_abstract_family() -> None:
    loads(
        CARRIER
        + """
signature Unit
    family T : Type
    define one() : T !{}

signature Ring
    include Carrier
    include Unit

module Ints : Ring
    export family T : Type = Int
    export define zero() : T !{} =
        return 0
    export define one() : T !{} =
        return 1
"""
    )


def test_a_signature_refines_an_included_abstract_family() -> None:
    source = (
        CARRIER
        + """
signature IntCarrier
    include Carrier
    family T : Type = Int
"""
    )
    loads(
        source
        + """
module Ints : IntCarrier
    export family T : Type = Int
    export define zero() : T !{} =
        return 0
"""
    )
    error = _refused(
        source
        + """
module Bools : IntCarrier
    export family T : Type = Bool
    export define zero() : T !{} =
        return false
"""
    )
    assert error.code == "signature-mismatch"
    assert "family 'T' is Bool, and the signature says it is Int" in str(error)


def test_conflicting_included_items_are_refused() -> None:
    error = _refused(
        """\
signature A
    define f() : Int !{}

signature B
    define f() : Bool !{}

signature C
    include A
    include B
"""
    )
    assert error.code == "signature-item"
    assert "specifies 'f' twice (from main.A and main.B)" in str(error)


def test_an_included_abstract_family_of_another_kind_is_refused() -> None:
    error = _refused(
        CARRIER
        + """
signature Indexed
    family T[A : Type] : Type

signature Both
    include Carrier
    include Indexed
"""
    )
    assert error.code == "signature-item"
    assert "specifies 'T' twice" in str(error)


def test_a_signature_including_itself_is_refused() -> None:
    error = _refused(
        """\
signature Loop
    include Loop
    define f() : Int !{}

module M : Loop
    export define f() : Int !{} =
        return 1
"""
    )
    assert error.code == "module-recursion"
    assert "signatures include themselves" in str(error)


def test_include_outside_a_signature_does_not_parse() -> None:
    with pytest.raises(ParseError, match="'include Carrier'"):
        loads(
            CARRIER
            + """
module M
    include Carrier
"""
        )


OUTER = (
    CARRIER
    + """
signature Outer
    module Inner : Carrier
    define one() : Inner.T !{}
"""
)


def test_a_signature_specifies_a_nested_module() -> None:
    source = (
        OUTER
        + """
module Impl : Outer
    export module Inner
        export family T : Type = Int
        export define zero() : T !{} =
            return 5
    export define one() : Inner.T !{} =
        return 1

module Use(O : Outer)
    export define z() : O.Inner.T !{} =
        O.Inner.zero()

module Applied = Use(Impl)

define main() : Int !{} =
    Applied.z()
"""
    )
    assert int(_invoked(source, "main")) == 5


def test_a_nested_module_not_matching_its_signature_is_refused() -> None:
    error = _refused(
        OUTER
        + """
module Impl : Outer
    export module Inner
        export family T : Type = Int
    export define one() : Inner.T !{} =
        return 1
"""
    )
    assert error.code == "signature-mismatch"
    assert "module main.Impl.Inner does not match signature main.Carrier" in str(error)
    assert "exports no computation 'zero'" in str(error)


def test_a_sealed_nested_module_keeps_its_family_abstract() -> None:
    error = _refused(
        OUTER
        + """
module Impl
    export module Inner
        export family T : Type = Int
        export define zero() : T !{} =
            return 5
    export define one() : Inner.T !{} =
        return 1

module Sealed = Impl :> Outer

define main() : Int !{} =
    Sealed.Inner.zero()
"""
    )
    assert error.code == "module-abstraction"


MORPHISMS = """\
object A : FinSet 2
object B : FinSet 3

signature Kernel
    morphism f : A -> B [role = parameter, scale = 2.0]
"""


def test_a_signature_specifies_a_morphism_by_its_type_and_options() -> None:
    loads(
        MORPHISMS
        + """
module K : Kernel
    export morphism f : A -> B [role = parameter, scale = 2.0]
"""
    )


def test_a_morphism_of_another_type_is_refused() -> None:
    error = _refused(
        MORPHISMS
        + """
module K : Kernel
    export morphism f : B -> A [role = parameter, scale = 2.0]
"""
    )
    assert error.code == "signature-mismatch"
    assert "morphism 'f' has another type" in str(error)


def test_a_morphism_without_a_specified_option_is_refused() -> None:
    error = _refused(
        MORPHISMS
        + """
module K : Kernel
    export morphism f : A -> B [role = parameter, scale = 3.0]
"""
    )
    assert error.code == "signature-mismatch"
    assert "does not have the option 'scale'" in str(error)
