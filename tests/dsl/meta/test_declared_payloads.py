"""Closed lexical rows can provide data to a splice without a second schema."""

from __future__ import annotations

import pytest
import torch

from quivers.dsl import loads, parse
from quivers.dsl.meta import expand_meta
from quivers.dsl.modules import MappingLoader, ModuleError, interpret_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from tests.dsl.meta._support import compile_source, plain, run

READER = """effect Reader[A : Type]
    ask : Unit -> A

"""

HEADER = """instance slot : Reader[Real]

define touch() : Unit !{slot} =
    let x <- perform slot.ask()
    return unit

"""

GENERATOR = """meta define expose(fields : Seq[SynLabeled]) : SynDecl !{} =
    let env = TypeRecord(TypeRowClosed(fields))
    let args = SeqCons(Param("env", env), SeqNil)
    return DeclComputation("identity", SeqNil, args, env, RowClosed(SeqNil), CompReturn(ValueVar("env")))

"""

SPLICE = "$expose(declared_payloads(touch, Reader))\n"
SOURCE = READER + HEADER + GENERATOR + SPLICE


@pytest.mark.parametrize("ty,value", [("Bool", "true"), ("Real", "1.5")])
def test_payload_follows_instance_only(ty, value):
    module = compile_source(
        SOURCE.replace("Reader[Real]", f"Reader[{ty}]")
        + f"""
define probe() : {ty} !{{}} =
    let env <- identity({{slot={value}}})
    return env.slot
"""
    )
    expected = True if ty == "Bool" else 1.5
    assert plain(run(module, "probe")) == expected


def test_two_owners_and_repeated_reads():
    source = (
        SOURCE.replace(
            "instance slot : Reader[Real]",
            """instance left : Reader[Real[Fin 2, Fin 3]]
instance slot : Reader[Real[Fin 2, Fin 3]]""",
        )
        .replace("!{slot}", "!{slot,left}")
        .replace(
            "    return unit",
            "    let y <- perform left.ask()\n    let z <- perform slot.ask()\n    return unit",
        )
    )
    module = compile_source(
        source
        + """
define probe(x : Real[Fin 2,Fin 3], y : Real[Fin 2,Fin 3]) : Real[Fin 2,Fin 3] !{} =
    let env <- identity({left=x,slot=y})
    return env.left - env.slot
"""
    )
    x = torch.arange(6, dtype=torch.float64).reshape(2, 3)
    torch.testing.assert_close(run(module, "probe", x, -x), 2 * x)


@pytest.mark.parametrize(
    "bad,message",
    [
        (SOURCE.replace("!{slot}", "!{slot | rho lacks slot}"), "closed effect row"),
        (SOURCE.replace("!{slot}", "!{slot,slot}"), "twice"),
        (SOURCE.replace("Reader[Real]", "Reader[Real, Bool]"), "expects 1"),
        (
            SOURCE.replace("instance slot : Reader[Real]", "")
            + "instance slot : Reader[Real]\n",
            "unknown effect instance",
        ),
        (SOURCE.replace("!{slot}", "!{unknown}"), "unknown effect instance"),
        (SOURCE.replace("touch, Reader", '"touch", Reader'), "computation name"),
        (SOURCE.replace("touch, Reader", 'touch, "Reader"'), "effect name"),
        (SOURCE.replace("touch, Reader", "touch"), "computation name"),
        (SOURCE.replace("touch, Reader", "touch, Unknown"), "one type argument"),
        (READER + GENERATOR + SPLICE + HEADER, "preceding computation"),
        (
            SOURCE.replace(
                "instance slot : Reader[Real]",
                "effect Tick\n    tick : Unit -> Unit\n\ninstance clock : Tick\n"
                "instance slot : Reader[Real -> Real !{clock}]",
            ),
            "has no quoted form a generated declaration can name",
        ),
    ],
)
def test_refuse_unavailable_payload(bad, message):
    with pytest.raises(QiecDiagnosticError, match=message):
        compile_source(bad)


@pytest.mark.parametrize(
    "header",
    ["touch[A : Type]()", "touch[n : Nat](xs : Real[Fin n])"],
    ids=["type-binder", "index-binder"],
)
def test_a_header_with_static_binders_has_the_closed_record(header):
    # the row's instances are the module's, so no payload mentions the
    # header's binders and the record is the same at each of their instances
    module = compile_source(
        SOURCE.replace("touch()", header)
        + """
define probe() : Real !{} =
    let env <- identity({slot=1.5})
    return env.slot
"""
    )
    assert plain(run(module, "probe")) == 1.5


@pytest.mark.parametrize(
    "declarations,payload,probe",
    [
        (
            "object Word : {the, cat}\n\n",
            "Real[Word]",
            "let s = env.slot\n    return s[Word.cat]",
        ),
        (
            "family Colour : Type\n    constructor Red : Colour\n"
            "    constructor Blue : Colour\n\n",
            "Real[Colour]",
            "let s = env.slot\n    return s[Blue]",
        ),
        (
            "",
            "{gain : Real, bias : Real[Fin 2]}",
            "let s = env.slot\n    return s.gain + s.bias[1]",
        ),
        ("", "Real -> Real !{}", "let f = env.slot\n    return f(1.0)"),
    ],
    ids=["object-axis", "family-axis", "record", "function"],
)
def test_a_payload_the_splice_can_name_is_projected(declarations, payload, probe):
    argument = {
        "Real[Word]": "[1.0, 2.0]",
        "Real[Colour]": "[1.0, 2.0]",
        "{gain : Real, bias : Real[Fin 2]}": "{gain = 1.0, bias = [0.5, 1.0]}",
        "Real -> Real !{}": "x -> x + 1.0",
    }[payload]
    module = compile_source(
        declarations
        + SOURCE.replace("Reader[Real]", f"Reader[{payload}]")
        + f"""
define probe() : Real !{{}} =
    let env <- identity({{slot={argument}}})
    {probe}
"""
    )
    assert plain(run(module, "probe")) == 2.0


def test_generated_fields_still_check():
    with pytest.raises(QiecDiagnosticError):
        compile_source(
            SOURCE
            + """
define probe() : Unit !{} =
    let env <- identity({slot=true})
    return unit
"""
        )


def test_header_projection_does_not_bypass_body_check():
    with pytest.raises(QiecDiagnosticError):
        compile_source(SOURCE.replace("return unit", "return true"))


def test_provenance_changes_even_if_generator_ignores_arguments():
    def digest(ty, source=SOURCE):
        source = source.replace("Reader[Real]", f"Reader[{ty}]").replace(
            "TypeRowClosed(fields)", "TypeRowClosed(SeqNil)"
        )
        expansion = expand_meta(parse(source), module_name="test", file_path="test.qvr")
        return expansion.generated[0].provenance.digest

    assert digest("Bool") != digest("Real")
    assert digest("Bool") != digest("Bool", SOURCE.replace("touch()", "touch(n : Int)"))
    assert digest("Bool") == digest("Bool", SOURCE.replace("let x <-", "let unused <-"))


def test_imported_interface_is_nominal():
    exposed = "export " + READER
    modules = {"provider": exposed, "other": exposed}
    source = (
        "import provider as R\nimport other as O\n"
        + HEADER.replace("Reader[Real]", "R.Reader[Real]")
        + GENERATOR
        + SPLICE.replace("Reader", "R.Reader")
    )
    loads(source, modules=modules)
    with pytest.raises(QiecDiagnosticError, match="selected interface"):
        loads(source.replace("R.Reader))", "O.Reader))"), modules=modules)


def test_imported_interface_change_invalidates_provenance():
    source = (
        "import provider as R\n"
        + HEADER.replace("Reader[Real]", "R.Reader[Real]")
        + GENERATOR
        + SPLICE.replace("Reader", "R.Reader")
    )

    def digest(interface):
        loader = MappingLoader({"provider": "export " + interface})
        module = interpret_source(source, loader=loader).module
        expansion = expand_meta(module, module_name="test", file_path="test.qvr")
        return expansion.generated[0].provenance.digest

    extended = READER.rstrip() + "\n    both : Unit -> Bool\n"
    assert digest(READER) != digest(extended)


def test_instance_local_to_a_body_cannot_be_projected():
    source = (
        READER
        + """define touch() : Unit !{slot} =
    with instance slot : Reader[Real] in
        let value <- perform slot.ask()
        return unit

"""
        + GENERATOR
        + SPLICE
    )
    with pytest.raises(QiecDiagnosticError, match="unknown effect instance"):
        compile_source(source)


def test_public_header_does_not_expose_a_private_instance():
    provider = (
        "export " + READER + HEADER.replace("define touch", "export define touch")
    )
    source = (
        "import provider as R\n"
        + GENERATOR
        + SPLICE.replace("touch, Reader", "R.touch, R.Reader")
    )
    with pytest.raises(ModuleError, match="declared in this file"):
        loads(source, modules={"provider": provider})


def test_multiple_rows_and_argument_order():
    source = (
        READER
        + HEADER
        + """
instance extra : Reader[Bool]

define both() : Unit !{slot,extra} =
    let y <- perform extra.ask()
    touch()

meta define check_order(name : String, first : Seq[SynLabeled], second : Seq[SynLabeled]) : SynDecl !{refusal} =
    case (first,second)
        (SeqCons(LabeledType("slot",TypeName("Real")),SeqNil),SeqCons(LabeledType("slot",_),SeqCons(LabeledType("extra",_),SeqNil))) =>
            return DeclComputation(name,SeqNil,SeqNil,TypeName("Bool"),RowClosed(SeqNil),CompReturn(ValueBool(true)))
        _ =>
            refuse[SynDecl]("out of order")

$check_order("in_order", declared_payloads(touch, Reader), declared_payloads(both, Reader))
"""
    )
    assert plain(run(compile_source(source), "in_order")) is True


def test_empty_header():
    source = (
        READER
        + """define touch() : Unit !{} =
    return unit

"""
        + GENERATOR
        + SPLICE
    )
    compile_source(source)


def test_refuse_mixed_row():
    source = (
        READER
        + """effect Other[A : Type]
    ask : Unit -> A

instance extra : Other[Real]

"""
        + HEADER.replace("!{slot}", "!{slot,extra}")
        + GENERATOR
        + SPLICE
    )
    with pytest.raises(QiecDiagnosticError, match="selected interface"):
        compile_source(source)


def test_ordinary_meta_computation_of_the_same_name_still_runs():
    source = (
        GENERATOR
        + """
meta define declared_payloads() : Seq[SynLabeled] !{} =
    return SeqNil

$expose(declared_payloads())
"""
    )
    compile_source(source)


def test_imported_owner_in_local_row_is_rejected():
    provider = "export " + READER + "export instance slot : Reader[Real]\n"
    source = (
        "import provider as R\n"
        + """define touch() : Unit !{R.slot} =
    let x <- perform R.slot.ask()
    return unit

"""
        + GENERATOR
        + SPLICE.replace("Reader", "R.Reader")
    )
    with pytest.raises(QiecDiagnosticError, match="local instance"):
        loads(source, modules={"provider": provider})


def test_a_sealed_payload_is_projected_as_its_abstract_type():
    # the field has the sealed type the instance names, so code that
    # treats it as its representation is refused and code that keeps it
    # abstract is accepted
    source = (
        """signature Carrier
    family T : Type

module Impl
    export family T : Type = Real

module Sealed = Impl :> Carrier

"""
        + READER
        + HEADER.replace("Reader[Real]", "Reader[Sealed.T]")
        + GENERATOR
        + SPLICE
    )
    with pytest.raises(ModuleError, match="got {slot : Real}") as refused:
        loads(
            source
            + """
define leak() : Real !{} =
    let env <- identity({slot=1.5})
    return env.slot
"""
        )
    assert "module-abstraction" in str(refused.value)
    loads(
        source
        + """
define keep(x : Sealed.T) : Sealed.T !{} =
    let env <- identity({slot=x})
    return env.slot
"""
    )
