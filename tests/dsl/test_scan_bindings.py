"""A scan reads the scanning program only through the labels its apply step binds.

A scan cell's free data names and its ``init=`` name are input labels of
the definition; the apply step binds each to an expression of the applying
program's scope. These tests check the refusals (an unbound label, a
binding nothing reads, a binding on a definition without a scan, a value
that is neither a name nor a number, a label bound twice), that the
bindings are hygienic on the reference machine and in the torch runtime
(renaming the program's binding consistently keeps the meaning, binding
another name changes it), and that the bracket block round-trips through
the emitter.
"""

from __future__ import annotations

import pytest
import torch

from quivers.continuous import MonadicProgram
from quivers.dsl import loads
from quivers.dsl.emit import module_to_source
from quivers.dsl.parser import parse
from quivers.incremental.identity import check_source
from quivers.inference.trace import trace
from quivers.qiec.content_hash import module_hashes

SOURCE = """\
object In : Real 1
object State : Real 1

program cell(x_t, h_prev) : In * State -> State
    let m = tanh(W * h_prev + x_t)
    let s <- sample Normal(loc=m, scale=q)
    observe o <- Normal(loc=s, scale=0.3)
    return s

define run_all = scan(cell, init=h0)

program prog : In -> State
    let W <- sample Normal(loc=0.0, scale=0.5)
    let V <- sample Normal(loc=0.0, scale=2.0)
    let h0 <- sample Normal(loc=0.0, scale=1.0)
    let q = 0.4
    let h <- apply run_all [W, q, h0]
    return h
export prog
"""


def checked(source: str):
    return check_source(source.encode(), module_name="m", file_path="m.qvr")


def refused(source: str) -> str:
    with pytest.raises(Exception) as raised:
        checked(source)
    return str(raised.value)


def test_the_bindings_check() -> None:
    assert module_hashes(checked(SOURCE)).module


def test_an_unbound_label_is_refused_naming_the_label_and_the_apply_step() -> None:
    message = refused(SOURCE.replace("[W, q, h0]", "[q, h0]"))
    assert "'W'" in message
    assert "apply step at line 17" in message
    assert "[W = <name>]" in message


def test_an_unbound_initial_state_label_is_refused() -> None:
    message = refused(SOURCE.replace("[W, q, h0]", "[W, q]"))
    assert "'h0'" in message
    assert "line 17" in message


def test_a_binding_no_scan_reads_is_refused() -> None:
    message = refused(SOURCE.replace("[W, q, h0]", "[W, q, h0, V]"))
    assert "'V'" in message
    assert "none of its scans reads" in message


def test_bindings_on_a_definition_without_a_scan_are_refused() -> None:
    source = (
        "object Obs : Real 1\n"
        "morphism prior : Obs -> Obs [role=kernel] ~ Normal\n"
        "morphism likelihood : Obs -> Obs [role=kernel] ~ Normal\n"
        "define chain = prior >> likelihood\n"
        "program prog : Obs -> Obs\n    let x <- apply chain [q]\n    return x\n"
        "export prog\n"
    )
    message = refused(source)
    assert "runs no scan" in message


def test_a_value_other_than_a_name_or_a_number_is_refused() -> None:
    message = refused(SOURCE.replace("[W, q, h0]", '[W, q = "x", h0]'))
    assert "bind a name or a number" in message


def test_a_label_bound_twice_is_refused() -> None:
    message = refused(SOURCE.replace("[W, q, h0]", "[W, q, h0, q = W]"))
    assert "binds 'q' twice" in message


def test_a_number_binds_like_a_let_of_it() -> None:
    literal = SOURCE.replace("    let q = 0.4\n", "").replace(
        "[W, q, h0]", "[W, q = 0.4, h0]"
    )
    assert (
        module_hashes(checked(literal)).module == module_hashes(checked(SOURCE)).module
    )


def test_a_label_bound_to_an_unbound_name_reads_a_data_input() -> None:
    source = SOURCE.replace("    let q = 0.4\n", "").replace(
        "[W, q, h0]", "[W, q = noise, h0]"
    )
    module = checked(source)
    entry = next(item for item in module.entries if item.name == "prog")
    assert ("noise", "data") in [
        (parameter.name, parameter.role) for parameter in entry.parameters
    ]


def test_renaming_the_bound_names_consistently_keeps_the_hashes() -> None:
    renamed = (
        SOURCE.replace("let W <-", "let weight <-")
        .replace("let h0 <-", "let start <-")
        .replace("let q = 0.4", "let scale = 0.4")
        .replace("[W, q, h0]", "[W = weight, q = scale, h0 = start]")
    )
    assert (
        module_hashes(checked(renamed)).module == module_hashes(checked(SOURCE)).module
    )


def test_binding_a_label_to_another_name_changes_the_hashes() -> None:
    retargeted = SOURCE.replace("[W, q, h0]", "[W = V, q, h0]")
    assert module_hashes(checked(retargeted)).module != (
        module_hashes(checked(SOURCE)).module
    )


def program(source: str) -> MonadicProgram:
    model = loads(source).morphism
    assert isinstance(model, MonadicProgram)
    return model


def test_the_torch_runtime_reads_the_bound_names() -> None:
    """A run scores the bindings the apply step names, whatever their spelling."""
    base = program(SOURCE)
    x = torch.zeros(1, 1)
    torch.manual_seed(0)
    values: dict[str, torch.Tensor] = {
        label: site.value
        for label, site in trace(base, x).sites.items()
        if site.morphism is not None
        and not site.is_deterministic
        and isinstance(site.value, torch.Tensor)
    }
    renamed = program(
        SOURCE.replace("let W <-", "let weight <-").replace(
            "[W, q, h0]", "[W = weight, q, h0]"
        )
    )
    moved = dict(values)
    moved["weight"] = moved.pop("W")
    assert torch.allclose(renamed.log_joint(x, moved), base.log_joint(x, values))
    retargeted = program(SOURCE.replace("[W, q, h0]", "[W = V, q, h0]"))
    assert not torch.allclose(
        retargeted.log_joint(x, values), base.log_joint(x, values)
    )


def test_the_bindings_round_trip_through_the_emitter() -> None:
    source = SOURCE.replace("[W, q, h0]", "[W = V, q = 0.5, h0]")
    emitted = module_to_source(parse(source))
    assert "let h <- apply run_all [W = V, q = 0.5, h0]" in emitted
    assert module_to_source(parse(emitted)) == emitted
