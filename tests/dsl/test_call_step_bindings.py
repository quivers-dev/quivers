"""A called program reads its caller only through the labels the call binds.

``let y <- inner(x) [W = w]`` binds the called program's input labels, as
a draw from it does: a name its steps read without binding it, and a
declared parameter the call's arguments leave unsupplied. These tests
check the refusals, that renaming the caller's binding consistently keeps
the hashes, that the bracket block round-trips through the emitter, and
that the release hop pun-binds the labels a released call read by spelling.
"""

from __future__ import annotations

import pytest

from quivers.dsl.emit import module_to_source
from quivers.dsl.parser import ParseError, parse
from quivers.incremental.identity import check_source
from quivers.qiec.content_hash import module_hashes
from tests.cli._migration_support import assert_migrates

SOURCE = """\
object In : Real 2
object Out : Real 1

program inner(x) : In -> Out
    let y <- sample Normal(loc=W, scale=1.0)
    return y

program outer : In -> Out
    let w <- sample Normal(loc=0.0, scale=1.0)
    let v <- sample Normal(loc=0.0, scale=2.0)
    let y <- inner(in) [W = w]
    return y
export outer
"""


def checked(source: str):
    return check_source(source.encode(), module_name="m", file_path="m.qvr")


def refused(source: str) -> str:
    with pytest.raises(Exception) as raised:
        checked(source)
    return str(raised.value)


def test_the_bindings_check() -> None:
    checked(SOURCE)
    checked(SOURCE.replace("[W = w]", "[W = 0.5]"))


def test_an_unbound_label_is_refused_naming_the_label_and_the_call() -> None:
    message = refused(SOURCE.replace(" [W = w]", ""))
    assert "`inner`, called at line 11, reads the input label 'W'" in message
    assert "write `[W = <name>]` on the call" in message


def test_a_caller_local_of_the_labels_spelling_is_not_captured() -> None:
    source = SOURCE.replace("let w <-", "let W <-").replace(" [W = w]", "")
    assert "which the call does not bind" in refused(source)


def test_a_binding_the_program_does_not_read_is_refused() -> None:
    assert "'V'" in refused(SOURCE.replace("[W = w]", "[W = w, V = v]"))


def test_renaming_the_bound_names_consistently_keeps_the_hashes() -> None:
    renamed = SOURCE.replace("let w <-", "let weight <-").replace(
        "[W = w]", "[W = weight]"
    )
    assert module_hashes(checked(renamed)).module == (
        module_hashes(checked(SOURCE)).module
    )


def test_binding_a_label_to_another_name_changes_the_hashes() -> None:
    retargeted = SOURCE.replace("[W = w]", "[W = v]")
    assert module_hashes(checked(retargeted)).module != (
        module_hashes(checked(SOURCE)).module
    )


def test_a_call_inside_a_computation_takes_no_bracket_block() -> None:
    source = (
        "define double(v : Real) : Real !{} =\n"
        "    let y <- double(v) [W = v]\n"
        "    return y\n"
    )
    with pytest.raises(ParseError, match="passes every parameter as an argument"):
        parse(source)


def test_the_bindings_round_trip_through_the_emitter() -> None:
    emitted = module_to_source(parse(SOURCE.replace("[W = w]", "[W = w, q = 0.5]")))
    assert "let y <- inner(in) [W = w, q = 0.5]" in emitted
    assert module_to_source(parse(emitted)) == emitted


def test_the_release_hop_pun_binds_a_calls_labels() -> None:
    released = SOURCE.replace("let w <-", "let W <-").replace(" [W = w]", "")
    assert_migrates(
        released,
        released.replace("inner(in)\n", "inner(in) [W]\n"),
        feature="call_bindings",
    )
