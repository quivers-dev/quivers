"""A drawn program reads its caller only through the labels the draw binds.

A name the steps of a program read without binding it, which no
declaration declares, is an input label of the program; a draw from the
program (``let a <- program part(0.7) [group_idx = g]``) binds each label
to a name of the caller's scope or a number, and ``[group_idx]`` is the
pun ``group_idx = group_idx``. These tests check the refusals (an unbound
label, a caller local of the label's spelling that the draw does not bind,
a binding of a parameter, of a name the program binds, or of a name it
does not read), that the barrier is what refuses implicit capture, that the
bindings are hygienic on the reference machine and in the torch runtime
(renaming the caller's binding consistently keeps the meaning, binding
another name changes it), and that the bracket block round-trips through
the emitter.
"""

from __future__ import annotations

import pytest
import torch
import torch.distributions as D

from quivers.dsl import loads
from quivers.dsl.emit import module_to_source
from quivers.dsl.parser import parse
from quivers.dsl.program_elaboration import _InputBarrier
from quivers.incremental.identity import check_source
from quivers.qiec.content_hash import module_hashes

SOURCE = """\
object Row : FinSet 4
object Group : FinSet 2
object Val : Real 1

program part(tau : Real) : Row -> Val
    let effect : Group <- sample Normal(loc=0.0, scale=tau)
    let row_effect = effect[group_idx] * scale
    return row_effect

program caller : Row -> Val
    let scale <- sample Normal(loc=1.0, scale=0.1)
    let spread <- sample Normal(loc=1.0, scale=0.2)
    let a <- program part(0.7) [group_idx, scale]
    observe y : Row <- Normal(loc=a, scale=1.0)
    return y

export caller
"""

EFFECT = torch.tensor([0.3, -0.5])
Y = torch.tensor([0.1, 0.2, -0.4, 1.0])
GROUP_IDX = torch.tensor([0, 1, 1, 0])


def checked(source: str):
    return check_source(source.encode(), module_name="m", file_path="m.qvr")


def refused(source: str) -> str:
    with pytest.raises(Exception) as raised:
        checked(source)
    return str(raised.value)


def test_the_bindings_check() -> None:
    entry = next(item for item in checked(SOURCE).entries if item.name == "caller")
    assert "group_idx" in {parameter.name for parameter in entry.parameters}


def test_an_unbound_label_is_refused_naming_the_label_and_the_draw() -> None:
    message = refused(SOURCE.replace("[group_idx, scale]", "[group_idx]"))
    assert "program 'part', drawn at line 13, reads the input label 'scale'" in (
        message
    )
    assert "write `[scale = <name>]` on the draw" in message


def test_a_caller_local_of_the_labels_spelling_is_not_captured() -> None:
    message = refused(SOURCE.replace(" [group_idx, scale]", ""))
    assert "reads the input label 'scale', which the draw does not bind" in message


def test_a_binding_the_program_does_not_read_is_refused() -> None:
    message = refused(
        SOURCE.replace("[group_idx, scale]", "[group_idx, scale, spread]")
    )
    assert "the step binds 'spread', which program 'part' does not read" in message


def test_a_binding_of_a_parameter_is_refused() -> None:
    message = refused(SOURCE.replace("[group_idx, scale]", "[group_idx, scale, tau]"))
    assert "which program 'part' takes as a parameter" in message


def test_a_binding_of_a_name_the_program_binds_is_refused() -> None:
    message = refused(
        SOURCE.replace("[group_idx, scale]", "[group_idx, scale, effect]")
    )
    assert "which program 'part' binds itself, so it is not an input label" in (message)


def test_the_input_barrier_is_what_refuses_capture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without the barrier the unbound label reads the caller's local again."""
    source = SOURCE.replace("[group_idx, scale]", "[group_idx]")
    assert "which the draw does not bind" in refused(source)
    monkeypatch.setattr(_InputBarrier, "admits", lambda self, name: True)
    checked(source)


def test_renaming_the_bound_names_consistently_keeps_the_hashes() -> None:
    renamed = SOURCE.replace("let scale <-", "let gain <-").replace(
        "[group_idx, scale]", "[group_idx, scale = gain]"
    )
    assert module_hashes(checked(renamed)).module == (
        module_hashes(checked(SOURCE)).module
    )


def test_binding_a_label_to_another_name_changes_the_hashes() -> None:
    retargeted = SOURCE.replace("[group_idx, scale]", "[group_idx, scale = spread]")
    before, after = module_hashes(checked(SOURCE)), module_hashes(checked(retargeted))
    assert after.module != before.module
    assert after.declaration("computation", "caller").hash != (
        before.declaration("computation", "caller").hash
    )


def test_a_number_binds_the_label_to_its_value() -> None:
    two = SOURCE.replace("[group_idx, scale]", "[group_idx, scale = 2.0]")
    three = SOURCE.replace("[group_idx, scale]", "[group_idx, scale = 3.0]")
    assert module_hashes(checked(two)).module != module_hashes(checked(three)).module


def test_the_torch_runtime_reads_the_bound_names() -> None:
    """A run scores the host data and the local the draw binds, by binding."""
    source = SOURCE.replace("[group_idx, scale]", "[group_idx = g, scale = spread]")
    model = loads(source).morphism
    scale, spread = torch.tensor(1.5), torch.tensor(0.5)
    data = {
        "a$effect": EFFECT,
        "y": Y,
        "g": GROUP_IDX,
        "scale": scale,
        "spread": spread,
    }
    expected = (
        D.Normal(1.0, 0.1).log_prob(scale)
        + D.Normal(1.0, 0.2).log_prob(spread)
        + D.Normal(0.0, 0.7).log_prob(EFFECT).sum()
        + D.Normal(EFFECT[GROUP_IDX] * spread, 1.0).log_prob(Y).sum()
    )
    joint = model.log_joint(torch.zeros(1, 1), data)
    torch.testing.assert_close(joint.sum(), expected)
    retargeted = loads(
        SOURCE.replace("[group_idx, scale]", "[group_idx = g, scale]")
    ).morphism
    assert not torch.allclose(
        retargeted.log_joint(torch.zeros(1, 1), data).sum(), expected
    )


def test_the_bindings_round_trip_through_the_emitter() -> None:
    source = SOURCE.replace("[group_idx, scale]", "[group_idx = g, scale = 0.5]")
    emitted = module_to_source(parse(source))
    assert "let a <- program part(0.7) [group_idx = g, scale = 0.5]" in emitted
    assert module_to_source(parse(emitted)) == emitted
