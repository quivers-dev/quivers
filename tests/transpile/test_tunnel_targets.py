"""Masks on every target: handler-frame runtimes render them, others refuse.

A mask routes a request past the innermost handler of its instance. The
eight targets whose QIEC runtime renders handler frames render a mask as a
frame that adds one skip to the masked instance's requests; a handler of
that instance passes a request with a skip on, less one. The static
targets, which render no handler frames, refuse a mask that evidence
passing does not compile away, naming the ``tunnel`` capability. The
Python runtimes run the emitted program and agree with the reference
machine; the mutation control shows that without the masks the generic
handler would intercept the caller's request.
"""

from __future__ import annotations

import pytest

from quivers.dsl import Compiler, parse
from quivers.qiec import QiecModule, discharge_module, run_named
from quivers.transpile import transpile
from quivers.transpile._api import UnsupportedConstruct
from quivers.transpile.qiec_ir import capabilities_for_target, project_for_target

_HANDLER_TARGETS = (
    "pyro",
    "numpyro",
    "pymc",
    "edward2",
    "turing",
    "gen",
    "webppl",
    "church",
)
_STATIC_TARGETS = ("stan", "bugs", "jags")
_RUNNABLE = ("pyro", "pymc", "edward2")

# `late_half` resumes before its answer, so it is not tail-resumptive and
# evidence passing keeps it and its mask.
_SOURCE = """
effect Robust
    shrink : Real -> Real

instance robust : Robust

handler late_half for Robust : Real -> Real [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    shrink(x : Real) resumes 1 =>
        let answer <- resume(0.5 * x)
        return answer

handler tenth for Robust : Real -> Real [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    shrink(x : Real) resumes 1 =>
        resume(0.1 * x)

define generic(f : Real -> Real !{| rho}) : Real !{| rho} =
    handle robust with late_half in
        let own <- perform robust.shrink(8.0)
        let theirs <- f(10.0)
        return own + theirs

define shrunk(x : Real) : Real !{robust} =
    perform robust.shrink(x)

define caller() : Real !{} =
    handle robust with tenth in
        generic(shrunk)
"""

_MASK_CALL = {
    "pyro": "_qvr_qiec_mask(",
    "numpyro": "_qvr_qiec_mask(",
    "pymc": "_qvr_qiec_mask(",
    "edward2": "_qvr_qiec_mask(",
    "turing": "_qvr_qiec_mask(",
    "gen": "_qvr_qiec_mask(",
    "webppl": "_qvr_qiec_mask(",
    "church": "(_qvr-qiec-mask ",
}


def _module() -> QiecModule:
    compiler = Compiler(parse(_SOURCE))
    compiler.compile()
    assert compiler.qiec_module is not None
    return compiler.qiec_module


def _text(target: str) -> str:
    emitted = transpile(parse(_SOURCE), target=target)
    return emitted.decode() if isinstance(emitted, bytes) else emitted


@pytest.mark.parametrize("target", _HANDLER_TARGETS)
def test_a_handler_frame_target_renders_the_mask(target: str) -> None:
    assert capabilities_for_target(target).supports("tunnel")
    text = _text(target)
    assert _MASK_CALL[target] in text
    # The masked instance is named by its stable identity at the frame.
    module = _module()
    robust = str(next(item.entry.instance for item in module.instances))
    assert robust in text


@pytest.mark.parametrize("target", _STATIC_TARGETS)
def test_a_target_without_handler_frames_refuses_a_kept_mask(target: str) -> None:
    assert not capabilities_for_target(target).supports("tunnel")
    module = _module()
    with pytest.raises(UnsupportedConstruct) as error:
        project_for_target(module, discharge_module(module), target)
    kinds = [kind for kind in error.value.kinds if ":tunnel:" in kind]
    assert kinds and all(kind.startswith("qiec:capability:tunnel:") for kind in kinds)


@pytest.mark.parametrize("target", _RUNNABLE)
def test_the_emitted_program_agrees_with_the_reference_machine(target: str) -> None:
    reference = float(run_named(_module(), "caller", ()).value)
    # The generic handler halves its own request (8 -> 4); the caller's
    # request tunnels to `tenth` (10 -> 1).
    assert reference == pytest.approx(5.0)
    namespace: dict[str, object] = {}
    exec(_text(target), namespace)  # noqa: S102 - the emitted program
    assert float(namespace["qiec_caller"]()) == pytest.approx(reference)


@pytest.mark.parametrize("target", _RUNNABLE)
def test_without_the_mask_frame_the_runtime_intercepts(target: str) -> None:
    """The mutation control: a runtime that ignores the mask halves the
    caller's request too."""
    text = _text(target).replace(
        'request = {**request, "skip": request.get("skip", 0) + 1}', "pass"
    )
    assert "pass" in text
    namespace: dict[str, object] = {}
    exec(text, namespace)  # noqa: S102 - the mutated emitted program
    assert float(namespace["qiec_caller"]()) == pytest.approx(9.0)
