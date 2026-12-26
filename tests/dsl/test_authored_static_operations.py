"""Check a named scope through source lowering and ordinary export."""

from fractions import Fraction

import pytest

from quivers.dsl import Compiler, parse
from quivers.dsl.emit import module_to_source
from quivers.dsl.parser import ParseError
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec import Bind, Handle, Perform, dumps, exact_jvp, loads, run_named
from quivers.transpile import UnsupportedConstruct, transpile


_ORDINARY = """\
effect Reader
    read_value : Real

instance reader : Reader
instance other : Reader

handler fixed for Reader : Real -> Real with (value : Real) [coverage=total, forwards=none, implementation=authored]
    read_value resumes 1 =>
        resume(value)

handler shifted for Reader : Real -> Real with (value : Real) [coverage=total, forwards=none, implementation=authored]
    read_value resumes 1 =>
        resume(value + 1.0)

define region(captured : Real) : Real !{reader, other} =
    let a <- perform reader.read_value()
    let b <- perform other.read_value()
    return 3.0 * a + 5.0 * b + captured

define layer(inner : Real, captured : Real) : Real !{other} =
    handle reader with fixed(inner) in
        let a <- perform reader.read_value()
        let b <- perform other.read_value()
        return 3.0 * a + 5.0 * b + captured

define demo(outside : Real, inner : Real, kept : Real, captured : Real) : Real !{} =
    handle other with fixed(kept) in
        handle reader with fixed(outside) in
            let before <- perform reader.read_value()
            let during <- layer(inner, captured)
            let after <- perform reader.read_value()
            return before * 100.0 + during * 10.0 + after
"""

_DECLARATION = "scoped_operation local [instance=reader, elaborator=fixed, body_effects=[reader, other]]"
_USE = "handle reader with local[captured](inner) in"
_BODY = """\
        let a <- perform reader.read_value()
        let b <- perform other.read_value()
        return 3.0 * a + 5.0 * b + captured"""
_AUTHORED = _ORDINARY.replace(
    "define layer(", f"{_DECLARATION}\n\ndefine layer("
).replace("handle reader with fixed(inner) in", _USE)
_POINT = (2, 5, 11, 7)
_DIRECTION = (1, 3, -2, 4)


def _compile(source):
    return Compiler(parse(source), module_name="authored-static-scope")


def _observe(module, name="demo", point=_POINT):
    run = run_named(module, name, point)
    requests = tuple(
        (event.detail["instance"], event.detail["address"])
        for event in run.trace
        if event.event == "operation.requested"
    )
    return float(run.value), requests


def test_named_static_body_has_the_ordinary_handle_addresses_and_derivative():
    ordinary = _compile(_ORDINARY).qiec_module
    authored = _compile(_AUTHORED).qiec_module
    assert ordinary is not None and authored is not None
    restored = loads(dumps(authored))
    assert restored == authored and "ScopedOperation" not in dumps(authored)
    aliases = {item.name: item.entry.instance for item in restored.instances}
    layer = next(item for item in restored.computations if item.name == "layer")
    assert isinstance(layer.body, Handle) and isinstance(layer.body.computation, Bind)
    assert layer.body.instance == aliases["reader"]
    assert tuple(item.instance for item in layer.type.effects.entries) == (
        aliases["other"],
    )
    original = next(item for item in ordinary.computations if item.name == "layer")
    for transformed, direct in (
        (layer.body.computation, original.body.computation),
        (layer.body.computation.then, original.body.computation.then),
    ):
        assert isinstance(transformed, Bind) and isinstance(transformed.first, Perform)
        assert isinstance(direct, Bind) and isinstance(direct.first, Perform)
        assert (
            transformed.first.request.origin.static_site
            == direct.first.request.origin.static_site
        )
    expected = 101 * 2 + 30 * 5 + 50 * 11 + 10 * 7
    value, trace = _observe(restored)
    assert value == expected and _observe(ordinary) == (value, trace)
    assert len({address for _, address in trace}) == 4
    assert [instance for instance, _ in trace] == [
        str(aliases["reader"]),
        str(aliases["reader"]),
        str(aliases["other"]),
        str(aliases["reader"]),
    ]
    tangent = exact_jvp(restored, "demo", _POINT, _DIRECTION)
    assert (tangent.value, tangent.tangent) == (Fraction(expected), Fraction(131))

    revised = _compile(
        _AUTHORED.replace("elaborator=fixed", "elaborator=shifted")
    ).qiec_module
    assert revised is not None
    assert _observe(revised) == (expected + 30, trace)

    source = parse(_AUTHORED)
    emitted = module_to_source(source)
    assert _DECLARATION in emitted and _USE in emitted
    reparsed = _compile(emitted).qiec_module
    assert reparsed is not None and _observe(reparsed) == (value, trace)
    namespace = {}
    exec(transpile(source, target="pyro"), namespace)
    assert namespace["qiec_demo"](*_POINT) == expected
    plan = _compile(_AUTHORED).effect_plan("demo")
    with pytest.raises(UnsupportedConstruct) as refused:
        transpile(source, target="stan")
    assert plan.check_target("stan").refusals == tuple(refused.value.kinds)
    assert "qiec:capability:effectful-row:layer" in refused.value.kinds


def test_two_inline_uses_share_the_declaration_and_keep_their_own_sites():
    clone = f"""define second_layer(inner : Real, captured : Real) : Real !{{other}} =
    {_USE}
{_BODY}

"""
    authored = _compile(
        _AUTHORED.replace("define demo(", clone + "define demo(")
        + """
define twice(inner : Real, kept : Real, captured : Real) : Real !{} =
    handle other with fixed(kept) in
        let a <- layer(inner, captured)
        let b <- second_layer(inner + 1.0, captured)
        return a + b
"""
    ).qiec_module
    assert authored is not None
    value, trace = _observe(authored, "twice", (5, 11, 7))
    assert value == (3 * 5 + 5 * 11 + 7) + (3 * 6 + 5 * 11 + 7)
    assert len({address[0] for _, address in trace}) == len(trace) == 4
    assert trace[0][1][1] == trace[1][1][1] == (("call", "layer#1"),)
    assert trace[2][1][1] == trace[3][1][1] == (("call", "second_layer#2"),)


@pytest.mark.parametrize(
    ("before", "after", "message", "code"),
    [
        (
            "scoped_operation local",
            "scoped_operation fixed",
            "already names a scope or handler",
            "qiec-scoped-operation",
        ),
        (
            "elaborator=fixed",
            "elaborator=missing",
            "unknown scoped elaborator",
            "qiec-scoped-operation",
        ),
        (
            "body_effects=[reader, other]",
            "body_effects=[other]",
            "omits its selected instance",
            "qiec-scoped-operation",
        ),
        (
            "body_effects=[reader, other]",
            "body_effects=[reader]",
            "declared named instance",
            "qiec-scoped-operation",
        ),
        (
            "handle reader with local",
            "handle other with local",
            "different named instance",
            "qiec-scoped-operation",
        ),
        (
            "local[captured]",
            "local[Real[2]]",
            "captures must be local names",
            "qiec-scoped-operation",
        ),
        (
            "local[captured]",
            "local[missing]",
            "capture 'missing' is unavailable",
            "qiec-scoped-operation",
        ),
        (
            "local[captured]",
            "local[captured, captured]",
            "local already bound",
            "qiec-duplicate",
        ),
        ("local[captured]", "local", "unbound local 'captured'", "qiec-unbound"),
        (
            _BODY,
            "        region(captured)",
            "Call is outside the portable static scope",
            "qiec-scoped-operation",
        ),
    ],
)
def test_invalid_scope_refuses_before_execution(before, after, message, code):
    with pytest.raises(QiecDiagnosticError, match=message) as error:
        _compile(_AUTHORED.replace(before, after)).qiec_module
    assert error.value.code == code


def test_scope_declaration_requires_distinct_named_options():
    with pytest.raises(ParseError, match="body_effects repeats"):
        parse(
            _AUTHORED.replace(
                "body_effects=[reader, other]", "body_effects=[reader, reader]"
            )
        )
