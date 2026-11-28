"""Contextual bounded weighted clauses in the ordinary checked surface."""

from itertools import product
from pathlib import Path

import pytest

from quivers.dsl import Compiler, parse
from quivers.dsl.emit import module_to_source
from quivers.dsl.parser import ParseError
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.dsl.qiec_tooling import call_sites
from quivers.qiec import Bind, Call, Resume, dumps, host_value, loads, run_named

_SOURCE = (
    Path(__file__).resolve().parents[2]
    / "docs/examples/qiec/bounded-weighted-total.qvr"
).read_text(encoding="utf-8")
_TOTAL = (
    "total i : 3 of [w0, w1, w2][i] * resume([false, true, true][i]) using (plus, act)"
)
_EXPLICIT = """let r0 <- resume(false)
        let r1 <- resume(true)
        let r2 <- resume(true)
        let a0 <- act(w0, r0)
        let a1 <- act(w1, r1)
        let a2 <- act(w2, r2)
        let p <- plus(a0, a1)
        plus(p, a2)"""


def _compile(text):
    module = Compiler(parse(text), module_name="bounded-weighted-total").qiec_module
    assert module is not None
    wire = dumps(module)
    decoded = loads(wire)
    assert dumps(decoded) == wire
    return decoded


def _nodes(module):
    body = (
        next(handler for handler in module.handlers if handler.name == "fold")
        .clauses[0]
        .body
    )
    first = []
    while isinstance(body, Bind):
        first.append(body.first)
        body = body.then
    return (*first, body)


def _oracle(include, *, reorder=False):
    answer = [False, False]
    tags = (False, True, True) if not reorder else (True, False, True)
    for i, j in product(range(3), repeat=2):
        x, y = tags[i], tags[j]
        if (True, True, include)[i] and (x, False, include)[j]:
            answer[0] ^= x
            answer[1] ^= y
    return tuple(answer)


def _addresses(execution):
    return tuple(
        event.detail["address"]
        for event in execution.trace
        if event.event == "operation.requested"
    )


def _shots(execution):
    return tuple(
        event.detail["shot"]
        for event in execution.trace
        if event.event == "resumption.invoked"
    )


@pytest.mark.parametrize("include", (False, True))
def test_weighted_total_matches_native_explicit_body_and_exhaustive_words(include):
    macro = _compile(_SOURCE)
    explicit = _compile(_SOURCE.replace(_TOTAL, _EXPLICIT))
    actual = run_named(macro, "weighted", (include,))
    expected = run_named(explicit, "weighted", (include,))
    assert host_value(actual.value) == host_value(expected.value) == _oracle(include)
    assert _shots(actual) == _shots(expected) == (0, 0, 1, 2, 1, 0, 1, 2, 2, 0, 1, 2)
    assert len(set(_addresses(actual))) == 4
    assert _addresses(actual) == _addresses(expected)

    nodes = _nodes(macro)
    assert len(nodes) == 8
    assert all(isinstance(node, Resume) for node in nodes[:3])
    assert tuple(node.value.value for node in nodes[:3]) == (False, True, True)
    assert len({node.origin.site_id() for node in nodes[:3]}) == 3
    subjects = {item.name: item.id for item in macro.computations}
    assert all(isinstance(node, Call) for node in nodes[3:])
    assert (
        tuple(node.callee for node in nodes[3:])
        == (subjects["act"],) * 3 + (subjects["plus"],) * 2
    )


def test_weighted_total_order_and_duplicate_lanes_are_observable():
    module = _compile(_SOURCE.replace("[false, true, true]", "[true, false, true]"))
    result = host_value(run_named(module, "weighted", (False,)).value)
    assert result == _oracle(False, reorder=True) != _oracle(False)
    single = """
define single() : (Bool * Bool) !{} =
    handle choices with fold in
        let x <- perform choices.pick(true, true, true)
        return (x, false)
"""
    omitted = _EXPLICIT.replace("        let r2 <- resume(true)\n", "")
    omitted = omitted.replace("        let a2 <- act(w2, r2)\n", "")
    omitted = omitted.replace(
        "        let p <- plus(a0, a1)\n        plus(p, a2)", "        plus(a0, a1)"
    )
    complete = run_named(_compile(_SOURCE + single), "single")
    changed = run_named(_compile(_SOURCE.replace(_TOTAL, omitted) + single), "single")
    assert host_value(complete.value) == (False, False)
    assert host_value(changed.value) == (True, False)
    assert _shots(complete) == (0, 1, 2)
    assert _shots(changed) == (0, 1)


def test_weighted_total_round_trip_keep_contextual_names_and_nominal_sites():
    legacy = """
define total(x : Bool) : Bool !{} =
    return x

define call_total() : Bool !{} =
    total(true)
"""
    source = _SOURCE + legacy
    emitted = module_to_source(parse(source))
    assert module_to_source(parse(emitted)) == emitted
    spaced = source.replace("total i : 3 of", "total   i   :  3   of")
    for other in (emitted, spaced):
        assert tuple(
            node.origin.site_id() for node in _nodes(_compile(source))
        ) == tuple(node.origin.site_id() for node in _nodes(_compile(other)))
    sites = {site.callee: site for site in call_sites(parse(source))}
    line = next(
        line for line in source.splitlines() if line.lstrip().startswith("total i")
    )
    assert (sites["plus"].col, sites["act"].col) == (
        line.index("plus"),
        line.index("act"),
    )
    assert host_value(run_named(_compile(source), "call_total").value) is True


@pytest.mark.parametrize(
    ("old", "new", "message"),
    (
        ("i : 3", "i : 0", "width must be between 2 and 32"),
        ("i : 3", "i : 1", "width must be between 2 and 32"),
        ("i : 3", "i : 33", "width must be between 2 and 32"),
        ("i : 3", "i : 2", "must match both bundles"),
        ("[w0, w1, w2]", "[w0, w2, w1]", "declaration order"),
        ("[w0, w1, w2]", "[w0, w1]", "must match both bundles"),
        ("[false, true, true][i]", "[false, true, true][j]", "same fresh"),
        ("[false, true, true]", "[false, w1, true]", "closed literals"),
        ("[false, true, true]", "[false, (true, true), true]", "operation result type"),
        ("using (plus, act)", "using (plus, missing)", "exact closed pure signature"),
        ("using (plus, act)", "using (plus, plus)", "exact closed pure signature"),
        ("resumes omega", "resumes 1", "requires resumes omega"),
    ),
)
def test_weighted_total_refuses_invalid_contracts(old, new, message):
    with pytest.raises(QiecDiagnosticError, match=message) as exc:
        _compile(_SOURCE.replace(old, new))
    assert exc.value.code == "qiec-weighted-total"


def test_weighted_total_refuses_transitive_recursive_helper():
    mutated = _SOURCE.replace("        return v", "        act(weight, v)")
    with pytest.raises(QiecDiagnosticError, match="recursive pure computation"):
        _compile(mutated)


def test_weighted_total_accepts_binary_and_exact_expansion_limit():
    operations = _SOURCE[: _SOURCE.index("effect WeightedBranches")]
    for count in (2, 32):
        names = tuple(f"w{i}" for i in range(count))
        weights = ", ".join(names)
        binders = ", ".join(f"{name} : Bool" for name in names)
        types = " * ".join(("Bool",) * count)
        responses = ", ".join(("false", *("true",) * (count - 1)))
        arguments = ", ".join(("false", *("true",) * (count - 1)))
        source = (
            operations
            + f"""
effect WeightedBranches
    pick : {types} -> Bool

instance choices : WeightedBranches

handler fold for WeightedBranches : (Bool * Bool) -> (Bool * Bool) [coverage=total]
    pick({binders}) resumes omega =>
        total i : {count} of [{weights}][i] * resume([{responses}][i]) using (plus, act)

define weighted() : (Bool * Bool) !{{}} =
    handle choices with fold in
        let x <- perform choices.pick({arguments})
        return (x, false)
"""
        )
        module = _compile(source)
        assert len(_nodes(module)) == 3 * count - 1
        actual = run_named(module, "weighted")
        assert host_value(actual.value) == (True, False)
        assert _shots(actual) == tuple(range(count))


def test_weighted_total_refuses_hidden_effect_even_with_empty_signature():
    begin = _SOURCE.index("    if weight then")
    end = _SOURCE.index("effect WeightedBranches")
    source = (
        _SOURCE[:begin]
        + """    handle choices with fold in
        let ignored <- perform choices.pick(false, false, false)
        return v

"""
        + _SOURCE[end:]
    )
    with pytest.raises(QiecDiagnosticError, match="effect or handler"):
        _compile(source)


def test_weighted_total_width_is_a_literal_and_contextual():
    with pytest.raises(ParseError):
        parse(_SOURCE.replace("i : 3", "i : width"))
