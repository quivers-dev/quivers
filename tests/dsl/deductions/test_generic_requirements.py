"""Generic code over a rule-free core requires what its uses fix.

A deduction signature whose rules never mention an atom leaves the atom's
arity and slot sorts to each extension. ``define is_sentence(module D :
Deduction extends English, item : D.Item)`` over a rule-free ``English``
names ``D.span(i, j, D.S)``, which fixes ``span`` to three slots, the third
an item, and ``S`` to none: the generic computation's principal
requirement. It runs on two lexicalized extensions; conflicting uses in
one body are refused at the second; an extension giving ``span`` other
slots is refused at the application, naming the use that fixed them; the
requirements are part of the computation's interface and its digest; and
without the scan the generic code no longer checks.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import didactic.api as dx
import pytest
import torch

from quivers.dsl import loads
from quivers.dsl.modules import ModuleError, interpret_source
from quivers.dsl.modules import elaborate
from quivers.dsl.ast_nodes import (
    LetExprNode,
    LetExprUnit,
    QiecComputation,
    QiecPattern,
    QiecWildcardPattern,
)
from quivers.dsl.modules import generic_uses
from quivers.dsl.modules.errors import SourceLocation
from quivers.dsl.modules.generic_uses import (
    DeductionRequirement,
    Locate,
    handled_kinds,
)
from quivers.dsl.modules.identity import ParameterModule
from quivers.qiec import invoke_entry

CORE = """\
object Word : FinSet 8

deduction signature Categorial
    atoms S, Fwd, Bwd, span

deduction signature English
    extends Categorial
    atoms NP, N

deduction Small : Word -> Word [start=S]
    extends English
    atoms kim, sleeps
    rule bwd : span(I, K, Y), span(K, J, Bwd(X, Y)) |- span(I, J, X)
    lexicon
        "Kim" : NP = kim
        "sleeps" : Bwd(S, NP) = sleeps

deduction Large : Word -> Word [start=S]
    extends English
    atoms kim, sees
    rule fwd : span(I, K, Fwd(X, Y)), span(K, J, Y) |- span(I, J, X)
    rule bwd : span(I, K, Y), span(K, J, Bwd(X, Y)) |- span(I, J, X)
    lexicon
        "Kim" : NP = kim
        "sees" : Fwd(Bwd(S, NP), NP) = sees
"""

SENTENCES = """\
export define sentences(module D : Deduction extends English, item : D.Item) : Int !{} =
    case item
        D.span(i, j, D.S) =>
            return 1
        _ =>
            return 0
"""

MAIN = """
define main(n : Int) : Int !{} =
    let big <- sentences(Large, Large.span(0, n, Large.S))
    let small <- sentences(Small, Small.span(0, n, Small.S))
    let noun <- sentences(Large, Large.span(0, n, Large.NP))
    return big * 100 + small * 10 + noun
"""

WIDE = """
deduction Wide : Word -> Word [start=S]
    extends English
    atoms kim, sleeps
    rule bwd : span(I, K, Y, W), span(K, J, Bwd(X, Y), W) |- span(I, J, X, W)

define main(n : Int) : Int !{} =
    let wide <- sentences(Wide, Wide.span(0, n, Wide.S, Wide.kim))
    return wide
"""


def _no_requirements(
    _declarations: Iterable[dx.Model],
    _parameters: Mapping[ParameterModule, Mapping[str, tuple[str, ...] | None]],
    _locate: Locate,
) -> dict[ParameterModule, dict[str, DeductionRequirement]]:
    """A use scan that reads nothing."""
    return {}


def _main(source: str) -> int:
    """Load a source and run its ``main`` at 2 on the reference machine."""
    module = loads(source).qiec
    assert module is not None
    value = invoke_entry(module, "main", (2,)).value
    assert isinstance(value, torch.Tensor | int)
    return int(value)


def _refusal(source: str) -> ModuleError:
    """The module error loading a source raises."""
    with pytest.raises(ModuleError) as caught:
        loads(source)
    return caught.value


def test_one_generic_computation_reads_two_lexicalized_extensions() -> None:
    assert _main(CORE + SENTENCES + MAIN) == 110


def test_the_requirements_are_part_of_the_interface() -> None:
    flat = interpret_source(CORE + SENTENCES)
    (entry,) = [
        entry for entry in flat.root_interface.entries if entry.name == "sentences"
    ]
    lines = entry.signature.splitlines()
    assert "requires D.S" in lines
    assert "requires D.span(a, b, D.Item)" in lines


def test_a_changed_requirement_changes_the_interface_digest() -> None:
    numeral = SENTENCES.replace("D.span(i, j, D.S)", "D.span(0, j, D.S)")
    same = interpret_source(CORE + SENTENCES).root_interface.digest()
    again = interpret_source(CORE + SENTENCES).root_interface.digest()
    changed = interpret_source(CORE + numeral).root_interface.digest()
    assert same == again
    assert same != changed
    (entry,) = [
        entry
        for entry in interpret_source(CORE + numeral).root_interface.entries
        if entry.name == "sentences"
    ]
    assert "requires D.span(Int, a, D.Item)" in entry.signature.splitlines()


def test_one_variable_in_two_slots_relates_them() -> None:
    swapped = SENTENCES.replace(
        "        _ =>\n            return 0",
        "        _ =>\n            return 0\n\n"
        "export define swap(module D : Deduction extends English, item : D.Item) : D.Item !{} =\n"
        "    case item\n"
        "        D.span(i, j, x) =>\n"
        "            return D.span(j, i, x)\n"
        "        _ =>\n"
        "            return item\n",
    )
    flat = interpret_source(CORE + swapped)
    (entry,) = [entry for entry in flat.root_interface.entries if entry.name == "swap"]
    assert "requires D.span(a, a, b)" in entry.signature.splitlines()


def test_two_arities_in_one_body_are_refused_at_the_second_use() -> None:
    conflicting = SENTENCES.replace(
        "        _ =>\n            return 0",
        "        D.span(i, D.S) =>\n            return 2\n        _ =>\n            return 0",
    )
    error = _refusal(CORE + conflicting + MAIN)
    assert error.code == "module-abstraction"
    assert "applies D.span to 2 argument(s) here and to 3" in str(error)
    second = (CORE + conflicting).splitlines().index("        D.span(i, D.S) =>") + 1
    assert error.diagnostic.location.line == second


def test_an_int_and_an_item_in_one_slot_are_refused_at_the_second_use() -> None:
    conflicting = SENTENCES.replace(
        "        _ =>\n            return 0",
        "        D.span(D.S, j, x) =>\n            return 2\n"
        "        D.span(0, j, x) =>\n            return 3\n"
        "        _ =>\n            return 0",
    )
    error = _refusal(CORE + conflicting + MAIN)
    assert error.code == "module-abstraction"
    assert "slot 1 of D.span as an Int here and as an item" in str(error)
    second = (CORE + conflicting).splitlines().index("        D.span(0, j, x) =>") + 1
    assert error.diagnostic.location.line == second


def test_an_extension_with_another_arity_is_refused_at_the_application() -> None:
    source = CORE + SENTENCES + WIDE
    error = _refusal(source)
    assert error.code == "signature-mismatch"
    message = str(error)
    use = source.splitlines().index("        D.span(i, j, D.S) =>") + 1
    application = next(
        number
        for number, line in enumerate(source.splitlines(), start=1)
        if "sentences(Wide" in line
    )
    assert "needs D.span with 3 slot(s) (a, b, item)" in message
    assert f":{use}:" in message
    assert "deduction Wide gives 'span' the slots (item, item, item, item)" in message
    assert error.diagnostic.location.line == application


def test_the_generic_code_does_not_check_without_the_use_scan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(elaborate, "infer_requirements", _no_requirements)
    with pytest.raises(Exception) as caught:
        _main(CORE + SENTENCES + MAIN)
    assert "span" in str(caught.value)


DEPTH = """
export define nested(module D : Deduction extends English, n : Int) : D.Item !{} =
    if n == 0 then
        return D.S
    else
        let inner <- nested(D, n - 1)
        return D.Fwd(inner, inner)

define depth(module D : Deduction extends English, item : D.Item) : Int !{} =
    case item
        D.Fwd(x, y) =>
            let below <- depth(D, x)
            return below + 1
        _ =>
            return 0

define main(n : Int) : Int !{} =
    let item <- nested(Large, n)
    let found <- depth(Large, item)
    return found
"""


def test_a_recursive_call_result_is_an_item_of_the_parameter() -> None:
    assert _main(CORE + DEPTH) == 2
    (entry,) = [
        entry
        for entry in interpret_source(CORE + DEPTH).root_interface.entries
        if entry.name == "nested"
    ]
    lines = entry.signature.splitlines()
    assert "requires D.Fwd(D.Item, D.Item)" in lines
    assert "requires D.Fwd(a, a)" not in lines


def test_a_call_result_in_a_slot_used_as_an_int_is_refused() -> None:
    conflicting = DEPTH.replace(
        "        return D.Fwd(inner, inner)",
        "        let wrapped = D.Fwd(inner, inner)\n        return D.Fwd(0, wrapped)",
    )
    error = _refusal(CORE + conflicting)
    assert error.code == "module-abstraction"
    assert "slot 1 of D.Fwd" in str(error)


DATA = "import std.data as Data\n\n"

READER = """
define depth(module D : Deduction extends English, item : D.Item) : Int !{} =
    case item
        D.Fwd(x, y) =>
            let below <- depth(D, x)
            return below + 1
        _ =>
            return 0
"""

OPTION = """
export define formula(module D : Deduction extends English, n : Int) : Data.Option[D.Item] !{} =
    if n == 0 then
        return Data.Some(D.S)
    else
        let r <- formula(D, n - 1)
        let s <- formula(D, n - 1)
        case (r, s)
            (Data.Some(i), Data.Some(j)) =>
                return Data.Some(D.Fwd(i, j))
            _ =>
                return Data.None

define main(n : Int) : Int !{} =
    let built <- formula(Large, n)
    case built
        Data.Some(item) =>
            let found <- depth(Large, item)
            return found
        _ =>
            return 0
"""


def _signature(source: str, name: str) -> list[str]:
    """The interface lines of one computation of a source."""
    (entry,) = [
        entry
        for entry in interpret_source(source).root_interface.entries
        if entry.name == name
    ]
    return entry.signature.splitlines()


def test_a_constructor_pattern_over_a_tuple_of_options_reads_items() -> None:
    source = DATA + CORE + READER + OPTION
    assert _main(source) == 2
    lines = _signature(source, "formula")
    assert "requires D.Fwd(D.Item, D.Item)" in lines


LIST = """
export define first(module D : Deduction extends English, items : Data.List[D.Item]) : D.Item !{} =
    case items
        Data.Cons(x, rest) =>
            return D.Fwd(x, x)
        _ =>
            return D.S

define main(n : Int) : Int !{} =
    let item <- first(Large, Data.Cons(Large.S, Data.Nil))
    let found <- depth(Large, item)
    return found
"""


def test_a_list_pattern_reads_its_element_type() -> None:
    source = DATA + CORE + READER + LIST
    assert _main(source) == 1
    assert "requires D.Fwd(D.Item, D.Item)" in _signature(source, "first")


ANNOTATED = """
export define wrap(module D : Deduction extends English, item : D.Item) : D.Item !{} =
    case item
        D.span(i, j, x) =>
            let y : D.Item = x
            return D.Fwd(y, y)
        _ =>
            return item

define main(n : Int) : Int !{} =
    let item <- wrap(Large, Large.span(0, n, Large.S))
    let found <- depth(Large, item)
    return found
"""


def test_an_annotated_let_fixes_the_slots_its_value_fills() -> None:
    source = CORE + READER + ANNOTATED
    assert _main(source) == 1
    lines = _signature(source, "wrap")
    assert "requires D.Fwd(D.Item, D.Item)" in lines
    assert "requires D.span(a, b, D.Item)" in lines


def test_a_variable_of_undetermined_type_leaves_its_slots_open() -> None:
    source = CORE + READER + ANNOTATED.replace("let y : D.Item = x", "let y = x")
    assert _main(source) == 1
    lines = _signature(source, "wrap")
    assert "requires D.span(a, b, c)" in lines
    assert "requires D.Fwd(c, c)" in lines


def test_a_variable_annotated_as_an_int_and_an_item_is_refused_at_the_second_use() -> (
    None
):
    conflicting = ANNOTATED.replace(
        "            let y : D.Item = x\n",
        "            let y : D.Item = x\n            let k : Int = x\n",
    )
    error = _refusal(CORE + READER + conflicting)
    assert error.code == "module-abstraction"
    assert "uses 'x' as an Int here and as an item" in str(error)
    second = (CORE + READER + conflicting).splitlines().index(
        "            let k : Int = x"
    ) + 1
    assert error.diagnostic.location.line == second


def _variants(base: type[dx.Model]) -> set[type[dx.Model]]:
    """Every kind of the source syntax tree below a node base class.

    Later stages (the transpiler's intermediate form) extend the value
    union with kinds of their own, which never occur in a checking program.
    """
    found: set[type[dx.Model]] = set()
    pending = list(base.__subclasses__())
    while pending:
        kind = pending.pop()
        if kind.__module__.startswith("quivers.dsl.ast_nodes."):
            found.add(kind)
        pending.extend(kind.__subclasses__())
    return found


def test_every_value_pattern_and_computation_kind_has_a_rule() -> None:
    handled = handled_kinds()
    assert _variants(LetExprNode) == handled["value"]
    assert _variants(QiecPattern) == handled["pattern"]
    assert _variants(QiecComputation) == handled["computation"]


def _here(line: int, column: int) -> SourceLocation:
    """A flat-program position as its own location."""
    return SourceLocation(file="<flat>", line=line, column=column)


@pytest.mark.parametrize(
    ("rule", "node"),
    [
        ("_value", QiecWildcardPattern()),
        ("_pattern", LetExprUnit()),
        ("_computation", LetExprUnit()),
    ],
)
def test_a_kind_without_a_rule_raises(rule: str, node: dx.Model) -> None:
    scan = generic_uses._Scan((), generic_uses._Declarations(()), _here)
    with pytest.raises(TypeError, match="no requirement rule for the"):
        getattr(scan, rule)(node, None)
