"""A study relation's contract is its algebra, ordered tapes, and live weights."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from quivers.dsl import (
    QiecDiagnosticError,
    check_module_language,
    load,
    loads,
    module_to_source,
    parse,
)
from quivers.dsl.modules import MappingLoader, ModuleError, interpret_source
from quivers.qiec import invoke_entry
from quivers.qiec.evaluator import RuntimeRecord

_SIGNATURE = """\
signature Study
    alphabet Sigma
    alphabet Gamma
    relation spelling [algebra=markov]
        input Gamma
        output Sigma
"""
_FILLER = """
module Filler
    export object Sigma : {a, b}
    export object Gamma : {a, b}
    export relation spelling [algebra=markov, states=2]
        input Gamma
        output Sigma
        initial 0 [weight=1.0]
        arc 0 -> 1 [labels=(a, a), weight=0.5]
        final 1 [weight=1.0]

module Concrete : Study = Filler
"""


def test_relation_signature_prints_its_tapes_and_weights() -> None:
    spec = _SIGNATURE + "        weights : {move : Real}\n"
    emitted = module_to_source(parse(spec))
    assert "    relation spelling [algebra=markov]\n" in emitted
    assert "        weights : {move : Real}\n" in emitted
    assert module_to_source(parse(emitted)) == emitted


def test_relation_signature_matches_checked_live_weight_types() -> None:
    loads(_SIGNATURE + _FILLER)
    weighted = _FILLER.replace("weight=0.5", "weight=move")
    loads(_SIGNATURE + "        weights : {move : Real}\n" + weighted)
    with pytest.raises(ModuleError, match="expected weights .*Real"):
        loads(_SIGNATURE + "        weights : {move : Int}\n" + weighted)


@pytest.mark.parametrize(
    ("before", "after", "diagnostic"),
    (
        ("input Gamma", "input Sigma", "same ordered input and output tape alphabets"),
        ("input Gamma", "output Gamma", "same ordered input and output tape alphabets"),
        ("algebra=markov", "algebra=logprob", "expected the markov relation algebra"),
        ("weight=0.5", "weight=move", "expected weights"),
    ),
)
def test_relation_signature_refuses_another_interface(
    before: str, after: str, diagnostic: str
) -> None:
    with pytest.raises(ModuleError, match=diagnostic) as raised:
        loads(_SIGNATURE + _FILLER.replace(before, after))
    assert raised.value.code == "signature-mismatch"


def test_a_weights_field_of_another_scalar_is_refused_by_the_carrier() -> None:
    source = (
        "import std.strings as Strings\n\n"
        + _SIGNATURE
        + "        weights : {move : Int}\n"
        + """
module Uses(S : Study)
    export define total(w : S.spelling.Weights) : Real !{} =
        let lim <- Strings.limits()
        S.spelling.weight(S.spelling.any0, S.spelling.any1, w, lim)
"""
    )
    with pytest.raises(
        (ModuleError, QiecDiagnosticError),
        match="field 'move' must have scalar or tensor entries of type Real",
    ):
        loads(source)
    loads(source.replace("move : Int", "move : Real"))


def test_file_relation_matches_with_weights_read_as_constants(tmp_path: Path) -> None:
    (tmp_path / "spelling.tsv").write_text("source\ttarget\tprob\na\tb\t0.5\n")
    filler = """
module Filler
    export object Sigma : {a, b}
    export object Gamma : {a, b}
    export relation spelling [algebra=markov] from "spelling.tsv"
        input Gamma
        output Sigma
        entries [words=(source, target), weight=prob]

module Concrete : Study = Filler
"""
    source = tmp_path / "study.qvr"
    source.write_text(_SIGNATURE + filler)
    load(source)


def _reader_modules(*, unique: bool, alphabet: str, second: str) -> dict[str, str]:
    signature = _SIGNATURE.replace("signature Study\n", "export signature Study\n")
    if unique:
        signature = signature.replace(
            "alphabet Gamma", "alphabet Gamma [decoding=unique]"
        )
    return {
        "sigs": signature + "\nhole StudyData : Study\n",
        "reader": f"""\
export object Sigma : {{a}}
export object Gamma : {alphabet}
export relation spelling [algebra=markov, states=3]
    input Gamma
    output Sigma
    initial 0 [weight=1.0]
    arc 0 -> 1 [labels=(a, eps), weight=1.0]
    arc 1 -> 2 [labels=({second}, a), weight=0.5]
    final 2 [weight=1.0]
""",
    }


def _reader(*, constructor: str, word: str) -> str:
    return f"""\
import sigs
import StudyData

export define total() : Real !{{}} =
    let lim = {{states = 100, work = 1000, closure = 100}}
    StudyData.spelling.weight(StudyData.spelling.{constructor}("{word}"), StudyData.spelling.any1, {{}}, lim)
"""


def test_abstract_relation_uses_explicit_tokens_for_general_alphabet() -> None:
    source = _reader(constructor="tape0_split", word="a aa")
    modules = _reader_modules(unique=False, alphabet="{a, aa}", second="aa")
    abstract = interpret_source(source, loader=MappingLoader(modules))
    assert check_module_language(abstract) is not None

    linked = loads(source + "\nlink StudyData = reader\n", modules=modules)
    assert linked.qiec is not None
    value = invoke_entry(linked.qiec, "total").value
    assert isinstance(value, int | float | torch.Tensor)
    assert float(value) == pytest.approx(0.5)


def test_abstract_relation_refuses_raw_text_without_the_decoding_contract() -> None:
    source = _reader(constructor="tape0", word="abb")
    modules = _reader_modules(unique=False, alphabet="{a, ab, bb}", second="bb")
    abstract = interpret_source(source, loader=MappingLoader(modules))
    with pytest.raises(QiecDiagnosticError, match="needs uniquely decodable symbols"):
        check_module_language(abstract)


def test_unique_decoding_requires_more_than_an_enumeration() -> None:
    source = _reader(constructor="tape0", word="aaa")
    modules = _reader_modules(unique=True, alphabet="{a, aa}", second="aa")
    with pytest.raises(ModuleError, match=r"uniquely decodable; 'aa' reads as"):
        loads(source + "\nlink StudyData = reader\n", modules=modules)


def test_raw_text_accepts_a_uniquely_decodable_code_with_proper_prefixes() -> None:
    source = _reader(constructor="tape0", word="abb")
    modules = _reader_modules(unique=True, alphabet="{a, ab, bb}", second="bb")
    abstract = interpret_source(source, loader=MappingLoader(modules))
    assert check_module_language(abstract) is not None

    linked = loads(source + "\nlink StudyData = reader\n", modules=modules)
    assert linked.qiec is not None
    value = invoke_entry(linked.qiec, "total").value
    assert isinstance(value, int | float | torch.Tensor)
    assert float(value) == pytest.approx(0.5)


def test_a_closure_preserves_an_abstract_relations_query_interface() -> None:
    source = _reader(constructor="tape0_split", word="a aa")
    source = (
        source.replace(
            "\nexport define total",
            "\nrelation reading = closure(StudyData.spelling)\n\nexport define total",
        )
        .replace("StudyData.spelling.weight", "reading.weight")
        .replace("StudyData.spelling.tape0_split", "reading.tape0_split")
        .replace("StudyData.spelling.any1", "reading.any1")
    )
    modules = _reader_modules(unique=False, alphabet="{a, aa}", second="aa")
    abstract = interpret_source(source, loader=MappingLoader(modules))
    assert check_module_language(abstract) is not None

    linked = loads(source + "\nlink StudyData = reader\n", modules=modules)
    assert linked.qiec is not None
    value = invoke_entry(linked.qiec, "total").value
    assert isinstance(value, int | float | torch.Tensor)
    assert float(value) == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("recipe", "diagnostic"),
    (
        (
            "union(StudyData.spelling, invert(StudyData.spelling))",
            "identical ordered tape types",
        ),
        (
            "join(StudyData.spelling, StudyData.spelling, 0, 1)",
            "same nominal shared tape",
        ),
        ("compose(StudyData.spelling, StudyData.spelling)", "same nominal shared tape"),
    ),
)
def test_abstract_relation_recipes_keep_nominal_tape_checks(
    recipe: str, diagnostic: str
) -> None:
    source = f"import sigs\nimport StudyData\nrelation invalid = {recipe}\n"
    modules = _reader_modules(unique=False, alphabet="{a, aa}", second="aa")
    abstract = interpret_source(source, loader=MappingLoader(modules))
    with pytest.raises(QiecDiagnosticError, match=diagnostic):
        check_module_language(abstract)


_SCHEMA = """\
import sigs
import StudyData

export relation edit [algebra=markov]
    input StudyData.Sigma
    output StudyData.Sigma
    state q, final
    initial q [weight=1.0]
    for x : StudyData.Sigma
        arc q -> final [labels=(x, x), weight=1.0]
    for x : StudyData.Sigma, y : StudyData.Sigma when x != y
        arc q -> final [labels=(x, y), weight=change[x, y]]
    final final [weight=1.0]

export define counts(w : edit.Weights) : edit.Counts !{} =
    let lim = {states = 100, work = 1000, closure = 100}
    edit.expected_counts(edit.tape0_split("a"), edit.tape1_split("a"), w, lim)
"""
_SCHEMA_SIGNATURE = """\
export signature Study
    alphabet Sigma
    alphabet Gamma

hole StudyData : Study
"""


def test_symbolic_schema_checks_and_links_even_when_guard_emits_no_arcs() -> None:
    modules = {
        "sigs": _SCHEMA_SIGNATURE,
        "symbols": "export object Sigma : {a}\nexport object Gamma : {a}\n",
    }
    generic = interpret_source(_SCHEMA, loader=MappingLoader(modules))
    assert check_module_language(generic) is not None

    program = loads(_SCHEMA + "\nlink StudyData = symbols\n", modules=modules)
    assert program.qiec is not None
    value = invoke_entry(program.qiec, "counts", ({"change": [[0.75]]},)).value
    assert isinstance(value, RuntimeRecord)
    assert value.labels == ("change",)
    assert torch.as_tensor(value.values[0]).tolist() == [[0.0]]


def test_linked_string_graph_uses_concrete_relations_alongside_abstract_schemas() -> (
    None
):
    modules = {
        "sigs": _SCHEMA_SIGNATURE,
        "channel": _SCHEMA,
        "symbols": "export object Sigma : {a}\nexport object Gamma : {a}\n",
    }
    source = """\
import channel
import symbols
link StudyData = symbols

string_graph recording
    variable left : symbols.Sigma
    variable right : symbols.Sigma
    factor channel.edit(left, right)

export define render() : String !{} =
    recording.left.text(recording.left.word("a"))
"""
    program = loads(source, modules=modules)
    assert program.qiec is not None
    assert invoke_entry(program.qiec, "render").value == "a"


@pytest.mark.parametrize(
    ("before", "after", "diagnostic"),
    (
        ("labels=(x, y)", "labels=(x, a)", "symbol of tape alphabet"),
        ("labels=(x, y)", "labels=(x, 0)", "symbol of tape alphabet"),
        ("y : StudyData.Sigma", "y : StudyData.Gamma", "symbol of tape alphabet"),
        ("weight=change[x, y]", "weight=change[x, 0]", "index of weight 'change'"),
        ("arc q -> final", "arc q -> missing", "unknown named state 'missing'"),
    ),
)
def test_symbolic_schema_refuses_unproved_indices_and_labels(
    before: str, after: str, diagnostic: str
) -> None:
    source = _SCHEMA.replace(before, after)
    generic = interpret_source(
        source, loader=MappingLoader({"sigs": _SCHEMA_SIGNATURE})
    )
    with pytest.raises(QiecDiagnosticError, match=diagnostic):
        check_module_language(generic)


def test_abstract_relation_instances_keep_independent_scoped_weights() -> None:
    source = """\
import sigs
import StudyData

export relation paired = join(instantiate(StudyData.spelling, "first"), instantiate(StudyData.spelling, "second"), 0, 0, keep_shared=true)

export define total(first : Real, second : Real) : Real !{} =
    let lim = {states = 100, work = 1000, closure = 100}
    paired.weight(paired.tape0_split("a"), paired.any1, paired.any2, {first_entry = first, second_entry = second}, lim)
"""
    signature = _SIGNATURE.replace("signature Study\n", "export signature Study\n")
    modules = {
        "sigs": signature
        + "        weights : {entry : Real}\n\nhole StudyData : Study\n",
        "reader": """\
export object Sigma : {a}
export object Gamma : {a, b}
export relation spelling [algebra=markov, states=2]
    input Gamma
    output Sigma
    initial 0 [weight=1.0]
    arc 0 -> 1 [labels=(a, a), weight=entry]
    final 1 [weight=1.0]
""",
    }
    abstract = interpret_source(source, loader=MappingLoader(modules))
    assert check_module_language(abstract) is not None

    wrong = source.replace("second_entry = second", "entry = second")
    abstract = interpret_source(wrong, loader=MappingLoader(modules))
    with pytest.raises(QiecDiagnosticError, match="second_entry"):
        check_module_language(abstract)

    wrong_scope = source.replace('"first"', '"two words"')
    abstract = interpret_source(wrong_scope, loader=MappingLoader(modules))
    with pytest.raises(QiecDiagnosticError, match="requires a single identifier"):
        check_module_language(abstract)

    collision = (
        source
        + """
relation one = instantiate(StudyData.spelling, "outer_inner")
relation two = instantiate(instantiate(StudyData.spelling, "inner"), "outer")
"""
    )
    abstract = interpret_source(collision, loader=MappingLoader(modules))
    with pytest.raises(
        QiecDiagnosticError, match="namespace collision for 'outer_inner_entry'"
    ):
        check_module_language(abstract)

    linked = loads(source + "\nlink StudyData = reader\n", modules=modules)
    assert linked.qiec is not None
    result = invoke_entry(linked.qiec, "total", (0.25, 0.5)).value
    assert isinstance(result, int | float | torch.Tensor)
    assert float(result) == pytest.approx(0.125)
