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
