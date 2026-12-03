"""A lexicon written as de Bruijn constructor trees, converted to notation.

``lexicon_debruijn.qvr`` writes each lexical meaning as the constructor tree
of the logic's family, with de Bruijn variables; ``lexicon_notation.qvr``
writes the same lexicon in the logic's notation. Every entry means the same
term on the reference machine and has the same content hash, so the
conversion changed nothing but the spelling.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.dsl.modules import interpret_file
from quivers.dsl.notation.elaborate import notation_program
from quivers.dsl.qiec_lowering import lower_qvr_to_qiec
from quivers.qiec.content_hash import module_hashes
from quivers.qiec.evaluator import RuntimeConstructor
from quivers.qiec.execution import run_named
from quivers.qiec.module import QiecModule
from quivers.structural.families import signature_families
from quivers.structural.signature import Term

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "notation"

type Loaded = tuple[QiecModule, dict[str, Term]]

ENTRIES = ("every", "some", "no", "dog", "barks", "chases", "itself")


def _load(name: str) -> tuple[QiecModule, dict[str, Term]]:
    flat = interpret_file(FIXTURES / name, roots=(FIXTURES,))
    module = lower_qvr_to_qiec(flat.module, module_name="lexicon", file_path=name)
    program = notation_program(flat.module.statements, file=name)
    families = signature_families(program.syntaxes["logic:Logic"].signature, "lexicon")
    terms: dict[str, Term] = {}
    for entry in ENTRIES:
        value = run_named(module, entry, ()).value
        assert isinstance(value, RuntimeConstructor)
        terms[entry] = families.term(value, "Term")
    return module, terms


@pytest.fixture(scope="module")
def loaded() -> tuple[Loaded, Loaded]:
    return _load("lexicon_debruijn.qvr"), _load("lexicon_notation.qvr")


@pytest.mark.parametrize("entry", ENTRIES)
def test_each_entry_means_the_same_term(
    loaded: tuple[Loaded, Loaded], entry: str
) -> None:
    (_, by_hand), (_, notation) = loaded
    assert notation[entry] == by_hand[entry]


@pytest.mark.parametrize("entry", ENTRIES)
def test_each_entry_has_the_same_content_hash(
    loaded: tuple[Loaded, Loaded], entry: str
) -> None:
    (by_hand, _), (notation, _) = loaded
    left = module_hashes(by_hand).declaration("computation", entry)
    right = module_hashes(notation).declaration("computation", entry)
    assert left == right


def test_the_notation_lexicon_is_written_without_de_bruijn_indices() -> None:
    text = (FIXTURES / "lexicon_notation.qvr").read_text(encoding="utf-8")
    assert ".var(" not in text and "Lam(" not in text.split("open notation")[1]
