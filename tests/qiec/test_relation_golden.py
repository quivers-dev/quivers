"""The relation and string-graph evaluators reproduce the recorded golden corpus.

`tests/qiec/golden/relation_corpus.py` defines the cases and records
`relation_corpus.json`. A changed result fails here until it is recorded
again, in its own commit, with the reason.
"""

from __future__ import annotations

import json
from math import isinf

import pytest

from tests.qiec.golden.relation_corpus import CASES, GOLDEN, RELATIVE

_RECORDED = json.loads(GOLDEN.read_text())


def test_the_corpus_and_the_recording_name_the_same_cases():
    assert set(_RECORDED) == set(CASES)


@pytest.mark.parametrize("name", sorted(CASES))
def test_a_case_reproduces_its_recorded_result(name):
    actual = CASES[name]()
    expected = _RECORDED[name]
    assert len(actual) == len(expected)
    for value, recorded in zip(actual, expected, strict=True):
        if isinf(recorded):
            assert value == recorded
        else:
            assert value == pytest.approx(recorded, rel=RELATIVE, abs=1e-12)
