"""The standard library reference matches the modules it documents.

``tools/stdlib_reference.py`` renders one page per ``std`` module from the
module's interface (``qvr doc``); the documentation tests compile each page
as a literate module and run its examples. These tests pin that the
committed pages are the current rendering, and name the exported
declarations that no example shows, each with the reason it has none.
"""

from __future__ import annotations

import pytest

from quivers.cli._targets import interpret_target, parse_target
from tools.stdlib_reference import (
    PAGES,
    ROOT,
    expected_pages,
    module_paths,
    stale_pages,
    unexemplified,
)

_SIGNATURE = (
    "a deduction signature is exercised by the grammars of {spec}, which an "
    "example step cannot declare"
)
_META = (
    "a meta computation runs in the meta phase of a deriving deduction, "
    "which the grammars of {spec} exercise"
)
_INSTANCE = (
    "a semiring instance is used by naming it in a deduction header, which an "
    "example step cannot declare; its laws are checked when the module compiles"
)
_THEORY = (
    "a theory is used through the instances checked against it and the "
    "deductions that range over it, which an example step cannot declare"
)


def _reasons(reason: str, spec: str, *names: str) -> dict[str, str]:
    return {name: reason.format(spec=spec) for name in names}


_CHART = "tests/stdlib/specs/chart.qvr"
_CCG = "tests/stdlib/specs/ccg.qvr"
_LAMBEK = "tests/stdlib/specs/lambek.qvr"
_SEMANTICS = "tests/stdlib/specs/semantics.qvr"

WITHOUT_EXAMPLES: dict[str, dict[str, str]] = {
    "std.grammar": _reasons(_SIGNATURE, _CHART, "Chart"),
    "std.grammar.ccg": _reasons(
        _SIGNATURE,
        _CCG,
        "Application",
        "Categorial",
        "Composition",
        "CrossedComposition",
        "HarmonicComposition",
        "Reified",
    )
    | _reasons(_META, _CCG, "atom", "atoms")
    | {
        "Dir": "an index of slash directions, read only by the rule schemata "
        "of the signatures",
    },
    "std.grammar.ccg.semantics": _reasons(
        _SIGNATURE,
        _SEMANTICS,
        "Application",
        "Binding",
        "Composition",
        "CrossedComposition",
        "HarmonicComposition",
        "Reified",
        "ReifiedBinding",
        "Semantic",
    )
    | _reasons(_META, _SEMANTICS, "atom", "atoms"),
    "std.grammar.lambek": _reasons(
        _SIGNATURE, _LAMBEK, "Associative", "Lambek", "Product"
    )
    | _reasons(_META, _LAMBEK, "product_clause"),
    "std.layers": _reasons(
        "a checked alignment requires a pinned Layers file. {spec} runs it in a locked experiment",
        "tests/experiments/test_layers_token_alignment.py",
        "AlignmentProblem",
        "TokenAlignment",
        "TokenSpace",
        "alignment_source",
        "alignment_target",
        "alignment_uri",
        "region_matches",
        "token_alignment",
        "token_matches",
    ),
    "std.learning": {
        "TrainingPlan": "the checked carrier is used by the locked learning experiments in "
        "demos/noisy-parser/noisy_parser.qvr",
    },
    "std.semiring": _reasons(
        _INSTANCE,
        "",
        "Boolean",
        "Counting",
        "Godel",
        "LogProb",
        "Tropical",
        "Viterbi",
    )
    | _reasons(
        _THEORY, "", "Carrier", "ClosedSemiring", "OmegaContinuousSemiring", "Semiring"
    ),
    "std.strings": _reasons(
        "a test term cannot read a record; {spec} runs the relation queries at "
        "these limits",
        "tests/dsl/test_text_relation_members.py",
        "Limits",
        "limits",
    ),
    "std.resampling": _reasons(
        "test terms cannot project a record's fields, so a group's elements are "
        "read in computations; {spec} checks each group's size, elements, and "
        "draws, and that its elements are the whole group",
        "tests/experiments/test_resampling.py",
        "Group",
        "block_permutations",
        "cyclic_shifts",
        "permutations",
        "sign_flips",
    ),
    "std.weights": {
        "weigh": "a handler is installed by a computation's `handle`, which an "
        "example step cannot write; tests/stdlib/test_std_weights.py checks its "
        "answers",
    },
    "std.syntax.lambda": {
        "LambdaNotation": "a notation changes how terms print, which the "
        "example 'printing through the notation' of Lambda shows",
    },
    "std.syntax.typed_lambda": _reasons(
        "test terms cannot ascribe or match indexed values; {spec} checks the "
        "typed declarations and aliases in computation bodies",
        "tests/stdlib/test_typed_lambda.py",
        "Ty",
        "Bound",
        "Term",
        "V0",
        "V1",
        "V2",
    )
    | _reasons(
        "a declaration splice is checked by {spec}",
        "docs/reference/qvr/object-languages.md",
        "declare_terms",
        "define_named",
    ),
    "std.syntax.typed_lambda.derive": {
        "declare_terms": "the declaration splice builds families over the caller's index; "
        "docs/reference/qvr/object-languages.md and the reindexed CCG example check it",
    },
    "std.syntax.typed_lambda.named": {
        "define_named": "a declaration splice runs at check time; "
        "docs/reference/qvr/object-languages.md and the reindexed CCG example check it",
    },
    "std.syntax.types": {
        "Ty": "a judgment is run from the host (Program.judgments), which "
        "tests/stdlib/test_typing_judgment.py checks against algorithm W",
    },
}
"""Exported names with no example, by module, each with its reason."""


def test_the_reference_pages_are_current() -> None:
    stale = stale_pages(expected_pages())
    assert not stale, "stale pages (run tools/stdlib_reference.py): " + ", ".join(
        str(path.relative_to(ROOT)) for path in stale
    )


def test_every_module_has_a_page() -> None:
    pages = {path.relative_to(PAGES).as_posix() for path in PAGES.rglob("*.qvr.md")}
    assert len(pages) == len(module_paths())


@pytest.mark.parametrize("module", module_paths())
def test_every_export_has_an_example_or_a_stated_reason(module: str) -> None:
    interface = interpret_target(parse_target(module), None).root_interface
    missing = set(unexemplified(interface))
    reasons = WITHOUT_EXAMPLES.get(module, {})
    assert missing == set(reasons), (
        f"{module}: without an example: {sorted(missing - set(reasons))}; "
        f"listed but exemplified: {sorted(set(reasons) - missing)}"
    )
