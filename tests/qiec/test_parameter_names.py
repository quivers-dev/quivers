"""Learned parameters are named by their owner, which content identity reads as a name.

A deduction's learnable rules and lexical entries read their weights through
``Param.get`` by a `ParameterName`: the deduction followed by the
production's member path. Renaming the deduction renames the owner, which
content identity treats as a name, so every hash is unchanged; the member
path is a name as well, so renaming a rule keeps the hashes while changing
what the rule derives does not. A run reads the spelled name,
``G.rule.np_a:``.
"""

from __future__ import annotations

from collections.abc import Iterator

import didactic.api as dx

from quivers.dsl import parse
from quivers.dsl.compiler import Compiler
from quivers.qiec import ParameterName
from quivers.qiec import QiecModule
from quivers.qiec.content_hash import ModuleHashes, module_hashes

SOURCE = """
object Term : FinSet 4
deduction G : Term -> Term [semiring=LogProb, start=NP, depth=4]
    atoms NP, A, span, a
    rule np_a : span(I, K, A), span(K, J, A) |- span(I, J, NP) #[learnable]
    rule np_r : span(I, K, NP), span(K, J, A) |- span(I, J, NP) #[learnable]
    lexicon
        "a" : A = a
"""

RENAMED_OWNER = SOURCE.replace("deduction G ", "deduction Grammar ")
RENAMED_RULE = SOURCE.replace("rule np_a ", "rule np_b ")


def _checked(source: str) -> QiecModule:
    module = Compiler(parse(source)).qiec_module
    assert module is not None
    return module


def _hashes(source: str) -> ModuleHashes:
    return module_hashes(_checked(source))


def _names(node: dx.Model) -> Iterator[ParameterName]:
    """Every parameter name below a core node."""
    stack: list[dx.Model | tuple[dx.Model, ...]] = [node]
    while stack:
        current = stack.pop()
        if isinstance(current, ParameterName):
            yield current
        if isinstance(current, dx.Model):
            stack.extend(
                getattr(current, name) for name in type(current).__field_specs__
            )
        elif isinstance(current, tuple | list):
            stack.extend(current)


def test_renaming_the_owner_keeps_every_computation_hash() -> None:
    original = _hashes(SOURCE).hashes("computation")
    renamed = _hashes(RENAMED_OWNER).hashes("computation")
    assert len(original) == len(renamed) > 0
    assert sorted(original.values()) == sorted(renamed.values())


def test_a_name_written_as_a_string_is_data() -> None:
    reader = """
instance params : Param

define weight() : Real !{params} =
    perform params.get[Real]("G.lex.0")
"""
    original = _hashes(reader).hashes("computation")
    renamed = _hashes(reader.replace('"G.lex.0"', '"Grammar.lex.0"')).hashes(
        "computation"
    )
    assert sorted(original.values()) != sorted(renamed.values())


def test_renaming_a_rule_keeps_the_hashes_and_changing_one_does_not() -> None:
    original = _hashes(SOURCE).hashes("computation")
    renamed = _hashes(RENAMED_RULE).hashes("computation")
    assert sorted(original.values()) == sorted(renamed.values())
    changed = _hashes(
        SOURCE.replace(
            "span(K, J, A) |- span(I, J, NP) #[learnable]\n    rule np_r",
            "span(K, J, NP) |- span(I, J, NP) #[learnable]\n    rule np_r",
        )
    ).hashes("computation")
    assert sorted(original.values()) != sorted(changed.values())


def test_a_run_reads_the_spelled_name() -> None:
    module = _checked(SOURCE)
    names = {
        name.spelled()
        for computation in module.computations
        for name in _names(computation.body)
    }
    assert names == {"G.rule.np_a:", "G.rule.np_r:"}
    owners = {
        name.owner
        for computation in module.computations
        for name in _names(computation.body)
    }
    assert owners == {"G"}
