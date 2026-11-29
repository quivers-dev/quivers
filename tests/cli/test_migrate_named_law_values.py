"""Migration follows the resolved family identity and retains source trivia."""

import pytest

from quivers.cli.migrations import compose_migration
from quivers.cli.migrations._common import MigrationError
from quivers.dsl import parse
from quivers.dsl.qiec_lowering import QiecDiagnosticError, lower_qvr_to_qiec
from quivers.qiec import EvaluationError, Evaluator


def test_migrate_nested_law_values_preserves_crlf_comments_and_ordinary_calls():
    source = b"""\
define Normal(x : Real) : Real !{} =
    return x + 1.0
define caller() : Real !{} =
    Normal(0.25)
define law() : Sampleable[Tensor[Real]([2])] !{} =
    return Independent(#{ keep }# Normal([0.0, 0.3], 0.8), 1)
""".replace(b"\n", b"\r\n")
    replacement = (
        b"Independent(#{ keep }# base=Normal(loc=[0.0, 0.3], scale=0.8), "
        b"reinterpreted_batch_ndims=1)"
    )
    expected = source.replace(
        b"Independent(#{ keep }# Normal([0.0, 0.3], 0.8), 1)", replacement
    )
    migrate = compose_migration("v0.71.0", "HEAD")
    assert migrate(source) == expected
    assert migrate(expected) == expected
    assert lower_qvr_to_qiec(parse(expected)).computations[1].body.name == "Normal"
    with pytest.raises(QiecDiagnosticError, match="schema of named arguments"):
        lower_qvr_to_qiec(parse(source))


def test_migrate_a_mixed_file_keeps_the_first_partial_error():
    source = b"""\
define named() : Sampleable[Real] !{} =
    return Normal(loc=0.0, scale=1.0)
define partial() : Sampleable[Real] !{} =
    return Normal(log(-1.0), sqrt(-2.0))
"""
    migrate = compose_migration("v0.71.0", "HEAD")
    expected = source.replace(
        b"Normal(log(-1.0), sqrt(-2.0))", b"Normal(loc=log(-1.0), scale=sqrt(-2.0))"
    )
    assert migrate(source) == expected
    module = lower_qvr_to_qiec(parse(expected))
    with pytest.raises(EvaluationError, match="primitive 'log' failed"):
        Evaluator().evaluate(module.computations[1].body)


def test_migrate_an_unresolved_custom_family_reports_the_source_position():
    source = b"""\
define law() : Sampleable[Real] !{} =
    return UserNormal(0.0, 1.0)
"""
    migrate = compose_migration("v0.71.0", "HEAD")
    with pytest.raises(MigrationError, match=r"2:11: .*unknown builtin 'UserNormal'"):
        migrate(source)
