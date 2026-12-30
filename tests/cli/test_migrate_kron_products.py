"""A kron of positional axes is reindexed to the axes v0.97.0 gave it."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from quivers.cli.migrations import v0_97_0_to_v0_98_0 as hop
from quivers.cli.migrations._common import MigrationError
from quivers.cli.migrations._features import IdentityProbe, migrate_unit_with
from quivers.cli.migrations._unit import MigrationUnit
from quivers.cli.migrations.v0_97_0_to_v0_98_0.kron_products import FEATURE
from quivers.dsl import loads
from tests.cli._chain_support import at_head

A = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float64)
B = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=torch.float64)
HEAD = """object Side : {left, right}
object Row : FinSet 1

define last(q : Real[Fin 4, Fin 6]) : Real !{} =
    return q[3, 5]

define square[n : Nat](x : Real[Fin n, Fin n]) : Real[Fin nat_mul(n, n), Fin nat_mul(n, n)] !{} =
    return kron(x, x)

define total[n : Nat](x : Real[Fin n, Fin n]) : Real !{} =
    let k = kron(x, x)
    return sum(sum(k))

"""
PAIRED = "define f(a : Real[Fin 2, Fin 2], b : Real[Fin 2, Fin 3]) : {type} !{{}} =\n    {body}\n"


def _migrated(source: str) -> str:
    """The source in the target release's language."""
    return hop.migrate(source.encode()).decode()


def _reindexed(call: str, row: int, column: int, axis: int = 0) -> str:
    return f"reindex_axis[Fin {row}](reindex_axis[Fin {column}]({call}), axis={axis})"


VALUES: dict[str, tuple[str, str, str, torch.Tensor]] = {
    "whole": (
        "Real[Fin 4, Fin 6]",
        "return kron(a, b)",
        f"return {_reindexed('kron(a, b)', 4, 6)}",
        torch.kron(A, B),
    ),
    "read-by-position": (
        "Real",
        "let k = kron(a, b)\n    return k[2, 5]",
        f"let k = {_reindexed('kron(a, b)', 4, 6)}\n    return k[2, 5]",
        torch.kron(A, B)[2, 5],
    ),
    "read-in-a-loop": (
        "Real[Fin 4]",
        "let k = kron(a, b)\n    return for i : Fin 4. k[i, 5]",
        f"let k = {_reindexed('kron(a, b)', 4, 6)}\n"
        "    return for i : Fin 4. k[int(i), 5]",
        torch.kron(A, B)[:, 5],
    ),
    "summed": (
        "Real[Fin 4]",
        "return sum(kron(a, b))",
        f"return sum({_reindexed('kron(a, b)', 4, 6)})",
        torch.kron(A, B).sum(-1),
    ),
    "passed": (
        "Real",
        "let r <- last(kron(a, b))\n    return r",
        f"let r <- last({_reindexed('kron(a, b)', 4, 6)})\n    return r",
        torch.kron(A, B)[3, 5],
    ),
    "in-a-local-function": (
        "Real",
        "let h = q -> kron(q, b)\n    let k = h(a)\n    return k[3, 5]",
        f"let h = q -> {_reindexed('kron(q, b)', 4, 6)}\n"
        "    let k = h(a)\n    return k[3, 5]",
        torch.kron(A, B)[3, 5],
    ),
    "in-a-tuple": (
        "Real",
        "let p = (kron(a, b), 1.0)\n    let k = p[0]\n    return k[3, 5]",
        f"let p = ({_reindexed('kron(a, b)', 4, 6)}, 1.0)\n"
        "    let k = p[0]\n    return k[3, 5]",
        torch.kron(A, B)[3, 5],
    ),
    "nested": (
        "Real[Fin 8, Fin 12]",
        "return kron(kron(a, a), b)",
        f"return {_reindexed('kron(' + _reindexed('kron(a, a)', 4, 4) + ', b)', 8, 12)}",
        torch.kron(torch.kron(A, A), B),
    ),
    "generic": (
        "Real[Fin 4, Fin 4]",
        "let r <- square[2](a)\n    return r",
        "let r <- square[2](a)\n    return r",
        torch.kron(A, A),
    ),
    "generic-at-two-sizes": (
        "Real",
        "let r <- total[2](a)\n    let s <- total[4](kron(a, a))\n    return r + s",
        f"let r <- total[2](a)\n    let s <- total[4]({_reindexed('kron(a, a)', 4, 4)})\n"
        "    return r + s",
        torch.kron(A, A).sum() + torch.kron(torch.kron(A, A), torch.kron(A, A)).sum(),
    ),
}
"""Each position a kron is read in: the type, the body, its migration, the value."""


@pytest.mark.parametrize(
    ("type_", "body", "after", "value"), VALUES.values(), ids=VALUES
)
def test_every_reading_keeps_its_released_value(
    type_: str, body: str, after: str, value: torch.Tensor
) -> None:
    source = HEAD + PAIRED.format(type=type_, body=body)
    migrated = _migrated(source)
    assert migrated.endswith(PAIRED.format(type=type_, body=after))
    found = loads(at_head(migrated)).run("f", A, B).value
    torch.testing.assert_close(
        torch.as_tensor(found, dtype=torch.float64), value, rtol=0, atol=1e-12
    )


def test_a_generic_call_is_reindexed_once_for_every_size() -> None:
    """The extents are written in the definition's own binder."""
    migrated = _migrated(HEAD + PAIRED.format(type="Real", body="return a[0, 0]"))
    wrapped = (
        "reindex_axis[Fin nat_mul(n, n)](reindex_axis[Fin nat_mul(n, n)]"
        "(kron(x, x)), axis=0)"
    )
    assert migrated.count(wrapped) == 2


def test_a_batched_call_reindexes_its_row_after_the_batch() -> None:
    source = (
        "define f(a : Real[Fin 2, Fin 2, Fin 2], b : Real[Fin 2, Fin 3]) : "
        "Real[Fin 2, Fin 4, Fin 6] !{} =\n    return kron(a, b)\n"
    )
    migrated = _migrated(source)
    assert migrated == source.replace(
        "kron(a, b)", _reindexed("kron(a, b)", 4, 6, axis=1)
    )
    batch = torch.stack([A, 2.0 * A])
    found = loads(at_head(migrated)).run("f", batch, B).value
    assert isinstance(found, torch.Tensor)
    expected = torch.stack([torch.kron(A, B), torch.kron(2.0 * A, B)])
    torch.testing.assert_close(found, expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    ("written", "call"),
    [
        ("kron(p, p)", "reindex_axis[Fin 4](kron(p, p))"),
        (
            "kron(transpose(p), transpose(p))",
            "reindex_axis[Fin 4](kron(transpose(p), transpose(p)), axis=0)",
        ),
    ],
    ids=["named-rows", "named-columns"],
)
def test_a_pair_of_named_axes_beside_a_positional_one_is_kept(
    written: str, call: str
) -> None:
    """Each of the nine pairs of hues holds one product, so the sum is nine of it."""
    body = (
        "let p = for i : Fin 2, s : Hue. a[i, 0]\n    let k = {call}\n"
        "    let r = for i : Fin 4. sum(k[i])\n    return r[3]"
    )
    hues = "object Hue : {red, green, blue}\n"
    migrated = _migrated(
        hues
        + PAIRED.format(
            type="Real",
            body=body.format(call=written),
        )
    )
    assert call in migrated
    expected = 9.0 * A[1, 0] * A[1, 0]
    assert loads(at_head(migrated)).run("f", A, B).value == float(expected)


def test_instances_pairing_different_axes_are_refused() -> None:
    """One instance's axis is a ``Fin`` and the other's an enumerated object.

    v0.97.0 returned ``100.0`` at ``A`` for ``[[1.0, 2.0], [3.0, 4.0]]``.
    """
    source = """object Side : {left, right}

signature Shape
    family Rows : Type

module Block(S : Shape)
    export define total(m : Real[S.Rows, S.Rows]) : Real !{} =
        let k = kron(m, m)
        return sum(sum(k))

module Small : Shape
    export family Rows : Type = Fin 2

module Named : Shape
    export family Rows : Type = Side

module A = Block(Small)

module B = Block(Named)
"""
    with pytest.raises(
        MigrationError,
        match=r"line 8, column 17: the instances of this kron pair different axes "
        r"\(Fin 4 by Fin 4; named by named\); write reindex_axis",
    ):
        _migrated(source)


def test_a_kron_of_the_program_is_not_the_builtin() -> None:
    source = (
        "define kron(a : Real[Fin 2, Fin 2], b : Real[Fin 2, Fin 3]) : Real !{} =\n"
        "    return a[0, 1] + b[0, 0]\n\n"
        + PAIRED.format(type="Real", body="let r <- kron(a, b)\n    return r")
    )
    migrated = _migrated(source)
    assert migrated == source
    assert loads(at_head(migrated)).run("f", A, B).value == 3.0


@pytest.mark.parametrize("probe", FEATURE.probes, ids=lambda probe: probe.name)
def test_named_pairs_migrate_unchanged(tmp_path: Path, probe: IdentityProbe) -> None:
    path = tmp_path / "paired.qvr"
    path.write_bytes(probe.source)
    result = migrate_unit_with(
        hop.FEATURES,
        MigrationUnit.of(((str(path), probe.source),)),
        source_revision="v0.97.0",
        target_revision="HEAD",
    )
    assert result.files[0].source == probe.source


def test_the_row_emits_reindex_axis() -> None:
    assert FEATURE.emits == ("reindex_axis",)
    assert FEATURE.semantic
