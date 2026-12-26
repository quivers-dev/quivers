"""A draw whose length the codomain gave keeps it across the hop.

A single number given to a vector family with no axis draws a vector as long
as the program's codomain, so moving the codomain would change the model with
no refusal. The hop states the length at the draw, and its engine compares
every draw the compiler reports before and after each round of rewrites.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.cli.migrations import v0_97_0_to_v0_98_0 as hop
from quivers.cli.migrations import v0_98_0_to_v0_99_0 as current
from quivers.cli.migrations._common import MigrationError
from quivers.cli.migrations._features import Feature, migrate_with, replace_span
from quivers.cli.migrations._unit import MigrationUnit, single_file_context
from quivers.dsl.program_elaboration import DRAW_OBSERVER, ReportedDraw
from quivers.dsl import lower_qvr_to_qiec, parse
from quivers.qiec.types import render_static

HEAD = (
    b"object Cat : FinSet 3\nobject Two : FinSet 2\n"
    b"object Point : Real 3\nobject Wide : Real 5\n\n"
)
SPREAD = b"    let pc <- sample Dirichlet(concentration=1.0)\n"


def _events(source: bytes) -> dict[tuple[str, str], tuple[str, ...]]:
    """Each draw's axes in a source the compiler accepts.

    Parameters
    ----------
    source : bytes
        The source.

    Returns
    -------
    dict[tuple[str, str], tuple[str, ...]]
        The axes by program and site.
    """
    checked = single_file_context(current.migrate(source)).unit.checked("<source>")
    assert checked.failure is None, checked.failure
    return {(draw.program, draw.site): draw.extents for draw in checked.draws}


@pytest.mark.parametrize(
    ("header", "steps", "written"),
    [
        (
            b"Cat -> Point",
            SPREAD + b"    let s = sum(pc * pc)\n    return s\n",
            b"sample Dirichlet(concentration=1.0) [over=Point]",
        ),
        (
            b"Cat -> Cat",
            SPREAD + b"    return pc\n",
            b"sample Dirichlet(concentration=1.0) [over=Cat]",
        ),
        (
            b"Cat -> Real 3",
            SPREAD + b"    return pc\n",
            b"sample Dirichlet(concentration=[1.0, 1.0, 1.0])",
        ),
        (
            b"Cat -> Cat * Two",
            SPREAD + b"    let s = sum(pc)\n    return (s, s)\n",
            b"sample Dirichlet(concentration=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0])",
        ),
    ],
    ids=["a-moved-codomain", "a-finite-codomain", "a-written-space", "a-product"],
)
def test_the_length_is_written_where_the_codomain_gave_it(
    header: bytes, steps: bytes, written: bytes
) -> None:
    source = HEAD + b"program p : " + header + b"\n" + steps
    migrated = hop.migrate(source)
    assert written in migrated
    length = "6" if b"*" in header else "3"
    assert _events(migrated)["p", "pc"] == (length,)
    assert hop.migrate(migrated) == migrated


def test_an_integral_literal_pins_the_same_length() -> None:
    source = (
        HEAD
        + b"program p : Cat -> Cat\n"
        + SPREAD.replace(b"1.0", b"1")
        + b"    return pc\n"
    )
    migrated = hop.migrate(source)
    assert b"sample Dirichlet(concentration=1) [over=Cat]" in migrated
    assert _events(migrated)["p", "pc"] == ("3",)
    assert hop.migrate(migrated) == migrated


def test_a_replicated_draw_keeps_its_other_axis() -> None:
    source = HEAD + (
        b"program p : Cat -> Point\n"
        b"    let pc <- sample Dirichlet(concentration=1.0) [iid_over=Two]\n"
        b"    return pc\n"
    )
    migrated = hop.migrate(source)
    assert b"[over=Point, iid_over=Two]" in migrated
    assert _events(migrated)["p", "pc"] == ("2", "3")


@pytest.mark.parametrize(
    "draw",
    [
        b"Dirichlet(concentration=1.0) [over=Cat]",
        b"Dirichlet(concentration=[1.0, 2.0, 3.0])",
        b"Exponential(rate=1.0) [over=Cat]",
    ],
)
def test_a_draw_that_states_its_length_keeps_its_source(draw: bytes) -> None:
    source = HEAD + (
        b"program p : Cat -> Point\n    let pc <- sample " + draw + b"\n    return pc\n"
    )
    assert hop.migrate(source) == source


CALLER = b"""program sub(a : Real) : Cat -> Point
    let pc <- sample Dirichlet(concentration=1.0)
    return pc

program p : Cat -> LENGTH
    let q <- program sub(1.0)
    let r <- sample Normal(loc=0.0, scale=1.0) [over=LENGTH]
    return r
"""


def test_a_program_drawn_in_place_is_pinned_only_at_one_length() -> None:
    """The caller's codomain sizes the draw, so two lengths have no spelling."""
    same = hop.migrate(HEAD + CALLER.replace(b"LENGTH", b"Point"))
    assert _events(same) == {
        ("sub", "pc"): ("3",),
        ("p", "q"): ("3",),
        ("p", "r"): ("3",),
    }
    with pytest.raises(MigrationError, match="line 7, column 5: .*read at 3 and 5"):
        hop.migrate(HEAD + CALLER.replace(b"LENGTH", b"Wide"))


def _resizing(redraws: str) -> Feature:
    """A feature that writes the first program's codomain as another object.

    Parameters
    ----------
    redraws : str
        The reason the feature states for changing a draw, or nothing.

    Returns
    -------
    Feature
        The feature.
    """

    def moved(view, context):
        for vertex in view.schema.vertices:
            if view.kind(vertex.id) == "program_decl":
                codomain = view.field(vertex.id, "codomain")
                if view.text(codomain) in ("Point", "Cat"):
                    return [replace_span(view, codomain, "Wide")]
        return []

    return Feature(
        name="moved_codomain",
        unit_collectors=(moved,),
        site_bound=lambda view: 1,
        redraws=redraws,
    )


def _moved(source: bytes, redraws: str = "") -> bytes:
    """A source migrated by a feature that moves a codomain.

    Parameters
    ----------
    source : bytes
        The source.
    redraws : str
        The reason the feature states for changing a draw, or nothing.

    Returns
    -------
    bytes
        The rewritten source.
    """
    return migrate_with(
        (_resizing(redraws),),
        source,
        source_revision=hop.SOURCE_REVISION,
        target_revision=hop.TARGET_REVISION,
    )


def test_the_engine_refuses_a_rewrite_that_changes_a_draw() -> None:
    """Any feature is held to the draws, by the compiler's own report."""
    source = HEAD + b"program p : Cat -> Point\n" + SPREAD + b"    return pc\n"
    with pytest.raises(MigrationError) as caught:
        _moved(source)
    message = str(caught.value)
    assert "line 7, column 5: the rewrite by moved_codomain" in message
    assert "of Real with plate [] and event [3]" in message
    assert "of Real with plate [] and event [5]" in message
    assert b"-> Wide" in _moved(source, "the codomain is the draw's size")


def test_an_open_length_the_new_codomain_would_fix_is_refused() -> None:
    """An input's length has no name to write, so the hop leaves the choice."""
    source = HEAD + (
        b"program p : Cat -> Cat\n"
        b"    let pc <- sample Dirichlet(concentration=alpha)\n    return pc\n"
    )
    with pytest.raises(MigrationError) as caught:
        _moved(source)
    message = str(caught.value)
    assert "line 7, column 5: " in message
    assert "event [alpha_extent]" in message and "event [5]" in message
    assert "return a value that does not fix it" in message


def test_the_engine_takes_a_rewrite_that_keeps_the_draws() -> None:
    source = HEAD + (
        b"program p(x : Real[Fin Two]) : Cat -> Point\n"
        b"    let z <- sample Normal(loc=0.0, scale=1.0)\n    return x\n"
    )
    assert b"-> Wide" in _moved(source)


def test_a_draw_of_a_program_another_file_declares_is_compared(tmp_path: Path) -> None:
    """A caller's draw changes when the drawn program's file is rewritten."""
    (tmp_path / "parts.qvr").write_bytes(
        b"object Cat : FinSet 3\nobject Point : Real 3\n\n"
        b"export program sub(a : Real) : Cat -> Point\n" + SPREAD + b"    return pc\n"
    )
    (tmp_path / "main.qvr").write_bytes(
        b"import parts as Parts\n\nobject Cat : FinSet 3\nobject Wide : Real 5\n\n"
        b"program p : Cat -> Wide\n    let q <- program Parts.sub(1.0)\n"
        b"    let r <- sample Normal(loc=0.0, scale=1.0) [over=Wide]\n    return r\n"
    )
    paths = [str(tmp_path / name) for name in ("parts.qvr", "main.qvr")]
    unit = MigrationUnit.of((path, Path(path).read_bytes()) for path in paths)
    with pytest.raises(MigrationError, match="draw 'q' of program"):
        hop.migrate_unit(unit)


def test_a_program_reports_each_site_at_its_final_type() -> None:
    """An extent the codomain fixes is open in the first report, not the last."""
    seen: list[ReportedDraw] = []
    token = DRAW_OBSERVER.set(seen.append)
    try:
        lower_qvr_to_qiec(
            parse(
                HEAD + b"program p : Cat -> Point\n"
                b"    let x <- sample Dirichlet(concentration=alpha)\n    return x\n"
            )
        )
    finally:
        DRAW_OBSERVER.reset(token)
    reports = [
        (
            tuple(render_static(extent) for extent in draw.extents),
            draw.event_rank,
            draw.codomain_length,
        )
        for draw in seen
    ]
    assert reports[0] == (("alpha_extent",), 1, None)
    assert reports[-1] == (("3",), 1, None)
