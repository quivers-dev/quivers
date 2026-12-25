"""Locating written tensor axes, and the types they denote at each instance."""

from __future__ import annotations

from pathlib import Path

from quivers.dsl.modules import interpret_source
from quivers.dsl.tensor_sites import tensor_sites
from quivers.qiec.types import axis_name

FIXTURES = Path(__file__).parents[1] / "fixtures" / "axes"


def _sites(path: Path, *, checking: bool) -> list[tuple[int, int, str, str, list[str]]]:
    flat = interpret_source(path.read_text(), label=path.name)
    return [
        (
            site.line,
            site.column,
            site.form,
            site.declaration,
            [axis_name(dimension) for dimension in site.dimensions],
        )
        for site in tensor_sites(
            flat, module_name="main", file_path=str(path), checking=checking
        )
    ]


def test_a_functor_body_site_is_reported_at_its_parameters_and_at_each_instance() -> (
    None
):
    sites = _sites(FIXTURES / "functor_axis_order" / "single.qvr", checking=True)
    assert (
        9,
        28,
        "type",
        "main.Reader:apply",
        ["main.Reader#S:Rows", "main.Reader#S:Cols"],
    ) in sites
    assert (9, 28, "type", "main.Reader(main.Small):apply", ["Fin 3", "Fin 2"]) in sites
    assert (1, 42, "type", "first_column", ["Fin d", "Fin k"]) in sites


def test_the_run_time_program_reports_only_the_instances() -> None:
    sites = _sites(FIXTURES / "functor_axis_order" / "single.qvr", checking=False)
    assert [site for site in sites if site[0] == 9] == [
        (9, 28, "type", "main.Reader(main.Small):apply", ["Fin 3", "Fin 2"])
    ]


def test_record_fields_and_every_instance_of_a_family_are_located() -> None:
    sites = _sites(FIXTURES / "functor_axis_order" / "attention.qvr", checking=True)
    assert (
        13,
        58,
        "type",
        "main.Attention:apply",
        ["main.Attention#S:Banks", "main.Attention#S:Width", "main.Attention#S:Key"],
    ) in sites
    assert (
        13,
        58,
        "type",
        "main.Attention(main.Small):apply",
        ["Fin 1", "Fin 3", "Fin 2"],
    ) in sites


def test_tabulations_report_their_binders_in_written_order() -> None:
    sites = _sites(FIXTURES / "rsa_worlds.qvr", checking=False)
    assert (9, 11, "tabulation", "meaning", ["Lexicon", "Utterance", "World"]) in sites
    assert (
        14,
        18,
        "tabulation",
        "speakers",
        ["Lexicon", "World", "Utterance"],
    ) in sites
    assert (11, 121, "type", "speakers", ["Lexicon", "World", "Utterance"]) in sites
    assert all(len(site[4]) >= 2 for site in sites)


def test_a_family_constructor_reads_the_family_parameters_and_its_own_binders(
    tmp_path: Path,
) -> None:
    path = tmp_path / "families.qvr"
    path.write_text(
        "index Geometry = Volume | Surface\n"
        "\n"
        "family Field[Source : Nat, Raw : Nat] : Type\n"
        "    constructor Field : Real[Fin Source, Fin Raw], Real[Fin Raw, Fin 2] -> Field[Source, Raw]\n"
        "\n"
        "family Support[n : Nat](g : Geometry) : Type\n"
        "    constructor Spatial[k : Geometry, m : Nat] : Real[Fin n, Fin m] -> Support[n](k)\n"
    )
    assert _sites(path, checking=False) == [
        (4, 24, "type", "Field", ["Fin Source", "Fin Raw"]),
        (4, 51, "type", "Field", ["Fin Raw", "Fin 2"]),
        (7, 49, "type", "Support", ["Fin n", "Fin m"]),
    ]
