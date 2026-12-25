"""A Turing model never rebinds the data it is given.

The observed sites of a Turing `@model` are its arguments, and each
`~` on an argument scores the argument's value. A statement that
assigns the argument a new array, such as an uninitialized
`Array{Float64, N}(undef, ...)`, makes Turing score that array instead
of the data: whatever the memory holds, which on one machine is a value
near zero and on another a NaN. The check reads the rendered source of
every fixture the Turing target renders and requires that no statement
assigns to a model argument; a fixture it refuses is pinned to its refusal.
"""

from __future__ import annotations

import json
import pathlib
import re

import pytest

from quivers.dsl.modules import interpret_source
from quivers.transpile import UnsupportedConstruct, transpile

_FIXTURES = pathlib.Path(__file__).parent / "fixtures"

_SIGNATURE = re.compile(r"@model\s+function\s+\w+\s*\(([^)]*)\)")


def _model(source: str) -> tuple[tuple[str, ...], str]:
    """The arguments and body of the rendered `@model` function.

    Parameters
    ----------
    source : str
        The rendered Turing source.

    Returns
    -------
    tuple[tuple[str, ...], str]
        The names, without defaults or types, and the source following the
        header. The renderer emits its helper functions before the model.
    """
    match = _SIGNATURE.search(source)
    assert match is not None, "the rendered source declares no @model function"
    names = []
    for part in match.group(1).split(","):
        name = part.split("=")[0].split("::")[0].strip()
        if name:
            names.append(name)
    return tuple(names), source[match.end() :]


def _rendered(fixture: pathlib.Path) -> str:
    """A fixture's Turing source.

    Parameters
    ----------
    fixture : pathlib.Path
        The QVR fixture.

    Returns
    -------
    str
        The source.

    Raises
    ------
    UnsupportedConstruct
        If the target refuses the fixture.
    """
    module = interpret_source(
        fixture.read_text(), label=str(fixture), roots=(fixture.parent,)
    ).module
    return transpile(module, target="turing").decode()


_CASES = {
    str(path.relative_to(_FIXTURES)): path for path in sorted(_FIXTURES.rglob("*.qvr"))
}

_REFUSED: dict[str, list[str]] = json.loads(
    (pathlib.Path(__file__).parent / "turing_refusals.json").read_text()
)
"""The kinds the Turing target refuses a fixture under, by its path."""


@pytest.mark.parametrize("fixture", sorted(_CASES.keys() - _REFUSED.keys()))
def test_no_statement_rebinds_a_model_argument(fixture: str) -> None:
    """Every fixture without a pinned refusal renders and keeps its arguments.

    Parameters
    ----------
    fixture : str
        The fixture's path below the fixtures.
    """
    arguments, body = _model(_rendered(_CASES[fixture]))
    for name in arguments:
        rebinding = re.compile(rf"^\s*{re.escape(name)}\s*=(?!=)", re.MULTILINE)
        found = rebinding.search(body)
        assert found is None, (
            f"the model rebinds its argument {name!r}: {found.group(0).strip()!r}"
        )


@pytest.mark.parametrize("fixture", sorted(_REFUSED))
def test_a_fixture_turing_does_not_render_is_refused_for_its_own_reason(
    fixture: str,
) -> None:
    """A fixture the target refuses is refused under the kinds pinned for it.

    Parameters
    ----------
    fixture : str
        The fixture's path below the fixtures.
    """
    with pytest.raises(UnsupportedConstruct) as refused:
        _rendered(_CASES[fixture])
    assert refused.value.kinds == _REFUSED[fixture]


def test_the_matrix_normal_observation_is_scored_as_given() -> None:
    """The observed matrix site that a row loop scores stays the argument."""
    for axis in ("row", "col"):
        source = _rendered(
            _FIXTURES / "steps" / f"observe_matrix_normal_{axis}_factor.qvr"
        )
        arguments, _ = _model(source)
        assert arguments == ("v",)
        assert "v[m_Row,:,:] ~ MatrixNormal(" in source
        assert "undef" not in source
