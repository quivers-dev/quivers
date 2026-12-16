"""Gaussian processes read their input locations as an argument.

The release adds no grammar rule. ``GP`` takes three parameters,
``length_scale``, ``amplitude`` and ``inputs``, and its law at the
``inputs``, one row of features per location of the draw's event axis, is
the zero-mean normal with the squared-exponential covariance. A draw
``sample GP(length_scale=l, amplitude=a, inputs=x) [over=K]`` parses at
both revisions as a family application. At v0.89.0 the reference machine
took ``GP`` as ``(mean, kernel)`` and the surface check as
``(length_scale, amplitude)``, so every inline ``GP`` draw was refused when
the module was checked: the release gives a meaning only to source that
did not check.

Hop kind: cutting. A ``~ GP`` morphism declaration whose domain is a
finite object is cut. At v0.89.0 such a morphism had two meanings: the
reference machine drew the process over the domain's elements at
locations read from an implicit datum named ``x``, while the compiled
runtime read the program's input as the locations. Neither can be
recovered from the declaration alone, and the release refuses the finite
domain: a ``~ GP`` morphism maps locations, one row of the domain's real
features each, to the process at them, with a learned length scale and
amplitude. The refusal names the inline draw that states the grid form's
locations as an argument. A ``~ GP`` morphism whose domain is not a finite
object of the file keeps its spelling, and its meaning is the compiled
runtime's at v0.89.0: the reference machine refused it.

The morphism options ``kernel`` and ``length_scale`` were refused by the
compiler at v0.89.0 and stay refused, so they need no rewrite.

Keywords: none; ``inputs`` is a parameter name, not a word of the grammar.
"""

from __future__ import annotations

from collections.abc import Iterator

from quivers.cli.migrations._common import SchemaView
from quivers.cli.migrations._features import (
    Cut,
    Edit,
    Feature,
    IdentityProbe,
    refusal,
)


def _finite_objects(view: SchemaView) -> frozenset[str]:
    """The objects a file declares as finite sets.

    Parameters
    ----------
    view : SchemaView
        The parse.

    Returns
    -------
    frozenset[str]
        The names of every ``object ... : FinSet ...`` declaration.
    """
    names: set[str] = set()
    for decl in view.top_level_decls():
        if view.kind(decl) != "object_decl":
            continue
        text = view.text(decl)
        head, _, body = text.partition(":")
        if body.split() and body.split()[0] == "FinSet":
            names.update(
                name.strip() for name in head.removeprefix("object").split(",")
            )
    return frozenset(names)


def _gaussian_process_grids(view: SchemaView) -> Iterator[Edit]:
    """Refuse each ``~ GP`` morphism declared over a finite domain.

    Parameters
    ----------
    view : SchemaView
        The parse.

    Yields
    ------
    Edit
        None; a finite-domain ``~ GP`` morphism is refused.

    Raises
    ------
    MigrationError
        At the first ``~ GP`` morphism whose domain is a finite object.
    """
    finite = _finite_objects(view)
    for decl in view.top_level_decls():
        if view.kind(decl) != "morphism_decl":
            continue
        init = view.field(decl, "init")
        domain = view.field(decl, "domain")
        if init is None or domain is None or view.text(init) != "GP":
            continue
        grid = view.text(domain)
        if grid not in finite:
            continue
        start, _ = view.span(decl)
        raise refusal(
            view,
            start,
            "a `~ GP` morphism maps locations, one row of its domain's real "
            f"features each, to the process at them; over the finite domain "
            f"{grid!r} it has no locations",
            f"the draw `sample GP(length_scale=1.0, amplitude=1.0, inputs=x) "
            f"[over={grid}]` with `x : Real[Fin {grid}]` an input of the program",
        )
    yield from ()


_GRID_SOURCE = b"""object Idx : FinSet 8
object Obs : Real 1
morphism gp_kernel : Idx -> Obs [role=kernel] ~ GP
program gp_fixture : Idx -> Obs
    let f <- sample gp_kernel
    return f
export gp_fixture
"""

FEATURE = Feature(
    name="gaussian_process_inputs",
    file_collectors=(_gaussian_process_grids,),
    probes=(
        IdentityProbe(
            name="inline-draw-at-named-inputs",
            source=b"""object K : FinSet 3

program model(x : Real[Fin K, Fin 2]) : K -> K
    let f <- sample GP(length_scale=0.7, amplitude=1.3, inputs=x) [over=K]
    return f
""",
        ),
        IdentityProbe(
            name="morphism-over-real-locations",
            source=b"""object Loc : Real 2
object Vals : Real 3
morphism gp : Loc -> Vals [role=kernel] ~ GP
""",
        ),
    ),
    cuts=(
        Cut(
            name="morphism-over-a-finite-grid",
            source=_GRID_SOURCE,
            line=3,
            column=1,
            replacement=(
                "the draw `sample GP(length_scale=1.0, amplitude=1.0, inputs=x) "
                "[over=Idx]` with `x : Real[Fin Idx]` an input of the program"
            ),
        ),
    ),
)


__all__: list[str] = []
