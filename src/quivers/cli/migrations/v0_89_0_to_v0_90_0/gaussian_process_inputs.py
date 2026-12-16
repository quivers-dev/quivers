"""Gaussian processes read their input locations as an argument.

The release adds no grammar rule. ``GP`` takes three parameters,
``length_scale``, ``amplitude`` and ``inputs``, and its law at the
``inputs``, one row of features per location of the draw's event axis, is
the zero-mean normal with the squared-exponential covariance. A draw
``sample GP(length_scale=l, amplitude=a, inputs=x) [over=K]`` parses at
both revisions as a family application. At v0.89.0 the reference machine
took ``GP`` as ``(mean, kernel)`` and the surface check as
``(length_scale, amplitude)``, so every inline ``GP`` draw was refused when
the module was checked. A first-class ``GP(mean=m, kernel=k)`` value did
check at v0.89.0 and constructed a normal with that mean and covariance.
The hop respells the value as
``MultivariateNormal(loc=m, covariance_matrix=k)``. The operands and their
evaluation order keep their original spans.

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
    RewriteExample,
    refusal,
    replace_span,
)
from quivers.dsl.parser._registry import ParseTree
from quivers.dsl.parser.scopes import analyze_names


_GP = "GP"
_NORMAL = "MultivariateNormal"
_LABELS = {"mean": "loc", "kernel": "covariance_matrix"}


def _materialized_calls(view: SchemaView) -> Iterator[tuple[str, tuple[str, ...]]]:
    """Find bare GP value calls that pass the released materialized arguments.

    Parameters
    ----------
    view : SchemaView
        The source and its parsed value applications.

    Yields
    ------
    tuple of (str, tuple of str)
        The callee and its two argument names, in document order.
    """
    for vertex in view.schema.vertices:
        if vertex.kind != "let_call":
            continue
        callee = view.field(vertex.id, "func")
        if callee is None or view.text(callee) != _GP:
            continue
        arguments = view.fields(vertex.id, "args")
        labels = tuple(
            label
            for argument in arguments
            if view.kind(argument) == "let_named_argument"
            and (label := view.field(argument, "name")) is not None
        )
        if (
            len(arguments) == len(labels) == 2
            and {view.text(label) for label in labels} == _LABELS.keys()
        ):
            yield callee, labels


def _materialized_gp_values(view: SchemaView) -> Iterator[Edit]:
    """Preserve the Gaussian law of a released GP value application.

    Parameters
    ----------
    view : SchemaView
        The released source and its name scopes.

    Yields
    ------
    Edit
        Replacements for the callee and its old schema's two names.

    Raises
    ------
    MigrationError
        If an open leaves the old identity uncertain or the new family
        name would resolve to a source declaration.
    """
    if b"GP" not in view.source:
        return
    calls_by_offset = {
        view.span(callee)[0]: (callee, labels)
        for callee, labels in _materialized_calls(view)
    }
    if not calls_by_offset:
        return
    names = analyze_names(ParseTree(view.schema, view.source))
    declarations: dict[str, set[str]] = {}
    for declaration in (*names.declarations, *names.nested_declarations):
        if declaration.kind in {"distribution", "constructor", "pattern"}:
            declarations.setdefault(declaration.region, set()).add(declaration.name)
    parents = {region.vid: region.parent for region in names.regions}
    opens = (*names.opens, *names.nested_opens)
    imports = tuple(item for item in names.imports if not item.meta)
    imported = {
        name.name
        for item in imports
        for name in item.items or ()
        if all(hidden.name != name.name for hidden in item.hidden)
    }
    unresolved_import = any(
        item.items is None
        and item.hidden
        and {_GP, _NORMAL} - {name.name for name in item.hidden}
        for item in imports
    )
    for use in (*names.occurrences, *names.nested):
        if (use.parent_kind, use.field) != ("let_call", "func"):
            continue
        call = calls_by_offset.get(use.start)
        if call is None:
            continue
        callee, labels = call
        scopes = {""}
        region = use.region
        while region:
            scopes.add(region)
            region = parents[region]
        visible = imported.union(*(declarations.get(scope, set()) for scope in scopes))
        unresolved_open = False
        for opened in opens:
            if opened.region not in scopes:
                continue
            hidden = {item.name for item in opened.hidden}
            if opened.items is None:
                unresolved_open |= bool({_GP, _NORMAL} - hidden)
            else:
                visible.update(
                    item.name for item in opened.items if item.name not in hidden
                )
        if _GP in visible:
            continue
        if unresolved_import or unresolved_open:
            raise refusal(
                view,
                use.start,
                "an import or open may bind the materialized GP or its replacement",
                "a qualified package GP or an explicit list of imported and opened names",
            )
        if _NORMAL in visible:
            raise refusal(
                view,
                use.start,
                "the materialized GP replacement would resolve to a source name",
                "a distinct name for the source `MultivariateNormal` before migrating",
            )
        yield replace_span(view, callee, _NORMAL)
        for label in labels:
            yield replace_span(view, label, _LABELS[view.text(label)])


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

_MATERIALIZED = b"""define law() : Sampleable[Real[Fin 2]] !{} =
    return GP(#{ covariance }# kernel=[[1.0, 0.2], [0.2, 2.0]], mean=[0.1, -0.4])
export law
""".replace(b"\n", b"\r\n")


FEATURE = Feature(
    name="gaussian_process_inputs",
    file_collectors=(_gaussian_process_grids, _materialized_gp_values),
    rewrites=(
        RewriteExample(
            name="materialized-first-class-law",
            source=_MATERIALIZED,
            expected=_MATERIALIZED.replace(
                b"GP(#{ covariance }# kernel=",
                b"MultivariateNormal(#{ covariance }# covariance_matrix=",
            ).replace(b", mean=", b", loc="),
        ),
    ),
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
