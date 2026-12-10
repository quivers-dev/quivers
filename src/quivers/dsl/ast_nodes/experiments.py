"""AST nodes of ``experiment`` declarations.

An experiment binds a program to its data, the values it holds fixed, its
inference configuration, its seed, and its sweeps. It is a module item but
not part of the module's code: like a test, it rides beside the module's
statements (`Module.experiments`), so the compiler and the content hashes
of the code never see it.

Values written in an experiment (a fixed value, an option, a sweep point)
are literals: numbers, strings, Booleans, and lists of them. Each is kept
as its canonical JSON text, which is what an experiment's hash reads.
"""

from __future__ import annotations

from typing import Literal

import didactic.api as dx

from quivers.dsl.ast_nodes.qiec import (
    QiecComputation,
    QiecHandlerApplication,
    QiecLocalBinding,
)


class ContentPin(dx.Model):
    """A content hash pinned to a file: ``@blake3:<hex>``.

    Parameters
    ----------
    algorithm
        The hash algorithm, such as ``"blake3"``.
    digest
        The hexadecimal digest, lowercase.
    """

    algorithm: str
    digest: str

    def render(self) -> str:
        """The pin as it is written in source.

        Returns
        -------
        str
            ``@<algorithm>:<digest>``.
        """
        return f"@{self.algorithm}:{self.digest}"


class ExperimentDataSource(dx.TaggedUnion, discriminator="kind"):
    """Where an experiment's data clause reads its value from.

    Two shapes: `ExperimentDataFile`, a file beside the module whose content
    hash the clause or ``qvr.experiments.lock`` pins, and
    `ExperimentDataDependency`, an entry of the package's ``[data]`` table,
    whose content hash ``qvr.lock`` pins.
    """


class ExperimentDataFile(ExperimentDataSource):
    """``"PATH" @blake3:...``: a file read beside the module.

    Parameters
    ----------
    path
        The file, relative to the module's directory.
    pin
        The pinned content hash, or None when the clause pins none.
    """

    path: str
    pin: ContentPin | None = None
    kind: Literal["file"] = "file"


class ExperimentDataDependency(ExperimentDataSource):
    """``dependency "NAME"``: an entry of the package's ``[data]`` table.

    Parameters
    ----------
    name
        The name the ``[data]`` table of the experiment's package gives the
        data.
    """

    name: str
    kind: Literal["dependency"] = "dependency"


class ExperimentData(dx.Model):
    """``data NAME <- SOURCE``: a parameter read from data.

    Parameters
    ----------
    name
        The program parameter (or site) the data's value is given to.
    source
        Where the value is read from: a file, or a package data dependency.
    line
        The 1-based source line.
    col
        The 0-based source column.
    """

    name: str
    source: ExperimentDataSource
    line: int = 0
    col: int = 0


class ExperimentUpstream(dx.Model):
    """``data NAME <- experiment OTHER [select=S]``: another experiment's result.

    Parameters
    ----------
    name
        The program parameter (or site, or experiment local) the result is
        given to.
    experiment
        The experiment of the same module whose result it is.
    select
        The projection of a fit, in its canonical spelling (``mean``,
        ``mean(SITE)``, ``draws(K)``, or ``draws(K, SITE)``), or None for
        the value of a run.
    line
        The 1-based source line.
    col
        The 0-based source column.
    """

    name: str
    experiment: str
    select: str | None = None
    line: int = 0
    col: int = 0


class ExperimentValue(dx.Model):
    """``fix NAME = VALUE`` or ``NAME = VALUE`` in an option list.

    Parameters
    ----------
    name
        The name the value is given to.
    value
        The literal value as canonical JSON text.
    line
        The 1-based source line.
    col
        The 0-based source column.
    """

    name: str
    value: str
    line: int = 0
    col: int = 0


class ExperimentInfer(dx.Model):
    """``infer METHOD(k = v, ...)``: the inference configuration.

    Parameters
    ----------
    method
        The inference method's name.
    options
        Its options, in source order.
    line
        The 1-based source line.
    col
        The 0-based source column.
    """

    method: str
    options: tuple[ExperimentValue, ...] = ()
    line: int = 0
    col: int = 0


class ExperimentSweep(dx.Model):
    """``sweep NAME in [v1, ..., vn]``: a finite index type of values.

    Parameters
    ----------
    name
        The name each point gives its value to.
    values
        The points, each as canonical JSON text, in source order.
    line
        The 1-based source line.
    col
        The 0-based source column.
    """

    name: str
    values: tuple[str, ...]
    line: int = 0
    col: int = 0


class ExperimentReference(dx.Model):
    """``reference "PATH" @blake3:...``: the stored reference results.

    Parameters
    ----------
    path
        The reference file, relative to the module's directory.
    pin
        Its pinned content hash, or None when the clause pins none.
    line
        The 1-based source line.
    col
        The 0-based source column.
    """

    path: str
    pin: ContentPin | None = None
    line: int = 0
    col: int = 0


class ExperimentLink(dx.Model):
    """``link P = M``: a hole of the program's package filled for this experiment.

    Parameters
    ----------
    hole
        The hole's module path.
    module
        The filling module's path.
    line
        The 1-based source line.
    col
        The 0-based source column.
    """

    hole: str
    module: str
    line: int = 0
    col: int = 0


class ExperimentHandler(dx.Model):
    """``handle I with H``: a handler installed around the entry.

    Parameters
    ----------
    instance
        The effect instance, resolved to its flat-program name.
    handler
        The handler application, its name resolved.
    line
        The 1-based source line.
    col
        The 0-based source column.
    """

    instance: str
    handler: QiecHandlerApplication
    line: int = 0
    col: int = 0


class ExperimentBinding(dx.Model):
    """An experiment local bound to a value or computation's result."""

    binder: QiecLocalBinding
    rhs: QiecComputation
    line: int
    col: int


class ExperimentDecl(dx.Model):
    """An ``experiment`` declaration.

    Parameters
    ----------
    name
        The experiment's name.
    program
        The entry it runs (a ``program`` or a ``define``), resolved to its
        flat-program name.
    program_line
        The line of the ``program`` clause.
    data
        Its data clauses that read files, in source order.
    upstreams
        Its data clauses that read other experiments' results, in source
        order.
    fixed
        Its ``fix`` clauses, in source order.
    infer
        Its inference configuration.
    seed
        Its seed.
    sweeps
        Its sweeps, in source order; the experiment is the family of runs
        indexed by their product.
    bindings
        Its let bindings, in source order.
    reference
        The stored reference results ``qvr experiment check`` compares
        against, or None.
    tolerances
        The pinned tolerances of that comparison.
    links
        The holes it fills.
    handlers
        The handlers it installs around the entry, outermost first.
    docs
        Its doc comment lines.
    line
        The 1-based source line.
    col
        The 0-based source column.
    """

    name: str
    program: str
    program_line: int
    infer: ExperimentInfer
    seed: int
    data: tuple[ExperimentData, ...] = ()
    upstreams: tuple[ExperimentUpstream, ...] = ()
    fixed: tuple[ExperimentValue, ...] = ()
    sweeps: tuple[ExperimentSweep, ...] = ()
    bindings: tuple[ExperimentBinding, ...] = ()
    reference: ExperimentReference | None = None
    tolerances: tuple[ExperimentValue, ...] = ()
    links: tuple[ExperimentLink, ...] = ()
    handlers: tuple[ExperimentHandler, ...] = ()
    docs: tuple[str, ...] = ()
    line: int = 0
    col: int = 0


__all__ = [
    "ContentPin",
    "ExperimentData",
    "ExperimentDataDependency",
    "ExperimentDataFile",
    "ExperimentDataSource",
    "ExperimentDecl",
    "ExperimentHandler",
    "ExperimentInfer",
    "ExperimentLink",
    "ExperimentBinding",
    "ExperimentReference",
    "ExperimentSweep",
    "ExperimentUpstream",
    "ExperimentValue",
]
