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

from quivers._values import SettledModel
from quivers.dsl.ast_nodes.qiec import (
    QiecComputation,
    QiecHandlerApplication,
    QiecLocalBinding,
    QiecValue,
)


class ContentPin(SettledModel):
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


class ExperimentDataSource(dx.TaggedUnion, SettledModel, discriminator="kind"):
    """Where an experiment's data clause reads its value from.

    Three shapes: `ExperimentDataFile`, a file beside the module whose
    content hash the clause or ``qvr.experiments.lock`` pins;
    `ExperimentDataDependency`, an entry of the package's ``[data]`` table,
    whose content hash ``qvr.lock`` pins; and `ExperimentDataExperiment`,
    the result of another experiment, identified by the hash of the point
    it reads rather than by a pin.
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


class ExperimentDataExperiment(ExperimentDataSource):
    """``experiment OTHER [select=S]``: another experiment's result.

    Parameters
    ----------
    experiment
        The experiment whose result it is: a name of the reader's module, or
        ``M.NAME`` for the experiment ``NAME`` of the module the reader
        imports as ``M``.
    select
        The projection of a fit, in its canonical spelling (``mean``,
        ``mean(SITE)``, ``draws(K)``, or ``draws(K, SITE)``), or None for
        the value of a run.
    """

    experiment: str
    select: str | None = None
    kind: Literal["experiment"] = "experiment"


class ExperimentData(SettledModel):
    """``data NAME <- SOURCE``: a parameter read from data.

    Parameters
    ----------
    name
        The program parameter (or site) the data's value is given to.
    source
        Where the value is read from: a file, a package data dependency, or
        another experiment's result.
    line
        The 1-based source line.
    col
        The 0-based source column.
    """

    name: str
    source: ExperimentDataSource
    line: int = 0
    col: int = 0


class ExperimentValue(SettledModel):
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


class ExperimentInfer(SettledModel):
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


class ExperimentSweep(SettledModel):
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


class ExperimentReference(SettledModel):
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


class ExperimentLink(SettledModel):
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


class ExperimentHandler(SettledModel):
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


class ExperimentBinding(SettledModel):
    """An experiment local bound to a value or computation's result."""

    binder: QiecLocalBinding
    rhs: QiecComputation
    line: int
    col: int


class ExperimentEvidence(SettledModel):
    """An ``evidence`` clause: the estimator of each fit's log evidence.

    Parameters
    ----------
    estimator
        The registered evidence estimator's name.
    options
        Its options, in source order.
    comparison
        The comparison block's entries, in source order: ``compare`` names
        the sweep whose arms are the compared models, ``units`` the sweep
        whose arms are the units of a random-effects comparison, and
        ``prior`` the prior model probabilities or Dirichlet counts.
    line
        The 1-based source line.
    col
        The 0-based source column.
    """

    estimator: str
    options: tuple[ExperimentValue, ...] = ()
    comparison: tuple[ExperimentValue, ...] = ()
    line: int = 0
    col: int = 0


class ExperimentNull(SettledModel):
    """A ``null`` clause: a statistic's resampling null over a group.

    Parameters
    ----------
    name
        The null's name in the record.
    options
        Its options (``draws``, ``seed``, ``chunk``), in source order.
    element
        The local the statistic reads the group element through.
    group
        The group, a value of the record type
        ``{size : Real, identity : E, element : Int -> E, random : Real[Fin m] -> E}``.
    statistic
        The statistic: a ``return`` of a value or a call, reading ``element``.
    line
        The 1-based source line.
    col
        The 0-based source column.
    """

    name: str
    element: str
    group: QiecValue
    statistic: QiecComputation
    options: tuple[ExperimentValue, ...] = ()
    line: int = 0
    col: int = 0


class ExperimentDecl(SettledModel):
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
        Its data clauses, in source order: those that read content (a file
        or a package data dependency) and those that read another
        experiment's result.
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
    evidence
        Its ``evidence`` clauses, in source order.
    nulls
        Its ``null`` clauses, in source order.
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
    fixed: tuple[ExperimentValue, ...] = ()
    sweeps: tuple[ExperimentSweep, ...] = ()
    bindings: tuple[ExperimentBinding, ...] = ()
    reference: ExperimentReference | None = None
    tolerances: tuple[ExperimentValue, ...] = ()
    links: tuple[ExperimentLink, ...] = ()
    handlers: tuple[ExperimentHandler, ...] = ()
    evidence: tuple[ExperimentEvidence, ...] = ()
    nulls: tuple[ExperimentNull, ...] = ()
    docs: tuple[str, ...] = ()
    line: int = 0
    col: int = 0

    def content_data(self) -> tuple[ExperimentData, ...]:
        """The data clauses that read content: a file or a data dependency.

        Returns
        -------
        tuple[ExperimentData, ...]
            Those clauses, in source order; each is pinned by a content hash.
        """
        return tuple(
            item
            for item in self.data
            if not isinstance(item.source, ExperimentDataExperiment)
        )

    def upstream_data(
        self,
    ) -> tuple[tuple[ExperimentData, ExperimentDataExperiment], ...]:
        """The data clauses that read another experiment's result.

        Returns
        -------
        tuple[tuple[ExperimentData, ExperimentDataExperiment], ...]
            Each such clause with its source, in source order.
        """
        return tuple(
            (item, item.source)
            for item in self.data
            if isinstance(item.source, ExperimentDataExperiment)
        )


__all__ = [
    "ContentPin",
    "ExperimentData",
    "ExperimentDataDependency",
    "ExperimentDataExperiment",
    "ExperimentDataFile",
    "ExperimentDataSource",
    "ExperimentDecl",
    "ExperimentEvidence",
    "ExperimentHandler",
    "ExperimentInfer",
    "ExperimentLink",
    "ExperimentBinding",
    "ExperimentNull",
    "ExperimentReference",
    "ExperimentSweep",
    "ExperimentValue",
]
