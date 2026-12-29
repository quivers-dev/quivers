"""Discover and run a module's tests, properties, and examples.

`run_module` checks one ``.qvr`` module and runs every test it declares
(`Module.tests`): its ``test``, ``property`` and ``example`` declarations
and the examples written in its doc comments. `run_paths` does so for
files and directories (a directory is a package: every module under it),
and returns a `TestReport` whose `TestReport.to_data` is the
machine-readable report ``qvr test --json`` prints.

A test's body runs once. A property's body runs once per assignment of its
variables: every assignment when each variable ranges over a finite set,
checked exhaustively up to the declaration's ``limit``; otherwise ``cases``
assignments drawn from the declaration's ``seed``, with sizes growing up to
``size``, and a failing assignment shrunk to a minimal one. All of these
are pinned in the declaration's options; nothing on the command line
changes them.

A test evaluates exactly, over the rationals, unless an expectation states
a tolerance with ``within``, which makes it floating (``float64``), or its
options say ``numbers=float64`` or ``numbers=float32``. An equality of
reals states which it means: ``exactly`` in an exact test, ``within`` in a
floating one.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from fractions import Fraction
from itertools import product
from functools import partial
from pathlib import Path
import random
import time
from typing import Literal

import didactic.api as dx

from quivers.dsl.modules.elaborate import name_writer, written_message
from quivers._values import OPAQUE_BY_VALUE, ValueModel
from quivers.dsl.literate.tangle import LITERATE_SUFFIX
from quivers.dsl.notation.rendering import shown_value
from quivers.literate.examples import literate_source
from quivers.qiec.names import shown_names
from quivers.qiec.evaluator import RuntimeConstructor
from quivers.dsl import (
    CheckedFlatProgram,
    CompileError,
    LawReport,
    ParseError,
    check_flat_program,
    parse,
)
from quivers.dsl.loading import located_error
from quivers.dsl.modules.interpret import refuse_unfilled
from quivers.dsl._effect_law_declarations import (
    AssumedEffectInterchange,
    AssumedEffectLaw,
)
from quivers.dsl.ast_nodes import Module
from quivers.dsl.ast_nodes._shared import OptionName, OptionNumber, OptionString
from quivers.dsl.ast_nodes.let_expressions import (
    LetExprBinOp,
    LetExprCall,
    LetExprUnit,
    LetExprVar,
)
from quivers.dsl.ast_nodes.qiec import (
    QiecComputationDecl,
    QiecConstructorValue,
    QiecEffectRow,
    QiecIndexApplication,
    QiecIndexName,
    QiecReturnComputation,
    QiecTypeApplication,
    QiecTypeName,
    QiecValueParameter,
)
from quivers.dsl.ast_nodes.testing import TestDecl, TestExpect, TestLet, TestStep
from quivers.dsl.meta import expand_meta
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.dsl.qiec_lowering import names_beside
from quivers.dsl.modules import (
    ChainLoader,
    FileSystemLoader,
    ModuleDiagnostic,
    ModuleError,
    FlatProgram,
    ModuleSource,
    SourceLocation,
    SourceMap,
    SourceModule,
    StandardLibraryLoader,
    interpret,
    load_graph,
)
from quivers.dsl.modules.quoted_names import NameResolver, module_name_resolver
from quivers.packages.workspace import load_package_file
from quivers.qiec.module import QiecModule
from quivers.qiec.numbers import NumberDomain
from quivers.qiec.types import TypeExpr, render_static
from quivers.testing.cache import (
    RUNNER_PREFIX,
    ResultCache,
    code_digest,
    declaration_digest,
)
from quivers.testing.generators import (
    GenerationError,
    Generator,
    ListedGenerator,
    generator_for,
)
from quivers.testing.terms import (
    RunSettings,
    TermError,
    TermEvaluator,
    _structure_mismatch,
    values_equal,
    values_within,
)
from quivers.testing.values import TestValue, canonical, read_value, render

type Numbers = Literal["exact", "float64", "float32"]
"""The number domain a test runs in."""

type Status = Literal["passed", "failed", "error"]
"""How a test ended."""

_COMPARISONS = frozenset({"==", "!=", "<", "<=", ">", ">="})

_DEFAULTS: dict[str, int] = {
    "cases": 100,
    "seed": 0,
    "size": 20,
    "limit": 10_000,
    "fuel": 1_000_000,
    "shrinks": 1_000,
}
"""The documented default of each integer option."""

_NUMBER_NAMES: dict[str, Numbers] = {
    "exact": "exact",
    "float64": "float64",
    "float32": "float32",
}
"""The number domains a test may declare, by name."""

_DOMAINS: dict[str, NumberDomain] = {
    "exact": NumberDomain.exact(),
    "float64": NumberDomain(real="float64"),
    "float32": NumberDomain(real="float32"),
}


class TestSettings(dx.Model):
    """A test declaration's pinned options.

    Parameters
    ----------
    numbers
        The number domain: ``exact`` (rational) or a floating dtype.
    cases
        How many assignments a property draws when a variable ranges over
        an infinite type.
    seed
        The seed of those draws and of every program run.
    size
        The largest size a drawn value has.
    limit
        The most assignments an exhaustive check enumerates.
    fuel
        The step budget of each run.
    shrinks
        The most candidates shrinking tries.
    """

    __test__ = False

    numbers: Numbers
    cases: int = 100
    seed: int = 0
    size: int = 20
    limit: int = 10_000
    fuel: int = 1_000_000
    shrinks: int = 1_000


class TestDeclarationError(ValueError):
    """A test declaration whose options or expectations are ill-formed."""

    __test__ = False


def settings_of(test: TestDecl) -> TestSettings:
    """Read and check a declaration's options.

    Parameters
    ----------
    test : TestDecl
        The declaration.

    Returns
    -------
    TestSettings
        The settings, with the documented defaults for options not given.

    Raises
    ------
    TestDeclarationError
        If an option is unknown, repeated, or of the wrong kind; or an
        expectation's ``exactly`` or ``within`` does not fit the test's
        numbers or its term.
    """
    values: dict[str, int] = dict(_DEFAULTS)
    numbers: Numbers | None = None
    seen: set[str] = set()
    for entry in test.options:
        if entry.key in seen:
            raise TestDeclarationError(
                f"line {entry.line}: option {entry.key!r} is given twice"
            )
        seen.add(entry.key)
        if entry.key == "numbers":
            value = entry.value
            name = value.value if isinstance(value, OptionName | OptionString) else ""
            if name not in _NUMBER_NAMES:
                raise TestDeclarationError(
                    f"line {entry.line}: numbers is one of {', '.join(_DOMAINS)}"
                )
            numbers = _NUMBER_NAMES[name]
            continue
        if entry.key not in _DEFAULTS:
            raise TestDeclarationError(
                f"line {entry.line}: unknown test option {entry.key!r}; the options "
                f"are numbers, {', '.join(_DEFAULTS)}"
            )
        value = entry.value
        if not isinstance(value, OptionNumber) or not float(value.value).is_integer():
            raise TestDeclarationError(
                f"line {entry.line}: option {entry.key!r} takes an integer"
            )
        number = int(value.value)
        if number < (0 if entry.key == "seed" else 1):
            raise TestDeclarationError(
                f"line {entry.line}: option {entry.key!r} must be positive"
            )
        values[entry.key] = number
    expectations = [step for step in test.steps if isinstance(step, TestExpect)]
    tolerant = any(step.tolerance is not None for step in expectations)
    if numbers is None:
        numbers = "float64" if tolerant else "exact"
    for step in expectations:
        modified = step.exact or step.tolerance is not None
        if modified and not (
            isinstance(step.subject, LetExprBinOp) and step.subject.op in ("==", "!=")
        ):
            word = "exactly" if step.exact else "within"
            raise TestDeclarationError(
                f"line {step.line}: `{word}` qualifies an equality (== or !=)"
            )
        if step.exact and numbers != "exact":
            raise TestDeclarationError(
                f"line {step.line}: `exactly` needs exact numbers, but this test runs "
                f"in {numbers}"
            )
        if step.tolerance is not None and numbers == "exact":
            raise TestDeclarationError(
                f"line {step.line}: `within` states a floating tolerance, but this "
                "test declares exact numbers"
            )
    return TestSettings(numbers=numbers, **values)


class ExpectationResult(dx.Model):
    """One evaluated expectation.

    Parameters
    ----------
    line
        Its source line.
    passed
        Whether it held.
    relation
        The comparison it checked, or ``""`` for a truth value.
    left
        The rendered left side, or the truth value.
    right
        The rendered right side, or ``""``.
    """

    line: int
    passed: bool
    relation: str = ""
    left: str = ""
    right: str = ""

    def describe(self) -> str:
        """The expectation as one line.

        Returns
        -------
        str
            ``left relation right`` with the values it compared.
        """
        if not self.relation:
            return f"line {self.line}: expected true, got {self.left}"
        verdict = "holds" if self.passed else "does not hold"
        return f"line {self.line}: {self.left} {self.relation} {self.right} {verdict}"


class TestResult(dx.Model):
    """The outcome of one test, property, or example.

    Parameters
    ----------
    kind
        ``test``, ``property`` or ``example``.
    name
        Its title.
    line
        Its source line.
    file
        The file that declares it, for a test of a functor's body; empty for
        a test the tested file declares.
    status
        ``passed``, ``failed`` (an expectation did not hold) or ``error``
        (the test could not be evaluated).
    subject
        For a doc-comment example, the declaration it documents.
    numbers
        The number domain it ran in.
    message
        Why it failed or erred; empty when it passed.
    expectations
        The expectations evaluated, up to the first that failed.
    cases
        How many assignments a property checked (1 for a test).
    exhaustive
        Whether a property enumerated every assignment.
    counterexample
        A failing property's minimal assignment, rendered by variable.
    shrinks
        How many shrinking steps reduced the counterexample.
    cached
        Whether the pass was read from the cache.
    digest
        The test's own content hash.
    seconds
        The wall time it took.
    """

    __test__ = False

    kind: str
    name: str
    line: int
    status: Status
    file: str = ""
    subject: str = ""
    numbers: str = "exact"
    message: str = ""
    expectations: tuple[ExpectationResult, ...] = ()
    cases: int = 0
    exhaustive: bool = False
    counterexample: dict[str, str] = dx.field(default_factory=dict)
    shrinks: int = 0
    cached: bool = False
    digest: str = ""
    seconds: float = 0.0

    def to_data(self) -> dict[str, str | int | float | bool | list | dict]:
        """The result as JSON data.

        Returns
        -------
        dict
            Every field, expectations as lists of their fields.
        """
        data: dict[str, str | int | float | bool | list | dict] = {
            "kind": self.kind,
            "name": self.name,
            "line": self.line,
            "status": self.status,
            "numbers": self.numbers,
            "cases": self.cases,
            "exhaustive": self.exhaustive,
            "cached": self.cached,
            "digest": self.digest,
            "seconds": round(self.seconds, 6),
            "expectations": [
                {
                    "line": item.line,
                    "passed": item.passed,
                    "relation": item.relation,
                    "left": item.left,
                    "right": item.right,
                }
                for item in self.expectations
            ],
        }
        if self.subject:
            data["subject"] = self.subject
        if self.message:
            data["message"] = self.message
        if self.counterexample:
            data["counterexample"] = dict(self.counterexample)
            data["shrinks"] = self.shrinks
        return data


class ModuleReport(dx.Model):
    """The tests of one module and how they ended.

    Parameters
    ----------
    path
        The module's file.
    digest
        The content hash of the module's code, tests excluded.
    results
        One result per test, in source order.
    error
        Why the module could not be tested (a parse or compile error);
        empty otherwise.
    laws
        The laws of the signatures the module's modules match, each
        checked or tested before the tests ran.
    assumed_effect_laws
        The effect laws the module takes as assumed, never checked.
    assumed_effect_interchanges
        The handler interchanges the module takes as assumed, never
        checked.
    """

    path: str
    digest: str = ""
    results: tuple[TestResult, ...] = ()
    error: str = ""
    laws: tuple[LawReport, ...] = ()
    assumed_effect_laws: tuple[AssumedEffectLaw, ...] = ()
    assumed_effect_interchanges: tuple[AssumedEffectInterchange, ...] = ()

    @property
    def ok(self) -> bool:
        """Whether the module loaded and every test passed.

        Returns
        -------
        bool
            The verdict.
        """
        return not self.error and all(item.status == "passed" for item in self.results)

    def to_data(self) -> dict[str, str | bool | list]:
        """The module's report as JSON data.

        Returns
        -------
        dict
            Its path, digest, verdict, error, results, laws, and
            assumptions.
        """
        data: dict[str, str | bool | list] = {
            "path": self.path,
            "digest": self.digest,
            "ok": self.ok,
            "results": [item.to_data() for item in self.results],
        }
        if self.laws:
            data["laws"] = [item.model_dump() for item in self.laws]
        if self.assumed_effect_laws:
            data["assumed_effect_laws"] = [
                item.model_dump() for item in self.assumed_effect_laws
            ]
        if self.assumed_effect_interchanges:
            data["assumed_effect_interchanges"] = [
                item.model_dump() for item in self.assumed_effect_interchanges
            ]
        if self.error:
            data["error"] = self.error
        return data


class TestReport(dx.Model):
    """The report of one ``qvr test`` run.

    Parameters
    ----------
    modules
        One report per module, in discovery order.
    packages
        The directories given, each a package of the modules under it.
    """

    __test__ = False

    modules: tuple[ModuleReport, ...] = ()
    packages: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        """Whether every module loaded and every test passed.

        Returns
        -------
        bool
            The verdict.
        """
        return all(module.ok for module in self.modules)

    def counts(self, modules: Iterable[ModuleReport] | None = None) -> dict[str, int]:
        """Tests by status.

        Parameters
        ----------
        modules : Iterable[ModuleReport] | None
            The modules counted; every module when ``None``.

        Returns
        -------
        dict[str, int]
            ``passed``, ``failed``, ``error``, ``cached``, and
            ``modules_failed`` (modules that did not load).
        """
        chosen = list(self.modules if modules is None else modules)
        results = [item for module in chosen for item in module.results]
        return {
            "passed": sum(item.status == "passed" for item in results),
            "failed": sum(item.status == "failed" for item in results),
            "error": sum(item.status == "error" for item in results),
            "cached": sum(item.cached for item in results),
            "modules_failed": sum(bool(module.error) for module in chosen),
        }

    def to_data(self) -> dict[str, bool | list | dict]:
        """The machine-readable report.

        Returns
        -------
        dict
            ``ok``, ``summary`` counts, per-package counts, and every
            module's report.
        """
        return {
            "ok": self.ok,
            "summary": self.counts(),
            "packages": {
                package: self.counts(
                    module
                    for module in self.modules
                    if Path(module.path)
                    .resolve()
                    .is_relative_to(Path(package).resolve())
                )
                for package in self.packages
            },
            "modules": [module.to_data() for module in self.modules],
        }


class _Failure(Exception):
    """An expectation that did not hold, with the evaluated expectations."""

    def __init__(self, results: tuple[ExpectationResult, ...]) -> None:
        super().__init__(results[-1].describe())
        self.results = results


def _has_real(value: TestValue) -> bool:
    """Whether a value is or contains a real number.

    Parameters
    ----------
    value : TestValue
        The value.

    Returns
    -------
    bool
        ``True`` for a fraction or a float, or a tuple holding one.
    """
    if isinstance(value, Fraction | float):
        return True
    if isinstance(value, tuple):
        return any(_has_real(item) for item in value)
    return False


class _Body:
    """Evaluate one test body under an assignment of its variables.

    Parameters
    ----------
    test : TestDecl
        The declaration.
    evaluator : TermEvaluator
        The module and the run settings.
    names : Mapping
        The source name of each constructor, for rendering.
    """

    def __init__(
        self,
        test: TestDecl,
        evaluator: TermEvaluator,
        names: Mapping,
    ) -> None:
        self.test = test
        self.evaluator = evaluator
        self.names = names

    def _render(self, value: TestValue) -> str:
        """Render a value for the report.

        Parameters
        ----------
        value : TestValue
            The value.

        Returns
        -------
        str
            Its surface spelling: the text of its family's ``show`` when
            the module declares one, so a signature term prints through the
            program's open notations.
        """
        if isinstance(value, RuntimeConstructor):
            shown = shown_value(self.evaluator.module, value)
            if shown is not None:
                return shown
        return render(canonical(value, self.names))

    def run(self, assignment: Mapping[str, TestValue]) -> tuple[ExpectationResult, ...]:
        """Evaluate the body.

        Parameters
        ----------
        assignment : Mapping[str, TestValue]
            The values of the property's variables.

        Returns
        -------
        tuple[ExpectationResult, ...]
            Every expectation, all of which held.

        Raises
        ------
        _Failure
            At the first expectation that does not hold.
        TermError
            If a term cannot be evaluated.
        """
        scope: dict[str, TestValue] = dict(assignment)
        results: list[ExpectationResult] = []
        for step in self.test.steps:
            if isinstance(step, TestLet):
                scope[step.name] = self.evaluator.bind(step.name, step.value, scope)
                continue
            if not isinstance(step, TestExpect):
                raise TermError(f"unknown test step {step.kind!r}")
            result = self._expect(step, scope)
            results.append(result)
            if not result.passed:
                raise _Failure(tuple(results))
        return tuple(results)

    def _expect(
        self, step: TestExpect, scope: Mapping[str, TestValue]
    ) -> ExpectationResult:
        """Evaluate one expectation.

        Parameters
        ----------
        step : TestExpect
            The expectation.
        scope : Mapping[str, TestValue]
            The bindings.

        Returns
        -------
        ExpectationResult
            Whether it held, with the values compared.

        Raises
        ------
        TermError
            If it is not a truth value, or compares reals for equality
            without saying ``exactly`` or ``within``.
        """
        subject = step.subject
        if isinstance(subject, LetExprBinOp) and subject.op in _COMPARISONS:
            left, right = self.evaluator.operands(subject, scope)
            if subject.op in ("==", "!="):
                mismatch = _structure_mismatch(left, right)
                if mismatch is not None:
                    # A tensor, even of one entry, is compared with a
                    # tensor: `[0.5]`, not `0.5`.
                    raise TermError(
                        f"`{subject.op}` compares {mismatch}; compare a tensor "
                        "with a tensor written `[a, ...]`, or read an entry, "
                        "`xs[0]`",
                        step.line,
                        step.col,
                    )
                if step.tolerance is not None:
                    tolerance = self.evaluator.evaluate(step.tolerance, scope)
                    if not isinstance(tolerance, Fraction | float | int) or isinstance(
                        tolerance, bool
                    ):
                        raise TermError("a tolerance is a number", step.line, step.col)
                    equal = values_within(left, right, tolerance)
                    relation = f"{subject.op} (within {self._render(tolerance)})"
                else:
                    if not step.exact and (_has_real(left) or _has_real(right)):
                        raise TermError(
                            "an equality of reals states `exactly` or `within`",
                            step.line,
                            step.col,
                        )
                    equal = values_equal(left, right)
                    relation = subject.op + (" (exactly)" if step.exact else "")
                passed = equal if subject.op == "==" else not equal
            else:
                comparison = self.evaluator.evaluate(subject, scope)
                if not isinstance(comparison, bool):
                    raise TermError(
                        "a comparison yields a truth value", step.line, step.col
                    )
                passed = comparison
                relation = subject.op
            return ExpectationResult(
                line=step.line,
                passed=passed,
                relation=relation,
                left=self._render(left),
                right=self._render(right),
            )
        value = self.evaluator.evaluate(subject, scope)
        if not isinstance(value, bool):
            raise TermError(
                f"an expectation is a truth value, not {self._render(value)}",
                step.line,
                step.col,
            )
        return ExpectationResult(line=step.line, passed=value, left=self._render(value))


def _binder_declarations(module: Module) -> tuple[QiecComputationDecl, ...]:
    """Computations whose parameters are the properties' variables.

    Checking them with the module resolves each variable's type in the
    module's own scope, exactly as a parameter of that type would be.

    Parameters
    ----------
    module : Module
        The parsed module.

    Returns
    -------
    tuple[QiecComputationDecl, ...]
        One computation per property, named ``__test_binders_<n>``.
    """
    return tuple(
        QiecComputationDecl(
            name=f"{RUNNER_PREFIX}{index}",
            parameters=tuple(
                QiecValueParameter(
                    name=binder.name,
                    type_expr=binder.type,
                    line=binder.line,
                    col=binder.col,
                )
                for binder in test.binders
            ),
            result_type=QiecTypeName(name="Unit"),
            effects=QiecEffectRow(),
            body=QiecReturnComputation(value=LetExprUnit()),
            line=test.line,
            col=test.col,
        )
        for index, test in enumerate(module.tests)
        if test.binders
    )


class CheckedModule(ValueModel):
    """A parsed module and its checked QIEC module, ready for its tests.

    Parameters
    ----------
    path
        The file.
    parsed
        The parsed module after its meta phase, tests included: the
        generated declarations spliced in and generated properties among
        the tests.
    checked
        The checked module, with one computation per property whose
        parameters are its variables.
    digest
        The content hash of the module's code, tests excluded.
    laws
        The laws its check decided or tested: each equation of each model's
        theory, then each law of each signature a module matches.
    """

    path: str
    parsed: Module
    checked: QiecModule = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    digest: str
    laws: tuple[LawReport, ...] = ()

    def binder_types(self, test: TestDecl) -> tuple[TypeExpr, ...]:
        """The checked types of a property's variables.

        Parameters
        ----------
        test : TestDecl
            A property of this module.

        Returns
        -------
        tuple[TypeExpr, ...]
            One type per variable.
        """
        index = self.parsed.tests.index(test)
        name = f"{RUNNER_PREFIX}{index}"
        computation = next(
            item for item in self.checked.computations if item.name == name
        )
        return tuple(parameter.type for parameter in computation.parameters)


def _flat_of(program: FlatProgram | Module, path: str) -> FlatProgram:
    """A flat program, as a module given on its own reads.

    Parameters
    ----------
    program : FlatProgram or Module
        An interpreted module graph, or one module that imports nothing and
        has no module layer, which is then the whole flat program.
    path : str
        Its file, for diagnostics.

    Returns
    -------
    FlatProgram
        ``program`` itself, or the flat program whose only module it is.
    """
    if isinstance(program, FlatProgram):
        return program
    return FlatProgram(
        module=program,
        root=SourceModule(path=(Path(path).stem,)),
        source_map=SourceMap(),
    )


def _judged(flat: FlatProgram, parsed: Module, path: str) -> CheckedFlatProgram:
    """Check a module's flat program as every entry point checks it.

    The run-time program is the module after its meta phase, with one
    computation per property whose parameters are its variables, so the
    variables' types are checked in the module's own scope. The tests are
    not part of the program checked, and the members they name are.

    Parameters
    ----------
    flat : FlatProgram
        The interpreted module graph.
    parsed : Module
        Its run-time program after the meta phase, tests included.
    path : str
        The module's file, for diagnostics.

    Returns
    -------
    CheckedFlatProgram
        The verdict of `quivers.dsl.check_flat_program`.

    Raises
    ------
    ModuleError, CompileError, QiecDiagnosticError
        As `quivers.dsl.check_flat_program` raises them.
    """
    extended = parsed.with_(
        statements=(*parsed.statements, *_binder_declarations(parsed)),
        tests=(),
        experiments=(),
    )
    return check_flat_program(
        flat.with_(module=extended),
        module_name=flat.root_name,
        file_path=path,
        members=names_beside(parsed),
    )


def _tested(
    flat: FlatProgram, parsed: Module, judged: CheckedFlatProgram, path: str
) -> CheckedModule:
    """A checked module, ready for its tests.

    Parameters
    ----------
    flat : FlatProgram
        The interpreted module graph.
    parsed : Module
        Its run-time program after the meta phase, tests included.
    judged : CheckedFlatProgram
        Its verdict.
    path : str
        The module's file, for diagnostics.

    Returns
    -------
    CheckedModule
        The module with the run-time program's checked core.

    Raises
    ------
    ModuleError
        With code ``hole-unfilled`` if the program needs a hole no link
        fills, so it has no run-time program to run tests in.
    ValueError
        If the module has no checked QIEC part to run.
    """
    refuse_unfilled(flat, path)
    checked = judged.runtime
    if checked is None:
        raise ValueError(f"{path} has no computations, programs, or data to test")
    module = CheckedModule(
        path=path,
        parsed=parsed,
        checked=checked,
        digest=code_digest(checked),
        laws=judged.laws,
    )
    _require_generators(module)
    return module


def _require_generators(module: CheckedModule) -> None:
    """Refuse an application a functor's property has no values to run at.

    Parameters
    ----------
    module : CheckedModule
        The checked module.

    Raises
    ------
    ModuleError
        With code ``module-application``, at the application, if a variable
        of one of the functor's properties ranges over a type the
        application gives no generated values.
    """
    evaluator = TermEvaluator(
        module.checked,
        RunSettings(numbers=NumberDomain.exact(), fuel=1, seed=0),
        syntax=module.parsed,
        file_path=module.path,
    )
    for test in module.parsed.tests:
        applied = test.instance
        if applied is None or not test.binders:
            continue
        for binder, type_ in zip(test.binders, module.binder_types(test), strict=True):
            if binder.domain:
                continue
            try:
                generator_for(type_, evaluator)
            except GenerationError as error:
                spell = partial(
                    name_writer(module.parsed.spellings), line=applied.flat_line
                )
                raise ModuleError(
                    ModuleDiagnostic(
                        code="module-application",
                        message=f"{test.kind} {test.name!r} at {applied.file}:"
                        f"{test.line} ranges over {binder.name!r} of type "
                        f"{render_static(type_, spell)}, which "
                        f"{applied.application} gives no values to test: "
                        f"{_test_text(str(error), test, module)}",
                        location=SourceLocation(
                            file=module.path, line=applied.line, column=applied.col
                        ),
                    )
                ) from error


def check_module(program: FlatProgram | Module, path: str) -> CheckedModule:
    """Check a module for its tests, as every entry point checks it.

    Parameters
    ----------
    program : FlatProgram or Module
        The module's interpreted module graph (`load_program`), or a module
        that imports nothing and has no module layer. Its meta phase runs
        first, so the properties a splice generates are among the tests and
        the declarations it generates are checked with the module.
    path : str
        Its file, for diagnostics.

    Returns
    -------
    CheckedModule
        The checked module.

    Raises
    ------
    ModuleError
        From the module layer or a signature's laws, or with code
        ``hole-unfilled`` if the program needs a hole no link fills.
    CompileError
        If a statement, theory, view, model, or semiring is refused.
    QiecDiagnosticError
        If the QIEC core does not check.
    ValueError
        If the module has no checked QIEC part to run.
    """
    flat = _flat_of(program, path)
    parsed = expand_meta(flat.module, module_name=flat.root_name, file_path=path).module
    return _tested(flat, parsed, _judged(flat, parsed, path), path)


def _assignments(
    generators: Sequence[Generator], names: Sequence[str], settings: TestSettings
) -> tuple[Iterable[dict[str, TestValue]], int, bool]:
    """The assignments a property checks.

    Parameters
    ----------
    generators : Sequence[Generator]
        One per variable.
    names : Sequence[str]
        The variables.
    settings : TestSettings
        The pinned options.

    Returns
    -------
    tuple
        The assignments, their number, and whether they are exhaustive.

    Raises
    ------
    GenerationError
        If an exhaustive check would exceed ``limit``.
    """
    counts = [generator.finite() for generator in generators]
    if all(count is not None for count in counts):
        total = 1
        for count in counts:
            total *= count or 0
        if total > settings.limit:
            raise GenerationError(
                f"an exhaustive check has {total} assignments, more than the "
                f"declared limit of {settings.limit}; list fewer values with "
                "`in [...]` or raise [limit=...]"
            )
        return (
            (
                dict(zip(names, values, strict=True))
                for values in product(
                    *(generator.enumerate() for generator in generators)
                )
            ),
            total,
            True,
        )
    source = random.Random(settings.seed)

    def draws() -> Iterable[dict[str, TestValue]]:
        """Draw ``cases`` assignments with growing size.

        Returns
        -------
        Iterable[dict[str, TestValue]]
            The assignments.
        """
        for case in range(settings.cases):
            size = 1 + (case * settings.size) // max(settings.cases, 1)
            yield {
                name: generator.sample(source, size)
                for name, generator in zip(names, generators, strict=True)
            }

    return draws(), settings.cases, False


def _shrink(
    body: _Body,
    generators: Sequence[Generator],
    names: Sequence[str],
    failing: dict[str, TestValue],
    budget: int,
) -> tuple[dict[str, TestValue], _Failure, int]:
    """Shrink a failing assignment to a locally minimal one.

    Each step tries the candidates of one variable at a time and keeps the
    first that still fails an expectation; it stops when no candidate
    fails or ``budget`` candidates have been tried.

    Parameters
    ----------
    body : _Body
        The property's body.
    generators : Sequence[Generator]
        One per variable.
    names : Sequence[str]
        The variables.
    failing : dict[str, TestValue]
        The failing assignment.
    budget : int
        The most candidates to try.

    Returns
    -------
    tuple
        The minimal assignment, its failure, and the number of steps that
        shrank it.
    """
    current = dict(failing)
    try:
        body.run(current)
    except _Failure as failure:
        latest = failure
    else:
        raise RuntimeError("the failing assignment passed when evaluated again")
    tried = 0
    steps = 0
    improved = True
    while improved and tried < budget:
        improved = False
        for name, generator in zip(names, generators, strict=True):
            for candidate in generator.shrink(current[name]):
                tried += 1
                trial = {**current, name: candidate}
                try:
                    body.run(trial)
                except _Failure as failure:
                    current, latest = trial, failure
                    steps += 1
                    improved = True
                    break
                except TermError:
                    pass
                if tried >= budget:
                    break
            if improved or tried >= budget:
                break
    return current, latest, steps


def run_test(
    module: CheckedModule, test: TestDecl, cache: ResultCache | None = None
) -> TestResult:
    """Run one test, property, or example.

    Parameters
    ----------
    module : CheckedModule
        The checked module it belongs to.
    test : TestDecl
        The declaration.
    cache : ResultCache | None
        Where passes are remembered by content hash; ``None`` to always run.

    Returns
    -------
    TestResult
        The outcome.
    """
    started = time.perf_counter()
    digest = declaration_digest(test)
    base = {
        "kind": test.kind,
        "name": test.name,
        "line": test.line,
        "file": "" if test.instance is None else test.instance.file,
        "subject": test.subject,
        "digest": digest,
    }
    try:
        settings = settings_of(test)
    except TestDeclarationError as error:
        return TestResult(status="error", message=shown_names(str(error)), **base)
    key = (digest, module.digest, settings.model_dump_json())
    if cache is not None and cache.passed(*key):
        return TestResult(
            status="passed",
            numbers=settings.numbers,
            cached=True,
            seconds=time.perf_counter() - started,
            **base,
        )
    evaluator = TermEvaluator(
        module.checked,
        RunSettings(
            numbers=_DOMAINS[settings.numbers], fuel=settings.fuel, seed=settings.seed
        ),
        syntax=module.parsed,
        file_path=module.path,
    )
    names = {item.id: item.name for item in module.checked.constructors}
    body = _Body(test, evaluator, names)
    result = _evaluate(module, test, settings, evaluator, body)
    result = result.with_(seconds=time.perf_counter() - started, **base)
    if cache is not None and result.status == "passed":
        cache.record(*key)
    return result


def _test_text(text: str, test: TestDecl, module: CheckedModule) -> str:
    """What a test reports, each name written as the test writes it.

    Parameters
    ----------
    text : str
        The report, with names as they are stored.
    test : TestDecl
        The test, whose scope writes the names.
    module : CheckedModule
        The module, which holds how its scopes write names.

    Returns
    -------
    str
        The report (`written_message`), with hidden members reworded.
    """
    line = test.line if test.instance is None else test.instance.flat_line
    return shown_names(written_message(text, line, module.parsed.spellings))


def _evaluate(
    module: CheckedModule,
    test: TestDecl,
    settings: TestSettings,
    evaluator: TermEvaluator,
    body: _Body,
) -> TestResult:
    """Evaluate a test body once, or a property over its assignments.

    Parameters
    ----------
    module : CheckedModule
        The checked module.
    test : TestDecl
        The declaration.
    settings : TestSettings
        Its options.
    evaluator : TermEvaluator
        The term evaluator.
    body : _Body
        The body.

    Returns
    -------
    TestResult
        The outcome, without timing or identity.
    """
    placeholder = {"kind": test.kind, "name": test.name, "line": test.line}
    if not test.binders:
        try:
            results = body.run({})
        except _Failure as failure:
            return TestResult(
                status="failed",
                numbers=settings.numbers,
                message=_test_text(failure.results[-1].describe(), test, module),
                expectations=failure.results,
                cases=1,
                **placeholder,
            )
        except (TermError, GenerationError, ArithmeticError) as error:
            return TestResult(
                status="error",
                numbers=settings.numbers,
                message=_test_text(str(error), test, module),
                cases=1,
                **placeholder,
            )
        return TestResult(
            status="passed",
            numbers=settings.numbers,
            expectations=results,
            cases=1,
            **placeholder,
        )
    names = [binder.name for binder in test.binders]
    try:
        types = module.binder_types(test)
        evaluator.declare(dict(zip(names, types, strict=True)))
        generators: list[Generator] = []
        for binder, type_ in zip(test.binders, types, strict=True):
            if binder.domain:
                generators.append(
                    ListedGenerator(
                        [
                            read_value(
                                evaluator.machine_argument(
                                    evaluator.evaluate(item, {}, type_), type_, item
                                )
                            )
                            for item in binder.domain
                        ]
                    )
                )
            else:
                generators.append(generator_for(type_, evaluator))
        assignments, count, exhaustive = _assignments(generators, names, settings)
    except (TermError, GenerationError) as error:
        return TestResult(
            status="error",
            numbers=settings.numbers,
            message=_test_text(str(error), test, module),
            **placeholder,
        )
    checked = 0
    last: tuple[ExpectationResult, ...] = ()
    for assignment in assignments:
        checked += 1
        try:
            last = body.run(assignment)
        except _Failure:
            minimal, failure, steps = _shrink(
                body, generators, names, assignment, settings.shrinks
            )
            return TestResult(
                status="failed",
                numbers=settings.numbers,
                message=_test_text(failure.results[-1].describe(), test, module),
                expectations=failure.results,
                cases=checked,
                exhaustive=exhaustive,
                counterexample={
                    name: render(canonical(value, body.names))
                    for name, value in minimal.items()
                },
                shrinks=steps,
                **placeholder,
            )
        except (TermError, GenerationError, ArithmeticError) as error:
            return TestResult(
                status="error",
                numbers=settings.numbers,
                message=_test_text(str(error), test, module),
                cases=checked,
                exhaustive=exhaustive,
                counterexample={
                    name: render(canonical(value, body.names))
                    for name, value in assignment.items()
                },
                **placeholder,
            )
    return TestResult(
        status="passed",
        numbers=settings.numbers,
        expectations=last,
        cases=count if exhaustive else checked,
        exhaustive=exhaustive,
        **placeholder,
    )


type SourceLoader = Callable[[Path], tuple[bytes, tuple[TestDecl, ...]]]
"""Read one module file: its QVR source, and any tests its format carries
beyond the source (the checked examples of a literate module)."""

_LOADERS: dict[str, SourceLoader] = {LITERATE_SUFFIX: literate_source}
"""Each registered file suffix's loader; a literate ``.qvr.md`` module is
tested as the module it tangles to, with the examples its ``qvr example``
fences declare."""


def register_source_loader(suffix: str, loader: SourceLoader) -> None:
    """Teach `run_paths` to read modules of another file format.

    A literate module format registers its suffix here; its loader tangles
    the file into QVR source and returns the examples its prose blocks
    declare, which run beside the source's own tests.

    Parameters
    ----------
    suffix : str
        The file suffix, such as ``".qvr.md"``.
    loader : SourceLoader
        Reads a file of that format.

    Raises
    ------
    ValueError
        If the suffix is ``.qvr`` or already registered.
    """
    if suffix == ".qvr" or suffix in _LOADERS:
        raise ValueError(f"a loader for {suffix!r} is already registered")
    _LOADERS[suffix] = loader


def _plain_loader(path: Path) -> tuple[bytes, tuple[TestDecl, ...]]:
    """Read a ``.qvr`` file.

    Parameters
    ----------
    path : Path
        The file.

    Returns
    -------
    tuple[bytes, tuple[TestDecl, ...]]
        Its bytes, and no further tests.
    """
    return path.read_bytes(), ()


def _suffix_of(path: Path) -> str:
    """The suffix of a module file's format.

    Parameters
    ----------
    path : Path
        The file.

    Returns
    -------
    str
        The longest registered suffix the name ends in, else ``.qvr``.

    Raises
    ------
    ValueError
        If the file is of no format a loader reads.
    """
    name = path.name
    for suffix in sorted(_LOADERS, key=len, reverse=True):
        if name.endswith(suffix):
            return suffix
    if name.endswith(".qvr"):
        return ".qvr"
    raise ValueError(f"{path} is not a module file: no loader reads its format")


def _loader_for(path: Path) -> SourceLoader | None:
    """The loader of a file's format.

    Parameters
    ----------
    path : Path
        The file.

    Returns
    -------
    SourceLoader | None
        The longest registered suffix's loader, the plain one for
        ``.qvr``, or ``None`` for any other file.
    """
    name = path.name
    for suffix in sorted(_LOADERS, key=len, reverse=True):
        if name.endswith(suffix):
            return _LOADERS[suffix]
    if name.endswith(".qvr"):
        return _plain_loader
    return None


def discover(paths: Sequence[Path]) -> tuple[Path, ...]:
    """The module files named by paths: files, and every module under a directory.

    Parameters
    ----------
    paths : Sequence[Path]
        Files and directories.

    Returns
    -------
    tuple[Path, ...]
        The module files, each once, directories expanded in sorted order.
        Recursive discovery skips the project's ``.qvr`` cache. A file or
        directory in that cache can still be named explicitly.

    Raises
    ------
    FileNotFoundError
        If a path does not exist.
    """
    found: list[Path] = []
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"{path} does not exist")
        if path.is_dir():
            files: list[Path] = []
            for directory, children, names in path.walk():
                if ".qvr" in children:
                    children.remove(".qvr")
                for name in names:
                    item = directory / name
                    if _loader_for(item) is not None and item.is_file():
                        files.append(item)
            found.extend(sorted(files))
        else:
            found.append(path)
    unique: list[Path] = []
    for item in found:
        if item not in unique:
            unique.append(item)
    return tuple(unique)


def declared_tests(path: Path) -> int:
    """The number of tests a module file declares.

    Parameters
    ----------
    path : Path
        The module file.

    Returns
    -------
    int
        Its test, property and example declarations, with the tests its file
        format carries beyond the source. A test a meta declaration generates
        is not counted, since the file is read and not expanded.

    Raises
    ------
    OSError
        If the file cannot be read.
    ParseError
        If it does not parse.
    ValueError
        If the file is not a module the loaders read.
    """
    source, extra = _LOADERS.get(_suffix_of(path), _plain_loader)(path)
    return len(parse(source.decode("utf-8")).tests) + len(extra)


def load_program(path: Path, *, roots: tuple[Path, ...] | None = None) -> FlatProgram:
    """Read a module file as it runs: its module graph as one flat program.

    The file is the root of its module graph. With explicit roots, imports
    are found below those roots and in the standard library. Otherwise, a
    module of a package is read in the package's build and other files'
    imports are found below their own directory and in the standard library.
    The
    graph is interpreted into one flat program, as `quivers.dsl.load`
    interprets it, so a test names the module's own declarations by their
    names and an imported one through the import that reaches it. The tests
    are the root module's, with any tests its file format carries beyond
    the source.

    Parameters
    ----------
    path : Path
        The module file.
    roots : tuple[Path, ...] or None
        The directories module paths are relative to. None uses the
        package's build when applicable.

    Returns
    -------
    FlatProgram
        The flat program, with the root module's tests, and the source map
        from its lines to each module's file.

    Raises
    ------
    OSError
        If a file cannot be read.
    ParseError
        If the module or one it imports does not parse.
    ModuleError
        If an import names no module, the imports form a cycle, or a name
        does not resolve.
    ManifestError
        If the manifest of the file's package is malformed.
    PackageError
        If an import of a package module crosses a package boundary the
        rules forbid, or its lockfile does not match the packages.
    ValueError
        If the file is not a module the loaders read or lies outside the
        explicit module roots.
    """
    suffix = _suffix_of(path)
    loader = _LOADERS.get(suffix, _plain_loader)
    source, extra = loader(path)
    packaged = load_package_file(path) if roots is None else None
    if packaged is not None:
        graph = packaged
    else:
        files = FileSystemLoader(roots or (path.parent,))
        module_path = (
            (path.name.removesuffix(suffix),)
            if roots is None
            else files.root_path_of(path)
        )
        root = ModuleSource(
            identity=SourceModule(path=module_path),
            label=str(path),
            text=source.decode("utf-8"),
            file=str(path.resolve()) if roots is not None else None,
        )
        graph = load_graph(root, ChainLoader((StandardLibraryLoader(), files)))

    flat = interpret(graph)
    resolve = module_name_resolver(graph, graph.root, 0)
    tests = (
        *(
            _resolved_example(test, resolve) if test.subject else test
            for test in flat.module.tests
        ),
        *(_resolved_example(test, resolve) for test in extra),
    )
    return flat.with_(module=flat.module.with_(tests=tests))


def _resolved_example(test: TestDecl, resolve: NameResolver) -> TestDecl:
    """An example whose names read as the module's code reads them.

    An example written in a doc comment, or in a literate document's
    ```` ```qvr example ```` fence, is outside the code the module system
    resolves, so its names are resolved here, in the scope of the module it
    tests: an imported or opened name reaches its flat name through the
    import, as it would in the module's code, whether it is called, applied
    to static arguments in brackets, or among those arguments as a type or
    an index. A name the example binds with ``let`` stays the example's own.

    Parameters
    ----------
    test : TestDecl
        The example.
    resolve : NameResolver
        The documented module's name resolution.

    Returns
    -------
    TestDecl
        The example with every free name resolved.

    Raises
    ------
    TypeError
        If renaming a step gives something other than a step.
    """
    bound: set[str] = {binder.name for binder in test.binders}

    def rename(node: dx.Model) -> dx.Model:
        if isinstance(node, LetExprVar) and node.name not in bound:
            resolved = resolve(node.name, node.line, node.col)
            return node if resolved is None else node.with_(name=resolved)
        if isinstance(node, LetExprCall):
            resolved = resolve(node.func, node.line, node.col)
            node = node if resolved is None else node.with_(func=resolved)
        if isinstance(node, QiecTypeName | QiecIndexName):
            resolved = resolve(node.name, node.line, node.col)
            node = node if resolved is None else node.with_(name=resolved)
        if isinstance(
            node, QiecConstructorValue | QiecTypeApplication | QiecIndexApplication
        ):
            resolved = resolve(node.constructor, node.line, node.col)
            node = node if resolved is None else node.with_(constructor=resolved)
        changes: dict[str, dx.Model | tuple[dx.Model, ...]] = {}
        for name in type(node).__field_specs__:
            value = getattr(node, name)
            if isinstance(value, dx.Model):
                changes[name] = rename(value)
            elif isinstance(value, tuple) and any(
                isinstance(item, dx.Model) for item in value
            ):
                changes[name] = tuple(
                    rename(item) if isinstance(item, dx.Model) else item
                    for item in value
                )
        return node.with_(**changes) if changes else node

    steps: list[TestStep] = []
    for step in test.steps:
        renamed = rename(step)
        if not isinstance(renamed, TestStep):
            raise TypeError(f"renaming a test step gave {type(renamed).__name__}")
        steps.append(renamed)
        if isinstance(step, TestLet):
            bound.add(step.name)
    return test.with_(steps=tuple(steps))


def load_module(path: Path) -> Module:
    """Read a module file as it runs, as `load_program` reads it.

    Parameters
    ----------
    path : Path
        The module file.

    Returns
    -------
    Module
        The flat program, with the root module's tests.

    Raises
    ------
    OSError
        If a file cannot be read.
    ParseError
        If the module or one it imports does not parse.
    ModuleError
        If an import names no module, the imports form a cycle, or a name
        does not resolve.
    ValueError
        If the file is not a module the loaders read.
    """
    return load_program(path).module


def run_module(
    path: Path,
    cache: ResultCache | None = None,
    select: Callable[[TestDecl], bool] | None = None,
    *,
    roots: tuple[Path, ...] | None = None,
) -> ModuleReport:
    """Run every test of one module file.

    Parameters
    ----------
    path : Path
        The module.
    cache : ResultCache | None
        Where passes are remembered; ``None`` to always run.
    select : Callable[[TestDecl], bool] | None
        Which tests to run; all when ``None``.
    roots : tuple[Path, ...] or None
        Explicit module search roots, when given.

    Returns
    -------
    ModuleReport
        The module's report.
    """
    try:
        flat = load_program(path, roots=roots)
    except (OSError, ParseError, ModuleError, ValueError) as error:
        return ModuleReport(path=str(path), error=shown_names(str(error)))
    try:
        parsed = expand_meta(
            flat.module, module_name=flat.root_name, file_path=str(path)
        ).module
    except (CompileError, QiecDiagnosticError) as error:
        return ModuleReport(path=str(path), error=_reported(located_error(error, flat)))
    except Exception as error:  # noqa: BLE001 - every meta-phase failure is reported
        return ModuleReport(path=str(path), error=_reported(error))
    try:
        # a module is checked as every entry point checks it, whether or
        # not it has tests, so a module that does not load does not pass
        judged = _judged(flat, parsed, str(path))
    except Exception as error:  # noqa: BLE001 - every compile failure is reported
        return ModuleReport(path=str(path), error=_reported(error))
    tests = tuple(test for test in parsed.tests if select is None or select(test))
    if not tests:
        return ModuleReport(
            path=str(path),
            laws=judged.laws,
            assumed_effect_laws=judged.assumed_effect_laws,
            assumed_effect_interchanges=judged.assumed_effect_interchanges,
        )
    try:
        checked = _tested(flat, parsed, judged, str(path))
    except (ModuleError, ValueError) as error:
        return ModuleReport(path=str(path), error=_reported(error))
    return ModuleReport(
        path=str(path),
        digest=checked.digest,
        results=tuple(run_test(checked, test, cache) for test in tests),
        laws=checked.laws,
        assumed_effect_laws=judged.assumed_effect_laws,
        assumed_effect_interchanges=judged.assumed_effect_interchanges,
    )


def _reported(error: Exception) -> str:
    """A failure to load a module, with hidden members reworded.

    Parameters
    ----------
    error : Exception
        The failure, already at the file and line it concerns.

    Returns
    -------
    str
        The failure's kind and message, through
        `quivers.qiec.names.shown_names`.
    """
    return shown_names(f"{type(error).__name__}: {error}")


def run_paths(
    paths: Sequence[Path],
    cache: ResultCache | None = None,
    select: Callable[[TestDecl], bool] | None = None,
    *,
    roots: tuple[Path, ...] | None = None,
) -> TestReport:
    """Run the tests of every module named by paths.

    Parameters
    ----------
    paths : Sequence[Path]
        Module files and package directories.
    cache : ResultCache | None
        Where passes are remembered; ``None`` to always run.
    select : Callable[[TestDecl], bool] | None
        Which tests to run; all when ``None``.
    roots : tuple[Path, ...] or None
        Explicit module search roots, when given.

    Returns
    -------
    TestReport
        The report.
    """
    return TestReport(
        modules=tuple(
            run_module(path, cache, select, roots=roots) for path in discover(paths)
        ),
        packages=tuple(str(path) for path in paths if path.is_dir()),
    )


__all__ = [
    "CheckedModule",
    "ExpectationResult",
    "ModuleReport",
    "SourceLoader",
    "TestDeclarationError",
    "TestReport",
    "TestResult",
    "TestSettings",
    "check_module",
    "discover",
    "load_module",
    "load_program",
    "register_source_loader",
    "run_module",
    "run_paths",
    "run_test",
    "settings_of",
]
