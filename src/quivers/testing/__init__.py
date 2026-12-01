"""In-language tests, properties, and examples for QVR modules.

A ``.qvr`` module declares its tests beside its code: ``test`` and
``example`` declarations, ``property`` declarations quantified over typed
variables, and ``example`` blocks in doc comments. `run_paths` (behind
``qvr test``) runs them on the reference machine, exactly over the rationals
unless a test declares floating numbers, caches each pass by the content
hashes of the test and of the code, and reports the outcome as data.
`mutate_module` (behind ``qvr test --mutate``) perturbs the module's
deduction rules, lexical entries, and constants and reports every mutant
the tests fail to reject.
"""

from quivers.testing.cache import (
    ResultCache,
    content_digest,
    declaration_digest,
    module_digest,
)
from quivers.testing.generators import GenerationError, Generator, generator_for
from quivers.testing.runner import (
    CheckedModule,
    ExpectationResult,
    ModuleReport,
    SourceLoader,
    TestDeclarationError,
    TestReport,
    TestResult,
    TestSettings,
    check_module,
    discover,
    register_source_loader,
    run_module,
    run_paths,
    run_test,
    settings_of,
)
from quivers.testing.terms import RunSettings, TermError, TermEvaluator
from quivers.testing.values import canonical, read_value, render

__all__ = [
    "CheckedModule",
    "ExpectationResult",
    "GenerationError",
    "Generator",
    "ModuleReport",
    "ResultCache",
    "RunSettings",
    "SourceLoader",
    "TermError",
    "TermEvaluator",
    "TestDeclarationError",
    "TestReport",
    "TestResult",
    "TestSettings",
    "canonical",
    "check_module",
    "content_digest",
    "declaration_digest",
    "discover",
    "generator_for",
    "module_digest",
    "read_value",
    "register_source_loader",
    "render",
    "run_module",
    "run_paths",
    "run_test",
    "settings_of",
]
