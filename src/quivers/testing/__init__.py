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

from typing import TYPE_CHECKING

from quivers._lazy import lazy_package

if TYPE_CHECKING:
    from quivers.testing.cache import (
        CACHE_REVISION,
        RUNNER_PREFIX,
        ResultCache,
        code_digest,
        declaration_digest,
    )
    from quivers.testing.generators import (
        BoolGenerator,
        FamilyGenerator,
        GenerationError,
        Generator,
        IntGenerator,
        ListedGenerator,
        ProductGenerator,
        RealGenerator,
        RecordGenerator,
        StringGenerator,
        UnitGenerator,
        generator_for,
    )
    from quivers.testing.laws import (
        LAW_CASES,
        LAW_LIMIT,
        LAW_SEED,
        LAW_SIZE,
        LAW_SIZES,
        LawFailure,
        LawTest,
        LawUntestable,
        law_at_instance,
    )
    from quivers.testing.mutation import (
        Mutant,
        MutantStatus,
        MutationReport,
        OPERATORS,
        Operator,
        mutants_of,
        mutate_module,
    )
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
        load_module,
        load_program,
    )
    from quivers.testing.terms import (
        RunSettings,
        TermError,
        TermEvaluator,
        values_equal,
    )
    from quivers.testing.values import (
        Canonical,
        Constructed,
        MachineValue,
        Recorded,
        TestValue,
        UnreadableValue,
        Varied,
        canonical,
        field_value,
        read_value,
        render,
        to_json,
    )

__all__ = [
    "BoolGenerator",
    "LAW_CASES",
    "LAW_LIMIT",
    "LAW_SEED",
    "LAW_SIZE",
    "LAW_SIZES",
    "LawFailure",
    "LawTest",
    "LawUntestable",
    "RecordGenerator",
    "Recorded",
    "Varied",
    "field_value",
    "law_at_instance",
    "CACHE_REVISION",
    "Canonical",
    "CheckedModule",
    "Constructed",
    "ExpectationResult",
    "FamilyGenerator",
    "GenerationError",
    "Generator",
    "IntGenerator",
    "ListedGenerator",
    "MachineValue",
    "ModuleReport",
    "Mutant",
    "MutantStatus",
    "MutationReport",
    "OPERATORS",
    "Operator",
    "ProductGenerator",
    "RUNNER_PREFIX",
    "RealGenerator",
    "ResultCache",
    "RunSettings",
    "SourceLoader",
    "StringGenerator",
    "TermError",
    "TermEvaluator",
    "TestDeclarationError",
    "TestReport",
    "TestResult",
    "TestSettings",
    "TestValue",
    "UnitGenerator",
    "UnreadableValue",
    "canonical",
    "check_module",
    "code_digest",
    "declaration_digest",
    "discover",
    "generator_for",
    "mutants_of",
    "mutate_module",
    "read_value",
    "register_source_loader",
    "render",
    "run_module",
    "run_paths",
    "run_test",
    "settings_of",
    "to_json",
    "values_equal",
    "load_module",
    "load_program",
]

__getattr__, __dir__ = lazy_package(__name__)
