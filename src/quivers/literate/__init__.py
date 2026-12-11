"""Literate QVR modules: examples, prose references, woven results, documents.

A literate ``.qvr.md`` document is a module (`quivers.dsl.literate` reads
it as text and tangles it). This package checks what the prose adds to the
code: its checked examples (`literate_source`, which ``qvr test`` reads),
its references to declarations (`check_references`), the experiment results
woven into it (`weave_document`, `check_document`), and, for the
documentation gate, the modules every Markdown document contains
(`document_units`, `compile_unit`).
"""

from __future__ import annotations

from quivers._document_evidence import (
    DocumentRequest,
    EvidenceError,
    OutputSchema,
    Projection,
)
from quivers.literate.documents import (
    DocumentError,
    DocumentUnit,
    PackageFile,
    UnitRoute,
    compile_unit,
    document_units,
)
from quivers.literate.examples import document_examples, literate_source
from quivers.literate.publication import export_evidence, verify_document
from quivers.literate.references import (
    ReferenceProblem,
    check_references,
    declared_names,
)
from quivers.literate.weave import (
    DocumentProblem,
    ProblemCode,
    StaleInputs,
    WeaveResult,
    check_document,
    render_result,
    stale_inputs,
    weave_document,
)

__all__ = [
    "DocumentRequest",
    "EvidenceError",
    "OutputSchema",
    "Projection",
    "export_evidence",
    "verify_document",
    "DocumentError",
    "DocumentProblem",
    "DocumentUnit",
    "PackageFile",
    "ProblemCode",
    "ReferenceProblem",
    "StaleInputs",
    "UnitRoute",
    "WeaveResult",
    "check_document",
    "check_references",
    "compile_unit",
    "declared_names",
    "document_examples",
    "document_units",
    "literate_source",
    "render_result",
    "stale_inputs",
    "weave_document",
]
