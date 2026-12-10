"""Literate QVR: Markdown documents whose fenced blocks are a module.

A ``.qvr.md`` file is a module like a ``.qvr`` file: its fenced ``qvr``
blocks, in document order, tangle to the module's source (`tangle`), and its
prose is metadata that no content hash reads. This package reads documents
as text: the fenced blocks every reader agrees on (`scan_blocks`), the
tangled source, the prose references to declarations (`prose_references`),
and the ``{experiment}`` directives that weave results into the prose
(`experiment_directives`). Checking references, running examples, weaving
results, and compiling documents are in `quivers.literate`.
"""

from typing import TYPE_CHECKING

from quivers._lazy import lazy_package

if TYPE_CHECKING:
    from quivers.dsl.literate.blocks import (
        CUMULATIVE_MODES,
        FENCE,
        INCLUDE,
        MARKER,
        FencedBlock,
        Mode,
        dedent,
        indent_body,
        marker_before,
        scan_blocks,
        marker_path_before,
        marker_refusal_before,
        marker_reason_before,
    )
    from quivers.dsl.literate.directives import (
        DIRECTIVE,
        ExperimentDirective,
        WovenField,
        experiment_directives,
        weave_directives,
        woven_body,
    )
    from quivers.dsl.literate.prose import ROLE, ProseReference, prose_references
    from quivers.dsl.literate.tangle import (
        LITERATE_SUFFIX,
        code_blocks,
        is_literate_path,
        module_stem,
        read_module_text,
        tangle,
    )

__all__ = [
    "CUMULATIVE_MODES",
    "DIRECTIVE",
    "ExperimentDirective",
    "WovenField",
    "FENCE",
    "FencedBlock",
    "INCLUDE",
    "LITERATE_SUFFIX",
    "MARKER",
    "Mode",
    "ProseReference",
    "ROLE",
    "code_blocks",
    "dedent",
    "experiment_directives",
    "indent_body",
    "is_literate_path",
    "marker_before",
    "module_stem",
    "prose_references",
    "read_module_text",
    "scan_blocks",
    "tangle",
    "weave_directives",
    "woven_body",
    "marker_path_before",
    "marker_refusal_before",
    "marker_reason_before",
]

__getattr__, __dir__ = lazy_package(__name__)
