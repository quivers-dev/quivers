"""Scoped notation, mixfix operators, and typed quotation.

A ``notation`` declaration gives mixfix productions over the terms of a
binding signature; ``open notation`` activates notations for the rest of a
module; a quotation ``[| ... |]`` is read against the active notations'
precedence DAG, expanded hygienically by sets of scopes into the de Bruijn
term it means, and elaborated to the constructor tree (or pattern) of that
term. Terms print back through the active notations.
"""

from quivers.dsl.notation.elaborate import (
    NotationProgram,
    Quoted,
    expand_notation,
    has_notation_surface,
    notation_program,
    read_quoted,
)
from quivers.dsl.notation.enforest import Reading, enforest
from quivers.dsl.notation.hygiene import CoreNode, core_term, expand_reading
from quivers.dsl.notation.printing import print_term, printable_sorts
from quivers.dsl.notation.table import (
    NOTATION_CODE,
    NotationTable,
    Production,
    SyntaxInfo,
    build_table,
)
from quivers.dsl.notation.tokens import QuotationText, read_quotation

__all__ = [
    "NOTATION_CODE",
    "CoreNode",
    "NotationProgram",
    "NotationTable",
    "Production",
    "QuotationText",
    "Quoted",
    "Reading",
    "SyntaxInfo",
    "build_table",
    "core_term",
    "enforest",
    "expand_notation",
    "expand_reading",
    "has_notation_surface",
    "notation_program",
    "print_term",
    "printable_sorts",
    "read_quotation",
    "read_quoted",
]
