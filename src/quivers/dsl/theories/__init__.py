"""Theories, views, and models of QVR modules, elaborated over panproto.

A ``theory`` is a presentation: sorts, operations, equations, and rules,
and the theories it includes. A ``view`` is a theory morphism whose
domain's equations become obligations in its codomain. A ``model`` is a
finite set-theoretic model, interpreted by QIEC types and computations or
constructed along a view. Every composition is a
[colimit](https://ncatlab.org/nlab/show/colimit) computed by panproto's
theory engine through [`quivers.gat`][quivers.gat], over shared theories
identified by origin and never by name; see the theories page of the
semantics documentation.

[`TheoryLayer`][quivers.dsl.theories.TheoryLayer] is what the compiler
builds for a module and what `Program.theory_layer` exposes.
"""

from typing import TYPE_CHECKING

from quivers._lazy import lazy_package

if TYPE_CHECKING:
    from quivers.dsl.theories.algebra import (
        hide,
        instantiate,
        law_terms,
        maximal,
        rename,
        summed,
        term_operations,
    )
    from quivers.dsl.theories.carriers import (
        CarrierError,
        HostValue,
        ResultValue,
        finite_values,
        named_type,
        render_value,
        value_record,
    )
    from quivers.dsl.theories.classification import Verdict, classify
    from quivers.dsl.theories.instances import (
        check_instance,
        check_instance_view,
        signature_theory,
    )
    from quivers.dsl.theories.layer import TheoryLayer, TheoryStatement, law_theory
    from quivers.dsl.theories.models import (
        typed_model,
        MAX_ASSIGNMENTS,
        MAX_ELEMENTS,
        MODEL_FUEL,
        check_laws_hold,
        constructed_model,
        interpreted_model,
        laws_as_equations,
        refuse_dependent,
    )
    from quivers.dsl.theories.presentation import (
        LocalLaw,
        LocalOperation,
        LocalPart,
        LocalSort,
        assemble,
        build_local,
        check_laws,
        check_rules,
        first_order_signature,
        input_names,
        is_dependent,
        law_entries,
        law_name,
        operation_entries,
        operation_entry,
        operation_inputs,
        operation_signature,
        operations_of,
        rename_operation_entry,
        rename_sort_entry,
        rename_sort_expression,
        rename_term,
        restricted,
        signature_of,
        sort_arguments,
        sort_entries,
        sort_entry,
        sort_head,
        sort_parameters,
        sort_parameters_of,
        sorts_of,
        with_laws,
    )
    from quivers.dsl.theories.search import (
        MAX_SEARCHED_MODELS,
        SearchResult,
        search_refutation,
    )
    from quivers.dsl.theories.signatures import own_signature
    from quivers.dsl.theories.values import (
        CheckedModel,
        CheckedView,
        Classification,
        ExtensionRecord,
        ExtensionWitness,
        LawStatus,
        Member,
        MemberKind,
        ObligationRecord,
        RuleCheck,
        SymbolInterpretation,
        TheoryError,
        TheoryParameter,
        TheoryValue,
    )
    from quivers.dsl.theories.views import (
        elaborate_view,
        inclusion_view,
        resolve_equation,
    )

__all__ = [
    "CarrierError",
    "CheckedModel",
    "CheckedView",
    "Classification",
    "ExtensionRecord",
    "ExtensionWitness",
    "HostValue",
    "LawStatus",
    "LocalLaw",
    "LocalOperation",
    "LocalPart",
    "LocalSort",
    "MAX_ASSIGNMENTS",
    "MAX_ELEMENTS",
    "MAX_SEARCHED_MODELS",
    "MODEL_FUEL",
    "typed_model",
    "Member",
    "MemberKind",
    "ObligationRecord",
    "ResultValue",
    "RuleCheck",
    "SearchResult",
    "SymbolInterpretation",
    "TheoryError",
    "TheoryLayer",
    "TheoryParameter",
    "TheoryStatement",
    "TheoryValue",
    "Verdict",
    "assemble",
    "build_local",
    "check_instance",
    "check_instance_view",
    "check_laws",
    "check_laws_hold",
    "check_rules",
    "classify",
    "constructed_model",
    "elaborate_view",
    "finite_values",
    "first_order_signature",
    "hide",
    "inclusion_view",
    "input_names",
    "instantiate",
    "interpreted_model",
    "is_dependent",
    "law_entries",
    "law_name",
    "law_terms",
    "law_theory",
    "laws_as_equations",
    "maximal",
    "named_type",
    "operation_entries",
    "operation_entry",
    "operation_inputs",
    "operation_signature",
    "operations_of",
    "own_signature",
    "refuse_dependent",
    "rename",
    "rename_operation_entry",
    "rename_sort_entry",
    "rename_sort_expression",
    "rename_term",
    "render_value",
    "resolve_equation",
    "restricted",
    "search_refutation",
    "signature_of",
    "signature_theory",
    "sort_arguments",
    "sort_entries",
    "sort_entry",
    "sort_head",
    "sort_parameters",
    "sort_parameters_of",
    "sorts_of",
    "summed",
    "term_operations",
    "value_record",
    "with_laws",
]

__getattr__, __dir__ = lazy_package(__name__)
