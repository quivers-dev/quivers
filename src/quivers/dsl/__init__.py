"""quivers DSL: parse .qvr files into trainable PyTorch models.

The DSL provides a declarative syntax for specifying V-enriched
categorical morphism networks that compile to ``quivers.Program``
instances (``nn.Module`` subclasses). Parsing is delegated to panproto
via the ``qvr`` tree-sitter grammar; the AST is a tree of
[`quivers.dsl.ast_nodes`][quivers.dsl.ast_nodes] didactic Models.

Morphism roles need not be declared: a morphism drawn with ``sample``
compiles as latent, one drawn with ``observe`` as observed, and any
other morphism as a kernel. An explicit ``[role=...]`` option always
wins over inference.

Quick start
-----------
::

    from quivers.dsl import load, loads

    program = loads('''
        object Resp : FinSet 8
        morphism bias : Resp -> Real 1 ~ Normal(0.0, 5.0)
        program m : Resp -> Real 1
            let b <- sample bias
            observe y : Resp <- Normal(b, 1.0)
            return y
        export m
    ''')

    program = load("model.qvr")

    optimizer = torch.optim.Adam(program.parameters())
"""

from typing import TYPE_CHECKING

from quivers._lazy import lazy_package

if TYPE_CHECKING:
    from quivers.dsl.plated_programs import (
        PlatedDrawError,
        expand_plated_draws,
    )
    from quivers.dsl.deduction_symbols import (
        ABSTRACT_OWNER,
        DeductionSymbol,
        DeductionSymbols,
        abstract_sort,
        deduction_signature_symbols,
        owned_types,
        shown_sort,
    )
    from quivers.dsl.schema_restrictions import (
        Alternative,
        FixedVariable,
        SequenceLength,
        Substitution,
        TermEquation,
        TermScope,
        compares_terms,
        conjuncts,
        restricted,
        restriction_name,
        solve,
        substituted,
    )
    from quivers.dsl.syntax_extension import (
        SyntaxExtensionError,
        compose_syntaxes,
    )
    from quivers.dsl.let_expr_traversal import (
        SelfTraversingExpression,
    )
    from quivers.dsl.spaces import (
        CoordinateType,
        SPACES,
        SPACE_NAMES,
        SpaceName,
        SpaceSpec,
    )
    from quivers.dsl.ast_nodes import Module
    from quivers.dsl.compiler import Compiler, CompileError
    from quivers.dsl.constraints import Violation, check_constraints
    from quivers.dsl.emit import EmitError, module_to_source, static_argument_to_source
    from quivers.dsl.family_schemas import (
        DISTRIBUTION_FAMILIES,
        FAMILY_ALIASES,
        PARAMETER_ALIASES,
        family_parameter_names,
        family_parameterizations,
    )
    from quivers.dsl.let_expr_traversal import (
        free_let_callees,
        free_let_names,
        call_binding_name,
        pattern_bound_names,
        positional_application,
        let_expr_children,
        map_let_expr,
        substitute_let_expr,
        walk_let_expr,
    )
    from quivers.dsl.structure_terms import (
        NOMINAL_KINDS,
        STRUCTURE_STATEMENT_TYPES,
        StructureEncodingError,
        StructureLayer,
        StructureStatement,
        decode_structures,
        module_structure_layer,
        split_statement,
        structure_layer,
        structured_module,
    )
    from quivers.dsl.modules import ModuleError
    from quivers.dsl.parser import ParseError, parse, parse_file
    from quivers.dsl.deduction_composition import CompositionError, compose_deductions
    from quivers.dsl.deduction_conservativity import (
        MAX_LENGTH,
        MAX_SENTENCES,
        ExtensionVerdict,
        classify_extension,
        classify_extensions,
        extension_notes,
    )
    from quivers.dsl.deduction_reification import (
        ReificationError,
        reify_cores,
        slot_sorts,
        open_atoms,
        slot_classes,
        sort_tables,
    )
    from quivers.dsl.deduction_schemata import (
        SHARED_OPTION,
        SchemaError,
        SchemaValue,
        assignments,
        canonical_rule,
        constraint_location,
        constraint_names,
        condition_names,
        spines,
        evaluate_condition,
        family_parameter_key,
        index_values,
        instantiate,
        render_value,
        schema_parameters,
        shared_weight_key,
    )
    from quivers.dsl.program_theory import (
        QVR_DEDUCTION_PROTOCOL,
        QVR_PROGRAM_PROTOCOL,
        diff_program_schemas,
        extract_deduction_schema,
        extract_program_schema,
    )
    from quivers.dsl.pygments_lexer import QvrLexer
    from quivers.dsl.program_templates import INLINED_SEPARATOR
    from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
    from quivers.dsl.row_inference import (
        InferenceError,
        TypeScheme,
        expression_of,
        principal_type,
    )
    from quivers.dsl.qiec_lowering import (
        QIEC_STATEMENT_TYPES,
        QVR_SOURCE_VERSION,
        CheckedQvrQiec,
        LoweringGap,
        PlaceholderLowering,
        QvrQiecLowerer,
        QvrQiecSource,
        has_qiec_surface,
        lower_qvr_to_qiec,
        non_qiec_projection,
        placeholder_name,
        qiec_projection,
        names_beside,
        written_names,
    )
    from quivers.dsl.loading import (
        CheckedFlatProgram,
        LawReport,
        check_flat_program,
        check_module_language,
        check_signature_laws,
        load,
        load_deduction,
        loads,
        lower_flat_to_qiec,
    )

__all__ = [
    "PlatedDrawError",
    "expand_plated_draws",
    "ABSTRACT_OWNER",
    "DeductionSymbol",
    "DeductionSymbols",
    "abstract_sort",
    "deduction_signature_symbols",
    "owned_types",
    "shown_sort",
    "Alternative",
    "FixedVariable",
    "SequenceLength",
    "Substitution",
    "TermEquation",
    "TermScope",
    "compares_terms",
    "conjuncts",
    "restricted",
    "restriction_name",
    "solve",
    "substituted",
    "SyntaxExtensionError",
    "compose_syntaxes",
    "SelfTraversingExpression",
    "CoordinateType",
    "SPACES",
    "SPACE_NAMES",
    "SpaceName",
    "SpaceSpec",
    "DISTRIBUTION_FAMILIES",
    "FAMILY_ALIASES",
    "PARAMETER_ALIASES",
    "QIEC_STATEMENT_TYPES",
    "QVR_DEDUCTION_PROTOCOL",
    "QVR_PROGRAM_PROTOCOL",
    "QVR_SOURCE_VERSION",
    "CheckedQvrQiec",
    "LoweringGap",
    "PlaceholderLowering",
    "CompileError",
    "CheckedFlatProgram",
    "LawReport",
    "check_flat_program",
    "check_module_language",
    "check_signature_laws",
    "lower_flat_to_qiec",
    "Compiler",
    "EmitError",
    "Module",
    "ModuleError",
    "ParseError",
    "QiecDiagnosticError",
    "QvrLexer",
    "QvrQiecLowerer",
    "QvrQiecSource",
    "Violation",
    "check_constraints",
    "diff_program_schemas",
    "extract_deduction_schema",
    "extract_program_schema",
    "family_parameter_names",
    "family_parameterizations",
    "free_let_callees",
    "free_let_names",
    "call_binding_name",
    "pattern_bound_names",
    "positional_application",
    "has_qiec_surface",
    "let_expr_children",
    "load",
    "load_deduction",
    "loads",
    "lower_qvr_to_qiec",
    "map_let_expr",
    "module_to_source",
    "non_qiec_projection",
    "parse",
    "placeholder_name",
    "parse_file",
    "qiec_projection",
    "static_argument_to_source",
    "substitute_let_expr",
    "walk_let_expr",
    "names_beside",
    "written_names",
    "open_atoms",
    "slot_classes",
    "sort_tables",
    "FACT_FOLD",
    "MemberFunctionType",
    "MemberNamespace",
    "MemberProductType",
    "MemberType",
    "MemberTypeVariable",
    "NamedMemberType",
    "PROGRAM_MEMBERS",
    "ProgramMember",
    "deduction_member_name",
    "fact_fold_name",
    "fact_list_names",
    "interface_member",
    "vocabulary_refusal",
]

__all__ += ["INLINED_SEPARATOR"]

__all__ += [
    "InferenceError",
    "TypeScheme",
    "expression_of",
    "principal_type",
]

__all__ += [
    "NOMINAL_KINDS",
    "STRUCTURE_STATEMENT_TYPES",
    "StructureEncodingError",
    "StructureLayer",
    "StructureStatement",
    "decode_structures",
    "module_structure_layer",
    "split_statement",
    "structure_layer",
    "structured_module",
]

__all__ += [
    "CompositionError",
    "ExtensionVerdict",
    "MAX_LENGTH",
    "MAX_SENTENCES",
    "ReificationError",
    "SHARED_OPTION",
    "SchemaError",
    "SchemaValue",
    "assignments",
    "canonical_rule",
    "classify_extension",
    "classify_extensions",
    "compose_deductions",
    "constraint_location",
    "constraint_names",
    "condition_names",
    "spines",
    "evaluate_condition",
    "extension_notes",
    "family_parameter_key",
    "index_values",
    "instantiate",
    "reify_cores",
    "render_value",
    "schema_parameters",
    "shared_weight_key",
    "slot_sorts",
]

if TYPE_CHECKING:
    from quivers.dsl.deduction_structure import (
        ITEM_SORT,
        StructureError,
        read_structural_view,
        merge_structures,
        structural_theories,
        structural_views,
    )
    from quivers.dsl.deduction_interface import (
        DEDUCTION_INTERFACE,
        FACT_QUERIES,
        INTERFACE_TYPES,
        InterfaceMember,
        InterfacePart,
        MemberKind,
        WEIGHTED_ITEMS,
        WEIGHT_OPERATIONS,
        WEIGHT_SORT,
        WeightMonoid,
        admits_witnesses,
        interface_members,
        FACT_FOLD,
        MemberFunctionType,
        MemberNamespace,
        MemberProductType,
        MemberType,
        MemberTypeVariable,
        NamedMemberType,
        PROGRAM_MEMBERS,
        ProgramMember,
        deduction_member_name,
        fact_fold_name,
        fact_list_names,
        interface_member,
        vocabulary_refusal,
    )
    from quivers.dsl.deduction_data import (
        DataTypeError,
        DataFamilies,
        DataRefusal,
        data_families,
        describe_data,
        syntax_families,
        slot_data_keys,
        slot_key,
        type_key,
        type_patterns,
    )
    from quivers.dsl.deduction_composition import (
        structural_summary,
    )

__all__ += [
    "ITEM_SORT",
    "StructureError",
    "read_structural_view",
    "merge_structures",
    "structural_theories",
    "structural_views",
    "DEDUCTION_INTERFACE",
    "FACT_QUERIES",
    "INTERFACE_TYPES",
    "InterfaceMember",
    "InterfacePart",
    "MemberKind",
    "WEIGHTED_ITEMS",
    "WEIGHT_OPERATIONS",
    "WEIGHT_SORT",
    "WeightMonoid",
    "admits_witnesses",
    "interface_members",
    "DataTypeError",
    "DataFamilies",
    "DataRefusal",
    "data_families",
    "describe_data",
    "syntax_families",
    "slot_data_keys",
    "slot_key",
    "type_key",
    "type_patterns",
    "structural_summary",
]


__getattr__, __dir__ = lazy_package(__name__)
