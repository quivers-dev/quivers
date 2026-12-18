"""The open release hop: its registration, its composition rules, and every
case its features declare."""

from __future__ import annotations

import sys
import textwrap
from collections.abc import Callable
from pathlib import Path

import didactic.api as dx
import pytest

from quivers.cli.migrations import (
    CHAIN,
    COVERAGE,
    IDENTITY_PAIRS,
    MIGRATORS,
    MigrationError,
    vcs_coverage_report,
)
from quivers.cli.migrations import v0_72_0_to_v0_73_0 as release
from quivers.cli.migrations import v0_76_0_to_v0_77_0 as arrow_release
from quivers.cli.migrations import v0_77_0_to_v0_78_0 as tensor_release
from quivers.cli.migrations import v0_83_0_to_v0_84_0 as data_release
from quivers.cli.migrations import v0_85_0_to_v0_86_0 as working_release
from quivers.cli.migrations import v0_89_0_to_v0_90_0 as open_hop
from quivers.cli.migrations._common import SchemaView, parse_validated_source
from quivers.cli.migrations._features import (
    Cut,
    Edit,
    Feature,
    IdentityProbe,
    Keyword,
    RewriteExample,
    discover_features,
    insert_at,
    is_identifier_kind,
    line_column,
    migrate_with,
    refusal,
    rename_identifiers,
    replace_span,
    token_edit,
    tree_signature,
)

from tests.cli._migration_support import (
    assert_identity,
    assert_migrates,
    assert_refused,
    migrate_release,
    parse_at,
)


CASES = Path(__file__).resolve().parent / "migration_cases" / "v0_73_0"
SOURCE = b"object Axis : FinSet 2\n# Axis stays in comments\nobject B : FinSet 3\n"

# The schema delta between the released grammar and the working grammar, as
# last indexed by the asset ritual. A grammar change that is not indexed, or
# that removes a rule no feature covers, turns this red.
PINNED_ADDED: tuple[str, ...] = (
    "_composition_params",
    "_constructor_binds",
    "_contraction_inputs",
    "_declaration",
    "_declaration_word",
    "_effect_apply_args",
    "_enum_elements",
    "_experiment_clause",
    "_experiment_options",
    "_handler_values",
    "_judgment_arguments",
    "_judgment_schematic",
    "_let_call_args",
    "_let_factor_cases",
    "_let_indices",
    "_let_list_items",
    "_method_call_args",
    "_model_construction",
    "_model_interpretations",
    "_module_arguments",
    "_module_ascription",
    "_module_body",
    "_module_definition",
    "_module_expr",
    "_module_parameters",
    "_notation_token",
    "_object_term",
    "_object_term_argument",
    "_program_binders",
    "_program_params",
    "_qiec_arguments",
    "_qiec_destructuring_pattern",
    "_qiec_pattern",
    "_qiec_pattern_argument",
    "_qiec_pattern_arguments",
    "_qiec_pattern_atom",
    "_qiec_row",
    "_qiec_row_operand",
    "_qiec_single_pattern",
    "_qiec_static_arguments",
    "_quotation_item",
    "_relation_labels",
    "_relation_positions",
    "_resume_parameters",
    "_rule_variables",
    "_schema_constraints",
    "_schema_parameters",
    "_sig_args",
    "_signature_word",
    "_string_graph_scope",
    "_syntax_body_entry",
    "_syntax_params",
    "_test_body",
    "_theory_body",
    "_theory_definition",
    "_theory_expr",
    "_theory_input",
    "_theory_parameters",
    "_theory_term",
    "_view_body",
    "antiquotation",
    "argument_variable",
    "atom_feature",
    "atom_features",
    "category_binder",
    "computation_spec",
    "constructor_argument",
    "content_pin",
    "context_entry",
    "context_extension",
    "deduction_category_set",
    "deduction_extends",
    "deduction_extension",
    "deduction_lexical_rule",
    "deduction_lexicon_modules",
    "deduction_refines",
    "deduction_semantics",
    "deduction_semiring",
    "deduction_signature_decl",
    "deduction_spec",
    "deduction_template",
    "deriving_class",
    "deriving_clause",
    "deriving_decl",
    "equation_decl",
    "example_decl",
    "experiment_data",
    "experiment_decl",
    "experiment_fix",
    "experiment_handle",
    "experiment_infer",
    "experiment_program",
    "experiment_reference",
    "experiment_seed",
    "experiment_sweep",
    "experiment_tolerance",
    "exported_decl",
    "family_spec",
    "hole_decl",
    "implicit_decl",
    "import_decl",
    "import_list",
    "index_map_decl",
    "judgment_argument",
    "judgment_decl",
    "judgment_rule",
    "judgment_sort",
    "let_axis_binder",
    "let_case_branch",
    "let_case_value",
    "let_hole",
    "let_injection",
    "let_record",
    "let_record_field",
    "let_reduction",
    "let_tabulation",
    "lexicon_decl",
    "lexicon_polymorphic_category",
    "lexicon_reference",
    "link_decl",
    "meta_decl",
    "model_construction",
    "model_decl",
    "model_interpretation",
    "module_application",
    "module_decl",
    "module_parameter",
    "module_paren",
    "module_path",
    "module_seal",
    "notation_block",
    "notation_decl",
    "notation_group",
    "notation_production",
    "notation_relation",
    "notation_symbol",
    "object_features",
    "object_sequence",
    "object_spine",
    "object_term_abstraction",
    "object_term_application",
    "object_term_instantiation",
    "open_decl",
    "open_notation_decl",
    "pattern_synonym_decl",
    "property_decl",
    "qiec_annotated_value",
    "qiec_as_pattern",
    "qiec_binder_pattern",
    "qiec_constructor_pattern",
    "qiec_effectful_function_type",
    "qiec_fin_type",
    "qiec_implicit_module_parameter",
    "qiec_index_map_clause",
    "qiec_literal_pattern",
    "qiec_module_parameter",
    "qiec_name_pattern",
    "qiec_or_pattern",
    "qiec_paren_pattern",
    "qiec_record_field_pattern",
    "qiec_record_pattern",
    "qiec_record_rest",
    "qiec_record_type",
    "qiec_row_field",
    "qiec_row_kind",
    "qiec_row_predicate",
    "qiec_tensor_type",
    "qiec_tuple_pattern",
    "qiec_type_hole",
    "qiec_variant_type",
    "qiec_wildcard_pattern",
    "quotation",
    "quotation_pattern",
    "record_decl",
    "rule_instantiation",
    "rule_instantiations",
    "schema_constraint",
    "semantic_clause",
    "semiring_decl",
    "share_decl",
    "sharing_constraint",
    "signature_expr",
    "splice_decl",
    "static_assert_decl",
    "syntax_constructors",
    "syntax_decl",
    "syntax_edge_kinds",
    "syntax_equations",
    "syntax_sorts",
    "syntax_vertex_kinds",
    "termination_assumption",
    "test_binder",
    "test_decl",
    "test_exact",
    "test_expect",
    "test_let",
    "theory_argument",
    "theory_binder",
    "theory_decl",
    "theory_explicit_input",
    "theory_hiding",
    "theory_implicit_input",
    "theory_include",
    "theory_instantiation",
    "theory_operation",
    "theory_operations",
    "theory_parameter",
    "theory_rename",
    "theory_renaming",
    "theory_sort",
    "theory_sorts",
    "theory_sum",
    "typed_hole_decl",
    "view_assumption",
    "view_decl",
    "view_mapping",
    "weight_mode",
)
PINNED_REMOVED: tuple[str, ...] = (
    "_signature_body_entry",
    "binder_arg_decl",
    "binder_decl",
    "binder_var_decl",
    "let_method_call",
    "signature_binders",
    "signature_constructors",
    "signature_edge_kinds",
    "signature_sorts",
    "signature_vertex_kinds",
)


def _migrate(*features: Feature, source: bytes = SOURCE) -> bytes:
    return migrate_with(
        features,
        source,
        source_revision=release.SOURCE_REVISION,
        target_revision=release.TARGET_REVISION,
    )


def _first(view: SchemaView, kind: str) -> str:
    for vid in sorted(
        (vertex.id for vertex in view.schema.vertices if vertex.kind == kind),
        key=lambda vid: view.span(vid),
    ):
        return vid
    raise AssertionError(f"no {kind} vertex")


def _rename_first_object(new: str) -> Feature:
    def collect(view: SchemaView) -> list[Edit]:
        names = view.fields(_first(view, "object_decl"), "names")
        return [replace_span(view, names[0], new)]

    return Feature(name="first_object", file_collectors=(collect,))


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------


def test_release_hop_is_the_edge_into_the_frozen_grammar() -> None:
    edge = (release.SOURCE_REVISION, release.TARGET_REVISION)
    assert edge == ("v0.72.0", "v0.73.0")
    assert edge in set(zip(CHAIN, CHAIN[1:]))
    assert MIGRATORS[edge] is release.migrate
    assert COVERAGE[edge] == release.SOURCE_RULE_COVERAGE
    assert edge not in IDENTITY_PAIRS


def test_coverage_is_the_union_of_feature_coverage() -> None:
    union: set[str] = set()
    for feature in release.FEATURES:
        union |= feature.source_rule_coverage
    assert release.SOURCE_RULE_COVERAGE == frozenset(union)


def test_release_edge_schema_delta_is_pinned_and_covered() -> None:
    reports = {(r.from_ref, r.to_ref): r for r in vcs_coverage_report()}
    report = reports[release.SOURCE_REVISION, release.TARGET_REVISION]
    assert report.added_rules == PINNED_ADDED
    assert report.removed_rules == PINNED_REMOVED
    assert report.uncovered_removed == ()


def test_feature_modules_are_all_loaded_in_name_order() -> None:
    names = [feature.name for feature in release.FEATURES]
    assert names == sorted(names)
    modules = sorted(
        path.stem
        for path in Path(release.__file__).parent.glob("*.py")
        if not path.stem.startswith("_")
    )
    assert names == modules


@pytest.mark.parametrize(
    "probe",
    [probe for feature in arrow_release.FEATURES for probe in feature.probes],
    ids=lambda probe: probe.name,
)
def test_local_arrow_hop_preserves_released_parse_trees(probe: IdentityProbe) -> None:
    before = parse_at(arrow_release.SOURCE_REVISION, probe.source)
    after = parse_at(arrow_release.TARGET_REVISION, probe.source)
    assert tree_signature(before, probe.renamed_kinds) == tree_signature(after)
    assert arrow_release.migrate(probe.source) == probe.source


def test_local_arrow_composition_requires_the_new_grammar() -> None:
    source = (
        b"program product : A -> C\n    let composite = f >> g\n    return composite\n"
    )
    with pytest.raises(MigrationError, match="v0.76.0"):
        parse_at(arrow_release.SOURCE_REVISION, source)
    parse_at(arrow_release.TARGET_REVISION, source)


@pytest.mark.parametrize(
    "probe",
    [probe for feature in tensor_release.FEATURES for probe in feature.probes],
    ids=lambda probe: probe.name,
)
def test_local_tensor_hop_preserves_released_parse_trees(probe: IdentityProbe) -> None:
    before = parse_at(tensor_release.SOURCE_REVISION, probe.source)
    after = parse_at(tensor_release.TARGET_REVISION, probe.source)
    assert tree_signature(before, probe.renamed_kinds) == tree_signature(after)
    assert tensor_release.migrate(probe.source) == probe.source


@pytest.mark.parametrize("expression", ("f @ g", "(f >> g).trace(A).dagger"))
def test_local_tensor_and_compound_postfix_require_the_new_grammar(
    expression: str,
) -> None:
    source = (
        f"program pair : A -> C\n    let result = {expression}\n    return result\n"
    )
    with pytest.raises(MigrationError, match=r"v0\.77\.0"):
        parse_at(tensor_release.SOURCE_REVISION, source.encode())
    parse_at(tensor_release.TARGET_REVISION, source.encode())


def test_data_dependency_hop_remains_a_registered_release_edge() -> None:
    edge = (data_release.SOURCE_REVISION, data_release.TARGET_REVISION)
    assert edge == ("v0.83.0", "v0.84.0")
    assert edge in zip(CHAIN, CHAIN[1:])
    assert MIGRATORS[edge] is data_release.migrate
    assert COVERAGE[edge] == data_release.SOURCE_RULE_COVERAGE == frozenset()
    assert edge not in IDENTITY_PAIRS


def test_core_hop_follows_the_identity_registry_release() -> None:
    release = (working_release.SOURCE_REVISION, working_release.TARGET_REVISION)
    historical_revisions = (
        "v0.84.0",
        "v0.85.0",
        "v0.86.0",
        "v0.87.0",
        "v0.88.0",
        "v0.89.0",
        "v0.90.0",
        "v0.91.0",
    )
    start = CHAIN.index(historical_revisions[0])
    assert CHAIN[start : start + len(historical_revisions)] == historical_revisions
    assert release == ("v0.85.0", "v0.86.0")
    assert MIGRATORS[release] is working_release.migrate
    assert COVERAGE[release] == working_release.SOURCE_RULE_COVERAGE
    assert ("v0.84.0", "v0.85.0") in IDENTITY_PAIRS
    assert release not in IDENTITY_PAIRS
    assert ("v0.86.0", "v0.87.0") in IDENTITY_PAIRS
    assert ("v0.87.0", "v0.88.0") in IDENTITY_PAIRS
    assert ("v0.88.0", "v0.89.0") in IDENTITY_PAIRS
    assert ("v0.89.0", "v0.90.0") not in IDENTITY_PAIRS
    assert ("v0.90.0", "v0.91.0") in IDENTITY_PAIRS


def test_positive_support_preserves_released_names_and_adds_a_recipe() -> None:
    feature = next(f for f in working_release.FEATURES if f.name == "positive_support")
    for probe in feature.probes:
        before = parse_at(working_release.SOURCE_REVISION, probe.source)
        after = parse_at(working_release.TARGET_REVISION, probe.source)
        assert tree_signature(before) == tree_signature(after)
        assert working_release.migrate(probe.source) == probe.source
    source = b"relation accepted = support(language)\n"
    with pytest.raises(MigrationError, match=r"v0\.85\.0"):
        parse_at(working_release.SOURCE_REVISION, source)
    parse_at(working_release.TARGET_REVISION, source)


@pytest.mark.parametrize(
    "probe",
    [probe for feature in data_release.FEATURES for probe in feature.probes],
    ids=lambda probe: probe.name,
)
def test_data_dependency_hop_preserves_released_parse_trees(
    probe: IdentityProbe,
) -> None:
    before = parse_at(data_release.SOURCE_REVISION, probe.source)
    after = parse_at(data_release.TARGET_REVISION, probe.source)
    assert tree_signature(before, probe.renamed_kinds) == tree_signature(after)
    assert data_release.migrate(probe.source) == probe.source


def test_data_dependency_clause_requires_the_new_grammar() -> None:
    source = b"""experiment fit
    program M.model
    data trials <- dependency "trials"
    infer sample
"""
    with pytest.raises(MigrationError, match=r"v0\.83\.0"):
        parse_at(data_release.SOURCE_REVISION, source)
    parse_at(data_release.TARGET_REVISION, source)


def test_data_dependency_keyword_is_proven_contextual() -> None:
    (feature,) = data_release.FEATURES
    (keyword,) = feature.keywords
    assert (keyword.word, keyword.policy) == ("dependency", "contextual")
    assert any(
        keyword.word in _identifier_texts(data_release.SOURCE_REVISION, p.source)
        and keyword.word in _identifier_texts(data_release.TARGET_REVISION, p.source)
        for p in feature.probes
    )


# ---------------------------------------------------------------------------
# Composition rules (what the hop rejects)
# ---------------------------------------------------------------------------


def test_untouched_source_passes_through_byte_for_byte() -> None:
    assert _migrate() == SOURCE
    assert_identity(SOURCE)


def test_vertex_collectors_see_every_vertex_of_their_kind() -> None:
    seen: list[str] = []

    def collect(view: SchemaView, vid: str) -> list[Edit]:
        seen.append(view.text(view.fields(vid, "names")[0]))
        return []

    _migrate(Feature(name="spy", vertex_collectors={"object_decl": collect}))
    assert seen == ["Axis", "B"]


def test_a_rewrite_applies_and_is_validated_at_the_target() -> None:
    assert _migrate(_rename_first_object("Index")) == SOURCE.replace(
        b"object Axis", b"object Index"
    )


def test_released_source_must_parse_at_the_source_revision() -> None:
    with pytest.raises(MigrationError, match="does not parse under v0.72.0"):
        _migrate(source=b"object : FinSet 2\n")


def test_output_must_parse_at_the_target_revision() -> None:
    with pytest.raises(MigrationError, match="migration output does not parse"):
        _migrate(_rename_first_object("Axis Axis"))


def test_introduced_trailing_whitespace_is_refused() -> None:
    def collect(view: SchemaView) -> list[Edit]:
        end = view.span(_first(view, "object_decl"))[1] - 1
        return [insert_at(end, " ")]

    with pytest.raises(MigrationError, match="line 1 of the migration output ends"):
        _migrate(Feature(name="spaces", file_collectors=(collect,)))


def test_edits_past_the_source_are_refused() -> None:
    def collect(view: SchemaView) -> list[Edit]:
        return [insert_at(len(view.source) + 1, "x")]

    with pytest.raises(MigrationError, match="past the end"):
        _migrate(Feature(name="far", file_collectors=(collect,)))


def _fixed(name: str, *edits: Edit) -> Feature:
    def collect(view: SchemaView) -> list[Edit]:
        del view
        return list(edits)

    return Feature(name=name, file_collectors=(collect,))


@pytest.mark.parametrize(
    ("left", "right"),
    [
        (
            Edit(start=7, end=11, replacement="A"),
            Edit(start=9, end=12, replacement="B"),
        ),
        (
            Edit(start=7, end=11, replacement="A"),
            Edit(start=7, end=11, replacement="A"),
        ),
        (Edit(start=7, end=7, replacement="A"), Edit(start=7, end=7, replacement="B")),
        (Edit(start=7, end=11, replacement="A"), Edit(start=9, end=9, replacement="B")),
        (
            Edit(start=0, end=23, replacement=SOURCE[:23].decode()),
            Edit(start=7, end=11, replacement="Index"),
        ),
    ],
    ids=[
        "intersecting",
        "identical",
        "same-insertion-point",
        "insert-inside",
        "nested",
    ],
)
def test_overlapping_edits_from_two_features_are_refused(
    left: Edit, right: Edit
) -> None:
    with pytest.raises(MigrationError, match="features 'a' and 'b' overlap"):
        _migrate(_fixed("a", left), _fixed("b", right))


def test_overlap_within_one_feature_is_refused() -> None:
    edits = (
        Edit(start=7, end=9, replacement="Ix"),
        Edit(start=8, end=11, replacement="s"),
    )
    with pytest.raises(MigrationError, match="features 'a' and 'a' overlap"):
        _migrate(_fixed("a", *edits))


def test_adjacent_edits_and_boundary_insertions_compose() -> None:
    output = _migrate(
        _fixed("a", Edit(start=7, end=9, replacement="In")),
        _fixed("b", Edit(start=9, end=11, replacement="dex")),
        _fixed("c", insert_at(11, "es")),
    )
    assert output.startswith(b"object Indexes : FinSet 2\n")


def test_refusal_reports_line_and_character_column() -> None:
    assert line_column("ab\n# déjà vu\n".encode(), len("ab\n# déjà".encode())) == (2, 7)
    source = b"# header\nobject Axis : FinSet 2\nobject B : FinSet 3\n"
    view = SchemaView(parse_validated_source("v0.72.0", source), source)
    error = refusal(view, source.index(b"B :"), "objects named B are cut", "C")
    assert str(error) == "line 3, column 8: objects named B are cut; write C instead"

    def collect(view: SchemaView) -> list[Edit]:
        raise refusal(view, view.source.index(b"FinSet 3"), "cut", "FinSet 4")

    with pytest.raises(MigrationError) as raised:
        _migrate(Feature(name="cut", file_collectors=(collect,)), source=source)
    assert str(raised.value) == "line 3, column 12: cut; write FinSet 4 instead"


def test_token_edit_finds_only_the_productions_own_tokens() -> None:
    view = SchemaView(parse_validated_source("v0.72.0", SOURCE), SOURCE)
    decl = _first(view, "object_decl")
    assert token_edit(view, decl, "object", "obj") == Edit(
        start=0, end=6, replacement="obj"
    )
    assert token_edit(view, decl, ":", "=") == Edit(start=12, end=13, replacement="=")
    with pytest.raises(MigrationError, match="has no token 'Axis'"):
        token_edit(view, decl, "Axis", "Index")


def test_rename_identifiers_skips_comments_and_refuses_merges() -> None:
    view = SchemaView(parse_validated_source("v0.72.0", SOURCE), SOURCE)
    edits = rename_identifiers(view, {"Axis": "Index"})
    assert edits == [Edit(start=7, end=11, replacement="Index")]
    with pytest.raises(MigrationError, match="line 3, column 8: the name 'B'"):
        rename_identifiers(view, {"Axis": "B"})


def test_tree_signature_distinguishes_reshaped_trees() -> None:
    schema = parse_validated_source("v0.72.0", SOURCE)
    other = parse_validated_source("v0.72.0", SOURCE.replace(b"FinSet 3", b"FinSet 30"))
    assert tree_signature(schema) != tree_signature(other)
    renamed = tree_signature(schema, {"object_decl": "object_declaration"})
    assert renamed != tree_signature(schema)


def test_keyword_declarations_are_validated() -> None:
    with pytest.raises(dx.ValidationError, match="needs an identifier"):
        Keyword(word="record", policy="reserved")
    with pytest.raises(dx.ValidationError, match="takes no rename"):
        Keyword(word="record", policy="contextual", rename_to="record_")
    with pytest.raises(dx.ValidationError, match="renames to itself"):
        Keyword(word="record", policy="reserved", rename_to="record")


def test_reserved_keywords_rename_released_identifiers() -> None:
    keyword = Keyword(word="Axis", policy="reserved", rename_to="Axis_")
    output = _migrate(Feature(name="axis", keywords=(keyword,)))
    assert output.startswith(b"object Axis_ : FinSet 2\n# Axis stays in comments\n")


def test_feature_case_names_must_be_distinct() -> None:
    probe = IdentityProbe(name="p", source=SOURCE)
    with pytest.raises(dx.ValidationError, match="repeats probe names"):
        Feature(name="f", probes=(probe, probe))
    with pytest.raises(dx.ValidationError, match="not a module name"):
        Feature(name="Bad-Name")


def _package(tmp_path: Path, name: str, modules: dict[str, str]) -> list[str]:
    root = tmp_path / name
    root.mkdir()
    (root / "__init__.py").write_text("")
    for module, body in modules.items():
        (root / f"{module}.py").write_text(textwrap.dedent(body))
    return [str(root)]


_FEATURE_MODULE = """
from quivers.cli.migrations._features import Feature
FEATURE = Feature(name={name!r})
"""


def test_discovery_loads_public_modules_in_name_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(tmp_path))
    path = _package(
        tmp_path,
        "hop_order",
        {
            "zeta": _FEATURE_MODULE.format(name="zeta"),
            "alpha": _FEATURE_MODULE.format(name="alpha"),
            "_helpers": "VALUE = 1\n",
        },
    )
    try:
        features = discover_features("hop_order", path)
    finally:
        for key in [key for key in sys.modules if key.startswith("hop_order")]:
            del sys.modules[key]
    assert [feature.name for feature in features] == ["alpha", "zeta"]


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("VALUE = 1\n", "must define FEATURE"),
        (_FEATURE_MODULE.format(name="other"), "name it after its module"),
    ],
    ids=["missing", "misnamed"],
)
def test_discovery_rejects_malformed_feature_modules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, body: str, message: str
) -> None:
    package = f"hop_bad_{len(message)}"
    monkeypatch.syspath_prepend(str(tmp_path))
    path = _package(tmp_path, package, {"broken": body})
    try:
        with pytest.raises(MigrationError, match=message):
            discover_features(package, path)
    finally:
        for key in [key for key in sys.modules if key.startswith(package)]:
            del sys.modules[key]


# ---------------------------------------------------------------------------
# Every case the features declare
# ---------------------------------------------------------------------------


def _failures(checks: list[tuple[str, Callable[[], None]]]) -> list[str]:
    failures: list[str] = []
    for label, check in checks:
        try:
            check()
        except (AssertionError, MigrationError, ValueError) as error:
            failures.append(f"{label}: {type(error).__name__}: {error}")
    return failures


def test_every_identity_probe_keeps_its_bytes_and_tree() -> None:
    checks: list[tuple[str, Callable[[], None]]] = []
    for feature in release.FEATURES:
        for probe in feature.probes:
            label = f"{feature.name}.{probe.name}"
            if probe.reshaped:

                def check(probe: IdentityProbe = probe) -> None:
                    parse_at(release.SOURCE_REVISION, probe.source)
                    parse_at(release.TARGET_REVISION, probe.source)
                    assert migrate_release(probe.source) == probe.source

            else:

                def check(probe: IdentityProbe = probe) -> None:
                    assert_identity(probe.source, renamed_kinds=probe.renamed_kinds)

            checks.append((label, check))
    assert not _failures(checks), "\n".join(_failures(checks))


def test_every_rewrite_example_migrates_exactly() -> None:
    checks: list[tuple[str, Callable[[], None]]] = []
    for feature in release.FEATURES:
        for example in feature.rewrites:

            def check(example: RewriteExample = example) -> None:
                assert_migrates(example.source, example.expected)

            checks.append((f"{feature.name}.{example.name}", check))
    assert not _failures(checks), "\n".join(_failures(checks))


def test_every_cut_is_refused_with_its_location_and_replacement() -> None:
    checks: list[tuple[str, Callable[[], None]]] = []
    for feature in release.FEATURES:
        for cut in feature.cuts:

            def check(cut: Cut = cut) -> None:
                assert_refused(
                    cut.source,
                    line=cut.line,
                    column=cut.column,
                    contains=cut.replacement,
                )

            checks.append((f"{feature.name}.{cut.name}", check))
    assert not _failures(checks), "\n".join(_failures(checks))


def _identifier_texts(revision: str, source: bytes) -> set[str]:
    schema = parse_at(revision, source)
    view = SchemaView(schema, source)
    return {
        view.text(vertex.id)
        for vertex in schema.vertices
        if is_identifier_kind(vertex.kind)
    }


def test_every_keyword_is_justified_by_a_probe_or_a_rename() -> None:
    problems: list[str] = []
    for feature in release.FEATURES:
        for keyword in feature.keywords:
            label = f"{feature.name}.{keyword.word}"
            if keyword.policy == "contextual":
                proven = any(
                    keyword.word in _identifier_texts(release.SOURCE_REVISION, p.source)
                    and keyword.word
                    in _identifier_texts(release.TARGET_REVISION, p.source)
                    for p in feature.probes
                )
                if not proven:
                    problems.append(
                        f"{label}: no probe uses {keyword.word!r} as an identifier "
                        "at both revisions"
                    )
            elif not any(
                keyword.word in _identifier_texts(release.SOURCE_REVISION, e.source)
                and keyword.rename_to
                in _identifier_texts(release.TARGET_REVISION, e.expected)
                for e in feature.rewrites
            ):
                problems.append(
                    f"{label}: no rewrite example renames {keyword.word!r} to "
                    f"{keyword.rename_to!r}"
                )
    assert not problems, "\n".join(problems)


def test_every_keyword_is_declared_once_across_features() -> None:
    owners: dict[str, list[str]] = {}
    for feature in release.FEATURES:
        for keyword in feature.keywords:
            owners.setdefault(keyword.word, []).append(feature.name)
    shared = {word: names for word, names in owners.items() if len(names) > 1}
    assert not shared, f"keywords declared by several features: {shared}"


def _case_files() -> list[tuple[str, Path, Path]]:
    if not CASES.is_dir():
        return []
    known = {feature.name for feature in release.FEATURES}
    cases: list[tuple[str, Path, Path]] = []
    for before in sorted(CASES.glob("*/*.before")):
        feature = before.parent.name
        assert feature in known, f"{before} names no feature of the hop"
        after = before.with_suffix(".after")
        assert after.is_file(), f"{before} has no {after.name}"
        cases.append((feature, before, after))
    return cases


def test_every_case_file_migrates_exactly() -> None:
    checks: list[tuple[str, Callable[[], None]]] = []
    for feature, before, after in _case_files():

        def check(before: Path = before, after: Path = after) -> None:
            assert_migrates(before.read_bytes(), after.read_bytes())

        checks.append((f"{feature}/{before.name}", check))
    assert not _failures(checks), "\n".join(_failures(checks))


def test_open_release_preserves_a_program_cell_scan() -> None:
    """The stacked scan replay contract requires no change to QVR source."""
    loops = next(feature for feature in open_hop.FEATURES if feature.name == "loops")
    probe = next(item for item in loops.probes if item.name == "program-cell-scan")
    before = parse_at(open_hop.SOURCE_REVISION, probe.source)
    after = parse_at(open_hop.TARGET_REVISION, probe.source)
    assert tree_signature(before) == tree_signature(after)
    assert open_hop.migrate(probe.source) == probe.source


def test_release_hop_targets_the_frozen_grammar() -> None:
    open_release = (open_hop.SOURCE_REVISION, open_hop.TARGET_REVISION)
    assert open_release == ("v0.89.0", "v0.90.0")
    assert MIGRATORS[open_release] is open_hop.migrate
    assert COVERAGE[open_release] == open_hop.SOURCE_RULE_COVERAGE
    assert open_release not in IDENTITY_PAIRS
