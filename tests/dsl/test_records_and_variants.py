"""Records, variants, rows, and first-class cases in QVR source.

Each form is run on the reference machine, whose value the test states by
hand, and each check the elaboration adds is shown to reject the source it
exists for, with the diagnostic naming the culprit. Principal types are
checked for projection, extension, restriction, and concatenation.
"""

from __future__ import annotations

import pytest
import torch

from quivers.dsl import Compiler, parse
from quivers.qiec.module import QiecModule
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.dsl.row_inference import InferenceError, expression_of, principal_type
from quivers.qiec import run_named


def _module(source: str) -> QiecModule:
    """The checked module of a source."""
    compiler = Compiler(parse(source), module_name="rows", file_path="rows.qvr")
    module = compiler.qiec_module
    assert module is not None
    return module


def _run(source: str, entry: str = "main") -> float:
    """The value an entry returns on the reference machine."""
    value = run_named(_module(source), entry).value
    assert isinstance(value, torch.Tensor | int | float)
    return float(value)


def _refused(source: str) -> QiecDiagnosticError:
    """The diagnostic a source is refused with."""
    with pytest.raises(QiecDiagnosticError) as raised:
        _module(source)
    return raised.value


# ---------------------------------------------------------------------------
# records
# ---------------------------------------------------------------------------


RECORDS = """
record WorldModel {facts : Real, prior : Real}

define main() : Real !{} =
    let w : WorldModel = {facts = 2.0, prior = 0.25}
    let wider = {w with weight = 3.0}
    let narrow = wider \\ facts
    let both = {a = 10.0} ++ narrow
    return w.prior + wider.weight + narrow.prior + both.a
"""


def test_record_operations_run_on_the_reference_machine() -> None:
    assert _run(RECORDS) == pytest.approx(0.25 + 3.0 + 0.25 + 10.0, rel=1e-12)


def test_a_family_holds_record_and_variant_fields() -> None:
    source = """
record Reading {value : Int}

family Result : Type
    constructor Single : Reading -> Result
    constructor Choice : <found : {value : Int}, missing> -> Result

define read(result : Result) : Int !{} =
    case result
        Single(row) =>
            return row.value
        Choice(choice) =>
            case choice
                found(row) =>
                    return row.value
                missing =>
                    return 0

define main() : Int !{} =
    let first <- read(Single({value = 3}))
    let second <- read(Choice(<found = {value = 7}>))
    return first + second
"""
    assert _run(source) == 10


def test_nested_family_arguments_can_be_records_and_variants() -> None:
    source = """
family Box[A : Type] : Type
    constructor Box : A -> Box[A]

family Entry : Type
    constructor Reading : Box[{value : Int}] -> Entry
    constructor Choice : Box[<found : Int, missing>] -> Entry

define read(entry : Entry) : Int !{} =
    case entry
        Reading(Box(row)) =>
            return row.value
        Choice(Box(choice)) =>
            case choice
                found(n) =>
                    return n
                missing =>
                    return 0

define main() : Int !{} =
    let first <- read(Reading(Box({value = 3})))
    let second <- read(Choice(Box(<found = 7>)))
    return first + second
"""
    assert _run(source) == 10


def test_a_record_repeating_a_field_is_refused() -> None:
    error = _refused(
        "define main() : Real !{} =\n    let w = {a = 1.0, a = 2.0}\n    return w.a\n"
    )
    assert "repeats the field(s) a" in error.message


def test_reading_a_missing_field_is_refused() -> None:
    error = _refused(
        "define main() : Real !{} =\n    let w = {a = 1.0}\n    return w.b\n"
    )
    assert "has no field 'b'" in error.message


def test_extending_a_record_by_a_field_it_has_is_refused() -> None:
    error = _refused(
        "define main() : Real !{} =\n"
        "    let w = {a = 1.0}\n"
        "    let v = {w with a = 2.0}\n"
        "    return v.a\n"
    )
    assert "already has the field(s) a" in error.message
    assert error.code == "qiec-row-overlap"


def test_concatenating_records_that_share_a_label_names_it() -> None:
    error = _refused(
        "define main() : Real !{} =\n"
        "    let both = {a = 1.0, b = 2.0} ++ {b = 3.0, c = 4.0}\n"
        "    return both.a\n"
    )
    assert error.code == "qiec-row-overlap"
    assert "both have the label(s) b" in error.message


def test_removing_a_field_the_record_lacks_is_refused() -> None:
    error = _refused(
        "define main() : Real !{} =\n    let w = {a = 1.0}\n    let v = w \\ b\n    return 0.0\n"
    )
    assert "has no field 'b'" in error.message


def test_a_parameterized_record_declaration_names_a_row() -> None:
    source = """
record Weighted[r : Row] {weight : Real | r}

define total(x : Weighted[{bias : Real}]) : Real !{} =
    return x.weight + x.bias

define main() : Real !{} =
    let t <- total({weight = 2.0, bias = 0.5})
    return t
"""
    assert _run(source) == pytest.approx(2.5, rel=1e-12)


DEFAULTS = """
record Opts {a : Int, b : Real = 0.5, c : Int = 3}

define three() : Opts !{} =
    return {a = 1}

define get(o : Opts) : Real !{} =
    return o.b + o.c

define main() : Real !{} =
    let o <- three()
    let given <- get({a = 2, c = 7, b = 0.25})
    let partial <- get({a = 2, c = 10})
    let first <- get(o)
    return first + 100.0 * given + 10000.0 * partial
"""


def test_a_record_value_may_omit_the_fields_its_declaration_defaults() -> None:
    first, given, partial = 0.5 + 3, 0.25 + 7, 0.5 + 10
    assert _run(DEFAULTS) == pytest.approx(
        first + 100.0 * given + 10000.0 * partial, rel=1e-12
    )


def test_a_parameterized_record_defaults_at_every_instance() -> None:
    source = """
record Tagged[r : Row] {tag : Int, weight : Real = 0.5 | r}

define make() : Tagged[{z : Real}] !{} =
    return {tag = 1, z = 4.0}

define main() : Real !{} =
    let t <- make()
    return t.weight + t.z
"""
    assert _run(source) == pytest.approx(4.5, rel=1e-12)


def test_omitting_a_field_without_a_default_is_refused() -> None:
    error = _refused(
        """
record Opts {a : Int, b : Real = 0.5}

define main() : Opts !{} =
    return {b = 1.0}
"""
    )
    assert "{a : Int, b : Real}" in str(error)


def test_a_value_with_a_field_outside_the_type_is_not_completed() -> None:
    error = _refused(
        """
record Opts {a : Int, b : Real = 0.5}

define main() : Opts !{} =
    return {a = 1, z = 2}
"""
    )
    assert "z : Int" in str(error)


def test_a_default_of_the_wrong_type_is_refused() -> None:
    error = _refused(
        """
record Opts {a : Int, b : Int = 0.5}

define main() : Opts !{} =
    return {a = 1}
"""
    )
    assert "default of field 'b'" in str(error) and "Real" in str(error)


def test_a_default_reading_a_local_is_refused() -> None:
    error = _refused(
        """
record Opts {a : Int, b : Real = x}

define main() : Opts !{} =
    return {a = 1}
"""
    )
    assert "'x'" in str(error)


def test_a_default_outside_a_record_declaration_is_refused() -> None:
    error = _refused(
        """
define main(o : {a : Int = 1}) : Int !{} =
    return o.a
"""
    )
    assert "outside a record declaration" in str(error)


def test_declarations_of_one_type_with_different_defaults_are_ambiguous() -> None:
    source = """
record Opts {a : Int, b : Real = 0.5}
record Other {a : Int, b : Real = DEFAULT}

define main() : Opts !{} =
    return {a = 1}
"""
    error = _refused(source.replace("DEFAULT", "0.25"))
    assert "Opts, Other" in str(error) and "different field defaults" in str(error)
    # the same defaults under two names are one completion
    value = run_named(_module(source.replace("DEFAULT", "0.5")), "main").value
    assert float(value.values[1]) == 0.5


def test_a_record_declaration_cannot_reuse_a_family_name() -> None:
    error = _refused(
        "family Box : Type\n    constructor Box_of : Real -> Box\n\nrecord Box {a : Real}\n"
    )
    assert "already declared" in error.message


# ---------------------------------------------------------------------------
# row polymorphism, predicates, and inferred row arguments
# ---------------------------------------------------------------------------


ROW_POLYMORPHIC = """
define get_prior[r : Row](x : {prior : Real | r}) : Real !{} =
    return x.prior

define merge[r : Row, s : Row, t : Row, r ++ s ~ t](x : {| r}, y : {| s}) : {| t} !{} =
    return x ++ y

define main() : Real !{} =
    let a <- get_prior({prior = 0.5, facts = 1.0})
    let b <- get_prior[{facts : Real, count : Int}]({prior = 2.0, facts = 0.0, count = 3})
    let c <- get_prior({prior = 4.0})
    let m <- merge({u = 10.0}, {v = 20.0})
    return a + b + c + m.u + m.v
"""


def test_a_row_polymorphic_computation_runs_at_several_rows() -> None:
    assert _run(ROW_POLYMORPHIC) == pytest.approx(0.5 + 2.0 + 4.0 + 30.0, rel=1e-12)


def test_a_call_whose_rows_do_not_combine_is_refused_with_the_labels() -> None:
    error = _refused(
        ROW_POLYMORPHIC.replace(
            "merge({u = 10.0}, {v = 20.0})", "merge({u = 10.0}, {u = 20.0})"
        )
    )
    assert error.code == "qiec-row-overlap"
    assert "u" in error.message


def test_a_body_may_not_combine_rows_its_predicates_do_not_relate() -> None:
    error = _refused(
        "define merge[r : Row, s : Row, t : Row](x : {| r}, y : {| s}) : {| t} !{} =\n"
        "    return x ++ y\n"
    )
    assert "state the combination" in error.message


def test_a_row_binder_needs_a_row_argument() -> None:
    error = _refused(
        "define get_prior[r : Row](x : {prior : Real | r}) : Real !{} =\n"
        "    return x.prior\n\n"
        "define main() : Real !{} =\n"
        "    let a <- get_prior[Real]({prior = 0.5})\n"
        "    return a\n"
    )
    assert "row binder" in error.message


def test_a_tail_that_is_not_a_row_binder_is_refused() -> None:
    error = _refused(
        "define f[A : Type](x : {prior : Real | A}) : Real !{} =\n    return x.prior\n"
    )
    assert "not a row binder" in error.message


# ---------------------------------------------------------------------------
# variants and first-class cases
# ---------------------------------------------------------------------------


SCORER = """
define base_score() : <event, slider : Real * Real> -> Real !{} =
    return case { event => 0.0, slider(p) => p[0] + p[1] }

define extended_score() : <event, slider : Real * Real, graded : Real> -> Real !{} =
    let score <- base_score()
    return score ++ case { graded(g) => 10.0 * g }

define main() : Real !{} =
    let score <- extended_score()
    let a <- score(<slider = (0.25, 0.5)>)
    let b <- score(<graded = 0.3>)
    let c <- score(<event>)
    return a + b + c
"""


def test_a_downstream_case_extends_a_scorer_it_does_not_edit() -> None:
    assert _run(SCORER) == pytest.approx(0.75 + 3.0 + 0.0, rel=1e-12)


def test_joining_cases_on_a_shared_alternative_is_refused() -> None:
    error = _refused(SCORER.replace("graded(g) => 10.0 * g", "event => 1.0"))
    assert error.code == "qiec-row-overlap"
    assert "event" in error.message


def test_a_case_function_missing_an_alternative_is_refused() -> None:
    error = _refused(
        "define f() : <a, b> -> Real !{} =\n    return case { a => 1.0 }\n"
    )
    assert "misses b" in error.message


def test_an_injection_into_a_variant_lacking_its_label_is_refused() -> None:
    error = _refused("define f() : <a, b> !{} =\n    return <c>\n")
    assert "no alternative 'c'" in error.message


def test_a_narrow_variant_widens_where_a_wider_one_is_expected() -> None:
    source = """
define score(v : <event, slider : Real>) : Real !{} =
    case v
        event =>
            return 1.0
        slider(s) =>
            return s

define main() : Real !{} =
    let e = <event>
    let a <- score(e)
    let b <- score(<slider = 2.5>)
    return a + b
"""
    assert _run(source) == pytest.approx(3.5, rel=1e-12)


def test_variant_and_record_patterns_match_through_the_case_statement() -> None:
    source = """
define score(v : <event, slider : Real * Real>) : Real !{} =
    case v
        event =>
            return 0.0
        slider(p) =>
            return p[0] * p[1]

define weights(w : {facts : Real, prior : Real}) : Real !{} =
    let {prior = p, facts = f} = w
    return p - f

define main() : Real !{} =
    let a <- score(<slider = (2.0, 3.0)>)
    let b <- weights({facts = 1.0, prior = 4.0})
    return a + b
"""
    assert _run(source) == pytest.approx(6.0 + 3.0, rel=1e-12)


# ---------------------------------------------------------------------------
# principal types
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("expression", "scheme"),
    [
        ("x -> x.prior", "forall a r. {prior : a | r} -> a"),
        ("x -> {x with weight = 1.0}", "forall r. {| r} -> {weight : Real | r}"),
        ("x -> x \\ weight", "forall a r. {weight : a | r} -> {| r}"),
        (
            "x -> y -> (x \\ a) ++ (y \\ b)",
            "forall a r b s t. r ++ s ~ t => {a : a | r} -> {b : b | s} -> {| t}",
        ),
        (
            "s -> s ++ case { graded(g) => g }",
            "forall r a. (<| r> -> a) -> <graded : a | r> -> a",
        ),
        (
            "case { event => 0.0 } ++ case { slider(s) => s }",
            "<event, slider : Real> -> Real",
        ),
        ("<slider = 2.0>", "forall r. <slider : Real | r>"),
        ("f -> x -> f(f(x))", "forall a. (a -> a) -> a -> a"),
    ],
)
def test_principal_types(expression: str, scheme: str) -> None:
    assert principal_type(expression_of(expression)).render() == scheme


@pytest.mark.parametrize(
    "expression",
    [
        "{a = 1} ++ {a = 2}",
        "x -> {x with a = 1} ++ {a = 2}",
        "case { a => 1 } ++ case { a => 2 }",
    ],
)
def test_inference_rejects_concatenations_that_name_one_label_twice(
    expression: str,
) -> None:
    with pytest.raises(InferenceError, match="both have the label"):
        principal_type(expression_of(expression))


def test_a_monomorphic_principal_type_types_an_unannotated_function() -> None:
    source = """
define main() : Real !{} =
    let w = {prior = 0.5}
    let read = case { a(x) => x + w.prior, b => 0.0 }
    let y <- read(<a = 2.0>)
    return y
"""
    assert _run(source) == pytest.approx(2.5, rel=1e-12)


def test_a_polymorphic_function_without_a_known_type_names_its_scheme() -> None:
    error = _refused(
        "define main() : Real !{} =\n    let f = (x -> x.prior)\n    return 0.0\n".replace(
            "(x -> x.prior)", "{g = x -> x.prior}"
        )
    )
    assert "forall a r" in error.message


def test_records_hold_tensors() -> None:
    source = """
define main() : Real !{} =
    let w = {weights = [1.0, 2.0, 3.0], bias = 0.5}
    return w.weights[1] + w.bias
"""
    assert _run(source) == pytest.approx(2.5, rel=1e-12)
