"""Tests for the panproto protocol of a compiled program and Schema extraction.

For every example program, compile to populate the resolution environment,
extract the corresponding :class:`panproto.Schema`, and assert it validates
against :data:`~quivers.dsl.program_theory.QVR_PROGRAM_PROTOCOL`. Then
spot-check that ``diff_program_schemas`` produces a non-trivial diff
between two structurally distinct example programs (sanity that the
extracted schemas carry enough structure to be diffable).
"""

import hashlib
import json
from pathlib import Path

import panproto
import pytest

from quivers.categorical.monoidal import EmptySet
from quivers.continuous.spaces import (
    Ball,
    CholeskyFactor,
    ComplexEuclidean,
    ContinuousSpace,
    Correlation,
    Covariance,
    Diagonal,
    Euclidean,
    HermitianCovariance,
    LowerTriangular,
    OpenSimplex,
    Orthogonal,
    PositiveReals,
    ProductSpace,
    Simplex,
    Sphere,
    Stiefel,
)
from quivers.core.objects import (
    CoproductSet,
    EnumSet,
    FinSet,
    FreeMonoid,
    FreeResiduated,
    ProductSet,
    SetObject,
    StringSet,
    ValueSet,
)
from quivers.dsl.compiler import Compiler
from quivers.dsl.parser import parse
from quivers.dsl.program_theory import (
    QVR_PROGRAM_PROTOCOL,
    _SchemaWriter,
    diff_program_schemas,
    extract_program_schema,
)
from quivers.qiec.serialization import JsonValue
from tests._gallery import gallery_module, gallery_root, gallery_stems


EXAMPLE_PATHS = [gallery_root(stem) for stem in gallery_stems()]


def _compile_to_env(path: Path) -> Compiler:
    """Interpret the program with its imports and run
    :meth:`Compiler.compile_env` to populate the resolved
    object/space/morphism dictionaries."""
    compiler = Compiler(gallery_module(path.stem))
    compiler.compile_env()
    return compiler


@pytest.mark.parametrize("path", EXAMPLE_PATHS, ids=[p.stem for p in EXAMPLE_PATHS])
def test_program_schema_validates(path: Path) -> None:
    """Every example produces a Schema that validates against its protocol."""
    compiler = _compile_to_env(path)
    schema = extract_program_schema(compiler)
    assert schema.protocol == QVR_PROGRAM_PROTOCOL.name
    schema.validate(QVR_PROGRAM_PROTOCOL)


@pytest.mark.parametrize("path", EXAMPLE_PATHS, ids=[p.stem for p in EXAMPLE_PATHS])
def test_program_schema_has_root(path: Path) -> None:
    """Every extracted schema has the ``program`` root vertex."""
    compiler = _compile_to_env(path)
    schema = extract_program_schema(compiler)
    kinds = {v.kind for v in schema.vertices}
    assert "program" in kinds


def test_program_schema_object_decls_for_hmm() -> None:
    """hmm.qvr's object declarations appear as object_decl vertices
    with the right names and bind to finset vertices.

    The two finite objects play different roles, and the schema
    carries both: `State` is the hidden chain's support and `Symbol`
    the alphabet an emission draws from. `StateProbs` is the real
    vector the program returns, so it binds a euclidean vertex rather
    than a finset one.
    """
    compiler = _compile_to_env(gallery_root("hmm"))
    schema = extract_program_schema(compiler)

    object_decl_ids = [v.id for v in schema.vertices if v.kind == "object_decl"]
    decl_names = []
    for vid in object_decl_ids:
        for c in schema.constraints_for(vid):
            if c.sort == "name":
                decl_names.append(c.value)
    assert set(decl_names) == {"State", "Symbol"}

    finset_ids = [v.id for v in schema.vertices if v.kind == "finset"]
    finset_props = []
    for fid in finset_ids:
        props = {c.sort: c.value for c in schema.constraints_for(fid)}
        finset_props.append(props)
    cardinalities = sorted(int(p["cardinality"]) for p in finset_props)
    assert cardinalities == [2, 4]


def test_output_decl_recorded_for_hmm() -> None:
    """The compiler's output expression surfaces as an output_decl vertex."""
    compiler = _compile_to_env(gallery_root("hmm"))
    schema = extract_program_schema(compiler)
    output_ids = [v.id for v in schema.vertices if v.kind == "output_decl"]
    assert len(output_ids) == 1, "expected exactly one output_decl"
    output_constraints = {
        c.sort: c.value for c in schema.constraints_for(output_ids[0])
    }
    # hmm.qvr's first export (`export hmm`) is the module's output
    # entry point; it resolves to ExprIdent(name='hmm').
    assert output_constraints["name"] == "hmm"
    # the program -> output_decl edge with kind 'output' is present
    output_edges = [
        e for e in schema.edges if e.src == "program" and e.kind == "output"
    ]
    assert len(output_edges) == 1
    assert output_edges[0].tgt == output_ids[0]


def test_diff_distinguishes_distinct_programs() -> None:
    """panproto.diff_schemas produces a non-trivial diff between two
    structurally distinct example programs."""
    compiler_a = _compile_to_env(gallery_root("hmm"))
    compiler_b = _compile_to_env(gallery_root("pcfg"))
    schema_a = extract_program_schema(compiler_a)
    schema_b = extract_program_schema(compiler_b)

    diff = panproto.diff_schemas(schema_a, schema_b).to_dict()
    # The two declare different objects (State/Symbol against N/T) and
    # different morphisms.
    assert diff["added_vertices"] or diff["removed_vertices"]


def test_identical_compilation_produces_equal_schemas() -> None:
    """Compiling the same .qvr file twice yields identical Schemas."""
    a = extract_program_schema(_compile_to_env(gallery_root("hmm")))
    b = extract_program_schema(_compile_to_env(gallery_root("hmm")))
    diff = panproto.diff_schemas(a, b).to_dict()
    # vertex/edge counts should match; vertex IDs are deterministic in the
    # extractor (object_decl::Name, then sequential numeric suffixes for the
    # set-object subtrees) so the schemas should be structurally identical.
    assert a.vertex_count == b.vertex_count
    assert a.edge_count == b.edge_count
    assert diff["added_vertices"] == []
    assert diff["removed_vertices"] == []


PROGRAM_ONLY = """\
object Trial : FinSet 6
object Rate : Real 1

program coin : Trial -> Rate
    let theta <- sample Beta(concentration1=2.0, concentration0=2.0)
    observe y : Trial <- Bernoulli(probs=theta)
    return theta
export coin
"""

MIXED = """\
object Obs : FinSet 4

define shift(x : Real, by : Real) : Real !{} =
    return x + by

define noisy(x : Real) : Real !{random} =
    let y <- perform random.sample[Real](site("noise"), Normal(loc=x, scale=0.1))
    return y

instance random : Random

object Values : Real 1

program prog : Obs -> Values
    let a <- sample Normal(loc=0.0, scale=1.0)
    let b <- shift(a, 2.0)
    let c <- noisy(b)
    observe y <- Normal(loc=c, scale=0.5)
    return c
export prog

define twice(y : Real) : Real !{random, score} =
    let first <- prog(y)
    let second <- prog(y)
    return first + second
"""


def _names(schema: panproto.Schema, kind: str) -> dict[str, str]:
    """Map every vertex of a kind to its ``name`` constraint."""
    names: dict[str, str] = {}
    for vertex in schema.vertices:
        if vertex.kind != kind:
            continue
        for constraint in schema.constraints_for(vertex.id):
            if constraint.sort == "name":
                names[vertex.id] = constraint.value
    return names


def _edges(schema: panproto.Schema, kind: str) -> set[tuple[str, str]]:
    """The source and target of every edge of a kind."""
    return {(edge.src, edge.tgt) for edge in schema.edges if edge.kind == kind}


def test_runtime_natural_restriction_survives_program_shape_extraction() -> None:
    compiler = Compiler(
        parse("""object Row : FinSet 1
object Out : Real 1
object Integers : Int

program model(count : Nat) : Row -> Integers
    return count
export model
""")
    )
    compiler.compile_env()
    schema = extract_program_schema(compiler)
    constraints = schema.constraints_for("program_entry::model/parameter::count")
    assert any(
        c.sort == "value_constraint" and c.value == "nonnegative" for c in constraints
    )


def test_program_only_module_yields_the_kernel_graph() -> None:
    """A module holding one program produces its computation, entry, sites,
    and the canonical instances the entry addresses."""
    compiler = Compiler(parse(PROGRAM_ONLY))
    compiler.compile_env()
    schema = extract_program_schema(compiler)
    schema.validate(QVR_PROGRAM_PROTOCOL)

    assert set(_names(schema, "computation_decl").values()) == {"coin"}
    assert set(_names(schema, "program_entry").values()) == {"coin"}
    assert set(_names(schema, "program_site").values()) == {"theta", "y"}
    assert set(_names(schema, "instance_decl").values()) == {"random", "score"}
    assert set(_names(schema, "effect_decl").values()) >= {"Random", "Score"}
    assert set(_names(schema, "program_parameter").values()) == {"y"}

    assert _edges(schema, "entry") == {("program", "program_entry::coin")}
    assert _edges(schema, "body") == {("program_entry::coin", "computation_decl::coin")}
    assert _edges(schema, "random") == {
        ("program_entry::coin", "instance_decl::random")
    }
    assert _edges(schema, "score") == {("program_entry::coin", "instance_decl::score")}
    assert _edges(schema, "performs") == {
        ("computation_decl::coin", "instance_decl::random"),
        ("computation_decl::coin", "instance_decl::score"),
    }
    assert _edges(schema, "row") == _edges(schema, "performs")
    sites = {
        name: {c.sort: c.value for c in schema.constraints_for(vid)}
        for vid, name in _names(schema, "program_site").items()
    }
    assert sites["theta"]["site_kind"] == "sample"
    assert sites["theta"]["family"] == "Beta"
    assert sites["y"]["site_kind"] == "observe"
    assert sites["y"]["family"] == "Bernoulli"
    assert sites["y"]["batch"] == "Trial:6"


def test_mixed_module_is_one_call_graph() -> None:
    """Computations and programs calling each other share one graph."""
    compiler = Compiler(parse(MIXED))
    schema = extract_program_schema(compiler)
    schema.validate(QVR_PROGRAM_PROTOCOL)

    assert set(_names(schema, "computation_decl").values()) == {
        "shift",
        "noisy",
        "prog",
        "twice",
    }
    assert _edges(schema, "calls") == {
        ("computation_decl::prog", "computation_decl::noisy"),
        ("computation_decl::prog", "computation_decl::shift"),
        ("computation_decl::twice", "computation_decl::prog"),
    }
    assert ("computation_decl::noisy", "instance_decl::random") in _edges(
        schema, "performs"
    )
    twice = {c.sort: c.value for c in schema.constraints_for("computation_decl::twice")}
    assert twice["type"] == "Real"
    parameters = _names(schema, "computation_parameter")
    assert parameters["computation_decl::shift/parameter::by"] == "by"


def test_diff_sees_a_changed_site() -> None:
    """Changing one site's family changes the extracted schema."""
    changed = PROGRAM_ONLY.replace("Bernoulli(probs=theta)", "Geometric(probs=theta)")
    first = Compiler(parse(PROGRAM_ONLY))
    second = Compiler(parse(changed))
    schema_a = extract_program_schema(first)
    schema_b = extract_program_schema(second)
    families_a = {
        c.value
        for c in schema_a.constraints_for("program_entry::coin/site::y")
        if c.sort == "family"
    }
    families_b = {
        c.value
        for c in schema_b.constraints_for("program_entry::coin/site::y")
        if c.sort == "family"
    }
    assert families_a == {"Bernoulli"}
    assert families_b == {"Geometric"}
    assert diff_program_schemas(schema_a, schema_b).to_dict() != (
        diff_program_schemas(schema_a, schema_a).to_dict()
    )


@pytest.mark.parametrize("protocol", ["qvr_program", "qvr_program_2", "qvr_program_3"])
def test_a_diff_between_two_wire_forms_is_refused(protocol: str) -> None:
    new = extract_program_schema(Compiler(parse(PROGRAM_ONLY)))
    stored = json.loads(new.to_json())
    stored["protocol"] = protocol
    old = panproto.Schema.from_json(json.dumps(stored))
    for first, second in ((old, new), (new, old)):
        with pytest.raises(ValueError, match="extract both schemas again") as refused:
            diff_program_schemas(first, second)
        assert repr(first.protocol) in str(refused.value)
        assert repr(second.protocol) in str(refused.value)
    assert diff_program_schemas(old, old).to_dict()["added_vertices"] == []


def test_a_stored_schema_of_one_wire_form_is_compared() -> None:
    new = extract_program_schema(Compiler(parse(PROGRAM_ONLY)))
    stored = panproto.Schema.from_json(new.to_json())
    assert diff_program_schemas(stored, new).to_dict() == (
        diff_program_schemas(new, new).to_dict()
    )


_A = FinSet(name="A", cardinality=2)
_B = FinSet(name="B", cardinality=3)
_WORDS = EnumSet(name="W", elements=("z", "a", "m"))

SAMPLES: tuple[SetObject | ContinuousSpace, ...] = (
    _A,
    _WORDS,
    ProductSet(components=(_A, _B, _A)),
    CoproductSet(components=(_B, _A)),
    FreeMonoid(generators=_B, max_length=2),
    StringSet(alphabet=_B),
    ValueSet(name="Shapes", type_name="Shape"),
    FreeResiduated(generators=_WORDS, depth=1, ops=("\\", "/")),
    EmptySet(),
    Euclidean(name="E", dim=2, low=-1.0, high=2.5),
    Euclidean(name="P", dim=6, plate_rows=2, intrinsic_shape=(2, 3)),
    Euclidean(name="O", dim=1, intrinsic_shape=()),
    ComplexEuclidean(name="C", dim=3),
    Simplex(name="S", dim=3),
    OpenSimplex(name="W"),
    PositiveReals(name="R", dim=2),
    CholeskyFactor(name="L", dim=2),
    ProductSpace(components=(Simplex(name="S", dim=3), Euclidean(name="E", dim=1), _A)),
    Sphere(name="U", dim=3),
    Ball(name="O", dim=2, radius=1.5),
    Covariance(name="V", dim=2),
    HermitianCovariance(name="H", dim=2),
    Correlation(name="K", dim=2),
    Orthogonal(name="Q", dim=2),
    Stiefel(name="F", rows=3, cols=2),
    LowerTriangular(name="T", dim=2),
    Diagonal(name="D", dim=2),
)

_ENTRIES = {
    "component": "components",
    "element": "elements",
    "op": "ops",
}
_WHOLE = {
    "cardinality",
    "max_length",
    "depth",
    "dim",
    "plate_rows",
    "rows",
    "cols",
}
_REAL = {"low", "high", "radius"}


def _written(value: SetObject | ContinuousSpace) -> tuple[panproto.Schema, str]:
    """The schema that holds one object or space, and its root vertex."""
    builder = QVR_PROGRAM_PROTOCOL.schema()
    root = _SchemaWriter(builder).write(value)
    return builder.build(), root


def _read(schema: panproto.Schema, vertex: str) -> SetObject | ContinuousSpace:
    """The object or space a vertex records, from its kind, edges and constraints."""
    recorded = schema.vertex(vertex)
    assert recorded is not None
    variants = {**SetObject.__variants__, **ContinuousSpace.__variants__}
    single: dict[
        str, SetObject | ContinuousSpace | str | int | float | tuple[int, ...]
    ] = {}
    several: dict[str, list[SetObject | ContinuousSpace | str | int]] = {}
    for item in schema.constraints_for(vertex):
        if item.sort in _WHOLE:
            read: str | int | float | tuple[int, ...] = int(item.value)
        elif item.sort == "counted":
            assert item.value in {"True", "False"}
            read = item.value == "True"
        elif item.sort in _REAL:
            read = float(item.value)
        elif item.sort == "intrinsic_shape":
            read = tuple(int(extent) for extent in item.value.split())
        else:
            read = item.value
        if item.sort in _ENTRIES:
            assert not isinstance(read, float | tuple)
            several.setdefault(_ENTRIES[item.sort], []).append(read)
        else:
            single[item.sort] = read
    edges = [edge for edge in schema.edges if edge.src == vertex]
    for edge in sorted(edges, key=lambda edge: int(edge.name or 0)):
        part = _read(schema, edge.tgt)
        if edge.kind in _ENTRIES:
            several.setdefault(_ENTRIES[edge.kind], []).append(part)
        else:
            single[edge.kind] = part
    value = variants[recorded.kind](
        **single, **{field: tuple(entries) for field, entries in several.items()}
    )
    assert isinstance(value, SetObject | ContinuousSpace)
    return value


def test_every_set_object_and_space_has_a_sample() -> None:
    kinds = {str(value.kind) for value in SAMPLES}
    variants = [*SetObject.__variants__, *ContinuousSpace.__variants__]
    assert kinds == {str(kind) for kind in variants}


@pytest.mark.parametrize("value", SAMPLES, ids=[f"{v.kind}" for v in SAMPLES])
def test_a_schema_records_every_field_of_an_object(
    value: SetObject | ContinuousSpace,
) -> None:
    schema, root = _written(value)
    schema.validate(QVR_PROGRAM_PROTOCOL)
    assert _read(schema, root) == value


def test_a_counted_value_set_retains_its_measure() -> None:
    value = ValueSet(name="Counts", type_name="Count", counted=True)
    schema, root = _written(value)
    schema.validate(QVR_PROGRAM_PROTOCOL)
    assert _read(schema, root) == value


def test_every_part_of_a_nested_object_has_its_own_vertex() -> None:
    value = CoproductSet(
        components=tuple(
            ProductSet(
                components=(
                    FinSet(name=f"L{index}", cardinality=index + 1),
                    FinSet(name=f"R{index}", cardinality=index + 2),
                )
            )
            for index in range(20)
        )
    )
    schema, root = _written(value)
    assert _read(schema, root) == value


def test_a_program_over_an_unbounded_type_and_a_complex_space_is_extracted() -> None:
    compiler = Compiler(
        parse("""object Row : FinSet 1
object Integers : Int
object Signal : Complex 3

program model(count : Nat) : Row -> Integers
    return count
export model
""")
    )
    compiler.compile_env()
    schema = extract_program_schema(compiler)
    schema.validate(QVR_PROGRAM_PROTOCOL)
    kinds = {vertex.kind for vertex in schema.vertices}
    assert {"value_set", "complex_euclidean"} <= kinds


# The form each protocol name stands for: a digest of the protocol and of the
# schema written for every sample. A new form takes a new name and a new entry.
WIRE_FORMS = {
    "qvr_program_2": "77bc472aff1fc6d0",
    "qvr_program_3": "06444f634c9f68af",
    "qvr_program_4": "da376cbef006151d",
}


def _wire_form() -> str:
    """A digest of the program protocol and of the schema of every sample."""
    protocol = QVR_PROGRAM_PROTOCOL.to_dict()
    written: list[JsonValue] = []
    for part in ("obj_kinds", "constraint_sorts", "edge_rules"):
        entries = protocol[part]
        assert isinstance(entries, list)
        written.append(sorted(entries, key=json.dumps))
    for value in SAMPLES:
        schema, _ = _written(value)
        fields = json.loads(schema.to_json())
        edges = [
            [edge["src"], edge["tgt"], edge["kind"], edge["name"]]
            for edge, _ in fields["edges"]
        ]
        written.append(
            {
                "vertices": {key: v["kind"] for key, v in fields["vertices"].items()},
                "edges": sorted(edges, key=json.dumps),
                "constraints": fields["constraints"],
            }
        )
    text = json.dumps(written, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def test_the_protocol_name_identifies_the_wire_form() -> None:
    assert WIRE_FORMS[QVR_PROGRAM_PROTOCOL.name] == _wire_form()
