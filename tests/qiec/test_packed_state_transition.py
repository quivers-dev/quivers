"""Check one nominal state operand per shared transition application."""

from fractions import Fraction
from hashlib import sha256
from itertools import product
import re

import pytest

from quivers.dsl import Compiler, parse
from quivers.qiec import (
    EMPTY_ROW,
    REAL,
    ApplyPure,
    Bind,
    Call,
    CheckContext,
    Case,
    ComputationId,
    ComputationType,
    ConstructorId,
    ConstructorValue,
    DischargedModule,
    EvaluationError,
    Evaluator,
    ExactJvp,
    FamilyId,
    If,
    KernelError,
    KernelRegistry,
    LiteralValue,
    Local,
    NamedComputation,
    Projection,
    Return,
    RuntimeConfiguration,
    RuntimeSelection,
    TypeApplication,
    Var,
    discharge_module,
    dumps,
    exact_jvp,
    infer_value,
    loads,
    run_named,
    sampleable_type,
    validate_module,
)
from quivers.qiec.builtins import SCORE_ADD
from quivers.qiec.discharge import _subterms
from quivers.qiec.evaluator import RuntimeConstructor
from quivers.transpile import UnsupportedConstruct, project_for_target, transpile


def _state_names(width):
    return tuple(f"s{j}" for j in range(width))


def _source(requests, width, *, tagged):
    names = _state_names(width)
    binders = ", ".join(f"{name} : Real" for name in names)
    state = ", ".join(names)
    after = ", ".join(("next", *names[1:]))
    operation = "\n    halt : Real -> Real" if tagged else ""
    abort = (
        f"""\
    halt(u : Real) resumes 0 =>
        let answer = s{width - 1} - u
        return answer
"""
        if tagged
        else ""
    )
    steps = "".join(
        f"        let answer{i} <- perform cell.go(u)\n" for i in range(requests)
    )
    normal = f"return answer{requests - 1}"
    exit_ = (
        f"""\
        if control > 0.0 then
            perform cell.halt(u)
        else
            if control > -2.0 then
                perform cell.halt(3.0 * u)
            else
                {normal}
"""
        if tagged
        else f"        {normal}\n"
    )
    return f"""\
effect Cell
    go : Real -> Real{operation}

instance cell : Cell

handler thread for Cell : Real -> Real with ({binders}) [coverage=total, forwards=none, implementation=authored]
    return value =>
        return value + s{width - 1}
    go(u : Real) resumes 1 =>
        let next = s0 + u
        resume(next) with ({after})
{abort}
define caller({binders}, u : Real, control : Real) : Real !{{}} =
    handle cell with thread({state}) in
{steps}{exit_}"""


def _with_observer(source, width):
    names = _state_names(width)
    binders = ", ".join(f"{name} : Real" for name in names)
    state = ", ".join(names)
    return (
        source
        + f"""
instance score : Score

handler accumulate for Score : Real -> (Real * LogWeight) [coverage=total, implementation=foreign]
    add resumes 1

define mark(value : Real) : Real !{{score}} =
    perform score.add(weight(2.0 * value))
    return value

define observed({binders}, u : Real, control : Real) : Real * LogWeight !{{}} =
    handle score with accumulate in
        let value <- caller({state}, u, control)
        mark(value)
"""
    )


def _prepared(source, *, evidence_passing=True):
    parsed = parse(source)
    raw = Compiler(parsed, module_name="packed-state").qiec_module
    assert raw is not None
    discharged = discharge_module(raw, evidence_passing=evidence_passing)
    assert all(obstacle.computation != "caller" for obstacle in discharged.obstacles)
    return raw, discharged


def _caller(module):
    return next(item for item in module.computations if item.name == "caller")


def _point(width, direction):
    return (*map(Fraction, range(1, width + 1)), Fraction(2), Fraction(direction))


def _vector(width):
    return (
        *(Fraction(j, 4) for j in range(1, width + 1)),
        Fraction(1, 2),
        Fraction(1, 4),
    )


def _oracle(requests, width, selector, *, tagged):
    if tagged and selector > -2:
        multiplier = 1 if selector > 0 else 3
        return ExactJvp(
            width - 2 * multiplier, Fraction(width, 4) - Fraction(multiplier, 2)
        )
    return ExactJvp(
        1 + 2 * requests + width,
        Fraction(1, 4) + Fraction(requests, 2) + Fraction(width, 4),
    )


@pytest.mark.parametrize("tagged", (False, True))
def test_packed_state_has_additive_record_counts_and_independent_width(tagged):
    sizes = {}
    for requests, width in product((4, 12), (3, 12)):
        raw, discharge = _prepared(_source(requests, width, tagged=tagged))
        module = loads(dumps(discharge.module))
        assert module == discharge.module
        body = _caller(module).body
        generated = module.families[len(raw.families) :]
        (record,) = (item for item in generated if len(item.constructors) == 1)
        (constructor,) = (
            item for item in module.constructors if item.id in record.constructors
        )
        assert len(constructor.fields) == width
        assert not record.parameters and not record.indices
        package = TypeApplication(constructor=record.type_constructor)

        terms = _subterms(body)
        applications = tuple(term for term in terms if isinstance(term, ApplyPure))
        assert len(applications) == requests + 2 * tagged
        assert all(len(item.arguments) == 2 for item in applications)
        helpers = {item.id: item for item in module.computations}
        pure_bodies = {
            helpers[term.callee].id: helpers[term.callee] for term in applications
        }
        assert len(pure_bodies) == 1 + tagged
        for helper in pure_bodies.values():
            assert len(helper.parameters) == 2 and helper.parameters[-1].type == package
            readers = _field_reads(helper.body)
            assert len(readers) == (
                width
                if isinstance(helper.type.result, TypeApplication)
                and helper.type.result != REAL
                else 1
            )
            assert all(item.value.local == helper.parameters[-1] for item in readers)
        assert sum(
            isinstance(term.arguments[1], Projection) for term in applications
        ) == (0 if tagged else requests - 1)

        field_records = sum(
            len(branch.fields)
            for term in terms
            if isinstance(term, Case)
            for branch in term.branches
        )
        assert field_records == width + (3 * (requests + 1) if tagged else 0)
        assert len(terms) <= 12 * requests + 4 * width + 40
        sizes[requests, width] = len(dumps(body))
        for selector in (-3, -1, 1) if tagged else (-3,):
            expected = _oracle(requests, width, selector, tagged=tagged)
            point, direction = _point(width, selector), _vector(width)
            assert exact_jvp(raw, "caller", point, direction) == expected
            assert exact_jvp(module, "caller", point, direction) == expected

    # The nominal layout and fixed initializer/exit may grow with k.
    # Repeating request sites must leave that cost essentially unchanged.
    width_delta = [sizes[n, 12] - sizes[n, 3] for n in (4, 12)]
    assert all(0 < delta < 30_000 for delta in width_delta)
    assert abs(width_delta[0] - width_delta[1]) < 1_000


def _rewrite(body, change):
    if isinstance(body, ApplyPure):
        return change(body)
    if isinstance(body, Bind):
        return body.with_(
            first=_rewrite(body.first, change), then=_rewrite(body.then, change)
        )
    if isinstance(body, If):
        return body.with_(
            then=_rewrite(body.then, change), otherwise=_rewrite(body.otherwise, change)
        )
    if isinstance(body, Case):
        return body.with_(
            branches=tuple(
                branch.with_(body=_rewrite(branch.body, change))
                for branch in body.branches
            )
        )
    return body


def test_ordinary_call_control_moves_the_outward_address():
    requests, width = 4, 3
    source = _source(requests, width, tagged=True)
    raw, discharge = _prepared(_with_observer(source, width))
    packed = discharge.module
    caller = _caller(packed)
    helpers = {item.id: item for item in packed.computations}

    def ordinary(term):
        callee = helpers[term.callee]
        return Call(
            callee=term.callee,
            name=callee.name,
            static_arguments=(),
            arguments=term.arguments,
            result_type=term.result_type,
            effects=callee.type.effects,
            origin=term.origin,
        )

    mutant = packed.with_(
        computations=tuple(
            item.with_(body=_rewrite(item.body, ordinary))
            if item.id == caller.id
            else item
            for item in packed.computations
        )
    )
    validate_module(mutant)
    configuration = RuntimeConfiguration(
        selections=(
            RuntimeSelection(
                provider="core", options={"handlers": {"accumulate": {"kind": "score"}}}
            ),
        )
    )
    for selector in (-3, -1, 1):
        value = _oracle(requests, width, selector, tagged=True).value
        point = tuple(map(float, _point(width, selector)))
        addresses = []
        for module in (raw, packed, mutant):
            result = run_named(module, "observed", point, runtime=configuration)
            assert tuple(item.item() for item in result.value) == (
                float(value),
                float(2 * value),
            )
            (address,) = (
                e.detail["address"]
                for e in result.trace
                if e.event == "operation.requested"
                and e.detail["operation"] == str(SCORE_ADD)
            )
            addresses.append(address)
        original, compact, wrong = addresses
        assert original == compact and original[0] == wrong[0]
        assert original[2] == wrong[2] == ()
        assert original[1] == (("call", "mark#2"),)
        assert wrong[1] == (("call", f"mark#{2 + requests + (selector > -2)}"),)


def test_nominal_layout_is_checked_and_same_type_state_order_matters():
    requests, width = 3, 3
    raw, discharge = _prepared(_source(requests, width, tagged=False))
    module = discharge.module
    (record,) = module.families[len(raw.families) :]
    (constructor,) = (
        item for item in module.constructors if item.id in record.constructors
    )
    (helper_id,) = discharge.rewrites[0].companions
    helper = next(item for item in module.computations if item.id == helper_id)
    assert helper.parameters[-1].type == TypeApplication(
        constructor=record.type_constructor
    )

    def swap_reads(term):
        if not isinstance(term, Bind):
            return term
        first = term.first
        if (
            term.binder.name == "s0"
            and isinstance(first, Return)
            and isinstance(first.value, Projection)
        ):
            first = first.with_(value=first.value.with_(position=width - 1))
        return term.with_(first=swap_reads(first), then=swap_reads(term.then))

    wrong_order = module.with_(
        computations=tuple(
            item.with_(body=swap_reads(item.body)) if item.id == helper_id else item
            for item in module.computations
        )
    )
    wrong_order = loads(dumps(wrong_order))
    validate_module(wrong_order)
    assert exact_jvp(
        wrong_order, "caller", _point(width, -3), _vector(width)
    ) != _oracle(requests, width, -3, tagged=False)

    identity = FamilyId.derive("wrong state record")
    wrong_constructor = ConstructorId.derive(identity, "state")
    other_family = record.with_(
        id=identity, name="Other", constructors=(wrong_constructor,)
    )
    other_constructor = constructor.with_(
        id=wrong_constructor, name="OtherState", family=identity
    )
    foreign_family_id = FamilyId.derive("state record with foreign field")
    foreign_id = ConstructorId.derive(foreign_family_id, "state")
    foreign_family = record.with_(
        id=foreign_family_id, name="Foreign", constructors=(foreign_id,)
    )
    foreign_constructor = constructor.with_(
        id=foreign_id,
        name="ForeignState",
        family=foreign_family_id,
        fields=(
            *constructor.fields[:1],
            constructor.fields[1].with_(type=sampleable_type(REAL)),
            *constructor.fields[2:],
        ),
    )
    namespace = module.with_(
        families=(*module.families, other_family, foreign_family),
        constructors=(*module.constructors, other_constructor, foreign_constructor),
    )
    type_ = TypeApplication(constructor=record.type_constructor)
    foreign_type = TypeApplication(constructor=foreign_family.type_constructor)
    argument = Local(name="record", type=type_)
    foreign = Local(name="foreign", type=foreign_type)
    selected = Projection(value=Var(local=argument), position=0, result_type=REAL)
    bad_position = selected.with_(position=width)
    foreign_projection = selected.with_(value=Var(local=foreign))
    wrong_value = ConstructorValue(
        constructor=wrong_constructor,
        static_arguments=(),
        fields=tuple(LiteralValue(type=REAL, value=float(i)) for i in range(width)),
        result_type=type_,
    )

    def extraction(parameters, body):
        return NamedComputation(
            id=ComputationId.derive("read nominal state field"),
            name="read_state_field",
            telescope=(),
            parameters=parameters,
            type=ComputationType(effects=EMPTY_ROW, result=REAL),
            body=body,
            origin=helper.origin,
        )

    bad_sources = (
        (extraction((argument,), Return(value=bad_position)), "outside a product"),
        (extraction((foreign,), Return(value=foreign_projection)), "non-product"),
        (
            extraction(
                (),
                Bind(
                    binder=argument,
                    first=Return(value=wrong_value),
                    then=Return(value=selected),
                ),
            ),
            "constructor",
        ),
    )
    for owner, error in bad_sources:
        decoded = loads(
            dumps(namespace.with_(computations=(*namespace.computations, owner)))
        )
        with pytest.raises(KernelError, match=error):
            validate_module(decoded)

    evaluator = Evaluator(module=loads(dumps(namespace)))
    value = RuntimeConstructor(
        constructor=constructor.id,
        static_arguments=(),
        fields=(11, 22, 33),
        result_type=type_,
    )
    assert evaluator.evaluate_value(selected, {argument: value}) == 11
    for operation, local, forged in (
        (selected, argument, value.fields),
        (
            selected,
            argument,
            RuntimeConstructor(
                constructor=wrong_constructor,
                static_arguments=(),
                fields=value.fields,
                result_type=type_,
            ),
        ),
        (bad_position, argument, value),
        (
            foreign_projection,
            foreign,
            RuntimeConstructor(
                constructor=foreign_id,
                static_arguments=(),
                fields=(11, object(), 33),
                result_type=foreign_type,
            ),
        ),
    ):
        with pytest.raises(EvaluationError, match="invalid nominal record projection"):
            evaluator.evaluate_value(operation, {local: forged})


def _field_reads(body):
    return tuple(
        term.value
        for term in _subterms(body)
        if isinstance(term, Return) and isinstance(term.value, Projection)
    )


def _many_aborts(operations, width):
    names = _state_names(width)
    binders = ", ".join(f"{name} : Real" for name in names)
    state = ", ".join(names)
    signatures = "".join(f"    halt{i} : Real -> Real\n" for i in range(operations))
    clauses = "".join(
        f"""\
    halt{i}(u : Real) resumes 0 =>
        let answer = {names[i % width]} - u
        return answer
"""
        for i in range(operations)
    )
    indentation = "        "
    requests = []
    for i in range(2 * operations):
        requests.extend(
            (
                f"{indentation}if control > {2 * operations - i}.0 then",
                f"{indentation}    perform cell.halt{i % operations}(u)",
                f"{indentation}else",
            )
        )
        indentation += "    "
    requests.append(indentation + "return u")
    body = "\n".join(requests)
    return f"""\
effect Cell
{signatures}
instance cell : Cell

handler thread for Cell : Real -> Real with ({binders}) [coverage=total, forwards=none, implementation=authored]
    return value =>
        return value
{clauses}
define caller({binders}, u : Real, control : Real) : Real !{{}} =
    handle cell with thread({state}) in
{body}
"""


def test_distinct_abort_helpers_retain_only_written_coordinate_reads():
    sizes = {}
    for operations, width in product((2, 5), (3, 12)):
        source = _many_aborts(operations, width)
        raw, discharge = _prepared(source)
        module = loads(dumps(discharge.module))
        body = _caller(module).body
        helpers = tuple(
            item
            for item in module.computations
            if item.id in discharge.rewrites[0].companions
        )
        assert len(helpers) == operations
        reads = [reader for helper in helpers for reader in _field_reads(helper.body)]
        assert len(reads) == operations
        assert sorted(reader.position for reader in reads) == sorted(
            i % width for i in range(operations)
        )
        assert all(len(helper.parameters) == 2 for helper in helpers)
        assert (
            sum(
                len(term.arguments)
                for term in _subterms(body)
                if isinstance(term, ApplyPure)
            )
            == 4 * operations
        )
        assert not any(
            isinstance(term, Case)
            for helper in helpers
            for term in _subterms(helper.body)
        )
        sizes[operations, width] = sum(len(dumps(helper)) for helper in helpers)
        for i in range(2 * operations):
            point = _point(width, Fraction(2 * operations - i) + Fraction(1, 2))
            direction = _vector(width)
            coordinate = (i % operations) % width
            expected = ExactJvp(
                coordinate - 1, Fraction(coordinate + 1, 4) - Fraction(1, 2)
            )
            assert exact_jvp(raw, "caller", point, direction) == expected
            assert exact_jvp(module, "caller", point, direction) == expected
    assert all(abs(sizes[m, 12] - sizes[m, 3]) < 100 for m in (2, 5))


@pytest.mark.parametrize(
    ("tagged", "target", "digest"),
    (
        (
            False,
            "pyro",
            "87948d4678527ec73b37dfce55c71f89146125217076843bde15143c4c521517",
        ),
        (
            False,
            "stan",
            "3ed06a6d665d1540ea29ff4307d398ddd3fa37961471a369a0c74d8630bc33fa",
        ),
        (
            True,
            "pyro",
            "b273cb393e30a77555e97844a251183175a6337bb08011d890a1d6cb34f30026",
        ),
        (
            True,
            "stan",
            "cb47eac8a843bd91d0791327d32f572ba6d4610b0a4a153c0b592337ca6d99fd",
        ),
    ),
)
def test_actual_targets_keep_preexisting_bounded_bytes(tagged, target, digest):
    source = _source(3, 3, tagged=tagged)
    emitted = transpile(parse(source), target=target)
    if target == "pyro":
        # Compare the handler and caller after the shared runtime. Stable
        # numbering keeps the same nominal equalities across ID schemes.
        emitted = emitted[emitted.index(b"def qiec_clause_thread_go(") :]
        nominal_ids: dict[bytes, dict[bytes, int]] = {}

        def canonical_id(match: re.Match[bytes]) -> bytes:
            namespace = match[1]
            ids = nominal_ids.setdefault(namespace, {})
            return namespace + str(ids.setdefault(match[0], len(ids))).encode()

        emitted = re.sub(rb"(qiec:[-a-z]+:)[a-f0-9]{64}\b", canonical_id, emitted)
    assert sha256(emitted).hexdigest() == digest
    _, discharge = _prepared(source)
    module = discharge.module
    direct = DischargedModule(module=module, obstacles=(), rewrites=())
    with pytest.raises(UnsupportedConstruct) as unsupported:
        project_for_target(module, direct, target)
    assert unsupported.value.kinds == ["qiec:capability:pure-application:caller"]

    # An already projected helper can carry the native field term even
    # without its owner ApplyPure. A raw target must still fail closed.
    remaining = module.with_(
        computations=tuple(
            item for item in module.computations if item.name != "caller"
        )
    )
    with pytest.raises(UnsupportedConstruct) as unsupported:
        project_for_target(
            remaining,
            DischargedModule(module=remaining, obstacles=(), rewrites=()),
            target,
        )
    assert unsupported.value.kinds == [
        "qiec:capability:nominal-record-projection:module"
    ]


def test_unchanged_resume_forwards_the_existing_state_value():
    requests, width = 4, 12
    after = ", ".join(("next", *_state_names(width)[1:]))
    source = _source(requests, width, tagged=False).replace(
        f"resume(next) with ({after})", "resume(next)"
    )
    # A resume that keeps the state is a reader, which evidence passing
    # compiles; the state transition is the scheme without it.
    assert {row.method for row in _prepared(source)[1].rewrites} == {"evidence-passing"}
    raw, discharge = _prepared(source, evidence_passing=False)
    module = loads(dumps(discharge.module))
    (identity,) = discharge.rewrites[0].companions
    transition = next(item for item in module.computations if item.id == identity)
    (read,) = _field_reads(transition.body)
    assert read.position == 0
    assert '"$type":"terms.ConstructorValue"' not in dumps(transition.body)
    expected = _oracle(1, width, -3, tagged=False)
    for graph in (raw, module):
        assert exact_jvp(graph, "caller", _point(width, -3), _vector(width)) == expected


def test_warm_registry_adds_a_layout_without_discarding_prepopulated_records():
    raw, discharge = _prepared(_source(3, 3, tagged=False))
    module = loads(dumps(discharge.module))
    (family,) = module.families[len(raw.families) :]
    (constructor,) = (
        item for item in module.constructors if item.id in family.constructors
    )
    registry = KernelRegistry(
        families={family.id: family},
        constructors={constructor.id: constructor},
        type_constructors={family.type_constructor.id: family.type_constructor},
    )
    layouts = registry._pure_records
    assert layouts == {family.type_constructor: constructor}

    identity = FamilyId.derive("second singleton layout")
    second_id = ConstructorId.derive(identity, "state")
    second = family.with_(id=identity, name="Second", constructors=(second_id,))
    second_constructor = constructor.with_(
        id=second_id, family=identity, name="SecondState"
    )
    registry.register_family(second)
    assert registry._pure_records is layouts
    assert second.type_constructor not in layouts
    registry.register_constructor(second_constructor)
    assert registry._pure_records is layouts
    assert layouts == {
        family.type_constructor: constructor,
        second.type_constructor: second_constructor,
    }

    for declaration in (family, second):
        local = Local(
            name="state", type=TypeApplication(constructor=declaration.type_constructor)
        )
        projection = Projection(value=Var(local=local), position=0, result_type=REAL)
        assert infer_value(projection, registry, CheckContext().extend(local)) == REAL
