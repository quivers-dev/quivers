"""The first-order translation ranges over every body of a module.

A handler's clauses are bodies as a computation's is. Each program here
writes in a clause a form the translation removes, or needs from one a
declaration only the clause uses. Its value on the reference machine before
the translation is compared with its value after it, with both strategies,
and after its handlers are discharged.
"""

from __future__ import annotations

import pytest
import torch

from quivers._values import HeldValue
from quivers.dsl import loads
from quivers.qiec import run_named
from quivers.qiec._models import QiecModel
from quivers.qiec.discharge import discharge_module
from quivers.qiec.elimination import (
    EliminationError,
    Strategy,
    eliminate,
    is_first_order,
    nodes,
    rewrite,
    substitute_locals,
)
from quivers.qiec.module import QiecModule, validate_module
from quivers.qiec.terms import (
    Apply,
    Bind,
    Call,
    Computation,
    FieldProjection,
    Lambda,
    LetRec,
    RecordConcat,
    RecordDefaults,
    RecordRestriction,
    RecordValue,
    VariantCase,
    VariantEmbed,
    VariantInjection,
    VariantSplit,
)
from quivers.qiec.types import FunctionType, RecordType, VariantType

_ASK = """
effect Ask
    ask : Real -> Real

instance asking : Ask

define use(f : Real -> Real !{}, x : Real) : Real !{} =
    let y <- f(x)
    return y + 1.0

define scaled(x : Real) : Real !{} =
    return x * 3.0
"""

_MAIN = """
define main() : Real !{{}} =
    let a = 5.0
    handle asking with {handler} in
        let first <- perform asking.ask(2.0)
        let second <- perform asking.ask(first)
        return first + 100.0 * second
"""


def _answering(body: str, *, given: str = "", at: str = "answer") -> str:
    """A program whose one operation clause has a given body.

    Parameters
    ----------
    body : str
        The clause's body, which reads the request as ``q``.
    given : str
        The handler's parameters.
    at : str
        The handler at its arguments, as `main` installs it.

    Returns
    -------
    str
        The source.
    """
    parameters = f" with ({given})" if given else ""
    lines = "\n".join(f"        {line}" for line in body.splitlines())
    return (
        _ASK
        + f"""
handler answer for Ask : Real -> Real{parameters} [coverage=total, forwards=none, implementation=authored]
    return r =>
        return r
    ask(q : Real) resumes 1 =>
{lines}
"""
        + _MAIN.format(handler=at)
    )


_FUNCTION = "f : Real -> Real !{}"

_TWO_CLAUSES = """
effect Pair
    left : Real -> Real
    right : Real -> Real

instance pair : Pair

handler both for Pair : Real -> Real with (f : Real -> Real !{}) [coverage=total, forwards=none, implementation=authored]
    return r =>
        let last <- f(r)
        return last
    left(q : Real) resumes 1 =>
        let y <- f(q)
        resume(y)
    right(q : Real) resumes 1 =>
        let y <- f(q + 1.0)
        resume(y) with (x -> x + 0.5)

define main() : Real !{} =
    handle pair with both(x -> x * 3.0) in
        let a <- perform pair.left(1.0)
        let b <- perform pair.right(a)
        let c <- perform pair.left(b)
        return a + 10.0 * b + 100.0 * c
"""

_ARGUMENT = """
effect Run
    run : (Real -> Real !{}) -> Real

instance running : Run

handler applies for Run : Real -> Real [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    run(f : Real -> Real !{}) resumes 1 =>
        let y <- f(2.0)
        if y > 7.0 then
            let z <- f(y)
            resume(z)
        else
            resume(y)

define main() : Real !{} =
    let a = 5.0
    handle running with applies in
        let small <- perform running.run(x -> x + a - 1.0)
        let large <- perform running.run(x -> x * a)
        return small + 100.0 * large
"""

_ANSWERS_FUNCTION = """
effect Ask
    ask : Real -> Real

instance asking : Ask

handler later for Ask : Real -> (Real -> Real !{}) [coverage=total, forwards=none, implementation=authored]
    return r =>
        return x -> x + r
    ask(q : Real) resumes 1 =>
        let rest <- resume(q * 2.0)
        return x -> times(rest, x, q)

define main() : Real !{} =
    let g <- body()
    let y <- g(1.0)
    return y

define times(g : Real -> Real !{}, x : Real, q : Real) : Real !{} =
    let y <- g(x)
    return y * q

define body() : Real -> Real !{} !{} =
    handle asking with later in
        let a <- perform asking.ask(3.0)
        let b <- perform asking.ask(a)
        return a + b
"""

_EFFECTFUL = """
effect Ask
    ask : Real -> Real

effect Tally
    tick : Real -> Unit

instance asking : Ask
instance tally : Tally

handler summed for Tally : Real -> Real * Real with (total : Real) [coverage=total, forwards=none, implementation=authored]
    return x =>
        return (x, total)
    tick(w : Real) resumes 1 =>
        resume() with (total + w)

define twice(f : Real -> Real !{tally}, x : Real) : Real !{tally} =
    let y <- f(x)
    let z <- f(y)
    return z

define ticking(x : Real) : Real !{tally} =
    perform tally.tick(x)
    return x * 2.0

handler counted for Ask : Real -> Real [coverage=total, forwards=none, introduces=!{tally}, implementation=authored]
    return r =>
        return r
    ask(q : Real) resumes 1 =>
        let y <- twice(x -> ticking(x + q), q)
        resume(y)

define main() : Real * Real !{} =
    handle tally with summed(0.0) in
        handle asking with counted in
            let a <- perform asking.ask(1.0)
            let b <- perform asking.ask(a)
            return a + b
"""

_GENERIC_HANDLER = """
effect Reader[A : Type]
    read : A

instance number : Reader[Real]
instance flag : Reader[Bool]

handler through[A : Type, B : Type] for Reader[A] : B -> B with (f : A -> A !{}, value : A) [coverage=total, forwards=none, implementation=authored]
    return r =>
        return r
    read resumes 1 =>
        let next <- f(value)
        resume(next) with (f, next)

define main() : Real !{} =
    handle number with through[Real, Real](x -> x * 2.0, 1.5) in
        handle flag with through[Bool, Real](b -> not b, true) in
            let a <- perform number.read()
            let b <- perform number.read()
            let p <- perform flag.read()
            let q <- perform flag.read()
            if q && not p then
                return a + 10.0 * b
            else
                return 0.0
"""

_ROWS = """
record Opts {a : Real, b : Real = 0.5}

effect Ask
    ask : Real -> Real

instance asking : Ask

define prior_of[r : Row](x : {prior : Real | r}) : Real !{} =
    return x.prior

define options(o : Opts) : Real !{} =
    return o.a + o.b

define score_pair(v : <low : Real, high : Real>) : Real !{} =
    let score = case { low(x) => x, high(x) => 10.0 * x }
    score(v)

define low_score() : <low : Real> -> Real !{} =
    return case { low(x) => x + 0.25 }

define steps(q : Real) : Real !{} =
    let y <- down(3)
    return y
where
    define down(k : Int) : Real !{} =
        if k <= 0 then
            return q
        else
            let rest <- down(k - 1)
            return rest + 1.0

handler rows for Ask : Real -> Real [coverage=total, forwards=none, implementation=authored]
    return r =>
        return r
    ask(q : Real) resumes 1 =>
        let base = {prior = q, extra = 3.0}
        let joined = {weight = 7.0} ++ (base \\ extra)
        let prior <- prior_of(joined)
        let some <- options({a = prior})
        let one : <low : Real> = <low = some>
        let wide : <low : Real, high : Real> = one
        let scored <- score_pair(wide)
        let low <- low_score()
        let score = low ++ case { high(x) => 100.0 * x }
        let first <- score(<low = scored>)
        let direct <- case_of(wide)
        let last <- steps(q)
        resume(first + joined.weight + direct + last)

define case_of(v : <low : Real, high : Real>) : Real !{} =
    let score = case { low(x) => x, high(x) => x }
    score(v)

define main() : Real !{} =
    handle asking with rows in
        let a <- perform asking.ask(2.0)
        return a
"""

_STRATEGIES: tuple[Strategy, ...] = ("specialize", "defunctionalize")

PROGRAMS: dict[str, tuple[str, list[float]]] = {
    # ask(q) = q * 3 + 1: 7 then 22
    "passes_a_literal": (
        _answering("let y <- use(x -> x * 3.0, q)\nresume(y)"),
        [7.0 + 100.0 * 22.0],
    ),
    "passes_a_definition": (
        _answering("let y <- use(scaled, q)\nresume(y)"),
        [7.0 + 100.0 * 22.0],
    ),
    # f(x) = x * 5: 11 then 56
    "passes_its_parameter": (
        _answering(
            "let y <- use(f, q)\nresume(y)", given=_FUNCTION, at="answer(x -> x * a)"
        ),
        [11.0 + 100.0 * 56.0],
    ),
    "applies_its_parameter": (
        _answering(
            "let y <- f(q)\nresume(y)", given=_FUNCTION, at="answer(x -> x * a)"
        ),
        [10.0 + 100.0 * 50.0],
    ),
    # x -> f(x) + q, used: 10 + 2 + 1, then 65 + 13 + 1
    "passes_a_function_that_captures_one": (
        _answering(
            "let y <- use(x -> added(f, x, q), q)\nresume(y)",
            given=_FUNCTION,
            at="answer(x -> x * a)",
        )
        + """
define added(g : Real -> Real !{}, x : Real, q : Real) : Real !{} =
    let y <- g(x)
    return y + q
""",
        [13.0 + 100.0 * 79.0],
    ),
    # left 3, right (3 + 1) * 3 = 12, then f is x + 0.5: 12.5, and the return
    "two_clauses_share_one": (_TWO_CLAUSES, [3.0 + 120.0 + 1250.0 + 0.5]),
    # small 6; large 10 > 7, applied again: 50
    "applies_an_argument_under_a_branch": (_ARGUMENT, [6.0 + 100.0 * 50.0]),
    # a = 6, b = 12, answer x -> ((x + 18) * 6) * 3
    "answers_with_a_function": (_ANSWERS_FUNCTION, [19.0 * 18.0]),
    # q = 1: (1 + 1) * 2 = 4, (4 + 1) * 2 = 10; q = 10: 40, 100
    "applies_with_effects": (_EFFECTFUL, [110.0, 77.0]),
    "a_generic_handler": (_GENERIC_HANDLER, [3.0 + 60.0]),
    # 2.5 scored, 2.75 first, 7 weight, 2.5 direct, 5 last
    "row_operations": (_ROWS, [2.75 + 7.0 + 2.5 + 5.0]),
}


def _numbers(value: HeldValue) -> list[float]:
    """A returned value's numbers, in order.

    Parameters
    ----------
    value : HeldValue
        A number or a tuple of them.

    Returns
    -------
    list[float]
        Its numbers.
    """
    if isinstance(value, tuple):
        return [number for part in value for number in _numbers(part)]
    assert isinstance(value, torch.Tensor | int | float)
    return [float(value)]


def _core(source: str) -> QiecModule:
    """The checked core of a source.

    Parameters
    ----------
    source : str
        The source.

    Returns
    -------
    QiecModule
        Its module.
    """
    module = loads(source).qiec
    assert module is not None
    return module


@pytest.mark.parametrize("name", sorted(PROGRAMS))
def test_a_clause_keeps_its_value(name: str) -> None:
    source, expected = PROGRAMS[name]
    module = _core(source)
    before = _numbers(run_named(module, "main").value)
    assert before == pytest.approx(expected, rel=1e-12)
    for strategy in _STRATEGIES:
        translated = eliminate(module, strategy=strategy).module
        assert is_first_order(translated)
        validate_module(translated)
        assert _numbers(run_named(translated, "main").value) == before
    discharged = discharge_module(module)
    assert discharged.obstacles == ()
    assert _numbers(run_named(discharged.module, "main").value) == before


_ELIMINATED: tuple[type[QiecModel], ...] = (
    Apply,
    FieldProjection,
    Lambda,
    LetRec,
    RecordConcat,
    RecordDefaults,
    RecordRestriction,
    RecordValue,
    VariantCase,
    VariantEmbed,
    VariantInjection,
    VariantSplit,
)
"""Every term form the first-order core leaves out."""


def _with_local_definitions(module: QiecModule) -> QiecModule:
    """A module whose clause holds the local definitions `steps` states.

    Parameters
    ----------
    module : QiecModule
        The core of the row program.

    Returns
    -------
    QiecModule
        The module with the clause's call of `steps` replaced by its body.
    """
    steps = next(item for item in module.computations if item.name == "steps")

    def inlined(body: Computation | None) -> Computation:
        """The clause's body with the call replaced.

        Parameters
        ----------
        body : Computation or None
            A computation of the clause; every clause here states one.

        Returns
        -------
        Computation
            The computation over the body of `steps`.
        """
        assert body is not None
        if isinstance(body, Bind):
            if isinstance(body.first, Call) and body.first.callee == steps.id:
                (parameter,), (argument,) = steps.parameters, body.first.arguments
                return body.with_(
                    first=substitute_locals(steps.body, {parameter: argument})
                )
            return body.with_(then=inlined(body.then))
        return body

    return module.with_(
        handlers=tuple(
            handler.with_(
                clauses=tuple(
                    clause.with_(body=inlined(clause.body))
                    for clause in handler.clauses
                )
            )
            for handler in module.handlers
        )
    )


@pytest.mark.parametrize("strategy", _STRATEGIES)
def test_no_body_of_any_kind_keeps_an_eliminated_form(strategy: Strategy) -> None:
    module = _with_local_definitions(_core(_ROWS))
    validate_module(module)
    in_clauses = {type(node) for node in nodes(module.handlers)}
    assert set(_ELIMINATED) <= in_clauses, "a form no clause writes is not tested"
    before = _numbers(run_named(module, "main").value)
    assert before == pytest.approx(PROGRAMS["row_operations"][1], rel=1e-12)
    translated = eliminate(module, strategy=strategy).module
    kept = [
        type(node).__name__
        for node in nodes(translated)
        if isinstance(node, (*_ELIMINATED, FunctionType, RecordType, VariantType))
    ]
    assert kept == []
    assert _numbers(run_named(translated, "main").value) == before


def test_nested_widenings_lower_in_dependency_order() -> None:
    module = _core(_ROWS)

    def repeat(_original: object, rebuilt: object) -> object:
        if isinstance(rebuilt, VariantEmbed):
            return rebuilt.with_(variant=rebuilt)
        return rebuilt

    nested = module.with_(handlers=rewrite(module.handlers, repeat))
    validate_module(nested)
    translated = eliminate(nested).module
    assert is_first_order(translated)
    assert _numbers(run_named(translated, "main").value) == pytest.approx(
        PROGRAMS["row_operations"][1], rel=1e-12
    )


def test_a_generic_handler_has_one_copy_per_instantiation() -> None:
    translated = eliminate(_core(_GENERIC_HANDLER))
    names = {handler.name for handler in translated.module.handlers}
    assert "through" in translated.templates
    assert "through" not in names
    copies = [name for name in names if translated.source_name(name) == "through"]
    assert len(copies) == 2


def test_a_generic_handler_without_a_function_type_stays_generic() -> None:
    source = _GENERIC_HANDLER.replace(
        "with (f : A -> A !{}, value : A)", "with (value : A)"
    ).replace(
        "        let next <- f(value)\n        resume(next) with (f, next)",
        "        resume(value)",
    )
    source = source.replace("(x -> x * 2.0, 1.5)", "(1.5)").replace(
        "(b -> not b, true)", "(true)"
    )
    module = _core(source)
    assert eliminate(module, elements=False).module is module


_OPEN_OPERATION = """
effect Run
    run[a : Type] : (a -> Real !{}) * a -> Real

instance running : Run

handler applies for Run : Real -> Real [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    run[a : Type](given : (a -> Real !{}) * a) resumes 1 =>
        let f = given[0]
        let y <- f(given[1])
        resume(y)

define main() : Real !{} =
    handle running with applies in
        let y <- perform running.run[Real]((x -> x * 3.0, 2.0))
        return y
"""

_OPEN_INTERFACE = """
effect Run[A : Type]
    run : (A -> Real !{}) -> Real

instance running : Run[Real]

handler applies for Run[Real] : Real -> Real [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    run(f : Real -> Real !{}) resumes 1 =>
        let y <- f(2.0)
        resume(y)

define main() : Real !{} =
    handle running with applies in
        let y <- perform running.run(x -> x * 3.0)
        return y
"""


@pytest.mark.parametrize(
    "source", [_OPEN_OPERATION, _OPEN_INTERFACE], ids=["operation", "interface"]
)
def test_an_operation_stating_an_open_function_type_is_refused_at_its_request(
    source: str,
) -> None:
    module = _core(source)
    assert _numbers(run_named(module, "main").value) == [6.0]
    with pytest.raises(EliminationError) as refusal:
        discharge_module(module)
    assert refusal.value.code == "qiec-open-operation"
    assert refusal.value.computation == "main"
    line = next(
        number
        for number, text in enumerate(source.splitlines(), 1)
        if "perform running.run" in text
    )
    assert refusal.value.origin is not None
    assert refusal.value.origin.line == line
    assert "`run` of effect `Run`" in str(refusal.value)
    assert "Declare the operation at the types it is used at" in str(refusal.value)
