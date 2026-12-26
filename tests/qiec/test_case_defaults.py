"""Every pass that reads a case treats its default as the branches it stands for.

A case may give one body for all the constructors its branches do not name.
The first tests read the syntax tree for each function that tests for a case,
and the rest run each of them on a case with a default and on its expansion.
"""

import ast
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from types import CodeType

import pytest
import torch

import quivers
from quivers.dsl import loads, parse
from quivers.dsl.ast_nodes import CallStep, QiecCallComputation
from quivers.dsl.compiler._call_lowering import _Lowering
from quivers.dsl.program_theory import _subcomputations
from quivers.dsl.qiec_lowering import lower_qvr_to_qiec
from quivers.qiec import (
    REAL,
    Call,
    Case,
    ComputationId,
    DeductionOutcomeGrouping,
    Local,
    NamedComputation,
    QiecModule,
    Return,
    RuntimeConstructor,
    StaticScopeId,
    Var,
    run_named,
    run_program,
    validate_module,
)
from quivers.qiec._deduction_guards import (
    GuardCarriers,
    _check_fragment,
    inline_guard_calls,
)
from quivers.qiec._models import QiecModel
from quivers.qiec._random_site_graph import _check_scoped_graph
from quivers.qiec.bernoulli_tensor_axis import _case_axis
from quivers.qiec.case_default import expanded_module
from quivers.qiec.checking import resumption_use
from quivers.qiec.content_hash import alpha_hash
from quivers.qiec.differentiation import JvpUnsupported
from quivers.qiec.discharge import (
    _can_duplicate,
    _computation_reads,
    discharge_module,
)
from quivers.qiec.elimination import first_order_module, nodes, rewrite
from quivers.qiec.evaluator import Indeterminate
from quivers.qiec.evidence_passing import pass_evidence
from quivers.qiec.execution import resume_run
from quivers.qiec.hefty import HigherOrderElaboration, elaborate_higher_order
from quivers.qiec.laws import FiniteLawUnsupported, _check_body
from quivers.qiec.linearity import (
    _reaches,
    _requests_and_continuations,
    _shot_paths,
)
from quivers.qiec.module import _references, module_linearity
from quivers.qiec.polynomial_laws import (
    PolynomialLawUnsupported,
    check_polynomial_law,
)
from quivers.qiec.rules import RuleError
from quivers.qiec.serialization import dumps
from quivers.qiec.serialization import loads as deserialize
from quivers.qiec.state_specialization import specialize_recursive_state
from quivers.qiec.terms import CaseBranch, Computation, Mask
from quivers.qiec.totality import TotalityError, prove_total
from quivers.qiec.tunneling import tunnel_body
from quivers.transpile._pure_calls import Callees, computation_value
from quivers.transpile.qiec_ir import _convert, _lower_target_ir
from tests.dsl.test_guarded_key_plan import _source as keyed_source

SOURCES = Path(quivers.__file__).parent

_COLOURS = """
family Colour : Type
    constructor Red : Colour
    constructor Green : Colour
    constructor Blue : Colour
    constructor Grey : Real -> Colour
"""

_CHOICE = """
define pick(c : Colour) : Real !{} =
    case c
        Red =>
            return 1.0
        Green =>
            return 4.0
        Blue =>
            return 4.0
        Grey(v) =>
            return 4.0
"""

_HOLED = (
    _COLOURS
    + _CHOICE
    + """
define red() : Colour !{} =
    return Red

define green() : Colour !{} =
    return Green

define gap() : Real !{} =
    let c = ?colour : Colour
    pick(c)
"""
)

_TONED = (
    _COLOURS
    + _CHOICE
    + """
define tone(v : Real) : Colour !{} =
    if v > 0.0 then
        return Red
    else
        return Blue

define toned(v : Real) : Real !{} =
    let c <- tone(v)
    pick(c)
"""
)

_PLAIN = (
    _COLOURS
    + """
family Chain : Type
    constructor Link : Chain -> Chain
    constructor End : Chain
    constructor Stop : Chain

define double(x : Real) : Real !{} =
    return 2.0 * x

define pick(c : Colour) : Real !{} =
    case c
        Red =>
            return 1.0
        Green =>
            double(1.0)
        Blue =>
            double(1.0)
        Grey(v) =>
            double(1.0)

define walk(c : Chain) : Real !{} =
    case c
        Link(rest) =>
            walk(rest)
        End =>
            return 3.0
        Stop =>
            return 3.0

define head(c : Chain) : Real !{} =
    case c
        End =>
            return 4.0
        Stop =>
            return 5.0
        Link(rest) =>
            return 5.0

define exact(c : Colour) : Real !{} =
    case c
        Red =>
            return 1.0
        Green =>
            return exp(1.0)
        Blue =>
            return exp(1.0)
        Grey(v) =>
            return exp(1.0)

define red(v : Real) : Real !{} =
    pick((Red : Colour))

define grey(v : Real) : Real !{} =
    pick((Grey(v) : Colour))

define run(v : Real) : Real !{} =
    let a <- red(v)
    let b <- pick((Blue : Colour))
    let c <- grey(v)
    let d <- walk((Link((Stop : Chain)) : Chain))
    return a + 10.0 * b + 100.0 * c + 1000.0 * d
"""
)

_HANDLED = (
    _COLOURS
    + """
effect Ask
    ask : Colour -> Real

effect Tell
    tell : Real -> Real

instance asking : Ask
instance telling : Tell

handler tail for Ask : Real -> Real [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    ask(c : Colour) resumes 1 =>
        case c
            Red =>
                resume(1.0)
            Green =>
                resume(2.0)
            Blue =>
                resume(2.0)
            Grey(v) =>
                resume(2.0)

handler after for Ask : Real -> Real [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    ask(c : Colour) resumes 1 =>
        case c
            Red =>
                let y <- resume(1.0)
                return y + 1.0
            Green =>
                let y <- resume(2.0)
                return y * 2.0
            Blue =>
                let y <- resume(2.0)
                return y * 2.0
            Grey(v) =>
                let y <- resume(2.0)
                return y * 2.0

handler quits for Ask : Real -> Real [coverage=total, forwards=none, introduces=!{telling}, implementation=authored]
    return x =>
        return x
    ask(c : Colour) resumes aff =>
        case c
            Red =>
                return 7.0
            Green =>
                let w <- perform telling.tell(1.0)
                resume(w)
            Blue =>
                let w <- perform telling.tell(1.0)
                resume(w)
            Grey(v) =>
                let w <- perform telling.tell(1.0)
                resume(w)

handler twice for Ask : Real -> Real [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    ask(c : Colour) resumes omega =>
        case c
            Red =>
                resume(1.0)
            Green =>
                let a <- resume(2.0)
                let b <- resume(3.0)
                return a + b
            Blue =>
                let a <- resume(2.0)
                let b <- resume(3.0)
                return a + b
            Grey(v) =>
                let a <- resume(2.0)
                let b <- resume(3.0)
                return a + b

handler nested for Ask : Real -> Int [coverage=total, forwards=none, implementation=authored]
    return x =>
        return 6
    ask(c : Colour) resumes 1 =>
        case c
            Red =>
                resume(1.0)
            Green =>
                case c
                    Red =>
                        resume(4.0)
                    Green =>
                        resume(5.0)
                    Blue =>
                        resume(5.0)
                    Grey(w) =>
                        resume(5.0)
            Blue =>
                case c
                    Red =>
                        resume(4.0)
                    Green =>
                        resume(5.0)
                    Blue =>
                        resume(5.0)
                    Grey(w) =>
                        resume(5.0)
            Grey(v) =>
                case c
                    Red =>
                        resume(4.0)
                    Green =>
                        resume(5.0)
                    Blue =>
                        resume(5.0)
                    Grey(w) =>
                        resume(5.0)

handler answer for Tell : Real -> Real [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    tell(v : Real) resumes 1 =>
        resume(v + 0.25)

define body(c : Colour) : Real !{asking} =
    case c
        Red =>
            perform asking.ask(c)
        Green =>
            let a <- perform asking.ask(c)
            return a + 0.5
        Blue =>
            let a <- perform asking.ask(c)
            return a + 0.5
        Grey(v) =>
            let a <- perform asking.ask(c)
            return a + 0.5

define tailed(c : Colour) : Real !{} =
    handle asking with tail in
        body(c)

define aftered(c : Colour) : Real !{} =
    handle asking with after in
        body(c)

define quitting(c : Colour) : Real !{} =
    handle telling with answer in
        handle asking with quits in
            body(c)

define doubled(c : Colour) : Real !{} =
    handle asking with twice in
        body(c)

define checked(expected : Bool, x : Real) : Real !{} =
    if expected then
        return x
    else
        return 0.0

define nesting(c : Colour) : Int !{} =
    handle asking with nested in
        let a <- perform asking.ask(c)
        let b <- perform asking.ask(c)
        return a + b

define known(v : Real) : Real !{} =
    handle asking with after in
        let a <- body((Red : Colour))
        let b <- body((Grey(v) : Colour))
        return a + 3.0 * b

define price(c : Colour) : Real !{asking} =
    let x <- perform asking.ask((Green : Colour))
    case c
        Red =>
            return x
        Green =>
            return 4.0 * x
        Blue =>
            return 4.0 * x
        Grey(v) =>
            return 4.0 * x

define meeting(c : Colour) : Real !{} =
    handle asking with twice in
        let a <- price(c)
        return a + 1.0

define inside(c : Colour) : Real !{} =
    case c
        Red =>
            return 1.0
        Green =>
            handle asking with tail in
                body(c)
        Blue =>
            handle asking with tail in
                body(c)
        Grey(v) =>
            handle asking with tail in
                body(c)

define late(c : Colour) : Real !{asking} =
    case c
        Red =>
            return 1.0
        Green =>
            perform asking.ask(c)
        Blue =>
            perform asking.ask(c)
        Grey(v) =>
            perform asking.ask(c)

define generic(c : Colour, f : Real -> Real !{| rho}) : Real !{| rho} =
    handle asking with tail in
        case c
            Red =>
                perform asking.ask(c)
            Green =>
                f(2.0)
            Blue =>
                f(2.0)
            Grey(v) =>
                f(2.0)

define run(v : Real) : Real !{} =
    let a <- tailed((Red : Colour))
    let b <- tailed((Grey(v) : Colour))
    let c <- aftered((Red : Colour))
    let d <- aftered((Blue : Colour))
    let e <- quitting((Red : Colour))
    let f <- quitting((Green : Colour))
    let g <- doubled((Red : Colour))
    let h <- doubled((Grey(v) : Colour))
    let i <- nesting((Blue : Colour))
    let j <- known(v)
    let k <- checked(i == 6, j)
    let l <- inside((Green : Colour))
    let m <- meeting((Blue : Colour))
    return m + l + k + a + 10.0 * (b + 10.0 * (c + 10.0 * (d + 10.0 * (e + 10.0 * (f + 10.0 * (g + 10.0 * h))))))
"""
)

_STATE = """
family Path : Type
    constructor Step : Real, Path -> Path
    constructor End : Path
    constructor Stop : Path

effect Cell
    read : Real
    write : Real -> Unit

instance cell : Cell

handler state for Cell : Real -> Real with (current : Real) [coverage=total, forwards=none, implementation=authored]
    return value =>
        return 2.0 * value + current
    read resumes 1 =>
        resume(current)
    write(value : Real) resumes 1 =>
        resume() with (value)

define walk(path : Path) : Real !{cell} =
    case path
        Step(amount, rest) =>
            let prior <- perform cell.read()
            perform cell.write(3.0 * prior + amount)
            let inner <- walk(rest)
            return inner + prior
        End =>
            perform cell.read()
        Stop =>
            perform cell.read()

define run(v : Real) : Real !{} =
    handle cell with state(v) in
        let path = (Step(2.0, (Step(v, (Stop : Path)) : Path)) : Path)
        walk(path)
"""

_SCOPED = (
    _COLOURS
    + """
effect Env
    ask : Real

effect Local
    local : Colour, (Unit -> Real !{env}) -> Real

instance env : Env
instance scoping : Local

handler reading for Env : Real -> Real with (r : Real) [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    ask resumes 1 =>
        resume(r)

define under(value : Real, body : Unit -> Real !{env}) : Real !{} =
    handle env with reading(value) in
        body(unit)

handler elaboration for Local : Real -> Real [coverage=total, forwards=none, introduces=!{env}, implementation=authored]
    return x =>
        return x
    local(c : Colour, body : Unit -> Real !{env}) resumes 1 =>
        case c
            Red =>
                let result <- under(5.0, body)
                resume(result)
            Green =>
                case c
                    Red =>
                        resume(0.0)
                    Green =>
                        let result <- body(unit)
                        resume(result)
                    Blue =>
                        let result <- body(unit)
                        resume(result)
                    Grey(w) =>
                        let result <- body(unit)
                        resume(result)
            Blue =>
                case c
                    Red =>
                        resume(0.0)
                    Green =>
                        let result <- body(unit)
                        resume(result)
                    Blue =>
                        let result <- body(unit)
                        resume(result)
                    Grey(w) =>
                        let result <- body(unit)
                        resume(result)
            Grey(v) =>
                case c
                    Red =>
                        resume(0.0)
                    Green =>
                        let result <- body(unit)
                        resume(result)
                    Blue =>
                        let result <- body(unit)
                        resume(result)
                    Grey(w) =>
                        let result <- body(unit)
                        resume(result)

define read_env(u : Unit) : Real !{env} =
    perform env.ask()

define program(c : Colour) : Real !{scoping} =
    case c
        Red =>
            perform scoping.local(c, read_env)
        Green =>
            let a <- perform scoping.local(c, read_env)
            return a + 1.0
        Blue =>
            let a <- perform scoping.local(c, read_env)
            return a + 1.0
        Grey(v) =>
            let a <- perform scoping.local(c, read_env)
            return a + 1.0
"""
)

_ELABORATED = (
    _SCOPED.replace("Real !{scoping}", "Real !{env, scoping}")
    + """
scoped_operation local_binding [instance=scoping, elaborator=elaboration]

define run(v : Real) : Real !{} =
    handle env with reading(v) in
        let a <- program((Red : Colour))
        let b <- program((Blue : Colour))
        let c <- perform scoping.local((Blue : Colour), read_env)
        let d <- perform scoping.local((Blue : Colour), read_env)
        return a + 10.0 * b + 100.0 * (c + d)
"""
)

_GUARDS = """
family Light : Type
    constructor On : Light
    constructor Off : Light
    constructor Broken : Light

effect Ask
    ask : Bool

instance asking : Ask

define dim(c : Light) : Bool !{} =
    case c
        On =>
            return false
        Off =>
            return true
        Broken =>
            return true

define asked(c : Light) : Bool !{asking} =
    case c
        On =>
            return false
        Off =>
            perform asking.ask()
        Broken =>
            perform asking.ask()
"""

_FUNCTIONS = """
index Ty = E | T

family Ar(t : Ty) : Type
    constructor TA : Ar(T)
    constructor EA : Ar(E)
    constructor EB : Ar(E)

define apply_to(op : Real -> Real !{}, x : Real) : Real !{} =
    let r <- op(x)
    return r + 1.0

define use[b : Ty](k : Ar(b), c : Real) : Real !{} =
    case k
        TA =>
            return c
        EA =>
            apply_to(x -> x * 10.0 + c, c)
        EB =>
            apply_to(x -> x * 10.0 + c, c)

define run(v : Real) : Real !{} =
    let a <- use(TA, v)
    let b <- use(EA, v)
    let c <- use(EB, v)
    return a + 10.0 * b + 100.0 * c
"""


def _case_readers() -> frozenset[tuple[str, str]]:
    """Every function of the package that tests whether a term is a case.

    Returns
    -------
    frozenset[tuple[str, str]]
        The file and qualified name of each function that names the kernel's
        ``Case`` in a type test, a class pattern, a comparison, or a group of
        classes.
    """
    found: set[tuple[str, str]] = set()
    for path in sorted(SOURCES.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        names: set[str] = set()
        modules: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith(
                "quivers.qiec"
            ):
                for item in node.names:
                    if item.name == "Case":
                        names.add(item.asname or item.name)
                    elif item.name == "terms":
                        modules.add(item.asname or item.name)

        def is_case(node: ast.AST, names: set[str], modules: set[str]) -> bool:
            """Whether an expression names the kernel's case.

            Parameters
            ----------
            node
                The expression.
            names
                The names the file imports it under.
            modules
                The names the file imports the kernel's terms under.

            Returns
            -------
            bool
                Whether it does.
            """
            if isinstance(node, ast.Name):
                return node.id in names
            return (
                isinstance(node, ast.Attribute)
                and node.attr == "Case"
                and isinstance(node.value, ast.Name)
                and node.value.id in modules
            )

        pending: list[tuple[ast.AST, tuple[str, ...]]] = [(tree, ())]
        while pending:
            node, owner = pending.pop()
            for child in ast.iter_child_nodes(node):
                named = isinstance(child, ast.FunctionDef | ast.ClassDef)
                pending.append((child, (*owner, child.name) if named else owner))
                if isinstance(child, ast.MatchClass):
                    tested: list[ast.AST] = [child.cls]
                elif isinstance(child, ast.Call) and (
                    isinstance(child.func, ast.Name) and child.func.id == "isinstance"
                ):
                    tested = list(ast.walk(child.args[1]))
                elif isinstance(child, ast.Compare):
                    tested = list(ast.walk(child))
                elif isinstance(child, ast.Tuple | ast.BinOp | ast.Dict):
                    tested = list(ast.iter_child_nodes(child))
                else:
                    continue
                if owner and any(is_case(item, names, modules) for item in tested):
                    found.add((path.relative_to(SOURCES).as_posix(), ".".join(owner)))
    return frozenset(found)


def _defaulted(module: QiecModule) -> QiecModule:
    """State the later branches of each case that read no field as its default.

    Parameters
    ----------
    module
        A module whose cases state one body for all their branches after the
        first, but for those that read a field.

    Returns
    -------
    QiecModule
        The module with those branches replaced by a default.
    """

    def reads(branch: CaseBranch) -> bool:
        """Whether a branch's body reads one of its fields.

        Parameters
        ----------
        branch
            The branch.

        Returns
        -------
        bool
            Whether it does.
        """
        fields = {field.name for field in branch.fields}
        return any(
            isinstance(node, Var) and node.local.name in fields
            for node in nodes(branch.body)
        )

    def rule(_original: object, node: object) -> object:
        """Contract one case.

        Parameters
        ----------
        _original
            The node before its parts were rewritten.
        node
            The node.

        Returns
        -------
        object
            The case with a default, or the node.
        """
        if not isinstance(node, Case):
            return node
        rest = [branch for branch in node.branches[1:] if not reads(branch)]
        if not rest:
            return node
        return node.with_(
            branches=tuple(branch for branch in node.branches if branch not in rest),
            otherwise=rest[-1].body,
        )

    return rewrite(module, rule)


def _named(module: QiecModule, name: str) -> NamedComputation:
    return next(item for item in module.computations if item.name == name)


def _clause(module: QiecModule, handler: str) -> Computation:
    """The body of a handler's one clause.

    Parameters
    ----------
    module
        The module declaring the handler.
    handler
        Its name.

    Returns
    -------
    Computation
        The body.
    """
    (clause,) = next(item for item in module.handlers if item.name == handler).clauses
    assert clause.body is not None
    return clause.body


def _table(module: QiecModule) -> Mapping[ComputationId, NamedComputation]:
    return {item.id: item for item in module.computations}


def _value(module: QiecModule) -> str:
    """What a module's entry returns, once the module is checked.

    Parameters
    ----------
    module
        The module.

    Returns
    -------
    str
        The value.
    """
    validate_module(module)
    return str(float(run_named(module, "run", (0.5,)).value))


def _form(body: Computation, module: QiecModule) -> str:
    """A computation's digest up to its locals and the scopes of its branches.

    Parameters
    ----------
    body
        The computation.
    module
        The module declaring its families.

    Returns
    -------
    str
        The digest of its expansion.
    """
    scope = StaticScopeId.derive("one scope")

    def rule(_original: object, node: object) -> object:
        return node.with_(scope=scope) if isinstance(node, CaseBranch) else node

    expanded = expanded_module(
        module.with_(
            computations=(module.computations[0].with_(body=body),), handlers=()
        )
    )
    return alpha_hash(rewrite(expanded.computations[0].body, rule))


def _forms(module: QiecModule) -> str:
    return " ".join(_form(item.body, module) for item in module.computations)


def _met(module: QiecModule) -> str:
    """A case whose branches meet before a request that is resumed twice."""
    discharged = discharge_module(module)
    meeting = _named(discharged.module, "meeting")
    assert discharged.obstacle("meeting") is None
    assert any(isinstance(node, Case) for node in nodes(meeting.body))
    return _form(meeting.body, module)


def _discharged(module: QiecModule) -> str:
    return _forms(discharge_module(module).module) + _value(
        discharge_module(module).module
    )


def _first_order(module: QiecModule) -> str:
    return _forms(first_order_module(module)) + _value(first_order_module(module))


def _evidence(module: QiecModule) -> str:
    return _forms(pass_evidence(module).module) + _value(pass_evidence(module).module)


def _elaborated(module: QiecModule) -> str:
    """A module whose higher-order requests are replaced by their elaboration."""
    (instance,) = (
        item.entry.instance for item in module.instances if item.name == "scoping"
    )
    (handler,) = (item.id for item in module.handlers if item.name == "elaboration")
    elaborated = elaborate_higher_order(
        module, (HigherOrderElaboration(instance=instance, handler=handler),)
    )
    validate_module(elaborated)
    return _forms(elaborated)


def _masked(module: QiecModule) -> str:
    """A body whose masks are written again after they are taken out."""
    generic = _named(module, "generic")
    bare = rewrite(
        generic.body, lambda _, node: node.body if isinstance(node, Mask) else node
    )
    masked = tunnel_body(generic.type, generic.parameters, bare)
    assert _form(masked, module) == _form(generic.body, module)
    return _form(masked, module)


def _reads(module: QiecModule) -> str:
    """The names each body reads, its callees, and whether it may be copied."""
    found = []
    for item in module.computations:
        callees, handlers = _references(item.body)
        found.append(sorted(_computation_reads(item.body)))
        found.append(sorted(map(str, (*callees, *handlers))))
        found.append([_can_duplicate(item.body)])
    return str(found)


def _specialized(module: QiecModule) -> str:
    entry = _named(module, "run").id
    return _value(specialize_recursive_state(module, entry))


def _nested(module: QiecModule) -> str:
    """The computations nested in a body, each once."""
    body = _named(module, "body").body
    return " ".join(sorted({_form(item, module) for item in _subcomputations(body)}))


def _inlined(module: QiecModule) -> str:
    return _form(
        inline_guard_calls(_named(module, "pick"), _table(module)).body, module
    )


def _fragment(module: QiecModule) -> str:
    """Whether the bodies of a guard's cases are in the decidable fragment."""
    admitted = GuardCarriers.of(module.families, module.constructors)
    answers = []
    for name in ("dim", "asked"):
        guard = _named(module, name)
        try:
            _check_fragment(guard, guard, admitted, {}, {})
        except RuleError as error:
            answers.append(str(error))
        else:
            answers.append("admitted")
    assert answers[0] == "admitted" and answers[1] != "admitted"
    return " ".join(answers)


def _total(module: QiecModule) -> str:
    prove_total((_named(module, "walk"),), _table(module))
    return "total"


def _undecreasing(module: QiecModule) -> str:
    """The refusal of a recursion whose default calls itself on what it was given."""
    walk = _named(module, "walk")
    again = Call(
        callee=walk.id,
        name=walk.name,
        static_arguments=(),
        arguments=tuple(Var(local=item) for item in walk.parameters),
        result_type=walk.type.result,
        effects=walk.type.effects,
        origin=walk.origin,
    )
    assert isinstance(walk.body, Case)
    looping = walk.with_(
        body=walk.body.with_(
            branches=tuple(
                branch if branch.fields else branch.with_(body=again)
                for branch in walk.body.branches
            ),
            otherwise=None if walk.body.otherwise is None else again,
        )
    )
    with pytest.raises(TotalityError) as error:
        prove_total((looping,), {**_table(module), walk.id: looping})
    return error.value.args[0]


def _linear(module: QiecModule) -> str:
    """What each authored clause may resume with, and what it asks for first."""
    paths = {
        tuple(map(str, path))
        for path in _shot_paths(_clause(module, "twice"), {}, [1000])
    }
    requests = {
        type(request).__name__
        for request, _ in _requests_and_continuations(_clause(module, "quits"), ())
    }
    reaches = _reaches(_clause(module, "quits"), {}, (), (), [1000])
    return f"{sorted(paths)} {sorted(requests)} {reaches} {module_linearity(module)}"


def _uses(module: QiecModule) -> str:
    return " ".join(
        str(resumption_use(_clause(module, name)))
        for name in ("tail", "after", "quits", "twice")
    )


def _requested(module: QiecModule) -> str:
    """The instances a graph check finds requests of."""
    seen: set[str] = set()
    _check_scoped_graph(
        module,
        _named(module, "late"),
        "these",
        lambda request: seen.add(str(request.instance)),
        allow_closed_cases=True,
    )
    assert len(seen) == 1
    return str(seen)


def _recursive_family(module: QiecModule) -> str:
    """The refusal of a case over a family with a field that is no scalar."""
    with pytest.raises(JvpUnsupported) as error:
        _check_scoped_graph(
            module,
            _named(module, "head"),
            "these",
            lambda request: None,
            allow_closed_cases=True,
        )
    return str(error.value)


def _finite(module: QiecModule) -> str:
    with pytest.raises(FiniteLawUnsupported) as error:
        _check_body(_named(module, "pick").body)
    return str(error.value)


def _pure(module: QiecModule) -> str:
    """The value a pure call compiles to, where the case's constructor is known."""
    discharged = discharge_module(module)
    values = []
    for name in ("red", "grey"):
        owner = _named(module, name)
        values.append(
            computation_value(
                owner.body, {}, REAL, owner, Callees(discharged, module), (name,)
            )
        )
    return str(values)


def _target(module: QiecModule) -> str:
    return str(_lower_target_ir(module))


def _stored(module: QiecModule) -> str:
    restored = deserialize(dumps(module))
    assert isinstance(restored, QiecModule) and restored == module
    return _value(restored)


def _identified(module: QiecModule) -> str:
    """Whether each part of a match takes part in its content digest."""
    pick = _named(module, "pick").body
    (case,) = (node for node in nodes(pick) if isinstance(node, Case))
    first = case.branches[0].body
    changed = [
        case.with_bodies(lambda body, part=part: first if body is part else body)
        for part in case.bodies[1:]
    ]
    return str(all(alpha_hash(item) != alpha_hash(case) for item in changed))


def _suspended(module: QiecModule) -> str:
    """A match on a hole: the hole the run stops at, and each filling's value."""
    values = []
    for name in ("Red", "Green"):
        run = run_named(module, "gap", ())
        assert isinstance(run.value, Indeterminate)
        needed = run.value.needed
        assert needed is not None
        filling = _named(module, name.lower()).body
        assert isinstance(filling, Return)
        filled = resume_run(run, {"colour": filling.value})
        assert isinstance(filled.value, torch.Tensor)
        values.append((needed.hole.name, filled.value.item()))
    return str(values)


def _stated(module: QiecModule) -> str:
    """The value a match compiles to as a statement of a program."""
    lowering = _Lowering(
        Callees(discharge_module(module), module),
        {},
        set(),
        "run",
        CallStep(
            name="value",
            call=QiecCallComputation(callee="pick"),
        ),
        None,
        {},
        {},
    )
    pick = _named(module, "pick")
    values = []
    for name in ("red", "grey"):
        call = _named(module, name).body
        assert isinstance(call, Call)
        values.append(
            lowering.statement(
                pick.body,
                Local(name="value", type=REAL),
                pick,
                {pick.parameters[0]: call.arguments[0]},
                "value",
                ("pick",),
            )
        )
    return str(values)


def _wasm(module: QiecModule) -> str:
    """Run a named branch, two defaults and a recursive call through the Wasm ABI."""
    from quivers.targets.wasm import compile_wasm
    from tests.qiec.test_wasm import Engine

    engine = Engine(compile_wasm(module, "run"))
    value = engine.call("run", {"v": 0.5}).item()
    assert value == 3221.0
    return str(value)


def _polynomial(module: QiecModule) -> str:
    """The refusal of a match in a polynomial law."""
    with pytest.raises(PolynomialLawUnsupported) as refused:
        check_polynomial_law(module, "toned", "toned")
    return str(refused.value)


type Probe = Callable[[QiecModule], str]

PROBES: Mapping[str, tuple[str, Probe]] = {
    "value": (_PLAIN, _value),
    "wasm": (_PLAIN, _wasm),
    "stored": (_PLAIN, _stored),
    "identity": (_PLAIN, _identified),
    "discharge": (_HANDLED, _discharged),
    "discharge-meeting": (_HANDLED, _met),
    "discharge-known": (_PLAIN, _discharged),
    "first-order": (_HANDLED, _first_order),
    "evidence": (_HANDLED, _evidence),
    "linearity": (_HANDLED, _linear),
    "resumption-use": (_HANDLED, _uses),
    "nested": (_HANDLED, _nested),
    "requested": (_HANDLED, _requested),
    "recursive-family": (_PLAIN, _recursive_family),
    "masks": (_HANDLED, _masked),
    "reads": (_PLAIN, _reads),
    "reads-of-a-default": (_HANDLED, _reads),
    "first-order-functions": (_FUNCTIONS, _first_order),
    "elaboration": (_SCOPED, _elaborated),
    "state": (_STATE, _specialized),
    "elaborated-operations": (_ELABORATED, _value),
    "inlined-guard": (_PLAIN, _inlined),
    "guard-fragment": (_GUARDS, _fragment),
    "total": (_PLAIN, _total),
    "undecreasing": (_PLAIN, _undecreasing),
    "finite-laws": (_PLAIN, _finite),
    "pure-calls": (_PLAIN, _pure),
    "target": (_PLAIN, _target),
    "suspended": (_HOLED, _suspended),
    "statement": (_PLAIN, _stated),
    "polynomial-laws": (_TONED, _polynomial),
}
"""What each probe reads of a module: a case with a default and its expansion agree."""

TESTED_ALONE: Mapping[tuple[str, str], str] = {
    ("transpile/qiec_ir.py", "_convert"): (
        "test_the_target_representation_refuses_a_default"
    ),
    ("qiec/_typed_key_outcome_plan.py", "_key_from_mapper"): (
        "test_a_key_mapper_with_a_default_is_read_without_the_plan"
    ),
    ("qiec/bernoulli_tensor_axis.py", "_case_axis"): (
        "test_a_tensor_case_with_a_default_is_not_recognized"
    ),
    ("qiec/bernoulli_tensor_axis.py", "_check_tensor_terms"): (
        "test_a_tensor_case_with_a_default_is_not_recognized"
    ),
}
"""The functions a default and its expansion need not agree in, since they
recognize one form and refuse any other, each with the test of that."""


@pytest.fixture(scope="module")
def modules() -> Mapping[str, tuple[QiecModule, QiecModule, QiecModule]]:
    """Each source as written, with defaults, and expanded again."""
    found = {}
    for source in {source for source, _ in PROBES.values()}:
        module = lower_qvr_to_qiec(parse(source))
        defaulted = _defaulted(module)
        found[source] = (module, defaulted, expanded_module(defaulted))
    return found


def test_the_probes_have_defaults_and_their_expansions_none(modules) -> None:
    def defaults(module: QiecModule) -> int:
        return sum(
            isinstance(node, Case) and node.otherwise is not None
            for node in nodes((module.computations, module.handlers))
        )

    assert [defaults(modules[source][0]) for source in modules] == [0] * len(modules)
    assert all(defaults(modules[source][1]) for source in modules)
    assert [defaults(modules[source][2]) for source in modules] == [0] * len(modules)


@pytest.mark.parametrize("name", PROBES)
def test_a_default_and_its_expansion_agree(name, modules) -> None:
    source, probe = PROBES[name]
    _, defaulted, expansion = modules[source]
    assert probe(defaulted) == probe(expansion)


@pytest.mark.parametrize(
    "name", ("value", "discharge", "state", "elaborated-operations")
)
def test_a_default_runs_as_the_branches_written_did(name, modules) -> None:
    written, defaulted, _ = modules[PROBES[name][0]]
    assert _value(defaulted) == _value(written)


def test_a_default_alone_does_not_hide_an_unadmitted_family(modules) -> None:
    _, defaulted, _ = modules[_PLAIN]
    head = _named(defaulted, "head")
    assert isinstance(head.body, Case) and head.body.otherwise is not None
    # Elimination drops the branches an instance makes impossible, which can
    # leave a case with its default only.
    alone = defaulted.with_(
        computations=tuple(
            item.with_(body=head.body.with_(branches=())) if item is head else item
            for item in defaulted.computations
        )
    )
    assert _recursive_family(alone) == _recursive_family(expanded_module(alone))


def test_a_tensor_case_with_a_default_is_not_recognized() -> None:
    source = """
family Mode : Type
    constructor Left : Mode
    constructor Right : Mode
    constructor Middle : Mode

instance random : Random

define mode(s : Real) : Mode !{} =
    if s > 0.0 then
        return Left
    else
        return Right

define sample_once(prob : Real) : Bool !{random} =
    perform random.sample[Bool](site("shared"), Bernoulli(probs=prob))

define chosen(s : Real, p : Real) : Bool !{random} =
    let route <- mode(s)
    case route
        Left =>
            let draw <- sample_once(p)
            return draw
        Right =>
            let draw <- sample_once(p)
            return draw
"""
    whole = source + "        Middle =>\n            return true\n"
    module = loads(whole).qiec
    assert isinstance(module, QiecModule)
    chosen = _named(module, "chosen")
    middle = next(item.id for item in module.constructors if item.name == "Middle")

    def contracted(_original: object, node: object) -> object:
        """State the branch of ``Middle`` as the default."""
        if not isinstance(node, Case):
            return node
        last = node.branch(middle)
        assert last is not None
        return node.with_(branches=node.branches[:2], otherwise=last.body)

    defaulted = chosen.with_(body=rewrite(chosen.body, contracted))
    assert _case_axis(module, chosen) is None
    assert _case_axis(module, defaulted) is None
    two = loads(source.replace("    constructor Middle : Mode\n", "")).qiec
    assert isinstance(two, QiecModule)
    assert _case_axis(two, _named(two, "chosen")) is not None


def test_the_target_representation_refuses_a_default(modules) -> None:
    _, defaulted, expansion = modules[_PLAIN]
    _convert(_named(expansion, "pick").body)
    with pytest.raises(TypeError, match="as its expansion"):
        _convert(_named(defaulted, "pick").body)


def test_a_key_mapper_with_a_default_is_read_without_the_plan() -> None:
    """The keyed query of a deduction gives the same masses either way."""
    module = loads(keyed_source(True)).qiec
    assert isinstance(module, QiecModule)
    (grouping,) = (
        handler.foreign
        for handler in module.handlers
        if isinstance(handler.foreign, DeductionOutcomeGrouping)
    )

    def rule(_original: object, node: object) -> object:
        """State the end of the raw rows as the mapper's default."""
        if not isinstance(node, Case) or not node.branches:
            return node
        ends = [item for item in node.branches if item.constructor in raw_ends]
        if not ends or len(node.branches) != 2:
            return node
        rest = tuple(item for item in node.branches if item is not ends[0])
        return node.with_(branches=rest, otherwise=ends[0].body)

    raw_ends = {
        item.id
        for item in module.constructors
        if not item.fields and item.name.startswith("Forms") and "utcome" in item.name
    }
    defaulted = module.with_(
        computations=tuple(
            item.with_(body=rewrite(item.body, rule)) for item in module.computations
        )
    )
    validate_module(defaulted)
    found = []
    for item in (module, defaulted):
        run = run_program(
            item,
            "raw",
            data={"sentence": ("x", "y")},
            sites={},
            parameters={
                f"Forms.lex.{position}": torch.tensor(value, dtype=torch.float64)
                for position, value in enumerate((-0.33, -0.91, -0.4))
            },
        )
        masses = {}
        row = run.value
        while isinstance(row, RuntimeConstructor) and row.fields:
            meaning, weight, row = row.fields
            assert isinstance(meaning, RuntimeConstructor)
            assert isinstance(weight, torch.Tensor)
            masses[meaning.constructor] = weight.item()
        planned = any(
            event.event == "deduction.grouped_outcomes.plan"
            for event in run.result.trace
        )
        found.append((masses, planned))
    assert grouping is not None
    assert found[0][1] and not found[1][1]
    assert found[0][0].keys() == found[1][0].keys() and len(found[0][0]) == 2
    for key, mass in found[0][0].items():
        assert found[1][0][key] == pytest.approx(mass, abs=1e-12)


def test_a_probe_enters_every_function_that_tests_for_a_case(modules) -> None:
    readers = _case_readers()
    assert TESTED_ALONE.keys() <= readers
    assert all(callable(globals()[test]) for test in TESTED_ALONE.values())
    names = {(file, name.rsplit(".", 1)[-1]): (file, name) for file, name in readers}
    entered: set[tuple[str, str]] = set()
    held: dict[int, tuple[QiecModel, bool]] = {}

    def holds(value: object) -> bool:
        """Whether a case with a default is reachable from an argument."""
        if isinstance(value, tuple | list):
            return any(holds(item) for item in value)
        if not isinstance(value, QiecModel):
            return False
        if id(value) not in held:
            held[id(value)] = (
                value,
                any(
                    isinstance(node, Case) and node.otherwise is not None
                    for node in nodes(value)
                ),
            )
        return held[id(value)][1]

    def start(code: CodeType, _offset: int) -> object:
        path = Path(code.co_filename)
        if not path.is_relative_to(SOURCES):
            return sys.monitoring.DISABLE
        key = names.get((path.relative_to(SOURCES).as_posix(), code.co_name))
        if key is None:
            return sys.monitoring.DISABLE
        frame = sys._getframe(1)
        if key not in entered and any(
            holds(value) for name, value in frame.f_locals.items() if name != "self"
        ):
            entered.add(key)
        return None

    tool = next(item for item in range(6) if sys.monitoring.get_tool(item) is None)
    sys.monitoring.use_tool_id(tool, "case readers")
    sys.monitoring.register_callback(tool, sys.monitoring.events.PY_START, start)
    sys.monitoring.set_events(tool, sys.monitoring.events.PY_START)
    try:
        for source, probe in PROBES.values():
            probe(_defaulted(modules[source][0]))
    finally:
        sys.monitoring.set_events(tool, sys.monitoring.events.NO_EVENTS)
        sys.monitoring.free_tool_id(tool)
    assert sorted(readers - entered) == sorted(TESTED_ALONE)
