"""Elaborate or compile a nominal reverse graph with immutable cotangents."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import count
from math import isfinite
from typing import Literal

from quivers.qiec.checking import KernelError
from quivers.qiec.discharge import discharge_computation
from quivers.qiec.effects import (
    EMPTY_ROW,
    ComputationType,
    EffectRequest,
    EffectRow,
    HandlerClauseDef,
    HandlerDef,
    HandlerReturnClauseDef,
    OperationDef,
    ResumptionGrade,
)
from quivers.qiec.identifiers import (
    ConstructorId,
    EffectInstanceId,
    HandlerId,
    OperationId,
    SourceOrigin,
    StaticScopeId,
)
from quivers.qiec.module import NamedComputation, QiecModule, validate_module
from quivers.qiec.primitives import PRIMITIVES
from quivers.qiec.terms import (
    Bind,
    Case,
    CaseBranch,
    CaseMotive,
    Computation,
    ConditionalValue,
    ConstructorValue,
    Handle,
    If,
    LetBinding,
    LetValue,
    LiteralValue,
    Local,
    Perform,
    PrimitiveApplication,
    Projection,
    Resume,
    Return,
    TupleValue,
    Value,
    Var,
)
from quivers.qiec.types import BOOL, INT, REAL, TypeApplication, TypeExpr, product_type

_MAX_VERTICES = 6
_MAX_COMPILED_VERTICES = 256
_MAX_SINK_DEPTH = 15
_MAX_SINK_COMPARISONS = 256
_ZERO = LiteralValue(value=0.0, type=REAL)
_ONE = LiteralValue(value=1.0, type=REAL)
_SINK_CHOICE = product_type(INT, REAL)
_MULTISHOT_SHAPE = "qiec-reverse-multishot-shape"
_MULTISHOT_LIMIT = "qiec-reverse-multishot-limit"


type _BinaryOperation = Literal["add", "mul", "div"]


@dataclass(frozen=True)
class _SeedVertex:
    """One checked input or literal and the source request that binds it.

    Parameters
    ----------
    value : Value
        The checked parameter reference or Real literal.
    origin : SourceOrigin
        The source seed request's origin.
    """

    value: Value
    origin: SourceOrigin


@dataclass(frozen=True)
class _BinaryVertex:
    """The ordered operand occurrences of an arithmetic vertex.

    Parameters
    ----------
    operation : {"add", "mul", "div"}
        The arithmetic used at this vertex.
    left, right : int
        The two operand slots in source order, possibly equal.
    origin : SourceOrigin
        The source arithmetic request's origin.
    """

    operation: _BinaryOperation
    left: int
    right: int
    origin: SourceOrigin


type _ReverseVertex = _SeedVertex | _BinaryVertex


@dataclass(frozen=True)
class _SinkGuard:
    """A strict comparison and its two lazy choices of output slot.

    Parameters
    ----------
    left, right : int
        The operand positions in the common primal table.
    then, otherwise : int or _SinkGuard
        The selected output or next comparison for each outcome.
    origin : SourceOrigin
        The authored comparison's source location.
    """

    left: int
    right: int
    then: _ReverseSink
    otherwise: _ReverseSink
    origin: SourceOrigin


type _ReverseSink = int | _SinkGuard


def _source_sink(
    term: Computation,
    instance: EffectInstanceId,
    operations: dict[str, OperationDef],
    positions: dict[Local, int],
) -> _ReverseSink:
    """Check a lazy decision that only compares or selects existing vertices.

    Parameters
    ----------
    term : Computation
        The decision after the common vertex allocations.
    instance : EffectInstanceId
        The nominal instance that owns the vertices and requests.
    operations : dict of str to OperationDef
        The checked operations of that instance.
    positions : dict of Local to int
        The position of each local vertex in allocation order.

    Returns
    -------
    int or _SinkGuard
        A terminal output slot or a checked decision selecting one.
    """
    less = operations.get("less")
    comparisons = 0

    def visit(current: Computation, depth: int) -> _ReverseSink:
        """Check one decision subtree and charge any visited comparison.

        Parameters
        ----------
        current : Computation
            The source subtree to check.
        depth : int
            The number of strict comparisons enclosing this subtree.

        Returns
        -------
        int or _SinkGuard
            The output slot or decision represented by this subtree.

        Raises
        ------
        KernelError
            The decision violates a vertex, ownership, or budget check.
        """
        nonlocal comparisons
        if isinstance(current, Perform):
            request = current.request
            if (
                request.instance == instance
                and request.operation == operations["stop"].id
                and isinstance(chosen := request.arguments[0], Var)
                and chosen.local in positions
            ):
                return positions[chosen.local]
            raise KernelError(
                "reverse source must stop on a vertex of its own instance",
                "qiec-reverse-shape",
            )
        if (
            less is None
            or not isinstance(current, Bind)
            or not isinstance(current.first, Perform)
            or current.first.request.instance != instance
            or current.first.request.operation != less.id
            or not isinstance(branch := current.then, If)
            or branch.condition != Var(local=current.binder)
        ):
            raise KernelError(
                "reverse sink selection must branch immediately on a comparison "
                "of its own instance or stop on one of its vertices",
                "qiec-reverse-shape",
            )
        if depth == _MAX_SINK_DEPTH or comparisons == _MAX_SINK_COMPARISONS:
            raise KernelError(
                f"reverse sink selection exceeds {_MAX_SINK_DEPTH} nested or "
                f"{_MAX_SINK_COMPARISONS} total comparisons",
                "qiec-reverse-sink-limit",
            )
        left, right = current.first.request.arguments
        if (
            not isinstance(left, Var)
            or left.local not in positions
            or not isinstance(right, Var)
            or right.local not in positions
        ):
            raise KernelError(
                "reverse comparison requires vertices of its instance",
                "qiec-reverse-shape",
            )
        comparisons += 1
        return _SinkGuard(
            positions[left.local],
            positions[right.local],
            visit(branch.then, depth + 1),
            visit(branch.otherwise, depth + 1),
            current.first.request.origin.origin,
        )

    return visit(term, 0)


def _source_vertices(
    entry: NamedComputation,
    instance: EffectInstanceId,
    handler: HandlerDef,
    operations: dict[str, OperationDef],
    *,
    maximum: int,
    limit_code: str,
) -> tuple[tuple[_ReverseVertex, ...], _ReverseSink]:
    """Check sequential allocation and collect the ordered operand slots.

    Parameters
    ----------
    entry : NamedComputation
        The source entry with its original requests.
    instance : EffectInstanceId
        The one lexical reverse instance.
    handler : HandlerDef
        Its linear handler signature.
    operations : dict[str, OperationDef]
        The checked seed, arithmetic and stop operations.
    maximum : int
        The largest graph supported by the selected elaboration.
    limit_code : str
        The diagnostic code for exceeding that maximum.

    Returns
    -------
    tuple
        The vertices in allocation order and the lazy output-slot selection.

    Raises
    ------
    KernelError
        If the source control, scope, inputs, size, allocation or stop fails.
    """
    term = entry.body
    if (
        entry.telescope
        or entry.type.effects != EMPTY_ROW
        or any(parameter.type != REAL for parameter in entry.parameters)
        or not isinstance(term, Handle)
        or term.instance != instance
        or term.handler != handler.id
        or term.arguments
        or term.static_arguments
    ):
        raise KernelError(
            "reverse differentiation needs one closed named handler",
            "qiec-reverse-shape",
        )
    term = term.computation
    positions: dict[Local, int] = {}
    vertices: list[_ReverseVertex] = []
    binary: dict[OperationId, _BinaryOperation] = {
        operations["add"].id: "add",
        operations["mul"].id: "mul",
    }
    if (division := operations.get("div")) is not None:
        binary[division.id] = "div"
    while isinstance(term, Bind):
        node = term.first
        if not isinstance(node, Perform) or node.request.instance != instance:
            raise KernelError(
                "a reverse vertex must use the active named instance",
                "qiec-reverse-shape",
            )
        request = node.request
        name = request.operation
        if (less := operations.get("less")) is not None and name == less.id:
            break
        if len(vertices) == maximum:
            raise KernelError(f"reverse source exceeds {maximum} vertices", limit_code)
        if name != operations["seed"].id and name not in binary:
            raise KernelError(
                "a reverse vertex must be seeded or use checked arithmetic",
                "qiec-reverse-shape",
            )
        slot, *operands = request.arguments
        position = len(vertices)
        if (
            not isinstance(slot, LiteralValue)
            or slot.type != INT
            or type(slot.value) is not int
            or slot.value != position
        ):
            raise KernelError(
                "reverse vertex slots must be fresh and consecutive",
                "qiec-reverse-shape",
            )
        origin = request.origin.origin
        if position < len(entry.parameters):
            if name != operations["seed"].id or operands != [
                Var(local=entry.parameters[position])
            ]:
                raise KernelError(
                    "reverse source must seed each input once in parameter order",
                    "qiec-reverse-shape",
                )
            vertices.append(_SeedVertex(operands[0], origin))
        elif name == operations["seed"].id:
            (constant,) = operands
            if (
                not isinstance(constant, LiteralValue)
                or constant.type != REAL
                or isinstance(constant.value, bool)
                or not isinstance(constant.value, (int, float))
                or (isinstance(constant.value, float) and not isfinite(constant.value))
            ):
                raise KernelError(
                    "a reverse seed after the inputs must be a Real constant",
                    "qiec-reverse-shape",
                )
            vertices.append(_SeedVertex(constant, origin))
        else:
            left, right = operands
            if (
                not isinstance(left, Var)
                or left.local not in positions
                or not isinstance(right, Var)
                or right.local not in positions
            ):
                raise KernelError(
                    "reverse operands must be earlier vertices of the same instance",
                    "qiec-reverse-shape",
                )
            vertices.append(
                _BinaryVertex(
                    binary[name],
                    positions[left.local],
                    positions[right.local],
                    origin,
                )
            )
        positions[term.binder] = position
        term = term.then
    if len(vertices) < max(1, len(entry.parameters)):
        raise KernelError(
            "reverse source must stop on a vertex of its own instance",
            "qiec-reverse-shape",
        )
    return tuple(vertices), _source_sink(term, instance, operations, positions)


class _ReverseHandler:
    """Generate the authored handler for the checked, numbered source DAG.

    Parameters
    ----------
    module : QiecModule
        The module owning generated terms.
    handler : HandlerDef
        The checked nominal linear signature.
    constructor : ConstructorId
        The private carrier's primal and vertex slot constructor.
    vertices : int
        The exact finite size of the cotangent vector.
    """

    def __init__(
        self,
        module: QiecModule,
        handler: HandlerDef,
        constructor: ConstructorId,
        vertices: int,
    ) -> None:
        self.module = module
        self.handler = handler
        self.constructor = constructor
        self.vertices = vertices

    def origin(self, name: str, role: str) -> SourceOrigin:
        """Derive a generated term's stable identity.

        Parameters
        ----------
        name, role : str
            Its clause name and function in the generated body.

        Returns
        -------
        SourceOrigin
            The normal origin in the input module's protocol.
        """
        return SourceOrigin(
            module=self.module.module,
            source_protocol=self.module.source_protocol,
            structural_path=("reverse", str(self.handler.id), name, role),
            role=role,
        )

    def primitive(self, name: str, *arguments: Value) -> PrimitiveApplication:
        """Use one ordinary pure QIEC primitive.

        Parameters
        ----------
        name : str
            The nominal primitive's registry name.
        arguments : Value
            The primitive's actual input values.

        Returns
        -------
        PrimitiveApplication
            The checked pure term.
        """
        return _scalar_operation(name, self.origin(name, "coefficient"), *arguments)

    def at(self, slot: Value, position: int, coefficient: Value) -> Value:
        """Select a coefficient at exactly one statically admitted slot.

        Parameters
        ----------
        slot : Value
            The source vertex identity.
        position : int
            The candidate index in the finite vector.
        coefficient : Value
            The Real coefficient to keep if it matches.

        Returns
        -------
        Value
            The coefficient at that index, or zero.
        """
        index = LiteralValue(value=position, type=INT)
        test = self.primitive("eq_int", slot, index)
        return self.primitive("select_real", test, coefficient, _ZERO)

    def number(self, primal: Value, slot: Value) -> ConstructorValue:
        """Construct one carrier value with its retained primal and slot.

        Parameters
        ----------
        primal, slot : Value
            The scalar result and allocated vertex identity.

        Returns
        -------
        ConstructorValue
            The nominal number of the active reverse scope.
        """
        return ConstructorValue(
            constructor=self.constructor,
            static_arguments=(),
            fields=(primal, slot),
            result_type=self.handler.input_type,
        )

    def split(
        self, name: str, number: Local, fields: tuple[Local, Local], then: Computation
    ) -> Case:
        """Read the primal and slot inside the generated operation.

        Parameters
        ----------
        name : str
            The known operation or return clause.
        number : Local
            The nominal carrier being read.
        fields : tuple[Local, Local]
            The Real primal and Int slot binders.
        then : Computation
            The ordinary handler body in their scope.

        Returns
        -------
        Case
            The exhaustive match on the carrier's one constructor.
        """
        return Case(
            scrutinee=Var(local=number),
            motive=CaseMotive(indices=(), result_type=self.handler.output_type),
            branches=(
                CaseBranch(
                    constructor=self.constructor,
                    static_arguments=(),
                    fields=fields,
                    body=then,
                    scope=StaticScopeId.derive(
                        str(self.origin(name, number.name).site_id())
                    ),
                ),
            ),
        )

    def result(self, primal: Value, adjoints: tuple[Value, ...]) -> TupleValue:
        """Return a primal and the complete immutable cotangent vector.

        Parameters
        ----------
        primal : Value
            The selected output value.
        adjoints : tuple[Value, ...]
            The cotangents in source vertex order.

        Returns
        -------
        TupleValue
            The ordinary product of Real values.
        """
        return TupleValue(
            items=(primal, *adjoints), result_type=self.handler.output_type
        )

    def return_clause(self) -> HandlerReturnClauseDef:
        """Seed unit cotangent at the selected output when the body returns.

        Returns
        -------
        HandlerReturnClauseDef
            The authored initialization of the reverse sweep.
        """
        chosen = Local(name="chosen", type=self.handler.input_type)
        primal, slot = Local(name="primal", type=REAL), Local(name="slot", type=INT)
        adjoints = tuple(
            self.at(Var(local=slot), position, _ONE)
            for position in range(self.vertices)
        )
        terminal = Return(value=self.result(Var(local=primal), adjoints))
        return HandlerReturnClauseDef(
            binder=chosen, body=self.split("return", chosen, (primal, slot), terminal)
        )

    def update(
        self,
        name: str,
        previous: Local,
        output_slot: Var,
        left: tuple[Var, Var],
        right: tuple[Var, Var],
        quotient: Var | None = None,
    ) -> Return:
        """Accumulate both edges in the answer of the already-resumed continuation.

        Parameters
        ----------
        name : {"add", "mul", "div"}
            The vertex's own arithmetic primitive.
        previous : Local
            The immutable answer returned by the continuation.
        output_slot : Var
            The index of the current vertex.
        left, right : tuple[Var, Var]
            The primal and slot of each incoming operand edge.
        quotient : Var or None, optional
            The checked primal quotient already evaluated before resumption.

        Returns
        -------
        Return
            A fresh answer carrying the two post-resumption contributions.
        """
        prior = Var(local=previous)
        adjoints = tuple(
            Projection(value=prior, position=i + 1, result_type=REAL)
            for i in range(self.vertices)
        )
        output_cotangent: Value = _ZERO
        for i, cotangent in enumerate(adjoints):
            output_cotangent = self.primitive(
                "add_real", output_cotangent, self.at(output_slot, i, cotangent)
            )
        weight = Local(name="weight", type=REAL)
        left_weight = Local(name="left_weight", type=REAL)
        right_weight = Local(name="right_weight", type=REAL)
        weight_value = Var(local=weight)
        x, x_slot = left
        y, y_slot = right
        if quotient is not None:
            dx: Value = self.primitive("strict_div_real", weight_value, y)
            # Check the denominator contribution at working precision.
            dy: Value = self.primitive(
                "strict_div_real",
                self.primitive(
                    "neg_real",
                    self.primitive("mul_real", quotient, Var(local=left_weight)),
                ),
                _ONE,
            )
        elif name == "add":
            dx = dy = weight_value
        else:
            dx = self.primitive("mul_real", weight_value, y)
            dy = self.primitive("mul_real", weight_value, x)
        additions = tuple(
            self.primitive(
                "add_real",
                cotangent,
                self.primitive(
                    "add_real",
                    self.at(x_slot, i, Var(local=left_weight)),
                    self.at(y_slot, i, Var(local=right_weight)),
                ),
            )
            for i, cotangent in enumerate(adjoints)
        )
        primal = Projection(value=prior, position=0, result_type=REAL)
        return Return(
            value=LetValue(
                bindings=(
                    LetBinding(binder=weight, value=output_cotangent),
                    LetBinding(binder=left_weight, value=dx),
                    LetBinding(binder=right_weight, value=dy),
                ),
                body=self.result(primal, additions),
                result_type=self.handler.output_type,
            )
        )

    def clause(self, operation: OperationDef) -> HandlerClauseDef:
        """Generate a linear clause for a vertex, comparison or stop.

        Parameters
        ----------
        operation : OperationDef
            The actual registered nominal operation.

        Returns
        -------
        HandlerClauseDef
            An authored clause, with the reverse update after resumption.
        """
        name = operation.name
        parameters = tuple(
            Local(name=f"argument_{i}", type=argument.type)
            for i, argument in enumerate(operation.arguments)
        )
        resume = self.origin(name, "resume")
        if name == "seed":
            slot, primal = (Var(local=parameter) for parameter in parameters)
            body: Computation = Resume(value=self.number(primal, slot), origin=resume)
        elif name == "stop":
            body = Resume(value=Var(local=parameters[0]), origin=resume)
        else:
            left = (Local(name="x", type=REAL), Local(name="x_slot", type=INT))
            right = (Local(name="y", type=REAL), Local(name="y_slot", type=INT))
            x, x_slot = (Var(local=local) for local in left)
            y, y_slot = (Var(local=local) for local in right)
            if name == "less":
                continuation: Computation = Resume(
                    value=self.primitive("strict_lt_real", x, y), origin=resume
                )
            else:
                slot = Var(local=parameters[0])
                quotient: Var | None = None
                if name == "div":
                    quotient = Var(local=Local(name="quotient", type=REAL))
                    primal: Value = quotient
                else:
                    primal = self.primitive(f"{name}_real", x, y)
                previous = Local(name="answer", type=self.handler.output_type)
                continuation = Bind(
                    first=Resume(value=self.number(primal, slot), origin=resume),
                    binder=previous,
                    then=self.update(
                        name, previous, slot, (x, x_slot), (y, y_slot), quotient
                    ),
                )
                if quotient is not None:
                    continuation = Bind(
                        first=Return(value=self.primitive("strict_div_real", x, y)),
                        binder=quotient.local,
                        then=continuation,
                    )
            body = self.split(
                name,
                parameters[-2],
                left,
                self.split(name, parameters[-1], right, continuation),
            )
        return HandlerClauseDef(
            operation=operation.id,
            grade=ResumptionGrade.LINEAR,
            parameters=parameters,
            body=body,
        )


def _checked_reverse_graph(
    module: QiecModule,
    instance: EffectInstanceId,
    handler: HandlerId,
    constructor: ConstructorId,
    *,
    maximum: int,
    limit_code: str,
) -> tuple[
    HandlerDef, tuple[OperationDef, ...], tuple[_ReverseVertex, ...], _ReverseSink
]:
    """Check the source and its nominal linear handler signature together.

    Parameters
    ----------
    module : QiecModule
        The module containing the selected graph and its declarations.
    instance : EffectInstanceId
        The actual declared lexical reverse instance.
    handler : HandlerId
        Its total grade-one handler.
    constructor : ConstructorId
        Its nominal constructor with Real and Int fields.
    maximum : int
        The largest graph supported by the selected elaboration.
    limit_code : str
        The diagnostic code for exceeding that maximum.

    Returns
    -------
    tuple
        The handler, its operations, the vertices and the slot selection.

    Raises
    ------
    KernelError
        If module validation or the nominal graph contract fails.
    """
    if len(module.computations) != 1:
        raise KernelError(
            "reverse differentiation needs one selected source entry",
            "qiec-reverse-shape",
        )
    registry = validate_module(module)
    declaration = registry.handler(handler)
    entry = next(
        (item.entry for item in module.instances if item.entry.instance == instance),
        None,
    )
    if entry is None or declaration.effect != entry.effect:
        raise KernelError(
            "reverse differentiation needs its declared nominal instance",
            "qiec-reverse-shape",
        )
    vertex = registry.constructor(constructor)
    family = registry.families[vertex.family]
    if (
        not family.closed
        or family.parameters
        or family.indices
        or family.constructors != (vertex.id,)
        or vertex.telescope
        or tuple(field.type for field in vertex.fields) != (REAL, INT)
    ):
        raise KernelError(
            "a reverse carrier needs one nominal Real and Int pair",
            "qiec-reverse-shape",
        )
    number = TypeApplication(constructor=family.type_constructor, arguments=())
    interface = registry.effects[entry.effect.id]
    operations = {op.name: op for op in interface.operations}
    expected = {
        "seed": ((INT, REAL), number),
        "add": ((INT, number, number), number),
        "mul": ((INT, number, number), number),
        "stop": ((number,), number),
    }
    if "div" in operations:
        expected["div"] = ((INT, number, number), number)
    if "less" in operations:
        expected["less"] = ((number, number), BOOL)
    actual = {
        op.name: (tuple(arg.type for arg in op.arguments), op.result_type)
        for op in interface.operations
    }
    if (
        interface.telescope
        or any(op.telescope for op in operations.values())
        or actual != expected
    ):
        raise KernelError(
            "reverse operations do not match their nominal carrier",
            "qiec-reverse-shape",
        )
    if (
        declaration.input_type != number
        or declaration.implementation != "foreign"
        or declaration.foreign is not None
        or not declaration.total
        or declaration.telescope
        or declaration.parameters
        or declaration.return_clause is not None
        or declaration.introduced != EMPTY_ROW
        or any(
            clause.grade is not ResumptionGrade.LINEAR for clause in declaration.clauses
        )
    ):
        raise KernelError(
            "reverse differentiation needs its total linear handler signature",
            "qiec-reverse-shape",
        )
    vertices, chosen = _source_vertices(
        module.computations[0],
        instance,
        declaration,
        operations,
        maximum=maximum,
        limit_code=limit_code,
    )
    if declaration.output_type != product_type(*((REAL,) * (len(vertices) + 1))):
        raise KernelError(
            "reverse answer needs the primal and one Real cotangent per vertex",
            "qiec-reverse-shape",
        )
    return declaration, tuple(operations.values()), vertices, chosen


def elaborate_reverse_diff(
    module: QiecModule,
    instance: EffectInstanceId,
    handler: HandlerId,
    constructor: ConstructorId,
) -> QiecModule:
    """Fill a named reverse handler with a bounded immutable cotangent sweep.

    The source seeds its Real parameters in order, can seed Real constants
    thereafter, and adds, multiplies or divides earlier vertices. Division
    requires a nominal `div` operation with the same carrier and grade as
    `mul`. Each reached divisor must be finite and nonzero, and each
    quotient and quotient contribution must be finite. A terminal stop
    chooses the output vertex. Optional named comparisons may choose
    between stops on that same graph. Each reached comparison needs finite
    distinct primals and resumes once with its Boolean result. Arithmetic
    clauses resume once with the primal, then update both operand slots in
    the returned answer. The answer consists of the primal followed by one cotangent
    per vertex in source order. Parameter cotangents come first.

    Parameters
    ----------
    module : QiecModule
        One checked named reverse graph with an optional lazy sink selection.
    instance : EffectInstanceId
        The actual declared lexical reverse instance.
    handler : HandlerId
        Its total grade-one handler signature.
    constructor : ConstructorId
        Its one nominal constructor with Real and Int fields.

    Returns
    -------
    QiecModule
        The ordinary revalidated module with an authored reverse handler.

    Raises
    ------
    KernelError
        If the numeric carrier, signature or source violates the exact
        graph shape. The code `qiec-reverse-limit` identifies a graph
        with more than six vertices. The code `qiec-reverse-sink-limit`
        identifies more than 15 nested or 256 total comparisons.
    """
    declaration, operations, vertices, _ = _checked_reverse_graph(
        module,
        instance,
        handler,
        constructor,
        maximum=_MAX_VERTICES,
        limit_code="qiec-reverse-limit",
    )
    builder = _ReverseHandler(module, declaration, constructor, len(vertices))
    authored = declaration.with_(
        implementation="authored",
        return_clause=builder.return_clause(),
        clauses=tuple(builder.clause(operation) for operation in operations),
    )
    lowered = module.with_(
        handlers=tuple(
            authored if item.id == handler else item for item in module.handlers
        )
    )
    validate_module(lowered)
    return lowered


def _scalar_operation(
    name: str, origin: SourceOrigin, *arguments: Value
) -> PrimitiveApplication:
    """Create a scalar primitive at its associated source request.

    Parameters
    ----------
    name : str
        The registered scalar operation.
    origin : SourceOrigin
        The source request associated with the primitive.
    arguments : Value
        The checked operands in order.

    Returns
    -------
    PrimitiveApplication
        The pure scalar term.
    """
    primitive = PRIMITIVES[name]
    return PrimitiveApplication(
        primitive=primitive.id,
        name=primitive.name,
        arguments=arguments,
        result_type=primitive.result,
        origin=origin,
    )


def _compiled_sink(sink: _ReverseSink, primals: list[Var]) -> Value:
    """Select the output slot and primal using only reached comparisons.

    Parameters
    ----------
    sink : int or _SinkGuard
        The checked output slot or decision that selects it.
    primals : list of Var
        References to the common primal bindings, in vertex order.

    Returns
    -------
    Value
        The selected slot and its primal as a checked pair.
    """
    if isinstance(sink, int):
        return TupleValue(
            items=(LiteralValue(value=sink, type=INT), primals[sink]),
            result_type=_SINK_CHOICE,
        )
    return ConditionalValue(
        condition=_scalar_operation(
            "strict_lt_real", sink.origin, primals[sink.left], primals[sink.right]
        ),
        then=_compiled_sink(sink.then, primals),
        otherwise=_compiled_sink(sink.otherwise, primals),
        result_type=_SINK_CHOICE,
    )


def _compiled_body(
    entry: NamedComputation, vertices: tuple[_ReverseVertex, ...], chosen: _ReverseSink
) -> Return:
    """Bind every primal and adjoint in dependency order.

    Parameters
    ----------
    entry : NamedComputation
        The source entry providing parameters and the result type.
    vertices : tuple[_ReverseVertex, ...]
        The checked vertices in allocation order.
    chosen : int or _SinkGuard
        The terminal output slot or the finite lazy decision selecting it.

    Returns
    -------
    Return
        One flat value binding sequence producing the primal and adjoints.
    """
    used = {parameter.name for parameter in entry.parameters}
    bindings: list[LetBinding] = []
    supply = count()

    def bind(value: Value, type_: TypeExpr = REAL) -> Var:
        """Append one binding and return its reference.

        Parameters
        ----------
        value : Value
            The Real value to bind in the generated sequence.
        type_ : TypeExpr
            The result type of the bound value.

        Returns
        -------
        Var
            The fresh reference.
        """
        # Target name sanitization cannot turn a different source name into
        # one of these ASCII alphanumeric names.
        name = next(
            f"reverseValue{i}" for i in supply if f"reverseValue{i}" not in used
        )
        binder = Local(name=name, type=type_)
        bindings.append(LetBinding(binder=binder, value=value))
        return Var(local=binder)

    primals: list[Var] = []
    for vertex in vertices:
        value = (
            vertex.value
            if isinstance(vertex, _SeedVertex)
            else _scalar_operation(
                "strict_div_real"
                if vertex.operation == "div"
                else f"{vertex.operation}_real",
                vertex.origin,
                primals[vertex.left],
                primals[vertex.right],
            )
        )
        primals.append(bind(value))

    pending: list[list[Value]] = [[] for _ in vertices]
    primal: Value
    if isinstance(chosen, int):
        primal = primals[chosen]
        pending[chosen].append(_ONE)
    else:
        selection = bind(_compiled_sink(chosen, primals), _SINK_CHOICE)
        selected = Projection(value=selection, position=0, result_type=INT)
        primal = Projection(value=selection, position=1, result_type=REAL)
        for slot, vertex in enumerate(vertices):
            at_slot = _scalar_operation(
                "eq_int", vertex.origin, selected, LiteralValue(value=slot, type=INT)
            )
            pending[slot].append(
                _scalar_operation("select_real", vertex.origin, at_slot, _ONE, _ZERO)
            )
    adjoints: list[Var] = []
    for slot in reversed(range(len(vertices))):
        vertex = vertices[slot]
        terms = iter(pending[slot])
        total = next(terms, _ZERO)
        for term in terms:
            total = bind(_scalar_operation("add_real", vertex.origin, total, term))
        cotangent = bind(total)
        adjoints.append(cotangent)
        if isinstance(vertex, _BinaryVertex) and vertex.operation == "div":
            origin = vertex.origin
            left = bind(
                _scalar_operation(
                    "strict_div_real", origin, cotangent, primals[vertex.right]
                )
            )
            pending[vertex.left].append(left)
            right = _scalar_operation(
                "neg_real",
                origin,
                _scalar_operation("mul_real", origin, primals[slot], left),
            )
            pending[vertex.right].append(
                bind(_scalar_operation("strict_div_real", origin, right, _ONE))
            )
        elif isinstance(vertex, _BinaryVertex):
            # The two positions are separate edges even when their slots agree.
            for predecessor, other in (
                (vertex.left, vertex.right),
                (vertex.right, vertex.left),
            ):
                contribution = (
                    cotangent
                    if vertex.operation == "add"
                    else _scalar_operation(
                        "mul_real", vertex.origin, cotangent, primals[other]
                    )
                )
                pending[predecessor].append(contribution)

    result_type = entry.type.result
    result = TupleValue(items=(primal, *reversed(adjoints)), result_type=result_type)
    return Return(
        value=LetValue(bindings=tuple(bindings), body=result, result_type=result_type)
    )


def compile_reverse_diff(
    module: QiecModule,
    instance: EffectInstanceId,
    handler: HandlerId,
    constructor: ConstructorId,
) -> QiecModule:
    """Compile a checked nominal reverse graph to an immutable pure computation.

    The compiled module contains the specialized computation and its entry
    points. Its arithmetic retains source vertex origins and emits no
    original operation events. Use `elaborate_reverse_diff` to run the
    named handler and observe those events.

    Each binary vertex adds one primal operation and sends a contribution
    along each ordered operand edge, including two uses of the same
    operand. All contributions to a vertex are added before its adjoint is
    passed down. With B binary vertices and D divisions the computation
    executes at most 5B + 2D scalar arithmetic operations, including the
    range checks on quotient contributions. Lazy sink selection adds one
    comparison per reached test and two scalar operations per vertex to
    seed the one shared backward sweep. The bound excludes parsing and
    validation. The recurrence gives the exact selected derivative
    where the reached comparisons are strict and the divisors are nonzero.
    Runtime Real values can round or overflow. Division refuses a reached
    invalid divisor or a nonfinite quotient or quotient contribution.

    Parameters
    ----------
    module : QiecModule
        One checked named reverse graph with an optional lazy sink selection.
    instance : EffectInstanceId
        The actual declared lexical reverse instance.
    handler : HandlerId
        Its total grade-one handler signature.
    constructor : ConstructorId
        Its one nominal constructor with Real and Int fields.

    Returns
    -------
    QiecModule
        The revalidated pure computation and its entry points. The result
        is the selected primal followed by all vertex cotangents in the
        original allocation order.

    Raises
    ------
    KernelError
        If the carrier, handler or source violates the nominal graph
        contract. The code `qiec-reverse-compile-limit` identifies a graph
        with more than 256 vertices. The code `qiec-reverse-sink-limit`
        identifies more than 15 nested or 256 total comparisons.
    """
    _, _, vertices, chosen = _checked_reverse_graph(
        module,
        instance,
        handler,
        constructor,
        maximum=_MAX_COMPILED_VERTICES,
        limit_code="qiec-reverse-compile-limit",
    )
    (entry,) = module.computations
    compiled = QiecModule(
        module=module.module,
        source_protocol=module.source_protocol,
        computations=(entry.with_(body=_compiled_body(entry, vertices, chosen)),),
        entries=module.entries,
        gap=module.gap,
        erasure=module.erasure,
    )
    validate_module(compiled)
    return compiled


type _Allocations = list[tuple[Bind, Perform]]


def _multishot_allocations(
    term: Computation,
    instance: EffectInstanceId,
    operations: frozenset[OperationId],
    maximum: int,
) -> tuple[_Allocations, Computation]:
    """Read a bounded straight-line allocation sequence and its tail.

    Parameters
    ----------
    term : Computation
        The body starting at the first possible allocation.
    instance : EffectInstanceId
        The only admitted numeric instance.
    operations : frozenset of OperationId
        The admitted numeric allocation operations.
    maximum : int
        The remaining allowance for this sequence.

    Returns
    -------
    tuple
        The ordered bindings and remaining tail.

    Raises
    ------
    KernelError
        If an allocation or the budget is invalid.
    """
    bindings: _Allocations = []
    while isinstance(term, Bind):
        if len(bindings) >= maximum:
            raise KernelError(
                f"binary reverse projection exceeds {_MAX_COMPILED_VERTICES} vertices",
                _MULTISHOT_LIMIT,
            )
        first = term.first
        if (
            not isinstance(first, Perform)
            or first.request.instance != instance
            or first.request.operation not in operations
            or first.request.static_arguments
            or not first.request.arguments
            or any(
                not isinstance(argument, (Var, LiteralValue))
                for argument in first.request.arguments
            )
        ):
            raise KernelError(
                "binary reverse allocations must use the selected instance and atomic operands",
                _MULTISHOT_SHAPE,
            )
        bindings.append((term, first))
        term = term.then
    return bindings, term


def _multishot_clause(
    handler: HandlerDef,
    fork: OperationDef,
    instance: EffectInstanceId,
    join_operations: frozenset[OperationId],
    stop_operation: OperationId,
) -> tuple[tuple[Bind, Bind], Bind, Perform]:
    """Check an identity return and two shots joined by one binary operation.

    Parameters
    ----------
    handler : HandlerDef
        The actual handler installed on the Choice instance.
    fork : OperationDef
        The nullary operation handled at the fork.
    instance : EffectInstanceId
        The nominal instance that owns the numeric join and stop.
    join_operations : frozenset of OperationId
        The registered nominal binary operations admitted for the ordered join.
    stop_operation : OperationId
        The selected instance's nominal stop operation.

    Returns
    -------
    tuple
        The two resume bindings, numeric join binding, and stopping request.

    Raises
    ------
    KernelError
        If the authored clause is outside this fragment.
    """
    returning = handler.return_clause
    if (
        handler.implementation != "authored"
        or not handler.total
        or handler.telescope
        or handler.parameters
        or returning is None
        or returning.body != Return(value=Var(local=returning.binder))
        or len(handler.clauses) != 1
    ):
        raise KernelError(
            "binary reverse needs a total authored fork with identity return",
            _MULTISHOT_SHAPE,
        )
    (clause,) = handler.clauses
    left = clause.body
    if (
        clause.operation != fork.id
        or clause.grade is not ResumptionGrade.UNRESTRICTED
        or not isinstance(left, Bind)
        or not isinstance(right := left.then, Bind)
    ):
        raise KernelError(
            "binary reverse needs two ordered omega shots", _MULTISHOT_SHAPE
        )
    for binding in (left, right):
        shot = binding.first
        if (
            not isinstance(shot, Resume)
            or shot.arguments
            or not isinstance(value := shot.value, LiteralValue)
            or value.type != REAL
            or type(value.value) not in (int, float)
            or (isinstance(value.value, float) and not isfinite(value.value))
        ):
            raise KernelError(
                "binary reverse needs finite literal shots", _MULTISHOT_SHAPE
            )
    join = right.then
    if (
        not isinstance(join, Bind)
        or not isinstance(arithmetic := join.first, Perform)
        or arithmetic.request.instance != instance
        or arithmetic.request.operation not in join_operations
        or arithmetic.request.static_arguments
        or arithmetic.request.arguments[1:]
        != (Var(local=left.binder), Var(local=right.binder))
        or not isinstance(stop := join.then, Perform)
        or stop.request.instance != instance
        or stop.request.operation != stop_operation
        or stop.request.static_arguments
        or stop.request.arguments != (Var(local=join.binder),)
    ):
        raise KernelError(
            "binary reverse must join its shot results in order and stop on the join",
            _MULTISHOT_SHAPE,
        )
    return (left, right), join, stop


def _check_occurrence(
    source: EffectRequest,
    actual: EffectRequest,
    path: tuple[int, ...],
    scope: dict[Local, Value],
) -> None:
    """Match a residual allocation against one addressed source occurrence.

    Parameters
    ----------
    source, actual : EffectRequest
        The authored request and its discharged occurrence.
    path : tuple of int
        The required source-relative shot path.
    scope : dict
        The bindings substituted into this occurrence's explicit operands.

    Raises
    ------
    KernelError
        If discharge changed the nominal operation, operands, or address.
    """
    arguments = tuple(
        scope.get(value.local, value) if isinstance(value, Var) else value
        for value in source.arguments
    )
    if (
        actual.instance != source.instance
        or actual.effect != source.effect
        or actual.operation != source.operation
        or actual.static_arguments != source.static_arguments
        or actual.result_type != source.result_type
        or actual.arguments != arguments
        or actual.origin.origin != source.origin.origin
        or actual.origin.dynamic_path
        or actual.origin.resumption_path != path
    ):
        raise KernelError(
            "binary reverse residual changed an operand or source occurrence",
            _MULTISHOT_SHAPE,
        )


def compile_multishot_reverse_diff(
    module: QiecModule,
    instance: EffectInstanceId,
    handler: HandlerId,
    constructor: ConstructorId,
) -> QiecModule:
    """Compile a bounded named reverse scope containing one authored binary fork.

    The outer handler has the signature of :func:`compile_reverse_diff`.
    A common prefix allocates the input vertices and may allocate more
    vertices before entering a tail Choice scope. That scope forks once,
    resumes twice with finite Real literals, and executes the same
    nonempty straight-line suffix for each shot. The clause combines the
    results in shot order by one named addition, multiplication or
    division and stops on the result. The prefix, both executed shots
    and the final join retain the strict checks of every reached division.

    The result contains the primal followed by cotangents in occurrence
    order: prefix, first shot, second shot, and clause join. Equal shot
    values still receive separate slots. The pure result retains the
    source operation origins and emits no operation events.

    Each numeric occurrence is evaluated once in the generated primal
    graph. Each operand occurrence sends one adjoint contribution in
    the reverse sweep. For a graph with `V` vertices and `E` edges the
    generated storage and scalar work are O(V + E). This bound excludes
    source validation, discharge, and target emission.

    Parameters
    ----------
    module : QiecModule
        The checked source containing the named reverse and fork handlers.
    instance : EffectInstanceId
        The actual declared lexical reverse instance.
    handler : HandlerId
        The total grade-one reverse handler signature.
    constructor : ConstructorId
        The nominal Real and Int carrier constructor.

    Returns
    -------
    QiecModule
        The revalidated pure module with one immutable reverse sweep.

    Raises
    ------
    KernelError
        If the source or residual violates the checked fragment. The code
        `qiec-reverse-multishot-limit` identifies graphs exceeding 256
        expanded vertices and a nested discharge reaching its budget.
    """
    if len(module.computations) != 1:
        raise KernelError(
            "binary reverse needs one selected source entry", _MULTISHOT_SHAPE
        )
    registry = validate_module(module)
    (entry,) = module.computations
    outer = entry.body
    row_entry = next(
        (item.entry for item in module.instances if item.entry.instance == instance),
        None,
    )
    if (
        not isinstance(outer, Handle)
        or outer.instance != instance
        or outer.handler != handler
        or outer.arguments
        or outer.static_arguments
        or row_entry is None
    ):
        raise KernelError(
            "binary reverse needs its outer named handler", _MULTISHOT_SHAPE
        )
    numeric = registry.handler(handler)
    reverse = {op.name: op for op in registry.effects[row_entry.effect.id].operations}
    if not {"seed", "add", "mul", "stop"} <= reverse.keys():
        raise KernelError(
            "binary reverse needs its nominal operations", _MULTISHOT_SHAPE
        )
    join_ops = frozenset(
        reverse[name].id for name in ("add", "mul", "div") if name in reverse
    )
    allocation_ops = join_ops | {reverse["seed"].id}
    prefix, choice = _multishot_allocations(
        outer.computation, instance, allocation_ops, _MAX_COMPILED_VERTICES - 3
    )
    if (
        len(prefix) < len(entry.parameters)
        or not isinstance(choice, Handle)
        or choice.instance == instance
        or choice.arguments
        or choice.static_arguments
        or not isinstance(fork_binding := choice.computation, Bind)
        or not isinstance(fork_request := fork_binding.first, Perform)
        or fork_request.request.instance != choice.instance
        or fork_request.request.arguments
        or fork_request.request.static_arguments
    ):
        raise KernelError("binary reverse needs one tail fork", _MULTISHOT_SHAPE)
    choice_row = EffectRow(entries=(row_entry,))
    fork_handler = registry.handler(choice.handler)
    (fork_interface, fork) = registry.operations[fork_request.request.operation]
    if (
        fork_interface.telescope
        or fork.telescope
        or fork.arguments
        or fork.result_type != REAL
        or fork_handler.input_type != numeric.input_type
        or fork_handler.output_type != numeric.input_type
        or fork_handler.introduced != choice_row
    ):
        raise KernelError("binary reverse needs a nominal Real fork", _MULTISHOT_SHAPE)
    shots, join, stop = _multishot_clause(
        fork_handler, fork, instance, join_ops, reverse["stop"].id
    )
    maximum_suffix = (_MAX_COMPILED_VERTICES - len(prefix) - 1) // 2
    suffix, answer = _multishot_allocations(
        fork_binding.then, instance, allocation_ops, maximum_suffix
    )
    if not suffix or answer != Return(value=Var(local=suffix[-1][0].binder)):
        raise KernelError(
            "binary reverse suffix must return its last allocated vertex",
            _MULTISHOT_SHAPE,
        )
    size = len(prefix) + 2 * len(suffix) + 1
    if entry.type.result != product_type(*((REAL,) * (1 + size))):
        raise KernelError(
            "binary reverse answer needs one cotangent per expanded vertex",
            _MULTISHOT_SHAPE,
        )
    join_perform = join.first
    assert isinstance(join_perform, Perform)
    original = [
        *(perform.request for _, perform in prefix + suffix),
        fork_request.request,
        join_perform.request,
        stop.request,
    ]
    if len({request.origin.static_site for request in original}) != len(
        original
    ) or any(
        request.origin.resumption_path or request.origin.dynamic_path
        for request in original
    ):
        raise KernelError(
            "binary reverse needs distinct undisplaced source request sites",
            _MULTISHOT_SHAPE,
        )
    for slot, request in enumerate(
        original[: len(prefix) + len(suffix)] + [join_perform.request]
    ):
        if request.arguments[0] != LiteralValue(value=slot, type=INT):
            raise KernelError(
                "binary reverse lexical slots must be consecutive", _MULTISHOT_SHAPE
            )
    scoped_entry = entry.with_(
        parameters=(*entry.parameters, *(binding.binder for binding, _ in prefix)),
        body=choice,
        type=ComputationType(effects=choice_row, result=fork_handler.output_type),
    )
    validate_module(
        module.with_(
            computations=(scoped_entry,),
            entries=(),
            abstract=module.abstract_among((scoped_entry,)),
        )
    )
    discharged = discharge_computation(scoped_entry, module)
    if not isinstance(discharged, NamedComputation):
        code = _MULTISHOT_LIMIT if discharged.kind == "growth" else _MULTISHOT_SHAPE
        raise KernelError(f"binary reverse fork discharge: {discharged.reason}", code)
    residual, tail = _multishot_allocations(
        discharged.body, instance, allocation_ops, 2 * len(suffix) + 1
    )
    if len(residual) != 2 * len(suffix) + 1 or not isinstance(tail, Perform):
        raise KernelError(
            "binary reverse needs every discharged vertex and stop", _MULTISHOT_SHAPE
        )
    cursor = 0
    destinations: dict[Local, Value] = {}
    for ordinal, shot_binding in enumerate(shots):
        shot = shot_binding.first
        assert isinstance(shot, Resume)
        scope: dict[Local, Value] = {fork_binding.binder: shot.value}
        for binding, perform in suffix:
            new_binding, new_perform = residual[cursor]
            _check_occurrence(perform.request, new_perform.request, (ordinal,), scope)
            scope[binding.binder] = Var(local=new_binding.binder)
            cursor += 1
        destinations[shot_binding.binder] = scope[suffix[-1][0].binder]
    merged, merged_perform = residual[cursor]
    _check_occurrence(join_perform.request, merged_perform.request, (), destinations)
    _check_occurrence(
        stop.request, tail.request, (), {join.binder: Var(local=merged.binder)}
    )
    spliced: Computation = tail
    for slot, (binding, perform) in reversed(tuple(enumerate(prefix + residual))):
        request = perform.request
        arguments = (LiteralValue(value=slot, type=INT), *request.arguments[1:])
        spliced = binding.with_(
            first=perform.with_(request=request.with_(arguments=arguments)),
            then=spliced,
        )
    expanded = module.with_(
        computations=(entry.with_(body=outer.with_(computation=spliced)),),
    )
    return compile_reverse_diff(expanded, instance, handler, constructor)


__all__ = [
    "compile_multishot_reverse_diff",
    "compile_reverse_diff",
    "elaborate_reverse_diff",
]
