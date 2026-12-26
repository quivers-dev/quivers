"""Independent runs of a program over a plate.

``let xs : A <- program sub(...)`` draws ``|A|`` independent runs of
``sub``. The runs are one draw from a *plated copy* of ``sub``: a program of
the same parameters each of whose sites takes the axes of ``A`` in front of
its own, so that a site is one site whose value holds every run's draw, and
an observation is scored once per run. The copy is an ordinary program
declaration, and the step draws from it once, so the elaboration, the
compiler and the transpilers read plated runs through the forms they already
read.

The rewrite follows which names *vary* with the run. A site varies, and so
does whatever is computed from a varying name; a parameter, an input and a
value computed from those alone are one value every run shares. A varying
name ``u`` of the program is a tensor in the copy whose leading axes are the
plate's, and the value of an expression at one run is the expression with
``u`` read at that run, so an expression ``e`` becomes
``for r : A. e[u := u[r]]``. An expression that is computed entry by entry
from varying values of one rank already is that tabulation, and stays as
written.
"""

from __future__ import annotations

from typing import cast

from quivers.dsl.ast_nodes import (
    CallStep,
    AxisSpec,
    DefineDecl,
    DrawArg,
    DrawArgDist,
    DrawArgName,
    DrawArgNamed,
    LetStep,
    MarginalizeStep,
    Module,
    ObjectDecl,
    ObjectExpr,
    ObjectParam,
    ObjectProduct,
    ObserveStep,
    ProgramDecl,
    ProgramStep,
    ReturnStep,
    SampleStep,
    ScalarParam,
    ScoreStep,
    Statement,
    TypeAbstractAlphabet,
    TypeEnumSet,
    TypeFromExpr,
    TypeName,
    TypeOfValues,
)
from quivers.dsl.ast_nodes.axes import LetAxisBinder, LetExprTabulation
from quivers.dsl.ast_nodes.let_expressions import (
    LetExprBinOp,
    LetExprCall,
    LetExprIndex,
    LetExprLambda,
    LetExprLiteral,
    LetExprNode,
    LetExprTuple,
    LetExprUnaryOp,
    LetExprVar,
)
from quivers.dsl.ast_nodes import QiecFinType, QiecIndexName
from quivers.dsl.ast_nodes.qiec import (
    QiecComputationDecl,
    QiecConstructorValue,
    QiecDistributionDecl,
    QiecIndexBinder,
    QiecNatSort,
    QiecTypeApplication,
    QiecTypeExpr,
    QiecTypeName,
    QiecValueParameter,
)
from quivers.dsl.let_expr_traversal import (
    free_let_names,
    substitute_let_expr,
    walk_let_expr,
)
from quivers.dsl.modules.sites import site_ties
from quivers.dsl.program_templates import (
    TemplateError,
    draw_argument_expression,
    runtime_program_parameters,
    static_program_parameters,
)
from quivers.dsl.step_resolution import StepResolutionError
from quivers.qiec.families import FAMILIES
from quivers.qiec.names import member_name

_ENTRYWISE: frozenset[str] = frozenset(
    {"exp", "log", "sqrt", "abs", "sigmoid", "tanh", "sin", "cos", "log1p", "expm1"}
)
"""The builtins of one number that act on a tensor entry by entry."""

_ARITHMETIC: frozenset[str] = frozenset({"+", "-", "*", "/"})
"""The operators of two numbers that act on tensors entry by entry."""


class PlatedDrawError(StepResolutionError):
    """A site of a program drawn over a plate cannot take the plate's axis."""

    def __init__(self, site: ProgramStep, name: str, program: str, reason: str) -> None:
        """Locate the refusal at the site.

        Parameters
        ----------
        site : ProgramStep
            The step of the drawn program.
        name : str
            The name the step binds.
        program : str
            The program drawn from.
        reason : str
            Why the site takes no further axis.
        """
        super().__init__(
            "qvr-expand",
            [f"program:plated-draw:{name}"],
            explanation=(
                f"{program!r} is drawn over a plate, which gives each of its sites "
                f"the plate's axis, and {name!r} cannot take one: {reason}"
            ),
        )
        self.line = int(getattr(site, "line", 0))
        self.col = int(getattr(site, "col", 0))


def _factors(plate: ObjectExpr) -> tuple[ObjectExpr, ...]:
    """The axes an index object writes, outermost first.

    Parameters
    ----------
    plate : ObjectExpr
        The object.

    Returns
    -------
    tuple[ObjectExpr, ...]
        Its product's factors, or the object itself.
    """
    if isinstance(plate, ObjectProduct):
        return tuple(axis for part in plate.components for axis in _factors(part))
    return (plate,)


def _product(factors: tuple[ObjectExpr, ...]) -> ObjectExpr:
    """The index object with the given axes.

    Parameters
    ----------
    factors : tuple[ObjectExpr, ...]
        One or more axes, outermost first.

    Returns
    -------
    ObjectExpr
        The one axis, or their product.
    """
    if len(factors) == 1:
        return factors[0]
    head = factors[0]
    return ObjectProduct(components=factors, line=head.line, col=head.col)


def _rank(type_expr: QiecTypeExpr) -> int | None:
    """How many axes a written value type has.

    Parameters
    ----------
    type_expr : QiecTypeExpr
        The type.

    Returns
    -------
    int | None
        The number of dimensions ``Real[...]`` writes, zero for a bare name,
        or ``None`` for a type of another form.
    """
    if isinstance(type_expr, QiecTypeName):
        return 0
    if isinstance(type_expr, QiecTypeApplication) and not type_expr.indices:
        return len(type_expr.static_arguments)
    return None


class _Plating:
    """The rewrite of one program's steps over one plate.

    Parameters
    ----------
    template : ProgramDecl
        The program drawn from.
    plate : tuple[TypeName, ...]
        The plate's axes, outermost first.
    copies : _Copies
        The module's plated copies, which declares the copy a program this
        one draws is read through.
    """

    def __init__(
        self,
        template: ProgramDecl,
        plate: tuple[TypeName, ...],
        copies: _Copies,
    ) -> None:
        self.template = template
        self.plate = plate
        self.copies = copies
        self.runs = tuple(f"run${position}" for position in range(len(plate)))
        # The rank one run gives each varying name, ``None`` where the
        # source does not state it.
        self.varying: dict[str, int | None] = {}
        self.shared: dict[str, int | None] = {}
        self.tuples: set[str] = set()
        self.steps: list[ProgramStep] = []

    def refuse(self, step: ProgramStep, name: str, reason: str) -> PlatedDrawError:
        """The refusal of one site.

        Parameters
        ----------
        step : ProgramStep
            The site.
        name : str
            The name it binds.
        reason : str
            Why it takes no further axis.

        Returns
        -------
        PlatedDrawError
            The refusal, located at the site.
        """
        return PlatedDrawError(step, name, self.template.name, reason)

    def reads_run(self, expression: LetExprNode) -> bool:
        """Whether an expression's value varies with the run.

        Parameters
        ----------
        expression : LetExprNode
            The expression.

        Returns
        -------
        bool
            ``True`` when it reads a varying name.
        """
        return any(name in self.varying for name in free_let_names(expression))

    def rank(self, expression: LetExprNode) -> int | None:
        """The number of axes of an expression's value at one run.

        Parameters
        ----------
        expression : LetExprNode
            The expression.

        Returns
        -------
        int | None
            The rank, or ``None`` where the source does not state it.
        """
        if isinstance(expression, LetExprLiteral):
            return 0
        if isinstance(expression, LetExprVar):
            name = expression.name
            return self.varying.get(name, self.shared.get(name))
        if isinstance(expression, LetExprUnaryOp):
            return self.rank(expression.operand)
        if isinstance(expression, LetExprBinOp):
            left, right = self.rank(expression.left), self.rank(expression.right)
            return None if left is None or right is None else max(left, right)
        if isinstance(expression, LetExprIndex):
            array = self.rank(expression.array)
            if array is None or any(self.rank(i) != 0 for i in expression.indices):
                return None
            return array - len(expression.indices)
        if isinstance(expression, LetExprCall) and expression.func in _ENTRYWISE:
            ranks = [self.rank(argument) for argument in expression.args]
            return ranks[0] if len(ranks) == 1 else None
        return None

    def entrywise(self, expression: LetExprNode) -> bool:
        """Whether an expression over plated values already is every run's value.

        Arithmetic aligns the last axes of its operands. The varying names
        hold the plate's axes in front, so an expression computed entry by
        entry from varying names of one rank, and from shared values of no
        greater rank, is computed at each run as it is written.

        Parameters
        ----------
        expression : LetExprNode
            The expression.

        Returns
        -------
        bool
            ``True`` when the expression needs no tabulation.
        """
        ranks: set[int | None] = set()
        for node in walk_let_expr(expression):
            if isinstance(node, LetExprVar):
                if node.name in self.varying:
                    ranks.add(self.varying[node.name])
            elif isinstance(node, LetExprBinOp):
                if node.op not in _ARITHMETIC:
                    return False
            elif isinstance(node, LetExprUnaryOp):
                if node.op != "-":
                    return False
            elif isinstance(node, LetExprCall):
                if node.func not in _ENTRYWISE or len(node.args) != 1:
                    return False
            elif not isinstance(node, LetExprLiteral):
                return False
        if len(ranks) != 1 or None in ranks:
            return False
        return self.rank(expression) in ranks

    def lifted(
        self, expression: LetExprNode, extra: tuple[ObjectExpr, ...] = ()
    ) -> LetExprNode:
        """An expression's value at every run.

        Parameters
        ----------
        expression : LetExprNode
            The expression at one run.
        extra : tuple[ObjectExpr, ...]
            Further axes the value is repeated over, after the plate's.

        Returns
        -------
        LetExprNode
            The expression over the plate.
        """
        if isinstance(expression, LetExprVar) and expression.name in self.varying:
            if not extra:
                return expression
        elif not extra and self.reads_run(expression) and self.entrywise(expression):
            return expression
        reads = tuple(LetExprVar(name=run) for run in self.runs)
        names = (*self.runs, *(f"run$own{n}" for n in range(len(extra))))
        return LetExprTabulation(
            binders=tuple(
                LetAxisBinder(
                    name=name,
                    axis=self.copies.elements(axis),
                    line=expression.line,
                    col=expression.col,
                )
                for name, axis in zip(names, (*self.plate, *extra), strict=True)
                if isinstance(axis, TypeName)
            ),
            body=substitute_let_expr(
                expression,
                {
                    name: LetExprIndex(array=LetExprVar(name=name), indices=reads)
                    for name in self.varying
                },
            ),
            line=expression.line,
            col=expression.col,
        )

    def pure(self, step: ProgramStep, name: str, expression: LetExprNode) -> None:
        """Refuse a computation a tabulation cannot repeat.

        Parameters
        ----------
        step : ProgramStep
            The step that computes it.
        name : str
            The name the step binds.
        expression : LetExprNode
            The computation.

        Raises
        ------
        PlatedDrawError
            If the expression runs a scan or reads a name bound to a tuple.
        """
        for node in walk_let_expr(expression):
            if isinstance(node, LetExprCall) and node.func in {"scan", "traverse"}:
                raise self.refuse(
                    step,
                    name,
                    f"`{node.func}` runs a computation of its own at each position",
                )
        if isinstance(expression, LetExprVar):
            return
        for read in free_let_names(expression):
            if read in self.tuples:
                raise self.refuse(
                    step,
                    name,
                    f"it reads {read!r}, a tuple of values that vary with the run; "
                    "bind its components by name",
                )

    def argument(
        self,
        step: SampleStep | ObserveStep,
        position: int,
        argument: DrawArg,
        own: tuple[ObjectExpr, ...],
    ) -> DrawArg:
        """A family argument over the plate.

        Parameters
        ----------
        step : SampleStep | ObserveStep
            The site.
        position : int
            The argument's position.
        argument : DrawArg
            The argument at one run.
        own : tuple[ObjectExpr, ...]
            The site's own axes.

        Returns
        -------
        DrawArg
            The argument, or the name of a step computing it at every run.

        Raises
        ------
        PlatedDrawError
            If the argument varies and is no value, or its axes beside the
            site's own cannot be read off the source.
        """
        name = step.vars[0]
        written = argument.value if isinstance(argument, DrawArgNamed) else argument
        if isinstance(written, DrawArgDist):
            names = {
                read
                for item in written.args
                if not isinstance(item, DrawArgDist)
                for read in _names(item)
            }
            if names & self.varying.keys():
                raise self.refuse(
                    step, name, "its distribution argument varies with the run"
                )
            return argument
        try:
            expression = draw_argument_expression(written)
        except TemplateError:
            return argument
        shared = not self.reads_run(expression)
        if shared:
            if not own or step.morphism not in self.copies.scalar_laws:
                return argument
            # A declared law may receive a vector of scalar parameters,
            # one per inner position. Show the repeated outer axis to the
            # native parameter packer, even when the two sizes coincide.
            rank = self.rank(expression)
            natural = self._natural(step, position, argument)
            if rank is None or natural is None or rank <= natural:
                return argument
        extra: tuple[ObjectExpr, ...] = ()
        if own and not shared:
            rank, natural = (
                self.rank(expression),
                self._natural(step, position, argument),
            )
            if rank is None or natural is None:
                raise self.refuse(
                    step,
                    name,
                    "an argument varies with the run, and whether it is one value "
                    "or one for each position of the site's own axes is not stated; "
                    "write it as a step that tabulates it over those axes",
                )
            missing = len(own) + natural - rank
            if rank >= natural and missing > 0:
                extra = own[:missing]
        if isinstance(written, DrawArgName) and not extra and not shared:
            return argument
        self.pure(step, name, expression)
        label = (
            argument.parameter if isinstance(argument, DrawArgNamed) else str(position)
        )
        bound = f"{name}$argument${label}"
        self.steps.append(
            LetStep(
                name=bound,
                value=self.lifted(expression, extra),
                line=step.line,
                col=step.col,
            )
        )
        value = DrawArgName(text=bound)
        if isinstance(argument, DrawArgNamed):
            return argument.with_(value=value)
        return value

    def _natural(
        self, step: SampleStep | ObserveStep, position: int, argument: DrawArg
    ) -> int | None:
        """The rank of one draw's value of a family parameter.

        Parameters
        ----------
        step : SampleStep | ObserveStep
            The site.
        position : int
            The argument's position.
        argument : DrawArg
            The argument.

        Returns
        -------
        int | None
            The rank, or ``None`` for a kernel that is no registered family.
        """
        record = FAMILIES.get(step.morphism)
        law = self.copies.scalar_laws.get(step.morphism)
        if record is not None:
            parameters = record.parameters
        elif law is not None:
            parameters = law.parameters
        else:
            return None
        for index, parameter in enumerate(parameters):
            if (
                parameter.name == argument.parameter
                if isinstance(argument, DrawArgNamed)
                else index == position
            ):
                if isinstance(parameter, QiecValueParameter):
                    return _rank(parameter.type_expr)
                return parameter.rank
        return None

    def site(self, step: SampleStep | ObserveStep) -> None:
        """Give one site the plate's axes.

        Parameters
        ----------
        step : SampleStep | ObserveStep
            The site.

        Raises
        ------
        PlatedDrawError
            If the site cannot take them.
        """
        name = step.vars[0]
        own = () if step.index is None else _factors(step.index)
        if any(not isinstance(axis, TypeName) for axis in own):
            raise self.refuse(step, name, "its own axes are not named objects")
        if isinstance(step, SampleStep) and step.operation == "program":
            self._program(step, own)
            return
        if len(step.vars) != 1:
            raise self.refuse(step, name, "it binds the components of a joint draw")
        if step.morphism in self.copies.composites or (
            isinstance(step, SampleStep) and step.operation == "apply"
        ):
            raise self.refuse(
                step, name, f"{step.morphism!r} is a composition of several draws"
            )
        if isinstance(step, ObserveStep) and step.via is not None:
            raise self.refuse(
                step, name, "it reads its groups through an index map of the data"
            )
        if isinstance(step, SampleStep) and step.bindings:
            raise self.refuse(step, name, "it binds input labels")
        if name in self.shared:
            raise self.refuse(
                step, name, "it observes a parameter, one value every run shares"
            )
        own, axes = self._axes(step, own)
        arguments = (
            None
            if step.args is None
            else tuple(
                self.argument(step, position, argument, own)
                for position, argument in enumerate(step.args)
            )
        )
        index: ObjectExpr | None = _product(self.plate)
        if isinstance(index, TypeName) and axes is not None and index.name in axes.over:
            # An annotation naming an existing axis normally restates
            # that axis. Here the two positions vary independently.
            axes = axes.with_(over=(index.name, *axes.over))
            index = None
        self.steps.append(step.with_(args=arguments, index=index, axes=axes))
        rank = self.copies.event_rank(step.morphism)
        self.varying[name] = None if rank is None else len(own) + rank

    def _axes(
        self, step: SampleStep | ObserveStep, own: tuple[ObjectExpr, ...]
    ) -> tuple[tuple[ObjectExpr, ...], AxisSpec | None]:
        """The axes of one run's value, stated beside the plate.

        The copy's annotation is the plate, so the axes one run's draw has
        are named by an ``over`` clause: the axes of independent draws, then
        the event's.

        Parameters
        ----------
        step : SampleStep | ObserveStep
            The site.
        own : tuple[ObjectExpr, ...]
            The axes the site's own annotation names.

        Returns
        -------
        tuple[tuple[ObjectExpr, ...], AxisSpec | None]
            The axes of independent draws in one run, and the clause of the
            copy's site, ``None`` for a single scalar.

        Raises
        ------
        PlatedDrawError
            If the source does not name the axes of the site's value.
        """
        name = step.vars[0]
        rank = self.copies.event_rank(step.morphism)
        over = () if step.axes is None else tuple(step.axes.over)
        if step.axes is not None and step.axes.iid_over:
            raise self.refuse(step, name, "its `iid over` axes repeat it already")
        labels = tuple(axis.name for axis in own if isinstance(axis, TypeName))
        if rank is None:
            if own or over:
                raise self.refuse(
                    step, name, "it draws through a kernel over axes of its own"
                )
            return (), None
        if rank == 0 or over:
            named = over if set(labels) <= set(over) else (*labels, *over)
        elif own:
            # The annotation of a vector or matrix draw is its event axis.
            named = labels * rank
        else:
            raise self.refuse(
                step,
                name,
                f"a draw from {step.morphism!r} is a tensor whose axes it does not "
                "name; state them with `[over=...]`",
            )
        if rank > 1 and len(named) > rank:
            raise self.refuse(
                step, name, f"{step.morphism!r} takes one plate and no further axis"
            )
        independent = tuple(
            TypeName(name=label) for label in named[: len(named) - rank]
        )
        return independent, AxisSpec(over=named) if named else None

    def _program(self, step: SampleStep, own: tuple[ObjectExpr, ...]) -> None:
        """Draw a nested program at every run.

        Parameters
        ----------
        step : SampleStep
            The nested draw.
        own : tuple[ObjectExpr, ...]
            The plate the nested draw has of its own.

        Raises
        ------
        PlatedDrawError
            If a binding of the draw varies with the run.
        """
        name = step.vars[0]
        for binding in step.bindings:
            if any(read in self.varying for read in free_let_names(binding.value)):
                raise self.refuse(
                    step, name, f"its input {binding.label!r} varies with the run"
                )
        varying: set[int] = set()
        arguments: list[DrawArg] = []
        for position, argument in enumerate(step.args or ()):
            expression = draw_argument_expression(argument)
            if not self.reads_run(expression):
                arguments.append(argument)
                continue
            varying.add(position)
            if isinstance(expression, LetExprVar):
                arguments.append(argument)
                continue
            self.pure(step, name, expression)
            bound = f"{'_'.join(step.vars)}$argument${position}"
            self.steps.append(
                LetStep(
                    name=bound,
                    value=self.lifted(expression),
                    line=step.line,
                    col=step.col,
                )
            )
            arguments.append(DrawArgName(text=bound))
        # The nested draw's own plate repeats it within one run, with one
        # value of each argument; the runs then repeat that copy.
        drawn = self.copies.drawn(step) if own else step
        self.steps.append(
            self.copies.drawn(
                drawn.with_(
                    index=_product(self.plate),
                    args=None if step.args is None else tuple(arguments),
                ),
                frozenset(varying),
            )
        )
        for bound_name in step.vars:
            self.varying[bound_name] = None
        returns = self.copies.programs[step.morphism].return_vars
        if len(step.vars) == 1 and len(returns) != 1:
            self.tuples.add(name)

    def call(self, step: CallStep) -> None:
        """Traverse the run indices with a pure computation.

        Parameters
        ----------
        step : CallStep
            The computation at one position of the plate.

        Raises
        ------
        PlatedDrawError
            When the step needs effects, program inputs or more than one
            run index.
        """
        call = step.call
        if (
            call.callee not in self.copies.pure_calls
            or step.bindings
            or step.forwards_inputs
        ):
            raise self.refuse(
                step,
                step.name,
                "only calls to computations with a closed, empty "
                "effect row can run independently",
            )
        if not any(self.reads_run(arg) for arg in call.arguments):
            self.steps.append(step)
            self.shared[step.name] = None
            self.varying.pop(step.name, None)
            return
        if len(self.plate) != 1:
            raise self.refuse(
                step, step.name, "a traversal of a computation takes one run axis"
            )
        # Use exactly the indices and per-run substitutions of a let.
        # `traverse` binds the result of the computation at each index.
        applied = QiecConstructorValue(
            constructor=call.callee,
            static_arguments=call.static_arguments,
            fields=call.arguments,
            line=call.line,
            col=call.col,
        )
        self.pure(step, step.name, applied)
        each = self.lifted(applied)
        assert isinstance(each, LetExprTabulation)
        run = LetExprVar(name=self.runs[0], line=call.line, col=call.col)
        indices = each.with_(
            binders=(each.binders[0].with_(axis=self.copies.positions(self.plate[0])),),
            body=run,
        )
        function = LetExprLambda(
            param=self.runs[0], body=each.body, line=call.line, col=call.col
        )
        traverse = call.with_(
            callee="traverse", static_arguments=(), arguments=(indices, function)
        )
        self.steps.append(step.with_(call=traverse))
        self.varying[step.name] = None

    def bind(self, step: LetStep) -> None:
        """Compute one let at every run, or once when every run shares it.

        Parameters
        ----------
        step : LetStep
            The let.
        """
        value = step.value
        if not self.reads_run(value):
            self.steps.append(step)
            self.shared[step.name] = self.rank(value)
            self.varying.pop(step.name, None)
            return
        self.pure(step, step.name, value)
        rank = self.rank(value)
        if isinstance(value, LetExprTuple):
            lifted: LetExprNode = value.with_(
                items=tuple(self.lifted(item) for item in value.items)
            )
            self.tuples.add(step.name)
        else:
            lifted = self.lifted(value)
        self.steps.append(step.with_(value=lifted))
        self.varying[step.name] = rank

    def score(self, step: ScoreStep) -> None:
        """Score every run's weight.

        Parameters
        ----------
        step : ScoreStep
            The score of one run.
        """
        self.pure(step, step.name, step.value)
        each = f"{step.name}$runs"
        self.steps.append(
            LetStep(
                name=each, value=self.lifted(step.value), line=step.line, col=step.col
            )
        )
        self.steps.append(
            step.with_(
                value=LetExprCall(
                    func="sum",
                    args=(LetExprVar(name=each, line=step.line, col=step.col),),
                    line=step.line,
                    col=step.col,
                )
            )
        )

    def run(self) -> tuple[tuple[ProgramStep, ...], tuple[str, ...]]:
        """Rewrite the program's steps.

        Returns
        -------
        tuple[tuple[ProgramStep, ...], tuple[str, ...]]
            The copy's steps, and the names it returns.

        Raises
        ------
        PlatedDrawError
            If a site cannot take the plate's axes.
        """
        for step in self.template.draws:
            if isinstance(step, SampleStep | ObserveStep):
                self.site(step)
            elif isinstance(step, LetStep):
                self.bind(step)
            elif isinstance(step, ScoreStep):
                self.score(step)
            elif isinstance(step, MarginalizeStep):
                raise self.refuse(
                    step,
                    step.var,
                    "a marginalization sums one latent out of the whole block, and "
                    "the runs would share it",
                )
            elif isinstance(step, CallStep):
                self.call(step)
            elif not isinstance(step, ReturnStep):
                raise self.refuse(step, step.kind, "the form has no plate")
        returned: list[str] = []
        for name in self.template.return_vars:
            if name in self.varying:
                returned.append(name)
                continue
            each = f"{name}$runs"
            self.steps.append(
                LetStep(
                    name=each,
                    value=self.lifted(LetExprVar(name=name)),
                    line=self.template.line,
                    col=self.template.col,
                )
            )
            returned.append(each)
        return tuple(self.steps), tuple(returned)


def _names(argument: DrawArg) -> tuple[str, ...]:
    """The names a value argument reads.

    Parameters
    ----------
    argument : DrawArg
        The argument.

    Returns
    -------
    tuple[str, ...]
        Its free names, none for an argument that is no value.
    """
    try:
        return free_let_names(draw_argument_expression(argument))
    except TemplateError:
        return ()


class _Copies:
    """The plated copies one module's draws declare.

    Parameters
    ----------
    module : Module
        The module.
    """

    def __init__(self, module: Module) -> None:
        self.programs = {
            statement.name: statement
            for statement in module.statements
            if isinstance(statement, ProgramDecl)
        }
        # Declared laws are checked after this expansion. A declaration
        # of a scalar result already tells us that every written axis is
        # independent. Leave aliases and abstract results to the checker.
        self.scalar_laws = {
            statement.name: statement
            for statement in module.statements
            if isinstance(statement, QiecDistributionDecl)
            and isinstance(statement.result_type, QiecTypeName)
            and statement.result_type.name in {"Real", "Int", "Bool"}
        }
        self.pure_calls = frozenset(
            statement.name
            for statement in module.statements
            if isinstance(statement, QiecComputationDecl)
            and not statement.effects.entries
            and statement.effects.tail is None
        )
        self.composites = frozenset(
            statement.name
            for statement in module.statements
            if isinstance(statement, DefineDecl)
        )
        self.objects = {
            name: statement.init
            for statement in module.statements
            if isinstance(statement, ObjectDecl)
            for name in statement.names
        }
        self.tied = frozenset(
            declaration
            for tie in site_ties(module).sites
            for declaration in (tie.declaration, tie.target_declaration)
        )
        self.declared: list[ProgramDecl] = []

    def event_rank(self, name: str) -> int | None:
        """Read a family's event rank before lowering its members.

        Parameters
        ----------
        name : str
            The name at a sampling or observation site.

        Returns
        -------
        int | None
            The builtin rank, zero for a declared scalar law, or
            ``None`` for a site whose event axes are unknown.
        """
        record = FAMILIES.get(name)
        if record is not None:
            return record.event_rank
        return 0 if name in self.scalar_laws else None

    def elements(self, axis: TypeName) -> QiecTypeExpr:
        """The type of one element of a plate's axis.

        Parameters
        ----------
        axis : TypeName
            The axis.

        Returns
        -------
        QiecTypeExpr
            The object itself when it is declared by its values, and the
            positions ``Fin A`` of any other finite object.
        """
        init = self.objects.get(axis.name)
        while isinstance(init, TypeFromExpr) and isinstance(init.expr, TypeName):
            init = self.objects.get(init.expr.name)
        if isinstance(init, TypeEnumSet | TypeAbstractAlphabet | TypeOfValues):
            return QiecTypeName(name=axis.name, line=axis.line, col=axis.col)
        return self.positions(axis)

    @staticmethod
    def positions(axis: TypeName) -> QiecFinType:
        """The positions of an axis in a tensor of site values.

        Parameters
        ----------
        axis : TypeName
            The plate's axis.

        Returns
        -------
        QiecFinType
            The positions irrespective of the type of the elements.
        """
        return QiecFinType(
            extent=QiecIndexName(name=axis.name, line=axis.line, col=axis.col),
            line=axis.line,
            col=axis.col,
        )

    def drawn(
        self, step: SampleStep, varying: frozenset[int] = frozenset()
    ) -> SampleStep:
        """A draw over a plate, as one draw from the program's plated copy.

        Parameters
        ----------
        step : SampleStep
            The draw, whose index is the plate.
        varying : frozenset[int]
            The positions of the value arguments that hold one value for each
            run.

        Returns
        -------
        SampleStep
            The draw from the copy, which this declares when no earlier draw
            has.

        Raises
        ------
        PlatedDrawError
            If the plate is not a product of named objects, or a site of the
            program cannot take its axes.
        """
        template = self.programs[step.morphism]
        written = () if step.index is None else _factors(step.index)
        axes = tuple(axis for axis in written if isinstance(axis, TypeName))
        if not axes or len(axes) != len(written) or step.axes is not None:
            raise PlatedDrawError(
                step,
                step.vars[0],
                template.name,
                "a plate of a program is a product of named objects",
            )
        if template.name in self.tied:
            raise PlatedDrawError(
                step,
                step.vars[0],
                template.name,
                "a `share` ties a site of the program to a site elsewhere",
            )
        # An object of the module is read by its name in the copy. A static
        # parameter of the drawing program, or an object whose name the drawn
        # program binds, is passed to the copy as a static argument.
        bound = {
            cast(str, parameter.name)
            for parameter in static_program_parameters(template)
        }
        plate: list[TypeName] = []
        passed: dict[str, TypeName] = {}
        for axis in axes:
            if axis.name in self.objects and axis.name not in bound:
                plate.append(axis)
                continue
            plate.append(axis.with_(name=f"plate${axis.name}"))
            passed.setdefault(axis.name, axis)
        name = member_name(
            template.name,
            "_".join(
                (
                    "over",
                    *(axis.name.replace(".", "_").replace("$", "_") for axis in plate),
                    *(str(position) for position in sorted(varying)),
                )
            ),
        )
        if name not in self.programs:
            declaration = self._copy(
                step, template, name, tuple(plate), tuple(passed), varying
            )
            self.programs[name] = declaration
            self.declared.append(declaration)
        return step.with_(
            morphism=name,
            index=None,
            static_args=(
                *step.static_args,
                *(
                    QiecTypeName(name=axis.name, line=axis.line, col=axis.col)
                    for axis in passed.values()
                ),
            ),
        )

    def _copy(
        self,
        step: SampleStep,
        template: ProgramDecl,
        name: str,
        plate: tuple[TypeName, ...],
        passed: tuple[str, ...],
        varying: frozenset[int],
    ) -> ProgramDecl:
        """The copy of a program whose sites take a plate's axes.

        Parameters
        ----------
        step : SampleStep
            The draw.
        template : ProgramDecl
            The program.
        name : str
            The copy's name.
        plate : tuple[TypeName, ...]
            The plate's axes, as the copy names them.
        passed : tuple[str, ...]
            The caller's names of the axes the copy takes as static
            parameters.
        varying : frozenset[int]
            The positions of the value parameters that vary with the run.

        Returns
        -------
        ProgramDecl
            The copy.

        Raises
        ------
        PlatedDrawError
            If a parameter or a site cannot take the plate's axes.
        """
        plating = _Plating(template, plate, self)
        values: list[QiecValueParameter] = []
        for position, parameter in enumerate(runtime_program_parameters(template)):
            scalar = isinstance(parameter, ScalarParam)
            written = (
                QiecTypeName(name=parameter.scalar_kind)
                if isinstance(parameter, ScalarParam)
                else parameter.type_expr
            )
            rank = _rank(written)
            if position not in varying:
                plating.shared[parameter.name] = rank
                if not scalar:
                    values.append(parameter)
                continue
            natural = isinstance(written, QiecTypeName) and written.name == "Nat"
            if rank is None or natural or scalar:
                raise PlatedDrawError(
                    step,
                    step.vars[0],
                    template.name,
                    f"its parameter {parameter.name!r} is not a number or a tensor "
                    "of numbers, and its argument varies with the run",
                )
            plating.varying[parameter.name] = rank
            axes = tuple(self.elements(axis) for axis in plate)
            values.append(parameter.with_(type_expr=_over(written, axes)))
        steps, returned = plating.run()
        statics = static_program_parameters(template)
        line, col = (
            (statics[-1].line, statics[-1].col) if statics else (template.line, 0)
        )
        # Static parameters are read in the order of their places.
        places = [
            (f"plate${label}", line, col + offset)
            for offset, label in enumerate(passed, start=1)
        ]
        parameters, binders = template.type_params or (), template.binders
        if any(isinstance(parameter, ObjectParam) for parameter in parameters):
            parameters = (
                *parameters,
                *(
                    ObjectParam(name=label, universe="FinSet", line=at, col=column)
                    for label, at, column in places
                ),
            )
        else:
            binders = (
                *binders,
                *(
                    QiecIndexBinder(name=label, sort=QiecNatSort(), line=at, col=column)
                    for label, at, column in places
                ),
            )
        # The plate adds leading axes to each returned value. It does
        # not add a factor to the product of the values returned. The
        # codomain checker already reads those leading axes as plates.
        return template.with_(
            name=name,
            type_params=parameters or None,
            binders=binders,
            value_parameters=tuple(values),
            draws=steps,
            return_vars=returned,
            return_value=None,
            docs=(),
        )


def expand_plated_draws(module: Module) -> Module:
    """Declare the plated copy of every program drawn over a plate.

    Parameters
    ----------
    module : Module
        The module.

    Returns
    -------
    Module
        The module with each ``let xs : A <- program sub(...)`` written as
        one draw from the copy of ``sub`` over ``A``, which is declared before
        the first program that draws from it. The input itself when no program
        is drawn over a plate.

    Raises
    ------
    PlatedDrawError
        If a site of a drawn program cannot take the plate's axes.
    """
    if not any(
        _draws_over_plate(statement.draws)
        for statement in module.statements
        if isinstance(statement, ProgramDecl)
    ):
        return module
    copies = _Copies(module)

    def rewritten(steps: tuple[ProgramStep, ...]) -> tuple[ProgramStep, ...]:
        """The steps, each plated program draw read from its copy.

        Parameters
        ----------
        steps : tuple[ProgramStep, ...]
            The steps.

        Returns
        -------
        tuple[ProgramStep, ...]
            The rewritten steps.
        """
        out: list[ProgramStep] = []
        for step in steps:
            if isinstance(step, MarginalizeStep):
                out.append(step.with_(scope=rewritten(step.scope)))
            elif isinstance(step, SampleStep) and _is_plated(step):
                out.append(copies.drawn(step))
            else:
                out.append(step)
        return tuple(out)

    statements: list[Statement] = []
    placed = 0
    for statement in module.statements:
        if isinstance(statement, ProgramDecl) and _draws_over_plate(statement.draws):
            changed = statement.with_(draws=rewritten(statement.draws))
            statements.extend(copies.declared[placed:])
            placed = len(copies.declared)
            statements.append(changed)
        else:
            statements.append(statement)
    return module.with_(statements=tuple(statements))


def _is_plated(step: ProgramStep) -> bool:
    """Whether a step draws a program over a plate.

    Parameters
    ----------
    step : ProgramStep
        The step.

    Returns
    -------
    bool
        ``True`` for a program draw with an index annotation.
    """
    return (
        isinstance(step, SampleStep)
        and step.operation == "program"
        and (step.index is not None or step.axes is not None)
    )


def _draws_over_plate(steps: tuple[ProgramStep, ...]) -> bool:
    """Whether any of a program's steps draws a program over a plate.

    Parameters
    ----------
    steps : tuple[ProgramStep, ...]
        The steps, searched through marginalization scopes.

    Returns
    -------
    bool
        ``True`` when one does.
    """
    return any(
        _draws_over_plate(step.scope)
        if isinstance(step, MarginalizeStep)
        else _is_plated(step)
        for step in steps
    )


def _over(type_expr: QiecTypeExpr, axes: tuple[QiecTypeExpr, ...]) -> QiecTypeExpr:
    """The type of one value of a type at every run.

    Parameters
    ----------
    type_expr : QiecTypeExpr
        The type at one run, a scalar or a tensor of scalars.
    axes : tuple[QiecTypeExpr, ...]
        The element types of the plate's axes.

    Returns
    -------
    QiecTypeExpr
        The tensor type with the plate's axes in front.
    """
    if isinstance(type_expr, QiecTypeApplication):
        return type_expr.with_(static_arguments=(*axes, *type_expr.static_arguments))
    assert isinstance(type_expr, QiecTypeName)
    return QiecTypeApplication(
        constructor=type_expr.name,
        static_arguments=axes,
        indices=(),
        line=type_expr.line,
        col=type_expr.col,
    )


__all__ = ["PlatedDrawError", "expand_plated_draws"]
