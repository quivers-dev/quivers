"""Program-block step AST nodes. The
parser emits one AST class per surface step keyword. The internal
IR forms (``DrawStep``, ``PlateDrawStep``, ``VectorisedObserveStep``,
``GroupedLatentInitStep``, ``GroupedBodyObserveStep``,
``MarginalizeStep`` (compiler-only),
``GroupedObserveEntry``) remain unchanged: the compiler expands each
surface step into one of these specialized IR shapes at the entry to
``_compile_program``.

Surface AST (what the parser emits):

* `SampleStep` - ``let v[: A] <- sample F(args) [options]``
* `ObserveStep` - ``observe v[: A] <- F(args) [options]``
* `MarginalizeStep` - ``marginalize c[: K] <- F(args) [options] : scope``
* `LetStep` - ``let x = expr``
* `ReturnStep` - ``return v`` or ``return (a, b, ...)``

Compiler-only IR (synthesized at compile time):

* `BindStep` - the unified Kleisli-bind shape used internally
  by the compiler when expanding surface steps.
* `DrawStep`, `PlateDrawStep`,
  `VectorisedObserveStep` - specializations.
* `GroupedLatentInitStep`, `GroupedBodyObserveStep`,
  `GroupedObserveEntry` - grouped-marginalize machinery.
"""

from typing import Literal

import didactic.api as dx

from quivers._values import SettledModel
from quivers._observation import ObservationEvent

from quivers.dsl.ast_nodes._shared import AxisSpec, OptionEntry, RunAxes
from quivers.dsl.ast_nodes.let_expressions import LetExprNode, LetExprVar
from quivers.dsl.ast_nodes.objects import ObjectExpr
from quivers.dsl.ast_nodes.qiec import QiecCallComputation, QiecStaticArgument


class DrawArg(dx.TaggedUnion, SettledModel, discriminator="kind"):
    """A single argument in a draw step. Variants cover all four
    surface shapes the parser can produce: bare identifier
    (variable reference), numeric literal, distribution-call
    expression (compositional measure algebra), and list of args.

    Sum-type representation rather than a Python union so the
    panproto translation can carry the AST through the grammar
    walker, the migration lens, and the pretty-printer uniformly.
    """


class DrawArgNamed(DrawArg):
    """One keyword argument in a distribution-family construction.

    The parameter name is structural: it wraps the argument value instead
    of being optional metadata on that value. Rewriters must therefore
    preserve or deliberately transform the complete named entry, and cannot
    accidentally erase a parameterization while rebuilding its value.
    """

    parameter: str
    value: DrawArg
    line: int = 0
    col: int = 0
    kind: Literal["named"] = "named"


class DrawArgName(DrawArg):
    """Bare identifier reference in a draw step. Carries only the
    identifier text; bracket-indexed forms (``theta[N]``) parse to
    the dedicated [`DrawArgIndex`][quivers.dsl.ast_nodes.DrawArgIndex]
    variant.
    """

    text: str
    line: int = 0
    col: int = 0
    kind: Literal["name"] = "name"


class DrawArgIndex(DrawArg):
    """Bracket-indexed reference in a draw step, such as ``theta[n]``.

    An index is any expression a let-bound index may be, so
    ``transition[int(previous)]`` and ``w[i, 0]`` are arguments. The base
    name and every name an index reads count as dependencies for
    plate-graph edge emission.

    Parameters
    ----------
    name : str
        The tensor indexed.
    indices : tuple[LetExprNode, ...]
        One expression per axis selected, at least one.
    line : int
        The one-based source line, or 0 for a synthesized argument.
    col : int
        The source column.
    kind : str
        The variant's discriminator; always ``"index"``.
    """

    name: str
    indices: tuple[LetExprNode, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["index"] = "index"


def plain_index(index: LetExprNode) -> str | None:
    """The name a step gathers at, when an index is one.

    Parameters
    ----------
    index : LetExprNode
        The index.

    Returns
    -------
    str | None
        The name; ``None`` for any other expression, an integer and a
        record's field included, whose value a let computes before the step.
    """
    if isinstance(index, LetExprVar) and "." not in index.name:
        return index.name
    return None


def plain_indices(argument: DrawArgIndex) -> tuple[str, ...]:
    """The indices of an argument whose computed indices are already bound.

    Parameters
    ----------
    argument : DrawArgIndex
        The argument.

    Returns
    -------
    tuple[str, ...]
        Each index's name.

    Raises
    ------
    TypeError
        If an index is an expression, which the compiler binds to a
        let before the draw.
    """
    texts = tuple(plain_index(index) for index in argument.indices)
    if any(text is None for text in texts):
        raise TypeError(f"an index of {argument.name!r} is an expression, not a name")
    return tuple(text for text in texts if text is not None)


class DrawArgScalar(DrawArg):
    """Numeric literal, preserving integer lexemes before numerical execution."""

    value: int | float
    line: int = 0
    col: int = 0
    kind: Literal["scalar"] = "scalar"


class DrawArgDist(DrawArg):
    """Nested `Family(...)` call inside the `args` of a draw step.

    Surfaces the compositional measure algebra (`Mixture`,
    `Restrict`, `Pushforward`, `PointMass`, ...) so distributions
    can be expressed as ordinary draw-arg expressions:

        observe y <- Mixture([0.3, 0.7], [PointMass(0), Poisson(rate)])

    The compiler recurses into `args` to build the inner measure
    before passing it to the outer family's builder.
    """

    family: str
    args: tuple[DrawArg, ...]
    line: int = 0
    col: int = 0
    kind: Literal["dist"] = "dist"


class DrawArgList(DrawArg):
    """List-of-draw-args, e.g. `[0.3, 0.7]` for mixture weights or
    `[PointMass(0), Poisson(rate)]` for mixture components. The
    compiler unpacks the list into a vector or list of inner
    distributions depending on the consuming family's argument
    schema.
    """

    items: tuple[DrawArg, ...]
    line: int = 0
    col: int = 0
    kind: Literal["list"] = "list"


class DrawArgValue(DrawArg):
    """An argument written as a value expression, such as a record.

    Its expression is the one a ``let`` would bind, so ``p={bias = b}``
    reads the record ``{bias = b}``. A name, a number, an index, a list, and
    a call keep their own variants, whose readings depend on the parameter
    they fill.

    Parameters
    ----------
    value : LetExprNode
        The expression.
    line : int
        The one-based source line, or 0 for a synthesized argument.
    col : int
        The source column.
    kind : str
        The variant's discriminator; always ``"value"``.
    """

    value: LetExprNode
    line: int = 0
    col: int = 0
    kind: Literal["value"] = "value"


def atom_to_draw_arg(value: str | float | int | DrawArg) -> DrawArg:
    """Lift a plain Python value into the `DrawArg` it denotes.

    Parameters
    ----------
    value : str | float | int | DrawArg
        A name, a number, or an argument that is already a `DrawArg`.

    Returns
    -------
    DrawArg
        A `DrawArgName` for a string, a `DrawArgScalar` for a number,
        and ``value`` itself for a `DrawArg`.

    Raises
    ------
    TypeError
        If ``value`` is none of the accepted kinds.
    """
    if isinstance(value, DrawArg):
        return value
    if isinstance(value, str):
        return DrawArgName(text=value)
    if isinstance(value, (int, float)):
        return DrawArgScalar(value=value)
    raise TypeError(
        f"atom_to_draw_arg: expected str | float | DrawArg, got {type(value).__name__}"
    )


class ProgramStep(dx.TaggedUnion, SettledModel, discriminator="kind"):
    """Sum of program-block step node kinds."""


# ---------------------------------------------------------------------------
# Surface program steps
# ---------------------------------------------------------------------------


type ModelBindOperation = Literal["sample", "program", "apply"]
MODEL_BIND_OPERATIONS: tuple[ModelBindOperation, ...] = ("sample", "program", "apply")


class ApplyBinding(SettledModel):
    """One binding ``label = value`` of a step's bracket block.

    The label is an input label of what the step runs. For an ``apply``
    step it is a free data name that one of the applied definition's
    scan cells reads, or the name a scan's ``init=`` gives its initial
    state; for a draw from a program (``let x <- program p(a) [...]``)
    or a call of one (``let y <- p(a) [...]``) it is a data input of the
    program: a free name its steps read, an index map it reads, or a
    declared value parameter the arguments leave unsupplied. The value
    is resolved in the calling program's scope where the step is
    written: a name bound by an earlier step, else a data input of the
    calling program, or a numeric literal. The pun ``[label]`` binds the
    label to the name spelled like it.

    Parameters
    ----------
    label : str
        The input label of the applied definition or the program.
    value : LetExprNode
        The bound value: a `LetExprVar` or a `LetExprLiteral`.
    line : int
        The 1-based source line, or 0 when unknown.
    col : int
        The 0-based source column, or 0 when unknown.
    """

    label: str
    value: LetExprNode
    line: int = 0
    col: int = 0


class SampleStep(ProgramStep):
    """A model bind with an explicit draw, template, or recipe operation.

    The optional index and axis options constrain the model's plate.
    A template may destructure its return and may take static arguments.
    A leaf resolved by the recipe expander names a module binding and
    is independent of the enclosing program's morphism formals. The
    bracket block of an ``apply`` step and of a draw from a program
    holds `ApplyBinding` entries, which supply the input labels of the
    applied definition or of the program, in place of options.

    The ``runs`` of a site of a program drawn over a plate are the axes the
    caller's plate gives it, which no source writes.
    """

    vars: tuple[str, ...]
    morphism: str
    operation: Literal["sample", "program", "apply"] = "sample"
    args: tuple[DrawArg, ...] | None = None
    static_args: tuple[QiecStaticArgument, ...] = ()
    index: ObjectExpr | None = None
    axes: AxisSpec | None = None
    options: tuple[OptionEntry, ...] = ()
    bindings: tuple[ApplyBinding, ...] = ()
    morphism_is_module_bound: bool = False
    runs: RunAxes | None = None
    line: int = 0
    col: int = 0
    kind: Literal["sample_step"] = "sample_step"


class ObserveStep(ProgramStep):
    """``observe vars[: index] <- morphism(args) [options]``.

    Scored Kleisli bind; the bound coordinate is clamped at runtime
    by the ``observations`` dict, making the resulting kernel
    sub-probabilistic. ``vars`` shares the pattern shape with
    `SampleStep` (a bare name or a parenthesized tuple); the compiler
    validates arity against the morphism's codomain.
    A leaf resolved by the recipe expander names a module binding and
    is independent of the enclosing program's morphism formals. ``runs`` is
    as on a `SampleStep`.
    """

    vars: tuple[str, ...]
    morphism: str
    args: tuple[DrawArg, ...] | None = None
    static_args: tuple[QiecStaticArgument, ...] = ()
    index: ObjectExpr | None = None
    axes: AxisSpec | None = None
    via: str | None = None
    via_axes: tuple[str, ...] | None = None
    options: tuple[OptionEntry, ...] = ()
    morphism_is_module_bound: bool = False
    runs: RunAxes | None = None
    line: int = 0
    col: int = 0
    kind: Literal["observe_step"] = "observe_step"


class MarginalizeStep(ProgramStep):
    """``marginalize var[: index] <- morphism(args) [options] : scope``.

    Introduces a coordinate, executes the scope's steps with that
    coordinate in trace context, and at the end of the scope pushes
    forward through the projection (logsumexp for discrete, fibrewise
    integration for continuous). When the option block carries
    ``over=...``, the reduction is grouped (grouped marginalize); the
    ``via`` clause on each inner observe names the per-observe
    index map.
    """

    var: str
    morphism: str
    args: tuple[DrawArg, ...] | None = None
    static_args: tuple[QiecStaticArgument, ...] = ()
    index: ObjectExpr | None = None
    over: str | None = None
    over_objs: tuple[str, ...] | None = None
    reduction: str | None = None
    options: tuple[OptionEntry, ...] = ()
    scope: tuple[ProgramStep, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["marginalize_step"] = "marginalize_step"


class LetStep(ProgramStep):
    """``let name = value`` deterministic step.

    The value is a let-arithmetic expression evaluated against the
    surrounding program env.

    Attributes
    ----------
    name
        The bound name.
    value
        The bound value. When the step states its type, ``let s : T = v``,
        it is the ``QiecAnnotatedValue`` checking ``v`` against ``T``.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    annotated
        Whether the binder states the type, ``let s : T = v``, rather than
        the value carrying it, ``let s = (v : T)``; the two mean the same.
    """

    name: str
    value: LetExprNode
    line: int = 0
    col: int = 0
    annotated: bool = False
    kind: Literal["let_step"] = "let_step"


class ReportStep(LetStep):
    """``report name = value``: a deterministic step whose value is reported.

    It binds ``name`` exactly as `LetStep` does, so every pass that reads
    a let reads it, and a fit of the program additionally evaluates the
    value at each retained posterior draw and summarizes it as it
    summarizes a site.
    """

    kind: Literal["report_step"] = "report_step"


class CallStep(ProgramStep):
    """``let name <- computation(args) [bindings]`` binding step.

    The bound name takes the result of a named computation declared in
    the module; the computation's effects join the program's row. A
    call of a program supplies its leading parameters as arguments and
    binds the program's remaining data inputs, its input labels, in the
    bracket block; the program's observations and the parameters of
    the morphisms it draws from, which the module names, are this
    program's under the same names.

    Attributes
    ----------
    name : str
        The name bound to the result.
    call : QiecCallComputation
        The call.
    bindings : tuple[ApplyBinding, ...]
        The bindings of the called program's input labels.
    forwards_inputs : bool
        Whether every input of the called program the arguments leave
        unsupplied is an input of this program under its own label.
        Only the step program a scan generates around its cell forwards
        its inputs, its own input labels being the cell's; no source
        spelling sets it.
    line : int
        The 1-based source line, or 0 when unknown.
    col : int
        The 0-based source column, or 0 when unknown.
    kind : Literal["call_step"]
        The variant tag.
    """

    name: str
    call: QiecCallComputation
    bindings: tuple[ApplyBinding, ...] = ()
    forwards_inputs: bool = False
    line: int = 0
    col: int = 0
    kind: Literal["call_step"] = "call_step"


class ScoreStep(ProgramStep):
    """``score name = value`` log-density factor step.

    Like `LetStep` in that ``name`` is bound to the evaluated
    expression's value for downstream reference, but distinct in
    that the value is *additionally* added to the program's
    ``log_joint``. This is the deduction-style analog of
    `ObserveStep`: the chart's `goal_weight` is a
    log-density factor on the corpus, and ``score log_Z = chart.goal_weight()``
    expresses that contribution as a first-class step.
    """

    name: str
    value: LetExprNode
    line: int = 0
    col: int = 0
    kind: Literal["score_step"] = "score_step"


class ReturnStep(ProgramStep):
    """``return e``: the terminal step of a program body.

    A program returns a value as a definition does. A returned name, a
    parenthesized name, or a tuple of names reads as the bound variables it
    names, ``vars``; any other value, such as ``return 0`` or
    ``return x + y``, is ``value``. The labelled form
    ``return (a: x, b: y)`` names the program's outputs.

    Parameters
    ----------
    vars
        The returned variables, in order; empty when ``value`` is set.
    labels
        The output labels of the labelled form, parallel to ``vars``, or
        ``None``.
    value
        The returned value when it is not a name or a tuple of names, or
        ``None``.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    kind
        The discriminator; always ``"return_step"``.
    """

    vars: tuple[str, ...] = ()
    labels: tuple[str, ...] | None = None
    value: LetExprNode | None = None
    line: int = 0
    col: int = 0
    kind: Literal["return_step"] = "return_step"


# ---------------------------------------------------------------------------
# Compiler-only IR (synthesized from surface steps at compile time)
# ---------------------------------------------------------------------------


class GroupedObserveEntry(SettledModel):
    """One entry in a `GroupedMarginalizeStep`'s
    ``body_observes`` list.

    Pairs an env slot (where the captured observe writes its
    ``(N_m, K)`` log-likelihood) with the index map that carries
    those rows into the shared grouping plate. An entry with
    ``inner_groups`` is a nested grouped block: the slot holds the inner
    block's per-position aggregates over ``inner_groups``, which the
    enclosing block projects onto its own grouping plate. An entry with
    neither an index map nor ``inner_groups`` is an observe plated over
    the grouping object itself, whose rows the identity carries onto it.
    """

    ll_slot: str
    index_map_var: str | None = None
    index_map_axes: tuple[str, ...] | None = None
    inner_groups: tuple[str, ...] | None = None
    line: int = 0
    col: int = 0


class GroupedMarginalizeStep(ProgramStep):
    """Internal compiler IR: a marginalisation pushforward.

    The compiler lowers a surface `MarginalizeStep` into this
    shape after expanding the scope. ``class_size`` is the resolved
    cardinality of the latent index; ``probs_var`` names the env
    slot holding the family's probability or logits tensor, which
    ``probs_indices`` gather rows of, left to right, when the prior is
    written ``probs[latent]`` against an enclosing latent;
    ``parameterization`` records whether that tensor is probabilities or
    logits; ``over_obj``
    / ``over_objs`` carry the grouping object (single or product);
    ``body_ll_var`` names the env slot that the grouped observe
    pushed its (N_m, K) log-likelihood into; ``body_observes`` lists
    the (ll_slot, index map) entries that the runtime callable
    consumes for grouped pushforward.
    """

    var_name: str
    class_size: int
    probs_var: str | None = None
    probs_indices: tuple[str, ...] = ()
    parameterization: Literal["probs", "logits"] = "probs"
    over_obj: str | None = None
    over_objs: tuple[str, ...] | None = None
    body_ll_var: str = ""
    body_observes: tuple[GroupedObserveEntry, ...] | None = None
    reduction: str | None = None
    line: int = 0
    col: int = 0
    kind: Literal["grouped_marginalize_step"] = "grouped_marginalize_step"


class BindStep(ProgramStep):
    """Internal compiler IR: a unified Kleisli bind.

    Synthesized from surface `SampleStep` / `ObserveStep`
    / `MarginalizeStep` during template instantiation. The
    surface AST never carries this shape directly. A bind from a
    program keeps its static arguments apart from its runtime ones.
    """

    vars: tuple[str, ...]
    morphism: str
    static_args: tuple[QiecStaticArgument, ...] = ()
    args: tuple[DrawArg, ...] | None = None
    index: ObjectExpr | None = None
    mode: Literal["sample", "score", "marginal"] = "sample"
    scope: tuple[ProgramStep, ...] | None = None
    axes: AxisSpec | None = None
    over: str | None = None
    over_objs: tuple[str, ...] | None = None
    via: str | None = None
    via_axes: tuple[str, ...] | None = None
    reduction: str | None = None
    weights: str | float | None = None
    event: ObservationEvent | None = None
    bindings: tuple[ApplyBinding, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["bind_step"] = "bind_step"


class DrawStep(ProgramStep):
    """Internal compiler IR: a scalar sample or score step.

    Synthesised from a `SampleStep`/`ObserveStep` with
    no index annotation; ``is_observed`` distinguishes sample
    (``False``) from score (``True``). A draw from a program keeps
    its static arguments apart from its runtime ones, and its bindings of
    the program's input labels.
    """

    vars: tuple[str, ...]
    morphism: str
    static_args: tuple[QiecStaticArgument, ...] = ()
    args: tuple[DrawArg, ...] | None = None
    is_observed: bool = False
    axes: AxisSpec | None = None
    weights: str | float | None = None
    event: ObservationEvent | None = None
    bindings: tuple[ApplyBinding, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["draw_step"] = "draw_step"


class PlateDrawStep(ProgramStep):
    """Internal compiler IR: an A-indexed sample step.

    Synthesised from a `SampleStep` with an index annotation;
    realises a Kern-morphism ``A -> Kern(K)`` as a tensor of shape
    ``(|A|, *K.shape)``.
    """

    name: str
    index: ObjectExpr
    codomain: ObjectExpr
    morphism: str
    args: tuple[DrawArg, ...] | None = None
    axes: AxisSpec | None = None
    line: int = 0
    col: int = 0
    kind: Literal["plate_draw_step"] = "plate_draw_step"


class VectorisedObserveStep(ProgramStep):
    """Internal compiler IR: an A-indexed score step.

    Synthesised from an `ObserveStep` with an index
    annotation; denotes the sub-probabilistic kernel
    ``Phi -> Kern_{<=1}(Phi)`` with score
    ``prod_n p_F(r_obs(n); theta(n, phi))``.
    """

    index_var: str
    index_set: ObjectExpr
    morphism: str
    args: tuple[DrawArg, ...] | None = None
    response_var: str = ""
    index_map_var: str | None = None
    index_map_axes: tuple[str, ...] | None = None
    axes: AxisSpec | None = None
    weights: str | float | None = None
    event: ObservationEvent | None = None
    line: int = 0
    col: int = 0
    kind: Literal["vectorized_observe_step"] = "vectorized_observe_step"


class GroupedLatentInitStep(ProgramStep):
    """Internal compiler IR: initialise the latent's env slot to
    ``torch.arange(class_size)`` at the start of a grouped
    marginalize block's body.
    """

    latent_name: str
    class_size: int
    line: int = 0
    col: int = 0
    kind: Literal["grouped_latent_init_step"] = "grouped_latent_init_step"


class GroupedBodyObserveStep(ProgramStep):
    """Internal compiler IR: a captured observe inside a grouped
    marginalize block.
    """

    response_var: str
    morphism: str
    args: tuple[DrawArg, ...] | None = None
    index_set: ObjectExpr | None = None
    index_var: str = ""
    latent_name: str = ""
    class_size: int = 0
    index_map_var: str | None = None
    index_map_axes: tuple[str, ...] | None = None
    ll_slot: str = ""
    weights: str | float | None = None
    event: ObservationEvent | None = None
    line: int = 0
    col: int = 0
    kind: Literal["grouped_body_observe_step"] = "grouped_body_observe_step"


__all__ = [
    "ApplyBinding",
    "BindStep",
    "CallStep",
    "DrawArg",
    "DrawArgDist",
    "DrawArgIndex",
    "DrawArgList",
    "DrawArgName",
    "DrawArgNamed",
    "DrawArgScalar",
    "DrawArgValue",
    "DrawStep",
    "GroupedBodyObserveStep",
    "GroupedLatentInitStep",
    "GroupedMarginalizeStep",
    "GroupedObserveEntry",
    "LetStep",
    "MarginalizeStep",
    "ObserveStep",
    "PlateDrawStep",
    "ProgramStep",
    "ReturnStep",
    "SampleStep",
    "ReportStep",
    "ScoreStep",
    "VectorisedObserveStep",
    "atom_to_draw_arg",
]
