"""Resolve checked applications in the module before consulting builtins.

A declared computation is called in computation position, including when
it is a direct operand of another computation. In a pure expression a
computation name calls for an explicit computation binding. The source
and target use the same call grammar. A colliding application could have
selected a builtin in the source, so the hop asks which operation the
author intended. Explicit computation bindings, local function bindings,
and applications with only a builtin of the name keep their meaning.
"""

from quivers.cli.migrations._common import SchemaView
from quivers.cli.migrations._features import Cut, Edit, Feature, IdentityProbe, refusal
from quivers.dsl.parser._registry import ParseTree
from quivers.dsl.parser.scopes import analyze_names

# The predecessor's checked builtin registry is frozen here because later
# releases can introduce names without changing this hop's refusal set.
_VALUE_BUILTINS = frozenset(
    """
    abs acos acosh asin asinh atan atanh ceil cholesky concat cos cosh cumsum
    digamma directed_tree_log_partition dpp_log_prob elu erf erfc erfinv exp
    expm1 filter floor fold gelu int interval_upper layer_norm length lgamma
    log log10 log1mexp log1p log2 log_mass log_ndtr log_prob log_probability
    log_softmax logsigmoid logsumexp logsumexp_over map matmul max mean min
    mish normalize observation_status observation_weight positive_parameter
    pow prod projective_tree_partition real reciprocal relu relu6 rms_norm
    round rsqrt scale_weight select selu sigmoid sign silu sin sinh site
    slice softmax softplus softsign sort sqrt square string string_compare
    string_hash sum tan tanh trunc weight weight_value
    """.split()
)
_BUILTINS_BY_POSITION = {
    ("let_call", "func"): _VALUE_BUILTINS,
    ("qiec_call_computation", "callee"): frozenset({"traverse"}),
}


def _check_collisions(view: SchemaView) -> tuple[Edit, ...]:
    """Refuse a colliding source application at its callee.

    Parameters
    ----------
    view
        The parsed source and its byte spans.

    Returns
    -------
    tuple[Edit, ...]
        An empty tuple when every application keeps its meaning.

    Raises
    ------
    MigrationError
        If an application can resolve to a different operation.
    """
    names = analyze_names(ParseTree(view.schema, view.source))
    declarations: dict[str, dict[str, str]] = {"": {}}
    for declaration in (*names.declarations, *names.nested_declarations):
        declarations.setdefault(declaration.region, {})[declaration.name] = (
            declaration.kind
        )
    parents = {region.vid: region.parent for region in names.regions}
    for use in sorted((*names.occurrences, *names.nested), key=lambda item: item.start):
        builtins = _BUILTINS_BY_POSITION.get((use.parent_kind, use.field), ())
        if use.local or use.role != "reference" or use.text not in builtins:
            continue
        region = use.region
        while region and use.text not in declarations.get(region, {}):
            region = parents[region]
        if declarations.get(region, {}).get(use.text) != "computation":
            continue
        raise refusal(
            view,
            use.start,
            f"{use.text!r} can select both a released builtin and a computation",
            _REPLACEMENT,
        )
    return ()


_REPLACEMENT = (
    "distinct names for the computation and builtin, then call the intended name"
)

FEATURE = Feature(
    name="computation_names",
    file_collectors=(_check_collisions,),
    probes=(
        IdentityProbe(
            name="explicit-computation-binding",
            source=b"""define exp(x : Real) : Real !{} =
    return x + 2.0

define use() : Real !{} =
    let x <- exp(0.0)
    return x
""",
        ),
        IdentityProbe(
            name="builtin-without-a-computation",
            source=b"""define use() : Real !{} =
    return exp(0.0)
""",
        ),
        IdentityProbe(
            name="operand-named-like-a-host-builtin",
            source=b"""define flip(x : Real) : Bool !{} =
    return x == 0.0

define identity(x : Bool) : Bool !{} =
    return x

define use() : Bool !{} =
    identity(flip(0.0))
""",
        ),
        IdentityProbe(
            name="lexical-function-shadows-both-names",
            source=b"""define exp(x : Real) : Real !{} =
    return x + 2.0

define identity(x : Real) : Real !{} =
    return x

define use() : Real !{} =
    let exp = x -> x + 3.0
    identity(exp(0.0))
""",
        ),
    ),
    cuts=(
        Cut(
            name="computation-operand-shared-with-a-builtin",
            source=b"""define exp(x : Real) : Real !{} =
    return x + 2.0

define identity(x : Real) : Real !{} =
    return x

define use() : Real !{} =
    identity(exp(0.0))
""",
            line=8,
            column=14,
            replacement=_REPLACEMENT,
        ),
        Cut(
            name="pure-application-shared-with-a-builtin",
            source=b"""define exp(x : Real) : Real !{} =
    return x + 2.0

define use() : Real !{} =
    return 1.0 + exp(0.0)
""",
            line=5,
            column=18,
            replacement=_REPLACEMENT,
        ),
    ),
)


__all__: list[str] = []
