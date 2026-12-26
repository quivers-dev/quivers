"""In-container WebPPL probe.

The container has the `webppl` CLI on PATH. This driver transforms
each `sample(<dist>)`,
`observe(<dist>, <val>)` and `factor(<weight>)` call into a plain
JavaScript expression that accumulates a term into a running
`globalStore.lp`, then runs the program with `webppl` and parses the
printed log-density JSON.

WebPPL's `sample`, `observe`, and `factor` primitives are
CPS-transformed and only have meaning inside an inference algorithm.
To compute a joint
log-density at a clamped (params, data) point we lift the call into
plain JS that uses each distribution object's `score(value)` method
directly. The renderer's emission shape is structured enough that a
balanced-paren scan suffices to find the inner argument lists.

The renderer spells a draw in exactly three shapes, and the probe
lifts all three:

1. scalar, `var <name> = sample(<dist>);`
2. iid plate, `var <name> = repeat(<n>, function () { return
   <draw>; });`, where `<draw>` is either a `sample(<dist>)` or a
   further `repeat(...)` over a nested residual axis
3. indexed plate, `var <name> = mapIndexed(function (<i>, <j>) {
   return sample(<dist>); }, <plate>);` where `<dist>` reads `<i>`.

A fourth shape carries density without a site: a `marginalize` block
whose discrete latent the renderer integrates out emits its reduced
log-weight as `factor(<weight>)`, which the probe accumulates
directly.

A plated draw left unmodified would be redrawn at run time and omit
its prior contribution. After rewriting, the probe asserts that no
`sample(`, `observe(` or `factor(` token survives inside the model
function.

Scoring a distribution declared by the runtime prelude needs one
extra step. WebPPL's CPS transform compiles a member call
(`dist.score(v)`) as a plain JavaScript call, which reaches a
CPS-rewritten function with the wrong arity and yields a trampoline
thunk instead of a number. Binding the method to an identifier routes
the call through the transform. Built-in distributions instead use a
native JavaScript `score` method that rejects the CPS argument list.
The probe reads the prelude's
top-level `var <Name> = function (params) {` declarations and picks
the calling convention per family.

When `/io/export_names.json` is present the probe also reports the
program's exported value at each point. WebPPL's export surface is
the `model` function's own `return`, so the driver binds the call's
result and prints it alongside the log-density. The rewrite has
already clamped every draw, which makes that value a deterministic
function of the point.
"""

from __future__ import annotations

import json
import pathlib
import re
import shutil
import subprocess
import sys
from typing import TYPE_CHECKING

if sys.platform == "emscripten" and __package__:
    from ._reshape import export_payload, load_export_names, load_tables, reshape_point
else:
    from _reshape import (
        export_payload,
        load_export_names,
        load_tables,
        reshape_point,
    )

# The probe payload is strictly numeric: scalars and arbitrarily
# nested lists of the same. The aliases mirror `_reshape`'s and live
# under `TYPE_CHECKING` so the module still imports on the container's
# Python; `from __future__ import annotations` defers evaluation so the
# recursive `NestedNumber` reference resolves lazily.
if TYPE_CHECKING:
    from _reshape import NestedNumber, Point


_WEBPPL_BIN = shutil.which("webppl")

# WebPPL's CPS transform recurses over the whole program, so a large
# array literal (a 200-element response vector) overflows Node's
# default 984KB stack during compilation. The interpreter itself is
# plain Node, so invoking it through `node --stack-size` lifts the
# limit without changing any semantics.
_NODE_STACK_KIB = 40_000
_STACK_HEADROOM_KIB = 8 * 1024
_CALLS_PATH = "/io/driver-points.json"

# The CPS transform nests the continuation for each statement. Formatting those
# levels dominates compilation for large probes. Preload the same generator the
# WebPPL CLI will use and preserve its options, including source-map generation.
_COMPACT_CODEGEN = """\
const fs = require("node:fs");
const { createRequire } = require("node:module");
const webpplRequire = createRequire(fs.realpathSync(process.argv[1]));
const generator = webpplRequire("escodegen");
const generate = generator.generate;

generator.generate = function (ast, options = {}) {
  return generate.call(this, ast, {
    ...options,
    format: { ...options.format, compact: true },
  });
};
"""


def _node_stack_size() -> int:
    """Give V8 a compiler stack that fits its process stack.

    Returns
    -------
    int
        The V8 stack size in KiB.
    """
    import resource

    required = (_NODE_STACK_KIB + _STACK_HEADROOM_KIB) * 1024
    soft, hard = resource.getrlimit(resource.RLIMIT_STACK)
    available = required if hard == resource.RLIM_INFINITY else min(required, hard)
    if soft != resource.RLIM_INFINITY and soft < available:
        resource.setrlimit(resource.RLIMIT_STACK, (available, hard))
    margin = min(_STACK_HEADROOM_KIB, available // 8192)
    return min(_NODE_STACK_KIB, available // 1024 - margin)


def _find_matching(source: str, open_idx: int) -> int:
    """Return the index of the `)` matching the `(` at ``open_idx``.

    Tracks paren / brace / bracket nesting and skips over string
    literals. Raises ``ValueError`` when no match is found before
    end-of-string.
    """
    assert source[open_idx] == "(", source[open_idx]
    depth = 0
    i = open_idx
    n = len(source)
    while i < n:
        ch = source[i]
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
            if depth == 0:
                return i
        elif ch in "\"'":
            quote = ch
            i += 1
            while i < n and source[i] != quote:
                if source[i] == "\\":
                    i += 2
                    continue
                i += 1
        i += 1
    raise ValueError(f"unbalanced parenthesis starting at index {open_idx}")


def _split_top_level_comma(text: str) -> tuple[str, str]:
    """Split ``text`` at the top-level comma into ``(left, right)``.

    Used to split an `observe(dist, value)` argument list. Tracks
    paren / brace / bracket nesting and string literals so commas
    inside nested calls / arrays / objects / strings do not split.
    Raises ``ValueError`` when no top-level comma is found.
    """
    depth = 0
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch in "\"'":
            quote = ch
            i += 1
            while i < n and text[i] != quote:
                if text[i] == "\\":
                    i += 2
                    continue
                i += 1
        elif ch == "," and depth == 0:
            return text[:i].strip(), text[i + 1 :].strip()
        i += 1
    raise ValueError(f"no top-level comma in {text!r}")


_SAMPLE_DECL_RE = re.compile(r"\bvar\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*sample\s*\(")
_TENSOR_SAMPLE_RE = re.compile(r"\bT\s*\.\s*toScalars\s*\(\s*(sample\s*\()")
_REPEAT_DECL_RE = re.compile(r"\bvar\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*repeat\s*\(")
_MAPINDEXED_DECL_RE = re.compile(
    r"\bvar\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*mapIndexed\s*\("
)
_OBSERVE_RE = re.compile(r"\bobserve\s*\(")
_FACTOR_RE = re.compile(r"\bfactor\s*\(")

# `repeat`'s callback for an iid plate takes no arguments and its whole
# body is a single `return <draw>`, where `<draw>` is either a
# `sample(<dist>)` call or a further `repeat(...)` over a nested
# residual axis.
_IID_CALLBACK_HEAD_RE = re.compile(r"\Afunction\s*\(\s*\)\s*\{\s*return\s+")
# The two body shapes a lifted iid callback may take, matched at the
# start of the callback body.
_SAMPLE_CALL_RE = re.compile(r"\Asample\s*\(")
_REPEAT_CALL_RE = re.compile(r"\Arepeat\s*\(")
# `mapIndexed`'s callback binds the plate index and the (unused) plate
# element; the distribution expression reads the index.
_INDEXED_CALLBACK_RE = re.compile(
    r"\Afunction\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*,"
    r"\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)\s*\{\s*return\s+sample\s*\("
)
# Everything a lifted callback is allowed to have after its inner
# `sample(...)` call: the statement terminator and the closing brace.
_CALLBACK_TAIL_RE = re.compile(r"\A\s*;?\s*\}\s*\Z")

# A distribution the transpiler's runtime prelude declares, rather than
# one WebPPL ships. Anchored at line start so the model body's nested
# `var` bindings never match.
_GRAFTED_DIST_RE = re.compile(
    r"^var\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*"
    r"function\s*\(\s*params\s*\)\s*\{",
    re.MULTILINE,
)

# Distribution families whose `score(value)` expects a JavaScript
# boolean rather than the {0, 1} integer the probe receives in the
# Point's `data` map. The Python-side
# [`Point`][tests.transpile.probes._protocol.Point] contract pins
# every observation as a Python int / float / list, so the probe
# coerces booleanly-typed obs values to true / false at the call
# site via `(<value> === 1)`.
_BOOLEAN_VALUED_DISTS: frozenset[str] = frozenset({"Bernoulli"})

# Distribution families whose `score(value)` expects a WebPPL tensor
# rather than the plain JavaScript array the flat `Point` payload
# reshapes into. `Vector` is WebPPL's array-to-tensor constructor, and
# it is the same marshalling step `_reshape` performs for the array
# backends: the point's wire form is a list, the runtime's native
# container is not.
_VECTOR_VALUED_DISTS: frozenset[str] = frozenset({"Dirichlet", "MultivariateGaussian"})

# Top-level helper injected into every driver. See the module
# docstring for why a grafted distribution's `score` cannot be reached
# through a member call.
_PROBE_SCORE_HELPER = """\
var _qvr_probe_score = function (dist, value) {
  var scoreFn = dist.score;
  return scoreFn(value);
};"""

# The QIEC bridge's draw and score under the runtime's own `sample`
# and `factor`, as the transpiler emits them. A helper the model
# calls draws through these two, so the probe replaces them with
# clamped versions that read the site's value from `clampedParams`
# by its label and accumulate the score term the way the model's own
# lifted sites do.
_QIEC_DRAW_DEFINITION = (
    "var _qvr_qiec_draw = function(label, distribution) "
    "{ return sample(distribution); };"
)
_QIEC_ADD_DEFINITION = (
    "var _qvr_qiec_add = function(label, weight) { factor(weight); return null; };"
)
_QIEC_CLAMPED_DEFINITIONS = """\
var _qvr_probe_coerce = function (distribution, value) {
  var family = distribution.meta ? distribution.meta.name : null;
  if (family === "Bernoulli") { return value === 1; }
  if (family === "Dirichlet" || family === "MultivariateGaussian") {
    return Vector(value);
  }
  return value;
};
var _qvr_qiec_draw = function(label, distribution) {
  if (!_.has(clampedParams, label)) {
    error("webppl probe: helper site " + label + " has no clamp");
  }
  var value = clampedParams[label];
  globalStore.lp = globalStore.lp + _qvr_qiec_score(distribution, _qvr_probe_coerce(distribution, value));
  return value;
};
var _qvr_qiec_add = function(label, weight) {
  globalStore.lp = globalStore.lp + weight;
  return null;
};"""

# Fresh names the lifted plate callbacks bind. Prefixed so they cannot
# collide with a renderer-emitted binding.
_PLATE_INDEX_VAR = "_qvr_plate_i"


def _dist_family(dist_expr: str) -> str | None:
    """Extract the distribution family name from a `<Family>({...})`
    expression. Returns ``None`` when the expression does not match
    that shape.
    """
    stripped = dist_expr.lstrip()
    match = re.match(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(", stripped)
    if match is None:
        return None
    return match.group(1)


def _grafted_dist_names(source: str) -> frozenset[str]:
    """Distribution families the rendered source declares itself.

    The transpiler grafts a runtime prelude ahead of the model for
    every family WebPPL's `dists` module does not ship. Each graft is a
    top-level ``var <Name> = function (params) { ... }`` returning an
    object with `sample` / `score` / `support`.
    """
    return frozenset(_GRAFTED_DIST_RE.findall(source))


def _coerce_value(dist_expr: str, value_expr: str) -> str:
    """Marshal ``value_expr`` into the container the distribution's
    `score` expects: a JavaScript boolean for a Bernoulli-shaped
    support, a WebPPL tensor for a simplex-shaped one.

    Leaves the expression unchanged for every other distribution; the
    probe's data contract is otherwise a one-to-one match between QVR
    real / positive / integer values and WebPPL distribution scoring
    arguments.
    """
    family = _dist_family(dist_expr)
    if family is not None and family in _BOOLEAN_VALUED_DISTS:
        return f"(({value_expr}) === 1)"
    if family is not None and family in _VECTOR_VALUED_DISTS:
        return f"Vector({value_expr})"
    return value_expr


def _score_expr(
    dist_expr: str,
    value_expr: str,
    grafted: frozenset[str],
) -> str:
    """Build the JavaScript expression scoring ``value_expr`` under
    ``dist_expr``, picking the calling convention the family needs."""
    coerced = _coerce_value(dist_expr, value_expr)
    family = _dist_family(dist_expr)
    if family is not None and family in grafted:
        return f"_qvr_probe_score({dist_expr}, {coerced})"
    return f"({dist_expr}).score({coerced})"


def _statement_end(source: str, close_paren: int) -> int:
    """Index just past the `;` terminating the statement whose final
    `)` sits at ``close_paren``, so a rewrite leaves no empty
    statement behind."""
    tail = close_paren + 1
    while tail < len(source) and source[tail] in " \t":
        tail += 1
    if tail < len(source) and source[tail] == ";":
        tail += 1
    return tail


def _clamped_bind(name: str, score_term: str) -> str:
    """The replacement statement pair for one lifted draw: bind the
    name to its clamped value, then accumulate the score term."""
    return (
        f"var {name} = clampedParams.{name};\n"
        f"  globalStore.lp = globalStore.lp + {score_term};"
    )


def _iid_body_score(
    body: str,
    element: str,
    depth: int,
    grafted: frozenset[str],
) -> str | None:
    """Score the body of a lifted `repeat` callback at ``element``.

    ``body`` is the callback text after its ``return``, up to and
    including the callback's closing brace. Two shapes carry a draw:
    a bare ``sample(<dist>)``, which scores the clamped element under
    that distribution, and a further ``repeat(<n>, <callback>)``,
    which is one more residual axis of the same latent and recurses.

    Returns ``None`` when the body draws nothing, which is the
    deterministic use of `repeat` and needs no clamping. Raises when
    the body does draw but carries trailing statements this lift
    cannot account for, so an unrecognised emission never leaves a
    free latent scored at a redrawn value.
    """
    stripped = body.lstrip()
    for call_re, kind in (
        (_SAMPLE_CALL_RE, "sample"),
        (_REPEAT_CALL_RE, "repeat"),
    ):
        head = call_re.match(stripped)
        if head is None:
            continue
        open_paren = head.end() - 1
        close_paren = _find_matching(stripped, open_paren)
        args = stripped[open_paren + 1 : close_paren]
        tail = stripped[close_paren + 1 :]
        if _CALLBACK_TAIL_RE.match(tail) is None:
            msg = (
                f"webppl probe: a `repeat(...)` callback returns "
                f"`{kind}(...)` inside a body that does more than "
                f"return it; the probe cannot clamp it. "
                f"body: {body!r}"
            )
            raise ValueError(msg)
        if kind == "sample":
            return _score_expr(args.strip(), element, grafted)
        return _iid_plate_score(args, element, depth, grafted)
    return None


def _iid_plate_score(
    args: str,
    base: str,
    depth: int,
    grafted: frozenset[str],
) -> str | None:
    """Score one `repeat(<n>, <callback>)` axis of a clamped latent.

    ``base`` is the JavaScript expression naming the clamped value at
    the axes already peeled off, so the axis this call introduces
    subscripts it with a fresh index and hands the result to
    :func:`_iid_body_score`. Nested `repeat`s recurse, which is how a
    latent declared over two residual axes (an `(Item, Latent)` factor
    matrix, for instance) reaches its scalar leaves.
    """
    n_expr, callback = _split_top_level_comma(args)
    head = _IID_CALLBACK_HEAD_RE.match(callback)
    if head is None:
        return None
    index = f"{_PLATE_INDEX_VAR}{depth}"
    inner = _iid_body_score(
        callback[head.end() :],
        f"{base}[{index}]",
        depth + 1,
        grafted,
    )
    if inner is None:
        return None
    return f"sum(mapN(function ({index}) {{\n    return {inner};\n  }}, {n_expr}))"


def _lift_iid_plate(
    name: str,
    args: str,
    grafted: frozenset[str],
) -> str | None:
    """Lift ``repeat(<n>, function () { return <draw>; })``.

    Returns ``None`` when the callback is not a draw, which is the
    deterministic use of `repeat` (a broadcast concentration vector,
    a dummy plate array) and needs no clamping.
    """
    score_term = _iid_plate_score(args, name, 0, grafted)
    if score_term is None:
        return None
    return _clamped_bind(name, score_term)


def _lift_indexed_plate(
    name: str,
    args: str,
    grafted: frozenset[str],
) -> str | None:
    """Lift ``mapIndexed(function (<i>, <j>) { return sample(<dist>);
    }, <plate>)``.

    The distribution expression reads the plate index, so the lift
    keeps `mapIndexed` over the original plate array and indexes the
    clamped value with the same index variable. Returns ``None`` when
    the callback is a deterministic gather rather than a draw.
    """
    callback, plate_expr = _split_top_level_comma(args)
    head = _INDEXED_CALLBACK_RE.match(callback)
    if head is None:
        return None
    index_var, element_var = head.group(1), head.group(2)
    open_paren = head.end() - 1
    close_paren = _find_matching(callback, open_paren)
    dist_expr = callback[open_paren + 1 : close_paren].strip()
    tail = callback[close_paren + 1 :]
    if _CALLBACK_TAIL_RE.match(tail) is None:
        msg = (
            f"webppl probe: `var {name} = mapIndexed(...)` draws a "
            f"sample inside a callback whose body does more than "
            f"return it; the probe cannot clamp it. "
            f"callback: {callback!r}"
        )
        raise ValueError(msg)
    element = f"{name}[{index_var}]"
    score_term = (
        f"sum(mapIndexed(function ({index_var},{element_var}) {{\n"
        f"    return {_score_expr(dist_expr, element, grafted)};\n"
        f"  }}, {plate_expr}))"
    )
    return _clamped_bind(name, score_term)


def _rewrite_plated_samples(
    source: str,
    grafted: frozenset[str],
) -> str:
    """Replace every plated draw with a clamped bind plus a summed
    score accumulation over the plate."""
    lifts = (
        (_REPEAT_DECL_RE, _lift_iid_plate),
        (_MAPINDEXED_DECL_RE, _lift_indexed_plate),
    )
    for decl_re, lift in lifts:
        out: list[str] = []
        cursor = 0
        for match in decl_re.finditer(source):
            if match.start() < cursor:
                continue
            open_paren = match.end() - 1
            close_paren = _find_matching(source, open_paren)
            args = source[open_paren + 1 : close_paren]
            replacement = lift(match.group(1), args, grafted)
            if replacement is None:
                continue
            out.append(source[cursor : match.start()])
            out.append(replacement)
            cursor = _statement_end(source, close_paren)
        out.append(source[cursor:])
        source = "".join(out)
    return source


def _rewrite_sample(source: str, grafted: frozenset[str]) -> str:
    """Replace each ``var <name> = sample(<dist>);`` with a
    clamped-value bind plus a score accumulation.

    The emitted form is::

        var <name> = clampedParams.<name>;
        globalStore.lp = globalStore.lp + (<dist>).score(<name>);

    The original `sample` semantics is irrelevant here: the probe's
    contract is that every latent is supplied through ``clampedParams``.
    """
    out: list[str] = []
    cursor = 0
    for match in _SAMPLE_DECL_RE.finditer(source):
        out.append(source[cursor : match.start()])
        name = match.group(1)
        open_paren = match.end() - 1
        close_paren = _find_matching(source, open_paren)
        dist_expr = source[open_paren + 1 : close_paren].strip()
        out.append(_clamped_bind(name, _score_expr(dist_expr, name, grafted)))
        cursor = _statement_end(source, close_paren)
    out.append(source[cursor:])
    return "".join(out)


def _unwrap_tensor_samples(source: str) -> str:
    """Expose native tensor draws to the existing clamped sample rewrites.

    Parameters
    ----------
    source : str
        The generated WebPPL program. Each tensor draw is converted to
        an array before the surrounding model reads it.

    Returns
    -------
    str
        The program with the conversion removed at those draws. The
        clamped value is already an array.

    Raises
    ------
    ValueError
        If the conversion has anything besides one draw as its argument.
    """
    out: list[str] = []
    cursor = 0
    for match in _TENSOR_SAMPLE_RE.finditer(source):
        if match.start() < cursor:
            continue
        outer = source.index("(", match.start(), match.start(1))
        end = _find_matching(source, outer)
        sample_end = _find_matching(source, match.end() - 1)
        if source[sample_end + 1 : end].strip():
            raise ValueError("webppl probe expected one native tensor draw")
        out.append(source[cursor : match.start()])
        out.append(source[match.start(1) : sample_end + 1])
        cursor = end + 1
    out.append(source[cursor:])
    return "".join(out)


def _rewrite_observe(source: str, grafted: frozenset[str]) -> str:
    """Replace each ``observe(<dist>, <val>);`` with a score
    accumulation::

        globalStore.lp = globalStore.lp + (<dist>).score(<val>);
    """
    out: list[str] = []
    cursor = 0
    for match in _OBSERVE_RE.finditer(source):
        out.append(source[cursor : match.start()])
        open_paren = match.end() - 1
        close_paren = _find_matching(source, open_paren)
        inner = source[open_paren + 1 : close_paren]
        dist_expr, value_expr = _split_top_level_comma(inner)
        out.append(
            "globalStore.lp = globalStore.lp + "
            f"{_score_expr(dist_expr, value_expr, grafted)};"
        )
        cursor = _statement_end(source, close_paren)
    out.append(source[cursor:])
    return "".join(out)


def _rewrite_factor(source: str) -> str:
    """Replace each ``factor(<weight>);`` with a log-weight
    accumulation::

        globalStore.lp = globalStore.lp + (<weight>);

    `factor` is how the renderer spells a term that belongs to the
    density but to no site: the reduced measure a `marginalize` block
    leaves behind once its discrete latent is integrated out. WebPPL
    admits the primitive only under an inference algorithm, and the
    probe evaluates the model outside one, so the weight has to reach
    `globalStore.lp` the same way a scored site's does. Dropping it
    instead would score the un-reduced measure and report a finite
    number for a different program.
    """
    out: list[str] = []
    cursor = 0
    for match in _FACTOR_RE.finditer(source):
        out.append(source[cursor : match.start()])
        open_paren = match.end() - 1
        close_paren = _find_matching(source, open_paren)
        weight_expr = source[open_paren + 1 : close_paren].strip()
        out.append(f"globalStore.lp = globalStore.lp + ({weight_expr});")
        cursor = _statement_end(source, close_paren)
    out.append(source[cursor:])
    return "".join(out)


_MODEL_FN_RE = re.compile(r"\bvar\s+model\s*=\s*function\s*\(([^)]*)\)")
_LIVE_PRIMITIVE_RE = re.compile(r"\b(sample|observe|factor)\s*\(")


def _model_span(source: str) -> str:
    """The model function's declaration, from `var model` to its close.

    Parameters
    ----------
    source : str
        The rendered program.

    Returns
    -------
    str
        The balanced text of the declaration.
    """
    match = _MODEL_FN_RE.search(source)
    if match is None:
        raise ValueError("no `var model = function (...)` declaration found")
    open_brace = source.index("{", match.start())
    depth = 0
    for index in range(open_brace, len(source)):
        if source[index] == "{":
            depth += 1
        elif source[index] == "}":
            depth -= 1
            if depth == 0:
                return source[match.start() : index + 1]
    raise ValueError("unbalanced `var model = function (...)` declaration")


def _rewrite_qiec_bridge(source: str) -> str:
    """Replace the QIEC bridge's draw and score with clamped versions.

    Parameters
    ----------
    source : str
        The rendered program.

    Returns
    -------
    str
        The program with a helper's draws reading `clampedParams` by
        site label and its scores accumulating into `globalStore.lp`;
        unchanged when the program carries no QIEC bridge.
    """
    if _QIEC_DRAW_DEFINITION not in source:
        return source
    if _QIEC_ADD_DEFINITION not in source:
        raise ValueError("webppl probe: the QIEC bridge's `_qvr_qiec_add` is missing")
    return source.replace(_QIEC_DRAW_DEFINITION, _QIEC_CLAMPED_DEFINITIONS).replace(
        _QIEC_ADD_DEFINITION + "\n", ""
    )


def _assert_fully_lifted(rewritten: str) -> None:
    """Fail when a `sample` / `observe` / `factor` primitive survives
    the rewrite.

    A surviving `sample(` is the dangerous case: WebPPL draws it fresh
    on every run, so the site contributes no prior term and the
    returned log-density is a random number. A surviving `factor(`
    aborts the run outright, since WebPPL rejects the primitive
    outside inference. Checking the model declaration alone keeps the
    runtime prelude's `sample:` method definitions, its prose
    comments, and the QIEC runtime grafted after the model out of
    scope; a helper's draws reach the primitives only through the
    bridge's `_qvr_qiec_draw` and `_qvr_qiec_add`, which the driver
    replaces.
    """
    body = _model_span(rewritten)
    live = _LIVE_PRIMITIVE_RE.search(body)
    if live is None:
        return
    start = max(0, live.start() - 200)
    msg = (
        f"webppl probe: `{live.group(1)}(` survived the rewrite, so "
        f"that site would be redrawn at run time instead of scored at "
        f"the point's value. context:\n{body[start : live.end() + 200]}"
    )
    raise ValueError(msg)


def _model_parameter_names(source: str) -> tuple[str, ...]:
    """Return the formal parameter names of the rendered ``model``
    function in declaration order.

    The renderer always emits a single top-level
    ``var model = function (<inputs>) { ... };`` declaration. The
    probe binds each clamped data input by name before calling
    ``model``.
    """
    match = _MODEL_FN_RE.search(source)
    if match is None:
        raise ValueError("no `var model = function (...)` declaration found")
    raw = match.group(1).strip()
    if not raw:
        return ()
    return tuple(p.strip() for p in raw.split(","))


def _build_driver(
    rendered: str, parameter_names: tuple[str, ...], calls_path: str = _CALLS_PATH
) -> str:
    """Build one driver that scores each clamped point in sequence.

    The rendered program and score helpers occur once, so WebPPL
    compiles them once. Each evaluation binds its own data and latents
    and starts from an empty accumulator.

    Parameters
    ----------
    rendered : str
        The rendered model source.
    parameter_names : tuple of str
        The model's formal parameters in declaration order.
    calls_path : str
        The JSON point file in this probe’s private directory.

    Returns
    -------
    str
        WebPPL source that prints one score and export payload per point.
    """
    grafted = _grafted_dist_names(rendered)
    # The bridge is rewritten first so its primitives cannot be lifted
    # as sample or factor sites of the model.
    # A runtime law and a native law share the same clamped site.
    # Normalize only the model's calls, leaving helper bodies intact.
    body = _model_span(rendered)
    calls = re.sub(r"\b_qvr_(sample|observe)(?=\s*\()", r"\1", body)
    rewritten = _unwrap_tensor_samples(
        _rewrite_qiec_bridge(rendered.replace(body, calls, 1))
    )
    rewritten = _rewrite_plated_samples(rewritten, grafted)
    rewritten = _rewrite_sample(rewritten, grafted)
    rewritten = _rewrite_observe(rewritten, grafted)
    rewritten = _rewrite_factor(rewritten)
    _assert_fully_lifted(rewritten)
    call_args = ", ".join(
        f"__qvr_probe_point[1][{index}]" for index in range(len(parameter_names))
    )
    points = f'fs.readFileSync("{calls_path}", "utf8")'
    if sys.platform == "emscripten":
        # The browser compiler has no Node fs module. Preserve the exact
        # serialized points as a string and decode them at the same call.
        points = json.dumps(pathlib.Path(calls_path).read_text())
    return (
        "var __qvr_probe_eval = function (__qvr_probe_point) {\n"
        "globalStore.lp = 0;\n"
        "var clampedParams = __qvr_probe_point[0];\n"
        f"{_PROBE_SCORE_HELPER}\n"
        f"{rewritten}\n"
        f"var __qvr_exported = model({call_args});\n"
        # JSON would turn a score of -Infinity into null. Preserve the
        # score's sign and distinguish impossible draws from NaN.
        "console.log(JSON.stringify({log_density: '' + globalStore.lp, "
        "exported: __qvr_exported}));\n"
        "};\n"
        f"var __qvr_probe_points = JSON.parse({points});\n"
        "map(__qvr_probe_eval, __qvr_probe_points);\n"
    )


def main(io: pathlib.Path = pathlib.Path("/io")) -> None:
    source = (io / "source.js").read_text()
    points = json.loads((io / "points.json").read_text())
    shapes, dtypes = load_tables(io)

    if _WEBPPL_BIN is None and sys.platform != "emscripten":
        raise RuntimeError(
            "webppl probe: no `webppl` executable on PATH inside the container"
        )

    export_names = load_export_names(io)
    log_densities: list[float] = []
    exports: list[list[NestedNumber]] = []
    names = _model_parameter_names(source)
    reshaped: list[Point] = [reshape_point(point, shapes, dtypes) for point in points]
    calls = [
        (point.get("params", {}), [point.get("data", {}).get(name) for name in names])
        for point in reshaped
    ]
    # Keep tensors out of the CPS-transformed syntax tree.
    calls_path = io / "driver-points.json"
    calls_path.write_text(json.dumps(calls, allow_nan=False))
    driver = _build_driver(source, names, str(calls_path))
    wppl_path = io / "driver.wppl"
    wppl_path.write_text(driver)
    if sys.platform == "emscripten":
        from tests.transpile._webppl import run_webppl

        completed = run_webppl(wppl_path, check=False)
        stdout_text, stderr_text = completed.stdout, completed.stderr
    else:
        codegen_path = io / "probe-codegen.cjs"
        codegen_path.write_text(_COMPACT_CODEGEN)
        completed = subprocess.run(
            [
                "node",
                f"--stack-size={_node_stack_size()}",
                "--require",
                str(codegen_path),
                _WEBPPL_BIN,
                str(wppl_path),
                "--require",
                "fs",
            ],
            capture_output=True,
            timeout=120,
        )
        stdout_text = completed.stdout.decode("utf-8", "replace")
        stderr_text = completed.stderr.decode("utf-8", "replace")
    if completed.returncode != 0:
        raise RuntimeError(
            f"webppl exited {completed.returncode}: "
            f"driver:\n{driver}\nstdout={stdout_text}\nstderr={stderr_text}"
        )
    payloads: list[dict[str, NestedNumber]] = []
    # WebPPL also prints the value of the final expression. Only the
    # objects written by the driver have the probe's score field.
    for line in stdout_text.splitlines():
        text = line.strip()
        if not text.startswith("{"):
            continue
        try:
            candidate = json.loads(text)
        except json.JSONDecodeError:
            continue
        if isinstance(candidate, dict) and "log_density" in candidate:
            payloads.append(candidate)
    if len(payloads) != len(points):
        raise RuntimeError(
            f"webppl produced {len(payloads)} score lines for {len(points)} points\n"
            f"stdout={stdout_text!r}\nstderr={stderr_text!r}\ndriver:\n{driver}"
        )
    for payload in payloads:
        log_densities.append(float(payload["log_density"]))
        if export_names:
            returned = payload.get("exported")
            # A JS `return` the renderer never emitted leaves the call
            # `undefined`, which `JSON.stringify` drops from the object
            # entirely; the missing key is exactly the dropped-export
            # defect, and `export_payload` names it.
            if len(export_names) > 1 and isinstance(returned, list):
                # The WebPPL renderer spells a multi-name return as a
                # JS array; `export_payload` reads an ordered return
                # as a tuple.
                returned = tuple(returned)
            exports.append(export_payload(export_names, returned))

    result: dict[str, list] = {"log_densities": log_densities}
    if export_names:
        result["exports"] = exports
    (io / "result.json").write_text(json.dumps(result))


if __name__ == "__main__":
    main()
