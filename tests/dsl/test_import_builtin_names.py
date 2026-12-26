"""A builtin named in an imported module's body is the builtin.

The flat program of a module graph keeps the root module's declarations
under their source names, and an imported module's body writes a builtin
by its bare name, so the two meet in one namespace. An imported module
cannot see the root, so its bare builtin names must not read as the root's
declarations. Each test imports a module whose body uses a builtin of one
kind while the root declares a name of the same spelling, and pins both
readings: the imported body's value is the builtin's, and the root's own
code reaches the root's declaration.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from quivers.dsl import loads, lower_flat_to_qiec
from quivers.dsl.modules import interpret, load_file_graph
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec import QiecModule, invoke_entry

HALF_LOG_TWO_PI = 0.5 * math.log(2.0 * math.pi)


def _lowered(tmp_path: Path, imported: str, root: str) -> QiecModule:
    """Lower a root module that imports ``helper`` as ``H``.

    Parameters
    ----------
    tmp_path : Path
        The directory both files are written to.
    imported : str
        The source of ``helper.qvr``.
    root : str
        The source of the root module, ``client.qvr``.

    Returns
    -------
    QiecModule
        The lowered flat program.
    """
    (tmp_path / "helper.qvr").write_text(imported)
    client = tmp_path / "client.qvr"
    client.write_text(root)
    return lower_flat_to_qiec(
        interpret(load_file_graph(client, roots=(tmp_path,))),
        module_name="client",
        file_path=str(client),
    )


def _value(module: QiecModule, name: str, *arguments: float) -> float:
    """Run an entry point and read its real answer.

    Parameters
    ----------
    module : QiecModule
        The lowered program.
    name : str
        The entry's source name.
    *arguments : float
        Its arguments.

    Returns
    -------
    float
        The answer.
    """
    return float(torch.as_tensor(invoke_entry(module, name, arguments).value))


def _standard_normal(y: float) -> float:
    """The standard Normal log density.

    Parameters
    ----------
    y : float
        The point.

    Returns
    -------
    float
        ``-y^2 / 2 - log(2 pi) / 2``.
    """
    return -0.5 * y * y - HALF_LOG_TWO_PI


WEIGHTS_ROOT = """\
import std.weights as weights

object Line : Real 1

program unit_score(x : Real) : Unit -> Line
    score s = x
    return x

define weight(x : Real) : Real !{} =
    return x

define run(x : Real) : Real * LogWeight !{} =
    handle score with weights.weigh in
        unit_score(x)

define read(x : Real) : Real !{} =
    let r <- run(x)
    return weight_value(r[1])

define own(x : Real) : Real !{} =
    let y <- weight(x)
    return y + 1.0
"""


def test_std_weights_handler_reads_the_builtin_weight_beside_a_root_weight(
    tmp_path: Path,
) -> None:
    """``weights.weigh`` builds its ``LogWeight`` with the builtin ``weight``."""
    client = tmp_path / "client.qvr"
    client.write_text(WEIGHTS_ROOT)
    module = lower_flat_to_qiec(
        interpret(load_file_graph(client, roots=(tmp_path,))),
        module_name="client",
        file_path=str(client),
    )
    assert _value(module, "read", 0.5) == pytest.approx(0.5, rel=1e-12)
    assert _value(module, "read", -1.25) == pytest.approx(-1.25, rel=1e-12)
    assert _value(module, "weight", 2.0) == 2.0
    assert _value(module, "own", 2.0) == 3.0


def test_a_primitive_in_an_import_is_the_primitive_beside_a_root_define(
    tmp_path: Path,
) -> None:
    """The import's ``exp(log(2.0))`` is 2 although the root defines ``exp``."""
    module = _lowered(
        tmp_path,
        """\
export define twice(x : Real) : Real !{} =
    return exp(log(2.0)) * x
""",
        """\
import helper as H

define exp(x : Real) : Real !{} =
    return x + 10.0

define run(x : Real) : Real !{} =
    let y <- H.twice(x)
    return y

define own(x : Real) : Real !{} =
    let y <- exp(x)
    return y
""",
    )
    assert _value(module, "run", 1.5) == pytest.approx(3.0, rel=1e-12)
    assert _value(module, "own", 1.5) == 11.5


def test_the_reproduction_through_loads_and_roots(tmp_path: Path) -> None:
    """``loads`` with import roots reads the import's primitive alike."""
    (tmp_path / "helper.qvr").write_text(
        """\
export define twice(x : Real) : Real !{} =
    return exp(log(2.0)) * x
"""
    )
    program = loads(
        """\
import helper as H

define exp(x : Real) : Real !{} =
    return x

define run() : Real !{} =
    let y <- H.twice(1.5)
    return y
""",
        roots=(tmp_path,),
    )
    assert program.qiec is not None
    assert _value(program.qiec, "run") == pytest.approx(3.0, rel=1e-12)
    assert _value(program.qiec, "exp", 4.0) == 4.0


def test_a_tensor_kernel_in_an_import_is_the_kernel_beside_a_root_define(
    tmp_path: Path,
) -> None:
    """The import's ``cumprod`` multiplies although the root defines one."""
    module = _lowered(
        tmp_path,
        """\
export define last(x : Real) : Real !{} =
    let v = [x, 2.0, 3.0]
    let c = cumprod(v, axis=0)
    return c[2]
""",
        """\
import helper as H

define cumprod(x : Real) : Real !{} =
    return x - 1.0

define run(x : Real) : Real !{} =
    let y <- H.last(x)
    return y

define own(x : Real) : Real !{} =
    let y <- cumprod(x)
    return y
""",
    )
    assert _value(module, "run", 1.5) == pytest.approx(9.0, rel=1e-12)
    assert _value(module, "own", 1.5) == 0.5


def test_a_builtin_type_constructor_in_an_import_is_the_builtin(
    tmp_path: Path,
) -> None:
    """The import's ``Sampleable[Real]`` is the builtin type, not the root's family."""
    module = _lowered(
        tmp_path,
        """\
define standard() : Sampleable[Real] !{} =
    return Normal(loc=0.0, scale=1.0)

export define density(x : Real) : Real !{} =
    let d <- standard()
    return weight_value(log_prob(d, x))
""",
        """\
import helper as H

family Sampleable[A : Type] : Type
    constructor Plain : Sampleable[A]
    constructor Marked : Sampleable[A]

define run(x : Real) : Real !{} =
    let y <- H.density(x)
    return y

define own(s : Sampleable[Real]) : Int !{} =
    case s
        Plain =>
            return 1
        Marked =>
            return 2

define marked() : Int !{} =
    let s = (Marked : Sampleable[Real])
    let k <- own(s)
    return k
""",
    )
    assert _value(module, "run", 0.5) == pytest.approx(_standard_normal(0.5), rel=1e-12)
    assert _value(module, "marked") == 2


SCORE_HELPER = """\
instance tally : Score

handler total for Score : Real -> Real [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    add(w : LogWeight) resumes 1 =>
        let v <- resume()
        return v + weight_value(w)

define body(x : Real) : Real !{tally} =
    perform tally.add(weight(x))
    return x

export define scored(x : Real) : Real !{} =
    handle tally with total in
        body(x)
"""

SCORE_ROOT = """\
effect Score
    add : Real -> Unit

instance tally : Score

handler count for Score : Real -> Real [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    add(v : Real) resumes 1 =>
        let r <- resume()
        return r + 10.0 * v

define body(x : Real) : Real !{tally} =
    perform tally.add(x)
    return x

define own(x : Real) : Real !{} =
    handle tally with count in
        body(x)
"""


def test_a_prelude_interface_in_an_import_reads_the_prelude(tmp_path: Path) -> None:
    """The import's ``Score`` is the prelude's, beside a root without one."""
    module = _lowered(
        tmp_path,
        SCORE_HELPER,
        """\
import helper as H

define run(x : Real) : Real !{} =
    let y <- H.scored(x)
    return y
""",
    )
    assert _value(module, "run", 1.5) == pytest.approx(3.0, rel=1e-12)


def test_a_root_effect_named_as_a_prelude_interface_serves_the_root(
    tmp_path: Path,
) -> None:
    """The root's own ``Score`` reaches the root's declaration."""
    module = _lowered(tmp_path, SCORE_HELPER, SCORE_ROOT)
    assert _value(module, "own", 1.5) == pytest.approx(16.5, rel=1e-12)


def test_a_root_effect_beside_the_prelude_interface_an_import_uses_is_refused(
    tmp_path: Path,
) -> None:
    """A checked module holds one interface per name, so the pair is refused.

    The import's ``Score`` is the prelude's and is not read as the root's;
    the two cannot share the module, and the refusal names the root's
    declaration.
    """
    root = (
        "import helper as H\n\n"
        + SCORE_ROOT
        + """
define run(x : Real) : Real !{} =
    let y <- H.scored(x)
    return y
"""
    )
    with pytest.raises(QiecDiagnosticError, match="prelude interface") as caught:
        _lowered(tmp_path, SCORE_HELPER, root)
    assert caught.value.line == 3


def test_an_imported_functor_reads_builtins_and_the_root_names_it_is_applied_at(
    tmp_path: Path,
) -> None:
    """Generic code sees the root's ``Box`` it is applied at, and the builtin ``exp``."""
    module = _lowered(
        tmp_path,
        """\
export signature Carrier
    family T : Type
    define make() : T !{}
    define read(t : T) : Real !{}

export module Use(C : Carrier)
    export define echo(t : C.T) : C.T !{} =
        return t

    export define go() : Real !{} =
        let t <- C.make()
        let u <- echo(t)
        let r <- C.read(u)
        return r * exp(0.0)
""",
        """\
import helper as G

family Box : Type
    constructor B : Real -> Box

define exp(x : Real) : Real !{} =
    return x + 10.0

module Mine : G.Carrier
    export family T : Type = Box

    export define make() : T !{} =
        return B(2.5)

    export define read(t : T) : Real !{} =
        case t
            B(x) =>
                return x

module Applied = G.Use(Mine)

define run() : Real !{} =
    Applied.go()

define own(x : Real) : Real !{} =
    let y <- exp(x)
    return y
""",
    )
    assert _value(module, "run") == pytest.approx(2.5, rel=1e-12)
    assert _value(module, "own", 1.0) == 11.0
