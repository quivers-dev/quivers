"""An observation plated over its block's grouping object reads its rows by the identity.

A grouped ``marginalize`` block maps every row of an observation inside it to
a unit of the grouping object. An observation plated over that object is
indexed by the object itself, so it needs no ``via`` map: row ``r`` is unit
``r``, read row-major over the factors of a product. Any other plate has no
canonical map into the grouping object and has to name one: an object of the
same extent is another object, and the two orders of a product send the rows
to different units. The torch runtime and the reference run of the checked
program agree on the programs they accept, and both agree with the log joint
enumerated by hand; every entry point refuses the others with one message.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.distributions as td

from quivers.cli.check import check_file
from quivers.dsl import Compiler, CompileError, load, parse
from quivers.dsl.modules import ModuleError
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.dsl.qiec_lowering import lower_qvr_to_qiec
from quivers.inference.trace import trace
from quivers.qiec.program_runtime import run_program
from quivers.testing.runner import run_module

_SOURCE = """\
object Component : FinSet 2
object Item : FinSet 3
object Other : FinSet 3
object Subj : FinSet 2
object Cell : Item * Subj
object Resp : FinSet 4
program prog : Resp -> Real 1
    let probs <- sample Dirichlet(concentration=1.0) [over=Component]
    let mu : Component <- sample Normal(loc=0.0, scale=5.0)
    marginalize cls : Component <- Categorical(probs=probs) [over=GROUP, reduction=logsumexp]
        observe r : PLATE <- Normal(loc=mu[cls], scale=1.0)
        observe s : Resp <- Normal(loc=mu[cls], scale=2.0) [via=VIA]
    return probs
export prog
"""

_SITES = {"probs": (0.3, 0.7), "mu": (0.5, -1.0)}
_S = (0.4, -0.9, 1.7, 0.2)
_R = (0.1, -0.4, 1.3, 0.7, -2.0, 0.2)

#: Each case: the grouping object, the plate of ``r``, the ``via`` map of
#: ``s``, the extents of the grouping object's factors, and the maps' data.
_CASES = {
    "one-object": ("Item", "Item", "idx", (3,), {"idx": (0, 2, 2, 1)}),
    "product": (
        "[Item, Subj]",
        "Item * Subj",
        "[item_idx, subj_idx]",
        (3, 2),
        {"item_idx": (0, 2, 2, 1), "subj_idx": (1, 0, 1, 1)},
    ),
    "declared-product": (
        "[Item, Subj]",
        "Cell",
        "[item_idx, subj_idx]",
        (3, 2),
        {"item_idx": (0, 2, 2, 1), "subj_idx": (1, 0, 1, 1)},
    ),
}


def _program(group: str, plate: str, via: str) -> str:
    """The program with its grouping object, plate and index map filled in.

    Parameters
    ----------
    group : str
        The ``over`` option.
    plate : str
        The plate of the observation without an index map.
    via : str
        The index map of the other observation.

    Returns
    -------
    str
        QVR text.
    """
    return _SOURCE.replace("GROUP", group).replace("PLATE", plate).replace("VIA", via)


def _data(sizes: tuple[int, ...], maps: dict[str, tuple[int, ...]]) -> dict[str, tuple]:
    """The observations and index maps of a case.

    Parameters
    ----------
    sizes : tuple[int, ...]
        The extents of the grouping object's factors.
    maps : dict[str, tuple[int, ...]]
        The index maps of ``s``.

    Returns
    -------
    dict[str, tuple]
        ``r`` with one row per unit, ``s``, and the maps.
    """
    units = 1
    for size in sizes:
        units *= size
    return {"r": _R[:units], "s": _S, **maps}


def _closed_form(sizes: tuple[int, ...], maps: dict[str, tuple[int, ...]]) -> float:
    """The log joint, the units enumerated by hand.

    Row ``u`` of ``r`` belongs to unit ``u``; row ``j`` of ``s`` belongs to
    the unit its maps name, counted row-major over the factors.

    Parameters
    ----------
    sizes : tuple[int, ...]
        The extents of the grouping object's factors.
    maps : dict[str, tuple[int, ...]]
        The index maps of ``s``, one per factor in order.

    Returns
    -------
    float
        The log joint.
    """
    probs = torch.tensor(_SITES["probs"], dtype=torch.float64)
    mu = torch.tensor(_SITES["mu"], dtype=torch.float64)
    units = 1
    for size in sizes:
        units *= size
    unit_of_s = [0] * len(_S)
    for factor, size in zip(maps.values(), sizes, strict=True):
        unit_of_s = [unit * size + index for unit, index in zip(unit_of_s, factor)]
    total = td.Dirichlet(torch.ones(2, dtype=torch.float64)).log_prob(probs)
    total = total + td.Normal(0.0, 5.0).log_prob(mu).sum()
    for unit in range(units):
        weight = probs.log() + td.Normal(mu, 1.0).log_prob(
            torch.tensor(_R[unit], dtype=torch.float64)
        )
        for row, value in enumerate(_S):
            if unit_of_s[row] == unit:
                weight = weight + td.Normal(mu, 2.0).log_prob(
                    torch.tensor(value, dtype=torch.float64)
                )
        total = total + torch.logsumexp(weight, dim=0)
    return float(total)


def _tensor(values: tuple) -> torch.Tensor:
    """A host tensor, integral for index maps.

    Parameters
    ----------
    values : tuple
        The entries.

    Returns
    -------
    torch.Tensor
        Long when every entry is an integer, else floating.
    """
    if all(isinstance(value, int) for value in values):
        return torch.tensor(values, dtype=torch.long)
    return torch.tensor(values)


def _classic(source: str, clamps: dict[str, tuple]) -> float:
    """The torch runtime's log joint at clamped sites and observations.

    Parameters
    ----------
    source : str
        QVR text.
    clamps : dict[str, tuple]
        Every site, observation and index map, by name.

    Returns
    -------
    float
        The trace's log joint.
    """
    program = Compiler(parse(source)).compile()
    observations = {name: _tensor(values) for name, values in clamps.items()}
    log_joint = trace(
        program._morphism, torch.zeros(1, 1), observations=observations
    ).log_joint
    assert log_joint is not None
    return float(log_joint.sum())


def _reference(source: str, data: dict[str, tuple]) -> float:
    """The reference run's log joint of the checked program.

    Parameters
    ----------
    source : str
        QVR text.
    data : dict[str, tuple]
        The observations and index maps.

    Returns
    -------
    float
        The run's log joint.
    """
    module = lower_qvr_to_qiec(parse(source), file_path="program.qvr")
    return float(run_program(module, "prog", data=data, sites=_SITES).log_joint)


@pytest.mark.parametrize("case", list(_CASES), ids=list(_CASES))
def test_the_runtimes_agree_with_the_enumerated_joint(case: str) -> None:
    group, plate, via, sizes, maps = _CASES[case]
    source = _program(group, plate, via)
    data = _data(sizes, maps)
    expected = _closed_form(sizes, maps)
    assert _reference(source, data) == pytest.approx(expected, rel=1e-6)
    assert _classic(source, {**data, **_SITES}) == pytest.approx(expected, rel=1e-6)


_PER_ELEMENT = """\
object Item : FinSet 3
object Other : FinSet 3
program prog : Item -> Real 1
    let p : Item <- sample Beta(concentration1=2.0, concentration0=2.0)
    marginalize z : Item <- Bernoulli(probs=p)
        observe r : PLATE <- Normal(loc=real(z), scale=1.0)
    return p
export prog
"""

_REFUSED = {
    "an-object-of-the-same-size": (
        _program("Item", "Other", "idx"),
        "observation 'r' inside the marginalization grouped over 'Item' is "
        "plated over 'Other', which is not the grouping object",
    ),
    "the-factors-swapped": (
        _program("[Item, Subj]", "Subj * Item", "[item_idx, subj_idx]"),
        "observation 'r' inside the marginalization grouped over 'Item * Subj' "
        "is plated over 'Subj * Item', which is not the grouping object",
    ),
    "one-latent-per-element-of-another-object": (
        _PER_ELEMENT.replace("PLATE", "Other"),
        "observation 'r' inside the marginalization grouped over 'Item' is "
        "plated over 'Other', which is not the grouping object",
    ),
}


@pytest.mark.parametrize("case", list(_REFUSED), ids=list(_REFUSED))
def test_both_lowerings_refuse_any_other_plate(case: str) -> None:
    source, message = _REFUSED[case]
    compiler = Compiler(parse(source))
    compiler._specialize_data_objects()
    with pytest.raises(CompileError) as classic:
        compiler._build_program()
    assert message in str(classic.value)
    with pytest.raises(QiecDiagnosticError) as checked:
        lower_qvr_to_qiec(parse(source), file_path="program.qvr")
    assert message in checked.value.message


@pytest.mark.parametrize("case", list(_REFUSED), ids=list(_REFUSED))
def test_every_entry_point_refuses_any_other_plate(case: str, tmp_path: Path) -> None:
    source, message = _REFUSED[case]
    path = tmp_path / "subject.qvr"
    path.write_text(source, encoding="utf-8")
    report = run_module(path, None, roots=(tmp_path,))
    assert not report.ok
    assert message in report.error
    errors = [
        diagnostic.message
        for diagnostic in check_file(path, roots=(tmp_path,))
        if diagnostic.severity == "error"
    ]
    assert any(message in error for error in errors)
    with pytest.raises((CompileError, ModuleError, QiecDiagnosticError)) as refusal:
        load(path, roots=(tmp_path,))
    assert message in str(refusal.value)


def test_one_latent_per_element_reads_its_own_plate_by_the_identity() -> None:
    source = _PER_ELEMENT.replace("PLATE", "Item")
    data = {"r": (0.3, -1.2, 0.8)}
    sites = {"p": (0.2, 0.5, 0.9)}
    p = torch.tensor(sites["p"], dtype=torch.float64)
    r = torch.tensor(data["r"], dtype=torch.float64)
    one = td.Normal(1.0, 1.0).log_prob(r) + p.log()
    zero = td.Normal(0.0, 1.0).log_prob(r) + (1 - p).log()
    expected = float(
        td.Beta(2.0, 2.0).log_prob(p).sum()
        + torch.logsumexp(torch.stack([zero, one]), dim=0).sum()
    )
    module = lower_qvr_to_qiec(parse(source), file_path="program.qvr")
    reference = float(run_program(module, "prog", data=data, sites=sites).log_joint)
    assert reference == pytest.approx(expected, rel=1e-6)
    assert _classic(source, {**data, **sites}) == pytest.approx(expected, rel=1e-6)
