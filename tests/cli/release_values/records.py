"""What a release did with a program, in a form another release can read.

A value is written as JSON text that keeps what a comparison needs: whether a
number is a truth value, an integer, a real or a complex number, a tensor's
shape, and the names of constructors and labels. The module uses only names
that every release it is run under defines.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from itertools import count
from math import isclose, isnan

import didactic.api as dx
import torch

from quivers.qiec.evaluator import (
    RuntimeConstructor,
    RuntimeRecord,
    RuntimeVariant,
)

type Encoded = None | bool | int | float | str | list["Encoded"] | dict[str, "Encoded"]
"""The JSON form of a value."""

type Decoded = (
    None
    | bool
    | int
    | float
    | complex
    | str
    | torch.Tensor
    | list["Decoded"]
    | tuple["Decoded", ...]
    | dict[str, "Decoded"]
)
"""A value read back from its JSON form."""

TOLERANCE = 1e-12
"""The relative distance allowed between two reals, at two releases or in the
two runtimes of one."""

_DTYPES: dict[str, torch.dtype] = {
    str(dtype): dtype
    for dtype in (
        torch.bool,
        torch.int32,
        torch.int64,
        torch.float32,
        torch.float64,
        torch.complex64,
        torch.complex128,
    )
}


class UnwrittenValue(ValueError):
    """A value with no JSON form, such as a function."""


class DrawRecord(dx.Model):
    """One value a program drew.

    Parameters
    ----------
    family
        The family it was drawn from.
    value
        The value, as JSON text.
    """

    family: str
    value: str


class RunRecord(dx.Model):
    """One run of a program.

    Parameters
    ----------
    style
        How the inputs were filled, for a report.
    seed
        The seed the draws were made with.
    statics
        The length given to each open axis and the type to each open type, as
        they are written.
    inputs
        The value of each parameter, as JSON text.
    log_weights
        Named log weights for a deterministic deduction's parameter store.
    tensors
        Named tensor parameters of a checked Param.get request, as JSON text.
    draws
        The values drawn, in order.
    value
        The value returned, as JSON text.
    log_joint
        The log joint density, as JSON text.
    failure
        Why the run gave no value, or empty.
    outside
        The family and parameter whose value is outside the family's domain,
        or empty.
    constraint
        The constraint that value does not satisfy, or empty.
    compiled
        The log joint density of the runtime inference uses, at the same
        inputs and draws, as JSON text.
    runtime
        That runtime: ``compiled`` for a tensor program, ``checked`` for the
        checked computation, or empty where there is no density.
    uncompiled
        Why that runtime gives no density, or empty.
    rounding
        How far other roundings of the reference machine's arithmetic move
        its log joint density (`rounding_spread`), measured where the two
        runtimes differ by more than `TOLERANCE`.
    """

    style: str
    seed: int
    statics: dict[str, str] = dx.field(default_factory=dict)
    inputs: dict[str, str] = dx.field(default_factory=dict)
    log_weights: dict[str, float] = dx.field(default_factory=dict)
    tensors: dict[str, str] = dx.field(default_factory=dict)
    draws: tuple[DrawRecord, ...] = ()
    value: str = "null"
    log_joint: str = "null"
    failure: str = ""
    outside: str = ""
    constraint: str = ""
    compiled: str = "null"
    runtime: str = ""
    uncompiled: str = ""
    rounding: float = 0.0


class ProgramRecord(dx.Model):
    """The runs of one program.

    Parameters
    ----------
    name
        The program's name.
    runs
        Its runs.
    aside
        A run outside the domain of a law for each constraint that one was
        outside of, where the program also has runs inside. A release says
        with it whether it accepts such inputs.
    reason
        Why it has no runs, or empty.
    unfinished
        Whether its time or its process ended before its runs did, so that
        nothing can be said of it.
    within
        The programs of the source whose computations call it, for one that no
        source declares.
    limited
        The inputs that were left out, for a program that no other input ran
        inside the domains of its laws, or empty.
    """

    name: str
    runs: tuple[RunRecord, ...] = ()
    aside: tuple[RunRecord, ...] = ()
    reason: str = ""
    unfinished: bool = False
    within: tuple[str, ...] = ()
    limited: str = ""


class FileRecord(dx.Model):
    """The programs of one file.

    Parameters
    ----------
    path
        The file, relative to the root it was read under.
    programs
        Its programs.
    reason
        Why the file did not load or did not migrate, or empty.
    unfinished
        Whether the time or the process ended before the file was read, so
        that nothing can be said of it.
    seconds
        The time the file took.
    generated
        Checked content hashes of computations the source does not declare.
    row
        The migration's row that refuses the file, or empty.
    """

    path: str
    programs: tuple[ProgramRecord, ...] = ()
    reason: str = ""
    unfinished: bool = False
    seconds: float = 0.0
    row: str = ""
    generated: dict[str, str] = dx.field(default_factory=dict)


def encode[T](value: T, constructors: Mapping[str, str]) -> str:
    """Write a value as JSON text.

    Parameters
    ----------
    value : T
        The value: host data or a value of the reference machine.
    constructors : Mapping[str, str]
        The name of each constructor, by its identity's digest.

    Returns
    -------
    str
        The text.

    Raises
    ------
    UnwrittenValue
        If the value, or a part of it, has no JSON form.
    """
    return json.dumps(_encoded(value, constructors))


def _encoded[T](value: T, constructors: Mapping[str, str]) -> Encoded:
    """The JSON form of a value.

    Parameters
    ----------
    value : T
        The value.
    constructors : Mapping[str, str]
        The name of each constructor, by its identity's digest.

    Returns
    -------
    Encoded
        The form.

    Raises
    ------
    UnwrittenValue
        If the value, or a part of it, has no JSON form.
    """
    if value is None or isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, complex):
        return {"complex": [value.real, value.imag]}
    if isinstance(value, torch.Tensor):
        flat = value.detach().cpu().reshape(-1)
        entries = torch.view_as_real(flat) if flat.is_complex() else flat
        return {
            "tensor": str(value.dtype),
            "shape": list(value.shape),
            "entries": entries.tolist(),
        }
    if isinstance(value, list):
        return [_encoded(item, constructors) for item in value]
    if isinstance(value, tuple):
        return {"tuple": [_encoded(item, constructors) for item in value]}
    if isinstance(value, dict):
        return {
            "fields": {
                str(name): _encoded(item, constructors) for name, item in value.items()
            }
        }
    if isinstance(value, RuntimeRecord):
        return {
            "fields": {
                label: _encoded(item, constructors)
                for label, item in zip(value.labels, value.values, strict=True)
            }
        }
    if isinstance(value, RuntimeVariant):
        return {
            "variant": value.label,
            "payload": _encoded(value.payload, constructors),
        }
    if isinstance(value, RuntimeConstructor):
        return {
            "constructor": constructors.get(value.constructor.digest, "?"),
            "of": [_encoded(item, constructors) for item in value.fields],
        }
    raise UnwrittenValue(f"a {type(value).__name__} has no written form")


def decode(text: str) -> Decoded:
    """Read host data back from its JSON text.

    Parameters
    ----------
    text : str
        Text `encode` wrote for a number, a tensor, or these nested in lists,
        tuples and named fields.

    Returns
    -------
    Decoded
        The value.

    Raises
    ------
    UnwrittenValue
        If the text is of another kind of value.
    """
    return _decoded(json.loads(text))


def _decoded(form: Encoded) -> Decoded:
    """Read host data back from its JSON form.

    Parameters
    ----------
    form : Encoded
        The form.

    Returns
    -------
    Decoded
        The value.

    Raises
    ------
    UnwrittenValue
        If the form is of another kind of value.
    """
    match form:
        case {"complex": [int() | float() as real, int() | float() as imaginary]}:
            return complex(real, imaginary)
        case {"tensor": str() as dtype, "shape": list() as shape, "entries": entries}:
            flat = torch.tensor(entries, dtype=_ENTRY_DTYPES.get(dtype, _DTYPES[dtype]))
            if dtype in _ENTRY_DTYPES:
                flat = torch.view_as_complex(flat.reshape(-1, 2))
            return flat.reshape([axis for axis in shape if isinstance(axis, int)])
        case {"tuple": list() as items}:
            return tuple(_decoded(item) for item in items)
        case {"fields": dict() as fields}:
            return {name: _decoded(item) for name, item in fields.items()}
        case dict():
            raise UnwrittenValue(f"{sorted(form)} is no host data")
        case list():
            return [_decoded(item) for item in form]
        case _:
            return form


_ENTRY_DTYPES: dict[str, torch.dtype] = {
    str(torch.complex64): torch.float32,
    str(torch.complex128): torch.float64,
}
"""The dtype of the paired parts of a complex tensor's entries."""


def _kind(dtype: str) -> str:
    """The kind of number a tensor holds.

    Parameters
    ----------
    dtype : str
        The dtype as text.

    Returns
    -------
    str
        ``bool``, ``int``, ``float`` or ``complex``.
    """
    name = dtype.removeprefix("torch.")
    return name.rstrip("0123456789")


def _number_form(form: Encoded) -> tuple[str, list[int], list[Encoded]] | None:
    """A number or a tensor of numbers as its kind, shape and entries.

    Parameters
    ----------
    form : Encoded
        A value's JSON form.

    Returns
    -------
    tuple[str, list[int], list[Encoded]] or None
        The parts, or ``None`` for a value that is no number. A number on
        its own has no axis, as a tensor without axes has none.
    """
    match form:
        case bool() | int() | float():
            return type(form).__name__, [], [form]
        case {"complex": list() as parts}:
            return "complex", [], [parts]
        case {"tensor": str() as dtype, "shape": list() as shape, "entries": entries}:
            axes: list[int] = [axis for axis in shape if isinstance(axis, int)]
            found: list[Encoded] = (
                [*entries] if isinstance(entries, list) else [entries]
            )
            return _kind(dtype), axes, found
        case _:
            return None


def difference(before: str, after: str, *, tolerance: float) -> str:
    """Where two values differ.

    Truth values, integers, finite elements, names and shapes are compared
    exactly, and the kind of a number is compared: the integer 1 differs from
    the real 1.0.

    Parameters
    ----------
    before : str
        One value, as `encode` writes it.
    after : str
        The other.
    tolerance : float
        The relative distance allowed between two reals, and the absolute
        distance allowed at zero.

    Returns
    -------
    str
        The first difference, with the place it is at, or empty.
    """
    return _difference(json.loads(before), json.loads(after), "the value", tolerance)


def _difference(before: Encoded, after: Encoded, place: str, tolerance: float) -> str:
    """The first difference of two JSON forms.

    Parameters
    ----------
    before : Encoded
        One form.
    after : Encoded
        The other.
    place : str
        The place compared, for the report.
    tolerance : float
        The distance allowed between two reals.

    Returns
    -------
    str
        The difference, or empty.
    """
    one, other = _number_form(before), _number_form(after)
    if one is not None and other is not None:
        return _number_difference(one, other, place, tolerance)
    if isinstance(before, dict) and isinstance(after, dict):
        if before.keys() != after.keys():
            return f"{place} has parts {sorted(before)} and {sorted(after)}"
        parts = ((f"{name} of {place}", before[name], after[name]) for name in before)
        return _first_difference(parts, tolerance)
    if isinstance(before, list) and isinstance(after, list):
        if len(before) != len(after):
            return f"{place} has {len(before)} items and {len(after)}"
        pairs = zip(count(), before, after)
        parts = ((f"item {at} of {place}", a, b) for at, a, b in pairs)
        return _first_difference(parts, tolerance)
    if type(before) is type(after) and before == after:
        return ""
    return f"{place} is {_short(before)} and {_short(after)}"


def _first_difference(
    parts: Iterable[tuple[str, Encoded, Encoded]], tolerance: float
) -> str:
    """The first difference among paired parts.

    Parameters
    ----------
    parts : Iterable[tuple[str, Encoded, Encoded]]
        Each part's place and its two forms.
    tolerance : float
        The distance allowed between two reals.

    Returns
    -------
    str
        The difference, or empty.
    """
    found = (_difference(a, b, place, tolerance) for place, a, b in parts)
    return next(filter(None, found), "")


def _number_difference(
    before: tuple[str, list[int], list[Encoded]],
    after: tuple[str, list[int], list[Encoded]],
    place: str,
    tolerance: float,
) -> str:
    """The first difference of two numbers or tensors.

    Parameters
    ----------
    before : tuple[str, list[int], list[Encoded]]
        One value's kind, shape and entries.
    after : tuple[str, list[int], list[Encoded]]
        The other's.
    place : str
        The place compared, for the report.
    tolerance : float
        The distance allowed between two reals.

    Returns
    -------
    str
        The difference, or empty.
    """
    if before[0] != after[0]:
        return (
            f"{place} is of kind {before[0]}, {_short(before[2])}, and of kind "
            f"{after[0]}, {_short(after[2])}"
        )
    if before[1] != after[1]:
        return f"{place} has shape {before[1]} and {after[1]}"
    for at, (one, other) in enumerate(zip(before[2], after[2], strict=True)):
        if not _same_entry(one, other, tolerance):
            where = f"entry {at} of {place}" if before[1] else place
            return f"{where} is {_short(one)} and {_short(other)}"
    return ""


def _same_entry(one: Encoded, other: Encoded, tolerance: float) -> bool:
    """Whether two entries of one kind agree.

    Parameters
    ----------
    one : Encoded
        One entry; a complex one is its pair of parts.
    other : Encoded
        The other.
    tolerance : float
        The distance allowed between two reals.

    Returns
    -------
    bool
        Whether they agree. A real that is not a number agrees with another.
    """
    if isinstance(one, list) and isinstance(other, list):
        pairs = zip(one, other, strict=True)
        return all(_same_entry(a, b, tolerance) for a, b in pairs)
    if isinstance(one, float) and isinstance(other, float):
        if isnan(one) or isnan(other):
            return isnan(one) and isnan(other)
        return isclose(one, other, rel_tol=tolerance, abs_tol=tolerance)
    return one == other


def _short(form: Encoded) -> str:
    """A form as a report shows it.

    Parameters
    ----------
    form : Encoded
        The form.

    Returns
    -------
    str
        Its text, cut where it is long.
    """
    text = json.dumps(form)
    return text if len(text) <= 60 else f"{text[:57]}..."
