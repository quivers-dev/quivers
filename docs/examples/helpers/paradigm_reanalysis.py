"""Immutable assignment snapshots for the bounded paradigm reanalysis gallery."""

from dataclasses import dataclass, field
from typing import cast

import torch

from quivers.continuous.tensor_backend import TensorBackend
from quivers.qiec import (
    FixedRelationRuntimeProvider,
    ProgramRun,
    QiecModule,
    run_program,
    sample_program,
)

_Row = tuple[int, ...]
_Histogram = tuple[tuple[_Row, ...], ...]


@dataclass(frozen=True, slots=True)
class ParadigmAssignments:
    """Own a corpus and its current assignments for the three-token gallery."""

    words: _Row
    tables: _Row
    seats: _Row
    _counts: _Histogram = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        for name, extent in (("words", 2), ("tables", 3), ("seats", 2)):
            values = tuple(getattr(self, name))
            if len(values) != 3 or any(
                type(value) is not int or not 0 <= value < extent for value in values
            ):
                raise ValueError(
                    f"{name} must contain three integer indices below {extent}"
                )
            object.__setattr__(self, name, values)

        counts = [[[0, 0] for _ in range(2)] for _ in range(3)]
        for word, table, seat in zip(self.words, self.tables, self.seats, strict=True):
            counts[table][seat][word] += 1
        object.__setattr__(
            self,
            "_counts",
            tuple(tuple(tuple(row) for row in table) for table in counts),
        )

    def step(
        self,
        checked: QiecModule,
        providers: tuple[FixedRelationRuntimeProvider, ...],
        *,
        held: int,
        table_concentration: float | torch.Tensor,
        seat_concentration: float | torch.Tensor,
        placement: int | None = None,
    ) -> tuple[ProgramRun, "ParadigmAssignments"]:
        """Draw or replay a placement and return its result and accepted snapshot.

        The checked program scores the retained spelling counts with the live
        provider bindings. An impossible replay leaves this snapshot available
        as the next one. A failed run raises and leaves the receiver intact.
        """
        if type(held) is not int or not 0 <= held < len(self.words):
            raise ValueError("held must identify a token position")
        if placement is not None and (
            type(placement) is not int or not 0 <= placement < 6
        ):
            raise ValueError("placement must identify one of the six table-seat cells")

        word = self.words[held]
        retained = self._held_out(held)
        data = {
            "hist": retained,
            "next_word": word,
            "table_concentration": table_concentration,
            "seat_concentration": seat_concentration,
        }
        backend = TensorBackend()
        if placement is None:
            result = sample_program(
                checked,
                "reassign_retained",
                data=data,
                providers=providers,
                distributions=backend,
            )
        else:
            result = run_program(
                checked,
                "reassign_retained",
                data=data,
                providers=providers,
                sites={"placement": placement},
                distributions=backend,
            )

        logits, _, chosen = cast(
            tuple[torch.Tensor, torch.Tensor, torch.Tensor], result.value
        )
        ordinal = int(chosen)
        if bool(logits[ordinal].isneginf()):
            return result, self

        table, seat = divmod(ordinal, 2)
        if (table, seat) == (self.tables[held], self.seats[held]):
            return result, self

        next_state = object.__new__(ParadigmAssignments)
        object.__setattr__(next_state, "words", self.words)
        object.__setattr__(next_state, "tables", _replace(self.tables, held, table))
        object.__setattr__(next_state, "seats", _replace(self.seats, held, seat))
        object.__setattr__(next_state, "_counts", _bump(retained, table, seat, word, 1))
        return result, next_state

    def _held_out(self, held: int) -> _Histogram:
        return _bump(
            self._counts,
            self.tables[held],
            self.seats[held],
            self.words[held],
            -1,
        )


def _replace[T](items: tuple[T, ...], index: int, value: T) -> tuple[T, ...]:
    return (*items[:index], value, *items[index + 1 :])


def _bump(
    counts: _Histogram,
    table: int,
    seat: int,
    word: int,
    delta: int,
) -> _Histogram:
    slots = counts[table]
    row = slots[seat]
    next_row = _replace(row, word, row[word] + delta)
    return _replace(counts, table, _replace(slots, seat, next_row))
