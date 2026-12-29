"""How long each file of the release comparison takes, and its division.

The comparison runs in several jobs, and a job has a time limit. A handful of
files take as long as thousands of others together, so the files are divided
by the seconds they took in an earlier run, which `seconds.json` keeps for
each side: `before` at the previous release, and `after` at the working one.
The seconds decide where a file is read, never whether it is.

::

    python -m tests.cli.release_values.seconds DIRECTORY...

rewrites them from the artifacts of a run, its `release-records-*` and
`release-values-*` directories. A side that no directory has keeps what was
there, and so does a file that no record names.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import json
from pathlib import Path

import didactic.api as dx

from tests.cli.release_values.records import FileRecord

SECONDS = Path(__file__).with_name("seconds.json")
LONG = 2.0
SIDES = ("before", "after")


class Side(dx.Model):
    """The seconds of the files at one release.

    Parameters
    ----------
    rest
        What any file that is not listed is taken to need: the mean of the
        measured files that take less than `LONG` seconds.
    files
        The seconds of each file that takes at least `LONG`, by path.
    """

    rest: float = 0.0
    files: dict[str, float] = dx.field(default_factory=dict)


class Measured(dx.Model):
    """The seconds of both sides of the comparison.

    Parameters
    ----------
    before
        Those at the previous release.
    after
        Those at the working release.
    """

    before: Side = dx.field(default_factory=Side)
    after: Side = dx.field(default_factory=Side)

    def of(self, unit: Sequence[str]) -> tuple[float, float]:
        """The seconds of some files at each release.

        Parameters
        ----------
        unit : Sequence[str]
            The files' paths.

        Returns
        -------
        tuple[float, float]
            Their seconds before and after.
        """
        sides = (self.before, self.after)
        first, second = (
            sum(side.files.get(path, side.rest) for path in unit) for side in sides
        )
        return first, second


def measured(path: Path = SECONDS) -> Measured:
    """Read the seconds of an earlier run.

    Parameters
    ----------
    path : Path
        The file that keeps them.

    Returns
    -------
    Measured
        The seconds.
    """
    return Measured.model_validate_json(path.read_text())


def divide(
    units: Sequence[tuple[str, ...]], parts: int, seconds: Measured
) -> list[list[tuple[str, ...]]]:
    """Divide files among parts that need about the same time.

    Parameters
    ----------
    units : Sequence[tuple[str, ...]]
        The files, those that have to stay in one part together.
    parts : int
        The number of parts.
    seconds : Measured
        What each file is taken to need.

    Returns
    -------
    list[list[tuple[str, ...]]]
        The units of each part, in their given order. The longest unit goes
        first, each to the part whose longer side it leaves shortest, and
        then to the part with the least time and the fewest units.
    """
    loads = [(0.0, 0.0)] * parts
    held: list[list[int]] = [[] for _ in range(parts)]
    needs = [seconds.of(unit) for unit in units]
    for place in sorted(range(len(units)), key=lambda at: (-max(needs[at]), at)):
        first, second = needs[place]
        added = [(before + first, after + second) for before, after in loads]
        chosen = min(
            range(parts),
            key=lambda part: (max(added[part]), sum(added[part]), len(held[part])),
        )
        loads[chosen] = added[chosen]
        held[chosen].append(place)
    return [[units[place] for place in sorted(part)] for part in held]


def with_records(kept: Side, found: Mapping[str, float]) -> Side:
    """The seconds of one side after a run.

    Parameters
    ----------
    kept : Side
        What an earlier run gave.
    found : Mapping[str, float]
        The seconds of this one, by path.

    Returns
    -------
    Side
        The kept seconds with those of the run in their place.
    """
    if not found:
        return kept
    short = [spent for spent in found.values() if spent < LONG]
    files = {path: spent for path, spent in kept.files.items() if path not in found}
    files |= {path: round(s, 1) for path, s in found.items() if s >= LONG}
    rest = round(sum(short) / len(short), 3) if short else kept.rest
    return Side(rest=rest, files=dict(sorted(files.items())))


def main(arguments: Sequence[str] | None = None) -> None:
    """Rewrite the kept seconds from the records of a run.

    Parameters
    ----------
    arguments : Sequence[str] or None
        The command line, or ``None`` for that of the process.
    """
    parser = argparse.ArgumentParser(description=(__doc__ or "").partition("\n")[0])
    parser.add_argument("directories", nargs="+", type=Path)
    given = parser.parse_args(arguments)
    found: dict[str, dict[str, float]] = {side: {} for side in SIDES}
    for side in SIDES:
        for directory in given.directories:
            for log in sorted(directory.rglob(f"{side}.jsonl")):
                for line in log.read_text().splitlines():
                    record = FileRecord.model_validate_json(line)
                    found[side][record.path] = record.seconds
    kept = measured()
    new = Measured(
        before=with_records(kept.before, found["before"]),
        after=with_records(kept.after, found["after"]),
    )
    SECONDS.write_text(json.dumps(json.loads(new.model_dump_json()), indent=1) + "\n")


if __name__ == "__main__":
    main()
