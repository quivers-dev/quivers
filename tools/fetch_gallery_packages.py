"""Fetch the packages used by the executable gallery examples.

::

    fetch_gallery_packages.py                fetch what every example needs
    fetch_gallery_packages.py --groups       print the examples as JSON, those
                                             with the same dependencies together
    fetch_gallery_packages.py EXAMPLE...     fetch what the named examples need
"""

import argparse
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import tomllib

SOURCE = Path(__file__).resolve().parents[1] / "docs" / "examples" / "source"


def groups(source: Path = SOURCE) -> list[list[str]]:
    """The examples that need packages, grouped by what they depend on.

    Parameters
    ----------
    source : Path
        The directory of the examples, each with a manifest of its own.

    Returns
    -------
    list[list[str]]
        The names of the examples. Those of one group declare the same
        dependencies, so the packages of a group are read once.
    """
    found: dict[str, list[str]] = {}
    for manifest in sorted(source.glob("*/qvr.toml")):
        dependencies = tomllib.loads(manifest.read_text()).get("dependencies")
        if dependencies:
            key = json.dumps(dependencies, sort_keys=True)
            found.setdefault(key, []).append(manifest.parent.name)
    return list(found.values())


def fetch(example: Path) -> None:
    """Resolve and cache the dependencies of one gallery example.

    Parameters
    ----------
    example : Path
        The directory of the example.

    Raises
    ------
    subprocess.CalledProcessError
        If the dependencies do not resolve or cannot be fetched.
    """
    subprocess.run(["qvr", "lock"], cwd=example, check=True)
    subprocess.run(["qvr", "fetch"], cwd=example, check=True)


def main(arguments: Sequence[str] | None = None) -> None:
    """Fetch the packages of the named examples, or print the groups.

    Parameters
    ----------
    arguments : Sequence[str] or None
        The command line, or ``None`` for that of the process.
    """
    parser = argparse.ArgumentParser(description=(__doc__ or "").partition("\n")[0])
    parser.add_argument("examples", nargs="*", metavar="EXAMPLE")
    parser.add_argument("--groups", action="store_true")
    given = parser.parse_args(arguments)
    grouped = groups()
    if given.groups:
        print(json.dumps(grouped))
        return
    known = [name for group in grouped for name in group]
    if unknown := set(given.examples) - set(known):
        parser.error(f"no example with dependencies is named {sorted(unknown)}")
    with ThreadPoolExecutor(max_workers=3) as workers:
        list(workers.map(fetch, (SOURCE / n for n in given.examples or known)))


if __name__ == "__main__":
    main()
