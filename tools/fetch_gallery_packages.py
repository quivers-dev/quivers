"""Fetch the packages used by the executable gallery examples."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import tomllib

SOURCE = Path(__file__).resolve().parents[1] / "docs" / "examples" / "source"


def fetch(manifest: Path) -> None:
    """Resolve and cache the dependencies of one gallery example.

    Parameters
    ----------
    manifest : Path
        The manifest of the example.
    """
    with manifest.open("rb") as stream:
        config = tomllib.load(stream)
    if config.get("dependencies"):
        subprocess.run(["qvr", "lock"], cwd=manifest.parent, check=True)
        subprocess.run(["qvr", "fetch"], cwd=manifest.parent, check=True)


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=3) as workers:
        list(workers.map(fetch, sorted(SOURCE.glob("*/qvr.toml"))))
