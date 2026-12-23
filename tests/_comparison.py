"""Account for checks that use a separate tool on the CI builder or runner."""

import json
import os
import sys


def record_comparison(tool: str) -> None:
    """Associate the active pytest case with its external reference."""
    node = os.environ["PYTEST_CURRENT_TEST"].rsplit(" ", 1)[0]
    print(
        "\nQVRTEST " + json.dumps(["comparison", node, tool]),
        file=sys.__stdout__,
        flush=True,
    )
