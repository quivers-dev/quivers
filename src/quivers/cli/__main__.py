"""Run the ``qvr`` command line as ``python -m quivers.cli``.

`quivers.packages.ci` runs the package commands this way, so the commands a
CI check runs use the same Quivers installation as the check itself.
"""

from __future__ import annotations

from quivers.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
