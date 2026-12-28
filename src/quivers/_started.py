"""When this process began to import `quivers`.

`quivers` imports this module before any other of its own, so a file of the
package that has not changed since holds the code this process runs.
"""

import time

STARTED_NS = time.time_ns()
"""The time in nanoseconds since the epoch."""

__all__ = ["STARTED_NS"]
