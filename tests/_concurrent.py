"""Exercise shared interpreter state across overlapping calls in a Web Worker."""

import asyncio
from collections.abc import Callable


def suspend(seconds: float = 0) -> None:
    """Let another Python call enter this interpreter through JSPI."""
    from pyjs import run_sync

    run_sync(asyncio.sleep(seconds))


def overlapping[T](function: Callable[[int], T], workers: int, calls: int) -> list[T]:
    """Launch the same number of competing clients on the browser event loop."""
    from pyjs import run_sync

    async def exercise():
        barrier = asyncio.Barrier(workers)
        results = {}

        async def client(rank):
            await barrier.wait()
            for index in range(rank, calls, workers):
                results[index] = function(index)
                await asyncio.sleep(0)

        await asyncio.wait_for(asyncio.gather(*(client(i) for i in range(workers))), 30)
        return [results[i] for i in range(calls)]

    return run_sync(exercise())
