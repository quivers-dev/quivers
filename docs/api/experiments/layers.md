# Layers snapshots

Install `quivers[layers]` to read the records of a Layers repository with Lairs.
`LayersSnapshot.from_repository` accepts a full commit ID. With no revision, it
reads and verifies the repository's Lairs dataset pin.

```python
from pathlib import Path

from quivers.experiments.layers import LayersSnapshot

snapshot = LayersSnapshot.from_repository(Path("corpus"))
portable = snapshot.to_bytes()
Path("corpus.layers.json").write_bytes(portable)
print(snapshot.digest)
```

Record `snapshot.digest` with the experiment inputs. To open the same snapshot
on another machine, pass those bytes and the recorded digest to
`LayersSnapshot.from_bytes`. The installed Lairs lexicon tree must match the
snapshot's tree hash. The `records` mapping gives the validated Lairs models by
AT-URI. The portable bytes retain the original record values.

::: quivers.experiments.layers.LayersSnapshot

::: quivers.experiments.layers.LayersSnapshotError
