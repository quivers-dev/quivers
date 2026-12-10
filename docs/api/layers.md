# Layers snapshots

The `quivers.layers` package reads the records of a Layers repository with Lairs into a
portable, content-pinned snapshot. Install `quivers[layers]` to use it.
`LayersSnapshot.from_repository` accepts a full commit ID. With no revision, it
reads and verifies the repository's Lairs dataset pin.

```python
from pathlib import Path

from quivers.layers import LayersSnapshot

snapshot = LayersSnapshot.from_repository(Path("corpus"))
portable = snapshot.to_bytes()
Path("corpus.layers.json").write_bytes(portable)
```

For a [QVR experiment](../reference/qvr/experiments.md#layers-snapshots),
name the file in a `data` clause and run `qvr experiment lock` to record its
digest. To reopen the file from Python, pass its bytes and `snapshot.digest` to
`LayersSnapshot.from_bytes`. The installed Lairs lexicon tree must match the
snapshot's tree hash. The `records` mapping gives the validated Lairs models by
AT-URI. The portable bytes retain the original record values.

Use a [Layers projection](data/schema.md#layers-projections) to prepare
model rows from the same snapshot in Python and in a QVR experiment.

::: quivers.layers.LayersSnapshot

::: quivers.layers.LayersSnapshotError

A file whose name ends in `SNAPSHOT_SUFFIX` holds portable snapshot bytes. Its suffix selects the
experiment reader, and a package's Layers data dependency is read under that suffix.

::: quivers.layers.SNAPSHOT_SUFFIX

## Tokenizations and alignments

Resolve a tokenization with its segmentation AT-URI and tokenization UUID.
The view checks that each token's recorded index matches its position. A coordinate carries the snapshot pin and both identifiers.

```python
from quivers.layers import TokenAlignment

alignment = snapshot.token_alignment(
    "at://did:web:example.org/pub.layers.alignment.alignment/normalization"
)
if isinstance(alignment, TokenAlignment):
    parser_token = alignment.source.coordinate(6)
    for presented in alignment.forward(parser_token):
        print(alignment.target.token(presented).text)
```

`forward` and `backward` return the distinct coordinates in the opposite
tokenization, in link order. An empty tuple means that no link matches the
coordinate. The original links and their metadata are available on the
alignment record. An omitted endpoint returns `None`. An endpoint that names
a record or UUID outside the snapshot returns `UnresolvedLayersReference`.
Pass `segmentation_context` to resolve UUIDs local to a segmentation.

`region_responses` selects by judgment-set AT-URI, judgment index, and a
coordinate in the chosen presentation tokenization. It checks that the
judgment and its region refer to the presented expression or tokenization.
A matching response retains its reading time in milliseconds, including
zero, and an absent measurement remains `None` on the response.
The result keeps matching responses in record order, with an explicit
unresolved value for each matching response whose reference is unavailable.

## QIEC coordinate values

`TokenizationView.qiec_axis()` builds a closed QIEC family of coordinates
whose identity is derived from the snapshot pin, segmentation AT-URI, and
tokenization UUID. The family and its constructors can be registered in a
QIEC module. `coordinate_value` constructs an inhabitant of that family and
`labeled_data` labels a vector on its named tensor axis. Equal token counts
leave the families distinct. The caller registers these declarations and
passes the coordinate values or labeled data when invoking the checked
computation.

::: quivers.layers.TokenSpace

::: quivers.layers.TokenCoordinate

::: quivers.layers.TokenizationView

::: quivers.layers.TokenAlignment

::: quivers.layers.TokenAxis

::: quivers.layers.UnresolvedLayersReference

## Derived annotations

After an experiment finishes, pass its point record and the source snapshot to
`write_derived_layers`. Give each annotation layer or alignment a new AT-URI.
For a layer that uses token positions, include the AT-URI of the segmentation
that defines its tokenization.

```python
from quivers.experiments import write_derived_layers

digest = write_derived_layers(
    Path("tenure.layers-export.json"),
    snapshot,
    runs[0].record,
    {annotation_uri: annotation_json},
    source_records=(segmentation_uri,),
)
```

The export records the source snapshot's digest and the content identifiers of
the referenced records. It also includes the producing run's provenance and
output digest. The `derived.records` object contains the Layers records, keyed
by AT-URI, for import into a Lairs repository.

::: quivers.experiments.layers_export.write_derived_layers
