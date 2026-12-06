"""Keep released composition, ordinary calls, and member names intact."""

from quivers.cli.migrations._features import Feature, IdentityProbe


FEATURE = Feature(
    name="finite_arrow_operations",
    probes=(
        IdentityProbe(
            name="declared-arrow-operations",
            source=b"define tensor = f @ g\ndefine reversed = (f @ g).dagger\n"
            b"define closed = (f @ g).trace(A)\ndefine pair = fan(f, g)\n",
        ),
        IdentityProbe(
            name="released-local-composition-and-arithmetic",
            source=b"""program pair(f : Mor[A, B], g : Mor[B, C]) : A -> C
    let forward = f >> g
    let backward = g << f
    let sum = 2.0 + 3.0 * 4.0
    return (forward, backward, sum)
""",
        ),
        IdentityProbe(
            name="user-fan-and-record-dagger",
            source=b"""define fan(x : Real) : Real !{} =
    return x

define field(x : Real) : Real !{} =
    let packet = {dagger = x}
    let value = fan(packet.dagger)
    return value
""",
        ),
        IdentityProbe(
            name="qualified-trace-call",
            source=b"""import example.stats as Stats

define value(x : Real) : Real !{} =
    let result = Stats.trace(x)
    return result
""",
        ),
    ),
)

__all__: list[str] = []
