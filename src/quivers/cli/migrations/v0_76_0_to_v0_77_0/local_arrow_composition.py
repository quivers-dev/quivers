"""Preserve the released comparison and declaration composition forms.

The two existing composition tokens are newly accepted inside value
expressions. Declaration composition uses its existing grammar rule, and
the precedence ordering among the released value operators is unchanged.
The new operators introduce no reserved words or source edits.
"""

from quivers.cli.migrations._features import Feature, IdentityProbe


FEATURE = Feature(
    name="local_arrow_composition",
    probes=(
        IdentityProbe(
            name="declared-arrows-and-transformation",
            source=b"define forward = f >> g\ndefine reverse = g << f\n"
            b"define natural = alpha >>> beta\n",
        ),
        IdentityProbe(
            name="value-comparisons-and-arithmetic",
            source=b"""define ordered(x : Real, y : Real, z : Real) : Bool !{} =
    let less = x + y * z < y
    return less && z > x
""",
        ),
        IdentityProbe(
            name="comparison-after-variant-value",
            source=b"""define same(x : Int) : Bool !{} =
    return (<n = x>) == (<n = 1>)
""",
        ),
    ),
)

__all__: list[str] = []
