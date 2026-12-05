"""Keep released constructor declarations and deductions byte for byte."""

from quivers.cli.migrations._features import Feature, IdentityProbe, Keyword


FEATURE = Feature(
    name="deduction_item_constructors",
    probes=(
        IdentityProbe(
            name="item-family-and-deduction",
            source=b"""family Item : Type
    constructor Label : Item

deduction signature P
    atoms source, target
    rule emits : source |- target
""",
        ),
    ),
    keywords=(Keyword(word="Item", policy="contextual"),),
)

__all__: list[str] = []
