"""Programs draw from laws of terms without a rewrite.

A law of terms, a decoder's for instance, bound by ``let`` and sampled
compiled at v0.98.0, and drawing from it failed. A term given for the site was
scored on the reference backend, and the target gives it the same density. The
target draws it too, and also accepts the call that returns the law as the
source of a draw or of a marginalized latent. No released spelling changes.

A latent marginalized over such a law was not summed at v0.98.0: the program
failed unless the term was given, and then gave the joint density at that term.
The target sums over the law's support and refuses a term given for the latent.

The target refuses, where the step is written, a draw or an observation of
such a law over a plate, and a ``Mixture``, ``Restrict`` or ``Truncated`` of
one. v0.98.0 compiled each and failed both to draw it and to score a given
value, so no program that ran is refused. The hop leaves such a step as it is
written, since the source does not say what its author meant by it, and the
check of the migrated file reports the compiler's refusal at the step.
"""

from quivers.cli.migrations._features import Feature, IdentityProbe

__all__: list[str] = []

_DECODER = b"""syntax Tiny
    sorts
        Term : object [dim=2]
    constructors
        Red : Term
        Blue : Term

decoder D : Tiny [depth=1, max_candidates=2]
    body |-> recursive

object Trial : FinSet 1
object Block : FinSet 3

export program drawn(code : Real[Fin 2]) : Trial -> Tiny.Term
    let law <- D.law(code)
"""


def _drawing(step: bytes) -> bytes:
    """A released program that binds a decoder's law and draws a term.

    Parameters
    ----------
    step : bytes
        The step that binds ``term``.

    Returns
    -------
    bytes
        The file.
    """
    return _DECODER + b"    " + step + b"\n    return term\n"


FEATURE = Feature(
    name="structured_law_draws",
    probes=(
        IdentityProbe(name="bound", source=_drawing(b"let term <- sample law")),
        IdentityProbe(
            name="over-a-plate", source=_drawing(b"let term : Block <- sample law")
        ),
        IdentityProbe(
            name="mixture",
            source=_drawing(
                b"let term <- sample Mixture(weights=[0.5, 0.5], components=[law, law])"
            ),
        ),
    ),
)
