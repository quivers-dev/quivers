"""AST nodes of semiring instances and of a deduction's semiring parameter.

A ``semiring`` declaration names an instance of a semiring theory realized
by a shipped algebra on a kernel carrier. A deduction header's bracket
``[S = I]`` runs the deduction in the instance ``I``, and ``[S : T]``
makes it generic over the instances of the theory ``T``.
`quivers.dsl.semirings` checks both.
"""

from typing import Literal

import didactic.api as dx

from quivers._values import SettledModel
from quivers.dsl.ast_nodes._shared import Statement
from quivers.dsl.ast_nodes.theories import ViewAssumptionDecl


class DeductionSemiring(SettledModel):
    """The semiring parameter of a deduction header.

    Exactly one of ``instance`` and ``theory`` is given.

    Parameters
    ----------
    name : str
        The parameter's name, a label of the deduction.
    instance : str or None
        The instance the deduction runs in, for ``[S = I]``.
    theory : str or None
        The theory whose instances the deduction ranges over, for
        ``[S : T]``.
    line, col : int
        The source position of the bracket.
    """

    name: str
    instance: str | None = None
    theory: str | None = None
    line: int = 0
    col: int = 0

    @dx.model_validator()
    def _validate_record(self) -> None:
        """Require exactly one of an instance and a theory.

        Raises
        ------
        ValueError
            If both or neither are given.
        """
        if (self.instance is None) == (self.theory is None):
            raise ValueError("a semiring parameter names an instance or a theory")


class SemiringDecl(Statement):
    """``semiring I : T = algebra A on C`` with its assumed laws.

    Parameters
    ----------
    name : str
        The instance's name.
    theory : str
        The semiring theory it is an instance of.
    algebra : str
        The shipped algebra realizing it, by the name of its law claims
        (``LogProb``, ``MaxPlus``, ``Boolean``, ``Counting``, ...).
    carrier : str
        The kernel type holding its elements (``LogWeight``, ``Real``,
        ``Bool``, ``Int``).
    assumptions : tuple of ViewAssumptionDecl
        The laws of ``T`` recorded as assumed.
    docs : tuple of str
        Its doc comment lines.
    line, col : int
        The source position.
    """

    name: str
    theory: str
    algebra: str
    carrier: str
    assumptions: tuple[ViewAssumptionDecl, ...] = ()
    docs: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["semiring_decl"] = "semiring_decl"


SEMIRING_STATEMENT_TYPES = (SemiringDecl,)
"""The semiring declarations, which elaborate at check time."""


__all__ = ["DeductionSemiring", "SEMIRING_STATEMENT_TYPES", "SemiringDecl"]
