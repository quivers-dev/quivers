"""The equational theory of a signature, decided by three backends.

A signature's ``equations`` block declares oriented rules ``l ~> r`` and
laws ``l = r``. `SignatureTheory` sends each to the backend that decides
it:

- oriented rules to the checked rewrite system of
  `quivers.structural.rewriting`, whose termination and confluence are
  established or recorded as assumed;
- laws that make up a type-directed structure (functions with beta and
  eta, products with surjective pairing, a monad) to normalization by
  evaluation over the typing judgment, `quivers.structural.theories.nbe`;
- every other law to equality saturation with the declared extraction
  cost, `quivers.structural.egraph`.

`SignatureTheory.normalize` applies the backends in that order until the
term no longer changes, each step an equality of the theory, and
`SignatureTheory.equal_modulo` compares normal forms; a theory with
saturation laws compares by saturating both terms together.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from quivers.structural.conservativity import Reflection, reflects_equality
from quivers.structural.egraph import CostModel, Saturation
from quivers.structural.theories.judgments import JudgmentSystem
from quivers.structural.theories.nbe import (
    Normalizer,
    TypeDirectedStructure,
    attach_types,
    recognize,
)
from quivers.structural.rewriting import (
    Equation,
    EquationalTheory,
    RewriteError,
    RewriteSystem,
    Strategy,
    TheoryReport,
    check_theory,
)
from quivers.structural.signature import Signature, Term


class SignatureTheory:
    """The checked equations of a signature with their decision procedures.

    Parameters
    ----------
    signature : Signature
        The signature.
    equations : Sequence of Equation
        Its rules and laws, checked by `make_equation`.
    assume_terminating : bool
        Whether termination of the rules is a recorded assumption.
    strategy : Strategy
        The rewriting strategy.
    cost : CostModel or None
        The extraction cost of the saturation backend; required when some
        law goes to it.
    typing : str or None
        The typing judgment normalization by evaluation reads.

    Raises
    ------
    RewriteError
        If the rules fail their termination or confluence check, a law
        needs the saturation backend and no cost is declared, or a
        type-directed structure has no typing judgment named.
    """

    def __init__(
        self,
        signature: Signature,
        equations: Sequence[Equation],
        *,
        assume_terminating: bool = False,
        strategy: Strategy = Strategy.INNERMOST,
        cost: CostModel | None = None,
        typing: str | None = None,
    ) -> None:
        self.signature = signature
        self.strategy = strategy
        self.typing = typing
        rules = tuple(e for e in equations if e.oriented)
        laws = tuple(e for e in equations if not e.oriented)
        self.report: TheoryReport = check_theory(
            EquationalTheory(
                signature=signature,
                rules=rules,
                laws=laws,
                assume_terminating=assume_terminating,
                strategy=strategy,
            )
        )
        self.rules = RewriteSystem(signature, rules)
        self.structure: TypeDirectedStructure = recognize(laws)
        typed = set(self.structure.laws)
        self.saturated_laws = tuple(law for law in laws if law.name not in typed)
        if not self.structure.empty and typing is None:
            raise RewriteError(
                f"syntax {signature.name!r}: laws {sorted(typed)} are type "
                "directed and need the typing judgment; declare it with "
                "`equations [typing=J]`"
            )
        self.saturation: Saturation | None = None
        if self.saturated_laws:
            if cost is None:
                names = sorted(law.name for law in self.saturated_laws)
                raise RewriteError(
                    f"syntax {signature.name!r}: laws {names} cannot be "
                    "oriented and are decided by equality saturation, which "
                    "extracts by a declared cost; declare it with "
                    "`equations [cost=size]` or `[cost=depth]`"
                )
            self.saturation = Saturation(signature, self.saturated_laws, cost)
        self._normalizer: Normalizer | None = None
        self.reflection: Reflection | None = None
        if any(
            sort.extends is not None and signature.owner(sort.name) == signature.name
            for sort in signature.sorts_t
        ):
            self.reflection = reflects_equality(
                signature, equations, self.report, typed=not self.structure.empty
            )
            if self.reflection.claim is not None:
                self.report = self.report.with_(
                    claims=(*self.report.claims, self.reflection.claim)
                )

    def attach_judgments(self, judgments: Mapping[str, JudgmentSystem]) -> None:
        """Bind the typing judgment of the type-directed structures.

        Parameters
        ----------
        judgments : Mapping of str to JudgmentSystem
            The module's judgments.

        Raises
        ------
        RewriteError
            If the named judgment is not declared.
        """
        if self.structure.empty or self.typing is None:
            return
        system = judgments.get(self.typing)
        if system is None:
            raise RewriteError(
                f"syntax {self.signature.name!r}: typing judgment "
                f"{self.typing!r} is not declared"
            )
        structure = attach_types(self.structure, system, self.typing)
        self._normalizer = Normalizer(self.signature, structure, system, self.typing)

    @property
    def normalizer(self) -> Normalizer | None:
        """The normalizer by evaluation, once the judgment is attached.

        Returns
        -------
        Normalizer or None
            It, or ``None`` when the theory has no type-directed laws.

        Raises
        ------
        RewriteError
            If the theory has type-directed laws and no judgment is bound.
        """
        if self.structure.empty:
            return None
        if self._normalizer is None:
            raise RewriteError(
                f"syntax {self.signature.name!r}: the typing judgment is not "
                "bound; call attach_judgments"
            )
        return self._normalizer

    def normalize(
        self, term: Term, context: Sequence[Term] = (), max_rounds: int = 32
    ) -> Term:
        """A normal form of a term in the theory.

        Parameters
        ----------
        term : Term
            The term.
        context : Sequence of Term
            The types of its free variables, for normalization by
            evaluation.
        max_rounds : int
            The rounds of the three backends allowed.

        Returns
        -------
        Term
            The normal form.

        Raises
        ------
        RewriteError
            If the backends do not reach a common fixed point in time.
        """
        current = term
        for _ in range(max_rounds):
            following = self.rules.normalize(current, self.strategy)
            normalizer = self.normalizer
            if normalizer is not None:
                following = normalizer.normalize(following, context)
            if self.saturation is not None:
                following, _ = self.saturation.normalize(following)
            if following == current:
                return current
            current = following
        raise RewriteError(
            f"syntax {self.signature.name!r}: normalization did not settle in "
            f"{max_rounds} rounds"
        )

    def equal_modulo(
        self, left: Term, right: Term, context: Sequence[Term] = ()
    ) -> bool:
        """Whether two terms are equal in the theory.

        Parameters
        ----------
        left, right : Term
            The terms.
        context : Sequence of Term
            The types of their free variables.

        Returns
        -------
        bool
            Equality of their normal forms; with saturation laws, of their
            classes after saturating both.
        """
        one = self.normalize(left, context)
        two = self.normalize(right, context)
        if one == two:
            return True
        if self.saturation is not None:
            return self.saturation.equal_modulo(one, two)
        return False


__all__ = ["SignatureTheory"]
