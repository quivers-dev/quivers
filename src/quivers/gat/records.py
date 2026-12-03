"""Typed records of what panproto's theory engine computes.

Every value the engine returns about a theory, a morphism, a
composition, a rewrite system, or a model is mirrored here as a
`didactic` model, so it can be compared, hashed, serialized, and shown
without holding a handle to the native object. The records are filled
by [`quivers.gat.engine`][quivers.gat.engine]; nothing in this module
calls panproto.

The records fall into six groups:

- symbols and provenance: `SymbolRef`, `ProvenanceEntry`,
  `AddedEquation`, `Provenance`;
- composition reports and conflicts: `CheckSubject`, `CheckOutcome`,
  `CheckRecord`, `Freshening`, `CompositionReport`,
  `CompositionConflict` and its variants;
- morphisms and their obligations: `MorphismRecord`, `Witness`,
  `Obligation` and its variants, `ViewCheck`;
- rewriting: `CriticalPair`, `RuleViolation`, `RewriteSystemReport`,
  `NormalForm`;
- models: `Value` and its variants, `Carrier`, `TableEntry`,
  `OperationTable`, `FiniteModel`, `EquationViolation`,
  `ModelVerification`, `SigmaExtension`;
- theory change: `TheoryChange`, `TheoryChangeReport`.
"""

from __future__ import annotations

from typing import Literal

import didactic.api as dx

type SymbolKind = Literal["sort", "op", "eq", "directed_eq", "policy"]
"""The kind of a symbol of a theory, as panproto names it."""

SYMBOL_KINDS: tuple[SymbolKind, ...] = ("sort", "op", "eq", "directed_eq", "policy")
"""Every symbol kind, in panproto's declaration order."""

type CompositionMode = Literal["explicit_identity", "amalgamate"]
"""Which symbols a composition identifies: exactly the related ones, or also same-name ones."""

type ClashPolicy = Literal["reject", "freshen"]
"""What a composition does when two distinct classes would share a name."""

type CheckStatus = Literal["passed", "failed", "incomplete"]
"""The verdict of a check: established, refuted, or neither."""

type ChangeClassification = Literal[
    "fully-compatible", "backward-compatible", "breaking"
]
"""How a change of theory affects its dependents."""


# ---------------------------------------------------------------------------
# Symbols and provenance
# ---------------------------------------------------------------------------


class SymbolRef(dx.Model):
    """A symbol of one node of a diagram.

    Parameters
    ----------
    node : str
        The label of the node that declares (or uses) the symbol.
    name : str
        The symbol's name in that node's theory.
    """

    node: str
    name: str

    def __str__(self) -> str:
        """Render as ``node.name``.

        Returns
        -------
        str
            The qualified name.
        """
        return f"{self.node}.{self.name}"


class ProvenanceEntry(dx.Model):
    """Where one source symbol of a composition went.

    Parameters
    ----------
    symbol_kind : SymbolKind
        The kind of the symbol.
    source : SymbolRef
        The symbol in its node.
    image : str
        The name of its image in the composed theory.
    """

    symbol_kind: SymbolKind
    source: SymbolRef
    image: str


class AddedEquation(dx.Model):
    """An equation a composition added for an operation sent to a derived term.

    Parameters
    ----------
    name : str
        The equation's name in the composed theory.
    edge : int
        The edge's position in panproto's canonical edge order.
    op : SymbolRef
        The operation the edge sends to a term.
    """

    name: str
    edge: int
    op: SymbolRef


class Provenance(dx.Model):
    """Where every source symbol of a composition went.

    The entries are total: every sort, operation, equation, directed
    equation, and policy of every node has exactly one entry.

    Parameters
    ----------
    entries : tuple of ProvenanceEntry
        One entry per source symbol, ascending by kind, node, name.
    added_equations : tuple of AddedEquation
        The equations the composition added, ascending by name.
    """

    entries: tuple[ProvenanceEntry, ...] = ()
    added_equations: tuple[AddedEquation, ...] = ()

    def image(self, symbol_kind: SymbolKind, node: str, name: str) -> str | None:
        """The image of one source symbol.

        Parameters
        ----------
        symbol_kind : SymbolKind
            The kind of the symbol.
        node : str
            The label of its node.
        name : str
            Its name in that node.

        Returns
        -------
        str or None
            The name of its image, or ``None`` when the composition has
            no such source symbol.
        """
        for entry in self.entries:
            if (
                entry.symbol_kind == symbol_kind
                and entry.source.node == node
                and entry.source.name == name
            ):
                return entry.image
        return None

    def members(self, symbol_kind: SymbolKind, image: str) -> tuple[SymbolRef, ...]:
        """Every source symbol of one kind whose image is ``image``.

        Parameters
        ----------
        symbol_kind : SymbolKind
            The kind.
        image : str
            The name in the composed theory.

        Returns
        -------
        tuple of SymbolRef
            The sources, ascending.
        """
        return tuple(
            entry.source
            for entry in self.entries
            if entry.symbol_kind == symbol_kind and entry.image == image
        )

    def of_node(self, node: str) -> tuple[ProvenanceEntry, ...]:
        """Every entry whose source lies in one node.

        Parameters
        ----------
        node : str
            The node label.

        Returns
        -------
        tuple of ProvenanceEntry
            The node's entries, in entry order.
        """
        return tuple(entry for entry in self.entries if entry.source.node == node)


# ---------------------------------------------------------------------------
# Composition reports
# ---------------------------------------------------------------------------


class CheckSubject(dx.TaggedUnion, discriminator="kind"):
    """What a composition check is about."""


class DiagramSubject(CheckSubject):
    """The diagram as a whole.

    Parameters
    ----------
    kind : str
        The discriminator; always ``"diagram"``.
    """

    kind: Literal["diagram"] = "diagram"


class NodeSubject(CheckSubject):
    """One node of the diagram.

    Parameters
    ----------
    label : str
        The node's label.
    kind : str
        The discriminator; always ``"node"``.
    """

    label: str
    kind: Literal["node"] = "node"


class EdgeSubject(CheckSubject):
    """One edge of the diagram.

    Parameters
    ----------
    index : int
        The edge's position in the diagram's edge list.
    kind : str
        The discriminator; always ``"edge"``.
    """

    index: int
    kind: Literal["edge"] = "edge"


class CoconeSubject(CheckSubject):
    """One leg of an alternative cocone.

    Parameters
    ----------
    index : int
        The leg's position.
    kind : str
        The discriminator; always ``"cocone"``.
    """

    index: int
    kind: Literal["cocone"] = "cocone"


class CheckOutcome(dx.TaggedUnion, discriminator="kind"):
    """The outcome of one composition check."""


class Passed(CheckOutcome):
    """The check passed.

    Parameters
    ----------
    kind : str
        The discriminator; always ``"passed"``.
    """

    kind: Literal["passed"] = "passed"


class PassedByEquation(CheckOutcome):
    """The check passed because an equation the composition added makes it hold.

    Parameters
    ----------
    equation : str
        That equation's name.
    kind : str
        The discriminator; always ``"passed_by_equation"``.
    """

    equation: str
    kind: Literal["passed_by_equation"] = "passed_by_equation"


class Failed(CheckOutcome):
    """The check failed.

    Parameters
    ----------
    detail : str
        Why.
    kind : str
        The discriminator; always ``"failed"``.
    """

    detail: str
    kind: Literal["failed"] = "failed"


class Inapplicable(CheckOutcome):
    """The check did not apply.

    Parameters
    ----------
    reason : str
        ``"open_theory"`` when some node uses undeclared sorts, or
        ``"no_equations"``.
    missing_sorts : tuple of str
        The undeclared sort names, for ``"open_theory"``.
    kind : str
        The discriminator; always ``"inapplicable"``.
    """

    reason: Literal["open_theory", "no_equations"]
    missing_sorts: tuple[str, ...] = ()
    kind: Literal["inapplicable"] = "inapplicable"


class Incomplete(CheckOutcome):
    """The check did not complete.

    Parameters
    ----------
    reason : str
        ``"rewrite_budget_exhausted"`` or
        ``"no_terminating_rewrite_system"``.
    equation : str or None
        The equation being decided when the budget ran out.
    steps : int or None
        The budget spent.
    kind : str
        The discriminator; always ``"incomplete"``.
    """

    reason: Literal["rewrite_budget_exhausted", "no_terminating_rewrite_system"]
    equation: str | None = None
    steps: int | None = None
    kind: Literal["incomplete"] = "incomplete"


class CheckRecord(dx.Model):
    """One check a composition ran, and its outcome.

    Parameters
    ----------
    check : str
        The check, as panproto names it (``"leg_is_morphism"``,
        ``"cocone_commutes"``, ``"name_clash_free"``, ...).
    subject : CheckSubject
        What it was about.
    outcome : CheckOutcome
        Its outcome.
    """

    check: str
    subject: CheckSubject
    outcome: CheckOutcome


class Freshening(dx.Model):
    """One renaming the ``freshen`` clash policy made.

    Parameters
    ----------
    symbol_kind : SymbolKind
        The kind of the renamed class.
    members : tuple of SymbolRef
        The class's members, ascending.
    candidate : str
        The name the naming rule chose before the clash.
    result : str
        The name the class got.
    """

    symbol_kind: SymbolKind
    members: tuple[SymbolRef, ...]
    candidate: str
    result: str


class CompositionReport(dx.Model):
    """Every check a composition ran, and the verdict they add up to.

    Parameters
    ----------
    mode : CompositionMode
        The mode the composition ran in.
    status : CheckStatus
        The conjunction of every record's verdict.
    name_clash_free : bool
        Whether no two nodes share a same-kind name that the diagram's
        morphisms do not relate.
    checks : tuple of CheckRecord
        The records, sorted by check then subject.
    freshened : tuple of Freshening
        Every renaming the ``freshen`` policy made.
    """

    mode: CompositionMode
    status: CheckStatus
    name_clash_free: bool
    checks: tuple[CheckRecord, ...] = ()
    freshened: tuple[Freshening, ...] = ()

    def records(self, check: str) -> tuple[CheckRecord, ...]:
        """The records of one check.

        Parameters
        ----------
        check : str
            The check's name.

        Returns
        -------
        tuple of CheckRecord
            Its records, in subject order.
        """
        return tuple(record for record in self.checks if record.check == check)


# ---------------------------------------------------------------------------
# Composition conflicts
# ---------------------------------------------------------------------------


class SignatureDefect(dx.Model):
    """A defect of a theory's signature, as panproto's typechecker reports it.

    Parameters
    ----------
    defect : str
        The defect's kind (``"undeclared_sort"``, ``"sort_arity"``,
        ``"param_ill_typed"``, ...).
    site : str
        Where it sits, rendered (``"op_input id 0"``, ``"op_output f"``,
        ``"sort_param Hom 1"``).
    sort : str or None
        The sort the defect is about, when it names one.
    payload : str
        The defect's remaining fields, as canonical JSON.
    """

    defect: str
    site: str
    sort: str | None = None
    payload: str = "{}"


class CompositionConflict(dx.TaggedUnion, discriminator="kind"):
    """Why a composition was refused.

    One variant per refusal of panproto's ``compose``. Conflicts between
    symbols carry both sources, so a caller can show where each came from.
    """


class DuplicateNodeLabel(CompositionConflict):
    """Two nodes share a label.

    Parameters
    ----------
    label : str
        The label.
    kind : str
        The discriminator.
    """

    label: str
    kind: Literal["duplicate_node_label"] = "duplicate_node_label"


class InvalidNodeLabel(CompositionConflict):
    """A label is empty or contains ``.`` or ``#``.

    Parameters
    ----------
    label : str
        The label.
    kind : str
        The discriminator.
    """

    label: str
    kind: Literal["invalid_node_label"] = "invalid_node_label"


class UnknownNodeLabel(CompositionConflict):
    """An edge names a node the diagram does not have.

    Parameters
    ----------
    label : str
        The label.
    kind : str
        The discriminator.
    """

    label: str
    kind: Literal["unknown_node_label"] = "unknown_node_label"


class InvalidNode(CompositionConflict):
    """A node's signature is ill formed beyond using undeclared sorts.

    Parameters
    ----------
    label : str
        The node.
    defects : tuple of SignatureDefect
        Its defects.
    kind : str
        The discriminator.
    """

    label: str
    defects: tuple[SignatureDefect, ...]
    kind: Literal["invalid_node"] = "invalid_node"


class InvalidLeg(CompositionConflict):
    """An edge's morphism is not a morphism between its endpoints.

    Parameters
    ----------
    edge : int
        The edge's position.
    detail : str
        The morphism check's error.
    kind : str
        The discriminator.
    """

    edge: int
    detail: str
    kind: Literal["invalid_leg"] = "invalid_leg"


class SortSignatureMismatch(CompositionConflict):
    """Two sorts the diagram identifies disagree on their signatures.

    Parameters
    ----------
    first : SymbolRef
        One member.
    second : SymbolRef
        Another member.
    mismatch : str
        How they disagree: ``"arity"``, ``"param_sort"``, ``"kind"``,
        or ``"closure"``.
    detail : str
        The mismatch's fields, as canonical JSON.
    kind : str
        The discriminator.
    """

    first: SymbolRef
    second: SymbolRef
    mismatch: str
    detail: str = "{}"
    kind: Literal["sort_signature_mismatch"] = "sort_signature_mismatch"


class OpSignatureMismatch(CompositionConflict):
    """Two operations the diagram identifies disagree on their signatures.

    Parameters
    ----------
    first : SymbolRef
        One member.
    second : SymbolRef
        Another member.
    kind : str
        The discriminator.
    """

    first: SymbolRef
    second: SymbolRef
    kind: Literal["op_signature_mismatch"] = "op_signature_mismatch"


class QuotientNotRepresentable(CompositionConflict):
    """An identification needs a sort equation, which a theory cannot state.

    Parameters
    ----------
    first : SymbolRef
        One member.
    second : SymbolRef
        Another member.
    reason : str
        What would be needed.
    kind : str
        The discriminator.
    """

    first: SymbolRef
    second: SymbolRef
    reason: str
    kind: Literal["quotient_not_representable"] = "quotient_not_representable"


class NameConflict(CompositionConflict):
    """Under amalgamation, two same-name symbols are incompatible.

    Parameters
    ----------
    symbol_kind : SymbolKind
        Their kind.
    name : str
        Their name.
    first : SymbolRef
        One of them.
    second : SymbolRef
        The other.
    kind : str
        The discriminator.
    """

    symbol_kind: SymbolKind
    name: str
    first: SymbolRef
    second: SymbolRef
    kind: Literal["name_conflict"] = "name_conflict"


class NameClash(CompositionConflict):
    """Distinct classes would get the same name.

    Parameters
    ----------
    symbol_kind : SymbolKind
        Their kind.
    name : str
        The name.
    classes : tuple of tuple of SymbolRef
        The clashing classes, each ascending.
    kind : str
        The discriminator.
    """

    symbol_kind: SymbolKind
    name: str
    classes: tuple[tuple[SymbolRef, ...], ...]
    kind: Literal["name_clash"] = "name_clash"


class IllTypedTransport(CompositionConflict):
    """A translated equation does not typecheck in the composed theory.

    Parameters
    ----------
    source : SymbolRef
        The source equation, or the operation an added equation identifies.
    detail : str
        The typechecker's error.
    kind : str
        The discriminator.
    """

    source: SymbolRef
    detail: str
    kind: Literal["ill_typed_transport"] = "ill_typed_transport"


class IllTypedResult(CompositionConflict):
    """The composed theory is ill typed.

    Parameters
    ----------
    defects : tuple of SignatureDefect
        Its signature defects; empty when a check beyond the signature failed.
    kind : str
        The discriminator.
    """

    defects: tuple[SignatureDefect, ...] = ()
    kind: Literal["ill_typed_result"] = "ill_typed_result"


class NotACocone(CompositionConflict):
    """An alternative cocone sends the members of one class to different images.

    Parameters
    ----------
    members : tuple of SymbolRef
        The class, ascending; empty when the legs do not match the diagram.
    kind : str
        The discriminator.
    """

    members: tuple[SymbolRef, ...] = ()
    kind: Literal["not_a_cocone"] = "not_a_cocone"


# ---------------------------------------------------------------------------
# Morphisms and obligations
# ---------------------------------------------------------------------------


class MorphismRecord(dx.Model):
    """A theory morphism: sorts to sorts, operations to operations or terms.

    Parameters
    ----------
    name : str
        The morphism's name.
    domain : str
        The domain theory's name.
    codomain : str
        The codomain theory's name.
    sort_map : dict of str to str
        Domain sort to codomain sort.
    op_renames : dict of str to str
        Domain operation to the codomain operation it is renamed to.
    derived_terms : dict of str to str
        Domain operation to the codomain term it is sent to, in the
        theory-DSL term syntax; its free variables are the domain
        operation's parameter names.
    """

    name: str
    domain: str
    codomain: str
    sort_map: dict[str, str] = {}
    op_renames: dict[str, str] = {}
    derived_terms: dict[str, str] = {}


class NodeInclusion(dx.Model):
    """The inclusion of one diagram node into a composition.

    Parameters
    ----------
    label : str
        The node's label.
    morphism : MorphismRecord
        Its inclusion into the composed theory.
    """

    label: str
    morphism: MorphismRecord


class DiagramEdge(dx.Model):
    """One edge of a theory diagram.

    Parameters
    ----------
    source : str
        The label of the morphism's domain node.
    target : str
        The label of the morphism's codomain node.
    morphism : MorphismRecord
        The morphism.
    """

    source: str
    target: str
    morphism: MorphismRecord


type WitnessKind = Literal[
    "reflexivity", "axiom", "symmetry", "transitivity", "congruence", "runtime_checked"
]
"""How an equality witness justifies its equation."""


class Witness(dx.Model):
    """A witness that two terms are equal in a theory.

    Parameters
    ----------
    lhs : str
        The left-hand side.
    rhs : str
        The right-hand side.
    witness_kind : WitnessKind
        How the equality is justified.
    axiom : str or None
        The axiom used, for ``"axiom"``.
    op : str or None
        The operation applied, for ``"congruence"``.
    description : str or None
        What was checked, for ``"runtime_checked"``.
    premises : tuple of Witness
        The witnesses this one is built from.
    """

    lhs: str
    rhs: str
    witness_kind: WitnessKind
    axiom: str | None = None
    op: str | None = None
    description: str | None = None
    premises: tuple[Witness, ...] = ()

    @property
    def is_certified(self) -> bool:
        """Whether no step of the witness is a trusted runtime check.

        Returns
        -------
        bool
            ``True`` when the witness is a derivation from axioms alone.
        """
        return self.witness_kind != "runtime_checked" and all(
            premise.is_certified for premise in self.premises
        )


class Obligation(dx.TaggedUnion, discriminator="kind"):
    """The status of one domain equation under a view.

    Every equation of a view's domain is a proof obligation in its
    codomain: the image of the equation must hold there.
    """


class Discharged(Obligation):
    """The image holds, by a derivation from the codomain's axioms.

    Parameters
    ----------
    equation : str
        The domain equation's name.
    lhs : str
        Its left-hand side.
    rhs : str
        Its right-hand side.
    image_lhs : str
        The image of the left-hand side.
    image_rhs : str
        The image of the right-hand side.
    witness : Witness
        The derivation.
    kind : str
        The discriminator.
    """

    equation: str
    lhs: str
    rhs: str
    image_lhs: str
    image_rhs: str
    witness: Witness
    kind: Literal["discharged"] = "discharged"


class Derivable(Obligation):
    """The image holds by congruence closure, which panproto trusts but does not certify.

    Parameters
    ----------
    equation : str
        The domain equation's name.
    lhs : str
        Its left-hand side.
    rhs : str
        Its right-hand side.
    image_lhs : str
        The image of the left-hand side.
    image_rhs : str
        The image of the right-hand side.
    witness : Witness
        The witness, which has a runtime-checked step.
    kind : str
        The discriminator.
    """

    equation: str
    lhs: str
    rhs: str
    image_lhs: str
    image_rhs: str
    witness: Witness
    kind: Literal["derivable"] = "derivable"


class Assumed(Obligation):
    """The checker could not decide the image, so it holds only by assumption.

    Parameters
    ----------
    equation : str
        The domain equation's name.
    lhs : str
        Its left-hand side.
    rhs : str
        Its right-hand side.
    image_lhs : str
        The image of the left-hand side.
    image_rhs : str
        The image of the right-hand side.
    reason : str
        Why the check was inconclusive.
    kind : str
        The discriminator.
    """

    equation: str
    lhs: str
    rhs: str
    image_lhs: str
    image_rhs: str
    reason: str
    kind: Literal["assumed"] = "assumed"


class Refused(Obligation):
    """The image does not hold: the view breaks the equation.

    Parameters
    ----------
    equation : str
        The domain equation's name.
    lhs : str
        Its left-hand side.
    rhs : str
        Its right-hand side.
    image_lhs : str
        The image of the left-hand side.
    image_rhs : str
        The image of the right-hand side.
    reason : str
        The checker's refusal.
    kind : str
        The discriminator.
    """

    equation: str
    lhs: str
    rhs: str
    image_lhs: str
    image_rhs: str
    reason: str
    kind: Literal["refused"] = "refused"


class ViewCheck(dx.Model):
    """A view whose signature is a theory morphism, with one obligation per equation.

    Parameters
    ----------
    morphism : MorphismRecord
        The view.
    obligations : tuple of Obligation
        One per domain equation, in declaration order.
    """

    morphism: MorphismRecord
    obligations: tuple[Obligation, ...] = ()

    @property
    def status(self) -> CheckStatus:
        """The verdict the obligations add up to.

        Returns
        -------
        CheckStatus
            ``"failed"`` when some obligation is refused, ``"incomplete"``
            when none is refused and some is assumed, ``"passed"``
            otherwise.
        """
        if any(isinstance(o, Refused) for o in self.obligations):
            return "failed"
        if any(isinstance(o, Assumed) for o in self.obligations):
            return "incomplete"
        return "passed"

    def refused(self) -> tuple[Refused, ...]:
        """The obligations the view breaks.

        Returns
        -------
        tuple of Refused
            In declaration order.
        """
        return tuple(o for o in self.obligations if isinstance(o, Refused))

    def assumed(self) -> tuple[Assumed, ...]:
        """The obligations held only by assumption.

        Returns
        -------
        tuple of Assumed
            In declaration order.
        """
        return tuple(o for o in self.obligations if isinstance(o, Assumed))


class ComposedTheory(dx.Model):
    """A colimit of a theory diagram, with its cocone, provenance, and report.

    Parameters
    ----------
    name : str
        The composed theory's name.
    theory_json : str
        The composed theory in panproto's serialized theory shape.
    inclusions : tuple of NodeInclusion
        One inclusion per diagram node, in node order.
    provenance : Provenance
        Where every source symbol went.
    report : CompositionReport
        Every check the composition ran.
    sort_names : tuple of str
        The composed theory's sorts, ascending.
    op_names : tuple of str
        Its operations, ascending.
    equation_names : tuple of str
        Its equations, ascending.
    """

    name: str
    theory_json: str
    inclusions: tuple[NodeInclusion, ...]
    provenance: Provenance
    report: CompositionReport
    sort_names: tuple[str, ...] = ()
    op_names: tuple[str, ...] = ()
    equation_names: tuple[str, ...] = ()

    def inclusion(self, label: str) -> MorphismRecord:
        """The inclusion of one node.

        Parameters
        ----------
        label : str
            The node's label.

        Returns
        -------
        MorphismRecord
            The node's inclusion into the composed theory.

        Raises
        ------
        KeyError
            If the composition has no node with that label.
        """
        for inclusion in self.inclusions:
            if inclusion.label == label:
                return inclusion.morphism
        raise KeyError(f"composition {self.name!r} has no node labeled {label!r}")


# ---------------------------------------------------------------------------
# Rewriting
# ---------------------------------------------------------------------------


class CriticalPair(dx.Model):
    """A critical pair between two directed equations.

    Parameters
    ----------
    rule_a : str
        The outer rule.
    rule_b : str
        The inner rule.
    left : str
        The left reduct.
    right : str
        The right reduct.
    joins : bool
        Whether the reducts normalize to the same term within the budget.
    """

    rule_a: str
    rule_b: str
    left: str
    right: str
    joins: bool


class RuleViolation(dx.Model):
    """A directed equation the lexicographic path ordering does not decrease.

    Parameters
    ----------
    rule : str
        The rule.
    reason : str
        Why the comparison failed.
    """

    rule: str
    reason: str


class RewriteSystemReport(dx.Model):
    """Local confluence and LPO termination of a theory's directed equations.

    Parameters
    ----------
    critical_pairs : tuple of CriticalPair
        Every critical pair found.
    termination_violations : tuple of RuleViolation
        Every rule that fails the ordering.
    warnings : tuple of str
        One description per non-joining pair and per violation.
    """

    critical_pairs: tuple[CriticalPair, ...] = ()
    termination_violations: tuple[RuleViolation, ...] = ()
    warnings: tuple[str, ...] = ()

    @property
    def is_locally_confluent(self) -> bool:
        """Whether every critical pair joins.

        Returns
        -------
        bool
            ``True`` when no pair is non-joining.
        """
        return all(pair.joins for pair in self.critical_pairs)

    @property
    def is_lpo_terminating(self) -> bool:
        """Whether every rule decreases in the ordering.

        Returns
        -------
        bool
            ``True`` when there is no violation.
        """
        return not self.termination_violations

    @property
    def is_sound(self) -> bool:
        """Whether the system is locally confluent and terminating.

        Returns
        -------
        bool
            Both checks hold.
        """
        return self.is_locally_confluent and self.is_lpo_terminating


class NormalForm(dx.Model):
    """The result of rewriting a term by a theory's directed equations.

    Parameters
    ----------
    term : str
        The term reached.
    exhausted : bool
        Whether the step budget ran out first, so that ``term`` need not
        be normal.
    """

    term: str
    exhausted: bool


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


class Value(dx.TaggedUnion, discriminator="kind"):
    """An element of a carrier of a set-theoretic model."""


class IntValue(Value):
    """An integer.

    Parameters
    ----------
    value : int
        The integer.
    kind : str
        The discriminator.
    """

    value: int
    kind: Literal["int"] = "int"


class StrValue(Value):
    """A string.

    Parameters
    ----------
    value : str
        The string.
    kind : str
        The discriminator.
    """

    value: str
    kind: Literal["str"] = "str"


class BoolValue(Value):
    """A boolean.

    Parameters
    ----------
    value : bool
        The boolean.
    kind : str
        The discriminator.
    """

    value: bool
    kind: Literal["bool"] = "bool"


class NullValue(Value):
    """The absent value.

    Parameters
    ----------
    kind : str
        The discriminator.
    """

    kind: Literal["null"] = "null"


class ListValue(Value):
    """A list of values.

    Parameters
    ----------
    items : tuple of Value
        The items.
    kind : str
        The discriminator.
    """

    items: tuple[Value, ...] = ()
    kind: Literal["list"] = "list"


class MapEntry(dx.Model):
    """One entry of a map value.

    Parameters
    ----------
    key : str
        The key.
    value : Value
        The value.
    """

    key: str
    value: Value


class MapValue(Value):
    """A map from strings to values.

    Parameters
    ----------
    entries : tuple of MapEntry
        The entries, ascending by key.
    kind : str
        The discriminator.
    """

    entries: tuple[MapEntry, ...] = ()
    kind: Literal["map"] = "map"


class ConstructorValue(Value):
    """A constructor-tagged value.

    Parameters
    ----------
    tag : str
        The constructor's name.
    args : tuple of Value
        Its arguments.
    kind : str
        The discriminator.
    """

    tag: str
    args: tuple[Value, ...] = ()
    kind: Literal["constructor"] = "constructor"


class Carrier(dx.Model):
    """The carrier set of one sort.

    Parameters
    ----------
    sort : str
        The sort.
    elements : tuple of Value
        Its elements.
    """

    sort: str
    elements: tuple[Value, ...] = ()


class TableEntry(dx.Model):
    """One row of an operation's table.

    Parameters
    ----------
    args : tuple of Value
        The arguments.
    result : Value
        The operation's value on them.
    """

    args: tuple[Value, ...]
    result: Value


class OperationTable(dx.Model):
    """The finite table of one operation.

    Parameters
    ----------
    op : str
        The operation.
    entries : tuple of TableEntry
        One row per tuple of arguments from the input carriers.
    """

    op: str
    entries: tuple[TableEntry, ...] = ()


class FiniteModel(dx.Model):
    """A finite set-theoretic model of a theory, given by carriers and tables.

    Parameters
    ----------
    theory : str
        The name of the theory it interprets.
    carriers : tuple of Carrier
        One carrier per sort.
    tables : tuple of OperationTable
        One table per operation.
    """

    theory: str
    carriers: tuple[Carrier, ...] = ()
    tables: tuple[OperationTable, ...] = ()

    def carrier(self, sort: str) -> tuple[Value, ...]:
        """The carrier of one sort.

        Parameters
        ----------
        sort : str
            The sort.

        Returns
        -------
        tuple of Value
            Its elements.

        Raises
        ------
        KeyError
            If the model has no carrier for the sort.
        """
        for carrier in self.carriers:
            if carrier.sort == sort:
                return carrier.elements
        raise KeyError(f"model of {self.theory!r} has no carrier for sort {sort!r}")

    def lookup(self, op: str, args: tuple[Value, ...]) -> Value:
        """The value of one operation on one tuple of arguments.

        Parameters
        ----------
        op : str
            The operation.
        args : tuple of Value
            The arguments.

        Returns
        -------
        Value
            The table's entry.

        Raises
        ------
        KeyError
            If the model has no table for the operation, or the table
            has no row for the arguments.
        """
        for table in self.tables:
            if table.op == op:
                for entry in table.entries:
                    if entry.args == args:
                        return entry.result
                raise KeyError(f"table of {op!r} has no row for {args!r}")
        raise KeyError(f"model of {self.theory!r} has no table for operation {op!r}")


class EquationViolation(dx.Model):
    """A variable assignment under which an equation fails in a model.

    Parameters
    ----------
    equation : str
        The equation.
    assignment : tuple of MapEntry
        The assignment, ascending by variable.
    lhs_value : Value
        The value of the left-hand side.
    rhs_value : Value
        The value of the right-hand side.
    """

    equation: str
    assignment: tuple[MapEntry, ...]
    lhs_value: Value
    rhs_value: Value


class ModelVerification(dx.Model):
    """What checking a model against its theory established.

    Parameters
    ----------
    status : CheckStatus
        ``"passed"`` when every equation was checked exhaustively and
        holds, ``"failed"`` when some equation was refuted,
        ``"incomplete"`` when the check did not finish.
    violations : tuple of EquationViolation
        The counterexamples found.
    incomplete : str or None
        Why the check did not finish.
    """

    status: CheckStatus
    violations: tuple[EquationViolation, ...] = ()
    incomplete: str | None = None


class UnitPair(dx.Model):
    """One component of the unit of the free extension.

    Parameters
    ----------
    sort : str
        The domain sort.
    element : Value
        An element of the original model.
    image : Value
        Its image in the reduct of the free extension.
    """

    sort: str
    element: Value
    image: Value


class SigmaExtension(dx.Model):
    """The free extension of a model along a theory morphism.

    Parameters
    ----------
    model : FiniteModel
        The free extension, a model of the codomain.
    unit : tuple of UnitPair
        The unit, from the original model into the reduct of ``model``.
    """

    model: FiniteModel
    unit: tuple[UnitPair, ...] = ()


# ---------------------------------------------------------------------------
# Theory change
# ---------------------------------------------------------------------------


type ChangeKind = Literal[
    "added_sort",
    "removed_sort",
    "changed_sort",
    "added_op",
    "removed_op",
    "changed_op",
    "added_equation",
    "removed_equation",
    "changed_equation",
    "added_directed_equation",
    "removed_directed_equation",
    "changed_directed_equation",
]
"""The kind of one change between two theories."""

CHANGE_KINDS: tuple[ChangeKind, ...] = (
    "added_sort",
    "removed_sort",
    "changed_sort",
    "added_op",
    "removed_op",
    "changed_op",
    "added_equation",
    "removed_equation",
    "changed_equation",
    "added_directed_equation",
    "removed_directed_equation",
    "changed_directed_equation",
)
"""Every change kind."""


class TheoryChange(dx.Model):
    """One change between two versions of a theory.

    Parameters
    ----------
    change : ChangeKind
        What changed.
    name : str
        The symbol it concerns.
    breaks_clients : bool
        Whether it breaks clients of the old theory: terms and views over
        it no longer transport along the inclusion into the new one.
    breaks_models : bool
        Whether it breaks models of the old theory: they are no longer
        models of the new one.
    """

    change: ChangeKind
    name: str
    breaks_clients: bool
    breaks_models: bool


class TheoryChangeReport(dx.Model):
    """How a change of theory affects its clients and its models.

    Parameters
    ----------
    classification : ChangeClassification
        ``"fully-compatible"`` when both inclusions are morphisms,
        ``"backward-compatible"`` when the old theory includes into the
        new one, ``"breaking"`` otherwise.
    clients : CheckStatus
        Whether the identity-on-names inclusion old into new is a theory
        morphism, so every term and view over the old theory transports.
    models : CheckStatus
        Whether the inclusion new into old is a theory morphism, so every
        model of the old theory is a model of the new one.
    changes : tuple of TheoryChange
        The changes, in panproto's order.
    client_error : str or None
        Why the old-into-new inclusion is not established.
    model_error : str or None
        Why the new-into-old inclusion is not established.
    """

    classification: ChangeClassification
    clients: CheckStatus
    models: CheckStatus
    changes: tuple[TheoryChange, ...] = ()
    client_error: str | None = None
    model_error: str | None = None


__all__ = [
    "CHANGE_KINDS",
    "SYMBOL_KINDS",
    "AddedEquation",
    "Assumed",
    "BoolValue",
    "Carrier",
    "ChangeClassification",
    "ChangeKind",
    "CheckOutcome",
    "CheckRecord",
    "CheckStatus",
    "CheckSubject",
    "ClashPolicy",
    "CoconeSubject",
    "ComposedTheory",
    "CompositionConflict",
    "CompositionMode",
    "CompositionReport",
    "ConstructorValue",
    "CriticalPair",
    "Derivable",
    "DiagramEdge",
    "DiagramSubject",
    "Discharged",
    "DuplicateNodeLabel",
    "EdgeSubject",
    "EquationViolation",
    "Failed",
    "FiniteModel",
    "Freshening",
    "IllTypedResult",
    "IllTypedTransport",
    "Inapplicable",
    "Incomplete",
    "IntValue",
    "InvalidLeg",
    "InvalidNode",
    "InvalidNodeLabel",
    "ListValue",
    "MapEntry",
    "MapValue",
    "ModelVerification",
    "MorphismRecord",
    "NameClash",
    "NameConflict",
    "NodeInclusion",
    "NodeSubject",
    "NormalForm",
    "NotACocone",
    "NullValue",
    "Obligation",
    "OpSignatureMismatch",
    "OperationTable",
    "Passed",
    "PassedByEquation",
    "Provenance",
    "ProvenanceEntry",
    "QuotientNotRepresentable",
    "Refused",
    "RewriteSystemReport",
    "RuleViolation",
    "SigmaExtension",
    "SignatureDefect",
    "SortSignatureMismatch",
    "StrValue",
    "SymbolKind",
    "SymbolRef",
    "TableEntry",
    "TheoryChange",
    "TheoryChangeReport",
    "UnitPair",
    "UnknownNodeLabel",
    "Value",
    "ViewCheck",
    "Witness",
    "WitnessKind",
]
