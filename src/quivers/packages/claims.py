"""Claims and the trust rule that establishes them.

Every provenance statement is a *claim* record (a succession, a derivation,
or a workspace derivation) in its author's repository. Its *parties* are the
other accounts whose records it uses as sources. A claim is *established*
under a trust set (the DIDs of trusted indexes) when it is consistent and
every party has a live, unrevoked endorsement pinning the claim's URI and
CID, or a trusted index attests in the party's place, and no trusted index
disputes it (`establish`). Endorsements, attestations, and revocations are
records too; each pins its subject by CID, so an edited claim loses its
evidence.

This module depends only on `quivers.packages.lineage`, so resolution can
import it.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Literal

import didactic.api as dx

from quivers.packages.lineage import Evidence, StrongRef, did_of


type ClaimState = Literal[
    "established", "claimed", "disputed", "revoked", "inconsistent"
]
"""Where a claim stands, in the order displays list them."""


type Verdict = Literal["attests", "disputes"]
"""An index attestation's verdict."""


type ProvenanceCode = Literal[
    "provenance-malformed",
    "provenance-stale-ref",
    "provenance-not-author",
    "provenance-unknown-symbol",
    "provenance-label-false",
    "provenance-change-false",
    "provenance-kind-change",
    "provenance-hidden-identity",
    "provenance-drop-conflict",
    "provenance-incomplete",
    "provenance-exports-mismatch",
    "workspace-witness-unestablished",
    "workspace-witness-irrelevant",
    "workspace-not-an-image",
    "workspace-kind",
    "workspace-members-mismatch",
    "package-succession-ambiguous",
    "package-succession-cycle",
    "package-succession-collision",
    "succession-name-mismatch",
    "succession-same-publication",
    "succession-not-identical",
    "succession-gap",
    "succession-stale-ref",
]
"""The code of a failed provenance check, the codes of `LineageCode` included."""


CLAIM_STATES: tuple[ClaimState, ...] = (
    "established",
    "claimed",
    "disputed",
    "revoked",
    "inconsistent",
)
"""Every claim state, in display order."""


class Problem(dx.Model):
    """A failed check.

    Attributes
    ----------
    code : ProvenanceCode
        What failed.
    message : str
        What, naming the records and symbols involved.
    """

    code: ProvenanceCode
    message: str

    def render(self) -> str:
        """The problem as one line.

        Returns
        -------
        str
            ``<code>: <message>``.
        """
        return f"{self.code}: {self.message}"


class Endorsement(dx.Model):
    """A party's endorsement of a claim.

    Attributes
    ----------
    ref : StrongRef
        The endorsement record.
    subject : StrongRef
        The claim it pins.
    note : str
        The endorser's note.
    """

    ref: StrongRef
    subject: StrongRef
    note: str = ""

    @property
    def author(self) -> str:
        """The endorsing account.

        Returns
        -------
        str
            The DID whose repository holds the endorsement.
        """
        return did_of(self.ref.uri)


class Attestation(dx.Model):
    """An index's attestation to, or dispute of, a claim.

    Attributes
    ----------
    ref : StrongRef
        The attestation record.
    subject : StrongRef
        The claim it pins.
    verdict : Verdict
        ``attests`` or ``disputes``.
    stands_for : tuple[str, ...]
        Parties whose endorsement it replaces.
    checks : tuple[str, ...]
        What the index checked (``records``, ``content``).
    checker : str
        The Quivers release that checked.
    reason : str
        Why (``account-lost``, ``account-compromised``, ``review``, ...).
    """

    ref: StrongRef
    subject: StrongRef
    verdict: Verdict
    stands_for: tuple[str, ...] = ()
    checks: tuple[str, ...] = ()
    checker: str = ""
    reason: str = ""

    @property
    def index(self) -> str:
        """The attesting index.

        Returns
        -------
        str
            The DID whose repository holds the attestation.
        """
        return did_of(self.ref.uri)


class Revocation(dx.Model):
    """An account's withdrawal of one of its own records.

    Attributes
    ----------
    ref : StrongRef
        The revocation record.
    subject : StrongRef
        The revoked claim, endorsement, or attestation.
    reason : str
        Why.
    """

    ref: StrongRef
    subject: StrongRef
    reason: str

    @property
    def author(self) -> str:
        """The revoking account.

        Returns
        -------
        str
            The DID whose repository holds the revocation.
        """
        return did_of(self.ref.uri)


class Establishment(dx.Model):
    """Where a claim stands under a trust set, and why.

    Attributes
    ----------
    state : ClaimState
        The state.
    evidence : tuple[Evidence, ...]
        The live evidence, one per party it establishes.
    missing : tuple[str, ...]
        Parties with no evidence.
    disputes : tuple[StrongRef, ...]
        Trusted disputes pinning the claim.
    revoked : tuple[StrongRef, ...]
        Revocations of the claim or of evidence for it.
    problems : tuple[Problem, ...]
        The failed checks, for an inconsistent claim.
    """

    state: ClaimState
    evidence: tuple[Evidence, ...] = ()
    missing: tuple[str, ...] = ()
    disputes: tuple[StrongRef, ...] = ()
    revoked: tuple[StrongRef, ...] = ()
    problems: tuple[Problem, ...] = ()

    @property
    def established(self) -> bool:
        """Whether the claim is established.

        Returns
        -------
        bool
            ``state == "established"``.
        """
        return self.state == "established"


def establish(
    claim: StrongRef,
    *,
    author: str,
    parties: Iterable[str],
    problems: Iterable[Problem],
    endorsements: Iterable[Endorsement],
    attestations: Iterable[Attestation],
    revocations: Iterable[Revocation],
    trust: Iterable[str],
    records: Mapping[str, str],
) -> Establishment:
    """Apply the trust rule to a claim.

    A claim is established iff it is consistent, every party other than
    the author has a live, unrevoked endorsement pinning the claim's URI and
    CID or a live, unrevoked ``attests`` attestation by a trusted index
    standing for it, and no trusted index has a live, unrevoked ``disputes``
    attestation pinning it. Evidence counts only when live: a deleted
    endorsement is a revoked one, and an endorsement of an edited claim pins
    a CID the claim no longer has. An endorsement by an account that is not
    a party is ignored. Precedence: a claim its author revoked is
    ``revoked``; then an inconsistent claim is ``inconsistent``; then a
    disputed one ``disputed``; then ``established`` when every party has
    evidence; else ``revoked`` when every endorsement it had was withdrawn,
    and ``claimed`` otherwise.

    Parameters
    ----------
    claim : StrongRef
        The claim record, as live.
    author : str
        The claim's author.
    parties : Iterable[str]
        The accounts whose records it uses as sources.
    problems : Iterable[Problem]
        Its failed checks (empty when consistent).
    endorsements : Iterable[Endorsement]
        Endorsements found pinning it (by any account).
    attestations : Iterable[Attestation]
        Attestations found pinning it (by any index).
    revocations : Iterable[Revocation]
        Revocations by the claim's author and by the evidence authors.
    trust : Iterable[str]
        The DIDs of the trusted indexes.
    records : Mapping[str, str]
        The current CID of each record by URI.

    Returns
    -------
    Establishment
        The state, with its evidence.
    """
    trusted = frozenset(trust)
    failed = tuple(problems)
    needed = sorted(set(parties) - {author})
    withdrawals = list(revocations)

    def revoked(reference: StrongRef, by: str) -> StrongRef | None:
        for revocation in withdrawals:
            if (
                revocation.subject == reference
                and revocation.author == by
                and revocation.ref.live(records)
            ):
                return revocation.ref
        return None

    claim_revoked = revoked(claim, author)
    if claim_revoked is not None:
        return Establishment(state="revoked", revoked=(claim_revoked,), problems=failed)
    if failed:
        return Establishment(
            state="inconsistent", problems=failed, missing=tuple(needed)
        )
    evidence: dict[str, Evidence] = {}
    withdrawn: list[StrongRef] = []
    had_endorsement = False
    for endorsement in endorsements:
        if endorsement.subject != claim or endorsement.author not in needed:
            continue
        had_endorsement = True
        withdrawal = revoked(endorsement.ref, endorsement.author)
        if withdrawal is not None:
            withdrawn.append(withdrawal)
            continue
        if not endorsement.ref.live(records):
            withdrawn.append(endorsement.ref)
            continue
        evidence.setdefault(
            endorsement.author,
            Evidence(
                kind="endorsement",
                uri=endorsement.ref.uri,
                cid=endorsement.ref.cid,
                party=endorsement.author,
            ),
        )
    disputes: list[StrongRef] = []
    for attestation in attestations:
        if (
            attestation.subject != claim
            or attestation.index not in trusted
            or not attestation.ref.live(records)
        ):
            continue
        withdrawal = revoked(attestation.ref, attestation.index)
        if withdrawal is not None:
            withdrawn.append(withdrawal)
            continue
        if attestation.verdict == "disputes":
            disputes.append(attestation.ref)
            continue
        for party in attestation.stands_for:
            if party in needed:
                evidence.setdefault(
                    party,
                    Evidence(
                        kind="attestation",
                        uri=attestation.ref.uri,
                        cid=attestation.ref.cid,
                        party=party,
                    ),
                )
    found = tuple(evidence[party] for party in needed if party in evidence)
    missing = tuple(party for party in needed if party not in evidence)
    if disputes:
        return Establishment(
            state="disputed",
            evidence=found,
            missing=missing,
            disputes=tuple(disputes),
            revoked=tuple(withdrawn),
        )
    if not missing:
        return Establishment(
            state="established", evidence=found, revoked=tuple(withdrawn)
        )
    state: ClaimState = (
        "revoked" if had_endorsement and withdrawn and not found else "claimed"
    )
    return Establishment(
        state=state, evidence=found, missing=missing, revoked=tuple(withdrawn)
    )


__all__ = [
    "CLAIM_STATES",
    "Attestation",
    "ClaimState",
    "Endorsement",
    "Establishment",
    "Problem",
    "ProvenanceCode",
    "Revocation",
    "Verdict",
    "establish",
]
