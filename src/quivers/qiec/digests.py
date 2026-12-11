"""The digests the kernel derives identities from, and their recording.

Every identity, fingerprint, and content hash the checked lowering makes is a
digest made here: `digest_text` (identifier derivation and value fingerprints,
whose texts are key-sorted compact JSON), `digest_json` (a canonical JSON body
under a header, as content hashes are), and `digest_bytes` (bytes hashed as
written). Inside `recording_name`, each digest whose input depends on a
placeholder module name, directly or through a digest already recorded, is
kept with its input. `NameRecord.renaming` re-derives those digests under
another module name, and `Renamer` rewrites the strings of a value lowered
under the placeholder, so a module lowered once can be given each real name
afterwards (see `quivers.qiec.module_names`).
"""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from hashlib import sha256
from typing import Literal

import blake3
import didactic.api as dx

type Algorithm = Literal["sha256", "blake3"]
"""A digest function."""

type BodyForm = Literal["json", "bytes"]
"""How a digested body was written: key-sorted compact JSON, which a renaming
re-serializes after substituting, or text hashed as written."""

PREFIX_DIGITS = 16
"""The shortest digest prefix treated as naming its digest.

Generated names spell a family by the first sixteen digits of its identity,
so a run of at least this many hex digits that begins a recorded digest
stands for that digest."""

FRAGMENT_DIGITS = 8
"""The shortest run of hex digits a renamed value may not share with the
start of a recorded digest: what is left of a placeholder identity after a
renaming is a defect."""

_HEX_RUN = re.compile(r"(?<![0-9a-f])[0-9a-f]{%d,64}(?![0-9a-f])" % FRAGMENT_DIGITS)


def _hash(algorithm: Algorithm, data: bytes) -> str:
    """Digest bytes.

    Parameters
    ----------
    algorithm : Algorithm
        The digest function.
    data : bytes
        The bytes.

    Returns
    -------
    str
        The 64-digit lowercase hex digest.
    """
    if algorithm == "sha256":
        return sha256(data).hexdigest()
    return blake3.blake3(data).hexdigest()


class DigestDerivation(dx.Model):
    """One digest made while a module name was recorded.

    Parameters
    ----------
    digest : str
        The 64-digit hex digest.
    algorithm : Algorithm
        The digest function.
    head : str
        The text hashed before the body.
    body : str
        The body.
    form : BodyForm
        How the body was written.
    """

    digest: str
    algorithm: Algorithm
    head: str
    body: str
    form: BodyForm


class _Recorder:
    """The digests of one lowering that depend on its placeholder name.

    Parameters
    ----------
    placeholder : str
        The module name the lowering runs under.
    """

    def __init__(self, placeholder: str) -> None:
        self.placeholder = placeholder
        self.derivations: list[DigestDerivation] = []
        self._prefixes: dict[str, str] = {}

    def depends(self, text: str) -> bool:
        """Whether a text depends on the placeholder.

        Parameters
        ----------
        text : str
            Text about to be hashed.

        Returns
        -------
        bool
            True when it spells the placeholder, or a recorded digest or a
            prefix of at least `PREFIX_DIGITS` digits of one.
        """
        if self.placeholder in text:
            return True
        for run in _HEX_RUN.findall(text):
            if len(run) < PREFIX_DIGITS:
                continue
            digest = self._prefixes.get(run[:PREFIX_DIGITS])
            if digest is not None and digest.startswith(run):
                return True
        return False

    def note(self, derivation: DigestDerivation) -> None:
        """Keep a digest when its input depends on the placeholder.

        Parameters
        ----------
        derivation : DigestDerivation
            The digest and its input.

        Raises
        ------
        ValueError
            If two recorded digests share their first `PREFIX_DIGITS`
            digits, so that a prefix would not name one digest.
        """
        if not (self.depends(derivation.head) or self.depends(derivation.body)):
            return
        prefix = derivation.digest[:PREFIX_DIGITS]
        known = self._prefixes.get(prefix)
        if known is not None:
            if known == derivation.digest:
                return
            raise ValueError(
                f"two recorded digests begin with {prefix}; a generated name "
                "spelled by that prefix would not name one identity"
            )
        self._prefixes[prefix] = derivation.digest
        self.derivations.append(derivation)


_RECORDER: ContextVar[_Recorder | None] = ContextVar("name_recorder", default=None)


def digest_json(body: str, *, head: str = "", algorithm: Algorithm = "sha256") -> str:
    """The digest of a canonical JSON body under a header.

    Parameters
    ----------
    body : str
        Key-sorted compact JSON.
    head : str
        Text hashed before the body.
    algorithm : Algorithm
        The digest function.

    Returns
    -------
    str
        The 64-digit hex digest of the UTF-8 bytes of ``head + body``.
    """
    digest = _hash(algorithm, (head + body).encode("utf-8"))
    recorder = _RECORDER.get()
    if recorder is not None:
        recorder.note(
            DigestDerivation(
                digest=digest, algorithm=algorithm, head=head, body=body, form="json"
            )
        )
    return digest


def digest_text(text: str) -> str:
    """The SHA-256 digest of a canonical JSON text.

    Parameters
    ----------
    text : str
        Key-sorted compact JSON, as identifier derivation and
        `quivers.qiec.serialization.dumps` write it.

    Returns
    -------
    str
        The 64-digit hex digest of its UTF-8 bytes.
    """
    return digest_json(text)


def digest_bytes(data: bytes, *, algorithm: Algorithm = "sha256") -> str:
    """The digest of bytes hashed as written.

    Parameters
    ----------
    data : bytes
        The bytes.
    algorithm : Algorithm
        The digest function.

    Returns
    -------
    str
        The 64-digit hex digest.
    """
    digest = _hash(algorithm, data)
    recorder = _RECORDER.get()
    if recorder is not None:
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            return digest
        recorder.note(
            DigestDerivation(
                digest=digest, algorithm=algorithm, head="", body=text, form="bytes"
            )
        )
    return digest


class _Table:
    """Recorded digests and their re-derivations, looked up by prefix.

    Parameters
    ----------
    digests : dict of str to str
        Each recorded digest and its re-derivation.
    """

    def __init__(self, digests: dict[str, str]) -> None:
        self.digests: dict[str, str] = {}
        self._prefixes: dict[str, str] = {}
        self._fragments: dict[str, list[str]] = {}
        for digest, renamed in digests.items():
            self.add(digest, renamed)

    def add(self, digest: str, renamed: str) -> None:
        """Add a re-derivation.

        Parameters
        ----------
        digest : str
            The recorded digest.
        renamed : str
            Its re-derivation.
        """
        self.digests[digest] = renamed
        self._prefixes[digest[:PREFIX_DIGITS]] = digest
        self._fragments.setdefault(digest[:FRAGMENT_DIGITS], []).append(digest)

    def renamed(self, run: str) -> str:
        """The re-derivation of a run of hex digits.

        Parameters
        ----------
        run : str
            A maximal run of at least `FRAGMENT_DIGITS` hex digits.

        Returns
        -------
        str
            The same number of digits of the re-derivation when the run is a
            recorded digest or a prefix of at least `PREFIX_DIGITS` digits of
            one, else the run.
        """
        if len(run) < PREFIX_DIGITS:
            return run
        digest = self._prefixes.get(run[:PREFIX_DIGITS])
        if digest is None or not digest.startswith(run):
            return run
        return self.digests[digest][: len(run)]

    def leftover(self, text: str) -> str | None:
        """A start of a recorded digest left in a renamed text.

        Parameters
        ----------
        text : str
            A renamed string.

        Returns
        -------
        str or None
            A run of at least `FRAGMENT_DIGITS` digits that begins a recorded
            digest, or None.
        """
        for run in _HEX_RUN.findall(text):
            for digest in self._fragments.get(run[:FRAGMENT_DIGITS], ()):
                if digest.startswith(run):
                    return run
        return None

    def substitute(self, value: str, placeholder: str, name: str) -> str:
        """Rename the placeholder and the recorded digests in a string.

        Parameters
        ----------
        value : str
            The string.
        placeholder : str
            The placeholder name.
        name : str
            The name it is given.

        Returns
        -------
        str
            The renamed string.
        """
        return _HEX_RUN.sub(
            lambda match: self.renamed(match.group(0)),
            value.replace(placeholder, name),
        )


class Rederivation(dx.Model):
    """A recorded digest and its re-derivation under a module name.

    Parameters
    ----------
    recorded : str
        The digest made under the placeholder.
    renamed : str
        The digest the same input makes under the name.
    """

    recorded: str
    renamed: str


class Renaming(dx.Model):
    """The substitution that gives a placeholder lowering a module name.

    Parameters
    ----------
    placeholder : str
        The name the lowering ran under.
    name : str
        The name it is given.
    digests : tuple of Rederivation
        Each recorded digest with its re-derivation under ``name``.
    """

    placeholder: str
    name: str
    digests: tuple[Rederivation, ...]


class Renamer:
    """Rewrites the strings of a placeholder lowering under a renaming.

    Parameters
    ----------
    renaming : Renaming
        The renaming.
    """

    def __init__(self, renaming: Renaming) -> None:
        self.renaming = renaming
        self._table = _Table({item.recorded: item.renamed for item in renaming.digests})

    def text(self, value: str) -> str:
        """Rename one string.

        Parameters
        ----------
        value : str
            A string of the placeholder lowering.

        Returns
        -------
        str
            The string with the placeholder replaced by the name, and every
            recorded digest, or prefix of at least `PREFIX_DIGITS` digits of
            one, replaced by the same digits of its re-derivation.
        """
        return self._table.substitute(
            value, self.renaming.placeholder, self.renaming.name
        )

    def leftover(self, value: str) -> str | None:
        """What of the placeholder lowering a renamed string still spells.

        Parameters
        ----------
        value : str
            A renamed string.

        Returns
        -------
        str or None
            The placeholder, or a run of at least `FRAGMENT_DIGITS` digits
            that begins a recorded digest, or None.
        """
        if self.renaming.placeholder in value:
            return self.renaming.placeholder
        return self._table.leftover(value)


class NameRecord(dx.Model):
    """The digests of one lowering that depend on its placeholder name.

    Parameters
    ----------
    placeholder : str
        The module name the lowering ran under.
    derivations : tuple of DigestDerivation
        Each dependent digest with its input, in the order they were made.
    """

    placeholder: str
    derivations: tuple[DigestDerivation, ...]

    def renaming(self, name: str) -> Renaming:
        """Re-derive every recorded digest under a module name.

        Each input is rewritten (the placeholder by the name, every digest
        recorded before it by its re-derivation), a JSON body re-serialized
        key-sorted as it was written, and the result hashed with the same
        function.

        Parameters
        ----------
        name : str
            The module name.

        Returns
        -------
        Renaming
            The substitution giving the lowering that name.
        """
        table = _Table({})
        for derivation in self.derivations:
            head = table.substitute(derivation.head, self.placeholder, name)
            body = table.substitute(derivation.body, self.placeholder, name)
            if derivation.form == "json":
                body = json.dumps(
                    json.loads(body),
                    ensure_ascii=False,
                    allow_nan=False,
                    separators=(",", ":"),
                    sort_keys=True,
                )
            table.add(
                derivation.digest,
                _hash(derivation.algorithm, (head + body).encode("utf-8")),
            )
        return Renaming(
            placeholder=self.placeholder,
            name=name,
            digests=tuple(
                Rederivation(recorded=recorded, renamed=renamed)
                for recorded, renamed in table.digests.items()
            ),
        )


_RECORDED: set[str] = set()
_RECORDED_LOCK = threading.Lock()


@contextmanager
def recording_name(placeholder: str) -> Iterator[list[NameRecord]]:
    """Record the digests that depend on a placeholder module name.

    Parameters
    ----------
    placeholder : str
        The module name a lowering is about to run under.

    Yields
    ------
    list of NameRecord
        Empty inside the block; holds the record once the block exits
        normally.

    Raises
    ------
    RuntimeError
        If a recording is already active, since one lowering records one
        name, or if ``placeholder`` was recorded before in this process: a
        memo filled under it would answer this lowering without deriving
        the digests again, and they would be missing from the record.
    """
    if _RECORDER.get() is not None:
        raise RuntimeError("a module name is already being recorded")
    with _RECORDED_LOCK:
        if placeholder in _RECORDED:
            raise RuntimeError(
                f"the placeholder {placeholder!r} was recorded before in this "
                "process; each recording needs a placeholder of its own"
            )
        _RECORDED.add(placeholder)
    recorder = _Recorder(placeholder)
    token = _RECORDER.set(recorder)
    result: list[NameRecord] = []
    try:
        yield result
    finally:
        _RECORDER.reset(token)
    result.append(
        NameRecord(placeholder=placeholder, derivations=tuple(recorder.derivations))
    )


__all__ = [
    "Algorithm",
    "BodyForm",
    "DigestDerivation",
    "FRAGMENT_DIGITS",
    "NameRecord",
    "PREFIX_DIGITS",
    "Rederivation",
    "Renamer",
    "Renaming",
    "digest_bytes",
    "digest_json",
    "digest_text",
    "recording_name",
]
