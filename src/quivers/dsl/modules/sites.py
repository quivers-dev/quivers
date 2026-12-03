"""Module-qualified sample sites and learned parameters, and their identities.

A probabilistic program names its sample sites, and a declaration with
learned weights names its parameters. Once programs are split into modules,
and modules are instantiated, one spelling no longer picks out one site. This
module gives every site and parameter of a checked program three things:

* an **address**, the path people read: the declaring module (extended by
  its instantiation, ``Discourse(Lexicon.Core,Worlds.Boolean)``), the
  declaring declaration, and the site's label below it, rendered
  ``experiments.a.fit.prior``;
* an **identity**, which stored runs key on: the content hash of the
  declaring declaration (`quivers.qiec.content_hash`), the declaration's
  ordinal among the declarations of the program with that same hash (which
  tells two generative instances of one module apart), and the site's
  ordinal in the declaration's interface of names. Nothing in it is a
  spelling, so renaming a module, a declaration, or a site leaves every
  identity unchanged, and a stored run is read back by identity;
* a **target** spelling, the identifier or key a transpiled program uses,
  through the injective mangling of `quivers.qiec.names.target_identifier`.

A `SiteTable` collects these for one entry point. Its JSON form is the
reverse map a run record carries, and `SiteTable.readdress` maps a stored
record's labels onto the current program's. `SitePattern` selects sites by
path patterns such as ``Discourse(*).fit.prior``, which inference
configuration uses to address sites without spelling every instantiation.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator, Mapping
from typing import Literal

import didactic.api as dx

from quivers.dsl.ast_nodes import (
    DeductionDecl,
    Module,
    ProgramDecl,
    SampleStep,
    ShareDecl,
)
from quivers.qiec.content_hash import (
    CoreJson,
    DeclarationHash,
    ModuleHashes,
    module_hashes,
    tagged_digest,
)
from quivers.qiec.module import QiecModule
from quivers.qiec.names import (
    MEMBER_SEPARATOR,
    source_spelling,
    split_module,
    target_identifier,
)
from quivers.qiec.programs import ProgramEntry
from quivers.qiec.terms import ParameterName

type SiteKind = Literal["sample", "observe", "marginal", "parameter"]
"""What a site is: a program step's draw, observation, or marginalized
latent, or a learned parameter."""


class SiteError(ValueError):
    """A site address, pattern, or stored record that does not resolve.

    The message names the address, pattern, or record that does not
    resolve.
    """


class SiteAddress(dx.Model):
    """Where a site is, as people read it.

    Attributes
    ----------
    module : str
        The declaring module, extended by its instantiation.
    declaration : str
        The declaring declaration's name in that module.
    label : str
        The site's label below the declaration (``prior``, ``theta$z`` for
        the site ``z`` of a program drawn under ``theta``, ``lex.0`` for a
        parameter).
    """

    module: str
    declaration: str
    label: str

    def render(self) -> str:
        """The address as one dotted path.

        Returns
        -------
        str
            ``module.declaration.label``.
        """
        return MEMBER_SEPARATOR.join((self.module, self.declaration, self.label))


class SiteRecord(dx.Model):
    """One site or parameter of an entry point.

    Attributes
    ----------
    address : SiteAddress
        Where it is.
    kind : SiteKind
        What it is.
    identity : str
        Its rename-stable identity.
    key : str
        What a run reads it under: the label a run conditions a sample site
        on, or the spelled name a ``Param`` store holds a parameter under.
    target : str
        What a transpiled program calls it.
    """

    address: SiteAddress
    kind: SiteKind
    identity: str
    key: str
    target: str


class SiteTable(dx.Model):
    """The sites and parameters of one entry point.

    Attributes
    ----------
    entry : str
        The entry point's flat-program name.
    sites : tuple[SiteRecord, ...]
        Its sample sites, in the program's step order, then the learned
        parameters its computations read, by key.
    """

    entry: str
    sites: tuple[SiteRecord, ...] = ()

    def record(self, key: str) -> SiteRecord:
        """The site a run reads under a key.

        Parameters
        ----------
        key : str
            A sample site's label or a parameter's name.

        Returns
        -------
        SiteRecord
            The site.

        Raises
        ------
        SiteError
            If no site of the entry has the key.
        """
        for site in self.sites:
            if site.key == key:
                return site
        raise SiteError(f"entry {self.entry!r} has no site {key!r}")

    def select(self, pattern: str) -> tuple[SiteRecord, ...]:
        """The sites a path pattern selects.

        Parameters
        ----------
        pattern : str
            A pattern (see `SitePattern`).

        Returns
        -------
        tuple[SiteRecord, ...]
            The sites whose address the pattern matches, in table order.
        """
        compiled = SitePattern.parse(pattern)
        return tuple(site for site in self.sites if compiled.matches(site.address))

    def resolve[V](
        self, bindings: Mapping[str, V], *, allow_runtime_labels: bool = False
    ) -> dict[str, V]:
        """Key values by the run's site keys, reading patterns as addresses.

        A key that is a site's own key binds that site; any other key is a
        path pattern and binds every site it selects.

        Parameters
        ----------
        bindings : Mapping[str, V]
            Values by site key or path pattern.
        allow_runtime_labels : bool
            Pass through an unlisted bare label or a label with an occurrence
            number. The runtime checks that it reaches the requested draw.

        Returns
        -------
        dict[str, V]
            The values by site key.

        Raises
        ------
        SiteError
            If a pattern selects no site, or two bindings give one site.
        """
        keys = {site.key for site in self.sites}
        resolved: dict[str, V] = {}
        origin: dict[str, str] = {}
        for written, value in bindings.items():
            selected = (
                (written,)
                if written in keys
                else tuple(site.key for site in self.select(written))
            )
            if not selected and allow_runtime_labels:
                label, marker, occurrence = written.rpartition("@")
                if written.isidentifier() or (
                    marker and label.isidentifier() and occurrence.isdecimal()
                ):
                    selected = (written,)
            if not selected:
                raise SiteError(
                    f"{written!r} names no site of entry {self.entry!r}; its sites "
                    "are " + ", ".join(site.address.render() for site in self.sites)
                )
            for key in selected:
                if key in resolved:
                    raise SiteError(
                        f"site {key!r} is bound by both {origin[key]!r} and {written!r}"
                    )
                resolved[key] = value
                origin[key] = written
        return resolved

    def reverse_map(self) -> dict[str, str]:
        """Each target spelling mapped to the address it spells.

        Returns
        -------
        dict[str, str]
            The rendered address of each site, by its target spelling.
        """
        return {site.target: site.address.render() for site in self.sites}

    def readdress(self, stored: SiteTable) -> dict[str, str]:
        """Map a stored table's keys onto this table's, by identity.

        Parameters
        ----------
        stored : SiteTable
            The table a run record was stored with, possibly under other
            spellings.

        Returns
        -------
        dict[str, str]
            Each stored key mapped to the key the same site has now.

        Raises
        ------
        SiteError
            If a stored site's identity names no site of this entry: the
            declaration that declared it changed, so the stored values no
            longer describe it.
        """
        current = {site.identity: site.key for site in self.sites}
        mapped: dict[str, str] = {}
        for site in stored.sites:
            key = current.get(site.identity)
            if key is None:
                raise SiteError(
                    f"stored site {site.address.render()} has no counterpart in "
                    f"entry {self.entry!r}: its declaration changed"
                )
            mapped[site.key] = key
        return mapped

    def to_data(self) -> dict[str, object]:
        """The table as JSON-compatible data, the reverse map of a run record.

        Returns
        -------
        dict[str, object]
            The entry and, per site, its rendered address, its parts, kind,
            identity, key, and target spelling.
        """
        return {
            "entry": self.entry,
            "sites": [
                {
                    "address": site.address.render(),
                    "module": site.address.module,
                    "declaration": site.address.declaration,
                    "label": site.address.label,
                    "kind": site.kind,
                    "identity": site.identity,
                    "key": site.key,
                    "target": site.target,
                }
                for site in self.sites
            ],
        }

    @classmethod
    def from_data(cls, data: Mapping[str, object]) -> SiteTable:
        """Read a table back from `to_data`'s form.

        Parameters
        ----------
        data : Mapping[str, object]
            The stored form.

        Returns
        -------
        SiteTable
            The table.

        Raises
        ------
        SiteError
            If the form is malformed.
        """
        entry = data.get("entry")
        sites = data.get("sites")
        if not isinstance(entry, str) or not isinstance(sites, list):
            raise SiteError("a stored site table needs an entry and a site list")
        records: list[SiteRecord] = []
        for item in sites:
            if not isinstance(item, Mapping):
                raise SiteError("a stored site is a mapping")
            fields = {
                name: item.get(name)
                for name in (
                    "module",
                    "declaration",
                    "label",
                    "kind",
                    "identity",
                    "key",
                    "target",
                )
            }
            if not all(isinstance(value, str) for value in fields.values()):
                raise SiteError(f"stored site {item!r} lacks a field")
            kind = fields["kind"]
            if kind not in ("sample", "observe", "marginal", "parameter"):
                raise SiteError(f"stored site kind {kind!r} is not a site kind")
            records.append(
                SiteRecord(
                    address=SiteAddress(
                        module=str(fields["module"]),
                        declaration=str(fields["declaration"]),
                        label=str(fields["label"]),
                    ),
                    kind=kind,
                    identity=str(fields["identity"]),
                    key=str(fields["key"]),
                    target=str(fields["target"]),
                )
            )
        return cls(entry=entry, sites=tuple(records))


# ---------------------------------------------------------------------------
# path patterns
# ---------------------------------------------------------------------------


def address_segments(path: str) -> tuple[str, ...]:
    """Split an address at the dots that are not inside an instantiation.

    Parameters
    ----------
    path : str
        A rendered address or pattern.

    Returns
    -------
    tuple[str, ...]
        The segments: ``Discourse(Lexicon.Core,W).fit.prior`` splits into
        ``Discourse(Lexicon.Core,W)``, ``fit``, ``prior``.

    Raises
    ------
    SiteError
        If the parentheses do not balance.
    """
    segments: list[str] = []
    depth = 0
    start = 0
    for index, char in enumerate(path):
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth < 0:
                raise SiteError(f"unbalanced ')' in {path!r}")
        elif char == MEMBER_SEPARATOR and depth == 0:
            segments.append(path[start:index])
            start = index + 1
    if depth:
        raise SiteError(f"unbalanced '(' in {path!r}")
    segments.append(path[start:])
    return tuple(segments)


class SitePattern(dx.Model):
    """A path pattern over site addresses.

    A pattern is an address with wildcards. Within a segment, ``*`` matches
    any run of characters, so ``Discourse(*)`` matches every instantiation
    of ``Discourse``; a whole segment ``**`` matches any number of
    segments. A pattern is matched against the end of an address, so
    ``fit.prior`` selects the site ``prior`` of every declaration ``fit``
    and ``Discourse(*).fit.prior`` that site in every instance of
    ``Discourse`` wherever it is declared.

    Attributes
    ----------
    text : str
        The pattern as written.
    segments : tuple[str, ...]
        Its segments.
    """

    text: str
    segments: tuple[str, ...]

    @classmethod
    def parse(cls, text: str) -> SitePattern:
        """Read a pattern.

        Parameters
        ----------
        text : str
            The pattern.

        Returns
        -------
        SitePattern
            The pattern.

        Raises
        ------
        SiteError
            If it is empty, has an empty segment, or does not balance.
        """
        segments = address_segments(text)
        if not text or any(not segment for segment in segments):
            raise SiteError(f"site pattern {text!r} has an empty segment")
        return cls(text=text, segments=segments)

    def matches(self, address: SiteAddress) -> bool:
        """Whether the pattern selects an address.

        Parameters
        ----------
        address : SiteAddress
            The address.

        Returns
        -------
        bool
            Whether some suffix of the address's segments matches.
        """
        target = address_segments(address.render())
        compiled = [_segment_regex(segment) for segment in self.segments]
        return any(_match(compiled, target[start:]) for start in range(len(target) + 1))


def _segment_regex(segment: str) -> re.Pattern[str] | None:
    if segment == "**":
        return None
    return re.compile(".*".join(re.escape(part) for part in segment.split("*")))


def _match(pattern: list[re.Pattern[str] | None], segments: tuple[str, ...]) -> bool:
    if not pattern:
        return not segments
    head, rest = pattern[0], pattern[1:]
    if head is None:
        return any(_match(rest, segments[skip:]) for skip in range(len(segments) + 1))
    return (
        bool(segments)
        and head.fullmatch(segments[0]) is not None
        and _match(rest, segments[1:])
    )


# ---------------------------------------------------------------------------
# building a table
# ---------------------------------------------------------------------------


class SiteTie(dx.Model):
    """One sample site tied to another: they are one site.

    Attributes
    ----------
    declaration, label : str
        The tied site: its flat declaration and its label.
    target_declaration, target_label : str
        The site it is.
    """

    declaration: str
    label: str
    target_declaration: str
    target_label: str


class OwnerTie(dx.Model):
    """One declaration's learned parameters tied to another's.

    Attributes
    ----------
    owner : str
        The tied flat declaration.
    target : str
        The declaration whose parameters they are.
    """

    owner: str
    target: str


class SiteTies(dx.Model):
    """Declared sharing: sites and parameter owners tied to another's.

    Attributes
    ----------
    sites : tuple[SiteTie, ...]
        The tied sample sites.
    owners : tuple[OwnerTie, ...]
        The tied parameter owners.
    """

    sites: tuple[SiteTie, ...] = ()
    owners: tuple[OwnerTie, ...] = ()

    def site(self, declaration: str, label: str) -> tuple[str, str]:
        """The site a site is tied to, following ties to their end.

        Parameters
        ----------
        declaration : str
            The declaring flat declaration.
        label : str
            The site's label.

        Returns
        -------
        tuple[str, str]
            The declaration and label of the site it is, itself when untied.
        """
        current = (declaration, label)
        seen = {current}
        table = {
            (tie.declaration, tie.label): (tie.target_declaration, tie.target_label)
            for tie in self.sites
        }
        while current in table:
            current = table[current]
            if current in seen:
                break
            seen.add(current)
        return current

    def owner(self, owner: str) -> str:
        """The declaration whose parameters an owner's are, following ties.

        Parameters
        ----------
        owner : str
            A flat declaration with learned parameters.

        Returns
        -------
        str
            The owner it shares with, itself when untied.
        """
        table = {tie.owner: tie.target for tie in self.owners}
        current = owner
        seen = {current}
        while current in table:
            current = table[current]
            if current in seen:
                break
            seen.add(current)
        return current


class ShareError(SiteError):
    """A ``share`` that does not tie two compatible sites or owners.

    Parameters
    ----------
    message : str
        What does not match, naming both sides.
    statement : ShareDecl
        The ``share`` statement.
    """

    def __init__(self, message: str, statement: ShareDecl) -> None:
        super().__init__(f"line {statement.line}, col {statement.col}: {message}")
        self.statement = statement


def _scrubbed(node: dx.Model) -> str:
    """A node's form without its source positions, for comparing shapes."""

    def scrub(value: object) -> object:
        if isinstance(value, dict):
            return {
                key: scrub(item)
                for key, item in value.items()
                if key not in ("line", "col")
            }
        if isinstance(value, list):
            return [scrub(item) for item in value]
        return value

    return json.dumps(scrub(json.loads(node.model_dump_json())), sort_keys=True)


def _sample_step(program: ProgramDecl, label: str) -> SampleStep | None:
    for step in program.draws:
        if (
            isinstance(step, SampleStep)
            and step.operation == "sample"
            and step.vars == (label,)
        ):
            return step
    return None


def _support(step: SampleStep) -> str:
    """What fixes a draw's type and support: its family, plate, and axes."""
    return json.dumps(
        {
            "family": step.morphism,
            "index": None if step.index is None else _scrubbed(step.index),
            "axes": None if step.axes is None else _scrubbed(step.axes),
        },
        sort_keys=True,
    )


def site_ties(module: Module) -> SiteTies:
    """The sharing a flat program's ``share`` statements declare.

    Each side of a ``share`` is a path, resolved to a flat-program name, of
    a program's sample site (``A.fit.prior``), of a whole program (every
    sample site of it, by label), or of a deduction (its learned
    parameters). Two sample sites are one site only when they are drawn
    from the same family over the same plate and axes, so they have one
    type and one support; two deductions share their parameters only when
    they declare the same productions, so each parameter has one
    counterpart.

    Parameters
    ----------
    module : Module
        The flat program.

    Returns
    -------
    SiteTies
        The ties, in statement order.

    Raises
    ------
    ShareError
        If a path names no program site or deduction, the two sides are of
        different kinds, a site lacks its counterpart, or the counterparts
        differ in type, support, or productions.
    """
    programs = {
        statement.name: statement
        for statement in module.statements
        if isinstance(statement, ProgramDecl)
    }
    deductions = {
        statement.name: statement
        for statement in module.statements
        if isinstance(statement, DeductionDecl)
    }
    names = sorted({*programs, *deductions}, key=len, reverse=True)

    def resolve(path: str, statement: ShareDecl) -> tuple[str, str]:
        for name in names:
            if path == name:
                return name, ""
            if path.startswith(name + MEMBER_SEPARATOR):
                return name, path[len(name) + 1 :]
        raise ShareError(
            f"{source_spelling(path)!r} names no program, program site, or deduction",
            statement,
        )

    sites: list[SiteTie] = []
    owners: list[OwnerTie] = []
    for statement in module.statements:
        if not isinstance(statement, ShareDecl):
            continue
        tied, member = resolve(statement.site, statement)
        target, target_member = resolve(statement.target, statement)
        shown = f"{source_spelling(statement.site)} with {source_spelling(statement.target)}"
        if (tied, member) == (target, target_member):
            raise ShareError(f"cannot share {shown}: a site is itself", statement)
        if tied in deductions or target in deductions:
            if tied not in deductions or target not in deductions:
                raise ShareError(
                    f"cannot share {shown}: one side is a deduction's parameters "
                    "and the other is not",
                    statement,
                )
            if member or target_member:
                raise ShareError(
                    f"cannot share {shown}: a deduction's learned parameters are "
                    "one family indexed by its productions, so they are shared as "
                    f"a whole, as in `share {source_spelling(tied)} with "
                    f"{source_spelling(target)}`",
                    statement,
                )
            if _scrubbed(deductions[tied].with_(name=target)) != _scrubbed(
                deductions[target]
            ):
                raise ShareError(
                    f"cannot share {shown}: the deductions declare different "
                    "productions, so their parameters do not correspond",
                    statement,
                )
            owners.append(OwnerTie(owner=tied, target=target))
            continue
        if bool(member) != bool(target_member):
            raise ShareError(
                f"cannot share {shown}: one side is a site and the other a "
                "whole program",
                statement,
            )
        labels = (
            ((member, target_member),)
            if member
            else tuple(
                (step.vars[0], step.vars[0])
                for step in programs[tied].draws
                if isinstance(step, SampleStep)
                and step.operation == "sample"
                and len(step.vars) == 1
            )
        )
        for label, target_label in labels:
            step = _sample_step(programs[tied], label)
            other = _sample_step(programs[target], target_label)
            if step is None or other is None:
                missing = (
                    f"{source_spelling(tied)}.{label}"
                    if step is None
                    else f"{source_spelling(target)}.{target_label}"
                )
                raise ShareError(
                    f"cannot share {shown}: {missing} is not a sample site", statement
                )
            if _support(step) != _support(other):
                raise ShareError(
                    f"cannot share {shown}: {source_spelling(tied)}.{label} is "
                    f"drawn from {step.morphism} and "
                    f"{source_spelling(target)}.{target_label} from "
                    f"{other.morphism} (or over another plate), so they differ "
                    "in type or support",
                    statement,
                )
            sites.append(
                SiteTie(
                    declaration=tied,
                    label=label,
                    target_declaration=target,
                    target_label=target_label,
                )
            )
    return SiteTies(sites=tuple(sites), owners=tuple(owners))


def _split(flat: str, root: str) -> tuple[str, str]:
    module, local = split_module(flat)
    return (root if module is None else module), local


def _ordinals(declarations: tuple[DeclarationHash, ...]) -> dict[tuple[str, str], int]:
    """Each declaration's ordinal among the declarations sharing its hash."""
    seen: dict[tuple[str, str], int] = {}
    ordinals: dict[tuple[str, str], int] = {}
    for declaration in declarations:
        key = (declaration.kind, declaration.hash)
        ordinals[(declaration.kind, declaration.name)] = seen.get(key, 0)
        seen[key] = seen.get(key, 0) + 1
    return ordinals


def _entry(module: QiecModule, name: str) -> ProgramEntry:
    for entry in module.entries:
        if entry.name == name:
            return entry
    raise SiteError(
        f"no program {name!r}; programs: "
        + ", ".join(entry.name for entry in module.entries)
    )


def _parameter_names(module: QiecModule) -> Iterator[ParameterName]:
    stack: list[object] = [computation.body for computation in module.computations]
    while stack:
        current = stack.pop()
        if isinstance(current, ParameterName):
            yield current
            continue
        if isinstance(current, dx.Model):
            stack.extend(
                getattr(current, field) for field in type(current).__field_specs__
            )
        elif isinstance(current, tuple):
            stack.extend(current)


def _owner_key(hashes: ModuleHashes, owner: str) -> str:
    """The content of a parameter owner: its own declaration's hash.

    An owner of learned parameters (a deduction) is a structure declaration
    identified by content, so its hash survives a rename.
    """
    own = sorted(
        f"{declaration.kind}:{declaration.hash}"
        for declaration in hashes.declarations
        if declaration.name == owner
    )
    if not own:
        raise SiteError(f"no declaration {owner!r} owns the parameters it names")
    members: list[CoreJson] = []
    members.extend(own)
    return tagged_digest("site-owner", members)


class _Identities:
    """Site identities of one checked module."""

    def __init__(self, module: QiecModule) -> None:
        self.hashes = module_hashes(module)
        self.ordinals = _ordinals(self.hashes.declarations)
        owner_keys: dict[str, str] = {}
        owners = sorted({name.owner for name in _parameter_names(module)})
        for owner in owners:
            owner_keys[owner] = _owner_key(self.hashes, owner)
        self.owner_keys = owner_keys
        self.owner_ordinals: dict[str, int] = {}
        counts: dict[str, int] = {}
        for owner in owners:
            key = owner_keys[owner]
            self.owner_ordinals[owner] = counts.get(key, 0)
            counts[key] = counts.get(key, 0) + 1

    def site(self, declaration: str, label: str) -> str:
        found = self.hashes.declaration("entry", declaration)
        if label not in found.names:
            raise SiteError(f"{label!r} is not a site of {declaration!r}")
        return tagged_digest(
            "site",
            {
                "declaration": found.hash,
                "ordinal": self.ordinals[("entry", declaration)],
                "site": found.names.index(label),
            },
        )

    def parameter(self, owner: str, member: str) -> str:
        return tagged_digest(
            "parameter",
            {
                "owner": self.owner_keys[owner],
                "ordinal": self.owner_ordinals[owner],
                "member": member,
            },
        )


def site_table(
    module: QiecModule,
    entry: str,
    *,
    root: str | None = None,
    ties: SiteTies | None = None,
) -> SiteTable:
    """The sites and parameters of one program of a checked module.

    Parameters
    ----------
    module : QiecModule
        The checked module of a flat program.
    entry : str
        The program's flat-program name.
    root : str | None
        The root module's path, which addresses the root's own
        declarations; the checked module's name when omitted.
    ties : SiteTies | None
        Declared sharing; a tied site or parameter takes the identity and
        address of the one it is tied to.

    Returns
    -------
    SiteTable
        The program's sample sites, in step order, then every learned
        parameter of the module, by key.

    Raises
    ------
    SiteError
        If the module has no such program.
    """
    root_path = module.module if root is None else root
    declared = ties or SiteTies()
    identities = _Identities(module)
    program = _entry(module, entry)
    records: list[SiteRecord] = []
    for site in program.sites:
        declaration, label = declared.site(entry, site.name)
        identity = identities.site(declaration, label)
        module_path, local = _split(declaration, root_path)
        records.append(
            SiteRecord(
                address=SiteAddress(module=module_path, declaration=local, label=label),
                kind=site.kind,
                identity=identity,
                key=site.name,
                target=target_identifier(site.name),
            )
        )
    parameters = {name.spelled(): name for name in _parameter_names(module)}
    for key in sorted(parameters):
        name = parameters[key]
        owner = declared.owner(name.owner)
        module_path, local = _split(owner, root_path)
        records.append(
            SiteRecord(
                address=SiteAddress(
                    module=module_path, declaration=local, label=name.member
                ),
                kind="parameter",
                identity=identities.parameter(owner, name.member),
                key=key,
                target=key,
            )
        )
    return SiteTable(entry=entry, sites=tuple(records))


__all__ = [
    "OwnerTie",
    "ShareError",
    "SiteAddress",
    "SiteError",
    "SiteKind",
    "SitePattern",
    "SiteRecord",
    "SiteTable",
    "SiteTie",
    "SiteTies",
    "address_segments",
    "site_table",
    "site_ties",
]
