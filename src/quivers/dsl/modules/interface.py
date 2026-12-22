"""The public interface of a module.

A module is a triple of its identity, its interface, and its body. The
interface lists the names an importer sees: each exported declaration and
each re-exported name, with the identity of the module that defines it.
Importing is an inclusion of interfaces that keeps that identity, so a
declaration reached along two import paths is one declaration.

An interface depends on its module's body only through what the module
exports, so it is the artifact incremental builds key on: an edit to a
private body leaves every importer's view unchanged.
"""

from __future__ import annotations

from quivers.qiec.digests import digest_bytes
import json

import didactic.api as dx

from quivers.dsl.modules.identity import ModuleIdentity, module_display


class InterfaceEntry(dx.Model):
    """One public name of a module.

    Attributes
    ----------
    name : str
        The name importers use.
    origin : ModuleIdentity
        The module that declares it.
    origin_name : str
        Its name in that module.
    kinds : tuple[str, ...]
        The declaration kinds of the name (``family``, ``computation``...).
    signature : str
        The declaring source line of each declaration, for documentation.
    docs : tuple[str, ...]
        The declaration's doc-comment lines, once per declaring statement.
    declared_with : str
        The name a declaration that declares several names is known by,
        when it is not this one: ``List`` for its constructor ``Cons``, the
        syntax ``Lambda`` for its constructor ``App``. Empty for the head of
        a declaration.
    """

    name: str
    origin: ModuleIdentity
    origin_name: str
    kinds: tuple[str, ...] = ()
    signature: str = ""
    docs: tuple[str, ...] = ()
    declared_with: str = ""


class WithheldName(dx.Model):
    """A name a module seen through its signature does not export, and why.

    Attributes
    ----------
    name : str
        The name.
    reason : str
        Why the signature does not provide it, and what would.
    """

    name: str
    reason: str


class ModuleInterface(dx.Model):
    """What importers of a module see.

    Attributes
    ----------
    identity : ModuleIdentity
        The module.
    entries : tuple[InterfaceEntry, ...]
        The public names, sorted by name.
    dependencies : tuple[ModuleIdentity, ...]
        The modules it imports directly, in import order.
    withheld : tuple[WithheldName, ...]
        For a module known only by a signature, the names the signature
        could provide and does not, each with the reason.
    """

    identity: ModuleIdentity
    entries: tuple[InterfaceEntry, ...] = ()
    dependencies: tuple[ModuleIdentity, ...] = ()
    withheld: tuple[WithheldName, ...] = ()

    def get(self, name: str) -> InterfaceEntry | None:
        """The entry for a public name.

        Parameters
        ----------
        name : str
            The name.

        Returns
        -------
        InterfaceEntry | None
            The entry, or ``None`` when the name is not public.
        """
        for entry in self.entries:
            if entry.name == name:
                return entry
        return None

    def item_named(
        self, path: tuple[str, ...]
    ) -> tuple[str, InterfaceEntry | WithheldName | None]:
        """The item a member path names: the longest prefix the interface states.

        An item may itself be a member path (``W.plus``), so the longest
        prefix of ``path`` that is a public name or a withheld one is the
        item named, and a withheld name longer than every public prefix
        (``Certificate.search`` under a bound whose semiring is not
        Boolean) is what the path names.

        Parameters
        ----------
        path : tuple[str, ...]
            The segments written after the module, at least one.

        Returns
        -------
        tuple[str, InterfaceEntry | WithheldName | None]
            The name read and its entry, or the withheld name with its
            reason, or the first segment and ``None`` when no prefix is
            stated.
        """
        for end in range(len(path), 0, -1):
            name = ".".join(path[:end])
            entry = self.get(name)
            if entry is not None:
                return name, entry
            for item in self.withheld:
                if item.name == name:
                    return name, item
        return path[0], None

    def names(self) -> tuple[str, ...]:
        """The public names.

        Returns
        -------
        tuple[str, ...]
            The names, sorted.
        """
        return tuple(entry.name for entry in self.entries)

    def is_reexport(self, entry: InterfaceEntry) -> bool:
        """Whether an entry is defined by another module.

        Parameters
        ----------
        entry : InterfaceEntry
            One of this interface's entries.

        Returns
        -------
        bool
            Whether its origin differs from this module.
        """
        return entry.origin != self.identity

    def to_artifact(self) -> bytes:
        """The interface as a canonical JSON document.

        Returns
        -------
        bytes
            UTF-8 JSON with sorted keys and no insignificant whitespace,
            identical for equal interfaces.
        """
        payload = {
            "module": module_display(self.identity),
            "identity": json.loads(self.identity.model_dump_json()),
            "dependencies": [module_display(item) for item in self.dependencies],
            "entries": [
                {
                    "name": entry.name,
                    "origin": module_display(entry.origin),
                    "origin_name": entry.origin_name,
                    "kinds": list(entry.kinds),
                    "signature": entry.signature,
                    "docs": list(entry.docs),
                    "declared_with": entry.declared_with,
                }
                for entry in self.entries
            ],
        }
        return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )

    def digest(self) -> str:
        """The SHA-256 digest of `to_artifact`.

        Returns
        -------
        str
            The hex digest.
        """
        return digest_bytes(self.to_artifact())


__all__ = ["InterfaceEntry", "ModuleInterface", "WithheldName"]
