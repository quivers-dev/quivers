"""The source text a parsed module was read from.

Interpreting a module graph reads each module's parse tree and the names
written in it, and a `Module` holds neither. `parse` records the text a
module comes from here, beside the module: the record takes no part in its
equality, hash, digests, copies or pickles, and a module made from another by
changing a field has none, so a recorded text is always the text of the module
it is recorded for.
"""

from __future__ import annotations

import weakref

import didactic.api as dx

from quivers.dsl.ast_nodes import Module


class SourceText(dx.Model):
    """A module's source, as it was parsed.

    Attributes
    ----------
    text : str
        The text.
    label : str
        The path or label its diagnostics name.
    """

    text: str
    label: str


_SOURCES: dict[int, tuple[weakref.ref[Module], SourceText]] = {}
"""Each live parsed module's text, by the module's identity.

Two equal modules are two entries: a table keyed by equality would drop the
text of both when the first of them is collected."""


def record_source(module: Module, source: SourceText) -> None:
    """Record the text a module was parsed from, for as long as it lives.

    Parameters
    ----------
    module : Module
        The module.
    source : SourceText
        Its text.
    """
    key = id(module)

    def forget(
        reference: weakref.ref[Module],
        key: int = key,
        sources: dict[int, tuple[weakref.ref[Module], SourceText]] = _SOURCES,
    ) -> None:
        """Drop the entry of a collected module, unless already replaced.

        Parameters
        ----------
        reference : weakref.ref[Module]
            The dead reference.
        key : int
            The identity it was stored under.
        sources : dict
            The table, bound when the entry is made, since module globals
            may already be gone when Python shuts down.
        """
        current = sources.get(key)
        if current is not None and current[0] is reference:
            del sources[key]

    _SOURCES[key] = (weakref.ref(module, forget), source)


def source_of(module: Module) -> SourceText | None:
    """The text a module was parsed from.

    Parameters
    ----------
    module : Module
        The module.

    Returns
    -------
    SourceText | None
        The text, or ``None`` for a module `parse` did not return, such as
        one built or changed by a program.
    """
    entry = _SOURCES.get(id(module))
    if entry is None or entry[0]() is not module:
        return None
    return entry[1]


__all__ = ["SourceText", "record_source", "source_of"]
