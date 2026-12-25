"""Diagnostics of the module system.

Every refusal of loading or name resolution is a `ModuleError` carrying a
stable code, the location of the offending token, and, where the refusal
has one, the near-miss names the author may have meant.
"""

from __future__ import annotations

from difflib import get_close_matches
from collections.abc import Iterable
from typing import Literal

import didactic.api as dx

type ModuleErrorCode = Literal[
    "module-unknown",
    "module-cycle",
    "module-ambiguous-path",
    "module-alias-clash",
    "name-unknown",
    "name-private",
    "name-ambiguous",
    "name-not-imported",
    "export-unknown",
    "export-clash",
    "export-expression",
    "open-unknown",
    "signature-mismatch",
    "signature-item",
    "sharing-mismatch",
    "module-abstraction",
    "module-application",
    "module-recursion",
    "implicit-ambiguous",
    "implicit-missing",
    "hole-conflict",
    "hole-signature",
    "hole-unfilled",
    "link-unknown-hole",
    "link-conflict",
    "link-recursion",
    "syntax-extension",
]
"""The codes a module diagnostic carries."""


class SourceLocation(dx.Model):
    """A position in one module's source.

    Attributes
    ----------
    file : str
        The file (or label) of the module's source.
    line : int
        The 1-based line.
    column : int
        The 0-based column.
    """

    file: str
    line: int = 0
    column: int = 0

    def render(self) -> str:
        """``file:line:column``.

        Returns
        -------
        str
            The location as editors and compilers print it.
        """
        return f"{self.file}:{self.line}:{self.column}"


class ModuleDiagnostic(dx.Model):
    """One refusal of the module system.

    Attributes
    ----------
    code : ModuleErrorCode
        The stable code.
    message : str
        The description, without the location.
    location : SourceLocation
        Where the offending token is.
    suggestions : tuple[str, ...]
        Near-miss names, best first.
    related : tuple[SourceLocation, ...]
        Further locations the message refers to, in order (the imports
        along a cycle, the two sources of an ambiguous name).
    """

    code: ModuleErrorCode
    message: str
    location: SourceLocation
    suggestions: tuple[str, ...] = ()
    related: tuple[SourceLocation, ...] = ()

    def render(self) -> str:
        """The diagnostic as one line.

        Returns
        -------
        str
            ``file:line:col: error[code]: message; did you mean ...?``.
        """
        text = f"{self.location.render()}: error[{self.code}]: {self.message}"
        if self.suggestions:
            text += (
                "; did you mean "
                + " or ".join(repr(name) for name in self.suggestions)
                + "?"
            )
        return text


class ModuleError(Exception):
    """Raised when the module graph does not load or a name does not resolve.

    Parameters
    ----------
    diagnostic : ModuleDiagnostic
        The structured diagnostic.

    Attributes
    ----------
    diagnostic : ModuleDiagnostic
        The structured diagnostic.
    """

    def __init__(self, diagnostic: ModuleDiagnostic) -> None:
        self.diagnostic = diagnostic
        super().__init__(diagnostic.render())

    @property
    def code(self) -> ModuleErrorCode:
        """The diagnostic's code.

        Returns
        -------
        ModuleErrorCode
            The stable code.
        """
        return self.diagnostic.code


def near_misses(
    name: str, candidates: Iterable[str], *, limit: int = 3
) -> tuple[str, ...]:
    """The candidates closest to a misspelled name.

    Parameters
    ----------
    name : str
        The name as written.
    candidates : Iterable[str]
        The names that would have resolved.
    limit : int
        The most suggestions to return.

    Returns
    -------
    tuple[str, ...]
        Close candidates, best first.
    """
    return tuple(get_close_matches(name, sorted(set(candidates)), n=limit, cutoff=0.6))


def module_error(
    code: ModuleErrorCode,
    message: str,
    location: SourceLocation,
    *,
    suggestions: tuple[str, ...] = (),
    related: tuple[SourceLocation, ...] = (),
) -> ModuleError:
    """Build a `ModuleError`.

    Parameters
    ----------
    code : ModuleErrorCode
        The stable code.
    message : str
        The description.
    location : SourceLocation
        The offending token's location.
    suggestions : tuple[str, ...]
        Near-miss names.
    related : tuple[SourceLocation, ...]
        Further locations.

    Returns
    -------
    ModuleError
        The error, ready to raise.
    """
    return ModuleError(
        ModuleDiagnostic(
            code=code,
            message=message,
            location=location,
            suggestions=suggestions,
            related=related,
        )
    )


__all__ = [
    "ModuleDiagnostic",
    "ModuleError",
    "ModuleErrorCode",
    "SourceLocation",
    "module_error",
    "near_misses",
]
