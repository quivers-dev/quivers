"""The diagnostic the QIEC elaboration raises for a rejected source."""

from __future__ import annotations

from collections.abc import Callable

from quivers.qiec.names import shown_names
from quivers.qiec.phrases import Phrase
from quivers.qiec.types import TypeExpr, as_stored


UNFINISHED_FORM = "qvr-unfinished-form"
"""The code of a form the grammar reads and no construct gives a meaning."""


def unfinished_form(
    form: str, line: int, column: int, file: str = "<source>"
) -> QiecDiagnosticError:
    """The refusal of a form the grammar reads and no construct gives a meaning.

    Parameters
    ----------
    form : str
        The form as written.
    line : int
        Its one-based line.
    column : int
        Its zero-based column.
    file : str
        The file it is written in.

    Returns
    -------
    QiecDiagnosticError
        The refusal, located at the form.
    """
    return QiecDiagnosticError(
        f"`{form}` is read by the grammar and has no meaning yet",
        code=UNFINISHED_FORM,
        file=file,
        line=line,
        column=column,
    )


class QiecDiagnosticError(ValueError):
    """A source-located, stable-code diagnostic from QIEC elaboration.

    Parameters
    ----------
    message : str | Phrase
        What was rejected: text, or a phrase that keeps the names and types
        it mentions so that `written` spells them; a hidden member it
        mentions is reworded (`quivers.qiec.names.shown_names`).
    code : str
        The stable diagnostic code.
    file : str
        The file the source was read from.
    line : int
        The one-based line, or zero when unknown.
    column : int
        The zero-based column.
    program : str | None
        The program whose elaboration raised the diagnostic, when it was
        raised inside a program body; ``None`` for any other declaration.
    expected : TypeExpr | None
        For a rejected type, the type the position requires.
    actual : TypeExpr | None
        For a rejected type, the type the position was given.
    operand : TypeExpr | None
        For a rejected operand, at a position that needs its values or
        operations known, its type.
    concrete_use : bool
        Whether the refusal uses a family a module hides as a concrete
        type, as `quivers.qiec.abstract_families.concrete_use` decides
        from the types above.
    """

    def __init__(
        self,
        message: str | Phrase,
        *,
        code: str,
        file: str,
        line: int = 0,
        column: int = 0,
        program: str | None = None,
        expected: TypeExpr | None = None,
        actual: TypeExpr | None = None,
        operand: TypeExpr | None = None,
        concrete_use: bool = False,
    ) -> None:
        self.phrase = message if isinstance(message, Phrase) else None
        self.message = shown_names(
            message if isinstance(message, str) else message.render()
        )
        self.code = code
        self.file = file
        self.line = line
        self.column = column
        self.program = program
        self.expected = expected
        self.actual = actual
        self.operand = operand
        self.concrete_use = concrete_use
        location = f"{file}:{line}:{column}" if line else file
        super().__init__(f"{location}: [{code}] {self.message}")

    def written(self, spell: Callable[[str], str] = as_stored) -> str:
        """The message with each name it mentions written by a spelling.

        Parameters
        ----------
        spell : Callable[[str], str]
            How a stored name is written; the name as stored by default.

        Returns
        -------
        str
            The message; a message given as text has no mentions to spell
            and is returned as it is.
        """
        if self.phrase is None:
            return self.message
        return shown_names(self.phrase.render(spell))


__all__ = ["QiecDiagnosticError"]
