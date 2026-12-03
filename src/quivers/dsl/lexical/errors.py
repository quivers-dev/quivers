"""The refusal every step of lexicon expansion raises."""

from __future__ import annotations


class LexicalError(ValueError):
    """A deduction's lexicon, category sets, or refinement cannot be expanded.

    Parameters
    ----------
    message : str
        What is wrong, naming the declaration and the property it lacks.
    line : int
        The 1-based source line, or 0 when unknown.
    col : int
        The 0-based source column, or 0 when unknown.
    """

    code = "qiec-lexicon"
    """The diagnostic code every lexicon refusal carries."""

    def __init__(self, message: str, line: int = 0, col: int = 0) -> None:
        super().__init__(message)
        self.message = message
        self.line = line
        self.col = col


__all__ = ["LexicalError"]
