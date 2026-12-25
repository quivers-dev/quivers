"""The refusal every experiment operation raises."""

from __future__ import annotations

from typing import Literal

type ExperimentErrorCode = Literal[
    "experiment-unknown",
    "experiment-entry",
    "experiment-name",
    "experiment-data-pin",
    "experiment-data-read",
    "experiment-lock",
    "experiment-method",
    "experiment-option",
    "experiment-handler",
    "experiment-binding",
    "experiment-link",
    "experiment-learning",
    "experiment-reference",
    "experiment-check",
    "experiment-record",
    "experiment-upstream",
    "experiment-report",
    "experiment-null",
    "experiment-evidence",
    "qiec-hole",
    "evidence-missing",
    "evidence-stale",
    "evidence-corrupt",
]
"""What an experiment refusal is about."""


class ExperimentError(ValueError):
    """An experiment that cannot be planned, run, exported, or checked.

    Parameters
    ----------
    code : ExperimentErrorCode
        What the refusal is about.
    message : str
        What is wrong and what to write instead.
    file : str
        The file the refusal is located in, or empty.
    line : int
        The 1-based line, or 0 when unlocated.
    column : int
        The 0-based column.
    """

    def __init__(
        self,
        code: ExperimentErrorCode,
        message: str,
        *,
        file: str = "",
        line: int = 0,
        column: int = 0,
    ) -> None:
        self.code: ExperimentErrorCode = code
        self.message = message
        self.file = file
        self.line = line
        self.column = column
        location = file
        if line:
            location += f":{line}:{column}"
        super().__init__(f"{location}: {message}" if location else message)

    def with_message(self, message: str) -> ExperimentError:
        """This refusal with another message, at the same place.

        Parameters
        ----------
        message : str
            The message.

        Returns
        -------
        ExperimentError
            The refusal.
        """
        return ExperimentError(
            self.code, message, file=self.file, line=self.line, column=self.column
        )


__all__ = ["ExperimentError", "ExperimentErrorCode"]
