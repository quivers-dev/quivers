"""What the units of a migration run find out about each other's files.

A run migrates a file before the files that import it, and each unit reads
only the files its own programs load. Some rewrites need more: what a
library's declaration means may be fixed by a deduction in a file that
imports it. `RunFindings` carries such facts through one run:

* a unit that finds a fact about another unit's file requires it
  (`RunFindings.require`). The run then migrates that file again, with
  every unit that read it, and the file's own migration reads the fact
  (`RunFindings.required`);
* a unit that cannot decide a site from what it reads asks about it
  (`RunFindings.ask`), and a unit that decides it answers
  (`RunFindings.answer`). A question nobody answered by the end of the run
  refuses the run at the site, and an answered one is noted there, so no
  site is left as written without a word.

Facts are only ever added, and a file has finitely many, so a run that
migrates files again reaches an end. A unit migrated outside a run is a
run of its own (`run_findings`).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

from quivers._values import ValueModel
from quivers.cli.migrations._unit import FileMigrationError, MigrationNote

type Fact = tuple[str, ...]
"""A fact about a file, in words that rewriting the file does not change."""


class Question(ValueModel):
    """A site one unit cannot decide and another may.

    Parameters
    ----------
    site : Fact
        What the question is about. A question asked again of the same site
        replaces the earlier one.
    subject : Fact
        What a unit decides when it answers; it may answer several sites.
    path : str
        The file of the site.
    line : int
        Its 1-based line.
    column : int
        Its 1-based character column.
    unanswered : str
        The refusal when no unit of the run answers.
    answered : str
        The note when one does.
    """

    site: tuple[str, ...]
    subject: tuple[str, ...]
    path: str
    line: int
    column: int
    unanswered: str
    answered: str


def file_of(path: str) -> Path:
    """The file on disk a unit's file is, or is a block of.

    Parameters
    ----------
    path : str
        The file as the unit names it, or as a program's source map does.

    Returns
    -------
    Path
        The resolved path, without the ``#block`` that marks the blocks of a
        Markdown file.
    """
    return Path(path.split("#", 1)[0]).resolve(strict=False)


class RunFindings:
    """The facts, questions and answers of one migration run.

    Parameters
    ----------
    reopen : Callable[[frozenset[Path]], None] | None
        Called with the files a unit states new facts about. A run
        abandons the calling unit there, by raising, when it can migrate
        one of them again; when it cannot, the call returns and the files
        keep the reading their own text states.
    """

    def __init__(self, reopen: Callable[[frozenset[Path]], None] | None = None) -> None:
        self._reopen = reopen
        self._facts: dict[Path, set[Fact]] = {}
        self._questions: dict[Path, dict[Fact, Question]] = {}
        self._answers: set[Fact] = set()

    def require(self, facts: Iterable[tuple[str, Fact]]) -> None:
        """State facts other units' files are to be migrated under.

        Parameters
        ----------
        facts : Iterable[tuple[str, Fact]]
            Each file and a fact about it.
        """
        reopened: set[Path] = set()
        for file, fact in facts:
            path = file_of(file)
            known = self._facts.setdefault(path, set())
            if fact not in known:
                known.add(fact)
                reopened.add(path)
        if reopened and self._reopen is not None:
            self._reopen(frozenset(reopened))

    def required(self, file: str) -> frozenset[Fact]:
        """The facts other units require of a file.

        Parameters
        ----------
        file : str
            The file.

        Returns
        -------
        frozenset[Fact]
            The facts stated so far.
        """
        return frozenset(self._facts.get(file_of(file), ()))

    def ask(self, question: Question) -> None:
        """Ask about a site the unit at hand does not decide.

        Parameters
        ----------
        question : Question
            The question.
        """
        self._questions.setdefault(file_of(question.path), {})[question.site] = question

    def answer(self, subject: Fact) -> None:
        """Answer the questions of a subject, asked before or after.

        Parameters
        ----------
        subject : Fact
            The subject.
        """
        self._answers.add(subject)

    def forget(self, files: Iterable[Path]) -> None:
        """Drop the questions of files whose migration starts again.

        Parameters
        ----------
        files : Iterable[Path]
            The files.
        """
        for file in files:
            self._questions.pop(file.resolve(strict=False), None)

    def settle(
        self, written: Callable[[Path], bool] | None = None
    ) -> tuple[MigrationNote, ...]:
        """Refuse the unanswered questions, and note the answered ones.

        Parameters
        ----------
        written : Callable[[Path], bool] | None
            Whether the run writes a file. A file it only reads leaves
            nothing behind, so its questions are dropped; without this
            every file is written.

        Returns
        -------
        tuple[MigrationNote, ...]
            One note per answered question.

        Raises
        ------
        FileMigrationError
            If a question of a written file has no answer. It names the
            first such file and every open question of that file.
        """
        notes: list[MigrationNote] = []
        for file, asked in self._questions.items():
            if written is not None and not written(file):
                continue
            questions = tuple(asked.values())
            refused = [item for item in questions if item.subject not in self._answers]
            if refused:
                raise FileMigrationError(
                    refused[0].path,
                    "; and ".join(
                        f"line {item.line}, column {item.column}: {item.unanswered}"
                        for item in refused
                    ),
                )
            notes.extend(
                MigrationNote(
                    path=item.path,
                    line=item.line,
                    column=item.column,
                    message=item.answered,
                )
                for item in questions
            )
        return tuple(notes)


_FINDINGS: ContextVar[RunFindings | None] = ContextVar(
    "quivers_migration_findings", default=None
)
"""The findings of the enclosing run, if any."""


@contextmanager
def findings_of_run(findings: RunFindings) -> Iterator[None]:
    """Give the units migrated in the scope one run's findings.

    Parameters
    ----------
    findings : RunFindings
        The findings. The run settles them itself.

    Yields
    ------
    None
        Control.
    """
    token = _FINDINGS.set(findings)
    try:
        yield
    finally:
        _FINDINGS.reset(token)


@contextmanager
def run_findings(notes: list[MigrationNote]) -> Iterator[RunFindings]:
    """The enclosing run's findings, or those of a run of one unit.

    Parameters
    ----------
    notes : list[MigrationNote]
        Where the notes of a run of one unit are appended when it ends; an
        enclosing run keeps its own.

    Yields
    ------
    RunFindings
        The findings.

    Raises
    ------
    FileMigrationError
        If there is no enclosing run and the unit leaves a question
        unanswered.
    """
    enclosing = _FINDINGS.get()
    if enclosing is not None:
        yield enclosing
        return
    own = RunFindings()
    with findings_of_run(own):
        yield own
    notes.extend(own.settle())


__all__ = [
    "Fact",
    "Question",
    "RunFindings",
    "file_of",
    "findings_of_run",
    "run_findings",
]
