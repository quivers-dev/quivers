"""AST nodes of ``judgment`` declarations.

A judgment declares a moded relation over the terms of a signature and
the rules that derive it; see `quivers.structural.theories.judgments` for its
readings.
"""

from typing import Literal


from quivers._values import SettledModel
from quivers.dsl.ast_nodes._shared import OptionEntry, Statement
from quivers.structural.patterns import PatternSyntax


class JudgmentArgumentDecl(SettledModel):
    """One argument of a judgment: ``ctx : Context[Type] in``.

    Parameters
    ----------
    name : str
        The argument's name.
    sort : str
        Its sort, or ``Context`` for a context.
    argument : str or None
        The entry sort of a context, ``None`` otherwise.
    mode : str
        ``"in"`` or ``"out"``.
    """

    name: str
    sort: str
    argument: str | None = None
    mode: Literal["in", "out"]


class JudgmentRuleDecl(SettledModel):
    """A rule ``rule name[a, b] : P_1, ..., P_n |- C #[...]``.

    Parameters
    ----------
    name : str
        The rule's name.
    schematic : tuple of str
        The variables fresh at each use.
    premises : tuple of PatternSyntax
        The premises as written.
    conclusion : PatternSyntax
        The conclusion as written.
    options : tuple of OptionEntry
        The trailing pragma's entries, such as ``weight``.
    line, col : int
        The source position.
    """

    name: str
    schematic: tuple[str, ...] = ()
    premises: tuple[PatternSyntax, ...] = ()
    conclusion: PatternSyntax
    options: tuple[OptionEntry, ...] = ()
    line: int = 0
    col: int = 0


class JudgmentDecl(Statement):
    """``judgment NAME(arguments) [options]`` with its rules.

    Parameters
    ----------
    name : str
        The judgment's name.
    arguments : tuple of JudgmentArgumentDecl
        Its moded arguments.
    rules : tuple of JudgmentRuleDecl
        Its rules.
    options : tuple of OptionEntry
        Its options.
    docs : tuple of str
        Its doc comment lines.
    line, col : int
        The source position.
    """

    name: str
    arguments: tuple[JudgmentArgumentDecl, ...] = ()
    rules: tuple[JudgmentRuleDecl, ...] = ()
    options: tuple[OptionEntry, ...] = ()
    docs: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["judgment_decl"] = "judgment_decl"


__all__ = ["JudgmentArgumentDecl", "JudgmentDecl", "JudgmentRuleDecl"]
