"""AST nodes of the in-language test declarations.

A ``test``, a ``property``, and an ``example`` each declare a body of steps:
``let`` bindings and ``expect`` assertions. Their terms are let expressions
(`LetExprNode`), in which a call to a computation or program of the module
runs it. A property quantifies its body over typed binders. The parser keeps
these declarations apart from the module's other statements
(`Module.tests`), so the code a test checks never contains it.
"""

from __future__ import annotations

from typing import Literal

import didactic.api as dx

from quivers._values import SettledModel
from quivers.dsl.ast_nodes._shared import OptionEntry
from quivers.dsl.ast_nodes.let_expressions import LetExprNode
from quivers.dsl.ast_nodes.qiec import QiecTypeExpr


class TestStep(dx.TaggedUnion, SettledModel, discriminator="kind"):
    """Sum of the steps of a test body."""

    __test__ = False


class TestLet(TestStep):
    """Bind a name to a term's value for the rest of the body.

    Parameters
    ----------
    name
        The bound name.
    value
        The term.
    line
        The 1-based source line.
    col
        The 0-based source column.
    kind
        The discriminator; always ``"test_let"``.
    """

    name: str
    value: LetExprNode
    line: int = 0
    col: int = 0
    kind: Literal["test_let"] = "test_let"


class TestExpect(TestStep):
    """Assert that a term is true.

    A term that is a comparison is checked as a relation between its two
    sides, which the report states when it fails.

    Parameters
    ----------
    subject
        The asserted term.
    exact
        Whether it was written ``exactly``: an equality of reals that must
        hold with no rounding.
    tolerance
        For ``within``, the largest absolute difference an equality of
        reals admits, pinned here in the source; ``None`` otherwise.
    line
        The 1-based source line.
    col
        The 0-based source column.
    kind
        The discriminator; always ``"test_expect"``.
    """

    subject: LetExprNode
    exact: bool = False
    tolerance: LetExprNode | None = None
    line: int = 0
    col: int = 0
    kind: Literal["test_expect"] = "test_expect"


class TestBinder(SettledModel):
    """One quantified variable of a property.

    Parameters
    ----------
    name
        The variable.
    type
        Its type.
    domain
        The values it ranges over when listed with ``in [...]``; empty
        when it ranges over its whole type.
    line
        The 1-based source line.
    col
        The 0-based source column.
    """

    __test__ = False

    name: str
    type: QiecTypeExpr
    domain: tuple[LetExprNode, ...] = ()
    line: int = 0
    col: int = 0


type TestKind = Literal["test", "property", "example"]
"""What declared a test body."""


class TestInstance(SettledModel):
    """The application of a functor that a test of the functor's body runs at.

    Parameters
    ----------
    application
        The applied module, as the tested file names it from its top level.
    file
        The file that declares the test.
    line
        The 1-based line of the application, in the tested file.
    col
        The 0-based column of the application.
    flat_line
        The line the test has in the flat program, whose scope writes the
        names its reports mention.
    """

    __test__ = False

    application: str
    file: str
    line: int = 0
    col: int = 0
    flat_line: int = 0


class TestDecl(SettledModel):
    """A ``test``, ``property``, or ``example`` declaration.

    Parameters
    ----------
    kind
        Which keyword declared it.
    name
        Its title.
    steps
        The body.
    binders
        A property's quantified variables; empty otherwise.
    options
        The declaration's pinned options (``numbers``, ``cases``,
        ``seed``, ``size``, ``limit``).
    subject
        For an example written in a declaration's doc comment, the name
        of that declaration; ``""`` otherwise.
    docs
        The declaration's own doc comment lines.
    instance
        For a test of a functor's body, the application it runs at; its
        ``name`` then starts with the application's.
    line
        The 1-based source line.
    col
        The 0-based source column.
    """

    __test__ = False

    kind: TestKind
    name: str
    steps: tuple[TestStep, ...]
    binders: tuple[TestBinder, ...] = ()
    options: tuple[OptionEntry, ...] = ()
    subject: str = ""
    docs: tuple[str, ...] = ()
    instance: TestInstance | None = None
    line: int = 0
    col: int = 0


__all__ = [
    "TestBinder",
    "TestDecl",
    "TestExpect",
    "TestInstance",
    "TestKind",
    "TestLet",
    "TestStep",
]
