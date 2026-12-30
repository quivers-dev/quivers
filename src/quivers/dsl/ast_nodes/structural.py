"""Structural-compression helper AST nodes.

These are the non-Statement support models used by
`SyntaxDecl`, `EncoderDecl`, `DecoderDecl`, and
`LossDecl`. The four Statement subclasses themselves live in
``declarations.py`` because they participate in the top-level
`Statement` tagged union.
"""

from typing import Literal


from quivers._values import SettledModel
from quivers.dsl.ast_nodes._shared import OptionEntry
from quivers.dsl.ast_nodes.let_expressions import LetExprNode
from quivers.structural.patterns import PatternSyntax


class SortVocabLiteral(SettledModel):
    """One entry of a data sort's closed vocabulary.

    The literal carries its surface text plus a tag so the compiler
    can decode each entry into the canonical Python value the
    runtime stores in `Sort.vocab` (``str``, ``int``, or
    ``float``).
    """

    kind: Literal["string", "integer", "float"]
    text: str


class SortDecl(SettledModel):
    """One sort within a signature.

    `kind` is one of ``"object"``, ``"index"``, ``"data"``. The
    surface form moves ``dim`` and ``vocab`` into the unified
    option block: ``s : data [dim=16, vocab=["a", "b"]]``. The
    compiler reads them back out of ``options`` at elaboration time.
    ``extends`` is the inherited sort whose constructors the sort has
    besides its own, as in ``Quantified : object extends Formula``.
    """

    name: str
    kind: Literal["object", "index", "data"]
    extends: str | None = None
    options: tuple[OptionEntry, ...] = ()
    line: int = 0
    col: int = 0


class BoundVariableDecl(SettledModel):
    """A variable an argument binds: ``x : Term`` or ``x : Term : ty``.

    ``name`` is a display name; references inside the argument are by
    de Bruijn index. ``annotation`` names an earlier unbound argument by
    its label; the encoder and decoder initialize the variable from it.
    """

    name: str
    sort: str
    annotation: str | None = None


class ArgumentDecl(SettledModel):
    """One argument of a constructor and its binding arity.

    ``Term`` is an unbound argument, ``(ty : Type)`` an unbound argument
    labeled ``ty``, and ``(x : Term).Term`` an argument of sort ``Term``
    that binds ``x``. ``written`` is the sort's spelling when name
    resolution read it as a type of the module's scope: a sort the syntax
    inherits takes the name first (`quivers.dsl.syntax_extension`).
    """

    sort: str
    binds: tuple[BoundVariableDecl, ...] = ()
    label: str | None = None
    written: str | None = None


class ConstructorDecl(SettledModel):
    """A typed operation ``name : a_1, ..., a_n -> s`` in a signature.

    Each argument ``a_i`` carries its sort and the variables it binds.
    ``copies`` is the name, in the syntax's own module, of the inherited
    constructor that a constructor of an extending sort is the copy of; no
    source writes it.
    """

    name: str
    arguments: tuple[ArgumentDecl, ...] = ()
    codomain: str
    copies: str | None = None
    line: int = 0
    col: int = 0

    @property
    def member(self) -> str:
        """The name of the constructor of its sort's family.

        Returns
        -------
        str
            The inherited constructor's for a copy, and its own otherwise.
        """
        return self.copies or self.name

    @property
    def domain(self) -> tuple[str, ...]:
        """The sort of each argument.

        Returns
        -------
        tuple of str
            The sorts, in order.
        """
        return tuple(argument.sort for argument in self.arguments)


class EquationDecl(SettledModel):
    """One equation of a signature: ``name : lhs = rhs`` or ``lhs ~> rhs``.

    The sides are written second-order terms whose names are resolved
    against the signature when the theory is checked. ``copies`` names the
    inherited equation that an equation of an extending sort is the image
    of; no source writes it.
    """

    name: str
    left: PatternSyntax
    right: PatternSyntax
    oriented: bool = False
    copies: str | None = None
    line: int = 0
    col: int = 0


class VertexKindDecl(SettledModel):
    """A vertex kind in a graph-shaped signature.

    Like `SortDecl`, the surface threads ``dim`` and any
    other modifier through the unified option block.
    """

    name: str
    kind: Literal["object", "index", "data"]
    options: tuple[OptionEntry, ...] = ()
    line: int = 0
    col: int = 0


class EdgeKindDecl(SettledModel):
    """An edge kind in a graph-shaped signature.

    ``directed`` is True for ``src -> tgt``, False for ``src -- tgt``.
    """

    name: str
    src: str
    tgt: str
    directed: bool = True
    line: int = 0
    col: int = 0


class SortDim(SettledModel):
    """A `(sort, dim)` association declared in a encoder/decoder."""

    sort: str
    dim: int


class EncoderVarInit(SettledModel):
    """One `var_init <var_sort> [from <annot_sort> [as <name>]]` rule.

    ``annot_sort=None`` is the unannotated-binder case (no type
    annotation; the body sees no extra arg).  When ``annot_sort`` is
    set, ``ty`` is the body's parameter name bound to the annotation
    embedding.
    """

    var_sort: str
    annot_sort: str | None = None
    ty: str | None = None
    body: LetExprNode
    line: int = 0
    col: int = 0


class EncoderRule(SettledModel):
    """A per-operation encoder function.

    The body is a let-expression evaluated in an environment where the
    constructor arguments (as named in ``args``) are bound to child
    vectors, plus framework-supplied helpers (``ctx`` for binder
    contexts, ``state``/``prefix`` for recurrent / attention shapes).

    ``mode`` selects sequence sugar:

    * ``"plain"`` for direct algebra-hom rule (default).
    * ``"recurrent"`` for left-fold, ``state`` carries the accumulator.
    * ``"attention"`` for ``prefix`` carries the running list of prior
      compressed children.
    """

    op: str
    args: tuple[str, ...]
    body: LetExprNode
    mode: Literal["plain", "recurrent", "attention"] = "plain"
    state_var: str | None = None
    prefix_var: str | None = None
    line: int = 0
    col: int = 0


class EncoderInitRule(SettledModel):
    """Graph-signature initializer: maps vertex `data` payloads to
    initial vertex embeddings before message passing."""

    kind: str
    arg: str
    body: LetExprNode
    line: int = 0
    col: int = 0


class EncoderMessageRule(SettledModel):
    """Graph-signature message: maps a `(src, tgt)` pair on an edge
    kind to a message vector."""

    edge_kind: str
    src: str
    tgt: str
    body: LetExprNode
    line: int = 0
    col: int = 0


class EncoderUpdateRule(SettledModel):
    """Graph-signature update: maps `(self_embed, aggregated_msgs)`
    to the next vertex embedding, per vertex kind."""

    vertex_kind: str
    self_var: str
    msgs_var: str
    body: LetExprNode
    line: int = 0
    col: int = 0


__all__ = [
    "SortVocabLiteral",
    "SortDecl",
    "BoundVariableDecl",
    "ArgumentDecl",
    "ConstructorDecl",
    "EquationDecl",
    "VertexKindDecl",
    "EdgeKindDecl",
    "SortDim",
    "EncoderVarInit",
    "EncoderRule",
    "EncoderInitRule",
    "EncoderMessageRule",
    "EncoderUpdateRule",
]
