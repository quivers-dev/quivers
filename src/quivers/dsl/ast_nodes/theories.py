"""AST nodes of ``theory``, ``view``, and ``model`` declarations.

A theory declares a presentation (sorts, operations, equations, and
rules) together with the theories it includes; a view maps one theory
into another; a model interprets a theory's sorts and operations by QIEC
types and computations. `quivers.dsl.theories` elaborates them through
panproto's theory engine.
"""

from typing import Literal

import didactic.api as dx

from quivers._values import SettledModel
from quivers.dsl.ast_nodes._shared import OpenedName, OptionEntry, Statement
from quivers.dsl.ast_nodes.structural import EquationDecl
from quivers.structural.patterns import PatternSyntax


class TheoryExpr(dx.TaggedUnion, SettledModel, discriminator="form"):
    """Sum of the theory expressions of the module algebra."""


class TheoryRef(TheoryExpr):
    """A theory named by its declaration.

    Parameters
    ----------
    name : str
        The theory's name.
    line, col : int
        The source position.
    """

    name: str
    line: int = 0
    col: int = 0
    form: Literal["theory_ref"] = "theory_ref"


class TheoryArgument(SettledModel):
    """One argument ``P := X via v`` of a generic theory's instantiation.

    Parameters
    ----------
    parameter : str
        The parameter of the generic theory.
    theory : str
        The actual theory.
    view : str or None
        The fitting view from the parameter's theory to ``theory``, or
        ``None`` when ``theory`` includes the parameter's theory.
    line, col : int
        The source position.
    """

    parameter: str
    theory: str
    view: str | None = None
    line: int = 0
    col: int = 0


class TheoryInstantiation(TheoryExpr):
    """``G[P := X via v, ...]``: a generic theory instantiated by pushout.

    Parameters
    ----------
    theory : str
        The generic theory.
    arguments : tuple of TheoryArgument
        One argument per parameter.
    line, col : int
        The source position.
    """

    theory: str
    arguments: tuple[TheoryArgument, ...] = ()
    line: int = 0
    col: int = 0
    form: Literal["theory_instantiation"] = "theory_instantiation"


class TheoryRename(SettledModel):
    """One ``source => target`` pair of a renaming.

    Parameters
    ----------
    source : str
        The sort or operation renamed.
    target : str
        Its new name.
    line, col : int
        The source position.
    """

    source: str
    target: str
    line: int = 0
    col: int = 0


class TheoryRenaming(TheoryExpr):
    """``e renaming (a => b, ...)``: a copy of a theory with new names.

    Parameters
    ----------
    theory : TheoryExpr
        The renamed theory.
    renames : tuple of TheoryRename
        The renamed symbols.
    line, col : int
        The source position.
    """

    theory: TheoryExpr
    renames: tuple[TheoryRename, ...] = ()
    line: int = 0
    col: int = 0
    form: Literal["theory_renaming"] = "theory_renaming"


class TheoryHiding(TheoryExpr):
    """``e hiding (a, ...)``: a theory with symbols removed from its exports.

    Parameters
    ----------
    theory : TheoryExpr
        The theory.
    names : tuple of str
        The hidden sorts and operations.
    line, col : int
        The source position.
    """

    theory: TheoryExpr
    names: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    form: Literal["theory_hiding"] = "theory_hiding"


class TheorySum(TheoryExpr):
    """``A + B over C``: the colimit of theories over declared shared theories.

    Parameters
    ----------
    summands : tuple of TheoryExpr
        The theories composed.
    shared : tuple of str
        The theories they are declared to share.
    line, col : int
        The source position.
    """

    summands: tuple[TheoryExpr, ...] = ()
    shared: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    form: Literal["theory_sum"] = "theory_sum"


class TheoryParameterDecl(SettledModel):
    """A parameter ``P : S`` of a generic theory.

    Parameters
    ----------
    name : str
        The parameter's name.
    theory : str
        The theory the parameter ranges over.
    line, col : int
        The source position.
    """

    name: str
    theory: str
    line: int = 0
    col: int = 0


class TheoryIncludeDecl(SettledModel):
    """``include e [conservative]`` in a theory body.

    Parameters
    ----------
    theory : TheoryExpr
        The included theory.
    options : tuple of OptionEntry
        The declared classification of the extension.
    line, col : int
        The source position.
    """

    theory: TheoryExpr
    options: tuple[OptionEntry, ...] = ()
    line: int = 0
    col: int = 0


class TheoryBinderDecl(SettledModel):
    """``a b : Ob``: names that range over one sort.

    Parameters
    ----------
    names : tuple of str
        The names bound.
    sort : PatternSyntax
        Their sort: a sort's name, or a dependent sort applied to earlier
        names, ``Hom(a, b)``.
    line, col : int
        The source position.
    """

    names: tuple[str, ...]
    sort: PatternSyntax
    line: int = 0
    col: int = 0


class TheorySortDecl(SettledModel):
    """A sort a theory declares, ``Ob`` or ``Hom(a b : Ob)``.

    Parameters
    ----------
    name : str
        The sort's name.
    parameters : tuple of TheoryBinderDecl
        Its parameters, for a dependent sort.
    line, col : int
        The source position.
    """

    name: str
    parameters: tuple[TheoryBinderDecl, ...] = ()
    line: int = 0
    col: int = 0


class TheoryInputDecl(SettledModel):
    """An input of an operation: a sort, ``(f : Hom(a, b))``, or ``{a b : Ob}``.

    Parameters
    ----------
    names : tuple of str
        The names of the inputs it declares, empty for one unnamed input.
    sort : PatternSyntax
        Their sort.
    implicit : bool
        Whether the inputs are implicit, inferred where the operation is
        applied rather than written as arguments.
    line, col : int
        The source position.
    """

    names: tuple[str, ...] = ()
    sort: PatternSyntax
    implicit: bool = False
    line: int = 0
    col: int = 0


class TheoryOperationDecl(SettledModel):
    """An operation ``name : A, B -> C`` a theory declares.

    Parameters
    ----------
    name : str
        The operation's name.
    inputs : tuple of TheoryInputDecl
        Its inputs, in order.
    output : PatternSyntax
        The sort of its result.
    line, col : int
        The source position.
    """

    name: str
    inputs: tuple[TheoryInputDecl, ...] = ()
    output: PatternSyntax
    line: int = 0
    col: int = 0


class TheoryDecl(Statement):
    """``theory NAME[params] = e`` with its body.

    Parameters
    ----------
    name : str
        The theory's name.
    parameters : tuple of TheoryParameterDecl
        Its parameters, for a generic theory.
    value : TheoryExpr or None
        The theory expression it extends, if written.
    includes : tuple of TheoryIncludeDecl
        The theories it includes.
    sorts : tuple of TheorySortDecl
        Its own sorts.
    operations : tuple of TheoryOperationDecl
        Its own operations.
    equations : tuple of EquationDecl
        Its own equations (``=``) and rules (``~>``).
    equation_options : tuple of OptionEntry
        The options of its ``equations`` block.
    assume_terminating : bool
        Whether termination of its rules is a recorded assumption.
    docs : tuple of str
        Its doc comment lines.
    line, col : int
        The source position.
    """

    name: str
    parameters: tuple[TheoryParameterDecl, ...] = ()
    value: TheoryExpr | None = None
    includes: tuple[TheoryIncludeDecl, ...] = ()
    sorts: tuple[TheorySortDecl, ...] = ()
    operations: tuple[TheoryOperationDecl, ...] = ()
    equations: tuple[EquationDecl, ...] = ()
    equation_options: tuple[OptionEntry, ...] = ()
    assume_terminating: bool = False
    docs: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["theory_decl"] = "theory_decl"


class ViewMappingDecl(SettledModel):
    """``M => S`` or ``mul(x, y) => plus(x, y)`` in a view.

    Parameters
    ----------
    source : PatternSyntax
        A sort or operation name, or an operation applied to distinct
        variables naming its arguments.
    target : PatternSyntax
        The image: a name, or a term over the source's variables.
    line, col : int
        The source position.
    """

    source: PatternSyntax
    target: PatternSyntax
    line: int = 0
    col: int = 0


class ViewAssumptionDecl(SettledModel):
    """An equation whose obligation a view records as assumed.

    Parameters
    ----------
    equation : str
        The equation's name in the view's domain.
    line, col : int
        The source position.
    """

    equation: str
    line: int = 0
    col: int = 0


class ViewDecl(Statement):
    """``view NAME : S -> T`` with its mappings.

    Parameters
    ----------
    name : str
        The view's name.
    domain : str
        The theory mapped.
    codomain : str
        The theory mapped into.
    mappings : tuple of ViewMappingDecl
        The image of each sort and operation.
    assumptions : tuple of ViewAssumptionDecl
        The obligations recorded as assumed.
    docs : tuple of str
        Its doc comment lines.
    line, col : int
        The source position.
    opened : tuple of OpenedName
        The bare labels an ``open`` reads as imported constructors.
    """

    name: str
    domain: str
    codomain: str
    mappings: tuple[ViewMappingDecl, ...] = ()
    assumptions: tuple[ViewAssumptionDecl, ...] = ()
    docs: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    opened: tuple[OpenedName, ...] = ()
    kind: Literal["view_decl"] = "view_decl"


class ModelInterpretationDecl(SettledModel):
    """``S = Bool`` or ``plus = bool_or`` in a model.

    Parameters
    ----------
    symbol : str
        A sort or operation of the model's theory.
    value : str
        The QIEC type interpreting a sort, or the computation
        interpreting an operation.
    line, col : int
        The source position.
    """

    symbol: str
    value: str
    line: int = 0
    col: int = 0


class ModelDecl(Statement):
    """``model NAME of T`` with its interpretations, or a constructed model.

    Exactly one form is written: ``theory`` with ``interpretations``, or
    ``construction`` with ``source`` and ``view``.

    Parameters
    ----------
    name : str
        The model's name.
    theory : str or None
        The theory it interprets, for the interpreted form.
    interpretations : tuple of ModelInterpretationDecl
        The interpretation of each sort and operation.
    construction : str or None
        ``"reduct"`` or ``"free"``, for a constructed model.
    source : str or None
        The model the construction starts from.
    view : str or None
        The view it is taken along.
    docs : tuple of str
        Its doc comment lines.
    line, col : int
        The source position.
    """

    name: str
    theory: str | None = None
    interpretations: tuple[ModelInterpretationDecl, ...] = ()
    construction: Literal["reduct", "free"] | None = None
    source: str | None = None
    view: str | None = None
    docs: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["model_decl"] = "model_decl"


THEORY_STATEMENT_TYPES = (TheoryDecl, ViewDecl, ModelDecl)
"""The declarations of the theory layer, which elaborate at check time."""


__all__ = [
    "ModelDecl",
    "ModelInterpretationDecl",
    "THEORY_STATEMENT_TYPES",
    "TheoryArgument",
    "TheoryBinderDecl",
    "TheoryDecl",
    "TheoryExpr",
    "TheoryHiding",
    "TheoryIncludeDecl",
    "TheoryInputDecl",
    "TheoryInstantiation",
    "TheoryOperationDecl",
    "TheoryParameterDecl",
    "TheoryRef",
    "TheoryRename",
    "TheoryRenaming",
    "TheorySortDecl",
    "TheorySum",
    "ViewAssumptionDecl",
    "ViewDecl",
    "ViewMappingDecl",
]
