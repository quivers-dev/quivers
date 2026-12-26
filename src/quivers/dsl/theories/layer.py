"""The theory layer of a module: its theories, views, and models, checked.

The compiler hands every ``theory``, ``view``, and ``model`` declaration to
a `TheoryLayer` in source order and calls `TheoryLayer.check` once the
module's QIEC core is checked. Declarations are elaborated in order, so a
declaration refers only to theories, views, and models declared before
it. Then the layer settles what needs every model:

* each obligation of a view that panproto does not establish is refuted
  by a model of the codomain in which its image fails, recorded as
  assumed when the view says ``assume``, and refused otherwise; an
  established or assumed obligation is also checked in every model of the
  codomain;
* each inclusion is classified as definitional, conservative, or neither
  (`quivers.dsl.theories.classification`), and a classification the
  inclusion declares is established, recorded as assumed when declared
  ``assumed``, or refused.
"""

from __future__ import annotations

import didactic.api as dx
import panproto

from quivers.gat import verify_model
from quivers.dsl.ast_nodes import (
    ModelDecl,
    TheoryDecl,
    TheoryExpr,
    TheoryHiding,
    TheoryIncludeDecl,
    TheoryInstantiation,
    TheoryRef,
    TheoryRenaming,
    TheorySum,
    ViewDecl,
)
from quivers.dsl.ast_nodes._shared import OptionFlag, OptionNumber
from quivers.dsl.theories.algebra import hide, instantiate, rename, summed
from quivers.dsl.theories.carriers import render_value
from quivers.dsl.theories.classification import classify
from quivers.dsl.theories.models import (
    MAX_ASSIGNMENTS,
    _counterexample,
    constructed_model,
    interpreted_model,
)
from quivers.dsl.theories.presentation import (
    LocalPart,
    assemble,
    check_laws,
    operations_of,
    signature_of,
    sorts_of,
)
from quivers.dsl.theories.values import (
    CheckedModel,
    CheckedView,
    Classification,
    ExtensionRecord,
    ObligationRecord,
    TheoryError,
    TheoryParameter,
    TheoryValue,
)
from quivers.dsl.theories.signatures import own_signature
from quivers.dsl.theories.views import elaborate_view, resolve_equation
from quivers.qiec.module import QiecModule

type TheoryStatement = TheoryDecl | ViewDecl | ModelDecl
"""A declaration of the theory layer."""

_CLASSIFICATIONS: tuple[Classification, ...] = ("definitional", "conservative")
"""The classifications an inclusion may declare."""


class _Inclusion(dx.Model):
    """An inclusion to classify once every model is checked.

    Parameters
    ----------
    theory : str
        The including theory.
    included : str
        The included theory.
    declared : Classification or None
        The classification the inclusion declares.
    assumed : bool
        Whether a declared classification may be recorded unproved.
    search : int or None
        The most elements per sort a model search for a refutation tries.
    line, col : int
        Where the inclusion is written.
    """

    theory: str
    included: str
    declared: Classification | None = None
    assumed: bool = False
    search: int | None = None
    line: int = 0
    col: int = 0


def _parenthesized(name: str) -> str:
    """A theory's origin as a part of a larger expression's text.

    Parameters
    ----------
    name : str
        The origin.

    Returns
    -------
    str
        The origin, in parentheses when it is itself an expression.
    """
    return f"({name})" if " " in name else name


def law_theory(value: TheoryValue, name: str, lhs: str, rhs: str) -> panproto.Theory:
    """A theory's signature with one equation.

    Parameters
    ----------
    value : TheoryValue
        The theory whose sorts and operations it has.
    name : str
        The equation's name.
    lhs, rhs : str
        Its sides, in panproto's term syntax.

    Returns
    -------
    panproto.Theory
        The theory.
    """
    builder = panproto.TheoryBuilder(value.theory.name)
    for sort in sorts_of(value.theory):
        builder.sort(sort)
    for op, (names, sorts, output) in operations_of(value.theory).items():
        builder.op(op, list(sorts), output, input_names=list(names))
    builder.eq(name, lhs, rhs)
    return builder.build()


class TheoryLayer:
    """The theories, views, and models of a module and what is known of them.

    Attributes
    ----------
    theories : dict of str to TheoryValue
        Every theory by origin: the declared ones by name, and every
        theory expression by its text.
    views : dict of str to CheckedView
        Every view by name.
    models : dict of str to CheckedModel
        Every model by name.
    extensions : list of ExtensionRecord
        The classification of every inclusion and hiding.
    """

    def __init__(self) -> None:
        self.theories: dict[str, TheoryValue] = {}
        self.views: dict[str, CheckedView] = {}
        self.models: dict[str, CheckedModel] = {}
        self.extensions: list[ExtensionRecord] = []
        self._statements: list[TheoryStatement] = []
        self._declared: dict[str, tuple[str, int]] = {}
        self._inclusions: list[_Inclusion] = []
        self._assumptions: dict[str, dict[str, tuple[int, int]]] = {}
        self._checked = False

    def add(self, statement: TheoryStatement) -> None:
        """Queue a declaration, in source order.

        Parameters
        ----------
        statement : TheoryDecl or ViewDecl or ModelDecl
            The declaration.
        """
        self._statements.append(statement)

    @property
    def declarations(self) -> tuple[TheoryStatement, ...]:
        """The queued declarations, in source order.

        Returns
        -------
        tuple
            The declarations.
        """
        return tuple(self._statements)

    def theory(self, name: str) -> TheoryValue:
        """A declared theory.

        Parameters
        ----------
        name : str
            Its name.

        Returns
        -------
        TheoryValue
            The theory.

        Raises
        ------
        KeyError
            If no theory of that name is declared.
        """
        return self.theories[name]

    def add_theory(self, value: TheoryValue) -> TheoryValue:
        """Record a theory built outside a ``theory`` declaration.

        A module signature that carries equations is a theory
        (`quivers.dsl.theories.instances.signature_theory`); recording it
        here lets views and models refer to it by its origin.

        Parameters
        ----------
        value : TheoryValue
            The theory.

        Returns
        -------
        TheoryValue
            The theory.

        Raises
        ------
        TheoryError
            If a theory, view, or model of the same name is declared.
        """
        earlier = self._declared.get(value.name)
        if earlier is not None:
            kind, line = earlier
            raise TheoryError(
                f"{value.name!r} is already declared as a {kind} at line {line}",
                value.line,
                value.col,
            )
        self._declared[value.name] = ("theory", value.line)
        return self._register(value)

    def declare(self, statement: TheoryDecl | ViewDecl) -> None:
        """Elaborate a theory or view at once, leaving its obligations unsettled.

        A view's obligations are settled by `check`, with the module's
        models; elaborating it here makes it available to the theory
        expressions that instantiate along it.

        Parameters
        ----------
        statement : TheoryDecl or ViewDecl
            The declaration.

        Raises
        ------
        TheoryError
            If the declaration is refused, as by `check`.
        """
        self._claim(statement)
        if isinstance(statement, TheoryDecl):
            self._theory(statement)
        else:
            self._view(statement)

    def check_view(self, decl: ViewDecl) -> CheckedView:
        """Elaborate one view and settle its obligations with the known models.

        Parameters
        ----------
        decl : ViewDecl
            The view.

        Returns
        -------
        CheckedView
            The view, each obligation established or assumed.

        Raises
        ------
        TheoryError
            If the view is refused, an obligation is refuted by a model of
            its codomain, or an obligation is neither established nor
            assumed.
        """
        self._claim(decl)
        self._view(decl)
        view = self._settle(self.views[decl.name])
        self.views[decl.name] = view
        return view

    def check(self, module: QiecModule | None) -> None:
        """Elaborate and check every queued declaration.

        Parameters
        ----------
        module : QiecModule or None
            The module's checked QIEC core, whose types and computations
            interpret models, or ``None`` when it has none.

        Raises
        ------
        TheoryError
            At the first declaration, view obligation, or inclusion the
            checker refuses.
        """
        if self._checked:
            return
        for statement in self._statements:
            self._claim(statement)
            if isinstance(statement, TheoryDecl):
                self._theory(statement)
            elif isinstance(statement, ViewDecl):
                self._view(statement)
            else:
                self._model(statement, module)
        for view in list(self.views.values()):
            self.views[view.name] = self._settle(view)
        for inclusion in self._inclusions:
            self.extensions.append(self._classify(inclusion))
        self._checked = True

    # -- declarations ----------------------------------------------------

    def _claim(self, statement: TheoryStatement) -> None:
        """Refuse a second declaration of a name.

        Parameters
        ----------
        statement : TheoryDecl or ViewDecl or ModelDecl
            The declaration.

        Raises
        ------
        TheoryError
            If a theory, view, or model of the same name is declared earlier.
        """
        earlier = self._declared.get(statement.name)
        if earlier is not None:
            kind, line = earlier
            raise TheoryError(
                f"{statement.name!r} is already declared as a {kind} at line {line}",
                statement.line,
                statement.col,
            )
        kind = {"theory_decl": "theory", "view_decl": "view", "model_decl": "model"}[
            statement.kind
        ]
        self._declared[statement.name] = (kind, statement.line)

    def _lookup(self, name: str, line: int, col: int) -> TheoryValue:
        """A theory declared earlier.

        Parameters
        ----------
        name : str
            Its name.
        line, col : int
            Where it is referred to.

        Returns
        -------
        TheoryValue
            The theory.

        Raises
        ------
        TheoryError
            If no theory of that name is declared before this point.
        """
        value = self.theories.get(name)
        if value is None or self._declared.get(name, ("", 0))[0] != "theory":
            raise TheoryError(
                f"{name!r} is not a theory declared before this point", line, col
            )
        return value

    def _register(self, value: TheoryValue) -> TheoryValue:
        """Record a theory under its origin.

        Parameters
        ----------
        value : TheoryValue
            The theory.

        Returns
        -------
        TheoryValue
            The theory.
        """
        self.theories[value.name] = value
        return value

    def _evaluate(self, expression: TheoryExpr) -> TheoryValue:
        """Elaborate a theory expression.

        Parameters
        ----------
        expression : TheoryExpr
            The expression.

        Returns
        -------
        TheoryValue
            Its theory; an expression already elaborated is the same theory.

        Raises
        ------
        TheoryError
            If the expression names an undeclared theory or view, or its
            operation is refused.
        """
        if isinstance(expression, TheoryRef):
            return self._lookup(expression.name, expression.line, expression.col)
        if isinstance(expression, TheoryRenaming):
            inner = self._evaluate(expression.theory)
            pairs = ", ".join(f"{r.source} => {r.target}" for r in expression.renames)
            name = f"{_parenthesized(inner.name)} renaming ({pairs})"
            if name in self.theories:
                return self.theories[name]
            return self._register(
                rename(
                    inner,
                    [(r.source, r.target, r.line, r.col) for r in expression.renames],
                    self.theories,
                    name=name,
                    line=expression.line,
                    col=expression.col,
                )
            )
        if isinstance(expression, TheoryHiding):
            inner = self._evaluate(expression.theory)
            name = (
                f"{_parenthesized(inner.name)} hiding ({', '.join(expression.names)})"
            )
            if name in self.theories:
                return self.theories[name]
            visible = self._register(
                hide(
                    inner,
                    [(n, expression.line, expression.col) for n in expression.names],
                    self.theories,
                    name=name,
                    line=expression.line,
                    col=expression.col,
                )
            )
            self._inclusions.append(
                _Inclusion(
                    theory=inner.name,
                    included=visible.name,
                    line=expression.line,
                    col=expression.col,
                )
            )
            return visible
        if isinstance(expression, TheoryInstantiation):
            return self._instantiate(expression)
        if isinstance(expression, TheorySum):
            summands = [self._evaluate(s) for s in expression.summands]
            shared = [
                (
                    self._lookup(s, expression.line, expression.col),
                    expression.line,
                    expression.col,
                )
                for s in expression.shared
            ]
            name = " + ".join(_parenthesized(s.name) for s in summands)
            if expression.shared:
                name += " over " + ", ".join(expression.shared)
            if name in self.theories:
                return self.theories[name]
            return self._register(
                summed(
                    summands,
                    shared,
                    self.theories,
                    name=name,
                    line=expression.line,
                    col=expression.col,
                )
            )
        raise TheoryError(
            f"unknown theory expression {type(expression).__name__}", 0, 0
        )

    def _instantiate(self, expression: TheoryInstantiation) -> TheoryValue:
        """Instantiate a generic theory at every parameter.

        Parameters
        ----------
        expression : TheoryInstantiation
            The instantiation.

        Returns
        -------
        TheoryValue
            The theory, instantiated parameter by parameter.

        Raises
        ------
        TheoryError
            If a parameter is given twice or not at all, a fitting view is
            not declared, or a pushout is refused.
        """
        value = self._lookup(expression.theory, expression.line, expression.col)
        given = [a.parameter for a in expression.arguments]
        for argument in expression.arguments:
            if given.count(argument.parameter) > 1:
                raise TheoryError(
                    f"parameter {argument.parameter!r} is given twice",
                    argument.line,
                    argument.col,
                )
        missing = [p.name for p in value.parameters if p.name not in given]
        if missing:
            raise TheoryError(
                f"theory {value.name!r} is instantiated without its parameter(s) "
                + ", ".join(repr(m) for m in missing),
                expression.line,
                expression.col,
            )
        written: list[str] = []
        for argument in expression.arguments:
            actual = self._lookup(argument.theory, argument.line, argument.col)
            fitting: CheckedView | None = None
            text = f"{argument.parameter} := {argument.theory}"
            if argument.view is not None:
                fitting = self.views.get(argument.view)
                if fitting is None:
                    raise TheoryError(
                        f"{argument.view!r} is not a view declared before this point",
                        argument.line,
                        argument.col,
                    )
                text += f" via {argument.view}"
            written.append(text)
            name = f"{expression.theory}[{', '.join(written)}]"
            if name in self.theories:
                value = self.theories[name]
                continue
            value = self._register(
                instantiate(
                    value,
                    argument.parameter,
                    actual,
                    fitting,
                    self.theories,
                    name=name,
                    line=argument.line,
                    col=argument.col,
                )
            )
        return value

    def _include_options(
        self, include: TheoryIncludeDecl
    ) -> tuple[Classification | None, bool, int | None]:
        """The classification an inclusion declares.

        Parameters
        ----------
        include : TheoryIncludeDecl
            The inclusion.

        Returns
        -------
        tuple
            The declared classification, whether it may be assumed, and the
            bound of a model search for a refutation, if one is asked for.

        Raises
        ------
        TheoryError
            If an option is not ``conservative``, ``definitional``, or
            ``assumed`` as a flag, or ``search=N`` with ``N`` a positive
            integer, or two classifications are declared.
        """
        declared: Classification | None = None
        assumed = False
        search: int | None = None
        for option in include.options:
            if option.key == "search":
                value = option.value
                if (
                    not isinstance(value, OptionNumber)
                    or value.value != int(value.value)
                    or value.value < 1
                ):
                    raise TheoryError(
                        "`search` takes the most elements per sort a model search "
                        "tries, a positive integer, as in `search=3`",
                        option.line,
                        option.col,
                    )
                search = int(value.value)
                continue
            if not isinstance(option.value, OptionFlag):
                raise TheoryError(
                    f"the inclusion option {option.key!r} takes no value",
                    option.line,
                    option.col,
                )
            if option.key == "assumed":
                assumed = True
                continue
            if option.key not in _CLASSIFICATIONS:
                raise TheoryError(
                    f"{option.key!r} is not an inclusion option; write "
                    "`conservative` or `definitional`, optionally with `assumed`, "
                    "and `search=N`",
                    option.line,
                    option.col,
                )
            if declared is not None:
                raise TheoryError(
                    "an inclusion declares one classification", option.line, option.col
                )
            declared = (
                "definitional" if option.key == "definitional" else "conservative"
            )
        if assumed and declared is None:
            raise TheoryError(
                "`assumed` qualifies a declared classification; write `conservative` "
                "or `definitional` with it",
                include.line,
                include.col,
            )
        return declared, assumed, search

    def _theory(self, decl: TheoryDecl) -> None:
        """Elaborate a theory declaration.

        Parameters
        ----------
        decl : TheoryDecl
            The declaration.

        Raises
        ------
        TheoryError
            If a referenced theory is undeclared, an own symbol is declared
            twice or uses an unknown sort, a law is ill-formed, the
            equations block has options, or the colimit is refused.
        """
        includes: list[TheoryValue] = []
        parameters: list[TheoryParameter] = []
        pending: list[_Inclusion] = []
        for parameter in decl.parameters:
            value = self._lookup(parameter.theory, parameter.line, parameter.col)
            if any(p.name == parameter.name for p in parameters):
                raise TheoryError(
                    f"theory {decl.name!r} declares the parameter {parameter.name!r} twice",
                    parameter.line,
                    parameter.col,
                )
            includes.append(value)
            parameters.append(TheoryParameter(name=parameter.name, theory=value.name))
            pending.append(
                _Inclusion(
                    theory=decl.name,
                    included=value.name,
                    line=parameter.line,
                    col=parameter.col,
                )
            )
        if decl.value is not None:
            value = self._evaluate(decl.value)
            includes.append(value)
            pending.append(
                _Inclusion(
                    theory=decl.name,
                    included=value.name,
                    line=decl.line,
                    col=decl.col,
                )
            )
        for include in decl.includes:
            declared, assumed, search = self._include_options(include)
            value = self._evaluate(include.theory)
            includes.append(value)
            pending.append(
                _Inclusion(
                    theory=decl.name,
                    included=value.name,
                    declared=declared,
                    assumed=assumed,
                    search=search,
                    line=include.line,
                    col=include.col,
                )
            )
        if decl.equation_options:
            option = decl.equation_options[0]
            raise TheoryError(
                f"theory {decl.name!r}: the equations of a theory take no options",
                option.line,
                option.col,
            )
        base = assemble(
            decl.name,
            includes,
            LocalPart(),
            self.theories,
            line=decl.line,
            col=decl.col,
        )
        signature_part = own_signature(decl, base)
        laws = check_laws(decl.name, decl.equations, signature_of(base, signature_part))
        local = signature_part.with_(
            laws=laws, assume_terminating=decl.assume_terminating
        )
        if decl.assume_terminating and not any(law.oriented for law in laws):
            raise TheoryError(
                f"theory {decl.name!r} assumes termination but declares no rules",
                decl.line,
                decl.col,
            )
        value = assemble(
            decl.name,
            includes,
            local,
            self.theories,
            parameters=tuple(parameters),
            line=decl.line,
            col=decl.col,
        )
        self._register(value)
        self._inclusions.extend(pending)

    def _view(self, decl: ViewDecl) -> None:
        """Elaborate a view declaration.

        Parameters
        ----------
        decl : ViewDecl
            The declaration.

        Raises
        ------
        TheoryError
            If its theories are undeclared, its signature is refused, or an
            assumption names no equation of the domain.
        """
        domain = self._lookup(decl.domain, decl.line, decl.col)
        codomain = self._lookup(decl.codomain, decl.line, decl.col)
        view = elaborate_view(decl, domain, codomain)
        assumed: dict[str, tuple[int, int]] = {}
        for assumption in decl.assumptions:
            member = resolve_equation(
                domain,
                assumption.equation,
                assumption.line,
                assumption.col,
                f"view {decl.name!r}",
            )
            assumed[member.name] = (assumption.line, assumption.col)
        self._assumptions[decl.name] = assumed
        self.views[decl.name] = view

    def _model(self, decl: ModelDecl, module: QiecModule | None) -> None:
        """Elaborate a model declaration.

        Parameters
        ----------
        decl : ModelDecl
            The declaration.
        module : QiecModule or None
            The module's checked core.

        Raises
        ------
        TheoryError
            If its theory, source model, or view is undeclared, or the model
            is refused.
        """
        if decl.theory is not None:
            value = self._lookup(decl.theory, decl.line, decl.col)
            self.models[decl.name] = interpreted_model(decl, value, module)
            return
        source = self.models.get(decl.source or "")
        if source is None:
            raise TheoryError(
                f"{decl.source!r} is not a model declared before this point",
                decl.line,
                decl.col,
            )
        view = self.views.get(decl.view or "")
        if view is None:
            raise TheoryError(
                f"{decl.view!r} is not a view declared before this point",
                decl.line,
                decl.col,
            )
        self.models[decl.name] = constructed_model(decl, source, view, self.theories)

    # -- what needs every model -----------------------------------------

    def models_of(self, origin: str) -> tuple[CheckedModel, ...]:
        """The checked models of one theory.

        Parameters
        ----------
        origin : str
            The theory.

        Returns
        -------
        tuple of CheckedModel
            Its models, in declaration order.
        """
        return tuple(m for m in self.models.values() if m.theory == origin)

    def _settle(self, view: CheckedView) -> CheckedView:
        """Decide every obligation of a view with the models of its codomain.

        Parameters
        ----------
        view : CheckedView
            The view, its obligations as panproto left them.

        Returns
        -------
        CheckedView
            The view with each obligation established or assumed, and the
            models it was checked in.

        Raises
        ------
        TheoryError
            If a model of the codomain refutes an obligation, the view
            assumes an established one, or an obligation is neither
            established nor assumed; the message gives the equation and its
            image.
        """
        codomain = self.theories[view.codomain]
        domain = self.theories[view.domain]
        assumed = self._assumptions.get(view.name, {})
        settled: list[ObligationRecord] = []
        for obligation in view.obligations:
            member = obligation.equation
            local = member.local if member.origin == domain.name else member.name
            image = f"{obligation.image_lhs} = {obligation.image_rhs}"
            statement = f"{obligation.lhs} = {obligation.rhs}"
            checked_in: list[str] = []
            for model in self.models_of(codomain.name):
                failure = self._fails_in(model, codomain, obligation)
                if failure is not None:
                    raise TheoryError(
                        f"view {view.name!r} breaks the equation {local!r} of "
                        f"{domain.name!r} ({statement}): its image {image} fails in "
                        f"model {model.name!r} of {codomain.name!r} at {failure}",
                        view.line,
                        view.col,
                    )
                checked_in.append(model.name)
            if obligation.status == "established":
                if member.name in assumed:
                    line, col = assumed[member.name]
                    raise TheoryError(
                        f"view {view.name!r} assumes the equation {local!r}, which the "
                        "checker establishes; remove the assumption",
                        line,
                        col,
                    )
            elif member.name not in assumed:
                raise TheoryError(
                    f"view {view.name!r} does not establish the equation {local!r} of "
                    f"{domain.name!r} ({statement}): its image {image} is not derived "
                    f"in {codomain.name!r} ({obligation.reason}); write "
                    f"`assume {local}` to record it as an assumption",
                    view.line,
                    view.col,
                )
            settled.append(obligation.with_(checked_in=tuple(checked_in)))
        return view.with_(obligations=tuple(settled))

    def _fails_in(
        self, model: CheckedModel, codomain: TheoryValue, obligation: ObligationRecord
    ) -> str | None:
        """Where an obligation's image fails in a model, if it does.

        Parameters
        ----------
        model : CheckedModel
            A model of the codomain.
        codomain : TheoryValue
            The codomain.
        obligation : ObligationRecord
            The obligation.

        Returns
        -------
        str or None
            The failing assignment and the two sides' values, or ``None``
            when the image holds in every assignment.
        """
        theory = law_theory(
            codomain,
            obligation.equation.name,
            obligation.image_lhs,
            obligation.image_rhs,
        )
        verdict = verify_model(model.model, theory, MAX_ASSIGNMENTS)
        if not verdict.violations:
            return None
        violation = _counterexample(verdict)
        assignment = ", ".join(
            f"{e.key} = {render_value(e.value)}" for e in violation.assignment
        )
        return (
            f"{assignment or 'every assignment'}: the left side is "
            f"{render_value(violation.lhs_value)} and the right side is "
            f"{render_value(violation.rhs_value)}"
        )

    def _classify(self, inclusion: _Inclusion) -> ExtensionRecord:
        """Classify one inclusion and enforce what it declares.

        Parameters
        ----------
        inclusion : _Inclusion
            The inclusion.

        Returns
        -------
        ExtensionRecord
            The record.

        Raises
        ------
        TheoryError
            If the declared classification is refuted, or neither
            established nor declared assumed.
        """
        extension = self.theories[inclusion.theory]
        included = self.theories[inclusion.included]
        verdict = classify(
            included, extension, self.models_of(included.name), inclusion.search
        )
        record = ExtensionRecord(
            theory=extension.name,
            included=included.name,
            classification=verdict.classification,
            declared=inclusion.declared,
            reason=verdict.reason,
            witness=verdict.witness,
            search_bound=inclusion.search,
            searched_models=verdict.search.models if verdict.search else 0,
            line=inclusion.line,
            col=inclusion.col,
        )
        declared = inclusion.declared
        if declared is None:
            return record
        holds = verdict.classification == "definitional" or (
            declared == "conservative" and verdict.classification == "conservative"
        )
        if holds:
            return record
        claim = f"theory {extension.name!r} is declared a {declared} extension of {included.name!r}"
        if verdict.classification == "neither":
            raise TheoryError(
                f"{claim}, but it is not: {verdict.reason}",
                inclusion.line,
                inclusion.col,
            )
        if inclusion.assumed:
            return record.with_(status="assumed")
        raise TheoryError(
            f"{claim}, but the checker does not establish it: {verdict.reason}; write "
            f"`[{declared}, assumed]` to record it as an assumption",
            inclusion.line,
            inclusion.col,
        )


__all__ = ["TheoryLayer", "TheoryStatement", "law_theory"]
