"""Compile signature equations and judgment declarations, and discharge lexicons.

A signature's ``equations`` block becomes a `SignatureTheory`, checked when
the signature compiles: every equation is resolved against the signature,
oriented rules must terminate (by a path order or a recorded assumption)
and be confluent, and each law is assigned its decision procedure. The
``judgment`` declarations over one signature become one `JudgmentSystem`,
mode-checked as it is built.

A judgment declared with ``[lexicon=G]`` checks the logical form of every
lexical entry of the deduction ``G`` at compile time: the judgment must
type it in the empty context. A logical form is read as a term of the
judgment's signature: a call ``C(...)`` of a constructor, a string or
integer as a data leaf, and, for a constructor whose argument binds
variables, the names of those variables written just before that argument,
as in ``Lam(x, App(f, x))``. An ill-typed entry is a compile error at the
entry, with the constraint that could not be solved.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from quivers.dsl import ast_nodes as surface
from quivers.dsl.compiler._prelude import CompileError
from quivers.structural.binding import BOUND_VAR, Binding
from quivers.structural.egraph import CostModel, SaturationError
from quivers.structural.theories.judgments import (
    ContextValue,
    JudgmentArgument,
    JudgmentError,
    JudgmentFailure,
    JudgmentForm,
    JudgmentRule,
    JudgmentSystem,
    build_atom,
)
from quivers.structural.patterns import (
    Metavariable,
    PatternApplication,
    PatternError,
    PatternVariable,
    argument_index,
    index_or_term,
    resolve,
)
from quivers.structural.rewriting import (
    Equation,
    RewriteError,
    Strategy,
    make_equation,
)
from quivers.structural.signature import Signature, Term, TermArg, bound_var
from quivers.structural.theories.theory import SignatureTheory

_EQUATION_OPTIONS = frozenset({"strategy", "cost", "typing", "extension"})
_JUDGMENT_OPTIONS = frozenset({"budget", "lexicon"})
_RULE_OPTIONS = frozenset({"weight"})


def _option_name(entry: surface.OptionEntry, owner: str) -> str:
    """The bare name an option is set to.

    Parameters
    ----------
    entry : OptionEntry
        The option.
    owner : str
        What declares it, for diagnostics.

    Returns
    -------
    str
        The name.

    Raises
    ------
    CompileError
        If the value is not a name.
    """
    if not isinstance(entry.value, surface.OptionName):
        raise CompileError(
            f"{owner}: option {entry.key!r} takes a name", entry.line, entry.col
        )
    return entry.value.value


def _covering(declaration: surface.SyntaxDecl) -> surface.SyntaxDecl | None:
    """The declaration whose equations are all the equations of a syntax.

    Parameters
    ----------
    declaration : SyntaxDecl
        The syntax.

    Returns
    -------
    SyntaxDecl or None
        The syntax itself when it states equations or assumes their
        termination, else a syntax it extends whose own and inherited
        equations are all of them, or ``None`` when they come from several
        that no one of them extends.
    """
    if declaration.equations or declaration.assume_terminating:
        return declaration
    by_name = {base.name: base for base in declaration.bases}
    stating = {base.name for base in declaration.bases if base.equations}
    for base in declaration.bases:
        reached: set[str] = set()
        pending = [base.name]
        while pending:
            name = pending.pop()
            if name not in reached:
                reached.add(name)
                pending.extend(by_name[name].extends)
        if stating <= reached:
            return base
    return None


def _equation_options(
    declaration: surface.SyntaxDecl, owner: str
) -> tuple[surface.OptionEntry, ...]:
    """The options of a syntax's equations, with those it inherits.

    Parameters
    ----------
    declaration : SyntaxDecl
        The syntax.
    owner : str
        The syntax as a diagnostic names it.

    Returns
    -------
    tuple of OptionEntry
        The options it states, and each other option the syntaxes it
        extends state alike.

    Raises
    ------
    CompileError
        If two of those syntaxes state an option differently and the
        extension does not state it, or one of them types its equations by
        a judgment and the extension names none of its own.
    """
    stated = {entry.key for entry in declaration.equation_options}
    inherited: dict[str, surface.OptionEntry] = {}
    for base in declaration.bases:
        for entry in base.equation_options:
            # A requirement on the extension that states it, not on the
            # syntaxes that extend it in turn.
            if entry.key in stated or entry.key == "extension":
                continue
            if entry.key == "typing":
                raise CompileError(
                    f"{owner}: the equations it has from syntax {base.name!r} are "
                    f"typed by the judgment {_option_name(entry, owner)!r}, whose "
                    f"arguments are terms of {base.name!r} alone; state a judgment "
                    f"over {declaration.name!r} with `equations [typing=...]`",
                    declaration.line,
                    declaration.col,
                )
            earlier = inherited.setdefault(entry.key, entry)
            if _option_name(earlier, owner) != _option_name(entry, owner):
                raise CompileError(
                    f"{owner}: the syntaxes it extends state the equations option "
                    f"{entry.key!r} as {_option_name(earlier, owner)} and as "
                    f"{_option_name(entry, owner)}; state it in an `equations` "
                    "block of its own",
                    declaration.line,
                    declaration.col,
                )
    return (*declaration.equation_options, *inherited.values())


def compile_theory(
    declaration: surface.SyntaxDecl, signature: Signature
) -> SignatureTheory | None:
    """Check a signature's equations and build its theory.

    Parameters
    ----------
    declaration : SyntaxDecl
        The source signature.
    signature : Signature
        Its runtime form.

    Returns
    -------
    SignatureTheory or None
        The theory of its equations and those of the syntaxes it extends,
        or ``None`` when there are none.

    Raises
    ------
    CompileError
        If an option is unknown or malformed, an equation does not resolve,
        is ill-sorted, or is outside the pattern fragment, or the theory
        fails a check; the error is located at the equation or the block.
    """
    items = tuple(item for part in declaration.parts for item in part.equations)
    if not items:
        if declaration.assume_terminating or declaration.equation_options:
            raise CompileError(
                f"syntax {declaration.name!r}: an equations block declares at "
                "least one equation",
                declaration.line,
                declaration.col,
            )
        return None
    owner = f"syntax {declaration.name!r}"
    strategy = Strategy.INNERMOST
    cost: CostModel | None = None
    typing: str | None = None
    conservative: surface.OptionEntry | None = None
    for entry in _equation_options(declaration, owner):
        if entry.key not in _EQUATION_OPTIONS:
            raise CompileError(
                f"{owner}: unknown equations option {entry.key!r}; the options are "
                f"{sorted(_EQUATION_OPTIONS)}",
                entry.line,
                entry.col,
            )
        value = _option_name(entry, owner)
        if entry.key == "strategy":
            try:
                strategy = Strategy(value)
            except ValueError as error:
                raise CompileError(
                    f"{owner}: strategy {value!r} is not one of "
                    f"{[s.value for s in Strategy]}",
                    entry.line,
                    entry.col,
                ) from error
        elif entry.key == "cost":
            if value not in ("size", "depth"):
                raise CompileError(
                    f"{owner}: extraction cost {value!r} is not size or depth",
                    entry.line,
                    entry.col,
                )
            cost = CostModel(kind=value)
        elif entry.key == "extension":
            if value != "conservative":
                raise CompileError(
                    f"{owner}: the equations option 'extension' takes "
                    f"`conservative`, not {value!r}",
                    entry.line,
                    entry.col,
                )
            conservative = entry
        else:
            typing = value
    equations: list[Equation] = []
    seen: set[str] = set()
    own = set(declaration.equations)
    for item in items:
        if item.name in seen:
            raise CompileError(
                f"{owner}: equation {item.name!r} is declared twice",
                item.line,
                item.col,
                code="qiec-duplicate",
            )
        seen.add(item.name)
        try:
            left = resolve(item.left, signature)
            right = resolve(item.right, signature)
            if not isinstance(
                left, PatternApplication | Metavariable | PatternVariable
            ) or not isinstance(
                right, PatternApplication | Metavariable | PatternVariable
            ):
                raise PatternError("an equation relates terms, not data values")
            equation = make_equation(
                item.name,
                left,
                right,
                signature,
                oriented=item.oriented,
                line=item.line,
                col=item.col,
            )
            equations.append(
                equation.with_(inherited=item not in own or item.copies is not None)
            )
        except (PatternError, RewriteError) as error:
            raise CompileError(
                f"{owner}: equation {item.name!r}: {error}", item.line, item.col
            ) from error
    try:
        theory = SignatureTheory(
            signature,
            equations,
            assume_terminating=(covering := _covering(declaration)) is not None
            and covering.assume_terminating,
            strategy=strategy,
            cost=cost,
            typing=typing,
        )
    except (RewriteError, SaturationError) as error:
        raise CompileError(str(error), declaration.line, declaration.col) from error
    if conservative is not None:
        _require_reflection(theory, equations, conservative, owner)
    return theory


def _require_reflection(
    theory: SignatureTheory,
    equations: Sequence[Equation],
    option: surface.OptionEntry,
    owner: str,
) -> None:
    """Require that an extension identifies no inherited terms.

    Parameters
    ----------
    theory : SignatureTheory
        The extension's theory.
    equations : Sequence of Equation
        Its equations.
    option : OptionEntry
        The option that states the requirement.
    owner : str
        The syntax as a diagnostic names it.

    Raises
    ------
    CompileError
        If the syntax has no extending sort, or the property is not
        established; the error is located at the equation in the way, or at
        the option.
    """
    reflection = theory.reflection
    if reflection is None:
        raise CompileError(
            f"{owner}: `extension=conservative` is a requirement on the sorts that "
            "extend an inherited sort, and the syntax has none",
            option.line,
            option.col,
        )
    if reflection.claim is not None:
        return
    line, col = option.line, option.col
    for equation in equations:
        if equation.name == reflection.equation:
            line, col = equation.line, equation.col
    raise CompileError(
        f"{owner}: the extension is not shown to be conservative: "
        f"{reflection.obstacle}",
        line,
        col,
    )


def _reached_declarations(
    declaration: surface.JudgmentDecl,
    declarations: Mapping[str, surface.JudgmentDecl],
) -> tuple[surface.JudgmentDecl, ...]:
    """A judgment and those its rules use, directly or through others.

    Parameters
    ----------
    declaration : JudgmentDecl
        The judgment.
    declarations : Mapping of str to JudgmentDecl
        The module's judgments by name.

    Returns
    -------
    tuple of JudgmentDecl
        The judgment first, each of the others once.
    """
    reached = {declaration.name: declaration}
    pending = [declaration]
    while pending:
        for rule in pending.pop().rules:
            for premise in rule.premises:
                used = declarations.get(premise.name)
                if used is not None and used.name not in reached:
                    reached[used.name] = used
                    pending.append(used)
    return tuple(reached.values())


def judgment_signature(
    declaration: surface.JudgmentDecl,
    declarations: Mapping[str, surface.JudgmentDecl],
    signatures: Mapping[str, Signature],
) -> Signature:
    """The signature a judgment is derived over.

    Its rules use the terms of its own arguments and of its premises'
    arguments, so the signature has the sorts of every judgment it reaches.

    Parameters
    ----------
    declaration : JudgmentDecl
        The judgment.
    declarations : Mapping of str to JudgmentDecl
        The module's judgments by name.
    signatures : Mapping of str to Signature
        The module's signatures.

    Returns
    -------
    Signature
        The signature that has every such sort, and of a signature and its
        extensions the one the others extend.

    Raises
    ------
    CompileError
        If no signature, or more than one, has every such sort.
    """
    reached = _reached_declarations(declaration, declarations)
    wanted = {
        argument.argument if argument.sort == "Context" else argument.sort
        for item in reached
        for argument in item.arguments
    }
    having = [
        signature for signature in signatures.values() if wanted <= set(signature.sorts)
    ]
    # An extension has the sorts of the signature it extends, which stays the
    # one a judgment over those sorts is about.
    names = {signature.name for signature in having}
    owners = [
        signature
        for signature in having
        if names.isdisjoint(item.owner for item in signature.inherited)
    ]
    if len(owners) != 1:
        found = sorted(s.name for s in owners)
        used = ", ".join(repr(item.name) for item in reached[1:])
        raise CompileError(
            f"judgment {declaration.name!r}: its sorts"
            f"{f' and those of {used}, which its rules use,' if used else ''} "
            f"{sorted(s for s in wanted if s)} "
            f"must all belong to one signature, found {found or 'none'}",
            declaration.line,
            declaration.col,
            code="qiec-unbound",
        )
    return owners[0]


def _form(declaration: surface.JudgmentDecl) -> JudgmentForm:
    """The judgment form of a declaration.

    Parameters
    ----------
    declaration : JudgmentDecl
        The judgment.

    Returns
    -------
    JudgmentForm
        Its moded arguments.

    Raises
    ------
    CompileError
        If a context has no entry sort or another sort takes one.
    """
    arguments = []
    for argument in declaration.arguments:
        if argument.sort == "Context":
            if argument.argument is None:
                raise CompileError(
                    f"judgment {declaration.name!r}: context {argument.name!r} "
                    "names its entry sort, as in `Context[Type]`",
                    declaration.line,
                    declaration.col,
                )
            arguments.append(
                JudgmentArgument(
                    name=argument.name,
                    sort=argument.argument,
                    mode=argument.mode,
                    context=True,
                )
            )
            continue
        if argument.argument is not None:
            raise CompileError(
                f"judgment {declaration.name!r}: sort {argument.sort!r} takes no "
                "argument; only `Context[T]` does",
                declaration.line,
                declaration.col,
                code="qiec-kind",
            )
        arguments.append(
            JudgmentArgument(name=argument.name, sort=argument.sort, mode=argument.mode)
        )
    return JudgmentForm(
        name=declaration.name,
        arguments=tuple(arguments),
        budget=_budget(declaration),
    )


def _budget(declaration: surface.JudgmentDecl) -> int | None:
    """The greatest height of derivations a judgment states.

    Parameters
    ----------
    declaration : JudgmentDecl
        The judgment.

    Returns
    -------
    int or None
        The value of its option ``budget``, ``None`` without one.

    Raises
    ------
    CompileError
        If the option is stated twice or is not a positive integer.
    """
    stated = [option for option in declaration.options if option.key == "budget"]
    if not stated:
        return None
    option = stated[-1]
    value = option.value
    if (
        len(stated) > 1
        or not isinstance(value, surface.OptionNumber)
        or not float(value.value).is_integer()
        or value.value < 1
    ):
        raise CompileError(
            f"judgment {declaration.name!r}: budget is one positive integer, the "
            "greatest height of a derivation",
            option.line,
            option.col,
        )
    return int(value.value)


def compile_judgments(
    declarations: Sequence[surface.JudgmentDecl],
    signatures: Mapping[str, Signature],
) -> dict[str, JudgmentSystem]:
    """Build and mode-check the judgment systems of a module.

    The system of a signature holds the judgments over it and those over the
    signatures it extends, so a rule of one may use another as a premise. An
    inherited sort has the same terms in the extension, and a judgment over it
    the same derivations.

    Parameters
    ----------
    declarations : Sequence of JudgmentDecl
        The module's judgments.
    signatures : Mapping of str to Signature
        Its signatures.

    Returns
    -------
    dict of str to JudgmentSystem
        Each judgment's system, by judgment name.

    Raises
    ------
    CompileError
        If a judgment is ill-formed or ill-moded, located at its rule or
        declaration.
    """
    owners: dict[str, Signature] = {}
    own: dict[str, str] = {}
    by_name = {declaration.name: declaration for declaration in declarations}
    for declaration in declarations:
        signature = judgment_signature(declaration, by_name, signatures)
        owners[signature.name] = signature
        own[declaration.name] = signature.name
    groups = {
        name: [
            declaration
            for declaration in declarations
            if own[declaration.name]
            in {name, *(item.owner for item in signature.inherited)}
        ]
        for name, signature in owners.items()
    }
    systems: dict[str, JudgmentSystem] = {}
    for name, group in groups.items():
        signature = owners[name]
        forms = {declaration.name: _form(declaration) for declaration in group}
        rules: list[JudgmentRule] = []
        for declaration in group:
            for option in declaration.options:
                if option.key not in _JUDGMENT_OPTIONS:
                    raise CompileError(
                        f"judgment {declaration.name!r}: unknown option {option.key!r}",
                        option.line,
                        option.col,
                    )
            for rule in declaration.rules:
                rules.append(_rule(declaration, rule, forms, signature))
        try:
            system = JudgmentSystem(signature, tuple(forms.values()), tuple(rules))
        except JudgmentError as error:
            located = _locate(error, group)
            raise CompileError(
                str(error), located[0], located[1], code="qiec-kind"
            ) from error
        for declaration in group:
            if own[declaration.name] == name:
                systems[declaration.name] = system
    return systems


def _locate(
    error: JudgmentError, group: Sequence[surface.JudgmentDecl]
) -> tuple[int, int]:
    """The source position of the rule a judgment error names.

    Parameters
    ----------
    error : JudgmentError
        The error.
    group : Sequence of JudgmentDecl
        The judgments checked together.

    Returns
    -------
    tuple of int
        The rule's line and column, or the first declaration's.
    """
    text = str(error)
    for declaration in group:
        for rule in declaration.rules:
            if f"rule {rule.name!r}" in text:
                return rule.line, rule.col
    return group[0].line, group[0].col


def _rule(
    declaration: surface.JudgmentDecl,
    rule: surface.JudgmentRuleDecl,
    forms: Mapping[str, JudgmentForm],
    signature: Signature,
) -> JudgmentRule:
    """Build one rule from its written atoms.

    Parameters
    ----------
    declaration : JudgmentDecl
        Its judgment.
    rule : JudgmentRuleDecl
        The rule.
    forms : Mapping of str to JudgmentForm
        The judgments of its system.
    signature : Signature
        The signature.

    Returns
    -------
    JudgmentRule
        The rule.

    Raises
    ------
    CompileError
        If an atom does not resolve or the rule concludes another judgment.
    """
    owner = f"judgment {declaration.name!r}, rule {rule.name!r}"
    weight = 0.0
    for option in rule.options:
        if option.key not in _RULE_OPTIONS:
            raise CompileError(
                f"{owner}: unknown rule option {option.key!r}", option.line, option.col
            )
        if not isinstance(option.value, surface.OptionNumber):
            raise CompileError(
                f"{owner}: weight is a log weight number", option.line, option.col
            )
        weight = float(option.value.value)
    try:
        premises = tuple(build_atom(p, forms, signature) for p in rule.premises)
        conclusion = build_atom(rule.conclusion, forms, signature)
    except JudgmentError as error:
        raise CompileError(
            f"{owner}: {error}", rule.line, rule.col, code="qiec-kind"
        ) from error
    if conclusion.judgment != declaration.name:
        raise CompileError(
            f"{owner}: a rule of {declaration.name!r} concludes "
            f"{declaration.name!r}, not {conclusion.judgment!r}",
            rule.line,
            rule.col,
        )
    return JudgmentRule(
        name=rule.name,
        premises=premises,
        conclusion=conclusion,
        schematic=rule.schematic,
        weight=weight,
        line=rule.line,
        col=rule.col,
    )


def logical_form(
    node: surface.LetExprNode,
    signature: Signature,
    scope: tuple[Binding, ...] = (),
) -> TermArg:
    """Read a lexical entry's logical form as a term of a signature.

    Parameters
    ----------
    node : LetExprNode
        The logical form.
    signature : Signature
        The signature.
    scope : tuple of tuple of str and str
        The name and the sort of each bound variable in scope, outermost
        first.

    Returns
    -------
    TermArg
        The term, or a data leaf.

    Raises
    ------
    JudgmentFailure
        If the form is not a term of the signature.
    """
    if isinstance(node, surface.LetExprString):
        return node.value
    if isinstance(node, surface.LetExprLiteral):
        if not node.integral:
            raise JudgmentFailure("a logical form's number must be an integer")
        return int(node.value)
    if isinstance(node, surface.LetExprVar):
        for position in reversed(range(len(scope))):
            if scope[position][0] == node.name:
                sorts = tuple(sort for _, sort in scope)
                return bound_var(sorts[position], argument_index(sorts, position))
        constructor = signature.constructors.get(node.name)
        if constructor is not None and not constructor.arity:
            return Term(op=node.name)
        raise JudgmentFailure(
            f"{node.name!r} is neither a bound variable nor a nullary constructor of "
            f"syntax {signature.name!r}"
        )
    if isinstance(node, surface.LetExprCall):
        constructor = signature.constructors.get(node.func)
        if constructor is None:
            raise JudgmentFailure(
                f"{node.func!r} is not a constructor of signature {signature.name!r}"
            )
        written = list(node.args)
        arguments: list[TermArg] = []
        for position in range(constructor.arity):
            names: list[Binding] = []
            for variable in constructor.bound_at(position):
                if not written or not isinstance(written[0], surface.LetExprVar):
                    raise JudgmentFailure(
                        f"{node.func!r} binds variables at argument {position + 1}; "
                        "write their names before it"
                    )
                head = written.pop(0)
                assert isinstance(head, surface.LetExprVar)
                names.append((head.name, variable.sort))
            if not written:
                raise JudgmentFailure(
                    f"{node.func!r} takes {constructor.arity} arguments"
                )
            value = logical_form(written.pop(0), signature, scope + tuple(names))
            arguments.append(
                index_or_term(value, constructor.domain[position], signature)
            )
        if written:
            raise JudgmentFailure(f"{node.func!r} takes {constructor.arity} arguments")
        return Term(op=node.func, args=tuple(arguments))
    raise JudgmentFailure(
        f"a {type(node).__name__} is not part of a logical form over a signature"
    )


def discharge_lexicon(
    judgment: str,
    system: JudgmentSystem,
    deduction: surface.DeductionDecl,
) -> None:
    """Type every lexical entry of a deduction in the empty context.

    Parameters
    ----------
    judgment : str
        The typing judgment.
    system : JudgmentSystem
        Its system.
    deduction : DeductionDecl
        The deduction whose lexicon it checks.

    Raises
    ------
    CompileError
        If an entry's logical form is not a term or has no typing, located
        at the entry, with the constraint that could not be solved.
    """
    form = system.forms[judgment]
    contexts = [a for a in form.arguments if a.context]
    if len(form.arguments) != 3 or len(contexts) != 1:
        raise CompileError(
            f"judgment {judgment!r} checks a lexicon as Ty(ctx, term, type)",
            deduction.line,
            deduction.col,
        )
    for entry in deduction.lexicon:
        words = ", ".join(repr(w) for w in entry.words)
        if entry.lf is None:
            raise CompileError(
                f"deduction {deduction.name!r}: lexical judgment {judgment!r} "
                f"needs a logical form for {words}",
                entry.line,
                entry.col,
            )
        try:
            term = logical_form(entry.lf, system.signature)
            if not isinstance(term, Term) or term.op == BOUND_VAR:
                raise JudgmentFailure("a logical form is a closed term")
            arguments: list[ContextValue | Term | None] = []
            for argument in form.arguments:
                if argument.context:
                    arguments.append(ContextValue(entries=()))
                elif argument.mode == "in":
                    arguments.append(term)
                else:
                    arguments.append(None)
            system.derivations(system.goal(judgment, *arguments), limit=1)
        except JudgmentFailure as error:
            raise CompileError(
                f"deduction {deduction.name!r}: lexicon entry for {words} has no "
                f"derivation in judgment {judgment!r}: {error}",
                entry.line,
                entry.col,
            ) from error


def searched_judgments(statements: Sequence[object]) -> frozenset[str]:
    """The judgments a module's compilation searches derivations of.

    Parameters
    ----------
    statements : Sequence[object]
        The module's statements.

    Returns
    -------
    frozenset of str
        Those that check a deduction's lexicon, by their own
        ``[lexicon=G]`` or by the deduction's ``semantics``.
    """
    return frozenset(
        statement.name
        for statement in statements
        if isinstance(statement, surface.JudgmentDecl)
        and any(option.key == "lexicon" for option in statement.options)
    ) | frozenset(
        statement.semantics.judgment
        for statement in statements
        if isinstance(statement, surface.DeductionDecl)
        and statement.semantics is not None
    )


def check_object_languages(
    declarations: Sequence[surface.JudgmentDecl],
    statements: Sequence[object],
    signatures: Mapping[str, Signature],
    theories: Mapping[str, SignatureTheory],
) -> dict[str, JudgmentSystem]:
    """Build a module's judgments, bind them to theories, and check lexicons.

    Every route that compiles a module checks its judgments here, so the
    categorical compiler and the QIEC elaboration accept and refuse the
    same rule sets.

    Parameters
    ----------
    declarations : Sequence of JudgmentDecl
        The module's judgments.
    statements : Sequence[object]
        The module's statements, for the deductions a judgment's
        ``[lexicon=G]`` checks.
    signatures : Mapping of str to Signature
        The module's signatures.
    theories : Mapping of str to SignatureTheory
        The theories of its signatures' equations, whose typing judgments
        are bound here.

    Returns
    -------
    dict of str to JudgmentSystem
        Each judgment's system, by judgment name.

    Raises
    ------
    CompileError
        If a judgment is ill-formed or ill-moded, a theory's typing
        judgment is missing, a judgment that checks a lexicon neither
        descends nor states a budget, or a checked entry has no typing.
    """
    systems = compile_judgments(declarations, signatures)
    for theory in theories.values():
        try:
            theory.attach_judgments(systems)
        except RewriteError as error:
            raise CompileError(str(error)) from error
    deductions = {
        statement.name: statement
        for statement in statements
        if isinstance(statement, surface.DeductionDecl)
    }
    for declaration in declarations:
        for option in declaration.options:
            if option.key != "lexicon":
                continue
            if not isinstance(option.value, surface.OptionName):
                raise CompileError(
                    f"judgment {declaration.name!r}: lexicon names a deduction",
                    option.line,
                    option.col,
                )
            deduction = deductions.get(option.value.value)
            if deduction is None:
                raise CompileError(
                    f"judgment {declaration.name!r}: no deduction "
                    f"{option.value.value!r} to check",
                    option.line,
                    option.col,
                    code="qiec-unbound",
                )
            system = systems[declaration.name]
            try:
                system.require_bounded(declaration.name)
            except JudgmentError as error:
                raise CompileError(
                    str(error), declaration.line, declaration.col, code="qiec-kind"
                ) from error
            discharge_lexicon(declaration.name, system, deduction)
    return systems


__all__ = [
    "check_object_languages",
    "compile_judgments",
    "compile_theory",
    "discharge_lexicon",
    "judgment_signature",
    "logical_form",
    "searched_judgments",
]
