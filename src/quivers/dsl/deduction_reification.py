"""Item families of deduction signatures, inclusions, and copaired folds.

A deduction signature ``S`` that derives classes (``deduction signature S
deriving (Quote[Term via q])``) has an item family of its own, ``S.Item``,
whose constructors are its atoms: the term algebra of the core. Every
composed deduction ``G`` extending ``S`` then gets

* the inclusion ``G.include.S : S.Item -> G.Item``, the unique fold sending
  each core constructor to the constructor of ``G`` it is (its item family
  is ``Item[S | rho]``: the core's constructors and the extension's);
* every class ``S`` derives, derived for ``G.Item`` too. A class derived
  through morphisms (a fold, as ``Quote`` is) is copaired: ``G``'s own
  ``via`` morphisms, then the core's, each clause renamed from the
  constructor's declaring origin (``S.Fwd``, ``Lexicon.dog``) to ``G``'s
  constructor (``G.Fwd``). The first clause for a constructor wins, so an
  extension may give a core constructor an algebra of its own; a
  constructor with no clause in any part is refused, naming the
  declaration that introduces it. There is no default clause.
* the naturality law of each such fold along the inclusion, generated as a
  ``property``: for every core item ``x``, the core's fold of ``x`` equals
  the extension's fold of ``G.include.S(x)``, compared by the target's
  ``eq``. The law fails exactly when an extension's own clause for a core
  constructor disagrees with the core's.

Everything here is surface QVR generated from the composed deduction, so
it elaborates and checks like hand-written code.
"""

from __future__ import annotations

from collections.abc import Mapping

from quivers.dsl.ast_nodes import (
    DeductionCore,
    DeductionDecl,
    DerivingClass,
    DerivingDecl,
    LexiconCategoryFixed,
    MetaDecl,
    Module,
    ObjectExpr,
    QiecComputationDecl,
    QiecFamilyDecl,
    Statement,
    TestDecl,
)
from quivers.dsl.compiler._deduction_positions import (
    pattern_arguments,
    pattern_symbol,
    position_slots,
)
from quivers.dsl.emit import static_argument_to_source
from quivers.dsl.parser import parse
from quivers.qiec.names import member_name

#: The generated family name each declaring placeholder stands for.
_FAMILY = "__deduction_family"


class ReificationError(ValueError):
    """A signature whose item family or folds cannot be generated.

    Parameters
    ----------
    message : str
        What is wrong.
    line : int
        Where.
    col : int
        Where.
    """

    def __init__(self, message: str, line: int, col: int) -> None:
        super().__init__(message)
        self.line = line
        self.col = col


def slot_sorts(
    decl: DeductionDecl, *, lexicalized: bool | None = None
) -> dict[str, tuple[str, ...]]:
    """Each symbol of a deduction and the sorts of its slots.

    A slot is ``Int`` where it holds a chart position (`position_slots`)
    and an item otherwise; an atom never applied is nullary. This is the
    item family the deduction's elaboration declares.

    Parameters
    ----------
    decl : DeductionDecl
        A composed deduction.
    lexicalized : bool | None
        Whether to read it as reading a sentence through a lexicon
        (`position_slots`); ``None`` reads that from the deduction.

    Returns
    -------
    dict[str, tuple[str, ...]]
        ``"int"`` or ``"item"`` per slot, by symbol, in declaration order.
    """
    arities: dict[str, int] = {atom: 0 for atom in decl.atoms}

    def visit(expr: ObjectExpr) -> None:
        symbol = pattern_symbol(expr)
        if symbol is None:
            return
        arguments = pattern_arguments(expr)
        arities[symbol] = max(arities.get(symbol, 0), len(arguments))
        for argument in arguments:
            visit(argument)

    for rule in decl.rules:
        for pattern in (*rule.premises, rule.conclusion):
            visit(pattern)
    for entry in decl.lexicon:
        if isinstance(entry.category, LexiconCategoryFixed):
            visit(entry.category.category)
    flags = position_slots(decl, lexicalized=lexicalized)
    sorts: dict[str, tuple[str, ...]] = {}
    for symbol, arity in arities.items():
        marks = flags.get(symbol, [])
        sorts[symbol] = tuple(
            "int" if position < len(marks) and marks[position] else "item"
            for position in range(arity)
        )
    return sorts


def _origin_names(decl: DeductionDecl) -> dict[str, str]:
    """Each symbol's declaring origin."""
    return {origin.symbol: origin.origin for origin in decl.origins}


def _class_key(item: DerivingClass) -> str:
    """A class with its static arguments, as written."""
    arguments = ", ".join(
        static_argument_to_source(argument) for argument in item.static_arguments
    )
    return f"{item.name}[{arguments}]" if arguments else item.name


def _member(item: DerivingClass) -> str:
    """The member a class derives: its name in snake case."""
    out: list[str] = []
    for index, char in enumerate(item.name):
        if char.isupper() and index:
            out.append("_")
        out.append(char.lower())
    return "".join(out)


def _string(text: str) -> str:
    """A QVR string literal."""
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _parse_statements(source: str, line: int, col: int) -> tuple[Statement, ...]:
    """Parse generated declarations, located at the deduction that needs them."""
    return tuple(
        statement.with_(line=line, col=col) for statement in parse(source).statements
    )


def _family(
    core: DeductionCore,
    sorts: Mapping[str, tuple[str, ...]],
    deduction: DeductionDecl,
) -> QiecFamilyDecl:
    """The core's item family, its constructors typed as the extension types them."""
    family = member_name(core.name, "Item")
    lines = [f"family {_FAMILY} : Type"]
    for position, symbol in enumerate(core.symbols):
        fields = ["Int" if sort == "int" else family for sort in sorts.get(symbol, ())]
        signature = " * ".join(fields) + f" -> {family}" if fields else family
        lines.append(f"    constructor __c{position} : {signature}")
    (statement,) = _parse_statements(
        "\n".join(lines) + "\n", deduction.line, deduction.col
    )
    assert isinstance(statement, QiecFamilyDecl)
    constructors = tuple(
        constructor.with_(
            name=member_name(core.name, symbol), line=deduction.line, col=deduction.col
        )
        for constructor, symbol in zip(
            statement.constructors, core.symbols, strict=True
        )
    )
    return statement.with_(name=family, constructors=constructors)


def _inclusion(
    core: DeductionCore, sorts: Mapping[str, tuple[str, ...]], deduction: DeductionDecl
) -> QiecComputationDecl:
    """``G.include.S``: each core constructor to the extension's own."""
    name = member_name(deduction.name, "include", core.name)
    core_item = member_name(core.name, "Item")
    item = member_name(deduction.name, "Item")
    lines = [f"define __include(x : {core_item}) : {item} !{{}} =", "    case x"]
    for symbol in core.symbols:
        fields = sorts.get(symbol, ())
        source = member_name(core.name, symbol)
        target = member_name(deduction.name, symbol)
        if not fields:
            lines += [f"        {source} =>", f"            return {target}"]
            continue
        names = [f"a{position}" for position in range(len(fields))]
        lines.append(f"        {source}({', '.join(names)}) =>")
        images: list[str] = []
        for position, sort in enumerate(fields):
            if sort == "int":
                images.append(names[position])
                continue
            lines.append(f"            let b{position} <- {name}({names[position]})")
            images.append(f"b{position}")
        lines.append(f"            return {target}({', '.join(images)})")
    (statement,) = _parse_statements(
        "\n".join(lines) + "\n", deduction.line, deduction.col
    )
    assert isinstance(statement, QiecComputationDecl)
    return statement.with_(name=name)


def _algebra(
    item: DerivingClass,
    parts: tuple[str, ...],
    deduction: DeductionDecl,
    renaming: Mapping[str, str],
    origins: Mapping[str, str],
    index: int,
) -> tuple[Statement, ...]:
    """The meta computations copairing a fold's morphisms for an extension.

    Parameters
    ----------
    item : DerivingClass
        The class, as the core derives it.
    parts : tuple[str, ...]
        The ``via`` morphisms, the extension's own first, then the cores'.
    deduction : DeductionDecl
        The extension.
    renaming : Mapping[str, str]
        Each origin-qualified constructor name to the extension's.
    origins : Mapping[str, str]
        Each extension constructor to the declaration introducing it.
    index : int
        The class's position, which keeps the generated names apart.

    Returns
    -------
    tuple[Statement, ...]
        ``meta define`` declarations; the first is the copaired morphism.
    """
    base = member_name(deduction.name, f"algebra{index}")
    names = {
        "algebra": base,
        "clauses": member_name(base, "clauses"),
        "rename": member_name(base, "rename"),
        "name": member_name(base, "name"),
        "has": member_name(base, "has"),
        "missing": member_name(base, "missing"),
        "origin": member_name(base, "origin"),
    }
    family = member_name(deduction.name, "Item")
    sequence = "SeqNil"
    for position in reversed(range(len(parts))):
        sequence = f"SeqCons(m{position}, {sequence})"
    constructors = "SeqNil"
    for constructor in reversed(tuple(origins)):
        constructors = f"SeqCons({_string(constructor)}, {constructors})"
    lines: list[str] = [
        "meta define __algebra : Morph !{refusal} =",
        *(f"    let m{position} <- {part}()" for position, part in enumerate(parts)),
        f"    let clauses <- {names['clauses']}({sequence})",
        f"    let missing <- {names['missing']}(clauses, {constructors})",
        "    case missing",
        "        SeqCons(constructor, _) =>",
        f"            let origin <- {names['origin']}(constructor)",
        f"            let refused <- refuse[Morph]({_string(f'the fold {_class_key(item)} over {family} has no algebra for constructor ')} + constructor + {_string(', which ')} + origin + {_string(' introduces; give it a clause in a via morphism')})",
        "            return refused",
        "        SeqNil =>",
        "            return Morph(clauses)",
        "",
        "meta define __clauses(parts : Seq[Morph]) : Seq[MorphClause] !{} =",
        "    case parts",
        "        SeqNil =>",
        "            return SeqNil",
        "        SeqCons(Morph(clauses), rest) =>",
        f"            let tail <- {names['clauses']}(rest)",
        f"            let renamed <- {names['rename']}(clauses, tail)",
        "            return renamed",
        "",
        "meta define __rename(clauses : Seq[MorphClause], tail : Seq[MorphClause]) : Seq[MorphClause] !{} =",
        "    case clauses",
        "        SeqNil =>",
        "            return tail",
        "        SeqCons(MorphClause(constructor, template), rest) =>",
        f"            let renamed <- {names['rename']}(rest, tail)",
        f"            let own <- {names['name']}(constructor)",
        "            return SeqCons(MorphClause(own, template), renamed)",
        "",
        "meta define __name(constructor : String) : String !{} =",
        "    case constructor",
        *(
            line
            for source, target in renaming.items()
            for line in (
                f"        {_string(source)} =>",
                f"            return {_string(target)}",
            )
        ),
        "        _ =>",
        "            return constructor",
        "",
        "meta define __has(clauses : Seq[MorphClause], constructor : String) : Bool !{} =",
        "    case clauses",
        "        SeqNil =>",
        "            return false",
        "        SeqCons(MorphClause(name, _), rest) =>",
        "            if name == constructor then",
        "                return true",
        "            else",
        f"                let found <- {names['has']}(rest, constructor)",
        "                return found",
        "",
        "meta define __missing(clauses : Seq[MorphClause], constructors : Seq[String]) : Seq[String] !{} =",
        "    case constructors",
        "        SeqNil =>",
        "            return SeqNil",
        "        SeqCons(constructor, rest) =>",
        f"            let found <- {names['has']}(clauses, constructor)",
        "            if found then",
        f"                let others <- {names['missing']}(clauses, rest)",
        "                return others",
        "            else",
        "                return SeqCons(constructor, SeqNil)",
        "",
        "meta define __origin(constructor : String) : String !{} =",
        "    case constructor",
        *(
            line
            for constructor, origin in origins.items()
            for line in (
                f"        {_string(constructor)} =>",
                f"            return {_string(origin)}",
            )
        ),
        "        _ =>",
        f"            return {_string(deduction.name)}",
    ]
    statements = _parse_statements(
        "\n".join(lines) + "\n", deduction.line, deduction.col
    )
    placeholders = {
        "__algebra": names["algebra"],
        "__clauses": names["clauses"],
        "__rename": names["rename"],
        "__name": names["name"],
        "__has": names["has"],
        "__missing": names["missing"],
        "__origin": names["origin"],
    }
    renamed: list[Statement] = []
    for statement in statements:
        assert isinstance(statement, MetaDecl)
        declaration = statement.declaration
        assert isinstance(declaration, QiecComputationDecl)
        renamed.append(
            statement.with_(
                declaration=declaration.with_(name=placeholders[declaration.name])
            )
        )
    return tuple(renamed)


def _naturality(
    item: DerivingClass, core: DeductionCore, deduction: DeductionDecl
) -> TestDecl:
    """The law that a fold of an extension restricts to the core's fold."""
    if len(item.static_arguments) != 1:
        raise ReificationError(
            f"deduction signature {core.name} derives {_class_key(item)} through "
            "morphisms; a fold along a signature morphism has one target type",
            item.line or deduction.line,
            item.col or deduction.col,
        )
    target = static_argument_to_source(item.static_arguments[0])
    member = _member(item)
    core_item = member_name(core.name, "Item")
    item_family = member_name(deduction.name, "Item")
    include = member_name(deduction.name, "include", core.name)
    title = f"{member} of {core_item} is natural along its inclusion into {item_family}"
    source = (
        f"property {_string(title)} forall (x : {core_item}) =\n"
        f"    expect {member_name(target, 'eq')}("
        f"{member_name(core_item, member)}(x), "
        f"{member_name(item_family, member)}({include}(x)))\n"
    )
    (test,) = parse(source).tests
    return test.with_(line=deduction.line, col=deduction.col)


def reify_cores(module: Module) -> Module:
    """Generate the core families, inclusions, folds, and laws of a module.

    Parameters
    ----------
    module : Module
        A module whose deductions are composed.

    Returns
    -------
    Module
        The module itself when no extended signature derives a class;
        otherwise the module with each such signature's item family and
        its classes, each extension's inclusion and copaired classes, and
        the naturality law of each fold.

    Raises
    ------
    ReificationError
        If a signature deriving classes declares binders, two extensions
        type a core constructor differently, or a fold names more than one
        target type.
    """
    if not any(
        isinstance(statement, DeductionDecl)
        and any(core.deriving for core in statement.cores)
        for statement in module.statements
    ):
        return module
    families: dict[str, tuple[QiecFamilyDecl, str]] = {}
    generated: list[Statement] = []
    laws: list[TestDecl] = []
    statements: list[Statement] = []
    for statement in module.statements:
        if not (
            isinstance(statement, DeductionDecl)
            and any(core.deriving for core in statement.cores)
        ):
            statements.append(statement)
            continue
        deduction = statement
        if deduction.binders:
            raise ReificationError(
                f"deduction {deduction.name}: its signatures derive classes, which "
                "needs the inclusion of their first-order item families; a deduction "
                "with binders has none",
                deduction.line,
                deduction.col,
            )
        sorts = slot_sorts(deduction)
        origins = _origin_names(deduction)
        cores = {core.name for core in deduction.cores}
        own_constructors = {
            member_name(deduction.name, symbol): (
                f"deduction {origin}"
                if origin == deduction.name
                else f"deduction signature {origin}"
                if origin in cores
                else f"lexicon module {origin}"
            )
            for symbol, origin in origins.items()
        }
        renaming = {
            member_name(origin, symbol): member_name(deduction.name, symbol)
            for symbol, origin in origins.items()
            if origin != deduction.name
        }
        derived = {_class_key(item): item for item in deduction.deriving}
        inherited: dict[str, list[str]] = {}
        for core in reversed(deduction.cores):
            if not core.deriving:
                continue
            family = _family(core, sorts, deduction)
            known = families.get(core.name)
            if known is not None and known[0].with_(line=0, col=0) != family.with_(
                line=0, col=0
            ):
                raise ReificationError(
                    f"deductions {known[1]} and {deduction.name} both extend "
                    f"{core.name} but type its constructors differently, so "
                    f"{member_name(core.name, 'Item')} would be two families",
                    deduction.line,
                    deduction.col,
                )
            if known is None:
                families[core.name] = (family, deduction.name)
                generated.append(family)
                generated.append(
                    DerivingDecl(
                        classes=core.deriving,
                        family=member_name(core.name, "Item"),
                        line=deduction.line,
                        col=deduction.col,
                    )
                )
            generated.append(_inclusion(core, sorts, deduction))
            for item in core.deriving:
                inherited.setdefault(_class_key(item), []).extend(item.morphisms)
        classes: list[DerivingClass] = []
        for position, (key, morphisms) in enumerate(inherited.items()):
            own = derived.pop(key, None)
            template = (
                own
                if own is not None
                else next(
                    item
                    for core in deduction.cores
                    for item in core.deriving
                    if _class_key(item) == key
                )
            )
            if not morphisms and (own is None or not own.morphisms):
                classes.append(template.with_(morphisms=()))
                continue
            parts = (*(own.morphisms if own is not None else ()), *morphisms)
            algebra = _algebra(
                template, parts, deduction, renaming, own_constructors, position
            )
            generated.extend(algebra)
            first = algebra[0]
            assert isinstance(first, MetaDecl)
            classes.append(template.with_(morphisms=(first.declaration.name,)))
            for core in deduction.cores:
                if any(
                    _class_key(item) == key and item.morphisms for item in core.deriving
                ):
                    laws.append(_naturality(template, core, deduction))
        classes.extend(derived.values())
        statements.append(
            deduction.with_(
                deriving=tuple(classes),
                cores=tuple(core.with_(deriving=()) for core in deduction.cores),
            )
        )
    first = next(
        index
        for index, statement in enumerate(statements)
        if isinstance(statement, DeductionDecl) and statement.cores
    )
    statements[first + 1 : first + 1] = generated
    return module.with_(statements=tuple(statements), tests=(*module.tests, *laws))


__all__ = ["ReificationError", "reify_cores", "slot_sorts"]
