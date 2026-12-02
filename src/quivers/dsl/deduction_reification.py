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

Binders take part like other constructors: a term's bound variables are
items ``bound(k)`` numbered canonically in binding order, so the item term
algebra is first-order, alpha-equivalent terms are equal items, and the
inclusion, which keeps every number, preserves binding.

``S.Item`` is one family per module, typed as the extensions type it. The
classes ``S`` derives are folds whose clauses read each slot at one type, so
when two extensions give an open slot of ``S`` (`slot_classes`) different
sorts, one a position and the other an item, no one algebra serves both;
that is refused, and the classes belong in a signature for each sort.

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
    LetExprCall,
    LetExprNode,
    LexiconCategoryFixed,
    MetaDecl,
    Module,
    ObjectExpr,
    QiecComputationDecl,
    QiecFamilyDecl,
    Statement,
    TestDecl,
    TypeName,
)
from quivers.dsl.compiler._deduction_positions import (
    BOUND_SYMBOL,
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


def _arities(decl: DeductionDecl) -> dict[str, int]:
    """Each symbol of a deduction and how many slots it has.

    The symbols are its atoms, its binder constructors, and, when it
    declares binders, `BOUND_SYMBOL`, the item of a canonically numbered
    bound variable. An atom's arity is the one its rules, its lexicon's
    categories, and its lexicon's logical forms apply it at; an atom never
    applied is nullary.
    """
    arities: dict[str, int] = {atom: 0 for atom in decl.atoms}
    arities.update({binder: 0 for binder in decl.binders})
    if decl.binders:
        arities[BOUND_SYMBOL] = 1

    def visit(expr: ObjectExpr) -> None:
        symbol = pattern_symbol(expr)
        if symbol is None:
            return
        arguments = pattern_arguments(expr)
        arities[symbol] = max(arities.get(symbol, 0), len(arguments))
        for argument in arguments:
            visit(argument)

    def form(node: LetExprNode) -> None:
        if isinstance(node, LetExprCall):
            arities[node.func] = max(arities.get(node.func, 0), len(node.args))
            for argument in node.args:
                form(argument)

    for rule in decl.rules:
        for pattern in (*rule.premises, rule.conclusion):
            visit(pattern)
    for entry in decl.lexicon:
        if isinstance(entry.category, LexiconCategoryFixed):
            visit(entry.category.category)
        form(entry.lf)
    return arities


def slot_sorts(decl: DeductionDecl) -> dict[str, tuple[str, ...]]:
    """Each symbol of a deduction and the sorts of its slots.

    A slot is ``Int`` where it holds a chart position (`position_slots`)
    or a bound variable's number, and an item otherwise. This is the item
    family the deduction's elaboration declares.

    Parameters
    ----------
    decl : DeductionDecl
        A composed deduction.

    Returns
    -------
    dict[str, tuple[str, ...]]
        ``"int"`` or ``"item"`` per slot, by symbol: atoms in declaration
        order, then binders, then the bound-variable item.
    """
    flags = position_slots(decl)
    sorts: dict[str, tuple[str, ...]] = {}
    for symbol, arity in _arities(decl).items():
        if symbol == BOUND_SYMBOL and decl.binders:
            sorts[symbol] = ("int",)
            continue
        marks = flags.get(symbol, [])
        sorts[symbol] = tuple(
            "int" if position < len(marks) and marks[position] else "item"
            for position in range(arity)
        )
    return sorts


def slot_classes(decl: DeductionDecl) -> dict[str, tuple[str, ...]]:
    """The slot sorts a deduction signature fixes, and those it leaves open.

    A signature has no lexicon of its own, so whether a slot holds a chart
    position may be decided only by the deduction extending it: ``span``'s
    first two slots are positions in a deduction that reads a sentence
    through a lexicon and items in one that takes its axioms as input. A
    slot is

    * ``"int"`` when the signature's rules make it a position (a numeral
      fills it, or a variable shared with such a slot);
    * ``"item"`` when they fill it with an atom or an application (which
      no position slot holds), when it is a binder's bound variable, or
      when a variable connects it with such a slot;
    * ``"slot<k>"`` otherwise: one of the open classes, numbered in order
      of appearance, of slots the rules connect by shared variables. Every
      slot of a class has one sort in any deduction extending the
      signature, since a shared variable fills them all, and that sort is
      the extension's to fix.

    Parameters
    ----------
    decl : DeductionDecl
        A deduction signature's atoms, binders, and rules (schema
        instances included), as a deduction with no lexicon.

    Returns
    -------
    dict[str, tuple[str, ...]]
        The sort or class of each slot, by symbol, ordered as `slot_sorts`.
    """
    arities = _arities(decl)
    flags = position_slots(decl)
    atoms = frozenset(decl.atoms) | frozenset(decl.binders)
    parent: dict[tuple[str, int], tuple[str, int]] = {}

    def find(slot: tuple[str, int]) -> tuple[str, int]:
        while parent.setdefault(slot, slot) != slot:
            slot = parent[slot]
        return slot

    def union(left: tuple[str, int], right: tuple[str, int]) -> None:
        parent[find(left)] = find(right)

    forced: dict[tuple[str, int], str] = {}
    for symbol, marks in flags.items():
        for position, positional in enumerate(marks):
            if positional:
                forced[(symbol, position)] = "int"
    for binder in decl.binders:
        if arities.get(binder, 0):
            forced.setdefault((binder, 0), "item")
    for rule in decl.rules:
        variables: dict[str, tuple[str, int]] = {}

        def visit(expr: ObjectExpr) -> None:
            symbol = pattern_symbol(expr)
            if symbol is None:
                return
            for position, argument in enumerate(pattern_arguments(expr)):
                slot = (symbol, position)
                find(slot)
                if isinstance(argument, TypeName) and argument.name not in atoms:
                    if argument.name.isdigit():
                        forced[slot] = "int"
                    elif argument.name in variables:
                        union(slot, variables[argument.name])
                    else:
                        variables[argument.name] = slot
                    continue
                forced.setdefault(slot, "item")
                visit(argument)

        for pattern in (*rule.premises, rule.conclusion):
            visit(pattern)
    decided: dict[tuple[str, int], str] = {}
    for slot, sort in forced.items():
        root = find(slot)
        if decided.get(root) != "int":
            decided[root] = sort
    classes: dict[tuple[str, int], str] = {}
    out: dict[str, tuple[str, ...]] = {}
    for symbol, arity in arities.items():
        if symbol == BOUND_SYMBOL and decl.binders:
            out[symbol] = ("int",)
            continue
        sorts: list[str] = []
        for position in range(arity):
            root = find((symbol, position))
            sort = decided.get(root)
            if sort is None:
                sort = classes.setdefault(root, f"slot{len(classes)}")
            sorts.append(sort)
        out[symbol] = tuple(sorts)
    return out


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


def _core_constructors(
    core: DeductionCore, deduction: DeductionDecl
) -> tuple[str, ...]:
    """The constructors of a signature's item family.

    Its atoms and binders, and, when it has binders, the item of a bound
    variable: a binder's first slot holds that item, numbered canonically
    by binding order, so alpha-equivalent terms are one item and the
    inclusion, which keeps every number, preserves binding.
    """
    binders = frozenset(deduction.binders)
    if any(symbol in binders for symbol in core.symbols):
        return (*core.symbols, BOUND_SYMBOL)
    return core.symbols


def _family(
    core: DeductionCore,
    sorts: Mapping[str, tuple[str, ...]],
    deduction: DeductionDecl,
) -> QiecFamilyDecl:
    """The core's item family, its constructors typed as the extension types them."""
    family = member_name(core.name, "Item")
    lines = [f"family {_FAMILY} : Type"]
    for position, symbol in enumerate(_core_constructors(core, deduction)):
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
            statement.constructors, _core_constructors(core, deduction), strict=True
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
    for symbol in _core_constructors(core, deduction):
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
        If two extensions type a core constructor differently, or a fold
        names more than one target type.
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
        if deduction.binders:
            # The bound-variable item belongs to every part declaring a
            # binder; its description names the first.
            binding = [origins[binder] for binder in deduction.binders]
            own_constructors[member_name(deduction.name, BOUND_SYMBOL)] = (
                own_constructors[member_name(deduction.name, deduction.binders[0])]
            )
            renaming.update(
                {
                    member_name(origin, BOUND_SYMBOL): member_name(
                        deduction.name, BOUND_SYMBOL
                    )
                    for origin in binding
                    if origin != deduction.name
                }
            )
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
                # The signature's derived classes are folds whose clauses
                # read each slot at one type, so one algebra cannot serve an
                # extension where an open slot is a position and another
                # where it is an item: the two need two algebras, hence two
                # signatures.
                raise ReificationError(
                    f"deductions {known[1]} and {deduction.name} both extend "
                    f"{core.name} but give its open slots different sorts, and "
                    f"the classes {core.name} derives read each slot at one "
                    "type; derive them in a signature for each sort",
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


__all__ = ["ReificationError", "reify_cores", "slot_classes", "slot_sorts"]
