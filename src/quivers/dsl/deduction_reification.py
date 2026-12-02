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

The slots ``S``'s rules leave open (`slot_classes`) take the sorts each
extension gives them, and a fold's clauses read each slot at one type, so
the item family is instantiated once per sort assignment: ``S.Item`` when
``S`` has no open slot, else ``S.at_<sorts>.Item`` (``CCGCore.at_int.Item``
for lexicalized extensions, ``CCGCore.at_item.Item`` for those taking
axioms as input), each with its own constructors ``S.at_<sorts>.<atom>``
and its own derived classes. Each extension includes, and states the law
along, its own instantiation; extensions with one assignment share one.
A clause names a core constructor as ``S.<atom>`` whatever the
instantiation.

A core whose every constructor holds an item (``Fwd``, ``Bwd``, and ``span``
with no atom) has no finite item, so its naturality law holds vacuously and
is not generated.

Everything here is surface QVR generated from the composed deduction, so
it elaborates and checks like hand-written code.
"""

from __future__ import annotations

from collections.abc import Mapping

import didactic.api as dx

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
    QiecTypeName,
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
from quivers.qiec.names import MODULE_SEPARATOR, member_name, split_module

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


type _Field = dx.Model | str | int | float | bool | None | tuple[_Field, ...]
"""A field value of a syntax node, as `_respelled` rebuilds it."""


class _Spelling:
    """Placeholders for flat names that source text cannot spell.

    A declaration of an imported module is named ``module.path:name`` in
    the flat program, and ``:`` is no character of a source name, so
    generated source writes a placeholder for such a name and the parsed
    declaration has the placeholder replaced by it (`respelled`).
    """

    def __init__(self) -> None:
        self.names: dict[str, str] = {}

    def __call__(self, name: str) -> str:
        """The spelling of a name in generated source.

        Parameters
        ----------
        name : str
            A flat-program name.

        Returns
        -------
        str
            The name itself when source can spell it, else a placeholder.
        """
        if MODULE_SEPARATOR not in name:
            return name
        for placeholder, spelled in self.names.items():
            if spelled == name:
                return placeholder
        placeholder = f"__deduction_name{len(self.names)}"
        self.names[placeholder] = name
        return placeholder

    def respelled(self, node: dx.Model) -> dx.Model:
        """A parsed node with every placeholder replaced by its name.

        Parameters
        ----------
        node : dx.Model
            A node parsed from generated source.

        Returns
        -------
        dx.Model
            The node, each string field equal to a placeholder replaced.
        """
        if not self.names:
            return node
        changes: dict[str, _Field] = {}
        for field in type(node).__field_specs__:
            value: _Field = getattr(node, field)
            replaced = self._value(value)
            if replaced is not value:
                changes[field] = replaced
        return node.with_(**changes) if changes else node

    def _value(self, value: _Field) -> _Field:
        """One field value with its placeholders replaced."""
        if isinstance(value, str):
            return self.names.get(value, value)
        if isinstance(value, dx.Model):
            return self.respelled(value)
        if isinstance(value, tuple):
            items = tuple(self._value(item) for item in value)
            if any(new is not old for new, old in zip(items, value, strict=True)):
                return items
        return value


def _parse_statements(
    source: str, line: int, col: int, spelling: _Spelling
) -> tuple[Statement, ...]:
    """Parse generated declarations, located at the deduction that needs them."""
    statements: list[Statement] = []
    for statement in parse(source).statements:
        respelled = spelling.respelled(statement.with_(line=line, col=col))
        assert isinstance(respelled, Statement)
        statements.append(respelled)
    return tuple(statements)


def _spellings(origin: str, symbol: str) -> tuple[str, ...]:
    """The names a clause may give a constructor by.

    The constructor's member of its declaring part, as the flat program
    names it and as the declaring module spells it.
    """
    flat = member_name(origin, symbol)
    local = member_name(split_module(origin)[1], symbol)
    return (flat,) if local == flat else (flat, local)


def _instantiation(
    core: DeductionCore,
    deduction: DeductionDecl,
    sorts: Mapping[str, tuple[str, ...]],
) -> str:
    """The prefix of the core's item family as one extension instantiates it.

    The slots the core's own rules leave open (`slot_classes`) take the
    sorts the extension gives them. A core with no open slot has one item
    family, ``S.Item``; otherwise its instantiation at the sorts
    ``s_0, s_1, ...`` of its open classes, in their order, is
    ``S.at_s_0_s_1.Item``, so extensions that agree share one family and
    extensions that differ get one each.

    Raises
    ------
    ReificationError
        If the extension gives two slots of one open class different sorts.
    """
    included = frozenset(core.includes)
    origins = {origin.symbol: origin.origin for origin in deduction.rule_origins}
    binders = frozenset(deduction.binders)
    probe = DeductionDecl(
        name=core.name,
        domain=TypeName(name=core.name),
        codomain=TypeName(name=core.name),
        atoms=tuple(symbol for symbol in core.symbols if symbol not in binders),
        binders=tuple(symbol for symbol in core.symbols if symbol in binders),
        rules=tuple(
            rule for rule in deduction.rules if origins.get(rule.name) in included
        ),
    )
    assignment: dict[str, str] = {}
    for symbol, classes in slot_classes(probe).items():
        for given, required in zip(sorts.get(symbol, ()), classes, strict=False):
            if required in ("int", "item"):
                continue
            if assignment.setdefault(required, given) != given:
                raise ReificationError(
                    f"deduction {deduction.name} gives the slots of one open class "
                    f"of {core.name} different sorts",
                    deduction.line,
                    deduction.col,
                )
    if not assignment:
        return core.name
    ordered = sorted(assignment, key=lambda name: int(name.removeprefix("slot")))
    return member_name(
        core.name, "at_" + "_".join(assignment[name] for name in ordered)
    )


def _shape(family: QiecFamilyDecl) -> tuple[tuple[str, str], ...]:
    """A family's constructors and their argument types, without locations."""
    return tuple(
        (
            constructor.name,
            ", ".join(
                argument.name
                if isinstance(argument, QiecTypeName)
                else type(argument).__name__
                for argument in constructor.arguments
            ),
        )
        for constructor in family.constructors
    )


def _display_prefix(prefix: str) -> str:
    """An instantiation as people read it."""
    return member_name(prefix, "Item")


def _include_name(deduction: DeductionDecl, core: DeductionCore) -> str:
    """``G.include.S``, the inclusion of a core's items into an extension's.

    A core of an imported module is named by its module path and name
    (``G.include.std.grammar.ccg.Categorial``), which no source name can
    otherwise reach.
    """
    module, local = split_module(core.name)
    path = (*(module.split(".") if module is not None else ()), *local.split("."))
    return member_name(deduction.name, "include", *path)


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
    prefix: str,
) -> QiecFamilyDecl:
    """The core's item family at one instantiation, ``prefix.Item``.

    Its constructors, ``prefix.<atom>``, are typed as the extension types
    them.
    """
    family = member_name(prefix, "Item")
    spelling = _Spelling()
    spelled = spelling(family)
    lines = [f"family {_FAMILY} : Type"]
    for position, symbol in enumerate(_core_constructors(core, deduction)):
        fields = ["Int" if sort == "int" else spelled for sort in sorts.get(symbol, ())]
        signature = " * ".join(fields) + f" -> {spelled}" if fields else spelled
        lines.append(f"    constructor __c{position} : {signature}")
    (statement,) = _parse_statements(
        "\n".join(lines) + "\n", deduction.line, deduction.col, spelling
    )
    assert isinstance(statement, QiecFamilyDecl)
    constructors = tuple(
        constructor.with_(
            name=member_name(prefix, symbol), line=deduction.line, col=deduction.col
        )
        for constructor, symbol in zip(
            statement.constructors, _core_constructors(core, deduction), strict=True
        )
    )
    return statement.with_(name=family, constructors=constructors)


def _inclusion(
    core: DeductionCore,
    sorts: Mapping[str, tuple[str, ...]],
    deduction: DeductionDecl,
    prefix: str,
) -> QiecComputationDecl:
    """``G.include.S``: each constructor of the core's instantiation to the extension's."""
    spelling = _Spelling()
    name = _include_name(deduction, core)
    core_item = spelling(member_name(prefix, "Item"))
    item = spelling(member_name(deduction.name, "Item"))
    recursion = spelling(name)
    lines = [f"define __include(x : {core_item}) : {item} !{{}} =", "    case x"]
    for symbol in _core_constructors(core, deduction):
        fields = sorts.get(symbol, ())
        source = spelling(member_name(prefix, symbol))
        target = spelling(member_name(deduction.name, symbol))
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
            lines.append(
                f"            let b{position} <- {recursion}({names[position]})"
            )
            images.append(f"b{position}")
        lines.append(f"            return {target}({', '.join(images)})")
    (statement,) = _parse_statements(
        "\n".join(lines) + "\n", deduction.line, deduction.col, spelling
    )
    assert isinstance(statement, QiecComputationDecl)
    return statement.with_(name=name)


def _algebra(
    item: DerivingClass,
    parts: tuple[str, ...],
    owner: str,
    renaming: Mapping[str, str],
    origins: Mapping[str, str],
    index: int,
    located: DeductionDecl,
) -> tuple[Statement, ...]:
    """The meta computations copairing a fold's morphisms for an item family.

    Parameters
    ----------
    item : DerivingClass
        The class, as the core derives it.
    parts : tuple[str, ...]
        The ``via`` morphisms, the first taking precedence.
    owner : str
        The deduction or signature whose item family ``owner.Item`` the
        fold is over.
    renaming : Mapping[str, str]
        Each spelling a clause may name a constructor by (its origin's
        member, as the declaring module spells it or in the flat program)
        to the family's constructor.
    origins : Mapping[str, str]
        Each constructor of the family to the declaration introducing it.
    index : int
        The class's position, which keeps the generated names apart.
    located : DeductionDecl
        The deduction the declarations are generated for, for locations.

    Returns
    -------
    tuple[Statement, ...]
        ``meta define`` declarations; the first is the copaired morphism.
    """
    deduction = located
    spelling = _Spelling()
    base = member_name(owner, f"algebra{index}")
    names = {
        "algebra": base,
        "clauses": member_name(base, "clauses"),
        "rename": member_name(base, "rename"),
        "name": member_name(base, "name"),
        "has": member_name(base, "has"),
        "missing": member_name(base, "missing"),
        "origin": member_name(base, "origin"),
    }
    family = member_name(owner, "Item")
    spelled = {key: spelling(name) for key, name in names.items()}
    sequence = "SeqNil"
    for position in reversed(range(len(parts))):
        sequence = f"SeqCons(m{position}, {sequence})"
    constructors = "SeqNil"
    for constructor in reversed(tuple(origins)):
        constructors = f"SeqCons({_string(constructor)}, {constructors})"
    lines: list[str] = [
        "meta define __algebra : Morph !{refusal} =",
        *(
            f"    let m{position} <- {spelling(part)}()"
            for position, part in enumerate(parts)
        ),
        f"    let clauses <- {spelled['clauses']}({sequence})",
        f"    let missing <- {spelled['missing']}(clauses, {constructors})",
        "    case missing",
        "        SeqCons(constructor, _) =>",
        f"            let origin <- {spelled['origin']}(constructor)",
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
        f"            let tail <- {spelled['clauses']}(rest)",
        f"            let renamed <- {spelled['rename']}(clauses, tail)",
        "            return renamed",
        "",
        "meta define __rename(clauses : Seq[MorphClause], tail : Seq[MorphClause]) : Seq[MorphClause] !{} =",
        "    case clauses",
        "        SeqNil =>",
        "            return tail",
        "        SeqCons(MorphClause(constructor, template), rest) =>",
        f"            let renamed <- {spelled['rename']}(rest, tail)",
        f"            let own <- {spelled['name']}(constructor)",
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
        f"                let found <- {spelled['has']}(rest, constructor)",
        "                return found",
        "",
        "meta define __missing(clauses : Seq[MorphClause], constructors : Seq[String]) : Seq[String] !{} =",
        "    case constructors",
        "        SeqNil =>",
        "            return SeqNil",
        "        SeqCons(constructor, rest) =>",
        f"            let found <- {spelled['has']}(clauses, constructor)",
        "            if found then",
        f"                let others <- {spelled['missing']}(clauses, rest)",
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
        "\n".join(lines) + "\n", deduction.line, deduction.col, spelling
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
    item: DerivingClass, core: DeductionCore, deduction: DeductionDecl, prefix: str
) -> TestDecl:
    """The law that a fold of an extension restricts to the core's fold."""
    if len(item.static_arguments) != 1:
        raise ReificationError(
            f"deduction signature {core.name} derives {_class_key(item)} through "
            "morphisms; a fold along a signature morphism has one target type",
            item.line or deduction.line,
            item.col or deduction.col,
        )
    target = item.static_arguments[0]
    if not isinstance(target, QiecTypeName):
        raise ReificationError(
            f"deduction signature {core.name} derives {_class_key(item)} through "
            "morphisms into a type that is not a named family; the naturality law "
            "compares the folds by the target family's eq",
            item.line or deduction.line,
            item.col or deduction.col,
        )
    target = target.name
    member = _member(item)
    core_item = member_name(prefix, "Item")
    item_family = member_name(deduction.name, "Item")
    include = _include_name(deduction, core)
    title = f"{member} of {core_item} is natural along its inclusion into {item_family}"
    spelling = _Spelling()
    source = (
        f"property {_string(title)} forall (x : {spelling(core_item)}) =\n"
        f"    expect {spelling(member_name(target, 'eq'))}("
        f"{spelling(member_name(core_item, member))}(x), "
        f"{spelling(member_name(item_family, member))}({spelling(include)}(x)))\n"
    )
    (test,) = parse(source).tests
    respelled = spelling.respelled(test.with_(line=deduction.line, col=deduction.col))
    assert isinstance(respelled, TestDecl)
    return respelled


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
            spelled: member_name(deduction.name, symbol)
            for symbol, origin in origins.items()
            for spelled in _spellings(origin, symbol)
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
                    spelled: member_name(deduction.name, BOUND_SYMBOL)
                    for origin in (*binding, deduction.name)
                    for spelled in _spellings(origin, BOUND_SYMBOL)
                }
            )
        derived = {_class_key(item): item for item in deduction.deriving}
        inherited: dict[str, list[str]] = {}
        prefixes: dict[str, str] = {}
        for core in reversed(deduction.cores):
            if not core.deriving:
                continue
            prefix = _instantiation(core, deduction, sorts)
            prefixes[core.name] = prefix
            family = _family(core, sorts, deduction, prefix)
            known = families.get(prefix)
            if known is not None and _shape(known[0]) != _shape(family):
                # One instantiation fixes the sort of every slot the core's
                # rules leave open; the others are fixed by those rules, so
                # an extension typing one otherwise is no extension of them.
                raise ReificationError(
                    f"deductions {known[1]} and {deduction.name} both extend "
                    f"{core.name} at {_display_prefix(prefix)} but type a slot "
                    f"{core.name}'s rules fix differently",
                    deduction.line,
                    deduction.col,
                )
            if known is None:
                families[prefix] = (family, deduction.name)
                generated.append(family)
                core_constructors = {
                    member_name(prefix, symbol): f"deduction signature {core.name}"
                    for symbol in _core_constructors(core, deduction)
                }
                core_renaming = {
                    spelled: member_name(prefix, symbol)
                    for symbol in _core_constructors(core, deduction)
                    for spelled in (
                        *_spellings(core.name, symbol),
                        member_name(prefix, symbol),
                    )
                }
                core_classes: list[DerivingClass] = []
                for position, item in enumerate(core.deriving):
                    if not item.morphisms:
                        core_classes.append(item)
                        continue
                    algebra = _algebra(
                        item,
                        item.morphisms,
                        prefix,
                        core_renaming,
                        core_constructors,
                        position,
                        deduction,
                    )
                    generated.extend(algebra)
                    head = algebra[0]
                    assert isinstance(head, MetaDecl)
                    core_classes.append(item.with_(morphisms=(head.declaration.name,)))
                generated.append(
                    DerivingDecl(
                        classes=tuple(core_classes),
                        family=member_name(prefix, "Item"),
                        line=deduction.line,
                        col=deduction.col,
                    )
                )
            generated.append(_inclusion(core, sorts, deduction, prefix))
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
                template,
                parts,
                deduction.name,
                renaming,
                own_constructors,
                position,
                deduction,
            )
            generated.extend(algebra)
            first = algebra[0]
            assert isinstance(first, MetaDecl)
            classes.append(template.with_(morphisms=(first.declaration.name,)))
            for core in deduction.cores:
                # A core whose every constructor holds an item has no finite
                # item at all, so its law holds vacuously and has no case to
                # test.
                if any(
                    _class_key(item) == key and item.morphisms for item in core.deriving
                ) and any(
                    "item" not in sorts.get(symbol, ())
                    for symbol in _core_constructors(core, deduction)
                ):
                    laws.append(
                        _naturality(template, core, deduction, prefixes[core.name])
                    )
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
