"""What generic code over a deduction requires of the atoms its signature leaves open.

A deduction signature's rules fix the arity and slot sorts of every atom
they apply (`quivers.dsl.deduction_reification.slot_classes`). An atom no
rule mentions, such as the category atoms and ``span`` of a rule-free core
that extensions lexicalize, has neither: each extension fixes them. Generic
code over ``Deduction extends S`` that names such an atom fixes them too,
by its uses, and those uses are its principal requirement: ``D.span(i, j,
D.S)`` requires ``span`` to take three slots, the third an item, and ``S``
to take none. A deduction matches the parameter when it gives every
required atom the arity and slot sorts its uses fix.

The uses are read from the checking program, where generic code names a
parameter's constructors by their flat names and every call of another
generic computation passing the parameter on is an instance whose body
names them too, so a requirement of a callee is one of its caller. A slot
is an item where the use puts a constructor of the parameter's items or a
variable of type ``D.Item``, ``Int`` where it puts a numeral or a variable
of type ``Int``, and otherwise an open class whose sort each extension
fixes and which generic code can only pass on. Two slots share a class
where one variable fills both, so ``D.span(i, j, x) => D.span(j, i, x)``
requires the first two slots of ``span`` to take one sort. A variable
bound twice in one declaration relates nothing, since a use of it may
read either binding.

Reading costs time near-linear in the size of the checking program (the
classes are a union-find with path compression).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping

import didactic.api as dx

from quivers.dsl.ast_nodes import (
    LetExprCall,
    LetExprLiteral,
    LetExprVar,
    QiecAnnotatedValue,
    QiecAsPattern,
    QiecConstructorPattern,
    QiecConstructorValue,
    QiecLiteralPattern,
    QiecLocalBinding,
    QiecNamePattern,
    QiecTypeName,
    QiecValueParameter,
)
from quivers.dsl.deduction_reification import is_fixed_sort, sort_data_key
from quivers.dsl.modules.errors import SourceLocation, module_error
from quivers.dsl.modules.identity import ParameterModule, flat_name
from quivers.qiec.names import source_spelling

type Locate = Callable[[int, int], SourceLocation]
"""Map a flat-program line and column to the source location they come from."""


class DeductionRequirement(dx.Model):
    """What generic code requires of one open atom of its parameter.

    Attributes
    ----------
    atom : str
        The atom.
    sorts : tuple[str, ...]
        Per slot, ``"int"``, ``"item"``, or the name of an open class: a
        class of the signature (``slotN``) or one the uses introduce
        (``a``, ``b``, ...).
    use : SourceLocation
        The first use, which fixes the arity.
    fixes : tuple[SourceLocation, ...]
        Per slot, the use that fixes its sort (the first use when no use
        fixes it).
    """

    atom: str
    sorts: tuple[str, ...] = ()
    use: SourceLocation
    fixes: tuple[SourceLocation, ...] = ()

    def render(self, parameter: str) -> str:
        """The requirement as an interface shows it.

        Parameters
        ----------
        parameter : str
            The parameter's name.

        Returns
        -------
        str
            ``requires D.span(a, a, D.Item)``: ``Int``, the parameter's
            items, or a class name per slot.
        """
        if not self.sorts:
            return f"requires {parameter}.{self.atom}"
        slots = ", ".join(_render_sort(sort, parameter) for sort in self.sorts)
        return f"requires {parameter}.{self.atom}({slots})"


def _render_sort(sort: str, parameter: str) -> str:
    """A slot sort as a requirement shows it."""
    if sort == "int":
        return "Int"
    if sort == "item":
        return f"{parameter}.Item"
    key = sort_data_key(sort)
    return sort if key is None else source_spelling(key)


def render_slots(sorts: tuple[str, ...]) -> str:
    """Slot sorts as a diagnostic shows them.

    Parameters
    ----------
    sorts : tuple[str, ...]
        ``"int"``, ``"item"``, a data sort or a class name per slot.

    Returns
    -------
    str
        The sorts, parenthesized and comma-separated.
    """
    return f"({', '.join(sorts)})"


class _Classes:
    """Union-find over slot and variable classes, each possibly fixed to a sort."""

    def __init__(self) -> None:
        self.parent: list[int] = []
        self.fixed: dict[int, tuple[str, SourceLocation | None]] = {}
        self.signature: dict[int, str] = {}

    def fresh(self) -> int:
        self.parent.append(len(self.parent))
        return len(self.parent) - 1

    def find(self, node: int) -> int:
        root = node
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[node] != root:
            self.parent[node], node = root, self.parent[node]
        return root

    def fix(
        self, node: int, sort: str, where: SourceLocation | None, what: str
    ) -> None:
        root = self.find(node)
        found = self.fixed.get(root)
        if found is None:
            self.fixed[root] = (sort, where)
            return
        if found[0] != sort and where is not None and found[1] is not None:
            raise module_error(
                "module-abstraction",
                f"generic code uses {what} as {_article(sort)} here and as "
                f"{_article(found[0])} at {found[1].render()}",
                where,
                related=(found[1],),
            )

    def union(self, left: int, right: int, where: SourceLocation, what: str) -> None:
        a, b = self.find(left), self.find(right)
        if a == b:
            return
        named = self.signature.get(a), self.signature.get(b)
        if named[0] is not None and named[1] is not None and named[0] != named[1]:
            raise module_error(
                "module-abstraction",
                f"generic code gives {what} the sort of two open classes of the "
                f"signature, {named[0]} and {named[1]}, which extensions may "
                "instantiate differently",
                where,
            )
        self.parent[b] = a
        if named[1] is not None:
            self.signature[a] = named[1]
        moved = self.fixed.pop(b, None)
        if moved is None:
            return
        kept = self.fixed.setdefault(a, moved)
        if kept[0] != moved[0] and kept[1] is not None and moved[1] is not None:
            raise module_error(
                "module-abstraction",
                f"generic code relates {what} here to a slot it uses as "
                f"{_article(kept[0])} at {kept[1].render()} and to one it uses "
                f"as {_article(moved[0])} at {moved[1].render()}",
                where,
                related=(kept[1], moved[1]),
            )

    def sort(self, node: int, labels: dict[int, str]) -> str:
        root = self.find(node)
        fixed = self.fixed.get(root)
        if fixed is not None:
            return fixed[0]
        named = self.signature.get(root)
        if named is not None:
            return named
        return labels.setdefault(root, _label(len(labels)))


def _article(sort: str) -> str:
    """A sort with its article, as a conflict names it."""
    key = sort_data_key(sort)
    if key is not None:
        return f"a value of {source_spelling(key)}"
    return "an Int" if sort == "int" else "an item"


def _label(index: int) -> str:
    """The name of the ``index``-th open class the uses introduce."""
    letters = "abcdefghijklmnopqrstuvwxyz"
    return letters[index % 26] + ("" if index < 26 else str(index // 26))


def _children(node: dx.Model) -> Iterable[dx.Model]:
    """The models inside a model's fields, in field order."""
    for name in type(node).__field_specs__:
        value = getattr(node, name)
        if isinstance(value, dx.Model):
            yield value
        elif isinstance(value, tuple):
            for item in value:
                if isinstance(item, dx.Model):
                    yield item


def _walk(node: dx.Model) -> Iterable[dx.Model]:
    """Every model inside a model, itself first, in field order."""
    pending = [node]
    while pending:
        current = pending.pop()
        yield current
        pending.extend(reversed(tuple(_children(current))))


class _Parameter:
    """The constructors and item family one parameter's uses are read through."""

    def __init__(
        self, parameter: ParameterModule, symbols: Mapping[str, tuple[str, ...] | None]
    ) -> None:
        self.parameter = parameter
        self.symbols = dict(symbols)
        self.item = flat_name(parameter, "Item")
        self.names = {flat_name(parameter, symbol): symbol for symbol in symbols}


class _Scan:
    """One pass over the checking program's declarations."""

    def __init__(self, parameters: tuple[_Parameter, ...], locate: Locate) -> None:
        self.locate = locate
        self.constructors: dict[str, tuple[_Parameter, str]] = {
            name: (parameter, symbol)
            for parameter in parameters
            for name, symbol in parameter.names.items()
        }
        self.items = {parameter.item: parameter for parameter in parameters}
        self.classes = _Classes()
        self.slots: dict[tuple[ParameterModule, str, int], int] = {}
        self.signature_classes: dict[tuple[ParameterModule, str], int] = {}
        self.uses: dict[tuple[ParameterModule, str], tuple[int, SourceLocation]] = {}
        self.fixes: dict[tuple[ParameterModule, str, int], SourceLocation] = {}
        self.variables: dict[str, int] = {}

    def declaration(self, root: dx.Model) -> None:
        """Read the uses of one declaration."""
        counts: dict[str, int] = {}
        typed: dict[str, QiecValueParameter] = {}
        for node in _walk(root):
            name = self._bound(node)
            if name is not None:
                counts[name] = counts.get(name, 0) + 1
            if isinstance(node, QiecValueParameter):
                typed[node.name] = node
        self.variables = {
            name: self.classes.fresh() for name, count in counts.items() if count == 1
        }
        for name, parameter in typed.items():
            variable = self.variables.get(name)
            if variable is None or not isinstance(parameter.type_expr, QiecTypeName):
                continue
            where = self.locate(parameter.line, parameter.col)
            if parameter.type_expr.name == "Int":
                self.classes.fix(variable, "int", where, f"{name!r}")
            elif parameter.type_expr.name in self.items:
                self.classes.fix(variable, "item", where, f"{name!r}")
        for node in _walk(root):
            self._use(node)

    def _bound(self, node: dx.Model) -> str | None:
        """The variable a node binds, if it binds one."""
        if isinstance(node, QiecNamePattern) and node.name not in self.constructors:
            return node.name
        if isinstance(node, QiecAsPattern | QiecLocalBinding | QiecValueParameter):
            return node.name
        return None

    def _use(self, node: dx.Model) -> None:
        """Read one use of a constructor of a parameter's items."""
        if isinstance(node, QiecConstructorPattern):
            name, arguments = node.constructor, node.arguments
        elif isinstance(node, LetExprCall):
            name, arguments = node.func, node.args
        elif isinstance(node, QiecConstructorValue):
            name, arguments = node.constructor, node.fields
        elif isinstance(node, QiecNamePattern | LetExprVar):
            name, arguments = node.name, ()
        else:
            return
        found = self.constructors.get(name)
        if found is None:
            return
        parameter, symbol = found
        where = self.locate(node.line, node.col)
        core = parameter.symbols[symbol]
        if core is None:
            self._arity(parameter, symbol, len(arguments), where)
        for position, argument in enumerate(arguments):
            if core is not None and position >= len(core):
                return
            slot = self._slot(parameter, symbol, position, core)
            what = f"slot {position + 1} of {parameter.parameter.name}.{symbol}"
            self._argument(parameter, slot, argument, what, (symbol, position))

    def _arity(
        self, parameter: _Parameter, symbol: str, arity: int, where: SourceLocation
    ) -> None:
        """Record or check the arity a use gives an open atom."""
        key = (parameter.parameter, symbol)
        first = self.uses.setdefault(key, (arity, where))
        if first[0] != arity:
            raise module_error(
                "module-abstraction",
                f"generic code applies {parameter.parameter.name}.{symbol} to "
                f"{arity} argument(s) here and to {first[0]} at "
                f"{first[1].render()}; its signature leaves the arity open, and "
                "one generic computation fixes it once",
                where,
                related=(first[1],),
            )

    def _slot(
        self,
        parameter: _Parameter,
        symbol: str,
        position: int,
        core: tuple[str, ...] | None,
    ) -> int:
        """The class of one slot of a constructor."""
        key = (parameter.parameter, symbol, position)
        found = self.slots.get(key)
        if found is not None:
            return found
        slot = self.classes.fresh()
        self.slots[key] = slot
        if core is None:
            return slot
        sort = core[position]
        if is_fixed_sort(sort):
            # The signature fixes it; a use against it is the checker's to
            # report, at the use.
            self.classes.fixed[slot] = (sort, None)
            return slot
        named = self.signature_classes.get((parameter.parameter, sort))
        if named is None:
            self.signature_classes[(parameter.parameter, sort)] = slot
            self.classes.signature[slot] = sort
        else:
            self.classes.parent[slot] = self.classes.find(named)
        return slot

    def _argument(
        self,
        parameter: _Parameter,
        slot: int,
        argument: dx.Model,
        what: str,
        key: tuple[str, int],
    ) -> None:
        """Relate a slot to the argument a use puts in it."""
        where = self.locate(
            int(getattr(argument, "line", 0)), int(getattr(argument, "col", 0))
        )
        sort = self._sort(parameter, argument)
        if sort is not None:
            self.classes.fix(slot, sort, where, what)
            self.fixes.setdefault((parameter.parameter, *key), where)
            return
        variable = self._variable(argument)
        if variable is not None:
            self.classes.union(slot, variable, where, what)

    def _sort(self, parameter: _Parameter, argument: dx.Model) -> str | None:
        """``"item"`` or ``"int"`` where an argument fixes its slot's sort."""
        if isinstance(argument, QiecAsPattern):
            return self._sort(parameter, argument.pattern)
        if isinstance(argument, QiecAnnotatedValue):
            if isinstance(argument.type_expr, QiecTypeName):
                if argument.type_expr.name == "Int":
                    return "int"
                if argument.type_expr.name == parameter.item:
                    return "item"
            return self._sort(parameter, argument.value)
        name = None
        if isinstance(argument, QiecConstructorPattern | QiecConstructorValue):
            name = argument.constructor
        elif isinstance(argument, LetExprCall):
            name = argument.func
        elif isinstance(argument, QiecNamePattern | LetExprVar):
            name = argument.name
        if name is not None:
            found = self.constructors.get(name)
            if found is not None and found[0] is parameter:
                return "item"
            return None
        if isinstance(argument, LetExprLiteral) and argument.integral:
            return "int"
        if (
            isinstance(argument, QiecLiteralPattern)
            and isinstance(argument.value, LetExprLiteral)
            and argument.value.integral
        ):
            return "int"
        return None

    def _variable(self, argument: dx.Model) -> int | None:
        """The class of the variable an argument is, if it is one."""
        if isinstance(argument, QiecAsPattern):
            return self.variables.get(argument.name)
        if isinstance(argument, QiecNamePattern | LetExprVar):
            return self.variables.get(argument.name)
        return None

    def requirements(
        self,
    ) -> dict[ParameterModule, dict[str, DeductionRequirement]]:
        """Each parameter's requirements on its open atoms."""
        labels: dict[ParameterModule, dict[int, str]] = {}
        out: dict[ParameterModule, dict[str, DeductionRequirement]] = {}
        for (parameter, symbol), (arity, where) in self.uses.items():
            own = labels.setdefault(parameter, {})
            sorts: list[str] = []
            fixes: list[SourceLocation] = []
            for position in range(arity):
                sorts.append(
                    self.classes.sort(self.slots[(parameter, symbol, position)], own)
                )
                fixes.append(self.fixes.get((parameter, symbol, position), where))
            out.setdefault(parameter, {})[symbol] = DeductionRequirement(
                atom=symbol, sorts=tuple(sorts), use=where, fixes=tuple(fixes)
            )
        return out


def infer_requirements(
    declarations: Iterable[dx.Model],
    parameters: Mapping[ParameterModule, Mapping[str, tuple[str, ...] | None]],
    locate: Locate,
) -> dict[ParameterModule, dict[str, DeductionRequirement]]:
    """What generic code requires of the open atoms of its deduction parameters.

    Parameters
    ----------
    declarations : Iterable[dx.Model]
        The checking program's declarations.
    parameters : Mapping[ParameterModule, Mapping[str, tuple[str, ...] | None]]
        Each ``Deduction extends S`` parameter, with its constructors: the
        slot sorts ``S`` fixes (`quivers.dsl.deduction_reification.slot_classes`),
        or ``None`` for an atom ``S``'s rules never mention.
    locate : Locate
        Where a flat-program line and column come from.

    Returns
    -------
    dict[ParameterModule, dict[str, DeductionRequirement]]
        Per parameter, the requirement on each open atom its generic code
        names, by atom.

    Raises
    ------
    ModuleError
        With code ``module-abstraction``, at the second use, when generic
        code applies one open atom to two numbers of arguments, or uses
        one slot as an ``Int`` and as an item.
    """
    scan = _Scan(
        tuple(
            _Parameter(parameter, symbols) for parameter, symbols in parameters.items()
        ),
        locate,
    )
    for declaration in declarations:
        scan.declaration(declaration)
    return scan.requirements()


__all__ = ["DeductionRequirement", "Locate", "infer_requirements", "render_slots"]
