"""Equality saturation with slotted e-graphs for laws that cannot be oriented.

Associativity and commutativity have no terminating orientation, so a
theory sends such laws to equality saturation [@willsey2021egg]: an
e-graph holds a set of terms closed under congruence, each law is applied
in both directions until nothing new is learned or a limit is reached, and
a term of least cost is extracted from the class of the input.

Terms with binders are stored in a *slotted* e-graph [@schneider2025slotted].
An e-class abstracts the free variables of its terms into slots, so terms
that differ only by a renaming of their free variables, such as the body
of one abstraction placed at two depths, share one class; a reference to a
class instantiates its slots with variables. A slot has the sort of the
variables it stands for, so an instance is well sorted. A class also records the
slot permutations it is invariant under, so commutativity is a symmetry of
one class rather than two classes. De Bruijn indices make
alpha-equivalent terms identical before any of this.

The backend applies a law ``l = r`` when it is *regular and renaming*:
both sides are in Miller's pattern fragment, with every metavariable
applied to bound variables only, and they use the same metavariables.
Instantiating such a law renames and never substitutes a term, which is
exactly what slots express; the theory refuses other laws for this
backend and names the property they lack. A data metavariable binds the
data leaf at its position, and the other side puts that leaf back.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterator, Mapping, Sequence

import didactic.api as dx

from quivers._values import OPAQUE_BY_VALUE, ValueModel
from quivers.structural.patterns import (
    Metavariable,
    PatternApplication,
    PatternArgument,
    PatternError,
    PatternVariable,
    argument_index,
    check_miller_pattern,
    metavariables,
)
from quivers.structural.rewriting import Equation
from quivers.structural.signature import (
    BOUND_VAR,
    DataLeaf,
    Signature,
    Term,
    TermArg,
    Variable,
    bound_var,
    variable_of,
)


class SaturationError(ValueError):
    """A law is outside the saturation backend, or saturation hit a limit."""


# ---------------------------------------------------------------------------
# references, nodes, and classes


class Ref(ValueModel):
    """A class instantiated at variables.

    Parameters
    ----------
    eclass : int
        The class.
    slots : tuple of tuple of str and int
        The variable each slot of the class stands for, its sort and its
        index in the context of the reference.
    """

    eclass: int
    slots: tuple[Variable, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )


class Child(ValueModel):
    """One argument of an e-node.

    Parameters
    ----------
    ref : Ref or None
        The argument's class, with slot images in the argument's context
        (the node's context extended by the ``bound`` variables), or
        ``None`` for a data leaf. An argument at an index position is the
        variable it names, an instance of `VARIABLE_CLASS`.
    bound : tuple of str
        The sorts of the variables the argument binds, outermost first.
    leaf : str
        The data leaf, rendered with its type, when ``ref`` is ``None``.
    """

    ref: Ref | None = dx.field(default=None, opaque=True, extras=OPAQUE_BY_VALUE)
    bound: tuple[str, ...] = ()
    leaf: str = ""


class ENode(ValueModel):
    """An operator applied to class references: one way to build a class.

    Parameters
    ----------
    op : str
        The constructor, or ``BoundVar`` for the variable node.
    children : tuple of Child
        Its arguments.
    """

    op: str
    children: tuple[Child, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )


class Leaf(ValueModel):
    """A data leaf kept with its value for extraction.

    Parameters
    ----------
    value : DataLeaf
        The value.
    """

    value: DataLeaf = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


type MetaBinding = tuple[Ref, tuple[str, ...]] | str
"""What a law's metavariable is bound to while it is applied.

A metavariable at a term position is bound to a class, its slot images in
the redex context extended by the metavariable's arguments, with the sorts
of those arguments; a data metavariable is bound to the key of its data leaf.
"""


def _leaf_key(value: DataLeaf) -> str:
    """A key for a data leaf that distinguishes its type.

    Parameters
    ----------
    value : DataLeaf
        The leaf.

    Returns
    -------
    str
        ``type:repr``.
    """
    return f"{type(value).__name__}:{value!r}"


def _free(node: ENode) -> list[Variable]:
    """The node's free variables, in order of first occurrence.

    Parameters
    ----------
    node : ENode
        The node, with slot images in its children's contexts.

    Returns
    -------
    list of tuple of str and int
        Variables of the node's context.
    """
    found: list[Variable] = []
    for child in node.children:
        if child.ref is None:
            continue
        for sort, index in child.ref.slots:
            variable = (sort, index - child.bound.count(sort))
            if variable[1] >= 0 and variable not in found:
                found.append(variable)
    return found


def _placed(node: ENode, images: Mapping[Variable, Variable]) -> ENode:
    """A node with its free variables renamed.

    Parameters
    ----------
    node : ENode
        The node.
    images : Mapping
        The new variable for each free one, of the same sort.

    Returns
    -------
    ENode
        The renamed node.
    """

    def moved(child: Child, variable: Variable) -> Variable:
        """The image of a variable of a child's context."""
        sort, index = variable
        inside = child.bound.count(sort)
        if index < inside:
            return variable
        return sort, inside + images[sort, index - inside][1]

    return ENode(
        op=node.op,
        children=tuple(
            child
            if child.ref is None
            else child.with_(
                ref=child.ref.with_(
                    slots=tuple(moved(child, slot) for slot in child.ref.slots)
                )
            )
            for child in node.children
        ),
    )


def _numbered(variables: Sequence[Variable]) -> tuple[Variable, ...]:
    """Name variables ``0, 1, ...`` within each sort, in order.

    Parameters
    ----------
    variables : Sequence of tuple of str and int
        Distinct variables.

    Returns
    -------
    tuple of tuple of str and int
        Their names.
    """
    sorts = [sort for sort, _ in variables]
    return tuple((sort, sorts[:k].count(sort)) for k, sort in enumerate(sorts))


def _canonical(node: ENode) -> tuple[ENode, tuple[Variable, ...]]:
    """Abstract a node's free variables into slots.

    Parameters
    ----------
    node : ENode
        The node.

    Returns
    -------
    tuple of ENode and tuple of tuple of str and int
        The node with its free variables renamed ``0, 1, ...`` within each
        sort in order of first occurrence, and the variable each slot stands
        for.
    """
    free = _free(node)
    return _placed(node, dict(zip(free, _numbered(free), strict=True))), tuple(free)


def _compose(inner: tuple[int, ...], outer: Sequence[int]) -> tuple[int, ...]:
    """Compose slot maps: slot ``k`` goes to ``outer[inner[k]]``.

    Parameters
    ----------
    inner : tuple of int
        A map from slots to positions of ``outer``.
    outer : Sequence of int
        The images of those positions.

    Returns
    -------
    tuple of int
        The composite.
    """
    return tuple(outer[i] for i in inner)


def _closure(
    generators: set[tuple[int, ...]], arity: int
) -> frozenset[tuple[int, ...]]:
    """The permutation group a set of permutations generates.

    Parameters
    ----------
    generators : set of tuple of int
        Permutations of ``range(arity)``.
    arity : int
        The degree.

    Returns
    -------
    frozenset of tuple of int
        The group, identity included.
    """
    group = {tuple(range(arity))}
    frontier = list(generators)
    while frontier:
        element = frontier.pop()
        if element in group:
            continue
        group.add(element)
        for other in list(group):
            for product in (_compose(element, other), _compose(other, element)):
                if product not in group:
                    frontier.append(product)
    return frozenset(group)


VARIABLE_CLASS = -1
"""The class a variable node's single child points at: the variable itself.

A variable node ``BoundVar`` has one child whose one slot image is the
variable, so a variable's free variable is computed like any other node's
and the class of a sort's variables has one slot."""


def _inverse(permutation: Sequence[int]) -> tuple[int, ...]:
    """The inverse of a permutation.

    Parameters
    ----------
    permutation : Sequence of int
        A permutation of ``range(n)``.

    Returns
    -------
    tuple of int
        Its inverse.
    """
    inverse = [0] * len(permutation)
    for position, image in enumerate(permutation):
        inverse[image] = position
    return tuple(inverse)


def _instantiate(node: ENode, images: Sequence[Variable]) -> ENode:
    """Place a canonical node's slots at variables.

    Parameters
    ----------
    node : ENode
        A canonical node.
    images : Sequence of tuple of str and int
        The variable of each slot.

    Returns
    -------
    ENode
        The node with its children's free slot images replaced.
    """
    return _placed(node, dict(zip(_free(node), images, strict=True)))


class _Class:
    """An e-class: its slots, nodes, symmetries, and union-find link.

    ``nodes`` maps each canonical node to the class slot each of its
    slots is. ``symmetries`` is the group of slot permutations ``g`` with
    ``(c, s)`` equal to ``(c, s o g)`` for every instantiation ``s``.

    Parameters
    ----------
    variables : tuple of tuple of str and int
        A variable for each slot, of the slot's sort: the class instantiated
        at its own slots.
    """

    __slots__ = ("arity", "nodes", "parent", "symmetries", "variables")

    def __init__(self, variables: tuple[Variable, ...]) -> None:
        self.variables = variables
        arity = self.arity = len(variables)
        self.nodes: dict[ENode, tuple[int, ...]] = {}
        self.symmetries: frozenset[tuple[int, ...]] = frozenset({tuple(range(arity))})
        self.parent: tuple[int, tuple[int, ...]] | None = None


def _named(variable: Variable) -> Ref:
    """The variable an argument names, rather than the term it is.

    Parameters
    ----------
    variable : tuple of str and int
        The variable.

    Returns
    -------
    Ref
        `VARIABLE_CLASS` at the variable.

    Raises
    ------
    SaturationError
        If the index is negative, which names no variable of any context.
    """
    sort, index = variable
    if index < 0:
        raise SaturationError(f"index {index} names no variable of sort {sort!r}")
    return Ref(eclass=VARIABLE_CLASS, slots=(variable,))


class EGraph:
    """A slotted e-graph over the terms of a signature.

    Parameters
    ----------
    signature : Signature
        The signature.
    """

    def __init__(self, signature: Signature) -> None:
        self.signature = signature
        self.classes: list[_Class] = []
        self.memo: dict[ENode, Ref] = {}
        self.leaves: dict[str, DataLeaf] = {}
        self.pending = False

    # -- union-find ------------------------------------------------------

    def find(self, ref: Ref) -> Ref:
        """The canonical reference equal to a reference.

        Parameters
        ----------
        ref : Ref
            The reference.

        Returns
        -------
        Ref
            A reference to the root class, slots composed along the path.
        """
        if ref.eclass == VARIABLE_CLASS:
            return ref
        eclass, slots = ref.eclass, ref.slots
        while True:
            link = self.classes[eclass].parent
            if link is None:
                return Ref(eclass=eclass, slots=slots)
            parent, mapping = link
            images = dict(zip(mapping, slots, strict=True))
            eclass, slots = parent, tuple(images[k] for k in range(len(images)))

    def same(self, left: Ref, right: Ref) -> bool:
        """Whether two references denote equal terms.

        Parameters
        ----------
        left, right : Ref
            The references.

        Returns
        -------
        bool
            ``True`` when they reach one class with slot images related by
            one of its symmetries.
        """
        one, two = self.find(left), self.find(right)
        if one.eclass != two.eclass:
            return False
        if one.eclass == VARIABLE_CLASS:
            return one.slots == two.slots
        group = self.classes[one.eclass].symmetries
        return any(
            tuple(one.slots[g[k]] for k in range(len(g))) == two.slots for g in group
        )

    def _orbit_minimum(self, ref: Ref) -> Ref:
        """The least equivalent reference under the class's symmetries.

        Parameters
        ----------
        ref : Ref
            A canonical reference.

        Returns
        -------
        Ref
            The representative with the least slot tuple.
        """
        if ref.eclass == VARIABLE_CLASS:
            return ref
        group = self.classes[ref.eclass].symmetries
        best = min(tuple(ref.slots[g[k]] for k in range(len(g))) for g in group)
        return Ref(eclass=ref.eclass, slots=best)

    def _normalize_children(self, node: ENode) -> ENode:
        """Point every child at its root class, at its least orbit element.

        Parameters
        ----------
        node : ENode
            The node.

        Returns
        -------
        ENode
            The node with canonical children.
        """
        return ENode(
            op=node.op,
            children=tuple(
                child.with_(ref=self._orbit_minimum(self.find(child.ref)))
                if child.ref is not None
                else child
                for child in node.children
            ),
        )

    # -- adding ----------------------------------------------------------

    def add_node(self, node: ENode) -> Ref:
        """Add a node and return the reference that denotes it.

        Parameters
        ----------
        node : ENode
            The node, with slot images in its context.

        Returns
        -------
        Ref
            Its class instantiated at the node's free variables.
        """
        shape, free = _canonical(self._normalize_children(node))
        known = self.memo.get(shape)
        if known is not None:
            root = self.find(known)
            images = dict(zip(_free(shape), free, strict=True))
            return Ref(eclass=root.eclass, slots=tuple(images[v] for v in root.slots))
        eclass = len(self.classes)
        record = _Class(_numbered(free))
        record.nodes[shape] = tuple(range(len(free)))
        self.classes.append(record)
        self.memo[shape] = Ref(eclass=eclass, slots=record.variables)
        return Ref(eclass=eclass, slots=free)

    def add(self, term: Term) -> Ref:
        """Add a term and return its reference.

        Parameters
        ----------
        term : Term
            The term.

        Returns
        -------
        Ref
            The term's class, its slots at the term's free variables.
        """
        if term.op == BOUND_VAR:
            return self.variable(*variable_of(term))
        constructor = self.signature.constructor(term.op)
        children: list[Child] = []
        for position, argument in enumerate(term.args):
            bound = tuple(v.sort for v in constructor.bound_at(position))
            sort = constructor.domain[position]
            if isinstance(argument, Term):
                children.append(Child(ref=self.add(argument), bound=bound))
            elif self.signature.sorts[sort].kind == "index":
                assert isinstance(argument, int)
                children.append(Child(ref=_named((sort, argument)), bound=bound))
            else:
                key = _leaf_key(argument)
                self.leaves[key] = argument
                children.append(Child(ref=None, bound=bound, leaf=key))
        return self.add_node(ENode(op=term.op, children=tuple(children)))

    def variable(self, sort: str, index: int) -> Ref:
        """The reference of a variable.

        Parameters
        ----------
        sort : str
            Its sort.
        index : int
            Its de Bruijn index among the variables of that sort.

        Returns
        -------
        Ref
            The one-slot class of the sort's variables, at that one.
        """
        marker = Child(ref=_named((sort, index)))
        return self.add_node(ENode(op=BOUND_VAR, children=(marker,)))

    # -- union and congruence -------------------------------------------

    def union(self, left: Ref, right: Ref) -> bool:
        """Record that two references denote equal terms.

        Parameters
        ----------
        left, right : Ref
            References in one context, with the same free variables.

        Returns
        -------
        bool
            Whether anything new was learned.

        Raises
        ------
        SaturationError
            If the two have different free variables, which a regular law
            never produces.
        """
        one, two = self.find(left), self.find(right)
        if sorted(one.slots) != sorted(two.slots):
            raise SaturationError(
                "an equation related terms with different free variables"
            )
        if one.eclass == two.eclass:
            permutation = tuple(one.slots.index(image) for image in two.slots)
            record = self.classes[one.eclass]
            if permutation in record.symmetries:
                return False
            record.symmetries = _closure(
                set(record.symmetries) | {permutation}, record.arity
            )
            self.pending = True
            return True
        mapping = tuple(one.slots.index(image) for image in two.slots)
        child = self.classes[two.eclass]
        root = self.classes[one.eclass]
        child.parent = (one.eclass, mapping)
        for node, slots in child.nodes.items():
            root.nodes[node] = tuple(mapping[s] for s in slots)
        inverse = _inverse(mapping)
        conjugated = {
            tuple(mapping[g[inverse[k]]] for k in range(len(g)))
            for g in child.symmetries
        }
        root.symmetries = _closure(set(root.symmetries) | conjugated, root.arity)
        child.nodes = {}
        self.pending = True
        return True

    def rebuild(self) -> None:
        """Restore congruence: equal children make equal parents.

        Every node is re-canonicalized against the current classes, and
        two nodes with one canonical form are unified, until nothing
        changes; the node tables and the memo are then rebuilt.
        """
        while self.pending:
            self.pending = False
            canon: dict[ENode, Ref] = {}
            for eclass, record in enumerate(self.classes):
                if record.parent is not None:
                    continue
                for node, slots in list(record.nodes.items()):
                    placed = _instantiate(node, [record.variables[s] for s in slots])
                    shape, free = _canonical(self._normalize_children(placed))
                    names = dict(zip(free, _free(shape), strict=True))
                    here = Ref(
                        eclass=eclass, slots=tuple(names[v] for v in record.variables)
                    )
                    known = canon.get(shape)
                    if known is None:
                        canon[shape] = here
                    else:
                        self.union(known, here)
            if self.pending:
                continue
            for record in self.classes:
                record.nodes = {}
            self.memo = {}
            for shape, ref in canon.items():
                root = self.find(ref)
                self.classes[root.eclass].nodes[shape] = tuple(
                    root.slots.index(variable) for variable in _free(shape)
                )
                self.memo[shape] = root

    # -- matching --------------------------------------------------------

    def nodes(self, ref: Ref) -> Iterator[ENode]:
        """The nodes of a reference's class, instantiated at its slots.

        Every symmetric orientation of a node is produced, so matching is
        complete modulo the class's symmetries.

        Parameters
        ----------
        ref : Ref
            The reference.

        Yields
        ------
        ENode
            Each node, its children's slot images in the reference's
            context.
        """
        root = self.find(ref)
        record = self.classes[root.eclass]
        seen: set[ENode] = set()
        for g in record.symmetries:
            oriented = tuple(root.slots[g[k]] for k in range(len(g)))
            for node, slots in list(record.nodes.items()):
                placed = _instantiate(node, [oriented[s] for s in slots])
                if placed not in seen:
                    seen.add(placed)
                    yield placed

    def ematch(
        self,
        pattern: PatternArgument,
        ref: Ref,
        around: tuple[str, ...],
        binding: dict[str, MetaBinding],
    ) -> Iterator[dict[str, MetaBinding]]:
        """Match a renaming pattern against a class.

        Parameters
        ----------
        pattern : PatternArgument
            The pattern.
        ref : Ref
            The class, its slot images in the pattern's context.
        around : tuple of str
            The sorts of the pattern's binders around it, outermost first.
        binding : dict
            Each metavariable's class or leaf key (`MetaBinding`).

        Yields
        ------
        dict
            Each extended binding.
        """
        if isinstance(pattern, PatternVariable):
            variable = (pattern.sort, pattern.index)
            named = ref.eclass == VARIABLE_CLASS
            if self.same(ref, _named(variable) if named else self.variable(*variable)):
                yield binding
            return
        if isinstance(pattern, Metavariable):
            arguments = _variables(pattern)
            binders = tuple(sort for sort, _ in arguments)
            root = self.find(ref)
            images: list[Variable] = []
            for sort, index in root.slots:
                outside = index - around.count(sort)
                if outside >= 0:
                    images.append((sort, outside + binders.count(sort)))
                elif (sort, index) in arguments:
                    position = arguments.index((sort, index))
                    images.append((sort, argument_index(binders, position)))
                else:
                    return
            solution = (Ref(eclass=root.eclass, slots=tuple(images)), binders)
            known = binding.get(pattern.name)
            if known is None:
                yield {**binding, pattern.name: solution}
            elif (
                not isinstance(known, str)
                and known[1] == binders
                and self.same(known[0], solution[0])
            ):
                yield binding
            return
        if isinstance(pattern, PatternApplication):
            for node in self.nodes(ref):
                if node.op != pattern.op or len(node.children) != len(pattern.args):
                    continue
                yield from self._match_children(pattern, node, 0, around, binding)

    def _match_children(
        self,
        pattern: PatternApplication,
        node: ENode,
        position: int,
        around: tuple[str, ...],
        binding: dict[str, MetaBinding],
    ) -> Iterator[dict[str, MetaBinding]]:
        """Match a node's children against a pattern's arguments in order.

        Parameters
        ----------
        pattern : PatternApplication
            The pattern.
        node : ENode
            The node.
        position : int
            The next argument.
        around : tuple of str
            The sorts of the pattern's binders around the node, outermost
            first.
        binding : dict
            The binding so far.

        Yields
        ------
        dict
            Each extended binding.
        """
        if position == len(pattern.args):
            yield binding
            return
        argument = pattern.args[position]
        child = node.children[position]
        is_pattern = isinstance(
            argument, PatternApplication | Metavariable | PatternVariable
        )
        if child.ref is None:
            if isinstance(argument, Metavariable):
                known = binding.get(argument.name)
                if known is None:
                    yield from self._match_children(
                        pattern,
                        node,
                        position + 1,
                        around,
                        {**binding, argument.name: child.leaf},
                    )
                elif known == child.leaf:
                    yield from self._match_children(
                        pattern, node, position + 1, around, binding
                    )
                return
            if not is_pattern and child.leaf == _leaf_key(argument):  # type: ignore[arg-type]
                yield from self._match_children(
                    pattern, node, position + 1, around, binding
                )
            return
        if not is_pattern:
            return
        for extended in self.ematch(
            argument,  # type: ignore[arg-type]
            child.ref,
            around + child.bound,
            binding,
        ):
            yield from self._match_children(
                pattern, node, position + 1, around, extended
            )

    def build(
        self,
        pattern: PatternArgument,
        binding: Mapping[str, MetaBinding],
        around: tuple[str, ...],
    ) -> Ref:
        """Add the instance of a renaming pattern.

        Parameters
        ----------
        pattern : PatternArgument
            The pattern.
        binding : Mapping
            The metavariables' classes and data metavariables' leaf keys.
        around : tuple of str
            The sorts of the pattern's binders around it, outermost first.

        Returns
        -------
        Ref
            The instance, its slots in the redex context extended by
            ``around``.

        Raises
        ------
        SaturationError
            If a metavariable is unbound or applied to a non-variable.
        """
        if isinstance(pattern, PatternVariable):
            return self.variable(pattern.sort, pattern.index)
        if isinstance(pattern, Metavariable):
            found = binding.get(pattern.name)
            if found is None:
                raise SaturationError(f"metavariable {pattern.name!r} is unbound")
            if isinstance(found, str):
                raise SaturationError(
                    f"data metavariable {pattern.name!r} stands at a term position"
                )
            ref, binders = found
            arguments = _variables(pattern)

            def image(variable: Variable) -> Variable:
                """The variable of the instance for one of the solution's."""
                sort, index = variable
                own = [argument for argument in arguments if argument[0] == sort]
                if index < len(own):
                    return own[-1 - index]
                return sort, index - len(own) + around.count(sort)

            assert len(binders) == len(arguments)
            images = tuple(image(variable) for variable in ref.slots)
            return self.find(ref.with_(slots=images))
        if isinstance(pattern, PatternApplication):
            constructor = self.signature.constructor(pattern.op)
            children: list[Child] = []
            for position, argument in enumerate(pattern.args):
                bound = tuple(v.sort for v in constructor.bound_at(position))
                kind = self.signature.sorts[constructor.domain[position]].kind
                if isinstance(argument, Metavariable) and isinstance(
                    datum := binding.get(argument.name), str
                ):
                    children.append(Child(ref=None, bound=bound, leaf=datum))
                elif kind == "index" and isinstance(argument, PatternVariable):
                    variable = (argument.sort, argument.index)
                    children.append(Child(ref=_named(variable), bound=bound))
                elif isinstance(
                    argument, PatternApplication | Metavariable | PatternVariable
                ):
                    children.append(
                        Child(
                            ref=self.build(argument, binding, around + bound),
                            bound=bound,
                        )
                    )
                else:
                    key = _leaf_key(argument)
                    self.leaves[key] = argument
                    children.append(Child(ref=None, bound=bound, leaf=key))
            return self.add_node(ENode(op=pattern.op, children=tuple(children)))
        raise SaturationError("unexpected pattern node")

    def roots(self) -> list[Ref]:
        """A reference to every root class at its own slots.

        Returns
        -------
        list of Ref
            The classes.
        """
        return [
            Ref(eclass=i, slots=c.variables)
            for i, c in enumerate(self.classes)
            if c.parent is None
        ]

    def size(self) -> int:
        """The number of nodes.

        Returns
        -------
        int
            The node count over root classes.
        """
        return sum(len(c.nodes) for c in self.classes if c.parent is None)


# ---------------------------------------------------------------------------
# laws, saturation, extraction


def check_renaming_law(law: Equation, signature: Signature) -> None:
    """Require a law the saturation backend can apply.

    Both sides use the same metavariables (the law is regular), so equal
    terms have the same free variables. Each side is either in Miller's
    pattern fragment, with every metavariable applied to distinct bound
    variables, or a bare metavariable; a law is applied only from a side
    that is a constructor application, and at least one side is.

    Parameters
    ----------
    law : Equation
        The law.
    signature : Signature
        The signature.

    Raises
    ------
    SaturationError
        If the sides use different metavariables, both sides are bare
        metavariables, or a side is outside the pattern fragment; the
        message names the law.
    """
    left = {m.name for m in metavariables(law.left)}
    right = {m.name for m in metavariables(law.right)}
    if left != right:
        missing = sorted(left ^ right)
        raise SaturationError(
            f"law {law.name!r} is not regular: metavariable {missing[0]!r} occurs on "
            "one side only, so the two sides have different free variables"
        )
    sides = [side for side in (law.left, law.right) if not _bare(side)]
    if not sides:
        raise SaturationError(
            f"law {law.name!r} equates two metavariables and applies nowhere"
        )
    for side in sides:
        try:
            check_miller_pattern(side, signature)
        except PatternError as error:
            raise SaturationError(
                f"law {law.name!r} is outside the saturation backend: {error}"
            ) from error


def _variables(occurrence: Metavariable) -> tuple[Variable, ...]:
    """The variables a metavariable of a renaming law is applied to.

    Parameters
    ----------
    occurrence : Metavariable
        The occurrence.

    Returns
    -------
    tuple of tuple of str and int
        The variables, in order.

    Raises
    ------
    SaturationError
        If an argument is not a variable.
    """
    found: list[Variable] = []
    for argument in occurrence.args:
        if not isinstance(argument, PatternVariable):
            raise SaturationError("a law instantiates a metavariable with a term")
        found.append((argument.sort, argument.index))
    return tuple(found)


def _bare(side: PatternArgument) -> bool:
    """Whether a side is a metavariable applied to nothing.

    Parameters
    ----------
    side : PatternArgument
        The side.

    Returns
    -------
    bool
        ``True`` for a bare metavariable.
    """
    return isinstance(side, Metavariable) and not side.args


class CostModel(dx.Model):
    """The cost of a term for extraction: a weight per constructor.

    Parameters
    ----------
    kind : str
        ``"size"`` sums the weights of a term's nodes; ``"depth"`` takes
        the weight of the root plus the costliest argument.
    weights : dict of str to float
        Per-constructor weights; absent constructors weigh one.
    """

    kind: str = "size"
    weights: dict[str, float] = dx.field(default_factory=dict)

    def combine(self, op: str, children: Sequence[float]) -> float:
        """The cost of a node from its children's costs.

        Parameters
        ----------
        op : str
            The constructor.
        children : Sequence of float
            The children's costs.

        Returns
        -------
        float
            The node's cost.

        Raises
        ------
        SaturationError
            If the kind is unknown.
        """
        own = self.weights.get(op, 1.0)
        if self.kind == "size":
            return own + sum(children)
        if self.kind == "depth":
            return own + max(children, default=0.0)
        raise SaturationError(f"unknown extraction cost {self.kind!r}")


class SaturationResult(ValueModel):
    """What a saturation run reached.

    Parameters
    ----------
    saturated : bool
        Whether a pass found nothing new, so the e-graph is closed under
        the laws.
    iterations : int
        The passes run.
    nodes : int
        The final node count.
    """

    saturated: bool
    iterations: int
    nodes: int


class Saturation:
    """Equality saturation for a signature's renaming laws.

    Parameters
    ----------
    signature : Signature
        The signature.
    laws : Sequence of Equation
        The laws, each checked by `check_renaming_law`.
    cost : CostModel
        The extraction cost.
    max_iterations : int
        The passes allowed.
    max_nodes : int
        The node budget.
    """

    def __init__(
        self,
        signature: Signature,
        laws: Sequence[Equation],
        cost: CostModel,
        max_iterations: int = 30,
        max_nodes: int = 20_000,
    ) -> None:
        for law in laws:
            check_renaming_law(law, signature)
        self.signature = signature
        self.laws = tuple(laws)
        self.cost = cost
        self.max_iterations = max_iterations
        self.max_nodes = max_nodes

    def saturate(self, graph: EGraph) -> SaturationResult:
        """Apply every law in both directions until nothing changes.

        Parameters
        ----------
        graph : EGraph
            The e-graph, extended in place.

        Returns
        -------
        SaturationResult
            Whether it saturated within the limits.
        """
        for iteration in itertools.count(1):
            matches: list[tuple[Equation, bool, Ref, dict[str, MetaBinding]]] = []
            for law in self.laws:
                for forward in (True, False):
                    source = law.left if forward else law.right
                    if _bare(source):
                        continue
                    for ref in graph.roots():
                        for binding in graph.ematch(source, ref, (), {}):
                            matches.append((law, forward, ref, binding))
            changed = False
            for law, forward, ref, binding in matches:
                target = law.right if forward else law.left
                built = graph.build(target, binding, ())
                if graph.union(ref, built):
                    changed = True
            graph.rebuild()
            if not changed:
                return SaturationResult(
                    saturated=True, iterations=iteration, nodes=graph.size()
                )
            if iteration >= self.max_iterations or graph.size() > self.max_nodes:
                return SaturationResult(
                    saturated=False, iterations=iteration, nodes=graph.size()
                )
        raise AssertionError("unreachable")

    def extract(self, graph: EGraph, ref: Ref) -> Term:
        """The least-cost term of a class.

        Parameters
        ----------
        graph : EGraph
            The e-graph.
        ref : Ref
            The class, instantiated.

        Returns
        -------
        Term
            The cheapest term under the cost model.

        Raises
        ------
        SaturationError
            If the class has no finite term.
        """
        best: dict[int, tuple[float, ENode, tuple[int, ...]]] = {}
        changed = True
        while changed:
            changed = False
            for root in graph.roots():
                record = graph.classes[root.eclass]
                for node, slots in record.nodes.items():
                    costs: list[float] = []
                    complete = True
                    for child in node.children:
                        if child.ref is None or child.ref.eclass == VARIABLE_CLASS:
                            continue
                        found = best.get(graph.find(child.ref).eclass)
                        if found is None:
                            complete = False
                            break
                        costs.append(found[0])
                    if not complete:
                        continue
                    cost = self.cost.combine(node.op, costs)
                    current = best.get(root.eclass)
                    if current is None or cost < current[0]:
                        best[root.eclass] = (cost, node, slots)
                        changed = True
        return self._term(graph, graph.find(ref), best)

    def _term(
        self,
        graph: EGraph,
        ref: Ref,
        best: Mapping[int, tuple[float, ENode, tuple[int, ...]]],
    ) -> Term:
        """Build the chosen term of a reference.

        Parameters
        ----------
        graph : EGraph
            The e-graph.
        ref : Ref
            A canonical reference.
        best : Mapping
            The chosen node of each class.

        Returns
        -------
        Term
            The term.

        Raises
        ------
        SaturationError
            If a class has no chosen node.
        """
        chosen = best.get(ref.eclass)
        if chosen is None:
            raise SaturationError("a class has no finite term")
        _, node, slots = chosen
        images = [ref.slots[s] for s in slots]
        if node.op == BOUND_VAR:
            return bound_var(*images[0])
        arguments: list[TermArg] = []
        for child in _instantiate(node, images).children:
            if child.ref is None:
                arguments.append(graph.leaves[child.leaf])
            elif child.ref.eclass == VARIABLE_CLASS:
                arguments.append(child.ref.slots[0][1])
            else:
                arguments.append(self._term(graph, graph.find(child.ref), best))
        return Term(op=node.op, args=tuple(arguments))

    def normalize(self, term: Term) -> tuple[Term, SaturationResult]:
        """The least-cost term equal to a term under the laws.

        Parameters
        ----------
        term : Term
            The term.

        Returns
        -------
        tuple of Term and SaturationResult
            The extracted term and how saturation went.
        """
        graph = EGraph(self.signature)
        ref = graph.add(term)
        result = self.saturate(graph)
        return self.extract(graph, ref), result

    def equal_modulo(self, left: Term, right: Term) -> bool:
        """Whether two terms are equal under the laws.

        Parameters
        ----------
        left, right : Term
            The terms.

        Returns
        -------
        bool
            ``True`` when saturation puts them in one class; ``False`` when
            it saturates without doing so.

        Raises
        ------
        SaturationError
            If saturation stops at a limit before deciding.
        """
        graph = EGraph(self.signature)
        one, two = graph.add(left), graph.add(right)
        result = self.saturate(graph)
        if graph.same(one, two):
            return True
        if not result.saturated:
            raise SaturationError(
                f"saturation stopped after {result.iterations} passes and "
                f"{result.nodes} nodes without deciding the equation"
            )
        return False


__all__ = [
    "Child",
    "CostModel",
    "EGraph",
    "ENode",
    "Ref",
    "VARIABLE_CLASS",
    "Saturation",
    "SaturationError",
    "SaturationResult",
    "check_renaming_law",
]
