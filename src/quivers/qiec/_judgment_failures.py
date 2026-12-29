"""The families a judgment's failures are read in, and their codec.

A judgment ``J`` over a syntax generates closed families under its own name.
``J.Failure`` is why a goal has no derivation: a step for each rule on the
way to what failed, around one reason. A rule is a value of ``J.Rule`` and a
judgment one of ``J.Judgment``, which list what a search for ``J`` can reach.
The terms of a reason may hold unknowns, so they are values of ``J.Open``: a
constructor for each of the syntax's, for the variables and the data values
of each sort, for an unknown and for a context. ``J.Inputs`` is a list of
them.

An open term is one family for every sort, since an unknown can stand at any
argument and a constructor fixes the sorts of its own.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from functools import cached_property
from types import MappingProxyType

import torch

from quivers._values import HeldValue
from quivers.qiec.declarations import ConstructorDecl, FamilyDecl, FieldDef
from quivers.qiec.erasure import FiniteLayout
from quivers.qiec.evaluator import RuntimeConstructor
from quivers.qiec.identifiers import ConstructorId, FamilyId
from quivers.qiec.names import local_segment, member_name
from quivers.qiec.numbers import NumberDomain, host_index, host_real, machine_value
from quivers.qiec.types import INT, TypeApplication, TypeExpr
from quivers.structural.families import (
    SignatureFamilies,
    data_value_type,
    signature_families,
)
from quivers.structural.patterns import (
    Finished,
    Metavariable,
    PatternApplication,
    PatternArgument,
    PatternVariable,
    fold_pattern,
    from_term,
)
from quivers.structural.signature import DataLeaf, Term
from quivers.structural.theories.judgments import (
    ContextValue,
    CyclicTerm,
    ExhaustedBudget,
    Failure,
    FailureReason,
    FailureStep,
    GoalArgument,
    JudgmentSystem,
    NoMatchingRule,
    OutsideFragment,
    TermClash,
    UnboundIndex,
    UndeterminedOutput,
)

FAMILIES = ("Rule", "Judgment", "Open", "Inputs", "Failure")
"""The families of a judgment, by member name."""

GENERATED_MEMBERS = (*FAMILIES, "Unknown", "Context")
"""The members of a judgment that name one of the families or its parts."""

type _Fields = tuple[tuple[str, TypeExpr], ...]


def _declared(
    judgment: str,
    module: str,
    member: str,
    constructors: tuple[ConstructorId, ...] = (),
) -> FamilyDecl:
    """One of the families of a judgment.

    Parameters
    ----------
    judgment : str
        The judgment.
    module : str
        The module that declares the families.
    member : str
        The family's name under the judgment.
    constructors : tuple of ConstructorId
        Its constructors.

    Returns
    -------
    FamilyDecl
        The closed family.
    """
    name = member_name(judgment, member)
    return FamilyDecl(
        id=FamilyId.owned(module, name, "family", name),
        name=name,
        parameters=(),
        indices=(),
        constructors=constructors,
        closed=True,
    )


def failure_type(judgment: str, module: str) -> TypeApplication:
    """The type of a judgment's failures.

    Parameters
    ----------
    judgment : str
        The judgment.
    module : str
        The module that declares the families.

    Returns
    -------
    TypeApplication
        ``J.Failure``.
    """
    return TypeApplication(
        constructor=_declared(judgment, module, "Failure").type_constructor
    )


class JudgmentFailures:
    """The families of one judgment's failures in one module.

    Parameters
    ----------
    system : JudgmentSystem
        The judgments and their rules.
    judgment : str
        The judgment.
    module : str
        The module that declares the families.
    layout : FiniteLayout or None
        How the module holds the elements of finite types, ``None`` for one
        that is not erased. The rules and the judgments are finite families,
        so an erased module may hold one as its position.
    """

    def __init__(
        self,
        system: JudgmentSystem,
        judgment: str,
        module: str,
        layout: FiniteLayout | None = None,
    ) -> None:
        self.system = system
        self.signature = system.signature
        self.judgment = judgment
        self.module = module
        self.layout = layout

    # -- declarations ----------------------------------------------------

    @cached_property
    def syntax(self) -> SignatureFamilies:
        """The families of the syntax.

        Returns
        -------
        SignatureFamilies
            Its terms' families in the module.
        """
        return signature_families(self.signature, self.module)

    def _named(self, *members: str) -> str:
        """The name of a member of the judgment.

        Parameters
        ----------
        *members : str
            The path below the judgment.

        Returns
        -------
        str
            ``J.member...``.
        """
        return member_name(self.judgment, *members)

    def _open_name(self, name: str, *members: str) -> str:
        """The constructor of ``J.Open`` for a constructor or sort of the syntax.

        Parameters
        ----------
        name : str
            The constructor or sort.
        *members : str
            ``var`` or ``value`` for a sort's.

        Returns
        -------
        str
            ``J.Open.name`` or ``J.Open.name.member``.
        """
        return self._named("Open", local_segment(name), *members)

    def _rule_name(self, judgment: str, rule: str) -> str:
        """The constructor of ``J.Rule`` for a rule.

        Parameters
        ----------
        judgment : str
            The judgment the rule concludes.
        rule : str
            The rule.

        Returns
        -------
        str
            ``J.Rule.r`` for a rule of the judgment itself and
            ``J.Rule.K.r`` for one of another judgment ``K``.
        """
        owner = () if judgment == self.judgment else (local_segment(judgment),)
        return self._named("Rule", *owner, rule)

    def _judgment_name(self, judgment: str) -> str:
        """The constructor of ``J.Judgment`` for a judgment.

        Parameters
        ----------
        judgment : str
            The judgment.

        Returns
        -------
        str
            ``J.Judgment.K``.
        """
        return self._named("Judgment", local_segment(judgment))

    def _type(self, member: str) -> TypeApplication:
        """The type of one of the families.

        Parameters
        ----------
        member : str
            Its name under the judgment.

        Returns
        -------
        TypeApplication
            The family, applied to nothing.
        """
        return TypeApplication(
            constructor=_declared(self.judgment, self.module, member).type_constructor
        )

    @cached_property
    def _rules(self) -> Mapping[str, tuple[str, str]]:
        """The judgment and the name of each rule, by its constructor.

        Returns
        -------
        Mapping of str to tuple of str
            The rules a search for the judgment can apply, in declaration
            order.

        Raises
        ------
        ValueError
            If two of them have one name.
        """
        reached = self.system.reached(self.judgment)
        found: dict[str, tuple[str, str]] = {}
        for rule in self.system.rules:
            judgment = rule.conclusion.judgment
            if judgment not in reached:
                continue
            constructor = self._rule_name(judgment, rule.name)
            if constructor in found:
                raise ValueError(
                    f"{constructor!r} would stand for two rules a derivation of "
                    f"{local_segment(self.judgment)} uses; rename one of them"
                )
            found[constructor] = (judgment, rule.name)
        return found

    @cached_property
    def _judgments(self) -> Mapping[str, str]:
        """Each judgment, by its constructor.

        Returns
        -------
        Mapping of str to str
            The judgments a search for the judgment can pose, in
            declaration order.

        Raises
        ------
        ValueError
            If two of them have one source name.
        """
        reached = self.system.reached(self.judgment)
        found: dict[str, str] = {}
        for name in self.system.forms:
            if name not in reached:
                continue
            constructor = self._judgment_name(name)
            if constructor in found:
                raise ValueError(
                    f"{constructor!r} would stand for two judgments a derivation of "
                    f"{local_segment(self.judgment)} uses; rename one of them"
                )
            found[constructor] = name
        return found

    @cached_property
    def _operators(self) -> Mapping[str, str]:
        """The syntax's constructor each open one mirrors, by the open name.

        Returns
        -------
        Mapping of str to str
            The names.

        Raises
        ------
        ValueError
            If two constructors of the syntax have one source name.
        """
        found: dict[str, str] = {}
        for constructor in self.signature.constructors_t:
            name = self._open_name(constructor.name)
            if name in found:
                raise ValueError(
                    f"{name!r} would stand for two constructors of syntax "
                    f"{local_segment(self.signature.name)}; rename one of them"
                )
            found[name] = constructor.name
        return found

    @cached_property
    def _variables(self) -> Mapping[str, str]:
        """The sort of each open variable constructor, by its name.

        Returns
        -------
        Mapping of str to str
            The sorts.
        """
        return {
            self._open_name(sort, "var"): sort
            for sort in self.syntax.term_variable_sorts
        }

    @cached_property
    def _rows(self) -> tuple[tuple[str, str, _Fields], ...]:
        """Every constructor: its family's member name, its name, its fields.

        Returns
        -------
        tuple
            The rows, those of a family together.
        """
        rule, judgment, open_, inputs, failure = map(self._type, FAMILIES)
        sides = (("left", open_), ("right", open_))
        opened: list[tuple[str, _Fields]] = []
        for name, operator in self._operators.items():
            constructor = self.signature.constructor(operator)
            opened.append(
                (
                    name,
                    tuple(
                        (constructor.label(place) or f"arg{place}", open_)
                        for place in range(constructor.arity)
                    ),
                )
            )
        opened += [(name, (("index", INT),)) for name in self._variables]
        opened += [
            (
                self._open_name(sort.name, "value"),
                (("value", data_value_type(self.signature, sort.name)),),
            )
            for sort in self.signature.sorts_t
            if sort.kind != "object" and sort.constant is None
        ]
        opened += [
            (self._named("Unknown"), (("number", INT),)),
            (self._named("Context"), (("entries", inputs),)),
        ]
        reasons: tuple[tuple[str, _Fields], ...] = (
            ("Within", (("rule", rule), ("premise", INT), ("failure", failure))),
            ("Concluding", (("rule", rule), ("failure", failure))),
            ("Unbound", (("index", INT), ("size", INT))),
            ("Clash", sides),
            ("Cyclic", (("unknown", open_), ("part", open_), *sides)),
            ("NoRule", (("judgment", judgment), ("inputs", inputs))),
            ("Exhausted", (("judgment", judgment), ("budget", INT))),
            ("OutsideFragment", sides),
            ("Undetermined", (("result", open_),)),
        )
        return (
            *(("Rule", name, ()) for name in self._rules),
            *(("Judgment", name, ()) for name in self._judgments),
            *(("Open", name, fields) for name, fields in opened),
            ("Inputs", self._named("Inputs", "Nil"), ()),
            (
                "Inputs",
                self._named("Inputs", "Cons"),
                (("head", open_), ("tail", inputs)),
            ),
            *(
                ("Failure", self._named("Failure", name), fields)
                for name, fields in reasons
            ),
        )

    @cached_property
    def constructors(self) -> Mapping[str, ConstructorDecl]:
        """Every constructor of the families, by name.

        Returns
        -------
        Mapping of str to ConstructorDecl
            The constructors.

        Raises
        ------
        ValueError
            If two constructors of the syntax, or two judgments, have one
            source name.
        """
        owners = {
            member: _declared(self.judgment, self.module, member).id
            for member in FAMILIES
        }
        return MappingProxyType(
            {
                name: ConstructorDecl(
                    id=ConstructorId.declared(owners[member], name),
                    family=owners[member],
                    name=name,
                    telescope=(),
                    fields=tuple(
                        FieldDef(name=label, type=type_) for label, type_ in fields
                    ),
                    result_indices=(),
                )
                for member, name, fields in self._rows
            }
        )

    @cached_property
    def families(self) -> tuple[FamilyDecl, ...]:
        """The families, those a field names before the ones that hold it.

        Returns
        -------
        tuple of FamilyDecl
            One for each of `FAMILIES`.
        """
        return tuple(
            _declared(
                self.judgment,
                self.module,
                member,
                tuple(
                    self.constructors[name].id
                    for owner, name, _ in self._rows
                    if owner == member
                ),
            )
            for member in FAMILIES
        )

    @cached_property
    def _types(self) -> Mapping[str, TypeApplication]:
        """The type of each constructor's values, by constructor name.

        Returns
        -------
        Mapping of str to TypeApplication
            The types.
        """
        types = {member: self._type(member) for member in FAMILIES}
        return {name: types[member] for member, name, _ in self._rows}

    @cached_property
    def _names(self) -> Mapping[ConstructorId, str]:
        """The name of each constructor, by identity.

        Returns
        -------
        Mapping of ConstructorId to str
            The names.
        """
        return {item.id: name for name, item in self.constructors.items()}

    # -- writing a failure -----------------------------------------------

    def _made(self, name: str, *fields: HeldValue) -> RuntimeConstructor:
        """A value of one of the families.

        Parameters
        ----------
        name : str
            The constructor.
        *fields : HeldValue
            Its fields, as the machine holds them.

        Returns
        -------
        RuntimeConstructor
            The value.
        """
        return RuntimeConstructor(
            constructor=self.constructors[name].id,
            static_arguments=(),
            fields=fields,
            result_type=self._types[name],
        )

    def _element(self, name: str, numbers: NumberDomain) -> HeldValue:
        """A rule or a judgment, as the module holds it.

        Parameters
        ----------
        name : str
            Its constructor.
        numbers : NumberDomain
            The numbers of the run.

        Returns
        -------
        HeldValue
            The constructor, or its position in an erased module.
        """
        type_ = self._types[name]
        if self.layout is None or not self.layout.held_as_ordinal(type_):
            return self._made(name)
        listed = self._rules if name in self._rules else self._judgments
        return _machine(INT, tuple(listed).index(name), numbers)

    def value(self, failure: Failure, numbers: NumberDomain) -> RuntimeConstructor:
        """The value of ``J.Failure`` for a failure.

        Parameters
        ----------
        failure : Failure
            The failure, its unknowns numbered from zero.
        numbers : NumberDomain
            The numbers of the run.

        Returns
        -------
        RuntimeConstructor
            The value.
        """
        found = self._reason(failure.reason, numbers)
        for step in reversed(failure.steps):
            rule = self._element(self._rule_name(step.judgment, step.rule), numbers)
            if step.premise is None:
                found = self._made(self._named("Failure", "Concluding"), rule, found)
            else:
                premise = _machine(INT, step.premise, numbers)
                found = self._made(
                    self._named("Failure", "Within"), rule, premise, found
                )
        return found

    def _reason(
        self, reason: FailureReason, numbers: NumberDomain
    ) -> RuntimeConstructor:
        """The value of a reason.

        Parameters
        ----------
        reason : FailureReason
            The reason.
        numbers : NumberDomain
            The numbers of the run.

        Returns
        -------
        RuntimeConstructor
            The value.
        """
        name: str
        fields: tuple[HeldValue, ...]
        if isinstance(reason, UnboundIndex):
            name = "Unbound"
            fields = (
                _machine(INT, reason.index, numbers),
                _machine(INT, reason.size, numbers),
            )
        elif isinstance(reason, TermClash | OutsideFragment):
            name = "Clash" if isinstance(reason, TermClash) else "OutsideFragment"
            fields = tuple(
                self._open(side, reason.sort, numbers)
                for side in (reason.left, reason.right)
            )
        elif isinstance(reason, CyclicTerm):
            name = "Cyclic"
            fields = tuple(
                self._open(item, reason.sort, numbers)
                for item in (reason.unknown, reason.part, reason.left, reason.right)
            )
        elif isinstance(reason, NoMatchingRule):
            name = "NoRule"
            form = self.system.forms[reason.judgment]
            sorts = [item.sort for item in form.arguments if item.mode == "in"]
            fields = (
                self._element(self._judgment_name(reason.judgment), numbers),
                self._list(
                    tuple(
                        self._open(item, sort, numbers)
                        for item, sort in zip(reason.inputs, sorts, strict=True)
                    )
                ),
            )
        elif isinstance(reason, ExhaustedBudget):
            name = "Exhausted"
            fields = (
                self._element(self._judgment_name(reason.judgment), numbers),
                _machine(INT, reason.budget, numbers),
            )
        else:
            name = "Undetermined"
            fields = (self._open(reason.result, reason.sort, numbers),)
        return self._made(self._named("Failure", name), *fields)

    def _list(self, items: tuple[RuntimeConstructor, ...]) -> RuntimeConstructor:
        """A value of ``J.Inputs``.

        Parameters
        ----------
        items : tuple of RuntimeConstructor
            The open terms.

        Returns
        -------
        RuntimeConstructor
            The list.
        """
        found = self._made(self._named("Inputs", "Nil"))
        for item in reversed(items):
            found = self._made(self._named("Inputs", "Cons"), item, found)
        return found

    def _open(
        self, argument: GoalArgument, sort: str, numbers: NumberDomain
    ) -> RuntimeConstructor:
        """The value of ``J.Open`` for an argument of a goal.

        Parameters
        ----------
        argument : GoalArgument
            A term, a pattern, a data value, or a context.
        sort : str
            Its sort, or that of a context's entries.
        numbers : NumberDomain
            The numbers of the run.

        Returns
        -------
        RuntimeConstructor
            The value.
        """
        if isinstance(argument, ContextValue):
            entries = tuple(
                self._open(entry, sort, numbers) for entry in argument.entries
            )
            return self._made(self._named("Context"), self._list(entries))
        if isinstance(argument, Term):
            argument = from_term(argument)

        def part(value: RuntimeConstructor | DataLeaf, own: str) -> RuntimeConstructor:
            """A part of an open term, a data value put at its sort.

            Parameters
            ----------
            value : RuntimeConstructor or DataLeaf
                The part.
            own : str
                Its sort.

            Returns
            -------
            RuntimeConstructor
                The open term.
            """
            if isinstance(value, RuntimeConstructor):
                return value
            held = _machine(data_value_type(self.signature, own), value, numbers)
            return self._made(self._open_name(own, "value"), held)

        def enter(
            node: PatternArgument, passed: tuple[str, ...]
        ) -> Finished[RuntimeConstructor | DataLeaf] | PatternApplication:
            """The value of a leaf, or the application to visit.

            Parameters
            ----------
            node : PatternArgument
                The node.
            passed : tuple of str
                The variables bound around it, unused.

            Returns
            -------
            Finished or PatternApplication
                The value or the node.

            Raises
            ------
            TypeError
                If the node has no place in a failure.
            """
            if isinstance(node, PatternApplication):
                return node
            if isinstance(node, Metavariable):
                number = _machine(INT, int(node.name.removeprefix("?")), numbers)
                return Finished(self._made(self._named("Unknown"), number))
            if isinstance(node, PatternVariable):
                name = self._open_name(node.sort, "var")
                return Finished(self._made(name, _machine(INT, node.index, numbers)))
            if isinstance(node, str | int | float | bytes):
                return Finished(node)
            raise TypeError(f"{type(node).__name__} has no place in a failure")

        def build(
            node: PatternApplication | Metavariable,
            passed: tuple[str, ...],
            values: tuple[RuntimeConstructor | DataLeaf, ...],
        ) -> RuntimeConstructor:
            """The value of an application.

            Parameters
            ----------
            node : PatternApplication or Metavariable
                The application.
            passed : tuple of str
                The variables bound around it, unused.
            values : tuple of RuntimeConstructor or DataLeaf
                Its arguments' values.

            Returns
            -------
            RuntimeConstructor
                The value.
            """
            assert isinstance(node, PatternApplication)
            domain = self.signature.constructor(node.op).domain
            return self._made(
                self._open_name(node.op),
                *(part(value, own) for value, own in zip(values, domain, strict=True)),
            )

        return part(fold_pattern(argument, enter, build, None), sort)

    # -- reading a failure -----------------------------------------------

    def failure(self, value: RuntimeConstructor) -> Failure:
        """The failure a value of ``J.Failure`` holds.

        Parameters
        ----------
        value : RuntimeConstructor
            The value.

        Returns
        -------
        Failure
            The failure.

        Raises
        ------
        TypeError
            If it is not a value of the family.
        """
        steps: list[FailureStep] = []
        path = (self._named("Failure", "Within"), self._named("Failure", "Concluding"))
        while True:
            name, fields = self._parts(value)
            if name not in path:
                break
            judgment, rule = self._rules[self._chosen(fields[0], self._rules)]
            steps.append(
                FailureStep(
                    judgment=judgment,
                    rule=rule,
                    premise=(
                        host_index(fields[1], "a premise") if name == path[0] else None
                    ),
                )
            )
            value = _node(fields[-1])
        return Failure(steps=tuple(steps), reason=self._read(name, fields))

    def _read(self, name: str, fields: tuple[HeldValue, ...]) -> FailureReason:
        """The reason a value of ``J.Failure`` without steps holds.

        Parameters
        ----------
        name : str
            Its constructor.
        fields : tuple of HeldValue
            Its fields.

        Returns
        -------
        FailureReason
            The reason; the sort of its terms is that of their constructors
            and is left out.

        Raises
        ------
        TypeError
            If the constructor gives no reason.
        """
        member = local_segment(name)
        if member == "Unbound":
            index, size = (host_index(field, "an index") for field in fields)
            return UnboundIndex(index=index, size=size)
        if member in ("Exhausted", "NoRule"):
            judgment = self._judgments[self._chosen(fields[0], self._judgments)]
            if member == "NoRule":
                return NoMatchingRule(
                    judgment=judgment, inputs=tuple(self._items(fields[1]))
                )
            return ExhaustedBudget(
                judgment=judgment, budget=host_index(fields[1], "a budget")
            )
        read = tuple(self._pattern(field) for field in fields)
        if member == "Clash":
            return TermClash(left=read[0], right=read[1])
        if member == "OutsideFragment":
            return OutsideFragment(left=read[0], right=read[1])
        if member == "Undetermined":
            return UndeterminedOutput(result=read[0])
        if member == "Cyclic":
            unknown, part, left, right = read
            return CyclicTerm(unknown=unknown, part=part, left=left, right=right)
        raise TypeError(f"{name} is not a reason")

    def _chosen(self, value: HeldValue, listed: Iterable[str]) -> str:
        """The rule or judgment a field holds.

        Parameters
        ----------
        value : HeldValue
            The field.
        listed : Iterable of str
            The constructors of its family, in order.

        Returns
        -------
        str
            The constructor.
        """
        names = tuple(listed)
        if self.layout is None or not self.layout.held_as_ordinal(
            self._types[names[0]]
        ):
            return self._parts(_node(value))[0]
        return names[host_index(value, "a position")]

    def _parts(self, value: RuntimeConstructor) -> tuple[str, tuple[HeldValue, ...]]:
        """The constructor of a value, by name, and its fields.

        Parameters
        ----------
        value : RuntimeConstructor
            The value.

        Returns
        -------
        tuple of str and tuple of HeldValue
            The name and the fields.

        Raises
        ------
        TypeError
            If the constructor is not of the families.
        """
        name = self._names.get(value.constructor)
        if name is None:
            raise TypeError(f"expected a value of {self._named('Failure')}")
        return name, value.fields

    def _items(self, value: HeldValue) -> Iterator[GoalArgument]:
        """The arguments a value of ``J.Inputs`` lists.

        Parameters
        ----------
        value : HeldValue
            The list.

        Yields
        ------
        GoalArgument
            An argument.
        """
        while fields := _node(value).fields:
            head, value = fields
            name, parts = self._parts(_node(head))
            if name == self._named("Context"):
                yield ContextValue(
                    entries=tuple(self._pattern(entry) for entry in self._heads(parts))
                )
            else:
                yield self._pattern(head)

    def _heads(self, fields: tuple[HeldValue, ...]) -> Iterator[HeldValue]:
        """The entries of a context's list.

        Parameters
        ----------
        fields : tuple of HeldValue
            The context's one field.

        Yields
        ------
        HeldValue
            An entry.
        """
        (value,) = fields
        while parts := _node(value).fields:
            head, value = parts
            yield head

    def _pattern(self, value: HeldValue) -> PatternArgument:
        """The pattern a value of ``J.Open`` other than a context stands for.

        Parameters
        ----------
        value : HeldValue
            The value.

        Returns
        -------
        PatternArgument
            The pattern.
        """
        frames: list[tuple[str, tuple[HeldValue, ...], list[PatternArgument]]] = []
        current = _node(value)
        while True:
            name, fields = self._parts(current)
            done: PatternArgument | None = None
            if name in self._operators:
                frames.append((self._operators[name], fields, []))
            elif name in self._variables:
                index = host_index(fields[0], "a variable's index")
                done = PatternVariable(sort=self._variables[name], index=index)
            elif name == self._named("Unknown"):
                done = Metavariable(name=f"?{host_index(fields[0], 'an unknown')}")
            else:
                done = _leaf(fields[0])
            while frames:
                operator, arguments, read = frames[-1]
                if done is not None:
                    read.append(done)
                    done = None
                if len(read) < len(arguments):
                    current = _node(arguments[len(read)])
                    break
                frames.pop()
                done = PatternApplication(op=operator, args=tuple(read))
            else:
                assert done is not None
                return done


def _machine(type_: TypeExpr, value: DataLeaf, numbers: NumberDomain) -> HeldValue:
    """A datum as the machine holds it.

    Parameters
    ----------
    type_ : TypeExpr
        Its type.
    value : DataLeaf
        The datum.
    numbers : NumberDomain
        The numbers of the run.

    Returns
    -------
    HeldValue
        The value.
    """
    held: HeldValue = machine_value(type_, value, numbers)
    return held


def _node(value: HeldValue) -> RuntimeConstructor:
    """A field that holds a constructor.

    Parameters
    ----------
    value : HeldValue
        The field.

    Returns
    -------
    RuntimeConstructor
        It.

    Raises
    ------
    TypeError
        If it holds another value.
    """
    if not isinstance(value, RuntimeConstructor):
        raise TypeError("expected a constructor of a judgment's failures")
    return value


def _leaf(value: HeldValue) -> DataLeaf:
    """The host value of a data field.

    Parameters
    ----------
    value : HeldValue
        The field.

    Returns
    -------
    DataLeaf
        The value.

    Raises
    ------
    TypeError
        If it holds no scalar.
    """
    if isinstance(value, torch.Tensor):
        if value.is_floating_point():
            return host_real(value, "a data value")
        return host_index(value, "a data value")
    if not isinstance(value, str | int | float):
        raise TypeError(f"a data value holds {type(value).__name__}")
    return value


__all__ = ["FAMILIES", "GENERATED_MEMBERS", "JudgmentFailures", "failure_type"]
