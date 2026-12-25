"""The nominal terms of a deduction: item and data constructors by label.

A deduction's checked rule presentation holds its items and their
arguments as ground terms of one closed sort, whose constructors are
labels. A label names a constructor of the deduction's generated item
family, or a constructor of a declared family whose values an item slot
holds. A data label is spelled ``KEY::Name``, where ``KEY`` is the
applied type the slot declares, so one constructor of a parameterized
family has one label per type it is used at.

`DeductionTerms` is the one place a foreign deduction query reads its
runtime arguments as ground terms and writes ground terms back, and the
one place the checked declarations behind a query's labels are checked
against its presentation. Reading and writing are directed by the type
each position declares: a position is an ``Int``, an item, or a value of
a data type, and a data value never holds an item.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from quivers._values import HeldValue
from quivers.qiec._ground_values import MalformedTerm, ground_application
from quivers.qiec.axes import constructor_field_types
from quivers.qiec.checking import KernelError
from quivers.qiec.declarations import ConstructorDecl, FamilyDecl
from quivers.qiec.evaluator import RuntimeConstructor
from quivers.qiec.identifiers import ConstructorId, FamilyId
from quivers.qiec.kinds import TEXT, IndexBinder
from quivers.qiec.names import member_name
from quivers.qiec.numbers import NumberDomain, host_index
from quivers.qiec.phrases import mention_static, phrase
from quivers.qiec.rules import (
    Ground,
    Rule,
    RulePresentation,
    ground_text,
    text_ground,
)
from quivers.qiec.types import (
    INT,
    STRING,
    IndexConstructor,
    IndexInstantiation,
    IndexLiteral,
    IndexSum,
    IndexTerm,
    IndexVariable,
    TypeApplication,
    TypeExpr,
    scalar_sort_type,
)


#: The judgment form a bare term of the item family is read as.
TERM_FORM = "_term"


class DeductionTerms:
    """Translate between a deduction's runtime values and ground terms.

    Parameters
    ----------
    item_type : TypeApplication
        The deduction's generated item family, applied.
    item_constructors : Sequence[tuple[str, ConstructorId]]
        Each label with the constructor it names, item and data labels
        alike.
    data_types : Sequence[tuple[str, TypeApplication]]
        The type of each data label; a label not listed is an item
        constructor.
    constructors : Mapping[ConstructorId, ConstructorDecl]
        The checked constructors of the containing module.
    families : Mapping[FamilyId, FamilyDecl]
        The checked families of the containing module.

    Raises
    ------
    KernelError
        If a label is repeated, names an undeclared constructor, or two
        labels name one constructor at one type.
    """

    def __init__(
        self,
        item_type: TypeApplication,
        item_constructors: Sequence[tuple[str, ConstructorId]],
        data_types: Sequence[tuple[str, TypeApplication]],
        constructors: Mapping[ConstructorId, ConstructorDecl],
        families: Mapping[FamilyId, FamilyDecl],
    ) -> None:
        self.item_type = item_type
        self.by_name = dict(item_constructors)
        if len(self.by_name) != len(item_constructors):
            raise KernelError(
                "a deduction's term labels repeat a label", "qiec-duplicate"
            )
        data = dict(data_types)
        if len(data) != len(data_types) or not set(data) <= set(self.by_name):
            raise KernelError(
                "a deduction's data labels do not match its labels", "qiec-foreign"
            )
        self.types: dict[str, TypeApplication] = {
            label: data.get(label, item_type) for label in self.by_name
        }
        self.data = frozenset(data)
        self.declarations: dict[str, ConstructorDecl] = {}
        self.family_of: dict[str, FamilyDecl] = {}
        for label, identity in self.by_name.items():
            declaration = constructors.get(identity)
            family = None if declaration is None else families.get(declaration.family)
            if declaration is None or family is None:
                raise KernelError(
                    f"the deduction term {label!r} names no checked constructor",
                    "qiec-unbound",
                )
            self.declarations[label] = declaration
            self.family_of[label] = family
        self.by_value: dict[tuple[ConstructorId, TypeApplication], str] = {}
        for label, identity in self.by_name.items():
            key = (identity, self.types[label])
            if key in self.by_value:
                raise KernelError(
                    f"the deduction terms {self.by_value[key]!r} and {label!r} "
                    "name one constructor at one type",
                    "qiec-duplicate",
                )
            self.by_value[key] = label
        self._fields: dict[str, tuple[TypeExpr, ...]] = {}

    # -- types ----------------------------------------------------------

    def type_of(self, label: str) -> TypeApplication:
        """The type of the values a label builds.

        Parameters
        ----------
        label : str
            An item or data label.

        Returns
        -------
        TypeApplication
            The item type, or the data label's applied family.
        """
        return self.types[label]

    def fields(self, label: str) -> tuple[TypeExpr, ...]:
        """The field types of a label's constructor at the label's type.

        Parameters
        ----------
        label : str
            An item or data label.

        Returns
        -------
        tuple of TypeExpr
            Each field's type with the family's parameters substituted.
        """
        found = self._fields.get(label)
        if found is None:
            found = constructor_field_types(
                self.family_of[label], self.declarations[label], self.types[label]
            )
            self._fields[label] = found
        return found

    def is_term_type(self, type_: TypeExpr) -> bool:
        """Whether a type is the item type or the type of some data label.

        Parameters
        ----------
        type_ : TypeExpr
            A field type.

        Returns
        -------
        bool
            True for a type the closed term sort holds.
        """
        return type_ == self.item_type or any(
            self.types[label] == type_ for label in self.data
        )

    # -- validation -----------------------------------------------------

    def validate(self, owner: str, item_family: FamilyDecl) -> None:
        """Check the labels against the declarations they name.

        The item labels must be exactly the item family's constructors,
        each named for the deduction and holding integers, items and
        data. Each data type must be a family applied without indices,
        every one of whose constructors at that type has a label, with
        fields that are integers or data again.

        Parameters
        ----------
        owner : str
            The deduction's name, which qualifies its item constructors.
        item_family : FamilyDecl
            The deduction's generated item family.

        Raises
        ------
        KernelError
            If a declaration disagrees with its label.
        """
        if (
            item_family.parameters
            or item_family.indices
            or TypeApplication(constructor=item_family.type_constructor, arguments=())
            != self.item_type
        ):
            raise KernelError("invalid deduction item family", "qiec-foreign")
        items = {
            identity
            for label, identity in self.by_name.items()
            if label not in self.data
        }
        if items != set(item_family.constructors):
            raise KernelError(
                "the deduction's item labels must be its whole family", "qiec-foreign"
            )
        reached: dict[TypeApplication, set[ConstructorId]] = {}
        for label, declaration in self.declarations.items():
            family = self.family_of[label]
            if declaration.telescope or declaration.result_indices:
                raise KernelError(
                    f"the deduction term {label!r} binds or refines", "qiec-foreign"
                )
            if label in self.data:
                type_ = self.types[label]
                if (
                    family.indices
                    or type_.constructor != family.type_constructor
                    or len(type_.arguments) != len(family.parameters)
                ):
                    raise KernelError(
                        f"the data term {label!r} is not a constructor of its type",
                        "qiec-foreign",
                    )
                reached.setdefault(type_, set()).add(declaration.id)
                allowed = {INT, STRING, *(self.types[other] for other in self.data)}
            else:
                if declaration.name != member_name(owner, label):
                    raise KernelError(
                        f"invalid deduction item constructor {label!r}", "qiec-foreign"
                    )
                allowed = {INT, STRING, self.item_type}
                allowed.update(self.types[other] for other in self.data)
            if any(field not in allowed for field in self.fields(label)):
                raise KernelError(
                    f"the deduction term {label!r} has a field of a type its "
                    "terms do not hold",
                    "qiec-foreign",
                )
        for type_, identities in reached.items():
            family = next(
                self.family_of[label]
                for label in self.data
                if self.types[label] == type_
            )
            if identities != set(family.constructors):
                raise KernelError(
                    phrase(
                        "the deduction's data labels omit a constructor of ",
                        mention_static(type_),
                    ),
                    "qiec-foreign",
                )

    def check_presentation(self, presentation: RulePresentation) -> None:
        """Check that every judgment and rule term fits the labels' types.

        Parameters
        ----------
        presentation : RulePresentation
            The deduction's checked rule presentation.

        Raises
        ------
        KernelError
            If a judgment form's indices disagree with its constructor's
            fields, or a rule writes a term of the wrong type somewhere.
        """
        expected_of: dict[FamilyId, tuple[TypeExpr, ...]] = {}
        for form in presentation.judgments:
            binders = tuple(
                binder for binder in form.indices if isinstance(binder, IndexBinder)
            )
            fields = (
                (self.item_type,) if form.name == TERM_FORM else self._known(form.name)
            )
            if len(fields) != len(binders) or any(
                scalar_sort_type(binder.sort)
                != (field if field in (INT, STRING) else None)
                or (field not in (INT, STRING) and not self.is_term_type(field))
                for binder, field in zip(binders, fields, strict=True)
            ):
                raise KernelError(
                    f"the judgment {form.name!r} disagrees with its constructor",
                    "qiec-foreign",
                )
            expected_of[form.id] = fields
        for rule in presentation.rules:
            for judgment in (
                rule.conclusion,
                *(premise.judgment for premise in rule.premises),
            ):
                for argument, expected in zip(
                    judgment.arguments, expected_of[judgment.family], strict=True
                ):
                    self._check_term(argument, expected)
            for view in rule.views:
                self._check_term(
                    view.pattern, presentation.view_computation(view).type.result
                )

    def variable_types(
        self, presentation: RulePresentation, rule: Rule
    ) -> dict[str, TypeExpr]:
        """The type of each variable of a rule, read from where it occurs.

        Parameters
        ----------
        presentation : RulePresentation
            The presentation the rule belongs to.
        rule : Rule
            The rule.

        Returns
        -------
        dict of str to TypeExpr
            Each variable bound in the rule's judgments with the type of
            the positions it fills.

        Raises
        ------
        KernelError
            If a variable fills positions of two types.
        """
        forms = {form.id: form.name for form in presentation.judgments}
        found: dict[str, TypeExpr] = {}

        def walk(term: IndexTerm, expected: TypeExpr) -> None:
            """Record the variables of one term at its position's type.

            Parameters
            ----------
            term : IndexTerm
                The term.
            expected : TypeExpr
                The type its position declares.

            Raises
            ------
            KernelError
                If a variable already has another type.
            """
            if isinstance(term, IndexVariable):
                if found.setdefault(term.name, expected) != expected:
                    raise KernelError(
                        f"the variable {term.name!r} fills positions of two types",
                        "qiec-type",
                    )
            elif isinstance(term, IndexInstantiation):
                walk(term.body, expected)
                for value, parameter in zip(term.values, term.parameters, strict=True):
                    walk(value, self._parameter_type(parameter))
            elif isinstance(term, IndexConstructor):
                for argument, field in zip(
                    term.arguments, self._known(term.name), strict=True
                ):
                    walk(argument, field)

        for judgment in (rule.conclusion, *(p.judgment for p in rule.premises)):
            name = forms[judgment.family]
            fields = (self.item_type,) if name == TERM_FORM else self._known(name)
            for argument, field in zip(judgment.arguments, fields, strict=True):
                walk(argument, field)
        for view in rule.views:
            walk(view.pattern, presentation.view_computation(view).type.result)
        return found

    def _known(self, label: str) -> tuple[TypeExpr, ...]:
        """The fields of a label the presentation uses.

        Parameters
        ----------
        label : str
            The label.

        Returns
        -------
        tuple of TypeExpr
            Its constructor's field types.

        Raises
        ------
        KernelError
            If no constructor has the label.
        """
        if label not in self.by_name:
            raise KernelError(
                f"the deduction declares no term {label!r}", "qiec-unbound"
            )
        return self.fields(label)

    def _parameter_type(self, label: str) -> TypeExpr:
        """The type of the terms a variable constructor builds.

        Parameters
        ----------
        label : str
            The label of a variable constructor of a syntax.

        Returns
        -------
        TypeExpr
            Its data type.

        Raises
        ------
        KernelError
            If no data constructor has the label, or it is not a variable
            constructor.
        """
        fields = self._known(label)
        if label not in self.data or fields != (INT,):
            raise KernelError(
                f"the instantiation parameter {label!r} is not a variable of a syntax",
                "qiec-type",
            )
        return self.types[label]

    def _check_term(self, term: IndexTerm, expected: TypeExpr) -> None:
        """Check one rule term against the type its position declares.

        Parameters
        ----------
        term : IndexTerm
            A variable, a literal, a sum of numbers, a constructor
            application, or an instantiation of a term of a syntax.
        expected : TypeExpr
            The position's type.

        Raises
        ------
        KernelError
            If the term builds a value of another type, adds numbers at a
            position that holds no number, or instantiates a term at a
            position that holds no term of a syntax.
        """
        if isinstance(term, IndexVariable):
            return
        if isinstance(term, IndexSum):
            if expected != INT:
                raise KernelError(
                    f"the sum {term!r} is written where no number is", "qiec-type"
                )
            return
        if isinstance(term, IndexInstantiation):
            if not self.is_term_type(expected) or expected == self.item_type:
                raise KernelError(
                    f"the instantiation {term!r} is written where a value of "
                    "a syntax is not expected",
                    "qiec-type",
                )
            self._check_term(term.body, expected)
            for value, parameter in zip(term.values, term.parameters, strict=True):
                self._check_term(value, self._parameter_type(parameter))
            return
        if isinstance(term, IndexLiteral):
            if isinstance(term.value, int):
                if expected != INT:
                    raise KernelError(
                        f"the numeral {term.value} is not a term", "qiec-type"
                    )
                return
            if term.sort == TEXT:
                if expected != STRING:
                    raise KernelError(
                        f"the string {term.value!r} is written where a value of "
                        "another type is expected",
                        "qiec-type",
                    )
                return
            label, arguments = term.value, ()
        elif isinstance(term, IndexConstructor):
            label, arguments = term.name, term.arguments
        else:
            raise KernelError(
                f"the rule term {term!r} is not a deduction term", "qiec-foreign"
            )
        fields = self._known(label)
        if self.types[label] != expected or len(fields) != len(arguments):
            raise KernelError(
                f"the term {label!r} is written where a value of another type "
                "is expected",
                "qiec-type",
            )
        for argument, field in zip(arguments, fields, strict=True):
            self._check_term(argument, field)

    # -- values ---------------------------------------------------------

    def read(self, value: HeldValue, expected: TypeExpr) -> Ground:
        """Read a runtime value of a position's type as a ground term.

        Parameters
        ----------
        value : HeldValue
            The runtime value.
        expected : TypeExpr
            The type the position declares: ``Int``, the item type, or a
            data type.

        Returns
        -------
        Ground
            The integer, or the label and the recursively read fields.

        Raises
        ------
        MalformedTerm
            If the value is not a term of that type.
        """
        if expected == INT:
            return host_index(value, "deduction item coordinate")
        if expected == STRING:
            if not isinstance(value, str):
                raise MalformedTerm("expected a string")
            return text_ground(value)
        if not isinstance(value, RuntimeConstructor) or not isinstance(
            value.result_type, TypeApplication
        ):
            raise MalformedTerm("expected a term of this deduction")
        label = self.by_value.get((value.constructor, value.result_type))
        if (
            label is None
            or value.result_type != expected
            or value.static_arguments != value.result_type.arguments
        ):
            raise MalformedTerm("expected a term of this deduction")
        fields = self.fields(label)
        if len(value.fields) != len(fields):
            raise MalformedTerm(f"the term {label!r} has the wrong number of fields")
        if not fields:
            return label
        return (
            label,
            *(
                self.read(field, type_)
                for field, type_ in zip(value.fields, fields, strict=True)
            ),
        )

    def write_value(
        self, value: Ground, type_: TypeExpr, numbers: NumberDomain
    ) -> HeldValue:
        """Build the runtime value of a ground value at a position's type.

        Parameters
        ----------
        value : Ground
            The ground value.
        type_ : TypeExpr
            The type the position declares: ``Int``, ``String``, the item
            type, or a data type.
        numbers : NumberDomain
            The numeric domain integer fields are built in.

        Returns
        -------
        HeldValue
            An integer of the machine, a string, or the value of a term.

        Raises
        ------
        MalformedTerm
            If the value is not one of the type: a term where a number or
            a string belongs, or the reverse.
        """
        if type_ == INT:
            if not isinstance(value, int):
                raise MalformedTerm(f"the integer field holds the term {value!r}")
            return numbers.number("integer", value)
        if type_ == STRING:
            text = ground_text(value)
            if text is None:
                raise MalformedTerm(f"the string field holds the term {value!r}")
            return text
        if isinstance(value, int) or ground_text(value) is not None:
            raise MalformedTerm(f"the term field holds the value {value!r}")
        return self.write(value, numbers)

    def write(self, term: Ground, numbers: NumberDomain) -> RuntimeConstructor:
        """Build the runtime value of a ground term.

        Parameters
        ----------
        term : Ground
            A label and its arguments.
        numbers : NumberDomain
            The numeric domain integer fields are built in.

        Returns
        -------
        RuntimeConstructor
            The value, at its label's type.
        """
        label, arguments = ground_application(term)
        fields = self.fields(label)
        type_ = self.types[label]
        return RuntimeConstructor(
            constructor=self.by_name[label],
            static_arguments=type_.arguments,
            fields=tuple(
                self.write_value(argument, field, numbers)
                for argument, field in zip(arguments, fields, strict=True)
            ),
            result_type=self.types[label],
        )
