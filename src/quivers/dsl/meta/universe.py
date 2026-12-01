"""Building and reading the values of the meta-phase universe.

The meta prelude declares the families meta computations exchange with the
checker: sequences, quoted syntax, family descriptions, and signature
morphisms. A `MetaUniverse` wraps the checked meta module and builds runtime
values of those families from host data, and reads runtime values of them
back, so the checker can hand a description to a deriving handler and read
the declarations it returns.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch

from quivers.qiec.declarations import ConstructorDecl, FamilyDecl
from quivers.qiec.evaluator import RuntimeConstructor
from quivers.qiec.module import QiecModule
from quivers.qiec.types import (
    BOOL,
    INT,
    REAL,
    STRING,
    StaticArgument,
    TypeApplication,
    TypeExpr,
)


type MetaField = RuntimeConstructor | str | int | float | bool | torch.Tensor
"""One field of a runtime value of a meta-phase family."""


class MetaValueError(ValueError):
    """A runtime value does not have the shape its meta-phase family requires."""


class MetaUniverse:
    """The checked meta module, seen as a universe of buildable values.

    Parameters
    ----------
    module : QiecModule
        The checked meta-phase module, which contains the meta prelude.
    """

    def __init__(self, module: QiecModule) -> None:
        self.module = module
        self.families: dict[str, FamilyDecl] = {
            family.name: family for family in module.families
        }
        self.constructors: dict[str, ConstructorDecl] = {
            constructor.name: constructor for constructor in module.constructors
        }
        self._names = {
            constructor.id: constructor.name for constructor in module.constructors
        }
        self._families_by_id = {family.id: family for family in module.families}

    # ------------------------------------------------------------------
    # types
    # ------------------------------------------------------------------

    def family_type(
        self, name: str, arguments: tuple[StaticArgument, ...] = ()
    ) -> TypeApplication:
        """The type of a family of the universe at static arguments.

        Parameters
        ----------
        name : str
            The family's name.
        arguments : tuple[StaticArgument, ...]
            Its parameters, in order.

        Returns
        -------
        TypeApplication
            The applied family type.

        Raises
        ------
        MetaValueError
            If the module declares no family of that name.
        """
        family = self.families.get(name)
        if family is None:
            raise MetaValueError(f"the meta module declares no family {name!r}")
        return TypeApplication(constructor=family.type_constructor, arguments=arguments)

    def seq_type(self, element: TypeExpr) -> TypeApplication:
        """The type ``Seq[element]``.

        Parameters
        ----------
        element : TypeExpr
            The element type.

        Returns
        -------
        TypeApplication
            The sequence type.
        """
        return self.family_type("Seq", (element,))

    # ------------------------------------------------------------------
    # building
    # ------------------------------------------------------------------

    def make(
        self,
        constructor: str,
        fields: Sequence[MetaField] = (),
        static_arguments: tuple[StaticArgument, ...] = (),
    ) -> RuntimeConstructor:
        """Build a runtime value of one constructor.

        Parameters
        ----------
        constructor : str
            The constructor's name.
        fields : Sequence[MetaField]
            Its field values in declaration order. Host strings stay
            strings; integers, reals, and truth values become the scalar
            tensors the reference machine computes with.
        static_arguments : tuple[StaticArgument, ...]
            The family's parameters, for a constructor of a parameterized
            family such as ``SeqCons``.

        Returns
        -------
        RuntimeConstructor
            The value.

        Raises
        ------
        MetaValueError
            If the constructor is unknown or the number of fields or static
            arguments is wrong.
        """
        declaration = self.constructors.get(constructor)
        if declaration is None:
            raise MetaValueError(
                f"the meta module declares no constructor {constructor!r}"
            )
        family = self._families_by_id[declaration.family]
        if len(static_arguments) != len(family.parameters) + len(declaration.telescope):
            raise MetaValueError(
                f"constructor {constructor!r} takes "
                f"{len(family.parameters) + len(declaration.telescope)} static "
                f"arguments, got {len(static_arguments)}"
            )
        if len(fields) != len(declaration.fields):
            raise MetaValueError(
                f"constructor {constructor!r} takes {len(declaration.fields)} "
                f"fields, got {len(fields)}"
            )
        return RuntimeConstructor(
            constructor=declaration.id,
            static_arguments=static_arguments,
            fields=tuple(_runtime_field(value) for value in fields),
            result_type=TypeApplication(
                constructor=family.type_constructor,
                arguments=static_arguments[: len(family.parameters)],
            ),
        )

    def seq(self, items: Sequence[MetaField], element: TypeExpr) -> RuntimeConstructor:
        """Build ``Seq[element]`` holding the items in order.

        Parameters
        ----------
        items : Sequence[MetaField]
            The elements.
        element : TypeExpr
            Their type.

        Returns
        -------
        RuntimeConstructor
            The sequence.
        """
        result = self.make("SeqNil", (), (element,))
        for item in reversed(items):
            result = self.make("SeqCons", (item, result), (element,))
        return result

    def strings(self, items: Sequence[str]) -> RuntimeConstructor:
        """Build ``Seq[String]``.

        Parameters
        ----------
        items : Sequence[str]
            The strings.

        Returns
        -------
        RuntimeConstructor
            The sequence.
        """
        return self.seq(tuple(items), STRING)

    # ------------------------------------------------------------------
    # reading
    # ------------------------------------------------------------------

    def name_of(self, value: object) -> str:
        """The constructor a runtime value of the universe was built by.

        Parameters
        ----------
        value : object
            The value.

        Returns
        -------
        str
            Its constructor's name.

        Raises
        ------
        MetaValueError
            If the value is not a constructor value of this module.
        """
        if not isinstance(value, RuntimeConstructor):
            raise MetaValueError(f"expected a constructor value, got {value!r}")
        name = self._names.get(value.constructor)
        if name is None:
            raise MetaValueError(
                "a constructor value of another module reached the checker"
            )
        return name

    def fields_of(self, value: object, expected: str, arity: int) -> tuple[object, ...]:
        """The fields of a value built by an expected constructor.

        Parameters
        ----------
        value : object
            The value.
        expected : str
            The constructor it must have been built by.
        arity : int
            The number of fields that constructor has.

        Returns
        -------
        tuple[object, ...]
            The fields.

        Raises
        ------
        MetaValueError
            If the value was built by another constructor.
        """
        name = self.name_of(value)
        if name != expected:
            raise MetaValueError(f"expected a {expected} value, got {name}")
        assert isinstance(value, RuntimeConstructor)
        if len(value.fields) != arity:
            raise MetaValueError(
                f"{expected} has {arity} fields, got {len(value.fields)}"
            )
        return value.fields

    def read_seq(self, value: object) -> tuple[object, ...]:
        """The elements of a ``Seq`` value, in order.

        Parameters
        ----------
        value : object
            The sequence.

        Returns
        -------
        tuple[object, ...]
            Its elements.

        Raises
        ------
        MetaValueError
            If the value is not a sequence.
        """
        items: list[object] = []
        current = value
        while True:
            name = self.name_of(current)
            if name == "SeqNil":
                return tuple(items)
            head, tail = self.fields_of(current, "SeqCons", 2)
            items.append(head)
            current = tail


def read_string(value: object) -> str:
    """Read a ``String`` field.

    Parameters
    ----------
    value : object
        The field.

    Returns
    -------
    str
        The string.

    Raises
    ------
    MetaValueError
        If the field is not a string.
    """
    if not isinstance(value, str):
        raise MetaValueError(f"expected a string, got {value!r}")
    return value


def read_int(value: object) -> int:
    """Read an ``Int`` field.

    Parameters
    ----------
    value : object
        The field: an integer tensor of one element, or a host integer.

    Returns
    -------
    int
        The integer.

    Raises
    ------
    MetaValueError
        If the field is not an integer.
    """
    if isinstance(value, torch.Tensor) and value.numel() == 1:
        if value.dtype.is_floating_point or value.dtype == torch.bool:
            raise MetaValueError(f"expected an integer, got {value!r}")
        return int(value.item())
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    raise MetaValueError(f"expected an integer, got {value!r}")


def read_real(value: object) -> float:
    """Read a ``Real`` field.

    Parameters
    ----------
    value : object
        The field: a tensor of one element, or a host number.

    Returns
    -------
    float
        The number.

    Raises
    ------
    MetaValueError
        If the field is not a number.
    """
    if isinstance(value, torch.Tensor) and value.numel() == 1:
        return float(value.item())
    if isinstance(value, int | float) and not isinstance(value, bool):
        return float(value)
    raise MetaValueError(f"expected a real number, got {value!r}")


def read_bool(value: object) -> bool:
    """Read a ``Bool`` field.

    Parameters
    ----------
    value : object
        The field: a truth tensor of one element, or a host Boolean.

    Returns
    -------
    bool
        The truth value.

    Raises
    ------
    MetaValueError
        If the field is not a truth value.
    """
    if (
        isinstance(value, torch.Tensor)
        and value.numel() == 1
        and value.dtype == torch.bool
    ):
        return bool(value.item())
    if isinstance(value, bool):
        return value
    raise MetaValueError(f"expected a truth value, got {value!r}")


def _runtime_field(value: MetaField) -> RuntimeConstructor | str | torch.Tensor:
    """Represent a host field value the way the reference machine does.

    Parameters
    ----------
    value : MetaField
        The host value.

    Returns
    -------
    RuntimeConstructor | str | torch.Tensor
        Constructor values and strings unchanged; numbers and truth values
        as scalar tensors.
    """
    if isinstance(value, RuntimeConstructor | str | torch.Tensor):
        return value
    if isinstance(value, bool):
        return torch.tensor(value)
    if isinstance(value, int):
        return torch.tensor(value, dtype=torch.int64)
    return torch.tensor(value, dtype=torch.get_default_dtype())


SCALAR_TYPES: Mapping[str, TypeExpr] = {
    "Bool": BOOL,
    "Int": INT,
    "Real": REAL,
    "String": STRING,
}
"""The primitive types meta-phase fields are built from, by name."""


__all__ = [
    "SCALAR_TYPES",
    "MetaField",
    "MetaUniverse",
    "MetaValueError",
    "read_bool",
    "read_int",
    "read_real",
    "read_string",
]
