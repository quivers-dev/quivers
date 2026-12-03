"""Helpers for the meta-phase tests: compiling, running, and random values."""

from __future__ import annotations

import random

import torch

from quivers._values import HeldValue
from quivers.dsl import parse
from quivers.dsl.qiec_lowering import lower_qvr_to_qiec
from quivers.qiec.declarations import ConstructorDecl, FamilyDecl
from quivers.qiec.evaluator import RuntimeConstructor
from quivers.qiec.execution import run_named
from quivers.qiec.module import QiecModule
from quivers.qiec.types import BOOL, INT, STRING, TypeApplication, TypeExpr


def compile_source(source: str, *, file_path: str = "test.qvr") -> QiecModule:
    """Parse and check a QVR module, running its meta phase.

    Parameters
    ----------
    source : str
        The module's source.
    file_path : str
        The path diagnostics carry.

    Returns
    -------
    QiecModule
        The checked run-time module.
    """
    return lower_qvr_to_qiec(parse(source, file_path=file_path), file_path=file_path)


def run(module: QiecModule, name: str, *arguments: HeldValue) -> HeldValue:
    """Run a computation on the reference machine.

    Parameters
    ----------
    module : QiecModule
        The checked module.
    name : str
        The computation.
    *arguments : HeldValue
        Its arguments.

    Returns
    -------
    HeldValue
        Its value.
    """
    return run_named(module, name, tuple(arguments)).value


def plain(value: HeldValue) -> HeldValue:
    """A value of the reference machine as nested host data, for comparison.

    Parameters
    ----------
    value : HeldValue
        A constructor value, string, or scalar tensor.

    Returns
    -------
    HeldValue
        ``(constructor id, fields...)`` tuples, strings, and Python scalars.
    """
    if isinstance(value, RuntimeConstructor):
        return (str(value.constructor), *(plain(field) for field in value.fields))
    if isinstance(value, torch.Tensor):
        return value.item()
    if isinstance(value, tuple):
        return tuple(plain(item) for item in value)
    return value


def as_int(value: HeldValue) -> int:
    """An integer result of the reference machine as a Python integer.

    Parameters
    ----------
    value : HeldValue
        A scalar integer tensor or a Python integer.

    Returns
    -------
    int
        The integer.

    Raises
    ------
    AssertionError
        If the value is not an integer.
    """
    if isinstance(value, torch.Tensor):
        value = value.item()
    assert isinstance(value, int) and not isinstance(value, bool), value
    return value


class ValueSampler:
    """Random values of a module's non-indexed, non-parametric families.

    Parameters
    ----------
    module : QiecModule
        The checked module whose families are sampled.
    seed : int
        The seed of the sampler's random source.
    """

    def __init__(self, module: QiecModule, seed: int) -> None:
        self.random = random.Random(seed)
        self.families = {family.name: family for family in module.families}
        self.constructors = {item.id: item for item in module.constructors}

    def family_type(self, name: str) -> TypeApplication:
        """The type of a family without parameters.

        Parameters
        ----------
        name : str
            The family.

        Returns
        -------
        TypeApplication
            Its type.
        """
        return TypeApplication(constructor=self.families[name].type_constructor)

    def sample(self, name: str, depth: int) -> RuntimeConstructor:
        """Draw a value of a family, at most `depth` constructors deep.

        Parameters
        ----------
        name : str
            The family.
        depth : int
            The depth bound; at zero only constructors without recursive
            fields are drawn.

        Returns
        -------
        RuntimeConstructor
            The value.
        """
        family = self.families[name]
        constructors = [self.constructors[identity] for identity in family.constructors]
        if depth <= 0:
            leaves = [c for c in constructors if not self._recursive(family, c)]
            constructors = leaves or constructors
        constructor = self.random.choice(constructors)
        fields = tuple(
            self._field(field.type, depth - 1) for field in constructor.fields
        )
        return RuntimeConstructor(
            constructor=constructor.id,
            static_arguments=(),
            fields=fields,
            result_type=self.family_type(name),
        )

    def _recursive(self, family: FamilyDecl, constructor: ConstructorDecl) -> bool:
        return any(
            isinstance(field.type, TypeApplication)
            and field.type.constructor.id == family.type_constructor.id
            for field in constructor.fields
        )

    def _field(self, type_: TypeExpr, depth: int) -> HeldValue:
        if type_ == INT:
            return torch.tensor(self.random.randint(-3, 3), dtype=torch.int64)
        if type_ == BOOL:
            return torch.tensor(self.random.random() < 0.5)
        if type_ == STRING:
            return self.random.choice(("a", "b", "ab", ""))
        assert isinstance(type_, TypeApplication)
        family = next(
            name
            for name, item in self.families.items()
            if item.type_constructor.id == type_.constructor.id
        )
        return self.sample(family, max(depth, 0))
