"""Validated immutable records for recursive kernel graphs."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping
from functools import cache
from inspect import get_annotations
import sys
from typing import (
    Literal,
    TypeAliasType,
    Union,
    cast,
    get_args,
    get_origin,
    get_protocol_members,
    is_protocol,
)

import didactic.api as dx

from quivers._values import HeldValue, ValueModel, _value_key
from quivers.qiec.scope import Scope


@cache
def field_types(class_: type[dx.Model]) -> dict[str, HeldValue]:
    """Resolve the declared types of one recursive kernel record.

    Parameters
    ----------
    class_ : type[didactic.api.Model]
        The record whose annotations are resolved in its defining module.

    Returns
    -------
    dict[str, HeldValue]
        Resolved field annotations, including inherited declarations and
        recursive type aliases.
    """
    namespace = vars(sys.modules[class_.__module__])
    annotations = get_annotations(
        class_, globals=namespace, locals=namespace, eval_str=True
    )
    missing = class_.__field_specs__.keys() - annotations.keys()
    for base in class_.__mro__[1:]:
        if not missing:
            break
        inherited = get_annotations(base, eval_str=True)
        for name in missing & inherited.keys():
            annotations[name] = inherited[name]
        missing -= inherited.keys()
    return {name: annotations[name] for name in class_.__field_specs__}


@cache
def _model_classes(annotation: HeldValue) -> tuple[type[dx.Model], ...] | None:
    """Resolve a closed union of model types without inspecting model values.

    Parameters
    ----------
    annotation : HeldValue
        A field annotation or recursive alias.

    Returns
    -------
    tuple[type[didactic.api.Model], ...] or None
        The model classes in the union, or ``None`` when other forms need
        the general shape validator.
    """
    if isinstance(annotation, TypeAliasType):
        return _model_classes(annotation.__value__)
    if get_origin(annotation) is Union:
        groups = tuple(_model_classes(item) for item in get_args(annotation))
        if all(group is not None for group in groups):
            return tuple(cls for group in groups if group is not None for cls in group)
        return None
    if isinstance(annotation, type) and issubclass(annotation, dx.Model):
        return (annotation,)
    return None


_PRIMITIVES = frozenset({bool, bytes, float, int, str, type(None)})
"""The types a field names exactly: a subclass of one does not inhabit it."""


@cache
def _exact_types(annotation: HeldValue) -> frozenset[type] | None:
    """The types whose direct instances all inhabit an annotation.

    Parameters
    ----------
    annotation : HeldValue
        A field annotation or recursive alias.

    Returns
    -------
    frozenset[type] or None
        Those types, when the annotation is a primitive, a model class, or
        a union of them; ``None`` when no set of types decides it.
    """
    if isinstance(annotation, TypeAliasType):
        return _exact_types(annotation.__value__)
    if get_origin(annotation) is Union:
        groups = tuple(_exact_types(item) for item in get_args(annotation))
        if all(group is not None for group in groups):
            return frozenset().union(*(group for group in groups if group is not None))
        return None
    if isinstance(annotation, type) and (
        annotation in _PRIMITIVES or issubclass(annotation, dx.Model)
    ):
        return frozenset({annotation})
    return None


@cache
def _nested_tuple_leaves(alias: TypeAliasType) -> frozenset[type] | None:
    """The leaf types of an alias for tuples nested to any depth.

    Parameters
    ----------
    alias : TypeAliasType
        A type alias.

    Returns
    -------
    frozenset[type] or None
        The primitive types ``P`` when the alias ``A`` is declared as
        ``P | tuple[A, ...]``, and ``None`` for any other alias.
    """
    declared = alias.__value__
    if get_origin(declared) is not Union:
        return None
    nested = tuple[alias, ...]
    members = get_args(declared)
    leaves = frozenset(item for item in members if item != nested)
    if nested not in members or not leaves <= _PRIMITIVES:
        return None
    return leaves


def _nested_tuple_predicate(
    leaves: frozenset[type],
) -> Callable[[HeldValue], bool]:
    """Compile the check of tuples nested to any depth, without recursion.

    Parameters
    ----------
    leaves : frozenset[type]
        The exact types a leaf may have.

    Returns
    -------
    Callable[[HeldValue], bool]
        A predicate that walks a value with its own stack.
    """

    def matches(value: HeldValue) -> bool:
        """Check one value.

        Parameters
        ----------
        value : HeldValue
            The candidate.

        Returns
        -------
        bool
            Whether it is a leaf, or a tuple all of whose leaves are.
        """
        pending = [value]
        while pending:
            item = pending.pop()
            if isinstance(item, tuple):
                pending.extend(item)
            elif type(item) not in leaves:
                return False
        return True

    return matches


@cache
def _items_predicate(
    annotation: HeldValue,
) -> Callable[[Iterable[HeldValue]], bool]:
    """Compile the check that every item of a collection has one type.

    Parameters
    ----------
    annotation : HeldValue
        The declared item type.

    Returns
    -------
    Callable[[Iterable[HeldValue]], bool]
        A predicate over the items. Items whose types are named by the
        annotation are settled by their types alone; any other item is
        checked against the full shape.
    """
    if annotation is HeldValue:
        return lambda items: True
    check = _shape_predicate(annotation)
    exact = _exact_types(annotation)
    if exact is None:
        return lambda items: all(check(item) for item in items)
    if exact <= _PRIMITIVES:
        return lambda items: exact.issuperset(map(type, items))
    return lambda items: (
        exact.issuperset(map(type, items)) or all(check(item) for item in items)
    )


@cache
def _shape_predicate(annotation: HeldValue) -> Callable[[HeldValue], bool]:
    """Compile a field's type check independently of its values.

    Parameters
    ----------
    annotation : HeldValue
        The declared field type.

    Returns
    -------
    Callable[[HeldValue], bool]
        A predicate that checks the complete field shape. Recursive aliases
        resolve lazily, and no model or runtime value is retained in this cache.
    """
    if annotation is HeldValue:
        return lambda value: True
    classes = _model_classes(annotation)
    if classes is not None:
        return lambda value: isinstance(value, classes)
    if isinstance(annotation, TypeAliasType):
        leaves = _nested_tuple_leaves(annotation)
        if leaves is not None:
            return _nested_tuple_predicate(leaves)
        return lambda value: _shape_predicate(annotation.__value__)(value)
    origin = get_origin(annotation)
    arguments = get_args(annotation)
    if origin is Literal:
        return lambda value: any(
            type(value) is type(item) and value == item for item in arguments
        )
    if origin is Union:
        alternatives = tuple(_shape_predicate(item) for item in arguments)
        return lambda value: any(check(value) for check in alternatives)
    if origin is tuple:
        if len(arguments) == 2 and arguments[1] is Ellipsis:
            items_check = _items_predicate(arguments[0])
            return lambda value: isinstance(value, tuple) and items_check(value)
        checks = tuple(_shape_predicate(item) for item in arguments)
        return lambda value: (
            isinstance(value, tuple)
            and len(value) == len(checks)
            and all(check(item) for check, item in zip(checks, value, strict=True))
        )
    if origin in {list, set, frozenset}:
        container = cast(type, origin)
        items_check = _items_predicate(arguments[0])
        return lambda value: (
            isinstance(value, container) and items_check(cast(list[HeldValue], value))
        )
    if origin in {dict, Mapping}:
        keys_check, values_check = (_items_predicate(item) for item in arguments)
        exact = _exact_types(arguments[0])
        return lambda value: (
            isinstance(value, Mapping)
            and (origin is Mapping or isinstance(value, dict))
            and (
                (
                    exact is not None
                    and isinstance(value, Scope)
                    and exact.issuperset(value.key_types)
                )
                or keys_check(value.keys())
            )
            and values_check(value.values())
        )
    if origin is Callable or annotation is Callable:
        return callable
    if isinstance(annotation, type) and is_protocol(annotation):
        annotations = get_annotations(annotation, eval_str=True)
        members = tuple(
            (
                name,
                _shape_predicate(annotations[name])
                if name in annotations
                else callable
                if callable(getattr(annotation, name, None))
                else None,
            )
            for name in get_protocol_members(annotation)
        )

        def matches_protocol(value: HeldValue) -> bool:
            """Check the protocol's declared attributes and methods.

            Parameters
            ----------
            value : HeldValue
                The candidate runtime value.

            Returns
            -------
            bool
                Whether all declared members have the required shapes.
            """
            for name, check in members:
                try:
                    member = getattr(value, name)
                except AttributeError:
                    return False
                if check is not None and not check(member):
                    return False
            return True

        return matches_protocol
    if isinstance(annotation, type):
        if annotation in _PRIMITIVES:
            return lambda value: type(value) is annotation
        return lambda value: isinstance(value, annotation)
    return lambda value: False


def validate_shape(value: HeldValue, annotation: HeldValue, *, path: str) -> None:
    """Validate a field against the closed kernel schema.

    Nested records have already validated their own fields, so this check
    inspects their classes without traversing their graphs again.

    Parameters
    ----------
    value : HeldValue
        The field value.
    annotation : HeldValue
        Its declared Python type or recursive alias.
    path : str
        The field path used in diagnostics.

    Raises
    ------
    TypeError
        If the value does not inhabit its annotation, or the annotation
        is outside the scalar, sequence, mapping, union, model, callable,
        and protocol schema.
    """
    if _shape_predicate(annotation)(value):
        return
    model_classes = _model_classes(annotation)
    if model_classes is not None:
        if isinstance(value, model_classes):
            return
        raise TypeError(
            f"invalid field {path}: expected {annotation!s}, got {type(value).__name__}"
        )
    if isinstance(annotation, TypeAliasType):
        validate_shape(value, annotation.__value__, path=path)
        return
    origin = get_origin(annotation)
    arguments = get_args(annotation)
    if origin is Literal:
        if any(type(value) is type(item) and value == item for item in arguments):
            return
    elif origin is Union:
        for candidate in arguments:
            try:
                validate_shape(value, candidate, path=path)
            except TypeError:
                continue
            return
    elif origin is tuple:
        if isinstance(value, tuple):
            if len(arguments) == 2 and arguments[1] is Ellipsis:
                for index, item in enumerate(value):
                    validate_shape(item, arguments[0], path=f"{path}[{index}]")
                return
            if len(value) == len(arguments):
                for index, (item, item_type) in enumerate(
                    zip(value, arguments, strict=True)
                ):
                    validate_shape(item, item_type, path=f"{path}[{index}]")
                return
    elif origin in {list, set, frozenset}:
        if isinstance(value, (list, set, frozenset)) and isinstance(
            value, cast(type, origin)
        ):
            for item in value:
                validate_shape(item, arguments[0], path=f"{path}.member")
            return
    elif origin in {dict, Mapping}:
        if isinstance(value, Mapping) and (
            origin is Mapping or isinstance(value, dict)
        ):
            key_type, value_type = arguments
            for key, item in value.items():
                validate_shape(key, key_type, path=f"{path}.key")
                validate_shape(item, value_type, path=f"{path}[{key!r}]")
            return
    elif origin is Callable or annotation is Callable:
        if callable(value):
            return
    elif isinstance(annotation, type) and is_protocol(annotation):
        annotations = get_annotations(annotation, eval_str=True)
        for name in get_protocol_members(annotation):
            try:
                member = getattr(value, name)
            except AttributeError:
                break
            if name in annotations:
                validate_shape(member, annotations[name], path=f"{path}.{name}")
            elif callable(getattr(annotation, name, None)) and not callable(member):
                break
        else:
            return
    elif isinstance(annotation, type):
        primitive = annotation in _PRIMITIVES
        if type(value) is annotation if primitive else isinstance(value, annotation):
            return
    else:
        raise TypeError(f"unsupported kernel annotation {annotation!s} at {path}")
    raise TypeError(
        f"invalid field {path}: expected {annotation!s}, got {type(value).__name__}"
    )


@cache
def _recursive_fields(
    class_: type[dx.Model],
) -> tuple[tuple[str, HeldValue, Callable[[HeldValue], bool]], ...]:
    """The fields of a kernel record whose shape is checked on construction.

    Parameters
    ----------
    class_ : type[didactic.api.Model]
        The record class.

    Returns
    -------
    tuple[tuple[str, HeldValue, Callable[[HeldValue], bool]], ...]
        Each opaque field's name, annotation, and compiled shape check.
    """
    annotations = field_types(class_)
    return tuple(
        (name, annotations[name], _shape_predicate(annotations[name]))
        for name, spec in class_.__field_specs__.items()
        if spec.is_opaque
    )


class QiecModel(ValueModel):
    """A kernel record with typed recursive fields and structural equality.

    Recursive fields retain their child models by value rather than
    flattening their runtime storage into a parent's encoded fields.
    Construction and immutable updates validate those field types.
    """

    @dx.model_validator()
    def _validate_recursive_fields(self) -> None:
        """Validate recursive fields against their resolved annotations.

        Raises
        ------
        TypeError
            If an opaque field does not inhabit its declared kernel type.
        """
        cls = type(self)
        storage = cast(
            "dict[str, HeldValue]", object.__getattribute__(self, "_opaque_storage")
        )
        for name, annotation, fits in _recursive_fields(cls):
            value = storage[name]
            if not fits(value):
                validate_shape(value, annotation, path=f"{cls.__name__}.{name}")

    def _comparison_key(
        self, *values: HeldValue
    ) -> tuple[tuple[Hashable, ...], tuple[ValueModel, ...]]:
        """Build a structural key for the fields defining nominal identity.

        Parameters
        ----------
        values : HeldValue
            The fields that equality compares, in order.

        Returns
        -------
        tuple[tuple[Hashable, ...], tuple[ValueModel, ...]]
            Local comparison keys and recursively compared child models.
        """
        children: list[ValueModel] = []
        return tuple(_value_key(value, children) for value in values), tuple(children)

    def _normalize_field(self, name: str, value: HeldValue) -> None:
        """Store a canonical recursive field during model validation.

        Parameters
        ----------
        name : str
            The declared opaque field to normalize.
        value : HeldValue
            Its validated canonical value.

        Raises
        ------
        TypeError
            If the field is encoded or the normalized value has the wrong type.
        """
        cls = type(self)
        if not cls.__field_specs__[name].is_opaque:
            raise TypeError(f"{name} is not a recursive kernel field")
        validate_shape(value, field_types(cls)[name], path=f"{cls.__name__}.{name}")
        self._store_opaque(name, value)


def child_models(node: QiecModel) -> Iterator[QiecModel]:
    """The records in one record's fields, at any depth of tuples.

    A field may also hold a number, a string or None, alone or in a tuple:
    an index sort has the arities of its constructors, and their names. Those
    are leaves and are left out.

    Parameters
    ----------
    node : QiecModel
        The record.

    Yields
    ------
    QiecModel
        Each record directly in a field or in a tuple there, field by field,
        and in a tuple the last first. The records inside a yielded one are
        not among them.
    """
    for name in type(node).__field_specs__:
        pending: list[HeldValue] = [getattr(node, name)]
        while pending:
            item = pending.pop()
            if isinstance(item, QiecModel):
                yield item
            elif isinstance(item, tuple):
                pending.extend(item)
