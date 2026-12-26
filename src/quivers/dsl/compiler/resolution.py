"""Compiler mixin: unified type resolution.

A single `_resolve_any_space` walks any `ObjectExpr` to either a
`SetObject` (discrete) or a `ContinuousSpace` (continuous). The
``_resolve_type`` and ``_resolve_space`` forwarders are
type-narrowing wrappers so callers that already know they want a
discrete object can demand one without re-encoding the constraint
in every call site.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import didactic.api as dx

from quivers.continuous.spaces import ContinuousSpace, Euclidean, ProductSpace
from quivers.core.objects import (
    CoproductSet,
    EnumSet,
    FinSet,
    ProductSet,
    SetObject,
    ValueSet,
)
from quivers.dsl.ast_nodes import (
    ContinuousConstructor,
    DiscreteConstructor,
    ObjectCoproduct,
    ObjectDecl,
    ObjectEffectApply,
    ObjectExpr,
    TypeName,
    ObjectProduct,
    ObjectSlash,
    QiecRecordDecl,
    QiecTypeExpr,
    QiecTypeName,
    ObjectOfType,
    TypeOfValues,
)
from quivers.dsl.compiler._prelude import CompileError
from quivers.dsl.emit import static_argument_to_source
from quivers.dsl.modules.type_objects import type_object
from quivers.dsl.spaces import SPACES, VALUE_TYPES, SpaceSpec, space_spec
from quivers.dsl.term_elaboration import checked_elaborator
from quivers.qiec.axes import FiniteAxisError, axis_elements, axis_size
from quivers.qiec.axis_data import ModuleDeclarations
from quivers.qiec.index_sort_types import finite_index_sort, index_sort_family
from quivers.qiec.types import (
    INT,
    REAL,
    STRING,
    AxisType,
    IndexLiteral,
    TypeApplication,
    TypeExpr,
)

if TYPE_CHECKING:
    from quivers.dsl.ast_nodes import Module
    from quivers.qiec.module import QiecModule


def _prod(xs: list[int]) -> int:
    out = 1
    for x in xs:
        out *= x
    return out


def _finset_literal(bind_name: str, digits: str, line: int, col: int) -> FinSet:
    """Build the `FinSet` an integer literal in type position denotes.

    A `FinSet` carries at least one element, so a literal ``0`` names
    no object at all; reporting that here keeps the diagnostic on the
    literal's own line and column instead of surfacing as a bare
    validation error from the object constructor.
    """
    cardinality = int(digits)
    if cardinality < 1:
        raise CompileError(
            f"FinSet cardinality must be at least 1, got {cardinality}; "
            f"the empty finite set is not an inhabitable type",
            line,
            col,
        )
    return FinSet(name=bind_name, cardinality=cardinality)


class _ResolutionMixin:
    """Mixin: unified resolution of type expressions.

    The compiler base provides ``_objects`` and ``_spaces``; the
    annotations below pin them so the type checker can verify every
    access from a mixin method.
    """

    _objects: dict[str, SetObject]
    _spaces: dict[str, ContinuousSpace]
    _qiec_source: Module | None
    _qiec_file_path: str
    qiec_module: QiecModule | None

    def _resolve_index_size(self, texpr: ObjectExpr) -> int:
        """Resolve a type expression in index position to a cardinality.

        Used by the let-expression factor evaluator to determine the
        axis size of each binder at compile time. Any resolved
        `SetObject` exposes its cardinality directly; a
        `ContinuousSpace` is illegal in this position.
        """
        obj = self._resolve_type(texpr)
        card = getattr(obj, "cardinality", None)
        if card is None:
            line = getattr(texpr, "line", 0)
            col = getattr(texpr, "col", 0)
            raise CompileError(
                f"index must be a finite-set object, got {type(obj).__name__}",
                line,
                col,
            )
        return int(card)

    def _resolve_type(
        self,
        texpr: ObjectExpr,
        bind_name: str | None = None,
    ) -> SetObject:
        """Resolve a type expression that must denote a discrete object.

        Calls `_resolve_any_space` and rejects continuous-space
        results. ``bind_name`` is consulted when the type is an
        anonymous integer literal so the synthesised `FinSet`
        carries the declaration's name.
        """
        if (
            isinstance(texpr, TypeName)
            and texpr.name.isdigit()
            and texpr.name not in self._objects
            and bind_name is not None
        ):
            return _finset_literal(
                bind_name,
                texpr.name,
                texpr.line,
                texpr.col,
            )
        obj = self._resolve_any_space(texpr)
        if isinstance(obj, ContinuousSpace):
            raise CompileError(
                f"expected a discrete object here, got continuous "
                f"space {type(obj).__name__}",
                getattr(texpr, "line", 0),
                getattr(texpr, "col", 0),
            )
        return obj

    def _resolve_any_space(self, texpr: ObjectExpr):
        """Resolve a type expression to a SetObject or ContinuousSpace.

        Dispatches on the `ObjectExpr` variant. Product types
        mix discrete and continuous components: a product whose
        every factor is discrete becomes a `ProductSet`; any
        continuous component lifts the whole product into a
        `ProductSpace`.
        """
        if isinstance(texpr, TypeName):
            return self._resolve_type_name(texpr)
        if isinstance(texpr, ObjectOfType):
            named = type_object(texpr)
            if isinstance(named, ObjectExpr):
                return self._resolve_any_space(named)
            return self._object_of_values(
                static_argument_to_source(named), self._lowered_type(named), texpr
            )
        if isinstance(texpr, DiscreteConstructor):
            return self._resolve_discrete_constructor(texpr)
        if isinstance(texpr, ContinuousConstructor):
            return self._resolve_continuous_constructor(texpr)
        if isinstance(texpr, ObjectProduct):
            components = [self._resolve_any_space(c) for c in texpr.components]
            if any(isinstance(c, ContinuousSpace) for c in components):
                return ProductSpace(components=tuple(components))
            return ProductSet(components=tuple(components))
        if isinstance(texpr, ObjectCoproduct):
            components = [self._resolve_any_space(c) for c in texpr.components]
            if any(isinstance(c, ContinuousSpace) for c in components):
                raise CompileError(
                    "coproduct of continuous spaces is not supported",
                    getattr(texpr, "line", 0),
                    getattr(texpr, "col", 0),
                )
            return CoproductSet(components=tuple(components))
        if isinstance(texpr, (ObjectSlash, ObjectEffectApply)):
            raise CompileError(
                f"{type(texpr).__name__}: residuated / effect-typed "
                f"expressions do not resolve to a concrete object or "
                f"space outside a schema pattern context",
                getattr(texpr, "line", 0),
                getattr(texpr, "col", 0),
            )
        raise CompileError(
            f"unsupported type expression: {type(texpr).__name__}",
            getattr(texpr, "line", 0),
            getattr(texpr, "col", 0),
        )

    # -----------------------------------------------------------------
    # specialised resolvers
    # -----------------------------------------------------------------

    def _resolve_type_name(
        self,
        texpr: TypeName,
    ) -> SetObject | ContinuousSpace:
        name = texpr.name
        if name.isdigit():
            return _finset_literal(f"_{name}", name, texpr.line, texpr.col)
        if name in self._objects:
            return self._objects[name]
        if name in self._spaces:
            return self._spaces[name]
        type_ = self._value_type(name)
        if type_ is not None:
            return self._object_of_values(name, type_, texpr)
        raise CompileError(
            f"undefined object or space {name!r}",
            texpr.line,
            texpr.col,
        )

    def _object_of_values(
        self, name: str, type_: TypeExpr, node: TypeName | ObjectOfType | ObjectDecl
    ) -> SetObject | ContinuousSpace:
        """The object whose elements are a type's values.

        Parameters
        ----------
        name : str
            The object's name: the type's own, where the type is named as
            an object, or the one a declaration gives it. The set of a
            finite type's elements is named by the type, so every
            occurrence of one finite type names one object.
        type_ : TypeExpr
            The type.
        node : TypeName | ObjectOfType | ObjectDecl
            Where the object is named, which the object's text is read
            from.

        Returns
        -------
        SetObject or ContinuousSpace
            The line for ``Real``, the set of its elements for a finite
            type, and a `ValueSet` for a type with no finite enumeration,
            such as a list, a recursive type or a family a module hides. A
            program may take or return the values of a `ValueSet`, and no
            axis ranges over one.
        """
        if type_ == REAL:
            return Euclidean(name=name, dim=1)
        assert self.qiec_module is not None
        shown = (
            node.name
            if isinstance(node, TypeName)
            else name
            if isinstance(node, ObjectOfType)
            else static_argument_to_source(node.init.type_expr)
            if isinstance(node.init, TypeOfValues)
            else name
        )
        try:
            elements = axis_elements(type_, ModuleDeclarations(self.qiec_module))
        except FiniteAxisError:
            return ValueSet(name=name, type_name=shown, counted=type_ in (INT, STRING))
        return EnumSet(name=shown, elements=tuple(item.label for item in elements))

    def _value_type(self, name: str) -> TypeExpr | None:
        """The type a name denotes where an object stands.

        Parameters
        ----------
        name : str
            The name.

        Returns
        -------
        TypeExpr or None
            A builtin value type, the type of a finite index sort's
            elements, or the type a family or record without binders
            declares; None when the name declares no type.
        """
        if self.qiec_module is None or self._qiec_source is None:
            return None
        if name in VALUE_TYPES:
            return VALUE_TYPES[name]
        declared = self._declared_axis(name)
        if declared is not None:
            return declared
        if not any(
            isinstance(item, QiecRecordDecl) and item.name == name
            for item in self._qiec_source.statements
        ):
            return None
        return self._lowered_type(QiecTypeName(name=name))

    def _lowered_type(self, type_expr: QiecTypeExpr) -> TypeExpr:
        """The checked type a type expression of the module denotes.

        Parameters
        ----------
        type_expr : QiecTypeExpr
            A closed type, as the flat program writes it.

        Returns
        -------
        TypeExpr
            Its type in the module's checked core.
        """
        assert self.qiec_module is not None and self._qiec_source is not None
        return checked_elaborator(
            self.qiec_module, self._qiec_source, self._qiec_file_path
        )._lower_type(type_expr, ())

    def _axis_is_open(self, axis: QiecTypeExpr) -> bool:
        """Whether an axis has no size the compiled runtime can allocate.

        Parameters
        ----------
        axis : QiecTypeExpr
            The axis a ``for`` or a reduction writes.

        Returns
        -------
        bool
            True for a type of a functor's parameter, or one built from
            it, whose number of values an application fixes. False
            without a checked module, whose refusal is reported instead.
        """
        if self.qiec_module is None or self._qiec_source is None:
            return False
        size = axis_size(self._lowered_type(axis), ModuleDeclarations(self.qiec_module))
        return not isinstance(size, IndexLiteral)

    def _declared_axis(self, name: str) -> AxisType | None:
        """The type a name declares in the module's checked core.

        Parameters
        ----------
        name : str
            The name.

        Returns
        -------
        AxisType or None
            The type of a finite index sort's elements (`index_sort_family`),
            or the application of the family without parameters or
            indices, the name declares; None otherwise.
        """
        module = self.qiec_module if self._qiec_source is not None else None
        if module is None:
            return None
        sort = next((item for item in module.index_sorts if item.name == name), None)
        if sort is not None:
            if not finite_index_sort(sort):
                return None
            built = index_sort_family(sort).family
            return TypeApplication(constructor=built.type_constructor)
        family = next(
            (
                item
                for item in module.families
                if item.name == name and not (*item.parameters, *item.indices)
            ),
            None,
        )
        if family is None:
            return None
        return TypeApplication(constructor=family.type_constructor)

    def _resolve_discrete_constructor(
        self,
        texpr: DiscreteConstructor,
    ) -> SetObject:
        if texpr.constructor != "FinSet":
            raise CompileError(
                f"unknown discrete constructor {texpr.constructor!r}",
                texpr.line,
                texpr.col,
            )
        if len(texpr.args) != 1:
            raise CompileError(
                f"FinSet(N) takes exactly one argument; got {len(texpr.args)}",
                texpr.line,
                texpr.col,
            )
        arg = texpr.args[0]
        if arg.isdigit():
            return _finset_literal(
                f"_FinSet_{arg}",
                arg,
                texpr.line,
                texpr.col,
            )
        if arg in self._objects:
            return self._objects[arg]
        raise CompileError(
            f"FinSet({arg!r}): argument must be an integer literal or "
            f"a previously-declared object name",
            texpr.line,
            texpr.col,
        )

    def _resolve_continuous_constructor(
        self,
        texpr: ContinuousConstructor,
    ) -> ContinuousSpace:
        """Resolve ``Real 3``, ``Complex 2``, ``Stiefel 5 2``, ... to a space.

        The surface writes size arguments by juxtaposition and options
        in a brace block; both are bound onto the keyword fields of the
        space's runtime model through the constructor's row of the
        [space catalogue][quivers.dsl.spaces.SPACES]. Every arity,
        option-name, size-positivity and model violation is reported
        against the constructor's own line and column.

        Parameters
        ----------
        texpr : ContinuousConstructor
            The constructor as written.

        Returns
        -------
        ContinuousSpace
            The space it denotes.

        Raises
        ------
        CompileError
            If the constructor is unknown, its arguments or options do
            not fit its row, or the space's model refuses them.
        """
        ctor_name = texpr.constructor
        spec = space_spec(ctor_name)
        if spec is None:
            raise CompileError(
                f"unknown space constructor {ctor_name!r}; available: {sorted(SPACES)}",
                texpr.line,
                texpr.col,
            )
        sizes = [self._eval_size_arg(arg, texpr) for arg in texpr.args]
        self._check_ctor_arity(ctor_name, spec, sizes, texpr)
        for size in sizes:
            if size < 1:
                raise CompileError(
                    f"{ctor_name}: dimension must be at least 1, got {size}; "
                    f"a zero-dimensional space has no values to sample",
                    texpr.line,
                    texpr.col,
                )
        bound = [_prod(sizes)] if spec.fuses_sizes else list(sizes)
        options: dict[str, float | int] = {}
        for key, val in texpr.kwargs.items():
            if key not in spec.option_fields:
                allowed = (
                    ", ".join(repr(k) for k in spec.option_fields)
                    if spec.option_fields
                    else "none"
                )
                raise CompileError(
                    f"{ctor_name}: unknown option {key!r}; accepted options: {allowed}",
                    texpr.line,
                    texpr.col,
                )
            options[key] = self._eval_scalar_kwarg(val, texpr)
        low = options.get("low")
        high = options.get("high")
        if low is not None and high is not None and high <= low:
            raise CompileError(
                f"{ctor_name}: high={high} must be strictly greater than low={low}",
                texpr.line,
                texpr.col,
            )
        synth_name = f"_{ctor_name}_" + "_".join(str(size) for size in sizes)
        model = ContinuousSpace.__variants__[spec.space_kind]
        if not issubclass(model, ContinuousSpace):
            raise TypeError(
                f"the space catalogue names {spec.space_kind!r} for {ctor_name}, "
                f"which is no continuous space"
            )
        fields: dict[str, str | float | int] = {
            "name": synth_name,
            **dict(zip(spec.size_fields, bound, strict=True)),
            **options,
        }
        try:
            return model(**fields)
        except dx.ValidationError as error:
            raise CompileError(
                "; ".join(entry.msg for entry in error.entries),
                texpr.line,
                texpr.col,
            ) from error

    def _check_ctor_arity(
        self,
        ctor_name: str,
        spec: SpaceSpec,
        sizes: list[int],
        texpr: ContinuousConstructor,
    ) -> None:
        """Reject a size-argument count the constructor cannot bind."""
        wanted = len(spec.size_fields)
        if spec.fuses_sizes:
            if len(sizes) >= 1:
                return
            raise CompileError(
                f"{ctor_name} takes at least one dimension argument; got 0",
                texpr.line,
                texpr.col,
            )
        if len(sizes) == wanted:
            return
        names = " ".join(spec.size_fields)
        raise CompileError(
            f"{ctor_name} takes exactly {wanted} size argument(s) "
            f"({names}); got {len(sizes)}",
            texpr.line,
            texpr.col,
        )

    def _eval_size_arg(self, arg: str, texpr) -> int:
        if arg.isdigit():
            return int(arg)
        if arg in self._objects:
            card = getattr(self._objects[arg], "cardinality", None)
            if card is None:
                raise CompileError(
                    f"object {arg!r} has no cardinality",
                    texpr.line,
                    texpr.col,
                )
            return int(card)
        raise CompileError(
            f"size argument {arg!r}: not an integer literal or a "
            f"previously-declared finite object",
            texpr.line,
            texpr.col,
        )

    def _eval_scalar_kwarg(self, val: float | int | str, texpr) -> float | int:
        if isinstance(val, (int, float)):
            return val
        raise CompileError(
            f"keyword argument {val!r}: not a numeric literal",
            texpr.line,
            texpr.col,
        )


__all__ = []
