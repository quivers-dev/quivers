"""Specialize inferred objects and validate indices from checked QIEC types."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from numbers import Integral

import didactic.api as dx
import torch
from quivers.dsl.modules.elaborate import written_refusal
from quivers.family_catalog import FamilyCatalog

from quivers.dsl.ast_nodes import (
    AxisSpec,
    ContinuousConstructor,
    DiscreteConstructor,
    Module,
    ObjectDecl,
    ObjectParam,
    OptionEntry,
    OptionList,
    OptionName,
    OptionString,
    OptionValue,
    ProgramDecl,
    QiecIndexBinder,
    QiecIndexName,
    QiecIndexLiteral,
    QiecNatSort,
    TypeFromExpr,
    TypeName,
    CallStep,
    ExprMorphismCall,
    MarginalizeStep,
    ObserveStep,
    SampleStep,
)
from quivers.dsl.compiler._prelude import CompileError
from quivers.qiec.structures import StructureDecl
from quivers.qiec import (
    Call,
    Gather,
    IndexTerm,
    IndexSum,
    IndexVariable,
    ProgramEntry,
    QiecModule,
    Var,
    tensor_shape,
)
from quivers.qiec.types import IndexProduct, index_variables


def _shape(value: object, name: str) -> tuple[int, ...]:
    shape = getattr(value, "shape", None)
    if shape is not None:
        return tuple(shape)
    if isinstance(value, str):
        return ()
    if isinstance(value, Sequence):
        children = [_shape(item, name) for item in value]
        if children and any(child != children[0] for child in children):
            raise ValueError(
                f"datum {name!r} is ragged; provide a rectangular tensor or an explicitly structured type"
            )
        return (len(value), *(children[0] if children else ()))
    return ()


def _checked_source(
    source: Module,
    retained: tuple[Module, QiecModule] | None,
    families: FamilyCatalog | None = None,
) -> QiecModule:
    """Reuse checked evidence only for the identical, unrevised source AST."""
    if retained is not None and retained[0] is source:
        return retained[1]
    from quivers.dsl.qiec_lowering import lower_qvr_to_qiec

    return lower_qvr_to_qiec(source, families=families)


def _walk(value: object) -> Iterator[dx.Model]:
    pending = [value]
    seen: dict[int, dx.Model] = {}
    while pending:
        node = pending.pop()
        if id(node) in seen:
            continue
        if isinstance(node, dx.Model):
            # Decoded child records may otherwise release their identities
            # before another field is read.
            seen[id(node)] = node
            yield node
            pending.extend(getattr(node, name) for name in type(node).__field_specs__)
        elif isinstance(node, tuple):
            pending.extend(node)


def external_index_bounds(
    module: QiecModule, entry: ProgramEntry
) -> dict[str, tuple[IndexTerm, ...]]:
    """Read outer-axis bounds of external gather indices from checked values."""
    external = {
        p.name
        for p in entry.parameters
        if p.role in {"data", "index_map", "observation"}
    }
    computations = {c.id: c for c in module.computations}
    pending = [entry.computation]
    seen = set()
    bounds: dict[str, list[IndexTerm]] = {}
    while pending:
        identity = pending.pop()
        if identity in seen or identity not in computations:
            continue
        seen.add(identity)
        for node in _walk(computations[identity].body):
            if isinstance(node, Call):
                pending.append(node.callee)
            if not isinstance(node, Gather):
                continue
            value = node.value
            type_ = (
                value.local.type
                if isinstance(value, Var)
                else getattr(value, "result_type", None)
            )
            shape = tensor_shape(type_) if type_ is not None else None
            if shape is None or not shape[1]:
                continue
            index = node.index
            while isinstance(index, Gather):
                index = index.value
            if isinstance(index, Var) and index.local.name in external:
                bounds.setdefault(index.local.name, []).append(shape[1][0])
    return {name: tuple(values) for name, values in bounds.items()}


def _inferred_objects(module: Module) -> dict[str, ObjectDecl]:
    return {
        name: statement
        for statement in module.statements
        if isinstance(statement, ObjectDecl)
        and isinstance(statement.init, TypeFromExpr)
        and isinstance(statement.init.expr, DiscreteConstructor)
        and statement.init.expr.args == ("_",)
        for name in statement.names
    }


def has_inferred_objects(module: Module) -> bool:
    """Whether binding must determine at least one finite object size."""
    return bool(_inferred_objects(module))


def _shape_equations(
    entry: ProgramEntry, data: Mapping[str, object], allowed: Mapping[str, object]
) -> list[tuple[IndexTerm, int, str]]:
    """Read exact shape equations within one declared extent namespace."""
    equations = []
    for parameter in entry.parameters:
        if parameter.name not in data:
            continue
        shape = tensor_shape(parameter.type)
        supplied = _shape(data[parameter.name], parameter.name)
        if shape is None or len(shape[1]) != len(supplied):
            continue
        for dimension, size in zip(shape[1], supplied, strict=True):
            terms = (
                index_variables(dimension)
                if isinstance(dimension, IndexVariable | IndexSum | IndexProduct)
                else ()
            )
            if terms and all(
                term.identity is None and term.name in allowed for term in terms
            ):
                equations.append((dimension, size, parameter.name))
    return equations


def _axis_option_names(value: OptionValue) -> tuple[str, ...]:
    """Names in an already identified static axis option, excluding values."""
    if isinstance(value, OptionName | OptionString):
        return (value.value,)
    if isinstance(value, OptionList):
        return tuple(name for item in value.items for name in _axis_option_names(item))
    return ()


def _substitute_axis_option(
    value: OptionValue, objects: Mapping[str, str]
) -> OptionValue:
    """Substitute static axis names without rewriting runtime option symbols."""
    if isinstance(value, OptionName | OptionString):
        return value.with_(value=objects.get(value.value, value.value))
    if isinstance(value, OptionList):
        return value.with_(
            items=tuple(_substitute_axis_option(item, objects) for item in value.items)
        )
    return value


def infer_data_objects(
    module: Module,
    data: Mapping[str, object],
    *,
    checked_source: tuple[Module, QiecModule] | None = None,
    families: FamilyCatalog | None = None,
) -> Module:
    """Replace ``FinSet _`` when the checked inputs provide consistent evidence."""
    extents = data_object_extents(
        module, data, checked_source=checked_source, families=families
    )
    return _specialize_program_parameters(
        with_data_object_extents(module, extents), data, families=families
    )


def with_data_object_extents(module: Module, extents: Mapping[str, int]) -> Module:
    """Write each open object's solved size into its declaration.

    Parameters
    ----------
    module : Module
        The module, declaring objects as ``FinSet _``.
    extents : Mapping[str, int]
        The solved size of each open object.

    Returns
    -------
    Module
        The module with ``FinSet N`` for each solved object, or the module
        itself when there is none.
    """
    if not extents:
        return module
    statements = []
    for statement in module.statements:
        if isinstance(statement, ObjectDecl) and any(
            name in extents for name in statement.names
        ):
            for name in statement.names:
                statements.append(
                    statement.with_(
                        names=(name,),
                        init=TypeFromExpr(
                            expr=DiscreteConstructor(
                                constructor="FinSet", args=(str(extents[name]),)
                            )
                        ),
                    )
                )
        else:
            statements.append(statement)
    return module.with_(statements=tuple(statements))


def specialize_data_extents(
    checked: QiecModule,
    extents: Mapping[str, int],
    structures: Sequence[StructureDecl],
) -> QiecModule | None:
    """Specialize a checked module at the solved sizes of its open objects.

    An open object ``object A : FinSet _`` is a static index binder of each
    program that reads it, in the program's computation and its entry. The
    specialized module substitutes the size for the binder and drops it,
    as a run specializes a static telescope, so the checked body is used
    as it is: a collection form over the object stays one loop, and the
    module's size does not depend on the data.

    Parameters
    ----------
    checked : QiecModule
        The module checked with its objects open.
    extents : Mapping[str, int]
        The solved size of each open object.
    structures : Sequence[StructureDecl]
        The structure declarations of the module with the sizes written,
        whose object declarations replace the open ones.

    Returns
    -------
    QiecModule or None
        The specialized module, or ``None`` when a binder of an object's
        name appears anywhere but a telescope's top level (a nested binder
        that would capture the substitution), which re-elaboration handles.
    """
    from quivers.qiec.kinds import IndexBinder, NatSort
    from quivers.qiec.substitution import (
        StaticSubstitution,
        substitute_computation,
        substitute_index,
        substitute_predicate,
        substitute_row,
        substitute_type,
    )
    from quivers.qiec.types import IndexLiteral

    substitution = StaticSubstitution(
        indices=tuple(
            (name, IndexLiteral(value=size, sort=NatSort()))
            for name, size in sorted(extents.items())
        )
    )

    def opens(telescope: tuple[object, ...]) -> bool:
        return any(
            isinstance(binder, IndexBinder) and binder.name in extents
            for binder in telescope
        )

    def kept(telescope: tuple[object, ...]) -> tuple[object, ...]:
        return tuple(
            binder
            for binder in telescope
            if not (isinstance(binder, IndexBinder) and binder.name in extents)
        )

    def nested_binders(term: object) -> bool:
        from quivers.qiec.module import _children

        pending = [term]
        while pending:
            node = pending.pop()
            if isinstance(node, IndexBinder) and node.name in extents:
                return True
            pending.extend(_children(node))
        return False

    # only a program reads the module's object: a define naming an open
    # object binds its own extent, which each call instantiates
    programs = {entry.computation for entry in checked.entries}
    computations = []
    for computation in checked.computations:
        if computation.id not in programs or not opens(computation.telescope):
            computations.append(computation)
            continue
        if nested_binders(computation.body):
            return None
        computations.append(
            computation.with_(
                telescope=kept(computation.telescope),
                parameters=tuple(
                    parameter.with_(type=substitute_type(parameter.type, substitution))
                    for parameter in computation.parameters
                ),
                body=substitute_computation(computation.body, substitution),
                type=computation.type.with_(
                    effects=substitute_row(computation.type.effects, substitution),
                    result=substitute_type(computation.type.result, substitution),
                ),
                predicates=tuple(
                    substitute_predicate(item, substitution)
                    for item in computation.predicates
                ),
            )
        )
    entries = []
    for entry in checked.entries:
        if not opens(entry.telescope):
            entries.append(entry)
            continue
        entries.append(
            entry.with_(
                telescope=kept(entry.telescope),
                parameters=tuple(
                    parameter.with_(type=substitute_type(parameter.type, substitution))
                    for parameter in entry.parameters
                ),
                sites=tuple(
                    site.with_(
                        batch=tuple(
                            axis.with_(size=substitute_index(axis.size, substitution))
                            for axis in site.batch
                        ),
                        event=tuple(
                            axis.with_(size=substitute_index(axis.size, substitution))
                            for axis in site.event
                        ),
                    )
                    for site in entry.sites
                ),
            )
        )
    written = {
        structure.name: structure
        for structure in structures
        if structure.kind == "object" and structure.name in extents
    }
    return checked.with_(
        computations=tuple(computations),
        entries=tuple(entries),
        structures=tuple(
            written.get(structure.name, structure)
            if structure.kind == "object"
            else structure
            for structure in checked.structures
        ),
    )


class UnsizedObjectError(CompileError):
    """An open object that the bound entry reaches and no datum sizes.

    Parameters
    ----------
    entry : str
        The entry the data are bound to.
    objects : tuple[str, ...]
        The flat names of the unsized objects, in name order.
    line, col : int
        Where the entry is declared, whose scope writes the objects' names.
    """

    def __init__(
        self, entry: str, objects: tuple[str, ...], line: int = 0, col: int = 0
    ) -> None:
        self.entry = entry
        self.objects = objects
        listed = ", ".join(repr(name) for name in objects)
        noun = "object" if len(objects) == 1 else "objects"
        super().__init__(
            f"no datum of {entry!r} determines the size of its open {noun} "
            f"{listed}; supply data whose checked shape or index range "
            "determines it, or replace `FinSet _` with an explicit size",
            line,
            col,
        )


def data_object_extents(
    module: Module,
    data: Mapping[str, object],
    *,
    entry_name: str | None = None,
    checked_source: tuple[Module, QiecModule] | None = None,
    families: FamilyCatalog | None = None,
) -> dict[str, int]:
    """Solve the size of each open object from the checked inputs.

    With an entry, the objects solved are exactly the open objects the
    checked entry's telescope binds, which are the ones its parameters and
    body reach, in its own module or an imported one, and a datum sizes
    an object only through a parameter of that entry. An open object no
    entry of the binding reaches keeps its open declaration.

    Parameters
    ----------
    module : Module
        The module, declaring objects as ``FinSet _``.
    data : Mapping[str, object]
        The data by parameter name.
    entry_name : str or None
        The entry the data are bound to; None binds every entry's
        parameters and solves every open object.
    checked_source : tuple[Module, QiecModule] or None
        The module checked with its objects open, reused when it is the
        same source.
    families : FamilyCatalog or None
        The native families the module is checked with.

    Returns
    -------
    dict[str, int]
        Each solved object's size; empty when the module declares none.

    Raises
    ------
    UnsizedObjectError
        If the entry reaches an open object no datum sizes.
    CompileError
        If the data give inconsistent sizes, an index outside a size, no
        entry of the given name, or, without an entry, no size for an
        open object.
    """
    try:
        return _solved_extents(module, data, entry_name, checked_source, families)
    except CompileError as error:
        # the solver names each object by its flat name
        raise error.with_message(written_refusal(error, module.spellings)) from error


def _solved_extents(
    module: Module,
    data: Mapping[str, object],
    entry_name: str | None,
    checked_source: tuple[Module, QiecModule] | None,
    families: FamilyCatalog | None,
) -> dict[str, int]:
    """The sizes `data_object_extents` gives, its refusals naming flat names.

    Parameters
    ----------
    module, data, entry_name, checked_source, families
        As `data_object_extents` takes them.

    Returns
    -------
    dict[str, int]
        Each solved object's size.

    Raises
    ------
    CompileError
        As `data_object_extents` raises it, before its names are written.
    """
    inferred = _inferred_objects(module)
    if not inferred:
        return {}
    checked = _checked_source(module, checked_source, families)
    entries = checked.entries
    if entry_name is not None:
        bound = next((item for item in entries if item.name == entry_name), None)
        if bound is None:
            raise CompileError(f"entry {entry_name!r} has no checked input contract")
        entries = (bound,)
        reached = {binder.name for binder in bound.telescope if binder.name in inferred}
        inferred = {
            name: declaration
            for name, declaration in inferred.items()
            if name in reached
        }
        if not inferred:
            return {}
    evidence: dict[str, tuple[int, str]] = {}
    affine_equations: list[tuple[IndexTerm, int]] = []
    affine_sources: set[str] = set()
    lower_bounds: dict[str, tuple[int, str]] = {}
    for entry in entries:
        for dimension, size, source in _shape_equations(entry, data, inferred):
            affine_equations.append((dimension, size))
            affine_sources.add(source)
        for name, dimensions in external_index_bounds(checked, entry).items():
            if name not in data:
                continue
            relevant = [
                d.name
                for d in dimensions
                if isinstance(d, IndexVariable) and d.name in inferred
            ]
            if not relevant:
                continue
            value = torch.as_tensor(data[name])
            if (
                value.is_floating_point()
                or value.is_complex()
                or value.dtype == torch.bool
            ):
                raise TypeError(f"index datum {name!r} must contain integers")
            if value.numel() == 0:
                continue
            if bool((value < 0).any()):
                raise ValueError(f"index datum {name!r} contains a negative index")
            for axis in relevant:
                bound = (int(value.max()) + 1, name)
                if axis not in lower_bounds or lower_bounds[axis][0] < bound[0]:
                    lower_bounds[axis] = bound
    if affine_equations:
        from quivers.qiec.index_arithmetic import infer_index_extents

        try:
            forced = infer_index_extents(
                affine_equations, {name: value for name, (value, _) in evidence.items()}
            )
        except (TypeError, ValueError) as error:
            declaration = next(iter(inferred.values()))
            raise CompileError(
                f"cannot infer extents from {', '.join(sorted(affine_sources))}: {error}",
                declaration.line,
                declaration.col,
            ) from error
        for name, value in forced.items():
            evidence.setdefault(name, (value, ", ".join(sorted(affine_sources))))
    for axis, (minimum, source) in lower_bounds.items():
        if axis in evidence and evidence[axis][0] < minimum:
            declaration = inferred[axis]
            raise CompileError(
                f"inferred size of {axis!r} is {evidence[axis][0]}, but indices {source!r} require at least {minimum}",
                declaration.line,
                declaration.col,
            )
        evidence.setdefault(axis, (minimum, source))
    if missing := sorted(set(inferred) - set(evidence)):
        if entry_name is not None:
            declared = next(
                (
                    statement
                    for statement in module.statements
                    if getattr(statement, "name", None) == entry_name
                ),
                None,
            )
            raise UnsizedObjectError(
                entry_name,
                tuple(missing),
                0 if declared is None else declared.line,
                0 if declared is None else declared.col,
            )
        name = missing[0]
        declaration = inferred[name]
        raise CompileError(
            f"cannot infer the size of {name!r}; supply data whose checked shape or index range determines it, or replace `FinSet _` with an explicit size",
            declaration.line,
            declaration.col,
        )
    return {name: evidence[name][0] for name in inferred}


def _specialize_program_parameters(
    module: Module,
    data: Mapping[str, object],
    *,
    entry_name: str | None = None,
    checked_source: tuple[Module, QiecModule] | None = None,
    families: FamilyCatalog | None = None,
) -> Module:
    """Solve scoped finite binders from explicit arguments and checked shapes.

    Each entry has its own binder namespace. Substitution changes only syntax
    carrying static indices or object references; external values stay shared.
    An entry name limits specialization to that entry and retains other
    programs' own interfaces.
    """
    candidates = {
        declaration.name: {
            parameter.name: parameter
            for parameter in (*declaration.binders, *(declaration.type_params or ()))
            if isinstance(parameter, ObjectParam)
            and parameter.universe == "FinSet"
            or isinstance(parameter, QiecIndexBinder)
            and isinstance(parameter.sort, QiecNatSort)
        }
        for declaration in module.statements
        if isinstance(declaration, ProgramDecl)
        and (entry_name is None or declaration.name == entry_name)
    }
    candidates = {name: binders for name, binders in candidates.items() if binders}
    if not candidates or not data:
        return module
    checked = _checked_source(module, checked_source, families)
    solutions: dict[str, dict[str, int]] = {}
    for entry in checked.entries:
        binders = candidates.get(entry.name, {})
        if not binders:
            continue
        supplied_extents = {}
        for name, binder in binders.items():
            if name not in data:
                continue
            value = data[name]
            if isinstance(binder, ObjectParam) and isinstance(value, str):
                continue
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
                raise TypeError(
                    f"static extent {name!r} requires a nonnegative integer"
                )
            supplied_extents[name] = int(value)
        equations = _shape_equations(entry, data, binders)
        from quivers.qiec.index_arithmetic import infer_index_extents

        try:
            evidence = infer_index_extents(
                [(term, size) for term, size, _ in equations], supplied_extents
            )
        except (TypeError, ValueError) as error:
            binder = next(iter(binders.values()))
            sources = ", ".join(sorted({name for _, _, name in equations}))
            raise CompileError(
                f"cannot infer extents from {sources}: {error}", binder.line, binder.col
            ) from error
        if evidence:
            solutions[entry.name] = evidence
    if not solutions:
        return module
    # Binding an exported entry must not consume the static arguments of its
    # callers. Keep referenced declarations as generic templates under fresh
    # internal names; the original entry can then specialize independently.
    called = {
        node.morphism
        if isinstance(node, SampleStep | ObserveStep | MarginalizeStep)
        else node.callee
        if isinstance(node, ExprMorphismCall)
        else node.call.callee
        for node in _walk(module)
        if isinstance(
            node,
            SampleStep | ObserveStep | MarginalizeStep | ExprMorphismCall | CallStep,
        )
    }
    names = {
        name
        for statement in module.statements
        for name in (
            *getattr(statement, "names", ()),
            getattr(statement, "name", None),
        )
        if isinstance(name, str)
    }
    generic_names: dict[str, str] = {}
    for name in sorted(called.intersection(solutions)):
        generic = f"__qvr_template_{name}"
        while generic in names:
            generic += "_"
        names.add(generic)
        generic_names[name] = generic

    def retain_generic_calls(
        value: object, shadowed: frozenset[str] = frozenset()
    ) -> object:
        if isinstance(value, ProgramDecl):
            shadowed = frozenset(p.name for p in value.type_params or ())
        if isinstance(value, tuple):
            items = tuple(retain_generic_calls(item, shadowed) for item in value)
            return (
                value
                if all(a is b for a, b in zip(value, items, strict=True))
                else items
            )
        if not isinstance(value, dx.Model):
            return value
        changed = {}
        for field in type(value).__field_specs__:
            original = getattr(value, field)
            rewritten = retain_generic_calls(original, shadowed)
            if rewritten is not original:
                changed[field] = rewritten
        if isinstance(value, SampleStep | ObserveStep | MarginalizeStep):
            if value.morphism not in shadowed:
                if value.morphism in generic_names:
                    changed["morphism"] = generic_names[value.morphism]
        elif isinstance(value, ExprMorphismCall):
            if value.callee not in shadowed:
                if value.callee in generic_names:
                    changed["callee"] = generic_names[value.callee]
        elif isinstance(value, CallStep):
            if value.call.callee not in shadowed and value.call.callee in generic_names:
                changed["call"] = changed.get("call", value.call).with_(
                    callee=generic_names[value.call.callee]
                )
        return value.with_(**changed) if changed else value

    if generic_names:
        declarations = {
            s.name: s for s in module.statements if isinstance(s, ProgramDecl)
        }
        clones = tuple(
            declarations[name].with_(name=generic)
            for name, generic in generic_names.items()
        )
        module = retain_generic_calls(
            module.with_(statements=(*clones, *module.statements))
        )
    occupied = set(names)
    statements = []
    for declaration in module.statements:
        if (
            not isinstance(declaration, ProgramDecl)
            or declaration.name not in solutions
        ):
            statements.append(declaration)
            continue
        sizes = solutions[declaration.name]
        objects = {}
        object_positions = set()
        for node in _walk(declaration):
            if isinstance(node, TypeName):
                object_positions.add(node.name)
            elif isinstance(node, AxisSpec):
                object_positions.update((*node.over, *node.iid_over))
            elif isinstance(node, OptionEntry) and node.key in {"over", "iid_over"}:
                object_positions.update(_axis_option_names(node.value))
        for name, size in sizes.items():
            if name not in object_positions and not isinstance(
                candidates[declaration.name][name], ObjectParam
            ):
                # A Nat used only in static indices may be zero. It does not
                # introduce a categorical object or an inhabitable FinSet.
                continue
            object_name = f"__qvr_{declaration.name}_{name}"
            while object_name in occupied:
                object_name += "_"
            occupied.add(object_name)
            objects[name] = object_name
            statements.append(
                ObjectDecl(
                    names=(object_name,),
                    init=TypeFromExpr(
                        expr=DiscreteConstructor(
                            constructor="FinSet", args=(str(size),)
                        )
                    ),
                )
            )

        def substitute(value: object) -> object:
            if isinstance(value, OptionEntry) and value.key in {"over", "iid_over"}:
                return value.with_(value=_substitute_axis_option(value.value, objects))
            if isinstance(value, TypeName) and value.name in objects:
                return value.with_(name=objects[value.name])
            if isinstance(value, QiecIndexName) and value.name in sizes:
                return QiecIndexLiteral(
                    value=sizes[value.name], line=value.line, col=value.col
                )
            if isinstance(value, AxisSpec):
                return value.with_(
                    over=tuple(objects.get(name, name) for name in value.over),
                    iid_over=tuple(objects.get(name, name) for name in value.iid_over),
                )
            if isinstance(value, ContinuousConstructor | DiscreteConstructor):
                from quivers.dsl.program_templates import substitute_program_object

                return substitute_program_object(
                    value,
                    {name: TypeName(name=str(size)) for name, size in sizes.items()},
                )
            if isinstance(value, tuple):
                return tuple(substitute(item) for item in value)
            if isinstance(value, dx.Model):
                return value.with_(
                    **{
                        field: substitute(getattr(value, field))
                        for field in type(value).__field_specs__
                        if field not in {"binders", "type_params"}
                    }
                )
            return value

        specialized = substitute(declaration)
        remaining = tuple(
            p for p in declaration.type_params or () if p.name not in sizes
        )
        statements.append(
            specialized.with_(
                binders=tuple(p for p in declaration.binders if p.name not in sizes),
                type_params=remaining or None,
            )
        )
    return module.with_(statements=tuple(statements))


__all__ = []
