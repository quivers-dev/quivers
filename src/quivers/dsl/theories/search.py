"""A bounded search for a model that refutes the conservativity of an inclusion.

An inclusion ``S -> T`` is not conservative when some model ``M`` of ``S``
has no expansion to a model of ``T``; the free extension of ``M`` along
the inclusion then identifies two elements of ``M`` (see
`quivers.dsl.theories.classification`). `search_refutation` enumerates the
models of ``S`` whose carriers have at most ``bound`` elements per sort,
each carrier the integers ``0, ..., n - 1``, and asks panproto for the free
extension of each.

The enumeration assigns the operations' tables cell by cell and abandons a
partial assignment as soon as an instance of a law of ``S`` whose sides it
already determines fails, so it visits far fewer tables than the product of
their sizes. Every complete table is a candidate only: panproto checks it
against the laws of ``S`` (`quivers.gat.verify_model`) before its free
extension (`quivers.gat.sigma_model`) is taken. A search that finds no
refuting model establishes nothing beyond its bound.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from itertools import product

import didactic.api as dx

from quivers._values import OPAQUE_BY_IDENTITY, ValueModel
from quivers.gat import (
    Carrier,
    FiniteModel,
    IntValue,
    ModelRefused,
    OperationTable,
    TableEntry,
    sigma_model,
    verify_model,
)
from quivers.gat.engine import Json
from quivers.dsl.theories.models import MAX_ASSIGNMENTS, MAX_ELEMENTS, laws_as_equations
from quivers.dsl.theories.presentation import operations_of, sorts_of
from quivers.dsl.theories.values import ExtensionWitness, TheoryValue
from quivers.dsl.theories.views import inclusion_view

MAX_SEARCHED_MODELS = 10_000
"""The most complete models of the included theory one search examines."""


class SearchResult(dx.Model):
    """What a bounded search found.

    Parameters
    ----------
    bound : int
        The most elements a carrier had.
    models : int
        The models of the included theory examined.
    exhausted : bool
        Whether every model within the bound was examined, rather than
        the search stopping at `MAX_SEARCHED_MODELS`.
    witness : ExtensionWitness or None
        A model with no expansion, if one was found.
    """

    bound: int
    models: int = 0
    exhausted: bool = True
    witness: ExtensionWitness | None = None


type _Table = dict[tuple[int, ...], int]
"""A partial operation table, from argument tuples to results."""


def _evaluate(
    term: Json, assignment: Mapping[str, int], tables: Mapping[str, _Table]
) -> int | None:
    """The value of a serialized term under partial tables.

    Parameters
    ----------
    term : Json
        The term.
    assignment : mapping of str to int
        Its variables' values.
    tables : mapping of str to _Table
        The operations' tables so far.

    Returns
    -------
    int or None
        The value, or ``None`` when a cell it needs is not assigned yet.
    """
    if isinstance(term, dict):
        variable = term.get("Var")
        if isinstance(variable, str):
            return assignment[variable]
        application = term.get("App")
        if isinstance(application, dict):
            op = application.get("op")
            args = application.get("args")
            if isinstance(op, str) and isinstance(args, list):
                values: list[int] = []
                for argument in args:
                    value = _evaluate(argument, assignment, tables)
                    if value is None:
                        return None
                    values.append(value)
                return tables[op].get(tuple(values))
    raise ValueError(f"not a first-order term: {term!r}")


def _variable_sorts(
    term: Json,
    ops: Mapping[str, tuple[tuple[str, ...], tuple[str, ...], str]],
    expected: str | None,
    found: dict[str, str],
) -> str | None:
    """Record the sort of every variable of a term from its position.

    Parameters
    ----------
    term : Json
        The term.
    ops : mapping
        The operations' signatures.
    expected : str or None
        The sort the term has where it occurs, when known.
    found : dict of str to str
        The sorts found so far, updated in place.

    Returns
    -------
    str or None
        The term's sort, when known.
    """
    if isinstance(term, dict):
        variable = term.get("Var")
        if isinstance(variable, str):
            if expected is not None:
                found.setdefault(variable, expected)
            return found.get(variable)
        application = term.get("App")
        if isinstance(application, dict):
            op = application.get("op")
            args = application.get("args")
            if isinstance(op, str) and isinstance(args, list) and op in ops:
                _, inputs, output = ops[op]
                for argument, sort in zip(args, inputs, strict=True):
                    _variable_sorts(argument, ops, sort, found)
                return output
    return None


class _Law(ValueModel):
    """A law of the included theory, with its variables' sorts.

    Parameters
    ----------
    lhs, rhs : Json
        Its sides.
    names : tuple of str
        Its variables.
    sorts : tuple of str
        The sort of each variable.
    ops : tuple of str
        The operations it applies.
    """

    lhs: Json = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    rhs: Json = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    names: tuple[str, ...] = ()
    sorts: tuple[str, ...] = ()
    ops: tuple[str, ...] = ()


def _laws(theory: TheoryValue) -> tuple[_Law, ...]:
    """The laws of a theory that can prune a partial table.

    Parameters
    ----------
    theory : TheoryValue
        The theory.

    Returns
    -------
    tuple of _Law
        Every equation and rule whose variables all have a known sort.
    """
    ops = operations_of(theory.theory)
    laws: list[_Law] = []
    for entry in (*theory.theory.eqs, *theory.theory.directed_eqs):
        if not isinstance(entry, dict):
            continue
        found: dict[str, str] = {}
        left = _variable_sorts(entry["lhs"], ops, None, found)
        right = _variable_sorts(entry["rhs"], ops, left, found)
        _variable_sorts(entry["lhs"], ops, right, found)
        names = _names(entry["lhs"]) | _names(entry["rhs"])
        if not names <= set(found):
            continue
        laws.append(
            _Law(
                lhs=entry["lhs"],
                rhs=entry["rhs"],
                names=tuple(sorted(names)),
                sorts=tuple(found[n] for n in sorted(names)),
                ops=tuple(sorted(_applied(entry["lhs"]) | _applied(entry["rhs"]))),
            )
        )
    return tuple(laws)


def _names(term: Json) -> set[str]:
    """The variables of a serialized term.

    Parameters
    ----------
    term : Json
        The term.

    Returns
    -------
    set of str
        Its variables.
    """
    if isinstance(term, dict):
        variable = term.get("Var")
        if isinstance(variable, str):
            return {variable}
        return set().union(*(_names(v) for v in term.values()))
    if isinstance(term, list):
        return set().union(*(_names(v) for v in term))
    return set()


def _applied(term: Json) -> set[str]:
    """The operations a serialized term applies.

    Parameters
    ----------
    term : Json
        The term.

    Returns
    -------
    set of str
        Its operations.
    """
    found: set[str] = set()
    if isinstance(term, dict):
        application = term.get("App")
        if isinstance(application, dict) and isinstance(application.get("op"), str):
            op = application["op"]
            assert isinstance(op, str)
            found.add(op)
        for value in term.values():
            found |= _applied(value)
    elif isinstance(term, list):
        for value in term:
            found |= _applied(value)
    return found


def _consistent(
    laws: Sequence[_Law],
    touched: str,
    sizes: Mapping[str, int],
    tables: Mapping[str, _Table],
) -> bool:
    """Whether no determined instance of a law that applies ``touched`` fails.

    Parameters
    ----------
    laws : sequence of _Law
        The laws.
    touched : str
        The operation whose table just grew.
    sizes : mapping of str to int
        Each sort's carrier size.
    tables : mapping of str to _Table
        The tables so far.

    Returns
    -------
    bool
        False when some instance has two determined, different sides.
    """
    for law in laws:
        if touched not in law.ops:
            continue
        for values in product(*(range(sizes[s]) for s in law.sorts)):
            assignment = dict(zip(law.names, values, strict=True))
            left = _evaluate(law.lhs, assignment, tables)
            if left is None:
                continue
            right = _evaluate(law.rhs, assignment, tables)
            if right is not None and left != right:
                return False
    return True


def _models(
    theory: TheoryValue, sizes: Mapping[str, int]
) -> Iterator[dict[str, _Table]]:
    """Every table assignment of a theory's operations at given carrier sizes
    that no determined law instance refutes.

    Parameters
    ----------
    theory : TheoryValue
        The theory.
    sizes : mapping of str to int
        Each sort's carrier size.

    Yields
    ------
    dict of str to _Table
        Complete tables, one per operation.
    """
    ops = operations_of(theory.theory)
    laws = _laws(theory)
    cells: list[tuple[str, tuple[int, ...], int]] = []
    for op, (_, inputs, output) in ops.items():
        for args in product(*(range(sizes[s]) for s in inputs)):
            cells.append((op, tuple(args), sizes[output]))
    tables: dict[str, _Table] = {op: {} for op in ops}

    def extend(index: int) -> Iterator[dict[str, _Table]]:
        """Assign the cells from ``index`` on.

        Parameters
        ----------
        index : int
            The first unassigned cell.

        Yields
        ------
        dict of str to _Table
            Each complete, unrefuted assignment.
        """
        if index == len(cells):
            yield {op: dict(table) for op, table in tables.items()}
            return
        op, args, size = cells[index]
        for value in range(size):
            tables[op][args] = value
            if _consistent(laws, op, sizes, tables):
                yield from extend(index + 1)
            del tables[op][args]

    yield from extend(0)


def _finite_model(
    theory: TheoryValue, sizes: Mapping[str, int], tables: Mapping[str, _Table]
) -> FiniteModel:
    """A searched model as panproto's finite model record.

    Parameters
    ----------
    theory : TheoryValue
        Its theory.
    sizes : mapping of str to int
        Each sort's carrier size.
    tables : mapping of str to _Table
        The operations' tables.

    Returns
    -------
    FiniteModel
        Carriers of integers and the tables.
    """
    return FiniteModel(
        theory=theory.theory.name,
        carriers=tuple(
            Carrier(sort=s, elements=tuple(IntValue(value=i) for i in range(n)))
            for s, n in sizes.items()
        ),
        tables=tuple(
            OperationTable(
                op=op,
                entries=tuple(
                    TableEntry(
                        args=tuple(IntValue(value=a) for a in args),
                        result=IntValue(value=result),
                    )
                    for args, result in sorted(table.items())
                ),
            )
            for op, table in tables.items()
        ),
    )


def _describe(sizes: Mapping[str, int], tables: Mapping[str, _Table]) -> str:
    """A searched model as text.

    Parameters
    ----------
    sizes : mapping of str to int
        Each sort's carrier size.
    tables : mapping of str to _Table
        The operations' tables.

    Returns
    -------
    str
        ``S = {0, 1, 2}; unit() = 0; mul(0, 1) = 1, ...``.
    """
    parts = [
        f"{s} = {{{', '.join(str(i) for i in range(n))}}}" for s, n in sizes.items()
    ]
    for op, table in tables.items():
        parts.append(
            ", ".join(
                f"{op}({', '.join(str(a) for a in args)}) = {result}"
                for args, result in sorted(table.items())
            )
        )
    return "; ".join(parts)


def search_refutation(
    base: TheoryValue, extension: TheoryValue, bound: int
) -> SearchResult:
    """Search the models of an included theory, up to a size bound, for one
    with no expansion to the extension.

    Parameters
    ----------
    base : TheoryValue
        The included theory, every sort without parameters.
    extension : TheoryValue
        A theory that includes it.
    bound : int
        The most elements a carrier may have; every size vector from one
        element per sort up to ``bound`` per sort is tried, smallest total
        first.

    Returns
    -------
    SearchResult
        The first model found whose free extension identifies two of its
        elements, or the number of models examined without one.

    Raises
    ------
    ValueError
        If ``bound`` is less than one.
    """
    if bound < 1:
        raise ValueError(f"a search bound is a positive number, not {bound}")
    sorts = list(sorts_of(base.theory))
    inclusion = inclusion_view(f"{base.name}#into#{extension.name}", base, extension)
    checked = laws_as_equations(base.theory)
    vectors = sorted(
        product(range(1, bound + 1), repeat=len(sorts)), key=lambda v: (sum(v), v)
    )
    examined = 0
    for vector in vectors:
        sizes = dict(zip(sorts, vector, strict=True))
        for tables in _models(base, sizes):
            if examined >= MAX_SEARCHED_MODELS:
                return SearchResult(bound=bound, models=examined, exhausted=False)
            model = _finite_model(base, sizes, tables)
            if verify_model(model, checked, MAX_ASSIGNMENTS).status != "passed":
                continue
            examined += 1
            try:
                free = sigma_model(
                    inclusion, base.theory, extension.theory, model, MAX_ELEMENTS
                )
            except ModelRefused:
                continue
            images: dict[tuple[str, str], int] = {}
            for pair in free.unit:
                if not isinstance(pair.element, IntValue):
                    continue
                key = (pair.sort, pair.image.model_dump_json())
                seen = images.get(key)
                if seen is not None and seen != pair.element.value:
                    return SearchResult(
                        bound=bound,
                        models=examined,
                        witness=ExtensionWitness(
                            model=f"the model found by search ({_describe(sizes, tables)})",
                            sort=pair.sort,
                            left=str(seen),
                            right=str(pair.element.value),
                        ),
                    )
                images[key] = pair.element.value
    return SearchResult(bound=bound, models=examined)


__all__ = ["MAX_SEARCHED_MODELS", "SearchResult", "search_refutation"]
