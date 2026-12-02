"""Classifying an inclusion of theories, after CASL's annotations.

An inclusion ``S -> T`` is

* **definitional** when every model of ``S`` has exactly one expansion to
  a model of ``T``;
* **conservative** when every model of ``S`` has an expansion;
* **neither** when some model of ``S`` has none.

The checker establishes a classification by sufficient syntactic
conditions and refutes one with a model, never by name or by trust:

* ``T`` adds no sorts, every operation it adds has exactly one defining
  law ``f(x1, ..., xn) = t`` with distinct variables and ``t`` built from
  ``S``'s operations and operations defined before ``f``, and every other
  law it adds holds in ``S`` extended by those definitions (panproto
  derives it): **definitional**;
* every operation ``T`` adds that is not so defined has a result sort
  ``T`` adds, and every other law it adds either holds in that
  definitional part or relates terms of a sort ``T`` adds: elements of
  ``S``'s sorts are then built only from ``S``'s operations and the
  definitions, so the new sorts can be interpreted freely over any model
  of ``S`` without touching it: **conservative**;
* a finite model ``M`` of ``S`` whose free extension along the inclusion
  (Σ, computed by panproto) identifies two of its elements has no
  expansion, since an expansion would split the unit: **neither**, with
  ``M`` and the two elements as witness.

Anything else is **undetermined**: the checker records it, and a
declaration that claims more must say the claim is assumed.
"""

from __future__ import annotations

from collections.abc import Sequence

import didactic.api as dx
import panproto

from quivers._values import OPAQUE_BY_IDENTITY, ValueModel
from quivers.gat import (
    Derivable,
    Discharged,
    ModelRefused,
    MorphismRecord,
    ViewRefused,
    check_view,
    sigma_model,
)
from quivers.gat.engine import Json
from quivers.dsl.theories.algebra import term_operations
from quivers.dsl.theories.carriers import render_value
from quivers.dsl.theories.models import MAX_ELEMENTS
from quivers.dsl.theories.presentation import (
    operations_of,
    restricted,
    sort_parameters,
    sorts_of,
    with_laws,
)
from quivers.dsl.theories.search import SearchResult, search_refutation
from quivers.dsl.theories.values import (
    CheckedModel,
    Classification,
    ExtensionWitness,
    TheoryValue,
)
from quivers.dsl.theories.views import inclusion_view


class Verdict(dx.Model):
    """The classification of one inclusion and the argument for it.

    Parameters
    ----------
    classification : Classification
        What the checker established.
    reason : str
        Why.
    witness : ExtensionWitness or None
        The model with no expansion, for ``"neither"``.
    search : SearchResult or None
        The bounded model search, when the inclusion asked for one and the
        classification was not settled without it.
    """

    classification: Classification
    reason: str
    witness: ExtensionWitness | None = None
    search: SearchResult | None = None


class _Law(ValueModel):
    """A law of the extension that the included theory does not have.

    Parameters
    ----------
    name : str
        Its flat name.
    lhs, rhs : Json
        Its serialized sides.
    """

    name: str
    lhs: Json = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    rhs: Json = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)


def _variable(term: Json) -> str | None:
    """The variable a serialized term is, if it is one.

    Parameters
    ----------
    term : Json
        The term.

    Returns
    -------
    str or None
        The variable's name.
    """
    if isinstance(term, dict) and isinstance(term.get("Var"), str):
        name = term["Var"]
        assert isinstance(name, str)
        return name
    return None


def _variables(term: Json) -> set[str]:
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
    found: set[str] = set()
    stack: list[Json] = [term]
    while stack:
        current = stack.pop()
        name = _variable(current)
        if name is not None:
            found.add(name)
        elif isinstance(current, dict):
            stack.extend(current.values())
        elif isinstance(current, list):
            stack.extend(current)
    return found


def _head(term: Json) -> tuple[str, list[Json]] | None:
    """The operation a serialized term applies, and its arguments.

    Parameters
    ----------
    term : Json
        The term.

    Returns
    -------
    tuple or None
        The operation and its arguments, or ``None`` for a variable.
    """
    if isinstance(term, dict):
        application = term.get("App")
        if isinstance(application, dict):
            op = application.get("op")
            args = application.get("args")
            if isinstance(op, str) and isinstance(args, list):
                return op, args
    return None


def _definition(law: _Law, new_ops: set[str]) -> tuple[str, Json] | None:
    """The operation a law explicitly defines, and its definiens.

    Parameters
    ----------
    law : _Law
        The law.
    new_ops : set of str
        The operations the extension adds.

    Returns
    -------
    tuple or None
        ``(f, t)`` when one side is ``f(x1, ..., xn)`` with ``f`` new and
        distinct variables, and the other side ``t`` has no other variables
        and does not apply ``f``.
    """
    for left, right in ((law.lhs, law.rhs), (law.rhs, law.lhs)):
        head = _head(left)
        if head is None or head[0] not in new_ops:
            continue
        op, args = head
        names = [_variable(a) for a in args]
        if any(n is None for n in names) or len(set(names)) != len(names):
            continue
        if not _variables(right) <= {n for n in names if n is not None}:
            continue
        if op in term_operations(right):
            continue
        return op, right
    return None


def _ordered_definitions(
    candidates: dict[str, tuple[_Law, Json]], base_ops: set[str]
) -> dict[str, _Law]:
    """The candidate definitions that are well founded.

    Parameters
    ----------
    candidates : dict
        Each new operation with exactly one defining law, and its definiens.
    base_ops : set of str
        The operations of the included theory.

    Returns
    -------
    dict of str to _Law
        The operations defined, in an order where each definiens uses only
        the included operations and operations defined earlier.
    """
    defined: dict[str, _Law] = {}
    progress = True
    while progress:
        progress = False
        for op, (law, definiens) in candidates.items():
            if op in defined:
                continue
            if term_operations(definiens) <= base_ops | set(defined):
                defined[op] = law
                progress = True
    return defined


def _equation_entry(law: _Law) -> dict[str, Json]:
    """A law as a serialized equation.

    Parameters
    ----------
    law : _Law
        The law.

    Returns
    -------
    dict
        ``{"name", "lhs", "rhs"}``.
    """
    return {"name": law.name, "lhs": law.lhs, "rhs": law.rhs}


def _holds_in(
    law: _Law, definitional: panproto.Theory, sorts: set[str], ops: set[str]
) -> bool:
    """Whether panproto derives a law in a theory.

    Parameters
    ----------
    law : _Law
        The law.
    definitional : panproto.Theory
        The theory.
    sorts : set of str
        Its sorts.
    ops : set of str
        Its operations.

    Returns
    -------
    bool
        Whether the identity view from the theory with only this law into
        ``definitional`` discharges it.
    """
    single = with_laws(
        definitional, f"{definitional.name}#{law.name}", [_equation_entry(law)], []
    )
    morphism = MorphismRecord(
        name=f"{law.name}#holds",
        domain=single.name,
        codomain=definitional.name,
        sort_map={s: s for s in sorts},
        op_renames={o: o for o in ops},
    )
    try:
        checked = check_view(morphism, single, definitional)
    except ViewRefused:
        return False
    return all(isinstance(o, Discharged | Derivable) for o in checked.obligations)


def _sort_of(
    term: Json, ops: dict[str, tuple[tuple[str, ...], tuple[str, ...], str]]
) -> str | None:
    """The sort of a serialized term applying an operation.

    Parameters
    ----------
    term : Json
        The term.
    ops : dict
        The operations' signatures.

    Returns
    -------
    str or None
        The result sort of its head operation, or ``None`` for a variable.
    """
    head = _head(term)
    if head is None or head[0] not in ops:
        return None
    return ops[head[0]][2]


def classify(
    base: TheoryValue,
    extension: TheoryValue,
    models: Sequence[CheckedModel],
    search_bound: int | None = None,
) -> Verdict:
    """Classify the inclusion of one theory into another that includes it.

    Parameters
    ----------
    base : TheoryValue
        The included theory.
    extension : TheoryValue
        A theory that includes it.
    models : sequence of CheckedModel
        Checked models of ``base``, which may refute conservativity.
    search_bound : int or None
        When given, and neither the syntactic conditions nor ``models``
        settle the classification, the models of ``base`` with at most
        this many elements per sort are searched for one with no expansion
        (`quivers.dsl.theories.search.search_refutation`).

    Returns
    -------
    Verdict
        The classification and its argument. A search that finds nothing
        leaves it undetermined within its bound, never conservative.
    """
    base_sorts = set(sorts_of(base.theory))
    base_ops = set(operations_of(base.theory))
    ext_ops = operations_of(extension.theory)
    new_sorts = set(sorts_of(extension.theory)) - base_sorts
    new_ops = set(ext_ops) - base_ops
    base_laws = set(base.names("eq", "rule"))
    laws = [
        _Law(name=str(entry["name"]), lhs=entry["lhs"], rhs=entry["rhs"])
        for entry in (*extension.theory.eqs, *extension.theory.directed_eqs)
        if isinstance(entry, dict) and entry.get("name") not in base_laws
    ]
    candidates: dict[str, list[tuple[_Law, Json]]] = {}
    for law in laws:
        found = _definition(law, new_ops)
        if found is not None:
            candidates.setdefault(found[0], []).append((law, found[1]))
    unique = {op: pairs[0] for op, pairs in candidates.items() if len(pairs) == 1}
    defined = _ordered_definitions(unique, base_ops)
    definition_names = {law.name for law in defined.values()}
    definitional_ops = base_ops | set(defined)
    definitional_sorts = set(base_sorts)
    for op in defined:
        _, inputs, output = ext_ops[op]
        definitional_sorts.update((*inputs, output))
    definitional = with_laws(
        restricted(
            extension.theory,
            f"{extension.name}#definitional",
            definitional_sorts,
            definitional_ops,
        ),
        f"{extension.name}#definitional",
        [
            *(e for e in base.theory.eqs),
            *(
                {"name": e["name"], "lhs": e["lhs"], "rhs": e["rhs"]}
                for e in base.theory.directed_eqs
                if isinstance(e, dict)
            ),
            *(_equation_entry(law) for law in defined.values()),
        ],
        [],
    )
    blocking_laws: list[_Law] = []
    for law in laws:
        if law.name in definition_names:
            continue
        mentioned = term_operations(law.lhs) | term_operations(law.rhs)
        if mentioned <= definitional_ops and _holds_in(
            law, definitional, definitional_sorts, definitional_ops
        ):
            continue
        blocking_laws.append(law)
    undefined = sorted(new_ops - set(defined))
    if not new_sorts and not undefined and not blocking_laws:
        return Verdict(
            classification="definitional",
            reason=(
                "it adds no sorts, defines each operation it adds explicitly, and "
                "every other law it adds holds in the included theory with those "
                "definitions"
                if new_ops or laws
                else "it adds nothing to the included theory"
            ),
        )
    into_old = [op for op in undefined if ext_ops[op][2] not in new_sorts]
    old_sort_laws = [
        law
        for law in blocking_laws
        if (_sort_of(law.lhs, ext_ops) or _sort_of(law.rhs, ext_ops)) not in new_sorts
    ]
    if not into_old and not old_sort_laws:
        return Verdict(
            classification="conservative",
            reason=(
                "every operation it adds without a definition has a result sort it "
                "adds, and every other law it adds relates terms of a sort it adds"
            ),
        )
    witness = _refute(base, extension, models)
    if witness is not None:
        return Verdict(
            classification="neither",
            reason=(
                f"model {witness.model!r} of {base.name!r} has no expansion: the "
                f"laws of {extension.name!r} identify its elements {witness.left} and "
                f"{witness.right} of sort {witness.sort!r}"
            ),
            witness=witness,
        )
    blockers = [f"operation {op!r}" for op in into_old] + [
        f"law {_display(extension, law.name)!r}" for law in old_sort_laws
    ]
    reason = (
        "the checker neither establishes nor refutes conservativity: "
        + ", ".join(blockers)
        + " may constrain the included theory's sorts, and no checked model of "
        f"{base.name!r} refutes it"
    )
    if search_bound is None:
        return Verdict(classification="undetermined", reason=reason)
    if any(sort_parameters(base.theory).values()):
        return Verdict(
            classification="undetermined",
            reason=reason
            + "; the bounded search enumerates models of theories whose sorts "
            "take no parameters, and models of dependent sorts await fibered "
            "models in panproto (panproto/panproto#439)",
        )
    search = search_refutation(base, extension, search_bound)
    if search.witness is not None:
        found = search.witness
        return Verdict(
            classification="neither",
            reason=(
                f"{found.model}, a model of {base.name!r} with at most "
                f"{search_bound} elements per sort, has no expansion: the laws of "
                f"{extension.name!r} identify its elements {found.left} and "
                f"{found.right} of sort {found.sort!r}"
            ),
            witness=found,
            search=search,
        )
    scope = (
        f"none of the {search.models} models of {base.name!r} with at most "
        f"{search_bound} elements per sort refutes it"
        if search.exhausted
        else f"the search stopped after {search.models} models of {base.name!r} "
        f"with at most {search_bound} elements per sort without refuting it"
    )
    return Verdict(
        classification="undetermined",
        reason=f"{reason}; undetermined within bound {search_bound}: {scope}",
        search=search,
    )


def _display(value: TheoryValue, flat: str) -> str:
    """How a law of a theory is named in messages.

    Parameters
    ----------
    value : TheoryValue
        The theory.
    flat : str
        The law's flat name.

    Returns
    -------
    str
        Its local name when the theory declares it, its flat name otherwise.
    """
    member = value.member("eq", flat) or value.member("rule", flat)
    if member is not None and member.origin == value.name:
        return member.local
    return flat


def _refute(
    base: TheoryValue, extension: TheoryValue, models: Sequence[CheckedModel]
) -> ExtensionWitness | None:
    """A checked model of the included theory with no expansion, if one is known.

    Parameters
    ----------
    base : TheoryValue
        The included theory.
    extension : TheoryValue
        The extension.
    models : sequence of CheckedModel
        Checked models.

    Returns
    -------
    ExtensionWitness or None
        The first model of ``base`` whose free extension identifies two of
        its elements, with the two elements.
    """
    inclusion = inclusion_view(f"{base.name}#into#{extension.name}", base, extension)
    for model in models:
        if model.theory != base.name:
            continue
        try:
            free = sigma_model(
                inclusion, base.theory, extension.theory, model.model, MAX_ELEMENTS
            )
        except ModelRefused:
            continue
        images: dict[tuple[str, str], str] = {}
        for pair in free.unit:
            key = (pair.sort, pair.image.model_dump_json())
            element = render_value(pair.element)
            seen = images.get(key)
            if seen is not None and seen != element:
                return ExtensionWitness(
                    model=model.name, sort=pair.sort, left=seen, right=element
                )
            images[key] = element
    return None


__all__ = ["Verdict", "classify"]
