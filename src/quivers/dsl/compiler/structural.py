"""Compiler mixin: structural artifacts.

Handles signature, encoder, decoder, and loss declarations.
"""

from __future__ import annotations

import importlib
import inspect
from collections.abc import Callable
from typing import Literal

import didactic.api as dx
import torch
import torch.nn as nn

from quivers.dsl.ast_nodes import (
    DecoderDecl,
    EncoderDecl,
    JudgmentDecl,
    LossDecl,
    OptionEntry,
    OptionList,
    OptionName,
    OptionNumber,
    OptionString,
    OptionType,
    QiecTypeExpr,
    QiecTypeName,
    SyntaxDecl,
    SortVocabLiteral,
)
from quivers.dsl.emit import _emit_qiec_type
from quivers.dsl.compiler._options import (
    check_option_keys,
    find_option,
    get_option_call,
    get_option_int,
    get_option_name,
    get_option_value,
    has_option,
)
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.structural.encoder import (
    Encoder,
    PerOpFn,
    make_default_op_fn,
    make_default_var_init,
)
from quivers.structural.decoder import Decoder
from quivers.structural.losses import LossEntry, LossRegistry
from quivers.structural.signature import (
    DATA_VALUE_TYPES,
    BoundVariable,
    Constructor,
    DataLeaf,
    DataValueType,
    EdgeKind,
    InheritedSort,
    Signature,
    Sort,
    SortVocabEntry,
    VertexKind,
    vocabulary_conflict,
)
from quivers.dsl._object_languages import (
    check_object_languages,
    compile_theory,
)
from quivers.structural.theories.judgments import JudgmentSystem
from quivers.structural.theories.theory import SignatureTheory
from quivers.dsl.compiler._prelude import (
    CompileError,
    _decode_vocab_literal,
)


def _decode_vocab_option(
    sig_name: str,
    sort_name: str,
    options: tuple[OptionEntry, ...],
    line: int,
    col: int,
) -> tuple[SortVocabLiteral, ...]:
    """Read the ``vocab=[...]`` option of a sort declaration.

    Items may be string, integer, or float literals. Identifier
    items are rejected: a vocabulary entry is a data value, not a
    name. Returns an empty tuple when the option is absent.
    """
    entry = find_option(options, "vocab")
    if entry is None:
        return ()
    v = entry.value
    if not isinstance(v, OptionList):
        raise CompileError(
            f"syntax {sig_name!r}: sort {sort_name!r}: vocab option "
            f"must be a list, got {type(v).__name__}",
            line,
            col,
        )
    lits: list[SortVocabLiteral] = []
    for item in v.items:
        if isinstance(item, OptionString):
            # ``OptionString.value`` carries the unescaped Python str;
            # _decode_vocab_literal expects the surface-with-quotes
            # form, so re-quote via ``repr`` of an str (single-quoted)
            # then convert to a double-quoted literal.
            text = '"' + item.value.replace("\\", "\\\\").replace('"', '\\"') + '"'
            lits.append(SortVocabLiteral(kind="string", text=text))
        elif isinstance(item, OptionNumber):
            value = item.value
            if value.is_integer():
                lits.append(SortVocabLiteral(kind="integer", text=str(int(value))))
            else:
                lits.append(SortVocabLiteral(kind="float", text=repr(value)))
        else:
            raise CompileError(
                f"syntax {sig_name!r}: sort {sort_name!r}: vocab entries "
                f"must be string, integer, or float literals; got "
                f"{type(item).__name__}",
                line,
                col,
            )
    return tuple(lits)


def _option_at(
    options: tuple[OptionEntry, ...], key: str, line: int, col: int
) -> tuple[int, int]:
    """The location of an option entry, or of its declaration without one.

    Parameters
    ----------
    options : tuple of OptionEntry
        A declaration's options.
    key : str
        The option's key.
    line, col : int
        The declaration's location.

    Returns
    -------
    tuple of int
        The entry's line and column when it is written, else ``(line, col)``.
    """
    entry = find_option(options, key)
    if entry is None:
        return line, col
    return entry.line, entry.col


def _decode_type_option(
    sig_name: str,
    sort_name: str,
    kind: str,
    options: tuple[OptionEntry, ...],
    line: int,
    col: int,
) -> DataValueType | str | None:
    """Read the ``type=T`` option of a sort declaration.

    ``Int``, ``String`` and ``Real`` are the scalar value types; any other
    type, a name or a type applied to its arguments, makes the sort a constant of the signature, whose values the
    declaring module's type of that name gives (`Sort.constant`).

    Parameters
    ----------
    sig_name : str
        The syntax's name.
    sort_name : str
        The sort's name.
    kind : str
        The sort's kind.
    options : tuple of OptionEntry
        The sort's options.
    line, col : int
        The sort's location.

    Returns
    -------
    DataValueType or str or None
        The stated scalar value type, the written declared type of a
        constant, or ``None`` when the option is absent.

    Raises
    ------
    CompileError
        If the option is not a type, or is written on an object or index
        sort.
    """
    entry = find_option(options, "type")
    if entry is not None and isinstance(entry.value, OptionType):
        stated = _emit_qiec_type(entry.value.type)
    else:
        stated = get_option_name(options, "type", line=line, col=col)
    if stated is None:
        return None
    at = _option_at(options, "type", line, col)
    if kind != "data":
        raise CompileError(
            f"syntax {sig_name!r}: sort {sort_name!r}: the type option states "
            f"the values of a `data` sort; a sort of kind {kind!r} has none to "
            "state",
            *at,
            code="qiec-kind",
        )
    for admitted in DATA_VALUE_TYPES:
        if stated == admitted:
            return admitted
    return stated


def constant_type_expressions(decl: SyntaxDecl) -> dict[str, QiecTypeExpr]:
    """The written type of every constant sort of a syntax declaration.

    A constant is a data sort whose ``type`` option names a type other than
    ``Int``, ``String`` and ``Real``, keyed by the sort's name, or a type a
    constructor argument names in place of a sort of the ``sorts`` block,
    keyed by its written name, as `_signature_from_declaration` registers
    it.

    Parameters
    ----------
    decl : SyntaxDecl
        The syntax declaration.

    Returns
    -------
    dict of str to QiecTypeExpr
        Each constant's written type, located at its option entry or at
        the constructor that names it.
    """
    found: dict[str, QiecTypeExpr] = {}
    for sort in (sort for part in decl.parts for sort in part.sorts):
        entry = find_option(sort.options, "type")
        if entry is None:
            continue
        if isinstance(entry.value, OptionType):
            found[sort.name] = entry.value.type
            continue
        if not isinstance(entry.value, OptionName):
            continue
        if entry.value.value in DATA_VALUE_TYPES:
            continue
        found[sort.name] = QiecTypeName(
            name=entry.value.value, line=entry.line, col=entry.col
        )
    declared = {sort.name for part in decl.parts for sort in part.sorts}
    for constructor in (item for part in decl.parts for item in part.constructors):
        for argument in constructor.arguments:
            if argument.sort in declared or argument.sort in DATA_VALUE_TYPES:
                continue
            found.setdefault(
                argument.sort,
                QiecTypeName(
                    name=argument.sort, line=constructor.line, col=constructor.col
                ),
            )
    return found


def _vocab_entry(
    kind: Literal["string", "integer", "float"],
    value: DataLeaf,
    stated: DataValueType | None,
) -> SortVocabEntry:
    """One vocabulary entry, an integer of a ``Real`` sort as its float.

    Parameters
    ----------
    kind : str
        The literal's kind.
    value : DataLeaf
        The decoded literal.
    stated : DataValueType or None
        The sort's stated value type.

    Returns
    -------
    SortVocabEntry
        The entry.
    """
    if stated == "Real" and kind == "integer" and isinstance(value, int):
        return SortVocabEntry(kind="float", value=float(value))
    return SortVocabEntry(kind=kind, value=value)


# Closed option-key sets for the structural surface. Each set lives
# next to the code that consumes it; `check_option_keys`
# rejects anything outside the set with a did-you-mean diagnostic.
#
# * Sorts read the embedding ``dim``, the closed ``vocab`` and the
#   stated value ``type`` of a data sort.
# * Encoders read only ``factory``; a factory-backed encoder's option
#   block is deliberately open-ended (every other entry is a factory
#   keyword argument validated against the factory's own Python
#   signature in `_build_encoder_from_factory`), so strict
#   key-checking applies only to non-factory encoders.
# * Decoders read the search ``depth`` and the optional complete support limit.
# * Losses read the ``weight`` scalar, the ``on`` attachment call,
#   and the bare ``global`` attachment flag.
_SORT_OPTION_KEYS: frozenset[str] = frozenset({"dim", "vocab", "type"})
_ENCODER_OPTION_KEYS: frozenset[str] = frozenset({"factory"})
_DECODER_OPTION_KEYS: frozenset[str] = frozenset({"depth", "max_candidates"})
_LOSS_OPTION_KEYS: frozenset[str] = frozenset({"weight", "on", "global"})


def _refuse_constants(
    role: Literal["encoder", "decoder"], decl: EncoderDecl | DecoderDecl, sig: Signature
) -> None:
    """Refuse an encoder or decoder over a signature with a constant.

    Parameters
    ----------
    role : {"encoder", "decoder"}
        The component.
    decl : EncoderDecl or DecoderDecl
        The component's declaration.
    sig : Signature
        Its signature.

    Raises
    ------
    CompileError
        At the declaration, with `Signature.neural_refusal`'s reason, when a
        constructor of the signature takes a constant.
    """
    refusal = sig.neural_refusal(role)
    if refusal is not None:
        raise CompileError(f"{role} {decl.name!r}: {refusal}", decl.line, decl.col)


def _decoder_support_limit(decl: DecoderDecl) -> int | None:
    """Read the optional, positive complete-support limit from the source."""
    limit = get_option_int(
        decl.options, "max_candidates", line=decl.line, col=decl.col, default=None
    )
    if limit is not None and limit < 1:
        raise CompileError(
            f"decoder {decl.name!r}: max_candidates must be positive",
            decl.line,
            decl.col,
        )
    return limit


_ENCODER_FACTORY_REGISTRY: dict[str, str] = {
    # Encoder factory name (as users write it in ``using
    # <factory>``) → import path ``module:attribute`` resolved at
    # compile time. Keeping the dispatch table out of the
    # ``quivers.structural.shapes`` namespace lets the DSL key on
    # short identifiers (``rnn_encoder``) without leaking the
    # factory module's full import path into source.
    "rnn_encoder": "quivers.structural.shapes.seq:rnn_encoder",
    "transformer_encoder": "quivers.structural.shapes.seq:transformer_encoder",
    "bow_encoder": "quivers.structural.shapes.seq:bow_encoder",
    "tree_lstm_encoder": "quivers.structural.shapes.tree:tree_lstm_encoder",
    "gnn_encoder": "quivers.structural.shapes.graph:gnn_encoder",
}


def _decode_loss_attachment(
    decl: "LossDecl",
) -> tuple[str, str | None, str | None]:
    """Decode the ``on=...`` option of a loss declaration into the
    triple ``(attachment_kind, target, rule_deduction)`` that
    `LossEntry` consumes.

    Surface forms accepted:

    * ``[global]`` or unspecified: module-level attachment.
    * ``[on=program(NAME)]`` / ``deduction(NAME)`` / ``encoder(NAME)``
      / ``decoder(NAME)``: ``attachment_kind`` is the call's
      function name; ``target`` is the call's single identifier
      argument; ``rule_deduction`` is None.
    * ``[on=rule(RULE, DEDUCTION)]``: rule attachment; ``target`` is
      the rule name, ``rule_deduction`` is the enclosing deduction.
    * ``[on=chart(DEDUCTION)]``: chart attachment; ``target`` is the
      deduction name.

    Parameters
    ----------
    decl : LossDecl
        The loss declaration.

    Returns
    -------
    tuple[str, str | None, str | None]
        The attachment kind, its target, and the rule's deduction.

    Raises
    ------
    CompileError
        If the attachment is malformed or of an unknown kind.
    """
    call = get_option_call(
        decl.options,
        "on",
        line=decl.line,
        col=decl.col,
    )
    if call is None:
        return ("global", None, None)
    on_entry = find_option(decl.options, "on")
    ln = on_entry.line if on_entry is not None and on_entry.line else decl.line
    cl = on_entry.col if on_entry is not None and on_entry.line else decl.col
    name = call.func
    if name in ("program", "deduction", "encoder", "decoder"):
        if len(call.args) != 1 or not isinstance(call.args[0], OptionName):
            raise CompileError(
                f"loss {decl.name!r}: ``on={name}(...)`` takes a "
                "single identifier argument",
                ln,
                cl,
            )
        return (name, call.args[0].value, None)
    if name == "rule":
        if len(call.args) != 2 or not all(
            isinstance(arg, OptionName) for arg in call.args
        ):
            raise CompileError(
                f"loss {decl.name!r}: ``on=rule(RULE, DEDUCTION)`` takes the "
                "rule's name and its deduction's name",
                ln,
                cl,
            )
        rule_arg, deduction_arg = call.args
        assert isinstance(rule_arg, OptionName)
        assert isinstance(deduction_arg, OptionName)
        return ("rule", rule_arg.value, deduction_arg.value)
    if name == "chart":
        if len(call.args) != 1 or not isinstance(call.args[0], OptionName):
            raise CompileError(
                f"loss {decl.name!r}: ``on=chart(DEDUCTION)`` takes the "
                "deduction's name",
                ln,
                cl,
            )
        return ("chart", call.args[0].value, None)
    raise CompileError(
        f"loss {decl.name!r}: unknown attachment kind {name!r} in ``on=...``",
        ln,
        cl,
    )


def _build_encoder_from_factory(decl: "EncoderDecl", sig) -> "Encoder":
    """Invoke a registered encoder factory by name.

    Reads ``options["factory"]`` to pick a builder from
    `_ENCODER_FACTORY_REGISTRY`, then passes every other
    option entry as a keyword argument decoded through the
    `OptionValue` tagged union (identifier -> ``str``,
    number -> ``int`` / ``float`` per the option's natural value,
    string literal -> ``str``).

    Raises `CompileError` for unknown factory names or for
    builder kwargs the factory doesn't accept.
    """
    factory_name = get_option_name(
        decl.options,
        "factory",
        line=decl.line,
        col=decl.col,
    )
    if factory_name is None:
        raise CompileError(
            f"encoder {decl.name!r}: missing required option ``factory=<name>``",
            decl.line,
            decl.col,
        )
    if factory_name not in _ENCODER_FACTORY_REGISTRY:
        raise CompileError(
            f"encoder {decl.name!r}: unknown factory {factory_name!r}; "
            f"available: {', '.join(sorted(_ENCODER_FACTORY_REGISTRY))}",
            decl.line,
            decl.col,
        )
    import_path = _ENCODER_FACTORY_REGISTRY[factory_name]
    module_name, _, attr = import_path.partition(":")
    module = importlib.import_module(module_name)
    factory = getattr(module, attr)

    signature_obj = inspect.signature(factory)
    kwargs: dict = {}
    if "sig" in signature_obj.parameters:
        kwargs["sig"] = sig
    for entry in decl.options:
        if entry.key == "factory":
            continue
        key = entry.key
        entry_line = entry.line if entry.line else decl.line
        entry_col = entry.col if entry.line else decl.col
        if key not in signature_obj.parameters:
            raise CompileError(
                f"encoder {decl.name!r}: factory {factory_name!r} does not "
                f"accept option {key!r}; signature is "
                f"{', '.join(sorted(signature_obj.parameters))}",
                entry_line,
                entry_col,
            )
        value = entry.value
        if isinstance(value, OptionName):
            kwargs[key] = value.value
        elif isinstance(value, OptionNumber):
            raw = value.value
            kwargs[key] = int(raw) if raw.is_integer() else raw
        elif isinstance(value, OptionString):
            kwargs[key] = value.value
        else:
            raise CompileError(
                f"encoder {decl.name!r}: factory option {key!r} has "
                f"unsupported value shape {type(value).__name__}",
                entry_line,
                entry_col,
            )
    return factory(**kwargs)


def syntax_refusal(error: CompileError, file_path: str) -> QiecDiagnosticError:
    """The diagnostic of a syntax that does not build.

    Every reader of a syntax before its elaboration reports the refusal of
    `_signature_from_declaration` by this, as the elaboration does.

    Parameters
    ----------
    error : CompileError
        The refusal.
    file_path : str
        The path the diagnostic records.

    Returns
    -------
    QiecDiagnosticError
        The diagnostic, with the refusal's message, code and place.
    """
    return QiecDiagnosticError(
        error.message,
        code=error.code,
        file=file_path,
        line=error.line,
        column=error.col,
    )


def _signature_from_declaration(decl: SyntaxDecl) -> Signature:
    """Build the shared structural signature from an authored declaration.

    Parameters
    ----------
    decl
        The source declaration with its sort and constructor options.

    Returns
    -------
    Signature
        The checked structural signature in declaration order.

    Raises
    ------
    CompileError
        If a declaration duplicates a name or references an unknown sort.
    ValueError
        If the declaration extends another syntax and is not composed
        (`quivers.dsl.syntax_extension.compose_syntaxes`).
    """
    if decl.extends and not decl.bases:
        raise ValueError(
            f"syntax {decl.name!r} extends {', '.join(decl.extends)} and holds none "
            "of their declarations; `compose_syntaxes` adds them"
        )
    # Sort table.
    sorts: dict[str, Sort] = {}
    for s in (sort for part in decl.parts for sort in part.sorts):
        if s.name in sorts:
            raise CompileError(
                f"syntax {decl.name!r}: duplicate sort {s.name!r}",
                s.line,
                s.col,
                code="qiec-duplicate",
            )
        check_option_keys(
            s.options,
            _SORT_OPTION_KEYS,
            owner=f"syntax {decl.name!r}: sort {s.name!r}",
            line=s.line,
            col=s.col,
        )
        s_dim = get_option_int(
            s.options,
            "dim",
            line=s.line,
            col=s.col,
            default=None,
        )
        s_written = _decode_type_option(
            decl.name, s.name, s.kind, s.options, s.line, s.col
        )
        s_type: DataValueType | None = None
        s_constant: str | None = None
        for admitted in DATA_VALUE_TYPES:
            if s_written == admitted:
                s_type = admitted
        if s_written is not None and s_type is None:
            s_constant = s_written
        s_vocab_lits = _decode_vocab_option(
            decl.name,
            s.name,
            s.options,
            s.line,
            s.col,
        )
        if s_vocab_lits and s.kind != "data":
            raise CompileError(
                f"syntax {decl.name!r}: vocab clause is only valid "
                f"on `data` sorts; sort {s.name!r} has kind {s.kind!r}",
                s.line,
                s.col,
                code="qiec-kind",
            )
        vocab_entries: list[SortVocabEntry] = []
        seen_vals: set = set()
        for lit in s_vocab_lits:
            value = _decode_vocab_literal(decl.name, s.name, lit)
            if value in seen_vals:
                raise CompileError(
                    f"syntax {decl.name!r}: sort {s.name!r} vocabulary "
                    f"contains duplicate entry {value!r}",
                    s.line,
                    s.col,
                    code="qiec-duplicate",
                )
            seen_vals.add(value)
            vocab_entries.append(_vocab_entry(lit.kind, value, s_type))
        if s_constant is not None and vocab_entries:
            raise CompileError(
                f"syntax {decl.name!r}: sort {s.name!r} holds values of "
                f"{s_constant}; a vocabulary lists literal values of "
                f"{', '.join(DATA_VALUE_TYPES)}, and {s_constant} has none",
                *_option_at(s.options, "vocab", s.line, s.col),
                code="qiec-kind",
            )
        if s_type is not None:
            conflict = vocabulary_conflict(s_type, tuple(vocab_entries))
            if conflict is not None:
                raise CompileError(
                    f"syntax {decl.name!r}: sort {s.name!r} states type={s_type}, "
                    f"but its vocabulary entry {conflict.value!r} is no {s_type}",
                    *_option_at(s.options, "vocab", s.line, s.col),
                    code="qiec-value",
                )
        sorts[s.name] = Sort(
            name=s.name,
            kind=s.kind,
            dim=s_dim,
            vocab=tuple(vocab_entries),
            stated_type=s_type,
            constant=s_constant,
            extends=s.extends,
        )

    # Vertex / edge kinds (graph-shaped signatures).
    vertex_kinds: dict[str, VertexKind] = {}
    for v in (kind for part in decl.parts for kind in part.vertex_kinds):
        if v.name in vertex_kinds:
            raise CompileError(
                f"syntax {decl.name!r}: duplicate vertex_kind {v.name!r}",
                v.line,
                v.col,
                code="qiec-duplicate",
            )
        v_dim = get_option_int(
            v.options,
            "dim",
            line=v.line,
            col=v.col,
            default=None,
        )
        vertex_kinds[v.name] = VertexKind(name=v.name, kind=v.kind, dim=v_dim)
    edge_kinds: dict[str, EdgeKind] = {}
    for e in (kind for part in decl.parts for kind in part.edge_kinds):
        if e.name in edge_kinds:
            raise CompileError(
                f"syntax {decl.name!r}: duplicate edge_kind {e.name!r}",
                e.line,
                e.col,
                code="qiec-duplicate",
            )
        if e.src not in vertex_kinds:
            raise CompileError(
                f"syntax {decl.name!r}: edge_kind {e.name!r} has "
                f"unknown source vertex_kind {e.src!r}",
                e.line,
                e.col,
                code="qiec-unbound",
            )
        if e.tgt not in vertex_kinds:
            raise CompileError(
                f"syntax {decl.name!r}: edge_kind {e.name!r} has "
                f"unknown target vertex_kind {e.tgt!r}",
                e.line,
                e.col,
                code="qiec-unbound",
            )
        edge_kinds[e.name] = EdgeKind(
            name=e.name,
            src=e.src,
            tgt=e.tgt,
            directed=e.directed,
        )

    # Constructors. An argument names a sort of the signature's `sorts`
    # block or a type: another syntax's sort, a family, or a built-in type,
    # which is a constant of the signature (`Sort.constant`), registered
    # under its written name as a data sort. The declaring module resolves
    # the type and refuses a name that is neither. A codomain is always a
    # sort of the block. A bound variable's sort is an object or index sort
    # of the block, and an annotation names an earlier unbound argument by
    # its label.
    _RESERVED_OP_NAMES = {"BoundVar", "Data"}
    constructors: dict[str, Constructor] = {}
    block = frozenset(sorts)
    for c in (item for part in decl.parts for item in part.constructors):
        if c.name in _RESERVED_OP_NAMES:
            raise CompileError(
                f"syntax {decl.name!r}: constructor name {c.name!r} "
                f"is reserved by the framework",
                c.line,
                c.col,
                code="qiec-duplicate",
            )
        if c.name in constructors:
            raise CompileError(
                f"syntax {decl.name!r}: duplicate constructor {c.name!r}",
                c.line,
                c.col,
                code="qiec-duplicate",
            )
        for s in c.domain:
            if s not in sorts:
                # a written type is the data sort of that type, named as written
                scalar: DataValueType | None = None
                for admitted in DATA_VALUE_TYPES:
                    if s == admitted:
                        scalar = admitted
                sorts[s] = Sort(
                    name=s,
                    kind="data",
                    stated_type=scalar,
                    constant=None if scalar is not None else s,
                )
        if c.codomain not in block:
            raise CompileError(
                f"syntax {decl.name!r}: constructor {c.name!r} has "
                f"unknown codomain sort {c.codomain!r}",
                c.line,
                c.col,
                code="qiec-unbound",
            )
        labels: dict[str, int] = {}
        for position, argument in enumerate(c.arguments):
            if argument.label is None:
                continue
            if argument.label in labels:
                raise CompileError(
                    f"syntax {decl.name!r}: constructor {c.name!r} labels "
                    f"two arguments {argument.label!r}",
                    c.line,
                    c.col,
                    code="qiec-duplicate",
                )
            labels[argument.label] = position
        scopes: list[tuple[BoundVariable, ...]] = []
        for position, argument in enumerate(c.arguments):
            scope: list[BoundVariable] = []
            for variable in argument.binds:
                declared = sorts.get(variable.sort)
                if variable.sort not in block or declared is None:
                    raise CompileError(
                        f"syntax {decl.name!r}: constructor {c.name!r} binds "
                        f"{variable.name!r} of {variable.sort!r}, which is no "
                        "sort of its `sorts` block; a binder binds a variable "
                        "of an object or index sort of its own syntax, and the "
                        "variables of another syntax's sort are that syntax's "
                        "to bind",
                        c.line,
                        c.col,
                        code="qiec-unbound",
                    )
                if declared.kind == "data":
                    raise CompileError(
                        f"syntax {decl.name!r}: constructor {c.name!r} binds "
                        f"{variable.name!r} of data sort {variable.sort!r}; a "
                        "bound variable has an object or index sort",
                        c.line,
                        c.col,
                        code="qiec-kind",
                    )
                annotation: int | None = None
                if variable.annotation is not None:
                    annotation = labels.get(variable.annotation)
                    if annotation is None or annotation >= position:
                        raise CompileError(
                            f"syntax {decl.name!r}: constructor {c.name!r} "
                            f"annotates {variable.name!r} by "
                            f"{variable.annotation!r}, which does not label an "
                            "earlier argument; write the annotation as "
                            f"`({variable.annotation} : Sort)` before it",
                            c.line,
                            c.col,
                            code="qiec-unbound",
                        )
                    if c.arguments[annotation].binds:
                        raise CompileError(
                            f"syntax {decl.name!r}: constructor {c.name!r} "
                            f"annotates {variable.name!r} by an argument that "
                            "binds variables",
                            c.line,
                            c.col,
                            code="qiec-kind",
                        )
                scope.append(
                    BoundVariable(
                        name=variable.name,
                        sort=variable.sort,
                        annotation=annotation,
                    )
                )
            if len({v.name for v in scope}) != len(scope):
                raise CompileError(
                    f"syntax {decl.name!r}: constructor {c.name!r} binds one "
                    f"name twice at argument {position + 1}",
                    c.line,
                    c.col,
                    code="qiec-duplicate",
                )
            scopes.append(tuple(scope))
        constructors[c.name] = Constructor(
            name=c.name,
            domain=c.domain,
            codomain=c.codomain,
            scopes=tuple(scopes) if any(scopes) else (),
            labels=(
                tuple(argument.label or "" for argument in c.arguments)
                if labels
                else ()
            ),
            copies=c.copies or "",
        )

    sig = Signature(
        name=decl.name,
        params=decl.params,
        sorts_t=tuple(sorts.values()),
        constructors_t=tuple(constructors.values()),
        vertex_kinds_t=tuple(vertex_kinds.values()),
        edge_kinds_t=tuple(edge_kinds.values()),
        inherited=tuple(
            InheritedSort(sort=sort.name, owner=base.name)
            for base in decl.bases
            for sort in base.sorts
        ),
    )
    return sig


class _StructuralMixin:
    """Mixin: structural artifact compilation methods.

    The compiler base supplies every environment slot below; the
    annotations let the type checker verify each access from a
    mixin method.
    """

    _morphisms: dict
    _signatures: dict
    _encoders: dict
    _decoders: dict
    _deductions: dict
    _loss_registry: "LossRegistry"

    def _compile_let_expr(self, body, globals_: dict) -> Callable:
        """Provided by `_ProgramsMixin`."""
        raise NotImplementedError

    def _compile_signature(self, decl: SyntaxDecl) -> None:
        """Register a ``syntax`` declaration.

        Builds a runtime [`quivers.structural.Signature`][quivers.structural.Signature] from
        the AST node, stashes it on ``self._signatures`` keyed by
        name. Performs sort coverage, codomain validity, and
        binding-arity checks.
        """
        if not hasattr(self, "_signatures"):
            self._signatures: dict[str, Signature] = {}

        if decl.name in self._signatures:
            raise CompileError(
                f"syntax {decl.name!r} already declared",
                decl.line,
                decl.col,
            )

        signature = _signature_from_declaration(decl)
        self._signatures[decl.name] = signature
        if not hasattr(self, "_theories"):
            self._theories: dict[str, SignatureTheory] = {}
        theory = compile_theory(decl, signature)
        if theory is not None:
            self._theories[decl.name] = theory

    def _compile_judgment(self, decl: JudgmentDecl) -> None:
        """Collect a judgment declaration; judgments compile together.

        Parameters
        ----------
        decl : JudgmentDecl
            The judgment.
        """
        if not hasattr(self, "_judgment_decls"):
            self._judgment_decls: list[JudgmentDecl] = []
        self._judgment_decls.append(decl)

    def _finish_object_languages(self, statements: tuple[object, ...]) -> None:
        """Build the judgments, bind them to theories, and check lexicons.

        Parameters
        ----------
        statements : tuple
            The module's statements, for the deductions a judgment checks.

        Raises
        ------
        CompileError
            If a judgment is ill-formed or ill-moded, a theory's typing
            judgment is missing, or a checked lexical entry has no typing.
        """
        self._judgments: dict[str, JudgmentSystem] = check_object_languages(
            getattr(self, "_judgment_decls", []),
            statements,
            getattr(self, "_signatures", {}),
            getattr(self, "_theories", {}),
        )

    def _resolve_dim(
        self,
        sig: "Signature",
        sort: str,
        overrides: dict[str, int],
        diag_owner: str,
    ) -> int:
        """Resolve a sort's embedding dimension.

        Priority: the per-encoder / per-decoder dim override
        from the DSL block (``dim Term = 64``), then the
        signature's sort declaration. Raises if neither supplies a
        dim — the user must specify one somewhere.
        """
        if sort in overrides:
            return overrides[sort]
        d = sig.sort_dim(sort)
        if d is not None:
            return d
        raise CompileError(
            f"{diag_owner}: sort {sort!r} has no dim; declare it in the "
            f"signature's sorts block, as in `{sort} : object [dim=64]`, "
            f"or set it in the encoder or decoder block, as in "
            f"`dim {sort} = 64`"
        )

    def _compile_encoder(self, decl: EncoderDecl) -> None:
        """Compile a encoder block into a runtime Encoder module."""
        if not hasattr(self, "_encoders"):
            self._encoders: dict[str, Encoder] = {}
        if not hasattr(self, "_signatures"):
            self._signatures = {}

        if decl.signature not in self._signatures:
            raise CompileError(
                f"encoder {decl.name!r}: unknown syntax {decl.signature!r}",
                decl.line,
                decl.col,
            )
        sig = self._signatures[decl.signature]
        _refuse_constants("encoder", decl, sig)

        if has_option(decl.options, "factory"):
            # Factory-backed form: every non-``factory`` entry is a
            # factory keyword argument checked against the factory's
            # Python signature inside the builder, so no closed-set
            # key check applies here.
            encoder = _build_encoder_from_factory(decl, sig)
            self._encoders[decl.name] = encoder
            return
        check_option_keys(
            decl.options,
            _ENCODER_OPTION_KEYS,
            owner=f"encoder {decl.name!r}",
            line=decl.line,
            col=decl.col,
        )

        # Per-sort dim resolution.
        overrides: dict[str, int] = {sd.sort: sd.dim for sd in decl.dims}
        sort_dims: dict[str, int] = {}
        _diag = f"encoder {decl.name!r}"
        for s_name, s in sig.sorts.items():
            sort_dims[s_name] = self._resolve_dim(
                sig,
                s_name,
                overrides,
                _diag,
            )
        for v_name in sig.vertex_kinds:
            sort_dims[v_name] = self._resolve_dim(
                sig,
                v_name,
                overrides,
                _diag,
            )

        # Set the compiler's per-let globals so let-expressions in
        # per-op bodies can reference other module-level morphisms,
        # signatures, encoders, deductions, etc.
        globs = self._lex_globals_for_structural()

        modules_owned: list[nn.Module] = []
        op_fns: dict[str, PerOpFn] = {}

        for rule in decl.op_rules:
            op = rule.op
            if op in sig.constructors:
                # The per-op function receives one child per argument,
                # in argument order, whether or not it binds variables.
                domain = sig.constructors[op].domain
            else:
                raise CompileError(
                    f"encoder {decl.name!r}: op {op!r} is not in syntax {sig.name!r}",
                    rule.line,
                    rule.col,
                )
            args = rule.args

            if rule.args and len(rule.args) != len(domain):
                raise CompileError(
                    f"encoder {decl.name!r}: op {op!r} expects "
                    f"{len(domain)} arguments, got {len(rule.args)}",
                    rule.line,
                    rule.col,
                )

            body_fn = self._compile_let_expr(rule.body, globals_=globs)

            def make_call(
                body_fn=body_fn,
                args_=args,
                mode=rule.mode,
                state_var=rule.state_var,
                prefix_var=rule.prefix_var,
            ):
                if mode == "recurrent":
                    # The body sees the named children plus an
                    # alias `state_var` for the recursive child's
                    # already-computed embedding.
                    def call(*children):
                        env = {name: child for name, child in zip(args_, children)}
                        if state_var is not None:
                            # Convention: the recursive child is the
                            # last positional in the surface form
                            # `Cons(head, tail) recurrent state |-> ...`.
                            env[state_var] = children[-1]
                        return body_fn(env)

                    return call
                if mode == "attention":
                    # Children are the non-recursive args followed by
                    # (prefix_list, current_step_state) supplied by
                    # `_compress_attention_chain`.
                    def call(*children_with_extras):
                        non_rec = list(children_with_extras[:-2])
                        prefix_list = children_with_extras[-2]
                        state_arg = children_with_extras[-1]
                        # `args_` names the non-recursive children
                        # plus the recursive arg (as declared in the
                        # source). The recursive arg name is the
                        # last in `args_`; it sees the running step
                        # state, mirroring `recurrent`.
                        env = {name: child for name, child in zip(args_[:-1], non_rec)}
                        if args_:
                            env[args_[-1]] = state_arg
                        if prefix_var is not None:
                            env[prefix_var] = prefix_list
                        return body_fn(env)

                    return call

                def call(*children):
                    env = {name: child for name, child in zip(args_, children)}
                    return body_fn(env)

                return call

            op_fns[op] = PerOpFn(
                op=op,
                mode=rule.mode,
                args=args,
                fn=make_call(),
                state_var=rule.state_var,
                prefix_var=rule.prefix_var,
            )

        # Scaffold defaults for any constructor not given a rule by the
        # user. We compute the per-argument dim sequence in the exact
        # order the framework passes children to the per-op function.
        for op_name in list(sig.constructors):
            if op_name in op_fns:
                continue
            c = sig.constructors[op_name]
            arg_dims = tuple(sort_dims[s] for s in c.domain)
            out_dim = sort_dims[c.codomain]
            mod, call = make_default_op_fn(op_name, arg_dims, out_dim)
            modules_owned.append(mod)
            op_fns[op_name] = PerOpFn(
                op=op_name,
                mode="plain",
                args=(),
                fn=call,
            )

        # var_init functions for bound variables. We allocate one per
        # (variable_sort, annotation_sort) pair that actually appears
        # in the signature's binding arguments, plus one per
        # unannotated variable sort. Each is a learned 2-layer MLP
        # from the annotation's dim (or zero, for unannotated) to the
        # variable sort's dim.
        var_init_fns: dict = {}
        seen_keys: set = set()
        bound_specs = [
            (
                variable,
                c.domain[variable.annotation]
                if variable.annotation is not None
                else None,
            )
            for c in sig.constructors.values()
            for scope in c.scopes
            for variable in scope
        ]
        for spec, annot_sort in bound_specs:
            key: tuple[str, str] | str
            if annot_sort is not None:
                key = (spec.sort, annot_sort)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                in_dim = sort_dims[annot_sort]
                out_dim = sort_dims[spec.sort]
                mod, call = make_default_var_init(in_dim, out_dim)
                modules_owned.append(mod)
                var_init_fns[key] = call
            else:
                key = spec.sort
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                out_dim = sort_dims[spec.sort]
                init_param = nn.Parameter(torch.randn(out_dim) * 0.1)
                holder = nn.Module()
                holder.register_parameter(
                    f"unannot_var_{spec.sort}",
                    init_param,
                )
                modules_owned.append(holder)

                def make_unannot(p=init_param):
                    def call(_annot=None):
                        return p

                    return call

                var_init_fns[key] = make_unannot()

        # User-supplied per-(var_sort, annot_sort) var_init bodies.
        # Each `var_init <V> from <A> as ty |-> body` declaration
        # overrides the scaffolded default for that exact pair; an
        # omitted `from <A>` clause refers to the unannotated case.
        for vi in decl.var_inits:
            body_fn = self._compile_let_expr(vi.body, globals_=globs)
            if vi.annot_sort is None:
                key: tuple[str, str] | str = vi.var_sort

                def make_call(body_fn=body_fn):
                    def call(_annot=None):
                        return body_fn({})

                    return call

                var_init_fns[key] = make_call()
            else:
                if vi.ty is None:
                    raise CompileError(
                        f"encoder {decl.name!r}: var_init for "
                        f"{vi.var_sort!r} from {vi.annot_sort!r} requires "
                        f"an `as <name>` clause to bind the annotation "
                        f"embedding in the body",
                        vi.line,
                        vi.col,
                    )
                key = (vi.var_sort, vi.annot_sort)

                def make_call(body_fn=body_fn, arg=vi.ty):
                    def call(ty):
                        return body_fn({arg: ty})

                    return call

                var_init_fns[key] = make_call()

        # Data embedders: one learnable table per data sort, keyed by
        # the registered vocabulary (built as encountered).
        data_embedders = self._build_data_embedders(sig, sort_dims, modules_owned)

        # Graph specialization.
        iterations = decl.iterations or 0
        init_fns: dict[str, "Callable"] = {}
        message_fns: dict[str, "Callable"] = {}
        update_fns: dict[str, "Callable"] = {}
        readout = None
        for ir in decl.init_rules:
            ib = self._compile_let_expr(ir.body, globals_=globs)

            def init_call(payload, body_fn=ib, arg=ir.arg):
                return body_fn({arg: payload})

            init_fns[ir.kind] = init_call
        for mr in decl.message_rules:
            mb = self._compile_let_expr(mr.body, globals_=globs)

            def msg_call(s, t, body_fn=mb, sv=mr.src, tv=mr.tgt):
                return body_fn({sv: s, tv: t})

            message_fns[mr.edge_kind] = msg_call
        for ur in decl.update_rules:
            ub = self._compile_let_expr(ur.body, globals_=globs)

            def upd_call(slf, msgs, body_fn=ub, sv=ur.self_var, mv=ur.msgs_var):
                return body_fn({sv: slf, mv: msgs})

            update_fns[ur.vertex_kind] = upd_call
        if decl.readout is not None:
            rb = self._compile_let_expr(decl.readout, globals_=globs)

            def readout_call(embeds, body_fn=rb):
                return body_fn({"embeds": embeds})

            readout = readout_call

        comp = Encoder(
            name=decl.name,
            signature=sig,
            sort_dims=sort_dims,
            op_fns=op_fns,
            var_init_fns=var_init_fns,
            data_embedders=data_embedders,
            modules_owned=modules_owned,
            iterations=iterations,
            init_fns=init_fns,
            message_fns=message_fns,
            update_fns=update_fns,
            readout=readout,
        )
        if decl.name in self._morphisms:
            raise CompileError(
                f"encoder {decl.name!r} name conflicts with existing morphism",
                decl.line,
                decl.col,
            )
        self._encoders[decl.name] = comp
        self._morphisms[decl.name] = comp

    def _compile_decoder(self, decl: DecoderDecl) -> None:
        """Compile a decoder block into a runtime Decoder module.

        Scaffolds, for each missing component, a properly-shaped
        learnable neural network — never a heuristic. The user's
        body overrides take precedence in every slot.
        """
        if not hasattr(self, "_decoders"):
            self._decoders: dict[str, Decoder] = {}
        if not hasattr(self, "_signatures"):
            self._signatures = {}

        if decl.signature not in self._signatures:
            raise CompileError(
                f"decoder {decl.name!r}: unknown syntax {decl.signature!r}",
                decl.line,
                decl.col,
            )
        sig: Signature = self._signatures[decl.signature]
        _refuse_constants("decoder", decl, sig)
        check_option_keys(
            decl.options,
            _DECODER_OPTION_KEYS,
            owner=f"decoder {decl.name!r}",
            line=decl.line,
            col=decl.col,
        )
        support_limit = _decoder_support_limit(decl)

        overrides: dict[str, int] = {sd.sort: sd.dim for sd in decl.dims}
        sort_dims: dict[str, int] = {}
        _diag = f"decoder {decl.name!r}"
        for s_name in sig.sorts:
            sort_dims[s_name] = self._resolve_dim(
                sig,
                s_name,
                overrides,
                _diag,
            )

        globs = self._lex_globals_for_structural()
        modules_owned: list[nn.Module] = []

        # ---- structure heads, per sort ----
        # Each object sort needs one structure head emitting logits
        # over its candidate set (constructors + BoundVar). We size
        # each head to the candidate set size.
        structure_fns: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {}
        for s_name, s in sig.sorts.items():
            if s.kind != "object":
                continue
            cands = []
            for c_name, c in sig.constructors.items():
                if c.codomain == s_name:
                    cands.append(c_name)
            # Reserve one extra slot for BoundVar; the runtime
            # always restricts to actually-available candidates.
            n_logits = max(len(cands) + 1, 2)
            head = nn.Linear(sort_dims[s_name], n_logits)
            modules_owned.append(head)

            def _make_struct(head=head):
                def call(v: torch.Tensor) -> torch.Tensor:
                    return head(v.reshape(-1))

                return call

            structure_fns[s_name] = _make_struct()

        # User-supplied structure override.
        if decl.structure is not None and decl.structure_arg is not None:
            sb = self._compile_let_expr(decl.structure, globals_=globs)

            def _struct_override(
                v: torch.Tensor, body_fn=sb, arg=decl.structure_arg
            ) -> torch.Tensor:
                return body_fn({arg: v})

            structure_fns["*"] = _struct_override

        # ---- primitive heads, per data sort ----
        # Each data sort needs a head over its (possibly empty)
        # closed vocabulary. The runtime raises if the vocab is
        # unpopulated; here we only allocate when the vocab is set
        # via the compiler's data_vocab attribute (declared
        # separately if and when needed).
        primitive_fns: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {}
        for s_name, s in sig.sorts.items():
            if s.kind != "data":
                continue
            vocab = self._data_vocab_for(sig).get(s_name, [])
            head = nn.Linear(sort_dims[s_name], max(len(vocab), 1))
            modules_owned.append(head)

            def _make_prim(head=head):
                def call(v: torch.Tensor) -> torch.Tensor:
                    return head(v.reshape(-1))

                return call

            primitive_fns[s_name] = _make_prim()

        if decl.primitive is not None and decl.primitive_arg is not None:
            pb = self._compile_let_expr(decl.primitive, globals_=globs)

            def _prim_override(
                v: torch.Tensor, body_fn=pb, arg=decl.primitive_arg
            ) -> torch.Tensor:
                return body_fn({arg: v})

            primitive_fns["*"] = _prim_override

        # ---- factor functions: per object sort, per arity ----
        # Every arity that occurs in the signature gets a learned
        # linear projection `dim -> n*dim` reshaped to a tuple of
        # n sub-vectors. This is the formally correct child split.
        factor_fns: dict[
            str, dict[int, Callable[[torch.Tensor], tuple[torch.Tensor, ...]]]
        ] = {}
        arities_by_sort: dict[str, set[int]] = {}
        for c in sig.constructors.values():
            if c.arity > 0:
                arities_by_sort.setdefault(c.codomain, set()).add(c.arity)

        for sort, arities in arities_by_sort.items():
            d = sort_dims[sort]
            per_arity: dict[
                int, Callable[[torch.Tensor], tuple[torch.Tensor, ...]]
            ] = {}
            for n in arities:
                lin = nn.Linear(d, d * n)
                modules_owned.append(lin)

                def _make_factor(lin=lin, n=n, d=d):
                    def call(v: torch.Tensor) -> tuple[torch.Tensor, ...]:
                        out = lin(v.reshape(-1))
                        return tuple(out[i * d : (i + 1) * d] for i in range(n))

                    return call

                per_arity[n] = _make_factor()
            factor_fns[sort] = per_arity

        if decl.factor is not None and decl.factor_arg is not None:
            fb = self._compile_let_expr(decl.factor, globals_=globs)

            # The user-supplied factor body is evaluated with the
            # parent vector bound to `decl.factor_arg` and the arity
            # bound to ``n``. It must return a list / tuple of
            # exactly ``n`` sub-vectors. We close over each arity at
            # install time so the runtime sees a per-(sort, n)
            # function with the canonical (vec) -> tuple shape.
            def _make_factor_at_arity(n: int):
                def call(v: torch.Tensor) -> tuple[torch.Tensor, ...]:
                    result = fb({decl.factor_arg: v, "n": n})
                    if not isinstance(result, (list, tuple)):
                        raise RuntimeError(
                            f"decoder {decl.name!r}: factor body must return "
                            f"a list or tuple of sub-vectors, got "
                            f"{type(result).__name__}"
                        )
                    if len(result) != n:
                        raise RuntimeError(
                            f"decoder {decl.name!r}: factor body at arity "
                            f"{n} returned {len(result)} sub-vectors"
                        )
                    return tuple(result)

                return call

            for sort, per_arity in factor_fns.items():
                for n in list(per_arity):
                    per_arity[n] = _make_factor_at_arity(n)

        # ---- binder_select: scores in-scope variables ----
        # A small bilinear scorer between the parent vector and each
        # in-scope variable's embedding. Required by the runtime
        # whenever a BoundVar choice may fire OR an index-sorted
        # child position is decoded.
        principal_dim = next(iter(sort_dims.values()))
        bs_query = nn.Linear(principal_dim, principal_dim)
        bs_key = nn.Linear(principal_dim, principal_dim)
        modules_owned.extend([bs_query, bs_key])

        def _binder_select_default(
            v: torch.Tensor,
            embeds: list[torch.Tensor],
            q=bs_query,
            k=bs_key,
        ) -> torch.Tensor:
            qv = q(v.reshape(-1))
            keys = torch.stack([k(e.reshape(-1)) for e in embeds], dim=0)
            return keys @ qv

        binder_select_fn: Callable[[torch.Tensor, list[torch.Tensor]], torch.Tensor]
        if decl.binder_select is not None and decl.binder_select_arg is not None:
            bb = self._compile_let_expr(decl.binder_select, globals_=globs)

            def _bs_override(
                v: torch.Tensor,
                embeds: list[torch.Tensor],
                body_fn=bb,
                arg=decl.binder_select_arg,
            ) -> torch.Tensor:
                return body_fn({arg: v, "embeds": embeds})

            binder_select_fn = _bs_override
        else:
            binder_select_fn = _binder_select_default

        dec = Decoder(
            name=decl.name,
            signature=sig,
            sort_dims=sort_dims,
            depth=get_option_int(
                decl.options,
                "depth",
                line=decl.line,
                col=decl.col,
                default=8,
            ),
            structure_fns=structure_fns,
            primitive_fns=primitive_fns,
            factor_fns=factor_fns,
            binder_select_fn=binder_select_fn,
            data_vocab=self._data_vocab_for(sig),
            modules_owned=modules_owned,
        )
        if support_limit is not None:
            try:
                dec.bound_support(support_limit)
            except (TypeError, ValueError, RuntimeError, dx.ValidationError) as error:
                raise CompileError(
                    f"decoder {decl.name!r} cannot prepare complete support: {error}",
                    decl.line,
                    decl.col,
                ) from error
        if decl.name in self._morphisms:
            raise CompileError(
                f"decoder {decl.name!r} name conflicts with existing morphism",
                decl.line,
                decl.col,
            )
        self._decoders[decl.name] = dec
        self._morphisms[decl.name] = dec

    def _compile_loss(self, decl: LossDecl) -> None:
        """Compile a loss declaration into a registry entry.

        Reads ``weight=<expr>`` and the ``on=<attachment>`` options
        out of the unified option block. ``on`` is a call-shaped
        `OptionValue`: ``program(NAME)`` / ``deduction(NAME)``
        / ``encoder(NAME)`` / ``decoder(NAME)`` /
        ``rule(RULE, DEDUCTION)`` / ``chart(DEDUCTION)``. A
        bare ``[global]`` flag selects a module-level attachment.
        """
        if not hasattr(self, "_loss_registry"):
            self._loss_registry = LossRegistry()

        check_option_keys(
            decl.options,
            _LOSS_OPTION_KEYS,
            owner=f"loss {decl.name!r}",
            line=decl.line,
            col=decl.col,
        )
        globs = self._lex_globals_for_structural()
        body_fn = self._compile_let_expr(decl.body, globals_=globs)
        weight_value = get_option_value(decl.options, "weight")
        weight_fn: Callable[[dict[str, object]], object] | None = None
        if weight_value is not None:
            if not isinstance(weight_value, OptionNumber):
                weight_entry = find_option(decl.options, "weight")
                ln = (
                    weight_entry.line
                    if weight_entry is not None and weight_entry.line
                    else decl.line
                )
                cl = (
                    weight_entry.col
                    if weight_entry is not None and weight_entry.line
                    else decl.col
                )
                raise CompileError(
                    f"loss {decl.name!r}: ``weight`` must be a numeric "
                    f"literal, got {type(weight_value).__name__}",
                    ln,
                    cl,
                )
            _w = float(weight_value.value)

            def weight_fn(_env: dict[str, object], _w: float = _w) -> float:
                return _w

        attachment = _decode_loss_attachment(decl)
        self._loss_registry.add(
            LossEntry(
                name=decl.name,
                body=body_fn,
                weight=weight_fn,
                attachment_kind=attachment[0],
                target=attachment[1],
                rule_deduction=attachment[2],
            )
        )

    def _lex_globals_for_structural(self) -> dict:
        """Build the globals dict visible to encoder/decoder/loss
        let-expression bodies. Includes morphisms, encoders,
        decoders, deductions, signatures."""
        globs: dict = {}
        globs.update(self._morphisms)
        for attr in ("_encoders", "_decoders", "_deductions", "_signatures"):
            d = getattr(self, attr, None)
            if d:
                globs.update(d)
        return globs

    def _build_data_embedders(
        self,
        sig: "Signature",
        sort_dims: dict[str, int],
        modules_owned: list,
    ) -> dict[str, "Callable"]:
        """For each data-sort in the signature, build an open-vocab
        keyed embedding table: each distinct data leaf encountered
        at the sort gets a learnable per-key vector allocated on
        first lookup.

        Dim is sourced strictly from ``sort_dims`` — every data
        sort in the signature must have its dim resolved before this
        runs (which the compiler enforces by calling ``_resolve_dim``
        on every sort up front and raising on missing dims).
        """
        out: dict[str, Callable] = {}
        for s_name, s in sig.sorts.items():
            if s.kind != "data":
                continue
            if s_name not in sort_dims:
                raise CompileError(
                    f"encoder over {sig.name!r}: data sort {s_name!r} "
                    f"has no resolved dim"
                )
            dim = sort_dims[s_name]
            table = nn.ParameterDict()
            modules_owned.append(table)

            def make_embed(table=table, dim=dim):
                def call(key):
                    skey = str(key).replace(".", "_")
                    if skey not in table:
                        p = nn.Parameter(torch.randn(dim) * 0.1)
                        table[skey] = p
                    return table[skey]

                return call

            out[s_name] = make_embed()
        return out

    def _data_vocab_for(self, sig: "Signature") -> dict[str, list]:
        """Return the per-data-sort closed vocabulary for use by the
        decoder's primitive heads.

        Vocabularies are declared inline in the signature's
        ``sorts { … }`` block via the ``vocab { … }`` clause on a
        data sort. The runtime list is the surface declaration's
        Python-decoded values in declaration order; the decoder's
        primitive head and ``log_prob`` use this order to index
        token positions.
        """
        return {
            s.name: list(s.vocab_values) for s in sig.sorts.values() if s.kind == "data"
        }


__all__ = []
