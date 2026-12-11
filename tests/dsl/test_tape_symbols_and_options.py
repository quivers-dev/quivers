"""Words as lists of symbol names, and optional transcriptions as words.

A module that imports `std.data` gets, for each tape ``k`` of a relation,
``R.tapek_symbols``, which reads a list of symbol names as the word they
spell, and ``R.symbolsk``, which renders an observed word as that list;
and, for each variable of a string graph, ``G.v.option``, which reads
``None`` as the unobserved word and ``Some(t)`` as ``G.v.word(t)``. A
module without `std.data` is refused each of them where it is called.
"""

from __future__ import annotations

from functools import cache

import pytest
import torch

from quivers.dsl import loads
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec import ExecutionFailure, QiecModule, TapeSymbols, dumps
from quivers.qiec import loads as wire_loads
from quivers.qiec.entries import invoke_entry
from quivers.qiec.evaluator import RuntimeConstructor
from quivers.qiec.types import TypeApplication
from quivers.transpile.qiec_ir import outcome_capability_diagnostics

_DECLARATIONS = """import std.data as D

object Sigma : {a, b}

object Pieces : {a, b, ab}

relation prior [algebra=markov, states=1]
    input Sigma
    initial 0 [weight=one]
    arc 0 -> 0 [labels=(0), weight=pa]
    arc 0 -> 0 [labels=(1), weight=pb]
    final 0 [weight=stop]

relation copy [algebra=markov, states=1]
    input Sigma
    output Sigma
    initial 0 [weight=one]
    arc 0 -> 0 [labels=(0, 0), weight=same]
    arc 0 -> 0 [labels=(1, 1), weight=same]
    arc 0 -> 0 [labels=(0, 1), weight=diff]
    arc 0 -> 0 [labels=(1, 0), weight=diff]
    final 0 [weight=one]

relation pieces [algebra=markov, states=1]
    input Pieces
    initial 0 [weight=one]
    arc 0 -> 0 [labels=(0), weight=pa]
    arc 0 -> 0 [labels=(1), weight=pb]
    arc 0 -> 0 [labels=(2), weight=pb]
    final 0 [weight=stop]

string_graph recording
    variable message : Sigma
    variable heard : Sigma
    factor prior(message)
    factor copy(message, heard)

string_graph chunks
    variable word : Pieces
    factor pieces(word)
"""

_WEIGHTS = "{one = 1.0, pa = 0.3, pb = 0.2, stop = 0.5, same = 0.8, diff = 0.1}"

_LIMITS = "{states = 4096, work = 100000, closure = 8}"

_ENTRIES = f"""
export define names(w : String) : D.List[String] !{{}} =
    pieces.symbols0(pieces.tape0_split(w))

export define read_names(w : String) : D.List[String] !{{}} =
    copy.symbols1(copy.tape1(w))

export define spelled(x : String, y : String) : String !{{}} =
    pieces.text0(pieces.tape0_symbols(D.Cons(x, D.Cons(y, D.Nil))))

export define round_trip(w : String) : D.List[String] !{{}} =
    pieces.symbols0(pieces.tape0_symbols(pieces.symbols0(pieces.tape0_split(w))))

export define unobserved_names() : D.List[String] !{{}} =
    pieces.symbols0(pieces.any0)

export define by_option(m : D.Option[String], h : D.Option[String]) : LogWeight !{{}} =
    let message <- recording.message.option(m)
    let heard <- recording.heard.option(h)
    recording.message.log_prob({{message = message, heard = heard}}, {_WEIGHTS}, {_LIMITS})

export define by_word(m : String, h : String) : LogWeight !{{}} =
    recording.message.log_prob({{message = recording.message.word(m), heard = recording.heard.word(h)}}, {_WEIGHTS}, {_LIMITS})

export define unheard(m : String) : LogWeight !{{}} =
    recording.message.log_prob({{message = recording.message.word(m), heard = recording.heard.any}}, {_WEIGHTS}, {_LIMITS})

export define unheard_by_option(m : String) : LogWeight !{{}} =
    let message <- recording.message.option(D.Some(m))
    let heard <- recording.heard.option(D.None)
    recording.message.log_prob({{message = message, heard = heard}}, {_WEIGHTS}, {_LIMITS})

export define option_text(t : D.Option[String]) : String !{{}} =
    let word <- recording.heard.option(t)
    recording.heard.text(word)
"""


@cache
def _module() -> QiecModule:
    module = loads(_DECLARATIONS + _ENTRIES).qiec
    assert module is not None
    return module


def _items(value: object) -> list[object]:
    """Read a `std.data` list as its elements."""
    items: list[object] = []
    while True:
        assert isinstance(value, RuntimeConstructor)
        if not value.fields:
            return items
        head, value = value.fields
        items.append(head)


def _option(module: QiecModule, text: str | None) -> RuntimeConstructor:
    """Build a `std.data` option of a string from the module's constructors."""
    constructors = {
        constructor.name: constructor
        for constructor in module.constructors
        if constructor.name in ("std.data:None", "std.data:Some")
    }
    entry = next(item for item in module.computations if item.name == "by_option")
    option_type = entry.parameters[0].type
    assert isinstance(option_type, TypeApplication)
    if text is None:
        return RuntimeConstructor(
            constructor=constructors["std.data:None"].id,
            static_arguments=option_type.arguments,
            fields=(),
            result_type=option_type,
        )
    return RuntimeConstructor(
        constructor=constructors["std.data:Some"].id,
        static_arguments=option_type.arguments,
        fields=(text,),
        result_type=option_type,
    )


def test_a_split_word_renders_as_its_symbol_names():
    value = invoke_entry(_module(), "names", ("ab a  b",)).value
    assert _items(value) == ["ab", "a", "b"]


def test_a_word_read_by_longest_match_renders_as_its_symbol_names():
    value = invoke_entry(_module(), "read_names", ("abba",)).value
    assert _items(value) == ["a", "b", "b", "a"]


def test_a_list_of_names_spells_the_word_of_those_symbols():
    # "ab" then "b" is two symbols of `Pieces`, whatever the text "abb" reads as
    assert invoke_entry(_module(), "spelled", ("ab", "b")).value == "abb"
    value = invoke_entry(_module(), "round_trip", ("b ab a",)).value
    assert _items(value) == ["b", "ab", "a"]


@pytest.mark.parametrize(
    ("name", "shown"), [("c", "'c'"), ("a b", "'a b'"), ("", "''")]
)
def test_a_name_outside_the_alphabet_is_refused_by_name(name, shown):
    with pytest.raises(
        ExecutionFailure,
        match=f"tape 0 of 'pieces' has no symbol {shown} in 'Pieces'",
    ):
        invoke_entry(_module(), "spelled", ("a", name))


def test_an_unobserved_word_has_no_symbols():
    with pytest.raises(
        ExecutionFailure, match="tape 0 of 'pieces' is unobserved and has no symbols"
    ):
        invoke_entry(_module(), "unobserved_names", ())


@pytest.mark.parametrize(("message", "heard"), [("ab", "ab"), ("ab", "ba"), ("b", "")])
def test_some_transcription_is_the_word_it_reads(message, heard):
    module = _module()
    by_option = invoke_entry(
        module, "by_option", (_option(module, message), _option(module, heard))
    ).value
    by_word = invoke_entry(module, "by_word", (message, heard)).value
    assert isinstance(by_option, torch.Tensor) and isinstance(by_word, torch.Tensor)
    assert float(by_option) == float(by_word)


def test_no_transcription_is_the_unobserved_word():
    module = _module()
    by_option = invoke_entry(
        module, "by_option", (_option(module, "ab"), _option(module, None))
    ).value
    unheard = invoke_entry(module, "unheard", ("ab",)).value
    by_word = invoke_entry(module, "by_word", ("ab", "ab")).value
    assert isinstance(by_option, torch.Tensor) and isinstance(unheard, torch.Tensor)
    assert float(by_option) == float(unheard)
    assert float(by_option) != float(by_word)
    # a literal option takes its element type from the parameter
    literal = invoke_entry(module, "unheard_by_option", ("ab",)).value
    assert isinstance(literal, torch.Tensor)
    assert float(literal) == float(unheard)


def test_an_option_renders_the_word_it_reads():
    module = _module()
    assert invoke_entry(module, "option_text", (_option(module, "ba"),)).value == "ba"


def test_conversions_are_declared_only_where_they_are_used():
    adapters = [
        handler.foreign
        for handler in _module().handlers
        if isinstance(handler.foreign, TapeSymbols)
    ]
    assert sorted((item.relation, item.tape, item.operation) for item in adapters) == [
        ("copy", 1, "symbols"),
        ("pieces", 0, "from_symbols"),
        ("pieces", 0, "symbols"),
    ]
    bare = loads(_DECLARATIONS).qiec
    assert bare is not None
    assert not any(isinstance(item.foreign, TapeSymbols) for item in bare.handlers)


def test_the_module_round_trips_through_the_wire_format():
    module = _module()
    decoded = wire_loads(dumps(module))
    assert isinstance(decoded, QiecModule)
    assert decoded == module
    assert invoke_entry(decoded, "spelled", ("ab", "b")).value == "abb"
    assert _items(invoke_entry(decoded, "names", ("ab b",)).value) == ["ab", "b"]


@pytest.mark.parametrize("target", ["stan", "pyro", "numpyro", "pymc", "turing"])
def test_conversions_are_refused_by_every_target(target):
    refused = {
        item.computation
        for item in outcome_capability_diagnostics(_module(), target)
        if item.feature == "text-relation-query"
    }
    assert {"names", "spelled", "round_trip"} <= refused


_WITHOUT_STD_DATA = _DECLARATIONS.replace("import std.data as D\n", "")


@pytest.mark.parametrize(
    ("body", "refusal"),
    [
        (
            "    let names <- pieces.symbols0(pieces.tape0_split(w))\n"
            "    pieces.text0(pieces.tape0_split(w))\n",
            "pieces.symbols0 returns a std.data List; import std.data to use it",
        ),
        (
            "    let word <- pieces.tape0_symbols(w)\n    pieces.text0(word)\n",
            "pieces.tape0_symbols reads a std.data List; import std.data to use it",
        ),
        (
            "    let word <- recording.heard.option(w)\n"
            "    recording.heard.text(word)\n",
            "recording.heard.option reads a std.data Option; import std.data to use it",
        ),
    ],
)
def test_each_member_is_refused_without_std_data_where_it_is_called(body, refusal):
    assert loads(_WITHOUT_STD_DATA).qiec is not None
    source = (
        _WITHOUT_STD_DATA + "\nexport define call(w : String) : String !{} =\n" + body
    )
    with pytest.raises(QiecDiagnosticError) as raised:
        loads(source)
    assert refusal in str(raised.value)


def test_an_option_over_an_ambiguous_alphabet_is_refused_with_the_word():
    source = (
        _DECLARATIONS
        + "\nexport define call(t : D.Option[String]) : String !{} =\n"
        + "    let word <- chunks.word.option(t)\n"
        + "    chunks.word.text(word)\n"
    )
    with pytest.raises(QiecDiagnosticError) as raised:
        loads(source)
    assert (
        "chunks.word.option reads text as chunks.word.word does, over 'Pieces', "
        "whose symbols are not uniquely decodable: 'ab' reads as \"ab\" and as "
        '"a" "b"; write the word\'s symbols with chunks.word.split'
    ) in str(raised.value)
