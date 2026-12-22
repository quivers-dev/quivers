"""The name rules at a deduction's lexicon cells and at quoted names.

A lexicon cell is a category, a closed term built from the deduction's
atoms, so its labels are read as the deduction's vocabulary and nothing
else: an atom keeps its name beside a constructor an ``open`` brings into
scope, and a cell that writes a string, a data constructor or a variable is
refused where the deduction is declared, with the label named. A quoted name
of a meta program is read as an identifier written in the module would be
(`quivers.dsl.modules.quoted_names`), so it reaches a deduction's
vocabulary and the members a program names, and a name below a hidden
member, which no identifier spells, is refused where the syntax is
reflected.
"""

import pytest

from quivers.dsl.compiler._prelude import CompileError
from quivers.dsl.meta import expand_meta
from quivers.dsl.meta.reflect import ReflectionError
from quivers.dsl.modules import MappingLoader, ModuleError, interpret_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.testing.runner import check_module, run_test

CALC = """export family Mode : Type deriving (Eq, Show)
    constructor Plain : Mode
    constructor Named : String -> Mode
"""

GRAMMAR = """import std.semiring
import pkg.calc as C
open C (Mode, Plain, Named)

object Word : FinSet 4

deduction G[W = std.semiring.Boolean] : Word -> Word [start=S]
    atoms S, tag, w{atoms}
    rule finish : span(I, J, tag({rule})) |- span(I, J, S)
    lexicon
        "x" : tag({cell}) = w

define parses(words : String[Fin 1]) : Bool !{{}} =
    let b <- G.run(words)
    return b

test "the cell" =
    expect parses(["x"])
"""


def _outcomes(modules: dict[str, str]) -> dict[str, str]:
    """Run the root module's tests against its imports."""
    loader = MappingLoader({name: text for name, text in modules.items() if name})
    flat = interpret_source(modules[""], loader=loader)
    expansion = expand_meta(flat.module, module_name="main", file_path="main.qvr")
    checked = check_module(expansion.module, "main.qvr")
    return {
        test.name: run_test(checked, test).status for test in expansion.module.tests
    }


def _grammar(atoms: str, rule: str, cell: str) -> dict[str, str]:
    """The calculus module and a grammar whose lexicon cell writes ``cell``."""
    return {
        "pkg.calc": CALC,
        "": GRAMMAR.format(atoms=atoms, rule=rule, cell=cell),
    }


def test_an_atom_in_a_lexicon_cell_keeps_its_name_beside_an_opened_constructor():
    """``open C (Plain)`` brings a constructor ``Plain`` into scope, and the
    deduction's atom ``Plain`` is what the cell and the rule read."""
    modules = _grammar(", Plain", "Plain", "Plain")
    assert _outcomes(modules) == {"the cell": "passed"}


@pytest.mark.parametrize(
    ("rule", "cell", "message"),
    [
        (
            'C.Named("k")',
            'C.Named("k")',
            'writes the string "k" in a category',
        ),
        ('Named("k")', 'Named("k")', 'writes the string "k" in a category'),
        ("C.Plain", "Plain", "writes 'Plain', which is no atom of the deduction"),
        ("X", "X", "writes 'X', which is no atom of the deduction"),
    ],
    ids=["qualified", "opened", "opened-nullary", "variable"],
)
def test_a_lexicon_cell_holds_no_data(rule: str, cell: str, message: str):
    """A cell that writes data or a variable is refused with the label,
    where it used to fail inside the kernel or the category reader."""
    with pytest.raises(QiecDiagnosticError) as raised:
        _outcomes(_grammar("", rule, cell))
    assert message in str(raised.value)
    assert "a lexical category" in str(raised.value)


QUOTING = """import std.semiring

object Domain : FinSet 1

deduction D[W = std.semiring.Boolean] : Domain -> Domain
    atoms need, done, goal
    rule finish : need(goal) |- done

meta define make() : Seq[SynDecl] !{{}} =
    let body = CompReturn(ValueCall("{name}", SeqNil))
    return SeqCons(DeclComputation("made", SeqNil, SeqNil, TypeName("{result}"), RowClosed(SeqNil), body), SeqNil)

$make()

test "the quoted name" =
    expect made() == {expected}
"""


def test_a_quoted_name_reaches_the_vocabulary_and_the_members_a_program_names():
    """``"D.goal"`` is the atom, though the deduction generates a hidden goal
    test, and ``"D.weighted_nil"`` is the empty fact list."""
    for name, result, expected in (
        ("D.goal", "D.Item", "D.goal"),
        ("D.weighted_nil", "D.WeightedItems", "D.weighted_nil"),
    ):
        source = QUOTING.format(name=name, result=result, expected=expected)
        assert _outcomes({"": source}) == {"the quoted name": "passed"}


def test_a_quoted_name_of_a_hidden_member_is_refused():
    """A meta program spells a string, which could name a hidden member; the
    reflection refuses it. Mutation caught: the reflection reading names as
    plain strings, which reaches the helper."""
    source = QUOTING.format(name="D.$fail", result="D.Item", expected="D.goal")
    with pytest.raises(
        (ReflectionError, ModuleError, CompileError, QiecDiagnosticError)
    ) as raised:
        _outcomes({"": source})
    message = str(raised.value)
    assert "the generated `fail` of `D` is hidden" in message
    assert "$" not in message
