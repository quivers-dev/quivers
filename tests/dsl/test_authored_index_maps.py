"""Source syntax and module resolution for authored index maps."""

import pytest

from quivers.dsl import ParseError, module_to_source, parse
from quivers.dsl.ast_nodes import (
    LexiconDecl,
    OptionName,
    QiecIndexApplication,
    QiecIndexDecl,
    QiecIndexMapDecl,
    QiecIndexName,
    QiecInterpretationDecl,
)
from quivers.dsl.modules import MappingLoader, interpret_source


def test_index_map_and_lexical_entry_round_trip() -> None:
    """Preserve ordered clause binders and the named interpretation options."""
    source = """\
#! Assign a semantic type to each category.
index map Meaning : Scale.Term -> Ty
    NP => E
    Fwd(result, argument) => Arr(argument, result)

interpret meaning [reindex=Meaning] : Scale -> Expr(Dyn(x3))
    axiom jo_entry = jo_meaning
    rule forward_application = apply_right

lexicon Entries for S
    "jo" : NP #[entry=jo_entry]
    "kim" : NP = kim #[entry=kim_entry]
"""
    module = parse(source)
    mapping, interpretation, lexicon = module.statements
    assert isinstance(mapping, QiecIndexMapDecl)
    assert (mapping.name, mapping.source.name, mapping.target.name) == (
        "Meaning",
        "Scale.Term",
        "Ty",
    )
    leaf, binary = mapping.clauses
    assert (leaf.constructor, leaf.parameters) == ("NP", ())
    assert isinstance(leaf.body, QiecIndexName) and leaf.body.name == "E"
    assert (binary.constructor, binary.parameters) == ("Fwd", ("result", "argument"))
    assert isinstance(binary.body, QiecIndexApplication)
    assert binary.body.constructor == "Arr"
    assert [
        term.name for term in binary.body.arguments if isinstance(term, QiecIndexName)
    ] == ["argument", "result"]
    assert isinstance(interpretation, QiecInterpretationDecl)
    (reindex,) = interpretation.options
    assert reindex.key == "reindex" and reindex.value == OptionName(value="Meaning")
    assert isinstance(lexicon, LexiconDecl)
    assert lexicon.entries[0].lf is None
    assert lexicon.entries[1].lf is not None
    (entry,) = lexicon.entries[0].options
    assert entry.key == "entry" and entry.value == OptionName(value="jo_entry")
    assert module_to_source(module) == source


@pytest.mark.parametrize("pragma", ["#[learnable]", "#[entry]", '#[entry="jo_entry"]'])
def test_omitting_a_lexical_form_requires_an_entry_name(pragma: str) -> None:
    """Require an identifier in the entry pragma when the form is omitted."""
    source = f'lexicon Entries for S\n    "jo" : NP {pragma}\n'
    with pytest.raises(ParseError, match=r"line 2, col 4.*requires #\[entry=NAME\]"):
        parse(source)


def test_module_names_resolve_without_renaming_clause_parameters() -> None:
    """Qualify maps, sorts, and target constructors through the module graph."""
    library = """\
export index Category = N | Pair(Category, Category)
export index Ty = E | Arr(Ty, Ty)
export index map Sem : Category -> Ty
    N => E
    Pair(left, right) => Arr(right, left)
export interpret meaning [reindex=Sem] : Scale -> Unit
    axiom jo_entry = jo_meaning
"""
    client = """\
import lib as L
interpret own [reindex=L.Sem] : Scale -> Unit
    axiom jo_entry = jo_meaning
define keep(rows : L.meaning.Proofs) : L.meaning.Proofs !{} =
    return rows
"""
    module = interpret_source(client, loader=MappingLoader({"lib": library})).module
    text = module_to_source(module)
    assert "index map lib:Sem : lib:Category -> lib:Ty\n" in text
    assert "    N => lib:E\n    Pair(left, right) => lib:Arr(right, left)\n" in text
    assert "interpret own [reindex=lib:Sem] : Scale -> Unit\n" in text
    assert "interpret lib:meaning [reindex=lib:Sem] : Scale -> Unit\n" in text
    assert "define keep(rows : lib:meaning.Proofs) : lib:meaning.Proofs !{} =" in text


def test_map_remains_an_ordinary_index_sort_name() -> None:
    """Keep the released declaration when ``map`` is followed by equals."""
    source = "index map = Stop | Next(map)\n"
    module = parse(source)
    (declaration,) = module.statements
    assert isinstance(declaration, QiecIndexDecl) and declaration.name == "map"
    assert module_to_source(module) == source
