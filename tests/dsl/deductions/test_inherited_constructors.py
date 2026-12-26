"""Folds over constructors a deriving signature inherits.

``Reified`` derives ``Quote`` and extends ``Categorial``, which declares
the constructors. Composition identifies a constructor by its origin, so a
clause may name ``S`` through any part reaching it: ``Categorial.S`` or
``Reified.S`` are the one constructor in ``Reified``'s fold and in the copair
of every deduction extending ``Reified``, directly or through another
signature. ``Categorial`` has no rules, so its atoms' arities and slot sorts
are each extension's, and a lexicalized and an axiom-input extension in one
module get one instantiation each.
"""

from __future__ import annotations

import pytest

from quivers.dsl import deduction_reification, parse
from quivers.dsl.ast_nodes import Module, QiecFamilyDecl
from quivers.dsl.deduction_composition import compose_deductions
from quivers.dsl.meta import expand_meta
from quivers.dsl.modules import MappingLoader, interpret_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.testing.runner import check_module
from tests._qvr_outcomes import qvr_outcomes

OWNERS = ("Categorial", "Reified")

LEXICAL = "Reified.at_Fwd_item_item_Bwd_item_item_span_int_int_item"
AXIOMATIC = "Reified.at_Fwd_item_item_Bwd_item_item_span_item_item_item"


def _quote(owner: str, atom: str = "Atom") -> str:
    """``Reified``'s morphism, its clauses naming constructors through ``owner``."""
    return f"""\
meta define reified_quote : Morph !{{}} =
    let s = MorphClause("{owner}.S", ValueCall("{atom}", SeqCons(ValueString("S"), SeqNil)))
    let fwd = MorphClause("{owner}.Fwd", ValueCall("Over", SeqCons(ValueVar("arg0"), SeqCons(ValueVar("arg1"), SeqNil))))
    let bwd = MorphClause("{owner}.Bwd", ValueCall("Under", SeqCons(ValueVar("arg0"), SeqCons(ValueVar("arg1"), SeqNil))))
    let span = MorphClause("{owner}.span", ValueVar("arg2"))
    return Morph(SeqCons(s, SeqCons(fwd, SeqCons(bwd, SeqCons(span, SeqNil)))))
"""


SIGNATURES = """\
deduction signature Categorial
    atoms S, Fwd, Bwd, span

deduction signature Reified deriving (Quote[Category via reified_quote])
    extends Categorial

deduction signature Application
    extends Categorial
    rule forward_application : span(I, K, Fwd(X, Y)), span(K, J, Y) |- span(I, J, X)
    rule backward_application : span(I, K, Y), span(K, J, Bwd(X, Y)) |- span(I, J, X)
"""


def source(owner: str) -> str:
    """The module, ``Reified``'s clauses spelled through ``owner``."""
    return f"""\
object Word : FinSet 8

family Category : Type deriving (Eq)
    constructor Atom : String -> Category
    constructor Over : Category, Category -> Category
    constructor Under : Category, Category -> Category

meta define atom(constructor : String, label : String) : MorphClause !{{}} =
    return MorphClause(constructor, ValueCall("Atom", SeqCons(ValueString(label), SeqNil)))

{_quote(owner)}
meta define words_quote : Morph !{{}} =
    let np <- atom("English.NP", "NP")
    let kim <- atom("G.kim", "kim")
    let sleeps <- atom("G.sleeps", "sleeps")
    return Morph(SeqCons(np, SeqCons(kim, SeqCons(sleeps, SeqNil))))

meta define indirect_quote : Morph !{{}} =
    let np <- atom("English.NP", "NP")
    let lee <- atom("K.lee", "lee")
    return Morph(SeqCons(np, SeqCons(lee, SeqNil)))

{SIGNATURES}
deduction signature English
    extends Categorial
    atoms NP

deduction signature ReifiedEnglish
    extends Reified, English

deduction G : Word -> Word [start=S, depth=4] deriving (Quote[Category via words_quote])
    extends English, Application, Reified
    atoms kim, sleeps
    lexicon
        "Kim" : NP = kim
        "sleeps" : Bwd(S, NP) = sleeps

deduction K : Word -> Word [start=S, depth=4] deriving (Quote[Category via indirect_quote])
    extends ReifiedEnglish, Application
    atoms lee
    lexicon
        "Lee" : NP = lee

test "a slash quotes through the inherited clauses" =
    expect G.Item.quote(x=G.Bwd(G.S, G.NP)) == Under(Atom("S"), Atom("NP"))
    expect K.Item.quote(x=K.Fwd(K.S, K.NP)) == Over(Atom("S"), Atom("NP"))

test "an item quotes as the category it spans" =
    expect G.Item.quote(x=G.span(0, 1, G.kim)) == Atom("kim")
"""


AXIOM_INPUT = """
meta define axiom_quote : Morph !{} =
    let np <- atom("English.NP", "NP")
    return Morph(SeqCons(np, SeqNil))

deduction H : Word -> Word [start=S, depth=3, tolerance=0.001] deriving (Quote[Category via axiom_quote])
    extends English, Application, Reified
"""


def _outcomes(module: Module) -> dict[str, str]:
    """Each test's outcome, generated laws included, by title."""
    expansion = expand_meta(module, module_name="law", file_path="law.qvr")
    checked = check_module(expansion.module, "law.qvr")
    return qvr_outcomes(checked, expansion.module.tests)


def _law(deduction: str, family: str = "Reified") -> str:
    """The title of the naturality law of ``quote`` along an inclusion."""
    return (
        f"quote of {family}.Item is natural along its inclusion into {deduction}.Item"
    )


@pytest.mark.parametrize("owner", OWNERS)
def test_a_clause_names_an_inherited_constructor_through_either_part(
    owner: str,
) -> None:
    outcomes = _outcomes(parse(source(owner)))
    assert outcomes == {
        "a slash quotes through the inherited clauses": "passed",
        "an item quotes as the category it spans": "passed",
        _law("G"): "passed",
        _law("K"): "passed",
    }


@pytest.mark.parametrize("owner", OWNERS)
def test_extensions_reached_directly_and_through_a_signature_share_the_family(
    owner: str,
) -> None:
    module = compose_deductions(parse(source(owner)))
    families = [
        statement.name
        for statement in module.statements
        if isinstance(statement, QiecFamilyDecl)
        and statement.name.startswith("Reified.")
    ]
    assert families == [f"{LEXICAL}.Item"]


@pytest.mark.parametrize("owner", OWNERS)
def test_a_rule_free_core_is_instantiated_at_each_extensions_sorts(
    owner: str,
) -> None:
    outcomes = _outcomes(parse(source(owner) + AXIOM_INPUT))
    assert outcomes[_law("G")] == "passed"
    assert outcomes[_law("H")] == "passed"


@pytest.mark.parametrize("owner", OWNERS)
def test_an_override_spelled_through_the_deriving_signature_is_unnatural(
    owner: str,
) -> None:
    unnatural = source(owner).replace(
        '    let sleeps <- atom("G.sleeps", "sleeps")\n'
        "    return Morph(SeqCons(np, SeqCons(kim, SeqCons(sleeps, SeqNil))))",
        '    let sleeps <- atom("G.sleeps", "sleeps")\n'
        '    let s <- atom("Reified.S", "s")\n'
        "    return Morph(SeqCons(s, SeqCons(np, SeqCons(kim, SeqCons(sleeps, SeqNil)))))",
    )
    assert unnatural != source(owner)
    outcomes = _outcomes(parse(unnatural))
    assert outcomes[_law("G")] == "failed"
    assert outcomes[_law("K")] == "passed"


@pytest.mark.parametrize(
    ("own", "constructor"),
    [("", "G.S"), ('    let s <- atom("G.S", "S")\n', "Reified.S")],
)
def test_a_missing_clause_names_the_constructors_origin(
    own: str, constructor: str
) -> None:
    missing = (
        source("Reified")
        .replace(
            "SeqCons(s, SeqCons(fwd, SeqCons(bwd, SeqCons(span, SeqNil))))",
            "SeqCons(fwd, SeqCons(bwd, SeqCons(span, SeqNil)))",
        )
        .replace(
            '    let np <- atom("English.NP", "NP")\n    let kim',
            f'{own}    let np <- atom("English.NP", "NP")\n    let kim',
        )
        .replace(
            "return Morph(SeqCons(np, SeqCons(kim,",
            "return Morph(SeqCons(s, SeqCons(np, SeqCons(kim,"
            if own
            else "return Morph(SeqCons(np, SeqCons(kim,",
        )
        .replace(
            "SeqCons(sleeps, SeqNil))))",
            "SeqCons(sleeps, SeqNil)))))" if own else "SeqCons(sleeps, SeqNil))))",
        )
    )
    with pytest.raises(QiecDiagnosticError) as caught:
        expand_meta(parse(missing), module_name="law", file_path="law.qvr")
    message = str(caught.value)
    assert f"has no algebra for constructor {constructor}," in message
    assert "which deduction signature Categorial introduces" in message


@pytest.mark.parametrize("owner", OWNERS)
def test_keying_constructors_by_the_deriving_site_refuses_a_spelling(
    owner: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    offered: list[tuple[tuple[str, ...], str, tuple[str, ...]]] = []

    def deriving_site(
        origins: tuple[str, ...], site: str, reaching: tuple[str, ...]
    ) -> tuple[str, ...]:
        offered.append((origins, site, reaching))
        return (site,)

    monkeypatch.setattr(deduction_reification, "_paths", deriving_site)
    with pytest.raises(QiecDiagnosticError, match="has no algebra for constructor"):
        expand_meta(parse(source(owner)), module_name="law", file_path="law.qvr")
    # Every path to an inherited constructor was on offer, keyed by its
    # origin: Reified's fold and G's copair both reach Categorial's S
    # through Reified; the mutation alone discarded them.
    assert (("Categorial",), "Reified", ("Categorial", "Reified")) in offered
    assert any(
        origins == ("Categorial",) and site == "G" and "Reified" in reaching
        for origins, site, reaching in offered
    )


LIBRARY_FAMILY = """\
export family Category : Type deriving (Eq)
    constructor Atom : String -> Category
    constructor Over : Category, Category -> Category
    constructor Under : Category, Category -> Category

"""

ROOT = """\
import grammar.ccg as C

object Word : FinSet 8

meta define words_quote : Morph !{} =
    let np = MorphClause("English.NP", ValueCall("grammar.ccg:Atom", SeqCons(ValueString("NP"), SeqNil)))
    let kim = MorphClause("G.kim", ValueCall("grammar.ccg:Atom", SeqCons(ValueString("kim"), SeqNil)))
    return Morph(SeqCons(np, SeqCons(kim, SeqNil)))

deduction signature English
    extends C.Categorial
    atoms NP

deduction G : Word -> Word [start=S, depth=4] deriving (Quote[C.Category via words_quote])
    extends English, C.Application, C.Reified
    atoms kim
    lexicon
        "Kim" : NP = kim
"""


@pytest.mark.parametrize("owner", OWNERS)
def test_an_imported_deriving_signature_reaches_its_inherited_constructors(
    owner: str,
) -> None:
    library = (
        LIBRARY_FAMILY
        + _quote(owner, "grammar.ccg:Atom")
        .replace('"Over"', '"grammar.ccg:Over"')
        .replace('"Under"', '"grammar.ccg:Under"')
        + "\n"
        + SIGNATURES.replace("deduction signature", "export deduction signature")
    )
    flat = interpret_source(ROOT, loader=MappingLoader({"grammar.ccg": library}))
    outcomes = _outcomes(flat.module)
    assert outcomes == {_law("G", "grammar.ccg.Reified"): "passed"}


def test_lexicon_fixes_inherited_span_without_a_span_rule():
    from quivers.dsl import loads

    program = loads("""
import std.semiring
object Word : FinSet 2
family Category : Type
    constructor Sent : Category
deduction signature Chart
    atoms S, span
meta define plan : Morph !{} =
    let s = MorphClause("Chart.S", ValueCall("Sent", SeqNil))
    let span = MorphClause("Chart.span", ValueVar("arg2"))
    return Morph(SeqCons(s, SeqCons(span, SeqNil)))
deduction signature Reified deriving (Quote[Category via plan])
    extends Chart
deduction Annotated[W = std.semiring.Boolean] : Word -> Word [start=S]
    extends Reified
    lexicon
        "x" : S = S

define quoted() : Bool !{} =
    let category <- Annotated.Item.quote(Annotated.span(0, 1, Annotated.S))
    case category
        Sent =>
            return true
""")
    assert bool(program.run("quoted").value)
