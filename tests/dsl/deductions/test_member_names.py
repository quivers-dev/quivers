"""A deduction's vocabulary beside the members it generates.

Every member a program names below a deduction
(`quivers.dsl.deduction_interface.PROGRAM_MEMBERS`), and a sample of the
helpers it generates, is tried as an atom of the deduction, bare and
applied, in the root module and through one and two imports. A name in the
type or handler namespace stands beside the atom: the program reaches the
atom as a value and the family's members through the family. A value a
program names is reserved, and a symbol of its name is refused where it is
declared or applied. Every other generated declaration is hidden
(`quivers.dsl.deduction_interface.deduction_member_name`), so an atom of a
helper's name is only the atom, and the helper still serves the search,
the check, the chart and ``==``.
"""

import pytest

from quivers.dsl.compiler._prelude import CompileError
from quivers.dsl.deduction_interface import PROGRAM_MEMBERS
from quivers.dsl.meta import expand_meta
from quivers.dsl.modules import MappingLoader, ModuleError, interpret_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.testing.runner import check_module
from tests._qvr_outcomes import qvr_outcomes

#: Names of hidden helpers, from fixed ones to members of the open-ended
#: families (``lhs<i>``, ``chart_rule<i>_<j>``, ``chain_<symbol>``), and
#: names the examples' vocabularies use.
HELPERS = (
    "goal",
    "derive",
    "fail",
    "eq",
    "check",
    "choice",
    "lexical",
    "Chain",
    "chain_a",
    "depth",
    "lhs0",
    "weighted_run",
    "chart_rule0_0",
    "settlement",
)

NAMES = (*sorted(PROGRAM_MEMBERS), *HELPERS)

RESERVED = frozenset(
    name for name, member in PROGRAM_MEMBERS.items() if member.reserved
)

DEDUCTION = """
{export}deduction D[W = std.semiring.Boolean] : Domain -> Domain
    atoms need, done, a{atoms}
    constructor wrap : Item -> Item
    rule finish : need(a) |- done(a)
    rule keep : need(a) |- {conclusion}
"""

#: The program over ``{d}``, the deduction as the module reading it names it.
PROGRAM = """
define is_symbol(x : {d}.Item) : Bool !{{}} =
    case x
        {d}.{pattern} =>
            return true
        _ =>
            return false

define symbol() : {d}.Item !{{}} =
    return {d}.{value}

define facts() : {d}.WeightedItems !{{}} =
    return {d}.weighted_cons({d}.need({d}.a), true, {d}.weighted_nil)

define proved() : Bool !{{}} =
    let r <- {d}.Certificate.search(facts(), {d}.done({d}.a), 100, 10000, {d}.SearchOrder.Earliest)
    case r
        {d}.WitnessResult.Proved(c) =>
            let v <- {d}.Certificate.check(facts(), {d}.done({d}.a), c)
            case v
                {d}.WitnessResult.Valid =>
                    return true
                _ =>
                    return false
        _ =>
            return false

define zero() : Bool !{{}} =
    let z <- {d}.W.zero()
    return z

define path() : {d}.CertificatePath !{{}} =
    return {d}.CertificatePath.root

define closed() : Bool !{{}} =
    let rows <- {d}.closure(facts())
    case rows
        {d}.weighted_cons(_, _, _) =>
            return true
        _ =>
            return false
"""

TESTS = """
test "the symbol and the members" =
    expect is_symbol(symbol())
    expect is_symbol({d}.{value})
    expect {d}.wrap(symbol()) == {d}.wrap({d}.{value})
    expect proved()
    expect zero() == false
    expect path() == path()
    expect closed()
"""

HEAD = "import std.semiring\n\nobject Domain : FinSet 1\n"


def _forms(name: str, applied: bool) -> dict[str, str]:
    """The deduction's text and the program's spellings of the symbol."""
    if applied:
        return {
            "atoms": "",
            "conclusion": f"{name}(a)",
            "pattern": f"{name}(_)",
            "value": f"{name}({{d}}.a)",
        }
    return {
        "atoms": f", {name}",
        "conclusion": f"wrap({name})",
        "pattern": name,
        "value": name,
    }


def _modules(name: str, applied: bool, layout: str) -> dict[str, str]:
    """The modules of a layout: the root, and the imports it reads D through."""
    forms = _forms(name, applied)
    deduction = DEDUCTION.format(
        export="" if layout == "root" else "export ",
        atoms=forms["atoms"],
        conclusion=forms["conclusion"],
    )

    def program(d: str) -> str:
        text = PROGRAM.format(
            d=d, pattern=forms["pattern"], value=forms["value"].format(d=d)
        )
        return (
            text.replace("\ndefine ", "\nexport define ") if layout == "two" else text
        )

    if layout == "root":
        return {
            "": HEAD
            + deduction
            + program("D")
            + TESTS.format(d="D", value=forms["value"].format(d="D"))
        }
    library = HEAD + deduction
    if layout == "one":
        root = (
            "import std.semiring\nimport pkg.lib as L\n"
            + program("L.D")
            + TESTS.format(d="L.D", value=forms["value"].format(d="L.D"))
        )
        return {"pkg.lib": library, "": root}
    middle = "import std.semiring\nimport pkg.lib as L\n" + program("L.D")
    root = (
        "import std.semiring\nimport pkg.lib as L\nimport pkg.mid as M\n"
        + TESTS.format(d="L.D", value=forms["value"].format(d="L.D"))
        .replace("is_symbol(", "M.is_symbol(")
        .replace("symbol())", "M.symbol())")
        .replace("proved()", "M.proved()")
        .replace("zero()", "M.zero()")
        .replace("path() == path()", "M.path() == M.path()")
        .replace("closed()", "M.closed()")
    )
    return {"pkg.lib": library, "pkg.mid": middle, "": root}


def _outcomes(modules: dict[str, str]) -> dict[str, str]:
    """Run the root module's tests against its imports."""
    loader = MappingLoader({name: text for name, text in modules.items() if name})
    flat = interpret_source(modules[""], loader=loader)
    expansion = expand_meta(flat.module, module_name="main", file_path="main.qvr")
    checked = check_module(expansion.module, "main.qvr")
    return qvr_outcomes(checked, expansion.module.tests)


#: Each namespace's representatives through the imports; every name in the
#: root.
IMPORTED = (
    "Certificate",
    "W",
    "search",
    "goal",
    "eq",
    "choice",
    "lexical",
    "Chain",
    "closure",
    "chart_cons",
)

CASES = [
    pytest.param(
        name, applied, layout, id=f"{layout}-{'applied' if applied else 'atom'}-{name}"
    )
    for layout in ("root", "one", "two")
    for name in (NAMES if layout == "root" else IMPORTED)
    for applied in (False, True)
]


@pytest.mark.parametrize(("name", "applied", "layout"), CASES)
def test_a_symbol_beside_a_generated_member(name: str, applied: bool, layout: str):
    """Mutations caught: a helper named in the open, which a same-named
    atom shadows or collides with; a witness family withheld or redeclared
    because an atom takes its name; a family demanded by the atom's value;
    a reserved name accepted."""
    modules = _modules(name, applied, layout)
    if name not in RESERVED:
        assert _outcomes(modules) == {"the symbol and the members": "passed"}
        return
    with pytest.raises((QiecDiagnosticError, CompileError, ModuleError)) as raised:
        _outcomes(modules)
    verb = "applies" if applied else "declares"
    member = PROGRAM_MEMBERS[name]
    assert (
        f"{verb} {name!r}, which is the name of the "
        f"{member.description} `{name}` a deduction provides; both are values "
        "below the deduction, so rename the symbol"
    ) in str(raised.value)


def test_the_values_a_program_names_are_reserved():
    """Every value of the table is reserved, and structural equality, which
    ``==`` reaches, is not in it."""
    assert RESERVED == {
        "closure",
        "goals",
        "run",
        "show",
        "weighted_nil",
        "weighted_cons",
        "chart_nil",
        "chart_cons",
        "outcome_end",
        "outcome_entry",
        "proof_end",
        "proof_entry",
        "boolean_outcome_end",
        "boolean_outcome_entry",
    }
    assert "eq" not in PROGRAM_MEMBERS


def test_a_helper_is_hidden_and_source_cannot_name_it():
    """The deduction's helpers are generated under ``$`` names, and a
    program that writes a helper's name reaches nothing. Mutation caught:
    the table bypassed, which names every helper in the open."""
    modules = _modules("done2", False, "root")
    loader = MappingLoader({})
    flat = interpret_source(modules[""], loader=loader)
    expansion = expand_meta(flat.module, module_name="main", file_path="main.qvr")
    checked = check_module(expansion.module, "main.qvr").checked
    names = {computation.name for computation in checked.computations}
    assert {"D.$derive", "D.$eq", "D.run", "D.closure"} <= names
    assert not {"D.derive", "D.eq", "D.goal"} & names
    written = (
        HEAD
        + DEDUCTION.format(export="", atoms="", conclusion="done(a)")
        + """
define called(x : D.Item) : Bool !{} =
    let b <- D.goal(x)
    return b
"""
    )
    with pytest.raises((QiecDiagnosticError, CompileError, ModuleError)) as raised:
        _outcomes({"": written})
    assert "$" not in str(raised.value)
