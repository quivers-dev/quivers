"""Where a deduction's labels read a data constructor.

A label of a rule, of a view's template, or of an equation a view sends is
read in the module that writes it (`quivers.dsl.modules.resolve.pattern_label`):
the module's own constructors bare or through their type, an imported one
through its import, its imported type, or bare when an ``open`` brings it
into scope, after the deduction's vocabulary. Each layout below declares the
data type, the theory, the signature, the view and the deduction across
zero, one or two imports, with the view in the importer or in the module of
the signature, and writes the same calculus at every site that reads a
constructor: a signature's rule, a deduction's rule, a view's template, and
through it the image of the theory's equation. The program then requires
the image to hold for ``Named("k")`` alone, the signature's rule to close
the exchanged node, and the deduction's rule to fire on ``Plain`` alone, so
a label read as a variable, an atom or another constructor changes an
outcome.
"""

import pytest

from quivers.dsl.compiler._prelude import CompileError
from quivers.dsl.meta import expand_meta
from quivers.dsl.modules import MappingLoader, ModuleError, interpret_source
from quivers.testing.runner import check_module
from tests._qvr_outcomes import qvr_outcomes

DATA = """export family Mode : Type deriving (Eq, Show)
    constructor Plain : Mode
    constructor Named : String -> Mode
"""

THEORY = """
export theory Comm
    sorts Structure
    operations
        fork : Structure, Structure -> Structure
    equations
        exchange : fork(x, y) = fork(y, x)
"""

CORE = """
export deduction signature Core
    atoms a, b, goal
    constructor leaf : Item -> Item
    constructor node : {mode}, Item, Item -> Item
"""

VIEW = """
export view named_exchange : {theory} -> {core}
    Structure => Item
    fork(x, y) => node({named}("k"), x, y)
"""

CLOSING = """
export deduction signature Closing
    extends {core}
    rule close : node({named}("k"), leaf(b), leaf(a)) |- goal
"""

DEDUCTION = """
deduction D[W = std.semiring.Boolean] : Domain -> Domain
    extends {parts}
    rule plain : node({plain}, leaf(a), leaf(b)) |- goal

define outcome(m : {mode}) : Int !{{}} =
    let facts = D.weighted_cons(D.node(m, D.leaf(D.a), D.leaf(D.b)), true, D.weighted_nil)
    let r <- D.Certificate.search(facts, D.goal, 100, 10000, D.SearchOrder.Earliest)
    case r
        D.WitnessResult.Proved(_) =>
            return 1
        D.WitnessResult.Refuted =>
            return 2
        _ =>
            return 3

test "each site reads its constructor" =
    expect outcome({value}.Named("k")) == 1
    expect outcome({value}.Named("j")) == 2
    expect outcome({value}.Plain) == 1
"""

ROOT_HEAD = "import std.semiring\n{imports}\nobject Domain : FinSet 1\n"


def _root(
    imports: str, parts: str, plain: str, mode: str, value: str, body: str = ""
) -> str:
    """The importing module: its declarations, the deduction and the test."""
    return (
        ROOT_HEAD.format(imports=imports)
        + body
        + DEDUCTION.format(parts=parts, plain=plain, mode=mode, value=value)
    )


def _one_file(named: str, plain: str) -> dict[str, str]:
    """Every declaration in the root, spelled as the root's own."""
    body = (
        "\n"
        + DATA
        + THEORY
        + CORE.format(mode="Mode")
        + VIEW.format(theory="Comm", core="Core", named=named)
        + CLOSING.format(core="Core", named=named)
    )
    root = _root("", "Core, Closing, named_exchange", plain, "Mode", "Mode", body)
    return {"": root}


def _view_in_importer(named: str, plain: str, imports: str) -> dict[str, str]:
    """Data, theory and signature imported; the view and rules in the root."""
    library = "import std.semiring\n\n" + DATA + THEORY + CORE.format(mode="Mode")
    body = VIEW.format(theory="C.Comm", core="C.Core", named=named) + CLOSING.format(
        core="C.Core", named=named
    )
    root = _root(imports, "C.Core, Closing, named_exchange", plain, "C.Mode", "C", body)
    return {"pkg.calc": library, "": root}


def _view_in_origin(plain: str, imports: str) -> dict[str, str]:
    """The view and the signature's rule declared beside the data."""
    library = (
        "import std.semiring\n\n"
        + DATA
        + THEORY
        + CORE.format(mode="Mode")
        + VIEW.format(theory="Comm", core="Core", named="Named")
        + CLOSING.format(core="Core", named="Mode.Named")
    )
    root = _root(imports, "C.Core, C.Closing, C.named_exchange", plain, "C.Mode", "C")
    return {"pkg.calc": library, "": root}


def _two_imports(
    named: str, plain: str, view_in_middle: bool, opens: str = ""
) -> dict[str, str]:
    """The data one import away from the signature, two from the root."""
    modes = DATA
    middle = (
        "import std.semiring\nimport pkg.modes as M\n\n"
        + THEORY
        + CORE.format(mode="M.Mode")
    )
    if view_in_middle:
        middle += VIEW.format(
            theory="Comm", core="Core", named="M.Named"
        ) + CLOSING.format(core="Core", named="M.Mode.Named")
        parts = "C.Core, C.Closing, C.named_exchange"
        body = ""
    else:
        parts = "C.Core, Closing, named_exchange"
        body = VIEW.format(theory="C.Comm", core="C.Core", named=named) + (
            CLOSING.format(core="C.Core", named=named)
        )
    root = _root(
        "import pkg.calc as C\nimport pkg.modes as M\n" + opens,
        parts,
        plain,
        "M.Mode",
        "M",
        body,
    )
    return {"pkg.modes": modes, "pkg.calc": middle, "": root}


LAYOUTS: dict[str, dict[str, str]] = {
    "root, bare": _one_file("Named", "Plain"),
    "root, through the type": _one_file("Mode.Named", "Mode.Plain"),
    "one import, view in the importer, through the alias": _view_in_importer(
        "C.Named", "C.Plain", "import pkg.calc as C\n"
    ),
    "one import, view in the importer, through the alias and type": (
        _view_in_importer("C.Mode.Named", "C.Mode.Plain", "import pkg.calc as C\n")
    ),
    "one import, view in the importer, through the opened type": _view_in_importer(
        "Mode.Named", "Mode.Plain", "import pkg.calc as C\nopen C (Mode)\n"
    ),
    "one import, view in the origin, through the alias": _view_in_origin(
        "C.Plain", "import pkg.calc as C\n"
    ),
    "one import, view in the origin, through the opened type": _view_in_origin(
        "Mode.Plain", "import pkg.calc as C\nopen C (Mode)\n"
    ),
    "two imports, view in the importer": _two_imports("M.Named", "M.Plain", False),
    "two imports, view in the importer, through the type": _two_imports(
        "M.Mode.Named", "M.Mode.Plain", False
    ),
    "two imports, view in the middle module": _two_imports("M.Named", "M.Plain", True),
    "one import, view in the importer, opened bare": _view_in_importer(
        "Named", "Plain", "import pkg.calc as C\nopen C (Mode, Plain, Named)\n"
    ),
    "one import, view in the importer, opened module": _view_in_importer(
        "Named", "Plain", "import pkg.calc as C\nopen C\n"
    ),
    "one import, view in the origin, opened bare": _view_in_origin(
        "Plain", "import pkg.calc as C\nopen C (Plain)\n"
    ),
    "two imports, view in the importer, opened bare": _two_imports(
        "Named", "Plain", False, "open M (Plain, Named)\n"
    ),
    "two imports, view in the middle module, opened bare": _two_imports(
        "M.Named", "Plain", True, "open M (Plain)\n"
    ),
}


def _outcomes(modules: dict[str, str]) -> dict[str, str]:
    """Run the root module's tests against its imports."""
    root = modules[""]
    loader = MappingLoader({name: text for name, text in modules.items() if name})
    flat = interpret_source(root, loader=loader)
    expansion = expand_meta(flat.module, module_name="main", file_path="main.qvr")
    checked = check_module(expansion.module, "main.qvr")
    return qvr_outcomes(checked, expansion.module.tests)


@pytest.mark.parametrize("layout", sorted(LAYOUTS))
def test_every_site_reads_the_constructor_its_module_names(layout: str):
    """Mutations caught: a view template read in the program's module and
    not the view's; a dotted label through an import left as a label; a
    type-qualified label of an imported constructor; a label read as a
    variable or an atom."""
    assert _outcomes(LAYOUTS[layout]) == {"each site reads its constructor": "passed"}


OTHER = """export family Shade : Type deriving (Eq, Show)
    constructor Plain : Shade
    constructor Named : String -> Shade
"""


def test_two_opened_constructors_of_one_name_are_refused():
    """A bare label two opens read as different constructors is ambiguous,
    as any bare name two opens bring into scope is."""
    modules = _view_in_importer(
        "Named",
        "C.Plain",
        "import pkg.calc as C\nimport pkg.other as O\nopen C (Named)\nopen O (Named)\n",
    )
    modules["pkg.other"] = OTHER
    with pytest.raises(ModuleError) as raised:
        _outcomes(modules)
    message = str(raised.value)
    assert "'Named' is ambiguous" in message
    assert "pkg.calc.Named" in message and "pkg.other.Named" in message


def test_a_declared_atom_keeps_its_name_beside_an_opened_constructor():
    """The deduction's vocabulary is read before an open: an atom named as
    an opened constructor stays the atom."""
    library = "import std.semiring\n\n" + DATA
    root = """import std.semiring
import pkg.calc as C
open C (Plain)

object Domain : FinSet 1

deduction D[W = std.semiring.Boolean] : Domain -> Domain
    atoms Plain, done
    rule finish : Plain |- done

define proved() : Bool !{} =
    let facts = D.weighted_cons(D.Plain, true, D.weighted_nil)
    let r <- D.Certificate.search(facts, D.done, 10, 100, D.SearchOrder.Earliest)
    case r
        D.WitnessResult.Proved(_) =>
            return true
        _ =>
            return false

test "the atom" =
    expect proved()
"""
    assert _outcomes({"pkg.calc": library, "": root}) == {"the atom": "passed"}


def test_a_label_naming_no_constructor_of_the_import_is_refused():
    """A dotted label through an import must name a declaration of it."""
    modules = _view_in_importer("C.Nmed", "C.Plain", "import pkg.calc as C\n")
    with pytest.raises((ModuleError, CompileError)) as raised:
        _outcomes(modules)
    assert "Nmed" in str(raised.value)


def test_an_atom_of_a_signature_elsewhere_keeps_its_name_beside_an_opened_constructor():
    """The vocabulary a signature of another module declares is read before
    the importer's open: the importer's rule writes the signature's atom
    ``Plain`` while ``open C (Plain)`` brings a constructor of that name
    into scope."""
    signature = """import std.semiring

export deduction signature Steps
    atoms Plain, done
"""
    root = """import std.semiring
import pkg.calc as C
import pkg.steps as S
open C (Plain)

object Domain : FinSet 1

deduction D[W = std.semiring.Boolean] : Domain -> Domain
    extends S.Steps
    rule finish : Plain |- done

define proved() : Bool !{} =
    let facts = D.weighted_cons(D.Plain, true, D.weighted_nil)
    let r <- D.Certificate.search(facts, D.done, 10, 100, D.SearchOrder.Earliest)
    case r
        D.WitnessResult.Proved(_) =>
            return true
        _ =>
            return false

test "the atom" =
    expect proved()
"""
    library = "import std.semiring\n\n" + DATA
    modules = {"pkg.calc": library, "pkg.steps": signature, "": root}
    assert _outcomes(modules) == {"the atom": "passed"}
