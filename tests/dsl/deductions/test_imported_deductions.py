"""Deductions whose rules name the constructors of their own module's data.

A rule names a data constructor as the code of its module would: one its
module declares by its name, ``Assumed``, or through its type,
``Logic.Proof.Assumed``; one declared elsewhere through the import. The
flat program qualifies an imported module's declarations by the module, so
these tests load each deduction as the root module and through one and two
imports, over a syntax with binders, a syntax without, and a declared
family, and through a deduction signature another module extends. A root
module that declares a constructor of the same name does not capture the
imported rule's.
"""

from __future__ import annotations

import pytest

from quivers.dsl.compiler._prelude import CompileError
from quivers.dsl.meta import expand_meta
from quivers.dsl.modules import MappingLoader, interpret_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.testing.runner import check_module
from tests._qvr_outcomes import qvr_outcomes

BINDERS = """import std.semiring

object Domain : FinSet 1

export syntax Logic
    sorts
        Formula : object
        Proof : object
        Name : data
    constructors
        Atom : Name -> Formula
        Imp : Formula, Formula -> Formula
        Assumed : Formula -> Proof
        ImpIntro : Formula, (h : Proof).Proof -> Proof

export deduction Checks[W = std.semiring.Boolean] : Domain -> Domain
    atoms done
    constructor infer : Logic.Proof -> Item
    constructor has : Logic.Proof, Logic.Formula -> Item
    rule assumption : infer({assumed}(A)) |- has({assumed}(A), A)
    rule imp_open : infer(ImpIntro(A, h. P[h])) |- infer(P[{assumed}(A)])
    rule imp_intro : infer(ImpIntro(A, h. P[h])), has(P[{assumed}(A)], B) |- has(ImpIntro(A, h. P[h]), Imp(A, B))

export define proves(p : Logic.Proof, a : Logic.Formula) : Bool !{{}} =
    let facts = Checks.weighted_cons(Checks.infer(p), true, Checks.weighted_nil)
    let r <- Checks.Certificate.search(facts, Checks.has(p, a), 100, 10000, Checks.SearchOrder.Earliest)
    case r
        Checks.WitnessResult.Proved(_) =>
            return true
        _ =>
            return false

export define identity() : Bool !{{}} =
    proves(ImpIntro(Atom("p"), Logic.Proof.var(0)), Imp(Atom("p"), Atom("p")))
"""

FIRST_ORDER = """import std.semiring

object Domain : FinSet 1

export syntax Logic
    sorts
        Formula : object
        Proof : object
        Name : data
    constructors
        Atom : Name -> Formula
        Assumed : Formula -> Proof

export deduction Checks[W = std.semiring.Boolean] : Domain -> Domain
    atoms done
    constructor infer : Logic.Proof -> Item
    constructor has : Logic.Proof, Logic.Formula -> Item
    rule assumption : infer({assumed}(A)) |- has({assumed}(A), A)

export define proves(p : Logic.Proof, a : Logic.Formula) : Bool !{{}} =
    let facts = Checks.weighted_cons(Checks.infer(p), true, Checks.weighted_nil)
    let r <- Checks.Certificate.search(facts, Checks.has(p, a), 100, 10000, Checks.SearchOrder.Earliest)
    case r
        Checks.WitnessResult.Proved(_) =>
            return true
        _ =>
            return false

export define identity() : Bool !{{}} =
    proves(Assumed(Atom("p")), Atom("p"))
"""

FAMILY = """import std.semiring

object Domain : FinSet 1

export family Formula : Type deriving (Eq, Show)
    constructor Atom : String -> Formula
    constructor Conj : Formula, Formula -> Formula

export deduction signature Split
    constructor need : Formula -> Item
    rule split : need({conj}(A, B)) |- need(A)

export deduction Checks[W = std.semiring.Boolean] : Domain -> Domain
    extends Split

export define proves(a : Formula, b : Formula) : Bool !{{}} =
    let facts = Checks.weighted_cons(Checks.need(a), true, Checks.weighted_nil)
    let r <- Checks.Certificate.search(facts, Checks.need(b), 100, 10000, Checks.SearchOrder.Earliest)
    case r
        Checks.WitnessResult.Proved(_) =>
            return true
        _ =>
            return false

export define identity() : Bool !{{}} =
    proves(Conj(Atom("p"), Atom("q")), Atom("p"))
"""

MIDDLE = """import pkg.calc as K

export define relayed() : Bool !{} =
    K.identity()
"""

ROOT_THROUGH_ONE = """import pkg.calc as K

test "the imported deduction runs" =
    expect K.identity()
"""

ROOT_THROUGH_TWO = """import pkg.middle as M

test "the deduction runs through two imports" =
    expect M.relayed()
"""

#: A root module declaring constructors with the imported rule's spellings.
ROOT_SHADOWING = """import pkg.calc as K

family Local : Type
    constructor Assumed : Int -> Local
    constructor Conj : Int -> Local

test "the root's names do not capture the imported rule's" =
    expect K.identity()
"""

#: A root deduction extending the imported signature: its rule is read in
#: the signature's module.
ROOT_EXTENDING = """import std.semiring
import pkg.calc as K

object Here : FinSet 1

deduction Mine[W = std.semiring.Boolean] : Here -> Here
    extends K.Split

define mine() : Bool !{} =
    let a = K.Conj(K.Atom("p"), K.Atom("q"))
    let facts = Mine.weighted_cons(Mine.need(a), true, Mine.weighted_nil)
    let r <- Mine.Certificate.search(facts, Mine.need(K.Atom("p")), 100, 10000, Mine.SearchOrder.Earliest)
    case r
        Mine.WitnessResult.Proved(_) =>
            return true
        _ =>
            return false

test "a signature's rule names its own module's constructors" =
    expect mine()
"""

CALCULI = {
    "binders-bare": BINDERS.format(assumed="Assumed"),
    "binders-qualified": BINDERS.format(assumed="Logic.Proof.Assumed"),
    "no-binders-bare": FIRST_ORDER.format(assumed="Assumed"),
    "no-binders-qualified": FIRST_ORDER.format(assumed="Logic.Proof.Assumed"),
    "family-bare": FAMILY.format(conj="Conj"),
    "family-qualified": FAMILY.format(conj="Formula.Conj"),
}


def _outcomes(root: str, modules: dict[str, str]) -> dict[str, str]:
    """Each test's outcome in a root module importing others, by title.

    Parameters
    ----------
    root : str
        The root module.
    modules : dict[str, str]
        The modules it may import, by dotted path.

    Returns
    -------
    dict[str, str]
        Each test's status.
    """
    flat = interpret_source(root, loader=MappingLoader(modules))
    expansion = expand_meta(flat.module, module_name="main", file_path="main.qvr")
    checked = check_module(expansion.module, "main.qvr")
    return qvr_outcomes(checked, expansion.module.tests)


@pytest.mark.parametrize("calc", CALCULI.values(), ids=CALCULI.keys())
def test_a_deduction_runs_as_the_root_module(calc: str):
    root = calc + '\ntest "the deduction runs" =\n    expect identity()\n'
    assert _outcomes(root, {}) == {"the deduction runs": "passed"}


@pytest.mark.parametrize("calc", CALCULI.values(), ids=CALCULI.keys())
@pytest.mark.parametrize(
    "root",
    [ROOT_THROUGH_ONE, ROOT_THROUGH_TWO, ROOT_SHADOWING],
    ids=["one-import", "two-imports", "root-shadows"],
)
def test_an_imported_deduction_reads_its_rules_in_its_module(calc: str, root: str):
    """Mutation caught: a rule's constructor compared with the flat name,
    which an imported module's declaration has qualified by the module."""
    outcomes = _outcomes(root, {"pkg.calc": calc, "pkg.middle": MIDDLE})
    assert set(outcomes.values()) == {"passed"}


@pytest.mark.parametrize(
    "calc",
    [CALCULI["family-bare"], CALCULI["family-qualified"]],
    ids=["bare", "qualified"],
)
def test_an_extended_signature_reads_its_rules_in_its_module(calc: str):
    outcomes = _outcomes(ROOT_EXTENDING, {"pkg.calc": calc})
    assert outcomes == {
        "a signature's rule names its own module's constructors": "passed"
    }


def test_another_module_constructor_is_written_through_the_import():
    """A rule in the root names an imported constructor through the import;
    the bare name is not the imported module's to give."""
    root = ROOT_EXTENDING.replace(
        "    extends K.Split\n",
        "    constructor need : K.Formula -> Item\n"
        "    rule split : need(Conj(A, B)) |- need(A)\n",
    )
    with pytest.raises((CompileError, QiecDiagnosticError)) as raised:
        _outcomes(root, {"pkg.calc": CALCULI["family-bare"]})
    assert (
        "'Conj' is written where a pkg.calc:Formula is expected, and "
        "pkg.calc:Formula has no constructor of that name"
    ) in " ".join(str(raised.value).split())
    qualified = root.replace("need(Conj(A, B))", "need(K.Conj(A, B))")
    assert _outcomes(qualified, {"pkg.calc": CALCULI["family-bare"]}) == {
        "a signature's rule names its own module's constructors": "passed"
    }
