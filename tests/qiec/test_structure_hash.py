"""Content hashes of structure declarations follow meaning, not spelling.

A program's structure term records its declaration as written, which the
runtime decodes. Its parameters, steps, and returns are also elaborated into
the program's entry and computation, so the structure's hash refers to that
elaboration and drops their spelling. These tests pair spellings that
elaborate to identical checked QIEC (which must hash alike) with changes of
meaning anywhere in the declaration (which must not).
"""

from __future__ import annotations

import pytest

from quivers.incremental.identity import IdentityError, check_source
from quivers.qiec.content_hash import ModuleHashes, module_hashes
from quivers.qiec.module import QiecModule
from quivers.qiec.serialization import dumps

PROGRAM = """\
object Row : FinSet _
object Out : Real 1
program regression(x : Real[Fin Row], y : Real[Fin Row]) : Row -> Out
    let b <- sample Normal(loc=0.0, scale=1.0)
    let mu = b * x
    observe y : Row <- Normal(loc=mu, scale=1.0)
    return b
export regression
"""


def checked(source: str) -> QiecModule:
    return check_source(source.encode(), module_name="m", file_path="m.qvr")


def structure(
    result: ModuleHashes, kind: str = "program", name: str = "regression"
) -> str:
    return result.declaration(kind, name).hash  # type: ignore[arg-type]


def core_without_structures(module: QiecModule) -> str:
    return dumps(module.with_(structures=()))


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (
            "x : Real[Fin Row], y : Real[Fin Row]",
            "x : (Real)[Fin Row], y : (Real)[Fin Row]",
        ),
        ("sample Normal(loc=0.0, scale=1.0)", "sample Normal(scale=1.0, loc=0.0)"),
        ("Normal(loc=mu, scale=1.0)", "Normal(scale=1.0, loc=mu)"),
    ],
)
def test_spellings_that_elaborate_alike_hash_alike(old: str, new: str) -> None:
    respelled = PROGRAM.replace(old, new)
    assert respelled != PROGRAM
    before, after = checked(PROGRAM), checked(respelled)
    assert core_without_structures(after) == core_without_structures(before)
    assert before.structures != after.structures
    hashes_before, hashes_after = module_hashes(before), module_hashes(after)
    assert structure(hashes_after) == structure(hashes_before)
    assert structure(hashes_after, "export", "0") == structure(
        hashes_before, "export", "0"
    )
    assert hashes_after.module == hashes_before.module


def test_a_pure_reformat_hashes_alike() -> None:
    reformatted = "# a regression\n" + PROGRAM.replace("\n    ", "\n        ").replace(
        "b * x", "b  *  x"
    ).replace("return b", "return b  # the slope")
    assert module_hashes(checked(reformatted)) == module_hashes(checked(PROGRAM))


def test_a_local_rename_hashes_alike() -> None:
    renamed = PROGRAM.replace("mu", "eta").replace("let b <-", "let slope <-")
    renamed = renamed.replace("b * x", "slope * x").replace("return b", "return slope")
    assert structure(module_hashes(checked(renamed))) == structure(
        module_hashes(checked(PROGRAM))
    )


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("sample Normal(loc=0.0, scale=1.0)", "sample Normal(loc=0.0, scale=2.0)"),
        ("let mu = b * x", "let mu = b + x"),
        ("observe y : Row <- Normal", "observe y : Row <- Cauchy"),
        ("program regression(x", "program regression[n : Nat](x"),
    ],
)
def test_a_change_of_meaning_changes_the_structure_hash(old: str, new: str) -> None:
    changed = PROGRAM.replace(old, new)
    assert changed != PROGRAM
    try:
        module = checked(changed)
    except Exception as error:
        pytest.fail(f"the mutant must check: {error}")
    assert structure(module_hashes(module)) != structure(
        module_hashes(checked(PROGRAM))
    )


VECTOR = """\
object Row : FinSet _
object Out : Real 1
object Wide : Real 3
program regression(x : Real[Fin 3], y : Real[Fin Row]) : Row -> Out
    let b <- sample Normal(loc=0.0, scale=1.0)
    let v = b * x
    observe y : Row <- Normal(loc=b, scale=1.0)
    return v
export regression
"""
"""A program returning a vector of three reals, which ``Real 1`` holds as
three values over a plate and ``Real 3`` as one vector."""


def test_the_codomain_is_hashed_with_the_structure() -> None:
    """Two codomains that both hold the return, read differently, hash apart."""
    other = VECTOR.replace(") : Row -> Out", ") : Row -> Wide")
    first, second = checked(VECTOR), checked(other)
    assert core_without_structures(first) == core_without_structures(second)
    assert structure(module_hashes(first)) != structure(module_hashes(second))


def test_a_codomain_written_as_another_object_of_its_space_hashes_alike() -> None:
    """The codomain's space types the return; the object's name is spelling.

    No other space holds the program's real return, so a codomain of another
    meaning changes the checked program itself, which the core's hash covers.
    """
    source = PROGRAM.replace(
        "object Out : Real 1\n", "object Out : Real 1\nobject Wide : Real 1\n"
    )
    other = source.replace(") : Row -> Out", ") : Row -> Wide")
    first, second = checked(source), checked(other)
    assert core_without_structures(first) == core_without_structures(second)
    assert first.structures != second.structures
    assert structure(module_hashes(first)) == structure(module_hashes(second))


@pytest.mark.parametrize("space", ["Complex 1", "LogWeight"])
def test_a_codomain_of_another_space_does_not_hold_the_return(space: str) -> None:
    source = PROGRAM.replace(
        "object Out : Real 1\n", f"object Out : Real 1\nobject Wide : {space}\n"
    ).replace(") : Row -> Out", ") : Row -> Wide")
    with pytest.raises(
        IdentityError, match=r"\[qiec-program\] program 'regression' returns 'b'"
    ):
        checked(source)


EXPORTED = """\
define first(w : Real, ell : Real) : Real !{} =
    return w + ell

define second(w : Real, ell : Real) : Real !{} =
    return w * ell

export first
"""


def test_renaming_an_exported_computation_keeps_the_export_hash() -> None:
    renamed = EXPORTED.replace("first", "primary")
    before, after = module_hashes(checked(EXPORTED)), module_hashes(checked(renamed))
    assert structure(after, "export", "0") == structure(before, "export", "0")
    assert after.module == before.module


def test_exporting_another_computation_changes_the_export_hash() -> None:
    other = EXPORTED.replace("export first", "export second")
    assert structure(module_hashes(checked(other)), "export", "0") != structure(
        module_hashes(checked(EXPORTED)), "export", "0"
    )


SCAN = """\
object In : Real 2
object Hid : FinSet 2
object State : Real 2

program cell(x_t, h_prev) : In * State -> State
    let m = b * h_prev + x_t
    let s <- sample Normal(loc=m, scale=0.5)
    observe o <- Normal(loc=s, scale=0.3)
    return s

define run_all = scan(cell)

program prog : In -> State
    let b : Hid <- sample Normal(loc=0.0, scale=0.5)
    let c : Hid <- sample Normal(loc=0.0, scale=2.0)
    let h <- apply run_all [b]
    return h
export prog
"""


def test_renaming_a_scan_cells_label_with_the_binding_it_reads_keeps_hashes() -> None:
    renamed = (
        SCAN.replace("let b : Hid", "let w : Hid")
        .replace("b * h_prev", "w * h_prev")
        .replace("[b]", "[w]")
    )
    assert module_hashes(checked(renamed)).module == module_hashes(checked(SCAN)).module


def test_renaming_a_scanning_programs_local_alone_keeps_hashes() -> None:
    renamed = SCAN.replace("let b : Hid", "let w : Hid").replace("[b]", "[b = w]")
    assert module_hashes(checked(renamed)).module == module_hashes(checked(SCAN)).module


def test_binding_a_label_to_another_local_changes_hashes() -> None:
    retargeted = SCAN.replace("[b]", "[b = c]")
    before, after = module_hashes(checked(SCAN)), module_hashes(checked(retargeted))
    assert after.module != before.module
    assert after.declaration("computation", "prog").hash != (
        before.declaration("computation", "prog").hash
    )


FANNED = """\
object Val : Real 1

program cell(u_t, h_prev) : Val * Val -> Val
    let m = 0.8 * h_prev + u_t
    let f <- sample Normal(loc=m, scale=0.5)
    return f

program back(u_t, h_prev) : Val * Val -> Val
    let n = 0.6 * h_prev - u_t
    let b <- sample Normal(loc=n, scale=0.5)
    return b

define both = fan(scan(cell, outputs=all), scan(back, outputs=all, reverse=true))

program prog : Val -> Val
    let pairs <- apply both
    return pairs
export prog
"""

FANNED_CELL = FANNED.split("\n\n")[1]


@pytest.mark.parametrize("name", ["u_t", "h_prev"])
def test_renaming_one_cells_domain_parameter_keeps_hashes(name: str) -> None:
    renamed = FANNED.replace(FANNED_CELL, FANNED_CELL.replace(name, "zz"))
    assert renamed != FANNED
    before, after = module_hashes(checked(FANNED)), module_hashes(checked(renamed))
    assert structure(after, "define", "both") == structure(before, "define", "both")
    assert after.module == before.module


def test_swapping_a_cells_domain_parameters_changes_hashes() -> None:
    swapped = FANNED.replace(
        FANNED_CELL, FANNED_CELL.replace("0.8 * h_prev + u_t", "0.8 * u_t + h_prev")
    )
    assert swapped != FANNED
    assert (
        module_hashes(checked(swapped)).module != module_hashes(checked(FANNED)).module
    )


INDEXED = """\
index Nat = Z | S(Nat)

family Vec[A : Type](n : Nat) : Type
    constructor Nil : Vec[A](Z)
    constructor Cons[m : Nat] : A, Vec[A](m) -> Vec[A](S(m))

define length[A : Type, n : Nat](xs : Vec[A](n)) : Int !{} =
    case xs motive (m : Nat) => Int
        Nil =>
            return 0
        Cons[k](head, tail) =>
            let rest <- length[A, k](tail)
            return 1 + rest
"""


def test_a_motive_binder_named_like_a_constructor_binder_renames_freely() -> None:
    renamed = INDEXED.replace("motive (m : Nat)", "motive (j : Nat)")
    assert (
        module_hashes(checked(renamed)).module == module_hashes(checked(INDEXED)).module
    )


def test_a_branch_skolem_is_distinguished_by_its_identity() -> None:
    other = INDEXED.replace("return 1 + rest", "return 2 + rest")
    assert (
        module_hashes(checked(other)).module != module_hashes(checked(INDEXED)).module
    )


LABELED = """\
syntax Typed
    sorts
        Term : object
        Type : object [dim=4]
        Name : data   [dim=4, vocab=["a", "b"]]
    constructors
        Base  : Name -> Type
        Const : Name -> Term
    constructors
        Lam : (ty : Type), (other : Type), (x : Term : ty).Term -> Term
"""


def test_renaming_an_argument_label_with_its_annotation_keeps_hashes() -> None:
    renamed = LABELED.replace("(ty : Type)", "(tz : Type)").replace(
        "Term : ty)", "Term : tz)"
    )
    before, after = module_hashes(checked(LABELED)), module_hashes(checked(renamed))
    assert structure(after, "syntax", "Typed") == structure(before, "syntax", "Typed")
    assert after.module == before.module


def test_annotating_by_another_label_changes_hashes() -> None:
    other = LABELED.replace("Term : ty)", "Term : other)")
    before, after = module_hashes(checked(LABELED)), module_hashes(checked(other))
    assert structure(after, "syntax", "Typed") != structure(before, "syntax", "Typed")
    assert after.module != before.module
