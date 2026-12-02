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

from quivers.incremental.identity import check_source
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
        ("object Out : Real 1", "object Out : Real 2"),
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


def test_the_codomain_is_hashed_with_the_structure() -> None:
    source = PROGRAM.replace(
        "object Out : Real 1\n", "object Out : Real 1\nobject Wide : Real 3\n"
    )
    other = source.replace(") : Row -> Out", ") : Row -> Wide")
    first, second = checked(source), checked(other)
    assert core_without_structures(first) == core_without_structures(second)
    assert structure(module_hashes(first)) != structure(module_hashes(second))
