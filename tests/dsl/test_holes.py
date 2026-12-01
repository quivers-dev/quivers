"""Mixin linking: a package with a hole checks once and links to each filling.

A package declares ``hole Worlds : WorldModel``; its modules import
``Worlds`` like a module. The package checks with the hole abstract, a
``link`` (or the ``links`` a caller gives graph loading) fills it, and each
module that needs the hole is instantiated once per filling. The results
equal those of the same code written as an explicit functor, a filling that
does not match the signature is refused naming the item, and recursive
links are accepted only when no declaration depends on itself across
modules.
"""

from __future__ import annotations

import pytest
import torch

from quivers.dsl import check_module_language, loads
from quivers.dsl.compiler import Compiler
from quivers.dsl.modules import (
    HoleModule,
    MappingLoader,
    ModuleError,
    interpret_source,
)
from quivers.qiec.entries import invoke_entry

SIGNATURES = """export signature WorldModel
    define weight(n : Int) : Real !{}
    define bias() : Real !{}

hole Worlds : WorldModel
"""

DISCOURSE = """import sigs
import Worlds

export define score(n : Int) : Real !{} =
    let w <- Worlds.weight(n)
    let b <- Worlds.bias()
    return w * 2.0 + b
"""

READOUT = """import Worlds
import discourse

export define report(n : Int) : Real !{} =
    let s <- discourse.score(n)
    let w <- Worlds.weight(n)
    return s - w
"""

BOOLEAN = """export define weight(n : Int) : Real !{} =
    return 1.0

export define bias() : Real !{} =
    return 0.25
"""

GRADED = """export define weight(n : Int) : Real !{} =
    let x = n * 1.0
    return x / 10.0

export define bias() : Real !{} =
    return -1.0
"""

PACKAGE = {
    "sigs": SIGNATURES,
    "discourse": DISCOURSE,
    "readout": READOUT,
    "worlds.boolean": BOOLEAN,
    "worlds.graded": GRADED,
}

EXPERIMENT = """import discourse
import readout
{link}
define run(n : Int) : Real !{{}} =
    let s <- discourse.score(n)
    let r <- readout.report(n)
    return s + r
"""


def _flat(link: str = "", *, links: dict[str, str] | None = None, package=None):
    return interpret_source(
        EXPERIMENT.format(link=link),
        loader=MappingLoader(package or PACKAGE),
        links=links,
    )


def _run(flat, n: int) -> float:
    check_module_language(flat)
    module = Compiler(flat.module, module_name="main").qiec_module
    assert module is not None
    return _number(invoke_entry(module, "run", (n,)).value)


def _number(value: object) -> float:
    assert isinstance(value, int | float | torch.Tensor)
    return float(value)


def test_a_package_with_a_hole_checks_without_a_filling() -> None:
    flat = _flat()
    assert flat.unfilled == (HoleModule(path=("Worlds",)),)
    assert flat.checking is not None
    names = {getattr(statement, "name", "") for statement in flat.checking.statements}
    assert "?Worlds:weight" in names and "?Worlds:bias" in names
    check_module_language(flat)
    with pytest.raises(ModuleError, match="needs holes no link fills: Worlds"):
        loads(EXPERIMENT.format(link=""), modules=PACKAGE)


def test_checking_without_a_filling_still_checks_against_the_signature() -> None:
    broken = {
        **PACKAGE,
        "discourse": DISCOURSE.replace("Worlds.weight(n)", 'Worlds.weight("n")'),
    }
    flat = _flat(package=broken)
    with pytest.raises(Exception, match="weight|String|Int"):
        check_module_language(flat)


def test_each_filling_links_each_module_once() -> None:
    flat = _flat("link Worlds = worlds.boolean\n")
    names = [getattr(statement, "name", "") for statement in flat.module.statements]
    assert names.count("discourse(worlds.boolean):score") == 1
    assert "readout(worlds.boolean):report" in names
    assert "worlds.boolean:weight" in names
    assert "run" in names
    assert flat.unfilled == ()


@pytest.mark.parametrize(
    ("filler", "expected"), [("worlds.boolean", 3.5), ("worlds.graded", -1.1)]
)
def test_two_fillings_give_their_own_results(filler: str, expected: float) -> None:
    flat = _flat(f"link Worlds = {filler}\n")
    assert _run(flat, 3) == pytest.approx(expected, abs=1e-12)
    harness = _flat(links={"Worlds": filler})
    assert _run(harness, 3) == pytest.approx(expected, abs=1e-12)


FUNCTOR = """import sigs
import worlds.boolean as B
import worlds.graded as G

module Discourse(W : sigs.WorldModel)
    export define score(n : Int) : Real !{} =
        let w <- W.weight(n)
        let b <- W.bias()
        return w * 2.0 + b

module Readout(W : sigs.WorldModel)
    module D = Discourse(W)
    export define report(n : Int) : Real !{} =
        let s <- D.score(n)
        let w <- W.weight(n)
        return s - w

module DB = Discourse(B)
module RB = Readout(B)
module DG = Discourse(G)
module RG = Readout(G)

define run_boolean(n : Int) : Real !{} =
    let s <- DB.score(n)
    let r <- RB.report(n)
    return s + r

define run_graded(n : Int) : Real !{} =
    let s <- DG.score(n)
    let r <- RG.report(n)
    return s + r
"""


def test_each_filling_equals_its_explicit_functor_application() -> None:
    package = {**PACKAGE, "sigs": SIGNATURES.replace("hole Worlds : WorldModel\n", "")}
    flat = interpret_source(FUNCTOR, loader=MappingLoader(package))
    check_module_language(flat)
    module = Compiler(flat.module, module_name="main").qiec_module
    assert module is not None
    for n in (0, 3, 7):
        explicit = {
            name: _number(invoke_entry(module, name, (n,)).value)
            for name in ("run_boolean", "run_graded")
        }
        assert _run(_flat("link Worlds = worlds.boolean\n"), n) == pytest.approx(
            explicit["run_boolean"], abs=1e-12
        )
        assert _run(_flat("link Worlds = worlds.graded\n"), n) == pytest.approx(
            explicit["run_graded"], abs=1e-12
        )


def test_a_filling_missing_an_item_is_refused_naming_it() -> None:
    package = {
        **PACKAGE,
        "worlds.partial": "export define weight(n : Int) : Real !{} =\n    return 1.0\n",
    }
    with pytest.raises(ModuleError, match="bias") as caught:
        _flat("link Worlds = worlds.partial\n", package=package)
    assert caught.value.code == "signature-mismatch"


def test_a_filling_with_a_mistyped_item_is_refused_naming_it() -> None:
    package = {
        **PACKAGE,
        "worlds.mistyped": BOOLEAN.replace(
            "define bias() : Real !{} =\n    return 0.25",
            "define bias() : Bool !{} =\n    return true",
        ),
    }
    flat = _flat("link Worlds = worlds.mistyped\n", package=package)
    with pytest.raises(ModuleError, match="bias") as caught:
        check_module_language(flat)
    assert caught.value.code == "signature-mismatch"


@pytest.mark.parametrize(
    ("link", "code", "message"),
    [
        ("link Wrolds = worlds.boolean\n", "link-unknown-hole", "Wrolds is not a hole"),
        (
            "link Worlds = worlds.boolean\nlink Worlds = worlds.graded\n",
            "link-conflict",
            "linked to worlds.boolean and to worlds.graded",
        ),
        ("link Worlds = Worlds\n", "link-unknown-hole", "is a hole"),
    ],
)
def test_malformed_links_are_refused(link: str, code: str, message: str) -> None:
    with pytest.raises(ModuleError, match=message) as caught:
        _flat(link)
    assert caught.value.code == code


def test_a_hole_with_two_signatures_is_refused() -> None:
    package = {
        **PACKAGE,
        "sigs": SIGNATURES
        + "\nexport signature Other\n    define weight(n : Int) : Real !{}\n",
        "readout": "import sigs\nhole Worlds : sigs.Other\n" + READOUT,
    }
    with pytest.raises(ModuleError, match="declared with signature") as caught:
        _flat("link Worlds = worlds.boolean\n", package=package)
    assert caught.value.code == "hole-conflict"


def test_a_hole_whose_signature_is_not_found_is_refused() -> None:
    package = {
        **PACKAGE,
        "sigs": SIGNATURES.replace(
            "hole Worlds : WorldModel", "hole Worlds : WorldModle"
        ),
    }
    with pytest.raises(ModuleError, match="WorldModle") as caught:
        _flat(package=package)
    assert caught.value.code == "hole-signature"


LEXICON_SIGNATURES = """export signature WorldModel
    define weight(n : Int) : Real !{}

export signature Lexicon
    define base() : Real !{}
    define scaled(n : Int) : Real !{}

hole Worlds : WorldModel
hole Lex : Lexicon
"""

RECURSIVE_WORLDS = """import Lex

export define weight(n : Int) : Real !{} =
    let b <- Lex.base()
    return b * 3.0
"""

WELL_FOUNDED_LEXICON = """import Worlds

export define base() : Real !{} =
    return 0.5

export define scaled(n : Int) : Real !{} =
    let w <- Worlds.weight(n)
    return w + 1.0
"""

ILL_FOUNDED_LEXICON = """import Worlds

export define base() : Real !{} =
    let w <- Worlds.weight(0)
    return w

export define scaled(n : Int) : Real !{} =
    return 1.0
"""

RECURSIVE_EXPERIMENT = """import sigs
import Lex
link Worlds = worlds.recursive
link Lex = lexicon.core

define run(n : Int) : Real !{} =
    let s <- Lex.scaled(n)
    return s
"""


def test_a_well_founded_recursive_link_is_accepted_and_runs() -> None:
    package = {
        "sigs": LEXICON_SIGNATURES,
        "worlds.recursive": RECURSIVE_WORLDS,
        "lexicon.core": WELL_FOUNDED_LEXICON,
    }
    flat = interpret_source(RECURSIVE_EXPERIMENT, loader=MappingLoader(package))
    assert _run(flat, 2) == pytest.approx(0.5 * 3.0 + 1.0)
    names = [getattr(statement, "name", "") for statement in flat.module.statements]
    assert "worlds.recursive(lexicon.core,worlds.recursive):weight" in names
    assert "lexicon.core(lexicon.core,worlds.recursive):scaled" in names


def test_a_recursive_link_that_is_not_well_founded_is_refused_with_its_cycle() -> None:
    package = {
        "sigs": LEXICON_SIGNATURES,
        "worlds.recursive": RECURSIVE_WORLDS,
        "lexicon.core": ILL_FOUNDED_LEXICON,
    }
    with pytest.raises(ModuleError) as caught:
        interpret_source(RECURSIVE_EXPERIMENT, loader=MappingLoader(package))
    assert caught.value.code == "link-recursion"
    message = str(caught.value)
    assert (
        "lexicon.core.base -> worlds.recursive.weight -> lexicon.core.base" in message
    )
    assert "through the holes Lex, Worlds" in message
