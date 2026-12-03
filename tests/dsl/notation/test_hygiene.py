"""Hygiene by sets of scopes, in both directions.

A binder a notation's template introduces never captures a name the
quotation's author wrote, and a binder the author writes never captures a
name the template introduced. Each test pins the hygienic de Bruijn term
and checks it differs from what textual substitution would give, so a
non-hygienic expansion fails the test.
"""

from __future__ import annotations

import pytest

from quivers.dsl.notation import hygiene
from quivers.dsl.notation.enforest import FillBinder, ParseUse
from quivers.dsl.notation.table import Production
from quivers.dsl.notation.elaborate import notation_program, quote
from quivers.dsl import parse
from tests.dsl.notation._support import LAMBDA_SOURCE, T, V

NOTATIONS = """
notation Tricks for Lambda
    lam : "λ" x ". " M => Lam(x. M)
    app : M " " N [assoc=left] => App(M, N)
    twice : "twice " F => Lam(y. App(F, App(F, y)))
    self : "self " x ". " M => Lam(f. Lam(x. App(f, M)))
    app > twice
    twice > lam
    self = lam
"""

PROGRAM = notation_program(parse(LAMBDA_SOURCE + NOTATIONS).statements, file="t.qvr")
ACTIVE = ("Tricks",)


def _read(text: str):
    return quote(PROGRAM, ACTIVE, text).term()


def test_a_notation_binder_does_not_capture_the_authors_variable() -> None:
    # `twice F` binds `y` itself; the author's `y` is the outer binder.
    hygienic = T("Lam", T("Lam", T("App", V(1), T("App", V(1), V(0)))))
    captured = T("Lam", T("Lam", T("App", V(0), T("App", V(0), V(0)))))
    term = _read("λy. twice y")
    assert term == hygienic
    assert term != captured


def test_the_authors_binder_does_not_capture_a_notation_name() -> None:
    # `self x. M` refers to its own `f`; the author names its binder `f`.
    hygienic = T("Lam", T("Lam", T("App", V(1), V(0))))
    captured = T("Lam", T("Lam", T("App", V(0), V(0))))
    term = _read("self f. f")
    assert term == hygienic
    assert term != captured


def test_a_name_the_author_binds_inside_a_template_hole_stays_the_authors() -> None:
    term = _read("λf. self g. f g")
    assert term == T("Lam", T("Lam", T("Lam", T("App", V(1), T("App", V(2), V(0))))))


def test_names_that_differ_only_by_scope_resolve_independently() -> None:
    # Every binder here is spelled `y`; each reference reaches its own.
    term = _read("λy. twice (λy. y)")
    assert term == T(
        "Lam", T("Lam", T("App", T("Lam", V(0)), T("App", T("Lam", V(0)), V(0))))
    )


def test_without_scopes_the_same_expansion_captures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mutation: give template names the author's scopes and capture happens."""

    def unhygienic(
        self: hygiene._Expander,
        name: str,
        production: Production,
        fills: dict[str, object],
        introduced: tuple[int, int],
        use: ParseUse,
    ) -> hygiene.SyntaxName:
        if name in production.binder_holes:
            fill = fills[name]
            assert isinstance(fill, FillBinder)
            return self.user_name(fill.name)
        return hygiene.SyntaxName(
            text=name, scopes=self.use, line=use.line, col=use.col
        )

    monkeypatch.setattr(hygiene._Expander, "binder_name", unhygienic)
    assert _read("λy. twice y") == T(
        "Lam", T("Lam", T("App", V(0), T("App", V(0), V(0))))
    )
    assert _read("self f. f") == T("Lam", T("Lam", T("App", V(0), V(0))))
