"""Completion engine tests.

Exercises every source the completer fans out to:

- Meta-commands (`:` prefix).
- Env-derived names (objects, spaces, morphisms, rules).
- Grammar-keyword and builtin-function/type catalogues.
- File-system path completion for `:load`.

The TUI, LSP completion handler, Jupyter kernel, and prompt-toolkit
fallback share this engine.
"""

from __future__ import annotations

from pathlib import Path

from quivers.cli.repl_complete import (
    Completion,
    all_completions,
    public_meta_commands,
)
from quivers.cli.repl_session import ReplSession, _META_COMMANDS


SOURCE = """\
object Alpha : FinSet 3
object Beta : FinSet 4
morphism f : Alpha -> Beta [role=parameter]
"""


def _session() -> ReplSession:
    s = ReplSession()
    r = s.dispatch(SOURCE)
    assert r.ok, r.diagnostics
    return s


def test_meta_commands_prefix() -> None:
    cs = all_completions(_session(), ":lo")
    labels = [c.text for c in cs]
    assert ":load" in labels


def test_observation_options_follow_the_executor_role_registry() -> None:
    from quivers._observation import EVENT_OPTIONS

    session = _session()
    for name, (_, carrier) in EVENT_OPTIONS.items():
        candidates = [c for c in all_completions(session, name) if c.text == name + "="]
        assert len(candidates) == 1
        assert candidates[0].kind == "option"
        assert carrier in candidates[0].detail


def test_meta_commands_full_list_for_colon() -> None:
    cs = all_completions(_session(), ":")
    labels = [c.text for c in cs]
    # Every primary command should show up.
    for cmd in (":load", ":type", ":info", ":browse", ":help"):
        assert cmd in labels


def test_public_meta_commands_cover_dispatch_without_aliases() -> None:
    names = public_meta_commands()
    handlers = [_META_COMMANDS[name] for name in names]

    assert len(handlers) == len(set(handlers))
    assert set(handlers) == set(_META_COMMANDS.values())
    assert {"graph", "plate", "where", "effects", "shape"} <= set(names)
    assert {"save", "watch", "unwatch"} <= set(names)
    assert {"l", "p", "g", "s", "w", "q", "exit"}.isdisjoint(names)


def test_env_completions_pull_objects_and_morphisms() -> None:
    cs = all_completions(_session(), "A")
    texts = [c.text for c in cs]
    assert "Alpha" in texts


def test_env_completions_include_morphism() -> None:
    cs = all_completions(_session(), "f")
    texts = [c.text for c in cs]
    assert "f" in texts


def test_env_completions_carry_namespace_detail() -> None:
    cs = all_completions(_session(), "Alpha")
    matched = [c for c in cs if c.text == "Alpha"]
    assert matched
    assert matched[0].detail == "object"


def test_keyword_completions() -> None:
    cs = all_completions(_session(), "morp")
    texts = {c.text for c in cs}
    assert "morphism" in texts


def test_builtin_function_completion() -> None:
    cs = all_completions(_session(), "char")
    texts = {c.text for c in cs}
    assert "chart_fold" in texts


def test_static_index_completion_is_distinguished_from_runtime_builtins() -> None:
    from quivers.dsl.pure_builtins import PURE_BUILTINS

    matches = [
        c for c in all_completions(ReplSession(), "nat_a") if c.text == "nat_add"
    ]
    assert len(matches) == 1
    assert matches[0].kind == "function"
    assert matches[0].detail == "static Nat addition"
    assert "nat_add" not in PURE_BUILTINS


def test_builtin_type_completion() -> None:
    cs = all_completions(_session(), "Fin")
    texts = {c.text for c in cs}
    assert "FinSet" in texts


def test_path_completion_for_load(tmp_path: Path) -> None:
    target = tmp_path / "demo.qvr"
    target.write_text("")
    cs = all_completions(_session(), str(tmp_path / "de"))
    texts = {c.text for c in cs}
    assert any(t.endswith("demo.qvr") for t in texts)


def test_empty_prefix_returns_meta_commands_only() -> None:
    cs = all_completions(_session(), "")
    # Empty prefix avoids the keyword fan-out (would otherwise dump
    # every grammar keyword). Allow env entries through but don't
    # demand them.
    for c in cs:
        assert c.kind in {"command", "env", "path"}


def test_completion_model_is_hashable() -> None:
    """Equal immutable completion records have the same set membership."""
    c = Completion(text="foo", kind="env", detail="object")
    assert Completion(text="foo", kind="env", detail="object") in {c}


def test_no_completions_for_nonexistent_prefix() -> None:
    cs = all_completions(_session(), "zzzqqq_unknown")
    assert all(c.kind == "path" for c in cs) or not cs


def test_meta_command_short_alias_completes() -> None:
    cs = all_completions(_session(), ":l")
    texts = [c.text for c in cs]
    assert ":load" in texts


def test_session_with_no_loaded_module_returns_meta_only() -> None:
    cs = all_completions(ReplSession(), ":lo")
    assert any(c.text == ":load" for c in cs)


def test_load_command_completes_its_path_argument(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "model.qvr").write_text("object X : FinSet 2\n")
    assert any(
        c.text == ":load model.qvr" for c in all_completions(ReplSession(), ":load mod")
    )


def test_evidence_command_completes_its_path_argument(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "report.qmd").touch()
    (tmp_path / "results.qvr.md").touch()
    matches = all_completions(ReplSession(), ":evidence re")
    assert {match.text for match in matches} == {
        ":evidence report.qmd",
        ":evidence results.qvr.md",
    }


def test_all_interactive_frontends_retain_command_arguments() -> None:
    from quivers.cli.repl_complete import _completion_prefix
    from quivers.cli.repl_tui import _word_prefix
    from quivers.kernel.quivers_kernel import _prefix_at

    for source in (":load ./mod", ":transpile sta", ":evidence ./rep"):
        for prefix in (_completion_prefix, _word_prefix, _prefix_at):
            assert prefix(source, len(source)) == source
