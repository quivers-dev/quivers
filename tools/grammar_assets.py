"""Regenerate and verify every asset derived from the QVR grammar.

``grammars/qvr/grammar.js`` is the only authored grammar file. Everything
below is derived from it and must agree with it:

* the generated parser ``grammars/qvr/src/{grammar.json,node-types.json,parser.c}``,
  which ``quivers.dsl`` compiles and loads in a source checkout;
* the packaged copy ``src/quivers/dsl/_grammar_data/grammar.json``;
* the highlight query ``grammars/qvr/queries/highlights.scm``, its Zed copy,
  and the derived vocabularies of the VS Code TextMate grammar;
* the migration snapshot ``grammars/qvr/vcs/parsers/HEAD/source``, which
  ``qvr migrate`` parses the current grammar with, and its pinned hashes
  ``GRAMMAR_ASSETS["HEAD"]`` in ``src/quivers/_grammar_manifest.py``;
* the panproto schema of the working grammar and its pinned commit
  ``SCHEMA_COMMITS["HEAD"]``;
* the compiled ``grammars/qvr/vcs/parsers/HEAD/qvr.dylib`` and the tracked
  VS Code extension archive.

Commands::

    python tools/grammar_assets.py regenerate   # after editing grammar.js
    python tools/grammar_assets.py check        # verify, write nothing
    python tools/grammar_assets.py ritual       # regenerate everything

``regenerate`` writes the first four groups. ``ritual`` also indexes the
working grammar in the schema history (``build_schemas.py --revision HEAD``,
which keeps every released commit id), rebuilds the HEAD parser library,
repackages the VS Code extension, and runs the asset test modules. Both hold
a lock in the git directory, so concurrent runs serialize. The exit status is
0 only when every step and every verification succeeds.
"""

from __future__ import annotations

import argparse
import fcntl
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType

import panproto


ROOT = Path(__file__).resolve().parents[1]
GRAMMAR = ROOT / "grammars" / "qvr"
GENERATED = GRAMMAR / "src"
VCS = GRAMMAR / "vcs"
HEAD_SNAPSHOT = VCS / "parsers" / "HEAD"
PACKAGED_GRAMMAR = ROOT / "src" / "quivers" / "dsl" / "_grammar_data" / "grammar.json"
HIGHLIGHTS = GRAMMAR / "queries" / "highlights.scm"
ZED_HIGHLIGHTS = (
    ROOT / "editors" / "zed-extension-qvr" / "languages" / "qvr" / "highlights.scm"
)
VSCODE = ROOT / "editors" / "vscode-qvr"
MANIFEST = ROOT / "src" / "quivers" / "_grammar_manifest.py"
GRAMMAR_BUILD = ROOT / "src" / "quivers" / "_grammar_build.py"
SNAPSHOT_FILES = (
    "grammar.json",
    "node-types.json",
    "parser.c",
    "scanner.c",
    "tree_sitter/alloc.h",
    "tree_sitter/array.h",
    "tree_sitter/parser.h",
)
ASSET_TESTS = (
    "tests/dsl/test_qiec_grammar_assets.py",
    "tests/cli/test_migrate_chain.py",
    "tests/cli/test_editor_release.py",
    "tests/cli/test_migrate_release_hop.py",
    "tests/cli/test_grammar_gates.py",
)

_SUMMARY = "Regenerate and verify every asset derived from the QVR grammar."


class Report:
    """Collect step outcomes and print them as they happen."""

    def __init__(self) -> None:
        self.failures: list[str] = []

    def ok(self, step: str, detail: str = "") -> None:
        """Record a successful step.

        Parameters
        ----------
        step : str
            The step's name.
        detail : str
            What it established.
        """
        print(f"ok    {step}{': ' + detail if detail else ''}", flush=True)

    def fail(self, step: str, detail: str) -> None:
        """Record a failed step.

        Parameters
        ----------
        step : str
            The step's name.
        detail : str
            Why it failed.
        """
        self.failures.append(step)
        print(f"FAIL  {step}: {detail}", flush=True)

    def note(self, step: str, detail: str) -> None:
        """Record an expected, non-failing condition.

        Parameters
        ----------
        step : str
            The step's name.
        detail : str
            The condition.
        """
        print(f"note  {step}: {detail}", flush=True)


def _run(
    command: list[str],
    *,
    cwd: Path = ROOT,
    env_src: bool = False,
    variables: Mapping[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, **(variables or {})}
    if env_src:
        env["PYTHONPATH"] = str(ROOT / "src")
    return subprocess.run(
        command, cwd=cwd, capture_output=True, text=True, check=False, env=env
    )


def _tail(result: subprocess.CompletedProcess[str], lines: int = 25) -> str:
    text = (result.stdout + result.stderr).strip().splitlines()
    return "\n        ".join(text[-lines:])


@contextmanager
def _asset_lock() -> Iterator[None]:
    """Serialize asset writers in this worktree through a git-dir lock."""
    git_path = subprocess.run(
        ["git", "rev-parse", "--git-path", "grammar-assets.lock"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    lock_path = (ROOT / git_path).resolve()
    with lock_path.open("a+b") as stream:
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"waiting for {lock_path} (another asset run)", flush=True)
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _load_standalone(name: str, path: Path) -> ModuleType:
    """Load a module that imports nothing from the quivers package."""
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------


def _generate_into(
    directory: Path, *, parser: bool
) -> subprocess.CompletedProcess[str]:
    """Generate from a copy of the grammar's inputs into ``directory``."""
    for name in ("grammar.js", "tree-sitter.json", "package.json"):
        shutil.copy2(GRAMMAR / name, directory / name)
    command = ["tree-sitter", "generate"]
    if not parser:
        command.append("--no-parser")
    return _run(command, cwd=directory)


_PARSE_ACTION_LIMIT = 65535
_PARSE_ACTION_ROW = re.compile(r"^  \[(\d+)\] = \{\.entry", re.M)
_GENERATED_FILES = (
    "grammar.json",
    "node-types.json",
    "parser.c",
    "tree_sitter/alloc.h",
    "tree_sitter/array.h",
    "tree_sitter/parser.h",
)


def parse_actions(parser_c: Path) -> int:
    """Return the size of a generated parser's parse-action table.

    tree-sitter refuses to generate a parser whose table exceeds 65535
    entries, so this is the grammar's binding size budget.

    Parameters
    ----------
    parser_c : Path
        A generated ``parser.c``.

    Returns
    -------
    int
        The index of the table's last entry.
    """
    text = parser_c.read_text(encoding="utf-8")
    table = text[text.index("ts_parse_actions[] = {") :]
    table = table[: table.index("\n};")]
    return int(_PARSE_ACTION_ROW.findall(table)[-1])


def report_parse_actions(report: Report, parser_c: Path) -> None:
    """Print the parse-action budget of a generated parser."""
    used = parse_actions(parser_c)
    report.ok(
        "parse-action budget",
        f"{used} of {_PARSE_ACTION_LIMIT} ({_PARSE_ACTION_LIMIT - used} left)",
    )


def generate(report: Report) -> bool:
    """Generate the parser privately, then install it only on success."""
    with tempfile.TemporaryDirectory(prefix="qvr-generate-") as tmp:
        directory = Path(tmp)
        result = _generate_into(directory, parser=True)
        if result.returncode:
            report.fail(
                "tree-sitter generate",
                "nothing was written to grammars/qvr/src:\n        " + _tail(result),
            )
            return False
        for name in _GENERATED_FILES:
            target = GENERATED / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(directory / "src" / name, target)
    report.ok("tree-sitter generate", "src/grammar.json, node-types.json, parser.c")
    report_parse_actions(report, GENERATED / "parser.c")
    return True


def corpus_tests(report: Report) -> None:
    """Run the tree-sitter corpus tests.

    The CLI caches one compiled library per grammar name for the whole
    machine, so another checkout's parser could answer. A cache of its own
    makes the run compile this checkout's.

    Parameters
    ----------
    report : Report
        Where the outcome is recorded.
    """
    with tempfile.TemporaryDirectory() as libraries:
        result = _run(
            ["tree-sitter", "test"],
            cwd=GRAMMAR,
            variables={"TREE_SITTER_LIBDIR": libraries},
        )
    if result.returncode:
        failing = [
            line.strip()
            for line in (result.stdout + result.stderr).splitlines()
            if "✗" in line or line.strip().startswith(("x ", "✗"))
        ]
        report.fail(
            "tree-sitter test",
            "\n        ".join(failing[:40]) if failing else _tail(result),
        )
        return
    report.ok("tree-sitter test")


def sync_packaged_grammar(report: Report) -> None:
    """Copy the generated grammar JSON into the package data."""
    shutil.copyfile(GENERATED / "grammar.json", PACKAGED_GRAMMAR)
    report.ok("packaged grammar.json", str(PACKAGED_GRAMMAR.relative_to(ROOT)))


def highlights(report: Report) -> None:
    """Regenerate the highlight query, its Zed copy, and TextMate vocabularies."""
    result = _run(
        [sys.executable, str(GRAMMAR / "queries" / "_generate.py")], env_src=True
    )
    if result.returncode:
        report.fail(
            "highlight query",
            "queries/_generate.py imports the quivers package and failed:\n        "
            + _tail(result, 8),
        )
        return
    report.ok("highlight query", "highlights.scm, Zed copy, TextMate vocabularies")


def refresh_head_snapshot(report: Report) -> None:
    """Replace the HEAD migration snapshot source with the current grammar."""
    source = HEAD_SNAPSHOT / "source"
    if source.exists():
        shutil.rmtree(source)
    build_parsers.copy_working_grammar(source)
    report.ok("HEAD snapshot source", str(source.relative_to(ROOT)))


# build_parsers imports build_schemas as a sibling script.
sys.path.insert(0, str(VCS))
build_parsers = _load_standalone("build_parsers", VCS / "build_parsers.py")


def _manifest_module() -> ModuleType:
    return _load_standalone("_qvr_grammar_manifest", MANIFEST)


def _head_asset_text(manifest: ModuleType) -> str:
    src = HEAD_SNAPSHOT / "source" / "src"
    sha = manifest._sha256
    return (
        '    "HEAD": GrammarAsset(\n'
        f'        grammar_json_sha256="{sha(src / "grammar.json")}",\n'
        f'        node_types_sha256="{sha(src / "node-types.json")}",\n'
        f'        parser_c_sha256="{sha(src / "parser.c")}",\n'
        f'        compiled_inputs_sha256="{manifest.compiled_inputs_sha256(src)}",\n'
        "    ),\n"
    )


_HEAD_ASSET = re.compile(r'    "HEAD": GrammarAsset\(\n.*?\n    \),\n', re.S)
_HEAD_COMMIT = re.compile(r'(    "HEAD": ")([0-9a-f]{64})(",\n)')


def pin_head_assets(report: Report) -> None:
    """Rewrite ``GRAMMAR_ASSETS["HEAD"]`` from the refreshed snapshot."""
    text = MANIFEST.read_text(encoding="utf-8")
    if len(_HEAD_ASSET.findall(text)) != 1:
        report.fail("manifest HEAD assets", "expected exactly one HEAD GrammarAsset")
        return
    updated = _HEAD_ASSET.sub(lambda _match: _head_asset_text(_manifest_module()), text)
    MANIFEST.write_text(updated, encoding="utf-8")
    report.ok("manifest HEAD assets", "GRAMMAR_ASSETS['HEAD'] rewritten")


def warm_dsl_parser(report: Report) -> None:
    """Compile the parser ``quivers.dsl`` loads, so the first parse is fast."""
    builder = _load_standalone("_qvr_grammar_build", GRAMMAR_BUILD)
    try:
        library = builder._build_shared_lib(GRAMMAR)
    except (OSError, subprocess.CalledProcessError) as error:
        report.fail("DSL parser build", str(error))
        return
    report.ok("DSL parser build", str(library))


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------


def verify_fresh(report: Report, *, parser: bool) -> None:
    """Regenerate into a temporary directory and compare with the tree."""
    names = ["grammar.json", "node-types.json"] + (["parser.c"] if parser else [])
    with tempfile.TemporaryDirectory(prefix="qvr-fresh-") as tmp:
        directory = Path(tmp)
        result = _generate_into(directory, parser=parser)
        if result.returncode:
            report.fail("grammar freshness", _tail(result))
            return
        stale = [
            name
            for name in names
            if (directory / "src" / name).read_bytes()
            != (GENERATED / name).read_bytes()
        ]
    if stale:
        report.fail(
            "grammar freshness",
            "grammar.js does not generate the checked-in "
            + ", ".join(f"src/{name}" for name in stale)
            + "; run `tools/grammar_assets.py regenerate`",
        )
        return
    report.ok("grammar freshness", "grammar.js generates " + ", ".join(names))


def verify_copies(report: Report) -> None:
    """Compare every derived copy with its source."""
    if PACKAGED_GRAMMAR.read_bytes() != (GENERATED / "grammar.json").read_bytes():
        report.fail("packaged grammar.json", "differs from grammars/qvr/src")
    else:
        report.ok("packaged grammar.json matches")
    if ZED_HIGHLIGHTS.read_bytes() != HIGHLIGHTS.read_bytes():
        report.fail("Zed highlights", "differs from grammars/qvr/queries")
    else:
        report.ok("Zed highlights match")
    snapshot = HEAD_SNAPSHOT / "source" / "src"
    stale = [
        name
        for name in SNAPSHOT_FILES
        if not (snapshot / name).is_file()
        or (snapshot / name).read_bytes() != (GENERATED / name).read_bytes()
    ]
    if stale:
        report.fail("HEAD snapshot", "stale: " + ", ".join(stale))
    else:
        report.ok("HEAD snapshot matches grammars/qvr/src")
    manifest = _manifest_module()
    try:
        manifest.verify_snapshot("HEAD", snapshot)
    except ValueError as error:
        report.fail("manifest HEAD assets", str(error))
    else:
        report.ok("manifest HEAD assets match the snapshot")


def verify_highlight_render(report: Report) -> None:
    """Require the highlight query to equal its generator's output."""
    result = _run(
        [
            sys.executable,
            "-c",
            "import importlib.util, pathlib, sys;"
            "p = pathlib.Path('grammars/qvr/queries/_generate.py');"
            "s = importlib.util.spec_from_file_location('g', p);"
            "m = importlib.util.module_from_spec(s); s.loader.exec_module(m);"
            "sys.exit(0 if pathlib.Path('grammars/qvr/queries/highlights.scm')"
            ".read_text(encoding='utf-8') == m.render() else 3)",
        ],
        env_src=True,
    )
    if result.returncode == 3:
        report.fail(
            "highlight query", "stale; run `tools/grammar_assets.py regenerate`"
        )
    elif result.returncode:
        report.fail("highlight query", "generator failed:\n        " + _tail(result, 8))
    else:
        report.ok("highlight query matches its generator")


# ---------------------------------------------------------------------------
# Ritual-only steps
# ---------------------------------------------------------------------------


def build_head_library(report: Report) -> None:
    """Rebuild the HEAD snapshot with ``build_parsers.py`` and its library."""
    before = {
        name: (HEAD_SNAPSHOT / "source" / "src" / name).read_bytes()
        for name in SNAPSHOT_FILES
    }
    try:
        build_parsers.main(["--revision", "HEAD"])
    except subprocess.CalledProcessError as error:
        report.fail("HEAD parser library", f"{error}: {error.stderr!r}")
        return
    changed = [
        name
        for name, content in before.items()
        if (HEAD_SNAPSHOT / "source" / "src" / name).read_bytes() != content
    ]
    if changed:
        report.fail(
            "HEAD parser library",
            "build_parsers.py regenerated different snapshot bytes: "
            + ", ".join(changed),
        )
        return
    library = HEAD_SNAPSHOT / f"qvr{build_parsers._LIB_EXT}"
    builder = _load_standalone("_qvr_grammar_build", GRAMMAR_BUILD)
    try:
        builder._require_target_architectures(library)
    except OSError as error:
        report.fail("HEAD parser library", str(error))
        return
    report.ok("HEAD parser library", str(library.relative_to(ROOT)))


def index_schema(report: Report) -> None:
    """Append the working grammar to the schema history and pin its commit."""
    result = _run(
        [sys.executable, str(VCS / "build_schemas.py"), "--revision", "HEAD"],
        env_src=True,
    )
    if result.returncode:
        report.fail("schema history", _tail(result))
        return
    head = _run(
        [
            sys.executable,
            "-c",
            f"import panproto;print(panproto.Repository.open({str(VCS)!r}).head())",
        ]
    )
    commit = head.stdout.strip()
    if head.returncode or re.fullmatch(r"[0-9a-f]{64}", commit) is None:
        report.fail("schema history", "cannot read the panproto head: " + _tail(head))
        return
    text = MANIFEST.read_text(encoding="utf-8")
    commits_block = text[text.index("SCHEMA_COMMITS") :]
    if len(_HEAD_COMMIT.findall(commits_block)) != 1:
        report.fail("schema history", "expected exactly one HEAD schema commit pin")
        return
    prefix = text[: text.index("SCHEMA_COMMITS")]
    MANIFEST.write_text(
        prefix + _HEAD_COMMIT.sub(rf"\g<1>{commit}\g<3>", commits_block),
        encoding="utf-8",
    )
    report.ok(
        "schema history",
        f"{result.stdout.strip()}; SCHEMA_COMMITS['HEAD'] = {commit[:12]}",
    )


def package_vscode(report: Report) -> None:
    """Rebuild the tracked VS Code archive from its lockfile and sources."""
    for command in (["npm", "ci"], ["npm", "run", "package"]):
        result = _run(command, cwd=VSCODE)
        if result.returncode:
            report.fail(
                "VS Code archive", f"{' '.join(command)}:\n        {_tail(result)}"
            )
            return
    check = _run([sys.executable, "tools/check_editor_release.py", "--full"])
    if check.returncode:
        report.fail("VS Code archive", _tail(check))
        return
    report.ok("VS Code archive", check.stdout.strip())


def zed_pin(report: Report) -> None:
    """Report whether the Zed grammar pin names the current parser."""
    check = _run([sys.executable, "tools/check_editor_release.py", "--grammar-pin"])
    if check.returncode:
        report.note(
            "Zed grammar pin",
            "stale until release preparation points extension.toml at the "
            "merged commit: " + _tail(check, 3),
        )
    else:
        report.ok("Zed grammar pin", check.stdout.strip())


type JsonValue = (
    str | int | float | bool | list[JsonValue] | dict[str, JsonValue] | None
)
"""A value of a schema history entry, as panproto decodes it."""

type HistoryEntry = Mapping[str, JsonValue]
"""One commit of the schema history, as `panproto.Repository.log` lists it."""


def unshipped_store_objects(
    history: Sequence[HistoryEntry],
    pins: Mapping[str, str],
    tracked: frozenset[str],
    objects: str,
) -> list[str]:
    """The pinned commits and reachable objects a clean checkout would lack.

    Parameters
    ----------
    history : sequence of mapping
        The schema history from its head, newest first: each commit's
        ``id``, ``schema_id``, ``migration_id``, and ``data_ids``.
    pins : mapping of str to str
        Each pinned commit by what pins it: a revision of
        ``SCHEMA_COMMITS``, a tag, or a branch.
    tracked : frozenset of str
        The paths git tracks, from the repository root.
    objects : str
        The store's object directory, from the repository root.

    Returns
    -------
    list of str
        One line per pin that names no commit of the history and per
        object of the history whose file git does not track; empty when a
        clean checkout serves every pin.
    """
    problems: list[str] = []
    commits = {str(entry["id"]) for entry in history}
    problems.extend(
        f"{name} pins {commit[:12]}, which is not in the schema history"
        for name, commit in pins.items()
        if commit not in commits
    )
    reached: set[str] = set()
    for entry in history:
        data = entry.get("data_ids")
        values = [entry.get(key) for key in ("id", "schema_id", "migration_id")]
        values.extend(data if isinstance(data, list) else ())
        reached.update(value for value in values if isinstance(value, str) and value)
    problems.extend(
        f"object {item[:12]} of the schema history is not tracked by git: "
        f"{objects}/{item[:2]}/{item[2:]}"
        for item in sorted(reached)
        if f"{objects}/{item[:2]}/{item[2:]}" not in tracked
    )
    return problems


def verify_store_tracked(report: Report) -> None:
    """Fail when a clean checkout lacks an object the schema history needs."""
    repository = panproto.Repository.open(str(VCS))
    pins = {
        **{
            f"SCHEMA_COMMITS[{name!r}]": commit
            for name, commit in _manifest_module().SCHEMA_COMMITS.items()
        },
        **{f"tag {name}": commit for name, commit in repository.list_tags()},
        **{f"branch {name}": commit for name, commit in repository.list_branches()},
    }
    objects = (VCS / ".panproto" / "objects").relative_to(ROOT).as_posix()
    listed = _run(["git", "ls-files", "-z", "--", objects])
    if listed.returncode:
        report.fail("schema store tracked", _tail(listed))
        return
    tracked = frozenset(path for path in listed.stdout.split("\0") if path)
    problems = unshipped_store_objects(repository.log(), pins, tracked, objects)
    if problems:
        report.fail(
            "schema store tracked",
            "\n".join(problems) + "\ncommit the objects with `git add`",
        )
        return
    report.ok("schema store tracked", f"{len(pins)} pins served by tracked objects")


def asset_tests(report: Report) -> None:
    """Run the test modules that pin the grammar assets."""
    result = _run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *ASSET_TESTS],
        env_src=True,
    )
    summary = (result.stdout.strip().splitlines() or ["(no output)"])[-1]
    if result.returncode:
        report.fail("asset tests", _tail(result, 40))
        return
    report.ok("asset tests", summary)


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def _regenerate(report: Report) -> None:
    if not generate(report):
        return
    corpus_tests(report)
    sync_packaged_grammar(report)
    highlights(report)
    refresh_head_snapshot(report)
    pin_head_assets(report)
    warm_dsl_parser(report)
    verify_fresh(report, parser=False)
    verify_copies(report)


def _check(report: Report) -> None:
    verify_fresh(report, parser=True)
    report_parse_actions(report, GENERATED / "parser.c")
    verify_copies(report)
    verify_highlight_render(report)
    verify_store_tracked(report)
    zed_pin(report)


def _ritual(report: Report) -> None:
    _regenerate(report)
    if report.failures:
        return
    build_head_library(report)
    index_schema(report)
    package_vscode(report)
    verify_fresh(report, parser=True)
    verify_copies(report)
    verify_highlight_render(report)
    zed_pin(report)
    asset_tests(report)


_COMMANDS: dict[str, Callable[[Report], None]] = {
    "regenerate": _regenerate,
    "check": _check,
    "ritual": _ritual,
}


def main(argv: list[str] | None = None) -> int:
    """Run one command.

    Parameters
    ----------
    argv : list[str] or None
        Command-line arguments, ``sys.argv[1:]`` by default.

    Returns
    -------
    int
        0 when every step succeeded, 1 otherwise.
    """
    parser = argparse.ArgumentParser(description=_SUMMARY)
    parser.add_argument("command", choices=sorted(_COMMANDS))
    args = parser.parse_args(argv)
    report = Report()
    if args.command == "check":
        _COMMANDS[args.command](report)
    else:
        with _asset_lock():
            _COMMANDS[args.command](report)
    if report.failures:
        print(f"\n{len(report.failures)} step(s) failed: {', '.join(report.failures)}")
        return 1
    print(f"\n{args.command}: every step succeeded")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
