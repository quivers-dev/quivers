"""Command-line entry points for quivers.

The `main` function is registered as the ``qvr`` console script
in ``pyproject.toml``.

Subcommands:

- ``qvr check MODULES...``: load, resolve, and compile every supplied
  ``.qvr`` file or dotted module path with the modules it imports,
  emitting structured diagnostics. Exits 0 on full success, non-zero
  when any module produces an error.
- ``qvr migrate --from VER --to VER PATHS...``: lower ``.qvr``
  source files from one tagged grammar revision to another, via
  panproto migrations composed from the in-tree
  ``grammars/qvr/vcs`` chain.
- ``qvr run MODULE[:ENTRY] [ENTRY] [ARGS...]``: execute one checked QIEC
  computation or program of a file or a module path
  (``qvr run pkg.experiments.boolean:fit``) with JSON value arguments and
  an explicit runtime configuration.
- ``qvr doc MODULES...``: render each module's public interface.
- ``qvr test PATHS...``: run the ``test``, ``property`` and ``example``
  declarations of ``.qvr`` modules and packages; ``--mutate`` reports the
  mutants of a module's code that its tests do not reject.
- ``qvr hash FILES...``: print the content hash of every checked
  declaration, each statement's source hash, and the file's digests;
  ``--check-migrations`` checks that every syntactic migration hop
  preserves every core hash.
- ``qvr cache {info,list,clear,prune,limit}``: inspect and manage the
  project's persistent cache of checked modules, fits, and runs.
- ``qvr ci {layout,source,require-main-ci,plan,publish,verify}``: check a
  package repository and publish its releases from CI, driven by
  ``.github/qvr-ci.toml``.
- ``qvr provenance {move,derive,publish,workspace,endorse,revoke,attest,verify,show}``:
  claim, endorse, verify, and show moves and derivations of packages.

Output format: human-readable by default, structured JSON when
``--json`` is supplied. Each diagnostic carries:

- ``file``: source path,
- ``line``, ``col``: 1-indexed source location,
- ``severity``: ``"error"``, ``"warning"``, or ``"note"``,
- ``code``: stable diagnostic code (``parse``, ``compile``,
  ``effect_constraint``, ``residuated_constraint``),
- ``message``: human-readable description.

The Python surface beside `main` is the tooling the subcommands share:
`check_file` and `CheckDiagnostic` for checking, and `ReplSession`
with its completion, highlighting, and front-end helpers for driving
a REPL session from Python. `run_tui` binds lazily because its
Textual front end is an optional dependency.
"""

from __future__ import annotations

import argparse

from quivers import __version__
import importlib
import sys
from collections.abc import Sequence
from typing import TYPE_CHECKING, Callable

from quivers.cli.check import CheckDiagnostic, CheckSeverity, check_file, hole_notes
from quivers.cli.check import main as check_main
from quivers.cli._targets import search_roots
from quivers.qiec.invariants import InternalInvariantError
from quivers.cli._package_parsers import add_package_parsers
from quivers.cli._ci_parsers import add_ci_parser
from quivers.cli._provenance_parsers import add_provenance_parser
from quivers.cli._experiment_parsers import add_experiment_parser, add_weave_parser
from quivers.cli.repl_complete import (
    Completion,
    all_completions,
    public_meta_commands,
)
from quivers.cli.repl_highlight import (
    SEMANTIC_TOKEN_MODIFIERS,
    SEMANTIC_TOKEN_TYPES,
    STYLE_TABLE,
    Span,
    to_pygments_pairs,
    to_rich_text,
    to_semantic_token_data,
    to_semantic_token_legend,
    tokenize,
)
from quivers.cli.repl_prompt import run_plain
from quivers.cli.repl_session import (
    Diagnostic,
    ReplResponse,
    ReplSession,
    SessionOptions,
    render_qiec_signature,
    render_signature,
)

if TYPE_CHECKING:
    from quivers.cli.repl_tui import run_tui


def __getattr__(name: str) -> Callable[[ReplSession], int]:
    """Bind the re-exports whose modules need optional dependencies.

    Importing `run_tui` loads Textual, which only the ``repl`` extra
    installs, so the package binds it on first access rather than at
    import time.

    Parameters
    ----------
    name : str
        The attribute being looked up.

    Returns
    -------
    Callable[[ReplSession], int]
        The lazily bound front end.

    Raises
    ------
    AttributeError
        When ``name`` is not a lazily bound re-export.
    """
    if name == "run_tui":
        repl_tui = importlib.import_module("quivers.cli.repl_tui")
        return repl_tui.run_tui
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


_COMMAND_MODULES: dict[str, str] = {
    "repl": "quivers.cli.repl",
    "run": "quivers.cli.run",
    "lsp": "quivers.cli.lsp",
    "migrate": "quivers.cli.migrate",
    "kernel": "quivers.kernel.install",
    "compile": "quivers.cli.compile",
    "transpile": "quivers.cli.transpile",
    "doc": "quivers.cli.doc",
    "test": "quivers.cli.test",
    "hash": "quivers.cli.hash",
    "cache": "quivers.cli.cache",
    "experiment": "quivers.cli.experiment",
    "weave": "quivers.cli.weave",
    "ci": "quivers.cli.ci",
    "provenance": "quivers.cli.provenance",
    "add": "quivers.cli.packages",
    "remove": "quivers.cli.packages",
    "docs": "quivers.cli.packages",
    "init": "quivers.cli.packages",
    "info": "quivers.cli.packages",
    "logout": "quivers.cli.packages",
    "whoami": "quivers.cli.packages",
    "login": "quivers.cli.packages",
    "new": "quivers.cli.packages",
    "search": "quivers.cli.packages",
    "update": "quivers.cli.packages",
    "yank": "quivers.cli.packages",
    "lock": "quivers.cli.packages",
    "fetch": "quivers.cli.packages",
    "tree": "quivers.cli.packages",
    "why": "quivers.cli.packages",
    "build": "quivers.cli.packages",
    "bump": "quivers.cli.packages",
    "publish": "quivers.cli.packages",
    "metadata": "quivers.cli.packages",
    "publish-workspace": "quivers.cli.packages",
    "grant": "quivers.cli.packages",
    "request-grant": "quivers.cli.packages",
    "notify-grants": "quivers.cli.packages",
}


def build_parser() -> argparse.ArgumentParser:
    """The ``qvr`` command line's parser, every subcommand included.

    Returns
    -------
    argparse.ArgumentParser
        The parser; its subcommand is ``cmd``.
    """
    parser = argparse.ArgumentParser(prog="qvr", description=__doc__)
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    check = sub.add_parser(
        "check",
        help="Parse + compile .qvr files and report diagnostics.",
    )
    check.add_argument(
        "files",
        nargs="+",
        help=".qvr files or dotted module paths (resolved below --root).",
    )
    check.add_argument(
        "--root",
        action="append",
        default=None,
        metavar="DIR",
        help=(
            "A directory module paths are relative to; repeatable. A file's "
            "own directory, or the working directory for a module path, by "
            "default."
        ),
    )
    check.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON diagnostics on stdout.",
    )
    check.add_argument(
        "--target",
        default=None,
        help="Also diagnose the features this transpile target lacks.",
    )
    check.add_argument(
        "--no-cache",
        action="store_true",
        help="Lower every program afresh rather than read a kept lowering.",
    )

    repl = sub.add_parser(
        "repl",
        help="Start an interactive type-exploration REPL.",
    )
    repl.add_argument(
        "file",
        nargs="?",
        default=None,
        help="Optional .qvr file to :load on startup.",
    )
    repl.add_argument(
        "--plain",
        action="store_true",
        help="Use the prompt_toolkit single-line front end instead of the TUI.",
    )
    repl.add_argument(
        "--target",
        default=None,
        metavar="TARGET",
        help=(
            "Report this transpile target's capability diagnostics on :load "
            "and :reload, as `qvr check --target` does."
        ),
    )

    run = sub.add_parser(
        "run",
        help="Execute one entry point: a `define` computation or a `program`.",
    )
    run.add_argument(
        "file",
        help=(
            "The .qvr file or dotted module path, optionally followed by "
            ":ENTRY (pkg.experiments.boolean:fit)."
        ),
    )
    run.add_argument(
        "--root",
        action="append",
        default=None,
        metavar="DIR",
        help="A directory module paths are relative to; repeatable.",
    )
    run.add_argument(
        "computation",
        nargs="?",
        default=None,
        help=(
            "Entry point to execute: a `define` computation or a `program`. "
            "Omit it, or pass --list, to list the file's entry points."
        ),
    )
    run.add_argument(
        "arguments",
        nargs="*",
        help="Value arguments as JSON literals, in declaration order.",
    )
    run.add_argument(
        "--list",
        action="store_true",
        help="List the file's entry points with their signatures and exit.",
    )
    run.add_argument(
        "--static",
        action="append",
        default=[],
        metavar="NAME=TERM",
        help="Closed static specialization; repeat once per telescope binder.",
    )
    run.add_argument(
        "--data",
        action="append",
        default=[],
        metavar="NAME=JSON",
        help=(
            "A program parameter by name (its data, an observation, an "
            "index map, or a scalar); repeatable."
        ),
    )
    run.add_argument(
        "--site",
        action="append",
        default=[],
        metavar="NAME=JSON",
        help=(
            "Condition a program's sample site on a value; every other site "
            "is drawn. NAME is a site of the program or a path pattern over "
            "site addresses, such as 'Discourse(*).fit.prior'. Repeatable."
        ),
    )
    run.add_argument(
        "--replay",
        default=None,
        metavar="RECORD",
        help=(
            "Condition a program on the site values of a run record written "
            "by `qvr run --json`, matched to the program's sites by identity, "
            "so a record survives renamed modules, declarations, and sites."
        ),
    )
    run.add_argument(
        "--seed",
        type=int,
        default=None,
        metavar="N",
        help="Seed the reference generator a program run draws with.",
    )
    run.add_argument(
        "--cache",
        action="store_true",
        help=(
            "Reuse a stored run with the same entry hash, arguments, data, "
            "sites, options, seed, and engine from the project cache, or "
            "store this one; requires --seed."
        ),
    )
    run.add_argument(
        "--runtime",
        default=None,
        metavar="FILE.json",
        help="Explicit JSON runtime-provider configuration.",
    )
    run.add_argument(
        "--fuel",
        type=int,
        default=None,
        metavar="STEPS",
        help=(
            "Stop after this many evaluation steps with a qiec-run-fuel "
            "diagnostic; recursion may otherwise run forever."
        ),
    )
    run.add_argument(
        "--exact",
        action="store_true",
        help=(
            "Compute a computation's reals exactly, as rationals; an operation "
            "the rationals are not closed under (exp, log, sqrt, ...) is refused."
        ),
    )
    run.add_argument(
        "--holes",
        action="store_true",
        help=(
            "Run a computation of a module with typed holes on the reference "
            "machine: a result that needs a hole's value is reported as "
            "indeterminate. Without it, a module with holes is refused."
        ),
    )
    run.add_argument(
        "--trace",
        action="store_true",
        help="Write stable execution trace events to stderr.",
    )
    run.add_argument(
        "--json",
        action="store_true",
        help="Emit the result, diagnostics, and trace as JSON.",
    )

    lsp = sub.add_parser(
        "lsp",
        help="Run the QVR Language Server (LSP 3.17 over stdio).",
    )
    lsp.add_argument(
        "--tcp",
        type=int,
        default=None,
        metavar="PORT",
        help="Bind to TCP port instead of stdio.",
    )
    lsp.add_argument(
        "--target",
        default=None,
        help="Diagnose the features this transpile target lacks.",
    )

    migrate = sub.add_parser(
        "migrate",
        help="Migrate .qvr files and the QVR blocks of Markdown files between "
        "grammar revisions.",
    )
    migrate.add_argument(
        "--from",
        dest="from_ref",
        default=None,
        help="Source grammar revision (git tag or commit id). Required for grammar revision migrations.",
    )
    migrate.add_argument(
        "--to",
        dest="to_ref",
        action="append",
        default=None,
        help="Target grammar revision. Defaults to the upcoming "
        "release (last entry on the chain). With --derivation: a target "
        "package chosen for symbols duplicated into several targets "
        "(repeatable).",
    )
    migrate.add_argument(
        "--dry-run",
        action="store_true",
        help="Report what would change without writing output.",
    )
    migrate.add_argument(
        "--output",
        default=None,
        help="Write migrated files under this directory rather than "
        "overwriting in place.",
    )
    migrate.add_argument(
        "--check",
        action="store_true",
        help="Validate the migration chain against the panproto VCS schema "
        "diff, converter coverage, and asserted identity hops. Non-zero "
        "exit on uncovered or unexpected drift. Does not migrate files and "
        "does not require --from.",
    )
    migrate.add_argument(
        "--grammar-packages",
        action="store_true",
        help="Rewrite std.grammar imports for a project using the local grammar packages.",
    )
    migrate.add_argument(
        "--dependency",
        default=None,
        metavar="PKG@OLD..NEW",
        help="Migrate the package's modules, and the run records given as paths, "
        "from one version of a dependency to another along its interface lens.",
    )
    migrate.add_argument(
        "--derivation",
        action="append",
        default=None,
        metavar="URI",
        help="Migrate the package's modules, manifest, and the run records given "
        "as paths across an established derivation of its dependencies "
        "(repeatable: successive derivations compose in order).",
    )
    migrate.add_argument(
        "--package",
        default=None,
        metavar="DIR",
        help="With --dependency or --derivation: the package directory (default: "
        "the one containing the working directory).",
    )
    migrate.add_argument(
        "--root",
        dest="roots",
        action="append",
        default=None,
        metavar="DIR",
        help="An import root of the files being migrated, searched after each "
        "file's own directory, as for qvr check --root (repeatable).",
    )
    migrate.add_argument(
        "paths",
        nargs="*",
        help=".qvr files, Markdown or .qvr.md files, or directories to migrate; "
        "with --dependency or --derivation, run records.",
    )

    kernel = sub.add_parser(
        "kernel",
        help="Jupyter kernel: install kernelspec or run a kernel.",
    )
    kernel_sub = kernel.add_subparsers(dest="kernel_cmd", required=True)
    kernel_install = kernel_sub.add_parser(
        "install", help="Register the `quivers` Jupyter kernelspec."
    )
    kernel_install.add_argument(
        "--user",
        action="store_true",
        help="Install to the user kernel directory instead of system.",
    )
    kernel_install.add_argument(
        "--prefix",
        default=None,
        help="Install kernelspec under PREFIX/share/jupyter/kernels.",
    )
    kernel_sub.add_parser(
        "run", help="Run as a Jupyter kernel (invoked by Jupyter itself)."
    )
    kernel_run_f = kernel_sub.add_parser(
        "_run_f",
        help=argparse.SUPPRESS,
    )
    kernel_run_f.add_argument("connection_file")

    compile_sub = sub.add_parser(
        "compile", help="Compile public QVR entries to an executable module."
    )
    compile_sub.add_argument("file", help="The .qvr file or dotted module path.")
    compile_sub.add_argument("--target", choices=("wasm",), required=True)
    compile_sub.add_argument(
        "--root", action="append", help="Directory for resolving module imports."
    )
    compile_sub.add_argument(
        "--export",
        action="append",
        required=True,
        metavar="ENTRY",
        help="Export [alias=]name[n=64,...][:mode[=steps]]. Repeat for multiple entries.",
    )
    compile_sub.add_argument(
        "--mass-matrix",
        action="append",
        default=[],
        metavar="NAME=TYPE",
        help="Use identity, diagonal (default) or dense mass for a NUTS export.",
    )
    compile_sub.add_argument(
        "--windowed",
        action="append",
        default=[],
        metavar="NAME",
        help="Use the native windowed adaptation schedule for this NUTS export.",
    )
    compile_sub.add_argument(
        "--warmup",
        action="append",
        default=[],
        metavar="NAME=COUNT",
        help="Adapt a NUTS export for COUNT iterations before retaining draws.",
    )
    compile_sub.add_argument(
        "--unconstrained",
        metavar="NAME",
        action="append",
        default=[],
        help="Use unconstrained coordinates for this program export. Repeat for multiple exports.",
    )
    compile_sub.add_argument("--out", required=True, help="Path to the .wasm module.")
    compile_sub.add_argument(
        "--max-memory",
        type=int,
        default=256 * 1024 * 1024,
        help="Maximum linear memory in bytes.",
    )

    transpile_sub = sub.add_parser(
        "transpile",
        help="Transpile a .qvr file to other probabilistic-programming "
        "languages (Stan, NumPyro, Pyro, PyMC, ...).",
    )
    transpile_sub.add_argument(
        "file",
        nargs="?",
        default=None,
        help="The .qvr file or dotted module path.",
    )
    transpile_sub.add_argument(
        "--root",
        action="append",
        default=None,
        metavar="DIR",
        help="A directory module paths are relative to; repeatable.",
    )

    doc = sub.add_parser(
        "doc",
        help="Render the public interface of each module.",
    )
    doc.add_argument(
        "modules",
        nargs="+",
        help=".qvr files or dotted module paths (resolved below --root).",
    )
    doc.add_argument(
        "--root",
        action="append",
        default=None,
        metavar="DIR",
        help="A directory module paths are relative to; repeatable.",
    )
    doc.add_argument(
        "--format",
        choices=("markdown", "json"),
        default="markdown",
        help="Markdown pages (default) or the interface artifacts as JSON.",
    )
    doc.add_argument(
        "--imports",
        action="store_true",
        help="Also render every module the named modules import.",
    )
    transpile_sub.add_argument(
        "--to",
        default=None,
        help="Target backend name (e.g. 'stan', 'numpyro').",
    )
    transpile_sub.add_argument(
        "--to-all",
        action="store_true",
        help="Transpile to every registered backend.",
    )
    transpile_sub.add_argument(
        "--list-targets",
        action="store_true",
        help="List every registered backend and exit.",
    )
    transpile_sub.add_argument(
        "-o",
        "--output",
        default=None,
        help="Write the single-target output to this path instead of stdout.",
    )
    transpile_sub.add_argument(
        "--index-map",
        default=None,
        metavar="FILE",
        help="Also write the layout of every tensor-typed parameter (each "
        "axis's name, extent, and coordinates in position order) as JSON.",
    )
    transpile_sub.add_argument(
        "-d",
        "--out-dir",
        default=None,
        help="With --to-all, write one file per backend under this "
        "directory (named <stem>.<extension>).",
    )

    test = sub.add_parser(
        "test",
        help="Run the tests, properties, and examples of .qvr modules.",
    )
    test.add_argument(
        "paths",
        nargs="+",
        help="Module files and package directories to test.",
    )
    test.add_argument(
        "--root",
        action="append",
        metavar="DIR",
        help="A directory module paths are relative to; repeatable.",
    )
    test.add_argument(
        "--json",
        action="store_true",
        help="Print the machine-readable report on stdout.",
    )
    test.add_argument(
        "--no-cache",
        action="store_true",
        help=(
            "Run every test, even one whose pass is cached for its content, "
            "and lower every program afresh."
        ),
    )
    test.add_argument(
        "--match",
        default=None,
        metavar="TEXT",
        help="Run only the tests whose title contains TEXT.",
    )
    test.add_argument(
        "--mutate",
        action="store_true",
        help=(
            "Run each module's tests against every mutant of its rules, "
            "lexical entries, and constants, and report the survivors."
        ),
    )
    test.add_argument(
        "--operators",
        default=None,
        metavar="NAMES",
        help=(
            "With --mutate, the comma-separated mutation operators to run: "
            "drop-rule, drop-entry, swap-category, constant (all by default)."
        ),
    )
    test.add_argument(
        "--mutate-module",
        action="append",
        default=None,
        metavar="MODULE",
        help=(
            "With --mutate, mutate the code of this imported module (repeatable) "
            "instead of the tested module's own, under the tested module's tests."
        ),
    )

    hash_sub = sub.add_parser(
        "hash",
        help="Print the content hashes of checked .qvr files.",
    )
    hash_sub.add_argument(
        "files",
        nargs="*",
        help=".qvr files; with --check-migrations, files or directories "
        "(the corpus when omitted).",
    )
    hash_sub.add_argument("--json", action="store_true", help="Print JSON.")
    hash_sub.add_argument(
        "--normal-form",
        default=None,
        metavar="KIND:NAME",
        help="Print the canonical core form one declaration's hash digests.",
    )
    hash_sub.add_argument(
        "--check-migrations",
        action="store_true",
        help="Check that every syntactic migration hop preserves every core hash.",
    )

    cache_sub = sub.add_parser(
        "cache",
        help="Inspect and manage the project's persistent cache.",
    )
    cache_sub.add_argument(
        "--dir",
        default=None,
        metavar="PATH",
        help="The cache directory; default $QVR_CACHE_DIR, else .qvr/cache "
        "at the project root.",
    )
    cache_sub.add_argument("--json", action="store_true", help="Print JSON.")
    cache_actions = cache_sub.add_subparsers(dest="cache_cmd")
    cache_actions.add_parser("info", help="Show the directory, limit, and usage.")
    cache_list = cache_actions.add_parser(
        "list", help="List entries, most recently used first."
    )
    cache_list.add_argument("--namespace", default=None, help="Only this namespace.")
    cache_clear = cache_actions.add_parser("clear", help="Delete entries.")
    cache_clear.add_argument("--namespace", default=None, help="Only this namespace.")
    cache_prune = cache_actions.add_parser(
        "prune", help="Evict unused entries, then the least recently used."
    )
    cache_prune.add_argument(
        "--max-size",
        default=None,
        metavar="SIZE",
        help="Evict down to this size (default: the limit).",
    )
    cache_prune.add_argument(
        "--older-than",
        default=None,
        metavar="AGE",
        help="First evict entries unused for this long (e.g. 7d).",
    )
    cache_limit = cache_actions.add_parser("limit", help="Show or set the size limit.")
    cache_limit.add_argument(
        "size", nargs="?", default=None, metavar="SIZE", help="The new limit (e.g. 2G)."
    )

    add_package_parsers(sub)
    add_ci_parser(sub)
    add_provenance_parser(sub)
    add_experiment_parser(sub)
    add_weave_parser(sub)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ``qvr`` command line.

    Parameters
    ----------
    argv : Sequence[str] | None
        The arguments after the program name; ``sys.argv``'s when ``None``.

    Returns
    -------
    int
        The process exit status of the selected subcommand, or
        `INTERNAL_STATUS` when a broken invariant of Quivers stopped it.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    from quivers.cli._project_cache import project_cache

    try:
        with project_cache(args):
            return _dispatch(parser, args)
    except InternalInvariantError as error:
        print(f"qvr: {error}", file=sys.stderr)
        return INTERNAL_STATUS


INTERNAL_STATUS = 70
"""The exit status of a run an internal error stopped, which no fault of the
program checked or run explains."""


def _dispatch(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    """Run the selected subcommand.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        The parser, for help when no subcommand is selected.
    args : argparse.Namespace
        The parsed arguments.

    Returns
    -------
    int
        The subcommand's exit status.
    """
    if args.cmd == "check":
        return check_main(
            args.files,
            json_output=args.json,
            target=args.target,
            roots=search_roots(args.root),
        )
    module_name = _COMMAND_MODULES.get(args.cmd)
    if module_name is not None:
        command: Callable[[argparse.Namespace], int] = importlib.import_module(
            module_name
        ).main
        return command(args)
    parser.print_help(sys.stderr)
    return 2


__all__ = [
    "build_parser",
    "main",
    "CheckDiagnostic",
    "CheckSeverity",
    "check_file",
    "hole_notes",
    "Diagnostic",
    "ReplResponse",
    "ReplSession",
    "SessionOptions",
    "render_qiec_signature",
    "render_signature",
    "Completion",
    "all_completions",
    "public_meta_commands",
    "SEMANTIC_TOKEN_MODIFIERS",
    "SEMANTIC_TOKEN_TYPES",
    "STYLE_TABLE",
    "Span",
    "to_pygments_pairs",
    "to_rich_text",
    "to_semantic_token_data",
    "to_semantic_token_legend",
    "tokenize",
    "run_plain",
    "run_tui",
]
