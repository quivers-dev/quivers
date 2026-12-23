"""Build Panproto's PyO3 APIs against the browser's CPython ABI.

The worker uses the upstream parser, schema, theory and repository bindings.
The grammar selection and PyO3 registrations live in this build directory.
"""

from __future__ import annotations

import io
import json
import shutil
import os
from pathlib import Path
import subprocess
import tarfile

# v0.79.0. The source selections below are specific to this exact Git object.
COMMIT = "7a209611a32db7e8a505dfee13a419adeba5ace4"
CRATES = (
    "panproto-gat",
    "panproto-expr",
    "panproto-expr-parser",
    "panproto-parse",
    "panproto-grammars",
    "panproto-protocols",
    "panproto-lens",
    "panproto-mig",
    "panproto-inst",
    "panproto-schema",
    "panproto-check",
    "panproto-vcs",
    "panproto-project",
)
GRAMMARS = ("bugs", "jags", "javascript", "julia", "python", "scheme", "stan")
BRIDGE = Path(__file__).with_name("bridge")


def _workspace(repo: Path, root: Path) -> None:
    """Read the pinned tree without changing the source checkout or its lock."""
    source = subprocess.check_output(
        [
            "git",
            "-C",
            repo,
            "archive",
            COMMIT,
            "Cargo.toml",
            "Cargo.lock",
            "LICENSE",
            "grammars.toml",
            *("grammars/" + name for name in GRAMMARS),
            *("crates/" + name for name in CRATES),
            "crates/panproto-theory-dsl/src/compile_theory.rs",
            "crates/panproto-lens-dsl/src/steps.rs",
            "crates/panproto-py/src",
        ]
    )
    with tarfile.open(fileobj=io.BytesIO(source)) as archive:
        archive.extractall(root, filter="data")
    manifest = root / "Cargo.toml"
    text = manifest.read_text()
    members = [f"crates/{name}" for name in CRATES] + ["bridge"]
    text = (
        text[: text.index("members =")]
        + f"members = {members}\n\n"
        + text[text.index("[workspace.package]") :]
    )
    # Neither terminal diagnostics nor native stack growth is available in Wasm.
    manifest.write_text(text.replace('features = ["fancy"]', 'features = ["derive"]'))
    for name in CRATES:
        manifest = root / "crates" / name / "Cargo.toml"
        text = manifest.read_text()
        if name in ("panproto-parse", "panproto-grammars"):
            features = text[
                text.index(
                    "[build-dependencies]"
                    if name == "panproto-grammars"
                    else "[features]"
                ) :
            ]
            text = text.split("[dev-dependencies]")[0] + features.replace(
                'default = ["group-core"]', "default = []"
            )
        else:
            text = text.split("[dev-dependencies]")[0]
        manifest.write_text(
            text.replace(
                'features = ["pratt"]',
                'default-features = false, features = ["std", "pratt"]',
            )
        )


def _bindings(root: Path) -> None:
    """Select the upstream bindings for the linked crates."""
    dest = root / "bridge/src"
    dest.mkdir(parents=True, exist_ok=True)
    (dest.parent / "Cargo.toml").write_bytes((BRIDGE / "Cargo.toml.in").read_bytes())
    (dest / "lib.rs").write_bytes((BRIDGE / "lib.rs").read_bytes())

    def select(name, *spans):
        source = root / f"crates/panproto-py/src/{name}.rs"
        lines = source.read_text().splitlines(keepends=True)
        text = "".join("".join(lines[start - 1 : end]) for start, end in spans)
        # Refer to the same crates directly instead of the panproto-core facade.
        text = (
            text.replace("panproto_core::gat", "panproto_gat")
            .replace("panproto_gat::{\n    self,", "panproto_gat::{\n    self as gat,")
            .replace("panproto_core::expr_parser", "panproto_expr_parser")
            .replace("panproto_core::expr::{self,", "panproto_expr::{self as expr,")
            .replace("panproto_core::check::", "panproto_check::")
            .replace("panproto_core::vcs::", "panproto_vcs::")
            .replace("panproto_core::protocols::", "panproto_protocols::")
            .replace("panproto_core::schema", "panproto_schema")
            .replace("panproto_check::{self,", "panproto_check::{self as check,")
            .replace("panproto_core::inst::{self,", "panproto_inst::{self as inst,")
            .replace(
                "use panproto_core::protocols;", "use panproto_protocols as protocols;"
            )
            .replace("self, Constraint, Edge,", "self as schema, Constraint, Edge,")
        )
        return text

    # Exclude the Nickel, YAML and file loaders for foreign theory documents.
    gat = select("gat", (1, 7), (9, 17), (25, 155), (242, 947), (990, None))
    (dest / "gat.rs").write_text(gat + "\nuse crate::term::parse_term;\n")
    # Package interfaces use the upstream protolens and fleet bindings.
    # The stages carry field transforms in serialized chains. Import the
    # upstream stage type without pulling in the Nickel document loader.
    steps = root / "crates/panproto-lens-dsl/src/steps.rs"
    stage = "".join(steps.read_text().splitlines(keepends=True)[26:35])
    if "pub struct CompiledStage {" not in stage:
        raise ValueError("Review the pinned Panproto lens stage definition")

    def lenses(name, *spans):
        return (
            select(name, *spans)
            .replace("panproto_core::lens_dsl::steps::", "crate::lens::")
            .replace("panproto_core::lens::{self,", "panproto_lens::{self as lens,")
            .replace("panproto_core::lens::", "panproto_lens::")
            .replace("panproto_core::inst::", "panproto_inst::")
            .replace("panproto_core::mig::", "panproto_mig::")
        )

    lens = lenses("lens", (1, 562), (567, 640), (708, 785), (901, 1073))
    if "lens_dsl" in lens:
        raise ValueError("Unexpected lens document dependency")
    (dest / "lens.rs").write_text(
        lens + "\nuse panproto_lens::ProtolensChain;\n" + stage
    )
    (dest / "protolens_fleet.rs").write_text(lenses("protolens_fleet", (1, None)))
    # Keep TheoryMorphism, leaving schema homomorphism and migration to native.
    hom = select("hom", (1, 8), (14, 18), (48, 245))
    (dest / "hom.rs").write_text(
        hom.replace("panproto_core::theory_dsl::compile_theory::", "crate::term::")
        .replace("MigrationError, ", "")
        .replace("{Name, OpAssignment", "{OpAssignment")
    )
    (dest / "error.rs").write_text(select("error", (1, None)))
    # Keep the full PyO3 modules for the linked crates. Cargo features
    # select the bundled grammars, and Quivers registers its QVR grammar.
    for name in (
        "convert",
        "compose",
        "grammar_boundary",
        "check",
        "inst",
        "parse",
        "expr",
        "protocols",
        "schema",
        "theory_identity",
        "vcs",
        "lexicon",
    ):
        (dest / f"{name}.rs").write_text(select(name, (1, None)))
    term = root / "crates/panproto-theory-dsl/src/compile_theory.rs"
    (dest / "term.rs").write_text(
        "use std::sync::Arc;\n" + "\n".join(term.read_text().splitlines()[776:1087])
    )


def compile_extension(
    root: Path,
    target: Path,
    offline: bool,
    name: str,
    profile: str,
    *options: str,
    init: str | None = None,
) -> Path:
    """Cross-compile a PyO3 side module, exporting only its CPython entry point."""
    arch = "wasm32-unknown-emscripten"
    env = dict(
        os.environ,
        PYO3_CROSS="1",
        PYO3_CROSS_PYTHON_VERSION="3.14",
        PYO3_CROSS_PYTHON_IMPLEMENTATION="CPython",
        PYO3_BUILD_EXTENSION_MODULE="1",
        CARGO_TARGET_DIR=str(target),
        CARGO_PROFILE_RELEASE_WASM_LTO="false",
        CARGO_PROFILE_RELEASE_WASM_CODEGEN_UNITS="12",
        RUSTFLAGS=f"-C relocation-model=pic -C link-arg=-sSIDE_MODULE=2 -C link-arg=-sEXPORTED_FUNCTIONS=_PyInit_{init or name} -C link-arg=-Os",
    )
    subprocess.run(
        [
            "cargo",
            "build",
            *options,
            "--target",
            arch,
            "--profile",
            profile,
            *(["--offline"] if offline else []),
        ],
        cwd=root,
        env=env,
        check=True,
    )
    return target / arch / profile / f"{name}.wasm"


def _use_emscripten_libc(root: Path, offline: bool) -> None:
    """Use the host allocator for tree-sitter, as for every other side module."""
    # tree-sitter 0.26.13 selects its standalone libc for every wasm32-unknown-*
    # target. Its private malloc calls memory.grow behind Emscripten's back,
    # detaching the typed arrays that pyjs and CPython use to exchange values.
    metadata = json.loads(
        subprocess.check_output(
            [
                "cargo",
                "metadata",
                "--format-version",
                "1",
                "--filter-platform",
                "wasm32-unknown-emscripten",
                *(["--offline"] if offline else []),
            ],
            cwd=root,
        )
    )
    (crate,) = [p for p in metadata["packages"] if p["name"] == "tree-sitter"]
    if crate["version"] != "0.26.13":
        raise ValueError("Review tree-sitter's Emscripten libc selection")
    dest = root / "tree-sitter"
    shutil.copytree(Path(crate["manifest_path"]).parent, dest)
    build_script = dest / "binding_rust/build.rs"
    text = build_script.read_text()
    match = 'if target.starts_with("wasm32-unknown") {'
    if text.count(match) != 1:
        raise ValueError("Unexpected tree-sitter build script")
    build_script.write_text(
        text.replace(match, 'if target == "wasm32-unknown-unknown" {')
    )
    with (root / "Cargo.toml").open("a") as manifest:
        manifest.write('\n[patch.crates-io]\ntree-sitter = { path = "tree-sitter" }\n')


def compile_panproto(repo: Path, root: Path, target: Path, offline: bool) -> Path:
    """Build the selected Python bindings against the pinned Rust workspace."""
    _workspace(repo, root)
    _bindings(root)
    _use_emscripten_libc(root, offline)
    return compile_extension(
        root,
        target,
        offline,
        "_native",
        "release-wasm",
        "-p",
        "qvr-panproto",
        "--features",
        ",".join("panproto-parse/lang-" + name for name in GRAMMARS),
    )
