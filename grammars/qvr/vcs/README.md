# QVR grammar VCS

This directory holds a panproto VCS (`.panproto/`) that tracks the
QVR grammar's evolution as a chain of panproto schema objects. It
drives batch migration of `.qvr` files in the
repository (examples, doc code blocks, regression fixtures) whenever
the grammar or AST shape changes.

## Layout

```
grammars/qvr/vcs/
  .panproto/        # panproto repository (content-addressed store)
  parsers/          # immutable generated parser-source snapshots
    v0.15.0/source/src/
      parser.c
      scanner.c
      grammar.json
      node-types.json
    HEAD/source/src/
      # current parser sources and metadata
  build_schemas.py  # append/tag distinct authored grammar revisions
  build_parsers.py  # materialize parser snapshots from git tags
  README.md         # this file
```

## Release workflow

Grammar work is prepared under the explicit `HEAD` revision. Release
preparation freezes that parser and schema under the upcoming version.

1. While developing, run `python tools/grammar_assets.py regenerate` after each
   grammar edit and `python tools/grammar_assets.py ritual` before committing a
   finished change. The ritual appends the working-tree schema with
   `python grammars/qvr/vcs/build_schemas.py --revision HEAD`, which preserves
   immutable tagged history, rebuilds the current parser with
   `python grammars/qvr/vcs/build_parsers.py --revision HEAD`, and pins both in the
   migration manifest. Do not use `--reset` or rewrite historical
   `SCHEMA_COMMITS` entries. Test the previous release to `HEAD` path.
2. Before the Git tag, freeze the checked parser and schema under the upcoming
   version. Register the snapshot in `GRAMMAR_ASSETS`, `REVISION_SNAPSHOTS`,
   and `SCHEMA_COMMITS`, add the version to the migration chain, and keep the
   identity hop from that version to `HEAD`. See
   [Preparing a release](../../../docs/developer/grammar-assets.md#preparing-a-release).
   The schema history tracks authored `grammar.js` changes. Use the explicit
   revision form of `build_schemas.py` to preserve earlier schema identities.
3. Check the frozen hop with `qvr migrate --check` and
   `qvr hash --check-migrations`. Migrate affected source using
   `qvr migrate --from <prior-tag> --to HEAD <paths>`. The chain composes its
   registered one-hop migrations and can name several releases that share a
   grammar. Each platform wheel includes that platform's compiled parser and a
   manifest bound to the checked snapshot.
4. Commit the tested feature changes and version preparation separately and
   open the pull request. Create the authorized release tag after merge and
   successful main-branch CI. The tagged checkout contains the frozen snapshots
   and their migration registrations.

## Why a VCS instead of hand-editing files

A grammar/AST change typically touches every `.qvr` source in the
tree. Hand-editing each one re-introduces drift, misses fenced doc
blocks, and forks the migration logic across files. A single
panproto migration centralizes the schema delta and reduces drift.
Each non-identity migration parses and validates its complete output
before the CLI performs an atomic sibling-file replacement. With
`--output`, directory inputs retain their relative subtree rather than
flattening every `.qvr` file into one directory.

## Out of scope

`qvr migrate` rewrites `.qvr` source and fenced QVR blocks in Markdown,
including literate modules. The grammar tooling regenerates parsers and
Tree-sitter queries. Update semantic mappings in the TUI, CLI, language server,
Pygments lexer, and TextMate grammar alongside the migration.
