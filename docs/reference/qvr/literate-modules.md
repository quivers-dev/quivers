# Literate modules

In a `.qvr.md` file, the fenced `qvr` blocks form one module in the order they appear in the
document. The module can import and be imported just like a `.qvr` file. The commands
`qvr check`, `qvr run`, `qvr test`, and `qvr experiment` accept either form. Prose in the
literate file can refer to its declarations and include checked examples or experiment
results. [Literate modules](../../semantics/literate-modules.md) gives the extraction rules.

## Titles and descriptions

A literate module or example may begin with YAML front matter. Put the
opening `---` on the first line of the file and the closing `---` on a
line of its own.

```markdown
---
title: "A modifier that agrees with its argument"
description: "How a modifier agrees with its argument in number and person."
---

The modifier takes a nominal argument.
```

Both fields are optional and take plain text. The
[package index](packages.md#describe-a-package-in-the-index) uses `title`
as the page heading, so you can omit the initial `#` heading. If you keep
both, the reader replaces the initial heading with `title`. Without `title`, the index takes
an example's first heading as its link text, or the file's stem if it has
no heading. The link to a public module always gives its import path.

The index prints `description` below the link. If you omit it, the index
leaves the link on its own, regardless of how the first paragraph begins.

## Code blocks

````markdown
# Doubling

Doubling adds a number to itself.

```qvr
export define double(n : Int) : Int !{} =
    return n + n
```

Tripling adds it twice.

```qvr
export define triple(n : Int) : Int !{} =
    return n + n + n
```
````

Tangling extracts code blocks and leaves each line of code at its original line
number. It emits a blank line for each other line of the document. Diagnostics
thus refer to document lines, and prose edits leave the declarations and their
[content hash](../../semantics/content-identity.md) unchanged.

Unmarked blocks, and blocks marked `<!-- compile: cumulative -->` or
`<!-- compile: qiec-cumulative -->` on the line before the fence, are code. The other markers
make a block something other than code of the module:

| Marker | The block is | The documentation gate |
| --- | --- | --- |
| `standalone`, `qiec` | a separate module | compiles it (`qiec` also lowers it through QIEC) |
| `file PATH` | the file `PATH` of the document's package | writes every file block below one root and checks each file as `qvr check` does, so the files may import each other, declare holes, and link them |
| `refused "TEXT"` | a module shown for its diagnostic | requires the compiler to refuse it with a message containing `TEXT` |
| `false, because REASON` | an illustrative fragment | requires the reason, which says why the fragment cannot be a module |

A block whose body includes a corpus file with `--8<--` shows that file and is not code either;
import the file's module to use it.

A module path refers to a `.qvr.md` file as it does to a `.qvr` file: `pkg.arith` is
`<root>/pkg/arith.qvr` or `<root>/pkg/arith.qvr.md`. A root that provides both is refused as
ambiguous.

## Checked examples

````markdown
```qvr example
expect triple(2) == 6
expect double(21) == 42
```
````

A fence written ```` ```qvr example ```` holds the steps of an [example](testing.md): `let`
bindings and `expect` lines. It is a test of the module, run by `qvr test`, named by the document
and the fence's line (`<document>:<line>`), and a failed expectation reports its own document line.
An example is not code, so it enters no content hash. The info string may include the example's
option block, as ```` ```qvr example [numbers=float64] ```` for an example whose computation leaves
the rationals; the options and their refusals are those of an
[`example` declaration](testing.md#examples).

## References to declarations

The prose names a declaration with the role ``{qvr:ref}`Name` ``:

```markdown
Tripling is {qvr:ref}`triple`, and {qvr:ref}`A.quad` is a declaration of the imported module `A`.
```

A reference resolves like a name written in the module's code: a bare name is one of the module's
declarations or a member of one (a deduction's `Grammar.Item`, a derived `Term.eq`), and `M.name`
is a declaration of an imported module `M`. A reference that resolves to nothing fails the
document's check with its line and column, so renaming a declaration breaks the prose that names
it. A reference inside a fenced block is part of that block, not prose.

## Woven experiment results

````markdown
```{experiment} tripled
```
````

An `{experiment}` directive refers to an [experiment](experiments.md) of the module. `qvr weave`
runs the experiment (or reads its stored records) and writes the directive's body:

````markdown
```{experiment} tripled
:hash: 6d0c4b0e...
:program: 9a1f3e2c...
value = 12
```
````

The body records the experiment's hash, the content hash of its program, the pins of its data, and
the result: a run's value, or each site's posterior mean and standard deviation. A swept
experiment writes one line per point, prefixed by its values.

A woven result is *stale* when the experiment's hash is no longer the one it records: after its
program, data, fixed values, method, or seed changed. `qvr weave --check` refuses every stale
result, unwoven directive, directive whose experiment does not plan, and broken prose reference,
each with its line and column, and writes nothing. It checks each directive on its own, so a document
with several stale results reports each of them. A stale result's diagnostic reports its experiment
and what changed: the program, whose hash the body records; a data file, whose pin it records; an
experiment it reads whose own result is stale; or, when none of these changed, its settings.

```text
qvr weave doc.qvr.md            # write every directive's result
qvr weave --check doc.qvr.md    # refuse stale results and broken references
```

## Pinned results in Quarto

A `{qvr-result}` fence selects an observable from one immutable run. It gives
the experiment, the sweep point, the run digest, and the selector. See the
[experiment reference](experiments.md#pinned-results) for the
request fields, available selectors, and how to refresh a fit.

Run `qvr weave --verify report.qmd` to inspect the selection before publishing.
`qvr weave --export-evidence report.qmd` copies the nominated evidence next to
the report. A Quarto pre-render hook can verify the export and stage its values
with standard-library Python. The renderer reads those values, and a missing,
stale, or corrupt export stops the render at the affected fence. The QVR
installation and training runtime can be absent from the render environment.

Use `qvr check report.qmd` or `:evidence report.qmd` in the REPL, TUI, or QVR
kernel to inspect saved results. The language server locates evidence errors
in the document and shows the stored projection on hover. To create new
inference or training evidence, run the experiment explicitly.

## Documents in the documentation

The documentation's Markdown pages are checked the same way: each page compiles as the modules it
contains. A page's cumulative blocks form one module; each unmarked block of an ordinary page, and
each `standalone` or `qiec` block, is a module of its own; a `compile: false` fragment is not
compiled. A literate page is also checked for broken references and stale results.
