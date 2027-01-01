# Modules

A `.qvr` file keeps its declarations private until it exports them. To use an exported name
from another file, use `import` on the module that declares it. Modules can themselves contain
modules, signatures, and functors, and a computation can take a module parameter
([signatures, functors, and module parameters](signatures-and-functors.md)).

Before compilation, QVR flattens the module graph and assigns one fully qualified name to
each declaration [@cardelli1997program; @elsman2018static]. The
[reference machine](../../developer/qiec.md#reference-evaluator) and transpilers receive
the resulting program.

## Module paths

A module's *path* follows the directory layout below a *search root*: the file
`syntax/lambda.qvr` below a root is the module `syntax.lambda`. A file given to `qvr check`,
`qvr run`, or [`quivers.dsl.load`][quivers.dsl.load] is found relative to its own directory unless
search roots are given (`--root DIR`, or `roots=` in Python). A dotted module path given on the
command line is resolved below the roots, the working directory by default:

```bash
qvr check pkg.experiments.boolean --root .
qvr run pkg.experiments.boolean:fit '[0.5]'
qvr run pkg/experiments/boolean.qvr fit --root .
```

A module provided by two roots is refused (`module-ambiguous-path`), and a path that matches no
module is refused with the module paths it is close to (`module-unknown`).

## Imports

| Form | Reaches |
| --- | --- |
| `import syntax.lambda` | each public name as `syntax.lambda.name` |
| `import syntax.lambda as L` | each public name as `L.name` |
| `import syntax.lambda (Term, normalize)` | the listed names, unqualified and through the path |
| `import syntax.lambda hiding (shift)` | every public name except `shift`, unqualified and through the path |
| `open L` | every name the import of `L` reaches, unqualified |
| `open L (Term)`, `open L hiding (shift)` | the listed names, or all but the listed names, unqualified |
| `meta import tools.arith` | the public names, for the [meta phase](meta-and-deriving.md#meta-imports) only |

`open` takes an alias or the path of an import. Imports and opens come before the module's
declarations. An unqualified name resolves to the innermost of: a local binder, a declaration of
the module itself, and a name brought in by a selection list, an exclusion, or an `open`. Two
such imports that bring in *different* declarations under one name make that name ambiguous: a
use of it is refused (`name-ambiguous`) with both sources, and `hiding` or a qualified path
removes the ambiguity. Two imports that bring in the *same* declaration never clash.

Types, effect instances, and what is applied to values are named apart. Where a type is written, a
bare name reads no constructor of a value, and where a function, a distribution, or a constructor is
applied, it reads no family, so a constructor `Unit` leaves the type `Unit` as it is and a family
`Normal` leaves the distribution. A constructor of an `index` is a term a type takes as an argument,
and is read there.

A module may not import itself, directly or through other modules. A cycle is refused at the
import that closes it, with the whole path (`module-cycle`):

```text
cyc/c.qvr:2:7: error[module-cycle]: import cycle: cyc.a -> cyc.b -> cyc.c -> cyc.a; the module graph must be acyclic
```

## Visibility and exports

A declaration is private to its module unless `export` precedes it. `export` applies to every
declaration kind (families, index sorts, effects, instances, handlers, computations, programs,
morphisms, objects, deductions, signatures, encoders, relations, and the rest), and
`export NAME` exports a declared or imported name. `export import M` re-exports every name the
import brings in.

```qvr
import std.data as D (Option)
export import std.fn

#! The doubled value.
export define double(x : Real) : Real !{} =
    return x + x

define helper(x : Real) : Real !{} =
    return x

export D.Option
```

An importer that refers to a private declaration is refused (`name-private`), and one that refers to a
name the module does not declare at all is refused with its near misses (`name-unknown`):

```text
main.qvr:4:15: error[name-private]: 'helper' is private to module arith.basic; export it there to use it here
main.qvr:4:15: error[name-unknown]: module arith.basic exports no 'dobule'; did you mean 'double'?
```

A name spelled like a word that starts a declaration (`encoder`, `loss`, `program`) is exported
by name in parentheses, `export (encoder)`, since `export encoder` begins an exported encoder.
`export` takes declarations and names only: an expression is bound with `define` and that name
exported.

Privacy governs the module graph. The module given to `qvr run` or `load` is the *root*, and it
sees its whole body: any computation or program it declares is an entry point, exported or not.
Among the root's exports, the first that is a morphism or a program is the compiled
[`Program`][quivers.program.Program]'s primary morphism, and later ones are attached by name.

## Qualified and generated names

A name is a dotted path in every position. Its first segments name a module (an alias or an
import path), then a declaration of that module, then, for a declaration that generates others,
the member path of a generated declaration:

| Written | Names |
| --- | --- |
| `L.normalize` | `normalize` of the module imported as `L` |
| `G.Item` | the item family that `deduction G` generates |
| `G.read_goal.Outcomes` | the outcome family of `G`'s selector `read_goal` |
| `G.run`, `G.closure` | `G`'s run computation and its closure query |
| `L.G.Item` | the item family of the deduction `G` of the module `L` |
| `Vec.Cons` | the constructor `Cons` of the family `Vec` |
| `L.Vec.Cons` | the constructor `Cons` of the family `Vec` of the module `L` |

Compiler-generated members use their parent and member path. Below a deduction, a member and a
symbol of the deduction's vocabulary may share a name only across namespaces: an atom `W` stands
beside the weight family `G.W`, while an atom named as a provided value such as `G.closure` is
refused, and the deduction's helpers have hidden names no source spells
([names below a deduction](composable-deductions.md#names-below-a-deduction)). The labels
of a deduction's rules and a view's templates read an imported constructor through a path,
`L.Cons` or `L.Vec.Cons`, or bare when one `open` brings it into scope, after the deduction's
vocabulary ([data in item slots](composable-deductions.md#data-in-item-slots)). The
[generated computation graphs](generated-computations.md) list what each declaration generates.
An explicit [splice](meta-and-deriving.md) can introduce a top-level name, such as `Term`.
Trailing segments after a *value* select its members: `chart.goal_weight()`
calls a method of the local `chart`, and `f.dagger` or `f.change_base(phi)` is a postfix form of
the morphism `f`.

## Identity and the flat program

A module is a triple of its identity, its interface, and its body. The identity of a source module
is its path; the interface lists its public names, each with the identity of the module that
declares it; the body is its declarations. An import includes the imported module's interface and
keeps those identities, in the style of theory graphs [@rabe2013scalable], so a declaration reached
along two paths (a diamond) is one declaration.

Static interpretation walks the modules in dependency order and concatenates their declarations
into one flat program. The root's declarations keep their names. A declaration of any other module
is named by the module path and its name, separated by `:`, which source never spells:
`syntax.lambda:normalize`, `grammars.ccg:CCG.Item`. Entry points, traces, and diagnostics use these
names; transpile targets spell `.` as `__` and `:` as `___`, by a spelling that is injective (see
[holes, linking, and sites](linking-and-sites.md#site-addresses-identities-and-run-records)). An error inside an imported module
names that module's file and line. An imported module never sees the root's declarations, so a
builtin its body names, such as `weight`, `exp`, or `cumprod`, is the builtin even when the root
declares a name of that spelling; the root's own code reads such a name as its declaration. A
prelude effect such as `Score` is the exception: a program holds one interface per name, so a root
`effect Score` is refused when an imported module, or a `program`, uses the prelude's.

Each module is checked against the interfaces of the modules it imports, never their bodies.
[`ModuleInterface.to_artifact`][quivers.dsl.modules.ModuleInterface.to_artifact] gives the
interface as a canonical JSON artifact, which incremental builds key on, and `qvr doc` renders it:

```bash
qvr doc arith.basic --root .
qvr doc main.qvr --imports --format json
```

The Markdown gives one section per public name with its declaring line and doc comment. The names
a declaration declares with it (a family's constructors, a syntax's constructors) are listed under
that declaration, and each `example` of a doc comment becomes a ```` ```qvr example ```` fence, so
a [literate module](literate-modules.md) that imports and opens the module runs the examples it
shows. The [standard library reference](../stdlib/index.md) is generated this way.

## In Python

[`quivers.dsl.loads`][quivers.dsl.loads] takes the imported modules' sources by path, and
[`quivers.dsl.load`][quivers.dsl.load] reads them from the search roots.
[`quivers.dsl.modules.interpret_file`][quivers.dsl.modules.interpret_file] and its siblings return
the [`FlatProgram`][quivers.dsl.modules.FlatProgram] with its interfaces and source map.

<!-- python: run -->
```python
from quivers.dsl import loads
from quivers.qiec import invoke_entry

library = """
export define double(x : Real) : Real !{} =
    return x + x
"""

program = loads(
    """
import arith.basic as A

define quadruple(x : Real) : Real !{} =
    let y <- A.double(x)
    let z <- A.double(y)
    return z
""",
    modules={"arith.basic": library},
)
assert float(invoke_entry(program.qiec, "quadruple", (1.5,)).value) == 6.0
```

The language server resolves names through the same graph, with open buffers laid over the files
below the workspace folders: go-to-definition follows a qualified or imported name into its module,
and references and rename cover every module that spells one declaration.
