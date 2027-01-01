# Signatures, functors, and their static interpretation

A signature constrains a module's public fields. Functor application checks
its argument against a signature, and sealing and sharing determine which
identities remain visible. Code generation can erase these constructs because the
checked module graph already records their consequences. The notation extends
[modules and static interpretation](modules.md). See the
[signatures and functors reference](../reference/qvr/signatures-and-functors.md) for
the surface forms.

## Module identities

The identity of a module records how the module comes to exist:

$$
\iota \;::=\; p \;\mid\; \iota.x \;\mid\; \iota\#x \;\mid\; \iota(\iota_1, \ldots, \iota_n)
\;\mid\; \iota(\iota_1, \ldots, \iota_n)\#s \;\mid\; (\iota :> S)\#s
$$

a source module (its path $p$), a module $x$ declared in $\iota$, the parameter $x$ of the functor
$\iota$, an *applicative* application, a *generative* application at the site $s$, and a sealing
at the site $s$. A symbol is a pair $(\iota, x)$ as before, and an identity *instance*
$\sigma(\iota)$ replaces the parameters $\iota_F\#x$ of a functor $\iota_F$ by arguments and
$\iota_F$ itself by an application. The flat name $\phi_\rho(\iota, x)$ of the
[modules page](modules.md#static-interpretation) is unchanged; since the display of identities is
injective, so is $\phi_\rho$ on symbols of distinct identities.

## Signatures as existentials

Following F-ing modules [@rossberg2014fing], a signature denotes an existential over its abstract
families. For a signature $S$ with abstract families $\overline{\alpha}$ and the remaining items
$\Sigma$ (computations with their types and effect rows, manifest families, effects, instances,
effect laws, objects, records, index sorts, deduction headers),

$$
[\![S]\!] \;=\; \exists \overline{\alpha}.\, \Sigma[\overline{\alpha}].
$$

A family equal to a type, `family T : Type = τ`, and a sharing constraint `with family T = τ` are
not quantified: they substitute $\tau$ for $T$. So `S with family T = τ` denotes
$\exists \overline{\alpha} \setminus T.\, \Sigma[\tau/T]$, and sharing *instantiates* the
existential, as in [@leroy1994manifest].

QIEC has no [existential types](https://en.wikipedia.org/wiki/Type_system#Existential_types), and it needs none: modules are second class, so every existential
is opened at a known place and either kept abstract (to check) or instantiated (to run). Its
families are nominal, which makes a family declared fresh an exact stand-in for a quantified type
variable: a fresh family equals itself and nothing else. The two programs below use this.

## Matching is a coercion

A module $M$ with exports $E$ matches $S$ when there is a *realization* $\theta$, a family of $M$
(or a type) for each abstract family of $S$, such that $E$ is a subtype of $\Sigma[\theta]$; the
coercion that witnesses the subtyping is what F-ing elaborates ascription to. Elaboration computes
$\theta$ by name ($\theta(\alpha)$ is $M$'s export named $\alpha$) and checks each item:

* an abstract family exists with the specified parameters and indices;
* a family equal to $\tau$, and a sharing constraint $T = \tau$, holds when the realization of
  $T$ and $\tau$ are the same type, both read with every abstract family kept abstract;
* a manifest item is the same declaration in both, read under $\theta$;
* a computation item $f : \forall \overline{\beta}.\, \overline{A} \to B \,!\{\varepsilon\}$ is
  witnessed by the generated computation

$$
w_f[\overline{\beta}](\overline{x} : \overline{A}[\theta]) : B[\theta]\,!\{\varepsilon\} \;=\;
M.f[\overline{\beta}](\overline{x}),
$$

which the QIEC checker checks with the rest of the program. It checks exactly when $M.f$ can be
called at the specified type and its effects are among the specified ones, which is the subtyping
of the computation item: $w_f$ *is* the coercion.

A [theory](theories.md) $T$ without dependent sorts denotes a signature $\llbracket T \rrbracket$: an
abstract type for each sort, a function for each operation, and the theory's equations as laws. A
module that matches $\llbracket T \rrbracket$ is a model of $T$, and a model
$\mathcal{M}$ of $T$ is the module whose items are the declarations that interpret $T$'s symbols, so
$\mathcal{M}$ matches $\llbracket T \rrbracket$. A view $v : T \to S$ into a signature adds the
equations $v(l) = v(r)$ to the laws of $S$: a module satisfies them exactly when its reduct along
$v$ is a model of $T$.

Transparent ascription `M : S` keeps $M$'s identity and exports only $S$'s items, so the realization
stays visible [@leroy1995applicative]. Sealing `M :> S` is the coercion followed by packing: the
result is a new identity $(\iota_M :> S)\#s$ whose abstract families are known only through $S$.

## Two programs

Static interpretation produces two programs from one module graph.

* The **run-time program** refers to every declaration of every instance by its flat name and every
  item of a sealed module or of an argument by the declaration that realizes it. It is the program
  that is compiled and run.
* The **checking program** is the run-time program with three changes. The items of a functor's
  parameter $\iota_F\#x$ and of a sealing $(\iota :> S)\#s$ are *skolems*: fresh declarations
  stated by the signature alone. An abstract family is a fresh family with one constructor no
  source can name (so a value of it can be passed on, and a `case` on it never covers it); a
  computation is a postulate, `define f(x̄) : B !{ε} = f(x̄)`, which has its specified type and is
  never run; a manifest item is its declaration; a family equal to a type or constrained by
  sharing is that type. Each functor's body, and each computation with module parameters, is
  included once at its own parameters, $\sigma(\iota_F\#x) = \iota_F\#x$, and a functor's body is
  matched there against its result signature, when it has one. And every match adds its
  witnesses.

Compiling the checking program checks generic code against its parameters' signatures alone,
client code against sealed signatures alone, and every match.

The checking program records its postulates as its *abstract computations*
([`QiecModule.abstract`](../api/qiec/module.md)), and it is marked as a checking program, the only
kind of module that may have them. A signature states a computation's type, not every property code may
need of it. Where code needs such a property of a computation it calls, as a
[rule guard](../reference/qvr/composable-deductions.md) needs the computations it calls to
terminate, the checking program checks the code relative to the postulate, taking the property
as given. The run-time program replaces each postulate by the argument's computation, so each
instance checks the property on the computation it supplies, and an argument without it is
refused at the application that supplies it.

## Functors and the purity rule

A functor $F(x_1 : S_1, \ldots, x_n : S_n) = B$ denotes a function from the parameters'
existentials to the body's. F-ing distinguishes pure functors, whose result's abstract types are
determined by the arguments ($\exists \overline{\alpha}.\, \forall \ldots$, applicative), from
impure ones, which create fresh abstract types on each application ($\forall \ldots \exists
\overline{\alpha}$, generative). QVR reads the distinction off effects: instantiating the body
*allocates* when one of its declarations is a computation whose effect row holds a `Random` or a
`Param` instance, a program, or a declaration that owns learnable parameters. A functor whose body
allocates nothing is applicative, and $F(\iota_1, \ldots, \iota_n)$ is one identity wherever it is
written, so its families are equal across applications. A functor whose body allocates is
generative, and each application at a binding site $s$ is $F(\iota_1, \ldots, \iota_n)\#s$, with its
own parameters, sites, and families, unless sharing is declared.

A computation with module parameters is a functor whose body is one declaration, applied at each
call. A call $f(M, \overline{v})$ is a call of $\phi_\rho(f(\iota_M), f)$, its specialization, with
the module arguments removed. Implicit arguments are inserted first: resolution finds, for
$\{x : S\}$, the unique implicit module or implicit functor application that solves $S$ with its
constraints at the call's static arguments, which turns modular implicits into modular explicits
[@white2015modular]. A static binder that a constraint mentions is determined by the module
argument, so the specialization takes it at that type, and the generic check takes it at a fresh
family.

## Soundness

The checking program and the run-time program differ only in the skolems, the generic instances,
and the witnesses. The argument that checking one licenses running the other has three steps.

1. **Instantiation preserves typing.** Let $B$ be a functor body checked at skolems for its
   parameters, and $\theta$ a realization under which every argument matches its parameter's
   signature. Replacing each skolem family by $\theta$ and each postulate by the argument's
   computation preserves typing: a skolem family occurs in $B$ only where the signature lets it
   (it has no constructor $B$ can name and no equation the signature does not state), every
   manifest item and sharing constraint holds of $\theta$ by the match, and every postulate is
   replaced by a computation that the witness shows has a subtype of the postulate's type. This is
   the substitution lemma of F-ing's elaboration, restricted to second-class modules, where every
   quantifier is instantiated by a known module.
2. **Matches are checked where they occur.** Every application, ascription, sealing, and implicit
   resolution adds its match, so every realization $\theta$ used by the run-time program has been
   checked. A functor's result ascription $F(\overline{x} : \overline{S}) : R$ is matched at the
   skolems, so by step 1 it holds at every application, and no application refuses what the
   functor's own match accepts.
3. **Abstraction is respected.** The checker types clients of a sealed module against the
   sealing's skolems. The resulting typing holds for every realization of the sealed signature.
   By parametricity for modules [@crary2017modules; @sterling2021logical], a client computes
   the same result with two implementations related at that signature.

Together these give the guarantee the module layer makes: if the checking program compiles, the
run-time program compiles and means the generic code applied to the arguments it names. The checks
are sound and complete for what they decide by name and by structure (missing, mismatched, and
manifest items; sharing constraints), and the witnesses inherit the QIEC checker's soundness. Two
cases are not checked here. Effect laws stated in a signature are local theories of the
instance, checked for every handler installed for it ([effects](effects.md)); and a deduction
stated by its header is matched by its header alone, so generic code can use it only through
items the signature declares.

A signature's `equations` add a law obligation to a match
([module calculus](module-calculus.md)): a concrete module is checked or tested as a model of the
laws once the run-time program is compiled. A module known by its signature alone inside generic
code (a parameter, a module item of one, a hole, a sealing of generic code) has no values to test
a law on. It is known to satisfy the laws its signature states and no others, so a law owed of it is
decided where the generic code is checked: one of those laws must relate the same sides, read
through the realization $\theta$ up to the names of the variables and the direction, hold under the
same guard or none, and be an equality or hold within the same or a smaller tolerance. This is
sound, since every argument for the parameter is checked against its signature's laws where it is
matched, and incomplete: a law that follows from the stated ones in any other way is refused. Any
other generic module, a functor's body or an application at a parameter, owes its laws at each
application, where $\theta$ makes it concrete.

## Generativity and identity

Two applications of a generative functor are distinct identities, so their declarations have
distinct flat names and their learnable parameters are distinct, and their abstract families are
distinct families: a value of one is refused where the other's is expected. Two applications of an
applicative functor at the same arguments are one identity, so they have one set of declarations
and equal families. Sample sites and parameter names are qualified by these identities, so the
parameters two generative instances allocate are kept apart by name as well; their rename-stable
identities and the `share` declarations that tie them are in [linking and sites](linking.md).
