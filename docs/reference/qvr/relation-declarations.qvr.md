# Relation declarations

A primitive `relation` lists its tapes, its states, its initial and final weights, and its arcs.
Its states can be numbered (`states=N` in the header, as in
[authored relation topologies](generated-computations.md#authored-relation-topologies)) or named,
its labels can be symbol names, and a schema can write a family of arcs once. A relation can also
read its arcs from a table. Every form expands, before the relation is checked, into the arcs a
declaration listing them one by one would give, so every
[query over text](generated-computations.md#relation-queries-over-text) applies to it unchanged.

## Symbols, states, and schemata

An enumerated object lists symbols, and a symbol that is not a name is quoted: `"tʃ"`, `"á"`. A
symbol of a relation's alphabet is nonempty and has no whitespace. A label is a symbol name, a
quoted symbol, an integer (the symbol's position in its alphabet), or `eps`.

`state q, s[x : Sigma]` names states: `q` is one state, and `s` is a family with one state per
symbol of `Sigma`; an index also ranges over integers, as in `c[k : 0..3]` (the half-open range
0, 1, 2). States are numbered in declaration order, a family's members with the first index
varying slowest.

`for x : A, y : B when GUARD` repeats the entries indented under it for every binding of its
variables that the guard accepts. The first variable varies slowest, an enumerated object's
symbols come in their declared order, and a range ascends. A guard compares symbols with `==` and
`!=`, integers also with `<`, `<=`, `>`, and `>=`, tests membership of a symbol in an enumerated
object with `in`, and combines tests with `not`, `&&`, and `||`. Inside a schema a bare name in a
label is the schema's variable; a quoted symbol is always a symbol. The arcs of a relation, in
the order `R.expected_arc_counts` reports, are its arcs in source order with every schema
unrolled in place.

## Weights

A weight is a name, an indexed name, a number, or a module member. A name is a field of
`R.Weights`, written as one identifier. A path through a module, such as `Q.hit` in a functor over a
parameter module `Q`, names that module's member: a pure computation of no arguments returning the
relation's carrier, `define hit() : Real !{}` for a Markov relation. Its value is the arc's weight;
every query computes it by calling the member, so it is no field of `R.Weights` or `R.Counts`, and
arcs that name one member share its value. A member weight is a scalar, so `Q.hit[x]` is refused at
the arc. An indexed
name `w[x, y]` whose indices are schema variables is one field holding a tensor with one axis per
index. An axis over an enumerated object is that object as a
[finite type](finite-axes.md), with one entry per symbol in declared order, and an axis over a range
of `n` integers is `Fin n`. The field's axes are in the canonical axis order of finite axes: the
object axes sorted by name, then the range axes as written, so `w[k, y, x]` with `k` over `0..2`, `y`
over `Sigma` and `x` over `Alpha` is `Real[Alpha, Sigma, Fin 2]`. An entry is selected by its
symbols, as in `t[Sigma.a]`, and a symbol that is not an identifier by its quoted name,
`t[Sigma."tʃ"]`; an entry that no arc uses is ignored and its count is zero, and `R.Counts` has the same shapes. A
number is a constant in the relation's algebra, a probability for Markov and a log weight for
LogProb, with no field. A weight name has one layout in a module: a scalar, or one list of axes.

```qvr
import std.strings as S

object Sigma : {a, i, "tʃ"}
object Vowels : {a, i}

#! A one-state edit channel whose deletions of vowels share one weight.
relation channel [algebra=markov]
    input Sigma
    output Sigma
    state q
    initial q [weight=1.0]
    for x : Sigma
        arc q -> q [labels=(x, x), weight=copy[x]]
    for x : Sigma when x in Vowels
        arc q -> q [labels=(x, eps), weight=drop_vowel]
    for x : Sigma, y : Sigma when x != y
        arc q -> q [labels=(x, y), weight=substitute[x, y]]
    final q [weight=stop]

export define heard(said : String, written : String) : Real !{} =
    let lim <- S.limits()
    let w : channel.Weights = {copy = [0.6, 0.6, 0.5], drop_vowel = 0.1, substitute = [[0.0, 0.1, 0.1], [0.1, 0.0, 0.1], [0.1, 0.1, 0.0]], stop = 0.5}
    channel.weight(channel.tape0(said), channel.tape1(written), w, lim)

export define copies(said : String) : Real[Sigma] !{} =
    let lim <- S.limits()
    let w : channel.Weights = {copy = [0.6, 0.6, 0.5], drop_vowel = 0.1, substitute = [[0.0, 0.1, 0.1], [0.1, 0.0, 0.1], [0.1, 0.1, 0.0]], stop = 0.5}
    let counts <- channel.expected_counts(channel.tape0(said), channel.tape1(said), w, lim)
    return counts.copy

export define copies_of_a(said : String) : Real !{} =
    let c <- copies(said)
    return c[Sigma.a]
```

`R.tapeK(text)` reads text as the one sequence of symbol names that spells it. An alphabet in which
some text spells two sequences (such as `{a, b, ab}`) is not uniquely decodable, and its
`R.tapeK` is refused where it is applied, and the refusal reports the two readings; `R.tapeK_split` reads symbol
names separated by spaces over any alphabet.

```qvr example
expect heard("atʃ", "atʃ") == 0.6 * 0.5 * 0.5 within 1e-12
expect heard("atʃ", "itʃ") == 0.1 * 0.5 * 0.5 within 1e-12
expect copies("atʃ") == [1.0, 0.0, 1.0] within 1e-12
```

## Static relation families

Suppose we want one relation that reads two steps and another that reads four. We can
write the chain once, indexed by its number of states. Since `0..k` excludes `k`,
the last state has index `k - 1`. A path from the first state to the last traverses
`k - 1` arcs.

```qvr
object Tick : {step}
object Parity : {odd, even}
relation chain[k : Nat] [algebra=markov]
    input Tick
    output Parity
    state at[i : 0..k]
    initial at[0] [weight=1.0]
    final at[k - 1] [weight=1.0]
    for i : 0..k when i + 1 < k
        for j : 0..2 when i % 2 == j
            arc at[i] -> at[i + 1] [labels=(step, j), weight=step_size]

relation three = chain[3]
relation five = chain[5]
```

`three` writes `odd` on the first step and `even` on the second. Since both arcs
read the same field of `three.Weights`, the weight of this path is the square of
`step_size`. We can change this weight at run time. We fix the number of states
when we apply `chain` to a literal natural number. Each application introduces
its own relation, with the ordinary queries and records of a primitive relation.

Guards and state indices admit integer addition, subtraction, multiplication, floor
division (`/`), remainder (`%`) and `pow(x, n)` for nonnegative `n`. For a variable
`s` bound over an alphabet, `int(s)` is its position, starting at zero. We can
also call a checked computation with an empty effect row. For instance,
`P.next(s) == t` consults the definition of `next` in the module passed as `P`.
The expansion evaluates the call on ground arguments. Repeated calls within one
expansion reuse the answer for those arguments.

A binder `v : Sigma[Fin k]` ranges over ordered vectors of `k` symbols of `Sigma`.
Thus an alphabet of size three gives nine states in `state at[v : Sigma[Fin 2]]`.
`distinct(v) == 1` selects the six vectors with different entries. To replace
the oldest entry with a new symbol `z`, we can test `contains(v, z) == 0` and
move from `at[v]` to `at[snoc(remove_at(v, 0), z)]`. Here `v[0]` is the oldest
entry. A guard evaluates `&&` and `||` from left to right, so `i < k && v[i] == z`
can restrict a nonnegative index before projecting the symbol.

## Separate weights for reused relations

`instantiate(R, "first")` prefixes each live weight field of `R` with `first_`.
The namespace is a string containing a single identifier. Indexed weights keep the
same axes, and numeric weights keep their values. A namespace can be applied to
a primitive relation, a named derived relation, or an operand recipe.

In this example, two instances of `copy_only` share a tape. Their separate live
weights give the observed word tuple the product of the two copy weights.

```qvr
relation copy_only [algebra=markov]
    input Sigma
    output Sigma
    state start, stop
    initial start [weight=1.0]
    for x : Sigma
        arc start -> stop [labels=(x, x), weight=keep]
    final stop [weight=1.0]

relation paired = join(instantiate(copy_only, "first"), instantiate(copy_only, "second"), 0, 0, keep_shared=true)

export define paired_mass(x : String) : Real !{} =
    let lim <- S.limits()
    paired.weight(paired.tape0(x), paired.tape1(x), paired.tape2(x), {first_keep = 0.5, second_keep = 0.25}, lim)
```

```qvr example
expect paired_mass("a") == 0.125 within 1e-12
```

Reusing an instance name or applying the same namespace to the same live field
shares that field. Nested instances prefix outer namespaces first, so an
instance in namespace `outer` of one in namespace `inner` has a field named
`outer_inner_keep`. Quivers refuses a generated label that coincides with an
ordinary weight or with the label of a different namespace path.

## Relations read from tables

`relation R [algebra=A] from "PATH"` reads a tab-separated (`.tsv`) or comma-separated (`.csv`)
file with a header row, relative to the file of the module that declares the relation (an
imported module reads its tables beside its own file). A content pin `@blake3:HEX` after the path
refuses a file whose content changed, and the content enters the relation's identity whether or
not it is pinned; `qvr experiment lock` records the table's pin in the
[lockfile](experiments.md#data-and-lockfiles), and `qvr experiment run --locked` refuses a table
pinned in neither place. The body gives the
tapes and one clause:

| Clause | Reads |
| --- | --- |
| `entries [words=(c0, c1), weight=c, normalize=true, reading=split]` | one accepting path per row: arc `i` carries symbol `i` of each tape's word (`eps` past its end), rows share their longest common prefix, and the row's weight is the final weight of its last state |
| `arcs [source=c, target=c, labels=(c0, c1), weight=c, initial=s, final=s]` | one arc per row between states named by their cells; an empty label cell is `eps`, a row with an empty target is a final weight of its source, and `initial` and `final` name states of weight one |

`weight=c` reads constants; `weight=name(c)` reads weight names, each a field of `R.Weights`;
without `weight` every row weighs one. `normalize=true` divides the constants by their sum (or
subtracts their log-sum-exp for LogProb). `reading=split` (symbols separated by spaces) or
`reading=text` reads every word column, or `reading=(split, text)` one per tape. Words are read
as space-separated symbols by default, so a column of multi-character tokens over an alphabet of
single characters (`ba` over `{a, b}`) needs `reading=text`; the refusal of such a cell says so.
A row is refused
with its number and column when a symbol is outside the alphabet, a number does not read, or it
repeats an entry; an `arcs` table is refused when a state is unreachable or cannot reach a final
state.

```qvr
relation pieces [algebra=markov] from "data/pieces.tsv" @blake3:bffec04cf0231f584c1d301f51a8b9739b93bfb8a30ac930ba61a047eba8757e
    output Sigma
    entries [words=(piece), weight=count, normalize=true]

relation phrases = closure(pieces)

export define phrase(text : String) : Real !{} =
    let lim <- S.limits()
    phrases.weight(phrases.tape0(text), {}, lim)
```

```qvr example
expect phrase("tʃ") == 1.0 / 8.0 within 1e-12
expect phrase("aiia") == 3.0 / 8.0 * 4.0 / 8.0 within 1e-12
```
