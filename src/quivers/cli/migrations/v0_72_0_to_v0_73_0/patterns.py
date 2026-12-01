"""Patterns in ``case`` and ``let``, optional motives, and pattern synonyms.

A ``case`` branch head is now a pattern (wildcards, variables, nested
constructor, literal, tuple, record, or-, as-, and binder patterns)
followed by an optional guard ``if e``; ``let`` and ``let ... <-`` may
destructure with a pattern; the motive of a ``case`` checked against a
known type may be left out; and ``pattern P(x) = p`` declares a synonym.

Hop kind: identity. Every v0.72.0 form keeps its spelling and its meaning:

- A v0.72.0 branch head ``C``, ``C()``, ``C[k]``, ``C(x, y)``,
  ``C[k](x, y)``, or ``C[k](x : T, y)`` parses at the target as a
  constructor or name pattern with the same constructor, static names,
  field names, and annotations. The tree is reshaped (``qiec_case_branch``
  now holds one ``pattern`` field instead of ``constructor``, ``binders``,
  and ``fields``; each field binder ``qiec_local_binding`` is a
  ``qiec_name_pattern``), so these probes record the argument instead of
  comparing trees. The elaborator resolves a bare name against the
  scrutinee's type exactly as v0.72.0 did (a constructor of the family),
  and lowers a match whose clauses each name a distinct constructor with
  variable fields to the same one-level core ``case``, branch for branch,
  with the same field names, static scopes, and motive.
- ``motive => T`` and ``motive (i : S) => T`` parse as before.
- ``let x = v``, ``let x : T = v``, ``let x <- c`` keep the
  ``qiec_local_binding`` binder; only a non-name head destructures.
- A v0.72.0 branch whose constructor the scrutinee's indices rule out was
  accepted and skipped by the checker; it is now refused as unreachable
  (``qiec-unreachable``). Finding one needs the scrutinee's type, which a
  syntactic hop does not have, so the hop leaves such a file unchanged and
  the checker reports the branch with its line. No file in the corpus or
  the documentation has one.
- ``|`` and ``if`` gain meanings only after a branch's pattern, where no
  v0.72.0 branch head could contain them; ``as`` and ``_`` gain meanings
  only inside patterns.

Keywords: ``pattern`` is contextual (a declaration start; zero corpus
hits). ``_`` is contextual: the wildcard token is valid only where a
pattern starts, so ``_`` stays an identifier elsewhere, as in the inferred
extent ``FinSet _``, the only corpus use (three doc blocks).

Cuts: none.
"""

from __future__ import annotations

from quivers.cli.migrations._features import Feature, IdentityProbe, Keyword


_DECLARATIONS = b"""index Nat = Z | S(Nat)

family Vec[A : Type](n : Nat) : Type
    constructor Nil : Vec[A](Z)
    constructor Cons[m : Nat] : A * Vec[A](m) -> Vec[A](S(m))
"""

_RESHAPED = (
    "v0.72.0 branch heads parse at the target as constructor and name "
    "patterns with the same constructor, static names, field names, and "
    "annotations; the elaborator resolves them against the scrutinee's "
    "family as before and lowers a match of distinct constructors with "
    "variable fields to the same one-level core case"
)

_BRANCH_FORMS = (
    _DECLARATIONS
    + b"""
define length[A : Type, n : Nat](xs : Vec[A](n)) : Int !{} =
    case xs motive (m : Nat) => Int
        Nil =>
            return 0
        Cons[k](head, tail) =>
            let rest <- length[A, k](tail)
            return 1 + rest

define first[A : Type, n : Nat](xs : Vec[A](S(n))) : A !{} =
    case xs motive (m : Nat) => A
        Cons[k](head : A, tail : Vec[A](k)) =>
            return head
"""
)

_PAREN_FORMS = b"""index Status = Observed | Missing

family Measurement(s : Status) : Type
    constructor Present : Real -> Measurement(Observed)
    constructor Absent : Measurement(Missing)

define account[s : Status](m : Measurement(s)) : Real !{} =
    case m motive (t : Status) => Real
        Present(value) =>
            return value
        Absent() =>
            return 0.0
"""

_STATIC_ONLY = (
    _DECLARATIONS
    + b"""
define nonempty[A : Type, n : Nat](xs : Vec[A](S(n))) : Bool !{} =
    case xs motive (m : Nat) => Bool
        Cons[k](head, tail) =>
            return true
"""
)

_PLAIN_MOTIVE = b"""family Flag : Type
    constructor Up : Flag
    constructor Down : Flag

define value(f : Flag) : Real !{} =
    case f motive => Real
        Up =>
            return 1.0
        Down =>
            return 0.0
"""

_NAMES = b"""define pattern(x : Int) : Int !{} =
    let as_ = x
    let pattern = as_ + 1
    let total <- pattern(pattern)
    return total
"""

_UNDERSCORE_EXTENT = b"""object Row : FinSet _
object Out : Real 1

program regression(x : Tensor[Real]([Row]), y : Tensor[Real]([Row])) : Row -> Out
    let b <- sample Normal(loc=0.0, scale=1.0)
    let mu = b * x
    observe y : Row <- Normal(loc=mu, scale=1.0)
    return b

export regression
"""


FEATURE = Feature(
    name="patterns",
    probes=(
        IdentityProbe(name="branch-forms", source=_BRANCH_FORMS, reshaped=_RESHAPED),
        IdentityProbe(
            name="parenthesized-nullary", source=_PAREN_FORMS, reshaped=_RESHAPED
        ),
        IdentityProbe(name="static-binders", source=_STATIC_ONLY, reshaped=_RESHAPED),
        IdentityProbe(name="plain-motive", source=_PLAIN_MOTIVE, reshaped=_RESHAPED),
        IdentityProbe(name="pattern-as-a-name", source=_NAMES),
        IdentityProbe(name="underscore-extent", source=_UNDERSCORE_EXTENT),
    ),
    keywords=(
        Keyword(word="pattern", policy="contextual"),
        Keyword(word="_", policy="contextual"),
    ),
)
"""The identity contribution of QIEC patterns to the release hop."""

__all__: list[str] = []
