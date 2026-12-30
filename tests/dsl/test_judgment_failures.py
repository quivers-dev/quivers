"""The failure of a judgment as a value a program reads.

Every expected failure is worked out by hand from the rules: the first
failing premise of the first rule whose conclusion matches the inputs.
"""

from functools import cache

import pytest

from quivers._values import HeldValue
from quivers.dsl import loads
from quivers.qiec.elimination import first_order_module
from quivers.qiec.entries import HostValue, invoke_entry
from quivers.qiec.module import QiecModule
from quivers.qiec.serialization import dumps, loads as deserialize

LAMBDA = """syntax Lambda
    sorts
        Term : object
        Type : object
        Name : data
    constructors
        Base : Name -> Type
        Arr : Type, Type -> Type
        Const : Name -> Term
        App : Term, Term -> Term
        Lam : (x : Term).Term -> Term

judgment Ty(ctx : Context[Type] in, t : Term in, ty : Type out)
    rule var : lookup(ctx, i, A) |- Ty(ctx, Term.var(i), A)
    rule lam : Ty((ctx, x : A), M[x], B) |- Ty(ctx, Lam(x. M[x]), Arr(A, B))
    rule app : Ty(ctx, F, Arr(A, B)), Ty(ctx, N, A) |- Ty(ctx, App(F, N), B)
    rule c : |- Ty(ctx, Const("c"), Base("o"))
"""

READERS = """
define reason(f : Ty.Failure) : String !{} =
    case f
        Ty.Failure.Within(rule, premise, inner) =>
            let name <- named(rule)
            let rest <- reason(inner)
            return name + string(premise) + " " + rest
        Ty.Failure.Concluding(rule, inner) =>
            let name <- named(rule)
            let rest <- reason(inner)
            return name + " " + rest
        Ty.Failure.Unbound(index, size) =>
            return "unbound " + string(index) + " of " + string(size)
        Ty.Failure.Clash(left, right) =>
            let one <- shape(left)
            let two <- shape(right)
            return "clash " + one + " " + two
        Ty.Failure.Cyclic(unknown, part, left, right) =>
            let one <- shape(unknown)
            let two <- shape(part)
            let three <- shape(left)
            let four <- shape(right)
            return "cyclic " + one + " " + two + " " + three + " " + four
        Ty.Failure.NoRule(Ty.Judgment.Ty, inputs) =>
            let given <- listed(inputs)
            return "no rule" + given
        Ty.Failure.Exhausted(Ty.Judgment.Ty, budget) =>
            return "exhausted " + string(budget)
        Ty.Failure.OutsideFragment(_, _) =>
            return "outside"
        Ty.Failure.Undetermined(result) =>
            let one <- shape(result)
            return "undetermined " + one

define named(rule : Ty.Rule) : String !{} =
    case rule
        Ty.Rule.var =>
            return "var"
        Ty.Rule.lam =>
            return "lam"
        Ty.Rule.app =>
            return "app"
        Ty.Rule.c =>
            return "c"

define listed(items : Ty.Inputs) : String !{} =
    case items
        Ty.Inputs.Nil =>
            return ""
        Ty.Inputs.Cons(head, tail) =>
            let one <- shape(head)
            let rest <- listed(tail)
            return " " + one + rest

define shape(t : Ty.Open) : String !{} =
    case t
        Ty.Open.Base(n) =>
            let one <- shape(n)
            return "Base(" + one + ")"
        Ty.Open.Arr(a, b) =>
            let one <- shape(a)
            let two <- shape(b)
            return "Arr(" + one + "," + two + ")"
        Ty.Open.Const(n) =>
            let one <- shape(n)
            return "Const(" + one + ")"
        Ty.Open.App(f, a) =>
            let one <- shape(f)
            let two <- shape(a)
            return "App(" + one + "," + two + ")"
        Ty.Open.Lam(body) =>
            let one <- shape(body)
            return "Lam(" + one + ")"
        Ty.Open.Term.var(i) =>
            return "#" + string(i)
        Ty.Open.Name.value(s) =>
            return s
        Ty.Unknown(n) =>
            return "?" + string(n)
        Ty.Context(entries) =>
            let given <- listed(entries)
            return "[" + given + "]"

define inferred(t : Lambda.Term) : String !{} =
    let r <- Ty.infer(t)
    case r
        Ok(_) =>
            return "ok"
        Err(f) =>
            reason(f)

define explained(t : Lambda.Term, ty : Lambda.Type) : String !{} =
    let r <- Ty.explain(t, ty)
    case r
        Ok =>
            return "ok"
        Err(f) =>
            reason(f)

define message(t : Lambda.Term) : String !{} =
    let r <- Ty.infer(t)
    case r
        Ok(_) =>
            return "ok"
        Err(f) =>
            Ty.Failure.show(f)
"""

C: HostValue = {"Const": ("c",)}
D: HostValue = {"Const": ("d",)}
X: HostValue = {"var": (0,)}


def _lam(body: HostValue) -> HostValue:
    """An abstraction."""
    return {"Lam": (body,)}


def _app(function: HostValue, argument: HostValue) -> HostValue:
    """An application."""
    return {"App": (function, argument)}


def _compile(source: str) -> QiecModule:
    """The checked module of a source."""
    module = loads(source).qiec
    assert module is not None
    return module


@cache
def _modules() -> tuple[QiecModule, QiecModule]:
    """The typing judgment with its readers, as checked and as lowered."""
    module = _compile(LAMBDA + READERS)
    lowered = deserialize(dumps(first_order_module(module)))
    assert isinstance(lowered, QiecModule)
    return module, lowered


CASES = {
    "a clash two rules deep": (
        _lam(_app(C, X)),
        "lam0 app0 c clash Base(o) Arr(?0,?1)",
        "rule 'c': cannot unify Base('o') with Arr(?0, ?1)",
    ),
    "the second premise": (
        _app(_lam(_app(X, X)), C),
        "app0 lam0 app1 var0 cyclic ?0 Arr(?0,?1) ?0 Arr(?0,?1)",
        "cannot unify ?0 with Arr(?0, ?1)",
    ),
    "an unlisted constant": (
        _lam(D),
        "lam0 no rule [ ?0] Const(d)",
        "no rule concludes Ty from the inputs [[?0], Const('d')]",
    ),
    "an index outside the context": (
        _lam({"var": (4,)}),
        "lam0 var0 unbound 4 of 1",
        "variable 4 is outside a context of 1",
    ),
    "an output that is not determined": (
        _lam(X),
        "undetermined Arr(?0,?0)",
        "the output Arr(?0, ?0) is not determined",
    ),
}


@pytest.mark.parametrize("name", CASES)
def test_a_failure_is_read_with_its_rules_and_premises(name: str) -> None:
    """The value names the rules, the premises and the terms, and shows as text."""
    term, reason, message = CASES[name]
    for module in _modules():
        assert invoke_entry(module, "inferred", (term,)).value == reason
        assert invoke_entry(module, "message", (term,)).value == message


def test_explain_reads_the_failure_of_a_check() -> None:
    """The arguments are those of `check`, and the output is compared last."""
    base: HostValue = {"Base": ("o",)}
    arrow: HostValue = {"Arr": (base, base)}
    for module in _modules():

        def explained(term: HostValue, type_: HostValue) -> HeldValue:
            return invoke_entry(module, "explained", (term, type_)).value

        assert explained(C, base) == "ok"
        assert explained(_lam(X), arrow) == "ok"
        assert explained(C, arrow) == "c clash Base(o) Arr(Base(o),Base(o))"
        assert explained(_lam(C), base) == "lam clash Arr(?0,?1) Base(o)"


DECLARES = """syntax Table
    sorts
        Entries : object
        Name : data
        Size : data [type=Int]
    constructors
        NoEntries : Entries
        Entry : Name, Size, Entries -> Entries

judgment Declares(entries : Entries in, name : Name in, size : Size out)
    rule here : |- Declares(Entry(n, s, rest), n, s)
    rule there : Declares(rest, n, s) |- Declares(Entry(m, q, rest), n, s)

judgment Both(entries : Entries in, one : Name in, two : Name in, size : Size in)
    rule both : Declares(e, m, s), Declares(e, n, s) |- Both(e, m, n, s)
    rule either : Declares(e, m, s) |- Both(e, m, n, s)

define sought(name : String) : String !{} =
    let r <- Declares.infer(Entry("a", 1, Entry("b", 2, NoEntries)), name)
    case r
        Ok(size) =>
            return string(size)
        Err(Declares.Failure.Within(Declares.Rule.there, _, Declares.Failure.Within(Declares.Rule.there, _, Declares.Failure.NoRule(_, Declares.Inputs.Cons(Declares.Open.NoEntries, Declares.Inputs.Cons(Declares.Open.Name.value(n), Declares.Inputs.Nil)))))) =>
            return "no " + n
        Err(f) =>
            Declares.Failure.show(f)

define both(size : Int) : String !{} =
    let r <- Both.explain(Entry("a", 1, Entry("b", 2, NoEntries)), "a", "b", size)
    case r
        Ok =>
            return "ok"
        Err(Both.Failure.Within(Both.Rule.both, 0, Both.Failure.Concluding(Both.Rule.Declares.here, Both.Failure.Clash(Both.Open.Size.value(given), Both.Open.Size.value(asked))))) =>
            return string(given) + " for " + string(asked)
        Err(f) =>
            Both.Failure.show(f)
"""


def test_an_unlisted_name_fails_at_the_end_of_the_list() -> None:
    """`here` does not match another name, so the last step is `there`."""
    module = _compile(DECLARES)
    assert invoke_entry(module, "sought", ("b",)).value == "2"
    assert invoke_entry(module, "sought", ("zz",)).value == "no zz"


def test_the_first_of_two_failing_rules_is_reported() -> None:
    """Both rules match every input. At 1 the second succeeds; at 3 both fail.

    `both` fails at its first premise there, `a` having size 1, which a rule
    of another judgment concludes.
    """
    module = _compile(DECLARES)
    assert invoke_entry(module, "both", (1,)).value == "ok"
    assert invoke_entry(module, "both", (3,)).value == "1 for 3"


def test_an_exhausted_budget_is_a_reason() -> None:
    """Derivations of height two are found and higher ones are not."""
    source = LAMBDA.replace("ty : Type out)", "ty : Type out) [budget=2]").replace(
        "    rule c :", "    rule same : Ty(ctx, t, A) |- Ty(ctx, t, A)\n    rule c :"
    ) + READERS.replace(
        "        Ty.Rule.c =>",
        '        Ty.Rule.same =>\n            return "same"\n        Ty.Rule.c =>',
    )
    module = _compile(source)
    assert invoke_entry(module, "explained", (C, {"Base": ("o",)})).value == "ok"
    deep = invoke_entry(module, "inferred", (_lam(_app(C, X)),)).value
    assert deep == "lam0 app0 exhausted 2"


def test_a_misspelled_rule_is_refused() -> None:
    """The rules are a closed family, so a name of none is an error."""
    with pytest.raises(ValueError, match="Ty.Rule.apply"):
        _compile(LAMBDA + READERS.replace("Ty.Rule.app ", "Ty.Rule.apply "))


def test_a_case_that_leaves_out_a_rule_is_refused() -> None:
    """The cases of `Ty.Rule` are the rules of the declaration."""
    source = READERS.replace('        Ty.Rule.lam =>\n            return "lam"\n', "")
    with pytest.raises(ValueError, match="Ty.Rule.lam"):
        _compile(LAMBDA + source)


def test_a_failure_derives_its_fold() -> None:
    """A generated family has instances as a declared one does."""
    module = _compile(
        LAMBDA
        + """
deriving (Fold) for Ty.Failure

define depth(t : Lambda.Term) : Int !{} =
    let r <- Ty.infer(t)
    case r
        Ok(_) =>
            return 0
        Err(f) =>
            Ty.Failure.fold[Int](within, concluding, unbound, clash, cyclic, no_rule, exhausted, outside, undetermined, f)
where
    define within(rule : Ty.Rule, premise : Int, inner : Int) : Int !{} =
        return inner + 1
    define concluding(rule : Ty.Rule, inner : Int) : Int !{} =
        return inner
    define unbound(index : Int, size : Int) : Int !{} =
        return 0
    define clash(left : Ty.Open, right : Ty.Open) : Int !{} =
        return 0
    define cyclic(unknown : Ty.Open, part : Ty.Open, left : Ty.Open, right : Ty.Open) : Int !{} =
        return 0
    define no_rule(judgment : Ty.Judgment, inputs : Ty.Inputs) : Int !{} =
        return 0
    define exhausted(judgment : Ty.Judgment, budget : Int) : Int !{} =
        return 0
    define outside(left : Ty.Open, right : Ty.Open) : Int !{} =
        return 0
    define undetermined(result : Ty.Open) : Int !{} =
        return 0
"""
    )
    assert invoke_entry(module, "depth", (_lam(_app(C, X)),)).value == 2
    assert invoke_entry(module, "depth", (D,)).value == 0


def test_the_failure_of_an_imported_judgment_is_read() -> None:
    """The families are named through the module that declares the judgment."""
    inner = LAMBDA.replace("syntax Lambda", "export syntax Lambda").replace(
        "judgment Ty", "export judgment Ty"
    )
    body = "".join(f"    {line}\n" if line else "\n" for line in inner.splitlines())
    module = _compile(
        "module M\n"
        + body
        + """
define blamed(t : M.Lambda.Term) : String !{} =
    let r <- M.Ty.infer(t)
    case r
        Err(M.Ty.Failure.Within(M.Ty.Rule.app, 0, M.Ty.Failure.Concluding(M.Ty.Rule.c, M.Ty.Failure.Clash(M.Ty.Open.Base(M.Ty.Open.Name.value(name)), _)))) =>
            return name
        Err(f) =>
            M.Ty.Failure.show(f)
        Ok(_) =>
            return "ok"

define listed() : String !{} =
    blamed(M.Const("c"))

define argument() : String !{} =
    blamed(M.App(M.Const("c"), M.Const("c")))

define under_a_binder() : String !{} =
    blamed(M.Lam(M.App(M.Const("c"), M.Lambda.Term.var(0))))
"""
    )
    assert invoke_entry(module, "listed", ()).value == "ok"
    assert invoke_entry(module, "argument", ()).value == "o"
    shown = invoke_entry(module, "under_a_binder", ()).value
    assert isinstance(shown, str)
    assert shown.startswith("rule 'c': cannot unify ")


def test_two_rules_of_one_name_are_refused_where_a_failure_is_read() -> None:
    """`J.Rule.r` names one rule; `check` alone asks for no such name."""
    twice = LAMBDA + '    rule c : |- Ty(ctx, Const("e"), Base("e"))\n'
    checked = (
        '\ndefine typed(t : Lambda.Term) : Bool !{} =\n    Ty.check(t, Base("e"))\n'
    )
    module = _compile(twice + checked)
    assert bool(invoke_entry(module, "typed", ({"Const": ("e",)},)).value)
    with pytest.raises(ValueError, match="'Ty.Rule.c' would stand for two rules"):
        _compile(twice + READERS)


def test_a_module_that_reads_no_failure_declares_no_family() -> None:
    """`check` alone generates nothing under the judgment."""
    module = _compile(
        LAMBDA + '\ndefine typed() : Bool !{} =\n    Ty.check(Const("c"), Base("o"))\n'
    )
    assert not any(family.name.startswith("Ty.") for family in module.families)
