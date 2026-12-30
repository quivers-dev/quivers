"""Structural views whose templates fix a data field.

A view sends a theory operation to an item template; below the template's
head an argument may be data, a constructor of a type the slot holds or a
string, as in ``fork(x, y) => node(Plain, x, y)``. The law then acts only
on nodes whose field has that value. These tests take exchange for one mode
of a multimodal Lambek calculus and require it to hold for that mode and
not for another, and pin the refusals of a template that names no
constructor or writes a variable at a data slot.
"""

import pytest

from quivers.dsl import loads
from quivers.dsl.meta import expand_meta
from quivers.dsl.modules import MappingLoader, interpret_source
from quivers.dsl.compiler._prelude import CompileError
from quivers.testing.runner import check_module, run_test
from tests._qvr_outcomes import outcome

HEAD = """import std.semiring

object Domain : FinSet 1

family Mode : Type deriving (Eq, Show)
    constructor Plain : Mode
    constructor Named : String -> Mode

family Direction : Type deriving (Eq, Show)
    constructor Leftward : Direction
    constructor Rightward : Direction

family Formula : Type deriving (Eq, Show)
    constructor Atom : String -> Formula
    constructor Slash : Direction, Mode, Formula, Formula -> Formula

theory NL
    sorts Structure
    operations
        fork : Structure, Structure -> Structure

theory NLP
    include NL
    equations
        exchange : fork(x, y) = fork(y, x)

deduction signature Lambek
    atoms need, sub, done
    constructor hyp : Formula -> Item
    constructor node : Mode, Item, Item -> Item
    rule demand : need(G, C) |- sub(G)
    rule left_part : sub(node(M, X, Y)) |- sub(X)
    rule right_part : sub(node(M, X, Y)) |- sub(Y)
    rule axiom : sub(hyp(A)) |- done(hyp(A), A)
    rule over_elim : done(X, Slash(Rightward, M, A, B)), done(Y, B), sub(node(M, X, Y)) |- done(node(M, X, Y), A)
    rule over_argument : done(X, Slash(Rightward, M, A, B)), sub(node(M, X, Y)) |- need(Y, B)
"""

VIEW = """
view {name} : NLP -> Lambek
    Structure => Item
    fork(x, y) => {template}
"""

RUN = """
deduction D[W = std.semiring.Boolean] : Domain -> Domain
    extends Lambek, {name}

define proves(g : D.Item, c : Formula) : Int !{{}} =
    let facts = D.weighted_cons(D.need(g, c), true, D.weighted_nil)
    let r <- D.Certificate.search(facts, D.done(g, c), 2000, 200000, D.SearchOrder.Earliest)
    case r
        D.WitnessResult.Proved(_) =>
            return 1
        D.WitnessResult.Refuted =>
            return 2
        _ =>
            return 3

test "exchange for its own mode only" =
    let a = Atom("a")
    let b = Atom("b")
    let plain = Slash(Rightward, Plain, a, b)
    let j = Slash(Rightward, Named("j"), a, b)
    let k = Slash(Rightward, Named("k"), a, b)
    expect proves(D.node(Plain, D.hyp(b), D.hyp(plain)), a) == {plain}
    expect proves(D.node(Named("j"), D.hyp(b), D.hyp(j)), a) == {j}
    expect proves(D.node(Named("k"), D.hyp(b), D.hyp(k)), a) == 2
    expect proves(D.node(Plain, D.hyp(plain), D.hyp(b)), a) == 1
"""


def _source(template: str, plain: int, j: int) -> str:
    """A module taking exchange through one template.

    Parameters
    ----------
    template : str
        The image of ``fork(x, y)``.
    plain, j : int
        The answer expected for the exchanged sequent in the plain mode and
        in the mode ``Named("j")``: 1 proved, 2 refuted.

    Returns
    -------
    str
        The module.
    """
    return (
        HEAD
        + VIEW.format(name="exchange_view", template=template)
        + RUN.format(name="exchange_view", plain=plain, j=j)
    )


def _status(source: str) -> str:
    """The outcome of the module's test.

    Parameters
    ----------
    source : str
        The module.

    Returns
    -------
    str
        The test's status.
    """
    flat = interpret_source(source, loader=MappingLoader({}))
    expansion = expand_meta(flat.module, module_name="main", file_path="main.qvr")
    checked = check_module(expansion.module, "main.qvr")
    (test,) = expansion.module.tests
    return outcome(run_test(checked, test))


@pytest.mark.parametrize(
    ("template", "plain", "j"),
    [("node(Plain, x, y)", 1, 2), ('node(Named("j"), x, y)', 2, 1)],
)
def test_a_law_acts_on_the_nodes_its_template_fixes(template: str, plain: int, j: int):
    """Mutation caught: a template whose data field matches any value, or
    a string field compared as a label, exchanges nodes of every mode or
    of none."""
    assert _status(_source(template, plain, j)) == "passed"


@pytest.mark.parametrize(
    ("template", "message"),
    [
        (
            "node(Plin, x, y)",
            "'Plin' is neither an atom of 'Lambek', a constructor of a data type "
            "its slot holds, nor a variable of the operation",
        ),
        (
            'node(x, y, hyp(Atom("c")))',
            "variable 1 of operation 'fork' stands for a structure, an item, "
            "and is written where a value of Mode is expected",
        ),
    ],
)
def test_a_template_with_no_such_data_is_refused(template: str, message: str):
    """A name below a template's head is an atom, a constructor of the type
    its slot holds, or a variable of the operation; a variable stands for a
    structure, so it is never data."""
    with pytest.raises(CompileError) as raised:
        loads(_source(template, 1, 2))
    assert message in str(raised.value)


IMPORTED_RUN = """
deduction D[W = std.semiring.Boolean] : Domain -> Domain
    extends Lambek, exchange_view

define proves(g : D.Item, c : Formula) : Int !{} =
    let facts = D.weighted_cons(D.need(g, c), true, D.weighted_nil)
    let r <- D.Certificate.search(facts, D.done(g, c), 2000, 200000, D.SearchOrder.Earliest)
    case r
        D.WitnessResult.Proved(_) =>
            return 1
        D.WitnessResult.Refuted =>
            return 2
        _ =>
            return 3

export define exchanged() : Bool !{} =
    let a = Atom("a")
    let b = Atom("b")
    let j = Slash(Rightward, Named("j"), a, b)
    let k = Slash(Rightward, Named("k"), a, b)
    let named <- proves(D.node(Named("j"), D.hyp(b), D.hyp(j)), a)
    let other <- proves(D.node(Named("k"), D.hyp(b), D.hyp(k)), a)
    if named == 1 then
        return other == 2
    else
        return false
"""


def test_an_imported_view_reads_its_template_in_its_module():
    """Mutation caught: a template's constructor compared with the flat
    name, which the importing program has qualified by the view's module."""
    library = (
        HEAD
        + VIEW.format(name="exchange_view", template='node(Named("j"), x, y)')
        + IMPORTED_RUN
    )
    root = 'import pkg.calc as K\n\ntest "imported" =\n    expect K.exchanged()\n'
    flat = interpret_source(root, loader=MappingLoader({"pkg.calc": library}))
    expansion = expand_meta(flat.module, module_name="main", file_path="main.qvr")
    checked = check_module(expansion.module, "main.qvr")
    (test,) = expansion.module.tests
    assert outcome(run_test(checked, test)) == "passed"
