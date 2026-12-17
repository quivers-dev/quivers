"""Natural-number fields of recursive index constructors."""

import didactic.api as dx
import pytest

from quivers.qiec.content_hash import alpha_hash
from quivers.qiec.index_maps import IndexMap, IndexMapClause
from quivers.qiec.execution import _parse_static
from quivers.qiec.kinds import NAT, IndexBinder, UserIndexSort
from quivers.qiec.module import QiecModule
from quivers.qiec.rules import RuleError, _static, evaluate_index, match_index
from quivers.qiec.serialization import dumps, fingerprint, loads
from quivers.qiec.types import IndexConstructor, IndexLiteral, IndexVariable

TERM = UserIndexSort(
    name="Store",
    constructors=("nil", "hold"),
    arities=(0, 3),
    nat_fields=((1, 0), (1, 1)),
)


def test_closed_layout_round_trip_and_identity() -> None:
    homogeneous = TERM.with_(nat_fields=())
    assert "nat_fields" not in dumps(homogeneous)
    assert loads(dumps(homogeneous)) == homogeneous
    # Recorded on the unextended 0.91.0 kernel.
    assert fingerprint(homogeneous) == (
        "e89623bfde4f8526c1ce3c34685fa0cfecc3151821bd1555167e3d1a1b344ae3"
    )
    assert alpha_hash(homogeneous) == (
        "aca957114ae3331dcefa36a0bc92cabac27b94f7c1dcde4cf405757947a6e1f2"
    )
    assert homogeneous != TERM
    assert alpha_hash(TERM) != alpha_hash(homogeneous)
    assert TERM.argument_sorts("hold", 3) == (NAT, NAT, TERM)
    assert homogeneous.argument_sorts("hold", 3) == (homogeneous,) * 3
    ground = ("hold", 1, 2, ("hold", 0, 1, "nil"))
    tree = _static(ground, TERM)
    module = QiecModule(module="Store", source_protocol="test", index_sorts=(TERM,))
    binder = IndexBinder(name="store", sort=TERM)
    assert _parse_static(module, binder, "hold(1, 2, hold(0, 1, nil))") == tree
    assert loads(dumps(tree)) == tree
    assert evaluate_index(tree, {}) == ground
    assert isinstance(tree, IndexConstructor)
    i = IndexVariable(name="i", sort=NAT)
    tail = IndexVariable(name="tail", sort=TERM)
    pattern = tree.with_(arguments=(i, i, tail))
    assert not match_index(pattern, ground, {})
    binding = {}
    assert match_index(pattern, ("hold", 1, 1, ground), binding)
    assert binding == {"i": 1, "tail": ground}
    for fields in ((i, tail, tail), (i, i, i)):
        with pytest.raises(dx.ValidationError, match="wrong sort"):
            tree.with_(arguments=fields)
    with pytest.raises(dx.ValidationError, match="nonnegative"):
        _static(("hold", -1, 0, "nil"), TERM)


@pytest.mark.parametrize(
    "layout",
    [
        ((1, 1), (1, 0)),
        ((1, 0), (1, 0)),
        ((0, 0),),
        ((1, 3),),
        ((-1, 0),),
        ((1, -1),),
        ((2, 0),),
    ],
)
def test_closed_layout_refuses_invalid_fields(layout) -> None:
    with pytest.raises(dx.ValidationError, match="Nat field"):
        TERM.with_(nat_fields=layout)


def test_invalid_arity_rejected_before_expanding_field_sorts() -> None:
    huge = TERM.with_(arities=(0, 2**62))
    with pytest.raises(dx.ValidationError, match="expects"):
        IndexConstructor(name="hold", arguments=(), sort=huge)
    with pytest.raises(RuleError, match="expects"):
        _static(("hold", 1), huge)


def test_map_preserves_coordinates_and_checks_each_parameter_sort() -> None:
    target = TERM.with_(name="Other")
    i, j = (IndexVariable(name=name, sort=NAT) for name in ("i", "j"))
    x = IndexVariable(name="x", sort=target)
    leaf = IndexMapClause(
        constructor="nil", parameters=(), body=IndexLiteral(value="nil", sort=target)
    )
    body = IndexConstructor(name="hold", arguments=(j, i, x), sort=target)
    clause = IndexMapClause(constructor="hold", parameters=("i", "j", "x"), body=body)
    mapping = IndexMap(source=TERM, target=target, clauses=(leaf, clause))
    tree = _static(("hold", 1, 2, ("hold", 0, 1, "nil")), TERM)
    assert mapping.image(tree) == _static(("hold", 2, 1, ("hold", 1, 0, "nil")), target)
    assert isinstance(tree, IndexConstructor)
    opened = tree.with_(arguments=(i, j, tree.arguments[2]))
    assert evaluate_index(mapping.image(opened), {"i": 4, "j": 5}) == (
        "hold",
        5,
        4,
        ("hold", 1, 0, "nil"),
    )
    wrong = clause.with_(parameters=("x", "j", "i"))
    with pytest.raises(dx.ValidationError, match="wrong sort"):
        mapping.with_(clauses=(leaf, wrong))
