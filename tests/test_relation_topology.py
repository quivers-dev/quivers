"""The topology records are validated, value-compared didactic models."""

import copy
import pickle

import didactic.api as dx
import pytest

from quivers.core.objects import FinSet, StringSet
from quivers.core.relations import Arc, Boundary, RelationTopology

_TAPE = StringSet(alphabet=FinSet(name="letters", cardinality=2))


def _topology(**changes):
    fields = dict(
        tapes=(_TAPE, _TAPE),
        input_tapes=1,
        n_states=3,
        arcs=(
            Arc(source=0, target=1, labels=(0, None), weight=0),
            Arc(source=1, target=2, labels=(None, 1), weight=1),
            Arc(source=0, target=1, labels=(1, 0), weight=0),
            Arc(source=0, target=2, labels=(None, None), weight=1),
        ),
        initial=(Boundary(state=0, weight=2),),
        final=(Boundary(state=2, weight=2),),
        weight_names=("a", "b", "unit"),
    )
    fields.update(changes)
    return RelationTopology(**fields)


def test_records_compare_and_hash_by_value_and_survive_copy_and_pickle():
    topology = _topology()
    again = _topology()
    assert topology == again and hash(topology) == hash(again)
    assert topology != _topology(weight_names=("a", "b", "one"))
    assert Arc(source=0, target=1, labels=(0,), weight=0) != Arc(
        source=0, target=1, labels=(None,), weight=0
    )
    for restored in (copy.deepcopy(topology), pickle.loads(pickle.dumps(topology))):
        assert restored == topology
        assert restored._final_slots == {2: 2}


def test_with_builds_a_validated_record():
    topology = _topology()
    arcs = topology.arcs[:2]
    trimmed = topology.with_(arcs=arcs)
    assert trimmed.arcs == arcs and trimmed.initial == topology.initial
    erased = topology.arcs[0].with_(labels=(None, None))
    assert erased.labels == (None, None) and erased.weight == 0
    # two states admit the IDs 0 and 1; the final boundary at state 2 is
    # the first record out of range
    with pytest.raises(dx.ValidationError, match="invalid state ID 2"):
        topology.with_(n_states=2, arcs=topology.arcs)
    with pytest.raises(dx.ValidationError, match="must be nonnegative"):
        topology.arcs[0].with_(target=-1)


def test_the_label_index_groups_arcs_by_their_first_symbol():
    topology = _topology()
    # arcs 0 and 2 leave state 0 with a symbol on tape 0, ordered by
    # their encoded labels; arc 3 writes nothing and arc 1 starts on tape 1
    assert dict(topology._by_label) == {
        (0, 0, 0): (0,),
        (0, 0, 1): (2,),
        (1, 1, 1): (1,),
        (0, -1, -1): (3,),
    }
    found = list(topology._candidate_arcs(0, ((1,), ()), (0, 0)))
    assert found == [3, 2]


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"tapes": ()}, "one or more StringSet tapes"),
        ({"tapes": [_TAPE, _TAPE]}, "tapes"),
        ({"input_tapes": 3}, "input_tapes must be between"),
        ({"n_states": -1}, "n_states must be a nonnegative integer"),
        ({"weight_names": ("a", "a", "unit")}, "weight slot names must be distinct"),
        ({"weight_names": ("a", "", "unit")}, "nonempty strings"),
        ({"initial": (Boundary(state=0, weight=2),) * 2}, "at most once"),
        ({"final": (Boundary(state=3, weight=2),)}, "invalid state ID 3"),
        ({"final": (Boundary(state=2, weight=3),)}, "invalid weight slot 3"),
        (
            {"arcs": (Arc(source=0, target=1, labels=(0,), weight=0),)},
            "exactly one label per tape",
        ),
        (
            {"arcs": (Arc(source=0, target=1, labels=(2, None), weight=0),)},
            "invalid symbol 2 on tape 0",
        ),
        ({"arcs": ((0, 1, (0, None), 0),)}, "Arc records"),
    ],
)
def test_a_malformed_topology_is_refused(changes, message):
    with pytest.raises(dx.ValidationError, match=message):
        _topology(**changes)


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"source": True, "target": 0, "labels": (0,), "weight": 0}, "an int"),
        ({"source": 0, "target": 0, "labels": [0], "weight": 0}, "labels"),
        ({"source": 0, "target": 0, "labels": (-1,), "weight": 0}, "nonnegative"),
        ({"source": 0, "target": 0, "labels": (0.0,), "weight": 0}, "an int"),
    ],
)
def test_a_malformed_arc_is_refused(fields, message):
    with pytest.raises(dx.ValidationError, match=message):
        Arc(**fields)
    with pytest.raises(dx.ValidationError, match="an int"):
        Boundary(state=0, weight=1.0)
