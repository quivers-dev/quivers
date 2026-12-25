"""The meta phase reads each meta computation's calls once per run.

Every deriving request records the closure of the meta computations its
handler reaches. The calls of a meta computation do not change during a
run, so they are read off its syntax once and kept: the number of walks over
a declaration's syntax does not grow with the number of requests.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable

import pytest

from quivers._values import HeldValue
from quivers.dsl import parse
from quivers.dsl.ast_nodes.qiec import QiecComputationDecl
from quivers.dsl.meta import phase

_WALK = phase._nodes
"""The meta phase's syntax walk, as the module defines it."""

_FAMILY = """family {name} : Type deriving (Eq, Ord, Hash, Show, Fold)
    constructor {name}Leaf : Int -> {name}
    constructor {name}Node : {name}, {name} -> {name}
"""


def _walks(monkeypatch: pytest.MonkeyPatch, families: int) -> Counter[int]:
    """Expand a module of deriving families, counting walks per declaration.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        The fixture that restores the syntax walk.
    families : int
        How many families, each deriving five classes.

    Returns
    -------
    Counter[int]
        For each meta computation declaration walked, by object identity,
        how many walks over its syntax the expansion made.
    """
    walks: Counter[int] = Counter()

    def counted(root: HeldValue) -> Iterable[HeldValue]:
        """Walk a root's syntax, counting a walk over a meta computation.

        Parameters
        ----------
        root : HeldValue
            The syntax node or tuple walked.

        Returns
        -------
        Iterable[HeldValue]
            The nodes the walk meets.
        """
        if isinstance(root, QiecComputationDecl):
            walks[id(root)] += 1
        return _WALK(root)

    monkeypatch.setattr(phase, "_nodes", counted)
    source = "\n".join(_FAMILY.format(name=f"T{index}") for index in range(families))
    path = f"closure{families}.qvr"
    phase.expand_meta(
        parse(source, file_path=path), module_name=f"closure{families}", file_path=path
    )
    return walks


def test_walks_per_declaration_do_not_grow_with_the_requests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    one = _walks(monkeypatch, 1)
    three = _walks(monkeypatch, 3)
    assert one and three
    assert max(three.values()) == max(one.values())
    assert max(three.values()) <= 2
