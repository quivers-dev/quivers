"""No two passes of the elaborator define one method name by accident.

`_Elaborator` is assembled from pass classes, and a method name defined by
two passes neither of which derives from the other resolves to whichever
comes first in the method resolution order: the other definition is
silently shadowed, and its callers receive the wrong method. A name two
passes share must be defined by `_Elaborator` itself, which states the
dispatch.
"""

from __future__ import annotations

from quivers.dsl.qiec_lowering import _Elaborator


def _dunder(name: str) -> bool:
    return name.startswith("__") and name.endswith("__")


def shared_names(assembled: type) -> dict[str, list[str]]:
    """The names two unrelated bases define and the assembled class does not.

    Parameters
    ----------
    assembled : type
        A class assembled from bases.

    Returns
    -------
    dict[str, list[str]]
        Each such name, with the names of the classes that define it, in
        method resolution order.
    """
    bases = [item for item in assembled.__mro__ if item not in (assembled, object)]
    defining: dict[str, list[type]] = {}
    for base in bases:
        for name in vars(base):
            if not _dunder(name):
                defining.setdefault(name, []).append(base)
    return {
        name: [item.__name__ for item in classes]
        for name, classes in defining.items()
        if name not in vars(assembled)
        and any(
            not issubclass(first, second) and not issubclass(second, first)
            for index, first in enumerate(classes)
            for second in classes[index + 1 :]
        )
    }


def test_no_method_name_is_defined_by_two_unrelated_passes() -> None:
    assert shared_names(_Elaborator) == {}


def test_the_check_finds_a_shadowed_method() -> None:
    """The control: two unrelated passes defining one name are reported."""

    class First:
        def walk(self) -> int:
            return 1

    class Second:
        def walk(self) -> int:
            return 2

    class Derived(First):
        def walk(self) -> int:
            return 3

    class Assembled(First, Second):
        pass

    class Stated(First, Second):
        def walk(self) -> int:
            return Second.walk(self)

    class Layered(Derived, First):
        pass

    assert shared_names(Assembled) == {"walk": ["First", "Second"]}
    assert shared_names(Stated) == {}
    assert shared_names(Layered) == {}
