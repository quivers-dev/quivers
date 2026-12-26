"""Check CPython container lifetimes in the production worker and pytest."""


def check_deferred_cleanup():
    """Release deep ABI values twice and keep an independently held tail alive."""
    import weakref

    class Sentinel:
        pass

    for _ in range(2):
        leaf = Sentinel()
        alive = weakref.ref(leaf)
        value = {"fields": (leaf,)}
        del leaf
        for i in range(20_000):
            if i == 256:
                tail = value
            value = {"fields": (i, value)}
        del value
        assert alive() is not None
        del tail
        assert alive() is None
