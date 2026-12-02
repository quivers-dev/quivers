"""A demand-driven query engine with red-green invalidation and early cutoff.

A compilation is a set of *queries*: functions of a key (``parse`` of a
module, ``check`` of a module, ``interface`` of a module, ...) that read
*inputs* (source text) and other queries. The engine memoizes every query
result together with the queries and inputs it read, its *fingerprint* (a
digest of the result), and two revisions: when it was last verified and when
it last changed.

Setting an input to a value with a new fingerprint starts a new revision.
Asking for a query then walks its recorded dependencies in the order it read
them: if none changed after the result was last verified, the result is
*green* and is reused without running the query. Otherwise the query runs
again, and if its new result has the old fingerprint the result is
*backdated* (early cutoff): its change revision stays where it was, so the
queries that read it stay green. This is the scheme of Salsa and of rustc's
incremental compilation, a constructive-trace build system in the
terminology of Mokhov, Mitchell, and Peyton Jones
([2018](https://doi.org/10.1145/3236774)).

A query declared with a [`QueryCodec`][quivers.incremental.queries.QueryCodec]
is also persisted in an [`ArtifactStore`][quivers.incremental.store.ArtifactStore]:
its result and the fingerprints of its dependencies survive the process, and
a later engine reuses the stored result when every dependency still has the
recorded fingerprint, without running the query.

Every step is recorded in [`QueryEngine.log`][quivers.incremental.queries.QueryEngine.log],
which is how a caller (or a test) sees exactly what was recomputed.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
import json
from typing import Literal

import didactic.api as dx

from quivers.incremental.store import ArtifactStore
from quivers.qiec.content_hash import content_digest, tagged_digest

type QueryAction = Literal["input", "execute", "cutoff", "green", "load"]
"""What the engine did for one query key:

- ``input``: an input took a value with a new fingerprint;
- ``execute``: a query ran and its result changed (or was new);
- ``cutoff``: a query ran and its result kept its fingerprint, so it was
  backdated and its dependents stay valid;
- ``green``: a query was verified without running;
- ``load``: a query's result was reused from the persistent store after its
  recorded dependencies were verified, without running.
"""


class QueryError(RuntimeError):
    """A query cannot be answered: an unset input or a dependency cycle."""


class QueryEvent(dx.Model):
    """One step of the engine.

    Parameters
    ----------
    revision : int
        The engine revision the step happened at.
    action : QueryAction
        What the engine did.
    query : str
        The query or input name.
    key : str
        The key within it.
    """

    revision: int
    action: QueryAction
    query: str
    key: str


class QueryCodec[V]:
    """How a query's results are written to and read from the store.

    Parameters
    ----------
    encode : Callable[[V], bytes]
        Serialize a result.
    decode : Callable[[bytes], V]
        Read a serialized result back.
    version : str
        The codec's format version. It is part of every stored record's
        address, so a change of format never reads an old record.
    """

    def __init__(
        self,
        encode: Callable[[V], bytes],
        decode: Callable[[bytes], V],
        version: str,
    ) -> None:
        self.encode = encode
        self.decode = decode
        self.version = version


class _Memo[V]:
    """A memoized result.

    Parameters
    ----------
    value : V
        The result.
    fingerprint : str
        Its digest.
    verified_at : int
        The last revision it was known to be current at.
    changed_at : int
        The revision its fingerprint last changed at.
    dependencies : tuple[tuple[QueryTable, str], ...]
        What it read, in reading order.
    """

    def __init__(
        self,
        value: V,
        fingerprint: str,
        verified_at: int,
        changed_at: int,
        dependencies: tuple[tuple[QueryTable, str], ...],
    ) -> None:
        self.value = value
        self.fingerprint = fingerprint
        self.verified_at = verified_at
        self.changed_at = changed_at
        self.dependencies = dependencies


class QueryTable(ABC):
    """An input or query table of an engine.

    Parameters
    ----------
    engine : QueryEngine
        The owning engine.
    name : str
        The table's name, unique in the engine.
    """

    def __init__(self, engine: QueryEngine, name: str) -> None:
        self.engine = engine
        self.name = name

    @abstractmethod
    def refresh(self, key: str) -> tuple[int, str]:
        """Bring one key up to date.

        Parameters
        ----------
        key : str
            The key.

        Returns
        -------
        tuple[int, str]
            The revision its value last changed at and its fingerprint.
        """


class Input[V](QueryTable):
    """A table of values set from outside the engine.

    Parameters
    ----------
    engine : QueryEngine
        The owning engine.
    name : str
        The input's name.
    fingerprint : Callable[[V], str]
        The digest of a value; a value with the old digest is no change.
    """

    def __init__(
        self, engine: QueryEngine, name: str, fingerprint: Callable[[V], str]
    ) -> None:
        super().__init__(engine, name)
        self._fingerprint = fingerprint
        self._memos: dict[str, _Memo[V]] = {}

    def set(self, key: str, value: V) -> bool:
        """Set one key's value.

        Parameters
        ----------
        key : str
            The key.
        value : V
            The new value.

        Returns
        -------
        bool
            Whether the value changed: a value with the old fingerprint
            starts no new revision and invalidates nothing.
        """
        fingerprint = self._fingerprint(value)
        memo = self._memos.get(key)
        if memo is not None and memo.fingerprint == fingerprint:
            memo.value = value
            return False
        revision = self.engine.advance()
        self._memos[key] = _Memo(value, fingerprint, revision, revision, ())
        self.engine.record("input", self.name, key)
        return True

    def keys(self) -> tuple[str, ...]:
        """Every key that has a value.

        Returns
        -------
        tuple[str, ...]
            The keys, sorted.
        """
        return tuple(sorted(self._memos))

    def get(self, key: str) -> V:
        """Read one key, recording the read as a dependency.

        Parameters
        ----------
        key : str
            The key.

        Returns
        -------
        V
            The value.

        Raises
        ------
        QueryError
            If the key has never been set.
        """
        self.engine.read(self, key)
        return self._memo(key).value

    def _memo(self, key: str) -> _Memo[V]:
        """The memo of a set key.

        Parameters
        ----------
        key : str
            The key.

        Returns
        -------
        _Memo[V]
            Its memo.

        Raises
        ------
        QueryError
            If the key has never been set.
        """
        memo = self._memos.get(key)
        if memo is None:
            raise QueryError(f"input {self.name}[{key!r}] has no value")
        return memo

    def refresh(self, key: str) -> tuple[int, str]:
        """An input is always current.

        Parameters
        ----------
        key : str
            The key.

        Returns
        -------
        tuple[int, str]
            The revision the value was set at and its fingerprint.

        Raises
        ------
        QueryError
            If the key has never been set.
        """
        memo = self._memo(key)
        return memo.changed_at, memo.fingerprint


class Query[V](QueryTable):
    """A memoized function of a key.

    Parameters
    ----------
    engine : QueryEngine
        The owning engine.
    name : str
        The query's name.
    compute : Callable[[str], V]
        The function. It reads inputs and queries through their ``get``
        methods, which records them as its dependencies.
    fingerprint : Callable[[V], str]
        The digest of a result. Two results with one fingerprint are
        interchangeable for every reader, so the fingerprint must cover
        everything a reader of the result can observe.
    codec : QueryCodec[V] or None
        How results persist in the engine's store, or None to keep them in
        memory only.
    """

    def __init__(
        self,
        engine: QueryEngine,
        name: str,
        compute: Callable[[str], V],
        fingerprint: Callable[[V], str],
        codec: QueryCodec[V] | None,
    ) -> None:
        super().__init__(engine, name)
        self._compute = compute
        self._fingerprint = fingerprint
        self._codec = codec
        self._memos: dict[str, _Memo[V]] = {}

    def get(self, key: str) -> V:
        """Answer the query, recording the read as a dependency.

        Parameters
        ----------
        key : str
            The key.

        Returns
        -------
        V
            The current result.

        Raises
        ------
        QueryError
            If answering it needs its own answer, or reads an unset input.
        """
        self.engine.read(self, key)
        return self._ensure(key).value

    def fingerprint(self, key: str) -> str:
        """The fingerprint of the current result.

        Parameters
        ----------
        key : str
            The key.

        Returns
        -------
        str
            The digest, computing the result if needed (without recording a
            dependency).
        """
        return self._ensure(key).fingerprint

    def refresh(self, key: str) -> tuple[int, str]:
        """Bring one key up to date.

        Parameters
        ----------
        key : str
            The key.

        Returns
        -------
        tuple[int, str]
            The revision its result last changed at and its fingerprint.
        """
        memo = self._ensure(key)
        return memo.changed_at, memo.fingerprint

    def _ensure(self, key: str) -> _Memo[V]:
        """The memo of a key, current at the engine's revision.

        Parameters
        ----------
        key : str
            The key.

        Returns
        -------
        _Memo[V]
            The memo: reused when green, loaded from the store when its
            recorded dependencies still hold, otherwise recomputed.

        Raises
        ------
        QueryError
            On a dependency cycle or an unset input.
        """
        revision = self.engine.revision
        memo = self._memos.get(key)
        if memo is not None and memo.verified_at == revision:
            return memo
        if memo is not None and self._dependencies_unchanged(memo):
            memo.verified_at = revision
            self.engine.record("green", self.name, key)
            return memo
        if memo is None:
            loaded = self._load(key)
            if loaded is not None:
                self._memos[key] = loaded
                self.engine.record("load", self.name, key)
                return loaded
        return self._execute(key, memo)

    def _dependencies_unchanged(self, memo: _Memo[V]) -> bool:
        """Whether no dependency of a memo changed since it was verified.

        Parameters
        ----------
        memo : _Memo[V]
            The memo.

        Returns
        -------
        bool
            True when every dependency, brought up to date in reading order,
            last changed no later than the memo was verified. The walk stops
            at the first changed dependency, because a query that read it may
            read different things when it runs again.
        """
        for table, dependency in memo.dependencies:
            changed_at, _ = table.refresh(dependency)
            if changed_at > memo.verified_at:
                return False
        return True

    def _execute(self, key: str, previous: _Memo[V] | None) -> _Memo[V]:
        """Run the query and memoize its result.

        Parameters
        ----------
        key : str
            The key.
        previous : _Memo[V] or None
            The stale memo, whose change revision is kept when the new
            result has its fingerprint.

        Returns
        -------
        _Memo[V]
            The new memo.

        Raises
        ------
        QueryError
            On a dependency cycle or an unset input.
        """
        dependencies = self.engine.run(self, key, lambda: self._compute(key))
        value, reads = dependencies
        fingerprint = self._fingerprint(value)
        revision = self.engine.revision
        if previous is not None and previous.fingerprint == fingerprint:
            changed_at = previous.changed_at
            self.engine.record("cutoff", self.name, key)
        else:
            changed_at = revision
            self.engine.record("execute", self.name, key)
        memo = _Memo(value, fingerprint, revision, changed_at, reads)
        self._memos[key] = memo
        self._store(key, memo)
        return memo

    def _slot(self, key: str) -> str:
        """The store key of this query key's persisted record.

        Parameters
        ----------
        key : str
            The query key.

        Returns
        -------
        str
            A digest of the engine namespace, the query name, the codec
            version, and the key.
        """
        assert self._codec is not None
        return tagged_digest(
            "query-slot",
            [self.engine.namespace, self.name, self._codec.version, key],
        )

    def _store(self, key: str, memo: _Memo[V]) -> None:
        """Persist a memo when the query has a codec and the engine a store.

        Parameters
        ----------
        key : str
            The key.
        memo : _Memo[V]
            The memo.
        """
        store = self.engine.store
        if self._codec is None or store is None:
            return
        payload = self._codec.encode(memo.value)
        value_key = content_digest(payload)
        store.put("query-value", value_key, payload, label=f"{self.name}[{key}]")
        record = {
            "fingerprint": memo.fingerprint,
            "value": value_key,
            "dependencies": [
                [table.name, dependency, table.refresh(dependency)[1]]
                for table, dependency in memo.dependencies
            ],
        }
        store.put(
            "query-index",
            self._slot(key),
            json.dumps(record, sort_keys=True).encode(),
            label=f"{self.name}[{key}]",
        )

    def _load(self, key: str) -> _Memo[V] | None:
        """Reuse a persisted result whose recorded dependencies still hold.

        Parameters
        ----------
        key : str
            The key.

        Returns
        -------
        _Memo[V] or None
            The loaded memo, verified at the current revision, or None when
            nothing is stored or some dependency now has another fingerprint
            (in which case the query runs).
        """
        store = self.engine.store
        if self._codec is None or store is None:
            return None
        raw = store.get("query-index", self._slot(key))
        if raw is None:
            return None
        record = json.loads(raw)
        reads: list[tuple[QueryTable, str]] = []
        for table_name, dependency, fingerprint in record["dependencies"]:
            table = self.engine.table(table_name)
            try:
                _, current = table.refresh(dependency)
            except QueryError:
                return None
            if current != fingerprint:
                return None
            reads.append((table, dependency))
        payload = store.get("query-value", record["value"])
        if payload is None:
            return None
        revision = self.engine.revision
        return _Memo(
            self._codec.decode(payload),
            record["fingerprint"],
            revision,
            revision,
            tuple(reads),
        )


class QueryEngine:
    """The tables, revision, active frames, and log of one incremental build.

    Parameters
    ----------
    store : ArtifactStore or None
        Where queries with a codec persist their results, or None to keep
        everything in memory.
    namespace : str
        Separates this engine's persisted records from those of engines built
        with other query definitions (another engine version, say).
    """

    def __init__(
        self, *, store: ArtifactStore | None = None, namespace: str = "qvr"
    ) -> None:
        self.store = store
        self.namespace = namespace
        self.revision = 0
        self.log: list[QueryEvent] = []
        """Every step the engine has taken, in order: each input set, each
        query run, cut off, or reused, and each result loaded from the
        store, with its key (see `QueryEvent`)."""
        self._tables: dict[str, QueryTable] = {}
        self._frames: list[list[tuple[QueryTable, str]]] = []
        self._active: list[tuple[str, str]] = []

    def input[V](self, name: str, fingerprint: Callable[[V], str]) -> Input[V]:
        """Declare an input table.

        Parameters
        ----------
        name : str
            Its name.
        fingerprint : Callable[[V], str]
            The digest of a value.

        Returns
        -------
        Input[V]
            The table.

        Raises
        ------
        QueryError
            If the name is taken.
        """
        table: Input[V] = Input(self, name, fingerprint)
        self._register(table)
        return table

    def query[V](
        self,
        name: str,
        compute: Callable[[str], V],
        fingerprint: Callable[[V], str],
        *,
        codec: QueryCodec[V] | None = None,
    ) -> Query[V]:
        """Declare a query.

        Parameters
        ----------
        name : str
            Its name.
        compute : Callable[[str], V]
            The function of a key.
        fingerprint : Callable[[V], str]
            The digest of a result.
        codec : QueryCodec[V] or None
            How results persist, or None for memory only.

        Returns
        -------
        Query[V]
            The query.

        Raises
        ------
        QueryError
            If the name is taken.
        """
        table: Query[V] = Query(self, name, compute, fingerprint, codec)
        self._register(table)
        return table

    def _register(self, table: QueryTable) -> None:
        """Add a table.

        Parameters
        ----------
        table : QueryTable
            The table.

        Raises
        ------
        QueryError
            If a table of that name exists.
        """
        if table.name in self._tables:
            raise QueryError(f"a query or input named {table.name!r} already exists")
        self._tables[table.name] = table

    def table(self, name: str) -> QueryTable:
        """A table by name.

        Parameters
        ----------
        name : str
            The name.

        Returns
        -------
        QueryTable
            The table.

        Raises
        ------
        QueryError
            If there is no such table, which happens when a persisted record
            names a query this engine does not define.
        """
        table = self._tables.get(name)
        if table is None:
            raise QueryError(f"no query or input named {name!r}")
        return table

    def advance(self) -> int:
        """Start a new revision.

        Returns
        -------
        int
            The new revision.
        """
        self.revision += 1
        return self.revision

    def record(self, action: QueryAction, query: str, key: str) -> None:
        """Append a step to the log.

        Parameters
        ----------
        action : QueryAction
            What happened.
        query : str
            The table.
        key : str
            The key.
        """
        self.log.append(
            QueryEvent(revision=self.revision, action=action, query=query, key=key)
        )

    def read(self, table: QueryTable, key: str) -> None:
        """Record a read as a dependency of the running query, if any.

        Parameters
        ----------
        table : QueryTable
            The table read.
        key : str
            The key read.
        """
        if self._frames:
            frame = self._frames[-1]
            if (table, key) not in frame:
                frame.append((table, key))

    def run[V](
        self, table: QueryTable, key: str, compute: Callable[[], V]
    ) -> tuple[V, tuple[tuple[QueryTable, str], ...]]:
        """Run a query body, collecting what it reads.

        Parameters
        ----------
        table : QueryTable
            The query.
        key : str
            Its key.
        compute : Callable[[], V]
            The body.

        Returns
        -------
        tuple[V, tuple[tuple[QueryTable, str], ...]]
            The result and its dependencies in reading order.

        Raises
        ------
        QueryError
            If the query is already running, which is a dependency cycle.
        """
        node = (table.name, key)
        if node in self._active:
            cycle = " -> ".join(
                f"{name}[{item!r}]" for name, item in (*self._active, node)
            )
            raise QueryError(f"query cycle: {cycle}")
        self._active.append(node)
        self._frames.append([])
        try:
            value = compute()
        finally:
            reads = self._frames.pop()
            self._active.pop()
        return value, tuple(reads)

    def events(
        self, action: QueryAction | None = None, *, since: int = 0
    ) -> tuple[QueryEvent, ...]:
        """The logged steps, optionally of one action and from one point.

        Parameters
        ----------
        action : QueryAction or None
            Only steps of this action, or all when None.
        since : int
            Skip the first ``since`` entries of the log.

        Returns
        -------
        tuple[QueryEvent, ...]
            The steps in order.
        """
        return tuple(
            event
            for event in self.log[since:]
            if action is None or event.action == action
        )


def bytes_fingerprint(value: bytes) -> str:
    """The fingerprint of a byte string.

    Parameters
    ----------
    value : bytes
        The bytes.

    Returns
    -------
    str
        Their BLAKE3 digest.
    """
    return content_digest(value)


__all__ = [
    "Input",
    "Query",
    "QueryAction",
    "QueryCodec",
    "QueryEngine",
    "QueryError",
    "QueryEvent",
    "QueryTable",
    "bytes_fingerprint",
]
