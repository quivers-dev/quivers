"""Checked modules kept in the project cache between commands.

A command that runs a module (``qvr run``) checks the module graph its
file roots, which for a module with many generated relation members costs
seconds, and then evaluates for milliseconds. The checked module is kept
in the project's artifact store
([`ArtifactStore`][quivers.incremental.store.ArtifactStore]) under a key of
the root file's path and bytes, the ``--root`` directories, and the
engine identity
([`engine_identity`][quivers.incremental.engine.engine_identity]); the
entry lists every other file the check read (each imported module's file,
each table of a table-backed relation, a package's manifest and lockfile)
with the BLAKE3 digest of its bytes. A later command with the same key
reads the entry and uses it only when every listed file still has its
digest; otherwise, and for an entry that does not read, it checks again
and replaces the entry.

The entry holds the checked module as Python's pickle, which runs code
when it is read, so every entry is signed with a key kept in the user's
own configuration directory (`quivers.incremental._signing`) and read only
when the signature is the key's: an unsigned entry, or one signed with
another key (a cache shipped inside someone else's project), is ignored,
removed, and rebuilt, and never unpickled.
"""

from __future__ import annotations

import pickle
from collections.abc import Callable, Iterable
from pathlib import Path

import didactic.api as dx

from quivers._values import OPAQUE_BY_IDENTITY, OPAQUE_BY_VALUE, ValueModel
from quivers.dsl.ast_nodes.qiec import QiecRelationDecl
from quivers.dsl.compiler import Compiler
from quivers.dsl.modules import FlatProgram
from quivers.dsl.modules.sites import SiteTies, site_ties
from quivers.incremental._signing import sign, verified
from quivers.incremental.store import ArtifactStore, StoreError
from quivers.dsl.qiec_lowering import CheckedQvrQiec, PlaceholderLowering
from quivers.qiec.holes import has_holes
from quivers.qiec.serialization import SerializationError
from quivers.dsl.compiler._checked_lowerings import decode_lowering, encode_lowering
from quivers.modeling.model import lower_once, program_digest
from quivers.modeling.source import ProgramSource
from quivers.qiec.content_hash import content_digest, tagged_digest
from quivers.qiec.execution import trust_validated
from quivers.qiec.module import QiecModule

NAMESPACE = "checked-module"
"""The store namespace of checked modules."""


class CheckedTarget(ValueModel):
    """A checked module with what a run reads beside it.

    Parameters
    ----------
    module : QiecModule
        The checked module.
    root : str
        The root module's display path, which addresses its declarations.
    ties : SiteTies
        The program's declared site sharing.
    """

    module: QiecModule = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    root: str
    ties: SiteTies = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)


class _CheckedEntry(ValueModel):
    """A stored checked module with the digests of the files its check read.

    Parameters
    ----------
    files : tuple
        Each file the check read with the digest of its bytes, or None for
        a file that could not be read.
    target : CheckedTarget
        The checked module.
    """

    files: tuple[tuple[str, str | None], ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    target: CheckedTarget = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)


def _load[T](store: ArtifactStore, namespace: str, key: str, kind: type[T]) -> T | None:
    """Unpickle an entry signed with the user's key.

    Parameters
    ----------
    store : ArtifactStore
        The project's store.
    namespace : str
        The namespace.
    key : str
        The key.
    kind : type
        The class the entry holds.

    Returns
    -------
    T or None
        The entry's value, or None when there is no entry or the entry is
        corrupt, unsigned, signed with another key, does not unpickle, or
        holds another class; such an entry is removed, so it is rebuilt.

    Raises
    ------
    StoreError
        If the user's signing key cannot be read or made.
    """
    try:
        entry = store.get(namespace, key)
    except StoreError:
        # a payload that does not match its digest is discarded
        store.remove(namespace, key)
        return None
    if entry is None:
        return None
    payload = verified(entry)
    if payload is None:
        store.remove(namespace, key)
        return None
    try:
        value = pickle.loads(payload)
    except (
        pickle.UnpicklingError,
        EOFError,
        AttributeError,
        ImportError,
        IndexError,
        TypeError,
        ValueError,
    ):
        # a signed entry whose classes have changed since it was written
        store.remove(namespace, key)
        return None
    if not isinstance(value, kind):
        store.remove(namespace, key)
        return None
    return value


def _store(
    store: ArtifactStore, namespace: str, key: str, value: dx.Model, label: str
) -> None:
    """Pickle, sign, and keep an entry.

    Parameters
    ----------
    store : ArtifactStore
        The project's store.
    namespace : str
        The namespace.
    key : str
        The key.
    value : dx.Model
        The value.
    label : str
        The entry's label.

    Raises
    ------
    StoreError
        If the user's signing key cannot be read or made.
    """
    payload = pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)
    store.put(namespace, key, sign(payload), label=label)


def module_key(
    path: Path,
    roots: Iterable[str | Path] | None,
    engine: str,
    command: str,
    members: tuple[str, ...] = (),
    data_identity: str | None = None,
) -> str | None:
    """The store key of a module file's checked module.

    Parameters
    ----------
    path : Path
        The root module's file.
    roots : Iterable[str | Path] or None
        The ``--root`` directories, or ``None`` when none is given.
    engine : str
        The engine identity.
    command : str
        The command, since commands check a module with their own options.
    members : tuple of str
        The generated members the command asks for beyond those the module
        writes (`quivers.dsl.Compiler`'s ``members``).
    data_identity : str or None
        The content identity of the data the command checks the module on,
        or None when it checks the module without data.

    Returns
    -------
    str or None
        The key, or ``None`` when the file cannot be read.
    """
    try:
        text = path.read_bytes()
    except OSError:
        return None
    return tagged_digest(
        NAMESPACE,
        {
            "engine": engine,
            "command": command,
            "members": [member for member in sorted(members)],
            "file": str(path.resolve()),
            "text": content_digest(text),
            "roots": None
            if roots is None
            else [str(Path(root).resolve()) for root in roots],
            "data": data_identity,
        },
    )


def _digest(path: str) -> str | None:
    try:
        return content_digest(Path(path).read_bytes())
    except OSError:
        return None


def read_checked(store: ArtifactStore, key: str) -> CheckedTarget | None:
    """A stored checked module whose files are unchanged.

    Parameters
    ----------
    store : ArtifactStore
        The project's store.
    key : str
        The key (`module_key`).

    Returns
    -------
    CheckedTarget or None
        The stored module, or None when there is no entry, a file it read
        has changed or gone, or the entry is not one this user signed or
        does not read (which is then removed).

    Raises
    ------
    StoreError
        If the user's signing key cannot be read or made.
    """
    entry = _load(store, NAMESPACE, key, _CheckedEntry)
    if entry is None:
        return None
    target = entry.target
    files = entry.files
    for path, digest in files:
        if _digest(path) != digest:
            return None
    trust_validated(target.module)
    return target


def checked_files(flat: FlatProgram, path: Path) -> list[str]:
    """Every file other than the root that a module graph's check read.

    Parameters
    ----------
    flat : FlatProgram
        The interpreted graph.
    path : Path
        The root module's file.

    Returns
    -------
    list[str]
        Absolute paths: each module's file, each relation table, and the
        manifest and lockfile of the package the root belongs to.
    """
    root = path.resolve()
    files: set[Path] = set()
    for span in flat.source_map.spans:
        candidate = Path(span.label)
        if candidate.is_file():
            files.add(candidate.resolve())
    for statement in flat.module.statements:
        source = getattr(statement, "source", None)
        if isinstance(statement, QiecRelationDecl) and isinstance(source, str):
            table = Path(source)
            files.add((table if table.is_absolute() else root.parent / table).resolve())
    directory = root.parent
    for parent in (directory, *directory.parents):
        for name in ("qvr.toml", "qvr.lock"):
            if (parent / name).is_file():
                files.add((parent / name).resolve())
    files.discard(root)
    return sorted(str(item) for item in files)


def write_checked(
    store: ArtifactStore,
    key: str,
    target: CheckedTarget,
    files: list[str],
    path: Path,
) -> None:
    """Keep a checked module in the store, signed with the user's key.

    Parameters
    ----------
    store : ArtifactStore
        The project's store.
    key : str
        The key (`module_key`).
    target : CheckedTarget
        The checked module and what a run reads beside it.
    files : list[str]
        The files the check read (`checked_files`).
    path : Path
        The root module's file, which labels the entry.

    Raises
    ------
    StoreError
        If the user's signing key cannot be read or made.
    """
    digests = tuple((item, _digest(item)) for item in files)
    _store(
        store,
        NAMESPACE,
        key,
        _CheckedEntry(files=digests, target=target),
        f"checked {path.name}",
    )


MODEL_NAMESPACE = "checked-model"
"""The store namespace of program lowerings: each program checked once under
a placeholder name, which a fit and its experiment plan both name."""


def model_key(source_json: str, table_files: list[str], engine: str) -> str:
    """The store key of a fit's checked module.

    Parameters
    ----------
    source_json : str
        The program source (`ProgramSource.to_json`): every module's text
        and the files they were read from.
    table_files : list[str]
        The relation tables the module reads, whose contents enter the key.
    engine : str
        The engine identity.

    Returns
    -------
    str
        The key.
    """
    return tagged_digest(
        MODEL_NAMESPACE,
        {
            "engine": engine,
            "source": content_digest(source_json.encode("utf-8")),
            "tables": [[item, _digest(item)] for item in table_files],
        },
    )


def table_files(flat: FlatProgram, root_file: str | None) -> list[str]:
    """The relation tables a flat program reads, as absolute paths.

    Parameters
    ----------
    flat : FlatProgram
        The interpreted program.
    root_file : str or None
        The root module's file, which relative table paths are read
        against.

    Returns
    -------
    list[str]
        The tables, sorted; a relative path of a root not read from a file
        is left as written.
    """
    found: set[str] = set()
    for statement in flat.module.statements:
        source = getattr(statement, "source", None)
        if isinstance(statement, QiecRelationDecl) and isinstance(source, str):
            table = Path(source)
            if not table.is_absolute() and root_file is not None:
                table = Path(root_file).parent / table
            found.add(str(table))
    return sorted(found)


def read_payload[T](
    store: ArtifactStore, namespace: str, key: str, kind: type[T]
) -> T | None:
    """An entry of the store signed with the user's key, or None.

    Parameters
    ----------
    store : ArtifactStore
        The project's store.
    namespace : str
        The namespace.
    key : str
        The key.
    kind : type
        The class the entry holds.

    Returns
    -------
    T or None
        The entry's value, or None when there is none or it is not one
        this user signed, does not read, or holds another class (which is
        then removed).

    Raises
    ------
    StoreError
        If the user's signing key cannot be read or made.
    """
    return _load(store, namespace, key, kind)


def write_payload(
    store: ArtifactStore, namespace: str, key: str, value: dx.Model, label: str
) -> None:
    """Keep an entry in the store, signed with the user's key.

    Parameters
    ----------
    store : ArtifactStore
        The project's store.
    namespace : str
        The namespace.
    key : str
        The key.
    value : dx.Model
        The value.
    label : str
        The entry's label.

    Raises
    ------
    StoreError
        If the user's signing key cannot be read or made.
    """
    _store(store, namespace, key, value, label)


class StoredExperimentModules:
    """Experiments' checked modules kept in a project's store and signed.

    A module is keyed by the experiment's file and every module it imports,
    the search roots, the engine, and the experiment selected, so a later
    plan of the same experiment reads it instead of checking again.

    Parameters
    ----------
    store : ArtifactStore
        The project's store.
    engine : str
        The engine identity.
    """

    def __init__(self, store: ArtifactStore, engine: str) -> None:
        self.store = store
        self.engine = engine

    def checked(
        self,
        flat: FlatProgram,
        path: Path,
        roots: tuple[str | Path, ...] | None,
        name: str | None,
        module_name: str,
        file: str,
    ) -> QiecModule | None:
        """The experiment's kept module, checked and kept when there is none.

        Parameters
        ----------
        flat : FlatProgram
            The interpreted program, with the experiment's wrapper.
        path : Path
            The experiment's file.
        roots : tuple[str | Path, ...] or None
            The module search roots.
        name : str or None
            The experiment selected.
        module_name : str
            The module's name.
        file : str
            The file, for diagnostics.

        Returns
        -------
        QiecModule or None
            The checked module, or ``None`` when the program lowers to none.

        Raises
        ------
        StoreError
            If the user's signing key cannot be read or made.
        """
        key = module_key(path, roots, self.engine, f"experiment {name or ''}")
        if key is not None:
            kept = read_checked(self.store, key)
            if kept is not None:
                return kept.module
        module = Compiler(
            flat.module, module_name=module_name, file_path=file
        ).qiec_module
        if key is not None and module is not None:
            write_checked(
                self.store,
                key,
                CheckedTarget(
                    module=module, root=module_name, ties=site_ties(flat.module)
                ),
                checked_files(flat, path),
                path,
            )
        return module


class StoredLowerings:
    """Program lowerings kept in a project's store and signed.

    A lowering is keyed by the program's sources, the contents of the tables
    they read, and the engine, with no module name, so a fit and its
    experiment plan read one lowering, and a later run reads it again.

    Parameters
    ----------
    store : ArtifactStore
        The project's store.
    engine : str
        The engine identity.
    """

    def __init__(self, store: ArtifactStore, engine: str) -> None:
        self.store = store
        self.engine = engine

    def lowering(self, source: ProgramSource, flat: FlatProgram) -> PlaceholderLowering:
        """The program's kept lowering, made and kept when there is none.

        Parameters
        ----------
        source : ProgramSource
            The program source.
        flat : FlatProgram
            The program it interprets to.

        Returns
        -------
        PlaceholderLowering
            The lowering, which `PlaceholderLowering.named` gives each name.

        Raises
        ------
        QiecDiagnosticError
            If the program fails to lower other than by a program gap.
        StoreError
            If the user's signing key cannot be read or made.
        """
        source_json = source.to_json()
        key = model_key(source_json, table_files(flat, source.root_file), self.engine)
        kept = read_payload(self.store, MODEL_NAMESPACE, key, PlaceholderLowering)
        if kept is not None:
            return kept
        made = lower_once(
            flat.module,
            key=key,
            program=program_digest(source),
            file_path=source.root_file or "<source>",
        )
        write_payload(self.store, MODEL_NAMESPACE, key, made, "program lowering")
        return made


LOWERING_NAMESPACE = "checked-lowering"
"""The store namespace of compilers' checked lowerings."""


class StoredCheckedLowerings:
    """Compilers' checked lowerings, kept for the process and in a store.

    A lowering is keyed by its program (`lowering_key`) and the engine, so
    two compilers of one program in a command, such as the checking program
    and the run-time program of `qvr check` when they are one term, lower it
    once, and a later command reads it from the store. The store holds the
    data-only form of `encode_lowering`, under the BLAKE3 digest the store
    checks on every read, so reading an entry decodes data and runs no code.
    A lowering is kept only after the kernel recheck of its module passed,
    and never when its module has typed holes; an entry that does not read
    is removed and made again.

    Parameters
    ----------
    store : ArtifactStore or None
        The project's store, or None to keep lowerings for the process
        only, as ``--no-cache`` asks.
    engine : str
        The engine identity.
    """

    def __init__(self, store: ArtifactStore | None, engine: str) -> None:
        self.store = store
        self.engine = engine
        self._made: dict[str, CheckedQvrQiec] = {}

    def lowered(self, key: str, lower: Callable[[], CheckedQvrQiec]) -> CheckedQvrQiec:
        """The lowering a key names, made and kept when there is none.

        Parameters
        ----------
        key : str
            The program's lowering key.
        lower : Callable[[], CheckedQvrQiec]
            Makes the lowering; its exceptions propagate, and nothing is
            kept for a lowering that raises.

        Returns
        -------
        CheckedQvrQiec
            The lowering.

        Raises
        ------
        SerializationError
            If a lowering does not read back as itself from its stored form.
        """
        address = tagged_digest(
            LOWERING_NAMESPACE, {"engine": self.engine, "lowering": key}
        )
        made = self._made.get(address)
        if made is not None:
            return made
        if self.store is not None:
            kept = self._read(address)
            if kept is not None:
                trust_validated(kept.module)
                self._made[address] = kept
                return kept
        made = lower()
        self._made[address] = made
        if self.store is not None and not has_holes(made.module):
            self.store.put(
                LOWERING_NAMESPACE,
                address,
                encode_lowering(made),
                label="checked lowering",
            )
        return made

    def _read(self, address: str) -> CheckedQvrQiec | None:
        """The stored lowering at an address, or None.

        Parameters
        ----------
        address : str
            The entry's key.

        Returns
        -------
        CheckedQvrQiec or None
            The lowering, or None when there is no entry or it does not
            match its digest or does not decode; such an entry is removed.
        """
        assert self.store is not None
        try:
            payload = self.store.get(LOWERING_NAMESPACE, address)
        except StoreError:
            self.store.remove(LOWERING_NAMESPACE, address)
            return None
        if payload is None:
            return None
        try:
            return decode_lowering(payload)
        except SerializationError:
            self.store.remove(LOWERING_NAMESPACE, address)
            return None


VERDICT_NAMESPACE = "checked-verdict"
"""The store namespace of the verdicts of checked flat programs."""


class StoredCheckedVerdicts:
    """Verdicts of checked flat programs, kept for the process and in a store.

    A verdict is keyed by its program (`quivers.dsl.loading.verdict_key`,
    which holds the lowering keys of the run-time and checking programs)
    and the engine, so a program a command checked passes a later command
    without being checked again. Only a check that passed is kept, as the
    JSON text of the laws it decided or tested, under the BLAKE3 digest the
    store checks on every read, so reading an entry parses data and runs no
    code. An entry that does not read is removed and made again.

    Parameters
    ----------
    store : ArtifactStore or None
        The project's store, or None to keep verdicts for the process only,
        as ``--no-cache`` asks.
    engine : str
        The engine identity.
    """

    def __init__(self, store: ArtifactStore | None, engine: str) -> None:
        self.store = store
        self.engine = engine
        self._made: dict[str, str] = {}

    def judged(self, key: str, judge: Callable[[], str]) -> str:
        """The verdict a key names, made and kept when there is none.

        Parameters
        ----------
        key : str
            The program's verdict key.
        judge : Callable[[], str]
            Checks the program; its exceptions propagate, and nothing is
            kept for a check that raises.

        Returns
        -------
        str
            The verdict as JSON text.
        """
        address = tagged_digest(
            VERDICT_NAMESPACE, {"engine": self.engine, "verdict": key}
        )
        made = self._made.get(address)
        if made is not None:
            return made
        if self.store is not None:
            try:
                payload = self.store.get(VERDICT_NAMESPACE, address)
            except StoreError:
                self.store.remove(VERDICT_NAMESPACE, address)
                payload = None
            if payload is not None:
                try:
                    kept = payload.decode("utf-8")
                except UnicodeDecodeError:
                    self.store.remove(VERDICT_NAMESPACE, address)
                else:
                    self._made[address] = kept
                    return kept
        made = judge()
        self._made[address] = made
        if self.store is not None:
            self.store.put(
                VERDICT_NAMESPACE,
                address,
                made.encode("utf-8"),
                label="checked verdict",
            )
        return made


__all__ = [
    "LOWERING_NAMESPACE",
    "StoredCheckedLowerings",
    "StoredCheckedVerdicts",
    "VERDICT_NAMESPACE",
    "MODEL_NAMESPACE",
    "StoredExperimentModules",
    "StoredLowerings",
    "model_key",
    "read_payload",
    "table_files",
    "write_payload",
    "CheckedTarget",
    "NAMESPACE",
    "checked_files",
    "module_key",
    "read_checked",
    "write_checked",
]
