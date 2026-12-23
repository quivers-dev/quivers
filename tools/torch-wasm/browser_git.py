"""Git operations used by the offline package cache, backed by Dulwich."""

from contextlib import chdir
from io import BytesIO
from pathlib import Path
import stat
from urllib.parse import unquote, urlparse

from dulwich import porcelain
from dulwich.diff_tree import tree_changes
from dulwich.graph import can_fast_forward
from dulwich.objects import S_ISGITLINK
from dulwich.objectspec import parse_commit, parse_object, parse_tree
from dulwich.object_store import iter_tree_contents
from dulwich.repo import Repo


def local_path(url):
    """Only repositories mounted into the worker are reachable offline."""
    location = urlparse(url)
    if location.scheme not in ("", "file") or location.netloc:
        raise OSError(f"Repository is not mounted in the offline worker: {url}")
    return Path(unquote(location.path) if location.scheme else url).resolve()


def copy_refs(source, target, *, prune):
    """Transfer Git objects and publish the upstream heads and tags."""
    source.fetch(target)
    for prefix in (b"refs/heads", b"refs/tags"):
        target.refs.import_refs(prefix, source.refs.as_dict(prefix), prune=prune)
    head = source.refs.get_symrefs().get(b"HEAD")
    if head:
        target.refs.set_symbolic_ref(b"HEAD", head)


def resolve(repo, spec):
    # Resolve ancestry operators before peeling. Dulwich handles ~ and ^
    # in parse_object, whereas parse_tree and parse_commit expect a ref or ID.
    if spec.endswith("^{tree}"):
        return parse_tree(repo, parse_object(repo, spec.removesuffix("^{tree}")).id)
    if spec.endswith("^{commit}"):
        return parse_commit(repo, parse_object(repo, spec.removesuffix("^{commit}")).id)
    return parse_object(repo, spec)


def ancestor(repo, base, head):
    return can_fast_forward(
        repo, parse_commit(repo, base).id, parse_commit(repo, head).id
    )


def commit_index(repo, message):
    """Check for hooks before committing since the worker cannot spawn a shell."""
    # Dulwich normally discovers a missing hook by trying to execute it.
    # CPython on Emscripten rejects any spawn before checking the filename.
    for name in ("pre-commit", "commit-msg", "post-commit"):
        hook = repo.hooks.get(name)
        if hook is not None and Path(hook.filepath).exists():
            raise OSError(f"Cannot execute the repository's {name} hook offline")
    for name in ("pre-commit", "commit-msg", "post-commit"):
        repo.hooks.pop(name, None)
    return porcelain.commit(repo, message=message)


def run(arguments, cwd):
    """Dispatch the package API's specific requests. Reject unsupported operations."""
    with chdir(cwd or "."):
        match arguments:
            case ["clone", "--mirror", "--quiet", url, target]:
                with (
                    Repo(local_path(url)) as src,
                    Repo.init_bare(target, mkdir=True) as dest,
                ):
                    porcelain.remote_add(dest, "origin", str(local_path(url)))
                    copy_refs(src, dest, prune=True)
                return b""
            case ["init", "--quiet"]:
                porcelain.init(".").close()
                return b""
        with Repo.discover(".") as repo:
            match arguments:
                case ["remote", "update", "--prune"]:
                    url = repo.get_config().get((b"remote", b"origin"), b"url").decode()
                    with Repo(local_path(url)) as source:
                        copy_refs(source, repo, prune=True)
                case ["remote", "get-url", "origin"] | [
                    "config",
                    "--get",
                    "remote.origin.url",
                ]:
                    return repo.get_config().get((b"remote", b"origin"), b"url") + b"\n"
                case ["cat-file", "-e", spec]:
                    resolve(repo, spec)
                case ["cat-file", "commit", spec]:
                    return parse_commit(repo, spec).as_raw_string()
                case ["diff", "--no-renames", "--name-only", "-z", base, head, "--"]:
                    changes = tree_changes(
                        repo.object_store,
                        parse_commit(repo, base).tree,
                        parse_commit(repo, head).tree,
                        change_type_same=True,
                    )
                    return b"".join(
                        (change.new or change.old).path + b"\0" for change in changes
                    )
                case ["fetch", "--no-tags", "--depth=1", "origin", spec]:
                    url = repo.get_config().get((b"remote", b"origin"), b"url").decode()
                    return run(
                        ["fetch", "--quiet", "--no-tags", "--depth=1", url, spec],
                        repo.path,
                    )
                case ["rev-parse", "--show-toplevel"]:
                    return str(Path(repo.path).resolve()).encode() + b"\n"
                case ["rev-parse", *options, spec] if set(options) <= {
                    "--verify",
                    "--quiet",
                    "--end-of-options",
                }:
                    return resolve(repo, spec).id + b"\n"
                case ["show", spec] if ":" in spec:
                    return resolve(repo, spec).as_raw_string()
                case ["ls-tree", spec, "--", path]:
                    tree = parse_tree(repo, spec)
                    try:
                        mode, oid = tree.lookup_path(
                            repo.object_store.__getitem__, path.encode()
                        )
                    except KeyError, NotADirectoryError:
                        return b""
                    kind = (
                        "commit"
                        if S_ISGITLINK(mode)
                        else "tree"
                        if stat.S_ISDIR(mode)
                        else "blob"
                    )
                    return (
                        f"{mode:06o} {kind} ".encode()
                        + oid
                        + b"\t"
                        + path.encode()
                        + b"\n"
                    )
                case ["ls-tree", "-r", "--name-only", "-z", spec]:
                    tree = parse_tree(repo, spec)
                    return b"".join(
                        entry.path + b"\0"
                        for entry in iter_tree_contents(repo.object_store, tree.id)
                    )
                case ["archive", "--format=tar", spec]:
                    data = BytesIO()
                    porcelain.archive(repo, spec, outstream=data)
                    return data.getvalue()
                case ["merge-base", "--is-ancestor", base, head]:
                    if not ancestor(repo, base, head):
                        raise ValueError(f"{base} is not an ancestor of {head}")
                case [
                    "for-each-ref",
                    "--contains",
                    spec,
                    "--count=1",
                    "--format=%(refname)",
                ]:
                    for ref in sorted(repo.refs.keys()):
                        if ref.startswith(b"refs/") and ancestor(repo, spec, ref):
                            return ref + b"\n"
                case ["fetch", "--quiet", "--no-tags", "--depth=1", url, commit]:
                    with Repo(local_path(url)) as source:
                        ref = parse_commit(source, commit).id
                        source.fetch(repo, determine_wants=lambda *_: [ref], depth=1)
                case ["checkout", "--quiet", "--detach", commit]:
                    porcelain.checkout(repo, target=commit)
                case ["add", "--", path]:
                    porcelain.add(repo, [path])
                case ["commit", "--quiet", "-m", message, "--", path]:
                    # Publishing creates a new index entry. Never include
                    # unrelated staged work in a publication.
                    staged = porcelain.status(repo).staged
                    if {item for group in staged.values() for item in group} != {
                        path.encode()
                    }:
                        raise ValueError(
                            "Expected just the new index entry to be staged"
                        )
                    commit_index(repo, message)
                case _:
                    raise ValueError(f"Unsupported package Git operation: {arguments}")
    return b""
