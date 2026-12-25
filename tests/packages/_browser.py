"""Build the same local Git fixtures in a browser filesystem with Dulwich."""

from contextlib import chdir
from io import BytesIO
from pathlib import Path

from dulwich import porcelain
from dulwich.objects import Commit, Tree
from dulwich.repo import Repo
from qvr_browser_git import commit_index, copy_refs, local_path, resolve, run


def fixture_git(directory, arguments, stdin=None):
    """Create actual objects, references and working trees in the worker."""
    args = [arg for arg in arguments if arg not in ("-q", "--quiet")]
    with chdir(directory):
        match args:
            case ["init", "--bare", target]:
                Repo.init_bare(target, mkdir=True, default_branch=b"main").close()
                return ""
            case ["init"] | ["init", "--initial-branch=main"]:
                Repo.init(".", default_branch=b"main").close()
                return ""
            case ["clone", "--bare", source, target]:
                with (
                    Repo(local_path(source)) as src,
                    Repo.init_bare(target, mkdir=True) as dest,
                ):
                    porcelain.remote_add(dest, "origin", str(local_path(source)))
                    copy_refs(src, dest, prune=True)
                return ""
            case ["clone", "--depth=1", source, target]:
                porcelain.clone(
                    str(local_path(source)), target, depth=1, errstream=BytesIO()
                ).close()
                return ""
            case ["clone", source, target]:
                location = local_path(source)
                with Repo(location) as src:
                    if not src.refs.keys() - {b"HEAD"}:
                        with Repo.init(
                            target, mkdir=True, default_branch=b"main"
                        ) as dest:
                            porcelain.remote_add(dest, "origin", source)
                    else:
                        porcelain.clone(source, target, errstream=BytesIO()).close()
                return ""
    with chdir(directory), Repo.discover(".") as repo:
        match args:
            case ["config", key, value]:
                section, name = key.split(".")
                config = repo.get_config()
                config.set((section.encode(),), name.encode(), value.encode())
                config.write_to_path()
            case ["merge-tree", "--write-tree", ours, theirs]:
                from dulwich.graph import find_merge_base

                bases = find_merge_base(repo, [ours.encode(), theirs.encode()])
                (base,) = bases
                tree, conflicts = porcelain.merge_tree(repo, base, ours, theirs)
                if conflicts:
                    raise ValueError(f"Unresolved merge: {conflicts}")
                return tree.decode()
            case ["add", "--all"]:
                porcelain.add(repo, [str(Path.cwd())])
            case ["add", path]:
                porcelain.add(repo, [path])
            case ["commit", *options, "-m", message] if options in (
                [],
                ["--allow-empty"],
            ):
                commit_index(repo, message)
            case ["tag", "--list"]:
                return "\n".join(
                    sorted(tag.decode() for tag in porcelain.tag_list(repo))
                )
            case ["tag", "-am", message, name]:
                porcelain.tag_create(
                    repo, name, annotated=True, message=message, sign=False
                )
            case ["ls-remote", "--tags", "origin"]:
                url = repo.get_config().get((b"remote", b"origin"), b"url").decode()
                lines = []
                with Repo(local_path(url)) as remote:
                    for name in sorted(porcelain.tag_list(remote)):
                        ref = b"refs/tags/" + name
                        oid = remote.refs[ref]
                        lines.append(oid + b"\t" + ref)
                        peeled = remote.get_peeled(ref)
                        if peeled != oid:
                            lines.append(peeled + b"\t" + ref + b"^{}")
                return b"\n".join(lines).decode()
            case ["tag", "-f", name, spec]:
                repo.refs[b"refs/tags/" + name.encode()] = resolve(repo, spec).id
            case ["tag", name]:
                porcelain.tag_create(repo, name)
            case ["push", *flags]:
                porcelain.push(
                    repo,
                    next(a for a in flags if not a.startswith("-")),
                    refspecs=["refs/heads/main:refs/heads/main"]
                    if "HEAD" in flags
                    else None,
                    errstream=BytesIO(),
                    outstream=BytesIO(),
                    force="--force" in flags,
                    all="--all" in flags,
                    tags="--tags" in flags,
                )
            case ["fetch", *flags, source, spec]:
                src, target = spec.split(":")
                with Repo(local_path(source)) as upstream:
                    upstream.fetch(repo)
                    repo.refs[target.encode()] = resolve(upstream, src).id
            case ["remote", "add", name, url]:
                porcelain.remote_add(repo, name, url)
            case ["update-ref", "-d", ref]:
                porcelain.update_ref(repo, ref, None)
            case ["update-ref", ref, spec]:
                porcelain.update_ref(repo, ref, resolve(repo, spec).id)
            case ["checkout", "--orphan", name]:
                repo.refs.set_symbolic_ref(b"HEAD", b"refs/heads/" + name.encode())
            case ["rm", "-r", "--cached", "."]:
                index = repo.open_index()
                index.clear()
                index.write()
            case ["checkout", "-b", name, *base]:
                porcelain.checkout(
                    repo, target=base[0] if base else "HEAD", new_branch=name
                )
            case ["checkout", *flags, name]:
                # After init + update-ref the current branch has a tree but
                # no index yet. Dulwich sees every path as a staged deletion.
                # Only materialize directly in an untouched empty worktree.
                initial = (
                    not Path(repo.index_path()).exists()
                    and all(p.name == ".git" for p in Path.cwd().iterdir())
                    and repo.refs.read_ref(b"HEAD")
                    == b"ref: refs/heads/" + name.encode()
                )
                if initial:
                    repo.get_worktree().reset_index()
                else:
                    porcelain.checkout(repo, target=name, force="--force" in flags)
            case ["log", "--format=%s", "-1"]:
                return resolve(repo, "HEAD").message.decode().splitlines()[0]
            case ["mktree"]:
                tree = Tree()
                for line in stdin.splitlines():
                    metadata, path = line.split("\t")
                    mode, _, oid = metadata.split()
                    tree.add(path.encode(), int(mode, 8), oid.encode())
                repo.object_store.add_object(tree)
                return tree.id.decode()
            case ["commit-tree", tree, *parents, "-m", message]:
                from dulwich.repo import get_user_identity
                import time

                commit = Commit()
                commit.tree = tree.encode()
                commit.parents = [p.encode() for p in parents[1::2]]
                commit.author = commit.committer = get_user_identity(
                    repo.get_config_stack()
                )
                commit.author_time = commit.commit_time = int(time.time())
                commit.author_timezone = commit.commit_timezone = 0
                commit.message = message.encode() + b"\n"
                repo.object_store.add_object(commit)
                return commit.id.decode()
            case _:
                return run(list(arguments), Path.cwd()).decode().strip()
    return ""
