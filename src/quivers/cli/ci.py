"""``qvr ci``: check a package repository and publish its releases from CI.

Surface::

    qvr ci layout                        # check members, list source checks
    qvr ci source [--member NAME]        # check from source, siblings linked
    qvr ci source --member NAME --prepare DIR                 # all but the tests
    qvr ci source --member NAME --prepared DIR --share K/N    # some of the tests
    qvr ci require-main-ci               # every source check passed on the tag
    qvr ci plan --plan FILE              # plan a release from its release event
    qvr ci publish --plan FILE           # write the approved plan
    qvr ci verify                        # replay the release as a consumer
    qvr ci provenance-draft --claim NAME --from REL --to MEMBER  # draft a claim
    qvr ci provenance-check FILE...      # check claims before their release

Each mode reads ``.github/qvr-ci.toml`` of the repository containing the
working directory (or ``--root``); `quivers.packages.ci` holds the checks.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from quivers.packages.bump import BumpError
from quivers.packages.ci import (
    CONFIG_PATH,
    CiConfig,
    CiError,
    check_prepared,
    check_provenance,
    draft_provenance,
    layout,
    parse_share,
    plan,
    prepare_source,
    publish,
    read_config,
    release_identity,
    require_main_ci,
    source,
    source_checks,
    verify,
)
from quivers.packages.git import GitError
from quivers.packages.index import PackageIndexError
from quivers.packages.manifest import ManifestError
from quivers.packages.release import ReleaseError
from quivers.packages.resolve import ResolutionError
from quivers.packages.surface import require_released_surface
from quivers.packages.versions import VersionError


def _root(explicit: str | None) -> Path:
    if explicit:
        return Path(explicit).resolve()
    start = Path.cwd().resolve()
    for directory in (start, *start.parents):
        if (directory / CONFIG_PATH).is_file():
            return directory
    raise CiError(f"no {CONFIG_PATH} at or above {start}")


def _source(root: Path, config: CiConfig, args: argparse.Namespace) -> None:
    """Run ``qvr ci source``, whole or divided among jobs."""
    share = None if args.share is None else parse_share(args.share)
    if args.prepare is not None:
        shares = json.dumps(
            list(prepare_source(root, config, args.member, Path(args.prepare)))
        )
        print(shares)
        if output := os.environ.get("GITHUB_OUTPUT"):
            with Path(output).open("a", encoding="utf-8") as stream:
                stream.write(f"shares={shares}\n")
        return
    if args.prepared is not None:
        check_prepared(root, config, args.member, Path(args.prepared), share)
        checked = (args.member,)
    else:
        checked = source(root, config, args.member, share=share)
    for name in checked:
        part = "" if share is None else f"share {args.share} of "
        print(f"checked {part}{name} from source")


def main(args: argparse.Namespace) -> int:
    """Run ``qvr ci``.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed arguments.

    Returns
    -------
    int
        0 when the mode succeeds, 1 on a refusal, 2 on a malformed
        invocation.
    """
    mode = str(args.mode)
    if args.member is not None and mode != "source":
        print("qvr ci: --member applies only to source", file=sys.stderr)
        return 2
    divided = [args.prepare, args.prepared, args.share]
    if any(value is not None for value in divided) and args.member is None:
        print(
            "qvr ci: --prepare, --prepared and --share apply only to source --member",
            file=sys.stderr,
        )
        return 2
    if args.prepare is not None and any(value is not None for value in divided[1:]):
        print(
            "qvr ci: --prepare runs no test; give --prepared and --share to a later run",
            file=sys.stderr,
        )
        return 2
    if (args.plan is None) == (mode in ("plan", "publish")):
        print("qvr ci: --plan is required by plan and publish only", file=sys.stderr)
        return 2
    if bool(args.files) != (mode == "provenance-check"):
        print(
            "qvr ci: declaration files are required by provenance-check only",
            file=sys.stderr,
        )
        return 2
    if mode == "provenance-draft":
        if not args.claim or not args.sources or not args.targets:
            print(
                "qvr ci: provenance-draft requires --claim, --from and --to",
                file=sys.stderr,
            )
            return 2
    elif args.claim or args.sources or args.targets:
        print(
            "qvr ci: --claim, --from and --to apply only to provenance-draft",
            file=sys.stderr,
        )
        return 2
    try:
        root = _root(args.root)
        config = read_config(root)
        if mode == "layout":
            print(json.dumps(list(layout(root, config))))
        elif mode == "source":
            _source(root, config, args)
        elif mode == "require-main-ci":
            identity = release_identity(root, config, os.environ)
            require_main_ci(identity, config, source_checks(root, config))
            print(f"every source check passed at {identity.commit}")
        elif mode == "plan":
            planned = plan(root, config, Path(args.plan))
            print(
                f"planned {planned.identity.tag} at {planned.identity.commit}: "
                + ", ".join(
                    f"{m.identity().render()} {m.version}" for m in planned.members
                )
            )
        elif mode == "publish":
            require_released_surface()
            written = publish(root, config, Path(args.plan))
            print(f"wrote {', '.join(written) or 'no new version records'}")
        elif mode == "provenance-draft":
            value = draft_provenance(
                root, config, args.claim, args.sources, args.targets
            )
            print(json.dumps(value, indent=2))
        elif mode == "provenance-check":
            for value in check_provenance(root, config, [Path(f) for f in args.files]):
                print(json.dumps(value, indent=2))
        else:
            verify(root, config)
            print("verified the published release from the public records")
    except (
        BumpError,
        CiError,
        GitError,
        ManifestError,
        PackageIndexError,
        ReleaseError,
        ResolutionError,
        VersionError,
    ) as error:
        print(f"qvr ci: {error}", file=sys.stderr)
        return 1
    return 0


__all__: list[str] = []
