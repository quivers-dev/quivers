"""Build a publication plan in the publisher's CI without a login or any writes."""

import argparse
import base64
import gzip
import json
import time
from pathlib import Path
from typing import Any

from quivers.cli import provenance as cli
from quivers.packages import atindex
from quivers.packages._workspace_release import publish_workspace
from quivers.packages.atrepo import RecordRepository
from quivers.packages.index import PackageIndexError
from quivers.packages.release import publish_record
from quivers.packages.versions import Version


class Review(cli._Context):
    """Use public reads and collect proposed records in memory."""

    def __init__(self, request: dict[str, Any]) -> None:
        super().__init__(
            argparse.Namespace(
                sources=request.get("sources", []),
                targets=request.get("targets", []),
                files=request.get("files", []),
                draft=None,
                source=True,
                check_content=True,
                subject=request.get("subject"),
                uri=request.get("subject"),
                index=None,
                verdict=request.get("verdict"),
                stands_for=request.get("parties", []),
                note=request.get("note", ""),
                reason=request.get("reason", ""),
                trust=request.get("trust", []),
                format=request.get("format", "json"),
                components=True,
                dry_run=True,
            )
        )
        self.repo = cli._DryRun(atindex.connect_repository("at://" + request["did"]))
        if self.repo.did != request["did"]:
            raise ValueError("The requested publisher must be a DID.")

    def owned(self, url: str | None = None) -> RecordRepository:
        return self.repo

    def check_draft(self, draft: Any) -> None:
        """Resolve short symbol references and check the completed mapping."""
        interfaces = cli.release_interfaces(
            self.view, cli.draft_releases(draft), self.cache
        )
        record = cli.complete_draft(draft, interfaces)
        item = cli.parse_derivation(
            cli.StrongRef(
                uri=f"at://{self.repo.did}/dev.quivers.package.derivation/draft",
                cid="",
            ),
            record,
        )
        cli._require_files(item, self.cache)
        cli.publish_derivation(
            self.repo,
            self.view,
            sources=item.sources,
            targets=item.targets,
            pairs=item.pairs,
            dropped=item.dropped,
            complete=item.complete,
            file_sources=item.file_sources,
            from_files=item.from_files,
            note=item.note,
            interfaces=interfaces,
            blobs=cli.file_blobs(item, self.cache),
            trust=self.trust,
        )


def check(request: dict[str, Any]) -> dict[str, Any]:
    """Return the reviewed request, checks and exact records for the browser."""
    context = Review(request)
    repo = context.repo
    action = request["action"]
    report: Any = None
    if action == "package":
        entry, _ = publish_record(
            None,
            request["git"],
            request["commit"],
            context.cache,
            repository=repo,
            documentation=request.get("documentation", ""),
            subdir=request.get("subdir", ""),
            republish=context.release(request["republish"])
            if request.get("republish")
            else None,
            dry_run=True,
        )
        if (
            entry.name != request["name"]
            or entry.version.render() != request["version"]
        ):
            raise ValueError("The manifest name or version differs from the request.")
        atindex.Publisher(repo).publish(entry)
    elif action == "workspace":
        report = publish_workspace(
            repo,
            request["name"],
            Version.parse(request["version"]),
            request["git"],
            request["commit"],
            context.cache,
            documentation=request.get("documentation", ""),
            subdir=request.get("subdir", ""),
            exact_members=request.get("exact", False),
        )
    elif action == "derive":
        report = json.loads(cli._derive(context).payload)
    elif action == "mapping":
        context.check_draft(request["draft"])
    elif action in {"verify", "attest", "endorse", "show"}:
        run = {
            "verify": cli._verify,
            "attest": cli._attest,
            "endorse": cli._endorse,
            "show": cli._show,
        }[action]
        result = run(context)
        report = json.loads(result.payload)
        print(*result.lines, sep="\n")
    else:
        raise ValueError("Unknown check")
    return {"request": request, "records": repo.written, "report": report}


def prepare(request: dict[str, Any]) -> dict[str, Any]:
    """Restart a read-only plan if a public repository times out."""
    for delay in (2, 4):
        try:
            return check(request)
        except PackageIndexError as error:
            if "timed out" not in str(error).lower():
                raise
            print(f"Public repository timed out. Retrying in {delay}s.")
            time.sleep(delay)
    return check(request)


if __name__ == "__main__":
    result = prepare(json.loads(Path(".quivers/publication.json").read_text()))
    data = gzip.compress(json.dumps(result, separators=(",", ":")).encode())
    encoded = base64.b64encode(data).decode()
    print("Copy the following result into the Quivers package index.")
    for offset in range(0, len(encoded), 2048):
        print(f"QVR-PLAN-{offset // 2048} {encoded[offset : offset + 2048]}")
    print("QVR-END")
