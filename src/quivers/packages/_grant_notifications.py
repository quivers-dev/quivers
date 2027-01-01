"""Deliver grant reviews independently to email and Bluesky recipients."""

from __future__ import annotations

import hashlib
import os
import secrets
import smtplib
import sqlite3
import ssl
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import closing
from datetime import UTC, datetime
from email.message import EmailMessage
from email.utils import formatdate
from functools import partial
from pathlib import Path

from quivers.packages import atindex
from quivers.packages._grant_requests import Review, pending_reviews
from quivers.packages.atnames import is_actor, is_did
from quivers.packages.atrepo import RecordRepository
from quivers.packages.index import PackageIndexError

_POST = "app.bsky.feed.post"


def _email(review: Review, recipient: str, key: str) -> None:
    host = os.environ.get("QVR_SMTP_HOST")
    sender = os.environ.get("QVR_SMTP_FROM")
    username = os.environ.get("QVR_SMTP_USERNAME")
    password = os.environ.get("QVR_SMTP_PASSWORD")
    if not host or not sender:
        raise PackageIndexError("configure QVR_SMTP_HOST and QVR_SMTP_FROM")
    if bool(username) != bool(password):
        raise PackageIndexError(
            "configure both QVR_SMTP_USERNAME and QVR_SMTP_PASSWORD"
        )
    message = EmailMessage()
    message["From"] = sender
    message["To"] = recipient
    message["Subject"] = f"Quivers grant review for the {review.kind} {review.name}"
    message["Date"] = formatdate(localtime=False)
    message["Message-ID"] = f"<{key}@{message['From'].addresses[0].domain}>"
    message.set_content(
        f"The {review.kind} {review.reference} requests the name {review.name} on "
        f"at://{review.index}.\n"
        + (
            "Granting it makes every package its releases list official.\n"
            if review.kind == "workspace"
            else ""
        )
        + f"Latest available version when checked: {review.version}.\n\n"
        f"Inspect the publisher and source with\n  qvr info {review.arguments()}\n\n"
        f"After review, check that the name is still free before granting it with\n"
        f"  qvr grant at://{review.index} {review.arguments()}\n"
    )
    port = int(os.environ.get("QVR_SMTP_PORT", "465"))
    with smtplib.SMTP_SSL(
        host, port, timeout=30, context=ssl.create_default_context()
    ) as smtp:
        if username and password:
            smtp.login(username, password)
        smtp.send_message(message)


def _tid() -> str:
    value = ((time.time_ns() // 1000) << 10) | secrets.randbits(10)
    alphabet = "234567abcdefghijklmnopqrstuvwxyz"
    return "".join(alphabet[(value >> shift) & 31] for shift in range(60, -1, -5))


def _mention(
    review: Review, handle: str, did: str, bot: RecordRepository, key: str
) -> None:
    label = f"@{handle}"
    text = f"{label} Please review the {review.kind} {review.reference} ({review.version}) for its name on at://{review.index}."
    if len(text) > 300:
        text = f"{label} Quivers grant review pending."
    previous = bot.get_record(_POST, key)
    if previous is not None:
        if isinstance(previous.value, dict) and previous.value.get("text") == text:
            return
        raise PackageIndexError("the reserved notification post key is already in use")
    bot.create_record(
        _POST,
        key,
        {
            "$type": _POST,
            "text": text,
            "createdAt": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "facets": [
                {
                    "index": {"byteStart": 0, "byteEnd": len(label.encode())},
                    "features": [
                        {"$type": "app.bsky.richtext.facet#mention", "did": did}
                    ],
                }
            ],
        },
    )


def _deliver(
    db: sqlite3.Connection,
    review: Review,
    destination: str,
    send: Callable[[str], None],
) -> None:
    # The same name request may be rewritten or republished between polls.
    identity = f"{review.index}\n{review.kind}\n{review.reference}\n{destination}"
    key = hashlib.sha256(identity.encode()).hexdigest()
    with db:
        db.execute("INSERT OR IGNORE INTO delivery VALUES (?, ?, 0)", (key, _tid()))
    with db:
        # Serialize workers across the send, retaining the post key even on timeout.
        db.execute("BEGIN IMMEDIATE")
        tid, sent = db.execute(
            "SELECT tid, sent FROM delivery WHERE id = ?", (key,)
        ).fetchone()
        if sent:
            return
        send(tid if destination.startswith("mention:") else key)
        db.execute("UPDATE delivery SET sent = 1 WHERE id = ?", (key,))
    print(f"notified {destination} for the {review.kind} {review.reference}")


def _reviews(
    index: RecordRepository, publishers: Sequence[str], relay: str, errors: list[str]
) -> Iterator[Review]:
    from quivers.packages._grant_discovery import discover, discovered_repository

    for actor in publishers or discover(relay):
        try:
            if publishers:
                owner = atindex.connect_repository("at://" + actor.removeprefix("@"))
                yield from pending_reviews(index, owner)
            else:
                with discovered_repository(actor) as owner:
                    yield from pending_reviews(index, owner)
        except (PackageIndexError, OSError, ValueError) as error:
            errors.append(f"could not check publisher {actor}: {error}")


def _notify(
    db: sqlite3.Connection,
    reviews: Iterator[Review],
    emails: Sequence[str],
    mentions: Sequence[str],
    bot: str | None,
    errors: list[str],
) -> None:
    db.execute(
        "CREATE TABLE IF NOT EXISTS delivery "
        "(id TEXT PRIMARY KEY, tid TEXT NOT NULL, sent INTEGER NOT NULL)"
    )
    sender = None
    recipients: dict[str, str] = {}
    for review in reviews:
        for email in emails:
            try:
                _deliver(db, review, f"email:{email}", partial(_email, review, email))
            except PackageIndexError as error:
                errors.append(f"email for {review.reference}: {error}")
            except (ValueError, OSError, smtplib.SMTPException) as error:
                # SMTP response text may contain authentication details.
                errors.append(
                    f"email delivery failed for {review.reference}: {type(error).__name__}"
                )
        for mention in mentions:
            handle = mention.removeprefix("@")
            try:
                if not is_actor(handle) or is_did(handle) or len(handle) > 253:
                    raise PackageIndexError("use a Bluesky handle for --mention")
                if handle not in recipients:
                    recipients[handle] = atindex.connect_repository(
                        f"at://{handle}"
                    ).did
                did = recipients[handle]
                if sender is None:
                    sender = atindex.connect_owned_repository(bot)
                if sender.did in (did, review.index):
                    raise PackageIndexError(
                        "use a bot distinct from the index and the recipient"
                    )
                _deliver(
                    db,
                    review,
                    f"mention:{did}",
                    partial(_mention, review, handle, did, sender),
                )
            except (ValueError, OSError) as error:
                errors.append(f"mention failed for {review.reference}: {error}")


def notify_grants(
    url: str,
    *,
    publishers: Sequence[str],
    relay: str,
    emails: Sequence[str],
    mentions: Sequence[str],
    bot: str | None,
    state: Path,
    dry_run: bool,
) -> int:
    """Scan once. Retry failed recipients on the next invocation."""
    if not dry_run and not (emails or mentions):
        raise PackageIndexError("specify --email, --mention or --dry-run")
    if mentions and not dry_run and not bot:
        raise PackageIndexError("public mentions require --bot at://<account>")
    index = atindex.connect_repository(url)
    errors: list[str] = []
    reviews = _reviews(index, publishers, relay, errors)
    try:
        if dry_run:
            count = 0
            for review in reviews:
                count += 1
                print(
                    f"pending {review.kind} {review.reference} {review.version} on "
                    f"at://{review.index}"
                )
            if not count and not errors:
                print(f"no pending grant requests at {url}")
        else:
            state.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            with closing(sqlite3.connect(state, timeout=60)) as db:
                _notify(db, reviews, emails, mentions, bot, errors)
    except sqlite3.Error as error:
        raise PackageIndexError(
            f"grant delivery history at {state}: {error}"
        ) from error
    for message in errors:
        print(f"qvr notify-grants: {message}", file=sys.stderr)
    return int(bool(errors))


__all__: list[str] = []
