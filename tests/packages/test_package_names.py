"""Package names, record keys, AT-URIs, and references: every form and every refusal."""

from __future__ import annotations

from collections.abc import Callable

import didactic.api as dx
import pytest

from quivers.packages.atnames import (
    COLLECTION,
    PACKAGE_COLLECTION,
    PackageName,
    is_name,
    package_name_of_key,
    package_uri,
    parse_package_name,
    parse_package_reference,
    parse_workspace_reference,
    split_package_uri,
    split_version_key,
)
from quivers.packages.atworkspace import split_workspace_uri, workspace_uri

DID = "did:plc:alice"
WORLDS = PackageName(member="worlds", workspace="logics")
COUNTS = PackageName(member="counts")
LONGEST = "w" * 128


@pytest.mark.parametrize(
    ("name", "key", "written"),
    [
        (WORLDS, "logics.worlds", "logics/worlds"),
        (COUNTS, "counts", "counts"),
        (
            PackageName(member="logics", workspace="logics"),
            "logics.logics",
            "logics/logics",
        ),
        (PackageName(member="_a1", workspace="_"), "_._a1", "_/_a1"),
        (
            PackageName(member=LONGEST, workspace=LONGEST),
            f"{LONGEST}.{LONGEST}",
            f"{LONGEST}/{LONGEST}",
        ),
    ],
)
def test_a_name_round_trips_its_key_its_text_and_its_uri(
    name: PackageName, key: str, written: str
) -> None:
    assert name.key() == key and package_name_of_key(key) == name
    assert name.render() == written and parse_package_name(written) == name
    uri = package_uri(DID, name)
    assert uri == f"at://{DID}/{PACKAGE_COLLECTION}/{key}"
    assert split_package_uri(uri) == (DID, name)
    assert split_version_key(f"{key}:1.2.0") == (name, "1.2.0")
    assert PackageName.model_validate_json(name.model_dump_json()) == name


_NOT_NAMES = ("", "Worlds", "1worlds", "wor-lds", "wor lds", "wörlds", "w" * 129, "w\n")


@pytest.mark.parametrize("text", _NOT_NAMES)
def test_what_is_not_a_name_names_neither_a_member_nor_a_workspace(text: str) -> None:
    assert not is_name(text)
    with pytest.raises(dx.ValidationError, match="is not a package name"):
        PackageName(member=text)
    if text:
        with pytest.raises(dx.ValidationError, match="is not a workspace name"):
            PackageName(member="worlds", workspace=text)
    for parse, written in (
        (parse_package_name, f"logics/{text}"),
        (parse_package_name, f"{text}/worlds"),
        (package_name_of_key, f"logics.{text}"),
        (package_name_of_key, f"{text}.worlds"),
        (parse_package_reference, f"@alice.test/logics/{text}"),
        (parse_workspace_reference, f"@alice.test/{text}"),
    ):
        with pytest.raises(ValueError, match="is not a"):
            parse(written)


@pytest.mark.parametrize(
    ("parse", "text", "refusal"),
    [
        (parse_package_name, "a/b/c", "not a package name"),
        (parse_package_name, "logics.worlds", "not a package name"),
        (parse_package_name, "@alice.test/worlds", "not a package name"),
        (package_name_of_key, "a.b.c", "not a package's record key"),
        (package_name_of_key, "logics/worlds", "not a package's record key"),
        (package_name_of_key, "logics.worlds:1.0.0", "not a package's record key"),
        (split_version_key, "logics.worlds", "not a version's record key"),
        (split_version_key, "logics.worlds:", "not a version's record key"),
        (split_version_key, "logics/worlds:1.0.0", "not a package's record key"),
        (split_version_key, ":1.0.0", "not a package's record key"),
    ],
)
def test_names_and_keys_refuse_each_others_separators(
    parse: Callable[[str], PackageName | tuple[PackageName, str]],
    text: str,
    refusal: str,
) -> None:
    with pytest.raises(ValueError, match=refusal):
        parse(text)


@pytest.mark.parametrize("publisher", ["", "alice.test", "a-b.example.org", DID])
@pytest.mark.parametrize("name", [WORLDS, COUNTS])
def test_a_reference_is_a_package_alone_or_after_its_publisher(
    publisher: str, name: PackageName
) -> None:
    written = f"@{publisher}/{name.render()}" if publisher else name.render()
    assert parse_package_reference(written) == (publisher, name)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "@",
        "@/worlds",
        "@alice.test",
        "@alice.test/",
        "@alice/worlds",
        "@alice/logics/worlds",
        "@logics/worlds",
        "@did:plc/worlds",
        "@alice.test/a/b/c",
        "@alice.test/logics.worlds",
        "@alice.test/worlds@1.0.0",
        "alice.test/worlds",
        f"{DID}/worlds",
        "logics/worlds@1.0.0",
        "logics/",
        "/worlds",
        "@@alice.test/worlds",
        f"at://{DID}/{PACKAGE_COLLECTION}/worlds",
    ],
)
def test_malformed_package_references_are_refused(text: str) -> None:
    with pytest.raises(ValueError, match="not a package reference"):
        parse_package_reference(text)


def test_a_workspace_reference_is_one_name_alone_or_after_its_publisher() -> None:
    assert parse_workspace_reference("logics") == ("", "logics")
    assert parse_workspace_reference("@alice.test/logics") == ("alice.test", "logics")
    assert parse_workspace_reference(f"@{DID}/logics") == (DID, "logics")
    for member in ("logics/worlds", "@alice.test/logics/worlds"):
        with pytest.raises(ValueError, match="package worlds of the workspace logics"):
            parse_workspace_reference(member)
    for bad in ("", "@alice/logics", "@alice.test/a/b/c", "alice.test/logics"):
        with pytest.raises(ValueError, match="not a workspace reference"):
            parse_workspace_reference(bad)


@pytest.mark.parametrize(
    "uri",
    [
        f"at://alice.test/{PACKAGE_COLLECTION}/worlds",
        f"at://{DID}/{COLLECTION}/worlds",
        f"at://{DID}/{PACKAGE_COLLECTION}/Worlds",
        f"at://{DID}/{PACKAGE_COLLECTION}/a.b.c",
        f"at://{DID}/{PACKAGE_COLLECTION}/logics/worlds",
        f"at://{DID}/{PACKAGE_COLLECTION}/logics.worlds:1.0.0",
        f"at://{DID}/{PACKAGE_COLLECTION}/",
        f"{DID}/{PACKAGE_COLLECTION}/worlds",
    ],
)
def test_what_is_not_a_packages_uri_is_refused(uri: str) -> None:
    with pytest.raises(ValueError, match="not a package's AT-URI"):
        split_package_uri(uri)


def test_a_workspaces_uri_holds_one_name() -> None:
    uri = workspace_uri(DID, "logics")
    assert split_workspace_uri(uri) == (DID, "logics")
    for bad in (
        f"{uri}.worlds",
        f"{uri}/worlds",
        uri.replace("/logics", "/Logics"),
        uri.replace(DID, "alice.test"),
        package_uri(DID, COUNTS),
    ):
        with pytest.raises(ValueError, match="not a workspace's AT-URI"):
            split_workspace_uri(bad)
