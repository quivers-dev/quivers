"""Provenance exports validate against their published schema and validator.

A run's W3C PROV account validates against the PROV-JSON submission's JSON
Schema (vendored, its source and hash pinned below), and an experiment's
Workflow Run RO-Crate passes crs4's RO-Crate validator at the
``workflow-run-crate-0.5`` profile, offline: the remote documents the
validator reads are vendored with their sources and hashes pinned, and the
network is refused while it runs. Each validation is shown to reject a
broken export, so neither passes vacuously.
"""

from __future__ import annotations

import copy
import hashlib
import io
import json
import socket
import subprocess
import sys
from pathlib import Path

import jsonschema
import pytest
from requests import PreparedRequest, Response
from requests.adapters import BaseAdapter, HTTPAdapter
from requests_cache import CachedSession
from rocrate_validator import services
from rocrate_validator.models import ValidationSettings
from rocrate_validator.utils.uri import URI
from urllib3.response import HTTPResponse

from quivers.experiments import (
    RO_CRATE_CONTEXT,
    PointRun,
    plan_experiment,
    prov_document,
    run_experiment,
    swhid,
    write_crate,
)
from quivers.qiec.serialization import JsonValue

from tests.experiments._support import at, obj, store_of, write_program

SCHEMA = (
    Path(__file__).resolve().parents[1]
    / "fixtures"
    / "experiments"
    / "prov-json.schema.json"
)
SCHEMA_SOURCE = "https://www.w3.org/Submission/2013/SUBM-prov-json-20130424/schema"
SCHEMA_SHA256 = "39e79eec9f4a0c40f5177acced678b97e612b483671fd4edc77af46c8502fb36"
CRATE_PROFILE = "workflow-run-crate-0.5"
FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "experiments"
VENDORED: dict[str, tuple[Path, str]] = {
    RO_CRATE_CONTEXT: (
        FIXTURES / "ro-crate-1.1-context.jsonld",
        "4a8c4cbdfd73d3d11be5ebe135f6122a0fc711fd1433e4258a748c80cc257ab7",
    ),
}
"""Every remote document the crate validator fetches, by URL, with the vendored
copy and its sha256. The RO-Crate 1.1 context is served from
https://www.researchobject.org/ro-crate/specification/1.1/context.jsonld."""


def _validator() -> jsonschema.Draft4Validator:
    return jsonschema.Draft4Validator(
        json.loads(SCHEMA.read_text()), format_checker=jsonschema.FormatChecker()
    )


def _runs(root: Path) -> tuple[Path, tuple[PointRun, ...]]:
    module = write_program(root)
    plan = plan_experiment(module, "forward")
    return module, run_experiment(plan, store=store_of(root))


def test_the_vendored_schema_is_the_published_prov_json_schema() -> None:
    assert hashlib.sha256(SCHEMA.read_bytes()).hexdigest() == SCHEMA_SHA256
    schema = json.loads(SCHEMA.read_text())
    assert schema["$schema"] == "http://json-schema.org/draft-04/schema#"
    assert schema["description"] == "Schema for a PROV-JSON document"
    assert SCHEMA_SOURCE.startswith("https://www.w3.org/Submission/")


def test_a_run_s_prov_account_validates(tmp_path: Path) -> None:
    _, runs = _runs(tmp_path)
    for run in runs:
        document = prov_document(run.record)
        _validator().validate(document)
        key = f"run:{run.point.hash}"
        bundle = obj(document, "bundle", key)
        assert at(bundle, "entity", f"{key}.program", "qvr:contentHash") == at(
            run.record, "inputs", "entry_hash"
        )
        assert at(bundle, "entity", f"{key}.data0", "qvr:blake3") == at(
            run.record, "inputs", "data", 0, "digest"
        )
        swh = at(bundle, "entity", f"{key}.source0", "qvr:swhid")
        assert isinstance(swh, str) and swh.startswith("swh:1:cnt:")
        assert at(bundle, "activity", f"{key}.run", "prov:startTime") == at(
            run.record, "started"
        )
        assert (
            at(bundle, "wasGeneratedBy", "_:generated", "prov:activity") == f"{key}.run"
        )


def _broken_usage(document: dict[str, JsonValue], key: str) -> None:
    del obj(document, "bundle", key, "used", "_:used0")["prov:entity"]


def _nested_attribute(document: dict[str, JsonValue], key: str) -> None:
    entity = obj(document, "bundle", key, "entity", f"{key}.configuration")
    entity["qvr:options"] = {"nested": {"object": 1}}


def _unknown_section(document: dict[str, JsonValue], key: str) -> None:
    del key
    document["results"] = {}


@pytest.mark.parametrize(
    "breakage",
    [_broken_usage, _nested_attribute, _unknown_section],
    ids=["usage-without-entity", "nested-attribute", "unknown-section"],
)
def test_the_prov_schema_rejects_a_broken_account(tmp_path: Path, breakage) -> None:
    _, runs = _runs(tmp_path)
    document = prov_document(runs[0].record)
    broken = copy.deepcopy(document)
    breakage(broken, f"run:{runs[0].point.hash}")
    with pytest.raises(jsonschema.ValidationError):
        _validator().validate(broken)


class _VendoredDocuments(BaseAdapter):
    """Serve the vendored copies of the documents the crate validator fetches."""

    def send(
        self,
        request: PreparedRequest,
        stream: bool = False,
        timeout: float | tuple[float | None, float | None] | None = None,
        verify: bool | str = True,
        cert: str | tuple[str, str] | None = None,
        proxies: dict[str, str] | None = None,
    ) -> Response:
        """Answer a request from the vendored documents.

        Parameters
        ----------
        request : PreparedRequest
            The request.
        stream, timeout, verify, cert, proxies
            Transport options, unused: nothing goes to the network.

        Returns
        -------
        Response
            The vendored document.

        Raises
        ------
        AssertionError
            If the request is for a document that is not vendored.
        """
        del stream, timeout, verify, cert, proxies
        assert request.url in VENDORED, f"{request.url} is not vendored"
        body = VENDORED[request.url][0].read_bytes()
        raw = HTTPResponse(
            body=io.BytesIO(body),
            status=200,
            headers={"Content-Type": "application/ld+json"},
            preload_content=False,
        )
        return HTTPAdapter().build_response(request, raw)

    def close(self) -> None:
        """Release nothing: the adapter holds no connection."""


def _vendored_cache(directory: Path) -> Path:
    """An HTTP cache of the crate validator holding every vendored document."""
    path = directory / "rocrate-http-cache"
    session = CachedSession(cache_name=str(path), backend="sqlite", expire_after=-1)
    session.mount("https://", _VendoredDocuments())
    for url in VENDORED:
        assert session.get(url).status_code == 200
    session.close()
    return path


@pytest.fixture
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    """Refuse every network connection for the test."""

    def refuse(*args: object, **kwargs: object) -> None:
        del args, kwargs
        raise OSError("the network is disabled in this test")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


def _validate_crate(directory: Path) -> list[str]:
    result = services.validate(
        ValidationSettings(
            rocrate_uri=URI(str(directory)),
            profile_identifier=CRATE_PROFILE,
            requirement_severity="REQUIRED",
            offline=True,
            cache_path=_vendored_cache(directory.parent),
        )
    )
    return [str(issue.message) for issue in result.get_issues()]


def test_the_vendored_documents_are_the_published_ones() -> None:
    for url, (path, sha256) in VENDORED.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == sha256, url
    context = json.loads(VENDORED[RO_CRATE_CONTEXT][0].read_text())
    assert context["@id"] == RO_CRATE_CONTEXT


def test_the_network_is_refused_under_the_offline_fixture(offline: None) -> None:
    del offline
    with pytest.raises(OSError, match="disabled"):
        socket.create_connection(("w3id.org", 443))


def test_the_workflow_run_crate_validates(tmp_path: Path, offline: None) -> None:
    del offline
    module, runs = _runs(tmp_path)
    metadata = write_crate(
        [run.record for run in runs], file=module, directory=tmp_path / "crate"
    )
    assert _validate_crate(metadata.parent) == []
    crate = json.loads(metadata.read_text())
    graph = {item["@id"]: item for item in crate["@graph"]}
    actions = [item for item in graph.values() if item.get("@type") == "CreateAction"]
    assert len(actions) == 3
    for action, run in zip(
        sorted(actions, key=lambda a: a["startTime"] + a["@id"]), runs, strict=False
    ):
        del run
        assert action["instrument"] == {"@id": "model.qvr"}
        for item in action["result"]:
            assert (metadata.parent / item["@id"]).is_file()
    assert (metadata.parent / "y.json").read_text() == (tmp_path / "y.json").read_text()
    workflow = graph["model.qvr"]
    assert "ComputationalWorkflow" in workflow["@type"]
    assert {item["@id"] for item in workflow["input"]} == {"#param-scale", "#param-y"}


@pytest.mark.parametrize(
    "breakage",
    ["instrument", "conformsTo"],
)
def test_the_crate_validator_rejects_a_broken_crate(
    tmp_path: Path, breakage: str, offline: None
) -> None:
    del offline
    module, runs = _runs(tmp_path)
    metadata = write_crate(
        [run.record for run in runs], file=module, directory=tmp_path / "crate"
    )
    crate = json.loads(metadata.read_text())
    for item in crate["@graph"]:
        if breakage == "instrument" and item.get("@type") == "CreateAction":
            del item["instrument"]
        if breakage == "conformsTo" and item.get("@id") == "./":
            del item["conformsTo"]
    metadata.write_text(json.dumps(crate))
    assert _validate_crate(metadata.parent) != []


def test_a_swhid_is_the_git_blob_identifier(tmp_path: Path) -> None:
    assert swhid(b"hello\n") == "swh:1:cnt:ce013625030ba8dba906f756967f9e9ca394464a"
    module = write_program(tmp_path)
    if sys.platform == "emscripten":
        from dulwich.objects import Blob

        blob = Blob.from_string(module.read_bytes()).id.decode()
    else:
        blob = subprocess.run(
            ["git", "hash-object", str(module)],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    assert swhid(module.read_bytes()) == f"swh:1:cnt:{blob}"


def test_prov_preserves_preparation_dependencies(tmp_path: Path) -> None:
    from tests.experiments.test_preparation import _write

    module = _write(tmp_path)
    first, _ = run_experiment(plan_experiment(module), store=store_of(tmp_path))
    document = prov_document(first.record)
    _validator().validate(document)
    key = f"run:{first.point.hash}"
    bundle = obj(document, "bundle", key)
    assert at(bundle, "entity", f"{key}.preparation0", "qvr:artifactKey") == at(
        first.record, "inputs", "preparation", 0, "key"
    )
    relationships = obj(bundle, "wasDerivedFrom")
    assert (
        at(relationships, "_:preparation0_from_argument0", "prov:usedEntity")
        == f"{key}.data0"
    )
    assert {
        at(relationships, f"_:preparation1_from_argument{i}", "prov:usedEntity")
        for i in range(2)
    } == {f"{key}.preparation0", f"{key}.configuration"}
