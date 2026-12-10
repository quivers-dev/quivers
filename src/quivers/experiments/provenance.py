"""Provenance of experiment runs: W3C PROV and Workflow Run RO-Crate.

A run's record says which program ran, on which data, under which
configuration, and what it produced. `prov_document` states this in the
W3C PROV data model, serialized as PROV-JSON: one bundle per run, in which
the run is an *activity* that *used* the program, its source files, its data,
and its configuration (*entities*), was associated with the quivers engine
(a software *agent*), and *generated* the result, which *was derived from*
the program and the data. Every entity carries its content hash; a source
file also carries its Software Heritage identifier (SWHID), the intrinsic
identifier under which the archive serves the file once it is archived.

`write_crate` packages an experiment as a Workflow Run RO-Crate: the module
declaring the experiment is the crate's main workflow (its formal
parameters are the names the experiment gives values to), every run is a
``CreateAction`` whose instrument is the workflow, whose objects are the
data files and values it used, and whose results are its record and its
PROV document, and the root dataset conforms to the Process Run Crate,
Workflow Run Crate, and Workflow RO-Crate profiles.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

from quivers.experiments._dependencies import dependency_content, resolve_dependency
from quivers.experiments.errors import ExperimentError
from quivers.qiec.content_hash import CoreJson, content_digest, tagged_digest
from quivers.qiec.serialization import JsonValue

PROV_NAMESPACE = "https://quivers.dev/ns/experiment#"
"""The namespace of the ``qvr:`` attributes and types of a PROV document."""

RUN_NAMESPACE = "urn:qvr:experiment:"
"""The namespace of a PROV document's identifiers: a run's hash names it."""

RO_CRATE_CONTEXT = "https://w3id.org/ro/crate/1.1/context"
"""The JSON-LD context of the crate's metadata."""

CRATE_PROFILES = (
    "https://w3id.org/ro/wfrun/process/0.5",
    "https://w3id.org/ro/wfrun/workflow/0.5",
    "https://w3id.org/workflowhub/workflow-ro-crate/1.0",
)
"""The profiles a crate's root dataset conforms to."""

FORMAL_PARAMETER_PROFILE = "https://bioschemas.org/profiles/FormalParameter/1.0-RELEASE"
"""The Bioschemas profile each input and output parameter of a crate conforms to."""

COMPUTATIONAL_WORKFLOW_PROFILE = (
    "https://bioschemas.org/profiles/ComputationalWorkflow/1.0-RELEASE"
)
"""The Bioschemas profile a crate's main workflow entity conforms to."""

_LANGUAGE = "https://quivers.dev/qvr"


def _object(value: JsonValue, what: str) -> dict[str, JsonValue]:
    if not isinstance(value, dict):
        raise ExperimentError(
            "experiment-record", f"a record's {what} is not an object"
        )
    return value


def _list(value: JsonValue, what: str) -> list[JsonValue]:
    if not isinstance(value, list):
        raise ExperimentError("experiment-record", f"a record's {what} is not a list")
    return value


def _text(value: JsonValue, what: str) -> str:
    if not isinstance(value, str):
        raise ExperimentError("experiment-record", f"a record's {what} is not text")
    return value


def outputs_digest(record: JsonValue) -> str:
    """The content hash of a record's outputs.

    Parameters
    ----------
    record : JsonValue
        A run record.

    Returns
    -------
    str
        The digest of the outputs' canonical JSON.

    Raises
    ------
    ExperimentError
        If the record has no outputs.
    """
    outputs = _object(record, "record").get("outputs")
    if outputs is None:
        raise ExperimentError("experiment-record", "a record has no outputs")
    return tagged_digest("experiment-outputs", cast(CoreJson, outputs))


def prov_document(record: JsonValue) -> dict[str, JsonValue]:
    """The W3C PROV account of one run, as a PROV-JSON document.

    Parameters
    ----------
    record : JsonValue
        A run record (`run_experiment`).

    Returns
    -------
    dict[str, JsonValue]
        A PROV-JSON document holding one bundle, named by the run's hash,
        with the run activity, its entities and agent, and the relations
        between them.

    Raises
    ------
    ExperimentError
        If the record is malformed.
    """
    fields = _object(record, "record")
    inputs = _object(fields.get("inputs"), "inputs")
    run_hash = _text(fields.get("hash"), "hash")
    bundle_id = f"run:{run_hash}"
    activity = f"run:{run_hash}.run"
    program = f"run:{run_hash}.program"
    configuration = f"run:{run_hash}.configuration"
    result = f"run:{run_hash}.result"
    agent = "run:quivers"
    entities: dict[str, JsonValue] = {
        program: {
            "prov:type": {"$": "qvr:Program", "type": "prov:QUALIFIED_NAME"},
            "prov:label": _text(inputs.get("program"), "program"),
            "qvr:entry": _text(inputs.get("entry"), "entry"),
            "qvr:entryKind": _text(inputs.get("entry_kind"), "entry kind"),
            "qvr:contentHash": _text(inputs.get("entry_hash"), "entry hash"),
        },
        configuration: {
            "prov:type": {"$": "qvr:Configuration", "type": "prov:QUALIFIED_NAME"},
            "qvr:method": _text(inputs.get("method"), "method"),
            "qvr:options": json.dumps(inputs.get("options"), sort_keys=True),
            "qvr:values": json.dumps(inputs.get("values"), sort_keys=True),
            "qvr:seed": cast(int, inputs.get("seed")),
            "qvr:links": json.dumps(inputs.get("links"), sort_keys=True),
            "qvr:handlers": json.dumps(inputs.get("handlers")),
        },
        result: {
            "prov:type": {"$": "qvr:Result", "type": "prov:QUALIFIED_NAME"},
            "prov:label": f"outputs of experiment {_text(fields.get('experiment'), 'experiment')}",
            "qvr:contentHash": outputs_digest(record),
            "qvr:experimentHash": _text(
                fields.get("experiment_hash"), "experiment hash"
            ),
        },
    }
    used: dict[str, JsonValue] = {}
    derived: dict[str, JsonValue] = {}
    started = _text(fields.get("started"), "start time")
    ended = _text(fields.get("ended"), "end time")
    usages = [program, configuration]
    for index, source in enumerate(_list(inputs.get("sources"), "sources")):
        item = _object(source, "source")
        identifier = f"run:{run_hash}.source{index}"
        entities[identifier] = {
            "prov:type": {"$": "qvr:SourceFile", "type": "prov:QUALIFIED_NAME"},
            "prov:location": _text(item.get("path"), "source path"),
            "qvr:module": _text(item.get("module"), "source module"),
            "qvr:blake3": _text(item.get("digest"), "source digest"),
            "qvr:swhid": _text(item.get("swhid"), "source identifier"),
        }
        derived[f"_:program_from_source{index}"] = {
            "prov:generatedEntity": program,
            "prov:usedEntity": identifier,
        }
        usages.append(identifier)
    bindings: dict[str, str] = {}
    for index, data in enumerate(_list(inputs.get("data"), "data")):
        item = _object(data, "data")
        identifier = f"run:{run_hash}.data{index}"
        name = _text(item.get("name"), "data name")
        bindings[name] = identifier
        entities[identifier] = {
            "prov:type": {"$": "qvr:Data", "type": "prov:QUALIFIED_NAME"},
            "prov:label": name,
            "prov:location": _text(item.get("path"), "data path"),
            "qvr:blake3": _text(item.get("digest"), "data digest"),
            **(
                {"qvr:reader": _text(item["reader"], "data reader")}
                if "reader" in item
                else {}
            ),
        }
        derived[f"_:result_from_data{index}"] = {
            "prov:generatedEntity": result,
            "prov:usedEntity": identifier,
            "prov:activity": activity,
        }
        usages.append(identifier)
    for index, upstream in enumerate(_list(inputs.get("upstream", []), "upstream")):
        item = _object(upstream, "upstream")
        identifier = f"run:{run_hash}.upstream{index}"
        name = _text(item.get("name"), "upstream name")
        point = _text(item.get("hash"), "upstream point hash")
        bindings[name] = identifier
        select = item.get("select")
        entities[identifier] = {
            "prov:type": {"$": "qvr:UpstreamResult", "type": "prov:QUALIFIED_NAME"},
            "prov:label": name,
            "qvr:experiment": _text(item.get("experiment"), "upstream experiment"),
            "qvr:pointHash": point,
            "qvr:recordKey": _text(item.get("record"), "upstream record"),
            **(
                {"qvr:select": _text(select, "upstream projection")}
                if select is not None
                else {}
            ),
            # a record names the declaring module of an upstream; a record
            # without one read an experiment of its own module
            **(
                {"qvr:module": _text(item.get("module"), "upstream module")}
                if "module" in item
                else {}
            ),
        }
        # the value read is the result the upstream point's bundle generated
        derived[f"_:upstream{index}_from_result"] = {
            "prov:generatedEntity": identifier,
            "prov:usedEntity": f"run:{point}.result",
        }
        derived[f"_:result_from_upstream{index}"] = {
            "prov:generatedEntity": result,
            "prov:usedEntity": identifier,
            "prov:activity": activity,
        }
        usages.append(identifier)
    for index, prepared in enumerate(
        _list(inputs.get("preparation", []), "preparation")
    ):
        item = _object(prepared, "preparation stage")
        identifier = f"run:{run_hash}.preparation{index}"
        entities[identifier] = {
            "prov:type": {"$": "qvr:PreparedInputs", "type": "prov:QUALIFIED_NAME"},
            "prov:label": _text(item.get("entry"), "preparation entry"),
            "qvr:artifactKey": _text(item.get("key"), "preparation key"),
            "qvr:contentHash": _text(
                item.get("computation"), "preparation computation"
            ),
            "qvr:outputs": json.dumps(item.get("outputs")),
        }
        dependencies = dict.fromkeys(
            bindings.get(_text(name, "preparation argument"), configuration)
            for name in _list(item.get("arguments"), "preparation arguments")
        )
        for arg, dependency in enumerate(dependencies):
            derived[f"_:preparation{index}_from_argument{arg}"] = {
                "prov:generatedEntity": identifier,
                "prov:usedEntity": dependency,
            }
        derived[f"_:result_from_preparation{index}"] = {
            "prov:generatedEntity": result,
            "prov:usedEntity": identifier,
            "prov:activity": activity,
        }
        usages.append(identifier)
        for name in _list(item.get("outputs"), "preparation outputs"):
            bindings[_text(name, "preparation output")] = identifier
    for index, entity in enumerate(usages):
        used[f"_:used{index}"] = {
            "prov:activity": activity,
            "prov:entity": entity,
            "prov:time": started,
        }
    derived["_:result_from_program"] = {
        "prov:generatedEntity": result,
        "prov:usedEntity": program,
        "prov:activity": activity,
    }
    bundle: dict[str, JsonValue] = {
        "entity": entities,
        "activity": {
            activity: {
                "prov:startTime": started,
                "prov:endTime": ended,
                "prov:type": {"$": "qvr:ExperimentRun", "type": "prov:QUALIFIED_NAME"},
                "prov:label": f"run of experiment {fields.get('experiment')}",
                "qvr:engine": _text(fields.get("engine"), "engine"),
            }
        },
        "agent": {
            agent: {
                "prov:type": {"$": "prov:SoftwareAgent", "type": "prov:QUALIFIED_NAME"},
                "prov:label": "quivers",
                "qvr:version": _text(fields.get("quivers"), "version"),
            }
        },
        "used": used,
        "wasGeneratedBy": {
            "_:generated": {
                "prov:entity": result,
                "prov:activity": activity,
                "prov:time": ended,
            }
        },
        "wasAssociatedWith": {
            "_:associated": {"prov:activity": activity, "prov:agent": agent}
        },
        "wasDerivedFrom": derived,
        "wasAttributedTo": {
            "_:attributed": {"prov:entity": result, "prov:agent": agent}
        },
    }
    return {
        "prefix": {"qvr": PROV_NAMESPACE, "run": RUN_NAMESPACE},
        "entity": {
            bundle_id: {
                "prov:type": {"$": "prov:Bundle", "type": "prov:QUALIFIED_NAME"},
                "prov:label": f"provenance of a run of experiment {fields.get('experiment')}",
            }
        },
        "bundle": {bundle_id: bundle},
    }


def _parameter_type(value: JsonValue) -> str:
    if isinstance(value, bool):
        return "Boolean"
    if isinstance(value, int):
        return "Integer"
    if isinstance(value, float):
        return "Float"
    if isinstance(value, str):
        return "Text"
    return "Collection"


_ENCODINGS = {
    ".qvr": "text/plain",
    ".md": "text/markdown",
    ".json": "application/json",
    ".csv": "text/csv",
}


def _encoding(path: str) -> str:
    return _ENCODINGS.get(Path(path).suffix, "application/octet-stream")


def _copy(source: Path, crate: Path, relative: str) -> str:
    target = crate / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    return relative


def _write_dependency(
    crate: Path, *, file: str, name: str, dependency: str, digest: str
) -> str:
    """Write a package data dependency's content into a crate.

    Parameters
    ----------
    crate : Path
        The crate's directory.
    file : str
        The module file declaring the experiment.
    name : str
        The parameter the data is given to.
    dependency : str
        The ``[data]`` entry of the module's package.
    digest : str
        The content digest the run record names.

    Returns
    -------
    str
        The content's path in the crate, under ``data/``.

    Raises
    ------
    ExperimentError
        With code ``experiment-record`` if the content ``qvr.lock`` pins is
        not the content the run read, or as `resolve_dependency` if the
        dependency cannot be resolved or read.
    """
    resolved = resolve_dependency(file, name, dependency, line=0, column=0)
    content = dependency_content(file, name, dependency, line=0, column=0)
    if content_digest(content) != digest:
        raise ExperimentError(
            "experiment-record",
            f"data {name}: dependency {dependency!r} has content "
            f"blake3:{content_digest(content)}, not the blake3:{digest} the run read",
        )
    relative = f"data/{resolved.content}"
    target = crate / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(content)
    return relative


def _crate_path(written: str, kind: str) -> str:
    path = Path(written)
    if path.is_absolute() or ".." in path.parts:
        return f"{kind}/{path.name}"
    return path.as_posix()


def write_crate(
    records: Sequence[JsonValue],
    *,
    file: str | Path,
    directory: str | Path,
) -> Path:
    """Package an experiment's runs as a Workflow Run RO-Crate.

    Parameters
    ----------
    records : Sequence[JsonValue]
        The run records of one experiment (its points).
    file : str | Path
        The module file declaring the experiment; the paths a record names
        are relative to its directory.
    directory : str | Path
        Where the crate is written; created if absent.

    Returns
    -------
    Path
        The crate's ``ro-crate-metadata.json``.

    Raises
    ------
    ExperimentError
        If there are no records, they belong to different experiments, or
        a record is malformed.
    OSError
        If a source or data file cannot be copied.
    """
    if not records:
        raise ExperimentError("experiment-record", "a crate needs at least one run")
    crate = Path(directory)
    crate.mkdir(parents=True, exist_ok=True)
    base = Path(file).resolve().parent
    first = _object(records[0], "record")
    experiment = _text(first.get("experiment"), "experiment")
    experiment_hash = _text(first.get("experiment_hash"), "experiment hash")
    workflow_path = _copy(Path(file), crate, _crate_path(Path(file).name, "sources"))
    graph: list[JsonValue] = []
    parts: list[str] = [workflow_path]
    parameters: dict[str, dict[str, JsonValue]] = {}
    actions: list[JsonValue] = []
    files: dict[str, dict[str, JsonValue]] = {}

    def parameter(name: str, additional: str) -> str:
        identifier = f"#param-{name}"
        parameters.setdefault(
            identifier,
            {
                "@id": identifier,
                "@type": "FormalParameter",
                "conformsTo": {"@id": FORMAL_PARAMETER_PROFILE},
                "name": name,
                "additionalType": additional,
            },
        )
        return identifier

    output_parameter = "#param-record"
    parameters[output_parameter] = {
        "@id": output_parameter,
        "@type": "FormalParameter",
        "conformsTo": {"@id": FORMAL_PARAMETER_PROFILE},
        "name": "record",
        "additionalType": "File",
        "description": "the run's record: inputs, content hashes, and outputs",
    }
    provenance_parameter = "#param-provenance"
    parameters[provenance_parameter] = {
        "@id": provenance_parameter,
        "@type": "FormalParameter",
        "conformsTo": {"@id": FORMAL_PARAMETER_PROFILE},
        "name": "provenance",
        "additionalType": "File",
        "description": "the run's W3C PROV account, as PROV-JSON",
    }
    for record in records:
        fields = _object(record, "record")
        if (
            fields.get("experiment") != experiment
            or fields.get("experiment_hash") != experiment_hash
        ):
            raise ExperimentError(
                "experiment-record", "a crate packages the runs of one experiment"
            )
        inputs = _object(fields.get("inputs"), "inputs")
        run_hash = _text(fields.get("hash"), "hash")
        objects: list[JsonValue] = []
        for source in _list(inputs.get("sources"), "sources"):
            item = _object(source, "source")
            written = _text(item.get("path"), "source path")
            relative = _crate_path(written, "sources")
            if relative not in files:
                _copy(base / written, crate, relative)
                files[relative] = {
                    "@id": relative,
                    "@type": ["File", "SoftwareSourceCode"],
                    "name": f"module {_text(item.get('module'), 'source module')}",
                    "encodingFormat": _encoding(relative),
                    "programmingLanguage": {"@id": _LANGUAGE},
                    "identifier": _text(item.get("swhid"), "source identifier"),
                }
        for data in _list(inputs.get("data"), "data"):
            item = _object(data, "data")
            written = _text(item.get("path"), "data path")
            name = _text(item.get("name"), "data name")
            if "dependency" in item:
                dependency = _text(item["dependency"], "data dependency")
                relative = _write_dependency(
                    crate,
                    file=str(file),
                    name=name,
                    dependency=dependency,
                    digest=_text(item.get("digest"), "data digest"),
                )
                written = f'dependency "{dependency}"'
            else:
                relative = _crate_path(written, "data")
                if relative not in files:
                    _copy(base / written, crate, relative)
            if relative not in files:
                files[relative] = {
                    "@id": relative,
                    "@type": "File",
                    "name": written,
                    "encodingFormat": _encoding(relative),
                    "exampleOfWork": {"@id": parameter(name, "File")},
                    "identifier": f"blake3:{_text(item.get('digest'), 'data digest')}",
                }
            objects.append({"@id": relative})
        values = _object(inputs.get("values"), "values")
        for name in sorted(values):
            identifier = f"#value-{run_hash}-{name}"
            value = values[name]
            graph.append(
                {
                    "@id": identifier,
                    "@type": "PropertyValue",
                    "name": name,
                    "value": value
                    if isinstance(value, str | int | float)
                    else json.dumps(value),
                    "exampleOfWork": {"@id": parameter(name, _parameter_type(value))},
                }
            )
            objects.append({"@id": identifier})
        record_path = f"runs/{run_hash}/record.json"
        prov_path = f"runs/{run_hash}/provenance.json"
        (crate / record_path).parent.mkdir(parents=True, exist_ok=True)
        (crate / record_path).write_text(
            json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        (crate / prov_path).write_text(
            json.dumps(prov_document(record), indent=2, sort_keys=True, allow_nan=False)
            + "\n",
            encoding="utf-8",
        )
        files[record_path] = {
            "@id": record_path,
            "@type": "File",
            "name": f"record of run {run_hash}",
            "encodingFormat": "application/json",
            "exampleOfWork": {"@id": output_parameter},
        }
        files[prov_path] = {
            "@id": prov_path,
            "@type": "File",
            "name": f"W3C PROV account of run {run_hash}",
            "encodingFormat": "application/json",
            "conformsTo": {"@id": "https://www.w3.org/Submission/prov-json/"},
            "exampleOfWork": {"@id": provenance_parameter},
        }
        point = _object(fields.get("point"), "point")
        label = ", ".join(
            f"{key}={json.dumps(value)}"
            for key, value in sorted(
                _object(point.get("values"), "point values").items()
            )
        )
        actions.append(
            {
                "@id": f"#run-{run_hash}",
                "@type": "CreateAction",
                "name": f"run of experiment {experiment}"
                + (f" at {label}" if label else ""),
                "description": f"run {run_hash} of experiment {experiment}, "
                f"computed by quivers {_text(fields.get('quivers'), 'version')}",
                "identifier": f"{RUN_NAMESPACE}{run_hash}",
                "instrument": {"@id": workflow_path},
                "object": objects,
                "result": [{"@id": record_path}, {"@id": prov_path}],
                "startTime": _text(fields.get("started"), "start time"),
                "endTime": _text(fields.get("ended"), "end time"),
            }
        )
    parts.extend(path for path in files if path != workflow_path)
    workflow_inputs = [
        {"@id": identifier}
        for identifier in sorted(parameters)
        if identifier not in (output_parameter, provenance_parameter)
    ]
    workflow = {
        "@id": workflow_path,
        "@type": ["File", "SoftwareSourceCode", "ComputationalWorkflow"],
        "conformsTo": {"@id": COMPUTATIONAL_WORKFLOW_PROFILE},
        "name": f"experiment {experiment}",
        "encodingFormat": _encoding(workflow_path),
        "programmingLanguage": {"@id": _LANGUAGE},
        "input": workflow_inputs,
        "output": [{"@id": output_parameter}, {"@id": provenance_parameter}],
        "identifier": f"{RUN_NAMESPACE}{experiment_hash}",
    }
    files.pop(workflow_path, None)
    root = {
        "@id": "./",
        "@type": "Dataset",
        "name": f"experiment {experiment}",
        "description": f"Runs of the QVR experiment {experiment} "
        f"(hash {experiment_hash}), with their records and W3C PROV accounts.",
        "datePublished": datetime.now(UTC).date().isoformat(),
        "license": {"@id": "https://spdx.org/licenses/CC-BY-4.0"},
        "conformsTo": [{"@id": profile} for profile in CRATE_PROFILES],
        "mainEntity": {"@id": workflow_path},
        "hasPart": [{"@id": path} for path in parts],
        "mentions": [
            {"@id": cast(dict[str, JsonValue], action)["@id"]} for action in actions
        ],
    }
    contextual: list[JsonValue] = [
        {
            "@id": "ro-crate-metadata.json",
            "@type": "CreativeWork",
            "conformsTo": [
                {"@id": "https://w3id.org/ro/crate/1.1"},
                {"@id": "https://w3id.org/workflowhub/workflow-ro-crate/1.0"},
            ],
            "about": {"@id": "./"},
        },
        root,
        workflow,
        {
            "@id": _LANGUAGE,
            "@type": "ComputerLanguage",
            "name": "QVR",
            "url": {"@id": "https://quivers.dev"},
        },
        {
            "@id": "https://spdx.org/licenses/CC-BY-4.0",
            "@type": "CreativeWork",
            "name": "Creative Commons Attribution 4.0 International",
        },
        *(
            {"@id": profile, "@type": "CreativeWork", "name": name, "version": version}
            for profile, name, version in (
                (CRATE_PROFILES[0], "Process Run Crate", "0.5"),
                (CRATE_PROFILES[1], "Workflow Run Crate", "0.5"),
                (CRATE_PROFILES[2], "Workflow RO-Crate", "1.0"),
            )
        ),
    ]
    graph = [*contextual, *files.values(), *parameters.values(), *actions, *graph]
    metadata = crate / "ro-crate-metadata.json"
    metadata.write_text(
        json.dumps({"@context": RO_CRATE_CONTEXT, "@graph": graph}, indent=2) + "\n",
        encoding="utf-8",
    )
    return metadata


__all__ = [
    "COMPUTATIONAL_WORKFLOW_PROFILE",
    "CRATE_PROFILES",
    "FORMAL_PARAMETER_PROFILE",
    "PROV_NAMESPACE",
    "RO_CRATE_CONTEXT",
    "RUN_NAMESPACE",
    "outputs_digest",
    "prov_document",
    "write_crate",
]
