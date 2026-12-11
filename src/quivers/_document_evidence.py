"""Read and render pinned QVR results using only the Python standard library.

This file can also be invoked directly by a publication's Quarto pre-render
hook. It never imports the compiler, inference engine, or artifact store.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from dataclasses import asdict, dataclass
from hashlib import sha1, sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

RUN_FORMAT = "qvr-published-run/v1"
MANIFEST_FORMAT = "qvr-document-manifest/v1"
_DIGEST = re.compile(r"[0-9a-f]{64}")
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_-]*")
_FENCE = re.compile(r"^([ \t]*)(`{3,}|~{3,})(.*)$")


EXAMPLE_OPTIONS = r"\[(?:[^\[\]\n]|\[[^\[\]\n]*\])*\]"
"""An example's option block on one line, as ``[numbers=float64, seed=3]``.

The example forms written in a fence's info string and in a doc comment pass
it verbatim into the ``example`` declaration they spell, whose grammar reads
it."""

QVR_FENCE = re.compile(
    r"^(?P<indent>[ \t]*)```(?:qvr|R)"
    rf"(?P<example> example(?: (?P<options>{EXAMPLE_OPTIONS}))?)?"
    r"\r?\n(?P<body>.*?)^(?P=indent)```",
    re.M | re.S,
)
"""A fenced QVR block: its indentation, whether it is an example and the
example's option block, and its body."""

QVR_MARKER = re.compile(
    r"<!--\s*compile:\s*"
    r"(?:(false|standalone|cumulative|qiec|qiec-cumulative)"
    r"|file\s+(?P<path>[A-Za-z0-9_][A-Za-z0-9_./-]*\.qvr)"
    r'|refused\s+"(?P<refusal>[^"]+)")'
    r"(?:\s*,\s*because\s+(?P<reason>.*?))?\s*-->"
)
"""The compile-mode marker on the line before a fence: a mode, ``file`` and
the package path of the file the block is, or ``refused`` and the text its
diagnostic contains, with the reason a ``false`` marker gives after
``because``."""


def canonical(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def digest(kind, value):
    return sha256(kind.encode() + b"\0" + canonical(value)).hexdigest()


def object_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate field {key!r}")
        result[key] = value
    return result


def decode(payload):
    result = json.loads(payload, object_pairs_hook=object_pairs)
    canonical(result)
    return result


@dataclass(frozen=True, slots=True)
class RunRef:
    """The point, engine and content digests of one immutable experiment attempt."""

    point: str
    engine: str
    record: str
    outputs: str
    codec: str = "qvr-experiment-record/v1"

    @classmethod
    def of(cls, record):
        if record.get("format") != "qvr-experiment-record/v1":
            raise ValueError("unsupported experiment record format")
        if (
            not isinstance(record["engine"], str)
            or not record["engine"]
            or not _DIGEST.fullmatch(record["hash"])
            or not isinstance(record["file"], str)
            or not isinstance(record["experiment"], str)
            or not isinstance(record["point"]["index"], list)
            or not isinstance(record["outputs"], dict)
        ):
            raise ValueError("malformed experiment record")
        return cls(
            record["hash"],
            record["engine"],
            digest("qvr-run/v1", record),
            digest("qvr-outputs/v1", record["outputs"]),
        )


@dataclass(frozen=True, slots=True)
class DocumentRequest:
    """A located request for one experiment point, run and scalar observable."""

    anchor: str
    line: int
    column: int
    start: int
    end: int
    module: str | None
    experiment: str
    point: tuple[int, ...]
    run: str
    select: tuple[str, ...]
    require: str | None
    digits: int
    body: str | None

    @classmethod
    def parse(cls, anchor, line, column, start, end, text):
        header, separator, body = text.strip("\r\n").partition("\n")
        raw = decode(header)
        allowed = {
            "module",
            "experiment",
            "point",
            "run",
            "select",
            "require",
            "digits",
        }
        if not isinstance(raw, dict) or set(raw) - allowed:
            raise ValueError("unknown request fields")
        experiment, point, run, path = (
            raw.get(k) for k in ("experiment", "point", "run", "select")
        )
        if not isinstance(experiment, str) or not _NAME.fullmatch(experiment):
            raise ValueError("expected an experiment name")
        if not isinstance(point, list) or any(
            type(i) is not int or i < 0 for i in point
        ):
            raise ValueError(
                "point must give every zero-based sweep coordinate (use [] for a singleton)"
            )
        if not isinstance(run, str) or not _DIGEST.fullmatch(run):
            raise ValueError("run must be an immutable record digest")
        if not isinstance(path, str) or not re.fullmatch(
            r"[\w-]+(?:\.[\w-]+)*", path, re.ASCII
        ):
            raise ValueError("select must be a dot-separated observable path")
        module, required, digits = (
            raw.get("module"),
            raw.get("require"),
            raw.get("digits", 6),
        )
        if module is not None and (not isinstance(module, str) or not module):
            raise ValueError("module must be a relative file path")
        if required not in (None, "exact", "estimate", "sampled", "evaluated"):
            raise ValueError("unknown evidence requirement")
        if type(digits) is not int or not 1 <= digits <= 17:
            raise ValueError("digits must be an integer between 1 and 17")
        return cls(
            anchor,
            line,
            column,
            start,
            end,
            module,
            experiment,
            tuple(point),
            run,
            tuple(path.split(".")),
            required,
            digits,
            body.strip() if separator else None,
        )


class EvidenceError(ValueError):
    """A located failure to parse or verify a document result request."""

    def __init__(self, line: int, column: int, code: str, message: str) -> None:
        super().__init__(message)
        self.line = line
        self.column = column
        self.code = code

    def render(self, file: str | Path) -> str:
        """Format the diagnostic with its document path and source location."""
        return f"{file}:{self.line}:{self.column}: error[{self.code}]: {self}"


def requests(text):
    """Scan requests outside other Markdown fences, preserving byte ranges."""
    encoded = text.encode()
    offset = 0
    opening = None
    anchors = set()
    for number, raw in enumerate(text.splitlines(keepends=True), 1):
        next_offset = offset + len(raw.encode())
        match = _FENCE.fullmatch(raw.rstrip("\r\n"))
        if match is not None:
            indent, fence, info = match.groups()
            if opening is None:
                opening = (
                    fence,
                    info.strip(),
                    number,
                    len(indent),
                    offset,
                    next_offset,
                )
            else:
                token, header, line, column, start, content = opening
                if (
                    token[0] == fence[0]
                    and len(fence) >= len(token)
                    and not info.strip()
                ):
                    opening = None
                    if header == "{qvr-result}" or header.startswith("{qvr-result} "):
                        anchor = header.removeprefix("{qvr-result}").strip()
                        try:
                            if not _NAME.fullmatch(anchor) or anchor in anchors:
                                raise ValueError("expected a unique result anchor")
                            request = DocumentRequest.parse(
                                anchor,
                                line,
                                column,
                                start,
                                next_offset,
                                encoded[content:offset].decode(),
                            )
                        except (ValueError, TypeError) as error:
                            raise EvidenceError(
                                line, column, "evidence-request", str(error)
                            ) from error
                        anchors.add(anchor)
                        yield request
        offset = next_offset
    if opening is not None and opening[1].startswith("{qvr-result}"):
        raise EvidenceError(
            opening[2], opening[3], "evidence-request", "unclosed result fence"
        )


@dataclass(frozen=True, slots=True)
class OutputSchema:
    """The family, coordinates and serialization of a projected value."""

    family: str
    shape: tuple[int, ...] = ()
    axes: tuple[str, ...] = ()
    codec: str = "qvr-projection-json/v1"


@dataclass(frozen=True, slots=True)
class Projection:
    """A verified value with its run identity, selector, schema and evidence kind."""

    run: RunRef
    selector: tuple[str, ...]
    schema: OutputSchema
    value: object
    evidence: str

    @property
    def id(self):
        return digest("qvr-projection/v1", asdict(self))


def _field(value, key):
    if isinstance(value, dict) and key in value:
        return value[key]
    if (
        isinstance(value, list)
        and key.isascii()
        and key.isdecimal()
        and int(key) < len(value)
    ):
        return value[int(key)]
    raise ValueError(f"observable field or coordinate {key!r} is unavailable")


# the statistics a fit's summary stores for each site and reported value
_FIT_STATISTICS = frozenset(
    {"mean", "sd", "r_hat", "ess_bulk", "ess_tail", "mcse_mean", "mcse_sd"}
)


def _fit_projection(output, selector):
    table, *rest = selector
    if table == "summary" and len(rest) >= 2:
        site, statistic, *indices = rest
        if statistic in _FIT_STATISTICS:
            value = _field(_field(_field(output, table), site), statistic)
            for index in indices:
                value = _field(value, index)
            return value, OutputSchema("Real"), "estimate"
    if table == "quantile" and len(rest) >= 2:
        site, percentage, *indices = rest
        if not percentage.isdecimal() or not 0 <= int(percentage) <= 100:
            raise ValueError("quantile requires an integer percentile from 0 to 100")
        chains = _field(_field(output, "draws"), site)
        values = []
        for chain in chains:
            for draw in chain:
                for index in indices:
                    draw = _field(draw, index)
                if type(draw) not in (int, float):
                    raise ValueError(
                        "quantile requires finite draws and a scalar site coordinate"
                    )
                values.append(draw)
        if not values:
            raise ValueError("no draws were retained")
        ordered = sorted(values)
        rank = int(percentage) * (len(ordered) - 1) / 100
        lower, upper = math.floor(rank), math.ceil(rank)
        value = ordered[lower] + (rank - lower) * (ordered[upper] - ordered[lower])
        return value, OutputSchema("Real"), "estimate"
    raise ValueError(
        "expected summary.<site>.<statistic> or quantile.<site>.<percentile>"
    )


def _checked_carrier(output, selector, value, evidence):
    if selector[1] == "log_joint":
        carrier = {"family": "Real"}
    else:
        carrier = output.get("schema", {"family": "QIEC"})
    for key in selector[2:]:
        family = carrier["family"]
        if family == "QIEC":
            break
        if family not in {"Record", "Product"}:
            raise ValueError(f"{family} has no field or coordinate {key!r}")
        carrier = _field(carrier["fields"], key)
    family = carrier["family"]
    expected = {"Bool": (bool,), "Int": (int,), "String": (str,), "Real": (int, float)}
    if family == "Real" and isinstance(value, str) and evidence == "exact":
        return OutputSchema("Rational")
    if family in expected and type(value) not in expected[family]:
        raise ValueError(
            f"the retained value does not inhabit the checked {family} carrier"
        )
    if family in expected:
        return OutputSchema(family)
    return None


def project(record, ref, request):
    """Resolve a scalar selector against the run's versioned output family."""
    line, column = request.line, request.column
    if ref.record != request.run:
        raise EvidenceError(
            line, column, "evidence-corrupt", "immutable run digest differs"
        )
    if record["experiment"] != request.experiment or record["point"]["index"] != list(
        request.point
    ):
        raise EvidenceError(
            line,
            column,
            "evidence-stale",
            "record belongs to another experiment or point",
        )
    if record["file"] != Path(request.module or "").name and request.module is not None:
        raise EvidenceError(
            line, column, "evidence-stale", "record belongs to another module"
        )
    try:
        output = record["outputs"]
        selector = request.select
        kind = output["kind"]
        if kind == "fit":
            value, schema, evidence = _fit_projection(output, selector)
        else:
            if kind == "run":
                if (
                    len(selector) < 2
                    or selector[0] != "result"
                    or selector[1] not in {"value", "log_joint"}
                ):
                    raise ValueError("expected result.value or result.log_joint")
                evidence = (
                    "exact"
                    if record["inputs"]["method"] == "exact"
                    else output.get("evidence", "sampled")
                )
            elif kind == "learn":
                if output.get("complete") is not True:
                    raise ValueError("learning run is a partial checkpoint")
                evidence = _field(output["evidence"], ".".join(selector))
            else:
                raise ValueError(f"unsupported output kind {kind!r}")
            value = output
            for key in selector:
                value = _field(value, key)
            schema = (
                _checked_carrier(output, selector, value, evidence)
                if kind == "run"
                else None
            )
            if schema is None:
                schema = OutputSchema(
                    {float: "Real", int: "Int", bool: "Bool", str: "String"}.get(
                        type(value), "Rational"
                    )
                )
        rational = (
            isinstance(value, dict)
            and set(value) == {"numerator", "denominator"}
            and type(value["numerator"]) is int
            and type(value["denominator"]) is int
            and value["denominator"] > 0
        )
        if type(value) not in (int, float, bool, str) and not rational:
            raise ValueError("observable is unavailable or needs a scalar coordinate")
    except (ValueError, TypeError, KeyError, IndexError) as error:
        raise EvidenceError(line, column, "evidence-selector", str(error)) from error
    if (
        schema.family == "Rational"
        or (record["outputs"]["kind"] == "learn" and evidence == "exact")
    ) and isinstance(value, str):
        if not re.fullmatch(r"-?\d+(?:/[1-9]\d*)?", value):
            raise EvidenceError(
                line, column, "evidence-selector", "invalid exact rational"
            )
        schema = OutputSchema("Rational")
    if request.require is not None and request.require != evidence:
        raise EvidenceError(
            line,
            column,
            "evidence-kind",
            f"requested {request.require}, obtained {evidence}",
        )
    projection = Projection(ref, selector, schema, value, evidence)
    if request.body is not None and request.body != display(projection, request.digits):
        raise EvidenceError(
            line,
            column,
            "evidence-display",
            "embedded result differs from verified evidence",
        )
    return projection


def display(projection, digits):
    value = projection.value
    if isinstance(value, float):
        return format(value, f".{digits}g")
    if isinstance(value, dict):
        return f"{value['numerator']}/{value['denominator']}"
    return canonical(value).decode() if isinstance(value, bool) else str(value)


def _dependency(root, name):
    path = (root / name).resolve()
    if Path(name).is_absolute() or not path.is_relative_to(root.resolve()):
        raise ValueError(f"{name!r} must be inside the publication directory")
    return path


def literate_code_digest(payload: bytes) -> str:
    """Fingerprint QVR fences using the same patterns as the compiler's tangler."""
    text = payload.decode()
    code = []
    for match in QVR_FENCE.finditer(text):
        line = text.rfind("\n", 0, max(match.start() - 1, 0))
        marker = QVR_MARKER.search(text[line + 1 : match.start()].strip())
        code.append(
            [
                match.group("example"),
                match.group("indent"),
                match.group("body"),
                marker.group(0) if marker is not None else None,
            ]
        )
    return digest("qvr-literate-code/v1", code)


def matches_file_pin(payload: bytes, pin) -> bool:
    """Verify either a complete file pin or a literate module's QVR fences."""
    if isinstance(pin, str):
        return sha256(payload).hexdigest() == pin
    if isinstance(pin, dict) and pin.get("codec") == "qvr-literate-code/v1":
        return literate_code_digest(payload) == pin["digest"]
    raise ValueError("unknown portable input pin codec")


def read_archive(document, request):
    """Read one exported receipt and verify its record and archived dependencies."""
    root = document.resolve().parent
    path = root / "evidence" / f"{request.run}.json"
    try:
        archive = decode(path.read_bytes())
        if archive["format"] != RUN_FORMAT:
            raise ValueError("unknown archive format")
        payload = archive["payload"]
        if digest("qvr-run-export/v1", payload) != archive["digest"]:
            raise ValueError("archive checksum differs")
        record = payload["record"]
        ref = RunRef.of(record)
        if ref.record != request.run or payload["ref"] != asdict(ref):
            raise ValueError("archive does not contain the nominated run")
        module = request.module or (
            document.name if document.name.endswith(".qvr.md") else None
        )
        if payload["module"] != module:
            raise ValueError("request differs from the archived module")
        if "portable_files" in record["inputs"]:
            module_parent = Path(payload["module"]).parent
            pinned = {
                _dependency(root, module_parent / name)
                .relative_to(root)
                .as_posix(): expected
                for name, expected in record["inputs"]["portable_files"].items()
            }
            if payload["files"] != pinned:
                raise ValueError("archive file pins differ from the nominated run")
        for dependency, expected in payload["files"].items():
            if not matches_file_pin(
                _dependency(root, dependency).read_bytes(), expected
            ):
                raise EvidenceError(
                    request.line,
                    request.column,
                    "evidence-stale",
                    f"archived input {dependency!r} has changed",
                )
        return record, ref
    except OSError as error:
        raise EvidenceError(
            request.line, request.column, "evidence-missing", str(error)
        ) from error
    except (ValueError, TypeError, KeyError, AttributeError) as error:
        if isinstance(error, EvidenceError):
            raise
        raise EvidenceError(
            request.line, request.column, "evidence-corrupt", str(error)
        ) from error


def write_atomic(target, payload):
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, delete=False) as stream:
        try:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            os.replace(stream.name, target)
        finally:
            Path(stream.name).unlink(missing_ok=True)


def stage(document, target, *, recompute=False):
    """Prepare a Quarto projection manifest from an exported publication."""
    if target.resolve() == document.resolve():
        raise EvidenceError(
            1, 0, "evidence-request", "staging cannot replace the document"
        )
    source = document.read_bytes()
    items = {}
    for request in requests(source.decode()):
        record, ref = read_archive(document, request)
        projection = project(record, ref, request)
        items[request.anchor] = {
            "id": projection.id,
            "projection": asdict(projection),
            "display": display(projection, request.digits),
            "formatter": {"format": "qvr-scalar/v1", "digits": request.digits},
        }
    if not items:
        raise EvidenceError(1, 0, "evidence-request", "document has no result requests")
    manifest = {
        "format": MANIFEST_FORMAT,
        "profile": "portable-read-only/v1",
        "source": sha256(source).hexdigest(),
        "source_sha1": sha1(source, usedforsecurity=False).hexdigest(),
        "results": items,
    }
    payload = canonical(manifest) + b"\n"
    if recompute or not target.exists() or target.read_bytes() != payload:
        write_atomic(target, payload)
    return decode(payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("document", type=Path)
    parser.add_argument("--stage", type=Path, required=True)
    arguments = parser.parse_args()
    try:
        stage(arguments.document, arguments.stage)
    except EvidenceError as error:
        print(error.render(arguments.document), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
