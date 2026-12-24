"""A CI job is re-run only when the infrastructure alone failed it.

Each test hands the classifier a job as the jobs API reports it and requires
the verdict the module states: the signals of an unassigned job, a lost
runner, and a setup step that lost the network count, and nothing else does.
"""

from __future__ import annotations

import subprocess
from collections.abc import Callable, Mapping
from pathlib import Path

import pytest
import yaml

from tools import ci_retry
from tools.ci_retry import (
    Api,
    Json,
    Record,
    classify,
    decide,
    inspect,
    job_keys,
    needs_graph,
)

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW_TEXT = (ROOT / ci_retry.WORKFLOW).read_text(encoding="utf-8")
WORKFLOW = yaml.safe_load(WORKFLOW_TEXT)
SHA = "a" * 40
UNASSIGNED = (
    "The job was not acquired by Runner of type hosted even after multiple attempts"
)
LOST = (
    "The hosted runner lost communication with the server. Anything in your "
    "workflow that terminates the runner process, starves it for CPU/Memory, "
    "or blocks its network access can cause this error."
)
CHECKOUT = "Run actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1"


def _step(name: str, conclusion: str = "success") -> Record:
    return {"name": name, "conclusion": conclusion, "started_at": "t"}


def _job(
    name: str,
    *steps: Record,
    conclusion: str = "failure",
    runner: int = 7,
    number: int = 1,
) -> Record:
    return {
        "id": number,
        "name": name,
        "conclusion": conclusion,
        "runner_id": runner,
        "runner_name": f"runner {runner}" if runner else "",
        "steps": list(steps),
        "check_run_url": f"https://api.github.com/repos/o/r/check-runs/{number}",
    }


def _no_log() -> str:
    raise AssertionError("the log of a job whose code ran is never read")


# ---------------------------------------------------------------------------
# What counts as a failure of the infrastructure
# ---------------------------------------------------------------------------


def test_a_job_no_runner_acquired_failed_for_the_infrastructure() -> None:
    job = _job("Test wheel (windows-latest)", conclusion="cancelled", runner=0)
    assert classify(job, [UNASSIGNED], _no_log) == "no runner was assigned to it"


@pytest.mark.parametrize(
    "annotations", [[], ["Canceling since a higher priority waiting request exists"]]
)
def test_a_job_cancelled_before_it_ran_for_another_reason_did_not(
    annotations: list[str],
) -> None:
    job = _job("Test (library 1/10)", conclusion="cancelled", runner=0)
    assert classify(job, annotations, _no_log) is None


def test_a_job_with_a_runner_or_a_step_is_not_unassigned() -> None:
    assert classify(_job("Lint", conclusion="cancelled"), [UNASSIGNED], _no_log) is None
    started = _job("Lint", _step("Set up job"), conclusion="cancelled", runner=0)
    assert classify(started, [UNASSIGNED], _no_log) is None


@pytest.mark.parametrize(
    "message",
    [
        LOST,
        "The runner has received a shutdown signal. This can happen when the "
        "runner service is stopped, or a manually started runner is canceled.",
        "The hosted runner encountered an error while running your job.",
    ],
)
def test_a_job_whose_runner_went_away_failed_for_the_infrastructure(
    message: str,
) -> None:
    job = _job(
        "Test (library 6/10)",
        _step("Set up job"),
        _step("Run tests", "cancelled"),
        _step("Upload report", "skipped"),
    )
    reason = classify(job, [message], _no_log)
    assert reason is not None
    assert "during step 'Run tests'" in reason


@pytest.mark.parametrize(
    ("steps", "signal"),
    [
        ([_step("Set up job", "failure")], "Failed to download action"),
        ([_step("Set up job"), _step(CHECKOUT, "failure")], "Could not resolve host"),
        (
            [
                _step("Set up job"),
                _step(CHECKOUT),
                _step(
                    "Run astral-sh/setup-uv@1db35dd8eee11c5894872e0b383ae6c406cf738d",
                    "failure",
                ),
            ],
            "Connection reset by peer",
        ),
    ],
)
def test_a_setup_step_that_lost_the_network_failed_for_the_infrastructure(
    steps: list[Record], signal: str
) -> None:
    job = _job("Lint", *steps)
    reason = classify(
        job, ["Process completed with exit code 128."], lambda: f"x\n{signal}\n"
    )
    assert reason is not None
    assert signal in reason


@pytest.mark.parametrize(
    "steps",
    [
        # The repository's own composite action ran before the failure.
        [
            _step("Set up job"),
            _step(CHECKOUT),
            _step("Run ./.github/actions/setup-environment", "failure"),
        ],
        # A test failed after the setup.
        [_step("Set up job"), _step(CHECKOUT), _step("Run tests", "failure")],
        # A pinned action failed after a step of the repository ran.
        [
            _step("Set up job"),
            _step("Run python tools/x.py"),
            _step(CHECKOUT, "failure"),
        ],
    ],
)
def test_a_network_error_after_the_repository_s_code_ran_does_not_count(
    steps: list[Record],
) -> None:
    assert classify(_job("Lint", *steps), [], lambda: "Could not resolve host") is None


def test_a_setup_step_that_failed_without_a_network_error_does_not_count() -> None:
    job = _job("Lint", _step("Set up job"), _step(CHECKOUT, "failure"))
    assert classify(job, [], lambda: "error: pathspec 'x' did not match") is None


@pytest.mark.parametrize(
    "message",
    [
        "Process completed with exit code 1.",
        "The job has exceeded the maximum execution time of 2h0m0s",
        "The operation was canceled.",
    ],
)
def test_a_failed_test_or_a_timeout_never_counts(message: str) -> None:
    job = _job(
        "Test (library 1/10)", _step("Set up job"), _step("Run tests", "failure")
    )
    assert classify(job, [message], _no_log) is None


# ---------------------------------------------------------------------------
# Jobs that fail in consequence of another
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "jobs",
    [["lint"], {"lint": "a job"}, {"lint": {"needs": {"plan": True}}}],
)
def test_a_workflow_of_another_shape_is_refused(jobs: Json) -> None:
    with pytest.raises(ValueError, match="not a"):
        needs_graph({"jobs": jobs})


def test_the_needs_of_the_workflow_are_closed_over() -> None:
    graph = needs_graph(WORKFLOW)
    assert {"plan", "test", "probe", "timing"} <= graph["coverage"]
    assert "test" in graph["release-verification"]
    assert graph["lint"] == frozenset()


@pytest.mark.parametrize(
    ("name", "keys"),
    [
        ("Test (library 5/10)", {"test"}),
        ("Test (ArcWeight backend)", {"arcweight-backend"}),
        ("Test wheel (windows-latest)", {"test-wheel"}),
        ("Probe (probes of Turing and Gen 1/1)", {"probe"}),
        ("CI status", {"ci-status"}),
        ("Suite coverage", {"coverage"}),
        ("Nothing of the workflow", set()),
    ],
)
def test_a_job_of_a_run_is_traced_to_its_declaration(name: str, keys: set[str]) -> None:
    assert job_keys(WORKFLOW, name) == keys


def test_jobs_that_need_a_failed_job_fail_in_consequence() -> None:
    lost = _job("Test (library 6/10)")
    coverage, status = _job("Suite coverage"), _job("CI status")
    decided = decide([(lost, "lost"), (coverage, None), (status, None)], WORKFLOW)
    assert [kind for _, kind, _ in decided] == [
        "infrastructure",
        "consequence",
        "consequence",
    ]


def test_a_sibling_that_failed_fails_on_its_own_merits() -> None:
    decided = decide(
        [(_job("Test (library 6/10)"), "lost"), (_job("Test (library 1/10)"), None)],
        WORKFLOW,
    )
    assert [kind for _, kind, _ in decided] == ["infrastructure", "merits"]


def test_a_dependent_of_a_job_that_failed_on_its_merits_is_not_a_consequence() -> None:
    decided = decide([(_job("Lint"), None), (_job("CI status"), None)], WORKFLOW)
    assert [kind for _, kind, _ in decided] == ["merits", "merits"]


# ---------------------------------------------------------------------------
# One attempt, end to end, against a recorded API
# ---------------------------------------------------------------------------


class RecordedApi(Api):
    """Answers from fixed responses and records what is posted."""

    def __init__(
        self,
        responses: Mapping[str, Record | list[Record]],
        annotations: Mapping[str, list[str]],
        posted: bool = True,
    ) -> None:
        super().__init__("o/r")
        self.responses = dict(responses)
        self.annotations_of = dict(annotations)
        self.posted: list[str] = []
        self.accepts = posted

    def get(self, path: str) -> Json:
        value = self.responses[path]
        assert isinstance(value, dict)
        return value

    def pages(self, path: str, key: str) -> list[Record]:
        assert key == "jobs", key
        value = self.responses[path]
        assert isinstance(value, list)
        return [item for item in value if isinstance(item, dict)]

    def annotations(self, check: str) -> list[str]:
        return self.annotations_of.get(check, [])

    def text(self, path: str) -> str:
        assert path.startswith("contents/"), path
        return WORKFLOW_TEXT

    def post(self, path: str) -> bool:
        self.posted.append(path)
        return self.accepts


def _run(event: str = "pull_request", attempt: int = 1, **changes: Json) -> Record:
    return {
        "id": 5,
        "run_attempt": attempt,
        "status": "completed",
        "conclusion": "failure",
        "head_sha": SHA,
        "head_branch": "main",
        "path": ci_retry.WORKFLOW,
        "event": event,
        "pull_requests": [{"number": 9}],
        **changes,
    }


def _api(
    jobs: list[Record],
    annotations: Mapping[str, list[str]],
    run: Record | None = None,
    head: str = SHA,
    state: str = "open",
    posted: bool = True,
) -> RecordedApi:
    inspected = run if run is not None else _run()
    return RecordedApi(
        {
            "actions/runs/5": inspected,
            f"actions/runs/5/attempts/{inspected['run_attempt']}/jobs?per_page=100": jobs,
            "pulls/9": {"state": state, "head": {"sha": head}},
            "git/ref/heads/main": {"object": {"sha": head}},
        },
        annotations,
        posted,
    )


def _inspect(api: RecordedApi, event: str = "pull_request", attempt: int = 1):
    lines, rerun = inspect(api, 5, attempt, SHA, event)
    return "\n".join(lines), rerun


def _lost(number: int) -> Record:
    return _job(
        f"Test (library {number}/10)", _step("Run tests", "cancelled"), number=number
    )


def test_one_lost_runner_reruns_that_job_and_its_dependents() -> None:
    jobs = [_lost(6), _job("Suite coverage", number=20), _job("CI status", number=21)]
    api = _api(jobs, {"6": [LOST]})
    summary, rerun = _inspect(api)
    assert rerun is not None and rerun()
    assert api.posted == ["actions/jobs/6/rerun"]
    assert "Test (library 6/10)" in summary
    assert "a job it needs failed for the infrastructure" in summary


def test_several_lost_runners_rerun_the_failed_jobs_of_the_run() -> None:
    api = _api(
        [_lost(5), _lost(6), _job("CI status", number=21)], {"5": [LOST], "6": [LOST]}
    )
    _, rerun = _inspect(api)
    assert rerun is not None and rerun()
    assert api.posted == ["actions/runs/5/rerun-failed-jobs"]


def test_a_test_failure_beside_a_lost_runner_reruns_nothing() -> None:
    failed = _job("Test (library 1/10)", _step("Run tests", "failure"), number=1)
    api = _api(
        [failed, _lost(6)], {"6": [LOST], "1": ["Process completed with exit code 1."]}
    )
    summary, rerun = _inspect(api)
    assert rerun is None
    assert "on its own merits" in summary


@pytest.mark.parametrize(
    ("api", "event", "attempt", "reason"),
    [
        (
            _api([_lost(6)], {"6": [LOST]}, head="b" * 40),
            "pull_request",
            1,
            "No open pull request",
        ),
        (
            _api([_lost(6)], {"6": [LOST]}, state="closed"),
            "pull_request",
            1,
            "No open pull request",
        ),
        (
            _api([_lost(6)], {"6": [LOST]}, run=_run("push"), head="b" * 40),
            "push",
            1,
            "has advanced",
        ),
        (
            _api([_lost(6)], {"6": [LOST]}, run=_run(attempt=3)),
            "pull_request",
            3,
            "limit",
        ),
        (
            _api([_lost(6)], {"6": [LOST]}, run=_run(status="in_progress")),
            "pull_request",
            1,
            "no longer matches",
        ),
        (
            _api([_lost(6)], {"6": [LOST]}, run=_run(run_attempt=2)),
            "pull_request",
            1,
            "no longer matches",
        ),
        (
            _api(
                [_lost(6)], {"6": [LOST]}, run=_run(path=".github/workflows/docs.yml")
            ),
            "pull_request",
            1,
            "no longer matches",
        ),
        (
            _api([_lost(6)], {}),
            "pull_request",
            1,
            "No job failed for the infrastructure",
        ),
    ],
)
def test_an_attempt_that_does_not_qualify_reruns_nothing(
    api: RecordedApi, event: str, attempt: int, reason: str
) -> None:
    summary, rerun = _inspect(api, event, attempt)
    assert rerun is None
    assert reason in summary
    assert api.posted == []


def test_a_push_to_the_branch_head_qualifies() -> None:
    api = _api([_lost(6)], {"6": [LOST]}, run=_run("push"))
    _, rerun = _inspect(api, "push")
    assert rerun is not None


def _serving(api: RecordedApi) -> Callable[[str], RecordedApi]:
    """A stand-in for the ``Api`` class that serves one recorded API."""

    def construct(repository: str) -> RecordedApi:
        assert repository == api.repository
        return api

    return construct


def _environ(tmp_path: Path) -> dict[str, str]:
    return {
        "GITHUB_REPOSITORY": "o/r",
        "CI_RUN": "5",
        "CI_ATTEMPT": "1",
        "CI_SHA": SHA,
        "CI_EVENT": "pull_request",
        "GITHUB_STEP_SUMMARY": str(tmp_path / "summary.md"),
    }


@pytest.mark.parametrize(
    ("moved", "code", "line"),
    [
        (False, 1, "GitHub refused the re-run."),
        (True, 0, "The run moved on while the re-run was requested."),
    ],
)
def test_a_refused_rerun_fails_only_while_the_attempt_still_stands(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, moved: bool, code: int, line: str
) -> None:
    api = _api([_lost(6)], {"6": [LOST]}, posted=False)
    original: Callable[[str], Json] = api.get
    calls: list[str] = []

    def get(path: str) -> Json:
        calls.append(path)
        if moved and calls.count("actions/runs/5") > 1:
            return _run(run_attempt=2)
        return original(path)

    monkeypatch.setattr(api, "get", get)
    monkeypatch.setattr(ci_retry, "Api", _serving(api))
    assert ci_retry.main(_environ(tmp_path)) == code
    assert line in (tmp_path / "summary.md").read_text()


def test_the_summary_names_why_nothing_was_rerun(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    api = _api([_job("Lint", _step("Check lint rules", "failure"))], {})
    monkeypatch.setattr(ci_retry, "Api", _serving(api))
    assert ci_retry.main(_environ(tmp_path)) == 0
    text = (tmp_path / "summary.md").read_text()
    assert "| Lint | failure | it failed on its own merits |" in text
    assert "nothing re-run" in text


def _gh_failing(error: str) -> Callable[..., subprocess.CompletedProcess[str]]:
    """A stand-in for ``subprocess.run`` whose annotation call fails."""

    def run(command: list[str], **options: bool) -> subprocess.CompletedProcess[str]:
        assert command[:2] == ["gh", "api"]
        assert command[-1] == "repos/o/r/check-runs/1/annotations?per_page=100"
        assert options["check"]
        raise subprocess.CalledProcessError(1, command, stderr=f"gh: {error}")

    return run


def test_a_missing_check_run_has_no_annotations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ci_retry.subprocess, "run", _gh_failing("Not Found (HTTP 404)"))
    assert Api("o/r").annotations("1") == []


def test_another_api_error_is_not_taken_for_no_annotations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        ci_retry.subprocess, "run", _gh_failing("Server Error (HTTP 502)")
    )
    with pytest.raises(subprocess.CalledProcessError):
        Api("o/r").annotations("1")


def test_the_workflow_acts_only_on_runs_of_this_repository() -> None:
    path = ROOT / ".github/workflows/retry-infrastructure-failures.yml"
    workflow = yaml.safe_load(path.read_text(encoding="utf-8"))
    condition = workflow["jobs"]["retry"]["if"]
    assert "head_repository.full_name == github.repository" in condition
    assert "run_attempt < 3" in condition
    assert workflow["permissions"] == {}
    checkout = workflow["jobs"]["retry"]["steps"][0]
    assert checkout["with"]["ref"] == "${{ github.event.repository.default_branch }}"
