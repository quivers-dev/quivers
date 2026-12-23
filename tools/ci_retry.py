"""Re-run the jobs of a CI attempt that failed for the infrastructure alone.

::

    ci_retry.py     inspect the finished attempt that the environment names,
                    re-run its failed jobs when every failure is of the
                    infrastructure, and write what it decided to the summary

The environment names the attempt: ``GITHUB_REPOSITORY``, ``CI_RUN``,
``CI_ATTEMPT``, ``CI_SHA`` and ``CI_EVENT``. ``GH_TOKEN`` authorizes the
``gh`` client the script calls the API through.

A job failed for the infrastructure when one of these holds, and for no
other reason:

* *unassigned*: no runner took it and it ran no step, and its check run
  carries GitHub's annotation that no hosted runner acquired it;
* *runner lost*: its check run carries one of GitHub's annotations for a
  runner that shut down, lost its connection, or failed under the job;
* *setup network*: the step that failed is ``Set up job`` or a pinned action
  of another repository, every step before it is one of those too, so none
  of this repository's code ran, and its log reports a network error.

A job that failed or was cancelled for any other reason failed on its own
merits. A job that failed after a job it needs, directly or through others,
failed for the infrastructure fails in consequence and is re-run with it.
The attempt is re-run only when at least one job failed for the
infrastructure and every other failed job did so in consequence: a re-run
never stands in for a failure of a test or a check.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path

import yaml

WORKFLOW = ".github/workflows/ci.yml"
"""The workflow whose attempts are inspected."""

ATTEMPTS = 3
"""An attempt with this number or a higher one is never re-run."""

FAILED = frozenset({"failure", "cancelled", "timed_out"})
"""The conclusions of a job that did not pass and was not left out."""

UNASSIGNED = ("The job was not acquired by Runner",)
"""How an annotation begins when no hosted runner acquired the job."""

RUNNER_LOST = (
    "The runner has received a shutdown signal",
    "lost communication with the server",
    "The hosted runner encountered an error",
)
"""What an annotation contains when the runner went away under the job."""

NETWORK = (
    "Could not resolve host",
    "Temporary failure in name resolution",
    "Connection timed out",
    "Connection reset by peer",
    "ECONNRESET",
    "ETIMEDOUT",
    "EAI_AGAIN",
    "The remote end hung up unexpectedly",
    "fatal: unable to access",
    "RPC failed",
    "Failed to download action",
    "Response status code does not indicate success: 5",
    "502 Bad Gateway",
    "503 Service Unavailable",
    "504 Gateway Time",
)
"""What a log line contains when a setup step lost the network."""

FOREIGN_ACTION = re.compile(r"Run [\w.-]+/[\w./-]+@[\w.-]+")
"""The name of a step that runs a pinned action of another repository."""

type Json = str | int | float | bool | None | list[Json] | dict[str, Json]
"""A value the API returns."""

type Record = dict[str, Json]
"""An object the API returns."""


class Api:
    """The GitHub API, through the ``gh`` client.

    Parameters
    ----------
    repository : str
        The repository, as ``owner/name``.
    """

    def __init__(self, repository: str) -> None:
        self.repository = repository

    def _call(self, path: str, *options: str) -> str:
        """Call one endpoint of the repository.

        Parameters
        ----------
        path : str
            The endpoint, relative to the repository.
        *options : str
            Further options of ``gh api``.

        Returns
        -------
        str
            The response body.

        Raises
        ------
        subprocess.CalledProcessError
            If the call fails.
        """
        return subprocess.run(
            ["gh", "api", *options, f"repos/{self.repository}/{path}"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout

    def get(self, path: str) -> Json:
        """Read one object.

        Parameters
        ----------
        path : str
            The endpoint, relative to the repository.

        Returns
        -------
        Json
            The parsed response.
        """
        return json.loads(self._call(path))

    def pages(self, path: str, key: str) -> list[Record]:
        """Read every page of a listing.

        Parameters
        ----------
        path : str
            The endpoint, relative to the repository.
        key : str
            The key of the list in each page, empty for a page that is
            the list itself.

        Returns
        -------
        list[Record]
            The items of every page, in order.
        """
        text = self._call(path, "--paginate", "--jq", f".{key}[]")
        return [json.loads(line) for line in text.splitlines() if line.strip()]

    def annotations(self, check: str) -> list[str]:
        """The messages of the failure annotations of a check run.

        Parameters
        ----------
        check : str
            The check run's number.

        Returns
        -------
        list[str]
            The messages, none for a job that GitHub cancelled before it
            created the job's check run.

        Raises
        ------
        subprocess.CalledProcessError
            If the call fails for another reason.
        """
        try:
            items = self.pages(f"check-runs/{check}/annotations?per_page=100", "")
        except subprocess.CalledProcessError as error:
            if "HTTP 404" in (error.stderr or ""):
                return []
            raise
        return [
            str(item.get("message", ""))
            for item in items
            if item.get("annotation_level") == "failure"
        ]

    def text(self, path: str) -> str:
        """Read a response that is not JSON.

        Parameters
        ----------
        path : str
            The endpoint, relative to the repository.

        Returns
        -------
        str
            The body.
        """
        return self._call(path, "-H", "Accept: application/vnd.github.raw")

    def post(self, path: str) -> bool:
        """Send a request without a body.

        Parameters
        ----------
        path : str
            The endpoint, relative to the repository.

        Returns
        -------
        bool
            Whether the request succeeded.
        """
        try:
            self._call(path, "--method", "POST")
        except subprocess.CalledProcessError:
            return False
        return True


def finished_attempt(run: Mapping[str, Json], attempt: int, sha: str) -> bool:
    """Whether a run is still the finished, unsuccessful attempt inspected.

    Parameters
    ----------
    run : Mapping[str, Json]
        The run, as the API returns it now.
    attempt : int
        The attempt the event announced.
    sha : str
        The commit the event announced.

    Returns
    -------
    bool
        Whether the run's latest attempt is that attempt of the CI workflow
        on that commit, has completed, and failed or was cancelled. A run
        that another attempt has started since no longer is.
    """
    return (
        run.get("run_attempt") == attempt
        and run.get("status") == "completed"
        and run.get("conclusion") in {"failure", "cancelled"}
        and run.get("head_sha") == sha
        and run.get("path") == WORKFLOW
    )


def classify(
    job: Mapping[str, Json], annotations: Sequence[str], log: Callable[[], str]
) -> str | None:
    """Why a job that did not pass failed, when the infrastructure failed it.

    Parameters
    ----------
    job : Mapping[str, Json]
        The job, as the jobs API returns it.
    annotations : Sequence[str]
        The messages of the failure annotations of its check run.
    log : Callable[[], str]
        Reads the job's log; called only for a job whose code never ran.

    Returns
    -------
    str | None
        The reason the infrastructure failed the job, or ``None`` when it
        failed on its own merits.
    """
    steps = job.get("steps") or []
    assert isinstance(steps, list)
    if (
        not job.get("runner_id")
        and not job.get("runner_name")
        and not steps
        and any(message.startswith(UNASSIGNED) for message in annotations)
    ):
        return "no runner was assigned to it"
    for message in annotations:
        for signal in RUNNER_LOST:
            if signal in message:
                return f"its runner went away{_during(steps)}: {signal}"
    failed = [
        index
        for index, step in enumerate(steps)
        if isinstance(step, dict) and step.get("conclusion") == "failure"
    ]
    if not failed:
        return None
    reached = [step for step in steps[: failed[0] + 1] if isinstance(step, dict)]
    if not all(_outside_code(str(step.get("name", ""))) for step in reached):
        return None
    text = log()
    for signal in NETWORK:
        if signal in text:
            name = reached[-1].get("name")
            return f"step {name!r} lost the network before any code of the repository ran: {signal}"
    return None


def _during(steps: Sequence[Json]) -> str:
    """Where a job was when its runner went away.

    Parameters
    ----------
    steps : Sequence[Json]
        The job's steps.

    Returns
    -------
    str
        `` during step NAME`` for the first step that neither passed nor was
        left out, or nothing when there is none.
    """
    for step in steps:
        if isinstance(step, dict) and step.get("conclusion") not in {
            "success",
            "skipped",
        }:
            return f" during step {step.get('name')!r}"
    return ""


def _outside_code(name: str) -> bool:
    """Whether a step runs none of the repository's code.

    Parameters
    ----------
    name : str
        The step's name.

    Returns
    -------
    bool
        Whether it is the runner's own setup or a pinned action of another
        repository.
    """
    return name == "Set up job" or FOREIGN_ACTION.fullmatch(name) is not None


def needs_graph(workflow: Mapping[str, Json]) -> dict[str, frozenset[str]]:
    """The jobs each job of a workflow needs, directly or through others.

    Parameters
    ----------
    workflow : Mapping[str, Json]
        The parsed workflow.

    Returns
    -------
    dict[str, frozenset[str]]
        For each job's key, the keys of every job it waits for.

    Raises
    ------
    ValueError
        If the workflow's jobs, or the needs of one, are not of the shape a
        workflow declares them in.
    """
    jobs = workflow.get("jobs") or {}
    if not isinstance(jobs, dict):
        raise ValueError("the workflow's jobs are not a mapping")
    direct: dict[str, set[str]] = {}
    for key, job in jobs.items():
        if not isinstance(job, dict):
            raise ValueError(f"job {key!r} is not a mapping")
        needs = job.get("needs", [])
        if isinstance(needs, str):
            direct[key] = {needs}
        elif isinstance(needs, list) and all(isinstance(n, str) for n in needs):
            direct[key] = {str(needed) for needed in needs}
        else:
            raise ValueError(
                f"the needs of job {key!r} are not a name or a list of names"
            )
    closed: dict[str, frozenset[str]] = {}

    def close(key: str, seen: frozenset[str]) -> frozenset[str]:
        if key in closed:
            return closed[key]
        found = set(direct.get(key, ()))
        for needed in direct.get(key, ()):
            if needed not in seen:
                found |= close(needed, seen | {key})
        closed[key] = frozenset(found)
        return closed[key]

    for key in direct:
        close(key, frozenset())
    return closed


def job_keys(workflow: Mapping[str, Json], name: str) -> frozenset[str]:
    """The keys of the workflow's jobs a job of a run can be an instance of.

    Parameters
    ----------
    workflow : Mapping[str, Json]
        The parsed workflow.
    name : str
        The name the run gave the job.

    Returns
    -------
    frozenset[str]
        The job whose fixed name is the name, when there is one; otherwise
        each job whose name, with every expression standing for any text,
        fits it.
    """
    jobs = workflow.get("jobs") or {}
    assert isinstance(jobs, dict)
    fixed: set[str] = set()
    patterned: set[str] = set()
    for key, job in jobs.items():
        declared = job.get("name") if isinstance(job, dict) else None
        if not isinstance(declared, str):
            matrix = isinstance(job, dict) and "strategy" in job
            pattern = re.escape(key) + (r"( \(.*\))?" if matrix else "")
            if re.fullmatch(pattern, name):
                (patterned if matrix else fixed).add(key)
            continue
        if "${{" not in declared:
            if declared == name:
                fixed.add(key)
            continue
        pieces = re.split(r"\$\{\{.*?\}\}", declared)
        if re.fullmatch(".*".join(map(re.escape, pieces)), name, re.DOTALL):
            patterned.add(key)
    return frozenset(fixed or patterned)


def decide(
    failures: Iterable[tuple[Mapping[str, Json], str | None]],
    workflow: Mapping[str, Json],
) -> list[tuple[Mapping[str, Json], str, str]]:
    """How each failed job of an attempt failed.

    Parameters
    ----------
    failures : Iterable[tuple[Mapping[str, Json], str | None]]
        Each job that did not pass, with the reason the infrastructure
        failed it or ``None``.
    workflow : Mapping[str, Json]
        The parsed workflow of the run.

    Returns
    -------
    list[tuple[Mapping[str, Json], str, str]]
        Each job with its kind, ``infrastructure``, ``consequence`` (it needs
        a job the infrastructure failed) or ``merits``, and the reason.
    """
    listed = list(failures)
    graph = needs_graph(workflow)
    broken = {
        key
        for job, reason in listed
        if reason is not None
        for key in job_keys(workflow, str(job.get("name", "")))
    }
    decided: list[tuple[Mapping[str, Json], str, str]] = []
    for job, reason in listed:
        if reason is not None:
            decided.append((job, "infrastructure", reason))
            continue
        keys = job_keys(workflow, str(job.get("name", "")))
        if keys and all(graph.get(key, frozenset()) & broken for key in keys):
            decided.append(
                (job, "consequence", "a job it needs failed for the infrastructure")
            )
        else:
            decided.append((job, "merits", "it failed on its own merits"))
    return decided


def current(api: Api, run: Mapping[str, Json], event: str, sha: str) -> str | None:
    """Why a re-run of the attempt would test what is no longer proposed.

    Parameters
    ----------
    api : Api
        The API.
    run : Mapping[str, Json]
        The run.
    event : str
        The event that started it.
    sha : str
        Its commit.

    Returns
    -------
    str | None
        ``None`` when the branch pushed still points at the commit, or the
        pull request is open with the commit as its head; otherwise what
        moved on.
    """
    if event == "push":
        branch = run.get("head_branch")
        ref = api.get(f"git/ref/heads/{branch}")
        target = ref.get("object", {}) if isinstance(ref, dict) else {}
        head = target.get("sha") if isinstance(target, dict) else None
        return None if head == sha else f"{branch} has advanced past {sha}"
    requests = run.get("pull_requests") or []
    assert isinstance(requests, list)
    for request in requests:
        if not isinstance(request, dict):
            continue
        pull = api.get(f"pulls/{request.get('number')}")
        if not isinstance(pull, dict):
            continue
        head = pull.get("head")
        if (
            pull.get("state") == "open"
            and isinstance(head, dict)
            and head.get("sha") == sha
        ):
            return None
    return f"no open pull request of this repository has {sha} as its head"


def inspect(
    api: Api, run_id: int, attempt: int, sha: str, event: str
) -> tuple[list[str], Callable[[], bool] | None]:
    """Decide whether to re-run one attempt.

    Parameters
    ----------
    api : Api
        The API.
    run_id : int
        The run.
    attempt : int
        Its attempt.
    sha : str
        Its commit.
    event : str
        The event that started it.

    Returns
    -------
    tuple[list[str], Callable[[], bool] | None]
        The lines of the summary, and the request that re-runs the attempt's
        failed jobs, or ``None`` when nothing is re-run.
    """
    run = api.get(f"actions/runs/{run_id}")
    assert isinstance(run, dict)
    lines = [f"Attempt {attempt} of run {run_id} on `{sha}` ({event})."]
    if not finished_attempt(run, attempt, sha):
        return [
            *lines,
            "",
            "The run no longer matches this finished attempt: nothing re-run.",
        ], None
    if attempt >= ATTEMPTS:
        return [
            *lines,
            "",
            f"Attempt {attempt} reached the limit of {ATTEMPTS} attempts: nothing re-run.",
        ], None
    moved = current(api, run, event, sha)
    if moved is not None:
        return [*lines, "", f"{moved[0].upper()}{moved[1:]}: nothing re-run."], None
    jobs = api.pages(
        f"actions/runs/{run_id}/attempts/{attempt}/jobs?per_page=100", "jobs"
    )
    failures: list[tuple[Mapping[str, Json], str | None]] = []
    for job in jobs:
        if job.get("conclusion") not in FAILED:
            continue
        check = str(job.get("check_run_url", "")).rsplit("/", 1)[-1]
        annotations = api.annotations(check)
        failures.append(
            (
                job,
                classify(
                    job,
                    annotations,
                    lambda job=job: api.text(f"actions/jobs/{job['id']}/logs"),
                ),
            )
        )
    workflow = yaml.safe_load(api.text(f"contents/{WORKFLOW}?ref={sha}"))
    decided = decide(failures, workflow)
    lines += ["", "| Job | Conclusion | Why |", "| --- | --- | --- |"]
    lines += [
        f"| {job.get('name')} | {job.get('conclusion')} | {reason} |"
        for job, _, reason in decided
    ]
    lines.append("")
    infrastructure = [job for job, kind, _ in decided if kind == "infrastructure"]
    merits = [job for job, kind, _ in decided if kind == "merits"]
    if not failures:
        return [*lines, "No job failed: nothing re-run."], None
    if not infrastructure:
        return [*lines, "No job failed for the infrastructure: nothing re-run."], None
    if merits:
        return [
            *lines,
            "A job failed on its own merits, and a re-run never stands in for "
            "one: nothing re-run.",
        ], None
    if len(infrastructure) == 1:
        (job,) = infrastructure
        lines.append(f"Re-running {job.get('name')} and the jobs that need it.")
        return lines, lambda: api.post(f"actions/jobs/{job['id']}/rerun")
    lines.append(
        f"Re-running the {len(infrastructure)} jobs the infrastructure failed, and the jobs that need them."
    )
    return lines, lambda: api.post(f"actions/runs/{run_id}/rerun-failed-jobs")


def main(environ: Mapping[str, str]) -> int:
    """Inspect the attempt the environment names, and re-run it if it qualifies.

    Parameters
    ----------
    environ : Mapping[str, str]
        The environment.

    Returns
    -------
    int
        The exit code: one when a re-run was refused while the attempt
        still stood as inspected.
    """
    api = Api(environ["GITHUB_REPOSITORY"])
    run_id, attempt = int(environ["CI_RUN"]), int(environ["CI_ATTEMPT"])
    sha, event = environ["CI_SHA"], environ["CI_EVENT"]
    lines, rerun = inspect(api, run_id, attempt, sha, event)
    code = 0
    if rerun is not None and not rerun():
        run = api.get(f"actions/runs/{run_id}")
        if isinstance(run, dict) and finished_attempt(run, attempt, sha):
            lines.append("GitHub refused the re-run.")
            code = 1
        else:
            lines.append("The run moved on while the re-run was requested.")
    text = "\n".join(lines) + "\n"
    print(text, end="")
    summary = environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with Path(summary).open("a", encoding="utf-8") as stream:
            stream.write(text)
    return code


if __name__ == "__main__":
    sys.exit(main(os.environ))
