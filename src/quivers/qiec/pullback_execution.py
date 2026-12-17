"""Select and execute a checked nominal reverse carrier's returned value."""

from __future__ import annotations

from dataclasses import dataclass, field
from quivers.qiec.digests import digest_bytes
from typing import Literal

from quivers.qiec.checking import KernelError
from quivers.qiec.discharge import discharge_module
from quivers.qiec.effect_law_schema import _module_digest
from quivers.qiec.program_runtime import computation_runtime
from quivers.qiec.execution import ExecutionResult, run_named
from quivers.qiec.identifiers import (
    ComputationId,
    ConstructorId,
    EffectInstanceId,
    HandlerId,
)
from quivers.qiec.module import QiecModule
from quivers.qiec.reverse_diff import (
    compile_multishot_reverse_diff,
    compile_reverse_diff,
)


@dataclass(frozen=True, slots=True)
class PullbackRequest:
    """The source identities and observation of an explicit reverse selection.

    Parameters
    ----------
    computation : ComputationId
        The selected named source computation.
    instance : EffectInstanceId
        Its nominal reverse effect instance.
    handler : HandlerId
        The installed grade-one reverse handler signature.
    constructor : ConstructorId
        The nominal reverse number constructor.
    mode : {"linear", "binary-fork"}
        The straight-line reverse recognizer or its bounded binary fork variant.
    observation : {"returned-value", "addressed-trace"}
        Only the immutable returned primal and cotangents admit this route.
    """

    computation: ComputationId
    instance: EffectInstanceId
    handler: HandlerId
    constructor: ConstructorId
    mode: Literal["linear", "binary-fork"]
    observation: Literal["returned-value", "addressed-trace"] = "returned-value"


@dataclass(frozen=True, slots=True)
class PullbackTargetArtifact:
    """An emitted returned-value definition bound to the checked graph.

    Parameters
    ----------
    request
        The independently specified original source request.
    target
        The backend that emitted the selected definition.
    source_digest
        The canonical digest of the original checked module.
    executable_digest
        The canonical digest of the selected pure graph.
    code
        The emitted target bytes.
    """

    request: PullbackRequest
    target: str
    source_digest: str
    executable_digest: str
    code: bytes = field(repr=False)

    @property
    def artifact_digest(self) -> str:
        """Return the SHA-256 digest of the emitted bytes.

        Returns
        -------
        str
            The hexadecimal digest of the artifact.
        """
        return digest_bytes(self.code)


@dataclass(frozen=True, slots=True)
class PullbackExecution:
    """The checked immutable graph of a nominal reverse computation.

    It returns the primal followed by cotangents in source vertex order. Source requests remain observable through the reference execution of the original computation.

    Parameters
    ----------
    request
        The nominal source entry and selected observation.
    source_digest
        The canonical digest of the original checked module.
    executable
        The checked executable that returns the primal and cotangents.
    """

    request: PullbackRequest
    source_digest: str
    executable: QiecModule

    @property
    def stage(self) -> Literal["immutable-pullback"]:
        """Name the selected execution graph.

        Returns
        -------
        Literal["immutable-pullback"]
            The checked stage for immutable cotangent values.
        """
        return "immutable-pullback"

    def run(
        self, arguments: tuple[object, ...], *, fuel: int = 65_536
    ) -> ExecutionResult:
        """Execute the returned-value graph on the reference machine.

        Parameters
        ----------
        arguments
            The original ordered source arguments.
        fuel
            The evaluator step limit.

        Returns
        -------
        ExecutionResult
            The returned primal and cotangents with the selected graph's trace.
        """
        (owner,) = self.executable.computations
        return run_named(
            self.executable,
            owner.name,
            arguments,
            runtime=computation_runtime(self.executable, owner.name),
            fuel=fuel,
        )

    def emit_target(self, target: str) -> PullbackTargetArtifact:
        """Emit the selected definition through the ordinary target renderer.

        Parameters
        ----------
        target
            A target that can represent the selected immutable graph.

        Returns
        -------
        PullbackTargetArtifact
            The emitted bytes with their source and executable identities.

        Raises
        ------
        UnsupportedConstruct
            If the selected definition cannot be emitted for the target.
        """
        from panproto import PanprotoError

        from quivers.qiec.effect_plan import _emitted_helper_stages
        from quivers.qiec.effect_stage_schema import _HELPER_MANIFEST_TARGETS
        from quivers.transpile._api import UnsupportedConstruct
        from quivers.transpile._entry import _emit_target, available_targets
        from quivers.transpile.ir import IRProgram
        from quivers.transpile.qiec_ir import lower_qiec_ir, project_for_target

        targets = available_targets()
        if target not in targets:
            raise UnsupportedConstruct(
                target, [f"target:unknown:{target}:{','.join(targets)}"]
            )
        (owner,) = self.executable.computations
        discharged = discharge_module(self.executable)
        ir = project_for_target(self.executable, discharged, target)
        program = IRProgram(
            name=ir.module,
            inputs=(),
            body=(),
            module=ir,
            checked_qiec=lower_qiec_ir(self.executable).to_data(),
        )
        if target not in _HELPER_MANIFEST_TARGETS or tuple(
            row.computation
            for row in _emitted_helper_stages(
                program, target, self.executable, discharged
            )
        ) != (self.request.computation,):
            raise UnsupportedConstruct(
                f"qvr-{target}",
                [f"qiec:target-stage:pullback-entry-not-defined:{owner.name}"],
            )
        try:
            code = _emit_target(program, target)
        except PanprotoError as error:
            raise UnsupportedConstruct(
                f"qvr-{target}", [f"qiec:target-emission:{type(error).__name__}"]
            ) from error
        return PullbackTargetArtifact(
            self.request,
            target,
            self.source_digest,
            _module_digest(self.executable),
            code,
        )


def _select_pullback(module: QiecModule, request: PullbackRequest) -> PullbackExecution:
    """Run the existing proof for the requested standalone reverse shape.

    Parameters
    ----------
    module
        The original checked source module.
    request
        The caller's nominal source identities, mode, and observation.

    Returns
    -------
    PullbackExecution
        The checked immutable graph of the selected computation.

    Raises
    ------
    KernelError
        If the source or observation is outside the checked fragment.
    ValueError
        If the request names an unknown mode.
    """
    if request.observation != "returned-value":
        raise KernelError(
            "the immutable pullback graph supports the returned-value observation",
            "qiec-pullback-observation",
        )
    if (
        module.entries
        or module.gap
        or len(module.computations) != 1
        or module.computations[0].id != request.computation
    ):
        raise KernelError(
            "pullback execution requires its one named standalone source computation",
            "qiec-pullback-source",
        )
    if request.mode == "linear":
        build = compile_reverse_diff
    elif request.mode == "binary-fork":
        build = compile_multishot_reverse_diff
    else:
        raise ValueError(f"unknown pullback mode {request.mode!r}")
    executable = build(module, request.instance, request.handler, request.constructor)
    return PullbackExecution(request, _module_digest(module), executable)


__all__ = ["PullbackExecution", "PullbackRequest", "PullbackTargetArtifact"]
