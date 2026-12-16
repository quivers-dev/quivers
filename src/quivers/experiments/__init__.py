"""Experiments: hashable runs that bind a program to its data and configuration.

An ``experiment`` declaration names a program, its data files with pinned
content hashes, the values it holds fixed, its inference configuration, its
seed, and its sweeps. `plan_experiment` resolves it into a closed plan whose
points each have a hash; `run_experiment` runs the points and stores each
record under its hash; `prov_document` and `write_crate` export a record's
provenance as W3C PROV and as a Workflow Run RO-Crate; `check_experiment`
compares a run against stored reference results within pinned tolerances.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from quivers._lazy import lazy_package

if TYPE_CHECKING:
    from quivers._document_evidence import RunRef
    from quivers.experiments.check import (
        REFERENCE_FORMAT,
        CheckReport,
        Comparison,
        PointCheck,
        Statistic,
        check_experiment,
        reference_data,
        write_reference,
    )
    from quivers.experiments.data import (
        PIN_ALGORITHM,
        DataReader,
        check_pin,
        decode_data,
        file_digest,
        read_pinned,
        register_reader,
        render_pin,
    )
    from quivers.experiments.errors import ExperimentError, ExperimentErrorCode
    from quivers.layers import (
        LayersSnapshot,
        LayersSnapshotError,
        TokenAlignment,
        TokenAxis,
        TokenCoordinate,
        TokenizationView,
        TokenSpace,
        UnresolvedLayersReference,
    )
    from quivers.experiments.layers_export import write_derived_layers
    from quivers.experiments.methods import (
        ExperimentMethod,
        FitBuilder,
        MethodKind,
        MethodOption,
        OptionValue,
        RunBuilder,
        RunSettings,
        experiment_method,
        experiment_methods,
        register_method,
    )
    from quivers.experiments.plan import (
        EXPERIMENT_FORMAT,
        DirectExperimentModules,
        ExperimentModules,
        WRAPPER_MEMBER,
        ExperimentPlan,
        ExperimentPoint,
        ExperimentRef,
        PlannedData,
        PlannedReport,
        PlannedUpstream,
        PointValue,
        SourceFile,
        declared_experiments,
        experiment_hash,
        lock_experiment,
        plan_experiment,
        point_hash,
        read_files,
        selected_site,
        read_planned_bytes,
        swhid,
        upstream_experiment,
        using_experiment_modules,
    )
    from quivers.experiments.provenance import (
        COMPUTATIONAL_WORKFLOW_PROFILE,
        CRATE_PROFILES,
        FORMAL_PARAMETER_PROFILE,
        PROV_NAMESPACE,
        RO_CRATE_CONTEXT,
        RUN_NAMESPACE,
        outputs_digest,
        prov_document,
        write_crate,
    )
    from quivers.experiments.records import read_run
    from quivers.experiments.runner import (
        RECORD_FORMAT,
        RECORD_NAMESPACE,
        PointRun,
        read_data,
        record_key,
        run_experiment,
        stored_records,
    )
    from quivers.experiments._nulls import PlannedNull
    from quivers.experiments.comparison import (
        EvidenceComparison,
        RandomEffects,
        compare_evidence,
        exceedance_probabilities,
    )
    from quivers.experiments.evidence import (
        EvidenceBuilder,
        EvidenceError,
        EvidenceEstimate,
        EvidenceEstimator,
        EvidenceValue,
        evidence_estimator,
        evidence_estimators,
        register_evidence,
        require_normalized,
    )
    from quivers.experiments.plan import PlannedEvidence
    from quivers.experiments.resampling import run_null

__all__ = [
    "RunRef",
    "read_run",
    "COMPUTATIONAL_WORKFLOW_PROFILE",
    "CRATE_PROFILES",
    "CheckReport",
    "Comparison",
    "FORMAL_PARAMETER_PROFILE",
    "PROV_NAMESPACE",
    "PointCheck",
    "REFERENCE_FORMAT",
    "RO_CRATE_CONTEXT",
    "RUN_NAMESPACE",
    "Statistic",
    "check_experiment",
    "outputs_digest",
    "prov_document",
    "reference_data",
    "write_crate",
    "write_derived_layers",
    "write_reference",
    "DataReader",
    "EXPERIMENT_FORMAT",
    "ExperimentError",
    "ExperimentErrorCode",
    "ExperimentMethod",
    "DirectExperimentModules",
    "ExperimentModules",
    "ExperimentPlan",
    "ExperimentPoint",
    "LayersSnapshot",
    "LayersSnapshotError",
    "TokenAlignment",
    "TokenAxis",
    "TokenCoordinate",
    "TokenSpace",
    "TokenizationView",
    "UnresolvedLayersReference",
    "FitBuilder",
    "MethodKind",
    "MethodOption",
    "OptionValue",
    "PIN_ALGORITHM",
    "PlannedData",
    "PlannedReport",
    "PlannedUpstream",
    "ExperimentRef",
    "upstream_experiment",
    "PointRun",
    "PointValue",
    "RECORD_FORMAT",
    "RECORD_NAMESPACE",
    "RunBuilder",
    "RunSettings",
    "SourceFile",
    "WRAPPER_MEMBER",
    "check_pin",
    "decode_data",
    "declared_experiments",
    "experiment_hash",
    "experiment_method",
    "experiment_methods",
    "file_digest",
    "lock_experiment",
    "plan_experiment",
    "read_files",
    "selected_site",
    "point_hash",
    "read_planned_bytes",
    "read_data",
    "read_pinned",
    "record_key",
    "register_method",
    "register_reader",
    "render_pin",
    "run_experiment",
    "stored_records",
    "swhid",
    "using_experiment_modules",
]

__all__ += [
    "EvidenceBuilder",
    "EvidenceComparison",
    "EvidenceError",
    "EvidenceEstimate",
    "EvidenceEstimator",
    "EvidenceValue",
    "PlannedEvidence",
    "PlannedNull",
    "RandomEffects",
    "compare_evidence",
    "evidence_estimator",
    "evidence_estimators",
    "exceedance_probabilities",
    "register_evidence",
    "require_normalized",
    "run_null",
]


__getattr__, __dir__ = lazy_package(__name__)
