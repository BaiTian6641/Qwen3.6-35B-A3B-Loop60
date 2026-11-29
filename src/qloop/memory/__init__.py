"""Phase-2A/2B/3 `LSA-NL` Split-Horizon Continuum Memory primitives (`KVMemBlob`, `DLMG`, `ESM`, `MoE-Engram`)."""
from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

from .engram import (
    BF16_DTYPE_BYTES,
    NVFP4_EFFECTIVE_BYTES_PER_PARAM,
    AnchoredMoEEngramBank,
    EngramConfig,
    EngramConvState,
    EngramForwardAux,
    EngramRouteOutput,
    EngramSMFTracker,
    Tier1NgramTable,
    ZipfianTieredMoEEngram,
    build_cluster_scope_prototypes,
    calibrate_scope_threshold,
    compute_causal_ngram_hashes,
    signed_sqrt,
)
from .esm import (
    DEFAULT_CORE_LOOP_SPEC,
    EpisodicSideMemoryBank,
    ESMConfig,
    ESMLedgerEntry,
    NullSpaceESMAnchor,
    dgks_orthonormalize_rows,
    project_orthogonal_dgks,
)
from .guard_outer import (
    FailureLedgerRuleProposer,
    GuardEngramGraduationResult,
    GuardGraduationResult,
    GuardOuterConfig,
    GuardProposalResult,
    LSANLGuardOuterLoop,
    ReflectiveRuleProposal,
    SoftHurtGateConfig,
    SoftHurtOutcome,
    evaluate_soft_hurt,
)
from .kv_blob import (
    HEADER_METADATA_TAIL_BYTES,
    DynamicLatentMemoryGraph,
    KVBlobConfig,
    KVBlobHeader,
    KVMemBlob,
    SplitHorizonKVBlobStore,
    gdn2_state_bytes,
    mount_kv_blob,
    pack_kv_blob,
    quantize_dequantize_gdn2_state,
    strip_sinks_and_unrotate_k,
    theoretical_h64_int4_bytes,
    theoretical_header_wire_bytes,
)

if TYPE_CHECKING:
    from .engram_pipeline import (
        ContinualSessionReport,
        ContinualTaskReport,
        ContinualTaskSpec,
        EngramGuardPipeline,
        EngramGuardPipelineConfig,
        GuardedGraduationStepResult,
        collect_anchor_hiddens,
    )

_ENGRAM_PIPELINE_EXPORTS: frozenset[str] = frozenset(
    {
        "ContinualSessionReport",
        "ContinualTaskReport",
        "ContinualTaskSpec",
        "EngramGuardPipeline",
        "EngramGuardPipelineConfig",
        "GuardedGraduationStepResult",
        "collect_anchor_hiddens",
    }
)


def __getattr__(name: str) -> Any:
    if name in _ENGRAM_PIPELINE_EXPORTS:
        mod = import_module(".engram_pipeline", __name__)
        val = getattr(mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "BF16_DTYPE_BYTES",
    "DEFAULT_CORE_LOOP_SPEC",
    "HEADER_METADATA_TAIL_BYTES",
    "NVFP4_EFFECTIVE_BYTES_PER_PARAM",
    "AnchoredMoEEngramBank",
    "ContinualSessionReport",
    "ContinualTaskReport",
    "ContinualTaskSpec",
    "DynamicLatentMemoryGraph",
    "ESMConfig",
    "ESMLedgerEntry",
    "EngramConfig",
    "EngramConvState",
    "EngramForwardAux",
    "EngramGuardPipeline",
    "EngramGuardPipelineConfig",
    "EngramRouteOutput",
    "EngramSMFTracker",
    "EpisodicSideMemoryBank",
    "FailureLedgerRuleProposer",
    "GuardEngramGraduationResult",
    "GuardGraduationResult",
    "GuardOuterConfig",
    "GuardProposalResult",
    "GuardedGraduationStepResult",
    "KVBlobConfig",
    "KVBlobHeader",
    "KVMemBlob",
    "LSANLGuardOuterLoop",
    "NullSpaceESMAnchor",
    "ReflectiveRuleProposal",
    "SoftHurtGateConfig",
    "SoftHurtOutcome",
    "SplitHorizonKVBlobStore",
    "Tier1NgramTable",
    "ZipfianTieredMoEEngram",
    "build_cluster_scope_prototypes",
    "calibrate_scope_threshold",
    "collect_anchor_hiddens",
    "compute_causal_ngram_hashes",
    "dgks_orthonormalize_rows",
    "evaluate_soft_hurt",
    "gdn2_state_bytes",
    "mount_kv_blob",
    "pack_kv_blob",
    "project_orthogonal_dgks",
    "quantize_dequantize_gdn2_state",
    "signed_sqrt",
    "strip_sinks_and_unrotate_k",
    "theoretical_h64_int4_bytes",
    "theoretical_header_wire_bytes",
]
