"""KVLink Split-Plane ECS World Kernel."""
from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # what an editor reads; at run time `__getattr__` gets each part when it is first used
    from .ecs import Edge, Entity, Fold, TableKind, WorldKernel
    from .client import KVLinkDaemonClient, KVLinkDaemonError, HARD_MIN_MAX_NEW
    from .config import EngineConfig
    from .systems import BinderSystem, CompileSystem, KVLinkEngine, PagerSystem, ThinkSystem
    from .watcher import ResidentDirectorySync, WatchEvent, WorkspaceFileWatcher
    from .kvb_format import (
        ENCODING_FLARE_KVB2_FP8,
        ENCODING_LLAMA_CPP_GGML,
        KVB3_ALIGN,
        KVB3_MAGIC,
        Kvb3Brick,
        Kvb3SectionSpec,
        Kvb3Superblock,
        KvbFormatError,
        KvbIdentity,
        KvbIdentityError,
        KvbSectionKind,
        SECTION_FLAG_OPTIONAL,
        compute_token_primer_hash,
        crc32c,
        detect_kvb_format,
        find_contiguous_idx_k_range,
        hash_identity_tag,
        kvb1_to_kvb3,
        order_sections_idx_k_first,
        read_kvb1,
        read_kvb3,
        write_kvb3,
    )
    from .bpe_seam import (
        BpeValidPagePadder,
        SeamCheckResult,
        audit_tokenizer_seams,
        check_seam_legality,
        fingerprint_whitespace_merges,
    )
    from .join_table import (
        CuratorCandidate,
        CuratorDecision,
        CuratorPolicy,
        HeuristicCuratorPolicy,
        IntegrityReport,
        build_balanced_brick0,
        build_rich_join_table,
        ensure_warm_manifold_floor,
        extract_file_join_entry,
        extract_local_mismatch_window,
        pack_cohesive_files,
        partition_bricks_and_inline_tail,
        rank_files_by_prompt_overlap,
        verify_referential_integrity,
    )
    from .keystone_kvb import (
        DEFAULT_ANCHOR_SLICE_NAME,
        DEFAULT_AUTOBOOST_B_CAP,
        DEFAULT_AUTOBOOST_DELTA,
        DEFAULT_AUTOBOOST_EPS_CARRY,
        DEFAULT_AUTOBOOST_MODE,
        DEFAULT_AUTOBOOST_PSI_TARGET,
        DEFAULT_AUTOBOOST_TAU_GATE,
        DEFAULT_GDN_DAMPING_GAMMA,
        DEFAULT_KEYSTONE_BALANCE,
        DEFAULT_KEYSTONE_MODE,
        DEFAULT_PRISM_V_SCALE_K,
        DEFAULT_W3C_A9_GDN_GAMMA,
        VALID_KEYSTONE_MODES,
        KeystoneKVBConfig,
        apply_gdn_damping,
        assert_bos_in_rest_slice,
        compute_relevance_gated_boost,
        default_full_attention_layers,
        keystone_flash_3way_autoboost,
        keystone_flash_decode_combine_3way,
        keystone_flash_decode_combine_multitier,
        recommend_keystone_policy,
        validate_autoboost_params,
        validate_gdn_damping_gamma,
        validate_keystone_balance,
        validate_keystone_mode,
        validate_prism_v_scale_k,
    )
    from .voe_controller import (
        ACTION_CALM_ZERO,
        ACTION_ELEVATED,
        DEFAULT_VOE_CHANNELS,
        MODALITY_ESCALATION_ACTIONS,
        UnifiedVoEController,
        VALID_VOE_MODALITIES,
        VALID_VOE_STATES,
        VoEChannelConfig,
        VoEDecision,
        compute_reverse_reap_alpha,
    )

# Loaded when first used: together they were four fifths of the time that the chat window needs to start.
_FROM = {
    "ecs": "Edge Entity Fold TableKind WorldKernel",
    "client": "KVLinkDaemonClient KVLinkDaemonError HARD_MIN_MAX_NEW",
    "config": "EngineConfig",
    "systems": "BinderSystem CompileSystem KVLinkEngine PagerSystem ThinkSystem",
    "watcher": "ResidentDirectorySync WatchEvent WorkspaceFileWatcher",
    "kvb_format": (
        "ENCODING_FLARE_KVB2_FP8 ENCODING_LLAMA_CPP_GGML KVB3_ALIGN KVB3_MAGIC Kvb3Brick Kvb3SectionSpec Kvb3Superblock "
        "KvbFormatError KvbIdentity KvbIdentityError KvbSectionKind SECTION_FLAG_OPTIONAL compute_token_primer_hash crc32c "
        "detect_kvb_format find_contiguous_idx_k_range hash_identity_tag kvb1_to_kvb3 order_sections_idx_k_first read_kvb1 "
        "read_kvb3 write_kvb3"
    ),
    "bpe_seam": "BpeValidPagePadder SeamCheckResult audit_tokenizer_seams check_seam_legality fingerprint_whitespace_merges",
    "join_table": (
        "CuratorCandidate CuratorDecision CuratorPolicy HeuristicCuratorPolicy IntegrityReport build_balanced_brick0 "
        "build_rich_join_table ensure_warm_manifold_floor extract_file_join_entry extract_local_mismatch_window "
        "pack_cohesive_files partition_bricks_and_inline_tail rank_files_by_prompt_overlap verify_referential_integrity"
    ),
    "keystone_kvb": (
        "DEFAULT_ANCHOR_SLICE_NAME DEFAULT_AUTOBOOST_B_CAP DEFAULT_AUTOBOOST_DELTA DEFAULT_AUTOBOOST_EPS_CARRY "
        "DEFAULT_AUTOBOOST_MODE DEFAULT_AUTOBOOST_PSI_TARGET DEFAULT_AUTOBOOST_TAU_GATE DEFAULT_GDN_DAMPING_GAMMA "
        "DEFAULT_KEYSTONE_BALANCE DEFAULT_KEYSTONE_MODE DEFAULT_PRISM_V_SCALE_K DEFAULT_W3C_A9_GDN_GAMMA VALID_KEYSTONE_MODES "
        "KeystoneKVBConfig apply_gdn_damping assert_bos_in_rest_slice compute_relevance_gated_boost default_full_attention_layers "
        "keystone_flash_3way_autoboost keystone_flash_decode_combine_3way keystone_flash_decode_combine_multitier "
        "recommend_keystone_policy validate_autoboost_params validate_gdn_damping_gamma validate_keystone_balance "
        "validate_keystone_mode validate_prism_v_scale_k"
    ),
    "voe_controller": (
        "ACTION_CALM_ZERO ACTION_ELEVATED DEFAULT_VOE_CHANNELS MODALITY_ESCALATION_ACTIONS UnifiedVoEController "
        "VALID_VOE_MODALITIES VALID_VOE_STATES VoEChannelConfig VoEDecision compute_reverse_reap_alpha"
    ),
}
_HOME = {name: module for module, names in _FROM.items() for name in names.split()}

_LAZY_PROKV_E8P_EXPORTS = frozenset(
    {
        "DEFAULT_KEYED2R_KEY",
        "E8P_18B_CALIBRATED_ALPHA",
        "KVB_FLAG_PROKV_MEAN",
        "EncodedProKvE8pCache",
        "Keyed2RTransform",
        "ProKvE8pConfig",
        "ProKvMeanState",
        "dekker_fma_cos_sin",
        "encode_prokv_e8p_residual",
        "score_a3_folded_reference",
        "score_a3_folded_triton",
    }
)


def __getattr__(name: str) -> Any:
    if name in _FROM:
        return importlib.import_module(f".{name}", __name__)
    module = _HOME.get(name) or ("prokv_e8p" if name in _LAZY_PROKV_E8P_EXPORTS else None)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = globals()[name] = getattr(importlib.import_module(f".{module}", __name__), name)
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__, *_FROM})


__version__ = "0.5.1"

__all__ = [
    "__version__",
    "TableKind",
    "Edge",
    "Entity",
    "Fold",
    "WorldKernel",
    "KVLinkDaemonClient",
    "KVLinkDaemonError",
    "HARD_MIN_MAX_NEW",
    "EngineConfig",
    "CompileSystem",
    "PagerSystem",
    "BinderSystem",
    "ThinkSystem",
    "KVLinkEngine",
    "WatchEvent",
    "WorkspaceFileWatcher",
    "ResidentDirectorySync",
    "CuratorCandidate",
    "CuratorDecision",
    "CuratorPolicy",
    "HeuristicCuratorPolicy",
    "IntegrityReport",
    "ensure_warm_manifold_floor",
    "extract_file_join_entry",
    "build_rich_join_table",
    "build_balanced_brick0",
    "verify_referential_integrity",
    "pack_cohesive_files",
    "partition_bricks_and_inline_tail",
    "rank_files_by_prompt_overlap",
    "extract_local_mismatch_window",
    "ENCODING_LLAMA_CPP_GGML",
    "ENCODING_FLARE_KVB2_FP8",
    "KVB3_ALIGN",
    "KVB3_MAGIC",
    "KvbSectionKind",
    "SECTION_FLAG_OPTIONAL",
    "KvbFormatError",
    "KvbIdentityError",
    "KvbIdentity",
    "Kvb3SectionSpec",
    "Kvb3Superblock",
    "Kvb3Brick",
    "compute_token_primer_hash",
    "crc32c",
    "find_contiguous_idx_k_range",
    "hash_identity_tag",
    "detect_kvb_format",
    "order_sections_idx_k_first",
    "write_kvb3",
    "read_kvb3",
    "read_kvb1",
    "kvb1_to_kvb3",
    "BpeValidPagePadder",
    "SeamCheckResult",
    "audit_tokenizer_seams",
    "check_seam_legality",
    "fingerprint_whitespace_merges",
    "DEFAULT_ANCHOR_SLICE_NAME",
    "DEFAULT_AUTOBOOST_B_CAP",
    "DEFAULT_AUTOBOOST_DELTA",
    "DEFAULT_AUTOBOOST_EPS_CARRY",
    "DEFAULT_AUTOBOOST_MODE",
    "DEFAULT_AUTOBOOST_PSI_TARGET",
    "DEFAULT_AUTOBOOST_TAU_GATE",
    "DEFAULT_GDN_DAMPING_GAMMA",
    "DEFAULT_KEYSTONE_BALANCE",
    "DEFAULT_KEYSTONE_MODE",
    "DEFAULT_PRISM_V_SCALE_K",
    "DEFAULT_W3C_A9_GDN_GAMMA",
    "VALID_KEYSTONE_MODES",
    "KeystoneKVBConfig",
    "apply_gdn_damping",
    "assert_bos_in_rest_slice",
    "compute_relevance_gated_boost",
    "default_full_attention_layers",
    "keystone_flash_3way_autoboost",
    "keystone_flash_decode_combine_3way",
    "keystone_flash_decode_combine_multitier",
    "recommend_keystone_policy",
    "validate_autoboost_params",
    "validate_gdn_damping_gamma",
    "validate_keystone_balance",
    "validate_keystone_mode",
    "validate_prism_v_scale_k",
    "ACTION_CALM_ZERO",
    "ACTION_ELEVATED",
    "DEFAULT_VOE_CHANNELS",
    "MODALITY_ESCALATION_ACTIONS",
    "UnifiedVoEController",
    "VALID_VOE_MODALITIES",
    "VALID_VOE_STATES",
    "VoEChannelConfig",
    "VoEDecision",
    "compute_reverse_reap_alpha",
    "DEFAULT_KEYED2R_KEY",
    "E8P_18B_CALIBRATED_ALPHA",
    "KVB_FLAG_PROKV_MEAN",
    "EncodedProKvE8pCache",
    "Keyed2RTransform",
    "ProKvE8pConfig",
    "ProKvMeanState",
    "dekker_fma_cos_sin",
    "encode_prokv_e8p_residual",
    "score_a3_folded_reference",
    "score_a3_folded_triton",
]
