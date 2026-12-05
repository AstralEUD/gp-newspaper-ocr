"""gp-newspaper-ocr v2: 원격 2x H100 순차 Phase 배치 파이프라인 패키지."""

from __future__ import annotations

import importlib
from typing import Any, Dict, Tuple

from gp_newspaper_ocr.v2.config_v2 import (
    COMMERCIAL_VERIFIER_MODEL,
    DEFAULT_V2_PROFILE,
    V2_PROFILES,
    V2_STAGE_ORDER,
    StageModelSpec,
    V2ProfileConfig,
    get_v2_profile,
)

_LAZY_EXPORTS: Dict[str, Tuple[str, str]] = {
    "DualVLLMLoadBalancer": (
        "gp_newspaper_ocr.v2.client_pool",
        "DualVLLMLoadBalancer",
    ),
    "VLLMPhaseLifecycleManager": (
        "gp_newspaper_ocr.v2.vllm_controller",
        "VLLMPhaseLifecycleManager",
    ),
    "PPDocLayoutV4Detector": ("gp_newspaper_ocr.v2.stage1_layout", "PPDocLayoutV4Detector"),
    "PPDocLayoutV3Detector": ("gp_newspaper_ocr.v2.stage1_layout", "PPDocLayoutV3Detector"),
    "V2Stage1AResult": ("gp_newspaper_ocr.v2.stage1_layout", "V2Stage1AResult"),
    "refine_visual_assets_with_vlm": (
        "gp_newspaper_ocr.v2.stage1_layout",
        "refine_visual_assets_with_vlm",
    ),
    "render_som_overlay": ("gp_newspaper_ocr.v2.som_renderer", "render_som_overlay"),
    "group_articles_and_reading_order": (
        "gp_newspaper_ocr.v2.som_renderer",
        "group_articles_and_reading_order",
    ),
    "save_stage1_crops": ("gp_newspaper_ocr.v2.som_renderer", "save_stage1_crops"),
    "run_stage2a_draft_for_page": (
        "gp_newspaper_ocr.v2.stage2_ocr",
        "run_stage2a_draft_for_page",
    ),
    "run_stage2b_precision_for_page": (
        "gp_newspaper_ocr.v2.stage2_ocr",
        "run_stage2b_precision_for_page",
    ),
    "run_stage3_visual_verification_for_page": (
        "gp_newspaper_ocr.v2.stage3_verifier",
        "run_stage3_visual_verification_for_page",
    ),
    "V2SequentialBatchOrchestrator": (
        "gp_newspaper_ocr.v2.pipeline_runner",
        "V2SequentialBatchOrchestrator",
    ),
    "get_cloud_provider": ("gp_newspaper_ocr.v2.providers", "get_cloud_provider"),
    "ColabProvider": ("gp_newspaper_ocr.v2.providers", "ColabProvider"),
    "RemoteStorageSync": ("gp_newspaper_ocr.v2.storage_sync", "RemoteStorageSync"),
    "colab_runtime_summary": ("gp_newspaper_ocr.v2.colab_support", "colab_runtime_summary"),
    "configure_colab_environment": ("gp_newspaper_ocr.v2.colab_support", "configure_colab_environment"),
    "recommend_colab_profile": ("gp_newspaper_ocr.v2.colab_support", "recommend_colab_profile"),
}

__all__ = [
    "COMMERCIAL_VERIFIER_MODEL",
    "DEFAULT_V2_PROFILE",
    "StageModelSpec",
    "V2ProfileConfig",
    "V2_PROFILES",
    "V2_STAGE_ORDER",
    "get_v2_profile",
    *_LAZY_EXPORTS.keys(),
]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    mod = importlib.import_module(module_name)
    return getattr(mod, attr_name)


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__))
