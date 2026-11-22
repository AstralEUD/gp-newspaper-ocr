"""gp-newspaper-ocr v1: Legacy Cloud API + Local LLM pipeline package."""

from __future__ import annotations

from gp_newspaper_ocr.v1.batch_runner import (
    BatchOrchestrator,
    V1BatchOrchestrator,
    build_v1_batch_orchestrator,
)
from gp_newspaper_ocr.v1.engine import (
    ArticleReOCRPatchResult,
    ArticleReOCRResult,
    GeminiVisionEngine,
    Stage1LayoutBoxes,
    Stage1VisualBoxes,
    Stage2CropArticleResult,
    Stage2CropCaptionsBatch,
    Stage2CropChunkResult,
    Stage2CropStandaloneResult,
    Stage2PageTranscription,
    build_v1_vision_engine,
    format_exception_detail,
    is_permanent_api_error,
)
from gp_newspaper_ocr.v1.ui_views import (
    build_v1_sidebar_engine_card_html,
    get_v1_header_badges_html,
    render_v1_sidebar_engine_card,
)
from gp_newspaper_ocr.v1.verifier import (
    EXAONE_PATCH_SYSTEM_PROMPT,
    LOCAL_PATCH_SYSTEM_PROMPT,
    VERIFIER_SYSTEM_PROMPT,
    AITextVerifier,
    ArticleVerificationReport,
    OCRCorrectionItem,
    PageVerificationSummary,
    PatchArticleReport,
    PatchOCRCorrectionItem,
    PatchPageSummary,
    build_v1_text_verifier,
    check_local_llm_health,
    is_exaone_model,
    is_local_connection_error,
    is_local_model,
    normalize_exaone_effort,
)

__all__ = [
    # engine
    "GeminiVisionEngine",
    "Stage1LayoutBoxes",
    "Stage1VisualBoxes",
    "Stage2PageTranscription",
    "Stage2CropArticleResult",
    "Stage2CropChunkResult",
    "Stage2CropStandaloneResult",
    "Stage2CropCaptionsBatch",
    "ArticleReOCRResult",
    "ArticleReOCRPatchResult",
    "format_exception_detail",
    "is_permanent_api_error",
    "build_v1_vision_engine",
    # verifier
    "AITextVerifier",
    "ArticleVerificationReport",
    "PageVerificationSummary",
    "OCRCorrectionItem",
    "PatchPageSummary",
    "PatchArticleReport",
    "PatchOCRCorrectionItem",
    "VERIFIER_SYSTEM_PROMPT",
    "EXAONE_PATCH_SYSTEM_PROMPT",
    "LOCAL_PATCH_SYSTEM_PROMPT",
    "is_exaone_model",
    "normalize_exaone_effort",
    "check_local_llm_health",
    "is_local_model",
    "is_local_connection_error",
    "build_v1_text_verifier",
    # batch_runner
    "V1BatchOrchestrator",
    "BatchOrchestrator",
    "build_v1_batch_orchestrator",
    # ui_views
    "build_v1_sidebar_engine_card_html",
    "get_v1_header_badges_html",
    "render_v1_sidebar_engine_card",
]
