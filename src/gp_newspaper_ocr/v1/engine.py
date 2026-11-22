"""gp-newspaper-ocr v1: Legacy Cloud/OpenRouter VLM engine and layout schemas."""

from __future__ import annotations

from typing import Any, Dict, Optional

from gp_newspaper_ocr.config import (
    OPENROUTER_DEFAULT_BASE_URL,
    has_vlm_credentials,
    settings,
)
from gp_newspaper_ocr.engine.gemini_client import (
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
    format_exception_detail,
    is_permanent_api_error,
)

__all__ = [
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
]


def build_v1_vision_engine(
    cfg: Dict[str, Any],
    *,
    force_mock: Optional[bool] = None,
) -> GeminiVisionEngine:
    """Create a v1 Gemini/OpenRouter vision engine from a UI/runtime config dict."""
    model = str(cfg.get("model", settings.default_model) or settings.default_model)
    gemini_api_key = str(cfg.get("gemini_api_key", settings.gemini_api_key) or "")
    openrouter_api_key = str(cfg.get("openrouter_api_key", settings.openrouter_api_key) or "")
    openrouter_base_url = str(
        cfg.get("openrouter_base_url", settings.openrouter_base_url) or OPENROUTER_DEFAULT_BASE_URL
    )
    is_mock = (
        bool(force_mock)
        if force_mock is not None
        else not has_vlm_credentials(model, gemini_api_key, openrouter_api_key)
    )
    target_model = "mock" if is_mock else model
    return GeminiVisionEngine(
        api_key="MOCK" if is_mock else gemini_api_key,
        model_name=target_model,
        mock_mode=is_mock,
        thinking_level=cfg.get("thinking_level", settings.vlm_thinking_level),
        media_resolution=cfg.get("media_resolution", settings.vlm_media_resolution),
        two_stage_grounding=cfg.get(
            "enable_two_stage_grounding", settings.enable_two_stage_grounding
        ),
        crop_stage2=cfg.get("enable_crop_stage2", getattr(settings, "enable_crop_stage2", True)),
        visual_grounding_model=cfg.get("visual_grounding_model", settings.visual_grounding_model),
        stage2_model=cfg.get("stage2_model", settings.stage2_model),
        reocr_model=cfg.get("reocr_model", settings.reocr_model),
        service_tier=cfg.get("service_tier", settings.service_tier),
        pdf_routing_model=cfg.get("pdf_routing_model", settings.pdf_routing_model),
        auto_route_pdf_to_flash=cfg.get("auto_route_pdf", settings.auto_route_pdf_to_flash),
        openrouter_api_key="MOCK" if is_mock else openrouter_api_key,
        openrouter_base_url=openrouter_base_url,
    )
