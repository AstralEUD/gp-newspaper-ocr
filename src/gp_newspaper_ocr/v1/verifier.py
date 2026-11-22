"""gp-newspaper-ocr v1: Legacy text verification and local/EXAONE/OpenRouter verifier."""

from __future__ import annotations

from typing import Any, Dict, Optional

from gp_newspaper_ocr.config import OPENROUTER_DEFAULT_BASE_URL, settings
from gp_newspaper_ocr.engine.local_llm import (
    check_local_llm_health,
    is_local_connection_error,
    is_local_model,
)
from gp_newspaper_ocr.engine.verifier import (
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
    is_exaone_model,
    normalize_exaone_effort,
)

__all__ = [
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
]


def build_v1_text_verifier(
    cfg: Dict[str, Any],
    *,
    force_mock: Optional[bool] = None,
    model_override: Optional[str] = None,
) -> AITextVerifier:
    """Create a v1 AITextVerifier instance from a UI/runtime config dict."""
    target_model = str(model_override or cfg.get("verifier_model") or settings.verifier_model)
    is_mock = bool(force_mock) or target_model.lower().startswith("mock")
    gemini_api_key = str(cfg.get("gemini_api_key", settings.gemini_api_key) or "")
    openrouter_api_key = str(cfg.get("openrouter_api_key", settings.openrouter_api_key) or "")
    openrouter_base_url = str(
        cfg.get("openrouter_base_url", settings.openrouter_base_url) or OPENROUTER_DEFAULT_BASE_URL
    )
    exaone_api_key = str(cfg.get("exaone_api_key", settings.exaone_api_key) or "")
    exaone_effort = cfg.get("exaone_effort", settings.exaone_reasoning_effort)
    custom_ver_prompt = (cfg.get("custom_ver_prompt") or "").strip() or None
    return AITextVerifier(
        api_key="MOCK" if is_mock else gemini_api_key,
        model_name="mock" if is_mock else target_model,
        mock_mode=is_mock,
        exaone_api_key=exaone_api_key,
        exaone_base_url=settings.exaone_base_url,
        exaone_reasoning_effort=exaone_effort,
        custom_system_prompt=custom_ver_prompt,
        openrouter_api_key="MOCK" if is_mock else openrouter_api_key,
        openrouter_base_url=openrouter_base_url,
    )
