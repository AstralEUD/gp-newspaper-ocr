"""gp-newspaper-ocr v1: Legacy parallel batch orchestrator wrapper."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, Optional

from gp_newspaper_ocr.config import OPENROUTER_DEFAULT_BASE_URL, settings
from gp_newspaper_ocr.orchestrator.batch_runner import BatchOrchestrator
from gp_newspaper_ocr.v1.engine import build_v1_vision_engine

__all__ = [
    "V1BatchOrchestrator",
    "BatchOrchestrator",
    "build_v1_batch_orchestrator",
]


class V1BatchOrchestrator(BatchOrchestrator):
    """Explicit v1 wrapper around the legacy parallel cloud/local BatchOrchestrator."""

    pipeline_version: str = "v1"


def build_v1_batch_orchestrator(
    db: Any,
    cfg: Dict[str, Any],
    *,
    max_workers: Optional[int] = None,
    output_dir: Optional[Path] = None,
    log_callback: Optional[Callable[[str], None]] = None,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
    force_mock: Optional[bool] = None,
) -> V1BatchOrchestrator:
    """Create a V1BatchOrchestrator configured from a UI/runtime config dict."""
    engine = build_v1_vision_engine(cfg, force_mock=force_mock)
    eff_workers = (
        int(max_workers)
        if max_workers is not None
        else int(cfg.get("workers", settings.max_concurrent_workers))
    )
    eff_output_dir = (
        Path(output_dir) if output_dir is not None else Path(settings.dataset_output_dir)
    )
    custom_sys_prompt = (cfg.get("custom_sys_prompt") or "").strip() or None
    custom_ver_prompt = (cfg.get("custom_ver_prompt") or "").strip() or None
    openrouter_base_url = str(
        cfg.get("openrouter_base_url", settings.openrouter_base_url) or OPENROUTER_DEFAULT_BASE_URL
    )
    return V1BatchOrchestrator(
        db=db,
        engine=engine,
        max_workers=eff_workers,
        padding_ratio=float(cfg.get("padding_ratio", settings.padding_ratio)),
        max_retries=int(cfg.get("max_retries", settings.max_retries)),
        enable_ai_verification=bool(
            cfg.get("enable_ai_verification", settings.enable_ai_verification)
        ),
        verifier_model=cfg.get("verifier_model", settings.verifier_model),
        reocr_mode=cfg.get("reocr_mode", settings.reocr_mode),
        exaone_api_key=cfg.get("exaone_api_key", settings.exaone_api_key),
        exaone_reasoning_effort=cfg.get("exaone_effort", settings.exaone_reasoning_effort),
        custom_system_instruction=custom_sys_prompt,
        custom_verifier_prompt=custom_ver_prompt,
        output_dir=eff_output_dir,
        log_callback=log_callback,
        progress_callback=progress_callback,
        openrouter_api_key=cfg.get("openrouter_api_key", settings.openrouter_api_key),
        openrouter_base_url=openrouter_base_url,
    )
