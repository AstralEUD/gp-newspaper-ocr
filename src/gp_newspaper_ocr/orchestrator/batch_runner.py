from __future__ import annotations

import asyncio
import hashlib
import inspect
import logging
import random
import re
import threading
import time
from pathlib import Path
from typing import Optional, Callable, List, Dict, Any
from PIL import Image

from gp_newspaper_ocr.config import is_openrouter_model, settings
from gp_newspaper_ocr.engine.gemini_client import (
    GeminiVisionEngine,
    format_exception_detail,
    is_permanent_api_error,
)
from gp_newspaper_ocr.engine.local_llm import (
    check_local_llm_health,
    is_local_connection_error,
    is_local_model,
)
from gp_newspaper_ocr.engine.verifier import is_exaone_model
from gp_newspaper_ocr.extractor.image_utils import sanitize_filename, save_page_assets
from gp_newspaper_ocr.models.schemas import normalize_issue_date
from gp_newspaper_ocr.orchestrator.db import CheckpointDatabase, TaskRecord, parse_path_hints

logger = logging.getLogger(__name__)


class BatchOrchestrator:
    """
    대용량 신문 지면(최대 4,000장)을 병렬로 처리하고 실패 복구 및 체크포인트를 관리하는 배치 러너.
    """

    def __init__(
        self,
        db: CheckpointDatabase,
        engine: Optional[GeminiVisionEngine] = None,
        max_workers: Optional[int] = None,
        padding_ratio: Optional[float] = None,
        max_retries: Optional[int] = None,
        enable_ai_verification: Optional[bool] = None,
        verifier_model: Optional[str] = None,
        reocr_mode: Optional[str] = None,
        exaone_api_key: Optional[str] = None,
        exaone_reasoning_effort: Optional[str] = None,
        custom_system_instruction: Optional[str] = None,
        custom_verifier_prompt: Optional[str] = None,
        exaone_max_concurrency: int = 4,
        verifier_page_timeout_sec: Optional[float] = None,
        output_dir: Optional[Path] = None,
        log_callback: Optional[Callable[[str], None]] = None,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
        openrouter_api_key: Optional[str] = None,
        openrouter_base_url: Optional[str] = None,
    ):
        self.db = db
        self.engine = engine or GeminiVisionEngine()
        self.max_workers = max(1, int(max_workers or settings.max_concurrent_workers))
        self.padding_ratio = padding_ratio if padding_ratio is not None else settings.padding_ratio
        self.max_retries = max(1, int(max_retries or settings.max_retries))
        self.enable_ai_verification = (
            settings.enable_ai_verification if enable_ai_verification is None else bool(enable_ai_verification)
        )
        self.verifier_model = verifier_model or settings.verifier_model
        self.reocr_mode = (reocr_mode or settings.reocr_mode or "adaptive").strip().lower()
        self.exaone_api_key = exaone_api_key
        self.openrouter_api_key = (
            openrouter_api_key
            if openrouter_api_key is not None
            else getattr(self.engine, "openrouter_api_key", None)
        )
        self.openrouter_base_url = (
            openrouter_base_url
            if openrouter_base_url is not None
            else getattr(self.engine, "openrouter_base_url", None)
        )
        self.exaone_reasoning_effort = (
            exaone_reasoning_effort
            if exaone_reasoning_effort is not None
            else settings.exaone_reasoning_effort
        )
        self.custom_system_instruction = (custom_system_instruction or "").strip() or None
        self.custom_verifier_prompt = (custom_verifier_prompt or "").strip() or None
        self.exaone_max_concurrency = max(1, int(exaone_max_concurrency))
        default_page_to = float(getattr(settings, "verifier_page_timeout_sec", 360.0))
        if is_exaone_model(self.verifier_model):
            default_page_to = max(default_page_to, 720.0)
        self.verifier_page_timeout_sec = max(
            30.0,
            float(
                verifier_page_timeout_sec
                if verifier_page_timeout_sec is not None
                else default_page_to
            ),
        )
        self.output_dir = Path(output_dir) if output_dir is not None else Path(settings.dataset_output_dir)
        self.log_callback = log_callback
        self.progress_callback = progress_callback
        self._verifier: Optional[Any] = None
        self._search_engine: Optional[Any] = None
        self._exaone_page_sem: Optional[asyncio.Semaphore] = None
        self._exaone_page_sems: Dict[bool, asyncio.Semaphore] = {}
        self._exaone_page_sem_loop: Optional[Any] = None
        self._retired_verifiers: List[Any] = []

        # 로컬 LLM 서킷브레이커 상태 (연속 연결 실패 시 일정 시간 폴백 모델 사용)
        self._local_consecutive_failures = 0
        self._local_breaker_open_until = 0.0
        self._force_fallback = False

        self._is_running = False
        self._stop_event = threading.Event()

    # ------------------------------------------------------------------
    # 로컬 LLM 폴백 / 서킷브레이커
    # ------------------------------------------------------------------
    def _fallback_model_usable(self) -> Optional[str]:
        """사용 가능한 폴백 교열 모델명을 반환합니다(없으면 None)."""
        fb = (getattr(settings, "verifier_fallback_model", "") or "").strip()
        if not fb or is_local_model(fb):
            return None
        if is_openrouter_model(fb):
            key = self.openrouter_api_key if self.openrouter_api_key is not None else getattr(settings, "openrouter_api_key", "")
            return fb if (key or "").strip() else None
        if is_exaone_model(fb):
            key = self.exaone_api_key if self.exaone_api_key is not None else settings.exaone_api_key
            return fb if (key or "").strip() else None
        if "mock" in fb.lower():
            return fb
        return fb if (self.engine.api_key or "").strip() else None

    def _breaker_open(self) -> bool:
        return self._force_fallback or time.monotonic() < self._local_breaker_open_until

    def _effective_verifier_model(self) -> str:
        """서킷브레이커가 열려 있으면 폴백 모델, 아니면 설정된 교열 모델을 반환합니다."""
        model = self.verifier_model or settings.verifier_model
        if is_local_model(model) and self._breaker_open():
            return self._fallback_model_usable() or model
        return model

    def _record_local_failure(self) -> None:
        self._local_consecutive_failures += 1
        if self._local_consecutive_failures >= settings.local_llm_breaker_threshold:
            self._local_breaker_open_until = time.monotonic() + 300.0
            self.log(
                f"⚠️ 로컬 LLM 연속 {self._local_consecutive_failures}회 연결 실패 -> 5분간 폴백 모델 사용 "
                "(이후 자동 재시도)"
            )

    def _record_local_success(self) -> None:
        self._local_consecutive_failures = 0
        self._local_breaker_open_until = 0.0

    def _preflight_local_llm(self) -> None:
        """실행 시작 시 로컬 LLM 상태를 점검하고, 사용 불가 시 폴백 전환 또는 명확한 오류로 중단합니다."""
        model = self.verifier_model or settings.verifier_model
        if not (self.enable_ai_verification and is_local_model(model)):
            return
        health = check_local_llm_health(model)
        if health.ok and health.model_present:
            if health.loaded_context and health.loaded_context < settings.local_llm_context:
                self.log(
                    f"⚠️ 로컬 LLM 적재 컨텍스트({health.loaded_context})가 설정값({settings.local_llm_context})보다 "
                    "작아 긴 기사가 잘릴 수 있습니다 (`newspaper-ocr serve`로 기동 권장)."
                )
            self.log(f"🖥️ 로컬 LLM 점검 통과: {model} ({health.summary})")
            return
        fallback = self._fallback_model_usable()
        if fallback:
            self._force_fallback = True
            self.log(f"⚠️ 로컬 LLM 사용 불가({health.summary}) -> 이번 실행은 폴백 모델 {fallback}로 교열합니다.")
            return
        raise RuntimeError(
            f"로컬 LLM({model}) 사용 불가: {health.summary}. 폴백 모델(VERIFIER_FALLBACK_MODEL)도 없어 "
            "배치를 시작하지 않습니다. `newspaper-ocr serve`로 로컬 서버를 기동하거나 교열 모델을 변경하세요."
        )

    def _get_search_engine(self):
        if self._search_engine is None:
            from gp_newspaper_ocr.search.search_engine import ArticleSearchEngine
            self._search_engine = ArticleSearchEngine(self.db.db_path)
        return self._search_engine

    def _ensure_exaone_page_sem(self, *, is_local: Optional[bool] = None) -> asyncio.Semaphore:
        """
        지면 단위 2차 교열 동시성 게이트를 반환합니다.
        로컬 GPU 모델(`local_llm_parallel` 슬롯)과 클라우드 폴백(`1` 직렬)의 세마포어를 분리 관리해
        폴백 전환 후에도 로컬·클라우드 간 게이트가 섞이지 않도록 합니다.
        """
        loop = asyncio.get_running_loop()
        if self._exaone_page_sem_loop is not loop:
            self._exaone_page_sems = {}
            self._exaone_page_sem = None
            self._exaone_page_sem_loop = loop

        eff_is_local = is_local if is_local is not None else is_local_model(self._effective_verifier_model())
        if eff_is_local not in self._exaone_page_sems:
            gate = max(1, int(settings.local_llm_parallel)) if eff_is_local else 1
            self._exaone_page_sems[eff_is_local] = asyncio.Semaphore(gate)

        sem = self._exaone_page_sems[eff_is_local]
        self._exaone_page_sem = sem
        return sem

    def _retire_verifier(self, inst: Optional[Any]) -> None:
        if inst is not None and inst not in self._retired_verifiers:
            self._retired_verifiers.append(inst)

    def _get_fallback_verifier(self, fallback_model: str):
        """로컬 LLM 장애 시 사용할 폴백 교열기를 캐시하여 반환합니다."""
        cached = getattr(self, "_fallback_verifier", None)
        if cached is not None and cached.model_name == fallback_model:
            return cached
        if cached is not None:
            self._retire_verifier(cached)
        from gp_newspaper_ocr.engine.verifier import AITextVerifier

        eff_key = self.exaone_api_key if self.exaone_api_key is not None else settings.exaone_api_key
        eff_or_key = self.openrouter_api_key if self.openrouter_api_key is not None else getattr(settings, "openrouter_api_key", "")
        eff_or_url = self.openrouter_base_url if self.openrouter_base_url is not None else getattr(settings, "openrouter_base_url", None)
        self._fallback_verifier = AITextVerifier(
            api_key=self.engine.api_key,
            model_name=fallback_model,
            exaone_api_key=eff_key,
            exaone_base_url=settings.exaone_base_url,
            exaone_reasoning_effort=self.exaone_reasoning_effort or settings.exaone_reasoning_effort,
            custom_system_prompt=self.custom_verifier_prompt,
            exaone_max_concurrency=self.exaone_max_concurrency,
            openrouter_api_key=eff_or_key,
            openrouter_base_url=eff_or_url,
        )
        return self._fallback_verifier

    def _get_verifier(self):
        """지면 간 2차 AI 교열기 인스턴스 및 HTTP 커넥션 풀을 재사용합니다."""
        eff_verifier_model = self._effective_verifier_model()
        eff_effort = self.exaone_reasoning_effort or settings.exaone_reasoning_effort
        eff_exaone_key = self.exaone_api_key if self.exaone_api_key is not None else settings.exaone_api_key
        eff_or_key = self.openrouter_api_key if self.openrouter_api_key is not None else getattr(settings, "openrouter_api_key", "")
        eff_or_url = self.openrouter_base_url if self.openrouter_base_url is not None else getattr(settings, "openrouter_base_url", None)
        if (
            self._verifier is None
            or self._verifier.model_name != eff_verifier_model
            or self._verifier.exaone_reasoning_effort != eff_effort
            or getattr(self._verifier, "custom_system_prompt", None) != self.custom_verifier_prompt
            or getattr(self._verifier, "exaone_api_key", None) != eff_exaone_key
            or getattr(self._verifier, "openrouter_api_key", None) != eff_or_key
        ):
            if self._verifier is not None:
                self._retire_verifier(self._verifier)
            from gp_newspaper_ocr.engine.verifier import AITextVerifier
            self._verifier = AITextVerifier(
                api_key=self.engine.api_key,
                model_name=eff_verifier_model,
                exaone_api_key=eff_exaone_key,
                exaone_base_url=settings.exaone_base_url,
                exaone_reasoning_effort=eff_effort,
                custom_system_prompt=self.custom_verifier_prompt,
                exaone_max_concurrency=self.exaone_max_concurrency,
                openrouter_api_key=eff_or_key,
                openrouter_base_url=eff_or_url,
            )
        return self._verifier

    def log(self, message: str) -> None:
        logger.info(message)
        if self.log_callback:
            self.log_callback(message)

    @property
    def is_running(self) -> bool:
        return self._is_running

    def stop(self) -> None:
        """배치 작업 일시 중지를 요청합니다."""
        self._is_running = False
        self._stop_event.set()
        self.log("배치 작업 중지 신호가 전송되었습니다.")

    def _vlm_cache_file(self, task: TaskRecord, skip_stage2: bool) -> Optional[Path]:
        if not getattr(settings, "enable_vlm_result_cache", True) or self.engine.mock_mode:
            return None
        from gp_newspaper_ocr.engine.prompts import (
            STAGE1_LAYOUT_SYSTEM_INSTRUCTION,
            STAGE2_CROP_SYSTEM_INSTRUCTION,
            SYSTEM_INSTRUCTION,
        )
        prompt_sig = hashlib.sha256(
            (
                STAGE1_LAYOUT_SYSTEM_INSTRUCTION
                + STAGE2_CROP_SYSTEM_INSTRUCTION
                + (self.custom_system_instruction or SYSTEM_INSTRUCTION)
            ).encode("utf-8")
        ).hexdigest()[:8]
        f_hash = getattr(task, "file_hash", None) or task.task_id
        key_raw = (
            f"v3|{f_hash}|{self.engine.model_name}|"
            f"{getattr(self.engine, 'stage2_model', '')}|"
            f"{getattr(self.engine, 'two_stage_grounding', True)}|"
            f"{getattr(self.engine, 'crop_stage2', True)}|"
            f"{getattr(self.engine, 'thinking_level', '')}|"
            f"{getattr(self.engine, 'media_resolution', '')}|"
            f"{skip_stage2}|{prompt_sig}"
        )
        digest = hashlib.sha256(key_raw.encode("utf-8")).hexdigest()[:24]
        return self.output_dir / ".vlm_cache" / f"{digest}.json"

    def _load_vlm_cache(self, cache_path: Optional[Path]) -> Optional[Any]:
        if cache_path is None or not cache_path.exists():
            return None
        try:
            from gp_newspaper_ocr.models.schemas import PageLayoutResult
            return PageLayoutResult.model_validate_json(cache_path.read_text(encoding="utf-8"))
        except Exception:
            return None

    def _save_vlm_cache(self, cache_path: Optional[Path], page_result: Any) -> None:
        if cache_path is None:
            return
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(page_result.model_dump_json(indent=None), encoding="utf-8")
        except Exception:
            pass

    @staticmethod
    def _load_page_inputs_sync(file_path: Path, task: TaskRecord) -> tuple[Any, Any, Optional[Image.Image], int]:
        """PDF 렌더링·원본 이미지 디코딩 및 멀티프레임 TIFF 프레임을 스레드 풀에서 안전하게 로드합니다."""
        embedded_images = None
        probe = None
        pdf_idx = 0

        if file_path.suffix.lower() == ".pdf":
            import pypdfium2 as pdfium
            from gp_newspaper_ocr.importer.pdf_importer import probe_pdf_page

            with pdfium.PdfDocument(str(file_path)) as _pdoc:
                doc_len = len(_pdoc)

            if doc_len == 1:
                pdf_idx = 0
            else:
                p_match = re.search(r"_p(\d+)$", task.task_id)
                if p_match and 1 <= int(p_match.group(1)) <= doc_len:
                    pdf_idx = int(p_match.group(1)) - 1
                elif task.page_num and 1 <= task.page_num <= doc_len:
                    pdf_idx = task.page_num - 1
                else:
                    pdf_idx = 0

            render_scale = max(1.0, float(settings.pdf_render_dpi) / 72.0)
            probe, raw_image = probe_pdf_page(file_path, page_idx=pdf_idx, scale=render_scale)
            embedded_images = probe.embedded_images
        else:
            with Image.open(file_path) as img:
                if file_path.suffix.lower() in {".tif", ".tiff"}:
                    p_match = re.search(r"_p(\d+)$", task.task_id)
                    target_frame = (int(p_match.group(1)) - 1) if p_match else (
                        (task.page_num - 1) if (task.page_num and task.page_num >= 1) else 0
                    )
                    if target_frame > 0:
                        try:
                            img.seek(target_frame)
                        except EOFError:
                            img.seek(0)
                raw_image = img.convert("RGB")

        return probe, embedded_images, raw_image, pdf_idx

    @staticmethod
    def _extract_pdf_reference_texts_sync(file_path: Path, pdf_idx: int, page_result: Any) -> Dict[str, str]:
        import pypdfium2 as pdfium
        from gp_newspaper_ocr.importer.pdf_importer import (
            extract_pdf_box_text,
            is_clean_extracted_text,
        )

        refs: Dict[str, str] = {}
        with pdfium.PdfDocument(str(file_path)) as doc:
            pdf_page = doc[pdf_idx]
            for art in page_result.articles:
                if art.layout_segments:
                    b_texts = []
                    for seg in art.layout_segments:
                        if seg.box:
                            txt = extract_pdf_box_text(pdf_page, seg.box)
                            if txt:
                                b_texts.append(txt)
                    if b_texts:
                        dig_full = "\n".join(b_texts).strip()
                        if is_clean_extracted_text(dig_full):
                            refs[art.id] = dig_full
                            if len(dig_full) > 40 and len((art.body_text or "").strip()) < 20:
                                art.body_text = dig_full
        return refs

    async def process_single_task(
        self,
        task: TaskRecord,
        semaphore: asyncio.Semaphore,
    ) -> bool:
        """단일 신문 지면 작업을 비동기로 처리합니다."""
        if self._stop_event.is_set():
            return False

        async with semaphore:
            self.db.set_task_status(task.task_id, status="processing")
            self.log(f"[{task.task_id}] 분석 시작 ({task.file_path})")

            file_path = Path(task.file_path)
            if not file_path.exists():
                err_msg = f"파일을 찾을 수 없습니다: {task.file_path}"
                self.db.set_task_status(task.task_id, status="failed", error_message=err_msg)
                self.log(f"[{task.task_id}] 오류: {err_msg}")
                return False

            attempt = 0
            while attempt < self.max_retries:
                if self._stop_event.is_set():
                    self.db.set_task_status(task.task_id, status="pending")
                    return False

                attempt += 1
                try:
                    # 1. 이미지 로드 및 전처리 분리 (PDF/TIFF 디코딩 및 전처리를 스레드 풀로 오프로딩)
                    probe, embedded_images, raw_image, pdf_idx = await asyncio.to_thread(
                        self._load_page_inputs_sync, file_path, task
                    )
                    if probe is not None:
                        if probe.has_digital_text:
                            self.log(f"[{task.task_id}] PDF 디지털 텍스트 레이어 감지됨 ({probe.char_count}자)")
                        if probe.is_scanned_page:
                            self.log(f"[{task.task_id}] 스캔 아카이브 PDF 감지: 원본 고해상도 스캔 스트림 직접 추출 적용")
                        elif embedded_images:
                            self.log(f"[{task.task_id}] PDF 내부 원본 임베드 이미지 {len(embedded_images)}건 자동 감지")

                    is_pdf_file = file_path.suffix.lower() == ".pdf"
                    is_digital_pdf = bool(is_pdf_file and probe is not None and not probe.is_scanned_page)
                    if is_pdf_file and getattr(self.engine, "auto_route_pdf_to_flash", True):
                        pdf_target_model = getattr(self.engine, "pdf_routing_model", "gemini-3.8-flash")
                        if pdf_target_model != self.engine.model_name:
                            self.log(f"[{task.task_id}] 📄 PDF 기반 페이지 감지 -> '{pdf_target_model}' 모델로 자동 라우팅합니다.")

                    from gp_newspaper_ocr.extractor.preprocessor import preprocess_for_ocr_and_archive
                    image_vlm, image_archive, applied_angle = await asyncio.to_thread(
                        preprocess_for_ocr_and_archive, raw_image, is_digital_pdf=is_digital_pdf
                    )

                    # 2. Gemini VLM 호출 (1차 전체 지면 분석 + 경로/PDF 참고 힌트 전달)
                    path_hints_obj = parse_path_hints(file_path)
                    page_hints = {
                        "issue_date": task.issue_date or path_hints_obj.issue_date,
                        "page_num": task.page_num or path_hints_obj.page_num,
                        "issue_number": path_hints_obj.issue_number,
                    }
                    digital_hint = None
                    if probe and probe.has_digital_text and not probe.is_scanned_page and probe.extracted_text:
                        from gp_newspaper_ocr.importer.pdf_importer import is_clean_extracted_text
                        if is_clean_extracted_text(probe.extracted_text):
                            digital_hint = probe.extracted_text

                    skip_stage2_digital = bool(
                        is_digital_pdf
                        and digital_hint
                        and getattr(settings, "skip_stage2_on_clean_digital_pdf", True)
                    )
                    cache_path = self._vlm_cache_file(task, skip_stage2_digital)
                    cached_page = await asyncio.to_thread(self._load_vlm_cache, cache_path)
                    page_vlm_tokens = 0
                    if cached_page is not None:
                        page_result = cached_page
                        page_result._crop_stage2_applied = bool(
                            getattr(self.engine, "two_stage_grounding", True)
                            and getattr(self.engine, "crop_stage2", True)
                            and not skip_stage2_digital
                            and max(image_vlm.size) >= getattr(self.engine, "crop_stage2_min_dim", 1800)
                        )
                        self.log(f"[{task.task_id}] ⚡ VLM 캐시 적중 -> API 재호출 스킵")
                    else:
                        sig = inspect.signature(self.engine.analyze_page_async)
                        analyze_kwargs: Dict[str, Any] = {
                            "system_instruction": self.custom_system_instruction,
                            "max_retries": max(2, int(getattr(settings, "max_retries", 3) or 3)),
                            "page_hints": page_hints,
                            "digital_text_hint": digital_hint,
                        }
                        if "is_pdf_source" in sig.parameters:
                            analyze_kwargs["is_pdf_source"] = is_pdf_file
                        if "skip_stage2" in sig.parameters and skip_stage2_digital:
                            analyze_kwargs["skip_stage2"] = True

                        page_result = await self.engine.analyze_page_async(
                            image_vlm,
                            **analyze_kwargs,
                        )
                        await asyncio.to_thread(self._save_vlm_cache, cache_path, page_result)

                    page_result.applied_deskew_angle = float(applied_angle)

                    if cached_page is None:
                        ubm = getattr(page_result, "_usage_by_model", None) or {}
                        if ubm:
                            for m_name, mu in ubm.items():
                                c_type = "vlm_layout" if m_name == self.engine.model_name else "vlm_grounding_visual"
                                page_vlm_tokens += int(mu.get("total_tokens", 0) or 0)
                                self.db.record_usage(
                                    task_id=task.task_id,
                                    call_type=c_type,
                                    model=m_name,
                                    prompt_tokens=mu.get("prompt_tokens", 0),
                                    output_tokens=mu.get("output_tokens", 0),
                                    total_tokens=mu.get("total_tokens", 0),
                                )
                        else:
                            u = getattr(page_result, "_usage", None) or getattr(self.engine, "last_usage", None)
                            if u:
                                page_vlm_tokens += int(u.get("total_tokens", 0) or 0)
                                self.db.record_usage(
                                    task_id=task.task_id,
                                    call_type="vlm_layout",
                                    model=self.engine.model_name,
                                    prompt_tokens=u.get("prompt_tokens", 0),
                                    output_tokens=u.get("output_tokens", 0),
                                    total_tokens=u.get("total_tokens", 0),
                                )

                    # 2-0. PDF 디지털 텍스트 레이어 품질 검증 및 참고 원문 수집
                    pdf_reference_texts: Dict[str, str] = {}
                    if probe and probe.has_digital_text and not probe.is_scanned_page and file_path.suffix.lower() == ".pdf":
                        try:
                            pdf_reference_texts = await asyncio.to_thread(
                                self._extract_pdf_reference_texts_sync,
                                file_path,
                                pdf_idx,
                                page_result,
                            )
                            if skip_stage2_digital and page_result.articles:
                                filled_cnt = sum(1 for a in page_result.articles if (a.body_text or "").strip())
                                self.log(
                                    f"[{task.task_id}] 📄 디지털 PDF Stage-2 스킵: "
                                    f"텍스트 레이어 직접 추출 {filled_cnt}/{len(page_result.articles)}건"
                                )
                                if not self.engine.mock_mode:
                                    for a_idx, art in enumerate(page_result.articles):
                                        if not (art.body_text or "").strip() and art.layout_segments:
                                            try:
                                                new_art, ru = await self.engine.reocr_article_crop_async(
                                                    image_vlm,
                                                    art,
                                                    page_context=f"{page_result.masthead or ''} {page_result.page_num or 1}면",
                                                    reason="디지털 PDF 누락 구간 크롭 보완",
                                                )
                                                page_result.articles[a_idx] = new_art
                                                if ru.get("total_tokens", 0) > 0:
                                                    self.db.record_usage(
                                                        task_id=task.task_id,
                                                        call_type="vlm_precision_reocr",
                                                        model=getattr(self.engine, "reocr_model", self.engine.model_name),
                                                        prompt_tokens=ru.get("prompt_tokens", 0),
                                                        output_tokens=ru.get("output_tokens", 0),
                                                        total_tokens=ru.get("total_tokens", 0),
                                                    )
                                            except Exception:
                                                pass
                        except Exception as d_err:
                            self.log(f"[{task.task_id}] PDF 디지털 텍스트 교차 추출 건너뜀: {d_err}")

                    needs_reinspection = False
                    reinspection_reason = None
                    verification_summary = None
                    raw_page_result = page_result.model_copy(deep=True)
                    max_budget = int(getattr(settings, "max_tokens_per_page", 0) or 0)
                    run_local_verifier_first = (
                        self.enable_ai_verification
                        and not self.engine.mock_mode
                        and is_local_model(self._effective_verifier_model())
                    )

                    async def _run_precision_reocr() -> None:
                        nonlocal page_result, page_vlm_tokens, needs_reinspection, reinspection_reason
                        if self.reocr_mode == "off" or self.engine.mock_mode:
                            return
                        if max_budget > 0 and page_vlm_tokens >= max_budget:
                            needs_reinspection = True
                            reinspection_reason = reinspection_reason or (
                                f"지면당 토큰 예산 상한({max_budget:,}) 도달로 추가 재독해 생략"
                            )
                            self.log(f"[{task.task_id}] ⚠️ {reinspection_reason}")
                            return
                        try:
                            page_result, reocr_stats = await self.engine.refine_page_articles_async(
                                image_vlm,
                                page_result,
                                mode=self.reocr_mode,
                            )
                            if reocr_stats.get("suspect_count", 0) > 0:
                                self.log(
                                    f"[{task.task_id}] 1.5차 정밀 크롭 재독해 ({self.reocr_mode}): "
                                    f"대상 {reocr_stats['suspect_count']}건 중 {reocr_stats['refined_count']}건 복원"
                                )
                            ru = reocr_stats.get("usage") or {}
                            if ru.get("total_tokens", 0) > 0:
                                page_vlm_tokens += int(ru.get("total_tokens", 0) or 0)
                                self.db.record_usage(
                                    task_id=task.task_id,
                                    call_type="vlm_precision_reocr",
                                    model=getattr(self.engine, "reocr_model", self.engine.model_name),
                                    prompt_tokens=ru.get("prompt_tokens", 0),
                                    output_tokens=ru.get("output_tokens", 0),
                                    total_tokens=ru.get("total_tokens", 0),
                                )
                        except Exception as r_err:
                            self.log(f"[{task.task_id}] 정밀 크롭 재독해 경고(1차 결과 유지): {r_err}")

                    if not run_local_verifier_first:
                        await _run_precision_reocr()
                        raw_page_result = page_result.model_copy(deep=True)

                    if self.enable_ai_verification and not self.engine.mock_mode:
                        try:
                            verifier = self._get_verifier()
                            if not verifier.mock_mode:
                                is_or_ver = (
                                    getattr(verifier, "provider", None) == "openrouter"
                                    or is_openrouter_model(getattr(verifier, "model_name", ""))
                                )
                                is_ex_ver = (not is_or_ver) and (
                                    getattr(verifier, "provider", None) == "exaone"
                                    or is_exaone_model(getattr(verifier, "model_name", ""))
                                )
                                is_local_ver = is_local_model(getattr(verifier, "model_name", ""))
                                ver_label = "로컬 GPU" if is_local_ver else ("OpenRouter" if is_or_ver else "K-EXAONE")
                                if is_ex_ver:
                                    eff_val = getattr(verifier, "exaone_reasoning_effort", "low")
                                    if (not is_local_ver) and eff_val != "low":
                                        self.log(
                                            f"[{task.task_id}] ⚠️ K-EXAONE 2.5 추론 강도가 '{eff_val}'로 설정되어 "
                                            "지면 교열이 매우 느릴 수 있습니다 ('low' 설정 권장)."
                                        )
                                    self.log(
                                        f"[{task.task_id}] 2차 {ver_label} 텍스트 교열 중 (모델: {verifier.model_name}, "
                                        f"effort={'none' if is_local_ver else eff_val}, 기사 {len(page_result.articles)}건)..."
                                    )
                                else:
                                    self.log(
                                        f"[{task.task_id}] 2차 {ver_label if is_or_ver else 'AI'} 텍스트 교열 중 (모델: {verifier.model_name}, 기사 {len(page_result.articles)}건)..."
                                    )
                                batch_kwargs: Dict[str, Any] = {
                                    "reference_texts": pdf_reference_texts or None,
                                    "log_callback": lambda m, _tid=task.task_id: self.log(f"[{_tid}] {m}"),
                                }
                                v_sig = inspect.signature(verifier.verify_page_articles_batch_async)
                                if "include_captions" in v_sig.parameters:
                                    batch_kwargs["include_captions"] = True
                                if is_ex_ver and self.verifier_page_timeout_sec >= 30.0:
                                    batch_kwargs["page_deadline_sec"] = max(15.0, self.verifier_page_timeout_sec - 15.0)

                                async def _execute_verifier_page() -> None:
                                    nonlocal page_result, verification_summary, needs_reinspection, reinspection_reason, verifier

                                    async def _verify_with(v: Any) -> Any:
                                        return await asyncio.wait_for(
                                            v.verify_page_articles_batch_async(
                                                page_result,
                                                **batch_kwargs,
                                            ),
                                            timeout=self.verifier_page_timeout_sec,
                                        )

                                    try:
                                        page_result, verification_summary = await _verify_with(verifier)
                                        if is_local_model(getattr(verifier, "model_name", "")):
                                            self._record_local_success()
                                    except Exception as local_err:
                                        if not (
                                            is_local_model(getattr(verifier, "model_name", ""))
                                            and is_local_connection_error(local_err)
                                        ):
                                            raise
                                        self._record_local_failure()
                                        fb_model = self._fallback_model_usable()
                                        if not fb_model:
                                            raise
                                        self.log(
                                            f"[{task.task_id}] ⚠️ 로컬 LLM 연결 실패 -> 이 지면은 폴백 모델 {fb_model}로 교열합니다."
                                        )
                                        verifier = self._get_fallback_verifier(fb_model)
                                        page_result, verification_summary = await _verify_with(verifier)

                                    vu = getattr(verification_summary, "total_usage", None) or getattr(verifier, "last_usage", None)
                                    if vu:
                                        self.db.record_usage(
                                            task_id=task.task_id,
                                            call_type="ai_verification",
                                            model=verifier.model_name,
                                            prompt_tokens=vu.get("prompt_tokens", 0),
                                            output_tokens=vu.get("output_tokens", 0),
                                            total_tokens=vu.get("total_tokens", 0),
                                        )

                                    if (
                                        not getattr(verification_summary, "_captions_applied", False)
                                        and any((va.caption or "").strip() for va in (page_result.visual_assets or []))
                                        and hasattr(verifier, "verify_page_captions_async")
                                    ):
                                        try:
                                            page_result, cap_stats = await asyncio.wait_for(
                                                verifier.verify_page_captions_async(
                                                    page_result,
                                                    log_callback=lambda m, _tid=task.task_id: self.log(f"[{_tid}] {m}"),
                                                ),
                                                timeout=min(60.0, float(self.verifier_page_timeout_sec)),
                                            )
                                            if cap_stats and int(cap_stats.get("total_tokens", 0) or 0) > 0:
                                                self.db.record_usage(
                                                    task_id=task.task_id,
                                                    call_type="caption_verification",
                                                    model=verifier.model_name,
                                                    prompt_tokens=int(cap_stats.get("prompt_tokens", 0) or 0),
                                                    output_tokens=int(cap_stats.get("output_tokens", 0) or 0),
                                                    total_tokens=int(cap_stats.get("total_tokens", 0) or 0),
                                                )
                                        except Exception as cap_err:
                                            self.log(
                                                f"[{task.task_id}] ⚠️ 캡션 교열 생략(원본 캡션 유지): {format_exception_detail(cap_err)}"
                                            )

                                    if verification_summary.total_corrections > 0:
                                        self.log(
                                            f"[{task.task_id}] AI 교열 완료: {verification_summary.corrected_articles_count}개 기사에서 "
                                            f"{verification_summary.total_corrections}건의 OCR 오독 자동 수정됨."
                                        )
                                    flagged_reasons: List[str] = []
                                    for rep in verification_summary.articles_reports:
                                        if rep.needs_reinspection:
                                            needs_reinspection = True
                                            flagged_reasons.append(
                                                f"[{rep.article_id}] {rep.reinspection_reason or '원문 훼손 의심'}"
                                            )
                                    if flagged_reasons:
                                        reinspection_reason = " | ".join(flagged_reasons)[:600]

                                if is_ex_ver:
                                    page_sem = self._ensure_exaone_page_sem(is_local=is_local_ver)
                                    if page_sem.locked():
                                        self.log(
                                            f"[{task.task_id}] 2차 {ver_label} 교열 순번 대기 중 (선행 지면 완료 후 제한시간 계시)..."
                                        )
                                    async with page_sem:
                                        if self._stop_event.is_set():
                                            needs_reinspection = True
                                            reinspection_reason = (
                                                f"배치 중지 요청으로 2차 {ver_label} 교열 생략(1차 OCR 보존)"
                                            )
                                            self.log(f"[{task.task_id}] ⏹️ {reinspection_reason}")
                                        else:
                                            await _execute_verifier_page()
                                else:
                                    await _execute_verifier_page()
                        except asyncio.TimeoutError:
                            needs_reinspection = True
                            reinspection_reason = (
                                f"2차 AI 교열 시간 초과({int(self.verifier_page_timeout_sec)}초)로 1차 OCR 원문 보존"
                            )
                            self.log(f"[{task.task_id}] ⚠️ {reinspection_reason}")
                        except Exception as v_err:
                            err_txt = format_exception_detail(v_err)
                            needs_reinspection = True
                            reinspection_reason = f"2차 AI 교열 경고(1차 OCR 원문 유지): {err_txt}"
                            self.log(f"[{task.task_id}] ⚠️ AI 검증 경고 (원문 유지): {err_txt}")

                    if run_local_verifier_first:
                        await _run_precision_reocr()

                    # 2-2. 한자-한글 독음 자동 병기 (예: 總學生會 -> 總學生會(총학생회), 유효 문맥 독음 보존)
                    from gp_newspaper_ocr.extractor.hanja_utils import annotate_page_hanja
                    page_result = await asyncio.to_thread(annotate_page_hanja, page_result)

                    # 3. 산출물 디렉토리 결정 및 메타데이터 보정 (경로 안전 정제 + 덮어쓰기 충돌 방지)
                    if task.page_num:
                        page_result.page_num = task.page_num
                    norm_page_date = normalize_issue_date(page_result.issue_date)
                    norm_task_date = normalize_issue_date(task.issue_date)
                    page_result.issue_date = norm_page_date or norm_task_date

                    raw_date = page_result.issue_date or norm_task_date
                    if raw_date and page_result.page_num:
                        date_str = sanitize_filename(str(raw_date).replace(".", "-").replace("/", "-"), max_len=24)
                        folder_name = f"{date_str}_p{page_result.page_num:02d}"
                    else:
                        folder_name = sanitize_filename(task.task_id, max_len=60)

                    out_dir = self.output_dir / folder_name
                    existing_owner = self.db.find_task_by_output_dir(out_dir)
                    if existing_owner is not None and existing_owner.task_id != task.task_id:
                        out_dir = self.output_dir / f"{folder_name}_{sanitize_filename(task.task_id, max_len=24)}"

                    saved_info = await asyncio.to_thread(
                        save_page_assets,
                        image=image_archive,
                        page_result=page_result,
                        output_dir=out_dir,
                        padding_ratio=self.padding_ratio,
                        raw_page_result=raw_page_result,
                        verification_summary=verification_summary,
                        embedded_images=embedded_images,
                    )

                    # 5. DB 상태 완료 업데이트 (재점검 필요 시 needs_review, 정상 완료 시 이전 오류 정리)
                    final_status = "needs_review" if needs_reinspection else "completed"
                    self.db.set_task_status(
                        task.task_id,
                        status=final_status,
                        issue_date=page_result.issue_date,
                        page_num=page_result.page_num,
                        output_dir=str(out_dir),
                        error_message=reinspection_reason if needs_reinspection else None,
                        review_notes=reinspection_reason if needs_reinspection else None,
                        clear_error=(not needs_reinspection),
                    )

                    # 6. FTS5 전문 검색 인덱스 자동 갱신 (주입된 DB 경로 기준, 인스턴스 재사용)
                    try:
                        search_eng = self._get_search_engine()
                        await asyncio.to_thread(search_eng.index_page_articles, page_result, out_dir)
                    except Exception as idx_err:
                        self.log(f"[{task.task_id}] 검색 색인 갱신 경고: {idx_err}")

                    self.log(
                        f"[{task.task_id}] 완료! 기사 {saved_info['article_count']}건, "
                        f"시각자산 {saved_info['visual_asset_count']}건 저장됨 -> {out_dir.name}"
                    )
                    return True

                except Exception as e:
                    err_detail = format_exception_detail(e)
                    self.log(f"[{task.task_id}] 시도 {attempt}/{self.max_retries} 실패: {err_detail}")
                    if is_permanent_api_error(e) or attempt >= self.max_retries:
                        self.db.set_task_status(
                            task.task_id,
                            status="failed",
                            error_message=err_detail,
                            increment_retry=True,
                        )
                        return False
                    backoff = min(2 ** attempt, 30) * random.uniform(0.85, 1.15)
                    await asyncio.sleep(backoff)

            return False

    async def run_batch(
        self,
        limit: Optional[int] = None,
        auto_dedup: bool = True,
        auto_merge_continuity: bool = True,
        auto_recover_stuck: bool = True,
    ) -> Dict[str, Any]:
        """대기 중인 전체 작업을 고정 워커 풀(Queue) 동시성으로 배치 실행합니다.

        - auto_recover_stuck=True 시 비정상 종료로 멈춘 processing 작업을 자동 대기 복구합니다.
        - auto_dedup=True 시 실행 전 중복 대기 큐를 자동 정리합니다.
        - auto_merge_continuity=True 시 배치 완료 후 지면 간 연속 기사를 자동 병합합니다.
        """
        self._is_running = True
        self._stop_event.clear()

        # 로컬 LLM 상태 초기화 및 사전 점검 (모의 모드 제외, 불가 시 폴백 전환 또는 명확한 오류)
        self._force_fallback = False
        self._local_consecutive_failures = 0
        self._local_breaker_open_until = 0.0
        if self.enable_ai_verification and not self.engine.mock_mode:
            try:
                await asyncio.to_thread(self._preflight_local_llm)
            except Exception:
                self._is_running = False
                raise

        # 0. 비정상 중단(processing) 작업 자동 복구
        if auto_recover_stuck:
            stuck_n = self.db.reset_stuck_processing()
            if stuck_n > 0:
                self.log(f"⚡ [자동 복구] 이전 실행에서 멈춘 processing 작업 {stuck_n}건을 대기(pending)로 복구했습니다.")

        # 1. 자동 중복 제거 사전 수행
        if auto_dedup:
            dedup_res = self.db.deduplicate_tasks()
            del_n = dedup_res.get("deleted_count", 0)
            if del_n > 0:
                self.log(f"⚡ [자동 중복 정리] 배치 시작 전 중복 대기 작업 {del_n}건을 자동 제거했습니다.")

        pending_tasks = self.db.get_pending_tasks(limit=limit)
        total_pending = len(pending_tasks)
        self.log(f"배치 실행 시작: 처리 대상 {total_pending}건, 워커 수 {self.max_workers}")

        if self.progress_callback and total_pending > 0:
            self.progress_callback(0, total_pending, f"배치 시작 (대기 {total_pending}건)")

        queue: asyncio.Queue[TaskRecord] = asyncio.Queue()
        for t in pending_tasks:
            queue.put_nowait(t)

        semaphore = asyncio.Semaphore(self.max_workers)
        completed_counter = 0
        success_count = 0

        async def _worker() -> None:
            nonlocal completed_counter, success_count
            while not self._stop_event.is_set():
                try:
                    task_rec = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                try:
                    res = await self.process_single_task(task_rec, semaphore)
                    if res is True:
                        success_count += 1
                    completed_counter += 1
                    if self.progress_callback and total_pending > 0:
                        self.progress_callback(
                            completed_counter,
                            total_pending,
                            f"[{task_rec.task_id}] {'완료' if res else '실패'}"
                        )
                except Exception as w_err:
                    self.log(f"[{task_rec.task_id}] 워커 예외: {format_exception_detail(w_err)}")
                finally:
                    queue.task_done()

        merged_count = 0
        try:
            worker_cnt = min(self.max_workers, max(1, total_pending))
            if total_pending > 0:
                await asyncio.gather(*[_worker() for _ in range(worker_cnt)])
            self.log(f"배치 처리 완료: 성공 {success_count}/{total_pending}건")

            # 2. 배치 완료 후 지면 간 연계 기사 자동 탐색 및 병합
            if auto_merge_continuity:
                try:
                    from gp_newspaper_ocr.orchestrator.continuity import find_and_merge_continued_articles
                    merged_stories = find_and_merge_continued_articles(self.output_dir)
                    merged_count = len(merged_stories)
                    if merged_count > 0:
                        self.log(f"🔗 [자동 연계 기사 병합] 총 {merged_count}건의 지면 간 연결 기사를 자동으로 통합 생성했습니다.")
                except Exception as c_err:
                    self.log(f"연계 기사 자동 병합 중 경고: {format_exception_detail(c_err)}")

            return {
                "total": total_pending,
                "success": success_count,
                "merged_stories": merged_count,
            }
        finally:
            to_close: List[Any] = list(self._retired_verifiers)
            if self._verifier is not None:
                to_close.append(self._verifier)
            fb_verifier = getattr(self, "_fallback_verifier", None)
            if fb_verifier is not None:
                to_close.append(fb_verifier)
            for v_inst in to_close:
                if v_inst is not None and hasattr(v_inst, "aclose"):
                    try:
                        await v_inst.aclose()
                    except Exception:
                        pass
            self._retired_verifiers.clear()
            self._is_running = False
            self.log("배치 루프 종료됨.")
