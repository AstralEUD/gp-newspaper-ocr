from __future__ import annotations

import asyncio
import logging
import re
from pathlib import Path
from typing import Optional, Callable, List, Dict, Any
from PIL import Image

from gp_newspaper_ocr.config import settings
from gp_newspaper_ocr.engine.gemini_client import GeminiVisionEngine
from gp_newspaper_ocr.extractor.image_utils import save_page_assets
from gp_newspaper_ocr.orchestrator.db import CheckpointDatabase, TaskRecord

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
        enable_ai_verification: bool = True,
        log_callback: Optional[Callable[[str], None]] = None,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
    ):
        self.db = db
        self.engine = engine or GeminiVisionEngine()
        self.max_workers = max_workers or settings.max_concurrent_workers
        self.padding_ratio = padding_ratio if padding_ratio is not None else settings.padding_ratio
        self.max_retries = max_retries or settings.max_retries
        self.enable_ai_verification = enable_ai_verification
        self.log_callback = log_callback
        self.progress_callback = progress_callback

        self._is_running = False
        self._stop_event = asyncio.Event()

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
                    # 1. 이미지 로드 및 전처리 분리 (VLM용 가독성 최적화 vs 아카이브 자산 크롭용 순수 원본)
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

                        probe, raw_image = probe_pdf_page(file_path, page_idx=pdf_idx, scale=3.0)
                        embedded_images = probe.embedded_images
                        if probe.has_digital_text:
                            self.log(f"[{task.task_id}] PDF 디지털 텍스트 레이어 감지됨 ({probe.char_count}자)")
                        if probe.is_scanned_page:
                            self.log(f"[{task.task_id}] 스캔 아카이브 PDF 감지: 원본 고해상도 스캔 스트림 직접 추출 적용")
                        elif embedded_images:
                            self.log(f"[{task.task_id}] PDF 내부 원본 임베드 이미지 {len(embedded_images)}건 자동 감지")
                    else:
                        with Image.open(file_path) as img:
                            raw_image = img.convert("RGB")

                    from gp_newspaper_ocr.extractor.preprocessor import preprocess_for_ocr_and_archive
                    # image_vlm: 수평 보정 + 비침 감쇠 + 대비 향상 (Gemini 인식 최적화)
                    # image_archive: 수평 보정만 적용된 순수 원본 (사진/자산 크롭 시 색조/대비 왜곡 방지)
                    image_vlm, image_archive, applied_angle = preprocess_for_ocr_and_archive(raw_image)

                    # 2. Gemini VLM 호출
                    page_result = await self.engine.analyze_page_async(image_vlm)
                    raw_page_result = page_result.model_copy(deep=True)

                    u = getattr(page_result, "_usage", None) or getattr(self.engine, "last_usage", None)
                    if u:
                        self.db.record_usage(
                            task_id=task.task_id,
                            call_type="vlm_layout",
                            model=self.engine.model_name,
                            prompt_tokens=u.get("prompt_tokens", 0),
                            output_tokens=u.get("output_tokens", 0),
                            total_tokens=u.get("total_tokens", 0),
                        )

                    # 2-0. PDF 디지털 텍스트 레이어가 존재하는 경우 기사 영역 교차 검증
                    if probe and probe.has_digital_text and file_path.suffix.lower() == ".pdf":
                        try:
                            import pypdfium2 as pdfium
                            from gp_newspaper_ocr.importer.pdf_importer import extract_pdf_box_text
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
                                            if len(dig_full) > 20 and len(art.body_text or "") < 10:
                                                art.body_text = dig_full
                        except Exception as d_err:
                            self.log(f"[{task.task_id}] PDF 디지털 텍스트 교차 추출 건너뜀: {d_err}")

                    # 2-1. AI 사후 검증 및 오탈자/오독 자동 교열
                    needs_reinspection = False
                    reinspection_reason = None
                    verification_summary = None

                    if self.enable_ai_verification and not self.engine.mock_mode:
                        try:
                            from gp_newspaper_ocr.engine.verifier import AITextVerifier
                            verifier_model = "mock" if self.engine.mock_mode else settings.verifier_model
                            verifier = AITextVerifier(
                                api_key=self.engine.api_key,
                                model_name=verifier_model,
                            )
                            self.log(f"[{task.task_id}] AI 텍스트 검증 및 오독 일괄 교정 중 (Batch Verification)...")
                            page_result, verification_summary = await verifier.verify_page_articles_batch_async(page_result)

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

                            if verification_summary.total_corrections > 0:
                                self.log(
                                    f"[{task.task_id}] AI 교열 완료: {verification_summary.corrected_articles_count}개 기사에서 "
                                    f"{verification_summary.total_corrections}건의 OCR 오독 자동 수정됨."
                                )
                            for rep in verification_summary.articles_reports:
                                if rep.needs_reinspection:
                                    needs_reinspection = True
                                    reinspection_reason = rep.reinspection_reason or "원문 훼손 의심"
                                    break
                        except Exception as v_err:
                            self.log(f"[{task.task_id}] AI 검증 경고 (원문 유지): {v_err}")

                    # 2-2. 한자-한글 독음 자동 병기 (예: 總學生會 -> 總學生會(총학생회))
                    from gp_newspaper_ocr.extractor.hanja_utils import annotate_page_hanja
                    page_result = annotate_page_hanja(page_result)

                    # 3. 산출물 디렉토리 결정 및 메타데이터 보정
                    if task.page_num:
                        page_result.page_num = task.page_num
                    if not page_result.issue_date and task.issue_date:
                        page_result.issue_date = task.issue_date

                    folder_name = task.task_id
                    if page_result.issue_date and page_result.page_num:
                        date_str = page_result.issue_date.replace(".", "-").replace("/", "-")
                        folder_name = f"{date_str}_p{page_result.page_num:02d}"
                    elif task.issue_date and page_result.page_num:
                        date_str = task.issue_date.replace(".", "-").replace("/", "-")
                        folder_name = f"{date_str}_p{page_result.page_num:02d}"
                    else:
                        folder_name = task.task_id

                    out_dir = settings.dataset_output_dir / folder_name

                    try:
                        saved_info = save_page_assets(
                            image=image_archive,
                            page_result=page_result,
                            output_dir=out_dir,
                            padding_ratio=self.padding_ratio,
                            raw_page_result=raw_page_result,
                            verification_summary=verification_summary,
                            embedded_images=embedded_images,
                        )
                    except TypeError as t_err:
                        if "embedded_images" in str(t_err):
                            try:
                                import importlib
                                import gp_newspaper_ocr.extractor.image_utils as _iu_reload
                                importlib.reload(_iu_reload)
                                saved_info = _iu_reload.save_page_assets(
                                    image=image_archive,
                                    page_result=page_result,
                                    output_dir=out_dir,
                                    padding_ratio=self.padding_ratio,
                                    raw_page_result=raw_page_result,
                                    verification_summary=verification_summary,
                                    embedded_images=embedded_images,
                                )
                            except Exception:
                                # 메모리에 구버전 함수가 캐시되어 있는 경우 embedded_images 제외 호출 폴백
                                saved_info = save_page_assets(
                                    image=image_archive,
                                    page_result=page_result,
                                    output_dir=out_dir,
                                    padding_ratio=self.padding_ratio,
                                    raw_page_result=raw_page_result,
                                    verification_summary=verification_summary,
                                )
                        else:
                            raise

                    # 5. DB 상태 완료 업데이트 (재점검 필요 시 needs_review)
                    final_status = "needs_review" if needs_reinspection else "completed"
                    self.db.set_task_status(
                        task.task_id,
                        status=final_status,
                        issue_date=page_result.issue_date,
                        page_num=page_result.page_num,
                        output_dir=str(out_dir),
                        error_message=reinspection_reason if needs_reinspection else None,
                        review_notes=reinspection_reason if needs_reinspection else None,
                    )

                    # 6. FTS5 전문 검색 인덱스 자동 갱신
                    try:
                        from gp_newspaper_ocr.search.search_engine import ArticleSearchEngine
                        search_eng = ArticleSearchEngine(settings.checkpoint_db_path)
                        search_eng.index_page_articles(page_result, out_dir)
                    except Exception:
                        pass

                    self.log(
                        f"[{task.task_id}] 완료! 기사 {saved_info['article_count']}건, "
                        f"시각자산 {saved_info['visual_asset_count']}건 저장됨 -> {out_dir.name}"
                    )
                    return True

                except Exception as e:
                    self.log(f"[{task.task_id}] 시도 {attempt}/{self.max_retries} 실패: {e}")
                    if attempt < self.max_retries:
                        backoff = 2 ** attempt
                        await asyncio.sleep(backoff)
                    else:
                        self.db.set_task_status(
                            task.task_id,
                            status="failed",
                            error_message=str(e),
                            increment_retry=True,
                        )
                        return False

            return False

    async def run_batch(
        self,
        limit: Optional[int] = None,
        auto_dedup: bool = True,
        auto_merge_continuity: bool = True,
    ) -> Dict[str, Any]:
        """대기 중인 전체 작업을 지정된 동시성으로 배치 실행합니다.
        
        - auto_dedup=True 시 실행 전 중복 대기 큐를 자동 정리합니다.
        - auto_merge_continuity=True 시 배치 완료 후 지면 간 연속 기사를 자동 병합합니다.
        """
        self._is_running = True
        self._stop_event.clear()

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

        semaphore = asyncio.Semaphore(self.max_workers)
        completed_counter = 0

        async def _wrap_task(task_rec: TaskRecord):
            nonlocal completed_counter
            res = await self.process_single_task(task_rec, semaphore)
            completed_counter += 1
            if self.progress_callback and total_pending > 0:
                self.progress_callback(
                    completed_counter,
                    total_pending,
                    f"[{task_rec.task_id}] {'완료' if res else '실패'}"
                )
            return res

        tasks = [_wrap_task(task) for task in pending_tasks]

        merged_count = 0
        success_count = 0
        try:
            results = await asyncio.gather(*tasks, return_exceptions=True)
            success_count = sum(1 for r in results if r is True)
            self.log(f"배치 처리 완료: 성공 {success_count}/{total_pending}건")

            # 2. 배치 완료 후 지면 간 연계 기사 자동 탐색 및 병합
            if auto_merge_continuity:
                try:
                    from gp_newspaper_ocr.orchestrator.continuity import find_and_merge_continued_articles
                    merged_stories = find_and_merge_continued_articles(settings.dataset_output_dir)
                    merged_count = len(merged_stories)
                    if merged_count > 0:
                        self.log(f"🔗 [자동 연계 기사 병합] 총 {merged_count}건의 지면 간 연결 기사를 자동으로 통합 생성했습니다.")
                except Exception as c_err:
                    self.log(f"연계 기사 자동 병합 중 경고: {c_err}")

            return {
                "total": total_pending,
                "success": success_count,
                "merged_stories": merged_count,
            }
        finally:
            self._is_running = False
            self.log("배치 루프 종료됨.")
