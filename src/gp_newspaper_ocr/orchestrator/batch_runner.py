from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Optional, Callable, List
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
        log_callback: Optional[Callable[[str], None]] = None,
    ):
        self.db = db
        self.engine = engine or GeminiVisionEngine()
        self.max_workers = max_workers or settings.max_concurrent_workers
        self.padding_ratio = padding_ratio if padding_ratio is not None else settings.padding_ratio
        self.max_retries = max_retries or settings.max_retries
        self.log_callback = log_callback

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
                    # 1. 이미지 로드
                    image = Image.open(file_path)

                    # 2. Gemini VLM 호출
                    page_result = await self.engine.analyze_page_async(image)

                    # 3. 산출물 디렉토리 결정
                    folder_name = task.task_id
                    if page_result.issue_date and page_result.page_num:
                        # 예: 1988-03-01_p02
                        date_str = page_result.issue_date.replace(".", "-").replace("/", "-")
                        folder_name = f"{date_str}_p{page_result.page_num:02d}"

                    out_dir = settings.dataset_output_dir / folder_name

                    # 4. 자산 분리 크롭 및 파일 저장
                    saved_info = save_page_assets(
                        image=image,
                        page_result=page_result,
                        output_dir=out_dir,
                        padding_ratio=self.padding_ratio,
                    )

                    # 5. DB 상태 완료 업데이트
                    self.db.set_task_status(
                        task.task_id,
                        status="completed",
                        issue_date=page_result.issue_date,
                        page_num=page_result.page_num,
                        output_dir=str(out_dir),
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

    async def run_batch(self, limit: Optional[int] = None) -> None:
        """대기 중인 전체 작업을 지정된 동시성으로 배치 실행합니다."""
        self._is_running = True
        self._stop_event.clear()

        pending_tasks = self.db.get_pending_tasks(limit=limit)
        total_pending = len(pending_tasks)
        self.log(f"배치 실행 시작: 처리 대상 {total_pending}건, 워커 수 {self.max_workers}")

        semaphore = asyncio.Semaphore(self.max_workers)
        tasks = [
            self.process_single_task(task, semaphore)
            for task in pending_tasks
        ]

        try:
            await asyncio.gather(*tasks, return_exceptions=True)
        finally:
            self._is_running = False
            self.log("배치 루프 종료됨.")
