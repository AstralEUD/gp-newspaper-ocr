from __future__ import annotations

import asyncio
import gc
import hashlib
import json
import logging
import multiprocessing
import os
import re
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Any, Callable, Coroutine, Dict, List, Optional, Tuple, TypeVar, Union

from PIL import Image

from gp_newspaper_ocr.config import settings
from gp_newspaper_ocr.engine.verifier import (
    ArticleVerificationReport,
    PageVerificationSummary,
)
from gp_newspaper_ocr.extractor.image_utils import sanitize_filename, save_page_assets
from gp_newspaper_ocr.extractor.preprocessor import (
    _estimate_border_fill_color,
    preprocess_for_ocr_and_archive,
)
from gp_newspaper_ocr.models.schemas import Article, PageLayoutResult, normalize_issue_date
from gp_newspaper_ocr.orchestrator.batch_runner import BatchOrchestrator
from gp_newspaper_ocr.orchestrator.continuity import find_and_merge_continued_articles
from gp_newspaper_ocr.orchestrator.db import TaskRecord, make_task_id, parse_path_hints
from gp_newspaper_ocr.v2.client_pool import DualVLLMLoadBalancer
from gp_newspaper_ocr.v2.config_v2 import StageModelSpec, V2ProfileConfig, get_v2_profile
from gp_newspaper_ocr.v2.providers import get_cloud_provider
from gp_newspaper_ocr.v2.som_renderer import (
    group_articles_and_reading_order,
    render_som_overlay,
    save_stage1_crops,
)
from gp_newspaper_ocr.v2.stage1_layout import (
    PPDocLayoutV4Detector,
    VISUAL_CANDIDATE_LABELS,
    V2Stage1AResult,
    refine_visual_assets_with_vlm,
)
from gp_newspaper_ocr.v2.stage2_ocr import (
    load_normalized_crops_manifest,
    resolve_crop_image_path,
    run_stage2a_draft_for_page,
    run_stage2b_precision_for_page,
)
from gp_newspaper_ocr.v2.stage3_verifier import run_stage3_visual_verification_for_page
from gp_newspaper_ocr.v2.vllm_controller import VLLMPhaseLifecycleManager

logger = logging.getLogger(__name__)

# 테스트에서 `pipeline_runner.PPDocLayoutV4Detector`가 monkeypatch되었는지 판별하기 위한 원본 참조입니다.
_ORIGINAL_PPDOCLAYOUT_DETECTOR = PPDocLayoutV4Detector

_T = TypeVar("_T")

_VALID_PHASES = ("1a", "1b", "2a", "2b", "3")
_PHASE_TO_DB_MARKER = {
    "1a": "pending",
    "1b": "stage1a_done",
    "2a": "stage1b_done",
    "2b": "stage2a_done",
    "3": "stage2b_done",
}


def _run_async_sync(coro: Coroutine[Any, Any, _T]) -> _T:
    """Run an async coroutine from synchronous code, safely handling active event loops."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    result_box: List[_T] = []
    err_box: List[BaseException] = []

    def _runner() -> None:
        try:
            result_box.append(asyncio.run(coro))
        except BaseException as exc:
            err_box.append(exc)

    worker = threading.Thread(target=_runner, daemon=True)
    worker.start()
    worker.join()
    if err_box:
        raise err_box[0]
    return result_box[0]


def _parse_endpoints(endpoints: Optional[Any]) -> Optional[List[str]]:
    if endpoints is None:
        return None
    if isinstance(endpoints, str):
        parts = [p.strip() for p in endpoints.split(",") if p.strip()]
        return parts or None
    if isinstance(endpoints, (list, tuple)):
        parts = [str(p).strip() for p in endpoints if str(p).strip()]
        return parts or None
    return None


def _open_rgb_sync(path: Path) -> Image.Image:
    """Open an image file and return an RGB copy while immediately closing the file handle."""
    with Image.open(path) as im:
        return im.convert("RGB")


def _release_torch_cache() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception as exc:  # noqa: BLE001
        logger.debug("[V2 Phase 1A] torch 캐시 해제 생략: %s", exc)


def _nvidia_smi_reports_gpu() -> bool:
    """torch를 초기화하지 않고 nvidia-smi로 GPU 존재 여부만 확인합니다."""
    try:
        res = subprocess.run(
            ["nvidia-smi", "-L"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
        )
        if res.returncode != 0:
            return False
        return any(line.strip().startswith("GPU ") for line in res.stdout.splitlines())
    except Exception as exc:  # noqa: BLE001
        logger.debug("[V2 Phase 1A] nvidia-smi GPU 감지 실패: %s", exc)
        return False


def _layout_detect_worker(
    model_id: str,
    image_paths: List[str],
    stage1a_paths: List[str],
    error_paths: List[str],
) -> None:
    """spawn 서브프로세스에서 PP-DocLayoutV4 추론을 일괄 수행하고 결과를 파일로 기록합니다."""
    from gp_newspaper_ocr.v2.stage1_layout import PPDocLayoutV4Detector

    detector = PPDocLayoutV4Detector(model_id=model_id, mock_mode=False)
    for image_path, stage1a_path, error_path in zip(image_paths, stage1a_paths, error_paths):
        try:
            image = _open_rgb_sync(Path(image_path))
            try:
                result = detector.detect(image)
            finally:
                image.close()
            Path(stage1a_path).write_text(result.model_dump_json(indent=2), encoding="utf-8")
        except Exception as exc:  # noqa: BLE001
            try:
                Path(error_path).write_text(f"{type(exc).__name__}: {exc}", encoding="utf-8")
            except OSError as write_exc:
                logger.warning("[V2 Phase 1A] 서브프로세스 오류 기록 실패: %s", write_exc)


def _run_layout_detection_subprocess(
    model_id: str,
    image_paths: List[str],
    stage1a_paths: List[str],
    error_paths: List[str],
    timeout_sec: float,
) -> int:
    """레이아웃 검출용 spawn 서브프로세스를 실행하고 종료 코드를 반환합니다."""
    ctx = multiprocessing.get_context("spawn")
    proc = ctx.Process(
        target=_layout_detect_worker,
        args=(model_id, image_paths, stage1a_paths, error_paths),
        daemon=False,
    )
    proc.start()
    proc.join(timeout=max(60.0, float(timeout_sec)))
    if proc.is_alive():
        proc.terminate()
        proc.join(timeout=10)
        if proc.is_alive() and hasattr(proc, "kill"):
            proc.kill()
            proc.join(timeout=5)
        return -9
    return int(proc.exitcode if proc.exitcode is not None else -1)


class V2SequentialBatchOrchestrator:
    """
    Sequential phase batch orchestrator for dual-GPU (2x H100) v2 pipeline:
    1a (PP-DocLayoutV4 + visual refinement) -> 1b (SoM + grouping + crops)
    -> 2a (PaddleOCR-VL-1.8 draft) -> 2b (Qwen4-35B-A3B / Qwen3.8-27B precision OCR)
    -> 3 (EXAONE-4.5-33B / HyperCLOVAX visual verification + asset export + FTS5 index).
    Strictly unloads the previous phase's vLLM server before loading the next model.
    """

    def __init__(
        self,
        db: Any,
        profile_name: str = "v2-100k",
        provider_name: str = "runpod",
        endpoints: Optional[Any] = None,
        external_managed: bool = False,
        commercial_license: bool = False,
        auto_stop: bool = True,
        staging_root: Optional[Path] = None,
        output_dir: Optional[Path] = None,
        mock_mode: bool = False,
        real_stage1a: bool = False,
        log_callback: Optional[Callable[[str], None]] = None,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
        default_phase: str = "all",
        provider: Optional[Any] = None,
    ) -> None:
        self.db = db
        self.profile_name = profile_name
        self.commercial_license = bool(commercial_license)
        self.profile: V2ProfileConfig = get_v2_profile(
            profile_name,
            commercial_license=self.commercial_license,
        )
        self.commercial_license = self.commercial_license or bool(self.profile.commercial_safe)
        self.provider_name = provider_name
        if provider is not None:
            self.provider = provider
        elif (provider_name or "local").strip().lower() == "local":
            self.provider = get_cloud_provider("local")
        else:
            norm_prov = (provider_name or "runpod").strip().lower()
            raw_ws = getattr(settings, "v2_remote_workspace_dir", "/workspace/gp-newspaper-ocr")
            prov_kwargs: Dict[str, Any] = {
                "execution_mode": getattr(settings, "v2_execution_mode", "on_pod"),
                "ssh_host": getattr(settings, "v2_remote_host", "") or None,
                "ssh_port": int(getattr(settings, "v2_remote_port", 22) or 22),
                "ssh_user": getattr(settings, "v2_remote_user", "root") or "root",
                "ssh_key_path": getattr(settings, "v2_remote_ssh_key", "") or None,
            }
            if not (
                norm_prov in {"colab", "google_colab", "google-colab"}
                and raw_ws == "/workspace/gp-newspaper-ocr"
            ):
                prov_kwargs["workspace_dir"] = raw_ws
            if norm_prov == "runpod" and getattr(settings, "v2_runpod_pod_id", ""):
                prov_kwargs["pod_id"] = settings.v2_runpod_pod_id
            elif norm_prov == "vastai" and getattr(settings, "v2_vast_instance_id", ""):
                prov_kwargs["instance_id"] = settings.v2_vast_instance_id
            elif norm_prov == "thunder" and getattr(settings, "v2_thunder_instance_id", ""):
                prov_kwargs["instance_id"] = settings.v2_thunder_instance_id
            elif norm_prov in {"colab", "google_colab", "google-colab"}:
                if getattr(settings, "v2_colab_session", ""):
                    prov_kwargs["session_name"] = settings.v2_colab_session
                if getattr(settings, "v2_colab_gpu", ""):
                    prov_kwargs["gpu_type"] = settings.v2_colab_gpu
            self.provider = get_cloud_provider(norm_prov, **prov_kwargs)

        norm_default_phase = (default_phase or "all").strip().lower()
        if norm_default_phase != "all" and norm_default_phase not in _VALID_PHASES:
            raise ValueError(
                f"Unsupported default_phase: {default_phase!r}. Must be one of ('all', '1a', '1b', '2a', '2b', '3')."
            )
        self.default_phase = norm_default_phase

        exec_mode = str(getattr(self.provider, "execution_mode", "") or "").strip().lower()
        self.external_managed = bool(external_managed) or (exec_mode == "remote_tunnel")

        is_single_gpu = any(sp.parallel_mode == "single" for sp in self.profile.stages.values())
        default_ports: Tuple[int, ...] = (8000,) if is_single_gpu else (8000, 8001)
        default_dual_eps = ["http://127.0.0.1:8000/v1", "http://127.0.0.1:8001/v1"]

        parsed_endpoints = _parse_endpoints(endpoints)
        if parsed_endpoints is None and self.external_managed:
            env_eps = _parse_endpoints(getattr(settings, "v2_vllm_endpoints", ""))
            if env_eps and env_eps != default_dual_eps:
                parsed_endpoints = env_eps
            elif hasattr(self.provider, "resolve_endpoints"):
                parsed_endpoints = list(self.provider.resolve_endpoints(ports=default_ports))
            else:
                parsed_endpoints = env_eps
        self.endpoints = parsed_endpoints
        self.auto_stop = bool(auto_stop)
        self.mock_mode = bool(mock_mode)
        self.real_stage1a = bool(real_stage1a)

        self.output_dir = (
            Path(output_dir)
            if output_dir is not None
            else Path(getattr(settings, "dataset_output_dir", "./output_dataset"))
        )
        self.staging_root = (
            Path(staging_root)
            if staging_root is not None
            else Path(getattr(settings, "v2_staging_dir", self.output_dir / ".v2_staging"))
        )
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.staging_root.mkdir(parents=True, exist_ok=True)

        self.log_callback = log_callback
        self.progress_callback = progress_callback

        hf_home = os.getenv("HF_HOME") or (
            str(self.provider.resolve_workspace_paths()["hf_cache"])
            if self.provider_name != "local"
            else None
        )
        daemon_url: Optional[str] = None
        if getattr(self.provider, "execution_mode", "") == "remote_tunnel":
            offset = int(getattr(self.provider, "tunnel_port_offset", 10000))
            daemon_url = f"http://127.0.0.1:{8090 + offset}"
        self.vllm_manager = VLLMPhaseLifecycleManager(
            endpoints=self.endpoints,
            external_managed=self.external_managed,
            mock_mode=self.mock_mode,
            hf_home=hf_home,
            daemon_url=daemon_url,
            startup_timeout_sec=float(os.getenv("V2_VLLM_STARTUP_TIMEOUT_SEC", "900")),
        )
        self._search_engine: Optional[Any] = None
        self._fallback_v2_phase: Dict[str, str] = {}
        self._fallback_staging_dirs: Dict[str, str] = {}
        self._is_running: bool = False
        self._stop_event = threading.Event()
        self._active_tasks: set[asyncio.Task] = set()

    @property
    def is_running(self) -> bool:
        return self._is_running

    def stop(self) -> None:
        """v2 배치 작업의 안전한 중지를 요청하고 실행 중인 워커 태스크를 취소합니다."""
        self._is_running = False
        self._stop_event.set()
        for task in list(self._active_tasks):
            if task.done():
                continue
            try:
                loop = task.get_loop()
                loop.call_soon_threadsafe(task.cancel)
            except RuntimeError:
                task.cancel()
        self.log("v2 배치 중지 요청 수신 (진행 중 워커 취소 및 정리)")

    def reset_stop(self) -> None:
        """중지 요청 플래그를 해제해 다음 배치 실행이 정상 진행되도록 합니다."""
        self._stop_event.clear()

    def log(self, message: str) -> None:
        logger.info(message)
        if self.log_callback:
            self.log_callback(message)

    def _get_search_engine(self) -> Optional[Any]:
        if self._search_engine is None:
            db_path = getattr(self.db, "db_path", None)
            if db_path is None:
                return None
            from gp_newspaper_ocr.search.search_engine import ArticleSearchEngine

            self._search_engine = ArticleSearchEngine(db_path)
        return self._search_engine

    def _record_usage_safe(
        self,
        task_id: str,
        call_type: str,
        model: str,
        usage: Optional[Dict[str, int]],
    ) -> None:
        if not usage or not hasattr(self.db, "record_usage"):
            return
        total = int(usage.get("total_tokens", 0) or 0)
        prompt = int(usage.get("prompt_tokens", 0) or 0)
        output = int(usage.get("output_tokens", 0) or 0)
        if total == 0 and prompt == 0 and output == 0:
            return
        try:
            self.db.record_usage(
                task_id=task_id,
                call_type=call_type,
                model=model,
                prompt_tokens=prompt,
                output_tokens=output,
                total_tokens=total or (prompt + output),
            )
        except Exception as exc:
            logger.debug("[V2] Failed to record usage for %s: %s", task_id, exc)

    def _get_staging_dir(self, task_or_id: Union[TaskRecord, str]) -> Path:
        if isinstance(task_or_id, str):
            task_id = task_or_id
            db_task = self.db.get_task(task_id) if hasattr(self.db, "get_task") else None
            existing = (
                getattr(db_task, "v2_staging_dir", None) if db_task is not None else None
            ) or self._fallback_staging_dirs.get(task_id)
        else:
            task_id = task_or_id.task_id
            existing = getattr(task_or_id, "v2_staging_dir", None) or self._fallback_staging_dirs.get(task_id)

        if existing:
            p = Path(existing)
            p.mkdir(parents=True, exist_ok=True)
            return p

        safe = sanitize_filename(task_id, max_len=70)
        if len(task_id) > 70 or safe != task_id:
            digest = hashlib.sha1(task_id.encode("utf-8")).hexdigest()[:8]
            dir_name = f"{safe}_{digest}"
        else:
            dir_name = safe
        p = self.staging_root / dir_name
        p.mkdir(parents=True, exist_ok=True)
        return p

    async def _run_bounded_phase_workers(
        self,
        items: List[Any],
        process_fn: Callable[[int, Any], Coroutine[Any, Any, Optional[bool]]],
        stats: Dict[str, int],
        max_workers: int = 4,
    ) -> None:
        if not items or self._stop_event.is_set():
            return
        queue: asyncio.Queue[Tuple[int, Any]] = asyncio.Queue()
        for idx, item in enumerate(items, start=1):
            queue.put_nowait((idx, item))

        async def _worker() -> None:
            while not self._stop_event.is_set():
                try:
                    idx, item = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                try:
                    outcome = await process_fn(idx, item)
                    if outcome is True:
                        stats["succeeded"] += 1
                    elif outcome is False:
                        stats["failed"] += 1
                finally:
                    queue.task_done()

        worker_cnt = min(max(1, int(max_workers)), len(items))
        worker_tasks = [asyncio.create_task(_worker()) for _ in range(worker_cnt)]
        self._active_tasks.update(worker_tasks)
        try:
            await asyncio.gather(*worker_tasks)
        except asyncio.CancelledError:
            for task in worker_tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*worker_tasks, return_exceptions=True)
            if not self._stop_event.is_set():
                raise
        finally:
            self._active_tasks.difference_update(worker_tasks)

    def _get_tasks_for_phase(self, phase: str, limit: Optional[int] = None) -> List[TaskRecord]:
        if hasattr(self.db, "get_tasks_for_v2_phase"):
            return list(self.db.get_tasks_for_v2_phase(phase, limit=limit))

        # Graceful fallback for unit tests using a minimal/mock DB without v2 methods
        if phase == "1a":
            tasks = list(self.db.get_pending_tasks(limit=limit))
            return [
                t
                for t in tasks
                if self._fallback_v2_phase.get(t.task_id, "pending") == "pending"
            ]

        expected_marker = _PHASE_TO_DB_MARKER.get(phase, "")
        all_tasks = list(self.db.get_all_tasks(limit=5000))
        matched: List[TaskRecord] = []
        for t in all_tasks:
            cur_phase = self._fallback_v2_phase.get(t.task_id)
            if cur_phase is None:
                st_dir = self._get_staging_dir(t)
                if (st_dir / "stage3_verified_page.json").is_file():
                    cur_phase = "completed"
                elif (st_dir / "stage2b_page_result.json").is_file():
                    cur_phase = "stage2b_done"
                elif (st_dir / "stage2a_draft.json").is_file():
                    cur_phase = "stage2a_done"
                elif (st_dir / "stage1b_layout.json").is_file():
                    cur_phase = "stage1b_done"
                elif (st_dir / "stage1a.json").is_file():
                    cur_phase = "stage1a_done"
                else:
                    cur_phase = "pending"
            if cur_phase == expected_marker:
                matched.append(t)
                if limit is not None and len(matched) >= limit:
                    break
        return matched

    def _set_v2_phase_status(self, task_id: str, v2_phase: str, staging_dir: Path) -> None:
        self._fallback_v2_phase[task_id] = v2_phase
        self._fallback_staging_dirs[task_id] = str(staging_dir)
        if hasattr(self.db, "set_v2_phase_status"):
            self.db.set_v2_phase_status(task_id, v2_phase, str(staging_dir))

    async def _load_and_preprocess(
        self,
        task: TaskRecord,
        staging_dir: Path,
    ) -> Tuple[Image.Image, Image.Image, float, Dict[str, Any], Optional[List[Any]]]:
        """
        Load PDF/TIFF/JPG/PNG for a task, run deskew + VLM/archive preprocessing,
        and cache `deskewed_vlm.jpg`, `deskewed_archive.jpg`, and `preprocess_meta.json`
        under `staging_dir`.
        """
        staging_dir.mkdir(parents=True, exist_ok=True)
        vlm_cache = staging_dir / "deskewed_vlm.jpg"
        arch_cache = staging_dir / "deskewed_archive.jpg"
        meta_cache = staging_dir / "preprocess_meta.json"

        if vlm_cache.is_file() and arch_cache.is_file() and meta_cache.is_file():
            meta = json.loads(meta_cache.read_text(encoding="utf-8"))
            vlm_img = await asyncio.to_thread(_open_rgb_sync, vlm_cache)
            arch_img = await asyncio.to_thread(_open_rgb_sync, arch_cache)
            cached_embedded: Optional[List[Any]] = None
            if "has_embedded_images" in meta and not meta.get("has_embedded_images"):
                # 임베디드 이미지가 없는 PDF는 Phase 3에서 재프로빙하지 않도록 빈 리스트를 반환합니다.
                cached_embedded = []
            return (
                vlm_img,
                arch_img,
                float(meta.get("applied_deskew_angle", 0.0)),
                meta,
                cached_embedded,
            )

        file_path = Path(task.file_path)
        if not file_path.is_file():
            raise FileNotFoundError(f"입력 파일을 찾을 수 없습니다: {task.file_path}")

        probe, embedded_images, raw_image, pdf_idx = await asyncio.to_thread(
            BatchOrchestrator._load_page_inputs_sync,
            file_path,
            task,
        )
        if raw_image is None:
            raise RuntimeError(f"이미지를 디코딩할 수 없습니다: {task.file_path}")

        is_pdf = file_path.suffix.lower() == ".pdf"
        is_digital_pdf = bool(is_pdf and probe is not None and not probe.is_scanned_page)

        image_vlm, image_archive, applied_angle = await asyncio.to_thread(
            preprocess_for_ocr_and_archive,
            raw_image,
            is_digital_pdf=is_digital_pdf,
        )
        if raw_image is not image_vlm and raw_image is not image_archive:
            raw_image.close()

        path_hints_obj = parse_path_hints(file_path)
        issue_num_val = (
            f"제{path_hints_obj.issue_number}호"
            if path_hints_obj.issue_number is not None
            else None
        )
        page_hints = {
            "issue_date": task.issue_date or path_hints_obj.issue_date,
            "page_num": task.page_num or path_hints_obj.page_num,
            "issue_number": issue_num_val,
        }
        digital_hint = None
        if probe and probe.has_digital_text and not probe.is_scanned_page and probe.extracted_text:
            from gp_newspaper_ocr.importer.pdf_importer import is_clean_extracted_text

            if is_clean_extracted_text(probe.extracted_text):
                digital_hint = probe.extracted_text

        meta = {
            "applied_deskew_angle": float(applied_angle),
            "is_pdf": is_pdf,
            "is_digital_pdf": is_digital_pdf,
            "pdf_idx": int(pdf_idx),
            "page_hints": page_hints,
            "digital_text_hint": digital_hint,
            "has_embedded_images": bool(embedded_images),
        }

        def _save_cached() -> None:
            image_vlm.convert("RGB").save(vlm_cache, format="JPEG", quality=95)
            image_archive.convert("RGB").save(arch_cache, format="JPEG", quality=95)
            meta_cache.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

        await asyncio.to_thread(_save_cached)
        return image_vlm, image_archive, float(applied_angle), meta, embedded_images

    def _should_isolate_layout_detection(self) -> bool:
        """Phase 1A 레이아웃 검출을 spawn 서브프로세스로 격리해야 하는지 판정합니다.

        실제 CUDA 환경에서 기본 detector를 쓸 때만 격리하며, mock_mode/환경변수 비활성/
        detector monkeypatch/GPU 미감지 상황에서는 기존 in-process 경로를 그대로 사용합니다.
        """
        if self.mock_mode:
            return False
        if os.environ.get("V2_LAYOUT_SUBPROCESS", "1") == "0":
            return False
        if PPDocLayoutV4Detector is not _ORIGINAL_PPDOCLAYOUT_DETECTOR:
            return False
        return _nvidia_smi_reports_gpu()

    async def _run_phase_1a(self, tasks: List[TaskRecord]) -> Dict[str, int]:
        stats = {"total": len(tasks), "succeeded": 0, "failed": 0}
        if not tasks or self._stop_event.is_set():
            return stats

        layout_spec: StageModelSpec = self.profile.get_stage("stage1a_layout")
        visual_spec: StageModelSpec = self.profile.get_stage("stage1a_visual")
        detector_mock = bool(self.mock_mode and not self.real_stage1a)
        isolate_layout = self._should_isolate_layout_detection()

        self.log(
            f"[V2 Phase 1A] 레이아웃 검출 시작 ({len(tasks)}건, 모델={layout_spec.repo_id}, "
            f"mock={detector_mock}, isolated={isolate_layout})"
        )
        detector: Optional[PPDocLayoutV4Detector] = None

        prepared: List[Tuple[TaskRecord, Path, V2Stage1AResult]] = []
        try:
            if isolate_layout:
                # 메인 프로세스는 CPU 전처리만 수행하고, PP-DocLayoutV4 추론은 spawn 서브프로세스에서
                # 일괄 처리해 PyTorch CUDA 컨텍스트가 메인에 잔류하지 않도록 격리합니다.
                pending: List[Tuple[int, TaskRecord, Path, Path, Path]] = []
                for idx, task in enumerate(tasks, start=1):
                    if self._stop_event.is_set():
                        self.log(
                            f"[V2 Phase 1A] 중지 요청 감지 -> 레이아웃 검출 중단 ({idx - 1}/{len(tasks)})"
                        )
                        break
                    st_dir = self._get_staging_dir(task)
                    s1a_path = st_dir / "stage1a.json"
                    vlm_cache = st_dir / "deskewed_vlm.jpg"
                    if s1a_path.is_file() and vlm_cache.is_file():
                        try:
                            existing_s1a = V2Stage1AResult.model_validate_json(
                                s1a_path.read_text(encoding="utf-8")
                            )
                            if existing_s1a.blocks:
                                prepared.append((task, st_dir, existing_s1a))
                                if self.progress_callback:
                                    self.progress_callback(
                                        idx, len(tasks), f"[1a-layout] {task.task_id}"
                                    )
                                continue
                        except Exception as exc:  # noqa: BLE001
                            logger.debug(
                                "[V2 Phase 1A] 캐시된 stage1a.json 파싱 실패(%s): %s",
                                task.task_id,
                                exc,
                            )

                    vlm_img: Optional[Image.Image] = None
                    arch_img: Optional[Image.Image] = None
                    try:
                        vlm_img, arch_img, _, _, _ = await self._load_and_preprocess(task, st_dir)
                    except Exception as exc:
                        stats["failed"] += 1
                        self.log(f"[V2 Phase 1A] '{task.task_id}' 전처리 실패: {exc}")
                        self.db.set_task_status(
                            task.task_id,
                            status="failed",
                            error_message=f"Phase 1A preprocess failed: {exc}",
                            increment_retry=True,
                        )
                        continue
                    finally:
                        if vlm_img is not None:
                            vlm_img.close()
                        if arch_img is not None and arch_img is not vlm_img:
                            arch_img.close()
                    pending.append(
                        (
                            idx,
                            task,
                            st_dir,
                            vlm_cache,
                            st_dir / "stage1a.layout_error.txt",
                        )
                    )

                if pending and not self._stop_event.is_set():
                    # 이전 실행의 불완전한 결과/오류 파일이 성공으로 오인되지 않도록 정리합니다.
                    for _, _, st_dir, _, error_path in pending:
                        (st_dir / "stage1a.json").unlink(missing_ok=True)
                        error_path.unlink(missing_ok=True)
                    exit_code = await asyncio.to_thread(
                        _run_layout_detection_subprocess,
                        layout_spec.repo_id,
                        [str(item[3]) for item in pending],
                        [str(item[2] / "stage1a.json") for item in pending],
                        [str(item[4]) for item in pending],
                        max(120.0, 60.0 * len(pending)),
                    )
                    if exit_code != 0:
                        self.log(
                            f"[V2 Phase 1A] 레이아웃 서브프로세스 비정상 종료(code={exit_code}); "
                            "미완료 항목은 in-process로 폴백합니다."
                        )

                    fallback_items: List[Tuple[int, TaskRecord, Path, Path, Path]] = []
                    for item in pending:
                        idx, task, st_dir, _, error_path = item
                        s1a_path = st_dir / "stage1a.json"
                        if s1a_path.is_file():
                            try:
                                s1a_res = V2Stage1AResult.model_validate_json(
                                    s1a_path.read_text(encoding="utf-8")
                                )
                                prepared.append((task, st_dir, s1a_res))
                                error_path.unlink(missing_ok=True)
                                if self.progress_callback:
                                    self.progress_callback(
                                        idx, len(tasks), f"[1a-layout] {task.task_id}"
                                    )
                                continue
                            except Exception as exc:  # noqa: BLE001
                                self.log(
                                    f"[V2 Phase 1A] '{task.task_id}' 레이아웃 결과 파싱 실패: {exc}"
                                )
                        if error_path.is_file():
                            err_text = error_path.read_text(
                                encoding="utf-8", errors="replace"
                            ).strip()
                            stats["failed"] += 1
                            self.log(f"[V2 Phase 1A] '{task.task_id}' 레이아웃 검출 실패: {err_text}")
                            self.db.set_task_status(
                                task.task_id,
                                status="failed",
                                error_message=f"Phase 1A layout failed: {err_text}",
                                increment_retry=True,
                            )
                            error_path.unlink(missing_ok=True)
                            continue
                        fallback_items.append(item)

                    if fallback_items:
                        self.log(
                            f"[V2 Phase 1A] 서브프로세스 미완료 {len(fallback_items)}건을 "
                            "in-process 검출로 폴백합니다."
                        )
                        detector = PPDocLayoutV4Detector(
                            model_id=layout_spec.repo_id,
                            mock_mode=False,
                        )
                        for idx, task, st_dir, vlm_cache, _ in fallback_items:
                            if self._stop_event.is_set():
                                break
                            vlm_img = None
                            try:
                                vlm_img = await asyncio.to_thread(_open_rgb_sync, vlm_cache)
                                s1a_res = await asyncio.to_thread(detector.detect, vlm_img)
                                await asyncio.to_thread(
                                    (st_dir / "stage1a.json").write_text,
                                    s1a_res.model_dump_json(indent=2),
                                    "utf-8",
                                )
                                prepared.append((task, st_dir, s1a_res))
                                if self.progress_callback:
                                    self.progress_callback(
                                        idx, len(tasks), f"[1a-layout] {task.task_id}"
                                    )
                            except Exception as exc:
                                stats["failed"] += 1
                                self.log(f"[V2 Phase 1A] '{task.task_id}' 레이아웃 검출 실패: {exc}")
                                self.db.set_task_status(
                                    task.task_id,
                                    status="failed",
                                    error_message=f"Phase 1A layout failed: {exc}",
                                    increment_retry=True,
                                )
                            finally:
                                if vlm_img is not None:
                                    vlm_img.close()
            else:
                detector = PPDocLayoutV4Detector(
                    model_id=layout_spec.repo_id,
                    mock_mode=detector_mock,
                )
                for idx, task in enumerate(tasks, start=1):
                    if self._stop_event.is_set():
                        self.log(f"[V2 Phase 1A] 중지 요청 감지 -> 레이아웃 검출 중단 ({idx - 1}/{len(tasks)})")
                        break
                    st_dir = self._get_staging_dir(task)
                    s1a_path = st_dir / "stage1a.json"
                    vlm_cache = st_dir / "deskewed_vlm.jpg"
                    if s1a_path.is_file() and vlm_cache.is_file():
                        try:
                            existing_s1a = V2Stage1AResult.model_validate_json(
                                s1a_path.read_text(encoding="utf-8")
                            )
                            if existing_s1a.blocks:
                                prepared.append((task, st_dir, existing_s1a))
                                if self.progress_callback:
                                    self.progress_callback(idx, len(tasks), f"[1a-layout] {task.task_id}")
                                continue
                        except Exception as exc:  # noqa: BLE001
                            logger.debug(
                                "[V2 Phase 1A] 캐시된 stage1a.json 파싱 실패(%s): %s",
                                task.task_id,
                                exc,
                            )

                    vlm_img: Optional[Image.Image] = None
                    arch_img: Optional[Image.Image] = None
                    try:
                        vlm_img, arch_img, _, _, _ = await self._load_and_preprocess(task, st_dir)
                        s1a_res = await asyncio.to_thread(detector.detect, vlm_img)
                        await asyncio.to_thread(
                            (st_dir / "stage1a.json").write_text,
                            s1a_res.model_dump_json(indent=2),
                            "utf-8",
                        )
                        prepared.append((task, st_dir, s1a_res))
                        if self.progress_callback:
                            self.progress_callback(idx, len(tasks), f"[1a-layout] {task.task_id}")
                    except Exception as exc:
                        stats["failed"] += 1
                        self.log(f"[V2 Phase 1A] '{task.task_id}' 레이아웃 검출 실패: {exc}")
                        self.db.set_task_status(
                            task.task_id,
                            status="failed",
                            error_message=f"Phase 1A layout failed: {exc}",
                            increment_retry=True,
                        )
                    finally:
                        if vlm_img is not None:
                            vlm_img.close()
                        if arch_img is not None and arch_img is not vlm_img:
                            arch_img.close()
        finally:
            if detector is not None:
                del detector
                await asyncio.to_thread(_release_torch_cache)

        if not prepared or self._stop_event.is_set():
            return stats

        needs_visual_vlm = any(
            any(
                blk.label.lower() in VISUAL_CANDIDATE_LABELS or blk.suspected_banner
                for blk in s1a.blocks
            )
            for _, _, s1a in prepared
        )
        if not needs_visual_vlm:
            for idx, (task, st_dir, s1a) in enumerate(prepared, start=1):
                if self._stop_event.is_set():
                    break
                await asyncio.to_thread(
                    (st_dir / "stage1a.json").write_text,
                    s1a.model_dump_json(indent=2),
                    "utf-8",
                )
                self._set_v2_phase_status(task.task_id, "stage1a_done", st_dir)
                stats["succeeded"] += 1
                if self.progress_callback:
                    self.progress_callback(idx, len(prepared), f"[1a-visual] {task.task_id}")
            return stats

        self.log(f"[V2 Phase 1A] 시각자산 VLM 정밀 보정 시작 ({len(prepared)}건, 모델={visual_spec.repo_id})")
        endpoints = await self.vllm_manager.start_phase_servers(visual_spec)
        client_pool = DualVLLMLoadBalancer(endpoints=endpoints, mock_mode=self.mock_mode)

        async def _refine_one(idx: int, item: Tuple[TaskRecord, Path, V2Stage1AResult]) -> Optional[bool]:
            if self._stop_event.is_set():
                return None
            task, st_dir, s1a = item
            vlm_path = st_dir / "deskewed_vlm.jpg"
            vlm_img = await asyncio.to_thread(_open_rgb_sync, vlm_path)
            try:
                refined, usage = await refine_visual_assets_with_vlm(
                    vlm_img,
                    s1a,
                    client_pool,
                    model_id=visual_spec.repo_id,
                )
                await asyncio.to_thread(
                    (st_dir / "stage1a.json").write_text,
                    refined.model_dump_json(indent=2),
                    "utf-8",
                )
                self._record_usage_safe(task.task_id, "v2_stage1a_visual", visual_spec.repo_id, usage)
                self._set_v2_phase_status(task.task_id, "stage1a_done", st_dir)
                if self.progress_callback:
                    self.progress_callback(idx, len(prepared), f"[1a-visual] {task.task_id}")
                return True
            except Exception as exc:
                self.log(f"[V2 Phase 1A] '{task.task_id}' VLM 보정 실패: {exc}")
                self.db.set_task_status(
                    task.task_id,
                    status="failed",
                    error_message=f"Phase 1A visual failed: {exc}",
                    increment_retry=True,
                )
                return False
            finally:
                vlm_img.close()

        try:
            await self._run_bounded_phase_workers(prepared, _refine_one, stats, max_workers=4)
        finally:
            await client_pool.aclose()
            await self.vllm_manager.stop_current_phase()

        return stats

    async def _run_phase_1b(self, tasks: List[TaskRecord]) -> Dict[str, int]:
        stats = {"total": len(tasks), "succeeded": 0, "failed": 0}
        if not tasks or self._stop_event.is_set():
            return stats

        spec1b = self.profile.get_stage("stage1b_grouping")
        self.log(f"[V2 Phase 1B] SoM 기사 그룹핑·크롭 시작 ({len(tasks)}건, 모델={spec1b.repo_id})")
        endpoints = await self.vllm_manager.start_phase_servers(spec1b)
        client_pool = DualVLLMLoadBalancer(endpoints=endpoints, mock_mode=self.mock_mode)

        async def _process_one(idx: int, task: TaskRecord) -> Optional[bool]:
            if self._stop_event.is_set():
                return None
            st_dir = self._get_staging_dir(task)
            vlm_img: Optional[Image.Image] = None
            arch_img: Optional[Image.Image] = None
            som_img: Optional[Image.Image] = None
            try:
                vlm_img, arch_img, applied_angle, meta, _ = await self._load_and_preprocess(task, st_dir)
                s1a_path = st_dir / "stage1a.json"
                if not s1a_path.is_file():
                    raise FileNotFoundError(f"stage1a.json not found in {st_dir}")
                stage1a = V2Stage1AResult.model_validate_json(s1a_path.read_text(encoding="utf-8"))

                som_max_dim = 1400 if int(spec1b.max_model_len) <= 8192 else 2400
                som_img, som_marks = await asyncio.to_thread(
                    render_som_overlay, vlm_img, stage1a, max_dim=som_max_dim
                )
                await asyncio.to_thread(
                    lambda: som_img.save(st_dir / "som_overlay.jpg", format="JPEG", quality=85)
                )

                page_hints = meta.get("page_hints") or {}
                page_layout, usage = await group_articles_and_reading_order(
                    som_img,
                    som_marks,
                    stage1a,
                    client_pool=client_pool,
                    model_id=spec1b.repo_id,
                    page_hints=page_hints,
                    max_tokens=spec1b.safe_max_tokens(8192),
                )
                page_layout.applied_deskew_angle = float(applied_angle)
                if not page_layout.issue_date and page_hints.get("issue_date"):
                    page_layout.issue_date = normalize_issue_date(page_hints["issue_date"])
                if page_layout.page_num is None and page_hints.get("page_num"):
                    page_layout.page_num = int(page_hints["page_num"])
                if not page_layout.issue_number and page_hints.get("issue_number"):
                    page_layout.issue_number = str(page_hints["issue_number"])

                self._record_usage_safe(task.task_id, "v2_stage1b_grouping", spec1b.repo_id, usage)
                await asyncio.to_thread(
                    save_stage1_crops,
                    arch_img,
                    vlm_img,
                    page_layout,
                    st_dir,
                )
                self._set_v2_phase_status(task.task_id, "stage1b_done", st_dir)
                if self.progress_callback:
                    self.progress_callback(idx, len(tasks), f"[1b] {task.task_id}")
                return True
            except Exception as exc:
                self.log(f"[V2 Phase 1B] '{task.task_id}' 실패: {exc}")
                self.db.set_task_status(
                    task.task_id,
                    status="failed",
                    error_message=f"Phase 1B failed: {exc}",
                    increment_retry=True,
                )
                return False
            finally:
                if som_img is not None:
                    som_img.close()
                if vlm_img is not None:
                    vlm_img.close()
                if arch_img is not None and arch_img is not vlm_img:
                    arch_img.close()

        try:
            await self._run_bounded_phase_workers(tasks, _process_one, stats, max_workers=4)
        finally:
            await client_pool.aclose()
            await self.vllm_manager.stop_current_phase()

        return stats

    async def _run_phase_2a(self, tasks: List[TaskRecord]) -> Dict[str, int]:
        stats = {"total": len(tasks), "succeeded": 0, "failed": 0}
        if not tasks or self._stop_event.is_set():
            return stats

        spec2a = self.profile.get_stage("stage2a_draft")
        self.log(f"[V2 Phase 2A] 1차 초안 OCR 시작 ({len(tasks)}건, 모델={spec2a.repo_id})")
        endpoints = await self.vllm_manager.start_phase_servers(spec2a)
        client_pool = DualVLLMLoadBalancer(endpoints=endpoints, mock_mode=self.mock_mode)

        async def _process_one(idx: int, task: TaskRecord) -> Optional[bool]:
            if self._stop_event.is_set():
                return None
            st_dir = self._get_staging_dir(task)
            try:
                manifest = await run_stage2a_draft_for_page(
                    st_dir,
                    client_pool,
                    model_id=spec2a.repo_id,
                    max_concurrency=8,
                    guided_json=bool(spec2a.guided_json),
                )
                self._record_usage_safe(
                    task.task_id, "v2_stage2a_draft", spec2a.repo_id, manifest.total_usage
                )
                self._set_v2_phase_status(task.task_id, "stage2a_done", st_dir)
                if self.progress_callback:
                    self.progress_callback(idx, len(tasks), f"[2a] {task.task_id}")
                return True
            except Exception as exc:
                self.log(f"[V2 Phase 2A] '{task.task_id}' 실패: {exc}")
                self.db.set_task_status(
                    task.task_id,
                    status="failed",
                    error_message=f"Phase 2A failed: {exc}",
                    increment_retry=True,
                )
                return False

        try:
            await self._run_bounded_phase_workers(tasks, _process_one, stats, max_workers=4)
        finally:
            await client_pool.aclose()
            await self.vllm_manager.stop_current_phase()

        return stats

    async def _run_phase_2b(self, tasks: List[TaskRecord]) -> Dict[str, int]:
        stats = {"total": len(tasks), "succeeded": 0, "failed": 0}
        if not tasks or self._stop_event.is_set():
            return stats

        spec2b = self.profile.get_stage("stage2b_ocr")
        self.log(f"[V2 Phase 2B] 정밀 원문 전사 시작 ({len(tasks)}건, 모델={spec2b.repo_id})")
        endpoints = await self.vllm_manager.start_phase_servers(spec2b)
        client_pool = DualVLLMLoadBalancer(endpoints=endpoints, mock_mode=self.mock_mode)

        async def _process_one(idx: int, task: TaskRecord) -> Optional[bool]:
            if self._stop_event.is_set():
                return None
            st_dir = self._get_staging_dir(task)
            try:
                _, usage = await run_stage2b_precision_for_page(
                    st_dir,
                    client_pool,
                    model_id=spec2b.repo_id,
                    max_concurrency=8,
                    max_tokens=spec2b.safe_max_tokens(8192),
                )
                self._record_usage_safe(task.task_id, "v2_stage2b_ocr", spec2b.repo_id, usage)
                self._set_v2_phase_status(task.task_id, "stage2b_done", st_dir)
                if self.progress_callback:
                    self.progress_callback(idx, len(tasks), f"[2b] {task.task_id}")
                return True
            except Exception as exc:
                self.log(f"[V2 Phase 2B] '{task.task_id}' 실패: {exc}")
                self.db.set_task_status(
                    task.task_id,
                    status="failed",
                    error_message=f"Phase 2B failed: {exc}",
                    increment_retry=True,
                )
                return False

        try:
            await self._run_bounded_phase_workers(tasks, _process_one, stats, max_workers=4)
        finally:
            await client_pool.aclose()
            await self.vllm_manager.stop_current_phase()

        return stats

    def _resolve_output_dir(self, task: TaskRecord, page_result: PageLayoutResult) -> Path:
        norm_page_date = normalize_issue_date(page_result.issue_date)
        norm_task_date = normalize_issue_date(task.issue_date)
        raw_date = norm_page_date or norm_task_date
        if raw_date and page_result.page_num:
            date_str = sanitize_filename(str(raw_date).replace(".", "-").replace("/", "-"), max_len=24)
            folder_name = f"{date_str}_p{page_result.page_num:02d}"
        else:
            folder_name = sanitize_filename(task.task_id, max_len=60)

        out_dir = self.output_dir / folder_name
        if hasattr(self.db, "find_task_by_output_dir"):
            existing_owner = self.db.find_task_by_output_dir(out_dir)
            if existing_owner is not None and existing_owner.task_id != task.task_id:
                out_dir = self.output_dir / f"{folder_name}_{sanitize_filename(task.task_id, max_len=24)}"
        return out_dir

    async def _run_phase_3(self, tasks: List[TaskRecord]) -> Dict[str, int]:
        stats = {"total": len(tasks), "succeeded": 0, "failed": 0}
        if not tasks or self._stop_event.is_set():
            return stats

        spec3 = self.profile.get_stage("stage3_verify")
        self.log(
            f"[V2 Phase 3] 시각 대조 교열 및 아카이브 저장 시작 ({len(tasks)}건, 모델={spec3.repo_id}, commercial={self.commercial_license})"
        )
        endpoints = await self.vllm_manager.start_phase_servers(spec3)
        client_pool = DualVLLMLoadBalancer(endpoints=endpoints, mock_mode=self.mock_mode)

        async def _process_one(idx: int, task: TaskRecord) -> Optional[bool]:
            if self._stop_event.is_set():
                return None
            st_dir = self._get_staging_dir(task)
            vlm_img: Optional[Image.Image] = None
            arch_img: Optional[Image.Image] = None
            try:
                s2b_path = st_dir / "stage2b_page_result.json"
                if not s2b_path.is_file():
                    raise FileNotFoundError(f"stage2b_page_result.json not found in {st_dir}")
                raw_page = PageLayoutResult.model_validate_json(s2b_path.read_text(encoding="utf-8"))

                vlm_img, arch_img, applied_angle, meta, embedded_images = await self._load_and_preprocess(
                    task, st_dir
                )
                if embedded_images is None and task.file_path.lower().endswith(".pdf"):
                    fp = Path(task.file_path)
                    if fp.is_file():
                        try:
                            from gp_newspaper_ocr.importer.pdf_importer import probe_pdf_page

                            pdf_idx = int(meta.get("pdf_idx", 0) or 0)
                            probe, probe_img = await asyncio.to_thread(probe_pdf_page, fp, pdf_idx, 1.0)
                            embedded_images = probe.embedded_images
                            if probe_img is not None:
                                probe_img.close()
                        except Exception:
                            embedded_images = None

                verified_page, ver_summary = await run_stage3_visual_verification_for_page(
                    st_dir,
                    raw_page,
                    client_pool,
                    model_id=spec3.repo_id,
                    commercial_mode=self.commercial_license,
                    max_concurrency=4,
                    max_tokens=spec3.safe_max_tokens(4096),
                    log_callback=self.log,
                )
                self._record_usage_safe(
                    task.task_id, "v2_stage3_verify", spec3.repo_id, ver_summary.total_usage
                )

                if task.page_num:
                    verified_page.page_num = task.page_num
                verified_page.issue_date = (
                    normalize_issue_date(verified_page.issue_date)
                    or normalize_issue_date(task.issue_date)
                )
                verified_page.applied_deskew_angle = float(applied_angle)

                out_dir = self._resolve_output_dir(task, verified_page)
                await asyncio.to_thread(
                    save_page_assets,
                    image=arch_img,
                    page_result=verified_page,
                    output_dir=out_dir,
                    padding_ratio=float(getattr(settings, "padding_ratio", 0.01)),
                    raw_page_result=raw_page,
                    verification_summary=ver_summary,
                    embedded_images=embedded_images,
                )

                search_eng = self._get_search_engine()
                if search_eng is not None:
                    try:
                        await asyncio.to_thread(search_eng.index_page_articles, verified_page, out_dir)
                    except Exception as idx_err:
                        self.log(f"[{task.task_id}] FTS5 색인 경고: {idx_err}")

                flagged = [
                    f"[{rep.article_id}] {rep.reinspection_reason or '재검수 필요'}"
                    for rep in ver_summary.articles_reports
                    if rep.needs_reinspection
                ]
                needs_review = bool(flagged)
                reinsp_reason = " | ".join(flagged)[:600] if flagged else None
                final_status = "needs_review" if needs_review else "completed"

                self.db.set_task_status(
                    task.task_id,
                    status=final_status,
                    issue_date=verified_page.issue_date,
                    page_num=verified_page.page_num,
                    output_dir=str(out_dir),
                    error_message=reinsp_reason if needs_review else None,
                    review_notes=reinsp_reason if needs_review else None,
                    clear_error=(not needs_review),
                )
                self._set_v2_phase_status(task.task_id, "completed", st_dir)
                if self.progress_callback:
                    self.progress_callback(idx, len(tasks), f"[3] {task.task_id}")
                return True
            except Exception as exc:
                self.log(f"[V2 Phase 3] '{task.task_id}' 실패: {exc}")
                self.db.set_task_status(
                    task.task_id,
                    status="failed",
                    error_message=f"Phase 3 failed: {exc}",
                    increment_retry=True,
                )
                return False
            finally:
                if vlm_img is not None:
                    vlm_img.close()
                if arch_img is not None and arch_img is not vlm_img:
                    arch_img.close()

        try:
            await self._run_bounded_phase_workers(tasks, _process_one, stats, max_workers=4)
        finally:
            await client_pool.aclose()
            await self.vllm_manager.stop_current_phase()

        return stats

    async def run_v2_batch(
        self,
        phase: str = "all",
        limit: Optional[int] = None,
        *,
        auto_merge_continuity: bool = True,
    ) -> Dict[str, Any]:
        """
        Execute the v2 sequential batch pipeline across queued tasks.
        When `phase == "all"`, sequentially runs `1a` -> `1b` -> `2a` -> `2b` -> `3`,
        ensuring vLLM unloads each phase model before loading the next.
        """
        norm_phase = (phase or "all").strip().lower()
        if norm_phase == "all":
            phases_to_run = list(_VALID_PHASES)
        elif norm_phase in _VALID_PHASES:
            phases_to_run = [norm_phase]
        else:
            raise ValueError(f"Unsupported v2 phase: {phase!r}. Must be one of ('all', '1a', '1b', '2a', '2b', '3').")

        self._is_running = True
        phase_stats: Dict[str, Dict[str, int]] = {}
        phases_run: List[str] = []
        seen_task_ids: set[str] = set()
        active_cohort_ids: Optional[List[str]] = None
        merged_stories_count = 0

        try:
            for p in phases_to_run:
                if self._stop_event.is_set():
                    self.log(f"[V2 Phase {p.upper()}] 중지 요청 감지 -> 잔여 단계 건너뜀")
                    break

                if norm_phase == "all" and limit is not None and active_cohort_ids is not None:
                    all_candidates = self._get_tasks_for_phase(p, limit=None)
                    cohort_set = set(active_cohort_ids)
                    prioritized = [t for t in all_candidates if t.task_id in cohort_set]
                    remaining = [t for t in all_candidates if t.task_id not in cohort_set]
                    tasks = (prioritized + remaining)[: max(0, int(limit))]
                else:
                    tasks = self._get_tasks_for_phase(p, limit=limit)

                if not tasks:
                    phase_stats[p] = {"total": 0, "succeeded": 0, "failed": 0}
                    self.log(f"[V2 Phase {p.upper()}] 대기 작업 없음 -> 건너뜀")
                    continue

                if norm_phase == "all" and limit is not None and active_cohort_ids is None:
                    active_cohort_ids = [t.task_id for t in tasks]
                elif norm_phase == "all" and limit is not None and active_cohort_ids is not None:
                    cohort_set = set(active_cohort_ids)
                    for t in tasks:
                        if t.task_id not in cohort_set:
                            active_cohort_ids.append(t.task_id)
                            cohort_set.add(t.task_id)

                phases_run.append(p)
                for t in tasks:
                    seen_task_ids.add(t.task_id)

                if p == "1a":
                    phase_stats[p] = await self._run_phase_1a(tasks)
                elif p == "1b":
                    phase_stats[p] = await self._run_phase_1b(tasks)
                elif p == "2a":
                    phase_stats[p] = await self._run_phase_2a(tasks)
                elif p == "2b":
                    phase_stats[p] = await self._run_phase_2b(tasks)
                elif p == "3":
                    phase_stats[p] = await self._run_phase_3(tasks)

            if auto_merge_continuity and "3" in phases_to_run and not self._stop_event.is_set():
                try:
                    merged = await asyncio.to_thread(find_and_merge_continued_articles, self.output_dir)
                    merged_stories_count = len(merged)
                    if merged_stories_count > 0:
                        self.log(f"[V2 Continuity] 지면 간 연계 기사 {merged_stories_count}건 통합 완료")
                except Exception as c_err:
                    self.log(f"[V2 Continuity] 연계 기사 병합 경고: {c_err}")

            total_tasks = len(seen_task_ids)
            if norm_phase == "all":
                completed_pages = int((phase_stats.get("3") or {}).get("succeeded", 0))
            else:
                completed_pages = int((phase_stats.get(norm_phase) or {}).get("succeeded", 0))

            return {
                "profile": self.profile.name,
                "commercial_license": self.commercial_license,
                "phase": norm_phase,
                "phases": phase_stats,
                "phases_run": phases_run,
                "total_tasks": total_tasks,
                "completed_pages": completed_pages,
                "merged_stories": merged_stories_count,
                "stopped": self._stop_event.is_set(),
            }
        finally:
            try:
                await self.vllm_manager.stop_current_phase()
            except Exception as stop_err:
                logger.warning("[V2] Failed to stop vLLM servers cleanly: %s", stop_err)

            if self.auto_stop and not self.mock_mode:
                try:
                    stopped, msg = await self.provider.auto_stop_instance()
                    self.log(f"[V2 AutoStop] provider={self.provider_name}, stopped={stopped}: {msg}")
                except Exception as auto_err:
                    self.log(f"[V2 AutoStop] 인스턴스 자동 정지 경고: {auto_err}")

            self._stop_event.clear()
            self._is_running = False

    async def run_batch(
        self,
        limit: Optional[int] = None,
        auto_dedup: bool = True,
        auto_merge_continuity: bool = True,
        auto_recover_stuck: bool = True,
        phase: Optional[str] = None,
    ) -> Dict[str, Any]:
        """BatchOrchestrator 호환 인터페이스: 중복·멈춤 복구 후 v2 순차 배치를 실행합니다."""
        self._is_running = True
        try:
            if auto_recover_stuck and hasattr(self.db, "reset_stuck_processing"):
                stuck_n = self.db.reset_stuck_processing()
                if stuck_n > 0:
                    self.log(f"⚡ [V2 자동 복구] 멈춘 processing 작업 {stuck_n}건을 pending으로 복구했습니다.")

            if auto_dedup and hasattr(self.db, "deduplicate_tasks"):
                dedup_res = self.db.deduplicate_tasks()
                del_n = int((dedup_res or {}).get("deleted_count", 0) or 0)
                if del_n > 0:
                    self.log(f"⚡ [V2 자동 중복 정리] 중복 대기 작업 {del_n}건을 정리했습니다.")

            eff_phase = (phase or self.default_phase or "all").strip().lower()
            res = await self.run_v2_batch(
                phase=eff_phase,
                limit=limit,
                auto_merge_continuity=auto_merge_continuity,
            )
            return {
                **res,
                "total": int(res.get("total_tasks", 0)),
                "success": int(res.get("completed_pages", 0)),
                "merged_stories": int(res.get("merged_stories", 0)),
                "phases_run": list(res.get("phases_run", [])),
                "stopped": bool(self._stop_event.is_set() or res.get("stopped", False)),
            }
        finally:
            self._is_running = False

    def _resolve_or_register_single_task(
        self,
        file_path: Path,
        task_id: Optional[str] = None,
        page_num_hint: Optional[int] = None,
        pdf_idx: int = 0,
    ) -> TaskRecord:
        p = Path(file_path)
        if not p.is_file():
            raise FileNotFoundError(f"입력 파일을 찾을 수 없습니다: {file_path}")

        is_pdf = p.suffix.lower() == ".pdf"
        if task_id and hasattr(self.db, "get_task"):
            existing = self.db.get_task(task_id)
            if existing is not None:
                if page_num_hint is not None and existing.page_num is None:
                    return existing.model_copy(update={"page_num": int(page_num_hint)})
                return existing

        if hasattr(self.db, "register_files"):
            self.db.register_files([p], auto_dedup=True)

        base_tid = make_task_id(p)
        candidates: List[str] = []
        if task_id:
            candidates.append(task_id)
        if is_pdf:
            target_pnum = int(page_num_hint) if page_num_hint else (int(pdf_idx) + 1)
            candidates.extend(
                [
                    f"{base_tid}_p{target_pnum:02d}",
                    f"{base_tid}_p{int(pdf_idx) + 1:02d}",
                    base_tid,
                ]
            )
        else:
            candidates.extend([base_tid, f"{base_tid}_p01"])

        if hasattr(self.db, "get_task"):
            for cand in dict.fromkeys(candidates):
                found = self.db.get_task(cand)
                if found is not None:
                    eff_pnum = page_num_hint or (int(pdf_idx) + 1 if is_pdf and int(pdf_idx) > 0 else found.page_num)
                    if eff_pnum is not None and eff_pnum != found.page_num:
                        return found.model_copy(update={"page_num": int(eff_pnum)})
                    return found

        if hasattr(self.db, "get_all_tasks"):
            norm_resolved = str(p.resolve()).lower()
            target_pnum = int(page_num_hint) if page_num_hint else (int(pdf_idx) + 1 if is_pdf else None)
            for t in self.db.get_all_tasks(limit=10000):
                if t.file_path and str(Path(t.file_path).resolve()).lower() == norm_resolved:
                    if not is_pdf or target_pnum is None or t.page_num in (None, target_pnum):
                        return t

        from gp_newspaper_ocr.orchestrator.db import _now

        now = _now()
        hints = parse_path_hints(p)
        resolved_tid = task_id or (
            f"{base_tid}_p{int(pdf_idx) + 1:02d}" if is_pdf and (page_num_hint or int(pdf_idx) > 0) else base_tid
        )
        resolved_pnum = page_num_hint or (int(pdf_idx) + 1 if is_pdf and int(pdf_idx) > 0 else hints.page_num)
        if hasattr(self.db, "_connection"):
            with self.db._connection() as conn:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO page_tasks
                    (task_id, file_path, issue_date, page_num, status, retry_count, created_at, updated_at)
                    VALUES (?, ?, ?, ?, 'pending', 0, ?, ?)
                    """,
                    (resolved_tid, str(p.resolve()), hints.issue_date, resolved_pnum, now, now),
                )
                conn.commit()
            if hasattr(self.db, "get_task"):
                inserted = self.db.get_task(resolved_tid)
                if inserted is not None:
                    return inserted

        return TaskRecord(
            task_id=resolved_tid,
            file_path=str(p.resolve()),
            issue_date=hints.issue_date,
            page_num=resolved_pnum,
            status="pending",
            created_at=now,
            updated_at=now,
        )

    async def analyze_single_file_v2_async(
        self,
        file_path: Path,
        task_id: Optional[str] = None,
        page_num_hint: Optional[int] = None,
        pdf_idx: int = 0,
        allow_auto_stop: bool = False,
    ) -> Tuple[PageLayoutResult, Path]:
        """단일 파일/페이지를 v2 순차 파이프라인(1a->1b->2a->2b->3)으로 즉시 분석·저장합니다.

        `allow_auto_stop`이 False(기본값)이면 단건 분석으로 원격 GPU/Colab 런타임을
        자동 정지하지 않습니다. 배치 실행(`run_v2_batch`)만 기존 `auto_stop` 정책을 따릅니다.
        """
        p = Path(file_path)
        task = self._resolve_or_register_single_task(
            p,
            task_id=task_id,
            page_num_hint=page_num_hint,
            pdf_idx=pdf_idx,
        )
        st_dir = self._get_staging_dir(task)

        meta_cache = st_dir / "preprocess_meta.json"
        if meta_cache.is_file():
            try:
                old_meta = json.loads(meta_cache.read_text(encoding="utf-8"))
                if int(old_meta.get("pdf_idx", 0) or 0) != int(pdf_idx):
                    for f_name in ("deskewed_vlm.jpg", "deskewed_archive.jpg", "preprocess_meta.json"):
                        (st_dir / f_name).unlink(missing_ok=True)
            except Exception:
                pass

        self._is_running = True
        try:
            for ph_name, phase_fn in (
                ("1a", self._run_phase_1a),
                ("1b", self._run_phase_1b),
                ("2a", self._run_phase_2a),
                ("2b", self._run_phase_2b),
                ("3", self._run_phase_3),
            ):
                if self._stop_event.is_set():
                    raise RuntimeError(f"v2 단일 분석 중지됨 (phase={ph_name}, task_id={task.task_id})")
                ph_res = await phase_fn([task])
                if ph_res.get("failed", 0) > 0:
                    err_rec = self.db.get_task(task.task_id) if hasattr(self.db, "get_task") else None
                    err_msg = getattr(err_rec, "error_message", None) or f"Phase {ph_name} failed"
                    raise RuntimeError(f"[{task.task_id}] {err_msg}")
                if hasattr(self.db, "get_task"):
                    refreshed = self.db.get_task(task.task_id)
                    if refreshed is not None:
                        if page_num_hint is not None and refreshed.page_num is None:
                            refreshed = refreshed.model_copy(update={"page_num": int(page_num_hint)})
                        task = refreshed

            final_task = self.db.get_task(task.task_id) if hasattr(self.db, "get_task") else task
            out_dir: Optional[Path] = (
                Path(final_task.output_dir)
                if final_task is not None and getattr(final_task, "output_dir", None)
                else None
            )

            s3_path = st_dir / "stage3_verified_page.json"
            if out_dir is not None and (out_dir / "page_meta.json").is_file():
                page_result = PageLayoutResult.model_validate_json(
                    (out_dir / "page_meta.json").read_text(encoding="utf-8")
                )
            elif s3_path.is_file():
                page_result = PageLayoutResult.model_validate_json(s3_path.read_text(encoding="utf-8"))
                if out_dir is None:
                    out_dir = self._resolve_output_dir(task, page_result)
            else:
                raise RuntimeError(f"Phase 3 완료 후 page_meta.json을 찾을 수 없습니다: {task.task_id}")

            return page_result, out_dir
        finally:
            try:
                await self.vllm_manager.stop_current_phase()
            except Exception as stop_err:
                logger.warning("[V2] Failed to stop vLLM servers cleanly: %s", stop_err)
            if allow_auto_stop and self.auto_stop and not self.mock_mode:
                try:
                    stopped, msg = await self.provider.auto_stop_instance()
                    self.log(f"[V2 AutoStop] provider={self.provider_name}, stopped={stopped}: {msg}")
                except Exception as auto_err:
                    self.log(f"[V2 AutoStop] 인스턴스 자동 정지 경고: {auto_err}")
            self._stop_event.clear()
            self._is_running = False

    def analyze_single_file_v2_sync(
        self,
        file_path: Path,
        task_id: Optional[str] = None,
        page_num_hint: Optional[int] = None,
        pdf_idx: int = 0,
        allow_auto_stop: bool = False,
    ) -> Tuple[PageLayoutResult, Path]:
        """`analyze_single_file_v2_async`의 동기 래퍼 (UI Tab 1 즉시 분석용)."""
        return _run_async_sync(
            self.analyze_single_file_v2_async(
                file_path=file_path,
                task_id=task_id,
                page_num_hint=page_num_hint,
                pdf_idx=pdf_idx,
                allow_auto_stop=allow_auto_stop,
            )
        )

    def _load_qa_source_image_sync(
        self,
        task_id: str,
        page_result: PageLayoutResult,
        staging_dir: Path,
        out_dir: Path,
        source_file_path: Optional[Path] = None,
    ) -> Optional[Image.Image]:
        for cached_name in ("deskewed_archive.jpg", "deskewed_vlm.jpg"):
            cand = staging_dir / cached_name
            if cand.is_file():
                with Image.open(cand) as im:
                    return im.convert("RGB")

        src_path = Path(source_file_path) if source_file_path is not None else None
        if (src_path is None or not src_path.is_file()) and hasattr(self.db, "get_task"):
            db_task = self.db.get_task(task_id)
            if db_task and db_task.file_path:
                src_path = Path(db_task.file_path)

        loaded: Optional[Image.Image] = None
        if src_path is not None and src_path.is_file():
            if src_path.suffix.lower() == ".pdf":
                try:
                    import pypdfium2 as pdfium
                    from gp_newspaper_ocr.importer.pdf_importer import probe_pdf_page

                    with pdfium.PdfDocument(str(src_path)) as _doc:
                        doc_len = len(_doc)
                    p_match = re.search(r"_p(\d+)$", task_id)
                    if doc_len == 1:
                        target_idx = 0
                    elif p_match and 1 <= int(p_match.group(1)) <= doc_len:
                        target_idx = int(p_match.group(1)) - 1
                    elif page_result.page_num and 1 <= page_result.page_num <= doc_len:
                        target_idx = page_result.page_num - 1
                    else:
                        target_idx = 0
                    render_scale = max(1.0, float(settings.pdf_render_dpi) / 72.0)
                    _, loaded = probe_pdf_page(src_path, page_idx=target_idx, scale=render_scale)
                except Exception:
                    loaded = None
            else:
                with Image.open(src_path) as im:
                    loaded = im.convert("RGB")

            if loaded is not None:
                angle = float(getattr(page_result, "applied_deskew_angle", 0.0) or 0.0)
                if abs(angle) >= 0.1:
                    fill_col = _estimate_border_fill_color(loaded)
                    rotated = loaded.rotate(
                        angle,
                        resample=Image.Resampling.BICUBIC,
                        expand=False,
                        fillcolor=fill_col,
                    )
                    loaded.close()
                    loaded = rotated
                return loaded

        ov_path = Path(out_dir) / "debug_overlay.jpg"
        if ov_path.is_file():
            with Image.open(ov_path) as im:
                return im.convert("RGB")
        return None

    async def _prepare_qa_staging_dir(
        self,
        task_id: str,
        page_result: PageLayoutResult,
        out_dir: Path,
        source_file_path: Optional[Path],
        target_articles: List[Article],
        *,
        include_captions: bool,
    ) -> Tuple[Path, Optional[tempfile.TemporaryDirectory[str]]]:
        st_dir = self._get_staging_dir(task_id)
        has_manifest = (st_dir / "crops_manifest.json").is_file()
        resolved_art_entries: Dict[str, List[Dict[str, Any]]] = {}
        resolved_cap_entries: Dict[str, List[Dict[str, Any]]] = {}
        crops_ready = False

        if has_manifest:
            art_crops, _, cap_crops = load_normalized_crops_manifest(st_dir)
            crops_ready = True
            for art in target_articles:
                entries = art_crops.get(art.id, [])
                existing_paths = [
                    p
                    for e in entries
                    for p in (resolve_crop_image_path(str(e.get("path", "")), st_dir),)
                    if p is not None
                ]
                if art.layout_segments and not existing_paths:
                    crops_ready = False
                    break
                if existing_paths:
                    resolved_art_entries[art.id] = [
                        {
                            "tile_index": idx,
                            "path": str(p.resolve()),
                            "rel_path": str(p.resolve()),
                        }
                        for idx, p in enumerate(existing_paths, start=1)
                    ]

            if crops_ready and include_captions:
                for va in page_result.visual_assets:
                    for e in cap_crops.get(va.id, []):
                        cp = resolve_crop_image_path(str(e.get("path", "")), st_dir)
                        if cp is not None:
                            resolved_cap_entries[va.id] = [
                                {
                                    "asset_id": va.id,
                                    "tile_index": 0,
                                    "path": str(cp.resolve()),
                                    "crop_path": str(cp.resolve()),
                                }
                            ]
                            break

        if crops_ready and include_captions:
            return st_dir, None

        tmp_ctx: tempfile.TemporaryDirectory[str] = tempfile.TemporaryDirectory(prefix="gp_v2_qa_")
        qa_dir = Path(tmp_ctx.name)

        if crops_ready:
            manifest_payload = {
                "article_crops": [
                    {"article_id": aid, "tiles": tiles}
                    for aid, tiles in resolved_art_entries.items()
                ],
                "standalone_crops": [],
                "caption_crops": [
                    c_list[0] for c_list in resolved_cap_entries.values() if c_list
                ],
            }
            (qa_dir / "crops_manifest.json").write_text(
                json.dumps(manifest_payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            return qa_dir, tmp_ctx

        src_img = await asyncio.to_thread(
            self._load_qa_source_image_sync,
            task_id,
            page_result,
            st_dir,
            Path(out_dir),
            source_file_path,
        )
        if src_img is not None:
            try:
                synth_layout = page_result.model_copy(
                    update={
                        "articles": list(target_articles),
                        "visual_assets": list(page_result.visual_assets) if include_captions else [],
                        "standalone_contents": [],
                    }
                )
                await asyncio.to_thread(
                    save_stage1_crops,
                    src_img,
                    src_img,
                    synth_layout,
                    qa_dir,
                    float(getattr(settings, "padding_ratio", 0.01)),
                )
            finally:
                src_img.close()
        else:
            (qa_dir / "crops_manifest.json").write_text(
                json.dumps({"article_crops": [], "standalone_crops": [], "caption_crops": []}),
                encoding="utf-8",
            )

        return qa_dir, tmp_ctx

    async def verify_single_article_v2_async(
        self,
        task_id: str,
        page_result: PageLayoutResult,
        article_idx: int,
        out_dir: Path,
        source_file_path: Optional[Path] = None,
    ) -> ArticleVerificationReport:
        """Tab 3 QA용: 선택된 단일 기사를 고해상도 크롭과 대조하여 Stage 3 시각 교열 보고서를 반환합니다."""
        if article_idx < 0 or article_idx >= len(page_result.articles):
            raise IndexError(
                f"article_idx {article_idx} out of range for {len(page_result.articles)} articles"
            )

        target_art = page_result.articles[article_idx]
        single_page = page_result.model_copy(
            update={
                "articles": [target_art],
                "visual_assets": [],
                "standalone_contents": [],
            }
        )

        qa_dir, tmp_ctx = await self._prepare_qa_staging_dir(
            task_id=task_id,
            page_result=page_result,
            out_dir=Path(out_dir),
            source_file_path=source_file_path,
            target_articles=[target_art],
            include_captions=False,
        )

        spec3 = self.profile.get_stage("stage3_verify")
        client_pool: Optional[DualVLLMLoadBalancer] = None
        try:
            endpoints = await self.vllm_manager.start_phase_servers(spec3)
            client_pool = DualVLLMLoadBalancer(endpoints=endpoints, mock_mode=self.mock_mode)
            _, ver_summary = await run_stage3_visual_verification_for_page(
                qa_dir,
                single_page,
                client_pool,
                model_id=spec3.repo_id,
                commercial_mode=self.commercial_license,
                max_concurrency=1,
                max_tokens=spec3.safe_max_tokens(4096),
                log_callback=self.log,
            )
            self._record_usage_safe(
                task_id, "v2_stage3_verify_article", spec3.repo_id, ver_summary.total_usage
            )
            return ver_summary.articles_reports[0]
        finally:
            if client_pool is not None:
                await client_pool.aclose()
            await self.vllm_manager.stop_current_phase()
            if tmp_ctx is not None:
                tmp_ctx.cleanup()

    def verify_single_article_v2_sync(
        self,
        task_id: str,
        page_result: PageLayoutResult,
        article_idx: int,
        out_dir: Path,
        source_file_path: Optional[Path] = None,
    ) -> ArticleVerificationReport:
        """`verify_single_article_v2_async`의 동기 래퍼."""
        return _run_async_sync(
            self.verify_single_article_v2_async(
                task_id=task_id,
                page_result=page_result,
                article_idx=article_idx,
                out_dir=out_dir,
                source_file_path=source_file_path,
            )
        )

    async def verify_page_v2_async(
        self,
        task_id: str,
        page_result: PageLayoutResult,
        out_dir: Path,
        source_file_path: Optional[Path] = None,
    ) -> Tuple[PageLayoutResult, PageVerificationSummary]:
        """Tab 3 QA용: 지면 전체 기사 및 사진 캡션을 고해상도 크롭과 대조하여 Stage 3 일괄 교열합니다."""
        qa_dir, tmp_ctx = await self._prepare_qa_staging_dir(
            task_id=task_id,
            page_result=page_result,
            out_dir=Path(out_dir),
            source_file_path=source_file_path,
            target_articles=list(page_result.articles),
            include_captions=True,
        )

        spec3 = self.profile.get_stage("stage3_verify")
        client_pool: Optional[DualVLLMLoadBalancer] = None
        try:
            endpoints = await self.vllm_manager.start_phase_servers(spec3)
            client_pool = DualVLLMLoadBalancer(endpoints=endpoints, mock_mode=self.mock_mode)
            verified_page, ver_summary = await run_stage3_visual_verification_for_page(
                qa_dir,
                page_result,
                client_pool,
                model_id=spec3.repo_id,
                commercial_mode=self.commercial_license,
                max_concurrency=4,
                max_tokens=spec3.safe_max_tokens(4096),
                log_callback=self.log,
            )
            self._record_usage_safe(
                task_id, "v2_stage3_verify_page", spec3.repo_id, ver_summary.total_usage
            )
            return verified_page, ver_summary
        finally:
            if client_pool is not None:
                await client_pool.aclose()
            await self.vllm_manager.stop_current_phase()
            if tmp_ctx is not None:
                tmp_ctx.cleanup()

    def verify_page_v2_sync(
        self,
        task_id: str,
        page_result: PageLayoutResult,
        out_dir: Path,
        source_file_path: Optional[Path] = None,
    ) -> Tuple[PageLayoutResult, PageVerificationSummary]:
        """`verify_page_v2_async`의 동기 래퍼."""
        return _run_async_sync(
            self.verify_page_v2_async(
                task_id=task_id,
                page_result=page_result,
                out_dir=out_dir,
                source_file_path=source_file_path,
            )
        )
