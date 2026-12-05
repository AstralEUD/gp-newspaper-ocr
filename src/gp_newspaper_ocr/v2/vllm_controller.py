"""v2 순차 배치용 vLLM Phase 수명주기(기동·헬스체크·종료·VRAM 해제) 관리 모듈."""

from __future__ import annotations

import asyncio
import logging
import os
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import httpx

from gp_newspaper_ocr.v2.config_v2 import StageModelSpec

logger = logging.getLogger(__name__)


def _normalize_v1_endpoint(raw_url: str) -> str:
    """엔드포인트 URL을 '/v1' 접미사 형식으로 정규화합니다."""
    cleaned = (raw_url or "").strip().rstrip("/")
    if not cleaned:
        return "http://127.0.0.1:8000/v1"
    if "://" not in cleaned:
        cleaned = f"http://{cleaned}"
    parsed = urlparse(cleaned)
    if parsed.path in ("", "/"):
        return f"{cleaned}/v1"
    return cleaned


def _endpoint_root(endpoint_v1: str) -> str:
    """'/v1' 엔드포인트에서 '/health' 조회용 서버 루트 URL을 추출합니다."""
    cleaned = endpoint_v1.rstrip("/")
    if cleaned.endswith("/v1"):
        return cleaned[:-3]
    return cleaned


def _query_gpu_memory_used_mb() -> Optional[List[int]]:
    """nvidia-smi로 GPU별 사용 중 VRAM(MiB) 목록을 조회합니다(미설치/실패 시 None)."""
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
        )
        if res.returncode != 0:
            return None
        values: List[int] = []
        for line in res.stdout.strip().splitlines():
            line = line.strip()
            if line:
                values.append(int(float(line)))
        return values or None
    except Exception:
        return None


def _query_gpu_memory_total_mb() -> Optional[List[int]]:
    """nvidia-smi로 GPU별 총 VRAM(MiB) 목록을 조회합니다(미설치/실패 시 None)."""
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
        )
        if res.returncode != 0:
            return None
        values: List[int] = []
        for line in res.stdout.strip().splitlines():
            line = line.strip()
            if line:
                values.append(int(float(line)))
        return values or None
    except Exception:
        return None


def _query_gpu_free_ratio(gpu_index: int = 0) -> Optional[float]:
    """nvidia-smi로 지정 GPU의 여유 VRAM 비율(free / total)을 조회합니다(미설치/실패 시 None)."""
    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.free,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
        )
        if res.returncode != 0:
            return None
        for line in res.stdout.strip().splitlines():
            parts = [part.strip() for part in line.split(",")]
            if len(parts) < 3:
                continue
            try:
                idx = int(float(parts[0]))
                free_mb = float(parts[1])
                total_mb = float(parts[2])
            except ValueError:
                continue
            if idx == gpu_index and total_mb > 0:
                return max(0.0, min(1.0, free_mb / total_mb))
        return None
    except Exception:  # noqa: BLE001
        return None


def _extract_worker_error_excerpt(log_path: Optional[Path], tail_lines: int = 250) -> str:
    """워커 로그 마지막 N줄에서 핵심 에러 라인만 발췌합니다(파일 없음/실패 시 빈 문자열)."""
    if log_path is None:
        return ""
    try:
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    tail = lines[-max(1, int(tail_lines)) :]
    keywords = ("ValueError", "RuntimeError", "OutOfMemory", "Available KV cache", "Free memory", "ERROR")
    matched = [line.rstrip() for line in tail if any(k.lower() in line.lower() for k in keywords)]
    if matched:
        return "\n".join(matched[-20:])
    return "\n".join(line.rstrip() for line in tail[-8:] if line.strip())


def _vram_release_threshold_mb(total_mb: Optional[int]) -> int:
    """GPU 총 메모리를 알면 5%(최소 2048 MiB)를, 모르면 기존 2048 MiB를 반환합니다."""
    if total_mb is None or total_mb <= 0:
        return 2048
    return max(2048, int(total_mb * 0.05))


def _remote_daemon_headers() -> Dict[str, str]:
    """`V2_REMOTE_DAEMON_TOKEN`이 있으면 Bearer 인증 헤더를 반환합니다."""
    token = (os.getenv("V2_REMOTE_DAEMON_TOKEN") or "").strip()
    if not token:
        return {}
    return {"Authorization": f"Bearer {token}"}


def _terminate_process_tree_sync(proc: subprocess.Popen[Any], grace_sec: float = 8.0) -> None:
    """단일 프로세스 트리를 정상 종료(SIGTERM) 후 필요 시 강제 종료(SIGKILL/taskkill)합니다."""
    if proc.poll() is not None:
        # 이미 종료된 자식도 좀비로 남지 않도록 회수(reap)합니다.
        try:
            proc.wait(timeout=1)
        except Exception as exc:  # noqa: BLE001
            logger.debug("vLLM 프로세스(pid=%s) 회수 경고: %s", getattr(proc, "pid", "?"), exc)
        return

    try:
        if sys.platform == "win32":
            proc.terminate()
            deadline = time.monotonic() + grace_sec
            while proc.poll() is None and time.monotonic() < deadline:
                time.sleep(0.2)
            if proc.poll() is None:
                subprocess.run(
                    ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                    capture_output=True,
                    timeout=15,
                )
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
        else:
            pgid = None
            own_pgid = None
            try:
                pgid = os.getpgid(proc.pid)
                own_pgid = os.getpgrp()
            except OSError:
                pgid = None

            use_pgid = pgid is not None and own_pgid is not None and pgid != own_pgid
            if use_pgid and pgid is not None:
                try:
                    os.killpg(pgid, signal.SIGTERM)
                except OSError:
                    proc.terminate()
            else:
                proc.terminate()

            deadline = time.monotonic() + grace_sec
            while proc.poll() is None and time.monotonic() < deadline:
                time.sleep(0.2)

            if proc.poll() is None:
                if use_pgid and pgid is not None:
                    try:
                        os.killpg(pgid, signal.SIGKILL)
                    except OSError:
                        proc.kill()
                else:
                    proc.kill()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
    except Exception as exc:  # noqa: BLE001
        logger.warning("vLLM 프로세스(pid=%s) 종료 중 경고: %s", getattr(proc, "pid", "?"), exc)


class VLLMPhaseLifecycleManager:
    """각 파이프라인 Phase에 필요한 vLLM 인스턴스를 기동하고 Phase 종료 시 VRAM을 완전히 해제합니다."""

    def __init__(
        self,
        endpoints: Optional[List[str]] = None,
        external_managed: bool = False,
        mock_mode: bool = False,
        base_ports: Tuple[int, int] = (8000, 8001),
        startup_timeout_sec: float = 300.0,
        hf_home: Optional[str] = None,
        host: str = "127.0.0.1",
        vllm_bin: str = "vllm",
        poll_interval_sec: float = 2.0,
        daemon_url: Optional[str] = None,
    ) -> None:
        self.endpoints: Optional[List[str]] = (
            [_normalize_v1_endpoint(e) for e in endpoints if (e or "").strip()]
            if endpoints
            else None
        )
        self.external_managed = bool(external_managed)
        self.mock_mode = bool(mock_mode)
        p0 = int(base_ports[0])
        p1 = int(base_ports[1]) if len(base_ports) > 1 else p0 + 1
        self.base_ports = (p0, p1)
        self.startup_timeout_sec = float(startup_timeout_sec)
        self.hf_home = hf_home
        self.host = host
        self.vllm_bin = vllm_bin
        self.poll_interval_sec = float(poll_interval_sec)
        self.daemon_url: Optional[str] = (daemon_url or "").strip().rstrip("/") or None

        self._processes: List[subprocess.Popen[Any]] = []
        self._log_handles: List[Any] = []
        self._log_paths: List[Optional[Path]] = []
        self._active_endpoints: List[str] = []
        self._current_spec: Optional[StageModelSpec] = None

    @property
    def active_endpoints(self) -> List[str]:
        return list(self._active_endpoints)

    @property
    def current_spec(self) -> Optional[StageModelSpec]:
        return self._current_spec

    def _build_env(self, cuda_visible_devices: str) -> Dict[str, str]:
        env: Dict[str, str] = {"CUDA_VISIBLE_DEVICES": cuda_visible_devices}
        if self.hf_home:
            env["HF_HOME"] = str(self.hf_home)
        # flashinfer 샘플러는 첫 기동 시 CUDA 커널을 JIT 컴파일하므로
        # 신규 컨테이너(특히 Colab)에서 기동이 매우 느리거나 타임아웃될 수 있다.
        # 기본적으로 비활성화하고, 필요 시 V2_VLLM_USE_FLASHINFER_SAMPLER=1 로 켠다.
        env["VLLM_USE_FLASHINFER_SAMPLER"] = os.getenv(
            "V2_VLLM_USE_FLASHINFER_SAMPLER",
            os.getenv("VLLM_USE_FLASHINFER_SAMPLER", "0"),
        )
        return env

    @staticmethod
    def _strip_flag_with_value(args: List[str], flag: str) -> List[str]:
        """extra_vllm_args에서 지정한 플래그(및 뒤따르는 값)를 제거합니다."""
        out: List[str] = []
        skip_next = False
        for item in args:
            if skip_next:
                skip_next = False
                continue
            if item == flag:
                skip_next = True
                continue
            if item.startswith(f"{flag}="):
                continue
            out.append(item)
        return out

    def _build_single_command(
        self,
        spec: StageModelSpec,
        port: int,
        tensor_parallel_size: int = 1,
        compute_cap: Optional[float] = None,
    ) -> List[str]:
        cmd: List[str] = [
            self.vllm_bin,
            "serve",
            spec.repo_id,
            "--host",
            self.host,
            "--port",
            str(port),
            "--gpu-memory-utilization",
            str(spec.gpu_memory_utilization),
            "--max-model-len",
            str(spec.max_model_len),
        ]
        if tensor_parallel_size > 1:
            cmd.extend(["--tensor-parallel-size", str(tensor_parallel_size)])

        extra = list(spec.extra_vllm_args or [])
        eff_dtype = spec.dtype

        # GPU Compute Capability 기반 안전 보정:
        # - CC < 8.0 (예: Colab T4 = 7.5): bfloat16/fp8 미지원 -> float16 강등
        # - CC < 8.9 (예: T4 = 7.5, A100 = 8.0): FP8 KV-cache 미지원 시 --kv-cache-dtype fp8 제거
        if compute_cap is not None and compute_cap > 0:
            if compute_cap < 8.0 and eff_dtype in ("bfloat16", "fp8"):
                logger.warning(
                    "[v2-vllm] GPU compute capability %.1f < 8.0 detected; downgrading dtype %s -> float16 for %s",
                    compute_cap,
                    eff_dtype,
                    spec.repo_id,
                )
                eff_dtype = "float16"
            if compute_cap < 8.9:
                unsupported_kv_dtypes = {"fp8", "nvfp4"}
                # FP8/NVFP4 KV-cache 및 attention indexer KV dtype은 CC >= 8.9에서만 지원됩니다.
                for kv_flag in ("--kv-cache-dtype", "--attention-config.indexer_kv_dtype"):
                    while True:
                        removed = False
                        for idx_a, tok in enumerate(extra):
                            value: Optional[str] = None
                            if tok == kv_flag and idx_a + 1 < len(extra):
                                value = str(extra[idx_a + 1])
                            elif tok.startswith(f"{kv_flag}="):
                                value = tok.partition("=")[2]
                            if value is not None and value.lower() in unsupported_kv_dtypes:
                                logger.info(
                                    "[v2-vllm] Stripping '%s %s' on GPU compute capability %.1f (< 8.9)",
                                    kv_flag,
                                    value,
                                    compute_cap,
                                )
                                extra = self._strip_flag_with_value(extra, kv_flag)
                                removed = True
                                break
                        if not removed:
                            break

        def _has_flag(flag: str) -> bool:
            return any(a == flag or a.startswith(f"{flag}=") for a in extra)

        if eff_dtype == "fp8":
            cmd.extend(["--dtype", "auto"])
            if "fp8" not in spec.repo_id.lower() and not _has_flag("--quantization"):
                cmd.extend(["--quantization", "fp8"])
        else:
            cmd.extend(["--dtype", eff_dtype])

        if not _has_flag("--trust-remote-code"):
            cmd.append("--trust-remote-code")
        if getattr(spec, "multimodal", True) and not _has_flag("--limit-mm-per-prompt"):
            cmd.extend(["--limit-mm-per-prompt", '{"image": 10}'])
        if extra:
            cmd.extend(extra)
        return cmd

    @staticmethod
    def _spec_reuse_key(spec: StageModelSpec) -> Tuple[Any, ...]:
        return (
            spec.repo_id,
            spec.parallel_mode,
            spec.dtype,
            spec.max_model_len,
            round(float(spec.gpu_memory_utilization), 3),
            tuple(spec.extra_vllm_args or []),
            bool(getattr(spec, "multimodal", True)),
        )

    def _apply_gpu_memory_clamp(
        self,
        spec: StageModelSpec,
        commands: List[Tuple[List[str], Dict[str, str]]],
    ) -> List[Tuple[List[str], Dict[str, str]]]:
        """실제 GPU 여유 VRAM이 부족하면 실행 직전 gpu_memory_utilization을 자동 클램프합니다.

        `build_serve_commands`는 순수하게 명령만 생성하도록 두고, 실제 기동 경로에서만 적용해
        단위 테스트의 기존 동작을 보존합니다.
        """
        requested = float(spec.gpu_memory_utilization)
        adjusted: List[Tuple[List[str], Dict[str, str]]] = []
        for cmd, env in commands:
            visible = (env.get("CUDA_VISIBLE_DEVICES") or "0").split(",")[0].strip()
            try:
                gpu_index = int(visible)
            except ValueError:
                gpu_index = 0
            free_ratio = _query_gpu_free_ratio(gpu_index)
            if free_ratio is None or free_ratio >= requested + 0.02:
                adjusted.append((cmd, env))
                continue
            clamped = max(0.50, round(free_ratio - 0.02, 2))
            logger.warning(
                "[v2-vllm] GPU %d free VRAM %.1f%% < requested %.2f (+0.02); "
                "clamping gpu_memory_utilization %.2f -> %.2f for %s",
                gpu_index,
                free_ratio * 100.0,
                requested,
                requested,
                clamped,
                spec.stage_id,
            )
            new_cmd = list(cmd)
            try:
                pos = new_cmd.index("--gpu-memory-utilization")
                new_cmd[pos + 1] = str(clamped)
            except ValueError as exc:
                logger.debug(
                    "[v2-vllm] --gpu-memory-utilization 플래그를 찾지 못해 클램프 생략: %s", exc
                )
                adjusted.append((cmd, env))
                continue
            adjusted.append((new_cmd, env))
        return adjusted

    def build_serve_commands(
        self,
        spec: StageModelSpec,
        compute_cap: Optional[float] = None,
    ) -> List[Tuple[List[str], Dict[str, str]]]:
        """StageModelSpec의 parallel_mode에 맞는 vLLM 실행 명령과 환경변수 목록을 생성합니다."""
        if spec.parallel_mode == "local_cv":
            return []
        if spec.parallel_mode == "single":
            return [
                (
                    self._build_single_command(
                        spec, port=self.base_ports[0], tensor_parallel_size=1, compute_cap=compute_cap
                    ),
                    self._build_env("0"),
                ),
            ]
        if spec.parallel_mode == "dp2":
            return [
                (
                    self._build_single_command(
                        spec, port=self.base_ports[0], tensor_parallel_size=1, compute_cap=compute_cap
                    ),
                    self._build_env("0"),
                ),
                (
                    self._build_single_command(
                        spec, port=self.base_ports[1], tensor_parallel_size=1, compute_cap=compute_cap
                    ),
                    self._build_env("1"),
                ),
            ]
        if spec.parallel_mode == "tp2":
            return [
                (
                    self._build_single_command(
                        spec, port=self.base_ports[0], tensor_parallel_size=2, compute_cap=compute_cap
                    ),
                    self._build_env("0,1"),
                ),
            ]
        raise ValueError(f"Unsupported parallel_mode: {spec.parallel_mode!r}")

    def _resolve_target_endpoints(self, spec: StageModelSpec) -> List[str]:
        if spec.parallel_mode == "local_cv":
            return []
        if (self.external_managed or self.mock_mode) and self.endpoints:
            if spec.parallel_mode in ("tp2", "single"):
                return list(self.endpoints[:1])
            return list(self.endpoints[:2])
        connect_host = "127.0.0.1" if self.host in ("0.0.0.0", "::", "") else self.host
        if spec.parallel_mode in ("tp2", "single"):
            return [f"http://{connect_host}:{self.base_ports[0]}/v1"]
        return [
            f"http://{connect_host}:{self.base_ports[0]}/v1",
            f"http://{connect_host}:{self.base_ports[1]}/v1",
        ]

    def _premature_exit_message(self, idx: int, rc: int, spec: StageModelSpec) -> str:
        """워커 조기 종료 메시지에 실제 로그 파일의 핵심 에러 발췌를 덧붙입니다."""
        self._flush_log_handles()
        log_path = self._log_paths[idx] if idx < len(self._log_paths) else None
        excerpt = _extract_worker_error_excerpt(log_path)
        message = f"vLLM worker #{idx} ({spec.repo_id}) exited prematurely with code {rc}"
        if excerpt:
            message = f"{message}\n[worker log tail]\n{excerpt}"
        return message

    async def _wait_for_endpoints_ready(self, endpoints: List[str], spec: StageModelSpec) -> None:
        deadline = time.monotonic() + self.startup_timeout_sec
        timeout = httpx.Timeout(connect=5.0, read=10.0, write=5.0, pool=5.0)
        last_error = "timeout"

        async with httpx.AsyncClient(timeout=timeout) as client:
            while time.monotonic() < deadline:
                for idx, proc in enumerate(self._processes):
                    rc = proc.poll()
                    if rc is not None:
                        raise RuntimeError(self._premature_exit_message(idx, rc, spec))

                all_ready = True
                for ep in endpoints:
                    root = _endpoint_root(ep)
                    try:
                        h_resp = await client.get(f"{root}/health")
                        if h_resp.status_code != 200:
                            all_ready = False
                            last_error = f"{root}/health -> HTTP {h_resp.status_code}"
                            break
                        m_resp = await client.get(f"{ep}/models")
                        if m_resp.status_code != 200:
                            all_ready = False
                            last_error = f"{ep}/models -> HTTP {m_resp.status_code}"
                            break
                        models_data = m_resp.json().get("data") or []
                        if not models_data:
                            all_ready = False
                            last_error = f"{ep}/models returned empty model list"
                            break
                    except Exception as exc:  # noqa: BLE001
                        all_ready = False
                        last_error = f"{ep}: {type(exc).__name__}: {exc}"
                        break

                if all_ready:
                    for idx, proc in enumerate(self._processes):
                        rc = proc.poll()
                        if rc is not None:
                            raise RuntimeError(self._premature_exit_message(idx, rc, spec))
                    return
                await asyncio.sleep(self.poll_interval_sec)

        raise TimeoutError(
            f"vLLM phase '{spec.stage_id}' ({spec.repo_id}) failed to become ready within "
            f"{self.startup_timeout_sec:.1f}s (last error: {last_error})"
        )

    async def start_phase_servers(self, spec: StageModelSpec) -> List[str]:
        """지정된 Phase의 vLLM 서버를 기동(또는 외부/모의 엔드포인트 반환)하고 준비 완료될 때까지 대기합니다."""
        if (
            not self.mock_mode
            and not self.external_managed
            and self._current_spec is not None
            and self._processes
            and all(proc.poll() is None for proc in self._processes)
            and self._spec_reuse_key(self._current_spec) == self._spec_reuse_key(spec)
        ):
            logger.info(
                "[v2-vllm] Reusing active vLLM worker(s) for %s (%s)",
                spec.stage_id,
                spec.repo_id,
            )
            self._current_spec = spec
            return list(self._active_endpoints)

        if self._processes or self._active_endpoints or self._log_handles:
            await self.stop_current_phase()

        target_endpoints = self._resolve_target_endpoints(spec)
        if spec.parallel_mode == "local_cv":
            self._current_spec = spec
            self._active_endpoints = []
            return []

        if self.mock_mode:
            self._current_spec = spec
            self._active_endpoints = list(target_endpoints)
            return list(target_endpoints)

        if self.external_managed:
            if self.daemon_url:
                daemon_payload = {
                    "stage_id": spec.stage_id,
                    "role": spec.role,
                    "repo_id": spec.repo_id,
                    "parallel_mode": spec.parallel_mode,
                    "dtype": spec.dtype,
                    "max_model_len": spec.max_model_len,
                    "gpu_memory_utilization": spec.gpu_memory_utilization,
                    "temperature": spec.temperature,
                    "guided_json": bool(spec.guided_json),
                    "multimodal": bool(getattr(spec, "multimodal", True)),
                    "extra_vllm_args": list(spec.extra_vllm_args or []),
                }
                try:
                    async with httpx.AsyncClient(timeout=self.startup_timeout_sec) as client:
                        resp = await client.post(
                            f"{self.daemon_url}/phase/start",
                            json=daemon_payload,
                            headers=_remote_daemon_headers(),
                        )
                    body: Dict[str, Any] = {}
                    try:
                        parsed_body = resp.json()
                        if isinstance(parsed_body, dict):
                            body = parsed_body
                    except Exception:
                        pass
                    if resp.status_code >= 400 or body.get("status") == "error":
                        err_detail = str(body.get("error") or resp.text or f"HTTP {resp.status_code}")
                        raise RuntimeError(
                            f"RemoteControlDaemon /phase/start failed ({resp.status_code}): {err_detail}"
                        )
                    if resp.status_code == 200 and body.get("status") == "ok":
                        logger.info(
                            "[v2-vllm] RemoteControlDaemon started phase %s (%s)",
                            spec.stage_id,
                            spec.repo_id,
                        )
                except RuntimeError:
                    raise
                except (httpx.TransportError, OSError) as exc:
                    logger.warning(
                        "[v2-vllm] RemoteControlDaemon (%s) unreachable (%s); "
                        "falling back to manual external endpoints %s",
                        self.daemon_url,
                        exc,
                        target_endpoints,
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "[v2-vllm] RemoteControlDaemon /phase/start warning (%s); "
                        "falling back to manual external endpoints %s",
                        exc,
                        target_endpoints,
                    )
            self._current_spec = spec
            self._active_endpoints = list(target_endpoints)
            return list(target_endpoints)

        from gp_newspaper_ocr.v2.colab_support import detect_min_compute_capability

        detected_cc = await asyncio.to_thread(detect_min_compute_capability)
        commands = self.build_serve_commands(spec, compute_cap=detected_cc)
        commands = self._apply_gpu_memory_clamp(spec, commands)
        log_dir = Path(tempfile.gettempdir()) / "gp_newspaper_ocr_vllm_logs"
        log_dir.mkdir(parents=True, exist_ok=True)

        try:
            for idx, (cmd, env_overrides) in enumerate(commands):
                proc_env = {**os.environ, **env_overrides}
                log_path = log_dir / f"{spec.stage_id}_worker{idx}_{os.getpid()}.log"
                log_fh = open(log_path, "a", encoding="utf-8")
                self._log_handles.append(log_fh)
                self._log_paths.append(log_path)

                popen_kwargs: Dict[str, Any] = {
                    "env": proc_env,
                    "stdout": log_fh,
                    "stderr": subprocess.STDOUT,
                }
                if sys.platform == "win32":
                    popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
                else:
                    popen_kwargs["start_new_session"] = True

                logger.info(
                    "[v2-vllm] Launching %s worker #%d: CUDA_VISIBLE_DEVICES=%s port=%s",
                    spec.stage_id,
                    idx,
                    env_overrides.get("CUDA_VISIBLE_DEVICES", ""),
                    self.base_ports[idx] if idx < len(self.base_ports) else self.base_ports[0],
                )
                proc = subprocess.Popen(cmd, **popen_kwargs)
                self._processes.append(proc)

            await self._wait_for_endpoints_ready(target_endpoints, spec)
            self._current_spec = spec
            self._active_endpoints = list(target_endpoints)
            return list(target_endpoints)
        except BaseException:
            await self.stop_current_phase()
            raise

    async def stop_current_phase(self) -> None:
        """현재 실행 중인 vLLM 프로세스 트리를 종료하고 GPU VRAM 해제를 확인합니다."""
        self._active_endpoints = []
        self._current_spec = None

        if self.mock_mode:
            self._close_log_handles()
            return
        if self.external_managed:
            self._close_log_handles()
            if self.daemon_url:
                try:
                    async with httpx.AsyncClient(timeout=30.0) as client:
                        await client.post(
                            f"{self.daemon_url}/phase/stop",
                            headers=_remote_daemon_headers(),
                        )
                except Exception as exc:  # noqa: BLE001
                    logger.warning("[v2-vllm] RemoteControlDaemon /phase/stop warning: %s", exc)
            return

        procs = list(self._processes)
        self._processes.clear()

        try:
            for idx, proc in enumerate(procs):
                try:
                    await asyncio.to_thread(_terminate_process_tree_sync, proc)
                except BaseException:
                    for rem in procs[idx + 1 :]:
                        _terminate_process_tree_sync(rem)
                    raise
        finally:
            self._close_log_handles()

        if procs:
            for proc in procs:
                if proc.poll() is None:
                    continue
                try:
                    await asyncio.to_thread(proc.wait, 5)
                except subprocess.TimeoutExpired as exc:
                    logger.warning("[v2-vllm] 종료된 워커 회수 대기 시간 초과: %s", exc)
                except Exception as exc:  # noqa: BLE001
                    logger.debug("[v2-vllm] 워커 회수 경고: %s", exc)
            # 커널이 GPU 메모리를 반환할 시간을 잠깐 준 뒤 실제 VRAM 해제를 확인합니다.
            await asyncio.sleep(0.5)
            await self._verify_vram_released(wait_sec=8.0)

    def _flush_log_handles(self) -> None:
        for fh in self._log_handles:
            try:
                fh.flush()
            except Exception as exc:  # noqa: BLE001
                logger.debug("[v2-vllm] 로그 flush 경고: %s", exc)

    def _close_log_handles(self) -> None:
        for fh in self._log_handles:
            try:
                fh.close()
            except Exception as exc:  # noqa: BLE001
                logger.debug("[v2-vllm] 로그 핸들 종료 경고: %s", exc)
        self._log_handles.clear()
        self._log_paths.clear()

    async def _verify_vram_released(self, wait_sec: float = 6.0) -> None:
        """프로세스 종료 후 nvidia-smi를 통해 GPU VRAM 점유 해제를 확인합니다(실패 시 안전 무시)."""
        gpu_totals = await asyncio.to_thread(_query_gpu_memory_total_mb)
        deadline = time.monotonic() + wait_sec
        while time.monotonic() < deadline:
            mem_used = await asyncio.to_thread(_query_gpu_memory_used_mb)
            if mem_used is None:
                return
            if gpu_totals is not None and len(gpu_totals) >= len(mem_used):
                thresholds = [
                    _vram_release_threshold_mb(total)
                    for total in gpu_totals[: len(mem_used)]
                ]
            else:
                thresholds = [2048 for _ in mem_used]
            if all(mb < th for mb, th in zip(mem_used, thresholds)):
                logger.info(
                    "[v2-vllm] GPU VRAM released (used MiB: %s, thresholds: %s)",
                    mem_used,
                    thresholds,
                )
                return
            await asyncio.sleep(0.5)

    @asynccontextmanager
    async def phase_context(self, spec: StageModelSpec) -> AsyncIterator[List[str]]:
        """Phase 시작과 자동 종료(VRAM 해제)를 보장하는 비동기 컨텍스트 매니저."""
        endpoints = await self.start_phase_servers(spec)
        try:
            yield endpoints
        finally:
            await self.stop_current_phase()

    async def __aenter__(self) -> VLLMPhaseLifecycleManager:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.stop_current_phase()
