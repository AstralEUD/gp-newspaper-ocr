from __future__ import annotations

import asyncio
import datetime
import hmac
import logging
import os
import shlex
import shutil
import sqlite3
import subprocess
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Dict, List, Optional, Tuple

try:
    from starlette.applications import Starlette
    from starlette.requests import Request
    from starlette.responses import JSONResponse
    from starlette.routing import Route

    _HAS_STARLETTE = True
except ImportError:  # pragma: no cover
    Starlette = Any  # type: ignore[misc, assignment]
    Request = Any  # type: ignore[misc, assignment]
    JSONResponse = Any  # type: ignore[misc, assignment]
    Route = None  # type: ignore[assignment]
    _HAS_STARLETTE = False

from gp_newspaper_ocr.v2.config_v2 import StageModelSpec, get_v2_profile
from gp_newspaper_ocr.v2.providers import _local_disk_free_gb
from gp_newspaper_ocr.v2.storage_sync import RemoteStorageSync
from gp_newspaper_ocr.v2.vllm_controller import VLLMPhaseLifecycleManager

logger = logging.getLogger(__name__)


# `/phase/start`의 `extra_vllm_args`로 전달 가능한 합법적 vLLM 플래그 화이트리스트.
# `config_v2.py`의 실제 사용 플래그 + 운영상 필요한 표준 vLLM 플래그를 포함합니다.
ALLOWED_EXTRA_VLLM_FLAGS = frozenset(
    {
        "--kv-cache-dtype",
        "--quantization",
        "--attention-config.indexer_kv_dtype",
        "--max-num-seqs",
        "--max-num-batched-tokens",
        "--enable-chunked-prefill",
        "--enable-prefix-caching",
        "--no-enable-prefix-caching",
        "--enforce-eager",
        "--disable-mm-preprocessor-cache",
        "--mm-processor-kwargs",
        "--mm-processor-cache-gb",
        "--reasoning-parser",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "--gpu-memory-utilization",
        "--swap-space",
        "--cpu-offload-gb",
        "--dtype",
        "--limit-mm-per-prompt",
        "--trust-remote-code",
        "--tensor-parallel-size",
        "--data-parallel-size",
        "--pipeline-parallel-size",
        "--speculative-config",
        "--kv-offloading-size",
        "--kv-offloading-backend",
        "--disable-hybrid-kv-cache-manager",
        "--language-model-only",
        "--served-model-name",
        "--max-model-len",
        # config_v2.py에서 실제 사용하는 추가 플래그
        "--disable-flashinfer-autotune",
        "--enable-expert-parallel",
        "--engram-config",
        "--moe-backend",
    }
)

# 원격 제어 권한을 우회할 수 있는 위험 플래그는 화이트리스트에 있더라도 거부합니다.
DANGEROUS_EXTRA_VLLM_FLAGS = frozenset(
    {"--model", "--host", "--port", "--api-key", "--api-key-file", "--tokenizer"}
)


def validate_extra_vllm_args(args: List[str]) -> None:
    """`extra_vllm_args`에 위험/미허용 플래그가 없으면 통과하고, 있으면 ValueError를 발생시킵니다."""
    for token in args:
        text = str(token)
        if not text or not text.startswith("-"):
            continue
        flag = text.split("=", 1)[0]
        if flag in DANGEROUS_EXTRA_VLLM_FLAGS:
            raise ValueError(f"Disallowed extra_vllm_args flag: {flag}")
        if flag.startswith("--attention-config."):
            continue
        if flag in ALLOWED_EXTRA_VLLM_FLAGS:
            continue
        raise ValueError(f"Unsupported extra_vllm_args flag: {flag}")


def build_ssh_tunnel_command(
    remote_host: str,
    remote_port: int = 22,
    remote_user: str = "root",
    ssh_key_path: Optional[str] = None,
    port_mappings: Tuple[Tuple[int, int], ...] = (
        (18000, 8000),
        (18001, 8001),
        (18090, 8090),
    ),
) -> List[str]:
    """Build an OpenSSH local port-forwarding command list (`-L local:127.0.0.1:remote`)."""
    host = (remote_host or "").strip()
    if not host:
        raise ValueError("remote_host must be non-empty when building an SSH tunnel command.")
    user = (remote_user or "root").strip()

    cmd: List[str] = [
        "ssh",
        "-N",
        "-T",
        "-o",
        "ExitOnForwardFailure=yes",
        "-o",
        "ServerAliveInterval=30",
        "-o",
        "ServerAliveCountMax=3",
        "-p",
        str(int(remote_port)),
    ]
    if ssh_key_path and str(ssh_key_path).strip():
        cmd.extend(["-i", str(ssh_key_path).strip()])
    for local_port, remote_target_port in port_mappings:
        cmd.extend(["-L", f"{int(local_port)}:127.0.0.1:{int(remote_target_port)}"])
    cmd.append(f"{user}@{host}")
    return cmd


def _query_gpu_telemetry() -> List[Dict[str, Any]]:
    """Query `nvidia-smi` for per-GPU VRAM and utilization metrics; returns `[]` if unavailable."""
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return []
    try:
        proc = subprocess.run(
            [
                nvidia_smi,
                "--query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5.0,
            check=False,
        )
    except Exception:
        return []

    if proc.returncode != 0:
        return []

    gpus: List[Dict[str, Any]] = []
    for line in (proc.stdout or "").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 6:
            continue
        try:
            gpus.append(
                {
                    "index": int(parts[0]),
                    "name": parts[1],
                    "memory_total_mb": int(float(parts[2])),
                    "memory_used_mb": int(float(parts[3])),
                    "memory_free_mb": int(float(parts[4])),
                    "utilization_pct": int(float(parts[5])),
                }
            )
        except ValueError:
            continue
    return gpus


def _read_db_phase_stats(db_path: Path) -> Dict[str, int]:
    """Read v2 phase or task status counts safely from `run_state.sqlite` without locking writers."""
    if not db_path.is_file():
        return {}
    try:
        db_uri = f"{db_path.resolve().as_uri()}?mode=ro"
        conn = sqlite3.connect(db_uri, uri=True, timeout=2.0)
        conn.row_factory = sqlite3.Row
        try:
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(page_tasks)").fetchall()}
            col = "v2_phase" if "v2_phase" in cols else "status"
            rows = conn.execute(
                f"SELECT COALESCE({col}, 'pending') AS phase_key, COUNT(*) AS cnt FROM page_tasks GROUP BY phase_key"
            ).fetchall()
            return {str(r["phase_key"]): int(r["cnt"]) for r in rows}
        finally:
            conn.close()
    except Exception:
        return {}


class RemoteControlDaemon:
    """
    Lightweight Starlette/Uvicorn control daemon exposing remote GPU status,
    pipeline phase telemetry, and storage sync manifests.
    """

    def __init__(
        self,
        workspace_dir: Path | str = "/workspace/gp-newspaper-ocr",
        db_path: Optional[Path] = None,
        input_dir: Optional[Path] = None,
        output_dir: Optional[Path] = None,
        host: str = "127.0.0.1",
        port: int = 8090,
        active_phase_provider: Optional[Callable[[], Optional[str]]] = None,
        hf_home: Optional[str] = None,
        mock_mode: bool = False,
        auth_token: Optional[str] = None,
    ) -> None:
        self.workspace_dir = Path(workspace_dir)
        self.output_dir = Path(output_dir) if output_dir else self.workspace_dir / "output_dataset"
        self.input_dir = Path(input_dir) if input_dir else self.workspace_dir / "data" / "input"
        self.db_path = Path(db_path) if db_path else self.output_dir / "run_state.sqlite"
        self.host = host
        self.port = int(port)
        self.active_phase_provider = active_phase_provider
        self.hf_home = hf_home
        self.mock_mode = bool(mock_mode)
        self.auth_token = (
            auth_token if auth_token is not None else os.getenv("V2_REMOTE_DAEMON_TOKEN", "")
        ).strip()
        if not self.auth_token:
            logger.warning(
                "[v2-daemon] V2_REMOTE_DAEMON_TOKEN is not set; /phase/start and /phase/stop "
                "will accept unauthenticated local requests (compatibility mode)."
            )
        self._sync = RemoteStorageSync(
            local_input_dir=self.input_dir,
            local_output_dir=self.output_dir,
            local_db_path=self.db_path,
            remote_workspace_dir=str(self.workspace_dir),
        )
        self._vllm_manager: Optional[VLLMPhaseLifecycleManager] = None
        self._phase_override: Optional[str] = None
        self._phase_lock: Optional[asyncio.Lock] = None
        self._phase_lock_loop: Optional[asyncio.AbstractEventLoop] = None
        self._app: Optional[Starlette] = None
        self._server: Any = None
        self._thread: Optional[threading.Thread] = None

    def _get_phase_lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        if self._phase_lock is None or self._phase_lock_loop is not loop:
            self._phase_lock = asyncio.Lock()
            self._phase_lock_loop = loop
        return self._phase_lock

    def _unauthorized_response(self, request: Request) -> Optional[JSONResponse]:
        """토큰이 설정된 경우 Bearer 인증 실패 시 HTTP 401 응답을 반환합니다."""
        if not self.auth_token:
            return None
        header = request.headers.get("authorization", "") or ""
        provided = ""
        if header.lower().startswith("bearer "):
            provided = header[len("Bearer ") :].strip()
        if provided and hmac.compare_digest(
            provided.encode("utf-8"), self.auth_token.encode("utf-8")
        ):
            return None
        return JSONResponse(
            {"status": "error", "error": "unauthorized"},
            status_code=401,
        )

    def _get_vllm_manager(self) -> VLLMPhaseLifecycleManager:
        if self._vllm_manager is None:
            resolved_hf = self.hf_home
            if not resolved_hf:
                ws_name = self.workspace_dir.name
                resolved_hf = str(
                    self.workspace_dir.parent / "hf_cache"
                    if ws_name == "gp-newspaper-ocr"
                    else self.workspace_dir / "hf_cache"
                )
            self._vllm_manager = VLLMPhaseLifecycleManager(
                mock_mode=self.mock_mode,
                hf_home=resolved_hf,
                host="127.0.0.1",
            )
        return self._vllm_manager

    def _resolve_active_phase(self) -> Optional[str]:
        if self._phase_override:
            return self._phase_override
        if self.active_phase_provider is not None:
            try:
                val = self.active_phase_provider()
                if val:
                    return str(val)
            except Exception:
                pass
        marker = self.workspace_dir / ".v2_active_phase"
        if marker.is_file():
            try:
                text = marker.read_text(encoding="utf-8").strip()
                return text or None
            except OSError:
                return None
        return None

    def get_health(self) -> Dict[str, Any]:
        """Return daemon liveness payload."""
        return {
            "status": "ok",
            "service": "gp-newspaper-ocr-v2-daemon",
            "workspace_dir": str(self.workspace_dir),
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        }

    def get_status(self) -> Dict[str, Any]:
        """Return GPU VRAM telemetry, active v2 phase, DB phase stats, and free disk space."""
        gpus = _query_gpu_telemetry()
        try:
            disk_free_gb = _local_disk_free_gb(self.workspace_dir)
        except Exception:
            disk_free_gb = 0.0

        return {
            "status": "ok",
            "workspace_dir": str(self.workspace_dir),
            "gpu_count": len(gpus),
            "gpu_available": len(gpus) > 0,
            "gpus": gpus,
            "active_phase": self._resolve_active_phase(),
            "phase_stats": _read_db_phase_stats(self.db_path),
            "disk_free_gb": disk_free_gb,
        }

    def get_sync_manifest(self, target: str = "input") -> Dict[str, Any]:
        """Compute and return the file manifest (`input` or `output`) for incremental sync."""
        normalized_target = (target or "input").strip().lower()
        if normalized_target == "output":
            db_name = self.db_path.name
            manifest = self._sync.compute_manifest(
                self.output_dir,
                exclude_prefixes=(".v2_staging", ".sync_archives"),
                exclude_names=(f"{db_name}-wal", f"{db_name}-shm", f"{db_name}-journal"),
            )
            root_dir = self.output_dir
        else:
            normalized_target = "input"
            manifest = self._sync.compute_manifest(self.input_dir)
            root_dir = self.input_dir

        return {
            "target": normalized_target,
            "root_dir": str(root_dir),
            "file_count": len(manifest),
            "total_bytes": sum(int(v.get("size", 0)) for v in manifest.values()),
            "files": manifest,
        }

    async def _http_health(self, request: Request) -> JSONResponse:
        return JSONResponse(self.get_health())

    async def _http_status(self, request: Request) -> JSONResponse:
        return JSONResponse(self.get_status())

    async def _http_sync_manifest(self, request: Request) -> JSONResponse:
        target = request.query_params.get("target", "input")
        return JSONResponse(self.get_sync_manifest(target=target))

    async def _http_phase_start(self, request: Request) -> JSONResponse:
        unauthorized = self._unauthorized_response(request)
        if unauthorized is not None:
            return unauthorized
        try:
            body = await request.json()
        except Exception:
            body = {}
        if not isinstance(body, dict):
            return JSONResponse({"status": "error", "error": "JSON object required"}, status_code=400)

        try:
            if body.get("repo_id"):
                raw_extra = body.get("extra_vllm_args")
                if raw_extra is None:
                    extra_args: List[str] = []
                elif isinstance(raw_extra, str):
                    extra_args = shlex.split(raw_extra)
                elif isinstance(raw_extra, (list, tuple)):
                    extra_args = [str(a) for a in raw_extra]
                else:
                    raise ValueError("extra_vllm_args must be a list of strings")

                validate_extra_vllm_args(extra_args)

                spec = StageModelSpec(
                    stage_id=str(body.get("stage_id") or "custom"),
                    role=str(body.get("role") or "remote-daemon"),
                    repo_id=str(body["repo_id"]),
                    parallel_mode=str(body.get("parallel_mode") or "dp2"),  # type: ignore[arg-type]
                    dtype=str(body.get("dtype") or "bfloat16"),  # type: ignore[arg-type]
                    max_model_len=int(body.get("max_model_len") or 16384),
                    gpu_memory_utilization=float(body.get("gpu_memory_utilization") or 0.90),
                    temperature=float(body.get("temperature") or 0.0),
                    guided_json=bool(body.get("guided_json", True)),
                    multimodal=bool(body.get("multimodal", True)),
                    extra_vllm_args=extra_args,
                )
            else:
                profile_name = str(body.get("profile") or "v2-100k")
                stage_id = str(body.get("stage_id") or "stage1b_grouping")
                commercial = bool(body.get("commercial_license", False))
                spec = get_v2_profile(profile_name, commercial_license=commercial).get_stage(stage_id)
        except Exception as exc:
            return JSONResponse({"status": "error", "error": str(exc)}, status_code=400)

        try:
            async with self._get_phase_lock():
                endpoints = await self._get_vllm_manager().start_phase_servers(spec)
                self._phase_override = spec.stage_id
                marker = self.workspace_dir / ".v2_active_phase"
                try:
                    self.workspace_dir.mkdir(parents=True, exist_ok=True)
                    marker.write_text(spec.stage_id, encoding="utf-8")
                except OSError:
                    pass
                return JSONResponse(
                    {
                        "status": "ok",
                        "stage_id": spec.stage_id,
                        "repo_id": spec.repo_id,
                        "parallel_mode": spec.parallel_mode,
                        "endpoints": endpoints,
                    }
                )
        except Exception as exc:
            return JSONResponse({"status": "error", "error": str(exc)}, status_code=500)

    async def _http_phase_stop(self, request: Request) -> JSONResponse:
        unauthorized = self._unauthorized_response(request)
        if unauthorized is not None:
            return unauthorized
        async with self._get_phase_lock():
            await self._get_vllm_manager().stop_current_phase()
            self._phase_override = None
            marker = self.workspace_dir / ".v2_active_phase"
            try:
                marker.unlink(missing_ok=True)
            except OSError:
                pass
            return JSONResponse({"status": "ok", "stopped": True})

    async def _on_shutdown(self) -> None:
        if self._vllm_manager is not None:
            try:
                await self._vllm_manager.stop_current_phase()
            except Exception as exc:  # noqa: BLE001
                logger.warning("[v2-daemon] Shutdown cleanup warning: %s", exc)

    def build_app(self) -> Starlette:
        """Construct the Starlette ASGI application."""
        if not _HAS_STARLETTE or Route is None:
            raise ImportError(
                "starlette is required to run RemoteControlDaemon ASGI endpoints (`pip install starlette uvicorn`)."
            )

        @asynccontextmanager
        async def _lifespan(_app: Starlette) -> AsyncIterator[None]:
            try:
                yield
            finally:
                await self._on_shutdown()

        routes = [
            Route("/health", endpoint=self._http_health, methods=["GET"]),
            Route("/status", endpoint=self._http_status, methods=["GET"]),
            Route("/sync/manifest", endpoint=self._http_sync_manifest, methods=["GET"]),
            Route("/phase/start", endpoint=self._http_phase_start, methods=["POST"]),
            Route("/phase/stop", endpoint=self._http_phase_stop, methods=["POST"]),
        ]
        return Starlette(routes=routes, lifespan=_lifespan)

    @property
    def app(self) -> Starlette:
        if self._app is None:
            self._app = self.build_app()
        return self._app

    def serve(self) -> None:
        """Run the Uvicorn HTTP daemon in the foreground."""
        import uvicorn

        uvicorn.run(self.app, host=self.host, port=self.port, log_level="info")

    def start_background(self) -> None:
        """Start the Uvicorn HTTP server on a background daemon thread."""
        import uvicorn

        if self._thread is not None and self._thread.is_alive():
            return
        config = uvicorn.Config(self.app, host=self.host, port=self.port, log_level="warning")
        self._server = uvicorn.Server(config)
        self._thread = threading.Thread(target=self._server.run, daemon=True)
        self._thread.start()

    def stop_background(self, timeout_sec: float = 5.0) -> None:
        """Signal the background Uvicorn server to exit cleanly."""
        if self._server is not None:
            self._server.should_exit = True
        if self._thread is not None:
            self._thread.join(timeout=timeout_sec)
        self._server = None
        self._thread = None
