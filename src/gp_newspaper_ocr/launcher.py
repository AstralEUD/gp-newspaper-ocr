"""로컬 GPU LLM(Ollama) 서버와 Streamlit UI를 함께 기동·감시하는 런처.

사용: ``newspaper-ocr serve`` (또는 ``start_app.bat``)
- 전용 포트(기본 11500)에 Ollama 인스턴스를 띄워 컨텍스트/병렬도 설정을 확실히 적용합니다.
- 모델 준비(pull) -> 워밍업 -> Streamlit 기동 -> 감시(자동 재기동) -> 종료 시 자식 프로세스 정리.
"""

from __future__ import annotations

import atexit
import logging
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import urlparse

import httpx

from gp_newspaper_ocr.config import DEFAULT_LOCAL_LLM_MODEL, settings
from gp_newspaper_ocr.engine.local_llm import (
    check_local_llm_health,
    parse_local_model_id,
)

logger = logging.getLogger("gp_newspaper_ocr.launcher")

# balanced 프로파일에 필요한 최소 여유 VRAM(MiB). 미만이면 safe 로 자동 하향
MIN_FREE_VRAM_BALANCED_MB = 9000
RESTART_LIMIT = 3
RESTART_WINDOW_SEC = 600.0
HEALTH_INTERVAL_SEC = 15.0

PROFILES: Dict[str, Dict[str, int]] = {
    "balanced": {"context": 12288, "parallel": 2},
    "safe": {"context": 8192, "parallel": 1},
}


@dataclass
class LauncherConfig:
    model: str = DEFAULT_LOCAL_LLM_MODEL
    profile: str = "balanced"
    streamlit_port: int = 8501
    no_llm: bool = False
    app_path: Path = field(
        default_factory=lambda: Path(__file__).resolve().parent / "ui" / "app.py"
    )
    base_url: str = field(default_factory=lambda: settings.local_llm_base_url)
    keep_alive: str = field(default_factory=lambda: settings.local_llm_keep_alive)

    @property
    def context(self) -> int:
        # balanced 는 사용자 설정값을 존중, safe 는 프로파일 고정값
        if self.profile == "balanced":
            return int(settings.local_llm_context)
        return PROFILES[self.profile]["context"]

    @property
    def parallel(self) -> int:
        if self.profile == "balanced":
            return int(settings.local_llm_parallel)
        return PROFILES[self.profile]["parallel"]

    @property
    def host_port(self) -> str:
        parsed = urlparse(self.base_url)
        return parsed.netloc or "127.0.0.1:11500"

    @property
    def server_root(self) -> str:
        return f"http://{self.host_port}"


# ----------------------------------------------------------------------
# 순수 함수 (테스트 용이)
# ----------------------------------------------------------------------
def find_ollama_exe() -> Optional[Path]:
    """PATH -> %LOCALAPPDATA%\\Programs\\Ollama 순으로 ollama 실행 파일을 찾습니다."""
    found = shutil.which("ollama")
    if found:
        return Path(found)
    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        cand = Path(local_app) / "Programs" / "Ollama" / "ollama.exe"
        if cand.exists():
            return cand
    return None


def build_ollama_env(cfg: LauncherConfig, base_env: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """전용 Ollama 인스턴스 환경변수를 구성합니다."""
    env = dict(base_env if base_env is not None else os.environ)
    env.update(
        {
            "OLLAMA_HOST": cfg.host_port,
            "OLLAMA_CONTEXT_LENGTH": str(cfg.context),
            "OLLAMA_NUM_PARALLEL": str(cfg.parallel),
            "OLLAMA_KEEP_ALIVE": cfg.keep_alive,
            "OLLAMA_MAX_LOADED_MODELS": "1",
            "OLLAMA_FLASH_ATTENTION": "1",
            "OLLAMA_KV_CACHE_TYPE": "q8_0",
        }
    )
    return env


def choose_profile(requested: str, free_vram_mb: Optional[int]) -> str:
    """가용 VRAM 이 부족하면 balanced -> safe 로 자동 하향합니다."""
    if requested not in PROFILES:
        requested = "balanced"
    if requested == "balanced" and free_vram_mb is not None and free_vram_mb < MIN_FREE_VRAM_BALANCED_MB:
        return "safe"
    return requested


def get_free_vram_mb() -> Optional[int]:
    """nvidia-smi 로 첫 번째 GPU 의 여유 VRAM(MiB)을 조회합니다(실패 시 None)."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if out.returncode != 0:
            return None
        return int(out.stdout.strip().splitlines()[0].strip())
    except Exception:
        return None


def is_port_in_use(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(1.0)
        return s.connect_ex((host, port)) == 0


def is_server_up(server_root: str, timeout: float = 2.0, transport: Optional[httpx.BaseTransport] = None) -> bool:
    try:
        with httpx.Client(timeout=timeout, transport=transport) as c:
            return c.get(f"{server_root}/api/tags").status_code == 200
    except Exception:
        return False


def kill_process_tree(proc: Optional[subprocess.Popen]) -> None:
    """자식 프로세스 트리만 종료합니다(Windows: taskkill /T)."""
    if proc is None or proc.poll() is not None:
        return
    try:
        if sys.platform == "win32":
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                capture_output=True,
                timeout=15,
            )
        else:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
    except Exception as exc:  # noqa: BLE001
        logger.warning("프로세스 종료 중 경고: %s", exc)


def _rotate_log_file(log_path: Path, max_bytes: int = 10_000_000, backup_count: int = 3) -> None:
    """로그 파일이 상한 크기를 넘으면 순환 백업(.1~.N)으로 로테이션합니다."""
    try:
        if not log_path.exists() or log_path.stat().st_size < max_bytes:
            return
        for idx in range(backup_count, 0, -1):
            src = log_path if idx == 1 else log_path.with_name(f"{log_path.name}.{idx - 1}")
            dst = log_path.with_name(f"{log_path.name}.{idx}")
            if not src.exists():
                continue
            if idx == backup_count and dst.exists():
                dst.unlink(missing_ok=True)
            if idx < backup_count or not dst.exists():
                src.replace(dst)
    except OSError:
        pass


class RestartLimiter:
    """윈도우 내 재기동 횟수를 제한합니다."""

    def __init__(self, limit: int = RESTART_LIMIT, window_sec: float = RESTART_WINDOW_SEC):
        self.limit = limit
        self.window_sec = window_sec
        self._stamps: List[float] = []

    def allow(self, now: Optional[float] = None) -> bool:
        t = time.monotonic() if now is None else now
        self._stamps = [s for s in self._stamps if t - s < self.window_sec]
        if len(self._stamps) >= self.limit:
            return False
        self._stamps.append(t)
        return True


# ----------------------------------------------------------------------
# 런처 본체
# ----------------------------------------------------------------------
class ServeSupervisor:
    def __init__(self, cfg: LauncherConfig):
        self.cfg = cfg
        self.ollama_exe: Optional[Path] = None
        self.ollama_proc: Optional[subprocess.Popen] = None
        self.streamlit_proc: Optional[subprocess.Popen] = None
        self._owns_ollama = False
        self._limiter = RestartLimiter()
        self._model_id = parse_local_model_id(cfg.model)
        self._ollama_log = None
        self._shutdown_lock = threading.Lock()
        self._shutting_down = False
        self._win_ctrl_handler = None

    # -- Ollama ---------------------------------------------------------
    def _start_ollama(self) -> bool:
        assert self.ollama_exe is not None
        env = build_ollama_env(self.cfg)
        flags = 0
        if sys.platform == "win32":
            flags = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
        log_dir = Path(settings.dataset_output_dir) / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_file = log_dir / "ollama_server.log"
        if self._ollama_log is None:
            _rotate_log_file(log_file)
            self._ollama_log = open(log_file, "ab")
        self.ollama_proc = subprocess.Popen(
            [str(self.ollama_exe), "serve"],
            env=env,
            stdout=self._ollama_log,
            stderr=subprocess.STDOUT,
            creationflags=flags,
        )
        self._owns_ollama = True
        for _ in range(60):
            if is_server_up(self.cfg.server_root):
                return True
            if self.ollama_proc.poll() is not None:
                return False
            time.sleep(1.0)
        return False

    def _ensure_model(self) -> bool:
        health = check_local_llm_health(self.cfg.model, base_url=self.cfg.base_url)
        if health.ok and health.model_present:
            return True
        logger.info("모델 '%s' 다운로드(pull) 시작 (최초 1회, 수 GB)...", self._model_id)
        env = build_ollama_env(self.cfg)
        res = subprocess.run([str(self.ollama_exe), "pull", self._model_id], env=env)
        return res.returncode == 0

    def _warm_up(self) -> None:
        """모델을 VRAM 에 적재하고 컨텍스트 길이를 검증합니다."""
        try:
            with httpx.Client(timeout=httpx.Timeout(240.0, connect=10.0)) as c:
                c.post(
                    f"{self.cfg.server_root}/api/generate",
                    json={"model": self._model_id, "prompt": "", "keep_alive": -1},
                ).raise_for_status()
        except Exception as exc:  # noqa: BLE001
            logger.warning("워밍업 실패(첫 요청 시 지연될 수 있음): %s", exc)
            return
        health = check_local_llm_health(self.cfg.model, base_url=self.cfg.base_url)
        logger.info("로컬 LLM 상태: %s", health.summary)
        if health.loaded_context and health.loaded_context < self.cfg.context:
            logger.warning(
                "적재 컨텍스트(%s) < 설정(%s): 이미 다른 설정으로 기동된 서버일 수 있습니다.",
                health.loaded_context,
                self.cfg.context,
            )

    def _setup_llm(self) -> bool:
        self.ollama_exe = find_ollama_exe()
        if self.ollama_exe is None:
            logger.error(
                "Ollama 를 찾을 수 없습니다. `winget install Ollama.Ollama` 로 설치하거나 --no-llm 으로 실행하세요."
            )
            return False
        free_vram = get_free_vram_mb()
        chosen = choose_profile(self.cfg.profile, free_vram)
        if chosen != self.cfg.profile:
            logger.warning(
                "여유 VRAM %s MiB 부족 -> '%s' 프로파일로 자동 하향합니다.", free_vram, chosen
            )
            self.cfg.profile = chosen
        if is_server_up(self.cfg.server_root):
            logger.info("기존 서버(%s)를 재사용합니다 (직접 종료하지 않음).", self.cfg.server_root)
            self._owns_ollama = False
        else:
            logger.info(
                "Ollama 기동: %s (context=%s, parallel=%s, profile=%s)",
                self.cfg.host_port,
                self.cfg.context,
                self.cfg.parallel,
                self.cfg.profile,
            )
            if not self._start_ollama():
                logger.error("Ollama 서버 기동에 실패했습니다. output_dataset/logs/ollama_server.log 를 확인하세요.")
                return False
        if not self._ensure_model():
            logger.error("모델 준비에 실패했습니다: %s", self._model_id)
            return False
        self._warm_up()
        return True

    def _ensure_layout_model(self) -> None:
        if not getattr(settings, "enable_local_layout_hint", False):
            return
        try:
            from gp_newspaper_ocr.engine.local_layout import (
                default_layout_model_path,
                get_local_layout_detector,
            )

            path = default_layout_model_path()
            if not path.exists():
                logger.info("로컬 GPU 레이아웃 모델(DocLayout-YOLO ONNX, ~75MB) 다운로드 중...")
                get_local_layout_detector(auto_download=True)._ensure_session()
        except Exception as exc:  # noqa: BLE001
            logger.warning("로컬 레이아웃 모델 준비 건너뜀: %s", exc)

    # -- Streamlit ------------------------------------------------------
    def _streamlit_env(self) -> Dict[str, str]:
        env = dict(os.environ)
        env["GP_LAUNCHER_MANAGED"] = "1"
        env["LOCAL_LLM_BASE_URL"] = self.cfg.base_url
        env["LOCAL_LLM_CONTEXT"] = str(self.cfg.context)
        env["LOCAL_LLM_PARALLEL"] = str(self.cfg.parallel)
        return env

    def _start_streamlit(self) -> None:
        cmd = [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(self.cfg.app_path),
            "--server.headless",
            "true",
            "--server.port",
            str(self.cfg.streamlit_port),
        ]
        self.streamlit_proc = subprocess.Popen(cmd, env=self._streamlit_env())
        logger.info("Streamlit 기동: http://localhost:%s (pid=%s)", self.cfg.streamlit_port, self.streamlit_proc.pid)

    # -- 감시 -----------------------------------------------------------
    def _check_llm(self, fail_count: int) -> int:
        if is_server_up(self.cfg.server_root):
            return 0
        fail_count += 1
        if fail_count < 3:
            return fail_count
        logger.warning("로컬 LLM 서버 응답 없음(연속 %s회).", fail_count)
        if self._owns_ollama and self._limiter.allow():
            logger.warning("Ollama 자동 재기동 시도...")
            kill_process_tree(self.ollama_proc)
            if self._start_ollama():
                self._warm_up()
                return 0
        elif self._owns_ollama:
            logger.error("재기동 한도 초과: 배치는 폴백 모델로 동작합니다.")
        return fail_count

    def _install_shutdown_hooks(self) -> None:
        """SIGTERM/SIGBREAK 및 Windows 콘솔 창 닫기(X) 시 자식 프로세스를 안전하게 종료합니다."""
        atexit.register(self.shutdown)

        def _on_signal(_signum, _frame):
            self.shutdown()
            raise SystemExit(0)

        for sig_name in ("SIGTERM", "SIGBREAK"):
            sig = getattr(signal, sig_name, None)
            if sig is not None:
                try:
                    signal.signal(sig, _on_signal)
                except (ValueError, OSError):
                    pass

        if sys.platform == "win32":
            try:
                import ctypes

                handler_type = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_uint)

                def _console_ctrl_handler(ctrl_type: int) -> bool:
                    # CTRL_CLOSE_EVENT=2, CTRL_LOGOFF_EVENT=5, CTRL_SHUTDOWN_EVENT=6
                    if ctrl_type in (2, 5, 6):
                        self.shutdown()
                    return False

                self._win_ctrl_handler = handler_type(_console_ctrl_handler)
                ctypes.windll.kernel32.SetConsoleCtrlHandler(self._win_ctrl_handler, True)
            except Exception:
                self._win_ctrl_handler = None

    def _uninstall_shutdown_hooks(self) -> None:
        try:
            atexit.unregister(self.shutdown)
        except Exception:
            pass
        if sys.platform == "win32" and self._win_ctrl_handler is not None:
            try:
                import ctypes

                ctypes.windll.kernel32.SetConsoleCtrlHandler(self._win_ctrl_handler, False)
            except Exception:
                pass
            self._win_ctrl_handler = None

    def run(self) -> int:
        if is_port_in_use(self.cfg.streamlit_port):
            logger.error("포트 %s 가 이미 사용 중입니다. --port 로 다른 포트를 지정하세요.", self.cfg.streamlit_port)
            return 2
        self._install_shutdown_hooks()
        llm_ready = False
        if not self.cfg.no_llm:
            llm_ready = self._setup_llm()
            if not llm_ready:
                logger.warning("로컬 LLM 없이 UI 만 기동합니다 (교열은 폴백 모델 사용).")
        self._ensure_layout_model()
        try:
            self._start_streamlit()
            fail_count = 0
            while self.streamlit_proc.poll() is None:
                time.sleep(HEALTH_INTERVAL_SEC)
                if llm_ready:
                    fail_count = self._check_llm(fail_count)
            return int(self.streamlit_proc.returncode or 0)
        except KeyboardInterrupt:
            logger.info("종료 신호 수신, 정리 중...")
            return 0
        finally:
            self.shutdown()
            self._uninstall_shutdown_hooks()

    def shutdown(self) -> None:
        with self._shutdown_lock:
            if self._shutting_down:
                return
            self._shutting_down = True
            kill_process_tree(self.streamlit_proc)
            if self._owns_ollama:
                kill_process_tree(self.ollama_proc)
            if self._ollama_log is not None:
                try:
                    self._ollama_log.close()
                except Exception:
                    pass
                self._ollama_log = None


def _setup_logging() -> None:
    log_dir = Path(settings.dataset_output_dir) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger("gp_newspaper_ocr.launcher")
    root.setLevel(logging.INFO)
    if root.handlers:
        return
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    fh = RotatingFileHandler(log_dir / "launcher.log", maxBytes=1_000_000, backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    root.addHandler(fh)
    root.addHandler(sh)


def run_serve(
    model: str = DEFAULT_LOCAL_LLM_MODEL,
    profile: str = "balanced",
    port: int = 8501,
    no_llm: bool = False,
) -> int:
    _setup_logging()
    cfg = LauncherConfig(model=model, profile=profile if profile in PROFILES else "balanced",
                         streamlit_port=port, no_llm=no_llm)
    return ServeSupervisor(cfg).run()
