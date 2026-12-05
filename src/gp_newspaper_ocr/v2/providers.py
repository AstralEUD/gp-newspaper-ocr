from __future__ import annotations

import asyncio
import logging
import os
import shlex
import shutil
from abc import ABC, abstractmethod
from pathlib import Path, PurePosixPath
from typing import Any, Dict, Iterable, List, Optional, Tuple

import httpx
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

DISK_FREE_WARNING_GB = 150.0


class ProviderPreflightReport(BaseModel):
    """Pre-flight verification summary for a local or remote GPU execution target."""

    provider: str
    ok: bool
    gpu_count: int = 0
    gpus: List[str] = Field(default_factory=list)
    free_vram_mb: List[int] = Field(default_factory=list)
    disk_free_gb: float = 0.0
    workspace_dir: str
    endpoints: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    errors: List[str] = Field(default_factory=list)


def _redact_secrets(text: str, secrets: Iterable[Optional[str]]) -> str:
    """Mask secret tokens before logging or returning error strings."""
    cleaned = text or ""
    for secret in secrets:
        token = (secret or "").strip()
        if token:
            cleaned = cleaned.replace(token, "***REDACTED***")
    return cleaned


def _parse_nvidia_smi_output(raw_output: str) -> Tuple[List[str], List[int]]:
    """Parse `nvidia-smi --query-gpu=name,memory.free --format=csv,noheader,nounits` output."""
    gpus: List[str] = []
    free_vram_mb: List[int] = []
    for line in (raw_output or "").splitlines():
        stripped = line.strip()
        if not stripped or "," not in stripped:
            continue
        name_part, mem_part = stripped.rsplit(",", 1)
        gpu_name = name_part.strip()
        if not gpu_name:
            continue
        gpus.append(gpu_name)
        try:
            free_vram_mb.append(int(float(mem_part.strip())))
        except ValueError:
            free_vram_mb.append(0)
    return gpus, free_vram_mb


def _parse_df_pk_free_gb(raw_output: str) -> float:
    """Parse POSIX `df -Pk` output and return available space in GiB."""
    lines = [ln.strip() for ln in (raw_output or "").splitlines() if ln.strip()]
    for ln in reversed(lines):
        if ln.lower().startswith("filesystem"):
            continue
        parts = ln.split()
        # Filesystem 1024-blocks Used Available Capacity Mounted-on
        if len(parts) >= 4:
            try:
                avail_kb = int(parts[3])
                return round(avail_kb / (1024.0 * 1024.0), 2)
            except ValueError:
                continue
    return 0.0


def _local_disk_free_gb(target_path: Path) -> float:
    """Return free disk space in GiB for the nearest existing ancestor of `target_path`."""
    probe = target_path.resolve() if target_path.exists() else target_path
    while not probe.exists():
        if probe.parent == probe:
            probe = Path.cwd()
            break
        probe = probe.parent
    usage = shutil.disk_usage(probe)
    return round(usage.free / (1024.0**3), 2)


async def _run_subprocess(
    cmd: List[str],
    env: Optional[Dict[str, str]] = None,
    timeout_sec: float = 20.0,
) -> Tuple[int, str, str]:
    """Run an external CLI command asynchronously without blocking the event loop."""
    proc_env = os.environ.copy()
    if env:
        proc_env.update(env)
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=proc_env,
    )
    try:
        stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout_sec)
    except asyncio.TimeoutError:
        if proc.returncode is None:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
        try:
            await proc.wait()
        except BaseException:
            pass
        raise TimeoutError(f"Command timed out after {timeout_sec:.0f}s: {cmd[0]}")
    except BaseException:
        if proc.returncode is None:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
        try:
            await proc.wait()
        except BaseException:
            pass
        raise
    return (
        int(proc.returncode or 0),
        stdout_b.decode("utf-8", errors="replace"),
        stderr_b.decode("utf-8", errors="replace"),
    )


class CloudGPUProvider(ABC):
    """Abstract base class for local and cloud 2x H100 GPU execution providers."""

    provider_name: str = "base"

    def __init__(
        self,
        workspace_dir: str = "/workspace/gp-newspaper-ocr",
        hf_cache_dir: Optional[str] = None,
        execution_mode: str = "on_pod",
        endpoints: Optional[List[str]] = None,
        ssh_host: Optional[str] = None,
        ssh_port: int = 22,
        ssh_user: str = "root",
        ssh_key_path: Optional[str] = None,
        tunnel_port_offset: int = 10000,
        **_: Any,
    ) -> None:
        self.workspace_dir = str(workspace_dir or "/workspace/gp-newspaper-ocr")
        self.hf_cache_dir = hf_cache_dir
        self.execution_mode = (execution_mode or "on_pod").strip().lower()
        self.endpoints_override = [e.strip() for e in (endpoints or []) if e and e.strip()]
        self.ssh_host = (ssh_host or "").strip() or None
        self.ssh_port = int(ssh_port or 22)
        self.ssh_user = (ssh_user or "root").strip()
        self.ssh_key_path = (ssh_key_path or "").strip() or None
        self.tunnel_port_offset = int(tunnel_port_offset)

    def _redact(self, text: str) -> str:
        """예외/로그 문자열에서 API 키·SSH 키 경로 등 민감 값을 즉시 마스킹합니다."""
        return _redact_secrets(
            text,
            [getattr(self, "api_key", None), self.ssh_key_path],
        )

    def resolve_endpoints(self, ports: Tuple[int, ...] = (8000, 8001)) -> List[str]:
        """Return OpenAI-compatible vLLM base URLs for the active execution mode."""
        if self.endpoints_override:
            return list(self.endpoints_override)
        if self.execution_mode == "remote_tunnel":
            return [f"http://127.0.0.1:{int(p) + self.tunnel_port_offset}/v1" for p in ports]
        return [f"http://127.0.0.1:{int(p)}/v1" for p in ports]

    def resolve_workspace_paths(self) -> Dict[str, Path]:
        """Resolve standard data, staging, Hugging Face cache, and SQLite DB paths."""
        ws = Path(self.workspace_dir)
        if self.hf_cache_dir:
            hf_cache = Path(self.hf_cache_dir)
        elif ws.name == "gp-newspaper-ocr":
            hf_cache = ws.parent / "hf_cache"
        else:
            hf_cache = ws / "hf_cache"

        output_dir = ws / "output_dataset"
        return {
            "input": ws / "data" / "input",
            "output": output_dir,
            "staging": output_dir / ".v2_staging",
            "hf_cache": hf_cache,
            "db": output_dir / "run_state.sqlite",
        }

    def build_ssh_base_args(self) -> List[str]:
        """Build common OpenSSH target arguments (without remote command)."""
        if not self.ssh_host:
            raise ValueError("ssh_host is required for remote SSH execution.")
        args = [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "StrictHostKeyChecking=accept-new",
            "-o",
            "ConnectTimeout=10",
            "-p",
            str(self.ssh_port),
        ]
        if self.ssh_key_path:
            args.extend(["-i", self.ssh_key_path])
        args.append(f"{self.ssh_user}@{self.ssh_host}")
        return args

    def _is_on_pod_environment(self) -> bool:
        ws = Path(self.workspace_dir)
        return self.ssh_host is None and (ws.exists() or Path("/workspace").exists())

    async def _probe_local_environment(
        self, require_gpu: bool
    ) -> Tuple[List[str], List[int], float, List[str], List[str]]:
        gpus: List[str] = []
        free_vram_mb: List[int] = []
        warnings: List[str] = []
        errors: List[str] = []

        disk_free_gb = 0.0
        try:
            disk_free_gb = _local_disk_free_gb(Path(self.workspace_dir))
        except Exception as exc:
            warnings.append(f"Disk space check failed: {exc}")

        nvidia_smi = shutil.which("nvidia-smi")
        if not nvidia_smi:
            msg = "nvidia-smi is not available on this host."
            if require_gpu:
                errors.append(msg)
            else:
                warnings.append(f"{msg} GPU verification skipped for local mode.")
            return gpus, free_vram_mb, disk_free_gb, warnings, errors

        try:
            rc, out, err = await _run_subprocess(
                [nvidia_smi, "--query-gpu=name,memory.free", "--format=csv,noheader,nounits"],
                timeout_sec=15.0,
            )
        except Exception as exc:
            msg = f"Failed to execute nvidia-smi: {exc}"
            if require_gpu:
                errors.append(msg)
            else:
                warnings.append(msg)
            return gpus, free_vram_mb, disk_free_gb, warnings, errors

        if rc != 0:
            msg = f"nvidia-smi exited with {rc}: {(err or out).strip()}"
            if require_gpu:
                errors.append(msg)
            else:
                warnings.append(msg)
            return gpus, free_vram_mb, disk_free_gb, warnings, errors

        gpus, free_vram_mb = _parse_nvidia_smi_output(out)
        if not gpus:
            msg = "nvidia-smi returned no GPU entries."
            if require_gpu:
                errors.append(msg)
            else:
                warnings.append(msg)
        return gpus, free_vram_mb, disk_free_gb, warnings, errors

    def _can_probe_remote(self) -> bool:
        return bool(self.ssh_host)

    def _build_remote_preflight_script(self) -> str:
        norm_ws = self.workspace_dir.replace("\\", "/")
        quoted_ws = shlex.quote(norm_ws)
        quoted_parent = shlex.quote(str(PurePosixPath(norm_ws).parent))
        return (
            "nvidia-smi --query-gpu=name,memory.free --format=csv,noheader,nounits; "
            "echo '__DISK_SEP__'; "
            f"(df -Pk {quoted_ws} 2>/dev/null || df -Pk {quoted_parent} 2>/dev/null || df -Pk /)"
        )

    @staticmethod
    def _parse_remote_preflight_output(
        rc: int,
        out: str,
        err: str,
    ) -> Tuple[List[str], List[int], float, List[str], List[str]]:
        gpus: List[str] = []
        free_vram_mb: List[int] = []
        disk_free_gb = 0.0
        warnings: List[str] = []
        errors: List[str] = []

        if "__DISK_SEP__" not in out:
            errors.append(f"Remote preflight command failed (exit={rc}): {(err or out).strip()}")
            return gpus, free_vram_mb, disk_free_gb, warnings, errors

        gpu_part, disk_part = out.split("__DISK_SEP__", 1)
        gpus, free_vram_mb = _parse_nvidia_smi_output(gpu_part)
        disk_free_gb = _parse_df_pk_free_gb(disk_part)
        if not gpus:
            errors.append(f"No GPUs detected over SSH ({err.strip() or 'nvidia-smi empty'}).")
        return gpus, free_vram_mb, disk_free_gb, warnings, errors

    async def _probe_remote_ssh(self) -> Tuple[List[str], List[int], float, List[str], List[str]]:
        remote_script = self._build_remote_preflight_script()
        try:
            cmd = self.build_ssh_base_args() + [remote_script]
            rc, out, err = await _run_subprocess(cmd, timeout_sec=20.0)
        except Exception as exc:
            return [], [], 0.0, [], [self._redact(f"SSH preflight check failed: {exc}")]

        return self._parse_remote_preflight_output(rc, out, err)

    async def preflight_check(self) -> ProviderPreflightReport:
        """Check GPU availability, free VRAM, and workspace disk space locally or via SSH."""
        endpoints = self.resolve_endpoints()
        warnings: List[str] = []
        errors: List[str] = []
        gpus: List[str] = []
        free_vram_mb: List[int] = []
        disk_free_gb = 0.0

        if self._can_probe_remote():
            gpus, free_vram_mb, disk_free_gb, warnings, errors = await self._probe_remote_ssh()
        elif self._is_on_pod_environment():
            gpus, free_vram_mb, disk_free_gb, warnings, errors = await self._probe_local_environment(
                require_gpu=True
            )
        else:
            errors.append(
                f"{self.provider_name} remote SSH host is not configured and '{self.workspace_dir}' was not found locally."
            )

        if disk_free_gb < DISK_FREE_WARNING_GB:
            warnings.append(
                f"Low disk space ({disk_free_gb:.1f} GB free < {DISK_FREE_WARNING_GB:.0f} GB recommended for 2x H100 models + crops)."
            )

        return ProviderPreflightReport(
            provider=self.provider_name,
            ok=(len(errors) == 0),
            gpu_count=len(gpus),
            gpus=gpus,
            free_vram_mb=free_vram_mb,
            disk_free_gb=disk_free_gb,
            workspace_dir=self.workspace_dir,
            endpoints=endpoints,
            warnings=warnings,
            errors=errors,
        )

    @abstractmethod
    async def auto_stop_instance(self, dry_run: bool = False) -> Tuple[bool, str]:
        """Stop the remote GPU instance to prevent idle billing."""


class RunpodProvider(CloudGPUProvider):
    """Runpod GPU pod provider supporting proxy URLs, SSH tunnels, runpodctl, and REST/GraphQL stop."""

    provider_name = "runpod"

    def __init__(
        self,
        pod_id: Optional[str] = None,
        api_key: Optional[str] = None,
        use_proxy: bool = False,
        workspace_dir: str = "/workspace/gp-newspaper-ocr",
        **kwargs: Any,
    ) -> None:
        resolved_pod = pod_id or kwargs.pop("runpod_pod_id", None) or os.getenv("RUNPOD_POD_ID", "")
        resolved_key = api_key or kwargs.pop("runpod_api_key", None) or os.getenv("RUNPOD_API_KEY", "")
        super().__init__(workspace_dir=workspace_dir, **kwargs)
        self.pod_id = (resolved_pod or "").strip()
        self.api_key = (resolved_key or "").strip()
        self.use_proxy = bool(use_proxy) or self.execution_mode == "proxy"

    def resolve_proxy_endpoints(self, ports: Tuple[int, ...] = (8000, 8001)) -> List[str]:
        """Return Runpod public proxy endpoints (`https://{pod_id}-{port}.proxy.runpod.net/v1`)."""
        if not self.pod_id:
            raise ValueError("RUNPOD_POD_ID is required to build Runpod proxy endpoints.")
        return [f"https://{self.pod_id}-{int(p)}.proxy.runpod.net/v1" for p in ports]

    def resolve_endpoints(self, ports: Tuple[int, ...] = (8000, 8001)) -> List[str]:
        if self.endpoints_override:
            return list(self.endpoints_override)
        if self.use_proxy and self.pod_id:
            return self.resolve_proxy_endpoints(ports=ports)
        return super().resolve_endpoints(ports=ports)

    async def auto_stop_instance(self, dry_run: bool = False) -> Tuple[bool, str]:
        if not self.pod_id:
            return False, "Runpod pod_id is not configured (set RUNPOD_POD_ID)."
        if dry_run:
            return True, f"[dry-run] Would stop Runpod pod '{self.pod_id}' via runpodctl or Runpod API."

        secrets = [self.api_key]
        cli_errors: List[str] = []

        runpodctl_bin = shutil.which("runpodctl")
        if runpodctl_bin:
            cli_env = {"RUNPOD_API_KEY": self.api_key} if self.api_key else None
            try:
                rc, out, err = await _run_subprocess(
                    [runpodctl_bin, "pod", "stop", self.pod_id],
                    env=cli_env,
                    timeout_sec=30.0,
                )
                if rc == 0:
                    return True, f"Stopped Runpod pod '{self.pod_id}' via runpodctl."
                cli_errors.append(_redact_secrets(f"runpodctl failed (exit={rc}): {(err or out).strip()}", secrets))
            except Exception as exc:
                cli_errors.append(_redact_secrets(f"runpodctl error: {exc}", secrets))

        if not self.api_key:
            detail = "; ".join(cli_errors) if cli_errors else "runpodctl unavailable and RUNPOD_API_KEY not set"
            return False, f"Failed to stop Runpod pod '{self.pod_id}': {detail}."

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        api_errors: List[str] = []

        async with httpx.AsyncClient(timeout=20.0) as client:
            # Prefer Runpod GraphQL podStop mutation (rest.runpod.io/v1 is deprecated)
            try:
                gql_payload = {
                    "query": "mutation ($input: PodStopInput!) { podStop(input: $input) { id desiredStatus } }",
                    "variables": {"input": {"podId": self.pod_id}},
                }
                resp = await client.post(
                    "https://api.runpod.io/graphql",
                    headers=headers,
                    json=gql_payload,
                )
                if 200 <= resp.status_code < 300:
                    body = resp.json()
                    if not body.get("errors") and (body.get("data") or {}).get("podStop"):
                        return True, f"Stopped Runpod pod '{self.pod_id}' via Runpod GraphQL API."
                    api_errors.append(_redact_secrets(f"GraphQL error payload: {body.get('errors')}", secrets))
                else:
                    api_errors.append(_redact_secrets(f"GraphQL status {resp.status_code}", secrets))
            except Exception as exc:
                api_errors.append(_redact_secrets(f"GraphQL error: {exc}", secrets))

            # Fallback to Runpod REST endpoint only if GraphQL fails
            try:
                resp = await client.post(
                    f"https://rest.runpod.io/v1/pods/{self.pod_id}/stop",
                    headers=headers,
                )
                if 200 <= resp.status_code < 300:
                    return True, f"Stopped Runpod pod '{self.pod_id}' via Runpod REST API."
                api_errors.append(_redact_secrets(f"REST status {resp.status_code}", secrets))
            except Exception as exc:
                api_errors.append(_redact_secrets(f"REST error: {exc}", secrets))

        combined = "; ".join(cli_errors + api_errors)
        return False, _redact_secrets(f"Failed to stop Runpod pod '{self.pod_id}': {combined}", secrets)


class VastAIProvider(CloudGPUProvider):
    """Vast.ai GPU instance provider supporting SSH tunnel/direct ports and Vast.ai stop API."""

    provider_name = "vastai"

    def __init__(
        self,
        instance_id: Optional[str] = None,
        api_key: Optional[str] = None,
        workspace_dir: str = "/workspace/gp-newspaper-ocr",
        **kwargs: Any,
    ) -> None:
        resolved_id = instance_id or kwargs.pop("vast_instance_id", None) or os.getenv("VAST_INSTANCE_ID", "")
        resolved_key = api_key or kwargs.pop("vast_api_key", None) or os.getenv("VAST_API_KEY", "")
        super().__init__(workspace_dir=workspace_dir, **kwargs)
        self.instance_id = str(resolved_id or "").strip()
        self.api_key = (resolved_key or "").strip()

    async def auto_stop_instance(self, dry_run: bool = False) -> Tuple[bool, str]:
        if not self.instance_id:
            return False, "Vast.ai instance_id is not configured (set VAST_INSTANCE_ID)."
        if dry_run:
            return True, f"[dry-run] Would stop Vast.ai instance '{self.instance_id}' via vastai CLI or REST API."

        secrets = [self.api_key]
        cli_errors: List[str] = []

        vastai_bin = shutil.which("vastai")
        if vastai_bin:
            cli_env = {"VAST_API_KEY": self.api_key} if self.api_key else None
            try:
                rc, out, err = await _run_subprocess(
                    [vastai_bin, "stop", "instance", self.instance_id],
                    env=cli_env,
                    timeout_sec=30.0,
                )
                if rc == 0:
                    return True, f"Stopped Vast.ai instance '{self.instance_id}' via vastai CLI."
                cli_errors.append(_redact_secrets(f"vastai failed (exit={rc}): {(err or out).strip()}", secrets))
            except Exception as exc:
                cli_errors.append(_redact_secrets(f"vastai error: {exc}", secrets))

        if not self.api_key:
            detail = "; ".join(cli_errors) if cli_errors else "vastai CLI unavailable and VAST_API_KEY not set"
            return False, f"Failed to stop Vast.ai instance '{self.instance_id}': {detail}."

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        try:
            async with httpx.AsyncClient(timeout=20.0) as client:
                resp = await client.put(
                    f"https://console.vast.ai/api/v0/instances/{self.instance_id}/",
                    headers=headers,
                    json={"state": "stopped"},
                )
                if 200 <= resp.status_code < 300:
                    return True, f"Stopped Vast.ai instance '{self.instance_id}' via Vast.ai REST API."
                prefix = "; ".join(cli_errors + [f"HTTP {resp.status_code}"])
                return False, _redact_secrets(
                    f"Failed to stop Vast.ai instance '{self.instance_id}': {prefix}.",
                    secrets,
                )
        except Exception as exc:
            err_msg = _redact_secrets(f"Vast.ai REST error: {exc}", secrets)
            prefix = "; ".join(cli_errors + [err_msg])
            return False, f"Failed to stop Vast.ai instance '{self.instance_id}': {prefix}."


class ThunderComputeProvider(CloudGPUProvider):
    """Thunder Compute GPU provider using `tnr` CLI and SSH tunnel endpoints."""

    provider_name = "thunder"

    def __init__(
        self,
        instance_id: Optional[str] = None,
        api_key: Optional[str] = None,
        workspace_dir: str = "/workspace/gp-newspaper-ocr",
        **kwargs: Any,
    ) -> None:
        resolved_id = (
            instance_id or kwargs.pop("thunder_instance_id", None) or os.getenv("THUNDER_INSTANCE_ID", "")
        )
        resolved_key = api_key or kwargs.pop("thunder_api_key", None) or os.getenv("THUNDER_API_KEY", "")
        super().__init__(workspace_dir=workspace_dir, **kwargs)
        self.instance_id = str(resolved_id or "").strip()
        self.api_key = (resolved_key or "").strip()

    def _can_probe_remote(self) -> bool:
        return bool(self.ssh_host or self.instance_id)

    async def _probe_remote_ssh(self) -> Tuple[List[str], List[int], float, List[str], List[str]]:
        if self.ssh_host:
            return await super()._probe_remote_ssh()
        remote_script = self._build_remote_preflight_script()
        cli_env = {"THUNDER_API_KEY": self.api_key} if self.api_key else None
        try:
            cmd = self.build_tnr_ssh_command(remote_script)
            rc, out, err = await _run_subprocess(cmd, env=cli_env, timeout_sec=25.0)
        except Exception as exc:
            err_msg = _redact_secrets(str(exc), [self.api_key])
            return [], [], 0.0, [], [f"Thunder tnr ssh preflight check failed: {err_msg}"]
        return self._parse_remote_preflight_output(rc, out, err)

    def build_tnr_ssh_command(self, remote_cmd: Optional[str] = None) -> List[str]:
        """Build a `tnr ssh <instance_id>` command list."""
        if not self.instance_id:
            raise ValueError("THUNDER_INSTANCE_ID is required for tnr ssh.")
        cmd = ["tnr", "ssh", self.instance_id]
        if remote_cmd:
            cmd.extend(["--", remote_cmd])
        return cmd

    async def auto_stop_instance(self, dry_run: bool = False) -> Tuple[bool, str]:
        if not self.instance_id:
            return False, "Thunder Compute instance_id is not configured (set THUNDER_INSTANCE_ID)."
        if dry_run:
            return True, f"[dry-run] Would stop Thunder Compute instance '{self.instance_id}' via tnr stop."

        tnr_bin = shutil.which("tnr")
        if not tnr_bin:
            return False, f"tnr CLI is not installed; cannot auto-stop instance '{self.instance_id}'."

        secrets = [self.api_key]
        cli_env = {"THUNDER_API_KEY": self.api_key} if self.api_key else None
        try:
            rc, out, err = await _run_subprocess(
                [tnr_bin, "stop", self.instance_id],
                env=cli_env,
                timeout_sec=30.0,
            )
            if rc == 0:
                return True, f"Stopped Thunder Compute instance '{self.instance_id}' via tnr CLI."
            return False, _redact_secrets(
                f"tnr stop failed (exit={rc}): {(err or out).strip()}",
                secrets,
            )
        except Exception as exc:
            return False, _redact_secrets(f"Failed to execute tnr stop: {exc}", secrets)


class LocalProvider(CloudGPUProvider):
    """Local Windows/Linux provider for dry-run verification and pre-flight checks."""

    provider_name = "local"

    def __init__(
        self,
        workspace_dir: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        resolved_ws = str(workspace_dir or Path.cwd())
        super().__init__(workspace_dir=resolved_ws, **kwargs)

    async def preflight_check(self) -> ProviderPreflightReport:
        gpus, free_vram_mb, disk_free_gb, warnings, errors = await self._probe_local_environment(
            require_gpu=False
        )
        if disk_free_gb < DISK_FREE_WARNING_GB:
            warnings.append(
                f"Low disk space ({disk_free_gb:.1f} GB free < {DISK_FREE_WARNING_GB:.0f} GB recommended for 2x H100 models + crops)."
            )
        return ProviderPreflightReport(
            provider=self.provider_name,
            ok=(len(errors) == 0),
            gpu_count=len(gpus),
            gpus=gpus,
            free_vram_mb=free_vram_mb,
            disk_free_gb=disk_free_gb,
            workspace_dir=self.workspace_dir,
            endpoints=self.resolve_endpoints(),
            warnings=warnings,
            errors=errors,
        )

    async def auto_stop_instance(self, dry_run: bool = False) -> Tuple[bool, str]:
        prefix = "[dry-run] " if dry_run else ""
        return True, f"{prefix}LocalProvider does not perform destructive stop (no-op)."


class ColabProvider(CloudGPUProvider):
    """Google Colab single-GPU provider (in-notebook runtime & remote `google-colab-cli`).

    Supports two execution paths:
    1. **In-Colab (`on_pod`)**: Running directly inside a Colab notebook/VM.
       - Uses `/content/hf_cache` for model weights so Google Drive quota is preserved.
       - Calls `google.colab.runtime.unassign()` on `auto_stop_instance()`.
    2. **Remote CLI (`google-colab-cli`)**: Controlling a Colab GPU VM from a local Linux/macOS terminal
       when `session_name` (`COLAB_SESSION_NAME`) is configured.
       - Supports `colab new`, `colab drivemount`, `colab ssh`, `colab upload`, `colab download`, and `colab stop`.
    """

    provider_name = "colab"
    colab_disk_warning_gb = 30.0

    def __init__(
        self,
        workspace_dir: Optional[str] = None,
        hf_cache_dir: Optional[str] = None,
        session_name: Optional[str] = None,
        gpu_type: Optional[str] = None,
        colab_bin: str = "colab",
        **kwargs: Any,
    ) -> None:
        resolved_session = (
            session_name
            or kwargs.pop("colab_session", None)
            or kwargs.pop("instance_id", None)
            or os.getenv("COLAB_SESSION_NAME", "")
        )
        resolved_gpu = (
            gpu_type
            or kwargs.pop("colab_gpu", None)
            or os.getenv("COLAB_GPU_TYPE", "")
        )
        self.session_name: Optional[str] = str(resolved_session or "").strip() or None
        self.gpu_type: Optional[str] = str(resolved_gpu or "").strip() or None
        self.colab_bin: str = (colab_bin or "colab").strip() or "colab"

        if workspace_dir:
            default_ws = str(workspace_dir)
        elif os.getenv("COLAB_WORKSPACE_DIR"):
            default_ws = str(os.getenv("COLAB_WORKSPACE_DIR"))
        elif self.session_name or Path("/content/drive/MyDrive").exists():
            default_ws = "/content/drive/MyDrive/gp-newspaper-ocr"
        else:
            default_ws = str(Path.cwd())

        default_hf = hf_cache_dir or os.getenv("HF_HOME") or "/content/hf_cache"
        super().__init__(
            workspace_dir=default_ws,
            hf_cache_dir=str(default_hf),
            **kwargs,
        )

    def _resolve_colab_bin(self) -> str:
        return shutil.which(self.colab_bin) or self.colab_bin

    def _require_session_name(self, action: str) -> str:
        if not self.session_name:
            raise ValueError(
                f"COLAB_SESSION_NAME (--colab-session) is required for remote `colab {action}`."
            )
        return self.session_name

    def build_colab_new_command(
        self,
        gpu_type: Optional[str] = None,
        high_mem: bool = False,
    ) -> List[str]:
        """Build a `colab new -s <session> [--gpu <GPU>] [--high-mem]` command list."""
        sess = self._require_session_name("new")
        cmd = [self._resolve_colab_bin(), "new", "-s", sess]
        eff_gpu = (gpu_type or self.gpu_type or "").strip()
        if eff_gpu:
            cmd.extend(["--gpu", eff_gpu])
        if high_mem:
            cmd.append("--high-mem")
        return cmd

    def build_colab_drivemount_command(self) -> List[str]:
        """Build a `colab drivemount -s <session>` command list."""
        sess = self._require_session_name("drivemount")
        return [self._resolve_colab_bin(), "drivemount", "-s", sess]

    def build_colab_ssh_command(self, remote_cmd: Optional[str] = None) -> List[str]:
        """Build a `colab ssh -s <session> [-- <cmd>]` command list."""
        sess = self._require_session_name("ssh")
        cmd = [self._resolve_colab_bin(), "ssh", "-s", sess]
        if remote_cmd:
            cmd.extend(["--", remote_cmd])
        return cmd

    def build_colab_upload_command(self, local_path: str | Path, remote_path: str) -> List[str]:
        """Build a `colab upload -s <session> <local> <remote>` command list."""
        sess = self._require_session_name("upload")
        return [self._resolve_colab_bin(), "upload", "-s", sess, str(local_path), str(remote_path)]

    def build_colab_download_command(self, remote_path: str, local_path: str | Path) -> List[str]:
        """Build a `colab download -s <session> <remote> <local>` command list."""
        sess = self._require_session_name("download")
        return [self._resolve_colab_bin(), "download", "-s", sess, str(remote_path), str(local_path)]

    def build_colab_stop_command(self) -> List[str]:
        """Build a `colab stop -s <session>` command list."""
        sess = self._require_session_name("stop")
        return [self._resolve_colab_bin(), "stop", "-s", sess]

    def _can_probe_remote(self) -> bool:
        if self.ssh_host:
            return True
        if not self.session_name:
            return False
        from gp_newspaper_ocr.v2.colab_support import is_colab_runtime

        return not is_colab_runtime()

    async def _probe_remote_ssh(self) -> Tuple[List[str], List[int], float, List[str], List[str]]:
        if self.ssh_host:
            return await super()._probe_remote_ssh()
        if not shutil.which(self.colab_bin):
            return (
                [],
                [],
                0.0,
                [],
                [
                    f"google-colab-cli ('{self.colab_bin}') is not installed "
                    "(install on Linux/macOS via `pip install google-colab-cli`)."
                ],
            )
        remote_script = self._build_remote_preflight_script()
        try:
            cmd = self.build_colab_ssh_command(remote_script)
            rc, out, err = await _run_subprocess(cmd, timeout_sec=30.0)
        except Exception as exc:
            return [], [], 0.0, [], [self._redact(f"Colab CLI ssh preflight check failed: {exc}")]
        return self._parse_remote_preflight_output(rc, out, err)

    def resolve_endpoints(self, ports: Tuple[int, ...] = (8000,)) -> List[str]:
        return super().resolve_endpoints(ports=ports)

    async def preflight_check(self) -> ProviderPreflightReport:
        if self._can_probe_remote():
            gpus, free_vram_mb, disk_free_gb, warnings, errors = await self._probe_remote_ssh()
        else:
            gpus, free_vram_mb, disk_free_gb, warnings, errors = await self._probe_local_environment(
                require_gpu=True
            )

        if disk_free_gb < self.colab_disk_warning_gb:
            warnings.append(
                f"Low Colab disk space ({disk_free_gb:.1f} GB free < {self.colab_disk_warning_gb:.0f} GB recommended for single-GPU v2 models + crops)."
            )

        return ProviderPreflightReport(
            provider=self.provider_name,
            ok=(len(errors) == 0),
            gpu_count=len(gpus),
            gpus=gpus,
            free_vram_mb=free_vram_mb,
            disk_free_gb=disk_free_gb,
            workspace_dir=self.workspace_dir,
            endpoints=self.resolve_endpoints(),
            warnings=warnings,
            errors=errors,
        )

    async def provision_session(
        self,
        gpu_type: Optional[str] = None,
        mount_drive: bool = True,
        high_mem: bool = False,
        dry_run: bool = False,
    ) -> Tuple[bool, str]:
        """Provision a remote Colab GPU runtime via `google-colab-cli` (and optionally mount Drive)."""
        sess = self._require_session_name("new")
        new_cmd = self.build_colab_new_command(gpu_type=gpu_type, high_mem=high_mem)
        drive_cmd = self.build_colab_drivemount_command() if mount_drive else None
        if dry_run:
            parts = [" ".join(shlex.quote(c) for c in new_cmd)]
            if drive_cmd:
                parts.append(" ".join(shlex.quote(c) for c in drive_cmd))
            return True, f"[dry-run] Would provision Colab session '{sess}': {' && '.join(parts)}"

        if not shutil.which(self.colab_bin):
            return (
                False,
                f"google-colab-cli ('{self.colab_bin}') is not installed "
                "(install on Linux/macOS via `pip install google-colab-cli`).",
            )

        rc, out, err = await _run_subprocess(new_cmd, timeout_sec=120.0)
        if rc != 0:
            return False, self._redact(f"colab new failed (exit={rc}): {(err or out).strip()}")

        if drive_cmd is not None:
            d_rc, d_out, d_err = await _run_subprocess(drive_cmd, timeout_sec=90.0)
            if d_rc != 0:
                return (
                    False,
                    self._redact(
                        f"Colab session '{sess}' created, but drivemount failed (exit={d_rc}): {(d_err or d_out).strip()}"
                    ),
                )

        eff_gpu = (gpu_type or self.gpu_type or "default").strip()
        return True, f"Provisioned Colab session '{sess}' (gpu={eff_gpu}, drive_mounted={mount_drive})."

    async def run_remote_command(
        self,
        remote_cmd: str,
        timeout_sec: float = 3600.0,
        dry_run: bool = False,
    ) -> Tuple[int, str, str]:
        """Execute a shell command inside the remote Colab session via `colab ssh`."""
        cmd = self.build_colab_ssh_command(remote_cmd)
        if dry_run:
            return 0, f"[dry-run] {' '.join(shlex.quote(c) for c in cmd)}", ""
        if not shutil.which(self.colab_bin):
            return (
                127,
                "",
                f"google-colab-cli ('{self.colab_bin}') is not installed.",
            )
        return await _run_subprocess(cmd, timeout_sec=timeout_sec)

    async def auto_stop_instance(
        self,
        dry_run: bool = False,
        allow_kernel_unassign: Optional[bool] = None,
    ) -> Tuple[bool, str]:
        if dry_run:
            if self.session_name:
                return (
                    True,
                    f"[dry-run] Would stop Colab session '{self.session_name}' via `colab stop -s {self.session_name}`.",
                )
            return True, "[dry-run] ColabProvider would call google.colab.runtime.unassign() when inside a Colab kernel."

        # on_pod(Colab 커널 내부)에서 실수로 커널을 종료하지 않도록 하는 안전장치:
        # - allow_kernel_unassign 인자(우선) 또는 환경변수 V2_COLAB_ALLOW_UNASSIGN=0/false로 비활성화
        # - 원격 세션(session_name)이 구성된 경우 로컬 커널을 건드리지 않고 CLI 중지 경로를 사용
        eff_allow_unassign = allow_kernel_unassign
        if eff_allow_unassign is None:
            env_val = (os.getenv("V2_COLAB_ALLOW_UNASSIGN") or "").strip().lower()
            if env_val in {"0", "false", "no", "off"}:
                eff_allow_unassign = False
            elif env_val in {"1", "true", "yes", "on"}:
                eff_allow_unassign = True
            else:
                # 기존 동작(커널 내부에서 unassign) 하위 호환 유지
                eff_allow_unassign = not bool(self.session_name)

        # 1. Inside an active Colab notebook kernel
        if eff_allow_unassign:
            try:
                from google.colab import runtime  # type: ignore

                runtime.unassign()
                return True, "Unassigned Google Colab GPU runtime via google.colab.runtime.unassign() (CCU burn stopped)."
            except ImportError:
                pass
            except Exception as exc:  # noqa: BLE001
                return False, self._redact(f"Colab runtime.unassign() failed: {exc}")

        # 2. Remote control via official google-colab-cli (`colab stop -s <session>`)
        if self.session_name:
            colab_bin = shutil.which(self.colab_bin)
            if not colab_bin:
                return (
                    False,
                    f"google-colab-cli ('{self.colab_bin}') is not installed; cannot stop session '{self.session_name}'.",
                )
            try:
                rc, out, err = await _run_subprocess(
                    [colab_bin, "stop", "-s", self.session_name],
                    timeout_sec=45.0,
                )
                if rc == 0:
                    return True, f"Stopped Google Colab session '{self.session_name}' via google-colab-cli."
                return False, self._redact(f"colab stop failed (exit={rc}): {(err or out).strip()}")
            except Exception as exc:  # noqa: BLE001
                return False, self._redact(f"Failed to execute colab stop: {exc}")

        return (
            False,
            "Neither an active Colab kernel (`google.colab.runtime`) nor `COLAB_SESSION_NAME` (for `google-colab-cli`) "
            "is available. Set COLAB_SESSION_NAME or call `runtime.unassign()` in your notebook to stop CCU burn.",
        )


_PROVIDER_MAP = {
    "runpod": RunpodProvider,
    "vastai": VastAIProvider,
    "vast": VastAIProvider,
    "vast.ai": VastAIProvider,
    "thunder": ThunderComputeProvider,
    "thundercompute": ThunderComputeProvider,
    "thunder_compute": ThunderComputeProvider,
    "colab": ColabProvider,
    "google_colab": ColabProvider,
    "google-colab": ColabProvider,
    "local": LocalProvider,
}


def get_cloud_provider(provider_name: str, **kwargs: Any) -> CloudGPUProvider:
    """Instantiate a concrete `CloudGPUProvider` from its name and keyword options."""
    key = (provider_name or "local").strip().lower()
    cls = _PROVIDER_MAP.get(key)
    if cls is None:
        supported = ", ".join(["runpod", "vastai", "thunder", "colab", "local"])
        raise ValueError(f"Unsupported cloud GPU provider {provider_name!r}. Supported: {supported}")

    normalized = dict(kwargs)
    alias_pairs = (
        ("remote_host", "ssh_host"),
        ("remote_port", "ssh_port"),
        ("remote_user", "ssh_user"),
        ("remote_workspace_dir", "workspace_dir"),
        ("ssh_key", "ssh_key_path"),
        ("v2_runpod_pod_id", "pod_id"),
        ("v2_vast_instance_id", "instance_id"),
        ("v2_thunder_instance_id", "instance_id"),
        ("v2_colab_session", "session_name"),
        ("v2_colab_gpu", "gpu_type"),
    )
    for src_k, dst_k in alias_pairs:
        if src_k in normalized:
            val = normalized.pop(src_k)
            if val is not None and not normalized.get(dst_k):
                normalized[dst_k] = val
    return cls(**normalized)
