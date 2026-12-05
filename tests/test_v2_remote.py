from __future__ import annotations

import asyncio
import io
import sys
import tarfile
from pathlib import Path
from typing import List

import pytest
from PIL import Image, ImageDraw
from starlette.testclient import TestClient

from gp_newspaper_ocr import cli
from gp_newspaper_ocr.config import settings
from gp_newspaper_ocr.orchestrator.db import CheckpointDatabase
from gp_newspaper_ocr.v2 import providers as providers_mod
from gp_newspaper_ocr.v2.providers import (
    LocalProvider,
    RunpodProvider,
    ThunderComputeProvider,
    VastAIProvider,
    get_cloud_provider,
)
from gp_newspaper_ocr.v2.remote_daemon import RemoteControlDaemon, build_ssh_tunnel_command
from gp_newspaper_ocr.v2.storage_sync import RemoteStorageSync


# ---------------------------------------------------------------------------
# 1. Cloud GPU Providers & Preflight / Auto-Stop
# ---------------------------------------------------------------------------


def test_cloud_providers_endpoints_and_dry_run_auto_stop():
    rp_pod = RunpodProvider(pod_id="pod123", execution_mode="on_pod")
    assert rp_pod.resolve_endpoints() == ["http://127.0.0.1:8000/v1", "http://127.0.0.1:8001/v1"]

    rp_tunnel = RunpodProvider(pod_id="pod123", execution_mode="remote_tunnel")
    assert rp_tunnel.resolve_endpoints() == ["http://127.0.0.1:18000/v1", "http://127.0.0.1:18001/v1"]

    rp_proxy = RunpodProvider(pod_id="pod123", use_proxy=True)
    assert rp_proxy.resolve_endpoints() == [
        "https://pod123-8000.proxy.runpod.net/v1",
        "https://pod123-8001.proxy.runpod.net/v1",
    ]

    ok, msg = asyncio.run(rp_pod.auto_stop_instance(dry_run=True))
    assert ok is True
    assert "pod123" in msg

    vast = get_cloud_provider("vastai", instance_id="998877", execution_mode="remote_tunnel")
    assert isinstance(vast, VastAIProvider)
    v_ok, v_msg = asyncio.run(vast.auto_stop_instance(dry_run=True))
    assert v_ok is True
    assert "998877" in v_msg

    thunder = get_cloud_provider("thunder", instance_id="tnr-42")
    assert isinstance(thunder, ThunderComputeProvider)
    assert thunder.build_tnr_ssh_command("nvidia-smi") == ["tnr", "ssh", "tnr-42", "--", "nvidia-smi"]
    t_ok, t_msg = asyncio.run(thunder.auto_stop_instance(dry_run=True))
    assert t_ok is True
    assert "tnr-42" in t_msg

    local = get_cloud_provider("local")
    assert isinstance(local, LocalProvider)
    l_ok, l_msg = asyncio.run(local.auto_stop_instance(dry_run=False))
    assert l_ok is True
    assert "no-op" in l_msg.lower()

    with pytest.raises(ValueError):
        get_cloud_provider("unknown-cloud")


def test_provider_preflight_ssh_and_secret_redaction(monkeypatch, tmp_path: Path):
    # Mock remote SSH preflight check (2x H100 + 80GB free disk < 150GB warning threshold)
    async def fake_run_subprocess(cmd: List[str], env=None, timeout_sec: float = 20.0):
        return (
            0,
            "NVIDIA H100 80GB HBM3, 81000\nNVIDIA H100 80GB HBM3, 81000\n__DISK_SEP__\n"
            "Filesystem 1024-blocks Used Available Capacity Mounted on\n"
            "/dev/nvme0n1 524288000 440401920 83886080 84% /workspace\n",
            "",
        )

    monkeypatch.setattr(providers_mod, "_run_subprocess", fake_run_subprocess)

    rp = RunpodProvider(pod_id="pod-xyz", ssh_host="198.51.100.10", ssh_port=2222, ssh_user="root")
    report = asyncio.run(rp.preflight_check())
    assert report.ok is True
    assert report.gpu_count == 2
    assert report.gpus == ["NVIDIA H100 80GB HBM3", "NVIDIA H100 80GB HBM3"]
    assert report.free_vram_mb == [81000, 81000]
    assert report.disk_free_gb == 80.0
    assert any("150 GB" in w for w in report.warnings)

    # Verify secret redaction if runpodctl fails and API calls fail
    secret_tok = "rpa_SUPER_SECRET_TOKEN_98765"
    monkeypatch.setattr(providers_mod.shutil, "which", lambda _bin: "/usr/bin/runpodctl")

    async def fail_subprocess(cmd: List[str], env=None, timeout_sec: float = 20.0):
        return 1, "", f"auth error with {secret_tok}"

    monkeypatch.setattr(providers_mod, "_run_subprocess", fail_subprocess)

    class _FailAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def post(self, *args, **kwargs):
            raise RuntimeError(f"connection failed using {secret_tok}")

    monkeypatch.setattr(providers_mod.httpx, "AsyncClient", _FailAsyncClient)
    rp_secret = RunpodProvider(pod_id="pod-sec", api_key=secret_tok)
    stopped, err_msg = asyncio.run(rp_secret.auto_stop_instance(dry_run=False))
    assert stopped is False
    assert secret_tok not in err_msg
    assert "***REDACTED***" in err_msg


# ---------------------------------------------------------------------------
# 2. Storage Sync (Delta, Safe SQLite Backup, Traversal Guard, Mirror, Cleanup)
# ---------------------------------------------------------------------------


def test_storage_sync_delta_sqlite_backup_traversal_and_mirror_roundtrip(tmp_path: Path):
    local_in = tmp_path / "local" / "data" / "input"
    local_out = tmp_path / "local" / "output_dataset"
    local_db = local_out / "run_state.sqlite"
    mirror_dir = tmp_path / "mirror"

    (local_in / "1979").mkdir(parents=True)
    (local_in / "1979" / "p1.jpg").write_bytes(b"page-one-bytes")
    (local_in / "1979" / "p2.jpg").write_bytes(b"page-two-bytes")

    # Populate WAL-mode SQLite DB
    db = CheckpointDatabase(local_db)
    db.register_files([local_in / "1979" / "p1.jpg", local_in / "1979" / "p2.jpg"])
    assert db.get_stats()["total"] == 2

    sync = RemoteStorageSync(
        local_input_dir=local_in,
        local_output_dir=local_out,
        local_db_path=local_db,
        local_mirror_dir=mirror_dir,
    )

    # Delta calculation against empty manifest
    plan1 = sync.compute_delta(local_in, {})
    assert sorted(plan1.new_files) == ["1979/p1.jpg", "1979/p2.jpg"]
    assert plan1.modified_files == []
    assert plan1.unchanged_count == 0
    assert plan1.total_bytes_to_transfer == len(b"page-one-bytes") + len(b"page-two-bytes")

    # Push dry-run
    dry_res = sync.push_to_remote(dry_run=True)
    assert dry_res.direction == "push"
    assert dry_res.files_transferred == 3  # 2 images + 1 DB
    assert not (mirror_dir / "data" / "input").exists()

    # Push real
    push_res = sync.push_to_remote(dry_run=False)
    assert push_res.db_synced is True
    assert (mirror_dir / "data" / "input" / "1979" / "p1.jpg").read_bytes() == b"page-one-bytes"
    mirror_db = CheckpointDatabase(mirror_dir / "output_dataset" / "run_state.sqlite")
    assert mirror_db.get_stats()["total"] == 2

    # Second delta against mirror manifest should show 0 changes
    mirror_manifest = sync.compute_manifest(mirror_dir / "data" / "input")
    plan2 = sync.compute_delta(local_in, mirror_manifest)
    assert plan2.new_files == []
    assert plan2.modified_files == []
    assert plan2.unchanged_count == 2

    # Simulate remote GPU producing output_dataset & staging & updating DB in mirror
    mirror_page_out = mirror_dir / "output_dataset" / "1979-05-28_p01"
    mirror_page_out.mkdir(parents=True)
    (mirror_page_out / "page_meta.json").write_text('{"page_num": 1}', encoding="utf-8")
    # Also create .v2_staging inside mirror output_dataset which pull MUST exclude
    mirror_staging = mirror_dir / "output_dataset" / ".v2_staging" / "task_x"
    mirror_staging.mkdir(parents=True)
    (mirror_staging / "heavy_temp.jpg").write_bytes(b"ignore-me")

    t0 = mirror_db.get_all_tasks(limit=10)[0]
    mirror_db.set_task_status(t0.task_id, status="completed", output_dir=str(mirror_page_out))
    mirror_db.set_v2_phase_status(t0.task_id, "completed")

    # Pull back to local
    pull_res = sync.pull_from_remote(dry_run=False)
    assert pull_res.direction == "pull"
    assert pull_res.db_synced is True
    assert (local_out / "1979-05-28_p01" / "page_meta.json").is_file()
    assert not (local_out / ".v2_staging" / "task_x" / "heavy_temp.jpg").exists()

    reloaded_local_db = CheckpointDatabase(local_db)
    assert reloaded_local_db.get_stats()["completed"] == 1
    assert reloaded_local_db.get_v2_phase_stats()["completed"] == 1

    # Verify traversal protection in unpack_delta_archive
    bad_tar = tmp_path / "evil.tar.gz"
    with tarfile.open(bad_tar, "w:gz") as tar:
        info = tarfile.TarInfo(name="../escaped.txt")
        data = b"pwned"
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))

    with pytest.raises(ValueError, match="traversal|escapes"):
        sync.unpack_delta_archive(bad_tar, tmp_path / "extract_target")


def test_storage_sync_cleanup_completed_staging(tmp_path: Path):
    staging = tmp_path / ".v2_staging"
    done_dir = staging / "task_done"
    pend_dir = staging / "task_pend"
    (done_dir / "crops").mkdir(parents=True)
    (pend_dir / "crops").mkdir(parents=True)

    (done_dir / "crops" / "art_01.jpg").write_bytes(b"1234567890")
    (done_dir / "stage1b_layout.json").write_text("{}", encoding="utf-8")
    (done_dir / "stage2b_page_result.json").write_text("{}", encoding="utf-8")
    (pend_dir / "crops" / "art_02.jpg").write_bytes(b"keep-me")

    sync = RemoteStorageSync(
        local_input_dir=tmp_path / "in",
        local_output_dir=tmp_path / "out",
        local_db_path=tmp_path / "out" / "run_state.sqlite",
    )
    stats = sync.cleanup_completed_staging(staging, ["task_done"])
    assert stats["pages_cleaned"] == 1
    assert stats["files_removed"] == 1
    assert stats["bytes_freed"] == 10
    assert not (done_dir / "crops").exists()
    assert (done_dir / "stage1b_layout.json").is_file()
    assert (done_dir / "stage2b_page_result.json").is_file()
    assert (pend_dir / "crops" / "art_02.jpg").is_file()


# ---------------------------------------------------------------------------
# 3. RemoteControlDaemon & SSH Tunnel Builder & CLI v2-sync / run --pipeline v2
# ---------------------------------------------------------------------------


def test_ssh_tunnel_builder_and_remote_daemon(tmp_path: Path):
    cmd = build_ssh_tunnel_command(
        remote_host="203.0.113.5",
        remote_port=22022,
        remote_user="ubuntu",
        ssh_key_path="/home/user/.ssh/id_ed25519",
    )
    assert cmd[0] == "ssh"
    assert "-N" in cmd and "-T" in cmd
    assert "22022" in cmd
    assert "/home/user/.ssh/id_ed25519" in cmd
    assert "18000:127.0.0.1:8000" in cmd
    assert "18001:127.0.0.1:8001" in cmd
    assert "18090:127.0.0.1:8090" in cmd
    assert cmd[-1] == "ubuntu@203.0.113.5"

    ws = tmp_path / "ws"
    (ws / "data" / "input").mkdir(parents=True)
    (ws / "output_dataset").mkdir(parents=True)
    (ws / "data" / "input" / "scan.jpg").write_bytes(b"scan-data")
    db = CheckpointDatabase(ws / "output_dataset" / "run_state.sqlite")
    db.register_files([ws / "data" / "input" / "scan.jpg"])

    daemon = RemoteControlDaemon(
        workspace_dir=ws,
        active_phase_provider=lambda: "stage2b_ocr",
    )
    client = TestClient(daemon.app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_status = client.get("/status")
    assert r_status.status_code == 200
    st_json = r_status.json()
    assert st_json["active_phase"] == "stage2b_ocr"
    assert st_json["phase_stats"].get("pending") == 1
    assert st_json["disk_free_gb"] > 0.0

    r_manifest = client.get("/sync/manifest?target=input")
    assert r_manifest.status_code == 200
    mf_json = r_manifest.json()
    assert mf_json["file_count"] == 1
    assert "scan.jpg" in mf_json["files"]


def test_cli_v2_sync_and_run_pipeline_v2_delegation(tmp_path: Path, monkeypatch, capsys):
    in_dir = tmp_path / "input" / "1979.05.28(1호)"
    out_dir = tmp_path / "output"
    mirror_dir = tmp_path / "mirror"
    staging_dir = out_dir / ".v2_staging"
    db_path = out_dir / "run_state.sqlite"
    in_dir.mkdir(parents=True)
    out_dir.mkdir(parents=True)

    img_p = in_dir / "1면.jpg"
    im = Image.new("RGB", (600, 800), (245, 245, 245))
    draw = ImageDraw.Draw(im)
    draw.rectangle([40, 40, 560, 100], fill=(30, 30, 30))
    draw.rectangle([40, 140, 560, 420], fill=(40, 40, 40))
    im.save(img_p, format="JPEG")

    monkeypatch.setattr(settings, "dataset_input_dir", tmp_path / "input")
    monkeypatch.setattr(settings, "dataset_output_dir", out_dir)
    monkeypatch.setattr(settings, "checkpoint_db_path", db_path)
    monkeypatch.setattr(settings, "v2_staging_dir", staging_dir)

    # Register task
    db = CheckpointDatabase(db_path)
    db.register_files([img_p])

    # 1. v2-sync preflight --provider local
    monkeypatch.setattr(sys, "argv", ["newspaper-ocr", "v2-sync", "preflight", "--provider", "local"])
    cli.main()
    pref_out = capsys.readouterr().out
    assert "[v2-sync preflight] provider=local | ok=True" in pref_out

    # 2. v2-sync push --mirror-dir
    monkeypatch.setattr(
        sys,
        "argv",
        ["newspaper-ocr", "v2-sync", "push", "--provider", "local", "--mirror-dir", str(mirror_dir)],
    )
    cli.main()
    push_out = capsys.readouterr().out
    assert "[v2-sync push]" in push_out
    assert "DB 동기화: True" in push_out

    # 3. run --pipeline v2 --mock --limit 1 delegation
    monkeypatch.setattr(
        sys,
        "argv",
        ["newspaper-ocr", "run", "--pipeline", "v2", "--mock", "--limit", "1"],
    )
    monkeypatch.setattr(settings, "v2_provider", "local")
    monkeypatch.setattr(settings, "v2_auto_stop_instance", False)
    cli.main()
    run_out = capsys.readouterr().out
    assert "[v2 배치 완료]" in run_out
    assert db.get_v2_phase_stats()["completed"] == 1
    task_done = db.get_task("1979.05.28(1호)_1면")
    assert task_done is not None and task_done.v2_staging_dir is not None
    task_staging = Path(task_done.v2_staging_dir)
    assert (task_staging / "crops").is_dir()

    # 4. v2-sync status with --cleanup-staging removes sanitized+hashed crops dir
    monkeypatch.setattr(sys, "argv", ["newspaper-ocr", "v2-sync", "status", "--provider", "local", "--cleanup-staging"])
    cli.main()
    status_out = capsys.readouterr().out
    assert "completed=1" in status_out
    assert "정리 페이지: 1건" in status_out
    assert not (task_staging / "crops").exists()
    assert (task_staging / "stage1b_layout.json").is_file()
    assert (task_staging / "stage2b_page_result.json").is_file()

    # 5. v2-sync stop-pod --provider local --dry-run
    monkeypatch.setattr(sys, "argv", ["newspaper-ocr", "v2-sync", "stop-pod", "--provider", "local", "--dry-run"])
    cli.main()
    stop_out = capsys.readouterr().out
    assert "[v2-sync stop-pod] stopped=True" in stop_out

    # 6. v2-sync preflight with v2-24g resolves single-port endpoint even when default dual endpoints contain spaces
    monkeypatch.setattr(settings, "v2_profile", "v2-24g")
    monkeypatch.setattr(settings, "v2_vllm_endpoints", "http://127.0.0.1:8000/v1, http://127.0.0.1:8001/v1")
    monkeypatch.setattr(settings, "v2_execution_mode", "remote_tunnel")
    monkeypatch.setattr(sys, "argv", ["newspaper-ocr", "v2-sync", "preflight", "--provider", "local"])
    cli.main()
    pref_24g_out = capsys.readouterr().out
    assert "endpoints=['http://127.0.0.1:18000/v1']" in pref_24g_out


def test_rebase_sqlite_paths_cross_os_roundtrip(tmp_path: Path):
    import sqlite3
    from gp_newspaper_ocr.v2.storage_sync import _rebase_sqlite_paths

    db_path = tmp_path / "run_state.sqlite"
    db = CheckpointDatabase(db_path)
    win_in = r"C:\proj\data\input\1979.05.28(1호)\1면.jpg"
    win_out = r"C:\proj\output_dataset\1979.05.28(1호)\1면"
    win_st = r"C:\proj\output_dataset\.v2_staging\1호_1면"
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            """
            INSERT INTO page_tasks (task_id, file_path, status, output_dir, v2_phase, v2_staging_dir, created_at, updated_at)
            VALUES (?, ?, 'completed', ?, 'completed', ?, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')
            """,
            ("t1", win_in, win_out, win_st),
        )
        conn.commit()

    # Windows -> Linux POSIX rebase
    _rebase_sqlite_paths(
        db_path,
        target_input_dir="/workspace/gp-newspaper-ocr/data/input",
        target_output_dir="/workspace/gp-newspaper-ocr/output_dataset",
        target_staging_dir="/workspace/gp-newspaper-ocr/output_dataset/.v2_staging",
        target_is_posix=True,
        known_input_roots=(r"C:\proj\data\input",),
        known_output_roots=(r"C:\proj\output_dataset",),
        known_staging_roots=(r"C:\proj\output_dataset\.v2_staging",),
    )
    t_posix = db.get_task("t1")
    assert t_posix is not None
    assert t_posix.file_path == "/workspace/gp-newspaper-ocr/data/input/1979.05.28(1호)/1면.jpg"
    assert t_posix.output_dir == "/workspace/gp-newspaper-ocr/output_dataset/1979.05.28(1호)/1면"
    assert t_posix.v2_staging_dir == "/workspace/gp-newspaper-ocr/output_dataset/.v2_staging/1호_1면"
    assert "\\" not in t_posix.file_path

    # Linux POSIX -> Windows rebase
    _rebase_sqlite_paths(
        db_path,
        target_input_dir=r"D:\win\data\input",
        target_output_dir=r"D:\win\output_dataset",
        target_staging_dir=r"D:\win\output_dataset\.v2_staging",
        target_is_posix=False,
        known_input_roots=("/workspace/gp-newspaper-ocr/data/input",),
        known_output_roots=("/workspace/gp-newspaper-ocr/output_dataset",),
        known_staging_roots=("/workspace/gp-newspaper-ocr/output_dataset/.v2_staging",),
    )
    t_win = db.get_task("t1")
    assert t_win is not None
    assert t_win.file_path == r"D:\win\data\input\1979.05.28(1호)\1면.jpg"
    assert t_win.output_dir == r"D:\win\output_dataset\1979.05.28(1호)\1면"
    assert t_win.v2_staging_dir == r"D:\win\output_dataset\.v2_staging\1호_1면"


def test_ssh_preflight_uses_pure_posix_parent(monkeypatch):
    seen_cmds: List[List[str]] = []

    async def fake_run_subprocess(cmd, env=None, timeout_sec=30.0):
        seen_cmds.append(list(cmd))
        out = (
            "NVIDIA RTX PRO 4000 Ada, 23000\n"
            "__DISK_SEP__\n"
            "Filesystem 1024-blocks Used Available Capacity Mounted on\n"
            "overlay 104857600 10485760 94371840 10% /workspace\n"
        )
        return 0, out, ""

    monkeypatch.setattr(providers_mod, "_run_subprocess", fake_run_subprocess)
    prov = RunpodProvider(
        pod_id="pod_p1",
        ssh_host="203.0.113.10",
        ssh_port=2222,
        workspace_dir="/workspace/gp-newspaper-ocr",
    )
    rep = asyncio.run(prov.preflight_check())
    assert rep.ok is True
    assert rep.gpu_count == 1
    assert len(seen_cmds) == 1
    remote_script = seen_cmds[0][-1]
    assert "df -Pk /workspace" in remote_script
    assert "\\workspace" not in remote_script


def test_runpod_auto_stop_prefers_graphql_over_rest(monkeypatch):
    import httpx

    seen_urls: List[str] = []

    class _FakeResp:
        status_code = 200

        @staticmethod
        def json():
            return {"data": {"podStop": {"id": "pod_abc", "desiredStatus": "EXITED"}}}

    async def fake_post(self, url, **kwargs):
        seen_urls.append(str(url))
        return _FakeResp()

    monkeypatch.setattr(providers_mod.shutil, "which", lambda name: None)
    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)

    prov = RunpodProvider(pod_id="pod_abc", api_key="rp_secret_123")
    stopped, msg = asyncio.run(prov.auto_stop_instance(dry_run=False))
    assert stopped is True
    assert "GraphQL" in msg
    assert seen_urls == ["https://api.runpod.io/graphql"]


def test_remote_daemon_phase_start_and_stop(tmp_path: Path):
    ws = tmp_path / "ws_phase"
    (ws / "data" / "input").mkdir(parents=True)
    (ws / "output_dataset").mkdir(parents=True)

    daemon = RemoteControlDaemon(workspace_dir=ws, mock_mode=True)
    client = TestClient(daemon.app)

    r_start = client.post(
        "/phase/start",
        json={"profile": "v2-24g", "stage_id": "stage1b_grouping"},
    )
    assert r_start.status_code == 200
    js = r_start.json()
    assert js["status"] == "ok"
    assert js["repo_id"] == "Qwen/Qwen3.5-9B"
    assert js["parallel_mode"] == "single"
    assert js["endpoints"] == ["http://127.0.0.1:8000/v1"]

    r_status = client.get("/status")
    assert r_status.status_code == 200
    assert r_status.json()["active_phase"] == "stage1b_grouping"

    r_stop = client.post("/phase/stop")
    assert r_stop.status_code == 200
    assert r_stop.json()["stopped"] is True
    assert daemon._phase_override is None


def test_vllm_manager_remote_daemon_integration(monkeypatch):
    import httpx
    from gp_newspaper_ocr.v2.config_v2 import get_v2_profile
    from gp_newspaper_ocr.v2.vllm_controller import VLLMPhaseLifecycleManager

    calls: List[tuple[str, str, dict | None]] = []

    class _FakeResp:
        def __init__(self, status_code: int, payload: dict):
            self.status_code = status_code
            self._payload = payload
            self.text = str(payload)

        def json(self):
            return self._payload

    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def post(self, url: str, json=None, **kwargs):
            calls.append(("POST", url, json))
            if url.endswith("/phase/start"):
                return _FakeResp(200, {"status": "ok", "stage_id": (json or {}).get("stage_id")})
            if url.endswith("/phase/stop"):
                return _FakeResp(200, {"status": "ok", "stopped": True})
            return _FakeResp(404, {"status": "error", "error": "not found"})

    monkeypatch.setattr(httpx, "AsyncClient", _FakeAsyncClient)
    spec = get_v2_profile("v2-24g").get_stage("stage1b_grouping")
    mgr = VLLMPhaseLifecycleManager(
        endpoints=["http://127.0.0.1:18000/v1"],
        external_managed=True,
        daemon_url="http://127.0.0.1:18090",
    )

    async def _run():
        eps = await mgr.start_phase_servers(spec)
        assert eps == ["http://127.0.0.1:18000/v1"]
        await mgr.stop_current_phase()

    asyncio.run(_run())
    assert [c[1] for c in calls] == [
        "http://127.0.0.1:18090/phase/start",
        "http://127.0.0.1:18090/phase/stop",
    ]
    assert calls[0][2]["repo_id"] == "Qwen/Qwen3.5-9B"

    # Unreachable daemon falls back gracefully to manual external endpoints
    class _UnreachableClient(_FakeAsyncClient):
        async def post(self, url: str, json=None, **kwargs):
            raise httpx.ConnectError("daemon offline")

    monkeypatch.setattr(httpx, "AsyncClient", _UnreachableClient)
    eps_fb = asyncio.run(mgr.start_phase_servers(spec))
    assert eps_fb == ["http://127.0.0.1:18000/v1"]


def test_storage_sync_ssh_manifest_failure_raises_and_db_merge(tmp_path: Path, monkeypatch):
    import subprocess
    from gp_newspaper_ocr.v2.storage_sync import _rebase_path_value

    # Nested /input/ directory in parent path must rebase relative to the innermost marker
    rebased = _rebase_path_value(
        "/mnt/input_backup/project/data/input/1979/1면.jpg",
        kind="input",
        target_root="/workspace/gp-newspaper-ocr/data/input",
        target_is_posix=True,
    )
    assert rebased == "/workspace/gp-newspaper-ocr/data/input/1979/1면.jpg"

    local_in = tmp_path / "local" / "data" / "input"
    local_out = tmp_path / "local" / "output_dataset"
    local_db_p = local_out / "run_state.sqlite"
    mirror_dir = tmp_path / "mirror"
    local_in.mkdir(parents=True)
    (local_in / "1979").mkdir(parents=True)
    f1 = local_in / "1979" / "p1.jpg"
    f2 = local_in / "1979" / "p2.jpg"
    f1.write_bytes(b"img-one")

    local_db = CheckpointDatabase(local_db_p)
    local_db.register_files([f1])
    local_db.record_usage("1979_p1", "v2_stage1b", "Qwen", 10, 5, 15)

    # 1. SSH manifest failure must raise RuntimeError instead of full re-push
    ssh_sync = RemoteStorageSync(
        local_input_dir=local_in,
        local_output_dir=local_out,
        local_db_path=local_db_p,
        remote_host="203.0.113.10",
    )
    monkeypatch.setattr(
        ssh_sync,
        "_run_cmd",
        lambda *a, **kw: subprocess.CompletedProcess(args=[], returncode=255, stdout="", stderr="ssh timeout"),
    )
    with pytest.raises(RuntimeError, match="Remote manifest fetch failed"):
        ssh_sync.push_to_remote(dry_run=False)

    # 2. Push/Pull SQLite merge preserves advanced mirror progress and local newly registered files
    mirror_sync = RemoteStorageSync(
        local_input_dir=local_in,
        local_output_dir=local_out,
        local_db_path=local_db_p,
        local_mirror_dir=mirror_dir,
    )
    mirror_sync.push_to_remote(dry_run=False)

    mirror_db = CheckpointDatabase(mirror_dir / "output_dataset" / "run_state.sqlite")
    mirror_db.set_task_status("1979_p1", status="completed", output_dir=str(mirror_dir / "output_dataset" / "1979_p1"))
    mirror_db.set_v2_phase_status("1979_p1", "completed")
    mirror_db.record_usage("1979_p1", "v2_stage3", "EXAONE", 20, 10, 30)

    # Add new task locally and push again -> mirror must keep 1979_p1 completed AND add 1979_p2 pending
    f2.write_bytes(b"img-two")
    local_db.register_files([f2])
    mirror_sync.push_to_remote(dry_run=False)

    m_t1 = mirror_db.get_task("1979_p1")
    m_t2 = mirror_db.get_task("1979_p2")
    assert m_t1 is not None and m_t1.v2_phase == "completed" and m_t1.status == "completed"
    assert m_t2 is not None and m_t2.v2_phase == "pending"
    assert mirror_db.get_usage_summary()["total_tokens"] == 45

    # ThunderComputeProvider supports tnr ssh preflight when ssh_host is omitted
    seen_tnr_cmds: List[List[str]] = []

    async def fake_tnr_subproc(cmd, env=None, timeout_sec=25.0):
        seen_tnr_cmds.append(list(cmd))
        return (
            0,
            "NVIDIA H100 80GB, 80000\n__DISK_SEP__\n"
            "Filesystem 1024-blocks Used Available Capacity Mounted on\n"
            "/dev/vda1 524288000 104857600 419430400 20% /workspace\n",
            "",
        )

    monkeypatch.setattr(providers_mod, "_run_subprocess", fake_tnr_subproc)
    tnr = ThunderComputeProvider(instance_id="tnr-99")
    tnr_rep = asyncio.run(tnr.preflight_check())
    assert tnr_rep.ok is True
    assert tnr_rep.gpu_count == 1
    assert seen_tnr_cmds and seen_tnr_cmds[0][:3] == ["tnr", "ssh", "tnr-99"]


def test_providers_aliases_rest_fallback_and_local_preflight(monkeypatch, tmp_path: Path):
    import httpx

    # 1. Alias & kwarg normalization
    v_alias = get_cloud_provider(
        "vast.ai",
        remote_host="198.51.100.77",
        remote_port=2202,
        remote_user="ubuntu",
        ssh_key="/tmp/k",
        v2_vast_instance_id="v-777",
    )
    assert isinstance(v_alias, VastAIProvider)
    assert v_alias.ssh_host == "198.51.100.77"
    assert v_alias.ssh_port == 2202
    assert v_alias.ssh_user == "ubuntu"
    assert v_alias.ssh_key_path == "/tmp/k"
    assert v_alias.instance_id == "v-777"

    t_alias = get_cloud_provider("thundercompute", v2_thunder_instance_id="t-888")
    assert isinstance(t_alias, ThunderComputeProvider)
    assert t_alias.instance_id == "t-888"
    v_none_dst = get_cloud_provider("vastai", instance_id=None, v2_vast_instance_id="v-999")
    assert isinstance(v_none_dst, VastAIProvider)
    assert v_none_dst.instance_id == "v-999"

    # 2. Runpod proxy without pod_id raises ValueError; auto_stop without pod_id fails cleanly
    rp_empty = RunpodProvider(pod_id="")
    with pytest.raises(ValueError, match="RUNPOD_POD_ID"):
        rp_empty.resolve_proxy_endpoints()
    ok_empty, msg_empty = asyncio.run(rp_empty.auto_stop_instance(dry_run=False))
    assert ok_empty is False
    assert "RUNPOD_POD_ID" in msg_empty

    # 3. Runpod GraphQL error falls back to REST endpoint
    seen_rp_urls: List[str] = []

    class _FakeResp:
        def __init__(self, status_code: int, body: dict | None = None):
            self.status_code = status_code
            self._body = body or {}

        def json(self):
            return self._body

    async def fake_rp_post(self, url, **kwargs):
        seen_rp_urls.append(str(url))
        if "graphql" in str(url):
            return _FakeResp(500, {})
        return _FakeResp(200, {"id": "pod_fb"})

    monkeypatch.setattr(providers_mod.shutil, "which", lambda _n: None)
    monkeypatch.setattr(httpx.AsyncClient, "post", fake_rp_post)
    rp_fb = RunpodProvider(pod_id="pod_fb", api_key="rp_key_fb")
    ok_fb, msg_fb = asyncio.run(rp_fb.auto_stop_instance(dry_run=False))
    assert ok_fb is True
    assert "REST" in msg_fb
    assert seen_rp_urls == [
        "https://api.runpod.io/graphql",
        "https://rest.runpod.io/v1/pods/pod_fb/stop",
    ]

    # 4. Vast.ai REST stop & secret redaction
    vast_secret = "vast_SECRET_API_KEY"

    async def fake_vast_put_ok(self, url, **kwargs):
        return _FakeResp(200, {"success": True})

    monkeypatch.setattr(httpx.AsyncClient, "put", fake_vast_put_ok)
    vast_p = VastAIProvider(instance_id="v-123", api_key=vast_secret)
    v_ok, v_msg = asyncio.run(vast_p.auto_stop_instance(dry_run=False))
    assert v_ok is True
    assert "REST" in v_msg

    async def fake_vast_put_err(self, url, **kwargs):
        raise RuntimeError(f"bad token {vast_secret}")

    monkeypatch.setattr(httpx.AsyncClient, "put", fake_vast_put_err)
    v_fail, v_err = asyncio.run(vast_p.auto_stop_instance(dry_run=False))
    assert v_fail is False
    assert vast_secret not in v_err
    assert "***REDACTED***" in v_err

    # 5. ThunderCompute auto_stop: missing tnr vs success
    tnr_p = ThunderComputeProvider(instance_id="tnr-55")
    t_no_bin, t_no_msg = asyncio.run(tnr_p.auto_stop_instance(dry_run=False))
    assert t_no_bin is False
    assert "tnr CLI" in t_no_msg

    monkeypatch.setattr(providers_mod.shutil, "which", lambda n: "/usr/bin/tnr" if n == "tnr" else None)

    async def fake_tnr_stop(cmd, env=None, timeout_sec=30.0):
        return 0, "stopped", ""

    monkeypatch.setattr(providers_mod, "_run_subprocess", fake_tnr_stop)
    t_yes, t_yes_msg = asyncio.run(tnr_p.auto_stop_instance(dry_run=False))
    assert t_yes is True
    assert "tnr CLI" in t_yes_msg

    # 6. LocalProvider preflight without nvidia-smi remains ok=True with warning
    monkeypatch.setattr(providers_mod.shutil, "which", lambda _n: None)
    loc = LocalProvider(workspace_dir=str(tmp_path))
    loc_rep = asyncio.run(loc.preflight_check())
    assert loc_rep.ok is True
    assert loc_rep.gpu_count == 0
    assert any("nvidia-smi" in w for w in loc_rep.warnings)


def test_storage_sync_security_fts_merge_and_daemon_edge_cases(tmp_path: Path, monkeypatch):
    import json
    import sqlite3
    import subprocess

    # 1. build_ssh_tunnel_command rejects empty host
    with pytest.raises(ValueError, match="remote_host"):
        build_ssh_tunnel_command("")

    # 2. RemoteStorageSync security guards (symlink, absolute path, pack traversal, cleanup_staging traversal)
    sync = RemoteStorageSync(
        local_input_dir=tmp_path / "in",
        local_output_dir=tmp_path / "out",
        local_db_path=tmp_path / "out" / "run_state.sqlite",
    )
    (tmp_path / "in").mkdir(parents=True)
    with pytest.raises(ValueError, match="traversal|escapes"):
        sync.pack_delta_archive(tmp_path / "in", ["../escape.txt"], tmp_path / "out.tar.gz")
    from gp_newspaper_ocr.v2.storage_sync import _validate_safe_relpath

    with pytest.raises(ValueError, match="Null byte"):
        _validate_safe_relpath("bad\x00name.txt")

    sym_tar = tmp_path / "symlink.tar.gz"
    with tarfile.open(sym_tar, "w:gz") as tar:
        info = tarfile.TarInfo(name="link_out")
        info.type = tarfile.SYMTYPE
        info.linkname = "/etc/passwd"
        tar.addfile(info)
    with pytest.raises(ValueError, match="Symlink|hardlink"):
        sync.unpack_delta_archive(sym_tar, tmp_path / "extract_sym")

    abs_tar = tmp_path / "abs.tar.gz"
    with tarfile.open(abs_tar, "w:gz") as tar:
        info = tarfile.TarInfo(name="/etc/evil")
        data = b"x"
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    with pytest.raises(ValueError, match="Absolute"):
        sync.unpack_delta_archive(abs_tar, tmp_path / "extract_abs")

    st_root = tmp_path / "staging"
    (st_root / "legit" / "crops").mkdir(parents=True)
    (st_root / "legit" / "crops" / "a.jpg").write_bytes(b"123")
    c_stats = sync.cleanup_completed_staging(st_root, ["../outside", "bad/slash", "bad\\slash"])
    assert c_stats["pages_cleaned"] == 0
    assert (st_root / "legit" / "crops" / "a.jpg").is_file()

    # 3. _merge_sqlite_db_into_target never downgrades completed -> pending and merges articles_fts
    from gp_newspaper_ocr.search.search_engine import ArticleSearchEngine
    from gp_newspaper_ocr.v2.storage_sync import _merge_sqlite_db_into_target

    src_db_p = tmp_path / "src.sqlite"
    dst_db_p = tmp_path / "dst.sqlite"
    src_db = CheckpointDatabase(src_db_p)
    dst_db = CheckpointDatabase(dst_db_p)

    img_f = tmp_path / "in" / "1979_p1.jpg"
    img_f.write_bytes(b"img")
    src_db.register_files([img_f])
    dst_db.register_files([img_f])

    # Destination is already completed; source is still pending -> destination must stay completed
    dst_db.set_task_status("in_1979_p1", status="completed", output_dir=str(tmp_path / "out" / "p1"))
    dst_db.set_v2_phase_status("in_1979_p1", "completed")

    # Source has an indexed FTS article
    src_se = ArticleSearchEngine(src_db_p)
    with sqlite3.connect(str(src_db_p)) as sconn:
        sconn.execute(
            """
            INSERT INTO articles_fts (article_id, issue_date, issue_number, page_num, masthead, category, headline, subtitle, byline, body_text, search_text, output_dir)
            VALUES ('art_01', '1979-05-28', '제1호', '1', '안동대학보', '보도', '개교 식전', '', '', '慶北大學校 본문', '개교 식전 慶北大學校', '/out/p1')
            """
        )
        sconn.commit()
    _ = src_se

    _merge_sqlite_db_into_target(src_db_p, dst_db_p)
    assert dst_db.get_task("in_1979_p1").v2_phase == "completed"
    assert dst_db.get_task("in_1979_p1").status == "completed"
    with sqlite3.connect(str(dst_db_p)) as dconn:
        fts_cnt = dconn.execute("SELECT COUNT(*) FROM articles_fts").fetchone()[0]
        assert fts_cnt == 1

    # Merging an uninitialized DB without page_tasks must NOT clobber populated dst_db
    empty_src_p = tmp_path / "empty_src.sqlite"
    with sqlite3.connect(str(empty_src_p)) as econn:
        econn.execute("CREATE TABLE dummy (id INTEGER PRIMARY KEY)")
        econn.commit()
    _merge_sqlite_db_into_target(empty_src_p, dst_db_p)
    assert dst_db.get_task("in_1979_p1") is not None
    assert dst_db.get_task("in_1979_p1").v2_phase == "completed"

    # 4. SSH pull_from_remote flow (manifest -> pack -> scp -> unpack -> rebase -> merge)
    ssh_pull_sync = RemoteStorageSync(
        local_input_dir=tmp_path / "win_local" / "data" / "input",
        local_output_dir=tmp_path / "win_local" / "output_dataset",
        local_db_path=tmp_path / "win_local" / "output_dataset" / "run_state.sqlite",
        remote_host="203.0.113.55",
    )
    remote_arc_buf = tmp_path / "mock_remote_pull.tar.gz"
    remote_db_p = tmp_path / "mock_remote_db.sqlite"
    rdb = CheckpointDatabase(remote_db_p)
    with sqlite3.connect(str(remote_db_p)) as rconn:
        rconn.execute(
            """
            INSERT INTO page_tasks (task_id, file_path, status, output_dir, v2_phase, v2_staging_dir, created_at, updated_at)
            VALUES ('t_rem', '/workspace/gp-newspaper-ocr/data/input/1979/1면.jpg', 'completed', '/workspace/gp-newspaper-ocr/output_dataset/1979-05-28_p01', 'completed', '/workspace/gp-newspaper-ocr/output_dataset/.v2_staging/1979_1면', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')
            """
        )
        rconn.commit()
    _ = rdb
    from gp_newspaper_ocr.v2.storage_sync import _safe_sqlite_backup

    remote_db_snap = tmp_path / "mock_remote_db_snap.sqlite"
    _safe_sqlite_backup(remote_db_p, remote_db_snap)
    with tarfile.open(remote_arc_buf, "w:gz") as tar:
        meta_bytes = b'{"page_num": 1}'
        ti = tarfile.TarInfo(name="1979-05-28_p01/page_meta.json")
        ti.size = len(meta_bytes)
        tar.addfile(ti, io.BytesIO(meta_bytes))
        tar.add(remote_db_snap, arcname="__sync_db__/run_state.sqlite")

    def fake_ssh_run_cmd(cmd: List[str], timeout_sec: float = 300.0, input_text=None):
        joined = " ".join(cmd)
        if cmd[0] == "scp":
            local_dst = Path(cmd[-1])
            local_dst.write_bytes(remote_arc_buf.read_bytes())
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")
        if "print(json.dumps(out))" in joined:
            manifest = {
                "1979-05-28_p01/page_meta.json": {"size": 14, "mtime": 1.0, "sha256": "abc"},
                "run_state.sqlite": {"size": 100, "mtime": 1.0, "sha256": "def"},
            }
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout=json.dumps(manifest), stderr="")
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(ssh_pull_sync, "_run_cmd", fake_ssh_run_cmd)
    pull_ssh_res = ssh_pull_sync.pull_from_remote(dry_run=False)
    assert pull_ssh_res.db_synced is True
    assert (tmp_path / "win_local" / "output_dataset" / "1979-05-28_p01" / "page_meta.json").is_file()
    local_pulled_db = CheckpointDatabase(tmp_path / "win_local" / "output_dataset" / "run_state.sqlite")
    t_rem = local_pulled_db.get_task("t_rem")
    assert t_rem is not None and t_rem.v2_phase == "completed"
    assert "win_local" in (t_rem.output_dir or "")

    # 5. RemoteControlDaemon edge cases: output manifest exclusions, 400 error handling, marker persistence
    ws = tmp_path / "daemon_ws"
    (ws / "data" / "input").mkdir(parents=True)
    (ws / "output_dataset" / ".v2_staging" / "t1").mkdir(parents=True)
    (ws / "output_dataset" / ".sync_archives").mkdir(parents=True)
    (ws / "output_dataset" / "1979-05-28_p01").mkdir(parents=True)
    (ws / "output_dataset" / "1979-05-28_p01" / "page_meta.json").write_text("{}", encoding="utf-8")
    (ws / "output_dataset" / ".v2_staging" / "t1" / "tmp.jpg").write_bytes(b"skip")
    (ws / "output_dataset" / ".sync_archives" / "arc.tar.gz").write_bytes(b"skip")
    (ws / "output_dataset" / "run_state.sqlite-wal").write_bytes(b"skip")

    daemon = RemoteControlDaemon(workspace_dir=ws, mock_mode=True)
    client = TestClient(daemon.app)

    r_out_mf = client.get("/sync/manifest?target=output")
    assert r_out_mf.status_code == 200
    out_files = r_out_mf.json()["files"]
    assert "1979-05-28_p01/page_meta.json" in out_files
    assert not any(".v2_staging" in k or ".sync_archives" in k or k.endswith("-wal") for k in out_files)

    # Invalid stage_id returns HTTP 400
    r_bad = client.post("/phase/start", json={"profile": "v2-24g", "stage_id": "nonexistent"})
    assert r_bad.status_code == 400
    assert r_bad.json()["status"] == "error"

    # Custom repo_id writes .v2_active_phase marker and /phase/stop removes it
    r_custom = client.post(
        "/phase/start",
        json={"stage_id": "stage3_verify", "repo_id": "org/custom-verifier", "parallel_mode": "single", "dtype": "bfloat16"},
    )
    assert r_custom.status_code == 200
    assert (ws / ".v2_active_phase").read_text(encoding="utf-8") == "stage3_verify"
    daemon._phase_override = None
    assert daemon._resolve_active_phase() == "stage3_verify"

    r_stop = client.post("/phase/stop")
    assert r_stop.status_code == 200
    assert not (ws / ".v2_active_phase").exists()


# ---------------------------------------------------------------------------
# v2 진단 수정 회귀 테스트 (데몬 인증 / 플래그 화이트리스트 / 헤더 / 스테이징 정리)
# ---------------------------------------------------------------------------


def test_remote_daemon_requires_bearer_token(tmp_path: Path):
    ws = tmp_path / "ws_auth"
    daemon = RemoteControlDaemon(workspace_dir=ws, mock_mode=True, auth_token="s3cr3t-token")
    client = TestClient(daemon.app)
    payload = {"profile": "v2-24g", "stage_id": "stage1b_grouping"}

    r_missing = client.post("/phase/start", json=payload)
    assert r_missing.status_code == 401

    r_wrong = client.post(
        "/phase/start", json=payload, headers={"Authorization": "Bearer wrong"}
    )
    assert r_wrong.status_code == 401

    r_ok = client.post(
        "/phase/start",
        json=payload,
        headers={"Authorization": "Bearer s3cr3t-token"},
    )
    assert r_ok.status_code == 200
    assert r_ok.json()["status"] == "ok"

    assert client.post("/phase/stop").status_code == 401
    assert (
        client.post(
            "/phase/stop", headers={"Authorization": "Bearer s3cr3t-token"}
        ).status_code
        == 200
    )


def test_remote_daemon_reads_token_from_env(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("V2_REMOTE_DAEMON_TOKEN", "env-token")
    ws = tmp_path / "ws_env"
    daemon = RemoteControlDaemon(workspace_dir=ws, mock_mode=True)
    client = TestClient(daemon.app)
    payload = {"profile": "v2-24g", "stage_id": "stage1b_grouping"}

    assert client.post("/phase/start", json=payload).status_code == 401
    r_ok = client.post(
        "/phase/start", json=payload, headers={"Authorization": "Bearer env-token"}
    )
    assert r_ok.status_code == 200


def test_remote_daemon_extra_vllm_args_whitelist(tmp_path: Path):
    from gp_newspaper_ocr.v2.remote_daemon import validate_extra_vllm_args

    for bad in (
        ["--model", "evil/model"],
        ["--host", "0.0.0.0"],
        ["--port", "9999"],
        ["--api-key", "leak"],
        ["--unknown-flag", "x"],
    ):
        with pytest.raises(ValueError):
            validate_extra_vllm_args(bad)

    validate_extra_vllm_args(
        [
            "--max-num-seqs",
            "4",
            "--attention-config.indexer_kv_dtype",
            "fp8",
            "--kv-offloading-size",
            "8",
            "--disable-hybrid-kv-cache-manager",
        ]
    )

    ws = tmp_path / "ws_args"
    daemon = RemoteControlDaemon(workspace_dir=ws, mock_mode=True)
    client = TestClient(daemon.app)
    base = {
        "stage_id": "stage3_verify",
        "repo_id": "org/custom-verifier",
        "parallel_mode": "single",
        "dtype": "bfloat16",
    }

    r_bad = client.post("/phase/start", json={**base, "extra_vllm_args": ["--model", "evil"]})
    assert r_bad.status_code == 400
    assert "Disallowed" in r_bad.json()["error"]

    r_good = client.post(
        "/phase/start",
        json={
            **base,
            "extra_vllm_args": [
                "--max-num-seqs",
                "2",
                "--attention-config.indexer_kv_dtype",
                "fp8",
            ],
        },
    )
    assert r_good.status_code == 200


def test_vllm_manager_sends_bearer_token_to_daemon(monkeypatch):
    import httpx
    from gp_newspaper_ocr.v2.config_v2 import get_v2_profile
    from gp_newspaper_ocr.v2.vllm_controller import VLLMPhaseLifecycleManager

    monkeypatch.setenv("V2_REMOTE_DAEMON_TOKEN", "abc123")
    seen_headers: List[dict] = []

    class _FakeResp:
        status_code = 200
        text = "{}"

        def json(self):
            return {"status": "ok"}

    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def post(self, url: str, json=None, headers=None, **kwargs):
            seen_headers.append(dict(headers or {}))
            return _FakeResp()

    monkeypatch.setattr(httpx, "AsyncClient", _FakeAsyncClient)
    spec = get_v2_profile("v2-24g").get_stage("stage1b_grouping")
    mgr = VLLMPhaseLifecycleManager(
        endpoints=["http://127.0.0.1:18000/v1"],
        external_managed=True,
        daemon_url="http://127.0.0.1:18090",
    )

    async def _run():
        await mgr.start_phase_servers(spec)
        await mgr.stop_current_phase()

    asyncio.run(_run())
    assert seen_headers
    assert all(h.get("Authorization") == "Bearer abc123" for h in seen_headers)


def test_storage_sync_cleanup_intermediate_artifacts(tmp_path: Path):
    staging = tmp_path / ".v2_staging"
    done_dir = staging / "task_done"
    (done_dir / "crops").mkdir(parents=True)
    (done_dir / "crops" / "art_01.jpg").write_bytes(b"12345")
    (done_dir / "stage2b_page_result.json").write_text("{}", encoding="utf-8")

    intermediate = [
        "som_overlay.jpg",
        "deskewed_vlm.jpg",
        "deskewed_archive.jpg",
        "stage1a.json",
        "stage1b_layout.json",
        "stage2a_draft.json",
        "preprocess_meta.json",
    ]
    for name in intermediate:
        (done_dir / name).write_bytes(b"abc")

    sync = RemoteStorageSync(
        local_input_dir=tmp_path / "in",
        local_output_dir=tmp_path / "out",
        local_db_path=tmp_path / "out" / "run_state.sqlite",
    )
    stats = sync.cleanup_completed_staging(
        staging, ["task_done"], remove_intermediate_artifacts=True
    )
    assert stats["pages_cleaned"] == 1
    assert not (done_dir / "crops").exists()
    for name in intermediate:
        assert not (done_dir / name).exists()
    assert (done_dir / "stage2b_page_result.json").is_file()
    assert stats["files_removed"] == 1 + len(intermediate)
    assert stats["bytes_freed"] == 5 + 3 * len(intermediate)

    # 기본값(False)에서는 중간 산출물을 보존합니다.
    def_dir = staging / "task_keep"
    def_dir.mkdir(parents=True)
    (def_dir / "stage1a.json").write_text("{}", encoding="utf-8")
    sync.cleanup_completed_staging(staging, ["task_keep"])
    assert (def_dir / "stage1a.json").is_file()


def test_load_balancer_resets_schema_downgrades_after_context_400(monkeypatch):
    import httpx
    from pydantic import BaseModel
    from gp_newspaper_ocr.v2.client_pool import DualVLLMLoadBalancer

    class _Schema(BaseModel):
        answer: str

    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        n = calls["n"]
        if n in (1, 2):
            return httpx.Response(400, text="invalid guided_json response_format schema")
        if n == 3:
            return httpx.Response(400, text="maximum context length exceeded")
        if n in (4, 5):
            return httpx.Response(400, text="invalid response_format schema")
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"answer": "ok"}'}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )

    monkeypatch.setattr(
        DualVLLMLoadBalancer,
        "_next_schema_mode_on_400",
        staticmethod(lambda mode, body: "json_object" if mode != "json_object" else "json_schema"),
    )
    pool = DualVLLMLoadBalancer(
        endpoints=["http://127.0.0.1:8000/v1"],
        transport=httpx.MockTransport(handler),
        max_retries=2,
    )

    async def _run():
        try:
            return await pool.chat_completion_json(
                model="test-model",
                messages=[{"role": "user", "content": "hello"}],
                response_schema=_Schema,
                max_tokens=2048,
            )
        finally:
            await pool.aclose()

    text, usage = asyncio.run(_run())
    assert "ok" in text
    assert usage["total_tokens"] == 2
    # 리셋이 없으면 두 번째 컨텍스트 400 이후 세 번째 스키마 400에서 실패합니다.
    assert calls["n"] == 6
