"""Tests for Google Colab single-GPU v2 support, capability safeguards, and CLI integration."""

from __future__ import annotations

import asyncio
import json
import sys
import types
from pathlib import Path
from unittest.mock import patch

import pytest
from PIL import Image, ImageDraw

from gp_newspaper_ocr.orchestrator.db import CheckpointDatabase
from gp_newspaper_ocr.v2.colab_support import (
    COLAB_PROFILE_A100_40G,
    COLAB_PROFILE_A100_80G,
    COLAB_PROFILE_L4,
    COLAB_PROFILE_T4,
    GPUInfo,
    colab_runtime_summary,
    configure_colab_environment,
    estimate_pages_per_ccu_budget,
    parse_gpu_query_output,
    recommend_colab_profile,
)
from gp_newspaper_ocr.v2.config_v2 import COMMERCIAL_VERIFIER_MODEL, get_v2_profile
from gp_newspaper_ocr.v2.pipeline_runner import V2SequentialBatchOrchestrator
from gp_newspaper_ocr.v2.providers import ColabProvider, get_cloud_provider
from gp_newspaper_ocr.v2.vllm_controller import VLLMPhaseLifecycleManager


def test_parse_gpu_query_and_recommend_profiles() -> None:
    raw = "\n".join(
        [
            "Tesla T4, 15360, 7.5",
            "NVIDIA L4, 23034, 8.9",
            "NVIDIA A100-SXM4-40GB, 40960, 8.0",
            "NVIDIA A100-SXM4-80GB, 81920, 8.0",
        ]
    )
    gpus = parse_gpu_query_output(raw)
    assert len(gpus) == 4
    assert gpus[0].supports_bf16 is False
    assert gpus[1].supports_bf16 is True

    assert recommend_colab_profile([gpus[0]]) == COLAB_PROFILE_T4
    assert recommend_colab_profile([gpus[1]]) == COLAB_PROFILE_L4
    assert recommend_colab_profile([gpus[2]]) == COLAB_PROFILE_A100_40G
    assert recommend_colab_profile([gpus[3]]) == COLAB_PROFILE_A100_80G

    with pytest.raises(RuntimeError):
        recommend_colab_profile([])
    with pytest.raises(RuntimeError):
        recommend_colab_profile([GPUInfo(name="GTX 1050", total_mb=4096, compute_cap=6.1)])


def test_colab_profiles_and_single_gpu_commercial_swap(monkeypatch: pytest.MonkeyPatch) -> None:
    # T4 profile uses float16 across all VLM stages
    p_t4 = get_v2_profile("v2-colab-t4")
    for sid in ("stage1a_visual", "stage1b_grouping", "stage2a_draft", "stage2b_ocr", "stage3_verify"):
        spec = p_t4.get_stage(sid)
        assert spec.parallel_mode == "single"
        assert spec.dtype == "float16"

    # Auto-resolution via mocked GPU detection
    monkeypatch.setattr(
        "gp_newspaper_ocr.v2.colab_support.detect_gpus",
        lambda timeout_sec=10.0: [GPUInfo(name="NVIDIA A100-SXM4-40GB", total_mb=40960, compute_cap=8.0)],
    )
    p_auto = get_v2_profile("v2-colab-auto")
    assert p_auto.name == COLAB_PROFILE_A100_40G
    assert p_auto.get_stage("stage2b_ocr").repo_id == "Qwen/Qwen3.8-27B-FP8"

    # Single-GPU commercial_license swap MUST preserve parallel_mode="single" (no dp2 crash on 1-GPU Colab)
    p_a100_80_comm = get_v2_profile("v2-colab-a100-80g", commercial_license=True)
    s3 = p_a100_80_comm.get_stage("stage3_verify")
    assert s3.repo_id == COMMERCIAL_VERIFIER_MODEL
    assert s3.parallel_mode == "single"
    assert "--kv-cache-dtype" not in s3.extra_vllm_args


def test_vllm_compute_capability_safeguards() -> None:
    mgr = VLLMPhaseLifecycleManager()
    l4_spec = get_v2_profile("v2-colab-l4").get_stage("stage2b_ocr")
    assert l4_spec.dtype == "bfloat16"
    assert "--kv-cache-dtype" in l4_spec.extra_vllm_args

    # On T4 (CC 7.5): bfloat16 -> float16, and --kv-cache-dtype fp8 stripped
    cmds_t4 = mgr.build_serve_commands(l4_spec, compute_cap=7.5)
    assert len(cmds_t4) == 1
    cmd_t4, env_t4 = cmds_t4[0]
    assert env_t4["CUDA_VISIBLE_DEVICES"] == "0"
    dtype_idx = cmd_t4.index("--dtype")
    assert cmd_t4[dtype_idx + 1] == "float16"
    assert "--kv-cache-dtype" not in cmd_t4

    # On A100 (CC 8.0): bfloat16 kept, --kv-cache-dtype fp8 stripped (< 8.9)
    cmd_a100, _ = mgr.build_serve_commands(l4_spec, compute_cap=8.0)[0]
    assert cmd_a100[cmd_a100.index("--dtype") + 1] == "bfloat16"
    assert "--kv-cache-dtype" not in cmd_a100

    # On L4 / H100 (CC 8.9 / 9.0): --kv-cache-dtype fp8 preserved
    cmd_l4, _ = mgr.build_serve_commands(l4_spec, compute_cap=8.9)[0]
    assert "--kv-cache-dtype" in cmd_l4

    # Qwen4 NVFP4 KV cache는 CC < 8.9(A100 SM80 등)에서 자동 제거되어야 한다.
    qwen4_spec = get_v2_profile("v2-100k").get_stage("stage2b_ocr")
    assert "nvfp4" in qwen4_spec.extra_vllm_args
    cmd_a100_qwen4, _ = mgr.build_serve_commands(qwen4_spec, compute_cap=8.0)[0]
    assert "--kv-cache-dtype" not in cmd_a100_qwen4


def test_colab_provider_and_env_setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    drive_root = tmp_path / "drive_ws"
    hf_dir = tmp_path / "local_hf"
    monkeypatch.delenv("DATASET_INPUT_DIR", raising=False)
    monkeypatch.delenv("DATASET_OUTPUT_DIR", raising=False)
    monkeypatch.delenv("CHECKPOINT_DB_PATH", raising=False)
    monkeypatch.delenv("V2_STAGING_DIR", raising=False)
    monkeypatch.delenv("HF_HOME", raising=False)

    applied = configure_colab_environment(
        drive_root=str(drive_root),
        hf_cache_dir=str(hf_dir),
        overwrite=True,
    )
    assert Path(applied["DATASET_INPUT_DIR"]).is_dir()
    assert Path(applied["DATASET_OUTPUT_DIR"]).is_dir()
    assert Path(applied["V2_STAGING_DIR"]).is_dir()
    assert Path(applied["HF_HOME"]).is_dir()

    prov = get_cloud_provider("colab", workspace_dir=str(drive_root), hf_cache_dir=str(hf_dir))
    assert isinstance(prov, ColabProvider)
    assert prov.resolve_endpoints() == ["http://127.0.0.1:8000/v1"]
    paths = prov.resolve_workspace_paths()
    assert paths["hf_cache"] == hf_dir

    # Dry-run & simulated google.colab.runtime.unassign()
    ok_dry, msg_dry = asyncio.run(prov.auto_stop_instance(dry_run=True))
    assert ok_dry is True and "dry-run" in msg_dry

    called = {"unassigned": False}
    fake_colab = types.ModuleType("google.colab")
    fake_runtime = types.ModuleType("google.colab.runtime")
    fake_runtime.unassign = lambda: called.__setitem__("unassigned", True)  # type: ignore[attr-defined]
    fake_colab.runtime = fake_runtime  # type: ignore[attr-defined]

    with patch.dict(sys.modules, {"google.colab": fake_colab, "google.colab.runtime": fake_runtime}):
        ok_stop, _ = asyncio.run(prov.auto_stop_instance(dry_run=False))
        assert ok_stop is True
        assert called["unassigned"] is True


def test_colab_orchestrator_end_to_end_mock_and_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    in_dir = tmp_path / "input"
    out_dir = tmp_path / "output"
    st_dir = out_dir / ".v2_staging"
    in_dir.mkdir(parents=True)

    sample_img = in_dir / "1979-05-28_p01.jpg"
    im = Image.new("RGB", (640, 900), (245, 244, 238))
    draw = ImageDraw.Draw(im)
    draw.rectangle((40, 40, 600, 120), fill=(30, 30, 30))
    draw.rectangle((40, 150, 300, 820), outline=(40, 40, 40), width=3)
    im.save(sample_img, format="JPEG")
    im.close()

    db = CheckpointDatabase(out_dir / "run_state.sqlite")
    db.register_files([sample_img])

    orch = V2SequentialBatchOrchestrator(
        db=db,
        profile_name="v2-colab-t4",
        provider_name="colab",
        auto_stop=False,
        staging_root=st_dir,
        output_dir=out_dir,
        mock_mode=True,
    )
    assert orch.endpoints is None or orch.vllm_manager._resolve_target_endpoints(orch.profile.get_stage("stage2b_ocr")) == [
        "http://127.0.0.1:8000/v1"
    ]
    res = asyncio.run(orch.run_v2_batch(phase="all", limit=1))
    assert res["completed_pages"] == 1
    assert res["profile"] == "v2-colab-t4"

    # CLI colab-info JSON check
    monkeypatch.setattr(
        "gp_newspaper_ocr.v2.colab_support.detect_gpus",
        lambda timeout_sec=10.0: [GPUInfo(name="NVIDIA L4", total_mb=23034, compute_cap=8.9)],
    )
    summary = colab_runtime_summary()
    assert summary["recommended_profile"] == COLAB_PROFILE_L4
    est = estimate_pages_per_ccu_budget(COLAB_PROFILE_L4, 200.0)
    assert est["approx_pages"] > 100

    from gp_newspaper_ocr.cli import main

    monkeypatch.setattr(sys, "argv", ["newspaper-ocr", "colab-info", "--ccu", "200", "--json"])
    main()
    captured = capsys.readouterr().out
    parsed = json.loads(captured)
    assert parsed["recommended_profile"] == COLAB_PROFILE_L4


def test_colab_cli_remote_provider_and_storage_sync(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from gp_newspaper_ocr.v2.storage_sync import RemoteStorageSync

    monkeypatch.setattr("gp_newspaper_ocr.v2.providers.shutil.which", lambda name: "/usr/local/bin/colab" if name == "colab" else None)

    prov = get_cloud_provider("colab", v2_colab_session="gp-ocr", v2_colab_gpu="A100")
    assert isinstance(prov, ColabProvider)
    assert prov.session_name == "gp-ocr"
    assert prov.gpu_type == "A100"
    assert prov.workspace_dir == "/content/drive/MyDrive/gp-newspaper-ocr"

    assert prov.build_colab_new_command(high_mem=True) == [
        "/usr/local/bin/colab",
        "new",
        "-s",
        "gp-ocr",
        "--gpu",
        "A100",
        "--high-mem",
    ]
    assert prov.build_colab_drivemount_command() == ["/usr/local/bin/colab", "drivemount", "-s", "gp-ocr"]
    assert prov.build_colab_ssh_command("nvidia-smi") == [
        "/usr/local/bin/colab",
        "ssh",
        "-s",
        "gp-ocr",
        "--",
        "nvidia-smi",
    ]
    assert prov.build_colab_upload_command("/tmp/a.tar.gz", "/content/a.tar.gz") == [
        "/usr/local/bin/colab",
        "upload",
        "-s",
        "gp-ocr",
        "/tmp/a.tar.gz",
        "/content/a.tar.gz",
    ]
    assert prov.build_colab_download_command("/content/b.tar.gz", "/tmp/b.tar.gz") == [
        "/usr/local/bin/colab",
        "download",
        "-s",
        "gp-ocr",
        "/content/b.tar.gz",
        "/tmp/b.tar.gz",
    ]
    assert prov.build_colab_stop_command() == ["/usr/local/bin/colab", "stop", "-s", "gp-ocr"]

    # Remote preflight, provision, and stop via mocked _run_subprocess
    recorded_cmds: list[list[str]] = []

    async def _fake_run_subprocess(cmd: list[str], env=None, timeout_sec=30.0):
        recorded_cmds.append(list(cmd))
        if len(cmd) >= 2 and cmd[1] == "ssh":
            out = (
                "NVIDIA L4, 22400\n"
                "__DISK_SEP__\n"
                "Filesystem 1024-blocks Used Available Capacity Mounted on\n"
                "/dev/sda1 104857600 20971520 83886080 20% /content\n"
            )
            return 0, out, ""
        return 0, "ok", ""

    monkeypatch.setattr("gp_newspaper_ocr.v2.providers._run_subprocess", _fake_run_subprocess)
    monkeypatch.setattr("gp_newspaper_ocr.v2.colab_support.is_colab_runtime", lambda: False)

    ok_prov, msg_prov = asyncio.run(prov.provision_session(gpu_type="L4", mount_drive=True))
    assert ok_prov is True and "gp-ocr" in msg_prov
    assert recorded_cmds[0][:4] == ["/usr/local/bin/colab", "new", "-s", "gp-ocr"]
    assert recorded_cmds[1] == ["/usr/local/bin/colab", "drivemount", "-s", "gp-ocr"]

    report = asyncio.run(prov.preflight_check())
    assert report.ok is True
    assert report.gpu_count == 1
    assert report.gpus == ["NVIDIA L4"]
    assert report.disk_free_gb >= 79.0

    ok_stop, msg_stop = asyncio.run(prov.auto_stop_instance(dry_run=False))
    assert ok_stop is True and "google-colab-cli" in msg_stop
    assert recorded_cmds[-1] == ["/usr/local/bin/colab", "stop", "-s", "gp-ocr"]

    # RemoteStorageSync switches transport seamlessly to colab ssh/upload/download
    sync = RemoteStorageSync(
        local_input_dir=tmp_path / "in",
        local_output_dir=tmp_path / "out",
        local_db_path=tmp_path / "out" / "run_state.sqlite",
        provider=prov,
    )
    assert sync._uses_colab_cli() is True
    assert sync._build_ssh_cmd("ls")[:4] == ["/usr/local/bin/colab", "ssh", "-s", "gp-ocr"]
    assert sync._build_upload_cmd("/tmp/x", "/content/x")[:4] == [
        "/usr/local/bin/colab",
        "upload",
        "-s",
        "gp-ocr",
    ]
    assert sync._build_download_cmd("/content/y", "/tmp/y")[:4] == [
        "/usr/local/bin/colab",
        "download",
        "-s",
        "gp-ocr",
    ]

    # CLI colab-launch --dry-run smoke test
    from gp_newspaper_ocr.cli import main

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "newspaper-ocr",
            "colab-launch",
            "--session",
            "gp-ocr",
            "--gpu",
            "L4",
            "--profile",
            "v2-colab-auto",
            "--limit",
            "5",
            "--push",
            "--pull",
            "--dry-run",
        ],
    )
    main()
    out_txt = capsys.readouterr().out
    assert "[colab-launch provision]" in out_txt
    assert "colab new -s gp-ocr --gpu L4" in out_txt or "/usr/local/bin/colab new -s gp-ocr --gpu L4" in out_txt
    assert "[colab-launch push]" in out_txt
    assert "deploy_remote_gpu.sh" in out_txt
    assert "[colab-launch pull]" in out_txt
    assert "[colab-launch stop]" in out_txt



# ---------------------------------------------------------------------------
# v2 진단 수정 회귀 테스트 (on_pod 커널 unassign 안전장치 / 비밀값 마스킹)
# ---------------------------------------------------------------------------


def test_colab_auto_stop_respects_allow_kernel_unassign_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prov = ColabProvider(workspace_dir=str(tmp_path), hf_cache_dir=str(tmp_path / "hf"))

    calls = {"unassigned": False}
    fake_colab = types.ModuleType("google.colab")
    fake_runtime = types.ModuleType("google.colab.runtime")
    fake_runtime.unassign = lambda: calls.__setitem__("unassigned", True)  # type: ignore[attr-defined]
    fake_colab.runtime = fake_runtime  # type: ignore[attr-defined]

    with patch.dict(sys.modules, {"google.colab": fake_colab, "google.colab.runtime": fake_runtime}):
        ok, _msg = asyncio.run(prov.auto_stop_instance(dry_run=False, allow_kernel_unassign=False))
        assert ok is False
        assert calls["unassigned"] is False

        monkeypatch.setenv("V2_COLAB_ALLOW_UNASSIGN", "0")
        ok_env, _msg_env = asyncio.run(prov.auto_stop_instance(dry_run=False))
        assert ok_env is False
        assert calls["unassigned"] is False

    # 원격 세션이 구성된 경우 기본적으로 로컬 커널을 unassign하지 않습니다.
    remote_prov = ColabProvider(
        workspace_dir=str(tmp_path),
        hf_cache_dir=str(tmp_path / "hf"),
        session_name="gp-ocr",
    )
    calls["unassigned"] = False
    monkeypatch.setattr("gp_newspaper_ocr.v2.providers.shutil.which", lambda _name: None)
    with patch.dict(sys.modules, {"google.colab": fake_colab, "google.colab.runtime": fake_runtime}):
        monkeypatch.delenv("V2_COLAB_ALLOW_UNASSIGN", raising=False)
        ok_remote, _msg_remote = asyncio.run(remote_prov.auto_stop_instance(dry_run=False))
        assert ok_remote is False
        assert calls["unassigned"] is False


def test_colab_auto_stop_redacts_secret_in_unassign_error(tmp_path: Path) -> None:
    prov = ColabProvider(
        workspace_dir=str(tmp_path),
        hf_cache_dir=str(tmp_path / "hf"),
        ssh_key_path="TOP_SECRET_KEY",
    )
    fake_colab = types.ModuleType("google.colab")
    fake_runtime = types.ModuleType("google.colab.runtime")

    def _boom() -> None:
        raise RuntimeError("unassign failed for TOP_SECRET_KEY")

    fake_runtime.unassign = _boom  # type: ignore[attr-defined]
    fake_colab.runtime = fake_runtime  # type: ignore[attr-defined]

    with patch.dict(sys.modules, {"google.colab": fake_colab, "google.colab.runtime": fake_runtime}):
        ok, msg = asyncio.run(prov.auto_stop_instance(dry_run=False))

    assert ok is False
    assert "TOP_SECRET_KEY" not in msg
    assert "***REDACTED***" in msg
