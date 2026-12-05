from __future__ import annotations

import asyncio
import json
import sqlite3
import sys
from pathlib import Path
from typing import Any, Dict, List

import httpx
import pytest
from PIL import Image, ImageDraw
from pydantic import BaseModel

from gp_newspaper_ocr import cli
from gp_newspaper_ocr.config import (
    V2_EXECUTION_MODES,
    V2_PHASE_CHOICES,
    V2_PROFILES,
    V2_PROVIDERS,
    Settings,
    settings,
)
from gp_newspaper_ocr.models.schemas import (
    Article,
    Box,
    ImageAsset,
    LayoutSegment,
    PageLayoutResult,
    StandaloneContent,
)
from gp_newspaper_ocr.orchestrator.db import CheckpointDatabase, TaskRecord
from gp_newspaper_ocr.v2.client_pool import DualVLLMLoadBalancer
from gp_newspaper_ocr.v2.config_v2 import (
    COMMERCIAL_VERIFIER_MODEL,
    get_v2_profile,
)
from gp_newspaper_ocr.v2.pipeline_runner import V2SequentialBatchOrchestrator
from gp_newspaper_ocr.v2.som_renderer import (
    V2Stage1BGroupingSchema,
    group_articles_and_reading_order,
    render_som_overlay,
    save_stage1_crops,
)
from gp_newspaper_ocr.v2.stage1_layout import (
    DetectedLayoutBlock,
    PPDocLayoutV4Detector,
    V2Stage1AResult,
    V2VisualRefinementResult,
    apply_class_aware_nms,
    detect_newspaper_rule_lines,
    is_suspected_inverted_banner,
    refine_visual_assets_with_vlm,
    snap_boxes_to_rule_lines,
)
from gp_newspaper_ocr.v2.stage2_ocr import (
    run_stage2a_draft_for_page,
    run_stage2b_precision_for_page,
)
from gp_newspaper_ocr.v2.stage3_verifier import (
    resolve_stage3_model_id,
    run_stage3_visual_verification_for_page,
)
from gp_newspaper_ocr.v2.vllm_controller import VLLMPhaseLifecycleManager


class _MiniSchema(BaseModel):
    answer: str
    score: float


def _make_synthetic_newspaper_image(width: int = 900, height: int = 1200) -> Image.Image:
    """Create a synthetic newspaper page with rule lines, enclosed ad box, dark banner, and body columns."""
    img = Image.new("RGB", (width, height), (245, 245, 245))
    draw = ImageDraw.Draw(img)

    # Top masthead & rule lines
    draw.rectangle([40, 40, width - 40, 95], fill=(35, 35, 35))
    # Horizontal tier dividers
    draw.line([(40, 120), (width - 40, 120)], fill=(10, 10, 10), width=4)
    draw.line([(40, 560), (width - 40, 560)], fill=(10, 10, 10), width=4)
    draw.line([(40, 900), (width - 40, 900)], fill=(10, 10, 10), width=4)
    # Vertical column dividers
    draw.line([(450, 120), (450, 900)], fill=(10, 10, 10), width=4)

    # Inverted banner (black background with white strokes)
    draw.rectangle([60, 145, 420, 205], fill=(20, 20, 20))
    for x in range(85, 395, 28):
        draw.rectangle([x, 160, x + 16, 190], fill=(245, 245, 245))

    # Fake dark text lines in left column
    for y in range(230, 520, 24):
        draw.rectangle([65, y, 420, y + 10], fill=(30, 30, 30))

    # Fake photo block in right column
    draw.rectangle([480, 150, 840, 460], fill=(95, 95, 95))
    draw.rectangle([500, 175, 820, 435], fill=(130, 130, 130))

    # Enclosed box at bottom (boxed ad)
    draw.rectangle([80, 930, 820, 1140], outline=(10, 10, 10), width=5)
    draw.rectangle([140, 975, 760, 1020], fill=(30, 30, 30))
    return img


# ---------------------------------------------------------------------------
# 1. Config & DB & UI Backward Compatibility + v2 Support
# ---------------------------------------------------------------------------


def test_config_v2_defaults_and_profiles():
    assert V2_PROFILES == [
        "v2-100k",
        "v2-50k",
        "v2-flash-next",
        "v2-commercial",
        "v2-24g",
        "v2-colab-auto",
        "v2-colab-t4",
        "v2-colab-l4",
        "v2-colab-a100-40g",
        "v2-colab-a100-80g",
    ]
    assert V2_PROVIDERS == ["runpod", "vastai", "thunder", "colab", "local"]
    assert V2_EXECUTION_MODES == ["on_pod", "remote_tunnel"]
    assert V2_PHASE_CHOICES == ["all", "1a", "1b", "2a", "2b", "3"]

    fresh = Settings()
    assert fresh.pipeline_version in {"v1", "v2"}
    assert Settings.model_fields["pipeline_version"].default_factory() == "v1" or fresh.pipeline_version

    p50 = get_v2_profile("v2-50k")
    assert p50.commercial_safe is False
    assert p50.get_stage("stage1b_grouping").repo_id == "Qwen/Qwen4-35B-A3B-FP8"
    assert p50.get_stage("stage1b_grouping").parallel_mode == "dp2"
    assert p50.get_stage("stage3_verify").repo_id == "LGAI-EXAONE/EXAONE-4.5-33B-FP8"

    p100 = get_v2_profile("v2-100k")
    assert p100.get_stage("stage1a_layout").parallel_mode == "local_cv"
    assert p100.get_stage("stage1b_grouping").repo_id == "Qwen/Qwen4-35B-A3B-FP8"
    assert p100.get_stage("stage1b_grouping").parallel_mode == "dp2"
    assert p100.get_stage("stage2a_draft").repo_id == "PaddlePaddle/PaddleOCR-VL-1.8"
    assert p100.get_stage("stage2b_ocr").repo_id == "Qwen/Qwen4-35B-A3B-FP8"
    assert p100.get_stage("stage2b_ocr").dtype == "fp8"
    assert p100.get_stage("stage3_verify").repo_id == "LGAI-EXAONE/EXAONE-4.5-33B"

    pcomm = get_v2_profile("v2-commercial")
    assert pcomm.commercial_safe is True
    assert pcomm.get_stage("stage3_verify").repo_id == COMMERCIAL_VERIFIER_MODEL
    assert pcomm.get_stage("stage3_verify").parallel_mode == "dp2"
    assert pcomm.get_stage("stage3_verify").dtype == "bfloat16"

    # --commercial flag overrides EXAONE in both v2-50k and v2-100k
    p100_comm = get_v2_profile("v2-100k", commercial_license=True)
    assert p100_comm.commercial_safe is True
    assert p100_comm.get_stage("stage3_verify").repo_id == COMMERCIAL_VERIFIER_MODEL
    p50_comm = get_v2_profile("v2-50k", commercial_license=True)
    assert p50_comm.get_stage("stage3_verify").repo_id == COMMERCIAL_VERIFIER_MODEL

    # v2-24g single-GPU experimental profile + aliases
    p24 = get_v2_profile("v2-24g")
    assert p24.name == "v2-24g"
    assert get_v2_profile("24g").name == "v2-24g"
    assert get_v2_profile("v2-rtx4000").name == "v2-24g"
    assert p24.get_stage("stage1a_layout").parallel_mode == "local_cv"
    for stg in ("stage1a_visual", "stage1b_grouping", "stage2b_ocr", "stage3_verify"):
        sp = p24.get_stage(stg)
        assert sp.parallel_mode == "single"
        assert sp.repo_id == "Qwen/Qwen3.5-9B"
        assert sp.max_model_len == 8192
    sp24_draft = p24.get_stage("stage2a_draft")
    assert sp24_draft.parallel_mode == "single"
    assert sp24_draft.repo_id == "PaddlePaddle/PaddleOCR-VL-1.8"
    assert sp24_draft.guided_json is False

    # Deduplicated repo list & validation errors
    assert p100.all_repo_ids() == [
        "PaddlePaddle/PP-DocLayoutV4_safetensors",
        "Qwen/Qwen4-35B-A3B-FP8",
        "PaddlePaddle/PaddleOCR-VL-1.8",
        "LGAI-EXAONE/EXAONE-4.5-33B",
    ]
    assert p24.all_repo_ids() == [
        "PaddlePaddle/PP-DocLayoutV4_safetensors",
        "Qwen/Qwen3.5-9B",
        "PaddlePaddle/PaddleOCR-VL-1.8",
    ]

    # Qwen3.8-Flash-Next 실험 프로파일은 TP=2 + host N-gram offload를 사용한다.
    pfn = get_v2_profile("v2-flash-next")
    assert pfn.name == "v2-flash-next"
    assert pfn.get_stage("stage1b_grouping").repo_id == "Qwen/Qwen3.8-Flash-Next-FP8"
    assert pfn.get_stage("stage1b_grouping").parallel_mode == "tp2"
    assert any("engram-config" in a for a in pfn.get_stage("stage1b_grouping").extra_vllm_args)
    with pytest.raises(KeyError):
        p100.get_stage("unknown_stage")
    with pytest.raises(ValueError):
        get_v2_profile("unknown_profile")

    from gp_newspaper_ocr.v2.config_v2 import StageModelSpec

    with pytest.raises(ValueError):
        StageModelSpec(stage_id="s", role="r", repo_id="m", parallel_mode="dp4", dtype="bfloat16")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        StageModelSpec(stage_id="s", role="r", repo_id="m", parallel_mode="single", dtype="int4")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        StageModelSpec(stage_id="s", role="r", repo_id="m", parallel_mode="single", dtype="bfloat16", max_model_len=0)
    with pytest.raises(ValueError):
        StageModelSpec(stage_id="s", role="r", repo_id="m", parallel_mode="single", dtype="bfloat16", gpu_memory_utilization=1.2)


def test_db_v2_migration_and_phase_queries(tmp_path: Path):
    db_path = tmp_path / "legacy_v1.sqlite"
    # Create a legacy v1 SQLite database WITHOUT v2_phase or v2_staging_dir
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE page_tasks (
            task_id TEXT PRIMARY KEY,
            file_path TEXT NOT NULL,
            issue_date TEXT,
            page_num INTEGER,
            status TEXT NOT NULL DEFAULT 'pending',
            retry_count INTEGER NOT NULL DEFAULT 0,
            error_message TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            output_dir TEXT
        )
        """
    )
    conn.execute(
        """
        INSERT INTO page_tasks (task_id, file_path, status, created_at, updated_at)
        VALUES ('t_done_v1', '/tmp/a.jpg', 'completed', '2026-01-01T00:00:00', '2026-01-01T00:00:00'),
               ('t_pend_1', '/tmp/b.jpg', 'pending', '2026-01-01T00:01:00', '2026-01-01T00:01:00'),
               ('t_pend_2', '/tmp/c.jpg', 'pending', '2026-01-01T00:02:00', '2026-01-01T00:02:00')
        """
    )
    conn.commit()
    conn.close()

    # Constructing TaskRecord without v2 fields stays backward-compatible
    rec = TaskRecord(
        task_id="x",
        file_path="/tmp/x.jpg",
        status="pending",
        created_at="2026-01-01",
        updated_at="2026-01-01",
    )
    assert rec.v2_phase == "pending"
    assert rec.v2_staging_dir is None

    db = CheckpointDatabase(db_path)
    # t_done_v1 has status=='completed' and must NOT be selected by 1a
    p1a = db.get_tasks_for_v2_phase("1a")
    assert [t.task_id for t in p1a] == ["t_pend_1", "t_pend_2"]
    assert len(db.get_tasks_for_v2_phase("1a", limit=1)) == 1

    db.set_v2_phase_status("t_pend_1", "stage1a_done", str(tmp_path / "st1"))
    assert [t.task_id for t in db.get_tasks_for_v2_phase("1b")] == ["t_pend_1"]
    assert db.get_task("t_pend_1").v2_staging_dir == str(tmp_path / "st1")

    db.set_v2_phase_status("t_pend_1", "stage1b_done")
    assert [t.task_id for t in db.get_tasks_for_v2_phase("2a")] == ["t_pend_1"]
    # Existing v2_staging_dir preserved when staging_dir=None
    assert db.get_task("t_pend_1").v2_staging_dir == str(tmp_path / "st1")

    db.set_v2_phase_status("t_pend_1", "stage2a_done")
    assert [t.task_id for t in db.get_tasks_for_v2_phase("2b")] == ["t_pend_1"]

    db.set_v2_phase_status("t_pend_1", "stage2b_done")
    assert [t.task_id for t in db.get_tasks_for_v2_phase("3")] == ["t_pend_1"]

    db.set_v2_phase_status("t_pend_1", "completed")
    stats = db.get_v2_phase_stats()
    assert stats["completed"] == 1
    assert stats["pending"] == 2  # t_done_v1 + t_pend_2

    assert db.get_tasks_for_v2_phase("1a", limit=0) == []
    with pytest.raises(ValueError):
        db.get_tasks_for_v2_phase("invalid_phase")

    # Legacy DB with completed + non-empty output_dir auto-migrates to v2_phase='completed',
    # while failed and needs_review tasks are excluded from get_tasks_for_v2_phase('1a').
    mig_db_path = tmp_path / "legacy_v1_with_out.sqlite"
    mconn = sqlite3.connect(str(mig_db_path))
    mconn.execute(
        """
        CREATE TABLE page_tasks (
            task_id TEXT PRIMARY KEY,
            file_path TEXT NOT NULL,
            issue_date TEXT,
            page_num INTEGER,
            status TEXT NOT NULL DEFAULT 'pending',
            retry_count INTEGER NOT NULL DEFAULT 0,
            error_message TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            output_dir TEXT
        )
        """
    )
    mconn.execute(
        """
        INSERT INTO page_tasks (task_id, file_path, status, created_at, updated_at, output_dir)
        VALUES ('t_v1_out', '/tmp/done.jpg', 'completed', '2026-01-01T00:00:00', '2026-01-01T00:00:00', '/tmp/out_done'),
               ('t_failed', '/tmp/fail.jpg', 'failed', '2026-01-01T00:01:00', '2026-01-01T00:01:00', NULL),
               ('t_review', '/tmp/rev.jpg', 'needs_review', '2026-01-01T00:02:00', '2026-01-01T00:02:00', NULL),
               ('t_ready', '/tmp/ready.jpg', 'pending', '2026-01-01T00:03:00', '2026-01-01T00:03:00', NULL)
        """
    )
    mconn.commit()
    mconn.close()
    mig_db = CheckpointDatabase(mig_db_path)
    assert mig_db.get_task("t_v1_out").v2_phase == "completed"
    assert [t.task_id for t in mig_db.get_tasks_for_v2_phase("1a")] == ["t_ready"]

    # 'processing' tasks must also be excluded from get_tasks_for_v2_phase
    mig_db.set_task_status("t_ready", status="processing")
    assert mig_db.get_tasks_for_v2_phase("1a") == []
    mig_db.set_task_status("t_ready", status="pending")

    # reset_v2_phase: explicit empty task_ids=[] returns 0 even with from_phase;
    # from_phase + task_ids compose via AND; resetting failed clears error_message
    mig_db.set_task_status("t_failed", status="failed", error_message="boom")
    assert mig_db.reset_v2_phase(from_phase="completed", to_phase="pending", task_ids=[]) == 0
    assert mig_db.get_task("t_v1_out").v2_phase == "completed"
    assert mig_db.reset_v2_phase(from_phase="stage2b_done", to_phase="pending", task_ids=["t_v1_out"]) == 0
    assert mig_db.reset_v2_phase(from_phase="pending", to_phase="pending", task_ids=["t_failed"]) == 1
    reset_failed_rec = mig_db.get_task("t_failed")
    assert reset_failed_rec is not None and reset_failed_rec.status == "pending" and reset_failed_rec.error_message is None


def test_ui_ai_settings_v2_switch_and_env_save(tmp_path: Path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    saved_settings = settings.model_copy(deep=True)
    app_path = Path(__file__).resolve().parent.parent / "src" / "gp_newspaper_ocr" / "ui" / "app.py"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(settings, "dataset_input_dir", tmp_path / "input")
    monkeypatch.setattr(settings, "dataset_output_dir", tmp_path / "output")
    monkeypatch.setattr(settings, "checkpoint_db_path", tmp_path / "output" / "state.sqlite")
    monkeypatch.setattr(settings, "pipeline_version", "v1")

    try:
        at = AppTest.from_file(str(app_path), default_timeout=25).run()
        assert not at.exception
        pipe_radio = [r for r in at.radio if r.key == "ai_cfg_pipeline_version"][0]
        assert pipe_radio.value == "v1"

        # Switch to v2 and verify v2 controls render and save to .env
        pipe_radio.set_value("v2").run()
        assert not at.exception

        prof_sb = [s for s in at.selectbox if s.key == "ai_cfg_v2_profile"][0]
        prov_sb = [s for s in at.selectbox if s.key == "ai_cfg_v2_provider"][0]
        comm_cb = [c for c in at.checkbox if c.key == "ai_cfg_v2_commercial"][0]
        prof_sb.set_value("v2-50k")
        prov_sb.set_value("vastai")
        comm_cb.set_value(True)

        save_btn = [b for b in at.button if b.key == "btn_save_ai_settings"][0]
        save_btn.click().run()
        assert not at.exception
        assert at.session_state["custom_pipeline_version"] == "v2"
        assert settings.pipeline_version == "v2"
        assert settings.v2_profile == "v2-50k"
        assert settings.v2_provider == "vastai"
        assert settings.v2_commercial_license is True

        env_txt = (tmp_path / ".env").read_text(encoding="utf-8")
        assert "PIPELINE_VERSION=v2" in env_txt
        assert "V2_PROFILE=v2-50k" in env_txt
        assert "V2_PROVIDER=vastai" in env_txt
        assert "V2_COMMERCIAL_LICENSE=true" in env_txt
    finally:
        for k, v in saved_settings.__dict__.items():
            setattr(settings, k, v)


# ---------------------------------------------------------------------------
# 2. VLLMPhaseLifecycleManager & DualVLLMLoadBalancer
# ---------------------------------------------------------------------------


def test_vllm_lifecycle_command_generation_and_context():
    mgr = VLLMPhaseLifecycleManager(hf_home="/workspace/hf_cache")
    p100 = get_v2_profile("v2-100k")

    # local_cv -> []
    assert mgr.build_serve_commands(p100.get_stage("stage1a_layout")) == []

    # dp2 -> 2 commands with CUDA_VISIBLE_DEVICES 0 and 1 on ports 8000 and 8001
    dp_cmds = mgr.build_serve_commands(p100.get_stage("stage2b_ocr"))
    assert len(dp_cmds) == 2
    cmd0, env0 = dp_cmds[0]
    cmd1, env1 = dp_cmds[1]
    assert env0["CUDA_VISIBLE_DEVICES"] == "0"
    assert env1["CUDA_VISIBLE_DEVICES"] == "1"
    assert env0["HF_HOME"] == "/workspace/hf_cache"
    assert "8000" in cmd0 and "8001" in cmd1
    assert "--tensor-parallel-size" not in cmd0

    # v2-100k 그룹핑은 이제 Qwen4 DP=2이므로, TP=2는 v2-flash-next에서 검증한다.
    assert mgr.build_serve_commands(p100.get_stage("stage1b_grouping"))[0][1]["CUDA_VISIBLE_DEVICES"] == "0"
    pfn = get_v2_profile("v2-flash-next")
    tp_cmds = mgr.build_serve_commands(pfn.get_stage("stage1b_grouping"))
    assert len(tp_cmds) == 1
    tcmd, tenv = tp_cmds[0]
    assert tenv["CUDA_VISIBLE_DEVICES"] == "0,1"
    assert "--tensor-parallel-size" in tcmd
    assert tcmd[tcmd.index("--tensor-parallel-size") + 1] == "2"
    assert "--limit-mm-per-prompt" in tcmd

    # single (v2-24g) -> 1 command with CUDA_VISIBLE_DEVICES=0, port 8000, no --tensor-parallel-size
    p24 = get_v2_profile("v2-24g")
    single_cmds = mgr.build_serve_commands(p24.get_stage("stage1b_grouping"))
    assert len(single_cmds) == 1
    scmd, senv = single_cmds[0]
    assert senv["CUDA_VISIBLE_DEVICES"] == "0"
    assert "8000" in scmd
    assert "--tensor-parallel-size" not in scmd
    assert "--limit-mm-per-prompt" in scmd

    # fp8 quantization flag added only when repo_id does not contain 'fp8'
    from gp_newspaper_ocr.v2.config_v2 import StageModelSpec
    from gp_newspaper_ocr.v2.vllm_controller import _endpoint_root, _normalize_v1_endpoint

    assert _normalize_v1_endpoint("127.0.0.1:8000") == "http://127.0.0.1:8000/v1"
    assert _normalize_v1_endpoint("localhost:8000") == "http://localhost:8000/v1"
    assert _endpoint_root("http://127.0.0.1:8000/v1/") == "http://127.0.0.1:8000"
    bind_mgr = VLLMPhaseLifecycleManager(host="0.0.0.0")
    assert bind_mgr._resolve_target_endpoints(p24.get_stage("stage1b_grouping")) == ["http://127.0.0.1:8000/v1"]
    dedup_flag_spec = StageModelSpec(
        stage_id="stage2b_ocr",
        role="r",
        repo_id="org/custom-bf16-base",
        parallel_mode="single",
        dtype="fp8",
        max_model_len=1024,
        extra_vllm_args=["--trust-remote-code", '--limit-mm-per-prompt={"image": 2}'],
    )
    assert dedup_flag_spec.safe_max_tokens(8192) == 512
    assert StageModelSpec(stage_id="s", role="r", repo_id="m", parallel_mode="single", dtype="bfloat16", max_model_len=256, extra_vllm_args=None).extra_vllm_args == []  # type: ignore[arg-type]
    assert StageModelSpec(stage_id="s", role="r", repo_id="m", parallel_mode="single", dtype="bfloat16", max_model_len=256).safe_max_tokens(8192) == 128
    dedup_cmd = mgr.build_serve_commands(dedup_flag_spec)[0][0]
    assert dedup_cmd.count("--trust-remote-code") == 1
    assert sum(1 for a in dedup_cmd if a.startswith("--limit-mm-per-prompt")) == 1
    fp8_explicit_spec = StageModelSpec(
        stage_id="stage2b_ocr",
        role="r",
        repo_id="org/custom-bf16-base",
        parallel_mode="single",
        dtype="fp8",
    )
    fp8_cmds = mgr.build_serve_commands(fp8_explicit_spec)
    assert "--quantization" in fp8_cmds[0][0]
    assert "fp8" in fp8_cmds[0][0]
    assert "--quantization" not in mgr.build_serve_commands(p50 := get_v2_profile("v2-50k").get_stage("stage2b_ocr"))[0][0]
    _ = p50

    # Health polling + process spawn/cleanup simulation
    class _FakeProc:
        def __init__(self, exit_code: int | None = None):
            self.pid = 4242
            self.terminated = False
            self._forced_rc = exit_code

        def poll(self):
            if self._forced_rc is not None:
                return self._forced_rc
            return 0 if self.terminated else None

        def terminate(self):
            self.terminated = True

        def wait(self, timeout=None):
            self.terminated = True

        def kill(self):
            self.terminated = True

    fake_procs: List[_FakeProc] = []

    def _fake_popen(*args, **kwargs):
        p = _FakeProc()
        fake_procs.append(p)
        return p

    async def _run_sim():
        async def _fake_wait(self, endpoints, spec):
            return None

        sim_mgr = VLLMPhaseLifecycleManager(endpoints=["http://127.0.0.1:8000/v1", "http://127.0.0.1:8001/v1"])
        import subprocess as sp

        orig_popen = sp.Popen
        sp.Popen = _fake_popen  # type: ignore[assignment]
        sim_mgr._wait_for_endpoints_ready = _fake_wait.__get__(sim_mgr, VLLMPhaseLifecycleManager)  # type: ignore[method-assign]
        try:
            async with sim_mgr.phase_context(p100.get_stage("stage1b_grouping")) as eps:
                assert eps == ["http://127.0.0.1:8000/v1"]
                assert len(fake_procs) == 1
                assert fake_procs[0].terminated is False
            assert fake_procs[0].terminated is True
            assert sim_mgr._log_handles == []

            # Matching consecutive stage reuses the active worker without respawn
            eps_a = await sim_mgr.start_phase_servers(p24.get_stage("stage1b_grouping"))
            proc_before = sim_mgr._processes[0]
            log_handles_before = list(sim_mgr._log_handles)
            eps_b = await sim_mgr.start_phase_servers(p24.get_stage("stage2b_ocr"))
            assert eps_a == ["http://127.0.0.1:8000/v1"]
            assert eps_b == ["http://127.0.0.1:8000/v1"]
            assert len(sim_mgr._processes) == 1
            assert sim_mgr._processes[0] is proc_before
            assert proc_before.terminated is False

            # Switching to a different model spec stops the old worker and spawns a new one
            eps_c = await sim_mgr.start_phase_servers(p100.get_stage("stage1b_grouping"))
            assert proc_before.terminated is True
            assert all(fh.closed for fh in log_handles_before)
            assert eps_c == ["http://127.0.0.1:8000/v1"]
            assert sim_mgr._processes[0] is not proc_before

            await sim_mgr.stop_current_phase()
            assert sim_mgr._processes == []
            assert sim_mgr._log_handles == []

            # Premature worker exit during readiness polling raises RuntimeError and closes log handles
            def _fail_popen(*args, **kwargs):
                return _FakeProc(exit_code=1)

            sp.Popen = _fail_popen  # type: ignore[assignment]
            fail_mgr = VLLMPhaseLifecycleManager(startup_timeout_sec=2.0, poll_interval_sec=0.05)
            with pytest.raises(RuntimeError, match="exited prematurely"):
                await fail_mgr.start_phase_servers(p24.get_stage("stage1b_grouping"))
            assert fail_mgr._processes == []
            assert fail_mgr._log_handles == []
        finally:
            sp.Popen = orig_popen

    asyncio.run(_run_sim())


def test_dual_vllm_load_balancer_failover_guided_fallback_and_think_strip():
    seen_urls: List[str] = []
    seen_payloads: List[Dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        seen_urls.append(url)
        if url.endswith("/health"):
            return httpx.Response(200, json={"status": "ok"})
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)

        # Endpoint 8000 fails with 503 on first request -> failover to 8001
        if "127.0.0.1:8000" in url and len(seen_payloads) == 1:
            return httpx.Response(503, json={"error": "overloaded"})
        # First call on 8001 rejects guided_json with 400 -> client downgrades to json_schema -> json_object
        if "guided_json" in body:
            return httpx.Response(400, text="guided_json is unsupported on this backend")
        if (body.get("response_format") or {}).get("type") == "json_schema":
            return httpx.Response(400, text="json_schema unsupported")

        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": "<think>내부 추론 생략</think>\n```json\n{\"answer\": \"정상\", \"score\": 0.99}\n```"
                        }
                    }
                ],
                "usage": {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150},
            },
        )

    async def _run():
        transport = httpx.MockTransport(handler)
        pool = DualVLLMLoadBalancer(
            endpoints=["http://127.0.0.1:8000/v1", "http://127.0.0.1:8001/v1"],
            max_retries=4,
            transport=transport,
        )
        try:
            health = await pool.check_health()
            assert health == {"http://127.0.0.1:8000/v1": True, "http://127.0.0.1:8001/v1": True}

            img = Image.new("RGB", (32, 32), (255, 255, 255))
            txt, usage = await pool.infer_multimodal_json(
                model="Qwen/Qwen3.8-27B",
                images=[img],
                system_prompt="sys",
                user_prompt="usr",
                response_schema=_MiniSchema,
            )
            parsed = _MiniSchema.model_validate_json(txt)
            assert parsed.answer == "정상"
            assert parsed.score == 0.99
            assert usage["total_tokens"] == 150
            assert "guided_json" in seen_payloads[0]
            assert any((p.get("response_format") or {}).get("type") == "json_object" for p in seen_payloads)
            assert any("127.0.0.1:8001" in u for u in seen_urls)
        finally:
            await pool.aclose()

    asyncio.run(_run())


def test_dual_vllm_least_inflight_and_mock_mode():
    async def _run():
        active_8000 = 0
        hits = {"8000": 0, "8001": 0}

        async def async_handler(request: httpx.Request) -> httpx.Response:
            nonlocal active_8000
            if "127.0.0.1:8000" in str(request.url):
                hits["8000"] += 1
                active_8000 += 1
                await asyncio.sleep(0.05)
                active_8000 -= 1
            else:
                hits["8001"] += 1
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": '{"answer": "ok", "score": 1.0}'}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                },
            )

        pool = DualVLLMLoadBalancer(
            endpoints=["http://127.0.0.1:8000/v1", "http://127.0.0.1:8001/v1"],
            transport=httpx.MockTransport(async_handler),
        )
        try:
            # Fire 2 concurrent requests: first occupies 8000, second must pick 8001 (least in-flight)
            await asyncio.gather(
                pool.chat_completion_json("m", [{"role": "user", "content": "1"}], _MiniSchema),
                pool.chat_completion_json("m", [{"role": "user", "content": "2"}], _MiniSchema),
            )
            assert hits["8000"] == 1 and hits["8001"] == 1
            assert pool.in_flight_counts == {"http://127.0.0.1:8000/v1": 0, "http://127.0.0.1:8001/v1": 0}
        finally:
            await pool.aclose()

        # Mock mode check
        mock_pool = DualVLLMLoadBalancer(mock_mode=True)
        raw, usage = await mock_pool.infer_multimodal_json(
            model="mock",
            images=[Image.new("RGB", (20, 20), (255, 255, 255))],
            system_prompt="",
            user_prompt="blk_001 테스트",
            response_schema=V2VisualRefinementResult,
        )
        ref = V2VisualRefinementResult.model_validate_json(raw)
        assert ref.items[0].block_id == "blk_001"
        assert usage["total_tokens"] > 0

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 3. Stage 1-A & Stage 1-B (Rule lines, Snap, NMS, Inverted Banner, SoM, Crops)
# ---------------------------------------------------------------------------


def test_stage1_rule_lines_snap_nms_and_inverted_banner(monkeypatch, tmp_path: Path):
    import gp_newspaper_ocr.v2.stage1_layout as s1

    img = _make_synthetic_newspaper_image()

    # Test pure NumPy fallback explicitly (cv2=None)
    monkeypatch.setattr(s1, "cv2", None)
    rules_np = detect_newspaper_rule_lines(img)
    assert len(rules_np.horizontal_lines) >= 3
    assert len(rules_np.vertical_lines) >= 1
    assert len(rules_np.enclosed_boxes) >= 1

    # Snap boxes to detected rule lines without collapsing boxes
    b_near_rule = DetectedLayoutBlock(
        block_id="blk_1",
        label="text",
        score=0.9,
        box=Box(ymin=106.0, xmin=492.0, ymax=460.0, xmax=930.0),
    )
    b_tiny = DetectedLayoutBlock(
        block_id="blk_tiny",
        label="text",
        score=0.8,
        box=Box(ymin=98.0, xmin=100.0, ymax=104.0, xmax=300.0),
    )
    snapped = snap_boxes_to_rule_lines([b_near_rule, b_tiny], rules_np, snap_tol=14.0)
    assert abs(snapped[0].box.ymin - 100.0) <= 5.0
    assert abs(snapped[0].box.xmin - 500.0) <= 8.0
    # Tiny box near a single line must stay >= 5 units tall
    assert (snapped[1].box.ymax - snapped[1].box.ymin) >= 5.0

    # Class-aware NMS removes overlapping same-class duplicates while keeping distinct classes
    dup_a = DetectedLayoutBlock(block_id="a", label="text", score=0.95, box=Box(ymin=100, xmin=100, ymax=300, xmax=300))
    dup_b = DetectedLayoutBlock(block_id="b", label="text", score=0.70, box=Box(ymin=105, xmin=105, ymax=295, xmax=295))
    diff_c = DetectedLayoutBlock(block_id="c", label="doc_title", score=0.88, box=Box(ymin=105, xmin=105, ymax=295, xmax=295))
    nms_res = apply_class_aware_nms([dup_a, dup_b, diff_c], iou_thresh=0.45)
    assert [b.block_id for b in nms_res] == ["a", "c"] or {b.block_id for b in nms_res} == {"a", "c"}

    # Inverted banner heuristic: dark banner -> True, clean white text box -> False
    banner_box = Box(ymin=120.8, xmin=66.7, ymax=170.8, xmax=466.7)
    assert is_suspected_inverted_banner(img, banner_box) is True

    white_canvas = Image.new("RGB", (600, 200), (250, 250, 250))
    ImageDraw.Draw(white_canvas).rectangle([50, 60, 520, 85], fill=(30, 30, 30))
    assert is_suspected_inverted_banner(white_canvas, Box(ymin=200, xmin=50, ymax=500, xmax=900)) is False

    # Visual refinement with VLM (banner -> doc_title, photo tightened)
    async def _run_refine_and_som():
        def vlm_handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            schema_name = ((body.get("response_format") or {}).get("json_schema") or {}).get("name", "")
            if schema_name == "V2VisualRefinementResult":
                payload = {
                    "items": [
                        {
                            "block_id": "blk_001",
                            "is_text_banner": True,
                            "asset_type": "other",
                            "tight_box_2d": None,
                            "caption_text": None,
                            "description_ko": "흑백 반전 제목 배너",
                        },
                        {
                            "block_id": "blk_002",
                            "is_text_banner": False,
                            "asset_type": "photo",
                            "tight_box_2d": [100, 100, 800, 900],
                            "caption_text": "▲ 캠퍼스 전경",
                            "description_ko": "캠퍼스 전경 사진",
                        },
                    ]
                }
            else:
                payload = V2Stage1BGroupingSchema(
                    issue_date="1979-05-28",
                    page_num=1,
                    articles=[
                        {
                            "id": "art_01",
                            "headline": "개교 기념 식전",
                            "text_direction": "horizontal",
                            "mark_ids": ["T01", "B01"],
                            "attached_visual_mark_ids": ["V01"],
                        }
                    ],
                    standalone_contents=[
                        {
                            "id": "ad_01",
                            "content_type": "advertisement",
                            "title": "신간 안내",
                            "mark_ids": ["A01"],
                        }
                    ],
                    visual_links=[
                        {
                            "mark_id": "V01",
                            "asset_type": "photo",
                            "caption_mark_ids": [],
                            "caption": "▲ 캠퍼스 전경",
                        }
                    ],
                ).model_dump()
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": json.dumps(payload, ensure_ascii=False)}}],
                    "usage": {"prompt_tokens": 50, "output_tokens": 20, "total_tokens": 70},
                },
            )

        pool = DualVLLMLoadBalancer(
            endpoints=["http://127.0.0.1:8000/v1"],
            transport=httpx.MockTransport(vlm_handler),
        )
        try:
            s1a_init = V2Stage1AResult(
                blocks=[
                    DetectedLayoutBlock(block_id="blk_001", label="image", score=0.8, box=banner_box, suspected_banner=True, reading_order=1),
                    DetectedLayoutBlock(block_id="blk_002", label="image", score=0.9, box=Box(ymin=125, xmin=533, ymax=383, xmax=933), reading_order=2),
                    DetectedLayoutBlock(block_id="blk_003", label="text", score=0.92, box=Box(ymin=191, xmin=72, ymax=433, xmax=466), reading_order=3),
                    DetectedLayoutBlock(block_id="blk_004", label="aside_text", score=0.85, box=Box(ymin=775, xmin=89, ymax=950, xmax=911), reading_order=4),
                ],
                rule_lines=rules_np,
                image_size=img.size,
            )
            refined, _ = await refine_visual_assets_with_vlm(img, s1a_init, pool)
            b_map = {b.block_id: b for b in refined.blocks}
            assert b_map["blk_001"].label == "doc_title"
            assert b_map["blk_002"].label == "image"
            assert b_map["blk_002"].caption_hint == "▲ 캠퍼스 전경"

            som_img, marks = render_som_overlay(img, refined)
            assert som_img.mode == "RGB"
            prefixes = [m.mark_id[0] for m in marks]
            assert "T" in prefixes and "V" in prefixes and "B" in prefixes and "A" in prefixes

            # VLM grouping
            layout_vlm, _ = await group_articles_and_reading_order(som_img, marks, refined, client_pool=pool)
            assert len(layout_vlm.articles) == 1
            assert layout_vlm.articles[0].attached_image_ids == ["img_01"]
            assert len(layout_vlm.standalone_contents) == 1

            # Geometric fallback grouping
            layout_fb, _ = await group_articles_and_reading_order(som_img, marks, refined, client_pool=None)
            assert len(layout_fb.articles) >= 1

            # Crop manifest saving
            st_dir = tmp_path / "staging_p1"
            manifest = save_stage1_crops(img, img, layout_vlm, st_dir)
            assert (st_dir / "stage1b_layout.json").is_file()
            assert (st_dir / "crops_manifest.json").is_file()
            assert len(manifest["article_crops"]) == 1
            assert len(manifest["article_crops"][0]["crop_paths"]) >= 1
            assert (st_dir / manifest["article_crops"][0]["crop_paths"][0]).is_file()
        finally:
            await pool.aclose()

    asyncio.run(_run_refine_and_som())


def test_stage1_real_1979_scan_integration(tmp_path: Path):
    base_dir = Path("data/input/PDF/1~400호 PDF/001~100호/1979.05.28(1호)")
    scans = [base_dir / name for name in ("1면.jpg", "2면.jpg", "3면.jpg") if (base_dir / name).is_file()]
    if not scans:
        pytest.skip(f"Real 1979 scans not available under: {base_dir}")

    detector = PPDocLayoutV4Detector(mock_mode=False)
    for idx, real_scan in enumerate(scans, start=1):
        with Image.open(real_scan) as im:
            rgb = im.convert("RGB")
            # Run detector (falls back to NumPy rule-line segmentation when torch/transformers absent in .venv)
            s1a = detector.detect(rgb)
            assert len(s1a.blocks) >= 3
            assert len(s1a.rule_lines.horizontal_lines) >= 1

            som_img, marks = render_som_overlay(rgb, s1a, max_dim=1600)
            assert len(marks) == len(s1a.blocks)
            assert max(som_img.size) <= 1600

            layout, _ = asyncio.run(group_articles_and_reading_order(som_img, marks, s1a, client_pool=None))
            assert len(layout.articles) >= 1

            out_sub = tmp_path / f"real_st1_p{idx}"
            manifest = save_stage1_crops(rgb, rgb, layout, out_sub)
            assert (out_sub / "crops_manifest.json").is_file()
            assert len(manifest["article_crops"]) >= 1


# ---------------------------------------------------------------------------
# 4. Stage 2-A, Stage 2-B, Stage 3 Guardrails, & V2SequentialBatchOrchestrator
# ---------------------------------------------------------------------------


def test_stage2_and_stage3_guardrails_and_commercial_swap(tmp_path: Path):
    assert resolve_stage3_model_id("LGAI-EXAONE/EXAONE-4.5-33B", commercial_mode=False) == "LGAI-EXAONE/EXAONE-4.5-33B"
    assert resolve_stage3_model_id("LGAI-EXAONE/EXAONE-4.5-33B", commercial_mode=True) == COMMERCIAL_VERIFIER_MODEL
    assert resolve_stage3_model_id("LGAI-EXAONE/EXAONE-4.5-33B-FP8", commercial_mode=True) == COMMERCIAL_VERIFIER_MODEL

    st_dir = tmp_path / "st_s23"
    crops_dir = st_dir / "crops"
    crops_dir.mkdir(parents=True)
    Image.new("RGB", (240, 120), (255, 255, 255)).save(crops_dir / "art_01_seg01_tile01.jpg", format="JPEG")
    Image.new("RGB", (200, 100), (255, 255, 255)).save(crops_dir / "std_ad_01_tile01.jpg", format="JPEG")
    Image.new("RGB", (180, 140), (255, 255, 255)).save(crops_dir / "cap_img_01.jpg", format="JPEG")

    layout = PageLayoutResult(
        issue_date="1979-05-28",
        page_num=1,
        issue_number="제1호",
        masthead="안동대학보",
        articles=[
            Article(
                id="art_01",
                headline="유관계관 행사",
                layout_segments=[LayoutSegment(seq=1, box=Box(ymin=100, xmin=100, ymax=400, xmax=500))],
                text_direction="horizontal",
                body_text="",
                attached_image_ids=["img_01"],
            )
        ],
        visual_assets=[
            ImageAsset(id="img_01", asset_type="photo", box=Box(ymin=100, xmin=520, ymax=350, xmax=900))
        ],
        standalone_contents=[
            StandaloneContent(id="ad_01", content_type="advertisement", title="신간", box=Box(ymin=800, xmin=100, ymax=950, xmax=900))
        ],
    )
    (st_dir / "stage1b_layout.json").write_text(layout.model_dump_json(indent=2), encoding="utf-8")
    (st_dir / "crops_manifest.json").write_text(
        json.dumps(
            {
                "article_crops": [
                    {
                        "article_id": "art_01",
                        "text_direction": "horizontal",
                        "crop_paths": ["crops/art_01_seg01_tile01.jpg"],
                        "tiles": [{"tile_index": 1, "rel_path": "crops/art_01_seg01_tile01.jpg", "path": "crops/art_01_seg01_tile01.jpg"}],
                    }
                ],
                "standalone_crops": [
                    {
                        "standalone_id": "ad_01",
                        "content_type": "advertisement",
                        "crop_paths": ["crops/std_ad_01_tile01.jpg"],
                        "tiles": [{"tile_index": 1, "rel_path": "crops/std_ad_01_tile01.jpg", "path": "crops/std_ad_01_tile01.jpg"}],
                    }
                ],
                "caption_crops": [
                    {
                        "asset_id": "img_01",
                        "crop_path": "crops/cap_img_01.jpg",
                        "crop_paths": ["crops/cap_img_01.jpg"],
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    async def _run():
        # 1) Stage 2-A + Stage 2-B in mock mode
        mock_pool = DualVLLMLoadBalancer(mock_mode=True)
        draft_manifest = await run_stage2a_draft_for_page(st_dir, mock_pool)
        assert (st_dir / "stage2a_draft.json").is_file()
        assert len(draft_manifest.items) == 3

        s2b_page, s2b_usage = await run_stage2b_precision_for_page(st_dir, mock_pool)
        assert (st_dir / "stage2b_page_result.json").is_file()
        assert s2b_usage["total_tokens"] > 0
        assert "慶北大學校" in s2b_page.articles[0].body_text

        # 2) Stage 3 guardrails tested via MockTransport:
        #    - Preserves archaic -읍니다 / 하야 / 잔듸 (rejects modernization patch)
        #    - Rejects digit change 1979 -> 1980
        #    - Rejects >25% shrinkage
        #    - Accepts mechanical glyph fix 유관계관 -> 유관기관 and resolves [판독불가] with crop visibility
        observed_models: List[str] = []

        def stage3_handler(request: httpx.Request) -> httpx.Response:
            req_json = json.loads(request.content.decode("utf-8"))
            observed_models.append(req_json["model"])
            resp_payload = {
                "page_id": "1979-05-28_p1",
                "articles_reports": [
                    {
                        "article_id": "art_01",
                        "headline_correction": None,
                        "subtitle_correction": None,
                        "corrections": [
                            {
                                "original_snippet": "유관계관",
                                "corrected_snippet": "유관기관",
                                "reason": "활자 오독 교정",
                                "severity": "ocr_glyph_error",
                            },
                            {
                                "original_snippet": "열었읍니다",
                                "corrected_snippet": "열었습니다",
                                "reason": "옛 표기 현대화",
                                "severity": "style_edit",
                            },
                            {
                                "original_snippet": "잔듸밭에서",
                                "corrected_snippet": "잔디밭에서",
                                "reason": "옛 표기 현대화",
                                "severity": "style_edit",
                            },
                            {
                                "original_snippet": "[판독불가] 기념",
                                "corrected_snippet": "개교 기념",
                                "reason": "원본 크롭 판독 복원",
                                "severity": "unreadable_restored",
                            },
                            {
                                "original_snippet": "대표들이 잔듸밭에서",
                                "corrected_snippet": "대표들이",
                                "reason": "문구 축약",
                                "severity": "ocr_glyph_error",
                            },
                        ],
                        "confidence_score": 0.96,
                        "needs_reinspection": False,
                    }
                ],
                "captions": None,
            }
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": json.dumps(resp_payload, ensure_ascii=False)}}],
                    "usage": {"prompt_tokens": 100, "output_tokens": 50, "total_tokens": 150},
                },
            )

        guard_page = s2b_page.model_copy(
            update={
                "articles": [
                    s2b_page.articles[0].model_copy(
                        update={
                            "body_text": "1979년 유관계관 대표들이 잔듸밭에서 [판독불가] 기념 식전을 열었읍니다."
                        }
                    )
                ]
            }
        )
        s3_pool = DualVLLMLoadBalancer(
            endpoints=["http://127.0.0.1:8000/v1"],
            transport=httpx.MockTransport(stage3_handler),
        )
        try:
            verified_page, summary = await run_stage3_visual_verification_for_page(
                st_dir,
                guard_page,
                s3_pool,
                model_id="LGAI-EXAONE/EXAONE-4.5-33B",
                commercial_mode=True,
            )
            assert observed_models[0] == COMMERCIAL_VERIFIER_MODEL
            body_out = verified_page.articles[0].body_text
            assert "유관기관" in body_out
            assert "개교 기념" in body_out
            # Archaic orthography and Arabic numerals must be preserved
            assert "열었읍니다" in body_out
            assert "잔듸밭에서" in body_out
            assert "1979년" in body_out
            assert summary.total_corrections == 2
        finally:
            await s3_pool.aclose()
            assert s3_pool._client is None

        # Verify digit alteration triggers hard_block
        def bad_digit_handler(request: httpx.Request) -> httpx.Response:
            resp_payload = {
                "page_id": "1979-05-28_p1",
                "articles_reports": [
                    {
                        "article_id": "art_01",
                        "corrections": [
                            {
                                "original_snippet": "1979년",
                                "corrected_snippet": "1980년",
                                "reason": "연도 변경",
                                "severity": "ocr_glyph_error",
                            }
                        ],
                        "confidence_score": 0.9,
                        "needs_reinspection": False,
                    }
                ],
            }
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": json.dumps(resp_payload, ensure_ascii=False)}}],
                    "usage": {"prompt_tokens": 50, "output_tokens": 20, "total_tokens": 70},
                },
            )

        bad_pool = DualVLLMLoadBalancer(
            endpoints=["http://127.0.0.1:8000/v1"],
            transport=httpx.MockTransport(bad_digit_handler),
        )
        try:
            v_bad, s_bad = await run_stage3_visual_verification_for_page(
                st_dir, guard_page, bad_pool, model_id="LGAI-EXAONE/EXAONE-4.5-33B"
            )
            assert "1979년" in v_bad.articles[0].body_text
            assert s_bad.articles_reports[0].hard_block is True
            assert s_bad.articles_reports[0].needs_reinspection is True
        finally:
            await bad_pool.aclose()

    asyncio.run(_run())


def test_v2_sequential_orchestrator_end_to_end_mock_and_cli(tmp_path: Path, monkeypatch, capsys):
    in_dir = tmp_path / "input" / "1979.05.28(1호)"
    out_dir = tmp_path / "output_dataset"
    staging_dir = out_dir / ".v2_staging"
    in_dir.mkdir(parents=True)
    out_dir.mkdir(parents=True)

    img_path = in_dir / "1면.jpg"
    _make_synthetic_newspaper_image(800, 1000).save(img_path, format="JPEG")
    db_path = out_dir / "run_state.sqlite"
    db = CheckpointDatabase(db_path)
    db.register_files([img_path])

    # Run end-to-end --phase all via V2SequentialBatchOrchestrator
    orch = V2SequentialBatchOrchestrator(
        db=db,
        profile_name="v2-100k",
        provider_name="local",
        commercial_license=True,
        auto_stop=False,
        staging_root=staging_dir,
        output_dir=out_dir,
        mock_mode=True,
        real_stage1a=True,
    )
    assert orch.profile.get_stage("stage3_verify").repo_id == COMMERCIAL_VERIFIER_MODEL

    result = asyncio.run(orch.run_v2_batch(phase="all", limit=1))
    assert result["commercial_license"] is True
    for ph in ("1a", "1b", "2a", "2b", "3"):
        assert result["phases"][ph]["succeeded"] == 1
        assert result["phases"][ph]["failed"] == 0

    phase_stats = db.get_v2_phase_stats()
    assert phase_stats["completed"] == 1
    task = db.get_all_tasks(limit=10)[0]
    assert task.v2_phase == "completed"
    assert task.status in {"completed", "needs_review"}
    assert task.output_dir is not None
    page_out = Path(task.output_dir)
    assert (page_out / "page_meta.json").is_file()
    meta = json.loads((page_out / "page_meta.json").read_text(encoding="utf-8"))
    assert meta["issue_date"] == "1979-05-28"
    assert meta["page_num"] == 1
    assert len(meta["articles"]) >= 1

    # Also test CLI `run-v2 --mock` end-to-end on a fresh second page (distinct image bytes/hash)
    img_path2 = in_dir / "2면.jpg"
    _make_synthetic_newspaper_image(840, 1020).save(img_path2, format="JPEG")
    assert db.register_files([img_path2]) == 1

    monkeypatch.setattr(settings, "dataset_input_dir", tmp_path / "input")
    monkeypatch.setattr(settings, "dataset_output_dir", out_dir)
    monkeypatch.setattr(settings, "checkpoint_db_path", db_path)
    monkeypatch.setattr(settings, "v2_staging_dir", staging_dir)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "newspaper-ocr",
            "run-v2",
            "--profile",
            "v2-50k",
            "--phase",
            "all",
            "--provider",
            "local",
            "--mock",
            "--limit",
            "1",
        ],
    )
    cli.main()
    cli_out = capsys.readouterr().out
    assert "[v2 배치 완료]" in cli_out
    assert db.get_v2_phase_stats()["completed"] == 2

    # Step-by-step single-phase execution (1a -> 1b -> 2a -> 2b -> 3)
    img_path3 = in_dir / "3면.jpg"
    _make_synthetic_newspaper_image(860, 1040).save(img_path3, format="JPEG")
    assert db.register_files([img_path3]) == 1

    step_orch = V2SequentialBatchOrchestrator(
        db=db,
        profile_name="v2-50k",
        provider_name="local",
        auto_stop=False,
        staging_root=staging_dir,
        output_dir=out_dir,
        mock_mode=True,
    )
    expected_progression = [
        ("1a", "stage1a_done"),
        ("1b", "stage1b_done"),
        ("2a", "stage2a_done"),
        ("2b", "stage2b_done"),
        ("3", "completed"),
    ]
    for ph, expected_marker in expected_progression:
        res_step = asyncio.run(step_orch.run_v2_batch(phase=ph))
        assert res_step["phases"][ph]["succeeded"] == 1
        t3 = [t for t in db.get_all_tasks(limit=10) if t.file_path.endswith("3면.jpg")][0]
        assert t3.v2_phase == expected_marker
    assert db.get_v2_phase_stats()["completed"] == 3


def test_dual_vllm_unclosed_think_reasoning_json_fallback_and_schema_cache():
    from gp_newspaper_ocr.v2.client_pool import _extract_chat_text_and_usage, _strip_think_blocks

    # 1. Unclosed <think> stripping
    assert _strip_think_blocks("<think>unclosed reasoning...") == ""
    assert _strip_think_blocks('<think>reasoning\n{"ok": true}') == '{"ok": true}'

    # 2. Salvage valid JSON from reasoning_content when content is empty
    extracted, usage = _extract_chat_text_and_usage(
        {
            "choices": [
                {
                    "message": {
                        "content": "",
                        "reasoning_content": 'preliminary thought {"draft_text": "慶北"} trailing',
                    }
                }
            ],
            "usage": {"prompt_tokens": 11, "completion_tokens": 7},
        },
        expect_json=True,
    )
    assert extracted == '{"draft_text": "慶北"}'
    assert usage["total_tokens"] == 18

    # 3. Schema downgrade cache avoids repeated 400 probes on subsequent calls
    class _MiniResp(BaseModel):
        draft_text: str

    seen_bodies: List[Dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_bodies.append(body)
        if "guided_json" in body or (body.get("response_format") or {}).get("type") == "json_schema":
            return httpx.Response(400, text="guided_json and json_schema unsupported")
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"draft_text": "성공"}'}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 4},
            },
        )

    async def _run():
        pool = DualVLLMLoadBalancer(
            endpoints=["http://127.0.0.1:8000/v1"],
            transport=httpx.MockTransport(handler),
        )
        try:
            t1, _ = await pool.chat_completion_json(
                model="Qwen/Qwen3.5-9B",
                messages=[{"role": "user", "content": "hi"}],
                response_schema=_MiniResp,
            )
            assert json.loads(t1)["draft_text"] == "성공"
            assert len(seen_bodies) == 3  # guided_both -> json_schema -> json_object
            assert pool._cached_schema_modes[("Qwen/Qwen3.5-9B", "default")] == "json_object"

            # Second call goes directly to cached json_object (only 1 request)
            t2, _ = await pool.chat_completion_json(
                model="Qwen/Qwen3.5-9B",
                messages=[{"role": "user", "content": "hi again"}],
                response_schema=_MiniResp,
            )
            assert json.loads(t2)["draft_text"] == "성공"
            assert len(seen_bodies) == 4
            assert (seen_bodies[-1].get("response_format") or {}).get("type") == "json_object"
        finally:
            await pool.aclose()

    asyncio.run(_run())


def test_stage2a_native_ocr_mode_and_cross_os_crop_path(tmp_path: Path):
    from gp_newspaper_ocr.v2.stage2_ocr import resolve_crop_image_path, run_stage2a_draft_for_page

    st_dir = tmp_path / "staging" / "page_01"
    crops_dir = st_dir / "crops"
    crops_dir.mkdir(parents=True)
    img_path = crops_dir / "art_01_t00.jpg"
    _make_synthetic_newspaper_image(200, 120).save(img_path, format="JPEG")

    # Cross-OS Windows/POSIX relative and legacy-rooted crop paths resolve locally
    assert resolve_crop_image_path(r"crops\art_01_t00.jpg", st_dir) == img_path
    assert resolve_crop_image_path(r"C:\old_win\.v2_staging\page_01\crops\art_01_t00.jpg", st_dir) == img_path

    manifest_data = {
        "article_crops": {
            "art_01": [{"rel_path": r"crops\art_01_t00.jpg", "tile_index": 0}],
        },
        "standalone_crops": {},
        "caption_crops": {},
    }
    (st_dir / "crops_manifest.json").write_text(json.dumps(manifest_data), encoding="utf-8")

    observed_calls: List[Dict[str, Any]] = []

    class _FakePool:
        mock_mode = False

        async def infer_multimodal_json(
            self,
            *,
            model: str,
            images: List[Any],
            system_prompt: str,
            user_prompt: str,
            response_schema: Any,
            temperature: float,
            max_tokens: int,
        ):
            observed_calls.append(
                {
                    "model": model,
                    "system_prompt": system_prompt,
                    "user_prompt": user_prompt,
                    "response_schema": response_schema,
                }
            )
            return "慶北大學校 본문 초안", {"prompt_tokens": 20, "output_tokens": 10, "total_tokens": 30}

    res = asyncio.run(
        run_stage2a_draft_for_page(
            st_dir,
            _FakePool(),  # type: ignore[arg-type]
            model_id="PaddlePaddle/PaddleOCR-VL-1.8",
            guided_json=False,
        )
    )
    assert len(observed_calls) == 1
    assert observed_calls[0]["user_prompt"] == "OCR:"
    assert observed_calls[0]["system_prompt"] == ""
    assert observed_calls[0]["response_schema"] is None
    assert res.get_draft_text("article", "art_01") == "慶北大學校 본문 초안"


def test_orchestrator_reset_stop_and_stage3_usage_accumulation(tmp_path: Path):
    from gp_newspaper_ocr.v2.stage3_verifier import run_stage3_visual_verification_for_page

    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    staging_dir = out_dir / ".v2_staging"
    in_dir.mkdir(parents=True)
    out_dir.mkdir(parents=True)
    img_p = in_dir / "1면.jpg"
    _make_synthetic_newspaper_image(700, 900).save(img_p, format="JPEG")

    db = CheckpointDatabase(out_dir / "run_state.sqlite")
    db.register_files([img_p])

    orch = V2SequentialBatchOrchestrator(
        db=db,
        profile_name="v2-24g",
        provider_name="local",
        auto_stop=False,
        staging_root=staging_dir,
        output_dir=out_dir,
        mock_mode=True,
    )
    orch.stop()
    res_stopped = asyncio.run(orch.run_v2_batch(phase="1a"))
    assert res_stopped["stopped"] is True
    assert db.get_v2_phase_stats()["pending"] == 1

    # Explicit reset_stop clears stop flag cleanly for next batch run
    orch.reset_stop()
    res_ok = asyncio.run(orch.run_v2_batch(phase="1a"))
    assert res_ok["stopped"] is False
    assert res_ok["phases"]["1a"]["succeeded"] == 1

    # Stage 3 accumulates usage across prior Qwen3.5-9B stage + article + caption calls
    s3_st_dir = tmp_path / "s3_stage"
    s3_st_dir.mkdir(parents=True)
    crop_p = s3_st_dir / "cap_01.jpg"
    _make_synthetic_newspaper_image(120, 80).save(crop_p, format="JPEG")
    (s3_st_dir / "crops_manifest.json").write_text(
        json.dumps({"article_crops": {}, "standalone_crops": {}, "caption_crops": {"cap_01": [{"rel_path": "cap_01.jpg"}]}}),
        encoding="utf-8",
    )

    page = PageLayoutResult(
        articles=[
            Article(
                id="art_01",
                headline="제목",
                body_text="본문 1979년 테스트.",
                layout_segments=[LayoutSegment(seq=1, box=Box(ymin=100, xmin=100, ymax=300, xmax=500))],
                attached_image_ids=["cap_01"],
            )
        ],
        standalone_contents=[],
        visual_assets=[
            ImageAsset(
                id="cap_01",
                box=Box(ymin=400, xmin=100, ymax=550, xmax=500),
                caption="사진 설명 유관계관",
            )
        ],
    )
    page._usage_by_model = {
        "Qwen/Qwen3.5-9B": {"prompt_tokens": 1000, "output_tokens": 200, "total_tokens": 1200}
    }

    call_idx = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_idx
        call_idx += 1
        if call_idx == 1:
            payload = {"page_id": "p_usage", "articles_reports": [{"article_id": "art_01", "corrections": [], "confidence_score": 0.99, "needs_reinspection": False}], "captions": None}
        else:
            payload = {"page_id": "p_usage", "articles_reports": [], "captions": [{"asset_id": "cap_01", "original_caption": "사진 설명 유관계관", "corrected_caption": "사진 설명 유관기관", "reason": "오독 교정"}]}
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": json.dumps(payload, ensure_ascii=False)}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 25, "total_tokens": 75},
            },
        )

    async def _run_s3():
        pool = DualVLLMLoadBalancer(
            endpoints=["http://127.0.0.1:8000/v1"],
            transport=httpx.MockTransport(handler),
        )
        try:
            verified_page, summary = await run_stage3_visual_verification_for_page(
                s3_st_dir,
                page,
                pool,
                model_id="Qwen/Qwen3.5-9B",
                commercial_mode=True,
            )
            assert summary.total_usage["prompt_tokens"] == 100
            assert summary.total_usage["output_tokens"] == 50
            assert summary.total_usage["total_tokens"] == 150
            assert verified_page._usage_by_model["Qwen/Qwen3.5-9B"]["prompt_tokens"] == 1100
            assert verified_page._usage_by_model["Qwen/Qwen3.5-9B"]["output_tokens"] == 250
            assert verified_page._usage_by_model["Qwen/Qwen3.5-9B"]["total_tokens"] == 1350
        finally:
            await pool.aclose()

    asyncio.run(_run_s3())


def test_v2_safe_max_tokens_and_commercial_50k_profile():
    from gp_newspaper_ocr.v2.config_v2 import StageModelSpec

    p24 = get_v2_profile("v2-24g")
    assert p24.get_stage("stage1b_grouping").max_model_len == 8192
    assert p24.get_stage("stage1b_grouping").safe_max_tokens(8192) == 4096
    assert p24.get_stage("stage2b_ocr").safe_max_tokens(8192) == 4096
    assert p24.get_stage("stage3_verify").safe_max_tokens(4096) == 4096
    assert p24.get_stage("stage1b_grouping").extra_vllm_args == p24.get_stage("stage2b_ocr").extra_vllm_args

    p50_comm = get_v2_profile("v2-50k", commercial_license=True)
    s3_comm = p50_comm.get_stage("stage3_verify")
    assert s3_comm.repo_id == COMMERCIAL_VERIFIER_MODEL
    assert s3_comm.max_model_len == 8192
    assert s3_comm.gpu_memory_utilization >= 0.92
    assert "--kv-cache-dtype" in s3_comm.extra_vllm_args
    assert "fp8" in s3_comm.extra_vllm_args

    mgr = VLLMPhaseLifecycleManager()
    text_spec = StageModelSpec(
        stage_id="stage3_verify",
        role="text-only",
        repo_id="org/text-only-llm",
        parallel_mode="single",
        dtype="bfloat16",
        multimodal=False,
    )
    cmds = mgr.build_serve_commands(text_spec)
    assert len(cmds) == 1
    assert "--limit-mm-per-prompt" not in cmds[0][0]
    assert mgr._spec_reuse_key(p24.get_stage("stage1b_grouping")) != mgr._spec_reuse_key(text_spec)


def test_client_pool_context_length_400_recovery_and_multimodal_fallback():
    seen_reqs: List[Dict[str, Any]] = []

    def ctx_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_reqs.append(body)
        if int(body.get("max_tokens", 0)) > 4096:
            return httpx.Response(
                400,
                text="This model's maximum context length is 8192 tokens. However, you requested 8192 tokens.",
            )
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"answer": "ctx_ok", "score": 0.95}'}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
            },
        )

    async def _run_ctx():
        pool = DualVLLMLoadBalancer(
            endpoints=["http://127.0.0.1:8000/v1"],
            transport=httpx.MockTransport(ctx_handler),
        )
        try:
            txt, _ = await pool.chat_completion_json(
                model="Qwen/Qwen3.5-9B",
                messages=[{"role": "user", "content": "test"}],
                response_schema=_MiniSchema,
                max_tokens=8192,
            )
            assert _MiniSchema.model_validate_json(txt).answer == "ctx_ok"
            # Context-length 400 halves max_tokens without stripping guided_json
            assert len(seen_reqs) == 2
            assert seen_reqs[0]["max_tokens"] == 8192
            assert seen_reqs[1]["max_tokens"] == 4096
            assert "guided_json" in seen_reqs[1]
        finally:
            await pool.aclose()

    asyncio.run(_run_ctx())

    mm_reqs: List[Dict[str, Any]] = []

    def mm_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        mm_reqs.append(body)
        user_msg = body["messages"][-1]["content"]
        has_img = isinstance(user_msg, list) and any(p.get("type") == "image_url" for p in user_msg)
        if has_img:
            return httpx.Response(400, text="Model does not support multimodal inputs.")
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"answer": "text_only_ok", "score": 0.9}'}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60},
            },
        )

    async def _run_mm():
        pool = DualVLLMLoadBalancer(
            endpoints=["http://127.0.0.1:8000/v1"],
            transport=httpx.MockTransport(mm_handler),
        )
        try:
            img = Image.new("RGB", (32, 32), (255, 255, 255))
            txt, _ = await pool.infer_multimodal_json(
                model="text-only-verifier",
                images=[img],
                system_prompt="sys",
                user_prompt="usr",
                response_schema=_MiniSchema,
            )
            assert _MiniSchema.model_validate_json(txt).answer == "text_only_ok"
            assert "text-only-verifier" in pool._text_only_models
            # Subsequent call skips image_url immediately
            txt2, _ = await pool.infer_multimodal_json(
                model="text-only-verifier",
                images=[img],
                system_prompt="sys",
                user_prompt="usr2",
                response_schema=_MiniSchema,
            )
            assert _MiniSchema.model_validate_json(txt2).answer == "text_only_ok"
            assert len(mm_reqs) == 3
        finally:
            await pool.aclose()

    asyncio.run(_run_mm())


def test_stage2a_and_stage2b_silent_failure_prevention(tmp_path: Path):
    st_dir = tmp_path / "st_fail"
    crops_dir = st_dir / "crops"
    crops_dir.mkdir(parents=True)
    Image.new("RGB", (200, 100), (255, 255, 255)).save(crops_dir / "art_01_seg01_tile01.jpg", format="JPEG")

    layout = PageLayoutResult(
        issue_date="1979-05-28",
        page_num=1,
        articles=[
            Article(
                id="art_01",
                headline="제목",
                layout_segments=[LayoutSegment(seq=1, box=Box(ymin=100, xmin=100, ymax=400, xmax=500))],
                body_text="",
            )
        ],
    )
    (st_dir / "stage1b_layout.json").write_text(layout.model_dump_json(indent=2), encoding="utf-8")
    (st_dir / "crops_manifest.json").write_text(
        json.dumps(
            {
                "article_crops": [
                    {
                        "article_id": "art_01",
                        "tiles": [{"tile_index": 1, "rel_path": "crops/art_01_seg01_tile01.jpg"}],
                    }
                ],
                "standalone_crops": [],
                "caption_crops": [],
            }
        ),
        encoding="utf-8",
    )

    def fail_500_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "vllm crashed"})

    async def _run_failures():
        fail_pool = DualVLLMLoadBalancer(
            endpoints=["http://127.0.0.1:8000/v1"],
            max_retries=0,
            transport=httpx.MockTransport(fail_500_handler),
        )
        try:
            with pytest.raises(RuntimeError, match="Stage2A"):
                await run_stage2a_draft_for_page(st_dir, fail_pool, model_id="PaddlePaddle/PaddleOCR-VL-1.8")

            with pytest.raises(RuntimeError, match="Stage2B"):
                await run_stage2b_precision_for_page(st_dir, fail_pool, model_id="Qwen/Qwen3.8-27B")
        finally:
            await fail_pool.aclose()

        # Stage 2-A native "OCR:" empty fallback retries with structured prompt
        calls: List[str] = []

        def empty_native_handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            u_text = str(body["messages"][-1]["content"][-1]["text"])
            calls.append(u_text)
            if u_text == "OCR:":
                return httpx.Response(
                    200,
                    json={"choices": [{"message": {"content": "   "}}], "usage": {"prompt_tokens": 5, "completion_tokens": 1}},
                )
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": '{"draft_text": "복구된 초안 본문"}'}}],
                    "usage": {"prompt_tokens": 15, "completion_tokens": 8},
                },
            )

        fb_pool = DualVLLMLoadBalancer(
            endpoints=["http://127.0.0.1:8000/v1"],
            transport=httpx.MockTransport(empty_native_handler),
        )
        try:
            manifest = await run_stage2a_draft_for_page(
                st_dir,
                fb_pool,
                model_id="PaddlePaddle/PaddleOCR-VL-1.8",
                guided_json=False,
            )
            assert len(calls) == 2
            assert calls[0] == "OCR:"
            assert "복구된 초안 본문" in manifest.get_draft_text("article", "art_01")
        finally:
            await fb_pool.aclose()

    asyncio.run(_run_failures())


def test_vertical_2d_subtiling_column_first_order():
    from gp_newspaper_ocr.v2.som_renderer import _subtile_crop_by_direction

    # 2200x2000 (> max_tile_w=1850 and > max_tile_h=1650) with continuous vertical columns
    # Right half tinted red-dark, left half tinted blue-dark so column order is verifiable
    img = Image.new("RGB", (2200, 2000), (245, 245, 245))
    draw = ImageDraw.Draw(img)
    for x in range(1200, 2120, 40):
        draw.rectangle([x, 40, x + 16, 1960], fill=(35, 10, 10))
    for x in range(80, 1000, 40):
        draw.rectangle([x, 40, x + 16, 1960], fill=(10, 10, 65))

    tiles = _subtile_crop_by_direction(img, text_direction="vertical")
    assert len(tiles) == 4
    # Tiles 0 & 1 must be from RIGHT half (R > B), tiles 2 & 3 from LEFT half (B > R)
    for idx in (0, 1):
        px = tiles[idx].getpixel((tiles[idx].width // 2, tiles[idx].height // 2))
        # Ensure right-column ink color dominates over left-column ink color across the tile
        import numpy as _np

        arr = _np.asarray(tiles[idx], dtype=_np.int32)
        dark = arr.mean(axis=2) < 120
        assert dark.any()
        assert float(arr[dark, 0].mean()) > float(arr[dark, 2].mean())
        _ = px
    for idx in (2, 3):
        import numpy as _np

        arr = _np.asarray(tiles[idx], dtype=_np.int32)
        dark = arr.mean(axis=2) < 120
        assert dark.any()
        assert float(arr[dark, 2].mean()) > float(arr[dark, 0].mean())


def test_v2_batch_limit_preserves_cohort_across_phases(tmp_path: Path):
    in_dir = tmp_path / "input"
    out_dir = tmp_path / "out"
    st_dir = out_dir / ".v2_staging"
    in_dir.mkdir(parents=True)
    out_dir.mkdir(parents=True)

    p1 = in_dir / "1979_p01.jpg"
    p2 = in_dir / "1979_p02.jpg"
    _make_synthetic_newspaper_image(700, 900).save(p1, format="JPEG")
    _make_synthetic_newspaper_image(720, 920).save(p2, format="JPEG")

    db = CheckpointDatabase(out_dir / "run_state.sqlite")
    db.register_files([p1, p2])
    # Pre-advance p1 to stage1a_done so p2 is the only task in phase 1a
    st1 = st_dir / "1979_p01"
    st1.mkdir(parents=True)
    db.set_v2_phase_status("1979_p01", "stage1a_done", str(st1))

    orch = V2SequentialBatchOrchestrator(
        db=db,
        profile_name="v2-24g",
        provider_name="local",
        auto_stop=False,
        staging_root=st_dir,
        output_dir=out_dir,
        mock_mode=True,
    )
    res = asyncio.run(orch.run_v2_batch(phase="all", limit=1))
    assert res["completed_pages"] == 1
    # p2 started in 1a and must finish phase 3 despite p1 already waiting in stage1a_done
    assert db.get_task("1979_p02").v2_phase == "completed"
    assert db.get_task("1979_p01").v2_phase == "stage1a_done"

    # remote_tunnel orchestrator wiring: single-GPU v2-24g resolves single port + daemon_url + external_managed=True
    from gp_newspaper_ocr.v2.providers import RunpodProvider

    tunnel_prov = RunpodProvider(pod_id="pod_tun", execution_mode="remote_tunnel", ssh_host="198.51.100.1")
    tun_orch = V2SequentialBatchOrchestrator(
        db=db,
        profile_name="v2-24g",
        provider_name="runpod",
        auto_stop=False,
        staging_root=st_dir,
        output_dir=out_dir,
        mock_mode=True,
        provider=tunnel_prov,
    )
    assert tun_orch.external_managed is True
    assert tun_orch.endpoints == ["http://127.0.0.1:18000/v1"]
    assert tun_orch.vllm_manager.daemon_url == "http://127.0.0.1:18090"

    # Phase 1A stage1a.json cache reuse skips detector.detect AND auto_stop runs in finally even on phase failure
    st_cache_dir = st_dir / "1979_p03"
    st_cache_dir.mkdir(parents=True)
    p3 = in_dir / "1979_p03.jpg"
    _make_synthetic_newspaper_image(740, 940).save(p3, format="JPEG")
    assert db.register_files([p3]) == 1
    Image.new("RGB", (740, 940), (245, 245, 245)).save(st_cache_dir / "deskewed_vlm.jpg", format="JPEG")
    (st_cache_dir / "stage1a.json").write_text(
        V2Stage1AResult(
            blocks=[DetectedLayoutBlock(block_id="blk_cached", label="text", score=0.9, box=Box(ymin=50, xmin=50, ymax=300, xmax=500))],
            image_size=(740, 940),
        ).model_dump_json(indent=2),
        encoding="utf-8",
    )
    db.set_v2_phase_status("1979_p03", "pending", str(st_cache_dir))

    auto_stop_called = {"count": 0}

    class _FailSafeProv(RunpodProvider):
        async def auto_stop_instance(self, dry_run: bool = False):
            auto_stop_called["count"] += 1
            return True, "stopped"

    cache_orch = V2SequentialBatchOrchestrator(
        db=db,
        profile_name="v2-24g",
        provider_name="runpod",
        auto_stop=True,
        staging_root=st_dir,
        output_dir=out_dir,
        mock_mode=False,
        provider=_FailSafeProv(pod_id="pod_fs"),
    )

    import gp_newspaper_ocr.v2.pipeline_runner as pr_mod

    orig_detector = pr_mod.PPDocLayoutV4Detector

    class _ForbiddenDetector:
        def __init__(self, *args, **kwargs):
            pass

        def detect(self, _img):
            raise AssertionError("detector.detect must not be called when stage1a.json cache exists")

    pr_mod.PPDocLayoutV4Detector = _ForbiddenDetector  # type: ignore[assignment]
    try:
        res_1a_cached = asyncio.run(cache_orch.run_v2_batch(phase="1a", limit=1))
        assert res_1a_cached["phases"]["1a"]["succeeded"] == 1
        assert db.get_task("1979_p03").v2_phase == "stage1a_done"
        assert auto_stop_called["count"] == 1

        # Also verify auto_stop runs in finally even if phase raises an unhandled exception
        async def _boom_phase(_tasks):
            raise RuntimeError("simulated phase crash")

        cache_orch._run_phase_1b = _boom_phase  # type: ignore[method-assign]
        with pytest.raises(RuntimeError, match="simulated phase crash"):
            asyncio.run(cache_orch.run_v2_batch(phase="1b", limit=1))
        assert auto_stop_called["count"] == 2
    finally:
        pr_mod.PPDocLayoutV4Detector = orig_detector


def test_stage1_polygon_tight_crop_and_stage3_edge_cases(tmp_path: Path):
    from gp_newspaper_ocr.models.schemas import Point
    from gp_newspaper_ocr.v2.stage3_verifier import (
        _build_stage3_article_user_prompt,
        _locate_unique_span,
    )

    # 1. Stage 1-A polygon discarded when tight_box_2d shrinks box >= 12%
    img = Image.new("RGB", (600, 800), (240, 240, 240))
    blk = DetectedLayoutBlock(
        block_id="blk_001",
        label="image",
        score=0.9,
        box=Box(ymin=100, xmin=100, ymax=500, xmax=500),
        polygon=[Point(x=100, y=100), Point(x=500, y=100), Point(x=500, y=500), Point(x=100, y=500)],
    )
    s1a = V2Stage1AResult(blocks=[blk], image_size=img.size)

    def refine_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "items": [
                                        {
                                            "block_id": "blk_001",
                                            "is_text_banner": False,
                                            "asset_type": "photo",
                                            "tight_box_2d": [50, 50, 650, 950],
                                            "caption_text": "▲ 사진",
                                            "description_ko": "행사 사진",
                                        }
                                    ]
                                },
                                ensure_ascii=False,
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 20, "completion_tokens": 10},
            },
        )

    async def _run_refine():
        pool = DualVLLMLoadBalancer(
            endpoints=["http://127.0.0.1:8000/v1"],
            transport=httpx.MockTransport(refine_handler),
        )
        try:
            refined, _ = await refine_visual_assets_with_vlm(img, s1a, pool)
            assert refined.blocks[0].polygon is None
            assert refined.blocks[0].box.ymax < 450
        finally:
            await pool.aclose()

    asyncio.run(_run_refine())

    # 2. _locate_unique_span rejects ambiguous short repeated snippets without markers
    repeated_text = "대학의 발전과 대학의 미래를 논의하였다."
    assert _locate_unique_span(repeated_text, "대학의", []) is None
    assert _locate_unique_span("가 [판독불가] 다 [판독불가] 라", "[판독불가]", []) == (2, 8)

    # 3. Stage 3 prompt instructs preserving existing Hanja(reading) annotations
    art_with_hanja = Article(
        id="art_01",
        headline="慶北大學校(경북대학교) 행사",
        body_text="慶北大學校(경북대학교) 대강당에서 개최되였다.",
    )
    prompt_txt = _build_stage3_article_user_prompt(art_with_hanja, "1979-05-28 1면")
    assert "漢字(한글)" in prompt_txt

    # 4. Stage 3 allows [판독불가] restoration even when an article has >4 crop tiles
    st_dir = tmp_path / "s3_many_tiles"
    crops_dir = st_dir / "crops"
    crops_dir.mkdir(parents=True)
    tiles = []
    for i in range(1, 6):
        tp = crops_dir / f"art_01_t{i}.jpg"
        Image.new("RGB", (100, 100), (255, 255, 255)).save(tp, format="JPEG")
        tiles.append({"tile_index": i, "rel_path": f"crops/art_01_t{i}.jpg"})
    (st_dir / "crops_manifest.json").write_text(
        json.dumps({"article_crops": {"art_01": tiles}, "standalone_crops": {}, "caption_crops": {}}),
        encoding="utf-8",
    )
    page_5t = PageLayoutResult(
        issue_date="1979-05-28",
        page_num=1,
        articles=[
            Article(
                id="art_01",
                headline="제목",
                body_text="본문에서 [판독불가] 기념 식전을 열었다.",
                layout_segments=[LayoutSegment(seq=1, box=Box(ymin=100, xmin=100, ymax=400, xmax=500))],
            )
        ],
    )

    def s3_restore_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "page_id": "1979-05-28_p1",
                                    "articles_reports": [
                                        {
                                            "article_id": "art_01",
                                            "corrections": [
                                                {
                                                    "original_snippet": "[판독불가] 기념",
                                                    "corrected_snippet": "개교 기념",
                                                    "reason": "원본 크롭 판독 복원",
                                                }
                                            ],
                                            "confidence_score": 0.96,
                                            "needs_reinspection": False,
                                        }
                                    ],
                                },
                                ensure_ascii=False,
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 30, "completion_tokens": 15},
            },
        )

    async def _run_s3_5t():
        pool = DualVLLMLoadBalancer(
            endpoints=["http://127.0.0.1:8000/v1"],
            transport=httpx.MockTransport(s3_restore_handler),
        )
        try:
            ver_p, _ = await run_stage3_visual_verification_for_page(st_dir, page_5t, pool)
            assert "개교 기념" in ver_p.articles[0].body_text
        finally:
            await pool.aclose()

    asyncio.run(_run_s3_5t())


def test_client_pool_health_models_fallback_non400_and_empty_error():
    from gp_newspaper_ocr.v2.client_pool import _extract_chat_text_and_usage

    with pytest.raises(ValueError, match="empty"):
        _extract_chat_text_and_usage(
            {
                "choices": [{"message": {"content": "<think>only thinking</think>", "reasoning_content": "no json here"}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2},
            },
            expect_json=True,
        )

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("/health"):
            if "8000" in url:
                return httpx.Response(503, text="starting")
            return httpx.Response(503, text="down")
        if url.endswith("/models"):
            if "8000" in url:
                return httpx.Response(200, json={"data": [{"id": "m"}]})
            return httpx.Response(500, text="dead")
        return httpx.Response(404, text="model not found")

    async def _run():
        async with DualVLLMLoadBalancer(
            endpoints=["http://127.0.0.1:8000/v1", "http://127.0.0.1:8001/v1"],
            max_retries=2,
            transport=httpx.MockTransport(handler),
        ) as pool:
            health = await pool.check_health()
            assert health == {
                "http://127.0.0.1:8000/v1": True,
                "http://127.0.0.1:8001/v1": False,
            }
            assert pool.endpoint_health == health

            # Non-400/non-transient HTTP errors (404) must fail immediately and restore in_flight=0
            with pytest.raises(httpx.HTTPStatusError):
                await pool.chat_completion_json(
                    model="missing-model",
                    messages=[{"role": "user", "content": "hi"}],
                    response_schema=_MiniSchema,
                )
            assert pool.in_flight_counts == {
                "http://127.0.0.1:8000/v1": 0,
                "http://127.0.0.1:8001/v1": 0,
            }
            # Must not poison schema mode cache on 404
            assert ("missing-model", "default") not in pool._cached_schema_modes
        assert pool._client is None

    asyncio.run(_run())

    # Persistent 400 on every schema mode must not poison schema mode cache; loop switching closes stale clients
    def always_400_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, text="bad input payload")

    reused_pool = DualVLLMLoadBalancer(
        endpoints=["http://127.0.0.1:8000/v1"],
        max_retries=1,
        transport=httpx.MockTransport(always_400_handler),
    )

    async def _loop_fail():
        with pytest.raises(httpx.HTTPStatusError):
            await reused_pool.chat_completion_json(
                model="m-400",
                messages=[{"role": "user", "content": "hi"}],
                response_schema=_MiniSchema,
            )
        assert ("m-400", "default") not in reused_pool._cached_schema_modes

    asyncio.run(_loop_fail())

    async def _loop_close():
        await reused_pool.aclose()
        assert reused_pool._client is None

    asyncio.run(_loop_close())


def test_stage1_highres_tiling_cross_label_nms_poly_clamp_and_som_edges(tmp_path: Path):
    from gp_newspaper_ocr.models.schemas import Point
    from gp_newspaper_ocr.v2.som_renderer import _dedup_masthead_standalones
    from gp_newspaper_ocr.v2.stage1_layout import (
        parse_json_model,
        suppress_cross_label_duplicates,
    )

    # 1. parse_json_model handles <think>, fenced JSON, and trailing commas
    parsed_v = parse_json_model(
        '<think>thought</think>\n```json\n{"items": [{"block_id": "blk_001", "is_text_banner": true,},],}\n```',
        V2VisualRefinementResult,
    )
    assert len(parsed_v.items) == 1
    assert parsed_v.items[0].is_text_banner is True

    # 2. Cross-label duplicate suppression (table swallows inner text; IoU >= 0.72 keeps higher-priority label)
    tbl = DetectedLayoutBlock(block_id="t1", label="table", score=0.90, box=Box(ymin=100, xmin=100, ymax=400, xmax=500))
    inner_txt = DetectedLayoutBlock(block_id="tx", label="text", score=0.85, box=Box(ymin=120, xmin=120, ymax=200, xmax=300))
    img_blk = DetectedLayoutBlock(block_id="im1", label="image", score=0.85, box=Box(ymin=500, xmin=100, ymax=700, xmax=400))
    txt_dup = DetectedLayoutBlock(block_id="tx2", label="text", score=0.85, box=Box(ymin=502, xmin=102, ymax=698, xmax=398))
    cross_kept = suppress_cross_label_duplicates([tbl, inner_txt, img_blk, txt_dup])
    assert {b.block_id for b in cross_kept} == {"t1", "im1"}

    # 3. High-res tiling (_detect_with_transformer) remaps upper/lower 55% tiles & closes crops
    closed_crops: List[bool] = []

    class _TrackedImage(Image.Image):
        pass

    big_img = Image.new("RGB", (2400, 3200), (245, 245, 245))
    detector = PPDocLayoutV4Detector(mock_mode=False, tiled_highres=True)
    call_sizes: List[tuple[int, int]] = []
    orig_crop = big_img.crop

    def _tracking_crop(box=None):
        sub = orig_crop(box)
        orig_close = sub.close

        def _tracked_close():
            closed_crops.append(True)
            orig_close()

        sub.close = _tracked_close  # type: ignore[method-assign]
        return sub

    big_img.crop = _tracking_crop  # type: ignore[method-assign]

    def _fake_single(sub_img: Image.Image) -> List[DetectedLayoutBlock]:
        call_sizes.append(sub_img.size)
        if len(call_sizes) == 1:
            return [
                DetectedLayoutBlock(
                    block_id="b1",
                    label="doc_title",
                    score=0.9,
                    box=Box(ymin=20, xmin=50, ymax=80, xmax=900),
                    reading_order=1,
                )
            ]
        if len(call_sizes) == 2:
            # Top 55% tile -> y=500 inside tile maps to 275 on full page
            return [
                DetectedLayoutBlock(
                    block_id="b2",
                    label="text",
                    score=0.88,
                    box=Box(ymin=500, xmin=100, ymax=600, xmax=400),
                    polygon=[Point(x=100, y=500), Point(x=400, y=500), Point(x=400, y=600)],
                    reading_order=1,
                )
            ]
        # Bottom 55% tile (0.45..1.0) -> y=500 inside tile maps to 450 + 0.5*550 = 725
        return [
            DetectedLayoutBlock(
                block_id="b3",
                label="text",
                score=0.88,
                box=Box(ymin=500, xmin=100, ymax=600, xmax=400),
                reading_order=1,
            )
        ]

    detector._run_transformer_single = _fake_single  # type: ignore[method-assign]
    tiled = detector._detect_with_transformer(big_img)
    assert len(call_sizes) == 3
    assert len(closed_crops) == 2
    assert len(tiled) == 3
    assert [b.reading_order for b in tiled] == [1, 2, 3]
    assert abs(tiled[1].box.ymin - 275.0) <= 1.0
    assert tiled[1].polygon is not None and abs(tiled[1].polygon[0].y - 275.0) <= 1.0
    assert abs(tiled[2].box.ymin - 725.0) <= 1.0

    # 4. Polygon clamping when tight_box shrinks < 12% AND fallback when VLM fails
    small_img = Image.new("RGB", (600, 800), (240, 240, 240))
    blk_clamp = DetectedLayoutBlock(
        block_id="blk_clamp",
        label="image",
        score=0.9,
        box=Box(ymin=100, xmin=100, ymax=500, xmax=500),
        polygon=[Point(x=90, y=95), Point(x=510, y=95), Point(x=510, y=505), Point(x=90, y=505)],
    )
    blk_banner = DetectedLayoutBlock(
        block_id="blk_ban",
        label="image",
        score=0.85,
        box=Box(ymin=20, xmin=50, ymax=80, xmax=450),
        suspected_banner=True,
    )

    def clamp_handler(request: httpx.Request) -> httpx.Response:
        # Tight box slightly inside original box (shrink < 12% in height & area)
        # crop_region around (100, 100, 500, 500) -> pad_x=40, pad_top=45, pad_bot=90 => (55, 60, 590, 540)
        # Original inside crop_region: y in [45/535=84..445/535=832], x in [40/480=83..440/480=917]
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "items": [
                                        {
                                            "block_id": "blk_clamp",
                                            "is_text_banner": False,
                                            "asset_type": "photo",
                                            "tight_box_2d": [105, 95, 815, 905],
                                            "description_ko": "사진",
                                        }
                                    ]
                                },
                                ensure_ascii=False,
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 10},
            },
        )

    async def _run_clamp_and_som():
        pool_ok = DualVLLMLoadBalancer(endpoints=["http://127.0.0.1:8000/v1"], transport=httpx.MockTransport(clamp_handler))
        try:
            ref_ok, _ = await refine_visual_assets_with_vlm(
                small_img, V2Stage1AResult(blocks=[blk_clamp], image_size=small_img.size), pool_ok
            )
            clamped = ref_ok.blocks[0]
            assert clamped.polygon is not None
            for pt in clamped.polygon:
                assert clamped.box.xmin <= pt.x <= clamped.box.xmax
                assert clamped.box.ymin <= pt.y <= clamped.box.ymax
        finally:
            await pool_ok.aclose()

        # VLM 500 failure falls back cleanly: suspected_banner -> doc_title
        pool_err = DualVLLMLoadBalancer(
            endpoints=["http://127.0.0.1:8000/v1"],
            max_retries=0,
            transport=httpx.MockTransport(lambda _r: httpx.Response(500, text="boom")),
        )
        try:
            ref_err, _ = await refine_visual_assets_with_vlm(
                small_img, V2Stage1AResult(blocks=[blk_banner], image_size=small_img.size), pool_err
            )
            assert ref_err.blocks[0].label == "doc_title"
            assert ref_err.blocks[0].suspected_banner is False
        finally:
            await pool_err.aclose()

        # 5. SoM VLM grouping: empty articles triggers fallback; omitted non-overlapping marks are recovered
        s1a_two = V2Stage1AResult(
            blocks=[
                DetectedLayoutBlock(block_id="blk_1", label="doc_title", score=0.9, box=Box(ymin=50, xmin=50, ymax=120, xmax=450), reading_order=1),
                DetectedLayoutBlock(block_id="blk_2", label="text", score=0.9, box=Box(ymin=130, xmin=50, ymax=420, xmax=450), reading_order=2),
                DetectedLayoutBlock(block_id="blk_3", label="text", score=0.9, box=Box(ymin=500, xmin=520, ymax=850, xmax=920), reading_order=3),
            ],
            image_size=(800, 1000),
        )
        som_img, marks = render_som_overlay(Image.new("RGB", (800, 1000), (255, 255, 255)), s1a_two)
        # VLM returns 1 article covering T01+B01, omitting B02 -> recovery must preserve B02 as art_02
        pool_partial = DualVLLMLoadBalancer(
            endpoints=["http://127.0.0.1:8000/v1"],
            transport=httpx.MockTransport(
                lambda _r: httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "message": {
                                    "content": json.dumps(
                                        {
                                            "issue_date": "1979-05-28",
                                            "page_num": 1,
                                            "articles": [
                                                {"id": "art_01", "headline": "첫 기사", "text_direction": "horizontal", "mark_ids": ["T01", "B01"]}
                                            ],
                                            "standalone_contents": [],
                                            "visual_links": [],
                                        },
                                        ensure_ascii=False,
                                    )
                                }
                            }
                        ],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 10},
                    },
                )
            ),
        )
        try:
            layout_rec, _ = await group_articles_and_reading_order(som_img, marks, s1a_two, client_pool=pool_partial)
            assert len(layout_rec.articles) == 2
        finally:
            await pool_partial.aclose()

        # VLM returning 0 articles despite T01/B01 triggers geometric fallback
        pool_empty = DualVLLMLoadBalancer(
            endpoints=["http://127.0.0.1:8000/v1"],
            transport=httpx.MockTransport(
                lambda _r: httpx.Response(
                    200,
                    json={
                        "choices": [{"message": {"content": '{"articles": [], "standalone_contents": [], "visual_links": []}'}}],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                    },
                )
            ),
        )
        try:
            layout_fb, _ = await group_articles_and_reading_order(som_img, marks, s1a_two, client_pool=pool_empty)
            assert len(layout_fb.articles) >= 1
        finally:
            await pool_empty.aclose()

    asyncio.run(_run_clamp_and_som())

    # 6. _dedup_masthead_standalones keeps only 1 masthead and demotes others to 'other'
    deduped_std = _dedup_masthead_standalones(
        [
            StandaloneContent(id="mh1", content_type="masthead", box=Box(ymin=10, xmin=100, ymax=80, xmax=900)),
            StandaloneContent(id="mh2", content_type="masthead", box=Box(ymin=10, xmin=100, ymax=30, xmax=300)),
        ]
    )
    assert [s.content_type for s in deduped_std] == ["masthead", "other"]

    # 7. save_stage1_crops picks higher-res archive_image over vlm_image and caps standalone tiles at 6
    arch_big = Image.new("RGB", (2000, 12000), (245, 245, 245))
    vlm_small = Image.new("RGB", (500, 3000), (245, 245, 245))
    tall_layout = PageLayoutResult(
        issue_date="1979-05-28",
        page_num=1,
        articles=[
            Article(id="art_01", headline="제목", layout_segments=[LayoutSegment(seq=1, box=Box(ymin=50, xmin=100, ymax=200, xmax=800))])
        ],
        standalone_contents=[
            StandaloneContent(id="ad_big", content_type="advertisement", box=Box(ymin=20, xmin=50, ymax=980, xmax=950))
        ],
    )
    st_res_dir = tmp_path / "res_pref"
    manifest = save_stage1_crops(arch_big, vlm_small, tall_layout, st_res_dir)
    assert manifest["image_size"] == [2000, 12000]
    assert len(manifest["standalone_crops"][0]["crop_paths"]) <= 6


def test_stage2b_multichunk_and_stage3_crop_visibility_and_captions(tmp_path: Path):
    from gp_newspaper_ocr.v2.stage3_verifier import (
        _apply_stage3_patch_dict,
        _is_disallowed_stage3_patch,
        _locate_unique_span,
    )

    # 1. Stage 3 has_visual_crops=False blocks [판독불가] restoration, while True permits it
    assert _is_disallowed_stage3_patch("[판독불가] 기념", "개교 기념", "원본 복원", has_visual_crops=False) is True
    assert _is_disallowed_stage3_patch("[판독불가] 기념", "개교 기념", "원본 복원", has_visual_crops=True) is False

    # 2. _apply_stage3_patch_dict rejects overlapping second patch
    art_overlap = Article(
        id="art_ov",
        headline="제목",
        body_text="안동대학 교정에서 행사가 열렸읍니다.",
    )
    ov_rep = _apply_stage3_patch_dict(
        art_overlap,
        {
            "article_id": "art_ov",
            "corrections": [
                {"original_snippet": "안동대학 교정", "corrected_snippet": "안동대학교 교정", "reason": "활자 오독 교정"},
                {"original_snippet": "대학 교정에서", "corrected_snippet": "대학 마당에서", "reason": "활자 오독 교정"},
            ],
            "confidence_score": 0.95,
            "needs_reinspection": False,
        },
        has_visual_crops=True,
    )
    assert ov_rep.verified_body_text == "안동대학교 교정에서 행사가 열렸읍니다."
    assert ov_rep.corrections_count == 1
    assert _locate_unique_span("가나다라마바사 가나다라마바사", "가나다라마바사", [(0, 7)]) is None
    assert _locate_unique_span("가나다라마바사아 가나다라마바사아", "가나다라마바사아", [(0, 8)]) == (9, 17)

    # 3. Stage 2B multi-chunk (>3 tiles) stitching + standalone [:6] cap + partial article fallback + Stage 3 caption batch
    st_dir = tmp_path / "st_multi"
    crops_dir = st_dir / "crops"
    crops_dir.mkdir(parents=True)

    art_tiles = []
    for i in range(1, 5):
        p = crops_dir / f"art_01_t{i}.jpg"
        Image.new("RGB", (160, 100), (255, 255, 255)).save(p, format="JPEG")
        art_tiles.append({"tile_index": i, "rel_path": f"crops/art_01_t{i}.jpg"})

    art2_p = crops_dir / "art_02_t1.jpg"
    Image.new("RGB", (160, 100), (255, 255, 255)).save(art2_p, format="JPEG")

    std_tiles = []
    for i in range(1, 9):
        p = crops_dir / f"std_ad_{i}.jpg"
        Image.new("RGB", (160, 100), (255, 255, 255)).save(p, format="JPEG")
        std_tiles.append({"tile_index": i, "rel_path": f"crops/std_ad_{i}.jpg"})

    cap_p = crops_dir / "cap_img_01.jpg"
    Image.new("RGB", (160, 100), (255, 255, 255)).save(cap_p, format="JPEG")

    layout = PageLayoutResult(
        issue_date="1979-05-28",
        page_num=1,
        articles=[
            Article(id="art_01", headline="장문 기사", layout_segments=[LayoutSegment(seq=1, box=Box(ymin=100, xmin=100, ymax=500, xmax=500))]),
            Article(id="art_02", headline="부분 실패 기사", layout_segments=[LayoutSegment(seq=1, box=Box(ymin=520, xmin=100, ymax=700, xmax=500))]),
        ],
        standalone_contents=[
            StandaloneContent(id="ad_01", content_type="advertisement", box=Box(ymin=750, xmin=100, ymax=950, xmax=900))
        ],
        visual_assets=[
            ImageAsset(id="img_01", asset_type="photo", box=Box(ymin=100, xmin=520, ymax=400, xmax=900), caption="▲ 1979년 캠퍼스")
        ],
    )
    (st_dir / "stage1b_layout.json").write_text(layout.model_dump_json(indent=2), encoding="utf-8")
    (st_dir / "crops_manifest.json").write_text(
        json.dumps(
            {
                "article_crops": [
                    {"article_id": "art_01", "tiles": art_tiles},
                    {"article_id": "art_02", "tiles": [{"tile_index": 1, "rel_path": "crops/art_02_t1.jpg"}]},
                ],
                "standalone_crops": [{"standalone_id": "ad_01", "tiles": std_tiles}],
                "caption_crops": [{"asset_id": "img_01", "crop_path": "crops/cap_img_01.jpg"}],
            }
        ),
        encoding="utf-8",
    )
    (st_dir / "stage2a_draft.json").write_text(
        json.dumps(
            {
                "model_id": "PaddlePaddle/PaddleOCR-VL-1.8",
                "items": [
                    {"crop_id": "article:art_01:t01", "target_type": "article", "target_id": "art_01", "tile_index": 1, "image_path": "crops/art_01_t1.jpg", "draft_text": "첫 구간 초안"},
                    {"crop_id": "article:art_01:t04", "target_type": "article", "target_id": "art_01", "tile_index": 4, "image_path": "crops/art_01_t4.jpg", "draft_text": "둘째 구간 초안"},
                    {"crop_id": "article:art_02:t01", "target_type": "article", "target_id": "art_02", "tile_index": 1, "image_path": "crops/art_02_t1.jpg", "draft_text": "art_02 2A 초안 보존 본문"},
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    seen_s2b_image_counts: List[int] = []
    seen_s2b_prompts: List[str] = []

    def s2b_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        schema_name = ((body.get("response_format") or {}).get("json_schema") or {}).get("name", "")
        u_parts = body["messages"][-1]["content"]
        img_cnt = sum(1 for p in u_parts if p.get("type") == "image_url")
        txt_part = "".join(p.get("text", "") for p in u_parts if p.get("type") == "text")
        seen_s2b_image_counts.append(img_cnt)
        seen_s2b_prompts.append(txt_part)

        if "art_02" in txt_part:
            return httpx.Response(500, text="art_02 single failure")
        if schema_name == "Stage2CropArticleResult":
            payload = {"headline": "장문 기사", "text_direction": "horizontal", "body_text": "첫번째 청크 본문입니다.", "unreadable_count": 0}
        elif schema_name == "Stage2CropChunkResult":
            payload = {"body_text": "두번째 청크 이어지는 본문입니다.", "unreadable_count": 0}
        elif schema_name == "Stage2CropStandaloneResult":
            payload = {"title": "신간 안내", "body_text": "광고 본문"}
        else:
            payload = {"visual_captions": [{"id": "img_01", "caption": "▲ 1979년 캠퍼스 유관계관 전경", "description_ko": "캠퍼스 전경"}]}
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": json.dumps(payload, ensure_ascii=False)}}], "usage": {"prompt_tokens": 20, "completion_tokens": 10}},
        )

    async def _run_s2b_and_cap_s3():
        pool = DualVLLMLoadBalancer(endpoints=["http://127.0.0.1:8000/v1"], max_retries=0, transport=httpx.MockTransport(s2b_handler))
        try:
            page_s2b, _ = await run_stage2b_precision_for_page(st_dir, pool)
            # Standalone sliced to <= 6 images
            assert all(cnt <= 6 for cnt in seen_s2b_image_counts)
            assert any("첫번째 청크 본문입니다." in a.body_text and "두번째 청크 이어지는 본문입니다." in a.body_text for a in page_s2b.articles)
            # Partial failure on art_02 falls back to Stage 2-A draft instead of failing the page
            art2_out = [a for a in page_s2b.articles if a.id == "art_02"][0]
            assert art2_out.body_text == "art_02 2A 초안 보존 본문"
            # Chunk 2 prompt received tile-matched anchor rather than chunk 1 anchor
            chunk_prompts = [p for p in seen_s2b_prompts if "구간 2/2" in p]
            assert chunk_prompts and "둘째 구간 초안" in chunk_prompts[0]
        finally:
            await pool.aclose()

        # Stage 3 caption verification applies valid fix while blocking marker-dropping / digit-changing patches
        def s3_cap_handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            txt = "".join(p.get("text", "") for p in body["messages"][-1]["content"] if p.get("type") == "text")
            if "[캡션 목록]" in txt:
                payload = {
                    "page_id": "1979-05-28_p1",
                    "articles_reports": [],
                    "captions": [
                        {
                            "asset_id": "img_01",
                            "corrections": [
                                {"original_snippet": "유관계관", "corrected_snippet": "유관기관", "reason": "활자 오독 교정"},
                                {"original_snippet": "▲ 1979년", "corrected_snippet": "1980년", "reason": "기호/숫자 변경"},
                            ],
                        }
                    ],
                }
            else:
                payload = {"page_id": "1979-05-28_p1", "articles_reports": [{"article_id": "art_01", "corrections": [], "confidence_score": 0.99, "needs_reinspection": False}], "captions": None}
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": json.dumps(payload, ensure_ascii=False)}}], "usage": {"prompt_tokens": 15, "completion_tokens": 10}},
            )

        s3_pool = DualVLLMLoadBalancer(endpoints=["http://127.0.0.1:8000/v1"], transport=httpx.MockTransport(s3_cap_handler))
        try:
            raw_body_before = page_s2b.articles[0].body_text
            ver_p, ver_sum = await run_stage3_visual_verification_for_page(st_dir, page_s2b, s3_pool)
            # Input page_result must not be mutated in-place
            assert page_s2b.articles[0].body_text == raw_body_before
            assert getattr(ver_sum, "_captions_applied", False) is True
            cap_out = ver_p.visual_assets[0].caption or ""
            assert cap_out.startswith("▲ 1979년")
            assert "유관기관" in cap_out
        finally:
            await s3_pool.aclose()

    asyncio.run(_run_s2b_and_cap_s3())


def test_vision_ocr_audit_regression_guards(tmp_path: Path):
    from gp_newspaper_ocr.v2.som_renderer import _convert_vlm_grouping_to_page_layout, SoMMark
    from gp_newspaper_ocr.v2.stage2_ocr import _normalize_tile_entries, _parse_draft_text_response
    from gp_newspaper_ocr.v2.stage3_verifier import (
        _apply_safe_caption_patches,
        _extract_article_report_dict,
        _is_disallowed_stage3_patch,
    )

    # 1. apply_class_aware_nms replaces nested smaller high-score block with >=1.5x larger containing block
    small_hi = DetectedLayoutBlock(block_id="small", label="text", score=0.95, box=Box(ymin=100, xmin=100, ymax=220, xmax=220))
    large_lo = DetectedLayoutBlock(block_id="large", label="text", score=0.80, box=Box(ymin=95, xmin=95, ymax=260, xmax=260))
    nms_replaced = apply_class_aware_nms([small_hi, large_lo], iou_thresh=0.45)
    assert [b.block_id for b in nms_replaced] == ["large"]

    # 2. _detect_with_transformer skips seam-clipped tile fragments already covered >=0.85 by full-page block
    big_img = Image.new("RGB", (2400, 3200), (245, 245, 245))
    detector = PPDocLayoutV4Detector(mock_mode=False, tiled_highres=True)
    pass_idx = 0

    def _seam_single(_sub: Image.Image) -> List[DetectedLayoutBlock]:
        nonlocal pass_idx
        pass_idx += 1
        if pass_idx == 1:
            return [
                DetectedLayoutBlock(
                    block_id="full_seam",
                    label="text",
                    score=0.92,
                    box=Box(ymin=300, xmin=100, ymax=700, xmax=400),
                    reading_order=1,
                )
            ]
        if pass_idx == 2:
            # Top tile (0..0.55) clips at ymax=995 (maps to 547.25 < full_seam.ymax - 15)
            return [
                DetectedLayoutBlock(
                    block_id="top_clipped",
                    label="text",
                    score=0.88,
                    box=Box(ymin=560, xmin=105, ymax=995, xmax=395),
                    reading_order=1,
                )
            ]
        return []

    detector._run_transformer_single = _seam_single  # type: ignore[method-assign]
    seam_merged = detector._detect_with_transformer(big_img)
    assert len(seam_merged) == 1
    assert seam_merged[0].block_id == "full_seam"

    # 3. save_stage1_crops rejects (None, None)
    with pytest.raises(ValueError):
        save_stage1_crops(None, None, PageLayoutResult(), tmp_path / "none_crops")  # type: ignore[arg-type]

    # 4. _convert_vlm_grouping_to_page_layout deduplicates repeated art_id/sc_id & visual_links mark_id
    s1a_dup = V2Stage1AResult(
        blocks=[
            DetectedLayoutBlock(block_id="b1", label="text", score=0.9, box=Box(ymin=100, xmin=100, ymax=300, xmax=400)),
            DetectedLayoutBlock(block_id="b2", label="text", score=0.9, box=Box(ymin=320, xmin=100, ymax=500, xmax=400)),
            DetectedLayoutBlock(block_id="v1", label="image", score=0.9, box=Box(ymin=100, xmin=450, ymax=400, xmax=800)),
        ],
        image_size=(800, 1000),
    )
    marks_dup = [
        SoMMark(mark_id="B01", block_id="b1", category="body", box=s1a_dup.blocks[0].box),
        SoMMark(mark_id="B02", block_id="b2", category="body", box=s1a_dup.blocks[1].box),
        SoMMark(mark_id="V01", block_id="v1", category="visual", box=s1a_dup.blocks[2].box),
    ]
    grouped_dup = V2Stage1BGroupingSchema(
        articles=[
            {"id": "art_01", "headline": "A", "mark_ids": ["B01"]},
            {"id": "art_01", "headline": "B", "mark_ids": ["B02"]},
        ],
        standalone_contents=[
            {"id": "ad_01", "content_type": "advertisement", "box_2d": [700, 100, 900, 400]},
            {"id": "ad_01", "content_type": "advertisement", "box_2d": [700, 450, 900, 800]},
        ],
        visual_links=[
            {"mark_id": "V01", "asset_type": "photo", "caption": "cap1"},
            {"mark_id": "V01", "asset_type": "photo", "caption": "cap2"},
        ],
    )
    conv_layout = _convert_vlm_grouping_to_page_layout(grouped_dup, marks_dup, s1a_dup)
    assert len({a.id for a in conv_layout.articles}) == 2
    assert len({s.id for s in conv_layout.standalone_contents}) == 2
    assert len(conv_layout.visual_assets) == 1

    # 5. Stage 2-A null JSON response -> "" and _normalize_tile_entries supports crop_paths & explicit tile_index=0
    assert _parse_draft_text_response("null") == ""
    norm_tiles = _normalize_tile_entries({"article_id": "art_01", "crop_paths": ["crops/a.jpg", "crops/b.jpg"]}, "art_01")
    assert [t["tile_index"] for t in norm_tiles] == [0, 1]
    assert [t["path"] for t in norm_tiles] == ["crops/a.jpg", "crops/b.jpg"]

    # 6. Stage 3 guardrails: block stripping Hanja(한글) readings, silent [판독불가] deletion, <0.85 caption patches, empty articles_reports
    assert _is_disallowed_stage3_patch("慶北大學校(경북대학교)에서", "慶北大學校에서", "불필요 괄호 제거", has_visual_crops=True) is True
    assert _is_disallowed_stage3_patch("[판독불가] 기념 식전", "기념 식전", "불가 마커 삭제", has_visual_crops=True) is True
    assert _extract_article_report_dict('{"articles_reports": []}', "art_01") == {"article_id": "art_01", "corrections": []}

    cap_assets = [ImageAsset(id="img_01", asset_type="photo", box=Box(ymin=100, xmin=100, ymax=300, xmax=300), caption="▲ 유관계관 행사")]
    low_conf_cap = _apply_safe_caption_patches(
        cap_assets,
        {
            "img_01": {
                "asset_id": "img_01",
                "corrections": [
                    {"original_snippet": "유관계관", "corrected_snippet": "유관기관", "confidence": 0.60, "reason": "활자 오독 교정"}
                ],
            }
        },
    )
    assert low_conf_cap[0].caption == "▲ 유관계관 행사"


# ---------------------------------------------------------------------------
# v2 진단 수정 회귀 테스트 (CC 가드 / VRAM 임계값 / 캐시 / stop 취소 / 모델 ID)
# ---------------------------------------------------------------------------


def test_vllm_cc_guard_strips_indexer_kv_dtype_forms():
    from gp_newspaper_ocr.v2.config_v2 import StageModelSpec
    from gp_newspaper_ocr.v2.vllm_controller import _vram_release_threshold_mb

    mgr = VLLMPhaseLifecycleManager(mock_mode=True)
    spec = StageModelSpec(
        stage_id="s",
        role="r",
        repo_id="Qwen/Qwen4-35B-A3B-FP8",
        parallel_mode="single",
        dtype="fp8",
        max_model_len=4096,
        extra_vllm_args=[
            "--kv-cache-dtype",
            "nvfp4",
            "--attention-config.indexer_kv_dtype",
            "fp8",
            "--max-num-seqs",
            "4",
        ],
    )
    cmd = mgr._build_single_command(spec, port=8000, compute_cap=8.0)
    assert "--kv-cache-dtype" not in cmd
    assert "nvfp4" not in cmd
    assert "--attention-config.indexer_kv_dtype" not in cmd
    assert "fp8" not in cmd
    assert "--max-num-seqs" in cmd

    import dataclasses

    eq_spec = dataclasses.replace(
        spec,
        extra_vllm_args=[
            "--attention-config.indexer_kv_dtype=fp8",
            "--max-num-seqs",
            "4",
        ],
    )
    eq_cmd = mgr._build_single_command(eq_spec, port=8000, compute_cap=8.0)
    assert not any(a.startswith("--attention-config.indexer_kv_dtype") for a in eq_cmd)
    assert "--max-num-seqs" in eq_cmd

    keep_spec = dataclasses.replace(
        spec, extra_vllm_args=["--attention-config.indexer_kv_dtype", "bf16"]
    )
    keep_cmd = mgr._build_single_command(keep_spec, port=8000, compute_cap=8.0)
    assert "--attention-config.indexer_kv_dtype" in keep_cmd
    assert "bf16" in keep_cmd

    assert _vram_release_threshold_mb(None) == 2048
    assert _vram_release_threshold_mb(0) == 2048
    assert _vram_release_threshold_mb(16384) == 2048
    assert _vram_release_threshold_mb(81920) == 4096


def test_resolve_stage3_model_id_official_exaone_only():
    assert resolve_stage3_model_id("myorg/my-exaone-finetune", commercial_mode=True) == (
        "myorg/my-exaone-finetune"
    )
    assert resolve_stage3_model_id("myorg/my-exaone-finetune", commercial_mode=False) == (
        "myorg/my-exaone-finetune"
    )
    assert resolve_stage3_model_id("SomeOrg/EXAONE-4.5-33B", commercial_mode=True) == (
        COMMERCIAL_VERIFIER_MODEL
    )
    assert resolve_stage3_model_id("lgai-exaone/custom-repo", commercial_mode=True) == (
        COMMERCIAL_VERIFIER_MODEL
    )


def test_load_and_preprocess_caches_has_embedded_images_flag(tmp_path: Path):
    class _DummyDB:
        pass

    orch = V2SequentialBatchOrchestrator(
        db=_DummyDB(),
        profile_name="v2-24g",
        provider_name="local",
        staging_root=tmp_path / "staging",
        output_dir=tmp_path / "out",
        mock_mode=True,
    )
    st_dir = tmp_path / "staging" / "t1"
    st_dir.mkdir(parents=True)
    Image.new("RGB", (12, 12), (255, 255, 255)).save(st_dir / "deskewed_vlm.jpg", format="JPEG")
    Image.new("RGB", (12, 12), (255, 255, 255)).save(st_dir / "deskewed_archive.jpg", format="JPEG")
    task = TaskRecord(
        task_id="t1",
        file_path=str(tmp_path / "missing.jpg"),
        status="pending",
        created_at="2026-01-01",
        updated_at="2026-01-01",
    )
    meta_path = st_dir / "preprocess_meta.json"

    meta_path.write_text(
        json.dumps({"applied_deskew_angle": 0.0, "has_embedded_images": False}),
        encoding="utf-8",
    )
    vlm, arch, _angle, _meta, embedded = asyncio.run(orch._load_and_preprocess(task, st_dir))
    vlm.close()
    arch.close()
    assert embedded == []

    meta_path.write_text(
        json.dumps({"applied_deskew_angle": 0.0, "has_embedded_images": True}),
        encoding="utf-8",
    )
    vlm, arch, _angle, _meta, embedded = asyncio.run(orch._load_and_preprocess(task, st_dir))
    vlm.close()
    arch.close()
    assert embedded is None

    meta_path.write_text(json.dumps({"applied_deskew_angle": 0.0}), encoding="utf-8")
    vlm, arch, _angle, _meta, embedded = asyncio.run(orch._load_and_preprocess(task, st_dir))
    vlm.close()
    arch.close()
    assert embedded is None


def test_analyze_single_file_default_skips_auto_stop(tmp_path: Path):
    from gp_newspaper_ocr.models.schemas import PageLayoutResult

    class _DummyDB:
        pass

    auto_stop_calls = {"count": 0}

    class _AutoStopProvider:
        async def auto_stop_instance(self, dry_run: bool = False):
            auto_stop_calls["count"] += 1
            return True, "stopped"

        def resolve_workspace_paths(self):
            return {"hf_cache": tmp_path / "hf"}

    orch = V2SequentialBatchOrchestrator(
        db=_DummyDB(),
        profile_name="v2-24g",
        provider_name="runpod",
        provider=_AutoStopProvider(),
        auto_stop=True,
        staging_root=tmp_path / "staging",
        output_dir=tmp_path / "out",
        mock_mode=False,
    )
    st_dir = tmp_path / "staging" / "t1"
    st_dir.mkdir(parents=True)
    task = TaskRecord(
        task_id="t1",
        file_path=str(tmp_path / "x.jpg"),
        issue_date="1979-05-28",
        page_num=1,
        status="pending",
        created_at="2026-01-01",
        updated_at="2026-01-01",
    )
    (st_dir / "stage3_verified_page.json").write_text(
        PageLayoutResult(issue_date="1979-05-28", page_num=1).model_dump_json(indent=2),
        encoding="utf-8",
    )

    async def _noop_phase(_tasks):
        return {"total": 1, "succeeded": 1, "failed": 0}

    async def _noop_stop():
        return None

    orch._resolve_or_register_single_task = lambda *a, **k: task  # type: ignore[method-assign]
    orch._get_staging_dir = lambda _t: st_dir  # type: ignore[method-assign]
    orch._run_phase_1a = _noop_phase  # type: ignore[method-assign]
    orch._run_phase_1b = _noop_phase  # type: ignore[method-assign]
    orch._run_phase_2a = _noop_phase  # type: ignore[method-assign]
    orch._run_phase_2b = _noop_phase  # type: ignore[method-assign]
    orch._run_phase_3 = _noop_phase  # type: ignore[method-assign]
    orch.vllm_manager.stop_current_phase = _noop_stop  # type: ignore[method-assign]

    asyncio.run(orch.analyze_single_file_v2_async(tmp_path / "x.jpg"))
    assert auto_stop_calls["count"] == 0

    asyncio.run(
        orch.analyze_single_file_v2_async(tmp_path / "x.jpg", allow_auto_stop=True)
    )
    assert auto_stop_calls["count"] == 1


def test_orchestrator_stop_cancels_active_workers(tmp_path: Path):
    class _DummyDB:
        pass

    orch = V2SequentialBatchOrchestrator(
        db=_DummyDB(),
        profile_name="v2-24g",
        provider_name="local",
        staging_root=tmp_path / "staging",
        output_dir=tmp_path / "out",
        mock_mode=True,
    )
    stats = {"succeeded": 0, "failed": 0}

    async def _slow(_idx, _item):
        await asyncio.sleep(10)
        return True

    async def _scenario():
        run_task = asyncio.create_task(
            orch._run_bounded_phase_workers([1, 2, 3], _slow, stats, max_workers=2)
        )
        await asyncio.sleep(0.1)
        assert orch._active_tasks
        orch.stop()
        await asyncio.wait_for(run_task, timeout=3.0)
        assert not orch._active_tasks

    asyncio.run(_scenario())
    assert orch._stop_event.is_set()
