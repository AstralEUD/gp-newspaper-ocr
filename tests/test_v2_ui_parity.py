from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Dict

import pytest
import streamlit as st
from PIL import Image, ImageDraw

from gp_newspaper_ocr.config import settings
from gp_newspaper_ocr.engine.gemini_client import GeminiVisionEngine
from gp_newspaper_ocr.engine.verifier import AITextVerifier, ArticleVerificationReport
from gp_newspaper_ocr.models.schemas import PageLayoutResult
from gp_newspaper_ocr.orchestrator.batch_runner import BatchOrchestrator
from gp_newspaper_ocr.orchestrator.db import CheckpointDatabase
from gp_newspaper_ocr.ui.ai_settings_panel import (
    get_current_ai_config,
    set_pipeline_version_and_save,
)
from gp_newspaper_ocr.v1 import (
    BatchOrchestrator as V1LegacyBatchAlias,
    GeminiVisionEngine as V1GeminiVisionEngine,
    AITextVerifier as V1AITextVerifier,
    V1BatchOrchestrator,
    __all__ as V1_ALL_EXPORTS,
    build_v1_batch_orchestrator,
    build_v1_sidebar_engine_card_html,
    build_v1_text_verifier,
    build_v1_vision_engine,
    get_v1_header_badges_html,
)
from gp_newspaper_ocr.v2.pipeline_runner import V2SequentialBatchOrchestrator


def _make_synthetic_page(width: int = 800, height: int = 1000) -> Image.Image:
    """Create a synthetic newspaper image with rule lines, dark title, body, and photo blocks."""
    img = Image.new("RGB", (width, height), (245, 245, 245))
    draw = ImageDraw.Draw(img)
    draw.rectangle([40, 40, width - 40, 95], fill=(35, 35, 35))
    draw.line([(40, 120), (width - 40, 120)], fill=(10, 10, 10), width=4)
    draw.line([(40, 560), (width - 40, 560)], fill=(10, 10, 10), width=4)
    draw.line([(width // 2, 120), (width // 2, 560)], fill=(10, 10, 10), width=4)
    for y in range(150, 520, 26):
        draw.rectangle([60, y, width // 2 - 30, y + 10], fill=(30, 30, 30))
    draw.rectangle([width // 2 + 30, 150, width - 60, 460], fill=(100, 100, 100))
    draw.rectangle([60, 600, width - 60, 920], outline=(10, 10, 10), width=4)
    return img


# ---------------------------------------------------------------------------
# 1. gp_newspaper_ocr.v1 Package Exports & Legacy Parity
# ---------------------------------------------------------------------------


def test_v1_package_exports_and_factory_parity(tmp_path: Path):
    import gp_newspaper_ocr.v1 as v1_pkg

    assert len(V1_ALL_EXPORTS) >= 30
    for sym in V1_ALL_EXPORTS:
        assert hasattr(v1_pkg, sym), f"Missing v1 export: {sym}"

    assert V1GeminiVisionEngine is GeminiVisionEngine
    assert V1AITextVerifier is AITextVerifier
    assert V1LegacyBatchAlias is BatchOrchestrator
    assert issubclass(V1BatchOrchestrator, BatchOrchestrator)
    assert V1BatchOrchestrator.pipeline_version == "v1"

    mock_cfg: Dict[str, Any] = {
        "gemini_api_key": "",
        "openrouter_api_key": "",
        "openrouter_base_url": "https://openrouter.ai/api/v1",
        "exaone_api_key": "",
        "model": "mock-simulation",
        "verifier_model": "mock-simulation",
        "verifier_fallback_model": "",
        "enable_ai_verification": True,
        "stage2_model": "gemini-3.8-flash",
        "visual_grounding_model": "gemini-3.8-flash",
        "enable_two_stage_grounding": True,
        "enable_crop_stage2": True,
        "thinking_level": "medium",
        "media_resolution": "high",
        "service_tier": "flex",
        "reocr_mode": "adaptive",
        "reocr_model": "gemini-3.8-flash",
        "exaone_effort": "low",
        "auto_route_pdf": True,
        "pdf_routing_model": "gemini-3.8-flash",
        "workers": 2,
        "padding_ratio": 0.01,
        "max_retries": 2,
    }

    eng = build_v1_vision_engine(mock_cfg, force_mock=True)
    assert isinstance(eng, GeminiVisionEngine)
    assert eng.mock_mode is True

    ver = build_v1_text_verifier(mock_cfg, force_mock=True)
    assert isinstance(ver, AITextVerifier)
    assert ver.mock_mode is True
    ver.close()

    db = CheckpointDatabase(tmp_path / "v1_parity.sqlite")
    orch = build_v1_batch_orchestrator(db, mock_cfg, force_mock=True, output_dir=tmp_path / "out")
    assert isinstance(orch, V1BatchOrchestrator)
    assert orch.pipeline_version == "v1"
    assert orch.max_workers == 2

    card_html = build_v1_sidebar_engine_card_html(
        mock_cfg,
        lambda _m, _u: (False, False, 0, "offline"),
        "http://127.0.0.1:11500/v1",
    )
    assert "AI 엔진 구성" in card_html
    assert "mock-simulation" in card_html

    hero_desc, pills_html = get_v1_header_badges_html(mock_cfg)
    assert "mock-simulation" in hero_desc
    assert "Mock 시뮬레이션" in pills_html


# ---------------------------------------------------------------------------
# 2. ai_settings_panel v2 Config & set_pipeline_version_and_save
# ---------------------------------------------------------------------------


def test_ai_settings_panel_v2_fields_and_set_pipeline_version(tmp_path: Path, monkeypatch):
    saved_settings = settings.model_copy(deep=True)
    monkeypatch.chdir(tmp_path)

    env_file = tmp_path / ".env"
    env_file.write_text(
        "# Keep user comment\nCUSTOM_UNMANAGED_KEY=keep_me\nGEMINI_API_KEY=test-gem-key\nPIPELINE_VERSION=v1\n",
        encoding="utf-8",
    )

    try:
        cfg = get_current_ai_config()
        expected_v2_keys = {
            "pipeline_version",
            "v2_profile",
            "v2_provider",
            "v2_execution_mode",
            "v2_vllm_endpoints",
            "v2_staging_dir",
            "v2_remote_host",
            "v2_remote_port",
            "v2_remote_user",
            "v2_remote_ssh_key",
            "v2_remote_workspace_dir",
            "v2_runpod_pod_id",
            "v2_vast_instance_id",
            "v2_thunder_instance_id",
            "v2_auto_stop_instance",
            "v2_commercial_license",
        }
        assert expected_v2_keys.issubset(set(cfg.keys()))

        set_pipeline_version_and_save("v2", save_env=True)
        assert settings.pipeline_version == "v2"
        env_after = env_file.read_text(encoding="utf-8")
        assert "# Keep user comment" in env_after
        assert "CUSTOM_UNMANAGED_KEY=keep_me" in env_after
        assert "GEMINI_API_KEY=test-gem-key" in env_after
        assert "PIPELINE_VERSION=v2" in env_after

        set_pipeline_version_and_save("v1", save_env=False)
        assert settings.pipeline_version == "v1"
        assert "PIPELINE_VERSION=v2" in env_file.read_text(encoding="utf-8")

        with pytest.raises(ValueError):
            set_pipeline_version_and_save("v99", save_env=False)
    finally:
        for k, v in saved_settings.__dict__.items():
            setattr(settings, k, v)


# ---------------------------------------------------------------------------
# 3. DB reset_v2_phase & V2SequentialBatchOrchestrator UI Helpers
# ---------------------------------------------------------------------------


def test_db_reset_v2_phase_and_v2_orchestrator_methods(tmp_path: Path):
    in_dir = tmp_path / "input" / "1979.05.28(1호)"
    out_dir = tmp_path / "output"
    staging_dir = out_dir / ".v2_staging"
    in_dir.mkdir(parents=True)
    out_dir.mkdir(parents=True)

    p1 = in_dir / "1면.jpg"
    p2 = in_dir / "2면.jpg"
    p3 = in_dir / "3면.jpg"
    _make_synthetic_page(800, 1000).save(p1, format="JPEG")
    _make_synthetic_page(820, 1020).save(p2, format="JPEG")
    _make_synthetic_page(840, 1040).save(p3, format="JPEG")

    db = CheckpointDatabase(out_dir / "run_state.sqlite")
    assert db.register_files([p1, p2, p3]) == 3

    orch = V2SequentialBatchOrchestrator(
        db=db,
        profile_name="v2-100k",
        provider_name="local",
        auto_stop=False,
        staging_root=staging_dir,
        output_dir=out_dir,
        mock_mode=True,
        real_stage1a=False,
    )

    # 1. run_batch(limit=1)
    batch_res = asyncio.run(orch.run_batch(limit=1, auto_dedup=True, auto_merge_continuity=True))
    assert batch_res["total"] >= 1
    assert batch_res["success"] == 1
    assert batch_res["stopped"] is False
    assert batch_res["phases_run"] == ["1a", "1b", "2a", "2b", "3"]
    assert db.get_v2_phase_stats()["completed"] == 1

    # 2. stop() halts run_batch cleanly
    orch.stop()
    stopped_res = asyncio.run(orch.run_batch(limit=1))
    assert stopped_res["stopped"] is True
    assert stopped_res["phases_run"] == []

    # 3. reset_v2_phase (specific task_ids, from_phase, invalid validation)
    t1 = db.get_task("1979.05.28(1호)_1면")
    assert t1 is not None and t1.v2_phase == "completed"
    reset_cnt = db.reset_v2_phase(to_phase="stage1b_done", task_ids=[t1.task_id])
    assert reset_cnt == 1
    t1_after = db.get_task(t1.task_id)
    assert t1_after is not None
    assert t1_after.v2_phase == "stage1b_done"
    assert t1_after.status == "pending"

    reset_all_cnt = db.reset_v2_phase(from_phase="stage1b_done", to_phase="pending")
    assert reset_all_cnt == 1
    assert db.get_task(t1.task_id).v2_phase == "pending"

    with pytest.raises(ValueError):
        db.reset_v2_phase(to_phase="invalid_phase")

    # 4. analyze_single_file_v2_sync (Tab 1 helper)
    fresh_orch = V2SequentialBatchOrchestrator(
        db=db,
        profile_name="v2-50k",
        provider_name="local",
        auto_stop=False,
        staging_root=staging_dir,
        output_dir=out_dir,
        mock_mode=True,
    )
    single_res, single_out_dir = fresh_orch.analyze_single_file_v2_sync(p2)
    assert isinstance(single_res, PageLayoutResult)
    assert (single_out_dir / "page_meta.json").is_file()
    assert len(single_res.articles) >= 1

    # 5. verify_single_article_v2_sync & verify_page_v2_sync (with staging crops AND after crops cleanup)
    t2 = db.get_task("1979.05.28(1호)_2면")
    assert t2 is not None
    rep = fresh_orch.verify_single_article_v2_sync(
        task_id=t2.task_id,
        page_result=single_res,
        article_idx=0,
        out_dir=single_out_dir,
        source_file_path=p2,
    )
    assert isinstance(rep, ArticleVerificationReport)
    assert rep.article_id == single_res.articles[0].id

    # Remove staging crops to confirm fallback crop synthesis still works
    import shutil

    if t2.v2_staging_dir and (Path(t2.v2_staging_dir) / "crops").exists():
        shutil.rmtree(Path(t2.v2_staging_dir) / "crops")

    ver_page, ver_summary = fresh_orch.verify_page_v2_sync(
        task_id=t2.task_id,
        page_result=single_res,
        out_dir=single_out_dir,
        source_file_path=p2,
    )
    assert isinstance(ver_page, PageLayoutResult)
    assert ver_summary.total_articles == len(single_res.articles)


# ---------------------------------------------------------------------------
# 4. Streamlit AppTest Full v1 <-> v2 UI Parity
# ---------------------------------------------------------------------------


def test_streamlit_apptest_v1_and_v2_full_parity(tmp_path: Path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    saved_settings = settings.model_copy(deep=True)
    app_path = Path(__file__).resolve().parent.parent / "src" / "gp_newspaper_ocr" / "ui" / "app.py"

    in_dir = tmp_path / "input"
    issue_dir = in_dir / "1979.05.28(1호)"
    out_dir = tmp_path / "output"
    staging_dir = out_dir / ".v2_staging"
    mirror_dir = tmp_path / "mirror"
    db_path = out_dir / "run_state.sqlite"
    issue_dir.mkdir(parents=True)
    out_dir.mkdir(parents=True)

    img_p = issue_dir / "1면.jpg"
    _make_synthetic_page(800, 1000).save(img_p, format="JPEG")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(settings, "dataset_input_dir", in_dir)
    monkeypatch.setattr(settings, "dataset_output_dir", out_dir)
    monkeypatch.setattr(settings, "checkpoint_db_path", db_path)
    monkeypatch.setattr(settings, "v2_staging_dir", staging_dir)
    monkeypatch.setattr(settings, "pipeline_version", "v1")
    monkeypatch.setattr(settings, "v2_provider", "local")
    monkeypatch.setattr(settings, "v2_profile", "v2-100k")
    monkeypatch.setattr(settings, "v2_remote_host", "")

    # Seed one completed v2 page (with som_overlay.jpg + staging crops + page_meta.json)
    db = CheckpointDatabase(db_path)
    db.register_files([img_p])
    seed_orch = V2SequentialBatchOrchestrator(
        db=db,
        profile_name="v2-100k",
        provider_name="local",
        auto_stop=False,
        staging_root=staging_dir,
        output_dir=out_dir,
        mock_mode=True,
        real_stage1a=True,
    )
    asyncio.run(seed_orch.run_batch(limit=1))
    seeded_task = db.get_task("1979.05.28(1호)_1면")
    assert seeded_task is not None and seeded_task.v2_phase == "completed"
    assert seeded_task.v2_staging_dir is not None
    assert (Path(seeded_task.v2_staging_dir) / "som_overlay.jpg").is_file()
    assert (Path(seeded_task.v2_staging_dir) / "crops").is_dir()

    st.cache_resource.clear()
    st.cache_data.clear()

    try:
        # --- A. Render cleanly in v1 mode ---
        at = AppTest.from_file(str(app_path), default_timeout=30).run()
        assert not at.exception
        sidebar_radio = [r for r in at.sidebar.radio if r.key == "sidebar_pipeline_version"][0]
        assert sidebar_radio.value == "v1"
        assert any(b.key == "btn_run_batch_main" for b in at.button)
        assert not any(b.key == "btn_v2_start_batch" for b in at.button)

        # --- B. Switch to v2 mode via Sidebar Quick Engine Switcher ---
        sidebar_radio.set_value("v2").run()
        assert not at.exception
        assert settings.pipeline_version == "v2"
        assert at.session_state["custom_pipeline_version"] == "v2"
        assert "PIPELINE_VERSION=v2" in (tmp_path / ".env").read_text(encoding="utf-8")

        # Verify v2 sidebar card & header badges rendered
        sidebar_md = "\n".join(m.value for m in at.sidebar.markdown)
        assert "v2 GPU 클러스터" in sidebar_md
        assert "v2 5-Phase 현황" in sidebar_md

        main_md = "\n".join(m.value for m in at.markdown)
        assert "v2 · v2-100k" in main_md

        # Tab 1: v2 quick push button present
        assert any(b.key == "btn_tab1_v2_quick_push" for b in at.button)

        # Tab 2: v2 batch controls + Remote GPU Control Center + v2 단계 column in task queue
        assert any(b.key == "btn_v2_start_batch" for b in at.button)
        assert any(b.key == "btn_v2_preflight" for b in at.button)
        assert any(b.key == "btn_v2_push" for b in at.button)
        assert any(b.key == "btn_v2_cleanup_staging" for b in at.button)
        assert len(at.dataframe) >= 1
        assert "v2 단계" in list(at.dataframe[-1].value.columns)

        # --- C. Tab 2 Remote GPU Center: Preflight & Push Dry-Run ---
        [b for b in at.button if b.key == "btn_v2_preflight"][0].click().run()
        assert not at.exception
        assert at.session_state["v2_last_preflight"].ok is True

        [t for t in at.text_input if t.key == "txt_v2_mirror_dir"][0].set_value(str(mirror_dir))
        [c for c in at.checkbox if c.key == "chk_v2_sync_dry_run"][0].set_value(True)
        [b for b in at.button if b.key == "btn_v2_push"][0].click().run()
        assert not at.exception
        assert at.session_state["v2_last_sync_result"]["direction"] == "push"
        assert at.session_state["v2_last_sync_result"]["files_transferred"] >= 2

        # Tab 1 inline quick Push also executes cleanly
        [b for b in at.button if b.key == "btn_tab1_v2_quick_push"][0].click().run()
        assert not at.exception
        assert any("Push" in s.value for s in at.success)

        # Tab 1 direct upload + v2 immediate analyze button
        import io as _io

        upload_buf = _io.BytesIO()
        _make_synthetic_page(760, 960).save(upload_buf, format="JPEG")
        direct_up = [u for u in at.file_uploader if u.key == "direct_file_uploader"][0]
        direct_up.upload("direct_1979-06-05_p02.jpg", upload_buf.getvalue(), "image/jpeg").run()
        assert not at.exception
        assert any(b.key == "btn_run_direct" for b in at.button)
        [b for b in at.button if b.key == "btn_run_direct"][0].click().run()
        assert not at.exception
        assert any("지면 처리 완료" in s.value for s in at.success)
        assert db.get_v2_phase_stats()["completed"] >= 2

        # --- D. Tab 3 QA: SoM overlay option, staging inspector & v2 verify button ---
        qa_filter = [r for r in at.radio if r.key == "qa_filter_radio"][0]
        qa_filter.set_value("전체 완료 지면").run()
        assert not at.exception

        std_mode_radios = [r for r in at.radio if str(r.key or "").startswith("std_mode_")]
        assert len(std_mode_radios) == 1
        assert "🗺️ v2 SoM 번호 오버레이" in std_mode_radios[0].options

        # Staging inspector text areas (2A, 2B, 3) rendered
        assert any(str(t.key or "").startswith("v2_qa_s2a_") for t in at.text_area)
        assert any(str(t.key or "").startswith("v2_qa_s2b_") for t in at.text_area)
        assert any(str(t.key or "").startswith("v2_qa_s3_") for t in at.text_area)

        # Click v2 single-article verify button and page-wide verify button
        [b for b in at.button if b.key == "btn_qa_verify_0"][0].click().run()
        assert not at.exception
        qa_chosen = [s for s in at.selectbox if s.key == "qa_chosen_page_select"][0].value
        rep_val = at.session_state[f"qa_verify_rep_{qa_chosen}_art_01"]
        assert isinstance(rep_val, ArticleVerificationReport)

        [b for b in at.button if b.key == "btn_qa_verify_all"][0].click().run()
        assert not at.exception

        # --- E. Tab 4 Search & WordCloud on v2-generated output ---
        [t for t in at.text_input if t.key == "dist_search_q"][0].set_value("慶北").run()
        assert not at.exception

        [n for n in at.number_input if n.key == "wc_min_tf"][0].set_value(1)
        [b for b in at.button if b.key == "btn_generate_wc"][0].click().run()
        assert not at.exception
        wc_res = at.session_state["wc_last_result"]
        assert wc_res is not None
        assert len(wc_res.term_stats) > 0
        assert len(wc_res.png_bytes) > 0

        # --- F. Tab 2 Staging Cleanup & Tab 6 single edit + reset_v2_phase ---
        [b for b in at.button if b.key == "btn_v2_cleanup_staging"][0].click().run()
        assert not at.exception
        assert at.session_state["v2_last_cleanup_result"]["pages_cleaned"] >= 1
        assert not (Path(seeded_task.v2_staging_dir) / "crops").exists()
        assert (Path(seeded_task.v2_staging_dir) / "stage1b_layout.json").is_file()

        # Tab 6 single task edit form: change v2_phase to stage2a_done
        [s for s in at.selectbox if s.key == "manage_sel_task_id"][0].set_value(seeded_task.task_id).run()
        [s for s in at.selectbox if s.key == f"manage_edit_v2_phase_{seeded_task.task_id}"][0].set_value("stage2a_done")
        [b for b in at.form_submit_button if b.key == "btn_edit_single_task_submit"][0].click().run()
        assert not at.exception
        assert db.get_task(seeded_task.task_id).v2_phase == "stage2a_done"

        # Tab 6 bulk phase reset form (all -> pending)
        [s for s in at.selectbox if s.key == "sb_v2_reset_from_phase"][0].set_value("all")
        [s for s in at.selectbox if s.key == "sb_v2_reset_to_phase"][0].set_value("pending")
        [b for b in at.form_submit_button if b.key == "btn_v2_bulk_phase_reset"][0].click().run()
        assert not at.exception
        assert db.get_v2_phase_stats()["pending"] >= 2
        assert db.get_v2_phase_stats()["completed"] == 0

        # --- G. Switch back to v1 cleanly ---
        [r for r in at.sidebar.radio if r.key == "sidebar_pipeline_version"][0].set_value("v1").run()
        assert not at.exception
        assert settings.pipeline_version == "v1"
        assert any(b.key == "btn_run_batch_main" for b in at.button)
    finally:
        st.cache_resource.clear()
        st.cache_data.clear()
        for k, v in saved_settings.__dict__.items():
            setattr(settings, k, v)


def test_v2_24g_ui_endpoints_and_badges(tmp_path: Path):
    from gp_newspaper_ocr.v2.ui_views import (
        _DEFAULT_V2_ENDPOINTS,
        build_v2_orchestrator_from_ui_config,
        build_v2_sidebar_card_html,
        get_v2_header_badges_html,
    )

    db = CheckpointDatabase(tmp_path / "ui_24g.sqlite")

    # 1. Single-GPU profile resolves single endpoint on_pod and remote_tunnel
    orch_pod = build_v2_orchestrator_from_ui_config(
        db,
        {
            "v2_profile": "v2-24g",
            "v2_provider": "runpod",
            "v2_execution_mode": "on_pod",
            "v2_vllm_endpoints": _DEFAULT_V2_ENDPOINTS,
        },
        mock_mode=True,
    )
    assert orch_pod.endpoints == ["http://127.0.0.1:8000/v1"]

    orch_tunnel = build_v2_orchestrator_from_ui_config(
        db,
        {
            "v2_profile": "v2-24g",
            "v2_provider": "runpod",
            "v2_execution_mode": "remote_tunnel",
            "v2_vllm_endpoints": _DEFAULT_V2_ENDPOINTS,
        },
        mock_mode=True,
    )
    assert orch_tunnel.endpoints == ["http://127.0.0.1:18000/v1"]

    # 2. Custom endpoints override profile defaults cleanly
    orch_custom = build_v2_orchestrator_from_ui_config(
        db,
        {
            "v2_profile": "v2-24g",
            "v2_provider": "runpod",
            "v2_execution_mode": "remote_tunnel",
            "v2_vllm_endpoints": "http://10.0.0.5:9000/v1",
        },
        mock_mode=True,
    )
    assert orch_custom.endpoints == ["http://10.0.0.5:9000/v1"]

    # 3. Dual-GPU profile under remote_tunnel resolves dual tunneled ports
    orch_100k_tunnel = build_v2_orchestrator_from_ui_config(
        db,
        {
            "v2_profile": "v2-100k",
            "v2_provider": "runpod",
            "v2_execution_mode": "remote_tunnel",
            "v2_vllm_endpoints": _DEFAULT_V2_ENDPOINTS,
        },
        mock_mode=True,
    )
    assert orch_100k_tunnel.endpoints == ["http://127.0.0.1:18000/v1", "http://127.0.0.1:18001/v1"]

    # 4. Header badges and sidebar card display v2-24g / Qwen3.5-9B / 1-GPU(24G)
    summary_txt, badges_html = get_v2_header_badges_html({"v2_profile": "v2-24g", "v2_execution_mode": "on_pod"})
    assert "v2-24g" in summary_txt
    assert "Qwen3.5-9B" in badges_html

    sidebar_html = build_v2_sidebar_card_html({"v2_profile": "v2-24g", "v2_execution_mode": "on_pod"}, db)
    assert "v2-24g" in sidebar_html
    assert "1-GPU(24G)" in sidebar_html
    assert "Qwen3.5-9B" in sidebar_html


def test_ui_views_helpers_edge_cases(tmp_path: Path):
    from gp_newspaper_ocr.v2.providers import VastAIProvider, ThunderComputeProvider
    from gp_newspaper_ocr.v2.ui_views import (
        _render_diff_html,
        _resolve_completed_staging_targets,
        build_v2_provider_from_cfg,
        find_v2_staging_dir_for_task,
        get_v2_header_badges_html,
    )

    # 1. _render_diff_html escapes HTML tags safely
    diff_html = _render_diff_html("<script>alert(1)</script>", "<b>safe</b>")
    assert "<script>" not in diff_html
    assert "&lt;script&gt;" in diff_html
    assert "&lt;b&gt;safe&lt;/b&gt;" in diff_html
    assert _render_diff_html("", "")  # empty fallback

    # 2. Header badges cover v2-commercial, v2-24g, and invalid profile fallback
    _, badges_comm = get_v2_header_badges_html({"v2_profile": "v2-commercial", "v2_execution_mode": "on_pod"})
    assert "HyperCLOVAX" in badges_comm
    _, badges_24g = get_v2_header_badges_html({"v2_profile": "v2-24g", "v2_execution_mode": "on_pod"})
    assert "Apache-2.0 (Qwen3.5-9B)" in badges_24g
    sum_fb, _ = get_v2_header_badges_html({"v2_profile": "nonexistent-profile", "v2_execution_mode": "on_pod"})
    assert "v2-100k" in sum_fb

    # 3. build_v2_provider_from_cfg handles vastai and thunder
    vp = build_v2_provider_from_cfg({"v2_provider": "vastai", "v2_vast_instance_id": "v-42", "v2_execution_mode": "remote_tunnel"})
    assert isinstance(vp, VastAIProvider)
    assert vp.instance_id == "v-42"
    assert vp.resolve_endpoints() == ["http://127.0.0.1:18000/v1", "http://127.0.0.1:18001/v1"]

    tp = build_v2_provider_from_cfg({"v2_provider": "thunder", "v2_thunder_instance_id": "tnr-7"})
    assert isinstance(tp, ThunderComputeProvider)
    assert tp.instance_id == "tnr-7"

    # 4. find_v2_staging_dir_for_task & _resolve_completed_staging_targets
    assert find_v2_staging_dir_for_task(None) is None
    st_root = tmp_path / ".v2_staging"
    db = CheckpointDatabase(tmp_path / "ui_helpers.sqlite")
    f_rev = tmp_path / "1979.05.28(1호)" / "4면.jpg"
    f_rev.parent.mkdir(parents=True)
    f_rev.write_bytes(b"p4")
    db.register_files([f_rev])
    tid = "1979.05.28(1호)_4면"

    # Sanitized+hashed fallback lookup when v2_staging_dir points to an unmounted remote path
    import hashlib
    from gp_newspaper_ocr.extractor.image_utils import sanitize_filename

    safe_tid = sanitize_filename(tid, max_len=70)
    digest = hashlib.sha1(tid.encode("utf-8")).hexdigest()[:8]
    hashed_dir = st_root / f"{safe_tid}_{digest}"
    hashed_dir.mkdir(parents=True)
    db.set_task_status(tid, status="needs_review")
    db.set_v2_phase_status(tid, "completed", staging_dir=rf"Z:\remote\.v2_staging\{safe_tid}_{digest}")

    found_dir = find_v2_staging_dir_for_task(db.get_task(tid), staging_root=st_root)
    assert found_dir == hashed_dir

    targets = _resolve_completed_staging_targets(db)
    assert f"{safe_tid}_{digest}" in targets
    assert tid in targets

    # 5. _resolve_staging_root Windows backslash normalization, build_v2_orchestrator remote_tunnel, & sidebar endpoint count
    from gp_newspaper_ocr.v2.ui_views import (
        _DEFAULT_V2_ENDPOINTS,
        _resolve_staging_root,
        build_v2_orchestrator_from_ui_config,
        build_v2_sidebar_card_html,
    )

    orig_st = settings.v2_staging_dir
    try:
        settings.v2_staging_dir = tmp_path / "custom_staging"
        assert _resolve_staging_root({"v2_staging_dir": r".\output_dataset\.v2_staging"}) == tmp_path / "custom_staging"
    finally:
        settings.v2_staging_dir = orig_st

    orch_pod_def = build_v2_orchestrator_from_ui_config(
        db,
        {"v2_profile": "v2-24g", "v2_provider": "runpod", "v2_execution_mode": "on_pod"},
        mock_mode=True,
    )
    assert orch_pod_def.external_managed is False
    assert orch_pod_def.endpoints == ["http://127.0.0.1:8000/v1"]

    orch_tun_forced = build_v2_orchestrator_from_ui_config(
        db,
        {"v2_profile": "v2-24g", "v2_provider": "runpod", "v2_execution_mode": "remote_tunnel"},
        external_managed=False,
        mock_mode=True,
    )
    assert orch_tun_forced.external_managed is True
    assert orch_tun_forced.endpoints == ["http://127.0.0.1:18000/v1"]

    sb_24g = build_v2_sidebar_card_html(
        {"v2_profile": "v2-24g", "v2_execution_mode": "on_pod", "v2_vllm_endpoints": _DEFAULT_V2_ENDPOINTS},
        db,
    )
    assert "1개 설정됨" in sb_24g
    sb_100k = build_v2_sidebar_card_html(
        {"v2_profile": "v2-100k", "v2_execution_mode": "on_pod", "v2_vllm_endpoints": _DEFAULT_V2_ENDPOINTS},
        db,
    )
    assert "2개 설정됨" in sb_100k
