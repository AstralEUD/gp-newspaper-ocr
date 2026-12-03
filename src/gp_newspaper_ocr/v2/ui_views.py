"""v2 원격 GPU 클러스터(2x H100) 파이프라인 전용 Streamlit UI 컴포넌트 및 팩토리 헬퍼."""

from __future__ import annotations

import difflib
import hashlib
import html
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import streamlit as st

from gp_newspaper_ocr.config import V2_PHASE_CHOICES, settings
from gp_newspaper_ocr.extractor.image_utils import sanitize_filename
from gp_newspaper_ocr.orchestrator.db import CheckpointDatabase
from gp_newspaper_ocr.v2.config_v2 import get_v2_profile
from gp_newspaper_ocr.v2.pipeline_runner import (
    V2SequentialBatchOrchestrator,
    _parse_endpoints,
    _run_async_sync,
)
from gp_newspaper_ocr.v2.providers import CloudGPUProvider, get_cloud_provider
from gp_newspaper_ocr.v2.remote_daemon import build_ssh_tunnel_command
from gp_newspaper_ocr.v2.stage2_ocr import (
    Stage2ADraftManifest,
    load_normalized_crops_manifest,
    resolve_crop_image_path,
)
from gp_newspaper_ocr.v2.storage_sync import RemoteStorageSync


_DEFAULT_V2_ENDPOINTS = "http://127.0.0.1:8000/v1,http://127.0.0.1:8001/v1"
_DEFAULT_DUAL_ENDPOINT_LIST = ["http://127.0.0.1:8000/v1", "http://127.0.0.1:8001/v1"]


def _is_default_dual_endpoints(raw_endpoints: str) -> bool:
    parsed = _parse_endpoints(raw_endpoints)
    return not parsed or parsed == _DEFAULT_DUAL_ENDPOINT_LIST


def _short_model_name(repo_id: str) -> str:
    raw = (repo_id or "").strip()
    if "/" in raw:
        raw = raw.rsplit("/", 1)[-1]
    if raw.endswith("_safetensors"):
        raw = raw[: -len("_safetensors")]
    return raw


def _show_image(image: Any, caption: Optional[str] = None) -> None:
    try:
        st.image(image, caption=caption, width="stretch")
    except TypeError:
        st.image(image, caption=caption, use_container_width=True)


def _resolve_staging_root(ai_cfg: Dict[str, Any]) -> Path:
    default_st_path = Path("./output_dataset/.v2_staging")
    raw_cfg_st = ai_cfg.get("v2_staging_dir")
    settings_st = getattr(settings, "v2_staging_dir", None)
    if raw_cfg_st:
        norm_cfg_str = str(raw_cfg_st).strip().replace("\\", "/")
        cfg_st_path = Path(norm_cfg_str)
        if (
            cfg_st_path == default_st_path
            and settings_st is not None
            and Path(str(settings_st).replace("\\", "/")) != default_st_path
        ):
            return Path(settings_st)
        return Path(str(raw_cfg_st))
    if settings_st is not None:
        return Path(settings_st)
    return Path(getattr(settings, "dataset_output_dir", "./output_dataset")) / ".v2_staging"


def _resolve_completed_staging_targets(db: CheckpointDatabase) -> List[str]:
    completed_tasks = db.get_tasks_by_status(["completed", "needs_review"], limit=100000)
    targets: List[str] = []
    seen: set[str] = set()
    for t in completed_tasks:
        if not (t.status == "completed" or getattr(t, "v2_phase", "") == "completed"):
            continue
        raw_dir = (getattr(t, "v2_staging_dir", None) or "").strip()
        if raw_dir:
            dir_name = Path(raw_dir.replace("\\", "/")).name
            if dir_name and dir_name not in {".", ".."} and dir_name not in seen:
                targets.append(dir_name)
                seen.add(dir_name)
        if t.task_id not in seen:
            targets.append(t.task_id)
            seen.add(t.task_id)
    return targets


def _render_diff_html(before_text: str, after_text: str) -> str:
    before_lines = (before_text or "").splitlines()
    after_lines = (after_text or "").splitlines()
    rows: List[str] = []
    for line in difflib.ndiff(before_lines, after_lines):
        tag = line[:2]
        body = html.escape(line[2:])
        if tag == "- ":
            rows.append(
                f'<div style="background:#fef2f2; color:#991b1b; padding:2px 6px; border-radius:4px;">− {body}</div>'
            )
        elif tag == "+ ":
            rows.append(
                f'<div style="background:#ecfdf5; color:#065f46; padding:2px 6px; border-radius:4px;">+ {body}</div>'
            )
        elif tag == "? ":
            continue
        else:
            rows.append(f'<div style="color:#475569; padding:1px 6px;">&nbsp; {body}</div>')
    if not rows:
        rows.append('<div style="color:#64748b; padding:2px 6px;">(내용 없음)</div>')
    return (
        '<div style="font-family:monospace; font-size:0.8rem; max-height:240px; overflow-y:auto; '
        'border:1px solid #e2e8f0; border-radius:8px; padding:8px; background:#ffffff;">'
        + "".join(rows)
        + "</div>"
    )


def build_v2_provider_from_cfg(ai_cfg: Dict[str, Any]) -> CloudGPUProvider:
    """현재 UI AI 설정 딕셔너리로부터 v2 CloudGPUProvider 인스턴스를 생성합니다."""
    provider_name = str(
        ai_cfg.get("v2_provider") or getattr(settings, "v2_provider", "runpod") or "runpod"
    ).strip().lower()
    execution_mode = str(
        ai_cfg.get("v2_execution_mode") or getattr(settings, "v2_execution_mode", "on_pod") or "on_pod"
    ).strip().lower()
    raw_endpoints = str(
        ai_cfg.get("v2_vllm_endpoints") or getattr(settings, "v2_vllm_endpoints", "") or ""
    ).strip()
    endpoints = None if _is_default_dual_endpoints(raw_endpoints) else _parse_endpoints(raw_endpoints)
    ssh_host = str(
        ai_cfg.get("v2_remote_host") or getattr(settings, "v2_remote_host", "") or ""
    ).strip() or None
    ssh_port = int(ai_cfg.get("v2_remote_port") or getattr(settings, "v2_remote_port", 22) or 22)
    ssh_user = str(
        ai_cfg.get("v2_remote_user") or getattr(settings, "v2_remote_user", "root") or "root"
    ).strip()
    ssh_key_path = str(
        ai_cfg.get("v2_remote_ssh_key") or getattr(settings, "v2_remote_ssh_key", "") or ""
    ).strip() or None
    remote_ws = str(
        ai_cfg.get("v2_remote_workspace_dir")
        or getattr(settings, "v2_remote_workspace_dir", "/workspace/gp-newspaper-ocr")
        or "/workspace/gp-newspaper-ocr"
    ).strip()
    if provider_name == "local":
        workspace_dir: Optional[str] = str(Path.cwd())
    elif provider_name in {"colab", "google_colab", "google-colab"} and remote_ws == "/workspace/gp-newspaper-ocr":
        workspace_dir = None
    else:
        workspace_dir = remote_ws

    kwargs: Dict[str, Any] = {
        "workspace_dir": workspace_dir,
        "execution_mode": execution_mode,
        "endpoints": endpoints,
        "ssh_host": ssh_host,
        "ssh_port": ssh_port,
        "ssh_user": ssh_user,
        "ssh_key_path": ssh_key_path,
    }
    pod_id = str(
        ai_cfg.get("v2_runpod_pod_id") or getattr(settings, "v2_runpod_pod_id", "") or ""
    ).strip()
    vast_id = str(
        ai_cfg.get("v2_vast_instance_id") or getattr(settings, "v2_vast_instance_id", "") or ""
    ).strip()
    thunder_id = str(
        ai_cfg.get("v2_thunder_instance_id") or getattr(settings, "v2_thunder_instance_id", "") or ""
    ).strip()
    colab_session = str(
        ai_cfg.get("v2_colab_session") or getattr(settings, "v2_colab_session", "") or ""
    ).strip()
    colab_gpu = str(
        ai_cfg.get("v2_colab_gpu") or getattr(settings, "v2_colab_gpu", "") or ""
    ).strip()
    if provider_name == "runpod" and pod_id:
        kwargs["pod_id"] = pod_id
    elif provider_name == "vastai" and vast_id:
        kwargs["instance_id"] = vast_id
    elif provider_name == "thunder" and thunder_id:
        kwargs["instance_id"] = thunder_id
    elif provider_name in {"colab", "google_colab", "google-colab"}:
        if colab_session:
            kwargs["session_name"] = colab_session
        if colab_gpu:
            kwargs["gpu_type"] = colab_gpu

    return get_cloud_provider(provider_name, **kwargs)


def build_v2_storage_sync_from_cfg(
    ai_cfg: Dict[str, Any],
    provider: Optional[CloudGPUProvider] = None,
    local_mirror_dir: Optional[Path] = None,
) -> RemoteStorageSync:
    """현재 UI AI 설정 딕셔너리로부터 RemoteStorageSync 인스턴스를 생성합니다."""
    prov = provider or build_v2_provider_from_cfg(ai_cfg)
    local_input_dir = Path(getattr(settings, "dataset_input_dir", "./data/input"))
    local_output_dir = Path(getattr(settings, "dataset_output_dir", "./output_dataset"))
    local_db_path = Path(
        getattr(settings, "checkpoint_db_path", local_output_dir / "run_state.sqlite")
    )
    remote_host = str(
        ai_cfg.get("v2_remote_host") or getattr(settings, "v2_remote_host", "") or ""
    ).strip() or None
    remote_port = int(ai_cfg.get("v2_remote_port") or getattr(settings, "v2_remote_port", 22) or 22)
    remote_user = str(
        ai_cfg.get("v2_remote_user") or getattr(settings, "v2_remote_user", "root") or "root"
    ).strip()
    ssh_key_path = str(
        ai_cfg.get("v2_remote_ssh_key") or getattr(settings, "v2_remote_ssh_key", "") or ""
    ).strip() or None
    remote_ws = str(
        ai_cfg.get("v2_remote_workspace_dir")
        or getattr(settings, "v2_remote_workspace_dir", "/workspace/gp-newspaper-ocr")
        or "/workspace/gp-newspaper-ocr"
    ).strip()
    mirror = Path(local_mirror_dir) if local_mirror_dir is not None else None

    return RemoteStorageSync(
        local_input_dir=local_input_dir,
        local_output_dir=local_output_dir,
        local_db_path=local_db_path,
        provider=prov,
        remote_host=remote_host,
        remote_port=remote_port,
        remote_user=remote_user,
        ssh_key_path=ssh_key_path,
        remote_workspace_dir=remote_ws,
        local_mirror_dir=mirror,
    )


def build_v2_orchestrator_from_ui_config(
    db: CheckpointDatabase,
    ai_cfg: Dict[str, Any],
    *,
    phase: str = "all",
    mock_mode: Optional[bool] = None,
    real_stage1a: bool = False,
    auto_stop: Optional[bool] = None,
    external_managed: Optional[bool] = None,
    log_callback: Optional[Callable[[str], None]] = None,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
) -> V2SequentialBatchOrchestrator:
    """UI AI 설정 딕셔너리로 V2SequentialBatchOrchestrator를 구성합니다."""
    profile_name = str(
        ai_cfg.get("v2_profile") or getattr(settings, "v2_profile", "v2-100k") or "v2-100k"
    ).strip()
    provider_name = str(
        ai_cfg.get("v2_provider") or getattr(settings, "v2_provider", "runpod") or "runpod"
    ).strip().lower()
    commercial_license = bool(
        ai_cfg.get("v2_commercial_license", getattr(settings, "v2_commercial_license", False))
    )
    eff_auto_stop = (
        bool(ai_cfg.get("v2_auto_stop_instance", getattr(settings, "v2_auto_stop_instance", True)))
        if auto_stop is None
        else bool(auto_stop)
    )
    profile = get_v2_profile(profile_name, commercial_license=commercial_license)
    is_single_gpu = any(sp.parallel_mode == "single" for sp in profile.stages.values())
    default_ports: Tuple[int, ...] = (8000,) if is_single_gpu else (8000, 8001)
    provider = build_v2_provider_from_cfg(ai_cfg)
    raw_endpoints = str(
        ai_cfg.get("v2_vllm_endpoints") or getattr(settings, "v2_vllm_endpoints", "") or ""
    ).strip()
    endpoints = None if _is_default_dual_endpoints(raw_endpoints) else _parse_endpoints(raw_endpoints)
    if not endpoints:
        endpoints = provider.resolve_endpoints(ports=default_ports)

    eff_external = (
        (bool(external_managed) or (provider.execution_mode == "remote_tunnel"))
        if external_managed is not None
        else (provider.execution_mode == "remote_tunnel")
    )
    eff_mock = bool(mock_mode) if mock_mode is not None else False
    output_dir = Path(getattr(settings, "dataset_output_dir", "./output_dataset"))
    staging_root = _resolve_staging_root(ai_cfg)

    return V2SequentialBatchOrchestrator(
        db=db,
        profile_name=profile_name,
        provider_name=provider_name,
        endpoints=endpoints,
        external_managed=eff_external,
        commercial_license=commercial_license,
        auto_stop=eff_auto_stop,
        staging_root=staging_root,
        output_dir=output_dir,
        mock_mode=eff_mock,
        real_stage1a=bool(real_stage1a),
        log_callback=log_callback,
        progress_callback=progress_callback,
        default_phase=phase,
        provider=provider,
    )


def get_v2_header_badges_html(ai_cfg: Dict[str, Any]) -> Tuple[str, str]:
    """상단 스튜디오 헤더용 v2 요약 설명과 엔진 배지 HTML을 반환합니다."""
    profile_name = str(
        ai_cfg.get("v2_profile") or getattr(settings, "v2_profile", "v2-100k") or "v2-100k"
    ).strip()
    provider_name = str(
        ai_cfg.get("v2_provider") or getattr(settings, "v2_provider", "runpod") or "runpod"
    ).strip()
    exec_mode = str(
        ai_cfg.get("v2_execution_mode") or getattr(settings, "v2_execution_mode", "on_pod") or "on_pod"
    ).strip()
    commercial = bool(
        ai_cfg.get("v2_commercial_license", getattr(settings, "v2_commercial_license", False))
    )
    try:
        profile = get_v2_profile(profile_name, commercial_license=commercial)
    except (ValueError, RuntimeError):
        profile = get_v2_profile("v2-colab-l4" if "colab" in profile_name.lower() else "v2-100k", commercial_license=commercial)

    s1a = _short_model_name(profile.get_stage("stage1a_layout").repo_id)
    s1b_spec = profile.get_stage("stage1b_grouping")
    s1b = _short_model_name(s1b_spec.repo_id)
    s2a_spec = profile.get_stage("stage2a_draft")
    s2a = _short_model_name(s2a_spec.repo_id)
    s2b_spec = profile.get_stage("stage2b_ocr")
    s2b = _short_model_name(s2b_spec.repo_id)
    s3_spec = profile.get_stage("stage3_verify")
    s3 = _short_model_name(s3_spec.repo_id)

    s1b_par = (
        s1b_spec.parallel_mode.upper()
        .replace("DP2", "DP=2")
        .replace("TP2", "TP=2")
        .replace("SINGLE", "1-GPU")
    )
    s2b_par = (
        s2b_spec.parallel_mode.upper()
        .replace("DP2", "DP=2")
        .replace("TP2", "TP=2")
        .replace("SINGLE", "1-GPU")
    )

    hero_desc = (
        f"[v2 · {profile.name}] {s1a} 레이아웃 · {s1b} ({s1b_par}) SoM 그룹핑 · "
        f"{s2a} + {s2b} ({s2b_par}) 2단 전사 · {s3} 시각 대조 교열"
    )
    comm_badge = (
        '<span class="shadcn-badge badge-success">✓ 상업 라이선스 (HyperCLOVAX)</span>'
        if profile.commercial_safe and "hyperclovax" in s3_spec.repo_id.lower()
        else (
            f'<span class="shadcn-badge badge-success">✓ Apache-2.0 ({html.escape(s3)})</span>'
            if profile.commercial_safe
            else ""
        )
    )
    pills_html = (
        '<span class="ai-status-pulse"></span> '
        f'<span class="shadcn-badge badge-blue">🚀 v2 · {html.escape(profile.name)}</span> '
        f'<span class="shadcn-badge badge-sky">☁️ {html.escape(provider_name)} · {html.escape(exec_mode)}</span> '
        f'<span class="shadcn-badge badge-outline">1A/2A/2B/3: {html.escape(s2b_par)} · 1B: {html.escape(s1b_par)}</span> '
        f'<span class="shadcn-badge badge-outline">OCR: {html.escape(s2a)} → {html.escape(s2b)}</span> '
        f'<span class="shadcn-badge badge-outline">교열: {html.escape(s3)}</span> '
        f"{comm_badge}"
    ).strip()
    return hero_desc, pills_html


def build_v2_sidebar_card_html(ai_cfg: Dict[str, Any], db: CheckpointDatabase) -> str:
    """사이드바 v2 GPU 클러스터 상태 카드와 6단계 Phase 그리드 HTML을 생성합니다."""
    profile_name = str(
        ai_cfg.get("v2_profile") or getattr(settings, "v2_profile", "v2-100k") or "v2-100k"
    ).strip()
    provider_name = str(
        ai_cfg.get("v2_provider") or getattr(settings, "v2_provider", "runpod") or "runpod"
    ).strip()
    exec_mode = str(
        ai_cfg.get("v2_execution_mode") or getattr(settings, "v2_execution_mode", "on_pod") or "on_pod"
    ).strip()
    commercial = bool(
        ai_cfg.get("v2_commercial_license", getattr(settings, "v2_commercial_license", False))
    )
    remote_host = str(
        ai_cfg.get("v2_remote_host") or getattr(settings, "v2_remote_host", "") or ""
    ).strip()
    endpoints_raw = str(
        ai_cfg.get("v2_vllm_endpoints") or getattr(settings, "v2_vllm_endpoints", "") or ""
    ).strip()

    try:
        profile = get_v2_profile(profile_name, commercial_license=commercial)
    except (ValueError, RuntimeError):
        profile = get_v2_profile("v2-colab-l4" if "colab" in profile_name.lower() else "v2-100k", commercial_license=commercial)

    s1a = _short_model_name(profile.get_stage("stage1a_layout").repo_id)
    s1b_spec = profile.get_stage("stage1b_grouping")
    s1b = _short_model_name(s1b_spec.repo_id)
    s2a = _short_model_name(profile.get_stage("stage2a_draft").repo_id)
    s2b = _short_model_name(profile.get_stage("stage2b_ocr").repo_id)
    s3 = _short_model_name(profile.get_stage("stage3_verify").repo_id)

    pstats = (
        db.get_v2_phase_stats()
        if hasattr(db, "get_v2_phase_stats")
        else {
            "pending": 0,
            "stage1a_done": 0,
            "stage1b_done": 0,
            "stage2a_done": 0,
            "stage2b_done": 0,
            "completed": 0,
        }
    )

    host_badge = (
        f'<span class="shadcn-badge badge-sky">🌐 {html.escape(remote_host)}</span>'
        if remote_host
        else f'<span class="shadcn-badge badge-secondary">🖥️ {html.escape(provider_name)}</span>'
    )
    is_single_gpu_prof = any(sp.parallel_mode == "single" for sp in profile.stages.values())
    if _is_default_dual_endpoints(endpoints_raw):
        ep_cnt = len(
            build_v2_provider_from_cfg(ai_cfg).resolve_endpoints(
                ports=(8000,) if is_single_gpu_prof else (8000, 8001)
            )
        )
    else:
        ep_cnt = len(_parse_endpoints(endpoints_raw) or [])
    s1b_par = (
        s1b_spec.parallel_mode.upper()
        .replace("DP2", "DP=2")
        .replace("TP2", "TP=2")
        .replace("SINGLE", "1-GPU(24G)")
    )

    return f"""
    <div class="sidebar-section-card">
        <div class="sidebar-section-title">
            <span>🚀 v2 GPU 클러스터</span>
            {host_badge}
        </div>
        <div class="sidebar-kv-row">
            <span class="sidebar-kv-label">프로파일</span>
            <span class="sidebar-kv-val">{html.escape(profile.name)} ({html.escape(exec_mode)})</span>
        </div>
        <div class="sidebar-kv-row">
            <span class="sidebar-kv-label">1A 레이아웃</span>
            <span class="sidebar-kv-val">{html.escape(s1a)}</span>
        </div>
        <div class="sidebar-kv-row">
            <span class="sidebar-kv-label">1B 그룹핑</span>
            <span class="sidebar-kv-val">{html.escape(s1b)} ({html.escape(s1b_par)})</span>
        </div>
        <div class="sidebar-kv-row">
            <span class="sidebar-kv-label">2A → 2B OCR</span>
            <span class="sidebar-kv-val">{html.escape(s2a)} → {html.escape(s2b)}</span>
        </div>
        <div class="sidebar-kv-row">
            <span class="sidebar-kv-label">3단계 교열</span>
            <span class="sidebar-kv-val">{html.escape(s3)}</span>
        </div>
        <div class="sidebar-kv-row">
            <span class="sidebar-kv-label">엔드포인트</span>
            <span class="sidebar-kv-val">{ep_cnt}개 설정됨</span>
        </div>
    </div>
    <div class="sidebar-section-card">
        <div class="sidebar-section-title">
            <span>⚙️ v2 5-Phase 현황</span>
            <span class="shadcn-badge badge-outline">순차 배치</span>
        </div>
        <div class="sidebar-stat-grid" style="grid-template-columns: repeat(3, 1fr);">
            <div class="sidebar-stat-item">
                <div class="sidebar-stat-label">대기</div>
                <div class="sidebar-stat-num" style="color:#b45309;">{int(pstats.get('pending', 0)):,}</div>
            </div>
            <div class="sidebar-stat-item">
                <div class="sidebar-stat-label">1-A</div>
                <div class="sidebar-stat-num" style="color:#0369a1;">{int(pstats.get('stage1a_done', 0)):,}</div>
            </div>
            <div class="sidebar-stat-item">
                <div class="sidebar-stat-label">1-B</div>
                <div class="sidebar-stat-num" style="color:#0369a1;">{int(pstats.get('stage1b_done', 0)):,}</div>
            </div>
            <div class="sidebar-stat-item">
                <div class="sidebar-stat-label">2-A</div>
                <div class="sidebar-stat-num" style="color:#2563eb;">{int(pstats.get('stage2a_done', 0)):,}</div>
            </div>
            <div class="sidebar-stat-item">
                <div class="sidebar-stat-label">2-B</div>
                <div class="sidebar-stat-num" style="color:#2563eb;">{int(pstats.get('stage2b_done', 0)):,}</div>
            </div>
            <div class="sidebar-stat-item">
                <div class="sidebar-stat-label">완료</div>
                <div class="sidebar-stat-num" style="color:#047857;">{int(pstats.get('completed', 0)):,}</div>
            </div>
        </div>
    </div>
    """


def render_v2_sidebar_card(ai_cfg: Dict[str, Any], db: CheckpointDatabase) -> None:
    """사이드바에 v2 원격 GPU 클러스터 상태 및 6단계 Phase 통계를 렌더링합니다."""
    st.markdown(build_v2_sidebar_card_html(ai_cfg, db), unsafe_allow_html=True)
    st.caption(
        "💡 v2 프로파일·공급자·SSH 설정은 상단 **[⚙️ AI 모델 · 설정]** 탭에서 변경할 수 있어요."
    )


def render_v2_batch_control_and_remote_center(
    db: CheckpointDatabase,
    ai_cfg: Dict[str, Any],
    batch_mgr: Any,
) -> None:
    """Tab 2용 v2 5-Phase 순차 배치 실행 제어 및 원격 GPU 서버·스토리지 동기화 센터를 렌더링합니다."""
    pstats = (
        db.get_v2_phase_stats()
        if hasattr(db, "get_v2_phase_stats")
        else {
            "pending": 0,
            "stage1a_done": 0,
            "stage1b_done": 0,
            "stage2a_done": 0,
            "stage2b_done": 0,
            "completed": 0,
        }
    )
    total_v2 = sum(int(v) for v in pstats.values())
    done_v2 = int(pstats.get("completed", 0))
    pct_v2 = (done_v2 / total_v2) if total_v2 > 0 else 0.0

    st.markdown("##### 🧬 v2 5-Phase 순차 GPU 파이프라인 진행 현황")
    pc1, pc2, pc3, pc4, pc5, pc6 = st.columns(6)
    pc1.metric("대기 (pending)", f"{int(pstats.get('pending', 0)):,}")
    pc2.metric("1-A 완료", f"{int(pstats.get('stage1a_done', 0)):,}")
    pc3.metric("1-B 완료", f"{int(pstats.get('stage1b_done', 0)):,}")
    pc4.metric("2-A 완료", f"{int(pstats.get('stage2a_done', 0)):,}")
    pc5.metric("2-B 완료", f"{int(pstats.get('stage2b_done', 0)):,}")
    pc6.metric("3 최종 완료", f"{done_v2:,}")
    st.progress(
        pct_v2,
        text=f"v2 5-Phase 아카이빙 완료율: {pct_v2 * 100:.1f}% ({done_v2:,}/{total_v2:,} 지면)",
    )

    st.markdown("---")
    st.markdown("##### 🚀 v2 순차 GPU 배치 작업 실행 및 제어")

    phase_labels = {
        "all": "all (1A→1B→2A→2B→3 전체 순차)",
        "1a": "1a (PP-DocLayoutV3 + 시각자산 보정)",
        "1b": "1b (SoM 기사 그룹핑 · 크롭)",
        "2a": "2a (PaddleOCR-VL-1.6 1차 초안)",
        "2b": "2b (Qwen3.8-27B 정밀 전사)",
        "3": "3 (EXAONE / HyperCLOVAX 시각 교열)",
    }

    if hasattr(batch_mgr, "snapshot"):
        snap = batch_mgr.snapshot()
        is_batch_active = bool(snap.get("is_running", False))
    else:
        is_batch_active = bool(getattr(batch_mgr, "is_running", False))

    b_c1, b_c2, b_c3, b_c4 = st.columns([1.4, 0.9, 1.5, 0.9])
    with b_c1:
        sel_phase = st.selectbox(
            "실행할 v2 단계 (Phase)",
            options=list(V2_PHASE_CHOICES),
            index=0,
            format_func=lambda p: phase_labels.get(p, p),
            key="sb_v2_batch_phase",
        )
    with b_c2:
        sel_batch_n = st.selectbox(
            "배치 처리 수량",
            options=[1, 2, 3, 5, 10, 25, 50, 100, 500, 4000],
            index=3,
            key="sb_v2_batch_limit",
        )

    provider_name = str(
        ai_cfg.get("v2_provider") or getattr(settings, "v2_provider", "runpod") or "runpod"
    ).strip().lower()
    exec_mode = str(
        ai_cfg.get("v2_execution_mode") or getattr(settings, "v2_execution_mode", "on_pod") or "on_pod"
    ).strip().lower()

    o_c1, o_c2, o_c3, o_c4 = st.columns(4)
    with o_c1:
        sel_real_1a = st.checkbox(
            "PP-DocLayoutV3 실제 검출 (Mock 시)",
            value=False,
            key="chk_v2_real_stage1a",
            help="Mock 시뮬레이션 모드에서도 1단계 레이아웃 검출은 실제 PP-DocLayoutV3/괘선 분석을 실행합니다.",
        )
    with o_c2:
        sel_mock = st.checkbox(
            "🧪 Mock 시뮬레이션 모드",
            value=(provider_name == "local"),
            key="chk_v2_mock_mode",
        )
    with o_c3:
        sel_auto_stop = st.checkbox(
            "🛑 완료 후 GPU 자동 중지",
            value=bool(ai_cfg.get("v2_auto_stop_instance", getattr(settings, "v2_auto_stop_instance", True))),
            key="chk_v2_auto_stop",
        )
    with o_c4:
        if exec_mode == "remote_tunnel" and st.session_state.get("chk_v2_external_managed") is False:
            st.session_state.pop("chk_v2_external_managed", None)
        sel_ext_managed = st.checkbox(
            "외부 기동 vLLM 사용",
            value=(exec_mode == "remote_tunnel"),
            key="chk_v2_external_managed",
            disabled=(exec_mode == "remote_tunnel"),
            help="remote_tunnel 모드에서는 원격 데몬/SSH 터널 엔드포인트를 항상 외부 기동으로 제어합니다.",
        )

    with b_c3:
        st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
        if st.button(
            "▶️ v2 GPU 배치 시작하기",
            type="primary",
            width="stretch",
            key="btn_v2_start_batch",
            disabled=is_batch_active,
        ):
            append_log_cb = getattr(batch_mgr, "append_log", None)
            upd_prog_cb = getattr(batch_mgr, "update_progress", None)
            orch = build_v2_orchestrator_from_ui_config(
                db,
                ai_cfg,
                phase=sel_phase,
                mock_mode=sel_mock,
                real_stage1a=sel_real_1a,
                auto_stop=sel_auto_stop,
                external_managed=(sel_ext_managed or exec_mode == "remote_tunnel"),
                log_callback=append_log_cb,
                progress_callback=upd_prog_cb,
            )
            batch_mgr.start(
                orchestrator=orch,
                limit=sel_batch_n,
                auto_dedup=True,
                auto_merge_continuity=True,
            )
            if callable(append_log_cb):
                append_log_cb(
                    f"🚀 v2 순차 배치를 시작합니다 (phase={sel_phase}, limit={sel_batch_n}, mock={sel_mock})."
                )
            st.rerun()

    with b_c4:
        st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
        if st.button(
            "⏹️ 배치 중지",
            width="stretch",
            key="btn_v2_stop_batch",
            disabled=not is_batch_active,
        ):
            if batch_mgr.request_stop():
                st.toast("안전 중지 요청을 전송했습니다. 현재 작업 저장 후 중단됩니다.", icon="⏹️")
            st.rerun()

    st.markdown("---")
    with st.expander("🖥️ 원격 GPU 서버 제어 · 스토리지 동기화 센터", expanded=True):
        s_opt1, s_opt2 = st.columns([2, 1])
        with s_opt1:
            mirror_dir_str = st.text_input(
                "로컬 미러 동기화 디렉토리 (선택 · SSH 미사용 로컬 검증용 mirror_dir)",
                value="",
                placeholder="비우면 설정된 SSH 원격 호스트로 동기화",
                key="txt_v2_mirror_dir",
            )
        with s_opt2:
            st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
            sync_dry_run = st.checkbox(
                "Dry-Run (전송/중지 미리보기)",
                value=False,
                key="chk_v2_sync_dry_run",
            )

        provider = build_v2_provider_from_cfg(ai_cfg)
        mirror_path = Path(mirror_dir_str.strip()) if mirror_dir_str.strip() else None
        sync_client = build_v2_storage_sync_from_cfg(
            ai_cfg,
            provider=provider,
            local_mirror_dir=mirror_path,
        )

        r_c1, r_c2, r_c3, r_c4 = st.columns(4)
        with r_c1:
            if st.button("🩺 GPU 서버 프리플라이트 점검", width="stretch", key="btn_v2_preflight"):
                try:
                    report = _run_async_sync(provider.preflight_check())
                    st.session_state["v2_last_preflight"] = report
                    st.session_state.pop("v2_last_preflight_err", None)
                except Exception as exc:
                    st.session_state["v2_last_preflight_err"] = str(exc)

        with r_c2:
            if st.button("📤 입력 데이터 원격 Push", width="stretch", key="btn_v2_push"):
                try:
                    res = sync_client.push_to_remote(dry_run=bool(sync_dry_run))
                    st.session_state["v2_last_sync_result"] = res.model_dump()
                    st.session_state.pop("v2_last_sync_err", None)
                except Exception as exc:
                    st.session_state["v2_last_sync_err"] = str(exc)

        with r_c3:
            if st.button("📥 원격 산출물 · DB Pull", width="stretch", key="btn_v2_pull"):
                try:
                    res = sync_client.pull_from_remote(dry_run=bool(sync_dry_run))
                    st.session_state["v2_last_sync_result"] = res.model_dump()
                    st.session_state.pop("v2_last_sync_err", None)
                except Exception as exc:
                    st.session_state["v2_last_sync_err"] = str(exc)

        with r_c4:
            if st.button("🧹 완료 지면 임시 크롭(.v2_staging) 정리", width="stretch", key="btn_v2_cleanup_staging"):
                try:
                    st_root = _resolve_staging_root(ai_cfg)
                    comp_ids = _resolve_completed_staging_targets(db)
                    c_stats = sync_client.cleanup_completed_staging(st_root, comp_ids)
                    st.session_state["v2_last_cleanup_result"] = c_stats
                    st.session_state.pop("v2_last_cleanup_err", None)
                except Exception as exc:
                    st.session_state["v2_last_cleanup_err"] = str(exc)

        sp_c1, sp_c2 = st.columns([2, 1])
        with sp_c1:
            confirm_stop = st.checkbox(
                "원격 GPU 인스턴스를 즉시 중지(과금 중단)함을 확인합니다.",
                value=False,
                key="chk_v2_confirm_stop_pod",
            )
        with sp_c2:
            if st.button("🛑 원격 GPU 인스턴스 즉시 중지", width="stretch", key="btn_v2_stop_pod"):
                if not confirm_stop:
                    st.warning("⚠️ 인스턴스를 중지하려면 왼쪽 확인 체크박스를 먼저 선택하세요.")
                else:
                    try:
                        stopped, msg = _run_async_sync(
                            provider.auto_stop_instance(dry_run=bool(sync_dry_run))
                        )
                        st.session_state["v2_last_stop_pod_result"] = {
                            "stopped": stopped,
                            "message": msg,
                        }
                    except Exception as exc:
                        st.session_state["v2_last_stop_pod_result"] = {
                            "stopped": False,
                            "message": str(exc),
                        }

        # 점검/동기화/정리/중지 결과 요약 표시
        if st.session_state.get("v2_last_preflight_err"):
            st.error(f"프리플라이트 점검 오류: {st.session_state['v2_last_preflight_err']}")
        elif st.session_state.get("v2_last_preflight") is not None:
            rep = st.session_state["v2_last_preflight"]
            gpu_summary = (
                ", ".join(
                    f"{g} ({v:,} MB free)"
                    for g, v in zip(rep.gpus, rep.free_vram_mb or [0] * len(rep.gpus))
                )
                or "GPU 미감지"
            )
            msg = (
                f"**프리플라이트 ({rep.provider})**: ok={rep.ok} | GPU={rep.gpu_count} ({gpu_summary}) | "
                f"디스크 여유={rep.disk_free_gb:.1f} GB | 엔드포인트={', '.join(rep.endpoints) or '-'}"
            )
            if rep.ok:
                st.success(msg)
            else:
                st.error(msg)
            for w in rep.warnings:
                st.warning(f"⚠️ {w}")
            for err in rep.errors:
                st.error(f"❌ {err}")

        if st.session_state.get("v2_last_sync_err"):
            st.error(f"스토리지 동기화 오류: {st.session_state['v2_last_sync_err']}")
        elif st.session_state.get("v2_last_sync_result"):
            sr = st.session_state["v2_last_sync_result"]
            mb = float(sr.get("bytes_transferred", 0)) / (1024.0 * 1024.0)
            st.info(
                f"📦 **{sr.get('direction', '').upper()} 완료**: 전송 파일 {sr.get('files_transferred', 0)}건 "
                f"({mb:.2f} MB) | DB 동기화={sr.get('db_synced')} | 소요={float(sr.get('duration_sec', 0.0)):.2f}s"
            )
            for w in sr.get("warnings") or []:
                st.warning(f"⚠️ {w}")

        if st.session_state.get("v2_last_cleanup_err"):
            st.error(f"스테이징 정리 오류: {st.session_state['v2_last_cleanup_err']}")
        elif st.session_state.get("v2_last_cleanup_result"):
            cr = st.session_state["v2_last_cleanup_result"]
            freed_mb = float(cr.get("bytes_freed", 0)) / (1024.0 * 1024.0)
            st.success(
                f"🧹 **스테이징 크롭 정리 완료**: 정리 페이지 {cr.get('pages_cleaned', 0)}건 | "
                f"삭제 파일 {cr.get('files_removed', 0)}개 | 절감 {freed_mb:.2f} MB"
            )

        if st.session_state.get("v2_last_stop_pod_result"):
            sp_res = st.session_state["v2_last_stop_pod_result"]
            if sp_res.get("stopped"):
                st.success(f"🛑 {sp_res.get('message')}")
            else:
                st.error(f"❌ {sp_res.get('message')}")

        with st.expander("🔗 SSH 터널 명령어 보기 (remote_tunnel 모드용)", expanded=False):
            r_host = str(ai_cfg.get("v2_remote_host") or getattr(settings, "v2_remote_host", "") or "").strip()
            r_port = int(ai_cfg.get("v2_remote_port") or getattr(settings, "v2_remote_port", 22) or 22)
            r_user = str(ai_cfg.get("v2_remote_user") or getattr(settings, "v2_remote_user", "root") or "root").strip()
            r_key = str(ai_cfg.get("v2_remote_ssh_key") or getattr(settings, "v2_remote_ssh_key", "") or "").strip() or None
            if r_host:
                tunnel_cmd = build_ssh_tunnel_command(
                    remote_host=r_host,
                    remote_port=r_port,
                    remote_user=r_user,
                    ssh_key_path=r_key,
                )
                st.code(" ".join(tunnel_cmd), language="bash")
            else:
                st.caption("원격 SSH 호스트(V2_REMOTE_HOST)가 아직 설정되지 않았습니다. 아래 형식을 참고하세요:")
                sample_cmd = build_ssh_tunnel_command(
                    remote_host="<REMOTE_HOST>",
                    remote_port=r_port,
                    remote_user=r_user,
                    ssh_key_path=r_key,
                )
                st.code(" ".join(sample_cmd), language="bash")


def find_v2_staging_dir_for_task(
    curr_task: Any,
    staging_root: Optional[Path] = None,
) -> Optional[Path]:
    """TaskRecord의 v2 스테이징 디렉토리를 직접 경로 및 정제+해시 폴백으로 탐색합니다."""
    if curr_task is None:
        return None

    raw_st = (
        curr_task.get("v2_staging_dir")
        if isinstance(curr_task, dict)
        else getattr(curr_task, "v2_staging_dir", None)
    )
    if raw_st:
        for cand_str in (str(raw_st), str(raw_st).replace("\\", "/")):
            p = Path(cand_str)
            if p.is_dir():
                return p

    tid = (
        curr_task.get("task_id")
        if isinstance(curr_task, dict)
        else getattr(curr_task, "task_id", None)
    )
    if not tid:
        return None

    root = (
        Path(staging_root)
        if staging_root is not None
        else Path(
            getattr(
                settings,
                "v2_staging_dir",
                Path(getattr(settings, "dataset_output_dir", "./output_dataset")) / ".v2_staging",
            )
        )
    )
    tid_str = str(tid).strip()
    safe = sanitize_filename(tid_str, max_len=70)

    candidates: List[Path] = []
    if len(tid_str) > 70 or safe != tid_str:
        digest = hashlib.sha1(tid_str.encode("utf-8")).hexdigest()[:8]
        candidates.append(root / f"{safe}_{digest}")
    candidates.append(root / safe)
    candidates.append(root / tid_str)
    if raw_st:
        candidates.append(root / Path(str(raw_st).replace("\\", "/")).name)

    for cand in candidates:
        if cand.is_dir():
            return cand
    return None


def _extract_article_text_from_json(
    json_path: Path,
    art_id: str,
    art_idx: int,
) -> Optional[Tuple[str, str]]:
    if not json_path.is_file():
        return None
    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
        arts = data.get("articles") or []
        match = next((a for a in arts if str(a.get("id") or "") == art_id), None)
        if match is None and 0 <= art_idx < len(arts):
            match = arts[art_idx]
        if match is not None:
            return str(match.get("headline") or ""), str(match.get("body_text") or "")
    except Exception:
        return None
    return None


def render_v2_qa_staging_inspector(
    curr_task: Any,
    out_dir: Path,
    meta_d: Dict[str, Any],
    sel_art_idx: int,
) -> None:
    """Tab 3 QA용: Stage 1A/1B 지표, SoM 오버레이, 선택 기사 크롭 타일, 3단계 텍스트 Diff를 렌더링합니다."""
    st_dir = find_v2_staging_dir_for_task(curr_task)
    out_dir_p = Path(out_dir)
    som_candidates = [
        p
        for p in (
            (st_dir / "som_overlay.jpg") if st_dir is not None else None,
            out_dir_p / "som_overlay.jpg",
        )
        if p is not None and p.is_file()
    ]
    if st_dir is None and not som_candidates:
        return

    with st.expander(
        "🔬 v2 파이프라인 스테이징 정밀 인스펙터 (Stage 1A/1B · 크롭 타일 · 3단계 텍스트 비교)",
        expanded=True,
    ):
        # 1. Stage 1-A / 1-B 메트릭 & SoM 오버레이
        s1a_data: Dict[str, Any] = {}
        if st_dir is not None and (st_dir / "stage1a.json").is_file():
            try:
                s1a_data = json.loads((st_dir / "stage1a.json").read_text(encoding="utf-8"))
            except Exception:
                s1a_data = {}

        s1b_data: Dict[str, Any] = {}
        if st_dir is not None and (st_dir / "stage1b_layout.json").is_file():
            try:
                s1b_data = json.loads((st_dir / "stage1b_layout.json").read_text(encoding="utf-8"))
            except Exception:
                s1b_data = {}

        if s1a_data or s1b_data:
            rules = s1a_data.get("rule_lines") or {}
            h_cnt = len(rules.get("horizontal_lines") or [])
            v_cnt = len(rules.get("vertical_lines") or [])
            box_cnt = len(rules.get("enclosed_boxes") or [])
            blk_cnt = len(s1a_data.get("blocks") or [])
            art_cnt = len(s1b_data.get("articles") or meta_d.get("articles") or [])
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("1-A 블록 수", f"{blk_cnt}")
            m2.metric("검출 괘선 (수평/수직)", f"{h_cnt} / {v_cnt}")
            m3.metric("폐쇄 테두리 박스", f"{box_cnt}")
            m4.metric("1-B 그룹 기사 수", f"{art_cnt}")

        if som_candidates:
            if st.checkbox(
                "🗺️ Stage 1-B SoM 번호 오버레이 미리보기",
                value=False,
                key=f"chk_v2_som_prev_{out_dir_p.name}",
            ):
                _show_image(str(som_candidates[0]), caption="Stage 1-B Set-of-Mark (SoM) 번호 오버레이")

        # 2. 선택 기사 고해상도 크롭 타일
        arts = meta_d.get("articles") or []
        if not arts or sel_art_idx < 0 or sel_art_idx >= len(arts):
            return

        target_art = arts[sel_art_idx]
        art_id = str(target_art.get("id") or f"art_{sel_art_idx + 1:02d}")

        st.markdown(f"**🖼️ 선택 기사(`{art_id}`) 고해상도 Stage-2 입력 크롭 타일**")
        crop_paths: List[Path] = []
        if st_dir is not None and (st_dir / "crops_manifest.json").is_file():
            art_crops, _, _ = load_normalized_crops_manifest(st_dir)
            for entry in art_crops.get(art_id, []):
                cp = resolve_crop_image_path(str(entry.get("path", "")), st_dir)
                if cp is not None:
                    crop_paths.append(cp)

        if crop_paths:
            shown_crops = crop_paths[:4]
            crop_cols = st.columns(len(shown_crops))
            for idx_c, cp in enumerate(shown_crops):
                with crop_cols[idx_c]:
                    _show_image(str(cp), caption=f"{cp.name} (타일 {idx_c + 1})")
            if len(crop_paths) > 4:
                st.caption(f"외 {len(crop_paths) - 4}개 크롭 타일 더 있음")
        else:
            st.caption("ℹ️ 임시 크롭 이미지가 아직 없거나 디스크 절약을 위해 정리되었습니다.")

        # 3. 3단계 텍스트 비교 (Stage 2-A 초안 vs Stage 2-B 정밀 전사 vs Stage 3 최종 교열본)
        st.markdown("**🔀 3단계 OCR 전사·교열 텍스트 비교 (2-A 초안 → 2-B 정밀 → Stage 3 최종)**")
        s2a_text = ""
        if st_dir is not None and (st_dir / "stage2a_draft.json").is_file():
            try:
                manifest = Stage2ADraftManifest.model_validate_json(
                    (st_dir / "stage2a_draft.json").read_text(encoding="utf-8")
                )
                s2a_text = manifest.get_draft_text("article", art_id)
            except Exception:
                s2a_text = ""

        s2b_pair = (
            _extract_article_text_from_json(st_dir / "stage2b_page_result.json", art_id, sel_art_idx)
            if st_dir is not None
            else None
        )
        if s2b_pair is None:
            s2b_pair = _extract_article_text_from_json(
                out_dir_p / "page_meta_raw.json", art_id, sel_art_idx
            )
        s2b_text = f"{s2b_pair[0]}\n{s2b_pair[1]}".strip() if s2b_pair else ""

        s3_hl = str(target_art.get("headline") or "")
        s3_body = str(target_art.get("body_text") or "")
        s3_text = f"{s3_hl}\n{s3_body}".strip()

        t_c1, t_c2, t_c3 = st.columns(3)
        with t_c1:
            st.caption(f"Stage 2-A PaddleOCR-VL-1.6 초안 ({len(s2a_text):,}자)")
            st.text_area(
                "Stage 2-A 초안",
                value=s2a_text or "(기록 없음)",
                height=170,
                disabled=True,
                key=f"v2_qa_s2a_{out_dir_p.name}_{art_id}",
                label_visibility="collapsed",
            )
        with t_c2:
            st.caption(f"Stage 2-B Qwen3.8-27B 정밀 전사 ({len(s2b_text):,}자)")
            st.text_area(
                "Stage 2-B 정밀 전사",
                value=s2b_text or "(기록 없음)",
                height=170,
                disabled=True,
                key=f"v2_qa_s2b_{out_dir_p.name}_{art_id}",
                label_visibility="collapsed",
            )
        with t_c3:
            st.caption(f"Stage 3 최종 교열본 ({len(s3_text):,}자)")
            st.text_area(
                "Stage 3 최종 교열본",
                value=s3_text or "(기록 없음)",
                height=170,
                disabled=True,
                key=f"v2_qa_s3_{out_dir_p.name}_{art_id}",
                label_visibility="collapsed",
            )

        if s2b_text and s3_text and s2b_text != s3_text:
            st.caption("Stage 2-B → Stage 3 변경 Diff:")
            st.markdown(_render_diff_html(s2b_text, s3_text), unsafe_allow_html=True)
        elif s2a_text and s2b_text and s2a_text != s2b_text:
            st.caption("Stage 2-A → Stage 2-B 보정 Diff:")
            st.markdown(_render_diff_html(s2a_text, s2b_text), unsafe_allow_html=True)


def render_v2_phase_management_section(
    db: CheckpointDatabase,
    ai_cfg: Dict[str, Any],
) -> None:
    """Tab 6용: v2 단계(v2_phase) 일괄 재설정 폼 및 .v2_staging 캐시 정리 버튼을 렌더링합니다."""
    st.markdown("---")
    st.markdown("##### 🧬 v2 파이프라인 단계(v2_phase) 일괄 재설정 · 스테이징 관리")

    if "v2_phase_manage_msg" in st.session_state:
        st.success(st.session_state.pop("v2_phase_manage_msg"))

    pstats = (
        db.get_v2_phase_stats()
        if hasattr(db, "get_v2_phase_stats")
        else {
            "pending": 0,
            "stage1a_done": 0,
            "stage1b_done": 0,
            "stage2a_done": 0,
            "stage2b_done": 0,
            "completed": 0,
        }
    )
    st.caption(
        "현재 v2 단계 분포 — "
        + " | ".join(f"{k}: {int(v):,}건" for k, v in pstats.items())
    )

    valid_phase_states = [
        "pending",
        "stage1a_done",
        "stage1b_done",
        "stage2a_done",
        "stage2b_done",
        "completed",
    ]
    from_options = ["all", *reversed(valid_phase_states)]

    with st.form("form_v2_bulk_phase_reset"):
        f_c1, f_c2 = st.columns(2)
        with f_c1:
            from_phase = st.selectbox(
                "변경 전 v2 단계 (From)",
                options=from_options,
                index=0,
                key="sb_v2_reset_from_phase",
            )
        with f_c2:
            to_phase = st.selectbox(
                "목표 v2 단계 (To)",
                options=valid_phase_states,
                index=0,
                key="sb_v2_reset_to_phase",
            )

        do_reset = st.form_submit_button(
            "🔄 v2 단계(v2_phase) 일괄 재설정 실행",
            width="stretch",
            key="btn_v2_bulk_phase_reset",
        )
        if do_reset:
            updated_cnt = db.reset_v2_phase(from_phase=from_phase, to_phase=to_phase)
            msg = f"v2 단계 일괄 재설정 완료: {updated_cnt}건이 '{to_phase}' 상태로 전환되었습니다."
            st.session_state["v2_phase_manage_msg"] = msg
            st.session_state["manage_toast"] = msg
            st.toast(msg, icon="🔄")
            st.rerun()

    st_root = _resolve_staging_root(ai_cfg)
    c_m1, c_m2 = st.columns([3, 1.3])
    with c_m1:
        st.caption(
            f"완료된 지면의 대용량 임시 크롭(`.v2_staging` 내 `crops/`)을 정리해 디스크를 확보합니다. "
            f"(경로: `{st_root}` · `stage1b_layout.json` 및 `stage2b_page_result.json`은 보존)"
        )
    with c_m2:
        if st.button(
            "🧹 완료 지면 .v2_staging 캐시 정리",
            width="stretch",
            key="btn_v2_manage_cleanup",
        ):
            sync_client = build_v2_storage_sync_from_cfg(ai_cfg)
            comp_ids = _resolve_completed_staging_targets(db)
            c_stats = sync_client.cleanup_completed_staging(st_root, comp_ids)
            freed_mb = float(c_stats.get("bytes_freed", 0)) / (1024.0 * 1024.0)
            msg = (
                f"스테이징 캐시 정리 완료: {c_stats.get('pages_cleaned', 0)}건 "
                f"({c_stats.get('files_removed', 0)}개 파일, {freed_mb:.2f} MB 확보)"
            )
            st.session_state["v2_phase_manage_msg"] = msg
            st.session_state["manage_toast"] = msg
            st.toast(msg, icon="🧹")
            st.rerun()


__all__ = [
    "build_v2_orchestrator_from_ui_config",
    "build_v2_provider_from_cfg",
    "build_v2_sidebar_card_html",
    "build_v2_storage_sync_from_cfg",
    "find_v2_staging_dir_for_task",
    "get_v2_header_badges_html",
    "render_v2_batch_control_and_remote_center",
    "render_v2_phase_management_section",
    "render_v2_qa_staging_inspector",
    "render_v2_sidebar_card",
]
