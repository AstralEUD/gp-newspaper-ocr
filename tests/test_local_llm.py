import json
import os
from pathlib import Path

import httpx
import pytest
from PIL import Image

from gp_newspaper_ocr import launcher
from gp_newspaper_ocr.config import DEFAULT_LOCAL_LLM_MODEL, settings
from gp_newspaper_ocr.engine.gemini_client import GeminiVisionEngine
from gp_newspaper_ocr.engine.local_llm import (
    LocalLLMHealth,
    LocalLLMUnavailableError,
    check_local_llm_health,
    is_local_connection_error,
    is_local_model,
    parse_local_model_id,
)
from gp_newspaper_ocr.engine.verifier import (
    AITextVerifier,
    LOCAL_PATCH_SYSTEM_PROMPT,
    PageVerificationSummary,
    is_exaone_model,
)
from gp_newspaper_ocr.models.schemas import Article, PageLayoutResult
from gp_newspaper_ocr.orchestrator.batch_runner import BatchOrchestrator
from gp_newspaper_ocr.orchestrator.db import CheckpointDatabase


# ----------------------------------------------------------------------
# local_llm 유틸
# ----------------------------------------------------------------------
def test_local_model_detection_and_tag_preserved():
    assert DEFAULT_LOCAL_LLM_MODEL == "ollama/gemma4:12b-it-qat"
    assert is_local_model("ollama/gemma4:12b-it-qat") is True
    assert is_local_model("k-exaone_v2.5") is False
    assert is_exaone_model("ollama/qwen2.5:7b") is True  # 로컬은 OpenAI 호환 경로 사용
    assert parse_local_model_id("ollama/gemma4:12b-it-qat") == "gemma4:12b-it-qat"
    assert is_local_connection_error(httpx.ConnectError("refused")) is True
    assert is_local_connection_error(httpx.ReadTimeout("slow")) is False


def test_check_local_llm_health_reports_model_and_context():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "gemma4:12b-it-qat"}]})
        if request.url.path == "/api/ps":
            return httpx.Response(200, json={"models": [{"name": "gemma4:12b-it-qat", "context_length": 12288}]})
        return httpx.Response(404)

    h = check_local_llm_health(
        "ollama/gemma4:12b-it-qat",
        base_url="http://127.0.0.1:11500/v1",
        transport=httpx.MockTransport(handler),
    )
    assert h.ok and h.model_present and h.loaded_context == 12288

    missing = check_local_llm_health(
        "ollama/other:1b",
        base_url="http://127.0.0.1:11500/v1",
        transport=httpx.MockTransport(handler),
    )
    assert missing.ok and not missing.model_present

    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    down = check_local_llm_health(
        "ollama/gemma4:12b-it-qat",
        base_url="http://127.0.0.1:11500/v1",
        transport=httpx.MockTransport(refuse),
    )
    assert down.ok is False and "ConnectError" in (down.error or "")


# ----------------------------------------------------------------------
# 로컬 provider 검증기
# ----------------------------------------------------------------------
def _page():
    return PageLayoutResult(
        issue_date="1988-05-15",
        page_num=1,
        articles=[Article(id="art_01", headline="대학 심포지엄", body_text="대합의 미래를 논의하였다.")],
    )


@pytest.mark.anyio
async def test_local_verifier_needs_no_key_keeps_tag_and_omits_reasoning_effort(monkeypatch):
    captured = []

    class FakeResponse:
        status_code = 200
        headers = {}

        def __init__(self, payload):
            self._payload = payload
            self.text = json.dumps(payload, ensure_ascii=False)

        def json(self):
            return self._payload

        def raise_for_status(self):
            return None

    class FakeAsyncClient:
        def __init__(self, *a, **k):
            self.is_closed = False

        async def post(self, url, headers=None, json=None):
            captured.append((url, headers, json))
            body = {
                "page_id": "1988-05-15_p1",
                "total_articles": 1,
                "corrected_articles_count": 0,
                "total_corrections": 0,
                "articles_reports": [
                    {
                        "article_id": "art_01",
                        "verified_headline": "대학 심포지엄",
                        "verified_body_text": "대합의 미래를 논의하였다.",
                        "has_corrections": False,
                        "corrections": [],
                        "confidence_score": 0.9,
                    }
                ],
            }
            return FakeResponse(
                {
                    "choices": [{"message": {"content": __import__("json").dumps(body, ensure_ascii=False)}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                }
            )

        async def aclose(self):
            self.is_closed = True

    monkeypatch.setattr("gp_newspaper_ocr.engine.verifier.httpx.AsyncClient", FakeAsyncClient)
    verifier = AITextVerifier(model_name="ollama/exaone3.5:7.8b", exaone_api_key="")
    assert verifier.is_local and verifier.provider == "exaone"
    assert verifier.exaone_min_interval_sec == 0.0

    await verifier.verify_page_articles_batch_async(_page())
    assert captured, "로컬 서버로 요청이 전송되어야 함"
    url, headers, payload = captured[0]
    assert url.startswith(settings.local_llm_base_url.rstrip("/"))
    assert payload["model"] == "exaone3.5:7.8b"
    assert "reasoning_effort" not in payload
    assert payload["messages"][0]["content"] == LOCAL_PATCH_SYSTEM_PROMPT
    assert headers["Authorization"].startswith("Bearer ")
    gemma_payload = AITextVerifier(model_name="ollama/gemma4:12b-it-qat")._build_exaone_payload(
        "sys", "usr", max_tokens=1024
    )
    assert gemma_payload["reasoning_effort"] == "none"
    stream_payload = verifier._build_exaone_payload("sys", "usr", max_tokens=1024, stream=True)
    assert stream_payload.get("stream_options") == {"include_usage": True}
    cloud_payload = AITextVerifier(model_name="k-exaone_v2.5", exaone_api_key="k")._build_exaone_payload(
        "sys", "usr", max_tokens=1024, stream=True
    )
    assert "stream_options" not in cloud_payload
    await verifier.aclose()


@pytest.mark.anyio
async def test_local_verifier_connect_error_raises_unavailable_without_cascade(monkeypatch):
    calls = {"n": 0}

    class RefusingAsyncClient:
        def __init__(self, *a, **k):
            self.is_closed = False

        async def post(self, *a, **k):
            calls["n"] += 1
            raise httpx.ConnectError("refused")

        async def aclose(self):
            self.is_closed = True

    async def fast_sleep(*a, **k):
        return None

    monkeypatch.setattr("gp_newspaper_ocr.engine.verifier.httpx.AsyncClient", RefusingAsyncClient)
    monkeypatch.setattr("gp_newspaper_ocr.engine.verifier.asyncio.sleep", fast_sleep)
    verifier = AITextVerifier(model_name="ollama/exaone3.5:7.8b")
    with pytest.raises(LocalLLMUnavailableError):
        await verifier.verify_page_articles_batch_async(_page())
    # 연결 계열 오류는 기사별 개별 폴백 호출 없이 즉시 전파(최초 1회 + 재시도 1회)
    assert calls["n"] <= 2
    await verifier.aclose()


# ----------------------------------------------------------------------
# 배치 러너: 프리플라이트 / 서킷브레이커 / 폴백
# ----------------------------------------------------------------------
def _orch(tmp_path: Path, **kwargs) -> BatchOrchestrator:
    out_dir = tmp_path / "output"
    out_dir.mkdir(exist_ok=True)
    db = CheckpointDatabase(out_dir / "state.sqlite")
    engine = GeminiVisionEngine(api_key="MOCK", model_name="mock", mock_mode=True)
    return BatchOrchestrator(
        db=db,
        engine=engine,
        max_workers=1,
        enable_ai_verification=True,
        verifier_model="ollama/exaone3.5:7.8b",
        reocr_mode="off",
        output_dir=out_dir,
        **kwargs,
    )


def test_preflight_switches_to_fallback_or_aborts(tmp_path: Path, monkeypatch):
    down = LocalLLMHealth(ok=False, error="ConnectError: refused")
    monkeypatch.setattr(
        "gp_newspaper_ocr.orchestrator.batch_runner.check_local_llm_health", lambda *a, **k: down
    )

    monkeypatch.setattr(settings, "verifier_fallback_model", "k-exaone_v2.5")
    orch = _orch(tmp_path, exaone_api_key="cloud-key")
    orch._preflight_local_llm()
    assert orch._force_fallback is True
    assert orch._effective_verifier_model() == "k-exaone_v2.5"

    # 폴백 모델이 없으면 명확한 오류로 중단
    monkeypatch.setattr(settings, "verifier_fallback_model", "")
    orch2 = _orch(tmp_path)
    with pytest.raises(RuntimeError, match="로컬 LLM"):
        orch2._preflight_local_llm()

    # 폴백 모델이 있어도 클라우드 키가 비어 있으면 사용 불가 -> 중단
    monkeypatch.setattr(settings, "verifier_fallback_model", "k-exaone_v2.5")
    monkeypatch.setattr(settings, "exaone_api_key", "")
    orch3 = _orch(tmp_path)
    with pytest.raises(RuntimeError):
        orch3._preflight_local_llm()


def test_circuit_breaker_opens_after_threshold(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(settings, "verifier_fallback_model", "k-exaone_v2.5")
    monkeypatch.setattr(settings, "local_llm_breaker_threshold", 3)
    orch = _orch(tmp_path, exaone_api_key="cloud-key")
    assert orch._effective_verifier_model() == "ollama/exaone3.5:7.8b"
    orch._record_local_failure()
    orch._record_local_failure()
    assert orch._effective_verifier_model() == "ollama/exaone3.5:7.8b"
    orch._record_local_failure()
    assert orch._effective_verifier_model() == "k-exaone_v2.5"
    orch._record_local_success()
    assert orch._effective_verifier_model() == "ollama/exaone3.5:7.8b"


@pytest.mark.anyio
async def test_batch_falls_back_per_page_when_local_connection_fails(tmp_path: Path, monkeypatch):
    in_dir = tmp_path / "input"
    in_dir.mkdir()
    img_path = in_dir / "1979.05.28(1호)_1면.jpg"
    Image.new("RGB", (400, 500), (245, 245, 240)).save(img_path, format="JPEG")

    monkeypatch.setattr(settings, "verifier_fallback_model", "k-exaone_v2.5")
    monkeypatch.setattr(
        "gp_newspaper_ocr.orchestrator.batch_runner.check_local_llm_health",
        lambda *a, **k: LocalLLMHealth(ok=True, model_present=True, loaded_context=settings.local_llm_context),
    )

    class FakeEngine(GeminiVisionEngine):
        def __init__(self):
            super().__init__(api_key="real-key", model_name="gemini-4-hydrogen", mock_mode=False)
            self.mock_mode = False

        async def analyze_page_async(self, *args, **kwargs):
            res = PageLayoutResult(
                issue_date="1979-05-28",
                page_num=1,
                issue_number="제1호",
                masthead="안동대학보",
                articles=[Article(id="art_01", headline="창간사", body_text="본교 창간을 기념하여 학보를 발간한다.")],
            )
            res._usage = {"prompt_tokens": 1, "output_tokens": 1, "total_tokens": 2}
            return res

    class LocalDownVerifier:
        model_name = "ollama/exaone3.5:7.8b"
        exaone_reasoning_effort = "low"
        custom_system_prompt = None
        exaone_api_key = ""
        mock_mode = False
        last_usage = None

        async def verify_page_articles_batch_async(self, *a, **k):
            raise LocalLLMUnavailableError("서버 다운")

        async def aclose(self):
            pass

    fallback_calls = {"n": 0}

    class CloudFallbackVerifier:
        model_name = "k-exaone_v2.5"
        mock_mode = False
        last_usage = None

        async def verify_page_articles_batch_async(self, page_result, **k):
            fallback_calls["n"] += 1
            summary = PageVerificationSummary(
                page_id="1979-05-28_p1",
                total_articles=1,
                corrected_articles_count=0,
                total_corrections=0,
                articles_reports=[],
                total_usage={},
            )
            return page_result, summary

        async def aclose(self):
            pass

    out_dir = tmp_path / "output"
    out_dir.mkdir()
    db = CheckpointDatabase(out_dir / "state.sqlite")
    db.register_files([img_path])
    tid = db.get_pending_tasks()[0].task_id

    orch = BatchOrchestrator(
        db=db,
        engine=FakeEngine(),
        max_workers=1,
        enable_ai_verification=True,
        verifier_model="ollama/exaone3.5:7.8b",
        exaone_api_key="cloud-key",
        reocr_mode="off",
        output_dir=out_dir,
    )
    orch._verifier = LocalDownVerifier()
    monkeypatch.setattr(orch, "_get_verifier", lambda: orch._verifier)
    monkeypatch.setattr(orch, "_get_fallback_verifier", lambda m: CloudFallbackVerifier())

    summary = await orch.run_batch(auto_dedup=False, auto_merge_continuity=False)
    assert summary["success"] == 1
    assert fallback_calls["n"] == 1
    assert orch._local_consecutive_failures == 1
    assert db.get_task(tid).status == "completed"


# ----------------------------------------------------------------------
# 런처 순수 함수
# ----------------------------------------------------------------------
def test_launcher_env_profile_and_restart_limiter(monkeypatch):
    cfg = launcher.LauncherConfig(profile="balanced")
    env = launcher.build_ollama_env(cfg, base_env={"PATH": "x"})
    assert env["OLLAMA_HOST"] == "127.0.0.1:11500"
    assert env["OLLAMA_CONTEXT_LENGTH"] == str(settings.local_llm_context)
    assert env["OLLAMA_NUM_PARALLEL"] == str(settings.local_llm_parallel)
    assert env["OLLAMA_KEEP_ALIVE"] == "-1"
    assert env["OLLAMA_MAX_LOADED_MODELS"] == "1"
    assert env["PATH"] == "x"

    safe = launcher.LauncherConfig(profile="safe")
    assert (safe.context, safe.parallel) == (8192, 1)

    assert launcher.choose_profile("balanced", 6000) == "safe"
    assert launcher.choose_profile("balanced", 10500) == "balanced"
    assert launcher.choose_profile("balanced", None) == "balanced"
    assert launcher.choose_profile("safe", 11000) == "safe"

    lim = launcher.RestartLimiter(limit=3, window_sec=600)
    assert [lim.allow(now=t) for t in (0, 1, 2, 3)] == [True, True, True, False]
    assert lim.allow(now=700) is True  # 윈도우 경과 후 재허용

    monkeypatch.setattr(launcher.shutil, "which", lambda name: None)
    monkeypatch.setenv("LOCALAPPDATA", "Z:\\does-not-exist")
    assert launcher.find_ollama_exe() is None


def test_launcher_is_server_up_and_port_check():
    ok = httpx.MockTransport(lambda r: httpx.Response(200, json={"models": []}))
    bad = httpx.MockTransport(lambda r: httpx.Response(500))
    assert launcher.is_server_up("http://127.0.0.1:11500", transport=ok) is True
    assert launcher.is_server_up("http://127.0.0.1:11500", transport=bad) is False
    assert launcher.is_port_in_use(1) is False


def test_local_verifier_guardrails_block_hanja_deletion_marker_and_style_rewrites():
    v = AITextVerifier(model_name="ollama/gemma4:12b-it-qat")
    p = v._build_exaone_payload("sys", "usr", max_tokens=512)
    assert p["temperature"] == 0.0
    assert p["reasoning_effort"] == "none"
    assert v._patch_system_prompt() == LOCAL_PATCH_SYSTEM_PROMPT
    assert json.loads(v._clean_json_text('{"a": [1, 2,], "b": 3,}')) == {"a": [1, 2], "b": 3}

    # 차단 대상 (기존 + R1~R4 과교정 방지 가드레일)
    assert v._is_disallowed_orthography_change("멀쩡한 문장입니다.", "", "정확합니다") is True
    assert v._is_disallowed_orthography_change("綜合大學으로", "종합대학으로", "한글 표기") is True
    assert v._is_disallowed_orthography_change("상조팀(여)", "상조팀(女)", "한자 변경") is True
    assert v._is_disallowed_orthography_change("작은 캠퍼스(Campus)", "작은 캠퍼스", "괄호 제거") is True
    assert v._is_disallowed_orthography_change("[판독불가]지 아니하고", "믿지 아니하고", "추측") is True
    assert v._is_disallowed_orthography_change("저어도", "적어도", "오독") is True
    assert v._is_disallowed_orthography_change("비롯한", "비롯하여", "문장 흐름 자연화를 위한 수정") is True
    assert v._is_disallowed_orthography_change("갖일 수 있는", "갖을 수 있는", "오독") is True
    assert v._is_disallowed_orthography_change("새로와져", "새로워져", "활자 오독") is True
    assert v._is_disallowed_orthography_change("대리\n\n다.", "대리한다.", "줄바꿈 통합") is True
    assert v._is_disallowed_orthography_change("소낙비 하늘과", "소낙비, 하늘과", "활자 오독") is True
    assert v._is_disallowed_orthography_change("지 직 그 자리를", "직 그 자리를", "중복 오독") is True
    assert v._is_disallowed_orthography_change("정말 國家的으로", "정말 國家的", "조사 중복") is True
    assert v._is_disallowed_orthography_change("장학금이 고루고루", "장학금이 고루", "중복 제거") is True
    assert v._is_disallowed_orthography_change("나, 나, 너는", "나, 너는", "중복 오독") is True
    assert (
        v._is_disallowed_orthography_change(
            "무거움을 가져야",
            "무거워져야",
            "문맥상 '무거워져야'이나 활자 오독 확신도 부족으로 유지",
        )
        is True
    )
    assert v._is_disallowed_orthography_change("躍動을 象徵", "活力을 象徵", "활자 오독") is True

    # 허용 대상: 실제 OCR 오독/탈자/히라가나 오독/중복 제거
    assert v._is_disallowed_orthography_change("도서관 및 미칠과에서", "도서관 및 미술과에서", "활자 오독") is False
    assert v._is_disallowed_orthography_change("4대목표에 따,", "4대목표에 따라,", "활자 탈자") is False
    assert v._is_disallowed_orthography_change("20세기에 들어 들면서", "20세기에 들어서면서", "중복 오독") is False
    assert v._is_disallowed_orthography_change("進路指導에을", "進路指導를", "이중 조사 오독") is False
    assert v._is_disallowed_orthography_change("人間の 學習", "人間의 學習", "가나 오독 교정") is False
    assert v._is_disallowed_orthography_change("大大學", "大學", "한자 중복 제거") is False
    assert v._is_disallowed_orthography_change("범대학교 시절의", "사범대학교 시절의", "탈자") is False

    # _normalize_report_dict / _apply_patch_corrections 에서 낮은 확신도(<0.88) 및 과교정 필터 검증
    art = Article(
        id="art_01",
        headline="綜合大學 創設",
        body_text="綜合大學으로 발돋움하며 [판독불가]지 아니하고 갖일 수 있는 미칠과에 진학했다.",
    )
    norm_rep = v._normalize_report_dict(
        {
            "article_id": "art_01",
            "corrections": [
                {"original_snippet": "綜合大學으로", "corrected_snippet": "종합대학으로", "reason": "오독", "confidence": 0.99},
                {"original_snippet": "갖일 수 있는", "corrected_snippet": "갖을 수 있는", "reason": "오독", "confidence": 0.99},
                {"original_snippet": "[판독불가]지", "corrected_snippet": "믿지", "reason": "오독", "confidence": 0.99},
                {"original_snippet": "미칠과에", "corrected_snippet": "미술과에", "reason": "확신 낮음", "confidence": 0.72},
            ],
        },
        art,
    )
    assert norm_rep["corrections_count"] == 0
    assert norm_rep["verified_body_text"] == art.body_text

    hl, sub, body, kept = v._apply_patch_corrections(
        art,
        {},
        [
            {"original_snippet": "綜合大學으로", "corrected_snippet": "종합대학으로", "reason": "오독"},
            {"original_snippet": "[판독불가]지", "corrected_snippet": "믿지", "reason": "오독"},
            {"original_snippet": "갖일 수 있는", "corrected_snippet": "갖을 수 있는", "reason": "오독"},
            {"original_snippet": "綜合大學으로 발돋움하며 [판독불가]지 아니하고 갖일 수 있는 미칠과에 진학했다.", "corrected_snippet": "", "reason": "정확합니다"},
            {"original_snippet": "미칠과에", "corrected_snippet": "미술과에", "reason": "활자 오독"},
        ],
    )
    assert "綜合大學으로" in body and "[판독불가]지" in body and "갖일 수 있는" in body
    assert "미술과에" in body
    assert len(kept) == 1 and kept[0]["corrected_snippet"] == "미술과에"

    # 표제/부제 옛 표기 현대화 차단 및 부제 숫자 변경 감지 검증
    art_sub = Article(
        id="art_sub",
        headline="綜合大學 創設",
        subtitle="1979年 개교 10주년",
        body_text="본문 원문입니다.",
    )
    hl2, sub2, _, _ = v._apply_patch_corrections(
        art_sub,
        {
            "headline_correction": "종합대학 창설",  # 한자 한글화 차단되어야 함
            "subtitle_correction": "1979年 개교 10주년",
        },
        [],
    )
    assert hl2 == "綜合大學 創設"
    assert sub2 == "1979年 개교 10주년"

    from gp_newspaper_ocr.engine.verifier import ArticleVerificationReport
    bad_sub_rep = v._sanitize_report(
        ArticleVerificationReport(
            article_id="art_sub",
            original_headline=art_sub.headline,
            verified_headline=art_sub.headline,
            original_subtitle=art_sub.subtitle,
            verified_subtitle="1980年 개교 10주년",
            original_body_text=art_sub.body_text,
            verified_body_text=art_sub.body_text,
            has_corrections=False,
            confidence_score=0.95,
        ),
        art_sub,
    )
    assert bad_sub_rep.hard_block is True
    assert bad_sub_rep.needs_reinspection is True


def test_launcher_managed_dotenv_protection(monkeypatch, tmp_path: Path):
    from gp_newspaper_ocr.config import _load_dotenv_preserving_launcher

    dotenv_file = tmp_path / ".env"
    dotenv_file.write_text(
        "LOCAL_LLM_BASE_URL=http://127.0.0.1:11434/v1\nLOCAL_LLM_CONTEXT=4096\nLOCAL_LLM_PARALLEL=1\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GP_LAUNCHER_MANAGED", "1")
    monkeypatch.setenv("LOCAL_LLM_BASE_URL", "http://127.0.0.1:11500/v1")
    monkeypatch.setenv("LOCAL_LLM_CONTEXT", "12288")
    monkeypatch.setenv("LOCAL_LLM_PARALLEL", "2")

    _load_dotenv_preserving_launcher()
    assert os.environ["LOCAL_LLM_BASE_URL"] == "http://127.0.0.1:11500/v1"
    assert os.environ["LOCAL_LLM_CONTEXT"] == "12288"
    assert os.environ["LOCAL_LLM_PARALLEL"] == "2"


@pytest.mark.anyio
async def test_verify_page_captions_async_and_separated_fallback_sem(tmp_path: Path, monkeypatch):
    from gp_newspaper_ocr.models.schemas import ImageAsset, PageLayoutResult
    from gp_newspaper_ocr.orchestrator.batch_runner import BatchOrchestrator
    from gp_newspaper_ocr.orchestrator.db import CheckpointDatabase
    from gp_newspaper_ocr.engine.gemini_client import GeminiVisionEngine

    v = AITextVerifier(model_name="ollama/gemma4:12b-it-qat")

    async def fake_exaone_async(system_prompt: str, user_content: str, max_tokens: int = 4096):
        return (
            json.dumps(
                {
                    "captions": [
                        {
                            "asset_id": "img_01",
                            "corrections": [
                                {
                                    "original_snippet": "미칠과 전시회",
                                    "corrected_snippet": "미술과 전시회",
                                    "reason": "활자 오독",
                                    "confidence": 0.96,
                                },
                                {
                                    "original_snippet": "개최되여 1982년",
                                    "corrected_snippet": "개최되어 1982년",
                                    "reason": "맞춤법 현대화",
                                    "confidence": 0.99,
                                },
                                {
                                    "original_snippet": "1982년",
                                    "corrected_snippet": "1983년",
                                    "reason": "연도 수정",
                                    "confidence": 0.99,
                                },
                            ],
                        },
                        {
                            "asset_id": "img_02",
                            "corrections": [
                                {
                                    "original_snippet": "◀ 학장 축사",
                                    "corrected_snippet": "학장 축사",
                                    "reason": "방향 기호 제거",
                                    "confidence": 0.99,
                                }
                            ],
                        },
                    ]
                },
                ensure_ascii=False,
            ),
            {"prompt_tokens": 50, "output_tokens": 25, "total_tokens": 75},
        )

    monkeypatch.setattr(v, "_call_exaone_async", fake_exaone_async)
    page = PageLayoutResult(
        issue_date="1982-05-15",
        page_num=1,
        articles=[Article(id="art_01", headline="제목", body_text="본문")],
        visual_assets=[
            ImageAsset(id="img_01", asset_type="photo", caption="◀ 1982년 미칠과 전시회 개최되여"),
            ImageAsset(id="img_02", asset_type="photo", caption="◀ 학장 축사"),
        ],
    )
    updated_page, stats = await v.verify_page_captions_async(page)
    await v.aclose()

    assert stats["checked"] == 2
    assert stats["corrected"] == 1
    assert updated_page.visual_assets[0].caption == "◀ 1982년 미술과 전시회 개최되여"
    assert updated_page.visual_assets[1].caption == "◀ 학장 축사"

    # 로컬 vs 클라우드 폴백 세마포어 분리 검증
    db = CheckpointDatabase(tmp_path / "sem_test.sqlite")
    orch = BatchOrchestrator(
        db=db,
        engine=GeminiVisionEngine(mock_mode=True),
        verifier_model="ollama/gemma4:12b-it-qat",
    )
    monkeypatch.setattr(settings, "local_llm_parallel", 3)
    sem_local = orch._ensure_exaone_page_sem(is_local=True)
    sem_cloud = orch._ensure_exaone_page_sem(is_local=False)
    assert sem_local is not sem_cloud
    assert sem_local._value == 3
    assert sem_cloud._value == 1

