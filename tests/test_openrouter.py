import json
from types import SimpleNamespace
import httpx
import pytest
from PIL import Image

from gp_newspaper_ocr.config import (
    DEFAULT_OPENROUTER_VLM_MODEL,
    has_vlm_credentials,
    is_openrouter_model,
    parse_openrouter_model_id,
)
from gp_newspaper_ocr.engine.gemini_client import (
    ArticleReOCRResult,
    GeminiVisionEngine,
    GroundedArticleBox,
    GroundedSegmentBox,
    Stage1LayoutBoxes,
    Stage1VisualBoxes,
    Stage2ArticleText,
    Stage2PageTranscription,
)
from gp_newspaper_ocr.engine.openrouter import (
    call_openrouter_chat_sync,
    extract_openrouter_text_and_usage,
    to_gemini_compatible_response,
)
from gp_newspaper_ocr.engine.verifier import AITextVerifier
from gp_newspaper_ocr.models.schemas import Article, Box, LayoutSegment, PageLayoutResult
from gp_newspaper_ocr.orchestrator.batch_runner import BatchOrchestrator
from gp_newspaper_ocr.orchestrator.db import CheckpointDatabase
from gp_newspaper_ocr.ui.ai_settings_panel import (
    _write_env_preserving_unmanaged,
    format_model_label,
    normalize_openrouter_slug,
)


def test_openrouter_model_detection_and_credentials():
    assert is_openrouter_model("openrouter/google/gemini-4-hydrogen") is True
    assert is_openrouter_model("google/gemini-4-hydrogen") is True
    assert is_openrouter_model("anthropic/claude-sonnet-4") is True
    assert is_openrouter_model("ollama/gemma4:12b-it-qat") is False
    assert is_openrouter_model("gemini-4-hydrogen") is False
    assert is_openrouter_model("k-exaone_v2.5") is False
    assert is_openrouter_model("mock-simulation") is False

    assert parse_openrouter_model_id("openrouter/google/gemini-4-hydrogen") == "google/gemini-4-hydrogen"
    assert parse_openrouter_model_id("google/gemini-4-hydrogen") == "google/gemini-4-hydrogen"

    assert has_vlm_credentials("gemini-4-hydrogen", gemini_api_key="g-key", openrouter_api_key="") is True
    assert has_vlm_credentials("gemini-4-hydrogen", gemini_api_key="", openrouter_api_key="or-key") is False
    assert has_vlm_credentials(DEFAULT_OPENROUTER_VLM_MODEL, gemini_api_key="", openrouter_api_key="or-key") is True
    assert has_vlm_credentials(DEFAULT_OPENROUTER_VLM_MODEL, gemini_api_key="g-key", openrouter_api_key="") is False
    assert has_vlm_credentials("mock-simulation", gemini_api_key="g-key", openrouter_api_key="or-key") is False


def test_openrouter_usage_extraction_and_gemini_compat_no_double_count():
    payload = {
        "choices": [
            {
                "message": {
                    "content": "<think>추론 생략</think>\n{\"ok\": true}",
                }
            }
        ],
        "usage": {
            "prompt_tokens": 500,
            "completion_tokens": 200,
            "total_tokens": 700,
            "completion_tokens_details": {"reasoning_tokens": 80},
        },
    }
    text, usage = extract_openrouter_text_and_usage(payload)
    assert text == '{"ok": true}'
    assert usage == {
        "prompt_tokens": 500,
        "output_tokens": 200,
        "total_tokens": 700,
        "thoughts_tokens": 80,
    }
    compat = to_gemini_compatible_response(text, usage)
    extracted = GeminiVisionEngine._extract_usage(compat)
    assert extracted["prompt_tokens"] == 500
    assert extracted["output_tokens"] == 200
    assert extracted["thoughts_tokens"] == 80
    assert extracted["total_tokens"] == 700


def test_openrouter_sync_400_fallback_and_429_retry(monkeypatch):
    monkeypatch.setattr("gp_newspaper_ocr.engine.openrouter.time.sleep", lambda _s: None)
    seen_payloads = []
    step = {"n": 0}

    class FakeResp:
        def __init__(self, status_code, body, headers=None):
            self.status_code = status_code
            self._body = body
            self.headers = headers or {}
            self.text = json.dumps(body, ensure_ascii=False) if isinstance(body, dict) else str(body)

        def json(self):
            return self._body

        def raise_for_status(self):
            if self.status_code >= 400:
                req = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
                raise httpx.HTTPStatusError(f"HTTP {self.status_code}", request=req, response=self)

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, headers=None, json=None):
            step["n"] += 1
            seen_payloads.append(dict(json or {}))
            if step["n"] == 1:
                return FakeResp(400, {"error": "reasoning parameter unsupported"})
            if step["n"] == 2:
                return FakeResp(400, {"error": "response_format json_schema unsupported"})
            if step["n"] == 3:
                return FakeResp(429, {"error": "rate limited"}, headers={"Retry-After": "0.1"})
            return FakeResp(
                200,
                {
                    "choices": [{"message": {"content": '{"headline": "복원 제목", "body_text": "복원 본문"}'}}],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 40, "total_tokens": 160},
                },
            )

    monkeypatch.setattr("gp_newspaper_ocr.engine.openrouter.httpx.Client", FakeClient)

    content, usage = call_openrouter_chat_sync(
        api_key="sk-or-test",
        model_name="openrouter/tencent/hy4",
        messages=[{"role": "user", "content": "hello"}],
        response_schema=ArticleReOCRResult,
        reasoning_effort="medium",
        max_retries=3,
    )
    assert '"복원 제목"' in content
    assert usage["total_tokens"] == 160
    assert seen_payloads[0]["model"] == "tencent/hy4"
    assert seen_payloads[0]["provider"] == {"only": ["tencent/fp4"], "allow_fallbacks": False}
    assert "reasoning" in seen_payloads[0]
    assert "reasoning" not in seen_payloads[1]
    assert seen_payloads[1]["response_format"]["type"] == "json_schema"
    assert seen_payloads[2]["response_format"]["type"] == "json_object"


@pytest.mark.anyio
async def test_gemini_vision_engine_openrouter_two_stage_without_gemini_key(monkeypatch):
    from gp_newspaper_ocr.config import settings

    monkeypatch.setattr(settings, "pipeline_version", "v1")
    monkeypatch.setattr(settings, "stage2_model", "gemini-3.8-flash")
    monkeypatch.setattr(settings, "reocr_model", "gemini-3.8-flash")
    monkeypatch.setattr(settings, "visual_grounding_model", "gemini-3.8-flash")
    engine = GeminiVisionEngine(
        api_key="",
        model_name="openrouter/google/gemini-4-hydrogen",
        openrouter_api_key="sk-or-test",
        two_stage_grounding=True,
    )
    assert engine.mock_mode is False
    assert engine.stage2_model == "openrouter/google/gemini-3.8-flash"
    assert engine.reocr_model == "openrouter/google/gemini-3.8-flash"
    assert engine.visual_grounding_model == "openrouter/google/gemini-3.8-flash"

    called_models = []

    async def fake_or_async(**kwargs):
        called_models.append((kwargs["model_name"], kwargs["response_schema"].__name__))
        schema = kwargs["response_schema"]
        if schema is Stage1LayoutBoxes:
            txt = Stage1LayoutBoxes(
                issue_date="1988-05-15",
                page_num=1,
                articles=[
                    GroundedArticleBox(
                        id="art_01",
                        headline="표제",
                        segments=[GroundedSegmentBox(seq=1, box_2d=[50, 50, 400, 400])],
                    )
                ],
            ).model_dump_json()
            return txt, {"prompt_tokens": 100, "output_tokens": 30, "total_tokens": 130}
        if schema is Stage1VisualBoxes:
            return Stage1VisualBoxes(items=[]).model_dump_json(), {
                "prompt_tokens": 80,
                "output_tokens": 20,
                "total_tokens": 100,
            }
        txt = Stage2PageTranscription(
            articles=[Stage2ArticleText(id="art_01", headline="표제", body_text="OpenRouter 전사 본문입니다.")]
        ).model_dump_json()
        return txt, {"prompt_tokens": 200, "output_tokens": 60, "total_tokens": 260}

    monkeypatch.setattr("gp_newspaper_ocr.engine.gemini_client.call_openrouter_chat_async", fake_or_async)

    res = await engine.analyze_page_async(Image.new("RGB", (600, 800), (255, 255, 255)))
    assert len(res.articles) == 1
    assert res.articles[0].body_text == "OpenRouter 전사 본문입니다."
    assert res._usage["total_tokens"] == 490
    assert ("openrouter/google/gemini-4-hydrogen", "Stage1LayoutBoxes") in called_models
    assert ("openrouter/google/gemini-3.8-flash", "Stage2PageTranscription") in called_models


@pytest.mark.anyio
async def test_verifier_openrouter_sync_and_batch(monkeypatch):
    v_nokey = AITextVerifier(
        api_key="",
        model_name="openrouter/google/gemini-3.8-flash",
        openrouter_api_key="",
    )
    assert v_nokey.provider == "openrouter"
    assert v_nokey.mock_mode is False
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        v_nokey.verify_article(Article(id="a1", headline="제목", body_text="본문"))

    captured_headers = []

    class FakeResp:
        def __init__(self, payload):
            self.status_code = 200
            self._payload = payload
            self.headers = {}
            self.text = json.dumps(payload, ensure_ascii=False)

        def json(self):
            return self._payload

        def raise_for_status(self):
            pass

    class FakeSyncClient:
        def post(self, url, headers=None, json=None):
            captured_headers.append((url, dict(headers or {}), dict(json or {})))
            body = {
                "article_id": "art_01",
                "headline_correction": None,
                "subtitle_correction": None,
                "corrections": [
                    {
                        "original_snippet": "대합의",
                        "corrected_snippet": "대학의",
                        "reason": "활자 오독 복원",
                        "severity": "ocr_glyph_error",
                    }
                ],
                "confidence_score": 0.96,
                "needs_reinspection": False,
            }
            return FakeResp(
                {
                    "choices": [{"message": {"content": json_dumps(body)}}],
                    "usage": {"prompt_tokens": 110, "completion_tokens": 45, "total_tokens": 155},
                }
            )

    class FakeAsyncClient:
        async def post(self, url, headers=None, json=None):
            captured_headers.append((url, dict(headers or {}), dict(json or {})))
            if "captions" in (json["messages"][1]["content"] or ""):
                cap_body = {"captions": []}
                return FakeResp(
                    {
                        "choices": [{"message": {"content": json_dumps(cap_body)}}],
                        "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60},
                    }
                )
            batch_body = {
                "page_id": "1988-05-15_p1",
                "articles_reports": [
                    {
                        "article_id": "art_01",
                        "corrections": [
                            {
                                "original_snippet": "대합의",
                                "corrected_snippet": "대학의",
                                "reason": "활자 오독 복원",
                                "severity": "ocr_glyph_error",
                            }
                        ],
                        "confidence_score": 0.95,
                        "needs_reinspection": False,
                    }
                ],
            }
            return FakeResp(
                {
                    "choices": [{"message": {"content": json_dumps(batch_body)}}],
                    "usage": {"prompt_tokens": 130, "completion_tokens": 50, "total_tokens": 180},
                }
            )

    json_dumps = lambda d: json.dumps(d, ensure_ascii=False)

    verifier = AITextVerifier(
        api_key="",
        model_name="openrouter/google/gemini-3.8-flash",
        openrouter_api_key="sk-or-verify",
        openrouter_base_url="https://openrouter.ai/api/v1",
    )
    monkeypatch.setattr(verifier, "_get_sync_client", lambda: FakeSyncClient())
    monkeypatch.setattr(verifier, "_get_async_client", lambda: FakeAsyncClient())

    art = Article(id="art_01", headline="제목", body_text="올해 대합의 행사가 열렸다.")
    rep = verifier.verify_article(art)
    assert rep.has_corrections is True
    assert "대학의" in rep.verified_body_text
    assert captured_headers[0][0] == "https://openrouter.ai/api/v1/chat/completions"
    assert captured_headers[0][2]["model"] == "google/gemini-3.8-flash"
    assert "reasoning_effort" not in captured_headers[0][2]

    page = PageLayoutResult(issue_date="1988-05-15", page_num=1, articles=[art])
    up_page, p_sum = await verifier.verify_page_articles_batch_async(page)
    assert p_sum.total_corrections == 1
    assert "대학의" in up_page.articles[0].body_text


def test_db_free_openrouter_tier_and_settings_helpers(tmp_path):
    db = CheckpointDatabase(tmp_path / "test.sqlite")
    db.record_usage("t1", "vlm_layout", "openrouter/google/gemini-4-hydrogen", 1_000_000, 500_000, 1_500_000)
    db.record_usage("t1", "ai_verification", "openrouter/deepseek/deepseek-chat:free", 100_000, 50_000, 150_000)

    cost = db.estimate_usage_cost(price_input_per_1m=2.0, price_output_per_1m=8.0)
    assert cost["free_tokens"] == 150_000
    assert cost["paid_prompt_tokens"] == 1_000_000
    assert cost["paid_output_tokens"] == 500_000
    assert cost["total_cost_usd"] == 6.0

    assert "Tencent Hy4" in format_model_label("openrouter/tencent/hy4")
    assert "Tencent Hy4 Flash" in format_model_label("openrouter/tencent/hy4-flash")
    assert normalize_openrouter_slug("tencent/hy4") == "openrouter/tencent/hy4"
    assert normalize_openrouter_slug("openrouter/anthropic/claude-sonnet-4") == "openrouter/anthropic/claude-sonnet-4"

    env_path = tmp_path / ".env"
    env_path.write_text("# comment\nCUSTOM_KEEP=123\nDEFAULT_MODEL=old\n", encoding="utf-8")
    _write_env_preserving_unmanaged({"DEFAULT_MODEL": "gemini-4-hydrogen", "OPENROUTER_API_KEY": "sk-or-1"}, env_path)
    written = env_path.read_text(encoding="utf-8")
    assert "# comment" in written
    assert "CUSTOM_KEEP=123" in written
    assert "DEFAULT_MODEL=gemini-4-hydrogen" in written
    assert "OPENROUTER_API_KEY=sk-or-1" in written


def test_batch_orchestrator_fallback_openrouter(tmp_path, monkeypatch):
    from gp_newspaper_ocr.config import settings

    monkeypatch.setattr(settings, "verifier_fallback_model", "openrouter/google/gemini-3.8-flash")
    db = CheckpointDatabase(tmp_path / "b.sqlite")
    engine = GeminiVisionEngine(api_key="MOCK", model_name="mock")
    orch = BatchOrchestrator(
        db=db,
        engine=engine,
        openrouter_api_key="sk-or-fb",
    )
    assert orch._fallback_model_usable() == "openrouter/google/gemini-3.8-flash"
    fb_v = orch._get_fallback_verifier("openrouter/google/gemini-3.8-flash")
    assert fb_v.provider == "openrouter"
    assert fb_v.openrouter_api_key == "sk-or-fb"


def test_ui_ai_settings_tab_renders_and_switches_presets(tmp_path, monkeypatch):
    from pathlib import Path
    from streamlit.testing.v1 import AppTest
    from gp_newspaper_ocr.config import settings

    saved_settings = settings.model_copy(deep=True)
    app_path = Path(__file__).resolve().parent.parent / "src" / "gp_newspaper_ocr" / "ui" / "app.py"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(settings, "pipeline_version", "v1")
    monkeypatch.setattr(settings, "default_model", "gemini-4-hydrogen")
    monkeypatch.setattr(settings, "stage2_model", "gemini-3.8-flash")
    monkeypatch.setattr(settings, "reocr_model", "gemini-3.8-flash")
    monkeypatch.setattr(settings, "visual_grounding_model", "gemini-3.8-flash")
    monkeypatch.setattr(settings, "dataset_input_dir", tmp_path / "input")
    monkeypatch.setattr(settings, "dataset_output_dir", tmp_path / "output")
    monkeypatch.setattr(settings, "checkpoint_db_path", tmp_path / "output" / "state.sqlite")

    try:
        at = AppTest.from_file(str(app_path), default_timeout=20).run()
        assert not at.exception
        tab_labels = [t.label for t in at.tabs]
        assert "⚙️ AI 모델 · 설정" in tab_labels

        # OpenRouter Tencent Hy4 프리셋 버튼 클릭 -> openrouter/tencent/hy4 반영 및 .env 생성 확인
        btn_or = [b for b in at.button if b.key == "preset_hy4_openrouter"][0]
        btn_or.click().run()
        assert not at.exception
        assert at.session_state["custom_model"] == "openrouter/tencent/hy4"
        assert (tmp_path / ".env").exists()
        env_txt = (tmp_path / ".env").read_text(encoding="utf-8")
        assert "DEFAULT_MODEL=openrouter/tencent/hy4" in env_txt

        # hy4 표준 프리셋 버튼 클릭 -> gemini-4-hydrogen 복귀 확인
        btn_hy4 = [b for b in at.button if b.key == "preset_hy4_gemini"][0]
        btn_hy4.click().run()
        assert not at.exception
        assert at.session_state["custom_model"] == "gemini-4-hydrogen"
    finally:
        for k, v in saved_settings.__dict__.items():
            setattr(settings, k, v)

