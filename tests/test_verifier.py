import json
from types import SimpleNamespace
import httpx
import pytest

from gp_newspaper_ocr.models.schemas import Article, PageLayoutResult, Box
from gp_newspaper_ocr.engine.verifier import (
    AITextVerifier,
    OCRCorrectionItem,
    ArticleVerificationReport,
    PageVerificationSummary,
    is_exaone_model,
    normalize_exaone_effort,
)


def test_ai_text_verifier_mock():
    verifier = AITextVerifier(mock_mode=True)

    art = Article(
        id="art_01",
        headline="학과 평가제 대합의 의사",
        body_text="올해는 대합의 평가 희망 의사에 따라 실시한다.",
        segments=[Box(ymin=10, xmin=10, ymax=100, xmax=100)],
    )

    report = verifier.verify_article(art)
    assert report.article_id == "art_01"
    assert report.has_corrections is True
    assert report.corrections_count == 1
    assert "대학의" in report.verified_body_text
    assert report.corrections[0].original_snippet == "대합의"
    assert report.corrections[0].corrected_snippet == "대학의"


def test_ai_text_verifier_page_summary():
    verifier = AITextVerifier(mock_mode=True)

    page = PageLayoutResult(
        masthead="국립경국대신문",
        issue_date="1994-10-18",
        issue_number="201호",
        page_num=1,
        articles=[
            Article(
                id="art_01",
                headline="제목",
                body_text="대합의 학생들",
                segments=[Box(ymin=10, xmin=10, ymax=100, xmax=100)],
            ),
            Article(
                id="art_02",
                headline="정상 기사",
                body_text="정상적인 기사 본문입니다.",
                segments=[Box(ymin=10, xmin=10, ymax=100, xmax=100)],
            ),
        ],
        visual_assets=[],
    )

    updated_page, summary = verifier.verify_page_articles(page)
    assert summary.total_articles == 2
    assert summary.corrected_articles_count == 1
    assert summary.total_corrections == 1
    assert "대학의" in updated_page.articles[0].body_text


def test_ai_text_verifier_sensitive_number_guardrail():
    verifier = AITextVerifier(mock_mode=True)
    art = Article(
        id="art_01",
        headline="인원 통계",
        body_text="참석자는 100명이었다.",
    )
    # 인위적으로 숫자가 변경된 보고서 생성 후 _sanitize_report 검증
    mock_rep = ArticleVerificationReport(
        article_id="art_01",
        original_headline="인원 통계",
        verified_headline="인원 통계",
        original_body_text="참석자는 100명이었다.",
        verified_body_text="참석자는 150명이었다.",
        has_corrections=True,
        corrections_count=1,
        corrections=[
            OCRCorrectionItem(
                original_snippet="100명",
                corrected_snippet="150명",
                reason="추정 수정",
            )
        ],
    )
    sanitized = verifier._sanitize_report(mock_rep, art)
    assert sanitized.needs_reinspection is True
    assert "숫자/연도 변경 감지" in sanitized.reinspection_reason
    assert sanitized.corrections[0].severity == "sensitive_number_change"


def test_ai_text_verifier_enhanced_guardrails():
    verifier = AITextVerifier(mock_mode=True)
    long_orig = (
        "1988년 제150호 대학신문 학술 심포지엄이 본관 대강당에서 성황리에 개최되었으며 "
        "전국 주요 대학 학장단과 교수 및 재학생 150여 명이 참석하여 대학 교육의 미래와 "
        "교양 교육과정 개편 방안에 대해 장시간 열띤 토론을 진행하였다."
    )
    art = Article(id="art_guard", headline="1988년 학술 심포지엄", body_text=long_orig)

    # 1. corrections 리스트 없이 본문 숫자만 은밀히 변조한 경우 감지
    silent_num_rep = ArticleVerificationReport(
        article_id="art_guard",
        original_headline=art.headline,
        verified_headline=art.headline,
        original_body_text=long_orig,
        verified_body_text=long_orig.replace("150여", "250여"),
        has_corrections=True,
        corrections_count=0,
        corrections=[],
    )
    s1 = verifier._sanitize_report(silent_num_rep, art)
    assert s1.needs_reinspection is True
    assert "숫자/연도 변경 감지" in (s1.reinspection_reason or "")

    # 2. 80자 이상 본문이 82% 미만으로 요약/축소된 경우 감지 및 verify_page_articles 원문 보존
    short_rep = ArticleVerificationReport(
        article_id="art_guard",
        original_headline=art.headline,
        verified_headline=art.headline,
        original_body_text=long_orig,
        verified_body_text="1988년 제150호 심포지엄이 열렸다.",
        has_corrections=True,
        corrections_count=1,
        corrections=[
            OCRCorrectionItem(original_snippet="긴 문장", corrected_snippet="짧은 문장", reason="요약")
        ],
    )
    s2 = verifier._sanitize_report(short_rep, art)
    assert s2.needs_reinspection is True
    assert "본문 길이 급감 감지" in (s2.reinspection_reason or "")

    # 3. [판독불가] 마커 잔존 감지
    unreadable_rep = ArticleVerificationReport(
        article_id="art_guard",
        original_headline=art.headline,
        verified_headline=art.headline,
        original_body_text=long_orig,
        verified_body_text=long_orig.replace("개최되었으며", "[판독불가]"),
        has_corrections=True,
        corrections_count=0,
        corrections=[],
    )
    s3 = verifier._sanitize_report(unreadable_rep, art)
    assert s3.needs_reinspection is True
    assert "판독불가 문자 잔존" in (s3.reinspection_reason or "")


def test_exaone_detection_and_effort_normalization():
    assert is_exaone_model("k-exaone_v2.5") is True
    assert is_exaone_model("k-exaone_v2.5:low") is True
    assert is_exaone_model("gemini-3.5-flash-lite") is False

    assert normalize_exaone_effort("low") == "low"
    assert normalize_exaone_effort("HIGH") == "high"
    assert normalize_exaone_effort("max") == "max"
    # API 400 방지: medium / none / false 등은 low로 강제 보정
    assert normalize_exaone_effort("medium") == "low"
    assert normalize_exaone_effort("none") == "low"
    assert normalize_exaone_effort("false") == "low"

    # API 키 없이도 mock_mode가 자동으로 켜지지 않으며, 호출 시 명확한 오류 발생 확인
    v_nokey = AITextVerifier(model_name="k-exaone_v2.5", exaone_api_key="")
    assert v_nokey.provider == "exaone"
    assert v_nokey.mock_mode is False
    with pytest.raises(ValueError, match="EXAONE_API_KEY"):
        v_nokey.verify_article(Article(id="a1", headline="제목", body_text="본문"))


def test_exaone_sync_verify_and_retry_429(monkeypatch):
    monkeypatch.setattr("gp_newspaper_ocr.engine.verifier.time.sleep", lambda _s: None)
    captured_requests = []
    call_counter = {"n": 0}

    class FakeResponse:
        def __init__(self, status_code, payload, headers=None):
            self.status_code = status_code
            self._payload = payload
            self.headers = headers or {}
            self.text = json.dumps(payload, ensure_ascii=False)

        def json(self):
            return self._payload

        def raise_for_status(self):
            if self.status_code >= 400:
                req = httpx.Request("POST", "https://api.exaone.ai/v1/chat/completions")
                raise httpx.HTTPStatusError("err", request=req, response=self)

    class FakeHttpxClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, headers=None, json=None):
            call_counter["n"] += 1
            captured_requests.append({"url": url, "headers": headers, "json": json})
            if call_counter["n"] == 1:
                return FakeResponse(429, {"error": "rate_limit"}, headers={"Retry-After": "0.5"})
            # <think> 블록 + 마크다운 코드펜스 + 일부 원문 필드 생략된 응답 시뮬레이션
            body_json = {
                "article_id": "art_ex_01",
                "verified_headline": "대학 교육의 미래",
                "verified_body_text": "이번 總學生會(총학생회)는 대학의 발전을 논의했다.",
                "has_corrections": True,
                "corrections": [
                    {
                        "original_snippet": "대합의",
                        "corrected_snippet": "대학의",
                        "reason": "활자 오독 교정",
                        "severity": "ocr_glyph_error",
                    }
                ],
                "confidence_score": 0.96,
            }
            content_str = f"<think>내부 추론 과정...</think>\n```json\n{json_dumps(body_json)}\n```"
            return FakeResponse(
                200,
                {
                    "choices": [{"message": {"content": content_str, "reasoning_content": "추론..."}}],
                    "usage": {"prompt_tokens": 310, "completion_tokens": 190, "total_tokens": 500},
                },
            )

    json_dumps = lambda d: json.dumps(d, ensure_ascii=False)
    monkeypatch.setattr("gp_newspaper_ocr.engine.verifier.httpx.Client", FakeHttpxClient)

    verifier = AITextVerifier(
        model_name="k-exaone_v2.5",
        exaone_api_key="test-exaone-key",
        exaone_reasoning_effort="medium",  # low로 자동 보정되어야 함
    )
    art = Article(
        id="art_ex_01",
        headline="대학 교육의 미래",
        body_text="이번 總學生會는 대합의 발전을 논의했다.",
    )
    rep = verifier.verify_article(art, page_context="대학신문 1988-05-15 1면")

    assert len(captured_requests) == 2
    req0 = captured_requests[1]
    assert req0["url"] == "https://api.exaone.ai/v1/chat/completions"
    assert req0["headers"]["Authorization"] == "Bearer test-exaone-key"
    assert req0["json"]["model"] == "k-exaone_v2.5"
    assert req0["json"]["reasoning_effort"] == "low"
    assert req0["json"]["max_tokens"] >= 8192
    assert req0["json"]["response_format"] == {"type": "json_object"}

    assert rep.original_body_text == art.body_text
    assert "대학의" in rep.verified_body_text
    assert rep.corrections_count == 1
    assert rep.usage["total_tokens"] == 500


@pytest.mark.anyio
async def test_exaone_async_batch_verify(monkeypatch):
    captured_payloads = []

    class FakeResponse:
        def __init__(self, status_code, payload):
            self.status_code = status_code
            self._payload = payload
            self.headers = {}
            self.text = json.dumps(payload, ensure_ascii=False)

        def json(self):
            return self._payload

        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError("HTTP Error")

    class FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, headers=None, json=None):
            captured_payloads.append(json)
            batch_resp = {
                "page_id": "1988-05-15_p01",
                "total_articles": 1,
                "corrected_articles_count": 1,
                "total_corrections": 1,
                "articles_reports": [
                    {
                        "article_id": "art_01",
                        "verified_headline": "대학 심포지엄",
                        "verified_body_text": "대학의 미래를 논의하였다.",
                        "has_corrections": True,
                        "corrections": [
                            {
                                "original_snippet": "대합의",
                                "corrected_snippet": "대학의",
                                "reason": "오독 교정",
                            }
                        ],
                        "confidence_score": 0.95,
                    }
                ],
            }
            return FakeResponse(
                200,
                {
                    "choices": [{"message": {"content": json_dumps(batch_resp)}}],
                    "usage": {"prompt_tokens": 500, "completion_tokens": 250, "total_tokens": 750},
                },
            )

    json_dumps = lambda d: json.dumps(d, ensure_ascii=False)
    monkeypatch.setattr("gp_newspaper_ocr.engine.verifier.httpx.AsyncClient", FakeAsyncClient)

    verifier = AITextVerifier(
        model_name="k-exaone_v2.5:high",
        exaone_api_key="test-key",
    )
    page = PageLayoutResult(
        masthead="大學新聞",
        issue_date="1988-05-15",
        page_num=1,
        articles=[
            Article(id="art_01", headline="대학 심포지엄", body_text="대합의 미래를 논의하였다.")
        ],
    )
    updated_page, summary = await verifier.verify_page_articles_batch_async(page)

    assert len(captured_payloads) == 1
    assert captured_payloads[0]["model"] == "k-exaone_v2.5"
    assert captured_payloads[0]["reasoning_effort"] == "high"
    assert captured_payloads[0]["max_tokens"] >= 24576
    assert updated_page.articles[0].body_text == "대학의 미래를 논의하였다."
    assert summary.total_corrections == 1
    assert summary.total_usage["total_tokens"] == 750


def test_exaone_client_pooling_and_custom_prompt(monkeypatch):
    client_inits = {"sync": 0}
    seen_sys_prompts = []

    class FakeResp:
        status_code = 200
        headers = {}
        text = "{}"

        def json(self):
            body = {
                "article_id": "a1",
                "verified_headline": "표제",
                "verified_body_text": "정상 본문입니다.",
                "has_corrections": False,
                "corrections": [],
                "confidence_score": 0.99,
            }
            return {
                "choices": [{"message": {"content": json.dumps(body, ensure_ascii=False)}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
            }

        def raise_for_status(self):
            pass

    class PooledClient:
        def __init__(self, *args, **kwargs):
            client_inits["sync"] += 1
            self.is_closed = False

        def post(self, url, headers=None, json=None):
            seen_sys_prompts.append(json["messages"][0]["content"])
            return FakeResp()

        def close(self):
            self.is_closed = True

    monkeypatch.setattr("gp_newspaper_ocr.engine.verifier.httpx.Client", PooledClient)
    verifier = AITextVerifier(
        model_name="k-exaone_v2.5",
        exaone_api_key="pool-key",
        custom_system_prompt="CUSTOM_SYSTEM_PROMPT_TEST",
    )
    art = Article(id="a1", headline="표제", body_text="정상 본문입니다.")
    verifier.verify_article(art)
    verifier.verify_article(art)
    # 2회 연속 호출 시 동일 HTTP Client 인스턴스 재사용 확인
    assert client_inits["sync"] == 1
    assert seen_sys_prompts == ["CUSTOM_SYSTEM_PROMPT_TEST", "CUSTOM_SYSTEM_PROMPT_TEST"]
    verifier.close()
    assert verifier._sync_client is None


@pytest.mark.anyio
async def test_exaone_sse_streaming_and_patch_only_apply(monkeypatch):
    seen_payloads = []

    class FakeStreamResponse:
        def __init__(self, status_code, sse_lines):
            self.status_code = status_code
            self._lines = sse_lines
            self.headers = {}

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def aread(self):
            return b""

        async def aiter_lines(self):
            for ln in self._lines:
                yield ln

        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError("HTTP error")

    class StreamAsyncClient:
        def __init__(self, *args, **kwargs):
            self.is_closed = False

        def stream(self, method, url, headers=None, json=None):
            seen_payloads.append(json)
            patch_obj = {
                "page_id": "1979-05-28_p04",
                "articles_reports": [
                    {
                        "article_id": "art_01",
                        "corrections": [
                            {
                                "original_snippet": "대합의 미래를",
                                "corrected_snippet": "대학의 미래를",
                                "reason": "활자 오독",
                            }
                        ],
                        "confidence_score": 0.97,
                        "needs_reinspection": False,
                    },
                    {
                        "article_id": "art_02",
                        "corrections": [
                            {
                                "original_snippet": "100명이었다",
                                "corrected_snippet": "150명이었다",
                                "reason": "숫자 추측 변경",
                            }
                        ],
                        "confidence_score": 0.95,
                    },
                ],
            }
            lines = [
                'data: {"choices": [{"delta": {"reasoning_content": "오탈자 검토 중..."}}]}',
                f'data: {json_module.dumps({"choices": [{"delta": {"content": json_module.dumps(patch_obj, ensure_ascii=False)}}]})}',
                'data: {"usage": {"prompt_tokens": 300, "completion_tokens": 120, "total_tokens": 420, "reasoning_tokens": 60}}',
                "data: [DONE]",
            ]
            return FakeStreamResponse(200, lines)

        async def aclose(self):
            self.is_closed = True

    json_module = json
    monkeypatch.setattr("gp_newspaper_ocr.engine.verifier.httpx.AsyncClient", StreamAsyncClient)

    verifier = AITextVerifier(model_name="k-exaone_v2.5", exaone_api_key="sse-key", exaone_min_interval_sec=0.0)
    page = PageLayoutResult(
        issue_date="1979-05-28",
        page_num=4,
        articles=[
            Article(id="art_01", headline="제목1", body_text="이번 행사에서 대합의 미래를 함께 논의하였다."),
            Article(id="art_02", headline="제목2", body_text="당일 참석자는 총 100명이었다."),
        ],
    )
    updated_page, summary = await verifier.verify_page_articles_batch_async(page)
    await verifier.aclose()

    assert len(seen_payloads) == 1
    assert seen_payloads[0]["stream"] is True
    assert "패치" in seen_payloads[0]["messages"][0]["content"]
    # art_01은 정확히 패치 치환되고 원문 나머지 보존
    assert updated_page.articles[0].body_text == "이번 행사에서 대학의 미래를 함께 논의하였다."
    # art_02는 숫자 변경 가드레일로 원문 보존
    assert updated_page.articles[1].body_text == "당일 참석자는 총 100명이었다."
    assert summary.articles_reports[1].hard_block is True
    assert summary.total_usage["total_tokens"] == 420


@pytest.mark.anyio
async def test_exaone_partial_page_deadline_preserves_completed_chunks(monkeypatch):
    import asyncio
    from gp_newspaper_ocr.engine.verifier import ArticleVerificationReport

    verifier = AITextVerifier(
        model_name="k-exaone_v2.5",
        exaone_api_key="test-key",
        exaone_min_interval_sec=0.0,
    )

    async def fake_verify_chunk(chunk, page_id, page_context, ref_map):
        if chunk[0].id == "art_01":
            # 청크 1은 즉시 완료
            reps = [
                ArticleVerificationReport(
                    article_id=a.id,
                    original_headline=a.headline,
                    verified_headline=a.headline,
                    original_body_text=a.body_text,
                    verified_body_text=a.body_text.replace("대합", "대학"),
                    has_corrections=("대합" in a.body_text),
                    corrections_count=1 if "대합" in a.body_text else 0,
                    corrections=[],
                    confidence_score=0.98,
                )
                for a in chunk
            ]
            return reps, {"prompt_tokens": 100, "output_tokens": 50, "total_tokens": 150}
        # 청크 2는 마감 초과 시뮬레이션
        await asyncio.sleep(5.0)
        raise AssertionError("should have been cancelled by deadline")

    monkeypatch.setattr(verifier, "_verify_chunk_batch_async", fake_verify_chunk)

    # max_articles=4 기준으로 5건 기사 -> 2개 청크([0..3], [4]) 생성
    arts = [
        Article(id=f"art_0{i}", headline=f"표제{i}", body_text=("대합 신문 기사입니다." if i == 1 else f"정상 기사 {i}"))
        for i in range(1, 6)
    ]
    page = PageLayoutResult(issue_date="1979-05-28", page_num=4, articles=arts)
    updated_page, summary = await verifier.verify_page_articles_batch_async(
        page, page_deadline_sec=0.05
    )

    # 청크 1 결과와 토큰은 보존되고, 미완료 청크 2(art_05)만 원문 유지 폴백
    assert updated_page.articles[0].body_text == "대학 신문 기사입니다."
    assert summary.total_usage["total_tokens"] == 150
    assert summary.articles_reports[4].needs_reinspection is True
    assert "시간 초과" in (summary.articles_reports[4].reinspection_reason or "")


def test_verifier_blocks_modern_orthography_and_spacing_rewrites():
    verifier = AITextVerifier(model_name="k-exaone_v2.5", exaone_api_key="test-key")
    art = Article(
        id="art_archaic",
        headline="입학 소감",
        body_text=(
            "인동의 땅에에 자리잡은 잔듸가 파릇하며 열심히 공부해 주십시요 하시던 거치른 들녘의 "
            "학보보지만 대학의 미래를 논의했읍니다."
        ),
    )
    patch_payload = json.dumps(
        {
            "article_id": "art_archaic",
            "corrections": [
                # 1. 옛 표기/맞춤법 현대화 교정 -> 차단되어야 함
                {"original_snippet": "잔듸가 파릇", "corrected_snippet": "잔디가 파릇", "reason": "'듸'를 '디'로 바로잡음"},
                {"original_snippet": "공부해 주십시요", "corrected_snippet": "공부해 주십시오", "reason": "'십시요'는 '십시오'의 오기"},
                {"original_snippet": "거치른 들녘", "corrected_snippet": "거친 들녘", "reason": "‘거칠다’의 관형사형 오기"},
                {"original_snippet": "논의했읍니다", "corrected_snippet": "논의했습니다", "reason": "옛 맞춤법 교정"},
                # 2. 단순 띄어쓰기 변경 -> 차단되어야 함
                {"original_snippet": "자리잡은 잔듸", "corrected_snippet": "자리 잡은 잔듸", "reason": "띄어쓰기"},
                # 3. 명백한 기계적 OCR 중복/활자 오독 -> 정상 적용되어야 함
                {"original_snippet": "땅에에 자리잡은", "corrected_snippet": "땅에 자리잡은", "reason": "중복된 조사 오독"},
                {"original_snippet": "학보보지만", "corrected_snippet": "학보사지만", "reason": "활자 오독"},
            ],
            "confidence_score": 0.95,
            "needs_reinspection": False,
        },
        ensure_ascii=False,
    )
    rep = verifier._parse_article_report(patch_payload, art, {"prompt_tokens": 10, "output_tokens": 10, "total_tokens": 20})
    # 옛 표기/띄어쓰기는 원문 그대로 보존
    assert "잔듸가" in rep.verified_body_text
    assert "주십시요" in rep.verified_body_text
    assert "거치른" in rep.verified_body_text
    assert "논의했읍니다" in rep.verified_body_text
    assert "자리잡은" in rep.verified_body_text
    # 명백한 기계적 오독만 적용
    assert "땅에 자리잡은" in rep.verified_body_text
    assert "학보사지만" in rep.verified_body_text
    assert rep.corrections_count == 2


@pytest.mark.anyio
async def test_exaone_429_retries_past_burst_with_cooldown(monkeypatch):
    import asyncio

    sleep_calls = []

    async def fake_sleep(sec):
        sleep_calls.append(sec)

    monkeypatch.setattr("gp_newspaper_ocr.engine.verifier.asyncio.sleep", fake_sleep)

    calls = {"n": 0}

    class FakeResp:
        def __init__(self, status_code, body_dict=None, headers=None):
            self.status_code = status_code
            self._body_dict = body_dict or {}
            self.headers = headers or {}
            self.text = json.dumps(self._body_dict, ensure_ascii=False)

        async def aread(self):
            return self.text.encode("utf-8")

        def json(self):
            return self._body_dict

        def raise_for_status(self):
            if self.status_code >= 400:
                req = httpx.Request("POST", "https://api.exaone.ai/v1/chat/completions")
                raise httpx.HTTPStatusError("429", request=req, response=self)

    class FakeClient:
        is_closed = False

        async def post(self, url, headers=None, json=None):
            calls["n"] += 1
            if calls["n"] <= 3:
                return FakeResp(429, {"error": "rate_limit"}, headers={"Retry-After": "1"})
            return FakeResp(
                200,
                {
                    "choices": [{"message": {"content": '{"article_id":"a1","corrections":[]}'}}],
                    "usage": {"prompt_tokens": 10, "output_tokens": 5, "total_tokens": 15},
                },
            )

    verifier = AITextVerifier(
        model_name="k-exaone_v2.5",
        exaone_api_key="test-key",
        exaone_min_interval_sec=0.0,
    )
    monkeypatch.setattr(verifier, "_get_async_client", lambda: FakeClient())
    txt, usage = await verifier._call_exaone_async("sys", "usr", max_tokens=2048)
    assert calls["n"] == 4
    assert len(sleep_calls) >= 3
    assert '"article_id":"a1"' in txt
    assert usage["total_tokens"] == 15


@pytest.mark.anyio
async def test_verifier_no_positional_overwrite_and_thoughts_tokens_and_timeout_no_cascade(monkeypatch):
    verifier = AITextVerifier(model_name="gemini-3.5-flash-lite", api_key="test-key")
    art1 = Article(id="art_01", headline="첫 기사", body_text="첫 번째 원문")
    art2 = Article(id="art_02", headline="둘째 기사", body_text="두 번째 원문")

    # 1. ID 불일치 보고서가 오더라도 위치 기반으로 다른 기사를 덮어쓰지 않아야 함
    wrong_id_rep = ArticleVerificationReport(
        article_id="art_99",
        original_headline="다른 기사",
        verified_headline="다른 기사",
        original_body_text="다른 본문",
        verified_body_text="잘못 덮어쓸 본문",
        has_corrections=True,
        corrections_count=1,
        confidence_score=0.99,
    )
    updated, corr_cnt, _ = verifier._apply_safe_updates([art1, art2], [wrong_id_rep])
    assert corr_cnt == 0
    assert updated[0].body_text == "첫 번째 원문"
    assert updated[1].body_text == "두 번째 원문"

    # 2. Gemini thoughts_token_count가 output_tokens에 정확히 합산되는지 확인
    fake_resp = SimpleNamespace(
        usage_metadata=SimpleNamespace(
            prompt_token_count=100,
            candidates_token_count=40,
            thoughts_token_count=60,
            total_token_count=200,
        )
    )
    usage = verifier._extract_gemini_usage(fake_resp)
    assert usage["output_tokens"] == 100
    assert usage["total_tokens"] == 200
    assert usage["thoughts_tokens"] == 60

    # 3. 청크 타임아웃 시 연쇄 개별 기사 폴백(verify_page_articles_async)을 호출하지 않아야 함
    ex_ver = AITextVerifier(model_name="k-exaone_v2.5", exaone_api_key="test-key", exaone_min_interval_sec=0.0)
    fallback_called = {"n": 0}

    async def fail_timeout(*args, **kwargs):
        raise httpx.ReadTimeout("timeout")

    async def track_fallback(*args, **kwargs):
        fallback_called["n"] += 1
        raise AssertionError("타임아웃 시 연쇄 개별 폴백이 호출되면 안 됩니다")

    monkeypatch.setattr(ex_ver, "_verify_chunk_batch_async", fail_timeout)
    monkeypatch.setattr(ex_ver, "verify_page_articles_async", track_fallback)

    page = PageLayoutResult(issue_date="1979-05-28", page_num=1, articles=[art1, art2])
    out_p, out_sum = await ex_ver.verify_page_articles_batch_async(page)
    assert fallback_called["n"] == 0
    assert out_p.articles[0].body_text == "첫 번째 원문"
    assert all(r.needs_reinspection for r in out_sum.articles_reports)


@pytest.mark.anyio
async def test_gemini_verifier_patch_thinking_off_and_integrated_captions():
    from types import SimpleNamespace
    from gp_newspaper_ocr.models.schemas import ImageAsset

    ver = AITextVerifier(api_key="dummy-key", model_name="gemini-3.8-flash")
    seen_configs = []

    async def fake_gen_content(**kwargs):
        seen_configs.append(kwargs["config"])
        payload = {
            "page_id": "1988-05-15_p1",
            "articles_reports": [
                {
                    "article_id": "art_01",
                    "headline_correction": None,
                    "subtitle_correction": None,
                    "corrections": [
                        {"original_snippet": "대합의 학생들", "corrected_snippet": "대학의 학생들", "reason": "오독"}
                    ],
                    "confidence_score": 0.98,
                    "needs_reinspection": False,
                }
            ],
            "captions": [
                {
                    "asset_id": "img_01",
                    "corrections": [
                        {"original_snippet": "대합 축제", "corrected_snippet": "대학 축제", "reason": "오독"}
                    ],
                }
            ],
        }
        meta = SimpleNamespace(prompt_token_count=100, candidates_token_count=40, thoughts_token_count=0, total_token_count=140)
        return SimpleNamespace(text=json.dumps(payload, ensure_ascii=False), usage_metadata=meta)

    ver.client = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=fake_gen_content)))
    page = PageLayoutResult(
        issue_date="1988-05-15",
        page_num=1,
        articles=[Article(id="art_01", headline="제목", body_text="어제 대합의 학생들 모임이 열렸다.")],
        visual_assets=[ImageAsset(id="img_01", asset_type="photo", caption="▲ 대합 축제 현장")],
    )
    updated_page, summary = await ver.verify_page_articles_batch_async(page, include_captions=True)
    assert "대학의 학생들" in updated_page.articles[0].body_text
    assert updated_page.visual_assets[0].caption == "▲ 대학 축제 현장"
    assert getattr(summary, "_captions_applied", False) is True
    assert len(seen_configs) == 1
    assert getattr(seen_configs[0], "thinking_config", None) is not None

