from __future__ import annotations

import json
import re
import asyncio
from typing import Optional, List, Dict, Any, Tuple
from pydantic import BaseModel, Field, PrivateAttr

from google import genai
from google.genai import types

from gp_newspaper_ocr.config import settings
from gp_newspaper_ocr.models.schemas import Article, PageLayoutResult


class OCRCorrectionItem(BaseModel):
    """개별 오탈자/오독 교정 내역"""
    original_snippet: str = Field(description="오류가 있던 원문 텍스트 단편")
    corrected_snippet: str = Field(description="교정된 텍스트 단편")
    reason: str = Field(description="교정 사유 (예: '잉크 번짐으로 인한 대학->대합 오타 교정')")
    severity: str = Field(default="ocr_glyph_error", description="typo | ocr_glyph_error | formatting | severe")


class ArticleVerificationReport(BaseModel):
    """단일 기사에 대한 AI 텍스트 검증 및 교열 결과"""
    article_id: str
    original_headline: str
    verified_headline: str
    original_subtitle: Optional[str] = None
    verified_subtitle: Optional[str] = None
    original_body_text: str
    verified_body_text: str
    has_corrections: bool
    corrections_count: int = 0
    corrections: List[OCRCorrectionItem] = Field(default_factory=list)
    confidence_score: float = Field(default=1.0, ge=0.0, le=1.0, description="텍스트 신뢰도 점수 (0.0~1.0)")
    needs_reinspection: bool = Field(default=False, description="텍스트 훼손이 심해 재점검이 필요한지 여부")
    reinspection_reason: Optional[str] = None
    review_notes: str = ""
    _usage: dict = PrivateAttr(default_factory=dict)

    def __init__(self, **data: Any):
        u = data.pop("usage", None)
        super().__init__(**data)
        if u is not None:
            self._usage = u

    @property
    def usage(self) -> dict:
        return self._usage

    @usage.setter
    def usage(self, value: dict) -> None:
        self._usage = value


class PageVerificationSummary(BaseModel):
    """한 지면 전체 기사의 AI 검증 종합 요약"""
    page_id: str
    total_articles: int
    corrected_articles_count: int
    total_corrections: int
    articles_reports: List[ArticleVerificationReport]
    _total_usage: dict = PrivateAttr(default_factory=dict)

    def __init__(self, **data: Any):
        u = data.pop("total_usage", None)
        super().__init__(**data)
        if u is not None:
            self._total_usage = u

    @property
    def total_usage(self) -> dict:
        return self._total_usage

    @total_usage.setter
    def total_usage(self, value: dict) -> None:
        self._total_usage = value


VERIFIER_SYSTEM_PROMPT = """당신은 대한민국 과거 대학신문(1980년대~1990년대) 및 역사 기록물 디지털 아카이빙을 위한 최고 수준의 신문 교열 전문 AI입니다.
입력된 기사 텍스트는 수십 년 전 신문 활자본 스캔 이미지에서 OCR 모델이 1차 추출한 결과물입니다.
스캔 노이즈, 인쇄 잉크 번짐, 활자 마모, 단(column) 줄바꿈 등으로 인해 미세한 문자 오인식(OCR Typo/Glyph Error)이 발생할 수 있습니다.

[교열 및 검증 핵심 원칙]
1. 문맥적 정합성 및 OCR 오독 교정:
   - 전후 문맥상 명백한 활자 오독(예: '대학' -> '대합', '물리학과' -> '물리화과', '총장' -> '총정')을 정확히 찾아 교정하십시오.
   - 당시 대학 조직(총학생회, 학과평가, 교수협의회, 단과대명, 학과명 등)과 고유명사의 정확성을 복원하십시오.
2. 기계적 글자 깨짐 및 자모 분리 교정:
   - 인쇄 노이즈나 인코딩 오류로 자모가 분리되거나 특수문자가 섞인 경우 본래 단어로 복원하십시오.
3. 칼럼 줄바꿈 단어 결합:
   - 신문 조판 특성상 단어 중간에 어색하게 개행이 들어간 경우 자연스럽게 결합하십시오.
4. 원문 사실 및 문체 훼손 금지 (가장 중요):
   - 기사의 본래 사실이나 기자가 서술한 내용, 1990년대 당시의 문체/어휘를 임의로 요약, 윤색하거나 왜곡하지 마십시오.
   - 절대 새로운 사실을 지어내지(환각) 마십시오.
   - 오직 '명백한 기계적 활자 오탈자/오독'만 최소한으로 정밀 교정하십시오.
5. 국한문 혼용 한자(漢字) 독음 병기 복원:
   - 본문이나 제목에 한자(漢字)가 단독으로 쓰이고 뒤에 한글 괄호 독음이 없는 경우, 문맥에 맞는 정확한 한글 독음을 괄호 병기하십시오 (예: '總學生會' ➔ '總學生會(총학생회)', '敎授' ➔ '敎授(교수)').
   - 이미 괄호 병기된 한자는 중복 병기하지 마십시오.
6. 재점검(needs_reinspection) 판정:
   - 본문 중간이 크게 누락되었거나 판독 불가 문자가 다수 있어 이미지 원본 재확인이 필수적인 경우 needs_reinspection을 true로 설정하고 사유를 명시하십시오.
"""


import logging
import time

logger = logging.getLogger(__name__)


def is_transient_api_error(exc: Exception) -> bool:
    """503, 429, 500, Deadline expired 등 일시적인 네트워크/API 과부하 오류인지 확인합니다."""
    msg = str(exc).lower()
    transient_indicators = [
        "503",
        "deadline expired",
        "unavailable",
        "resource_exhausted",
        "rate limit",
        "429",
        "500",
        "502",
        "504",
        "connection reset",
        "timed out",
        "timeout",
    ]
    return any(ind in msg for ind in transient_indicators)


class AITextVerifier:
    """Gemini 3.8 Flash를 활용한 고정밀 신문 OCR 텍스트 검증 및 교열 엔진."""

    # 텍스트 검증용 HTTP 타임아웃 (120초)
    DEFAULT_TIMEOUT_MS = 120000

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        mock_mode: bool = False,
    ):
        self.api_key = api_key or settings.gemini_api_key
        self.model_name = model_name or settings.verifier_model or settings.default_model
        self.mock_mode = mock_mode or (self.api_key.upper() == "MOCK") or ("mock" in self.model_name.lower())

        self.last_usage: Optional[Dict[str, int]] = None

        if self.mock_mode or not self.api_key:
            self.client = None
        else:
            http_options = types.HttpOptions(timeout=self.DEFAULT_TIMEOUT_MS)
            self.client = genai.Client(api_key=self.api_key, http_options=http_options)

    def _ensure_client(self) -> genai.Client:
        if self.client is None:
            if not self.api_key:
                raise ValueError("Gemini API 키가 설정되지 않았습니다.")
            http_options = types.HttpOptions(timeout=self.DEFAULT_TIMEOUT_MS)
            self.client = genai.Client(api_key=self.api_key, http_options=http_options)
        return self.client

    def _clean_json_text(self, text: str) -> str:
        text = text.strip()
        if text.startswith("```"):
            text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
            text = re.sub(r"\n?```$", "", text)
        return text.strip()

    def _mock_verify(self, article: Article) -> ArticleVerificationReport:
        # Mock 검증 시뮬레이션
        corrections = []
        body_text = article.body_text
        if "대합의" in body_text:
            corrections.append(OCRCorrectionItem(
                original_snippet="대합의",
                corrected_snippet="대학의",
                reason="잉크 번짐으로 인한 '대학' -> '대합' 오독 교정",
                severity="ocr_glyph_error",
            ))
            body_text = body_text.replace("대합의", "대학의")

        return ArticleVerificationReport(
            article_id=article.id,
            original_headline=article.headline,
            verified_headline=article.headline,
            original_subtitle=article.subtitle,
            verified_subtitle=article.subtitle,
            original_body_text=article.body_text,
            verified_body_text=body_text,
            has_corrections=len(corrections) > 0,
            corrections_count=len(corrections),
            corrections=corrections,
            confidence_score=0.98 if len(corrections) > 0 else 1.0,
            needs_reinspection=False,
            review_notes="모의 검증 완료",
            usage={"prompt_tokens": 400, "output_tokens": 150, "total_tokens": 550},
        )

    def _sanitize_report(self, report: ArticleVerificationReport, article: Article) -> ArticleVerificationReport:
        """
        숫자, 연도, 통계 수치 변조 감지 시 안전 가드레일:
        아라비아 숫자가 변경된 경우 자동으로 needs_reinspection을 활성화하고
        해당 교정 항목을 'sensitive_number_change'로 표시합니다.
        """
        sensitive_changes = []
        for c in report.corrections:
            orig_nums = re.findall(r"\d+", c.original_snippet)
            corr_nums = re.findall(r"\d+", c.corrected_snippet)
            if orig_nums != corr_nums:
                c.severity = "sensitive_number_change"
                sensitive_changes.append(f"숫자/연도 변경 감지: '{c.original_snippet}' ➔ '{c.corrected_snippet}'")

        if sensitive_changes:
            report.needs_reinspection = True
            prefix = (report.reinspection_reason + "; ") if report.reinspection_reason else ""
            report.reinspection_reason = prefix + ", ".join(sensitive_changes)

        return report

    def verify_article(
        self,
        article: Article,
        page_context: str = "",
    ) -> ArticleVerificationReport:
        """단일 기사의 헤드라인, 부제, 본문을 검증하고 교정 보고서를 반환합니다."""
        if self.mock_mode:
            rep = self._mock_verify(article)
            return self._sanitize_report(rep, article)

        client = self._ensure_client()

        user_content = f"""[검증 대상 기사 메타데이터]
- 기사 ID: {article.id}
- 지면 컨텍스트: {page_context}
- 카테고리: {article.category}

[헤드라인 원문]
{article.headline}

[부제 원문]
{article.subtitle or "(부제 없음)"}

[본문 원문]
{article.body_text}

위 기사의 OCR 텍스트를 철저히 검수하여 오탈자, 오독, 깨진 문자를 교정하고, 국한문 혼용 한자(漢字)에 문맥에 맞는 한글 독음을 괄호 병기하여(예: 總學生會 ➔ 總學生會(총학생회)) 정형화된 JSON 보고서로 응답하십시오.
주의: 숫자, 통계치, 인명은 임의로 수정하지 마십시오. 의심되는 경우 needs_reinspection을 true로 설정하십시오."""

        config = types.GenerateContentConfig(
            system_instruction=VERIFIER_SYSTEM_PROMPT,
            response_mime_type="application/json",
            response_schema=ArticleVerificationReport,
            temperature=0.1,
        )

        response = None
        delay = 2.0
        for attempt in range(1, 4):
            try:
                response = client.models.generate_content(
                    model=self.model_name,
                    contents=[user_content],
                    config=config,
                )
                break
            except Exception as e:
                if attempt < 3 and is_transient_api_error(e):
                    logger.warning(
                        f"[AITextVerifier] 기사 검증 호출 일시적 오류({e}). {delay:.1f}초 후 재시도 ({attempt}/3)..."
                    )
                    time.sleep(delay)
                    delay *= 2.0
                else:
                    logger.error(f"[AITextVerifier] 기사 검증 실패: {e}")
                    raise

        usage_info = {}
        if hasattr(response, "usage_metadata") and response.usage_metadata:
            usage_info = {
                "prompt_tokens": getattr(response.usage_metadata, "prompt_token_count", 0) or 0,
                "output_tokens": getattr(response.usage_metadata, "candidates_token_count", 0) or 0,
                "total_tokens": getattr(response.usage_metadata, "total_token_count", 0) or 0,
            }
            self.last_usage = usage_info

        cleaned_json = self._clean_json_text(response.text or "{}")
        try:
            rep = ArticleVerificationReport.model_validate_json(cleaned_json)
        except Exception:
            parsed = json.loads(cleaned_json)
            rep = ArticleVerificationReport.model_validate(parsed)

        rep.usage = usage_info
        return self._sanitize_report(rep, article)

    async def verify_article_async(
        self,
        article: Article,
        page_context: str = "",
    ) -> ArticleVerificationReport:
        """비동기 방식으로 단일 기사를 검증합니다."""
        if self.mock_mode:
            await asyncio.sleep(0.1)
            self.last_usage = {"prompt_tokens": 400, "output_tokens": 150, "total_tokens": 550}
            rep = self._mock_verify(article)
            return self._sanitize_report(rep, article)

        client = self._ensure_client()

        user_content = f"""[검증 대상 기사 메타데이터]
- 기사 ID: {article.id}
- 지면 컨텍스트: {page_context}
- 카테고리: {article.category}

[헤드라인 원문]
{article.headline}

[부제 원문]
{article.subtitle or "(부제 없음)"}

[본문 원문]
{article.body_text}

위 기사의 OCR 텍스트를 철저히 검수하여 오탈자, 오독, 깨진 문자를 교정하고, 국한문 혼용 한자(漢字)에 문맥에 맞는 한글 독음을 괄호 병기하여(예: 總學生會 ➔ 總學生會(총학생회)) 정형화된 JSON 보고서로 응답하십시오.
주의: 숫자, 통계치, 인명은 임의로 수정하지 마십시오. 의심되는 경우 needs_reinspection을 true로 설정하십시오."""

        config = types.GenerateContentConfig(
            system_instruction=VERIFIER_SYSTEM_PROMPT,
            response_mime_type="application/json",
            response_schema=ArticleVerificationReport,
            temperature=0.1,
        )

        response = None
        delay = 2.0
        for attempt in range(1, 4):
            try:
                response = await client.aio.models.generate_content(
                    model=self.model_name,
                    contents=[user_content],
                    config=config,
                )
                break
            except Exception as e:
                if attempt < 3 and is_transient_api_error(e):
                    logger.warning(
                        f"[AITextVerifier] 기사 비동기 검증 일시적 오류({e}). {delay:.1f}초 후 재시도 ({attempt}/3)..."
                    )
                    await asyncio.sleep(delay)
                    delay *= 2.0
                else:
                    logger.error(f"[AITextVerifier] 기사 비동기 검증 실패: {e}")
                    raise

        usage_info = {}
        if hasattr(response, "usage_metadata") and response.usage_metadata:
            usage_info = {
                "prompt_tokens": getattr(response.usage_metadata, "prompt_token_count", 0) or 0,
                "output_tokens": getattr(response.usage_metadata, "candidates_token_count", 0) or 0,
                "total_tokens": getattr(response.usage_metadata, "total_token_count", 0) or 0,
            }
            self.last_usage = usage_info

        cleaned_json = self._clean_json_text(response.text or "{}")
        try:
            rep = ArticleVerificationReport.model_validate_json(cleaned_json)
        except Exception:
            parsed = json.loads(cleaned_json)
            rep = ArticleVerificationReport.model_validate(parsed)

        rep.usage = usage_info
        return self._sanitize_report(rep, article)

    def verify_page_articles(
        self,
        page_result: PageLayoutResult,
    ) -> Tuple[PageLayoutResult, PageVerificationSummary]:
        """
        한 지면 내의 모든 기사를 순차 검증하여 교정된 PageLayoutResult와 검증 요약을 반환합니다.
        (안전 규칙: 명백한 활자 오독만 자동 적용, 숫자 변경이나 재점검 필요 건은 원문 보존 후 검수 플래그)
        """
        page_context = f"{page_result.masthead or ''} {page_result.issue_date or ''} 제{page_result.issue_number or ''} {page_result.page_num or 1}면"
        reports: List[ArticleVerificationReport] = []
        updated_articles: List[Article] = []

        total_corrections = 0
        corrected_articles_count = 0

        for art in page_result.articles:
            rep = self.verify_article(art, page_context=page_context)
            reports.append(rep)

            if rep.has_corrections:
                corrected_articles_count += 1
                total_corrections += rep.corrections_count

                # 안전 자동 적용: 재점검이 필요 없고 신뢰도 0.8 이상인 안전한 활자 교열만 자동 적용
                if not rep.needs_reinspection and rep.confidence_score >= 0.8:
                    updated_art = art.model_copy(update={
                        "headline": rep.verified_headline,
                        "subtitle": rep.verified_subtitle if rep.verified_subtitle else art.subtitle,
                        "body_text": rep.verified_body_text,
                    })
                    updated_articles.append(updated_art)
                else:
                    # 숫자 변경 등 민감 변조 의심 시 원문 유지 (사람이 QA 탭에서 확인 후 수동 적용)
                    updated_articles.append(art)
            else:
                updated_articles.append(art)

        tot_p = sum(r.usage.get("prompt_tokens", 0) for r in reports)
        tot_o = sum(r.usage.get("output_tokens", 0) for r in reports)
        tot_t = sum(r.usage.get("total_tokens", 0) for r in reports)
        page_usage = {"prompt_tokens": tot_p, "output_tokens": tot_o, "total_tokens": tot_t}
        self.last_usage = page_usage

        updated_page_result = page_result.model_copy(update={"articles": updated_articles})
        summary = PageVerificationSummary(
            page_id=f"{page_result.issue_date}_p{page_result.page_num}",
            total_articles=len(page_result.articles),
            corrected_articles_count=corrected_articles_count,
            total_corrections=total_corrections,
            articles_reports=reports,
            total_usage=page_usage,
        )
        return updated_page_result, summary

    async def verify_page_articles_async(
        self,
        page_result: PageLayoutResult,
        max_concurrency: int = 3,
    ) -> Tuple[PageLayoutResult, PageVerificationSummary]:
        """
        지면 내의 모든 기사를 비동기 병렬로 검증합니다.
        """
        page_context = f"{page_result.masthead or ''} {page_result.issue_date or ''} 제{page_result.issue_number or ''} {page_result.page_num or 1}면"
        sem = asyncio.Semaphore(max_concurrency)

        async def _run_single(art: Article):
            async with sem:
                return await self.verify_article_async(art, page_context=page_context)

        tasks = [_run_single(art) for art in page_result.articles]
        reports: List[ArticleVerificationReport] = await asyncio.gather(*tasks)

        updated_articles: List[Article] = []
        total_corrections = 0
        corrected_articles_count = 0

        for art, rep in zip(page_result.articles, reports):
            if rep.has_corrections:
                corrected_articles_count += 1
                total_corrections += rep.corrections_count

                if not rep.needs_reinspection and rep.confidence_score >= 0.8:
                    updated_art = art.model_copy(update={
                        "headline": rep.verified_headline,
                        "subtitle": rep.verified_subtitle if rep.verified_subtitle else art.subtitle,
                        "body_text": rep.verified_body_text,
                    })
                    updated_articles.append(updated_art)
                else:
                    updated_articles.append(art)
            else:
                updated_articles.append(art)

        tot_p = sum(r.usage.get("prompt_tokens", 0) for r in reports)
        tot_o = sum(r.usage.get("output_tokens", 0) for r in reports)
        tot_t = sum(r.usage.get("total_tokens", 0) for r in reports)
        page_usage = {"prompt_tokens": tot_p, "output_tokens": tot_o, "total_tokens": tot_t}
        self.last_usage = page_usage

        updated_page_result = page_result.model_copy(update={"articles": updated_articles})
        summary = PageVerificationSummary(
            page_id=f"{page_result.issue_date}_p{page_result.page_num}",
            total_articles=len(page_result.articles),
            corrected_articles_count=corrected_articles_count,
            total_corrections=total_corrections,
            articles_reports=reports,
            total_usage=page_usage,
        )
        return updated_page_result, summary

    async def verify_page_articles_batch_async(
        self,
        page_result: PageLayoutResult,
    ) -> Tuple[PageLayoutResult, PageVerificationSummary]:
        """
        [고속·저비용 최적화] 지면 내의 모든 기사를 단 1회의 API 호출로 일괄 교열합니다.
        - API 호출 횟수를 기사 N개당 N회 -> 단 1회로 80~90% 절감하여 429 Rate Limit을 원천 차단합니다.
        - 오류 발생 시 기존 개별 기사 병렬 호출 방식으로 안전하게 폴백합니다.
        """
        if not page_result.articles:
            empty_summary = PageVerificationSummary(
                page_id=f"{page_result.issue_date}_p{page_result.page_num}",
                total_articles=0,
                corrected_articles_count=0,
                total_corrections=0,
                articles_reports=[],
                total_usage={},
            )
            return page_result, empty_summary

        if self.mock_mode:
            return await self.verify_page_articles_async(page_result)

        client = self._ensure_client()
        page_context = f"{page_result.masthead or ''} {page_result.issue_date or ''} 제{page_result.issue_number or ''} {page_result.page_num or 1}면"

        articles_payload = []
        for a in page_result.articles:
            articles_payload.append({
                "article_id": a.id,
                "headline": a.headline,
                "subtitle": a.subtitle or "",
                "category": a.category or "일반",
                "body_text": a.body_text,
            })

        user_content = f"""[검증 대상 지면 컨텍스트]
{page_context}
총 기사 수: {len(page_result.articles)}개

[지면 내 전체 기사 목록]
{json.dumps(articles_payload, ensure_ascii=False, indent=2)}

위 지면의 모든 기사 OCR 텍스트를 철저히 검수하여 오탈자, 오독, 깨진 문자를 교정하고,
국한문 혼용 한자(漢字)에 문맥에 맞는 한글 독음을 괄호 병기하여(예: 總學生會 ➔ 總學生會(총학생회))
각 기사별 ArticleVerificationReport를 포함하는 PageVerificationSummary 규격의 JSON 보고서로 일괄 응답하십시오.
주의: 숫자, 통계치, 인명은 임의로 수정하지 마십시오. 의심되는 경우 needs_reinspection을 true로 설정하십시오."""

        config = types.GenerateContentConfig(
            system_instruction=VERIFIER_SYSTEM_PROMPT,
            response_mime_type="application/json",
            response_schema=PageVerificationSummary,
            temperature=0.1,
        )

        try:
            response = None
            delay = 2.0
            for attempt in range(1, 4):
                try:
                    response = await client.aio.models.generate_content(
                        model=self.model_name,
                        contents=[user_content],
                        config=config,
                    )
                    break
                except Exception as e:
                    if attempt < 3 and is_transient_api_error(e):
                        logger.warning(f"[AITextVerifier] 지면 일괄 교열 일시적 오류({e}). {delay:.1f}초 후 재시도...")
                        await asyncio.sleep(delay)
                        delay *= 2.0
                    else:
                        raise

            usage_info = {}
            if hasattr(response, "usage_metadata") and response.usage_metadata:
                usage_info = {
                    "prompt_tokens": getattr(response.usage_metadata, "prompt_token_count", 0) or 0,
                    "output_tokens": getattr(response.usage_metadata, "candidates_token_count", 0) or 0,
                    "total_tokens": getattr(response.usage_metadata, "total_token_count", 0) or 0,
                }
                self.last_usage = usage_info

            cleaned_json = self._clean_json_text(response.text or "{}")
            try:
                summary = PageVerificationSummary.model_validate_json(cleaned_json)
            except Exception:
                parsed = json.loads(cleaned_json)
                summary = PageVerificationSummary.model_validate(parsed)

            summary.total_usage = usage_info

            # 보고서 매핑 및 기사 갱신
            report_by_id = {r.article_id: self._sanitize_report(r, next((a for a in page_result.articles if a.id == r.article_id), page_result.articles[0])) for r in summary.articles_reports}
            updated_articles: List[Article] = []

            for art in page_result.articles:
                if art.id in report_by_id:
                    rep = report_by_id[art.id]
                    if rep.has_corrections and not rep.needs_reinspection and rep.confidence_score >= 0.8:
                        updated_articles.append(art.model_copy(update={
                            "headline": rep.verified_headline,
                            "subtitle": rep.verified_subtitle if rep.verified_subtitle else art.subtitle,
                            "body_text": rep.verified_body_text,
                        }))
                    else:
                        updated_articles.append(art)
                else:
                    updated_articles.append(art)

            updated_page_result = page_result.model_copy(update={"articles": updated_articles})
            return updated_page_result, summary

        except Exception as e:
            logger.warning(f"[AITextVerifier] 지면 일괄 교열 실패({e}) -> 개별 기사 병렬 교열 방식으로 자동 폴백합니다.")
            return await self.verify_page_articles_async(page_result)
