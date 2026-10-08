from __future__ import annotations

import json
import re
import asyncio
from pathlib import Path
from typing import Optional, Union, List
from PIL import Image

from google import genai
from google.genai import types

from gp_newspaper_ocr.config import settings
from gp_newspaper_ocr.models.schemas import (
    Point,
    Box,
    LayoutSegment,
    ContinuationInfo,
    Article,
    ImageAsset,
    StandaloneContent,
    PageLayoutResult,
)
from gp_newspaper_ocr.engine.prompts import SYSTEM_INSTRUCTION, USER_PROMPT_TEMPLATE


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


class GeminiVisionEngine:
    """Gemini VLM을 호출하여 신문 지면 레이아웃 분석 및 구조화 데이터를 추출하는 엔진."""

    # 고밀도 신문 이미지 분석을 고려한 HTTP 타임아웃 (180초 = 180,000ms)
    DEFAULT_TIMEOUT_MS = 180000
    # API 전송 시 안정적인 처리를 위한 최대 해상도 상한 (가로/세로 최대 4096px - 고밀도 한자 판독성 보존)
    MAX_IMAGE_DIMENSION = 4096

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        mock_mode: bool = False,
    ):
        self.api_key = api_key or settings.gemini_api_key
        self.model_name = model_name or settings.default_model
        self.mock_mode = mock_mode or (self.api_key.upper() == "MOCK") or ("mock" in self.model_name.lower())

        if self.mock_mode or not self.api_key:
            self.client = None
        else:
            http_options = types.HttpOptions(timeout=self.DEFAULT_TIMEOUT_MS)
            self.client = genai.Client(api_key=self.api_key, http_options=http_options)

    def _ensure_client(self) -> genai.Client:
        if self.client is None:
            if not self.api_key:
                raise ValueError("Gemini API 키가 설정되지 않았습니다. .env 파일이나 대시보드에서 API 키를 입력해주세요.")
            http_options = types.HttpOptions(timeout=self.DEFAULT_TIMEOUT_MS)
            self.client = genai.Client(api_key=self.api_key, http_options=http_options)
        return self.client

    def _load_image(self, image_input: Union[Image.Image, Path, str]) -> Image.Image:
        """입력된 경로 또는 이미지를 PIL Image(RGB)로 통일하고, 초고해상도인 경우 최적 크기로 조정합니다."""
        if isinstance(image_input, (str, Path)):
            img = Image.open(image_input)
        elif isinstance(image_input, Image.Image):
            img = image_input
        else:
            raise TypeError(f"지원하지 않는 이미지 입력 타입: {type(image_input)}")

        # CMYK 또는 RGBA 모드를 RGB로 정규화
        if img.mode != "RGB":
            img = img.convert("RGB")

        # 최대 변 길이가 MAX_IMAGE_DIMENSION을 초과할 경우 비율 유지 축소
        max_dim = max(img.width, img.height)
        if max_dim > self.MAX_IMAGE_DIMENSION:
            scale = self.MAX_IMAGE_DIMENSION / max_dim
            new_w = int(img.width * scale)
            new_h = int(img.height * scale)
            logger.info(
                f"[GeminiVisionEngine] 이미지 최적화 축소: {img.width}x{img.height} -> {new_w}x{new_h}"
            )
            img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)

        return img

    def _clean_json_text(self, text: str) -> str:
        """응답 텍스트에서 마크다운 코드 블록(```json ... ```)을 제거합니다."""
        text = text.strip()
        if text.startswith("```"):
            text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
            text = re.sub(r"\n?```$", "", text)
        return text.strip()

    def _create_mock_result(self, image_input: Union[Image.Image, Path, str]) -> PageLayoutResult:
        """오프라인 시뮬레이션 및 사전 검증용 정밀 모의 결과 반환."""
        page_num = 1
        if isinstance(image_input, (str, Path)):
            stem = Path(image_input).stem
            if "_p02" in stem:
                page_num = 2
            elif "_p03" in stem:
                page_num = 3

        return PageLayoutResult(
            issue_date="1988-05-15",
            page_num=page_num,
            issue_number=f"제{150 + page_num - 1}호",
            masthead="大學新聞",
            articles=[
                Article(
                    id="art_01",
                    headline="[학술 심포지엄] 21세기 대학 교육의 미래와 과제 심층 토론",
                    subtitle="- 전국 주요 대학 학장단 및 학자 150여 명 참석, 열띤 논의 이어져 -",
                    byline="김진우 학술전문기자",
                    category="학술/보도",
                    layout_segments=[
                        # L자형 기사 세그먼트 1 (사진 우측 상단 본문)
                        LayoutSegment(seq=1, box=Box(ymin=150, xmin=420, ymax=350, xmax=960)),
                        # L자형 기사 세그먼트 2 (사진 하단으로 넓어지는 전체 너비 본문)
                        LayoutSegment(seq=2, box=Box(ymin=370, xmin=40, ymax=510, xmax=960)),
                    ],
                    body_text=(
                        "지난 14일 본교 캠퍼스 본관 대강당에서 '21세기 대학 교육의 미래와 과제'를 대주제로 한 "
                        "전국 대학 학술 심포지엄이 성황리에 개막되었다.\n"
                        "이번 학술대회에는 전국 주요 대학 학장단과 학자 150여 명이 참석하여, 다가올 정보화 사회에서의 "
                        "대학의 역할과 교양 교육 개편 방안을 심도 있게 모색하였다. "
                        "기조연설에 나선 박 교수는 '대학은 단순한 지식 전달 공간을 넘어 전인적 비판 의식을 함양하는 "
                        "지성의 전당이어야 한다'고 역설하며 학제 개편의 시급성을 강조하였다."
                    ),
                    continuation=ContinuationInfo(
                        direction="to_page",
                        target_page=3,
                        note="3면에 계속",
                    ),
                    attached_image_ids=["img_01"],
                ),
                Article(
                    id="art_02",
                    headline="[문화 기획] 캠퍼스 낭만과 청년 예술의 발자취",
                    subtitle="80년대 대학가 소극장 운동과 대중문화의 교차로",
                    byline="이혜진 문화부 기자",
                    category="문화/기획",
                    layout_segments=[
                        LayoutSegment(seq=1, box=Box(ymin=530, xmin=300, ymax=720, xmax=960)),
                    ],
                    body_text=(
                        "대학가의 낭만과 청년 문화의 상징인 소극장 운동이 올해로 10주년을 맞았다. "
                        "기성 문화에 대한 저항과 새로운 예술적 시도로 출발했던 대학로 소극장들은 "
                        "이제 당대 젊은이들의 고민과 시대적 아픔을 공유하는 중심 문화 공간으로 자리매김했다."
                    ),
                    attached_image_ids=["img_02_nukki"],
                ),
            ],
            visual_assets=[
                ImageAsset(
                    id="img_01",
                    asset_type="photo",
                    shape_type="rectangle",
                    box=Box(ymin=150, xmin=50, ymax=340, xmax=400),
                    caption="▲ 지난 14일 본관 대강당에서 열린 심포지엄에서 기조연설을 경청하는 참석자들.",
                    context_text="심포지엄 개회식 현장",
                ),
                ImageAsset(
                    id="img_02_nukki",
                    asset_type="illustration",
                    shape_type="irregular",
                    box=Box(ymin=560, xmin=80, ymax=700, xmax=280),
                    polygon=[
                        Point(x=150, y=570),
                        Point(x=240, y=560),
                        Point(x=280, y=610),
                        Point(x=260, y=670),
                        Point(x=190, y=695),
                        Point(x=110, y=660),
                        Point(x=90, y=610),
                    ],
                    caption="캠퍼스 예술을 형상화한 실루엣 누끼 삽화",
                ),
            ],
            standalone_contents=[
                StandaloneContent(
                    id="ad_01",
                    content_type="advertisement",
                    title="【 대학 서림 신간 안내 】",
                    body_text="신학기 전공 학술서 및 어학 교재 특별 보급전. 학생회관 1층 대학서림.",
                    box=Box(ymin=740, xmin=40, ymax=960, xmax=960),
                )
            ],
            scan_quality_notes="원고 지면 전반적 보존 양호. 접힘부 경미한 음영 감지됨.",
        )

    def analyze_page(
        self,
        image_input: Union[Image.Image, Path, str],
        custom_prompt: Optional[str] = None,
        system_instruction: Optional[str] = None,
        max_retries: int = 3,
    ) -> PageLayoutResult:
        """
        신문 지면 이미지를 분석하여 PageLayoutResult 구조화 객체로 반환합니다.
        일시적 503 / 429 / Deadline Expired 에러 발생 시 지수 백오프로 자동 재시도합니다.
        """
        if self.mock_mode:
            return self._create_mock_result(image_input)

        client = self._ensure_client()
        image = self._load_image(image_input)

        user_prompt = custom_prompt or USER_PROMPT_TEMPLATE
        sys_inst = system_instruction or SYSTEM_INSTRUCTION

        config = types.GenerateContentConfig(
            system_instruction=sys_inst,
            response_mime_type="application/json",
            response_schema=PageLayoutResult,
            temperature=0.1,  # 레이아웃 분석 및 좌표 추출 정확도를 위한 낮은 온도
            max_output_tokens=65536,
        )

        response = None
        delay = 2.0
        for attempt in range(1, max_retries + 1):
            try:
                response = client.models.generate_content(
                    model=self.model_name,
                    contents=[image, user_prompt],
                    config=config,
                )
                break
            except Exception as e:
                if attempt < max_retries and is_transient_api_error(e):
                    logger.warning(
                        f"[GeminiVisionEngine] Gemini 호출 일시적 오류({e}). {delay:.1f}초 후 재시도 ({attempt}/{max_retries})..."
                    )
                    time.sleep(delay)
                    delay *= 2.0
                else:
                    logger.error(f"[GeminiVisionEngine] Gemini 분석 호출 실패: {e}")
                    raise

        usage_info = {}
        if hasattr(response, "usage_metadata") and response.usage_metadata:
            usage_info = {
                "prompt_tokens": getattr(response.usage_metadata, "prompt_token_count", 0) or 0,
                "output_tokens": getattr(response.usage_metadata, "candidates_token_count", 0) or 0,
                "total_tokens": getattr(response.usage_metadata, "total_token_count", 0) or 0,
            }
            self.last_usage = usage_info

        raw_text = response.text or ""
        cleaned_json = self._clean_json_text(raw_text)

        try:
            res = PageLayoutResult.model_validate_json(cleaned_json)
        except Exception as e:
            try:
                parsed_dict = json.loads(cleaned_json)
                res = PageLayoutResult.model_validate(parsed_dict)
            except Exception:
                raise ValueError(
                    f"Gemini 응답을 PageLayoutResult 스키마로 변환하는데 실패했습니다.\n"
                    f"원인: {e}\n"
                    f"원본 응답 앞 500자: {raw_text[:500]}"
                )

        res._usage = usage_info
        return res

    async def analyze_page_async(
        self,
        image_input: Union[Image.Image, Path, str],
        custom_prompt: Optional[str] = None,
        system_instruction: Optional[str] = None,
        max_retries: int = 3,
    ) -> PageLayoutResult:
        """
        비동기 방식으로 지면 이미지를 분석합니다 (배치 오케스트레이터 연동용).
        일시적 503 / 429 / Deadline Expired 에러 발생 시 비동기 지수 백오프로 재시도합니다.
        """
        if self.mock_mode:
            await asyncio.sleep(0.3)  # 비동기 지연 시뮬레이션
            mock_usage = {"prompt_tokens": 1200, "output_tokens": 850, "total_tokens": 2050}
            self.last_usage = mock_usage
            res = self._create_mock_result(image_input)
            res._usage = mock_usage
            return res

        client = self._ensure_client()
        image = self._load_image(image_input)

        user_prompt = custom_prompt or USER_PROMPT_TEMPLATE
        sys_inst = system_instruction or SYSTEM_INSTRUCTION

        config = types.GenerateContentConfig(
            system_instruction=sys_inst,
            response_mime_type="application/json",
            response_schema=PageLayoutResult,
            temperature=0.1,
            max_output_tokens=65536,
        )

        response = None
        delay = 2.0
        for attempt in range(1, max_retries + 1):
            try:
                response = await client.aio.models.generate_content(
                    model=self.model_name,
                    contents=[image, user_prompt],
                    config=config,
                )
                break
            except Exception as e:
                if attempt < max_retries and is_transient_api_error(e):
                    logger.warning(
                        f"[GeminiVisionEngine] Gemini 비동기 호출 일시적 오류({e}). {delay:.1f}초 후 재시도 ({attempt}/{max_retries})..."
                    )
                    await asyncio.sleep(delay)
                    delay *= 2.0
                else:
                    logger.error(f"[GeminiVisionEngine] Gemini 비동기 분석 호출 실패: {e}")
                    raise

        usage_info = {}
        if hasattr(response, "usage_metadata") and response.usage_metadata:
            usage_info = {
                "prompt_tokens": getattr(response.usage_metadata, "prompt_token_count", 0) or 0,
                "output_tokens": getattr(response.usage_metadata, "candidates_token_count", 0) or 0,
                "total_tokens": getattr(response.usage_metadata, "total_token_count", 0) or 0,
            }
            self.last_usage = usage_info

        raw_text = response.text or ""
        cleaned_json = self._clean_json_text(raw_text)

        try:
            res = PageLayoutResult.model_validate_json(cleaned_json)
        except Exception as e:
            try:
                parsed_dict = json.loads(cleaned_json)
                res = PageLayoutResult.model_validate(parsed_dict)
            except Exception:
                raise ValueError(
                    f"Gemini 비동기 응답을 PageLayoutResult 스키마로 변환하는데 실패했습니다.\n"
                    f"원인: {e}\n"
                    f"원본 응답 앞 500자: {raw_text[:500]}"
                )

        res._usage = usage_info
        return res

