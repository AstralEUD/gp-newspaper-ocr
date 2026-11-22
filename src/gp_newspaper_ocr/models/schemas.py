from __future__ import annotations

import re
from typing import List, Optional, Literal, Union, Any
from pydantic import BaseModel, Field, field_validator, model_validator, PrivateAttr


def normalize_issue_date(raw: Optional[str]) -> Optional[str]:
    """'1979년 7월 24일', '1979. 7. 24', '1979/07/24' 등 다양한 발행일 표기를 YYYY-MM-DD 형식으로 정규화합니다."""
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    m = re.search(
        r"(1[89]\d{2}|20\d{2})\s*[년.\-/_]\s*(\d{1,2})\s*[월.\-/_]\s*(\d{1,2})\s*일?",
        text,
    )
    if m:
        y, mo, d = m.groups()
        if 1 <= int(mo) <= 12 and 1 <= int(d) <= 31:
            return f"{y}-{int(mo):02d}-{int(d):02d}"
    return text


class Point(BaseModel):
    """정규화된 2D 좌표 (0 ~ 1000 스케일)"""
    x: float = Field(..., description="X 좌표 (0 ~ 1000)")
    y: float = Field(..., description="Y 좌표 (0 ~ 1000)")

    @field_validator("x", "y", mode="before")
    @classmethod
    def clamp_coord(cls, v: Any) -> float:
        try:
            val = float(v)
            return max(0.0, min(1000.0, val))
        except (ValueError, TypeError):
            return 0.0


class Box(BaseModel):
    """정규화된 직사각형 경계 상자 [ymin, xmin, ymax, xmax] (0 ~ 1000 스케일)"""
    ymin: float = Field(..., description="상단 Y 좌표")
    xmin: float = Field(..., description="좌측 X 좌표")
    ymax: float = Field(..., description="하단 Y 좌표")
    xmax: float = Field(..., description="우측 X 좌표")

    @field_validator("ymin", "xmin", "ymax", "xmax", mode="before")
    @classmethod
    def clamp_coord(cls, v: Any) -> float:
        try:
            val = float(v)
            return max(0.0, min(1000.0, val))
        except (ValueError, TypeError):
            return 0.0

    @classmethod
    def from_list(cls, coords: List[Union[int, float]]) -> Box:
        """[ymin, xmin, ymax, xmax] 리스트로부터 Box 객체를 생성합니다."""
        if len(coords) != 4:
            raise ValueError(f"Box는 [ymin, xmin, ymax, xmax] 4개 좌표가 필요합니다. 입력: {coords}")
        return cls(ymin=float(coords[0]), xmin=float(coords[1]), ymax=float(coords[2]), xmax=float(coords[3]))

    @model_validator(mode="after")
    def sort_coordinates(self) -> Box:
        """좌표 역전(ymin > ymax 또는 xmin > xmax) 발생 시 자동 교정"""
        if self.ymin > self.ymax:
            self.ymin, self.ymax = self.ymax, self.ymin
        if self.xmin > self.xmax:
            self.xmin, self.xmax = self.xmax, self.xmin
        return self

    def to_list(self) -> List[float]:
        return [self.ymin, self.xmin, self.ymax, self.xmax]


class LayoutSegment(BaseModel):
    """기사를 구성하는 개별 영역 블록 (L자형/계단형 기사 다중 블록 지원)"""
    seq: int = Field(1, description="읽기 순서 번호 (1부터 시작)")
    box: Box = Field(..., description="단락 세그먼트 사각형 좌표")


class ContinuationInfo(BaseModel):
    """지면 간 기사 연결 정보"""
    direction: Literal["from_page", "to_page", "none"] = Field(
        "none", description="이전 면에서 이어짐 또는 다음 면으로 이어짐 여부"
    )
    target_page: Optional[int] = Field(None, description="연결되는 대상 면 번호")
    note: Optional[str] = Field(None, description="본문에 표기된 연결 안내 문구 (예: '1면에서 계속')")

    @field_validator("target_page", mode="before")
    @classmethod
    def parse_target_page(cls, v: Any) -> Optional[int]:
        if v is None:
            return None
        if isinstance(v, int):
            return v
        m = re.search(r"\d+", str(v))
        return int(m.group(0)) if m else None

    @field_validator("direction", mode="before")
    @classmethod
    def normalize_direction(cls, v: Any) -> str:
        s = str(v).lower().strip()
        if s in {"none", "없음", ""}:
            return "none"
        # "1면에서 계속", "이전 면에서 이어짐" 등 출발(from_page) 표현을 먼저 판별
        if "from" in s or "에서" in s or "이전" in s or "앞" in s:
            return "from_page"
        if "to" in s or "다음" in s or "으로" in s or "계속" in s or "이어짐" in s:
            return "to_page"
        return "none"


class Article(BaseModel):
    """개별 기사 모델"""
    id: str = Field(..., description="기사 고유 식별자 (예: 'art_01')")
    headline: str = Field(..., description="기사 표제(헤드라인)")
    subtitle: Optional[str] = Field(None, description="기사 부제(서브헤드라인)")
    byline: Optional[str] = Field(None, description="기자명, 소속 및 바이라인")
    category: Optional[str] = Field(None, description="기사 분류 (예: 보도, 사설, 만평, 학예, 인터뷰 등)")
    layout_segments: List[LayoutSegment] = Field(
        default_factory=list,
        description="기사를 구성하는 영역 블록 목록 (L자형/계단형 기사인 경우 여러 개)"
    )
    text_direction: Literal["horizontal", "vertical"] = Field(
        "horizontal", description="기사 본문 조판 방향 (가로쓰기: horizontal, 세로쓰기: vertical)"
    )
    body_text: str = Field("", description="읽는 순서에 따라 정제 결합된 기사 본문 (한자 보존)")
    continuation: Optional[ContinuationInfo] = Field(None, description="지면 간 기사 연결 정보")
    attached_image_ids: List[str] = Field(
        default_factory=list,
        description="해당 기사에 종속된 시각 자산(사진/삽화) ID 목록"
    )

    @field_validator("text_direction", mode="before")
    @classmethod
    def normalize_direction(cls, v: Any) -> str:
        s = str(v).lower().strip()
        if "vertical" in s or "세로" in s or "종" in s:
            return "vertical"
        return "horizontal"

    @field_validator("headline", mode="before")
    @classmethod
    def ensure_headline(cls, v: Any) -> str:
        if v is None or not str(v).strip():
            return "(제목 없음)"
        return str(v).strip()


class ImageAsset(BaseModel):
    """사진, 삽화, 누끼, 만화 등 시각 자산 모델"""
    id: str = Field(..., description="자산 고유 식별자 (예: 'img_01')")
    asset_type: Literal["photo", "illustration", "cartoon", "chart", "other"] = Field(
        "photo", description="시각 자산 유형"
    )
    shape_type: Literal["rectangle", "irregular"] = Field(
        "rectangle", description="형태 (직사각형 또는 비정형/누끼)"
    )
    box: Optional[Box] = Field(None, description="외접 직사각형 경계 상자")
    polygon: Optional[List[Point]] = Field(
        None, description="비정형/누끼 형태인 경우 정규화된 다각형 윤곽 좌표 목록"
    )
    caption: Optional[str] = Field(None, description="사진 캡션/설명문 (기사 본문과 분리)")
    context_text: Optional[str] = Field(
        None, description="이미지 내부에 인쇄된 텍스트나 타이틀 오버레이 문구"
    )


class StandaloneContent(BaseModel):
    """전면/박스 광고, 제호, 공고 등 독립 지면 요소"""
    id: str = Field(..., description="독립 요소 식별자 (예: 'ad_01', 'masthead')")
    content_type: Literal["advertisement", "announcement", "masthead", "editorial_note", "other"] = Field(
        "advertisement", description="독립 요소 유형"
    )
    title: Optional[str] = Field(None, description="광고주 명 또는 공고 제목")
    body_text: Optional[str] = Field(None, description="내용 텍스트")
    box: Optional[Box] = Field(None, description="외접 직사각형 경계 상자")
    polygon: Optional[List[Point]] = Field(None, description="비정형 형태 좌표 (필요 시)")


class PageLayoutResult(BaseModel):
    """신문 1개 지면 전체의 AI 파싱 결과 루트 모델"""
    issue_date: Optional[str] = Field(None, description="신문 발행일 (YYYY-MM-DD)")
    page_num: Optional[int] = Field(None, description="지면 번호 (예: 1, 2, ...)")
    issue_number: Optional[str] = Field(None, description="호수 (예: '제120호')")
    masthead: Optional[str] = Field(None, description="신문 제호명 (예: '대학신문')")
    articles: List[Article] = Field(default_factory=list, description="추출된 기사 목록")
    visual_assets: List[ImageAsset] = Field(default_factory=list, description="추출된 시각 자산 목록")
    standalone_contents: List[StandaloneContent] = Field(
        default_factory=list, description="광고 및 공고 등 독립 요소 목록"
    )
    scan_quality_notes: Optional[str] = Field(
        None, description="스캔 품질 특이사항 (기울어짐, 접힘 음영, 비침 텍스트 등)"
    )
    applied_deskew_angle: float = Field(
        0.0, description="전처리 단계에서 적용된 수평 기울기 보정 각도 (도 단위, QA 재크롭 좌표 정합용)"
    )
    _usage: dict = PrivateAttr(default_factory=dict)
    _usage_by_model: dict = PrivateAttr(default_factory=dict)
    _crop_stage2_applied: bool = PrivateAttr(default=False)

    @field_validator("issue_date", mode="before")
    @classmethod
    def parse_issue_date(cls, v: Any) -> Optional[str]:
        return normalize_issue_date(v)

    @field_validator("page_num", mode="before")
    @classmethod
    def parse_page_num(cls, v: Any) -> Optional[int]:
        if v is None:
            return None
        if isinstance(v, int):
            return v
        m = re.search(r"\d+", str(v))
        return int(m.group(0)) if m else None
