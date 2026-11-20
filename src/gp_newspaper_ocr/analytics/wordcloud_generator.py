from __future__ import annotations

import csv
import datetime
from functools import lru_cache
import io
import json
import math
import platform
import random
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Set, Tuple
from xml.sax.saxutils import escape as xml_escape

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, Field

from gp_newspaper_ocr.extractor.hanja_utils import convert_hanja_word_to_hangul
from gp_newspaper_ocr.orchestrator.db import CheckpointDatabase

try:
    from kiwipiepy import Kiwi  # type: ignore
    KIWI_AVAILABLE = True
except Exception:
    Kiwi = None  # type: ignore
    KIWI_AVAILABLE = False


# ---------------------------------------------------------------------------
# 상수: 한자/문자 패턴, 기본 불용어, 조사 접미사, 논문용 컬러 팔레트
# ---------------------------------------------------------------------------
_HANJA_CLASS = r"\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
_PAIRED_HANJA_RE = re.compile(
    rf"([{_HANJA_CLASS}]+)\s*[\(\（]\s*([가-힣\s]{{1,30}})\s*[\)\）]"
)
_BARE_HANJA_RE = re.compile(rf"[{_HANJA_CLASS}]+")
_UNREADABLE_RE = re.compile(r"\[판독불가\]|[□■\ufffd]")
_JAMO_RE = re.compile(r"[ㄱ-ㅎㅏ-ㅣ]+")
_TOKEN_EXTRACT_RE = re.compile(
    rf"__PAIRED_\d+__|__UDICT_\d+__|[가-힣]+|[{_HANJA_CLASS}]+|[A-Za-z][A-Za-z0-9\-]*|\d+"
)

DEFAULT_KOREAN_NEWSPAPER_STOPWORDS: Set[str] = {
    # 대명사 / 지시어 / 관형어 / 접속 부사
    "것", "수", "등", "및", "더", "또", "또는", "그러나", "그리고", "하지만", "따라서",
    "그런데", "그러므로", "즉", "바로", "모두", "모든", "각", "각각", "여러", "많은",
    "이러한", "이런", "그런", "저런", "어떤", "무슨", "우리", "저희", "그", "이", "저",
    "여기", "거기", "저기", "이것", "그것", "저것", "누구", "무엇", "자신", "서로",
    "매우", "아주", "너무", "가장", "특히", "이미", "아직", "다시", "함께", "계속",
    # 의존명사 / 일반 추상명사 / 형식어
    "경우", "정도", "때문", "가운데", "사이", "이후", "이전", "당시", "현재", "최근",
    "오늘", "어제", "내일", "지난", "이번", "올해", "내년", "작년", "지난해", "금년",
    "동안", "이상", "이하", "이내", "이상으로", "위해", "위한", "대해", "대한", "대하여",
    "통해", "통한", "따라", "따른", "관련", "관한", "관하여", "비해", "비교해", "인해",
    "인한", "대신", "외에", "뿐", "뿐만", "만큼", "대로", "듯이", "바", "점", "면", "측",
    "쪽", "곳", "때", "일", "말", "분", "명", "건", "회", "차", "개", "년", "월", "일",
    # 용언 활용 잔여 / 형식 서술어
    "있다", "있는", "있어", "있으며", "있고", "있었다", "없다", "없는", "없어", "없었다",
    "하다", "하는", "하여", "하고", "하며", "했다", "하였다", "한다", "되는", "된다", "됐다",
    "되었다", "되어", "되고", "이다", "이며", "이고", "였다", "이었다", "아니다", "보인다",
    "밝혔다", "말했다", "전했다", "설명했다", "강조했다", "나타났다", "열렸다", "개최됐다",
    "진행됐다", "예정이다", "방침이다", "계획이다", "것이다", "것으로", "바란다", "보였다",
    # 신문 메타 상투어
    "기자", "본보", "신문", "기사", "보도", "취재", "특집", "사설", "칼럼", "속보",
    "제호", "지면", "상단", "하단", "계속", "제목", "부제", "미상", "일반", "사진",
    # 단독 조사
    "은", "는", "이", "가", "을", "를", "의", "에", "와", "과", "도", "만", "로",
    "에서", "으로", "에게", "부터", "까지", "처럼", "보다",
}

# 조사 제거 대상에서 보호할 고유 명사 접미어 / 어휘
_PROTECTED_NOUN_ENDINGS: Tuple[str, ...] = (
    "동아리", "어머니", "아버지", "우리나라", "개나리", "목소리", "테두리", "울타리",
    "교수회", "학생회", "위원회", "대의원회", "연합회", "신문사", "방송국", "대학교",
    "대학원", "도서관", "박물관", "기숙사", "운동장", "강당", "연구실",
)

_MULTI_PARTICLES: Tuple[str, ...] = tuple(
    sorted(
        {
            "에서부터", "으로부터", "에게서는", "에서는", "에서도", "에서의", "으로는", "으로도",
            "으로서", "으로써", "이라는", "이라고", "에게서", "한테서", "까지는", "부터는",
            "에서", "으로", "에게", "한테", "부터", "까지", "처럼", "만큼", "보다",
            "마저", "조차", "밖에", "이나", "이며", "이고", "이라", "이다", "였다", "했다",
            "됐다", "한다", "된다",
        },
        key=len,
        reverse=True,
    )
)

_SINGLE_PARTICLES: Set[str] = {"은", "는", "이", "가", "을", "를", "의", "에", "와", "과", "도", "만", "로"}

COLOR_PALETTES: Dict[str, List[str]] = {
    "academic_navy": ["#0F172A", "#1E3A5F", "#1D4ED8", "#0369A1", "#0F766E", "#334155"],
    "grayscale_print": ["#09090B", "#18181B", "#27272A", "#3F3F46", "#52525B", "#71717A"],
    "okabe_ito": ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#1E293B"],
    "editorial_crimson": ["#7F1D1D", "#991B1B", "#B91C1C", "#1E293B", "#475569", "#0F172A"],
    "archival_sepia": ["#3E2723", "#4E342E", "#5D4037", "#795548", "#263238", "#37474F"],
    "viridis_safe": ["#440154", "#3B528B", "#2C728E", "#21918C", "#28AE80", "#1F4E5F"],
    "single_color_ramp": ["#1E3A5F"],
}

_KIWI_INSTANCE: Optional[Any] = None


# ---------------------------------------------------------------------------
# 한국어/한자 출판용 폰트 탐색
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _discover_korean_fonts_cached() -> Tuple[Tuple[str, str, str], ...]:
    preferred_specs = [
        ("NotoSerifKR-VF.ttf", "Noto Serif KR (명조 · 학술 논문 권장)"),
        ("NotoSansKR-VF.ttf", "Noto Sans KR (고딕 · 발표 자료 권장)"),
        ("HANBatangB.ttf", "함초롬바탕 Bold (한자·옛한글 우수)"),
        ("HANBatang.ttf", "함초롬바탕 Regular (명조·한자)"),
        ("malgunbd.ttf", "맑은 고딕 Bold (고딕)"),
        ("malgun.ttf", "맑은 고딕 Regular"),
        ("batang.ttc", "바탕체 (명조)"),
        ("gulim.ttc", "굴림체"),
        ("NanumGothicBold.ttf", "나눔고딕 Bold"),
        ("NanumMyeongjoBold.ttf", "나눔명조 Bold"),
        ("NotoSerifCJKkr-Bold.otf", "Noto Serif CJK KR Bold"),
        ("NotoSansCJKkr-Bold.otf", "Noto Sans CJK KR Bold"),
    ]

    search_dirs: List[Path] = [Path("fonts"), Path("assets/fonts")]
    sys_name = platform.system()
    if sys_name == "Windows":
        search_dirs.append(Path("C:/Windows/Fonts"))
    elif sys_name == "Darwin":
        search_dirs.extend([Path("/System/Library/Fonts"), Path("/Library/Fonts"), Path.home() / "Library/Fonts"])
    else:
        search_dirs.extend([Path("/usr/share/fonts"), Path("/usr/local/share/fonts"), Path.home() / ".local/share/fonts"])

    found: List[Tuple[str, str, str]] = []
    seen_paths: Set[str] = set()

    for filename, display_name in preferred_specs:
        for base_dir in search_dirs:
            if not base_dir.exists():
                continue
            direct = base_dir / filename
            cand = direct if direct.is_file() else next(iter(base_dir.rglob(filename)), None)
            if cand and cand.is_file():
                resolved = str(cand.resolve())
                if resolved not in seen_paths:
                    seen_paths.add(resolved)
                    found.append((display_name, filename, resolved))
                break

    return tuple(found)


def discover_korean_fonts() -> List[Dict[str, str]]:
    """시스템에 설치된 한국어/한자 지원 폰트 목록을 논문 출판 권장 순으로 탐색합니다."""
    return [
        {"name": d_name, "filename": fname, "path": fpath}
        for d_name, fname, fpath in _discover_korean_fonts_cached()
    ]


def _resolve_best_font_path(font_path: Optional[str]) -> Optional[str]:
    if font_path and Path(font_path).is_file():
        return str(Path(font_path).resolve())
    for item in _discover_korean_fonts_cached():
        if Path(item[2]).is_file():
            return item[2]
    return None


def _load_pil_font(
    font_path: Optional[str],
    size: int,
    vf_weight: int = 700,
    font_cache: Optional[Dict[Tuple[Optional[str], int, int], Any]] = None,
) -> Any:
    cache_key = (font_path, max(8, int(size)), vf_weight)
    if font_cache is not None and cache_key in font_cache:
        return font_cache[cache_key]

    candidates: List[str] = []
    if font_path and Path(font_path).is_file():
        candidates.append(font_path)
    for _, _, p in _discover_korean_fonts_cached():
        if p not in candidates:
            candidates.append(p)

    for path in candidates:
        try:
            font = ImageFont.truetype(path, size=max(8, int(size)))
            if hasattr(font, "get_variation_axes") and hasattr(font, "set_variation_by_axes"):
                try:
                    axes = font.get_variation_axes() or []
                    if any((ax.get("name") or b"").lower() == b"weight" for ax in axes):
                        w_ax = next(ax for ax in axes if (ax.get("name") or b"").lower() == b"weight")
                        clamped = max(w_ax["minimum"], min(w_ax["maximum"], vf_weight))
                        font.set_variation_by_axes([clamped])
                except Exception:
                    pass
            if font_cache is not None:
                font_cache[cache_key] = font
            return font
        except Exception:
            continue

    fallback = ImageFont.load_default()
    if font_cache is not None:
        font_cache[cache_key] = fallback
    return fallback


# ---------------------------------------------------------------------------
# Pydantic 설정 · 문서 · 통계 · 결과 모델
# ---------------------------------------------------------------------------
class CorpusDocument(BaseModel):
    """워드클라우드 코퍼스 분석 대상 단일 문서(기사 또는 독립 요소)"""
    doc_id: str
    task_id: Optional[str] = None
    qa_status: str = "unknown"
    issue_date: Optional[str] = None
    year: Optional[str] = None
    page_num: Optional[int] = None
    issue_number: Optional[str] = None
    masthead: Optional[str] = None
    category: Optional[str] = None
    text_direction: str = "horizontal"
    headline: str = ""
    subtitle: str = ""
    body_text: str = ""
    captions_text: str = ""
    standalone_text: str = ""


class WordCloudConfig(BaseModel):
    """학술 논문용 워드클라우드 정밀 분석·시각화 재현성 설정"""
    # 1. 코퍼스 선택 및 필터
    date_from: Optional[str] = None
    date_to: Optional[str] = None
    years: List[str] = Field(default_factory=list)
    categories: List[str] = Field(default_factory=list)
    page_nums: List[int] = Field(default_factory=list)
    mastheads: List[str] = Field(default_factory=list)
    qa_status_filter: Literal["all", "completed_only", "completed_and_review"] = "all"
    text_direction_filter: Literal["all", "horizontal", "vertical"] = "all"

    # 2. 분석 대상 텍스트 필드 및 가중치
    include_headline: bool = True
    headline_weight: float = Field(2.0, ge=0.0, le=10.0)
    include_subtitle: bool = True
    subtitle_weight: float = Field(1.5, ge=0.0, le=10.0)
    include_body: bool = True
    body_weight: float = Field(1.0, ge=0.0, le=10.0)
    include_caption: bool = False
    caption_weight: float = Field(1.0, ge=0.0, le=10.0)
    include_standalone: bool = False

    # 3. 언어학적 전처리 기준
    tokenizer_mode: Literal["auto", "builtin_korean", "kiwi", "whitespace"] = "auto"
    kiwi_pos_tags: List[str] = Field(default_factory=lambda: ["NNG", "NNP", "SL", "SH"])
    hanja_mode: Literal["hangul_unified", "keep_paired", "hanja_only", "hangul_only_drop_hanja"] = "hangul_unified"
    strip_korean_particles: bool = True
    exclude_unreadable_markers: bool = True
    include_numbers: bool = False
    include_english: bool = True
    lowercase_english: bool = True
    min_word_len: int = Field(2, ge=1, le=10)
    max_word_len: int = Field(20, ge=2, le=60)
    ngram_mode: Literal["unigram", "bigram", "unigram_bigram"] = "unigram"
    min_bigram_tf: int = Field(2, ge=1, le=100)
    use_default_stopwords: bool = True
    custom_stopwords: List[str] = Field(default_factory=list)
    user_dict: List[str] = Field(default_factory=list)
    synonym_map: Dict[str, str] = Field(default_factory=dict)

    # 4. 통계 가중치 및 컷오프 기준
    weighting: Literal["tf", "df", "tfidf", "log_odds"] = "tfidf"
    log_odds_prior_alpha: float = Field(0.01, gt=0.0, le=10.0)
    min_tf: int = Field(2, ge=1, le=500)
    min_df: int = Field(1, ge=1, le=500)
    max_df_ratio: float = Field(0.85, ge=0.05, le=1.0)
    max_words: int = Field(100, ge=5, le=500)
    score_scaling: Literal["linear", "sqrt", "log"] = "sqrt"
    relative_scaling: float = Field(0.5, ge=0.0, le=1.0)

    # 5. 논문 출판용 시각화 규격
    width: int = Field(2000, ge=600, le=4800)
    height: int = Field(1300, ge=400, le=3600)
    dpi: int = Field(300, ge=72, le=1200)
    mask_shape: Literal["rectangle", "ellipse", "rounded_rect", "diamond"] = "rectangle"
    prefer_horizontal: float = Field(1.0, ge=0.0, le=1.0)
    min_font_size: int = Field(16, ge=8, le=80)
    max_font_size: int = Field(150, ge=24, le=320)
    margin: int = Field(6, ge=0, le=30)
    font_path: Optional[str] = None
    color_palette: Literal[
        "academic_navy",
        "grayscale_print",
        "okabe_ito",
        "editorial_crimson",
        "archival_sepia",
        "viridis_safe",
        "single_color_ramp",
    ] = "academic_navy"
    single_color_hex: str = "#1E3A5F"
    background_color: str = "#FFFFFF"
    random_seed: int = 42


class TermStat(BaseModel):
    """개별 단어의 코퍼스 통계 수치"""
    rank: int
    term: str
    score: float
    tf: int
    weighted_tf: float
    df: int
    df_ratio: float
    tfidf: float
    log_odds_z: float
    sample_headlines: List[str] = Field(default_factory=list)


class WordCloudResult(BaseModel):
    """워드클라우드 생성 결과 및 논문 재현성 패키지"""
    png_bytes: bytes
    svg_content: str
    term_stats: List[TermStat]
    corpus_summary: Dict[str, Any]
    methodology_note_ko: str
    config: WordCloudConfig

    def to_csv_bytes(self) -> bytes:
        """엑셀 호환 UTF-8 BOM CSV 바이너리를 생성합니다."""
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow([
            "rank",
            "term",
            "selected_score",
            "tf_raw",
            "weighted_tf",
            "df_docs",
            "df_ratio",
            "tfidf",
            "log_odds_z",
            "sample_headlines",
        ])
        for ts in self.term_stats:
            writer.writerow([
                ts.rank,
                ts.term,
                round(ts.score, 6),
                ts.tf,
                round(ts.weighted_tf, 4),
                ts.df,
                round(ts.df_ratio, 6),
                round(ts.tfidf, 6),
                round(ts.log_odds_z, 6),
                " | ".join(ts.sample_headlines[:3]),
            ])
        return buf.getvalue().encode("utf-8-sig")

    def to_reproducibility_json(self) -> str:
        payload = {
            "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "corpus_summary": self.corpus_summary,
            "config": self.config.model_dump(),
            "top_terms_count": len(self.term_stats),
        }
        return json.dumps(payload, ensure_ascii=False, indent=2)

    def export_publication_zip(self) -> bytes:
        """고해상도 PNG, 벡터 SVG, 빈도 CSV, 설정 JSON, 연구방법론 초안을 ZIP으로 패키징합니다."""
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(f"wordcloud_{self.config.dpi}dpi.png", self.png_bytes)
            zf.writestr("wordcloud_vector.svg", self.svg_content.encode("utf-8"))
            zf.writestr("word_frequencies.csv", self.to_csv_bytes())
            zf.writestr("reproducibility_config.json", self.to_reproducibility_json().encode("utf-8"))
            zf.writestr("methodology_note.txt", self.methodology_note_ko.encode("utf-8-sig"))
        return buf.getvalue()


# ---------------------------------------------------------------------------
# 코퍼스 로딩 및 필터링
# ---------------------------------------------------------------------------
def load_archive_documents(
    dataset_dir: Path,
    db: Optional[CheckpointDatabase] = None,
    include_standalone: bool = False,
) -> List[CorpusDocument]:
    """산출물 디렉토리의 모든 page_meta.json과 DB QA 상태를 결합해 문서 코퍼스를 로드합니다."""
    dataset_dir = Path(dataset_dir)
    if not dataset_dir.exists():
        return []

    status_by_folder: Dict[str, Tuple[str, str]] = {}
    if db is not None:
        try:
            tasks = db.get_all_tasks(limit=50000)
            for t in tasks:
                if t.output_dir:
                    status_by_folder[Path(t.output_dir).name] = (t.task_id, t.status)
        except Exception:
            pass

    docs: List[CorpusDocument] = []
    meta_files = sorted(dataset_dir.glob("*/page_meta.json"))
    for mf in meta_files:
        folder_name = mf.parent.name
        if folder_name.startswith("static_"):
            continue
        try:
            meta = json.loads(mf.read_text(encoding="utf-8"))
        except Exception:
            continue

        issue_date = meta.get("issue_date")
        year = None
        if issue_date and len(str(issue_date)) >= 4 and str(issue_date)[:4].isdigit():
            year = str(issue_date)[:4]
        page_num = meta.get("page_num")
        issue_number = meta.get("issue_number")
        masthead = meta.get("masthead")

        task_id, qa_status = status_by_folder.get(folder_name, (None, "unknown"))

        # 시각 자산 id -> caption 맵
        va_captions: Dict[str, str] = {}
        for va in meta.get("visual_assets", []):
            vid = str(va.get("id") or "")
            cap = (va.get("caption") or "").strip()
            ctx = (va.get("context_text") or "").strip()
            combined_cap = " ".join(p for p in (cap, ctx) if p)
            if vid and combined_cap:
                va_captions[vid] = combined_cap

        for art in meta.get("articles", []):
            art_id = str(art.get("id") or "art")
            att_caps = [
                va_captions[str(aid)]
                for aid in (art.get("attached_image_ids") or [])
                if str(aid) in va_captions
            ]
            docs.append(
                CorpusDocument(
                    doc_id=f"{folder_name}::{art_id}",
                    task_id=task_id,
                    qa_status=qa_status,
                    issue_date=str(issue_date) if issue_date else None,
                    year=year,
                    page_num=int(page_num) if isinstance(page_num, int) else None,
                    issue_number=str(issue_number) if issue_number else None,
                    masthead=str(masthead) if masthead else None,
                    category=str(art.get("category") or "일반"),
                    text_direction=str(art.get("text_direction") or "horizontal"),
                    headline=str(art.get("headline") or ""),
                    subtitle=str(art.get("subtitle") or ""),
                    body_text=str(art.get("body_text") or ""),
                    captions_text=" ".join(att_caps),
                    standalone_text="",
                )
            )

        if include_standalone:
            for sc in meta.get("standalone_contents", []):
                sc_id = str(sc.get("id") or "sc")
                title = str(sc.get("title") or "")
                body = str(sc.get("body_text") or "")
                if not (title or body):
                    continue
                docs.append(
                    CorpusDocument(
                        doc_id=f"{folder_name}::{sc_id}",
                        task_id=task_id,
                        qa_status=qa_status,
                        issue_date=str(issue_date) if issue_date else None,
                        year=year,
                        page_num=int(page_num) if isinstance(page_num, int) else None,
                        issue_number=str(issue_number) if issue_number else None,
                        masthead=str(masthead) if masthead else None,
                        category=str(sc.get("content_type") or "standalone"),
                        text_direction="horizontal",
                        headline=title,
                        subtitle="",
                        body_text="",
                        captions_text="",
                        standalone_text=body,
                    )
                )

    return docs


def _match_corpus_filters(doc: CorpusDocument, config: WordCloudConfig) -> bool:
    """WordCloudConfig의 기간·연도·카테고리·면수·QA 상태 필터를 적용합니다."""
    if not config.include_standalone and doc.standalone_text and not doc.body_text:
        return False

    if config.date_from and (not doc.issue_date or doc.issue_date < config.date_from):
        return False
    if config.date_to and (not doc.issue_date or doc.issue_date > config.date_to):
        return False

    if config.years:
        doc_yr = doc.year or (doc.issue_date[:4] if doc.issue_date and len(doc.issue_date) >= 4 else None)
        if doc_yr not in config.years:
            return False

    if config.categories:
        doc_cat = doc.category or "일반"
        if doc_cat not in config.categories:
            return False

    if config.page_nums and doc.page_num not in config.page_nums:
        return False

    if config.mastheads and (doc.masthead or "") not in config.mastheads:
        return False

    if config.qa_status_filter == "completed_only" and doc.qa_status != "completed":
        return False
    if config.qa_status_filter == "completed_and_review" and doc.qa_status not in {"completed", "needs_review"}:
        return False

    if config.text_direction_filter != "all" and doc.text_direction != config.text_direction_filter:
        return False

    return True


# ---------------------------------------------------------------------------
# 한국어 + 한자 혼용 정밀 토크나이징 및 전처리 엔진
# ---------------------------------------------------------------------------
def _strip_korean_particle(
    token: str,
    protected_terms: Set[str],
    min_word_len: int,
) -> str:
    if not token or token in protected_terms:
        return token
    if not any("가" <= ch <= "힣" for ch in token):
        return token
    for ending in _PROTECTED_NOUN_ENDINGS:
        if token.endswith(ending):
            return token

    for suf in _MULTI_PARTICLES:
        if token.endswith(suf) and len(token) - len(suf) >= max(2, min_word_len):
            stem = token[: -len(suf)]
            if stem and not any("가" <= c <= "힣" for c in stem[-1:]):
                continue
            return stem

    if len(token) >= max(3, min_word_len + 1) and token[-1] in _SINGLE_PARTICLES:
        stem = token[:-1]
        if len(stem) >= min_word_len:
            return stem

    return token


def _is_hanja_only(token: str) -> bool:
    return bool(token) and all(
        ("\u3400" <= c <= "\u4dbf") or ("\u4e00" <= c <= "\u9fff") or ("\uf900" <= c <= "\ufaff")
        for c in token
    )


def _preprocess_hanja_text(
    text: str,
    hanja_mode: str,
) -> Tuple[str, Dict[str, str]]:
    """
    한자·한글 병기 표기(`總學生會(총학생회)`)를 토큰 분리 전에 일괄 처리하여 이중 카운팅을 방지합니다.
    """
    placeholders: Dict[str, str] = {}
    counter = 0

    def _add_ph(val: str) -> str:
        nonlocal counter
        key = f"__PAIRED_{counter}__"
        counter += 1
        placeholders[key] = val
        return key

    if hanja_mode == "hangul_unified":
        def _repl_unified(m: re.Match) -> str:
            hangul = re.sub(r"\s+", "", m.group(2) or "")
            return hangul or convert_hanja_word_to_hangul(m.group(1))

        step1 = _PAIRED_HANJA_RE.sub(_repl_unified, text)
        step2 = _BARE_HANJA_RE.sub(lambda m: convert_hanja_word_to_hangul(m.group(0)), step1)
        return step2, placeholders

    if hanja_mode == "keep_paired":
        def _repl_paired(m: re.Match) -> str:
            hanja_s = m.group(1)
            hangul_s = re.sub(r"\s+", "", m.group(2) or "")
            return f" {_add_ph(f'{hanja_s}({hangul_s})')} " if hangul_s else hanja_s

        step1 = _PAIRED_HANJA_RE.sub(_repl_paired, text)
        return step1, placeholders

    if hanja_mode == "hanja_only":
        step1 = _PAIRED_HANJA_RE.sub(lambda m: f" {m.group(1)} ", text)
        return step1, placeholders

    if hanja_mode == "hangul_only_drop_hanja":
        step1 = _PAIRED_HANJA_RE.sub(lambda m: re.sub(r"\s+", "", m.group(2) or ""), text)
        step2 = _BARE_HANJA_RE.sub(" ", step1)
        return step2, placeholders

    return text, placeholders


def _protect_user_dict(
    text: str,
    user_dict: List[str],
) -> Tuple[str, Dict[str, str], Set[str]]:
    cleaned_dict = sorted({u.strip() for u in (user_dict or []) if u and u.strip()}, key=len, reverse=True)
    if not cleaned_dict:
        return text, {}, set()

    placeholders: Dict[str, str] = {}
    protected_set: Set[str] = set(cleaned_dict)
    out = text
    for idx, phrase in enumerate(cleaned_dict):
        if phrase in out:
            key = f"__UDICT_{idx}__"
            placeholders[key] = phrase
            pat = re.compile(rf"(?<![가-힣A-Za-z0-9]){re.escape(phrase)}")
            out = pat.sub(f" {key} ", out)
    return out, placeholders, protected_set


_KIWI_CACHE: Dict[Tuple[str, ...], Any] = {}


def _get_kiwi(user_dict: List[str]) -> Optional[Any]:
    """사용자 사전 조합별로 격리된 Kiwi 인스턴스를 캐싱하여 이전 실행의 사전 오염(재현성 저해)을 방지합니다."""
    if not KIWI_AVAILABLE or Kiwi is None:
        return None
    dict_key = tuple(sorted({w.strip() for w in (user_dict or []) if w and w.strip()}))
    cached = _KIWI_CACHE.get(dict_key)
    if cached is not None:
        return cached
    if len(_KIWI_CACHE) >= 8:
        _KIWI_CACHE.clear()
    inst = Kiwi()
    for w in dict_key:
        try:
            inst.add_user_word(w, tag="NNP", score=10.0)
        except Exception:
            pass
    _KIWI_CACHE[dict_key] = inst
    return inst


def _build_stopword_set(config: WordCloudConfig) -> Set[str]:
    stops: Set[str] = set()
    if config.use_default_stopwords:
        stops.update(DEFAULT_KOREAN_NEWSPAPER_STOPWORDS)
    for w in config.custom_stopwords or []:
        clean = w.strip()
        if clean:
            stops.add(clean)
            if config.lowercase_english and clean.isascii():
                stops.add(clean.lower())
    return stops


def tokenize_text(
    text: str,
    config: WordCloudConfig,
) -> List[str]:
    """한국어·한자·영문 혼용 신문 텍스트를 WordCloudConfig 기준에 따라 정밀 토크나이징합니다."""
    if not text or not text.strip():
        return []

    working = text
    if config.exclude_unreadable_markers:
        working = _UNREADABLE_RE.sub(" ", working)
        working = _JAMO_RE.sub(" ", working)

    # 1. 한자/병기 통합 처리 (이중 카운팅 방지)
    working, paired_ph = _preprocess_hanja_text(working, config.hanja_mode)

    # 2. 사용자 정의 합성어/고유명사 사전 보호
    working, udict_ph, protected_terms = _protect_user_dict(working, config.user_dict)
    all_ph = {**paired_ph, **udict_ph}
    protected_terms.update(paired_ph.values())

    eff_tok_mode = config.tokenizer_mode
    if eff_tok_mode == "auto":
        eff_tok_mode = "kiwi" if KIWI_AVAILABLE else "builtin_korean"

    raw_tokens: List[str] = []

    if eff_tok_mode == "kiwi":
        kiwi = _get_kiwi(config.user_dict)
        if kiwi is not None:
            allowed_tags = set(config.kiwi_pos_tags or ["NNG", "NNP", "SL", "SH"])
            # placeholder 조각이 있으면 보존, 일반 구간만 Kiwi 분석
            segments = re.split(r"(__PAIRED_\d+__|__UDICT_\d+__)", working)
            for seg in segments:
                if not seg:
                    continue
                if seg in all_ph:
                    raw_tokens.append(all_ph[seg])
                else:
                    try:
                        for tok in kiwi.tokenize(seg):
                            if tok.tag in allowed_tags:
                                raw_tokens.append(tok.form)
                    except Exception:
                        raw_tokens.extend(_TOKEN_EXTRACT_RE.findall(seg))
        else:
            eff_tok_mode = "builtin_korean"

    if eff_tok_mode == "whitespace":
        for piece in working.split():
            if piece in all_ph:
                raw_tokens.append(all_ph[piece])
                continue
            stripped = piece.strip(".,!?;:\"'()[]{}<>「」『』〈〉《》·…~-")
            if not stripped:
                continue
            if stripped in all_ph:
                raw_tokens.append(all_ph[stripped])
            else:
                raw_tokens.append(stripped)
    elif eff_tok_mode == "builtin_korean":
        for m_tok in _TOKEN_EXTRACT_RE.findall(working):
            if m_tok in all_ph:
                raw_tokens.append(all_ph[m_tok])
            else:
                raw_tokens.append(m_tok)

    # 3. 정제, 조사 제거, 동의어 통일, 불용어/길이 필터링
    stopwords = _build_stopword_set(config)
    syn_map = {k.strip(): v.strip() for k, v in (config.synonym_map or {}).items() if k.strip() and v.strip()}
    unigrams: List[str] = []

    for tok in raw_tokens:
        cur = tok.strip()
        if not cur:
            continue

        if config.hanja_mode == "hanja_only" and cur not in protected_terms and not _is_hanja_only(cur):
            continue

        if cur.isdigit():
            if not config.include_numbers:
                continue
        elif cur.isascii() and any(c.isalpha() for c in cur):
            if not config.include_english:
                continue
            if config.lowercase_english:
                cur = cur.lower()

        if config.strip_korean_particles and eff_tok_mode != "kiwi":
            cur = _strip_korean_particle(cur, protected_terms, config.min_word_len)

        # 동의어 정규화 (예: 총학 -> 총학생회)
        if cur in syn_map:
            cur = syn_map[cur]
        elif cur.lower() in syn_map:
            cur = syn_map[cur.lower()]

        if cur in stopwords or cur.lower() in stopwords:
            continue

        eff_len = len(cur)
        if eff_len < config.min_word_len or eff_len > config.max_word_len:
            continue

        unigrams.append(cur)

    # 4. N-gram 구성 (unigram / bigram / unigram_bigram)
    if config.ngram_mode == "unigram":
        return unigrams

    bigrams = [f"{unigrams[i]} {unigrams[i + 1]}" for i in range(len(unigrams) - 1)]
    if config.ngram_mode == "bigram":
        return bigrams
    return unigrams + bigrams


# ---------------------------------------------------------------------------
# 통계 계산 엔진 (TF, DF, TF-IDF, Monroe et al. Log-Odds Ratio z-score)
# ---------------------------------------------------------------------------
def _extract_doc_field_tokens(
    doc: CorpusDocument,
    config: WordCloudConfig,
) -> Tuple[Counter[str], Dict[str, float]]:
    """문서 1건의 선택된 필드별 토큰 빈도와 가중 빈도를 계산합니다."""
    raw_counts: Counter[str] = Counter()
    weighted_counts: Dict[str, float] = defaultdict(float)

    field_specs: List[Tuple[bool, float, str]] = [
        (config.include_headline, float(config.headline_weight), doc.headline),
        (config.include_subtitle, float(config.subtitle_weight), doc.subtitle),
        (config.include_body, float(config.body_weight), doc.body_text),
        (config.include_caption, float(config.caption_weight), doc.captions_text),
        (config.include_standalone and bool(doc.standalone_text), 1.0, doc.standalone_text),
    ]

    for enabled, weight, text in field_specs:
        if not enabled or weight <= 0.0 or not text:
            continue
        toks = tokenize_text(text, config)
        for t in toks:
            raw_counts[t] += 1
            weighted_counts[t] += weight

    return raw_counts, weighted_counts


def compute_corpus_term_stats(
    all_documents: List[CorpusDocument],
    config: WordCloudConfig,
) -> Tuple[List[TermStat], Dict[str, Any]]:
    """전체 코퍼스 및 필터링된 목표 코퍼스에 대해 TF/DF/TF-IDF/Log-Odds z-score를 계산합니다."""
    target_docs: List[CorpusDocument] = []
    bg_docs: List[CorpusDocument] = []

    for doc in all_documents:
        if _match_corpus_filters(doc, config):
            target_docs.append(doc)
        else:
            bg_docs.append(doc)

    if not target_docs:
        raise ValueError("선택한 코퍼스 필터 조건(기간·연도·카테고리·검수 상태)에 해당하는 문서가 0건입니다.")

    n_target = len(target_docs)
    tf_raw_total: Counter[str] = Counter()
    tf_weighted_total: Dict[str, float] = defaultdict(float)
    df_counts: Counter[str] = Counter()
    term_headlines: Dict[str, List[str]] = defaultdict(list)

    for doc in target_docs:
        raw_c, w_c = _extract_doc_field_tokens(doc, config)
        hl = (doc.headline or "").strip()
        for term, cnt in raw_c.items():
            tf_raw_total[term] += cnt
            tf_weighted_total[term] += w_c[term]
            df_counts[term] += 1
            if hl and len(term_headlines[term]) < 3 and hl not in term_headlines[term]:
                term_headlines[term].append(hl)

    # 배경 코퍼스 빈도 집계 (Monroe et al. 2008 Informative Dirichlet Prior Log-Odds용)
    bg_tf_total: Counter[str] = Counter()
    has_complement_bg = len(bg_docs) > 0
    if has_complement_bg:
        for bdoc in bg_docs:
            b_raw, _ = _extract_doc_field_tokens(bdoc, config)
            bg_tf_total.update(b_raw)

    total_target_tokens = sum(tf_raw_total.values())
    if total_target_tokens == 0:
        raise ValueError(
            "전처리 및 불용어 필터링 후 유효 단어가 0건입니다. 최소 글자 수나 불용어 설정을 완화해 주세요."
        )

    total_bg_tokens = sum(bg_tf_total.values())
    vocab = set(tf_raw_total.keys()) | set(bg_tf_total.keys())
    vocab_size = max(1, len(vocab))

    alpha_base = max(1e-6, float(config.log_odds_prior_alpha))
    prior_total_bg = total_bg_tokens if has_complement_bg else total_target_tokens

    # 사전 확률 Dirichlet prior alpha_w 계산 (전체 코퍼스 합계 비율 또는 균등 분포 기반)
    alpha_map: Dict[str, float] = {}
    for w in vocab:
        global_cnt = tf_raw_total[w] + (bg_tf_total[w] if has_complement_bg else 0)
        alpha_map[w] = alpha_base * max(1.0, float(global_cnt))
    alpha_sum = sum(alpha_map.values())

    stats_list: List[TermStat] = []
    min_tf_req = config.min_tf
    for term, raw_tf in tf_raw_total.items():
        is_bigram = " " in term
        req_tf = max(min_tf_req, config.min_bigram_tf) if is_bigram else min_tf_req
        if raw_tf < req_tf:
            continue

        df = df_counts[term]
        if df < config.min_df:
            continue

        df_ratio = df / float(n_target)
        if n_target >= 2 and df_ratio > config.max_df_ratio:
            continue

        w_tf = tf_weighted_total[term]
        idf = math.log((n_target + 1.0) / (df + 1.0)) + 1.0
        tfidf_val = w_tf * idf

        # Monroe et al. (2008) Log-Odds Ratio z-score
        a_w = alpha_map[term]
        num_i = raw_tf + a_w
        den_i = max(1e-9, total_target_tokens + alpha_sum - num_i)
        if has_complement_bg:
            bg_c = bg_tf_total.get(term, 0)
            num_j = bg_c + a_w
            den_j = max(1e-9, total_bg_tokens + alpha_sum - num_j)
        else:
            # 전체 코퍼스 선택 시 균등 기준선 대비 현저성 측정
            expected_uni = total_target_tokens / float(vocab_size)
            num_j = expected_uni + a_w
            den_j = max(1e-9, total_target_tokens + alpha_sum - num_j)

        delta = math.log(num_i / den_i) - math.log(num_j / den_j)
        var = (1.0 / num_i) + (1.0 / num_j)
        log_odds_z = delta / math.sqrt(max(1e-12, var))

        if config.weighting == "tf":
            selected_score = float(w_tf)
        elif config.weighting == "df":
            selected_score = float(df)
        elif config.weighting == "log_odds":
            selected_score = float(log_odds_z)
        else:
            selected_score = float(tfidf_val)

        stats_list.append(
            TermStat(
                rank=0,
                term=term,
                score=selected_score,
                tf=int(raw_tf),
                weighted_tf=float(w_tf),
                df=int(df),
                df_ratio=float(df_ratio),
                tfidf=float(tfidf_val),
                log_odds_z=float(log_odds_z),
                sample_headlines=term_headlines.get(term, []),
            )
        )

    if config.weighting == "log_odds":
        # z-score > 0 (타겟 코퍼스에서 통계적으로 과대표현된 단어) 우선 정렬
        stats_list.sort(key=lambda s: (s.score, s.tf), reverse=True)
        positive_only = [s for s in stats_list if s.score > 0]
        if positive_only:
            stats_list = positive_only
    else:
        stats_list.sort(key=lambda s: (s.score, s.tf, s.df), reverse=True)

    stats_list = stats_list[: config.max_words]
    if not stats_list:
        raise ValueError(
            "컷오프 조건(min_tf / min_df / max_df_ratio)을 통과한 단어가 없습니다. "
            "최소 출현 빈도(min_tf)를 낮추거나 최대 문서 비율(max_df_ratio)을 높여 보세요."
        )

    for idx, st_item in enumerate(stats_list, start=1):
        st_item.rank = idx

    dates = sorted(d.issue_date for d in target_docs if d.issue_date)
    corpus_summary = {
        "total_archive_docs": len(all_documents),
        "filtered_docs": n_target,
        "background_docs": len(bg_docs),
        "total_tokens": int(total_target_tokens),
        "unique_terms_before_cutoff": len(tf_raw_total),
        "selected_terms_count": len(stats_list),
        "date_min": dates[0] if dates else None,
        "date_max": dates[-1] if dates else None,
        "tokenizer_effective": ("kiwi" if (config.tokenizer_mode == "kiwi" or (config.tokenizer_mode == "auto" and KIWI_AVAILABLE)) else config.tokenizer_mode if config.tokenizer_mode != "auto" else "builtin_korean"),
        "log_odds_reference": (
            f"보완 코퍼스 ({len(bg_docs)}건)" if has_complement_bg else "전체 코퍼스 균등 분포(Uniform Prior)"
        ),
        "prior_total_bg_tokens": int(prior_total_bg),
    }
    return stats_list, corpus_summary


# ---------------------------------------------------------------------------
# 고속 Integral Image 기반 결정론적 워드클라우드 렌더러 (PNG + SVG 동시 출력)
# ---------------------------------------------------------------------------
def _build_shape_mask_grid(
    grid_w: int,
    grid_h: int,
    mask_shape: str,
    custom_mask_bytes: Optional[bytes] = None,
) -> np.ndarray:
    """그리기 허용 영역이 False, 차단/경계 영역이 True인 점유 그리드(shape: grid_h, grid_w)를 생성합니다."""
    if custom_mask_bytes:
        try:
            with Image.open(io.BytesIO(custom_mask_bytes)) as m_img:
                rgba = m_img.convert("RGBA").resize((grid_w, grid_h), Image.Resampling.BILINEAR)
                arr = np.asarray(rgba, dtype=np.float32)
                alpha = arr[:, :, 3]
                if float(np.min(alpha)) < 128.0:
                    # 투명 배경 PNG: 불투명(alpha >= 128) 영역 내부에만 배치
                    drawable = alpha >= 128.0
                else:
                    # 불투명 이미지: 외곽 테두리 색상과 다른 실루엣 내부에 배치
                    rgb = arr[:, :, :3]
                    border = np.vstack([rgb[0, :], rgb[-1, :], rgb[:, 0], rgb[:, -1]])
                    bg_rgb = np.median(border, axis=0)
                    dist = np.linalg.norm(rgb - bg_rgb[None, None, :], axis=2)
                    drawable = dist >= 25.0
                if float(np.mean(drawable)) > 0.05:
                    return ~drawable
        except Exception:
            pass

    yy, xx = np.ogrid[:grid_h, :grid_w]
    cx = (grid_w - 1) / 2.0
    cy = (grid_h - 1) / 2.0
    rx = max(1.0, grid_w * 0.47)
    ry = max(1.0, grid_h * 0.46)

    if mask_shape == "ellipse":
        inside = (((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2) <= 1.0
    elif mask_shape == "diamond":
        inside = (np.abs(xx - cx) / rx + np.abs(yy - cy) / ry) <= 1.0
    elif mask_shape == "rounded_rect":
        rad = min(grid_w, grid_h) * 0.14
        inner_rx = max(1.0, rx - rad)
        inner_ry = max(1.0, ry - rad)
        dx = np.maximum(np.abs(xx - cx) - inner_rx, 0.0)
        dy = np.maximum(np.abs(yy - cy) - inner_ry, 0.0)
        inside = (dx ** 2 + dy ** 2) <= (rad ** 2)
    else:
        pad_x = max(2, int(grid_w * 0.02))
        pad_y = max(2, int(grid_h * 0.02))
        inside = (
            (xx >= pad_x)
            & (xx < grid_w - pad_x)
            & (yy >= pad_y)
            & (yy < grid_h - pad_y)
        )

    occ = ~inside
    return occ


def _hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
    s = (hex_color or "#1E3A5F").strip().lstrip("#")
    if len(s) == 3:
        s = "".join(ch * 2 for ch in s)
    if len(s) != 6:
        return (30, 58, 95)
    try:
        return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
    except Exception:
        return (30, 58, 95)


def _pick_word_color(
    rank_idx: int,
    norm_val: float,
    config: WordCloudConfig,
) -> str:
    if config.color_palette == "single_color_ramp":
        r, g, b = _hex_to_rgb(config.single_color_hex)
        # 점수 높을수록 진하게, 낮을수록 밝게 보간 (흰 배경 대비 가독성 유지 위해 최대 0.58까지만 밝힘)
        mix = (1.0 - norm_val) * 0.58
        nr = int(round(r + (255 - r) * mix))
        ng = int(round(g + (255 - g) * mix))
        nb = int(round(b + (255 - b) * mix))
        return f"#{nr:02X}{ng:02X}{nb:02X}"

    palette = COLOR_PALETTES.get(config.color_palette) or COLOR_PALETTES["academic_navy"]
    return palette[rank_idx % len(palette)]


def _scale_score(val: float, max_val: float, min_val: float, mode: str) -> float:
    span = max_val - min_val
    if span <= 1e-9:
        return 1.0
    norm = max(0.0, min(1.0, (val - min_val) / span))
    if mode == "linear":
        return norm
    if mode == "log":
        return math.log1p(norm * 9.0) / math.log1p(9.0)
    return math.sqrt(norm)


def _measure_text_size(
    dummy_draw: ImageDraw.ImageDraw,
    term: str,
    font: Any,
) -> Tuple[int, int]:
    bbox = dummy_draw.textbbox((0, 0), term, font=font, anchor="lt")
    return max(4, int(bbox[2] - bbox[0])), max(4, int(bbox[3] - bbox[1]))


def render_wordcloud_visuals(
    term_stats: List[TermStat],
    config: WordCloudConfig,
    custom_mask_bytes: Optional[bytes] = None,
) -> Tuple[bytes, str]:
    """
    고해상도 PNG (지정 DPI 메타데이터 포함) 및 동일 배치의 벡터 SVG를 결정론적으로 생성합니다.
    """
    w = int(config.width)
    h = int(config.height)
    scale = 2 if max(w, h) >= 1200 else 1
    gw = max(80, w // scale)
    gh = max(60, h // scale)

    occ = _build_shape_mask_grid(gw, gh, config.mask_shape, custom_mask_bytes=custom_mask_bytes)
    rng = random.Random(int(config.random_seed))

    is_transparent = (config.background_color or "").strip().lower() == "transparent"
    if is_transparent:
        canvas = Image.new("RGBA", (w, h), (255, 255, 255, 0))
    else:
        bg_rgb = _hex_to_rgb(config.background_color)
        canvas = Image.new("RGBA", (w, h), (*bg_rgb, 255))

    draw = ImageDraw.Draw(canvas)
    probe_img = Image.new("L", (64, 64), 0)
    probe_draw = ImageDraw.Draw(probe_img)

    scores = [max(0.0, float(t.score)) for t in term_stats]
    max_sc = max(scores)
    min_sc = min(scores)
    rel = float(config.relative_scaling)
    min_fs = int(config.min_font_size)
    max_fs = max(min_fs + 4, int(config.max_font_size))
    margin_px = int(config.margin)

    # Integral image helper (1-padded on top & left for O(1) slice sums)
    def _rebuild_integral(grid: np.ndarray) -> np.ndarray:
        integ = np.zeros((grid.shape[0] + 1, grid.shape[1] + 1), dtype=np.int32)
        np.cumsum(grid.astype(np.int32), axis=0, out=integ[1:, 1:])
        np.cumsum(integ[1:, 1:], axis=1, out=integ[1:, 1:])
        return integ

    integ = _rebuild_integral(occ)

    placed_items: List[Dict[str, Any]] = []
    n_terms = max(1, len(term_stats))

    # 중심부터 바깥쪽으로 도는 아르키메데스 나선 후보 오프셋 사전 계산
    cx_g = gw / 2.0
    cy_g = gh / 2.0
    max_r = math.hypot(gw, gh) * 0.55
    resolved_font_path = _resolve_best_font_path(config.font_path)
    font_cache: Dict[Tuple[Optional[str], int, int], Any] = {}

    for idx, ts in enumerate(term_stats):
        scaled_norm = _scale_score(max(0.0, float(ts.score)), max_sc, min_sc, config.score_scaling)
        rank_norm = 1.0 - (idx / float(max(1, n_terms - 1))) if n_terms > 1 else 1.0
        blended_norm = rel * scaled_norm + (1.0 - rel) * rank_norm
        target_fs = int(round(min_fs + blended_norm * (max_fs - min_fs)))

        is_horizontal = rng.random() <= float(config.prefer_horizontal)
        color_hex = _pick_word_color(idx, blended_norm, config)

        placed = False
        cur_fs = target_fs
        while cur_fs >= min_fs and not placed:
            font = _load_pil_font(resolved_font_path, cur_fs, vf_weight=700, font_cache=font_cache)
            tw, th = _measure_text_size(probe_draw, ts.term, font)
            box_w = tw + margin_px * 2
            box_h = th + margin_px * 2
            if not is_horizontal:
                box_w, box_h = box_h, box_w

            bw_g = max(2, int(math.ceil(box_w / scale)))
            bh_g = max(2, int(math.ceil(box_h / scale)))

            if bw_g < gw - 2 and bh_g < gh - 2:
                theta0 = rng.uniform(0.0, 2.0 * math.pi)
                step_angle = 0.28
                max_steps = 520
                for step in range(max_steps):
                    t_ang = theta0 + step * step_angle
                    r_g = (step / float(max_steps)) * max_r
                    gx = int(round(cx_g + r_g * math.cos(t_ang) - bw_g / 2.0))
                    gy = int(round(cy_g + (r_g * (gh / gw)) * math.sin(t_ang) - bh_g / 2.0))
                    if gx < 0 or gy < 0 or gx + bw_g > gw or gy + bh_g > gh:
                        continue
                    rect_sum = (
                        integ[gy + bh_g, gx + bw_g]
                        - integ[gy, gx + bw_g]
                        - integ[gy + bh_g, gx]
                        + integ[gy, gx]
                    )
                    if rect_sum == 0:
                        occ[gy : gy + bh_g, gx : gx + bw_g] = True
                        integ = _rebuild_integral(occ)

                        center_x = (gx + bw_g / 2.0) * scale
                        center_y = (gy + bh_g / 2.0) * scale

                        fill_rgba = (*_hex_to_rgb(color_hex), 255)
                        if is_horizontal:
                            draw.text((center_x, center_y), ts.term, font=font, fill=fill_rgba, anchor="mm")
                        else:
                            tmp_pad = 12
                            tmp_im = Image.new("RGBA", (tw + tmp_pad * 2, th + tmp_pad * 2), (0, 0, 0, 0))
                            tmp_draw = ImageDraw.Draw(tmp_im)
                            tmp_draw.text((tmp_pad + tw / 2.0, tmp_pad + th / 2.0), ts.term, font=font, fill=fill_rgba, anchor="mm")
                            rot_im = tmp_im.rotate(90, expand=True)
                            px = int(round(center_x - rot_im.width / 2.0))
                            py = int(round(center_y - rot_im.height / 2.0))
                            canvas.alpha_composite(rot_im, dest=(px, py))

                        placed_items.append({
                            "term": ts.term,
                            "x": round(center_x, 2),
                            "y": round(center_y, 2),
                            "font_size": cur_fs,
                            "color": color_hex,
                            "rotate": 0 if is_horizontal else -90,
                        })
                        placed = True
                        break

            if not placed:
                step_down = max(2, int(round(cur_fs * 0.16)))
                cur_fs -= step_down

    # PNG 저장 (지정 DPI 메타데이터 기록)
    png_buf = io.BytesIO()
    out_img = canvas if is_transparent else canvas.convert("RGB")
    out_img.save(png_buf, format="PNG", dpi=(int(config.dpi), int(config.dpi)))
    png_bytes = png_buf.getvalue()

    # 동일 좌표계 벡터 SVG 조립
    font_family = "Noto Serif KR, Noto Sans KR, Malgun Gothic, AppleGothic, sans-serif"
    if config.font_path and "sans" in Path(config.font_path).name.lower():
        font_family = "Noto Sans KR, Malgun Gothic, AppleGothic, sans-serif"
    bg_svg = "" if is_transparent else f'<rect width="{w}" height="{h}" fill="{xml_escape(config.background_color)}" />'

    svg_texts: List[str] = []
    for item in placed_items:
        tf_attr = (
            f' transform="rotate({item["rotate"]} {item["x"]} {item["y"]})"'
            if item["rotate"] != 0
            else ""
        )
        svg_texts.append(
            f'  <text x="{item["x"]}" y="{item["y"]}" font-size="{item["font_size"]}" '
            f'font-weight="700" font-family="{xml_escape(font_family)}" '
            f'fill="{xml_escape(item["color"])}" text-anchor="middle" '
            f'dominant-baseline="central"{tf_attr}>{xml_escape(item["term"])}</text>'
        )

    svg_content = (
        f'<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">\n'
        f"  {bg_svg}\n"
        + "\n".join(svg_texts)
        + "\n</svg>\n"
    )

    return png_bytes, svg_content


# ---------------------------------------------------------------------------
# 연구방법론(Methodology) 자동 기술 생성 및 엔드투엔드 파이프라인
# ---------------------------------------------------------------------------
def build_methodology_note_ko(
    config: WordCloudConfig,
    summary: Dict[str, Any],
) -> str:
    weighting_desc = {
        "tf": "단순 용어 출현 빈도(Term Frequency, TF)",
        "df": "문서 출현 빈도(Document Frequency, DF)",
        "tfidf": "가중 TF-IDF (ln((N+1)/(df+1)) + 1)",
        "log_odds": f"정보 디리클레 사전 분포 기반 Log-Odds Ratio z-score (Monroe et al., 2008; prior alpha={config.log_odds_prior_alpha}, 비교군: {summary.get('log_odds_reference')})",
    }[config.weighting]

    hanja_desc = {
        "hangul_unified": "한자·한글 병기 표기(예: 總學生會(총학생회))는 이중 집계 방지를 위해 한글 독음으로 단일 정규화하고 독립 한자어도 한글 독음으로 통일함",
        "keep_paired": "한자·한글 병기 표기는 단일 복합 토큰으로 원형 보존함",
        "hanja_only": "원문에 포함된 순수 한자 어휘만 추출하여 분석함",
        "hangul_only_drop_hanja": "한자·한글 병기에서는 한글 독음만 취하고 독립 한자는 분석에서 제외함",
    }[config.hanja_mode]

    date_span = (
        f"{summary.get('date_min')} ~ {summary.get('date_max')}"
        if summary.get("date_min")
        else "전체 기간"
    )
    fields_used = [
        name
        for flag, name in [
            (config.include_headline, f"표제(가중치 {config.headline_weight})"),
            (config.include_subtitle, f"부제(가중치 {config.subtitle_weight})"),
            (config.include_body, f"본문(가중치 {config.body_weight})"),
            (config.include_caption, f"사진 캡션(가중치 {config.caption_weight})"),
            (config.include_standalone, "광고/공고 등 독립 요소(가중치 1.0)"),
        ]
        if flag
    ]

    return (
        "[학술 논문 연구방법론(Methodology) 기술 초안]\n"
        f"- 분석 코퍼스: 전체 아카이브 {summary.get('total_archive_docs', 0)}건 중 필터링된 "
        f"{summary.get('filtered_docs', 0)}건의 기사 문서 (기간: {date_span}, QA 상태 기준: {config.qa_status_filter}).\n"
        f"- 분석 텍스트 범위: {', '.join(fields_used)}.\n"
        f"- 전처리 및 토크나이징: {summary.get('tokenizer_effective')} 토크나이저 적용, "
        f"{hanja_desc}. "
        f"조사 제거={'적용' if config.strip_korean_particles else '미적용'}, "
        f"단어 길이={config.min_word_len}~{config.max_word_len}자, N-gram={config.ngram_mode}, "
        f"사용자 불용어 {len(config.custom_stopwords)}개 · 합성어 사전 {len(config.user_dict)}개 · 동의어 규칙 {len(config.synonym_map)}건 적용.\n"
        f"- 통계 가중치 및 컷오프: {weighting_desc}. "
        f"최소 출현 빈도(min_tf)={config.min_tf}, 최소 문서 수(min_df)={config.min_df}, "
        f"최대 문서 출현 비율(max_df_ratio)={config.max_df_ratio:.2f}, 상위 {summary.get('selected_terms_count', 0)}개 핵심 키워드 선정.\n"
        f"- 시각화 재현성: {config.width}x{config.height}px ({config.dpi} DPI), 마스크={config.mask_shape}, "
        f"스케일링={config.score_scaling} (relative_scaling={config.relative_scaling}), random_seed={config.random_seed}."
    )


def generate_wordcloud_from_config(
    all_documents: List[CorpusDocument],
    config: WordCloudConfig,
    custom_mask_bytes: Optional[bytes] = None,
) -> WordCloudResult:
    """로드된 코퍼스 문서 목록과 상세 설정으로 워드클라우드 및 통계 패키지를 생성합니다."""
    term_stats, corpus_summary = compute_corpus_term_stats(all_documents, config)
    png_bytes, svg_content = render_wordcloud_visuals(
        term_stats, config, custom_mask_bytes=custom_mask_bytes
    )
    methodology_note = build_methodology_note_ko(config, corpus_summary)
    return WordCloudResult(
        png_bytes=png_bytes,
        svg_content=svg_content,
        term_stats=term_stats,
        corpus_summary=corpus_summary,
        methodology_note_ko=methodology_note,
        config=config,
    )


def generate_wordcloud_from_output_dir(
    output_dir: Path,
    config: WordCloudConfig,
    db: Optional[CheckpointDatabase] = None,
    custom_mask_bytes: Optional[bytes] = None,
) -> WordCloudResult:
    """output_dataset 디렉토리에서 코퍼스를 로드해 연구용 워드클라우드를 생성합니다."""
    docs = load_archive_documents(
        output_dir, db=db, include_standalone=config.include_standalone
    )
    if not docs:
        raise ValueError(f"'{output_dir}' 디렉토리에서 분석 가능한 기사 데이터(page_meta.json)를 찾지 못했습니다.")
    return generate_wordcloud_from_config(docs, config, custom_mask_bytes=custom_mask_bytes)
