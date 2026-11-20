import datetime
import hashlib
import html
import json
import math
import re
import zoneinfo
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, Set
import httpx
from pydantic import BaseModel, Field

from gp_newspaper_ocr.models.schemas import Article, ImageAsset, PageLayoutResult
from gp_newspaper_ocr.extractor.image_utils import sanitize_filename
from gp_newspaper_ocr.config import settings

_KST = zoneinfo.ZoneInfo("Asia/Seoul")


def _join_media_url(prefix: str, relative_path: str) -> str:
    """http:// 또는 https:// 스킴의 '//'를 보존하면서 미디어 URL을 안전하게 결합합니다."""
    clean_prefix = (prefix or "").rstrip("/")
    clean_rel = (relative_path or "").lstrip("/")
    if not clean_prefix:
        return f"/{clean_rel}" if clean_rel else ""
    return f"{clean_prefix}/{clean_rel}" if clean_rel else clean_prefix


_FILE_SHA256_CACHE: Dict[Tuple[str, int, int], str] = {}


def _compute_file_sha256(file_path: Path) -> str:
    """파일의 SHA-256 해시를 계산합니다 (mtime/size 기반 메모리 캐싱 적용)."""
    if not file_path.exists() or not file_path.is_file():
        return ""
    try:
        st = file_path.stat()
        cache_key = (str(file_path.resolve()), st.st_mtime_ns, st.st_size)
        cached = _FILE_SHA256_CACHE.get(cache_key)
        if cached is not None:
            return cached

        h = hashlib.sha256()
        with open(file_path, "rb") as f:
            while chunk := f.read(65536):
                h.update(chunk)
        digest = h.hexdigest()
        if len(_FILE_SHA256_CACHE) > 8192:
            _FILE_SHA256_CACHE.clear()
        _FILE_SHA256_CACHE[cache_key] = digest
        return digest
    except Exception:
        return ""


def _compute_text_sha256(text: str) -> str:
    """텍스트의 SHA-256 해시를 계산합니다."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class CMSMediaAsset(BaseModel):
    """CMS 업로드용 미디어 자산 메타데이터 (전역 고유 식별 및 중복 업로드 방지 해시 포함)"""
    asset_id: str
    asset_type: str  # photo, illustration, cartoon, chart
    shape_type: str  # rectangle, irregular (누끼)
    local_path: str
    relative_path: str
    filename: str = ""
    caption: str = ""
    alt_text: str = ""
    is_featured: bool = False
    sha256_hash: str = ""
    match_confidence: float = 1.0  # 0.0 ~ 1.0 (명시적: 1.0, 근접성 추정: 0.7~0.9)
    match_method: str = "explicit"  # explicit | geometric_proximity | global_assigned


class CMSArticlePayload(BaseModel):
    """WordPress, Ghost, Strapi 등 웹 뉴스 CMS에 즉시 업로드 가능한 표준 기사 모델"""
    id: str
    canonical_id: str = ""
    slug: str
    title: str
    subtitle: Optional[str] = None
    author: str = ""
    date: str
    categories: List[str] = Field(default_factory=list)
    tags: List[str] = Field(default_factory=list)
    featured_media: Optional[CMSMediaAsset] = None
    gallery_media: List[CMSMediaAsset] = Field(default_factory=list)
    content_html: str
    content_markdown: str
    raw_body_text: str
    content_sha256: str = ""
    newspaper_meta: Dict[str, Any] = Field(default_factory=dict)
    status: str = "draft"  # draft, publish


def _box_distance(box1, box2) -> float:
    """두 정규화 박스 중심점 간의 유클리드 거리를 계산합니다."""
    c1_y = (box1.ymin + box1.ymax) / 2.0
    c1_x = (box1.xmin + box1.xmax) / 2.0
    c2_y = (box2.ymin + box2.ymax) / 2.0
    c2_x = (box2.xmin + box2.xmax) / 2.0
    return math.sqrt((c1_y - c2_y) ** 2 + (c1_x - c2_x) ** 2)


def _boxes_overlap_or_close(box1, box2, threshold: float = 50.0) -> bool:
    """두 정규화 박스 간에 교차하거나 임계값 이내로 인접해 있는지 검사합니다."""
    x_overlap = not (box1.xmax + threshold < box2.xmin or box2.xmax + threshold < box1.xmin)
    y_overlap = not (box1.ymax + threshold < box2.ymin or box2.ymax + threshold < box1.ymin)
    return x_overlap and y_overlap


def _resolve_media_file_path(
    asset: ImageAsset,
    page_result: PageLayoutResult,
    output_dir: Path,
) -> Tuple[Path, str]:
    """
    시각 자산의 실제 파일 경로 및 고유 파일명을 탐색합니다.
    (전역 고유 파일명 -> 하위 폴더 -> 최상위 폴더 순)
    """
    pref_ext = "png" if asset.shape_type == "irregular" else "jpg"
    alt_ext = "jpg" if pref_ext == "png" else "png"
    safe_type = sanitize_filename(asset.asset_type)

    clean_date = (page_result.issue_date or "unknown_date").replace(".", "-").replace("/", "-")
    p_num = f"p{page_result.page_num:02d}" if page_result.page_num else "p01"

    for ext in (pref_ext, alt_ext):
        unique_filename = f"{clean_date}_{p_num}_{asset.id}_{safe_type}.{ext}"
        global_path = output_dir / "visual_assets" / unique_filename
        sub_path = output_dir / "visual_assets" / f"{asset.id}_{safe_type}.{ext}"
        root_path = output_dir / f"{asset.id}.{ext}"

        if global_path.exists():
            return global_path, f"visual_assets/{unique_filename}"
        if sub_path.exists():
            return sub_path, f"visual_assets/{sub_path.name}"
        if root_path.exists():
            return root_path, root_path.name

    fallback_root = output_dir / f"{asset.id}.{pref_ext}"
    return fallback_root, fallback_root.name


def match_article_images(
    article: Article,
    page_result: PageLayoutResult,
    output_dir: Path,
    excluded_asset_ids: Optional[Set[str]] = None,
) -> Tuple[Optional[CMSMediaAsset], List[CMSMediaAsset]]:
    """
    기사와 시각 자산(사진/삽화)의 1:N 매칭을 정밀 판정합니다.
    1. 명시적 attached_image_ids 매칭 (confidence 1.0)
    2. 기사 세그먼트와 이미지 박스 간 기하학적 근접성/포함 관계 보정 매칭 (confidence 0.75~0.9)
    3. 대표 사진(Featured image)과 본문 삽입 사진(Gallery) 분류
    """
    excluded = excluded_asset_ids or set()
    matched_entries: List[Tuple[ImageAsset, float, str]] = []  # (asset, confidence, method)

    # 1. 명시적 ID 매칭 (다른 기사에 이미 배정/예약된 ID는 1:1 배분 원칙으로 제외)
    for img_id in article.attached_image_ids:
        if img_id in excluded:
            continue
        found = next((a for a in page_result.visual_assets if a.id == img_id), None)
        if found and found.id not in [m[0].id for m in matched_entries]:
            matched_entries.append((found, 1.0, "explicit"))

    # 2. 기하학적 근접성 보정 (ID 연결이 없고 아직 배정되지 않은 사진 바인딩)
    if not matched_entries:
        for asset in page_result.visual_assets:
            if not asset.box or asset.id in excluded:
                continue
            for seg in article.layout_segments:
                if _boxes_overlap_or_close(seg.box, asset.box, threshold=30.0):
                    dist = _box_distance(seg.box, asset.box)
                    # 거리가 가까울수록 높은 신뢰도 (0.75 ~ 0.92)
                    conf = max(0.70, min(0.92, 1.0 - (dist / 1000.0)))
                    matched_entries.append((asset, round(conf, 2), "geometric_proximity"))
                    break

    # 3. CMS 미디어 객체 생성
    cms_media_list: List[CMSMediaAsset] = []
    for asset, conf, method in matched_entries:
        actual_path, rel_path = _resolve_media_file_path(asset, page_result, output_dir)
        sha256 = _compute_file_sha256(actual_path)

        caption = asset.caption or ""
        alt_text = asset.context_text or caption or f"{article.headline} 관련 사진"

        cms_media_list.append(CMSMediaAsset(
            asset_id=asset.id,
            asset_type=asset.asset_type,
            shape_type=asset.shape_type,
            local_path=str(actual_path.resolve()),
            relative_path=rel_path,
            filename=actual_path.name,
            caption=caption,
            alt_text=alt_text,
            sha256_hash=sha256,
            match_confidence=conf,
            match_method=method,
        ))

    if not cms_media_list:
        return None, []

    # 첫 번째 사진을 대표 사진(Featured Media)으로 지정
    featured = cms_media_list[0]
    featured.is_featured = True
    gallery = cms_media_list[1:]

    return featured, gallery


def generate_cms_article_payload(
    article: Article,
    page_result: PageLayoutResult,
    output_dir: Path,
    media_url_prefix: Optional[str] = None,
    excluded_asset_ids: Optional[Set[str]] = None,
) -> CMSArticlePayload:
    """
    개별 기사를 웹 CMS(WordPress / Ghost / Strapi) 규격의 완결된 페이로드 객체로 변환합니다.
    본문 내에 적절한 위치로 대표 사진 및 캡션 figure 태그가 자동 삽입됩니다.
    """
    prefix = (media_url_prefix or settings.media_cdn_base_url).rstrip("/")
    featured_img, gallery_imgs = match_article_images(
        article, page_result, output_dir, excluded_asset_ids=excluded_asset_ids
    )

    # 1. URL Slug 생성
    clean_date = (page_result.issue_date or "1988-01-01").replace(".", "-").replace("/", "-")
    p_num = f"p{page_result.page_num:02d}" if page_result.page_num else "p01"
    safe_title_slug = sanitize_filename(article.headline, max_len=25).lower().replace("_", "-")
    slug = f"{clean_date}-{p_num}-{article.id}-{safe_title_slug}".strip("-")

    # 2. 본문 문단 분할 및 HTML 변환
    paragraphs = [p.strip() for p in article.body_text.split("\n") if p.strip()]
    html_parts: List[str] = []

    # 부제 있을 경우 서두에 삽입
    if article.subtitle:
        safe_sub = html.escape(article.subtitle)
        html_parts.append(f'<p class="article-subtitle font-semibold text-lg text-slate-600 mb-4">{safe_sub}</p>')

    def _render_figure(img: CMSMediaAsset, css_class: str) -> str:
        src = html.escape(_join_media_url(prefix, img.relative_path), quote=True)
        alt = html.escape(img.alt_text, quote=True)
        cap = html.escape(img.caption)
        return (
            f'<figure class="{css_class} my-6">\n'
            f'  <img src="{src}" alt="{alt}" class="w-full h-auto rounded-lg shadow-sm" />\n'
            f'  <figcaption class="text-sm text-slate-500 mt-2 italic">{cap}</figcaption>\n'
            f'</figure>'
        )

    # 대표 사진이 있을 경우 상단 figure로 삽입
    if featured_img:
        html_parts.append(_render_figure(featured_img, "article-featured-image"))

    # 본문 문단들 추가 (문단이 없는 포토뉴스 등도 갤러리 이미지를 누락하지 않음)
    gallery_inserted = False
    for idx, para in enumerate(paragraphs):
        html_parts.append(f'<p class="mb-4 leading-relaxed text-slate-800">{html.escape(para)}</p>')

        # 추가 갤러리 이미지가 있을 경우 중간 문단 뒤에 삽입
        if gallery_imgs and idx == len(paragraphs) // 2:
            for g_img in gallery_imgs:
                html_parts.append(_render_figure(g_img, "article-inline-image"))
            gallery_inserted = True

    if gallery_imgs and not gallery_inserted:
        for g_img in gallery_imgs:
            html_parts.append(_render_figure(g_img, "article-inline-image"))

    content_html = "\n".join(html_parts)

    # 3. 마크다운 변환
    md_parts = [f"# {article.headline}\n"]
    if article.subtitle:
        md_parts.append(f"> **{article.subtitle}**\n")
    if featured_img:
        md_parts.append(f"![{featured_img.alt_text}]({featured_img.relative_path})\n*{featured_img.caption}*\n")
    for para in paragraphs:
        md_parts.append(f"{para}\n")
    for g_img in gallery_imgs:
        md_parts.append(f"![{g_img.alt_text}]({g_img.relative_path})\n*{g_img.caption}*\n")
    content_markdown = "\n".join(md_parts)

    # 4. 카테고리 & 태그 구성
    categories = []
    if article.category:
        categories.append(article.category)
    if page_result.masthead:
        categories.append(page_result.masthead)

    tags = ["대학신문 아카이브", f"{clean_date[:4]}년"]
    if page_result.issue_number:
        tags.append(page_result.issue_number)
    if page_result.page_num:
        tags.append(f"{page_result.page_num}면")

    # 5. 본문 SHA-256 해시 및 정규 ID
    full_text_for_hash = f"{article.headline}\n{article.subtitle or ''}\n{article.body_text}"
    content_sha256 = _compute_text_sha256(full_text_for_hash)
    canonical_id = f"{clean_date}_{p_num}_{article.id}"

    return CMSArticlePayload(
        id=canonical_id,
        canonical_id=canonical_id,
        slug=slug,
        title=article.headline,
        subtitle=article.subtitle,
        author=article.byline or "기자 미상",
        date=clean_date,
        categories=categories,
        tags=tags,
        featured_media=featured_img,
        gallery_media=gallery_imgs,
        content_html=content_html,
        content_markdown=content_markdown,
        raw_body_text=article.body_text,
        content_sha256=content_sha256,
        newspaper_meta={
            "masthead": page_result.masthead,
            "issue_date": page_result.issue_date,
            "issue_number": page_result.issue_number,
            "page_num": page_result.page_num,
            "original_article_id": article.id,
            "continuation": article.continuation.model_dump() if article.continuation else None,
        },
        status="draft",
    )


def build_page_cms_payloads(
    page_result: PageLayoutResult,
    output_dir: Path,
    media_url_prefix: Optional[str] = None,
) -> List[CMSArticlePayload]:
    """
    디스크에 쓰기 작업을 수행하지 않고 지면 내 모든 기사의 CMS 페이로드를 생성합니다.
    (명시적 연결 사진 사전 예약 및 전역 1:1 사진 배분으로 기사 간 중복 할당 방지)
    """
    output_dir = Path(output_dir)
    explicitly_reserved_ids: Set[str] = {
        img_id
        for art in page_result.articles
        for img_id in (art.attached_image_ids or [])
        if img_id
    }
    assigned_asset_ids: Set[str] = set()
    payloads: List[CMSArticlePayload] = []

    for art in page_result.articles:
        own_explicit = set(art.attached_image_ids or [])
        excluded_for_art = assigned_asset_ids | (explicitly_reserved_ids - own_explicit)
        payload = generate_cms_article_payload(
            art,
            page_result,
            output_dir,
            media_url_prefix=media_url_prefix,
            excluded_asset_ids=excluded_for_art,
        )
        if payload.featured_media:
            assigned_asset_ids.add(payload.featured_media.asset_id)
        for g in payload.gallery_media:
            assigned_asset_ids.add(g.asset_id)
        payloads.append(payload)

    return payloads


def export_page_cms_articles(
    page_result: PageLayoutResult,
    output_dir: Path,
    media_url_prefix: Optional[str] = None,
) -> List[CMSArticlePayload]:
    """
    해당 지면의 모든 기사를 CMS JSON 규격으로 변환하여 articles/ 하위에 저장합니다.
    (지면 단위 전역 1:1 사진 배분으로 복수 기사 간 사진 중복 할당 방지)
    """
    output_dir = Path(output_dir)
    articles_dir = output_dir / "articles"
    articles_dir.mkdir(parents=True, exist_ok=True)

    payloads = build_page_cms_payloads(
        page_result,
        output_dir,
        media_url_prefix=media_url_prefix,
    )
    for art, payload in zip(page_result.articles, payloads):
        cms_json_path = articles_dir / f"{art.id}_cms.json"
        with open(cms_json_path, "w", encoding="utf-8") as f:
            f.write(payload.model_dump_json(indent=2))

    return payloads


def export_dataset_cms_bundle(dataset_dir: Path) -> Path:
    """
    output_dataset 전체 디렉토리를 순회하여 모든 기사의 CMS 페이로드를
    단일 대량 업로드 JSON 파일(`cms_bulk_upload_payload.json`)로 통합 생성합니다.
    """
    dataset_dir = Path(dataset_dir)
    cms_files = list(dataset_dir.glob("*/articles/*_cms.json"))

    all_articles = []
    for cf in cms_files:
        try:
            with open(cf, "r", encoding="utf-8") as f:
                all_articles.append(json.load(f))
        except Exception:
            continue

    bundle_path = dataset_dir / "cms_bulk_upload_payload.json"
    with open(bundle_path, "w", encoding="utf-8") as f:
        json.dump({
            "version": "1.0",
            "total_articles": len(all_articles),
            "generated_at": datetime.datetime.now(_KST).isoformat(),
            "source_dir": str(dataset_dir.resolve()),
            "articles": all_articles,
        }, f, ensure_ascii=False, indent=2)

    return bundle_path


def send_cms_webhook(
    payload_data: Dict[str, Any],
    webhook_url: str,
    bearer_token: Optional[str] = None,
    timeout: float = 30.0,
) -> Dict[str, Any]:
    """
    CMS 기사 페이로드(단일 기사 또는 벌크 번들)를 외부 HTTP Webhook 엔드포인트로 전송합니다.
    """
    url = (webhook_url or "").strip()
    if not (url.startswith("http://") or url.startswith("https://")):
        raise ValueError("유효한 http:// 또는 https:// Webhook URL을 입력하세요.")

    headers: Dict[str, str] = {"Content-Type": "application/json"}
    token = (bearer_token or "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"

    with httpx.Client(timeout=timeout) as client:
        resp = client.post(url, headers=headers, json=payload_data)

    return {
        "ok": resp.is_success,
        "status_code": resp.status_code,
        "response_text": (resp.text or "")[:1000],
    }
