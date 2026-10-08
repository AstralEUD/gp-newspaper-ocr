from __future__ import annotations

import json
import re
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from pydantic import BaseModel, Field

from gp_newspaper_ocr.models.schemas import Article, ImageAsset, PageLayoutResult
from gp_newspaper_ocr.extractor.image_utils import sanitize_filename


class CMSMediaAsset(BaseModel):
    """CMS 업로드용 미디어 자산 메타데이터"""
    asset_id: str
    asset_type: str  # photo, illustration, cartoon, chart
    shape_type: str  # rectangle, irregular (누끼)
    local_path: str
    relative_path: str
    caption: str = ""
    alt_text: str = ""
    is_featured: bool = False


class CMSArticlePayload(BaseModel):
    """WordPress, Ghost, Strapi 등 웹 뉴스 CMS에 즉시 업로드 가능한 표준 기사 모델"""
    id: str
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
    newspaper_meta: Dict[str, Any] = Field(default_factory=dict)
    status: str = "draft"  # draft, publish


def _boxes_overlap_or_close(box1, box2, threshold: float = 50.0) -> bool:
    """두 정규화 박스 간에 교차하거나 임계값 이내로 인접해 있는지 검사합니다."""
    # box: ymin, xmin, ymax, xmax
    x_overlap = not (box1.xmax + threshold < box2.xmin or box2.xmax + threshold < box1.xmin)
    y_overlap = not (box1.ymax + threshold < box2.ymin or box2.ymax + threshold < box1.ymin)
    return x_overlap and y_overlap


def match_article_images(
    article: Article,
    page_result: PageLayoutResult,
    output_dir: Path,
) -> Tuple[Optional[CMSMediaAsset], List[CMSMediaAsset]]:
    """
    기사와 시각 자산(사진/삽화)의 1:N 매칭을 정밀 판정합니다.
    1. 명시적 attached_image_ids 매칭
    2. 기사 세그먼트와 이미지 박스 간 기하학적 근접성/포함 관계 보정 매칭
    3. 대표 사진(Featured image)과 본문 삽입 사진(Gallery) 분류
    """
    matched_assets: List[ImageAsset] = []

    # 1. 명시적 ID 매칭
    for img_id in article.attached_image_ids:
        found = next((a for a in page_result.visual_assets if a.id == img_id), None)
        if found and found not in matched_assets:
            matched_assets.append(found)

    # 2. 기하학적 근접성 보정 (ID 연결이 누락된 경우에도 인접 사진 자동 바인딩)
    if not matched_assets:
        for asset in page_result.visual_assets:
            if not asset.box:
                continue
            for seg in article.layout_segments:
                if _boxes_overlap_or_close(seg.box, asset.box, threshold=30.0):
                    if asset not in matched_assets:
                        matched_assets.append(asset)
                    break

    # 3. CMS 미디어 객체 생성
    cms_media_list: List[CMSMediaAsset] = []
    for asset in matched_assets:
        # 파일 경로 탐색 (visual_assets/ 폴더 또는 루트 폴더)
        ext = "png" if asset.shape_type == "irregular" else "jpg"
        safe_type = sanitize_filename(asset.asset_type)

        sub_path = output_dir / "visual_assets" / f"{asset.id}_{safe_type}.{ext}"
        root_path = output_dir / f"{asset.id}.{ext}"

        actual_path = sub_path if sub_path.exists() else root_path
        rel_path = f"visual_assets/{actual_path.name}" if sub_path.exists() else actual_path.name

        caption = asset.caption or ""
        alt_text = asset.context_text or caption or f"{article.headline} 관련 사진"

        cms_media_list.append(CMSMediaAsset(
            asset_id=asset.id,
            asset_type=asset.asset_type,
            shape_type=asset.shape_type,
            local_path=str(actual_path.resolve()),
            relative_path=rel_path,
            caption=caption,
            alt_text=alt_text,
        ))

    if not cms_media_list:
        return None, []

    # 첫 번째 사진 또는 가장 상단에 위치한 사진을 대표 사진(Featured Media)으로 지정
    featured = cms_media_list[0]
    featured.is_featured = True
    gallery = cms_media_list[1:]

    return featured, gallery


def generate_cms_article_payload(
    article: Article,
    page_result: PageLayoutResult,
    output_dir: Path,
    media_url_prefix: str = "/media",
) -> CMSArticlePayload:
    """
    개별 기사를 웹 CMS(WordPress / Ghost / Strapi) 규격의 완결된 페이로드 객체로 변환합니다.
    본문 내에 적절한 위치로 대표 사진 및 캡션 figure 태그가 자동 삽입됩니다.
    """
    featured_img, gallery_imgs = match_article_images(article, page_result, output_dir)

    # 1. URL Slug 생성
    clean_date = (page_result.issue_date or "1988-01-01").replace(".", "-").replace("/", "-")
    p_num = f"p{page_result.page_num:02d}" if page_result.page_num else "p01"
    safe_title_slug = sanitize_filename(article.headline, max_len=30).lower().replace("_", "-")
    slug = f"{clean_date}-{p_num}-{article.id}-{safe_title_slug}".strip("-")

    # 2. 본문 문단 분할 및 HTML 변환
    paragraphs = [p.strip() for p in article.body_text.split("\n") if p.strip()]
    html_parts: List[str] = []

    # 부제 있을 경우 서두에 삽입
    if article.subtitle:
        html_parts.append(f'<p class="article-subtitle font-semibold text-lg text-slate-600 mb-4">{article.subtitle}</p>')

    # 대표 사진이 있을 경우 상단 figure로 삽입
    if featured_img:
        img_src = f"{media_url_prefix}/{featured_img.relative_path}".replace("//", "/")
        fig_html = (
            f'<figure class="article-featured-image my-6">\n'
            f'  <img src="{img_src}" alt="{featured_img.alt_text}" class="w-full h-auto rounded-lg shadow-sm" />\n'
            f'  <figcaption class="text-sm text-slate-500 mt-2 italic">{featured_img.caption}</figcaption>\n'
            f'</figure>'
        )
        html_parts.append(fig_html)

    # 본문 문단들 추가
    for idx, para in enumerate(paragraphs):
        html_parts.append(f'<p class="mb-4 leading-relaxed text-slate-800">{para}</p>')

        # 추가 갤러리 이미지가 있을 경우 중간 문단 뒤에 삽입
        if gallery_imgs and idx == len(paragraphs) // 2:
            for g_img in gallery_imgs:
                g_src = f"{media_url_prefix}/{g_img.relative_path}".replace("//", "/")
                g_fig = (
                    f'<figure class="article-inline-image my-6">\n'
                    f'  <img src="{g_src}" alt="{g_img.alt_text}" class="w-full h-auto rounded-lg shadow-sm" />\n'
                    f'  <figcaption class="text-sm text-slate-500 mt-2 italic">{g_img.caption}</figcaption>\n'
                    f'</figure>'
                )
                html_parts.append(g_fig)

    content_html = "\n".join(html_parts)

    # 3. 마크다운 변환
    md_parts = [f"# {article.headline}\n"]
    if article.subtitle:
        md_parts.append(f"> **{article.subtitle}**\n")
    if featured_img:
        md_parts.append(f"![{featured_img.alt_text}]({featured_img.relative_path})\n*{featured_img.caption}*\n")
    for para in paragraphs:
        md_parts.append(f"{para}\n")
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

    return CMSArticlePayload(
        id=f"{clean_date}_{p_num}_{article.id}",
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


def export_page_cms_articles(
    page_result: PageLayoutResult,
    output_dir: Path,
) -> List[CMSArticlePayload]:
    """해당 지면의 모든 기사를 CMS JSON 규격으로 변환하여 articles/ 하위에 저장합니다."""
    output_dir = Path(output_dir)
    articles_dir = output_dir / "articles"
    articles_dir.mkdir(parents=True, exist_ok=True)

    payloads: List[CMSArticlePayload] = []
    for art in page_result.articles:
        payload = generate_cms_article_payload(art, page_result, output_dir)
        cms_json_path = articles_dir / f"{art.id}_cms.json"
        with open(cms_json_path, "w", encoding="utf-8") as f:
            f.write(payload.model_dump_json(indent=2))
        payloads.append(payload)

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
            "generated_at": str(Path().resolve()),
            "articles": all_articles,
        }, f, ensure_ascii=False, indent=2)

    return bundle_path
