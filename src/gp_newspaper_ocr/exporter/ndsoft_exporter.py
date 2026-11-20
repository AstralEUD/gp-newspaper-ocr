from __future__ import annotations

import csv
import datetime
import html
import io
import json
import logging
import re
import shutil
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from gp_newspaper_ocr.exporter.cms_exporter import (
    CMSArticlePayload,
    CMSMediaAsset,
    build_page_cms_payloads,
)
from gp_newspaper_ocr.models.schemas import PageLayoutResult

logger = logging.getLogger(__name__)

_KST = datetime.timezone(datetime.timedelta(hours=9))
_IGNORED_EXPORT_DIR_NAMES = {
    "merged_stories",
    "static_web_archive",
    "ndsoft_export",
}

ARTICLE_CSV_FIELDS = [
    "고유ID",
    "제목",
    "부제",
    "카테고리",
    "작성자",
    "게재일",
    "발행호수",
    "면수",
    "대표이미지",
    "대표이미지캡션",
    "전체이미지목록",
    "전체캡션목록",
    "태그",
    "본문_HTML",
    "본문_텍스트",
]

MEDIA_MANIFEST_FIELDS = [
    "고유ID",
    "자산ID",
    "유형",
    "대표여부",
    "파일명",
    "원본경로",
    "캡션",
    "대체텍스트",
    "SHA256",
]


def _join_media_prefix(prefix: str, filename: str) -> str:
    clean_file = str(filename or "").lstrip("/")
    clean_prefix = str(prefix or "").strip()
    if not clean_prefix:
        return clean_file
    if clean_prefix.endswith("/"):
        return f"{clean_prefix}{clean_file}"
    return f"{clean_prefix}/{clean_file}"


def _payload_media_list(payload: CMSArticlePayload) -> List[CMSMediaAsset]:
    items: List[CMSMediaAsset] = []
    if payload.featured_media is not None:
        items.append(payload.featured_media)
    items.extend(payload.gallery_media or [])
    return items


def _safe_ndsoft_image_name(
    canonical_id: str,
    media: CMSMediaAsset,
    idx: int,
    used_names: Optional[Set[str]] = None,
) -> str:
    """ND소프트 CMS 일괄 업로드용으로 안전한 평탄화 이미지 파일명을 생성합니다."""
    src_name = media.filename or media.local_path or f"img_{idx}.jpg"
    ext = Path(src_name).suffix.lower()
    if ext not in {".jpg", ".jpeg", ".png", ".webp", ".gif"}:
        ext = ".jpg"

    raw_base = f"{canonical_id}_{media.asset_id or f'media_{idx:02d}'}"
    safe_base = re.sub(r"[^A-Za-z0-9_-]+", "_", raw_base).strip("_")
    if not safe_base:
        safe_base = f"nd_img_{idx:03d}"

    candidate = f"{safe_base}{ext}"
    if used_names is None:
        return candidate

    counter = 2
    while candidate in used_names:
        candidate = f"{safe_base}_{counter}{ext}"
        counter += 1
    used_names.add(candidate)
    return candidate


def _format_source_citation(payload: CMSArticlePayload) -> str:
    meta = payload.newspaper_meta or {}
    masthead = str(meta.get("masthead") or "대학신문").strip()
    issue_num = str(meta.get("issue_number") or "").strip()
    issue_date = str(meta.get("issue_date") or payload.date or "").strip()
    page_num = meta.get("page_num")

    parts = [masthead]
    if issue_num:
        parts.append(issue_num)
    if issue_date:
        parts.append(f"({issue_date})")
    if page_num:
        parts.append(f"{page_num}면")
    return "[출전] " + " ".join(parts)


def _render_ndsoft_figure(media: CMSMediaAsset, src_url: str) -> str:
    safe_src = html.escape(src_url, quote=True)
    safe_alt = html.escape((media.alt_text or media.caption or "기사 사진").strip(), quote=True)
    cap_txt = (media.caption or "").strip()
    parts = [
        '<figure class="nd-photo-figure" style="margin:20px auto; text-align:center; max-width:720px;">',
        f'  <img src="{safe_src}" alt="{safe_alt}" style="max-width:100%; height:auto; display:block; margin:0 auto; border-radius:4px;" />',
    ]
    if cap_txt:
        parts.append(
            '  <figcaption style="margin-top:8px; font-size:13px; color:#555555; line-height:1.5;">'
            f"{html.escape(cap_txt)}"
            "</figcaption>"
        )
    parts.append("</figure>")
    return "\n".join(parts)


def build_ndsoft_article_html(
    payload: CMSArticlePayload,
    *,
    image_url_map: Optional[Dict[str, str]] = None,
    include_source_footer: bool = True,
) -> str:
    """
    ND소프트 CMS 웹 에디터(스마트에디터/CKEditor)에 바로 붙여넣거나 CSV 본문으로
    임포트할 수 있도록 인라인 CSS 기반의 HTML 본문을 생성합니다.
    """
    url_map = image_url_map or {}
    html_parts: List[str] = []

    if payload.featured_media is not None:
        feat_src = url_map.get(
            payload.featured_media.asset_id,
            payload.featured_media.relative_path or payload.featured_media.filename,
        )
        html_parts.append(_render_ndsoft_figure(payload.featured_media, feat_src))

    raw_body = (payload.raw_body_text or "").strip()
    paragraphs = [p.strip() for p in re.split(r"\r?\n\s*\r?\n", raw_body) if p.strip()]
    if not paragraphs and raw_body:
        paragraphs = [raw_body]

    gallery = list(payload.gallery_media or [])
    gallery_inserted = False

    for idx, para in enumerate(paragraphs):
        formatted_para = "<br />\n".join(html.escape(line) for line in para.splitlines())
        html_parts.append(
            f'<p style="margin:0 0 16px 0; font-size:16px; line-height:1.85; color:#1e293b;">{formatted_para}</p>'
        )
        if gallery and idx == len(paragraphs) // 2:
            for g_media in gallery:
                g_src = url_map.get(g_media.asset_id, g_media.relative_path or g_media.filename)
                html_parts.append(_render_ndsoft_figure(g_media, g_src))
            gallery_inserted = True

    if gallery and not gallery_inserted:
        for g_media in gallery:
            g_src = url_map.get(g_media.asset_id, g_media.relative_path or g_media.filename)
            html_parts.append(_render_ndsoft_figure(g_media, g_src))

    if include_source_footer:
        citation = html.escape(_format_source_citation(payload))
        html_parts.append(
            '<p class="nd-archive-source" '
            'style="margin-top:24px; padding-top:12px; border-top:1px solid #e2e8f0; '
            f'font-size:13px; color:#64748b;">{citation}</p>'
        )

    return "\n".join(html_parts)


def build_ndsoft_article_plain_text(
    payload: CMSArticlePayload,
    *,
    include_source_footer: bool = True,
) -> str:
    """ND소프트 기사 등록창에서 제목/본문/캡션을 빠르게 복사할 수 있는 구조화 평문을 생성합니다."""
    lines = [
        f"제목: {payload.title}",
    ]
    if payload.subtitle:
        lines.append(f"부제: {payload.subtitle}")
    category = payload.categories[0] if payload.categories else "일반"
    lines.extend([
        f"카테고리: {category}",
        f"작성자: {payload.author or '기자 미상'}",
        f"게재일: {payload.date}",
        "",
        (payload.raw_body_text or "").strip(),
    ])

    all_media = _payload_media_list(payload)
    if all_media:
        lines.extend(["", "[사진 및 캡션]"])
        for idx, media in enumerate(all_media, start=1):
            role = "대표사진" if media.is_featured else "본문사진"
            cap = (media.caption or "").strip() or (media.alt_text or "").strip() or "(캡션 없음)"
            lines.append(f"{idx}. ({role} · {media.filename}) {cap}")

    if include_source_footer:
        lines.extend(["", _format_source_citation(payload)])

    return "\n".join(lines).strip() + "\n"


def build_ndsoft_article_record(
    payload: CMSArticlePayload,
    *,
    image_name_map: Optional[Dict[str, str]] = None,
    media_url_prefix: str = "images/",
    include_source_footer: bool = True,
) -> Dict[str, Any]:
    """ND소프트 CMS 일괄 업로드 CSV / JSON 용 1건 레코드 딕셔너리를 생성합니다."""
    all_media = _payload_media_list(payload)
    name_map = image_name_map or {m.asset_id: m.filename for m in all_media}
    url_map = {
        m.asset_id: _join_media_prefix(media_url_prefix, name_map.get(m.asset_id, m.filename))
        for m in all_media
    }

    meta = payload.newspaper_meta or {}
    featured = payload.featured_media
    featured_name = (
        url_map.get(featured.asset_id, "")
        if featured is not None
        else ""
    )
    featured_cap = (featured.caption or "").strip() if featured is not None else ""

    all_image_urls = [url_map[m.asset_id] for m in all_media]
    all_captions = [(m.caption or "").strip() for m in all_media]

    return {
        "고유ID": payload.canonical_id,
        "제목": payload.title,
        "부제": payload.subtitle or "",
        "카테고리": payload.categories[0] if payload.categories else "일반",
        "작성자": payload.author or "기자 미상",
        "게재일": payload.date,
        "발행호수": str(meta.get("issue_number") or ""),
        "면수": str(meta.get("page_num") or ""),
        "대표이미지": featured_name,
        "대표이미지캡션": featured_cap,
        "전체이미지목록": " | ".join(all_image_urls),
        "전체캡션목록": " | ".join(all_captions),
        "태그": ", ".join(payload.tags or []),
        "본문_HTML": build_ndsoft_article_html(
            payload,
            image_url_map=url_map,
            include_source_footer=include_source_footer,
        ),
        "본문_텍스트": build_ndsoft_article_plain_text(
            payload,
            include_source_footer=include_source_footer,
        ),
    }


def build_ndsoft_single_article_zip(
    payload: CMSArticlePayload,
    *,
    include_source_footer: bool = True,
) -> bytes:
    """단일 기사의 ND소프트 HTML·TXT·JSON과 첨부 사진 파일을 묶은 ZIP 바이트를 생성합니다."""
    all_media = _payload_media_list(payload)
    used_names: Set[str] = set()
    image_name_map: Dict[str, str] = {}
    for idx, media in enumerate(all_media, start=1):
        image_name_map[media.asset_id] = _safe_ndsoft_image_name(
            payload.canonical_id, media, idx, used_names
        )

    url_map = {aid: f"images/{fname}" for aid, fname in image_name_map.items()}
    snippet_html = build_ndsoft_article_html(
        payload,
        image_url_map=url_map,
        include_source_footer=include_source_footer,
    )
    plain_txt = build_ndsoft_article_plain_text(
        payload,
        include_source_footer=include_source_footer,
    )
    record = build_ndsoft_article_record(
        payload,
        image_name_map=image_name_map,
        media_url_prefix="images/",
        include_source_footer=include_source_footer,
    )

    full_doc_html = "\n".join([
        "<!DOCTYPE html>",
        '<html lang="ko">',
        "<head>",
        '<meta charset="utf-8" />',
        f"<title>{html.escape(payload.title)}</title>",
        "</head>",
        '<body style="max-width:780px; margin:32px auto; padding:0 16px; font-family:\'Noto Sans KR\', sans-serif;">',
        f'<h1 style="font-size:26px; margin-bottom:8px;">{html.escape(payload.title)}</h1>',
        (
            f'<p style="font-size:17px; color:#475569; margin-top:0;">{html.escape(payload.subtitle)}</p>'
            if payload.subtitle
            else ""
        ),
        f'<div style="font-size:13px; color:#64748b; margin-bottom:20px;">{html.escape(payload.author)} · {html.escape(payload.date)}</div>',
        snippet_html,
        "</body>",
        "</html>",
    ])

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"{payload.canonical_id}_ndsoft.html", full_doc_html.encode("utf-8"))
        zf.writestr(f"{payload.canonical_id}_ndsoft.txt", plain_txt.encode("utf-8"))
        zf.writestr(
            f"{payload.canonical_id}_ndsoft.json",
            json.dumps(record, ensure_ascii=False, indent=2).encode("utf-8"),
        )
        for media in all_media:
            src_path = Path(media.local_path)
            if src_path.is_file():
                zf.write(src_path, arcname=f"images/{image_name_map[media.asset_id]}")
    return buf.getvalue()


def _discover_completed_output_dirs(dataset_dir: Path) -> Optional[Set[Path]]:
    db_path = dataset_dir / "run_state.sqlite"
    if not db_path.is_file():
        return None
    from gp_newspaper_ocr.orchestrator.db import CheckpointDatabase

    db = CheckpointDatabase(db_path)
    completed_dirs: Set[Path] = set()
    with db._connection() as conn:
        rows = conn.execute(
            "SELECT output_dir FROM page_tasks WHERE status = 'completed' AND output_dir IS NOT NULL AND output_dir != ''"
        ).fetchall()
    for (out_str,) in rows:
        try:
            completed_dirs.add(Path(out_str).resolve())
        except Exception:
            continue
    return completed_dirs


def _render_preview_page_html(records: List[Dict[str, Any]], generated_at: str) -> str:
    cards: List[str] = []
    for idx, rec in enumerate(records, start=1):
        sub_html = (
            f'<div style="color:#475569; font-size:15px; margin-bottom:6px;">{html.escape(rec["부제"])}</div>'
            if rec.get("부제")
            else ""
        )
        cards.append(
            f'<article style="background:#ffffff; border:1px solid #e2e8f0; border-radius:10px; '
            f'padding:24px; margin-bottom:24px; box-shadow:0 1px 2px rgba(0,0,0,0.04);">'
            f'<div style="font-size:12px; color:#64748b; margin-bottom:6px;">'
            f'#{idx} · {html.escape(rec["고유ID"])} · {html.escape(rec["카테고리"])} · '
            f'{html.escape(rec["작성자"])} · {html.escape(rec["게재일"])}'
            f"</div>"
            f'<h2 style="font-size:22px; margin:0 0 8px 0; color:#0f172a;">{html.escape(rec["제목"])}</h2>'
            f"{sub_html}"
            f'<hr style="border:none; border-top:1px solid #f1f5f9; margin:14px 0;" />'
            f'{rec["본문_HTML"]}'
            f"</article>"
        )

    return "\n".join([
        "<!DOCTYPE html>",
        '<html lang="ko">',
        "<head>",
        '<meta charset="utf-8" />',
        '<meta name="viewport" content="width=device-width, initial-scale=1.0" />',
        "<title>ND소프트 CMS 이관 미리보기</title>",
        "</head>",
        '<body style="background:#f8fafc; margin:0; padding:32px 16px; font-family:\'Noto Sans KR\', \'Malgun Gothic\', sans-serif;">',
        '<div style="max-width:880px; margin:0 auto;">',
        '<header style="margin-bottom:28px;">',
        '<h1 style="margin:0 0 6px 0; font-size:26px; color:#0f172a;">ND소프트 CMS 이관 미리보기</h1>',
        f'<p style="margin:0; color:#475569; font-size:14px;">총 {len(records):,}건 기사 · 생성 시각: {html.escape(generated_at)}</p>',
        "</header>",
        "".join(cards) if cards else '<p style="color:#64748b;">내보낼 기사가 없습니다.</p>',
        "</div>",
        "</body>",
        "</html>",
    ])


def export_ndsoft_bundle(
    dataset_dir: Path,
    out_dir: Optional[Path] = None,
    *,
    media_url_prefix: str = "images/",
    encoding: str = "utf-8-sig",
    completed_only: bool = True,
    include_source_footer: bool = True,
    create_zip: bool = True,
) -> Dict[str, Any]:
    """
    `output_dataset` 내의 분석 완료 지면들을 ND소프트 언론사 홈페이지 CMS 이관용
    패키지(CSV · 미디어 매니페스트 · 평탄화 images 폴더 · HTML 미리보기 · 안내문 · 선택적 ZIP)로 일괄 내보냅니다.
    """
    dataset_dir = Path(dataset_dir)
    if out_dir is None:
        out_dir = dataset_dir / "ndsoft_export"
    out_dir = Path(out_dir)
    images_dir = out_dir / "images"
    out_dir.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)

    # 기존 잔존 이미지 정리 후 새로 채움
    for old_img in images_dir.iterdir():
        if old_img.is_file():
            try:
                old_img.unlink(missing_ok=True)
            except OSError:
                pass

    completed_dirs = _discover_completed_output_dirs(dataset_dir) if completed_only else None

    candidate_pages: List[tuple[tuple[str, int, str], Path, PageLayoutResult]] = []
    if dataset_dir.is_dir():
        for child in sorted(dataset_dir.iterdir()):
            if not child.is_dir():
                continue
            if child.name.startswith("_") or child.name in _IGNORED_EXPORT_DIR_NAMES:
                continue
            if out_dir.resolve() == child.resolve():
                continue
            meta_p = child / "page_meta.json"
            if not meta_p.is_file():
                continue
            if completed_dirs is not None and child.resolve() not in completed_dirs:
                continue
            try:
                raw_text = meta_p.read_text(encoding="utf-8")
                page_res = PageLayoutResult.model_validate_json(raw_text)
            except Exception as e:
                logger.warning(f"[NDSoftExport] 지면 메타 로드 실패 ({meta_p}): {e}")
                continue
            sort_key = (
                page_res.issue_date or "9999-99-99",
                int(page_res.page_num or 999),
                child.name,
            )
            candidate_pages.append((sort_key, child, page_res))

    candidate_pages.sort(key=lambda item: item[0])

    used_image_names: Set[str] = set()
    article_records: List[Dict[str, Any]] = []
    media_rows: List[Dict[str, Any]] = []
    copied_images_count = 0

    for _, page_dir, page_res in candidate_pages:
        payloads = build_page_cms_payloads(page_res, page_dir, media_url_prefix=media_url_prefix)
        for payload in payloads:
            all_media = _payload_media_list(payload)
            name_map: Dict[str, str] = {}
            for m_idx, media in enumerate(all_media, start=1):
                safe_name = _safe_ndsoft_image_name(
                    payload.canonical_id, media, m_idx, used_image_names
                )
                name_map[media.asset_id] = safe_name
                src_path = Path(media.local_path)
                dst_path = images_dir / safe_name
                copied = False
                if src_path.is_file():
                    shutil.copyfile(src_path, dst_path)
                    copied = True
                    copied_images_count += 1
                media_rows.append({
                    "고유ID": payload.canonical_id,
                    "자산ID": media.asset_id,
                    "유형": media.asset_type,
                    "대표여부": "Y" if media.is_featured else "N",
                    "파일명": safe_name if copied else "",
                    "원본경로": media.relative_path,
                    "캡션": (media.caption or "").strip(),
                    "대체텍스트": (media.alt_text or "").strip(),
                    "SHA256": media.sha256_hash or "",
                })

            article_records.append(
                build_ndsoft_article_record(
                    payload,
                    image_name_map=name_map,
                    media_url_prefix=media_url_prefix,
                    include_source_footer=include_source_footer,
                )
            )

    csv_encoding = (encoding or "utf-8-sig").strip()
    csv_errors = "replace" if csv_encoding.lower() in {"cp949", "euc-kr", "euc_kr", "ms949"} else "strict"

    csv_path = out_dir / "ndsoft_articles_import.csv"
    with open(csv_path, "w", encoding=csv_encoding, errors=csv_errors, newline="") as f:
        writer = csv.DictWriter(f, fieldnames=ARTICLE_CSV_FIELDS)
        writer.writeheader()
        for row in article_records:
            writer.writerow(row)

    media_manifest_path = out_dir / "media_manifest.csv"
    with open(media_manifest_path, "w", encoding=csv_encoding, errors=csv_errors, newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MEDIA_MANIFEST_FIELDS)
        writer.writeheader()
        for m_row in media_rows:
            writer.writerow(m_row)

    generated_at = datetime.datetime.now(_KST).strftime("%Y-%m-%d %H:%M:%S KST")
    preview_html_path = out_dir / "ndsoft_articles_preview.html"
    preview_html_path.write_text(
        _render_preview_page_html(article_records, generated_at),
        encoding="utf-8",
    )

    readme_path = out_dir / "README_ND소프트_이관안내.txt"
    readme_lines = [
        "======================================================================",
        " ND소프트 언론사 홈페이지 CMS 이관 패키지 사용 안내",
        "======================================================================",
        f"생성 시각   : {generated_at}",
        f"대상 지면   : {len(candidate_pages):,}개 지면",
        f"총 기사 수  : {len(article_records):,}건",
        f"추출 사진 수: {copied_images_count:,}개",
        f"CSV 인코딩  : {csv_encoding}",
        f"미디어 접두 : {media_url_prefix}",
        "",
        "[1] 파일 구성",
        "  1) ndsoft_articles_import.csv : 기사 일괄 등록/DB 이관용 CSV (제목·부제·작성자·게재일·HTML본문·캡션 포함)",
        "  2) media_manifest.csv         : 기사별 사진 매핑 및 캡션·SHA256 무결성 매니페스트",
        "  3) images/                    : 모든 첨부 사진·삽화를 단일 폴더로 평탄화한 이미지 모음",
        "  4) ndsoft_articles_preview.html : 브라우저로 열어 HTML 본문 및 사진 캡션을 사전 검수하는 페이지",
        "",
        "[2] ND소프트 CMS 등록 방법",
        "  - 대량 DB 이관 시: images/ 폴더를 서버 이미지 경로(예: /upload/archive/)에 올린 뒤,",
        "    `--media-prefix https://도메인/upload/archive/` 옵션으로 다시 생성하거나 CSV 내 이미지 경로를 매핑해 일괄 임포트하세요.",
        "  - 개별 기사 등록 시: 앱의 [아카이브 · 분석 · CMS] -> [CMS 배포] 탭 또는 ndsoft_articles_preview.html에서",
        "    HTML 본문 또는 평문+캡션을 복사하여 ND소프트 기사 편집기에 바로 붙여넣고 images/ 사진을 첨부하세요.",
        "",
    ]
    readme_path.write_text("\n".join(readme_lines), encoding="utf-8")

    zip_path: Optional[Path] = None
    if create_zip:
        zip_path = out_dir / "ndsoft_export_bundle.zip"
        with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            for meta_file in (csv_path, media_manifest_path, preview_html_path, readme_path):
                zf.write(meta_file, arcname=meta_file.name)
            for img_file in sorted(images_dir.iterdir()):
                if img_file.is_file():
                    zf.write(img_file, arcname=f"images/{img_file.name}")

    return {
        "out_dir": out_dir,
        "csv_path": csv_path,
        "media_manifest_path": media_manifest_path,
        "preview_html_path": preview_html_path,
        "readme_path": readme_path,
        "zip_path": zip_path,
        "page_count": len(candidate_pages),
        "article_count": len(article_records),
        "image_count": copied_images_count,
    }
