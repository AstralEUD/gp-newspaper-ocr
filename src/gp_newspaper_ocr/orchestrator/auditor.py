from __future__ import annotations

from collections import Counter
import json
import re
from pathlib import Path
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field

from gp_newspaper_ocr.extractor.hanja_utils import convert_hanja_word_to_hangul


def _normalize_issue_number(raw: Optional[str]) -> str:
    """호수 표기 편차('제201호', '201호', '201')를 정규화합니다."""
    if not raw:
        return ""
    m = re.search(r"(\d+)", str(raw))
    return f"{int(m.group(1))}호" if m else ""


def _normalize_masthead_for_grouping(raw: Optional[str]) -> str:
    """제호의 한자/한글 표기 편차('安東大學報' vs '안동대학보')와 공백을 정규화합니다."""
    if not raw:
        return ""
    cleaned = re.sub(r"\([가-힣\s]+\)", "", str(raw))
    cleaned = re.sub(
        r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+",
        lambda m: convert_hanja_word_to_hangul(m.group(0)),
        cleaned,
    )
    return re.sub(r"[\s\-_·.]+", "", cleaned).lower()


class IssueAuditReport(BaseModel):
    """호수 단위 아카이브 완결성 감사 보고서"""
    issue_identifier: str  # 예: "1994.10.18(201호)" 또는 "1994-10-18"
    masthead: Optional[str] = None
    issue_date: Optional[str] = None
    issue_number: Optional[str] = None
    total_pages_found: int = 0
    pages_list: List[int] = Field(default_factory=list)
    missing_pages: List[int] = Field(default_factory=list)
    is_complete: bool = True
    has_date_mismatch: bool = False
    date_mismatches: List[str] = Field(default_factory=list)
    total_articles: int = 0
    total_images: int = 0
    empty_article_count: int = 0
    unreadable_marker_count: int = 0
    missing_asset_files_count: int = 0
    warnings: List[str] = Field(default_factory=list)
    quality_warnings: List[str] = Field(default_factory=list)


def _match_asset_stem(stem: str, asset_id: str) -> bool:
    return (
        stem == asset_id
        or stem.startswith(f"{asset_id}_")
        or f"_{asset_id}_" in stem
        or stem.endswith(f"_{asset_id}")
    )


def _asset_file_exists(page_dir: Path, asset_id: str) -> bool:
    if not asset_id:
        return True
    img_exts = {".png", ".jpg", ".jpeg", ".webp"}
    visual_dir = page_dir / "visual_assets"
    if visual_dir.is_dir():
        for p in visual_dir.iterdir():
            if p.is_file() and p.suffix.lower() in img_exts and _match_asset_stem(p.stem, asset_id):
                return True
    for p in page_dir.iterdir():
        if p.is_file() and p.suffix.lower() in img_exts and _match_asset_stem(p.stem, asset_id):
            return True
    return False


def audit_archive_issues(dataset_dir: Path) -> List[IssueAuditReport]:
    """
    output_dataset 디렉토리의 모든 지면 산출물을 분석하여
    호수별 지면 누락(예: 1~8면 중 5면 빠짐), 날짜/호수 불일치 및 본문/자산 품질을 정밀 감사합니니다.
    """
    dataset_dir = Path(dataset_dir)
    if not dataset_dir.exists():
        return []

    meta_files = list(dataset_dir.glob("*/page_meta.json"))
    parsed_pages: List[Dict[str, Any]] = []
    date_to_norms: Dict[str, set[str]] = {}

    for mf in meta_files:
        try:
            with open(mf, "r", encoding="utf-8") as f:
                meta = json.load(f)
            folder_name = mf.parent.name
            meta["_folder_name"] = folder_name
            meta["_path"] = mf.parent
            date_key = (meta.get("issue_date") or "").replace(".", "-").replace("/", "-")
            norm_num = _normalize_issue_number(meta.get("issue_number"))
            meta["_date_key"] = date_key
            meta["_norm_num"] = norm_num
            parsed_pages.append(meta)
            if date_key and norm_num:
                date_to_norms.setdefault(date_key, set()).add(norm_num)
        except Exception:
            continue

    issues_map: Dict[str, List[Dict[str, Any]]] = {}
    for meta in parsed_pages:
        date_key = meta["_date_key"]
        norm_num = meta["_norm_num"]
        if date_key and not norm_num:
            cands = date_to_norms.get(date_key, set())
            if len(cands) == 1:
                norm_num = next(iter(cands))
        # 호수가 존재하면 호수 기준으로 묶어 동일 호수 내 지면 간 날짜 오인식(불일치)을 탐지
        if norm_num:
            masthead_key = _normalize_masthead_for_grouping(meta.get("masthead"))
            group_key = f"{masthead_key}::{norm_num}"
        elif date_key:
            group_key = f"date::{date_key}"
        else:
            folder_name = meta["_folder_name"]
            group_key = folder_name.split("_p")[0] if "_p" in folder_name else folder_name
        issues_map.setdefault(group_key, []).append(meta)

    reports: List[IssueAuditReport] = []

    for issue_key, pages_meta in sorted(issues_map.items()):
        pages_found: List[int] = []
        date_set = set()
        mastheads = set()
        issue_nums = set()
        art_count = 0
        img_count = 0
        empty_art_cnt = 0
        unreadable_cnt = 0
        missing_assets_cnt = 0
        warnings: List[str] = []
        quality_warnings: List[str] = []

        for p_meta in pages_meta:
            p_num = p_meta.get("page_num")
            if p_num is not None and isinstance(p_num, int):
                pages_found.append(p_num)
            elif "_folder_name" in p_meta:
                m = re.search(r"_p(\d+)", p_meta["_folder_name"])
                if m:
                    pages_found.append(int(m.group(1)))

            if p_meta.get("issue_date"):
                date_set.add(p_meta["issue_date"])
            if p_meta.get("masthead"):
                mastheads.add(p_meta["masthead"])
            norm_n = _normalize_issue_number(p_meta.get("issue_number")) or (
                str(p_meta["issue_number"]).strip() if p_meta.get("issue_number") else ""
            )
            if norm_n:
                issue_nums.add(norm_n)

            articles = p_meta.get("articles", [])
            visual_assets = p_meta.get("visual_assets", [])
            art_count += len(articles)
            img_count += len(visual_assets)

            for art in articles:
                body = (art.get("body_text") or "").strip()
                if not body:
                    empty_art_cnt += 1
                unreadable_cnt += body.count("[판독불가]") + (art.get("headline") or "").count("[판독불가]")

            page_dir = p_meta.get("_path")
            if isinstance(page_dir, Path):
                for va in visual_assets:
                    va_id = str(va.get("id") or "")
                    if va_id and not _asset_file_exists(page_dir, va_id):
                        missing_assets_cnt += 1

        raw_pages_found = list(pages_found)
        dup_pages = sorted([p for p, cnt in Counter(raw_pages_found).items() if cnt > 1])
        pages_found = sorted(list(set(pages_found)))
        missing_pages: List[int] = []
        if pages_found:
            min_p = 1
            max_p = max(pages_found)
            full_range = set(range(min_p, max_p + 1))
            missing_pages = sorted(list(full_range - set(pages_found)))

        has_date_mismatch = len(date_set) > 1
        date_mismatches = list(date_set) if has_date_mismatch else []
        if has_date_mismatch:
            warnings.append(f"지면 간 발행일 불일치 발견: {date_mismatches}")

        if dup_pages:
            warnings.append(f"중복된 지면 번호 발견: {dup_pages} (동일 면이 2개 이상 폴더로 저장됨)")

        if missing_pages:
            warnings.append(f"빠진 지면이 있습니다: {missing_pages} (1~{max(pages_found)}면 중 누락)")

        if empty_art_cnt > 0:
            quality_warnings.append(f"빈 본문 기사 {empty_art_cnt}건 감지됨")
        if unreadable_cnt > 0:
            quality_warnings.append(f"[판독불가] 마커 {unreadable_cnt}회 잔존")
        if missing_assets_cnt > 0:
            quality_warnings.append(f"시각 자산 이미지 파일 누락 {missing_assets_cnt}건")

        primary_date = sorted(date_set)[0].replace(".", "-").replace("/", "-") if date_set else ""
        primary_num = sorted(issue_nums)[0] if issue_nums else ""
        display_identifier = f"{primary_date}_{primary_num}".strip("_") or issue_key

        rep = IssueAuditReport(
            issue_identifier=display_identifier,
            masthead=", ".join(sorted(mastheads)) if mastheads else None,
            issue_date=", ".join(sorted(date_set)) if date_set else None,
            issue_number=", ".join(sorted(issue_nums)) if issue_nums else None,
            total_pages_found=len(pages_found),
            pages_list=pages_found,
            missing_pages=missing_pages,
            is_complete=(len(missing_pages) == 0 and not has_date_mismatch and len(pages_found) > 0),
            has_date_mismatch=has_date_mismatch,
            date_mismatches=date_mismatches,
            total_articles=art_count,
            total_images=img_count,
            empty_article_count=empty_art_cnt,
            unreadable_marker_count=unreadable_cnt,
            missing_asset_files_count=missing_assets_cnt,
            warnings=warnings,
            quality_warnings=quality_warnings,
        )
        reports.append(rep)

    return reports
