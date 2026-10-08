from __future__ import annotations

import json
import re
from pathlib import Path
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field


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
    warnings: List[str] = Field(default_factory=list)


def audit_archive_issues(dataset_dir: Path) -> List[IssueAuditReport]:
    """
    output_dataset 디렉토리의 모든 지면 산출물을 분석하여
    호수별 지면 누락(예: 1~8면 중 5면 빠짐) 및 날짜/호수 불일치를 정밀 감사합니니다.
    """
    dataset_dir = Path(dataset_dir)
    if not dataset_dir.exists():
        return []

    # 지면 메타데이터 수집
    # 예: 1994-10-18_p01/page_meta.json
    meta_files = list(dataset_dir.glob("*/page_meta.json"))

    # 호수/발행일 기준으로 그룹화
    issues_map: Dict[str, List[Dict[str, Any]]] = {}

    for mf in meta_files:
        try:
            with open(mf, "r", encoding="utf-8") as f:
                meta = json.load(f)
            folder_name = mf.parent.name
            meta["_folder_name"] = folder_name
            meta["_path"] = str(mf.parent)

            # 호수 식별자 추출 (발행일_호수 우선, 없으면 폴더명 앞부분)
            date_key = (meta.get("issue_date") or "").replace(".", "-").replace("/", "-")
            num_key = meta.get("issue_number") or ""
            key = f"{date_key}_{num_key}".strip("_")
            if not key:
                key = folder_name.split("_p")[0] if "_p" in folder_name else folder_name

            if key not in issues_map:
                issues_map[key] = []
            issues_map[key].append(meta)
        except Exception:
            continue

    reports: List[IssueAuditReport] = []

    for issue_key, pages_meta in sorted(issues_map.items()):
        pages_found: List[int] = []
        date_set = set()
        mastheads = set()
        issue_nums = set()
        art_count = 0
        img_count = 0
        warnings = []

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
            if p_meta.get("issue_number"):
                issue_nums.add(str(p_meta["issue_number"]))

            art_count += len(p_meta.get("articles", []))
            img_count += len(p_meta.get("visual_assets", []))

        pages_found = sorted(list(set(pages_found)))
        missing_pages: List[int] = []
        if pages_found:
            min_p = 1  # 신문은 1면부터 시작
            max_p = max(pages_found)
            full_range = set(range(min_p, max_p + 1))
            missing_pages = sorted(list(full_range - set(pages_found)))

        has_date_mismatch = len(date_set) > 1
        date_mismatches = list(date_set) if has_date_mismatch else []
        if has_date_mismatch:
            warnings.append(f"지면 간 발행일 불일치 발견: {date_mismatches}")

        if missing_pages:
            warnings.append(f"빠진 지면이 있습니다: {missing_pages} (1~{max(pages_found)}면 중 누락)")

        rep = IssueAuditReport(
            issue_identifier=issue_key,
            masthead=", ".join(mastheads) if mastheads else None,
            issue_date=", ".join(date_set) if date_set else None,
            issue_number=", ".join(issue_nums) if issue_nums else None,
            total_pages_found=len(pages_found),
            pages_list=pages_found,
            missing_pages=missing_pages,
            is_complete=(len(missing_pages) == 0 and not has_date_mismatch and len(pages_found) > 0),
            has_date_mismatch=has_date_mismatch,
            date_mismatches=date_mismatches,
            total_articles=art_count,
            total_images=img_count,
            warnings=warnings,
        )
        reports.append(rep)

    return reports
