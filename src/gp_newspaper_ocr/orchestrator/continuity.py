from __future__ import annotations

import json
from pathlib import Path
from typing import List, Dict, Any, Optional

from gp_newspaper_ocr.models.schemas import Article, PageLayoutResult
from gp_newspaper_ocr.extractor.image_utils import sanitize_filename


def find_and_merge_continued_articles(dataset_dir: Path) -> List[Dict[str, Any]]:
    """
    여러 지면의 page_meta.json을 탐색하여 '지면 간 이어짐(to_page / from_page)'으로
    연결된 기사들을 자동으로 결합하여 merged_stories/ 디렉토리에 통합 기사로 저장합니다.
    """
    dataset_dir = Path(dataset_dir)
    meta_files = list(dataset_dir.glob("*/page_meta.json"))

    pages: List[PageLayoutResult] = []
    page_dirs: Dict[str, Path] = {}

    for mf in meta_files:
        try:
            with open(mf, "r", encoding="utf-8") as f:
                data = json.load(f)
                result = PageLayoutResult.model_validate(data)
                key = f"{result.issue_date}_p{result.page_num}"
                pages.append(result)
                page_dirs[key] = mf.parent
        except Exception:
            continue

    merged_results: List[Dict[str, Any]] = []
    merged_dir = dataset_dir / "merged_stories"
    merged_dir.mkdir(parents=True, exist_ok=True)

    # 연결 출발 기사(to_page) 찾기
    for p1 in pages:
        for art1 in p1.articles:
            if art1.continuation and art1.continuation.direction == "to_page" and art1.continuation.target_page:
                target_page_num = art1.continuation.target_page

                # 대상 페이지에서 이어지는 기사 탐색
                p2 = next((p for p in pages if p.issue_date == p1.issue_date and p.page_num == target_page_num), None)
                if not p2:
                    continue

                # 헤드라인 유사도 또는 from_page 플래그 매칭
                art2 = None
                for candidate in p2.articles:
                    if candidate.continuation and candidate.continuation.direction == "from_page":
                        art2 = candidate
                        break
                    # 제목 키워드 유사 매칭
                    if art1.headline in candidate.headline or candidate.headline in art1.headline:
                        art2 = candidate
                        break

                if art2:
                    # 두 기사 통합 본문 생성
                    combined_body = (
                        f"[{p1.page_num}면 본문]\n{art1.body_text.strip()}\n\n"
                        f"[-- {target_page_num}면으로 이어짐 --]\n\n"
                        f"[{target_page_num}면 본문]\n{art2.body_text.strip()}"
                    )

                    merged_headline = art1.headline
                    safe_title = sanitize_filename(merged_headline)
                    merged_filename = f"{p1.issue_date}_p{p1.page_num}_to_p{target_page_num}_{safe_title}.txt"
                    merged_path = merged_dir / merged_filename

                    doc = [
                        "=" * 80,
                        " [지면 간 연계 기사 통합 아카이브 (Cross-page Merged Story)]",
                        "-" * 80,
                        f" ■ 신문 제호   : {p1.masthead or '미상'}",
                        f" ■ 발행 일자   : {p1.issue_date}",
                        f" ■ 기사 표제   : {merged_headline}",
                        f" ■ 게재 지면   : {p1.page_num}면 -> {target_page_num}면",
                        f" ■ 담당 기자   : {art1.byline or art2.byline or '미상'}",
                        "=" * 80,
                        "",
                        "[통합 기사 본문]",
                        combined_body,
                    ]

                    with open(merged_path, "w", encoding="utf-8") as f:
                        f.write("\n".join(doc))

                    merged_results.append({
                        "headline": merged_headline,
                        "from_page": p1.page_num,
                        "to_page": target_page_num,
                        "file_path": str(merged_path),
                    })

    return merged_results
