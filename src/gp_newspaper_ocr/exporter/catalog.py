from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import List, Dict, Any, Tuple

from gp_newspaper_ocr.models.schemas import PageLayoutResult


def generate_archive_catalog(dataset_dir: Path) -> Tuple[Path, Path]:
    """
    output_dataset 전체의 기사들을 스캔하여 종합 색인 파일인
    articles_catalog.csv 및 articles_catalog.json을 생성합니다.
    """
    dataset_dir = Path(dataset_dir)
    meta_files = list(dataset_dir.glob("*/page_meta.json"))

    catalog_records: List[Dict[str, Any]] = []

    for mf in meta_files:
        try:
            with open(mf, "r", encoding="utf-8") as f:
                data = json.load(f)
                res = PageLayoutResult.model_validate(data)
                page_dir = mf.parent

                for art in res.articles:
                    cms_path = page_dir / "articles" / f"{art.id}_cms.json"
                    txt_path = page_dir / f"article_{art.id}.txt"

                    record = {
                        "issue_date": res.issue_date or "",
                        "issue_number": res.issue_number or "",
                        "page_num": res.page_num or 1,
                        "masthead": res.masthead or "",
                        "article_id": art.id,
                        "category": art.category or "일반",
                        "headline": art.headline,
                        "subtitle": art.subtitle or "",
                        "byline": art.byline or "",
                        "char_count": len(art.body_text),
                        "has_images": len(art.attached_image_ids) > 0,
                        "attached_image_count": len(art.attached_image_ids),
                        "continuation_direction": art.continuation.direction if art.continuation else "none",
                        "continuation_target": art.continuation.target_page if art.continuation else None,
                        "page_folder": page_dir.name,
                        "article_txt_file": str(txt_path.relative_to(dataset_dir)) if txt_path.exists() else "",
                        "cms_json_file": str(cms_path.relative_to(dataset_dir)) if cms_path.exists() else "",
                    }
                    catalog_records.append(record)
        except Exception:
            continue

    # 1. CSV 생성
    csv_path = dataset_dir / "articles_catalog.csv"
    if catalog_records:
        fieldnames = list(catalog_records[0].keys())
        with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(catalog_records)
    else:
        with open(csv_path, "w", encoding="utf-8-sig") as f:
            f.write("")

    # 2. JSON 생성
    json_path = dataset_dir / "articles_catalog.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(catalog_records, f, ensure_ascii=False, indent=2)

    return csv_path, json_path
