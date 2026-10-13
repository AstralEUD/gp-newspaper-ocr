from __future__ import annotations

import re
import sqlite3
import json
from pathlib import Path
from typing import List, Dict, Any, Optional

from gp_newspaper_ocr.models.schemas import PageLayoutResult


class ArticleSearchEngine:
    """SQLite FTS5 기반의 4,000장 대규모 신문 기사 전문(Full-Text) 검색 엔진."""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_fts()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=60.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 60000")
        return conn

    def _init_fts(self) -> None:
        """FTS5 가상 테이블 생성 (기사 제목, 부제, 기자, 본문 등 전문 색인 - 한글 부분일치 trigram 지원)."""
        with self._get_connection() as conn:
            # 기존 테이블의 토크나이저 검사 (unicode61인 경우 trigram으로 자동 업그레이드)
            row = conn.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name='articles_fts'").fetchone()
            if row and "trigram" not in str(row["sql"]).lower():
                # 기존 구버전 테이블 삭제 후 재생성 (이후 재인덱싱 지원)
                conn.execute("DROP TABLE IF EXISTS articles_fts")

            conn.execute("""
                CREATE VIRTUAL TABLE IF NOT EXISTS articles_fts USING fts5(
                    article_id UNINDEXED,
                    issue_date,
                    issue_number,
                    page_num UNINDEXED,
                    masthead,
                    category,
                    headline,
                    subtitle,
                    byline,
                    body_text,
                    output_dir UNINDEXED,
                    tokenize = 'trigram'
                )
            """)
            conn.commit()

    def index_page_articles(
        self,
        page_result: PageLayoutResult,
        output_dir: Path,
    ) -> int:
        """한 지면의 모든 기사를 FTS5 인덱스에 삽입/갱신합니다."""
        inserted = 0
        with self._get_connection() as conn:
            # 기존 동일 지면 기사 인덱스 정리
            out_str = str(output_dir.resolve())
            conn.execute("DELETE FROM articles_fts WHERE output_dir = ?", (out_str,))

            for art in page_result.articles:
                conn.execute(
                    """
                    INSERT INTO articles_fts (
                        article_id, issue_date, issue_number, page_num, masthead,
                        category, headline, subtitle, byline, body_text, output_dir
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        art.id,
                        page_result.issue_date or "",
                        page_result.issue_number or "",
                        page_result.page_num or 1,
                        page_result.masthead or "",
                        art.category or "일반",
                        art.headline,
                        art.subtitle or "",
                        art.byline or "",
                        art.body_text,
                        out_str,
                    ),
                )
                inserted += 1
            conn.commit()
        return inserted

    def _generate_fallback_snippet(self, text: str, query: str, max_chars: int = 180) -> str:
        """LIKE 폴백 시 검색어가 포함된 문맥 주변을 하이라이트 마크업으로 스니펫 생성합니다."""
        if not text:
            return ""
        idx = text.lower().find(query.lower())
        if idx == -1:
            return text[:max_chars] + ("..." if len(text) > max_chars else "")
        start = max(0, idx - 40)
        end = min(len(text), idx + len(query) + 80)
        snippet = text[start:end]
        # 하이라이트 태그 삽입
        pat = re.compile(re.escape(query), re.IGNORECASE)
        hl = pat.sub(lambda m: f'<mark class="bg-amber-200 text-slate-900 font-semibold px-1 rounded">{m.group(0)}</mark>', snippet)
        prefix = "..." if start > 0 else ""
        suffix = "..." if end < len(text) else ""
        return f"{prefix}{hl}{suffix}"

    def search(
        self,
        query: str,
        category: Optional[str] = None,
        year: Optional[str] = None,
        limit: int = 40,
    ) -> List[Dict[str, Any]]:
        """
        전문 검색 쿼리를 실행하여 매칭된 기사 목록과 본문 스니펫(하이라이트)을 반환합니다.
        3글자 이상: FTS5 trigram MATCH로 초고속 부분일치 및 BM25 랭킹.
        1~2글자 또는 결과 0건: LIKE 부분일치로 자동 전환하여 '교수', '선거' 등 2음절 누락 0%.
        """
        query = query.strip()
        if not query:
            return []

        clean_q = re.sub(r'[^\w가-힣\s]', '', query).strip()
        tokens = [t for t in clean_q.split() if t]
        if not tokens:
            return []

        # 3글자 이상 토큰이 있는지 확인
        has_trigram_token = any(len(t) >= 3 for t in tokens)

        results: List[Dict[str, Any]] = []

        with self._get_connection() as conn:
            # 1. trigram MATCH 시도 (3글자 이상인 경우)
            if has_trigram_token:
                # trigram에서 3글자 이상인 토큰들로 쿼리 구성
                match_parts = [f'"{t}"' for t in tokens if len(t) >= 3]
                safe_query = " AND ".join(match_parts)
                sql = """
                    SELECT 
                        article_id, issue_date, issue_number, page_num, masthead,
                        category, headline, subtitle, byline, body_text, output_dir,
                        snippet(articles_fts, -1, '<mark class="bg-amber-200 text-slate-900 font-semibold px-1 rounded">', '</mark>', '...', 25) AS highlight_snippet,
                        bm25(articles_fts) AS rank
                    FROM articles_fts
                    WHERE articles_fts MATCH ?
                """
                params: List[Any] = [safe_query]

                if category and category != "전체":
                    sql += " AND category = ?"
                    params.append(category)

                if year and year != "전체":
                    sql += " AND issue_date LIKE ?"
                    params.append(f"{year}%")

                sql += " ORDER BY rank LIMIT ?"
                params.append(limit)

                try:
                    rows = conn.execute(sql, params).fetchall()
                    results = [dict(r) for r in rows]
                except sqlite3.OperationalError:
                    results = []

            # 2. 결과가 없거나 1~2글자 검색어인 경우: LIKE 하이브리드 폴백
            if not results:
                like_conditions = []
                fallback_params: List[Any] = []
                for t in tokens:
                    like_conditions.append("(headline LIKE ? OR body_text LIKE ? OR byline LIKE ?)")
                    like_term = f"%{t}%"
                    fallback_params.extend([like_term, like_term, like_term])

                fallback_sql = f"""
                    SELECT 
                        article_id, issue_date, issue_number, page_num, masthead,
                        category, headline, subtitle, byline, body_text, output_dir,
                        0 AS rank
                    FROM articles_fts
                    WHERE {' AND '.join(like_conditions)}
                """

                if category and category != "전체":
                    fallback_sql += " AND category = ?"
                    fallback_params.append(category)

                if year and year != "전체":
                    fallback_sql += " AND issue_date LIKE ?"
                    fallback_params.append(f"{year}%")

                fallback_sql += " LIMIT ?"
                fallback_params.append(limit)

                rows = conn.execute(fallback_sql, fallback_params).fetchall()
                for r in rows:
                    d = dict(r)
                    b_text = d.get("body_text", "")
                    source_for_snippet = b_text
                    if tokens[0].lower() not in b_text.lower() and tokens[0].lower() in d.get("headline", "").lower():
                        source_for_snippet = f"[{d.get('headline')}] {b_text}"
                    d["highlight_snippet"] = self._generate_fallback_snippet(source_for_snippet, tokens[0])
                    results.append(d)

        return results

    def get_article_details(
        self,
        article_id: str,
        output_dir: Optional[Union[str, Path]] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        기사 ID와 산출물 디렉토리를 바탕으로 기사의 전문, 첨부 사진, 지면 레이아웃 정보를 정밀 조회합니다.
        """
        article_row = None
        with self._get_connection() as conn:
            if output_dir:
                row = conn.execute(
                    """
                    SELECT article_id, issue_date, issue_number, page_num, masthead,
                           category, headline, subtitle, byline, body_text, output_dir
                    FROM articles_fts
                    WHERE article_id = ? AND output_dir = ?
                    LIMIT 1
                    """,
                    (article_id, str(Path(output_dir).resolve())),
                ).fetchone()
                if row:
                    article_row = dict(row)

            if not article_row:
                row = conn.execute(
                    """
                    SELECT article_id, issue_date, issue_number, page_num, masthead,
                           category, headline, subtitle, byline, body_text, output_dir
                    FROM articles_fts
                    WHERE article_id = ?
                    LIMIT 1
                    """,
                    (article_id,),
                ).fetchone()
                if row:
                    article_row = dict(row)

        if not article_row:
            return None

        out_path = Path(article_row.get("output_dir") or "")
        meta_file = out_path / "page_meta.json"

        attached_images: List[Dict[str, Any]] = []
        page_overlay_path: Optional[str] = None
        all_articles_summary: List[Dict[str, Any]] = []

        if meta_file.exists():
            try:
                with open(meta_file, "r", encoding="utf-8") as f:
                    page_meta = json.load(f)

                # 같은 지면의 모든 기사 표제 목록
                for a in page_meta.get("articles", []):
                    all_articles_summary.append({
                        "id": a.get("id"),
                        "headline": a.get("headline", ""),
                        "category": a.get("category", ""),
                    })

                # 해당 기사의 attached_image_ids 찾기
                target_art = next((a for a in page_meta.get("articles", []) if a.get("id") == article_id), None)
                target_img_ids = set()
                if target_art:
                    target_img_ids = set(target_art.get("attached_image_ids", []))

                # 시각 자산 폴더에서 사진 파일 매칭
                visual_dir = out_path / "visual_assets"
                for va in page_meta.get("visual_assets", []):
                    va_id = va.get("id", "")
                    va_type = va.get("asset_type", "photo")
                    va_caption = va.get("caption", "")

                    is_attached = va_id in target_img_ids or len(page_meta.get("articles", [])) == 1

                    img_file = None
                    if visual_dir.is_dir():
                        candidates = list(visual_dir.glob(f"*{va_id}*.*"))
                        if candidates:
                            img_file = candidates[0]

                    if not img_file:
                        candidates_root = list(out_path.glob(f"*{va_id}*.*"))
                        if candidates_root:
                            img_file = candidates_root[0]

                    if img_file and img_file.exists():
                        attached_images.append({
                            "id": va_id,
                            "type": va_type,
                            "caption": va_caption,
                            "path": str(img_file),
                            "is_directly_attached": is_attached,
                        })

                # 디버그 오버레이 이미지
                dbg_p = out_path / "debug_overlay.jpg"
                if dbg_p.exists():
                    page_overlay_path = str(dbg_p)
            except Exception as e:
                logger.debug(f"Failed to load page_meta for article {article_id}: {e}")

        return {
            **article_row,
            "attached_images": attached_images,
            "page_overlay_path": page_overlay_path,
            "all_articles": all_articles_summary,
        }

    def index_all_output_pages(self, dataset_dir: Path) -> int:
        """output_dataset 디렉토리의 모든 page_meta.json을 읽어 전체 색인을 재구축합니다."""
        dataset_dir = Path(dataset_dir)
        meta_files = list(dataset_dir.glob("*/page_meta.json"))
        total_indexed = 0

        for mf in meta_files:
            try:
                with open(mf, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    res = PageLayoutResult.model_validate(data)
                    cnt = self.index_page_articles(res, mf.parent)
                    total_indexed += cnt
            except Exception:
                continue

        return total_indexed
