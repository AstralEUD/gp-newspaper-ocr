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
        """FTS5 가상 테이블 생성 (기사 제목, 부제, 기자, 본문 등 전문 색인)."""
        with self._get_connection() as conn:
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
                    tokenize = 'unicode61 remove_diacritics 2'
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

    def search(
        self,
        query: str,
        category: Optional[str] = None,
        year: Optional[str] = None,
        limit: int = 40,
    ) -> List[Dict[str, Any]]:
        """
        전문 검색 쿼리를 실행하여 매칭된 기사 목록과 본문 스니펫(하이라이트)을 반환합니다.
        """
        query = query.strip()
        if not query:
            return []

        # 쿼리 파싱: 큰따옴표 감싼 구문은 원문 검색, 띄어쓰기된 개별 단어들은 prefix(*) AND 검색
        raw_q = query.strip()
        if raw_q.startswith('"') and raw_q.endswith('"') and len(raw_q) > 2:
            exact_phrase = raw_q[1:-1].replace('"', '').strip()
            safe_query = f'"{exact_phrase}"'
        else:
            tokens = [re.sub(r'[^\w가-힣]', '', t) for t in raw_q.split()]
            tokens = [t for t in tokens if t]
            if not tokens:
                return []
            safe_query = " AND ".join(f'"{t}"*' for t in tokens)

        with self._get_connection() as conn:
            sql = """
                SELECT 
                    article_id, issue_date, issue_number, page_num, masthead,
                    category, headline, subtitle, byline, output_dir,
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
                return [dict(r) for r in rows]
            except sqlite3.OperationalError:
                # 쿼리 오류 시 단순 LIKE 폴백 (카테고리/연도 필터 유지)
                fallback_sql = """
                    SELECT 
                        article_id, issue_date, issue_number, page_num, masthead,
                        category, headline, subtitle, byline, output_dir,
                        body_text AS highlight_snippet, 0 AS rank
                    FROM articles_fts
                    WHERE (headline LIKE ? OR body_text LIKE ?)
                """
                like_term = f"%{query}%"
                fallback_params: List[Any] = [like_term, like_term]

                if category and category != "전체":
                    fallback_sql += " AND category = ?"
                    fallback_params.append(category)

                if year and year != "전체":
                    fallback_sql += " AND issue_date LIKE ?"
                    fallback_params.append(f"{year}%")

                fallback_sql += " LIMIT ?"
                fallback_params.append(limit)

                rows = conn.execute(fallback_sql, fallback_params).fetchall()
                results = []
                for r in rows:
                    d = dict(r)
                    d["highlight_snippet"] = d["highlight_snippet"][:200] + "..."
                    results.append(d)
                return results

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
