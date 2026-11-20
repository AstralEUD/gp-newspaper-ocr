from __future__ import annotations

from contextlib import contextmanager
import html
import json
import logging
import re
import sqlite3
from pathlib import Path
from typing import Iterator, List, Dict, Any, Optional, Union

from gp_newspaper_ocr.extractor.hanja_utils import convert_hanja_word_to_hangul
from gp_newspaper_ocr.models.schemas import PageLayoutResult

logger = logging.getLogger(__name__)

_HANJA_SEQ_RE = re.compile(r"([\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+)(?:\s*\(\s*([가-힣\s]+)\s*\))?")
_MARK_OPEN_SENTINEL = "\x01MKS\x02"
_MARK_CLOSE_SENTINEL = "\x01MKE\x02"
_MARK_HTML_OPEN = '<mark class="bg-amber-200 text-slate-900 font-semibold px-1 rounded">'
_MARK_HTML_CLOSE = "</mark>"


def _contains_hanja(text: str) -> bool:
    return any(
        ("\u3400" <= ch <= "\u4dbf") or ("\u4e00" <= ch <= "\u9fff") or ("\uf900" <= ch <= "\ufaff")
        for ch in (text or "")
    )


def _expand_hanja_text(text: str) -> str:
    """한자·한글 병기 문구와 순수 한자어를 정규화하여 한자<->한글 교차 검색 색인 텍스트를 생성합니다."""
    if not text:
        return ""

    def _repl(match: re.Match) -> str:
        hanja_part = match.group(1)
        paired_hangul = match.group(2)
        reading = paired_hangul.strip() if paired_hangul else convert_hanja_word_to_hangul(hanja_part)
        if reading and reading != hanja_part:
            return f"{hanja_part} {reading}"
        return hanja_part

    return _HANJA_SEQ_RE.sub(_repl, text)


def _build_search_text(headline: str, subtitle: str, byline: str, body_text: str) -> str:
    joined = "\n".join(p for p in (headline, subtitle, byline, body_text) if p)
    return _expand_hanja_text(joined)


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
        conn.execute("PRAGMA temp_store = MEMORY")
        conn.execute("PRAGMA cache_size = -16000")
        return conn

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        """트랜잭션 완료/예외 후에도 SQLite 커넥션을 반드시 close() 하여 핸들 누수를 방지합니다."""
        conn = self._get_connection()
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_fts(self) -> None:
        """FTS5 가상 테이블 생성 (기사 제목, 부제, 기자, 본문 등 전문 색인 - 한글 부분일치 trigram 지원)."""
        with self._connection() as conn:
            # 기존 테이블의 토크나이저 및 스키마 검사 (trigram + search_text 미포함 시 자동 업그레이드)
            row = conn.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name='articles_fts'").fetchone()
            if row:
                sql_l = str(row["sql"]).lower()
                if "trigram" not in sql_l or "search_text" not in sql_l:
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
                    search_text,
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
        with self._connection() as conn:
            # 기존 동일 지면 기사 인덱스 정리
            out_str = str(output_dir.resolve())
            conn.execute("DELETE FROM articles_fts WHERE output_dir = ?", (out_str,))

            for art in page_result.articles:
                s_text = _build_search_text(
                    art.headline,
                    art.subtitle or "",
                    art.byline or "",
                    art.body_text or "",
                )
                conn.execute(
                    """
                    INSERT INTO articles_fts (
                        article_id, issue_date, issue_number, page_num, masthead,
                        category, headline, subtitle, byline, body_text, search_text, output_dir
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                        s_text,
                        out_str,
                    ),
                )
                inserted += 1
            conn.commit()
        return inserted

    def _format_safe_fts_snippet(
        self,
        raw_snippet: Optional[str],
        body_text: str,
        headline: str,
        tokens: List[str],
    ) -> str:
        """FTS5 스니펫 원문을 HTML 이스케이프한 뒤 안전한 mark 태그만 복원합니다."""
        if raw_snippet and _MARK_OPEN_SENTINEL in raw_snippet:
            escaped = html.escape(raw_snippet)
            return escaped.replace(_MARK_OPEN_SENTINEL, _MARK_HTML_OPEN).replace(_MARK_CLOSE_SENTINEL, _MARK_HTML_CLOSE)

        probe_q = tokens[0] if tokens else ""
        src = body_text or ""
        if probe_q and probe_q.lower() not in src.lower() and probe_q.lower() in (headline or "").lower():
            src = f"[{headline}] {src}"
        return self._generate_fallback_snippet(src, probe_q)

    def _generate_fallback_snippet(self, text: str, query: str, max_chars: int = 180) -> str:
        """LIKE 폴백 시 HTML 이스케이프 후 검색어 주변 문맥에 안전한 하이라이트 마크업을 생성합니다."""
        if not text:
            return ""
        idx = text.lower().find(query.lower()) if query else -1
        if idx == -1:
            plain = text[:max_chars] + ("..." if len(text) > max_chars else "")
            return html.escape(plain)
        start = max(0, idx - 40)
        end = min(len(text), idx + len(query) + 80)
        snippet = text[start:end]
        escaped_snippet = html.escape(snippet)
        escaped_query = html.escape(query)
        pat = re.compile(re.escape(escaped_query), re.IGNORECASE)
        hl = pat.sub(lambda m: f"{_MARK_HTML_OPEN}{m.group(0)}{_MARK_HTML_CLOSE}", escaped_snippet)
        prefix = "..." if start > 0 else ""
        suffix = "..." if end < len(text) else ""
        return f"{prefix}{hl}{suffix}"

    def _run_search_tokens(
        self,
        conn: sqlite3.Connection,
        tokens: List[str],
        category: Optional[str],
        year: Optional[str],
        limit: int,
    ) -> List[Dict[str, Any]]:
        has_trigram_token = any(len(t) >= 3 for t in tokens)
        fts_executed_cleanly = False
        results: List[Dict[str, Any]] = []

        if has_trigram_token:
            match_parts = [f'"{t}"' for t in tokens if len(t) >= 3]
            short_tokens = [t for t in tokens if len(t) < 3]
            safe_query = " AND ".join(match_parts)
            sql = f"""
                SELECT 
                    article_id, issue_date, issue_number, page_num, masthead,
                    category, headline, subtitle, byline, body_text, output_dir,
                    snippet(articles_fts, 9, '{_MARK_OPEN_SENTINEL}', '{_MARK_CLOSE_SENTINEL}', '...', 25) AS raw_snippet,
                    bm25(articles_fts) AS rank
                FROM articles_fts
                WHERE articles_fts MATCH ?
            """
            params: List[Any] = [safe_query]

            # 1~2글자 토큰이 3글자 이상 토큰과 함께 입력된 경우에도 누락 없이 AND 필터링
            for st_tok in short_tokens:
                sql += " AND (headline LIKE ? OR body_text LIKE ? OR byline LIKE ? OR search_text LIKE ?)"
                like_st = f"%{st_tok}%"
                params.extend([like_st, like_st, like_st, like_st])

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
                fts_executed_cleanly = True
                for r in rows:
                    d = dict(r)
                    raw_snip = d.pop("raw_snippet", None)
                    d["highlight_snippet"] = self._format_safe_fts_snippet(
                        raw_snip,
                        d.get("body_text", ""),
                        d.get("headline", ""),
                        tokens,
                    )
                    results.append(d)
            except sqlite3.OperationalError:
                results = []

        if not results and not fts_executed_cleanly:
            like_conditions = []
            fallback_params: List[Any] = []
            for t in tokens:
                like_conditions.append(
                    "(headline LIKE ? OR body_text LIKE ? OR byline LIKE ? OR search_text LIKE ?)"
                )
                like_term = f"%{t}%"
                fallback_params.extend([like_term, like_term, like_term, like_term])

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

    def search(
        self,
        query: str,
        category: Optional[str] = None,
        year: Optional[str] = None,
        limit: int = 40,
    ) -> List[Dict[str, Any]]:
        """
        전문 검색 쿼리를 실행하여 매칭된 기사 목록과 안전한 HTML 본문 스니펫(하이라이트)을 반환합니다.
        3글자 이상: FTS5 trigram MATCH로 초고속 부분일치 및 BM25 랭킹.
        1~2글자·한자 혼용 질의·결과 0건: LIKE 하이브리드 및 한자 독음 확장 폴백 적용.
        """
        query = query.strip()
        if not query:
            return []

        clean_q = re.sub(r"[^\w가-힣\s]", " ", query).strip()
        tokens = [t for t in clean_q.split() if t]
        if not tokens:
            return []

        with self._connection() as conn:
            results = self._run_search_tokens(conn, tokens, category, year, limit)
            if not results and any(_contains_hanja(t) for t in tokens):
                expanded_tokens: List[str] = []
                for t in tokens:
                    if _contains_hanja(t):
                        reading = convert_hanja_word_to_hangul(t)
                        expanded_tokens.append(reading if reading and reading != t else t)
                    else:
                        expanded_tokens.append(t)
                if expanded_tokens != tokens:
                    results = self._run_search_tokens(conn, expanded_tokens, category, year, limit)

        return results

    def get_filter_options(self) -> Dict[str, List[str]]:
        """색인된 실제 기사들로부터 동적 카테고리·발행연도 필터 목록을 조회합니다."""
        categories: List[str] = []
        years: List[str] = []
        with self._connection() as conn:
            cat_rows = conn.execute(
                "SELECT DISTINCT category FROM articles_fts WHERE category IS NOT NULL AND category != '' ORDER BY category ASC"
            ).fetchall()
            categories = [str(r["category"]) for r in cat_rows if r["category"]]

            yr_rows = conn.execute(
                "SELECT DISTINCT substr(issue_date, 1, 4) AS yr FROM articles_fts WHERE issue_date IS NOT NULL AND length(issue_date) >= 4 ORDER BY yr DESC"
            ).fetchall()
            years = [str(r["yr"]) for r in yr_rows if r["yr"] and re.match(r"^\d{4}$", str(r["yr"]))]

        return {"categories": categories, "years": years}

    def get_article_details(
        self,
        article_id: str,
        output_dir: Optional[Union[str, Path]] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        기사 ID와 산출물 디렉토리를 바탕으로 기사의 전문, 첨부 사진, 지면 레이아웃 정보를 정밀 조회합니다.
        """
        article_row = None
        with self._connection() as conn:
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

                    def _match_va_file(dir_p: Path, target_id: str) -> Optional[Path]:
                        if not dir_p.is_dir() or not target_id:
                            return None
                        for fp in sorted(dir_p.iterdir()):
                            if not fp.is_file() or fp.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
                                continue
                            st_name = fp.stem
                            if (
                                st_name == target_id
                                or st_name.startswith(f"{target_id}_")
                                or f"_{target_id}_" in st_name
                                or st_name.endswith(f"_{target_id}")
                            ):
                                return fp
                        return None

                    img_file = _match_va_file(visual_dir, va_id) or _match_va_file(out_path, va_id)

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
        """output_dataset 디렉토리의 모든 page_meta.json을 읽어 전체 색인을 재구축하고 삭제된 지면의 고아 인덱스를 정리합니다."""
        dataset_dir = Path(dataset_dir)
        meta_files = list(dataset_dir.glob("*/page_meta.json"))
        active_dirs = {str(mf.parent.resolve()) for mf in meta_files}

        # 삭제되거나 이동된 지면의 고아 FTS5 레코드 정리
        with self._connection() as conn:
            existing_rows = conn.execute("SELECT DISTINCT output_dir FROM articles_fts").fetchall()
            for row in existing_rows:
                od = row["output_dir"]
                if od and od not in active_dirs:
                    conn.execute("DELETE FROM articles_fts WHERE output_dir = ?", (od,))
            conn.commit()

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
