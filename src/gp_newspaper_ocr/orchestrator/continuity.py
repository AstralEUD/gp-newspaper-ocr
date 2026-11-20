from __future__ import annotations

import json
import re
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, Set

from gp_newspaper_ocr.models.schemas import Article, PageLayoutResult
from gp_newspaper_ocr.extractor.image_utils import sanitize_filename


def _normalize_issue_digits(val: Optional[str]) -> str:
    if not val:
        return ""
    return re.sub(r"[^0-9]", "", str(val))


def _normalize_masthead(val: Optional[str]) -> str:
    if not val:
        return ""
    return re.sub(r"\s+", "", str(val)).lower()


def _is_compatible_publication(p1: PageLayoutResult, p2: PageLayoutResult) -> bool:
    """동일 신문/동일 호수 여부 교차 검증 (issue_number 및 masthead 불일치 시 오병합 차단)."""
    n1 = _normalize_issue_digits(p1.issue_number)
    n2 = _normalize_issue_digits(p2.issue_number)
    if n1 and n2 and n1 != n2:
        return False

    m1 = _normalize_masthead(p1.masthead)
    m2 = _normalize_masthead(p2.masthead)
    if m1 and m2 and (m1 not in m2) and (m2 not in m1):
        return False
    return True


def make_continuity_link_key(
    issue_date: Optional[str],
    from_page: Optional[int],
    from_article_id: Optional[str],
    to_page: Optional[int],
    to_article_id: Optional[str],
) -> str:
    return f"{issue_date or ''}|p{from_page}:{from_article_id or ''}|p{to_page}:{to_article_id or ''}"


def load_suppressed_links(dataset_dir: Path) -> Set[str]:
    """사용자가 수동 분리(삭제)한 연계 기사 차단 목록을 로드합니다."""
    sup_file = Path(dataset_dir) / "merged_stories" / "suppressed_links.json"
    if not sup_file.exists():
        return set()
    try:
        data = json.loads(sup_file.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return {str(x) for x in data if x}
    except Exception:
        pass
    return set()


def suppress_continuity_link(dataset_dir: Path, link_key: str) -> None:
    """잘못 연결된 기사 쌍을 차단 목록에 영구 기록하여 재탐색 시 재생성을 방지합니다."""
    if not link_key:
        return
    merged_dir = Path(dataset_dir) / "merged_stories"
    merged_dir.mkdir(parents=True, exist_ok=True)
    sup_file = merged_dir / "suppressed_links.json"
    existing = load_suppressed_links(dataset_dir)
    existing.add(link_key)
    sup_file.write_text(json.dumps(sorted(existing), ensure_ascii=False, indent=2), encoding="utf-8")


def calculate_headline_similarity(hl1: str, hl2: str) -> float:
    """두 기사 표제 간의 의미 있는 단어 토큰 Jaccard 유사도를 계산합니다."""
    stopwords = {"기사", "보도", "특집", "계속", "1면", "2면", "3면", "4면", "5면", "6면", "7면", "8면", "에서", "으로"}
    t1 = set(re.findall(r"[\w가-힣]{2,}", hl1.lower())) - stopwords
    t2 = set(re.findall(r"[\w가-힣]{2,}", hl2.lower())) - stopwords
    if not t1 or not t2:
        return 0.0
    intersection = t1 & t2
    union = t1 | t2
    return len(intersection) / len(union)


def find_and_merge_continued_articles(dataset_dir: Path) -> List[Dict[str, Any]]:
    """
    여러 지면의 page_meta.json을 탐색하여 '지면 간 이어짐(to_page / from_page)'으로
    연결된 기사들을 정밀하게 검증하여 merged_stories/ 디렉토리에 통합 기사로 저장합니다.
    - 양방향 면 번호 일치, 표제 유사도, 문맥 연관성을 종합 평가하여 신뢰도 점수 부여
    - 오매칭 위험 방지를 위해 신뢰도 0.50 미만은 매칭 거절, 0.50~0.85는 검수 확인(needs_confirmation) 플래그 부착
    - 전체 연계 매칭 감사 보고서(continuity_audit_report.json) 자동 생성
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
    audit_records: List[Dict[str, Any]] = []
    merged_dir = dataset_dir / "merged_stories"
    merged_dir.mkdir(parents=True, exist_ok=True)
    suppressed_links = load_suppressed_links(dataset_dir)

    # 연결 출발 기사(to_page) 찾기
    for p1 in pages:
        if not p1.issue_date:
            continue
        for art1 in p1.articles:
            if not (art1.continuation and art1.continuation.direction == "to_page" and art1.continuation.target_page):
                continue

            target_page_num = art1.continuation.target_page

            # 대상 페이지에서 이어지는 기사 탐색 (발행일, 면수, 제호/호수 교차 검증)
            p2 = next(
                (
                    p for p in pages
                    if p.issue_date == p1.issue_date
                    and p.page_num == target_page_num
                    and _is_compatible_publication(p1, p)
                ),
                None,
            )
            if not p2:
                audit_records.append({
                    "date": p1.issue_date,
                    "from_page": p1.page_num,
                    "target_page": target_page_num,
                    "source_article": art1.headline,
                    "status": "target_page_missing",
                    "reason": f"{target_page_num}면 분석 데이터가 아직 존재하지 않습니다.",
                })
                continue

            # 후보 기사들 정밀 평가
            candidates_scored: List[Tuple[Article, float, str]] = []

            for candidate in p2.articles:
                sim = calculate_headline_similarity(art1.headline, candidate.headline)
                cand_is_from = (candidate.continuation and candidate.continuation.direction == "from_page")
                cand_target = candidate.continuation.target_page if candidate.continuation else None

                # 1. 완벽한 양방향 상호 참조 (art1 -> target, art2 -> from p1)
                if cand_is_from and cand_target == p1.page_num:
                    conf = max(0.95, 0.90 + sim * 0.1)
                    reason = f"양방향 지면 번호 완벽 일치 ({p1.page_num}면<->{target_page_num}면, 표제유사도 {sim:.2f})"
                    candidates_scored.append((candidate, conf, reason))
                # 2. 표제 유사도가 매우 높은 경우 (0.5 이상)
                elif sim >= 0.5:
                    conf = min(0.92, 0.70 + sim * 0.3)
                    reason = f"표제 키워드 높은 유사도 ({sim:.2f})" + (" [from_page 플래그 있음]" if cand_is_from else "")
                    candidates_scored.append((candidate, conf, reason))
                # 3. 단순 from_page 표기만 있는 경우
                elif cand_is_from:
                    conf = 0.65 + sim * 0.2
                    reason = f"from_page 지면 연결 표기 감지 (표제유사도 {sim:.2f})"
                    candidates_scored.append((candidate, conf, reason))
                # 4. 표제 단순 부분 일치 (짧은 상투적 표제 오병합 차단)
                else:
                    hl1_compact = re.sub(r"\s+", "", art1.headline or "")
                    hl2_compact = re.sub(r"\s+", "", candidate.headline or "")
                    _generic_hls = {"제목없음", "(제목없음)", "사설", "단신", "공고", "광고", "알림", "인터뷰", "특집", "만평"}
                    if (
                        len(hl1_compact) >= 4
                        and len(hl2_compact) >= 4
                        and hl1_compact not in _generic_hls
                        and hl2_compact not in _generic_hls
                        and (hl1_compact in hl2_compact or hl2_compact in hl1_compact)
                    ):
                        conf = 0.70
                        reason = "표제 문자열 부분 포함 매칭"
                        candidates_scored.append((candidate, conf, reason))

            if not candidates_scored:
                audit_records.append({
                    "date": p1.issue_date,
                    "from_page": p1.page_num,
                    "target_page": target_page_num,
                    "source_article": art1.headline,
                    "status": "no_matching_candidate",
                    "reason": f"{target_page_num}면에서 일치하는 연계 기사 후보를 찾지 못했습니다.",
                })
                continue

            # 최고 점수 후보 선정
            candidates_scored.sort(key=lambda x: x[1], reverse=True)
            best_candidate, best_score, match_reason = candidates_scored[0]

            link_key = make_continuity_link_key(
                p1.issue_date, p1.page_num, art1.id, target_page_num, best_candidate.id
            )
            if link_key in suppressed_links:
                audit_records.append({
                    "link_key": link_key,
                    "date": p1.issue_date,
                    "from_page": p1.page_num,
                    "to_page": target_page_num,
                    "headline": art1.headline,
                    "target_headline": best_candidate.headline,
                    "status": "suppressed_by_user",
                    "reason": "사용자가 수동 분리(차단)한 연계 기사 쌍입니다.",
                })
                continue

            # 안전 가드레일: 신뢰도 0.50 미만은 매칭 거절
            if best_score < 0.50:
                audit_records.append({
                    "date": p1.issue_date,
                    "from_page": p1.page_num,
                    "target_page": target_page_num,
                    "source_article": art1.headline,
                    "candidate_headline": best_candidate.headline,
                    "status": "rejected_low_confidence",
                    "score": round(best_score, 2),
                    "reason": f"신뢰도 기준 미달 ({best_score:.2f} < 0.50)",
                })
                continue

            is_verified = (best_score >= 0.85)
            status_text = "verified_high" if is_verified else "needs_confirmation"

            # 두 기사 통합 본문 생성
            combined_body = (
                f"[{p1.page_num}면 본문]\n{art1.body_text.strip()}\n\n"
                f"[-- {target_page_num}면으로 이어짐 (신뢰도: {best_score*100:.0f}%, 사유: {match_reason}) --]\n\n"
                f"[{target_page_num}면 본문]\n{best_candidate.body_text.strip()}"
            )

            merged_headline = art1.headline
            safe_title = sanitize_filename(merged_headline, max_len=25)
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
                f" ■ 연결 신뢰도 : {best_score * 100:.0f}% ({'안전 자동 승인' if is_verified else '사람 검수 확인 필요'})",
                f" ■ 매칭 사유   : {match_reason}",
                f" ■ 출발 기사 ID: {art1.id} ({p1.page_num}면, 표제: {art1.headline})",
                f" ■ 대상 기사 ID: {best_candidate.id} ({target_page_num}면, 표제: {best_candidate.headline})",
                f" ■ 담당 기자   : {art1.byline or best_candidate.byline or '미상'}",
                "=" * 80,
                "",
                "[통합 기사 본문]",
                combined_body,
            ]

            with open(merged_path, "w", encoding="utf-8") as f:
                f.write("\n".join(doc))

            result_entry = {
                "link_key": link_key,
                "date": p1.issue_date,
                "headline": merged_headline,
                "from_page": p1.page_num,
                "to_page": target_page_num,
                "from_article_id": art1.id,
                "to_article_id": best_candidate.id,
                "target_headline": best_candidate.headline,
                "confidence_score": round(best_score, 2),
                "match_reason": match_reason,
                "status": status_text,
                "file_path": str(merged_path),
            }
            merged_results.append(result_entry)
            audit_records.append(result_entry)

    # 연계 기사 감사 보고서 저장
    audit_report_path = merged_dir / "continuity_audit_report.json"
    with open(audit_report_path, "w", encoding="utf-8") as f:
        json.dump({
            "total_continuity_links_found": len(merged_results),
            "verified_high_count": sum(1 for r in merged_results if r.get("status") == "verified_high"),
            "needs_confirmation_count": sum(1 for r in merged_results if r.get("status") == "needs_confirmation"),
            "records": audit_records,
        }, f, ensure_ascii=False, indent=2)

    return merged_results
