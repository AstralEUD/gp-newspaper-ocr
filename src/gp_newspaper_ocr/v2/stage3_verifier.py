from __future__ import annotations

import asyncio
import difflib
import json
import logging
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from PIL import Image

from gp_newspaper_ocr.engine.verifier import (
    AITextVerifier,
    ArticleVerificationReport,
    LOCAL_PATCH_SYSTEM_PROMPT,
    OCRCorrectionItem,
    PageVerificationSummary,
    PatchPageSummary,
)
from gp_newspaper_ocr.extractor.hanja_utils import annotate_page_hanja, normalize_page_ocr_text
from gp_newspaper_ocr.models.schemas import Article, ImageAsset, PageLayoutResult
from gp_newspaper_ocr.v2.client_pool import DualVLLMLoadBalancer
from gp_newspaper_ocr.v2.config_v2 import EXAONE_VERIFIER_BF16
from gp_newspaper_ocr.v2.stage2_ocr import (
    _clean_model_json_text,
    _load_rgb_image,
    _load_rgb_images,
    _sum_usage,
    load_normalized_crops_manifest,
    resolve_crop_image_path,
)

logger = logging.getLogger(__name__)

MAX_VERIFIER_CROP_TILES = 4
_HANJA_CHAR_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_HANJA_READING_RE = re.compile(
    r"([\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+)\s*[\(\（]\s*[가-힣\s]+\s*[\)\）]"
)
_UNREADABLE_MARKER_RE = re.compile(r"(\[판독불가\]|[□■\ufffd])")
_CAPTION_MARKER_CHARS = ("◀", "▶", "▲", "▼", "●", "○", "◆", "◇", "※", "★", "☆")

STAGE3_VISUAL_VERIFIER_SYSTEM_PROMPT = (
    f"{LOCAL_PATCH_SYSTEM_PROMPT}\n\n"
    "[Stage 3 멀티모달 이미지 대조 검수 추가 원칙]\n"
    "1. 입력으로 제공된 기사 고해상도 크롭 이미지와 Stage 2-B 전사 초안을 픽셀 단위로 대조하십시오.\n"
    "2. 옛 맞춤법·옛 표기(`-읍니다`, `-십시요`, `하야`, `되여`, `잔듸`, `촛점`, `비로서`, `거치른`, `굴르는`, `히미한` 등), "
    "아라비아 숫자·연도, 고유명사, 한자(正字體)는 절대 현대화하거나 한글로 바꾸지 마십시오. (한자 독음 괄호 병기도 불필요)\n"
    "3. 오직 이미지에서 명백히 확인되는 (a) 기계적 활자 오독(예: `유관계관`→`유관기관`, `대합`→`대학`), "
    "(b) 1음절 탈자(예: `연·검토`→`연구·검토`), "
    "(c) 크롭 이미지 픽셀상 실제로 선명히 읽히는 `[판독불가]`·`□` 구간 복원만 `corrections` 스니펫 패치로 보고하십시오.\n"
    "4. 이미지에서도 훼손되어 도저히 보이지 않는 `[판독불가]`·`□`는 임의로 추측해 채우거나 삭제하지 말고 `needs_reinspection: true`로 남기십시오.\n"
    "5. 본문 전체 재출력은 금지하며, 반드시 `PatchPageSummary` JSON 스키마로만 응답하십시오."
)


def resolve_stage3_model_id(model_id: str, commercial_mode: bool) -> str:
    """Swap official LGAI EXAONE models to HyperCLOVAX-SEED-Think-32B when commercial_mode=True.

    Only official `lgai-exaone/` repositories or basenames starting with `exaone-` are treated
    as EXAONE. Custom derivatives such as `myorg/my-exaone-finetune` are left untouched.
    """
    if not commercial_mode:
        return model_id
    normalized = (model_id or "").strip().lower()
    if not normalized:
        return model_id
    basename = normalized.rsplit("/", 1)[-1]
    is_official_exaone = normalized.startswith("lgai-exaone/") or basename.startswith("exaone-")
    if is_official_exaone:
        return "naver-hyperclovax/HyperCLOVAX-SEED-Think-32B"
    return model_id


def _normalize_markers_for_len(text: str) -> str:
    """Normalize multi-char `[판독불가]` placeholders to single char for length ratios."""
    return _UNREADABLE_MARKER_RE.sub("□", (text or "").strip())


def _effective_char_length(text: str) -> int:
    return len(_normalize_markers_for_len(text))


def _strip_unreadable_markers(text: str) -> str:
    return _UNREADABLE_MARKER_RE.sub("", text or "")


def _count_markers(text: str) -> int:
    return len(_UNREADABLE_MARKER_RE.findall(text or ""))


def _is_disallowed_stage3_patch(
    orig: str,
    corr: str,
    reason: str = "",
    *,
    has_visual_crops: bool = True,
) -> bool:
    """
    Stage 3 visual-verification orthography, digit, length, and overlap guardrails.
    Allows resolving `[판독불가]` / `□` slots when crop images are visible, while strictly
    blocking archaic orthography modernization, numeral alteration, >25% shrinkage, and
    unrelated rewrites.
    """
    o = (orig or "").strip()
    c = (corr or "").strip()
    if not o or o == c:
        return False
    if not c:
        return True

    # Digit / Arabic numeral guardrail (always preserve numbers/years)
    if re.findall(r"\d+", o) != re.findall(r"\d+", c):
        # 호출부에서 hard_block으로 사전 처리되므로 여기서는 중복 플래그를 피하려고 False를 반환합니다.
        # (False = "이 가드레일 자체는 patch를 disallow하지 않음"이며, hard_block 판정이 우선합니다.)
        return False

    if "\n" in o:
        return True

    o_markers = _count_markers(o)
    c_markers = _count_markers(c)
    if o_markers > c_markers:
        if not has_visual_crops:
            return True
        # Silent deletion of `[판독불가]` without reading new characters is disallowed
        if AITextVerifier._strip_punct_ws(_strip_unreadable_markers(o)) == AITextVerifier._strip_punct_ws(
            _strip_unreadable_markers(c)
        ):
            return True

    # Length guardrail: never shrink > 25% on normalized placeholder length
    o_eff = _normalize_markers_for_len(o)
    c_eff = _normalize_markers_for_len(c)
    if len(o_eff) >= 3 and len(c_eff) < len(o_eff) * 0.75:
        return True

    # Protect existing Hanja outside marker slots
    o_hanja = _HANJA_CHAR_RE.findall(o)
    c_hanja = _HANJA_CHAR_RE.findall(c)
    if o_markers == 0:
        if o_hanja and len(o_hanja) > len(c_hanja):
            o_hangul = len(re.findall(r"[가-힣]", o))
            c_hangul = len(re.findall(r"[가-힣]", c))
            if not (set(o_hanja) == set(c_hanja) and c_hangul <= o_hangul):
                return True
        if len(c_hanja) > len(o_hanja):
            return True
        if len(o_hanja) >= 2 and len(c_hanja) >= 2:
            diff_o = set(o_hanja) - set(c_hanja)
            diff_c = set(c_hanja) - set(o_hanja)
            if len(diff_o) >= 2 and len(diff_c) >= 2 and len(diff_o) == len(diff_c):
                return True
    else:
        # When resolving `[판독불가]` with crops, existing Hanja must not be lost
        if o_hanja and any(c_hanja.count(h) < o_hanja.count(h) for h in set(o_hanja)):
            return True

    # Protect existing Hanja(한글) reading annotations from being stripped
    o_annotated_hanja = _HANJA_READING_RE.findall(o)
    if o_annotated_hanja:
        c_annotated_hanja = set(_HANJA_READING_RE.findall(c))
        for hj in o_annotated_hanja:
            if hj in c and hj not in c_annotated_hanja:
                return True

    # Latin token preservation
    o_latin = re.findall(r"[A-Za-z]{2,}", o)
    if o_latin and len(re.findall(r"[A-Za-z]{2,}", c)) < len(o_latin):
        return True

    # Disallow whitespace/punctuation-only edits
    o_comp = AITextVerifier._strip_punct_ws(o)
    c_comp = AITextVerifier._strip_punct_ws(c)
    if re.sub(r"\s+", "", o) == re.sub(r"\s+", "", c) or o_comp == c_comp:
        return True

    # Reason keyword guard
    r_low = (reason or "").lower()
    if any(kw in r_low for kw in AITextVerifier._HARD_BLOCK_REASON_KWS):
        return True
    if any(kw in r_low for kw in AITextVerifier._SOFT_STYLE_REASON_KWS):
        if "오독" not in r_low and "탈자" not in r_low and "중복" not in r_low and "판독" not in r_low:
            return True

    # Archaic orthography and stylistic changes
    for old_tok, new_tok in AITextVerifier._ARCHAIC_PAIRS:
        if old_tok in o and new_tok in c and old_tok not in c:
            return True
    if AITextVerifier._REDUPLICATED_ADVERB_REGEX.search(o) and not AITextVerifier._REDUPLICATED_ADVERB_REGEX.search(c):
        return True
    if re.search(r"([가-힣]{1,3}),\s*\1,", o) and not re.search(r"([가-힣]{1,3}),\s*\1,", c):
        return True
    if ("학장" in o and "총" in c and "총" not in o) or ("박대" in o and "박정희" in c):
        return True
    if "的으로" in o and ("的로" in c or c.endswith("的")):
        return True
    if ("면서" in o and "며" in c and "면서" not in c) or ("인지" in o and "임을" in c):
        return True

    # Prevent deletion of non-duplicate Hangul syllables (unless filling a marker)
    if o_markers == 0 and AITextVerifier._is_pure_subsequence_deletion(o_comp, c_comp):
        if not AITextVerifier._has_repeated_unit(o) and not AITextVerifier._DOUBLE_JOSA_REGEX.search(o):
            return True

    # Overlap / similarity guardrail between orig and corr
    o_sim_str = AITextVerifier._strip_punct_ws(_strip_unreadable_markers(o))
    c_sim_str = AITextVerifier._strip_punct_ws(_strip_unreadable_markers(c))
    if len(o_sim_str) >= 6:
        ratio = difflib.SequenceMatcher(None, o_sim_str, c_sim_str).ratio()
        min_ratio = 0.55 if o_markers == 0 else 0.45
        if ratio < min_ratio:
            return True
    if o_markers == 0 and len(c_comp) - len(o_comp) >= 4 and len(o_comp) >= 5:
        return True

    return False


def _locate_unique_span(
    text: str,
    orig: str,
    occupied_spans: List[Tuple[int, int]],
) -> Optional[Tuple[int, int]]:
    """
    Find a non-overlapping `(start, end)` match for `orig` in `text`.
    Rejects matches that collide with already-applied patch spans.
    """
    if not text or not orig:
        return None

    def _overlaps(s: int, e: int) -> bool:
        return any(not (e <= os or s >= oe) for os, oe in occupied_spans)

    occ = text.count(orig)
    if occ == 1 or (occ > 1 and (len(orig) >= 8 or _count_markers(orig) > 0)):
        start_search = 0
        while True:
            idx = text.find(orig, start_search)
            if idx == -1:
                break
            end = idx + len(orig)
            if not _overlaps(idx, end):
                return (idx, end)
            start_search = idx + 1

    compact_orig = re.sub(r"\s+", "", orig)
    if len(compact_orig) >= 4:
        parts = orig.split()
        if parts:
            ws_pat = r"\s+".join(re.escape(part) for part in parts)
            matches = list(re.finditer(ws_pat, text))
            if len(matches) == 1:
                m = matches[0]
                if not _overlaps(m.start(), m.end()):
                    return (m.start(), m.end())
    return None


def _apply_non_overlapping_patches(
    text: str,
    patches: List[Tuple[int, int, str]],
) -> str:
    """Apply sorted non-overlapping `(start, end, replacement)` splices cleanly."""
    if not patches:
        return text
    out = text
    for start, end, repl in sorted(patches, key=lambda x: x[0], reverse=True):
        out = out[:start] + repl + out[end:]
    return out


def _apply_stage3_patch_dict(
    article: Article,
    report_dict: Dict[str, Any],
    *,
    has_visual_crops: bool,
) -> ArticleVerificationReport:
    """Safely apply a PatchArticleReport dict onto an Article with full guardrails."""
    headline = article.headline
    headline_corr_raw = report_dict.get("headline_correction") or report_dict.get("verified_headline")
    headline_corr = str(headline_corr_raw).strip() if str(headline_corr_raw or "").strip() else ""
    headline_hard_block = False
    if headline_corr and headline_corr != (article.headline or "").strip():
        if re.findall(r"\d+", article.headline or "") != re.findall(r"\d+", headline_corr):
            headline_hard_block = True
        elif _effective_char_length(article.headline or "") >= 4 and _effective_char_length(headline_corr) < _effective_char_length(article.headline or "") * 0.75:
            headline_hard_block = True
        elif _is_disallowed_stage3_patch(
            article.headline or "", headline_corr, "표제 교정", has_visual_crops=has_visual_crops
        ):
            logger.info("[Stage3/Guard] Blocked disallowed headline edit: %r -> %r", article.headline, headline_corr)
        else:
            headline = headline_corr

    subtitle = article.subtitle
    sub_corr_raw = report_dict.get("subtitle_correction") or report_dict.get("verified_subtitle")
    sub_corr = str(sub_corr_raw).strip() if str(sub_corr_raw or "").strip() else ""
    sub_hard_block = False
    if sub_corr and sub_corr != (article.subtitle or "").strip():
        if re.findall(r"\d+", article.subtitle or "") != re.findall(r"\d+", sub_corr):
            sub_hard_block = True
        elif article.subtitle and _effective_char_length(article.subtitle) >= 4 and _effective_char_length(sub_corr) < _effective_char_length(article.subtitle) * 0.75:
            sub_hard_block = True
        elif _is_disallowed_stage3_patch(
            article.subtitle or "", sub_corr, "부제 교정", has_visual_crops=has_visual_crops
        ):
            logger.info("[Stage3/Guard] Blocked disallowed subtitle edit: %r -> %r", article.subtitle, sub_corr)
        else:
            subtitle = sub_corr

    raw_corrs = report_dict.get("corrections") or []
    body = article.body_text or ""

    body_occupied: List[Tuple[int, int]] = []
    body_splices: List[Tuple[int, int, str]] = []
    hl_occupied: List[Tuple[int, int]] = []
    hl_splices: List[Tuple[int, int, str]] = []
    sub_occupied: List[Tuple[int, int]] = []
    sub_splices: List[Tuple[int, int, str]] = []

    applied_items: List[OCRCorrectionItem] = []
    hard_reasons: List[str] = []

    if headline_hard_block:
        hard_reasons.append("표제 숫자 변조 또는 과도 축약 차단")
    if sub_hard_block:
        hard_reasons.append("부제 숫자 변조 또는 과도 축약 차단")

    for item in raw_corrs if isinstance(raw_corrs, list) else []:
        if not isinstance(item, dict):
            continue
        conf_val = item.get("confidence")
        if conf_val is not None:
            try:
                if float(conf_val) < 0.85:
                    continue
            except (TypeError, ValueError):
                pass

        orig = str(item.get("original_snippet") or item.get("original") or "")
        corr = str(item.get("corrected_snippet") or item.get("corrected") or "")
        reason = str(item.get("reason") or "OCR 오독 교정")
        severity = str(item.get("severity") or "ocr_glyph_error")
        if not orig or orig == corr:
            continue

        # Digit alteration guardrail
        if re.findall(r"\d+", orig) != re.findall(r"\d+", corr):
            hard_reasons.append(f"숫자/연도 변경 감지: '{orig}' -> '{corr}'")
            applied_items.append(
                OCRCorrectionItem(
                    original_snippet=orig,
                    corrected_snippet=corr,
                    reason=reason,
                    severity="sensitive_number_change",
                )
            )
            continue

        if _is_disallowed_stage3_patch(orig, corr, reason, has_visual_crops=has_visual_crops):
            logger.info("[Stage3/Guard] Blocked disallowed patch: %r -> %r (%s)", orig, corr, reason)
            continue

        span_b = _locate_unique_span(body, orig, body_occupied)
        if span_b is not None:
            body_occupied.append(span_b)
            body_splices.append((span_b[0], span_b[1], corr))
            applied_items.append(
                OCRCorrectionItem(
                    original_snippet=orig,
                    corrected_snippet=corr,
                    reason=reason,
                    severity=severity,
                )
            )
            continue

        span_h = _locate_unique_span(headline, orig, hl_occupied)
        if span_h is not None:
            hl_occupied.append(span_h)
            hl_splices.append((span_h[0], span_h[1], corr))
            applied_items.append(
                OCRCorrectionItem(
                    original_snippet=orig,
                    corrected_snippet=corr,
                    reason=reason,
                    severity=severity,
                )
            )
            continue

        if subtitle:
            span_s = _locate_unique_span(subtitle, orig, sub_occupied)
            if span_s is not None:
                sub_occupied.append(span_s)
                sub_splices.append((span_s[0], span_s[1], corr))
                applied_items.append(
                    OCRCorrectionItem(
                        original_snippet=orig,
                        corrected_snippet=corr,
                        reason=reason,
                        severity=severity,
                    )
                )

    new_body = _apply_non_overlapping_patches(body, body_splices)
    new_hl = _apply_non_overlapping_patches(headline, hl_splices)
    new_sub = _apply_non_overlapping_patches(subtitle, sub_splices) if subtitle else subtitle

    # Article-level digit preservation guardrail
    if (
        re.findall(r"\d+", article.headline or "") != re.findall(r"\d+", new_hl or "")
        or re.findall(r"\d+", article.subtitle or "") != re.findall(r"\d+", new_sub or "")
        or re.findall(r"\d+", article.body_text or "") != re.findall(r"\d+", new_body or "")
    ):
        hard_reasons.append("숫자/연도 변경 감지 (전체 대조)")

    # Article-level length guardrail: no shrinking > 25%, no excessive hallucinated expansion
    orig_eff_len = _effective_char_length(article.body_text or "")
    new_eff_len = _effective_char_length(new_body or "")
    if orig_eff_len >= 12 and new_eff_len < orig_eff_len * 0.75:
        hard_reasons.append(f"본문 길이 25% 초과 감소 감지({orig_eff_len}자 -> {new_eff_len}자)")
    if orig_eff_len >= 80 and new_eff_len > orig_eff_len * 1.45:
        hard_reasons.append(f"본문 과도 확장 감지({orig_eff_len}자 -> {new_eff_len}자)")

    hard_block = bool(hard_reasons)
    if hard_block:
        new_hl = article.headline
        new_sub = article.subtitle
        new_body = article.body_text

    soft_reasons: List[str] = []
    combined_ver = f"{new_hl or ''}\n{new_body or ''}"
    if "[판독불가]" in combined_ver or "□" in combined_ver:
        soft_reasons.append("판독불가 문자 잔존(원본 이미지 재확인 필요)")

    try:
        conf_score = max(0.0, min(1.0, float(report_dict.get("confidence_score", 1.0))))
    except (TypeError, ValueError):
        conf_score = 1.0

    needs_reinsp = bool(report_dict.get("needs_reinspection", False)) or bool(hard_reasons) or bool(soft_reasons)
    existing_reason = str(report_dict.get("reinspection_reason") or "").strip()
    all_reasons = ([existing_reason] if existing_reason else []) + hard_reasons + soft_reasons
    merged_reason = ", ".join(r for r in all_reasons if r) or None

    changed = (
        new_hl != article.headline
        or new_sub != article.subtitle
        or new_body != article.body_text
    )

    return ArticleVerificationReport(
        article_id=article.id,
        original_headline=article.headline,
        verified_headline=new_hl,
        original_subtitle=article.subtitle,
        verified_subtitle=new_sub,
        original_body_text=article.body_text or "",
        verified_body_text=new_body,
        has_corrections=(changed or len(applied_items) > 0) and not hard_block,
        corrections_count=len(applied_items) if not hard_block else 0,
        corrections=applied_items,
        confidence_score=conf_score,
        needs_reinspection=needs_reinsp,
        hard_block=hard_block,
        reinspection_reason=merged_reason,
        review_notes="",
    )


def _extract_article_report_dict(
    raw_text: str,
    article_id: str,
) -> Dict[str, Any]:
    """Parse either a PatchPageSummary or a PatchArticleReport JSON string."""
    cleaned = _clean_model_json_text(raw_text or "{}")
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        return {"article_id": article_id, "corrections": []}

    reports: Optional[List[Any]] = None
    for key in ("articles_reports", "articles", "reports"):
        val = parsed.get(key)
        if isinstance(val, list):
            reports = val
            break
    if reports is not None:
        for r in reports:
            if isinstance(r, dict) and str(r.get("article_id") or "").strip() == article_id:
                return r
        if len(reports) == 1 and isinstance(reports[0], dict):
            return reports[0]
        return {"article_id": article_id, "corrections": []}

    return parsed


def _build_stage3_article_user_prompt(article: Article, page_context: str, page_id: str = "") -> str:
    payload = {
        "article_id": article.id,
        "headline": article.headline,
        "subtitle": article.subtitle or "",
        "category": article.category or "일반",
        "text_direction": article.text_direction,
        "body_text": article.body_text,
    }
    pid_line = f"page_id: {page_id}\n" if page_id else ""
    combined_txt = f"{article.headline or ''}\n{article.subtitle or ''}\n{article.body_text or ''}"
    has_hanja_reading = bool(_HANJA_READING_RE.search(combined_txt))
    hanja_keep_note = (
        "\n※ 주의: 본문에 이미 병기된 '漢字(한글)' 형태의 독음 괄호는 절대 삭제하거나 변경하지 마십시오."
        if has_hanja_reading
        else ""
    )
    return (
        f"[검증 대상 지면] {page_context}\n"
        f"{pid_line}"
        f"[대상 기사 2-B 전사본]\n{json.dumps(payload, ensure_ascii=False, indent=2)}\n\n"
        "첨부된 기사 고해상도 크롭 이미지와 위 전사본을 대조하여:\n"
        "1) 기계적 OCR 활자 오독(예: 유관계관->유관기관), 1음절 탈자(예: 연·검토->연구·검토),\n"
        "2) 이미지 픽셀상 실제로 선명히 읽히는 `[판독불가]`·`□` 슬롯만\n"
        "`PatchPageSummary` 형식의 스니펫 패치(`original_snippet`, `corrected_snippet`)로 반환하십시오.\n"
        "절대 옛 맞춤법(`-읍니다`, `-십시요`, `하야`, `잔듸`), 숫자·연도, 한자(漢字)를 현대화하거나 수정하지 마십시오."
        f"{hanja_keep_note}"
    )


def _apply_safe_caption_patches(
    visual_assets: List[ImageAsset],
    caption_entries: Dict[str, Dict[str, Any]],
) -> List[ImageAsset]:
    """Apply caption snippet patches safely preserving digits, markers, and archaic orthography."""
    if not visual_assets or not caption_entries:
        return visual_assets

    out: List[ImageAsset] = []
    for va in visual_assets:
        entry = caption_entries.get(va.id)
        if not entry or not (va.caption or "").strip():
            out.append(va)
            continue

        orig_cap = (va.caption or "").strip()
        occupied: List[Tuple[int, int]] = []
        splices: List[Tuple[int, int, str]] = []

        for item in entry.get("corrections") or []:
            if not isinstance(item, dict):
                continue
            conf_val = item.get("confidence")
            if conf_val is not None:
                try:
                    if float(conf_val) < 0.85:
                        continue
                except (TypeError, ValueError):
                    pass
            orig = str(item.get("original_snippet") or "").strip()
            corr = str(item.get("corrected_snippet") or "").strip()
            reason = str(item.get("reason") or "")
            if not orig or orig == corr:
                continue
            if re.findall(r"\d+", orig) != re.findall(r"\d+", corr):
                continue
            if any(orig.count(sym) != corr.count(sym) for sym in _CAPTION_MARKER_CHARS):
                continue
            if _is_disallowed_stage3_patch(orig, corr, reason, has_visual_crops=True):
                continue
            span = _locate_unique_span(orig_cap, orig, occupied)
            if span is not None:
                occupied.append(span)
                splices.append((span[0], span[1], corr))

        candidate = _apply_non_overlapping_patches(orig_cap, splices)
        if (
            not splices
            and entry.get("corrected_caption")
        ):
            full_cand = str(entry["corrected_caption"]).strip()
            if (
                full_cand
                and full_cand != orig_cap
                and re.findall(r"\d+", orig_cap) == re.findall(r"\d+", full_cand)
                and all(orig_cap.count(sym) == full_cand.count(sym) for sym in _CAPTION_MARKER_CHARS)
                and _effective_char_length(full_cand) >= max(2, int(_effective_char_length(orig_cap) * 0.75))
                and not _is_disallowed_stage3_patch(orig_cap, full_cand, "캡션 교정", has_visual_crops=True)
            ):
                candidate = full_cand

        if (
            candidate.strip()
            and candidate.strip() != orig_cap
            and re.findall(r"\d+", orig_cap) == re.findall(r"\d+", candidate)
        ):
            out.append(va.model_copy(update={"caption": candidate.strip()}))
        else:
            out.append(va)
    return out


async def run_stage3_visual_verification_for_page(
    staging_dir: Path,
    page_result: PageLayoutResult,
    client_pool: DualVLLMLoadBalancer,
    model_id: str = EXAONE_VERIFIER_BF16,
    commercial_mode: bool = False,
    max_concurrency: int = 4,
    max_tokens: int = 3072,
    log_callback: Optional[Callable[[str], None]] = None,
) -> Tuple[PageLayoutResult, PageVerificationSummary]:
    """
    Stage 3: Visually verify Stage 2-B transcribed articles against high-res crop images
    using EXAONE-4.5-33B (or HyperCLOVAX-SEED-Think-32B when `commercial_mode=True`).
    Applies snippet patches safely with strict orthography/digit/length/overlap guardrails,
    then executes `normalize_page_ocr_text` and `annotate_page_hanja`.
    """
    staging_dir = Path(staging_dir)
    eff_model = resolve_stage3_model_id(model_id, commercial_mode=commercial_mode)
    art_crops, _, cap_crops = load_normalized_crops_manifest(staging_dir)

    page_id = f"{page_result.issue_date}_p{page_result.page_num}"
    page_context = AITextVerifier._build_page_context(page_result)
    sem = asyncio.Semaphore(max(1, int(max_concurrency)))
    eff_max_tokens = max(512, int(max_tokens))

    async def _verify_single_article(art: Article) -> ArticleVerificationReport:
        entries = art_crops.get(art.id, [])
        all_crop_paths = [
            p
            for e in entries
            for p in (resolve_crop_image_path(str(e.get("path", "")), staging_dir),)
            if p is not None
        ]
        crop_paths = all_crop_paths[:MAX_VERIFIER_CROP_TILES]

        if not (art.body_text or "").strip() and not (art.headline or "").strip():
            return ArticleVerificationReport(
                article_id=art.id,
                original_headline=art.headline,
                verified_headline=art.headline,
                original_subtitle=art.subtitle,
                verified_subtitle=art.subtitle,
                original_body_text=art.body_text or "",
                verified_body_text=art.body_text or "",
                has_corrections=False,
                corrections_count=0,
                confidence_score=1.0,
                needs_reinspection=False,
            )

        async with sem:
            imgs: List[Image.Image] = []
            try:
                imgs = await asyncio.to_thread(_load_rgb_images, crop_paths)
                user_prompt = _build_stage3_article_user_prompt(art, page_context, page_id=page_id)
                raw_resp, usage = await client_pool.infer_multimodal_json(
                    model=eff_model,
                    images=imgs,
                    system_prompt=STAGE3_VISUAL_VERIFIER_SYSTEM_PROMPT,
                    user_prompt=user_prompt,
                    response_schema=PatchPageSummary,
                    temperature=0.0,
                    max_tokens=eff_max_tokens,
                )
                rep_dict = _extract_article_report_dict(raw_resp, art.id)
                rep = _apply_stage3_patch_dict(
                    art,
                    rep_dict,
                    has_visual_crops=bool(imgs),
                )
                rep.usage = usage
                return rep
            except Exception as exc:
                logger.warning("[Stage3] Verification failed for article %s (keeping Stage2B): %s", art.id, exc)
                if log_callback:
                    log_callback(f"[Stage3] 기사 '{art.id}' 검수 실패(원문 유지): {exc}")
                return AITextVerifier._fallback_keep_original_report(art, str(exc))
            finally:
                for im in imgs:
                    im.close()

    reports: List[ArticleVerificationReport] = list(
        await asyncio.gather(*[_verify_single_article(art) for art in page_result.articles])
    )

    updated_articles, corrected_cnt, total_corrs = AITextVerifier._apply_safe_updates(
        page_result.articles,
        reports,
    )

    total_usage = _sum_usage(*(r.usage for r in reports))

    # Optional visual caption verification when captions exist (batched in groups of 8)
    updated_visuals = list(page_result.visual_assets or [])
    cap_targets = [va for va in updated_visuals if (va.caption or "").strip()]
    captions_applied = False
    for batch_start in range(0, len(cap_targets), 8):
        cap_batch = cap_targets[batch_start : batch_start + 8]
        cap_imgs: List[Image.Image] = []
        cap_payload: List[Dict[str, Any]] = []
        try:
            for va in cap_batch:
                matched_cap_img: Optional[Image.Image] = None
                for e in cap_crops.get(va.id, []):
                    cp = resolve_crop_image_path(str(e.get("path", "")), staging_dir)
                    if cp is not None:
                        matched_cap_img = await asyncio.to_thread(_load_rgb_image, cp)
                        break
                if matched_cap_img is not None:
                    cap_imgs.append(matched_cap_img)
                    cap_payload.append(
                        {"asset_id": va.id, "asset_type": va.asset_type, "caption": (va.caption or "").strip()}
                    )

            if cap_payload:
                has_cap_hanja = any(_HANJA_READING_RE.search(item["caption"]) for item in cap_payload)
                cap_hanja_note = (
                    "\n※ 주의: 캡션에 이미 병기된 '漢字(한글)' 형태의 독음 괄호는 절대 삭제하거나 변경하지 마십시오."
                    if has_cap_hanja
                    else ""
                )
                cap_prompt = (
                    f"[지면] {page_context}\n"
                    f"[캡션 목록]\n{json.dumps(cap_payload, ensure_ascii=False, indent=2)}\n\n"
                    "기호(◀▶▲▼), 숫자·연도, 옛 표기를 보존하고 명백한 오독만 `PatchPageSummary.captions` 패치로 반환하십시오."
                    f"{cap_hanja_note}"
                )
                raw_cap, cap_usage = await client_pool.infer_multimodal_json(
                    model=eff_model,
                    images=cap_imgs,
                    system_prompt=STAGE3_VISUAL_VERIFIER_SYSTEM_PROMPT,
                    user_prompt=cap_prompt,
                    response_schema=PatchPageSummary,
                    temperature=0.0,
                    max_tokens=min(2048, eff_max_tokens),
                )
                total_usage = _sum_usage(total_usage, cap_usage)
                parsed_cap = json.loads(_clean_model_json_text(raw_cap or "{}"))
                raw_cap_list = parsed_cap.get("captions") if isinstance(parsed_cap, dict) else None
                if isinstance(raw_cap_list, list):
                    cap_map = {
                        str(ce["asset_id"]): ce
                        for ce in raw_cap_list
                        if isinstance(ce, dict) and ce.get("asset_id")
                    }
                    updated_visuals = _apply_safe_caption_patches(updated_visuals, cap_map)
                    captions_applied = True
        except Exception as cap_err:
            logger.debug("[Stage3] Caption verification batch skipped: %s", cap_err)
        finally:
            for im in cap_imgs:
                im.close()

    updated_page = page_result.model_copy(
        deep=True,
        update={
            "articles": [a.model_copy(deep=True) for a in updated_articles],
            "visual_assets": [v.model_copy(deep=True) for v in updated_visuals],
        },
    )
    updated_page = normalize_page_ocr_text(updated_page)
    updated_page = annotate_page_hanja(updated_page)
    updated_page._usage = _sum_usage(getattr(page_result, "_usage", None), total_usage)
    ubm = dict(getattr(page_result, "_usage_by_model", None) or {})
    ubm[eff_model] = _sum_usage(ubm.get(eff_model), total_usage)
    updated_page._usage_by_model = ubm
    updated_page._crop_stage2_applied = getattr(page_result, "_crop_stage2_applied", True)

    summary = PageVerificationSummary(
        page_id=page_id,
        total_articles=len(page_result.articles),
        corrected_articles_count=corrected_cnt,
        total_corrections=total_corrs,
        articles_reports=reports,
        total_usage=total_usage,
        captions_applied=captions_applied,
    )

    if staging_dir.exists():
        await asyncio.to_thread(
            (staging_dir / "stage3_verified_page.json").write_text,
            updated_page.model_dump_json(indent=2),
            "utf-8",
        )
        await asyncio.to_thread(
            (staging_dir / "stage3_verification_summary.json").write_text,
            summary.model_dump_json(indent=2),
            "utf-8",
        )

    return updated_page, summary
