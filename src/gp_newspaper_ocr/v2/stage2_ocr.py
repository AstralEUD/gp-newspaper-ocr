from __future__ import annotations

import asyncio
import json
import logging
import re
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

from PIL import Image
from pydantic import BaseModel, Field

from gp_newspaper_ocr.engine.gemini_client import (
    Stage2CropArticleResult,
    Stage2CropCaptionsBatch,
    Stage2CropChunkResult,
    Stage2CropStandaloneResult,
    Stage2VisualCaption,
    _reconcile_body_and_captions,
    _stitch_chunk_texts,
)
from gp_newspaper_ocr.engine.prompts import (
    STAGE2_CROP_ARTICLE_USER_PROMPT_TEMPLATE,
    STAGE2_CROP_CAPTIONS_USER_PROMPT_TEMPLATE,
    STAGE2_CROP_CHUNK_USER_PROMPT_TEMPLATE,
    STAGE2_CROP_STANDALONE_USER_PROMPT_TEMPLATE,
    STAGE2_CROP_SYSTEM_INSTRUCTION,
)
from gp_newspaper_ocr.extractor.hanja_utils import normalize_page_ocr_text
from gp_newspaper_ocr.models.schemas import (
    Article,
    ImageAsset,
    PageLayoutResult,
    StandaloneContent,
)
from gp_newspaper_ocr.v2.client_pool import DualVLLMLoadBalancer
from gp_newspaper_ocr.v2.config_v2 import PADDLE_OCR_MODEL, QWEN4_MOE_FP8

logger = logging.getLogger(__name__)

MAX_TILES_PER_STAGE2_CALL = 3
CAPTION_BATCH_SIZE = 8
_THINK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)


class Stage2ADraftResponse(BaseModel):
    """Schema for fast Stage 2-A raw OCR draft extraction."""

    draft_text: str = Field(
        ...,
        description="크롭 이미지에서 판독한 원문 초안 텍스트(한자·옛 표기·줄바꿈 보존)",
    )


class Stage2ADraftItem(BaseModel):
    """Single crop draft entry produced by Stage 2-A."""

    crop_id: str
    target_type: Literal["article", "standalone", "caption"]
    target_id: str
    tile_index: int = 0
    segment_seq: Optional[int] = None
    image_path: str
    draft_text: str = ""
    char_count: int = 0
    line_count: int = 0
    usage: Dict[str, int] = Field(default_factory=dict)


class Stage2ADraftManifest(BaseModel):
    """Manifest of all Stage 2-A draft OCR outputs for a single page."""

    model_id: str = PADDLE_OCR_MODEL
    items: List[Stage2ADraftItem] = Field(default_factory=list)
    total_usage: Dict[str, int] = Field(default_factory=dict)

    def get_items(self, target_type: str, target_id: str) -> List[Stage2ADraftItem]:
        matched = [
            it
            for it in self.items
            if it.target_type == target_type and it.target_id == target_id
        ]
        matched.sort(key=lambda x: (x.tile_index, x.crop_id))
        return matched

    def get_draft_text(self, target_type: str, target_id: str) -> str:
        parts = [
            it.draft_text.strip()
            for it in self.get_items(target_type, target_id)
            if (it.draft_text or "").strip()
        ]
        return "\n".join(parts).strip()


def _sum_usage(*usages: Optional[Dict[str, int]]) -> Dict[str, int]:
    acc = {"prompt_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    for u in usages:
        if not isinstance(u, dict):
            continue
        acc["prompt_tokens"] += int(u.get("prompt_tokens", 0) or 0)
        acc["output_tokens"] += int(u.get("output_tokens", 0) or 0)
        acc["total_tokens"] += int(u.get("total_tokens", 0) or 0)
    return acc


def _clean_model_json_text(raw_text: str) -> str:
    cleaned = _THINK_RE.sub("", raw_text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z0-9_-]*\n?", "", cleaned)
        cleaned = re.sub(r"\n?```$", "", cleaned)
    cleaned = cleaned.strip()
    if not cleaned.startswith("{") and not cleaned.startswith("["):
        first_obj = cleaned.find("{")
        last_obj = cleaned.rfind("}")
        if first_obj != -1 and last_obj > first_obj:
            cleaned = cleaned[first_obj : last_obj + 1]
    cleaned = re.sub(r",\s*([}\]])", r"\1", cleaned)
    return cleaned.strip()


def _parse_schema_json(raw_text: str, schema_cls: type[BaseModel]) -> Any:
    cleaned = _clean_model_json_text(raw_text)
    data = json.loads(cleaned)
    return schema_cls.model_validate(data)


def _parse_draft_text_response(raw_text: str) -> str:
    cleaned_raw = _THINK_RE.sub("", raw_text or "").strip()
    if not cleaned_raw:
        return ""
    candidate = _clean_model_json_text(cleaned_raw)
    try:
        parsed = json.loads(candidate)
    except Exception:
        return cleaned_raw

    if isinstance(parsed, str):
        return parsed.strip()
    if isinstance(parsed, list):
        return "\n".join(str(x).strip() for x in parsed if str(x).strip()).strip()
    if isinstance(parsed, dict):
        for key in ("draft_text", "text", "ocr_text", "raw_text", "content", "body_text"):
            val = parsed.get(key)
            if isinstance(val, str) and val.strip():
                if key == "body_text" and isinstance(parsed.get("headline"), str) and parsed["headline"].strip():
                    return f"{parsed['headline'].strip()}\n{val.strip()}"
                return val.strip()
        if isinstance(parsed.get("lines"), list):
            return "\n".join(str(x).strip() for x in parsed["lines"] if str(x).strip()).strip()
        return ""
    if parsed is None:
        return ""
    return str(parsed).strip()


def resolve_crop_image_path(raw_path: str, staging_dir: Path) -> Optional[Path]:
    """Resolve a crop image path stored in crops_manifest.json (cross-OS safe)."""
    if not raw_path:
        return None
    norm_raw = str(raw_path).strip().replace("\\", "/")
    file_name = PurePosixPath(norm_raw).name
    p = Path(raw_path)
    p_norm = Path(norm_raw)
    candidates = [p, p_norm]
    if not p.is_absolute():
        candidates.append(staging_dir / p)
    if not p_norm.is_absolute():
        candidates.append(staging_dir / p_norm)
    if file_name:
        candidates.append(staging_dir / "crops" / file_name)
        candidates.append(staging_dir / file_name)
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _normalize_tile_entries(raw_entry: Any, default_id: str) -> List[Dict[str, Any]]:
    """Normalize flexible crop manifest tile representations into a list of dicts."""
    if isinstance(raw_entry, str):
        return [{"path": raw_entry, "tile_index": 0, "target_id": default_id}]

    if isinstance(raw_entry, list):
        out: List[Dict[str, Any]] = []
        for idx, item in enumerate(raw_entry):
            if isinstance(item, str):
                out.append({"path": item, "tile_index": idx, "target_id": default_id})
            elif isinstance(item, dict):
                out.extend(_normalize_tile_entries(item, default_id))
        for i, item in enumerate(out):
            item.setdefault("tile_index", i)
        return out

    if isinstance(raw_entry, dict):
        tid = str(
            raw_entry.get("target_id")
            or raw_entry.get("article_id")
            or raw_entry.get("standalone_id")
            or raw_entry.get("asset_id")
            or raw_entry.get("id")
            or default_id
        )
        nested = (
            raw_entry.get("tiles")
            or raw_entry.get("tile_paths")
            or raw_entry.get("crop_paths")
            or raw_entry.get("paths")
            or raw_entry.get("files")
            or raw_entry.get("crops")
        )
        if nested is not None:
            items = _normalize_tile_entries(nested, tid)
            for idx, item in enumerate(items):
                item["target_id"] = tid
                if item.get("tile_index") is None:
                    item["tile_index"] = idx
                for meta_k in ("text_direction", "headline", "content_type", "title", "asset_type", "caption", "segment_seq"):
                    if meta_k in raw_entry and meta_k not in item:
                        item[meta_k] = raw_entry[meta_k]
            return items

        path_val = (
            raw_entry.get("rel_path")
            or raw_entry.get("image_path")
            or raw_entry.get("crop_path")
            or raw_entry.get("path")
            or raw_entry.get("file_path")
            or raw_entry.get("file")
        )
        if path_val:
            copied = dict(raw_entry)
            copied["path"] = str(path_val)
            copied["target_id"] = tid
            if copied.get("tile_index") is None:
                raw_tidx = raw_entry.get("tile_idx", 0)
                copied["tile_index"] = int(raw_tidx) if raw_tidx is not None else 0
            return [copied]
    return []


def load_normalized_crops_manifest(
    staging_dir: Path,
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, List[Dict[str, Any]]], Dict[str, List[Dict[str, Any]]]]:
    """
    Read `crops_manifest.json` and return normalized mappings:
    (article_crops_by_id, standalone_crops_by_id, caption_crops_by_id).
    """
    manifest_path = Path(staging_dir) / "crops_manifest.json"
    if not manifest_path.is_file():
        return {}, {}, {}

    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return {}, {}, {}

    def _collect(section: Any) -> Dict[str, List[Dict[str, Any]]]:
        grouped: Dict[str, List[Dict[str, Any]]] = {}
        if isinstance(section, dict):
            for key, val in section.items():
                entries = _normalize_tile_entries(val, str(key))
                for e in entries:
                    tid = str(e.get("target_id") or key)
                    grouped.setdefault(tid, []).append(e)
        elif isinstance(section, list):
            for idx, item in enumerate(section):
                entries = _normalize_tile_entries(item, f"item_{idx:02d}")
                for e in entries:
                    tid = str(e.get("target_id") or f"item_{idx:02d}")
                    grouped.setdefault(tid, []).append(e)
        for tid, items in grouped.items():
            items.sort(key=lambda x: int(x.get("tile_index", 0) or 0))
        return grouped

    return (
        _collect(raw.get("article_crops")),
        _collect(raw.get("standalone_crops")),
        _collect(raw.get("caption_crops")),
    )


def _load_rgb_image(path: Path) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("RGB")


def _load_rgb_images(paths: Sequence[Path]) -> List[Image.Image]:
    loaded: List[Image.Image] = []
    try:
        for p in paths:
            loaded.append(_load_rgb_image(p))
        return loaded
    except Exception:
        for im in loaded:
            try:
                im.close()
            except Exception:
                pass
        raise


def _build_stage2a_prompt(target_type: str, target_id: str, entry: Dict[str, Any]) -> Tuple[str, str]:
    system_prompt = (
        "You are a fast high-accuracy Korean historical newspaper OCR draft extractor.\n"
        "Transcribe EVERY printed character visible in the crop image verbatim.\n"
        "Preserve Hanja (正字體), old Korean orthography (-읍니다, -십시요, 하야, 잔듸), "
        "Arabic numerals, punctuation, and line breaks. Do not summarize or translate.\n"
        "Return JSON matching the Stage2ADraftResponse schema."
    )
    direction = entry.get("text_direction") or "auto"
    if target_type == "article":
        hint = entry.get("headline") or ""
        user_prompt = (
            f"대상 유형: 신문 기사 크롭 (ID: {target_id}, 조판방향: {direction}, 참고표제: {hint})\n"
            "이미지에 보이는 모든 활자를 요약이나 생략 없이 있는 그대로 전사하십시오.\n"
            "세로쓰기(vertical)는 우측 열 위→아래부터 좌측 열 순으로, 가로쓰기(horizontal)는 좌→우 위→아래 순으로 읽으십시오."
        )
    elif target_type == "standalone":
        ctype = entry.get("content_type") or "standalone"
        user_prompt = (
            f"대상 유형: 독립 지면 요소 (ID: {target_id}, 유형: {ctype})\n"
            "광고·공고·제호 등 이미지에 인쇄된 모든 문구를 빠짐없이 그대로 전사하십시오."
        )
    else:
        user_prompt = (
            f"대상 유형: 시각 자산 캡션 영역 (ID: {target_id})\n"
            "사진·삽화 주변에 실제 인쇄된 캡션 기호(▲, ▷, ◀ 등)와 설명 문구를 있는 그대로 전사하십시오."
        )
    return system_prompt, user_prompt


async def run_stage2a_draft_for_page(
    staging_dir: Path,
    client_pool: DualVLLMLoadBalancer,
    model_id: str = PADDLE_OCR_MODEL,
    max_concurrency: int = 8,
    guided_json: bool = False,
) -> Stage2ADraftManifest:
    """
    Stage 2-A: Read `crops_manifest.json` and dispatch each crop image in parallel to
    `PaddleOCR-VL-1.8` (DP=2) to extract anti-hallucination raw draft text.
    Saves `staging_dir / "stage2a_draft.json"`.
    """
    staging_dir = Path(staging_dir)
    art_crops, std_crops, cap_crops = load_normalized_crops_manifest(staging_dir)

    jobs: List[Tuple[Literal["article", "standalone", "caption"], str, int, Dict[str, Any], Path]] = []
    for target_type, group in (
        ("article", art_crops),
        ("standalone", std_crops),
        ("caption", cap_crops),
    ):
        for tid, entries in group.items():
            for idx, entry in enumerate(entries):
                resolved = resolve_crop_image_path(str(entry.get("path", "")), staging_dir)
                if resolved is None:
                    logger.warning("[Stage2A] Missing crop file for %s/%s: %s", target_type, tid, entry.get("path"))
                    continue
                raw_t_idx = entry.get("tile_index")
                tile_idx = int(raw_t_idx) if raw_t_idx is not None else idx
                jobs.append((target_type, tid, tile_idx, entry, resolved))

    sem = asyncio.Semaphore(max(1, int(max_concurrency)))
    failed_errors: List[str] = []

    async def _run_one(
        target_type: Literal["article", "standalone", "caption"],
        target_id: str,
        tile_idx: int,
        entry: Dict[str, Any],
        img_path: Path,
    ) -> Stage2ADraftItem:
        crop_id = f"{target_type}:{target_id}:t{tile_idx:02d}"
        use_native_ocr_token = (
            not guided_json
            and not getattr(client_pool, "mock_mode", False)
            and "paddleocr-vl" in (model_id or "").lower()
        )
        if use_native_ocr_token:
            sys_prompt = ""
            usr_prompt = "OCR:"
            req_schema = None
        else:
            sys_prompt, usr_prompt = _build_stage2a_prompt(target_type, target_id, entry)
            req_schema = Stage2ADraftResponse

        async with sem:
            img: Optional[Image.Image] = None
            raw_text = ""
            usage: Dict[str, int] = {}
            try:
                img = await asyncio.to_thread(_load_rgb_image, img_path)
                try:
                    raw_resp, usage = await client_pool.infer_multimodal_json(
                        model=model_id,
                        images=[img],
                        system_prompt=sys_prompt,
                        user_prompt=usr_prompt,
                        response_schema=req_schema,
                        temperature=0.0,
                        max_tokens=4096,
                    )
                    raw_text = _parse_draft_text_response(raw_resp)
                except ValueError as val_err:
                    if use_native_ocr_token and "empty" in str(val_err).lower():
                        raw_text = ""
                    else:
                        raise
                if use_native_ocr_token and not raw_text.strip():
                    fb_sys, fb_usr = _build_stage2a_prompt(target_type, target_id, entry)
                    fb_resp, fb_usage = await client_pool.infer_multimodal_json(
                        model=model_id,
                        images=[img],
                        system_prompt=fb_sys,
                        user_prompt=fb_usr,
                        response_schema=Stage2ADraftResponse,
                        temperature=0.0,
                        max_tokens=4096,
                    )
                    usage = _sum_usage(usage, fb_usage)
                    raw_text = _parse_draft_text_response(fb_resp)
            except Exception as exc:
                logger.warning("[Stage2A] Draft extraction failed for %s: %s", crop_id, exc)
                failed_errors.append(f"{crop_id}: {exc}")
            finally:
                if img is not None:
                    img.close()

        lines = [ln for ln in raw_text.splitlines() if ln.strip()]
        try:
            rel_path = str(img_path.relative_to(staging_dir))
        except ValueError:
            rel_path = str(img_path)

        return Stage2ADraftItem(
            crop_id=crop_id,
            target_type=target_type,
            target_id=target_id,
            tile_index=tile_idx,
            segment_seq=entry.get("segment_seq"),
            image_path=rel_path,
            draft_text=raw_text,
            char_count=len(raw_text.strip()),
            line_count=len(lines),
            usage=usage,
        )

    items = list(
        await asyncio.gather(
            *[_run_one(tt, tid, t_idx, ent, path) for tt, tid, t_idx, ent, path in jobs]
        )
    )
    if jobs and len(failed_errors) >= len(jobs):
        raise RuntimeError(
            f"[Stage2A] All {len(jobs)} crop draft requests failed (last error: {failed_errors[-1]})"
        )
    total_usage = _sum_usage(*(it.usage for it in items))
    manifest = Stage2ADraftManifest(
        model_id=model_id,
        items=items,
        total_usage=total_usage,
    )
    out_path = staging_dir / "stage2a_draft.json"
    await asyncio.to_thread(
        out_path.write_text,
        manifest.model_dump_json(indent=2),
        "utf-8",
    )
    return manifest


def _format_stage2a_anchor(draft_text: str) -> str:
    cleaned = (draft_text or "").strip()
    if not cleaned:
        return ""
    char_cnt = len(cleaned)
    line_cnt = len([ln for ln in cleaned.splitlines() if ln.strip()])
    clipped = cleaned[:10000]
    return (
        f"\n\n[Stage 2-A 1차 초안 앵커 (구조·분량 누락 방지 기준 — {char_cnt}자, {line_cnt}줄)]\n"
        "아래 1차 초안은 요약·축약·문단 누락을 방지하기 위한 구조/분량 기준입니다. "
        "크롭 이미지의 픽셀과 대조해 오독 글자를 바로잡되, 한자(正字體) 원문과 옛 표기를 유지하고 "
        "조판 방향(세로쓰기는 우→좌 열 순, 가로쓰기는 좌→우 행 순)을 엄수하여 정상 문장을 임의로 생략하지 마십시오:\n"
        f"{clipped}"
    )


def _stage2b_system_instruction() -> str:
    return (
        f"{STAGE2_CROP_SYSTEM_INSTRUCTION}\n\n"
        "[Stage 2-B 정밀 전사 추가 필수 지침]\n"
        "- 한자(正字體)는 원문 한자 그대로 출력하고 한글 독음 괄호 `(한글)`을 절대 임의로 붙이지 마십시오.\n"
        "- `text_direction == 'vertical'`(세로쓰기)은 반드시 각 단의 오른쪽 열(위→아래)부터 왼쪽 열 순으로 읽고, "
        "`horizontal`(가로쓰기)은 왼쪽→오른쪽, 위→아래 순으로 읽으십시오.\n"
        "- 함께 제공된 Stage 2-A 초안의 분량과 문단 구조를 기준으로 삼아 단 한 줄도 요약·누락하지 마십시오."
    )


def _looks_english_only(text: Optional[str]) -> bool:
    if not text or not str(text).strip():
        return False
    s = str(text)
    has_latin = any("A" <= ch <= "Z" or "a" <= ch <= "z" for ch in s)
    has_ko_hanja = any(
        ("가" <= ch <= "힣")
        or ("\u3400" <= ch <= "\u4dbf")
        or ("\u4e00" <= ch <= "\u9fff")
        or ("\uf900" <= ch <= "\ufaff")
        for ch in s
    )
    return has_latin and not has_ko_hanja


def _assemble_article_from_chunks(
    orig_article: Article,
    first_res: Stage2CropArticleResult,
    chunk_results: List[Stage2CropChunkResult],
) -> Article:
    bodies = [first_res.body_text or ""]
    bodies.extend(ch.body_text or "" for ch in chunk_results)
    stitched_body = _stitch_chunk_texts(bodies)

    raw_hl = (first_res.headline or "").strip()
    headline = (
        raw_hl
        if (raw_hl and raw_hl != "(제목 없음)")
        else ((orig_article.headline or "").strip() or "(제목 없음)")
    )

    cont = first_res.continuation
    if (cont is None or cont.direction == "none") and chunk_results:
        for ch in reversed(chunk_results):
            if ch.continuation and ch.continuation.direction != "none":
                cont = ch.continuation
                break
    if cont is None:
        cont = orig_article.continuation

    text_dir = first_res.text_direction or orig_article.text_direction
    return orig_article.model_copy(
        update={
            "headline": headline,
            "subtitle": first_res.subtitle if first_res.subtitle is not None else orig_article.subtitle,
            "byline": first_res.byline if first_res.byline is not None else orig_article.byline,
            "category": first_res.category if first_res.category is not None else orig_article.category,
            "text_direction": text_dir,
            "body_text": stitched_body if stitched_body else orig_article.body_text,
            "continuation": cont,
        }
    )


async def run_stage2b_precision_for_page(
    staging_dir: Path,
    client_pool: DualVLLMLoadBalancer,
    model_id: str = QWEN4_MOE_FP8,
    max_concurrency: int = 8,
    max_tokens: int = 4096,
) -> Tuple[PageLayoutResult, Dict[str, int]]:
    """
    Stage 2-B: Read `stage1b_layout.json`, `crops_manifest.json`, and `stage2a_draft.json`,
    transcribe all articles, standalones, and visual captions using Qwen4-35B-A3B / Qwen3.8-27B with
    Stage 2-A draft anchoring, and save `staging_dir / "stage2b_page_result.json"`.
    """
    staging_dir = Path(staging_dir)
    layout_path = staging_dir / "stage1b_layout.json"
    if not layout_path.is_file():
        raise FileNotFoundError(f"Stage 1-B layout file not found: {layout_path}")

    page_layout = PageLayoutResult.model_validate_json(layout_path.read_text(encoding="utf-8"))
    art_crops, std_crops, cap_crops = load_normalized_crops_manifest(staging_dir)

    draft_path = staging_dir / "stage2a_draft.json"
    if draft_path.is_file():
        draft_manifest = Stage2ADraftManifest.model_validate_json(draft_path.read_text(encoding="utf-8"))
    else:
        draft_manifest = Stage2ADraftManifest(model_id="")

    page_ctx = " ".join(
        p
        for p in (
            page_layout.masthead or "",
            page_layout.issue_date or "",
            page_layout.issue_number or "",
            f"{page_layout.page_num}면" if page_layout.page_num else "",
        )
        if p
    ).strip() or "미상"

    sys_prompt = _stage2b_system_instruction()
    sem = asyncio.Semaphore(max(1, int(max_concurrency)))
    eff_max_tokens = max(512, int(max_tokens))
    articles_with_crops: List[str] = []
    failed_articles: List[str] = []

    async def _transcribe_article(art: Article) -> Tuple[Article, Dict[str, int]]:
        entries = art_crops.get(art.id, [])
        tile_paths = [
            p
            for e in entries
            for p in (resolve_crop_image_path(str(e.get("path", "")), staging_dir),)
            if p is not None
        ]
        draft_anchor_full = draft_manifest.get_draft_text("article", art.id)
        if not tile_paths:
            if draft_anchor_full and not (art.body_text or "").strip():
                return art.model_copy(update={"body_text": draft_anchor_full}), {}
            return art, {}

        articles_with_crops.append(art.id)
        chunks = [
            tile_paths[i : i + MAX_TILES_PER_STAGE2_CALL]
            for i in range(0, len(tile_paths), MAX_TILES_PER_STAGE2_CALL)
        ]
        draft_by_path: Dict[Path, str] = {}
        for dit in draft_manifest.get_items("article", art.id):
            resolved_dp = resolve_crop_image_path(dit.image_path, staging_dir)
            if resolved_dp is not None and (dit.draft_text or "").strip():
                draft_by_path[resolved_dp.resolve()] = dit.draft_text.strip()

        def _chunk_anchor(ch_tile_paths: List[Path]) -> str:
            if len(chunks) == 1:
                return _format_stage2a_anchor(draft_anchor_full)
            matched = [draft_by_path[p.resolve()] for p in ch_tile_paths if p.resolve() in draft_by_path]
            if matched:
                return _format_stage2a_anchor("\n".join(matched))
            return _format_stage2a_anchor(draft_anchor_full)

        u_acc: Dict[str, int] = {}

        async with sem:
            try:
                imgs0: List[Image.Image] = []
                try:
                    imgs0 = await asyncio.to_thread(_load_rgb_images, chunks[0])
                    prompt0 = STAGE2_CROP_ARTICLE_USER_PROMPT_TEMPLATE.format(
                        tile_count=len(imgs0),
                        article_id=art.id,
                        page_context=page_ctx,
                        headline_hint=(art.headline or "").strip() or "(표제 힌트 없음)",
                        text_direction=art.text_direction,
                        chunk_info=f"구간 1/{len(chunks)} (총 {len(imgs0)}장 타일)",
                    ) + _chunk_anchor(chunks[0])
                    raw0, u0 = await client_pool.infer_multimodal_json(
                        model=model_id,
                        images=imgs0,
                        system_prompt=sys_prompt,
                        user_prompt=prompt0,
                        response_schema=Stage2CropArticleResult,
                        temperature=0.0,
                        max_tokens=eff_max_tokens,
                    )
                    u_acc = _sum_usage(u_acc, u0)
                    first_res = _parse_schema_json(raw0, Stage2CropArticleResult)
                finally:
                    for im in imgs0:
                        im.close()

                chunk_results: List[Stage2CropChunkResult] = []
                prev_tail = (first_res.body_text or "")[-200:]
                for c_idx, ch_paths in enumerate(chunks[1:], start=1):
                    imgs_c: List[Image.Image] = []
                    try:
                        imgs_c = await asyncio.to_thread(_load_rgb_images, ch_paths)
                        c_prompt = STAGE2_CROP_CHUNK_USER_PROMPT_TEMPLATE.format(
                            tile_count=len(imgs_c),
                            article_id=art.id,
                            chunk_info=f"구간 {c_idx + 1}/{len(chunks)} (총 {len(imgs_c)}장 타일)",
                            headline_hint=first_res.headline or art.headline or "(표제 힌트 없음)",
                            text_direction=first_res.text_direction or art.text_direction,
                            prev_tail=prev_tail or "(없음)",
                        ) + _chunk_anchor(ch_paths)
                        raw_c, uc = await client_pool.infer_multimodal_json(
                            model=model_id,
                            images=imgs_c,
                            system_prompt=sys_prompt,
                            user_prompt=c_prompt,
                            response_schema=Stage2CropChunkResult,
                            temperature=0.0,
                            max_tokens=eff_max_tokens,
                        )
                        u_acc = _sum_usage(u_acc, uc)
                        ch_res = _parse_schema_json(raw_c, Stage2CropChunkResult)
                        chunk_results.append(ch_res)
                        if ch_res.body_text:
                            prev_tail = ch_res.body_text[-200:]
                    except Exception as ch_err:
                        logger.warning(
                            "[Stage2B] Article %s chunk %d/%d failed (keeping prior chunks): %s",
                            art.id,
                            c_idx + 1,
                            len(chunks),
                            ch_err,
                        )
                    finally:
                        for im in imgs_c:
                            im.close()

                assembled = _assemble_article_from_chunks(art, first_res, chunk_results)
                if not (assembled.body_text or "").strip() and draft_anchor_full:
                    assembled = assembled.model_copy(update={"body_text": draft_anchor_full})
                return assembled, u_acc
            except Exception as art_err:
                logger.warning("[Stage2B] Article %s transcription failed: %s", art.id, art_err)
                failed_articles.append(f"{art.id}: {art_err}")
                if draft_anchor_full and not (art.body_text or "").strip():
                    return art.model_copy(update={"body_text": draft_anchor_full}), u_acc
                return art, u_acc

    async def _transcribe_standalone(sc: StandaloneContent) -> Tuple[StandaloneContent, Dict[str, int]]:
        entries = std_crops.get(sc.id, [])
        tile_paths = [
            p
            for e in entries
            for p in (resolve_crop_image_path(str(e.get("path", "")), staging_dir),)
            if p is not None
        ][:6]
        draft_text = draft_manifest.get_draft_text("standalone", sc.id)
        if not tile_paths:
            if draft_text and not (sc.body_text or "").strip():
                return sc.model_copy(update={"body_text": draft_text}), {}
            return sc, {}

        async with sem:
            imgs: List[Image.Image] = []
            u_sc: Dict[str, int] = {}
            try:
                imgs = await asyncio.to_thread(_load_rgb_images, tile_paths)
                sc_prompt = STAGE2_CROP_STANDALONE_USER_PROMPT_TEMPLATE.format(
                    standalone_id=sc.id,
                    content_type=sc.content_type,
                    title_hint=sc.title or "(제목 없음)",
                ) + _format_stage2a_anchor(draft_text)
                raw_sc, u_sc = await client_pool.infer_multimodal_json(
                    model=model_id,
                    images=imgs,
                    system_prompt=sys_prompt,
                    user_prompt=sc_prompt,
                    response_schema=Stage2CropStandaloneResult,
                    temperature=0.0,
                    max_tokens=min(4096, eff_max_tokens),
                )
                sc_res = _parse_schema_json(raw_sc, Stage2CropStandaloneResult)
                title = (sc_res.title or "").strip() or sc.title
                if sc.content_type == "masthead" and not title:
                    title = page_layout.masthead
                body = sc_res.body_text if (sc_res.body_text or "").strip() else (draft_text or sc.body_text)
                return sc.model_copy(update={"title": title, "body_text": body}), u_sc
            except Exception as sc_err:
                logger.warning("[Stage2B] Standalone %s failed: %s", sc.id, sc_err)
                if draft_text and not (sc.body_text or "").strip():
                    return sc.model_copy(update={"body_text": draft_text}), u_sc
                return sc, u_sc
            finally:
                for im in imgs:
                    im.close()

    caption_pairs: List[Tuple[ImageAsset, Path]] = []
    for va in page_layout.visual_assets:
        entries = cap_crops.get(va.id, [])
        for e in entries:
            resolved = resolve_crop_image_path(str(e.get("path", "")), staging_dir)
            if resolved is not None:
                caption_pairs.append((va, resolved))
                break

    caption_batches = [
        caption_pairs[i : i + CAPTION_BATCH_SIZE]
        for i in range(0, len(caption_pairs), CAPTION_BATCH_SIZE)
    ]

    async def _transcribe_caption_batch(
        batch: List[Tuple[ImageAsset, Path]],
    ) -> Tuple[List[Stage2VisualCaption], Dict[str, int]]:
        async with sem:
            imgs: List[Image.Image] = []
            u_cap: Dict[str, int] = {}
            try:
                imgs = await asyncio.to_thread(_load_rgb_images, [p for _, p in batch])
                outline = [
                    {
                        "id": va.id,
                        "asset_type": va.asset_type,
                        "draft_caption": draft_manifest.get_draft_text("caption", va.id) or va.caption,
                    }
                    for va, _ in batch
                ]
                cap_prompt = STAGE2_CROP_CAPTIONS_USER_PROMPT_TEMPLATE.format(
                    visuals_outline_json=json.dumps(outline, ensure_ascii=False)
                )
                raw_cap, u_cap = await client_pool.infer_multimodal_json(
                    model=model_id,
                    images=imgs,
                    system_prompt=sys_prompt,
                    user_prompt=cap_prompt,
                    response_schema=Stage2CropCaptionsBatch,
                    temperature=0.0,
                    max_tokens=min(4096, eff_max_tokens),
                )
                cap_res = _parse_schema_json(raw_cap, Stage2CropCaptionsBatch)
                return list(cap_res.visual_captions), u_cap
            except Exception as cap_err:
                logger.warning("[Stage2B] Caption batch transcription failed: %s", cap_err)
                return [], u_cap
            finally:
                for im in imgs:
                    im.close()

    art_results, sc_results, cap_results = await asyncio.gather(
        asyncio.gather(*[_transcribe_article(a) for a in page_layout.articles]),
        asyncio.gather(*[_transcribe_standalone(s) for s in page_layout.standalone_contents]),
        asyncio.gather(*[_transcribe_caption_batch(b) for b in caption_batches]),
    )

    total_usage: Dict[str, int] = {"prompt_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    updated_articles: List[Article] = []
    for art_out, u in art_results:
        total_usage = _sum_usage(total_usage, u)
        updated_articles.append(art_out)

    if (
        articles_with_crops
        and len(failed_articles) >= len(articles_with_crops)
        and not any((a.body_text or "").strip() for a in updated_articles)
    ):
        raise RuntimeError(
            f"[Stage2B] All {len(articles_with_crops)} article OCR calls failed and produced empty bodies "
            f"(last error: {failed_articles[-1]})"
        )

    updated_standalones: List[StandaloneContent] = []
    for sc_out, u in sc_results:
        total_usage = _sum_usage(total_usage, u)
        updated_standalones.append(sc_out)

    cap_by_id: Dict[str, Stage2VisualCaption] = {}
    for cap_list, u in cap_results:
        total_usage = _sum_usage(total_usage, u)
        for item in cap_list:
            if item.id:
                cap_by_id[item.id] = item

    updated_visuals: List[ImageAsset] = []
    for va in page_layout.visual_assets:
        s2_cap = cap_by_id.get(va.id)
        if s2_cap is not None:
            new_cap = (s2_cap.caption or "").strip() or va.caption
            new_ctx = va.context_text
            desc_ko = (s2_cap.description_ko or "").strip()
            if desc_ko and not _looks_english_only(desc_ko):
                if not new_ctx or _looks_english_only(new_ctx):
                    new_ctx = desc_ko
            va = va.model_copy(update={"caption": new_cap, "context_text": new_ctx})
        updated_visuals.append(va)

    reconciled_articles, reconciled_visuals = _reconcile_body_and_captions(
        updated_articles,
        updated_visuals,
    )
    updated_page = page_layout.model_copy(
        update={
            "articles": reconciled_articles,
            "visual_assets": reconciled_visuals,
            "standalone_contents": updated_standalones,
        }
    )
    updated_page = normalize_page_ocr_text(updated_page)
    updated_page._usage = total_usage
    updated_page._usage_by_model = {model_id: total_usage}
    updated_page._crop_stage2_applied = True

    out_path = staging_dir / "stage2b_page_result.json"
    await asyncio.to_thread(
        out_path.write_text,
        updated_page.model_dump_json(indent=2),
        "utf-8",
    )
    return updated_page, total_usage
