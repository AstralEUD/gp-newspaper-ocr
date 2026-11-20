import argparse
import asyncio
import sys
from pathlib import Path

# src 디렉토리를 sys.path에 추가하여 패키지 임포트 보장
_src_dir = str(Path(__file__).resolve().parent.parent)
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

from gp_newspaper_ocr.config import DEFAULT_LOCAL_LLM_MODEL, settings
from gp_newspaper_ocr.orchestrator.db import CheckpointDatabase
from gp_newspaper_ocr.orchestrator.scanner import scan_and_analyze_directory
from gp_newspaper_ocr.orchestrator.batch_runner import BatchOrchestrator
from gp_newspaper_ocr.orchestrator.continuity import find_and_merge_continued_articles
from gp_newspaper_ocr.engine.gemini_client import GeminiVisionEngine
from gp_newspaper_ocr.extractor.image_utils import create_page_zip
from gp_newspaper_ocr.exporter.cms_exporter import export_dataset_cms_bundle
from gp_newspaper_ocr.exporter.ndsoft_exporter import export_ndsoft_bundle
from gp_newspaper_ocr.exporter.catalog import generate_archive_catalog
from gp_newspaper_ocr.exporter.static_site_generator import generate_static_archive_website
from gp_newspaper_ocr.search.search_engine import ArticleSearchEngine
from gp_newspaper_ocr.orchestrator.auditor import audit_archive_issues
from gp_newspaper_ocr.analytics.wordcloud_generator import (
    COLOR_PALETTES,
    WordCloudConfig,
    generate_wordcloud_from_output_dir,
)


if sys.platform == "win32":
    try:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8")
        if hasattr(sys.stderr, "reconfigure"):
            sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass


def main():
    parser = argparse.ArgumentParser(
        description="Newspaper OCR & Multimodal Asset Extraction Pipeline CLI"
    )
    subparsers = parser.add_subparsers(dest="command", help="명령어 선택")

    # scan 명령어
    scan_parser = subparsers.add_parser("scan", help="입력 디렉토리의 신문 이미지 파일 색인")
    scan_parser.add_argument("--dir", type=str, default=str(settings.dataset_input_dir), help="입력 폴더 경로")

    # serve 명령어 (로컬 GPU LLM + Streamlit 동시 기동)
    serve_parser = subparsers.add_parser(
        "serve", help="로컬 GPU LLM(Ollama) 서버와 Streamlit UI를 함께 기동·감시"
    )
    serve_parser.add_argument("--no-llm", action="store_true", help="로컬 LLM 없이 Streamlit만 기동")
    serve_parser.add_argument(
        "--profile",
        type=str,
        default="balanced",
        choices=["balanced", "safe"],
        help="VRAM 프로파일 (balanced: 컨텍스트 12288/병렬 2, safe: 8192/1, 기본: balanced)",
    )
    serve_parser.add_argument("--port", type=int, default=8501, help="Streamlit 포트 (기본: 8501)")
    serve_parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_LOCAL_LLM_MODEL,
        help=f"로컬 LLM 모델명 (접두사 ollama/ 필수, 기본: {DEFAULT_LOCAL_LLM_MODEL})",
    )

    # run 명령어
    run_parser = subparsers.add_parser("run", help="배치 추출 파이프라인 실행")
    run_parser.add_argument("--limit", type=int, default=None, help="처리할 최대 지면 수")
    run_parser.add_argument("--workers", type=int, default=settings.max_concurrent_workers, help="동시 실행 워커 수")
    run_parser.add_argument(
        "--model",
        type=str,
        default=settings.default_model,
        help=f"1차 VLM/OCR 모델 이름 (기본: {settings.default_model})",
    )
    run_parser.add_argument(
        "--verifier-model",
        type=str,
        default=settings.verifier_model,
        help=f"2차 텍스트 교열 모델 (기본: {settings.verifier_model}, 무료: k-exaone_v2.5, 로컬 GPU: {DEFAULT_LOCAL_LLM_MODEL})",
    )
    run_parser.add_argument(
        "--reocr-mode",
        type=str,
        default=settings.reocr_mode,
        choices=["adaptive", "defect_only", "all", "off"],
        help=f"1.5차 정밀 크롭 재독해 모드 (기본: {settings.reocr_mode})",
    )
    run_parser.add_argument(
        "--reocr-model",
        type=str,
        default=settings.reocr_model,
        help=f"1.5차 정밀 크롭 재독해 모델 (기본: {settings.reocr_model})",
    )
    run_parser.add_argument(
        "--thinking-level",
        type=str,
        default=settings.vlm_thinking_level,
        choices=["off", "low", "medium", "high", "xhigh"],
        help=f"Gemini 4 추론 강도 (기본: {settings.vlm_thinking_level})",
    )
    run_parser.add_argument(
        "--media-resolution",
        type=str,
        default=settings.vlm_media_resolution,
        choices=["low", "medium", "high", "ultra_high"],
        help=f"VLM 이미지 입력 해상도 (기본: {settings.vlm_media_resolution})",
    )
    run_parser.add_argument(
        "--exaone-effort",
        type=str,
        default=settings.exaone_reasoning_effort,
        choices=["low", "high", "max"],
        help=f"K-EXAONE 2.5 추론 강도 (기본: {settings.exaone_reasoning_effort})",
    )
    run_parser.add_argument("--no-verify", action="store_true", help="2차 AI 텍스트 교열 비활성화 (1차+1.5차 OCR만 수행)")
    run_parser.add_argument("--mock", action="store_true", help="오프라인 모의 시뮬레이션 모드로 실행")

    # stats 명령어
    subparsers.add_parser("stats", help="현재 데이터베이스 처리 상태 통계 출력")

    # reset-failed 명령어
    subparsers.add_parser("reset-failed", help="실패한 작업 대기 상태로 재설정")

    # reset-stuck 명령어
    subparsers.add_parser("reset-stuck", help="비정상 종료로 processing에 멈춘 작업 대기 상태로 복구")

    # merge-stories 명령어
    subparsers.add_parser("merge-stories", help="지면 간 연결 기사(1면 -> 3면 등) 자동 검색 및 병합")

    # zip-all 명령어
    subparsers.add_parser("zip-all", help="모든 산출물 지면 폴더를 ZIP 파일로 일괄 압축")

    # export-cms 명령어
    subparsers.add_parser("export-cms", help="전체 지면의 기사를 웹 CMS 업로드용 단일 번들 JSON으로 일괄 취합")

    # export-ndsoft 명령어
    ndsoft_parser = subparsers.add_parser(
        "export-ndsoft",
        help="ND소프트 언론사 홈페이지 CMS 일괄 업로드용 패키지(CSV·사진·미리보기 HTML·ZIP) 생성",
    )
    ndsoft_parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="ND소프트 이관 패키지 출력 폴더 (기본: output_dataset/ndsoft_export)",
    )
    ndsoft_parser.add_argument(
        "--media-prefix",
        type=str,
        default="images/",
        help="본문 HTML 및 CSV 대표이미지 경로 접두사 (기본: images/)",
    )
    ndsoft_parser.add_argument(
        "--encoding",
        type=str,
        choices=["utf-8-sig", "cp949"],
        default="utf-8-sig",
        help="CSV 인코딩 (기본: utf-8-sig, 구형 엑셀/시스템용: cp949)",
    )
    ndsoft_parser.add_argument(
        "--completed-only",
        action="store_true",
        help="DB 상태가 completed인 지면만 내보내기 (기본: 검수필요 지면 포함 전체)",
    )
    ndsoft_parser.add_argument(
        "--no-source-footer",
        action="store_true",
        help="기사 본문 하단 [출전] 표기 문구 생략",
    )
    ndsoft_parser.add_argument(
        "--zip",
        action="store_true",
        help="ndsoft_export_bundle.zip 통합 압축 파일 함께 생성",
    )

    # catalog 명령어
    subparsers.add_parser("catalog", help="전체 기사 종합 색인 CSV 및 JSON 카탈로그 생성")

    # index-search 명령어
    subparsers.add_parser("index-search", help="SQLite FTS5 전문 검색 색인 재구축")

    # audit 명령어
    subparsers.add_parser("audit", help="호수별 지면 완결성 및 누락/불일치 정밀 감사")

    # dedup 명령어
    subparsers.add_parser("dedup", help="작업 큐(DB) 내 중복 등록 지면 자동 탐지 및 정리")

    # build-site 명령어
    site_parser = subparsers.add_parser("build-site", help="독립형 정적 웹 아카이브 사이트 빌드")
    site_parser.add_argument(
        "--title",
        type=str,
        default="국립경국대학교 신문사 디지털 아카이브",
        help="정적 웹사이트 제목",
    )
    site_parser.add_argument(
        "--out",
        type=str,
        default=str(settings.dataset_output_dir / "static_web_archive"),
        help="정적 사이트 출력 폴더 경로",
    )

    # wordcloud 명령어
    wc_parser = subparsers.add_parser("wordcloud", help="논문·연구용 정밀 워드클라우드 및 코퍼스 통계 패키지 생성")
    wc_parser.add_argument(
        "--out",
        type=str,
        default=str(settings.dataset_output_dir / "wordcloud_output"),
        help="결과물 저장 폴더 경로",
    )
    wc_parser.add_argument(
        "--weighting",
        type=str,
        default="tfidf",
        choices=["tf", "df", "tfidf", "log_odds"],
        help="통계 가중치 방식 (기본: tfidf)",
    )
    wc_parser.add_argument(
        "--hanja-mode",
        type=str,
        default="hangul_unified",
        choices=["hangul_unified", "keep_paired", "hanja_only", "hangul_only_drop_hanja"],
        help="한자·한글 병기 처리 모드 (기본: hangul_unified)",
    )
    wc_parser.add_argument("--date-from", type=str, default=None, help="시작일 필터 (YYYY-MM-DD)")
    wc_parser.add_argument("--date-to", type=str, default=None, help="종료일 필터 (YYYY-MM-DD)")
    wc_parser.add_argument("--category", type=str, nargs="*", default=[], help="대상 기사 분류 필터")
    wc_parser.add_argument(
        "--qa-status",
        type=str,
        default="all",
        choices=["all", "completed_only", "completed_and_review"],
        help="QA 검수 상태 필터",
    )
    wc_parser.add_argument(
        "--ngram",
        type=str,
        default="unigram",
        choices=["unigram", "bigram", "unigram_bigram"],
        help="N-gram 단위 (기본: unigram)",
    )
    wc_parser.add_argument("--max-words", type=int, default=100, help="최대 표시 단어 수")
    wc_parser.add_argument("--min-tf", type=int, default=2, help="최소 총 출현 빈도")
    wc_parser.add_argument("--min-df", type=int, default=1, help="최소 문서 수")
    wc_parser.add_argument("--max-df-ratio", type=float, default=0.85, help="최대 문서 비율 (0.05~1.0)")
    wc_parser.add_argument("--dpi", type=int, default=300, help="PNG 출력 DPI (150/300/600)")
    wc_parser.add_argument(
        "--palette",
        type=str,
        default="academic_navy",
        choices=list(COLOR_PALETTES.keys()),
        help="학술 컬러 팔레트",
    )
    wc_parser.add_argument(
        "--mask-shape",
        type=str,
        default="rectangle",
        choices=["rectangle", "ellipse", "rounded_rect", "diamond"],
        help="캔버스 마스크 모양",
    )
    wc_parser.add_argument("--seed", type=int, default=42, help="재현성 random seed")
    wc_parser.add_argument("--stopwords", type=str, nargs="*", default=[], help="추가 사용자 불용어")
    wc_parser.add_argument("--bundle", action="store_true", help="논문 제출용 통합 ZIP 패키지 추가 생성")

    # detect-layout 명령어 (로컬 GPU DocLayout-YOLO ONNX 단독 테스트)
    dl_parser = subparsers.add_parser("detect-layout", help="로컬 GPU로 신문 지면 레이아웃 영역(사진/제목/표/캡션) 즉시 검출")
    dl_parser.add_argument("input", type=str, help="대상 이미지 또는 PDF 파일 경로")
    dl_parser.add_argument("--page", type=int, default=1, help="PDF 입력 시 분석할 페이지 번호 (1부터 시작)")
    dl_parser.add_argument("--conf", type=float, default=settings.local_layout_conf, help="신뢰도 임계값 (기본: 0.30)")
    dl_parser.add_argument("--overlay-out", type=str, default=None, help="검출 박스 오버레이 이미지 저장 경로")

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(0)

    if args.command == "serve":
        from gp_newspaper_ocr.launcher import run_serve

        sys.exit(run_serve(model=args.model, profile=args.profile, port=args.port, no_llm=args.no_llm))

    if args.command == "detect-layout":
        import json
        from PIL import Image, ImageOps
        from gp_newspaper_ocr.engine.local_layout import (
            get_local_layout_detector,
            render_local_layout_overlay,
        )

        inp = Path(args.input)
        if not inp.exists():
            print(f"[오류] 입력 파일을 찾을 수 없습니다: {inp}")
            sys.exit(1)
        if inp.suffix.lower() == ".pdf":
            import pypdfium2 as pdfium

            doc = pdfium.PdfDocument(str(inp))
            p_idx = max(0, min(len(doc) - 1, int(args.page) - 1))
            pil_img = doc[p_idx].render(scale=max(1.0, settings.pdf_render_dpi / 72.0)).to_pil().convert("RGB")
            doc.close()
        else:
            pil_img = ImageOps.exif_transpose(Image.open(inp)).convert("RGB")

        detector = get_local_layout_detector(auto_download=True)
        res = detector.detect(pil_img, conf_threshold=args.conf)
        payload = {
            "provider": res.provider,
            "inference_ms": res.inference_ms,
            "summary_counts": res.summary_counts,
            "detections": [
                {"label": d.label, "confidence": d.confidence, "box": d.box}
                for d in res.detections
            ],
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        if args.overlay_out and res.ok:
            ov = render_local_layout_overlay(pil_img, res)
            out_p = Path(args.overlay_out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            ov.save(out_p, quality=90)
            print(f"[오버레이 저장] {out_p}")
        return

    settings.ensure_directories()
    db = CheckpointDatabase(settings.checkpoint_db_path)

    if args.command == "scan":
        target_dir = Path(args.dir)
        summary = scan_and_analyze_directory(target_dir, db=db)
        new_paths = [Path(item.file_path) for item in summary.new_files]
        added = db.register_files(new_paths, auto_dedup=True) if new_paths else 0
        print(
            f"[정밀 스캔 완료] 폴더 '{target_dir}': 전체 {summary.total_files_count}건 발견 "
            f"(PDF {summary.pdf_files_count}건) | 신규 {summary.new_files_count}건 | "
            f"기존 등록 {summary.registered_files_count}건 | 중복 차단 {summary.duplicate_files_count}건 "
            f"-> DB 신규 등록 {added}건"
        )

    elif args.command == "stats":
        stats = db.get_stats()
        usage = db.get_usage_summary()
        cost_info = db.estimate_usage_cost(
            settings.price_input_per_1m,
            settings.price_output_per_1m,
            usage_summary=usage,
        )
        print("\n================== 배치 작업 통계 ==================")
        print(f"총 등록 파일 수: {stats['total']}")
        print(f"완료 (Completed): {stats['completed']}")
        print(f"검수필요 (Review): {stats.get('needs_review', 0)}")
        print(f"대기 (Pending):   {stats['pending']}")
        print(f"처리중 (Running): {stats['processing']}")
        print(f"실패 (Failed):    {stats['failed']}")
        print("------------------ API 토큰 사용량 -----------------")
        print(f"누적 프롬프트 토큰 : {usage.get('prompt_tokens', 0):,} tokens")
        print(f"누적 생성 토큰     : {usage.get('output_tokens', 0):,} tokens")
        print(f"누적 총합 토큰     : {usage.get('total_tokens', 0):,} tokens")
        print(f"지면당 평균 토큰   : {usage.get('avg_total_tokens_per_page', 0):.0f} tokens/page")
        by_model = usage.get("by_model") or {}
        if by_model:
            print("------------------- 모델별 사용량 ------------------")
            for m_name, m_val in by_model.items():
                print(
                    f" - {m_name}: {m_val.get('calls', 0)} calls | "
                    f"{m_val.get('total_tokens', 0):,} tokens "
                    f"(in={m_val.get('prompt_tokens', 0):,}, out={m_val.get('output_tokens', 0):,})"
                )
        if settings.price_input_per_1m > 0 or settings.price_output_per_1m > 0:
            print("-------------------- 예상 API 비용 -----------------")
            print(f"무료 모델 토큰     : {cost_info['free_tokens']:,} tokens (EXAONE/Local/Mock)")
            print(
                f"예상 총 청구 비용  : ${cost_info['total_cost_usd']:.6f} USD "
                f"(입력 ${cost_info['input_cost_usd']:.6f} + 출력 ${cost_info['output_cost_usd']:.6f})"
            )
        print("===================================================\n")

    elif args.command == "audit":
        print(f"[아카이브 감사] {settings.dataset_output_dir} 호수별 완결성 검사 중...\n")
        reports = audit_archive_issues(settings.dataset_output_dir)
        if not reports:
            print("[안내] 산출물 디렉토리에 아직 분석된 지면이 없습니다.")
        else:
            print(f"총 {len(reports)}개 호수 감사 결과:")
            for r in reports:
                status_icon = "✅" if r.is_complete else "⚠️"
                print(f" {status_icon} [{r.issue_identifier}] 발견 면수: {r.pages_list} (총 {r.total_pages_found}면, 기사 {r.total_articles}개)")
                if r.missing_pages:
                    print(f"    ❌ 빠진 면: {r.missing_pages}")
                if r.has_date_mismatch:
                    print(f"    ⚠️ 날짜 불일치: {r.date_mismatches}")
                for w in r.warnings:
                    print(f"    - 경고: {w}")
            print("\n[감사 완료]")

    elif args.command == "reset-failed":
        count = db.reset_failed_tasks()
        print(f"[재설정 완료] 실패했던 {count}건의 작업이 다시 대기(pending) 상태로 전환되었습니다.")

    elif args.command == "reset-stuck":
        count = db.reset_stuck_processing()
        print(f"[복구 완료] processing 상태에 멈춰 있던 {count}건의 작업이 대기(pending) 상태로 전환되었습니다.")

    elif args.command == "dedup":
        res = db.deduplicate_tasks()
        print(f"[중복 제거 완료] 총 {res['deleted_count']}건의 중복 대기 작업이 정리되었습니다.")


    elif args.command == "merge-stories":
        print("[연계 기사 병합] output_dataset 디렉토리 검색 중...")
        merged_list = find_and_merge_continued_articles(settings.dataset_output_dir)
        print(f"[완료] 총 {len(merged_list)}건의 지면 간 연계 기사가 병합되었습니다.")
        for item in merged_list:
            print(f" - [{item['from_page']}면 -> {item['to_page']}면] {item['headline']} -> {item['file_path']}")

    elif args.command == "zip-all":
        subdirs = [
            p
            for p in settings.dataset_output_dir.iterdir()
            if p.is_dir() and (p / "page_meta.json").is_file() and not p.name.startswith("_")
        ]
        print(f"[ZIP 압축 시작] 대상 지면 폴더: {len(subdirs)}개")
        for sd in subdirs:
            zip_p = create_page_zip(sd)
            print(f" - 생성됨: {zip_p.name} ({zip_p.stat().st_size / 1024:.1f} KB)")
        print("[ZIP 일괄 압축 완료]")

    elif args.command == "export-cms":
        print(f"[CMS 번들 생성] {settings.dataset_output_dir} 기사 취합 중...")
        bundle_p = export_dataset_cms_bundle(settings.dataset_output_dir)
        print(f"[CMS 번들 완료] 저장 위치: {bundle_p}")

    elif args.command == "export-ndsoft":
        target_out = Path(args.out) if args.out else None
        print(f"[ND소프트 CMS 이관 패키지 생성] 원본: {settings.dataset_output_dir}")
        res = export_ndsoft_bundle(
            settings.dataset_output_dir,
            out_dir=target_out,
            media_url_prefix=args.media_prefix,
            encoding=args.encoding,
            completed_only=bool(args.completed_only),
            include_source_footer=(not args.no_source_footer),
            create_zip=bool(args.zip),
        )
        print(
            f"[ND소프트 이관 패키지 완료] 지면 {res['page_count']}개 · "
            f"기사 {res['article_count']}건 · 사진 {res['image_count']}개"
        )
        print(f" - 출력 폴더 : {res['out_dir']}")
        print(f" - 기사 CSV  : {res['csv_path']}")
        print(f" - 미디어 CSV: {res['media_manifest_path']}")
        print(f" - 미리보기  : {res['preview_html_path']}")
        if res.get("zip_path"):
            print(f" - 통합 ZIP  : {res['zip_path']}")

    elif args.command == "catalog":
        print(f"[카탈로그 생성] {settings.dataset_output_dir} 기사 종합 색인 중...")
        csv_p, json_p = generate_archive_catalog(settings.dataset_output_dir)
        print(f"[카탈로그 완료] CSV: {csv_p.name}, JSON: {json_p.name}")

    elif args.command == "index-search":
        print(f"[검색 색인 갱신] SQLite FTS5 인덱싱 시작...")
        search_engine = ArticleSearchEngine(settings.checkpoint_db_path)
        cnt = search_engine.index_all_output_pages(settings.dataset_output_dir)
        print(f"[검색 색인 완료] 총 {cnt}건의 기사가 FTS5 데이터베이스에 색인되었습니다.")

    elif args.command == "run":
        mock_mode = args.mock or (not settings.gemini_api_key)
        model_to_use = "mock" if mock_mode else args.model

        if not settings.gemini_api_key and not args.mock:
            print("[안내] GEMINI_API_KEY가 없어 모의(Mock) 시뮬레이션 모드로 실행합니다.")

        engine = GeminiVisionEngine(
            api_key="MOCK" if mock_mode else settings.gemini_api_key,
            model_name=model_to_use,
            mock_mode=mock_mode,
            thinking_level=args.thinking_level,
            media_resolution=args.media_resolution,
            reocr_model=args.reocr_model,
        )
        eff_verify = bool(settings.enable_ai_verification) and (not bool(args.no_verify))
        orchestrator = BatchOrchestrator(
            db=db,
            engine=engine,
            max_workers=args.workers,
            enable_ai_verification=eff_verify,
            verifier_model=args.verifier_model,
            reocr_mode=args.reocr_mode,
            exaone_reasoning_effort=args.exaone_effort,
        )

        print(
            f"[배치 시작] 1차 VLM: {model_to_use} (thinking={args.thinking_level}, res={args.media_resolution}) "
            f"| 1.5차 ReOCR: {args.reocr_mode} ({args.reocr_model}) | 2차 교열: {args.verifier_model if eff_verify else 'OFF'} (effort={args.exaone_effort}) | 워커: {args.workers}"
        )
        asyncio.run(orchestrator.run_batch(limit=args.limit))
        print("[배치 완료]")

    elif args.command == "build-site":
        out_dir = generate_static_archive_website(
            settings.dataset_output_dir,
            export_target_dir=Path(args.out),
            site_title=args.title,
        )
        print(f"[정적 웹 아카이브 빌드 완료] 저장 위치: {out_dir / 'index.html'}")

    elif args.command == "wordcloud":
        cfg = WordCloudConfig(
            date_from=args.date_from,
            date_to=args.date_to,
            categories=list(args.category or []),
            qa_status_filter=args.qa_status,
            ngram_mode=args.ngram,
            hanja_mode=args.hanja_mode,
            weighting=args.weighting,
            max_words=args.max_words,
            min_tf=args.min_tf,
            min_df=args.min_df,
            max_df_ratio=args.max_df_ratio,
            dpi=args.dpi,
            color_palette=args.palette,
            mask_shape=args.mask_shape,
            random_seed=args.seed,
            custom_stopwords=list(args.stopwords or []),
        )
        res = generate_wordcloud_from_output_dir(settings.dataset_output_dir, cfg, db=db)
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"wordcloud_{cfg.dpi}dpi.png").write_bytes(res.png_bytes)
        (out_dir / "wordcloud_vector.svg").write_text(res.svg_content, encoding="utf-8")
        (out_dir / "word_frequencies.csv").write_bytes(res.to_csv_bytes())
        (out_dir / "reproducibility_config.json").write_text(res.to_reproducibility_json(), encoding="utf-8")
        (out_dir / "methodology_note.txt").write_text(res.methodology_note_ko, encoding="utf-8-sig")
        if args.bundle:
            (out_dir / "wordcloud_publication_bundle.zip").write_bytes(res.export_publication_zip())
        print(
            f"[워드클라우드 생성 완료] 대상 문서 {res.corpus_summary['filtered_docs']}건 | "
            f"핵심어 {len(res.term_stats)}개 | 출력: {out_dir}"
        )


if __name__ == "__main__":
    main()
