import argparse
import asyncio
import sys
from pathlib import Path

# src 디렉토리를 sys.path에 추가하여 패키지 임포트 보장
_src_dir = str(Path(__file__).resolve().parent.parent)
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

from gp_newspaper_ocr.config import settings
from gp_newspaper_ocr.orchestrator.db import CheckpointDatabase
from gp_newspaper_ocr.orchestrator.batch_runner import BatchOrchestrator
from gp_newspaper_ocr.orchestrator.continuity import find_and_merge_continued_articles
from gp_newspaper_ocr.engine.gemini_client import GeminiVisionEngine
from gp_newspaper_ocr.extractor.image_utils import create_page_zip
from gp_newspaper_ocr.exporter.cms_exporter import export_dataset_cms_bundle
from gp_newspaper_ocr.exporter.catalog import generate_archive_catalog
from gp_newspaper_ocr.search.search_engine import ArticleSearchEngine
from gp_newspaper_ocr.orchestrator.auditor import audit_archive_issues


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

    # run 명령어
    run_parser = subparsers.add_parser("run", help="배치 추출 파이프라인 실행")
    run_parser.add_argument("--limit", type=int, default=None, help="처리할 최대 지면 수")
    run_parser.add_argument("--workers", type=int, default=settings.max_concurrent_workers, help="동시 실행 워커 수")
    run_parser.add_argument("--model", type=str, default="gemini-3.8-flash", help="사용할 Gemini 모델 이름 (기본: gemini-3.8-flash)")
    run_parser.add_argument("--mock", action="store_true", help="오프라인 모의 시뮬레이션 모드로 실행")

    # stats 명령어
    subparsers.add_parser("stats", help="현재 데이터베이스 처리 상태 통계 출력")

    # reset-failed 명령어
    subparsers.add_parser("reset-failed", help="실패한 작업 대기 상태로 재설정")

    # merge-stories 명령어
    subparsers.add_parser("merge-stories", help="지면 간 연결 기사(1면 -> 3면 등) 자동 검색 및 병합")

    # zip-all 명령어
    subparsers.add_parser("zip-all", help="모든 산출물 지면 폴더를 ZIP 파일로 일괄 압축")

    # export-cms 명령어
    subparsers.add_parser("export-cms", help="전체 지면의 기사를 웹 CMS 업로드용 단일 번들 JSON으로 일괄 취합")

    # catalog 명령어
    subparsers.add_parser("catalog", help="전체 기사 종합 색인 CSV 및 JSON 카탈로그 생성")

    # index-search 명령어
    subparsers.add_parser("index-search", help="SQLite FTS5 전문 검색 색인 재구축")

    # audit 명령어
    subparsers.add_parser("audit", help="호수별 지면 완결성 및 누락/불일치 정밀 감사")

    # dedup 명령어
    subparsers.add_parser("dedup", help="작업 큐(DB) 내 중복 등록 지면 자동 탐지 및 정리")

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(0)

    settings.ensure_directories()
    db = CheckpointDatabase(settings.checkpoint_db_path)

    if args.command == "scan":
        target_dir = Path(args.dir)
        valid_exts = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".pdf"}
        files = [p for p in target_dir.rglob("*") if p.suffix.lower() in valid_exts and p.is_file()]
        added = db.register_files(files)
        print(f"[색인 완료] 폴더 '{target_dir}'에서 {len(files)}개 파일 발견, 신규 등록 {added}건.")

    elif args.command == "stats":
        stats = db.get_stats()
        usage = db.get_usage_summary()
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
        subdirs = [p for p in settings.dataset_output_dir.glob("*") if p.is_dir() and p.name != "merged_stories"]
        print(f"[ZIP 압축 시작] 대상 지면 폴더: {len(subdirs)}개")
        for sd in subdirs:
            zip_p = create_page_zip(sd)
            print(f" - 생성됨: {zip_p.name} ({zip_p.stat().st_size / 1024:.1f} KB)")
        print("[ZIP 일괄 압축 완료]")

    elif args.command == "export-cms":
        print(f"[CMS 번들 생성] {settings.dataset_output_dir} 기사 취합 중...")
        bundle_p = export_dataset_cms_bundle(settings.dataset_output_dir)
        print(f"[CMS 번들 완료] 저장 위치: {bundle_p}")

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
        )
        orchestrator = BatchOrchestrator(
            db=db,
            engine=engine,
            max_workers=args.workers,
        )

        print(f"[배치 시작] 모델: {model_to_use}, 워커 수: {args.workers}, Limit: {args.limit}")
        asyncio.run(orchestrator.run_batch(limit=args.limit))
        print("[배치 완료]")


if __name__ == "__main__":
    main()
