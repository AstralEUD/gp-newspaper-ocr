import argparse
import asyncio
import sys
from pathlib import Path

# src 디렉토리를 sys.path에 추가하여 패키지 임포트 보장
_src_dir = str(Path(__file__).resolve().parent.parent)
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

from gp_newspaper_ocr.config import (
    DEFAULT_LOCAL_LLM_MODEL,
    V2_PHASE_CHOICES,
    V2_PROFILES,
    V2_PROVIDERS,
    has_vlm_credentials,
    is_openrouter_model,
    settings,
)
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

    # detect-layout 명령어 (v2 PP-DocLayoutV4 단독 검출)
    detect_parser = subparsers.add_parser(
        "detect-layout",
        help="v2 PP-DocLayoutV4 레이아웃 단독 검출 및 오버레이/JSON 저장",
    )
    detect_parser.add_argument("input", type=str, help="입력 이미지 또는 PDF/TIFF 경로")
    detect_parser.add_argument(
        "--overlay-out",
        type=str,
        default="layout_debug.jpg",
        help="검출 결과 오버레이 이미지 저장 경로 (기본: layout_debug.jpg)",
    )
    detect_parser.add_argument("--json-out", type=str, default=None, help="검출 원본 JSON 저장 경로")
    detect_parser.add_argument("--model", type=str, default=None, help="레이아웃 모델 ID (기본: PP-DocLayoutV4)")
    detect_parser.add_argument("--threshold", type=float, default=0.30, help="검출 신뢰도 임계값")
    detect_parser.add_argument("--mock", action="store_true", help="모델 로드 없이 괘선 폴백 검출기만 사용")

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
    run_parser.add_argument(
        "--pipeline",
        type=str,
        default="v1",
        choices=["v1", "v2"],
        help="파이프라인 버전 선택 (기본: v1, v2 지정 시 v2 순차 배치로 위임)",
    )

    # run-v2 명령어 (2x H100 순차 모델 교체 v2 배치 파이프라인)
    run_v2_parser = subparsers.add_parser(
        "run-v2",
        help="v2 원격 GPU 클러스터(2x H100) 순차 모델 교체 파이프라인 실행",
    )
    run_v2_parser.add_argument(
        "--profile",
        type=str,
        default=settings.v2_profile,
        choices=V2_PROFILES,
        help=f"v2 모델 프로파일 (기본: {settings.v2_profile})",
    )
    run_v2_parser.add_argument(
        "--phase",
        type=str,
        default="all",
        choices=V2_PHASE_CHOICES,
        help="실행할 순차 단계 (all, 1a, 1b, 2a, 2b, 3, 기본: all)",
    )
    run_v2_parser.add_argument(
        "--provider",
        type=str,
        default=settings.v2_provider,
        choices=V2_PROVIDERS,
        help=f"GPU 클라우드 공급자 (기본: {settings.v2_provider})",
    )
    run_v2_parser.add_argument(
        "--endpoints",
        type=str,
        default=settings.v2_vllm_endpoints,
        help="쉼표로 구분된 vLLM OpenAI 호환 엔드포인트 목록",
    )
    run_v2_parser.add_argument("--limit", type=int, default=None, help="단계별 처리할 최대 지면 수")
    auto_stop_group = run_v2_parser.add_mutually_exclusive_group()
    auto_stop_group.add_argument(
        "--auto-stop",
        dest="auto_stop",
        action="store_true",
        default=None,
        help="배치 완료 후 원격 GPU 인스턴스 자동 중지",
    )
    auto_stop_group.add_argument(
        "--no-auto-stop",
        dest="auto_stop",
        action="store_false",
        help="배치 완료 후 원격 GPU 인스턴스 유지",
    )
    run_v2_parser.add_argument(
        "--commercial",
        action="store_true",
        default=False,
        help="상업적 라이선스 모드 활성화 (EXAONE -> HyperCLOVAX 자동 교체)",
    )
    run_v2_parser.add_argument("--mock", action="store_true", help="GPU 없이 오프라인 모의 시뮬레이션 모드로 실행")
    run_v2_parser.add_argument(
        "--real-stage1a",
        action="store_true",
        help="모의 모드에서도 Stage 1-A 실제 CV/레이아웃 검출기 실행",
    )
    run_v2_parser.add_argument(
        "--external-vllm",
        action="store_true",
        help="이미 기동된 외부 vLLM 엔드포인트 사용 (서브프로세스 미생성)",
    )

    # v2-sync 명령어 (원격 GPU 데이터 동기화 · 사전 점검 · 상태 · 중지)
    sync_parser = subparsers.add_parser(
        "v2-sync",
        help="원격 GPU 클러스터 데이터 동기화(push/pull) · 상태 조회 · 사전 점검 · 인스턴스 중지",
    )
    sync_parser.add_argument(
        "action",
        choices=["push", "pull", "status", "preflight", "stop-pod"],
        help="수행할 원격 제어/동기화 동작",
    )
    sync_parser.add_argument(
        "--provider",
        type=str,
        default=settings.v2_provider,
        choices=V2_PROVIDERS,
        help=f"GPU 클라우드 공급자 (기본: {settings.v2_provider})",
    )
    sync_parser.add_argument("--host", type=str, default=settings.v2_remote_host, help="원격 SSH 호스트/IP")
    sync_parser.add_argument("--port", type=int, default=settings.v2_remote_port, help="원격 SSH 포트")
    sync_parser.add_argument("--user", type=str, default=settings.v2_remote_user, help="원격 SSH 사용자")
    sync_parser.add_argument("--ssh-key", type=str, default=settings.v2_remote_ssh_key, help="SSH 개인키 경로")
    sync_parser.add_argument(
        "--remote-dir",
        type=str,
        default=None,
        help=f"원격 워크스페이스 디렉토리 (기본: {settings.v2_remote_workspace_dir})",
    )
    sync_parser.add_argument(
        "--mirror-dir",
        type=str,
        default=None,
        help="로컬 미러 동기화 디렉토리 (오프라인/테스트용)",
    )
    sync_parser.add_argument(
        "--colab-session",
        type=str,
        default=settings.v2_colab_session,
        help="Google Colab CLI 세션 이름 (`google-colab-cli` 원격 제어 시 사용)",
    )
    sync_parser.add_argument("--dry-run", action="store_true", help="실제 전송·중지 없이 계획만 확인")
    sync_parser.add_argument(
        "--cleanup-staging",
        action="store_true",
        help="완료된 지면의 중간 크롭(.v2_staging/*/crops) 정리",
    )

    # colab-info 명령어 (Google Colab 런타임 GPU · 추천 프로파일 · CCU 예산 진단)
    colab_parser = subparsers.add_parser(
        "colab-info",
        help="Google Colab 단일 GPU 사양 감지, 권장 v2 프로파일 및 200 CCU 예산 추정 출력",
    )
    colab_parser.add_argument(
        "--ccu",
        type=float,
        default=200.0,
        help="월간 Colab Compute Units 예산 (기본: Google AI Pro 기준 200 CCU)",
    )
    colab_parser.add_argument("--json", action="store_true", help="JSON 형식으로 출력")

    # colab-launch 명령어 (google-colab-cli로 로컬 터미널에서 원격 Colab GPU 런타임 생성·실행·동기화·자동 종료)
    colab_launch_parser = subparsers.add_parser(
        "colab-launch",
        help="google-colab-cli로 원격 Colab GPU 런타임을 생성하고 v2 파이프라인 실행 후 자동 종료",
    )
    colab_launch_parser.add_argument(
        "--session",
        type=str,
        default=settings.v2_colab_session or "gp-ocr",
        help="google-colab-cli 세션 이름 (기본: COLAB_SESSION_NAME 또는 'gp-ocr')",
    )
    colab_launch_parser.add_argument(
        "--gpu",
        type=str,
        default=settings.v2_colab_gpu or "L4",
        help="요청할 Colab GPU 유형 (예: T4, L4, A100, H100 — 기본: L4)",
    )
    colab_launch_parser.add_argument(
        "--profile",
        type=str,
        default="v2-colab-auto",
        choices=V2_PROFILES,
        help="원격 Colab에서 실행할 v2 프로파일 (기본: v2-colab-auto)",
    )
    colab_launch_parser.add_argument(
        "--phase",
        type=str,
        default="all",
        choices=V2_PHASE_CHOICES,
        help="실행할 v2 단계 (기본: all)",
    )
    colab_launch_parser.add_argument("--limit", type=int, default=None, help="최대 처리 지면 수")
    colab_launch_parser.add_argument(
        "--repo-url",
        type=str,
        default="https://github.com/AstralEUD/gp-newspaper-ocr.git",
        help="원격 Colab VM에 클론할 Git 저장소 URL",
    )
    colab_launch_parser.add_argument(
        "--remote-dir",
        type=str,
        default=None,
        help="원격 Colab 워크스페이스 디렉토리 (기본: /content/drive/MyDrive/gp-newspaper-ocr)",
    )
    colab_launch_parser.add_argument("--high-mem", action="store_true", help="Colab 고메모리 런타임 요청")
    colab_launch_parser.add_argument("--no-drive", action="store_true", help="Google Drive 마운트 생략")
    colab_launch_parser.add_argument("--push", action="store_true", help="실행 전 로컬 입력/DB를 Colab으로 증분 푸시")
    colab_launch_parser.add_argument("--pull", action="store_true", help="실행 후 Colab 산출물/DB를 로컬로 회수")
    colab_launch_parser.add_argument("--commercial", action="store_true", help="상업용 라이선스 검증 모델 모드")
    colab_launch_parser.add_argument("--skip-install", action="store_true", help="원격 의존성 설치 생략")
    colab_launch_parser.add_argument("--reuse-session", action="store_true", help="새 런타임 생성 없이 기존 Colab 세션 재사용")
    colab_launch_parser.add_argument("--keep", action="store_true", help="완료 후 colab stop을 호출하지 않고 세션 유지")
    colab_launch_parser.add_argument("--dry-run", action="store_true", help="실제 실행 없이 실행할 명령만 미리 출력")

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

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(0)

    if args.command == "detect-layout":
        import tempfile
        from PIL import Image
        from gp_newspaper_ocr.importer.pdf_importer import import_newspaper_document
        from gp_newspaper_ocr.v2.config_v2 import PADDLE_LAYOUT_MODEL
        from gp_newspaper_ocr.v2.som_renderer import render_som_overlay
        from gp_newspaper_ocr.v2.stage1_layout import PPDocLayoutV4Detector

        src = Path(args.input)
        if not src.exists():
            print(f"[오류] 입력 파일을 찾을 수 없습니다: {src}", file=sys.stderr)
            sys.exit(2)

        temp_dir = None
        try:
            if src.suffix.lower() in {".pdf", ".tif", ".tiff"}:
                temp_dir = tempfile.TemporaryDirectory()
                page_paths = import_newspaper_document(src, Path(temp_dir.name))
                if not page_paths:
                    print("[오류] 문서에서 지면 이미지를 추출하지 못했습니다.", file=sys.stderr)
                    sys.exit(2)
                target = page_paths[0]
                if len(page_paths) > 1:
                    print(f"[안내] 다중 페이지 문서 중 첫 지면만 검출합니다: {target.name}")
            else:
                target = src

            detector = PPDocLayoutV4Detector(
                model_id=args.model or PADDLE_LAYOUT_MODEL,
                threshold=float(args.threshold),
                mock_mode=bool(args.mock),
            )
            with Image.open(target) as im:
                rgb = im.convert("RGB")
                result = detector.detect(rgb)
                overlay, marks = render_som_overlay(rgb, result, max_dim=2400)
                overlay_path = Path(args.overlay_out)
                overlay_path.parent.mkdir(parents=True, exist_ok=True)
                overlay.save(overlay_path, format="JPEG", quality=88)
                if args.json_out:
                    json_path = Path(args.json_out)
                    json_path.parent.mkdir(parents=True, exist_ok=True)
                    json_path.write_text(result.model_dump_json(indent=2), encoding="utf-8")
                rgb.close()
                overlay.close()

            print(
                f"[레이아웃 검출 완료] 모델={detector.model_id} | 블록 {len(result.blocks)}개 | "
                f"괘선 {len(result.rule_lines.horizontal_lines)}x{len(result.rule_lines.vertical_lines)} | "
                f"SoM 마크 {len(marks)}개"
            )
            print(f" - 오버레이: {Path(args.overlay_out)}")
            if args.json_out:
                print(f" - JSON    : {Path(args.json_out)}")
        finally:
            if temp_dir is not None:
                temp_dir.cleanup()

    elif args.command == "serve":
        from gp_newspaper_ocr.launcher import run_serve

        sys.exit(run_serve(model=args.model, profile=args.profile, port=args.port, no_llm=args.no_llm))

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
        if getattr(args, "pipeline", "v1") == "v2":
            _execute_run_v2(
                db=db,
                profile_name=settings.v2_profile,
                phase="all",
                provider_name=settings.v2_provider,
                endpoints_raw=settings.v2_vllm_endpoints,
                limit=args.limit,
                auto_stop=bool(settings.v2_auto_stop_instance),
                commercial=bool(settings.v2_commercial_license),
                mock_mode=bool(args.mock),
                real_stage1a=False,
                external_vllm=False,
            )
            return

        has_creds = has_vlm_credentials(args.model, settings.gemini_api_key, settings.openrouter_api_key)
        mock_mode = args.mock or (not has_creds)
        model_to_use = "mock" if mock_mode else args.model

        if not has_creds and not args.mock:
            missing_key_name = "OPENROUTER_API_KEY" if is_openrouter_model(args.model) else "GEMINI_API_KEY"
            print(f"[안내] {missing_key_name}가 없어 모의(Mock) 시뮬레이션 모드로 실행합니다.")

        engine = GeminiVisionEngine(
            api_key="MOCK" if mock_mode else settings.gemini_api_key,
            model_name=model_to_use,
            mock_mode=mock_mode,
            thinking_level=args.thinking_level,
            media_resolution=args.media_resolution,
            reocr_model=args.reocr_model,
            openrouter_api_key="MOCK" if mock_mode else settings.openrouter_api_key,
            openrouter_base_url=settings.openrouter_base_url,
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
            openrouter_api_key="MOCK" if mock_mode else settings.openrouter_api_key,
            openrouter_base_url=settings.openrouter_base_url,
        )

        print(
            f"[배치 시작] 1차 VLM: {model_to_use} (thinking={args.thinking_level}, res={args.media_resolution}) "
            f"| 1.5차 ReOCR: {args.reocr_mode} ({args.reocr_model}) | 2차 교열: {args.verifier_model if eff_verify else 'OFF'} (effort={args.exaone_effort}) | 워커: {args.workers}"
        )
        asyncio.run(orchestrator.run_batch(limit=args.limit))
        print("[배치 완료]")

    elif args.command == "run-v2":
        eff_auto_stop = settings.v2_auto_stop_instance if args.auto_stop is None else bool(args.auto_stop)
        eff_commercial = bool(args.commercial) or bool(settings.v2_commercial_license)
        _execute_run_v2(
            db=db,
            profile_name=args.profile,
            phase=args.phase,
            provider_name=args.provider,
            endpoints_raw=args.endpoints,
            limit=args.limit,
            auto_stop=eff_auto_stop,
            commercial=eff_commercial,
            mock_mode=bool(args.mock),
            real_stage1a=bool(args.real_stage1a),
            external_vllm=bool(args.external_vllm),
        )

    elif args.command == "v2-sync":
        _execute_v2_sync(db=db, args=args)

    elif args.command == "colab-info":
        from gp_newspaper_ocr.v2.colab_support import (
            colab_runtime_summary,
            estimate_pages_per_ccu_budget,
        )

        summary = colab_runtime_summary()
        rec_prof = summary.get("recommended_profile")
        if isinstance(rec_prof, str):
            summary["ccu_estimate"] = estimate_pages_per_ccu_budget(rec_prof, float(args.ccu))
        if args.json:
            import json

            print(json.dumps(summary, ensure_ascii=False, indent=2))
        else:
            print(f"[Colab 런타임 여부] {summary.get('is_colab')}")
            gpus = summary.get("gpus") or []
            if gpus:
                for idx, g in enumerate(gpus):
                    print(
                        f" - GPU #{idx}: {g['name']} ({g['vram_gb']} GB, CC={g['compute_cap']}, BF16={g['bf16']})"
                    )
            else:
                print(f" - GPU 미감지: {summary.get('error', 'nvidia-smi 없음')}")
            if rec_prof:
                est = summary.get("ccu_estimate") or {}
                print(f"[권장 v2 프로파일] {rec_prof}")
                print(
                    f"[예산 추정 ({args.ccu:g} CCU)] 약 {est.get('gpu_hours', 0)} GPU시간 / "
                    f"약 {int(est.get('approx_pages', 0))}면 처리 가능 (참고치)"
                )

    elif args.command == "colab-launch":
        _execute_colab_launch(db=db, args=args)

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


def _execute_run_v2(
    *,
    db: CheckpointDatabase,
    profile_name: str,
    phase: str,
    provider_name: str,
    endpoints_raw: str,
    limit: int | None,
    auto_stop: bool,
    commercial: bool,
    mock_mode: bool,
    real_stage1a: bool,
    external_vllm: bool,
) -> None:
    """v2 순차 배치 파이프라인을 초기화하고 실행합니다."""
    from gp_newspaper_ocr.v2.config_v2 import get_v2_profile
    from gp_newspaper_ocr.v2.pipeline_runner import V2SequentialBatchOrchestrator
    from gp_newspaper_ocr.v2.providers import get_cloud_provider

    norm_provider = (provider_name or "runpod").strip().lower()
    if norm_provider == "local":
        workspace_dir: str | None = str(Path.cwd())
    elif norm_provider in {"colab", "google_colab", "google-colab"} and settings.v2_remote_workspace_dir == "/workspace/gp-newspaper-ocr":
        workspace_dir = None
    else:
        workspace_dir = settings.v2_remote_workspace_dir
    provider_kwargs: dict[str, object] = {
        "execution_mode": settings.v2_execution_mode,
        "ssh_host": settings.v2_remote_host or None,
        "ssh_port": int(settings.v2_remote_port),
        "ssh_user": settings.v2_remote_user,
        "ssh_key_path": settings.v2_remote_ssh_key or None,
    }
    if workspace_dir is not None:
        provider_kwargs["workspace_dir"] = workspace_dir
    if norm_provider == "runpod" and settings.v2_runpod_pod_id:
        provider_kwargs["pod_id"] = settings.v2_runpod_pod_id
    elif norm_provider == "vastai" and settings.v2_vast_instance_id:
        provider_kwargs["instance_id"] = settings.v2_vast_instance_id
    elif norm_provider == "thunder" and settings.v2_thunder_instance_id:
        provider_kwargs["instance_id"] = settings.v2_thunder_instance_id
    elif norm_provider in {"colab", "google_colab", "google-colab"}:
        if settings.v2_colab_session:
            provider_kwargs["session_name"] = settings.v2_colab_session
        if settings.v2_colab_gpu:
            provider_kwargs["gpu_type"] = settings.v2_colab_gpu

    parsed_eps = [e.strip() for e in (endpoints_raw or "").split(",") if e.strip()]
    default_dual_eps = ["http://127.0.0.1:8000/v1", "http://127.0.0.1:8001/v1"]
    explicit_endpoints = (
        parsed_eps
        if parsed_eps and parsed_eps != default_dual_eps
        else None
    )
    if explicit_endpoints:
        provider_kwargs["endpoints"] = explicit_endpoints

    provider = get_cloud_provider(norm_provider, **provider_kwargs)
    profile = get_v2_profile(profile_name, commercial_license=commercial)
    is_single_gpu = any(sp.parallel_mode == "single" for sp in profile.stages.values())
    endpoints = explicit_endpoints or provider.resolve_endpoints(
        ports=(8000,) if is_single_gpu else (8000, 8001)
    )
    eff_external = bool(external_vllm) or (provider.execution_mode == "remote_tunnel")

    orchestrator = V2SequentialBatchOrchestrator(
        db=db,
        profile_name=profile.name,
        provider_name=norm_provider,
        endpoints=endpoints,
        external_managed=eff_external,
        commercial_license=commercial,
        auto_stop=auto_stop,
        staging_root=settings.v2_staging_dir,
        output_dir=settings.dataset_output_dir,
        mock_mode=mock_mode,
        real_stage1a=real_stage1a,
        log_callback=print,
        provider=provider,
    )
    print(
        f"[v2 배치 시작] 프로파일: {orchestrator.profile.name} | 단계: {phase} | "
        f"공급자: {provider_name} | 상업모드: {orchestrator.commercial_license} | Mock: {mock_mode}"
    )
    summary = asyncio.run(orchestrator.run_v2_batch(phase=phase, limit=limit))
    print(f"[v2 배치 완료] 결과: {summary}")


def _execute_v2_sync(*, db: CheckpointDatabase, args: argparse.Namespace) -> None:
    """v2 원격 스토리지 동기화 및 GPU 클러스터 제어 명령을 실행합니다."""
    from gp_newspaper_ocr.v2.config_v2 import get_v2_profile
    from gp_newspaper_ocr.v2.providers import get_cloud_provider
    from gp_newspaper_ocr.v2.storage_sync import RemoteStorageSync

    parsed_env_eps = [e.strip() for e in (settings.v2_vllm_endpoints or "").split(",") if e.strip()]
    default_dual_eps = ["http://127.0.0.1:8000/v1", "http://127.0.0.1:8001/v1"]
    endpoints = (
        parsed_env_eps
        if parsed_env_eps and parsed_env_eps != default_dual_eps
        else None
    )
    provider_kwargs: dict[str, object] = {
        "execution_mode": settings.v2_execution_mode,
        "endpoints": endpoints,
        "ssh_host": args.host or None,
        "ssh_port": int(args.port),
        "ssh_user": args.user,
        "ssh_key_path": args.ssh_key or None,
    }
    if args.provider == "runpod" and settings.v2_runpod_pod_id:
        provider_kwargs["pod_id"] = settings.v2_runpod_pod_id
    elif args.provider == "vastai" and settings.v2_vast_instance_id:
        provider_kwargs["instance_id"] = settings.v2_vast_instance_id
    elif args.provider == "thunder" and settings.v2_thunder_instance_id:
        provider_kwargs["instance_id"] = settings.v2_thunder_instance_id
    elif args.provider == "colab":
        eff_sess = (getattr(args, "colab_session", "") or settings.v2_colab_session or "").strip()
        if eff_sess:
            provider_kwargs["session_name"] = eff_sess
        if settings.v2_colab_gpu:
            provider_kwargs["gpu_type"] = settings.v2_colab_gpu

    if args.remote_dir:
        eff_remote_dir: str | None = args.remote_dir
    elif args.provider == "local":
        eff_remote_dir = str(Path.cwd())
    elif args.provider == "colab" and settings.v2_remote_workspace_dir == "/workspace/gp-newspaper-ocr":
        eff_remote_dir = None
    else:
        eff_remote_dir = settings.v2_remote_workspace_dir

    if eff_remote_dir is not None:
        provider_kwargs["workspace_dir"] = eff_remote_dir
    provider = get_cloud_provider(args.provider, **provider_kwargs)
    if endpoints is None and args.action == "preflight":
        try:
            prof = get_v2_profile(settings.v2_profile, commercial_license=bool(settings.v2_commercial_license))
            if any(sp.parallel_mode == "single" for sp in prof.stages.values()):
                provider.endpoints_override = provider.resolve_endpoints(ports=(8000,))
        except (ValueError, RuntimeError):
            pass

    sync = RemoteStorageSync(
        local_input_dir=settings.dataset_input_dir,
        local_output_dir=settings.dataset_output_dir,
        local_db_path=settings.checkpoint_db_path,
        provider=provider,
        remote_host=args.host or None,
        remote_port=int(args.port),
        remote_user=args.user,
        ssh_key_path=args.ssh_key or None,
        remote_workspace_dir=provider.workspace_dir,
        local_mirror_dir=Path(args.mirror_dir) if args.mirror_dir else None,
    )

    if args.action == "push":
        res = sync.push_to_remote(dry_run=bool(args.dry_run))
        print(
            f"[v2-sync push] 전송 파일: {res.files_transferred}건 ({res.bytes_transferred:,} bytes) | "
            f"DB 동기화: {res.db_synced} | 소요: {res.duration_sec:.2f}s"
        )
        for w in res.warnings:
            print(f" - 경고: {w}")

    elif args.action == "pull":
        res = sync.pull_from_remote(dry_run=bool(args.dry_run))
        print(
            f"[v2-sync pull] 수신 파일: {res.files_transferred}건 ({res.bytes_transferred:,} bytes) | "
            f"DB 동기화: {res.db_synced} | 소요: {res.duration_sec:.2f}s"
        )
        for w in res.warnings:
            print(f" - 경고: {w}")

    elif args.action == "status":
        stats = db.get_stats()
        v2_stats = db.get_v2_phase_stats()
        print("\n================ v2 파이프라인 상태 ================")
        print(f"전체 작업: {stats['total']} (완료 {stats['completed']}, 검수필요 {stats['needs_review']}, 실패 {stats['failed']})")
        print(
            "v2 단계별: "
            + ", ".join(f"{k}={v}" for k, v in v2_stats.items())
        )
        print("===================================================\n")

    elif args.action == "preflight":
        report = asyncio.run(provider.preflight_check())
        print(
            f"[v2-sync preflight] provider={report.provider} | ok={report.ok} | "
            f"gpus={report.gpu_count} ({', '.join(report.gpus) or 'none'}) | "
            f"disk_free={report.disk_free_gb:.1f} GB | endpoints={report.endpoints}"
        )
        for w in report.warnings:
            print(f" - 경고: {w}")
        for err in report.errors:
            print(f" - 오류: {err}")
        if not report.ok:
            sys.exit(1)

    elif args.action == "stop-pod":
        stopped, msg = asyncio.run(provider.auto_stop_instance(dry_run=bool(args.dry_run)))
        print(f"[v2-sync stop-pod] stopped={stopped} | {msg}")
        if not stopped:
            sys.exit(1)

    if args.cleanup_staging and not args.dry_run:
        completed_tasks = db.get_tasks_by_status(["completed", "needs_review"], limit=100000)
        completed_ids = []
        for t in completed_tasks:
            if not (t.status == "completed" or t.v2_phase == "completed"):
                continue
            raw_dir = (t.v2_staging_dir or "").strip()
            if raw_dir:
                dir_name = Path(raw_dir.replace("\\", "/")).name
                if dir_name and dir_name not in {".", ".."}:
                    completed_ids.append(dir_name)
                    continue
            completed_ids.append(t.task_id)
        c_stats = sync.cleanup_completed_staging(settings.v2_staging_dir, completed_ids)
        print(
            f"[v2-sync cleanup] 정리 페이지: {c_stats['pages_cleaned']}건 | "
            f"삭제 파일: {c_stats['files_removed']}개 | 절감: {c_stats['bytes_freed']:,} bytes"
        )


def _execute_colab_launch(*, db: CheckpointDatabase, args: argparse.Namespace) -> None:
    """google-colab-cli를 사용해 원격 Colab GPU 런타임 생성 → (동기화) → v2 실행 → (회수) → 자동 종료를 일괄 수행합니다."""
    import shlex

    from gp_newspaper_ocr.v2.providers import ColabProvider
    from gp_newspaper_ocr.v2.storage_sync import RemoteStorageSync

    session_name = (args.session or "gp-ocr").strip()
    gpu_type = (args.gpu or "L4").strip()
    mount_drive = not bool(args.no_drive)
    remote_ws = (
        args.remote_dir.strip()
        if args.remote_dir
        else ("/content/drive/MyDrive/gp-newspaper-ocr" if mount_drive else "/content/gp-newspaper-ocr")
    )
    dry_run = bool(args.dry_run)

    provider = ColabProvider(
        workspace_dir=remote_ws,
        session_name=session_name,
        gpu_type=gpu_type,
    )
    sync = RemoteStorageSync(
        local_input_dir=settings.dataset_input_dir,
        local_output_dir=settings.dataset_output_dir,
        local_db_path=settings.checkpoint_db_path,
        provider=provider,
        remote_workspace_dir=provider.workspace_dir,
    )

    repo_dir = "/content/gp-newspaper-ocr"
    deploy_parts = [
        "bash",
        f"{repo_dir}/scripts/deploy_remote_gpu.sh",
        "--profile",
        args.profile,
        "--phase",
        args.phase,
        "--provider",
        "colab",
        "--no-auto-stop",
    ]
    if args.limit is not None:
        deploy_parts.extend(["--limit", str(int(args.limit))])
    if args.commercial or settings.v2_commercial_license:
        deploy_parts.append("--commercial")
    if args.skip_install:
        deploy_parts.append("--skip-install")

    remote_script = (
        f"set -e; "
        f"if [ ! -d {shlex.quote(repo_dir)} ]; then git clone {shlex.quote(args.repo_url)} {shlex.quote(repo_dir)}; "
        f"else git -C {shlex.quote(repo_dir)} pull --ff-only || true; fi; "
        f"WORKSPACE_DIR={shlex.quote(remote_ws)} HF_HOME=/content/hf_cache "
        + " ".join(shlex.quote(p) for p in deploy_parts)
    )

    session_created = False
    try:
        if not args.reuse_session:
            ok, msg = asyncio.run(
                provider.provision_session(
                    gpu_type=gpu_type,
                    mount_drive=mount_drive,
                    high_mem=bool(args.high_mem),
                    dry_run=dry_run,
                )
            )
            print(f"[colab-launch provision] ok={ok} | {msg}")
            if not ok:
                sys.exit(1)
            session_created = True
        else:
            print(f"[colab-launch] 기존 Colab 세션 재사용: {session_name}")

        if args.push:
            if dry_run:
                print(
                    f"[colab-launch push] [dry-run] Would push local inputs & DB to "
                    f"colab:{session_name}:{remote_ws}"
                )
            else:
                res_push = sync.push_to_remote(dry_run=False)
                print(
                    f"[colab-launch push] 전송 파일: {res_push.files_transferred}건 "
                    f"({res_push.bytes_transferred:,} bytes) | DB 동기화: {res_push.db_synced}"
                )

        rc, out, err = asyncio.run(provider.run_remote_command(remote_script, dry_run=dry_run))
        if out.strip():
            print(out.strip())
        if err.strip():
            print(err.strip(), file=sys.stderr)
        if rc != 0:
            print(f"[colab-launch] 원격 실행 실패 (exit={rc})", file=sys.stderr)
            sys.exit(rc)

        if args.pull:
            if dry_run:
                print(
                    f"[colab-launch pull] [dry-run] Would pull output_dataset & DB from "
                    f"colab:{session_name}:{remote_ws}"
                )
            else:
                res_pull = sync.pull_from_remote(dry_run=False)
                print(
                    f"[colab-launch pull] 수신 파일: {res_pull.files_transferred}건 "
                    f"({res_pull.bytes_transferred:,} bytes) | DB 동기화: {res_pull.db_synced}"
                )
    finally:
        if not args.keep and (session_created or args.reuse_session):
            stopped, stop_msg = asyncio.run(provider.auto_stop_instance(dry_run=dry_run))
            print(f"[colab-launch stop] stopped={stopped} | {stop_msg}")


if __name__ == "__main__":
    main()
