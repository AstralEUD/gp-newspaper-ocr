# AI 기반 신문 지면 아카이빙 및 멀티모달 자산 분리 시스템 (gp-newspaper-ocr)

과거 대학신문 고해상도 스캔본(약 4,000장)에서 기사(텍스트)와 시각 자산(사진, 누끼 삽화, 만평, 광고)을 정밀 분리하여 구조화된 디지털 아카이브를 구축하는 시스템입니다.

---

## 🌟 주요 기능 및 최신 개선 사항

1. **최신 Gemini 4 Hydrogen + 로컬 GPU Gemma 4 (`ollama/gemma4:12b-it-qat`) 기본 탑재**:
   - **1차 VLM/OCR 기본 모델 (`gemini-4-hydrogen`)**: Google 최신 Gemini 4 Hydrogen 모델을 기본 탑재하여 고밀도 한자·다단 세로쓰기 지면의 레이아웃 분해 및 원문 충실 전사를 수행합니다 (`gemini-4-argon`, `gemini-4-neon`, `gemini-4-carbon`, `gemini-3.8-flash` 등 즉시 전환 가능).
   - **독해율·캡션 정밀화 파이프라인**: Per-Part 고해상도 `media_resolution` + 4:4:4 JPEG 인코딩 + Gemini 4 `ThinkingConfig` + **Stage-2 고해상도 사진 캡션 재전사·본문 분리** + **1.5차 적응형 정밀 크롭 재독해(Adaptive Precision Crop Re-OCR)** 로 `[판독불가]`·자모 깨짐·캡션 오독을 집중 복원합니다.
   - **2차 텍스트·캡션 교열 기본 (`ollama/gemma4:12b-it-qat` 로컬 GPU / 폴백 `k-exaone_v2.5`)**: 로컬 GPU Gemma 4를 기본 2차 교열 엔진으로 사용하며(`gemini-3.5-flash-lite`, LG AI연구원 **K-EXAONE 2.5** `https://api.exaone.ai/v1` 즉시 전환 및 자동 폴백 지원), 전수 숫자/길이 보존/판독불가/옛 표기 가드레일로 요약 및 수치 변조 환각을 원천 차단합니다.

2. **지면 다중 파일 업로드 (Multi-Upload) 지원**:
   - 웹 대시보드에서 수십 장의 지면 스캔 이미지(JPG, PNG, TIF)를 한 번에 드래그 앤 드롭으로 업로드.
   - **즉시 일괄 분석** (실시간 프로그레스 바) 또는 **스캔 큐 일괄 등록**을 자유롭게 선택 가능.

3. **기사 아카이브 레코드 표준화 및 체계적 폴더 구조**:
   - 기사 텍스트(`.txt` 및 `.md`) 내에 **신문 제호, 발행 일자, 발행 호수, 게재 면수, 담당 기자, 기사 표제/부제, 지면 연결 정보, 연계 시각자산 목록**이 완벽히 구조화된 헤더 블록으로 수록됩니다.
   - 하위 폴더 분리 저장:
     - `articles/`: 각 기사별 정제 텍스트 및 마크다운 파일
     - `visual_assets/`: 크롭된 사진 및 투명 배경 누끼(RGBA PNG)
     - `standalone/`: 상업 광고, 학내 공고 이미지
     - `page_full_transcript.txt`: 지면 전체 기사 모음 전사록
     - `page_meta.json`: AI 파싱 원본 데이터
     - `*_archive.zip`: 원클릭 일괄 압축 파일

4. **비정형 기사(L자형) & 누끼 삽화(다각형 투명 PNG) 정밀 크롭**:
   - 복수 개의 단락 세그먼트(`layout_segments`)를 순서대로 병합하여 본문 결합.
   - 배경 분리 실루엣 삽화를 RGBA 알파 마스크로 주변 텍스트 없이 투명 크롭.
   - 웹 UI에서 체커보드 투명도 프리뷰 지원.

5. **지면 스캔 전처리 필터 탑재**:
   - 인쇄 잉크 대비 향상(`enhance_scan_contrast`) 및 얇은 신문지의 배면 비침 잔상 필터(`attenuate_bleed_through`).

6. **지면 간 연계 기사 자동 병합 (Cross-page Continuity)**:
   - "3면에 계속"과 "1면에서 계속" 기사 쌍을 자동 감지하여 하나의 완성된 기사로 결합(`merged_stories/`).

---

## 📁 산출물 디렉토리 구조

```
output_dataset/
├── {issue_date}_{page_num}/
│   ├── page_meta.json               # 해당 지면 전체 구조화 데이터 (JSON)
│   ├── page_full_transcript.txt     # 지면 전체 기사 모음 통합 전사록
│   ├── debug_overlay.jpg            # 검수용 레이아웃 시각화 오버레이 이미지
│   ├── articles/                    # [기사 텍스트 폴더]
│   │   ├── 01_art_01_학술_심포지엄.txt
│   │   ├── 01_art_01_학술_심포지엄.md
│   │   └── ...
│   ├── visual_assets/               # [시각 자산 폴더]
│   │   ├── img_01_photo.jpg
│   │   ├── img_02_nukki_illustration.png (배경 투명 PNG)
│   │   └── ...
│   ├── standalone/                  # [독립 요소 폴더]
│   │   └── ad_01_advertisement.jpg
│   ├── article_art_01.txt           # (하위 호환용 바로가기)
│   └── img_01.jpg                   # (하위 호환용 바로가기)
├── merged_stories/                  # 지면 간 이어진 연계 기사 통합본
└── run_state.sqlite                 # 4,000장 배치 처리 상태 체크포인트 DB
```

---

## 📄 기사 텍스트 파일 구조 예시

```
================================================================================
 [신문 기사 아카이브 레코드 (Newspaper Article Archive Record)]
--------------------------------------------------------------------------------
 ■ 신문 제호     : 大學新聞 (대학신문)
 ■ 발행 일자     : 1988-05-15
 ■ 발행 호수     : 제150호
 ■ 게재 면수     : 1면
 ■ 기사 식별 ID  : art_01
 ■ 기사 분류     : 학술/보도
 ■ 기사 표제     : [학술 심포지엄] 21세기 대학 교육의 미래와 과제 심층 토론
 ■ 기사 부제     : - 전국 주요 대학 학장단 및 학자 150여 명 참석, 열띤 논의 이어져 -
 ■ 담당 기자     : 김진우 학술전문기자
 ■ 지면 연결     : 다음 면으로 계속 -> 대상: 3면 (메모: 3면에 계속)
 ■ 연계 시각자산 : img_01(photo - 캡션: '심포지엄 개회식 현장')
 ■ 레이아웃 형태 : 다중 블록 (L자형/계단형, 2개 영역)
================================================================================

[기사 본문]
지난 14일 본교 캠퍼스 본관 대강당에서...
```

---

## 🚀 빠른 시작 (Quick Start)

### 1. 웹 관리 대시보드 실행
```bash
streamlit run src/gp_newspaper_ocr/ui/app.py
```
* **지면 다중 업로드**: 다수의 신문 이미지를 드래그하여 즉시 일괄 분석 및 큐 등록
* **배치 제어**: 대량 4,000장 지면 일괄 시작/일시 중지 및 진행 게이지
* **시각적 검수(QA)**: 좌측 레이아웃 오버레이 비교, 투명 누끼 체커보드 프리뷰, 기사 텍스트 인라인 수정 및 ZIP 일괄 다운로드
* **지면 간 연계 기사**: 다면 기사 자동 검색 및 병합
* **설정**: Gemini 4 Hydrogen 및 K-EXAONE 2.5 모델 선택, 해상도·Thinking·재독해 모드, 프롬프트, 여백 패딩 조절

### 1-1. 로컬 GPU(Ollama) 모드 — Streamlit과 동시 자동 기동
RTX 2080 Ti(11GB) 같은 로컬 GPU로 2차 교열을 처리해 API 비용과 지연을 줄입니다. 1차 VLM/1.5차 재독해는 Gemini를 그대로 사용합니다.
```bash
winget install Ollama.Ollama          # 최초 1회
newspaper-ocr serve                   # 또는 start_app.bat 더블클릭
newspaper-ocr serve --profile safe    # VRAM이 부족할 때 (컨텍스트 8192 / 병렬 1)
newspaper-ocr serve --no-llm          # Streamlit만 기동
```
* `serve`는 전용 포트(기본 11500)에 Ollama를 띄우고(`OLLAMA_CONTEXT_LENGTH` 등 적용), 모델(`gemma4:12b-it-qat`, 약 7.2GB)이 없으면 내려받은 뒤 워밍업하고 Streamlit을 함께 기동합니다. 창을 닫으면 자신이 띄운 프로세스만 함께 종료됩니다.
* 설정의 2차 교열 모델 기본값은 `ollama/gemma4:12b-it-qat`입니다(`.env`의 `VERIFIER_MODEL`).
* 로컬 서버 장애 시 `VERIFIER_FALLBACK_MODEL`(기본 `k-exaone_v2.5`)로 자동 전환되며, 폴백이 없으면 배치를 시작하지 않고 원인을 안내합니다.
* 로그: `output_dataset/logs/launcher.log`, `output_dataset/logs/ollama_server.log`
* 로컬 GPU 레이아웃 단독 검출 테스트: `newspaper-ocr detect-layout <이미지또는PDF> --overlay-out layout_debug.jpg` (`transformers>=5.25.0` + `torch` 필요, 미설치 시 OpenCV/NumPy 괘선 폴백으로 자동 전환)

### 2. 터미널 CLI 명령어
```bash
# 1. data/input 폴더 파일 색인
newspaper-ocr scan

# 2. Gemini 4 Hydrogen + 로컬 Gemma 4 배치 처리 실행 (최대 10개 지면)
newspaper-ocr run --model gemini-4-hydrogen --verifier-model ollama/gemma4:12b-it-qat --limit 10

# 3. 지면 간 이어지는 기사 자동 병합
newspaper-ocr merge-stories

# 4. ND소프트 등 언론사 CMS 대량 이관 패키지(CSV + 플랫 images/ + HTML + ZIP) 생성
newspaper-ocr export-ndsoft --zip

# 5. 전체 산출물 폴더 ZIP 일괄 압축
newspaper-ocr zip-all

# 6. 처리 통계 확인
newspaper-ocr stats
```

### 2-1. v2 다단계 순차 파이프라인 & Google Colab(단일 GPU) 검증 모드
원격 2x H100 클러스터(`v2-100k`, `v2-50k`)뿐만 아니라, **Google AI Pro(월 200 CCU) / Colab Pro**의 단일 GPU(T4 16GB / L4 24GB / A100 40·80GB)에서도 샘플 검증·프롬프트 튜닝을 바로 수행할 수 있습니다.
```bash
# Colab GPU 사양 진단, 최적 프로파일 추천 및 200 CCU 예산 추정
newspaper-ocr colab-info

# Google Colab 단일 GPU 자동 감지 실행 (노트북/VM 내부)
newspaper-ocr run-v2 --profile v2-colab-auto --provider colab --phase all --limit 10 --real-stage1a

# 로컬 터미널에서 google-colab-cli로 원격 Colab 런타임 생성 → 푸시 → 실행 → 회수 → 자동 종료 (Linux/macOS)
pip install google-colab-cli
newspaper-ocr colab-launch --session gp-ocr --gpu L4 --profile v2-colab-auto --limit 10 --push --pull

# 기존 Colab 세션 대상 원격 점검·동기화·종료
newspaper-ocr v2-sync preflight --provider colab --colab-session gp-ocr
newspaper-ocr v2-sync stop-pod --provider colab --colab-session gp-ocr

# 전용 2x H100(Runpod/Vast.ai/Thunder) 풀 배치 실행
newspaper-ocr run-v2 --profile v2-100k --provider runpod --phase all --auto-stop
```
* **v2 최신 모델(2026-12)**: `PP-DocLayoutV4` + `PaddleOCR-VL-1.8` + `Qwen4-35B-A3B-FP8`(H100 80GB) + `EXAONE-4.5-33B` 교열. 24GB/T4/A100 40·80GB는 VRAM 제약상 `Qwen3.5-9B/4B` 또는 `Qwen3.8-27B`를 유지합니다.
* **`v2-flash-next`(실험)**: `Qwen3.8-Flash-Next-FP8` TP=2 프로파일. 2x H100 80GB와 51GB 이상 host RAM이 필요하며, vLLM 공식 검증 구성은 4x H100/GB300(TEP)입니다.
* **의존성**: `PP-DocLayoutV4`는 `transformers>=5.25.0`, Qwen4/Flash-Next는 `vllm>=0.34.0` 이상이 필요합니다. `scripts/deploy_remote_gpu.sh`가 이를 자동 설치·검증합니다.
* 원클릭 실행 노트북: [`notebooks/colab_v2_runner.ipynb`](notebooks/colab_v2_runner.ipynb) (Google Drive 영속 마운트, `/content/hf_cache` 로컬 캐시, Ollama Gemma 4 무료 교열 터널 포함)

### 3. 단위 테스트 실행
```bash
pytest tests/ -v
```