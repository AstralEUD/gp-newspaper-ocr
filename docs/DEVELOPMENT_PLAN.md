# AI 기반 신문 지면 아카이빙 및 멀티모달 자산 분리 시스템 개발 계획서

## 1. 프로젝트 개요 (Overview)

* **대상 데이터**: 과거 대학신문 스캔본 약 4,000장 (고해상도 이미지)
* **최종 목표**:
  1. 기사(헤드라인, 부제, 바이라인, 본문 텍스트)의 구조화된 추출 및 한자·세로쓰기 보존
  2. 시각 자산(사진, 삽화/누끼, 4컷 만화, 만평, 광고)의 원본 품질 크롭 및 메타데이터 연결
  3. 비정형 형태(L자형/계단형 기사, 다각형/누끼 일러스트)의 정밀 분리
  4. 웹 기반 대시보드(Streamlit)를 통한 설정 관리, 대량 배치 실행 모니터링, Human-in-the-loop 시각적 검수 지원
* **핵심 지표**:
  - 복원력(Resilience): 4,000장 처리 중 예외/중단 발생 시 즉시 복구(Resume) 가능한 체크포인트 시스템
  - 데이터 품질: 본문과 캡션의 엄격한 분리, 투명 배경(RGBA PNG) 누끼 보존

---

## 2. 시스템 아키텍처 (System Architecture)

```mermaid
flowchart TB
    subgraph UI ["Web Dashboard (Streamlit)"]
        Tab1["1. 설정 튜닝 (Config)"]
        Tab2["2. 배치 모니터링 (Batch Runner)"]
        Tab3["3. 시각적 검수 뷰어 (QA Reviewer)"]
    end

    subgraph Core ["Orchestration & State"]
        ConfigState["Config Manager (.env / Settings)"]
        SQLiteDB[("run_state.sqlite\n(Task Queue & Checkpoints)")]
        BatchOrchestrator["Batch Orchestrator\n(Async Concurrency & Exponential Backoff)"]
    end

    subgraph AI ["AI Vision-Language Model"]
        GeminiClient["Gemini Engine (2.5 Flash / 2.0 Pro)"]
        PromptEngine["System Prompts & Structured Schema"]
    end

    subgraph Extraction ["Asset Extraction & Post-processing"]
        CoordUtils["Coordinate Denormalizer (0~1000 -> px)"]
        RectCropper["Box Cropper (Margin Padding)"]
        PolygonCropper["Polygon RGBA Mask Cropper"]
        OverlayRenderer["Debug Layout Visualizer"]
    end

    subgraph Storage ["Dataset Artifacts"]
        DatasetDir["output_dataset/{issue_date}_{page_num}/\n- page_meta.json\n- article_{id}.txt\n- article_{id}_img_{seq}.png\n- ad_{seq}.jpg\n- debug_overlay.jpg"]
    end

    UI <--> Core
    Core --> AI
    AI --> Extraction
    Extraction --> Storage
    Core --> SQLiteDB
```

---

## 3. 핵심 예외 상황 (Edge Cases) 대응 전략

| 예외 상황 | 구체적 현상 | 파이프라인 대응 전략 |
| :--- | :--- | :--- |
| **L자형 / 계단형 기사** | 기사가 단일 직사각형이 아닌 2~3개의 단락 블록으로 꺾여 배치됨 | 기사 객체에 `layout_segments: List[Box]`를 부여하고, 읽기 순서에 따라 번호(`seq`)를 매긴 뒤 `body_text`로 자연스럽게 결합 |
| **비정형 누끼 삽화** | 인물/사물 실루엣, 원형/타원형 삽화 | `shape_type: "irregular"`, 다각형 정규화 좌표(`polygon: List[Point]`) 추출 후 Pillow RGBA 알파 마스크로 배경 투명 처리된 `.png` 생성 |
| **사진 캡션(Caption)** | 사진 바로 밑/옆의 1~2줄 설명문 | 기사 본문 텍스트에서 제외하고, `ImageAsset`의 `caption` 속성으로 격리 분리 |
| **비(非)기사 지면 요소** | 전면/박스 광고, 4컷 만화, 만평, 사고(社告) | 일반 기사(`Article`)와 분리된 `StandaloneContent`로 분류 (`content_type: advertisement / announcement / cartoon`) |
| **지면 간 연속 기사** | "1면에서 계속", "3면으로" 문구 | `continuation: { direction: "from_page" | "to_page", target_page: int, note: str }` 필드로 명시적 추출 |
| **스캔 품질 노이즈** | 기울어짐, 중앙 접힘 음영, 뒷면 비침 | AI 입력 전 대비/레벨 보정, 시스템 프롬프트에 "비침 텍스트 및 접힘 그림자 무시" 지시사항 포함 |

---

## 4. 모듈별 상세 구현 계획 (5-Phase Roadmap)

### Phase 1: 데이터 모델 및 VLM 추론 엔진 (기초 구축)
- [x] **디렉토리 구조 표준화**: `src/gp_newspaper_ocr/` 하위 모듈 분할
- [x] **Pydantic 스키마 (`schemas.py`)**:
  - `Point(x, y)` (0~1000 정규화 스케일)
  - `Box(ymin, xmin, ymax, xmax)`
  - `LayoutSegment(seq, box)`
  - `Article(id, headline, subtitle, byline, category, layout_segments, body_text, continuation, attached_image_ids)`
  - `ImageAsset(id, asset_type, shape_type, box, polygon, caption, context_text)`
  - `StandaloneContent(id, content_type, title, body_text, box, polygon)`
  - `PageLayoutResult`: 한 지면 전체를 표현하는 루트 모델
- [ ] **Gemini 클라이언트 (`gemini_client.py`)**:
  - `google-genai` SDK 기반 `gemini-2.5-flash` 연동
  - Structured Output (JSON Schema 모드) 적용으로 100% 규격화된 파싱 보장
- [ ] **프롬프트 템플릿 (`prompts.py`)**:
  - 1950~2000년대 대학신문 특성을 반영한 고도화 지시문(한자, 국한문혼용, 세로쓰기 보정 등)

### Phase 2: 이미지 추출 및 지오메트리 처리 유틸리티
- [ ] **좌표 변환기 (`image_utils.py`)**:
  - 0~1000 정규화 좌표를 원본 이미지 픽셀 크기로 매핑
  - 패딩 마진(안전 여백, 예: 0.5%~1.5%) 적용
- [ ] **직사각형 및 다각형 마스킹 크롭**:
  - Bounding Box 기반 직사각형 크롭 (기사 삽입 사진, 광고)
  - Polygon 기반 RGBA 알파 마스크 투명 크롭 (누끼 삽화, 비정형 이미지)
- [ ] **레이아웃 시각화 오버레이 (`debug_overlay.jpg`)**:
  - 기사 블록(파란색), 사진(초록색), 누끼 삽화(보라색 폴리곤), 광고(주황색) 구분 시각화 렌더러

### Phase 3: 배치 오케스트레이터 및 체크포인트 DB
- [ ] **SQLite 상태 관리 (`db.py`)**:
  - `page_tasks` 테이블: 상태(`pending`, `processing`, `completed`, `failed`, `needs_review`) 추적
  - 중단 후 재개 시 완료된 파일은 건너뛰는 멱등성 보장
- [ ] **비동기 배치 러너 (`batch_runner.py`)**:
  - 동시성 제어 (Semaphore 기반 3~10개 워커)
  - 실패 시 최대 3회 지수 백오프(Exponential Backoff) 자동 재시도
  - 산출물 디렉토리 자동 생성 및 저장 (`page_meta.json`, 기사 텍스트, 분리 이미지)

### Phase 4: Streamlit 웹 관리 대시보드
- [ ] **설정 탭 (Configuration)**:
  - Gemini 모델 선택, 시스템 프롬프트 수정, 크롭 패딩 여백, 동시 워커 수 조절
- [ ] **배치 모니터링 탭 (Batch Monitor)**:
  - 전체 진행률 게이지(완료/대기/실패 수치), 실시간 로그, 시작/일시정지/실패건 재시도 제어
- [ ] **시각적 검수 탭 (Visual QA Reviewer)**:
  - 좌측: 원본 신문 이미지 + 오버레이 레이아웃 박스
  - 우측: 크롭된 이미지 썸네일 검수, 본문 텍스트 인라인 편집 및 저장, 검수 승인(`Approved`) 토글

### Phase 5: 통합 검증 및 대규모 4,000장 운영 파이프라인
- [ ] 샘플 신문 지면을 활용한 종단간(E2E) 테스트
- [ ] 속도 및 비용 최적화 (토큰 소비량, 이미지 리사이즈 전처리 등)

---

## 5. 프로젝트 디렉토리 레이아웃

```
gp-newspaper-ocr/
├── docs/
│   ├── newspaper_parsing_ai_pipeline_specification.md
│   └── DEVELOPMENT_PLAN.md
├── src/
│   └── gp_newspaper_ocr/
│       ├── __init__.py
│       ├── config.py                 # 환경 변수 및 파이프라인 설정
│       ├── models/
│       │   ├── __init__.py
│       │   └── schemas.py            # Pydantic v2 데이터 계약 모델
│       ├── engine/
│       │   ├── __init__.py
│       │   ├── gemini_client.py      # Gemini VLM 연동 엔진
│       │   └── prompts.py            # 레이아웃 분석 시스템 프롬프트
│       ├── extractor/
│       │   ├── __init__.py
│       │   ├── image_utils.py        # 크롭, 폴리곤 알파 마스크, 오버레이
│       │   └── preprocessor.py       # 대비/노이즈 보정 필터
│       ├── orchestrator/
│       │   ├── __init__.py
│       │   ├── db.py                 # SQLite 체크포인트 저장소
│       │   └── batch_runner.py       # 배치 워커 및 재시도 엔진
│       └── ui/
│           ├── __init__.py
│           └── app.py                # Streamlit 통합 대시보드
├── tests/
│   ├── __init__.py
│   ├── test_schemas.py               # 스키마 직렬화/역직렬화 검증
│   └── test_image_utils.py           # 크롭 및 누끼 마스크 연산 검증
├── .env.example
├── requirements.txt
└── README.md
```
