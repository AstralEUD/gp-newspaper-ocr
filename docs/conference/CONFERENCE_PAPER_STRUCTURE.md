# 학술대회 논문 제출용 시스템 구조 및 핵심 알고리즘 명세서 (`gp-newspaper-ocr`)

> **제안 논문 국문 제목(안):**
> 1. *하이브리드 VLM-LLM과 이원화 전처리 기반의 역사 대학신문 디지털 아카이빙 및 멀티모달 자산 분리 시스템*
> 2. *사료 원문 보존형 패치 교열과 다단계 공간 그라운딩을 활용한 대규모 과거 신문 아카이브 구축 파이프라인*
>
> **제안 논문 영문 제목(안):**
> *A Hybrid Cloud-Edge Multimodal Pipeline for Historical Newspaper Archiving: Dual-Stream Preprocessing, Non-Rectangular Asset Extraction, and Guardrailed Patch Verification*

---

## 1. 서론 및 연구 배경 (Introduction & Motivation)

1950년대~2000년대 발행된 과거 대학신문 및 역사 정기간행물(약 4,000면 이상)의 디지털 아카이빙은 일반 현대 문서 OCR과 다른 **5가지 복합 난제**를 안고 있다.

1. **물리적 스캔 열화 vs 원본 보존의 딜레마**: 황변(Yellowing), 2면 펼침 접힘선 음영(Gutter Shadow), 얇은 신문지의 배면 인쇄 비침(Bleed-through), 스캔 기울어짐(Skew)을 보정하기 위해 강한 이진화·대비 필터를 적용하면 OCR 인식률은 상승하지만, 크롭된 사진·삽화의 원본 망점 계조(Halftone)와 종이 질감이 훼손된다.
2. **비정형 다단 레이아웃 및 혼용 조판**: 한 지면 안에 가로쓰기(횡서)와 고밀도 세로쓰기(종서)가 혼재하며, 사진이나 광고를 감싸는 **L자형·계단형 비정형 기사**와 **배경 분리 실루엣(누끼) 삽화**가 존재하여 단일 직사각형(Bounding Box) 기반 크롭 시 인접 텍스트 침범 및 사진 캡션의 본문 혼입이 빈번하게 발생한다.
3. **LLM 사후 교열 시 사료 원문 훼손(Hallucination & Anachronistic Normalization)**: 범용 LLM에 OCR 본문 전체의 교열을 맡기면 당시 실제 인쇄된 역사적 맞춤법(`-읍니다`, `-십시요`, `하야`, `잔듸`, `몇일` 등)을 현대 표준어로 개작하거나, 연도·통계 수치를 변조하고 긴 본문 후반부를 임의 요약하는 문제가 발생한다.
4. **국한문 혼용(國漢文混用) 사료의 독음 및 검색 단절**: 한자 원문(`總學生會`, `不當`, `金總長`, `六月`)을 그대로 두면 현대 독자의 가독성과 한글 키워드 검색 접근성이 떨어지고, 단순 글자 단위 한자 사전 치환을 적용하면 한국어 음운 변동(활음조 `不+ㄷ/ㅈ→부`, 성씨 `金→김`, 두음법칙) 오류가 발생한다.
5. **대규모 배치 처리 비용 및 안정성**: 수천 장의 고해상도 지면을 클라우드 API만으로 처리할 경우 비용과 레이트 리밋(HTTP 429) 병목이 크며, 지면 간 이어지는 연속 기사(`1면에서 계속` ↔ `3면에 계속`)와 호수별 누락 지면을 체계적으로 검증할 오케스트레이션 구조가 필요하다.

본 시스템(`gp-newspaper-ocr`)은 위 5가지 난제를 해결하기 위해 **4-계층 아키텍처(4-Tier Architecture)** 와 **다단계 하이브리드 클라우드-엣지 AI 파이프라인**을 제안한다.

---

## 2. 전체 시스템 4-계층 아키텍처 (Overall 4-Tier Architecture)

![Fig. 1. 전체 시스템 4-계층 아키텍처](figures/fig1_overall_system_architecture.png)

| 계층 (Tier) | 패키지 / 핵심 모듈 | 주요 학술적·공학적 역할 |
| :--- | :--- | :--- |
| **Tier 1. 데이터 수집 및 이원화 전처리 계층** | `importer/pdf_importer.py`<br>`extractor/preprocessor.py`<br>`extractor/image_utils.py`<br>`orchestrator/scanner.py` | • 4,000+ 스캔 이미지(JPG/PNG/マルチ프레임 TIFF) 및 PDF(216 DPI) 자동 색인<br>• 전자출판 PDF의 디지털 텍스트 레이어 및 내장 원본 이미지(Embedded XObject) 직접 추출<br>• **이원화 전처리(Dual-Stream Preprocessing)**: VLM 인식용 보정 스트림(`image_vlm`)과 아카이브 크롭용 순수 원본 스트림(`image_archive`)을 동일 회전각($\theta_{\text{skew}}$)으로 동기화 분리 |
| **Tier 2. 하이브리드 클라우드-엣지 멀티모달 AI 엔진 계층** | `engine/gemini_client.py`<br>`engine/verifier.py`<br>`engine/local_llm.py`<br>`engine/openrouter.py`<br>`extractor/hanja_utils.py` | • **Stage 1**: 0~1000 정규화 공간 그라운딩(`box_2d`) 및 누끼 다각형(`polygon`) 검출<br>• **Stage 2**: 레이아웃 가이드 기반 원문 충실 전사 및 사진 캡션 디커플링<br>• **Stage 1.5**: 고밀도 세로쓰기·판독불가 의심 기사 대상 적응형 정밀 크롭 재독해(Adaptive Re-OCR)<br>• **Stage 3**: 로컬 GPU(`ollama/gemma4:12b-it-qat`) 및 클라우드 폴백(`K-EXAONE 2.5`) 기반 스니펫 패치 교열 + 5중 결정론적 가드레일<br>• **Stage 4**: 도메인 사전 및 한국어 음운 변동 규칙 기반 국한문 독음 자동 병기 |
| **Tier 3. 결함 감내 배치 오케스트레이션 및 품질 감사 계층** | `orchestrator/batch_runner.py`<br>`orchestrator/db.py`<br>`orchestrator/continuity.py`<br>`orchestrator/auditor.py` | • 비동기 워커 풀(`asyncio.Semaphore`) 및 로컬/클라우드 분리형 동시성 제어<br>• SQLite WAL 기반 작업 체크포인트 상태 머신 및 모델별 토큰·비용 텔레메트리<br>• 지면 간 연속 기사(`to_page` ↔ `from_page`) 신뢰도 기반 자동 병합기<br>• 호수 단위 지면 누락·발행일 불일치·자산 무결성 자동 감사(`IssueAuditReport`) |
| **Tier 4. 시각적 검수(QA), 전문 검색 및 다채널 배포 계층** | `ui/app.py`, `deep_zoom_viewer.py`<br>`search/search_engine.py`<br>`exporter/cms_exporter.py`<br>`exporter/ndsoft_exporter.py`<br>`exporter/static_site_generator.py`<br>`analytics/wordcloud_generator.py` | • OpenSeadragon 딥줌 기반 시각 검수(QA), 교열 Diff 비교, 인라인 박스 재크롭<br>• SQLite FTS5 `trigram` + 한자·한글 이중 확장(`search_text`) 교차 검색 엔진<br>• ND소프트 언론사 CMS 이관 패키지, REST 웹 CMS 배포, 서버리스 정적 웹 포털 생성<br>• 연대별(1970s~2020s) 학내 담론 키워드 빈도 및 디지털 인문학 통계 분석 |

---

## 3. 다단계 하이브리드 AI 파이프라인 및 핵심 알고리즘 (Core Pipeline & Algorithms)

![Fig. 2. 다단계 하이브리드 VLM-LLM 파이프라인](figures/fig2_multistage_ai_ocr_pipeline.png)

### 3.1 이원화 이미지 전처리 및 고주파 잉크 투영 수평 보정 (Dual-Stream Preprocessing)

![Fig. 3. 이원화 전처리 및 비정형 자산 분리](figures/fig3_spatial_grounding_and_dual_stream.png)

스캔 지면의 기울기 보정(Deskewing) 시 외곽 여백 삼각형이나 대형 흑백 사진의 저주파 영역이 각도 추정을 왜곡하는 것을 막기 위해, 본 시스템은 **내접 안전 영역(14% 마진) 배경 반전 고주파 잉크 투영 차분 에너지(High-Frequency Ink Projection Diff Energy)** 를 최대화하는 회전각 $\theta_{\text{skew}} \in [-5^\circ, +5^\circ]$를 2단계(Coarse $0.25^\circ \to$ Fine $0.05^\circ$)로 탐색한다.

$$I_{\text{ink}}(x, y) = \max\bigl(0,\; \text{median}(I_{\text{gray}}) - I_{\text{gray}}(x, y)\bigr)$$

$$E(\theta) = \frac{1}{H'-1}\sum_{y=1}^{H'-1}\bigl(P_H^{(\theta)}(y+1) - P_H^{(\theta)}(y)\bigr)^2 + \frac{1}{W'-1}\sum_{x=1}^{W'-1}\bigl(P_V^{(\theta)}(x+1) - P_V^{(\theta)}(x)\bigr)^2$$

여기서 $P_H^{(\theta)}, P_V^{(\theta)}$는 각도 $\theta$로 회전된 내접 영역의 수평·수직 잉크 투영 합이다. 수평과 수직 차분 에너지를 합산하므로 가로쓰기와 세로쓰기가 혼재된 지면 모두에서 강건하게 수평을 맞춘다.

이후 전처리 파이프라인은 동일한 회전각 $\theta_{\text{skew}}$가 적용된 베이스 이미지로부터 두 개의 스트림을 분기한다:
- **VLM 인식 스트림 (`image_vlm`)**: 국소 배경 추정(`MaxFilter` + `GaussianBlur`)을 통한 2면 접힘선 음영 평탄화(`normalize_illumination`) $\to$ 92백분위 휘도 기반 적응형 배면 비침 잔상 감쇠(`attenuate_bleed_through`) $\to$ 단 구분 괘선 보존형 대비·선명도 향상(`enhance_scan_contrast`) 및 4:4:4 크로마 서브샘플링 없는 고화질 인코딩을 수행한다.
- **아카이브 보존 스트림 (`image_archive`)**: $\theta_{\text{skew}}$ 수평 보정만 공유하고 인위적인 명암·색조 필터를 일절 적용하지 않아, VLM이 검출한 정규화 좌표를 그대로 투영하여 원본 사진·삽화·광고를 무왜곡 크롭한다.

---

### 3.2 비정형 다단 레이아웃 그라운딩 및 다각형 알파 마스킹 (Spatial Grounding & RGBA Nukki Cropping)

1. **다중 세그먼트 기사 분해 (`LayoutSegment`)**:
   사진이나 광고를 피해 ㄱ자·L자·계단형으로 배치된 기사를 단일 직사각형으로 묶지 않고, 읽기 순서 번호(`seq = 1, 2, ..., k`)가 부여된 복수의 직사각형 블록 $S_i = [y_{\min}, x_{\min}, y_{\max}, x_{\max}] \in [0, 1000]^4$ 시퀀스로 분해한다.
2. **시각자산 오탐 필터링 및 공간-시맨틱 기사 매핑**:
   - 광고(`StandaloneContent`) 영역과 65% 이상 겹치거나 중심점이 포함된 하위 이미지를 자동 제거(`_filter_ad_visual_assets`)한다.
   - 실제 스캔 이미지에서 잉크 밀도가 3% 미만이면서 휘도 표준편차가 낮은(< 18.0) 빈 여백 오탐 박스를 제거(`_filter_blank_visual_assets`)한다.
   - 각 시각자산의 중심점 포함 여부, 기사 세그먼트와의 교차 면적비($\text{Overlap} \ge 0.25$), 맨해튼 인접 거리($d \le 40.0$)를 결합해 `attached_image_ids`를 자동 연결한다.
3. **비정형 누끼 삽화 다각형 알파 마스킹 (`crop_polygon_rgba`)**:
   `shape_type == "irregular"`인 실루엣 삽화는 정규화 다각형 정점 집합 $P = \{(x_i, y_i)\}_{i=1}^m$을 픽셀 좌표로 변환한 뒤, 8-bit 알파 마스크 채널(다각형 내부 $\alpha = 255$, 외부 $\alpha = 0$)을 생성하여 주변 본문 활자 침범이 없는 투명 배경 **32-bit RGBA PNG**로 추출한다.
4. **적응형 정밀 크롭 재독해 (Stage-1.5 Adaptive Precision Crop Re-OCR)**:
   1차 전사 결과에서 `[판독불가]` 마커가 존재하거나, NFD 자모 깨짐, 고밀도 세로쓰기(`vertical`) 및 박스 면적 대비 글자 수 밀도가 비정상적으로 낮은 의심 기사(Suspect Article)만 선별하여, 해당 기사의 세그먼트들을 원본 고해상도(최소 장축 1,400px 보장)로 개별 크롭한 뒤 1차 초안과 함께 VLM에 재질의하여 결손 구간을 정밀 복원한다.

---

### 3.3 사료 원문 보존형 스니펫 패치 교열 및 5중 결정론적 가드레일 (Stage-3 Guardrailed Verification)

![Fig. 4. 사료 보존형 AI 교열 가드레일 및 국한문 음운 병기](figures/fig4_verification_guardrails_and_hanja.png)

본 시스템의 2차 AI 교열기(`AITextVerifier`)는 로컬 GPU(`ollama/gemma4:12b-it-qat`, API 비용 \$0)를 기본 엔진으로 구동하며, 로컬 서버 장애 시 서킷브레이커(Circuit Breaker)를 통해 클라우드 교열 모델(`LG K-EXAONE 2.5` 또는 `OpenRouter`)로 자동 폴백한다.

특히 LLM이 기사 전문을 재생성하면서 발생하는 요약·누락·현대어 개작을 막기 위해 **원문 전체 재작성을 금지하고 오류 구절(4~15자 문맥 포함)에 대한 JSON 스니펫 패치(`OCRCorrectionItem`)만 출력**하도록 설계하였다. 출력된 각 패치는 아래 **5단계 결정론적 검증 게이트(Deterministic Guardrails)** 를 통과해야만 최종 반영된다:

1. **Gate 1 (옛 맞춤법 및 시대 어휘 보존 필터)**: `-읍니다`, `-읍시다`, `-십시요`, `하야`, `되여`, `잔듸`, `몇일`, `비로서`, `치루다`, `촛점` 등 1950~1990년대 실제 인쇄된 역사적 표기를 현대 맞춤법으로 수정하려는 패치를 감지하여 즉시 기각한다.
2. **Gate 2 (아라비아 숫자·연도·통계 수치 불변 검증)**: 교열 전후의 모든 숫자 토큰 시퀀스를 비교하여 단 1개의 연도·날짜·금액·수치라도 변조되거나 누락된 경우 `hard_block = True`를 발동해 교열본을 폐기하고 1차 OCR 원문으로 즉시 롤백한다.
3. **Gate 3 (한자 원형 보존 게이트)**: LLM이 원문 한자(`大學`)를 임의로 한글(`대학`)로 치환하거나 삭제하는 패치를 차단한다.
4. **Gate 4 (판독불가 추측 메우기 차단 및 길이 보존율 게이트)**: `[판독불가]`, `□`, `■` 등 마모된 활자를 문맥 추측으로 지어내 채우는 패치와 확신도 임계값($\text{confidence} < 0.88$) 미달 패치를 차단한다.
5. **Gate 5 (서킷브레이커 및 인간-참여형 QA 라우팅)**: 판독불가 마커가 잔존하거나 하드블록이 발동된 지면은 체크포인트 DB 상태를 `needs_review`로 자동 전환하여 웹 QA 워크스테이션에서 검수자가 즉시 식별할 수 있게 한다.

---

### 3.4 국한문 혼용 사료의 한국어 음운·문맥 독음 병기 엔진 (Stage-4 Hanja Phonological Annotator)

`extractor/hanja_utils.py`는 LLM의 환각 없이 결정론적 알고리즘으로 본문·제목·캡션의 모든 한자어 뒤에 한글 독음을 `漢字(한글)` 형태로 병기한다.

1. **선택적 유니코드 정규화**: CJK 호환 한자(`U+F900~U+FAFF`, 예: `金`, `李`, `羅`, `柳`)의 원형 글리프를 보존하기 위해 한글 자모 깨짐 구간만 선택적으로 NFC 결합하고, 사전 탐색 시에만 내부 NFKC 정규화를 수행한다.
2. **3단계 계층형 사전 탐색**:
   - 1순위: 대학신문 도메인 특화 복합어 사전(`COMMON_HANJA_WORDS`, 450+ 핵심 어휘: `總學生會→총학생회`, `慶國大學校→경국대학교`, `六月→유월`, `十月→시월`, `不條理→부조리` 등)
   - 2순위: KS X 1001 및 Unihan 전역 한자 변환(`hanja.translate`) + 최장 일치(Greedy Max-Match) 분해
3. **한국어 한자 음운 변동 및 성씨 결합 규칙 (`_apply_korean_hanja_phonology`)**:
   - **활음조 규칙 (`不` + 초성 `ㄷ/ㅈ` $\to$ `부`)**: 후행 한글 음절의 유니코드 초성 인덱스 $\lfloor(\text{ord}(c) - \text{0xAC00}) / 588\rfloor \in \{3(\text{ㄷ}), 12(\text{ㅈ})\}$이면 `불`을 `부`로 자동 보정한다 (`不足→부족`, `不當→부당`, `不振→부진` vs `不滿→불만`, `不法→불법`).
   - **성씨 `金` 문맥 판별**: 3글자 인명(`金學守→김학수`) 또는 18종 직함 접미사(`總長`, `學長`, `敎授`, `博士`, `記者` 등) 결합 시 `김`으로 변환하되, 21종 일반 명사 접두어(`金融`, `金額`, `金利`, `金屬`, `金剛` 등)는 `금`으로 유지한다.
4. **기존 괄호 구문 3분류 판별**: 이미 원문에 괄호가 있는 경우 ① 성씨·관용·어두 두음법칙 범위 내 유효 문맥 독음(`1988年(년)`)은 보존하고, ② 1음절 단순 OCR 오독 병기(`原理(원이)`)는 표준 독음(`原理(원리)`)으로 교정하며, ③ 독음이 아닌 일반 설명 괄호(`學生(전원 참석)`)는 `學生(학생) (전원 참석)`으로 원문 주석을 보존한다.

---

## 4. 데이터 스키마, 지면 간 연계 병합, FTS5 교차 검색 및 다채널 배포 (Data, Search & Publishing)

![Fig. 5. 데이터 스키마, FTS5 교차 검색 및 다채널 배포 생태계](figures/fig5_data_model_and_publishing_ecosystem.png)

### 4.1 지면 간 연계 기사 신뢰도 기반 자동 병합 (`orchestrator/continuity.py`)
과거 신문에서 1면 하단에 `"3면에 계속"`(`direction="to_page", target_page=3`)으로 끝난 기사와 3면의 `"1면에서 계속"`(`direction="from_page", target_page=1`) 기사를 연결하기 위해 다음 복합 신뢰도 점수 $C(a_1, a_2) \in [0, 1]$를 계산한다:

- 먼저 동일 발행일(`issue_date`), 호수(`issue_number`), 제호(`masthead`) 정합성(`_is_compatible_publication`)을 검증해 타 호수 오병합을 차단한다.
- 불용어를 제거한 표제어 단어 집합 $T_1, T_2$ 간의 Jaccard 유사도 $J(T_1, T_2) = \frac{|T_1 \cap T_2|}{|T_1 \cup T_2|}$와 양방향 면 번호 상호 참조 여부를 결합한다:
  - 양방향 면 번호 완벽 일치 시: $C = \max(0.95,\; 0.90 + 0.1 \cdot J)$
  - 표제 유사도 $J \ge 0.50$ 시: $C = \min(0.92,\; 0.70 + 0.3 \cdot J)$
  - 단방향 `from_page` 표기 시: $C = 0.65 + 0.2 \cdot J$
- $C \ge 0.85$는 안전 자동 승인(`verified_high`), $0.50 \le C < 0.85$는 검수 확인 필요(`needs_confirmation`), $C < 0.50$은 병합 거절로 분류하고 `merged_stories/continuity_audit_report.json`을 생성한다.

### 4.2 SQLite FTS5 Trigram + 한자·한글 이중 확장 검색 (`search/search_engine.py`)
- **한자↔한글 교차 색인 (`search_text`)**: 색인 시 `_expand_hanja_text()`를 통해 원문의 한자 블록과 한글 독음을 공백으로 분리해 함께 저장한다 (`總學生會(총학생회)` $\to$ `總學生會 총학생회`). 따라서 사용자가 한글(`총학생회`)이나 한자(`總學生會`) 어느 쪽으로 검색해도 100% 검색된다.
- **하이브리드 Trigram + 단음절 LIKE 결합**: 3글자 이상 검색어는 SQLite FTS5 `tokenize='trigram'`과 BM25 랭킹으로 초고속 부분일치 검색을 수행하고, 1~2글자 단음절 토큰이 포함된 복합 질의는 FTS5 결과에 `LIKE` 조건을 `AND` 결합하여 단음절 누락을 방지한다.

### 4.3 다채널 아카이브 및 언론사 CMS 배포 (`exporter/`)
1. **표준 파일시스템 아카이브**: 지면별 `page_meta.json`, `page_full_transcript.txt`, `debug_overlay.jpg`, `articles/*.txt|*.md`, `visual_assets/*.jpg|*.png(RGBA)`, `standalone/*.jpg` 및 원클릭 ZIP 생성.
2. **ND소프트 언론사 CMS 대량 이관 패키지 (`ndsoft_exporter.py`)**: 국내 언론사·대학신문사 표준 CMS 규격인 UTF-8-SIG CSV + 플랫 `images/` 폴더 + HTML 본문 패키징.
3. **범용 웹 CMS REST 페이로드 (`cms_exporter.py`)**: WordPress, Ghost, Strapi 연동용 SHA-256 중복 방지 해시 포함 JSON/REST 배포.
4. **서버리스 정적 웹 아카이브 포털 (`static_site_generator.py`)**: 별도 DB 서버 없이 브라우저에서 즉시 전체 호수 열람·검색이 가능한 독립형 HTML5 아카이브 생성.
