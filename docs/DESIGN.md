# Frontend Design & UI/UX Guidelines (DESIGN.md)

이 문서는 AI 에이전트(Antigravity 등) 및 프론트엔드 개발자가 일관되고 정돈된 고품질 웹 애플리케이션을 구축하기 위한 공식 디자인 시스템 가이드입니다. **한글 타이포그래피 최적화**와 **모던 블루/스카이블루 액센트**를 결합한 미니멀 SaaS UI(Linear, Toss, Vercel 스타일)를 지향합니다.

---

## 1. 핵심 디자인 철학 (Design Principles)

1. **The 60-30-10 Color Rule**: 
   - **60% 베이스 뉴트럴** (화이트/연회색 캔버스)
   - **30% 구조 및 콘텐츠** (카드 서피스, 다크 그레이 텍스트, 경계선)
   - **10% 블루/스카이 액센트** (핵심 액션, 상태 표시, 활성 탭, 포커스 링)
   - *절대 배경 전체를 파란색으로 칠하거나 과도한 원색 그라데이션을 남발하지 않습니다.*
2. **Subtle & Crisp Boundaries**: 무거운 그림자나 두꺼운 외곽선 대신 `1px`의 미세 보더(`border-zinc-200`, `dark:border-zinc-800`)와 은은한 스카이 틴트(Tint)로 깊이감을 표현합니다.
3. **Flawless Hangul Display**: 라틴 폰트 기준의 기본값을 탈피하여 한국어의 네모꼴 글자 형태, 굵기 대비, 어절 단위 줄바꿈을 완벽히 보정합니다.
4. **Delightful Micro-interactions**: 모든 대화형 요소는 5가지 상태(`default`, `hover`, `active`, `focus-visible`, `disabled`)와 $0.15\text{s} \sim 0.2\text{s}$의 부드러운 트랜지션을 가집니다.

---

## 2. 컬러 시스템 (Color System & Blue Palette)

무채색(Zinc/Slate)의 담백한 베이스 위에 신뢰감을 주는 **로열 블루(Primary)**와 생동감을 더하는 **스카이 블루(Accent)**를 계층적으로 조합합니다.

### 2.1 블루 & 스카이 컬러 팔레트 토큰

| 역할 | Tailwind Class | HEX | 용도 |
| :--- | :--- | :--- | :--- |
| **Primary Blue** | `blue-600` / `dark:blue-500` | `#2563EB` | 메인 CTA 버튼, 활성 탭 텍스트, 주요 링크 |
| **Primary Hover** | `blue-700` / `dark:blue-400` | `#1D4ED8` | Primary 버튼 마우스 호버 상태 |
| **Sky Accent** | `sky-500` / `dark:sky-400` | `#0EA5E9` | 상태 뱃지, 프로그레스 바, 인포 그래픽 강조 |
| **Sky Subdued (배경)** | `sky-50` / `dark:sky-950/40` | `#F0F9FF` | 인포 배너 배경, 액티브 리스트 항목, 태그 배경 |
| **Sky Border** | `sky-200` / `dark:sky-800/60` | `#BAE6FD` | 스카이 컴포넌트 외곽선, 강조 카드 보더 |
| **Focus Ring** | `ring-blue-500/20` | `rgba(37,99,235,0.2)` | 키보드 탭 및 입력창 포커스 아웃라인 |

### 2.2 뉴트럴 베이스 (Neutral Base)

* **Canvas Background (배경)**
  * Light: `bg-zinc-50` (기본 캔버스), `bg-white` (카드/서피스)
  * Dark: `bg-zinc-950` (캔버스), `bg-zinc-900` (카드/서피스)
* **Borders (경계선)**
  * Default: `border-zinc-200` (`dark:border-zinc-800`)
  * Interactive Hover: `hover:border-zinc-300` (`dark:hover:border-zinc-700`)
  * Active/Focus: `border-blue-500` (`dark:border-blue-400`)
* **Typography Text**
  * Primary (본문/제목): `text-zinc-900` / `dark:text-zinc-50`
  * Secondary (설명/보조): `text-zinc-500` / `dark:text-zinc-400`
  * Subdued / Placeholder: `text-zinc-400` / `dark:text-zinc-600`

### 2.3 시맨틱 상태 컬러

* **Info (정보):** `text-sky-700 bg-sky-50 border-sky-200 dark:text-sky-300 dark:bg-sky-950/50 dark:border-sky-800`
* **Success (성공):** `text-emerald-700 bg-emerald-50 border-emerald-200 dark:text-emerald-300 dark:bg-emerald-950/50`
* **Warning (경고):** `text-amber-700 bg-amber-50 border-amber-200 dark:text-amber-300 dark:bg-amber-950/50`
* **Destructive (위험/삭제):** `text-rose-700 bg-rose-50 border-rose-200 dark:text-rose-300 dark:bg-rose-950/50`

---

## 3. 한글 타이포그래피 시스템 (Korean Typography)

한글 서체는 시각적 밀도가 높으므로 영문보다 넓은 행간(`leading`)과 미세한 음수 자간(`tracking-tight`)을 필수로 적용해야 정갈한 인상을 줍니다.

### 3.1 폰트 스택

```css
font-family:
  "Pretendard Variable",
  Pretendard,
  -apple-system,
  BlinkMacSystemFont,
  system-ui,
  Roboto,
  "Helvetica Neue",
  "Segoe UI",
  "Apple SD Gothic Neo",
  "Malgun Gothic",
  sans-serif;
```

### 3.2 필수 텍스트 렌더링 규칙

* **단어 줄바꿈 고정 (Word Breaking)**: 모든 한글 단락과 제목에 `break-keep`과 `break-words`를 강제합니다. (모바일에서 한 글자만 다음 줄로 떨어지는 현상 방지)
* **안티앨리어싱**: `antialiased`를 루트에 기본 적용합니다.
* **가독 가중치**: 한글은 300 이하 굵기에서 획 왜곡이 발생하므로, 본문은 최소 `font-normal(400)` 이상, 중간 강조는 `font-medium(500)`을 사용합니다.

### 3.3 타이포그래피 위계 스케일

| 위계 | Tailwind 유틸리티 클래스 | Weight | 행간 / 자간 |
| :--- | :--- | :--- | :--- |
| **H1 (대제목)** | `text-2xl sm:text-3xl font-bold tracking-tight text-zinc-900 dark:text-zinc-50` | 700 | `leading-tight tracking-[-0.02em]` |
| **H2 (섹션 제목)** | `text-lg sm:text-xl font-semibold tracking-tight text-zinc-900 dark:text-zinc-100` | 600 | `leading-snug tracking-[-0.015em]` |
| **H3 (카드 헤더)** | `text-base font-semibold text-zinc-800 dark:text-zinc-200` | 600 | `leading-normal` |
| **Body (일반 본문)** | `text-sm leading-relaxed text-zinc-600 dark:text-zinc-400 break-keep` | 400 | `leading-relaxed tracking-normal` |
| **Small (보조 설명)** | `text-xs leading-normal text-zinc-500 dark:text-zinc-500` | 400 | `leading-normal` |
| **Caption / Badge** | `text-[11px] font-medium tracking-wide` | 500 | `leading-none` |

---

## 4. 컴포넌트 표준 구현 명세 (UI Component Specs)

### 4.1 버튼 시스템 (Buttons)

한글 텍스트는 영문보다 글자 수가 적어 탭 영역이 좁아지기 쉬우므로, 넉넉한 가로 패딩(`px-4`)을 유지합니다.

```html
<!-- Primary Button (Deep Blue) -->
<button class="inline-flex items-center justify-center gap-2 rounded-lg bg-blue-600 px-4 py-2 text-sm font-medium text-white shadow-sm transition-all duration-150 hover:bg-blue-700 active:scale-[0.98] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-500 focus-visible:ring-offset-2 disabled:pointer-events-none disabled:opacity-50 dark:bg-blue-600 dark:hover:bg-blue-500">
  <svg class="size-4"><!-- icon --></svg>
  새 프로젝트 생성
</button>

<!-- Secondary / Outline Button (Subtle Blue Hover) -->
<button class="inline-flex items-center justify-center gap-2 rounded-lg border border-zinc-200 bg-white px-4 py-2 text-sm font-medium text-zinc-700 shadow-sm transition-all duration-150 hover:border-blue-200 hover:bg-sky-50/50 hover:text-blue-700 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-500 disabled:pointer-events-none disabled:opacity-50 dark:border-zinc-800 dark:bg-zinc-900 dark:text-zinc-300 dark:hover:border-sky-900 dark:hover:bg-sky-950/30 dark:hover:text-sky-400">
  목록으로 돌아가기
</button>

<!-- Ghost / Subdued Sky Button -->
<button class="inline-flex items-center justify-center rounded-lg px-3 py-1.5 text-sm font-medium text-blue-600 transition-colors hover:bg-sky-50 active:bg-sky-100 dark:text-sky-400 dark:hover:bg-sky-950/40">
  자세히 보기 →
</button>
```

### 4.2 입력 필드 (Form Inputs)

입력 시 블루 링과 스카이 틴트로 사용자의 시선을 부드럽게 유도합니다.

```html
<div class="flex flex-col gap-1.5">
  <label class="text-sm font-medium text-zinc-700 dark:text-zinc-300">
    워크스페이스 이름 <span class="text-rose-500">*</span>
  </label>
  <div class="relative">
    <input 
      type="text" 
      placeholder="예: 마케팅 팀 대시보드" 
      class="h-10 w-full rounded-lg border border-zinc-200 bg-white px-3.5 py-2 text-sm text-zinc-900 placeholder:text-zinc-400 transition-all focus:border-blue-500 focus:outline-none focus:ring-4 focus:ring-blue-500/10 dark:border-zinc-800 dark:bg-zinc-900 dark:text-zinc-50 dark:placeholder:text-zinc-500 dark:focus:border-blue-400 dark:focus:ring-blue-400/20"
    />
  </div>
  <p class="text-xs text-zinc-500 dark:text-zinc-400">팀원들과 공유할 프로젝트의 기본 이름을 입력해 주세요.</p>
</div>
```

### 4.3 뱃지 및 태그 (Badges & Pills)

상태 및 카테고리 표시는 채도가 낮은 스카이/블루 톤을 적용하여 본문 흐름을 방해하지 않습니다.

```html
<!-- Sky Subdued Badge (추천/새로운 기능) -->
<span class="inline-flex items-center gap-1.5 rounded-full border border-sky-200/80 bg-sky-50 px-2.5 py-0.5 text-xs font-medium text-sky-700 dark:border-sky-800/60 dark:bg-sky-950/50 dark:text-sky-300">
  <span class="size-1.5 rounded-full bg-sky-500"></span>
  실시간 연동 중
</span>

<!-- Blue Solid Badge (카운터/강조) -->
<span class="inline-flex items-center rounded-md bg-blue-600 px-2 py-0.5 text-xs font-semibold text-white">
  NEW
</span>
```

### 4.4 정보 알림 배너 (Info Callout Box)

```html
<div class="flex items-start gap-3 rounded-xl border border-sky-200/80 bg-sky-50/60 p-4 text-sky-950 dark:border-sky-900/50 dark:bg-sky-950/20 dark:text-sky-200">
  <svg class="size-5 shrink-0 text-sky-600 dark:text-sky-400"><!-- info icon --></svg>
  <div class="text-sm leading-relaxed break-keep">
    <strong class="font-semibold text-sky-900 dark:text-sky-100">안내 사항:</strong>
    설정하신 알림은 매주 월요일 오전 9시에 지정된 이메일로 자동 발송돼요.
  </div>
</div>
```

### 4.5 탭 및 네비게이션 (Navigation Tabs)

활성 탭에 하단 인디케이터나 부드러운 스카이 배경 필을 적용합니다.

```html
<nav class="flex space-x-1 rounded-xl border border-zinc-200 bg-zinc-50/50 p-1 dark:border-zinc-800 dark:bg-zinc-900/50">
  <!-- Active Tab -->
  <button class="inline-flex items-center rounded-lg bg-white px-3.5 py-1.5 text-sm font-medium text-blue-600 shadow-sm transition dark:bg-zinc-800 dark:text-sky-400">
    전체 보기
  </button>
  <!-- Inactive Tab -->
  <button class="inline-flex items-center rounded-lg px-3.5 py-1.5 text-sm font-medium text-zinc-600 hover:bg-white/60 hover:text-zinc-900 transition dark:text-zinc-400 dark:hover:bg-zinc-800/50 dark:hover:text-zinc-200">
    분석 보고서
  </button>
</nav>
```

### 4.6 스켈레톤 및 빈 상태 (Skeleton & Empty States)

* **스켈레톤:** `animate-pulse bg-zinc-200/70 dark:bg-zinc-800 rounded` (푸른빛을 섞지 않고 차분한 회색 유지).
* **빈 상태(Empty State):** 원형 아이콘 백그라운드에 `bg-sky-50 text-sky-600`을 적용하여 화면이 텅 비어 보이지 않게 포인트 부여.

---

## 5. 한글 UX 마이크로카피 표준 (UX Writing)

1. **친근하고 정중한 '해요체' 기본 적용**:
   * 대화상자 및 안내 문구: "데이터를 성공적으로 불러왔어요.", "새 문서를 등록해 보세요."
   * 딱딱한 시스템 메시지 지양: "정상 처리되었습니다" 대신 "변경 내용이 저장되었어요."
2. **명사형 간결 레이블**:
   * 네비게이션, 테이블 컬럼 헤더, 환경설정 탭은 불필요한 조사 없이 명사형 종결 ("계정 정보", "보안 정책", "결제 내역").
3. **버튼 레이블 표준화**:
   * 주요 액션: 동사형 종결 ("저장하기", "초대장 보내기", "다운로드")
   * 취소 및 닫기: 단순 명사형 ("취소", "닫기")
4. **에러 및 가이드 메시지 2단계 구성**:
   * **[문제 상황 설명]** + **[해결을 위한 권장 행동 제시]**
   * Bad: `조회 결과 없음.`
   * Good: `조건에 일치하는 결과가 없어요. 검색어나 필터 조건을 변경해 보세요.`

---

## 6. Antigravity AI 에이전트 전용 체크리스트

### DO (반드시 준수)
- [x] **줄바꿈 방어**: 텍스트 컨테이너에 `break-keep break-words` 클래스를 누락 없이 선언할 것.
- [x] **8pt 그리드**: 마진/패딩/간격에 `p-2`, `p-4`, `p-6`, `gap-3`, `gap-4` 등 정형화된 유틸리티만 사용할 것.
- [x] **블루 액센트 절제**: 한 화면 내에서 `blue-600` 이상의 진한 블루 면적이 $10\%$를 넘지 않도록 주요 버튼과 활성 앵커에만 국한할 것.
- [x] **포커스 링**: 모든 상호작용 요소에 `focus-visible:ring-2 focus-visible:ring-blue-500` 접근성 스타일을 보장할 것.
- [x] **아이콘 일관성**: `lucide-react`를 기본으로 하고 기본 크기는 `size-4` (16px) 또는 `size-5` (20px)로 맞출 것.

### DON'T (절대 금지)
- [ ] 촌스러운 원색 그라데이션(`bg-gradient-to-r from-blue-500 to-indigo-500` 등) 남발 금지.
- [ ] 카드 전체 배경을 진한 파란색이나 밝은 하늘색으로 칠하는 행위 금지 (카드는 반드시 `white` 또는 `zinc-900` 베이스).
- [ ] 번역기 특유의 어색한 어투 ("너의 설정", "성공적으로 실행되어짐") 금지.
- [ ] 한글 모바일 뷰에서 글자가 단어 중간에 어색하게 끊기는 현상 방치 금지.