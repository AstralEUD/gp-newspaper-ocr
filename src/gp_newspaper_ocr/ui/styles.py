"""DESIGN.md 공식 프론트엔드 가이드라인을 준수한 미니멀 SaaS UI 디자인 시스템.
- The 60-30-10 Color Rule (60% 뉴트럴 캔버스, 30% 서피스/경계선, 10% 로열 블루/스카이 액센트)
- 한글 타이포그래피 최적화 (Pretendard, break-keep, tracking-tight, leading-relaxed)
- Streamlit 네이티브 컴포넌트(버튼, 탭, 입력창, 메트릭, 사이드바)의 정밀 오버라이드
"""

SHADCN_CSS = """
<style>
@import url('https://cdn.jsdelivr.net/gh/orioncactus/pretendard/dist/web/static/pretendard.css');
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
    /* 60% 베이스 뉴트럴 */
    --canvas-bg: #fafafa;
    --card-bg: #ffffff;
    --border-default: #e4e4e7;
    --border-hover: #d4d4d8;
    
    /* 30% 타이포그래피 & 구조 */
    --text-primary: #18181b;
    --text-secondary: #71717a;
    --text-muted: #a1a1aa;
    
    /* 10% 로열 블루 & 스카이 액센트 */
    --primary-blue: #2563eb;
    --primary-blue-hover: #1d4ed8;
    --sky-accent: #0ea5e9;
    --sky-subdued: #f0f9ff;
    --sky-border: #bae6fd;
    --sky-text: #0369a1;
    --focus-ring: rgba(37, 99, 235, 0.15);
    
    /* 시맨틱 상태 컬러 */
    --success-bg: #ecfdf5;
    --success-border: #a7f3d0;
    --success-text: #047857;
    
    --warning-bg: #fffbeb;
    --warning-border: #fde68a;
    --warning-text: #b45309;
    
    --danger-bg: #fef2f2;
    --danger-border: #fecaca;
    --danger-text: #b91c1c;
}

/* =============================================================================
   1. 글로벌 타이포그래피 & 캔버스 렌더링
   ============================================================================= */
html, body, p, h1, h2, h3, h4, h5, h6, label, span:not([data-testid="stIconMaterial"]):not([class*="material"]) {
    font-family: "Pretendard Variable", Pretendard, -apple-system, BlinkMacSystemFont, system-ui, Roboto, "Helvetica Neue", "Segoe UI", "Apple SD Gothic Neo", "Malgun Gothic", sans-serif;
    -webkit-font-smoothing: antialiased !important;
    -moz-osx-font-smoothing: grayscale !important;
    letter-spacing: -0.015em;
    word-break: keep-all;
    overflow-wrap: break-word;
}

/* Material Symbols 아이콘 폰트 강제 보존 (글자 깨짐 및 ligature 겹침 원천 방지) */
[data-testid="stIconMaterial"], 
span[data-testid="stIconMaterial"],
i[class*="material"], 
span[class*="material"],
[class*="material-symbols"],
[class*="material-icons"] {
    font-family: "Material Symbols Rounded", "Material Icons", sans-serif !important;
    letter-spacing: normal !important;
    word-break: normal !important;
    white-space: nowrap !important;
    font-feature-settings: "liga" 1 !important;
    -webkit-font-feature-settings: "liga" 1 !important;
    text-transform: none !important;
    display: inline-block !important;
    direction: ltr !important;
}

.stApp {
    background-color: var(--canvas-bg) !important;
}

/* 사이드바 깔끔한 1px 경계선 */
section[data-testid="stSidebar"] {
    background-color: #ffffff !important;
    border-right: 1px solid var(--border-default) !important;
}
section[data-testid="stSidebar"] > div {
    padding-top: 1.5rem !important;
}

/* =============================================================================
   2. 버튼 시스템 (Button Specs - DESIGN.md Section 4.1)
   ============================================================================= */
/* Primary CTA Button (Deep Blue #2563EB) */
.stButton > button[kind="primary"] {
    background-color: var(--primary-blue) !important;
    border: 1px solid var(--primary-blue) !important;
    color: #ffffff !important;
    border-radius: 8px !important;
    padding: 8px 18px !important;
    font-weight: 500 !important;
    font-size: 14px !important;
    box-shadow: 0 1px 2px 0 rgba(0, 0, 0, 0.05) !important;
    transition: all 0.15s ease !important;
    outline: none !important;
}
.stButton > button[kind="primary"]:hover {
    background-color: var(--primary-blue-hover) !important;
    border-color: var(--primary-blue-hover) !important;
    box-shadow: 0 4px 6px -1px rgba(37, 99, 235, 0.2) !important;
}
.stButton > button[kind="primary"]:active {
    transform: scale(0.98) !important;
}

/* Secondary / Outline Button (Subtle Sky Hover) - .stButton으로 한정하여 상단 시스템 메뉴 파괴 방지 */
.stButton > button[kind="secondary"], .stButton > button:not([kind="primary"]) {
    background-color: #ffffff !important;
    border: 1px solid var(--border-default) !important;
    color: var(--text-primary) !important;
    border-radius: 8px !important;
    padding: 8px 18px !important;
    font-weight: 500 !important;
    font-size: 14px !important;
    box-shadow: 0 1px 2px 0 rgba(0, 0, 0, 0.04) !important;
    transition: all 0.15s ease !important;
    outline: none !important;
}
.stButton > button[kind="secondary"]:hover, .stButton > button:not([kind="primary"]):hover {
    border-color: var(--sky-border) !important;
    background-color: var(--sky-subdued) !important;
    color: var(--primary-blue-hover) !important;
}
.stButton > button[kind="secondary"]:active, .stButton > button:not([kind="primary"]):active {
    transform: scale(0.98) !important;
}

/* 포커스 링 */
.stButton > button:focus-visible, input:focus-visible, textarea:focus-visible {
    box-shadow: 0 0 0 3px var(--focus-ring) !important;
    outline: none !important;
}

/* 비활성화 버튼 스타일 (명확한 disabled 시각화) */
.stButton > button:disabled,
.stButton > button[disabled] {
    background-color: #f4f4f5 !important;
    border: 1px solid #e4e4e7 !important;
    color: #a1a1aa !important;
    cursor: not-allowed !important;
    box-shadow: none !important;
    transform: none !important;
    opacity: 0.65 !important;
}
.stButton > button:disabled:hover,
.stButton > button[disabled]:hover {
    background-color: #f4f4f5 !important;
    border-color: #e4e4e7 !important;
    color: #a1a1aa !important;
    box-shadow: none !important;
}

/* =============================================================================
   3. 탭 및 네비게이션 시스템 (Tabs - DESIGN.md Section 4.5)
   ============================================================================= */
div[data-baseweb="tab-list"] {
    background-color: #f4f4f5 !important;
    border: 1px solid var(--border-default) !important;
    border-radius: 12px !important;
    padding: 4px !important;
    gap: 4px !important;
    margin-bottom: 20px !important;
}

div[data-baseweb="tab-list"] button[role="tab"] {
    background-color: transparent !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 8px 18px !important;
    font-size: 13.5px !important;
    font-weight: 500 !important;
    color: var(--text-secondary) !important;
    transition: all 0.15s ease !important;
    outline: none !important;
}

div[data-baseweb="tab-list"] button[role="tab"]:hover {
    color: var(--text-primary) !important;
    background-color: rgba(255, 255, 255, 0.6) !important;
}

div[data-baseweb="tab-list"] button[role="tab"][aria-selected="true"] {
    background-color: #ffffff !important;
    color: var(--primary-blue) !important;
    font-weight: 600 !important;
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.08) !important;
}

div[data-baseweb="tab-highlight"] {
    display: none !important;
}

/* =============================================================================
   4. 입력 필드 및 드롭다운 (Form Inputs & Selectbox - DESIGN.md Section 4.2)
   ============================================================================= */
input[type="text"], input[type="password"], input[type="number"], textarea {
    background-color: #ffffff !important;
    border: 1px solid var(--border-default) !important;
    border-radius: 8px !important;
    color: var(--text-primary) !important;
    font-size: 14px !important;
    transition: all 0.15s ease !important;
}

input:focus, textarea:focus {
    border-color: var(--primary-blue) !important;
    box-shadow: 0 0 0 3px var(--focus-ring) !important;
    outline: none !important;
}

/* Selectbox 드롭다운 래퍼 정밀 제어 (텍스트 잘림 및 글씨 겹침 방지) */
div[data-baseweb="select"] {
    background-color: transparent !important;
    border-radius: 8px !important;
}

div[data-baseweb="select"] > div:first-child {
    background-color: #ffffff !important;
    border: 1px solid var(--border-default) !important;
    border-radius: 8px !important;
    color: var(--text-primary) !important;
    font-size: 14px !important;
    min-height: 42px !important;
    line-height: 1.4 !important;
    padding-top: 2px !important;
    padding-bottom: 2px !important;
    transition: all 0.15s ease !important;
}

div[data-baseweb="select"] > div:first-child:focus-within {
    border-color: var(--primary-blue) !important;
    box-shadow: 0 0 0 3px var(--focus-ring) !important;
}

/* 드롭다운 내부 텍스트 및 레이블 겹침 방지 */
div[data-baseweb="select"] div[role="combobox"] {
    display: flex !important;
    align-items: center !important;
    white-space: normal !important;
    word-break: break-all !important;
}

/* 드롭다운 옵션 팝오버 메뉴 */
ul[data-baseweb="menu"], div[data-baseweb="popover"] ul {
    background-color: #ffffff !important;
    border: 1px solid var(--border-default) !important;
    border-radius: 8px !important;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.08) !important;
    padding: 4px !important;
}

ul[data-baseweb="menu"] li, div[data-baseweb="popover"] li {
    border-radius: 6px !important;
    font-size: 13.5px !important;
    padding: 8px 12px !important;
    color: var(--text-primary) !important;
    word-break: break-all !important;
    line-height: 1.4 !important;
    display: block !important;
}

ul[data-baseweb="menu"] li:hover, div[data-baseweb="popover"] li:hover {
    background-color: var(--sky-subdued) !important;
    color: var(--primary-blue) !important;
}

/* =============================================================================
   5. 메트릭 & 카드 (Cards & KPI - DESIGN.md Section 4.4 & 4.6)
   ============================================================================= */
div[data-testid="stMetric"] {
    background: #ffffff !important;
    border: 1px solid var(--border-default) !important;
    border-radius: 10px !important;
    padding: 14px 18px !important;
    box-shadow: 0 1px 2px rgba(0, 0, 0, 0.03) !important;
}

div[data-testid="stMetricLabel"] {
    font-size: 12px !important;
    font-weight: 500 !important;
    color: var(--text-secondary) !important;
    text-transform: uppercase !important;
    letter-spacing: 0.02em !important;
}

div[data-testid="stMetricValue"] {
    font-size: 22px !important;
    font-weight: 700 !important;
    color: var(--text-primary) !important;
    letter-spacing: -0.02em !important;
}

/* =============================================================================
   6. 전용 SaaS 컴포넌트 클래스
   ============================================================================= */

/* 상단 히어로 헤더 */
.shadcn-hero {
    background: #ffffff;
    border: 1px solid var(--border-default);
    border-radius: 14px;
    padding: 22px 28px;
    margin-bottom: 20px;
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.03);
}
.logo-brand-header {
    display: flex;
    align-items: center;
    gap: 18px;
}
.logo-emblem-img {
    height: 48px;
    width: auto;
    border-radius: 6px;
    border: 1px solid var(--border-default);
}
.shadcn-hero-title {
    font-size: 1.55rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: var(--text-primary);
    margin: 0;
    line-height: 1.25;
}
.shadcn-hero-desc {
    font-size: 0.88rem;
    color: var(--text-secondary);
    margin-top: 5px;
    line-height: 1.5;
    word-break: keep-all;
}

/* AI 실시간 허브 컨테이너 */
.ai-hub-container {
    background: #ffffff;
    border: 1px solid var(--border-default);
    border-radius: 12px;
    padding: 18px 22px;
    margin-bottom: 20px;
    box-shadow: 0 1px 2px rgba(0, 0, 0, 0.03);
}
.ai-status-pulse {
    display: inline-block;
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background-color: #10b981;
    box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.6);
    animation: pulse-ring 2s infinite;
    margin-right: 6px;
}
@keyframes pulse-ring {
    0% { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.6); }
    70% { box-shadow: 0 0 0 6px rgba(16, 185, 129, 0); }
    100% { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0); }
}
.ai-kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 14px;
    margin-top: 14px;
}
.ai-kpi-card {
    background: #fafafa;
    border: 1px solid var(--border-default);
    border-radius: 8px;
    padding: 12px 16px;
    transition: all 0.15s ease;
}
.ai-kpi-card:hover {
    background: #ffffff;
    border-color: var(--sky-border);
    box-shadow: 0 2px 4px rgba(0,0,0,0.03);
}
.ai-kpi-label {
    font-size: 0.72rem;
    font-weight: 600;
    color: var(--text-secondary);
    text-transform: uppercase;
    letter-spacing: 0.03em;
}
.ai-kpi-value {
    font-size: 1.35rem;
    font-weight: 700;
    color: var(--text-primary);
    margin-top: 3px;
    letter-spacing: -0.02em;
}
.ai-kpi-sub {
    font-size: 0.75rem;
    color: var(--text-secondary);
    margin-top: 2px;
}

/* 정보 알림 배너 (Info Callout Box - DESIGN.md Section 4.4) */
.info-callout {
    display: flex;
    align-items: flex-start;
    gap: 12px;
    background: var(--sky-subdued);
    border: 1px solid var(--sky-border);
    border-radius: 12px;
    padding: 12px 16px;
    margin-bottom: 16px;
    color: var(--sky-text);
}
.info-callout-text {
    font-size: 0.85rem;
    line-height: 1.55;
    word-break: keep-all;
}

/* 뱃지 및 태그 (Badges & Pills - DESIGN.md Section 4.3) */
.shadcn-badge {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    border-radius: 9999px;
    border: 1px solid transparent;
    padding: 2px 9px;
    font-size: 11.5px;
    font-weight: 500;
    line-height: 1.3;
    white-space: nowrap;
}
.badge-default { background: var(--text-primary); color: #fafafa; }
.badge-secondary { background: #f4f4f5; color: var(--text-primary); border-color: var(--border-default); }
.badge-outline { background: #ffffff; border: 1px solid var(--border-default); color: var(--text-secondary); }
.badge-sky { background: var(--sky-subdued); border: 1px solid var(--sky-border); color: var(--sky-text); }
.badge-blue { background: var(--primary-blue); color: #ffffff; border-color: var(--primary-blue); }
.badge-success { background: var(--success-bg); border: 1px solid var(--success-border); color: var(--success-text); }
.badge-warning { background: var(--warning-bg); border: 1px solid var(--warning-border); color: var(--warning-text); }
.badge-danger  { background: var(--danger-bg); border: 1px solid var(--danger-border); color: var(--danger-text); }

/* 자동 감지 카드 (그라데이션 제거, 깔끔한 60-30-10 준수) */
.autodetect-card {
    background: #ffffff;
    border: 1px solid var(--border-default);
    border-radius: 12px;
    padding: 18px 22px;
    margin-bottom: 18px;
    box-shadow: 0 1px 2px rgba(0,0,0,0.03);
}
.autodetect-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 12px;
}
.autodetect-title {
    font-size: 1.05rem;
    font-weight: 700;
    color: var(--text-primary);
    display: flex;
    align-items: center;
    gap: 8px;
}
.autodetect-pill {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 3px 10px;
    border-radius: 20px;
    font-size: 0.775rem;
    font-weight: 600;
}
.autodetect-pill.new { background: var(--sky-subdued); color: var(--sky-text); border: 1px solid var(--sky-border); }
.autodetect-pill.dup { background: var(--danger-bg); color: var(--danger-text); border: 1px solid var(--danger-border); }
.autodetect-pill.ok { background: var(--success-bg); color: var(--success-text); border: 1px solid var(--success-border); }

/* 기사 메타데이터 칩 */
.article-meta-chip {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    background: #ffffff;
    border: 1px solid var(--border-default);
    border-radius: 6px;
    padding: 3px 9px;
    font-size: 0.78rem;
    font-weight: 500;
    color: var(--text-secondary);
    margin-right: 6px;
    margin-bottom: 6px;
}

/* 검색 결과 카드 */
.search-result-card {
    background: #ffffff;
    border: 1px solid var(--border-default);
    border-radius: 10px;
    padding: 18px 22px;
    margin-bottom: 14px;
    box-shadow: 0 1px 2px rgba(0,0,0,0.03);
    transition: all 0.15s ease;
}
.search-result-card:hover {
    border-color: var(--sky-border);
    box-shadow: 0 4px 12px rgba(14, 165, 233, 0.07);
}
.search-result-title {
    font-size: 1.1rem;
    font-weight: 700;
    color: var(--text-primary);
    margin-bottom: 4px;
    letter-spacing: -0.015em;
}
.search-result-meta {
    font-size: 0.78rem;
    color: var(--text-secondary);
    margin-bottom: 8px;
}
.search-result-snippet {
    font-size: 0.9rem;
    color: #3f3f46;
    line-height: 1.6;
}
.search-result-snippet mark {
    background-color: #fef08a;
    color: #713f12;
    padding: 1px 4px;
    border-radius: 4px;
    font-weight: 600;
}
.search-result-card.active {
    border-color: #0284c7;
    background: #f0f9ff;
    box-shadow: 0 4px 14px rgba(2, 132, 199, 0.12);
}

/* 기사 상세 뷰어 */
.article-detail-container {
    background: #ffffff;
    border: 1px solid var(--border-default);
    border-radius: 12px;
    padding: 24px 28px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.04);
}
.article-detail-masthead {
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 2px solid #18181b;
    padding-bottom: 10px;
    margin-bottom: 16px;
    font-size: 0.88rem;
    color: #52525b;
}
.article-detail-title {
    font-family: 'Pretendard', -apple-system, sans-serif;
    font-size: 1.55rem;
    font-weight: 800;
    line-height: 1.35;
    color: #09090b;
    margin-bottom: 8px;
    letter-spacing: -0.02em;
}
.article-detail-subtitle {
    font-size: 1.05rem;
    font-weight: 600;
    color: #4b5563;
    line-height: 1.45;
    margin-bottom: 14px;
    padding-bottom: 12px;
    border-bottom: 1px dashed var(--border-default);
}
.article-detail-meta {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    font-size: 0.82rem;
    color: #71717a;
    margin-bottom: 20px;
}
.article-detail-body {
    font-size: 0.98rem;
    line-height: 1.85;
    color: #1f2937;
    letter-spacing: -0.01em;
    white-space: pre-line;
    word-break: keep-all;
    background: #fafafa;
    border-radius: 8px;
    padding: 18px 20px;
    border: 1px solid #f4f4f5;
}
.article-photo-card {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 10px;
    margin-bottom: 14px;
    text-align: center;
}
.article-photo-caption {
    font-size: 0.82rem;
    color: #64748b;
    margin-top: 8px;
    font-style: italic;
}

/* AI 교열 및 오독 검증 카드 */
.verification-card {
    background: #ffffff;
    border: 1px solid var(--border-default);
    border-left: 3px solid var(--primary-blue);
    border-radius: 8px;
    padding: 12px 16px;
    margin-bottom: 10px;
}
.verification-card.has-error {
    background: var(--warning-bg);
    border-color: var(--warning-border);
    border-left-color: var(--warning-text);
}
.verification-diff-row {
    display: flex;
    align-items: center;
    gap: 10px;
    margin: 5px 0;
    font-size: 0.88rem;
}
.diff-orig {
    color: var(--danger-text);
    text-decoration: line-through;
    background: #fee2e2;
    padding: 2px 6px;
    border-radius: 4px;
    font-family: 'JetBrains Mono', monospace;
}
.diff-arrow {
    color: var(--text-muted);
    font-weight: 700;
}
.diff-corr {
    color: var(--success-text);
    font-weight: 600;
    background: #dcfce7;
    padding: 2px 6px;
    border-radius: 4px;
    font-family: 'JetBrains Mono', monospace;
}
.diff-reason {
    color: var(--text-secondary);
    font-size: 0.78rem;
}

/* 라이브 CMS 웹 기사 뷰어 */
.cms-article-preview {
    background: #ffffff;
    border: 1px solid var(--border-default);
    border-radius: 12px;
    padding: 32px 38px;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.04);
    max-width: 800px;
    margin: 0 auto;
}
.cms-article-headline {
    font-size: 1.85rem;
    font-weight: 800;
    letter-spacing: -0.025em;
    line-height: 1.3;
    color: var(--text-primary);
    margin-bottom: 10px;
}
.cms-article-subtitle {
    font-size: 1.05rem;
    font-weight: 500;
    color: #52525b;
    line-height: 1.5;
    margin-bottom: 18px;
    border-left: 3px solid var(--primary-blue);
    padding-left: 12px;
}
.cms-article-byline {
    font-size: 0.85rem;
    color: var(--text-secondary);
    padding-bottom: 16px;
    border-bottom: 1px solid var(--border-default);
    margin-bottom: 22px;
    display: flex;
    justify-content: space-between;
}
.cms-article-body {
    font-size: 1.02rem;
    line-height: 1.8;
    color: #27272a;
    font-weight: 400;
}
.cms-article-body p {
    margin-bottom: 1.3rem;
}

/* 누끼 투명 PNG 체크보드 */
.checkerboard-box {
    background-color: #ffffff;
    background-image: 
        linear-gradient(45deg, #f4f4f5 25%, transparent 25%),
        linear-gradient(-45deg, #f4f4f5 25%, transparent 25%),
        linear-gradient(45deg, transparent 75%, #f4f4f5 75%),
        linear-gradient(-45deg, transparent 75%, #f4f4f5 75%);
    background-size: 16px 16px;
    background-position: 0 0, 0 8px, 8px -8px, -8px 0px;
    border-radius: 8px;
    border: 1px solid var(--border-default);
    padding: 10px;
    display: flex;
    justify-content: center;
    align-items: center;
}

/* 실시간 배치 콘솔 터미널 */
.live-console-box {
    background-color: #0f172a;
    color: #e2e8f0;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", "Courier New", monospace;
    font-size: 0.8rem;
    line-height: 1.6;
    padding: 14px 16px;
    border-radius: 8px;
    border: 1px solid #1e293b;
    max-height: 260px;
    overflow-y: auto;
    white-space: pre-wrap;
    word-break: break-all;
    box-shadow: inset 0 2px 4px rgba(0, 0, 0, 0.4);
}
.live-console-line {
    display: flex;
    gap: 8px;
    margin-bottom: 2px;
}
.live-console-ts {
    color: #64748b;
    user-select: none;
    font-size: 0.75rem;
}
.live-console-msg {
    color: #38bdf8;
}
.live-console-msg.success {
    color: #4ade80;
}
.live-console-msg.warn {
    color: #fbbf24;
}
.live-console-msg.error {
    color: #f87171;
}

/* 워크플로우 탭 안내 설명 */
.workflow-nav-desc {
    font-size: 0.85rem;
    color: var(--text-secondary);
    margin-bottom: 16px;
    line-height: 1.5;
    word-break: keep-all;
}
</style>
"""
