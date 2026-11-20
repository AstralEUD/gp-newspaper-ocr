"""DESIGN.md 공식 프론트엔드 가이드라인을 준수한 미니멀 SaaS UI 디자인 시스템.
- The 60-30-10 Color Rule (60% 뉴트럴 캔버스, 30% 서피스/경계선, 10% 로열 블루/스카이 액센트)
- 한글 타이포그래피 최적화 (Pretendard, break-keep, tracking-tight, leading-relaxed)
- Streamlit 네이티브 컴포넌트(버튼, 다운로드, 폼 제출, 탭, 입력창, 익스팬더, 사이드바) 정밀 스타일링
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
    --text-secondary: #52525b;
    --text-muted: #71717a;

    /* 10% 로열 블루 & 스카이 액센트 */
    --primary-blue: #2563eb;
    --primary-blue-hover: #1d4ed8;
    --sky-accent: #0ea5e9;
    --sky-subdued: #f0f9ff;
    --sky-border: #bae6fd;
    --sky-text: #0369a1;
    --focus-ring: rgba(37, 99, 235, 0.16);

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
   1. 글로벌 타이포그래피 & 레이아웃 여백 최적화
   ============================================================================= */
html, body, p, h1, h2, h3, h4, h5, h6, label, span:not([data-testid="stIconMaterial"]):not([class*="material"]) {
    font-family: "Pretendard Variable", Pretendard, -apple-system, BlinkMacSystemFont, system-ui, Roboto, "Helvetica Neue", "Segoe UI", "Apple SD Gothic Neo", "Malgun Gothic", sans-serif;
    -webkit-font-smoothing: antialiased !important;
    -moz-osx-font-smoothing: grayscale !important;
    letter-spacing: -0.015em;
    word-break: keep-all;
    overflow-wrap: break-word;
}

/* Material Symbols 아이콘 폰트 강제 보존 */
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

.block-container {
    padding-top: 1.5rem !important;
    padding-bottom: 3rem !important;
    max-width: 1440px !important;
}

hr {
    margin: 1rem 0 !important;
    border-color: var(--border-default) !important;
    opacity: 0.85 !important;
}

/* 사이드바 1px 경계선 및 정돈된 패딩 */
section[data-testid="stSidebar"] {
    background-color: #ffffff !important;
    border-right: 1px solid var(--border-default) !important;
}
section[data-testid="stSidebar"] > div {
    padding-top: 1.25rem !important;
}

/* =============================================================================
   2. 버튼 시스템 (.stButton / .stDownloadButton / .stFormSubmitButton 통합)
   ============================================================================= */
.stButton > button[kind="primary"],
.stFormSubmitButton > button[kind="primary"] {
    background-color: var(--primary-blue) !important;
    border: 1px solid var(--primary-blue) !important;
    color: #ffffff !important;
    border-radius: 8px !important;
    padding: 8px 16px !important;
    font-weight: 600 !important;
    font-size: 13.5px !important;
    box-shadow: 0 1px 2px 0 rgba(0, 0, 0, 0.05) !important;
    transition: all 0.15s ease !important;
    outline: none !important;
}
.stButton > button[kind="primary"]:hover,
.stFormSubmitButton > button[kind="primary"]:hover {
    background-color: var(--primary-blue-hover) !important;
    border-color: var(--primary-blue-hover) !important;
    box-shadow: 0 4px 8px -2px rgba(37, 99, 235, 0.25) !important;
}
.stButton > button[kind="primary"]:active,
.stFormSubmitButton > button[kind="primary"]:active {
    transform: scale(0.985) !important;
}

.stButton > button[kind="secondary"],
.stButton > button:not([kind="primary"]),
.stDownloadButton > button,
.stFormSubmitButton > button:not([kind="primary"]) {
    background-color: #ffffff !important;
    border: 1px solid var(--border-default) !important;
    color: var(--text-primary) !important;
    border-radius: 8px !important;
    padding: 8px 16px !important;
    font-weight: 500 !important;
    font-size: 13.5px !important;
    box-shadow: 0 1px 2px 0 rgba(0, 0, 0, 0.03) !important;
    transition: all 0.15s ease !important;
    outline: none !important;
}
.stButton > button[kind="secondary"]:hover,
.stButton > button:not([kind="primary"]):hover,
.stDownloadButton > button:hover,
.stFormSubmitButton > button:not([kind="primary"]):hover {
    border-color: var(--sky-border) !important;
    background-color: var(--sky-subdued) !important;
    color: var(--primary-blue-hover) !important;
}
.stButton > button[kind="secondary"]:active,
.stButton > button:not([kind="primary"]):active,
.stDownloadButton > button:active {
    transform: scale(0.985) !important;
}

.stButton > button:focus-visible,
.stDownloadButton > button:focus-visible,
input:focus-visible,
textarea:focus-visible {
    box-shadow: 0 0 0 3px var(--focus-ring) !important;
    outline: none !important;
}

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

/* =============================================================================
   3. 탭, 익스팬더, 프로그레스 바 스타일링
   ============================================================================= */
div[data-baseweb="tab-list"] {
    background-color: #f4f4f5 !important;
    border: 1px solid var(--border-default) !important;
    border-radius: 10px !important;
    padding: 4px !important;
    gap: 4px !important;
    flex-wrap: wrap !important;
    margin-bottom: 16px !important;
}

div[data-baseweb="tab-list"] button[role="tab"] {
    background-color: transparent !important;
    border: none !important;
    border-radius: 7px !important;
    padding: 7px 16px !important;
    font-size: 13.5px !important;
    font-weight: 500 !important;
    color: var(--text-secondary) !important;
    transition: all 0.15s ease !important;
    outline: none !important;
}

div[data-baseweb="tab-list"] button[role="tab"]:hover {
    color: var(--text-primary) !important;
    background-color: rgba(255, 255, 255, 0.7) !important;
}

div[data-baseweb="tab-list"] button[role="tab"][aria-selected="true"] {
    background-color: #ffffff !important;
    color: var(--primary-blue) !important;
    font-weight: 600 !important;
    box-shadow: 0 1px 2px rgba(0, 0, 0, 0.06) !important;
}

div[data-baseweb="tab-highlight"] {
    display: none !important;
}

/* Expander 카드화 */
div[data-testid="stExpander"] {
    background-color: #ffffff !important;
    border: 1px solid var(--border-default) !important;
    border-radius: 10px !important;
    overflow: hidden !important;
    box-shadow: 0 1px 2px rgba(0, 0, 0, 0.02) !important;
}
div[data-testid="stExpander"] summary {
    font-size: 13.5px !important;
    font-weight: 600 !important;
    color: var(--text-primary) !important;
    padding: 10px 14px !important;
}

/* Progress Bar */
div[data-testid="stProgress"] > div > div > div > div {
    background-color: var(--primary-blue) !important;
    border-radius: 999px !important;
}

/* =============================================================================
   4. 입력 필드 및 드롭다운
   ============================================================================= */
input[type="text"], input[type="password"], input[type="number"], textarea {
    background-color: #ffffff !important;
    border: 1px solid var(--border-default) !important;
    border-radius: 8px !important;
    color: var(--text-primary) !important;
    font-size: 13.5px !important;
    transition: all 0.15s ease !important;
}

input:focus, textarea:focus {
    border-color: var(--primary-blue) !important;
    box-shadow: 0 0 0 3px var(--focus-ring) !important;
    outline: none !important;
}

div[data-baseweb="select"] {
    background-color: transparent !important;
    border-radius: 8px !important;
}

div[data-baseweb="select"] > div:first-child {
    background-color: #ffffff !important;
    border: 1px solid var(--border-default) !important;
    border-radius: 8px !important;
    color: var(--text-primary) !important;
    font-size: 13.5px !important;
    min-height: 40px !important;
    line-height: 1.4 !important;
    padding-top: 2px !important;
    padding-bottom: 2px !important;
    transition: all 0.15s ease !important;
}

div[data-baseweb="select"] > div:first-child:focus-within {
    border-color: var(--primary-blue) !important;
    box-shadow: 0 0 0 3px var(--focus-ring) !important;
}

div[data-baseweb="select"] div[role="combobox"] {
    display: flex !important;
    align-items: center !important;
    white-space: normal !important;
    word-break: break-all !important;
}

ul[data-baseweb="menu"], div[data-baseweb="popover"] ul {
    background-color: #ffffff !important;
    border: 1px solid var(--border-default) !important;
    border-radius: 8px !important;
    box-shadow: 0 6px 16px rgba(0, 0, 0, 0.08) !important;
    padding: 4px !important;
}

ul[data-baseweb="menu"] li, div[data-baseweb="popover"] li {
    border-radius: 6px !important;
    font-size: 13px !important;
    padding: 7px 11px !important;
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
   5. KPI 카드 & 메트릭 (.shadcn-card 복원 포함)
   ============================================================================= */
div[data-testid="stMetric"] {
    background: #ffffff !important;
    border: 1px solid var(--border-default) !important;
    border-radius: 10px !important;
    padding: 12px 16px !important;
    box-shadow: 0 1px 2px rgba(0, 0, 0, 0.02) !important;
}

div[data-testid="stMetricLabel"] {
    font-size: 11.5px !important;
    font-weight: 600 !important;
    color: var(--text-muted) !important;
    letter-spacing: 0.01em !important;
}

div[data-testid="stMetricValue"] {
    font-size: 20px !important;
    font-weight: 700 !important;
    color: var(--text-primary) !important;
    font-variant-numeric: tabular-nums !important;
    letter-spacing: -0.02em !important;
}

/* 누락되어 있던 .shadcn-card 계열 클래스 완성 */
.shadcn-card {
    background: #ffffff;
    border: 1px solid var(--border-default);
    border-radius: 10px;
    padding: 14px 18px;
    margin-bottom: 12px;
    box-shadow: 0 1px 2px rgba(0, 0, 0, 0.02);
    transition: border-color 0.15s ease, box-shadow 0.15s ease;
}
.shadcn-card:hover {
    border-color: var(--border-hover);
    box-shadow: 0 2px 6px rgba(0, 0, 0, 0.04);
}
.shadcn-card-title {
    font-size: 0.76rem;
    font-weight: 600;
    color: var(--text-muted);
    letter-spacing: 0.01em;
    margin-bottom: 4px;
}
.shadcn-card-value {
    font-size: 1.55rem;
    font-weight: 700;
    color: var(--text-primary);
    font-variant-numeric: tabular-nums;
    letter-spacing: -0.025em;
    line-height: 1.2;
}
.shadcn-card-sub {
    font-size: 0.75rem;
    color: var(--text-muted);
    margin-top: 4px;
}

/* =============================================================================
   6. 통합 스튜디오 상단 헤더 & KPI 바 (.studio-top-bar)
   ============================================================================= */
.studio-top-bar {
    background: #ffffff;
    border: 1px solid var(--border-default);
    border-radius: 12px;
    padding: 18px 22px 14px;
    margin-bottom: 16px;
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.03);
}
.studio-brand-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px;
    padding-bottom: 14px;
    border-bottom: 1px solid #f4f4f5;
}
.logo-brand-header {
    display: flex;
    align-items: center;
    gap: 14px;
}
.logo-emblem-img {
    height: 44px;
    width: auto;
    border-radius: 8px;
    border: 1px solid var(--border-default);
}
.shadcn-hero-title {
    font-size: 1.32rem;
    font-weight: 700;
    letter-spacing: -0.025em;
    color: var(--text-primary);
    margin: 0;
    line-height: 1.25;
}
.shadcn-hero-desc {
    font-size: 0.82rem;
    color: var(--text-muted);
    margin-top: 3px;
    line-height: 1.45;
    word-break: keep-all;
}
.studio-engine-pills {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 6px;
}

.ai-status-pulse {
    display: inline-block;
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background-color: #10b981;
    box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.6);
    animation: pulse-ring 2s infinite;
}
@keyframes pulse-ring {
    0% { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.6); }
    70% { box-shadow: 0 0 0 6px rgba(16, 185, 129, 0); }
    100% { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0); }
}

.ai-kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 12px;
    margin-top: 14px;
}
.ai-kpi-card {
    background: #fafafa;
    border: 1px solid var(--border-default);
    border-radius: 8px;
    padding: 11px 14px;
    transition: all 0.15s ease;
}
.ai-kpi-card:hover {
    background: #ffffff;
    border-color: var(--sky-border);
    box-shadow: 0 2px 4px rgba(0, 0, 0, 0.03);
}
.ai-kpi-label {
    font-size: 0.72rem;
    font-weight: 600;
    color: var(--text-muted);
    letter-spacing: 0.02em;
}
.ai-kpi-value {
    font-size: 1.3rem;
    font-weight: 700;
    color: var(--text-primary);
    font-variant-numeric: tabular-nums;
    margin-top: 2px;
    letter-spacing: -0.02em;
}
.ai-kpi-sub {
    font-size: 0.73rem;
    color: var(--text-muted);
    margin-top: 2px;
}

.studio-pipeline-strip {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 12px;
    padding-top: 10px;
    border-top: 1px solid #f4f4f5;
    font-size: 0.77rem;
    color: var(--text-secondary);
}

/* =============================================================================
   7. 사이드바 정밀 상태 카드 & 통계 그리드
   ============================================================================= */
.sidebar-brand-box {
    text-align: center;
    margin-top: 6px;
    margin-bottom: 12px;
}
.sidebar-brand-title {
    font-size: 0.94rem;
    color: var(--text-primary);
    font-weight: 700;
    letter-spacing: -0.02em;
}
.sidebar-brand-sub {
    font-size: 0.74rem;
    color: var(--text-muted);
    font-weight: 500;
    margin-top: 2px;
}
.sidebar-section-card {
    background: #fafafa;
    border: 1px solid var(--border-default);
    border-radius: 10px;
    padding: 11px 12px;
    margin-bottom: 10px;
}
.sidebar-section-title {
    font-size: 0.74rem;
    font-weight: 700;
    color: var(--text-secondary);
    letter-spacing: 0.01em;
    margin-bottom: 8px;
    display: flex;
    align-items: center;
    justify-content: space-between;
}
.sidebar-kv-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
    font-size: 0.77rem;
    padding: 3px 0;
    border-bottom: 1px dashed #e4e4e7;
}
.sidebar-kv-row:last-of-type {
    border-bottom: none;
}
.sidebar-kv-label {
    color: var(--text-muted);
    font-weight: 500;
    white-space: nowrap;
}
.sidebar-kv-val {
    color: var(--text-primary);
    font-weight: 600;
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 0.73rem;
    text-align: right;
    overflow: hidden;
    text-overflow: ellipsis;
}
.sidebar-stat-grid {
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 6px;
}
.sidebar-stat-item {
    background: #ffffff;
    border: 1px solid var(--border-default);
    border-radius: 7px;
    padding: 7px 9px;
}
.sidebar-stat-label {
    font-size: 0.69rem;
    color: var(--text-muted);
    font-weight: 500;
}
.sidebar-stat-num {
    font-size: 0.96rem;
    font-weight: 700;
    color: var(--text-primary);
    font-variant-numeric: tabular-nums;
    margin-top: 1px;
}

/* =============================================================================
   8. 뱃지, 자동감지 카드, 검색/상세 뷰어, 콘솔
   ============================================================================= */
.info-callout {
    display: flex;
    align-items: flex-start;
    gap: 10px;
    background: var(--sky-subdued);
    border: 1px solid var(--sky-border);
    border-radius: 10px;
    padding: 10px 14px;
    margin-bottom: 14px;
    color: var(--sky-text);
}
.info-callout-text {
    font-size: 0.83rem;
    line-height: 1.5;
    word-break: keep-all;
}

.shadcn-badge {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    border-radius: 9999px;
    border: 1px solid transparent;
    padding: 2px 9px;
    font-size: 11px;
    font-weight: 600;
    line-height: 1.35;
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

.autodetect-card {
    background: #ffffff;
    border: 1px solid var(--border-default);
    border-radius: 10px;
    padding: 16px 20px;
    margin-bottom: 14px;
    box-shadow: 0 1px 2px rgba(0, 0, 0, 0.02);
}
.autodetect-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 10px;
}
.autodetect-title {
    font-size: 1rem;
    font-weight: 700;
    color: var(--text-primary);
    display: flex;
    align-items: center;
    gap: 8px;
}
.autodetect-pill {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    padding: 3px 10px;
    border-radius: 9999px;
    font-size: 0.75rem;
    font-weight: 600;
}
.autodetect-pill.new { background: var(--sky-subdued); color: var(--sky-text); border: 1px solid var(--sky-border); }
.autodetect-pill.dup { background: var(--danger-bg); color: var(--danger-text); border: 1px solid var(--danger-border); }
.autodetect-pill.ok { background: var(--success-bg); color: var(--success-text); border: 1px solid var(--success-border); }

.article-meta-chip {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    background: #fafafa;
    border: 1px solid var(--border-default);
    border-radius: 6px;
    padding: 3px 9px;
    font-size: 0.76rem;
    font-weight: 500;
    color: var(--text-secondary);
    margin-right: 6px;
    margin-bottom: 6px;
}

.search-result-card {
    background: #ffffff;
    border: 1px solid var(--border-default);
    border-radius: 10px;
    padding: 16px 18px;
    margin-bottom: 10px;
    box-shadow: 0 1px 2px rgba(0, 0, 0, 0.02);
    transition: all 0.15s ease;
}
.search-result-card:hover {
    border-color: var(--sky-border);
    box-shadow: 0 4px 10px rgba(14, 165, 233, 0.07);
}
.search-result-title {
    font-size: 1.05rem;
    font-weight: 700;
    color: var(--text-primary);
    margin-bottom: 4px;
    letter-spacing: -0.015em;
}
.search-result-meta {
    font-size: 0.77rem;
    color: var(--text-muted);
    margin-bottom: 8px;
}
.search-result-snippet {
    font-size: 0.88rem;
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
    border-color: var(--sky-accent);
    background: var(--sky-subdued);
    box-shadow: 0 3px 12px rgba(2, 132, 199, 0.1);
}

.article-detail-container {
    background: #ffffff;
    border: 1px solid var(--border-default);
    border-radius: 12px;
    padding: 22px 24px;
    box-shadow: 0 1px 4px rgba(0, 0, 0, 0.03);
}
.article-detail-masthead {
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 2px solid #18181b;
    padding-bottom: 10px;
    margin-bottom: 14px;
    font-size: 0.85rem;
    color: #52525b;
}
.article-detail-title {
    font-size: 1.45rem;
    font-weight: 800;
    line-height: 1.35;
    color: #09090b;
    margin-bottom: 8px;
    letter-spacing: -0.02em;
}
.article-detail-subtitle {
    font-size: 1rem;
    font-weight: 600;
    color: #4b5563;
    line-height: 1.45;
    margin-bottom: 12px;
    padding-bottom: 10px;
    border-bottom: 1px dashed var(--border-default);
}
.article-detail-meta {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    font-size: 0.8rem;
    color: var(--text-muted);
    margin-bottom: 16px;
}
.article-detail-body {
    font-size: 0.96rem;
    line-height: 1.85;
    color: #1f2937;
    letter-spacing: -0.01em;
    white-space: pre-line;
    word-break: keep-all;
    background: #fafafa;
    border-radius: 8px;
    padding: 16px 18px;
    border: 1px solid #f4f4f5;
}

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
    flex-wrap: wrap;
    gap: 8px;
    margin: 5px 0;
    font-size: 0.86rem;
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
    font-size: 0.77rem;
}

.cms-article-preview {
    background: #ffffff;
    border: 1px solid var(--border-default);
    border-radius: 12px;
    padding: 28px 34px;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.03);
    max-width: 800px;
    margin: 0 auto;
}
.cms-article-headline {
    font-size: 1.75rem;
    font-weight: 800;
    letter-spacing: -0.025em;
    line-height: 1.3;
    color: var(--text-primary);
    margin-bottom: 10px;
}
.cms-article-subtitle {
    font-size: 1.02rem;
    font-weight: 500;
    color: #52525b;
    line-height: 1.5;
    margin-bottom: 16px;
    border-left: 3px solid var(--primary-blue);
    padding-left: 12px;
}
.cms-article-byline {
    font-size: 0.83rem;
    color: var(--text-muted);
    padding-bottom: 14px;
    border-bottom: 1px solid var(--border-default);
    margin-bottom: 20px;
    display: flex;
    justify-content: space-between;
}
.cms-article-body {
    font-size: 1rem;
    line-height: 1.8;
    color: #27272a;
    font-weight: 400;
}
.cms-article-body p {
    margin-bottom: 1.2rem;
}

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

.live-console-box {
    background-color: #0f172a;
    color: #e2e8f0;
    font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 0.78rem;
    line-height: 1.6;
    padding: 12px 14px;
    border-radius: 8px;
    border: 1px solid #1e293b;
    max-height: 250px;
    overflow-y: auto;
    white-space: pre-wrap;
    word-break: break-all;
    box-shadow: inset 0 2px 4px rgba(0, 0, 0, 0.35);
}
.live-console-line {
    display: flex;
    gap: 8px;
    margin-bottom: 2px;
}
.live-console-ts {
    color: #64748b;
    user-select: none;
    font-size: 0.74rem;
}
.live-console-msg {
    color: #38bdf8;
}

.workflow-nav-desc {
    font-size: 0.84rem;
    color: var(--text-secondary);
    margin-bottom: 14px;
    line-height: 1.5;
    word-break: keep-all;
}

.empty-state-box {
    text-align: center;
    padding: 44px 24px;
    color: var(--text-muted);
    background: #ffffff;
    border: 1px dashed var(--border-hover);
    border-radius: 12px;
}
</style>
"""
