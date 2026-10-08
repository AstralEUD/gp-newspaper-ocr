"""shadcn/ui 스타일 가이드 기반 현대적 미니멀 디자인 CSS 토큰 및 컴포넌트 스타일.
"""

SHADCN_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Pretendard:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
    --background: #ffffff;
    --foreground: #09090b;
    --card: #ffffff;
    --card-foreground: #09090b;
    --popover: #ffffff;
    --popover-foreground: #09090b;
    --primary: #18181b;
    --primary-foreground: #fafafa;
    --secondary: #f4f4f5;
    --secondary-foreground: #18181b;
    --muted: #f4f4f5;
    --muted-foreground: #71717a;
    --accent: #f4f4f5;
    --accent-foreground: #18181b;
    --destructive: #ef4444;
    --destructive-foreground: #fafafa;
    --border: #e4e4e7;
    --input: #e4e4e7;
    --ring: #18181b;
    --radius: 0.5rem;
}

html, body, [class*="css"] {
    font-family: 'Pretendard', 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
    color: #09090b;
}

/* shadcn Navigation & Hero Header */
.shadcn-hero {
    background: #ffffff;
    border: 1px solid #e4e4e7;
    border-radius: 12px;
    padding: 24px 28px;
    margin-bottom: 24px;
    box-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.04);
}
.shadcn-hero-title {
    font-size: 1.65rem;
    font-weight: 700;
    letter-spacing: -0.025em;
    color: #09090b;
    display: flex;
    align-items: center;
    gap: 10px;
    margin: 0;
}
.shadcn-hero-desc {
    font-size: 0.925rem;
    color: #71717a;
    margin-top: 6px;
    font-weight: 400;
    line-height: 1.5;
}

/* shadcn Card Component */
.shadcn-card {
    background: #ffffff;
    border: 1px solid #e4e4e7;
    border-radius: 10px;
    padding: 18px 22px;
    box-shadow: 0 1px 2px 0 rgba(0, 0, 0, 0.05);
    margin-bottom: 14px;
    transition: all 0.2s ease;
}
.shadcn-card:hover {
    border-color: #d4d4d8;
    box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.06);
}
.shadcn-card-title {
    font-size: 0.825rem;
    font-weight: 600;
    color: #71717a;
    letter-spacing: 0.02em;
    text-transform: uppercase;
}
.shadcn-card-value {
    font-size: 1.75rem;
    font-weight: 700;
    color: #09090b;
    letter-spacing: -0.03em;
    margin-top: 4px;
}

/* shadcn Badge Component */
.shadcn-badge {
    display: inline-flex;
    align-items: center;
    border-radius: 9999px;
    border: 1px solid transparent;
    padding: 3px 9px;
    font-size: 0.75rem;
    font-weight: 600;
    line-height: 1;
    transition: colors 0.2s;
}
.badge-default { background: #18181b; color: #fafafa; }
.badge-secondary { background: #f4f4f5; color: #18181b; border-color: #e4e4e7; }
.badge-outline { background: transparent; border: 1px solid #e4e4e7; color: #09090b; }
.badge-success { background: #ecfdf5; border: 1px solid #a7f3d0; color: #065f46; }
.badge-warning { background: #fffbeb; border: 1px solid #fde68a; color: #92400e; }
.badge-danger  { background: #fef2f2; border: 1px solid #fecaca; color: #991b1b; }

/* Article Chip Meta */
.article-meta-chip {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    background: #f4f4f5;
    border: 1px solid #e4e4e7;
    border-radius: 6px;
    padding: 4px 10px;
    font-size: 0.8rem;
    font-weight: 500;
    color: #3f3f46;
    margin-right: 6px;
    margin-bottom: 8px;
}

/* Web Article Live CMS Preview Container */
.cms-article-preview {
    background: #ffffff;
    border: 1px solid #e4e4e7;
    border-radius: 12px;
    padding: 36px 42px;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.05);
    max-width: 820px;
    margin: 0 auto;
}
.cms-article-headline {
    font-size: 2.1rem;
    font-weight: 800;
    letter-spacing: -0.03em;
    line-height: 1.25;
    color: #09090b;
    margin-bottom: 12px;
}
.cms-article-subtitle {
    font-size: 1.15rem;
    font-weight: 500;
    color: #52525b;
    line-height: 1.5;
    margin-bottom: 20px;
    border-left: 3px solid #18181b;
    padding-left: 14px;
}
.cms-article-byline {
    font-size: 0.875rem;
    color: #71717a;
    padding-bottom: 20px;
    border-bottom: 1px solid #e4e4e7;
    margin-bottom: 24px;
    display: flex;
    justify-content: space-between;
}
.cms-article-body {
    font-size: 1.05rem;
    line-height: 1.85;
    color: #27272a;
    font-weight: 400;
}
.cms-article-body p {
    margin-bottom: 1.5rem;
}

/* Nu-kki Transparent PNG Checkerboard */
.checkerboard-box {
    background-color: #ffffff;
    background-image: 
        linear-gradient(45deg, #e4e4e7 25%, transparent 25%),
        linear-gradient(-45deg, #e4e4e7 25%, transparent 25%),
        linear-gradient(45deg, transparent 75%, #e4e4e7 75%),
        linear-gradient(-45deg, transparent 75%, #e4e4e7 75%);
    background-size: 16px 16px;
    background-position: 0 0, 0 8px, 8px -8px, -8px 0px;
    border-radius: 8px;
    border: 1px solid #e4e4e7;
    padding: 10px;
    display: flex;
    justify-content: center;
    align-items: center;
}

/* Search Results Card */
.search-result-card {
    background: #ffffff;
    border: 1px solid #e4e4e7;
    border-radius: 10px;
    padding: 20px 24px;
    margin-bottom: 16px;
    transition: border-color 0.15s ease;
}
.search-result-card:hover {
    border-color: #09090b;
}
.search-result-title {
    font-size: 1.15rem;
    font-weight: 700;
    color: #09090b;
    margin-bottom: 6px;
}
.search-result-meta {
    font-size: 0.8rem;
    color: #71717a;
    margin-bottom: 10px;
}
.search-result-snippet {
    font-size: 0.925rem;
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

/* AI 교열 및 오독 검증 카드 스타일 */
.verification-card {
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-left: 4px solid #3b82f6;
    border-radius: 8px;
    padding: 14px 18px;
    margin-bottom: 12px;
}
.verification-card.has-error {
    background: #fffbeb;
    border-color: #fde68a;
    border-left-color: #f59e0b;
}
.verification-diff-row {
    display: flex;
    align-items: center;
    gap: 12px;
    margin: 6px 0;
    font-size: 0.9rem;
}
.diff-orig {
    color: #dc2626;
    text-decoration: line-through;
    background: #fee2e2;
    padding: 2px 6px;
    border-radius: 4px;
    font-family: 'JetBrains Mono', monospace;
}
.diff-arrow {
    color: #94a3b8;
    font-weight: 700;
}
.diff-corr {
    color: #16a34a;
    font-weight: 600;
    background: #dcfce7;
    padding: 2px 6px;
    border-radius: 4px;
    font-family: 'JetBrains Mono', monospace;
}
.diff-reason {
    color: #64748b;
    font-size: 0.8rem;
    font-style: italic;
}

/* 상단 로고 브랜드 장식 컨테이너 */
.logo-brand-header {
    display: flex;
    align-items: center;
    gap: 18px;
}
.logo-emblem-img {
    height: 52px;
    width: auto;
    border-radius: 6px;
    box-shadow: 0 1px 3px rgba(0,0,0,0.1);
}

/* data/input 자동 감지 카드 & 배너 */
.autodetect-card {
    background: linear-gradient(135deg, #f8fafc 0%, #f1f5f9 100%);
    border: 1px solid #cbd5e1;
    border-radius: 12px;
    padding: 20px 24px;
    margin-bottom: 20px;
    box-shadow: 0 1px 4px rgba(0,0,0,0.03);
}
.autodetect-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 12px;
}
.autodetect-title {
    font-size: 1.1rem;
    font-weight: 700;
    color: #0f172a;
    display: flex;
    align-items: center;
    gap: 8px;
}
.autodetect-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 12px;
    border-radius: 20px;
    font-size: 0.8rem;
    font-weight: 600;
}
.autodetect-pill.new {
    background: #dbeafe;
    color: #1e40af;
    border: 1px solid #bfdbfe;
}
.autodetect-pill.dup {
    background: #fee2e2;
    color: #991b1b;
    border: 1px solid #fecaca;
}
.autodetect-pill.ok {
    background: #dcfce7;
    color: #166534;
    border: 1px solid #bbf7d0;
}

/* AI 엔진 상태 허브 (AI Operations Dashboard) */
.ai-hub-container {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 20px 24px;
    margin-bottom: 24px;
    box-shadow: 0 2px 6px -1px rgba(0, 0, 0, 0.04);
}
.ai-status-pulse {
    display: inline-block;
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background-color: #22c55e;
    box-shadow: 0 0 0 0 rgba(34, 197, 94, 0.7);
    animation: pulse 1.8s infinite;
    margin-right: 6px;
}
@keyframes pulse {
    0% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(34, 197, 94, 0.7); }
    70% { transform: scale(1); box-shadow: 0 0 0 6px rgba(34, 197, 94, 0); }
    100% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(34, 197, 94, 0); }
}
.ai-kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 16px;
    margin-top: 14px;
}
.ai-kpi-card {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 14px 18px;
}
.ai-kpi-label {
    font-size: 0.75rem;
    font-weight: 600;
    color: #64748b;
    text-transform: uppercase;
    letter-spacing: 0.03em;
}
.ai-kpi-value {
    font-size: 1.4rem;
    font-weight: 800;
    color: #0f172a;
    margin-top: 4px;
}
.ai-kpi-sub {
    font-size: 0.775rem;
    color: #64748b;
    margin-top: 2px;
}

/* 워크플로우 탭 직관성 가이드 */
.workflow-nav-desc {
    font-size: 0.85rem;
    color: #64748b;
    margin-bottom: 16px;
}
</style>
"""
