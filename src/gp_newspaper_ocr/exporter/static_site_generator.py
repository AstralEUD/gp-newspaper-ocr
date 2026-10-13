from __future__ import annotations

import os
import json
import base64
import shutil
from pathlib import Path
from typing import Dict, Any, List, Optional
import logging

logger = logging.getLogger(__name__)


def generate_static_archive_website(
    output_dir: Path,
    export_target_dir: Optional[Path] = None,
    site_title: str = "국립경국대학교 신문사 디지털 아카이브",
) -> Path:
    """
    구조화된 아카이브 지면 데이터셋(output_dataset) 전체를 순회하여
    외부 웹 서버, GitHub Pages, 대학 도서관 포털에 그대로 호스팅 가능한
    초고속 정적 웹 아카이브 사이트(Single Page Application)를 생성합니다.
    """
    output_dir = Path(output_dir)
    if export_target_dir is None:
        export_target_dir = output_dir / "static_web_archive"

    export_target_dir = Path(export_target_dir)
    assets_dir = export_target_dir / "assets"
    pages_dir = export_target_dir / "pages"

    export_target_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)
    pages_dir.mkdir(parents=True, exist_ok=True)

    # 1. 아카이브 데이터 집계
    archive_data: List[Dict[str, Any]] = []
    
    # 지면 디렉토리 탐색
    page_folders = sorted([
        p for p in output_dir.iterdir()
        if p.is_dir() and (p / "page_meta.json").exists() and not p.name.startswith("static_")
    ], key=lambda x: x.name, reverse=True)

    for p_folder in page_folders:
        meta_file = p_folder / "page_meta.json"
        try:
            with open(meta_file, "r", encoding="utf-8") as f:
                meta = json.load(f)

            # 지면 대표 이미지 (debug_overlay.jpg 또는 visual asset)
            overlay_file = p_folder / "debug_overlay.jpg"
            target_page_dir = pages_dir / p_folder.name
            target_page_dir.mkdir(parents=True, exist_ok=True)

            overlay_rel = ""
            if overlay_file.exists():
                dest_overlay = target_page_dir / "preview.jpg"
                if not dest_overlay.exists():
                    try:
                        os.link(overlay_file, dest_overlay)
                    except Exception:
                        shutil.copyfile(overlay_file, dest_overlay)
                overlay_rel = f"pages/{p_folder.name}/preview.jpg"

            # 기사 및 첨부 사진 목록 가공
            processed_articles = []
            for art in meta.get("articles", []):
                attached_images = []
                for v_id in art.get("attached_image_ids", []):
                    # 해당 asset 검색
                    found_v = next((v for v in meta.get("visual_assets", []) if v.get("id") == v_id), None)
                    v_type = found_v.get("asset_type", "photo") if found_v else "photo"
                    
                    # 파일 복사
                    cand_files = [
                        p_folder / "visual_assets" / f"{v_id}_{v_type}.jpg",
                        p_folder / "visual_assets" / f"{v_id}_{v_type}.png",
                        p_folder / f"{v_id}.jpg",
                        p_folder / f"{v_id}.png",
                    ]
                    for cand in cand_files:
                        if cand.exists():
                            dest_img = target_page_dir / cand.name
                            if not dest_img.exists():
                                try:
                                    os.link(cand, dest_img)
                                except Exception:
                                    shutil.copyfile(cand, dest_img)
                            attached_images.append({
                                "id": v_id,
                                "type": v_type,
                                "caption": found_v.get("caption", "") if found_v else "",
                                "url": f"pages/{p_folder.name}/{cand.name}",
                            })
                            break

                processed_articles.append({
                    "id": art.get("id"),
                    "headline": art.get("headline", ""),
                    "subtitle": art.get("subtitle", ""),
                    "byline": art.get("byline", ""),
                    "category": art.get("category", "일반"),
                    "text_direction": art.get("text_direction", "horizontal"),
                    "body_text": art.get("body_text", ""),
                    "attached_images": attached_images,
                })

            archive_data.append({
                "folder_name": p_folder.name,
                "issue_date": meta.get("issue_date", "미상"),
                "issue_number": meta.get("issue_number", "미상"),
                "page_num": meta.get("page_num", 1),
                "masthead": meta.get("masthead", "대학신문"),
                "overlay_url": overlay_rel,
                "article_count": len(processed_articles),
                "articles": processed_articles,
            })
        except Exception as e:
            logger.warning(f"Error processing {p_folder} for static archive: {e}")

    # 2. JSON 데이터 저장
    data_json_path = export_target_dir / "archive_dataset.json"
    with open(data_json_path, "w", encoding="utf-8") as f:
        json.dump(archive_data, f, ensure_ascii=False, indent=2)

    # 3. 프리미엄 반응형 HTML 인터페이스 렌더링
    html_content = _build_static_html(site_title, archive_data)
    index_html_path = export_target_dir / "index.html"
    with open(index_html_path, "w", encoding="utf-8") as f:
        f.write(html_content)

    return export_target_dir


def _build_static_html(site_title: str, archive_data: List[Dict[str, Any]]) -> str:
    data_json_str = json.dumps(archive_data, ensure_ascii=False)
    
    return f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{site_title}</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Pretendard:wght@300;400;500;600;700;800&family=Noto+Serif+KR:wght@400;700&display=swap" rel="stylesheet">
<style>
  :root {{
    --bg-main: #f8fafc;
    --bg-card: #ffffff;
    --text-primary: #0f172a;
    --text-secondary: #475569;
    --text-muted: #94a3b8;
    --primary: #0284c7;
    --primary-dark: #0369a1;
    --primary-light: #e0f2fe;
    --border: #e2e8f0;
    --shadow-sm: 0 1px 2px 0 rgba(0, 0, 0, 0.05);
    --shadow-md: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
    --shadow-lg: 0 10px 15px -3px rgba(0, 0, 0, 0.1), 0 4px 6px -2px rgba(0, 0, 0, 0.05);
  }}

  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: "Pretendard", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background-color: var(--bg-main);
    color: var(--text-primary);
    line-height: 1.6;
    -webkit-font-smoothing: antialiased;
  }}

  /* 상단 헤더 */
  header {{
    background: #0f172a;
    color: #ffffff;
    padding: 24px 32px;
    box-shadow: var(--shadow-md);
    position: sticky;
    top: 0;
    z-index: 100;
  }}
  .header-inner {{
    max-width: 1400px;
    margin: 0 auto;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 16px;
  }}
  .brand {{
    display: flex;
    align-items: center;
    gap: 12px;
  }}
  .brand-icon {{
    font-size: 28px;
    background: rgba(255, 255, 255, 0.1);
    width: 48px;
    height: 48px;
    display: flex;
    align-items: center;
    justify-content: center;
    border-radius: 10px;
    border: 1px solid rgba(255, 255, 255, 0.2);
  }}
  .brand h1 {{
    font-size: 20px;
    font-weight: 700;
    letter-spacing: -0.02em;
  }}
  .brand p {{
    font-size: 13px;
    color: #94a3b8;
  }}

  /* 검색창 */
  .search-box {{
    position: relative;
    width: 100%;
    max-width: 420px;
  }}
  .search-box input {{
    width: 100%;
    padding: 11px 18px 11px 42px;
    border-radius: 9999px;
    border: 1px solid rgba(255, 255, 255, 0.2);
    background: #1e293b;
    color: #ffffff;
    font-size: 14px;
    outline: none;
    transition: all 0.2s;
  }}
  .search-box input:focus {{
    background: #0f172a;
    border-color: #38bdf8;
    box-shadow: 0 0 0 3px rgba(56, 189, 248, 0.3);
  }}
  .search-icon {{
    position: absolute;
    left: 15px;
    top: 50%;
    transform: translateY(-50%);
    color: #94a3b8;
    pointer-events: none;
  }}

  /* 메인 컨테이너 */
  main {{
    max-width: 1400px;
    margin: 32px auto;
    padding: 0 24px;
  }}

  /* 필터 바 */
  .filter-bar {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 24px;
    flex-wrap: wrap;
    gap: 12px;
  }}
  .badge-count {{
    background: var(--primary-light);
    color: var(--primary-dark);
    padding: 4px 12px;
    border-radius: 9999px;
    font-size: 13px;
    font-weight: 600;
  }}

  /* 기사 카드 그리드 */
  .grid {{
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(340px, 1fr));
    gap: 24px;
  }}

  .card {{
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 14px;
    overflow: hidden;
    box-shadow: var(--shadow-sm);
    transition: transform 0.2s, box-shadow 0.2s;
    cursor: pointer;
    display: flex;
    flex-direction: column;
  }}
  .card:hover {{
    transform: translateY(-4px);
    box-shadow: var(--shadow-lg);
    border-color: #cbd5e1;
  }}
  .card-thumb {{
    width: 100%;
    height: 180px;
    background: #0f172a;
    overflow: hidden;
    position: relative;
    display: flex;
    align-items: center;
    justify-content: center;
  }}
  .card-thumb img {{
    width: 100%;
    height: 100%;
    object-fit: cover;
    transition: transform 0.3s;
  }}
  .card:hover .card-thumb img {{
    transform: scale(1.04);
  }}
  .card-body {{
    padding: 20px;
    flex: 1;
    display: flex;
    flex-direction: column;
  }}
  .card-meta {{
    display: flex;
    gap: 8px;
    font-size: 12px;
    color: var(--text-muted);
    margin-bottom: 8px;
    align-items: center;
  }}
  .card-category {{
    background: #f1f5f9;
    color: #475569;
    padding: 2px 8px;
    border-radius: 4px;
    font-weight: 600;
  }}
  .card-title {{
    font-size: 17px;
    font-weight: 700;
    color: var(--text-primary);
    line-height: 1.4;
    margin-bottom: 8px;
    display: -webkit-box;
    -webkit-line-clamp: 2;
    -webkit-box-orient: vertical;
    overflow: hidden;
  }}
  .card-desc {{
    font-size: 13px;
    color: var(--text-secondary);
    line-height: 1.6;
    display: -webkit-box;
    -webkit-line-clamp: 3;
    -webkit-box-orient: vertical;
    overflow: hidden;
    margin-bottom: 14px;
    flex: 1;
  }}
  .card-footer {{
    font-size: 12px;
    color: var(--text-muted);
    border-top: 1px solid #f1f5f9;
    padding-top: 12px;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }}

  /* 모달 팝업 */
  .modal-overlay {{
    position: fixed;
    top: 0; left: 0; right: 0; bottom: 0;
    background: rgba(15, 23, 42, 0.7);
    backdrop-filter: blur(4px);
    z-index: 1000;
    display: none;
    align-items: center;
    justify-content: center;
    padding: 24px;
  }}
  .modal {{
    background: #ffffff;
    width: 100%;
    max-width: 860px;
    max-height: 90vh;
    border-radius: 16px;
    overflow-y: auto;
    box-shadow: 0 25px 50px -12px rgba(0, 0, 0, 0.25);
    display: flex;
    flex-direction: column;
    position: relative;
  }}
  .modal-header {{
    padding: 24px 28px 16px;
    border-bottom: 1px solid var(--border);
    position: sticky;
    top: 0;
    background: #ffffff;
    z-index: 10;
  }}
  .modal-close {{
    position: absolute;
    top: 20px;
    right: 24px;
    background: #f1f5f9;
    border: none;
    width: 36px;
    height: 36px;
    border-radius: 50%;
    font-size: 18px;
    cursor: pointer;
    display: flex;
    align-items: center;
    justify-content: center;
    color: #64748b;
    transition: all 0.2s;
  }}
  .modal-close:hover {{
    background: #e2e8f0;
    color: #0f172a;
  }}
  .modal-body {{
    padding: 28px;
  }}
  .modal-title {{
    font-family: "Noto Serif KR", serif;
    font-size: 24px;
    font-weight: 700;
    line-height: 1.4;
    margin-bottom: 8px;
  }}
  .modal-subtitle {{
    font-size: 15px;
    color: #64748b;
    margin-bottom: 16px;
    font-weight: 500;
  }}
  .modal-meta-bar {{
    display: flex;
    gap: 16px;
    flex-wrap: wrap;
    font-size: 13px;
    color: #64748b;
    padding: 10px 14px;
    background: #f8fafc;
    border-radius: 8px;
    margin-bottom: 24px;
  }}
  .modal-content {{
    font-size: 15px;
    line-height: 1.85;
    color: #1e293b;
    white-space: pre-wrap;
    word-break: keep-all;
  }}
  .modal-photos {{
    margin: 20px 0;
    display: flex;
    flex-direction: column;
    gap: 16px;
  }}
  .modal-photo-item {{
    background: #f8fafc;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px;
    text-align: center;
  }}
  .modal-photo-item img {{
    max-width: 100%;
    max-height: 480px;
    border-radius: 6px;
    object-fit: contain;
  }}
  .modal-photo-caption {{
    font-size: 13px;
    color: #64748b;
    margin-top: 8px;
  }}

  /* 빈 화면 */
  .empty-state {{
    text-align: center;
    padding: 80px 24px;
    color: #94a3b8;
    grid-column: 1 / -1;
  }}
</style>
</head>
<body>

<header>
  <div class="header-inner">
    <div class="brand">
      <div class="brand-icon">📰</div>
      <div>
        <h1>{site_title}</h1>
        <p>대학신문 AI 레이아웃 복원 및 디지털 아카이브 컬렉션</p>
      </div>
    </div>
    <div class="search-box">
      <span class="search-icon">🔍</span>
      <input type="text" id="searchInput" placeholder="기사 표제, 본문, 기자명 검색..." oninput="handleSearch()">
    </div>
  </div>
</header>

<main>
  <div class="filter-bar">
    <div>
      <span style="font-weight:700; font-size:16px;">수록 기사</span>
      <span class="badge-count" id="totalCount">0건</span>
    </div>
    <div style="font-size:13px; color:var(--text-muted);">
      전체 지면: <b>{len(archive_data)}장</b>
    </div>
  </div>

  <div class="grid" id="articleGrid"></div>
</main>

<!-- 기사 상세 모달 -->
<div class="modal-overlay" id="modalOverlay" onclick="closeModal(event)">
  <div class="modal" id="modalBox" onclick="event.stopPropagation()">
    <div class="modal-header">
      <button class="modal-close" onclick="closeModal()">✕</button>
      <div id="modalMetaBar" class="modal-meta-bar"></div>
      <h2 id="modalTitle" class="modal-title"></h2>
      <div id="modalSubtitle" class="modal-subtitle"></div>
    </div>
    <div class="modal-body">
      <div id="modalPhotos" class="modal-photos"></div>
      <div id="modalContent" class="modal-content"></div>
    </div>
  </div>
</div>

<script>
  const rawData = {data_json_str};
  
  // 전체 기사 평탄화
  let allArticles = [];
  rawData.forEach(page => {{
    page.articles.forEach(art => {{
      allArticles.push({{
        ...art,
        page_masthead: page.masthead,
        page_date: page.issue_date,
        page_number: page.issue_number,
        page_num: page.page_num,
        page_overlay: page.overlay_url,
        folder_name: page.folder_name,
      }});
    }});
  }});

  function renderGrid(articles) {{
    const grid = document.getElementById("articleGrid");
    document.getElementById("totalCount").innerText = `${{articles.length}}건`;

    if (articles.length === 0) {{
      grid.innerHTML = `
        <div class="empty-state">
          <div style="font-size:36px; margin-bottom:12px;">🔎</div>
          <div style="font-size:16px; font-weight:600; color:#475569;">일치하는 기사가 없습니다.</div>
          <div style="font-size:13px; margin-top:4px;">다른 검색어나 날짜로 검색해 보세요.</div>
        </div>
      `;
      return;
    }}

    grid.innerHTML = articles.map((art, idx) => {{
      const hasThumb = art.attached_images && art.attached_images.length > 0;
      const thumbUrl = hasThumb ? art.attached_images[0].url : (art.page_overlay || "");
      
      return `
        <div class="card" onclick="openModal(${{idx}})">
          <div class="card-thumb">
            ${{thumbUrl ? `<img src="${{thumbUrl}}" alt="${{art.headline}}" loading="lazy">` : `<span style="color:#64748b; font-size:28px;">📰</span>`}}
          </div>
          <div class="card-body">
            <div class="card-meta">
              <span class="card-category">${{art.category || '일반'}}</span>
              <span>${{art.page_date}}</span>
              <span>${{art.page_num}}면</span>
            </div>
            <div class="card-title">${{art.headline}}</div>
            <div class="card-desc">${{art.body_text || ''}}</div>
            <div class="card-footer">
              <span>✍️ ${{art.byline || '기자 미상'}}</span>
              <span>${{art.attached_images ? art.attached_images.length : 0}}장의 사진</span>
            </div>
          </div>
        </div>
      `;
    }}).join("");
  }}

  let filteredArticles = allArticles;

  function handleSearch() {{
    const query = document.getElementById("searchInput").value.trim().toLowerCase();
    if (!query) {{
      filteredArticles = allArticles;
    }} else {{
      filteredArticles = allArticles.filter(a => 
        (a.headline && a.headline.toLowerCase().includes(query)) ||
        (a.body_text && a.body_text.toLowerCase().includes(query)) ||
        (a.byline && a.byline.toLowerCase().includes(query)) ||
        (a.page_date && a.page_date.toLowerCase().includes(query))
      );
    }}
    renderGrid(filteredArticles);
  }}

  function openModal(idx) {{
    const art = filteredArticles[idx];
    if (!art) return;

    document.getElementById("modalTitle").innerText = art.headline || "";
    document.getElementById("modalSubtitle").innerText = art.subtitle || "";
    document.getElementById("modalSubtitle").style.display = art.subtitle ? "block" : "none";
    
    document.getElementById("modalMetaBar").innerHTML = `
      <span>🏷️ <b>${{art.page_masthead}}</b></span>
      <span>📅 ${{art.page_date}}</span>
      <span>📰 ${{art.page_number}} (${{art.page_num}}면)</span>
      <span>✍️ ${{art.byline || '기자 미상'}}</span>
      <span>📂 ${{art.category}}</span>
    `;

    // 사진 렌더링
    const photosEl = document.getElementById("modalPhotos");
    if (art.attached_images && art.attached_images.length > 0) {{
      photosEl.innerHTML = art.attached_images.map(img => `
        <div class="modal-photo-item">
          <img src="${{img.url}}" alt="사진 자산">
          ${{img.caption ? `<div class="modal-photo-caption">${{img.caption}}</div>` : ''}}
        </div>
      `).join("");
      photosEl.style.display = "flex";
    }} else {{
      photosEl.innerHTML = "";
      photosEl.style.display = "none";
    }}

    document.getElementById("modalContent").innerText = art.body_text || "";
    document.getElementById("modalOverlay").style.display = "flex";
  }}

  function closeModal() {{
    document.getElementById("modalOverlay").style.display = "none";
  }}

  // 초기 렌더링
  renderGrid(allArticles);
</script>
</body>
</html>
"""
