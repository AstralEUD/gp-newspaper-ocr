import json
import base64
from io import BytesIO
from pathlib import Path
from typing import Optional, Union, Dict, Any
from PIL import Image
import streamlit as st
import streamlit.components.v1 as components


def _encode_pil_to_data_uri(
    pil_img: Image.Image,
    max_dimension: int = 3200,
    quality: int = 90,
) -> str:
    """PIL Image를 브라우저 렌더링용 JPEG Base64 Data URI 문자열로 인코딩합니다."""
    if pil_img.mode in ("RGBA", "P"):
        rgb_img = Image.new("RGB", pil_img.size, (255, 255, 255))
        if pil_img.mode == "RGBA":
            rgb_img.paste(pil_img, mask=pil_img.split()[3])
        else:
            rgb_img.paste(pil_img)
        pil_img = rgb_img
    elif pil_img.mode != "RGB":
        pil_img = pil_img.convert("RGB")

    w, h = pil_img.size
    if max(w, h) > max_dimension:
        ratio = max_dimension / max(w, h)
        new_size = (int(w * ratio), int(h * ratio))
        pil_img = pil_img.resize(new_size, Image.Resampling.LANCZOS)

    buf = BytesIO()
    pil_img.save(buf, format="JPEG", quality=quality, optimize=True)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


@st.cache_data(max_entries=16, show_spinner=False)
def _cached_file_to_data_uri(
    resolved_path: str,
    mtime_ns: int,
    file_size: int,
    max_dimension: int = 3200,
    quality: int = 90,
) -> str:
    """파일 경로·수정시각·크기 기준 Base64 Data URI 캐시로 Streamlit rerun 시 재인코딩 병목을 방지합니다."""
    p = Path(resolved_path)
    if not p.exists():
        return ""
    with Image.open(p) as img:
        return _encode_pil_to_data_uri(img.copy(), max_dimension=max_dimension, quality=quality)


def _image_to_base64_data_uri(
    image_input: Union[Path, str, Image.Image],
    max_dimension: int = 3200,
    quality: int = 90,
) -> str:
    """
    이미지 경로 또는 PIL Image를 브라우저 렌더링에 적합한 Base64 Data URI 문자열로 변환합니다.
    초고해상도 스캔본은 최대 3200px 수준으로 리사이즈하여 브라우저 메모리 부하를 줄이면서
    8pt 미세 활자도 10배 확대 시 깨짐 없이 선명하게 표시되도록 합니다.
    """
    if isinstance(image_input, (str, Path)):
        p = Path(image_input)
        if not p.exists():
            return ""
        st_info = p.stat()
        return _cached_file_to_data_uri(
            str(p.resolve()),
            st_info.st_mtime_ns,
            st_info.st_size,
            max_dimension=max_dimension,
            quality=quality,
        )
    if isinstance(image_input, Image.Image):
        return _encode_pil_to_data_uri(image_input, max_dimension=max_dimension, quality=quality)
    return ""


def render_deep_zoom_viewer(
    original_image: Union[Path, str, Image.Image],
    overlay_image: Optional[Union[Path, str, Image.Image]] = None,
    height: int = 680,
    initial_zoom: float = 1.0,
    focus_box: Optional[Dict[str, float]] = None,
) -> None:
    """
    국립경국대학교 신문 활자 검수를 위한 1x~10x (100%~1000%) 인터랙티브 딥 줌 (Deep Zoom) 뷰어 컴포넌트.
    - 텍스트-이미지 양방향 하이라이트 (focus_box: {'ymin':..., 'xmin':..., 'ymax':..., 'xmax':...}) 자동 줌인 및 스포트라이트
    - 마우스 휠 정밀 줌 (커서 중심 100%~1000%)
    - 마우스 드래그 자유 Pan (이동)
    - 프리셋 줌 버튼 (100% 전체, 250% 표준, 500% 상세, 1000% 10배 초미세 활자, ↺ 원위치)
    - 스캔 원본 vs AI 레이아웃 오버레이 즉각 비교 스위처 (줌 상태 유지)
    - 우하단 실시간 뷰포트 미니맵(Minimap Navigator) 내장
    - 전체화면 (Fullscreen) 지원
    """
    orig_b64 = _image_to_base64_data_uri(original_image)
    if not orig_b64:
        st.warning("딥 줌 뷰어에 표시할 원본 지면 이미지가 없습니다.")
        return

    overlay_b64 = _image_to_base64_data_uri(overlay_image) if overlay_image else ""
    has_overlay = bool(overlay_b64)
    focus_box_json = json.dumps(focus_box) if focus_box else "null"

    html_code = f"""
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  * {{
    box-sizing: border-box;
    margin: 0;
    padding: 0;
    user-select: none;
    -webkit-user-select: none;
  }}
  body {{
    background: #090d16;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Pretendard", sans-serif;
    color: #e2e8f0;
    overflow: hidden;
    height: {height + 70}px;
  }}
  .viewer-wrapper {{
    display: flex;
    flex-direction: column;
    height: 100%;
    width: 100%;
    position: relative;
    border: 1px solid rgba(255, 255, 255, 0.12);
    border-radius: 12px;
    background: #0f172a;
    box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.5);
    overflow: hidden;
  }}

  /* 상단 컨트롤 바 */
  .toolbar {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 8px 14px;
    background: rgba(15, 23, 42, 0.95);
    border-bottom: 1px solid rgba(255, 255, 255, 0.08);
    backdrop-filter: blur(12px);
    z-index: 50;
    flex-wrap: wrap;
    gap: 8px;
  }}
  .toolbar-left, .toolbar-center, .toolbar-right {{
    display: flex;
    align-items: center;
    gap: 6px;
  }}

  .btn {{
    background: #1e293b;
    color: #f1f5f9;
    border: 1px solid rgba(255, 255, 255, 0.12);
    padding: 5px 11px;
    border-radius: 6px;
    font-size: 12px;
    font-weight: 500;
    cursor: pointer;
    transition: all 0.15s ease;
    display: inline-flex;
    align-items: center;
    gap: 4px;
  }}
  .btn:hover {{
    background: #334155;
    border-color: #64748b;
  }}
  .btn.active {{
    background: #2563eb;
    border-color: #3b82f6;
    color: #ffffff;
    box-shadow: 0 0 10px rgba(37, 99, 235, 0.5);
  }}
  .btn-accent {{
    background: #4f46e5;
    border-color: #6366f1;
  }}
  .btn-accent:hover {{
    background: #4338ca;
  }}

  .zoom-badge {{
    font-size: 12px;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
    min-width: 54px;
    text-align: center;
    background: #020617;
    border: 1px solid rgba(255, 255, 255, 0.15);
    padding: 4px 8px;
    border-radius: 6px;
    color: #38bdf8;
  }}

  /* 뷰포트 영역 */
  .viewport-container {{
    flex: 1;
    position: relative;
    overflow: hidden;
    cursor: grab;
    background-color: #0b1120;
    background-image: 
      radial-gradient(circle, rgba(255,255,255,0.06) 1px, transparent 1px);
    background-size: 24px 24px;
  }}
  .viewport-container:active {{
    cursor: grabbing;
  }}

  .zoom-stage {{
    position: absolute;
    transform-origin: 0 0;
    will-change: transform;
    pointer-events: none;
  }}
  .zoom-image {{
    display: block;
    max-width: none;
    box-shadow: 0 15px 35px rgba(0, 0, 0, 0.8);
    image-rendering: high-quality;
    -webkit-backface-visibility: hidden;
  }}

  /* 텍스트-이미지 양방향 하이라이트 박스 */
  .focus-highlight-box {{
    position: absolute;
    border: 3.5px solid #38bdf8;
    background: rgba(56, 189, 248, 0.22);
    box-shadow: 0 0 25px rgba(56, 189, 248, 0.85), inset 0 0 15px rgba(56, 189, 248, 0.35);
    border-radius: 4px;
    pointer-events: none;
    z-index: 25;
    animation: pulse-border 2s infinite ease-in-out;
    display: none;
  }}

  @keyframes pulse-border {{
    0% {{ border-color: #38bdf8; box-shadow: 0 0 15px rgba(56,189,248,0.7); }}
    50% {{ border-color: #f59e0b; box-shadow: 0 0 28px rgba(245,158,11,0.9); background: rgba(245,158,11,0.22); }}
    100% {{ border-color: #38bdf8; box-shadow: 0 0 15px rgba(56,189,248,0.7); }}
  }}

  /* 하단 안내 툴팁 바 */
  .footer-guide {{
    position: absolute;
    bottom: 12px;
    left: 12px;
    background: rgba(15, 23, 42, 0.88);
    border: 1px solid rgba(255, 255, 255, 0.12);
    border-radius: 6px;
    padding: 5px 10px;
    font-size: 11px;
    color: #94a3b8;
    backdrop-filter: blur(8px);
    z-index: 40;
    pointer-events: none;
  }}

  /* 미니맵 네비게이터 */
  .minimap {{
    position: absolute;
    bottom: 12px;
    right: 12px;
    width: 100px;
    height: 140px;
    background: rgba(15, 23, 42, 0.9);
    border: 1px solid rgba(255, 255, 255, 0.2);
    border-radius: 8px;
    overflow: hidden;
    box-shadow: 0 8px 20px rgba(0,0,0,0.6);
    z-index: 40;
    pointer-events: none;
    display: flex;
    align-items: center;
    justify-content: center;
  }}
  .minimap img {{
    width: 100%;
    height: 100%;
    object-fit: contain;
    opacity: 0.65;
  }}
  .minimap-rect {{
    position: absolute;
    border: 2px solid #38bdf8;
    background: rgba(56, 189, 248, 0.25);
    box-shadow: 0 0 8px rgba(56, 189, 248, 0.5);
    transition: all 0.05s linear;
  }}
</style>
</head>
<body>

<div class="viewer-wrapper" id="viewerWrapper">
  <!-- 툴바 -->
  <div class="toolbar">
    <div class="toolbar-left">
      <span style="font-size:12px; font-weight:700; color:#cbd5e1; margin-right:4px;">🔍 딥 줌 (10x)</span>
      <button class="btn active" id="btnOrig" onclick="switchLayer('orig')">
        🖼️ 스캔 원본
      </button>
      {"<button class='btn' id='btnOverlay' onclick='switchLayer(\"overlay\")'>📐 AI 오버레이</button>" if has_overlay else ""}
    </div>

    <div class="toolbar-center">
      <button class="btn" onclick="zoomStep(-1)" title="축소 (-)">➖</button>
      <div class="zoom-badge" id="zoomBadge">100%</div>
      <button class="btn" onclick="zoomStep(1)" title="확대 (+)">➕</button>
      
      <span style="border-left:1px solid rgba(255,255,255,0.15); height:16px; margin:0 4px;"></span>
      
      <button class="btn" onclick="setPresetZoom(1.0)">100% 전체</button>
      <button class="btn" onclick="setPresetZoom(2.5)">250% 표준</button>
      <button class="btn" onclick="setPresetZoom(5.0)">500% 상세</button>
      <button class="btn btn-accent" onclick="setPresetZoom(10.0)" title="8pt 미세 활자 초정밀 검수">🔥 1000% (10배)</button>
      <button class="btn" onclick="resetView()" title="원래 위치로 초기화">↺ 리셋</button>
    </div>

    <div class="toolbar-right">
      <button class="btn" onclick="toggleFullscreen()" title="전체화면 전환">⛶ 전체화면</button>
    </div>
  </div>

  <!-- 뷰포트 -->
  <div class="viewport-container" id="viewport">
    <div class="zoom-stage" id="stage">
      <img id="mainImage" class="zoom-image" alt="Newspaper Page">
      <div id="focusBox" class="focus-highlight-box"></div>
    </div>

    <!-- 미니맵 -->
    <div class="minimap" id="minimap">
      <img id="miniImage" alt="Minimap">
      <div class="minimap-rect" id="miniRect"></div>
    </div>

    <!-- 하단 가이드 -->
    <div class="footer-guide">
      💡 <b>마우스 휠</b>: 100%~1000% 줌 &nbsp;|&nbsp; <b>드래그</b>: 지면 이동 &nbsp;|&nbsp; <b>더블클릭</b>: 3.5x 정밀 줌
    </div>
  </div>
</div>

<script>
  const origSrc = "{orig_b64}";
  const overlaySrc = "{overlay_b64}";
  const focusBoxData = {focus_box_json};
  let currentLayer = "orig";

  const viewport = document.getElementById("viewport");
  const stage = document.getElementById("stage");
  const mainImage = document.getElementById("mainImage");
  const focusBoxEl = document.getElementById("focusBox");
  const miniImage = document.getElementById("miniImage");
  const miniRect = document.getElementById("miniRect");
  const zoomBadge = document.getElementById("zoomBadge");
  const btnOrig = document.getElementById("btnOrig");
  const btnOverlay = document.getElementById("btnOverlay");

  // Transform 상태 변수
  let imgNaturalW = 1000;
  let imgNaturalH = 1400;
  let fitScale = 1.0;
  let zoomFactor = 1.0; // 1.0 (100%) ~ 10.0 (1000%)
  let panX = 0;
  let panY = 0;
  let isDragging = false;
  let dragStartX = 0;
  let dragStartY = 0;

  let isInitialized = false;

  mainImage.onload = () => {{
    imgNaturalW = mainImage.naturalWidth || 1000;
    imgNaturalH = mainImage.naturalHeight || 1400;
    if (!isInitialized) {{
      isInitialized = true;
      if (focusBoxData && focusBoxData.ymin !== undefined) {{
        applyFocusBox(focusBoxData);
      }} else {{
        resetView();
      }}
    }} else {{
      // 레이어 전환(원본 <-> 오버레이) 시 현재 줌/팬 상태를 그대로 유지
      applyTransform();
    }}
  }};

  mainImage.src = origSrc;
  if (miniImage) miniImage.src = origSrc;

  function applyFocusBox(box) {{
    const topPx = (box.ymin / 1000.0) * imgNaturalH;
    const leftPx = (box.xmin / 1000.0) * imgNaturalW;
    const widthPx = Math.max(10, ((box.xmax - box.xmin) / 1000.0) * imgNaturalW);
    const heightPx = Math.max(10, ((box.ymax - box.ymin) / 1000.0) * imgNaturalH);

    focusBoxEl.style.top = topPx + "px";
    focusBoxEl.style.left = leftPx + "px";
    focusBoxEl.style.width = widthPx + "px";
    focusBoxEl.style.height = heightPx + "px";
    focusBoxEl.style.display = "block";

    const vW = viewport.clientWidth;
    const vH = viewport.clientHeight;
    fitScale = Math.min((vW - 40) / imgNaturalW, (vH - 40) / imgNaturalH);
    if (fitScale <= 0) fitScale = 0.5;

    // 기사 영역이 화면에 잘 보이도록 2.0x ~ 6.0x 수준으로 적응형 줌 계산
    const targetScale = Math.min((vW * 0.75) / widthPx, (vH * 0.75) / heightPx);
    zoomFactor = Math.max(1.8, Math.min(5.5, targetScale / fitScale));

    const totalScale = fitScale * zoomFactor;
    const boxCenterXPx = leftPx + widthPx / 2;
    const boxCenterYPx = topPx + heightPx / 2;

    panX = (vW / 2) - (boxCenterXPx * totalScale);
    panY = (vH / 2) - (boxCenterYPx * totalScale);

    applyTransform();
  }}

  function switchLayer(layer) {{
    currentLayer = layer;
    if (layer === "overlay" && overlaySrc) {{
      mainImage.src = overlaySrc;
      if (miniImage) miniImage.src = overlaySrc;
      if (btnOverlay) btnOverlay.classList.add("active");
      if (btnOrig) btnOrig.classList.remove("active");
    }} else {{
      mainImage.src = origSrc;
      if (miniImage) miniImage.src = origSrc;
      if (btnOrig) btnOrig.classList.add("active");
      if (btnOverlay) btnOverlay.classList.remove("active");
    }}
  }}

  function resetView() {{
    const vW = viewport.clientWidth;
    const vH = viewport.clientHeight;
    fitScale = Math.min((vW - 40) / imgNaturalW, (vH - 40) / imgNaturalH);
    if (fitScale <= 0) fitScale = 0.5;

    zoomFactor = 1.0;
    const currentW = imgNaturalW * fitScale;
    const currentH = imgNaturalH * fitScale;
    panX = (vW - currentW) / 2;
    panY = (vH - currentH) / 2;
    applyTransform();
  }}

  function applyTransform() {{
    const totalScale = fitScale * zoomFactor;
    stage.style.transform = `translate3d(${{panX}}px, ${{panY}}px, 0px) scale(${{totalScale}})`;
    zoomBadge.innerText = Math.round(zoomFactor * 100) + "%";

    updateMinimap();
  }}

  function setPresetZoom(targetZoom) {{
    const vW = viewport.clientWidth;
    const vH = viewport.clientHeight;
    const centerX = vW / 2;
    const centerY = vH / 2;
    zoomAtPoint(targetZoom, centerX, centerY);
  }}

  function zoomStep(direction) {{
    const stepMultiplier = direction > 0 ? 1.3 : 0.77;
    let newZoom = zoomFactor * stepMultiplier;
    newZoom = Math.max(1.0, Math.min(10.0, newZoom));
    const vW = viewport.clientWidth;
    const vH = viewport.clientHeight;
    zoomAtPoint(newZoom, vW / 2, vH / 2);
  }}

  function zoomAtPoint(newZoom, focalX, focalY) {{
    newZoom = Math.max(1.0, Math.min(10.0, newZoom));
    const oldTotalScale = fitScale * zoomFactor;
    const newTotalScale = fitScale * newZoom;

    // 초점 위치 기준 줌 팬 계산
    panX = focalX - (focalX - panX) * (newTotalScale / oldTotalScale);
    panY = focalY - (focalY - panY) * (newTotalScale / oldTotalScale);
    zoomFactor = newZoom;

    applyTransform();
  }}

  // 마우스 휠 줌 (커서 위치 중심 1.0x ~ 10.0x)
  viewport.addEventListener("wheel", (e) => {{
    e.preventDefault();
    const rect = viewport.getBoundingClientRect();
    const mouseX = e.clientX - rect.left;
    const mouseY = e.clientY - rect.top;

    const delta = e.deltaY < 0 ? 1.15 : 0.87;
    let targetZoom = zoomFactor * delta;
    targetZoom = Math.max(1.0, Math.min(10.0, targetZoom));

    zoomAtPoint(targetZoom, mouseX, mouseY);
  }}, {{ passive: false }});

  // 마우스 드래그 Pan
  viewport.addEventListener("mousedown", (e) => {{
    if (e.button !== 0) return;
    isDragging = true;
    dragStartX = e.clientX - panX;
    dragStartY = e.clientY - panY;
  }});

  window.addEventListener("mousemove", (e) => {{
    if (!isDragging) return;
    panX = e.clientX - dragStartX;
    panY = e.clientY - dragStartY;
    applyTransform();
  }});

  window.addEventListener("mouseup", () => {{
    isDragging = false;
  }});

  // 더블 클릭 시 3.5x 확대 / 리셋 토글
  viewport.addEventListener("dblclick", (e) => {{
    const rect = viewport.getBoundingClientRect();
    const mouseX = e.clientX - rect.left;
    const mouseY = e.clientY - rect.top;

    if (zoomFactor < 2.0) {{
      zoomAtPoint(3.5, mouseX, mouseY);
    }} else {{
      resetView();
    }}
  }});

  // 미니맵 위치 인디케이터 갱신
  function updateMinimap() {{
    const vW = viewport.clientWidth;
    const vH = viewport.clientHeight;
    const totalScale = fitScale * zoomFactor;

    const imgDisplayW = imgNaturalW * totalScale;
    const imgDisplayH = imgNaturalH * totalScale;

    // 미니맵 크기
    const miniW = 100;
    const miniH = 140;

    // 이미지의 미니맵 내 렌더 스케일
    const miniScale = Math.min(miniW / imgNaturalW, miniH / imgNaturalH);
    const mImgW = imgNaturalW * miniScale;
    const mImgH = imgNaturalH * miniScale;
    const mImgLeft = (miniW - mImgW) / 2;
    const mImgTop = (miniH - mImgH) / 2;

    // 현재 뷰포트가 바라보는 이미지의 상대적 영역 [0, 1]
    const visLeft = Math.max(0, -panX / imgDisplayW);
    const visTop = Math.max(0, -panY / imgDisplayH);
    const visRight = Math.min(1, (vW - panX) / imgDisplayW);
    const visBottom = Math.min(1, (vH - panY) / imgDisplayH);

    const rectLeft = mImgLeft + (visLeft * mImgW);
    const rectTop = mImgTop + (visTop * mImgH);
    const rectWidth = Math.max(8, (visRight - visLeft) * mImgW);
    const rectHeight = Math.max(8, (visBottom - visTop) * mImgH);

    miniRect.style.left = rectLeft + "px";
    miniRect.style.top = rectTop + "px";
    miniRect.style.width = rectWidth + "px";
    miniRect.style.height = rectHeight + "px";
  }}

  // 전체화면 토글
  function toggleFullscreen() {{
    const wrapper = document.getElementById("viewerWrapper");
    if (!document.fullscreenElement) {{
      if (wrapper.requestFullscreen) wrapper.requestFullscreen();
      else if (wrapper.webkitRequestFullscreen) wrapper.webkitRequestFullscreen();
    }} else {{
      if (document.exitFullscreen) document.exitFullscreen();
    }}
  }}

  window.addEventListener("resize", () => {{
    resetView();
  }});
</script>

</body>
</html>
"""
    if hasattr(st, "iframe"):
        st.iframe(html_code, height=height + 70)
    else:
        components.html(html_code, height=height + 70, scrolling=False)
