# 학술대회 발표용 파이프라인 단계별 결과물 이미지 가이드

본 디렉터리는 `gp-newspaper-ocr` 파이프라인의 각 처리 단계에서 생성·활용되는 실제 입출력 이미지를 학술대회 발표자료 및 논문 Figure 제작에 바로 활용할 수 있도록 단계별 번호순으로 정리한 것입니다.

- **대표 샘플 1 (`1979-07-24_p03`)**: 2호 3면 — **기울기 보정 각도 `-0.90°`**가 적용되어 수평 보정 전/후 차이가 뚜렷하고, 시각자산 크롭·레이아웃 그라운딩이 깔끔한 지면 (기사 8건, 시각자산 2건, 독립콘텐츠 6건)
- **대표 샘플 2 (`1979-05-28_p01`)**: 창간호(1호) 1면 — 제호·다단 기사·사진이 밀집된 대표 1면 지면 (기사 17건, 시각자산 10건, 독립콘텐츠 5건)

---

## 단계별 파일 목록 (`<page_id>/` 기준)

| 단계 | 파일명 / 폴더명 | 설명 및 학술대회 활용 포인트 |
| :--- | :--- | :--- |
| **Stage 0. 원본 입력** | `01_raw_input.jpg` | 스캔된 원본 신문 지면 이미지 (`4016×5882` / `4016×5860`) |
| **Stage 1A. 고주파 잉크 투영 수평 보정** | `02a_hf_ink_projection_map.png` | 배경 중앙값 대비 반전 잉크 강도 맵(`bg - arr_t`)과 ±5° 회전 시 외곽 여백 침범을 차단하는 안전 내접 크롭(14% 마진) 시각화 |
| | `02b_deskewed_archive_base.jpg` | `deskew_newspaper_page()`로 수평 보정만 적용된 **아카이브용 순수 원본(`archive_base`)** |
| | `02c_deskew_before_after_grid.jpg` | 보정 전/후 지면에 수평·수직 기준선을 오버레이한 좌우 비교 이미지 (`1979-07-24_p03` 기준 `-0.90°` 보정 확인용) |
| **Stage 1B. VLM 인식용 보정 스트림** | `03a_vlm_illumination_norm.jpg` | `normalize_illumination()` 적용 (국소 배경 추정을 통한 접힘선·불균일 조명 평탄화) |
| | `03b_vlm_bleed_through_attenuated.jpg` | `attenuate_bleed_through()` 적용 (뒷면 인쇄 비침 잔상 노이즈 감쇠) |
| | `03c_vlm_enhanced_final.jpg` | `enhance_scan_contrast()`까지 완료된 **최종 VLM 인식용 스트림 이미지(`image_vlm`)** |
| | `03d_vlm_stream_zoom_comparison.jpg` | `archive_base` vs `image_vlm`의 1:1 확대 비교 크롭 (조명 평탄화·비침 감쇠·잉크 대비 향상 효과 확인) |
| **Stage 1C. 레이아웃 그라운딩** | `04a_grounding_input_resized.jpg` | Stage 1 레이아웃 그라운딩 시 VLM에 입력되는 리사이즈 이미지 (`max_dim=1600`) |
| | `04b_grounding_layout_overlay.jpg` | 그라운딩 완료 후 기사(`layout_segments`), 시각자산(`visual_assets`), 독립콘텐츠(`standalone_contents`) 바운딩 박스/폴리곤 시각화 (`render_layout_overlay`) |
| **Stage 2. 적응형 정밀 크롭 & 재독해** | `05_adaptive_crop_reocr/*.jpg` | 다중 세그먼트(L자형·계단형) 기사의 읽기 순서별 타일 분할 크롭(`*_tile_XX.jpg`), 세로 병합 크롭(`*_merged_XX.jpg`), 시각자산 캡션 확대 크롭(`caption_crop_*.jpg`) |
| **Stage 3. 최종 아카이브 자산 추출** | `06_final_extracted_assets/*.jpg` | 인위적 대비/색조 왜곡이 없는 `archive_base`에서 크롭·트리밍된 최종 사진·삽화·광고·제호 이미지 |

---

## 재생성 방법

```powershell
.\.venv\Scripts\python.exe scripts/export_conference_figures.py
```
