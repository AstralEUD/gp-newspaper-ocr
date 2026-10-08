"""테스트 및 검증용 합성 신문 지면 생성 스크립트.
실제 신문과 유사하게 제호, 다단 텍스트(L자형 기사), 사진 박스, 누끼 삽화, 광고 영역을 배치합니다.
"""

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import numpy as np


def generate_sample_newspaper(
    output_path: Path,
    width: int = 1200,
    height: int = 1700,
    issue_date: str = "1988-05-15",
    page_num: int = 1,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. 고색창연한 신문지 텍스처 배경 (연한 미색 노이즈)
    img = Image.new("RGB", (width, height), color=(248, 246, 240))
    draw = ImageDraw.Draw(img)

    # 미세 노이즈 추가 (스캔 느낌)
    np_img = np.array(img, dtype=np.int16)
    noise = np.random.normal(0, 3, np_img.shape).astype(np.int16)
    noisy_img = np.clip(np_img + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(noisy_img)
    draw = ImageDraw.Draw(img)

    # 2. 지면 외곽 테두리
    margin = 40
    draw.rectangle([margin, margin, width - margin, height - margin], outline=(40, 40, 40), width=2)
    draw.rectangle([margin + 4, margin + 4, width - margin - 4, height - margin - 4], outline=(80, 80, 80), width=1)

    # 3. 제호(Masthead) 영역 (1면 상단)
    # 상단 구분선
    draw.line([(margin, 160), (width - margin, 160)], fill=(40, 40, 40), width=3)
    # 제호 텍스트
    draw.text((margin + 20, 60), "大 學 新 聞", fill=(20, 20, 20))
    draw.text((margin + 20, 110), f"發行日: {issue_date} (第150號) | 1面 종합", fill=(60, 60, 60))

    # 4. 상단 톱 기사 (L자형 기사 배치)
    # 4.1 기사 제목
    draw.text((margin + 20, 180), "[학술 심포지엄] 21세기 대학 교육의 미래와 과제 심층 토론", fill=(20, 20, 20))
    draw.text((margin + 20, 215), "- 전국 주요 대학 학장단 및 학자 150여 명 참석, 열띤 논의 이어져 -", fill=(70, 70, 70))
    draw.line([(margin + 20, 245), (width - margin - 20, 245)], fill=(120, 120, 120), width=1)

    # 4.2 사진 영역 (직사각형)
    photo_box = (margin + 30, 260, margin + 450, 580)
    draw.rectangle(photo_box, fill=(200, 200, 195), outline=(50, 50, 50), width=2)
    draw.text((margin + 120, 400), "[ 심포지엄 개회식 현장 사진 ]", fill=(60, 60, 60))
    # 캡션 (사진 바로 아래)
    draw.text((margin + 30, 590), "▲ 지난 14일 본관 대강당에서 열린 심포지엄에서 기조연설을 경청하는 참석자들.", fill=(50, 50, 50))

    # 4.3 사진 우측 본문 단락 (세그먼트 1)
    for y in range(260, 580, 22):
        draw.line([(margin + 480, y), (width - margin - 30, y)], fill=(80, 80, 80), width=2)

    # 4.4 사진 하단으로 이어지는 본문 단락 (세그먼트 2 - L자형 확장)
    for y in range(630, 850, 22):
        draw.line([(margin + 30, y), (width - margin - 30, y)], fill=(80, 80, 80), width=2)

    # 4.5 지면 연결 안내문
    draw.text((width - margin - 180, 860), "(3면에 계속)", fill=(100, 40, 40))

    # 구분 가로선
    draw.line([(margin, 890), (width - margin, 890)], fill=(40, 40, 40), width=2)

    # 5. 중앙 기사 + 비정형 누끼 삽화
    draw.text((margin + 20, 910), "[문화 기획] 캠퍼스 낭만과 청년 예술의 발자취", fill=(20, 20, 20))
    # 비정형 누끼 일러스트 (원형/다각형 캐릭터 실루엣)
    poly_pts = [
        (margin + 150, 980),
        (margin + 260, 960),
        (margin + 320, 1030),
        (margin + 300, 1140),
        (margin + 210, 1180),
        (margin + 120, 1120),
        (margin + 100, 1030),
    ]
    draw.polygon(poly_pts, fill=(220, 180, 160), outline=(120, 50, 50))
    draw.text((margin + 160, 1060), "누끼 삽화", fill=(50, 20, 20))

    # 삽화 주변 본문 텍스트 라인
    for y in range(960, 1200, 24):
        draw.line([(margin + 350, y), (width - margin - 30, y)], fill=(80, 80, 80), width=2)

    # 구분 가로선
    draw.line([(margin, 1240), (width - margin, 1240)], fill=(40, 40, 40), width=2)

    # 6. 하단 상업 광고 영역 (Standalone Advertisement)
    ad_box = (margin + 20, 1270, width - margin - 20, height - margin - 20)
    draw.rectangle(ad_box, fill=(235, 238, 245), outline=(30, 30, 30), width=2)
    draw.text((margin + 50, 1310), "【 대학 서림 신간 안내 】", fill=(20, 20, 80))
    draw.text((margin + 50, 1370), "신학기 전공 학술서 및 어학 교재 특별 보급전", fill=(50, 50, 50))
    draw.text((margin + 50, 1420), "문의: 학생회관 1층 대학서림 (전화 880-1234)", fill=(80, 80, 80))

    # 저장
    img.save(output_path, quality=95)
    print(f"합성 샘플 신문 지면 생성 완료: {output_path}")


if __name__ == "__main__":
    target = Path("data/input/sample_19880515_p01.jpg")
    generate_sample_newspaper(target)
