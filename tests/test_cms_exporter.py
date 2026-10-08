import pytest
from pathlib import Path
from PIL import Image

from gp_newspaper_ocr.models.schemas import (
    Box,
    LayoutSegment,
    Article,
    ImageAsset,
    PageLayoutResult,
)
from gp_newspaper_ocr.extractor.image_utils import save_page_assets
from gp_newspaper_ocr.exporter.cms_exporter import (
    match_article_images,
    generate_cms_article_payload,
    export_dataset_cms_bundle,
)


def test_match_article_images_and_cms_payload(tmp_path: Path):
    dummy_img = Image.new("RGB", (1000, 1400), color=(255, 255, 255))

    page_res = PageLayoutResult(
        issue_date="1988-05-15",
        page_num=1,
        issue_number="제150호",
        masthead="大學新聞",
        articles=[
            Article(
                id="art_01",
                headline="[학술 심포지엄] 대학 교육의 미래",
                subtitle="전국 학장단 150명 참석",
                byline="김진우 기자",
                category="학술/보도",
                layout_segments=[LayoutSegment(seq=1, box=Box(ymin=150, xmin=400, ymax=400, xmax=950))],
                body_text="학술 심포지엄이 열렸다.\n많은 학자들이 모여 미래 교육을 논의했다.",
                attached_image_ids=["img_01"],
            )
        ],
        visual_assets=[
            ImageAsset(
                id="img_01",
                asset_type="photo",
                shape_type="rectangle",
                box=Box(ymin=150, xmin=50, ymax=350, xmax=380),
                caption="심포지엄 현장 사진",
            )
        ],
    )

    out_dir = tmp_path / "1988-05-15_p01"
    save_page_assets(dummy_img, page_res, out_dir)

    target_art = page_res.articles[0]
    featured, gallery = match_article_images(target_art, page_res, out_dir)

    assert featured is not None
    assert featured.asset_id == "img_01"
    assert featured.caption == "심포지엄 현장 사진"
    assert featured.is_featured is True

    # CMS 페이로드 검증
    payload = generate_cms_article_payload(target_art, page_res, out_dir)
    assert payload.title == "[학술 심포지엄] 대학 교육의 미래"
    assert payload.author == "김진우 기자"
    assert "<figure class=\"article-featured-image" in payload.content_html
    assert "심포지엄 현장 사진" in payload.content_html
    assert "<figcaption" in payload.content_html
    assert payload.featured_media.asset_id == "img_01"

    # 벌크 번들 생성 검증
    bundle_path = export_dataset_cms_bundle(tmp_path)
    assert bundle_path.exists()
    assert bundle_path.stat().st_size > 0
