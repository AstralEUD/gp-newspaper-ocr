import pytest
from gp_newspaper_ocr.models.schemas import (
    Point,
    Box,
    LayoutSegment,
    ContinuationInfo,
    Article,
    ImageAsset,
    StandaloneContent,
    PageLayoutResult,
)


def test_box_and_point():
    p = Point(x=150, y=300)
    assert p.x == 150
    assert p.y == 300

    box = Box(ymin=100, xmin=200, ymax=500, xmax=600)
    assert box.to_list() == [100, 200, 500, 600]

    box_from_list = Box.from_list([50, 100, 200, 300])
    assert box_from_list.ymin == 50
    assert box_from_list.xmax == 300

    # 역전된 좌표 자동 정렬 테스트
    inverted_box = Box(ymin=500, xmin=600, ymax=100, xmax=200)
    assert inverted_box.ymin == 100
    assert inverted_box.ymax == 500
    assert inverted_box.xmin == 200
    assert inverted_box.xmax == 600


def test_article_with_l_shape_segments():
    # L자형 기사: 2개의 세그먼트로 구성
    seg1 = LayoutSegment(seq=1, box=Box(ymin=100, xmin=100, ymax=300, xmax=400))
    seg2 = LayoutSegment(seq=2, box=Box(ymin=300, xmin=100, ymax=500, xmax=250))

    article = Article(
        id="art_01",
        headline="대학 축제 성황리 개최",
        subtitle="개교 기념 대동제 개막",
        byline="김철수 기자",
        category="보도",
        layout_segments=[seg1, seg2],
        body_text="지난 15일 본교 캠퍼스에서 개교 기념 대동제가 개막하였다. 수많은 학생들이 참여한 가운데...",
        continuation=ContinuationInfo(direction="to_page", target_page=3, note="3면에 계속"),
        attached_image_ids=["img_01"],
    )

    assert len(article.layout_segments) == 2
    assert article.continuation.target_page == 3
    assert article.attached_image_ids == ["img_01"]


def test_image_asset_irregular_polygon():
    # 비정형 누끼 삽화
    polygon = [
        Point(x=100, y=100),
        Point(x=200, y=100),
        Point(x=250, y=200),
        Point(x=150, y=250),
        Point(x=80, y=180),
    ]

    asset = ImageAsset(
        id="img_01",
        asset_type="illustration",
        shape_type="irregular",
        box=Box(ymin=100, xmin=80, ymax=250, xmax=250),
        polygon=polygon,
        caption="봄맞이 축제 상징 캐릭터 삽화",
        context_text="1985 봄호",
    )

    assert asset.shape_type == "irregular"
    assert len(asset.polygon) == 5
    assert asset.caption == "봄맞이 축제 상징 캐릭터 삽화"


def test_full_page_layout_result_serialization():
    page_data = {
        "issue_date": "1988-05-15",
        "page_num": 1,
        "issue_number": "제150호",
        "masthead": "대학신문",
        "articles": [
            {
                "id": "art_01",
                "headline": "테스트 헤드라인",
                "layout_segments": [{"seq": 1, "box": {"ymin": 100, "xmin": 100, "ymax": 200, "xmax": 200}}],
                "body_text": "본문 내용입니다.",
            }
        ],
        "visual_assets": [
            {
                "id": "img_01",
                "asset_type": "photo",
                "shape_type": "rectangle",
                "box": {"ymin": 300, "xmin": 100, "ymax": 450, "xmax": 300},
                "caption": "행사 현장 사진",
            }
        ],
        "standalone_contents": [
            {
                "id": "ad_01",
                "content_type": "advertisement",
                "title": "출판사 광고",
                "box": {"ymin": 800, "xmin": 50, "ymax": 980, "xmax": 950},
            }
        ],
    }

    result = PageLayoutResult.model_validate(page_data)
    assert result.page_num == 1
    assert result.issue_date == "1988-05-15"
    assert len(result.articles) == 1
    assert len(result.visual_assets) == 1
    assert len(result.standalone_contents) == 1


def test_schema_robust_guardrails():
    # 1. 0~1000 범위 초과/미만 좌표의 자동 클램핑
    clamped_box = Box(ymin=-5.0, xmin=-10.0, ymax=1005.0, xmax=1010.0)
    assert clamped_box.ymin == 0.0
    assert clamped_box.xmin == 0.0
    assert clamped_box.ymax == 1000.0
    assert clamped_box.xmax == 1000.0

    clamped_pt = Point(x=-3.0, y=1050.0)
    assert clamped_pt.x == 0.0
    assert clamped_pt.y == 1000.0

    # 2. '1면', '3면' 문자열 형식 면수 및 한국어 날짜 표기 자동 정규화
    page = PageLayoutResult(page_num="1면", issue_date="1979년 7월 24일")
    assert page.page_num == 1
    assert page.issue_date == "1979-07-24"
    assert PageLayoutResult(issue_date="1979. 5. 28.").issue_date == "1979-05-28"
    assert PageLayoutResult(issue_date="미상").issue_date == "미상"

    cont = ContinuationInfo(direction="3면에 계속", target_page="제3면")
    assert cont.direction == "to_page"
    assert cont.target_page == 3

    # 3. 빈 헤드라인 대체
    art = Article(id="art_01", headline="")
    assert art.headline == "(제목 없음)"
