import pytest
from gp_newspaper_ocr.extractor.hanja_utils import (
    annotate_hanja_with_hangul,
    annotate_article_hanja,
    annotate_page_hanja,
    convert_hanja_word_to_hangul,
)
from gp_newspaper_ocr.models.schemas import Article, PageLayoutResult, ImageAsset, StandaloneContent


def test_convert_hanja_word_to_hangul():
    assert convert_hanja_word_to_hangul("總學生會") == "총학생회"
    assert convert_hanja_word_to_hangul("大學校") == "대학교"
    assert convert_hanja_word_to_hangul("慶國大") == "경국대"
    assert convert_hanja_word_to_hangul("選擧") == "선거"


def test_annotate_hanja_with_hangul():
    # 1. 일반 문장 변환
    text1 = "이번 總學生會 選擧는 15日 本館에서 實施된다."
    expected1 = "이번 總學生會(총학생회) 選擧(선거)는 15日(일) 本館(본관)에서 實施(실시)된다."
    assert annotate_hanja_with_hangul(text1) == expected1

    # 2. 이미 괄호 독음이 표기된 경우 중복 표기 방지
    text2 = "國立 慶國大學校(경국대학교) 總長(총장) 談話文"
    expected2 = "國立(국립) 慶國大學校(경국대학교) 總長(총장) 談話文(담화문)"
    assert annotate_hanja_with_hangul(text2) == expected2

    # 3. 한글만 있는 문장은 그대로 유지
    text3 = "학생들의 열띤 참여와 관심이 요구된다."
    assert annotate_hanja_with_hangul(text3) == text3


def test_annotate_article_hanja():
    art = Article(
        id="art_1",
        headline="慶國大 總學生會長 辭任",
        subtitle="15日 臨時總會 開催",
        body_text="總學生會長은 어제 辭任 聲明書를 發表했다.",
        layout_segments=[],
    )
    annotated = annotate_article_hanja(art)
    assert "慶國大(경국대)" in annotated.headline
    assert "總學生會長(총학생회장)" in annotated.headline
    assert "臨時總會(임시총회)" in annotated.subtitle
    assert "聲明書(성명서)" in annotated.body_text
    assert "發表(발표)" in annotated.body_text


def test_annotate_page_hanja():
    page = PageLayoutResult(
        masthead="慶國大學報",
        issue_date="1988.05.20",
        page_num=1,
        articles=[
            Article(
                id="art_1",
                headline="圖書館 擴充 推進",
                body_text="圖書館 空間을 擴大하기로 決定했다.",
                layout_segments=[],
            )
        ],
        visual_assets=[
            ImageAsset(
                id="img_1",
                asset_type="photo",
                caption="本館 前景 사진",
            )
        ],
        standalone_contents=[
            StandaloneContent(
                id="st_1",
                content_type="announcement",
                title="奬學金 申請 案內",
                body_text="學生處에서 奬學金 申請을 받습니다.",
            )
        ],
    )

    annotated_page = annotate_page_hanja(page)
    assert "圖書館(도서관)" in annotated_page.articles[0].headline
    assert "本館(본관)" in annotated_page.visual_assets[0].caption
    assert "奬學金(장학금)" in annotated_page.standalone_contents[0].title
    assert "學生處(학생처)" in annotated_page.standalone_contents[0].body_text
