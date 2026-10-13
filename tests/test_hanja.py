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


def test_hanja_greedy_and_incomplete_guard():
    # 복합 어휘 탐욕적 전방 매칭
    assert convert_hanja_word_to_hangul("圖書館長") == "도서관장"
    assert convert_hanja_word_to_hangul("國立大學") == "국립대학"

    # 미등록 희귀 한자가 포함되어 변환되지 못할 경우 원문 보존
    text_with_rare = "圖書館의 \u9fff 資源"
    annotated = annotate_hanja_with_hangul(text_with_rare)
    assert "圖書館(도서관)" in annotated
    assert "資源(자원)" in annotated
    assert "\u9fff(" not in annotated

    # 4. 숫자나 연도 괄호가 붙은 경우 한글 독음이 아니므로 정상적으로 독음 병기되어야 함
    text_year = "大學 (1988년) 總學生會 (1호)"
    annotated_year = annotate_hanja_with_hangul(text_year)
    assert "大學(대학)" in annotated_year
    assert "(1988년)" in annotated_year
    assert "總學生會(총학생회)" in annotated_year
    assert "(1호)" in annotated_year


def test_annotate_hanja_full_and_correction():
    sample = "대한 測定方法등의 하나이며 心理檢査의 原理(원이)인 知能檢査의 發達(발달)에 대…"
    annotated = annotate_hanja_with_hangul(sample)
    assert "測定方法(측정방법)" in annotated
    assert "心理檢査(심리검사)" in annotated
    assert "原理(원리)" in annotated
    assert "(원이)" not in annotated
    assert "知能檢査(지능검사)" in annotated
    assert "發達(발달)" in annotated
    assert "發達(발달)(발달)" not in annotated


def test_annotate_hanja_preserves_suffixes_and_comments():
    # 1. 괄호 안에 접미사(예: '학생들')가 있는 경우 잘리지 않고 보존되어야 함
    sample_suffix = "이번 행사는 學生(학생들)의 자발적 참여로 이루어졌다."
    res_suffix = annotate_hanja_with_hangul(sample_suffix)
    assert "學生(학생)" in res_suffix
    assert "(학생들)" in res_suffix

    # 2. 괄호 안에 독음과 무관한 설명(예: '참석', '전원')이 있는 경우 주석이 보존되어야 함
    sample_comment = "本會(참석) 위원장"
    res_comment = annotate_hanja_with_hangul(sample_comment)
    assert "本會(본회)" in res_comment
    assert "(참석)" in res_comment


