from __future__ import annotations

from functools import lru_cache
import re
import unicodedata
from typing import Dict, Optional

try:
    import hanja
    HANJA_LIB_AVAILABLE = True
except ImportError:
    HANJA_LIB_AVAILABLE = False

from gp_newspaper_ocr.models.schemas import PageLayoutResult, Article

# CJK 통합 한자 + 확장 A + 호환 한자(U+F900~U+FAFF)
_HANJA_CLASS = r"\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
_HANJA_ANNOTATION_PATTERN = re.compile(
    rf"([{_HANJA_CLASS}]+)(?:\s*[\(\（]\s*([가-힣\s]+)\s*[\)\）])?"
)
_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]")
_HANGUL_JAMO_SPAN_RE = re.compile(r"[\uac00-\ud7a3\u1100-\u11ff]+")
_TRAILING_SPACE_NL_RE = re.compile(r"[ \t]+\n")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


def normalize_ocr_text(text: str) -> str:
    """
    OCR 텍스트의 비표시 제어문자, 전각/비분리 공백, NFD 분리 한글 자모를 정제합니다.
    (CJK 호환 한자 원형은 보존하기 위해 한글 자모 포함 구간만 선택적 NFC 정규화)
    """
    if not text:
        return ""
    cleaned = _ZERO_WIDTH_RE.sub("", text)
    cleaned = cleaned.replace("\u00a0", " ").replace("\u3000", " ")
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")

    if any("\u1100" <= ch <= "\u11ff" for ch in cleaned):
        cleaned = _HANGUL_JAMO_SPAN_RE.sub(
            lambda m: unicodedata.normalize("NFC", m.group(0)),
            cleaned,
        )

    cleaned = _TRAILING_SPACE_NL_RE.sub("\n", cleaned)
    cleaned = _MULTI_NEWLINE_RE.sub("\n\n", cleaned)
    return cleaned.strip()


def normalize_page_ocr_text(page_result: PageLayoutResult) -> PageLayoutResult:
    """지면 전체(제호, 기사, 시각자산 캡션, 독립요소)의 OCR 텍스트를 일괄 정규화합니다."""
    if page_result.masthead:
        page_result.masthead = normalize_ocr_text(page_result.masthead)
    if page_result.issue_number:
        page_result.issue_number = normalize_ocr_text(page_result.issue_number)

    for art in page_result.articles:
        art.headline = normalize_ocr_text(art.headline) or "(제목 없음)"
        if art.subtitle:
            art.subtitle = normalize_ocr_text(art.subtitle)
        if art.byline:
            art.byline = normalize_ocr_text(art.byline)
        if art.body_text:
            art.body_text = normalize_ocr_text(art.body_text)

    for va in page_result.visual_assets:
        if va.caption:
            va.caption = normalize_ocr_text(va.caption)
        if va.context_text:
            va.context_text = normalize_ocr_text(va.context_text)

    for sc in page_result.standalone_contents:
        if sc.title:
            sc.title = normalize_ocr_text(sc.title)
        if sc.body_text:
            sc.body_text = normalize_ocr_text(sc.body_text)

    return page_result


def _is_hanja_char(ch: str) -> bool:
    return (
        ("\u3400" <= ch <= "\u4dbf")
        or ("\u4e00" <= ch <= "\u9fff")
        or ("\uf900" <= ch <= "\ufaff")
    )

# 대학 및 신문 기사에서 빈번하게 등장하는 대표적 한자 어휘 사전
COMMON_HANJA_WORDS: Dict[str, str] = {
    # 대학 및 조직
    "國立": "국립",
    "大學": "대학",
    "大學校": "대학교",
    "新聞": "신문",
    "總學生會": "총학생회",
    "學生會": "학생회",
    "敎授": "교수",
    "敎授會": "교수회",
    "總長": "총장",
    "學長": "학장",
    "處長": "처장",
    "學生處": "학생처",
    "敎務處": "교무처",
    "企劃處": "기획처",
    "總務處": "총무처",
    "圖書館": "도서관",
    "硏究所": "연구소",
    "學術": "학술",
    "學會": "학회",
    "學科": "학과",
    "學部": "학부",
    "專攻": "전공",
    "碩士": "석사",
    "博士": "박사",
    "學士": "학사",
    "學位": "학위",
    "論文": "논문",
    "發表": "발표",
    "討論": "토론",
    "討論": "토론",
    "審議": "심의",
    "委員會": "위원회",
    "理事會": "이사회",
    "同門": "동문",
    "同門會": "동문회",
    "總同門會": "총동문회",
    "開校": "개교",
    "創刊": "창간",
    "紀念": "기념",
    "祝祭": "축제",
    "大同祭": "대동제",
    "體育大會": "체육대회",
    "登錄金": "등록금",
    "奬學金": "장학금",
    "豫算": "예산",
    "選擧": "선거",
    "投票": "투표",
    "當選": "당선",
    "辭任": "사임",
    "就任": "취임",
    "退任": "퇴임",
    "總會": "총회",
    "代議員": "대의원",
    "幹部": "간부",
    "記者": "기자",
    "編輯": "편집",
    "論說": "논설",
    "社說": "사설",
    "企劃": "기획",
    "報道": "보도",
    "文化": "문화",
    "社會": "사회",
    "政治": "정치",
    "經濟": "경제",
    "敎育": "교육",
    "環境": "환경",
    "施設": "시설",
    "空間": "공간",
    "寄宿舍": "기숙사",
    "食堂": "식당",
    "福祉": "복지",
    "改善": "개선",
    "推進": "추진",
    "擴充": "확충",
    "對策": "대책",
    "準備": "준비",
    "支援": "지원",
    "方案": "방안",
    "問題": "문제",
    "狀況": "상황",
    "結果": "결과",
    "原因": "원인",
    "現況": "현황",
    "分析": "분석",
    "展望": "전망",
    "歷史": "역사",
    "未來": "미래",
    "傳統": "전통",
    "發展": "발전",
    "革新": "혁신",
    "國際": "국제",
    "交流": "교류",
    "協定": "협정",
    "締結": "체결",
    "大會": "대회",
    "行事": "행사",
    "開催": "개최",
    "進行": "진행",
    "參席": "참석",
    "參與": "참여",
    "學生": "학생",
    "新入生": "신입생",
    "卒業生": "졸업생",
    "在學生": "재학생",
    "復學生": "복학생",
    "休學": "휴학",
    "復學": "복학",
    "卒業": "졸업",
    "入學": "입학",
    "試驗": "시험",
    "成績": "성적",
    "評價": "평가",
    "講義": "강의",
    "受講": "수강",
    "申請": "신청",
    "變更": "변경",
    "時間表": "시간표",
    "敎養": "교양",
    "專門": "전문",
    "科目": "과목",
    "履修": "이수",
    "點數": "점수",
    "基準": "기준",
    "規定": "규정",
    "改正": "개정",
    "施行": "시행",
    "公報": "공보",
    "公告": "공고",
    "案內": "안내",
    "募集": "모집",
    "選拔": "선발",
    "支援者": "지원자",
    "競爭率": "경쟁률",
    "合格": "합격",
    "不合格": "불합격",
    "定員": "정원",
    "調整": "조정",
    "增員": "증원",
    "減員": "감원",
    "新設": "신설",
    "廢止": "폐지",
    "統合": "통합",
    "分離": "분리",
    "移轉": "이전",
    "新築": "신축",
    "改築": "개축",
    "補修": "보수",
    "工事": "공사",
    "完了": "완료",
    "着工": "착공",
    "竣工": "준공",
    "開館": "개관",
    "閉館": "폐관",
    "利用": "이용",
    "使用": "사용",
    "制限": "제한",
    "擴大": "확대",
    "縮小": "축소",
    "强化": "강화",
    "緩和": "완화",
    "要求": "요구",
    "主張": "주장",
    "聲明": "성명",
    "立場": "입장",
    "表明": "표명",
    "拒否": "거부",
    "受容": "수용",
    "合意": "합의",
    "妥結": "타결",
    "決裂": "결렬",
    "中斷": "중단",
    "再開": "재개",
    "延期": "연기",
    "取消": "취소",
    "代替": "대체",
    "臨時": "임시",
    "定期": "정기",
    "特別": "특별",
    "一般": "일반",
    "主要": "주요",
    "各種": "각종",
    "多樣": "다양",
    "共同": "공동",
    "單獨": "단독",
    "相互": "상호",
    "協約": "협약",
    "協力": "협력",
    "支援金": "지원금",
    "補助金": "보조금",
    "基金": "기금",
    "造成": "조성",
    "運營": "운영",
    "管理": "관리",
    "監督": "감독",
    "監査": "감사",
    "調査": "조사",
    "確認": "확인",
    "檢討": "검토",
    "報告": "보고",
    "發表會": "발표회",
    "展示會": "전시회",
    "公募展": "공모전",
    "受賞": "수상",
    "選定": "선정",
    "表彰": "표창",
    "授與": "수여",
    "記念式": "기념식",
    "式典": "식전",
    "行事場": "행사장",
    "參觀": "참관",
    "訪問": "방문",
    "招請": "초청",
    "講演": "강연",
    "特講": "특강",
    "講師": "강사",
    "講堂": "강당",
    "會議室": "회의실",
    "敎室": "교실",
    "實驗室": "실험실",
    "實習室": "실습실",
    "硏究室": "연구실",
    "事務室": "사무실",
    "運動場": "운동장",
    "體育館": "체육관",
    "本館": "본관",
    "別館": "별관",
    "學生會館": "학생회관",
    "中央": "중앙",
    "本部": "본부",
    "支部": "지부",
    "分校": "분교",
    "慶北": "경북",
    "慶國": "경국",
    "慶國大": "경국대",
    "慶國大學校": "경국대학교",
    "慶北大": "경북대",
    "慶北大學校": "경북대학교",
    "安東": "안동",
    "大邱": "대구",
    "韓國": "한국",
    "大韓民國": "대한민국",
    "政府": "정부",
    "部處": "부처",
    "文敎部": "문교부",
    "敎育部": "교육부",
    "文化觀光部": "문화관광부",
    "財政": "재정",
    "國會": "국회",
    "市廳": "시청",
    "道廳": "도청",
    "實施": "실시",
    "開標": "개표",
    "當選者": "당선자",
    "總選擧": "총선거",
    "委員長": "위원장",
    "副委員長": "부위원장",
    "總學生會長": "총학생회장",
    "副學生會長": "부학생회장",
    "副總學生會長": "부총학생회장",
    "學生會長": "학생회장",
    "總同門會長": "총동문회장",
    "副總長": "부총장",
    "院長": "원장",
    "部長": "부장",
    "課長": "과장",
    "局長": "국장",
    "發行": "발행",
    "發行人": "발행인",
    "發行處": "발행처",
    "編輯人": "편집인",
    "編輯局": "편집국",
    "主筆": "주필",
    "論說委員": "논설위원",
    "聲明書": "성명서",
    "決議文": "결의문",
    "共同聲明": "공동성명",
    "記者會見": "기자회견",
    "記者團": "기자단",
    "祝辭": "축사",
    "式辭": "식사",
    "告別辭": "고별사",
    "慶祝": "경축",
    "創立": "창립",
    "設立": "설립",
    "單科大學": "단과대학",
    "人文大": "인문대",
    "社會大": "사회대",
    "自然大": "자연대",
    "工科大": "공과대",
    "師範大": "사범대",
    "醫科大": "의과대",
    "齒科大": "치과대",
    "藥學大": "약학대",
    "法科大": "법과대",
    "經商大": "경상대",
    "藝術大": "예술대",
    "大學院": "대학원",
    "專任敎員": "전임교원",
    "時間講師": "시간강사",
    "講義料": "강의료",
    "授業料": "수업료",
    "入學金": "입학금",
    "後援會": "후원회",
    "財團": "재단",
    "理事長": "이사장",
    "大講堂": "대강당",
    "小講堂": "소강당",
    "談話": "담화",
    "談話文": "담화문",
    "專講": "전강",
    "專任講師": "전임강사",
    "助敎授": "조교수",
    "副敎授": "부교수",
    "學報社": "학보사",
    "本大學": "본대학",
    "校旗": "교기",
    "奉迎式": "봉영식",
    "明倫": "명륜",
    "靑寫眞": "청사진",
    # 음운 변동 (不 + ㄷ/ㅈ, 六月/十月) 및 대학·인명 고유명사
    "不足": "부족",
    "不條理": "부조리",
    "不實": "부실",
    "不當": "부당",
    "不振": "부진",
    "不渡": "부도",
    "不道德": "부도덕",
    "不適切": "부적절",
    "不注意": "부주의",
    "不自然": "부자연",
    "不正確": "부정확",
    "不正直": "부정직",
    "不調和": "부조화",
    "不動産": "부동산",
    "不作用": "부작용",
    "不適合": "부적합",
    "不正": "부정",
    "不在": "부재",
    "不自由": "부자유",
    "不透明": "불투명",
    "不拘": "불구",
    "不可": "불가",
    "不滿": "불만",
    "不安": "불안",
    "不便": "불편",
    "不法": "불법",
    "不信": "불신",
    "不平": "불평",
    "六月": "유월",
    "十月": "시월",
    "六二五": "육이오",
    "安東大學報": "안동대학보",
    "安東大學": "안동대학",
    "安東大學校": "안동대학교",
    "慶國大學報": "경국대학보",
    "金學守": "김학수",
    "金學長": "김학장",
    "金總長": "김총장",
    "金敎授": "김교수",
    "金博士": "김박사",
    "金武然": "김무연",
    "金美貞": "김미정",
    "金大中": "김대중",
    "金泳三": "김영삼",
    "金鍾泌": "김종필",
}

# 기본 단일 한자 음운 매핑 (단어 사전에 없는 개별 한자 음운 변환용)
COMMON_HANJA_CHARS: Dict[str, str] = {
    "談": "담", "話": "화",
    "大": "대", "學": "학", "校": "교", "生": "생", "會": "회", "敎": "교",
    "授": "수", "總": "총", "長": "장", "處": "처", "圖": "도", "書": "서",
    "館": "관", "硏": "연", "究": "구", "所": "소", "術": "술", "科": "과",
    "部": "부", "院": "원", "專": "전", "攻": "공", "碩": "석", "士": "사",
    "博": "박", "位": "위", "論": "논", "文": "문", "發": "발", "表": "표",
    "討": "토", "審": "심", "議": "의", "委": "위", "員": "원", "理": "리",
    "事": "사", "同": "동", "門": "문", "開": "개", "創": "창", "刊": "간",
    "記": "기", "念": "념", "祝": "축", "祭": "제", "體": "체", "育": "육",
    "登": "등", "錄": "록", "金": "금", "奬": "장", "豫": "예", "算": "산",
    "選": "선", "擧": "거", "投": "투", "票": "표", "當": "당", "辭": "사",
    "任": "임", "就": "취", "退": "퇴", "代": "대", "幹": "간", "者": "자",
    "編": "편", "輯": "집", "說": "설", "社": "사", "企": "기", "劃": "획",
    "報": "보", "道": "도", "化": "화", "政": "정", "治": "치",
    "經": "경", "濟": "제", "環": "환", "境": "경", "施": "시", "設": "설",
    "空": "공", "間": "간", "寄": "기", "宿": "숙", "舍": "사", "食": "식",
    "堂": "당", "福": "복", "祉": "지", "改": "개", "善": "선", "推": "추",
    "進": "진", "擴": "확", "充": "충", "對": "대", "策": "책", "準": "준",
    "備": "비", "支": "지", "援": "원", "方": "방", "案": "안", "問": "문",
    "題": "제", "狀": "상", "況": "황", "結": "결", "果": "과", "原": "원",
    "因": "인", "現": "현", "分": "분", "析": "석", "展": "전", "望": "망",
    "歷": "역", "史": "사", "未": "미", "來": "래", "傳": "전", "統": "통",
    "達": "달", "革": "혁", "新": "신", "國": "국", "際": "제", "交": "교",
    "流": "류", "協": "협", "定": "정", "締": "체", "行": "행", "催": "최",
    "參": "참", "席": "석", "與": "여", "入": "입", "卒": "졸", "業": "업",
    "在": "재", "復": "복", "休": "휴", "試": "시", "驗": "험", "成": "성",
    "績": "적", "評": "평", "價": "가", "講": "강", "義": "의", "受": "수",
    "申": "신", "請": "청", "變": "변", "更": "경", "時": "시", "養": "양",
    "目": "목", "履": "이", "修": "수", "點": "점", "數": "수", "基": "기",
    "規": "규", "公": "공", "告": "고", "募": "모",
    "集": "집", "拔": "발", "競": "경", "爭": "쟁", "率": "율", "合": "합",
    "格": "격", "不": "불", "調": "조", "整": "정", "增": "증",
    "減": "감", "廢": "폐", "止": "지", "離": "리",
    "移": "이", "轉": "전", "築": "축", "工": "공", "完": "완",
    "了": "료", "着": "착", "竣": "준", "閉": "폐", "利": "리", "用": "용",
    "使": "사", "制": "제", "限": "한", "縮": "축", "小": "소", "强": "강",
    "緩": "완", "要": "요", "求": "구", "主": "주", "張": "장", "聲": "성",
    "明": "명", "立": "립", "場": "장", "拒": "거", "否": "부", "容": "용",
    "妥": "타", "決": "결", "裂": "렬", "斷": "단", "再": "재", "延": "연",
    "期": "기", "取": "취", "消": "소", "臨": "임", "特": "특", "別": "별",
    "各": "각", "種": "종", "多": "다", "樣": "양",
    "共": "공", "單": "단", "獨": "독", "約": "약", "力": "력", "補": "보",
    "助": "조", "造": "조", "運": "운", "營": "영", "管": "관", "督": "독",
    "査": "사", "確": "확", "認": "인", "檢": "검",
    "示": "시", "賞": "상", "彰": "창", "式": "식", "典": "전",
    "訪": "방", "招": "초", "演": "연", "室": "실",
    "動": "동", "本": "본", "中": "중", "央": "앙",
    "慶": "경", "北": "북", "安": "안", "東": "동", "邱": "구", "韓": "한",
    "府": "부", "財": "재", "市": "시", "廳": "청", "道": "도", "年": "년",
    "月": "월", "日": "일", "分": "분", "秒": "초", "號": "호",
    "面": "면", "版": "판", "篇": "편", "章": "장", "節": "절", "條": "조",
    "項": "항", "段": "단", "第": "제", "次": "차", "回": "회",
    "人": "인", "民": "민", "家": "가", "世": "세", "界": "계",
}

_SURNAME_KIM_TITLES = (
    "學長", "總長", "敎授", "博士", "處長", "部長", "課長", "院長", "局長",
    "委員長", "會長", "議員", "記者", "先生", "氏", "君", "孃",
)
_NON_SURNAME_GOLD_PREFIXES = (
    "金融", "金額", "金利", "金庫", "金錢", "金屬", "金剛", "金星", "金冠",
    "金鑛", "金品", "金塊", "金貨", "金字", "金本", "金銀", "金石", "金言",
    "金箔", "金婚", "金曜",
)


def _apply_korean_hanja_phonology(norm_word: str, hangul: str) -> str:
    """한국어 한자 음운 규칙(不+ㄷ/ㅈ→부) 및 성씨(金+인명/직함→김)를 보정합니다."""
    if not norm_word or not hangul or len(norm_word) != len(hangul):
        return hangul

    chars = list(hangul)
    # 1. '不' 뒤에 초성 'ㄷ'(index=3) 또는 'ㅈ'(index=12)이 오면 '불' -> '부'
    for i in range(len(norm_word) - 1):
        if norm_word[i] == "不" and chars[i] == "불":
            nxt = chars[i + 1]
            if "가" <= nxt <= "힣":
                cho_idx = (ord(nxt) - 0xAC00) // 588
                if cho_idx in (3, 12):
                    chars[i] = "부"

    # 2. '金' 성씨 결합 규칙 (단독 1글자 '金'은 '금' 유지)
    if norm_word.startswith("金") and len(norm_word) >= 2 and chars[0] == "금":
        if not norm_word.startswith(_NON_SURNAME_GOLD_PREFIXES):
            has_title = any(norm_word.endswith(t) for t in _SURNAME_KIM_TITLES)
            if len(norm_word) == 3 or has_title:
                chars[0] = "김"

    return "".join(chars)


@lru_cache(maxsize=4096)
def convert_hanja_word_to_hangul(hanja_word: str) -> str:
    """단일 한자 단어 또는 어절을 한글 독음으로 변환합니다 (CJK 호환 한자 NFKC·음운 규칙 지원)."""
    if not hanja_word:
        return ""

    norm_word = unicodedata.normalize("NFKC", hanja_word)

    # 1. 복합 어휘 사전에 등록되어 있는지 우선 확인 (원본 및 NFKC 정규화본 모두 확인)
    if hanja_word in COMMON_HANJA_WORDS:
        return COMMON_HANJA_WORDS[hanja_word]
    if norm_word in COMMON_HANJA_WORDS:
        return COMMON_HANJA_WORDS[norm_word]

    # 2. 대용량 한국어 한자 라이브러리(KS X 1001 및 Unihan 전역 한자) 활용 완전 변환
    if HANJA_LIB_AVAILABLE:
        for candidate in (hanja_word, norm_word):
            converted = hanja.translate(candidate, "substitution")
            if not any(_is_hanja_char(ch) for ch in converted):
                return _apply_korean_hanja_phonology(norm_word, converted)

    # 3. 폴백: 복합 어휘 사전 및 내장 글자 사전 기반 탐욕적(Greedy) 전방 일치 변환
    result = []
    i = 0
    n = len(hanja_word)
    while i < n:
        matched = False
        # 긴 단어 우선 매칭 (최대 길이 8부터 2까지)
        for length in range(min(8, n - i), 1, -1):
            sub = hanja_word[i : i + length]
            sub_norm = unicodedata.normalize("NFKC", sub)
            if sub in COMMON_HANJA_WORDS:
                result.append(COMMON_HANJA_WORDS[sub])
                i += length
                matched = True
                break
            if sub_norm in COMMON_HANJA_WORDS:
                result.append(COMMON_HANJA_WORDS[sub_norm])
                i += length
                matched = True
                break
        if not matched:
            ch = hanja_word[i]
            ch_norm = unicodedata.normalize("NFKC", ch)
            if HANJA_LIB_AVAILABLE:
                tr = hanja.translate(ch, "substitution")
                if _is_hanja_char(tr):
                    tr = hanja.translate(ch_norm, "substitution")
                if not _is_hanja_char(tr):
                    result.append(tr)
                else:
                    result.append(COMMON_HANJA_CHARS.get(ch, COMMON_HANJA_CHARS.get(ch_norm, ch)))
            else:
                result.append(COMMON_HANJA_CHARS.get(ch, COMMON_HANJA_CHARS.get(ch_norm, ch)))
            i += 1

    return _apply_korean_hanja_phonology(norm_word, "".join(result))


# 문맥·성씨·관용 독음으로 복수 음가가 유효한 한자 (AI 교열/수동 검수 독음 보존용)
_VALID_ALTERNATE_CHAR_READINGS: Dict[str, set[str]] = {
    "金": {"금", "김"}, "金": {"금", "김"},
    "年": {"년", "연"}, "六": {"육", "유", "륙"}, "十": {"십", "시"},
    "不": {"불", "부"}, "車": {"차", "거"}, "樂": {"악", "락", "낙", "요"},
    "說": {"설", "세", "열"}, "度": {"도", "탁"}, "率": {"율", "률", "솔"},
    "殺": {"살", "쇄"}, "易": {"역", "이"}, "行": {"행", "항"},
    "更": {"경", "갱"}, "復": {"복", "부"}, "省": {"성", "생"},
    "見": {"견", "현"}, "降": {"강", "항"}, "切": {"절", "체"},
    "龜": {"귀", "구", "균"}, "句": {"구", "귀"}, "惡": {"악", "오"},
    "便": {"편", "변"}, "數": {"수", "삭", "촉"}, "讀": {"독", "두"},
    "洞": {"동", "통"}, "北": {"북", "배"}, "暴": {"폭", "포"},
    "參": {"참", "삼"}, "茶": {"다", "차"}, "宅": {"택", "댁"},
    "李": {"이", "리"}, "李": {"이", "리"}, "羅": {"나", "라"}, "羅": {"나", "라"},
    "柳": {"유", "류"}, "柳": {"유", "류"}, "林": {"임", "림"}, "林": {"임", "림"},
    "盧": {"노", "로"}, "盧": {"노", "로"}, "梁": {"양", "량"}, "梁": {"양", "량"},
    "呂": {"여", "려"}, "呂": {"여", "려"}, "廉": {"염", "렴"}, "廉": {"염", "렴"},
    "劉": {"유", "류"}, "劉": {"유", "류"}, "陸": {"육", "륙"}, "陸": {"육", "륙"},
    "龍": {"용", "룡"}, "龍": {"용", "룡"},
}


def _is_dueum_variant(c1: str, c2: str) -> bool:
    """두 한글 음절이 두음법칙(초성 ㄹ↔ㄴ↔ㅇ, 중성·종성 동일) 변이인지 판별합니다."""
    if not (c1 and c2 and "가" <= c1 <= "힣" and "가" <= c2 <= "힣"):
        return False
    o1 = ord(c1) - 0xAC00
    o2 = ord(c2) - 0xAC00
    cho1, rem1 = divmod(o1, 588)
    cho2, rem2 = divmod(o2, 588)
    if rem1 != rem2:
        return False
    # 초성 인덱스: ㄴ=2, ㄹ=5, ㅇ=11
    return {cho1, cho2} <= {2, 5, 11}


def _is_valid_contextual_reading(hanja_block: str, existing: str, standard: str) -> bool:
    """기존 병기 독음이 성씨·관용·어두 두음법칙 범위 내에서 유효한 문맥 독음인지 확인합니다."""
    if len(existing) != len(hanja_block) or len(standard) != len(hanja_block):
        return False
    for idx, (h_ch, ex_ch, std_ch) in enumerate(zip(hanja_block, existing, standard)):
        if ex_ch == std_ch:
            continue
        h_norm = unicodedata.normalize("NFKC", h_ch)
        alt_set = _VALID_ALTERNATE_CHAR_READINGS.get(h_ch) or _VALID_ALTERNATE_CHAR_READINGS.get(h_norm)
        if alt_set and ex_ch in alt_set:
            continue
        # 어두(첫 음절 또는 단독 1자 접미사)에서의 두음법칙 변이 허용 (예: 年(년) vs 연)
        if idx == 0 and _is_dueum_variant(ex_ch, std_ch):
            continue
        return False
    return True


def annotate_hanja_with_hangul(text: str) -> str:
    """
    텍스트 내의 모든 한자(漢字) 블록을 찾아 원문 한자 뒤에 괄호로 한글 독음을 완전 병기합니다.
    예: '대한 測定方法등의 하나이며 心理檢査의 原理인 知能檢査의 發達'
        -> '대한 測定方法(측정방법)등의 하나이며 心理檢査(심리검사)의 原理(원리)인 知能檢査(지능검사)의 發達(발달)'

    - 이미 괄호로 한글이 정확히 병기되어 있는 경우(예: '發達(발달)')는 중복 병기하지 않습니다.
    - 성씨/관용/두음법칙 등 문맥상 유효한 기존 독음(예: '金大中(김대중)', '1988年(년)', '十月(시월)')은 보존합니다.
    - 기존에 잘못되거나 불완전한 OCR 오인식 독음이 병기된 경우(예: '原理(원이)')는 표준 독음('原理(원리)')으로 교정합니다.
    - 한자 뒤의 괄호가 독음이 아닌 별도 문장/주석인 경우(예: '學生 (전원 참석)')는 괄호 구문을 보존합니다.
    - 미등록 희귀 한자 등으로 일부 글자가 한글로 변환되지 못하고 한자가 잔존하는 경우 원문을 보존합니다.
    """
    if not text:
        return ""

    def _replace_match(match: re.Match) -> str:
        hanja_block = match.group(1)
        existing_hangul = match.group(2)

        hangul_reading = convert_hanja_word_to_hangul(hanja_block)
        # 만약 한글로 전혀 변환되지 않았거나, 변환 결과에 여전히 한자가 남아있는 불완전 변환인 경우 원문 유지
        if hangul_reading == hanja_block or any(_is_hanja_char(ch) for ch in hangul_reading):
            return match.group(0)

        if existing_hangul:
            clean_exist = existing_hangul.replace(" ", "")
            # 1. 이미 정확한 표준 독음이 병기되어 있는 경우 (예: 發達(발달)) -> 표준 병기 반환
            if clean_exist == hangul_reading:
                return f"{hanja_block}({hangul_reading})"

            # 1-B. 성씨·관용·어두 두음법칙 등 문맥상 유효한 독음(예: 金大中(김대중), 1988年(년), 十月(시월)) 보존
            if _is_valid_contextual_reading(hanja_block, clean_exist, hangul_reading):
                return f"{hanja_block}({clean_exist})"

            # 2. 음절 수가 동일하고 1글자 이하 차이나는 OCR 오인식 독음인 경우 (예: 原理(원이) -> 원리)
            #    단, 글자가 전혀 겹치지 않는 별도 단어/주석(예: 學生(참석))은 오독이 아닌 별도 주석으로 분류
            if len(clean_exist) == len(hangul_reading):
                matching_chars = sum(c1 == c2 for c1, c2 in zip(clean_exist, hangul_reading))
                is_reading_typo = (len(hangul_reading) >= 2 and matching_chars >= len(hangul_reading) - 1)
                if is_reading_typo:
                    return f"{hanja_block}({hangul_reading})"

            # 3. 독음 괄호가 아닌 별도의 접미사/설명/주석인 경우 (예: 學生(학생들), 學生 (참석))
            #    독음을 병기하되 기존 괄호 내용을 온전히 보존
            return f"{hanja_block}({hangul_reading}) ({existing_hangul})"

        return f"{hanja_block}({hangul_reading})"

    return _HANJA_ANNOTATION_PATTERN.sub(_replace_match, text)


def annotate_article_hanja(article: Article) -> Article:
    """단일 기사의 표제, 부제, 본문에 한자-한글 병기를 적용합니다."""
    article.headline = annotate_hanja_with_hangul(article.headline)
    if article.subtitle:
        article.subtitle = annotate_hanja_with_hangul(article.subtitle)
    if article.body_text:
        article.body_text = annotate_hanja_with_hangul(article.body_text)
    return article


def annotate_page_hanja(page_result: PageLayoutResult) -> PageLayoutResult:
    """지면 전체의 기사, 시각 자산 캡션, 독립 요소(공고 등)에 한자-한글 독음 병기를 일괄 적용합니다."""
    for art in page_result.articles:
        annotate_article_hanja(art)
    for va in page_result.visual_assets:
        if va.caption:
            va.caption = annotate_hanja_with_hangul(va.caption)
        if va.context_text:
            va.context_text = annotate_hanja_with_hangul(va.context_text)
    for sc in page_result.standalone_contents:
        if sc.title:
            sc.title = annotate_hanja_with_hangul(sc.title)
        if sc.body_text:
            sc.body_text = annotate_hanja_with_hangul(sc.body_text)
    return page_result
