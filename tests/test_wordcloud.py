import csv
import io
import json
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from PIL import Image

from gp_newspaper_ocr.analytics.wordcloud_generator import (
    CorpusDocument,
    WordCloudConfig,
    compute_corpus_term_stats,
    discover_korean_fonts,
    generate_wordcloud_from_config,
    load_archive_documents,
    tokenize_text,
)
from gp_newspaper_ocr.orchestrator.db import CheckpointDatabase


def test_paired_hanja_single_counting_and_modes():
    sample = "總學生會(총학생회)는 등록금 협상을 벌였다. 總學生會는 성명서를 냈다."

    # 1. hangul_unified: 병기+단독 한자 모두 '총학생회' 2회로 정확히 단일 집계 (이중 카운팅 4회 금지)
    cfg_uni = WordCloudConfig(hanja_mode="hangul_unified", strip_korean_particles=True)
    toks_uni = tokenize_text(sample, cfg_uni)
    assert toks_uni.count("총학생회") == 2
    assert "總學生會" not in toks_uni

    # 2. keep_paired: 병기 원형 '總學生會(총학생회)' 단일 토큰 1회 + 단독 한자 '總學生會' 1회
    cfg_keep = WordCloudConfig(hanja_mode="keep_paired", strip_korean_particles=True)
    toks_keep = tokenize_text(sample, cfg_keep)
    assert toks_keep.count("總學生會(총학생회)") == 1
    assert toks_keep.count("總學生會") == 1

    # 3. hanja_only: 한자 토큰만 남김
    cfg_hanja = WordCloudConfig(hanja_mode="hanja_only")
    toks_hanja = tokenize_text(sample, cfg_hanja)
    assert toks_hanja.count("總學生會") == 2
    assert "등록금" not in toks_hanja

    # 4. hangul_only_drop_hanja: 병기 속 한글 '총학생회'는 살리고 독립 한자 '總學生會'는 제외
    cfg_drop = WordCloudConfig(hanja_mode="hangul_only_drop_hanja")
    toks_drop = tokenize_text(sample, cfg_drop)
    assert toks_drop.count("총학생회") == 1
    assert "등록금" in toks_drop
    assert "總學生會" not in toks_drop


def test_particle_stripping_user_dict_and_synonyms():
    text = (
        "6월 민주항쟁을 기념하며 동아리와 교수회는 총학을 중심으로 소극장 운동을 펼쳤다. "
        "[판독불가] ㄱㅏ을 등록금에서 장학금으로 지원했다."
    )
    cfg = WordCloudConfig(
        tokenizer_mode="builtin_korean",
        strip_korean_particles=True,
        exclude_unreadable_markers=True,
        user_dict=["6월 민주항쟁", "소극장 운동"],
        synonym_map={"총학": "총학생회"},
    )
    toks = tokenize_text(text, cfg)
    assert "6월 민주항쟁" in toks
    assert "소극장 운동" in toks
    assert "동아리" in toks  # 보호 명사('리' 탈락 금지)
    assert "교수회" in toks
    assert "총학생회" in toks
    assert "총학" not in toks
    assert "등록금" in toks
    assert "장학금" in toks
    assert "판독불가" not in toks


def test_exact_statistical_weightings_tf_df_tfidf_and_log_odds():
    docs = [
        CorpusDocument(
            doc_id="a1",
            issue_date="1987-06-10",
            category="정치",
            headline="민주항쟁 선언",
            body_text="민주항쟁 시민학생이 참여했다. 캠퍼스 소식.",
        ),
        CorpusDocument(
            doc_id="a2",
            issue_date="1987-06-15",
            category="정치",
            headline="민주항쟁 개헌 논의",
            body_text="민주항쟁 개헌 토론. 캠퍼스 소식.",
        ),
        CorpusDocument(
            doc_id="b1",
            issue_date="1990-05-10",
            category="학술",
            headline="양자역학 심포지엄",
            body_text="심포지엄 논문 발표가 진행되었다. 캠퍼스 소식.",
        ),
        CorpusDocument(
            doc_id="b2",
            issue_date="1990-05-20",
            category="학술",
            headline="생명공학 학술제",
            body_text="생명공학 실험 논문 발표. 캠퍼스 소식.",
        ),
    ]

    # 1. 가중 TF 및 max_df_ratio 검증 ('캠퍼스'는 4/4=1.0 > 0.85 이므로 컷오프됨)
    cfg_tf = WordCloudConfig(
        weighting="tf",
        headline_weight=3.0,
        body_weight=1.0,
        min_tf=2,
        min_df=1,
        max_df_ratio=0.85,
    )
    stats_tf, _ = compute_corpus_term_stats(docs, cfg_tf)
    map_tf = {s.term: s for s in stats_tf}
    assert "캠퍼스" not in map_tf
    assert map_tf["민주항쟁"].tf == 4
    assert map_tf["민주항쟁"].df == 2
    assert map_tf["민주항쟁"].weighted_tf == 8.0  # 표제 2회(6.0) + 본문 2회(2.0)

    # 2. Monroe et al. (2008) Log-Odds Ratio z-score: 정치 카테고리 필터 시 '민주항쟁'이 높은 양의 z-score 획득
    cfg_lo = WordCloudConfig(
        categories=["정치"],
        weighting="log_odds",
        min_tf=1,
        min_df=1,
        max_df_ratio=1.0,
    )
    stats_lo, summary_lo = compute_corpus_term_stats(docs, cfg_lo)
    assert summary_lo["filtered_docs"] == 2
    assert summary_lo["background_docs"] == 2
    assert stats_lo[0].term == "민주항쟁"
    assert stats_lo[0].log_odds_z > 0


def test_deterministic_rendering_dpi_svg_and_publication_zip():
    docs = [
        CorpusDocument(
            doc_id=f"d{i}",
            issue_date="1988-05-15",
            category="보도",
            headline="대학 교육 & 연구 <특집>" if i == 0 else "등록금 학생 복지 정책",
            body_text="총학생회 도서관 학술제 심포지엄 장학금 기숙사 캠퍼스 민주화 교양",
        )
        for i in range(6)
    ]

    fonts = discover_korean_fonts()
    chosen_font = fonts[0]["path"] if fonts else None

    cfg = WordCloudConfig(
        width=900,
        height=600,
        dpi=600,
        min_tf=1,
        max_df_ratio=1.0,
        max_words=20,
        font_path=chosen_font,
        random_seed=123,
        color_palette="grayscale_print",
        mask_shape="ellipse",
        ngram_mode="unigram_bigram",
        min_bigram_tf=2,
    )

    res1 = generate_wordcloud_from_config(docs, cfg)
    res2 = generate_wordcloud_from_config(docs, cfg)

    # 1. 결정론적 동일 seed 출력 검증
    assert res1.png_bytes == res2.png_bytes
    assert res1.svg_content == res2.svg_content

    # 2. PNG 해상도 및 DPI 메타데이터 검증
    with Image.open(io.BytesIO(res1.png_bytes)) as im:
        assert im.size == (900, 600)
        dpi_meta = im.info.get("dpi")
        assert dpi_meta is not None
        assert round(dpi_meta[0]) == 600 and round(dpi_meta[1]) == 600

    # 3. SVG XML 유효성 및 XML 이스케이프 검증
    root = ET.fromstring(res1.svg_content)
    assert root.tag.endswith("svg")
    assert len(res1.term_stats) > 0

    # 4. 논문 출판 통합 ZIP 패키지 완결성 검증
    zip_bytes = res1.export_publication_zip()
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        names = set(zf.namelist())
        assert {
            "wordcloud_600dpi.png",
            "wordcloud_vector.svg",
            "word_frequencies.csv",
            "reproducibility_config.json",
            "methodology_note.txt",
        }.issubset(names)

        csv_text = zf.read("word_frequencies.csv").decode("utf-8-sig")
        rows = list(csv.reader(io.StringIO(csv_text)))
        assert rows[0][0] == "rank"
        assert len(rows) > 1

        note_text = zf.read("methodology_note.txt").decode("utf-8-sig")
        assert "random_seed=123" in note_text


def test_load_archive_documents_with_db_qa_filter(tmp_path: Path):
    out_dir = tmp_path / "output_dataset"
    p1 = out_dir / "1988-05-15_p01"
    p2 = out_dir / "1988-05-15_p02"
    p1.mkdir(parents=True)
    p2.mkdir(parents=True)

    f1 = tmp_path / "p1.jpg"
    f2 = tmp_path / "p2.jpg"
    f1.write_bytes(b"page1")
    f2.write_bytes(b"page2")

    db = CheckpointDatabase(tmp_path / "state.sqlite")
    db.register_files([f1, f2])
    t1_id = [t.task_id for t in db.get_all_tasks() if t.file_path.endswith("p1.jpg")][0]
    t2_id = [t.task_id for t in db.get_all_tasks() if t.file_path.endswith("p2.jpg")][0]
    db.set_task_status(t1_id, status="completed", output_dir=str(p1))
    db.set_task_status(t2_id, status="needs_review", output_dir=str(p2))

    (p1 / "page_meta.json").write_text(
        json.dumps({
            "issue_date": "1988-05-15",
            "page_num": 1,
            "articles": [{"id": "a1", "headline": "승인기사", "body_text": "승인키워드 반복 승인키워드"}],
        }, ensure_ascii=False),
        encoding="utf-8",
    )
    (p2 / "page_meta.json").write_text(
        json.dumps({
            "issue_date": "1988-05-15",
            "page_num": 2,
            "articles": [{"id": "a2", "headline": "미검수기사", "body_text": "검수전키워드 반복 검수전키워드"}],
        }, ensure_ascii=False),
        encoding="utf-8",
    )

    docs = load_archive_documents(out_dir, db=db)
    assert len(docs) == 2

    cfg_comp = WordCloudConfig(qa_status_filter="completed_only", min_tf=1, max_df_ratio=1.0)
    stats_comp, _ = compute_corpus_term_stats(docs, cfg_comp)
    terms_comp = {s.term for s in stats_comp}
    assert "승인키워드" in terms_comp
    assert "검수전키워드" not in terms_comp
