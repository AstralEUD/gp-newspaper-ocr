"""학술 연구·논문 출판용 코퍼스 텍스트 마이닝 및 워드클라우드 생성 패키지."""

from gp_newspaper_ocr.analytics.wordcloud_generator import (
    COLOR_PALETTES,
    DEFAULT_KOREAN_NEWSPAPER_STOPWORDS,
    KIWI_AVAILABLE,
    CorpusDocument,
    TermStat,
    WordCloudConfig,
    WordCloudResult,
    compute_corpus_term_stats,
    discover_korean_fonts,
    generate_wordcloud_from_config,
    generate_wordcloud_from_output_dir,
    load_archive_documents,
    render_wordcloud_visuals,
    tokenize_text,
)

__all__ = [
    "COLOR_PALETTES",
    "DEFAULT_KOREAN_NEWSPAPER_STOPWORDS",
    "KIWI_AVAILABLE",
    "CorpusDocument",
    "TermStat",
    "WordCloudConfig",
    "WordCloudResult",
    "compute_corpus_term_stats",
    "discover_korean_fonts",
    "generate_wordcloud_from_config",
    "generate_wordcloud_from_output_dir",
    "load_archive_documents",
    "render_wordcloud_visuals",
    "tokenize_text",
]
