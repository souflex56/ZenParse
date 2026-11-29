"""
ZenParse 数据处理模块

专注于 PDF -> 元素 -> 分块 的独立流水线。
"""

from .smart_chunker import SmartChunker, ChineseFinancialChunker
from .context_identifier import TableContextIdentifier, ChineseFinancialContextIdentifier
from .models import (
    DocumentElement,
    ElementType,
    TableGroup,
    TableType,
    Chunk,
    ChunkType,
    ChunkMetadata,
    ChunkingResult,
    ProcessingStats,
    ParentChunk,
    ChildChunk,
)
from .utils import (
    split_sentences,
    calculate_chunk_quality,
    extract_financial_terms,
    calculate_chinese_ratio,
    clean_text,
)

__all__ = [
    "SmartPDFParser",
    "ChineseFinancialPDFParser",
    "TableContextIdentifier",
    "ChineseFinancialContextIdentifier",
    "SmartChunker",
    "ChineseFinancialChunker",
    "DocumentElement",
    "ElementType",
    "TableGroup",
    "TableType",
    "Chunk",
    "ChunkType",
    "ChunkMetadata",
    "ChunkingResult",
    "ProcessingStats",
    "ParentChunk",
    "ChildChunk",
    "split_sentences",
    "calculate_chunk_quality",
    "extract_financial_terms",
    "calculate_chinese_ratio",
    "clean_text",
]


def __getattr__(name):
    if name in ("SmartPDFParser", "ChineseFinancialPDFParser"):
        from . import pdf_parser
        return getattr(pdf_parser, name)
    raise AttributeError(name)
