"""
核心管线：PDF -> 元素 -> 分块

保持原有 core/data 目录结构，实现零代码修改的迁移体验。
"""

from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import os
import re
from time import perf_counter
from threading import RLock
import yaml

from .core.logger import get_logger
from .core.exceptions import ZenParseError
from .data.context_identifier import ChineseFinancialContextIdentifier
from .data.smart_chunker import ChineseFinancialChunker, validate_fiscal_year
from .data.models import ParentChunk, ChildChunk, TableGroup
from .data.standards_detector import StandardsDetector
from .data.report_identity import file_sha256, report_identity

# 页码/页眉页脚清洗正则
PAGE_MARKER_RE = re.compile(
    r"""
    ^(?:第?\s*\d+\s*页(?:\s*/\s*共?\s*\d+\s*页)?   # 第 3 页 / 共 10 页
    |page\s*\d+(?:\s*of\s*\d+)?                  # page 3 of 10
    |\d+\s*/\s*\d+                               # 1/10
    |-?\s*\d+\s*-?                               # - 3 - 或孤立页码
    |[ivxlcdm]+\s*/\s*[ivxlcdm]+)                # 罗马页码  i/x
    $
    """,
    re.IGNORECASE | re.VERBOSE,
)
NUMERIC_LINE_RE = re.compile(r"^[\d\s/.-]{1,15}$")

# [公告日期__]公司__股票代码__简称__报告年份__报告类型
CATALOG_REPORT_NAME_RE = re.compile(
    r"(?:[0-9]{4}-[0-9]{2}-[0-9]{2}__)?"
    r"[^_]+__[0-9]{6}__[^_]+__"
    r"(?P<year>(?:19|20)[0-9]{2})年__"
    r"(?:年度报告|年报|半年度报告|半年报|(?:第?[一二三四1-4])?(?:季度报告|季报))"
)


def _strip_page_markers(text: str) -> str:
    """移除文本中的页码、页眉页脚等整行干扰信息"""
    if not text:
        return text

    kept = []
    for line in text.splitlines():
        stripped = line.strip()
        # 仅对短行的页码样式做过滤，避免误删正文数字（如 211/985）
        if len(stripped) <= 15 and (PAGE_MARKER_RE.match(stripped) or NUMERIC_LINE_RE.match(stripped)):
            continue
        kept.append(line)

    return "\n".join(kept)


class ZenPipeline:
    """整合解析、上下文识别与分块的端到端管线"""

    def __init__(self, config: Union[str, Dict] = "config.yaml"):
        self.logger = get_logger("ZenPipeline")
        self.config = self._load_config(config)
        config_dir = Path(config).resolve().parent if isinstance(config, str) else Path.cwd()
        trusted_dirs = self.config.get("trusted_report_dirs", [])
        if not isinstance(trusted_dirs, list) or any(
            not isinstance(path, (str, Path)) or not str(path).strip() for path in trusted_dirs
        ):
            raise ValueError("trusted_report_dirs 必须是目录路径列表")
        self.trusted_report_dirs = tuple((config_dir / path).resolve() for path in trusted_dirs)
        # The legacy chunker retains source_ref and display_name while building its tree.
        self._chunk_lock = RLock()

        self._parser_config = self._component_config("pdf_parsing")
        context_config = self._component_config("context")
        chunking_config = self._component_config("chunking")

        try:
            self._parser = None
            self.context_identifier = ChineseFinancialContextIdentifier(context_config)
            self.chunker = ChineseFinancialChunker(chunking_config)
            self.standards_detector = StandardsDetector(self.config)
            self.last_standards_profile = None
        except Exception as exc:
            raise ZenParseError(f"组件初始化失败: {exc}") from exc

    @property
    def parser(self):
        if self._parser is None:
            from .data import ChineseFinancialPDFParser
            self._parser = ChineseFinancialPDFParser(self._parser_config)
        return self._parser

    @parser.setter
    def parser(self, parser):
        self._parser = parser

    def _load_config(self, config_source: Union[str, Dict]) -> Dict:
        """加载配置（支持 YAML 路径或字典）"""
        if isinstance(config_source, dict):
            return config_source

        if isinstance(config_source, str) and os.path.exists(config_source):
            with open(config_source, "r", encoding="utf-8") as f:
                loaded = yaml.safe_load(f) or {}
            return loaded

        self.logger.warning(f"未找到配置文件或配置为空: {config_source}，使用默认配置")
        return {}

    def _component_config(self, key: str) -> Dict:
        """
        合并顶层配置和子配置，避免调用方手动平铺字段
        """
        if not isinstance(self.config, dict):
            return {}

        section = self.config.get(key, {})
        if isinstance(section, dict):
            merged = {**self.config, **section}
            return merged

        return dict(self.config)

    def _catalog_fiscal_year(self, pdf_path: str) -> Optional[int]:
        path = Path(pdf_path).resolve()
        if path.suffix.lower() != ".pdf" or not any(root in path.parents for root in self.trusted_report_dirs):
            return None
        match = CATALOG_REPORT_NAME_RE.fullmatch(path.stem)
        return int(match["year"]) if match else None

    def process(
        self,
        pdf_path: str,
        source_ref: Optional[str] = None,
        *,
        fiscal_year: Optional[int] = None,
    ) -> Tuple[List[ParentChunk], List[ChildChunk], List[TableGroup]]:
        """处理单个 PDF。可用 fiscal_year 指定上游已核验的报告财年。"""
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"文件不存在: {pdf_path}")
        validate_fiscal_year(fiscal_year)
        if fiscal_year is None:
            fiscal_year = self._catalog_fiscal_year(pdf_path)

        self.logger.info(f"Step 1: 解析 PDF - {pdf_path}")
        # 传递 source_ref 给 parser (如果 parser 需要记录 source_ref 到 Element)
        # 目前 Element 还没有 source_ref，暂时只传 pdf_path
        elements = self.parser.parse(pdf_path)
        with self._chunk_lock:
            parents, children, groups, profile = self._chunk(elements, pdf_path, source_ref, fiscal_year=fiscal_year)
            self.last_standards_profile = profile
        return parents, children, groups

    def process_report(self, pdf_path, *, backend="mineru", cache_dir=None,
                       executable="mineru-kit", tier="standard"):
        """Parse once and return a JSON-serializable annual report with facts and source links.

        The MinerU cache is bound to the original PDF bytes and parser identity.
        The pdfplumber option provides source cell geometry for digital PDFs.
        """
        from .data.financial_facts import extract_financial_report
        from .data.financial_tables import legacy_tables
        from .data.mineru_backend import mineru_tables

        pdf_path = os.fspath(pdf_path)
        doc_id = file_sha256(pdf_path)
        start = perf_counter()
        if backend == "mineru":
            from .data.pdf_row_recovery import recover_pdf_rows
            elements = mineru_tables(pdf_path, cache_dir=cache_dir, executable=executable, tier=tier)
            elements = recover_pdf_rows(elements, pdf_path)
        elif backend == "pdfplumber":
            elements = legacy_tables(pdf_path)
        else:
            raise ValueError(f"Unknown financial report backend: {backend}")
        if file_sha256(pdf_path) != doc_id:
            raise ValueError("Source PDF changed during extraction")
        parsed = perf_counter()
        report = report_identity(pdf_path, elements, doc_id)
        if backend == "mineru":
            from .data.mineru_backend import MINERU_VERSION
            provenance = {'backend': backend, 'version': MINERU_VERSION, 'tier': tier,
                          'schema': 'docvortex.middle', 'schema_version': '2.0'}
            if elements:
                provenance.update(elements[0].metadata.get('parser_provenance', {}))
        else:
            from importlib.metadata import version
            provenance = {'backend': backend, 'version': version('pdfplumber')}
        report['parser'] = provenance
        result = extract_financial_report(elements, report)
        tables = defaultdict(list)
        for fact in result['facts']:
            evidence = fact['evidence']
            tables[evidence['table_id']].append(fact)
        for element in elements:
            facts = tables.get(element.metadata.get('source_path'))
            if facts:
                element.metadata['financial_facts'] = facts
        extracted = perf_counter()
        with self._chunk_lock:
            parents, children, groups, profile = self._chunk(
                elements, pdf_path, doc_id, fiscal_year=report['fiscal_year'], report=report
            )
            self.last_standards_profile = profile
        return {
            **result, 'schema_version': 'zenparse.financial.v1', 'source': os.path.basename(pdf_path),
            'sources': {doc_id: {'id': doc_id, 'display_name': os.path.basename(pdf_path),
                                 'sha256': doc_id}}, 'report': report,
            'overview': {'accounting_standards': profile.to_dict(), 'table_groups': len(groups)},
            'parents': [p.to_dict() for p in parents], 'children': [c.to_dict() for c in children],
            'timing_seconds': {'parse_or_replay': parsed - start, 'finance': extracted - parsed,
                               'chunking': perf_counter() - extracted},
        }

    def _chunk(self, elements, pdf_path, source_ref, *, fiscal_year, report=None):

        # 清洗页码/页眉页脚，避免干扰 chunk content（保留 metadata.page_numbers）
        self.logger.info("Step 1.5: 清洗页码与页眉页脚")
        for elem in elements:
            content = getattr(elem, "content", "")
            if content:
                elem.content = _strip_page_markers(content)

        self.logger.info("Step 2: 识别上下文与表格组")
        table_groups = self.context_identifier.identify_table_groups(elements)

        self.logger.info("Step 3: 智能分块")
        # 从文件名提取 display_name
        display_name = os.path.basename(pdf_path)
        parent_chunks, child_chunks = self.chunker.create_chunks(
            elements=elements, 
            table_groups=table_groups, 
            source_ref=source_ref,
            display_name=display_name,
            fiscal_year=fiscal_year,
        )

        # 准则判定（不改变返回结构，将结果保存在实例属性中）
        if report is not None:
            for chunk in parent_chunks + child_chunks:
                chunk.metadata.company_name = report['company_name']
                chunk.metadata.company_code = report['company_code']
        profile = self.standards_detector.detect(elements, fiscal_year)
        return parent_chunks, child_chunks, table_groups, profile
