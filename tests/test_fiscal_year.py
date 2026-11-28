from unittest.mock import Mock

import pytest

from zenparse.data.models import Chunk, ChunkMetadata, ChunkType, DocumentElement, StandardFlag
from zenparse.pipeline import ZenPipeline


@pytest.fixture
def pipeline(monkeypatch):
    # Keep the real chunker, context identifier and standards detector.
    monkeypatch.setattr("zenparse.pipeline.ChineseFinancialPDFParser", Mock())
    return ZenPipeline({})


def chunk(year):
    return Chunk(metadata=ChunkMetadata(fiscal_year=year))


@pytest.mark.parametrize(("filename", "expected"), [
    ("2020-01-21__公司__2019年__年度报告.pdf", 2019),
    ("2020-01-21__公司__2019年年度报告.pdf", 2019),
    ("2019年度报告.pdf", 2019),
    ("2020年__2019年度报告.pdf", 2019),
    ("2021年第一季度报告.pdf", 2021),
    ("2020年半年度报告.pdf", 2020),
    ("公司__1998年__半年报.pdf", 1998),
    ("公司2020年三季报.pdf", 2020),
])
def test_title_year_overrides_conflicting_chunks(pipeline, filename, expected):
    assert pipeline._infer_fiscal_year([chunk(2018)], [chunk(2017)], filename) == expected


@pytest.mark.parametrize(("filename", "expected"), [
    ("report_2020.pdf", 2020),
    ("2020-01-21__财报_2019.pdf", 2019),
    ("2020-01-21.pdf", None),
    ("2020.01.21.pdf", None),
    ("2020年1月21日.pdf", None),
    ("20200121.pdf", None),
    ("代码_120197.pdf", None),
    ("财报_2019_2020.pdf", None),
    ("2020年__2019年__财报.pdf", None),
    ("2019年度报告__2020年度报告.pdf", None),
])
def test_filename_without_chunk_evidence(pipeline, filename, expected):
    assert pipeline._infer_fiscal_year([], [], filename) == expected


@pytest.mark.parametrize(("parent_year", "child_year", "expected"), [
    ("2019", 2019, 2019),
    (2019, 2020, None),
    (2020, 2019, None),
    (1900, None, 1900),
    (None, "2099", 2099),
])
def test_chunk_consensus_precedes_unlabeled_filename(pipeline, parent_year, child_year, expected):
    assert pipeline._infer_fiscal_year(
        [chunk(parent_year)], [chunk(child_year)], "report_2022.pdf"
    ) == expected


@pytest.mark.parametrize("invalid", [True, 2018.8, "17", 1899, 2100, "unknown"])
def test_invalid_chunk_year_allows_filename_fallback(pipeline, invalid):
    assert pipeline._infer_fiscal_year([chunk(invalid)], [], "report_2020.pdf") == 2020


def test_conflicting_titles_override_chunk_consensus(pipeline):
    assert pipeline._infer_fiscal_year(
        [chunk(2019)], [chunk(2019)], "2019年度报告__2020年度报告.pdf"
    ) is None


@pytest.mark.parametrize(("filename", "expected"), [
    ("公司2019年年度报告.pdf", [2019, 2019]),
    ("report_2020.pdf", [2018, None]),
])
def test_only_title_evidence_updates_chunks(pipeline, filename, expected):
    parent, child = chunk(2018), chunk(None)
    pipeline.chunker.display_name = filename
    pipeline.chunker._enrich_financial_metadata([parent], [child])
    assert [parent.metadata.fiscal_year, child.metadata.fiscal_year] == expected
    assert parent.metadata.company_name is None
    assert parent.metadata.report_type is None


def test_process_passes_title_year_to_all_chunks_and_detector(pipeline, tmp_path):
    path = tmp_path / "2021-03-23__公司__2020年年度报告.pdf"
    path.touch()
    elements = [DocumentElement(content=(
        "第一节 经营情况\n"
        "公司于2021年发布报告。报告期内，公司经营活动持续开展，"
        "营业收入和利润均有所增长，生产经营和项目支出情况详见本节。"
    ))]
    pipeline.parser.parse.return_value = elements
    detector = pipeline.standards_detector
    detector.detect = Mock(wraps=detector.detect)

    parents, children, _ = pipeline.process(str(path))

    assert any(c.chunk_type == ChunkType.SECTION for c in parents)
    assert any(c.chunk_type != ChunkType.SECTION for c in parents)
    assert children
    assert {c.metadata.fiscal_year for c in parents + children} == {2020}
    detector.detect.assert_called_once_with(elements, 2020)
    assert pipeline.last_standards_profile.lease == StandardFlag.OLD
