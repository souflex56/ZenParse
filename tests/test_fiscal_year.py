from unittest.mock import Mock, patch

import pytest

import zenparse.data
from zenparse.data.models import ChunkType, DocumentElement, ElementType, StandardFlag
from zenparse.pipeline import ZenPipeline


CATALOG_NAME = "2021-03-23__示例股份有限公司__603590__示例__2020年__年度报告.pdf"


@pytest.fixture(autouse=True)
def parser(monkeypatch):
    # Exercise the real context identifier, chunker and standards detector.
    parser = Mock()
    parser.parse.return_value = [
        DocumentElement(element_type=ElementType.TITLE, content="2021 年年度报告"),
        DocumentElement(content=(
            "第一节 经营情况\n"
            "公司于2021年发布报告。本公司将于2021年1月1日起执行新租赁准则。"
            "报告期内，公司营业收入和利润均有所增长，生产经营和项目支出情况详见本节。"
        ), page_number=2, fiscal_period="2021年"),
    ]
    # Supply the constructor at its lazy import site without loading OCR dependencies.
    monkeypatch.setitem(zenparse.data.__dict__, "ChineseFinancialPDFParser", Mock(return_value=parser))
    return parser


def run_legacy(pipeline, path, **kwargs):
    path.touch()
    detector = pipeline.standards_detector
    with patch.object(detector, "detect", wraps=detector.detect) as detect:
        parents, children, groups = pipeline.process(str(path), **kwargs)
    detect.assert_called_once()
    year = detect.call_args.args[1]
    assert parents and children
    assert {c.metadata.fiscal_year for c in parents + children} == {year}
    return year, parents, children, groups


@pytest.mark.parametrize(("filename", "expected"), [
    (CATALOG_NAME, 2020),
    ("示例股份有限公司__603590__示例__1998年__半年度报告.pdf", 1998),
    ("2021-04-15__示例股份有限公司__603590__示例__2021年__第一季度报告.pdf", 2021),
    ("report_2020.pdf", None),
    ("2021-03-23.pdf", None),
    ("2020年年度报告.pdf", None),
    ("2021-03-23__公司__2020年__年度报告.pdf", None),
    ("示例股份有限公司__12345__示例__2020年__年度报告.pdf", None),
    ("示例股份有限公司__603590__示例__2019年__2020年__年度报告.pdf", None),
])
def test_only_catalog_names_in_registered_source_supply_year(tmp_path, filename, expected):
    pipeline = ZenPipeline({"trusted_report_dirs": [str(tmp_path)]})
    year, _, _, _ = run_legacy(pipeline, tmp_path / filename)
    assert year == expected


def test_source_directory_and_filename_are_both_required(tmp_path):
    registered = tmp_path / "reports"
    unregistered = tmp_path / "reports-other"
    registered.mkdir()
    unregistered.mkdir()
    pipeline = ZenPipeline({"trusted_report_dirs": [str(registered)]})

    assert run_legacy(pipeline, registered / CATALOG_NAME)[0] == 2020
    assert run_legacy(pipeline, unregistered / CATALOG_NAME)[0] is None
    assert run_legacy(pipeline, unregistered / CATALOG_NAME, fiscal_year=2018)[0] == 2018
    assert run_legacy(ZenPipeline({}), registered / CATALOG_NAME)[0] is None


def test_yaml_source_directory_is_relative_to_config(tmp_path, monkeypatch):
    settings = tmp_path / "settings"
    reports = settings / "reports"
    reports.mkdir(parents=True)
    config = settings / "pipeline.yaml"
    config.write_text("trusted_report_dirs: [reports]\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    assert run_legacy(ZenPipeline(str(config)), reports / CATALOG_NAME)[0] == 2020


@pytest.mark.parametrize("explicit_year", [1900, 2021, 2099])
def test_verified_year_overrides_filename_and_stays_local_to_document(tmp_path, explicit_year):
    pipeline = ZenPipeline({"trusted_report_dirs": [str(tmp_path)]})
    year, parents, _, _ = run_legacy(pipeline, tmp_path / CATALOG_NAME, fiscal_year=explicit_year)
    assert year == explicit_year
    assert any(c.chunk_type == ChunkType.SECTION for c in parents)

    year, _, _, _ = run_legacy(pipeline, tmp_path / "report_2020.pdf")
    assert year is None
    assert pipeline.last_standards_profile.lease == StandardFlag.UNKNOWN


@pytest.mark.parametrize("invalid", [True, "2020", 2018.8, 1899, 2100])
def test_invalid_verified_year_is_rejected(tmp_path, invalid):
    path = tmp_path / CATALOG_NAME
    path.touch()
    pipeline = ZenPipeline({"trusted_report_dirs": [str(tmp_path)]})
    with pytest.raises(ValueError):
        pipeline.process(str(path), fiscal_year=invalid)


@pytest.mark.parametrize(("filename", "expected_year", "lease"), [
    (CATALOG_NAME, 2020, StandardFlag.OLD),
    ("report_2020.pdf", None, StandardFlag.UNKNOWN),
])
def test_table_period_does_not_supply_document_year(tmp_path, parser, filename, expected_year, lease):
    parser.parse.return_value.insert(1, DocumentElement(
        element_type=ElementType.TABLE, page_number=2,
        content="项目 | 2021年度\n货币资金 | 280.00\n应付账款 | 110.00",
    ))
    pipeline = ZenPipeline({"trusted_report_dirs": [str(tmp_path)], "chunking": {"min_chunk_size": 1}})
    year, parents, _, groups = run_legacy(pipeline, tmp_path / filename)
    assert year == expected_year
    assert pipeline.last_standards_profile.lease == lease
    assert len(groups) == 1 and groups[0].time_periods == ["2021"]
    assert any(c.is_table and c.table_metadata.time_periods == ["2021"] for c in parents)


def test_standalone_chunker_uses_only_supplied_year(parser):
    chunker = ZenPipeline({}).chunker
    for year in (2020, None):
        parents, children = chunker.create_chunks(
            parser.parse.return_value, [], display_name=CATALOG_NAME, fiscal_year=year
        )
        assert parents and children
        assert {c.metadata.fiscal_year for c in parents + children} == {year}


@pytest.mark.parametrize(("filename", "legacy_year", "report_year", "conflicts"), [
    (CATALOG_NAME, 2020, None, [2020, 2021]),
    ("report.pdf", None, 2021, []),
])
def test_financial_report_tracks_cover_evidence_independently_of_legacy_year(
    tmp_path, parser, monkeypatch, filename, legacy_year, report_year, conflicts
):
    path = tmp_path / filename
    pipeline = ZenPipeline({"trusted_report_dirs": [str(tmp_path)]})
    assert run_legacy(pipeline, path)[0] == legacy_year

    monkeypatch.setattr("zenparse.data.mineru_backend.mineru_tables",
                        Mock(return_value=parser.parse.return_value))
    detector = pipeline.standards_detector
    with patch.object(detector, "detect", wraps=detector.detect) as detect:
        data = pipeline.process_report(path)
    detect.assert_called_once()
    assert detect.call_args.args[1] == data["report"]["fiscal_year"] == report_year
    assert data["report"]["year_conflict"] == conflicts
    assert data["parents"] and data["children"]
    assert {c["metadata"]["fiscal_year"] for c in data["parents"] + data["children"]} == {report_year}
