"""Regression against the archived MinerU output of Tsingtao Brewery's 2024 filing."""
import json
from pathlib import Path
import tarfile

import pytest

from zenparse.data.financial_facts import extract_financial_report
from zenparse.data.metrics_accessor import MetricsAccessor
from zenparse.data.mineru_backend import parse_mineru


@pytest.fixture(scope="module")
def tsingtao_report():
    bundle = Path(__file__).resolve().parents[1] / "bench/results/replay-inputs.tar.gz"
    digest = "30587da5c430903d58bf32d0d554f587987f227f960c45bc0b16daf6a2f2f83d"
    with tarfile.open(bundle, "r:gz") as archive:
        with archive.extractfile(f"cache/{digest}.mineru-4.2.3.standard.json") as source:
            elements = parse_mineru(json.load(source)["middle_json"])
    return extract_financial_report(elements, {"doc_id": "600600_2024", "fiscal_year": 2024})


@pytest.mark.parametrize("metric,statement,page,row,amounts", [
    ("cash", "balance_sheet", 85, 2,
     ("17,978,772,896", "19,282,104,642", "4,441,690,675", "8,876,231,346")),
    ("total_liabilities", "balance_sheet", 86, 20,
     ("21,560,843,821", "21,001,264,174", "14,604,714,654", "13,149,359,554")),
    ("revenue", "income_statement", 87, 1,
     ("32,137,830,111", "33,936,522,741", "24,560,177,793", "25,403,774,410")),
    ("operating_cash_flow", "cash_flow", 88, 11,
     ("5,154,661,132", "2,777,567,140", "2,217,174,624", "407,555,990")),
])
def test_tsingtao_four_source_columns(tsingtao_report, metric, statement, page, row, amounts):
    accessor = MetricsAccessor(tsingtao_report)
    facts = {f["fact_id"]: f for f in tsingtao_report["facts"]}
    columns = [("consolidated", 2024), ("consolidated", 2023), ("parent", 2024), ("parent", 2023)]
    for col, ((scope, year), raw) in enumerate(zip(columns, amounts), start=2):
        result = accessor.get_metric(metric, scope=scope, period=year, statement=statement)
        assert result["status"] == "ok"
        assert (result["value"], result["unit"]) == (raw.replace(",", ""), "CNY")
        source, = result["source_cells"]
        assert (source["page"], source["row"], source["col"], source["raw_value"]) == (page, row, col, raw)
        assert source["source_path"] == f"/pages/{page - 1}/blocks/4/content/0/content/tr[{row}]/cell[{col}]"
        instant = statement == "balance_sheet"
        period_label = f"{year}年12月31日" if instant else f"{year}年度"
        scope_label = "合并" if scope == "consolidated" else "母公司"
        assert source["header"] == period_label + scope_label
        assert (source["header_page"], source["unit_text"]) == (page, "人民币元")
        assert facts[source["fact_id"]]["period"] == {
            "kind": "instant" if instant else "duration", "year": year,
            "start": None if instant else f"{year}-01-01", "end": f"{year}-12-31",
        }
