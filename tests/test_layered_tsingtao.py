"""Page 87 of Tsingtao 2024. In 2023 both scopes print the same R&D expense."""
import json
from pathlib import Path
import tarfile

from bench.layered.score import assess_document
from bench.readers import element_grids
from zenparse.data.financial_facts import extract_financial_report
from zenparse.data.mineru_backend import parse_mineru


def test_real_equal_amount_in_parent_and_consolidated_columns():
    # The 2023 slot remains unresolved in the frozen supplemental panel. This
    # independent regression uses the PDF row, figures and headers on page 87.
    digest = "30587da5c430903d58bf32d0d554f587987f227f960c45bc0b16daf6a2f2f83d"
    bundle = Path(__file__).resolve().parents[1] / "bench/results/replay-inputs.tar.gz"
    with tarfile.open(bundle, "r:gz") as archive:
        with archive.extractfile(f"cache/{digest}.mineru-4.2.3.standard.json") as source:
            cached = json.load(source)
    assert cached["pdf_sha256"] == digest
    elements = parse_mineru(cached["middle_json"])
    table = "/pages/86/blocks/4"
    grid, = (g for g in element_grids(elements) if (g["page"], g["table_id"]) == (87, table))
    assert grid["rows"][0][2:] == ["2024年度合并", "2023年度合并", "2024年度母公司", "2023年度母公司"]
    assert grid["rows"][6] == ["研发费用", "(五)43", "102,766,675", "100,637,006", "95,700,810", "100,637,006"]

    doc = "600600_2024"
    ref = {
        "doc_id": doc, "pdf_sha256": digest, "statement": "income_statement",
        "metric_key": "rd_expenses", "scope": "consolidated", "basis": "reported",
        "period_start": "2023-01-01", "period_end": "2023-12-31", "expected": "present",
        "label": "研发费用", "unit": "CNY", "value": "100637006", "raw_value": "100,637,006",
        "evidence": {"page": 87, "header_page": 87, "header_cell": "2023 年度 合并"},
    }
    anchor = {
        "slot": ["income_statement", "consolidated", "rd_expenses", "2023-01-01", "2023-12-31", "reported"],
        "cell": [87, table, 6, 3], "header_cell": [87, table, 0, 3],
        "raw_subject": "研发费用", "raw_value": "100,637,006", "header": "2023年度合并",
    }
    report = extract_financial_report(elements, {"doc_id": doc, "fiscal_year": 2024})
    facts = {f["scope"]: f for f in report["facts"]
             if f["metric_key"] == "rd_expenses" and f["period"]["end"] == "2023-12-31"}
    correct = facts["consolidated"]
    parent = facts["parent"]
    assert correct["value"] == parent["value"] == ref["value"]
    assert correct["evidence"]["col"] == 3 and parent["evidence"]["col"] == 5
    wrong_citation = {**correct, "evidence": parent["evidence"]}
    good = assess_document([ref], [correct], [grid], [anchor])
    bad = assess_document([ref], [wrong_citation], [grid], [anchor])
    assert good["fact"]["tp"] == bad["fact"]["tp"] == 1
    assert good["grounded"]["tp"] == 1
    assert (bad["grounded"]["tp"], bad["grounded"]["fp"], bad["grounded"]["fn"]) == (0, 1, 1)
    assert bad["rows"][0]["citation_errors"] == [{"index": 0, "reason": "wrong_cell"}]
