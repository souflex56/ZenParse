"""A split balance sheet followed by a separate parent-company statement on the same page."""
from copy import deepcopy
import json
from pathlib import Path
import tarfile

import pytest

from zenparse.data.financial_facts import extract_financial_report
from zenparse.data.mineru_backend import parse_mineru
from zenparse.data.models import ElementType


@pytest.fixture(scope="module")
def weixing_pages():
    bundle = Path(__file__).resolve().parents[1] / "bench/results/replay-inputs.tar.gz"
    digest = "ee6e08b632dc45b5090ab7da30d6fedb1b7f2b14fdfc6e489c094adfae87e981"
    with tarfile.open(bundle, "r:gz") as archive:
        with archive.extractfile(f"cache/{digest}.mineru-4.2.3.standard.json") as cache:
            elements = parse_mineru(json.load(cache)["middle_json"])
    return [e for e in elements if 81 <= e.page_number <= 83]


def page83_facts(elements):
    report = extract_financial_report(elements, {"doc_id": "002372_2024", "fiscal_year": 2024})
    return [f for f in report["facts"] if f["evidence"]["page"] == 83]


def test_three_page_chain_keeps_each_columns_source_and_scope(weixing_pages):
    facts = page83_facts(weixing_pages)
    grids = {e.metadata["source_path"]: e.metadata["financial_grid"] for e in weixing_pages
             if "financial_grid" in e.metadata}
    body = "/pages/82/blocks/3"
    heads = grids["/pages/80/blocks/8"]["rows"][0]
    assert grids["/pages/81/blocks/2"]["continuation"] and not grids[body]["continuation"]
    targets = [
        ("total_liabilities", 8, ("1,397,050,177.87", "1,542,390,610.91")),
        ("equity_parent", 21, ("5,092,913,572.50", "5,594,026,152.79")),
        ("total_equity", 23, ("5,234,612,382.82", "5,749,249,073.75")),
    ]
    for metric, row, amounts in targets:
        found = [f for f in facts if f["metric_key"] == metric and f["scope"] == "consolidated"]
        assert len(found) == 2
        for col, raw in enumerate(amounts, 1):
            f, = [item for item in found if item["evidence"]["col"] == col]
            e = f["evidence"]
            assert (f["status"], f["unit"], f["value"]) == ("ok", "CNY", raw.replace(",", ""))
            assert (f["basis"], f["period"]["start"], f["period"]["end"]) == (
                "reported", None, f"{2025 - col}-12-31")
            assert (e["table_id"], e["row"], e["col"]) == (body, row, col)
            assert e["source_path"] == grids[body]["cell_paths"][f"{row},{col}"]
            assert f["raw_subject"] == grids[body]["rows"][row][0]
            assert f["raw_value"] == grids[body]["rows"][row][col] == raw
            assert e["header"] == heads[col]
            assert (e["header_page"], e["unit_page"], e["title_page"]) == (81, 81, 81)
            assert e["continuation_method"] == "physical_and_semantic"
    lower = [f for f in facts if f["evidence"]["table_id"] == "/pages/82/blocks/6"]
    assert lower and all(f["scope"] == "parent" and f["evidence"]["header_page"] == 83 for f in lower)


@pytest.mark.parametrize("case", ["untagged", "changed", "moved", "overlap", "expense",
                                  "new_date", "unit", "parent", "section"])
def test_do_not_discard_possible_financial_boundary(weixing_pages, case):
    elements = deepcopy(weixing_pages)
    text = {"expense": "管理费用", "new_date": "截至2025年6月30日",
            "unit": "单位：美元", "parent": "母公司", "section": "财务报表附注"}
    for e in elements:
        if e.page_number in (82, 83) and e.content.startswith("伟星新材WEIXING"):
            if case in text:
                # Repetition and similar geometry alone cannot discard semantic captions.
                e.content = text[case]
            elif e.page_number == 83:
                if case == "untagged":
                    e.element_type = ElementType.TEXT
                elif case == "changed":
                    e.content = "新章节"
                elif case == "overlap":
                    e.bbox = (0.154, 0.058, 0.284, 0.084)
                else:
                    e.bbox = (0.430, 0.051, 0.560, 0.076)
    facts = page83_facts(elements)
    assert not any(f["evidence"]["table_id"] == "/pages/82/blocks/3" for f in facts)
    assert any(f["scope"] == "parent" for f in facts)
