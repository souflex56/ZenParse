from pathlib import Path

import pytest

from zenparse.data.financial_facts import extract_financial_report
from zenparse.data.financial_tables import html_grid
from zenparse.data.metrics_accessor import MetricsAccessor
from zenparse.data.models import DocumentElement, ElementType


def table(rows, page=1, context="合并利润表\n单位：万元", continuation=False):
    return DocumentElement(page_number=page, element_type=ElementType.TABLE,
                           metadata={"source_path": f"tables/{page}", "financial_grid": {
                               "rows": rows, "context": context, "continuation": continuation}})


def parsed(*elements):
    return extract_financial_report(elements, {"doc_id": "test", "fiscal_year": 2020})


def test_bound_cells_and_disclosed_percent():
    summary = table([["主要会计数据", "2020年", "上年同期增减（%）", "2019年"],
                     ["营业收入", "1,250", "25.00", "1,000"]], context="主要会计数据\n单位：万元")
    data = parsed(summary)
    assert [f["value"] for f in data["facts"]] == ["12500000", "25.00", "10000000"]
    assert data["facts"][1]["unit"] == "%"
    assert data["facts"][0]["evidence"]["granularity"] == "logical_cell"
    assert data["checks"][0]["status"] == "pass"
    assert len({f["evidence"]["evidence_id"] for f in data["facts"]}) == 3


def test_missing_zero_partial_and_parse_errors():
    detail = table([["项目", "本期发生额", "上期发生额"], ["营业收入", "0", "—"],
                    ["减：营业成本", "（1,200.50）", "OCR?"], ["研发费用", "", "0"]])
    a = MetricsAccessor(parsed(detail))
    assert a.get_metric("revenue")["value"] == "0"
    assert a.get_metric("revenue")["subjects_used"] == ["营业收入"]
    assert a.get_metric("revenue", year=2019)["status"] == "missing"
    assert a.get_metric("operating_cost")["value"] == "-12005000.00"
    assert a.get_metric("operating_cost", year=2019)["status"] == "parse_error"
    assert a.get_metric("rd_expenses")["value"] is None
    assert MetricsAccessor({"parents": []}).get_metric("revenue")["value"] is None
    balance = table([["项目", "2020年末"], ["租赁负债", "10"]], context="合并资产负债表\n单位：元")
    proxy = MetricsAccessor(parsed(balance)).get_metric("lease_liabilities_total")
    assert (proxy["value"], proxy["status"], proxy["kind"]) == (None, "partial", "proxy")


def test_year_scope_continuation_and_conflict():
    h = ["项目", "2020年度", "2019年度"]
    first = table([h, ["其中：营业收入", "12", "10"]])
    next_page = table([["研发费用", "2", "1"]], 2, context="", continuation=True)
    parent = table([h, ["一、营业收入", "8", "5"]], 3, context="母公司利润表\n单位：万元")
    unlinked = table([h, ["营业收入", "99", "80"]], 4, context="")
    report = parsed(first, next_page, parent, unlinked)
    accessor = MetricsAccessor(report)
    assert accessor.get_metric("revenue", period=2020)["yoy"]["value"] == "20.0"
    assert accessor.get_metric("revenue", scope="parent")["value"] == "80000"
    assert len(report["facts"]) == 6
    assert report["facts"][2]["evidence"]["header_page"] == 1
    assert report["facts"][2]["evidence"]["page"] == 2
    conflicting = parsed(first, table([h, ["营业收入", "13", "10"]], 2))
    assert MetricsAccessor(conflicting).get_metric("revenue")["status"] == "ambiguous"


def test_checked_equation_keeps_source_values():
    balance = table([["项目", "2020年12月31日"], ["资产总计", "11.00"], ["负债合计", "5.00"],
                     ["所有者权益合计", "5.00"]], context="合并资产负债表\n单位：元")
    data = parsed(balance)
    check, = data["checks"]
    assert check["status"] == "fail"
    assert check["residual"] == "1.00"
    assert data["facts"][0]["value"] == "11.00"


def test_period_and_unit_abstentions():
    t = table([["项目", "2020年度", "上期发生额"], ["营业收入", "12.5", "7,77"]], context="合并利润表")
    data = parsed(t)
    assert [f["status"] for f in data["facts"]] == ["unknown_unit", "parse_error"]
    q = extract_financial_report([table([["项目", "本期发生额"], ["营业收入", "2"]])],
                                 {"doc_id": "x", "fiscal_year": 2020, "report_type": "第三季度报告"})
    assert q["facts"][0]["status"] == "unknown_period"


def test_kangchen_observations_from_original_pdf(monkeypatch):
    import pdfplumber
    from zenparse.data.financial_tables import legacy_tables
    pdf = next((Path(__file__).resolve().parents[1] / "input/pdfs").glob("*康辰*2020年*.pdf"))
    original_open = pdfplumber.open
    # Inspect the actual physical source pages and retain their original numbers.
    monkeypatch.setattr(pdfplumber, "open", lambda path: original_open(path, pages=[6, 14, 74, 76]))
    result = parsed(*legacy_tables(pdf))
    a = MetricsAccessor(result)
    consolidated = a.get_metric("revenue")
    assert consolidated["value"] == "808643947.92"
    assert consolidated["prior"]["value"] == "1065924550.73"
    assert consolidated["source_cells"][0]["page"] == 74
    assert consolidated["prior"]["source_cells"][0]["page"] == 74
    assert a.get_metric("revenue", scope="parent")["value"] == "792437079.81"
    source = next(f for f in result["facts"] if f["fact_id"] == consolidated["evidence"][0])
    assert source["evidence"]["page"] == 74
    assert source["evidence"]["granularity"] == "cell"
    assert a.get_metric("revenue_yoy", scope="unknown", statement="summary")["value"] == "-24.14"
    assert any(c["status"] == "pass" for c in consolidated["checks"])
    assert consolidated["reported_yoy"]["value"] == "-24.14"
    assert consolidated["reported_yoy"]["scope"] == "unknown"
    assert consolidated["reported_yoy"]["evidence"]["page"] == 6
    narrative, = consolidated["corroborations"]
    assert narrative["evidence"]["page"] == 14
    assert narrative["status"] == "pass" and not narrative["scope_confirmed"]
    assert narrative["value"] == "809000000.00" and narrative["quantum"] == "1000000.00"
    assert narrative["reported_yoy"]["value"] == "-24.14"
    roe = a.get_metric("roe_weighted_yoy_pp", scope="unknown", statement="summary")
    assert (roe["value"], roe["unit"]) == ("-3.74", "pp")


def test_unresolved_scope_currency_and_absence():
    h = ["项目", "2020年"]
    unknown = parsed(table([h, ["营业收入", "12"]], context="利润表\n单位：元"))
    assert MetricsAccessor(unknown).get_metric("revenue")["status"] == "unknown_scope"
    assert MetricsAccessor(unknown).get_metric("total_assets")["status"] == "not_found"
    bad_currency = parsed(table([h, ["营业收入", "12"]], context="合并利润表\n单位：元\n币种：未知"))
    assert bad_currency["facts"][0]["status"] == "unknown_unit"
    dollars = parsed(table([h, ["营业收入", "12"]], context="合并利润表\n单位：万元\n币种：美元"))
    assert dollars["facts"][0]["unit"] == "USD"
    amount = parsed(table([h, ["营业收入", "12.5亿元"]], context="合并利润表"))
    assert amount["facts"][0]["value"] == "1250000000.0"
    assert amount["facts"][0]["multiplier"] == 100000000


def test_narrative_yoy_does_not_cross_to_another_metric():
    text = DocumentElement(content="2020年，公司实现营业收入8亿元；净利润2亿元，同比减少18%。")
    result = parsed(text)
    statement, = result["corroborations"]
    assert statement["status"] == "not_applicable"
    assert "reported_yoy" not in statement


def test_unflagged_continuation_and_transition_note():
    header = ["项目", "2020年12月31日", "2019年12月31日"]
    first = table([header, ["资产总计", "12", "10"]], context="合并资产负债表\n单位：元")
    first.bbox = (0.1, 0.3, 0.9, 0.91)
    first.metadata["bbox_space"] = "normalized_top_left"
    continuation = table([["负债合计", "5", "4"]], 2, context="")
    continuation.bbox = (0.101, 0.09, 0.9, 0.4)
    continuation.metadata["bbox_space"] = "normalized_top_left"
    note = table([["项目", "2019年12月31日", "2020年1月1日", "调整数"],
                  ["负债合计", "4", "5", "1"]], 3, context="合并资产负债表\n单位：元")
    data = parsed(first, continuation, note)
    a = MetricsAccessor(data)
    assert a.get_metric("total_liabilities", year=2019)["value"] == "4"
    carrying = next(f for f in data["facts"] if f["evidence"]["page"] == 2)
    assert carrying["evidence"]["header_page"] == 1
    assert carrying["evidence"]["continuation_method"] == "physical_and_semantic"
    assert all(f["basis"] == "standards_transition" for f in data["facts"] if f["evidence"]["page"] == 3)
    divider = DocumentElement(content="三、财务报表附注", page_number=2)
    assert not any(f["evidence"]["page"] == 2 for f in parsed(first, divider, continuation)["facts"])


def test_merged_number_has_no_unique_period():
    g = table([["项目", "2020年度", "2019年度"], ["营业收入", "20", "20"]])
    g.metadata["financial_grid"]["cell_paths"] = {"1,1": "tr[1]/td[1]", "1,2": "tr[1]/td[1]"}
    assert all(f["status"] == "ambiguous" and f["value"] is None for f in parsed(g)["facts"])


def test_opening_and_closing_within_the_same_year():
    for opening in ("2020年初", "2020年期初", "年初余额"):
        sheet = table([["项目", opening, "2020年末"], ["资产总计", "12", "18"], ["负债合计", "5", "7"],
                       ["所有者权益合计", "7", "11"]], context="合并资产负债表\n单位：元")
        data = parsed(sheet)
        a = MetricsAccessor(data)
        assert a.get_metric("total_assets", period=2020)["value"] == "18"
        assert a.get_metric("total_assets", period="2020-01-01")["value"] == "12"
        assert {(c["period"]["end"], c["status"]) for c in data["checks"]} == {
            ("2020-01-01", "pass"), ("2020-12-31", "pass")}


def test_observation_ids_include_artifact_and_interpretation():
    grid = table([["项目", "本期发生额"], ["营业收入", "20"]])
    grid.metadata["artifact_id"] = "first"
    f, = parsed(grid)["facts"]
    interpreted, = extract_financial_report([grid], {"doc_id": "test", "fiscal_year": 2019})["facts"]
    assert interpreted["evidence"]["evidence_id"] == f["evidence"]["evidence_id"]
    assert interpreted["fact_id"] != f["fact_id"]
    grid.metadata["artifact_id"] = "second"
    other, = parsed(grid)["facts"]
    assert other["evidence"]["evidence_id"] != f["evidence"]["evidence_id"]
    assert other["fact_id"] != f["fact_id"]


def test_cache_and_direct_mineru_read_share_artifact_ids(tmp_path):
    import gzip
    import json
    from zenparse import ZenPipeline
    from zenparse.data.mineru_backend import parse_mineru
    root = Path(__file__).resolve().parents[1]
    pdf = next((root / "input/pdfs").glob("*603590*.pdf"))
    with gzip.open(root / "tests/fixtures/kangchen_2020.mineru-4.2.3.standard.json.gz", "rt") as source:
        cache = json.load(source)
    digest = cache["pdf_sha256"]
    (tmp_path / f"{digest}.mineru-4.2.3.standard.json").write_text(json.dumps(cache, ensure_ascii=False))
    replay = ZenPipeline({}).process_report(pdf, cache_dir=tmp_path)
    direct = extract_financial_report(parse_mineru(cache["middle_json"]), replay["report"])
    assert direct["facts"] == replay["facts"]
    assert direct["corroborations"] == replay["corroborations"]
    assert {f["evidence"]["artifact_id"] for f in direct["facts"]} == {cache["middle_sha256"]}
    assert {c["evidence"]["artifact_id"] for c in direct["corroborations"]} == {cache["middle_sha256"]}


@pytest.mark.parametrize(("groups", "leaves", "columns"), [
    (("母公司", "合并"), ("上年", "本年", "本年", "上年"),
     (("parent", 2019), ("parent", 2020), ("consolidated", 2020), ("consolidated", 2019))),
    (("上年", "本年"), ("合并", "母公司", "母公司", "合并"),
     (("consolidated", 2019), ("parent", 2019), ("parent", 2020), ("consolidated", 2020))),
])
def test_stacked_headers_bind_each_column_and_carry_to_continuation(groups, leaves, columns):
    html = ('<table><tr><th rowspan="2">项目</th><th rowspan="2">附注</th>'
            + ''.join(f'<th colspan="2">{label}</th>' for label in groups)
            + '</tr><tr>' + ''.join(f'<th>{label}</th>' for label in leaves) + '</tr>'
            + '<tr><td>营业收入</td><td>五</td><td>11</td><td>12</td><td>13</td><td>14</td></tr></table>')
    rows, paths = html_grid(html, "tables/1")
    first = table(rows, context="合并及母公司利润表\n单位：元")
    first.metadata["financial_grid"]["cell_paths"] = paths
    second = table([["营业成本", "六", "21", "22", "23", "24"]], 2, context="", continuation=True)
    data = parsed(first, second)
    accessor = MetricsAccessor(data)
    assert len(data["facts"]) == 8
    for index, (scope, year) in enumerate(columns):
        revenue = accessor.get_metric("revenue", scope=scope, year=year)
        assert revenue["value"] == str(11 + index)
        source, = revenue["source_cells"]
        assert source["source_path"] == paths[f"2,{2 + index}"]
        assert (source["row"], source["col"], source["page"]) == (2, 2 + index, 1)
        cost = accessor.get_metric("operating_cost", scope=scope, year=year)
        assert cost["value"] == str(21 + index)
        source, = cost["source_cells"]
        assert (source["page"], source["header_page"]) == (2, 1)
    assert all(f["period"]["kind"] == "duration" for f in data["facts"])


def test_mixed_headers_abstain_per_cell_and_keep_raw_evidence():
    report = parsed(table([
        ["项目", "2020年末 合并", "2020年末", "2020年末 合并及母公司",
         "母公司 2019年末/2020年末", "母公司"],
        ["货币资金", "101", "202", "303", "404", "505"],
    ], context="合并及公司资产负债表\n单位：元"))
    assert [(f["raw_value"], f["status"], f["value"]) for f in report["facts"]] == [
        ("101", "ok", "101"), ("202", "unknown_scope", None),
        ("303", "unknown_scope", None), ("404", "unknown_period", None),
        ("505", "unknown_period", None),
    ]
    assert [f["evidence"]["col"] for f in report["facts"]] == [1, 2, 3, 4, 5]
    assert MetricsAccessor(report).get_metric("cash", scope="consolidated")["value"] == "101"
    assert MetricsAccessor(report).get_metric("cash", scope="parent")["value"] is None


@pytest.mark.parametrize(("title", "scope"), [("合并", "consolidated"), ("母公司", "parent")])
def test_single_scope_title_applies_to_plain_period_columns(title, scope):
    data = parsed(table([["项目", "附注", "上期发生额", "本期发生额"],
                         ["营业成本", "十", "123", "234"]], context=f"{title}利润表\n单位：元"))
    assert [(f["scope"], f["period"]["year"], f["value"]) for f in data["facts"]] == [
        (scope, 2019, "123"), (scope, 2020, "234")]


def test_column_disagrees_with_single_scope_title():
    data = parsed(table([["项目", "2020年末 合并", "2020年末 母公司"],
                         ["货币资金", "20", "12"]], context="合并资产负债表\n单位：元"))
    assert [(f["status"], f["value"]) for f in data["facts"]] == [
        ("ok", "20"), ("unknown_scope", None)]


def test_scoped_duration_requires_an_unambiguous_date_range():
    data = parsed(table([
        ["项目", "合并 2020-01-01 至 2020-12-31", "母公司 2020年1月1日或2020年12月31日",
         "合并 2020年1-12月"],
        ["营业收入", "10", "20", "30"],
    ], context="合并及公司利润表\n单位：元"))
    first, alternative, incomplete = data["facts"]
    assert (first["scope"], first["period"]["start"], first["period"]["end"], first["value"]) == (
        "consolidated", "2020-01-01", "2020-12-31", "10")
    assert all(f["status"] == "unknown_period" and f["value"] is None for f in (alternative, incomplete))


def test_opening_header_and_printed_date_must_agree():
    data = parsed(table([["项目", "母公司 2020年12月31日 期初", "合并 本年期初 2019年12月31日",
                          "母公司 2019年12月31日 年末余额"], ["货币资金", "11", "22", "33"]],
                        context="合并及公司资产负债表\n人民币元"))
    conflict, opening, prior_close = data["facts"]
    assert (conflict["status"], conflict["period"], conflict["value"]) == ("unknown_period", None, None)
    for fact, amount in ((opening, "22"), (prior_close, "33")):
        assert (fact["value"], fact["period"]["end"]) == (amount, "2019-12-31")


def test_mixed_summary_cannot_return_ambiguous_scope_as_a_disclosed_amount():
    data = parsed(table([["项目", "2020年 合并及母公司", "2020年 母公司"],
                         ["营业收入", "20", "12"]], context="主要会计数据\n单位：元"))
    assert [(f["scope"], f["status"], f["value"]) for f in data["facts"]] == [
        ("unknown", "unknown_scope", None), ("parent", "ok", "12")]


def test_spanning_date_and_restatement_tiers_keep_distinct_bases():
    rows, paths = html_grid("""
        <table><tr><th rowspan="3">项目</th><th>合并</th><th colspan="2">母公司</th></tr>
        <tr><th rowspan="2">2020年12月31日</th><th colspan="2">2019年12月31日</th></tr>
        <tr><th>调整前</th><th>调整后</th></tr>
        <tr><td>货币资金</td><td>30</td><td>10</td><td>12</td></tr></table>""", "t")
    sheet = table(rows, context="合并及公司资产负债表\n单位：元")
    sheet.metadata["financial_grid"]["cell_paths"] = paths
    assert [(f["scope"], f["period"]["end"], f["basis"], f["value"]) for f in parsed(sheet)["facts"]] == [
        ("consolidated", "2020-12-31", "reported", "30"),
        ("parent", "2019-12-31", "before", "10"),
        ("parent", "2019-12-31", "after", "12"),
    ]


def test_neutral_title_uses_printed_column_scope_and_checks_relative_year():
    data = parsed(table([["项目", "母公司 本期发生额", "合并 本期/上期发生额", "母公司 2019年度 本期"],
                         ["营业成本", "12", "30", "10"]], context="利润表\n单位：元"))
    assert [(f["scope"], f["status"], f["value"]) for f in data["facts"]] == [
        ("parent", "ok", "12"), ("consolidated", "unknown_period", None),
        ("parent", "unknown_period", None)]


def test_continuation_with_new_header_does_not_reuse_previous_column_scopes():
    first = table([["项目", "2020年末 合并", "2020年末 母公司"], ["货币资金", "20", "12"]],
                  context="合并及公司资产负债表\n单位：元")
    second = table([["项目", "2019年末", "2020年末"], ["存货", "300", "400"]],
                   page=2, context="", continuation=True)
    stock = [f for f in parsed(first, second)["facts"] if f["metric_key"] == "inventories"]
    assert [(f["status"], f["value"], f["evidence"]["header_page"]) for f in stock] == [
        ("unknown_scope", None, 2), ("unknown_scope", None, 2)]
