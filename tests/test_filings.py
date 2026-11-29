from copy import deepcopy

import pytest

from zenparse.data.financial_facts import extract_financial_report
from zenparse.data.models import DocumentElement, ElementType
from zenparse.filings import compare_disclosures, metric_as_of


def filing(doc, annual, day, current, prior, version=None, scope="合并", currency="人民币", adjusted=False):
    prior_header = f"{annual-1}年度" + ("调整后" if adjusted else "")
    e = DocumentElement(page_number=8, element_type=ElementType.TABLE,
                        metadata={"source_path": "tables/1", "artifact_id": "test",
                                  "financial_grid": {"context": f"{scope}利润表\n单位：元 币种：{currency}",
                                                     "rows": [["项目", f"{annual}年度", prior_header],
                                                              ["营业收入", current, prior]]}})
    return extract_financial_report([e], {"doc_id": doc, "fiscal_year": annual, "disclosure_date": day,
                                         "report_type": "年度报告", "company_code": "000012", "version": version})


def asof(reports, day="2022-03-01", **overrides):
    args = dict(company_code="000012", fiscal_year=2020, period=2020, metric_key="revenue",
                scope="consolidated", as_of=day)
    return metric_as_of(reports, **{**args, **overrides})


def compare(reports, **overrides):
    args = dict(company_code="000012", left_fiscal_year=2020, right_fiscal_year=2021, period=2020,
                metric_key="revenue", scope="consolidated", as_of="2022-03-01")
    return compare_disclosures(reports, **{**args, **overrides})


def test_cutoff_is_inclusive_and_future_restatement_cannot_leak():
    original = filing("a", 2020, "2021-03-01", "100", "50")
    revision = filing("b", 2020, "2021-05-12", "99", "49", version="修订后")
    reports = [revision, original]
    assert asof(reports, "2021-02-28")["status"] == "no_eligible_filing"
    first = asof(reports, "2021-03-01")
    assert first["metric"]["value"] == "100" and first["filing"]["version"] is None
    assert asof(reports, "2021-05-11") == asof([original], "2021-05-11")
    updated = asof(reports, "2021-05-12")
    assert updated["metric"]["value"] == "99" and updated["filing"]["version"] == "修订后"
    result = compare(reports, left_as_of="2021-03-01", right_fiscal_year=2020)
    assert result["delta"] == "-1" and result["left"]["metric"]["source_cells"]
    assert result["right"]["metric"]["source_cells"][0]["page"] == 8


def test_revised_missing_cell_does_not_borrow_the_previous_value():
    reports = [filing("a", 2020, "2021-03-01", "100", "50"),
               filing("b", 2020, "2021-04-01", "—", "50")]
    observed = asof(reports)
    assert observed["filing"]["doc_id"] == "b"
    assert observed["status"] == "missing" and observed["metric"]["value"] is None


def test_ambiguous_filing_date_type_and_same_day_ties_abstain():
    known = filing("a", 2020, "2021-03-01", "0", "50")
    assert asof([known, deepcopy(known)])["metric"]["value"] == "0"
    assert asof([known, filing("b", 2020, "2021-03-01", "12", "50")])["status"] == "ambiguous_filing"
    assert asof([known, filing("b", 2020, None, "12", "50")])["status"] == "unknown_disclosure_date"
    assert asof([known, filing("a", 2020, None, "0", "50")])["status"] == "ok"
    unknown_type = filing("b", 2020, "2021-04-01", "12", "50")
    unknown_type["report"]["report_type"] = None
    assert asof([known, unknown_type])["status"] == "unknown_report_type"
    other_parser = filing("a", 2020, "2021-03-01", "12", "50")
    assert asof([known, other_parser])["status"] == "ambiguous_parse"


def test_cross_year_comparative_and_explicit_basis():
    original = filing("a", 2020, "2021-03-01", "100.00", "50.00")
    later = filing("b", 2021, "2022-03-01", "200.00", "101.50", adjusted=True)
    report = compare([original, later], right_basis="after")
    assert report["status"] == "ok" and report["delta"] == "1.50" and report["delta_unit"] == "CNY"
    assert report["right"]["column_role"] == "comparative" and report["right"]["basis"] == "after"
    assert report["right"]["metric"]["source_cells"][0]["header"] == "2020年度调整后"
    assert report["change"] == "different" and report["rounding_tolerance"] == "0.01"
    assert compare([original, later])["status"] == "unavailable"
    assert compare([original, later], right_basis="after", as_of="2022-02-28")["delta"] is None


def test_conflicting_currency_unverified_scope_or_issuer_cannot_be_substituted():
    original = filing("a", 2020, "2021-03-01", "100.00", "50.00")
    usd = filing("b", 2021, "2022-03-01", "200.00", "101.50", currency="美元")
    assert compare([original, usd])["status"] == "incomparable"
    unknown = filing("b", 2020, "2021-03-01", "200.00", "101.50", scope="")
    assert asof([unknown])["status"] == "unknown_scope"
    assert asof([original], company_code="000011")["status"] == "no_eligible_filing"
    with pytest.raises(ValueError):
        asof([original], company_code="12")
    with pytest.raises(ValueError):
        asof([original], day="2022-02-30")
    with pytest.raises(ValueError):
        compare([original], left_as_of="2023-01-01")
