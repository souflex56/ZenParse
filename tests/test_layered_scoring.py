from copy import deepcopy

import pytest

from bench.layered.score import assess_document


@pytest.fixture
def example():
    # Four equal numbers make page, table, row and column checks independently necessary.
    slot = ["balance_sheet", "consolidated", "total_equity", None, "2024-12-31", "reported"]
    ref = {
        "doc_id": "issuer-a-2024", "pdf_sha256": "a" * 64,
        "statement": slot[0], "scope": slot[1], "metric_key": slot[2],
        "period_start": slot[3], "period_end": slot[4], "basis": slot[5],
        "label": "所有者权益合计", "expected": "present", "unit": "CNY",
        "value": "1250", "raw_value": "1,250.00",
        "evidence": {"page": 3, "header": "项目 2024年12月31日", "header_cell": "2024年12月31日"},
    }
    grid = {
        "table_id": "balance", "page": 3,
        "rows": [
            ["项目", "2024年12月31日合并", "2024年12月31日母公司"],
            ["股东权益合计", "1,250.00", "1,250.00"],
            ["归属于母公司股东权益合计", "1,250.00", "1,250.00"],
        ],
    }
    anchor = {
        "slot": slot, "cell": [3, "balance", 1, 1], "header_cell": [3, "balance", 0, 1],
        "raw_subject": grid["rows"][1][0], "raw_value": grid["rows"][1][1], "header": grid["rows"][0][1],
    }
    fact = {
        "doc_id": ref["pdf_sha256"], "statement": slot[0], "scope": slot[1], "metric_key": slot[2],
        "period": {"start": None, "end": slot[4]}, "basis": slot[5], "value": "1250.000", "unit": "CNY",
        "status": "ok", "raw_subject": anchor["raw_subject"], "raw_value": anchor["raw_value"],
        "evidence": {"page": 3, "header_page": 3, "table_id": "balance", "row": 1, "col": 1,
                     "header": anchor["header"]},
    }
    return ref, fact, grid, anchor


def counts(result, layer):
    return tuple(result[layer][k] for k in ("tp", "fp", "fn", "tn"))


def test_reviewed_equivalent_wording_with_verbatim_source(example):
    ref, fact, grid, anchor = example
    fact["raw_subject"] = "股东 权益合计"
    fact["evidence"]["header"] = "2024 年12月31日 合并"
    result = assess_document([ref], [fact], [grid], [anchor])
    assert counts(result, "fact") == counts(result, "grounded") == (1, 0, 0, 0)
    assert result["fact"]["f1"] == result["grounded"]["f1"] == 1
    assert list(result["rows"][0]["slot"]) == anchor["slot"]


@pytest.mark.parametrize("field, wrong", [
    ("page", 4), ("header_page", 999), ("col", -1), ("col", 2), ("row", 2), ("table_id", "other"),
    ("header", "2024年12月31日母公司"), ("header", "2023年12月31日合并"),
    ("header", "2024年12月31日"), ("raw_subject", "所有者权益合计"), ("raw_value", "1250.00"),
])
def test_equal_amount_at_wrong_address_or_fabricated_quote(example, field, wrong):
    ref, fact, grid, anchor = example
    other_table = {**deepcopy(grid), "table_id": "other"}
    other_page = {**deepcopy(grid), "page": 4}
    if field in ("raw_subject", "raw_value"):
        fact[field] = wrong
    else:
        fact["evidence"][field] = wrong
    result = assess_document([ref], [fact], [grid, other_table, other_page], [anchor])
    assert counts(result, "fact") == (1, 0, 0, 0)
    assert counts(result, "grounded") == (0, 1, 1, 0)


@pytest.mark.parametrize("field,bad", [("value", "1251"), ("value", "unknown"), ("unit", "USD")])
def test_answered_wrong_and_conflicting_claims(example, field, bad):
    ref, fact, grid, anchor = example
    wrong = {**fact, field: bad}
    for claims in ([wrong], [fact, wrong], [wrong, fact]):
        result = assess_document([ref], claims, [grid], [anchor])
        assert counts(result, "fact") == counts(result, "grounded") == (0, 1, 1, 0)


def test_all_citations_must_be_supported_and_duplicates_do_not_pad_tp(example):
    ref, fact, grid, anchor = example
    bad = {**fact, "raw_value": "1250"}
    for claims in ([fact, bad], [bad, fact]):
        result = assess_document([ref], claims, [grid], [anchor])
        assert counts(result, "fact") == (1, 0, 0, 0)
        assert counts(result, "grounded") == (0, 1, 1, 0)
    other_grid = {**grid, "table_id": "another_reviewed_table"}
    other_anchor = {**deepcopy(anchor), "cell": [3, other_grid["table_id"], 1, 1],
                    "header_cell": [3, other_grid["table_id"], 0, 1]}
    other_fact = {**fact, "evidence": {**fact["evidence"], "table_id": other_grid["table_id"]}}
    result = assess_document([ref], [fact, other_fact], [grid, other_grid], [anchor, other_anchor])
    assert counts(result, "fact") == counts(result, "grounded") == (1, 0, 0, 0)


@pytest.mark.parametrize("field,wrong", [
    ("scope", "parent"), ("period_end", "2023-12-31"), ("period_start", "2024-01-01"),
    ("metric_key", "equity_parent"), ("statement", "income_statement"), ("basis", "restated"),
])
def test_attributed_wrong_slot_is_fn_and_known_negative_is_fp(example, field, wrong):
    ref, fact, grid, anchor = example
    negative = {**ref, field: wrong, "expected": "absent", "value": None}
    if field in ("period_start", "period_end"):
        fact["period"][field.removeprefix("period_")] = wrong
    else:
        fact[field] = wrong
    result = assess_document([ref, negative], [fact], [grid], [anchor])
    assert counts(result, "fact") == counts(result, "grounded") == (0, 1, 1, 0)


def test_cross_page_header_is_bound_to_reviewed_table_and_column(example):
    ref, fact, grid, anchor = example
    data_grid = deepcopy(grid)
    data_grid["rows"][0] = ["", "", ""]
    header_grid = {"page": 2, "table_id": "prior", "rows": [grid["rows"][0]]}
    decoy = {**deepcopy(header_grid), "table_id": "other"}
    anchor["header_cell"] = [2, "prior", 0, 1]
    fact["evidence"]["header_page"] = 2
    ref["evidence"]["header_page"] = 2
    assert counts(assess_document([ref], [fact], [header_grid, data_grid], [anchor]), "grounded")[0] == 1
    fact["evidence"]["header_page"] = 1
    assert counts(assess_document([ref], [fact], [header_grid, data_grid], [anchor]), "grounded") == (0, 1, 1, 0)
    fact["evidence"]["header_page"] = 2
    # No other table at the same page/column may rescue the missing reviewed header.
    try:
        result = assess_document([ref], [fact], [data_grid, decoy], [anchor])
    except ValueError:
        return  # Rejecting an incompatible reviewed source bundle also fails closed.
    assert counts(result, "grounded") == (0, 1, 1, 0)


def test_absence_abstention_unresolved_and_missing_anchors(example):
    ref, fact, grid, anchor = example
    negative = {**ref, "metric_key": "cash", "expected": "absent", "value": None}
    unresolved = {**ref, "metric_key": "inventory", "expected": None}
    result = assess_document([ref, negative, unresolved], [], [grid], [anchor])
    assert counts(result, "fact") == counts(result, "grounded") == (0, 0, 1, 1)
    result = assess_document([ref], [fact], [grid], [])
    assert counts(result, "fact") == (1, 0, 0, 0)
    assert counts(result, "grounded") == (0, 0, 0, 0)
    assert result["grounded"]["f1"] is None
    assert "evidence_unreviewed" in result["rows"][0].values()


def test_reject_mixed_documents_and_accept_partitioned_baseline(example):
    ref, fact, grid, anchor = example
    other = {**ref, "doc_id": "another-report", "pdf_sha256": "b" * 64}
    with pytest.raises(ValueError):
        assess_document([ref, other], [fact], [grid], [anchor])
    with pytest.raises(ValueError):
        assess_document([ref], [{**fact, "doc_id": other["pdf_sha256"]}], [grid], [anchor])
    del fact["doc_id"]
    assert counts(assess_document([ref], [fact], [grid], [anchor]), "grounded")[0] == 1


def test_malformed_reference_amount_cannot_equal_malformed_prediction(example):
    ref, fact, grid, anchor = example
    ref["value"] = "not transcribed"
    fact["value"] = "unavailable"
    with pytest.raises(ValueError):
        assess_document([ref], [fact], [grid], [anchor])


def test_seen_tsingtao_cash_regression_keeps_frozen_verdict():
    # Seen development fixture. The address here must never become holdout gold.
    import json
    import tarfile
    from bench.common import ROOT
    from bench.readers import element_grids, read_grids
    from bench.scoring import assess
    from zenparse.data.financial_facts import extract_financial_report
    from zenparse.data.mineru_backend import parse_mineru

    refs = (json.loads(line) for line in (ROOT / "bench/supplemental/blind_panel.jsonl").read_text().splitlines())
    ref = next(r for r in refs if r["doc_id"] == "600600_2024" and r["metric_key"] == "cash"
               and r["period_end"] == "2024-12-31")
    with tarfile.open(ROOT / "bench/results/replay-inputs.tar.gz") as archive:
        with archive.extractfile("cache/" + ref["pdf_sha256"] + ".mineru-4.2.3.standard.json") as f:
            elements = parse_mineru(json.load(f)["middle_json"])
    report = extract_financial_report(elements, {"doc_id": ref["doc_id"], "fiscal_year": 2024})
    facts = [f for f in report["facts"] if f["status"] == "ok" and f["metric_key"] == "cash"
             and f["scope"] == "consolidated" and f["period"]["end"] == "2024-12-31"]
    assert len(facts) == 1
    grid = next(g for g in element_grids(elements) if g["table_id"] == "/pages/84/blocks/4")
    _, cells = read_grids([grid])
    frozen_counts, _ = assess([ref], facts, cells)
    assert (frozen_counts["tp"], frozen_counts["fp"], frozen_counts["fn"]) == (0, 1, 1)
    anchor = {"slot": ["balance_sheet", "consolidated", "cash", None, "2024-12-31", "reported"],
              "cell": [85, "/pages/84/blocks/4", 2, 2], "header_cell": [85, "/pages/84/blocks/4", 0, 2],
              "raw_subject": "货币资金", "raw_value": "17,978,772,896", "header": "2024年12月31日合并"}
    result = assess_document([ref], facts, [grid], [anchor])
    assert counts(result, "fact") == counts(result, "grounded") == (1, 0, 0, 0)


def test_off_panel_misfiling_binding_does_not_change_factual_f1(example):
    ref, fact, grid, anchor = example
    outside = {**deepcopy(fact), "scope": "parent"}
    verified = assess_document([ref], [fact, outside], [grid], [anchor])
    without_review = assess_document([ref], [fact, outside], [grid], [])
    outside["evidence"]["table_id"] = "unknown"
    without_address = assess_document([ref], [fact, outside], [grid], [anchor])
    for result in (verified, without_review, without_address):
        assert counts(result, "fact") == (1, 0, 0, 0)
        assert result["fact"]["f1"] == 1
    assert counts(verified, "grounded") == (1, 1, 0, 0)
    assert counts(without_address, "grounded") == (1, 0, 0, 0)


def test_claim_without_value_cannot_crash_or_become_a_tp(example):
    ref, fact, grid, anchor = example
    del fact["value"]
    result = assess_document([ref], [fact], [grid], [anchor])
    assert counts(result, "fact") == counts(result, "grounded") == (0, 1, 1, 0)


def test_reviewed_missing_grid_is_counted_and_distinct_from_unreviewed(example):
    ref, fact, grid, anchor = example
    unavailable = {"slot": anchor["slot"], "state": "unrecoverable"}
    result = assess_document([ref], [fact], [grid], [unavailable])
    assert counts(result, "fact") == (1, 0, 0, 0)
    assert counts(result, "grounded") == (0, 1, 1, 0)
    assert result["citation"]["reviewed_positives"] == result["citation"]["answered_reviewed"] == 1


def test_literal_evidence_can_be_faithful_on_wrong_converted_amount(example):
    ref, fact, grid, anchor = example
    fact["value"] = "12500"
    result = assess_document([ref], [fact], [grid], [anchor])
    assert counts(result, "fact") == counts(result, "grounded") == (0, 1, 1, 0)
    assert result["citation"]["fidelity_on_answered"] == 1
    assert result["citation"]["fidelity_on_correct"] is None


def test_both_header_tiers_must_be_quoted_in_order(example):
    ref, fact, grid, anchor = example
    grid["rows"][0][1] = "2024年12月31日"
    grid["rows"].insert(1, ["", "合并", "母公司"])
    anchor["cell"][2] = fact["evidence"]["row"] = 2
    anchor["header_cells"] = [anchor.pop("header_cell"), [3, "balance", 1, 1]]
    assert assess_document([ref], [fact], [grid], [anchor])["grounded"]["tp"] == 1
    fact["evidence"]["header"] = "合并2024年12月31日"
    assert assess_document([ref], [fact], [grid], [anchor])["grounded"]["fp"] == 1


def test_signed_raw_values_and_printed_zero(example):
    ref, fact, grid, anchor = example
    for token, canonical in [("(1,250.00)", "-1250"), ("0", "0")]:
        grid["rows"][1][1] = ref["raw_value"] = fact["raw_value"] = anchor["raw_value"] = token
        ref["value"] = fact["value"] = canonical
        assert assess_document([ref], [fact], [grid], [anchor])["grounded"]["tp"] == 1
        assert assess_document([ref], [], [grid], [anchor])["fact"]["fn"] == 1
