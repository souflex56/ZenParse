import pytest

from bench.common import ROOT, documents
from bench.protocol import read_refs
from bench.readers import read_grids
from bench.scoring import assess, paired_bootstrap, rates


def case():
    grid = {"table_id": "p168/table", "page": 168, "context": "合并利润表\n单位：元",
            "rows": [["项目", "2019年度", "2018年度"],
                     ["营业总收入", "10.00", "10.00"],
                     ["其中：营业收入", "10.00", "10.00"]]}
    facts, cells = read_grids([grid])
    ref = {"statement": "income_statement", "scope": "consolidated", "metric_key": "revenue",
           "period_start": "2019-01-01", "period_end": "2019-12-31", "label": "营业收入", "unit": "CNY",
           "expected": "present", "value": "10", "raw_value": "10.00",
           "evidence": {"page": 168, "header": "项目 2019年度 2018年度", "bbox": [35, 35, 45, 45]}}
    return ref, facts[0], cells


@pytest.mark.parametrize("location", [("page", 167), ("row", 1), ("col", 2), ("table_id", "unrelated"),
                                      ("header", "2018年度"), ("header", "2019年9月30日")])
def test_equal_amount_cannot_mask_a_wrong_source_pointer(location):
    ref, fact, cells = case()
    fact["evidence"][location[0]] = location[1]
    counts, _ = assess([ref], [fact], cells)
    assert counts["tp"] == 0 and counts["fp"] == counts["fn"] == 1
    assert counts["numerical_exact"] == 1


def test_wrong_scope_or_period_is_an_error_on_both_sides():
    ref, fact, cells = case()
    for wrong in ({"scope": "parent"}, {"period": {"start": "2019-01-01", "end": "2019-09-30"}}):
        counts, _ = assess([ref], [{**fact, **wrong}], cells)
        assert (counts["tp"], counts["fp"], counts["fn"], counts["misfiled_claims"]) == (0, 1, 1, 1)


def test_table_rectangle_never_earns_physical_cell_credit():
    ref, fact, cells = case()
    fact["evidence"].update(bbox=[.1, .1, .9, .9], bbox_space="normalized_top_left", granularity="table")
    counts, _ = assess([ref], [fact], cells, {168: (100, 100)})
    assert counts["tp"] == 1 and counts["physical_cell_returned"] == 0
    fact["evidence"].update(granularity="cell", bbox=[.3, .3, .5, .5])
    counts, _ = assess([ref], [fact], cells, {168: (100, 100)})
    assert counts["physical_cell_contains_token"] == 1


def test_negative_conflict_abstention_and_unresolved_are_separate():
    ref, fact, cells = case()
    negative = {**ref, "expected": "absent", "value": None}
    missing = {**ref, "expected": None}
    counts, _ = assess([negative], [], cells)
    assert counts["negative_overclaims"] == counts["tp"] == counts["fn"] == 0
    counts, _ = assess([negative], [fact], cells)
    assert counts["negative_overclaims"] == counts["fp"] == 1
    counts, _ = assess([ref], [fact, {**fact, "value": "20"}], cells)
    assert counts["conflicts"] == counts["fn"] == counts["fp"] == 1
    counts, _ = assess([ref, missing], [], cells)
    assert counts["fn"] == 1 and counts["unresolved_reference"] == 1 and rates(counts)["precision"] is None


def test_candidate_panel_cannot_be_formal_gold():
    panel = ROOT / "bench/manifests"
    manifest = documents(panel / "dev.json")
    labels = panel / "dev_candidates.jsonl"
    assert len(read_refs(labels, manifest, diagnostic=True)) == 200
    with pytest.raises(ValueError, match="human reviews"):
        read_refs(labels, manifest)


def test_paired_bootstrap_uses_issuer_clusters():
    c = {"a": {"mineru": {"fn": 20,"scorable_slots":20}, "zen": {"tp": 20,"scorable_slots":20}},
         "b": {"mineru": {"fn": 1,"scorable_slots":1}, "zen": {"tp": 1,"scorable_slots":1}}}
    assert paired_bootstrap(c, "mineru", "zen", samples=50)["delta_f1_ci95"] == [1, 1]
    del c["a"]["zen"]
    assert paired_bootstrap(c, "mineru", "zen") is None


def test_continuation_header_must_resolve_to_annotated_page_and_physical_column():
    ref, fact, cells = case()
    moved = [(173, row, raw, table, r, col, None) for _, row, raw, table, r, col, _ in cells]
    ref["evidence"].update(page=173, header_page=168)
    fact["evidence"].update(page=173, header_page=168)
    assert assess([ref], [fact], cells + moved)[0]["tp"] == 1
    fact["evidence"]["header_page"] = 167
    assert assess([ref], [fact], cells + moved)[0]["tp"] == 0
    fact["evidence"].update(header_page=168, col=2)
    assert assess([ref], [fact], cells + moved)[0]["tp"] == 0


def test_independently_located_relative_header_does_not_require_a_printed_year():
    ref, fact, cells = case()
    ref["evidence"].update(header="项目 本期发生额 上期发生额", value_ordinal=0)
    fact["evidence"]["header"] = "本期发生额"
    cells = [(p, row, val, t, r, col, "本期发生额" if col == 1 else "上期发生额")
             for p, row, val, t, r, col, _ in cells]
    assert assess([ref], [fact], cells)[0]["tp"] == 1
    fact["evidence"].update(header="上期发生额", col=2)
    assert assess([ref], [fact], cells)[0]["tp"] == 0


def test_unsolved_issuer_does_not_pad_the_bootstrap():
    arm = {"tp": 2, "scorable_slots": 2}
    cohort = {k: {"mineru": arm, "zen": arm} for k in ("a", "b")}
    cohort["unresolved"] = {"mineru": {"unresolved_reference": 40}, "zen": {"unresolved_reference": 40}}
    assert paired_bootstrap(cohort, "mineru", "zen", samples=10)["issuer_count"] == 2


@pytest.mark.parametrize("raw,expected", [("（1，234.50）", "-1234.50"), ("−2,345.60", "-2345.60"), ("０", "0")])
def test_raw_signed_cell_recovery(raw, expected):
    from bench.readers import parse_number
    from decimal import Decimal
    ref, _, _ = case()
    ref.update(raw_value=raw, value=expected)
    facts, cells = read_grids([{"table_id":"t", "page":168, "context":"合并利润表\n单位：元",
                               "rows":[["项目","2019年度"],["营业收入",raw]]}])
    assert parse_number(raw) == Decimal(expected)
    assert assess([ref], facts, cells)[0]["source_cell_recovered"] == 1
    assert assess([ref], facts, cells)[0]["tp"] == 1


@pytest.mark.parametrize("field,value", [("header_page", 1), ("unit_page", 3), ("title_page", 7),
                                         ("header_cell", "期末数"), ("bbox", [1,2,3,4])])
def test_reviewers_must_agree_on_evidence_or_adjudicate(tmp_path, field, value):
    import json
    from copy import deepcopy
    from bench.review import adjudicate
    ref, _, _ = case()
    ref.update(doc_id="d", pdf_sha256="a"*64)
    changed = deepcopy(ref)
    changed["evidence"][field] = value
    files = []
    for reviewer, row in (("r1",ref),("r2",changed),("r3",ref)):
        path = tmp_path / (reviewer + ".json")
        path.write_text(json.dumps({"reviewer":reviewer,"annotations":[row]}))
        files.append(path)
    with pytest.raises(ValueError, match="Adjudication required"):
        adjudicate(*files[:2])
    assert adjudicate(*files)[0]["review_provenance"]["adjudicator"] == "r3"
