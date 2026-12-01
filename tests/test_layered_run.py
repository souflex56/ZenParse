import hashlib
import json
import sys

import pytest

from bench.layered import run


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def cli(monkeypatch, *args):
    # Keep the real argparse, method fingerprint, readers, scoring and output writer.
    monkeypatch.setattr(sys, "argv", ["bench.layered.run", *map(str, args)])
    run.main()


@pytest.fixture
def sealed(tmp_path, monkeypatch):
    pdf = tmp_path / "report.pdf"
    pdf.write_bytes(b"%PDF-synthetic-current-arm-fixture")
    source = tmp_path / "legacy.json"
    write(source, {"parents": [{"chunk_id": "table", "chunk_type": "table_group", "page_number": 3,
                                "content": "合并资产负债表\n单位：元\n|项目|2024年度|\n|货币资金|1,200|"}]})
    method = tmp_path / "method.json"
    pred = tmp_path / "predictions.json"
    cli(monkeypatch, "freeze", method)
    cli(monkeypatch, "emit", "--arm", "current", "--pdf", pdf, "--source", source, "--doc-id", "D",
        "--method-lock", method, "--output", pred)
    case = tmp_path / "case.json"
    ref = {"doc_id": "D", "pdf_sha256": digest(pdf), "statement": "balance_sheet", "scope": "consolidated",
           "metric_key": "cash", "period_start": None, "period_end": "2024-12-31", "basis": "reported",
           "raw_value": "1,200", "value": "1200", "unit": "CNY", "label": "货币资金", "expected": "present",
           "evidence": {"page": 3, "header": "项目 2024年度", "header_page": 3}}
    anchor = {"slot": ["balance_sheet", "consolidated", "cash", None, "2024-12-31", "reported"],
              "cell": [3, "table", 1, 1], "header_cell": [3, "table", 0, 1],
              "raw_subject": "货币资金", "raw_value": "1,200", "header": "2024年度"}
    write(case, {"doc_id": "D", "arm": "current", "pdf": pdf.name, "source": source.name,
                 "scorer_sha256": digest(method), "emitter_sha256": digest(method), "pdf_sha256": digest(pdf), "source_sha256": digest(source),
                 "refs": [ref], "anchors": [anchor]})
    return method, pred, case


def score(monkeypatch, files, output, case_digest=None, predictions_digest=None):
    method, pred, case = files
    cli(monkeypatch, "score", "--method-lock", method, "--predictions", pred, "--case", case,
        "--case-sha256", case_digest or digest(case), "--predictions-sha256", predictions_digest or digest(pred),
        "--output", output)


def test_current_emit_score_and_no_clobber(tmp_path, monkeypatch, sealed):
    method, pred, case = sealed
    output = tmp_path / "new.json"
    score(monkeypatch, sealed, output)
    result = json.loads(output.read_text())
    assert result["fact"]["tp"] == result["grounded"]["tp"] == 1
    assert result["predictions_sha256"] == digest(pred)
    assert result["method_sha256"] == digest(method)
    assert result["case_sha256"] == digest(case)
    original = output.read_bytes()
    with pytest.raises(FileExistsError):
        score(monkeypatch, sealed, output)
    assert output.read_bytes() == original


@pytest.mark.parametrize("mutation", ["method", "case", "source", "pdf", "pred_document", "ref_document", "arm", "scorer"])
def test_score_rejects_broken_bindings(tmp_path, monkeypatch, sealed, mutation):
    method, pred, case = sealed
    pinned = digest(case)
    if mutation == "method":
        write(method, {})
    elif mutation == "case":
        case.write_bytes(case.read_bytes() + b' ')
    elif mutation in ("source", "pdf"):
        bound = case.parent / json.loads(case.read_text())[mutation]
        bound.write_bytes(bound.read_bytes() + b' ')
    elif mutation in ("pred_document", "arm"):
        data = json.loads(pred.read_text())
        data["doc_id" if mutation == "pred_document" else "arm"] = "other"
        write(pred, data)
    elif mutation == "scorer":
        data = json.loads(case.read_text())
        data["scorer_sha256"] = "f" * 64
        write(case, data)
        pinned = digest(case)
    else:
        data = json.loads(case.read_text())
        data["refs"][0]["doc_id"] = "other"
        write(case, data)
        pinned = digest(case)  # Exercise the inner reference binding as well as the case hash.
    out = tmp_path / "result.json"
    with pytest.raises(ValueError):
        score(monkeypatch, sealed, out, pinned)
    assert not out.exists()


def test_rewritten_prediction_bytes_rejected_with_matching_envelope(tmp_path, monkeypatch, sealed):
    _, pred, _ = sealed
    pinned = digest(pred)
    data = json.loads(pred.read_text())
    data["facts"][0]["value"] = "1250"
    write(pred, data)
    out = tmp_path / "result.json"
    with pytest.raises(ValueError):
        score(monkeypatch, sealed, out, predictions_digest=pinned)
    assert not out.exists()


def test_extra_pdf_rows_are_only_available_to_the_pdf_assisted_arm(monkeypatch):
    from zenparse.data import mineru_backend, pdf_row_recovery

    monkeypatch.setattr(mineru_backend, "load_mineru_cache", lambda *a, **kw: ({}, "payload"))
    monkeypatch.setattr(mineru_backend, "parse_mineru", lambda _: ["cached grid"])
    monkeypatch.setattr(pdf_row_recovery, "recover_pdf_rows", lambda elements, pdf: [*elements, str(pdf)])
    monkeypatch.setattr(run, "element_grids", iter)
    for arm in ("mineru", "zen"):
        assert run.load_source("filing.pdf", "cache", arm)[0] == ["cached grid"]
    assert run.load_source("filing.pdf", "cache", "zen_pdf")[0] == ["cached grid", "filing.pdf"]


def test_new_arm_requires_the_same_derived_grid_for_mapping_and_prediction(tmp_path, monkeypatch, sealed):
    method, pred, case = sealed
    envelope, manifest = (json.loads(path.read_text()) for path in (pred, case))
    grids, _ = run.load_source(tmp_path / manifest["pdf"], tmp_path / manifest["source"], "current")
    monkeypatch.setattr(run, "load_source", lambda *args: (grids, None))
    for record, path in ((envelope, pred), (manifest, case)):
        record.update(arm="zen_pdf", grid_sha256=run.grid_digest(grids))
        write(path, record)
    score(monkeypatch, sealed, tmp_path / "first.json")
    grids[0]["rows"][1][1] = "999"
    with pytest.raises(ValueError, match="PDF-assisted grid"):
        score(monkeypatch, sealed, tmp_path / "second.json")
