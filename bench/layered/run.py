"""Emit or score one arm of one report. See README.md for the sealed case format."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

from bench.common import read_json, sha256
from bench.protocol import algorithm
from bench.readers import chunk_grids, element_grids, read_grids
from .score import assess_document


def method():
    here = Path(__file__).resolve().parent
    return {"protocol": "layered-v2-proposal", "legacy_algorithm": algorithm(),
            "layered_files": {p.relative_to(here).as_posix(): sha256(p) for p in sorted(here.rglob("*"))
                              if p.suffix in {".py", ".md"}}}


def publish(path, payload):
    # Never truncate a prior run, including during races or failed serialization.
    path = Path(path)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
        name = tmp.name
    try:
        with open(name, "w", encoding="utf-8") as out:
            json.dump(payload, out, ensure_ascii=False, indent=2, allow_nan=False)
            out.write("\n")
        os.link(name, path)
    finally:
        os.unlink(name)


def load_source(pdf, source, arm):
    if arm == "current":
        return list(chunk_grids(read_json(source)["parents"])), None
    if arm not in ("zen", "zen_pdf", "mineru"):
        raise ValueError("Unknown arm")
    from zenparse.data.mineru_backend import load_mineru_cache, parse_mineru
    _, payload = load_mineru_cache(pdf, source, tier="standard")
    elements = parse_mineru(payload)
    if arm == "zen_pdf":
        from zenparse.data.pdf_row_recovery import recover_pdf_rows
        elements = recover_pdf_rows(elements, pdf)
    return list(element_grids(elements)), elements


def grid_digest(grids):
    encoded = json.dumps(grids, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def emit(args):
    # The prediction process receives no gold or mappings.
    pdf_hash = sha256(args.pdf)
    grids, elements = load_source(args.pdf, args.source, args.arm)
    if args.arm in ("zen", "zen_pdf"):
        from zenparse.data.financial_facts import extract_financial_report
        from zenparse.data.report_identity import report_identity
        identity = report_identity(args.pdf, elements, pdf_hash)
        facts = extract_financial_report(elements, identity)["facts"]
    else:
        facts, _ = read_grids(grids)
    return dict(doc_id=args.doc_id, pdf_sha256=pdf_hash, source_sha256=sha256(args.source),
                emitter_sha256=sha256(args.method_lock), arm=args.arm, status="ok", facts=facts,
                **({"grid_sha256": grid_digest(grids)} if args.arm == "zen_pdf" else {}))


def score(args):
    casefile = Path(args.case)
    case_bytes = casefile.read_bytes()
    if hashlib.sha256(case_bytes).hexdigest() != args.case_sha256:
        raise ValueError("Case differs from the custodian's prior digest")
    case = json.loads(case_bytes)
    prediction_bytes = Path(args.predictions).read_bytes()
    if hashlib.sha256(prediction_bytes).hexdigest() != args.predictions_sha256:
        raise ValueError("Predictions differ from the sealed run digest")
    predictions = json.loads(prediction_bytes)
    if case["scorer_sha256"] != sha256(args.method_lock):
        raise ValueError("Score method differs from the sealed case")
    if predictions["status"] != "ok":
        raise ValueError("Incomplete prediction artifact")
    for key in ("doc_id", "arm", "pdf_sha256", "source_sha256", "emitter_sha256"):
        if predictions[key] != case[key]:
            raise ValueError(f"Prediction binding mismatch: {key}")
    pdf, source = [casefile.parent / case[k] for k in ("pdf", "source")]
    if sha256(pdf) != case["pdf_sha256"] or sha256(source) != case["source_sha256"]:
        raise ValueError("Source PDF or artifact digest differs")
    if any(r["doc_id"] != case["doc_id"] or r["pdf_sha256"] != case["pdf_sha256"] for r in case["refs"]):
        raise ValueError("Reference differs from case binding")
    grids, _ = load_source(pdf, source, case["arm"])
    if case["arm"] == "zen_pdf":
        digest = grid_digest(grids)
        if case.get("grid_sha256") != digest or predictions.get("grid_sha256") != digest:
            raise ValueError("PDF-assisted grid differs from the sealed mapping or prediction")
    result = assess_document(case["refs"], predictions["facts"], grids, case["anchors"])
    return {**result, "interpretation": "single_document_audit", "arm": case["arm"],
            "method_sha256": sha256(args.method_lock), "case_sha256": args.case_sha256,
            "predictions_sha256": args.predictions_sha256, "emitter_sha256": case["emitter_sha256"],
            "source_sha256": case["source_sha256"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze = commands.add_parser("freeze")
    freeze.add_argument("output")
    emitter = commands.add_parser("emit")
    for key in ("pdf", "source", "doc-id", "method-lock", "output"):
        emitter.add_argument("--" + key, required=True)
    emitter.add_argument("--arm", choices=("current", "mineru", "zen", "zen_pdf"), required=True)
    scorer = commands.add_parser("score")
    for key in ("case", "case-sha256", "method-lock", "predictions", "predictions-sha256", "output"):
        scorer.add_argument("--" + key, required=True)
    args = parser.parse_args()
    current = method()
    if args.command == "freeze":
        publish(args.output, current)
        return
    if current != read_json(args.method_lock):
        raise ValueError("Source or protocol differs from the method lock")
    publish(args.output, emit(args) if args.command == "emit" else score(args))


if __name__ == "__main__":
    main()
