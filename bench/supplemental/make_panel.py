"""Pre-register the exploratory, disjoint panel without reading any system predictions."""
import json
from pathlib import Path

import fitz

from bench.check_boxes import candidate_status
from bench.common import ROOT, documents, sha256, write_json
from bench.protocol import slot


def main():
    folder = Path(__file__).parent
    manifest = ROOT/"bench/manifests/blind.json"
    primary = ROOT/"bench/manifests/blind_candidates.jsonl"
    additional = folder/"blind_additional.jsonl"
    primary_rows = [json.loads(l) for l in primary.read_text().splitlines()]
    secondary = [json.loads(l) for l in additional.read_text().splitlines()]
    supplements = {slot(r):r for r in secondary}
    if len(secondary) != len(supplements):
        raise ValueError("Duplicate supplemental references")
    panel = []
    for d in documents(manifest):
        with fitz.open(ROOT/d["pdf"]) as pdf:
            for r in primary_rows:
                if r["doc_id"] != d["doc_id"]:
                    continue
                extra = supplements.get(slot(r))
                if extra:
                    page = extra["evidence"]["page"]
                    if (extra["pdf_sha256"] != d["pdf_sha256"] or
                            candidate_status(pdf[page-1], extra) != "exact_token"):
                        raise ValueError("Invalid supplemental source evidence")
                    if r.get("evidence") and candidate_status(pdf[r["evidence"]["page"]-1],r) == "exact_token":
                        raise ValueError("Supplemental and primary reference overlap")
                    panel.append(extra)
                else:
                    sparse = {k:r.get(k) for k in ["doc_id","pdf_sha256","statement","metric_key","label",
                                                     "scope","period_start","period_end"]}
                    panel.append({**sparse, "review_state":"unresolved","expected":None,
                                  "reason":"outside_prespecified_supplemental_subset"})
    if len(panel) != len(primary_rows) or sum(r.get("expected") is not None for r in panel) != len(secondary):
        raise ValueError("Expected a full sparse panel with every supplemental reference")
    output = folder/"blind_panel.jsonl"
    data = "".join(json.dumps(r,ensure_ascii=False)+"\n" for r in panel)
    if output.exists() and output.read_text()!=data:
        raise ValueError("Refusing to replace a prespecified supplemental panel")
    output.write_text(data)
    files = [manifest,primary,additional,output,Path(__file__),folder/"transcribe.py",ROOT/"bench/results/algorithm_lock.json"]
    write_json(folder/"panel_lock.json", {"intended_use":"exploratory_machine_reference_alone",
                                         "scorable":len(secondary),"panel_slots":len(panel),
                                         "sha256":{str(p.resolve().relative_to(ROOT)):sha256(p) for p in files}})


if __name__ == "__main__":
    main()
