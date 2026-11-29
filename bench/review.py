"""Assemble independently transcribed PDF annotations and retain disagreement provenance."""
import argparse
import json
from pathlib import Path

from .common import read_json, sha256
from .protocol import slot


def adjudicate(first, second, resolution=None):
    submissions = [read_json(p) for p in (first, second)]
    names = [s["reviewer"].strip() for s in submissions]
    if not all(names) or names[0].casefold() == names[1].casefold():
        raise ValueError("Reviewers must be distinct")
    if resolution:
        submissions.append(read_json(resolution))
        if not submissions[-1]["reviewer"].strip() or submissions[-1]["reviewer"].strip().casefold() in {n.casefold() for n in names}:
            raise ValueError("Adjudicator must be independent")
    indices = []
    for submission in submissions:
        rows = submission["annotations"]
        indexed = {slot(r): r for r in rows}
        if len(indexed) != len(rows):
            raise ValueError("Duplicate source annotation")
        indices.append(indexed)
    if set(indices[0]) != set(indices[1]):
        raise ValueError("Reviewer panels differ")
    reconciled = []
    hashes = [sha256(first), sha256(second)]
    keys = ("pdf_sha256", "expected", "value", "unit", "raw_value", "label")
    for key, a in indices[0].items():
        b = indices[1][key]
        def meaning(r):
            e = r.get("evidence") or {}
            return tuple(r.get(k) for k in keys) + tuple(e.get(k) for k in (
                "page", "header_page", "header", "header_cell", "value_ordinal", "title_page",
                "unit_page", "unit_caption", "source_line", "label_line", "bbox", "bbox_space"))
        row = a.copy()
        provenance = {"submissions": hashes}
        if meaning(a) != meaning(b):
            if not resolution or key not in indices[2]:
                raise ValueError(f"Adjudication required for {key}")
            row = indices[2][key].copy()
            provenance.update(adjudicator=submissions[2]["reviewer"], adjudication_sha256=sha256(resolution))
        row.update(review_state="human_reviewed", reviewers=names, review_provenance=provenance)
        reconciled.append(row)
    return reconciled


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("first"); p.add_argument("second"); p.add_argument("output"); p.add_argument("--resolution")
    a = p.parse_args()
    Path(a.output).write_text("".join(json.dumps(row, ensure_ascii=False) + "\n"
                                      for row in adjudicate(a.first, a.second, a.resolution)))
