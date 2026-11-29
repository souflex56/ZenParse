"""Check a PDF token rectangle with a second text engine, without conferring human review."""
import argparse
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path

from .common import ROOT, documents


def token_status(page, row):
    import fitz
    e = row.get("evidence") or {}
    if not e.get("bbox"):
        return "without_token_bbox"
    x0, y0, x1, y1 = e["bbox"]
    rect = fitz.Rect(x0 - .8, y0 - 1.5, x1 + .8, y1 + 1.5)
    observed = "".join(page.get_textbox(rect).split())
    return "exact_token" if observed == row.get("raw_value") else "needs_inspection"


def candidate_status(page, row):
    e = row.get("evidence") or {}
    status = token_status(page, row)
    if status == "exact_token" and any(e.get(key) is None or e[key] > e["page"]
                                       for key in ("title_page", "unit_page", "header_page")):
        return "unresolved_context_pages"
    return status


def check(manifest, labels):
    import fitz
    panel = [json.loads(line) for line in Path(labels).read_text().splitlines() if line]
    counts = Counter()
    with ExitStack() as stack:
        docs = {doc["doc_id"]: stack.enter_context(fitz.open(ROOT / doc["pdf"])) for doc in documents(manifest)}
        for row in panel:
            e = row.get("evidence") or {}
            page = docs[row["doc_id"]][e["page"] - 1] if e.get("page") else None
            counts[token_status(page, row)] += 1
    return dict(counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest"); parser.add_argument("labels")
    args = parser.parse_args()
    print(json.dumps(check(args.manifest, args.labels)))
