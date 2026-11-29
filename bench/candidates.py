"""Prepare independent source-PDF transcription candidates with Poppler (no ZenParse imports)."""
import argparse
from collections import Counter, defaultdict
from decimal import Decimal
import json
from pathlib import Path
import re
import subprocess
from xml.etree import ElementTree

from .common import LABELS, ROOT, STATEMENTS, documents, read_json, sha256

AMOUNT = re.compile(r"(?<![\d.])[-−]?\d[\d,]*\.\d{2}(?!\d)")


def pdf_text(path, *flags):
    return subprocess.run(["pdftotext", *flags, str(path), "-"], capture_output=True, check=True).stdout


def word_boxes(path, pages):
    """Locate printed tokens independently of the layout-text line split."""
    start, end = min(pages), max(pages)
    xml = ElementTree.fromstring(pdf_text(path, "-bbox", "-f", str(start), "-l", str(end)))
    boxes = defaultdict(list)
    for page_no, page in enumerate(xml.findall(".//{*}page"), start):
        for word in page.findall(".//{*}word"):
            token = word.text or ""
            if AMOUNT.fullmatch(token):
                boxes[(page_no, token)].append([round(float(word.get(k)), 2)
                                                 for k in ("xMin", "yMin", "xMax", "yMax")])
    for matches in boxes.values():
        matches.sort(key=lambda b: (round(b[1], 1), b[0]))
    return boxes


def extract(doc):
    path = ROOT / doc["pdf"]
    pages = pdf_text(path, "-layout").decode().split("\f")
    lines = [(p, line.strip()) for p, page in enumerate(pages, 1)
             for line in page.splitlines() if line.strip()]
    counts = Counter()
    tokens = {}
    for index, (page, line) in enumerate(lines):
        for m in AMOUNT.finditer(line):
            key = (page, m.group())
            tokens[index, m.start()] = counts[key]
            counts[key] += 1
    rows = []
    year = doc["year"]
    for statement, labels in LABELS.items():
        title = STATEMENTS[statement]

        def find_title(scope, offset):
            pattern = r"(?:[\d一二三四五六、.（）()\s]+)?" + scope + title
            return next((i for i in range(offset, len(lines))
                         if re.fullmatch(pattern, lines[i][1].replace(" ", ""))), len(lines))

        begin = find_title("合并", 0)
        end = find_title("母公司", begin + 1)
        section = lines[begin:end] if end < len(lines) else []
        header = next(((p, line) for p, line in section if "项目" in line.replace(" ", "")
                       and re.findall(r"(?:19|20)\d{2}", line) == [str(year), str(year - 1)]), None)
        unit = next(((p, line) for p, line in section if re.search(r"单位\s*[:：]\s*(人民币)?元(?:\s|$)", line)), None)
        # These are proposals for review. Unresolved columns, units and scopes stay open.
        for metric, label in labels.items():
            found = []
            for j, (page, line) in enumerate(section):
                prefix = re.sub(r"^(?:[一二三四五六七八九十\d]+[、.．])?(?:其中[:：])?", "", line.replace(" ", ""))
                stem = {"equity_parent": "归属于母公司所有者权益", "total_equity": "所有者权益"}.get(metric, label)
                if not prefix.startswith(stem):
                    continue
                idx = begin + j
                value_idx = idx
                vals = list(AMOUNT.finditer(line))
                if not vals and idx + 1 < end and re.match(r"^[-−]?\d", lines[idx + 1][1]):
                    value_idx = idx + 1
                    vals = list(AMOUNT.finditer(lines[value_idx][1]))
                if len(vals) == 2:
                    found.append((idx, value_idx, vals))
            for col, fy in enumerate([year, year - 1]):
                item = dict(doc_id=doc["doc_id"], pdf_sha256=doc["pdf_sha256"],
                            statement=statement, metric_key=metric, label=label, scope="consolidated",
                            period_end=f"{fy}-12-31", period_start=None if statement == "balance_sheet" else f"{fy}-01-01",
                            review_state="unresolved", expected=None)
                if len(found) == 1 and unit and header:
                    idx, value_idx, vals = found[0]
                    page, source_line = lines[value_idx]
                    match = vals[col]
                    raw = match.group()
                    item.update(review_state="machine_candidate", expected="present", unit="CNY",
                                raw_value=raw, value=str(Decimal(raw.replace(",", "").replace("−", "-"))),
                                evidence=dict(page=page, title_page=lines[begin][0], header_page=header[0],
                                              header=header[1], unit_page=unit[0], unit_caption=unit[1],
                                              label_line=lines[idx][1], source_line=source_line,
                                              value_ordinal=col, occurrence=tokens[value_idx, match.start()]))
                rows.append(item)
    valued = [r for r in rows if r["expected"] == "present"]
    if valued:
        boxes = word_boxes(path, [r["evidence"]["page"] for r in valued])
        for row in valued:
            evidence = row["evidence"]
            key = (evidence["page"], row["raw_value"])
            ordinal = evidence.pop("occurrence")
            if len(boxes[key]) == counts[key]:
                evidence["bbox"] = boxes[key][ordinal]
                evidence["bbox_space"] = "pdf_points_top_left"
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--source-freeze", type=Path, help="Required when opening a blind PDF")
    args = p.parse_args()
    if read_json(args.manifest).get("split") == "blind":
        expected = {"manifest_sha256": sha256(args.manifest),
                    "rules": {name: sha256(ROOT / name) for name in ("bench/candidates.py", "bench/common.py")}}
        if args.source_freeze is None or read_json(args.source_freeze) != expected:
            raise ValueError("Blind transcription requires matching source-rule and manifest freeze")
    rows = [r for doc in documents(args.manifest) for r in extract(doc)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    print(dict(Counter(row["review_state"] for row in rows)))


if __name__ == "__main__":
    main()
