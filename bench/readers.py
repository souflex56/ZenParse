"""Shared, fixed literal-table baseline. No domain-engine calls or gold lookups."""
from decimal import Decimal
import re
import unicodedata

from .common import LABELS, STATEMENTS

MINERU_VERSION = "4.2.3"
YEAR = re.compile(r"(?:19|20)\d{2}")
NUMBER = re.compile(r"^[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?$")
SCALES = {"元": 1, "千元": 1000, "万元": 10000, "亿元": 100000000}


def compact(value):
    return re.sub(r"\s+", "", str("" if value is None else value))


def parse_number(value):
    text = unicodedata.normalize("NFKC", compact(value)).replace("−", "-")
    if text.startswith("(") and text.endswith(")"):
        text = "-" + text[1:-1]
    if NUMBER.fullmatch(text):
        return Decimal(text.replace(",", ""))
    return None


def literal_label(value):
    text = re.sub(r"^[一二三四五六七八九十\d]+[、.．]", "", compact(value))
    return re.sub(r"^其中[:：]", "", text)


def chunk_grids(parents):
    for item in parents:
        if item.get("chunk_type") != "table_group":
            continue
        text = item.get("content", "")
        meta = item.get("metadata") or {}
        preface = "\n".join([meta.get("section_title") or "", text.split("|", 1)[0]])
        rows = [[v.strip() for v in line.strip().strip("|").split("|")]
                for line in text.splitlines() if line.strip().startswith("|")
                and not re.fullmatch(r"[\s|:\-]+", line)]
        if rows and all(row and not row[0] for row in rows):
            rows = [row[1:] for row in rows]
        yield {"page": item.get("page_number"), "table_id": item["chunk_id"],
               "rows": rows, "context": preface}


def element_grids(elements):
    for elem in elements:
        grid = elem.metadata.get("financial_grid")
        if grid:
            yield {**grid, "page": elem.page_number, "table_id": elem.metadata["source_path"]}


def read_grids(grids):
    facts, cells = [], []
    preceding_headers = {}
    previous_page = None
    for grid in grids:
        rows, page = grid["rows"], grid["page"]
        source_headers = {}
        if grid.get("continuation") and previous_page is not None and page in (previous_page, previous_page + 1):
            source_headers = preceding_headers.copy()
        title = compact(grid.get("context")) + compact(grid.get("caption"))
        contexts = {(key, scope) for key, st in STATEMENTS.items()
                    for prefix, scope in (("母公司", "parent"), ("合并", "consolidated"))
                    if prefix + st in title}
        units = set(re.findall(r"单位[:：](?:人民币)?(亿元|万元|千元|元)", title))
        explicit = {}
        for i, row in enumerate(rows):
            if not row:
                continue
            header = {c: YEAR.findall(compact(h)) for c, h in enumerate(row)}
            relative = any(re.search(r"本期|上期|期初|期末|本年|上年|年初|年末", compact(h)) for h in row[1:])
            if (any(header.values()) or relative) and compact(row[0]) in ("项目", "科目", "指标", ""):
                explicit = {c: (years[0], row[c]) for c, years in header.items() if len(years) == 1}
                source_headers = {c: text for c, text in enumerate(row) if c and text}
                continue
            label = literal_label(row[0])
            for c, token in enumerate(row[1:], 1):
                raw = compact(token)
                number = parse_number(raw)
                if number is None:
                    continue
                cells.append((page, label, raw, grid['table_id'], i, c, source_headers.get(c)))
                if c not in explicit or len(contexts) != 1 or len(units) != 1:
                    continue
                statement, scope = next(iter(contexts))
                metric = next((k for k, v in LABELS[statement].items() if label == v), None)
                if not metric:
                    continue
                year, hdr = explicit[c]
                unit = next(iter(units))
                facts.append(dict(metric_key=metric, statement=statement, scope=scope, raw_subject=row[0],
                                  period=dict(end=year+"-12-31", start=None if statement == "balance_sheet" else year+"-01-01"),
                                  unit="CNY", raw_value=token, status="ok",
                                  value=str(number * SCALES[unit]),
                                  evidence=dict(page=page, table_id=grid["table_id"], row=i, col=c, header=hdr)))
        preceding_headers, previous_page = source_headers, page
    return facts, cells
