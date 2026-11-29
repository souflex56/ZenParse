"""Additional source-only review queue. Keeps the first frozen holdout panel intact."""
import argparse
from decimal import Decimal
import json
from pathlib import Path
import re
import unicodedata

import fitz

from bench.candidates import pdf_text
from bench.check_boxes import candidate_status, token_status
from bench.common import LABELS, ROOT, STATEMENTS, documents
from bench.protocol import slot

# Inclusive physical PDF page ranges of the printed consolidated statements.
# The source headings delimiting each range were read independently of all system outputs.
RANGES = {
    "000651": [(111,112), (113,113), (114,114)],
    "002415": [(157,158), (161,161), (163,163)],
    "000538": [(122,125), (128,130), (131,133)],
    "600366": [(91,94), (96,98), (100,102)],
    "600600": [(85,86), (87,87), (88,88)],
    "600332": [(165,166), (167,167), (168,168)],
    "601766": [(90,92), (93,94), (95,96)],
    "600066": [(59,60), (63,64), (65,66)],
    "002372": [(81,83), (85,87), (88,90)],
    "001387": [(93,96), (98,100), (101,103)],
}
NUM = re.compile(r"(?<!\S)\(?[-−]?\d+(?:,\d{3})*(?:\.\d+)?\)?(?=\s|$)")
HEAD = re.compile(r"20\d{2}\s*年(?:\s*\d+\s*月\s*\d+\s*日|度)|"
                  r"(?:本年年末余额|上年年末余额|本年发生额|上年发生额|期末余额|期初余额|期末数|上年年末数|本期|上期)(?:[（(]已重述[)）])?")
ST = re.compile(r"^(?:\d+[、.])?(合并及公司|合并|母公司|公司)(资产负债表|利润表|现金流量表|所有者权益变动表|股东权益变动表)(?:[（(\-]?续[)）]?)?$")


def norm(value):
    return "".join(unicodedata.normalize("NFKC", value).split())


def title_of(line):
    match = ST.fullmatch(norm(line))
    return match.groups() if match else None


def cell_value(raw, multiplier):
    text = raw.replace(",", "").replace("−", "-")
    if text.startswith("(") and text.endswith(")"):
        text = "-" + text[1:-1]
    return format(Decimal(text) * multiplier, "f")


def rows_from_pdf(doc, pdf):
    results = []
    for (statement, labels), (first,last) in zip(LABELS.items(), RANGES[doc["issuer"]]):
        title = STATEMENTS[statement]
        data = pdf_text(ROOT/doc["pdf"], "-layout", "-f", str(first), "-l", str(last)).decode().split("\f")
        lines = [(n, line) for n, p in enumerate(data,first) for line in p.splitlines() if line.strip()]
        active, bounded = False, []
        for n, line in lines:
            heading = title_of(line)
            if heading:
                if heading[0].startswith("合并") and heading[1] == title:
                    active = True
                elif active:
                    break
            if active:
                bounded.append((n,line))
        title_pages = [n for n,line in bounded if title_of(line)]
        if not title_pages:
            continue
        header_rows = [(n,l,HEAD.findall(l)) for n,l in bounded if len(HEAD.findall(l)) in (2,4)]
        unit_rows = [(n,l) for n,l in bounded if re.search(r"(?:单位[:：]\s*(?:人民币)?(?:元|千元)|^\s*人民币元\s*$)",l)]
        if not unit_rows:
            continue
        for metric, label in labels.items():
            found=[]
            for i,(n,l) in enumerate(bounded):
                text = re.sub(r"^(?:[一二三四五六七八九十]+、)?(?:其中:|减:|加:)?", "", norm(l))
                stem = {"total_equity":"所有者权益", "equity_parent":"归属于母公司所有者权益"}.get(metric,label)
                variants = [stem, stem.replace("所有者权益", "股东权益")]
                if not any(text.startswith(v) for v in variants):
                    continue
                # Only use complete numeric rows. Missing columns require manual review.
                vals = [m.group() for m in NUM.finditer(l) if m.start()>15]
                source = l
                if not vals and i+1<len(bounded) and re.match(r"^\s*[(\-\d]",bounded[i+1][1]):
                    n,source=bounded[i+1]
                    vals=[m.group() for m in NUM.finditer(source) if m.start()>15]
                headers=[v for v in header_rows if v[0]<=n]
                units=[v for v in unit_rows if v[0]<=n]
                if not headers or not units or len(vals)!=len(headers[-1][2]):
                    continue
                hn,hl,heads=headers[-1]
                if len(heads)==4:
                    # Combined statements explicitly label the first pair as consolidated.
                    same_page = [norm(t) for p,t in bounded if p==hn]
                    if "合并合并母公司母公司" not in same_page:
                        continue
                found.append((n,l,source,vals,hn,hl,heads,*units[-1]))
            if len(found)!=1:
                continue
            n,l,source,vals,hn,hl,heads,un,ul=found[0]
            scale = 1000 if "千元" in norm(ul) else 1
            for col in (0,1):
                year=doc["year"]-col
                header=norm(heads[col])
                if ("已重述" in header or ("1月1日" in header and col==1) or
                        ("期初" in header and col==1)):
                    # Different comparison instant/basis needs adjudication before matching the benchmark slot.
                    continue
                if re.match(r"20\d{2}",header) and not header.startswith(str(year)):
                    continue
                raw=vals[col]
                rects=pdf[n-1].search_for(raw)
                rects=[r for r in rects if "".join(pdf[n-1].get_textbox(r+(-.8,-1.5,.8,1.5)).split())==raw]
                if len(rects)!=1:
                    continue
                record=dict(doc_id=doc["doc_id"],pdf_sha256=doc["pdf_sha256"],metric_key=metric,label=label,
                            statement=statement,scope="consolidated",period_end=f"{year}-12-31",
                            period_start=None if statement=="balance_sheet" else f"{year}-01-01",
                            expected="present",review_state="machine_candidate",unit="CNY",
                            value=cell_value(raw,scale),raw_value=raw,evidence=dict(
                                page=n,bbox=[round(c,2) for c in rects[0]],bbox_space="pdf_points_top_left",
                                title_page=title_pages[0],header_page=hn,header=hl.strip(),header_cell=heads[col],
                                unit_page=un,unit_caption=ul.strip(),label_line=l.strip(),source_line=source.strip(),
                                value_ordinal=col))
                if token_status(pdf[n-1],record)=="exact_token":
                    results.append(record)
    return results


def supplement(manifest, primary):
    original=[json.loads(l) for l in Path(primary).read_text().splitlines() if l]
    additional=[]
    for doc in documents(manifest):
        with fitz.open(ROOT/doc["pdf"]) as pdf:
            confirmed = {slot(r) for r in original if r["doc_id"]==doc["doc_id"] and r.get("evidence")
                         and candidate_status(pdf[r["evidence"]["page"]-1],r)=="exact_token"}
            additional.extend(r for r in rows_from_pdf(doc,pdf) if slot(r) not in confirmed)
    return additional


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest");p.add_argument("primary");p.add_argument("output")
    a=p.parse_args()
    rows=supplement(a.manifest,a.primary)
    Path(a.output).write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows))
    print(f"Additional source-only candidates with checked token geometry: {len(rows)}")
