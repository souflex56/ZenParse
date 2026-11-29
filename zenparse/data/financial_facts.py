"""Bind financial statement rows to dated source cells before chunking."""
from datetime import date
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from decimal import Decimal

from typing import List

from .fact_types import FinancialFact
from .standards_mapping import STANDARD_SUBJECT_MAPPING

# Exact captions after removing printed numbering and presentation annotations.
CATALOG = {
    "balance_sheet": {
        "cash": ["货币资金"], "accounts_receivable": ["应收账款"],
        "inventories": ["存货"], "current_assets": ["流动资产合计"],
        "total_assets": ["资产总计", "总资产"], "current_liabilities": ["流动负债合计"],
        "total_liabilities": ["负债合计"], "total_equity": ["所有者权益合计", "股东权益合计", "所有者权益(或股东权益)合计"],
        "equity_parent": ["归属于母公司所有者权益合计", "归属于母公司股东权益合计", "归属于母公司所有者权益(或股东权益)合计", "归属于上市公司股东的净资产"],
    },
    "income_statement": {
        "revenue": ["营业收入"], "operating_cost": ["营业成本"],
        "operating_profit": ["营业利润"], "profit_before_tax": ["利润总额"],
        "net_profit": ["净利润"], "net_profit_parent": ["归属于母公司股东的净利润", "归属于母公司所有者的净利润", "归属于上市公司股东的净利润"],
        "rd_expenses": ["研发费用"], "taxes_and_surcharges": ["税金及附加", "营业税金及附加"],
    },
    "cash_flow": {
        "operating_cash_flow": ["经营活动产生的现金流量净额"],
        "investing_cash_flow": ["投资活动产生的现金流量净额"],
        "financing_cash_flow": ["筹资活动产生的现金流量净额"],
        "net_cash_change": ["现金及现金等价物净增加额"],
        "opening_cash": ["期初现金及现金等价物余额"],
        "closing_cash": ["期末现金及现金等价物余额"],
    },
}
LABELS = {alias: (key, statement) for statement, items in CATALOG.items()
          for key, aliases in items.items() for alias in aliases}
PERCENT_METRICS = {"roe_weighted"}
LABELS["加权平均净资产收益率"] = ("roe_weighted", "income_statement")
for _metric, _variants in STANDARD_SUBJECT_MAPPING.items():
    _statement = "income_statement" if _metric in {"impairment_losses", "rd_expenses", "taxes_and_surcharges"} else "balance_sheet"
    for _subject in _variants["old"] + _variants["new"]:
        LABELS.setdefault(_subject, ("subject:" + _subject, _statement))

TITLE_RE = re.compile(r"^(?:(?:第?[零一二三四五六七八九十百\d]+[节章节、.])|(?:\([一二三四五六七八九十\d]+\)))*"
                      r"(合并|母公司)?(资产负债表|利润表|现金流量表|(?:近三年)?主要会计数据(?:和财务指标)?|主要财务指标)(?:\(续\)|续表)?$")
STATEMENTS = {"资产负债表": "balance_sheet", "利润表": "income_statement", "现金流量表": "cash_flow"}
SCOPE = {"合并": "consolidated", "母公司": "parent"}
SCALES = {"元": 1, "千元": 1000, "万元": 10000, "百万元": 1000000, "亿元": 100000000}
UNIT_RE = re.compile(r"单位[:：]?\s*(?:人民币)?(百万元|千元|万元|亿元|元)(?![/股])")
CELL_SCALE = re.compile(r"(百万元|千元|万元|亿元|元)$")
CURRENCY_RE = re.compile(r"币种[:：]?\s*([\u4e00-\u9fffA-Za-z]+)")
NUMBER_RE = re.compile(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
MISSING = {"", "-", "--", "—", "——", "–", "/", "不适用", "N/A"}
HEADER_RE = re.compile(r"(?:19|20)\d{2}|期末|期初|年初|年末|本期|上期|上年|本年|同比")
YEAR_RE = re.compile(r"(?:19|20)\d{2}")
DATE_RE = re.compile(r"((?:19|20)\d{2})[年.\-/](\d{1,2})[月.\-/](\d{1,2})日?")


def _digest(*parts):
    encoded = json.dumps(parts, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode()
    return hashlib.sha256(encoded).hexdigest()


def _evidence_id(report, elem, *address):
    return "ev:" + _digest(report["doc_id"], elem.metadata.get("source_backend"),
                           elem.metadata.get("artifact_id"), elem.page_number, *address)


def compact(value):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(value or "")))


def subject_label(value):
    label = compact(value)
    label = re.sub(r"^(?:(?:[一二三四五六七八九十\d]+[、.])|(?:\([一二三四五六七八九十\d]+\))|(?:(?:其中|加|减):))+", "", label)
    label = re.sub(r"\((?:人民币)?(?:百万元|千元|万元|亿元|元|%)\)$", "", label)
    return re.sub(r"\((?:净?亏损|亏损总额|损失|净损失).*?填列\)$", "", label)


def _title(lines):
    for page, text in reversed(lines):
        match = TITLE_RE.fullmatch(compact(text))
        if match:
            scope, name = match.groups()
            return {"statement": STATEMENTS.get(name, "summary"), "scope": SCOPE.get(scope, "unknown"),
                    "title": str(text).strip(), "title_page": page}
    return None


def _unit(lines):
    currencies = {"人民币": "CNY", "CNY": "CNY", "RMB": "CNY", "美元": "USD",
                  "港元": "HKD", "港币": "HKD", "欧元": "EUR", "日元": "JPY"}
    declaration = None
    scale = None
    for page, text in reversed(lines):
        norm = unicodedata.normalize("NFKC", text)
        if declaration is None:
            match = CURRENCY_RE.search(norm)
            if match:
                declaration = (currencies.get(match[1]), page, text)
        if scale is None:
            match = UNIT_RE.search(compact(text))
            if match:
                scale = (match[1], page, text)
        if TITLE_RE.fullmatch(compact(text)):
            break
    if not scale:
        return {}
    # The annual A-share cohort uses CNY for bare 元. Preserve this assumption
    # explicitly so an auditor can distinguish it from a printed currency.
    return {"raw_unit": scale[0], "unit_page": scale[1], "unit_text": scale[2],
            "currency": declaration[0] if declaration else "CNY",
            "currency_source": "printed" if declaration else "assumed_cny",
            "currency_text": declaration[2] if declaration else None}


def _amount(raw, unit, percent):
    text = compact(raw).replace("−", "-")
    if text.upper() in MISSING:
        return None, "missing", None
    if text.startswith("(") and text.endswith(")"):
        text = "-" + text[1:-1]
    if text.endswith("%"):
        if not percent:
            return None, "parse_error", None
        text = text[:-1]
    if not NUMBER_RE.fullmatch(text):
        return None, "parse_error", None
    if not percent and not (unit.get("currency") and unit.get("raw_unit")):
        return None, "unknown_unit", None
    number = Decimal(text.replace(",", ""))
    scale = 1 if percent else SCALES[unit["raw_unit"]]
    return format(number * scale, "f"), "ok", format(Decimal(1).scaleb(number.as_tuple().exponent) * scale, "f")


def _period(header, fiscal_year, statement, report):
    text = compact(header)
    years = set(YEAR_RE.findall(text))
    if len(years) > 1:
        return None
    if years:
        year = int(next(iter(years)))
    elif fiscal_year and re.search(r"上年|上期", text):
        year = int(fiscal_year) - 1
    elif fiscal_year and re.search(r"本期|本年|期末|年末|期初|年初|同比", text):
        year = int(fiscal_year)
    else:
        return None
    exact_dates = DATE_RE.findall(text)
    instant = statement == "balance_sheet"
    # Calendar-year Chinese issuers. Restrict implicit period boundaries to the
    # annual-report cohort. Ambiguous interim or standalone-quarter data abstain.
    report_type = str(report.get("report_type") or report.get("filename") or "")
    start = None
    if exact_dates:
        try:
            dates = [date(int(y), int(m), int(d)).isoformat() for y, m, d in exact_dates]
        except ValueError:
            return None
        if instant and len(dates) == 1:
            end = dates[0]
        elif not instant and len(dates) == 2 and dates[0] <= dates[1]:
            start, end = dates
        else:
            return None
    else:
        if re.search(r"季度|季报|半年度|半年报|interim|quarter", report_type + text, re.I):
            return None
        if re.search(r"\d月|Q[1-4]", text, re.I):
            return None
        opening = bool(re.search(r"年初|期初", text))
        if opening and not instant:
            return None
        end = f"{year}-01-01" if opening else f"{year}-12-31"
        if not instant:
            start = f"{year}-01-01"
    return {"kind": "instant" if instant else "duration", "year": year, "end": end, "start": start}


def _role(header):
    text = compact(header)
    if "百分点" in text:
        return "percentage_points"
    if re.search(r"同比|增减|增长", text):
        return "percent" if "%" in text or "率" in text else "unknown"
    if HEADER_RE.search(text):
        return "amount"
    return None


def _header_row(row):
    return len(row) > 1 and (compact(row[0]) in {"项目", "科目", "主要会计数据", "主要财务指标", "指标", ""}
                             and any(_role(x) for x in row[1:]))


def _table_facts(rows, grid, elem, ctx, report, table_id, inherited_headers):
    facts = []
    headers = list(inherited_headers)
    header_page = ctx.get("header_page")
    fiscal_year = report.get("fiscal_year")
    source_cells = grid.get("cell_paths", {})
    address_counts = Counter(source_cells.values())
    for r, row in enumerate(rows):
        if not row:
            continue
        if _header_row(row):
            headers, header_page = list(row), elem.page_number
            continue
        if headers and any(compact(c) in {"调整前", "调整后", "重述前", "重述后"} for c in row):
            headers = [" ".join(filter(None, [str(h or ""), str(c or "")])).strip()
                       for h, c in zip(headers, row)]
            continue
        subject = subject_label(row[0])
        entry = LABELS.get(subject)
        if not entry or not headers or len(headers) != len(row):
            continue
        metric, family = entry
        if ctx["statement"] not in (family, "summary"):
            continue
        for c, header in enumerate(headers[1:], 1):
            role = _role(header)
            raw = str(row[c]) if row[c] is not None else ""
            change_column = role in ("percent", "percentage_points", "unknown")
            if change_column and "百分点" in compact(raw):
                role = "percentage_points"
            elif role == "unknown" and compact(raw).endswith("%"):
                role = "percent"
            elif role == "amount" and metric in PERCENT_METRICS:
                role = "percent"
            if role not in ("amount", "percent", "percentage_points"):
                continue
            period_header = "本期" if change_column and not YEAR_RE.search(compact(header)) else header
            period = _period(period_header, fiscal_year, family, report)
            cell_unit, token = ctx, raw
            if role == "amount":
                # A unit printed on a cell or its row label is more specific
                # than the table's display scale.
                stripped = compact(raw)
                explicit_unit = CELL_SCALE.search(stripped)
                label_unit = re.search(r"\((?:人民币)?(百万元|千元|万元|亿元|元)\)$", compact(row[0]))
                if explicit_unit or label_unit:
                    cell_unit = {**ctx, "raw_unit": (explicit_unit or label_unit)[1],
                                 "currency": ctx.get("currency", "CNY"), "unit_page": elem.page_number,
                                 "unit_text": raw if explicit_unit else row[0]}
                    if explicit_unit:
                        token = stripped[:explicit_unit.start()]
            if role == "percentage_points":
                token = re.sub(r"个?百分点$", "", compact(raw))
                token = re.sub(r"^(增加|增长|上升)", "", token)
                token = re.sub(r"^(减少|降低|下降)", "-", token)
            value, status, quantum = _amount(token, cell_unit, role != "amount")
            if period is None and status == "ok":
                value, status = None, "unknown_period"
            if ctx["scope"] == "unknown" and ctx["statement"] != "summary" and status == "ok":
                value, status = None, "unknown_scope"
            address = f"{r},{c}"
            path = source_cells.get(address)
            if path and address_counts[path] > 1 and status == "ok":
                # A merged numeric cell has one physical value and multiple
                # possible logical subjects/periods. Keep the observation.
                value, status = None, "ambiguous"
            bbox = grid.get("cell_bboxes", {}).get(address)
            page = elem.page_number
            evidence = {"page": page, "table_id": table_id, "row": r, "col": c, "bbox": bbox or elem.bbox,
                        "granularity": "cell" if bbox else ("table" if elem.bbox else "logical_cell"),
                        "bbox_space": elem.metadata.get("bbox_space"), "source_path": path or elem.metadata.get("source_path"),
                        "table_title": ctx["title"], "title_page": ctx["title_page"], "header": header,
                        "header_page": header_page, "unit_page": cell_unit.get("unit_page"), "unit_text": cell_unit.get("unit_text"),
                        "currency_source": cell_unit.get("currency_source"), "currency_text": cell_unit.get("currency_text")}
            key = metric + ("_yoy_pp" if role == "percentage_points" else "_yoy" if change_column else "")
            unit = {"percent": "%", "percentage_points": "pp"}.get(role, cell_unit.get("currency"))
            raw_unit = {"percent": "%", "percentage_points": "百分点"}.get(role, cell_unit.get("raw_unit"))
            multiplier = 1 if role != "amount" else SCALES.get(raw_unit)
            year = (period or {}).get("year")
            comparison = ("current" if year == fiscal_year else "prior" if fiscal_year and year == fiscal_year - 1 else "historical") if year else None
            basis = "before" if re.search("调整前|重述前", header) else "after" if re.search("调整后|重述后", header) else "reported"
            if ctx.get("transition"):
                basis = "standards_transition"
            evidence["continuation_method"] = ctx.get("continuation_method")
            evidence["artifact_id"] = elem.metadata.get("artifact_id")
            evidence["evidence_id"] = _evidence_id(report, elem, table_id, r, c)
            evidence["backend"] = elem.metadata.get("source_backend")
            fact_id = _digest(evidence["evidence_id"], key, ctx["statement"], ctx["scope"], period,
                              basis, role, unit, multiplier)
            fact = {"fact_id": fact_id, "doc_id": report["doc_id"],
                    "metric_key": key, "subject": subject, "raw_subject": row[0], "statement": ctx["statement"],
                    "scope": ctx["scope"], "period": period, "comparison": comparison, "basis": basis,
                    "statement_role": "standards_transition" if ctx.get("transition") else ctx["statement"],
                    "raw_value": raw, "value": value, "value_kind": role, "unit": unit,
                    "raw_unit": raw_unit, "multiplier": multiplier, "quantum": quantum,
                    "status": status, "evidence": evidence}
            facts.append(fact)
    return facts, headers, header_page


def _physical_continuation(previous, elem, rows, context):
    """Recover unflagged vertical splits only with page, geometry AND schema evidence."""
    if not previous or not rows or elem.page_number != previous["page"] + 1:
        return False
    before, after = previous["bbox"], elem.bbox
    if not before or not after or elem.metadata.get("bbox_space") != "normalized_top_left":
        return False
    if before[3] < 0.82 or after[1] > 0.18 or max(abs(before[i] - after[i]) for i in (0, 2)) > 0.02:
        return False
    if any(_header_row(row) for row in rows[:2]):
        return False
    if not previous["headers"] or any(len(row) != len(previous["headers"]) for row in rows):
        return False
    # A fresh caption or substantive paragraph separates the two tables. Only
    # running report/page headers (or a bare continuation marker) may intervene.
    for _, text in context:
        line = compact(text)
        if not (re.fullmatch(r"[-—\d/]+|(?:第?\d+页)(?:/共?\d+页)?|(?:续表|续)", line)
                or re.fullmatch(r".{0,60}(?:19|20)\d{2}年?(?:年度报告|年报)(?:全文)?", line)):
            return False
    family = previous["ctx"]["statement"]
    return any(LABELS.get(subject_label(row[0]), (None, None))[1] == family for row in rows if row)


def _transition_table(rows):
    """Opening-balance transition notes explicitly show a bridge/adjustment column."""
    return any(_header_row(row) and any(compact(c) in {"调整数", "调整金额", "调整影响数", "重分类调整数"}
                                        for c in row) for row in rows[:5])


def extract_financial_report(elements, report):
    """Extract source observations. Physical pages are one-based and grid addresses zero-based."""
    facts: List[FinancialFact] = []
    lines = []
    previous = None
    for index, elem in enumerate(elements):
        page = elem.page_number
        lines = [(p, s) for p, s in lines if 0 <= page - p <= 1]
        grid = elem.metadata.get("financial_grid")
        if not grid:
            if getattr(elem.element_type, "value", elem.element_type) == "table":
                previous, lines = None, []
            else:
                lines.extend((page, s) for s in elem.content.splitlines() if s.strip())
            continue
        rows = grid.get("rows") or []
        extras = [(page, s) for k in ("context", "caption") for s in str(grid.get(k) or "").splitlines() if s.strip()]
        preamble = []
        for row in rows[:5]:
            if not row or len([c for c in row if compact(c)]) > 1 or _header_row(row):
                break
            preamble.extend((page, str(c)) for c in row if compact(c))
        # Prefer the actual preceding text page over its context copy.
        known = {compact(s) for _, s in lines}
        surrounding = lines + [(p, s) for p, s in extras if compact(s) not in known]
        local = surrounding + preamble
        ctx = _title(local)
        if not ctx and rows and compact(rows[0][0] if rows[0] else "") == "主要会计数据":
            ctx = {"statement": "summary", "title": "主要会计数据", "title_page": page, "scope": "unknown"}
        inherited = []
        continuation = None
        if previous and grid.get("continuation") and page in (previous["page"], previous["page"] + 1):
            continuation = "upstream"
        elif not ctx and _physical_continuation(previous, elem, rows, surrounding):
            continuation = "physical_and_semantic"
        if continuation and (not ctx or (ctx["statement"], ctx["scope"]) == (previous["ctx"]["statement"], previous["ctx"]["scope"])):
            ctx = {**previous["ctx"], **(ctx or {})}
            ctx["continuation_method"] = continuation
            inherited = previous["headers"]
        if ctx:
            if _transition_table(rows):
                ctx["transition"] = True
            ctx.update(_unit(local))
            table_id = elem.metadata.get("source_path") or f"p{page}-e{index}"
            found, headers, header_page = _table_facts(rows, grid, elem, ctx, report, table_id, inherited)
            facts.extend(found)
            previous = {"ctx": {**ctx, "header_page": header_page}, "page": page, "headers": headers, "bbox": elem.bbox}
        else:
            previous = None
        lines = []

    observed = defaultdict(list)
    for fact in facts:
        if fact["status"] == "ok":
            key = (fact["statement"], fact["scope"], fact["metric_key"], fact["period"]["start"],
                   fact["period"]["end"], fact["basis"])
            observed[key].append(fact)
    for matches in observed.values():
        if len({(Decimal(f["value"]), f["unit"]) for f in matches}) > 1:
            for f in matches:
                f["status"], f["observed_value"], f["value"] = "ambiguous", f["value"], None

    checks = verify_facts(facts)
    return {"report": report, "facts": facts, "checks": checks,
            "corroborations": _narrative_revenue(elements, facts, report)}


# Deliberately match only dated, reported revenue clauses. The adjacent growth
# phrase cannot cross a sentence, a semicolon or a different metric.
REVENUE_CLAUSE = re.compile(
    r"(?P<year>(?:19|20)\d{2})\s*年\s*[，,]?\s*"
    r"(?P<scope>母公司|公司合并口径|合并口径|公司)?\s*(?:实现|完成)?\s*营业收入\s*[为达]?\s*"
    r"(?P<amount>[0-9][0-9,]*(?:\.\d+)?)\s*(?P<scale>百万元|亿元|万元|千元|元)"
    r"(?:\s*[，,]\s*(?:同比|比上年同期)\s*(?P<direction>增长|增加|上升|减少|下降|降低)\s*"
    r"(?P<percent>\d+(?:\.\d+)?)\s*[%％])?"
)


def _narrative_revenue(elements, facts, report):
    claims = []
    if re.search(r"季报|季度|半年度|半年报", str(report.get("report_type") or report.get("filename") or "")):
        return claims
    for elem in elements:
        if getattr(elem.element_type, "value", elem.element_type) != "text":
            continue
        for m in REVENUE_CLAUSE.finditer(elem.content):
            amount, status, quantum = _amount(m["amount"], {"currency": "CNY", "raw_unit": m["scale"]}, False)
            if status != "ok":
                continue
            year = int(m["year"])
            scope = {"母公司": "parent", "合并口径": "consolidated", "公司合并口径": "consolidated"}.get(m["scope"], "unknown")
            path = elem.metadata.get("source_path")
            evidence = {"page": elem.page_number, "source_path": path, "artifact_id": elem.metadata.get("artifact_id"),
                        "char_start": m.start(), "char_end": m.end(), "granularity": "text_span",
                        "evidence_id": _evidence_id(report, elem, path, m.start(), m.end())}
            claim = {"metric_key": "revenue", "scope": scope, "year": year, "raw_text": m[0],
                     "raw_value": m["amount"], "raw_unit": m["scale"], "value": amount, "unit": "CNY",
                     "multiplier": SCALES[m["scale"]],
                     "quantum": quantum, "evidence": evidence, "comparison_scope": scope if scope != "unknown" else "consolidated",
                     "scope_confirmed": scope != "unknown", "status": "not_applicable", "fact_ids": []}
            if m["percent"]:
                sign = -1 if m["direction"] in {"减少", "下降", "降低"} else 1
                claim["reported_yoy"] = {"value": format(sign * Decimal(m["percent"]), "f"), "unit": "%"}
            matched = [f for f in facts if f["metric_key"] == "revenue" and f["statement"] == "income_statement"
                       and f["scope"] == claim["comparison_scope"] and f.get("basis") == "reported"
                       and (f["period"] or {}).get("year") == year and f["unit"] == claim["unit"] and f["status"] == "ok"]
            if len(matched) == 1:
                diff = Decimal(amount) - Decimal(matched[0]["value"])
                tolerance = Decimal(quantum) / 2
                claim.update(status="pass" if abs(diff) <= tolerance else "fail", fact_ids=[matched[0]["fact_id"]],
                             residual=format(diff, "f"), tolerance=format(tolerance, "f"))
            claims.append(claim)
    return claims


def verify_facts(facts):
    """Audit arithmetic at disclosed precision. Each check lists its input observations."""
    groups = defaultdict(lambda: defaultdict(list))
    for fact in facts:
        if fact["period"]:
            p = fact["period"]
            group = (fact["statement"], fact["scope"], p["start"], p["end"], fact["basis"])
            groups[group][fact["metric_key"]].append(fact)
    checks = []
    equations = {"balance_sheet": ("balance_equation", ("total_assets", "total_liabilities", "total_equity")),
                 "cash_flow": ("cash_reconciliation", ("closing_cash", "opening_cash", "net_cash_change"))}
    for (statement, scope, start, end, basis), metrics in groups.items():
        year = int(end[:4])
        period = {"year": year, "start": start, "end": end, "kind": "instant" if start is None else "duration"}
        if statement in equations:
            rule, keys = equations[statement]
            checks.append(_check(rule, period, scope, [metrics.get(k, []) for k in keys], False, basis))
        elif statement == "summary" and "revenue_yoy" in metrics:
            prior_start = str(int(start[:4]) - 1) + start[4:] if start else None
            prior_end = str(year - 1) + end[4:]
            prior = groups.get((statement, scope, prior_start, prior_end, basis), {})
            checks.append(_check("revenue_yoy", period, scope, [metrics["revenue_yoy"], metrics.get("revenue", []),
                                                              prior.get("revenue", [])], True, basis))
        if statement == "income_statement" and scope == "consolidated" and "revenue" in metrics:
            # Compare the two printed disclosures. An unlabeled summary retains
            # its own scope; a disagreement flags review without reclassifying it.
            summary = groups.get(("summary", "consolidated", start, end, basis)) or groups.get(("summary", "unknown", start, end, basis))
            if summary and "revenue" in summary:
                cells = metrics["revenue"] + summary["revenue"]
                result = {"rule": "revenue_summary_agreement", "scope": scope, "year": year, "period": period, "basis": basis,
                          "inputs": [f["fact_id"] for f in cells], "status": "not_applicable"}
                if len(cells) == 2 and all(f["status"] == "ok" for f in cells) and cells[0]["unit"] == cells[1]["unit"]:
                    diff = Decimal(cells[0]["value"]) - Decimal(cells[1]["value"])
                    tolerance = sum(Decimal(f["quantum"]) / 2 for f in cells)
                    result.update(status="pass" if abs(diff) <= tolerance else "fail",
                                  residual=format(diff, "f"), tolerance=format(tolerance, "f"))
                checks.append(result)
    return checks


def _check(rule, period, scope, cells, percent, basis):
    inputs = [f["fact_id"] for matches in cells for f in matches]
    out = {"rule": rule, "scope": scope, "year": period["year"], "period": period,
           "basis": basis, "inputs": inputs, "status": "not_applicable"}
    if any(len(matches) != 1 or matches[0]["status"] != "ok" for matches in cells):
        return out
    a, b, c = (matches[0] for matches in cells)
    if not (b["unit"] == c["unit"] and (percent or a["unit"] == b["unit"])):
        return out
    periods = [f["period"] for f in (a, b, c)]
    if percent:
        if b["period"] != a["period"] or c["period"]["end"][4:] != a["period"]["end"][4:]:
            return out
    elif any(p != periods[0] for p in periods[1:]):
        return out
    av, bv, cv = (Decimal(f["value"]) for f in (a, b, c))
    if percent and cv <= 0:
        return out
    expected = (bv / cv - 1) * 100 if percent else bv + cv
    tolerance = Decimal(a["quantum"]) / 2 if percent else sum(Decimal(f["quantum"]) / 2 for f in (a, b, c))
    diff = av - expected
    return {**out, "status": "pass" if abs(diff) <= tolerance else "fail", "residual": format(diff, "f"),
            "tolerance": format(tolerance, "f")}
