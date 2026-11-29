"""Day-granularity point-in-time queries over serialized annual process_report outputs."""
from datetime import date
from decimal import Decimal
import re

from .data.metrics_accessor import MetricsAccessor

_ANNUAL = {"年度报告", "年报", "annual"}
_IDENTITY = ("doc_id", "company_code", "company_name", "fiscal_year", "report_type",
             "disclosure_date", "version", "metadata_sources")


def _iso_day(value):
    if type(value) is date:
        return value.isoformat()
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        raise ValueError("Expected a disclosure day in YYYY-MM-DD format")
    return date.fromisoformat(value).isoformat()


def metric_as_of(reports, *, company_code, fiscal_year, as_of, metric_key, scope, period=None, basis="reported"):
    """Read a metric from the latest eligible annual filing for this issuer/fiscal year.

    as_of includes all disclosures on that calendar day. period is an economic
    year and may select a comparative column. Missing values in a newer filing
    never fall back to an older filing. Undated annual filings of this issuer
    and fiscal year prevent a definitive version selection.
    """
    if not isinstance(company_code, str) or not re.fullmatch(r"[0-9]{6}", company_code):
        raise ValueError("company_code must be a six-digit security code")
    if scope not in ("consolidated", "parent"):
        raise ValueError("Choose consolidated or parent scope explicitly")
    period = fiscal_year if period is None else period
    if type(fiscal_year) is not int or type(period) is not int or not 1900 <= period <= fiscal_year <= 2099:
        raise ValueError("Expected an economic year no later than the filing fiscal year")
    cutoff = _iso_day(as_of)
    out = {"as_of": cutoff, "company_code": company_code, "fiscal_year": fiscal_year, "period": period,
           "column_role": "report_year" if period == fiscal_year else "comparative",
           "metric_key": metric_key, "scope": scope, "basis": basis, "filing": None, "metric": None}
    eligible = []
    undated = set()
    unknown_type = False
    for document in reports:
        identity = document["report"]
        if identity.get("company_code") != company_code or identity.get("fiscal_year") != fiscal_year:
            continue
        report_type = identity.get("report_type")
        if report_type and report_type not in _ANNUAL:
            continue
        try:
            disclosed = _iso_day(identity.get("disclosure_date"))
        except ValueError:
            disclosed = None
        if disclosed and disclosed > cutoff:
            continue
        if not report_type:
            unknown_type = True
        elif not disclosed:
            undated.add(identity.get("doc_id"))
        else:
            eligible.append((disclosed, document))

    if unknown_type:
        return {**out, "status": "unknown_report_type"}
    # A repeated, undated copy of the exact same PDF adds no version ambiguity.
    dated_ids = {item["report"].get("doc_id") for _, item in eligible}
    if undated - (dated_ids - {None}):
        return {**out, "status": "unknown_disclosure_date"}
    if not eligible:
        return {**out, "status": "no_eligible_filing"}
    latest = max(d for d, _ in eligible)
    selected = [doc for d, doc in eligible if d == latest]
    ids = {doc["report"].get("doc_id") for doc in selected}
    if None in ids or "" in ids:
        return {**out, "status": "unknown_document_id"}
    if len(ids) > 1:
        return {**out, "status": "ambiguous_filing", "disclosure_date": latest, "candidate_doc_ids": sorted(ids)}

    def read(doc):
        identity = {key: doc["report"].get(key) for key in _IDENTITY}
        metric = MetricsAccessor(doc).get_metric(metric_key, period=period, scope=scope, basis=basis)
        evidence_ids = set(metric.get("evidence", []))
        observations = [f for f in doc.get("facts", []) if f["fact_id"] in evidence_ids]
        q = [Decimal(f["quantum"]) for f in observations if f.get("quantum")]
        # Multiple independent observations of the same disclosed amount can
        # support the most precise of their printed representations.
        quantum = min(q) if q and len(q) == len(observations) and metric.get("kind") == "disclosed" else None
        return {**out, "status": metric.get("status", "unknown_metric"), "filing": identity,
                "quantum": format(quantum, "f") if quantum is not None else None, "metric": metric}

    result = read(selected[0])
    if any(read(doc) != result for doc in selected[1:]):
        return {**out, "status": "ambiguous_parse", "candidate_doc_ids": sorted(ids)}
    return result


def compare_disclosures(reports, *, company_code, metric_key, scope, period, left_fiscal_year,
                        right_fiscal_year, as_of, left_as_of=None, left_basis="reported", right_basis="reported"):
    """Compare two disclosures of one economic year. Delta is right minus left.

    Use distinct filing years for a later comparative or use the same filing
    year and distinct cutoffs for revisions. Each side performs its own
    point-in-time selection. A difference alone does not establish its cause.
    """
    cutoff = _iso_day(as_of)
    earlier = cutoff if left_as_of is None else _iso_day(left_as_of)
    if earlier > cutoff:
        raise ValueError("left_as_of must be on or before as_of")
    docs = tuple(reports)
    common = dict(company_code=company_code, metric_key=metric_key, scope=scope, period=period)
    left = metric_as_of(docs, **common, fiscal_year=left_fiscal_year, as_of=earlier, basis=left_basis)
    right = metric_as_of(docs, **common, fiscal_year=right_fiscal_year, as_of=cutoff, basis=right_basis)
    out = {"left": left, "right": right, "delta": None, "delta_unit": None, "rounding_tolerance": None}
    if left["status"] != "ok" or right["status"] != "ok":
        return {**out, "status": "unavailable"}
    a, b = left["metric"], right["metric"]
    if left_fiscal_year != right_fiscal_year:
        relation = "across_annual_filings"
    elif left["filing"]["doc_id"] != right["filing"]["doc_id"]:
        relation = "different_versions"
    else:
        relation = "same_filing"
    out["relationship"] = relation
    if a["unit"] != b["unit"] or a.get("kind") != b.get("kind"):
        return {**out, "status": "incomparable"}
    if a.get("kind") == "proxy" and (a["standard_used"], a["subjects_used"]) != (b["standard_used"], b["subjects_used"]):
        return {**out, "status": "incomparable"}
    delta = Decimal(b["value"]) - Decimal(a["value"])
    change = "equal" if delta == 0 else "different"
    if left["quantum"] and right["quantum"]:
        tolerance = (Decimal(left["quantum"]) + Decimal(right["quantum"])) / 2
        out["rounding_tolerance"] = format(tolerance, "f")
        if delta and abs(delta) <= tolerance:
            change = "within_printed_precision"
    return {**out, "status": "ok", "change": change, "delta": format(delta, "f"),
            "delta_unit": "pp" if a["unit"] == "%" else a["unit"]}
