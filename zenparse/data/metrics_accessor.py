"""Query disclosed facts or explicitly identified accounting-standard proxies."""
from datetime import date
from decimal import Decimal

from .financial_facts import LABELS
from .models import StandardsProfile
from .standards_mapping import STANDARD_SUBJECT_MAPPING


class MetricsAccessor:
    def __init__(self, report_data, standards_profile=None):
        self.data = report_data.get("financial_report", report_data)
        self.report = self.data.get("report", {})
        self.facts = self.data.get("facts", [])
        self.profile_dict = (standards_profile.to_dict() if isinstance(standards_profile, StandardsProfile)
                             else standards_profile or report_data.get("overview", {}).get("accounting_standards", {}))
        self.mapping = STANDARD_SUBJECT_MAPPING

    def _select(self, metric_key, period, scope, statement, basis, subject=None):
        annual = isinstance(period, int)
        end = f"{period}-12-31" if annual else period

        def matches_period(fact):
            dates = fact.get("period") or {}
            return dates.get("end") == end and (not annual or dates.get("start") in (None, f"{period}-01-01"))

        candidates = [f for f in self.facts if f["metric_key"] == metric_key and f.get("basis", "reported") == basis
                      and (f["statement"] == statement if statement else f["statement"] != "summary")
                      and (subject is None or f["subject"] == subject)]
        matches = [f for f in candidates if f["scope"] == scope and matches_period(f)]
        if not matches:
            matches = [f for f in candidates if (f["status"] == "unknown_period" and f["scope"] == scope)
                       or (f["status"] == "unknown_scope" and matches_period(f))]
        if not matches:
            status = "not_found" if "facts" in self.data else "unavailable"
            return {"status": status, "value": None, "evidence": [], "evidence_ids": [], "source_cells": [], "subjects_used": []}
        first = matches[0]
        signatures = {(Decimal(f["value"]) if f["value"] is not None else None, f["status"], f["unit"], (f["period"] or {}).get("end"),
                       (f["period"] or {}).get("start")) for f in matches}
        status = first["status"] if len(signatures) == 1 else "ambiguous"
        return {"status": status, "value": first["value"] if status == "ok" else None, "unit": first["unit"],
                "subjects_used": list(dict.fromkeys(f["subject"] for f in matches)),
                "evidence": [f["fact_id"] for f in matches],
                "evidence_ids": [f["evidence"]["evidence_id"] for f in matches],
                "source_cells": [{**f["evidence"], "fact_id": f["fact_id"], "raw_value": f["raw_value"],
                                  "raw_subject": f["raw_subject"]} for f in matches]}

    def _revenue_context(self, direct, year, scope, statement, basis):
        prior = self._select("revenue", year - 1, scope, statement, basis)
        direct["prior"] = {"year": year - 1, **prior}
        direct["yoy"] = {"status": "not_applicable", "value": None, "unit": "%"}
        if prior["status"] == "ok" and prior["unit"] == direct["unit"] and Decimal(prior["value"]) > 0:
            current_value, prior_value = Decimal(direct["value"]), Decimal(prior["value"])
            direct["yoy"] = {"status": "ok", "kind": "derived", "unit": "%",
                             "value": format((current_value / prior_value - 1) * 100, "f"),
                             "evidence": direct["evidence"] + prior["evidence"],
                             "evidence_ids": direct["evidence_ids"] + prior["evidence_ids"]}

        checks = self.data.get("checks", [])
        direct["checks"] = [c for c in checks if set(c["inputs"]).intersection(direct["evidence"])]
        direct["corroborations"] = [c for c in self.data.get("corroborations", [])
                                    if set(c["fact_ids"]).intersection(direct["evidence"])]
        # Link a printed percentage only after both reported amounts match the
        # requested scope AND the summary arithmetic passes at printed precision.
        agreements = [c for c in checks if c["rule"] == "revenue_summary_agreement" and c["status"] == "pass"]
        linked = set(direct["evidence"] + prior["evidence"])
        summary_ids = set()
        for c in agreements:
            if linked.intersection(c["inputs"]):
                summary_ids.update(c["inputs"])
        for c in checks:
            if c["rule"] != "revenue_yoy" or c["status"] != "pass" or c["year"] != year:
                continue
            yoy_id, current_id, prior_id = c["inputs"]
            if {current_id, prior_id}.issubset(summary_ids):
                f = next(f for f in self.facts if f["fact_id"] == yoy_id)
                direct["reported_yoy"] = {"kind": "disclosed", "value": f["value"], "unit": f["unit"],
                                          "scope": f["scope"], "fact_id": yoy_id, "evidence": f["evidence"]}
                direct["checks"].append(c)
                break

    def get_metric(self, metric_key, *, period=None, year=None, scope="consolidated", statement=None, basis="reported"):
        """Return an exact decimal string or a status with null value; default to the filing year."""
        if year is not None and period is not None and year != period:
            raise ValueError("year and period disagree")
        year = period if period is not None else year
        year = self.report.get("fiscal_year") if year is None else year
        if isinstance(year, str):
            year = int(year) if year.isdigit() and len(year) == 4 else date.fromisoformat(year).isoformat()
        category = {"lease_liabilities_total": "lease", "contract_liabilities_like": "revenue",
                    "contract_assets_like": "revenue", "rd_expenses": "revenue", "taxes_and_surcharges": "revenue"
                    }.get(metric_key, "financial_instruments")
        flag = self.profile_dict.get(category, "unknown")
        direct = self._select(metric_key, year, scope, statement, basis)
        base = {"metric": metric_key, "scope": scope, "year": int(year[:4]) if isinstance(year, str) else year,
                "period_end": year if isinstance(year, str) else f"{year}-12-31" if year else None,
                "basis": basis, "kind": "disclosed",
                "profile_flag": flag, "standard_used": None, "note": ""}
        defined = {value[0] for value in LABELS.values()}
        if metric_key == "revenue" and isinstance(year, int) and direct["status"] == "ok":
            self._revenue_context(direct, year, scope, statement, basis)
        if metric_key not in self.mapping:
            base_key = metric_key
            for suffix in ("_yoy_pp", "_yoy"):
                if base_key.endswith(suffix):
                    base_key = base_key[:-len(suffix)]
                    break
            if base_key not in defined:
                return {"error": f"Metric '{metric_key}' not defined"}
            return {**base, **direct}
        if metric_key in defined and (direct["evidence"] or metric_key in {"rd_expenses", "taxes_and_surcharges"}):
            return {**base, **direct}

        primary = "old" if flag == "old" else "new"
        base["kind"] = "proxy"
        for standard in (primary, "old" if primary == "new" else "new"):
            subjects = self.mapping[metric_key][standard]
            if not subjects:
                continue
            components = [self._select(LABELS[s][0], year, scope, statement, basis, subject=s) for s in subjects]
            seen = [part for part in components if part["evidence"]]
            if not seen:
                continue
            # Only the legacy 预收 aliases refer to one interchangeable input.
            aliases = metric_key == "contract_liabilities_like" and standard == "old"
            used = [s for part in seen for s in part["subjects_used"]]
            evidence = [ref for part in seen for ref in part["evidence"]]
            out = {**base, "status": "partial", "value": None, "subjects_used": used, "evidence": evidence,
                   "source_cells": [cell for part in seen for cell in part["source_cells"]],
                   "evidence_ids": [ref for part in seen for ref in part["evidence_ids"]],
                   "standard_used": standard if standard == primary else standard + "_fallback",
                   "note": "按准则科目映射计算。跨准则项目可能存在口径差异。"}
            if any(part["status"] == "ambiguous" for part in seen) or (aliases and len(seen) > 1):
                return {**out, "status": "ambiguous"}
            if any(part["status"] == "parse_error" for part in seen):
                return {**out, "status": "parse_error"}
            if (not aliases and len(seen) != len(subjects)) or any(part["status"] != "ok" for part in seen):
                return out
            units = {part["unit"] for part in seen}
            if len(units) != 1:
                return {**out, "status": "ambiguous"}
            if "合同负债" in used:
                out["note"] = "新准则口径：合同负债不含增值税。"
            elif aliases:
                out["note"] = "旧准则口径：预收款项含增值税，跨准则比较需核对税额。"
            total = sum(Decimal(part["value"]) for part in seen)
            return {**out, "status": "ok", "value": format(total, "f"), "unit": units.pop()}
        return {**base, **direct}
