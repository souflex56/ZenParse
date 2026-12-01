"""Version 2 proposal. Score one document and one arm against independent cell mappings."""
from collections import Counter, defaultdict

from bench.readers import compact, parse_number


def slot(record, start, end):
    return (record.get("statement"), record.get("scope"), record.get("metric_key"),
            start, end, record.get("basis", "reported"))


def address(value):
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    page, table, row, col = value
    if (type(page) is int and page > 0 and isinstance(table, str) and table
            and type(row) is int and row >= 0 and type(col) is int and col >= 0):
        return page, table, row, col
    return None


def claim_address(fact):
    e = fact.get("evidence") or {}
    return address([e.get(k) for k in ("page", "table_id", "row", "col")])


def checked_mappings(anchors, tables, refs):
    """Bind each adjudicated PDF-to-grid mapping to literal cells before scoring."""
    by_slot = defaultdict(dict)
    owner = {}
    for anchor in anchors:
        key = tuple(anchor["slot"])
        ref = refs.get(key)
        if not ref or ref["expected"] != "present":
            raise ValueError(f"Anchor outside positive panel: {key}")
        if anchor.get("state") == "unrecoverable":
            if key in by_slot:
                raise ValueError(f"Conflicting mapping decisions: {key}")
            by_slot[key] = {}
            continue
        cell = address(anchor["cell"])
        headers = [address(x) for x in (anchor.get("header_cells") or [anchor.get("header_cell")])]
        if not cell or not all(headers) or cell[0] != ref["evidence"]["page"]:
            raise ValueError(f"Invalid anchor for {key}")
        if "header_page" in ref["evidence"] and headers[0][0] != ref["evidence"]["header_page"]:
            raise ValueError(f"Anchor disagrees with reviewed header page: {key}")

        def read(loc):
            page, table, row, col = loc
            try:
                return compact(tables[page, table]["rows"][row][col])
            except (IndexError, KeyError) as error:
                raise ValueError(f"Missing source cell {loc}") from error

        # Explicit header cells permit reviewed tiers and continuation relations.
        # Column positions can shift across physical tables. The mapping binds both.
        for loc in headers:
            if loc[0] > cell[0] or (loc[:2] == cell[:2] and (loc[3] != cell[3] or loc[2] >= cell[2])):
                raise ValueError(f"Invalid header relationship: {loc}, {cell}")
        quoted = (read((*cell[:3], 0)), read(cell), "".join(read(loc) for loc in headers))
        if (not all(quoted) or quoted != tuple(compact(anchor[k]) for k in ("raw_subject", "raw_value", "header"))
                or quoted[1] != compact(ref["raw_value"])):
            raise ValueError(f"Reviewed transcription differs from source at {cell}")
        if cell in owner or (key in by_slot and not by_slot[key]):
            raise ValueError(f"Conflicting or duplicate mapping at {cell}")
        owner[cell] = key
        grid = tables[cell[:2]]
        path = (grid.get("cell_paths") or {}).get(f"{cell[2]},{cell[3]}")
        by_slot[key][cell] = (quoted, headers[0][0], path)
    return by_slot, owner


def citation_error(fact, mappings):
    loc = claim_address(fact)
    if loc not in mappings:
        return "wrong_cell"
    quoted, header_page, path = mappings[loc]
    e = fact.get("evidence") or {}
    for name, actual, expected in zip(("raw_subject", "raw_value", "header"),
                                      (fact.get("raw_subject"), fact.get("raw_value"), e.get("header")), quoted):
        if compact(actual) != expected:
            return name
    reported_page = e.get("header_page", loc[0])
    if type(reported_page) is not int or reported_page != header_page:
        return "header_page"
    if e.get("source_path") is not None and e["source_path"] != path:
        return "source_path"
    return None


def classify(claims, ref):
    if ref["expected"] == "absent":
        return "overclaim" if claims else "tn"
    if not claims:
        return "missing"
    signatures = {(parse_number(f.get("value")), f.get("unit")) for f in claims}
    if len(signatures) > 1:
        return "conflict"
    amount, unit = signatures.pop()
    if amount != parse_number(ref["value"]):
        return "value"
    return "tp" if unit == ref["unit"] else "unit"


def metrics(rows, layer):
    outcomes = Counter(r[layer] for r in rows)
    tp, tn = outcomes["tp"], outcomes["tn"]
    wrong = sum(outcomes[k] for k in ("value", "conflict", "unit", "evidence"))
    fp = wrong + outcomes["overclaim"] + outcomes["misfiled"]
    fn = wrong + outcomes["missing"]
    denominator = 2 * tp + fp + fn
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, f1=2 * tp / denominator if denominator else None,
                precision=tp / (tp + fp) if tp + fp else None,
                recall=tp / (tp + fn) if tp + fn else None, outcomes=dict(outcomes))


def assess_document(refs, facts, grids, anchors):
    documents = {(r["doc_id"], r["pdf_sha256"]) for r in refs}
    if len(documents) != 1:
        raise ValueError("Expected exactly one PDF and document")
    doc, digest = documents.pop()
    targets = {}
    for ref in refs:
        key = slot(ref, ref.get("period_start"), ref["period_end"])
        if key in targets or ref["expected"] not in ("present", "absent", None):
            raise ValueError(f"Duplicate or invalid reference: {key}")
        if ref["expected"] == "present" and (parse_number(ref["value"]) is None or not ref.get("unit")):
            raise ValueError(f"Invalid reference amount or unit: {key}")
        targets[key] = ref
    tables = {(g["page"], g["table_id"]): g for g in grids}
    if len(tables) != len(grids):
        raise ValueError("Duplicate source table address")
    mappings, owner = checked_mappings(anchors, tables, targets)

    emitted = defaultdict(list)
    for fact in facts:
        if "doc_id" in fact and fact["doc_id"] not in (doc, digest):
            raise ValueError("Claim belongs to another document")
        if fact.get("status") == "ok":
            period = fact.get("period") or {}
            key = slot(fact, period.get("start"), period.get("end"))
            emitted[key].append(fact)

    rows = []
    for key, ref in targets.items():
        claims = emitted.pop(key, [])
        row = dict(slot=key, expected=ref["expected"], answers=len(claims), citation_errors=[])
        rows.append(row)
        if ref["expected"] is None:
            row.update(fact="unresolved", grounded="unresolved", citation="unresolved")
            continue
        result = classify(claims, ref)
        row.update(fact=result, grounded=result, citation="not_applicable")
        if ref["expected"] == "absent":
            continue
        if key not in mappings:
            row.update(grounded="evidence_unreviewed", citation="evidence_unreviewed")
            continue
        errors = [citation_error(f, mappings[key]) for f in claims]
        row["citation_errors"] = [dict(index=i, reason=e) for i, e in enumerate(errors) if e]
        if claims:
            row["citation"] = "unsupported" if any(errors) else "supported"
            if result == "tp" and any(errors):
                row["grounded"] = "evidence"
        else:
            row["citation"] = "unanswered"

    # Only a claim pointing to the reviewed cell of a different slot establishes
    # a misfiled off-panel assertion. Legitimate other facts are common in a full filing.
    for key, claims in emitted.items():
        wrong = any(claim_address(f) in owner for f in claims)
        result = "misfiled" if wrong else "outside_panel"
        rows.append(dict(slot=key, expected=None, answers=len(claims), fact="outside_panel",
                         grounded=result, citation="outside_panel", citation_errors=[]))

    supported = sum(row["citation"] == "supported" for row in rows)
    answered_reviewed = supported + sum(row["citation"] == "unsupported" for row in rows)
    correct_reviewed = [r for r in rows if r["fact"] == "tp" and r["citation"] != "evidence_unreviewed"]
    both = sum(r["grounded"] == "tp" for r in correct_reviewed)
    return {"version": 2, "document": doc, "pdf_sha256": digest,
            "fact": metrics(rows, "fact"), "grounded": metrics(rows, "grounded"),
            "citation": {"supported": supported, "answered_reviewed": answered_reviewed,
                         "reviewed_positives": len(mappings), "positives": sum(r["expected"] == "present" for r in refs),
                         "fact_correct_reviewed": len(correct_reviewed),
                         "fidelity_on_answered": supported / answered_reviewed if answered_reviewed else None,
                         "fidelity_on_correct": both / len(correct_reviewed) if correct_reviewed else None},
            "rows": rows}
