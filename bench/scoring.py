"""Paired slot-level factual and source-evidence scoring, grouped by issuer."""
from collections import Counter, defaultdict
import random
import re
import unicodedata

from .readers import compact, literal_label, parse_number


def num(value):
    return parse_number(value)


def normal_label(value):
    text = literal_label(unicodedata.normalize("NFKC", str(value or "")))
    return re.sub(r"\((?:或股东权益|(?:净?亏损|亏损总额|损失).*?)\)", "", text)


def same_row(reference, label):
    candidate = normal_label(label)
    expected = normal_label(reference.get("label"))
    return bool(expected) and candidate == expected


PRINTED_PERIOD = re.compile(r"(?:19|20)\d{2}(?:年(?:\d{1,2}月\d{1,2}日|度|末|初)?|[./-]\d{1,2}[./-]\d{1,2})?"
                            r"|上年同期(?:发生额)?|(?:本期|上期|本年|上年)(?:发生额|金额|期末|年末)?|期初余额|期末余额|年末余额|年初余额|期初|期末|年末|年初")


def reference_header_matches(reference, header):
    e = reference["evidence"]
    header = compact(header)
    if not header:
        return False
    if e.get("header_cell"):
        return compact(e["header_cell"]) == header
    tokens = PRINTED_PERIOD.findall(compact(e["header"]))
    ordinal = e.get("value_ordinal")
    if isinstance(ordinal, int) and 0 <= ordinal < len(tokens):
        return tokens[ordinal] == header
    # Explicit-year annotations can stand alone without an ordinal. Relative
    # annotations require the independently reviewed column position or header_cell.
    return bool(re.match(r"(?:19|20)\d{2}", header)) and header in tokens and reference["period_end"][:4] in header


def evidence_match(reference, fact, pointers, printed_headers):
    e = fact.get("evidence") or {}
    target = reference["evidence"]
    # The slot already establishes the dated column. Verify printed header,
    # original row/cell text and an address on the source page as separate evidence.
    header = compact(e.get("header"))
    locator = all(isinstance(e.get(k), int) and e[k] >= 0 for k in ("row", "col")) and bool(e.get("table_id"))
    address = (e.get("page"), e.get("table_id"), e.get("row"), e.get("col"),
               normal_label(reference["label"]), num(fact.get("raw_value")))
    own_header = (*address, header) in pointers
    # A physical continuation may put its only printed header on the preceding
    # page. Resolve it using the referee's header page AND actual source column.
    carried_header = ((*address, "") in pointers and e.get("header_page") is not None and
                      e["header_page"] == target.get("header_page") and
                      (e["header_page"], e.get("col"), header) in printed_headers)
    return (e.get("page") == target["page"] and locator and reference_header_matches(reference, header) and
            (own_header or carried_header) and same_row(reference, fact.get("raw_subject")) and
            num(fact.get("raw_value")) == num(reference.get("raw_value")) and
            num(reference.get("raw_value")) is not None)


def assess(refs, facts, cells, page_sizes=None):
    emitted = defaultdict(list)
    source_claims = defaultdict(list)
    for fact in facts:
        period = fact.get("period") or {}
        key = (fact.get("statement"), fact.get("scope"), fact.get("metric_key"),
               period.get("start"), period.get("end"), fact.get("basis", "reported"))
        if fact.get("status") == "ok" and fact.get("value") is not None:
            emitted[key].append(fact)
            evidence = fact.get("evidence") or {}
            source_claims[evidence.get("page"), normal_label(fact.get("raw_subject")), num(fact.get("raw_value"))].append(fact)
    indexed = defaultdict(list)
    pointers = set()
    printed_headers = set()
    for page, row, raw, table, r, c, header in cells:
        pointers.add((page, table, r, c, normal_label(row), num(raw), compact(header)))
        if header:
            printed_headers.add((page, c, compact(header)))
        indexed[page, num(raw)].append(row)
    counts = Counter()
    errors = []
    reference_keys = {(r["statement"], r["scope"], r["metric_key"], r.get("period_start"), r["period_end"],
                       r.get("basis", "reported")) for r in refs}
    penalized = set()
    for ref in refs:
        if ref.get("expected") is None:
            counts["unresolved_reference"] += 1
            continue
        key = (ref["statement"], ref["scope"], ref["metric_key"],
               ref.get("period_start"), ref["period_end"], ref.get("basis", "reported"))
        matches = emitted.get(key, [])
        counts["scorable_slots"] += 1
        if ref["expected"] == "absent":
            counts["negative_slots"] += 1
            counts["negative_overclaims"] += bool(matches)
            counts["fp"] += bool(matches)
            if matches:
                errors.append({"slot": key, "error": "claimed_absent", "claims": matches})
            continue
        counts["positive_slots"] += 1
        e = ref["evidence"]
        linked = source_claims[e["page"], normal_label(ref["label"]), num(ref["raw_value"])]
        for wrong in linked:
            period = wrong.get("period") or {}
            wrong_key = (wrong.get("statement"), wrong.get("scope"), wrong.get("metric_key"),
                         period.get("start"), period.get("end"), wrong.get("basis", "reported"))
            # Count an affirmative claim tied to this source but filed under an unevaluated
            # period/scope. An evaluated wrong slot is already charged in its own iteration.
            if wrong_key not in reference_keys and wrong_key not in penalized and evidence_match(ref, wrong, pointers, printed_headers):
                penalized.add(wrong_key)
                counts["fp"] += 1
                counts["misfiled_claims"] += 1
                errors.append({"slot": wrong_key, "error": "misfiled", "claims": [wrong]})
        # Component scores include wrong period links, even though these cannot fill the target slot.
        counts["linked_slots"] += bool(linked)
        periods = {((f.get("period") or {}).get("start"), (f.get("period") or {}).get("end")) for f in linked}
        counts["linked_period_exact"] += periods == {(ref.get("period_start"), ref["period_end"])}
        counts["linked_scope_exact"] += {f.get("scope") for f in linked} == {ref["scope"]}
        found = any(same_row(ref, x) for x in indexed[e["page"], num(ref["raw_value"])])
        counts["source_cell_recovered"] += found
        counts["answered"] += bool(matches)
        signatures = {(num(f["value"]), f.get("unit")) for f in matches}
        consistent = len(signatures) == 1
        counts["conflicts"] += len(signatures) > 1
        amount_ok = consistent and num(matches[0]["value"]) == num(ref["value"])
        unit_ok = consistent and matches[0].get("unit") == ref["unit"]
        source_ok = any(evidence_match(ref, f, pointers, printed_headers) for f in matches)
        if e.get("bbox") and page_sizes and e["page"] in page_sizes:
            counts["reference_token_boxes"] += 1
            width, height = page_sizes[e["page"]]
            tx0, ty0, tx1, ty1 = e["bbox"]
            # A reported physical cell must contain the center of the gold printed token.
            # Table-box-only evidence is excluded even when it covers the token.
            cx, cy = (tx0 + tx1) / (2*width), (ty0 + ty1) / (2*height)
            for fact in matches:
                locator = fact.get("evidence") or {}
                if locator.get("granularity") != "cell" or not evidence_match(ref, fact, pointers, printed_headers):
                    continue
                box = locator.get("bbox") or []
                if len(box) == 4 and locator.get("bbox_space") == "normalized_top_left":
                    counts["physical_cell_returned"] += 1
                    counts["physical_cell_contains_token"] += box[0] <= cx <= box[2] and box[1] <= cy <= box[3]
                    break
        counts["numerical_exact"] += amount_ok
        counts["unit_exact"] += unit_ok
        counts["correct_page"] += any((f.get("evidence") or {}).get("page") == e["page"] for f in matches)
        counts["logical_cell_evidence"] += source_ok
        correct = bool(amount_ok and unit_ok and source_ok)
        counts["tp"] += correct
        counts["fn"] += not correct
        counts["fp"] += bool(matches) and not correct
        if not correct:
            why = ("missing" if not matches else "conflict" if not consistent else "value" if not amount_ok
                   else "unit" if not unit_ok else "evidence")
            errors.append({"slot": key, "error": why, "claims": matches})
    return counts, errors


def rates(counts):
    def ratio(a, b):
        return a / b if b else None

    tp, fp, fn = [counts.get(k, 0) for k in ("tp", "fp", "fn")]
    n = counts.get("positive_slots", 0)
    return {**counts, "precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn),
            "strict_f1": ratio(2 * tp, 2 * tp + fp + fn),
            "source_cell_recovery": ratio(counts.get("source_cell_recovered", 0), n),
            "period_accuracy_on_linked": ratio(counts.get("linked_period_exact", 0), counts.get("linked_slots", 0)),
            "scope_accuracy_on_linked": ratio(counts.get("linked_scope_exact", 0), counts.get("linked_slots", 0)),
            "amount_accuracy_on_positive_slots": ratio(counts.get("numerical_exact", 0), n),
            "unit_accuracy_on_positive_slots": ratio(counts.get("unit_exact", 0), n),
            "logical_evidence_rate": ratio(counts.get("logical_cell_evidence", 0), n),
            "physical_cell_coverage": ratio(counts.get("physical_cell_returned", 0), counts.get("reference_token_boxes", 0)),
            "answer_coverage": ratio(counts.get("answered", 0), n),
            "negative_overclaim_rate": ratio(counts.get("negative_overclaims", 0), counts.get("negative_slots", 0))}


def paired_bootstrap(per_issuer, baseline, system, samples=2000, seed=20261128):
    rng = random.Random(seed)
    if any(baseline not in v or system not in v for v in per_issuer.values()):
        return None
    companies = sorted(k for k,v in per_issuer.items() if v[baseline].get("scorable_slots", 0)
                       and v[system].get("scorable_slots", 0))
    if len(companies) < 2:
        return None
    deltas = []
    for _ in range(samples):
        draw = rng.choices(companies, k=len(companies))
        result = []
        for arm in (baseline, system):
            pooled = sum((Counter(per_issuer[k][arm]) for k in draw), Counter())
            result.append(rates(pooled)["strict_f1"])
        if None not in result:
            deltas.append(result[1] - result[0])
    if not deltas:
        return None
    deltas.sort()
    return {"seed": seed, "resamples": samples, "issuer_count": len(companies),
            "delta_f1_ci95": [deltas[int((len(deltas)-1)*p)] for p in (.025, .975)]}
