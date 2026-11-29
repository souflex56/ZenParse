"""Freeze a panel and read independently reviewed or explicitly diagnostic references."""
import argparse
import json
from pathlib import Path

from .common import LABELS, ROOT, documents, read_json, sha256, write_json


def slot(row):
    return (row["doc_id"], row["statement"], row["scope"], row["metric_key"],
            row.get("period_start"), row["period_end"], row.get("basis", "reported"))


def read_refs(path, docs, diagnostic=False):
    refs = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    ids = {d["doc_id"]: d for d in docs}
    seen = set()
    for r in refs:
        key = slot(r)
        if key in seen or ids[r["doc_id"]]["pdf_sha256"] != r.get("pdf_sha256"):
            raise ValueError(f"Duplicate slot or wrong PDF hash {key}")
        seen.add(key)
        if not diagnostic:
            reviewers = r.get("reviewers") or []
            hashes = (r.get("review_provenance") or {}).get("submissions") or []
            if (r.get("review_state") != "human_reviewed" or not isinstance(reviewers, list) or
                    not all(isinstance(x, str) and x.strip() for x in reviewers) or
                    len({x.strip().casefold() for x in reviewers}) < 2 or len(set(hashes)) < 2):
                raise ValueError(f"Two independent human reviews required for formal scoring {key}")
        if r.get("expected") not in ("present", "absent"):
            if diagnostic and r.get("review_state") == "unresolved":
                continue
            raise ValueError(f"Unresolved slot {key}")
        e = r.get("evidence") or {}
        if not e.get("page") or (r["expected"] == "present" and
                                 (r.get("value") is None or not r.get("unit") or not e.get("header"))):
            raise ValueError(f"Incomplete reference {key}")
    # Enforce full panel even when diagnostic labels remain unresolved.
    for doc in docs:
        for s, items in LABELS.items():
            for k in items:
                for y in [doc["year"], doc["year"] - 1]:
                    start = None if s == "balance_sheet" else f"{y}-01-01"
                    if (doc["doc_id"], s, "consolidated", k, start, f"{y}-12-31", "reported") not in seen:
                        raise ValueError(f"Missing target slot {doc['doc_id']} {k} {y}")
    return refs


def algorithm(config=None):
    from .bind_baseline import LEGACY_COMMIT
    files = [*sorted((ROOT / "bench").glob("*.py")), *sorted((ROOT / "zenparse").rglob("*.py")),
             ROOT / "runner.py", ROOT / "requirements.txt"]
    files = [p for p in files if p != ROOT/"zenparse/filings.py"]  # independent multi-filing query helper
    return {"version": 1, "config_sha256": sha256(config or ROOT/"config.yaml"),
            "legacy_commit": LEGACY_COMMIT, "source_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in files}}


def fingerprint(manifest, labels, *, diagnostic, dev_manifest=None, config=None,
                cache_dir=None, tier="standard", snapshots=None, algorithm_lock=None):
    docs = documents(manifest)
    panel = read_refs(labels, docs, diagnostic)
    if read_json(manifest).get("split") == "blind":
        if dev_manifest is None:
            raise ValueError("Holdout requires development manifest")
        issuers = {d["issuer"] for d in documents(dev_manifest)}
        if issuers & {d["issuer"] for d in docs}:
            raise ValueError("Issuer leakage between development and holdout")
    snapshot_sha = sha256(snapshots) if snapshots else None
    if snapshots and not diagnostic:
        from .bind_baseline import LEGACY_COMMIT
        binding = read_json(snapshots)
        if (binding.get("kind") != "fresh_repository_baseline" or binding.get("commit") != LEGACY_COMMIT or
                binding.get("config_sha256") != sha256(config or ROOT/"config.yaml") or
                {d["doc_id"] for d in docs} != {d["doc_id"] for d in binding["documents"]}):
            raise ValueError("Formal scoring requires a complete, pinned fresh repository baseline")
    from .readers import MINERU_VERSION
    cache_sha = {}
    for doc in docs:
        cache = Path(cache_dir or ".") / f"{doc['pdf_sha256']}.mineru-{MINERU_VERSION}.{tier}.json"
        cache_sha[doc["doc_id"]] = sha256(cache) if cache_dir and cache.is_file() else None
    if not diagnostic and not all(cache_sha.values()):
        raise ValueError("Formal evaluation requires frozen full-report caches for every PDF")
    frozen = algorithm(config)
    if algorithm_lock and read_json(algorithm_lock) != frozen:
        raise ValueError("The current algorithms/config differ from the prior source freeze")
    if not diagnostic and not algorithm_lock:
        raise ValueError("Formal comparison requires a prior separate algorithm freeze")
    return {"version": 1, "panel_size": len(panel), "diagnostic": diagnostic,
            "manifest_sha256": sha256(manifest), "labels_sha256": sha256(labels),
            "snapshots_sha256": snapshot_sha, "cache_sha256": cache_sha, "tier": tier,
            "dev_manifest_sha256": sha256(dev_manifest) if dev_manifest else None,
            "config_sha256": sha256(config or ROOT/"config.yaml"),
            "source_sha256": frozen["source_sha256"], "algorithm_lock_sha256": sha256(algorithm_lock) if algorithm_lock else None}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest"); p.add_argument("labels"); p.add_argument("lock")
    p.add_argument("--dev-manifest"); p.add_argument("--config"); p.add_argument("--diagnostic", action="store_true")
    p.add_argument("--cache-dir"); p.add_argument("--tier", default="standard"); p.add_argument("--snapshots")
    p.add_argument("--algorithm-lock")
    a = p.parse_args()
    lock = fingerprint(a.manifest, a.labels, diagnostic=a.diagnostic, dev_manifest=a.dev_manifest, config=a.config,
                       cache_dir=a.cache_dir, tier=a.tier, snapshots=a.snapshots, algorithm_lock=a.algorithm_lock)
    if Path(a.lock).exists() and read_json(a.lock) != lock:
        raise ValueError("Refusing to overwrite a different freeze. Use a new run/version.")
    write_json(a.lock, lock)


if __name__ == "__main__":
    main()
