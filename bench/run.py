"""Compare current chunks, literal MinerU tables and financial reading of the exact same cache."""
import argparse
from collections import Counter, defaultdict
import io
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
from time import perf_counter
from zipfile import ZipFile

from .bind_baseline import LEGACY_COMMIT
from .check_boxes import candidate_status
from .common import ROOT, documents, read_json, sha256, write_json
from .protocol import fingerprint, read_refs
from .readers import MINERU_VERSION, chunk_grids, element_grids, read_grids
from .scoring import assess, paired_bootstrap, rates

ARMS = ("current", "mineru", "zen")


def frozen_legacy_parents(path, config):
    archive = subprocess.run(
        ["git", "archive", "--format=zip", LEGACY_COMMIT, "zenparse", "config.yaml"],
        cwd=ROOT, check=True, capture_output=True,
    ).stdout
    with tempfile.TemporaryDirectory() as tmp:
        with ZipFile(io.BytesIO(archive)) as repo:
            repo.extractall(tmp)
        target = Path(tmp) / "parents.json"
        program = ("from zenparse.pipeline import ZenPipeline\n"
                   "import json, sys\n"
                   "parents = ZenPipeline(sys.argv[2]).process(sys.argv[1])[0]\n"
                   "with open(sys.argv[3], 'w') as out: json.dump([p.to_dict() for p in parents], out)")
        subprocess.run([sys.executable, "-c", program, str(path), str(config), str(target)],
                       cwd=tmp, check=True)
        return json.loads(target.read_text())


def execute(manifest, labels, lockfile, output, *, cache_dir=None, snapshots=None, dev_manifest=None,
            config=None, tier="standard", arms=ARMS, legacy_dir=None, algorithm_lock=None):
    lock = read_json(lockfile)
    actual = fingerprint(manifest, labels, diagnostic=lock["diagnostic"], dev_manifest=dev_manifest,
                         config=config, cache_dir=cache_dir, tier=tier, snapshots=snapshots, algorithm_lock=algorithm_lock)
    if actual != lock:
        raise ValueError("Frozen code, configuration, panel or input cache has changed")
    if not lock["diagnostic"] and set(arms) != set(ARMS):
        raise ValueError("Formal comparisons require all three arms")
    docs = documents(manifest)
    refs = read_refs(labels, docs, lock["diagnostic"])
    by_id = defaultdict(list)
    for row in refs:
        by_id[row["doc_id"]].append(row)
    binding = read_json(snapshots) if snapshots else {}
    historical = {d["doc_id"]: d for d in binding.get("documents", [])}
    result = {"label_status": "machine_or_partial_reference_diagnostic" if lock["diagnostic"] else "human_reviewed",
              "lock_sha256": sha256(lockfile), "runtime": platform.platform(), "documents": {},
              "arms_requested": list(arms)}
    result["python"] = platform.python_version()
    result["packages"] = {}
    for package in ("PyMuPDF", "pdfplumber"):
        try:
            result["packages"][package] = version(package)
        except PackageNotFoundError:
            result["packages"][package] = None
    by_issuer, totals = defaultdict(dict), defaultdict(Counter)
    run_counts = Counter()
    for doc in docs:
        doc_id, pdf_hash, path = doc["doc_id"], doc["pdf_sha256"], ROOT / doc["pdf"]
        import fitz
        ref_status = Counter()
        with fitz.open(path) as pdf:
            pages = {r["evidence"]["page"] for r in by_id[doc_id] if r.get("evidence")}
            page_sizes = {p: (pdf[p-1].rect.width, pdf[p-1].rect.height) for p in pages}
            for r in by_id[doc_id]:
                if lock["diagnostic"] and r.get("review_state") == "machine_candidate":
                    status = candidate_status(pdf[r["evidence"]["page"] - 1], r)
                    ref_status[status] += 1
                    if status != "exact_token":
                        r["expected"] = None
                else:
                    ref_status[r.get("review_state", "unknown")] += 1
        info = result["documents"][doc_id] = {"issuer": doc["issuer"], "pdf_sha256": pdf_hash,
                                             "reference_status": dict(ref_status), "arms": {}}
        arm_info = info["arms"]

        def record(name, facts, cells, elapsed, checks=()):
            counts, errors = assess(by_id[doc_id], facts, cells, page_sizes)
            run_counts[name] += 1
            by_issuer[doc["issuer"]].setdefault(name, Counter()).update(counts)
            totals[name].update(counts)
            arm_info[name] = {"status": "ok", "wall_seconds": elapsed,
                              "cost_currency": None, "counts": dict(counts), "errors": errors,
                              "check_counts": dict(Counter(x["status"] for x in checks))}
            if name == "zen":
                passed = {i for x in checks if x["status"] == "pass" for i in x["inputs"]}
                failed = {i for x in checks if x["status"] == "fail" for i in x["inputs"]}
                valid = {f["fact_id"] for f in facts if f.get("status") == "ok"}
                arm_info[name]["verification"] = {
                    "ok_observations": len(valid), "observations_with_decided_checks": len(valid & (passed | failed)),
                    "verified_fact_rate": len(valid & (passed - failed)) / len(valid) if valid else None,
                    "rules": dict(Counter(f"{x['rule']}/{x['status']}" for x in checks))}

        if "current" in arms:
            start = perf_counter()
            try:
                if snapshots:
                    src = historical[doc_id]
                    base = (Path(legacy_dir or snapshots).resolve() if legacy_dir else Path(snapshots).resolve().parent)
                    if binding.get("kind") != "fresh_repository_baseline":
                        base = ROOT
                    chunk_path = base / src["chunks"]
                    if src["pdf_sha256"] != pdf_hash or sha256(chunk_path) != src["chunks_sha256"]:
                        raise ValueError("Snapshot binding mismatch")
                    parents = read_json(chunk_path)["parents"]
                    info["legacy_source"] = {"kind": binding.get("kind", "historical_snapshot"),
                                             "commit": binding.get("commit"), "sha256": src["chunks_sha256"],
                                             "execution": src.get("execution")}
                else:
                    parents = frozen_legacy_parents(path, Path(config or ROOT/"config.yaml").resolve())
                    info["legacy_source"] = {"kind": "fresh_repository_baseline", "commit": LEGACY_COMMIT}
                facts, cells = read_grids(chunk_grids(parents))
                record("current", facts, cells, perf_counter() - start)
            except (OSError, ImportError, RuntimeError, KeyError, subprocess.CalledProcessError) as error:
                arm_info["current"] = {"status": "backend_failure", "error": str(error)}
        paired = set(arms).intersection(("mineru", "zen"))
        if paired:
            cache = Path(cache_dir or ".") / f"{pdf_hash}.mineru-{MINERU_VERSION}.{tier}.json"
            if not lock["cache_sha256"][doc_id]:
                for arm in sorted(paired):
                    arm_info[arm] = {"status": "missing_full_report_cache"}
            else:
                from zenparse.data.mineru_backend import load_mineru_cache, parse_mineru
                from zenparse.data.financial_facts import extract_financial_report
                from zenparse.data.report_identity import report_identity
                start = perf_counter()
                meta, payload = load_mineru_cache(path, cache, tier=tier)
                elements = parse_mineru(payload)
                runtime = read_json(cache).get("runtime") or {}
                info["shared_cache"] = {**meta, "runtime": runtime, "file_sha256": lock["cache_sha256"][doc_id],
                                        "replay_seconds": perf_counter() - start, "cold_parse_seconds": runtime.get("cold_seconds", runtime.get("cold_seconds_approx"))}
                start = perf_counter()
                facts, cells = read_grids(element_grids(elements))
                if "mineru" in paired:
                    record("mineru", facts, cells, perf_counter() - start)
                if "zen" in paired:
                    start = perf_counter()
                    identity = report_identity(path, elements, pdf_hash)
                    report = extract_financial_report(elements, identity)
                    record("zen", report["facts"], cells, perf_counter() - start, report["checks"])
    complete = all(run_counts[k] == len(docs) for k in arms)
    scored = {d["issuer"] for d in docs if any(r["expected"] is not None for r in by_id[d["doc_id"]])}
    total_issuers = len({d["issuer"] for d in docs})
    result.update(complete=complete, run_counts=dict(run_counts),
                  legacy_doclayout_failures=sum(bool(((entry.get("legacy_source") or {}).get("execution") or {}).get("doclayout_yolo_failed"))
                                               for entry in result["documents"].values()),
                  issuers_with_scorable_references=len(scored), total_issuers=total_issuers,
                  aggregate={arm: rates(totals[arm]) for arm in arms if run_counts[arm]},
                  eligible_for_formal_interpretation=complete and len(scored) == total_issuers and not lock["diagnostic"])
    result["paired_issuer_bootstrap"] = (paired_bootstrap(by_issuer, "mineru", "zen")
                                         if complete and "mineru" in arms and "zen" in arms else None)
    write_json(output, result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("manifest", "labels", "lockfile", "output"):
        p.add_argument(arg)
    p.add_argument("--cache-dir"); p.add_argument("--snapshots"); p.add_argument("--dev-manifest")
    p.add_argument("--config"); p.add_argument("--tier", default="standard")
    p.add_argument("--algorithm-lock"); p.add_argument("--legacy-dir", help="Directory holding the bound old runner exports")
    p.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    r = execute(**vars(p.parse_args()))
    print(r["label_status"], r["run_counts"], "complete=" + str(r["complete"]))
    raise SystemExit(0 if r["complete"] else 2)


if __name__ == "__main__":
    main()
