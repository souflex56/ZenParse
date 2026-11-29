"""Replay the saved three-arm financial diagnostics and verify all scored outcomes."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile


RESULTS = Path(__file__).resolve().parent
ROOT = RESULTS.parents[1]
MANIFESTS = ROOT / "bench" / "manifests"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def scored_outcomes(result):
    """Replay time, environment and disk location may differ across machines."""
    fields = ("complete", "run_counts", "eligible_for_formal_interpretation",
              "issuers_with_scorable_references", "aggregate", "paired_issuer_bootstrap")
    summary = {key: result[key] for key in fields}
    summary["documents"] = {
        doc: {
            "reference_status": record["reference_status"],
            "arms": {name: {k: v for k, v in arm.items() if k != "wall_seconds"}
                     for name, arm in record["arms"].items()},
        }
        for doc, record in result["documents"].items()
    }
    return summary


def replay(split, bundle, work):
    cohort = "dev" if split == "dev" else "blind"
    labels = (MANIFESTS / f"{cohort}_candidates.jsonl" if split != "blind_supplemental"
              else ROOT / "bench" / "supplemental" / "blind_panel.jsonl")
    lock = RESULTS / f"{split}_execution_lock.json"
    baseline = RESULTS / f"{cohort}_baseline.json"
    manifest = MANIFESTS / f"{cohort}.json"
    docs = read_json(manifest)["documents"]
    frozen_caches = read_json(lock)["cache_sha256"]
    inputs = {
        f"cache/{d['pdf_sha256']}.mineru-4.2.3.standard.json": frozen_caches[d["doc_id"]]
        for d in docs
    }
    inputs.update({f"legacy/{d['chunks']}": d["chunks_sha256"] for d in read_json(baseline)["documents"]})
    with tarfile.open(bundle, "r:gz") as archive:
        for name, expected in inputs.items():
            dest = work / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(name) as source, dest.open("wb") as out:
                shutil.copyfileobj(source, out)
            if hashlib.sha256(dest.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Input digest mismatch for {name}")

    output = work / f"{split}.json"
    command = [sys.executable, "-m", "bench.run", str(manifest), str(labels), str(lock), str(output),
               "--algorithm-lock", str(RESULTS / "algorithm_lock.json"),
               "--snapshots", str(baseline), "--cache-dir", str(work / "cache"),
               "--legacy-dir", str(work / "legacy")]
    if cohort == "blind":
        subprocess.run([sys.executable, "-m", "bench.fetch_blind"], cwd=ROOT, check=True)
        command.extend(["--dev-manifest", str(MANIFESTS / "dev.json")])
    subprocess.run(command, cwd=ROOT, check=True)
    if scored_outcomes(read_json(output)) != scored_outcomes(read_json(RESULTS / f"{split}_diagnostic.json")):
        raise ValueError(f"{split} replay differs from recorded diagnostics")
    print(f"{split}: all issuer scores, errors and verification checks reproduced", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    splits = ("dev", "blind", "blind_supplemental")
    parser.add_argument("--split", choices=("all", *splits), default="all")
    parser.add_argument("--bundle", type=Path, default=RESULTS / "replay-inputs.tar.gz")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        for split in (splits if args.split == "all" else (args.split,)):
            replay(split, args.bundle, Path(temp))
