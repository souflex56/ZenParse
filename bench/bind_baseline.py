"""Bind outputs of the frozen repository runner to the exact source, config and input bytes."""
import argparse
from datetime import datetime
import hashlib
from io import BytesIO
from pathlib import Path
import subprocess
from zipfile import ZipFile

from .common import ROOT, documents, read_json, sha256, write_json

LEGACY_COMMIT = "f7c4b34c93247b549460a7b755a17810fa64abd1"


def observed_run(data):
    observed = {}
    current = None
    for line in data.decode("utf8", errors="replace").splitlines():
        if "Step 1: 解析 PDF - " in line:
            current = Path(line.split("Step 1: 解析 PDF - ", 1)[1].strip()).name
            observed[current] = {"started": line[:23], "doclayout_yolo_failed": False, "pdfplumber_tables": False}
        if current is None:
            continue
        state = observed[current]
        if "DocLayout-YOLO 提取失败" in line:
            state.update(doclayout_yolo_failed=True, fallback_error=line.split("DocLayout-YOLO 提取失败", 1)[1].strip(" :：\n"))
        if "使用pdfplumber提取表格" in line:
            state["pdfplumber_tables"] = True
        if line[:4].isdigit() and len(line) > 23 and line[23] == " ":
            try:
                state["observed_log_span_seconds"] = (datetime.fromisoformat(line[:23]) -
                                                      datetime.fromisoformat(state["started"])).total_seconds()
            except ValueError:
                continue
    return observed


def bind(manifest, checkout, partial=False, run_log=None):
    checkout = Path(checkout).resolve()
    archive = subprocess.run(["git", "archive", "--format=zip", LEGACY_COMMIT, "zenparse", "runner.py", "config.yaml"],
                             cwd=ROOT, check=True, capture_output=True).stdout
    with ZipFile(BytesIO(archive)) as code:
        files = [name for name in code.namelist() if not name.endswith("/")]
        for name in files:
            if (checkout/name).read_bytes() != code.read(name):
                raise ValueError(f"Unpinned baseline component {name}")
        if {str(p.relative_to(checkout)) for p in (checkout/"zenparse").rglob("*.py")} != {n for n in files if n.startswith("zenparse/") and n.endswith(".py")}:
            raise ValueError("Unexpected baseline Python sources")
    rows = []
    raw_log = Path(run_log).read_bytes() if run_log else b""
    telemetry = observed_run(raw_log)
    for doc in documents(manifest):
        path = (ROOT / doc["pdf"]).resolve()
        artifact = checkout / "output" / f"{path.stem}_chunks.json"
        if not artifact.is_file() and partial:
            continue
        data = read_json(artifact)
        path_hash = hashlib.md5(str(path).encode()).hexdigest()  # legacy source catalog's path identity
        if not any(s.get("display_name") == path.name and s.get("absolute_path_hash") == path_hash
                   for s in data["sources"].values()):
            raise ValueError(f"Baseline source catalog differs for {doc['doc_id']}")
        rows.append({"doc_id": doc["doc_id"], "pdf_sha256": doc["pdf_sha256"], "chunks": artifact.name,
                     "chunks_sha256": sha256(artifact), "execution": telemetry.get(path.name)})
    return {"kind": "fresh_repository_baseline", "commit": LEGACY_COMMIT,
            "config_sha256": sha256(checkout/"config.yaml"), "run_log_prefix_sha256": hashlib.sha256(raw_log).hexdigest() if raw_log else None,
            "run_log_bytes": len(raw_log),
            "documents": rows}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest"); p.add_argument("checkout"); p.add_argument("output")
    p.add_argument("--partial", action="store_true", help="Bind completed documents of an ongoing diagnostic run")
    p.add_argument("--run-log", help="Capture actual fallback behavior and observed span per document")
    a = p.parse_args()
    write_json(a.output, bind(a.manifest, a.checkout, a.partial, a.run_log))
