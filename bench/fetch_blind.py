"""Fetch the ten frozen CNINFO filings and verify the PDF bytes before use."""
import hashlib
import os
import tempfile
from pathlib import Path
from urllib.request import urlopen

from .common import ROOT, read_json, sha256


def fetch(doc):
    target = ROOT / doc["pdf"]
    digest = doc["pdf_sha256"]
    if target.is_file() and sha256(target) == digest:
        return
    target.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as output:
        temporary = Path(output.name)
    try:
        observed = hashlib.sha256()
        with urlopen(doc["source_url"], timeout=90) as response, temporary.open("wb") as output:
            for block in iter(lambda: response.read(1024 * 1024), b""):
                observed.update(block)
                output.write(block)
        if observed.hexdigest() != digest:
            raise ValueError(f"Downloaded PDF differs from frozen source: {doc['doc_id']}")
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    for document in read_json(ROOT / "bench/manifests/blind.json")["documents"]:
        fetch(document)
        print(document["doc_id"], document["pdf_sha256"])
