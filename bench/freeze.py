"""Freeze algorithms and configuration ahead of holdout scoring, independently of runtime outputs."""
import argparse
from pathlib import Path
from .common import read_json, write_json
from .protocol import algorithm


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output"); p.add_argument("--config")
    args = p.parse_args()
    frozen = algorithm(args.config)
    if Path(args.output).exists() and read_json(args.output) != frozen:
        raise ValueError("Refusing to replace a prior algorithm freeze")
    write_json(args.output, frozen)
