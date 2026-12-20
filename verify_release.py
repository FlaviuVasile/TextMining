"""Offline distribution checks. Run with CPython 3.11 or later."""
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parent


def require(ok, label):
    if not ok:
        raise ValueError(f"FAIL {label}")


def read(path):
    with (ROOT / path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def group(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    return groups


def compare(detail, aggregate, keys, fields, count):
    groups = group(read(detail), keys)
    for row in read(aggregate):
        key = tuple(row[k] for k in keys)
        values = groups.pop(key)
        expected = count(row)
        require(len(values) == len({x["id"] for x in values}) == expected, key)
        for src, dst in fields.items():
            value = fmean(float(x[src]) for x in values)
            require(math.isclose(float(row[dst]), value, rel_tol=0, abs_tol=1e-12), (key, dst))
    require(not groups, "missing aggregate rows")
    print("PASS", aggregate)


def main():
    lines = (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    for line in lines:
        digest, name = line.split("  ", 1)
        file = (ROOT / name).resolve()
        require(file.is_relative_to(ROOT), name)
        require(hashlib.sha256(file.read_bytes()).hexdigest() == digest, name)
    print("PASS", len(lines), "manifest entries")
    for path in ("keyphrase_extraction.ipynb", "archive/graph_check.ipynb", "archive/replay.ipynb"):
        cells = json.loads((ROOT / path).read_bytes())["cells"]
        require(all(not c.get("outputs") and not c.get("attachments") for c in cells), path)
    compare("results/metrics/documents.csv", "results/metrics/exact.csv",
            ("method", "scope", "k"),
            dict(P="P", R="R", F1="F1", AP="MAP", RR="MRR", nDCG="nDCG"),
            lambda row: 500 if row["scope"] == "all" else 497)
    compare("supplement/matches.csv", "supplement/macro.csv", ("method", "threshold"),
            dict(P="P", R="R", F1="F1"), lambda row: 500)
    pilot = read("sota_extension/pilot_scores.csv")
    require(len(pilot) == 396, "development rows")
    selected = [r for r in pilot if r["k"] == "10" and r["scope"] == "all"]
    groups = group(selected, ("pool", "method"))
    require(len(groups) == 6, "pilot conditions")
    for key, rows in sorted(groups.items()):
        require(len(rows) == len({r["id"] for r in rows}) == 11, key)
        print(*key, "dev F1@10", round(fmean(float(r["F1"]) for r in rows), 6))
    print("PASS development row counts")


if __name__ == "__main__":
    main()
