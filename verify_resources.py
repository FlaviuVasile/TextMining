"""Read-only input checks against the release manifest. Run verify_release.py first."""
import argparse
import csv
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS = ("all-MiniLM-L6-v2", "all-mpnet-base-v2", "paraphrase-MiniLM-L3-v2")


def group(path):
    if path in ("cache/train.jsonl", "cache/dev.jsonl", "cache/test.jsonl"):
        return "dataset"
    if path in ("sota_extension/core.jar", "sota_extension/core-models.jar", "sota_extension/stop.txt"):
        return "pos"
    if path.startswith("sota_extension/bert/"):
        return "bert"
    if path.startswith(tuple("cache/" + n + "/" for n in MODELS)) and not path.endswith((".npy", ".time")):
        return "encoders"
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    counts = {"dataset": 3, "encoders": 33, "bert": 5, "pos": 3}
    parser.add_argument("groups", nargs="+", choices=list(counts))
    args = parser.parse_args()
    errors = 0
    with (ROOT / "FILE_MANIFEST.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for label in sorted(set(args.groups)):
        selected = {r["original_path"]: r["original_sha256"] for r in rows
                    if group(r["original_path"]) == label}
        if len(selected) != counts[label]:
            raise SystemExit(f"Unexpected manifest coverage for {label}")
        passed = 0
        for path, expected in sorted(selected.items()):
            try:
                with (ROOT / path).open("rb") as stream:
                    actual = hashlib.file_digest(stream, "sha256").hexdigest()
            except OSError:
                print("Missing or unreadable", path)
                errors += 1
                continue
            if actual != expected:
                print("Digest differs", path)
                errors += 1
            else:
                passed += 1
        print(label, passed, "/", len(selected))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
