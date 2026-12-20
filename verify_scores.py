"""Recompute saved baseline arithmetic from text-free evidence. No model or notebook."""
import argparse
import csv
import json
import math
import re
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.stats import rankdata, wilcoxon

ROOT = Path(__file__).resolve().parent


def read(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def check(row, tolerance=1e-12, **values):
    for k, v in values.items():
        if not math.isclose(float(row[k]), v, abs_tol=tolerance, rel_tol=0):
            raise ValueError((row, k, v))


def exact(bits, g, k):
    positions = [i for i, bit in enumerate(bits[:k], 1) if bit == "1"]
    h = len(positions)
    def gain(indices):
        return sum(1 / math.log2(i + 1) for i in indices)
    return dict(P=h / k, R=h / g, F1=2 * h / (g + k),
                AP=sum(i / r for i, r in enumerate(positions, 1)) / g,
                RR=1 / positions[0] if positions else 0,
                nDCG=gain(positions) / gain(range(1, min(g, k) + 1)))


def semantic(row, record, thresholds):
    g = int(row["all_count"])
    matrix = np.fromstring(row["cosines"], sep=" ", dtype=np.float32).reshape(-1, g)
    i, j = linear_sum_assignment(-matrix)
    pairs = np.fromstring(row["redundancy_pairs"], sep=" ", dtype=np.float32)
    assert len(pairs) == len(matrix) * (len(matrix) - 1) // 2
    check(record, 2e-6, similarity=matrix[i, j].astype(float).sum()/10,
          redundancy=float(pairs.mean()) if len(pairs) else 0)
    for t in (0.6, 0.7, 0.8):
        result = next(thresholds)
        assert (result["id"], result["method"]) == (row["id"], row["method"])
        eligible = matrix >= t
        matching = maximum_bipartite_matching(csr_matrix(eligible), perm_type="column")
        h = int(np.sum(matching >= 0))
        check(result, threshold=t, hits=h, references=g, P=h/10, R=h/g, F1=2*h/(10+g))
        # Force exactly h real edges by allowing only n-h zero-cost dummy columns.
        cost = np.where(eligible, -matrix.astype(float), np.inf)
        cost = np.column_stack((cost, np.zeros((len(matrix), len(matrix)-h))))
        a, b = linear_sum_assignment(cost)
        check(result, 2e-6, cosine_sum=-cost[a,b].sum())


def statistics(scores):
    by_method = {m: np.array([values[k] for k in sorted(values)]) for m, values in scores.items()}
    draws = np.random.default_rng(42).integers(500, size=(5000, 500))
    def bounds(v):
        low, high = np.percentile(v[draws].mean(axis=1), [2.5, 97.5])
        return dict(low=low, high=high)
    intervals = list(read("results/tables/intervals.csv"))
    assert len(intervals) == 4
    for row in intervals:
        v = by_method[row["method"]]
        check(row, mean=v.mean(), **bounds(v))
    tests = list(read("results/tables/paired.csv"))
    assert len(tests) == 6
    raw = []
    for row in tests:
        d = (by_method[row["first"]] - by_method[row["second"]]).round(12)
        nz = d[d != 0]
        ranks = rankdata(abs(nz))
        p = wilcoxon(nz, method="approx").pvalue if len(nz) else 1
        effect = (ranks[nz>0].sum()-ranks[nz<0].sum())/ranks.sum() if len(nz) else 0
        check(row, delta=d.mean(), p=p, rank_biserial=effect, nonzero=len(nz), **bounds(d))
        raw.append(p)
    floor = 0
    for i, index in enumerate(np.argsort(raw)):
        floor = max(floor, min(1, (len(raw)-i)*raw[index]))
        check(tests[index], Holm=floor)
    print("PASS 4 bootstrap intervals and 6 paired comparisons")


def labels(folder):
    from nltk.stem import PorterStemmer
    from functools import lru_cache
    from restore_predictions import restore
    stem = lru_cache(None)(PorterStemmer().stem)
    def norm(text):
        return " ".join(stem(w) for w in re.findall(r"\w+(?:\+\+|#)?", text.casefold()))
    payload = next(restore(folder))[1]
    docs = {d["id"]: d for d in map(json.loads, (folder/"test.jsonl").read_bytes().splitlines())}
    for r in map(json.loads, payload.splitlines()):
        d = docs[r["id"]]
        body = " " + norm(d["title"]+"\n"+d["abstract"]) + " "
        gold = set(map(norm, d["keyphrases"])) - {""}
        present = {x for x in gold if " "+x+" " in body}
        for m, pairs in r["predictions"].items():
            pred = list(dict.fromkeys(norm(p) for p, _ in pairs if norm(p)))
            for scope, refs in (("all", gold), ("present", present)):
                yield r["id"], m, scope, len(refs), "".join(str(int(x in refs)) for x in pred)


def main(cache):
    if not __debug__:
        raise RuntimeError("Run without -O")
    predicted = labels(cache) if cache else None
    detail = read("results/metrics/documents.csv")
    continuous = read("results/metrics/semantic.csv")
    threshold = read("supplement/matches.csv")
    scores = {}
    count = 0
    seen = set()
    for r in read("evidence/score_inputs.csv"):
        key = r["id"], r["method"]
        assert key not in seen
        seen.add(key)
        for scope in ("all", "present"):
            g = int(r[scope+"_count"])
            bits = r[scope+"_hits"]
            if predicted is not None:
                assert next(predicted) == (*key, scope, g, bits)
            if not g:
                continue
            for k in (5, 10, 15):
                record = next(detail)
                assert (record["id"], record["method"], record["scope"], int(record["k"])) == (*key, scope, k)
                result = exact(bits, g, k)
                check(record, **result)
                count += 1
                if scope == "all" and k == 10:
                    scores.setdefault(key[1], {})[key[0]] = result["F1"]
        record = next(continuous)
        assert (record["id"], record["method"]) == key
        semantic(r, record, threshold)
    assert count == 26919 and len(seen) == 4500
    for stream in (detail, continuous, threshold, predicted):
        if stream is not None:
            assert next(stream, None) is None
    print("PASS 26919 exact, 4500 alignment and redundancy, 13500 threshold rows")
    if cache:
        print("PASS all and present hit masks from recovered predictions and verified Inspec")
    statistics(scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, help="Optional authorized Inspec folder for hit verification")
    main(parser.parse_args().cache)
