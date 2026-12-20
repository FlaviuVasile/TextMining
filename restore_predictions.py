"""Verify original prediction bytes in memory with authorized local Inspec inputs."""
import argparse
import csv
import io
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
E = ROOT / "evidence"
FILES = json.loads((E / "PILOT_AFTER.json").read_bytes())["files"]
FILES.update({
    "sota_extension/PILOT_RESULTS.csv": "f60baef5e97ef45b157ea8af4b53cc821a519a1d567b40f6cddc97b306fcf1f6",
    "sota_extension/one_predictions.json": "03d1005dbc4b879a2b764de1ed29d6f38b8c1c93c40de81eb57cb1a81398608b",
    "sota_extension/pilot_predictions.json": "381e8a34d37b3207fafef5751a5f72ba589938b043ae06917d0c29e5a7a8463b",
})
PINS = {
    "dev": "c2d1eea6f2ed5db76d6977787a390b2529fd15e8448317451a00105c2013e6eb",
    "test": "71f67443d6b71970b21f3adbb3464b31829c863c90e6f5fa9e42fa5b81505bae",
}


def dataset(folder, name):
    data = (folder / (name + ".jsonl")).read_bytes()
    if hashlib.sha256(data).hexdigest() != PINS[name]:
        raise ValueError("Wrong Inspec split or revision: " + name)
    return {d["id"]: d for d in map(json.loads, data.splitlines())}


def phrase(doc, codes):
    text = doc["title"] + "\n" + doc["abstract"]
    return " ".join(text[a:b].lower() if flags else text[a:b] for a, b, *flags in codes)


def restore(cache):
    test = dataset(cache, "test")
    rows = json.loads((E / "test_ranks.json").read_bytes())
    for r in rows:
        d = test[r["id"]]
        r["references"] = d["keyphrases"]
        r["present"] = [d["keyphrases"][i] for i in r.pop("present")]
        ranks = r.pop("predictions")
        r["predictions"] = {m: [[phrase(d, t), s] for t, s in pairs] for m, pairs in ranks.items()}
    yield "results/predictions/test.jsonl", "".join(json.dumps(r) + "\r\n" for r in rows).encode()
    examples = []
    for r in json.loads((E / "example_ranks.json").read_bytes()):
        d = test[r["id"]]
        refs = d["keyphrases"]
        for v in r["methods"].values():
            for field in ("ranked", "correct", "incorrect"):
                v[field] = [phrase(d, t) for t in v[field]]
            v["missed"] = [refs[i] for i in v["missed"]]
            v["review"] = [[s, phrase(d, t), refs[i]] for s, t, i in v["review"]]
        examples.append(dict(id=r["id"], text=d["title"] + "\n" + d["abstract"], references=refs,
                             absent=[refs[i] for i in r["absent"]], methods=r["methods"]))
    yield "results/predictions/examples.json", json.dumps(examples, indent=2).replace("\n", "\r\n").encode()
    by_id = {r["id"]: r for r in rows}
    out = io.StringIO(newline="")
    writer = csv.writer(out)
    with (E / "cases.csv").open(encoding="utf-8", newline="") as src:
        reader = csv.reader(src)
        writer.writerow(next(reader) + ["example","overlap","neighbor","repeat","hits","predictions","yake_predictions","references"])
        for row, fields in zip(reader, json.loads((E / "case_indexes.json").read_bytes()), strict=True):
            d = by_id[row[1]]
            lookup = d["references"] + [p for m in ("KeyBERT", "YAKE") for p, _ in d["predictions"][m]]
            values = [[lookup[i] for i in fields[0]], [tuple(lookup[i] for i in pair) for pair in fields[1]]]
            values.extend(tuple(lookup[i] for i in seq) for seq in fields[2:4])
            values.extend([lookup[i] for i in seq] for seq in fields[4:])
            writer.writerow(row + values)
    yield "supplement/cases.csv", out.getvalue().encode()
    dev = dataset(cache, "dev")
    for mode in ("one", "pilot"):
        records = json.loads((E / (mode + "_ranks.json")).read_bytes())
        for r in records:
            d = dev[r["id"]]
            for pool in ("native", "shared"):
                for item in r[pool]["items"] + r[pool]["lost"]:
                    item[0] = phrase(d, item[0])
                for v in r[pool]["results"].values():
                    for item in v["ranking"]:
                        item[0] = phrase(d, item[0])
        yield "sota_extension/" + mode + "_predictions.json", json.dumps(records).encode()
    out = io.StringIO(newline="")
    writer = csv.writer(out)
    pilot = {r["id"]: r for r in records}
    with (E / "PILOT_RESULTS.csv").open(encoding="utf-8", newline="") as src:
        reader = csv.reader(src)
        writer.writerow(next(reader) + ["top15"])
        for row in reader:
            ranking = pilot[row[0]][row[1]]["results"][row[2]]["ranking"]
            writer.writerow(row + [json.dumps([p for p, _ in ranking[:15]])])
    yield "sota_extension/PILOT_RESULTS.csv", out.getvalue().encode()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=ROOT / "cache")
    parser.add_argument("--private-output", type=Path, help="Optional NEW directory outside this repository")
    args = parser.parse_args()
    outputs = dict(restore(args.cache))
    for file, payload in outputs.items():
        digest = hashlib.sha256(payload).hexdigest()
        if digest != FILES[file]:
            raise ValueError("SHA-256 mismatch: " + file)
        print("PASS", file, digest)
    if args.private_output:
        target = args.private_output.resolve()
        if target.is_relative_to(ROOT):
            raise ValueError("Choose a private destination outside the checkout")
        target.mkdir(exist_ok=False)
        for file, payload in outputs.items():
            dest = target / file
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("xb") as stream:
                stream.write(payload)
