"""Audit archived five-domain means and replay the context multipliers."""

from pathlib import Path
import csv, statistics, collections
from owod.calibrate import factor


def read(name):
    with (Path(__file__).parent / "results" / name).open() as f:
        return list(csv.DictReader(f))


def main():
    rows = read("metrics.csv")
    for b, p, expected in [
        ("L14", "nms", 29.55),
        ("L14", "Q15", 28.75),
        ("B16", "nms", 14.06),
        ("B16", "Q15", 14.38),
    ]:
        subset = [r for r in rows if r["backbone"] == b and r["pool"] == p]
        assert len(subset) == len(set(r["domain"] for r in subset)) == 5
        vals = {
            key: round(statistics.mean(float(r[key]) for r in subset), 2)
            for key in ["local_U", "dual_U", "K", "PK", "CK"]
        }
        print(b, p, vals)
        assert vals["dual_U"] == expected
    counts = collections.Counter()
    for r in read("verdicts.csv"):
        z, pk, pb = [float(r[k]) for k in ["z", "p_known", "p_background"]]
        m = factor(r["domain"], z, (pk, pb))
        assert 0 < m <= 1
        counts[r["backbone"]] += 1
    print("Union cards:", dict(counts))
    assert counts == {"L14": 4288, "B16": 5219}


if __name__ == "__main__":
    main()
