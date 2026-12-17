"""Report typical absolute A/A differences from bench.py JSON."""
import json
import sys
from pathlib import Path
from statistics import mean, median


def read(path):
    doc = json.loads(path.read_text())
    (env, run), = doc["measurements"].items()
    identity = (env, run["sysinfo"]["CPU Name"], doc["commit"],
                run["python"], run["numpy"], run["llvmlite"])
    return identity, {c["id"]: c["numba_ns"] for c in run["cases"]}


def error(changes, n):
    blocks = (changes[i:i + n] for i in range(0, len(changes), n))
    return median(abs(mean(block)) for block in blocks)


def report(label, cases):
    print(label, len(cases), *(f"{median(error(c, n) for c in cases):.4%}" for n in (1, 2, 3, 6)))


pooled = []
print("environment CPU cases 1-pair 2-pair 3-pair 6-pair")
for folder in sys.argv[1:]:
    runs = [read(Path(folder) / f"native-{i}-{j}.json") for i in range(6) for j in (0, 1)]
    identity, first = runs[0]
    assert all(key == identity and row.keys() == first.keys() for key, row in runs)
    rows = [row for _, row in runs]
    pairs = list(zip(rows[::2], rows[1::2]))
    cases = [[b[k] / a[k] - 1 for a, b in pairs] for k in first]
    report(" ".join(identity[:2]), cases)
    pooled.extend(cases)
report("pooled", pooled)
