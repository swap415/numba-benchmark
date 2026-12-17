"""Summarize paired bench.py runs of one Numba revision."""

import json
import math
from pathlib import Path
from statistics import fmean, median, stdev


def paired(changes):
    from scipy.stats import norm, t

    n = len(changes)
    threshold = t.isf(norm.sf(3), n - 1) * stdev(changes) / math.sqrt(n)
    return {
        "effect": fmean(changes),
        "threshold": float(threshold),
        "single": median(map(abs, changes)),
    }


def timings(case, reduce):
    samples = case["samples"]
    numpy = reduce(samples["numpy_ns"])
    numba = reduce(samples["numba_ns"])
    return {"NumPy": numpy, "Numba": numba, "Speedup": numpy / numba,
            "Compile": case["compile_ns"]}


def analyze(pairs):
    result = {}
    for method, reduce in (("Fixed best", min), ("Alternating best", min),
                           ("Alternating median", median)):
        changes = {}
        for i, (first, second) in enumerate(pairs):
            a, b = timings(first, reduce), timings(second, reduce)
            if method != "Fixed best" and i % 2:
                a, b = b, a
            for key in a:
                if a[key] and b[key]:
                    changes.setdefault(key, []).append(b[key] / a[key] - 1)
        result[method] = {k: paired(v) for k, v in changes.items() if len(v) == len(pairs)}
    return result


def summarize(directory):
    """Read one job's raw files. Preserve the first native run as the chart point."""
    directory = Path(directory)
    files = list(directory.glob("*.json"))
    rounds, remainder = divmod(len(files), 4)
    if remainder or rounds < 4 or rounds % 2:
        raise ValueError("expected an even number of complete rounds, at least four")
    runs = {}
    for mode in ("native", "shifted"):
        for i in range(rounds):
            for slot in (0, 1):
                path = directory / f"{mode}-{i}-{slot}.json"
                doc = json.loads(path.read_text())
                (env, entry), = doc["measurements"].items()
                ids = [case["id"] for case in entry["cases"]]
                cpu = entry.get("sysinfo", {}).get("CPU Name")
                identity = (
                    doc["commit"], env, cpu, entry["python"], entry["numpy"],
                    entry["numba"], entry["llvmlite"], ids, entry.get("skipped"),
                )
                if not runs:
                    baseline, expected = doc, identity
                if identity != expected or not ids or len(set(ids)) != len(ids):
                    raise ValueError(f"{path}: mismatched revision, CPU, environment or cases")
                if entry.get("layout_seed") != (i if mode == "shifted" else None):
                    raise ValueError(f"{path}: wrong layout seed")
                runs[mode, i, slot] = entry["cases"]

    point = baseline["measurements"][env]
    point["rounds"] = rounds
    for index, case in enumerate(point["cases"]):
        case["study"] = {}
        for mode in ("native", "shifted"):
            pairs = [(runs[mode, i, 0][index], runs[mode, i, 1][index]) for i in range(rounds)]
            if mode == "shifted" and any(
                a["samples"]["input_offsets_mod64"] != b["samples"]["input_offsets_mod64"]
                for a, b in pairs
            ):
                raise ValueError(f"{case['id']}: unmatched shifted input offsets")
            case["study"][mode] = analyze(pairs)
    return baseline


def overview(entry):
    for mode, methods in entry["cases"][0]["study"].items():
        for method in methods:
            values = [case["study"][mode][method]["Numba"] for case in entry["cases"]]
            alarms = sum(abs(v["effect"]) > v["threshold"] for v in values)
            yield {
                "layout": mode, "method": method, "alarms": alarms, "cases": len(values),
                "threshold": median(v["threshold"] for v in values),
                "absolute": median(abs(v["effect"]) for v in values),
                "single": median(v["single"] for v in values),
            }


def markdown(entry):
    lines = [
        f"**Numba repeatability · {entry['rounds']} pairs per layout**",
        "",
        "Same revision on both sides. Median across cases. Each flag is a false alarm.",
        "",
        "Single pair and paired mean show absolute changes. Lower is better.",
        "",
        "| Layout | Method | Single pair | Paired mean | Decision threshold | Flags |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in overview(entry):
        lines.append(
            f"| {row['layout']} | {row['method']} | {row['single']:.3%} | {row['absolute']:.3%} | "
            f"{row['threshold']:.3%} | {row['alarms']}/{row['cases']} |"
        )
    return lines + ["", "Timings below use the first native run.", ""]
