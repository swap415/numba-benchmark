# Measuring Numba repeatability on hosted runners

The [full study](.github/workflows/full-study.yml) runs the complete
`bench.py` registry on Ubuntu x64 and Arm64, using the repository's
Python and NumPy matrix. Each job measures the same Numba revision in
24 fresh processes. Each process records NumPy, compilation events,
warm Numba calls, five batch averages per implementation and the
starting address of each array modulo 64.

## Reproduce the report

Download the four `full-*` artifacts into separate directories. Keep the
raw runs outside `results/`. Ordinary merge keeps the newest measurement
for a given revision and environment. Run `study` before merging so the
paired measurements contribute to the analysis.

```bash
gh run download RUN_ID --repo swap415/numba-benchmark --pattern 'full-*' --dir inputs
for job in inputs/full-*; do
    python src/bench.py study "$job/raw" --out "studies/${job##*/}.json"
done
python src/bench.py merge studies --out report/data
sha=$(basename report/data/*.json .json)
python src/bench.py compare --results report/data --commit "$sha"
python src/bench.py summary --results report/data --out report/summary.md
python src/bench.py report --results report/data --out report/index.html
```

The study step needs SciPy. All three reports use the first ordinary
run for timing and speedup, keeping the same metric as the existing
history. For historical changes, `compare` searches backward for the
latest other revision with the same environment and Numba CPU name.
An unavailable CPU or missing match leaves the change column blank.
A matching CPU name cannot guarantee identical hardware or load.

## Read the controls

Each round measures two ordinary processes and two randomized processes.
The order of these two layouts reverses each round. Both randomized
processes receive the same `--layout-seed`. It changes each round.
The randomization preserves values, shapes, dtypes and strides, including
negative strides. It varies input placement only. JIT code, stack and
output allocations remain uncontrolled.

* **Fixed best** compares the second process with the first using the
  minimum of five batch averages.
* **Alternating best** swaps the labels on odd rounds using the same samples.
* **Alternating median** also replaces the minimum with the median.

These three analyses share observations. In each pair the relative
difference is B / A − 1. The single-pair column shows the median absolute
difference. The paired-mean column shows the absolute mean difference.
The decision threshold follows [BenchX paired-relative/v2](https://benchx.dev/benchx/)
at k = 3, or 5.507 standard errors for six pairs. The all-case view takes
the median of each column. Any individual case exceeding its own threshold
is a false alarm on identical code. Thresholds are per case and do not
control the error rate across the suite. The compile metric omits cases
without a timed compilation on either side of any pair.

The [BenchX workflow](.github/workflows/bx-probe.yml) separately checks
all registered kernels with `bx compare`, using six alternating rounds
of independent workers. It compares 100 calls against 100 and against 101.
The extra call adds 1% work. Its effect on elapsed time can vary.
This experiment uses Python 3.13 and NumPy 2.5.3 and has a different
measurement budget. Compare estimators on the same samples.
