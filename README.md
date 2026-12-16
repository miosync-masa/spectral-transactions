# Spectral Geometry of Tensor Transactions

This repository archives 44 research scripts and their computational results. The experiments cover tensor prices, three-party benchmarks, Walsh interference and exact five-party recovery.

## Results

All 44 scripts exited successfully on a fresh checkout with the pinned dependencies. The regenerated benchmark JSON, orbit CSV and all 44 standard-output transcripts matched the archive byte for byte.

| Material | Contents |
| --- | --- |
| [Run summary](results/default/checks.csv) | Exit code and output sizes for each original script |
| [Default transcripts](results/default/) | One standard-output file per script |
| [Benchmark data](spectral_transactions/results.json) | GHZ × 2, EPR triangle, placements, two-cell comparison and transaction midpoints |
| [Orbit table](spectral_transactions/orbits_n9_m4.csv) | All 630 directed edges for n = 9 and m = 4, in 126 groups of five |
| [Extended orbit run](results/long_orbits_large.txt) | Includes the n = 18, m = 8 partition check |
| [Source manifest](spectral_transactions/sources/manifest.json) | URLs, file sizes and SHA-256 hashes for ten reference PDFs, which remain external |
| [SHA-256 manifest](SHA256SUMS) | Checksums for the archived scripts, data, transcripts, helpers and configuration |

## Reproduce the archive

The reference run used CPython 3.12.4 on macOS arm64, NumPy 1.26.0 and python-flint 0.9.0. Run the commands below from the repository root. Keep Python assertions enabled.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -B tools/run_checks.py --jobs 3
```

The runner copies the original scripts into a temporary directory. It checks all 44 exit codes and compares the regenerated JSON and orbit CSV byte for byte with the archived versions. To capture a fresh run, add `--output local-run` and use a directory that does not yet exist. The default job count is one.

Running [experiment.py](spectral_transactions/experiment.py) directly writes `results.json` next to that file. Its archived standard output is empty. NumPy version, numerical libraries and Python version can affect byte-level comparisons.

For the extended combinatorial test and a standalone CSV comparison, only the Python standard library is needed.

```sh
python -B spectral_transactions/verify_long_orbits.py --large
python -B tools/reproduce_orbits.py | cmp - spectral_transactions/orbits_n9_m4.csv
```

## Reading the orbit data

Each row represents one ordered pair of disjoint m-subsets. In the n = 9 CSV, 1234 denotes the set {1, 2, 3, 4}. The orbit and position indices start at zero. The columns `p,z` are input words, `x,y` are the reversed output flag and `x_alt,y_alt` are the alternate words used in the four-route Walsh calculation. For position i the alternate words are z at i + 1 and p at i + 2, cyclically.

[verify_long_orbits.py](spectral_transactions/verify_long_orbits.py) checks the five-site contraction at n = 9 with auxiliary dimension 1,024 by grouping translated intervals and summing frequency characters exactly. At n = 18 the extended run checks the partition of 1,969,110 edges into 43,758 induced matchings of 45 edges each. It reports a minimum Hamming distance of six on each side. The full five-site contraction is outside the scope of this larger test.

The checks establish the reported finite computations. General asymptotic claims and optimality require separate mathematical arguments. Script names and proposition numbers follow the research sequence.

## Integrity

On macOS run `shasum -a 256 -c SHA256SUMS`. On Linux run `sha256sum -c SHA256SUMS`.

| Snapshot file | SHA-256 |
| --- | --- |
| `verify_long_orbits.py` | `c5fd33d8474189099c8e6874f645250834b2a27a0a43698f6428be4e1eefa23f` |
| `orbits_n9_m4.csv` | `96e8515b7601aef445ab35174866248fc4f4b6b0959ba420bf88748b85953b06` |
| `results.json` | `3b1a7a940326f497f41c2da9a804bb2b7f487482b4699a162451133321906a9c` |

## License

[MIT](LICENSE)
