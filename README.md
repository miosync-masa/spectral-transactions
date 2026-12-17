# Spectral Geometry of Tensor Transactions

This repository archives 58 research scripts and their computational results through R60. The experiments cover tensor prices, three-party benchmarks, Walsh interference and exact five-party recovery.

## Results

All 58 scripts exited successfully on a fresh checkout with the pinned dependencies. The regenerated benchmark JSON, orbit CSV and all 58 standard-output transcripts matched the archive byte for byte.

| Material | Contents |
| --- | --- |
| [Run summary](results/default/checks.csv) | Exit code and output sizes for each original script |
| [Default transcripts](results/default/) | One standard-output file per script |
| [Benchmark data](spectral_transactions/results.json) | GHZ × 2, EPR triangle, placements, two-cell comparison and transaction midpoints |
| [Orbit table](spectral_transactions/orbits_n9_m4.csv) | All 630 directed edges for n = 9 and m = 4, in 126 groups of five |
| [Extended orbit run](results/long_orbits_large.txt) | Includes the n = 18, m = 8 partition check |
| [Extended inter-orbit run](results/interorbit_walsh_large.txt) | Adds the n = 15, m = 7 Walsh calculation |
| [Source manifest](spectral_transactions/sources/manifest.json) | URLs, file sizes and SHA-256 hashes for ten reference PDFs, which remain external |
| [SHA-256 manifest](SHA256SUMS) | Checksums for the archived scripts, data, transcripts, helpers and configuration |

## Five-party recovery through R60

| Stage | Script | Recorded output |
| --- | --- | --- |
| R47 | [Walsh interference across orbits](spectral_transactions/verify_interorbit_walsh.py) | [Overlapping windows and the extra branch](results/default/verify_interorbit_walsh.txt) |
| R48 | [Branch absorption](spectral_transactions/verify_branch_absorption.py) | [Cyclic mixing and interval packing](results/default/verify_branch_absorption.txt) |
| R49 | [Simultaneous matchings](spectral_transactions/verify_multi_matching.py) | [Recovery and negative controls](results/default/verify_multi_matching.txt) |
| R50 | [Partial words and dual bases](spectral_transactions/verify_partial_dual.py) | [Fixed padding and the rate estimate](results/default/verify_partial_dual.txt) |
| R51 | [Variable padding](spectral_transactions/verify_variable_padding.py) | [Interference across 36 padding pairs and entropy checks](results/default/verify_variable_padding.txt) |
| R52 | [Recovery with local ambiguity](spectral_transactions/verify_ambiguous_recovery.py) | [Entropy inequalities and the complete flag cover](results/default/verify_ambiguous_recovery.txt) |
| R53 | [Interference between mismatched tags](spectral_transactions/verify_tag_interference.py) | [Cancellation, shared columns and coverage](results/default/verify_tag_interference.txt) |
| R54 | [Joint tag and wire recovery](spectral_transactions/verify_joint_tag_wire.py) | [Two-word recovery and conditional cuts](results/default/verify_joint_tag_wire.txt) |
| R55 | [Generating words from wire indices](spectral_transactions/verify_wire_word.py) | [Interpolation and grouped output words](results/default/verify_wire_word.txt) |
| R56 | [Two-stage neighborhood inversion](spectral_transactions/verify_neighbor_interference.py) | [Basis checks and two cuts](results/default/verify_neighbor_interference.txt) |
| R57 | [Hole identification](spectral_transactions/verify_hole_interference.py) | [Endpoint dimensions and wire alignment](results/default/verify_hole_interference.txt) |
| R58 | [Rectangular interpolation](spectral_transactions/verify_rectangular_recovery.py) | [Conditional ranks and minrank masks](results/default/verify_rectangular_recovery.txt) |
| R59 | [Variable padding positions](spectral_transactions/verify_padding_columns.py) | [Disjointness matrix inverses and rate estimates](results/default/verify_padding_columns.txt) |
| R60 | [Coupling two input histories](spectral_transactions/verify_history_coupling.py) | [Walsh cancellation, crossing cuts and an independent R59 check](results/default/verify_history_coupling.txt) |

For R52 at n = 12 and m = 4, one cell recovers 900 ordered pairs of disjoint output words (flags). The check covers all 34,650 flags with 457 coordinate permutations, verifies the overlap weights using rational arithmetic, and checks the wire partition separately. The large examples estimate port capacity. The leading coefficient of 2/3 remains an open target for unrestricted local linear maps.

For R60 at n = 85 and m = 38, the script contracts the two position regions and additional wire indices separately from the exterior interpolation. It checks 7,168 signed contributions, leaving 1,792 correct entries and cancelling 1,792 incorrect entries. The factor 16/7 compares the number of flags times the added wire dimension within this cell. The full five-party tensor at this size is outside the scope of the computation.

## Reproduce the archive

The reference run used CPython 3.12.4 on macOS arm64, NumPy 1.26.0 and python-flint 0.9.0. Run the commands below from the repository root. Keep Python assertions enabled.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -B tools/run_checks.py --jobs 3
```

The runner copies the original scripts into a temporary directory. It checks all 58 exit codes and compares the regenerated JSON and orbit CSV byte for byte with the archived versions. To capture a fresh run, add `--output local-run` and use a directory that does not yet exist. Compare the transcripts and summary with `diff -r results/default local-run`. The default job count is one.

Running [experiment.py](spectral_transactions/experiment.py) directly writes `results.json` next to that file. Its archived standard output is empty. NumPy version, numerical libraries and Python version can affect byte-level comparisons.

The extended combinatorial tests and the standalone CSV comparison use only the Python standard library.

```sh
python -B spectral_transactions/verify_long_orbits.py --large
python -B spectral_transactions/verify_interorbit_walsh.py --large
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
