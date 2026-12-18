# Spectral Geometry of Tensor Transactions

[![DOI](https://zenodo.org/badge/github/1498993611.svg)](https://doi.org/10.5281/zenodo.25363297)

This repository archives 64 research scripts and their computational results through R67. The experiments cover tensor prices, three-party benchmarks, Walsh interference and exact five-party recovery.

## Manuscript

[Coherent label redistribution reduces the GHZ cost of five-party entanglement rewiring, v0.7](paper/exact-five-party-recovery-v0.7.pdf) is the current manuscript, with its [LaTeX source](paper/exact-five-party-recovery-v0.7.tex). Theorem 1 gives an upper bound below 0.660081544368 on the leading coefficient for unrestricted local linear maps, and Theorem 7 lowers it below 0.658352970701 with symmetric powers. Proposition 6 shows that the stronger task, in which every input pair of labels must arrive unchanged, has coefficient at least 1. Section 4 proves the coefficient 2/3 for a class with two explicit restrictions; this is not a lower bound for unrestricted maps. The comparison in Theorem 8 concerns rate bounds at fixed density after taking the upper limit in the ground-set size. The source is self-contained and compiles with pdfLaTeX, run twice.

Release v1.0.0 of this repository is archived on Zenodo as [10.5281/zenodo.25363298](https://doi.org/10.5281/zenodo.25363298); [10.5281/zenodo.25363297](https://doi.org/10.5281/zenodo.25363297) always resolves to the latest release. The v0.7 manuscript cites the v1.0.0 archive.

The earlier [v0.6 manuscript](paper/exact-five-party-recovery-v0.6.pdf), titled *Exact five-party tensor recovery by asymmetric crossing decompositions*, has the same proofs with different theorem numbers (its Theorems 6 and 7 are Theorems 7 and 8 here).

The earlier [v0.2 draft](paper/exact-five-party-recovery-v0.2.md) is kept for the record.

Appendix C lists the five verification programs for the paper. From the repository root, run `(cd spectral_transactions && shasum -a 256 -c v0.2-sources.sha256)` to verify their [source hashes](spectral_transactions/v0.2-sources.sha256). The programs are unchanged from v0.2. The separate R64 calculation is archived for reproducibility.

## Results

All 64 scripts exited successfully with the pinned dependencies. The regenerated benchmark JSON, orbit CSV and all 64 standard-output transcripts matched the archive byte for byte.

| Material | Contents |
| --- | --- |
| [Run summary](results/default/checks.csv) | Exit code and output sizes for each original script |
| [Default transcripts](results/default/) | One standard-output file per script |
| [Benchmark data](spectral_transactions/results.json) | GHZ × 2, EPR triangle, placements, two-cell comparison and transaction midpoints |
| [Orbit table](spectral_transactions/orbits_n9_m4.csv) | All 630 directed edges for n = 9 and m = 4, in 126 groups of five |
| [Extended orbit run](results/long_orbits_large.txt) | Includes the n = 18, m = 8 partition check |
| [Extended inter-orbit run](results/interorbit_walsh_large.txt) | Adds the n = 15, m = 7 Walsh calculation |
| [Source manifest](spectral_transactions/sources/manifest.json) | URLs, file sizes and SHA-256 hashes for ten reference PDFs, which remain external |
| [SHA-256 manifest](SHA256SUMS) | Checksums for the manuscript, archived scripts, data, transcripts, helpers and configuration |

## Five-party recovery through R67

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
| R61 | [Asymmetric crossing](spectral_transactions/verify_asymmetric_crossing.py) | [Digit identities and the 38 and 26 stopping weights](results/default/verify_asymmetric_crossing.txt) |
| R62 | [Independent degree-one audit](spectral_transactions/audit_asymmetric_crossing.py) | [Five local maps, negative controls and the root interval](results/default/audit_asymmetric_crossing.txt) |
| R63 | [Symmetric powers](spectral_transactions/verify_symmetric_power_crossing.py) | [Interpolation and the fixed-density comparison](results/default/verify_symmetric_power_crossing.txt) |
| R64 | [Shared directions across digits](spectral_transactions/verify_shared_direction.py) | [Exploratory calculation outside the manuscript](results/default/verify_shared_direction.txt) |
| R65 | [Independent rate certificates](spectral_transactions/audit_recovery_rates.py) | [Rational intervals and finite counting identities](results/default/audit_recovery_rates.txt) |
| R67 | [Degree-two audit, revised for v0.2](spectral_transactions/audit_p2_recovery.py) | [Formal leaf census, weighted sum and projected identity](results/default/audit_p2_recovery.txt) |

For R52 at n = 12 and m = 4, one cell recovers 900 ordered pairs of disjoint output words (flags). The check covers all 34,650 flags with 457 coordinate permutations, verifies the overlap weights using rational arithmetic, and checks the wire partition separately. The large examples estimate port capacity.

For R60 at n = 85 and m = 38, the script contracts the two position regions and additional wire indices separately from the exterior interpolation. It checks 7,168 signed contributions, leaving 1,792 correct entries and cancelling 1,792 incorrect entries. The factor 16/7 compares the number of flags times the added wire dimension within this cell. The full five-party tensor at this size is outside the scope of the computation.

The revised degree-two audit counts 35 depth-one leaves and 506 depth-two leaves. The 541 formal leaves have total history weight 4,285. The audit checks the projected tensor identity separately after grouping the nodes of each type. The v0.2 manuscript explains the distinction between formal leaves and direct-sum branches.

## Reproduce the archive

The reference run used CPython 3.12.4 on macOS arm64, NumPy 1.26.0 and python-flint 0.9.0. Run the commands below from the repository root. Keep Python assertions enabled.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -B tools/run_checks.py --jobs 3
```

The runner copies the original scripts into a temporary directory. It checks all 64 exit codes and compares the regenerated JSON and orbit CSV byte for byte with the archived versions. To capture a fresh run, add `--output local-run` and use a directory that does not yet exist. Compare the transcripts and summary with `diff -r results/default local-run`. The default job count is one.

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
| `exact-five-party-recovery-v0.2.md` | `d7ada4d21162c307bdcb2dfce476102a345f13644570578ba4ea6df1c420b471` |
| `exact-five-party-recovery-v0.6.tex` | `950f0a3201e00fb3d2ee59406d385e1bf12a6aa3b56ba637671dd23acafc5ae9` |
| `exact-five-party-recovery-v0.7.tex` | `b76668092e7fe35f5f53dd4aa9fad4f465ef91243d7dba677a3259ffb48f5001` |
| `exact-five-party-recovery-v0.7.pdf` | `e0f302bfd4886743e9b3d5479475b275e1c33a5f4b4d7e9a2b723ccc2b4d6732` |
| `exact-five-party-recovery-v0.6.pdf` | `928a0d6591a8e185d8711a40fae7d9b85f4f1d3ff8b7890153a9403a20f307ce` |
| `audit_p2_recovery.py` | `2772c97303bc507fb76cc13bc05d1870f8a7450f3c1c04cf59dc2c7d79366e89` |
| `verify_long_orbits.py` | `c5fd33d8474189099c8e6874f645250834b2a27a0a43698f6428be4e1eefa23f` |
| `orbits_n9_m4.csv` | `96e8515b7601aef445ab35174866248fc4f4b6b0959ba420bf88748b85953b06` |
| `results.json` | `3b1a7a940326f497f41c2da9a804bb2b7f487482b4699a162451133321906a9c` |

## License

[MIT](LICENSE)
