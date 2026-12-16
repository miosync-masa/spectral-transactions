"""Emit the archived n=9, m=4 orbit table as CSV on standard output."""
import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "spectral_transactions"))
from verify_long_orbits import arrange


def main():
    words, rows = arrange(9, 4, 2, seed=12)

    def label(u):
        return "".join(str(i + 1) for i in range(9) if words[u] & (1 << i))

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("orbit", "position", "p", "z", "x", "y", "x_alt", "y_alt"))
    for a, row in enumerate(rows):
        for i, (p, z) in enumerate(row):
            writer.writerow((a, i, label(p), label(z), label(z), label(p),
                             label(row[(i + 1) % 5][1]), label(row[(i + 2) % 5][0])))


if __name__ == "__main__":
    main()
