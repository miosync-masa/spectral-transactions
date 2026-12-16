"""Run the original scripts in a temporary directory and check saved data."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "spectral_transactions"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1, help="number of subprocesses at a time")
    parser.add_argument("--output", type=Path, help="new directory for the CSV and transcripts")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
    scripts = sorted(SOURCE.glob("*.py"))
    if not scripts:
        parser.error("no research scripts found")
    env = dict(os.environ, PYTHONHASHSEED="0", PYTHONUTF8="1", OPENBLAS_NUM_THREADS="1",
               OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    env.pop("PYTHONOPTIMIZE", None)
    with TemporaryDirectory(prefix="sgtt-") as tmp:
        work = Path(tmp)
        for source in scripts:
            shutil.copyfile(source, work / source.name)

        def run(script):
            result = subprocess.run([sys.executable, "-B", script.name], cwd=work, env=env,
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if args.output:
                (args.output / (script.stem + ".txt")).write_bytes(result.stdout)
            if result.stderr:
                sys.stderr.buffer.write(result.stderr)
            print(f"{script.name} exit={result.returncode}", flush=True)
            return script.name, result.returncode, len(result.stdout), len(result.stderr)

        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            records = list(pool.map(run, scripts))
        if args.output:
            with (args.output / "checks.csv").open("w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f, lineterminator="\n")
                writer.writerow(("script", "exit_code", "stdout_bytes", "stderr_bytes"))
                writer.writerows(records)
        generated = work / "results.json"
        json_ok = generated.is_file() and generated.read_bytes() == (SOURCE / "results.json").read_bytes()
        table = subprocess.check_output([sys.executable, "-B", str(ROOT / "tools/reproduce_orbits.py")],
                                        cwd=work, env=env)
        csv_ok = table == (SOURCE / "orbits_n9_m4.csv").read_bytes()
    passed = sum(code == 0 for _, code, *_ in records)
    print(f"Exit code zero: {passed}/{len(scripts)}")
    print(f"Byte-identical: results.json={json_ok} orbits_n9_m4.csv={csv_ok}")
    return int(passed != len(scripts) or not csv_ok or not json_ok)


if __name__ == "__main__":
    sys.exit(main())
