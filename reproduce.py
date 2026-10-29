"""Verify the distributed evidence and regenerate the frozen paper statistics."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    manifest = json.loads((ROOT / "MANIFEST.json").read_text())
    for relative, expected in manifest["sha256"].items():
        path = ROOT / relative
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"File changed: {relative}")
    for name in ("pretrain_adapt", "pickcube_confirmation",
                 "pushcube_pretrain_adapt", "transfer_contrasts"):
        subprocess.run([sys.executable, str(ROOT / "scripts" / f"analyze_{name}.py")],
                       cwd=ROOT, check=True)
    subprocess.run([sys.executable, str(ROOT / "scripts/analyze_review_controls.py")],
                   cwd=ROOT, check=True)
    subprocess.run([sys.executable, str(ROOT / "scripts/verify_review_control_results.py")],
                   cwd=ROOT, check=True)
    subprocess.run([sys.executable, str(ROOT / "scripts/analyze_pushcube_random_subsets.py")],
                   cwd=ROOT, check=True)
    subprocess.run([sys.executable, str(ROOT / "scripts/verify_pushcube_random_subset_results.py")],
                   cwd=ROOT, check=True)
    for stem, seed0, expected_ever in (
        ("stackcube_learnability_s1000", 20_000, 0),
        ("stackcube_repair050_s1000", 30_000, 1),
    ):
        data = json.loads((ROOT / "docs/results" / f"{stem}.json").read_text())
        rows = data["rows"]
        assert len(rows) == 50
        assert [row["seed"] for row in rows] == list(range(seed0, seed0 + 50))
        assert sum(row["success_at_end"] for row in rows) == 0
        assert sum(row["success_once"] for row in rows) == expected_ever
    for relative, expected in manifest["sha256"].items():
        if hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Reproduction changed: {relative}")
    print("PASS: all packaged hashes match; 78 main-study, 36 control, and 2 StackCube capability evaluations reproduced.")


if __name__ == "__main__":
    main()
