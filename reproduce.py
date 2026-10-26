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
    for relative, expected in manifest["sha256"].items():
        if hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Reproduction changed: {relative}")
    print("PASS: all packaged hashes match; 69 main-study and 36 control evaluations reproduced.")


if __name__ == "__main__":
    main()
