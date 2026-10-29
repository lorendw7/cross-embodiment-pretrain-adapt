"""Independently check the clean PushCube regenerated-pool rerun summary."""

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EVALS = ROOT / "docs/results/evals"
SUMMARY = ROOT / "docs/results/pushcube_rerun_random_subset_summary.json"
REPORT = ROOT / "docs/results/pushcube_rerun_random_subset_results_verification.json"
DATA_VERIFICATION = (
    ROOT / "docs/results/pushcube_rerun_random_subsets_verification.json"
)
EXPECTED = {
    "random_seed0": "pushcube_rerun_adapt_panda050_from_random_seed0050_s{seed}",
    "random_seed1": "pushcube_rerun_adapt_panda050_from_random_seed1050_s{seed}",
    "random_seed2": "pushcube_rerun_adapt_panda050_from_random_seed2050_s{seed}",
}
SEEDS = (1000, 1001, 1002)


stored = json.loads(SUMMARY.read_text(encoding="utf-8"))
data_verification = json.loads(DATA_VERIFICATION.read_text(encoding="utf-8"))
assert data_verification["status"] == "verified"
assert stored["data_verification_status"] == "verified"
inputs = {}
for method, run_pattern in EXPECTED.items():
    rates = []
    for seed in SEEDS:
        path = EVALS / f"pushcube_pretrain_adapt_rerun_{method}_s{seed}_step005000.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        inputs[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        rows = data["rows"]
        assert data["task"] == "pushcube"
        assert data["robot"] == "panda"
        assert [row["seed"] for row in rows] == list(range(10000, 10050))
        assert run_pattern.format(seed=seed) in data["checkpoint"].replace("\\", "/")
        rate = sum(1 for row in rows if row["success_once"] is True) / 50
        assert abs(rate - data["success_once"]) < 1e-12
        rates.append(rate)
    saved = stored["subsets"][method]
    assert rates == saved["rates"]
    assert abs(sum(rates) / 3 - saved["mean"]) < 1e-12
    assert min(rates) == saved["min"]
    assert max(rates) == saved["max"]
REPORT.write_text(
    json.dumps(
        {
            "status": "verified",
            "scope": "data_provenance_and_numeric_results",
            "data_verification_status": data_verification["status"],
            "paper_use": "candidate_after_result_audit",
            "input_sha256": inputs,
            "summary_sha256": hashlib.sha256(SUMMARY.read_bytes()).hexdigest(),
        },
        indent=2,
        sort_keys=True,
    ) + "\n",
    encoding="utf-8",
)
print("PUSHCUBE_RERUN_RANDOM_SUBSET_RESULTS_VERIFIED: 9/9 files")
