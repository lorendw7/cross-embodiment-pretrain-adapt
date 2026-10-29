"""Independently verify a StackCube evaluation JSON and its pilot gate.

This verifier does not import the evaluator or milestone implementation.  It
reconstructs every milestone from saved positions and simulator Boolean flags.
"""
import argparse
import json
from pathlib import Path

import numpy as np


HALF_SIZE = 0.02


def first_true(path):
    indices = np.flatnonzero(path)
    return int(indices[0]) if indices.size else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("--minimum-final-successes", type=int, default=10)
    parser.add_argument("--expected-seed0", type=int, default=20_000)
    parser.add_argument("--expected-episodes", type=int, default=50)
    parser.add_argument("--require-gate", action="store_true")
    args = parser.parse_args()
    data = json.loads(args.result.read_text())
    failures = []

    def check(condition, label):
        if not condition:
            failures.append(label)

    rows = data.get("rows", [])
    check(data.get("task") == "stackcube", "task")
    check(data.get("robot") == "panda", "robot")
    check(data.get("episodes") == args.expected_episodes == len(rows), "episode count")
    check(data.get("seed0") == args.expected_seed0, "evaluation seed start")
    check(data.get("max_steps") == 200, "episode horizon")
    check(data.get("torch_seed") == 0, "torch seed")
    contract = data.get("milestone_contract", {})
    check(contract.get("lift_delta") == 0.02, "lift threshold")
    check(contract.get("stable_steps") == 5, "stable window")
    expected_seeds = list(range(args.expected_seed0, args.expected_seed0 + args.expected_episodes))
    check([row.get("seed") for row in rows] == expected_seeds, "seed sequence")

    final_successes = 0
    ever_successes = 0
    for index, row in enumerate(rows):
        label = f"seed {args.expected_seed0 + index}"
        summary = row.get("milestones", {})
        trace = summary.get("trace", [])
        check(row.get("length") == 200, label + " length")
        check(len(trace) == row.get("length", -1) + 1, label + " trace length")
        if not trace:
            continue
        cube_a = np.asarray([frame["cube_a"] for frame in trace], dtype=float)
        cube_b = np.asarray([frame["cube_b"] for frame in trace], dtype=float)
        grasped = np.asarray([frame["grasped"] for frame in trace], dtype=bool)
        static = np.asarray([frame["static"] for frame in trace], dtype=bool)
        saved_success = np.asarray([frame["official_success"] for frame in trace], dtype=bool)
        check(cube_a.shape == cube_b.shape == (len(trace), 3), label + " position shape")
        check(np.isfinite(cube_a).all() and np.isfinite(cube_b).all(), label + " finite positions")

        delta = cube_a - cube_b
        xy_ok = np.linalg.norm(delta[:, :2], axis=1) <= np.sqrt(2 * HALF_SIZE**2) + 0.005
        z_ok = np.abs(delta[:, 2] - 2 * HALF_SIZE) <= 0.005
        lifted = cube_a[:, 2] - cube_a[0, 2] >= 0.02
        paths = {
            "grasp": grasped,
            "lift": lifted,
            "alignment": lifted & xy_ok,
            "placement": xy_ok & z_ok,
        }
        paths["official_success"] = paths["placement"] & static & ~grasped
        stable = np.zeros(len(trace), dtype=bool)
        if len(trace) >= 5:
            windows = np.convolve(paths["official_success"].astype(int), np.ones(5, int), "valid")
            stable[4:] = windows == 5
        paths["stable_release"] = stable

        check(np.array_equal(saved_success, paths["official_success"]), label + " simulator/rederived success")
        expected_ever = {name: bool(path.any()) for name, path in paths.items()}
        expected_first = {name: first_true(path) for name, path in paths.items()}
        check(summary.get("ever") == expected_ever, label + " milestone ever")
        check(summary.get("first_step") == expected_first, label + " milestone first step")
        check(summary.get("final_step_success") == bool(paths["official_success"][-1]), label + " summary final")
        check(row.get("success_once") == bool(paths["official_success"][1:].any()), label + " row ever")
        check(row.get("success_at_end") == bool(paths["official_success"][-1]), label + " row final")
        final_successes += int(bool(paths["official_success"][-1]))
        ever_successes += int(bool(paths["official_success"][1:].any()))

    denominator = len(rows) or 1
    check(np.isclose(data.get("success_at_end", -1), final_successes / denominator), "top-level final rate")
    check(np.isclose(data.get("success_once", -1), ever_successes / denominator), "top-level ever rate")
    report = {
        "result": str(args.result),
        "integrity_passed": not failures,
        "failures": failures,
        "final_successes": final_successes,
        "ever_successes": ever_successes,
        "episodes": len(rows),
        "minimum_final_successes": args.minimum_final_successes,
        "continuation_gate_passed": not failures and final_successes >= args.minimum_final_successes,
    }
    output = args.result.with_name(args.result.stem + ".verification.json")
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if failures:
        raise SystemExit(1)
    if args.require_gate and not report["continuation_gate_passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
