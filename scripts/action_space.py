"""Shared action space for cross-embodiment mixing: the gripper convention.

Core code (RESEARCH_PLAN.md section 3.0, Lesson 7 block 1). After ManiSkill's
replay retargets the demos to pd_ee_delta_pose, the first six action dims
(normalised end-effector delta position + rotation) mean the same thing for
every robot, but the seventh, the gripper command, keeps each robot's native
convention: Panda +1 open / -1 closed, XArm6 Robotiq 0 open / 0.81 closed
(opposite directions, different ranges). Mixing datasets without unifying it
would give the policy contradictory supervision.

Maintainer's decisions (2026-09-03): shared gripper convention is 1 = open,
0 = closed; the tcp quaternion sign is canonicalised (canonical_quat).
  to_shared  native -> shared   (converter, before writing the LeRobot dataset)
  to_native  shared -> native   (eval loop, before env.step, per robot)
Both are linear maps driven only by the GRIPPER table; no robot-specific code.

Run directly to self-check on the retargeted demo files:
  round trip is exact; both robots' commands map onto exactly {0, 1}; every
  episode closes once (~frame 42) and never re-opens, which proves the
  direction of the map from a physical fact rather than from reading code.
"""
import h5py
import numpy as np

# robot -> (native value for OPEN, native value for CLOSED)
GRIPPER = {
    "panda": (1.0, -1.0),
    "xarm6": (0.0, 0.81),
}

# retargeted demos (pd_ee_delta_pose), used only by the self-check below
DEMOS = {
    "panda": "/workspace/demos/demos/PickCube-v1/motionplanning_300/trajectory.state.pd_ee_delta_pose.physx_cpu.h5",
    "xarm6": "/workspace/demos/demos_xarm6/PickCube-v1/motionplanning/trajectory.state.pd_ee_delta_pose.physx_cpu.h5",
}


def to_shared(robot, g):
    """Native gripper command(s) -> shared convention (1 open, 0 closed). Works on scalars and arrays."""
    open_v, closed_v = GRIPPER[robot]
    return (g - closed_v) / (open_v - closed_v)

def canonical_quat(q):
    """Standard sign for a quaternion (or an (N, 4) batch): largest-|component| positive.

    q and -q are the same rotation, but ManiSkill reports the same downward
    gripper orientation as q1 ~ +0.98 for Panda and -0.98 for XArm6. The
    converter and the eval loop both pass the tcp quaternion through this so
    one orientation is always written the same way. The largest component is
    used (not w) because w ~ 0 for this pose and its sign is noise.
    """
    q = np.asarray(q, dtype=np.float32)
    idx = np.abs(q).argmax(axis=-1, keepdims=True)
    sign = np.sign(np.take_along_axis(q, idx, axis=-1))
    return q * sign

def to_native(robot, s):
    """Inverse of to_shared: shared convention -> this robot's native command."""
    open_v, closed_v = GRIPPER[robot]
    return s * (open_v - closed_v) + closed_v


if __name__ == "__main__":
    # 1. round trip on the two defining values of each robot
    for robot in GRIPPER:
        for g in GRIPPER[robot]:
            s = to_shared(robot, g)
            back = to_native(robot, s)
            print(robot, "native", g, "-> shared", s, "-> back", back, "| ok" if back == g else "| MISMATCH")

    # 2. every gripper command in the demos maps onto exactly {0, 1}
    for robot, path in DEMOS.items():
        with h5py.File(path, "r") as f:
            grip = np.concatenate([f[k]["actions"][:, -1] for k in f.keys()])
            print(robot, "frames", len(grip), "| native values", np.unique(grip), "-> shared values", np.unique(to_shared(robot, grip)))

    # 3. direction check: each episode goes open -> closed once and never re-opens
    for robot, path in DEMOS.items():
        first_close, reopened = [], 0
        with h5py.File(path, "r") as f:
            for k in f.keys():
                s = to_shared(robot, f[k]["actions"][:, -1])
                fc = int(np.argmax(s < 0.5))  # first frame where the command is "closed"
                first_close.append(fc)
                reopened += int((s[fc:] > 0.5).any())
        print(robot, "first close frame mean",
            round(float(np.mean(first_close)), 1), "min", min(first_close), "max", max(first_close), "| episodes that re-open after closing", reopened)
        print("canonical_quat", canonical_quat([0.0, -0.98, 0.1, 0.0]), canonical_quat([0.0, 0.98, -0.1, 0.0]))