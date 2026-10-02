"""Wrapper around mani_skill's replay CLI that forces CPU (lavapipe) rendering.

The stock CLI hardcodes the env default render_backend="gpu", which fails in
WSL2: NVIDIA passes through CUDA but no Vulkan driver. State-obs replay barely
renders anything, so software rendering costs nothing here.
Usage: same CLI flags as `python -m mani_skill.trajectory.replay_trajectory`.
"""

import os

os.environ.setdefault(
    "VK_ICD_FILENAMES", "/usr/share/vulkan/icd.d/lvp_icd.x86_64.json"
)
os.environ.setdefault(
    "VK_DRIVER_FILES", "/usr/share/vulkan/icd.d/lvp_icd.x86_64.json"
)

import mani_skill.envs.sapien_env as sapien_env

_orig_init = sapien_env.BaseEnv.__init__


def _patched_init(self, *args, **kwargs):
    kwargs["render_backend"] = "cpu"
    _orig_init(self, *args, **kwargs)


sapien_env.BaseEnv.__init__ = _patched_init

from mani_skill.trajectory import replay_trajectory as rt

rt.main(rt.parse_args())
