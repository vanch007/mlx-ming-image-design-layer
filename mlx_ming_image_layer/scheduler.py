"""FlowMatch Euler schedule exactly as upstream Ming-Image runs it (diffusers 0.36 semantics).

Upstream builds ``FlowMatchEulerDiscreteScheduler(shift=6.0)``, flips ``use_dynamic_shifting`` on the
(diffusers FrozenDict) config dict, computes ``mu`` via ``calculate_shift`` and sets
``sigma_min = 0``. Verified against the reference: the effective schedule is the *static* shift
``sigma = s*t / (1 + (s-1)*t)`` over ``t = linspace(1, 0, steps)`` (mu does not change it), with a
terminal 0 appended. With 12 steps the last model call happens at sigma 0 -> sigma 0 (dt = 0).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class FlowMatchSchedule:
    timesteps: np.ndarray  # (steps,) float32, in [0, 1000]
    sigmas: np.ndarray  # (steps + 1,) float32, last = 0

    @property
    def dit_timesteps(self) -> np.ndarray:
        """Timestep fed to the DiT: (1000 - t) / 1000 (0 = pure noise, 1 = clean)."""
        return ((np.float32(1000.0) - self.timesteps) / np.float32(1000.0)).astype(np.float32)


def flow_match_schedule(steps: int, shift: float = 6.0, num_train_timesteps: int = 1000) -> FlowMatchSchedule:
    sigma_max_t = np.float32(1.0) * num_train_timesteps
    sigma_min_t = np.float32(0.0)
    timesteps = np.linspace(sigma_max_t, sigma_min_t, steps).astype(np.float32)
    sigmas = (timesteps / num_train_timesteps).astype(np.float32)
    sigmas = (shift * sigmas / (1 + (shift - 1) * sigmas)).astype(np.float32)
    timesteps = (sigmas * num_train_timesteps).astype(np.float32)
    sigmas = np.concatenate([sigmas, np.zeros(1, np.float32)])
    return FlowMatchSchedule(timesteps=timesteps, sigmas=sigmas)


def load_schedule(model_dir: str | Path, steps: int) -> FlowMatchSchedule:
    cfg = json.loads((Path(model_dir) / "scheduler" / "scheduler_config.json").read_text())
    return flow_match_schedule(steps, shift=float(cfg.get("shift", 1.0)), num_train_timesteps=int(cfg["num_train_timesteps"]))
