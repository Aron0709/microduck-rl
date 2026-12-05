"""Controllers that map observations to actions: trained PPO policies and the open-loop baseline."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Protocol

import numpy as np

from duck_robot.model import N_POLICY


class Controller(Protocol):
    name: str

    def act(self, obs: np.ndarray) -> np.ndarray: ...


class OpenLoop:
    """Baseline: replay the reference gait / head command with zero residual."""

    name = "open_loop"

    def act(self, obs: np.ndarray) -> np.ndarray:
        return np.zeros(N_POLICY)


class PPOPolicy:
    """A stable-baselines3 PPO policy plus its VecNormalize observation statistics."""

    def __init__(self, model_zip: Path | str, vecnorm_pkl: Path | str, name: str = "ppo"):
        from stable_baselines3 import PPO

        self.name = name
        self.model = PPO.load(str(model_zip), device="cpu")
        with open(vecnorm_pkl, "rb") as f:
            vn = pickle.load(f)
        self.mean = np.asarray(vn.obs_rms.mean, dtype=np.float64)
        self.std = np.sqrt(np.asarray(vn.obs_rms.var, dtype=np.float64) + vn.epsilon)
        self.clip = float(vn.clip_obs)

    @classmethod
    def from_dir(cls, path: Path | str, tag: str = "final", name: str | None = None) -> PPOPolicy:
        p = Path(path)
        return cls(p / f"{tag}.zip", p / f"{tag}_vecnorm.pkl", name or p.name)

    def act(self, obs: np.ndarray) -> np.ndarray:
        x = np.clip((obs - self.mean) / self.std, -self.clip, self.clip).astype(np.float32)
        action, _ = self.model.predict(x, deterministic=True)
        return np.asarray(action, dtype=np.float64)
