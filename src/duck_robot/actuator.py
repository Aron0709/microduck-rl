"""Servo-like actuator model for the Microduck's Dynamixel XL330 position servos.

Each joint is driven by a PD loop on the servo with
  * proportional gain ``kp`` [Nm/rad] and damping ``kd`` [Nm s/rad],
  * a symmetric torque limit (stall torque) ``tau_max`` [Nm],
  * a linear torque-speed curve: torque along the motion falls to 0 at ``vel_max`` [rad/s],
  * gear backlash, modelled as a dead band of total width ``backlash`` [rad] on the position error,
  * command latency of ``latency_steps`` physics steps (targets pass through a FIFO).

It runs at the physics rate (500 Hz) and writes torques to plain MuJoCo motors, so every
parameter can be randomized per episode for domain randomization.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from duck_robot.model import JOINT_NAMES


@dataclass
class ServoParams:
    kp: np.ndarray
    kd: np.ndarray
    tau_max: np.ndarray
    vel_max: np.ndarray
    backlash: np.ndarray
    latency_steps: int = 2

    @property
    def half_backlash(self) -> np.ndarray:
        return 0.5 * self.backlash

    @property
    def inv_vel_max(self) -> np.ndarray:
        return 1.0 / self.vel_max

    def copy(self) -> ServoParams:
        return ServoParams(
            self.kp.copy(),
            self.kd.copy(),
            self.tau_max.copy(),
            self.vel_max.copy(),
            self.backlash.copy(),
            self.latency_steps,
        )


# Nominal XL330 numbers. Torque limit, joint damping/armature come from microduck_rl's MJCF
# ("chosen_actuator" class: forcerange 0.96 Nm); backlash of +-1 deg per joint follows their
# backlash model (tasks/backlash.py); latency range follows their 3-6 physics-step actuator delay.
# kp is higher than their MJCF position class (0.55 Nm/rad) because we do not simulate the BAM
# load-dependent gear friction that, in their setup, holds static loads (see README).
XL330_KP = 3.0  # Nm/rad
XL330_KD = 0.03  # Nm s/rad
XL330_TAU = 0.96  # Nm
XL330_VEL = 10.0  # rad/s (no-load speed at ~7.4 V)
XL330_BACKLASH = 0.035  # rad, total play (+-1 deg)


def default_params() -> ServoParams:
    n = len(JOINT_NAMES)
    return ServoParams(
        kp=np.full(n, XL330_KP),
        kd=np.full(n, XL330_KD),
        tau_max=np.full(n, XL330_TAU),
        vel_max=np.full(n, XL330_VEL),
        backlash=np.full(n, XL330_BACKLASH),
        latency_steps=2,  # x 4 ms physics step = 8 ms
    )


@dataclass
class ServoModel:
    params: ServoParams = field(default_factory=default_params)

    def __post_init__(self) -> None:
        self._fifo: deque[np.ndarray] = deque()

    def reset(self, target: np.ndarray) -> None:
        self._fifo = deque([target.copy() for _ in range(self.params.latency_steps + 1)])

    def torque(self, target: np.ndarray, q: np.ndarray, qd: np.ndarray) -> np.ndarray:
        """Push ``target`` into the latency FIFO and return the torque for this physics step."""
        p = self.params
        if not self._fifo:
            self.reset(target)
        self._fifo.append(target)
        delayed = self._fifo.popleft()
        while len(self._fifo) > p.latency_steps:
            delayed = self._fifo.popleft()
        err = delayed - q
        err = err - np.clip(err, -p.half_backlash, p.half_backlash)  # dead band = gear play
        tau = p.kp * err - p.kd * qd
        # torque-speed curve: less torque available when pushing in the direction of motion
        avail = p.tau_max * np.maximum(1.0 - np.abs(qd) * p.inv_vel_max, 0.0)
        lim = np.where(tau * qd > 0, avail, p.tau_max)
        return np.clip(tau, -lim, lim)
