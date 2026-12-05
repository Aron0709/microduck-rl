"""Procedural reference motions: a duck-like walking gait and head "show" animations.

The gait generator plays the role of the animation-authored reference in Grandia et al. (RSS 2024):
given a gait phase and a velocity command (vx, vy, yaw rate) it returns kinematic joint targets
for the 10 leg joints. Feet follow a stance/swing pattern in the trunk frame, the body sways
laterally over the stance foot (the waddle), and joint angles come from numerical inverse
kinematics on the Microduck model itself (damped least squares on the foot sites).

To keep the per-step cost negligible, IK is solved once at construction time on a phase grid
for a zero command and for unit commands, and the reference is evaluated as
``q(phase, cmd) = q0(phase) + vx*Gx(phase) + vy*Gy(phase) + wz*Gz(phase)``
(first-order expansion in the command, exact at zero command).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from duck_robot.model import (
    FEET_SITES,
    HOME_Q,
    LEG_JOINTS,
    REPO_ROOT,
    joint_addresses,
    load_model,
    robot_xml_path,
)


@dataclass(frozen=True)
class GaitParams:
    period: float = 0.45  # s, one full left+right cycle
    swing_height: float = 0.018  # m
    sway: float = 0.006  # m, lateral body sway amplitude (the waddle)
    n_phase: int = 60  # IK grid resolution


DEFAULT_GAIT = GaitParams()
_FD = 0.1  # command magnitude used for the finite-difference basis


def _swing(s: float) -> tuple[float, float]:
    """Swing progress (0->1, smooth) and lift (0->1->0) for normalized swing time s in [0, 1]."""
    return float(0.5 - 0.5 * np.cos(np.pi * s)), float(np.sin(np.pi * s))


def foot_offsets(phase: float, cmd: np.ndarray, params: GaitParams = DEFAULT_GAIT) -> np.ndarray:
    """Per-leg (dx, dy, dz, dyaw) of the foot w.r.t. its home pose in the trunk frame.

    phase in [0, 1): the left foot swings during [0, 0.5), the right foot during [0.5, 1).
    Returns shape (2, 4).
    """
    vx, vy, wz = float(cmd[0]), float(cmd[1]), float(cmd[2])
    half = params.period / 2.0
    out = np.zeros((2, 4))
    sway = params.sway * np.sin(2 * np.pi * phase)
    for leg, offset in ((0, 0.0), (1, 0.5)):
        s = (phase - offset) % 1.0
        if s < 0.5:
            u, lift = _swing(s / 0.5)
            k = -0.5 + u
        else:
            k = 0.5 - (s - 0.5) / 0.5
            lift = 0.0
        out[leg] = [k * vx * half, k * vy * half + sway, lift * params.swing_height, k * wz * half]
    return out


def _cache_path(params: GaitParams) -> Path:
    """IK tables are cached (they only depend on the gait parameters and the robot model)."""
    key = hashlib.sha1((repr(params) + str(robot_xml_path().stat().st_mtime_ns)).encode())
    return REPO_ROOT / ".cache" / f"gait_{key.hexdigest()[:12]}.npz"


class GaitGenerator:
    """Leg joint reference q_ref(phase, cmd) for the Microduck (10 joints, our LEG_JOINTS order)."""

    def __init__(self, params: GaitParams = DEFAULT_GAIT):
        self.params = params
        self.model = load_model("flat")
        self.data = mujoco.MjData(self.model)
        self.qadr, self.vadr, _ = joint_addresses(self.model)
        self.leg_q = self.qadr[: len(LEG_JOINTS)]
        self.leg_v = self.vadr[: len(LEG_JOINTS)]
        self.site_ids = [self.model.site(s).id for s in FEET_SITES]
        d = self.data
        d.qpos[:] = 0.0
        d.qpos[3] = 1.0
        d.qpos[self.qadr] = HOME_Q
        mujoco.mj_kinematics(self.model, d)
        self.home_pos = np.array([d.site_xpos[i].copy() for i in self.site_ids])
        self.home_rot = np.array([d.site_xmat[i].reshape(3, 3).copy() for i in self.site_ids])
        phases = np.arange(params.n_phase) / params.n_phase
        self.phases = phases
        cache = _cache_path(params)
        if cache.is_file():
            tables = np.load(cache)
            self.q0, self.basis = tables["q0"], tables["basis"]
            return
        self.q0 = np.array([self._solve(p, np.zeros(3)) for p in phases])
        basis = []
        for j in range(3):
            c = np.zeros(3)
            c[j] = _FD
            qp = np.array([self._solve(p, c) for p in phases])
            c[j] = -_FD
            qm = np.array([self._solve(p, c) for p in phases])
            basis.append((qp - qm) / (2 * _FD))
        self.basis = np.stack(basis)  # (3, n_phase, 10)
        try:
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache, q0=self.q0, basis=self.basis)
        except OSError:
            pass

    def _solve(self, phase: float, cmd: np.ndarray) -> np.ndarray:
        off = foot_offsets(phase, cmd, self.params)
        m, d = self.model, self.data
        d.qpos[self.qadr] = HOME_Q
        q = d.qpos
        targets = []
        for leg in range(2):
            dx, dy, dz, dyaw = off[leg]
            c, s = np.cos(dyaw), np.sin(dyaw)
            rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
            p = rz @ self.home_pos[leg] + np.array([dx, dy, dz])
            targets.append((p, rz @ self.home_rot[leg]))
        jacp = np.zeros((3, m.nv))
        jacr = np.zeros((3, m.nv))
        for _ in range(40):
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            worst = 0.0
            for leg in range(2):
                sid = self.site_ids[leg]
                p_t, r_t = targets[leg]
                e_p = p_t - d.site_xpos[sid]
                r_cur = d.site_xmat[sid].reshape(3, 3)
                r_err = r_t @ r_cur.T
                quat = np.zeros(4)
                mujoco.mju_mat2Quat(quat, r_err.ravel())
                e_r = np.zeros(3)
                mujoco.mju_quat2Vel(e_r, quat, 1.0)
                mujoco.mj_jacSite(m, d, jacp, jacr, sid)
                cols = self.leg_v[5 * leg : 5 * leg + 5]
                jac = np.vstack([jacp[:, cols], 0.05 * jacr[:, cols]])
                err = np.concatenate([e_p, 0.05 * e_r])
                dq = jac.T @ np.linalg.solve(jac @ jac.T + 1e-6 * np.eye(6), err)
                q[self.leg_q[5 * leg : 5 * leg + 5]] += dq
                worst = max(worst, float(np.linalg.norm(e_p)))
            if worst < 1e-5:
                break
        return q[self.leg_q].copy()

    def reference(self, phase: float, cmd: np.ndarray) -> np.ndarray:
        """Leg joint targets at ``phase`` (in [0,1)) for command ``cmd`` = (vx, vy, wz)."""
        x = (phase % 1.0) * self.params.n_phase
        i0 = int(np.floor(x)) % self.params.n_phase
        i1 = (i0 + 1) % self.params.n_phase
        f = x - np.floor(x)
        q0 = (1 - f) * self.q0[i0] + f * self.q0[i1]
        b = (1 - f) * self.basis[:, i0] + f * self.basis[:, i1]
        return np.asarray(q0 + np.asarray(cmd, dtype=float) @ b)


# ---------------------------------------------------------------- head / mouth "show" motions

SHOW_MOTIONS = ("idle", "look_around", "nod", "curious", "quack")
# head command = offsets from HOME for (neck_pitch, head_pitch, head_yaw, head_roll)
HEAD_LOW = np.array([-0.4, -0.4, -1.0, -0.3])
HEAD_HIGH = np.array([0.4, 0.4, 1.0, 0.3])


def show_motion(name: str, t: float) -> tuple[np.ndarray, float]:
    """Head command (offsets from HOME) and mouth target at time ``t`` of a show motion."""
    head = np.zeros(4)
    mouth = 0.0
    w = 2 * np.pi
    if name == "idle":
        head[1] = 0.05 * np.sin(w * 0.3 * t)
    elif name == "look_around":
        head[2] = 0.9 * np.sin(w * 0.25 * t)
        head[1] = -0.1 + 0.1 * np.sin(w * 0.5 * t)
    elif name == "nod":
        head[1] = 0.3 * np.sin(w * 1.0 * t)
        head[0] = 0.1 * np.sin(w * 1.0 * t)
    elif name == "curious":
        head[3] = 0.25 * np.sin(w * 0.4 * t)
        head[0] = -0.2
        head[1] = 0.25
        head[2] = 0.3 * np.sin(w * 0.2 * t)
    elif name == "quack":
        mouth = float(0.25 * max(0.0, np.sin(w * 2.0 * t)))
        head[1] = 0.1 * np.sin(w * 2.0 * t)
    else:
        raise ValueError(f"unknown show motion {name!r}")
    return np.clip(head, HEAD_LOW, HEAD_HIGH), mouth
