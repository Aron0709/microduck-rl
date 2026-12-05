"""Gymnasium environment: the Microduck tracks a procedural gait, velocity and head commands.

Following Grandia et al. (RSS 2024), the policy is conditioned on the gait phase, a walking
command and a head (show) command, and is rewarded for imitating the kinematic reference while
tracking the commands. Here the policy outputs *residuals* on top of the reference joint targets,
which are sent through a simulated XL330 servo model (see actuator.py).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import gymnasium as gym
import mujoco
import numpy as np

from duck_robot.actuator import ServoModel, default_params
from duck_robot.gait import (
    DEFAULT_GAIT,
    HEAD_HIGH,
    HEAD_LOW,
    SHOW_MOTIONS,
    GaitGenerator,
    show_motion,
)
from duck_robot.model import (
    FEET_SITES,
    HOME_Q,
    JOINT_NAMES,
    N_HEAD,
    N_LEG,
    N_POLICY,
    TRUNK,
    joint_addresses,
    load_model,
    set_rough_terrain,
    set_step,
)

CTRL_DT = 0.02  # 50 Hz policy, like microduck_rl
SPAWN_Z = 0.122
FALL_HEIGHT = 0.07
CMD_LOW = np.array([-0.15, -0.1, -0.8])
CMD_HIGH = np.array([0.25, 0.1, 0.8])
FOOT_REST_Z = 0.0  # m, foot-site (sole) height above the ground with the foot flat (stance)
FOOT_CONTACT_Z = 0.005  # m, clearance below which a stance foot counts as touching the ground
OBS_DIM = 3 + 3 + N_POLICY * 3 + 3 + N_HEAD + 2


@lru_cache(maxsize=1)
def gait_generator() -> GaitGenerator:
    return GaitGenerator(DEFAULT_GAIT)


@dataclass
class EnvConfig:
    terrain: str = "flat"  # flat | rough | step
    randomize: bool = True  # domain randomization of physics + servos
    pushes: bool = True  # random velocity pushes during the episode
    max_push: float = 0.35  # m/s, magnitude of a random push (velocity change of the trunk)
    push_interval: tuple[float, float] = (2.0, 4.0)  # s
    rough_max_height: float = 0.02  # m, upper bound of the sampled heightfield amplitude
    rough_prob: float = 0.5  # fraction of training episodes on rough ground (terrain='rough')
    step_height: float = 0.0  # m (terrain='step')
    step_distance: float = 0.25  # m
    # training terrain mix (terrain='rough' + randomize): fraction of episodes with a sharp step
    # instead of bumps; height ~ U(0.5 cm, step_max), up or down, at a random distance ahead
    step_prob: float = 0.0
    step_max: float = 0.02  # m
    step_down_prob: float = 0.3  # of the step episodes: spawn on top of the box and step down
    max_steps: int = 1000  # 20 s
    residual_scale: float = 0.3  # rad
    obs_noise: bool = True
    head_commands: bool = True
    fixed_command: tuple[float, float, float] | None = None
    fixed_show: str | None = None
    random_yaw: bool = True
    # optional shaping (training only, 0 = off): reward swing-foot clearance above the ground
    # under the foot, saturating at clearance_target, weighted by the reference swing lift
    foot_clearance: float = 0.0
    clearance_target: float = 0.03  # m
    # optional penalty on horizontal foot velocity of a stance foot that touches the ground
    foot_drag: float = 0.0


class DuckEnv(gym.Env[np.ndarray, np.ndarray]):
    metadata = {"render_modes": ["rgb_array"], "render_fps": int(1 / CTRL_DT)}

    def __init__(self, config: EnvConfig | None = None, render_mode: str | None = None):
        self.cfg = config or EnvConfig()
        self.render_mode = render_mode
        self.model = load_model("flat" if self.cfg.terrain == "flat" else "rough")
        self.data = mujoco.MjData(self.model)
        self.gait = gait_generator()
        self.n_sub = int(round(CTRL_DT / self.model.opt.timestep))
        self.qadr, self.vadr, self.aid = joint_addresses(self.model)
        self.trunk_id = self.model.body(TRUNK).id
        self.jnt_low = np.array([self.model.joint(n).range[0] for n in JOINT_NAMES])
        self.jnt_high = np.array([self.model.joint(n).range[1] for n in JOINT_NAMES])
        self.servo = ServoModel(default_params())
        self.nominal_servo = default_params()
        self._mass0 = self.model.body_mass.copy()
        self._inertia0 = self.model.body_inertia.copy()
        self._ipos0 = self.model.body_ipos.copy()
        self._friction0 = self.model.geom_friction.copy()
        self.total_mass = float(self._mass0.sum())
        self.default_q = HOME_Q.copy()
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (OBS_DIM,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (N_POLICY,), np.float32)
        self._renderer: mujoco.Renderer | None = None
        self._rng = np.random.default_rng()
        self.phase = 0.0
        self.t = 0.0
        self.steps = 0
        self.cmd = np.zeros(3)
        self.head_cmd = np.zeros(N_HEAD)
        self.mouth_cmd = 0.0
        self.prev_action = np.zeros(N_POLICY)
        self.target = self.default_q.copy()
        self.next_push = np.inf
        self.next_cmd_change = np.inf
        self.next_head_change = np.inf
        self.show_name: str | None = None
        self.show_t0 = 0.0
        self.fallen = False
        self.cam_azimuth = 140.0
        self.step_episode = False
        self._spawn_dz = 0.0
        self.foot_sids = [self.model.site(n).id for n in FEET_SITES]
        self._prev_feet = np.zeros((2, 3))

    # ------------------------------------------------------------------ helpers
    def _randomize(self) -> None:
        m, rng = self.model, self._rng
        m.body_mass[:] = self._mass0
        m.body_inertia[:] = self._inertia0
        m.body_ipos[:] = self._ipos0
        m.geom_friction[:] = self._friction0
        params = self.nominal_servo.copy()
        if self.cfg.randomize:
            n = len(JOINT_NAMES)
            scale = rng.uniform(0.9, 1.1, m.nbody)  # +-10% mass and inertia per body
            m.body_mass[:] = self._mass0 * scale
            m.body_inertia[:] = self._inertia0 * scale[:, None]
            m.body_ipos[self.trunk_id] = self._ipos0[self.trunk_id] + rng.uniform(-0.008, 0.008, 3)
            m.geom_friction[:, 0] = self._friction0[:, 0] * rng.uniform(0.5, 1.3)
            params.kp *= rng.uniform(0.8, 1.2, n)
            params.kd *= rng.uniform(0.7, 1.3, n)
            params.tau_max *= rng.uniform(0.8, 1.1, n)
            params.backlash = rng.uniform(0.0, 0.045, n)
            params.latency_steps = int(rng.integers(0, 5))  # 0-16 ms
        self.servo = ServoModel(params)

    def _terrain(self) -> None:
        cfg, rng = self.cfg, self._rng
        self.step_episode = False
        self._spawn_dz = 0.0
        if cfg.terrain == "flat":
            return
        if (
            cfg.terrain == "rough"
            and cfg.randomize
            and cfg.step_prob > 0
            and rng.uniform() < cfg.step_prob
        ):
            # sharp-edged step episode (flat heightfield + box)
            self.step_episode = True
            h = rng.uniform(0.005, max(cfg.step_max, 0.005))
            set_rough_terrain(self.model, rng, 0.0)
            if rng.uniform() < cfg.step_down_prob:
                # box spans [d - 2*half_len, d]: the duck starts on top and steps down at x = d
                d = rng.uniform(0.15, 0.45)
                half_len = float(self.model.geom_size[self.model.geom("step").id][0])
                set_step(self.model, h, d - 2 * half_len)
                self._spawn_dz = h
            else:  # step up at x = d (and down again at the far end, 0.6 m later)
                set_step(self.model, h, rng.uniform(0.15, 0.5))
            return
        if cfg.terrain == "rough":
            if cfg.randomize:
                h = (
                    rng.uniform(0.0, cfg.rough_max_height)
                    if rng.uniform() < cfg.rough_prob
                    else 0.0
                )
            else:
                h = cfg.rough_max_height
            set_rough_terrain(self.model, rng, h)
            set_step(self.model, 0.0, 0.0)
        else:
            set_rough_terrain(self.model, rng, 0.0)
            set_step(self.model, cfg.step_height, cfg.step_distance)

    def _sample_command(self) -> None:
        if self.cfg.fixed_command is not None:
            self.cmd = np.array(self.cfg.fixed_command, dtype=float)
            self.next_cmd_change = np.inf
            return
        rng = self._rng
        if self.step_episode:  # forward-biased so the duck actually reaches the edge
            self.cmd = np.array(
                [rng.uniform(0.08, CMD_HIGH[0]), rng.uniform(-0.03, 0.03), rng.uniform(-0.2, 0.2)]
            )
            self.next_cmd_change = self.t + rng.uniform(2.0, 5.0)
            return
        if rng.uniform() < 0.15:
            self.cmd = np.zeros(3)
        else:
            self.cmd = rng.uniform(CMD_LOW, CMD_HIGH)
            if rng.uniform() < 0.4:
                self.cmd[1] = 0.0
            if rng.uniform() < 0.4:
                self.cmd[2] = 0.0
        self.next_cmd_change = self.t + rng.uniform(2.0, 5.0)

    def _sample_head(self) -> None:
        rng = self._rng
        self.show_t0 = self.t
        if self.cfg.fixed_show is not None:
            self.show_name = self.cfg.fixed_show
            self.next_head_change = np.inf
            return
        if not self.cfg.head_commands:
            self.show_name = "idle"
            self.next_head_change = np.inf
            return
        if rng.uniform() < 0.5:
            self.show_name = None
            self.head_cmd = rng.uniform(HEAD_LOW, HEAD_HIGH)
        else:
            self.show_name = str(rng.choice(SHOW_MOTIONS))
        self.next_head_change = self.t + rng.uniform(1.5, 4.0)

    def _update_head(self) -> None:
        if self.show_name is not None:
            self.head_cmd, self.mouth_cmd = show_motion(self.show_name, self.t - self.show_t0)
        else:
            self.mouth_cmd = 0.0

    def set_command(self, cmd: np.ndarray, show: str | None = None) -> None:
        """Externally override the walking command (and optionally the show motion)."""
        self.cmd = np.asarray(cmd, dtype=float)
        self.next_cmd_change = np.inf
        if show is not None:
            if show != self.show_name:
                self.show_t0 = self.t
            self.show_name = show
            self.next_head_change = np.inf

    def push(self, dv: np.ndarray) -> None:
        """Velocity push: add ``dv`` (m/s, world xy) to the trunk velocity, as in microduck_rl."""
        self.data.qvel[0:2] += np.asarray(dv, dtype=float)[:2]

    def gravity_body(self) -> np.ndarray:
        rot = self.data.xmat[self.trunk_id].reshape(3, 3)
        return rot.T @ np.array([0.0, 0.0, -1.0])

    def _obs(self) -> np.ndarray:
        d = self.data
        q = d.qpos[self.qadr[:N_POLICY]] - self.default_q[:N_POLICY]
        qd = d.qvel[self.vadr[:N_POLICY]].copy()
        gyro = d.qvel[3:6].copy()  # trunk angular velocity in the body frame (IMU gyro)
        grav = self.gravity_body()
        if self.cfg.obs_noise:
            rng = self._rng
            q = q + rng.normal(0, 0.01, q.shape)
            qd = qd + rng.normal(0, 0.2, qd.shape)
            gyro = gyro + rng.normal(0, 0.05, 3)
            grav = grav + rng.normal(0, 0.02, 3)
        ph = 2 * np.pi * self.phase
        obs = np.concatenate(
            [
                grav,
                gyro * 0.25,
                q,
                qd * 0.05,
                self.prev_action,
                self.cmd * np.array([4.0, 4.0, 1.0]),
                self.head_cmd,
                [np.sin(ph), np.cos(ph)],
            ]
        )
        return obs.astype(np.float32)

    def reference(self) -> np.ndarray:
        return self.gait.reference(self.phase, self.cmd)

    def ground_height(self, xy: np.ndarray | None = None) -> float:
        """Ground height under the trunk, or under the world point ``xy`` (0 on flat ground)."""
        if self.cfg.terrain == "flat":
            return 0.0
        x, y = (self.data.qpos[0], self.data.qpos[1]) if xy is None else (xy[0], xy[1])
        m = self.model
        hid = m.hfield("terrain").id
        sx, sy, sz, _ = m.hfield_size[hid]
        nrow, ncol = m.hfield_nrow[hid], m.hfield_ncol[hid]
        c = int(np.clip(round((x + sx) / (2 * sx) * (ncol - 1)), 0, ncol - 1))
        r = int(np.clip(round((y + sy) / (2 * sy) * (nrow - 1)), 0, nrow - 1))
        h = float(m.hfield_data[r * ncol + c]) * sz
        gid = m.geom("step").id
        px, py, pz = m.geom_pos[gid]
        hx, hy, hz = m.geom_size[gid]
        if abs(x - px) < hx and abs(y - py) < hy:
            h = max(h, pz + hz)
        return h

    def feet_pos(self) -> np.ndarray:
        return np.array([self.data.site_xpos[i] for i in self.foot_sids])

    @staticmethod
    def swing_lift(phase: float) -> np.ndarray:
        """Reference lift profile (0..1) per foot: left swings in [0, 0.5), right in [0.5, 1)."""
        out = np.zeros(2)
        for leg, offset in ((0, 0.0), (1, 0.5)):
            s = (phase - offset) % 1.0
            if s < 0.5:
                out[leg] = np.sin(np.pi * s / 0.5)
        return out

    def foot_terms(self, phase: float) -> tuple[float, float]:
        """(clearance reward in [0, 1], drag penalty) for the gait ``phase`` of this step."""
        feet = self.feet_pos()
        clear = np.array([f[2] - self.ground_height(f) - FOOT_REST_Z for f in feet])
        lift = self.swing_lift(phase)
        r = np.clip(clear, 0.0, self.cfg.clearance_target) / self.cfg.clearance_target
        r_clear = float(np.sum(lift * r) / max(np.sum(lift), 1e-6)) if lift.sum() > 0 else 0.0
        v = (feet[:, :2] - self._prev_feet[:, :2]) / CTRL_DT
        touching = (lift == 0.0) & (clear < FOOT_CONTACT_Z)
        p_drag = float(np.sum(touching * np.sum(v**2, axis=1)) / 0.01)
        self._prev_feet = feet
        return r_clear, p_drag

    def yaw_rot(self) -> np.ndarray:
        rot = self.data.xmat[self.trunk_id].reshape(3, 3)
        yaw = np.arctan2(rot[1, 0], rot[0, 0])
        c, s = np.cos(yaw), np.sin(yaw)
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

    # ------------------------------------------------------------------ gym API
    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._randomize()
        self._terrain()
        d = self.data
        mujoco.mj_resetData(self.model, d)
        self.t = 0.0
        self.steps = 0
        self.phase = 0.0
        self.fallen = False
        q0 = self.default_q.copy()
        if self.cfg.randomize:
            q0[:N_LEG] += self._rng.normal(0, 0.02, N_LEG)
        d.qpos[2] = SPAWN_Z + self._spawn_dz
        yaw = (
            self._rng.uniform(-np.pi, np.pi)
            if (self.cfg.random_yaw and self.cfg.terrain == "flat")
            else 0.0
        )
        d.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        d.qpos[self.qadr] = q0
        mujoco.mj_forward(self.model, d)
        self.target = q0.copy()
        self.servo.reset(self.target)
        self._prev_feet = self.feet_pos()
        self._sample_command()
        self._sample_head()
        self._update_head()
        self.prev_action = np.zeros(N_POLICY)
        lo, hi = self.cfg.push_interval
        self.next_push = self._rng.uniform(lo, hi) if self.cfg.pushes else np.inf
        return self._obs(), {}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        a = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        cfg = self.cfg
        if self.t >= self.next_cmd_change:
            self._sample_command()
        if self.t >= self.next_head_change:
            self._sample_head()
        self._update_head()
        if self.t >= self.next_push:
            ang = self._rng.uniform(-np.pi, np.pi)
            mag = self._rng.uniform(0.0, cfg.max_push)
            self.push(mag * np.array([np.cos(ang), np.sin(ang)]))
            lo, hi = cfg.push_interval
            self.next_push = self.t + self._rng.uniform(lo, hi)

        q_ref = self.reference()
        ref_phase = self.phase
        target = np.empty(len(JOINT_NAMES))
        target[:N_LEG] = q_ref + cfg.residual_scale * a[:N_LEG]
        head_ref = self.default_q[N_LEG:N_POLICY] + self.head_cmd
        target[N_LEG:N_POLICY] = head_ref + cfg.residual_scale * a[N_LEG:N_POLICY]
        target[N_POLICY:] = self.mouth_cmd
        self.target = np.clip(target, self.jnt_low, self.jnt_high)

        d = self.data
        torque_sq = self.simulate(self.target)
        self.steps += 1
        self.phase = (self.phase + CTRL_DT / DEFAULT_GAIT.period) % 1.0

        # ---------------- reward
        grav = self.gravity_body()
        v_local = self.yaw_rot().T @ d.qvel[0:3]
        wz = float(d.qvel[5])
        q = d.qpos[self.qadr]
        r_vel = np.exp(-np.sum((v_local[:2] - self.cmd[:2]) ** 2) / 0.01)
        r_yaw = np.exp(-((wz - self.cmd[2]) ** 2) / 0.1)
        r_imit = np.exp(-5.0 * np.sum((q[:N_LEG] - q_ref) ** 2))
        head_err = q[N_LEG:N_POLICY] - head_ref
        r_head = np.exp(-10.0 * np.sum(head_err**2))
        r_up = np.exp(-20.0 * np.sum(grav[:2] ** 2))
        p_rate = np.sum((a - self.prev_action) ** 2)
        p_torque = torque_sq / self.n_sub
        p_angvel = np.sum(d.qvel[3:5] ** 2)
        reward = (
            (
                1.0 * r_vel
                + 0.5 * r_yaw
                + 1.0 * r_imit
                + 0.5 * r_head
                + 0.3 * r_up
                + 0.2
                - 0.05 * p_rate
                - 0.05 * p_torque
                - 0.01 * p_angvel
            )
            * CTRL_DT
            * 10
        )
        if cfg.foot_clearance > 0 or cfg.foot_drag > 0:
            r_clear, p_drag = self.foot_terms(ref_phase)
            reward += (cfg.foot_clearance * r_clear - cfg.foot_drag * p_drag) * CTRL_DT * 10
        self.prev_action = a

        height = d.qpos[2] - self.ground_height()
        self.fallen = bool(height < FALL_HEIGHT or grav[2] > -0.5)
        truncated = self.steps >= cfg.max_steps
        info = {
            "v_local": v_local[:2].copy(),
            "wz": wz,
            "cmd": self.cmd.copy(),
            "head_err": float(np.sqrt(np.mean(head_err**2))),
            "fallen": self.fallen,
        }
        return self._obs(), float(reward), self.fallen, truncated, info

    def simulate(self, target: np.ndarray) -> float:
        """Advance one control period with joint ``target`` through the servo model.

        Returns the mean squared torque of the policy joints (for the reward)."""
        d = self.data
        self.target = target
        torque_sq = 0.0
        for _ in range(self.n_sub):
            tau = self.servo.torque(target, d.qpos[self.qadr], d.qvel[self.vadr])
            d.ctrl[self.aid] = tau
            mujoco.mj_step(self.model, d)
            torque_sq += float(np.sum(tau[:N_POLICY] ** 2))
        self.t += CTRL_DT
        return torque_sq

    def render(self) -> np.ndarray | None:  # type: ignore[override]
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, 360, 480)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = self.data.qpos[0:3] + np.array([0.0, 0.0, 0.0])
        cam.distance = 0.75
        cam.azimuth = self.cam_azimuth
        cam.elevation = -15
        self._renderer.update_scene(self.data, cam)
        return self._renderer.render()

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
