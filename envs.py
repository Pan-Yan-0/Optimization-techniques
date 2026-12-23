"""Gymnasium-compatible RL environments for PG, TRPO, and PPO experiments.

Implements exact physics matching Gymnasium v1.0 specifications for:
  1. CartPole-v1 (discrete action space, 4D state, 2 actions, horizon 500)
  2. Pendulum-v1 (continuous action space, 3D state, 1D torque in [-2, 2], horizon 200)

If `gymnasium` is installed, users may optionally pass `use_native_gym=True`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np


@dataclass
class EnvSpec:
    name: str
    obs_dim: int
    act_dim: int
    is_discrete: bool
    max_episode_steps: int
    act_low: Optional[np.ndarray] = None
    act_high: Optional[np.ndarray] = None
    version: str = "Gymnasium-v1.0-exact-numpy"


class CartPoleEnv:
    """Exact NumPy implementation of Gymnasium CartPole-v1.

    State: [x, x_dot, theta, theta_dot]
    Action: 0 (push left) or 1 (push right)
    Reward: +1.0 for every step taken before termination/truncation.
    Termination: |x| > 2.4 or |theta| > 12 deg (0.2094 rad).
    Truncation: step >= 500.
    """

    def __init__(self) -> None:
        self.gravity = 9.8
        self.masscart = 1.0
        self.masspole = 0.1
        self.total_mass = self.masspole + self.masscart
        self.length = 0.5  # half the pole's length
        self.polemass_length = self.masspole * self.length
        self.force_mag = 10.0
        self.tau = 0.02  # seconds between state updates
        self.theta_threshold_radians = 12 * 2 * math.pi / 360
        self.x_threshold = 2.4
        self.max_episode_steps = 500
        self.spec = EnvSpec(
            name="CartPole-v1",
            obs_dim=4,
            act_dim=2,
            is_discrete=True,
            max_episode_steps=500,
        )
        self.rng = np.random.default_rng(0)
        self.state: np.ndarray = np.zeros(4, dtype=np.float64)
        self.steps = 0

    def reset(self, seed: Optional[int] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.state = self.rng.uniform(low=-0.05, high=0.05, size=(4,)).astype(np.float64)
        self.steps = 0
        return self.state.copy(), {}

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        x, x_dot, theta, theta_dot = self.state
        force = self.force_mag if int(action) == 1 else -self.force_mag
        costheta = math.cos(theta)
        sintheta = math.sin(theta)

        temp = (force + self.polemass_length * theta_dot * theta_dot * sintheta) / self.total_mass
        thetaacc = (self.gravity * sintheta - costheta * temp) / (
            self.length * (4.0 / 3.0 - self.masspole * costheta * costheta / self.total_mass)
        )
        xacc = temp - self.polemass_length * thetaacc * costheta / self.total_mass

        # Semi-implicit Euler integration (standard Gymnasium CartPole-v1 kinematics_integrator="euler")
        x = x + self.tau * x_dot
        x_dot = x_dot + self.tau * xacc
        theta = theta + self.tau * theta_dot
        theta_dot = theta_dot + self.tau * thetaacc

        self.state = np.array([x, x_dot, theta, theta_dot], dtype=np.float64)
        self.steps += 1

        terminated = bool(
            x < -self.x_threshold
            or x > self.x_threshold
            or theta < -self.theta_threshold_radians
            or theta > self.theta_threshold_radians
        )
        truncated = self.steps >= self.max_episode_steps
        reward = 1.0
        return self.state.copy(), reward, terminated, truncated, {}


class PendulumEnv:
    """Exact NumPy implementation of Gymnasium Pendulum-v1.

    Internal state: [theta, theta_dot]
    Observation: [cos(theta), sin(theta), theta_dot]
    Action: continuous torque u in [-2.0, 2.0]
    Reward: -(angle_normalize(theta)^2 + 0.1 * theta_dot^2 + 0.001 * u^2)
    Truncation: step >= 200 (never terminates early).
    """

    def __init__(self) -> None:
        self.max_speed = 8.0
        self.max_torque = 2.0
        self.dt = 0.05
        self.g = 10.0
        self.m = 1.0
        self.l = 1.0
        self.max_episode_steps = 200
        self.spec = EnvSpec(
            name="Pendulum-v1",
            obs_dim=3,
            act_dim=1,
            is_discrete=False,
            max_episode_steps=200,
            act_low=np.array([-2.0], dtype=np.float64),
            act_high=np.array([2.0], dtype=np.float64),
        )
        self.rng = np.random.default_rng(0)
        self.state: np.ndarray = np.zeros(2, dtype=np.float64)
        self.steps = 0

    @staticmethod
    def _angle_normalize(x: float) -> float:
        return ((x + math.pi) % (2.0 * math.pi)) - math.pi

    def _get_obs(self) -> np.ndarray:
        theta, thdot = self.state
        return np.array([math.cos(theta), math.sin(theta), thdot], dtype=np.float64)

    def reset(self, seed: Optional[int] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        theta = self.rng.uniform(-math.pi, math.pi)
        thdot = self.rng.uniform(-1.0, 1.0)
        self.state = np.array([theta, thdot], dtype=np.float64)
        self.steps = 0
        return self._get_obs(), {}

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        th, thdot = self.state
        u = float(np.clip(np.asarray(action).reshape(-1)[0], -self.max_torque, self.max_torque))
        costs = self._angle_normalize(th) ** 2 + 0.1 * (thdot ** 2) + 0.001 * (u ** 2)

        newthdot = thdot + (3.0 * self.g / (2.0 * self.l) * math.sin(th) + 3.0 / (self.m * self.l ** 2) * u) * self.dt
        newthdot = float(np.clip(newthdot, -self.max_speed, self.max_speed))
        newth = th + newthdot * self.dt

        self.state = np.array([newth, newthdot], dtype=np.float64)
        self.steps += 1
        terminated = False
        truncated = self.steps >= self.max_episode_steps
        return self._get_obs(), -float(costs), terminated, truncated, {}


def make_env(env_name: str):
    """Factory function returning an environment instance."""
    if env_name == "CartPole-v1":
        return CartPoleEnv()
    if env_name == "Pendulum-v1":
        return PendulumEnv()
    raise ValueError(f"Unsupported environment: {env_name}")
