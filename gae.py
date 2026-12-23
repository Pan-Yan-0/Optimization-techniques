"""Generalized Advantage Estimation (GAE) and trajectory rollout collector.

Corresponds to Section 2 & 3 of the report:
  delta_t = r_t + gamma * V(s_{t+1}) * (1 - terminated_t) - V(s_t)
  A_t^{GAE} = sum_{l=0}^{T-t-1} (gamma * lambda)^l * delta_{t+l}
  R_t^{target} = A_t^{GAE} + V(s_t)
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    next_values: np.ndarray,
    terminateds: np.ndarray,
    dones: np.ndarray,
    gamma: float = 0.99,
    lam: float = 0.95,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute GAE(lambda) advantages and lambda-returns.

    Note: distinguishes `terminated` (true MDP terminal state, bootstrap=0)
    from `truncated` (time-limit cut-off, bootstrap V(s_{t+1}) kept).
    """
    n = len(rewards)
    advantages = np.zeros(n, dtype=np.float64)
    gae = 0.0
    for t in reversed(range(n)):
        non_terminal = 0.0 if terminateds[t] else 1.0
        not_done = 0.0 if dones[t] else 1.0
        delta = rewards[t] + gamma * next_values[t] * non_terminal - values[t]
        gae = delta + gamma * lam * not_done * gae
        advantages[t] = gae
    returns = advantages + values
    return advantages, returns


def collect_rollout(
    env,
    policy,
    value_net,
    num_steps: int,
    rng: np.random.Generator,
    gamma: float = 0.99,
    lam: float = 0.95,
    obs_scale: np.ndarray | None = None,
    reward_scale: float = 1.0,
) -> Tuple[Dict[str, np.ndarray], List[float]]:
    """Collect a fixed-size batch of environment transitions using current policy."""
    obs_list, act_list, logp_list, rew_list = [], [], [], []
    val_list, next_val_list, term_list, done_list = [], [], [], []
    ep_returns: List[float] = []

    obs, _ = env.reset()
    ep_ret = 0.0

    for _ in range(num_steps):
        obs_in = obs / obs_scale if obs_scale is not None else obs
        action, log_prob = policy.sample_action(obs_in, rng, deterministic=False)
        val = float(value_net.predict(obs_in[None, :])[0])

        next_obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        next_obs_in = next_obs / obs_scale if obs_scale is not None else next_obs
        next_val = float(value_net.predict(next_obs_in[None, :])[0])

        obs_list.append(obs_in)
        act_list.append(action)
        logp_list.append(log_prob)
        rew_list.append(reward * reward_scale)
        val_list.append(val)
        next_val_list.append(next_val)
        term_list.append(terminated)
        done_list.append(done)

        ep_ret += reward
        obs = next_obs

        if done:
            ep_returns.append(ep_ret)
            obs, _ = env.reset()
            ep_ret = 0.0

    obs_arr = np.asarray(obs_list, dtype=np.float64)
    act_arr = np.asarray(act_list, dtype=np.int64 if policy.is_discrete else np.float64)
    logp_arr = np.asarray(logp_list, dtype=np.float64)
    rew_arr = np.asarray(rew_list, dtype=np.float64)
    val_arr = np.asarray(val_list, dtype=np.float64)
    next_val_arr = np.asarray(next_val_list, dtype=np.float64)
    term_arr = np.asarray(term_list, dtype=bool)
    done_arr = np.asarray(done_list, dtype=bool)

    adv_arr, ret_arr = compute_gae(
        rewards=rew_arr,
        values=val_arr,
        next_values=next_val_arr,
        terminateds=term_arr,
        dones=done_arr,
        gamma=gamma,
        lam=lam,
    )
    adv_norm = (adv_arr - np.mean(adv_arr)) / (np.std(adv_arr) + 1e-8)

    batch = {
        "obs": obs_arr,
        "actions": act_arr,
        "log_probs": logp_arr,
        "advantages": adv_norm,
        "raw_advantages": adv_arr,
        "returns": ret_arr,
    }
    return batch, ep_returns
