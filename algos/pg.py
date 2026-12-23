"""Vanilla Policy Gradient (PG / REINFORCE with GAE Baseline).

Optimization objective (Eq. PG-Obj):
    J(theta) = E_{tau ~ pi_theta}[ sum_t gamma^t r_t ]
Policy gradient estimate (Eq. PG-Grad):
    g_hat = (1/N) sum_{t=1}^N nabla_theta log pi_theta(a_t | s_t) * A_hat_t + c_ent * nabla_theta H(pi_theta(.|s_t))
Parameter update:
    Single-step first-order ascent per rollout batch using Adam (no trust-region constraint).
"""

from __future__ import annotations

from typing import Dict

import numpy as np

from networks import AdamOptimizer


class VanillaPG:
    """First-order Policy Gradient with GAE value baseline."""

    def __init__(
        self,
        policy,
        value_net,
        pi_lr: float = 3e-3,
        ent_coef: float = 0.01,
        vf_epochs: int = 10,
        vf_batch_size: int = 64,
    ) -> None:
        self.policy = policy
        self.value_net = value_net
        self.ent_coef = ent_coef
        self.vf_epochs = vf_epochs
        self.vf_batch_size = vf_batch_size
        self.pi_opt = AdamOptimizer(policy.num_params, lr=pi_lr, max_grad_norm=0.5)

    def update(self, batch: Dict[str, np.ndarray], rng: np.random.Generator) -> Dict[str, float]:
        obs = batch["obs"]
        actions = batch["actions"]
        advantages = batch["advantages"]
        returns = batch["returns"]

        old_dist = self.policy.get_dist_params(obs)
        _, entropy, _, _ = self.policy.log_prob_and_entropy(obs, actions)

        # Eq. (PG-Grad): g_hat = E[ nabla log pi(a|s) * A_hat ] + c_ent * nabla H
        grad = self.policy.grad_log_prob_weighted(
            obs=obs,
            actions=actions,
            weights=advantages,
            ent_coef=self.ent_coef,
        )
        old_params = self.policy.get_flat_params()
        new_params = self.pi_opt.step(old_params, grad, maximize=True)
        self.policy.set_flat_params(new_params)

        kl = self.policy.kl_divergence(obs, old_dist)
        v_loss = self.value_net.update(
            obs, returns, epochs=self.vf_epochs, batch_size=self.vf_batch_size, rng=rng
        )
        return {
            "kl": float(kl),
            "entropy": float(np.mean(entropy)),
            "v_loss": float(v_loss),
            "grad_norm": float(np.linalg.norm(grad)),
        }
