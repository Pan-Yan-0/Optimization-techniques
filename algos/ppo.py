"""Proximal Policy Optimization (PPO-Clip, Schulman et al., 2017).

Clipped surrogate objective (Eq. PPO-Clip):
    r_t(theta) = pi_theta(a_t|s_t) / pi_{theta_old}(a_t|s_t)
    L^{CLIP}(theta) = E_t[ min( r_t(theta) * A_hat_t, clip(r_t(theta), 1 - eps, 1 + eps) * A_hat_t ) ]
Total actor objective:
    L^{PPO}(theta) = L^{CLIP}(theta) + c_ent * E_t[ H(pi_theta(.|s_t)) ]
Solved via K epochs of mini-batch Adam updates (first-order only).
"""

from __future__ import annotations

from typing import Dict

import numpy as np

from networks import AdamOptimizer


class PPOClip:
    """PPO-Clip with multi-epoch mini-batch updates and empirical KL monitoring."""

    def __init__(
        self,
        policy,
        value_net,
        pi_lr: float = 3e-4,
        clip_eps: float = 0.2,
        update_epochs: int = 4,
        batch_size: int = 64,
        ent_coef: float = 0.01,
        vf_epochs: int = 10,
        vf_batch_size: int = 64,
    ) -> None:
        self.policy = policy
        self.value_net = value_net
        self.clip_eps = clip_eps
        self.update_epochs = update_epochs
        self.batch_size = batch_size
        self.ent_coef = ent_coef
        self.vf_epochs = vf_epochs
        self.vf_batch_size = vf_batch_size
        self.pi_opt = AdamOptimizer(policy.num_params, lr=pi_lr, max_grad_norm=0.5)

    def update(self, batch: Dict[str, np.ndarray], rng: np.random.Generator) -> Dict[str, float]:
        obs = batch["obs"]
        actions = batch["actions"]
        old_log_probs = batch["log_probs"]
        advantages = batch["advantages"]
        returns = batch["returns"]
        n = len(obs)

        old_dist = self.policy.get_dist_params(obs)
        clip_fracs = []
        entropies = []

        for _ in range(self.update_epochs):
            perm = rng.permutation(n)
            for start in range(0, n, self.batch_size):
                idx = perm[start:start + self.batch_size]
                b_obs = obs[idx]
                b_act = actions[idx]
                b_old_logp = old_log_probs[idx]
                b_adv = advantages[idx]

                new_logp, ent, _, _ = self.policy.log_prob_and_entropy(b_obs, b_act)
                ratio = np.exp(np.clip(new_logp - b_old_logp, -20.0, 20.0))

                # Piece-wise gradient of min(r * A, clip(r, 1-eps, 1+eps) * A):
                # Gradient w.r.t. log_pi is active (r * A) iff the unclipped term is active,
                # i.e. NOT ((A > 0 and r > 1+eps) or (A < 0 and r < 1-eps)).
                clipped_high = (b_adv > 0.0) & (ratio > 1.0 + self.clip_eps)
                clipped_low = (b_adv < 0.0) & (ratio < 1.0 - self.clip_eps)
                is_clipped = clipped_high | clipped_low
                active_weights = np.where(is_clipped, 0.0, ratio * b_adv)

                grad = self.policy.grad_log_prob_weighted(
                    obs=b_obs,
                    actions=b_act,
                    weights=active_weights,
                    ent_coef=self.ent_coef,
                )
                params = self.policy.get_flat_params()
                self.policy.set_flat_params(self.pi_opt.step(params, grad, maximize=True))

                clip_fracs.append(float(np.mean(is_clipped)))
                entropies.append(float(np.mean(ent)))

        kl = self.policy.kl_divergence(obs, old_dist)
        v_loss = self.value_net.update(
            obs, returns, epochs=self.vf_epochs, batch_size=self.vf_batch_size, rng=rng
        )
        return {
            "kl": float(kl),
            "entropy": float(np.mean(entropies)),
            "v_loss": float(v_loss),
            "clip_frac": float(np.mean(clip_fracs)),
        }
