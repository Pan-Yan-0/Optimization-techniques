"""Trust Region Policy Optimization (TRPO, Schulman et al., 2015).

Constrained optimization problem (Eq. TRPO-Prob):
    max_theta  L_{theta_old}(theta) = E_t[ (pi_theta(a_t|s_t) / pi_{theta_old}(a_t|s_t)) * A_hat_t ]
    s.t.       D_KL^{mean}(pi_{theta_old} || pi_theta) <= delta

Local quadratic approximation & solver:
  1. Surrogate gradient g = nabla_theta L_{theta_old}(theta)|_{theta_old}
  2. Conjugate Gradient (CG) solves (F + damping * I) x = g using exact Fisher-vector product
  3. Natural step size: beta = sqrt(2 * delta / (x^T F x)), full_step = beta * x
  4. Backtracking line search: shrink alpha^j (j=0..max_bt) until L(theta_new) > L(theta_old) and KL <= delta
"""

from __future__ import annotations

from typing import Callable, Dict

import numpy as np


def conjugate_gradient(
    fvp_fn: Callable[[np.ndarray], np.ndarray],
    b: np.ndarray,
    n_iters: int = 10,
    residual_tol: float = 1e-10,
) -> np.ndarray:
    """Solve F x = b via Conjugate Gradient without forming Fisher matrix F."""
    x = np.zeros_like(b)
    r = b.copy()
    p = b.copy()
    rdotr = float(np.dot(r, r))
    for _ in range(n_iters):
        if rdotr < residual_tol:
            break
        fp = fvp_fn(p)
        p_fp = float(np.dot(p, fp))
        if p_fp <= 1e-12:
            break
        alpha = rdotr / p_fp
        x += alpha * p
        r -= alpha * fp
        new_rdotr = float(np.dot(r, r))
        beta = new_rdotr / (rdotr + 1e-12)
        p = r + beta * p
        rdotr = new_rdotr
    return x


class TRPO:
    """Trust Region Policy Optimization with exact FVP, CG, and backtracking line search."""

    def __init__(
        self,
        policy,
        value_net,
        delta: float = 0.01,
        cg_iters: int = 10,
        damping: float = 1e-2,
        backtrack_coeff: float = 0.5,
        backtrack_iters: int = 10,
        vf_epochs: int = 10,
        vf_batch_size: int = 64,
    ) -> None:
        self.policy = policy
        self.value_net = value_net
        self.delta = delta
        self.cg_iters = cg_iters
        self.damping = damping
        self.backtrack_coeff = backtrack_coeff
        self.backtrack_iters = backtrack_iters
        self.vf_epochs = vf_epochs
        self.vf_batch_size = vf_batch_size

    def _surrogate_objective(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        old_log_probs: np.ndarray,
        advantages: np.ndarray,
    ) -> float:
        new_log_probs, _, _, _ = self.policy.log_prob_and_entropy(obs, actions)
        ratio = np.exp(np.clip(new_log_probs - old_log_probs, -20.0, 20.0))
        return float(np.mean(ratio * advantages))

    def update(self, batch: Dict[str, np.ndarray], rng: np.random.Generator) -> Dict[str, float]:
        obs = batch["obs"]
        actions = batch["actions"]
        old_log_probs = batch["log_probs"]
        advantages = batch["advantages"]
        returns = batch["returns"]

        old_params = self.policy.get_flat_params()
        old_dist = self.policy.get_dist_params(obs)
        _, entropy, _, _ = self.policy.log_prob_and_entropy(obs, actions)
        old_surr = self._surrogate_objective(obs, actions, old_log_probs, advantages)

        # Step 1: First-order gradient of surrogate objective at theta_old
        g = self.policy.grad_log_prob_weighted(
            obs=obs, actions=actions, weights=advantages, ent_coef=0.0
        )

        # Step 2: Solve F x = g via Conjugate Gradient with exact Fisher-vector product
        fvp_fn = lambda v: self.policy.fisher_vector_product(obs, v, damping=self.damping)
        step_dir = conjugate_gradient(fvp_fn, g, n_iters=self.cg_iters)

        # Step 3: Natural gradient step scale beta = sqrt(2 * delta / (x^T F x))
        shs = float(np.dot(step_dir, fvp_fn(step_dir)))
        if shs <= 1e-12 or not np.isfinite(shs):
            v_loss = self.value_net.update(
                obs, returns, epochs=self.vf_epochs, batch_size=self.vf_batch_size, rng=rng
            )
            return {
                "kl": 0.0,
                "entropy": float(np.mean(entropy)),
                "v_loss": float(v_loss),
                "backtrack_steps": 0.0,
                "accepted": 0.0,
            }

        step_size = float(np.sqrt(2.0 * self.delta / (shs + 1e-12)))
        full_step = step_size * step_dir

        # Step 4: Backtracking line search enforcing empirical KL <= delta and surrogate gain > 0
        accepted = False
        final_kl = 0.0
        bt_steps = 0
        for j in range(self.backtrack_iters):
            bt_steps = j
            cand_params = old_params + (self.backtrack_coeff ** j) * full_step
            self.policy.set_flat_params(cand_params)
            cand_kl = self.policy.kl_divergence(obs, old_dist)
            cand_surr = self._surrogate_objective(obs, actions, old_log_probs, advantages)
            if cand_surr > old_surr and cand_kl <= self.delta:
                accepted = True
                final_kl = cand_kl
                break

        if not accepted:
            self.policy.set_flat_params(old_params)
            final_kl = 0.0

        v_loss = self.value_net.update(
            obs, returns, epochs=self.vf_epochs, batch_size=self.vf_batch_size, rng=rng
        )
        return {
            "kl": float(final_kl),
            "entropy": float(np.mean(entropy)),
            "v_loss": float(v_loss),
            "backtrack_steps": float(bt_steps),
            "accepted": 1.0 if accepted else 0.0,
        }
