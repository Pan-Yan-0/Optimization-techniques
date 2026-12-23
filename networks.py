"""Pure-NumPy Actor-Critic neural networks with analytical gradients and exact FVP.

Provides:
  - AdamOptimizer: standard Adam with optional gradient norm clipping
  - MLPBackbone: 2-hidden-layer Tanh MLP with orthogonal initialization,
                 analytical backward pass, and forward-mode JVP for TRPO FVP
  - CategoricalPolicy: softmax policy for discrete action spaces
  - GaussianPolicy: diagonal Gaussian policy for continuous action spaces
  - ValueNetwork: state-value estimator V_phi(s)
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np


def orthogonal_init(rng: np.random.Generator, shape: Tuple[int, int], gain: float = 1.0) -> np.ndarray:
    """Orthogonal matrix initialization (Saxe et al., 2014)."""
    rows, cols = shape
    a = rng.standard_normal((rows, cols))
    u, _, vt = np.linalg.svd(a, full_matrices=False)
    q = u if u.shape == (rows, cols) else vt
    return (gain * q).astype(np.float64)


class AdamOptimizer:
    """Adam optimizer operating on a flat parameter vector."""

    def __init__(
        self,
        num_params: int,
        lr: float = 3e-4,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        max_grad_norm: float = 0.5,
    ) -> None:
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.max_grad_norm = max_grad_norm
        self.m = np.zeros(num_params, dtype=np.float64)
        self.v = np.zeros(num_params, dtype=np.float64)
        self.t = 0

    def step(self, params: np.ndarray, grad: np.ndarray, maximize: bool = False) -> np.ndarray:
        g = -grad if maximize else grad
        if self.max_grad_norm is not None and self.max_grad_norm > 0:
            norm = float(np.linalg.norm(g))
            if norm > self.max_grad_norm:
                g = g * (self.max_grad_norm / (norm + 1e-12))
        self.t += 1
        self.m = self.beta1 * self.m + (1.0 - self.beta1) * g
        self.v = self.beta2 * self.v + (1.0 - self.beta2) * (g * g)
        m_hat = self.m / (1.0 - self.beta1 ** self.t)
        v_hat = self.v / (1.0 - self.beta2 ** self.t)
        return params - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


class MLPBackbone:
    """Two-hidden-layer Tanh MLP: in_dim -> h1 -> h2 -> out_dim."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_sizes: Tuple[int, int] = (64, 64),
        out_gain: float = 0.01,
        seed: int = 0,
    ) -> None:
        rng = np.random.default_rng(seed)
        h1, h2 = hidden_sizes
        self.shapes = [
            (in_dim, h1), (h1,),
            (h1, h2), (h2,),
            (h2, out_dim), (out_dim,),
        ]
        self.W1 = orthogonal_init(rng, (in_dim, h1), gain=np.sqrt(2.0))
        self.b1 = np.zeros(h1, dtype=np.float64)
        self.W2 = orthogonal_init(rng, (h1, h2), gain=np.sqrt(2.0))
        self.b2 = np.zeros(h2, dtype=np.float64)
        self.W3 = orthogonal_init(rng, (h2, out_dim), gain=out_gain)
        self.b3 = np.zeros(out_dim, dtype=np.float64)
        self.sizes = [int(np.prod(s)) for s in self.shapes]
        self.num_params = sum(self.sizes)

    def get_flat_params(self) -> np.ndarray:
        return np.concatenate([
            self.W1.ravel(), self.b1.ravel(),
            self.W2.ravel(), self.b2.ravel(),
            self.W3.ravel(), self.b3.ravel(),
        ])

    def set_flat_params(self, flat: np.ndarray) -> None:
        idx = 0
        arrs = []
        for shape, size in zip(self.shapes, self.sizes):
            arrs.append(flat[idx:idx + size].reshape(shape).copy())
            idx += size
        self.W1, self.b1, self.W2, self.b2, self.W3, self.b3 = arrs

    def _unpack_flat(self, flat: np.ndarray) -> List[np.ndarray]:
        idx = 0
        arrs = []
        for shape, size in zip(self.shapes, self.sizes):
            arrs.append(flat[idx:idx + size].reshape(shape))
            idx += size
        return arrs

    def forward(self, x: np.ndarray) -> Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        h1 = np.tanh(x @ self.W1 + self.b1)
        h2 = np.tanh(h1 @ self.W2 + self.b2)
        out = h2 @ self.W3 + self.b3
        return out, (x, h1, h2)

    def backward(self, d_out: np.ndarray, cache: Tuple[np.ndarray, np.ndarray, np.ndarray]) -> np.ndarray:
        """Backpropagate dL/d_out to flat parameter gradient."""
        x, h1, h2 = cache
        dW3 = h2.T @ d_out
        db3 = np.sum(d_out, axis=0)

        dh2 = d_out @ self.W3.T
        dz2 = dh2 * (1.0 - h2 * h2)
        dW2 = h1.T @ dz2
        db2 = np.sum(dz2, axis=0)

        dh1 = dz2 @ self.W2.T
        dz1 = dh1 * (1.0 - h1 * h1)
        dW1 = x.T @ dz1
        db1 = np.sum(dz1, axis=0)

        return np.concatenate([
            dW1.ravel(), db1.ravel(),
            dW2.ravel(), db2.ravel(),
            dW3.ravel(), db3.ravel(),
        ])

    def jvp(self, cache: Tuple[np.ndarray, np.ndarray, np.ndarray], v_flat: np.ndarray) -> np.ndarray:
        """Forward-mode Jacobian-vector product J_theta(out) @ v."""
        x, h1, h2 = cache
        dW1, db1, dW2, db2, dW3, db3 = self._unpack_flat(v_flat)

        dz1 = x @ dW1 + db1
        dh1 = (1.0 - h1 * h1) * dz1

        dz2 = dh1 @ self.W2 + h1 @ dW2 + db2
        dh2 = (1.0 - h2 * h2) * dz2

        d_out = dh2 @ self.W3 + h2 @ dW3 + db3
        return d_out


class CategoricalPolicy:
    """Softmax policy pi_theta(a|s) for discrete action spaces."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_sizes: Tuple[int, int] = (64, 64),
        seed: int = 0,
    ) -> None:
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.is_discrete = True
        self.net = MLPBackbone(obs_dim, act_dim, hidden_sizes=hidden_sizes, out_gain=0.01, seed=seed)
        self.num_params = self.net.num_params

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        shifted = logits - np.max(logits, axis=-1, keepdims=True)
        exps = np.exp(shifted)
        return exps / np.sum(exps, axis=-1, keepdims=True)

    def get_flat_params(self) -> np.ndarray:
        return self.net.get_flat_params()

    def set_flat_params(self, flat: np.ndarray) -> None:
        self.net.set_flat_params(flat)

    def sample_action(self, obs: np.ndarray, rng: np.random.Generator, deterministic: bool = False) -> Tuple[int, float]:
        logits, _ = self.net.forward(obs[None, :])
        probs = self._softmax(logits)[0]
        if deterministic:
            action = int(np.argmax(probs))
        else:
            action = int(rng.choice(self.act_dim, p=probs))
        log_prob = float(np.log(probs[action] + 1e-12))
        return action, log_prob

    def log_prob_and_entropy(self, obs: np.ndarray, actions: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Tuple]:
        logits, cache = self.net.forward(obs)
        probs = self._softmax(logits)
        log_probs_all = np.log(probs + 1e-12)
        act_idx = actions.astype(np.int64)
        log_p = log_probs_all[np.arange(len(obs)), act_idx]
        entropy = -np.sum(probs * log_probs_all, axis=-1)
        return log_p, entropy, probs, cache

    def get_dist_params(self, obs: np.ndarray) -> np.ndarray:
        logits, _ = self.net.forward(obs)
        return self._softmax(logits)

    def kl_divergence(self, obs: np.ndarray, old_probs: np.ndarray) -> float:
        """Empirical mean D_KL(pi_old(.|s) || pi_new(.|s))."""
        new_probs = self.get_dist_params(obs)
        kl = np.sum(old_probs * (np.log(old_probs + 1e-12) - np.log(new_probs + 1e-12)), axis=-1)
        return float(np.mean(kl))

    def grad_log_prob_weighted(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        weights: np.ndarray,
        ent_coef: float = 0.0,
    ) -> np.ndarray:
        """Compute gradient of mean_t [ weights_t * log pi(a_t|s_t) + ent_coef * H(pi(.|s_t)) ]."""
        n = len(obs)
        logits, cache = self.net.forward(obs)
        probs = self._softmax(logits)
        act_idx = actions.astype(np.int64)

        # d/d_logits [log p(a)] = one_hot(a) - p
        d_logits = -probs * weights[:, None]
        d_logits[np.arange(n), act_idx] += weights

        if ent_coef != 0.0:
            # H = -sum p log p; dH/dz_j = -p_j * (log p_j + H)
            log_p_all = np.log(probs + 1e-12)
            H = -np.sum(probs * log_p_all, axis=-1, keepdims=True)
            d_ent = -probs * (log_p_all + H)
            d_logits += ent_coef * d_ent

        d_logits /= float(n)
        return self.net.backward(d_logits, cache)

    def fisher_vector_product(self, obs: np.ndarray, v: np.ndarray, damping: float = 1e-2) -> np.ndarray:
        """Exact analytical Fisher-vector product F v + damping * v.

        For categorical distribution with softmax logits z:
          H_KL = d^2 D_KL / dz^2 = diag(p) - p p^T
          F v  = (1/N) sum_t J_t^T (H_KL,t (J_t v))
        """
        n = len(obs)
        logits, cache = self.net.forward(obs)
        probs = self._softmax(logits)
        dz = self.net.jvp(cache, v)  # (N, A)
        dot_p_dz = np.sum(probs * dz, axis=-1, keepdims=True)
        u = (probs * dz - probs * dot_p_dz) / float(n)
        fv = self.net.backward(u, cache)
        return fv + damping * v


class GaussianPolicy:
    """Diagonal Gaussian policy pi_theta(a|s) = N(mu_theta(s), diag(sigma^2))."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_sizes: Tuple[int, int] = (64, 64),
        init_log_std: float = -0.3,
        seed: int = 0,
    ) -> None:
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.is_discrete = False
        self.net = MLPBackbone(obs_dim, act_dim, hidden_sizes=hidden_sizes, out_gain=0.01, seed=seed)
        self.log_std = np.full(act_dim, init_log_std, dtype=np.float64)
        self.num_params = self.net.num_params + act_dim

    def get_flat_params(self) -> np.ndarray:
        return np.concatenate([self.net.get_flat_params(), self.log_std.ravel()])

    def set_flat_params(self, flat: np.ndarray) -> None:
        self.net.set_flat_params(flat[:self.net.num_params])
        self.log_std = np.clip(flat[self.net.num_params:].copy(), -2.0, 0.5)

    def sample_action(self, obs: np.ndarray, rng: np.random.Generator, deterministic: bool = False) -> Tuple[np.ndarray, float]:
        mean, _ = self.net.forward(obs[None, :])
        mean = mean[0]
        std = np.exp(self.log_std)
        if deterministic:
            action = mean.copy()
        else:
            action = mean + std * rng.standard_normal(self.act_dim)
        log_prob = float(
            -0.5 * np.sum(((action - mean) / (std + 1e-12)) ** 2 + 2.0 * self.log_std + np.log(2.0 * np.pi))
        )
        return action, log_prob

    def log_prob_and_entropy(self, obs: np.ndarray, actions: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Tuple[np.ndarray, np.ndarray], Tuple]:
        mean, cache = self.net.forward(obs)
        std = np.exp(self.log_std)
        var = std * std
        diff = actions - mean
        log_p = -0.5 * np.sum((diff * diff) / (var + 1e-12) + 2.0 * self.log_std + np.log(2.0 * np.pi), axis=-1)
        entropy = np.full(len(obs), float(np.sum(0.5 + 0.5 * np.log(2.0 * np.pi) + self.log_std)), dtype=np.float64)
        return log_p, entropy, (mean, self.log_std.copy()), cache

    def get_dist_params(self, obs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        mean, _ = self.net.forward(obs)
        return mean, self.log_std.copy()

    def kl_divergence(self, obs: np.ndarray, old_dist: Tuple[np.ndarray, np.ndarray]) -> float:
        """Empirical mean D_KL(N(mu_0, sigma_0^2) || N(mu_1, sigma_1^2))."""
        old_mean, old_log_std = old_dist
        new_mean, new_log_std = self.get_dist_params(obs)
        old_std = np.exp(old_log_std)
        new_std = np.exp(new_log_std)
        kl = np.sum(
            (new_log_std - old_log_std)
            + (old_std ** 2 + (old_mean - new_mean) ** 2) / (2.0 * new_std ** 2 + 1e-12)
            - 0.5,
            axis=-1,
        )
        return float(np.mean(kl))

    def grad_log_prob_weighted(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        weights: np.ndarray,
        ent_coef: float = 0.0,
    ) -> np.ndarray:
        """Compute gradient of mean_t [ weights_t * log pi(a_t|s_t) + ent_coef * H(pi(.|s_t)) ]."""
        n = len(obs)
        mean, cache = self.net.forward(obs)
        std = np.exp(self.log_std)
        var = std * std
        diff = actions - mean

        # d log_p / d_mean = (a - mu) / sigma^2
        d_mean = (diff / (var + 1e-12)) * weights[:, None] / float(n)
        g_net = self.net.backward(d_mean, cache)

        # d log_p / d_log_std = ((a - mu)^2 / sigma^2) - 1; dH / d_log_std = 1
        d_log_std_per_sample = ((diff * diff) / (var + 1e-12) - 1.0) * weights[:, None] + ent_coef
        g_log_std = np.mean(d_log_std_per_sample, axis=0)
        return np.concatenate([g_net, g_log_std])

    def fisher_vector_product(self, obs: np.ndarray, v: np.ndarray, damping: float = 1e-2) -> np.ndarray:
        """Exact analytical Fisher-vector product F v + damping * v.

        For diagonal Gaussian N(mu, diag(sigma^2)):
          d^2 D_KL / d_mu^2 = diag(1 / sigma^2), d^2 D_KL / d(log_std)^2 = 2 * I
        """
        n = len(obs)
        _, cache = self.net.forward(obs)
        v_net = v[:self.net.num_params]
        v_log_std = v[self.net.num_params:]

        var = np.exp(2.0 * self.log_std)
        d_mean = self.net.jvp(cache, v_net)
        u_mean = (d_mean / (var + 1e-12)) / float(n)
        fv_net = self.net.backward(u_mean, cache)
        fv_log_std = 2.0 * v_log_std
        return np.concatenate([fv_net, fv_log_std]) + damping * v


class ValueNetwork:
    """State-value network V_phi(s) trained by MSE loss with Adam."""

    def __init__(
        self,
        obs_dim: int,
        hidden_sizes: Tuple[int, int] = (64, 64),
        lr: float = 1e-3,
        seed: int = 0,
    ) -> None:
        self.net = MLPBackbone(obs_dim, 1, hidden_sizes=hidden_sizes, out_gain=1.0, seed=seed + 1000)
        self.opt = AdamOptimizer(self.net.num_params, lr=lr, max_grad_norm=0.5)

    def predict(self, obs: np.ndarray) -> np.ndarray:
        out, _ = self.net.forward(obs)
        return out[:, 0]

    def update(
        self,
        obs: np.ndarray,
        returns: np.ndarray,
        epochs: int = 10,
        batch_size: int = 64,
        rng: np.random.Generator | None = None,
    ) -> float:
        """Mini-batch MSE regression of V_phi(s) onto target returns."""
        n = len(obs)
        if rng is None:
            rng = np.random.default_rng(0)
        last_loss = 0.0
        for _ in range(epochs):
            perm = rng.permutation(n)
            for start in range(0, n, batch_size):
                idx = perm[start:start + batch_size]
                bx = obs[idx]
                by = returns[idx]
                pred, cache = self.net.forward(bx)
                err = pred[:, 0] - by
                last_loss = float(0.5 * np.mean(err * err))
                d_out = (err[:, None]) / float(len(idx))
                grad = self.net.backward(d_out, cache)
                params = self.net.get_flat_params()
                self.net.set_flat_params(self.opt.step(params, grad, maximize=False))
        return last_loss
