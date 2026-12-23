"""Unified training, independent evaluation, and ablation runner for PG, TRPO, and PPO.

Runs:
  1. Main comparison on CartPole-v1 (discrete) and Pendulum-v1 (continuous)
     across 3 independent random seeds [42, 1024, 2026] under identical step budgets.
  2. Ablation & sensitivity studies on CartPole-v1 and Pendulum-v1:
     - PPO clip coefficient eps in {0.1, 0.2, 0.3}
     - TRPO KL threshold delta in {0.005, 0.01, 0.05}
     - PPO update epochs K in {1, 4, 10}
     - PG high-learning-rate instability case (pi_lr = 3e-2 vs 3e-3)
  3. Saves raw JSON logs per run and aggregated CSV summary tables.
"""

from __future__ import annotations

import json
import os
import platform
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from algos.pg import VanillaPG
from algos.ppo import PPOClip
from algos.trpo import TRPO
from envs import make_env
from gae import collect_rollout
from networks import CategoricalPolicy, GaussianPolicy, ValueNetwork


SEEDS = [42, 1024, 2026]

ENV_CONFIGS = {
    "CartPole-v1": {
        "total_steps": 60_000,
        "steps_per_iter": 2_000,
        "gamma": 0.99,
        "lam": 0.95,
        "obs_scale": None,
        "reward_scale": 1.0,
        "hidden_sizes": (64, 64),
        "pg_lr": 3e-3,
        "ppo_lr": 1e-3,
        "vf_lr": 3e-3,
        "ent_coef": 0.01,
        "trpo_delta": 0.01,
        "ppo_eps": 0.2,
        "ppo_epochs": 4,
        "batch_size": 64,
        "solve_threshold": 475.0,
    },
    "Pendulum-v1": {
        "total_steps": 120_000,
        "steps_per_iter": 2_000,
        "gamma": 0.99,
        "lam": 0.95,
        "obs_scale": np.array([1.0, 1.0, 8.0], dtype=np.float64),
        "reward_scale": 0.1,
        "hidden_sizes": (64, 64),
        "pg_lr": 3e-3,
        "ppo_lr": 1e-3,
        "vf_lr": 3e-3,
        "ent_coef": 0.0,
        "trpo_delta": 0.01,
        "ppo_eps": 0.2,
        "ppo_epochs": 5,
        "batch_size": 64,
        "solve_threshold": -300.0,
    },
}


def evaluate_policy(
    env_name: str,
    policy,
    obs_scale: np.ndarray | None,
    n_episodes: int = 20,
    eval_seed_base: int = 100_000,
    deterministic: bool = True,
) -> Dict[str, float]:
    """Independent evaluation on separate fixed-seed episodes."""
    eval_env = make_env(env_name)
    rng = np.random.default_rng(eval_seed_base)
    returns = []
    for ep in range(n_episodes):
        obs, _ = eval_env.reset(seed=eval_seed_base + ep)
        ep_ret = 0.0
        done = False
        while not done:
            obs_in = obs / obs_scale if obs_scale is not None else obs
            action, _ = policy.sample_action(obs_in, rng, deterministic=deterministic)
            obs, reward, terminated, truncated, _ = eval_env.step(action)
            ep_ret += reward
            done = terminated or truncated
        returns.append(ep_ret)
    return {
        "mean": float(np.mean(returns)),
        "std": float(np.std(returns)),
        "min": float(np.min(returns)),
        "max": float(np.max(returns)),
    }


def run_experiment(
    env_name: str,
    algo_name: str,
    seed: int,
    overrides: Dict[str, Any] | None = None,
    eval_interval_iters: int = 1,
    eval_episodes: int = 15,
    final_eval_episodes: int = 50,
) -> Dict[str, Any]:
    cfg = dict(ENV_CONFIGS[env_name])
    if overrides:
        cfg.update(overrides)

    env = make_env(env_name)
    env.reset(seed=seed)
    rng = np.random.default_rng(seed)

    spec = env.spec
    if spec.is_discrete:
        policy = CategoricalPolicy(spec.obs_dim, spec.act_dim, hidden_sizes=cfg["hidden_sizes"], seed=seed)
    else:
        policy = GaussianPolicy(spec.obs_dim, spec.act_dim, hidden_sizes=cfg["hidden_sizes"], init_log_std=-0.3, seed=seed)

    value_net = ValueNetwork(spec.obs_dim, hidden_sizes=cfg["hidden_sizes"], lr=cfg["vf_lr"], seed=seed)

    if algo_name == "PG":
        algo = VanillaPG(
            policy, value_net,
            pi_lr=cfg["pg_lr"],
            ent_coef=cfg["ent_coef"],
            vf_epochs=10,
            vf_batch_size=cfg["batch_size"],
        )
    elif algo_name == "TRPO":
        algo = TRPO(
            policy, value_net,
            delta=cfg["trpo_delta"],
            cg_iters=10,
            damping=1e-2,
            backtrack_coeff=0.5,
            backtrack_iters=10,
            vf_epochs=10,
            vf_batch_size=cfg["batch_size"],
        )
    elif algo_name == "PPO":
        algo = PPOClip(
            policy, value_net,
            pi_lr=cfg["ppo_lr"],
            clip_eps=cfg["ppo_eps"],
            update_epochs=cfg["ppo_epochs"],
            batch_size=cfg["batch_size"],
            ent_coef=cfg["ent_coef"],
            vf_epochs=10,
            vf_batch_size=cfg["batch_size"],
        )
    else:
        raise ValueError(f"Unknown algo: {algo_name}")

    n_iters = cfg["total_steps"] // cfg["steps_per_iter"]
    history: List[Dict[str, Any]] = []
    t0 = time.perf_counter()
    best_train_return = -float("inf")
    steps_to_threshold = None

    # Initial (step 0) evaluation
    init_eval = evaluate_policy(env_name, policy, cfg["obs_scale"], n_episodes=eval_episodes, deterministic=True)
    history.append({
        "iter": 0,
        "env_steps": 0,
        "eval_mean": init_eval["mean"],
        "eval_std": init_eval["std"],
        "train_mean": init_eval["mean"],
        "kl": 0.0,
        "entropy": 0.0,
        "v_loss": 0.0,
    })

    for it in range(1, n_iters + 1):
        batch, ep_returns = collect_rollout(
            env=env,
            policy=policy,
            value_net=value_net,
            num_steps=cfg["steps_per_iter"],
            rng=rng,
            gamma=cfg["gamma"],
            lam=cfg["lam"],
            obs_scale=cfg["obs_scale"],
            reward_scale=cfg["reward_scale"],
        )
        metrics = algo.update(batch, rng)
        env_steps = it * cfg["steps_per_iter"]
        train_mean = float(np.mean(ep_returns)) if ep_returns else float("nan")
        if ep_returns and max(ep_returns) > best_train_return:
            best_train_return = float(max(ep_returns))

        row: Dict[str, Any] = {
            "iter": it,
            "env_steps": env_steps,
            "train_mean": train_mean,
            "kl": metrics["kl"],
            "entropy": metrics["entropy"],
            "v_loss": metrics["v_loss"],
        }
        for extra_k in ("clip_frac", "backtrack_steps", "accepted", "grad_norm"):
            if extra_k in metrics:
                row[extra_k] = metrics[extra_k]

        if it % eval_interval_iters == 0 or it == n_iters:
            ev = evaluate_policy(env_name, policy, cfg["obs_scale"], n_episodes=eval_episodes, deterministic=True)
            row["eval_mean"] = ev["mean"]
            row["eval_std"] = ev["std"]
            if steps_to_threshold is None and ev["mean"] >= cfg["solve_threshold"]:
                steps_to_threshold = env_steps

        history.append(row)

    elapsed = time.perf_counter() - t0
    final_eval_det = evaluate_policy(
        env_name, policy, cfg["obs_scale"], n_episodes=final_eval_episodes, eval_seed_base=200_000, deterministic=True
    )
    final_eval_stoch = evaluate_policy(
        env_name, policy, cfg["obs_scale"], n_episodes=final_eval_episodes, eval_seed_base=300_000, deterministic=False
    )

    kls = [h["kl"] for h in history[1:]]
    return {
        "env_name": env_name,
        "algo": algo_name,
        "seed": seed,
        "overrides": overrides or {},
        "total_steps": cfg["total_steps"],
        "elapsed_sec": float(elapsed),
        "final_eval_det_mean": final_eval_det["mean"],
        "final_eval_det_std": final_eval_det["std"],
        "final_eval_stoch_mean": final_eval_stoch["mean"],
        "final_eval_stoch_std": final_eval_stoch["std"],
        "best_train_ep_return": float(best_train_return),
        "steps_to_threshold": steps_to_threshold,
        "mean_kl": float(np.mean(kls)),
        "max_kl": float(np.max(kls)),
        "history": history,
    }


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    log_dir = base_dir / "logs"
    res_dir = base_dir / "results"
    log_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    meta = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "seeds": SEEDS,
    }
    (log_dir / "env_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # 1. Main comparison: 2 envs x 3 algos x 3 seeds = 18 runs
    main_rows = []
    for env_name in ["CartPole-v1", "Pendulum-v1"]:
        for algo_name in ["PG", "TRPO", "PPO"]:
            for seed in SEEDS:
                print(f"[MAIN] {env_name} | {algo_name} | seed={seed}", flush=True)
                res = run_experiment(env_name, algo_name, seed)
                fname = f"main_{env_name}_{algo_name}_seed{seed}.json"
                (log_dir / fname).write_text(json.dumps(res, indent=2), encoding="utf-8")
                main_rows.append({
                    "env": env_name,
                    "algo": algo_name,
                    "seed": seed,
                    "final_eval_det_mean": res["final_eval_det_mean"],
                    "final_eval_det_std": res["final_eval_det_std"],
                    "final_eval_stoch_mean": res["final_eval_stoch_mean"],
                    "best_train_return": res["best_train_ep_return"],
                    "steps_to_threshold": res["steps_to_threshold"],
                    "mean_kl": res["mean_kl"],
                    "max_kl": res["max_kl"],
                    "elapsed_sec": res["elapsed_sec"],
                })
                print(
                    f"   -> det_eval={res['final_eval_det_mean']:.1f}±{res['final_eval_det_std']:.1f} "
                    f"| mean_kl={res['mean_kl']:.5f} | max_kl={res['max_kl']:.5f} | time={res['elapsed_sec']:.1f}s",
                    flush=True,
                )

    df_main = pd.DataFrame(main_rows)
    df_main.to_csv(res_dir / "main_runs.csv", index=False)

    # 2. Ablation studies (3 seeds each) on CartPole-v1 & Pendulum-v1
    ablation_specs = [
        # PPO clip eps on CartPole-v1
        ("ppo_eps", "CartPole-v1", "PPO", "eps=0.1", {"ppo_eps": 0.1}),
        ("ppo_eps", "CartPole-v1", "PPO", "eps=0.2", {"ppo_eps": 0.2}),
        ("ppo_eps", "CartPole-v1", "PPO", "eps=0.3", {"ppo_eps": 0.3}),
        # PPO update epochs K on Pendulum-v1
        ("ppo_epochs", "Pendulum-v1", "PPO", "K=1", {"ppo_epochs": 1}),
        ("ppo_epochs", "Pendulum-v1", "PPO", "K=5", {"ppo_epochs": 5}),
        ("ppo_epochs", "Pendulum-v1", "PPO", "K=15", {"ppo_epochs": 15}),
        # TRPO KL threshold delta on Pendulum-v1
        ("trpo_delta", "Pendulum-v1", "TRPO", "delta=0.005", {"trpo_delta": 0.005}),
        ("trpo_delta", "Pendulum-v1", "TRPO", "delta=0.01", {"trpo_delta": 0.01}),
        ("trpo_delta", "Pendulum-v1", "TRPO", "delta=0.05", {"trpo_delta": 0.05}),
        # PG instability / failure analysis: aggressive learning rate on CartPole-v1
        ("pg_lr", "CartPole-v1", "PG", "lr=3e-3", {"pg_lr": 3e-3}),
        ("pg_lr", "CartPole-v1", "PG", "lr=3e-2", {"pg_lr": 3e-2}),
    ]

    abl_rows = []
    for study, env_name, algo_name, label, ov in ablation_specs:
        for seed in SEEDS:
            print(f"[ABL:{study}] {env_name} | {algo_name} | {label} | seed={seed}", flush=True)
            res = run_experiment(env_name, algo_name, seed, overrides=ov)
            safe_label = label.replace("=", "_")
            fname = f"abl_{study}_{env_name}_{algo_name}_{safe_label}_seed{seed}.json"
            (log_dir / fname).write_text(json.dumps(res, indent=2), encoding="utf-8")
            abl_rows.append({
                "study": study,
                "env": env_name,
                "algo": algo_name,
                "setting": label,
                "seed": seed,
                "final_eval_det_mean": res["final_eval_det_mean"],
                "final_eval_stoch_mean": res["final_eval_stoch_mean"],
                "mean_kl": res["mean_kl"],
                "max_kl": res["max_kl"],
                "elapsed_sec": res["elapsed_sec"],
            })
            print(
                f"   -> det_eval={res['final_eval_det_mean']:.1f} | mean_kl={res['mean_kl']:.5f} "
                f"| max_kl={res['max_kl']:.5f} | time={res['elapsed_sec']:.1f}s",
                flush=True,
            )

    df_abl = pd.DataFrame(abl_rows)
    df_abl.to_csv(res_dir / "ablation_runs.csv", index=False)
    print("ALL EXPERIMENTS COMPLETED SUCCESSFULLY.", flush=True)


if __name__ == "__main__":
    main()
