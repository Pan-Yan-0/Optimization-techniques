"""Resume and complete all ablation experiments, skipping already-completed logs."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from train_eval import SEEDS, run_experiment


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    log_dir = base_dir / "logs"
    res_dir = base_dir / "results"
    log_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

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
            safe_label = label.replace("=", "_")
            fname = f"abl_{study}_{env_name}_{algo_name}_{safe_label}_seed{seed}.json"
            fpath = log_dir / fname
            if fpath.exists() and fpath.stat().st_size > 100:
                res = json.loads(fpath.read_text(encoding="utf-8"))
                print(f"[SKIP] {fname}", flush=True)
            else:
                print(f"[RUN]  {fname}", flush=True)
                res = run_experiment(env_name, algo_name, seed, overrides=ov)
                fpath.write_text(json.dumps(res, indent=2), encoding="utf-8")

            abl_rows.append({
                "study": study,
                "env": env_name,
                "algo": algo_name,
                "setting": label,
                "seed": seed,
                "final_eval_det_mean": res["final_eval_det_mean"],
                "final_eval_det_std": res["final_eval_det_std"],
                "final_eval_stoch_mean": res["final_eval_stoch_mean"],
                "best_train_return": res["best_train_ep_return"],
                "mean_kl": res["mean_kl"],
                "max_kl": res["max_kl"],
                "elapsed_sec": res["elapsed_sec"],
            })

    df_abl = pd.DataFrame(abl_rows)
    df_abl.to_csv(res_dir / "ablation_runs.csv", index=False)

    # Print aggregated summary tables
    df_main = pd.read_csv(res_dir / "main_runs.csv")
    print("\n=== MAIN SUMMARY ===")
    print(df_main.groupby(["env", "algo"]).agg(
        det_mean=("final_eval_det_mean", "mean"),
        det_std=("final_eval_det_mean", "std"),
        stoch_mean=("final_eval_stoch_mean", "mean"),
        stoch_std=("final_eval_stoch_mean", "std"),
        best_train=("best_train_return", "mean"),
        steps_solve=("steps_to_threshold", "mean"),
        mean_kl=("mean_kl", "mean"),
        max_kl=("max_kl", "max"),
        time_s=("elapsed_sec", "mean"),
    ).round(4))

    print("\n=== ABLATION SUMMARY ===")
    print(df_abl.groupby(["study", "env", "algo", "setting"]).agg(
        det_mean=("final_eval_det_mean", "mean"),
        det_std=("final_eval_det_mean", "std"),
        mean_kl=("mean_kl", "mean"),
        max_kl=("max_kl", "max"),
        time_s=("elapsed_sec", "mean"),
    ).round(4))


if __name__ == "__main__":
    main()
