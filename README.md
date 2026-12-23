# 2026 秋-最优化技术课程大作业（方向二：PG、TRPO 与 PPO 策略梯度优化）

本仓库提供普通策略梯度（PG）、信赖域策略优化（TRPO）与近端策略优化（PPO-Clip）在同一马尔可夫决策过程框架下的完整可复现实现、主对照实验、消融实验、原始日志与可视化绘图脚本。

## 1. 环境与硬件信息

- **Python 版本**: Python 3.11.2
- **核心依赖**: `numpy==2.1.3`, `scipy==1.15.2`, `pandas==2.2.3`, `matplotlib==3.10.1`（见 `requirements.txt`）
- **运行硬件**: 2-vCPU Linux 容器环境，7.8 GiB RAM（纯 CPU 运行，无需 GPU）
- **随机种子**: 主实验与消融实验均固定使用 3 个独立种子 `SEEDS = [42, 1024, 2026]`；独立评估环境使用固定种子基址 `100_000`（过程评估 15 回合）、`200_000`（最终确定性评估 50 回合）与 `300_000`（最终随机策略评估 50 回合）。

## 2. 目录结构与主要模块位置

```text
code/
├── envs.py                 # Gymnasium v1.0 精确动力学接口（CartPole-v1 离散、Pendulum-v1 连续）
├── networks.py             # 双隐层(64,64) Tanh Actor-Critic、Adam、解析反向传播与精确 Fisher 矩阵向量积(FVP)
├── gae.py                  # 轨迹采样 collect_rollout 与 GAE(lambda) 优势估计 compute_gae
├── algos/
│   ├── pg.py               # VanillaPG：一阶策略梯度 + 价值基线 + 熵正则
│   ├── trpo.py             # TRPO：代理目标梯度 + 共轭梯度(CG) + 自然梯度步长 + 回溯线搜索
│   └── ppo.py              # PPOClip：概率比截断代理目标 + 多轮小批量 Adam 更新
├── train_eval.py           # 统一训练、独立评估与全量实验入口
├── run_ablations.py        # 消融实验断点续跑与汇总统计入口
├── plot_results.py         # 从原始 JSON 日志生成论文与 PPT 图表及 CSV 汇总表
├── logs/                   # 51 份完整原始实验 JSON 日志（含每轮 KL、熵、价值损失与评估曲线）与 env_meta.json
├── results/                # main_runs.csv, ablation_runs.csv, main_summary.csv, ablation_summary.csv
└── figures/                # 高清 300 DPI PNG 与矢量 PDF 图表
```

## 3. 主要公式与代码位置对应表

| 数学概念 / 公式 | 代码文件 | 函数 / 方法 |
| :--- | :--- | :--- |
| GAE($\lambda$) 时序差分残差与优势递推 | `gae.py` | `compute_gae()` |
| PG 策略梯度估计 $\hat{g} = \mathbb{E}[\nabla_\theta \log \pi_\theta(a|s)\hat{A}_t]$ | `algos/pg.py` & `networks.py` | `VanillaPG.update()` / `grad_log_prob_weighted()` |
| 精确解析 Fisher 矩阵向量积 $Fv + \lambda_{\text{damp}} v$ | `networks.py` | `CategoricalPolicy.fisher_vector_product()` / `GaussianPolicy.fisher_vector_product()` |
| TRPO 共轭梯度求解 $Fx = g$ | `algos/trpo.py` | `conjugate_gradient()` |
| TRPO 自然梯度步长 $\sqrt{2\delta / (x^T F x)}$ 与回溯线搜索 | `algos/trpo.py` | `TRPO.update()` |
| PPO 概率比 $r_t(\theta)$ 与截断代理目标分段梯度 | `algos/ppo.py` | `PPOClip.update()` |
| 经验 KL 散度 $D_{\text{KL}}(\pi_{\theta_{\text{old}}} \| \pi_\theta)$ | `networks.py` | `kl_divergence()` |

## 4. 一键复现命令与预计耗时

```bash
# 安装依赖
pip install -r requirements.txt

# 运行主对照实验与全部消融实验（3 种子，约 6–8 分钟）
python3 train_eval.py
# 如需断点续跑消融并打印汇总表：
python3 run_ablations.py

# 重新绘制全部高清图表并导出 CSV 汇总表（约 3 秒）
python3 plot_results.py
```
# Optimization-techniques
