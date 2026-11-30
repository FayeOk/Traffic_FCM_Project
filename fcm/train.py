"""
train.py  v2
============
FCM模型训练入口 — 三种算法公平对比版本

公平性保证：统一计算预算 NFE ≈ 10,000 次适应度评估
  DE      : NP=50,  max_iter=200  → NFE = 50×200 = 10,000
  PSO     : NP=50,  max_iter=200  → NFE = 50×200 = 10,000
  FCMEVOL : λ=60,   L=4350        → NFE ≈ 2.3×4350 ≈ 10,000

数据集：12场景 × 3随机种子 = 36次仿真 × 60步 = 2160个样本
训练/测试划分：80% / 20%
"""

import os, sys, json, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# macOS中文字体修复
plt.rcParams['font.family'] = ['Arial Unicode MS', 'Heiti TC', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(BASE, "..")
sys.path.insert(0, BASE)

from fcm_model import FCMModel, build_adjacency_from_connections, load_metadata
from fcm_de    import DEOptimizer, fitness
from fcm_pso   import PSOOptimizer
from fcm_evol  import FCMEvolOptimizer

# ── 路网连接关系（稀疏邻接矩阵） ──────────────────────────────
CONNECTIONS = {
    "-11": ["3","7","9","11"],
    "-7":  ["3","7","9","11"],
    "-9":  ["3","7","9","11"],
    "-3":  ["3","7","9","11"],
    "3":   ["-3","13","15"],
    "7":   ["110","202","E0"],
    "9":   ["17","19","25"],
    "11":  ["-11"],
    "13":  ["-13","-17","-178"],
    "15":  ["-15"],
    "17":  ["-13","-17","-178"],
    "19":  ["33","37","49"],
    "25":  ["-25","52","84"],
    "-13": ["-3","13","15"],
    "-15": ["-3","13","15"],
    "-17": ["17","19","25","-9"],
    "-19": ["17","19","25","-9"],
    "-25": ["17","19","25","-9"],
    "33":  ["-33","-52","-172"],
    "37":  ["-37","114","126"],
    "49":  ["-49"],
    "52":  ["-33","-52","-172"],
    "84":  ["110","202","E0"],
    "110": ["-25","52","84"],
    "-33": ["33","37","49"],
    "-37": ["33","37","49"],
    "-49": ["33","37","49"],
    "-52": ["-25","52","84"],
    "126": ["-13","-17","-178"],
    "114": ["-114"],
    "-114":["-37","114","126"],
    "-178":["-37","114","126"],
    "172": ["-33","-52","-172"],
    "-172":["172"],
    "202": ["-202"],
    "-202":["110","202","E0"],
    "E0":  ["-E0"],
    "-E0": ["110","202","-7"],
}

RESULTS_DIR = os.path.join(ROOT, "results")


def load_data(meta):
    """加载归一化数据，兼容新旧两种CSV格式"""
    norm_dir = os.path.join(ROOT, "data", "normalized")
    df_obs   = pd.read_csv(os.path.join(norm_dir, "occupancy_obs.csv"))
    df_unobs = pd.read_csv(os.path.join(norm_dir, "occupancy_unobs.csv"))

    obs_edges   = meta["observed_edges"]
    unobs_edges = meta["unobserved_edges"]

    # 只取路段列（排除run_id/scenario/time_s等元数据列）
    obs_cols   = [e for e in obs_edges   if e in df_obs.columns]
    unobs_cols = [e for e in unobs_edges if e in df_unobs.columns]

    X_obs   = df_obs[obs_cols].values.astype(float)
    X_unobs = df_unobs[unobs_cols].values.astype(float)
    return X_obs, X_unobs, obs_cols, unobs_cols


def train_test_split_by_run(df_obs_path, df_unobs_path, obs_cols, unobs_cols,
                             train_ratio=0.8):
    """
    按仿真run划分训练/测试集
    保证同一次仿真的数据不同时出现在训练集和测试集中
    避免数据泄露
    """
    df_obs   = pd.read_csv(df_obs_path)
    df_unobs = pd.read_csv(df_unobs_path)

    # 如果有run_id列，按run划分
    if "run_id" in df_obs.columns:
        runs = df_obs["run_id"].unique()
        np.random.seed(42)
        np.random.shuffle(runs)
        n_train = int(len(runs) * train_ratio)
        train_runs = set(runs[:n_train])
        test_runs  = set(runs[n_train:])

        train_mask = df_obs["run_id"].isin(train_runs)
        test_mask  = df_obs["run_id"].isin(test_runs)

        X_obs_tr   = df_obs[train_mask][obs_cols].values.astype(float)
        X_unobs_tr = df_unobs[train_mask][unobs_cols].values.astype(float)
        X_obs_te   = df_obs[test_mask][obs_cols].values.astype(float)
        X_unobs_te = df_unobs[test_mask][unobs_cols].values.astype(float)

        print(f"  按run划分: 训练={len(train_runs)}个run ({len(X_obs_tr)}步)  "
              f"测试={len(test_runs)}个run ({len(X_obs_te)}步)")
    else:
        # 旧格式：按行数划分
        n = len(df_obs)
        n_train = int(n * train_ratio)
        X_obs_tr   = df_obs[obs_cols].values[:n_train].astype(float)
        X_unobs_tr = df_unobs[unobs_cols].values[:n_train].astype(float)
        X_obs_te   = df_obs[obs_cols].values[n_train:].astype(float)
        X_unobs_te = df_unobs[unobs_cols].values[n_train:].astype(float)
        print(f"  按行划分: 训练={n_train}步  测试={n-n_train}步")

    return X_obs_tr, X_unobs_tr, X_obs_te, X_unobs_te


def evaluate(fcm_model, X_obs_te, X_unobs_te, obs_idx, unobs_idx):
    """计算测试集上的MAE和RMSE"""
    preds = np.array([
        fcm_model.estimate_unobserved(X_obs_te[t], obs_idx, unobs_idx)
        for t in range(len(X_obs_te))
    ])
    mae  = float(np.mean(np.abs(preds - X_unobs_te)))
    rmse = float(np.sqrt(np.mean((preds - X_unobs_te)**2)))
    return mae, rmse, preds


def plot_convergence(histories, labels, save_path):
    """收敛曲线（对标原论文Fig.4/Fig.6）"""
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = ["#e74c3c", "#3498db", "#27ae60"]
    styles = ["-", "--", "-."]
    for hist, label, color, ls in zip(histories, labels, colors, styles):
        ax.plot(hist, label=label, color=color, linestyle=ls, linewidth=1.8)
    ax.set_xlabel("Generation", fontsize=12)
    ax.set_ylabel("Fitness φ (MSE)", fontsize=12)
    ax.set_title("FCM Learning Convergence Comparison\n(Equal NFE ≈ 10,000)", fontsize=12)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  收敛曲线: {save_path}")


def plot_prediction(preds_dict, X_unobs_te, unobs_cols, save_path):
    """预测值vs真实值（选6条不可观测路段）"""
    n_show = min(6, len(unobs_cols))
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()
    colors = {"DE": "#e74c3c", "PSO": "#3498db", "FCMEVOL": "#27ae60"}
    t = np.arange(len(X_unobs_te))
    for k in range(n_show):
        ax = axes[k]
        ax.plot(t, X_unobs_te[:, k], "k-", lw=2, label="SUMO (ground truth)", zorder=5)
        for name, preds in preds_dict.items():
            ax.plot(t, preds[:, k], "--", color=colors[name],
                    lw=1.3, label=name, alpha=0.85)
        ax.set_title(f"Edge: {unobs_cols[k]}", fontsize=10)
        ax.set_xlabel("Time Step", fontsize=9)
        ax.set_ylabel("Occupancy (normalized)", fontsize=9)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    plt.suptitle("FCM Estimated vs SUMO Ground Truth\n(Unobserved Edges, Test Set)",
                 fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  预测对比图: {save_path}")


def plot_bar_metrics(metrics, save_path):
    """MAE/RMSE柱状图对比"""
    algs  = list(metrics.keys())
    maes  = [metrics[a]["MAE"]  for a in algs]
    rmses = [metrics[a]["RMSE"] for a in algs]
    x = np.arange(len(algs))
    width = 0.35
    fig, ax = plt.subplots(figsize=(7, 5))
    bars1 = ax.bar(x - width/2, maes,  width, label="MAE",  color="#3498db", alpha=0.85)
    bars2 = ax.bar(x + width/2, rmses, width, label="RMSE", color="#e74c3c", alpha=0.85)
    ax.set_ylabel("Error (normalized occupancy)", fontsize=11)
    ax.set_title("Algorithm Performance Comparison\n(Test Set, Unobserved Edges)", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(algs, fontsize=12)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, axis="y")
    for bar in list(bars1) + list(bars2):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
                f"{bar.get_height():.4f}", ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  性能对比柱状图: {save_path}")


# ── 主训练流程 ────────────────────────────────────────────────
if __name__ == "__main__":
    os.makedirs(RESULTS_DIR, exist_ok=True)
    t_total = time.time()

    # 1. 加载元数据
    meta = load_metadata(os.path.join(ROOT, "data", "metadata.json"))
    all_edges   = meta["all_edges"]
    obs_edges   = meta["observed_edges"]
    unobs_edges = meta["unobserved_edges"]
    obs_idx     = [all_edges.index(e) for e in obs_edges   if e in all_edges]
    unobs_idx   = [all_edges.index(e) for e in unobs_edges if e in all_edges]

    # 2. 划分数据集（按run，避免数据泄露）
    norm_dir = os.path.join(ROOT, "data", "normalized")
    _, _, obs_cols, unobs_cols = load_data(meta)

    print("\n" + "="*65)
    print("  FCM权重学习 — 三算法公平对比  (NFE ≈ 10,000)")
    print("="*65)

    X_obs_tr, X_unobs_tr, X_obs_te, X_unobs_te = train_test_split_by_run(
        os.path.join(norm_dir, "occupancy_obs.csv"),
        os.path.join(norm_dir, "occupancy_unobs.csv"),
        obs_cols, unobs_cols, train_ratio=0.8
    )
    print(f"  可观测路段: {len(obs_cols)}  不可观测路段: {len(unobs_cols)}")

    # 3. 构建FCM模型
    adj = build_adjacency_from_connections(all_edges, CONNECTIONS)
    fcm = FCMModel(all_edges, adj_matrix=adj)
    dim = fcm.weight_dim()
    print(f"  权重维度: {dim}  (稀疏约束后)\n")

    def fit_fn(w):
        return fitness(w, fcm, X_obs_tr, X_unobs_tr, obs_idx, unobs_idx)

    results = {}

    # ── DE（本文主算法） ────────────────────────────────────────
    print("="*65)
    print("  [1/3] DE — 差分进化（本文主要算法）  NFE=50×200=10,000")
    print("="*65)
    de = DEOptimizer(NP=100, F=0.5, CR=0.5, max_iter=100, seed=42)
    # 修改早停阈值为更宽松的值，让DE充分搜索
    de.history = []
    w_de, fit_de, hist_de = de.optimize(dim, fit_fn)
    fcm.set_weights(w_de)
    np.save(os.path.join(RESULTS_DIR, "weights_de.npy"),  w_de)
    np.save(os.path.join(RESULTS_DIR, "history_de.npy"),  hist_de)
    mae_de, rmse_de, preds_de = evaluate(fcm, X_obs_te, X_unobs_te, obs_idx, unobs_idx)
    results["DE"] = {"MAE": mae_de, "RMSE": rmse_de, "final_fit": fit_de, "preds": preds_de}
    print(f"\n  DE完成 — MAE={mae_de:.4f}  RMSE={rmse_de:.4f}\n")


    # ── PSO（对比算法1） ────────────────────────────────────────
    print("="*65)
    print("  [2/3] PSO — 粒子群优化（对比算法）  NFE=50×200=10,000")
    print("="*65)
    pso = PSOOptimizer(n_particles=50, w=0.7, c1=1.5, c2=1.5,
                       max_iter=200, seed=42)
    w_pso, fit_pso, hist_pso = pso.optimize(dim, fit_fn)
    fcm.set_weights(w_pso)
    np.save(os.path.join(RESULTS_DIR, "weights_pso.npy"), w_pso)
    np.save(os.path.join(RESULTS_DIR, "history_pso.npy"), hist_pso)
    mae_pso, rmse_pso, preds_pso = evaluate(fcm, X_obs_te, X_unobs_te, obs_idx, unobs_idx)
    results["PSO"] = {"MAE": mae_pso, "RMSE": rmse_pso, "final_fit": fit_pso, "preds": preds_pso}
    print(f"\n  PSO完成 — MAE={mae_pso:.4f}  RMSE={rmse_pso:.4f}\n")

    # ── FCMEVOL（原论文基准） ───────────────────────────────────
    print("="*65)
    print("  [3/3] FCMEVOL — 原论文基准  NFE≈2.3×4350≈10,000")
    print("="*65)
    evol = FCMEvolOptimizer(lam=60, L=4350, m=20, seed=42, verbose=True)
    # 每100代打印一次
    import fcm_evol as fe_mod
    orig_verbose_interval = 100
    w_ev, fit_ev, hist_ev = evol.optimize(dim, fit_fn)
    fcm.set_weights(w_ev)
    np.save(os.path.join(RESULTS_DIR, "weights_evol.npy"), w_ev)
    np.save(os.path.join(RESULTS_DIR, "history_evol.npy"), hist_ev)
    mae_ev, rmse_ev, preds_ev = evaluate(fcm, X_obs_te, X_unobs_te, obs_idx, unobs_idx)
    results["FCMEVOL"] = {"MAE": mae_ev, "RMSE": rmse_ev, "final_fit": fit_ev, "preds": preds_ev}
    print(f"\n  FCMEVOL完成 — MAE={mae_ev:.4f}  RMSE={rmse_ev:.4f}\n")

    # ── 保存指标 ────────────────────────────────────────────────
    metrics = {
        alg: {"MAE": v["MAE"], "RMSE": v["RMSE"], "final_fit": v["final_fit"]}
        for alg, v in results.items()
    }
    with open(os.path.join(RESULTS_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    # ── 绘图 ────────────────────────────────────────────────────
    print("\n生成图表...")
    plot_convergence(
        [hist_de, hist_pso, hist_ev],
        ["DE (proposed)", "PSO", "FCMEVOL (baseline)"],
        os.path.join(RESULTS_DIR, "convergence.png")
    )
    plot_prediction(
        {"DE": preds_de, "PSO": preds_pso, "FCMEVOL": preds_ev},
        X_unobs_te, unobs_cols,
        os.path.join(RESULTS_DIR, "prediction.png")
    )
    plot_bar_metrics(metrics, os.path.join(RESULTS_DIR, "metrics_bar.png"))

    # ── 汇总 ────────────────────────────────────────────────────
    elapsed = time.time() - t_total
    print("\n" + "="*65)
    print("  训练完成！算法性能对比汇总")
    print("="*65)
    print(f"  {'算法':12s}  {'MAE':>8s}  {'RMSE':>8s}  {'最终适应度':>12s}")
    print("  " + "-"*50)
    for alg, m in metrics.items():
        marker = " ← 最优" if m["MAE"] == min(v["MAE"] for v in metrics.values()) else ""
        print(f"  {alg:12s}  {m['MAE']:>8.4f}  {m['RMSE']:>8.4f}  "
              f"{m['final_fit']:>12.6f}{marker}")
    print("="*65)
    print(f"  总用时: {elapsed:.0f}s ({elapsed/60:.1f}min)")
    print(f"  结果保存在: {RESULTS_DIR}/")
    print("  包含: weights_*.npy  history_*.npy  metrics.json")
    print("        convergence.png  prediction.png  metrics_bar.png")
    print("="*65)