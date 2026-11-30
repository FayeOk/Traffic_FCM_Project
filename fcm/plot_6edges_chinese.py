"""
plot_single.py
==============
每条路段单独一张图，完全复用train.py的风格
改动只有：
  1. 每次只画1个路段
  2. 图宽加大（x轴延长）
  3. 所有曲线粗细一致、线型一致（实线）
  4. 文字改为中文
"""

import os, sys, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(BASE, "..")
sys.path.insert(0, BASE)

plt.rcParams['font.sans-serif'] = [
    'PingFang SC', 'Heiti SC', 'STHeiti',
    'Arial Unicode MS', 'DejaVu Sans',
]
plt.rcParams['axes.unicode_minus'] = False

FIG_DIR = os.path.join(ROOT, "results", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# ── 数据加载（完全复用train.py） ──────────────────────────────
meta        = json.load(open(os.path.join(ROOT, "data", "metadata.json")))
all_edges   = meta["all_edges"]
obs_edges   = meta["observed_edges"]
unobs_edges = meta["unobserved_edges"]

norm_dir   = os.path.join(ROOT, "data", "normalized")
df_obs     = pd.read_csv(os.path.join(norm_dir, "occupancy_obs.csv"))
df_unobs   = pd.read_csv(os.path.join(norm_dir, "occupancy_unobs.csv"))
obs_cols   = [e for e in obs_edges   if e in df_obs.columns]
unobs_cols = [e for e in unobs_edges if e in df_unobs.columns]

if "run_id" in df_obs.columns:
    runs = df_obs["run_id"].unique()
    np.random.seed(42); np.random.shuffle(runs)
    test_runs = set(runs[int(len(runs)*0.8):])
    mask = df_obs["run_id"].isin(test_runs)
    X_obs_te   = df_obs[mask][obs_cols].values.astype(float)
    X_unobs_te = df_unobs[mask][unobs_cols].values.astype(float)
else:
    cut = int(len(df_obs)*0.8)
    X_obs_te   = df_obs[obs_cols].values[cut:].astype(float)
    X_unobs_te = df_unobs[unobs_cols].values[cut:].astype(float)

from fcm_model import FCMModel, build_adjacency_from_connections

CONNECTIONS = {
    "-11":["3","7","9","11"], "-7":["3","7","9","11"],
    "-9":["3","7","9","11"],  "-3":["3","7","9","11"],
    "3":["-3","13","15"],     "7":["110","202","E0"],
    "9":["17","19","25"],     "11":["-11"],
    "13":["-13","-17","-178"],"15":["-15"],
    "17":["-13","-17","-178"],"19":["33","37","49"],
    "25":["-25","52","84"],   "-13":["-3","13","15"],
    "-15":["-3","13","15"],   "-17":["17","19","25","-9"],
    "-19":["17","19","25","-9"],"-25":["17","19","25","-9"],
    "33":["-33","-52","-172"],"37":["-37","114","126"],
    "49":["-49"],             "52":["-33","-52","-172"],
    "84":["110","202","E0"],  "110":["-25","52","84"],
    "-33":["33","37","49"],   "-37":["33","37","49"],
    "-49":["33","37","49"],   "-52":["-25","52","84"],
    "126":["-13","-17","-178"],"114":["-114"],
    "-114":["-37","114","126"],"-178":["-37","114","126"],
    "172":["-33","-52","-172"],"-172":["172"],
    "202":["-202"],           "-202":["110","202","E0"],
    "E0":["-E0"],             "-E0":["110","202","-7"],
}

adj       = build_adjacency_from_connections(all_edges, CONNECTIONS)
obs_idx   = [all_edges.index(e) for e in obs_edges   if e in all_edges]
unobs_idx = [all_edges.index(e) for e in unobs_edges if e in all_edges]
res_dir   = os.path.join(ROOT, "results")

def get_preds(wfile):
    w = np.load(os.path.join(res_dir, wfile))
    fcm = FCMModel(all_edges, adj_matrix=adj)
    fcm.set_weights(w)
    return np.array([
        fcm.estimate_unobserved(X_obs_te[t], obs_idx, unobs_idx)
        for t in range(len(X_obs_te))
    ])

print("计算预测值...")
preds_de   = get_preds("weights_de.npy")
preds_pso  = get_preds("weights_pso.npy")
preds_evol = get_preds("weights_evol.npy")

# ── 只取前6条（与train.py一致） ───────────────────────────────
n_show    = min(6, len(unobs_cols))
show_cols = unobs_cols[:n_show]
t         = np.arange(len(X_obs_te))

# ── 颜色（与train.py完全一致） ────────────────────────────────
colors = {"DE": "#E74C3C", "PSO": "#3498DB", "FCMEVOL": "#27AE60"}

# ── 每条路段单独一张图 ────────────────────────────────────────
# ── 修改后的绘图逻辑 ────────────────────────────────────────
for col_idx in range(n_show):
    edge = show_cols[col_idx]
    k = unobs_cols.index(edge)

    # 16:5 的比例更适合放在论文中作为横向长图
    fig, ax = plt.subplots(figsize=(16, 5))

    # 1. 真实值：黑色加粗实线，作为基准 (Baseline)
    ax.plot(t, X_unobs_te[:, k], 
            "k-", linewidth=2.0, label="SUMO (真实值)", zorder=10)

    # 2. 算法对比：通过线型 (linestyle) 进行视觉区分
    # 你的主要改进算法 DE 建议使用最醒目的实线
    # 对比算法使用 虚线 (--) 或 点划线 (-.)
    styles = {
        "DE": {"ls": "-",  "alpha": 1.0, "lw": 1.8}, 
        "PSO": {"ls": "--", "alpha": 0.8, "lw": 1.5},
        "FCMEVOL": {"ls": "-.", "alpha": 0.8, "lw": 1.5}
    }

    for name, preds in [
        ("DE",      preds_de),
        ("PSO",     preds_pso),
        ("FCMEVOL", preds_evol),
    ]:
        ax.plot(t, preds[:, k],
                linestyle=styles[name]["ls"], 
                color=colors[name],
                linewidth=styles[name]["lw"], 
                label=f"{name} 估计值", 
                alpha=styles[name]["alpha"],
                zorder=5 if name == "DE" else 4)

    # 优化细节
    ax.set_title(f"路段 {edge} 交通占有率推算结果对比", fontsize=14, pad=15)
    ax.set_xlabel("时间步 (Time Step)", fontsize=12)
    ax.set_ylabel("占有率 (Occupancy, Normalized)", fontsize=12)
    
    # 图例放在外面或者右上角
    ax.legend(loc='upper right', fontsize=10, frameon=True, shadow=True)
    
    # 调整网格线，使其不干扰曲线
    ax.grid(True, linestyle=':', alpha=0.6)
    
    # 设置 y 轴范围，防止曲线贴边
    ax.set_ylim(-0.05, 1.05) 

    plt.tight_layout()
    # ... 保持后续保存逻辑不变 ...

    safe = edge.replace('-', 'm')
    path = os.path.join(FIG_DIR, f"pred_{col_idx+1}_{safe}.png")
    plt.savefig(path, dpi=180, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"[{col_idx+1}/{n_show}] 已保存: {os.path.basename(path)}")

print("\n完成！共生成6张图，每张一个路段")