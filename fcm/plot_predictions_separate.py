"""
plot_predictions_separate.py
============================
将FCM估计效果图拆分为单独页面输出
直接读取已训练的weights文件，无需重新训练
每条不可观测路段单独一张图，清晰展示

运行：python fcm/plot_predictions_separate.py
输出：results/figures/pred_edge_*.png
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

# ── 中文字体 ──────────────────────────────────────────────────
plt.rcParams['font.sans-serif'] = [
    'PingFang SC', 'Heiti SC', 'STHeiti',
    'Arial Unicode MS', 'DejaVu Sans',
]
plt.rcParams['axes.unicode_minus'] = False

# ── 配色 ──────────────────────────────────────────────────────
C_TRUE = "#1C2833"
C_DE   = "#E74C3C"
C_PSO  = "#2471A3"
C_EVOL = "#1E8449"
BG     = "#FAFAFA"
GRID   = "#EBEBEB"

FIG_DIR = os.path.join(ROOT, "results", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# ── 加载元数据 ────────────────────────────────────────────────
meta        = json.load(open(os.path.join(ROOT, "data", "metadata.json")))
all_edges   = meta["all_edges"]
obs_edges   = meta["observed_edges"]
unobs_edges = meta["unobserved_edges"]

# ── 加载数据（测试集） ────────────────────────────────────────
norm_dir = os.path.join(ROOT, "data", "normalized")
df_obs   = pd.read_csv(os.path.join(norm_dir, "occupancy_obs.csv"))
df_unobs = pd.read_csv(os.path.join(norm_dir, "occupancy_unobs.csv"))

obs_cols   = [e for e in obs_edges   if e in df_obs.columns]
unobs_cols = [e for e in unobs_edges if e in df_unobs.columns]

# 按run划分测试集（与train.py一致）
if "run_id" in df_obs.columns:
    runs = df_obs["run_id"].unique()
    np.random.seed(42); np.random.shuffle(runs)
    n_train  = int(len(runs) * 0.8)
    test_runs = set(runs[n_train:])
    mask = df_obs["run_id"].isin(test_runs)
    X_obs_te   = df_obs[mask][obs_cols].values.astype(float)
    X_unobs_te = df_unobs[mask][unobs_cols].values.astype(float)
    scenarios_te = df_obs[mask]["scenario"].values if "scenario" in df_obs.columns else None
else:
    n = len(df_obs)
    cut = int(n * 0.8)
    X_obs_te   = df_obs[obs_cols].values[cut:].astype(float)
    X_unobs_te = df_unobs[unobs_cols].values[cut:].astype(float)
    scenarios_te = None

print(f"测试集: {len(X_obs_te)}个时间步，{len(unobs_cols)}条不可观测路段")

# ── 加载FCM模型，生成三种算法的预测 ──────────────────────────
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

adj      = build_adjacency_from_connections(all_edges, CONNECTIONS)
obs_idx  = [all_edges.index(e) for e in obs_edges   if e in all_edges]
unobs_idx= [all_edges.index(e) for e in unobs_edges if e in all_edges]

results_dir = os.path.join(ROOT, "results")

def get_preds(weight_file):
    w = np.load(os.path.join(results_dir, weight_file))
    fcm = FCMModel(all_edges, adj_matrix=adj)
    fcm.set_weights(w)
    return np.array([
        fcm.estimate_unobserved(X_obs_te[t], obs_idx, unobs_idx)
        for t in range(len(X_obs_te))
    ])

print("计算DE预测...")
preds_de   = get_preds("weights_de.npy")
print("计算PSO预测...")
preds_pso  = get_preds("weights_pso.npy")
print("计算FCMEVOL预测...")
preds_evol = get_preds("weights_evol.npy")

# ── 计算各算法总体MAE ─────────────────────────────────────────
for name, preds in [("DE", preds_de), ("PSO", preds_pso), ("FCMEVOL", preds_evol)]:
    mae = np.mean(np.abs(preds - X_unobs_te))
    print(f"  {name} MAE={mae:.4f}")

# ── 每条路段单独出图 ──────────────────────────────────────────
t = np.arange(len(X_obs_te))

def style_ax(ax):
    ax.set_facecolor(BG)
    ax.grid(True, color=GRID, linewidth=0.9, linestyle='-', zorder=0)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#CCCCCC')
    ax.spines['bottom'].set_color('#CCCCCC')
    ax.tick_params(labelsize=11, colors='#444444')

print(f"\n开始生成{len(unobs_cols)}张单独路段图...")

for i, edge in enumerate(unobs_cols):
    fig, ax = plt.subplots(figsize=(12, 5))
    fig.patch.set_facecolor('white')
    style_ax(ax)

    true_val  = X_unobs_te[:, i]
    pred_de   = preds_de[:, i]
    pred_pso  = preds_pso[:, i]
    pred_evol = preds_evol[:, i]

    # 绘制曲线
    ax.plot(t, true_val,  color=C_TRUE, lw=2.2,
            label='SUMO 真实值', zorder=5, alpha=0.95)
    ax.plot(t, pred_pso,  color=C_PSO,  lw=1.6,
            label=f'PSO 估计值  (MAE={np.mean(np.abs(pred_pso-true_val)):.4f})',
            linestyle='--', zorder=4, alpha=0.9)
    ax.plot(t, pred_evol, color=C_EVOL, lw=1.6,
            label=f'FCMEVOL 估计值  (MAE={np.mean(np.abs(pred_evol-true_val)):.4f})',
            linestyle='-.', zorder=3, alpha=0.85)
    ax.plot(t, pred_de,   color=C_DE,   lw=1.6,
            label=f'DE 估计值  (MAE={np.mean(np.abs(pred_de-true_val)):.4f})',
            linestyle=':', zorder=2, alpha=0.85)

    # 场景分隔线（如果有场景标签）
    if scenarios_te is not None:
        scen = list(scenarios_te)
        for j in range(1, len(scen)):
            if scen[j] != scen[j-1]:
                ax.axvline(x=j, color='#AAAAAA', lw=1.2,
                           linestyle=':', alpha=0.7, zorder=1)
        # 场景标签
        changes = [0] + [j for j in range(1,len(scen)) if scen[j]!=scen[j-1]] + [len(scen)]
        labels_map = {'low':'低流量', 'peak':'高峰期', 'decay':'消散期'}
        for s_idx in range(len(changes)-1):
            mid = (changes[s_idx] + changes[s_idx+1]) // 2
            sc_name = labels_map.get(scen[changes[s_idx]], scen[changes[s_idx]])
            ax.text(mid, ax.get_ylim()[0] if ax.get_ylim()[0] > 0 else 0,
                    sc_name, fontsize=9, color='#999999',
                    ha='center', va='bottom', alpha=0.8)

    ax.set_xlabel("时间步（每步 60 秒）", fontsize=12, color='#444444')
    ax.set_ylabel("道路占有率（归一化）", fontsize=12, color='#444444')
    ax.set_title(
        f"不可观测路段  {edge}  的FCM估计效果对比（测试集）",
        fontsize=13, fontweight='bold', pad=12, color='#222222'
    )
    ax.legend(fontsize=10.5, framealpha=0.93,
              edgecolor='#DDDDDD', facecolor='white',
              loc='upper left')
    ax.set_xlim(0, len(t)-1)

    plt.tight_layout(pad=1.5)

    # 路段名中的"-"替换为"m"避免文件名问题
    safe_name = edge.replace('-', 'm')
    path = os.path.join(FIG_DIR, f"pred_edge_{safe_name}.png")
    plt.savefig(path, dpi=180, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  [{i+1:2d}/{len(unobs_cols)}] {edge:8s} → {os.path.basename(path)}")

print(f"\n全部完成！图表保存在: {FIG_DIR}")
print(f"共{len(unobs_cols)}张独立路段图 + 可用于答辩的对比图")