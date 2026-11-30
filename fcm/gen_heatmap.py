"""
生成FCM权重矩阵热力图
在Mac本地运行：python fcm/gen_heatmap.py
"""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(BASE, "..")
sys.path.insert(0, BASE)

plt.rcParams['font.sans-serif'] = ['PingFang SC','Heiti SC','Arial Unicode MS','DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

FIG_DIR = os.path.join(ROOT, "results", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# ── 加载数据 ──────────────────────────────────────────────────
meta      = json.load(open(os.path.join(ROOT, "data", "metadata.json")))
all_edges = meta["all_edges"]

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

adj = build_adjacency_from_connections(all_edges, CONNECTIONS)
fcm = FCMModel(all_edges, adj_matrix=adj)
w   = np.load(os.path.join(ROOT, "results", "weights_pso.npy"))
fcm.set_weights(w)
W   = fcm.W   # 38×38

# ── 图1：全矩阵热力图（38×38）─────────────────────────────────
fig, ax = plt.subplots(figsize=(14, 12))
fig.patch.set_facecolor("white")

# 只显示非零元素，零值用白色
W_disp = W.copy()
cmap = plt.cm.RdBu_r       # 红=正向因果，蓝=负向因果
norm = mcolors.TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1)

im = ax.imshow(W_disp, cmap=cmap, norm=norm, aspect="auto")

# 坐标轴标签
ax.set_xticks(range(len(all_edges)))
ax.set_yticks(range(len(all_edges)))
ax.set_xticklabels(all_edges, rotation=90, fontsize=7.5)
ax.set_yticklabels(all_edges, fontsize=7.5)

ax.set_xlabel("源路段 j（影响方）", fontsize=11, labelpad=8)
ax.set_ylabel("目标路段 i（被影响方）", fontsize=11, labelpad=8)
ax.set_title("图6-1  FCM因果权重矩阵热力图（PSO最优权重，38×38）\n"
             "红色=正向因果（拥堵传播），蓝色=负向因果（分流缓解），白色=无直接连接",
             fontsize=12, fontweight="bold", pad=12)

cbar = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
cbar.set_label("因果权重 eij ∈ [-1, 1]", fontsize=10)
cbar.ax.tick_params(labelsize=9)

# 可观测/不可观测路段分隔线
obs_edges   = meta["observed_edges"]
unobs_edges = meta["unobserved_edges"]
obs_idx     = [all_edges.index(e) for e in obs_edges   if e in all_edges]
unobs_idx   = [all_edges.index(e) for e in unobs_edges if e in all_edges]

# 标注可观测路段（顶部/左侧蓝色刻度）
for idx in obs_idx:
    ax.get_xticklabels()[idx].set_color("#1F77B4")
    ax.get_yticklabels()[idx].set_color("#1F77B4")

# 图例说明
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor="#1F77B4", label="蓝色刻度 = 可观测路段（18条）"),
    Patch(facecolor="#444444", label="黑色刻度 = 不可观测路段（20条）"),
]
ax.legend(handles=legend_elements, loc="upper right",
          fontsize=9, framealpha=0.9, bbox_to_anchor=(1.18, 1.0))

plt.tight_layout()
path = os.path.join(FIG_DIR, "fig_heatmap_full.png")
plt.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
plt.close()
print(f"热力图（全矩阵）已保存: {path}")

# ── 图2：子矩阵热力图（16×16，核心路段）────────────────────────
# 选取主要交叉口附近的有代表性路段
key_edges = ["-7","7","-9","9","-3","3","-11","11",
             "-19","19","-25","25","-33","33","84","110"]
key_idx   = [all_edges.index(e) for e in key_edges if e in all_edges]
W_sub     = W[np.ix_(key_idx, key_idx)]

fig, ax = plt.subplots(figsize=(10, 9))
fig.patch.set_facecolor("white")

im = ax.imshow(W_sub, cmap=cmap, norm=norm, aspect="auto")

ax.set_xticks(range(len(key_edges)))
ax.set_yticks(range(len(key_edges)))
ax.set_xticklabels(key_edges, rotation=45, ha="right", fontsize=10)
ax.set_yticklabels(key_edges, fontsize=10)

# 在格子内标注数值（非零部分）
for i in range(len(key_edges)):
    for j in range(len(key_edges)):
        val = W_sub[i, j]
        if abs(val) > 0.05:
            color = "white" if abs(val) > 0.5 else "black"
            ax.text(j, i, f"{val:+.2f}", ha="center", va="center",
                    fontsize=7.5, color=color, fontweight="bold")

ax.set_xlabel("源路段 j（影响方）", fontsize=11, labelpad=8)
ax.set_ylabel("目标路段 i（被影响方）", fontsize=11, labelpad=8)
ax.set_title("图6-2  核心路段因果权重子矩阵（16×16）\n"
             "数值即为权重 eij，揭示路段间拥堵传播的方向与强度",
             fontsize=12, fontweight="bold", pad=12)

cbar = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
cbar.set_label("因果权重 eij", fontsize=10)
cbar.ax.tick_params(labelsize=9)

plt.tight_layout()
path2 = os.path.join(FIG_DIR, "fig_heatmap_sub.png")
plt.savefig(path2, dpi=180, bbox_inches="tight", facecolor="white")
plt.close()
print(f"热力图（子矩阵）已保存: {path2}")

# ── 图3：最强因果关系条形图（Top15）────────────────────────────
pairs = []
for i in range(len(all_edges)):
    for j in range(len(all_edges)):
        if abs(W[i,j]) > 0.05:
            pairs.append((W[i,j], all_edges[j], all_edges[i]))
pairs.sort(key=lambda x: abs(x[0]), reverse=True)
top = pairs[:15]

vals   = [x[0] for x in top]
labels = [f"{x[1]}→{x[2]}" for x in top]
colors = ["#C0392B" if v > 0 else "#1F77B4" for v in vals]

fig, ax = plt.subplots(figsize=(10, 6))
fig.patch.set_facecolor("white")
ax.set_facecolor("#F8F9FA")

bars = ax.barh(range(len(top)), vals, color=colors, alpha=0.85, zorder=3)
ax.set_yticks(range(len(top)))
ax.set_yticklabels(labels, fontsize=10)
ax.axvline(0, color="#333333", lw=1.2, zorder=4)
ax.set_xlabel("因果权重值 eij", fontsize=11)
ax.set_title("图6-3  FCM因果权重Top15路段对\n（红色=正向因果/拥堵传播，蓝色=负向因果/分流缓解）",
             fontsize=12, fontweight="bold", pad=10)
ax.grid(True, axis="x", alpha=0.3, linestyle="--")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.invert_yaxis()

for bar, val in zip(bars, vals):
    ax.text(val + (0.02 if val > 0 else -0.02), bar.get_y() + bar.get_height()/2,
            f"{val:+.3f}", va="center", ha="left" if val > 0 else "right",
            fontsize=9, fontweight="bold")

plt.tight_layout()
path3 = os.path.join(FIG_DIR, "fig_top15_weights.png")
plt.savefig(path3, dpi=180, bbox_inches="tight", facecolor="white")
plt.close()
print(f"Top15因果权重图已保存: {path3}")
print("\n三张图全部生成完毕！")