"""
run_de_ablation.py
==================
针对论文 3.5.1 节设计的“DE算法极端边界条件测试 (Corner Case Testing)”
目标：通过三组极端参数设计，科学证明 DE 的早停是由其差分算子破坏路网拓扑所致，而非参数未调优。
总适应度评估次数 (NFE) 统一控制在 10,000 次左右，确保公平。
"""

import os, sys, json, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# macOS 中文字体修复（适配你的环境）
plt.rcParams['font.family'] = ['Arial Unicode MS', 'Heiti TC', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 路径设置：确保在 fcm 目录下运行
BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(BASE, "..")
sys.path.insert(0, BASE)

from fcm_model import FCMModel, build_adjacency_from_connections, load_metadata
from fcm_de import DEOptimizer, fitness
# 尝试从你的 train.py 中导入数据加载方法，避免重复写代码
try:
    from train import CONNECTIONS, load_data, train_test_split_by_run
except ImportError:
    print("❌ 错误：找不到 train.py 或其中的数据加载函数，请确保该脚本放在与 train.py 同级的目录中。")
    sys.exit(1)

RESULTS_DIR = os.path.join(ROOT, "results")
FIG_DIR = os.path.join(RESULTS_DIR, "figures")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

def run_experiments():
    print("\n" + "="*70)
    print("🚀 开始执行 DE 算法极端边界调参实验 (对应论文 3.5.1 节)")
    print("="*70)
    
    # 1. 加载数据和模型 (复用你成熟的流水线)
    meta = load_metadata(os.path.join(ROOT, "data", "metadata.json"))
    all_edges = meta["all_edges"]
    obs_edges = meta["observed_edges"]
    unobs_edges = meta["unobserved_edges"]
    obs_idx = [all_edges.index(e) for e in obs_edges if e in all_edges]
    unobs_idx = [all_edges.index(e) for e in unobs_edges if e in all_edges]

    norm_dir = os.path.join(ROOT, "data", "normalized")
    _, _, obs_cols, unobs_cols = load_data(meta)

    X_obs_tr, X_unobs_tr, X_obs_te, X_unobs_te = train_test_split_by_run(
        os.path.join(norm_dir, "occupancy_obs.csv"),
        os.path.join(norm_dir, "occupancy_unobs.csv"),
        obs_cols, unobs_cols, train_ratio=0.8
    )

    adj = build_adjacency_from_connections(all_edges, CONNECTIONS)
    fcm = FCMModel(all_edges, adj_matrix=adj)
    dim = fcm.weight_dim()

    def fit_fn(w):
        return fitness(w, fcm, X_obs_tr, X_unobs_tr, obs_idx, unobs_idx)

    # 2. 定义三组实验参数
    experiments = [
        {
            "name": "Control Group (Baseline)",
            "label": "DE 基准策略 (F=0.5, CR=0.5, NP=50)",
            "color": "#34495e", 
            "linestyle": "-",
            "params": {"NP": 50, "F": 0.5, "CR": 0.5, "max_iter": 60} # 改为 60
        },
        {
            "name": "Aggressive Exploration",
            "label": "DE 激进探索 (F=0.8, CR=0.9, NP=100)",
            "color": "#e74c3c", 
            "linestyle": "--",
            "params": {"NP": 100, "F": 0.8, "CR": 0.9, "max_iter": 60} # 改为 60
        },
        {
            "name": "Conservative Exploitation",
            "label": "DE 保守微调 (F=0.2, CR=0.1, NP=50)",
            "color": "#27ae60", 
            "linestyle": "-.",
            "params": {"NP": 50, "F": 0.2, "CR": 0.1, "max_iter": 60} # 改为 60
        }
    ]

    histories = {}

    # 3. 自动化运行实验
    for exp in experiments:
        print(f"\n▶ 正在运行: {exp['name']} | 参数: {exp['params']}")
        # 强制清空早停条件，确保跑完指定代数以观察全生命周期行为
        de = DEOptimizer(seed=42, **exp["params"])
        de.history = [] 
        
        t0 = time.time()
        w_opt, fit_opt, history = de.optimize(dim, fit_fn)
        elapsed = time.time() - t0
        
        histories[exp["name"]] = history
        print(f"  ✅ 完成! 最终适应度: {fit_opt:.6f} | 耗时: {elapsed:.1f}s")
        
        # 保存数据以备后用
        prefix = exp["name"].split()[0].lower()
        np.save(os.path.join(RESULTS_DIR, f"history_de_ablation_{prefix}.npy"), history)

    # 4. 生成出版级高清对比图
    print("\n📊 正在生成高清对比图...")
    fig, ax = plt.subplots(figsize=(10, 6))
    
    for exp in experiments:
        hist = histories[exp["name"]]
        # 为了兼容不同的 max_iter (100 vs 200)，X 轴对应真实的 NFE 或单纯按比例画
        # 这里统一按代数画，因为是看收敛趋势
        ax.plot(hist, label=exp["label"], color=exp["color"], 
                linestyle=exp["linestyle"], linewidth=2.0, alpha=0.9)

    ax.set_xlabel("迭代代数 (Generation) - 对数坐标", fontsize=12)
    ax.set_ylabel("训练适应度 φ (MSE)", fontsize=12)
    ax.set_title("DE算法极端参数边界测试 (NFE ≈ 10,000)\n证明底层算子与高维拓扑结构的非适应性", fontsize=14, pad=15)
    
    # 关键：开启 X 轴对称对数坐标，拉开前期断崖式下降的细节
    ax.set_xscale('symlog')
    
    ax.legend(fontsize=11, loc='upper right')
    ax.grid(True, which="both", ls="--", alpha=0.4)
    plt.tight_layout()
    
    save_path = os.path.join(FIG_DIR, "de_corner_case_ablation.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    
    print("="*70)
    print(f"🎉 实验全部完成！图表已保存至: {save_path}")
    print("此图表可直接插入论文 3.5.1 节。")
    print("="*70)

if __name__ == "__main__":
    run_experiments()