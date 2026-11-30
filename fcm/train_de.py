"""
train_optimized_de.py
=====================
FCM模型训练 - 针对性优化实验版本 (DE Algorithm Only)
依据演化计算理论，通过“大种群、低扰动”策略打破早停僵局。
NFE = NP(100) * max_iter(100) = 10,000 (保持计算预算公平性)
"""

import os, sys, json, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 基础路径配置
BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(BASE, "..")
sys.path.insert(0, BASE)

from fcm_model import FCMModel, build_adjacency_from_connections, load_metadata
from fcm_de    import DEOptimizer, fitness

# 字体设置 (适配论文图片)
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'Heiti TC', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 184维稀疏拓扑连接关系 (保持不变)
CONNECTIONS = {
    "-11": ["3","7","9","11"], "-7":  ["3","7","9","11"],
    "-9":  ["3","7","9","11"], "-3":  ["3","7","9","11"],
    "3":   ["-3","13","15"],   "7":   ["110","202","E0"],
    "9":   ["17","19","25"],   "11":  ["-11"],
    "13":  ["-13","-17","-178"], "15":  ["-15"],
    "17":  ["-13","-17","-178"], "19":  ["33","37","49"],
    "25":  ["-25","52","84"],   "-13": ["-3","13","15"],
    "-15": ["-3","13","15"],   "-17": ["17","19","25","-9"],
    "-19": ["17","19","25","-9"], "-25": ["17","19","25","-9"],
    "33":  ["-33","-52","-172"], "37":  ["-37","114","126"],
    "49":  ["-49"],               "52":  ["-33","-52","-172"],
    "84":  ["110","202","E0"],   "110": ["-25","52","84"],
    "-33": ["33","37","49"],     "-37": ["33","37","49"],
    "-49": ["33","37","49"],     "-52": ["-25","52","84"],
    "126": ["-13","-17","-178"], "114": ["-114"],
    "-114":["-37","114","126"],  "-178":["-37","114","126"],
    "172": ["-33","-52","-172"], "-172":["172"],
    "202": ["-202"],             "-202":["110","202","E0"],
    "E0":  ["-E0"],              "-E0": ["110","202","-7"],
}

RESULTS_DIR = os.path.join(ROOT, "results")

def load_data(meta):
    norm_dir = os.path.join(ROOT, "data", "normalized")
    df_obs   = pd.read_csv(os.path.join(norm_dir, "occupancy_obs.csv"))
    df_unobs = pd.read_csv(os.path.join(norm_dir, "occupancy_unobs.csv"))
    obs_cols   = [e for e in meta["observed_edges"] if e in df_obs.columns]
    unobs_cols = [e for e in meta["unobserved_edges"] if e in df_unobs.columns]
    return df_obs, df_unobs, obs_cols, unobs_cols

def evaluate(fcm_model, X_obs_te, X_unobs_te, obs_idx, unobs_idx):
    preds = np.array([
        fcm_model.estimate_unobserved(X_obs_te[t], obs_idx, unobs_idx)
        for t in range(len(X_obs_te))
    ])
    mae  = float(np.mean(np.abs(preds - X_unobs_te)))
    rmse = float(np.sqrt(np.mean((preds - X_unobs_te)**2)))
    return mae, rmse, preds

if __name__ == "__main__":
    os.makedirs(RESULTS_DIR, exist_ok=True)
    t_start = time.time()

    # 1. 初始化元数据与路网
    meta = load_metadata(os.path.join(ROOT, "data", "metadata.json"))
    df_obs, df_unobs, obs_cols, unobs_cols = load_data(meta)
    
    all_edges = meta["all_edges"]
    obs_idx   = [all_edges.index(e) for e in obs_cols]
    unobs_idx = [all_edges.index(e) for e in unobs_cols]

    # 数据集切分 (按80%比例)
    n_train = int(len(df_obs) * 0.8)
    X_obs_tr   = df_obs[obs_cols].values[:n_train]
    X_unobs_tr = df_unobs[unobs_cols].values[:n_train]
    X_obs_te   = df_obs[obs_cols].values[n_train:]
    X_unobs_te = df_unobs[unobs_cols].values[n_train:]

    # 2. 构建FCM
    adj = build_adjacency_from_connections(all_edges, CONNECTIONS)
    fcm = FCMModel(all_edges, adj_matrix=adj)
    dim = fcm.weight_dim()

    def fit_fn(w):
        return fitness(w, fcm, X_obs_tr, X_unobs_tr, obs_idx, unobs_idx)

    print("\n" + "="*60)
    print(f" 启动 DE 优化实验 - 维度: {dim} | 目标 NFE: 10,000")
    print("="*60)

    # 3. 运行优化后的 DE 算法
    # 学术依据：增加 NP 到 100 覆盖解空间，降低 F 和 CR 实现稳健演化
    de = DEOptimizer(NP=100, F=0.5, CR=0.4, max_iter=100, seed=42)
    
    print(f" [DE] 配置: NP=100, F=0.5, CR=0.4, MaxIter=100")
    w_de, fit_de, hist_de = de.optimize(dim, fit_fn)
    
    # 保存优化结果
    fcm.set_weights(w_de)
    np.save(os.path.join(RESULTS_DIR, "weights_de_opt.npy"), w_de)
    np.save(os.path.join(RESULTS_DIR, "history_de_opt.npy"), hist_de)
    
    mae_de, rmse_de, preds_de = evaluate(fcm, X_obs_te, X_unobs_te, obs_idx, unobs_idx)

    # =================================================================
    # PSO 和 FCMEVOL 已注释掉，仅作为逻辑参考
    # =================================================================
    """
    print(" [PSO] 跳过运行...")
    print(" [FCMEVOL] 跳过运行...")
    """

    # 4. 生成优化实验报告
    print("\n" + "="*60)
    print(" 优化实验结果分析")
    print("-" * 60)
    print(f" 最终适应度 (MSE): {fit_de:.6f}")
    print(f" 测试集 MAE:      {mae_de:.4f}")
    print(f" 测试集 RMSE:     {rmse_de:.4f}")
    print(f" 总耗时:          {time.time()-t_start:.1f}s")
    print("="*60)

    # 5. 绘制单算法收敛图 (用于观察是否打破32代僵局)
    plt.figure(figsize=(8, 5))
    plt.plot(hist_de, color='#E74C3C', linewidth=2, label='DE (Optimized)')
    plt.xlabel('Generation')
    plt.ylabel('Fitness (MSE)')
    plt.title('Convergence Curve of Optimized DE')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.savefig(os.path.join(RESULTS_DIR, "convergence_optimized.png"), dpi=150)
    print(f"\n 收敛曲线已保存至: results/convergence_optimized.png")