"""
fcm_model.py
============
FCM模型核心：结构定义、状态更新、因果图构建

对标 Chmiel & Szwed (2015):
  - 每条路段 = 一个FCM概念节点
  - 节点激活值 = occupancy (归一化到[0,1])
  - 权重矩阵E: e_ij 表示路段j对路段i的因果影响
  - 激活函数: sigmoid S(x) = 1/(1+exp(-beta*x))
  - 稀疏约束: 只有路网中相邻路段之间才允许有非零权重
"""

import json
import numpy as np

# sigmoid激活函数参数（原论文使用sigmoid）
BETA = 5.0  # 控制sigmoid陡度，beta越大越接近阶跃函数


def sigmoid(x, beta=BETA):
    """sigmoid激活函数，将值映射到(0,1)"""
    return 1.0 / (1.0 + np.exp(-beta * np.clip(x, -500, 500)))


class FCMModel:
    """
    模糊认知图模型

    参数:
      edges      : 所有路段ID列表（FCM节点）
      adj_matrix : 邻接矩阵，adj[i][j]=1表示路段j到路段i有直接连接
                   用于实施稀疏约束（只有相邻路段间才有因果权重）
      beta       : sigmoid函数陡度参数

    权重矩阵E:
      shape = (n, n)，E[i][j] 表示路段j对路段i的影响强度
      取值范围 [-1, 1]
      稀疏约束：adj_matrix[i][j]=0 的位置强制 E[i][j]=0
    """

    def __init__(self, edges, adj_matrix=None, beta=BETA):
        self.edges = list(edges)
        self.n = len(edges)
        self.edge_idx = {e: i for i, e in enumerate(edges)}
        self.beta = beta

        # 邻接矩阵（稀疏约束掩码）
        if adj_matrix is not None:
            self.adj = np.array(adj_matrix, dtype=float)
        else:
            # 默认全连接（不施加稀疏约束）
            self.adj = np.ones((self.n, self.n)) - np.eye(self.n)

        # 权重矩阵（初始化为0，由学习算法填充）
        self.W = np.zeros((self.n, self.n))

    def set_weights(self, w_vector):
        """
        从一维权重向量设置权重矩阵
        w_vector只包含adj=1位置的权重（稀疏存储）
        """
        W = np.zeros((self.n, self.n))
        mask_indices = np.argwhere(self.adj > 0)
        for k, (i, j) in enumerate(mask_indices):
            W[i, j] = np.clip(w_vector[k], -1.0, 1.0)
        self.W = W

    def get_weights_vector(self):
        """将权重矩阵转为一维向量（只取adj=1的位置）"""
        mask_indices = np.argwhere(self.adj > 0)
        return np.array([self.W[i, j] for i, j in mask_indices])

    def weight_dim(self):
        """权重向量的维度（需要学习的参数数量）"""
        return int(np.sum(self.adj > 0))

    def infer(self, A0, max_iter=10, tol=1e-3):
        """
        FCM推理：从初始状态A0出发，迭代到稳定状态
        对应原论文公式(2): A_i(k+1) = S(sum_j e_ij * A_j(k))

        参数:
          A0       : 初始状态向量，shape=(n,)
          max_iter : 最大迭代次数
          tol      : 收敛阈值（对应原论文公式4）

        返回:
          A_steady : 稳定状态向量，shape=(n,)
        """
        A = np.array(A0, dtype=float).copy()
        for _ in range(max_iter):
            A_new = sigmoid(self.W @ A, self.beta)
            if np.max(np.abs(A_new - A)) < tol:
                break
            A = A_new
        return A_new

    def estimate_unobserved(self, obs_values, obs_indices, unobs_indices, max_iter=20):
        """
        核心功能：从可观测路段的occupancy估计不可观测路段的occupancy
        对标原论文的核心应用场景

        参数:
          obs_values   : 可观测路段的occupancy值，shape=(n_obs,)
          obs_indices  : 可观测路段在edges中的索引
          unobs_indices: 不可观测路段在edges中的索引

        返回:
          unobs_est: 不可观测路段的估计值，shape=(n_unobs,)
        """
        # 构建初始状态：可观测路段用实测值，不可观测路段初始化为0.5
        A0 = np.full(self.n, 0.5)
        for i, idx in enumerate(obs_indices):
            A0[idx] = obs_values[i]

        A_steady = self.infer(A0, max_iter)
        return A_steady[unobs_indices]


def build_adjacency_from_connections(edges, connections_dict):
    """
    根据路网连接关系构建FCM邻接矩阵

    connections_dict: {from_edge: [to_edge1, to_edge2, ...]}
    如果路段A连接到路段B（A->B），则B的状态受A影响
    即 adj[idx(B)][idx(A)] = 1

    同时添加反向影响（交通流的上下游关系）
    """
    n = len(edges)
    idx = {e: i for i, e in enumerate(edges)}
    adj = np.zeros((n, n))

    for from_e, to_list in connections_dict.items():
        if from_e not in idx:
            continue
        for to_e in to_list:
            if to_e not in idx:
                continue
            i, j = idx[to_e], idx[from_e]
            adj[i][j] = 1  # 下游受上游影响
            adj[j][i] = 1  # 上游也受下游影响（拥堵回溯）

    return adj


def load_metadata(meta_path):
    """加载数据采集时生成的元数据"""
    with open(meta_path, encoding="utf-8") as f:
        return json.load(f)