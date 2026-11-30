"""
fcm_de.py
=========
差分进化算法（Differential Evolution）用于FCM权重学习
本文核心创新算法

DE算法三个操作（数学定义）:

1. 变异 (Mutation):
   V_i = X_r1 + F * (X_r2 - X_r3)
   其中 r1,r2,r3 从种群中随机选取且互不相同，F为缩放因子

2. 交叉 (Crossover):
   U_ij = V_ij  if rand() <= CR
          X_ij  otherwise
   其中CR为交叉概率，保证至少一个维度来自变异向量

3. 选择 (Selection):
   X_i^{t+1} = U_i  if phi(U_i) <= phi(X_i)
               X_i  otherwise

适应度函数（MSE）:
   phi(E) = (1/m*T) * sum_t sum_i (A_i^FCM(t) - A_i^SUMO(t))^2
   m = 不可观测路段数，T = 时间步数

参考: Storn & Price (1997) "Differential Evolution - A Simple and
Efficient Heuristic for Global Optimization over Continuous Spaces"
"""

import numpy as np
import time


def fitness(w_vector, fcm_model, X_obs, X_unobs,
            obs_indices, unobs_indices):
    """
    适应度函数：MSE between FCM估计值 and SUMO真实值

    参数:
      w_vector     : 当前权重向量（待评估的个体）
      fcm_model    : FCMModel实例
      X_obs        : 可观测路段数据，shape=(T, n_obs)
      X_unobs      : 不可观测路段真实数据，shape=(T, n_unobs)
      obs_indices  : 可观测路段索引
      unobs_indices: 不可观测路段索引

    返回:
      mse : float，越小越好
    """
    fcm_model.set_weights(w_vector)
    T = X_obs.shape[0]
    errors = []
    for t in range(T):
        est = fcm_model.estimate_unobserved(
            X_obs[t], obs_indices, unobs_indices
        )
        errors.append(np.mean((est - X_unobs[t]) ** 2))
    return float(np.mean(errors))


class DEOptimizer:
    """
    差分进化优化器（DE/rand/1/bin 变体）

    参数:
      NP : 种群大小（Population size），建议 10*D ~ 20*D
      F  : 缩放因子（Scale factor），取值(0,2]，通常0.5~0.9
      CR : 交叉概率（Crossover rate），取值[0,1]，通常0.7~0.9
      max_iter : 最大迭代次数

    DE/rand/1/bin 含义:
      rand  = 从种群随机选基向量（非最优个体）
      1     = 使用1个差分向量
      bin   = 二项式交叉
    """

    def __init__(self, NP=50, F=0.8, CR=0.9, max_iter=200,
                 seed=42, verbose=True):
        self.NP       = NP
        self.F        = F
        self.CR       = CR
        self.max_iter = max_iter
        self.verbose  = verbose
        np.random.seed(seed)

        # 记录收敛过程（用于画图）
        self.history = []

    def optimize(self, dim, fitness_fn, bounds=(-1.0, 1.0)):
        """
        运行DE优化

        参数:
          dim        : 搜索空间维度（权重向量长度）
          fitness_fn : 适应度函数，接受w_vector返回float
          bounds     : 权重取值范围，默认[-1,1]

        返回:
          best_w     : 最优权重向量
          best_fit   : 最优适应度值
          history    : 每代最优适应度列表
        """
        lo, hi = bounds

        # ── Step 1: 初始化种群 ──────────────────────────────
        # 在[-1,1]范围内随机初始化NP个个体
        population = np.random.uniform(lo, hi, (self.NP, dim))

        # 计算初始适应度
        fit_values = np.array([fitness_fn(population[i]) for i in range(self.NP)])
        best_idx   = np.argmin(fit_values)
        best_w     = population[best_idx].copy()
        best_fit   = fit_values[best_idx]
        self.history = [best_fit]

        if self.verbose:
            print(f"  [DE] 初始化完成  dim={dim}  NP={self.NP}  "
                  f"F={self.F}  CR={self.CR}")
            print(f"  [DE] 初始最优适应度: {best_fit:.6f}")

        t_start = time.time()

        # ── Step 2: 进化迭代 ────────────────────────────────
        for gen in range(self.max_iter):
            for i in range(self.NP):

                # 变异：随机选3个不同个体 r1,r2,r3 (均不等于i)
                candidates = [k for k in range(self.NP) if k != i]
                r1, r2, r3 = np.random.choice(candidates, 3, replace=False)

                # 变异向量 V = X_r1 + F*(X_r2 - X_r3)
                V = population[r1] + self.F * (population[r2] - population[r3])
                # 边界处理：截断到[-1,1]
                V = np.clip(V, lo, hi)

                # 交叉：生成试验向量U
                U = np.where(
                    np.random.rand(dim) <= self.CR,
                    V,
                    population[i]
                )
                # 保证至少一个维度来自V（bin交叉的标准要求）
                j_rand = np.random.randint(dim)
                U[j_rand] = V[j_rand]

                # 选择：如果U比X_i好则替换
                fit_u = fitness_fn(U)
                if fit_u <= fit_values[i]:
                    population[i] = U
                    fit_values[i] = fit_u

                    if fit_u < best_fit:
                        best_fit = fit_u
                        best_w   = U.copy()

            self.history.append(best_fit)

            # 每10代打印一次进度
            if self.verbose and (gen + 1) % 10 == 0:
                elapsed = time.time() - t_start
                print(f"  [DE] gen={gen+1:4d}/{self.max_iter}  "
                      f"best_fit={best_fit:.6f}  "
                      f"elapsed={elapsed:.1f}s")

            # 早停：适应度变化极小
            if len(self.history) > 20:
                recent_change = abs(self.history[-1] - self.history[-20])
                if recent_change < 1e-9:
                    if self.verbose:
                        print(f"  [DE] 早停于第{gen+1}代（收敛）")
                    break

        if self.verbose:
            print(f"  [DE] 优化完成  最终适应度={best_fit:.6f}")

        return best_w, best_fit, self.history