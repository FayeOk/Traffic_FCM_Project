"""
fcm_pso.py
==========
粒子群优化算法（Particle Swarm Optimization）用于FCM权重学习
作为DE算法的对比基准

PSO更新公式:
  v_i(t+1) = w*v_i(t) + c1*r1*(pbest_i - x_i(t)) + c2*r2*(gbest - x_i(t))
  x_i(t+1) = x_i(t) + v_i(t+1)

参数:
  w  : 惯性权重（inertia weight），控制粒子保持原速度的程度
  c1 : 个体学习因子（cognitive coefficient）
  c2 : 社会学习因子（social coefficient）

参考: Kennedy & Eberhart (1995)
"""

import numpy as np
import time


class PSOOptimizer:
    """
    标准PSO优化器

    参数:
      n_particles : 粒子数量
      w           : 惯性权重，通常0.4~0.9（线性递减效果更好）
      c1          : 个体学习因子，通常2.0
      c2          : 社会学习因子，通常2.0
      max_iter    : 最大迭代次数
    """

    def __init__(self, n_particles=50, w=0.7, c1=1.5, c2=1.5,
                 max_iter=10, seed=42, verbose=True):
        self.n_particles = n_particles
        self.w           = w
        self.c1          = c1
        self.c2          = c2
        self.max_iter    = max_iter
        self.verbose     = verbose
        np.random.seed(seed)
        self.history     = []

    def optimize(self, dim, fitness_fn, bounds=(-1.0, 1.0)):
        lo, hi = bounds
        v_max  = (hi - lo) * 0.2  # 速度上限

        # 初始化位置和速度
        X = np.random.uniform(lo, hi, (self.n_particles, dim))
        V = np.random.uniform(-v_max, v_max, (self.n_particles, dim))

        # 计算初始适应度
        fit  = np.array([fitness_fn(X[i]) for i in range(self.n_particles)])
        pbest      = X.copy()
        pbest_fit  = fit.copy()
        gbest_idx  = np.argmin(fit)
        gbest      = X[gbest_idx].copy()
        gbest_fit  = fit[gbest_idx]
        self.history = [gbest_fit]

        if self.verbose:
            print(f"  [PSO] 初始化完成  dim={dim}  n={self.n_particles}  "
                  f"w={self.w}  c1={self.c1}  c2={self.c2}")
            print(f"  [PSO] 初始最优适应度: {gbest_fit:.6f}")

        t_start = time.time()

        for gen in range(self.max_iter):
            # 线性递减惯性权重（改进标准PSO）
            w_curr = self.w - (self.w - 0.4) * gen / self.max_iter

            r1 = np.random.rand(self.n_particles, dim)
            r2 = np.random.rand(self.n_particles, dim)

            # 更新速度
            V = (w_curr * V
                 + self.c1 * r1 * (pbest - X)
                 + self.c2 * r2 * (gbest - X))
            V = np.clip(V, -v_max, v_max)

            # 更新位置
            X = np.clip(X + V, lo, hi)

            # 更新个体最优和全局最优
            fit = np.array([fitness_fn(X[i]) for i in range(self.n_particles)])
            improved = fit < pbest_fit
            pbest[improved]     = X[improved]
            pbest_fit[improved] = fit[improved]

            gen_best_idx = np.argmin(pbest_fit)
            if pbest_fit[gen_best_idx] < gbest_fit:
                gbest     = pbest[gen_best_idx].copy()
                gbest_fit = pbest_fit[gen_best_idx]

            self.history.append(gbest_fit)

            if self.verbose and (gen + 1) % 10 == 0:
                elapsed = time.time() - t_start
                print(f"  [PSO] gen={gen+1:4d}/{self.max_iter}  "
                      f"best_fit={gbest_fit:.6f}  "
                      f"elapsed={elapsed:.1f}s")

            if len(self.history) > 20:
                if abs(self.history[-1] - self.history[-20]) < 1e-8:
                    if self.verbose:
                        print(f"  [PSO] 早停于第{gen+1}代")
                    break

        if self.verbose:
            print(f"  [PSO] 优化完成  最终适应度={gbest_fit:.6f}")

        return gbest, gbest_fit, self.history