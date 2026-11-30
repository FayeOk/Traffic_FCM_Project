"""
fcm_evol.py
===========
FCMEVOL算法复现（对标 Chmiel & Szwed 2015）
作为基准算法

核心机制:
  - 种群分为两部分：前m个（BREADTH搜索）+ 后(λ-m)个（DEPTH搜索）
  - 交叉算子: BlendAlphaCrossover(BAC) + BlendAlphaBetaCrossover(BABC)
  - 变异算子: 随机变异(RM) + 局部优化(LO)
  - 适应度函数: 原论文公式(5)的区间惩罚函数 或 MSE

原论文参数:
  λ=60, L=100, m=20, pLO=0.1, pRM=0.2, pBAC=0.6, pBACB=0.4
"""

import numpy as np
import time


def blend_alpha_crossover(p1, p2, alpha=None):
    """BlendAlphaCrossover (BAC): alpha随机选取"""
    if alpha is None:
        alpha = np.random.uniform(0, 1)
    lo = np.minimum(p1, p2) - alpha * np.abs(p1 - p2)
    hi = np.maximum(p1, p2) + alpha * np.abs(p1 - p2)
    child = np.random.uniform(lo, hi)
    return np.clip(child, -1.0, 1.0)


def blend_alpha_beta_crossover(p1, p2, alpha=0.5, beta=0.75):
    """BlendAlphaBetaCrossover (BABC): 固定alpha=0.5, beta=0.75"""
    lo = np.minimum(p1, p2) - alpha * np.abs(p1 - p2)
    hi = np.maximum(p1, p2) + beta  * np.abs(p1 - p2)
    child = np.random.uniform(lo, hi)
    return np.clip(child, -1.0, 1.0)


def random_mutation(individual, sigma=0.1):
    """随机变异(RM): 对随机选取的一个元素施加正态分布扰动"""
    mutant = individual.copy()
    idx = np.random.randint(len(mutant))
    mutant[idx] += np.random.normal(0, sigma)
    mutant[idx]  = np.clip(mutant[idx], -1.0, 1.0)
    return mutant


def local_optimization(individual, fitness_fn, n_steps=5, sigma=0.05):
    """局部优化(LO): 小范围爬山搜索"""
    best = individual.copy()
    best_fit = fitness_fn(best)
    for _ in range(n_steps):
        candidate = best + np.random.normal(0, sigma, len(best))
        candidate = np.clip(candidate, -1.0, 1.0)
        f = fitness_fn(candidate)
        if f < best_fit:
            best, best_fit = candidate, f
    return best


class FCMEvolOptimizer:
    """
    FCMEVOL优化器（复现原论文算法）

    参数（原论文默认值）:
      lam      : 种群大小λ，原论文=60
      L        : 总迭代次数，原论文=100
      m        : 种群分割参数，原论文=20
      pLO      : 局部优化概率，原论文=0.1
      pRM      : 随机变异概率，原论文=0.2
      pBAC     : BAC交叉概率，原论文=0.6
      pBACB    : BABC交叉概率，原论文=0.4
    """

    def __init__(self, lam=60, L=100, m=20,
                 pLO=0.1, pRM=0.2, pBAC=0.6, pBACB=0.4,
                 seed=42, verbose=True):
        self.lam   = lam
        self.L     = L
        self.m     = m
        self.pLO   = pLO
        self.pRM   = pRM
        self.pBAC  = pBAC
        self.pBACB = pBACB
        self.verbose = verbose
        np.random.seed(seed)
        self.history = []

    def optimize(self, dim, fitness_fn, bounds=(-1.0, 1.0)):
        lo, hi = bounds

        # Step 1: 初始化种群
        pop = [np.random.uniform(lo, hi, dim) for _ in range(self.lam)]
        fits = [fitness_fn(p) for p in pop]

        # 按适应度排序（升序，越小越好）
        order = np.argsort(fits)
        pop   = [pop[i] for i in order]
        fits  = [fits[i] for i in order]

        best_w   = pop[0].copy()
        best_fit = fits[0]
        self.history = [best_fit]

        if self.verbose:
            print(f"  [FCMEVOL] 初始化完成  dim={dim}  λ={self.lam}  "
                  f"L={self.L}  m={self.m}")
            print(f"  [FCMEVOL] 初始最优适应度: {best_fit:.6f}")

        t_start = time.time()

        for gen in range(self.L):
            # Step 2: 交叉（从整个种群选父代）
            op = np.random.choice(["BAC", "BABC"],
                                   p=[self.pBAC / (self.pBAC + self.pBACB),
                                      self.pBACB / (self.pBAC + self.pBACB)])
            i1, i2 = np.random.choice(self.lam, 2, replace=False)
            if op == "BAC":
                c1 = blend_alpha_crossover(pop[i1], pop[i2])
                c2 = blend_alpha_crossover(pop[i1], pop[i2])
            else:
                c1 = blend_alpha_beta_crossover(pop[i1], pop[i2])
                c2 = blend_alpha_beta_crossover(pop[i1], pop[i2])

            for child in [c1, c2]:
                f_child = fitness_fn(child)
                # 插入并移除最差个体
                pop.append(child)
                fits.append(f_child)
                order = np.argsort(fits)
                pop   = [pop[k] for k in order[:self.lam]]
                fits  = [fits[k] for k in order[:self.lam]]

            # Step 3: 变异（从前m个BREADTH区选）
            if np.random.rand() < self.pRM:
                idx    = np.random.randint(0, min(self.m, self.lam))
                mutant = random_mutation(pop[idx])
                f_mut  = fitness_fn(mutant)
                pop.append(mutant); fits.append(f_mut)
                order = np.argsort(fits)
                pop   = [pop[k] for k in order[:self.lam]]
                fits  = [fits[k] for k in order[:self.lam]]

            # Step 4: 局部优化（从后(λ-m)个DEPTH区选）
            if np.random.rand() < self.pLO:
                idx = np.random.randint(self.m, self.lam)
                opt = local_optimization(pop[idx], fitness_fn)
                f_opt = fitness_fn(opt)
                pop.append(opt); fits.append(f_opt)
                order = np.argsort(fits)
                pop   = [pop[k] for k in order[:self.lam]]
                fits  = [fits[k] for k in order[:self.lam]]

            if fits[0] < best_fit:
                best_fit = fits[0]
                best_w   = pop[0].copy()

            self.history.append(best_fit)

            if self.verbose and (gen + 1) % 100 == 0:
                elapsed = time.time() - t_start
                print(f"  [FCMEVOL] gen={gen+1:4d}/{self.L}  "
                      f"best_fit={best_fit:.6f}  "
                      f"elapsed={elapsed:.1f}s")

        if self.verbose:
            print(f"  [FCMEVOL] 优化完成  最终适应度={best_fit:.6f}")

        return best_w, best_fit, self.history