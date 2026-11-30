"""
collect_data.py
===============
基于TraCI的交通数据采集模块
对标 Chmiel & Szwed (2015) 的数据采集方法

核心设计：
  - FCM节点 = 路段（每条路段对应一个FCM概念节点）
  - 节点激活值 = 该路段的道路占有率 occupancy（归一化到[0,1]）
  - 可观测路段（OBSERVED）：模拟安装了检测器的路段，作为FCM输入
  - 不可观测路段（UNOBSERVED）：FCM需要估计的路段，用于验证

数据输出：
  data/raw/occupancy_all.csv      所有路段原始occupancy时序
  data/raw/occupancy_obs.csv      可观测路段数据（FCM训练输入）
  data/raw/occupancy_unobs.csv    不可观测路段数据（FCM验证目标）
  data/normalized/                归一化后的对应文件
  data/metadata.json              路段分组、归一化参数等元数据
"""

import os, sys, json
import numpy as np
import pandas as pd

# ── SUMO环境 ──────────────────────────────────────────────────
def find_sumo_tools():
    for path in [
        os.environ.get("SUMO_HOME", ""),
        "/usr/local/share/sumo",
        "/opt/homebrew/share/sumo",
        "/opt/homebrew/opt/sumo/share/sumo",
    ]:
        if path and os.path.isdir(path):
            tools = os.path.join(path, "tools")
            if os.path.isdir(tools) and tools not in sys.path:
                sys.path.append(tools)
            return path
    raise EnvironmentError("未找到SUMO，请设置 SUMO_HOME 环境变量")

find_sumo_tools()
import traci

# ── 路段定义 ──────────────────────────────────────────────────
# 路网 network_tls.net.xml 中的所有38条有向路段
ALL_EDGES = [
    "-11", "-114", "-13", "-15", "-17", "-172", "-178",
    "-19", "-202", "-25", "-3",  "-33", "-37",  "-49",
    "-52", "-7",   "-9",  "-E0",
    "11",  "110",  "114", "126", "13",  "15",   "17",
    "172", "19",   "202", "25",  "3",   "33",   "37",
    "49",  "52",   "7",   "84",  "9",   "E0"
]

# 可观测路段（约42%，选取主干道及主要交叉口连接路段）
# 模拟现实中传感器只覆盖主干道的稀疏传感器场景（对标原论文）
OBSERVED_EDGES = [
    "-7",  "7",    # 交叉口1-6
    "-9",  "9",    # 交叉口1-8
    "-3",  "3",    # 交叉口1-2
    "-11", "11",   # 交叉口1-端点10（西侧干道）
    "-19", "19",   # 交叉口8-18
    "-33", "33",   # 交叉口18-32
    "-49", "49",   # 东北干道
    "172", "-172", # 东南干道
    "-E0", "E0",   # 北侧干道
]

UNOBSERVED_EDGES = [e for e in ALL_EDGES if e not in OBSERVED_EDGES]

# ── 参数 ──────────────────────────────────────────────────────
STEP_LENGTH   = 1.0
COLLECT_EVERY = 60
SIM_DURATION  = 3600

def scenario_label(t):
    if t <= 900:   return "low"
    elif t <= 2700: return "peak"
    else:           return "decay"


class Collector:
    def __init__(self, cfg, edges, every=60):
        self.cfg, self.edges, self.every = cfg, edges, every
        self._buf = {e: [] for e in edges}
        self.records = []

    def _collect(self):
        for e in self.edges:
            try:    occ = traci.edge.getLastStepOccupancy(e)
            except: occ = 0.0
            self._buf[e].append(occ)

    def _flush(self, t):
        rec = {"time_s": t, "scenario": scenario_label(t)}
        for e in self.edges:
            rec[e] = round(float(np.mean(self._buf[e])) if self._buf[e] else 0.0, 6)
        self.records.append(rec)
        self._buf = {e: [] for e in self.edges}
        return rec

    def run(self):
        print("=" * 60)
        print(f"  开始采集  路段总数={len(self.edges)}  "
              f"可观测={len(OBSERVED_EDGES)}  不可观测={len(UNOBSERVED_EDGES)}")
        print("=" * 60)

        traci.start(["sumo", "-c", self.cfg,
                     "--no-step-log", "true",
                     "--step-length", str(STEP_LENGTH)])
        step = win = 0
        try:
            while step < SIM_DURATION:
                traci.simulationStep()
                step += 1; win += 1
                self._collect()
                if win >= self.every:
                    rec = self._flush(step)
                    win = 0
                    print(f"  t={step:5d}s [{rec['scenario']:5s}] "
                          f"occ(9)={rec.get('9',0):.3f}  "
                          f"occ(19)={rec.get('19',0):.3f}  "
                          f"occ(49)={rec.get('49',0):.3f}")
        finally:
            traci.close()
        print(f"\n  采集完成，共 {len(self.records)} 个时间步")
        return self.records


def to_df(records, edges):
    df = pd.DataFrame(
        [[r[e] for e in edges] for r in records],
        index   = [r["time_s"] for r in records],
        columns = edges
    )
    df.index.name = "time_s"
    df.insert(0, "scenario", [r["scenario"] for r in records])
    return df


def normalize(df):
    num = [c for c in df.columns if c != "scenario"]
    mn, mx = df[num].min(), df[num].max()
    rng = (mx - mn).replace(0, 1e-8)
    dn  = (df[num] - mn) / rng
    dn.insert(0, "scenario", df["scenario"])
    params = {c: {"min": float(mn[c]), "max": float(mx[c])} for c in num}
    return dn, params


def save(df, obs, unobs, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(os.path.join(out_dir, "occupancy_all.csv"))
    df[["scenario"]+[e for e in obs   if e in df.columns]].to_csv(
        os.path.join(out_dir, "occupancy_obs.csv"))
    df[["scenario"]+[e for e in unobs if e in df.columns]].to_csv(
        os.path.join(out_dir, "occupancy_unobs.csv"))
    print(f"  保存至 {out_dir}  shape={df.shape}")


if __name__ == "__main__":
    BASE = os.path.dirname(os.path.abspath(__file__))
    CFG  = os.path.join(BASE, "..", "simulation.sumocfg")

    records = Collector(CFG, ALL_EDGES, COLLECT_EVERY).run()
    df_raw  = to_df(records, ALL_EDGES)
    df_norm, params = normalize(df_raw)

    save(df_raw,  OBSERVED_EDGES, UNOBSERVED_EDGES, os.path.join(BASE, "..", "data", "raw"))
    save(df_norm, OBSERVED_EDGES, UNOBSERVED_EDGES, os.path.join(BASE, "..", "data", "normalized"))

    meta = {
        "all_edges": ALL_EDGES,
        "observed_edges": OBSERVED_EDGES,
        "unobserved_edges": UNOBSERVED_EDGES,
        "n_samples": len(records),
        "collect_every_s": COLLECT_EVERY,
        "sim_duration_s": SIM_DURATION,
        "scenarios": {
            "low":   {"start": 0,    "end": 900,  "samples": 15},
            "peak":  {"start": 900,  "end": 2700, "samples": 30},
            "decay": {"start": 2700, "end": 3600, "samples": 15},
        },
        "norm_params": params,
    }
    meta_path = os.path.join(BASE, "..", "data", "metadata.json")
    os.makedirs(os.path.dirname(meta_path), exist_ok=True)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    # 摘要
    print("\n── 各场景occupancy统计（归一化后）──")
    num_cols = [c for c in df_norm.columns if c != "scenario"]
    for sc in ["low", "peak", "decay"]:
        sub = df_norm[df_norm["scenario"] == sc][num_cols]
        if len(sub):
            print(f"  {sc:5s}: mean={sub.values.mean():.4f}  "
                  f"max={sub.values.max():.4f}  samples={len(sub)}")

    print("\n" + "=" * 60)
    print("  完成！下一步: python fcm/train.py")
    print("=" * 60)