"""
run_batch.py
============
批量运行36次仿真（12场景 × 3次重复）并合并数据

对标原论文：12个基础场景 × 多次重复 = 充足的训练样本
每次重复使用不同随机种子，引入车辆行为的随机性

输出：
  data/raw/occupancy_all.csv        合并后全量数据（36×60=2160行）
  data/raw/occupancy_obs.csv        可观测路段
  data/raw/occupancy_unobs.csv      不可观测路段
  data/normalized/                  归一化版本
  data/metadata.json                更新元数据

运行方式：
  python simulation/run_batch.py
"""

import os, sys, json, time
import numpy as np
import pandas as pd

# ── SUMO路径 ──────────────────────────────────────────────────
def find_sumo_tools():
    for path in [
        os.environ.get("SUMO_HOME",""),
        "/usr/local/share/sumo",
        "/opt/homebrew/share/sumo",
        "/opt/homebrew/opt/sumo/share/sumo",
    ]:
        if path and os.path.isdir(path):
            tools = os.path.join(path,"tools")
            if os.path.isdir(tools) and tools not in sys.path:
                sys.path.append(tools)
            return path
    raise EnvironmentError("未找到SUMO")

find_sumo_tools()
import traci

# ── 路段定义 ──────────────────────────────────────────────────
ALL_EDGES = [
    "-11","-114","-13","-15","-17","-172","-178",
    "-19","-202","-25","-3","-33","-37","-49",
    "-52","-7","-9","-E0",
    "11","110","114","126","13","15","17",
    "172","19","202","25","3","33","37",
    "49","52","7","84","9","E0"
]
OBSERVED_EDGES = [
    "-7","7","-9","9","-3","3","-11","11",
    "-19","19","-33","33","-49","49","172","-172","-E0","E0",
]
UNOBSERVED_EDGES = [e for e in ALL_EDGES if e not in OBSERVED_EDGES]

STEP_LENGTH   = 1.0
COLLECT_EVERY = 60
SIM_DURATION  = 3600
SEEDS         = [42, 123, 456]   # 3次重复的随机种子

SCENARIOS = [
    "1","2","3","4","5","6",
    "7","8","9","10","11","12"
]

def scenario_label(t):
    if t <= 900:    return "low"
    elif t <= 2700: return "peak"
    else:           return "decay"

def run_one(sumo_cfg, rou_file, seed):
    """运行一次仿真，返回60个时间步的occupancy数据"""
    cmd = [
        "sumo", "-c", sumo_cfg,
        "--route-files", rou_file,
        "--no-step-log", "true",
        "--step-length", str(STEP_LENGTH),
        "--seed", str(seed),
    ]
    traci.start(cmd)
    buf = {e: [] for e in ALL_EDGES}
    records = []
    step = win = 0
    try:
        while step < SIM_DURATION:
            traci.simulationStep()
            step += 1; win += 1
            for e in ALL_EDGES:
                try:    occ = traci.edge.getLastStepOccupancy(e)
                except: occ = 0.0
                buf[e].append(occ)
            if win >= COLLECT_EVERY:
                rec = {"time_s": step, "scenario": scenario_label(step)}
                for e in ALL_EDGES:
                    rec[e] = round(float(np.mean(buf[e])) if buf[e] else 0.0, 6)
                records.append(rec)
                buf = {e: [] for e in ALL_EDGES}
                win = 0
    finally:
        traci.close()
    return records

def records_to_df(records, run_id):
    df = pd.DataFrame(
        [[r[e] for e in ALL_EDGES] for r in records],
        columns=ALL_EDGES
    )
    df.insert(0, "scenario", [r["scenario"] for r in records])
    df.insert(0, "time_s",   [r["time_s"]   for r in records])
    df.insert(0, "run_id",   run_id)
    return df

def normalize(df):
    num = [c for c in df.columns if c not in ("run_id","scenario","time_s")]
    mn, mx = df[num].min(), df[num].max()
    rng = (mx - mn).replace(0, 1e-8)
    dn = (df[num] - mn) / rng
    for col in ("run_id","scenario","time_s"):
        dn.insert(list(df.columns).index(col), col, df[col])
    params = {c: {"min":float(mn[c]),"max":float(mx[c])} for c in num}
    return dn, params

if __name__ == "__main__":
    BASE = os.path.dirname(os.path.abspath(__file__))
    ROOT = os.path.join(BASE, "..")
    # sumocfg模板（不含route-files，由run_one动态传入）
    SUMO_CFG = os.path.join(ROOT, "simulation.sumocfg")
    SCN_DIR  = os.path.join(ROOT, "scenarios")
    RAW_DIR  = os.path.join(ROOT, "data", "raw")
    NORM_DIR = os.path.join(ROOT, "data", "normalized")

    total_runs = len(SCENARIOS) * len(SEEDS)
    all_dfs = []
    run_num = 0
    t0 = time.time()

    print("=" * 65)
    print(f"  批量仿真  {len(SCENARIOS)}场景 × {len(SEEDS)}次重复 = {total_runs}次")
    print("=" * 65)

    for sid in SCENARIOS:
        rou_file = os.path.join(SCN_DIR, f"scenario_{sid}.rou.xml")
        if not os.path.exists(rou_file):
            print(f"  [跳过] 场景文件不存在: {rou_file}")
            continue
        for seed in SEEDS:
            run_num += 1
            run_id = f"{sid}_seed{seed}"
            print(f"\n  [{run_num:2d}/{total_runs}] 场景={sid}  seed={seed}  "
                  f"已用时={time.time()-t0:.0f}s")
            try:
                records = run_one(SUMO_CFG, rou_file, seed)
                df = records_to_df(records, run_id)
                all_dfs.append(df)
                # 打印该次仿真的简要统计
                peak_rows = df[df["scenario"]=="peak"]
                num_cols = [c for c in df.columns if c in ALL_EDGES]
                print(f"         高峰期mean_occ={peak_rows[num_cols].values.mean():.4f}  "
                      f"max_occ={peak_rows[num_cols].values.max():.4f}")
            except Exception as ex:
                print(f"  [错误] {run_id}: {ex}")
                continue

    # 合并所有数据
    df_all = pd.concat(all_dfs, ignore_index=True)
    print(f"\n合并完成，总行数={len(df_all)}  "
          f"（{len(all_dfs)}次仿真 × 60步）")

    # 保存原始数据
    os.makedirs(RAW_DIR,  exist_ok=True)
    os.makedirs(NORM_DIR, exist_ok=True)

    num_cols = [c for c in df_all.columns if c in ALL_EDGES]
    obs_cols   = [c for c in OBSERVED_EDGES   if c in df_all.columns]
    unobs_cols = [c for c in UNOBSERVED_EDGES if c in df_all.columns]

    df_all.to_csv(os.path.join(RAW_DIR, "occupancy_all.csv"), index=False)
    df_all[["run_id","scenario","time_s"]+obs_cols].to_csv(
        os.path.join(RAW_DIR, "occupancy_obs.csv"), index=False)
    df_all[["run_id","scenario","time_s"]+unobs_cols].to_csv(
        os.path.join(RAW_DIR, "occupancy_unobs.csv"), index=False)

    # 归一化（基于全量数据统计）
    df_norm, params = normalize(df_all)
    df_norm.to_csv(os.path.join(NORM_DIR, "occupancy_all.csv"), index=False)
    df_norm[["run_id","scenario","time_s"]+obs_cols].to_csv(
        os.path.join(NORM_DIR, "occupancy_obs.csv"), index=False)
    df_norm[["run_id","scenario","time_s"]+unobs_cols].to_csv(
        os.path.join(NORM_DIR, "occupancy_unobs.csv"), index=False)

    # 更新元数据
    meta = {
        "all_edges":        ALL_EDGES,
        "observed_edges":   OBSERVED_EDGES,
        "unobserved_edges": UNOBSERVED_EDGES,
        "scenarios":        SCENARIOS,
        "seeds":            SEEDS,
        "n_runs":           len(all_dfs),
        "n_samples_per_run":60,
        "n_samples_total":  len(df_all),
        "collect_every_s":  COLLECT_EVERY,
        "sim_duration_s":   SIM_DURATION,
        "norm_params":      params,
    }
    with open(os.path.join(ROOT,"data","metadata.json"),"w",encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    # 摘要统计
    print("\n── 各场景occupancy统计（归一化后，所有run合并）──")
    for sc in ["low","peak","decay"]:
        sub = df_norm[df_norm["scenario"]==sc][num_cols]
        if len(sub):
            print(f"  {sc:5s}: mean={sub.values.mean():.4f}  "
                  f"max={sub.values.max():.4f}  rows={len(sub)}")

    elapsed = time.time() - t0
    print(f"\n{'='*65}")
    print(f"  批量采集完毕！  总用时={elapsed:.0f}s ({elapsed/60:.1f}min)")
    print(f"  总样本数: {len(df_all)}")
    print(f"  下一步: python fcm/train.py")
    print(f"{'='*65}")