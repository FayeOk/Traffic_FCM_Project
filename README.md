# 路网态势推演虚拟传感器平台（Traffic FCM Project）

基于 **模糊认知图（Fuzzy Cognitive Map, FCM）** 的路网交通状态推演系统：只在少数路段布设真实传感器，其余"不可观测路段"的道路占有率（occupancy）由 FCM 推演得到，相当于给路网增加"虚拟传感器"。

项目包含完整链路：**SUMO 仿真造数据 → FCM 权重学习（DE / PSO / FCMEVOL 三种算法对比）→ Flask Web 平台在线推演与可视化**。方法对标 Chmiel & Szwed (2015)。

> 最后更新：2026-11-30　｜　状态：核心功能已完成，仍在迭代（见文末"待开发"）
> 软件系统本地演示视频：https://www.bilibili.com/video/BV1Yg1yzVEuv?vd_source=bc00413c5b5ce81a81fd69bbec97ea9f
---

## 1. 核心思路

| 概念 | 对应关系 |
|---|---|
| FCM 概念节点 | 一条有向路段（共 38 条） |
| 节点激活值 | 路段道路占有率，归一化到 [0, 1] |
| 权重矩阵 E | `E[i][j]` 表示路段 j 对路段 i 的因果影响，取值 [-1, 1] |
| 稀疏约束 | 只有路网中相邻（连通）的路段之间才允许非零权重，共 **184** 个非零位置 |
| 激活函数 | sigmoid，β = 5 |
| 可观测路段 | 18 条（主干道，约 47%），作为输入 |
| 不可观测路段 | 20 条，由 FCM 推演，作为预测 / 验证目标 |

权重学习的适应度函数为 MSE：FCM 推演值与 SUMO 真值在不可观测路段上的均方误差。

---

## 2. 项目结构

```
Traffic_FCM_Project/
├── app/                    # Flask Web 平台
│   ├── app.py              # 主入口：页面路由 + REST API
│   ├── fcm_engine.py       # FCM 推理引擎（加载权重、推理、切换算法、因果对）
│   ├── database.py         # SQLite 数据层
│   ├── fcm_traffic.db      # SQLite 数据库文件（运行时自动创建）
│   ├── templates/          # 前端页面（见第 4 节）
│   └── lib/                # 前端依赖（vis-network、tom-select）
│
├── fcm/                    # FCM 模型与训练
│   ├── fcm_model.py        # FCM 结构、状态更新、因果图构建
│   ├── fcm_de.py           # 差分进化 DE
│   ├── fcm_pso.py          # 粒子群 PSO
│   ├── fcm_evol.py         # FCMEVOL（复现 Chmiel & Szwed 2015）
│   ├── train.py            # 三种算法公平对比训练入口
│   ├── train_de.py         # DE 针对性优化实验（大种群、低扰动）
│   ├── run_de_ablation.py  # DE 极端参数消融实验
│   ├── gen_heatmap.py      # 因果权重热力图
│   └── plot_*.py           # 论文绘图脚本（预测曲线、6 条路段对比等）
│
├── simulation/             # SUMO 仿真与数据采集
│   ├── collect_data.py     # 基于 TraCI 采集各路段 occupancy
│   ├── run_batch.py        # 批量运行 36 次仿真并合并数据
│   ├── detectors.add.xml / traffic_lights.add.xml   # 检测器、信号灯配置
│   └── detectors_output.xml
│
├── scenarios/              # 12 个交通需求场景（scenario_1~12.rou.xml）
├── data/                   # 数据集
│   ├── raw/                # 原始 occupancy：all / obs / unobs
│   ├── normalized/         # 归一化版本
│   └── metadata.json       # 路段分组、归一化参数等
├── results/                # 训练产物
│   ├── weights_{de,pso,evol,de_opt}.npy   # 学到的权重矩阵
│   ├── history_*.npy       # 收敛曲线数据
│   ├── metrics.json        # 三种算法 MAE / RMSE
│   ├── pred_data/          # 各算法预测值、SUMO 真值、逐路段 MAE
│   ├── causal_validation_data.csv         # 因果推理验证数据
│   └── figures/            # 结果图
├── paper_final_*_plots/    # 论文最终版图表（v3 / v4 / long）
│
├── network.net.xml / network_tls.net.xml   # 仿真使用的 SUMO 路网（含信号灯）
├── simulation.sumocfg      # SUMO 配置（1 步 = 1 s，仿真 3600 s）
├── 333.*.xml、333_*.net.xml、beijing_mini.net.xml、444.txt、555.txt
│                           # 更大范围北京路网的中间文件（见"待整理"）
├── test.py / test2.py      # 论文出图用的临时脚本（延迟直方图、因果验证曲线）
└── figure_3_*.pdf          # 论文图 3.6 / 3.9
```

---

## 3. 数据集

- 来源：SUMO 仿真，**12 个场景 × 3 个随机种子 = 36 次仿真**，每次 3600 s，每 60 s 采样一次 → **2160 条样本 × 38 条路段**
- 每次仿真按时间分三个阶段：`low`（0–900 s）、`peak`（900–2700 s）、`decay`（2700–3600 s）
- 数据列：`run_id, time_s, scenario, <38 条路段的 occupancy>`
- 训练 / 测试划分：80% / 20%（按仿真批次划分）
- 路段 ID 说明：`E0`、`-E0` 等为一对双向路段，负号表示反方向

---

## 4. Web 平台

### 页面

| 路径 | 功能 |
|---|---|
| `/` | 首页 / 总览 |
| `/map` | 路网地图（Leaflet + OpenStreetMap），拥堵状态着色：绿 < 0.3 畅通，橙 0.3–0.6 缓行，红 ≥ 0.6 拥堵 |
| `/inference` | 输入可观测路段占有率，实时推演全路网 |
| `/compare` | 三种算法推演结果对比 |
| `/causal` | 因果关系图（vis-network） |
| `/history` | 历史数据回放 |
| `/alerts` | 拥堵告警列表与确认 |
| `/admin` | 系统状态、算法切换、权重重载 |

### REST API（`/api/v1/...`）

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/infer` | 输入可观测值，返回全路网推演结果 |
| POST | `/infer/compare` | 同时用所有算法推演 |
| POST | `/sensor/data`、`/sensor/batch` | 传感器数据上报（需 Token） |
| GET | `/network/state`、`/network/segments` | 当前路网状态、路段信息 |
| GET | `/history`、`/history/replay` | 历史查询与回放 |
| POST | `/algorithm/switch`；GET `/algorithm/status` | 切换 / 查看当前算法 |
| GET | `/weights/causal_pairs`；POST `/weights/reload` | 因果对排行、重载权重 |
| GET | `/alerts`；POST `/alerts/<id>/acknowledge` | 告警查询 / 确认 |
| GET | `/system/stats`、`/sensor/recent` | 系统统计、最近读数 |
| POST | `/demo/inject` | 演示用：注入扰动 |

### 数据库（SQLite）

`road_segment`（路段与坐标）、`sensor_reading`（传感器读数）、`processed_state`（推演结果）、`alert_log`（告警）、`system_stats`（系统统计）。

---

## 5. 实验结果

不可观测路段上的预测误差（`results/metrics.json`，数值越小越好）：

| 算法 | MAE | RMSE |
|---|---|---|
| PSO | **0.0738** | **0.1083** |
| FCMEVOL | 0.0853 | 0.1186 |
| DE | 0.1542 | 0.2209 |

三种算法统一计算预算（NFE ≈ 10,000 次适应度评估）：DE（NP=50, 200 代）、PSO（50 粒子, 200 代）、FCMEVOL（λ=60, L=4350）。DE 表现较差并出现早停，因此另做了 `train_de.py`（大种群低扰动）和 `run_de_ablation.py`（保守 / 激进 / 对照三组极端参数）来分析原因。

---

## 6. 环境与运行

**依赖**：Python 3、Flask、numpy、pandas、scipy、matplotlib、networkx；仿真部分需安装 [SUMO](https://sumo.dlr.de/)（含 TraCI），并设置环境变量 `SUMO_HOME`。

```bash
# 1) 生成数据（需要 SUMO）
python simulation/run_batch.py

# 2) 训练权重
python fcm/train.py            # 三种算法对比
python fcm/train_de.py         # DE 优化版
python fcm/run_de_ablation.py  # DE 消融

# 3) 启动 Web 平台
cd app
python app.py                  # 访问 http://localhost:5000
```

仓库已带有 `data/` 和 `results/`，不重新仿真 / 训练也可以直接启动 Web 平台。

---

## 7. 已实现

- [x] SUMO 路网、12 个场景、批量仿真与 occupancy 数据采集
- [x] FCM 模型（稀疏邻接约束 + sigmoid）
- [x] DE / PSO / FCMEVOL 三种权重学习算法及公平对比
- [x] DE 早停问题的消融与优化实验
- [x] 因果权重分析与验证实验
- [x] Flask 平台：地图、推演、算法对比、因果图、历史回放、告警、管理
- [x] SQLite 持久化与 REST API（含 Token 鉴权）
- [x] 论文图表脚本

## 8. 待开发 / 待整理

**功能**
- [ ] 接入真实传感器数据（目前数据全部来自 SUMO 仿真）
- [ ] 路网从 38 条路段的小路网扩展到更大范围（`333.*`、`beijing_mini` 等文件为这方面的尝试）
- [ ] 当前 DE 效果不如 PSO，可继续调参或改进算子
- [ ] 告警规则目前较简单，可加入更细的阈值与通知
- [ ] 补充自动化测试

