"""
app.py - 路网态势推演虚拟传感器平台
Flask主应用入口

运行方式:
    cd app && python app.py
    然后访问 http://localhost:5000
"""
import os, json, time
from datetime import datetime, timedelta
from functools import wraps
from typing import Dict

import numpy as np
from flask import (Flask, render_template, request, jsonify,
                   redirect, url_for, abort)

from fcm_engine import FCMEngine, SEGMENT_COORDS
from database import (init_db, seed_road_segments, insert_sensor_reading,
                      insert_processed_state, get_history, get_segment_history,
                      get_latest_state, get_alerts, acknowledge_alert,
                      insert_alert, get_system_stats, get_recent_readings)

# ── 路径配置 ─────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))
META_PATH  = os.path.join(PROJECT_DIR, "data", "metadata.json")

app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("FCM_SECRET_KEY", "dev-only-change-me")
app.config["API_TOKEN"] = os.environ.get("FCM_API_TOKEN", "dev-only-token")

# ── 初始化引擎和数据库 ─────────────────────────────────────
engine: FCMEngine = None
_inference_count = 0
_inference_latencies = []

def init_app():
    global engine
    init_db()
    if os.path.exists(META_PATH):
        engine = FCMEngine(PROJECT_DIR, META_PATH)
        seed_road_segments(engine.all_edges, engine.obs_edges, SEGMENT_COORDS)
    else:
        # 演示模式：使用默认配置
        engine = None

init_app()

# ── 工具函数 ──────────────────────────────────────────────────

def require_token(f):
    """传感器API的Token鉴权装饰器"""
    @wraps(f)
    def decorated(*args, **kwargs):
        token = request.headers.get("X-API-Token") or request.args.get("token")
        if token != app.config["API_TOKEN"]:
            return jsonify({"error": "Unauthorized", "code": 401}), 401
        return f(*args, **kwargs)
    return decorated


def occ_to_color(occ: float) -> str:
    """占有率映射到颜色（绿/橙/红）"""
    if occ < 0.0:
        return "#AAAAAA"
    elif occ < 0.3:
        return "#27AE60"   # 绿：畅通
    elif occ < 0.6:
        return "#F39C12"   # 橙：缓行
    else:
        return "#C0392B"   # 红：拥堵


def occ_to_status(occ: float) -> str:
    if occ < 0.3:  return "畅通"
    elif occ < 0.6: return "缓行"
    else:           return "拥堵"


def get_full_state(obs_values: Dict[str, float],
                   algo: str = None) -> Dict:
    """执行FCM推理并返回全路网状态字典"""
    global _inference_count, _inference_latencies
    if engine is None:
        return {}
    t0 = time.time()
    result = engine.infer(obs_values, algo)
    latency = (time.time() - t0) * 1000
    _inference_count += 1
    _inference_latencies.append(latency)
    if len(_inference_latencies) > 1000:
        _inference_latencies.pop(0)
    return result


# ═══════════════════════════════════════════════════════════
# 页面路由
# ═══════════════════════════════════════════════════════════

@app.route("/")
def index():
    stats = get_system_stats()
    avg_lat = (sum(_inference_latencies) / len(_inference_latencies)
               if _inference_latencies else 0)
    stats["total_inferences"] = _inference_count
    stats["avg_latency_ms"] = round(avg_lat, 1)
    eng_status = engine.status if engine else {}
    return render_template("index.html",
                           stats=stats,
                           engine_status=eng_status)


@app.route("/map")
def map_view():
    """路网地图可视化页面"""
    obs_edges   = engine.obs_edges   if engine else []
    unobs_edges = engine.unobs_edges if engine else []
    all_edges   = engine.all_edges   if engine else []
    algorithms  = engine.available_algorithms if engine else []
    return render_template("map.html",
                           all_edges=all_edges,
                           obs_edges=obs_edges,
                           unobs_edges=unobs_edges,
                           algorithms=algorithms,
                           segment_coords=json.dumps(SEGMENT_COORDS))


@app.route("/inference")
def inference_view():
    """因果推理与仿真页面"""
    obs_edges  = engine.obs_edges  if engine else []
    algorithms = engine.available_algorithms if engine else []
    return render_template("inference.html",
                           obs_edges=obs_edges,
                           algorithms=algorithms,
                           current_algo=engine.current_algo if engine else "pso")


@app.route("/history")
def history_view():
    """历史数据回放页面"""
    all_edges = engine.all_edges if engine else []
    return render_template("history.html", all_edges=all_edges)


@app.route("/alerts")
def alerts_view():
    """拥堵预警管理页面"""
    alerts = get_alerts(limit=100)
    return render_template("alerts.html", alerts=alerts)


@app.route("/admin")
def admin_view():
    """系统管理页面"""
    eng_status = engine.status if engine else {}
    return render_template("admin.html", engine_status=eng_status)


@app.route("/causal")
def causal_view():
    """因果权重图谱页面"""
    algorithms  = engine.available_algorithms if engine else []
    current_algo = engine.current_algo if engine else "pso"
    obs_edges   = engine.obs_edges   if engine else []
    unobs_edges = engine.unobs_edges if engine else []
    return render_template("causal.html",
                           algorithms=algorithms,
                           current_algo=current_algo,
                           obs_edges=obs_edges,
                           obs_count=len(obs_edges),
                           unobs_count=len(unobs_edges))


@app.route("/compare")
def compare_view():
    """多算法推理结果对比页面"""
    obs_edges  = engine.obs_edges  if engine else []
    algorithms = engine.available_algorithms if engine else []
    return render_template("compare.html",
                           obs_edges=obs_edges,
                           algorithms=algorithms)


# ═══════════════════════════════════════════════════════════
# REST API — 推理相关
# ═══════════════════════════════════════════════════════════

@app.route("/api/v1/infer", methods=["POST"])
def api_infer():
    """FCM实时推理接口"""
    data = request.get_json(silent=True) or {}
    obs_values = data.get("obs_values", {})
    algo = data.get("algorithm", None)

    if not obs_values:
        return jsonify({"error": "obs_values is required"}), 400
    if engine is None:
        return jsonify({"error": "Engine not initialized"}), 503

    t0 = time.time()
    result = get_full_state(obs_values, algo)
    latency = round((time.time() - t0) * 1000, 1)

    # 丰富响应：加上颜色和状态
    enriched = {}
    for seg, occ in result.items():
        enriched[seg] = {
            "occupancy": occ,
            "color": occ_to_color(occ),
            "status": occ_to_status(occ),
            "is_observable": seg in (engine.obs_edges if engine else [])
        }

    # 异步存储（简化：直接存储）
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    insert_processed_state(now, now, obs_values,
                            {k: v["occupancy"] for k, v in enriched.items()
                             if not v["is_observable"]},
                            algo or (engine.current_algo if engine else ""))

    # 预警检测
    threshold_warn = float(data.get("threshold_warn", 0.6))
    threshold_crit = float(data.get("threshold_crit", 0.8))
    triggered = []
    for seg, info in enriched.items():
        occ = info["occupancy"]
        if occ >= threshold_crit:
            insert_alert(seg, occ, "CRITICAL", threshold_crit,
                         1 if info["is_observable"] else 0)
            triggered.append({"segment": seg, "level": "CRITICAL", "occ": occ})
        elif occ >= threshold_warn:
            insert_alert(seg, occ, "WARNING", threshold_warn,
                         1 if info["is_observable"] else 0)
            triggered.append({"segment": seg, "level": "WARNING", "occ": occ})

    return jsonify({
        "segments": enriched,
        "algorithm": algo or (engine.current_algo if engine else ""),
        "latency_ms": latency,
        "alerts_triggered": triggered
    })


@app.route("/api/v1/infer/compare", methods=["POST"])
def api_infer_compare():
    """多算法并行推理对比"""
    data = request.get_json(silent=True) or {}
    obs_values = data.get("obs_values", {})
    if not obs_values or engine is None:
        return jsonify({"error": "Invalid request"}), 400

    results = engine.infer_all_algorithms(obs_values)
    enriched = {}
    for algo, seg_map in results.items():
        enriched[algo] = {
            seg: {"occupancy": occ, "color": occ_to_color(occ),
                  "status": occ_to_status(occ)}
            for seg, occ in seg_map.items()
        }
    return jsonify({"results": enriched})


# ═══════════════════════════════════════════════════════════
# REST API — 传感器数据接入
# ═══════════════════════════════════════════════════════════

@app.route("/api/v1/sensor/data", methods=["POST"])
@require_token
def api_sensor_data():
    """传感器数据接入接口"""
    data = request.get_json(silent=True) or {}
    segment_id = data.get("segment_id")
    occupancy  = data.get("occupancy")
    timestamp  = data.get("timestamp",
                          datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    source     = data.get("source", "api")
    token_id   = request.headers.get("X-API-Token", "")

    # 校验
    if not segment_id:
        return jsonify({"error": "segment_id required"}), 400
    if occupancy is None or not (0 <= float(occupancy) <= 1):
        return jsonify({"error": "occupancy must be in [0,1]"}), 400
    if engine and segment_id not in engine.all_edges:
        return jsonify({"error": f"Unknown segment: {segment_id}"}), 400

    record_id = insert_sensor_reading(
        segment_id, float(occupancy), timestamp, source, token_id
    )
    return jsonify({"status": "accepted", "record_id": record_id}), 200


@app.route("/api/v1/sensor/batch", methods=["POST"])
@require_token
def api_sensor_batch():
    """批量传感器数据接入"""
    data = request.get_json(silent=True) or {}
    readings = data.get("readings", [])
    if not readings:
        return jsonify({"error": "readings list required"}), 400

    saved = 0
    errors = []
    for r in readings:
        try:
            seg = r.get("segment_id")
            occ = float(r.get("occupancy", -1))
            ts  = r.get("timestamp", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
            if not seg or not (0 <= occ <= 1):
                errors.append({"data": r, "error": "Invalid"})
                continue
            insert_sensor_reading(seg, occ, ts, "batch_api")
            saved += 1
        except Exception as e:
            errors.append({"data": r, "error": str(e)})

    # 触发一次预处理
    if saved > 0 and engine:
        _try_process_window(readings)

    return jsonify({"saved": saved, "errors": len(errors), "detail": errors[:5]})


def _try_process_window(readings):
    """尝试从批量数据中构建处理后的状态快照"""
    obs_values = {}
    for r in readings:
        seg = r.get("segment_id")
        occ = r.get("occupancy")
        if seg and occ is not None and engine and seg in engine.obs_edges:
            obs_values[seg] = float(occ)
    if len(obs_values) >= 5:  # 至少有5条可观测路段数据才触发推理
        result = get_full_state(obs_values)
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        insert_processed_state(now, now, obs_values,
                                {k: v for k, v in result.items()
                                 if engine and k in engine.unobs_edges},
                                engine.current_algo if engine else "")


# ═══════════════════════════════════════════════════════════
# REST API — 路网状态与历史
# ═══════════════════════════════════════════════════════════

@app.route("/api/v1/network/state", methods=["GET"])
def api_network_state():
    """获取当前路网状态（最新快照）"""
    latest = get_latest_state()
    if not latest:
        # 返回空状态
        return jsonify({"segments": {}, "timestamp": None})

    all_occ = {}
    if latest.get("state_vector"):
        all_occ.update(latest["state_vector"])
    if latest.get("inferred_vector"):
        all_occ.update(latest["inferred_vector"])

    segments = {}
    for seg, occ in all_occ.items():
        segments[seg] = {
            "occupancy": occ,
            "color": occ_to_color(occ),
            "status": occ_to_status(occ),
            "is_observable": engine and seg in engine.obs_edges,
            "coords": SEGMENT_COORDS.get(seg, [[0, 0], [0, 0]])
        }

    return jsonify({
        "segments": segments,
        "timestamp": latest.get("window_end"),
        "algorithm": latest.get("algorithm_used")
    })


@app.route("/api/v1/network/segments", methods=["GET"])
def api_segments():
    """获取路段基本信息列表"""
    if engine is None:
        return jsonify({"segments": []})
    segs = []
    for edge in engine.all_edges:
        segs.append({
            "id": edge,
            "is_observable": edge in engine.obs_edges,
            "coords": SEGMENT_COORDS.get(edge, [[0, 0], [0, 0]])
        })
    return jsonify({"segments": segs})


@app.route("/api/v1/history", methods=["GET"])
def api_history():
    """历史数据查询"""
    start = request.args.get("start", "2026-01-01 00:00:00")
    end   = request.args.get("end",
                              datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    seg   = request.args.get("segment_id")

    if seg:
        records = get_segment_history(seg, start, end)
        return jsonify({"segment_id": seg, "records": records})
    else:
        records = get_history(start, end, limit=200)
        return jsonify({"records": records})


@app.route("/api/v1/history/replay", methods=["GET"])
def api_history_replay():
    """获取历史回放数据（时序快照列表）"""
    start = request.args.get("start", "2026-01-01 00:00:00")
    end   = request.args.get("end",
                              datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    records = get_history(start, end, limit=500)

    frames = []
    for r in records:
        all_occ = {}
        if r.get("state_vector"):
            all_occ.update(r["state_vector"])
        if r.get("inferred_vector"):
            all_occ.update(r["inferred_vector"])
        enriched = {
            seg: {"occupancy": occ, "color": occ_to_color(occ)}
            for seg, occ in all_occ.items()
        }
        frames.append({
            "timestamp": r["window_start"],
            "segments": enriched,
            "algorithm": r.get("algorithm_used")
        })
    return jsonify({"frames": frames, "total": len(frames)})


# ═══════════════════════════════════════════════════════════
# REST API — 算法管理
# ═══════════════════════════════════════════════════════════

@app.route("/api/v1/algorithm/switch", methods=["POST"])
def api_switch():
    data = request.get_json(silent=True) or {}
    algo = data.get("algorithm", "pso")
    if engine is None:
        return jsonify({"error": "Engine not initialized"}), 503
    ok = engine.switch_algorithm(algo)
    if not ok:
        return jsonify({"error": f"Algorithm '{algo}' not available",
                        "available": engine.available_algorithms}), 400
    return jsonify({"status": "ok", "current_algorithm": engine.current_algo})


@app.route("/api/v1/algorithm/status", methods=["GET"])
def api_algo_status():
    if engine is None:
        return jsonify({"error": "Engine not initialized"}), 503
    return jsonify(engine.status)


@app.route("/api/v1/weights/causal_pairs", methods=["GET"])
def api_causal_pairs():
    """获取当前算法的因果对列表"""
    threshold = float(request.args.get("threshold", 0.1))
    algo = request.args.get("algorithm", None)
    if engine is None:
        return jsonify({"pairs": []})
    pairs = engine.get_causal_pairs(algo, threshold)
    return jsonify({"pairs": pairs, "threshold": threshold,
                    "algorithm": algo or engine.current_algo})


@app.route("/api/v1/weights/reload", methods=["POST"])
def api_reload_weights():
    data = request.get_json(silent=True) or {}
    algo = data.get("algorithm")
    fpath = data.get("file_path")
    if not algo or not fpath:
        return jsonify({"error": "algorithm and file_path required"}), 400
    if engine is None:
        return jsonify({"error": "Engine not initialized"}), 503
    ok = engine.reload_weights(algo, fpath)
    if not ok:
        return jsonify({"error": "Failed to load weights file"}), 400
    return jsonify({"status": "ok", "loaded_at": datetime.now().isoformat()})


# ═══════════════════════════════════════════════════════════
# REST API — 告警管理
# ═══════════════════════════════════════════════════════════

@app.route("/api/v1/alerts", methods=["GET"])
def api_alerts():
    level = request.args.get("level")
    limit = int(request.args.get("limit", 50))
    unack = request.args.get("unack_only", "false").lower() == "true"
    alerts = get_alerts(level, limit, unack)
    return jsonify({"alerts": alerts, "total": len(alerts)})


@app.route("/api/v1/alerts/<int:alert_id>/acknowledge", methods=["POST"])
def api_ack_alert(alert_id: int):
    acknowledge_alert(alert_id)
    return jsonify({"status": "ok", "alert_id": alert_id})


# ═══════════════════════════════════════════════════════════
# REST API — 系统统计
# ═══════════════════════════════════════════════════════════

@app.route("/api/v1/system/stats", methods=["GET"])
def api_stats():
    stats = get_system_stats()
    avg_lat = (sum(_inference_latencies) / len(_inference_latencies)
               if _inference_latencies else 0)
    stats["total_inferences"] = _inference_count
    stats["avg_latency_ms"] = round(avg_lat, 1)
    stats["engine_status"] = engine.status if engine else {}
    return jsonify(stats)


@app.route("/api/v1/sensor/recent", methods=["GET"])
def api_recent_readings():
    seg = request.args.get("segment_id")
    limit = int(request.args.get("limit", 30))
    if not seg:
        return jsonify({"error": "segment_id required"}), 400
    readings = get_recent_readings(seg, limit)
    return jsonify({"segment_id": seg, "readings": readings})


# ── 注入演示数据（用于无SUMO环境的展示）──────────────────────

@app.route("/api/v1/demo/inject", methods=["POST"])
def api_demo_inject():
    """注入一组演示数据，用于系统演示"""
    if engine is None:
        return jsonify({"error": "Engine not initialized"}), 503

    import random
    scenario = request.get_json(silent=True) or {}
    base_occ = float(scenario.get("base_occupancy", 0.2))
    spike_seg = scenario.get("spike_segment")

    obs_values = {}
    for seg in engine.obs_edges:
        occ = base_occ + random.uniform(-0.05, 0.05)
        if spike_seg and seg == spike_seg:
            occ = min(0.95, base_occ + 0.4)
        obs_values[seg] = round(max(0.0, min(1.0, occ)), 3)

    result = get_full_state(obs_values)
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # 存入数据库
    for seg, occ in obs_values.items():
        insert_sensor_reading(seg, occ, now, "demo")

    insert_processed_state(now, now, obs_values,
                            {k: v for k, v in result.items()
                             if k in engine.unobs_edges},
                            engine.current_algo)

    return jsonify({
        "status": "ok",
        "obs_values": obs_values,
        "inferred_count": len([k for k in result if k in engine.unobs_edges])
    })

@app.route("/api/v1/weights/graph_html", methods=["GET"])
def api_graph_html():
    """生成Pyvis因果图谱完整HTML"""
    from pyvis.network import Network
    import tempfile, os

    threshold  = float(request.args.get("threshold", 0.1))
    algo       = request.args.get("algorithm", None) or (engine.current_algo if engine else "pso")
    width_mult = float(request.args.get("width", 1.5))
    obs_only   = request.args.get("obs_only", "false").lower() == "true"

    if engine is None:
        return "<html><body>Engine not initialized</body></html>", 503

    pairs = engine.get_causal_pairs(algo, threshold)
    if obs_only:
        pairs = [p for p in pairs
                 if p["source"] in engine.obs_edges or p["target"] in engine.obs_edges]

    node_ids = set()
    for p in pairs:
        node_ids.add(p["source"])
        node_ids.add(p["target"])

    net = Network(
        height="600px", width="100%",
        directed=True, bgcolor="#FAFBFC",
        font_color="#333333", cdn_resources="in_line"
    )
    net.barnes_hut(
        gravity=-3000, central_gravity=0.3,
        spring_length=120, spring_strength=0.05,
        damping=0.09
    )

    for nid in node_ids:
        is_obs = nid in engine.obs_edges
        net.add_node(
            nid, label=nid,
            color={"background": "#2A5298" if is_obs else "#E07B1A",
                   "border":     "#1A3A78" if is_obs else "#B55A00",
                   "highlight":  {"background": "#5B9BD5" if is_obs else "#F5A623",
                                  "border": "#1A3A78" if is_obs else "#B55A00"}},
            size=18 if is_obs else 14,
            font={"size": 11, "color": "#ffffff", "face": "monospace"},
            title=f"{'可观测路段' if is_obs else 'FCM推理路段'}: {nid}",
            borderWidth=2, shape="dot"
        )

    for p in pairs:
        w   = p["weight"]
        col = "#C0392B" if w > 0 else "#2A5298"
        net.add_edge(
            p["source"], p["target"],
            color={"color": col, "opacity": 0.75, "highlight": col},
            width=max(0.8, abs(w) * 6 * width_mult),
            title=f"{p['source']} → {p['target']}<br>权重: {w:+.4f}<br>{'正向因果（拥堵传播）' if w>0 else '负向因果（分流缓解）'}",
            arrows={"to": {"enabled": True, "scaleFactor": 0.6}},
            smooth={"type": "dynamic"}
        )

    tmp = tempfile.NamedTemporaryFile(suffix=".html", delete=False, mode="w")
    net.save_graph(tmp.name)
    tmp.close()
    with open(tmp.name, "r", encoding="utf-8") as f:
        html_content = f.read()
    os.unlink(tmp.name)
    return html_content, 200, {"Content-Type": "text/html; charset=utf-8"}

if __name__ == "__main__":
    if (app.config["SECRET_KEY"] == "dev-only-change-me" or
            app.config["API_TOKEN"] == "dev-only-token"):
        print("警告: 正在使用仅供本地开发的默认密钥或 API Token。")
    print("=" * 60)
    print(" 路网态势推演虚拟传感器平台")
    print(" FCM Traffic Causal Inference System")
    print("=" * 60)
    if engine:
        print(f" 算法引擎: 已加载，当前算法={engine.current_algo}")
        print(f" 可用算法: {engine.available_algorithms}")
    else:
        print(" 警告: 元数据文件未找到，部分功能不可用")
    print(f" 访问地址: http://localhost:5000")
    print("=" * 60)
    app.run(debug=True, host="0.0.0.0", port=5000)