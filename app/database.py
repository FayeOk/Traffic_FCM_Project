"""
database.py
SQLite数据库操作层
"""
import sqlite3, json, os
from datetime import datetime
from typing import List, Dict, Optional, Any
from contextlib import contextmanager

DB_PATH = os.path.join(os.path.dirname(__file__), "fcm_traffic.db")


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


@contextmanager
def db_conn():
    conn = get_connection()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db():
    """初始化数据库，创建所有表"""
    with db_conn() as conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS road_segment (
            segment_id   TEXT PRIMARY KEY,
            is_observable INTEGER NOT NULL DEFAULT 0,
            lat_start    REAL,
            lon_start    REAL,
            lat_end      REAL,
            lon_end      REAL,
            road_type    TEXT DEFAULT 'unknown',
            created_at   DATETIME DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS sensor_reading (
            id             INTEGER PRIMARY KEY AUTOINCREMENT,
            segment_id     TEXT NOT NULL,
            raw_occupancy  REAL NOT NULL,
            timestamp      DATETIME NOT NULL,
            source         TEXT DEFAULT 'api',
            token_id       TEXT,
            created_at     DATETIME DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (segment_id) REFERENCES road_segment(segment_id)
        );

        CREATE INDEX IF NOT EXISTS idx_sensor_time
            ON sensor_reading(segment_id, timestamp);

        CREATE TABLE IF NOT EXISTS processed_state (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            window_start    DATETIME NOT NULL,
            window_end      DATETIME NOT NULL,
            state_vector    TEXT NOT NULL,
            inferred_vector TEXT,
            algorithm_used  TEXT,
            created_at      DATETIME DEFAULT CURRENT_TIMESTAMP
        );

        CREATE INDEX IF NOT EXISTS idx_state_time
            ON processed_state(window_start);

        CREATE TABLE IF NOT EXISTS alert_log (
            id               INTEGER PRIMARY KEY AUTOINCREMENT,
            segment_id       TEXT NOT NULL,
            alert_time       DATETIME NOT NULL,
            occupancy_value  REAL NOT NULL,
            alert_level      TEXT NOT NULL,
            threshold_used   REAL NOT NULL,
            is_observed      INTEGER NOT NULL DEFAULT 0,
            acknowledged     INTEGER NOT NULL DEFAULT 0,
            created_at       DATETIME DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (segment_id) REFERENCES road_segment(segment_id)
        );

        CREATE TABLE IF NOT EXISTS system_stats (
            id               INTEGER PRIMARY KEY AUTOINCREMENT,
            stat_key         TEXT NOT NULL,
            stat_value       TEXT NOT NULL,
            recorded_at      DATETIME DEFAULT CURRENT_TIMESTAMP
        );
        """)


def seed_road_segments(all_edges: List[str], obs_edges: List[str],
                       coords: Dict[str, List]):
    """初始化路段基本信息"""
    with db_conn() as conn:
        for edge in all_edges:
            is_obs = 1 if edge in obs_edges else 0
            coord = coords.get(edge, [[0, 0], [0, 0]])
            conn.execute("""
                INSERT OR IGNORE INTO road_segment
                (segment_id, is_observable, lat_start, lon_start, lat_end, lon_end)
                VALUES (?,?,?,?,?,?)
            """, (edge, is_obs,
                  coord[0][0], coord[0][1],
                  coord[1][0], coord[1][1]))


# ── 传感器数据操作 ────────────────────────────────────────────

def insert_sensor_reading(segment_id: str, occupancy: float,
                           timestamp: str, source: str = "api",
                           token_id: str = None) -> int:
    with db_conn() as conn:
        cur = conn.execute("""
            INSERT INTO sensor_reading
            (segment_id, raw_occupancy, timestamp, source, token_id)
            VALUES (?,?,?,?,?)
        """, (segment_id, occupancy, timestamp, source, token_id))
        return cur.lastrowid


def get_recent_readings(segment_id: str, limit: int = 60) -> List[Dict]:
    with db_conn() as conn:
        rows = conn.execute("""
            SELECT segment_id, raw_occupancy, timestamp, source
            FROM sensor_reading
            WHERE segment_id = ?
            ORDER BY timestamp DESC LIMIT ?
        """, (segment_id, limit)).fetchall()
        return [dict(r) for r in rows]


def get_window_readings(segment_id: str,
                        start: str, end: str) -> List[Dict]:
    with db_conn() as conn:
        rows = conn.execute("""
            SELECT raw_occupancy, timestamp
            FROM sensor_reading
            WHERE segment_id = ? AND timestamp BETWEEN ? AND ?
            ORDER BY timestamp
        """, (segment_id, start, end)).fetchall()
        return [dict(r) for r in rows]


# ── 处理后状态操作 ────────────────────────────────────────────

def insert_processed_state(window_start: str, window_end: str,
                            state_vector: Dict,
                            inferred_vector: Optional[Dict] = None,
                            algorithm: str = None) -> int:
    with db_conn() as conn:
        cur = conn.execute("""
            INSERT INTO processed_state
            (window_start, window_end, state_vector, inferred_vector, algorithm_used)
            VALUES (?,?,?,?,?)
        """, (window_start, window_end,
              json.dumps(state_vector),
              json.dumps(inferred_vector) if inferred_vector else None,
              algorithm))
        return cur.lastrowid


def get_history(start: str, end: str,
                limit: int = 500) -> List[Dict]:
    with db_conn() as conn:
        rows = conn.execute("""
            SELECT id, window_start, window_end,
                   state_vector, inferred_vector, algorithm_used
            FROM processed_state
            WHERE window_start BETWEEN ? AND ?
            ORDER BY window_start ASC LIMIT ?
        """, (start, end, limit)).fetchall()
        result = []
        for r in rows:
            d = dict(r)
            d["state_vector"] = json.loads(d["state_vector"])
            if d["inferred_vector"]:
                d["inferred_vector"] = json.loads(d["inferred_vector"])
            result.append(d)
        return result


def get_segment_history(segment_id: str,
                        start: str, end: str) -> List[Dict]:
    """获取单条路段的历史occupancy序列"""
    rows = get_history(start, end, limit=1000)
    result = []
    for r in rows:
        sv = r["state_vector"]
        iv = r.get("inferred_vector") or {}
        occ = sv.get(segment_id) or iv.get(segment_id)
        if occ is not None:
            result.append({
                "time": r["window_start"],
                "occupancy": occ
            })
    return result


def get_latest_state() -> Optional[Dict]:
    with db_conn() as conn:
        row = conn.execute("""
            SELECT state_vector, inferred_vector, algorithm_used, window_end
            FROM processed_state
            ORDER BY window_start DESC LIMIT 1
        """).fetchone()
        if row:
            d = dict(row)
            d["state_vector"] = json.loads(d["state_vector"])
            if d["inferred_vector"]:
                d["inferred_vector"] = json.loads(d["inferred_vector"])
            return d
        return None


# ── 告警操作 ─────────────────────────────────────────────────

def insert_alert(segment_id: str, occupancy: float,
                 level: str, threshold: float,
                 is_observed: int = 0) -> int:
    with db_conn() as conn:
        cur = conn.execute("""
            INSERT INTO alert_log
            (segment_id, alert_time, occupancy_value,
             alert_level, threshold_used, is_observed)
            VALUES (?,?,?,?,?,?)
        """, (segment_id,
              datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
              occupancy, level, threshold, is_observed))
        return cur.lastrowid


def get_alerts(level: Optional[str] = None,
               limit: int = 50,
               unack_only: bool = False) -> List[Dict]:
    sql = "SELECT * FROM alert_log WHERE 1=1"
    params: List[Any] = []
    if level:
        sql += " AND alert_level = ?"
        params.append(level)
    if unack_only:
        sql += " AND acknowledged = 0"
    sql += " ORDER BY alert_time DESC LIMIT ?"
    params.append(limit)
    with db_conn() as conn:
        rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]


def acknowledge_alert(alert_id: int):
    with db_conn() as conn:
        conn.execute("UPDATE alert_log SET acknowledged=1 WHERE id=?",
                     (alert_id,))


# ── 系统统计 ──────────────────────────────────────────────────

def get_system_stats() -> Dict:
    with db_conn() as conn:
        total_infer = conn.execute(
            "SELECT COUNT(*) FROM processed_state WHERE inferred_vector IS NOT NULL"
        ).fetchone()[0]
        total_sensor = conn.execute(
            "SELECT COUNT(*) FROM sensor_reading"
        ).fetchone()[0]
        total_alerts = conn.execute(
            "SELECT COUNT(*) FROM alert_log"
        ).fetchone()[0]
        unack_alerts = conn.execute(
            "SELECT COUNT(*) FROM alert_log WHERE acknowledged=0"
        ).fetchone()[0]
        return {
            "total_inferences": total_infer,
            "total_sensor_readings": total_sensor,
            "total_alerts": total_alerts,
            "unacknowledged_alerts": unack_alerts,
        }