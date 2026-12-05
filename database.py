from contextlib import contextmanager
import hashlib
import hmac
import json
import secrets
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterator

ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "smashmentor.db"

PASSWORD_ITERATIONS = 120_000
SESSION_TTL_DAYS = 30
DEFAULT_STROKE_CLASSES = ["smash", "drive", "net_shot", "lift", "block"]


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


@contextmanager
def get_connection(db_path: Path = DB_PATH) -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(str(db_path), timeout=30.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path = DB_PATH) -> None:
    with get_connection(db_path) as conn:
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT UNIQUE NOT NULL COLLATE NOCASE,
                password_hash TEXT NOT NULL,
                name TEXT NOT NULL,
                height REAL NOT NULL DEFAULT 172,
                weight REAL NOT NULL DEFAULT 65,
                hand TEXT NOT NULL DEFAULT 'Tay phải',
                level TEXT NOT NULL DEFAULT 'Trung bình - Khá',
                goal TEXT NOT NULL DEFAULT 'Cải thiện độ chính xác đường cầu và tư thế đánh',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS sessions (
                token TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_sessions_user_id ON sessions(user_id);

            CREATE TABLE IF NOT EXISTS videos (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                owner_id TEXT NOT NULL,
                filename TEXT UNIQUE NOT NULL,
                title TEXT NOT NULL,
                source TEXT NOT NULL DEFAULT 'web',
                result_folder TEXT,
                status TEXT NOT NULL DEFAULT 'processing',
                processed_frames INTEGER NOT NULL DEFAULT 0,
                total_frames INTEGER NOT NULL DEFAULT 0,
                size_mb REAL NOT NULL DEFAULT 0,
                note TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_videos_owner_id ON videos(owner_id);

            CREATE TABLE IF NOT EXISTS hits (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                video_id INTEGER NOT NULL,
                owner_id TEXT NOT NULL,
                hit_number INTEGER NOT NULL,
                frame INTEGER,
                timestamp_seconds REAL,
                stroke TEXT NOT NULL,
                confidence REAL NOT NULL DEFAULT 0,
                overall_score REAL,
                phase_scores_json TEXT,
                angles_by_phase_json TEXT,
                joint_details_json TEXT,
                advice TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                FOREIGN KEY (video_id) REFERENCES videos(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_hits_owner_id ON hits(owner_id);
            CREATE INDEX IF NOT EXISTS idx_hits_video_id ON hits(video_id);
            """
        )


# ============================================================
# Password hashing (built-in PBKDF2-HMAC-SHA256, no extra deps)
# ============================================================

def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        bytes.fromhex(salt),
        PASSWORD_ITERATIONS,
    )
    return f"pbkdf2_sha256${PASSWORD_ITERATIONS}${salt}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        scheme, iter_str, salt_hex, expected_hex = stored_hash.split("$", 3)
        if scheme != "pbkdf2_sha256":
            return False
        dk = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            bytes.fromhex(salt_hex),
            int(iter_str),
        )
        return hmac.compare_digest(dk.hex(), expected_hex)
    except Exception:
        return False


def _serialize_user(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
        return None
    return {
        "id": int(row["id"]),
        "owner_id": f"user:{row['id']}",
        "email": row["email"],
        "name": row["name"],
        "height": float(row["height"]),
        "weight": float(row["weight"]),
        "hand": row["hand"],
        "level": row["level"],
        "goal": row["goal"],
        "created_at": row["created_at"],
        "isGuest": False,
    }


# ============================================================
# Users & Sessions
# ============================================================

def create_user(
    *,
    email: str,
    password: str,
    name: str,
    height: float = 172.0,
    weight: float = 65.0,
    hand: str = "Tay phải",
    level: str = "Trung bình - Khá",
    goal: str = "Cải thiện độ chính xác đường cầu và tư thế đánh",
    db_path: Path = DB_PATH,
) -> dict[str, Any]:
    clean_email = email.strip().lower()
    pw_hash = hash_password(password)
    now = _now_iso()
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO users (email, password_hash, name, height, weight, hand, level, goal, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (clean_email, pw_hash, name.strip(), height, weight, hand, level, goal, now),
        )
        row = conn.execute("SELECT * FROM users WHERE id = ?", (cur.lastrowid,)).fetchone()
    return _serialize_user(row)  # type: ignore[return-value]


def get_user_by_email(email: str, db_path: Path = DB_PATH) -> sqlite3.Row | None:
    clean_email = email.strip().lower()
    with get_connection(db_path) as conn:
        return conn.execute("SELECT * FROM users WHERE email = ?", (clean_email,)).fetchone()


def authenticate_user(email: str, password: str, db_path: Path = DB_PATH) -> dict[str, Any] | None:
    row = get_user_by_email(email, db_path=db_path)
    if row is None:
        return None
    if not verify_password(password, row["password_hash"]):
        return None
    return _serialize_user(row)


def ensure_demo_user(db_path: Path = DB_PATH) -> dict[str, Any]:
    demo_email = "demo@smashvision.vn"
    row = get_user_by_email(demo_email, db_path=db_path)
    if row is not None:
        return _serialize_user(row)  # type: ignore[return-value]
    return create_user(
        email=demo_email,
        password="demo123",
        name="Võ Quốc Bình",
        height=174.0,
        weight=66.0,
        hand="Tay phải",
        level="Trung bình - Khá",
        goal="Nâng tốc độ đập cầu Smash và ổn định bộ chân lên lưới",
        db_path=db_path,
    )


def create_session(user_id: int, db_path: Path = DB_PATH) -> str:
    token = secrets.token_urlsafe(32)
    now = datetime.now()
    expires = now + timedelta(days=SESSION_TTL_DAYS)
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO sessions (token, user_id, created_at, expires_at)
            VALUES (?, ?, ?, ?)
            """,
            (token, user_id, now.isoformat(timespec="seconds"), expires.isoformat(timespec="seconds")),
        )
    return token


def get_user_by_token(token: str | None, db_path: Path = DB_PATH) -> dict[str, Any] | None:
    if not token:
        return None
    now = _now_iso()
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT u.*, s.expires_at
            FROM sessions s
            JOIN users u ON u.id = s.user_id
            WHERE s.token = ?
            """,
            (token,),
        ).fetchone()
        if row is None:
            return None
        if row["expires_at"] < now:
            conn.execute("DELETE FROM sessions WHERE token = ?", (token,))
            return None
        return _serialize_user(row)


def delete_session(token: str | None, db_path: Path = DB_PATH) -> None:
    if not token:
        return
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM sessions WHERE token = ?", (token,))


def update_user_profile(
    user_id: int,
    *,
    name: str,
    height: float,
    weight: float,
    hand: str,
    level: str,
    goal: str,
    db_path: Path = DB_PATH,
) -> dict[str, Any] | None:
    with get_connection(db_path) as conn:
        conn.execute(
            """
            UPDATE users
            SET name = ?, height = ?, weight = ?, hand = ?, level = ?, goal = ?
            WHERE id = ?
            """,
            (name.strip(), height, weight, hand, level, goal.strip(), user_id),
        )
        row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    return _serialize_user(row)


# ============================================================
# Videos
# ============================================================

def upsert_video(
    *,
    owner_id: str,
    filename: str,
    title: str,
    source: str = "web",
    status: str = "processing",
    size_mb: float = 0.0,
    note: str = "",
    db_path: Path = DB_PATH,
) -> int:
    now = _now_iso()
    with get_connection(db_path) as conn:
        existing = conn.execute("SELECT id FROM videos WHERE filename = ?", (filename,)).fetchone()
        if existing:
            conn.execute(
                """
                UPDATE videos
                SET owner_id = ?, title = ?, source = ?, status = ?, size_mb = ?, note = ?
                WHERE id = ?
                """,
                (owner_id, title, source, status, size_mb, note, existing["id"]),
            )
            return int(existing["id"])
        cur = conn.execute(
            """
            INSERT INTO videos (owner_id, filename, title, source, status, size_mb, note, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (owner_id, filename, title, source, status, size_mb, note, now),
        )
        return int(cur.lastrowid)


def update_video_analysis_status(
    filename: str,
    *,
    status: str,
    result_folder: str | None = None,
    processed_frames: int | None = None,
    total_frames: int | None = None,
    note: str | None = None,
    db_path: Path = DB_PATH,
) -> None:
    fields: list[str] = ["status = ?"]
    params: list[Any] = [status]
    if result_folder is not None:
        fields.append("result_folder = ?")
        params.append(result_folder)
    if processed_frames is not None:
        fields.append("processed_frames = ?")
        params.append(int(processed_frames))
    if total_frames is not None:
        fields.append("total_frames = ?")
        params.append(int(total_frames))
    if note is not None:
        fields.append("note = ?")
        params.append(note)
    params.append(filename)
    with get_connection(db_path) as conn:
        conn.execute(f"UPDATE videos SET {', '.join(fields)} WHERE filename = ?", params)


def get_video_by_filename(filename: str, db_path: Path = DB_PATH) -> dict[str, Any] | None:
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM videos WHERE filename = ?", (filename,)).fetchone()
    return dict(row) if row is not None else None


def list_videos_for_owner(owner_id: str, db_path: Path = DB_PATH) -> list[dict[str, Any]]:
    with get_connection(db_path) as conn:
        video_rows = conn.execute(
            "SELECT * FROM videos WHERE owner_id = ? ORDER BY id DESC",
            (owner_id,),
        ).fetchall()

        results: list[dict[str, Any]] = []
        for v in video_rows:
            hit_rows = conn.execute(
                "SELECT stroke, overall_score FROM hits WHERE video_id = ?",
                (v["id"],),
            ).fetchall()
            counts: dict[str, int] = {}
            scores: list[float] = []
            for h in hit_rows:
                s = h["stroke"]
                counts[s] = counts.get(s, 0) + 1
                if h["overall_score"] is not None:
                    scores.append(float(h["overall_score"]))
            hit_count = len(hit_rows)
            if v["status"] == "processing":
                main_stroke = "pending"
            elif counts:
                main_stroke = max(counts.items(), key=lambda item: item[1])[0]
            else:
                main_stroke = "none"

            try:
                created_dt = datetime.fromisoformat(v["created_at"])
                date_str = created_dt.strftime("%d/%m/%Y %H:%M")
            except Exception:
                date_str = v["created_at"]

            results.append(
                {
                    "id": int(v["id"]),
                    "title": v["title"],
                    "filename": v["filename"],
                    "source": v["source"],
                    "status": v["status"],
                    "size_mb": round(float(v["size_mb"] or 0.0), 2),
                    "modified": date_str,
                    "created_at": v["created_at"],
                    "hit_count": hit_count,
                    "main_stroke": main_stroke,
                    "avg_overall_score": round(sum(scores) / len(scores), 2) if scores else None,
                    "note": v["note"] or "",
                    "result_folder": v["result_folder"],
                }
            )
    return results


def delete_video_record(filename: str, owner_id: str, db_path: Path = DB_PATH) -> dict[str, Any] | None:
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM videos WHERE filename = ? AND owner_id = ?",
            (filename, owner_id),
        ).fetchone()
        if row is None:
            return None
        video_info = dict(row)
        conn.execute("DELETE FROM videos WHERE id = ?", (row["id"],))
    return video_info


def list_and_delete_owner_videos(owner_id: str, db_path: Path = DB_PATH) -> list[dict[str, Any]]:
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM videos WHERE owner_id = ?",
            (owner_id,),
        ).fetchall()
        items = [dict(r) for r in rows]
        conn.execute("DELETE FROM videos WHERE owner_id = ?", (owner_id,))
    return items


# ============================================================
# Hits
# ============================================================

def _safe_json_loads(raw: str | None, default: Any) -> Any:
    if not raw:
        return default
    try:
        return json.loads(raw)
    except Exception:
        return default


def insert_hit(
    *,
    video_id: int,
    owner_id: str,
    hit_number: int,
    frame: int | None,
    timestamp_seconds: float | None,
    stroke: str,
    confidence: float,
    overall_score: float | None,
    phase_scores: dict | None,
    angles_by_phase: dict | None,
    joint_details: list | None,
    advice: str = "",
    db_path: Path = DB_PATH,
) -> int:
    now = _now_iso()
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO hits (
                video_id, owner_id, hit_number, frame, timestamp_seconds,
                stroke, confidence, overall_score, phase_scores_json,
                angles_by_phase_json, joint_details_json, advice, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                video_id,
                owner_id,
                int(hit_number),
                frame,
                timestamp_seconds,
                stroke,
                float(confidence),
                overall_score,
                json.dumps(phase_scores or {}, ensure_ascii=False),
                json.dumps(angles_by_phase or {}, ensure_ascii=False),
                json.dumps(joint_details or [], ensure_ascii=False),
                advice,
                now,
            ),
        )
        return int(cur.lastrowid)


def update_hit_advice(hit_id: int, owner_id: str, advice: str, db_path: Path = DB_PATH) -> bool:
    with get_connection(db_path) as conn:
        cur = conn.execute(
            "UPDATE hits SET advice = ? WHERE id = ? AND owner_id = ?",
            (advice, int(hit_id), owner_id),
        )
        return cur.rowcount > 0


def list_hits_for_owner(owner_id: str, db_path: Path = DB_PATH) -> list[dict[str, Any]]:
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT h.*, v.filename AS video_filename, v.title AS video_title
            FROM hits h
            JOIN videos v ON v.id = h.video_id
            WHERE h.owner_id = ?
            ORDER BY h.id DESC
            """,
            (owner_id,),
        ).fetchall()

    items: list[dict[str, Any]] = []
    for r in rows:
        try:
            dt = datetime.fromisoformat(r["created_at"])
            time_str = dt.strftime("%H:%M:%S %d/%m/%Y")
        except Exception:
            time_str = r["created_at"]

        items.append(
            {
                "id": int(r["id"]),
                "hit_id": int(r["id"]),
                "hit_number": int(r["hit_number"]),
                "time": time_str,
                "video": r["video_filename"],
                "video_title": r["video_title"],
                "frame": r["frame"],
                "timestamp_seconds": r["timestamp_seconds"],
                "stroke": r["stroke"],
                "confidence": round(float(r["confidence"] or 0.0), 4),
                "overall_score": round(float(r["overall_score"]), 2) if r["overall_score"] is not None else None,
                "phase_scores": _safe_json_loads(r["phase_scores_json"], {}),
                "angles_by_phase": _safe_json_loads(r["angles_by_phase_json"], {}),
                "joint_details": _safe_json_loads(r["joint_details_json"], []),
                "feedback": r["advice"] or "",
            }
        )
    return items


def get_video_details_from_db(filename: str, owner_id: str, db_path: Path = DB_PATH) -> dict[str, Any] | None:
    with get_connection(db_path) as conn:
        video = conn.execute(
            "SELECT * FROM videos WHERE filename = ? AND owner_id = ?",
            (filename, owner_id),
        ).fetchone()
        if video is None:
            return None

        hit_rows = conn.execute(
            "SELECT * FROM hits WHERE video_id = ? ORDER BY hit_number ASC, frame ASC, id ASC",
            (video["id"],),
        ).fetchall()

    stroke_counts = {c: 0 for c in DEFAULT_STROKE_CLASSES}
    overall_scores: list[float] = []
    phase_buckets: dict[str, list[float]] = {"before_hit": [], "hit": [], "after_hit": []}
    compact_hits: list[dict[str, Any]] = []

    for r in hit_rows:
        stroke = r["stroke"] or "smash"
        if stroke in stroke_counts:
            stroke_counts[stroke] += 1

        overall = r["overall_score"]
        if overall is not None:
            overall_scores.append(float(overall))

        phase_scores = _safe_json_loads(r["phase_scores_json"], {})
        for pk in phase_buckets:
            val = phase_scores.get(pk)
            if val is not None:
                phase_buckets[pk].append(float(val))

        joint_details = _safe_json_loads(r["joint_details_json"], [])
        worst_joints = sorted(
            [j for j in joint_details if isinstance(j, dict) and j.get("score") is not None],
            key=lambda j: j.get("score", 100.0),
        )[:3]

        compact_hits.append(
            {
                "id": int(r["id"]),
                "hit_id": int(r["id"]),
                "hit_number": int(r["hit_number"]),
                "frame": r["frame"],
                "timestamp_seconds": r["timestamp_seconds"],
                "stroke": stroke,
                "confidence": round(float(r["confidence"] or 0.0), 4),
                "overall_score": round(float(overall), 2) if overall is not None else None,
                "phase_scores": phase_scores,
                "angles_by_phase": _safe_json_loads(r["angles_by_phase_json"], {}),
                "joint_details": joint_details,
                "worst_joints": worst_joints,
                "feedback": r["advice"] or "",
            }
        )

    return {
        "found": True,
        "video_name": video["filename"],
        "video_title": video["title"],
        "result_folder": video["result_folder"] or "SQLite",
        "total_hits": len(compact_hits),
        "stroke_counts": stroke_counts,
        "avg_overall_score": round(sum(overall_scores) / len(overall_scores), 2) if overall_scores else None,
        "phase_averages": {
            k: round(sum(v) / len(v), 2) if v else None
            for k, v in phase_buckets.items()
        },
        "hits": compact_hits,
    }
