"""
auth.py
SQLite-backed authentication, role-based access control (RBAC),
user activity logging, saved predictions, and campaign history for RetainPulse AI.
"""

import os
import json
import sqlite3
import hashlib
import secrets
from datetime import datetime
from typing import Optional

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(BASE_DIR, "data", "retainpulse.db")

ROLE_LABELS = {
    "admin": "Admin / Data Scientist",
    "business": "Business User",
}


def _get_connection() -> sqlite3.Connection:
    """Returns a SQLite connection to the RetainPulse application database."""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def _hash_password(password: str, salt: Optional[str] = None) -> str:
    """Hashes a password using PBKDF2-HMAC-SHA256 with a random salt."""
    if salt is None:
        salt = secrets.token_hex(16)
    pwd_hash = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt.encode("utf-8"), 100_000
    ).hex()
    return f"{salt}${pwd_hash}"


def _verify_password(password: str, stored_hash: str) -> bool:
    """Verifies a plaintext password against a stored salt$hash string."""
    try:
        salt, expected_hash = stored_hash.split("$", 1)
        computed = _hash_password(password, salt).split("$", 1)[1]
        return secrets.compare_digest(computed, expected_hash)
    except Exception:
        return False


def init_db() -> None:
    """Initializes SQLite tables and seeds default demo accounts."""
    with _get_connection() as conn:
        cur = conn.cursor()

        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT UNIQUE NOT NULL,
                name TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL CHECK(role IN ('admin', 'business')),
                created_at TEXT NOT NULL
            )
            """
        )

        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS activity_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_email TEXT NOT NULL,
                role TEXT NOT NULL,
                action TEXT NOT NULL,
                page TEXT NOT NULL,
                details TEXT,
                timestamp TEXT NOT NULL
            )
            """
        )

        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS saved_predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_email TEXT NOT NULL,
                customer_label TEXT NOT NULL,
                profile_json TEXT NOT NULL,
                churn_prob REAL NOT NULL,
                prob_90d REAL NOT NULL,
                risk_tier TEXT NOT NULL,
                value_tier TEXT NOT NULL,
                strategy TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )

        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS campaign_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_email TEXT NOT NULL,
                segment_name TEXT NOT NULL,
                num_customers INTEGER NOT NULL,
                estimated_cost REAL NOT NULL,
                estimated_net_gain REAL NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )

        # Seed default demo accounts if they don't exist
        demo_accounts = [
            ("admin@retainpulse.ai", "Dr. Elena Vance", "demo123", "admin"),
            ("business@retainpulse.ai", "Marcus Chen", "demo123", "business"),
        ]
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        for email, name, pwd, role in demo_accounts:
            cur.execute("SELECT id FROM users WHERE email = ?", (email,))
            if cur.fetchone() is None:
                cur.execute(
                    "INSERT INTO users (email, name, password_hash, role, created_at) VALUES (?, ?, ?, ?, ?)",
                    (email, name, _hash_password(pwd), role, now),
                )

        conn.commit()


def authenticate_user(email: str, password: str) -> Optional[dict]:
    """Validates email & password. Returns user dict if valid, else None."""
    init_db()
    clean_email = email.strip().lower()
    with _get_connection() as conn:
        cur = conn.cursor()
        cur.execute(
            "SELECT email, name, password_hash, role FROM users WHERE email = ?",
            (clean_email,),
        )
        row = cur.fetchone()
        if row and _verify_password(password, row["password_hash"]):
            return {
                "email": row["email"],
                "name": row["name"],
                "role": row["role"],
                "role_label": ROLE_LABELS.get(row["role"], row["role"]),
            }
    return None


def get_demo_user(role: str = "business") -> Optional[dict]:
    """Returns the pre-seeded demo user for one-click Demo Login."""
    init_db()
    target_email = "admin@retainpulse.ai" if role == "admin" else "business@retainpulse.ai"
    with _get_connection() as conn:
        cur = conn.cursor()
        cur.execute(
            "SELECT email, name, role FROM users WHERE email = ?", (target_email,)
        )
        row = cur.fetchone()
        if row:
            return {
                "email": row["email"],
                "name": row["name"],
                "role": row["role"],
                "role_label": ROLE_LABELS.get(row["role"], row["role"]),
            }
    return None


def register_user(email: str, name: str, password: str, role: str = "business") -> tuple[bool, str]:
    """Registers a new user account in SQLite."""
    init_db()
    clean_email = email.strip().lower()
    if not clean_email or "@" not in clean_email:
        return False, "Please enter a valid email address."
    if len(password) < 4:
        return False, "Password must be at least 4 characters."
    if role not in ("admin", "business"):
        role = "business"

    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    try:
        with _get_connection() as conn:
            cur = conn.cursor()
            cur.execute(
                "INSERT INTO users (email, name, password_hash, role, created_at) VALUES (?, ?, ?, ?, ?)",
                (clean_email, name.strip() or clean_email.split("@")[0], _hash_password(password), role, now),
            )
            conn.commit()
        return True, "Account created successfully! You can now sign in."
    except sqlite3.IntegrityError:
        return False, "An account with this email already exists."
    except Exception as e:
        return False, f"Registration failed: {e}"


def log_activity(user_email: str, role: str, action: str, page: str, details: str = "") -> None:
    """Logs user actions to SQLite for auditing."""
    init_db()
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with _get_connection() as conn:
        conn.execute(
            "INSERT INTO activity_logs (user_email, role, action, page, details, timestamp) VALUES (?, ?, ?, ?, ?, ?)",
            (user_email, role, action, page, details, now),
        )
        conn.commit()


def get_activity_logs(limit: int = 50) -> list[dict]:
    """Retrieves recent user activity logs."""
    init_db()
    with _get_connection() as conn:
        cur = conn.cursor()
        cur.execute(
            "SELECT user_email, role, action, page, details, timestamp FROM activity_logs ORDER BY id DESC LIMIT ?",
            (limit,),
        )
        return [dict(r) for r in cur.fetchall()]


def save_prediction(
    user_email: str,
    customer_label: str,
    profile_dict: dict,
    churn_prob: float,
    prob_90d: float,
    risk_tier: str,
    value_tier: str,
    strategy: str,
) -> None:
    """Persists an individual customer churn prediction to SQLite."""
    init_db()
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with _get_connection() as conn:
        conn.execute(
            """
            INSERT INTO saved_predictions
            (user_email, customer_label, profile_json, churn_prob, prob_90d, risk_tier, value_tier, strategy, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_email,
                customer_label,
                json.dumps(profile_dict),
                float(churn_prob),
                float(prob_90d),
                risk_tier,
                value_tier,
                strategy,
                now,
            ),
        )
        conn.commit()


def get_saved_predictions(user_email: Optional[str] = None, limit: int = 50) -> list[dict]:
    """Retrieves saved predictions, optionally filtered by user email."""
    init_db()
    with _get_connection() as conn:
        cur = conn.cursor()
        if user_email:
            cur.execute(
                """
                SELECT id, user_email, customer_label, churn_prob, prob_90d, risk_tier, value_tier, strategy, created_at
                FROM saved_predictions WHERE user_email = ? ORDER BY id DESC LIMIT ?
                """,
                (user_email, limit),
            )
        else:
            cur.execute(
                """
                SELECT id, user_email, customer_label, churn_prob, prob_90d, risk_tier, value_tier, strategy, created_at
                FROM saved_predictions ORDER BY id DESC LIMIT ?
                """,
                (limit,),
            )
        return [dict(r) for r in cur.fetchall()]


def save_campaign(
    user_email: str,
    segment_name: str,
    num_customers: int,
    estimated_cost: float,
    estimated_net_gain: float,
) -> None:
    """Persists a generated retention campaign export to SQLite."""
    init_db()
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with _get_connection() as conn:
        conn.execute(
            """
            INSERT INTO campaign_history
            (user_email, segment_name, num_customers, estimated_cost, estimated_net_gain, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (user_email, segment_name, int(num_customers), float(estimated_cost), float(estimated_net_gain), now),
        )
        conn.commit()


def get_campaign_history(user_email: Optional[str] = None, limit: int = 50) -> list[dict]:
    """Retrieves saved retention campaign history."""
    init_db()
    with _get_connection() as conn:
        cur = conn.cursor()
        if user_email:
            cur.execute(
                """
                SELECT id, user_email, segment_name, num_customers, estimated_cost, estimated_net_gain, created_at
                FROM campaign_history WHERE user_email = ? ORDER BY id DESC LIMIT ?
                """,
                (user_email, limit),
            )
        else:
            cur.execute(
                """
                SELECT id, user_email, segment_name, num_customers, estimated_cost, estimated_net_gain, created_at
                FROM campaign_history ORDER BY id DESC LIMIT ?
                """,
                (limit,),
            )
        return [dict(r) for r in cur.fetchall()]
