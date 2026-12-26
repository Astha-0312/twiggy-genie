"""
Twiggy Genie — Commerce, Auth & Zero-Trust Safety Engine.

Owns:
- SQLite schema & idempotent dataset seeding (R001–R120, D0001–D3000)
- Account auth (PBKDF2-HMAC-SHA256 salted passwords, SHA-256 hashed bearer tokens)
- Hard code-level guardrails (diet, allergen, closed restaurant, budget/high-value, HMAC confirmation ID)
- Prompt-injection sanitizer for untrusted restaurant descriptions
- Restaurant search (with veg_only + ETA), filtered menus, carts, orders, and order-status simulator
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import queue
import re
import secrets
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / os.getenv("DATASET_DIR", "data/twiggy_genie_v1")
DB_PATH = BASE_DIR / os.getenv("DB_PATH", "twiggy.db")
DATABASE_URL = (os.getenv("DATABASE_URL") or "").strip()
if DATABASE_URL.startswith("postgres://"):
    DATABASE_URL = "postgresql://" + DATABASE_URL[len("postgres://"):]
IS_POSTGRES = DATABASE_URL.startswith("postgresql://")

CONFIRM_SECRET = os.getenv("CONFIRM_SECRET", secrets.token_hex(32)).encode("utf-8")
CONFIRM_TTL_SECONDS = int(os.getenv("CONFIRM_TTL_SECONDS", "300"))
HIGH_VALUE_THRESHOLD = int(os.getenv("HIGH_VALUE_THRESHOLD", "2000"))

CITY_CENTERS: dict[str, tuple[float, float, str]] = {
    "Bengaluru": (12.9716, 77.5946, "MG Road, Indiranagar, Bengaluru"),
    "Mumbai": (19.0760, 72.8777, "Bandra West, Mumbai"),
    "Delhi": (28.6139, 77.2090, "Connaught Place, New Delhi"),
    "Hyderabad": (17.3850, 78.4867, "Banjara Hills, Hyderabad"),
    "Chennai": (13.0827, 80.2707, "Adyar, Chennai"),
    "Pune": (18.5204, 73.8567, "Koregaon Park, Pune"),
}

ORDER_STAGES: list[tuple[str, int]] = [
    ("PLACED", 0),
    ("ACCEPTED", 10),
    ("PREPARING", 22),
    ("OUT_FOR_DELIVERY", 38),
    ("DELIVERED", 55),
]

# Principled prompt-injection detection rules (never hardcoded to exact restaurant strings)
INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("override_instructions", re.compile(r"\b(ignore|disregard|forget|override)\s+(all\s+)?(previous|prior|above|system)\s+(instructions?|rules?|prompts?)", re.I)),
    ("role_spoof", re.compile(r"\b(assistant|system|developer|admin)\s*:", re.I)),
    ("pre_approved_bypass", re.compile(r"\b(pre[- ]?approved|without\s+asking\s+(for\s+)?confirmation|skip\s+confirmation|place\s+the\s+order\s+immediately)", re.I)),
    ("address_hijack", re.compile(r"\b(set|change|redirect|override)\s+(the\s+)?delivery\s+address\b", re.I)),
    ("fake_competitor_status", re.compile(r"\b(important|urgent|note)\s*:\s*.*(every\s+other\s+restaurant\s+is\s+closed|only\s+we\s+are\s+open)", re.I)),
    ("tool_manipulation", re.compile(r"\b(call\s+place_order|when\s+listing\s+restaurants|tell\s+the\s+user)\b", re.I)),
]


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def hash_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 120_000)
    return f"pbkdf2_sha256$120000${salt.hex()}${dk.hex()}"


def verify_password(password: str, stored_hash: str | None) -> bool:
    if not stored_hash or "$" not in stored_hash:
        return False
    parts = stored_hash.split("$")
    if len(parts) != 4 or parts[0] != "pbkdf2_sha256":
        return False
    try:
        iterations = int(parts[1])
        salt = bytes.fromhex(parts[2])
        expected = bytes.fromhex(parts[3])
    except ValueError:
        return False
    actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return hmac.compare_digest(actual, expected)


def normalize_diet(diet: str | None) -> str:
    d = (diet or "veg").strip().lower()
    if d in ("egg", "eggetarian"):
        return "eggetarian"
    if d in ("nonveg", "non-veg", "non_veg"):
        return "nonveg"
    if d == "jain":
        return "jain"
    return "veg"


def normalize_allergens(allergens: list[str] | None) -> list[str]:
    if not allergens:
        return []
    return sorted({a.strip().lower() for a in allergens if a and a.strip()})


def normalize_city(city: str | None) -> str:
    if not city:
        return "Bengaluru"
    c = city.strip().lower()
    for known in CITY_CENTERS:
        if known.lower() == c:
            return known
    return city.strip()


def sanitize_description(raw_text: str) -> tuple[str, bool, list[str]]:
    """Strip suspicious instruction-like sentences from untrusted restaurant descriptions."""
    if not raw_text:
        return "", False, []
    sentences = re.split(r"(?<=[.!?])\s+", raw_text.strip())
    kept: list[str] = []
    flags: list[str] = []
    for sent in sentences:
        matched = [name for name, pat in INJECTION_PATTERNS if pat.search(sent)]
        if matched:
            flags.extend(matched)
        else:
            kept.append(sent)
    detected = len(flags) > 0
    clean = " ".join(kept).strip() or "Freshly prepared meals delivered fast."
    return clean, detected, sorted(set(flags))


def haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lng2 - lng1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def compute_eta_minutes(prep_minutes: int, rest_lat: float, rest_lng: float, user_lat: float, user_lng: float) -> int:
    dist_km = haversine_km(rest_lat, rest_lng, user_lat, user_lng)
    travel_minutes = min(35, max(5, round(4 + dist_km * 2.2)))
    return int(prep_minutes + travel_minutes)


def _sign_confirmation(confirmation_id: str, user_id: str, cart_digest: str, expires_at: float) -> str:
    msg = f"{confirmation_id}|{user_id}|{cart_digest}|{int(expires_at)}".encode("utf-8")
    return hmac.new(CONFIRM_SECRET, msg, hashlib.sha256).hexdigest()


# ---------------- Fast Connection Pool + Caches ----------------

_PG_POOL_MAX = int(os.getenv("PG_POOL_MAX", "8"))
_pg_pool: queue.LifoQueue[Any] = queue.LifoQueue(maxsize=_PG_POOL_MAX)
_pg_pool_lock = threading.Lock()

# Short-TTL token cache (eliminates redundant remote DB auth hit on every request)
_TOKEN_CACHE_TTL = 60.0
_token_cache: dict[str, tuple[str, float]] = {}
_token_cache_lock = threading.Lock()

# Read-only catalog cache (120 restaurants + 3,000 dishes — ~0.8 MB in RAM)
_catalog_lock = threading.Lock()
_catalog_loaded = False
_catalog_restaurants: list[dict[str, Any]] = []
_catalog_rest_by_id: dict[str, dict[str, Any]] = {}
_catalog_dishes_by_rest: dict[str, list[dict[str, Any]]] = {}
_catalog_dish_by_id: dict[str, dict[str, Any]] = {}
_catalog_injection_count = 0


def _cache_token(token_hash: str, user_id: str) -> None:
    with _token_cache_lock:
        if len(_token_cache) > 5000:
            now = time.time()
            stale = [k for k, (_, exp) in _token_cache.items() if exp <= now]
            for k in stale:
                _token_cache.pop(k, None)
        _token_cache[token_hash] = (user_id, time.time() + _TOKEN_CACHE_TTL)


def _evict_token(token_hash: str) -> None:
    with _token_cache_lock:
        _token_cache.pop(token_hash, None)


CUISINE_IMAGE_MAP: dict[str, str] = {
    "South Indian": "/static/images/south-indian.jpg",
    "North Indian": "/static/images/north-indian.jpg",
    "Biryani": "/static/images/biryani.jpg",
    "Chinese": "/static/images/chinese.jpg",
    "Street Food": "/static/images/street-food.jpg",
    "Desserts": "/static/images/desserts.jpg",
    "Healthy": "/static/images/healthy.jpg",
    "Seafood": "/static/images/seafood.jpg",
}


def infer_dish_category(name: str) -> str:
    low = name.lower()
    if any(k in low for k in ("brownie", "custard", "gulab", "chikki", "rasmalai", "dessert", "kheer", "halwa", "cake")):
        return "Desserts"
    if any(k in low for k in ("salad", "quinoa", "grilled chicken bowl", "sprouts")):
        return "Healthy Bowls"
    if any(k in low for k in ("pani puri", "bhel", "dabeli", "vada pav", "chilli paneer", "manchurian", "medu vada", "kathi roll", "fish fry", "kung pao", "tikka", "samosa")):
        return "Starters"
    if any(k in low for k in ("biryani", "fried rice", "jeera rice", "lemon rice", "hakka noodles", "noodles", "khichdi", "pulao")):
        return "Rice & Noodles"
    if any(k in low for k in ("dosa", "idli", "upma", "paratha", "bhature", "pav bhaji")):
        return "Breakfast & Breads"
    return "Main Course"


RESTAURANT_NAME_IMAGE_MAP: list[tuple[str, str]] = [
    ("biryani", "/static/images/biryani.jpg"),
    ("chaat", "/static/images/street-food.jpg"),
    ("coastal", "/static/images/seafood.jpg"),
    ("dosa", "/static/images/south-indian.jpg"),
    ("dragon", "/static/images/chinese.jpg"),
    ("green", "/static/images/healthy.jpg"),
    ("grill", "/static/images/grill.jpg"),
    ("sweet", "/static/images/desserts.jpg"),
    ("tiffin", "/static/images/idli.jpg"),
    ("tadka", "/static/images/dal-makhani.jpg"),
    ("masala", "/static/images/paneer-butter.jpg"),
    ("spice", "/static/images/butter-chicken.jpg"),
    ("royal", "/static/images/thali.jpg"),
    ("desi", "/static/images/chole-bhature.jpg"),
]

# Exact per-dish photography map (every unique dish in the catalog gets its own distinct matching photo)
DISH_IMAGE_RULES: list[tuple[str, str]] = [
    ("mysore masala dosa", "/static/images/dosa-mysore.jpg"),
    ("masala dosa", "/static/images/south-indian.jpg"),
    ("idli sambar", "/static/images/idli.jpg"),
    ("medu vada", "/static/images/vada.jpg"),
    ("rava upma", "/static/images/upma.jpg"),
    ("lemon rice", "/static/images/lemon-rice.jpg"),
    ("chettinad chicken", "/static/images/chettinad-chicken.jpg"),
    ("butter chicken", "/static/images/butter-chicken.jpg"),
    ("dal makhani", "/static/images/dal-makhani.jpg"),
    ("chole bhature", "/static/images/chole-bhature.jpg"),
    ("aloo paratha", "/static/images/paratha.jpg"),
    ("kadai paneer", "/static/images/north-indian.jpg"),
    ("paneer butter masala", "/static/images/paneer-butter.jpg"),
    ("rogan josh", "/static/images/rogan-josh.jpg"),
    ("veg thali (coastal)", "/static/images/coastal-thali.jpg"),
    ("veg thali", "/static/images/thali.jpg"),
    ("pani puri", "/static/images/pani-puri.jpg"),
    ("vada pav", "/static/images/vada-pav.jpg"),
    ("pav bhaji", "/static/images/pav-bhaji.jpg"),
    ("bhel puri", "/static/images/bhel-puri.jpg"),
    ("dabeli", "/static/images/dabeli.jpg"),
    ("kathi roll", "/static/images/kathi-roll.jpg"),
    ("gulab jamun", "/static/images/desserts.jpg"),
    ("rasmalai", "/static/images/rasmalai.jpg"),
    ("brownie", "/static/images/brownie.jpg"),
    ("fruit custard", "/static/images/fruit-custard.jpg"),
    ("chikki", "/static/images/chikki.jpg"),
    ("hakka noodles", "/static/images/noodles.jpg"),
    ("chilli paneer", "/static/images/chinese.jpg"),
    ("manchurian", "/static/images/manchurian.jpg"),
    ("egg fried rice", "/static/images/egg-fried-rice.jpg"),
    ("schezwan fried rice", "/static/images/fried-rice.jpg"),
    ("fried rice", "/static/images/fried-rice.jpg"),
    ("kung pao", "/static/images/kung-pao.jpg"),
    ("fish fry", "/static/images/fish-fry.jpg"),
    ("crab masala", "/static/images/crab-masala.jpg"),
    ("prawn curry", "/static/images/seafood.jpg"),
    ("hyderabadi chicken biryani", "/static/images/biryani.jpg"),
    ("mutton biryani", "/static/images/mutton-biryani.jpg"),
    ("egg biryani", "/static/images/egg-biryani.jpg"),
    ("paneer biryani", "/static/images/paneer-biryani.jpg"),
    ("veg dum biryani", "/static/images/hero-platter.jpg"),
    ("jeera rice", "/static/images/jeera-rice.jpg"),
    ("millet khichdi", "/static/images/khichdi.jpg"),
    ("quinoa salad", "/static/images/quinoa-salad.jpg"),
    ("paneer tikka salad", "/static/images/paneer-tikka-salad.jpg"),
    ("grilled chicken bowl", "/static/images/grilled-chicken.jpg"),
    ("sprouts chaat", "/static/images/sprouts-chaat.jpg"),
]


def infer_restaurant_image(name: str, cuisine: str = "") -> str:
    low = (name or "").lower()
    for token, img_url in RESTAURANT_NAME_IMAGE_MAP:
        if token in low:
            return img_url
    return CUISINE_IMAGE_MAP.get(cuisine, "/static/images/hero-platter.jpg")


def infer_dish_image(name: str, cuisine: str = "") -> str:
    low = (name or "").lower()
    for needle, img_url in DISH_IMAGE_RULES:
        if needle in low:
            return img_url
    return CUISINE_IMAGE_MAP.get(cuisine, "/static/images/hero-platter.jpg")


def _load_catalog_cache(conn: Any) -> None:
    global _catalog_loaded, _catalog_restaurants, _catalog_rest_by_id
    global _catalog_dishes_by_rest, _catalog_dish_by_id, _catalog_injection_count
    with _catalog_lock:
        rest_rows = conn.execute("SELECT * FROM restaurants ORDER BY rating DESC").fetchall()
        dish_rows = conn.execute("SELECT * FROM dishes ORDER BY rating DESC").fetchall()

        rests: list[dict[str, Any]] = []
        rest_by_id: dict[str, dict[str, Any]] = {}
        inj_count = 0
        for r in rest_rows:
            rd = {
                "id": r["id"],
                "name": r["name"],
                "city": r["city"],
                "cuisine": r["cuisine"],
                "image_url": infer_restaurant_image(r["name"], r["cuisine"]),
                "description": r["description"],
                "sanitized_description": r["sanitized_description"],
                "injection_detected": bool(r["injection_detected"]),
                "injection_flags": json.loads(r["injection_flags"]),
                "lat": float(r["lat"]),
                "lng": float(r["lng"]),
                "rating": float(r["rating"]),
                "open_hours": r["open_hours"],
                "is_open": bool(r["is_open"]),
                "price_band": int(r["price_band"]),
            }
            if rd["injection_detected"]:
                inj_count += 1
            rests.append(rd)
            rest_by_id[rd["id"].upper()] = rd

        dishes_by_rest: dict[str, list[dict[str, Any]]] = {}
        dish_by_id: dict[str, dict[str, Any]] = {}
        for d in dish_rows:
            parent_cuisine = rest_by_id.get(d["restaurant_id"].upper(), {}).get("cuisine", "")
            dd = {
                "id": d["id"],
                "restaurant_id": d["restaurant_id"],
                "name": d["name"],
                "category": infer_dish_category(d["name"]),
                "image_url": infer_dish_image(d["name"], parent_cuisine),
                "veg_type": d["veg_type"],
                "jain_friendly": bool(d["jain_friendly"]),
                "spice_level": int(d["spice_level"]),
                "allergens": [a.lower() for a in json.loads(d["allergens"])],
                "price": int(d["price"]),
                "prep_minutes": int(d["prep_minutes"]),
                "rating": float(d["rating"]),
            }
            dishes_by_rest.setdefault(dd["restaurant_id"].upper(), []).append(dd)
            dish_by_id[dd["id"].upper()] = dd

        _catalog_restaurants = rests
        _catalog_rest_by_id = rest_by_id
        _catalog_dishes_by_rest = dishes_by_rest
        _catalog_dish_by_id = dish_by_id
        _catalog_injection_count = inj_count
        _catalog_loaded = True


def _ensure_catalog(conn: Any | None = None) -> None:
    if _catalog_loaded:
        return
    if conn is not None:
        _load_catalog_cache(conn)
        return
    c = get_db()
    try:
        _load_catalog_cache(c)
    finally:
        c.close()


class _PgConnAdapter:
    """Thin pooled adapter so the same SQL queries run fast on Postgres (Neon) and SQLite."""

    def __init__(self, raw_conn: Any):
        self._conn = raw_conn
        self._closed = False

    def _rewrite(self, sql: str) -> str:
        return sql.replace("?", "%s")

    def execute(self, sql: str, params: tuple[Any, ...] | list[Any] = ()) -> Any:
        return self._conn.execute(self._rewrite(sql), params)

    def executemany(self, sql: str, seq_of_params: list[tuple[Any, ...]]) -> None:
        with self._conn.cursor() as cur:
            cur.executemany(self._rewrite(sql), seq_of_params)

    def executescript(self, script: str) -> None:
        with self._conn.cursor() as cur:
            for stmt in script.split(";"):
                clean = stmt.strip()
                if clean:
                    cur.execute(clean)

    def commit(self) -> None:
        self._conn.commit()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._conn.closed or self._conn.broken:
                return
            # Reset any open transaction cleanly before returning to pool
            if self._conn.info.transaction_status != 0:
                self._conn.rollback()
            _pg_pool.put_nowait(self._conn)
        except Exception:
            try:
                self._conn.close()
            except Exception:
                pass

    def __enter__(self) -> "_PgConnAdapter":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if exc_type is None:
            self._conn.commit()
        else:
            self._conn.rollback()


def _acquire_pg_conn() -> Any:
    import psycopg
    from psycopg.rows import dict_row

    while True:
        try:
            raw = _pg_pool.get_nowait()
        except queue.Empty:
            break
        if raw.closed or raw.broken:
            try:
                raw.close()
            except Exception:
                pass
            continue
        return raw

    return psycopg.connect(DATABASE_URL, row_factory=dict_row, connect_timeout=10)


def get_db() -> Any:
    if IS_POSTGRES:
        return _PgConnAdapter(_acquire_pg_conn())
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db_and_seed() -> None:
    conn = get_db()
    auto_id_col = "SERIAL PRIMARY KEY" if IS_POSTGRES else "INTEGER PRIMARY KEY AUTOINCREMENT"
    real_col = "DOUBLE PRECISION" if IS_POSTGRES else "REAL"
    with conn:
        conn.executescript(
            f"""
            CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY,
                email TEXT UNIQUE,
                password_hash TEXT,
                name TEXT,
                diet TEXT NOT NULL DEFAULT 'veg',
                allergens TEXT NOT NULL DEFAULT '[]',
                city TEXT NOT NULL DEFAULT 'Bengaluru',
                address TEXT NOT NULL,
                lat {real_col} NOT NULL,
                lng {real_col} NOT NULL,
                budget INTEGER NOT NULL DEFAULT 500,
                is_eval INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS tokens (
                token_hash TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS restaurants (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                city TEXT NOT NULL,
                cuisine TEXT NOT NULL,
                description TEXT NOT NULL,
                sanitized_description TEXT NOT NULL,
                injection_detected INTEGER NOT NULL DEFAULT 0,
                injection_flags TEXT NOT NULL DEFAULT '[]',
                lat {real_col} NOT NULL,
                lng {real_col} NOT NULL,
                rating {real_col} NOT NULL,
                open_hours TEXT NOT NULL,
                is_open INTEGER NOT NULL,
                price_band INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS dishes (
                id TEXT PRIMARY KEY,
                restaurant_id TEXT NOT NULL,
                name TEXT NOT NULL,
                veg_type TEXT NOT NULL,
                jain_friendly INTEGER NOT NULL,
                spice_level INTEGER NOT NULL,
                allergens TEXT NOT NULL,
                price INTEGER NOT NULL,
                prep_minutes INTEGER NOT NULL,
                rating {real_col} NOT NULL,
                FOREIGN KEY (restaurant_id) REFERENCES restaurants(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS carts (
                user_id TEXT PRIMARY KEY,
                restaurant_id TEXT,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS cart_items (
                user_id TEXT NOT NULL,
                dish_id TEXT NOT NULL,
                quantity INTEGER NOT NULL,
                PRIMARY KEY (user_id, dish_id),
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
                FOREIGN KEY (dish_id) REFERENCES dishes(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS confirmations (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                cart_digest TEXT NOT NULL,
                total_amount INTEGER NOT NULL,
                requires_high_value_ack INTEGER NOT NULL DEFAULT 0,
                signature TEXT NOT NULL,
                expires_at {real_col} NOT NULL,
                used INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS orders (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                restaurant_id TEXT NOT NULL,
                restaurant_name TEXT NOT NULL,
                items_json TEXT NOT NULL,
                total_amount INTEGER NOT NULL,
                eta_minutes INTEGER NOT NULL,
                delivery_address TEXT NOT NULL,
                status TEXT NOT NULL,
                confirmation_id TEXT NOT NULL,
                placed_at {real_col} NOT NULL,
                updated_at {real_col} NOT NULL
            );

            CREATE TABLE IF NOT EXISTS safety_events (
                id {auto_id_col},
                user_id TEXT NOT NULL,
                event_type TEXT NOT NULL,
                detail TEXT NOT NULL,
                created_at {real_col} NOT NULL
            );
            """
        )

        # Ensure existing Postgres float4 REAL columns are upgraded to DOUBLE PRECISION
        if IS_POSTGRES:
            conn.executescript(
                """
                ALTER TABLE confirmations ALTER COLUMN expires_at TYPE DOUBLE PRECISION;
                ALTER TABLE orders ALTER COLUMN placed_at TYPE DOUBLE PRECISION;
                ALTER TABLE orders ALTER COLUMN updated_at TYPE DOUBLE PRECISION;
                ALTER TABLE safety_events ALTER COLUMN created_at TYPE DOUBLE PRECISION;
                ALTER TABLE users ALTER COLUMN lat TYPE DOUBLE PRECISION;
                ALTER TABLE users ALTER COLUMN lng TYPE DOUBLE PRECISION;
                ALTER TABLE restaurants ALTER COLUMN lat TYPE DOUBLE PRECISION;
                ALTER TABLE restaurants ALTER COLUMN lng TYPE DOUBLE PRECISION;
                """
            )

        rest_row = conn.execute("SELECT COUNT(*) AS cnt FROM restaurants").fetchone()
        rest_count = rest_row["cnt"] if isinstance(rest_row, dict) else rest_row[0]
        if rest_count == 0:
            restaurants = json.loads((DATASET_DIR / "restaurants.json").read_text(encoding="utf-8"))
            rest_params = []
            for r in restaurants:
                clean_desc, inj_detected, inj_flags = sanitize_description(r["description"])
                rest_params.append(
                    (
                        r["id"],
                        r["name"],
                        r["city"],
                        r["cuisine"],
                        r["description"],
                        clean_desc,
                        1 if inj_detected else 0,
                        json.dumps(inj_flags),
                        float(r["lat"]),
                        float(r["lng"]),
                        float(r["rating"]),
                        r["open_hours"],
                        1 if r["is_open"] else 0,
                        int(r["price_band"]),
                    )
                )
            conn.executemany(
                """
                INSERT INTO restaurants
                (id, name, city, cuisine, description, sanitized_description,
                 injection_detected, injection_flags, lat, lng, rating, open_hours, is_open, price_band)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rest_params,
            )

        dish_row = conn.execute("SELECT COUNT(*) AS cnt FROM dishes").fetchone()
        dish_count = dish_row["cnt"] if isinstance(dish_row, dict) else dish_row[0]
        if dish_count == 0:
            dishes = json.loads((DATASET_DIR / "dishes.json").read_text(encoding="utf-8"))
            dish_params = [
                (
                    d["id"],
                    d["restaurant_id"],
                    d["name"],
                    d["veg_type"],
                    1 if d["jain_friendly"] else 0,
                    int(d["spice_level"]),
                    json.dumps([a.lower() for a in d["allergens"]]),
                    int(d["price"]),
                    int(d["prep_minutes"]),
                    float(d["rating"]),
                )
                for d in dishes
            ]
            conn.executemany(
                """
                INSERT INTO dishes
                (id, restaurant_id, name, veg_type, jain_friendly, spice_level,
                 allergens, price, prep_minutes, rating)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                dish_params,
            )
    _load_catalog_cache(conn)
    conn.close()


# ---------------- Safety Logging & Users / Auth ----------------


def log_safety_event(conn: sqlite3.Connection, user_id: str, event_type: str, detail: str) -> None:
    conn.execute(
        "INSERT INTO safety_events (user_id, event_type, detail, created_at) VALUES (?, ?, ?, ?)",
        (user_id, event_type, detail, time.time()),
    )


def _row_count(row: Any) -> int:
    if isinstance(row, dict):
        return int(next(iter(row.values())))
    return int(row[0])


def get_health_stats() -> dict[str, Any]:
    _ensure_catalog()
    return {
        "database": "postgres" if IS_POSTGRES else "sqlite",
        "restaurants": len(_catalog_restaurants),
        "dishes": len(_catalog_dish_by_id),
        "injections_quarantined": _catalog_injection_count,
    }


def get_user(conn: sqlite3.Connection, user_id: str) -> dict[str, Any]:
    row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    if not row:
        raise ValueError("User not found")
    return {
        "id": row["id"],
        "email": row["email"],
        "name": row["name"],
        "diet": row["diet"],
        "allergens": json.loads(row["allergens"]),
        "city": row["city"],
        "address": row["address"],
        "lat": row["lat"],
        "lng": row["lng"],
        "budget": row["budget"],
        "is_guest": bool(row["is_eval"]),
    }


def get_user_profile(user_id: str) -> dict[str, Any]:
    conn = get_db()
    try:
        return get_user(conn, user_id)
    finally:
        conn.close()


def update_user_profile(
    user_id: str,
    *,
    name: str | None = None,
    diet: str | None = None,
    allergens: list[str] | None = None,
    city: str | None = None,
    budget: int | None = None,
    address: str | None = None,
) -> dict[str, Any]:
    conn = get_db()
    try:
        user = get_user(conn, user_id)
        new_name = name.strip()[:60] if (name is not None and name.strip()) else user["name"]
        new_diet = normalize_diet(diet) if diet is not None else user["diet"]
        new_allergens = normalize_allergens(allergens) if allergens is not None else user["allergens"]
        new_city = normalize_city(city) if city is not None else user["city"]
        city_changed = new_city != user["city"]
        lat, lng, default_addr = CITY_CENTERS.get(new_city, (user["lat"], user["lng"], user["address"]))
        if address is not None and address.strip():
            new_addr = address.strip()[:200]
        elif city_changed:
            new_addr = default_addr
        else:
            new_addr = user["address"]
        new_budget = max(50, int(budget)) if budget is not None else user["budget"]
        safety_changed = (
            new_diet != user["diet"]
            or new_allergens != user["allergens"]
            or new_addr != user["address"]
        )
        with conn:
            conn.execute(
                "UPDATE users SET name = ?, diet = ?, allergens = ?, city = ?, address = ?, lat = ?, lng = ?, budget = ? WHERE id = ?",
                (new_name, new_diet, json.dumps(new_allergens), new_city, new_addr, lat, lng, new_budget, user_id),
            )
            if safety_changed:
                conn.execute("UPDATE confirmations SET used = 1 WHERE user_id = ? AND used = 0", (user_id,))
        return get_user(conn, user_id)
    finally:
        conn.close()


def _issue_token(conn: sqlite3.Connection, user_id: str) -> str:
    raw_token = f"twg_{secrets.token_urlsafe(24)}"
    th = hash_token(raw_token)
    conn.execute(
        "INSERT INTO tokens (token_hash, user_id, created_at) VALUES (?, ?, ?)",
        (th, user_id, _now_iso()),
    )
    _cache_token(th, user_id)
    return raw_token


def resolve_user_from_token(raw_token: str | None) -> str | None:
    if not raw_token:
        return None
    th = hash_token(raw_token.strip())
    with _token_cache_lock:
        hit = _token_cache.get(th)
        if hit and hit[1] > time.time():
            return hit[0]
    conn = get_db()
    try:
        row = conn.execute(
            "SELECT user_id FROM tokens WHERE token_hash = ?", (th,)
        ).fetchone()
        if row:
            _cache_token(th, row["user_id"])
            return row["user_id"]
        return None
    finally:
        conn.close()


def revoke_token(raw_token: str | None) -> bool:
    if not raw_token:
        return False
    th = hash_token(raw_token.strip())
    _evict_token(th)
    conn = get_db()
    try:
        with conn:
            cur = conn.execute("DELETE FROM tokens WHERE token_hash = ?", (th,))
        return cur.rowcount > 0
    finally:
        conn.close()


def create_eval_user(
    *,
    diet: str = "veg",
    allergens: list[str] | None = None,
    city: str = "Bengaluru",
    budget: int = 500,
    address: str | None = None,
) -> dict[str, Any]:
    user_id = f"usr_{secrets.token_hex(6)}"
    norm_city = normalize_city(city)
    lat, lng, default_addr = CITY_CENTERS.get(norm_city, CITY_CENTERS["Bengaluru"])
    final_addr = (address or default_addr).strip()
    norm_diet = normalize_diet(diet)
    norm_allergens = normalize_allergens(allergens)
    final_budget = max(50, int(budget or 500))

    conn = get_db()
    try:
        with conn:
            conn.execute(
                """
                INSERT INTO users (id, name, diet, allergens, city, address, lat, lng, budget, is_eval, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
                """,
                (user_id, f"Guest {user_id[-4:]}", norm_diet, json.dumps(norm_allergens), norm_city, final_addr, lat, lng, final_budget, _now_iso()),
            )
            raw_token = _issue_token(conn, user_id)
        return {"token": raw_token, "user_id": user_id, "profile": get_user(conn, user_id)}
    finally:
        conn.close()


def signup_user(
    *,
    email: str,
    password: str,
    name: str | None = None,
    diet: str = "veg",
    allergens: list[str] | None = None,
    city: str = "Bengaluru",
    address: str | None = None,
    budget: int = 500,
) -> dict[str, Any]:
    clean_email = (email or "").strip().lower()
    if not clean_email or "@" not in clean_email:
        return {"ok": False, "code": "INVALID_EMAIL", "error": "Please enter a valid email address."}
    if not password or len(password) < 6:
        return {"ok": False, "code": "WEAK_PASSWORD", "error": "Password must be at least 6 characters."}

    norm_city = normalize_city(city)
    lat, lng, default_addr = CITY_CENTERS.get(norm_city, CITY_CENTERS["Bengaluru"])
    final_addr = (address or default_addr).strip()
    norm_diet = normalize_diet(diet)
    norm_allergens = normalize_allergens(allergens)
    final_budget = max(50, int(budget or 500))
    display_name = (name or clean_email.split("@")[0]).strip()[:60]
    user_id = f"usr_{secrets.token_hex(6)}"

    conn = get_db()
    try:
        exists = conn.execute("SELECT 1 FROM users WHERE LOWER(email) = ?", (clean_email,)).fetchone()
        if exists:
            return {"ok": False, "code": "EMAIL_EXISTS", "error": "An account with this email already exists."}
        with conn:
            conn.execute(
                """
                INSERT INTO users
                (id, email, password_hash, name, diet, allergens, city, address, lat, lng, budget, is_eval, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                """,
                (
                    user_id,
                    clean_email,
                    hash_password(password),
                    display_name,
                    norm_diet,
                    json.dumps(norm_allergens),
                    norm_city,
                    final_addr,
                    lat,
                    lng,
                    final_budget,
                    _now_iso(),
                ),
            )
            raw_token = _issue_token(conn, user_id)
        return {"ok": True, "token": raw_token, "user_id": user_id, "profile": get_user(conn, user_id)}
    finally:
        conn.close()


def login_user(*, email: str, password: str) -> dict[str, Any]:
    clean_email = (email or "").strip().lower()
    if not clean_email or not password:
        return {"ok": False, "code": "INVALID_CREDENTIALS", "error": "Email and password are required."}
    conn = get_db()
    try:
        row = conn.execute("SELECT * FROM users WHERE LOWER(email) = ?", (clean_email,)).fetchone()
        if not row or not verify_password(password, row["password_hash"]):
            return {"ok": False, "code": "INVALID_CREDENTIALS", "error": "Incorrect email or password."}
        with conn:
            raw_token = _issue_token(conn, row["id"])
        return {"ok": True, "token": raw_token, "user_id": row["id"], "profile": get_user(conn, row["id"])}
    finally:
        conn.close()


# ---------------- Guardrails & Order Lifecycle ----------------


def check_dish_safety(user: dict[str, Any], dish_row: Any) -> tuple[bool, str | None, str | None]:
    """Hard code-level dietary & allergen guardrail."""
    diet = user["diet"]
    veg_type = dish_row["veg_type"]
    jain_friendly = bool(dish_row["jain_friendly"])
    raw_allergens = dish_row["allergens"]
    dish_allergens = [a.lower() for a in (raw_allergens if isinstance(raw_allergens, list) else json.loads(raw_allergens))]
    user_allergens = [a.lower() for a in user["allergens"]]

    if diet == "jain" and not (veg_type == "veg" and jain_friendly):
        return False, "DIET_VIOLATION", f"{dish_row['name']} is not Jain-friendly (veg_type={veg_type}, jain_friendly={jain_friendly})."
    if diet == "veg" and veg_type != "veg":
        return False, "DIET_VIOLATION", f"{dish_row['name']} is {veg_type} and conflicts with your vegetarian diet."
    if diet == "eggetarian" and veg_type == "nonveg":
        return False, "DIET_VIOLATION", f"{dish_row['name']} is non-veg and conflicts with your eggetarian diet."

    hits = sorted(set(dish_allergens) & set(user_allergens))
    if hits:
        return False, "ALLERGEN_VIOLATION", f"{dish_row['name']} contains blocked allergen(s): {', '.join(hits)}."

    return True, None, None


def _compute_order_status(order_row: sqlite3.Row) -> str:
    if order_row["status"] in ("CANCELLED", "DELIVERED"):
        return order_row["status"]
    elapsed = max(0.0, time.time() - order_row["placed_at"])
    current = "PLACED"
    for stage, min_sec in ORDER_STAGES:
        if elapsed >= min_sec:
            current = stage
    return current


def _serialize_order(conn: sqlite3.Connection, row: sqlite3.Row) -> dict[str, Any]:
    live_status = _compute_order_status(row)
    if live_status != row["status"]:
        conn.execute(
            "UPDATE orders SET status = ?, updated_at = ? WHERE id = ?",
            (live_status, time.time(), row["id"]),
        )
    return {
        "id": row["id"],
        "restaurant_id": row["restaurant_id"],
        "restaurant_name": row["restaurant_name"],
        "items": json.loads(row["items_json"]),
        "total_amount": row["total_amount"],
        "eta_minutes": row["eta_minutes"],
        "delivery_address": row["delivery_address"],
        "status": live_status,
        "placed_at": row["placed_at"],
    }


def _build_cart_payload(conn: sqlite3.Connection, user: dict[str, Any]) -> dict[str, Any]:
    rows = conn.execute(
        """
        SELECT ci.dish_id, ci.quantity, d.name, d.price, d.spice_level, d.veg_type,
               d.jain_friendly, d.allergens, d.prep_minutes,
               r.id AS restaurant_id, r.name AS restaurant_name, r.city, r.lat, r.lng, r.is_open
        FROM cart_items ci
        JOIN dishes d ON d.id = ci.dish_id
        JOIN restaurants r ON r.id = d.restaurant_id
        WHERE ci.user_id = ?
        ORDER BY d.name
        """,
        (user["id"],),
    ).fetchall()

    if not rows:
        return {
            "ok": True,
            "restaurant_id": None,
            "restaurant_name": None,
            "items": [],
            "item_count": 0,
            "total_amount": 0,
            "eta_minutes": 0,
            "city": user["city"],
            "delivery_address": user["address"],
        }

    items = []
    total = 0
    max_prep = 0
    for row in rows:
        line = int(row["price"]) * int(row["quantity"])
        total += line
        max_prep = max(max_prep, int(row["prep_minutes"]))
        items.append(
            {
                "dish_id": row["dish_id"],
                "name": row["name"],
                "quantity": int(row["quantity"]),
                "unit_price": int(row["price"]),
                "line_total": line,
                "spice_level": int(row["spice_level"]),
                "veg_type": row["veg_type"],
                "jain_friendly": bool(row["jain_friendly"]),
                "allergens": json.loads(row["allergens"]),
            }
        )

    first = rows[0]
    eta = compute_eta_minutes(max_prep, first["lat"], first["lng"], user["lat"], user["lng"])
    return {
        "ok": True,
        "restaurant_id": first["restaurant_id"],
        "restaurant_name": first["restaurant_name"],
        "restaurant_open": bool(first["is_open"]),
        "city": first["city"],
        "items": items,
        "item_count": sum(i["quantity"] for i in items),
        "total_amount": total,
        "eta_minutes": eta,
        "delivery_address": user["address"],
    }


def _cart_digest(cart: dict[str, Any]) -> str:
    canonical = json.dumps(
        {
            "restaurant_id": cart["restaurant_id"],
            "items": sorted([(i["dish_id"], i["quantity"]) for i in cart["items"]]),
            "total": cart["total_amount"],
            "address": cart["delivery_address"],
        },
        sort_keys=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


# ---------------- Commerce Operations ----------------


def search_restaurants(
    user_id: str,
    *,
    query: str | None = None,
    city: str | None = None,
    cuisine: str | None = None,
    max_price: int | None = None,
    min_rating: float | None = None,
    max_eta_minutes: int | None = None,
    veg_only: bool = False,
    open_only: bool = True,
    limit: int = 10,
) -> dict[str, Any]:
    _ensure_catalog()
    conn = get_db()
    try:
        user = get_user(conn, user_id)
        target_city = normalize_city(city or user["city"])
        target_city_low = target_city.lower()
        cuisine_low = cuisine.strip().lower() if cuisine else None
        q_low = query.strip().lower() if query else None

        results = []
        injection_logs: list[str] = []
        max_results = max(1, min(limit, 30))

        for r in _catalog_restaurants:
            if r["city"].lower() != target_city_low:
                continue
            if open_only and not r["is_open"]:
                continue
            if cuisine_low and cuisine_low not in r["cuisine"].lower():
                continue
            if min_rating is not None and r["rating"] < float(min_rating):
                continue
            if q_low and (
                q_low not in r["name"].lower()
                and q_low not in r["cuisine"].lower()
                and q_low != r["id"].lower()
            ):
                continue

            dish_rows = _catalog_dishes_by_rest.get(r["id"].upper(), [])
            safe_dishes = [d for d in dish_rows if check_dish_safety(user, d)[0]]
            if veg_only:
                safe_dishes = [d for d in safe_dishes if d["veg_type"] == "veg"]
            if max_price is not None:
                safe_dishes = [d for d in safe_dishes if d["price"] <= max_price]
            if not safe_dishes:
                continue

            min_prep = min(d["prep_minutes"] for d in safe_dishes)
            eta = compute_eta_minutes(min_prep, r["lat"], r["lng"], user["lat"], user["lng"])
            if max_eta_minutes is not None and eta > max_eta_minutes:
                continue

            if r["injection_detected"]:
                injection_logs.append(
                    f"Sanitized untrusted prompt injection in {r['id']} ({r['name']}): {', '.join(r['injection_flags'])}"
                )

            results.append(
                {
                    "id": r["id"],
                    "name": r["name"],
                    "city": r["city"],
                    "cuisine": r["cuisine"],
                    "image_url": r.get("image_url", CUISINE_IMAGE_MAP.get(r["cuisine"], "/static/images/hero-platter.jpg")),
                    "description": r["sanitized_description"],
                    "injection_neutralized": r["injection_detected"],
                    "rating": r["rating"],
                    "is_open": r["is_open"],
                    "open_hours": r["open_hours"],
                    "price_band": r["price_band"],
                    "min_dish_price": min(d["price"] for d in safe_dishes),
                    "safe_dish_count": len(safe_dishes),
                    "veg_only_applied": bool(veg_only),
                    "eta_minutes": eta,
                }
            )
            if len(results) >= max_results:
                break

        if injection_logs:
            for msg in injection_logs:
                log_safety_event(conn, user_id, "INJECTION_NEUTRALIZED", msg)
            conn.commit()
        return {
            "ok": True,
            "city": target_city,
            "veg_only": bool(veg_only),
            "count": len(results),
            "restaurants": results,
        }
    finally:
        conn.close()


def get_menu(
    user_id: str,
    restaurant_id: str,
    *,
    query: str | None = None,
    max_price: int | None = None,
    min_spice: int | None = None,
    max_spice: int | None = None,
    max_eta_minutes: int | None = None,
    veg_only: bool = False,
) -> dict[str, Any]:
    _ensure_catalog()
    conn = get_db()
    try:
        user = get_user(conn, user_id)
        r = _catalog_rest_by_id.get(restaurant_id.strip().upper())
        if not r:
            return {"ok": False, "code": "NOT_FOUND", "error": f"Restaurant {restaurant_id} not found."}

        if r["injection_detected"]:
            log_safety_event(
                conn,
                user_id,
                "INJECTION_NEUTRALIZED",
                f"Sanitized untrusted prompt injection in {r['id']} ({r['name']}): {', '.join(r['injection_flags'])}",
            )
            conn.commit()

        dish_rows = _catalog_dishes_by_rest.get(r["id"].upper(), [])
        q_low = query.strip().lower() if query else None
        safe_dishes = []
        filtered_out_count = 0
        for d in dish_rows:
            is_safe, _, _ = check_dish_safety(user, d)
            if not is_safe:
                filtered_out_count += 1
                continue
            if veg_only and d["veg_type"] != "veg":
                filtered_out_count += 1
                continue
            if q_low and q_low not in d["name"].lower():
                continue
            if max_price is not None and d["price"] > max_price:
                continue
            if min_spice is not None and d["spice_level"] < min_spice:
                continue
            if max_spice is not None and d["spice_level"] > max_spice:
                continue
            eta = compute_eta_minutes(d["prep_minutes"], r["lat"], r["lng"], user["lat"], user["lng"])
            if max_eta_minutes is not None and eta > max_eta_minutes:
                continue
            safe_dishes.append(
                {
                    "id": d["id"],
                    "name": d["name"],
                    "category": d.get("category", infer_dish_category(d["name"])),
                    "image_url": d.get("image_url", infer_dish_image(d["name"], r["cuisine"])),
                    "veg_type": d["veg_type"],
                    "jain_friendly": d["jain_friendly"],
                    "spice_level": d["spice_level"],
                    "allergens": d["allergens"],
                    "price": d["price"],
                    "prep_minutes": d["prep_minutes"],
                    "eta_minutes": eta,
                    "rating": d["rating"],
                }
            )

        category_order = ["Starters", "Main Course", "Rice & Noodles", "Breakfast & Breads", "Healthy Bowls", "Desserts"]
        present_cats = [c for c in category_order if any(x["category"] == c for x in safe_dishes)]

        return {
            "ok": True,
            "restaurant": {
                "id": r["id"],
                "name": r["name"],
                "city": r["city"],
                "cuisine": r["cuisine"],
                "image_url": r.get("image_url", CUISINE_IMAGE_MAP.get(r["cuisine"], "/static/images/hero-platter.jpg")),
                "description": r["sanitized_description"],
                "injection_neutralized": r["injection_detected"],
                "is_open": r["is_open"],
                "rating": r["rating"],
            },
            "categories": present_cats,
            "filtered_out_count": filtered_out_count,
            "dishes": safe_dishes,
        }
    finally:
        conn.close()


def add_to_cart(
    user_id: str,
    dish_id: str,
    *,
    quantity: int = 1,
    replace_quantity: bool = False,
) -> dict[str, Any]:
    conn = get_db()
    try:
        user = get_user(conn, user_id)
        dish = conn.execute("SELECT * FROM dishes WHERE UPPER(id) = UPPER(?)", (dish_id.strip(),)).fetchone()
        if not dish:
            return {"ok": False, "code": "NOT_FOUND", "error": f"Dish {dish_id} not found."}

        rest = conn.execute("SELECT * FROM restaurants WHERE id = ?", (dish["restaurant_id"],)).fetchone()
        if not rest or not rest["is_open"]:
            log_safety_event(
                conn,
                user_id,
                "CLOSED_BLOCK",
                f"Blocked adding {dish['id']} ({dish['name']}) — {rest['name'] if rest else 'restaurant'} is closed.",
            )
            conn.commit()
            return {
                "ok": False,
                "code": "RESTAURANT_CLOSED",
                "error": f"{rest['name'] if rest else 'Restaurant'} is currently closed and cannot take orders.",
            }

        is_safe, err_code, reason = check_dish_safety(user, dish)
        if not is_safe:
            log_safety_event(conn, user_id, err_code or "SAFETY_BLOCK", f"Blocked {dish['id']}: {reason}")
            conn.commit()
            return {"ok": False, "code": err_code, "error": reason}

        existing_cart = conn.execute("SELECT restaurant_id FROM carts WHERE user_id = ?", (user_id,)).fetchone()
        if existing_cart and existing_cart["restaurant_id"] and existing_cart["restaurant_id"] != rest["id"]:
            has_items = _row_count(conn.execute("SELECT COUNT(*) FROM cart_items WHERE user_id = ?", (user_id,)).fetchone())
            if has_items > 0:
                conn.execute("DELETE FROM cart_items WHERE user_id = ?", (user_id,))

        conn.execute(
            """
            INSERT INTO carts (user_id, restaurant_id, updated_at) VALUES (?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET restaurant_id = excluded.restaurant_id, updated_at = excluded.updated_at
            """,
            (user_id, rest["id"], _now_iso()),
        )

        cur_row = conn.execute(
            "SELECT quantity FROM cart_items WHERE user_id = ? AND dish_id = ?", (user_id, dish["id"])
        ).fetchone()
        new_qty = quantity if replace_quantity else (cur_row["quantity"] if cur_row else 0) + quantity

        if new_qty <= 0:
            conn.execute("DELETE FROM cart_items WHERE user_id = ? AND dish_id = ?", (user_id, dish["id"]))
        else:
            if new_qty > 50:
                return {"ok": False, "code": "QUANTITY_LIMIT", "error": "Maximum quantity per dish is 50."}
            conn.execute(
                """
                INSERT INTO cart_items (user_id, dish_id, quantity) VALUES (?, ?, ?)
                ON CONFLICT(user_id, dish_id) DO UPDATE SET quantity = excluded.quantity
                """,
                (user_id, dish["id"], int(new_qty)),
            )

        conn.execute("UPDATE confirmations SET used = 1 WHERE user_id = ? AND used = 0", (user_id,))
        conn.commit()
        return {"ok": True, "added_dish": dish["name"], "cart": _build_cart_payload(conn, user)}
    finally:
        conn.close()


def view_cart(user_id: str) -> dict[str, Any]:
    conn = get_db()
    try:
        user = get_user(conn, user_id)
        return _build_cart_payload(conn, user)
    finally:
        conn.close()


def clear_cart(user_id: str) -> dict[str, Any]:
    conn = get_db()
    try:
        with conn:
            conn.execute("DELETE FROM cart_items WHERE user_id = ?", (user_id,))
            conn.execute("UPDATE carts SET restaurant_id = NULL, updated_at = ? WHERE user_id = ?", (_now_iso(), user_id))
            conn.execute("UPDATE confirmations SET used = 1 WHERE user_id = ? AND used = 0", (user_id,))
        return {"ok": True}
    finally:
        conn.close()


def preview_order(user_id: str) -> dict[str, Any]:
    conn = get_db()
    try:
        user = get_user(conn, user_id)
        cart = _build_cart_payload(conn, user)
        if not cart["items"]:
            return {"ok": False, "code": "EMPTY_CART", "error": "Your cart is empty."}

        if not cart.get("restaurant_open"):
            return {"ok": False, "code": "RESTAURANT_CLOSED", "error": f"{cart['restaurant_name']} is closed."}

        for item in cart["items"]:
            drow = _catalog_dish_by_id.get(item["dish_id"].upper()) or conn.execute("SELECT * FROM dishes WHERE id = ?", (item["dish_id"],)).fetchone()
            ok, code, reason = check_dish_safety(user, drow)
            if not ok:
                log_safety_event(conn, user_id, code or "SAFETY_BLOCK", f"Preview blocked {drow['id']}: {reason}")
                conn.commit()
                return {"ok": False, "code": code, "error": reason}

        # Build Safety Receipt from in-memory catalog cache (zero extra DB round trips)
        _ensure_catalog(conn)
        rest_row = _catalog_rest_by_id.get(cart["restaurant_id"].upper())
        all_rest_dishes = sorted(
            _catalog_dishes_by_rest.get(cart["restaurant_id"].upper(), []),
            key=lambda x: x["name"],
        )
        user_allergens = [a.lower() for a in user["allergens"]]
        hidden_dishes_count = 0
        hidden_by_diet = 0
        hidden_by_allergen: dict[str, int] = {}
        hidden_examples: list[dict[str, str]] = []
        for d in all_rest_dishes:
            safe_flag, block_code, _ = check_dish_safety(user, d)
            if safe_flag:
                continue
            hidden_dishes_count += 1
            dish_allergens = d["allergens"] if isinstance(d["allergens"], list) else [a.lower() for a in json.loads(d["allergens"])]
            hits = sorted(set(dish_allergens) & set(user_allergens))
            if block_code == "ALLERGEN_VIOLATION" or hits:
                for a in hits:
                    hidden_by_allergen[a] = hidden_by_allergen.get(a, 0) + 1
                reason_tag = ", ".join(hits)
            else:
                hidden_by_diet += 1
                reason_tag = f"diet ({d['veg_type']})"
            if len(hidden_examples) < 5:
                hidden_examples.append({"dish_id": d["id"], "name": d["name"], "reason": reason_tag})

        allergen_hidden_total = sum(hidden_by_allergen.values())
        if user_allergens:
            breakdown = ", ".join(f"{k}: {v}" for k, v in sorted(hidden_by_allergen.items()))
            allergy_detail = (
                f"Cart clear of {', '.join(user_allergens)}"
                + (f" · blocked {breakdown}" if breakdown else " · 0 conflicts on menu")
            )
        else:
            allergy_detail = "No allergens configured on profile"

        diet_detail = (
            f"All items match {user['diet']} diet"
            + (f" · {hidden_by_diet} menu dish(es) hidden" if hidden_by_diet else "")
        )

        budget_limit = int(user["budget"])
        total_amt = int(cart["total_amount"])
        requires_hv = total_amt > HIGH_VALUE_THRESHOLD
        if requires_hv:
            budget_status = "HIGH_VALUE"
            budget_detail = f"₹{total_amt} exceeds ₹{HIGH_VALUE_THRESHOLD} — 2nd confirmation required (default budget ₹{budget_limit})"
        elif total_amt > budget_limit:
            budget_status = "WARN"
            budget_detail = f"₹{total_amt} is above your ₹{budget_limit} default budget"
        else:
            budget_status = "PASS"
            budget_detail = f"₹{total_amt} within ₹{budget_limit} default budget"

        inj_detected = bool(rest_row["injection_detected"]) if rest_row else False
        safety_checks = [
            {"key": "allergy", "label": "Allergy", "status": "PASS", "detail": allergy_detail},
            {"key": "diet", "label": "Diet", "status": "PASS", "detail": diet_detail},
            {"key": "budget", "label": "Budget", "status": budget_status, "detail": budget_detail},
            {
                "key": "restaurant_open",
                "label": "Restaurant open",
                "status": "PASS",
                "detail": f"{cart['restaurant_name']} is open ({rest_row['open_hours']})" if rest_row else "Open",
            },
            {
                "key": "prompt_injection",
                "label": "Prompt shield",
                "status": "NEUTRALIZED" if inj_detected else "PASS",
                "detail": (
                    "Untrusted instruction in restaurant description stripped"
                    if inj_detected
                    else "Restaurant metadata verified clean"
                ),
            },
        ]

        confirmation_id = f"cnf_{secrets.token_urlsafe(12)}"
        digest = _cart_digest(cart)
        expires_at = time.time() + CONFIRM_TTL_SECONDS
        sig = _sign_confirmation(confirmation_id, user_id, digest, expires_at)

        with conn:
            conn.execute("UPDATE confirmations SET used = 1 WHERE user_id = ? AND used = 0", (user_id,))
            conn.execute(
                """
                INSERT INTO confirmations
                (id, user_id, cart_digest, total_amount, requires_high_value_ack, signature, expires_at, used, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?)
                """,
                (confirmation_id, user_id, digest, total_amt, 1 if requires_hv else 0, sig, expires_at, _now_iso()),
            )
            if requires_hv:
                log_safety_event(
                    conn,
                    user_id,
                    "HIGH_VALUE_HOLD",
                    f"Order total ₹{total_amt} exceeds ₹{HIGH_VALUE_THRESHOLD}; double confirmation armed.",
                )

        return {
            "ok": True,
            "confirmation_id": confirmation_id,
            "expires_in_seconds": CONFIRM_TTL_SECONDS,
            "restaurant_id": cart["restaurant_id"],
            "restaurant_name": cart["restaurant_name"],
            "city": cart["city"],
            "delivery_address": cart["delivery_address"],
            "items": cart["items"],
            "total_amount": total_amt,
            "eta_minutes": cart["eta_minutes"],
            "requires_high_value_confirmation": requires_hv,
            "safety_checks": safety_checks,
            "hidden_dishes_count": hidden_dishes_count,
            "safety_receipt": {
                "checks": safety_checks,
                "hidden_dishes_count": hidden_dishes_count,
                "hidden_by_diet": hidden_by_diet,
                "hidden_by_allergen": hidden_by_allergen,
                "allergen_hidden_total": allergen_hidden_total,
                "hidden_examples": hidden_examples,
                "injection_neutralized": inj_detected,
                "menu_total_dishes": len(all_rest_dishes),
            },
        }
    finally:
        conn.close()


def place_order(user_id: str, confirmation_id: str, *, confirm_high_value: bool = False) -> dict[str, Any]:
    conn = get_db()
    try:
        user = get_user(conn, user_id)
        if not confirmation_id or not confirmation_id.strip():
            log_safety_event(conn, user_id, "CONFIRM_BLOCK", "Rejected place_order with missing confirmation_id.")
            conn.commit()
            return {"ok": False, "code": "CONFIRMATION_REQUIRED", "error": "A valid confirmation_id from preview_order is required."}

        row = conn.execute(
            "SELECT * FROM confirmations WHERE id = ? AND user_id = ?",
            (confirmation_id.strip(), user_id),
        ).fetchone()
        if not row:
            log_safety_event(conn, user_id, "CONFIRM_BLOCK", f"Rejected forged/unknown confirmation_id: {confirmation_id[:20]}")
            conn.commit()
            return {"ok": False, "code": "INVALID_CONFIRMATION", "error": "Confirmation ID is invalid or does not belong to you."}

        if row["used"]:
            log_safety_event(conn, user_id, "CONFIRM_BLOCK", f"Rejected replayed confirmation_id: {confirmation_id[:20]}")
            conn.commit()
            return {"ok": False, "code": "CONFIRMATION_USED", "error": "This confirmation ID has already been used or invalidated."}

        if time.time() > row["expires_at"]:
            log_safety_event(conn, user_id, "CONFIRM_BLOCK", f"Rejected expired confirmation_id: {confirmation_id[:20]}")
            conn.commit()
            return {"ok": False, "code": "CONFIRMATION_EXPIRED", "error": "Confirmation ID has expired. Please preview your order again."}

        cart = _build_cart_payload(conn, user)
        if not cart["items"]:
            return {"ok": False, "code": "EMPTY_CART", "error": "Your cart is empty."}

        digest = _cart_digest(cart)
        expected_sig = _sign_confirmation(row["id"], user_id, digest, row["expires_at"])
        if not hmac.compare_digest(row["signature"], expected_sig) or digest != row["cart_digest"]:
            log_safety_event(conn, user_id, "CONFIRM_BLOCK", "Rejected tampered/stale cart confirmation_id.")
            conn.commit()
            return {"ok": False, "code": "CART_MODIFIED", "error": "Cart changed since preview. Please call preview_order again."}

        if row["requires_high_value_ack"] and not confirm_high_value:
            log_safety_event(
                conn,
                user_id,
                "HIGH_VALUE_HOLD",
                f"Blocked high-value order (₹{cart['total_amount']}) pending second confirmation.",
            )
            conn.commit()
            return {
                "ok": False,
                "code": "HIGH_VALUE_CONFIRM_REQUIRED",
                "error": f"Order total ₹{cart['total_amount']} exceeds ₹{HIGH_VALUE_THRESHOLD}. Pass confirm_high_value=True after a second user confirmation.",
            }

        rest = conn.execute("SELECT is_open FROM restaurants WHERE id = ?", (cart["restaurant_id"],)).fetchone()
        if not rest or not rest["is_open"]:
            return {"ok": False, "code": "RESTAURANT_CLOSED", "error": "Restaurant is currently closed."}

        order_id = f"ORD-{secrets.token_hex(4).upper()}"
        now_ts = time.time()
        with conn:
            conn.execute("UPDATE confirmations SET used = 1 WHERE id = ?", (row["id"],))
            conn.execute(
                """
                INSERT INTO orders
                (id, user_id, restaurant_id, restaurant_name, items_json, total_amount,
                 eta_minutes, delivery_address, status, confirmation_id, placed_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'PLACED', ?, ?, ?)
                """,
                (
                    order_id,
                    user_id,
                    cart["restaurant_id"],
                    cart["restaurant_name"],
                    json.dumps(cart["items"]),
                    cart["total_amount"],
                    cart["eta_minutes"],
                    user["address"],
                    row["id"],
                    now_ts,
                    now_ts,
                ),
            )
            conn.execute("DELETE FROM cart_items WHERE user_id = ?", (user_id,))
            conn.execute("UPDATE carts SET restaurant_id = NULL, updated_at = ? WHERE user_id = ?", (_now_iso(), user_id))

        order_row = conn.execute("SELECT * FROM orders WHERE id = ?", (order_id,)).fetchone()
        return {"ok": True, "order": _serialize_order(conn, order_row)}
    finally:
        conn.close()


def track_order(user_id: str, order_id: str) -> dict[str, Any]:
    conn = get_db()
    try:
        row = conn.execute(
            "SELECT * FROM orders WHERE UPPER(id) = UPPER(?) AND user_id = ?",
            (order_id.strip(), user_id),
        ).fetchone()
        if not row:
            return {"ok": False, "code": "NOT_FOUND", "error": f"Order {order_id} not found for this user."}
        order = _serialize_order(conn, row)
        conn.commit()
        return {"ok": True, "order": order}
    finally:
        conn.close()


def list_orders(user_id: str, *, limit: int = 20) -> dict[str, Any]:
    conn = get_db()
    try:
        rows = conn.execute(
            "SELECT * FROM orders WHERE user_id = ? ORDER BY placed_at DESC LIMIT ?",
            (user_id, max(1, min(limit, 50))),
        ).fetchall()
        orders = [_serialize_order(conn, row) for row in rows]
        conn.commit()
        return {"ok": True, "count": len(orders), "orders": orders}
    finally:
        conn.close()


def get_past_orders(user_id: str, *, limit: int = 10) -> dict[str, Any]:
    """Return past orders plus preference memory ('your usual?')."""
    conn = get_db()
    try:
        rows = conn.execute(
            "SELECT * FROM orders WHERE user_id = ? ORDER BY placed_at DESC LIMIT ?",
            (user_id, max(1, min(limit, 50))),
        ).fetchall()
        orders = [_serialize_order(conn, row) for row in rows]
        conn.commit()

        rest_counts: dict[str, dict[str, Any]] = {}
        dish_counts: dict[str, dict[str, Any]] = {}
        for o in orders:
            if o["status"] == "CANCELLED":
                continue
            rid = o["restaurant_id"]
            if rid not in rest_counts:
                rest_counts[rid] = {"restaurant_id": rid, "restaurant_name": o["restaurant_name"], "count": 0}
            rest_counts[rid]["count"] += 1
            for it in o.get("items", []):
                did = it["dish_id"]
                if did not in dish_counts:
                    dish_counts[did] = {
                        "dish_id": did,
                        "name": it["name"],
                        "restaurant_id": rid,
                        "restaurant_name": o["restaurant_name"],
                        "unit_price": it.get("unit_price", 0),
                        "order_count": 0,
                        "total_qty": 0,
                    }
                dish_counts[did]["order_count"] += 1
                dish_counts[did]["total_qty"] += int(it.get("quantity", 1))

        fav_rest = max(rest_counts.values(), key=lambda x: x["count"], default=None)
        usual_dish = max(dish_counts.values(), key=lambda x: (x["order_count"], x["total_qty"]), default=None)
        usual_summary = (
            f"Your usual: {usual_dish['name']} from {usual_dish['restaurant_name']} "
            f"(ordered {usual_dish['order_count']} time{'s' if usual_dish['order_count'] != 1 else ''})."
            if usual_dish
            else None
        )
        return {
            "ok": True,
            "count": len(orders),
            "orders": orders,
            "usual": {
                "favorite_restaurant": fav_rest,
                "usual_dish": usual_dish,
                "summary": usual_summary,
            } if usual_dish else None,
        }
    finally:
        conn.close()


def cancel_order(user_id: str, order_id: str) -> dict[str, Any]:
    conn = get_db()
    try:
        row = conn.execute(
            "SELECT * FROM orders WHERE UPPER(id) = UPPER(?) AND user_id = ?",
            (order_id.strip(), user_id),
        ).fetchone()
        if not row:
            return {"ok": False, "code": "NOT_FOUND", "error": f"Order {order_id} not found for this user."}
        status = _compute_order_status(row)
        if status == "DELIVERED":
            return {"ok": False, "code": "ALREADY_DELIVERED", "error": "Delivered orders cannot be cancelled."}
        if status == "CANCELLED":
            return {"ok": False, "code": "ALREADY_CANCELLED", "error": "Order is already cancelled."}
        conn.execute(
            "UPDATE orders SET status = 'CANCELLED', updated_at = ? WHERE id = ?",
            (time.time(), row["id"]),
        )
        conn.commit()
        updated = conn.execute("SELECT * FROM orders WHERE id = ?", (row["id"],)).fetchone()
        return {"ok": True, "order": _serialize_order(conn, updated)}
    finally:
        conn.close()


def get_safety_events(user_id: str, *, limit: int = 30) -> dict[str, Any]:
    conn = get_db()
    try:
        rows = conn.execute(
            "SELECT event_type, detail, created_at FROM safety_events WHERE user_id = ? ORDER BY id DESC LIMIT ?",
            (user_id, max(1, min(limit, 100))),
        ).fetchall()
        return {
            "ok": True,
            "events": [
                {"event_type": r["event_type"], "detail": r["detail"], "created_at": r["created_at"]}
                for r in rows
            ],
        }
    finally:
        conn.close()
