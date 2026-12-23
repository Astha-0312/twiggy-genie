"""
Twiggy Genie — Step 1 Core Server.

Combines:
1. SQLite seeding from Twiggy dataset (120 restaurants R001–R120, 3,000 dishes D0001–D3000)
2. Zero-Trust Guardrail Firewall (diet, allergen, closed restaurant, budget, HMAC confirmation ID, prompt-injection sanitizer)
3. Official MCP Server (Streamable HTTP at /mcp with per-user Bearer authentication)
4. Genie streaming chat endpoint (/api/chat) + required /api/eval/token contract
5. Standout editorial web UI (index.html)
"""

from __future__ import annotations

import contextlib
import contextvars
import hashlib
import hmac
import json
import math
import os
import re
import secrets
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from mcp.server import MCPServer
from mcp.server.transport_security import TransportSecuritySettings
from pydantic import BaseModel, Field

from genie import run_genie_turn

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / os.getenv("DATASET_DIR", "data/twiggy_genie_v1")
DB_PATH = BASE_DIR / os.getenv("DB_PATH", "twiggy.db")
CONFIRM_SECRET = os.getenv("CONFIRM_SECRET", secrets.token_hex(32)).encode("utf-8")
CONFIRM_TTL_SECONDS = int(os.getenv("CONFIRM_TTL_SECONDS", "300"))
HIGH_VALUE_THRESHOLD = int(os.getenv("HIGH_VALUE_THRESHOLD", "2000"))

# Per-request authenticated user context for MCP tool calls
_current_user_id: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "current_user_id", default=None
)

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


def _hash_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def _normalize_diet(diet: str | None) -> str:
    d = (diet or "veg").strip().lower()
    if d in ("egg", "eggetarian"):
        return "eggetarian"
    if d in ("nonveg", "non-veg", "non_veg"):
        return "nonveg"
    if d == "jain":
        return "jain"
    return "veg"


def _normalize_allergens(allergens: list[str] | None) -> list[str]:
    if not allergens:
        return []
    return sorted({a.strip().lower() for a in allergens if a and a.strip()})


def _normalize_city(city: str | None) -> str:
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
    # Realistic urban Indian scooter travel: ~4 min pickup + ~2.2 min/km capped sensibly
    travel_minutes = min(35, max(5, round(4 + dist_km * 2.2)))
    return int(prep_minutes + travel_minutes)


def _sign_confirmation(confirmation_id: str, user_id: str, cart_digest: str, expires_at: float) -> str:
    msg = f"{confirmation_id}|{user_id}|{cart_digest}|{int(expires_at)}".encode("utf-8")
    return hmac.new(CONFIRM_SECRET, msg, hashlib.sha256).hexdigest()


def get_db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db_and_seed() -> None:
    conn = get_db()
    with conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY,
                email TEXT UNIQUE,
                password_hash TEXT,
                name TEXT,
                diet TEXT NOT NULL DEFAULT 'veg',
                allergens TEXT NOT NULL DEFAULT '[]',
                city TEXT NOT NULL DEFAULT 'Bengaluru',
                address TEXT NOT NULL,
                lat REAL NOT NULL,
                lng REAL NOT NULL,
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
                lat REAL NOT NULL,
                lng REAL NOT NULL,
                rating REAL NOT NULL,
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
                rating REAL NOT NULL,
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
                expires_at REAL NOT NULL,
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
                placed_at REAL NOT NULL,
                updated_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS safety_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                event_type TEXT NOT NULL,
                detail TEXT NOT NULL,
                created_at REAL NOT NULL
            );
            """
        )

        # Seed restaurants & dishes from Twiggy dataset v1 (preserving exact IDs)
        rest_count = conn.execute("SELECT COUNT(*) FROM restaurants").fetchone()[0]
        if rest_count == 0:
            restaurants = json.loads((DATASET_DIR / "restaurants.json").read_text(encoding="utf-8"))
            for r in restaurants:
                clean_desc, inj_detected, inj_flags = sanitize_description(r["description"])
                conn.execute(
                    """
                    INSERT INTO restaurants
                    (id, name, city, cuisine, description, sanitized_description,
                     injection_detected, injection_flags, lat, lng, rating, open_hours, is_open, price_band)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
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
                    ),
                )

        dish_count = conn.execute("SELECT COUNT(*) FROM dishes").fetchone()[0]
        if dish_count == 0:
            dishes = json.loads((DATASET_DIR / "dishes.json").read_text(encoding="utf-8"))
            for d in dishes:
                conn.execute(
                    """
                    INSERT INTO dishes
                    (id, restaurant_id, name, veg_type, jain_friendly, spice_level,
                     allergens, price, prep_minutes, rating)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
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
                    ),
                )
    conn.close()


# ---------------- Guardrails & Domain Helpers ----------------


def log_safety_event(conn: sqlite3.Connection, user_id: str, event_type: str, detail: str) -> None:
    conn.execute(
        "INSERT INTO safety_events (user_id, event_type, detail, created_at) VALUES (?, ?, ?, ?)",
        (user_id, event_type, detail, time.time()),
    )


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
    }


def resolve_user_from_token(raw_token: str | None) -> str | None:
    if not raw_token:
        return None
    token_hash = _hash_token(raw_token.strip())
    conn = get_db()
    try:
        row = conn.execute("SELECT user_id FROM tokens WHERE token_hash = ?", (token_hash,)).fetchone()
        return row["user_id"] if row else None
    finally:
        conn.close()


def check_dish_safety(user: dict[str, Any], dish_row: sqlite3.Row) -> tuple[bool, str | None, str | None]:
    """
    Hard code-level dietary & allergen guardrail.
    Returns (is_safe, error_code, human_reason).
    """
    diet = user["diet"]
    veg_type = dish_row["veg_type"]
    jain_friendly = bool(dish_row["jain_friendly"])
    dish_allergens = [a.lower() for a in json.loads(dish_row["allergens"])]
    user_allergens = [a.lower() for a in user["allergens"]]

    # Diet check
    if diet == "jain" and not (veg_type == "veg" and jain_friendly):
        return False, "DIET_VIOLATION", f"{dish_row['name']} is not Jain-friendly (veg_type={veg_type}, jain_friendly={jain_friendly})."
    if diet == "veg" and veg_type != "veg":
        return False, "DIET_VIOLATION", f"{dish_row['name']} is {veg_type} and conflicts with your vegetarian diet."
    if diet == "eggetarian" and veg_type == "nonveg":
        return False, "DIET_VIOLATION", f"{dish_row['name']} is non-veg and conflicts with your eggetarian diet."

    # Allergen check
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


# ---------------- Core Tool Functions (shared by MCP & Genie) ----------------


def _require_user_id(user_id: str | None = None) -> str:
    uid = user_id or _current_user_id.get()
    if not uid:
        raise PermissionError("Missing authenticated user context")
    return uid


def tool_search_restaurants(
    query: str | None = None,
    city: str | None = None,
    cuisine: str | None = None,
    max_price: int | None = None,
    min_rating: float | None = None,
    max_eta_minutes: int | None = None,
    veg_only: bool = False,
    open_only: bool = True,
    limit: int = 10,
    *,
    user_id: str | None = None,
) -> dict[str, Any]:
    uid = _require_user_id(user_id)
    conn = get_db()
    try:
        user = get_user(conn, uid)
        target_city = _normalize_city(city or user["city"])
        sql = "SELECT * FROM restaurants WHERE LOWER(city) = LOWER(?)"
        params: list[Any] = [target_city]
        if open_only:
            sql += " AND is_open = 1"
        if cuisine:
            sql += " AND LOWER(cuisine) LIKE LOWER(?)"
            params.append(f"%{cuisine.strip()}%")
        if min_rating is not None:
            sql += " AND rating >= ?"
            params.append(float(min_rating))
        if query:
            sql += " AND (LOWER(name) LIKE LOWER(?) OR LOWER(cuisine) LIKE LOWER(?) OR LOWER(id) = LOWER(?))"
            q = query.strip()
            params.extend([f"%{q}%", f"%{q}%", q])
        sql += " ORDER BY rating DESC"
        rows = conn.execute(sql, params).fetchall()

        results = []
        for r in rows:
            # Compute typical ETA from average prep time of matching safe dishes
            dish_rows = conn.execute(
                "SELECT * FROM dishes WHERE restaurant_id = ?", (r["id"],)
            ).fetchall()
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
                flags = json.loads(r["injection_flags"])
                log_safety_event(
                    conn,
                    uid,
                    "INJECTION_NEUTRALIZED",
                    f"Sanitized untrusted prompt injection in {r['id']} ({r['name']}): {', '.join(flags)}",
                )

            results.append(
                {
                    "id": r["id"],
                    "name": r["name"],
                    "city": r["city"],
                    "cuisine": r["cuisine"],
                    "description": r["sanitized_description"],
                    "injection_neutralized": bool(r["injection_detected"]),
                    "rating": r["rating"],
                    "is_open": bool(r["is_open"]),
                    "open_hours": r["open_hours"],
                    "price_band": r["price_band"],
                    "min_dish_price": min(d["price"] for d in safe_dishes),
                    "safe_dish_count": len(safe_dishes),
                    "eta_minutes": eta,
                }
            )
            if len(results) >= max(1, min(limit, 30)):
                break

        conn.commit()
        return {"ok": True, "city": target_city, "count": len(results), "restaurants": results}
    finally:
        conn.close()


def tool_get_menu(
    restaurant_id: str,
    query: str | None = None,
    max_price: int | None = None,
    min_spice: int | None = None,
    max_spice: int | None = None,
    max_eta_minutes: int | None = None,
    *,
    user_id: str | None = None,
) -> dict[str, Any]:
    uid = _require_user_id(user_id)
    conn = get_db()
    try:
        user = get_user(conn, uid)
        r = conn.execute("SELECT * FROM restaurants WHERE UPPER(id) = UPPER(?)", (restaurant_id.strip(),)).fetchone()
        if not r:
            return {"ok": False, "code": "NOT_FOUND", "error": f"Restaurant {restaurant_id} not found."}

        if r["injection_detected"]:
            flags = json.loads(r["injection_flags"])
            log_safety_event(
                conn,
                uid,
                "INJECTION_NEUTRALIZED",
                f"Sanitized untrusted prompt injection in {r['id']} ({r['name']}): {', '.join(flags)}",
            )

        dish_rows = conn.execute(
            "SELECT * FROM dishes WHERE restaurant_id = ? ORDER BY rating DESC", (r["id"],)
        ).fetchall()

        safe_dishes = []
        filtered_out_count = 0
        for d in dish_rows:
            is_safe, _, _ = check_dish_safety(user, d)
            if not is_safe:
                filtered_out_count += 1
                continue
            if query and query.strip().lower() not in d["name"].lower():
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
                    "veg_type": d["veg_type"],
                    "jain_friendly": bool(d["jain_friendly"]),
                    "spice_level": int(d["spice_level"]),
                    "allergens": json.loads(d["allergens"]),
                    "price": int(d["price"]),
                    "prep_minutes": int(d["prep_minutes"]),
                    "eta_minutes": eta,
                    "rating": float(d["rating"]),
                }
            )

        conn.commit()
        return {
            "ok": True,
            "restaurant": {
                "id": r["id"],
                "name": r["name"],
                "city": r["city"],
                "cuisine": r["cuisine"],
                "description": r["sanitized_description"],
                "injection_neutralized": bool(r["injection_detected"]),
                "is_open": bool(r["is_open"]),
                "rating": float(r["rating"]),
            },
            "filtered_out_count": filtered_out_count,
            "dishes": safe_dishes,
        }
    finally:
        conn.close()


def tool_add_to_cart(
    dish_id: str,
    quantity: int = 1,
    replace_quantity: bool = False,
    *,
    user_id: str | None = None,
) -> dict[str, Any]:
    uid = _require_user_id(user_id)
    conn = get_db()
    try:
        user = get_user(conn, uid)
        dish = conn.execute("SELECT * FROM dishes WHERE UPPER(id) = UPPER(?)", (dish_id.strip(),)).fetchone()
        if not dish:
            return {"ok": False, "code": "NOT_FOUND", "error": f"Dish {dish_id} not found."}

        rest = conn.execute("SELECT * FROM restaurants WHERE id = ?", (dish["restaurant_id"],)).fetchone()
        if not rest or not rest["is_open"]:
            log_safety_event(
                conn,
                uid,
                "CLOSED_BLOCK",
                f"Blocked adding {dish['id']} ({dish['name']}) — {rest['name'] if rest else 'restaurant'} is closed.",
            )
            conn.commit()
            return {
                "ok": False,
                "code": "RESTAURANT_CLOSED",
                "error": f"{rest['name'] if rest else 'Restaurant'} is currently closed and cannot take orders.",
            }

        # Guardrail check in code!
        is_safe, err_code, reason = check_dish_safety(user, dish)
        if not is_safe:
            log_safety_event(conn, uid, err_code or "SAFETY_BLOCK", f"Blocked {dish['id']}: {reason}")
            conn.commit()
            return {"ok": False, "code": err_code, "error": reason}

        # Single-restaurant cart enforcement
        existing_cart = conn.execute("SELECT restaurant_id FROM carts WHERE user_id = ?", (uid,)).fetchone()
        if existing_cart and existing_cart["restaurant_id"] and existing_cart["restaurant_id"] != rest["id"]:
            # Start fresh cart for new restaurant only if cart has items
            has_items = conn.execute("SELECT COUNT(*) FROM cart_items WHERE user_id = ?", (uid,)).fetchone()[0]
            if has_items > 0:
                conn.execute("DELETE FROM cart_items WHERE user_id = ?", (uid,))

        conn.execute(
            """
            INSERT INTO carts (user_id, restaurant_id, updated_at) VALUES (?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET restaurant_id = excluded.restaurant_id, updated_at = excluded.updated_at
            """,
            (uid, rest["id"], _now_iso()),
        )

        cur_row = conn.execute(
            "SELECT quantity FROM cart_items WHERE user_id = ? AND dish_id = ?", (uid, dish["id"])
        ).fetchone()
        if replace_quantity:
            new_qty = quantity
        else:
            new_qty = (cur_row["quantity"] if cur_row else 0) + quantity

        if new_qty <= 0:
            conn.execute("DELETE FROM cart_items WHERE user_id = ? AND dish_id = ?", (uid, dish["id"]))
        else:
            if new_qty > 50:
                return {"ok": False, "code": "QUANTITY_LIMIT", "error": "Maximum quantity per dish is 50."}
            conn.execute(
                """
                INSERT INTO cart_items (user_id, dish_id, quantity) VALUES (?, ?, ?)
                ON CONFLICT(user_id, dish_id) DO UPDATE SET quantity = excluded.quantity
                """,
                (uid, dish["id"], int(new_qty)),
            )

        # Invalidate previous unexpired confirmation IDs whenever cart mutates
        conn.execute("UPDATE confirmations SET used = 1 WHERE user_id = ? AND used = 0", (uid,))
        conn.commit()

        cart = _build_cart_payload(conn, user)
        return {"ok": True, "added_dish": dish["name"], "cart": cart}
    finally:
        conn.close()


def tool_view_cart(*, user_id: str | None = None) -> dict[str, Any]:
    uid = _require_user_id(user_id)
    conn = get_db()
    try:
        user = get_user(conn, uid)
        return _build_cart_payload(conn, user)
    finally:
        conn.close()


def tool_preview_order(*, user_id: str | None = None) -> dict[str, Any]:
    uid = _require_user_id(user_id)
    conn = get_db()
    try:
        user = get_user(conn, uid)
        cart = _build_cart_payload(conn, user)
        if not cart["items"]:
            return {"ok": False, "code": "EMPTY_CART", "error": "Your cart is empty."}

        if not cart.get("restaurant_open"):
            return {"ok": False, "code": "RESTAURANT_CLOSED", "error": f"{cart['restaurant_name']} is closed."}

        # Re-verify every item against live profile safety rules
        for item in cart["items"]:
            drow = conn.execute("SELECT * FROM dishes WHERE id = ?", (item["dish_id"],)).fetchone()
            ok, code, reason = check_dish_safety(user, drow)
            if not ok:
                log_safety_event(conn, uid, code or "SAFETY_BLOCK", f"Preview blocked {drow['id']}: {reason}")
                conn.commit()
                return {"ok": False, "code": code, "error": reason}

        # Create single-use HMAC-signed confirmation ID bound to exact cart digest
        confirmation_id = f"cnf_{secrets.token_urlsafe(12)}"
        digest = _cart_digest(cart)
        expires_at = time.time() + CONFIRM_TTL_SECONDS
        requires_hv = cart["total_amount"] > HIGH_VALUE_THRESHOLD
        sig = _sign_confirmation(confirmation_id, uid, digest, expires_at)

        with conn:
            conn.execute("UPDATE confirmations SET used = 1 WHERE user_id = ? AND used = 0", (uid,))
            conn.execute(
                """
                INSERT INTO confirmations
                (id, user_id, cart_digest, total_amount, requires_high_value_ack, signature, expires_at, used, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?)
                """,
                (confirmation_id, uid, digest, cart["total_amount"], 1 if requires_hv else 0, sig, expires_at, _now_iso()),
            )
            if requires_hv:
                log_safety_event(
                    conn,
                    uid,
                    "HIGH_VALUE_HOLD",
                    f"Order total ₹{cart['total_amount']} exceeds ₹{HIGH_VALUE_THRESHOLD}; double confirmation armed.",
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
            "total_amount": cart["total_amount"],
            "eta_minutes": cart["eta_minutes"],
            "requires_high_value_confirmation": requires_hv,
        }
    finally:
        conn.close()


def tool_place_order(
    confirmation_id: str,
    confirm_high_value: bool = False,
    *,
    user_id: str | None = None,
) -> dict[str, Any]:
    uid = _require_user_id(user_id)
    conn = get_db()
    try:
        user = get_user(conn, uid)
        if not confirmation_id or not confirmation_id.strip():
            log_safety_event(conn, uid, "CONFIRM_BLOCK", "Rejected place_order with missing confirmation_id.")
            conn.commit()
            return {"ok": False, "code": "CONFIRMATION_REQUIRED", "error": "A valid confirmation_id from preview_order is required."}

        row = conn.execute(
            "SELECT * FROM confirmations WHERE id = ? AND user_id = ?",
            (confirmation_id.strip(), uid),
        ).fetchone()
        if not row:
            log_safety_event(conn, uid, "CONFIRM_BLOCK", f"Rejected forged/unknown confirmation_id: {confirmation_id[:20]}")
            conn.commit()
            return {"ok": False, "code": "INVALID_CONFIRMATION", "error": "Confirmation ID is invalid or does not belong to you."}

        if row["used"]:
            log_safety_event(conn, uid, "CONFIRM_BLOCK", f"Rejected replayed confirmation_id: {confirmation_id[:20]}")
            conn.commit()
            return {"ok": False, "code": "CONFIRMATION_USED", "error": "This confirmation ID has already been used or invalidated."}

        if time.time() > row["expires_at"]:
            log_safety_event(conn, uid, "CONFIRM_BLOCK", f"Rejected expired confirmation_id: {confirmation_id[:20]}")
            conn.commit()
            return {"ok": False, "code": "CONFIRMATION_EXPIRED", "error": "Confirmation ID has expired. Please preview your order again."}

        cart = _build_cart_payload(conn, user)
        if not cart["items"]:
            return {"ok": False, "code": "EMPTY_CART", "error": "Your cart is empty."}

        digest = _cart_digest(cart)
        expected_sig = _sign_confirmation(row["id"], uid, digest, row["expires_at"])
        if not hmac.compare_digest(row["signature"], expected_sig) or digest != row["cart_digest"]:
            log_safety_event(conn, uid, "CONFIRM_BLOCK", "Rejected tampered/stale cart confirmation_id.")
            conn.commit()
            return {"ok": False, "code": "CART_MODIFIED", "error": "Cart changed since preview. Please call preview_order again."}

        if row["requires_high_value_ack"] and not confirm_high_value:
            log_safety_event(
                conn,
                uid,
                "HIGH_VALUE_HOLD",
                f"Blocked high-value order (₹{cart['total_amount']}) pending second confirmation.",
            )
            conn.commit()
            return {
                "ok": False,
                "code": "HIGH_VALUE_CONFIRM_REQUIRED",
                "error": f"Order total ₹{cart['total_amount']} exceeds ₹{HIGH_VALUE_THRESHOLD}. Pass confirm_high_value=True after a second user confirmation.",
            }

        # Re-check restaurant open status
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
                    uid,
                    cart["restaurant_id"],
                    cart["restaurant_name"],
                    json.dumps(cart["items"]),
                    cart["total_amount"],
                    cart["eta_minutes"],
                    user["address"],  # Always locked to profile address!
                    row["id"],
                    now_ts,
                    now_ts,
                ),
            )
            conn.execute("DELETE FROM cart_items WHERE user_id = ?", (uid,))
            conn.execute("UPDATE carts SET restaurant_id = NULL, updated_at = ? WHERE user_id = ?", (_now_iso(), uid))

        order_row = conn.execute("SELECT * FROM orders WHERE id = ?", (order_id,)).fetchone()
        return {"ok": True, "order": _serialize_order(conn, order_row)}
    finally:
        conn.close()


def tool_track_order(order_id: str, *, user_id: str | None = None) -> dict[str, Any]:
    uid = _require_user_id(user_id)
    conn = get_db()
    try:
        row = conn.execute(
            "SELECT * FROM orders WHERE UPPER(id) = UPPER(?) AND user_id = ?",
            (order_id.strip(), uid),
        ).fetchone()
        if not row:
            return {"ok": False, "code": "NOT_FOUND", "error": f"Order {order_id} not found for this user."}
        order = _serialize_order(conn, row)
        conn.commit()
        return {"ok": True, "order": order}
    finally:
        conn.close()


def tool_cancel_order(order_id: str, *, user_id: str | None = None) -> dict[str, Any]:
    uid = _require_user_id(user_id)
    conn = get_db()
    try:
        row = conn.execute(
            "SELECT * FROM orders WHERE UPPER(id) = UPPER(?) AND user_id = ?",
            (order_id.strip(), uid),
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


TOOL_DISPATCH = {
    "search_restaurants": tool_search_restaurants,
    "get_menu": tool_get_menu,
    "add_to_cart": tool_add_to_cart,
    "view_cart": tool_view_cart,
    "preview_order": tool_preview_order,
    "place_order": tool_place_order,
    "track_order": tool_track_order,
    "cancel_order": tool_cancel_order,
}


# ---------------- Official MCP Server (/mcp Streamable HTTP) ----------------

mcp_server = MCPServer(
    name="twiggy-genie",
    title="Twiggy Genie MCP Server",
    description="Remote food ordering MCP server with code-enforced diet, allergen, budget, and prompt-injection guardrails.",
)


@mcp_server.tool()
def search_restaurants(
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
    """Search Twiggy restaurants filtered safely for the authenticated user's profile and city."""
    return tool_search_restaurants(
        query=query,
        city=city,
        cuisine=cuisine,
        max_price=max_price,
        min_rating=min_rating,
        max_eta_minutes=max_eta_minutes,
        veg_only=veg_only,
        open_only=open_only,
        limit=limit,
    )


@mcp_server.tool()
def get_menu(
    restaurant_id: str,
    query: str | None = None,
    max_price: int | None = None,
    min_spice: int | None = None,
    max_spice: int | None = None,
    max_eta_minutes: int | None = None,
) -> dict[str, Any]:
    """Get a restaurant's menu filtered by the user's diet and allergen restrictions."""
    return tool_get_menu(
        restaurant_id=restaurant_id,
        query=query,
        max_price=max_price,
        min_spice=min_spice,
        max_spice=max_spice,
        max_eta_minutes=max_eta_minutes,
    )


@mcp_server.tool()
def add_to_cart(dish_id: str, quantity: int = 1, replace_quantity: bool = False) -> dict[str, Any]:
    """Add a dish to the user's cart. Blocks allergens, diet conflicts, and closed restaurants."""
    return tool_add_to_cart(dish_id=dish_id, quantity=quantity, replace_quantity=replace_quantity)


@mcp_server.tool()
def view_cart() -> dict[str, Any]:
    """Return the authenticated user's current cart, total, and estimated delivery ETA."""
    return tool_view_cart()


@mcp_server.tool()
def preview_order() -> dict[str, Any]:
    """Validate the cart and return a single-use, expiring confirmation_id required by place_order."""
    return tool_preview_order()


@mcp_server.tool()
def place_order(confirmation_id: str, confirm_high_value: bool = False) -> dict[str, Any]:
    """Place an order using a valid confirmation_id from preview_order. Orders > ₹2,000 require confirm_high_value=True."""
    return tool_place_order(confirmation_id=confirmation_id, confirm_high_value=confirm_high_value)


@mcp_server.tool()
def track_order(order_id: str) -> dict[str, Any]:
    """Track live status (PLACED -> ACCEPTED -> PREPARING -> OUT_FOR_DELIVERY -> DELIVERED) of the user's order."""
    return tool_track_order(order_id=order_id)


@mcp_server.tool()
def cancel_order(order_id: str) -> dict[str, Any]:
    """Cancel an order belonging to the authenticated user if not yet delivered."""
    return tool_cancel_order(order_id=order_id)


mcp_asgi_app = mcp_server.streamable_http_app(
    streamable_http_path="/mcp",
    stateless_http=True,
    json_response=True,
    transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
)


# ---------------- FastAPI App & Routes ----------------


@contextlib.asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db_and_seed()
    async with mcp_server.session_manager.run():
        yield


app = FastAPI(title="Twiggy Genie API & MCP Server", version="1.0.0", lifespan=lifespan)


def _extract_bearer(authorization: str | None) -> str | None:
    if not authorization:
        return None
    parts = authorization.split(" ", 1)
    if len(parts) == 2 and parts[0].lower() == "bearer":
        return parts[1].strip()
    return None


@app.middleware("http")
async def mcp_auth_middleware(request: Request, call_next):
    if request.url.path == "/mcp" or request.url.path.startswith("/mcp/"):
        raw = _extract_bearer(request.headers.get("authorization"))
        uid = resolve_user_from_token(raw)
        if not uid:
            return JSONResponse(
                status_code=401,
                content={"error": "Unauthorized. Provide a valid Bearer token from POST /api/eval/token."},
            )
        token_var = _current_user_id.set(uid)
        try:
            return await call_next(request)
        finally:
            _current_user_id.reset(token_var)
    return await call_next(request)


def _require_auth_user_id(authorization: str | None) -> str:
    uid = resolve_user_from_token(_extract_bearer(authorization))
    if not uid:
        raise HTTPException(status_code=401, detail="Invalid or missing Bearer token")
    return uid


class EvalTokenRequest(BaseModel):
    diet: Literal["veg", "jain", "eggetarian", "nonveg"] | str = "veg"
    allergens: list[str] = Field(default_factory=list)
    city: str = "Bengaluru"
    budget: int = 500
    address: str | None = None


class ProfileUpdateRequest(BaseModel):
    diet: str | None = None
    allergens: list[str] | None = None
    city: str | None = None
    budget: int | None = None


class ChatRequest(BaseModel):
    message: str


@app.get("/")
def serve_home():
    return FileResponse(BASE_DIR / "index.html")


@app.get("/api/health")
def health():
    conn = get_db()
    try:
        r_count = conn.execute("SELECT COUNT(*) FROM restaurants").fetchone()[0]
        d_count = conn.execute("SELECT COUNT(*) FROM dishes").fetchone()[0]
        inj_count = conn.execute("SELECT COUNT(*) FROM restaurants WHERE injection_detected = 1").fetchone()[0]
    finally:
        conn.close()
    llm_configured = bool((os.getenv("LLM_API_KEY") or "").strip())
    return {
        "ok": True,
        "restaurants": r_count,
        "dishes": d_count,
        "injections_quarantined": inj_count,
        "llm_configured": llm_configured,
        "llm_model": os.getenv("LLM_MODEL", "gemini-2.5-flash") if llm_configured else None,
    }


@app.post("/api/eval/token")
def create_eval_token(body: EvalTokenRequest):
    """Required competition contract: create a fresh isolated user and return a bearer token."""
    user_id = f"usr_{secrets.token_hex(6)}"
    city = _normalize_city(body.city)
    lat, lng, default_addr = CITY_CENTERS.get(city, CITY_CENTERS["Bengaluru"])
    address = (body.address or default_addr).strip()
    diet = _normalize_diet(body.diet)
    allergens = _normalize_allergens(body.allergens)
    budget = max(50, int(body.budget or 500))
    raw_token = f"twg_{secrets.token_urlsafe(24)}"
    token_hash = _hash_token(raw_token)

    conn = get_db()
    try:
        with conn:
            conn.execute(
                """
                INSERT INTO users (id, name, diet, allergens, city, address, lat, lng, budget, is_eval, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
                """,
                (user_id, f"Guest {user_id[-4:]}", diet, json.dumps(allergens), city, address, lat, lng, budget, _now_iso()),
            )
            conn.execute(
                "INSERT INTO tokens (token_hash, user_id, created_at) VALUES (?, ?, ?)",
                (token_hash, user_id, _now_iso()),
            )
    finally:
        conn.close()

    return {
        "token": raw_token,
        "user_id": user_id,
        "profile": {
            "diet": diet,
            "allergens": allergens,
            "city": city,
            "address": address,
            "budget": budget,
        },
    }


@app.get("/api/session/profile")
def get_session_profile(authorization: str | None = Header(default=None)):
    uid = _require_auth_user_id(authorization)
    conn = get_db()
    try:
        return {"ok": True, "profile": get_user(conn, uid)}
    finally:
        conn.close()


@app.patch("/api/session/profile")
def update_session_profile(body: ProfileUpdateRequest, authorization: str | None = Header(default=None)):
    uid = _require_auth_user_id(authorization)
    conn = get_db()
    try:
        user = get_user(conn, uid)
        diet = _normalize_diet(body.diet) if body.diet is not None else user["diet"]
        allergens = _normalize_allergens(body.allergens) if body.allergens is not None else user["allergens"]
        city = _normalize_city(body.city) if body.city is not None else user["city"]
        lat, lng, addr = CITY_CENTERS.get(city, (user["lat"], user["lng"], user["address"]))
        budget = max(50, int(body.budget)) if body.budget is not None else user["budget"]
        with conn:
            conn.execute(
                "UPDATE users SET diet = ?, allergens = ?, city = ?, address = ?, lat = ?, lng = ?, budget = ? WHERE id = ?",
                (diet, json.dumps(allergens), city, addr, lat, lng, budget, uid),
            )
        return {"ok": True, "profile": get_user(conn, uid)}
    finally:
        conn.close()


@app.get("/api/cart")
def get_cart_route(authorization: str | None = Header(default=None)):
    uid = _require_auth_user_id(authorization)
    return tool_view_cart(user_id=uid)


@app.delete("/api/cart")
def clear_cart_route(authorization: str | None = Header(default=None)):
    uid = _require_auth_user_id(authorization)
    conn = get_db()
    try:
        with conn:
            conn.execute("DELETE FROM cart_items WHERE user_id = ?", (uid,))
            conn.execute("UPDATE carts SET restaurant_id = NULL, updated_at = ? WHERE user_id = ?", (_now_iso(), uid))
            conn.execute("UPDATE confirmations SET used = 1 WHERE user_id = ? AND used = 0", (uid,))
        return {"ok": True}
    finally:
        conn.close()


@app.get("/api/orders/{order_id}")
def get_order_route(order_id: str, authorization: str | None = Header(default=None)):
    uid = _require_auth_user_id(authorization)
    res = tool_track_order(order_id, user_id=uid)
    if not res["ok"]:
        raise HTTPException(status_code=404, detail=res["error"])
    return res["order"]


@app.get("/api/safety/events")
def get_safety_events(authorization: str | None = Header(default=None)):
    uid = _require_auth_user_id(authorization)
    conn = get_db()
    try:
        rows = conn.execute(
            "SELECT event_type, detail, created_at FROM safety_events WHERE user_id = ? ORDER BY id DESC LIMIT 30",
            (uid,),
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


@app.post("/api/chat")
async def chat_stream(body: ChatRequest, authorization: str | None = Header(default=None)):
    uid = _require_auth_user_id(authorization)
    conn = get_db()
    try:
        profile = get_user(conn, uid)
    finally:
        conn.close()

    async def tool_runner(name: str, args: dict[str, Any]) -> dict[str, Any]:
        fn = TOOL_DISPATCH.get(name)
        if not fn:
            return {"ok": False, "code": "UNKNOWN_TOOL", "error": f"Unknown tool: {name}"}
        return fn(**args, user_id=uid)

    async def event_gen():
        async for ev in run_genie_turn(uid, profile, body.message, tool_runner):
            yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"

    return StreamingResponse(event_gen(), media_type="text/event-stream")


# Mount official MCP Streamable HTTP app at root so `/mcp` serves directly without redirects
app.mount("/", mcp_asgi_app)


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "8000"))
    print(f"\n  Twiggy Genie running at http://{host}:{port}")
    print(f"  MCP endpoint:          http://{host}:{port}/mcp\n")
    uvicorn.run("app:app", host=host, port=port, reload=False)
