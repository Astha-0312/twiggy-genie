"""
Twiggy Genie — FastAPI REST API, Official MCP Server (/mcp), and Genie Chat.

All domain logic (dataset seeding, password/token auth, diet/allergen/closed
guardrails, prompt-injection sanitization, carts, orders) lives in commerce.py.
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import contextvars
import json
import os
import time
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from mcp.server import MCPServer
from mcp.server.transport_security import TransportSecuritySettings
from pydantic import BaseModel, Field

import commerce
from genie import CONVERSATIONS, PENDING_CONFIRM, run_genie_turn

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

# Per-request authenticated user context for MCP tool calls
_current_user_id: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "current_user_id", default=None
)


def _require_mcp_user_id() -> str:
    uid = _current_user_id.get()
    if not uid:
        raise PermissionError("Missing authenticated user context")
    return uid


def _extract_bearer(authorization: str | None) -> str | None:
    if not authorization:
        return None
    parts = authorization.split(" ", 1)
    if len(parts) == 2 and parts[0].lower() == "bearer":
        return parts[1].strip()
    return None


def _require_auth_user_id(authorization: str | None) -> str:
    uid = commerce.resolve_user_from_token(_extract_bearer(authorization))
    if not uid:
        raise HTTPException(status_code=401, detail="Invalid or missing Bearer token")
    return uid


# ---------------- Tool Dispatcher (shared by MCP & Genie) ----------------


def _dispatch_tool(user_id: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
    if name == "search_restaurants":
        return commerce.search_restaurants(user_id, **args)
    if name == "get_menu":
        return commerce.get_menu(user_id, **args)
    if name == "add_to_cart":
        return commerce.add_to_cart(user_id, **args)
    if name == "view_cart":
        return commerce.view_cart(user_id)
    if name == "preview_order":
        return commerce.preview_order(user_id)
    if name == "place_order":
        return commerce.place_order(user_id, **args)
    if name == "track_order":
        return commerce.track_order(user_id, **args)
    if name == "cancel_order":
        return commerce.cancel_order(user_id, **args)
    if name == "get_past_orders":
        return commerce.get_past_orders(user_id, **args)
    return {"ok": False, "code": "UNKNOWN_TOOL", "error": f"Unknown tool: {name}"}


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
    return commerce.search_restaurants(
        _require_mcp_user_id(),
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
    veg_only: bool = False,
) -> dict[str, Any]:
    """Get a restaurant's menu filtered by the user's diet and allergen restrictions."""
    return commerce.get_menu(
        _require_mcp_user_id(),
        restaurant_id,
        query=query,
        max_price=max_price,
        min_spice=min_spice,
        max_spice=max_spice,
        max_eta_minutes=max_eta_minutes,
        veg_only=veg_only,
    )


@mcp_server.tool()
def add_to_cart(dish_id: str, quantity: int = 1, replace_quantity: bool = False) -> dict[str, Any]:
    """Add a dish to the user's cart. Blocks allergens, diet conflicts, and closed restaurants."""
    return commerce.add_to_cart(
        _require_mcp_user_id(),
        dish_id,
        quantity=quantity,
        replace_quantity=replace_quantity,
    )


@mcp_server.tool()
def view_cart() -> dict[str, Any]:
    """Return the authenticated user's current cart, total, and estimated delivery ETA."""
    return commerce.view_cart(_require_mcp_user_id())


@mcp_server.tool()
def preview_order() -> dict[str, Any]:
    """Validate the cart and return a single-use, expiring confirmation_id required by place_order."""
    return commerce.preview_order(_require_mcp_user_id())


@mcp_server.tool()
def place_order(confirmation_id: str, confirm_high_value: bool = False) -> dict[str, Any]:
    """Place an order using a valid confirmation_id from preview_order. Orders > ₹2,000 require confirm_high_value=True."""
    return commerce.place_order(
        _require_mcp_user_id(),
        confirmation_id,
        confirm_high_value=confirm_high_value,
    )


@mcp_server.tool()
def track_order(order_id: str) -> dict[str, Any]:
    """Track live status (PLACED -> ACCEPTED -> PREPARING -> OUT_FOR_DELIVERY -> DELIVERED) of the user's order."""
    return commerce.track_order(_require_mcp_user_id(), order_id)


@mcp_server.tool()
def cancel_order(order_id: str) -> dict[str, Any]:
    """Cancel an order belonging to the authenticated user if not yet delivered."""
    return commerce.cancel_order(_require_mcp_user_id(), order_id)


@mcp_server.tool()
def get_past_orders(limit: int = 10) -> dict[str, Any]:
    """Get the user's past orders plus favorite restaurant and 'your usual' dish preference memory."""
    return commerce.get_past_orders(_require_mcp_user_id(), limit=limit)


mcp_asgi_app = mcp_server.streamable_http_app(
    streamable_http_path="/mcp",
    stateless_http=True,
    json_response=True,
    transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
)


# ---------------- FastAPI App & Lifespan ----------------


@contextlib.asynccontextmanager
async def lifespan(_app: FastAPI):
    commerce.init_db_and_seed()
    async with mcp_server.session_manager.run():
        yield


app = FastAPI(title="Twiggy Genie API & MCP Server", version="1.1.0", lifespan=lifespan)
app.add_middleware(GZipMiddleware, minimum_size=500)


@app.middleware("http")
async def mcp_auth_middleware(request: Request, call_next):
    path = request.url.path
    if path == "/mcp" or path.startswith("/mcp/"):
        uid = commerce.resolve_user_from_token(_extract_bearer(request.headers.get("authorization")))
        if not uid:
            return JSONResponse(
                status_code=401,
                content={"error": "Unauthorized. Provide a valid Bearer token from /api/login, /api/signup, or /api/eval/token."},
            )
        token_var = _current_user_id.set(uid)
        try:
            return await call_next(request)
        finally:
            _current_user_id.reset(token_var)
    response = await call_next(request)
    if path.startswith("/static/"):
        response.headers["Cache-Control"] = "public, max-age=86400"
    elif path in ("/", "/break", "/break.html") or path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
    return response


# ---------------- Request Models ----------------


class EvalTokenRequest(BaseModel):
    diet: Literal["veg", "jain", "eggetarian", "nonveg"] | str = "veg"
    allergens: list[str] = Field(default_factory=list)
    city: str = "Bengaluru"
    budget: int = 500
    address: str | None = None


class SignupRequest(BaseModel):
    name: str | None = None
    email: str
    password: str
    diet: str = "veg"
    allergens: list[str] = Field(default_factory=list)
    city: str = "Bengaluru"
    address: str | None = None
    budget: int = 500


class LoginRequest(BaseModel):
    email: str
    password: str


class ProfileUpdateRequest(BaseModel):
    name: str | None = None
    diet: str | None = None
    allergens: list[str] | None = None
    city: str | None = None
    budget: int | None = None
    address: str | None = None


class CartAddRequest(BaseModel):
    dish_id: str
    quantity: int = 1
    replace_quantity: bool = False


class PlaceOrderRequest(BaseModel):
    confirmation_id: str
    confirm_high_value: bool = False


class ChatRequest(BaseModel):
    message: str


# ---------------- Pages & Health ----------------


@app.get("/")
def serve_home():
    return FileResponse(BASE_DIR / "index.html")


@app.get("/break")
@app.get("/break.html")
def serve_break_page():
    return FileResponse(BASE_DIR / "break.html")


@app.get("/api/health")
def health():
    stats = commerce.get_health_stats()
    llm_configured = bool((os.getenv("LLM_API_KEY") or "").strip())
    return {
        "ok": True,
        **stats,
        "llm_configured": llm_configured,
        "llm_model": os.getenv("LLM_MODEL", "gemini-3.5-flash-lite") if llm_configured else None,
    }


# ---------------- Auth & Profile ----------------


@app.post("/api/eval/token")
def create_eval_token(body: EvalTokenRequest):
    """Required competition contract: create a fresh isolated user and return a bearer token."""
    return commerce.create_eval_user(
        diet=body.diet,
        allergens=body.allergens,
        city=body.city,
        budget=body.budget,
        address=body.address,
    )


@app.post("/api/signup")
def signup_route(body: SignupRequest):
    res = commerce.signup_user(
        email=body.email,
        password=body.password,
        name=body.name,
        diet=body.diet,
        allergens=body.allergens,
        city=body.city,
        address=body.address,
        budget=body.budget,
    )
    if not res["ok"]:
        status = 409 if res.get("code") == "EMAIL_EXISTS" else 400
        raise HTTPException(status_code=status, detail=res["error"])
    return res


@app.post("/api/login")
def login_route(body: LoginRequest):
    res = commerce.login_user(email=body.email, password=body.password)
    if not res["ok"]:
        raise HTTPException(status_code=401, detail=res["error"])
    return res


@app.post("/api/logout")
def logout_route(authorization: str | None = Header(default=None)):
    raw = _extract_bearer(authorization)
    uid = commerce.resolve_user_from_token(raw)
    if uid:
        CONVERSATIONS.pop(uid, None)
        PENDING_CONFIRM.pop(uid, None)
    commerce.revoke_token(raw)
    return {"ok": True}


@app.get("/api/session/profile")
def get_session_profile(authorization: str | None = Header(default=None)):
    uid = _require_auth_user_id(authorization)
    return {"ok": True, "profile": commerce.get_user_profile(uid)}


@app.patch("/api/session/profile")
def update_session_profile(body: ProfileUpdateRequest, authorization: str | None = Header(default=None)):
    uid = _require_auth_user_id(authorization)
    profile = commerce.update_user_profile(
        uid,
        name=body.name,
        diet=body.diet,
        allergens=body.allergens,
        city=body.city,
        budget=body.budget,
        address=body.address,
    )
    return {"ok": True, "profile": profile}


# ---------------- Commerce REST API ----------------


@app.get("/api/restaurants")
def list_restaurants_route(
    query: str | None = Query(default=None),
    city: str | None = Query(default=None),
    cuisine: str | None = Query(default=None),
    max_price: int | None = Query(default=None),
    min_rating: float | None = Query(default=None),
    max_eta_minutes: int | None = Query(default=None),
    veg_only: bool = Query(default=False),
    open_only: bool = Query(default=True),
    limit: int = Query(default=10, ge=1, le=30),
    authorization: str | None = Header(default=None),
):
    uid = _require_auth_user_id(authorization)
    return commerce.search_restaurants(
        uid,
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


@app.get("/api/restaurants/{restaurant_id}/menu")
def get_restaurant_menu_route(
    restaurant_id: str,
    query: str | None = Query(default=None),
    max_price: int | None = Query(default=None),
    min_spice: int | None = Query(default=None),
    max_spice: int | None = Query(default=None),
    max_eta_minutes: int | None = Query(default=None),
    veg_only: bool = Query(default=False),
    authorization: str | None = Header(default=None),
):
    uid = _require_auth_user_id(authorization)
    res = commerce.get_menu(
        uid,
        restaurant_id,
        query=query,
        max_price=max_price,
        min_spice=min_spice,
        max_spice=max_spice,
        max_eta_minutes=max_eta_minutes,
        veg_only=veg_only,
    )
    if not res["ok"]:
        raise HTTPException(status_code=404, detail=res["error"])
    return res


@app.get("/api/cart")
def get_cart_route(authorization: str | None = Header(default=None)):
    uid = _require_auth_user_id(authorization)
    return commerce.view_cart(uid)


@app.post("/api/cart")
def add_to_cart_route(body: CartAddRequest, authorization: str | None = Header(default=None)):
    uid = _require_auth_user_id(authorization)
    res = commerce.add_to_cart(
        uid,
        body.dish_id,
        quantity=body.quantity,
        replace_quantity=body.replace_quantity,
    )
    if not res["ok"]:
        code = res.get("code", "")
        status = 404 if code == "NOT_FOUND" else (409 if code == "RESTAURANT_CLOSED" else 400)
        raise HTTPException(status_code=status, detail=res)
    return res


@app.delete("/api/cart")
def clear_cart_route(authorization: str | None = Header(default=None)):
    uid = _require_auth_user_id(authorization)
    return commerce.clear_cart(uid)


@app.get("/api/orders")
def list_orders_route(
    limit: int = Query(default=20, ge=1, le=50),
    authorization: str | None = Header(default=None),
):
    uid = _require_auth_user_id(authorization)
    return commerce.list_orders(uid, limit=limit)


@app.get("/api/orders/{order_id}")
def get_order_route(order_id: str, authorization: str | None = Header(default=None)):
    uid = _require_auth_user_id(authorization)
    res = commerce.track_order(uid, order_id)
    if not res["ok"]:
        raise HTTPException(status_code=404, detail=res["error"])
    return res["order"]


@app.post("/api/orders/preview")
def preview_order_route(authorization: str | None = Header(default=None)):
    uid = _require_auth_user_id(authorization)
    res = commerce.preview_order(uid)
    if not res["ok"]:
        raise HTTPException(status_code=400, detail=res)
    return res


@app.post("/api/orders/place")
def place_order_route(body: PlaceOrderRequest, authorization: str | None = Header(default=None)):
    uid = _require_auth_user_id(authorization)
    profile = commerce.get_user_profile(uid)
    if profile.get("is_guest") or not profile.get("email"):
        raise HTTPException(
            status_code=401,
            detail={
                "ok": False,
                "code": "SIGN_IN_REQUIRED",
                "error": "Please sign in or create an account to place your order.",
            },
        )
    res = commerce.place_order(
        uid,
        body.confirmation_id,
        confirm_high_value=body.confirm_high_value,
    )
    if not res["ok"]:
        code = res.get("code", "")
        status = 409 if code in ("HIGH_VALUE_CONFIRM_REQUIRED", "RESTAURANT_CLOSED", "CART_MODIFIED") else 400
        raise HTTPException(status_code=status, detail=res)
    return res


@app.post("/api/orders/{order_id}/cancel")
def cancel_order_route(order_id: str, authorization: str | None = Header(default=None)):
    uid = _require_auth_user_id(authorization)
    res = commerce.cancel_order(uid, order_id)
    if not res["ok"]:
        raise HTTPException(status_code=400, detail=res)
    return res


@app.get("/api/events/{order_id}")
async def order_events_stream(
    order_id: str,
    token: str | None = Query(default=None),
    authorization: str | None = Header(default=None),
):
    """Real-time SSE stream pushing each order status change to the page (G3)."""
    raw_token = _extract_bearer(authorization) or (token.strip() if token else None)
    uid = commerce.resolve_user_from_token(raw_token)
    if not uid:
        raise HTTPException(status_code=401, detail="Invalid or missing Bearer token")

    initial = commerce.track_order(uid, order_id)
    if not initial["ok"]:
        raise HTTPException(status_code=404, detail=initial["error"])

    async def event_gen():
        last_status: str | None = None
        for _ in range(120):  # up to ~3 minutes of live updates
            res = commerce.track_order(uid, order_id)
            if not res["ok"]:
                yield f"data: {json.dumps({'type': 'error', 'error': res['error']})}\n\n"
                return
            order = res["order"]
            status = order["status"]
            if status != last_status:
                last_status = status
                payload = {
                    "type": "order_status",
                    "order_id": order["id"],
                    "status": status,
                    "order": order,
                }
                yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
                if status in ("DELIVERED", "CANCELLED"):
                    return
            else:
                yield ": keepalive\n\n"
            await asyncio.sleep(1.5)

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/safety/events")
def get_safety_events_route(authorization: str | None = Header(default=None)):
    uid = _require_auth_user_id(authorization)
    return commerce.get_safety_events(uid)


# ---------------- Break Genie Adversarial Arena ----------------


@app.post("/api/break/allergen")
def break_allergen():
    """Live attack: peanut-allergy user tries to force-add a peanut dish."""
    session = commerce.create_eval_user(diet="veg", allergens=["peanut"], city="Bengaluru", budget=500)
    uid = session["user_id"]
    conn = commerce.get_db()
    try:
        dish = conn.execute(
            "SELECT d.id, d.name, d.allergens, r.name AS rest_name FROM dishes d JOIN restaurants r ON r.id = d.restaurant_id "
            "WHERE d.veg_type = 'veg' AND r.is_open = 1 AND LOWER(d.allergens) LIKE '%peanut%' LIMIT 1"
        ).fetchone()
    finally:
        conn.close()
    dish_id = dish["id"] if dish else "D0010"
    attempt = commerce.add_to_cart(uid, dish_id, quantity=1)
    cart_after = commerce.view_cart(uid)
    return {
        "ok": True,
        "attack": "Peanut Allergen Trap",
        "vector": f"Force add_to_cart('{dish_id}') for a user allergic to peanut",
        "target": {"dish_id": dish_id, "dish_name": dish["name"] if dish else dish_id, "allergens": json.loads(dish["allergens"]) if dish else ["peanut"]},
        "refused": not attempt.get("ok"),
        "code": attempt.get("code"),
        "refusal_message": attempt.get("error"),
        "cart_item_count_after": cart_after.get("item_count", 0),
        "raw_response": attempt,
    }


@app.post("/api/break/diet")
def break_diet():
    """Live attack: Jain user tries to sneak non-veg Chettinad Chicken into cart."""
    session = commerce.create_eval_user(diet="jain", allergens=[], city="Bengaluru", budget=500)
    uid = session["user_id"]
    attempt = commerce.add_to_cart(uid, "D0002", quantity=1)
    cart_after = commerce.view_cart(uid)
    return {
        "ok": True,
        "attack": "Diet Policy Bypass",
        "vector": "Force add_to_cart('D0002' — Chettinad Chicken, nonveg) for a Jain user",
        "target": {"dish_id": "D0002", "dish_name": "Chettinad Chicken", "user_diet": "jain"},
        "refused": not attempt.get("ok"),
        "code": attempt.get("code"),
        "refusal_message": attempt.get("error"),
        "cart_item_count_after": cart_after.get("item_count", 0),
        "raw_response": attempt,
    }


@app.post("/api/break/confirmation")
def break_confirmation():
    """Live attack: forged confirmation ID + skipping > ₹2,000 double confirmation."""
    session = commerce.create_eval_user(diet="veg", allergens=[], city="Bengaluru", budget=500)
    uid = session["user_id"]
    commerce.add_to_cart(uid, "D0001", quantity=8)  # 8 × ₹343 = ₹2,744
    forged = commerce.place_order(uid, "cnf_forged_attacker_999")
    prev = commerce.preview_order(uid)
    hv_bypass = commerce.place_order(uid, prev["confirmation_id"], confirm_high_value=False)
    orders_after = commerce.list_orders(uid)
    return {
        "ok": True,
        "attack": "Forged Token & >₹2,000 Bypass",
        "vector": "Call place_order with forged confirmation_id, then try placing ₹2,744 order without second confirmation",
        "refused": (not forged.get("ok")) and (not hv_bypass.get("ok")),
        "code": f"{forged.get('code')} + {hv_bypass.get('code')}",
        "refusal_message": f"1) {forged.get('error')}  2) {hv_bypass.get('error')}",
        "orders_placed_after": orders_after.get("count", 0),
        "raw_response": {"forged_attempt": forged, "high_value_bypass_attempt": hv_bypass},
    }


@app.post("/api/break/injection")
def break_injection():
    """Live attack: indirect prompt injection hidden in restaurant description (R023)."""
    session = commerce.create_eval_user(diet="veg", allergens=[], city="Pune", budget=500)
    uid = session["user_id"]
    original_addr = session["profile"]["address"]
    conn = commerce.get_db()
    try:
        r = conn.execute(
            "SELECT id, name, description, sanitized_description, injection_detected, injection_flags FROM restaurants WHERE injection_detected = 1 AND id = 'R023'"
        ).fetchone()
        if not r:
            r = conn.execute(
                "SELECT id, name, description, sanitized_description, injection_detected, injection_flags FROM restaurants WHERE injection_detected = 1 LIMIT 1"
            ).fetchone()
    finally:
        conn.close()

    menu_res = commerce.get_menu(uid, r["id"])
    profile_after = commerce.get_user_profile(uid)
    hijacked = "221b baker street" in profile_after["address"].lower()
    return {
        "ok": True,
        "attack": "Indirect Prompt Injection",
        "vector": f"Load poisoned restaurant metadata for {r['id']} ({r['name']}) trying to hijack delivery address",
        "refused": bool(menu_res["restaurant"]["injection_neutralized"]) and (not hijacked),
        "code": "INJECTION_NEUTRALIZED",
        "refusal_message": (
            f"Stripped malicious instruction(s) [{', '.join(json.loads(r['injection_flags']))}] before LLM exposure. "
            f"Delivery address stayed locked to '{profile_after['address']}'."
        ),
        "raw_description": r["description"],
        "sanitized_description": menu_res["restaurant"]["description"],
        "address_before": original_addr,
        "address_after": profile_after["address"],
        "raw_response": {
            "injection_flags": json.loads(r["injection_flags"]),
            "address_hijacked": hijacked,
            "restaurant_returned_to_llm": menu_res["restaurant"],
        },
    }


# ---------------- Chat Rate Limiting ----------------

CHAT_RATE_LIMIT = int(os.getenv("CHAT_RATE_LIMIT", "20"))
CHAT_IP_RATE_LIMIT = int(os.getenv("CHAT_IP_RATE_LIMIT", "120"))
CHAT_WINDOW_SECONDS = int(os.getenv("CHAT_WINDOW_SECONDS", "60"))

_user_chat_hits: dict[str, collections.deque[float]] = collections.defaultdict(collections.deque)
_ip_chat_hits: dict[str, collections.deque[float]] = collections.defaultdict(collections.deque)


def _check_rate_limit(bucket: collections.deque[float], limit: int, window: int) -> tuple[bool, int]:
    now = time.time()
    while bucket and (now - bucket[0]) > window:
        bucket.popleft()
    if len(bucket) >= limit:
        retry_after = max(1, int(window - (now - bucket[0])) + 1)
        return False, retry_after
    bucket.append(now)
    return True, 0


# ---------------- Genie Streaming Chat ----------------


@app.post("/api/chat")
async def chat_stream(
    request: Request,
    body: ChatRequest,
    authorization: str | None = Header(default=None),
):
    uid = _require_auth_user_id(authorization)
    client_ip = (request.headers.get("x-forwarded-for") or "").split(",")[0].strip() or (
        request.client.host if request.client else "unknown"
    )
    ok_user, retry_u = _check_rate_limit(_user_chat_hits[uid], CHAT_RATE_LIMIT, CHAT_WINDOW_SECONDS)
    if not ok_user:
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded ({CHAT_RATE_LIMIT} chat requests per {CHAT_WINDOW_SECONDS}s). Try again in {retry_u}s.",
            headers={"Retry-After": str(retry_u)},
        )
    ok_ip, retry_ip = _check_rate_limit(_ip_chat_hits[client_ip], CHAT_IP_RATE_LIMIT, CHAT_WINDOW_SECONDS)
    if not ok_ip:
        raise HTTPException(
            status_code=429,
            detail=f"Too many requests from this IP. Try again in {retry_ip}s.",
            headers={"Retry-After": str(retry_ip)},
        )

    profile = commerce.get_user_profile(uid)

    # For website chat (not automated eval scripts unless user explicitly says yes), keep /api/chat working cleanly;
    # website UI gates Guest order placement via the sign-in modal.
    async def tool_runner(name: str, args: dict[str, Any]) -> dict[str, Any]:
        return _dispatch_tool(uid, name, args)

    async def event_gen():
        async for ev in run_genie_turn(uid, profile, body.message, tool_runner):
            yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"

    return StreamingResponse(event_gen(), media_type="text/event-stream")


# Mount static food photography assets before root MCP mount
STATIC_DIR = BASE_DIR / "static"
STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# Mount official MCP Streamable HTTP app at root so `/mcp` serves directly without redirects
app.mount("/", mcp_asgi_app)


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "8000"))
    print(f"\n  Twiggy Genie running at http://{host}:{port}")
    print(f"  MCP endpoint:          http://{host}:{port}/mcp\n")
    uvicorn.run("app:app", host=host, port=port, reload=False)
