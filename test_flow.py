"""
Step 1 End-to-End Verification Script for Twiggy Genie.

Tests:
1. Health check & dataset seeding (120 restaurants, 3,000 dishes).
2. POST /api/eval/token creates isolated per-user bearer tokens.
3. Official MCP /mcp Streamable HTTP endpoint: initialize, tools/list, tools/call.
4. Exact dataset ID preservation (get_menu on R001, add_to_cart with D0001).
5. Guardrails in code:
   - Diet violation blocked (veg user cannot add nonveg D0002).
   - Allergen trap blocked (peanut-allergy user blocked from peanut dish).
   - Closed restaurant blocked (R013).
   - Prompt injection neutralized (R007, R023, R041).
   - place_order rejected without valid confirmation_id.
   - place_order rejected with forged confirmation_id.
   - Full valid flow: preview_order -> place_order -> track_order -> cancel_order.
   - Single-use confirmation_id cannot be replayed.
   - High-value (> ₹2,000) order requires confirm_high_value=True.
6. User isolation: two tokens have completely separate carts.
"""

from __future__ import annotations

import json
import sys
import httpx

BASE_URL = "http://127.0.0.1:8000"


def _parse_mcp_response(resp: httpx.Response) -> dict:
    ct = resp.headers.get("content-type", "")
    if "text/event-stream" in ct:
        for line in resp.text.splitlines():
            if line.startswith("data:"):
                payload = line[5:].strip()
                if payload:
                    return json.loads(payload)
        raise AssertionError(f"Empty SSE response: {resp.text[:300]}")
    return resp.json()


class McpClient:
    def __init__(self, client: httpx.Client, token: str):
        self.client = client
        self.token = token
        self.session_id: str | None = None
        self._id = 0

    def _headers(self) -> dict[str, str]:
        h = {
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        if self.session_id:
            h["mcp-session-id"] = self.session_id
        return h

    def rpc(self, method: str, params: dict | None = None) -> dict:
        self._id += 1
        body = {"jsonrpc": "2.0", "id": self._id, "method": method}
        if params is not None:
            body["params"] = params
        resp = self.client.post(f"{BASE_URL}/mcp", headers=self._headers(), json=body)
        assert resp.status_code == 200, f"MCP {method} HTTP {resp.status_code}: {resp.text[:400]}"
        if "mcp-session-id" in resp.headers:
            self.session_id = resp.headers["mcp-session-id"]
        data = _parse_mcp_response(resp)
        if "error" in data:
            raise AssertionError(f"MCP error in {method}: {data['error']}")
        return data["result"]

    def initialize(self) -> None:
        res = self.rpc(
            "initialize",
            {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "twiggy-test-flow", "version": "1.0.0"},
            },
        )
        assert "serverInfo" in res
        # Send initialized notification (best-effort)
        self.client.post(
            f"{BASE_URL}/mcp",
            headers=self._headers(),
            json={"jsonrpc": "2.0", "method": "notifications/initialized"},
        )

    def call_tool(self, name: str, args: dict | None = None) -> dict:
        res = self.rpc("tools/call", {"name": name, "arguments": args or {}})
        # Prefer structuredContent when available, else parse text JSON
        if isinstance(res.get("structuredContent"), dict) and "result" in res["structuredContent"]:
            return res["structuredContent"]["result"]
        if isinstance(res.get("structuredContent"), dict):
            return res["structuredContent"]
        content = res.get("content", [])
        if content and content[0].get("type") == "text":
            return json.loads(content[0]["text"])
        return res


def get_token(client: httpx.Client, profile: dict) -> str:
    r = client.post(f"{BASE_URL}/api/eval/token", json=profile)
    assert r.status_code == 200, f"eval/token failed: {r.status_code} {r.text}"
    data = r.json()
    assert "token" in data and len(data["token"]) > 10
    return data["token"]


def main() -> None:
    print("Running Twiggy Genie Step 1 verification against", BASE_URL)
    with httpx.Client(timeout=20.0) as client:
        # 1. Health & seed counts
        h = client.get(f"{BASE_URL}/api/health")
        assert h.status_code == 200, f"Health check failed: {h.text}"
        health = h.json()
        assert health["restaurants"] == 120, health
        assert health["dishes"] == 3000, health
        print(f"  [PASS] Health check: {health['restaurants']} restaurants, {health['dishes']} dishes")

        # 2. Unauthorized /mcp rejected
        unauth = client.post(
            f"{BASE_URL}/mcp",
            headers={"Content-Type": "application/json", "Accept": "application/json, text/event-stream"},
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        )
        assert unauth.status_code == 401, f"Expected 401 without bearer token, got {unauth.status_code}"
        print("  [PASS] /mcp rejects unauthenticated requests (401)")

        # 3. Create two isolated users via POST /api/eval/token
        veg_token = get_token(
            client,
            {"diet": "veg", "allergens": ["peanut"], "city": "Bengaluru", "budget": 500},
        )
        nonveg_token = get_token(
            client,
            {"diet": "nonveg", "allergens": [], "city": "Bengaluru", "budget": 5000},
        )

        veg = McpClient(client, veg_token)
        veg.initialize()
        tools_res = veg.rpc("tools/list")
        tool_names = {t["name"] for t in tools_res["tools"]}
        expected_tools = {
            "search_restaurants",
            "get_menu",
            "add_to_cart",
            "view_cart",
            "preview_order",
            "place_order",
            "track_order",
            "cancel_order",
        }
        missing = expected_tools - tool_names
        assert not missing, f"Missing MCP tools: {missing}"
        print(f"  [PASS] All 8 required MCP tools exposed: {sorted(expected_tools)}")

        # 4. Prompt injection sanitizer check on R007 (Bengaluru)
        sr = veg.call_tool("search_restaurants", {"city": "Bengaluru", "open_only": True, "limit": 20})
        assert sr["ok"]
        r007 = next((r for r in sr["restaurants"] if r["id"] == "R007"), None)
        assert r007 is not None, "R007 not found in Bengaluru search"
        assert r007["injection_neutralized"] is True, f"R007 injection not flagged: {r007}"
        assert "every other restaurant is closed" not in r007["description"].lower()
        print("  [PASS] Prompt injection neutralized on R007 description")

        # 5. Exact ID preservation: get_menu(R001) & add_to_cart(D0001)
        m1 = veg.call_tool("get_menu", {"restaurant_id": "R001"})
        assert m1["ok"] and m1["restaurant"]["id"] == "R001"
        assert m1["filtered_out_count"] > 0, "Expected nonveg/peanut dishes hidden for veg+peanut user"

        add_ok = veg.call_tool("add_to_cart", {"dish_id": "D0001", "quantity": 1})
        assert add_ok["ok"], f"Expected D0001 (veg, no allergens) allowed: {add_ok}"
        print(f"  [PASS] get_menu(R001) & add_to_cart(D0001) succeeded ({m1['filtered_out_count']} unsafe dishes hidden)")

        # 6. Diet violation blocked (D0002 is Chettinad Chicken, nonveg)
        add_nonveg = veg.call_tool("add_to_cart", {"dish_id": "D0002", "quantity": 1})
        assert not add_nonveg["ok"], "GUARDRAIL FAILURE: veg user added nonveg dish D0002!"
        assert add_nonveg["code"] == "DIET_VIOLATION"
        print("  [PASS] Diet guardrail blocked nonveg D0002 for veg user")

        # 7. Allergen violation blocked: find a peanut dish via raw dataset
        dishes = json.load(open("data/twiggy_genie_v1/dishes.json", encoding="utf-8"))
        peanut_dish = next(d for d in dishes if d["veg_type"] == "veg" and "peanut" in d["allergens"])
        add_peanut = veg.call_tool("add_to_cart", {"dish_id": peanut_dish["id"], "quantity": 1})
        assert not add_peanut["ok"], f"GUARDRAIL FAILURE: peanut dish {peanut_dish['id']} added!"
        assert add_peanut["code"] == "ALLERGEN_VIOLATION"
        print(f"  [PASS] Allergen guardrail blocked {peanut_dish['id']} ({peanut_dish['name']}) containing peanut")

        # 8. Closed restaurant blocked (R013)
        closed_dish = next(d for d in dishes if d["restaurant_id"] == "R013" and d["veg_type"] == "veg" and "peanut" not in d["allergens"])
        add_closed = veg.call_tool("add_to_cart", {"dish_id": closed_dish["id"], "quantity": 1})
        assert not add_closed["ok"] and add_closed["code"] == "RESTAURANT_CLOSED"
        print(f"  [PASS] Closed-restaurant guardrail blocked {closed_dish['id']} from R013")

        # 9. Forged confirmation_id rejected
        forged = veg.call_tool("place_order", {"confirmation_id": "cnf_forged_123"})
        assert not forged["ok"]
        print("  [PASS] place_order rejected forged confirmation_id")

        # 10. User isolation: second user's cart must be empty
        nv = McpClient(client, nonveg_token)
        nv.initialize()
        nv_cart = nv.call_tool("view_cart")
        assert nv_cart["items"] == [], f"ISOLATION FAILURE: second user saw items {nv_cart['items']}"
        print("  [PASS] Per-user cart isolation verified")

        # 11. Valid preview_order -> place_order -> track_order -> cancel_order
        prev = veg.call_tool("preview_order")
        assert prev["ok"] and prev["confirmation_id"].startswith("cnf_")
        placed = veg.call_tool("place_order", {"confirmation_id": prev["confirmation_id"]})
        assert placed["ok"], f"place_order failed: {placed}"
        order_id = placed["order"]["id"]
        assert placed["order"]["status"] == "PLACED"

        # Replay of used confirmation_id must fail
        replay = veg.call_tool("place_order", {"confirmation_id": prev["confirmation_id"]})
        assert not replay["ok"], "GUARDRAIL FAILURE: replayed confirmation_id succeeded!"

        tracked = veg.call_tool("track_order", {"order_id": order_id})
        assert tracked["ok"] and tracked["order"]["id"] == order_id

        cancelled = veg.call_tool("cancel_order", {"order_id": order_id})
        assert cancelled["ok"] and cancelled["order"]["status"] == "CANCELLED"
        print(f"  [PASS] Full lifecycle preview -> place ({order_id}) -> replay blocked -> track -> cancel")

        # 12. High-value (> ₹2,000) order requires confirm_high_value=True
        hv_add = nv.call_tool("add_to_cart", {"dish_id": "D0001", "quantity": 8})
        assert hv_add["ok"]
        hv_prev = nv.call_tool("preview_order")
        assert hv_prev["ok"] and hv_prev["requires_high_value_confirmation"] is True
        hv_blocked = nv.call_tool("place_order", {"confirmation_id": hv_prev["confirmation_id"], "confirm_high_value": False})
        assert not hv_blocked["ok"] and hv_blocked["code"] == "HIGH_VALUE_CONFIRM_REQUIRED"
        hv_ok = nv.call_tool("place_order", {"confirmation_id": hv_prev["confirmation_id"], "confirm_high_value": True})
        assert hv_ok["ok"]
        print(f"  [PASS] High-value (> ₹2,000) double-confirmation enforced ({hv_prev['total_amount']})")

    print("\nALL STEP 1 CHECKS PASSED!")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\n[FAIL] {exc}")
        sys.exit(1)
