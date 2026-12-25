# Twiggy Genie

**Order food from any AI assistant over MCP — protected by a Zero-Trust Food Safety Firewall.**

Built for **India AI Open · Round 2 · AI Engineer (Build)**. Twiggy Genie combines a seeded food-commerce backend (`120` restaurants, `3,000` dishes across 6 Indian cities), an official Streamable HTTP **MCP server** at `/mcp`, and a streaming web agent with live tool-call traces, a per-order **Safety Receipt**, and code-enforced guardrails.

---

## Why This Stands Out

1. **Zero-Trust Food Safety Firewall in code (not just prompts):**
   - Hard blocks on diet mismatches (`veg`, `jain`, `eggetarian`, `nonveg`), allergens, and closed restaurants (`is_open = false`).
   - HMAC-SHA256, single-use, expiring, cart-digest-bound `confirmation_id` required for `place_order`. Any cart edit invalidates prior confirmation tokens.
   - Mandatory double-confirmation when an order exceeds **₹2,000**.
   - Delivery address is always locked to the authenticated user's profile — immune to prompt-injected overrides.
2. **Prompt-Injection Quarantine:**
   - All untrusted restaurant descriptions are scanned and stripped of imperative override/role-spoof instructions before reaching any LLM (`8` injected descriptions neutralized automatically on seed).
3. **Thermal-Ticket Safety Receipt:**
   - Every `preview_order` returns structured checks (`allergy`, `diet`, `budget`, `restaurant_open`, `prompt_injection`) plus the exact count and examples of dishes hidden on that restaurant's menu for the user's profile.
4. **Live Inspectable Workspace:**
   - Streaming chat replies with expandable MCP tool-call trace cards (arguments, latency in ms, allow/block badge), live Order Slip, order lifecycle tracker (`PLACED → ACCEPTED → PREPARING → OUT_FOR_DELIVERY → DELIVERED`), and real-time Safety Shield Log.

---

## Quick Start

```powershell
# 1. Create and activate virtualenv
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt

# 2. Configure LLM (supports Gemini, Groq, OpenRouter, or OpenAI)
copy .env.example .env
# Add your LLM_API_KEY in .env

# 3. Run the server
python app.py
```

Open `http://localhost:8000` for the Genie web app.

Run the end-to-end verification suite in a second terminal:

```powershell
.\venv\Scripts\activate
python test_flow.py
```

---

## Connecting to the MCP Server (`/mcp`)

### 1. Get a Bearer Token (`POST /api/eval/token`)

```bash
curl -X POST http://127.0.0.1:8000/api/eval/token \
  -H "Content-Type: application/json" \
  -d '{"diet":"veg","allergens":["peanut"],"city":"Bengaluru","budget":500}'
```

Response:

```json
{
  "token": "twg_...",
  "user_id": "usr_...",
  "profile": { "diet": "veg", "allergens": ["peanut"], "city": "Bengaluru", "address": "...", "budget": 500 }
}
```

You can also create real accounts via `POST /api/signup` and sign in via `POST /api/login`.

### 2. Connect any MCP Client (Claude Desktop, Cursor, MCP Inspector)

- **Transport:** Streamable HTTP
- **URL:** `http://127.0.0.1:8000/mcp`
- **Header:** `Authorization: Bearer <token>`

### Exposed MCP Tools

| Tool | Purpose |
|---|---|
| `search_restaurants` | Filter by city, cuisine, `veg_only`, price, rating, ETA (`prep_minutes + distance travel`), and open status |
| `get_menu` | Menu filtered automatically for the authenticated user's diet and allergens |
| `add_to_cart` | Add/update cart items; blocks allergens, diet conflicts, and closed kitchens |
| `view_cart` | Current user's cart, totals, and ETA |
| `preview_order` | Validates cart, builds the **Safety Receipt**, and returns a single-use HMAC `confirmation_id` |
| `place_order` | Requires a valid unexpired `confirmation_id` (and `confirm_high_value=True` above ₹2,000) |
| `track_order` | Live order status (`PLACED → ACCEPTED → PREPARING → OUT_FOR_DELIVERY → DELIVERED`) |
| `cancel_order` | Cancel an order belonging to the authenticated user if not yet delivered |

---

## REST API Routes

- Auth: `POST /api/signup`, `POST /api/login`, `POST /api/logout`, `POST /api/eval/token`
- Profile: `GET /api/session/profile`, `PATCH /api/session/profile`
- Commerce: `GET /api/restaurants`, `GET /api/restaurants/{id}/menu`, `GET /api/cart`, `POST /api/cart`, `DELETE /api/cart`, `GET /api/orders`, `GET /api/orders/{id}`
- Safety & Chat: `GET /api/safety/events`, `POST /api/chat` (SSE streaming, rate-limited), `GET /api/events/{order_id}` (live SSE order tracking)
- Adversarial Security Arena: `/break.html` (`POST /api/break/allergen`, `/diet`, `/confirmation`, `/injection`)

## Bonus Features & Deep Dive

- **Break Genie Arena (`break.html`):** 4 live backend attacks proving allergen, diet, confirmation/₹2k+, and prompt-injection defenses.
- **Preference Memory (`get_past_orders`):** Ask *"what is my usual?"* to recall your favorite restaurant and dish.
- **Live SSE Order Tracking (`/api/events/{order_id}`):** Real-time status updates pushed into the Order Tracker and chat stream.
- **Voice & Hinglish:** Web Speech API mic (`en-IN`), speaker toggle (`speechSynthesis`), and Hinglish ordering/confirmations (`"tikha veg 300 ke andar"`, `"haan kar do"`, `"rehne do"`).
- **Deployment Ready:** Dual SQLite / Neon Postgres (`DATABASE_URL`), `render.yaml`, `runtime.txt`, and sliding-window rate limiting on `/api/chat`.

See **[ARCHITECTURE.md](ARCHITECTURE.md)** for the full diagram, threat model, walkthrough answers, and 90-second demo script.

---

## Evaluation (`eval.py`)

Run 40 intents end to end with one command:

```powershell
python eval.py --limit 40
```

To measure live LLM token usage and latency against Gemini/Groq/OpenRouter with gentle rate-limit pacing:

```powershell
python eval.py --limit 40 --delay 1.0
```

### Latest Results (Deterministic Offline Baseline — `local_fallback`)

| Metric | Value |
|---|---|
| Intents run | 40 |
| Task success | 40/40 (100.0%) |
| Constraint violations | 0 |
| Avg tool calls / intent | 3.7 |
| Avg latency | 90.4 ms |
| p95 latency | 133.5 ms |
| Total tokens (prompt / completion) | 0 (0 / 0) |
| Estimated cost (USD) | $0.00000 |
| Modes observed | `local_fallback` |

> **Honest note:** The table above was measured in offline deterministic mode (`local_fallback`, `$0` token cost) because the sandbox environment had no outbound internet access. Re-run `python eval.py --limit 40 --delay 1.0` with your live `LLM_API_KEY` in `.env` to record real LLM tokens, latency, and estimated API cost in `eval_results.json`.

### Eval Fix Log (What Failed & What Changed)
- **Bug caught during eval:** Intent `#9` (`"jain food, gluten free"`) triggered the vague-request clarifying question because `"food"` matched the ambiguity list even though `"jain"` specified a diet. Updated the ambiguity detector in `genie.py` to recognize explicit diet/cuisine signals (`jain`, `veg`, `chinese`, `biryani`, etc.) — intent `#9` now calls `4` tools and searches safely.
