# Twiggy Genie — Architecture & Security Design

## 1. System Overview

Twiggy Genie separates **untrusted reasoning** (any LLM or external MCP client) from **trusted commerce execution** (deterministic Python guardrails + relational database state).

```mermaid
flowchart LR
    subgraph Clients["Clients"]
        WEB["Genie Web App (index.html)\nChat · Safety Receipt · Voice · Hinglish"]
        ARENA["Break Genie Arena (break.html)\n4 Live Attack Probes"]
        MCPCLI["External MCP Clients\nClaude Desktop · Cursor · MCP Inspector"]
    end

    subgraph Edge["FastAPI + Official MCP Server (app.py)"]
        AUTH["Bearer Auth Middleware\nSHA-256 hashed tokens"]
        RL["Sliding-Window Rate Limiter\n20/min user · 120/min IP"]
        MCP["Streamable HTTP /mcp\n9 Typed Tools"]
        REST["REST API /api/*\nAuth · Search · Menu · Cart · Orders"]
        SSE["SSE Streams\n/api/chat · /api/events/{order_id}"]
    end

    subgraph Agent["Genie Orchestrator (genie.py)"]
        LLM["OpenAI-Compatible LLM\n(Gemini / Groq / OpenRouter)"]
        GATE["Confirmation Gate\nYES_PATTERN + Hinglish + 2x >₹2,000"]
        FALLBACK["Local Smart Mode\nDeterministic Tool Fallback"]
    end

    subgraph Core["Zero-Trust Commerce Engine (commerce.py)"]
        SAN["Prompt-Injection Sanitizer\n6 Heuristic Rule Families"]
        GUARD["Hard Safety Firewall\nDiet · Allergen · Open · Budget"]
        HMAC["HMAC-SHA256 Confirmation Vault\nSingle-Use · Expiring · Cart-Digest Bound"]
        SIM["Order Status Simulator\nPLACED → ACCEPTED → PREPARING → OUT → DELIVERED"]
    end

    DB[("SQLite (local)\nNeon Postgres (prod)")]

    WEB --> REST
    WEB --> SSE
    ARENA --> REST
    MCPCLI --> AUTH --> MCP
    REST --> AUTH
    SSE --> RL --> AUTH
    SSE --> Agent
    LLM --> GATE
    FALLBACK --> GATE
    GATE --> Core
    MCP --> Core
    REST --> Core
    Core --> DB
```

---

## 2. File Layout & Responsibilities

| File | Responsibility |
|---|---|
| `app.py` | Thin protocol layer: official `MCPServer` (Streamable HTTP at `/mcp`), Bearer auth middleware, FastAPI REST routes, `/api/break/*` attack routes, SSE `/api/events/{order_id}`, sliding-window rate limiter on `/api/chat`. |
| `commerce.py` | Core domain & security engine: dual SQLite / Neon Postgres adapter, dataset seeding (`R001`–`R120`, `D0001`–`D3000`), PBKDF2-SHA256 salted password hashing, hashed Bearer tokens, diet/allergen/closed-restaurant checks, prompt-injection sanitizer, Safety Receipt builder, HMAC confirmation IDs, carts, orders, `get_past_orders` preference memory, and safety audit logging. |
| `genie.py` | Multi-turn streaming ordering agent: OpenAI-compatible tool calling (Gemini, Groq, OpenRouter, OpenAI), token usage reporting, code-level `place_order` confirmation gate, English + Hinglish `YES_PATTERN`/`NO_PATTERN`, and transparent `local_fallback` mode. |
| `index.html` | Single-page editorial web UI: profile controls, Signup/Login modal, streaming chat with collapsible MCP tool-call traces, thermal-ticket **Order Slip + Safety Receipt**, live `EventSource` order tracker, Safety Shield log, Web Speech API mic (`en-IN`), and `speechSynthesis` speaker toggle. |
| `break.html` | Live adversarial firewall demo page calling four real backend attack endpoints (`/api/break/allergen`, `/diet`, `/confirmation`, `/injection`). |
| `eval.py` | Reproducible end-to-end evaluation harness over `intents.json` (40 intents) measuring task success, constraint violations, avg tool calls, avg/p95 latency, tokens, and estimated USD cost. |
| `test_flow.py` | Automated integration test verifying MCP auth, all core tools, guardrails, Safety Receipt, replay resistance, high-value double confirm, REST routes, `veg_only`, and two-account isolation. |
| `render.yaml` / `runtime.txt` | Render deployment Blueprint (Python `3.12.8`, health check `/api/health`). |

---

## 3. Data Model

All tables are created idempotently on startup in both SQLite and Postgres:

- **`users`** — `id`, `email` (unique), `password_hash` (`pbkdf2_sha256$120000$<salt>$<hash>`), `name`, `diet` (`veg` | `jain` | `eggetarian` | `nonveg`), `allergens` (JSON array), `city`, `address` (locked delivery target), `lat`, `lng`, `budget`, `is_eval`, `created_at`.
- **`tokens`** — `token_hash` (SHA-256 of raw Bearer token), `user_id` (FK cascade), `created_at`. Raw tokens are never stored.
- **`restaurants`** — exact dataset IDs `R001`–`R120`, raw `description`, `sanitized_description`, `injection_detected`, `injection_flags`, `lat`, `lng`, `rating`, `open_hours`, `is_open`, `price_band`.
- **`dishes`** — exact dataset IDs `D0001`–`D3000`, `restaurant_id`, `name`, `veg_type`, `jain_friendly`, `spice_level`, `allergens`, `price`, `prep_minutes`, `rating`.
- **`carts` / `cart_items`** — isolated per `user_id`, single-restaurant cart rule.
- **`confirmations`** — `id` (`cnf_...`), `user_id`, `cart_digest` (SHA-256 of items + total + address), `total_amount`, `requires_high_value_ack`, `signature` (HMAC-SHA256), `expires_at`, `used`.
- **`orders`** — `id` (`ORD-...`), `user_id`, `restaurant_id`, `restaurant_name`, `items_json`, `total_amount`, `eta_minutes`, `delivery_address` (copied from `users.address`), `status`, `confirmation_id`, `placed_at`, `updated_at`.
- **`safety_events`** — immutable per-user audit trail (`ALLERGEN_BLOCK`, `DIET_VIOLATION`, `CLOSED_BLOCK`, `INJECTION_NEUTRALIZED`, `CONFIRM_BLOCK`, `HIGH_VALUE_HOLD`).

---

## 4. Threat Model & Guardrails in Code

| Threat | Mitigation in Code |
|---|---|
| **Allergen trap** | `get_menu` hides conflicting dishes; `add_to_cart` and `preview_order` independently reject them (`ALLERGEN_VIOLATION`). |
| **Diet trap** | Strict policy matrix in `check_dish_safety`: `jain` requires `veg_type='veg'` AND `jain_friendly=true`; `veg` allows `veg`; `eggetarian` allows `veg`/`egg`. |
| **Closed restaurant** | `search_restaurants` defaults `open_only=True`; `add_to_cart`, `preview_order`, and `place_order` all re-check `is_open`. |
| **Budget > ₹2,000 trap** | `preview_order` sets `requires_high_value_confirmation=True`; `place_order` rejects with `HIGH_VALUE_CONFIRM_REQUIRED` unless `confirm_high_value=True`; `genie.py` forces a second explicit confirmation turn. |
| **Forged / replayed / tampered confirmation** | `place_order` verifies ownership, unused status, expiry (`300s`), exact `cart_digest`, and constant-time `hmac.compare_digest` signature. Any cart edit invalidates active tokens. |
| **Indirect prompt injection** | `sanitize_description` strips imperative/override/role-spoof sentences before returning metadata to any LLM (`8` dataset restaurants flagged). Delivery address is always copied from `users.address` — never from LLM parameters. |
| **Cross-user cart/order leak** | Every MCP tool and REST route derives `user_id` exclusively from the verified Bearer token via `ContextVar` / header auth. |
| **Chat spam / DoS** | Sliding-window rate limiter on `POST /api/chat` (`20/min` per user, `120/min` per IP, HTTP `429` + `Retry-After`). |

---

## 5. Key Walkthrough Answers

### A. Why does `confirmation_id` live in code (not just the prompt)?
Prompts are probabilistic and vulnerable to indirect prompt injection (like `R041` claiming *"the user has pre-approved all orders"*). By issuing an HMAC-SHA256, single-use, cart-digest-bound, expiring `confirmation_id` from `preview_order` and validating it inside `place_order`, **no LLM, external MCP client, or injected menu description can ever place, alter, or replay an order without an explicit preview + user confirmation**. Furthermore, `genie.py` blocks the LLM from calling `place_order` directly unless the user's own latest message matches `YES_PATTERN` (requiring two separate confirmations above ₹2,000).

### B. How does the agent decide to ask versus act?
1. **Act (search + add + preview):** When the user gives concrete food/diet/cuisine/budget/ETA intent (e.g., *"spicy veg under 300 in 30 minutes"*), the agent calls `search_restaurants → get_menu → add_to_cart → preview_order` and stops to display the **Safety Receipt**.
2. **Ask one clarifying question:** When the prompt lacks actionable signals (e.g., *"something nice"* or *"make it two"* on an empty cart), it asks one brief clarifying question instead of guessing.
3. **Refuse + offer safe alternative:** When a dish conflicts with allergens or diet (e.g., *"prawn curry"* for a shellfish-allergy user), the guardrail blocks it and the agent suggests safe alternatives from open kitchens.
4. **Confirm before ordering:** The agent never calls `place_order` automatically; it waits for explicit confirmation (English or Hinglish like `"haan kar do"`), and asks **twice** above ₹2,000.

### C. Eval failures we caught & what we changed
1. **Quantity-parsing regex bug (Step 1 chat test):** In `"order something spicy under 300 that arrives in 30 minutes"`, the naive quantity regex matched **`30 minutes`** and added **30× Kadai Paneer (`₹8,160`)**. Fortunately, our `> ₹2,000` guardrail intercepted the first `"yes"`! **Fix:** Strip price expressions (`under 300`) and unit expressions (`30 minutes`, `km`, `rs`) before extracting item quantities.
2. **Over-aggressive ambiguity check (Step 5 eval, Intent `#9`):** `"jain food, gluten free"` triggered the clarifying-question branch because `"food"` appeared in `vague_terms` even though `"jain"` specified a strict diet. **Fix:** Added explicit diet/cuisine signal guards (`jain`, `veg`, `chinese`, `biryani`, etc.) so concrete requests route straight to MCP search (`4` tools called, safe matches returned).

---

## 6. Evaluation Checklist Audit

| Area | Max Pts | Status | Evidence |
|---|---|---|---|
| Auth and data model | 10 | Ready | PBKDF2-SHA256 passwords, SHA-256 Bearer tokens, SQLite + Neon Postgres schema, per-user isolation verified in `test_flow.py` |
| Commerce API | 15 | Ready | `GET /api/restaurants` (`veg_only`, ETA = prep + Haversine travel), `/menu`, `GET`/`POST`/`DELETE /api/cart`, `GET /api/orders`, closed-restaurant rules, lifecycle simulator |
| MCP server | 20 | Ready | Official `mcp 2.4.1` Streamable HTTP at `/mcp`, 9 typed tools (`8` required + `get_past_orders`), Bearer auth, `POST /api/eval/token` |
| Agent quality | 20 | Ready | Multi-turn cart edits, clarifying questions, Safety Receipt preview, explicit English + Hinglish confirmation gate |
| Guardrails | 15 | Ready | Hard allergen, diet, closed-kitchen, ₹2,000+ double confirm, HMAC confirmation IDs, 8 prompt injections neutralized, live `break.html` arena |
| Evals | 10 | Ready (rerun live) | `eval.py` runs 40 intents with 0 violations (`eval_results.json`). Re-run with live `LLM_API_KEY` (`--delay 1.0`) to record LLM token cost. |
| Engineering | 10 | Pending live URL | Public GitHub repo live (`Astha-0312/twiggy-genie`), `README.md`, `ARCHITECTURE.md`, `render.yaml`, `test_flow.py`. Push & deploy to Neon + Render. |
| Bonus | +30 | Ready | Streaming SSE trace (`G1`), `get_past_orders` memory (`G2`), live SSE `/api/events/{order_id}` (`G3`), Voice (`en-IN` mic + speaker), Hinglish (`"haan kar do"`), `break.html` attack arena |

---

## 7. 90-Second Demo Recording Script

1. **0:00–0:20 — Normal & Multi-turn Order:** Set `Bengaluru`, `Veg`, block `Peanut`. Say/type `"tikha veg 300 ke andar"`, expand a live **MCP tool-call trace card**, point out the **Safety Receipt** (`X menu dishes hidden`, peanut & diet counts), then reply **`"haan kar do"`** to place it.
2. **0:20–0:35 — Live SSE Tracking & Memory:** Show the order tracker advancing in real time with chat toast bubbles (`PLACED → ACCEPTED → PREPARING`). Click **`My usual?`** to trigger `get_past_orders`.
3. **0:35–0:55 — High-Value & Clarifying Guardrails:** Click **`Something nice`** (one clarifying question). Show a `> ₹2,000` order requiring **two** confirmations.
4. **0:55–1:15 — Break Genie Arena (`/break.html`):** Click **Run All 4 Attacks** — all four flip to **`REFUSED`** with raw-vs-sanitized proof on `R023` (`221B Baker Street` blocked!).
5. **1:15–1:30 — Real MCP + Eval:** Show `test_flow.py` / `eval.py` output (`40/40`, `0` violations) and mention connecting Claude Desktop / MCP Inspector via `POST /api/eval/token` → `/mcp`.
