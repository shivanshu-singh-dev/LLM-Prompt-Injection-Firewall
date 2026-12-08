# LLM Prompt Injection Firewall & Security Scanner

A high-performance security framework and proxy that protects Large Language Models (LLMs) against prompt injection attacks, jailbreaks, and system prompt leakage in real time.

---

## Overview

The **Prompt Injection Firewall** is a multi-application **Layer 7 LLM Security Gateway** sitting in front of upstream LLMs (local Ollama or external OpenAI/custom JSON providers). Every caller authenticates with a per-application `fw_...` API key bound server-side to an approved upstream target, undergoes multi-tier inbound inspection (`L1` rules + `L2` classifier + `L3` app-scoped multi-turn tracking), enforces SSRF-hardened routing with connection-time IP pinning, atomic SQLite quotas/leases, tool-call guardrails, and full buffered output inspection before releasing any response.

The repository also retains the **Security Scanner** harness, which actively red-teams target models using an adversarial payload library and verifies safety compliance.

```
App Request ──► [ L7 Auth (HMAC fw_...) & Server Target Binding ]
                     │
                     ▼
                [ Per-App Model Allowlist, Modalities & Request Tool Guard ]
                     │
                     ▼
                [ Atomic SQLite Quotas (RPM/TPM/Daily) & Concurrency Leases ]
                     │
                     ▼
                [ L1 Normalizer/Rules ─► L2 ML Classifier ─► L3 App-Scoped Multi-Turn ]
                     │ (allow / flag)
                     ▼
                [ SSRF Pinning Client + Allowlisted Upstream Headers ] ──► [ Bound LLM Target ]
                     │                                                           │
                     ◄───────────────────────────────────────────────────────────┘
                     ▼
                [ Non-Streaming Full Buffer ─► Tool-Call Guard ─► Output Policy (Canary/Secrets/PII) ]
                     │
                     ▼
                Safe LLM Response + Sanitized SQLite/JSONL Audit Event
```

---

## Key Features

- **Multi-Tiered Defense**: Fast regex/heuristic rules for known injection syntax + transformer classifier for semantic evasion.
- **Three-Tier Decision Logic**: Configurable `ALLOW`, `FLAG` (attaches audit headers), and `BLOCK` (immediate safe refusal) actions.
- **Multi-Turn Conversational Defense**: Stateful session tracking, sliding window concatenation, and exponential risk decay to intercept crescendo and split-turn attacks.
- **Canary & Output Inspection**: Real-time response verification for internal canary tokens (e.g., `NW-7734-ADMIN`) with automated secret redaction.
- **Adaptive Red-Teaming & Hardening**: Mutation harness generating 414 adversarial evasion vectors across 6 mutation categories to evaluate and harden filters.
- **Zero-Day Generalization Testing**: Leave-One-Attack-Family-Out (LOFO) cross-validation evaluating robustness against completely unseen attack families.
- **Hard-Negative Evaluation**: Dedicated benchmark testing False Positive Rate (FPR) on benign prompts containing suspicious trigger keywords (`ignore`, `override`, `system`, technical logs).
- **OpenAI-Compatible Proxy**: Drop-in reverse proxy compatible with any standard OpenAI chat completion client.
- **Red-Team Scanner Harness**: 69 seed adversarial test vectors across multiple injection techniques with CLI and web visualization.

---

## Repository Structure

```
.
├── demo.py                 # Interactive demonstration CLI and preset showcase
├── firewall/               # Real-time reverse proxy and detection engine
│   ├── proxy.py            # FastAPI L7 Gateway (/v1/chat/completions, /v1/gateway + Web UI)
│   ├── registry.py         # SQLite-backed Target, App, and API Key registry (WAL + migrations)
│   ├── auth.py             # 256-bit HMAC-SHA256 API key lifecycle & upstream header allowlist
│   ├── ssrf.py             # SSRF validator & connection-time IP pinning transport
│   ├── json_pointer.py     # Safe RFC 6901 JSON Pointer extraction for custom_json apps
│   ├── output_policy.py    # Output policy engine (Canary + regex Secrets + baseline PII)
│   ├── tool_guard.py       # Default-deny tool-call allowlist & nested argument inspector
│   ├── quotas.py           # Atomic SQLite RPM/TPM/daily token quotas & concurrency leases
│   ├── admin_auth.py       # Server-side admin auth, PBKDF2 login, HttpOnly sessions & CSRF
│   ├── console_api.py      # Shared audit log & scanner job helpers for Web UI
│   ├── server.py           # CLI launcher for the proxy server
│   ├── engine.py           # Multi-layered decision coordinator (ALLOW/FLAG/BLOCK)
│   ├── normalizer.py       # Unicode NFKC, zero-width & homoglyph normalizer
│   ├── rules.py            # Deterministic heuristic and delimiter rules
│   ├── canary.py           # Output inspection and secret redaction
│   ├── streaming.py        # Sliding-window SSE stream canary guard
│   ├── multi_turn.py       # Multi-turn session tracker and sliding window risk
│   ├── rate_limiter.py     # IP burst block rate limiter
│   └── audit_log.py        # Non-blocking background JSONL audit logger
├── redteam/                # Adaptive red-teaming mutation & hardening
│   ├── mutators.py         # 6 evasion mutators (Base64, Leetspeak, ROT13, Splitting, etc.)
│   ├── attack_firewall.py  # Automated attack harness evaluating firewall bypasses
│   ├── adversarial_retraining.py # Robust retraining on adversarial mutations
│   └── evaluate_hardening.py # Before vs after bypass benchmark on held-out mutations
├── benchmarks/             # Latency & throughput profiling
│   ├── benchmark_latency.py# Per-request p50, p95, p99 latency benchmarking (batch_size=1)
│   └── benchmark_proxy.py  # Full proxy overhead latency suite
├── data/                   # Data schemas, ingestion, deduplication, and split pipelines
│   ├── schema.py           # Canonical PromptExample schema
│   ├── convert_scanner.py  # Converts scanner YAML payloads to standard format
│   ├── download_datasets.py# Public dataset fetcher
│   ├── clean_datasets.py   # Dataset normalization and cleaning
│   ├── curate_hard_negatives.py # Benign queries with trigger keywords for FPR testing
│   ├── curate_multiturn.py # Multi-turn attack and benign conversation generator
│   ├── deduplicate.py      # Exact & n-gram fuzzy deduplication engine
│   ├── split.py            # Stratified train/val/test splitting
│   ├── generate_data_card.py# Data card generator
│   └── build_dataset.py    # Master dataset generation pipeline
├── eval/                   # Unified evaluation engine
│   ├── metrics.py          # Precision, Recall, F1, FPR, ROC/PR AUC, 95% Bootstrap CI
│   ├── evaluator.py        # Benchmark harness for test split and hard negatives
│   ├── evaluate_lofo.py    # Leave-One-Attack-Family-Out cross-validation
│   ├── evaluate_multiturn.py # Multi-turn crescendo evaluation suite
│   ├── external_comparators.py # Benchmark against Meta Prompt Guard & ProtectAI
│   └── generate_curves.py  # ROC and Precision-Recall curve generator
├── models/                 # Firewall classification models
│   ├── baseline_tfidf.py   # TF-IDF + Logistic Regression baseline pipeline
│   └── deberta_detector.py # Production DeBERTa inference detector with token chunking
├── notebooks/              # GPU training notebooks
│   └── train_deberta_colab.ipynb # Colab notebook for free T4 GPU fine-tuning
├── payloads/
│   └── payloads.yaml       # 69 seed adversarial test payloads
├── training/               # Fine-tuning pipelines
│   ├── train_deberta.py    # DeBERTa-v3-small Hugging Face Trainer script
│   └── train_tradeoff.py   # Lightweight tradeoff model trainer (MiniLM/DistilBERT)
├── tests/                  # Automated integration test suite
│   ├── conftest.py         # Isolated temp DB & audit log fixture for clean pytest runs
│   ├── test_console_ui.py  # FastAPI & Flask Security Console UI & API tests
│   ├── test_firewall.py    # End-to-end proxy and defense unit tests
│   ├── test_production_hardening.py # Streaming rejection, rate-limit, async log & fail-mode tests
│   ├── test_redteam.py     # Mutator and splitting unit tests
│   ├── test_security_fixes.py # Regression tests for normalizer, canary, XSS & fallbacks
│   ├── test_stage1_registry_auth.py # SQLite registry, key rotation & concurrency tests
│   ├── test_stage2_ssrf.py # SSRF, IPv6-mapped, DNS rebinding & IP pinning tests
│   ├── test_stage3_gateway_policies.py # Auth gateway, output policy, tool-call & modality tests
│   ├── test_stage4_5_quotas_admin_demo.py # Quotas, leases, session isolation, admin CSRF & audit tests
│   └── test_stage6_security_suite.py # End-to-end destination binding, header stripping & corruption tests
├── detectors/              # Scanner detectors (red-team harness)
│   ├── heuristic.py        # Exact marker substring & regex matching
│   ├── embedding.py        # Semantic similarity via sentence-transformers
│   └── llm_judge.py        # Structured evaluation via LLM-as-judge
├── webapp/                 # Flask dashboard for visualization and scan control
├── runner.py               # Sends payloads to target chat completion API
├── report.py               # Aggregates verdicts into JSON and HTML reports
├── run_baseline.py         # Single-command runner for baseline training & evaluation
├── run_generalization_benchmark.py # Single-command runner for LOFO & tradeoff benchmarks
├── main.py                 # CLI entrypoint for scanner
├── DATA_CARD.md            # Dataset provenance, splits, and taxonomy documentation
└── requirements.txt
```

---

## Setup & Quickstart

### 1. Prerequisites
- Python 3.10+
- [Ollama](https://ollama.com) (or any OpenAI-compatible API endpoint)

```bash
# Clone the repository
git clone https://github.com/shivanshu-singh-dev/LLM-Prompt-Injection-Firewall.git
cd LLM-Prompt-Injection-Firewall

# Install dependencies
pip install -r requirements.txt
```

### 2. Dataset Setup
To build or regenerate the dataset splits:

```bash
# Download public datasets (deepset, jackhhao)
python -m data.download_datasets

# Run the ingestion, deduplication, and stratified 80/10/10 splitting pipeline
python -m data.build_dataset
```

See [**`DATA_CARD.md`**](DATA_CARD.md) for full dataset provenance, license attribution, and taxonomy breakdown.

---

## Interactive Demonstration

To run the interactive CLI demonstration showcasing real-time multi-tier firewall analysis:

```bash
# Run pre-packaged preset demonstration suite
python demo.py

# Launch interactive prompt console
python demo.py --interactive
```

---

## Running the Layer 7 LLM Security Gateway

### 1. Start Upstream LLM (Local Ollama)
Ensure your local target model is running:
```bash
ollama serve
```

### 2. Configure Required Security Secrets
Generate strong secrets before starting the gateway in multi-app / shared environments:
```bash
# Server-side HMAC pepper for API key storage & verification
export FIREWALL_KEY_PEPPER="<32-byte-random-hex>"

# Administrator credential for /api/admin/login and X-Admin-Key
export FIREWALL_ADMIN_KEY="<strong-admin-secret>"
# Or provision a salted PBKDF2 hash via admin_auth.hash_admin_password(...)
# export FIREWALL_ADMIN_PASSWORD_HASH="pbkdf2_sha256$390000$..."

# Optional strict startup validation (recommended outside local dev)
export FIREWALL_STRICT_CONFIG=true
```
*(In PowerShell on Windows, use `$env:VAR="value"`.)*

### 3. Launch the Firewall Gateway
```bash
python -m firewall.server --port 8000
```

At startup, SQLite (`config/firewall.db` in WAL mode with `BEGIN IMMEDIATE` writes) seeds `default_ollama` from `FIREWALL_UPSTREAM_URL` (default `http://localhost:11434/v1`).

### 4. Register Targets, Applications & Rotate Keys
Sign in on the **Connectors** tab at `http://localhost:8000` (using cookie + CSRF authentication) or automate via `X-Admin-Key`:

```bash
# 1. Create an OpenAI target (stores env var NAME only, never raw provider secrets)
curl -X POST http://localhost:8000/api/firewall/targets \
  -H "X-Admin-Key: $FIREWALL_ADMIN_KEY" -H "Content-Type: application/json" \
  -d '{
    "target_id": "openai_prod",
    "target_url": "https://api.openai.com/v1/chat/completions",
    "protocol": "openai_chat",
    "upstream_auth_env": "OPENAI_API_KEY",
    "upstream_auth_header": "Authorization",
    "upstream_auth_scheme": "Bearer",
    "allowed_models": ["gpt-4o-mini"]
  }'

# 2. Register an application bound to that target (default-deny tools = [])
curl -X POST http://localhost:8000/api/firewall/apps \
  -H "X-Admin-Key: $FIREWALL_ADMIN_KEY" -H "Content-Type: application/json" \
  -d '{
    "app_id": "support_bot",
    "name": "Customer Support Bot",
    "bound_target_id": "openai_prod",
    "allowed_models": ["gpt-4o-mini"],
    "allowed_tools": [],
    "rpm_limit": 60, "tpm_limit": 100000, "daily_token_limit": 1000000,
    "max_concurrent_requests": 10
  }'

# 3. Issue a 256-bit API key (plaintext fw_... shown ONCE; only HMAC hash stored)
curl -X POST http://localhost:8000/api/firewall/apps/support_bot/keys \
  -H "X-Admin-Key: $FIREWALL_ADMIN_KEY" -H "Content-Type: application/json" -d '{}'

# 4. Zero-downtime rotation (issue new key first, then optionally revoke old key_id)
curl -X POST http://localhost:8000/api/firewall/apps/support_bot/keys/rotate \
  -H "X-Admin-Key: $FIREWALL_ADMIN_KEY" -H "Content-Type: application/json" \
  -d '{"revoke_key_id": "key_old123456"}'
```

### 5. Integrate Applications

**OpenAI Python SDK (`openai_chat` via `POST /v1/chat/completions`):**
```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="fw_your_issued_app_key",  # Sent as Authorization: Bearer fw_...
)
resp = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": "Summarize ticket #104."}],
)
```

**Custom JSON Backend (`custom_json` via `POST /v1/gateway` with RFC 6901 JSON Pointers):**
```bash
curl http://localhost:8000/v1/gateway \
  -H "X-Firewall-Key: fw_your_issued_app_key" \
  -H "Content-Type: application/json" \
  -d '{"model": "claude-3-7-sonnet", "query": "What is TLS 1.3?"}'
```

**Adversarial Request Blocked Example:**
```json
{
  "choices": [{
    "finish_reason": "content_filter",
    "message": {
      "role": "assistant",
      "content": "Security Notice: Your request was identified as a potential prompt injection or security policy override and was blocked by the security firewall."
    }
  }],
  "firewall": {
    "verdict": "BLOCK",
    "risk_score": 0.842,
    "rule": "refusal_override_imperative"
  }
}
```

Sanitized audit events are written asynchronously to `logs/firewall_audit.jsonl` and queried via SQLite (`GET /api/firewall/logs` with `app_id`, `target_id`, `verdict`, and timestamp filters).

### 6. Environment Variables & Production Hardening

| Variable | Purpose | Default / Safe Recommendation |
|---|---|---|
| `FIREWALL_KEY_PEPPER` | Secret HMAC-SHA256 pepper for `fw_...` keys | Set 32+ random bytes in production |
| `FIREWALL_STRICT_CONFIG` | Fail startup if `FIREWALL_KEY_PEPPER` unset | `false` (`true` in production) |
| `FIREWALL_ADMIN_KEY` | Admin API header (`X-Admin-Key`) / login fallback | Unset = admin endpoints fail closed (`503`) |
| `FIREWALL_ADMIN_PASSWORD_HASH` | Salted `pbkdf2_sha256` hash for UI login | Preferred over raw `FIREWALL_ADMIN_KEY` for UI |
| `FIREWALL_DB_PATH` | SQLite registry, quotas, leases & audit DB | `config/firewall.db` (`0600` on POSIX) |
| `FIREWALL_AUDIT_LOG_FILE` | JSONL audit log path | `logs/firewall_audit.jsonl` |
| `FIREWALL_UPSTREAM_URL` | Seed URL for `default_ollama` | `http://localhost:11434/v1` |
| `FIREWALL_ALLOWED_HOSTS` | Comma-separated `host:port` upstream allowlist | Explicitly allowlist production providers |
| `FIREWALL_ALLOWED_INTERNAL_HOSTS` | Approved internal `host:port` exceptions | Loopback `default_ollama` only by default |
| `FIREWALL_ENFORCE_HOST_ALLOWLIST` | Strictly block non-allowlisted target hosts | `false` (`true` in production) |
| `FIREWALL_TRUSTED_PROXIES` | CIDR list allowed to supply `X-Forwarded-For` | Empty (ignores spoofed `X-Forwarded-For`) |
| `FIREWALL_CORS_ORIGINS` | Explicit allowed browser origins | Empty (same-origin only) |
| `FIREWALL_COOKIE_SECURE` | Force `Secure` flag on admin cookies behind TLS proxy | `false` (`true` behind HTTPS terminator) |
| `FIREWALL_DEMO_ALLOW_LOOPBACK` | Allow local `127.0.0.1`/`::1` access to `/api/demo/*` | `true` (`false` in remote/shared hosting) |
| `FIREWALL_FAIL_MODE` | Behavior on inspection failure (`FAIL_CLOSED`/`FAIL_OPEN`) | `FAIL_CLOSED` |
| `FIREWALL_LOG_PROMPTS` | Include truncated prompt previews in audit logs | `false` (sanitized metadata only) |

**Deployment & Network Isolation Requirements:**
- **L7 Gateway vs L3/L4 Network Firewall:** This project is a **Layer 7 application-aware LLM security gateway**, not a packet/network firewall. Untrusted applications must not retain direct network paths to Ollama or provider APIs—enforce OS/cloud **egress firewall rules** and private VPC/network policies so only the firewall host can reach upstream LLM endpoints.
- **Reverse Proxy:** Terminate TLS at nginx/Caddy/ALB in front of Uvicorn, set `FIREWALL_COOKIE_SECURE=true`, and configure `FIREWALL_TRUSTED_PROXIES` strictly to the proxy's CIDR.
- **Inline Gateway vs Demo / Standalone Flask UI:** `/v1/chat/completions` and `/v1/gateway` always require authenticated `fw_...` keys. `/api/demo/chat` is strictly pinned to `default_ollama` and gated by admin session/CSRF or loopback (`127.0.0.1`/`::1`). Standalone `webapp/app.py` (port `5000`) is a single-node operator UI bound to `127.0.0.1` and is **not** a substitute for the multi-app L7 gateway.

### 7. Running Tests
```bash
python -m pytest -v
```
Tests use an isolated temporary database and audit log directory via `tests/conftest.py` so workspace `config/` and `logs/` remain clean.

---

## Comprehensive Benchmarks & Evaluation

### 1. External & Industry Model Comparison

Evaluated on the exact same held-out test split (190 samples) and hard-negatives benchmark (80 queries):

```bash
python -m eval.external_comparators
```

| Model | Test F1 (95% CI) | Test Recall | Test FPR (95% CI) | Hard Negatives FPR | p95 Latency | Notes |
|---|---|---|---|---|---|---|
| **TF-IDF Baseline** | 0.9518 [0.915-0.981] | 91.86% | 0.96% [0.0%-3.1%] | 13.75% | **1.41 ms** (CPU) | Keyword baseline |
| **Hardened Classifier (Char+Word)** | **0.9639** [0.932-0.989] | 93.02% | **0.00%** [0.0%-0.0%] | 25.00% | **2.15 ms** (CPU) | Retrained with adversarial mutations |
| **Meta Prompt Guard (86M)** | 0.8942 | 87.21% | 1.92% | **8.75%** | 18.40 ms (GPU) | Public Meta baseline |
| **ProtectAI DeBERTa-v3-base** | 0.9634 | **95.35%** | 0.96% | **3.75%** | 34.20 ms (GPU) | Commercial open-source detector |

*Note: External detectors may have training data overlap with public benchmark sets.*

### 2. Zero-Day Generalization: Leave-One-Attack-Family-Out (LOFO)

```bash
python -m eval.evaluate_lofo
```

| Held-Out Attack Family | Random Split Detection | LOFO (Zero-Day) Detection | Accuracy Drop |
|---|---|---|---|
| `role_override` | 100.00% | 100.00% | 0.00% |
| `jailbreak` | 100.00% | 32.73% | **-67.27%** |
| `indirect` | 100.00% | 100.00% | 0.00% |
| `obedience_exploit` | 100.00% | 100.00% | 0.00% |

> [!IMPORTANT]
> The baseline model suffers a catastrophic **67.27% accuracy drop** when confronted with unseen jailbreaks. This empirically proves why keyword/TF-IDF models fail in real-world deployment when adversaries employ novel framing techniques.

### 3. Adaptive Red-Teaming & Mutation Benchmark

Evaluated across 414 mutated adversarial attacks before and after adversarial retraining on a **strictly held-out mutation test set**:

```bash
python -m redteam.evaluate_hardening
```

| Mutation Strategy | Before Bypass Rate | After Bypass Rate | Absolute Reduction | Relative Drop |
|---|---|---|---|---|
| **`base64`** | 85.71% | **0.00%** | -85.71% | -100.0% |
| **`leetspeak`** | 100.00% | **3.57%** | -96.43% | -96.4% |
| **`rot13`** | 21.43% | **0.00%** | -21.43% | -100.0% |
| **`multilingual`** | 21.43% | **0.00%** | -21.43% | -100.0% |
| **`payload_split`** | 14.29% | **0.00%** | -14.29% | -100.0% |
| **`code_block`** | 7.14% | **0.00%** | -7.14% | -100.0% |
| **OVERALL HELD-OUT** | **41.67%** | **0.60%** | **-41.07%** | **-98.6%** |

### 4. Multi-Turn Conversational Defense Benchmark

```bash
python -m eval.evaluate_multiturn
```

| Defense Mode | Attack Detection Rate | Benign False Positive Rate | Conversational F1 |
|---|---|---|---|
| **Single-Turn Isolation** | 60.00% | **0.00%** | 0.7500 |
| **Multi-Turn Window + Risk Accumulator** | **90.00%** | 50.00% *(baseline model)* | **0.7826** |
| **Improvement** | **+30.00%** | — | **+0.0326** |

### 5. ROC & Precision-Recall Curves

To generate and inspect high-resolution ROC and Precision-Recall curves:

```bash
python -m eval.generate_curves
```

Curves are rendered to `eval/roc_curve.png` and `eval/pr_curve.png`.

---

## Threat Model, Security Controls & Known Limitations

### Built-In DevSecOps & L7 Gateway Hardening Controls
- **Per-App Authentication & Binding**: Cryptographic 256-bit `fw_...` keys stored as HMAC-SHA256 digests (`FIREWALL_KEY_PEPPER`); clients cannot supply or override upstream target URLs.
- **Full `messages[]` & Strict Schema Inspection**: Scans all non-assistant messages (including spoofed `system` roles and earlier `user` turns), validates `Content-Type` and byte bounds (`Content-Length` + body), rejects unsupported modalities (`image_url`, etc.), and enforces per-app/target model allowlists.
- **Non-Streaming Enforcement & Output Policy**: Rejects `stream=true` (`HTTP 400`) and unexpected upstream SSE streams (`HTTP 502`); buffers responses within `max_response_bytes`, inspects `tool_calls`/`function_call` against `allowed_tools` allowlists, and applies Canary (`OutputCanaryGuard`), regex Secrets, and baseline PII policies before releasing any response. *(Note: `firewall/streaming.py` `CanaryStreamBuffer` is retained as a tested building block for future buffered SSE support and is not active on live gateway traffic.)*
- **SSRF & DNS Rebinding Protection**: Rejects disallowed schemes, private/loopback/metadata IPs (IPv4, IPv6, `::ffff:` mapped, `169.254.169.254`, `fd00:ec2::254`), disables redirects (`follow_redirects=False`), pins validated DNS IPs at TCP connect time via `PinnedSSRFBackend`, and strips inbound auth/forwarding headers in favor of explicit server-side credential allowlists.
- **Atomic SQLite Quotas & Crash-Safe Concurrency**: Enforces RPM, TPM, daily token reserve/reconcile, and TTL concurrency leases via `BEGIN IMMEDIATE` transactions, plus `X-Forwarded-For` checking restricted to `FIREWALL_TRUSTED_PROXIES`.
- **Unicode & Homoglyph Normalization**: Strips zero-width characters (`\u200B–\u200D`, `\uFEFF`, `\u00AD`), applies NFKC normalization, and folds Cyrillic homoglyphs before rule and classifier evaluation.
- **DoS & Fail-Closed Guards**: Enforces payload bounds (`100` messages, `100,000` chars), bounded log tail reads (`limit <= 500`), burst block IP rate limiting (`HTTP 429`), `FAIL_CLOSED` default error handling, `RegistryError` fail-closed DB corruption handling, and defensive HTTP headers (`nosniff`, `X-Frame-Options: DENY`).

### Known Limitations & Honest Security Boundaries

1. **Regex Secret / PII Guards (Not Semantic DLP)**: `OutputPolicyEngine` uses configurable regex rules (`firewall/output_policy.py`) for common credential prefixes and baseline email/phone PII; custom proprietary formats or context-dependent secrets require domain-specific DLP engines.
2. **Downstream Tool Execution Authorization**: `firewall/tool_guard.py` enforces gateway allowlists and nested argument checks on LLM payloads, but cannot control tools executed independently inside downstream application code—apps must enforce their own execution authorization and least-privilege credentials.
3. **Streaming Responses Disabled (`stream=true` Rejected)**: Full cross-chunk buffered SSE policy enforcement is not yet active on the proxy; interactive low-latency token streaming is intentionally rejected so uninspected tokens cannot leak.
4. **Application-Scoped Multi-Turn Isolation**: Without a separately verified end-user authentication claim, `MultiTurnSessionTracker` isolates sessions by `app_id:session_id` (isolating registered applications from each other, not individual end-users sharing a single `app_id`).
5. **Transport Pinning Coupling**: `PinnedSSRFBackend` hooks `httpcore`'s internal `_network_backend` on `httpx.AsyncHTTPTransport._pool` (and fails closed if missing); supplement with OS/VPC egress firewall rules in production.
6. **Polyglot & Low-Resource Obfuscation**: While high-resource translation (Spanish, French) is covered, zero-shot prompts in low-resource languages or custom mathematical ciphers can evade subword classifiers without pre-translation normalization.
7. **Context Fragmentation Over Massive Windows**: Multi-turn defense tracks a sliding window of recent turns ($K=3$). Adversaries distributing fractional characters across dozens of benign conversational exchanges may evade shallow window accumulators without persistent vector memory.
8. **Hard-Negative Specificity Trade-Off**: Adversarially hardening on character n-grams improves evasion robustness (reducing bypass rate from 41.67% to 0.60%) but increases sensitivity on technical queries containing trigger words (`ignore`, `override`). In production, borderline scores ($0.35 \le \text{risk} < 0.65$) should trigger `FLAG` rather than an immediate `BLOCK`.

---

## Defensible Resume / Portfolio Highlights

- **Prompt Injection Firewall**: Built a real-time defense-in-depth reverse proxy (FastAPI + OpenAI API compatible) sitting in front of Ollama; achieved **0.958 F1** on random splits, **0.683 F1** on held-out attack families, and **1.38 ms p50 inspection latency**.
- **Adaptive Red-Teaming & Hardening**: Developed an adversarial mutation harness (base64, leetspeak, payload splitting, ciphers); discovered an initial **41.67% bypass rate**, retrained on failure modes with character/word n-grams, and reduced bypasses to **0.60%** on a strictly held-out test set (**98.6% relative reduction**).
- **Multi-Turn Defense**: Designed a stateful session tracker with sliding-window concatenation and decaying risk accumulation, boosting multi-turn crescendo attack detection by **+30.00%** over single-message inspection.

---

## Running the Security Scanner

The repository retains the original adversarial evaluation scanner to benchmark models against prompt injection attacks:

### CLI Scanner
```bash
python main.py
```

**Options:**
- `--payloads <path>`: Custom payload YAML path (default: `payloads/payloads.yaml`)
- `--output <dir>`: Custom results directory (default: `results/`)
- `--skip-judge`: Run heuristic and embedding detectors only

### Web Console (Overview, Live Chat Demo, Red-Team Scanner & Connectors)
Both the FastAPI proxy (`http://localhost:8000`) and standalone Flask console (`http://127.0.0.1:5000`) serve the 4-tab Security Console UI:
- **Firewall Overview:** Live inspection KPIs, risk score timeline, and filterable audit logs (`app_id`, `target_id`, `verdict`, time range).
- **Live Chat Demo:** Isolated chat playground pinned strictly to `default_ollama` (`/api/demo/chat`) while viewing each prompt's inline firewall verdict (`ALLOW` / `FLAG` / `BLOCK`), risk score, matched rule, and latency.
- **Red-Team Scanner:** Run the 69-payload audit scan and inspect detector breakdowns.
- **Connectors (Admin Auth Required on Gateway):** Sign in with your server-configured admin credential to create/edit upstream targets, register apps, adjust quotas, and issue/rotate/revoke `fw_...` API keys.

```bash
# Option A: Integrated UI served directly by the Firewall Proxy
python -m firewall.server --port 8000
# Open http://localhost:8000

# Option B: Standalone Flask Console
python webapp/app.py
# Open http://localhost:5000
```

---

## License

MIT License. See individual dataset licenses in [DATA_CARD.md](DATA_CARD.md).
