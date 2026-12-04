# Gen AI Orchestration Engine: Gemini 4 Argon

> [!NOTE]
> **Refactored for Gemini 4.** The original only simulated `Gemini-1.5-Pro`
> and `Gemini-1.5-Flash` tiers with mock providers, and both models are now
> shut down. It now runs on **Gemini 4 Argon** (`gemini-4-argon`) through the
> Interactions API, with Argon thinking levels as the premium and utility
> tiers. The mock mode is kept for offline runs. See
> [Deprecated and legacy APIs removed](#deprecated-and-legacy-apis-removed).

A reference orchestration layer in front of Gemini 4 Argon that combines
**model routing**, a **semantic cache**, an **active guardrails pipeline**,
**retries with failover**, and **telemetry**. It runs in two modes:

* `mock`: simulated providers with injected rate limits, timeouts and latency.
  Fully offline. This is the original demo.
* `live`: real `gemini-4-argon` calls through the Interactions API.

```mermaid
flowchart LR
    P["prompt"] --> IG{"input guardrails"}
    IG -- blocked --> X["GuardrailViolation<br/>(no model call)"]
    IG --> C{"semantic cache<br/>TF-IDF cosine >= 0.85"}
    C -- hit --> R["response"]
    C -- miss --> RT{"router"}
    RT -- "complex / premium" --> PR["premium tier<br/>gemini-4-argon @ high"]
    RT -- default --> UT["utility tier<br/>gemini-4-argon @ low"]
    PR -- "429 / 5xx / timeout" --> UT
    PR --> OG{"output guardrails<br/>JSON + safety"}
    UT --> OG
    OG --> CI["cache insert + cost accounting"] --> R
```

## Routing with thinking levels

With Gemini 4 Argon, both tiers default to the **same model** and differ by
`thinking_level`, which is Argon's main control over quality, latency and
token spend:

| Tier | Default | Used for |
| :--- | :--- | :--- |
| premium | `gemini-4-argon` @ `high` | Prompts containing `complex`, or `require_premium=True` |
| utility | `gemini-4-argon` @ `low` | Everything else, and as the premium tier's failover target |

Any tier can point at another model (`--utility-model gemini-4-hydrogen` is a
common cost optimization). Prompts that ask for JSON are sent with **JSON
mode** (`response_format` with `mime_type: application/json`), so the JSON
guardrail validates a structured response rather than relying on the prompt
alone.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate   # Python 3.11+
pip install -r requirements.txt     # only needed for live mode
export GEMINI_API_KEY="..."         # only needed for live mode
```

Mock mode and the tests use only the Python standard library.

## Usage

```bash
python orchestration.py demo                         # unit tests + 40-request mock simulation (original demo)
python orchestration.py simulate --mode mock --requests 200 --workers 8 --seed 7
python orchestration.py simulate --mode live         # 10 real requests, premium=high / utility=low
python orchestration.py simulate --mode live --utility-model gemini-4-hydrogen
python orchestration.py query "complex: design a sharding strategy for a global Spanner deployment"
python orchestration.py query "Summarize vector clocks" --premium
python orchestration.py test                         # offline unit tests
```

The simulation warms the cache with two queries, then fires concurrent
requests drawn from the original template set: cache-hit targets, complex
prompts, JSON prompts, utility prompts, and one hostile prompt. It then prints
the dashboard (example from `simulate --mode mock --seed 7`; numbers can vary
slightly between runs because requests race concurrently):

```text
================================================================
TELEMETRY ANALYTICS DASHBOARD  [mock]
================================================================
Total Handled Transactions:      40
Semantic Cache Hits (Free):      24 (60.0% hit-rate)
Semantic Cache Misses:           14 (35.0%)
Input Guardrail Blocks:          2
Premium / Utility Invocations:   7 / 7
Failovers Gracefully Handled:    0
Provider 429 / Timeout Events:   0 / 1
Output Guardrail Faults:         0
Answered Requests:               38/40 (95.0%)
Unanswered by cause:             {'GuardrailViolationException': 2}
----------------------------------------------------------------
p50 / p90 / p99 Transaction Latency ...
----------------------------------------------------------------
Total API Spend (estimated):     $0.049712
Unoptimized spend reference:     $0.252869  (every request on the premium tier)
Enterprise Budget Preservation:  $0.203157 (80.3% Saved)
================================================================
```

`simulate` exits with `1` only if *no* request was answered (for example, a
wrong model name or missing quota). Partial failures are expected in a stress
test and are shown in the dashboard.

Costs are **estimates**, computed from real token usage in live mode and from
simulated usage in mock mode. They use `PRICING_USD_PER_MTOK`: Argon is $4 per
1M input tokens and $20 per 1M output tokens after its introductory period, and
thinking tokens are billed as output. Every model call is counted, including
responses that the output guardrails then reject. Check the
[pricing page](https://aistudio.google.com/docs/pricing) for current prices.

## Components

| Component | Notes |
| :--- | :--- |
| `GeminiInteractionsProvider` | Calls `interactions.create` and **fails fast**. Errors map onto the orchestration taxonomy: 429 → `ProviderRateLimitException`; 408/5xx/timeouts/connection failures/failed interactions → `ProviderTimeoutException`; other 4xx → `ProviderRequestException` (not retried) |
| `DynamicGenAIOrchestrator` | Runs guardrails → cache → route → retries/failover → guardrails → cache insert. Failover to another provider happens immediately; retrying the *same* provider uses exponential backoff with jitter |
| `ThreadSafeSemanticCache` | Dependency-free sparse TF-IDF, partitioned into `<tier>/<format>` namespaces. A JSON request never gets a cached text answer, and a premium request never gets a utility (or failover) answer. Cached answers are re-checked against the output guardrails before they are served, and replaced by the fresh answer if they fail. Query terms that are new to the cache count toward the query's norm, so a query that adds substantial new content does not match on the overlap alone |
| `TokenBucketRateLimiter` | Client-side QPS limit per tier, on a monotonic clock |
| `ContentSafetyEvaluator` / `JSONFormatEvaluator` | `check_input` (pre-flight) and `evaluate` (output) hooks |

## Deprecated and legacy APIs removed

The original made no API calls: it only simulated two model tiers with mock
providers. No SDK functions had to be removed. What changed is the shut-down
models it simulated.

| Removed from the original | Status | Replaced with |
| :--- | :--- | :--- |
| Mock tiers `Gemini-1.5-Pro` (premium) and `Gemini-1.5-Flash` (utility), with flat per-token prices | Models **shut down** | `gemini-4-argon` at `high` thinking (premium) and at `low` thinking (utility), called through `client.interactions.create` in live mode, with costs from real token usage |

## Migration notes

Other changes compared with the original mock-only demo:

* **The file did not run before.** `numpy` was never imported, and an `np.ndarray`
  return annotation raised `NameError` at import time. `logger` was undefined,
  so the failover path would also have crashed.
* **Real model support:** added `GeminiInteractionsProvider` (`gemini-4-argon`,
  JSON mode, usage-based cost accounting) and the `live` mode. The mock
  providers now simulate Argon's tiers (`high` vs `low` thinking).
* **Bug fix: requests could silently return `None`.** If failover happened on the
  final attempt, the loop exited without raising. Exhausted attempts now always
  raise the last error.
* **Guardrails fix:** input checks now run *before* the cache and the model.
  Previously a hostile prompt cost a model call, and cache hits bypassed the
  guardrails entirely. Cached answers are now re-validated for the prompt
  they are served to, and the cache is partitioned by tier and output format.
* **Cache correctness:** out-of-vocabulary query terms were ignored, so
  "What is storage config for Bigtable *and how do I tune Spanner replication
  lag?*" matched a cached Bigtable-only answer with similarity 0.87. It now
  scores 0.39 and misses.
* **Telemetry fixes:** the misleading "Uptime" metric (it counted guardrail
  blocks as downtime) became "Answered Requests" with a per-cause breakdown.
  Exceptions are tallied instead of silently swallowed, and warm-up queries are
  excluded from the dashboard. Spend now includes calls whose output was
  rejected by the guardrails, since those calls are still billed.
* **Dependencies:** numpy was replaced by a dependency-free implementation. The
  percentiles match `numpy.percentile`'s linear method. Interface change:
  `BaseModelProvider.generate()` now returns a `ProviderResponse` (text, tier,
  tokens, cost) instead of a bare string. Metric names `pro_*` / `flash_*`
  became `premium_*` / `utility_*`.
