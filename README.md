# Gemini 4 Argon Reference Implementations

Four standalone reference implementations, migrated to **Gemini 4 Argon**
(`gemini-4-argon`) and the **Interactions API** (`google-genai` >= 3.5.0).

| Implementation | What it shows | Runs offline? |
| :--- | :--- | :--- |
| [search_grounding](search_grounding/README.md) | Grounded answers with the Google Search tool, inline citations as footnotes, title/follow-up extraction | Unit tests |
| [code_analysis](code_analysis/README.md) | Whole-repository analysis in the 1M-token context window: bug hunting, function calling, changelogs | Unit tests (incl. local git) |
| [eval_pipeline](eval_pipeline/README.md) | Batch inference + pairwise LLM-as-a-judge; compares Argon's thinking levels | Unit tests |
| [orchestration](orchestration/README.md) | Model routing, semantic cache, guardrails, failover, telemetry | Unit tests + full mock simulation |

Each folder is self-contained: one Python file, its own `requirements.txt`, and
a README. The files intentionally duplicate a few small helpers (client factory,
retry policy) so that any one of them can be copied out on its own.

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate     # Python 3.11+
pip install -r search_grounding/requirements.txt
export GEMINI_API_KEY="..."                             # https://aistudio.google.com/apikey

python search_grounding/search_grounding.py test        # offline unit tests
python search_grounding/search_grounding.py demo        # live run against gemini-4-argon
```

Every implementation follows the same CLI conventions:

* `test` runs the embedded unit tests. They need no API key, no network, and
  no third-party packages.
* Models are configurable. `search_grounding` and `code_analysis` take
  `--model` / `--thinking-level` (or the `GEMINI_MODEL` /
  `GEMINI_THINKING_LEVEL` environment variables). `eval_pipeline` configures
  models per contestant and judge (`--contestant`, `--judge-model`).
  `orchestration` configures them per tier (`--premium-model`,
  `--utility-thinking`, ...). `GEMINI_MODEL` also sets the default for the eval
  judge and the orchestration tiers; eval contestants are only set with
  `--contestant`.
* Exit codes: `0` success, `1` runtime failure, `2` configuration error (for
  example, a missing API key), `130` interrupted.

## Authentication and backends

| Backend | Environment |
| :--- | :--- |
| Gemini Developer API (default) | `GEMINI_API_KEY` |
| Gemini Enterprise Agent Platform (formerly Vertex AI) | `GEMINI_BACKEND=enterprise`, `GOOGLE_CLOUD_PROJECT`, optionally `GOOGLE_CLOUD_LOCATION` (default `global`), and Application Default Credentials (`gcloud auth application-default login`) |

> [!NOTE]
> Google documents Gemini 4 Argon as available through the Gemini API and AI
> Studio. If you use the Agent Platform backend, confirm that the model is
> enabled for your project and location.

## What changed in the migration

All four implementations apply the same Gemini 4 Argon checklist:

* **API:** `generate_content` / `vertexai.generative_models` / `ChatModel` →
  `client.interactions.create(...)` with plain-dict requests. Responses are read
  from `interaction.steps` / `interaction.output_text`.
* **Model:** `gemini-1.5-*`, `gemini-2.0-*`, `chat-bison`, GPT-3.5/4 →
  `gemini-4-argon`.
* **Sampling parameters removed:** `temperature`, `top_p`, `top_k` (Argon
  ignores them). **`thinking_level`** (`low` / `medium` default / `high`) is
  now the main quality/latency/cost control.
* **`max_output_tokens`:** Argon spends part of this budget on thinking, so it
  is never set below 32,768. Input, thinking and output share one 1,048,576-token
  window.
* **No explicit context caching:** Argon only supports *implicit* caching.
  `code_analysis` orders its prompts so implicit caching can work.
* **Timeouts:** 15-minute request timeouts, as Google recommends for hard
  prompts on Gemini 4 models.
* **Retries:** exponential backoff with jitter, applied only to transient
  errors: 408/429/5xx, timeouts, connection failures (including the SDK's
  status-less connection errors), and interactions that end with
  `status="failed"`, which Google's guidance says to retry. Configuration and
  permission errors fail fast.
* **`store=False`:** every call is single-turn and stateless, so interactions
  are not retained server-side. Turn this on if you want runs to show up in
  the AI Studio logs.
* **Executable scaffolding:** argparse CLIs, no work done at import time,
  logging to stderr, embedded tests, per-implementation requirements.

Each README has a "Migration notes" section listing that implementation's bug
fixes and behavior changes.

## Running all tests

```bash
( for d in search_grounding code_analysis eval_pipeline orchestration; do
    (cd "$d" && python3 "$d.py" test) || exit 1   # non-zero exit if any suite fails (CI-safe)
  done )
```

## References

* [What's new in Gemini 4 Argon](https://aistudio.google.com/docs/whats-new-gemini-4-argon)
* [Interactions API overview](https://aistudio.google.com/docs/interactions-overview)
* [Thinking](https://aistudio.google.com/docs/thinking) · [Long decode](https://aistudio.google.com/docs/long-decode) · [Pricing](https://aistudio.google.com/docs/pricing)
