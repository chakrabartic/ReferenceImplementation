# Grounding with Google Search: Gemini 4 Argon

> [!NOTE]
> **Refactored for Gemini 4.** This implementation originally ran on
> `gemini-2.0-flash-001` (now shut down) through the legacy `generate_content`
> API on Vertex AI. It now runs on **Gemini 4 Argon** (`gemini-4-argon`)
> through the Interactions API. See
> [Deprecated and legacy APIs removed](#deprecated-and-legacy-apis-removed).

A reference grounding engine. A templated prompt (the user's query, a
locally retrieved answer, and today's date) is sent to `gemini-4-argon` with
the built-in `google_search` tool enabled. The grounded answer is then
post-processed into a structured result:

| Field | Description |
| :--- | :--- |
| `output_text` | The Markdown answer with numbered footnotes (`... formed in 1997. [1]`), minus the title and follow-ups |
| `title` | The H1 title the prompt asks for |
| `followup_questions` | Bullets under `## Followup Questions` |
| `results` | Cited sources: `{number, url, title}`, numbered in reading order and deduplicated |
| `keywords` | The Google Search queries the model ran |
| `search_suggestions` | HTML for the Search suggestions widget (see the requirement below) |
| `metadata` | Interaction id, status, model, thinking level, latency, attempts, and input/output/thought/tool/cached token counts |

> [!IMPORTANT]
> When grounding with Google Search returns Search suggestions, production
> applications **must display them**. See the
> [Grounding with Google Search terms](https://aistudio.google.com/docs/terms#grounding-with-google-search).
> The text output only reports how many widgets were returned; use `--json` to get the HTML.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate   # Python 3.11+
pip install -r requirements.txt
export GEMINI_API_KEY="..."
```

To use Agent Platform instead, see [authentication](../README.md#authentication-and-backends).

## Usage

```bash
python search_grounding.py demo                 # both reference scenarios
python search_grounding.py demo --case 2        # the multi-byte Japanese travel scenario only
python search_grounding.py ask --query "When is Coldplay's next concert in Seoul?" \
    --local-answer "Saved ticket: Goyang Stadium, May 1st, seats 15A/15B"
python search_grounding.py ask --query "..." --json > result.json
python search_grounding.py demo --thinking-level low   # trade reasoning depth for latency
python search_grounding.py test                 # offline unit tests (no key, no network)
```

## How it works

```mermaid
flowchart LR
    A["Prompt template<br/>query + local answer + date"] --> B["interactions.create<br/>gemini-4-argon + google_search"]
    B --> C["steps[]"]
    C --> D["google_search_call<br/>queries"]
    C --> E["google_search_result<br/>search_suggestions HTML"]
    C --> F["final model_output text<br/>+ url_citation annotations"]
    F --> G["footnote insertion<br/>byte offsets, UTF-8 safe"]
    G --> H["follow-up and title extraction"]
```

* **Citations:** the Interactions API attaches `url_citation` annotations
  (`url`, `title`, `start_index`, `end_index`) directly to the answer's text
  block. Markers go at each `end_index`. Citations that end at the same offset
  are merged (`[1][2]`). A marker never lands after trailing whitespace or a
  newline, so it can't break the next heading.
* **Offsets are UTF-8 byte offsets** (per the SDK schema), the same convention
  as the original `groundingSupports` segments. Offsets are snapped to character
  boundaries, so a marker can never split a multi-byte character. This is
  covered by Japanese test cases. If you ever see misplaced markers on
  non-ASCII answers, set `GroundingConfig(citation_offset_unit="chars")`.
* **Final answer selection** works the way the SDK computes
  `interaction.output_text`: it takes the trailing text after the last tool
  call, so preamble such as "Let me search..." is not cited or returned.

## Configuration (`GroundingConfig`)

| Field | Default | Notes |
| :--- | :--- | :--- |
| `model_name` | `gemini-4-argon` | `--model` / `GEMINI_MODEL` |
| `thinking_level` | `medium` | `low` / `medium` / `high`. Try `low` for latency-sensitive traffic, and validate it with your own evals |
| `max_output_tokens` | `32768` | Thinking and the answer share this budget. Values below 32,768 log a warning |
| `store` | `False` | Single-turn, so nothing is retained server-side |
| `request_timeout_s` | `900` | Google recommends 15 minutes or more for Gemini 4 models |
| `safety_settings` | four categories `off` | **Mirrors the original implementation.** Review against your policies; `()` uses the API defaults |
| `citation_offset_unit` | `bytes` | See "How it works" above |
| `retry` | 3 attempts, 1s initial delay, ×2 backoff | Transient errors (429/5xx, connection failures) and `status="failed"` interactions. `cancelled` is not retried |

## Deprecated and legacy APIs removed

| Removed from the original | Status | Replaced with |
| :--- | :--- | :--- |
| Model `gemini-2.0-flash-001` | **Shut down** | `gemini-4-argon` |
| `client.models.generate_content()` | **Legacy.** Still supported, but Google recommends the Interactions API | `client.interactions.create()` |
| `types.GenerateContentConfig`, `types.Tool(google_search=types.GoogleSearch())`, `types.Content`, `types.Part.from_text()`, `types.SafetySetting` | **Legacy** generateContent request types | Plain-dict request fields: `input`, `tools=[{"type": "google_search"}]`, `generation_config`, `safety_settings=[{"type": ..., "threshold": ...}]` |
| `response.candidates[0].grounding_metadata` (`grounding_chunks`, `grounding_supports`, `web_search_queries`) | **Legacy** generateContent response format | Inline `url_citation` annotations on the answer text, plus the `google_search_call` / `google_search_result` steps |
| `response.usage_metadata` (`prompt_token_count`, `candidates_token_count`), `response.model_version` | **Legacy** generateContent response format | `interaction.usage` (`total_input_tokens`, `total_output_tokens`, `total_thought_tokens`, ...), `interaction.model` |
| `temperature`, `top_p` | **Deprecated** in the Interactions API, and ignored by Gemini 4 Argon | `thinking_level` (`low` / `medium` / `high`) |

## Migration notes

Other changes compared with the original implementation:

* **The file did not run before.** Broken indentation in `parse_response`
  caused a `SyntaxError: 'return' outside function`. The retry `except` block
  was also mis-indented (it referenced an unbound `e`). `unittest`, `display`
  and `Markdown` were used without being imported.
* **Output budget:** `max_output_tokens` went from 8,192 to 32,768, because
  thinking now shares that budget.
* **New output field:** `search_suggestions`, so production UIs can meet the
  display requirement. `followup_questions` is now always a list.
  `metadata` uses the Interactions usage names (`input_tokens`,
  `output_tokens`, `thought_tokens`, `tool_use_tokens`, `cached_tokens`,
  `total_tokens`).
* **Robustness:** byte-offset slicing snaps to UTF-8 boundaries instead of
  inserting U+FFFD replacement characters. Footnote markers are stripped from
  the extracted title and follow-up questions. Only transient errors and
  failed interactions are retried. Credentials are checked before the first
  request. Unexpected errors in one demo case no longer stop the next one.
* **Scaffolding:** the `genai.Client(vertexai=True, ...)` client with a
  hard-coded GCP project was replaced by environment-based configuration (the
  Gemini Developer API by default, Agent Platform with
  `GEMINI_BACKEND=enterprise`). Tests and live calls no longer run at import
  time. IPython display calls were replaced by a CLI with text or `--json`
  output.
* **Unchanged:** the AndesGPT prompt template (verbatim) and both demo
  scenarios.
