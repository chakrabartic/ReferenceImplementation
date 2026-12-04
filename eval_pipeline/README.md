# LLM Evaluation Pipeline: Gemini 4 Argon

> [!NOTE]
> **Refactored for Gemini 4.** This pipeline originally compared Google's
> pre-Gemini PaLM 2 `chat-bison` models (now discontinued), GPT-3.5 and
> Mistral, with GPT-4 as the judge. It used the deprecated Vertex AI
> `language_models` SDK, the pre-1.0 OpenAI SDK and deprecated LangChain
> integrations. It now runs entirely on **Gemini 4 Argon** (`gemini-4-argon`)
> through the Interactions API, for both the contestants and the judge. See
> [Deprecated and legacy APIs removed](#deprecated-and-legacy-apis-removed).

Batch inference across several **contestants** (model + thinking-level
configurations), followed by a **pairwise LLM-as-a-judge** evaluation with
Gemini 4 Argon and structured output.

The default experiment answers a question Google explicitly recommends asking
for Argon: *which thinking level is good enough for my prompts?*
It compares `gemini-4-argon` at `low`, `medium` and `high` and reports win
rates alongside latency and token spend, so you can pick the lowest level that
meets your quality bar.

```mermaid
flowchart LR
    A["Prompts<br/>CSV or BigQuery"] --> B["Inference<br/>contestants x prompts<br/>thread pool"]
    B --> C[("checkpoint.csv")]
    B --> D["Pairwise judge<br/>gemini-4-argon<br/>JSON verdict, A/B and B/A"]
    D --> C
    D --> E["eval_results.csv<br/>summary.json<br/>BigQuery (optional)"]
```

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate   # Python 3.11+
pip install -r requirements.txt
export GEMINI_API_KEY="..."
# BigQuery only: pip install google-cloud-bigquery && gcloud auth application-default login
```

## Usage

```bash
python eval_pipeline.py run                                       # sample_prompts.csv, Argon low/medium/high
python eval_pipeline.py run --input my_prompts.csv --limit 50 --max-workers 8
python eval_pipeline.py run --system-prompt "Answer in at most 3 sentences."
python eval_pipeline.py run --contestant fast=gemini-4-argon:low \
                            --contestant deep=gemini-4-carbon:high      # any models / levels
python eval_pipeline.py run --bq-source-table my-proj.prompts.eval_set \
                            --bq-dest-table prompts.eval_results --project my-proj
python eval_pipeline.py test                                      # offline unit tests
```

The CSV needs a `question` column (or pass `--input-column`). Duplicate prompts
are dropped. The included [sample_prompts.csv](sample_prompts.csv) is
multilingual on purpose, because one judging criterion is whether the answer
uses the user's language.

With N contestants and P prompts, a run makes `N×P` inference calls and
`C(N,2)×P×2` judge calls (`×1` with `--no-swap`). The defaults on the 8 sample
prompts come to 24 + 48 calls.

## Outputs (`--output-dir`, default `eval_output/`)

| File | Contents |
| :--- | :--- |
| `checkpoint.csv` | All columns, rewritten atomically as the run progresses. Rows from earlier runs that are outside this run (e.g. beyond `--limit`) are kept |
| `checkpoint.meta.json` | The settings that produced the checkpoint (contestants, system prompt, judge, criteria, ...) |
| `responses.csv` | Prompts, responses, and per-response output/thought tokens and latency |
| `eval_results.csv` | Everything, plus each comparison's columns: `<a>_vs_<b>` (`A`/`B`/empty for a tie), `reasoning_<a>_vs_<b>`, `score_<a>_vs_<b>` (1 / 0.5 / 0) |
| `summary.json` | Win/tie counts and win rate per comparison; average latency and token use per contestant |

The comparison columns use the same convention as the original LangChain
`pairwise_string` evaluator (value, reasoning, score), so downstream queries
keep working.

## Resuming

The checkpoint is keyed by a SHA-256 of each prompt, not by row position.
**Re-running the same command resumes** and only calls the API for missing
responses or verdicts. This includes calls that failed in an earlier run (the
exit code is `1` when anything failed). An empty model response, such as an
`incomplete` interaction that ran out of tokens while thinking, counts as a
failure and is retried on the next run.

Results that were already paid for are never discarded silently:

* Running a subset (`--limit 10` after a full run) keeps the other rows in the
  checkpoint.
* If you change the **judge** settings (judge model or level, criteria,
  swapping), the responses are reused and every comparison is judged again.
* If you change anything that affects **responses** (contestants, system
  prompt, `max_output_tokens`), the pipeline refuses to reuse the checkpoint.
  Re-run with `--fresh` to start over, or point `--output-dir` at a new
  directory. A checkpoint without its `checkpoint.meta.json` settings record
  is refused the same way.

Pressing Ctrl-C cancels queued work and stops retries. Progress is already in
the checkpoint. Requests that are in flight finish first; press Ctrl-C again
to force quit.

## Judge design

* **Structured output:** the verdict comes back as JSON with the schema
  `{"reasoning": string, "verdict": "A" | "B" | "tie"}`. The reasoning field
  comes first, so the model reasons before it commits.
* **Position-bias control:** each pair is judged in both orders. If the two
  verdicts disagree, the result is a tie. `--no-swap` halves judge cost at the
  price of more bias.
* **Criteria:** the original custom criteria (simplicity, clarity, precision,
  truthfulness, helpfulness, language, missions), with grammar fixes. The
  judge also sees the system prompt, so it can assess "missions".
* **Self-preference:** LLM judges tend to favor outputs from their own model
  family. That cancels out when every contestant is Argon. If you compare
  across model families, also consider a second judge or human spot checks.

## Configuration (`PipelineConfig`)

| Field | Default | Notes |
| :--- | :--- | :--- |
| `contestants` | `argon_low`, `argon_medium`, `argon_high` | `--contestant name=model:level` (repeatable) |
| `judge_model` / `judge_thinking_level` | `gemini-4-argon` / `medium` | `--judge-model`, `--judge-thinking-level` |
| `system_prompt` | empty | `--system-prompt` or `--system-prompt-file` |
| `max_output_tokens` | `32768` | Shared by thinking and the answer. Ask for brevity in the system prompt rather than lowering this |
| `max_workers` | `4` | Raise it carefully: watch for 429s (they are retried with backoff) |
| `swap_positions` | `True` | `--no-swap` |
| `store` | `False` | Evaluation data is not retained server-side |
| `retry` | 5 attempts, 2s initial delay, ×1.5 backoff | Transient errors (429/5xx, connection failures) and `status="failed"` interactions. Reported latency covers only the attempt that succeeded, never retries or backoff |

## Deprecated and legacy APIs removed

| Removed from the original | Status | Replaced with |
| :--- | :--- | :--- |
| PaLM 2 models `chat-bison@private` and `chat-bison@latest` | **Discontinued** April 9, 2025 | `gemini-4-argon` at `low`, `medium` and `high` thinking |
| `vertexai.language_models.ChatModel.from_pretrained()`, `.start_chat(context=...)`, `.send_message()` | **Deprecated** June 24, 2025, and removed from the Vertex AI SDK June 24, 2026 | `client.interactions.create(model=..., system_instruction=...)` |
| `openai.ChatCompletion.create(engine=...)` and the module-level `openai.api_type` / `api_base` / `api_version` / `api_key` settings (GPT-3.5 on Azure) | **Removed** in `openai` 1.0 (calls raise `APIRemovedInV1`) | Contestant dropped. Any Gemini model can be added with `--contestant` |
| `langchain.chat_models.AzureChatOpenAI`, plus the unused `ChatOpenAI` / `ChatVertexAI` imports | **Deprecated** since LangChain 0.1 (moved to partner packages) | The GPT-4 judge (`AzureChatOpenAI` + `load_evaluator("pairwise_string")`) became a `gemini-4-argon` judge with a JSON-schema verdict |
| `temperature`, `top_p`, `top_k`, `candidate_count` | `temperature` and `top_p` are **deprecated** in the Interactions API and ignored by Gemini 4 Argon. `top_k` and `candidate_count` don't exist in the Interactions API | `thinking_level`, set per contestant |

## Migration notes

Other changes compared with the original pipeline:

* **The file did not run before.** Broken indentation in `evaluate_pairwise`
  caused a `SyntaxError`. `get_ipython()` was used outside a notebook.
* **Contestants:** the default experiment is now Argon at three thinking
  levels. The Mistral contestant (a vLLM endpoint on Vertex AI) was removed
  along with GPT-3.5.
* **Judge:** position swapping was added. The output columns are unchanged.
* **Data-integrity fix:** the original restored checkpoints *by row index*,
  while the BigQuery query had no `ORDER BY`. A re-run could attach responses
  to the wrong prompts. Checkpoints are now keyed by prompt hash, written
  atomically, protected by a settings fingerprint, and never drop rows from
  earlier runs. The BigQuery source query now uses `ORDER BY`, so `--limit`
  subsets are reproducible.
* **Thread-safety fix:** worker threads no longer read the shared DataFrame
  while the main thread writes to it. Workers get immutable inputs, and only
  the main thread mutates records and writes checkpoints.
* **Output budget:** `max_output_tokens` went from 512 to 32,768, because
  thinking shares that budget. Ask for brevity in the system prompt instead.
* **Dependencies:** pandas, pandas-gbq, LangChain, openai, tenacity and
  aiplatform are gone. The core uses only the standard library plus
  `google-genai`. BigQuery is optional and uses `load_table_from_json`
  (`WRITE_TRUNCATE`, same as the original `if_exists="replace"`), with an
  explicit schema derived from the pipeline config, not from column names.
* **Behavior change:** `--bq-dest-table` now receives the *final* results
  (responses plus verdicts), a superset of what the original uploaded.
  The hard-coded project and tables were removed. The output file
  `final_df_GPT4.csv` is now `eval_results.csv`.
