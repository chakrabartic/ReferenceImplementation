# Whole-Codebase Analysis: Gemini 4 Argon

> [!NOTE]
> **Refactored for Gemini 4.** This implementation originally ran on
> `gemini-1.5-pro` (now shut down) through the deprecated Vertex AI SDK
> (`vertexai.generative_models`). It now runs on **Gemini 4 Argon**
> (`gemini-4-argon`) through the Interactions API in the Google Gen AI SDK
> (`google-genai`). See
> [Deprecated and legacy APIs removed](#deprecated-and-legacy-apis-removed).

Clones a repository, puts the full file index plus every text/code file into
one prompt, and uses the 1M-token unified context window of `gemini-4-argon`
to answer a series of engineering questions. The default target is
[GoogleCloudPlatform/microservices-demo](https://github.com/GoogleCloudPlatform/microservices-demo)
(Online Boutique).

| Task key | What it does |
| :--- | :--- |
| `summary` | Summary of the codebase plus the top 3 things to learn from it |
| `onboarding` | Getting-started guide for new developers |
| `bugs` | Top 3 most severe issues |
| `bugfix` | The most severe bug that can be fixed, with a code fix |
| `feature_request` | **Function calling:** extracts owner/repo/issue from a GitHub URL (`tool_choice="any"`), validates the arguments, fetches the issue via the GitHub API, then implements it |
| `troubleshooting` | Troubleshooting guide |
| `reliability` | Reliability review. Enables the **URL context** tool so the model can read https://www.r9y.dev/ |
| `security` | Security review |
| `quiz` | Quiz on the concepts used in the codebase |
| `alloydb_tutorial` | AlloyDB + CartService quickstart (specific to Online Boutique) |
| `changelog` | Summary of the latest commit's diff |

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate   # Python 3.11+
pip install -r requirements.txt
export GEMINI_API_KEY="..."
export GITHUB_TOKEN="..."      # optional: avoids GitHub's anonymous rate limit for feature_request
```

You also need the `git` CLI. [Magika](https://github.com/google/magika) is
used for file-type detection when installed. Otherwise a built-in heuristic
(no NUL bytes, valid UTF-8) is used.

## Usage

```bash
python code_analysis.py run                                   # all 11 tasks, answers streamed to stdout
python code_analysis.py run --tasks summary,bugs,bugfix --output-dir analysis_output
python code_analysis.py run --repo-url https://github.com/org/repo --tasks summary,security
python code_analysis.py ask "Which services talk to Redis, and how?"
python code_analysis.py run --thinking-level high --tasks bugs   # deeper (slower) bug hunt
python code_analysis.py run --max-context-chars 1500000        # smaller prompt budget
python code_analysis.py tasks                                 # list the task keys
python code_analysis.py test                                  # offline unit tests (uses local git repos)
```

Clones go to `.cache/repos/<name>` (gitignored) by default and are reused on
later runs. `--output-dir` saves each answer as `NN_<task>.md`. A usage table
at the end shows input, **cached**, output and thought tokens for each task.

## Cost and latency: implicit caching

```text
system_instruction  "You are a coding expert..."   ┐
input               Context: <file index>          │ identical for every question
                             <all source files>    ┘ ← implicit cache prefix
                    Question: <task prompt>          ← varies
```

Gemini 4 Argon does **not** support explicit context caching
(`caches.create`). It applies **implicit caching** automatically to prompts of
4,096+ tokens, and cached input tokens are discounted. The original prompt put
the question *first*, which made every request's prefix unique. This version
puts the static codebase first and the question last, and walks files in sorted
order so the prompt is byte-for-byte stable. After the first task, the
`cached` column in the usage table should show most of the input as cached.

For a sense of scale, every task re-sends the whole codebase as input. Before
running all tasks on a large repository, check the
[pricing page](https://aistudio.google.com/docs/pricing).

## Safety and limits

* **Context budget:** the file index plus file contents are capped at
  `max_context_chars` (default 2.4M characters). At a conservative ~3
  characters per token for code, that is about 800K tokens, which leaves room
  for thinking and output in the shared 1M window. Skipped files are counted
  and logged. Files over 1 MB and binary files are skipped. If a dense
  repository still gets a "too many tokens" error, lower `--max-context-chars`.
* **No surprises on disk:** an existing clone is only reused if its origin
  matches. `--force-reclone` only ever deletes clones that this tool created
  (marked inside `.git/`). A working tree you created yourself, or any non-git
  directory, is never deleted, even with a mistyped `--repo-dir`. The clone
  URL is passed after `--`, so it can't inject git options. Symlinks are
  skipped so nothing outside the repository can leak into the prompt.
* **Tool-call hardening:** the arguments the model extracts for
  `feature_request` are validated against GitHub's naming rules before they go
  into the API URL. If the model returns no valid call, the URL is parsed
  deterministically and a warning is logged.
* **`store=False`:** proprietary source code is not retained in server-side
  interaction storage.

## Configuration (`AnalyzerConfig`)

| Field | Default | Notes |
| :--- | :--- | :--- |
| `model_name` | `gemini-4-argon` | `--model` / `GEMINI_MODEL` |
| `thinking_level` | `medium` | Argon's default. Function-call extraction always uses `low` |
| `max_output_tokens` | `65536` | Argon's default cap. Use background execution for >64K outputs |
| `max_context_chars` | `2,400,000` | About 800K tokens at ~3 chars/token, including the file index. `--max-context-chars` |
| `max_file_bytes` | `1,000,000` | Larger files are listed in the index but their content is skipped |
| `max_diff_chars` | `200,000` | Truncation limit for the `changelog` diff |
| `request_timeout_s` | `900` | Long-context prompts can take minutes |
| `retry` | 3 attempts, 2s initial delay, ×2 backoff | Transient errors (429/5xx, connection failures) and `status="failed"` interactions. A stream is retried only if it fails before any text was printed. With automatic continuation, usage is summed across a long answer's hops |

## Deprecated and legacy APIs removed

The Vertex AI SDK's generative AI modules, including
`vertexai.generative_models`, were deprecated on June 24, 2025 and removed on
June 24, 2026, in favor of the Google Gen AI SDK (`google-genai`). The
`vertexai.init()` call, which only initialized those modules, was removed too.

| Removed from the original | Status | Replaced with |
| :--- | :--- | :--- |
| Model `gemini-1.5-pro` | **Shut down** | `gemini-4-argon` |
| `vertexai.generative_models.GenerativeModel(model_id, system_instruction=[...])` | **Deprecated** Vertex AI SDK module | `client.interactions.create(model=..., system_instruction=...)` |
| `GenerativeModel.generate_content([prompt], stream=True)` and per-chunk `response.text` | **Deprecated** | `client.interactions.create(..., stream=True)`. Text arrives in `step.delta` events (`delta.type == "text"`) |
| `vertexai.generative_models.FunctionDeclaration` and `Tool(function_declarations=[...])` | **Deprecated** | A plain-dict tool: `{"type": "function", "name": ..., "parameters": {...}}` |
| `vertexai.generative_models.GenerationConfig(temperature=0)`, used to make the function call deterministic | **Deprecated**. `temperature` is also ignored by Gemini 4 Argon | `generation_config={"tool_choice": "any", "thinking_level": "low"}`, which forces the call |
| `response.candidates[0].function_calls[0].args` | **Deprecated** response type | The `function_call` step: `step.name`, `step.arguments` |

## Migration notes

Other changes compared with the original notebook export:

* **Bug fix: the changelog diff was reversed.** The original diffed newer → older
  (`diff(HEAD, HEAD~1)`), so the model summarized the inverse of the change.
  It now uses `git diff HEAD~1 HEAD`.
* **Prompt reordered for implicit caching** (see above). The system
  instruction and the task prompts themselves are unchanged.
* **Safer filesystem behavior:** the original ran `shutil.rmtree("./repo")`
  without any checks. Deletion is now limited to clones this tool created.
* **Dependencies:** GitPython → `git` CLI via `subprocess`; `requests` →
  `urllib` (with a timeout; the original had none). IPython and the Vertex SDK
  are no longer needed, and Magika is now optional.
* **Scaffolding:** the hard-coded GCP project is gone. A CLI supports task
  selection, Markdown export and a token usage report. Credentials are checked *before* the repository is cloned. A failing
  task or a failed Markdown write is reported and the run continues; `ask`
  reports API errors with exit code `1` instead of a traceback.
