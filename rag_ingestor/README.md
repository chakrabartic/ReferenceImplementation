# RAG Ingestor for Gemini Enterprise: Gemini 4 Argon

> [!NOTE]
> **Refactored for Gemini 4.** This implementation originally ran on
> `gemini-3.8-flash` through the legacy `generate_content` API on Vertex AI
> (`genai.Client(vertexai=True)`). It now runs on **Gemini 4 Argon**
> (`gemini-4-argon`) through the Interactions API on Gemini Enterprise Agent
> Platform. See [Deprecated and legacy APIs removed](#deprecated-and-legacy-apis-removed).

A bucket watcher that makes video, audio and Outlook email searchable in a
**Gemini Enterprise unstructured Data Store**. The Data Store indexes PDFs,
Office files, HTML, text and images natively, but not recordings or `.msg` /
`.eml` files. The watcher turns each of those into Markdown plus extracted
subresources, then imports everything indexable:

| Source | Written next to the source | Imported into the Data Store |
| :--- | :--- | :--- |
| Video (`.mp4`, `.mov`, `.webm`, `.avi`) | `<source>.md` (timestamped scenes: title, on-screen text, verbatim transcript, key facts) and `<source>-data/<n>.jpeg` keyframes | The Markdown and the keyframes |
| Audio (`.mp3`, `.wav`, `.m4a`, `.flac`, `.ogg`) | `<source>.md` | The Markdown |
| Email (`.msg`, `.eml`) | `<source>.md` (headers, body, attachment index) and `<source>-data/<attachment>` | The Markdown, plus attachments that are native documents. Video, audio and email attachments are processed recursively, up to 3 levels deep |
| PDF, Office, HTML, text, Markdown, images | Nothing | The source itself |

The document title and every scene, email-body and attachment heading link
back to the original object, so with `includeAncestorHeadings: true` chunks
carry their source link. Links are built in Python, never by the model.

> [!IMPORTANT]
> This implementation uses the **Agent Platform** backend only, because
> Gemini reads the recordings straight from their `gs://` URIs. Google
> documents Gemini 4 Argon as available through the Gemini API and AI Studio;
> confirm that `gemini-4-argon` is enabled for your project and
> `--gemini-location` before you run it.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate   # Python 3.11+
pip install -r requirements.txt
brew install ffmpeg                                   # or apt-get install ffmpeg; skip with --frame-interval 0
gcloud auth application-default login
```

Permissions:

| Principal | Needs |
| :--- | :--- |
| The identity running the watcher | Storage Object Admin (`roles/storage.objectAdmin`) on the bucket: it reads sources and writes or deletes derived objects and the state file. Discovery Engine Editor (`roles/discoveryengine.editor`) to import and delete documents. Permission to call Gemini on Agent Platform (`roles/aiplatform.user`) |
| Agent Platform service agent (`service-PROJECT_NUMBER@gcp-sa-aiplatform.iam.gserviceaccount.com`) | Read access to the bucket (Gemini fetches the `gs://` URI). Grant `roles/storage.objectViewer` if the bucket is in another project |
| Discovery Engine service agent (`service-PROJECT_NUMBER@gcp-sa-discoveryengine.iam.gserviceaccount.com`) | Read access to the bucket for imports |

## Usage

```bash
# One pass over gs://my-bucket/docs, then exit (prints a JSON summary on stdout)
python rag_ingestor.py --project-id my-project --bucket gs://my-bucket/docs --once

# Keep watching (polls every 15 s; Ctrl-C or SIGTERM finishes the current file, then exits)
python rag_ingestor.py --project-id my-project --bucket gs://my-bucket/docs \
    --data-store-id my-unstructured-store --location us

# Bulk backfill at lower cost
python rag_ingestor.py --project-id my-project --bucket gs://my-bucket/docs --once --thinking-level low

# Offline unit tests (no credentials, no network, no third-party packages)
python rag_ingestor.py test
```

## How it works

```mermaid
flowchart LR
    A["List gs://bucket/prefix"] --> B{"New or changed source?"}
    B -->|"video or audio"| C["ffmpeg keyframes (video only)"]
    C --> D["Gemini 4 Argon scene extraction"]
    D --> E["source.md and source-data/"]
    B -->|".msg or .eml"| F["Email parser, attachments dispatched recursively"]
    F --> E
    B -->|"PDF, Office, images"| G["Imported as is"]
    E --> H["Data Store: purge stale, import new"]
    G --> H
    H --> I[".watcher_state.json"]
```

The Gemini call for each recording:

```python
client.interactions.create(
    model="gemini-4-argon",
    input=[
        {"type": "video", "uri": "gs://bucket/path/review.mp4", "mime_type": "video/mp4", "resolution": "low"},
        {"type": "text", "text": SCENE_PROMPT},
    ],
    response_format={"type": "text", "mime_type": "application/json", "schema": SCENE_RESPONSE_SCHEMA},
    generation_config={"thinking_level": "medium", "max_output_tokens": 65536},
    store=False,
    timeout=900,
)
```

* **Input:** the recording is referenced by URI, so long files are never sent
  inline. Video uses per-item `resolution: "low"`, as the original's
  `MEDIA_RESOLUTION_LOW` did; audio blocks have no resolution setting.
* **Output:** structured output returns `{"scenes": [...]}`. The code checks
  the interaction status (`failed` is retried; `incomplete`, `cancelled` and
  the other statuses are errors), then parses and validates the JSON. Times
  are clamped so they are never negative and `end_sec >= start_sec`, and
  scenes are sorted. Truncated or invalid output is never indexed.
* **Retries within a call:** 429, 5xx, connection errors and `failed`
  interactions are retried with backoff. Timeouts (including HTTP 408 and
  504) are not, because a timed-out request may still finish, and be billed,
  on the server.
* **Order of work:** the free steps run before the paid one. The video is
  downloaded and ffmpeg extracts keyframes first; the local copy is deleted
  before Gemini runs. If ffmpeg fails, the scenes are still indexed, without
  keyframes, and a warning is reported.
* **Escaping:** model text and email headers are collapsed to one line and
  Markdown-escaped. Email bodies go in a verbatim fenced code block. The only
  headings in a document are the ones the renderer wrote, each with a source
  link.
* **ffmpeg hardening:** attachments come from outside senders, so ffmpeg may
  only read local files (`-protocol_whitelist file`), gets an explicit demuxer
  instead of probing, and runs in its own session (a terminal Ctrl-C doesn't
  kill it mid-file).

## Configuration

| Flag | Environment | Default | Notes |
| :--- | :--- | :--- | :--- |
| `--project-id` | `GOOGLE_CLOUD_PROJECT` | (required) | |
| `--bucket` | `RAG_BUCKET_NAME` | (required) | `gs://<bucket>/<optional prefix>` |
| `--data-store-id` | `GE_DATA_STORE_ID` | `prd-unstructured-docs-store` | |
| `--location` | `GE_LOCATION` | `global` | Data Store location (`global`, `us`, `eu`) |
| `--gemini-location` | `GOOGLE_CLOUD_LOCATION` | `global` | Agent Platform location for Gemini. Separate from `--location` |
| `--model` | `GEMINI_MODEL` | `gemini-4-argon` | Logs a warning for non-Gemini 4 models |
| `--thinking-level` | | `medium` | `low` / `medium` / `high`. Try `low` for bulk ingestion, and check the output quality on your own recordings |
| `--max-output-tokens` | | `65536` | Thinking and scene JSON share this budget. Values below 32,768 log a warning |
| `--request-timeout` | | `900` | Seconds per Gemini call, including SDK continuation hops |
| `--media-resolution` | | `low` | `medium` / `high` / `ultra_high` read small on-screen text better but cost more tokens |
| `--frame-interval` | | `4` | Seconds between keyframes. `0` disables keyframes and the ffmpeg requirement |
| `--max-frames` | | `150` | Keyframes per video |
| `--max-attempts` | | `3` | Attempts per source version before it is skipped. Transient errors don't count (see below) |
| `--poll-interval` | | `15` | Seconds between scans |
| `--once` | | off | Single pass, then exit |
| `--force` | | off | Reprocess every source once, unchanged ones too. The pass continues on later scans if a transient error pauses it. Failure backoff still applies (add `--retry-failed` to clear it). Recordings go to Gemini again; email attachments reuse cached scenes |
| `--retry-failed` | | off | On the first scan, clear all failure records and the Gemini pause, then redo failed sources (including unchanged ones that failed during a `--force` pass) and emails that were indexed without a failing attachment |
| `--log-level` | | `INFO` | Logs go to stderr; JSON summaries go to stdout |
| | `GCS_BROWSER_HOST` | `storage.cloud.google.com` | Host for the authenticated browser links |

## State, failures and exit codes

`<prefix>/.watcher_state.json` records, per source: the object generation
that was processed, the indexable objects derived from it, failed attempts,
and Data Store work that is still pending.

* **One bad file can't stop the watcher.** A failing source is recorded with
  its error and retried on a later scan with exponential backoff (1 minute,
  doubling, up to 1 hour). Until then it is listed in `deferred_sources`. New
  sources are processed before retries, so a file that keeps failing can't
  hold up the others.
* **Transient errors don't use up a file's attempts.** Rate limits, 5xx
  errors, connection errors, Cloud Storage timeouts and `failed` interactions
  aren't the file's fault. Instead, they pause every source that needs Gemini
  (recordings and emails) across scans, with the same backoff. Native
  documents keep flowing. The first successful Gemini call ends the pause. A
  file that fails transiently for about a day (30 tries) is skipped too.
* **Other errors count.** After `--max-attempts` (default 3) failures of the
  same object version, the source is listed in `skipped_sources` until it is
  re-uploaded or you run with `--retry-failed`. Gemini timeouts count as
  attempts. Truncated output (`incomplete`) counts as all attempts at once,
  because the same budget would truncate, and be billed, again. Raise
  `--max-output-tokens` first.
* **Attachments:** a permanent failure on one attachment (for example,
  unusable model output for an attached video) is noted in the email's
  Markdown, and the rest of the email is indexed. A transient failure or a
  timeout fails the whole email, so it is retried, until the email's final
  attempt. On that attempt the email is indexed without the attachment.
  Either way the email is reported in `partial_sources`, and `--retry-failed`
  redoes it later. Scenes of attachments that already succeeded are cached in
  `<attachment>-data/scenes.json`, keyed by the attachment's SHA-256 and the
  Gemini settings, so a retried (or re-sent) email doesn't pay for them again.
* **Data Store failures don't repeat Gemini work.** State is checkpointed
  while sources are processed and before any Data Store call. If an import or
  purge fails, the paths stay in `pending_import` / `pending_purge` and are
  retried on the next scan without calling Gemini again. Documents that an
  import reports as failed (`import_failure_count`, `error_samples`) make the
  run fail, but they are not retried automatically, as in the original.
* **Write, then sweep.** Derived objects are overwritten in place. Objects
  from the previous version that weren't rewritten are deleted afterwards and
  purged from the Data Store. If processing fails, the previous version stays
  intact and searchable.
* **Concurrency:** state writes use a generation precondition. If another
  writer changed the file, the scan stops and reports `state_conflict`. Run
  one watcher per prefix.
* **If the state can't be saved, the watcher stops** (exit `1`). Otherwise
  every scan would repeat, and pay for, the same work. It writes the state
  file once before any paid work, so a missing delete permission, a retention
  policy or an object hold is caught up front. Keep `.watcher_state.json`
  overwritable.
* **Compatibility:** the state file reads the original formats (version 1
  and the older flat map). Version 2 adds keys, which the original script
  ignores.
* **Shutdown:** the first Ctrl-C or SIGTERM finishes the current source and
  saves the state. Waits for Data Store imports stop at once (the import is
  sent again on the next run). A second signal aborts immediately.
* **Exit codes:** `0` success. `1` the pass did not finish cleanly: a source
  failed, is deferred or skipped, an email was indexed without an attachment,
  a Data Store call or import failed, or the state file is corrupt or can't be
  saved. `2` configuration error (missing flag, package, ffmpeg or
  credentials). `130` stopped with Ctrl-C. SIGTERM ends the watcher with `0`,
  but a `--once` pass with `143`, because that pass did not finish.

## Cost and performance

* Gemini 4 Argon is \$4 per 1M input tokens and \$20 per 1M output tokens
  after its introductory period, and thinking is billed as output (see the
  [pricing page](https://aistudio.google.com/docs/pricing)). Each recording is
  sent once per new object version, plus retries.
  The JSON summary reports `gemini_calls` and `gemini_usage` (input, output,
  thinking and cached tokens), including calls whose output was unusable.
* Long recordings dominate input cost. Low resolution keeps a 1-hour video
  well inside the 1M-token window, and `--thinking-level low` cuts output
  cost.
* Non-streaming Argon calls produce up to 32,768 tokens per hop. Longer
  outputs (very long transcripts) make the SDK run a continuation hop. With
  `store=False` that hop resends the recording, so it is billed again. Raise
  `--max-output-tokens` above 65,536 only for recordings that need it.
* Sources are processed one at a time, and every scan lists the whole prefix.
  For very large buckets, consider Pub/Sub notifications instead of polling.

Known limitations:

* Top-level recordings have no scene cache. If an upload fails after a
  successful Gemini call, the retry pays again (upload retries make this
  rare).
* If an import doesn't finish within 30 minutes, the batch is sent again on
  the next scan while the first operation may still be running. Imports are
  incremental, so this is safe but wasteful.
* During a Gemini pause, every email waits, including emails without
  recordings, because that is only known after parsing.

## Testing

```bash
python rag_ingestor.py test
```

81 offline tests cover the Interactions request shape, status handling and
retries, scene validation, Markdown escaping, `.eml` and `.msg` parsing,
attachment naming and scene caching, recursion limits, the ffmpeg command,
and the watcher's state machine: failures, backoff, the Gemini pause and
attempt caps, partial emails, `--force` and `--retry-failed` passes, pending
imports and batches, sweeps, deletions, legacy state, conflicts, unwritable
state, shutdown and exit codes. They use in-memory fakes for Cloud Storage,
the Data Store and Gemini.

## Deprecated and legacy APIs removed

| Removed from the original | Status | Replaced with |
| :--- | :--- | :--- |
| Model `gemini-3.8-flash` | **Legacy model.** Still available; Google recommends migrating to Gemini 4 | `gemini-4-argon` |
| `client.models.generate_content()` | **Legacy.** Still supported, but Google recommends the Interactions API | `client.interactions.create()` |
| `genai.Client(vertexai=True, project=..., location=...)` | Older Vertex AI form of the client | `genai.Client(enterprise=True, project=..., location=...)`, the current Gemini Enterprise Agent Platform form |
| `types.Part.from_uri(file_uri="gs://...", mime_type=...)` | **Legacy** generateContent request type | `{"type": "video" \| "audio", "uri": "gs://...", "mime_type": ...}` content blocks |
| `types.GenerateContentConfig(...)` | **Legacy** generateContent request type | Plain-dict request fields: `response_format`, `generation_config`, `store` |
| `media_resolution=types.MediaResolution.MEDIA_RESOLUTION_LOW` (whole request) | **Legacy** generateContent setting | Per-item `"resolution": "low"` on the video block (`--media-resolution`) |
| `response_mime_type="application/json"` + `response_schema=list[Scene]` | **Legacy.** The Interactions API has no `response_mime_type` field | `response_format={"type": "text", "mime_type": "application/json", "schema": SCENE_RESPONSE_SCHEMA}` |
| `temperature=0.1` | **Deprecated** in the Interactions API, and ignored by Gemini 4 Argon | Removed. `thinking_level` (`--thinking-level`) is the control |
| `resp.parsed`, `resp.candidates[0].finish_reason` | **Legacy** generateContent response format | `interaction.status` checks plus `json.loads(interaction.output_text)` validated by `parse_scenes()` |
| `pydantic.BaseModel` scene model | Not deprecated; no longer needed | Frozen `Scene` dataclass and a hand-written JSON schema (a test keeps them in sync) |

## Migration notes

Bug fixes compared with the original:

* **One bad file stopped everything.** An exception in any source aborted
  the scan, and the watch loop had no error handling, so a single corrupt
  file crashed the watcher on every start. Sources are now isolated and
  retried with backoff, transient errors pause Gemini work instead of failing
  every file, and the loop survives errors.
* **Failed imports repeated all the Gemini work.** State was saved only after
  a successful import, so any import error meant every recording was sent to
  Gemini again on the next scan. State is now checkpointed, with pending
  queues.
* **`--location us` was also sent to Gemini.** The Data Store location was
  passed to `genai.Client`. Gemini now uses `--gemini-location` (default
  `global`).
* **Delete-then-process left dangling documents.** `<source>-data/` was
  emptied before processing, so a failure left the Data Store pointing at
  deleted keyframes and attachments. Now replaced by write-then-sweep.
* **Deleted sources whose name starts with `_` were never cleaned up** (for
  example `_archive/old.mp4` at the bucket root).
* **Markdown injection.** Model text, email headers and email bodies could add
  headings or break links and tables (an email signature `--` line turns the
  line above it into a heading). Inline text is now escaped, and email bodies
  are fenced.
* **Non-ASCII attachment names lost their extension** (`報告書.pdf` became
  `pdf`) and were never indexed. Names now keep Unicode letters. An
  attachment can no longer be overwritten by the `.md` derived from another
  attachment. Unnamed attachments get an extension from their MIME type.
* **MIME types outside the Interactions API's accepted values:**
  `video/quicktime` → `video/mov`, `video/x-msvideo` → `video/avi`,
  `audio/mp4` → `audio/m4a`.
* **Email parsing:** HTML-only bodies no longer include `<script>` / `<style>`
  text and keep paragraph breaks (`<p>Hello</p><p>World</p>` used to become
  `HelloWorld`). An unknown charset no longer fails the whole email.
* **ffmpeg:** runs with `-nostdin` (it could hang or consume terminal input in
  the background), has a timeout, and reports its stderr on failure. It is
  checked at startup. It also reads untrusted attachments only as local files
  with an explicit demuxer, and runs before the paid Gemini call.
* **The Gemini call had no retry logic.** 429/5xx, connection errors and
  `failed` interactions are now retried with backoff.

Behavior changes:

* `.mkv` files are skipped with a warning. Matroska is not one of Gemini's
  supported video MIME types, so the original's `video/x-matroska` requests
  were outside the documented formats. Objects derived from `.mkv` files are
  still recognized, so they are never imported as sources.
* Scene text (transcripts, on-screen text) is written on one line per field
  instead of keeping the model's line breaks. Email bodies are shown in a
  fenced code block.
* Email attachments that are recordings get a `scenes.json` cache next to
  their keyframes. It is not imported into the Data Store.
* The JSON summary keeps the original keys and adds `failed_sources` (with
  `transient`, `attempts`, `will_retry` and `retry_after`), `skipped_sources`,
  `deferred_sources`, `partial_sources`, `warnings`, `sync_errors`,
  `import_failure_count`, `datastore_import_operations`, `gemini_calls`,
  `gemini_usage`, `state_conflict` and `interrupted`. With several import
  batches, `datastore_import_operation` is the last one.
* `--force` honors failure records and backoff, and a forced pass continues
  across scans until every source has been reprocessed.
* Warnings go to stderr through `logging` instead of `print` on stdout.
* Imports are sent in batches of 1,000 URIs, and the scan waits for each one
  in a way a shutdown can interrupt. Data Store document listing uses
  1,000-document pages.
* Scaffolding: `python rag_ingestor.py test`, input validation with exit code
  `2`, no work at import time, graceful SIGINT/SIGTERM handling,
  per-implementation `requirements.txt`.
