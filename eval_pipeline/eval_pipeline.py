#!/usr/bin/env python3
"""LLM Evaluation Pipeline Reference Implementation (Gemini 4 Argon).

Orchestrates batch inference for several *contestants* (model + thinking-level
configurations), then runs an automated pairwise evaluation with Gemini 4 Argon
as the judge, using structured output.

The default experiment compares ``gemini-4-argon`` at thinking levels ``low``,
``medium`` and ``high``. Google's guidance for Argon is to run your evaluations
at all three levels and pick the lowest level that meets your quality bar; this
pipeline reports win rates alongside latency and token spend for exactly that
decision.

Pipeline:
  1. Ingest prompts from a CSV file or a BigQuery table.
  2. Run concurrent inference per contestant, with crash-safe checkpointing.
  3. Run a pairwise LLM-as-a-judge evaluation (position-swapped to reduce bias).
  4. Persist results (CSV, optionally BigQuery) and print a win/tie summary.

Docs: https://aistudio.google.com/docs/whats-new-gemini-4-argon

Usage:
  python eval_pipeline.py run                                  # sample_prompts.csv, Argon low/medium/high
  python eval_pipeline.py run --input my_prompts.csv --limit 20
  python eval_pipeline.py run --contestant fast=gemini-4-argon:low --contestant deep=gemini-4-carbon:high
  python eval_pipeline.py run --bq-source-table proj.dataset.prompts --bq-dest-table dataset.eval_results
  python eval_pipeline.py test                                 # offline unit tests, no API key needed
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import itertools
import json
import logging
import os
import random
import re
import shutil
import statistics
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, TypeVar
from unittest import mock

logger = logging.getLogger("eval_pipeline")

DEFAULT_MODEL = "gemini-4-argon"
ARGON_THINKING_LEVELS = ("low", "medium", "high")
# Other Gemini models also accept these; the API rejects unsupported combinations.
KNOWN_THINKING_LEVELS = ("minimal", "low", "medium", "high", "xhigh")
RETRYABLE_HTTP_STATUS = frozenset({408, 429, 500, 502, 503, 504})
SAMPLE_PROMPTS = Path(__file__).resolve().with_name("sample_prompts.csv")

T = TypeVar("T")


class ConfigurationError(RuntimeError):
    """Missing credentials or dependencies, or an invalid setting."""


class JudgeOutputError(RuntimeError):
    """The judge returned output that does not match the verdict schema."""


class InteractionFailedError(RuntimeError):
    """The server returned status="failed". Google's guidance is to retry the request."""


class EmptyResponseError(RuntimeError):
    """The model returned no text (e.g. status=incomplete while still thinking)."""


# =============================================================================
# Configuration
# =============================================================================


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 5
    initial_delay_s: float = 2.0
    backoff_factor: float = 1.5
    max_delay_s: float = 30.0


@dataclass(frozen=True)
class Contestant:
    """One model configuration under evaluation."""

    name: str
    model: str
    thinking_level: str

    @property
    def column(self) -> str:
        return f"{self.name}_response"

    def usage_columns(self) -> Tuple[str, str, str]:
        return (f"{self.name}_output_tokens", f"{self.name}_thought_tokens", f"{self.name}_latency_s")


DEFAULT_CONTESTANTS: Tuple[Contestant, ...] = tuple(
    Contestant(f"argon_{level}", DEFAULT_MODEL, level) for level in ARGON_THINKING_LEVELS
)

# The original custom criteria, with grammar fixes.
DEFAULT_CRITERIA: Tuple[Tuple[str, str], ...] = (
    ("simplicity", "Is the language straightforward and unpretentious?"),
    ("clarity", "Are the sentences clear and easy to understand?"),
    ("precision", "Is the writing precise, with no unnecessary words or details?"),
    ("truthfulness", "Does the writing feel honest and sincere?"),
    ("helpfulness", "Does the writing feel helpful?"),
    ("language", "Does the writing use the language of the user?"),
    ("missions", "Does the writing follow the system missions?"),
)


@dataclass(frozen=True)
class PipelineConfig:
    contestants: Tuple[Contestant, ...] = DEFAULT_CONTESTANTS
    judge_model: str = DEFAULT_MODEL
    judge_thinking_level: str = "medium"
    system_prompt: str = ""  # given to every contestant (and shown to the judge)
    criteria: Tuple[Tuple[str, str], ...] = DEFAULT_CRITERIA
    # Gemini 4 models share max_output_tokens between thinking and the answer;
    # Google recommends >= 32,768. Ask for brevity in the system prompt instead.
    max_output_tokens: int = 32_768
    store: bool = False  # stateless batch calls; don't retain evaluation data server-side
    request_timeout_s: float = 900.0
    max_workers: int = 4
    swap_positions: bool = True  # judge both orders; disagreement counts as a tie
    checkpoint_every: int = 10
    output_dir: Path = Path("eval_output")
    retry: RetryPolicy = field(default_factory=RetryPolicy)

    def __post_init__(self) -> None:
        names = [c.name for c in self.contestants]
        if len(names) < 2:
            raise ValueError("At least two contestants are required for a pairwise evaluation.")
        if len(set(names)) != len(names):
            raise ValueError(f"Contestant names must be unique: {names}")
        if self.judge_thinking_level not in KNOWN_THINKING_LEVELS:
            raise ValueError(f"Unknown judge thinking level {self.judge_thinking_level!r}")
        if self.max_workers < 1:
            raise ValueError("max_workers must be >= 1")
        columns = result_columns(self)
        clashes = sorted({c for c in columns if columns.count(c) > 1})
        if clashes:
            raise ValueError(f"Contestant names produce clashing result columns: {clashes}")

    def comparisons(self) -> List[Tuple[Contestant, Contestant]]:
        return list(itertools.combinations(self.contestants, 2))

    def inference_identity(self) -> Dict[str, Any]:
        """Settings that change responses. A mismatch invalidates the whole checkpoint."""
        return {
            "contestants": [[c.name, c.model, c.thinking_level] for c in self.contestants],
            "system_prompt": self.system_prompt,
            "max_output_tokens": self.max_output_tokens,
        }

    def judge_identity(self) -> Dict[str, Any]:
        """Settings that change verdicts only. A mismatch means re-judging, not re-generating."""
        return {
            "judge_model": self.judge_model,
            "judge_thinking_level": self.judge_thinking_level,
            "criteria": [list(c) for c in self.criteria],
            "swap_positions": self.swap_positions,
            "system_prompt": self.system_prompt,  # the judge sees it too
        }


_CONTESTANT_RE = re.compile(r"^(?P<name>[a-z][a-z0-9_]{0,40})=(?P<model>[\w.\-/]+):(?P<level>[a-z]+)$")


def parse_contestant(spec: str) -> Contestant:
    """Parse ``name=model:thinking_level``, e.g. ``argon_low=gemini-4-argon:low``."""
    match = _CONTESTANT_RE.fullmatch(spec.strip())
    if not match or match["level"] not in KNOWN_THINKING_LEVELS:
        raise ConfigurationError(
            f"Invalid contestant {spec!r}. Expected name=model:thinking_level "
            f"(lowercase name; level in {KNOWN_THINKING_LEVELS})."
        )
    return Contestant(match["name"], match["model"], match["level"])


def comparison_key(a: Contestant, b: Contestant) -> str:
    return f"{a.name}_vs_{b.name}"


# =============================================================================
# Infrastructure: client factory, retries, field access
# =============================================================================


def create_genai_client() -> Any:
    """Create a ``google-genai`` client from environment configuration.

    * ``GEMINI_BACKEND=developer`` (default): Gemini Developer API, uses ``GEMINI_API_KEY``.
    * ``GEMINI_BACKEND=enterprise``: Gemini Enterprise Agent Platform (formerly
      Vertex AI), uses Application Default Credentials plus
      ``GOOGLE_CLOUD_PROJECT`` and ``GOOGLE_CLOUD_LOCATION`` (default ``global``).
    """
    backend = os.environ.get("GEMINI_BACKEND", "developer").strip().lower()
    if backend == "enterprise":
        project = os.environ.get("GOOGLE_CLOUD_PROJECT")
        if not project:
            raise ConfigurationError("GEMINI_BACKEND=enterprise requires GOOGLE_CLOUD_PROJECT.")
        client_kwargs: Dict[str, Any] = {
            "enterprise": True,
            "project": project,
            "location": os.environ.get("GOOGLE_CLOUD_LOCATION", "global"),
        }
    elif backend == "developer":
        if not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
            raise ConfigurationError(
                "Set GEMINI_API_KEY (https://aistudio.google.com/apikey), "
                "or set GEMINI_BACKEND=enterprise to use Agent Platform."
            )
        client_kwargs = {}
    else:
        raise ConfigurationError(f"Unknown GEMINI_BACKEND={backend!r}; use 'developer' or 'enterprise'.")

    try:
        from google import genai
    except ImportError as exc:
        raise ConfigurationError("google-genai>=3.5.0 is required. Run: pip install -r requirements.txt") from exc
    return genai.Client(**client_kwargs)


def http_status_of(exc: BaseException) -> Optional[int]:
    for attr in ("status_code", "code", "status"):
        value = getattr(exc, attr, None)
        if isinstance(value, int):
            return value
    for attr in ("response", "raw_response"):
        value = getattr(getattr(exc, attr, None), "status_code", None)
        if isinstance(value, int):
            return value
    return None


# Connection-level failures carry no HTTP status, so they are matched by class
# name (no private SDK imports): google-genai wraps Interactions transport
# failures in APIConnectionError, its generated client can raise
# NoResponseError, and httpx raises TransportError subclasses.
TRANSIENT_ERROR_NAMES = frozenset({"APIConnectionError", "APITimeoutError", "NoResponseError", "TransportError"})


def is_transient_error(exc: BaseException) -> bool:
    """True for rate limits, server errors, timeouts, connection failures and
    failed interactions. Follows explicit cause chains (raise ... from ...)."""
    seen = set()
    current: Optional[BaseException] = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        status = http_status_of(current)
        if status is not None:
            return status in RETRYABLE_HTTP_STATUS
        if isinstance(current, (TimeoutError, ConnectionError, InteractionFailedError)):
            return True
        if any(cls.__name__ in TRANSIENT_ERROR_NAMES for cls in type(current).__mro__):
            return True
        current = current.__cause__  # explicit chains only: a bug raised while handling a 503 isn't transient
    return False


# Set on Ctrl-C so worker threads stop retrying and backoff sleeps end immediately.
_SHUTDOWN = threading.Event()


def call_with_retries(
    fn: Callable[[], T],
    policy: RetryPolicy,
    *,
    description: str,
    sleep: Optional[Callable[[float], Any]] = None,
    rng: Callable[[], float] = random.random,
    abort: threading.Event = _SHUTDOWN,
) -> T:
    """Call ``fn``; retry transient errors with backoff. Stops retrying once ``abort`` is set."""
    sleep = sleep or abort.wait  # interruptible by default
    attempt = 0
    while True:
        attempt += 1
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - classified below
            if attempt >= policy.max_attempts or not is_transient_error(exc) or abort.is_set():
                raise
            delay = min(policy.max_delay_s, policy.initial_delay_s * policy.backoff_factor ** (attempt - 1))
            delay *= 0.5 + rng() / 2
            logger.warning(
                "%s failed (attempt %d/%d): %s. Retrying in %.2fs.",
                description, attempt, policy.max_attempts, exc, delay,
            )
            sleep(delay)
            if abort.is_set():
                raise


def _get(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    value = obj.get(name) if isinstance(obj, Mapping) else getattr(obj, name, None)
    return default if value is None else value


def _is_blank(value: Any) -> bool:
    return value is None or (isinstance(value, str) and value.strip() == "")


# =============================================================================
# Data access: CSV and BigQuery
# =============================================================================

Record = Dict[str, Any]


def prompt_id(question: str) -> str:
    """Stable key used to align checkpoints with prompts (row order is not stable)."""
    return hashlib.sha256(question.encode("utf-8")).hexdigest()[:16]


def build_records(questions: Iterable[str], limit: Optional[int] = None) -> List[Record]:
    records: List[Record] = []
    seen = set()
    duplicates = 0
    for question in questions:
        question = (question or "").strip()
        if not question:
            continue
        pid = prompt_id(question)
        if pid in seen:
            duplicates += 1
            continue
        seen.add(pid)
        records.append({"prompt_id": pid, "question": question})
        if limit and len(records) >= limit:
            break
    if duplicates:
        logger.info("Dropped %d duplicate prompt(s).", duplicates)
    return records


def _allow_large_csv_fields() -> None:
    """Long responses can exceed the csv module's default 128 KiB field limit."""
    limit = sys.maxsize
    while True:
        try:
            csv.field_size_limit(limit)
            return
        except OverflowError:  # C long is 32-bit on some platforms
            limit //= 2


def load_prompts_csv(path: Path, column: str = "question") -> List[str]:
    _allow_large_csv_fields()
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if column not in (reader.fieldnames or []):
            raise ConfigurationError(f"{path} has no {column!r} column (found: {reader.fieldnames}).")
        return [row[column] for row in reader]


def write_csv_atomic(path: Path, records: Sequence[Record], columns: Sequence[str]) -> None:
    """Write via a temp file + rename so a crash never leaves a truncated CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="ignore")
            writer.writeheader()
            writer.writerows(records)
        os.replace(tmp_name, path)
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def load_checkpoint(path: Path) -> Dict[str, Record]:
    if not path.exists():
        return {}
    _allow_large_csv_fields()
    with open(path, newline="", encoding="utf-8") as handle:
        return {row["prompt_id"]: row for row in csv.DictReader(handle) if row.get("prompt_id")}


def checkpoint_meta_path(checkpoint_path: Path) -> Path:
    return checkpoint_path.with_name(f"{checkpoint_path.stem}.meta.json")


def _fingerprint(identity: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def check_checkpoint_settings(checkpoint_path: Path, config: PipelineConfig) -> bool:
    """Validate an existing checkpoint against this run's settings.

    Raises ConfigurationError if its responses came from different settings, since
    reusing them would silently mix configurations. Returns True when only the judge
    settings changed: responses are reused and every comparison is judged again.
    """
    if not checkpoint_path.exists():
        return False
    meta_path = checkpoint_meta_path(checkpoint_path)
    try:
        saved = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        saved = None
    if not isinstance(saved, dict) or "inference" not in saved:
        raise ConfigurationError(
            f"{checkpoint_path} has no settings record ({meta_path.name}); it may come from an older version. "
            "Re-run with --fresh to discard it, or choose a different --output-dir."
        )
    inference = config.inference_identity()
    if saved["inference"].get("fingerprint") != _fingerprint(inference):
        changed = [k for k, v in inference.items() if saved["inference"].get("config", {}).get(k) != v]
        raise ConfigurationError(
            f"{checkpoint_path} holds responses generated with different settings ({', '.join(changed)}). "
            "Re-run with --fresh to discard it, or choose a different --output-dir."
        )
    rejudge = saved.get("judge", {}).get("fingerprint") != _fingerprint(config.judge_identity())
    if rejudge:
        logger.warning("Judge settings changed since the checkpoint was written: "
                       "reusing the responses and judging every comparison again.")
    return rejudge


def write_checkpoint_settings(checkpoint_path: Path, config: PipelineConfig) -> None:
    meta_path = checkpoint_meta_path(checkpoint_path)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    parts = {"inference": config.inference_identity(), "judge": config.judge_identity()}
    meta_path.write_text(json.dumps({name: {"fingerprint": _fingerprint(identity), "config": identity}
                                     for name, identity in parts.items()}, indent=2), encoding="utf-8")


def apply_checkpoint(records: List[Record], checkpoint: Mapping[str, Record]) -> int:
    """Fill blank fields from the checkpoint, keyed by prompt_id. Returns rows restored."""
    restored = 0
    for record in records:
        saved = checkpoint.get(record["prompt_id"])
        if not saved:
            continue
        restored += 1
        for key, value in saved.items():
            if _is_blank(record.get(key)) and not _is_blank(value):
                record[key] = value
    return restored


_BQ_TABLE_RE = re.compile(r"^[A-Za-z0-9_\-]+(\.[A-Za-z0-9_\-]+){1,2}$")
_BQ_COLUMN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _bigquery():
    try:
        from google.cloud import bigquery
    except ImportError as exc:
        raise ConfigurationError("BigQuery support needs google-cloud-bigquery. Run: pip install google-cloud-bigquery") from exc
    return bigquery


def load_prompts_bigquery(table: str, column: str, project: Optional[str]) -> List[str]:
    if not _BQ_TABLE_RE.fullmatch(table) or not _BQ_COLUMN_RE.fullmatch(column):
        raise ConfigurationError(f"Invalid BigQuery table/column: {table!r} / {column!r}")
    bigquery = _bigquery()
    logger.info("Fetching evaluation dataset from BigQuery source: %s", table)
    client = bigquery.Client(project=project)
    # ORDER BY keeps --limit subsets and output order reproducible.
    rows = client.query(f"SELECT {column} AS question FROM `{table}` ORDER BY question").result()
    return [row["question"] for row in rows]


def upload_results_bigquery(
    records: Sequence[Record], columns: Sequence[str], numeric_columns: Iterable[str], table: str, project: Optional[str]
) -> None:
    """Replace ``table`` with the results (equivalent to the original if_exists='replace').

    Column types come from the pipeline config, never from column names, so a
    contestant called e.g. ``score_x`` cannot break the load.
    """
    if not _BQ_TABLE_RE.fullmatch(table):
        raise ConfigurationError(f"Invalid BigQuery table: {table!r}")
    numeric = set(numeric_columns)
    bigquery = _bigquery()
    schema = [bigquery.SchemaField(c, "FLOAT" if c in numeric else "STRING") for c in columns]
    rows = []
    for record in records:  # values restored from CSV checkpoints are strings
        row: Dict[str, Any] = {}
        for c in columns:
            value = record.get(c)
            if _is_blank(value):
                row[c] = None
            elif c in numeric:
                row[c] = float(value)
            else:
                row[c] = value if isinstance(value, str) else str(value)
        rows.append(row)
    job_config = bigquery.LoadJobConfig(schema=schema, write_disposition=bigquery.WriteDisposition.WRITE_TRUNCATE)
    logger.info("Uploading %d rows to BigQuery table %s", len(rows), table)
    bigquery.Client(project=project).load_table_from_json(rows, table, job_config=job_config).result()
    logger.info("BigQuery upload complete.")


# =============================================================================
# Gemini access
# =============================================================================


@dataclass(frozen=True)
class Generation:
    text: str
    output_tokens: int
    thought_tokens: int
    latency_s: float


class GeminiGenerator:
    """Thread-safe wrapper around ``client.interactions.create`` with retries."""

    def __init__(self, client: Any, config: PipelineConfig, *, sleep: Optional[Callable[[float], Any]] = None,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self._client = client
        self._config = config
        self._sleep = sleep
        self._clock = clock

    def generate(
        self,
        prompt: str,
        *,
        model: str,
        thinking_level: str,
        system_instruction: Optional[str] = None,
        response_format: Optional[Mapping[str, Any]] = None,
    ) -> Generation:
        request: Dict[str, Any] = {
            "model": model,
            "input": prompt,
            "generation_config": {
                "thinking_level": thinking_level,
                "max_output_tokens": self._config.max_output_tokens,
            },
            "store": self._config.store,
        }
        if system_instruction:
            request["system_instruction"] = system_instruction
        if response_format:
            request["response_format"] = dict(response_format)

        latency = {"seconds": 0.0}

        def once() -> Tuple[Any, str]:
            started = self._clock()
            try:
                interaction = self._client.interactions.create(**request, timeout=self._config.request_timeout_s)
            finally:
                latency["seconds"] = self._clock() - started  # successful attempt only, no backoff
            status = _get(interaction, "status")
            detail = f"Interaction {_get(interaction, 'id')} ended with status={status}: {_get(interaction, 'error')}"
            if status == "failed":
                raise InteractionFailedError(detail)  # retryable, per Google's guidance
            if status == "cancelled":
                raise RuntimeError(detail)
            text = _get(interaction, "output_text", "") or ""
            if not text.strip():
                raise EmptyResponseError(f"Empty response. {detail}")
            if status not in (None, "completed"):
                logger.warning("Interaction %s finished with status=%s; output may be truncated.",
                               _get(interaction, "id"), status)
            return interaction, text

        interaction, text = call_with_retries(
            once, self._config.retry, description=f"{model}@{thinking_level}", sleep=self._sleep
        )
        usage = _get(interaction, "usage")
        return Generation(
            text=text,
            output_tokens=_get(usage, "total_output_tokens", 0),
            thought_tokens=_get(usage, "total_thought_tokens", 0),
            latency_s=round(latency["seconds"], 3),
        )


# =============================================================================
# Phase 2: concurrent inference with checkpointing
# =============================================================================


class Checkpointer:
    """Persists all records every ``every`` updates (and on demand).

    Rows from an earlier checkpoint that are not part of this run (e.g. outside
    ``--limit``) are carried over, so results that were already paid for are never dropped.
    """

    def __init__(self, path: Path, columns_fn: Callable[[], List[str]], every: int,
                 carryover: Sequence[Record] = ()) -> None:
        self.path = path
        self._columns_fn = columns_fn
        self._every = max(1, every)
        self._pending = 0
        self._carryover = list(carryover)

    def tick(self, records: Sequence[Record]) -> None:
        self._pending += 1
        if self._pending >= self._every:
            self.flush(records)

    def flush(self, records: Sequence[Record]) -> None:
        write_csv_atomic(self.path, [*records, *self._carryover], self._columns_fn())
        self._pending = 0


def _run_parallel(
    work: Sequence[Tuple[Any, ...]],
    task: Callable[..., Any],
    on_result: Callable[[Tuple[Any, ...], Any], None],
    on_error: Callable[[Tuple[Any, ...], BaseException], None],
    max_workers: int,
    thread_name_prefix: str,
) -> None:
    """Run ``task(*item)`` concurrently; callbacks run on the calling thread only,
    so record mutation and checkpoint writes are never concurrent."""
    executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix=thread_name_prefix)
    try:
        futures: Dict[Future, Tuple[Any, ...]] = {executor.submit(task, *item): item for item in work}
        for future in as_completed(futures):
            item = futures[future]
            try:
                result = future.result()
            except Exception as exc:  # noqa: BLE001 - one failure must not stop the batch
                on_error(item, exc)
            else:
                on_result(item, result)
    except KeyboardInterrupt:
        _SHUTDOWN.set()  # workers stop retrying; queued work is cancelled below
        logger.warning("Interrupted: queued work cancelled; waiting for in-flight requests "
                       "(press Ctrl-C again to force quit).")
        raise
    finally:
        executor.shutdown(wait=False, cancel_futures=True)


def run_inference(
    records: List[Record],
    config: PipelineConfig,
    generator: GeminiGenerator,
    checkpointer: Checkpointer,
) -> int:
    """Fill each contestant's response column. Returns the number of failures."""
    work = [(i, c) for i, r in enumerate(records) for c in config.contestants if _is_blank(r.get(c.column))]
    if not work:
        logger.info("All responses already present (checkpoint). Skipping inference.")
        return 0
    logger.info("Inference: %d prompts x %d contestants -> %d pending calls.",
                len(records), len(config.contestants), len(work))
    questions = [r["question"] for r in records]  # snapshot: workers never touch the records
    failures = 0
    done = 0

    def task(index: int, contestant: Contestant) -> Generation:
        return generator.generate(
            questions[index],
            model=contestant.model,
            thinking_level=contestant.thinking_level,
            system_instruction=config.system_prompt or None,
        )

    def on_result(item: Tuple[Any, ...], generation: Generation) -> None:
        nonlocal done
        index, contestant = item
        record = records[index]
        record[contestant.column] = generation.text
        out_col, thought_col, latency_col = contestant.usage_columns()
        record[out_col], record[thought_col], record[latency_col] = (
            generation.output_tokens, generation.thought_tokens, generation.latency_s,
        )
        done += 1
        checkpointer.tick(records)
        if done % 10 == 0 or done == len(work):
            logger.info("Inference progress: %d/%d", done, len(work))

    def on_error(item: Tuple[Any, ...], exc: BaseException) -> None:
        nonlocal failures
        index, contestant = item
        failures += 1
        logger.error("Row %s %s failed: %s", records[index]["prompt_id"], contestant.name, exc)

    try:
        _run_parallel(work, task, on_result, on_error, config.max_workers, "Inference")
    finally:
        checkpointer.flush(records)
    return failures


# =============================================================================
# Phase 3: pairwise evaluation (LLM-as-a-judge)
# =============================================================================

VERDICT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        # Reasoning comes first so the model reasons before committing to a verdict.
        "reasoning": {"type": "string", "description": "Criterion-by-criterion comparison of the two responses."},
        "verdict": {"type": "string", "enum": ["A", "B", "tie"], "description": "The better response, or tie."},
    },
    "required": ["reasoning", "verdict"],
}

# Score convention of the original LangChain pairwise_string evaluator.
_SCORES = {"A": 1.0, "B": 0.0, "tie": 0.5}
_SWAP = {"A": "B", "B": "A", "tie": "tie"}


@dataclass(frozen=True)
class Verdict:
    value: Optional[str]  # "A", "B", or None for a tie (as LangChain reported it)
    score: float
    reasoning: str


class PairwiseJudge:
    """Compares two responses with Gemini 4 Argon and a JSON-schema verdict."""

    def __init__(self, generator: GeminiGenerator, config: PipelineConfig) -> None:
        self._generator = generator
        self._config = config
        criteria = "\n".join(f"- {name}: {desc}" for name, desc in config.criteria)
        self.system_instruction = (
            "You are an impartial expert evaluator. Compare two AI assistant responses to the same "
            f"user question against these criteria:\n{criteria}\n\n"
            "Do not let the order in which the responses are presented or their length influence you. "
            'Reason through each criterion, then answer "A" if Response A is better overall, '
            '"B" if Response B is better overall, or "tie" if they are equally good.'
        )

    def _prompt(self, question: str, response_a: str, response_b: str) -> str:
        return (
            f"<system_prompt_given_to_assistants>\n{self._config.system_prompt or '(none)'}\n"
            "</system_prompt_given_to_assistants>\n\n"
            f"<user_question>\n{question}\n</user_question>\n\n"
            f"<response_a>\n{response_a}\n</response_a>\n\n"
            f"<response_b>\n{response_b}\n</response_b>"
        )

    @staticmethod
    def parse_verdict(text: str) -> Tuple[str, str]:
        try:
            payload = json.loads(text)
            raw = str(payload["verdict"]).strip()
            reasoning = str(payload.get("reasoning", ""))
        except (ValueError, KeyError, TypeError) as exc:
            raise JudgeOutputError(f"Unparseable judge output: {text[:200]!r}") from exc
        verdict = {"a": "A", "b": "B", "tie": "tie", "c": "tie"}.get(raw.lower())  # "C" was LangChain's tie
        if verdict is None:
            raise JudgeOutputError(f"Unexpected verdict {raw!r}")
        return verdict, reasoning

    def _judge_once(self, question: str, response_a: str, response_b: str) -> Tuple[str, str]:
        generation = self._generator.generate(
            self._prompt(question, response_a, response_b),
            model=self._config.judge_model,
            thinking_level=self._config.judge_thinking_level,
            system_instruction=self.system_instruction,
            response_format={"type": "text", "mime_type": "application/json", "schema": VERDICT_SCHEMA},
        )
        return self.parse_verdict(generation.text)

    def judge(self, question: str, response_a: str, response_b: str) -> Verdict:
        verdict, reasoning = self._judge_once(question, response_a, response_b)
        if self._config.swap_positions:
            swapped, swapped_reasoning = self._judge_once(question, response_b, response_a)
            swapped = _SWAP[swapped]  # map back to the original labels
            reasoning = f"[A/B order] {reasoning}\n[B/A order] {swapped_reasoning}"
            if swapped != verdict:
                reasoning = f"Position-inconsistent verdicts ({verdict} vs {swapped}); scored as a tie.\n{reasoning}"
                verdict = "tie"
        return Verdict(None if verdict == "tie" else verdict, _SCORES[verdict], reasoning)


def run_evaluation(
    records: List[Record],
    config: PipelineConfig,
    judge: PairwiseJudge,
    checkpointer: Checkpointer,
) -> int:
    """Fill ``<a>_vs_<b>``, ``reasoning_<..>`` and ``score_<..>`` columns. Returns failures."""
    work = []
    missing: Dict[str, int] = {}
    for index, record in enumerate(records):
        for a, b in config.comparisons():
            key = comparison_key(a, b)
            if not _is_blank(record.get(f"score_{key}")):
                continue  # already judged (checkpoint)
            if _is_blank(record.get(a.column)) or _is_blank(record.get(b.column)):
                missing[key] = missing.get(key, 0) + 1
                continue
            work.append((index, a, b))
    for key, count in missing.items():
        logger.warning("Skipping %d row(s) for %s due to missing model predictions.", count, key)
    if not work:
        logger.info("No pending evaluations.")
        return 0
    logger.info("Evaluation: %d pending comparisons (swap_positions=%s).", len(work), config.swap_positions)
    snapshot = [(r["question"], {c.column: r.get(c.column) for c in config.contestants}) for r in records]
    failures = 0

    def task(index: int, a: Contestant, b: Contestant) -> Verdict:
        question, responses = snapshot[index]
        return judge.judge(question, str(responses[a.column]), str(responses[b.column]))

    def on_result(item: Tuple[Any, ...], verdict: Verdict) -> None:
        index, a, b = item
        key = comparison_key(a, b)
        records[index][key] = verdict.value
        records[index][f"reasoning_{key}"] = verdict.reasoning
        records[index][f"score_{key}"] = verdict.score
        checkpointer.tick(records)

    def on_error(item: Tuple[Any, ...], exc: BaseException) -> None:
        nonlocal failures
        index, a, b = item
        failures += 1
        logger.error("Failed %s evaluation on row %s: %s", comparison_key(a, b), records[index]["prompt_id"], exc)

    try:
        _run_parallel(work, task, on_result, on_error, config.max_workers, "Judge")
    finally:
        checkpointer.flush(records)
    return failures


# =============================================================================
# Reporting and orchestration
# =============================================================================


def evaluation_columns(config: PipelineConfig) -> List[str]:
    columns: List[str] = []
    for a, b in config.comparisons():
        key = comparison_key(a, b)
        columns += [key, f"reasoning_{key}", f"score_{key}"]
    return columns


def result_columns(config: PipelineConfig, include_eval: bool = True) -> List[str]:
    columns = ["prompt_id", "question"]
    for c in config.contestants:
        columns += [c.column, *c.usage_columns()]
    if include_eval:
        columns += evaluation_columns(config)
    return columns


def numeric_result_columns(config: PipelineConfig) -> set:
    numeric = {col for c in config.contestants for col in c.usage_columns()}
    numeric.update(f"score_{comparison_key(a, b)}" for a, b in config.comparisons())
    return numeric


def summarize(records: Sequence[Record], config: PipelineConfig) -> Dict[str, Any]:
    comparisons: Dict[str, Any] = {}
    for a, b in config.comparisons():
        key = comparison_key(a, b)
        scores = [float(r[f"score_{key}"]) for r in records if not _is_blank(r.get(f"score_{key}"))]
        comparisons[key] = {
            f"{a.name}_wins": sum(1 for s in scores if s == 1.0),
            f"{b.name}_wins": sum(1 for s in scores if s == 0.0),
            "ties": sum(1 for s in scores if s == 0.5),
            "not_evaluated": len(records) - len(scores),
            f"{a.name}_win_rate": round(statistics.fmean(scores), 3) if scores else None,  # ties count half
        }
    contestants: Dict[str, Any] = {}
    for c in config.contestants:
        out_col, thought_col, latency_col = c.usage_columns()
        rows = [r for r in records if not _is_blank(r.get(latency_col))]
        mean = lambda col: round(statistics.fmean(float(r[col]) for r in rows), 2) if rows else None  # noqa: E731
        contestants[c.name] = {
            "model": c.model, "thinking_level": c.thinking_level, "responses": len(rows),
            "avg_latency_s": mean(latency_col), "avg_output_tokens": mean(out_col),
            "avg_thought_tokens": mean(thought_col),
        }
    return {"comparisons": comparisons, "contestants": contestants}


def print_summary(summary: Mapping[str, Any]) -> None:
    print("\n=== CONTESTANTS (lower latency/tokens = cheaper) ===")
    for name, stats in summary["contestants"].items():
        print(f"{name:<16} {stats['model']}@{stats['thinking_level']:<7} responses={stats['responses']:<4} "
              f"avg_latency={stats['avg_latency_s']}s avg_output_tokens={stats['avg_output_tokens']} "
              f"avg_thought_tokens={stats['avg_thought_tokens']}")
    for key, counts in summary["comparisons"].items():
        print(f"\n=== Comparison Results for: {key} ===")
        for label, value in counts.items():
            print(f"  {label:<28} {value}")


@dataclass(frozen=True)
class PipelineInputs:
    csv_path: Optional[Path] = None
    csv_column: str = "question"
    bq_source_table: Optional[str] = None
    bq_source_column: str = "string_field_1"
    bq_dest_table: Optional[str] = None
    project: Optional[str] = None
    limit: Optional[int] = None
    fresh: bool = False


def run_pipeline(config: PipelineConfig, inputs: PipelineInputs, client: Any,
                 *, sleep: Optional[Callable[[float], Any]] = None) -> Tuple[Dict[str, Any], int]:
    """End-to-end run. Returns (summary, number of failed calls).

    ``sleep`` defaults to an interruptible wait, so Ctrl-C also cuts backoff short.
    """
    logger.info("Starting Pipeline Job...")
    _SHUTDOWN.clear()
    # Phase 1: data ingestion
    if inputs.bq_source_table:
        questions = load_prompts_bigquery(inputs.bq_source_table, inputs.bq_source_column, inputs.project)
    else:
        questions = load_prompts_csv(inputs.csv_path or SAMPLE_PROMPTS, inputs.csv_column)
    records = build_records(questions, inputs.limit)
    if not records:
        raise ConfigurationError("No prompts to evaluate.")
    logger.info("Loaded %d prompts.", len(records))

    output_dir = config.output_dir
    checkpoint_path = output_dir / "checkpoint.csv"
    if inputs.fresh:
        for path in (checkpoint_path, checkpoint_meta_path(checkpoint_path)):
            path.unlink(missing_ok=True)
    rejudge = check_checkpoint_settings(checkpoint_path, config)
    checkpoint = load_checkpoint(checkpoint_path)
    if rejudge:  # verdicts from the previous judge are stale, including rows outside this run
        for row in checkpoint.values():
            for column in evaluation_columns(config):
                row.pop(column, None)
    restored = apply_checkpoint(records, checkpoint)
    if restored:
        logger.info("Restored %d row(s) from checkpoint %s", restored, checkpoint_path)
    current = {r["prompt_id"] for r in records}
    carryover = [row for pid, row in checkpoint.items() if pid not in current]
    checkpointer = Checkpointer(checkpoint_path, lambda: result_columns(config), config.checkpoint_every,
                                carryover=carryover)
    if rejudge:
        checkpointer.flush(records)  # drop stale verdicts on disk *before* recording the new settings
    write_checkpoint_settings(checkpoint_path, config)

    generator = GeminiGenerator(client, config, sleep=sleep)
    # Phase 2: inference
    failures = run_inference(records, config, generator, checkpointer)
    write_csv_atomic(output_dir / "responses.csv", records, result_columns(config, include_eval=False))
    # Phase 3: evaluation
    failures += run_evaluation(records, config, PairwiseJudge(generator, config), checkpointer)

    # Phase 4: persistence and reporting
    columns = result_columns(config)
    write_csv_atomic(output_dir / "eval_results.csv", records, columns)
    summary = summarize(records, config)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if inputs.bq_dest_table:
        upload_results_bigquery(records, columns, numeric_result_columns(config), inputs.bq_dest_table, inputs.project)
    logger.info("Evaluation Complete. Results written to %s", output_dir.resolve())
    return summary, failures


# =============================================================================
# CLI
# =============================================================================


def _int_at_least(minimum: int) -> Callable[[str], int]:
    def parse(raw: str) -> int:
        value = int(raw)
        if value < minimum:
            raise argparse.ArgumentTypeError(f"must be >= {minimum}")
        return value
    return parse


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Pairwise LLM evaluation pipeline with Gemini 4 Argon as the judge.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(__doc__ or "").partition("Usage:")[2],  # __doc__ is None under python -OO
    )
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="Run inference + evaluation.")
    src = run.add_mutually_exclusive_group()
    src.add_argument("--input", type=Path, help=f"CSV of prompts (default: {SAMPLE_PROMPTS.name}).")
    src.add_argument("--bq-source-table", help="BigQuery table of prompts: project.dataset.table")
    run.add_argument("--input-column", default="question", help="CSV column holding the prompt.")
    run.add_argument("--bq-source-column", default="string_field_1")
    run.add_argument("--bq-dest-table", help="Replace this BigQuery table with the results.")
    run.add_argument("--project", default=os.environ.get("GOOGLE_CLOUD_PROJECT"), help="GCP project for BigQuery.")
    run.add_argument("--contestant", action="append", metavar="NAME=MODEL:LEVEL",
                     help="Repeatable. Default: argon_low / argon_medium / argon_high on gemini-4-argon.")
    run.add_argument("--judge-model", default=os.environ.get("GEMINI_MODEL", DEFAULT_MODEL))
    run.add_argument("--judge-thinking-level", choices=KNOWN_THINKING_LEVELS, default="medium")
    prompt = run.add_mutually_exclusive_group()
    prompt.add_argument("--system-prompt", default="", help="System prompt for every contestant.")
    prompt.add_argument("--system-prompt-file", type=Path)
    run.add_argument("--max-workers", type=_int_at_least(1), default=4)
    run.add_argument("--limit", type=_int_at_least(1), help="Only evaluate the first N prompts.")
    run.add_argument("--no-swap", action="store_true", help="Judge each pair once (halves judge cost, more bias).")
    run.add_argument("--output-dir", type=Path, default=Path("eval_output"))
    run.add_argument("--fresh", action="store_true",
                     help="Discard the existing checkpoint (needed after changing models, prompts or judge settings).")
    run.add_argument("--log-level", default="INFO", choices=("DEBUG", "INFO", "WARNING", "ERROR"))
    sub.add_parser("test", help="Run the offline unit tests (no API key required).")
    return parser


def run_self_tests(verbosity: int = 2) -> int:
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    return 0 if unittest.TextTestRunner(verbosity=verbosity).run(suite).wasSuccessful() else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.command == "test":
        return run_self_tests()
    logging.basicConfig(
        level=args.log_level,
        format="%(asctime)s [%(levelname)s] %(threadName)s: %(message)s",
        stream=sys.stderr,
    )
    try:
        system_prompt = args.system_prompt_file.read_text(encoding="utf-8") if args.system_prompt_file else args.system_prompt
        config = PipelineConfig(
            contestants=tuple(parse_contestant(s) for s in args.contestant) if args.contestant else DEFAULT_CONTESTANTS,
            judge_model=args.judge_model,
            judge_thinking_level=args.judge_thinking_level,
            system_prompt=system_prompt,
            max_workers=args.max_workers,
            swap_positions=not args.no_swap,
            output_dir=args.output_dir,
        )
        inputs = PipelineInputs(
            csv_path=args.input, csv_column=args.input_column,
            bq_source_table=args.bq_source_table, bq_source_column=args.bq_source_column,
            bq_dest_table=args.bq_dest_table, project=args.project, limit=args.limit, fresh=args.fresh,
        )
        summary, failures = run_pipeline(config, inputs, create_genai_client())
        print_summary(summary)
        if failures:
            logger.warning("%d call(s) failed; re-run the same command to retry only those (checkpoint).", failures)
        return 1 if failures else 0
    except (ConfigurationError, ValueError, OSError) as err:
        logger.error("Configuration error: %s", err)
        return 2
    except KeyboardInterrupt:
        logger.warning("Interrupted; progress is saved in the checkpoint.")
        return 130


# =============================================================================
# Offline unit tests (python eval_pipeline.py test)
# =============================================================================


class _HTTPError(Exception):
    def __init__(self, status: int) -> None:
        super().__init__(f"HTTP {status}")
        self.status_code = status


class _FakeGeminiClient:
    """Deterministic stand-in for the Interactions API.

    Contestant calls echo their thinking level. Judge calls (which carry a
    response_format) prefer whichever response mentions "high"; optionally the
    judge is position-biased to exercise the swap logic.
    """

    def __init__(self, *, judge_bias: Optional[str] = None, fail_contestant: Optional[str] = None,
                 transient_failures: int = 0) -> None:
        self.requests: List[Dict[str, Any]] = []
        self._lock = threading.Lock()
        self._judge_bias = judge_bias
        self._fail_contestant = fail_contestant
        self._transient_failures = transient_failures
        self.interactions = SimpleNamespace(create=self.create)

    def create(self, **request: Any) -> Dict[str, Any]:
        with self._lock:
            self.requests.append(request)
            if self._transient_failures:
                self._transient_failures -= 1
                raise _HTTPError(429)
        level = request["generation_config"]["thinking_level"]
        if "response_format" in request:
            if self._judge_bias:
                verdict = self._judge_bias
            else:
                a = request["input"].split("<response_a>")[1].split("</response_a>")[0]
                b = request["input"].split("<response_b>")[1].split("</response_b>")[0]
                verdict = "A" if "high" in a and "high" not in b else "B" if "high" in b and "high" not in a else "tie"
            text = json.dumps({"reasoning": "compared criteria", "verdict": verdict})
        else:
            if self._fail_contestant == level:
                raise _HTTPError(400)
            text = f"{level} answer to: {request['input']}"
        return {"id": "int", "status": "completed", "output_text": text,
                "usage": {"total_output_tokens": 10, "total_thought_tokens": {"low": 5, "medium": 50, "high": 500}.get(level, 1)}}


class _TempDirTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="eval_pipeline_test_"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def write_prompts(self, *questions: str) -> Path:
        path = self.tmp / "prompts.csv"
        with open(path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["question"])
            writer.writerows([q] for q in questions)
        return path

    def config(self, **overrides: Any) -> PipelineConfig:
        return replace(PipelineConfig(output_dir=self.tmp / "out", max_workers=3, retry=RetryPolicy(max_attempts=3)),
                       **overrides)


class TestDataHandling(_TempDirTestCase):
    def test_records_are_deduplicated_and_keyed(self):
        records = build_records(["What is 2+2?", " What is 2+2? ", "", "Hi"], limit=None)
        self.assertEqual([r["question"] for r in records], ["What is 2+2?", "Hi"])
        self.assertEqual(records[0]["prompt_id"], prompt_id("What is 2+2?"))
        self.assertEqual(len(build_records(["a", "b", "c"], limit=2)), 2)

    def test_csv_roundtrip_and_missing_column(self):
        path = self.write_prompts("Q1, with comma", 'Q2 "quoted"')
        self.assertEqual(load_prompts_csv(path), ["Q1, with comma", 'Q2 "quoted"'])
        with self.assertRaises(ConfigurationError):
            load_prompts_csv(path, column="prompt")

    def test_checkpoint_aligns_by_prompt_id_not_row_order(self):
        records = build_records(["first", "second"])
        records[0]["argon_low_response"] = "answer-first"
        write_csv_atomic(self.tmp / "ckpt.csv", records, ["prompt_id", "question", "argon_low_response"])
        reordered = build_records(["second", "first"])  # e.g. BigQuery without ORDER BY
        self.assertEqual(apply_checkpoint(reordered, load_checkpoint(self.tmp / "ckpt.csv")), 2)
        self.assertEqual(reordered[1]["argon_low_response"], "answer-first")
        self.assertTrue(_is_blank(reordered[0].get("argon_low_response")))
        self.assertEqual(list(self.tmp.glob("*.tmp")), [])  # atomic write leaves no temp files

    def test_bigquery_identifiers_are_validated(self):
        with self.assertRaises(ConfigurationError):
            load_prompts_bigquery("proj.ds.t`; DROP TABLE x; --", "string_field_1", None)
        with self.assertRaises(ConfigurationError):
            load_prompts_bigquery("proj.ds.table", "col; DROP", None)

    def test_bigquery_roundtrip_with_fake_client(self):
        calls: Dict[str, Any] = {}

        class FakeClient:
            def __init__(self, project=None):
                calls["project"] = project

            def query(self, sql):
                calls["sql"] = sql
                return SimpleNamespace(result=lambda: [{"question": "q1"}, {"question": "q2"}])

            def load_table_from_json(self, rows, table, job_config):
                calls.update(rows=rows, table=table, job_config=job_config)
                return SimpleNamespace(result=lambda: None)

        fake_bq = SimpleNamespace(
            Client=FakeClient,
            SchemaField=lambda name, kind: (name, kind),
            LoadJobConfig=lambda **kw: kw,
            WriteDisposition=SimpleNamespace(WRITE_TRUNCATE="WRITE_TRUNCATE"),
        )
        with mock.patch(f"{__name__}._bigquery", return_value=fake_bq):
            self.assertEqual(load_prompts_bigquery("proj.ds.prompts", "string_field_1", "proj"), ["q1", "q2"])
            self.assertEqual(calls["sql"], "SELECT string_field_1 AS question FROM `proj.ds.prompts` ORDER BY question")
            # A contestant named "score_x" must not be typed FLOAT just because of its name.
            columns = ["prompt_id", "question", "score_x_response", "argon_low_latency_s", "score_a_vs_b"]
            # Values restored from a CSV checkpoint arrive as strings; blanks become NULL.
            upload_results_bigquery(
                [{"prompt_id": "p", "question": "q", "score_x_response": "A long answer",
                  "argon_low_latency_s": "1.5", "score_a_vs_b": ""}],
                columns, {"argon_low_latency_s", "score_a_vs_b"}, "ds.results", "proj")
        self.assertEqual(calls["table"], "ds.results")
        self.assertEqual(calls["job_config"]["write_disposition"], "WRITE_TRUNCATE")
        self.assertIn(("argon_low_latency_s", "FLOAT"), calls["job_config"]["schema"])
        self.assertIn(("score_x_response", "STRING"), calls["job_config"]["schema"])
        self.assertEqual(calls["rows"], [{"prompt_id": "p", "question": "q", "score_x_response": "A long answer",
                                          "argon_low_latency_s": 1.5, "score_a_vs_b": None}])
        with self.assertRaises(ConfigurationError):  # fullmatch: no trailing newline sneaks through
            load_prompts_bigquery("proj.ds.prompts\n", "string_field_1", None)

    def test_long_fields_survive_checkpoint_roundtrip(self):
        records = build_records(["q"])
        records[0]["argon_low_response"] = "x" * 200_000  # above csv's default 128 KiB field limit
        path = self.tmp / "ckpt.csv"
        write_csv_atomic(path, records, ["prompt_id", "question", "argon_low_response"])
        self.assertEqual(len(load_checkpoint(path)[records[0]["prompt_id"]]["argon_low_response"]), 200_000)

    def test_clashing_result_columns_are_rejected(self):
        clashing = (Contestant("x", DEFAULT_MODEL, "low"), Contestant("y_response", DEFAULT_MODEL, "low"),
                    Contestant("x_vs_y", DEFAULT_MODEL, "low"))  # "x_vs_y_response" twice
        with self.assertRaises(ValueError):
            PipelineConfig(contestants=clashing)

    def test_cli_rejects_non_positive_limits(self):
        with mock.patch("sys.stderr", new=io.StringIO()), self.assertRaises(SystemExit):
            build_arg_parser().parse_args(["run", "--limit", "0"])

    def test_contestant_parsing(self):
        self.assertEqual(parse_contestant("deep=gemini-4-carbon:high"), Contestant("deep", "gemini-4-carbon", "high"))
        for bad in ("Bad=gemini-4-argon:low", "x=gemini-4-argon", "x=gemini-4-argon:turbo"):
            with self.assertRaises(ConfigurationError):
                parse_contestant(bad)
        with self.assertRaises(ValueError):
            PipelineConfig(contestants=DEFAULT_CONTESTANTS[:1])


def _scripted_client(outcomes: List[Any]) -> Any:
    """A client whose create() returns or raises the queued outcomes in order."""

    def create(**_: Any) -> Any:
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    return SimpleNamespace(interactions=SimpleNamespace(create=create))


class TestInference(_TempDirTestCase):
    def test_latency_excludes_retries_and_backoff(self):
        now = [0.0]
        client = _scripted_client([_HTTPError(429), {"status": "completed", "output_text": "ok", "usage": {}}])
        create = client.interactions.create

        def timed_create(**kwargs: Any) -> Any:
            now[0] += 0.5  # each attempt takes 0.5s
            return create(**kwargs)

        client.interactions.create = timed_create
        generator = GeminiGenerator(client, self.config(), clock=lambda: now[0],
                                    sleep=lambda s: now.__setitem__(0, now[0] + 10))
        with self.assertLogs("eval_pipeline", level="WARNING"):
            generation = generator.generate("q", model=DEFAULT_MODEL, thinking_level="low")
        self.assertEqual(generation.latency_s, 0.5)  # not 11.0

    def test_empty_responses_count_as_failures(self):
        config = self.config(contestants=DEFAULT_CONTESTANTS[:2])
        empty = SimpleNamespace(interactions=SimpleNamespace(
            create=lambda **_: {"id": "i", "status": "incomplete", "output_text": ""}))
        records = build_records(["q"])
        with self.assertLogs("eval_pipeline", level="ERROR"):
            failures = run_inference(records, config, GeminiGenerator(empty, config),
                                     Checkpointer(self.tmp / "c.csv", lambda: result_columns(config), 10))
        self.assertEqual(failures, 2)
        self.assertTrue(_is_blank(records[0].get("argon_low_response")))

    def test_failed_interactions_and_sdk_connection_errors_are_retried(self):
        APIConnectionError = type("APIConnectionError", (Exception,), {})
        client = _scripted_client([APIConnectionError("reset"), {"id": "i", "status": "failed", "error": "x"},
                                   {"status": "completed", "output_text": "ok"}])
        generator = GeminiGenerator(client, self.config(), sleep=lambda _: None)
        with self.assertLogs("eval_pipeline", level="WARNING") as logs:
            self.assertEqual(generator.generate("q", model=DEFAULT_MODEL, thinking_level="low").text, "ok")
        self.assertEqual(len(logs.records), 2)

    def test_abort_stops_retrying(self):
        abort = threading.Event()
        abort.set()
        calls: List[int] = []

        def flaky() -> None:
            calls.append(1)
            raise _HTTPError(503)

        with self.assertRaises(_HTTPError):
            call_with_retries(flaky, RetryPolicy(max_attempts=5), description="t", abort=abort)
        self.assertEqual(len(calls), 1)
    def test_requests_follow_argon_guidance(self):
        client = _FakeGeminiClient()
        config = self.config(system_prompt="Be brief.")
        records = build_records(["Why is the sky blue?"])
        ckpt = Checkpointer(self.tmp / "c.csv", lambda: result_columns(config), 10)
        self.assertEqual(run_inference(records, config, GeminiGenerator(client, config), ckpt), 0)
        levels = sorted(r["generation_config"]["thinking_level"] for r in client.requests)
        self.assertEqual(levels, ["high", "low", "medium"])
        for request in client.requests:
            self.assertEqual(request["model"], "gemini-4-argon")
            self.assertEqual(request["system_instruction"], "Be brief.")
            self.assertEqual(request["generation_config"]["max_output_tokens"], 32768)
            self.assertIs(request["store"], False)
            self.assertFalse({"temperature", "top_p", "top_k", "candidate_count"} & set(request["generation_config"]))
        self.assertEqual(records[0]["argon_high_response"], "high answer to: Why is the sky blue?")
        self.assertEqual(records[0]["argon_high_thought_tokens"], 500)

    def test_failures_are_isolated_and_resumable(self):
        config = self.config()
        records = build_records(["q1", "q2"])
        ckpt_path = self.tmp / "c.csv"
        ckpt = Checkpointer(ckpt_path, lambda: result_columns(config), 1)
        with self.assertLogs("eval_pipeline", level="ERROR"):
            failures = run_inference(records, config, GeminiGenerator(_FakeGeminiClient(fail_contestant="medium"), config), ckpt)
        self.assertEqual(failures, 2)

        resumed = build_records(["q2", "q1"])
        apply_checkpoint(resumed, load_checkpoint(ckpt_path))
        client = _FakeGeminiClient()
        run_inference(resumed, config, GeminiGenerator(client, config), Checkpointer(ckpt_path, lambda: result_columns(config), 1))
        self.assertEqual(len(client.requests), 2)  # only the two missing "medium" responses
        self.assertTrue(all(r["generation_config"]["thinking_level"] == "medium" for r in client.requests))

    def test_transient_errors_are_retried(self):
        config = self.config(contestants=DEFAULT_CONTESTANTS[:2], max_workers=1)
        records = build_records(["q"])
        client = _FakeGeminiClient(transient_failures=2)
        generator = GeminiGenerator(client, config, sleep=lambda _: None)
        with self.assertLogs("eval_pipeline", level="WARNING"):
            failures = run_inference(records, config, generator, Checkpointer(self.tmp / "c.csv", lambda: result_columns(config), 10))
        self.assertEqual((failures, len(client.requests)), (0, 4))


class TestJudge(_TempDirTestCase):
    def test_verdict_parsing(self):
        self.assertEqual(PairwiseJudge.parse_verdict('{"reasoning": "r", "verdict": "a"}'), ("A", "r"))
        self.assertEqual(PairwiseJudge.parse_verdict('{"reasoning": "r", "verdict": "C"}')[0], "tie")
        for bad in ("not json", '{"reasoning": "r"}', '{"verdict": "maybe"}'):
            with self.assertRaises(JudgeOutputError):
                PairwiseJudge.parse_verdict(bad)

    def test_structured_output_request_and_swap_consistency(self):
        client = _FakeGeminiClient()
        config = self.config()
        judge = PairwiseJudge(GeminiGenerator(client, config), config)
        verdict = judge.judge("q", "low answer", "high answer")
        self.assertEqual((verdict.value, verdict.score), ("B", 0.0))
        self.assertEqual(len(client.requests), 2)  # A/B and B/A orders
        request = client.requests[0]
        self.assertEqual(request["response_format"]["schema"], VERDICT_SCHEMA)
        self.assertEqual(request["response_format"]["mime_type"], "application/json")
        self.assertIn("simplicity", request["system_instruction"])
        self.assertIn("<response_a>\nlow answer\n</response_a>", request["input"])
        self.assertIn("<response_a>\nhigh answer\n</response_a>", client.requests[1]["input"])

    def test_position_bias_becomes_tie(self):
        config = self.config()
        verdict = PairwiseJudge(GeminiGenerator(_FakeGeminiClient(judge_bias="A"), config), config).judge("q", "x", "y")
        self.assertEqual((verdict.value, verdict.score), (None, 0.5))
        self.assertIn("Position-inconsistent", verdict.reasoning)

    def test_no_swap_uses_single_call(self):
        client = _FakeGeminiClient(judge_bias="A")
        config = self.config(swap_positions=False)
        verdict = PairwiseJudge(GeminiGenerator(client, config), config).judge("q", "x", "y")
        self.assertEqual((verdict.value, verdict.score, len(client.requests)), ("A", 1.0, 1))


class TestEndToEnd(_TempDirTestCase):
    def test_pipeline_outputs_and_summary(self):
        prompts = self.write_prompts("Explain TCP.", "Write a haiku.", "Explain TCP.")
        config = self.config()
        summary, failures = run_pipeline(config, PipelineInputs(csv_path=prompts), _FakeGeminiClient())
        self.assertEqual(failures, 0)
        out = config.output_dir
        for name in ("checkpoint.csv", "responses.csv", "eval_results.csv", "summary.json"):
            self.assertTrue((out / name).exists(), name)
        with open(out / "eval_results.csv", newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 2)  # duplicate prompt dropped
        self.assertEqual(rows[0]["argon_low_vs_argon_high"], "B")
        self.assertEqual(rows[0]["score_argon_low_vs_argon_medium"], "0.5")
        self.assertEqual(summary["comparisons"]["argon_medium_vs_argon_high"]["argon_high_wins"], 2)
        self.assertEqual(summary["contestants"]["argon_high"]["avg_thought_tokens"], 500)

        # A second run is fully served from the checkpoint: no new API calls.
        client = _FakeGeminiClient()
        run_pipeline(config, PipelineInputs(csv_path=prompts), client)
        self.assertEqual(client.requests, [])

    def test_checkpoint_keeps_rows_outside_the_current_limit(self):
        prompts = self.write_prompts("q1", "q2", "q3")
        config = self.config()
        run_pipeline(config, PipelineInputs(csv_path=prompts), _FakeGeminiClient())
        run_pipeline(config, PipelineInputs(csv_path=prompts, limit=1), _FakeGeminiClient())
        self.assertEqual(len(load_checkpoint(config.output_dir / "checkpoint.csv")), 3)  # nothing paid for is lost
        with open(config.output_dir / "eval_results.csv", newline="", encoding="utf-8") as handle:
            self.assertEqual(len(list(csv.DictReader(handle))), 1)  # this run's results: just the limit
        client = _FakeGeminiClient()
        run_pipeline(config, PipelineInputs(csv_path=prompts), client)
        self.assertEqual(client.requests, [])  # all three rows still resume from the checkpoint

    def test_changed_settings_refuse_to_reuse_the_checkpoint(self):
        prompts = self.write_prompts("q1")
        run_pipeline(self.config(), PipelineInputs(csv_path=prompts), _FakeGeminiClient())
        changed = self.config(system_prompt="Answer in French.")
        with self.assertRaises(ConfigurationError) as ctx:
            run_pipeline(changed, PipelineInputs(csv_path=prompts), _FakeGeminiClient())
        self.assertIn("system_prompt", str(ctx.exception))
        client = _FakeGeminiClient()
        run_pipeline(changed, PipelineInputs(csv_path=prompts, fresh=True), client)
        self.assertTrue(client.requests)  # --fresh recomputes everything with the new settings
        self.assertTrue(all(r.get("system_instruction") for r in client.requests))

    def test_judge_only_change_rejudges_without_regenerating(self):
        prompts = self.write_prompts("q1", "q2")
        run_pipeline(self.config(), PipelineInputs(csv_path=prompts), _FakeGeminiClient())
        client = _FakeGeminiClient()
        with self.assertLogs("eval_pipeline", level="WARNING"):
            run_pipeline(self.config(judge_thinking_level="high"), PipelineInputs(csv_path=prompts), client)
        self.assertEqual(len(client.requests), 2 * 3 * 2)  # prompts x comparisons x (A/B + B/A), no inference
        self.assertTrue(all("response_format" in r for r in client.requests))
        unchanged = _FakeGeminiClient()
        run_pipeline(self.config(judge_thinking_level="high"), PipelineInputs(csv_path=prompts), unchanged)
        self.assertEqual(unchanged.requests, [])  # the new verdicts were checkpointed

    def test_checkpoint_without_settings_record_is_refused_clearly(self):
        prompts = self.write_prompts("q1")
        config = self.config()
        write_csv_atomic(config.output_dir / "checkpoint.csv", build_records(["q1"]), ["prompt_id", "question"])
        with self.assertRaises(ConfigurationError) as ctx:
            run_pipeline(config, PipelineInputs(csv_path=prompts), _FakeGeminiClient())
        self.assertIn("no settings record", str(ctx.exception))

    def test_cli_backoff_is_interruptible(self):
        captured: Dict[str, Any] = {}
        with mock.patch(f"{__name__}.run_pipeline", side_effect=lambda *a, **kw: captured.update(kw) or ({}, 0)), \
                mock.patch(f"{__name__}.create_genai_client"), mock.patch(f"{__name__}.print_summary"), \
                mock.patch("logging.basicConfig"):
            main(["run", "--output-dir", str(self.tmp / "o")])
        self.assertIsNone(captured.get("sleep"))  # the CLI keeps the interruptible default

    def test_cli_requires_credentials(self):
        with mock.patch.dict(os.environ, {}, clear=True), mock.patch("logging.basicConfig"), \
                self.assertLogs("eval_pipeline", level="ERROR"):
            self.assertEqual(main(["run", "--output-dir", str(self.tmp / "o")]), 2)


if __name__ == "__main__":
    sys.exit(main())
