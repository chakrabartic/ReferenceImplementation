#!/usr/bin/env python3
"""Reference Implementation of a RAG ingestor for Gemini Enterprise (Gemini 4 Argon).

Watches a Cloud Storage bucket (optionally under a prefix) and pre-processes the
modalities a Gemini Enterprise unstructured Data Store cannot index natively
(video, audio, and Outlook ``.msg`` / RFC 822 ``.eml`` emails with nested
attachments) into Markdown plus extracted subresources, then imports everything
indexable into the Data Store:

  * ``<full_path_of_original>.md``: Markdown with clickable links back to the source.
  * ``<full_path_of_original>-data/<subresource>``:
      - video keyframes: ``<full_path_of_original>-data/<frame_number>.jpeg``
        (``1.jpeg``, ``2.jpeg``, ...)
      - email attachments: ``<full_path_of_original>-data/<attachment_filename>``
      - video, audio and email attachments are processed recursively into
        ``<full_path_of_original>-data/<attachment>.md`` and
        ``<full_path_of_original>-data/<attachment>-data/<subresource>``

Native documents (PDF, Office, HTML, text, Markdown and images) are imported as is.

Key architecture highlights:
  1. Scenes are extracted by ``gemini-4-argon`` through the Interactions API
     (``client.interactions.create``). The recording is referenced by its
     ``gs://`` URI in a ``video`` or ``audio`` content block (video uses
     ``resolution: "low"``), so long recordings are read straight from Cloud
     Storage without inline payload limits. Structured output
     (``response_format`` with a JSON schema) returns the scenes, and both the
     interaction status and the JSON are validated, so truncated output is
     never indexed.
  2. Links are rendered deterministically in Python, never by the model. Model
     and email text is escaped (email bodies go in a verbatim fenced block), so
     it cannot inject headings or break links.
  3. A single ``ffmpeg -vf fps=1/<interval>`` pass extracts ``<frame_number>.jpeg``
     before the paid Gemini call. Attachments are untrusted, so ffmpeg only
     reads local files and gets an explicit demuxer.
  4. ``extract_msg`` parses ``.msg`` (including embedded Outlook items and
     HTML-only bodies) and the stdlib ``email`` package parses ``.eml``
     (including nested ``message/rfc822``), under one recursive dispatcher with
     a depth limit. Attachment scenes are cached, so a retried email does not
     pay for the same recording twice.
  5. ``.watcher_state.json`` tracks source generations, derived objects,
     failures (with backoff) and pending Data Store work. One bad file cannot
     stop the watcher, transient errors never use up a file's attempts, Data
     Store failures are retried without re-running Gemini, concurrent state
     writes are detected, and stale documents are purged when sources change
     or are deleted.

Docs:
  * Gemini 4 Argon:      https://aistudio.google.com/docs/whats-new-gemini-4-argon
  * Video understanding: https://aistudio.google.com/docs/video-understanding
  * Media resolution:    https://aistudio.google.com/docs/media-resolution
  * Structured output:   https://aistudio.google.com/docs/structured-output

Usage:
  python rag_ingestor.py --project-id my-project --bucket gs://my-bucket/docs --once
  python rag_ingestor.py --project-id my-project --bucket gs://my-bucket/docs   # watch, polling every 15 s
  python rag_ingestor.py test                                                    # offline unit tests
"""

from __future__ import annotations

import argparse
import contextlib
import email
import email.policy
import hashlib
import importlib.util
import io
import json
import logging
import math
import mimetypes
import os
import pathlib
import random
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import types
import unicodedata
import unittest
import urllib.parse
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from html.parser import HTMLParser
from typing import Any, Callable, Iterable, Mapping, Optional, Protocol, Sequence, TypeVar
from unittest import mock

logger = logging.getLogger("rag_ingestor")

DEFAULT_MODEL = "gemini-4-argon"
DEFAULT_DATA_STORE_ID = "prd-unstructured-docs-store"
DEFAULT_LOCATION = "global"
DEFAULT_BROWSER_HOST = "storage.cloud.google.com"
THINKING_LEVELS = ("low", "medium", "high")
# Per-item video resolutions accepted by the Interactions API (VideoContent.resolution).
MEDIA_RESOLUTIONS = ("low", "medium", "high", "ultra_high")
# Gemini 4 Argon spends part of max_output_tokens on thinking. Google recommends
# at least 32,768 whenever the limit is set explicitly.
MIN_RECOMMENDED_MAX_OUTPUT_TOKENS = 32_768
DEFAULT_MAX_OUTPUT_TOKENS = 65_536
# Gemini 4 calls can take minutes; Google recommends client timeouts of 15 minutes or more.
DEFAULT_REQUEST_TIMEOUT_S = 900.0
RETRYABLE_HTTP_STATUS = frozenset({408, 429, 500, 502, 503, 504})
MAX_RECURSION_DEPTH = 3
STATE_FILE_NAME = ".watcher_state.json"
STATE_VERSION = 2
MARKDOWN_CONTENT_TYPE = "text/markdown"
# GcsSource accepts up to 100,000 files per request with data_schema="content";
# smaller batches keep each import operation well inside its timeout.
IMPORT_BATCH_SIZE = 1_000
IMPORT_TIMEOUT_S = 1_800
FFMPEG_TIMEOUT_S = 3_600
# Cloud Storage allows about one write per second to the same object name.
STATE_WRITE_SPACING_S = 1.1
CHECKPOINT_AFTER_WORK_S = 2.0
CHECKPOINT_INTERVAL_S = 30.0
MAX_ERROR_CHARS = 500
MAX_ATTACHMENT_STEM_CHARS = 100
# A failed source is retried on later scans with exponential backoff.
RETRY_BACKOFF_BASE_S = 60.0
RETRY_BACKOFF_MAX_S = 3_600.0
# Transient failures don't use up a source's attempts, but a source that keeps
# failing transiently is skipped after this many tries (about a day of backoff).
MAX_TRANSIENT_FAILURES = 30
IMPORT_POLL_INTERVAL_S = 10.0
# Scenes of email attachments are cached next to their keyframes, so retrying or
# re-sending an email does not pay for the same recording twice.
SCENE_CACHE_NAME = "scenes.json"
# Recordings and attachments are untrusted: ffmpeg gets an explicit demuxer
# instead of probing (which could open playlists that reference other files).
FFMPEG_DEMUXERS = {".mp4": "mp4", ".mov": "mov", ".webm": "webm", ".avi": "avi"}

# MIME types are the values the Interactions API accepts for VideoContent and
# AudioContent. Some differ from the IANA names the original used: video/mov
# (not video/quicktime), video/avi (not video/x-msvideo), audio/m4a (not audio/mp4).
VIDEO_MIME_TYPES: dict[str, str] = {
    ".mp4": "video/mp4",
    ".mov": "video/mov",
    ".webm": "video/webm",
    ".avi": "video/avi",
}
AUDIO_MIME_TYPES: dict[str, str] = {
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".m4a": "audio/m4a",
    ".flac": "audio/flac",
    ".ogg": "audio/ogg",
}
MEDIA_MIME_TYPES: dict[str, str] = {**VIDEO_MIME_TYPES, **AUDIO_MIME_TYPES}
EMAIL_EXTENSIONS = frozenset({".msg", ".eml"})
IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".gif", ".webp"})
NATIVE_DOC_EXTENSIONS = frozenset({".pdf", ".docx", ".pptx", ".xlsx", ".txt", ".html", ".md"}) | IMAGE_EXTENSIONS
SOURCE_EXTENSIONS = frozenset(MEDIA_MIME_TYPES) | EMAIL_EXTENSIONS
# The original also processed .mkv, which is not an Interactions API video type.
# Objects derived from it are still recognized, so they are never ingested as sources.
LEGACY_SOURCE_EXTENSIONS = frozenset({".mkv"})
_DERIVED_PATH_RE = re.compile(
    r"\.(?:%s)(?:-data/|\.md$)"
    % "|".join(sorted(re.escape(ext[1:]) for ext in SOURCE_EXTENSIONS | LEGACY_SOURCE_EXTENSIONS)),
    re.IGNORECASE,
)
_BUCKET_NAME_RE = re.compile(r"[a-z0-9][a-z0-9._-]{1,220}[a-z0-9]")

T = TypeVar("T")


class ConfigurationError(RuntimeError):
    """Missing dependencies or credentials, or an invalid setting."""


class SceneExtractionError(RuntimeError):
    """Gemini returned no usable scenes (cancelled, empty or invalid output)."""


class TruncatedOutputError(SceneExtractionError):
    """The output hit max_output_tokens. Retrying with the same budget would be billed again."""


class InteractionFailedError(RuntimeError):
    """The interaction ended with status="failed". Google's guidance is to retry the request."""


class FrameExtractionError(RuntimeError):
    """ffmpeg could not extract keyframes."""


class StateError(RuntimeError):
    """The watcher state file cannot be read."""


class StateConflictError(RuntimeError):
    """Another writer changed the watcher state file (generation precondition failed)."""


class ShutdownRequested(RuntimeError):
    """A graceful shutdown interrupted a wait."""


class GeminiTimeoutError(TimeoutError):
    """A Gemini call timed out. It may still finish, and be billed, on the server, so it is
    not retried within the call, and it uses up one of the source's attempts."""


# =============================================================================
# Retries and SDK helpers
# =============================================================================


@dataclass(frozen=True)
class RetryPolicy:
    """Exponential backoff with jitter, applied to transient failures only."""

    max_attempts: int = 4
    initial_delay_s: float = 2.0
    backoff_factor: float = 2.0
    max_delay_s: float = 60.0


def http_status_of(exc: BaseException) -> Optional[int]:
    """Best-effort HTTP status across google-genai, google-api-core and httpx errors."""
    for attr in ("status_code", "code", "status"):
        value = getattr(exc, attr, None)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    for attr in ("response", "raw_response"):
        value = getattr(getattr(exc, attr, None), "status_code", None)
        if isinstance(value, int):
            return value
    return None


# Connection-level failures carry no HTTP status, so they are matched by class
# name (no private SDK imports): google-genai wraps Interactions transport
# failures in APIConnectionError, its generated client can raise
# NoResponseError, httpx raises TransportError subclasses, and the Cloud
# clients raise google-api-core RetryError and requests ConnectionError,
# ChunkedEncodingError and Timeout.
TRANSIENT_ERROR_NAMES = frozenset({
    "APIConnectionError", "APITimeoutError", "NoResponseError", "TransportError",
    "RetryError", "ConnectionError", "ChunkedEncodingError", "Timeout",
})


def is_transient_error(exc: BaseException) -> bool:
    """True for rate limits, server errors, timeouts, connection failures and
    failed interactions. Follows explicit cause chains (``raise ... from ...``)."""
    seen: set[int] = set()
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


def is_timeout_error(exc: BaseException) -> bool:
    """True for client or gateway timeouts anywhere in the explicit cause chain."""
    seen: set[int] = set()
    current: Optional[BaseException] = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, TimeoutError) or http_status_of(current) in (408, 504):
            return True
        if any("Timeout" in cls.__name__ for cls in type(current).__mro__):
            return True
        current = current.__cause__
    return False


def is_retryable_error(exc: BaseException) -> bool:
    """Transient errors that don't use up a source's attempts: rate limits, server
    and connection errors, Cloud Storage timeouts, failed interactions. Gemini
    timeouts are excluded, because the request may still finish, and be billed,
    on the server."""
    return is_transient_error(exc) and not isinstance(exc, GeminiTimeoutError)


def _is_retryable_within_gemini_call(exc: BaseException) -> bool:
    return is_transient_error(exc) and not is_timeout_error(exc)


def call_with_retries(
    fn: Callable[[], T],
    policy: RetryPolicy,
    *,
    description: str,
    abort: Optional[threading.Event] = None,
    retryable: Callable[[BaseException], bool] = is_transient_error,
    rng: Callable[[], float] = random.random,
) -> T:
    """Call ``fn`` and retry ``retryable`` errors with backoff. Setting ``abort``
    (graceful shutdown) ends the backoff wait and stops further retries."""
    abort = abort if abort is not None else threading.Event()
    attempt = 0
    while True:
        attempt += 1
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - classified below
            if attempt >= policy.max_attempts or abort.is_set() or not retryable(exc):
                raise
            delay = min(policy.max_delay_s, policy.initial_delay_s * policy.backoff_factor ** (attempt - 1))
            delay *= 0.5 + rng() / 2  # "equal jitter": uniform in [delay/2, delay)
            logger.warning(
                "%s failed (attempt %d/%d): %s. Retrying in %.1fs.",
                description, attempt, policy.max_attempts, exc, delay,
            )
            if abort.wait(delay):
                raise


def _get(obj: Any, name: str, default: Any = None) -> Any:
    """Read a field from an SDK model (attribute) or a plain dict (key)."""
    if obj is None:
        return default
    value = obj.get(name) if isinstance(obj, Mapping) else getattr(obj, name, None)
    return default if value is None else value


def _error_text(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"[:MAX_ERROR_CHARS]


# =============================================================================
# Paths, links and Markdown escaping
# =============================================================================


def parse_bucket_and_prefix(bucket_arg: str) -> tuple[str, str]:
    """Splits ``gs://<bucket>/<optional_prefix>`` into ``(bucket_name, prefix)``."""
    cleaned = bucket_arg.strip()
    if cleaned.startswith("gs://"):
        cleaned = cleaned[5:]
    bucket, _, prefix = cleaned.partition("/")
    return bucket, prefix.strip("/")


def is_derived_object(object_name: str) -> bool:
    """True only for a generated ``<source>.md`` or an object inside ``<source>-data/``."""
    return bool(_DERIVED_PATH_RE.search(object_name))


def file_extension(path: str) -> str:
    return pathlib.PurePosixPath(path).suffix.lower()


def _quote_path(path: str) -> str:
    return "/".join(urllib.parse.quote(part, safe="") for part in path.split("/"))


@dataclass(frozen=True)
class LinkBuilder:
    """Deterministic gs://, authenticated-browser and Cloud Console links."""

    bucket: str
    project: str
    browser_host: str = DEFAULT_BROWSER_HOST

    def gcs_uri(self, path: str) -> str:
        return f"gs://{self.bucket}/{path}"

    def browser_url(self, path: str) -> str:
        return f"https://{self.browser_host}/{self.bucket}/{_quote_path(path)}"

    def console_url(self, path: str) -> str:
        return (
            f"https://console.cloud.google.com/storage/browser/_details/"
            f"{self.bucket}/{_quote_path(path)}?project={self.project}"
        )

    def console_folder_url(self, folder: str) -> str:
        return (
            f"https://console.cloud.google.com/storage/browser/"
            f"{self.bucket}/{_quote_path(folder.strip('/'))}?project={self.project}"
        )


_WHITESPACE_RE = re.compile(r"\s+")
_MD_INLINE_SPECIAL_RE = re.compile(r"([\\`\[\]<>|])")
_BACKTICK_RUN_RE = re.compile(r"`+")


def _one_line(text: Any) -> str:
    return _WHITESPACE_RE.sub(" ", "" if text is None else str(text)).strip()


def md_inline(text: Any) -> str:
    """Single-line, Markdown-safe text for headings, list items and link text.

    Collapsing whitespace stops model or email text from starting a new block
    (for example a fake heading); escaping keeps links, code and tables intact.
    A leading ``#`` is escaped because it starts a heading inside a list item.
    """
    value = _MD_INLINE_SPECIAL_RE.sub(r"\\\1", _one_line(text))
    return f"\\{value}" if value.startswith("#") else value


def md_code(text: Any, *, table_cell: bool = False) -> str:
    """Inline code span that stays intact even when ``text`` contains backticks."""
    value = _one_line(text)
    if not value:
        return ""
    fence = "`" * (max((len(run) for run in _BACKTICK_RUN_RE.findall(value)), default=0) + 1)
    pad = " " if value[0] == "`" or value[-1] == "`" else ""
    span = f"{fence}{pad}{value}{pad}{fence}"
    return span.replace("|", "\\|") if table_cell else span


def md_fence(text: str, info: str = "text") -> str:
    """Verbatim fenced code block for multi-line text (email bodies).

    Nothing inside is parsed as Markdown or HTML, and the fence is longer than
    any backtick run in ``text``, so the text cannot close it early. Every
    heading in a document is therefore one we rendered, with its source link.
    """
    if not text:
        return ""
    fence = "`" * max(3, max((len(run) for run in _BACKTICK_RUN_RE.findall(text)), default=0) + 1)
    return f"{fence}{info}\n{text}\n{fence}"


# =============================================================================
# 1. Video & audio: Gemini 4 Argon scene extraction
#    -> `<full_path_of_original>.md`
#    -> `<full_path_of_original>-data/<frame_number>.jpeg`
# =============================================================================


@dataclass(frozen=True)
class Scene:
    start_sec: int
    end_sec: int
    title: str
    on_screen_text: str
    spoken_audio: str
    key_facts: tuple[str, ...] = ()


SCENE_PROMPT = (
    "Segment this recording into chronological scenes. For each scene return "
    "exact start_sec and end_sec, a concise title, all visible on-screen text, "
    "a verbatim transcript of spoken audio, and key_facts (metrics, KPI targets, "
    "dollar amounts, risk score thresholds, and approval codes)."
)

# Hand-written equivalent of the original `response_schema=list[Scene]`, wrapped
# in an object as in Google's structured-output examples. Keep it in sync with
# `Scene` (a unit test checks that the fields match).
SCENE_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "scenes": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "properties": {
                    "start_sec": {
                        "type": "integer", "minimum": 0,
                        "description": "Scene start, in whole seconds from the beginning.",
                    },
                    "end_sec": {
                        "type": "integer", "minimum": 0,
                        "description": "Scene end, in whole seconds from the beginning.",
                    },
                    "title": {"type": "string", "description": "Concise scene title."},
                    "on_screen_text": {"type": "string", "description": "All visible on-screen text; empty if none."},
                    "spoken_audio": {
                        "type": "string",
                        "description": "Verbatim transcript of the spoken audio; empty if none.",
                    },
                    "key_facts": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": (
                            "Metrics, KPI targets, dollar amounts, risk score thresholds and approval codes."
                        ),
                    },
                },
                "required": ["start_sec", "end_sec", "title", "on_screen_text", "spoken_audio", "key_facts"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["scenes"],
    "additionalProperties": False,
}


def _scene_from_item(item: Any, index: int) -> Scene:
    if not isinstance(item, Mapping):
        raise SceneExtractionError(f"scene {index} is not a JSON object")

    def seconds(key: str) -> int:
        value = item.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise SceneExtractionError(f"scene {index}: {key} must be a number, got {value!r}")
        return max(0, int(value))

    def text(key: str) -> str:
        value = item.get(key)
        if value is None:
            return ""
        if not isinstance(value, str):
            raise SceneExtractionError(f"scene {index}: {key} must be a string")
        return value.strip()

    facts = item.get("key_facts") or []
    if not isinstance(facts, list):
        raise SceneExtractionError(f"scene {index}: key_facts must be an array")
    start = seconds("start_sec")
    return Scene(
        start_sec=start,
        end_sec=max(start, seconds("end_sec")),
        title=text("title"),
        on_screen_text=text("on_screen_text"),
        spoken_audio=text("spoken_audio"),
        key_facts=tuple(fact.strip() for fact in facts if isinstance(fact, str) and fact.strip()),
    )


def parse_scenes(payload: Any) -> list[Scene]:
    """Validates the structured output and returns scenes in chronological order."""
    items = payload.get("scenes") if isinstance(payload, Mapping) else payload
    if not isinstance(items, list):
        raise SceneExtractionError("expected a JSON object with a 'scenes' array")
    scenes = [_scene_from_item(item, index) for index, item in enumerate(items)]
    if not scenes:
        raise SceneExtractionError("the model returned no scenes")
    return sorted(scenes, key=lambda scene: (scene.start_sec, scene.end_sec))


USAGE_FIELDS = (
    ("input_tokens", "total_input_tokens"),
    ("output_tokens", "total_output_tokens"),
    ("thought_tokens", "total_thought_tokens"),
    ("cached_tokens", "total_cached_tokens"),
)
_PROMPT_FINGERPRINT = hashlib.sha256(
    (SCENE_PROMPT + json.dumps(SCENE_RESPONSE_SCHEMA, sort_keys=True)).encode("utf-8")
).hexdigest()


def empty_usage() -> dict[str, int]:
    return {name: 0 for name, _ in USAGE_FIELDS}


def usage_of(interaction: Any) -> dict[str, int]:
    usage = _get(interaction, "usage")
    return {name: int(_get(usage, attr, 0) or 0) for name, attr in USAGE_FIELDS}


def add_usage(total: dict[str, int], extra: Mapping[str, int]) -> None:
    for name, value in extra.items():
        total[name] = total.get(name, 0) + int(value)


def interaction_text(interaction: Any) -> str:
    """``interaction.output_text``, else the text of every ``model_output`` step."""
    text = _get(interaction, "output_text")
    if isinstance(text, str) and text:
        return text
    parts: list[str] = []
    for step in _get(interaction, "steps", []) or []:
        if _get(step, "type") != "model_output":
            continue
        for block in _get(step, "content", []) or []:
            if _get(block, "type") == "text" and isinstance(_get(block, "text"), str):
                parts.append(_get(block, "text"))
    return "".join(parts)


class SceneExtractor:
    """Segments a video or audio recording into scenes with Gemini 4 Argon."""

    def __init__(
        self,
        client: Any,
        *,
        model: str = DEFAULT_MODEL,
        thinking_level: str = "medium",
        max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
        request_timeout_s: float = DEFAULT_REQUEST_TIMEOUT_S,
        media_resolution: str = "low",
        store: bool = False,
        retry: RetryPolicy = RetryPolicy(),
        abort: Optional[threading.Event] = None,
    ) -> None:
        if thinking_level not in THINKING_LEVELS:
            raise ConfigurationError(f"thinking_level must be one of {THINKING_LEVELS}, got {thinking_level!r}")
        if media_resolution not in MEDIA_RESOLUTIONS:
            raise ConfigurationError(f"media_resolution must be one of {MEDIA_RESOLUTIONS}, got {media_resolution!r}")
        if max_output_tokens < 1 or request_timeout_s <= 0:
            raise ConfigurationError("max_output_tokens and request_timeout_s must be positive")
        if max_output_tokens < MIN_RECOMMENDED_MAX_OUTPUT_TOKENS:
            logger.warning(
                "max_output_tokens=%d is below the %d recommended for Gemini 4 Argon; "
                "thinking may use up the budget and truncate the scenes.",
                max_output_tokens, MIN_RECOMMENDED_MAX_OUTPUT_TOKENS,
            )
        if not model.startswith("gemini-4"):
            logger.warning(
                "Model %r is not a Gemini 4 model; this implementation is tuned for %s.", model, DEFAULT_MODEL
            )
        self.client = client
        self.model = model
        self.thinking_level = thinking_level
        self.max_output_tokens = max_output_tokens
        self.request_timeout_s = request_timeout_s
        self.media_resolution = media_resolution
        # Each call is single-turn, so nothing needs to be stored server-side;
        # this also keeps enterprise content out of interaction logs. Outputs
        # longer than one 32K-token hop make the SDK resend the input.
        self.store = store
        self.retry = retry
        self.abort = abort
        # Every interaction the API returns, usable or not, so failed calls are costed too.
        self.calls = 0
        self.usage = empty_usage()

    def cache_key(self, content_sha256: str) -> dict[str, str]:
        """Identifies a scene result: the recording's bytes plus every setting that shapes the output."""
        return {
            "content_sha256": content_sha256,
            "model": self.model,
            "thinking_level": self.thinking_level,
            "media_resolution": self.media_resolution,
            "prompt_sha256": _PROMPT_FINGERPRINT,
        }

    def build_request(self, gcs_uri: str, mime_type: str) -> dict[str, Any]:
        """Interactions request body. No temperature: it is deprecated and ignored by Argon."""
        kind = "video" if mime_type.startswith("video/") else "audio"
        media: dict[str, Any] = {"type": kind, "uri": gcs_uri, "mime_type": mime_type}
        if kind == "video":
            media["resolution"] = self.media_resolution  # per-item; AudioContent has no resolution
        return {
            "model": self.model,
            "input": [media, {"type": "text", "text": SCENE_PROMPT}],
            "response_format": {"type": "text", "mime_type": "application/json", "schema": SCENE_RESPONSE_SCHEMA},
            "generation_config": {"thinking_level": self.thinking_level, "max_output_tokens": self.max_output_tokens},
            "store": self.store,
        }

    def extract(self, gcs_uri: str, mime_type: str) -> list[Scene]:
        """Returns the scenes. Raises SceneExtractionError on unusable output."""
        request = self.build_request(gcs_uri, mime_type)

        def attempt() -> Any:
            # `timeout` caps the whole call, including any SDK continuation hops.
            interaction = self.client.interactions.create(**request, timeout=self.request_timeout_s)
            self.calls += 1
            add_usage(self.usage, usage_of(interaction))
            if _get(interaction, "status") == "failed":  # retryable, per Google's guidance
                raise InteractionFailedError(
                    f"interaction {_get(interaction, 'id')} failed: {_get(interaction, 'error')}"
                )
            return interaction

        started = time.monotonic()
        try:
            interaction = call_with_retries(
                attempt, self.retry, description=f"Scene extraction for {gcs_uri}", abort=self.abort,
                retryable=_is_retryable_within_gemini_call,
            )
        except Exception as exc:
            if is_timeout_error(exc) and not isinstance(exc, GeminiTimeoutError):
                raise GeminiTimeoutError(
                    f"Gemini timed out for {gcs_uri} (--request-timeout {self.request_timeout_s:.0f}s): {exc}"
                ) from exc
            raise
        status = _get(interaction, "status")
        if status in ("incomplete", "requires_continuation"):
            raise TruncatedOutputError(
                f"output was truncated (status={status}, max_output_tokens={self.max_output_tokens}); "
                "raise --max-output-tokens or lower --thinking-level, then use --retry-failed"
            )
        if status not in (None, "completed"):
            raise SceneExtractionError(f"interaction ended with status={status}: {_get(interaction, 'error')}")
        text = interaction_text(interaction).strip()
        if not text:
            raise SceneExtractionError("Gemini returned no text")
        try:
            payload = json.loads(text)
        except ValueError as exc:
            raise SceneExtractionError(f"Gemini returned invalid JSON: {exc}") from exc
        scenes = parse_scenes(payload)
        usage = usage_of(interaction)
        logger.info(
            "Extracted %d scene(s) from %s in %.1fs (tokens: %d input, %d output, %d thinking).",
            len(scenes), gcs_uri, time.monotonic() - started,
            usage["input_tokens"], usage["output_tokens"], usage["thought_tokens"],
        )
        return scenes


@dataclass(frozen=True)
class Frame:
    number: int
    timestamp_sec: int
    object_path: str


FrameExtractor = Callable[[str, str, int, int], Sequence[pathlib.Path]]


def extract_video_frames_jpeg(
    local_video_path: str,
    out_dir: str,
    every_sec: int = 4,
    max_frames: int = 150,
    *,
    runner: Callable[..., Any] = subprocess.run,
    timeout_s: float = FFMPEG_TIMEOUT_S,
) -> list[pathlib.Path]:
    """Extracts ``<frame_number>.jpeg`` (``1.jpeg``, ``2.jpeg``, ...) in a single ffmpeg pass.

    Recordings and email attachments are untrusted input, so ffmpeg may only
    read local files and gets an explicit demuxer. It runs in its own session,
    so a terminal Ctrl-C (a graceful stop) does not kill it mid-file.
    """
    command = ["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-protocol_whitelist", "file"]
    demuxer = FFMPEG_DEMUXERS.get(file_extension(str(local_video_path)))
    if demuxer:
        command += ["-f", demuxer]
    command += [
        "-i", str(local_video_path),
        "-vf", f"fps=1/{every_sec}",
        "-frames:v", str(max_frames),
        "-q:v", "2",
        os.path.join(out_dir, "%d.jpeg"),
    ]
    try:
        completed = runner(
            command, capture_output=True, encoding="utf-8", errors="replace", check=False, timeout=timeout_s,
            start_new_session=True,
        )
    except FileNotFoundError as exc:
        raise ConfigurationError("ffmpeg was not found on PATH") from exc
    except subprocess.TimeoutExpired as exc:
        raise FrameExtractionError(f"ffmpeg timed out after {timeout_s:.0f}s") from exc
    if completed.returncode != 0:
        detail = (completed.stderr or "").strip()[-1000:]
        raise FrameExtractionError(f"ffmpeg exited with status {completed.returncode}: {detail}")
    return sorted(
        (path for path in pathlib.Path(out_dir).glob("*.jpeg") if path.stem.isdigit()),
        key=lambda path: int(path.stem),
    )


# =============================================================================
# 2. Outlook `.msg` / `.eml` parsing
# =============================================================================


@dataclass
class Attachment:
    filename: str
    data: bytes
    mime_type: str


@dataclass
class ParsedEmail:
    subject: str = ""
    sender: str = ""
    to: str = ""
    cc: str = ""
    date: str = ""
    message_id: str = ""
    body: str = ""
    container_format: str = ""
    attachments: list[Attachment] = field(default_factory=list)


class _HTMLTextExtractor(HTMLParser):
    """Plain text from HTML-only bodies: drops scripts and styles, collapses
    HTML whitespace, and keeps block boundaries as line breaks."""

    _SKIP_TAGS = frozenset({"script", "style"})
    _VOID_BREAK_TAGS = frozenset({"br", "hr"})  # no end tag; <br/> must not add two breaks
    _BLOCK_TAGS = frozenset({
        "p", "div", "li", "tr", "table", "ul", "ol", "blockquote", "pre", "h1", "h2", "h3", "h4", "h5", "h6",
    })

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._chunks: list[str] = []
        self._skip_depth = 0
        self._pre_depth = 0

    def handle_starttag(self, tag: str, attrs: Any) -> None:
        if tag in self._SKIP_TAGS:
            self._skip_depth += 1
        elif tag in self._BLOCK_TAGS or tag in self._VOID_BREAK_TAGS:
            self._chunks.append("\n")
        if tag == "pre":
            self._pre_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag in self._SKIP_TAGS:
            self._skip_depth = max(0, self._skip_depth - 1)
        elif tag in self._BLOCK_TAGS:
            self._chunks.append("\n")
        if tag == "pre":
            self._pre_depth = max(0, self._pre_depth - 1)

    def handle_data(self, data: str) -> None:
        if not self._skip_depth:
            self._chunks.append(data if self._pre_depth else _WHITESPACE_RE.sub(" ", data))

    def get_text(self) -> str:
        text = re.sub(r"[ \t\r\f\v]*\n[ \t\r\f\v]*", "\n", "".join(self._chunks))
        return re.sub(r"\n{3,}", "\n\n", text).strip()


def html_to_plain_text(raw_html: str) -> str:
    parser = _HTMLTextExtractor()
    parser.feed(raw_html)
    parser.close()
    return parser.get_text()


_UNSAFE_NAME_CHARS_RE = re.compile(r"[^\w.-]")


def _name_is_free(candidate: str, used_names: set[str]) -> bool:
    if candidate in used_names:
        return False
    # A video/audio/email attachment gets a derived `<name>.md`; don't overwrite another attachment.
    return not (file_extension(candidate) in SOURCE_EXTENSIONS and f"{candidate}.md" in used_names)


def sanitize_attachment_name(raw_name: str, used_names: set[str]) -> str:
    """Safe, unique object name for an attachment inside ``<source>-data/``.

    Keeps Unicode letters and digits (so non-Latin names keep their extension),
    drops POSIX and Windows directory components, and never reuses a name or
    collides with the ``.md`` derived from another attachment.
    """
    base = unicodedata.normalize("NFC", raw_name or "").replace("\\", "/").rsplit("/", 1)[-1].strip()
    stem, dot, ext = base.rpartition(".")
    if not dot or not stem.strip("._ "):  # no extension, or a dotfile such as ".profile"
        stem, ext = base, ""
    stem = _UNSAFE_NAME_CHARS_RE.sub("_", stem).lstrip("._")
    ext = _UNSAFE_NAME_CHARS_RE.sub("_", ext).rstrip("._")[:16]
    if not ext:
        stem = stem.rstrip("._")
    stem = stem[:MAX_ATTACHMENT_STEM_CHARS] or "attachment"
    suffix = f".{ext}" if ext else ""
    candidate, counter = f"{stem}{suffix}", 2
    while not _name_is_free(candidate, used_names):
        candidate = f"{stem}_{counter}{suffix}"
        counter += 1
    used_names.add(candidate)
    if file_extension(candidate) in SOURCE_EXTENSIONS:
        used_names.add(f"{candidate}.md")
    return candidate


def _decode_text_part(part: Any) -> str:
    try:
        content = part.get_content()
    except (LookupError, UnicodeError):  # unknown or mislabeled charset
        payload = part.get_payload(decode=True) or b""
        return payload.decode("utf-8", errors="replace")
    return content if isinstance(content, str) else str(content)


def parse_eml_bytes(raw_bytes: bytes) -> ParsedEmail:
    """Parses RFC 822 ``.eml`` bytes, including nested ``message/rfc822`` attachments."""
    msg = email.message_from_bytes(raw_bytes, policy=email.policy.default)
    body_text = ""
    body_part = msg.get_body(preferencelist=("plain", "html"))
    if body_part is not None:
        content = _decode_text_part(body_part)
        body_text = html_to_plain_text(content) if body_part.get_content_type() == "text/html" else content

    attachments: list[Attachment] = []
    for part in msg.iter_attachments():
        content_type = part.get_content_type()
        if content_type == "message/rfc822":
            payload = part.get_payload()
            nested = payload[0] if isinstance(payload, list) and payload else None
            if nested is None:
                continue
            name = part.get_filename() or f"{nested.get('subject') or 'nested_email'}.eml"
            if not name.lower().endswith(".eml"):
                name += ".eml"
            try:
                data = nested.as_bytes()
            except Exception as exc:  # noqa: BLE001 - keep the parent email indexable
                logger.warning("Skipping nested email %r that cannot be serialized: %s", name, exc)
                continue
            attachments.append(Attachment(name, data, "message/rfc822"))
        else:
            data = part.get_payload(decode=True) or b""
            if data:
                name = part.get_filename() or f"attachment{mimetypes.guess_extension(content_type) or '.bin'}"
                attachments.append(Attachment(name, data, content_type))

    return ParsedEmail(
        subject=str(msg.get("subject", "") or ""),
        sender=str(msg.get("from", "") or ""),
        to=str(msg.get("to", "") or ""),
        cc=str(msg.get("cc", "") or ""),
        date=str(msg.get("date", "") or ""),
        message_id=str(msg.get("message-id", "") or ""),
        body=body_text,
        container_format="RFC822 (.eml)",
        attachments=attachments,
    )


def parse_msg_bytes(raw_bytes: bytes) -> ParsedEmail:
    """Parses Outlook OLE2 ``.msg`` bytes with ``extract_msg``, including embedded ``.msg`` items."""
    try:
        import extract_msg  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ConfigurationError(
            "extract-msg is required for .msg files. Run: pip install -r requirements.txt"
        ) from exc

    with extract_msg.openMsg(raw_bytes) as msg:
        attachments: list[Attachment] = []
        for att in getattr(msg, "attachments", None) or []:
            name = (
                getattr(att, "longFilename", None) or getattr(att, "shortFilename", None)
                or getattr(att, "name", None) or "attachment.bin"
            )
            data = getattr(att, "data", None)
            if not isinstance(data, (bytes, bytearray)) and hasattr(data, "exportBytes"):  # embedded Outlook item
                if not name.lower().endswith(".msg"):
                    name += ".msg"
                exported = data.exportBytes()
                if exported:
                    attachments.append(Attachment(name, bytes(exported), "application/vnd.ms-outlook"))
            elif isinstance(data, (bytes, bytearray)) and data:
                mime_type = (
                    getattr(att, "mimetype", None) or mimetypes.guess_type(name)[0] or "application/octet-stream"
                )
                attachments.append(Attachment(name, bytes(data), mime_type))

        html_body = getattr(msg, "htmlBody", None) or b""
        if isinstance(html_body, (bytes, bytearray)):
            html_text = html_body.decode("utf-8", errors="ignore")
        else:
            html_text = str(html_body)
        body_text = getattr(msg, "body", None) or (html_to_plain_text(html_text) if html_text else "")
        return ParsedEmail(
            subject=getattr(msg, "subject", None) or "",
            sender=getattr(msg, "sender", None) or "",
            to=getattr(msg, "to", None) or "",
            cc=getattr(msg, "cc", None) or "",
            date=str(getattr(msg, "date", None) or ""),
            message_id=str(getattr(msg, "messageId", None) or ""),
            body=body_text,
            container_format="OLE2 Compound File Binary Format (MAPI .msg)",
            attachments=attachments,
        )


def parse_email_bytes(raw_bytes: bytes, ext: str) -> ParsedEmail:
    return parse_msg_bytes(raw_bytes) if ext == ".msg" else parse_eml_bytes(raw_bytes)


# =============================================================================
# 3. Deterministic Markdown rendering
# =============================================================================


def _lineage_lines(links: LinkBuilder, object_path: str, source_label: str) -> list[str]:
    """The "Source & Lineage Links" list shared by media and email Markdown."""
    md_path = f"{object_path}.md"
    data_folder = f"{object_path}-data"
    return [
        f"- **{source_label}**: [{md_inline(object_path)}]({links.browser_url(object_path)}) "
        f"| [GCP Console]({links.console_url(object_path)}) | {md_code(links.gcs_uri(object_path))}",
        f"- **Processed Markdown (`.md`)**: [{md_inline(md_path)}]({links.console_url(md_path)}) "
        f"| {md_code(links.gcs_uri(md_path))}",
        f"- **Extracted Subresources Folder (`-data`)**: [{md_inline(data_folder)}/]"
        f"({links.console_folder_url(data_folder)}) | {md_code(links.gcs_uri(data_folder) + '/')}",
    ]


def render_media_markdown(
    links: LinkBuilder, object_path: str, scenes: Sequence[Scene], frames: Sequence[Frame]
) -> str:
    """Renders ``<full_path_of_original>.md`` with links back to the original source."""
    src_url = links.browser_url(object_path)
    src_uri = links.gcs_uri(object_path)
    basename = md_inline(pathlib.PurePosixPath(object_path).name)
    path_text = md_inline(object_path)

    lines = [
        f"# Multimodal Media Analysis: [{basename}]({src_url})",
        "",
        "## Source & Lineage Links",
        *_lineage_lines(links, object_path, "Original Source File"),
        "",
    ]
    if frames:
        lines += [
            "## Extracted Frame Screenshots (`<full_path_of_original>-data/<frame_number>.jpeg`)",
            "",
            "| Frame # | Timestamp | Original Video Source Link | Extracted Frame Screenshot Link | GCS URI |",
            "| :-- | :-- | :-- | :-- | :-- |",
        ]
        for frame in frames:
            ts = frame.timestamp_sec
            lines.append(
                f"| Frame {frame.number} (`{frame.number}.jpeg`) | `{ts}s` "
                f"| [{basename} (t={ts}s)]({src_url}#t={ts}) "
                f"| [{md_inline(frame.object_path)}]({links.browser_url(frame.object_path)}) "
                f"([Console]({links.console_url(frame.object_path)})) "
                f"| {md_code(links.gcs_uri(frame.object_path), table_cell=True)} |"
            )
        lines.append("")

    lines += [f"## Timestamped Scene & Audio Breakdown (Source: [{path_text}]({src_url}))", ""]
    for index, scene in enumerate(scenes, start=1):
        # Every `##` / `###` heading carries the source link, so
        # `includeAncestorHeadings: true` attaches it to every chunk.
        lines.append(
            f"### Scene {index} [{scene.start_sec:02d}s - {scene.end_sec:02d}s]: {md_inline(scene.title)} "
            f"([Original Source @ {scene.start_sec}s]({src_url}#t={scene.start_sec}))"
        )
        if frames:
            nearest = min(frames, key=lambda frame: abs(frame.timestamp_sec - scene.start_sec))
            lines.append(
                f"- **Frame Screenshot**: [{md_inline(nearest.object_path)} (t={nearest.timestamp_sec}s)]"
                f"({links.browser_url(nearest.object_path)}) ({md_code(links.gcs_uri(nearest.object_path))})"
            )
        lines.append(
            f"- **Original Source Deep Link**: [{path_text}#t={scene.start_sec}]({src_url}#t={scene.start_sec}) "
            f"({md_code(src_uri)})"
        )
        if scene.on_screen_text:
            lines.append(f"- **On-Screen Text**: {md_inline(scene.on_screen_text)}")
        if scene.spoken_audio:
            lines.append(f"- **Spoken Audio Transcript**: {md_inline(scene.spoken_audio)}")
        if scene.key_facts:
            lines.append("- **Key Facts & Metrics**:")
            lines.extend(f"  - {md_inline(fact)}" for fact in scene.key_facts)
        lines.append("")
    return "\n".join(lines)


def render_attachment_section(
    links: LinkBuilder,
    parent_path: str,
    attachment_path: str,
    safe_name: str,
    attachment: Attachment,
    derived_paths: Sequence[str],
    error: str = "",
) -> str:
    parent_url = links.browser_url(parent_path)
    att_url = links.browser_url(attachment_path)
    artifacts = ", ".join(md_code(links.gcs_uri(path)) for path in derived_paths) or "none"
    lines = [
        f"### Attachment: [{md_inline(safe_name)}]({att_url}) (from [{md_inline(parent_path)}]({parent_url}))",
        f"- **Parent Email Source**: [{md_inline(parent_path)}]({parent_url}) ({md_code(links.gcs_uri(parent_path))})",
        f"- **Extracted Subresource Link**: [{md_inline(attachment_path)}]({att_url}) "
        f"| [GCP Console]({links.console_url(attachment_path)}) | {md_code(links.gcs_uri(attachment_path))}",
        f"- **MIME Type & Size**: {md_code(attachment.mime_type)} ({len(attachment.data)} bytes)",
        f"- **Indexed Artifacts**: {artifacts}",
    ]
    if error:
        lines.append(f"- **Processing Error**: {md_inline(error)}")
    return "\n".join(lines)


def render_email_markdown(
    links: LinkBuilder, object_path: str, ext: str, parsed: ParsedEmail, attachment_sections: Sequence[str]
) -> str:
    """Renders ``<full_path_of_original>.md`` for an email and its attachments."""
    src_url = links.browser_url(object_path)
    data_folder = f"{object_path}-data"
    title = parsed.subject or pathlib.PurePosixPath(object_path).name
    path_text = md_inline(object_path)
    lines = [
        f"# Email Message (`{ext}`): [{md_inline(title)}]({src_url})",
        "",
        "## Source & Lineage Links",
        *_lineage_lines(links, object_path, f"Original Source Email (`{ext}`)"),
        f"- **Container Format**: {md_code(parsed.container_format)}",
        f"- **Subject**: {md_inline(parsed.subject)}",
        f"- **From**: {md_inline(parsed.sender)}",
        f"- **To**: {md_inline(parsed.to)}",
        f"- **Cc**: {md_inline(parsed.cc)}",
        f"- **Date**: {md_inline(parsed.date)}",
        f"- **Message-ID**: {md_code(parsed.message_id)}",
        "",
        f"## Email Body (Source: [{path_text}]({src_url}))",
        "",
        md_fence(parsed.body.strip()),
        "",
    ]
    if attachment_sections:
        lines += [f"## Extracted Subresources ({md_code(data_folder + '/')})", "", "\n\n".join(attachment_sections), ""]
    return "\n".join(lines)


# =============================================================================
# 4. Cloud Storage and Data Store adapters
# =============================================================================


@dataclass(frozen=True)
class ObjectInfo:
    name: str
    generation: int


class ObjectStore(Protocol):
    bucket_name: str

    def list(self, prefix: str) -> Iterable[ObjectInfo]: ...
    def read_bytes(self, name: str) -> bytes: ...
    def download_to_file(self, name: str, path: str) -> None: ...
    def write(self, name: str, data: bytes | str, content_type: str) -> None: ...
    def delete(self, name: str) -> bool: ...
    def read_state(self, name: str) -> Optional[tuple[bytes, int]]: ...
    def write_state(self, name: str, data: bytes, if_generation_match: int) -> int: ...


class GcsObjectStore:
    """``ObjectStore`` backed by a ``google.cloud.storage`` bucket."""

    def __init__(self, client: Any, bucket: Any, *, retry: Any = None) -> None:
        self._client = client
        self._bucket = bucket
        self.bucket_name = bucket.name
        # Derived objects are rewritten with the same name and content, so
        # retrying their uploads and deletes is safe.
        self._retry_kwargs = {"retry": retry} if retry is not None else {}

    def list(self, prefix: str) -> Iterable[ObjectInfo]:
        for blob in self._client.list_blobs(self._bucket, prefix=prefix):
            yield ObjectInfo(blob.name, int(blob.generation or 0))

    def read_bytes(self, name: str) -> bytes:
        return self._bucket.blob(name).download_as_bytes()

    def download_to_file(self, name: str, path: str) -> None:
        self._bucket.blob(name).download_to_filename(path)

    def write(self, name: str, data: bytes | str, content_type: str) -> None:
        payload = data.encode("utf-8") if isinstance(data, str) else data
        self._bucket.blob(name).upload_from_string(payload, content_type=content_type, **self._retry_kwargs)

    def delete(self, name: str) -> bool:
        try:
            self._bucket.blob(name).delete(**self._retry_kwargs)
        except Exception as exc:
            if http_status_of(exc) == 404:
                return False
            raise
        return True

    def read_state(self, name: str) -> Optional[tuple[bytes, int]]:
        blob = self._bucket.get_blob(name)
        if blob is None:
            return None
        generation = int(blob.generation)
        try:
            data = blob.download_as_bytes(if_generation_match=generation)
        except Exception as exc:
            if http_status_of(exc) in (404, 412):
                raise StateConflictError(f"{name} changed while it was being read") from exc
            raise
        return data, generation

    def write_state(self, name: str, data: bytes, if_generation_match: int) -> int:
        blob = self._bucket.blob(name)
        try:
            # The library retries this upload because a generation precondition is set.
            blob.upload_from_string(data, content_type="application/json", if_generation_match=if_generation_match)
        except Exception as exc:
            if http_status_of(exc) == 412:
                raise StateConflictError(f"{name} was updated by another writer") from exc
            raise
        if blob.generation is None:
            blob.reload()
        return int(blob.generation)


@dataclass(frozen=True)
class ImportOutcome:
    operation_name: str
    error_samples: list[str]
    failure_count: int = 0


class DocumentIndex(Protocol):
    def import_uris(self, uris: Sequence[str], *, abort: Optional[threading.Event] = None) -> ImportOutcome: ...
    def delete_uris(self, uris: Iterable[str]) -> list[str]: ...


def _import_discoveryengine() -> Any:
    try:
        from google.cloud import discoveryengine_v1
    except ImportError as exc:
        raise ConfigurationError(
            "google-cloud-discoveryengine is required. Run: pip install -r requirements.txt"
        ) from exc
    return discoveryengine_v1


def make_document_service_client(location: str = DEFAULT_LOCATION, *, de_module: Any = None) -> Any:
    """Returns a regional or global Discovery Engine ``DocumentServiceClient``."""
    de = de_module or _import_discoveryengine()
    if location and location != "global":
        return de.DocumentServiceClient(client_options={"api_endpoint": f"{location}-discoveryengine.googleapis.com"})
    return de.DocumentServiceClient()


class DiscoveryEngineIndex:
    """``DocumentIndex`` for a Gemini Enterprise (Discovery Engine) unstructured Data Store."""

    def __init__(
        self,
        project_id: str,
        location: str,
        data_store_id: str,
        *,
        client: Any = None,
        de_module: Any = None,
        timeout_s: float = IMPORT_TIMEOUT_S,
        poll_interval_s: float = IMPORT_POLL_INTERVAL_S,
    ) -> None:
        self._de = de_module or _import_discoveryengine()
        self._client = client if client is not None else make_document_service_client(location, de_module=self._de)
        self._timeout_s = timeout_s
        self._poll_interval_s = poll_interval_s
        self.parent = (
            f"projects/{project_id}/locations/{location}/collections/default_collection/"
            f"dataStores/{data_store_id}/branches/default_branch"
        )

    def import_uris(self, uris: Sequence[str], *, abort: Optional[threading.Event] = None) -> ImportOutcome:
        """Runs an INCREMENTAL import and waits for it. A shutdown stops the wait
        (the import keeps running, and the URIs are sent again on the next run)."""
        de = self._de
        operation = self._client.import_documents(
            request=de.ImportDocumentsRequest(
                parent=self.parent,
                gcs_source=de.GcsSource(input_uris=list(uris), data_schema="content"),
                reconciliation_mode=de.ImportDocumentsRequest.ReconciliationMode.INCREMENTAL,
            )
        )
        abort = abort if abort is not None else threading.Event()
        deadline = time.monotonic() + self._timeout_s
        while not operation.done():
            if abort.wait(self._poll_interval_s):
                raise ShutdownRequested(f"stopped waiting for {operation.operation.name}")
            if time.monotonic() >= deadline:
                raise TimeoutError(f"{operation.operation.name} did not finish within {self._timeout_s:.0f}s")
        response = operation.result()
        errors = [str(getattr(err, "message", err)) for err in (getattr(response, "error_samples", None) or [])]
        failure_count = int(getattr(getattr(operation, "metadata", None), "failure_count", 0) or 0)
        return ImportOutcome(operation.operation.name, errors, max(failure_count, len(errors)))

    def delete_uris(self, uris: Iterable[str]) -> list[str]:
        """Deletes every document whose ``content.uri`` is in ``uris``; returns the URIs deleted."""
        stale = set(uris)
        deleted: list[str] = []
        if not stale:
            return deleted
        request = self._de.ListDocumentsRequest(parent=self.parent, page_size=1000)
        for doc in self._client.list_documents(request=request):
            uri = getattr(getattr(doc, "content", None), "uri", "")
            if uri not in stale:
                continue
            try:
                self._client.delete_document(name=doc.name)
            except Exception as exc:
                if http_status_of(exc) != 404:
                    raise
            deleted.append(uri)
        return deleted


# =============================================================================
# 5. Unified recursive dispatcher
# =============================================================================


@dataclass
class ProcessResult:
    indexable: list[str] = field(default_factory=list)  # objects to import into the Data Store
    written: set[str] = field(default_factory=set)  # derived objects to keep: written or reused this run
    warnings: list[str] = field(default_factory=list)
    degraded: list[str] = field(default_factory=list)  # attachments indexed without their derived content

    def absorb(self, child: "ProcessResult") -> None:
        self.written |= child.written
        self.warnings.extend(child.warnings)
        self.degraded.extend(child.degraded)


class SourceProcessor:
    """Single recursive dispatcher for media, email and native documents."""

    def __init__(
        self,
        store: ObjectStore,
        links: LinkBuilder,
        scene_extractor: SceneExtractor,
        *,
        frame_interval_s: int = 4,
        max_frames: int = 150,
        max_depth: int = MAX_RECURSION_DEPTH,
        frame_extractor: FrameExtractor = extract_video_frames_jpeg,
    ) -> None:
        self.store = store
        self.links = links
        self.scene_extractor = scene_extractor
        self.frame_interval_s = frame_interval_s
        self.max_frames = max_frames
        self.max_depth = max_depth
        self.frame_extractor = frame_extractor

    def process(
        self, object_path: str, *, depth: int = 0, data: Optional[bytes] = None, final_attempt: bool = False
    ) -> ProcessResult:
        """Processes one object. ``data`` avoids re-downloading an attachment just written.

        On a source's ``final_attempt``, attachments that keep failing are noted
        in the Markdown and skipped, so the rest of the email is still indexed.
        """
        ext = file_extension(object_path)
        if ext in MEDIA_MIME_TYPES:
            return self._process_media(object_path, MEDIA_MIME_TYPES[ext], data)
        if ext in EMAIL_EXTENSIONS:
            return self._process_email(object_path, depth, data, final_attempt)
        if ext in NATIVE_DOC_EXTENSIONS:
            return ProcessResult(indexable=[object_path])
        return ProcessResult()

    def _write(self, path: str, data: bytes | str, content_type: str, result: ProcessResult) -> None:
        self.store.write(path, data, content_type)
        result.written.add(path)

    def _process_media(self, object_path: str, mime_type: str, data: Optional[bytes]) -> ProcessResult:
        # The free steps (download, ffmpeg) run before the paid Gemini call, so
        # their failures can never throw away a billed result.
        result = ProcessResult()
        frames: list[Frame] = []
        with tempfile.TemporaryDirectory(prefix="rag_ingestor_") as tmp:
            jpegs: list[pathlib.Path] = []
            if mime_type.startswith("video/") and self.frame_interval_s > 0:
                jpegs = self._extract_frames(object_path, data, tmp, result)
            scenes = self._scenes(object_path, mime_type, data, result)
            for number, jpeg in enumerate(jpegs, start=1):
                frame_path = f"{object_path}-data/{jpeg.name}"
                self._write(frame_path, jpeg.read_bytes(), "image/jpeg", result)
                frames.append(Frame(number, (number - 1) * self.frame_interval_s, frame_path))
        md_path = f"{object_path}.md"
        markdown = render_media_markdown(self.links, object_path, scenes, frames)
        self._write(md_path, markdown, MARKDOWN_CONTENT_TYPE, result)
        result.indexable = [md_path, *(frame.object_path for frame in frames)]
        return result

    def _extract_frames(
        self, object_path: str, data: Optional[bytes], tmp: str, result: ProcessResult
    ) -> list[pathlib.Path]:
        local_video = os.path.join(tmp, f"source{file_extension(object_path)}")
        if data is not None:
            pathlib.Path(local_video).write_bytes(data)
        else:
            self.store.download_to_file(object_path, local_video)
        out_dir = os.path.join(tmp, "frames")
        os.mkdir(out_dir)
        try:
            return list(self.frame_extractor(local_video, out_dir, self.frame_interval_s, self.max_frames))
        except FrameExtractionError as exc:  # the scenes are still worth indexing
            message = f"{object_path}: keyframes skipped: {exc}"[:MAX_ERROR_CHARS]
            logger.warning("%s", message)
            result.warnings.append(message)
            return []
        finally:
            with contextlib.suppress(OSError):
                os.remove(local_video)  # only the keyframes need to outlive the Gemini call

    def _scenes(self, object_path: str, mime_type: str, data: Optional[bytes], result: ProcessResult) -> list[Scene]:
        """Scenes from Gemini, or from the cache for an email attachment processed before."""
        if data is None:
            return self.scene_extractor.extract(self.links.gcs_uri(object_path), mime_type)
        cache_path = f"{object_path}-data/{SCENE_CACHE_NAME}"
        key = self.scene_extractor.cache_key(hashlib.sha256(data).hexdigest())
        cached = self._read_scene_cache(cache_path, key)
        if cached is not None:
            logger.info("Reusing cached scenes for %s.", object_path)
            result.written.add(cache_path)
            return cached
        scenes = self.scene_extractor.extract(self.links.gcs_uri(object_path), mime_type)
        payload = {"key": key, "scenes": [asdict(scene) for scene in scenes]}
        self._write(cache_path, json.dumps(payload, indent=2), "application/json", result)
        return scenes

    def _read_scene_cache(self, cache_path: str, key: Mapping[str, str]) -> Optional[list[Scene]]:
        try:
            payload = json.loads(self.store.read_bytes(cache_path))
            if isinstance(payload, Mapping) and payload.get("key") == key:
                return parse_scenes(payload)
        except Exception:  # noqa: BLE001 - a missing, stale or unreadable cache is a miss
            pass
        return None

    def _process_email(
        self, object_path: str, depth: int, data: Optional[bytes], final_attempt: bool = False
    ) -> ProcessResult:
        """Extracts ``.msg`` / ``.eml`` into ``<source>.md`` and ``<source>-data/<subresource>``.

        Attachments that are video, audio or email are processed recursively
        (bounded by ``max_depth``). Extracted images and documents are indexed
        natively by the Data Store.
        """
        ext = file_extension(object_path)
        parsed = parse_email_bytes(data if data is not None else self.store.read_bytes(object_path), ext)
        md_path = f"{object_path}.md"
        data_folder = f"{object_path}-data"
        result = ProcessResult(indexable=[md_path])
        used_names: set[str] = set()
        sections: list[str] = []
        for attachment in parsed.attachments:
            safe_name = sanitize_attachment_name(attachment.filename, used_names)
            attachment_path = f"{data_folder}/{safe_name}"
            self._write(attachment_path, attachment.data, attachment.mime_type or "application/octet-stream", result)
            derived, error = self._process_attachment(attachment_path, attachment.data, depth, final_attempt, result)
            result.indexable.extend(derived)
            sections.append(render_attachment_section(
                self.links, object_path, attachment_path, safe_name, attachment, derived, error
            ))
        markdown = render_email_markdown(self.links, object_path, ext, parsed, sections)
        self._write(md_path, markdown, MARKDOWN_CONTENT_TYPE, result)
        return result

    def _process_attachment(
        self, attachment_path: str, data: bytes, depth: int, final_attempt: bool, result: ProcessResult
    ) -> tuple[list[str], str]:
        if depth >= self.max_depth:
            return ([attachment_path] if file_extension(attachment_path) in NATIVE_DOC_EXTENSIONS else []), ""
        try:
            child = self.process(attachment_path, depth=depth + 1, data=data, final_attempt=final_attempt)
        except Exception as exc:  # noqa: BLE001 - classified below
            if isinstance(exc, ConfigurationError) or (is_transient_error(exc) and not final_attempt):
                raise  # retry the whole email later; attachments that succeeded come from the scene cache
            message = _error_text(exc)
            logger.warning(
                "Attachment %s could not be processed; indexing the email without it: %s", attachment_path, message
            )
            result.warnings.append(f"{attachment_path}: {message}")
            result.degraded.append(f"{attachment_path}: {message}")
            return [], message
        result.absorb(child)
        return child.indexable, ""


# =============================================================================
# 6. Prefix-aware bucket watcher
# =============================================================================


@dataclass
class WatcherState:
    """Contents of ``.watcher_state.json`` (version 2).

    Reads the original formats too: version 1 (``generations`` +
    ``derived_by_source``) and the flat ``{object_name: generation}`` map.
    Version 1 readers ignore the new keys.
    """

    generations: dict[str, int] = field(default_factory=dict)
    derived_by_source: dict[str, list[str]] = field(default_factory=dict)
    failures: dict[str, dict[str, Any]] = field(default_factory=dict)
    pending_import: set[str] = field(default_factory=set)
    pending_purge: set[str] = field(default_factory=set)
    # Watcher-wide pause for sources that need Gemini, after transient errors.
    gemini_failures: int = 0
    gemini_retry_after: str = ""

    @classmethod
    def from_dict(cls, raw: Any) -> "WatcherState":
        if not isinstance(raw, Mapping):
            raise StateError("the state file must contain a JSON object")
        if "generations" not in raw:  # flat legacy format
            return cls(generations=_int_values(raw))
        return cls(
            generations=_int_values(raw.get("generations") or {}),
            derived_by_source={
                str(key): [str(path) for path in value]
                for key, value in (raw.get("derived_by_source") or {}).items()
                if isinstance(value, list)
            },
            failures={
                str(key): dict(value)
                for key, value in (raw.get("failures") or {}).items()
                if isinstance(value, Mapping)
            },
            pending_import={str(path) for path in raw.get("pending_import") or [] if isinstance(path, str)},
            pending_purge={str(path) for path in raw.get("pending_purge") or [] if isinstance(path, str)},
            gemini_failures=_int_values({"n": raw.get("gemini_failures")}).get("n", 0),
            gemini_retry_after=str(raw.get("gemini_retry_after") or ""),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": STATE_VERSION,
            "generations": dict(sorted(self.generations.items())),
            "derived_by_source": dict(sorted(self.derived_by_source.items())),
            "failures": dict(sorted(self.failures.items())),
            "pending_import": sorted(self.pending_import),
            "pending_purge": sorted(self.pending_purge),
            "gemini_failures": self.gemini_failures,
            "gemini_retry_after": self.gemini_retry_after,
        }

    def record_processed(self, source: str, generation: int, indexable: Sequence[str], stale: Iterable[str]) -> None:
        self.generations[source] = generation
        self.derived_by_source[source] = list(indexable)
        self.failures.pop(source, None)
        self._queue(imports=indexable, purges=set(stale) - set(indexable))

    def record_deleted(self, source: str, stale: Iterable[str]) -> None:
        self.generations.pop(source, None)
        self.derived_by_source.pop(source, None)
        self.failures.pop(source, None)
        self._queue(imports=(), purges=stale)

    def _queue(self, *, imports: Iterable[str], purges: Iterable[str]) -> None:
        # Keep the two queues disjoint: the latest decision for a path wins.
        imports, purges = set(imports), set(purges)
        self.pending_import = (self.pending_import - purges) | imports
        self.pending_purge = (self.pending_purge - imports) | purges


def _int_values(mapping: Any) -> dict[str, int]:
    if not isinstance(mapping, Mapping):
        return {}
    return {str(k): v for k, v in mapping.items() if isinstance(v, int) and not isinstance(v, bool)}


_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


def _backoff_s(failures: int) -> float:
    """Retry delay after ``failures`` consecutive failures: 1 minute, doubling, at most 1 hour."""
    return min(RETRY_BACKOFF_MAX_S, RETRY_BACKOFF_BASE_S * 2 ** min(max(failures, 1) - 1, 20))


def _needs_gemini(object_path: str) -> bool:
    ext = file_extension(object_path)
    return ext in MEDIA_MIME_TYPES or ext in EMAIL_EXTENSIONS


def _iso(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).isoformat(timespec="seconds")


def _parse_time(value: Any) -> datetime:
    """Parses an ISO timestamp from the state file; missing or invalid values mean "long ago"."""
    try:
        moment = datetime.fromisoformat(str(value))
    except ValueError:
        return _EPOCH
    return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)


@dataclass
class ScanResult:
    processed_sources: list[str] = field(default_factory=list)
    failed_sources: list[dict[str, Any]] = field(default_factory=list)
    skipped_sources: list[str] = field(default_factory=list)  # out of attempts until the object changes
    deferred_sources: list[str] = field(default_factory=list)  # waiting for their retry time or a pause
    partial_sources: list[str] = field(default_factory=list)  # emails indexed without a failing attachment
    deleted_sources: list[str] = field(default_factory=list)
    purged_uris: list[str] = field(default_factory=list)
    imported_uris: list[str] = field(default_factory=list)
    import_operations: list[str] = field(default_factory=list)
    import_failure_count: int = 0
    error_samples: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    sync_errors: list[str] = field(default_factory=list)
    gemini_calls: int = 0
    gemini_usage: dict[str, int] = field(default_factory=empty_usage)
    state_conflict: bool = False
    interrupted: bool = False

    @property
    def ok(self) -> bool:
        """True only if everything in the prefix is processed and indexed."""
        return not (
            self.failed_sources or self.skipped_sources or self.deferred_sources or self.partial_sources
            or self.sync_errors or self.import_failure_count or self.state_conflict or self.interrupted
        )

    @property
    def has_activity(self) -> bool:
        return bool(
            self.processed_sources or self.failed_sources or self.deleted_sources or self.purged_uris
            or self.imported_uris or self.sync_errors or self.state_conflict
        )

    def record_success(self, source: str, processed: ProcessResult) -> None:
        if processed.indexable:
            self.processed_sources.append(source)
        self.warnings.extend(processed.warnings)

    def to_dict(self) -> dict[str, Any]:
        return {
            "changed_sources_count": len(self.processed_sources),
            "processed_sources": self.processed_sources,
            "failed_sources": self.failed_sources,
            "skipped_sources": self.skipped_sources,
            "deferred_sources": self.deferred_sources,
            "partial_sources": self.partial_sources,
            "deleted_sources": self.deleted_sources,
            "purged_uris": self.purged_uris,
            "imported_uris": self.imported_uris,
            "datastore_import_operation": self.import_operations[-1] if self.import_operations else "",
            "datastore_import_operations": self.import_operations,
            "import_failure_count": self.import_failure_count,
            "error_samples": self.error_samples,
            "warnings": self.warnings,
            "sync_errors": self.sync_errors,
            "gemini_calls": self.gemini_calls,
            "gemini_usage": self.gemini_usage,
            "state_conflict": self.state_conflict,
            "interrupted": self.interrupted,
        }


class BucketWatcher:
    """Scans a bucket prefix, processes changed sources and syncs the Data Store."""

    def __init__(
        self,
        store: ObjectStore,
        processor: SourceProcessor,
        index: DocumentIndex,
        *,
        prefix: str = "",
        max_attempts: int = 3,
        abort: Optional[threading.Event] = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        wall_clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ) -> None:
        self.store = store
        self.processor = processor
        self.index = index
        self.root_prefix = f"{prefix.strip('/')}/" if prefix.strip("/") else ""
        self.state_path = f"{self.root_prefix}{STATE_FILE_NAME}"
        self.max_attempts = max_attempts
        self._abort = abort if abort is not None else threading.Event()
        self._clock = clock
        self._sleep = sleep
        self._wall_clock = wall_clock  # persisted retry times
        self._state_generation = 0
        self._last_save_time = -math.inf
        self._dirty = False
        self._unsaved_work = False
        # Sources still to be reprocessed by --force or --retry-failed; kept across scans,
        # so a transient pause cannot cut the pass short.
        self._forced: set[str] = set()
        # --force / --retry-failed requests survive a scan that fails before it can apply them.
        self._force_requested = False
        self._retry_requested = False
        self._state_writable = False

    def scan_once(self, *, force: bool = False, retry_failed: bool = False) -> ScanResult:
        """One pass: process changed sources, reconcile deletions, sync the Data Store.

        Per-source errors are recorded in the result (never raised). State is
        checkpointed while working and before the Data Store calls, so neither
        a crash nor an import failure repeats completed Gemini work.

        ``force`` reprocesses every current source once, even unchanged ones; the
        pass continues on later scans if a transient error pauses it.
        ``retry_failed`` clears every failure record and the Gemini pause, and
        reprocesses emails that were indexed without a failing attachment.
        """
        result = ScanResult()
        state: Optional[WatcherState] = None
        extractor = self.processor.scene_extractor
        calls_before, usage_before = extractor.calls, dict(extractor.usage)
        self._dirty = self._unsaved_work = False
        self._force_requested = self._force_requested or force
        self._retry_requested = self._retry_requested or retry_failed
        try:
            state = self._load_state()
            if not self._state_writable:
                # Write the state once before any paid work, so a missing permission,
                # retention policy or hold stops the watcher here instead of after Gemini calls.
                self._dirty = True
                self._save_state(state)
                self._state_writable = True
            sources = self._list_sources()
            if self._force_requested:
                self._forced = set(sources)
                self._force_requested = False
            if self._retry_requested:
                # Redo partial emails and unchanged sources (e.g. from a forced pass); changed ones are due anyway.
                self._forced |= {
                    name for name, failure in state.failures.items()
                    if failure.get("partial") or failure.get("generation") == state.generations.get(name)
                }
                if state.failures or state.gemini_failures:
                    state.failures.clear()
                    state.gemini_failures, state.gemini_retry_after = 0, ""
                    self._dirty = True
                self._retry_requested = False
            self._forced &= set(sources)  # deleted sources are no longer due
            self._process_changed(state, sources, result)
            if not self._abort.is_set():
                self._reconcile_deleted(state, sources, result)
            self._save_state(state)
            if not self._abort.is_set():
                self._sync_index(state, result)
                self._save_state(state)
        except StateConflictError as exc:
            result.state_conflict = True
            logger.warning(
                "%s. Run only one watcher per prefix; work since the last checkpoint is redone on the next scan.", exc
            )
        except Exception:
            if state is not None:  # keep completed (paid-for) work before propagating
                with contextlib.suppress(Exception):
                    self._save_state(state)
            raise
        result.gemini_calls = extractor.calls - calls_before
        result.gemini_usage = {name: value - usage_before.get(name, 0) for name, value in extractor.usage.items()}
        result.interrupted = self._abort.is_set()
        return result

    # -- state ---------------------------------------------------------------

    def _load_state(self) -> WatcherState:
        loaded = self.store.read_state(self.state_path)
        if loaded is None:
            self._state_generation = 0
            return WatcherState()
        data, self._state_generation = loaded
        try:
            raw = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise StateError(
                f"gs://{self.store.bucket_name}/{self.state_path} is not valid JSON ({exc}). Fix it, or delete it "
                "to rebuild the state (deleting it reprocesses every source)."
            ) from exc
        return WatcherState.from_dict(raw)

    def _save_state(self, state: WatcherState) -> None:
        if not self._dirty:
            return
        wait = STATE_WRITE_SPACING_S - (self._clock() - self._last_save_time)
        if wait > 0:
            self._sleep(wait)
        payload = json.dumps(state.to_dict(), indent=2).encode("utf-8")
        try:
            self._state_generation = self.store.write_state(self.state_path, payload, self._state_generation)
        except StateConflictError:
            raise
        except Exception as exc:
            # Without saved state every scan would redo (and pay for) the same work, so stop.
            raise StateError(
                f"could not save gs://{self.store.bucket_name}/{self.state_path} ({_error_text(exc)}); stopping so "
                "that completed work is not repeated. Check write and delete permissions, retention policies "
                "and object holds on the bucket."
            ) from exc
        self._last_save_time = self._clock()
        self._dirty = self._unsaved_work = False

    def _maybe_checkpoint(self, state: WatcherState) -> None:
        elapsed = self._clock() - self._last_save_time
        if elapsed >= CHECKPOINT_INTERVAL_S or (self._unsaved_work and elapsed >= CHECKPOINT_AFTER_WORK_S):
            self._save_state(state)

    # -- scanning ------------------------------------------------------------

    def _list_sources(self) -> dict[str, int]:
        sources: dict[str, int] = {}
        for obj in self.store.list(self.root_prefix):
            name = obj.name
            if name.endswith("/") or pathlib.PurePosixPath(name).name.startswith(".") or is_derived_object(name):
                continue
            sources[name] = obj.generation
        return sources

    def _process_changed(self, state: WatcherState, sources: Mapping[str, int], result: ScanResult) -> None:
        now = self._wall_clock()
        paused = _parse_time(state.gemini_retry_after) > now
        retrying = {
            name for name, failure in state.failures.items()
            if failure.get("generation") == sources.get(name) and not failure.get("partial")
        }
        extractor = self.processor.scene_extractor
        # New work goes before retries, so a file that keeps failing cannot hold up the others.
        for name, generation in sorted(sources.items(), key=lambda item: (item[0] in retrying, item[0])):
            if self._abort.is_set():
                return
            if name not in self._forced and state.generations.get(name) == generation:
                continue
            failure = state.failures.get(name) or {}
            if failure.get("generation") != generation or failure.get("partial"):
                failure = {}  # a new object version, or a partial email being redone, starts over
            attempts, failures = int(failure.get("attempts", 0)), int(failure.get("failures", 0))
            if attempts >= self.max_attempts or failures >= MAX_TRANSIENT_FAILURES:
                result.skipped_sources.append(name)
                self._forced.discard(name)
                continue
            if _parse_time(failure.get("retry_after")) > now or (paused and _needs_gemini(name)):
                result.deferred_sources.append(name)
                continue
            if file_extension(name) in LEGACY_SOURCE_EXTENSIONS:
                self._warn(result, f"{name}: skipped; Matroska (.mkv) is not a Gemini video type, convert it to .mp4")
            old_indexable = set(state.derived_by_source.get(name, ()))
            final_attempt = attempts + 1 >= self.max_attempts or failures + 1 >= MAX_TRANSIENT_FAILURES
            calls_before = extractor.calls
            try:
                processed = self.processor.process(name, final_attempt=final_attempt)
            except Exception as exc:  # noqa: BLE001 - one bad source must not stop the watcher
                if self._abort.is_set():
                    logger.warning("Stopped while processing %s; it is retried on the next run.", name)
                    return
                transient, will_retry = self._record_failure(state, name, generation, failure, exc, result)
                paused = paused or transient  # hold back Gemini work; native documents keep flowing
                if not will_retry:
                    self._forced.discard(name)
                continue
            if extractor.calls > calls_before and (state.gemini_failures or state.gemini_retry_after):
                state.gemini_failures, state.gemini_retry_after = 0, ""  # Gemini is answering again
            try:
                removed = self._sweep_derived(name, keep=processed.written, had_derived=bool(old_indexable - {name}))
            except Exception as exc:  # noqa: BLE001 - leftovers are swept the next time the source changes
                removed = []
                self._warn(result, f"{name}: stale derived objects were not removed: {_error_text(exc)}")
            indexable = list(dict.fromkeys(processed.indexable))
            state.record_processed(name, generation, indexable, stale=old_indexable | set(removed))
            result.record_success(name, processed)
            self._forced.discard(name)
            if processed.degraded:  # kept so that --retry-failed redoes the email
                state.failures[name] = {
                    "generation": generation, "partial": True,
                    "error": processed.degraded[0][:MAX_ERROR_CHARS], "last_attempt": _iso(now),
                }
                result.partial_sources.append(name)
            self._dirty = True
            self._unsaved_work = self._unsaved_work or bool(processed.written)
            logger.info(
                "Processed %s: %d indexable object(s), %d stale object(s) removed.",
                name, len(indexable), len(removed),
            )
            self._maybe_checkpoint(state)

    def _record_failure(
        self,
        state: WatcherState,
        name: str,
        generation: int,
        failure: Mapping[str, Any],
        exc: BaseException,
        result: ScanResult,
    ) -> tuple[bool, bool]:
        """Records a failed attempt and schedules a retry with backoff. Returns ``(transient, will_retry)``.

        Rate limits, outages and other transient errors are not the file's
        fault: they don't use up its attempts. Instead they pause every source
        that needs Gemini, watcher-wide and with backoff, while native documents
        keep flowing. A file that fails transiently for about a day
        (``MAX_TRANSIENT_FAILURES``) is skipped as well. Truncated output uses up
        all attempts at once, because the same budget would truncate (and bill) again.
        """
        message = _error_text(exc)
        transient = is_retryable_error(exc)
        attempts = int(failure.get("attempts", 0))
        if isinstance(exc, TruncatedOutputError):
            attempts = self.max_attempts
        elif not transient:
            attempts += 1
        failures = int(failure.get("failures", 0)) + 1
        now = self._wall_clock()
        retry_after = _iso(now + timedelta(seconds=_backoff_s(failures)))
        will_retry = attempts < self.max_attempts and failures < MAX_TRANSIENT_FAILURES
        state.failures[name] = {
            "generation": generation, "attempts": attempts, "failures": failures, "error": message,
            "last_attempt": _iso(now), "retry_after": retry_after,
        }
        if transient:
            state.gemini_failures += 1
            state.gemini_retry_after = _iso(now + timedelta(seconds=_backoff_s(state.gemini_failures)))
        result.failed_sources.append({
            "source": name, "error": message, "transient": transient, "attempts": attempts,
            "will_retry": will_retry, "retry_after": retry_after if will_retry else None,
        })
        self._dirty = self._unsaved_work = True
        if will_retry:
            detail = "transient" if transient else f"attempt {attempts}/{self.max_attempts}"
            logger.error(
                "Failed to process %s (%s; retry after %s): %s", name, detail, retry_after, message,
                exc_info=logger.isEnabledFor(logging.DEBUG),
            )
        else:
            logger.error(
                "Failed to process %s; skipped until the object changes or --retry-failed: %s", name, message,
                exc_info=logger.isEnabledFor(logging.DEBUG),
            )
        if transient:
            logger.warning(
                "Pausing recordings and emails until %s after a transient error; native documents continue.",
                state.gemini_retry_after,
            )
        self._maybe_checkpoint(state)
        return transient, will_retry

    @staticmethod
    def _warn(result: ScanResult, message: str) -> None:
        logger.warning("%s", message)
        result.warnings.append(message)

    def _sweep_derived(self, source: str, *, keep: set[str] | frozenset[str], had_derived: bool) -> list[str]:
        """Write-then-sweep: deletes ``<source>.md`` and ``<source>-data/*`` objects not written this run.

        Unlike deleting the folder before processing, a failed run never leaves
        the Data Store pointing at objects that are already gone.
        """
        ext = file_extension(source)
        if not (keep or had_derived or ext in SOURCE_EXTENSIONS or ext in LEGACY_SOURCE_EXTENSIONS):
            return []
        candidates = [f"{source}.md", *(obj.name for obj in self.store.list(f"{source}-data/"))]
        return [name for name in candidates if name not in keep and self.store.delete(name)]

    def _reconcile_deleted(self, state: WatcherState, sources: Mapping[str, int], result: ScanResult) -> None:
        for name in set(state.failures) - set(sources):
            del state.failures[name]
            self._dirty = True
        for source in sorted(set(state.generations) - set(sources)):
            if self._abort.is_set():
                return
            if not source.startswith(self.root_prefix):
                continue  # never touch entries outside this watcher's prefix
            derived = state.derived_by_source.get(source)
            try:
                removed = self._sweep_derived(source, keep=frozenset(), had_derived=bool(set(derived or ()) - {source}))
            except Exception as exc:  # noqa: BLE001 - the source stays in the state and is retried next scan
                result.sync_errors.append(f"cleanup of deleted {source}: {_error_text(exc)}")
                logger.error(
                    "Could not remove the derived objects of deleted source %s; retrying next scan: %s", source, exc
                )
                continue
            stale = set(derived if derived is not None else [source]) | set(removed)
            state.record_deleted(source, stale)
            result.deleted_sources.append(source)
            self._dirty = True
            logger.info("Source %s was deleted: removed %d derived object(s).", source, len(removed))

    def _gcs_uri(self, path: str) -> str:
        return f"gs://{self.store.bucket_name}/{path}"

    def _sync_index(self, state: WatcherState, result: ScanResult) -> None:
        purge = sorted(state.pending_purge)
        if purge:
            try:
                result.purged_uris.extend(self.index.delete_uris([self._gcs_uri(path) for path in purge]))
            except Exception as exc:  # noqa: BLE001 - kept pending and retried on the next scan
                result.sync_errors.append(f"purge: {_error_text(exc)}")
                logger.error("Purging %d stale document(s) failed; retrying next scan: %s", len(purge), exc)
            else:
                state.pending_purge.difference_update(purge)
                self._dirty = True

        pending = sorted(state.pending_import)
        for start in range(0, len(pending), IMPORT_BATCH_SIZE):
            if self._abort.is_set():
                return
            batch = pending[start:start + IMPORT_BATCH_SIZE]
            uris = [self._gcs_uri(path) for path in batch]
            try:
                outcome = self.index.import_uris(uris, abort=self._abort)
            except Exception as exc:  # noqa: BLE001 - kept pending and retried on the next scan
                if self._abort.is_set():
                    logger.warning("Stopped waiting for a Data Store import; it is sent again on the next run.")
                    return
                result.sync_errors.append(f"import: {_error_text(exc)}")
                logger.error("Importing %d document(s) failed; retrying next scan: %s", len(pending) - start, exc)
                return
            result.imported_uris.extend(uris)
            result.import_operations.append(outcome.operation_name)
            result.error_samples.extend(outcome.error_samples)
            result.import_failure_count += outcome.failure_count
            for message in outcome.error_samples:
                logger.warning("[ImportWarning] %s", message)
            state.pending_import.difference_update(batch)
            self._dirty = True
            self._save_state(state)


# =============================================================================
# 7. Configuration, factories and CLI
# =============================================================================


@dataclass(frozen=True)
class IngestorConfig:
    project_id: str
    bucket_name: str
    prefix: str = ""
    data_store_id: str = DEFAULT_DATA_STORE_ID
    location: str = DEFAULT_LOCATION  # Data Store location: global, us or eu
    gemini_location: str = DEFAULT_LOCATION  # Agent Platform location for Gemini
    model: str = DEFAULT_MODEL
    thinking_level: str = "medium"
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS
    request_timeout_s: float = DEFAULT_REQUEST_TIMEOUT_S
    media_resolution: str = "low"
    frame_interval_s: int = 4
    max_frames: int = 150
    max_attempts: int = 3
    poll_interval_s: int = 15
    browser_host: str = DEFAULT_BROWSER_HOST

    def __post_init__(self) -> None:
        problems = []
        if not self.project_id:
            problems.append("--project-id (or GOOGLE_CLOUD_PROJECT) is required")
        if not self.bucket_name:
            problems.append("--bucket gs://<BUCKET>/<OPTIONAL_PREFIX> (or RAG_BUCKET_NAME) is required")
        elif not _BUCKET_NAME_RE.fullmatch(self.bucket_name):
            problems.append(f"invalid bucket name {self.bucket_name!r}")
        if not self.data_store_id:
            problems.append("--data-store-id must not be empty")
        if self.thinking_level not in THINKING_LEVELS:
            problems.append(f"--thinking-level must be one of {THINKING_LEVELS}")
        if self.media_resolution not in MEDIA_RESOLUTIONS:
            problems.append(f"--media-resolution must be one of {MEDIA_RESOLUTIONS}")
        for flag, value, minimum in (
            ("--max-output-tokens", self.max_output_tokens, 1),
            ("--frame-interval", self.frame_interval_s, 0),
            ("--max-frames", self.max_frames, 1),
            ("--max-attempts", self.max_attempts, 1),
            ("--poll-interval", self.poll_interval_s, 1),
        ):
            if value < minimum:
                problems.append(f"{flag} must be >= {minimum}")
        if self.request_timeout_s <= 0:
            problems.append("--request-timeout must be > 0")
        if problems:
            raise ConfigurationError("; ".join(problems))


def build_arg_parser(environ: Mapping[str, str] = os.environ) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Watch a Cloud Storage bucket for native docs, video, audio and Outlook emails (.msg/.eml), "
            "extract <full_path_of_original>.md and <full_path_of_original>-data/<subresource> with "
            "Gemini 4 Argon, and import them into a Gemini Enterprise Data Store."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(__doc__ or "").partition("Usage:")[2],  # __doc__ is None under python -OO
    )
    add = parser.add_argument
    add("--project-id", default=environ.get("GOOGLE_CLOUD_PROJECT", ""), help="Env: GOOGLE_CLOUD_PROJECT.")
    add("--bucket", default=environ.get("RAG_BUCKET_NAME", ""),
        help="gs://<BUCKET_ID>/<OPTIONAL_PATH>. Env: RAG_BUCKET_NAME.")
    add("--data-store-id", default=environ.get("GE_DATA_STORE_ID", DEFAULT_DATA_STORE_ID),
        help="Env: GE_DATA_STORE_ID.")
    add("--location", default=environ.get("GE_LOCATION", DEFAULT_LOCATION),
        help="Data Store location (global, us, eu). Env: GE_LOCATION.")
    add("--gemini-location", default=environ.get("GOOGLE_CLOUD_LOCATION", DEFAULT_LOCATION),
        help="Agent Platform location for Gemini. Env: GOOGLE_CLOUD_LOCATION (default global).")
    add("--model", default=environ.get("GEMINI_MODEL", DEFAULT_MODEL), help="Env: GEMINI_MODEL.")
    add("--thinking-level", choices=THINKING_LEVELS, default="medium",
        help="Argon reasoning depth; 'low' cuts cost for bulk ingestion.")
    add("--max-output-tokens", type=int, default=DEFAULT_MAX_OUTPUT_TOKENS,
        help="Thinking + scene JSON budget per recording.")
    add("--request-timeout", type=float, default=DEFAULT_REQUEST_TIMEOUT_S,
        help="Seconds per Gemini call, across all continuation hops.")
    add("--media-resolution", choices=MEDIA_RESOLUTIONS, default="low",
        help="Video resolution sent to Gemini (higher reads small text better, costs more).")
    add("--frame-interval", type=int, default=4,
        help="Seconds between keyframes; 0 disables keyframes (and the ffmpeg requirement).")
    add("--max-frames", type=int, default=150, help="Maximum keyframes per video.")
    add("--max-attempts", type=int, default=3,
        help="Attempts per source version before it is skipped (transient errors don't count).")
    add("--poll-interval", type=int, default=15, help="Seconds between scans.")
    add("--once", action="store_true", help="Run a single scan/process pass and exit.")
    add("--force", action="store_true",
        help="Reprocess every source once, unchanged ones too (continues across scans if a transient error pauses it).")
    add("--retry-failed", action="store_true",
        help="On the first scan, clear all failure records and the Gemini pause, and redo partially indexed emails.")
    add("--log-level", default="INFO", choices=("DEBUG", "INFO", "WARNING", "ERROR"))
    return parser


def config_from_args(args: argparse.Namespace, environ: Mapping[str, str] = os.environ) -> IngestorConfig:
    bucket_name, prefix = parse_bucket_and_prefix(args.bucket)
    return IngestorConfig(
        project_id=args.project_id.strip(),
        bucket_name=bucket_name,
        prefix=prefix,
        data_store_id=args.data_store_id.strip(),
        location=args.location.strip(),
        gemini_location=args.gemini_location.strip(),
        model=args.model.strip(),
        thinking_level=args.thinking_level,
        max_output_tokens=args.max_output_tokens,
        request_timeout_s=args.request_timeout,
        media_resolution=args.media_resolution,
        frame_interval_s=args.frame_interval,
        max_frames=args.max_frames,
        max_attempts=args.max_attempts,
        poll_interval_s=args.poll_interval,
        browser_host=environ.get("GCS_BROWSER_HOST", DEFAULT_BROWSER_HOST),
    )


def check_runtime_dependencies(
    config: IngestorConfig,
    *,
    which: Callable[[str], Optional[str]] = shutil.which,
    find_spec: Callable[[str], Any] = importlib.util.find_spec,
) -> None:
    if config.frame_interval_s > 0 and which("ffmpeg") is None:
        raise ConfigurationError(
            "ffmpeg was not found on PATH. Install it (https://ffmpeg.org/download.html) "
            "or pass --frame-interval 0 to skip keyframes."
        )
    if find_spec("extract_msg") is None:
        logger.warning("extract-msg is not installed; .msg emails fail until it is (pip install -r requirements.txt).")


def create_genai_client(project_id: str, location: str) -> Any:
    """Gemini Enterprise Agent Platform client (formerly Vertex AI) using Application Default Credentials.

    Agent Platform reads ``gs://`` URIs directly. The Gemini Developer API would
    first need every object registered through the Files API.
    """
    try:
        from google import genai
    except ImportError as exc:
        raise ConfigurationError("google-genai>=3.5.0 is required. Run: pip install -r requirements.txt") from exc
    return genai.Client(enterprise=True, project=project_id, location=location)


def create_object_store(project_id: str, bucket_name: str) -> GcsObjectStore:
    try:
        from google.cloud import storage
        from google.cloud.storage.retry import DEFAULT_RETRY
    except ImportError as exc:
        raise ConfigurationError("google-cloud-storage is required. Run: pip install -r requirements.txt") from exc
    client = storage.Client(project=project_id)
    return GcsObjectStore(client, client.bucket(bucket_name), retry=DEFAULT_RETRY)


def build_watcher(config: IngestorConfig, *, abort: threading.Event) -> BucketWatcher:
    """Creates the clients (failing fast on missing dependencies or credentials) and wires the watcher."""
    check_runtime_dependencies(config)
    try:
        store = create_object_store(config.project_id, config.bucket_name)
        genai_client = create_genai_client(config.project_id, config.gemini_location)
        index = DiscoveryEngineIndex(config.project_id, config.location, config.data_store_id)
    except Exception as exc:
        if any(cls.__name__ == "DefaultCredentialsError" for cls in type(exc).__mro__):
            raise ConfigurationError(
                f"Google Cloud credentials were not found ({exc}). Run: gcloud auth application-default login"
            ) from exc
        raise
    links = LinkBuilder(config.bucket_name, config.project_id, config.browser_host)
    extractor = SceneExtractor(
        genai_client,
        model=config.model,
        thinking_level=config.thinking_level,
        max_output_tokens=config.max_output_tokens,
        request_timeout_s=config.request_timeout_s,
        media_resolution=config.media_resolution,
        abort=abort,
    )
    processor = SourceProcessor(
        store, links, extractor, frame_interval_s=config.frame_interval_s, max_frames=config.max_frames
    )
    logger.info(
        "Watching gs://%s/%s -> Data Store %s (%s); Gemini %s (thinking_level=%s, location=%s).",
        config.bucket_name, config.prefix, config.data_store_id, config.location,
        config.model, config.thinking_level, config.gemini_location,
    )
    return BucketWatcher(store, processor, index, prefix=config.prefix, max_attempts=config.max_attempts, abort=abort)


def run_watch_loop(
    watcher: BucketWatcher,
    poll_interval_s: float,
    stop: threading.Event,
    *,
    force: bool = False,
    retry_failed: bool = False,
) -> None:
    """Scans until ``stop`` is set. A failed scan is logged and retried on the next poll;
    configuration and state-file errors need an operator, so they stop the watcher.
    ``force`` and ``retry_failed`` are requested once; the watcher keeps them until applied."""
    first = True
    while not stop.is_set():
        try:
            result = watcher.scan_once(force=force and first, retry_failed=retry_failed and first)
        except (ConfigurationError, StateError):
            raise
        except Exception as exc:  # noqa: BLE001 - keep watching
            logger.error(
                "Scan failed; retrying in %ss: %s", poll_interval_s, exc, exc_info=logger.isEnabledFor(logging.DEBUG)
            )
        else:
            if result.has_activity:
                print(json.dumps(result.to_dict(), indent=2), flush=True)
        first = False
        stop.wait(poll_interval_s)


def _install_signal_handlers(stop: threading.Event, received: list[int]) -> dict[int, Any]:
    """First SIGINT/SIGTERM: finish the current source, then stop. Second: abort now."""
    if threading.current_thread() is not threading.main_thread():
        return {}

    def handler(signum: int, _frame: Any) -> None:
        if received:
            raise KeyboardInterrupt
        received.append(signum)
        logger.warning(
            "Received %s: stopping after the current source (send again to abort now).", signal.Signals(signum).name
        )
        # Event.set() takes a non-reentrant lock that the interrupted main thread
        # may be holding (inside Event.wait), so set it from another thread.
        threading.Thread(target=stop.set, name="rag-ingestor-stop", daemon=True).start()

    return {sig: signal.signal(sig, handler) for sig in (signal.SIGINT, signal.SIGTERM)}


def _restore_signal_handlers(previous: Mapping[int, Any]) -> None:
    for sig, handler in previous.items():
        if handler is not None:
            signal.signal(sig, handler)


def _exit_code_after_signal(received: Sequence[int], *, once: bool) -> int:
    """130 after Ctrl-C. SIGTERM is the watcher's normal stop (0), but leaves a --once pass unfinished (143)."""
    if signal.SIGINT in received:
        return 130
    return 143 if once else 0


def run_self_tests(verbosity: int = 2) -> int:
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=verbosity).run(suite)
    return 0 if result.wasSuccessful() else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    arg_list = list(sys.argv[1:] if argv is None else argv)
    if arg_list[:1] == ["test"]:  # not a subcommand: the original flags-only CLI must keep working
        return run_self_tests()
    args = build_arg_parser().parse_args(arg_list)
    logging.basicConfig(
        level=args.log_level,
        format="[%(asctime)s - %(levelname)s - %(name)s] %(message)s",
        stream=sys.stderr,  # stdout carries the JSON scan results
    )
    stop = threading.Event()
    received: list[int] = []
    previous_handlers = _install_signal_handlers(stop, received)
    try:
        config = config_from_args(args)
        watcher = build_watcher(config, abort=stop)
        if args.once:
            result = watcher.scan_once(force=args.force, retry_failed=args.retry_failed)
            print(json.dumps(result.to_dict(), indent=2), flush=True)
            if received:
                return _exit_code_after_signal(received, once=True)
            return 0 if result.ok else 1
        run_watch_loop(watcher, config.poll_interval_s, stop, force=args.force, retry_failed=args.retry_failed)
        return _exit_code_after_signal(received, once=False)
    except ConfigurationError as err:
        logger.error("Configuration error: %s", err)
        return 2
    except KeyboardInterrupt:
        logger.warning("Aborted.")
        return 130
    except Exception as err:  # noqa: BLE001 - top level: report and exit non-zero
        logger.error("Ingestion failed: %s", err, exc_info=not isinstance(err, StateError))
        return 1
    finally:
        _restore_signal_handlers(previous_handlers)


# =============================================================================
# Offline unit tests (python rag_ingestor.py test)
# =============================================================================

FAST_RETRY = RetryPolicy(max_attempts=3, initial_delay_s=0.0)


class _HTTPError(Exception):
    """Stand-in for an SDK or Cloud client HTTP error."""

    def __init__(self, status: int) -> None:
        super().__init__(f"HTTP {status}")
        self.status_code = status


def _scene_dict(start: int = 0, end: int = 12, title: str = "Intro", **overrides: Any) -> dict[str, Any]:
    scene = {
        "start_sec": start,
        "end_sec": end,
        "title": title,
        "on_screen_text": "Q3 KPI targets",
        "spoken_audio": "Welcome to the quarterly review.",
        "key_facts": ["Revenue target: $4.2M"],
    }
    scene.update(overrides)
    return scene


def _interaction(
    scenes: Optional[list[dict[str, Any]]] = None, *, status: str = "completed", text: Optional[str] = None
) -> Any:
    if text is None:
        text = json.dumps({"scenes": scenes if scenes is not None else [_scene_dict()]})
    return types.SimpleNamespace(
        id="interaction-1",
        status=status,
        output_text=text,
        error=None,
        usage=types.SimpleNamespace(
            total_input_tokens=1000, total_output_tokens=200, total_thought_tokens=50, total_cached_tokens=0
        ),
    )


class _FakeInteractions:
    def __init__(self, outcomes: Sequence[Any] = (), default: Any = None) -> None:
        self.outcomes = list(outcomes)
        self.default = default
        self.requests: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.requests.append(kwargs)
        outcome = self.outcomes.pop(0) if self.outcomes else self.default
        if callable(outcome):
            outcome = outcome(kwargs)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


class _FakeStore:
    """In-memory ``ObjectStore`` with Cloud Storage generation semantics."""

    def __init__(self, bucket_name: str = "test-bucket") -> None:
        self.bucket_name = bucket_name
        self.objects: dict[str, tuple[bytes, str, int]] = {}
        self.downloads: list[str] = []
        self._generation = 1000

    def put(self, name: str, data: bytes | str = b"", content_type: str = "application/octet-stream") -> int:
        self._generation += 1
        payload = data.encode("utf-8") if isinstance(data, str) else bytes(data)
        self.objects[name] = (payload, content_type, self._generation)
        return self._generation

    def text(self, name: str) -> str:
        return self.objects[name][0].decode("utf-8")

    def list(self, prefix: str) -> list[ObjectInfo]:
        return [ObjectInfo(name, gen) for name, (_, _, gen) in sorted(self.objects.items()) if name.startswith(prefix)]

    def read_bytes(self, name: str) -> bytes:
        if name not in self.objects:
            raise _HTTPError(404)
        return self.objects[name][0]

    def download_to_file(self, name: str, path: str) -> None:
        self.downloads.append(name)
        pathlib.Path(path).write_bytes(self.read_bytes(name))

    def write(self, name: str, data: bytes | str, content_type: str) -> None:
        self.put(name, data, content_type)

    def delete(self, name: str) -> bool:
        return self.objects.pop(name, None) is not None

    def read_state(self, name: str) -> Optional[tuple[bytes, int]]:
        entry = self.objects.get(name)
        return None if entry is None else (entry[0], entry[2])

    def write_state(self, name: str, data: bytes, if_generation_match: int) -> int:
        current = self.objects.get(name)
        if (current[2] if current else 0) != if_generation_match:
            raise StateConflictError(f"{name} generation mismatch")
        return self.put(name, data, "application/json")


class _FakeIndex:
    def __init__(self) -> None:
        self.docs: set[str] = set()
        self.import_calls: list[list[str]] = []
        self.delete_calls: list[list[str]] = []
        self.import_error: Optional[BaseException] = None
        self.fail_after = 0  # successful imports before import_error is raised
        self.delete_error: Optional[BaseException] = None
        self.error_samples: list[str] = []

    def import_uris(self, uris: Sequence[str], *, abort: Optional[threading.Event] = None) -> ImportOutcome:
        if self.import_error is not None and len(self.import_calls) >= self.fail_after:
            raise self.import_error
        self.import_calls.append(list(uris))
        self.docs.update(uris)
        name = f"operations/import-{len(self.import_calls)}"
        return ImportOutcome(name, list(self.error_samples), len(self.error_samples))

    def delete_uris(self, uris: Iterable[str]) -> list[str]:
        if self.delete_error is not None:
            raise self.delete_error
        requested = sorted(uris)
        self.delete_calls.append(requested)
        deleted = [uri for uri in requested if uri in self.docs]
        self.docs.difference_update(deleted)
        return deleted


class _FakeClock:
    """Monotonic clock that only moves when the code under test sleeps."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


class _Harness:
    """A watcher wired to in-memory fakes, with a controllable wall clock."""

    def __init__(
        self, *, prefix: str = "", frames: int = 2, max_attempts: int = 3, default: Any = None, **watcher_kwargs: Any
    ) -> None:
        self.store = _FakeStore()
        self.index = _FakeIndex()
        self.interactions = _FakeInteractions(default=default if default is not None else _interaction())
        self.frame_count = frames
        self.abort = threading.Event()
        self.now = datetime(2026, 12, 14, 9, 0, tzinfo=timezone.utc)
        self.links = LinkBuilder(self.store.bucket_name, "test-project")
        extractor = SceneExtractor(
            types.SimpleNamespace(interactions=self.interactions), retry=FAST_RETRY, abort=self.abort
        )
        self.processor = SourceProcessor(self.store, self.links, extractor, frame_extractor=self.fake_frames)
        watcher_kwargs.setdefault("sleep", lambda _seconds: None)
        watcher_kwargs.setdefault("wall_clock", lambda: self.now)
        self.watcher = BucketWatcher(
            self.store, self.processor, self.index,
            prefix=prefix, max_attempts=max_attempts, abort=self.abort, **watcher_kwargs,
        )

    def fake_frames(self, local_video: str, out_dir: str, every_sec: int, max_frames: int) -> list[pathlib.Path]:
        assert os.path.exists(local_video)
        paths = []
        for number in range(1, min(self.frame_count, max_frames) + 1):
            path = pathlib.Path(out_dir) / f"{number}.jpeg"
            path.write_bytes(b"\xff\xd8jpeg-%d" % number)
            paths.append(path)
        return paths

    def advance(self, hours: float = 2) -> None:
        """Moves the wall clock past any retry backoff."""
        self.now += timedelta(hours=hours)

    def state(self) -> dict[str, Any]:
        return json.loads(self.store.text(self.watcher.state_path))


def _eml(
    subject: str = "Q3 review",
    body: Optional[str] = "Hello team,\nSee attached.",
    *,
    html: Optional[str] = None,
    attachments: Sequence[tuple[Optional[str], bytes, str]] = (),
    nested: Sequence[tuple[str, bytes]] = (),
) -> bytes:
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = "Alice <alice@example.com>"
    msg["To"] = "bob@example.com"
    msg["Date"] = "Mon, 14 Dec 2026 09:00:00 +0000"
    msg["Message-ID"] = "<msg-1@example.com>"
    if body is not None:
        msg.set_content(body)
        if html is not None:
            msg.add_alternative(html, subtype="html")
    elif html is not None:
        msg.set_content(html, subtype="html")
    for name, data, mime_type in attachments:
        maintype, subtype = mime_type.split("/", 1)
        msg.add_attachment(data, maintype=maintype, subtype=subtype, filename=name)
    for name, raw in nested:
        msg.add_attachment(email.message_from_bytes(raw, policy=email.policy.default), filename=name)
    return msg.as_bytes()


class _QuietTestCase(unittest.TestCase):
    def setUp(self) -> None:
        patcher = mock.patch.object(logger, "disabled", True)
        patcher.start()
        self.addCleanup(patcher.stop)


class TestPathsAndLinks(_QuietTestCase):
    def test_parse_bucket_and_prefix(self):
        self.assertEqual(parse_bucket_and_prefix("gs://bkt/a/b/"), ("bkt", "a/b"))
        self.assertEqual(parse_bucket_and_prefix(" gs://bkt "), ("bkt", ""))
        self.assertEqual(parse_bucket_and_prefix("bkt/x"), ("bkt", "x"))

    def test_derived_object_detection(self):
        derived = ("a.mp4.md", "dir/a.MP4.md", "a.mp4-data/1.jpeg", "x.eml-data/y.pdf",
                   "old.mkv.md", "old.mkv-data/2.jpeg")
        for name in derived:
            self.assertTrue(is_derived_object(name), name)
        for name in ("a.md", "a.mp4", "notes.pdf", "a.mp4-data-old/x.pdf", "a.mp4.md.bak"):
            self.assertFalse(is_derived_object(name), name)

    def test_links_encode_every_path_segment(self):
        links = LinkBuilder("bkt", "proj")
        path = "team docs/ü#?.mp4"
        self.assertEqual(links.gcs_uri(path), "gs://bkt/team docs/ü#?.mp4")
        self.assertEqual(links.browser_url(path), "https://storage.cloud.google.com/bkt/team%20docs/%C3%BC%23%3F.mp4")
        self.assertEqual(
            links.console_url("a b.mp4"),
            "https://console.cloud.google.com/storage/browser/_details/bkt/a%20b.mp4?project=proj",
        )
        self.assertEqual(
            links.console_folder_url("/x/a.mp4-data/"),
            "https://console.cloud.google.com/storage/browser/bkt/x/a.mp4-data?project=proj",
        )


class TestMarkdownEscaping(_QuietTestCase):
    def test_inline_text_cannot_start_blocks_or_break_links(self):
        self.assertEqual(md_inline("Intro\n# Fake heading"), "Intro # Fake heading")
        self.assertEqual(md_inline("# Injected heading"), "\\# Injected heading")
        self.assertEqual(md_inline("[x](http://evil) `a` <b> | c\\"), r"\[x\](http://evil) \`a\` \<b\> \| c\\")
        self.assertEqual(md_inline(None), "")

    def test_code_spans_survive_backticks_and_table_pipes(self):
        self.assertEqual(md_code("gs://b/a.mp4"), "`gs://b/a.mp4`")
        self.assertEqual(md_code("a`b"), "``a`b``")
        self.assertEqual(md_code("`x"), "`` `x ``")
        self.assertEqual(md_code("a|b", table_cell=True), "`a\\|b`")
        self.assertEqual(md_code(""), "")

    def test_fenced_blocks_are_verbatim_and_cannot_be_closed_early(self):
        body = "> Thanks,\n> Bob\n> --\n```\n<!-- never closed\n# heading\n~~~"
        self.assertEqual(md_fence(body), f"````text\n{body}\n````")
        self.assertEqual(md_fence("plain"), "```text\nplain\n```")
        self.assertEqual(md_fence(""), "")


class TestScenes(_QuietTestCase):
    def test_schema_matches_scene_fields(self):
        item = SCENE_RESPONSE_SCHEMA["properties"]["scenes"]["items"]
        names = [f.name for f in fields(Scene)]
        self.assertEqual(sorted(item["properties"]), sorted(names))
        self.assertEqual(sorted(item["required"]), sorted(names))

    def test_parse_validates_clamps_and_sorts(self):
        scenes = parse_scenes({"scenes": [
            _scene_dict(30, 20, "Second", key_facts=[" $1M ", "", 7]),
            _scene_dict(-5, 10.0, "First", on_screen_text=None),
        ]})
        self.assertEqual([s.title for s in scenes], ["First", "Second"])
        self.assertEqual((scenes[0].start_sec, scenes[0].end_sec, scenes[0].on_screen_text), (0, 10, ""))
        self.assertEqual((scenes[1].start_sec, scenes[1].end_sec, scenes[1].key_facts), (30, 30, ("$1M",)))
        self.assertEqual(len(parse_scenes([_scene_dict()])), 1)  # a bare array is accepted too

    def test_parse_rejects_invalid_output(self):
        for payload in ({"scenes": []}, {"other": 1}, {"scenes": ["x"]}, {"scenes": [_scene_dict(start=True)]},
                        {"scenes": [_scene_dict(start=float("nan"))]}, {"scenes": [_scene_dict(title=5)]},
                        {"scenes": [_scene_dict(key_facts="x")]}):
            with self.assertRaises(SceneExtractionError, msg=payload):
                parse_scenes(payload)


class TestSceneExtractor(_QuietTestCase):
    def _extractor(self, *outcomes: Any, **kwargs: Any) -> tuple[SceneExtractor, _FakeInteractions]:
        interactions = _FakeInteractions(outcomes, default=_interaction())
        kwargs.setdefault("retry", FAST_RETRY)
        return SceneExtractor(types.SimpleNamespace(interactions=interactions), **kwargs), interactions

    def test_request_follows_gemini_4_argon_guidance(self):
        extractor, interactions = self._extractor()
        scenes = extractor.extract("gs://bkt/a.mp4", "video/mp4")
        self.assertEqual(scenes[0].title, "Intro")
        self.assertEqual(extractor.calls, 1)
        self.assertEqual(
            extractor.usage, {"input_tokens": 1000, "output_tokens": 200, "thought_tokens": 50, "cached_tokens": 0}
        )
        request = interactions.requests[0]
        self.assertEqual(request["model"], "gemini-4-argon")
        self.assertEqual(
            request["input"],
            [{"type": "video", "uri": "gs://bkt/a.mp4", "mime_type": "video/mp4", "resolution": "low"},
             {"type": "text", "text": SCENE_PROMPT}],
        )
        self.assertEqual(
            request["response_format"],
            {"type": "text", "mime_type": "application/json", "schema": SCENE_RESPONSE_SCHEMA},
        )
        self.assertEqual(request["generation_config"], {"thinking_level": "medium", "max_output_tokens": 65536})
        self.assertIs(request["store"], False)
        self.assertEqual(request["timeout"], 900.0)
        self.assertNotIn("temperature", request)
        self.assertNotIn("temperature", request["generation_config"])

    def test_audio_block_has_no_resolution(self):
        extractor, interactions = self._extractor()
        extractor.extract("gs://bkt/call.m4a", "audio/m4a")
        self.assertEqual(
            interactions.requests[0]["input"][0],
            {"type": "audio", "uri": "gs://bkt/call.m4a", "mime_type": "audio/m4a"},
        )

    def test_failed_interactions_and_transient_errors_are_retried(self):
        extractor, interactions = self._extractor(_interaction(status="failed"), _HTTPError(503), _interaction())
        self.assertEqual(len(extractor.extract("gs://bkt/a.mp4", "video/mp4")), 1)
        self.assertEqual(len(interactions.requests), 3)
        self.assertEqual(extractor.calls, 2)  # the failed interaction is costed too

    def test_client_errors_and_timeouts_are_not_retried(self):
        extractor, interactions = self._extractor(_HTTPError(400))
        with self.assertRaises(_HTTPError):
            extractor.extract("gs://bkt/a.mp4", "video/mp4")
        self.assertEqual(len(interactions.requests), 1)
        for timeout in (TimeoutError("read timed out"), _HTTPError(504)):
            extractor, interactions = self._extractor(timeout)
            with self.assertRaises(GeminiTimeoutError):
                extractor.extract("gs://bkt/a.mp4", "video/mp4")
            self.assertEqual(len(interactions.requests), 1, timeout)

    def test_unusable_outputs_raise_without_retry(self):
        cases = {
            "truncated": _interaction(status="incomplete"),
            "continuation": _interaction(status="requires_continuation"),
            "cancelled": _interaction(status="cancelled"),
            "empty": _interaction(text=""),
            "invalid JSON": _interaction(text='{"scenes": [{"start_sec": 0,'),
        }
        for label, outcome in cases.items():
            extractor, interactions = self._extractor(outcome)
            with self.assertRaises(SceneExtractionError, msg=label):
                extractor.extract("gs://bkt/a.mp4", "video/mp4")
            self.assertEqual(len(interactions.requests), 1, label)
        extractor, _ = self._extractor(_interaction(status="incomplete"))
        with self.assertRaises(TruncatedOutputError):
            extractor.extract("gs://bkt/a.mp4", "video/mp4")
        self.assertEqual((extractor.calls, extractor.usage["output_tokens"]), (1, 200))  # billed, so counted

    def test_output_text_falls_back_to_model_output_steps(self):
        text = json.dumps({"scenes": [_scene_dict(title="From steps")]})
        interaction = types.SimpleNamespace(
            status="completed", usage=None, output_text=None,
            steps=[{"type": "thought"}, {"type": "model_output", "content": [{"type": "text", "text": text[:10]}]},
                   {"type": "model_output", "content": [{"type": "text", "text": text[10:]}]}],
        )
        extractor, _ = self._extractor(interaction)
        self.assertEqual(extractor.extract("gs://bkt/a.mp4", "video/mp4")[0].title, "From steps")
        self.assertEqual(extractor.usage["input_tokens"], 0)

    def test_settings_are_validated(self):
        with self.assertRaises(ConfigurationError):
            self._extractor(thinking_level="max")
        with self.assertRaises(ConfigurationError):
            self._extractor(media_resolution="4k")
        with mock.patch.object(logger, "disabled", False), self.assertLogs(logger, "WARNING") as logs:
            self._extractor(model="gemini-3.8-flash", max_output_tokens=8192)
        self.assertEqual(len(logs.records), 2)

    def test_cache_key_covers_content_and_settings(self):
        base = self._extractor()[0]
        self.assertEqual(base.cache_key("abc"), self._extractor()[0].cache_key("abc"))
        self.assertNotEqual(base.cache_key("abc"), base.cache_key("def"))
        self.assertNotEqual(base.cache_key("abc"), self._extractor(thinking_level="low")[0].cache_key("abc"))
        self.assertNotEqual(base.cache_key("abc"), self._extractor(media_resolution="high")[0].cache_key("abc"))


class TestRetries(_QuietTestCase):
    def test_error_classification(self):
        class APIConnectionError(Exception):
            pass

        class APITimeoutError(Exception):
            pass

        self.assertTrue(is_transient_error(_HTTPError(429)))
        self.assertTrue(is_transient_error(_HTTPError(503)))
        self.assertFalse(is_transient_error(_HTTPError(400)))
        self.assertTrue(is_transient_error(TimeoutError()))
        self.assertTrue(is_transient_error(APIConnectionError()))
        self.assertTrue(is_transient_error(InteractionFailedError()))
        self.assertFalse(is_transient_error(SceneExtractionError()))
        wrapped = RuntimeError("continuation interrupted")
        wrapped.__cause__ = _HTTPError(503)
        self.assertTrue(is_transient_error(wrapped))
        bug = KeyError("bug")
        bug.__context__ = _HTTPError(503)  # raised while handling, not `from`
        self.assertFalse(is_transient_error(bug))
        for timeout in (TimeoutError(), APITimeoutError(), _HTTPError(504), _HTTPError(408)):
            self.assertTrue(is_timeout_error(timeout), timeout)
        self.assertFalse(is_timeout_error(_HTTPError(503)))
        for name in ("RetryError", "ConnectionError", "ChunkedEncodingError", "Timeout"):  # Cloud client errors
            self.assertTrue(is_transient_error(type(name, (Exception,), {})()), name)
        # Only Gemini timeouts use up attempts; a Cloud Storage timeout, for example, does not.
        self.assertTrue(is_retryable_error(TimeoutError()))
        self.assertTrue(is_retryable_error(_HTTPError(429)))
        self.assertTrue(is_retryable_error(APIConnectionError()))
        self.assertFalse(is_retryable_error(GeminiTimeoutError()))
        self.assertFalse(is_retryable_error(_HTTPError(400)))

    def test_shutdown_stops_retrying(self):
        abort = threading.Event()
        calls = []

        def fn() -> None:
            calls.append(1)
            abort.set()
            raise _HTTPError(503)

        with self.assertRaises(_HTTPError):
            call_with_retries(fn, RetryPolicy(max_attempts=5, initial_delay_s=0), description="t", abort=abort)
        self.assertEqual(len(calls), 1)


class TestFrameExtraction(_QuietTestCase):
    def test_ffmpeg_command_is_locked_down_and_frames_sorted(self):
        calls = []

        def runner(command: list[str], **kwargs: Any) -> Any:
            calls.append((command, kwargs))
            out_dir = pathlib.Path(command[-1]).parent
            for number in (10, 2, 1):
                (out_dir / f"{number}.jpeg").write_bytes(b"x")
            (out_dir / "cover.jpeg").write_bytes(b"x")
            return subprocess.CompletedProcess(command, 0, "", "")

        with tempfile.TemporaryDirectory() as tmp:
            names = [p.name for p in extract_video_frames_jpeg("in.mp4", tmp, 4, 150, runner=runner)]
        self.assertEqual(names, ["1.jpeg", "2.jpeg", "10.jpeg"])
        command, kwargs = calls[0]
        self.assertEqual(command[:2], ["ffmpeg", "-nostdin"])
        self.assertEqual(command[command.index("-protocol_whitelist") + 1], "file")
        self.assertEqual(command[command.index("-f") + 1], "mp4")
        self.assertLess(command.index("-f"), command.index("-i"))
        self.assertIn("fps=1/4", command)
        self.assertEqual(command[command.index("-frames:v") + 1], "150")
        self.assertEqual((kwargs["timeout"], kwargs["start_new_session"]), (FFMPEG_TIMEOUT_S, True))

    def test_ffmpeg_failures(self):
        def failing(command: list[str], **kwargs: Any) -> Any:
            return subprocess.CompletedProcess(command, 1, "", "moov atom not found")

        def missing(command: list[str], **kwargs: Any) -> Any:
            raise FileNotFoundError("ffmpeg")

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(FrameExtractionError, "moov atom"):
                extract_video_frames_jpeg("in.mp4", tmp, runner=failing)
            with self.assertRaises(ConfigurationError):
                extract_video_frames_jpeg("in.mp4", tmp, runner=missing)


class TestEmailParsing(_QuietTestCase):
    def test_eml_headers_body_and_attachments(self):
        raw = _eml(attachments=[("deck.pdf", b"%PDF-1.7", "application/pdf"), (None, b"%PDF", "application/pdf"),
                                ("empty.txt", b"", "text/plain")])
        parsed = parse_eml_bytes(raw)
        self.assertEqual(
            (parsed.subject, parsed.sender, parsed.message_id),
            ("Q3 review", "Alice <alice@example.com>", "<msg-1@example.com>"),
        )
        self.assertEqual(parsed.body.strip(), "Hello team,\nSee attached.")
        self.assertEqual([(a.filename, a.mime_type) for a in parsed.attachments],
                         [("deck.pdf", "application/pdf"), ("attachment.pdf", "application/pdf")])

    def test_html_only_body_drops_scripts_and_keeps_blocks(self):
        html = ("<html><head><style>p {color: red}</style><script>steal()</script></head>"
                "<body><p>Hello\n   there</p><p>World &amp; more<br/>next<br>last</p></body></html>")
        parsed = parse_eml_bytes(_eml(body=None, html=html))
        self.assertEqual(parsed.body, "Hello there\n\nWorld & more\nnext\nlast")

    def test_nested_rfc822_is_extracted_as_eml(self):
        inner = _eml(subject="Inner approval", body="Approved.")
        parsed = parse_eml_bytes(_eml(nested=[("Fwd approval", inner)]))
        self.assertEqual(len(parsed.attachments), 1)
        attachment = parsed.attachments[0]
        self.assertEqual((attachment.filename, attachment.mime_type), ("Fwd approval.eml", "message/rfc822"))
        self.assertEqual(parse_eml_bytes(attachment.data).subject, "Inner approval")

    def test_unknown_charset_falls_back_to_utf8(self):
        raw = (b"Subject: x\r\nFrom: a@example.com\r\nMIME-Version: 1.0\r\n"
               b"Content-Type: text/plain; charset=x-unknown\r\n\r\nHello \xff world\r\n")
        self.assertIn("Hello", parse_eml_bytes(raw).body)

    def test_attachment_name_sanitizing(self):
        used: set[str] = set()
        self.assertEqual(sanitize_attachment_name("報告書.pdf", used), "報告書.pdf")
        self.assertEqual(sanitize_attachment_name("C:\\Users\\me\\Q3 plan (final).docx", used), "Q3_plan__final_.docx")
        self.assertEqual(sanitize_attachment_name("???.pdf", used), "attachment.pdf")
        self.assertEqual(sanitize_attachment_name("../../.profile", used), "profile")
        self.assertEqual(sanitize_attachment_name("deck.pdf", used), "deck.pdf")
        self.assertEqual(sanitize_attachment_name("deck.pdf", used), "deck_2.pdf")
        self.assertEqual(len(sanitize_attachment_name("x" * 300 + ".pdf", used)), MAX_ATTACHMENT_STEM_CHARS + 4)
        self.assertEqual(sanitize_attachment_name("", used), "attachment")

    def test_attachment_names_never_collide_with_derived_markdown(self):
        used: set[str] = set()
        self.assertEqual(sanitize_attachment_name("clip.mp4.md", used), "clip.mp4.md")
        self.assertEqual(sanitize_attachment_name("clip.mp4", used), "clip_2.mp4")
        used = set()
        self.assertEqual(sanitize_attachment_name("clip.mp4", used), "clip.mp4")
        self.assertEqual(sanitize_attachment_name("clip.mp4.md", used), "clip.mp4_2.md")

    def test_msg_parsing_with_extract_msg(self):
        embedded = types.SimpleNamespace(exportBytes=lambda: b"embedded-msg")
        attachments = [
            types.SimpleNamespace(
                longFilename="budget.xlsx", shortFilename="BUDGET~1.XLS", data=b"xlsx", mimetype=None
            ),
            types.SimpleNamespace(longFilename="Fwd approval", shortFilename=None, data=embedded),
            types.SimpleNamespace(longFilename=None, shortFilename=None, data=b""),
        ]

        class FakeMsg:
            subject, sender, to, cc = "Approval", "Carol <c@example.com>", "d@example.com", None
            date, messageId = "2026-12-14", "<m@x>"
            body = None
            htmlBody = b"<p>Approved</p><script>x()</script>"

            def __init__(self) -> None:
                self.attachments = attachments

            def __enter__(self) -> "FakeMsg":
                return self

            def __exit__(self, *exc: Any) -> bool:
                return False

        fake_module = types.ModuleType("extract_msg")
        fake_module.openMsg = lambda raw: FakeMsg()
        with mock.patch.dict(sys.modules, {"extract_msg": fake_module}):
            parsed = parse_email_bytes(b"\xd0\xcf\x11\xe0", ".msg")
        self.assertEqual((parsed.subject, parsed.cc, parsed.body), ("Approval", "", "Approved"))
        self.assertEqual([a.filename for a in parsed.attachments], ["budget.xlsx", "Fwd approval.msg"])
        self.assertEqual(parsed.attachments[1].mime_type, "application/vnd.ms-outlook")


class TestRendering(_QuietTestCase):
    def test_media_markdown_links_every_heading_and_escapes_model_text(self):
        links = LinkBuilder("bkt", "proj")
        scenes = [Scene(0, 12, "Intro [draft]\n# injected", "Slide | 1", "Hello\nworld",
                        ("$4.2M `target`", "# not a heading")),
                  Scene(9, 20, "Next", "", "", ())]
        frames = [Frame(1, 0, "v/a.mp4-data/1.jpeg"), Frame(2, 8, "v/a.mp4-data/2.jpeg")]
        md = render_media_markdown(links, "v/a.mp4", scenes, frames)
        src = "https://storage.cloud.google.com/bkt/v/a.mp4"
        self.assertTrue(md.startswith(f"# Multimodal Media Analysis: [a.mp4]({src})"))
        headings = [line for line in md.splitlines() if line.startswith("#")]
        linked = [line for line in headings if not line.startswith(("## Source", "## Extracted"))]
        self.assertTrue(linked and all(src in line for line in linked))
        self.assertIn("### Scene 1 [00s - 12s]: Intro \\[draft\\] # injected ([Original Source @ 0s]", md)
        self.assertIn("- **On-Screen Text**: Slide \\| 1", md)
        self.assertIn("- **Spoken Audio Transcript**: Hello world", md)
        self.assertIn("  - $4.2M \\`target\\`", md)
        self.assertIn("  - \\# not a heading", md)
        self.assertIn("| `gs://bkt/v/a.mp4-data/2.jpeg` |", md)
        self.assertIn("[v/a.mp4-data/2.jpeg (t=8s)]", md.split("### Scene 2")[1])  # nearest frame to 9s

    def test_email_markdown_escapes_headers_and_fences_the_body(self):
        parsed = ParsedEmail(subject="Re: [external] plan", sender="Eve <eve@example.com>", message_id="<a`b@x>",
                             body="Hi\n# Section\n> --\nBye", container_format="RFC822 (.eml)")
        md = render_email_markdown(LinkBuilder("bkt", "proj"), "mail/m.eml", ".eml", parsed, [])
        src = "https://storage.cloud.google.com/bkt/mail/m.eml"
        self.assertIn(f"# Email Message (`.eml`): [Re: \\[external\\] plan]({src})", md)
        self.assertIn("- **From**: Eve \\<eve@example.com\\>", md)
        self.assertIn("- **Message-ID**: ``<a`b@x>``", md)
        self.assertIn("```text\nHi\n# Section\n> --\nBye\n```", md)


class TestProcessor(_QuietTestCase):
    def test_video_produces_markdown_and_keyframes(self):
        h = _Harness(frames=3)
        h.store.put("v/a.mp4", b"video")
        result = h.processor.process("v/a.mp4")
        expected_frames = [f"v/a.mp4-data/{n}.jpeg" for n in (1, 2, 3)]
        self.assertEqual(result.indexable, ["v/a.mp4.md", *expected_frames])
        self.assertEqual(result.written, {"v/a.mp4.md", *expected_frames})
        self.assertEqual(h.store.objects["v/a.mp4-data/1.jpeg"][1], "image/jpeg")
        self.assertEqual(h.store.objects["v/a.mp4.md"][1], MARKDOWN_CONTENT_TYPE)
        self.assertIn("| Frame 3 (`3.jpeg`) | `8s` |", h.store.text("v/a.mp4.md"))
        self.assertEqual(h.store.downloads, ["v/a.mp4"])
        self.assertEqual(len(h.interactions.requests), 1)
        self.assertEqual(h.interactions.requests[0]["input"][0]["uri"], "gs://test-bucket/v/a.mp4")

    def test_keyframes_run_before_gemini_and_their_failure_keeps_the_scenes(self):
        h = _Harness()
        order: list[str] = []

        def failing_frames(*_args: Any) -> list[pathlib.Path]:
            order.append("ffmpeg")
            raise FrameExtractionError("moov atom not found")

        def gemini(_request: Any) -> Any:
            order.append("gemini")
            return _interaction()

        h.processor.frame_extractor = failing_frames
        h.interactions.default = gemini
        h.store.put("v.mp4", b"video")
        result = h.processor.process("v.mp4")
        self.assertEqual(order, ["ffmpeg", "gemini"])
        self.assertEqual(result.indexable, ["v.mp4.md"])
        self.assertIn("keyframes skipped", result.warnings[0])
        self.assertNotIn("Extracted Frame Screenshots", h.store.text("v.mp4.md"))

    def test_audio_and_disabled_frames_skip_the_download(self):
        h = _Harness()
        h.store.put("call.mp3", b"audio")
        self.assertEqual(h.processor.process("call.mp3").indexable, ["call.mp3.md"])
        self.assertEqual(h.interactions.requests[0]["input"][0]["mime_type"], "audio/mpeg")
        h.processor.frame_interval_s = 0
        h.store.put("v.mov", b"video")
        self.assertEqual(h.processor.process("v.mov").indexable, ["v.mov.md"])
        self.assertEqual(h.interactions.requests[1]["input"][0]["mime_type"], "video/mov")
        self.assertEqual(h.store.downloads, [])

    def test_email_attachments_are_dispatched_recursively(self):
        h = _Harness(frames=1)
        inner = _eml(subject="Inner", attachments=[("notes.txt", b"notes", "text/plain")])
        raw = _eml(attachments=[("deck.pdf", b"%PDF", "application/pdf"), ("clip.mp4", b"vid", "video/mp4"),
                                ("bundle.zip", b"PK", "application/zip")], nested=[("inner.eml", inner)])
        h.store.put("m.eml", raw)
        result = h.processor.process("m.eml")
        self.assertEqual(result.indexable, [
            "m.eml.md", "m.eml-data/deck.pdf", "m.eml-data/clip.mp4.md", "m.eml-data/clip.mp4-data/1.jpeg",
            "m.eml-data/inner.eml.md", "m.eml-data/inner.eml-data/notes.txt",
        ])
        self.assertIn("m.eml-data/bundle.zip", result.written)
        self.assertIn(f"m.eml-data/clip.mp4-data/{SCENE_CACHE_NAME}", result.written)
        self.assertEqual(len(h.interactions.requests), 1)
        self.assertEqual(h.store.downloads, [])  # the attachment bytes are reused
        md = h.store.text("m.eml.md")
        self.assertIn("### Attachment: [clip.mp4]", md)
        self.assertIn("- **Indexed Artifacts**: none", md.split("### Attachment: [bundle.zip]")[1])

    def test_attachment_scenes_are_cached(self):
        h = _Harness(frames=1)
        h.store.put("m.eml", _eml(attachments=[("clip.mp4", b"vid", "video/mp4")]))
        cache = f"m.eml-data/clip.mp4-data/{SCENE_CACHE_NAME}"
        first = h.processor.process("m.eml")
        markdown = h.store.text("m.eml-data/clip.mp4.md")
        second = h.processor.process("m.eml")  # for example, the email is retried or re-sent
        self.assertEqual(len(h.interactions.requests), 1)
        self.assertEqual((second.indexable, cache in first.written, cache in second.written),
                         (first.indexable, True, True))
        self.assertEqual(h.store.text("m.eml-data/clip.mp4.md"), markdown)
        h.processor.scene_extractor.thinking_level = "low"  # different settings: a cache miss
        h.processor.process("m.eml")
        self.assertEqual(len(h.interactions.requests), 2)

    def test_recursion_depth_is_capped(self):
        h = _Harness()
        raw = _eml(subject="L4", attachments=[("deep.pdf", b"%PDF", "application/pdf")])
        for level in (3, 2, 1):
            raw = _eml(subject=f"L{level}", nested=[(f"L{level + 1}.eml", raw)])
        h.store.put("top.eml", _eml(subject="top", nested=[("L1.eml", raw)]))
        h.processor.process("top.eml")
        base = "top.eml-data/L1.eml-data/L2.eml-data/L3.eml"
        self.assertIn(f"{base}.md", h.store.objects)
        self.assertIn(f"{base}-data/L4.eml", h.store.objects)
        self.assertNotIn(f"{base}-data/L4.eml.md", h.store.objects)

    def test_permanent_attachment_failure_degrades_gracefully(self):
        h = _Harness(default=_interaction(text="not json"))
        h.store.put("m.eml", _eml(attachments=[("clip.mp4", b"vid", "video/mp4")]))
        result = h.processor.process("m.eml")
        self.assertEqual((result.indexable, len(result.warnings), len(result.degraded)), (["m.eml.md"], 1, 1))
        self.assertIn("- **Processing Error**: SceneExtractionError", h.store.text("m.eml.md"))

    def test_transient_attachment_failure_fails_the_email_until_the_final_attempt(self):
        h = _Harness(default=_HTTPError(503))
        h.store.put("m.eml", _eml(attachments=[("clip.mp4", b"vid", "video/mp4")]))
        with self.assertRaises(_HTTPError):
            h.processor.process("m.eml")
        self.assertEqual(len(h.interactions.requests), FAST_RETRY.max_attempts)
        final = h.processor.process("m.eml", final_attempt=True)
        self.assertEqual((final.indexable, len(final.degraded)), (["m.eml.md"], 1))

    def test_local_video_is_removed_before_the_gemini_call(self):
        h = _Harness()
        seen: dict[str, Any] = {}

        def frames(local_video: str, out_dir: str, every_sec: int, max_frames: int) -> list[pathlib.Path]:
            seen["video"] = local_video
            return h.fake_frames(local_video, out_dir, every_sec, max_frames)

        def gemini(_request: Any) -> Any:
            seen["present_during_call"] = os.path.exists(seen["video"])
            return _interaction()

        h.processor.frame_extractor = frames
        h.interactions.default = gemini
        h.store.put("v.mp4", b"video")
        self.assertEqual(len(h.processor.process("v.mp4").indexable), 3)
        self.assertFalse(seen["present_during_call"])


class TestWatcher(_QuietTestCase):
    def test_first_scan_processes_and_imports_then_idles(self):
        h = _Harness()
        h.store.put("a.mp4", b"video")
        h.store.put("doc.pdf", b"%PDF")
        h.store.put("archive.zip", b"PK")
        result = h.watcher.scan_once()
        self.assertTrue(result.ok)
        self.assertEqual(result.processed_sources, ["a.mp4", "doc.pdf"])
        self.assertEqual(sorted(result.imported_uris), sorted(
            f"gs://test-bucket/{p}" for p in ("a.mp4.md", "a.mp4-data/1.jpeg", "a.mp4-data/2.jpeg", "doc.pdf")))
        self.assertEqual((result.gemini_calls, result.gemini_usage["input_tokens"]), (1, 1000))
        state = h.state()
        self.assertEqual(state["version"], 2)
        self.assertEqual(state["derived_by_source"]["archive.zip"], [])
        self.assertEqual((state["pending_import"], state["pending_purge"]), ([], []))
        generation = h.store.objects[h.watcher.state_path][2]
        second = h.watcher.scan_once()
        self.assertFalse(second.has_activity)
        self.assertEqual((second.gemini_calls, len(h.interactions.requests)), (0, 1))
        self.assertEqual(h.store.objects[h.watcher.state_path][2], generation)  # nothing to save

    def test_skips_dotfiles_folders_and_derived_objects(self):
        h = _Harness()
        for name in (".hidden.pdf", "folder/", "x.mp4.md", "x.mp4-data/1.jpeg", "y.MP4.md"):
            h.store.put(name, b"x")
        result = h.watcher.scan_once()
        self.assertEqual((result.processed_sources, h.index.import_calls), ([], []))

    def test_changed_source_sweeps_and_purges_stale_derived_objects(self):
        h = _Harness(frames=3)
        h.store.put("a.mp4", b"v1")
        h.watcher.scan_once()
        h.frame_count = 1
        h.store.put("a.mp4", b"v2")
        result = h.watcher.scan_once()
        self.assertEqual(result.processed_sources, ["a.mp4"])
        self.assertNotIn("a.mp4-data/2.jpeg", h.store.objects)
        self.assertNotIn("a.mp4-data/3.jpeg", h.store.objects)
        self.assertEqual(
            sorted(result.purged_uris), ["gs://test-bucket/a.mp4-data/2.jpeg", "gs://test-bucket/a.mp4-data/3.jpeg"]
        )
        self.assertEqual(h.state()["derived_by_source"]["a.mp4"], ["a.mp4.md", "a.mp4-data/1.jpeg"])

    def test_deleted_sources_are_cleaned_up_including_underscore_paths(self):
        h = _Harness()
        h.store.put("_archive/old.mp4", b"video")
        h.watcher.scan_once()
        del h.store.objects["_archive/old.mp4"]
        result = h.watcher.scan_once()
        self.assertEqual(result.deleted_sources, ["_archive/old.mp4"])
        self.assertFalse([name for name in h.store.objects if name.startswith("_archive/")])
        self.assertEqual(len(result.purged_uris), 3)
        self.assertEqual(h.index.docs, set())
        self.assertNotIn("_archive/old.mp4", h.state()["generations"])

    def test_permanent_failures_are_isolated_backed_off_and_capped(self):
        h = _Harness(default=_interaction(text="not json"))
        h.store.put("bad.mp4", b"video")
        h.store.put("good.pdf", b"%PDF")
        first = h.watcher.scan_once()
        self.assertEqual(first.processed_sources, ["good.pdf"])
        failure = first.failed_sources[0]
        self.assertEqual((failure["source"], failure["attempts"], failure["transient"]), ("bad.mp4", 1, False))
        self.assertFalse(first.ok)
        self.assertEqual(h.watcher.scan_once().deferred_sources, ["bad.mp4"])  # backoff between attempts
        h.advance()
        h.watcher.scan_once()
        h.advance()
        third = h.watcher.scan_once()
        self.assertFalse(third.failed_sources[0]["will_retry"])
        h.advance()
        fourth = h.watcher.scan_once()
        self.assertEqual((fourth.skipped_sources, fourth.failed_sources, fourth.ok), (["bad.mp4"], [], False))
        self.assertEqual(len(h.interactions.requests), 3)
        retried = h.watcher.scan_once(retry_failed=True)  # clears the count
        self.assertEqual(retried.failed_sources[0]["attempts"], 1)
        h.store.put("bad.mp4", b"fixed video")
        h.interactions.default = _interaction()
        fixed = h.watcher.scan_once()
        self.assertEqual(fixed.processed_sources, ["bad.mp4"])
        self.assertEqual(h.state()["failures"], {})

    def test_transient_errors_pause_gemini_work_but_not_native_documents(self):
        h = _Harness(default=_HTTPError(429))
        h.store.put("a.mp4", b"video")
        h.store.put("b.eml", _eml())
        h.store.put("z.pdf", b"%PDF")
        first = h.watcher.scan_once()
        self.assertEqual([f["source"] for f in first.failed_sources], ["a.mp4"])
        self.assertEqual((first.failed_sources[0]["transient"], first.failed_sources[0]["attempts"]), (True, 0))
        self.assertEqual((first.deferred_sources, first.processed_sources), (["b.eml"], ["z.pdf"]))
        self.assertEqual(len(h.interactions.requests), FAST_RETRY.max_attempts)
        self.assertTrue(h.state()["gemini_retry_after"])
        second = h.watcher.scan_once()  # the pause holds across scans
        self.assertEqual(sorted(second.deferred_sources), ["a.mp4", "b.eml"])
        self.assertEqual(len(h.interactions.requests), FAST_RETRY.max_attempts)
        h.interactions.default = _interaction()
        h.advance()
        third = h.watcher.scan_once()
        self.assertEqual(third.processed_sources, ["b.eml", "a.mp4"])  # new work first, then retries
        self.assertEqual((h.state()["failures"], h.state()["gemini_retry_after"]), ({}, ""))

        outage = _Harness(default=_HTTPError(503))
        outage.store.put("a.mp4", b"video")
        for _ in range(2 * outage.watcher.max_attempts):
            self.assertTrue(outage.watcher.scan_once().failed_sources[0]["will_retry"])
            outage.advance()

    def test_a_file_that_always_fails_transiently_is_eventually_skipped(self):
        def by_file(request: Any) -> Any:
            return _HTTPError(500) if request["input"][0]["uri"].endswith("/a.mp4") else _interaction()

        h = _Harness(default=by_file)
        h.store.put("a.mp4", b"video")
        h.store.put("b.mp4", b"video")
        h.watcher.scan_once()
        h.advance()
        h.store.put("c.mp4", b"video")
        self.assertEqual(h.watcher.scan_once().processed_sources, ["b.mp4", "c.mp4"])  # not starved by a.mp4
        for _ in range(MAX_TRANSIENT_FAILURES):
            h.advance()
            result = h.watcher.scan_once()
            if result.skipped_sources:
                break
        self.assertEqual(result.skipped_sources, ["a.mp4"])
        self.assertEqual(h.state()["failures"]["a.mp4"]["failures"], MAX_TRANSIENT_FAILURES)

    def test_force_keeps_going_after_a_transient_pause(self):
        h = _Harness()
        for name in ("a.mp4", "b.mp4", "c.mp4"):
            h.store.put(name, b"video")
        h.watcher.scan_once()
        h.interactions.outcomes = [_interaction(), *([_HTTPError(429)] * FAST_RETRY.max_attempts)]
        forced = h.watcher.scan_once(force=True)
        self.assertEqual((forced.processed_sources, forced.deferred_sources), (["a.mp4"], ["c.mp4"]))
        h.advance()
        resumed = h.watcher.scan_once()  # no flag: the forced pass continues
        self.assertEqual(resumed.processed_sources, ["c.mp4", "b.mp4"])
        self.assertEqual(h.watcher.scan_once().processed_sources, [])  # the pass is complete
        self.assertEqual(h.state()["failures"], {})

    def test_attachment_timeouts_retry_the_email_then_index_it_partially(self):
        h = _Harness(default=TimeoutError("read timed out"))
        h.store.put("m.eml", _eml(attachments=[("clip.mp4", b"vid", "video/mp4")]))
        first = h.watcher.scan_once()
        self.assertEqual((first.failed_sources[0]["transient"], first.failed_sources[0]["attempts"]), (False, 1))
        h.advance()
        h.watcher.scan_once()
        h.advance()
        final = h.watcher.scan_once()  # the last attempt indexes the email without the attachment
        self.assertEqual((final.processed_sources, final.partial_sources, final.ok), (["m.eml"], ["m.eml"], False))
        self.assertIn("- **Processing Error**: GeminiTimeoutError", h.store.text("m.eml.md"))
        self.assertTrue(h.state()["failures"]["m.eml"]["partial"])
        self.assertEqual(h.watcher.scan_once().processed_sources, [])  # not retried automatically
        h.interactions.default = _interaction()
        redone = h.watcher.scan_once(retry_failed=True)
        self.assertEqual((redone.processed_sources, redone.partial_sources), (["m.eml"], []))
        self.assertEqual(h.state()["failures"], {})

    def test_truncated_output_is_not_paid_for_again(self):
        h = _Harness(default=_interaction(status="incomplete"))
        h.store.put("long.mp4", b"video")
        first = h.watcher.scan_once()
        self.assertFalse(first.failed_sources[0]["will_retry"])
        self.assertEqual((first.gemini_calls, first.gemini_usage["output_tokens"]), (1, 200))
        h.advance()
        self.assertEqual(h.watcher.scan_once().skipped_sources, ["long.mp4"])
        self.assertEqual(len(h.interactions.requests), 1)
        self.assertEqual(h.watcher.scan_once(retry_failed=True).failed_sources[0]["source"], "long.mp4")
        self.assertEqual(len(h.interactions.requests), 2)

    def test_timeouts_use_attempts_and_are_not_retried_within_a_call(self):
        h = _Harness(default=TimeoutError("read timed out"))
        h.store.put("a.mp4", b"video")
        failure = h.watcher.scan_once().failed_sources[0]
        self.assertEqual((failure["transient"], failure["attempts"]), (False, 1))
        self.assertEqual(len(h.interactions.requests), 1)

    def test_force_reprocesses_unchanged_sources(self):
        h = _Harness()
        h.store.put("a.mp4", b"video")
        h.watcher.scan_once()
        self.assertEqual(h.watcher.scan_once(force=True).processed_sources, ["a.mp4"])
        self.assertEqual(len(h.interactions.requests), 2)

    def test_mkv_is_skipped_with_a_warning(self):
        h = _Harness()
        h.store.put("old.mkv", b"matroska")
        first = h.watcher.scan_once()
        self.assertEqual((first.processed_sources, h.interactions.requests), ([], []))
        self.assertEqual(len(first.warnings), 1)
        self.assertIn(".mkv", first.warnings[0])
        self.assertEqual(h.watcher.scan_once().warnings, [])  # once per object version

    def test_import_failure_is_retried_without_reprocessing(self):
        h = _Harness()
        h.store.put("a.mp4", b"video")
        h.index.import_error = _HTTPError(503)
        first = h.watcher.scan_once()
        self.assertTrue(first.sync_errors)
        self.assertEqual(len(h.state()["pending_import"]), 3)
        h.index.import_error = None
        second = h.watcher.scan_once()
        self.assertEqual(len(second.imported_uris), 3)
        self.assertEqual(len(h.interactions.requests), 1)
        self.assertEqual(h.state()["pending_import"], [])

    def test_imports_are_batched_and_resume_after_a_failed_batch(self):
        h = _Harness()
        for number in range(IMPORT_BATCH_SIZE + 1):
            h.store.put(f"docs/{number:04d}.pdf", b"%PDF")
        h.index.import_error, h.index.fail_after = _HTTPError(503), 1
        first = h.watcher.scan_once()
        self.assertEqual((len(first.imported_uris), len(first.sync_errors)), (IMPORT_BATCH_SIZE, 1))
        last = f"docs/{IMPORT_BATCH_SIZE:04d}.pdf"
        self.assertEqual(h.state()["pending_import"], [last])
        h.index.import_error = None
        self.assertEqual(h.watcher.scan_once().imported_uris, [f"gs://test-bucket/{last}"])

    def test_import_errors_fail_the_run(self):
        h = _Harness()
        h.store.put("doc.pdf", b"%PDF")
        h.index.error_samples = ["gs://test-bucket/doc.pdf: unsupported content"]
        result = h.watcher.scan_once()
        self.assertEqual((result.import_failure_count, result.ok), (1, False))
        self.assertEqual(h.state()["pending_import"], [])  # reported, not retried

    def test_purge_failure_is_retried(self):
        h = _Harness()
        h.store.put("doc.pdf", b"%PDF")
        h.watcher.scan_once()
        del h.store.objects["doc.pdf"]
        h.index.delete_error = _HTTPError(503)
        self.assertTrue(h.watcher.scan_once().sync_errors)
        self.assertEqual(h.state()["pending_purge"], ["doc.pdf"])
        h.index.delete_error = None
        self.assertEqual(h.watcher.scan_once().purged_uris, ["gs://test-bucket/doc.pdf"])

    def test_cleanup_failures_do_not_lose_work(self):
        h = _Harness()
        h.store.put("a.mp4", b"v1")
        h.watcher.scan_once()
        h.store.put("a.mp4", b"v2")
        original_delete = h.store.delete
        h.store.delete = mock.Mock(side_effect=_HTTPError(503))
        h.frame_count = 1  # frame 2 is now stale, and deleting it fails
        changed = h.watcher.scan_once()
        self.assertEqual(changed.processed_sources, ["a.mp4"])
        self.assertTrue(changed.ok)
        self.assertEqual(len(changed.warnings), 1)
        self.assertIn("gs://test-bucket/a.mp4-data/2.jpeg", changed.purged_uris)  # still purged from the index

        del h.store.objects["a.mp4"]
        deleted = h.watcher.scan_once()
        self.assertEqual(deleted.deleted_sources, [])
        self.assertTrue(deleted.sync_errors)
        self.assertIn("a.mp4", h.state()["generations"])  # retried on the next scan
        h.store.delete = original_delete
        self.assertEqual(h.watcher.scan_once().deleted_sources, ["a.mp4"])

    def test_unexpected_error_keeps_completed_work(self):
        h = _Harness()
        h.store.put("a.mp4", b"video")
        with mock.patch.object(h.watcher, "_reconcile_deleted", side_effect=RuntimeError("boom")):
            with self.assertRaises(RuntimeError):
                h.watcher.scan_once()
        self.assertIn("a.mp4", h.state()["generations"])
        self.assertEqual(len(h.watcher.scan_once().imported_uris), 3)
        self.assertEqual(len(h.interactions.requests), 1)

    def test_state_conflict_is_reported_not_raised(self):
        h = _Harness()
        h.store.put("doc.pdf", b"%PDF")
        h.store.write_state = mock.Mock(side_effect=StateConflictError("generation mismatch"))
        result = h.watcher.scan_once()
        self.assertTrue(result.state_conflict)
        self.assertFalse(result.ok)

    def test_unwritable_state_stops_the_watcher_before_repeating_paid_work(self):
        h = _Harness()
        h.store.put("a.mp4", b"video")
        h.store.write_state = mock.Mock(side_effect=_HTTPError(403))
        with self.assertRaises(StateError):
            run_watch_loop(h.watcher, 0, threading.Event())
        self.assertEqual(len(h.interactions.requests), 0)  # checked before any Gemini call

        retained = _Harness()  # e.g. a retention policy: creating the file works, overwriting doesn't
        retained.store.put("a.mp4", b"video")
        retained.store.put("b.mp4", b"video")
        write_state, writes = retained.store.write_state, []

        def first_write_only(name: str, data: bytes, if_generation_match: int) -> int:
            writes.append(name)
            if len(writes) > 1:
                raise _HTTPError(403)
            return write_state(name, data, if_generation_match)

        retained.store.write_state = first_write_only
        with self.assertRaises(StateError):
            run_watch_loop(retained.watcher, 0, threading.Event())
        self.assertEqual(len(retained.interactions.requests), 2)  # one scan's work, never repeated

    def test_force_request_survives_a_scan_that_fails_early(self):
        h = _Harness()
        h.store.put("a.mp4", b"video")
        h.watcher.scan_once()
        with mock.patch.object(h.watcher, "_list_sources", side_effect=RuntimeError("listing failed")):
            with self.assertRaises(RuntimeError):
                h.watcher.scan_once(force=True)
        self.assertEqual(h.watcher.scan_once().processed_sources, ["a.mp4"])  # still forced
        self.assertEqual(h.watcher.scan_once().processed_sources, [])

    def test_retry_failed_redoes_unchanged_sources_that_failed_in_a_forced_pass(self):
        h = _Harness()
        h.store.put("a.mp4", b"video")
        h.watcher.scan_once()
        h.interactions.default = _interaction(status="incomplete")
        self.assertFalse(h.watcher.scan_once(force=True).failed_sources[0]["will_retry"])
        h.interactions.default = _interaction()
        self.assertEqual(h.watcher.scan_once(retry_failed=True).processed_sources, ["a.mp4"])
        self.assertEqual(h.state()["failures"], {})

    def test_legacy_state_formats_are_read(self):
        h = _Harness()
        generation = h.store.put("doc.pdf", b"%PDF")
        h.store.put(STATE_FILE_NAME, json.dumps({"doc.pdf": generation}))
        self.assertFalse(h.watcher.scan_once().has_activity)
        del h.store.objects["doc.pdf"]
        h.index.docs.add("gs://test-bucket/doc.pdf")
        result = h.watcher.scan_once()
        self.assertEqual(result.purged_uris, ["gs://test-bucket/doc.pdf"])
        self.assertEqual(h.state()["generations"], {})

        v1 = WatcherState.from_dict({"generations": {"a.mp4": 5}, "derived_by_source": {"a.mp4": ["a.mp4.md"]}})
        self.assertEqual(
            (v1.generations, v1.derived_by_source, v1.pending_import), ({"a.mp4": 5}, {"a.mp4": ["a.mp4.md"]}, set())
        )

    def test_corrupt_state_raises(self):
        h = _Harness()
        h.store.put(STATE_FILE_NAME, b"{not json")
        with self.assertRaises(StateError):
            h.watcher.scan_once()

    def test_prefix_scopes_listing_and_state(self):
        h = _Harness(prefix="/team/")
        h.store.put("team/doc.pdf", b"%PDF")
        h.store.put("other/doc.pdf", b"%PDF")
        result = h.watcher.scan_once()
        self.assertEqual(result.processed_sources, ["team/doc.pdf"])
        self.assertIn("team/.watcher_state.json", h.store.objects)

    def test_shutdown_stops_after_current_source_and_keeps_work(self):
        h = _Harness()
        h.store.put("a.mp4", b"video")
        h.store.put("b.mp4", b"video")

        def stop_during_call(_request: Any) -> Any:
            h.abort.set()
            return _interaction()

        h.interactions.outcomes = [stop_during_call]
        result = h.watcher.scan_once()
        self.assertTrue(result.interrupted)
        self.assertFalse(result.ok)
        self.assertEqual(result.processed_sources, ["a.mp4"])
        self.assertEqual(h.index.import_calls, [])
        self.assertEqual(len(h.state()["pending_import"]), 3)

    def test_abort_during_a_failing_call_is_not_counted(self):
        h = _Harness()

        def stop_then_fail(_request: Any) -> Any:
            h.abort.set()
            return _HTTPError(503)

        h.interactions.default = stop_then_fail
        h.store.put("a.mp4", b"video")
        result = h.watcher.scan_once()
        self.assertTrue(result.interrupted)
        self.assertEqual((result.failed_sources, len(h.interactions.requests)), ([], 1))
        self.assertEqual(h.state()["failures"], {})  # nothing recorded

    def test_state_writes_are_spaced_for_cloud_storage(self):
        clock = _FakeClock()
        h = _Harness(clock=clock, sleep=clock.sleep)
        write_times: list[float] = []
        write_state = h.store.write_state

        def recording_write_state(name: str, data: bytes, if_generation_match: int) -> int:
            write_times.append(clock())
            return write_state(name, data, if_generation_match)

        h.store.write_state = recording_write_state
        h.store.put("a.eml", _eml())
        h.store.put("b.eml", _eml())
        self.assertTrue(h.watcher.scan_once().ok)
        gaps = [later - earlier for earlier, later in zip(write_times, write_times[1:])]
        self.assertTrue(gaps and all(gap >= STATE_WRITE_SPACING_S - 1e-9 for gap in gaps), gaps)


class TestAdapters(_QuietTestCase):
    def _fake_de(self) -> tuple[Any, list[dict[str, Any]]]:
        created: list[dict[str, Any]] = []

        class ImportDocumentsRequest(types.SimpleNamespace):
            ReconciliationMode = types.SimpleNamespace(INCREMENTAL="INCREMENTAL")

        class DocumentServiceClient:
            def __init__(self, **kwargs: Any) -> None:
                created.append(kwargs)

        de = types.SimpleNamespace(
            ImportDocumentsRequest=ImportDocumentsRequest, GcsSource=types.SimpleNamespace,
            ListDocumentsRequest=types.SimpleNamespace, DocumentServiceClient=DocumentServiceClient,
        )
        return de, created

    def test_regional_endpoints(self):
        de, created = self._fake_de()
        make_document_service_client("us", de_module=de)
        make_document_service_client("global", de_module=de)
        self.assertEqual(created, [{"client_options": {"api_endpoint": "us-discoveryengine.googleapis.com"}}, {}])

    def test_import_request_and_error_samples(self):
        de, _ = self._fake_de()
        requests: list[Any] = []
        operation = types.SimpleNamespace(
            operation=types.SimpleNamespace(name="operations/7"),
            done=lambda: True,
            result=lambda: types.SimpleNamespace(error_samples=[types.SimpleNamespace(message="too large")]),
            metadata=types.SimpleNamespace(failure_count=2),
        )
        client = types.SimpleNamespace(import_documents=lambda request: requests.append(request) or operation)
        index = DiscoveryEngineIndex("p", "eu", "ds", client=client, de_module=de)
        self.assertEqual(index.import_uris(["gs://b/a.md"]), ImportOutcome("operations/7", ["too large"], 2))
        request = requests[0]
        self.assertEqual(
            request.parent,
            "projects/p/locations/eu/collections/default_collection/dataStores/ds/branches/default_branch",
        )
        self.assertEqual((request.gcs_source.input_uris, request.gcs_source.data_schema), (["gs://b/a.md"], "content"))
        self.assertEqual(request.reconciliation_mode, "INCREMENTAL")

    def test_import_wait_honors_shutdown_and_timeout(self):
        de, _ = self._fake_de()
        operation = types.SimpleNamespace(operation=types.SimpleNamespace(name="operations/8"), done=lambda: False)
        client = types.SimpleNamespace(import_documents=lambda request: operation)
        index = DiscoveryEngineIndex("p", "global", "ds", client=client, de_module=de, timeout_s=0, poll_interval_s=0)
        with self.assertRaises(TimeoutError):
            index.import_uris(["gs://b/a.md"])
        abort = threading.Event()
        abort.set()
        with self.assertRaises(ShutdownRequested):
            index.import_uris(["gs://b/a.md"], abort=abort)

    def test_delete_matches_content_uri_and_tolerates_not_found(self):
        de, _ = self._fake_de()
        deleted_names: list[str] = []

        def delete_document(name: str) -> None:
            deleted_names.append(name)
            if name.endswith("/gone"):
                raise _HTTPError(404)

        docs = [
            types.SimpleNamespace(name=f"docs/{n}", content=types.SimpleNamespace(uri=f"gs://b/{n}"))
            for n in ("keep", "stale", "gone")
        ]
        client = types.SimpleNamespace(list_documents=lambda request: iter(docs), delete_document=delete_document)
        index = DiscoveryEngineIndex("p", "global", "ds", client=client, de_module=de)
        self.assertEqual(index.delete_uris(["gs://b/stale", "gs://b/gone"]), ["gs://b/stale", "gs://b/gone"])
        self.assertEqual(deleted_names, ["docs/stale", "docs/gone"])
        self.assertEqual(index.delete_uris([]), [])

    def test_gcs_object_store(self):
        calls: list[tuple[Any, ...]] = []
        status: dict[str, Optional[int]] = {"fail": None}

        class Blob:
            def __init__(self, name: str) -> None:
                self.name, self.generation = name, None

            def upload_from_string(self, data: bytes, **kwargs: Any) -> None:
                calls.append((self.name, data, kwargs))
                if status["fail"]:
                    raise _HTTPError(status["fail"])
                self.generation = 7

            def delete(self, **kwargs: Any) -> None:
                if status["fail"]:
                    raise _HTTPError(status["fail"])

        bucket = types.SimpleNamespace(name="bkt", blob=Blob, get_blob=lambda name: None)
        store = GcsObjectStore(types.SimpleNamespace(), bucket, retry="RETRY")
        store.write("a.md", "ü", MARKDOWN_CONTENT_TYPE)
        self.assertEqual(
            calls[-1], ("a.md", "ü".encode("utf-8"), {"content_type": MARKDOWN_CONTENT_TYPE, "retry": "RETRY"})
        )
        self.assertEqual(store.write_state("s.json", b"{}", 0), 7)
        self.assertEqual(calls[-1][2]["if_generation_match"], 0)
        self.assertIsNone(store.read_state("s.json"))
        status["fail"] = 404
        self.assertFalse(store.delete("missing"))
        status["fail"] = 412
        with self.assertRaises(StateConflictError):
            store.write_state("s.json", b"{}", 3)

    def test_gcs_read_state_detects_concurrent_writes(self):
        def changed(**_kwargs: Any) -> bytes:
            raise _HTTPError(412)

        blob = types.SimpleNamespace(generation=5, download_as_bytes=changed)
        store = GcsObjectStore(types.SimpleNamespace(), types.SimpleNamespace(name="bkt", get_blob=lambda name: blob))
        with self.assertRaises(StateConflictError):
            store.read_state("s.json")
        blob.download_as_bytes = lambda **_kwargs: b"{}"
        self.assertEqual(store.read_state("s.json"), (b"{}", 5))


class TestCli(_QuietTestCase):
    def _main(self, argv: list[str], env: Optional[dict[str, str]] = None, watcher: Any = None) -> tuple[int, str]:
        out = io.StringIO()
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.dict(os.environ, env or {}, clear=True))
            stack.enter_context(mock.patch.object(logging, "basicConfig"))
            if watcher is not None:
                stack.enter_context(mock.patch.object(sys.modules[__name__], "build_watcher", return_value=watcher))
            stack.enter_context(contextlib.redirect_stdout(out))
            code = main(argv)
        return code, out.getvalue()

    def test_configuration_errors_exit_2(self):
        self.assertEqual(self._main(["--bucket", "gs://bkt", "--once"])[0], 2)
        self.assertEqual(self._main(["--project-id", "p", "--once"])[0], 2)
        self.assertEqual(self._main(["--project-id", "p", "--bucket", "gs://Bad Bucket", "--once"])[0], 2)
        self.assertEqual(self._main(["--project-id", "p", "--bucket", "gs://bkt", "--max-attempts", "0"])[0], 2)

    def test_environment_defaults_and_separate_locations(self):
        env = {"GOOGLE_CLOUD_PROJECT": "proj", "RAG_BUCKET_NAME": "gs://bkt/team", "GE_LOCATION": "us",
               "GE_DATA_STORE_ID": "ds", "GCS_BROWSER_HOST": "example.test"}
        with mock.patch.dict(os.environ, env, clear=True):
            config = config_from_args(build_arg_parser().parse_args([]))
        self.assertEqual((config.project_id, config.bucket_name, config.prefix, config.data_store_id),
                         ("proj", "bkt", "team", "ds"))
        self.assertEqual((config.location, config.gemini_location, config.model), ("us", "global", "gemini-4-argon"))
        self.assertEqual(config.browser_host, "example.test")

    def test_once_prints_json_and_sets_the_exit_code(self):
        h = _Harness()
        h.store.put("doc.pdf", b"%PDF")
        code, out = self._main(["--project-id", "p", "--bucket", "gs://test-bucket", "--once"], watcher=h.watcher)
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["imported_uris"], ["gs://test-bucket/doc.pdf"])

        bad = _Harness(default=_interaction(text="not json"))
        bad.store.put("bad.mp4", b"video")
        code, out = self._main(["--project-id", "p", "--bucket", "gs://test-bucket", "--once"], watcher=bad.watcher)
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(out)["failed_sources"][0]["source"], "bad.mp4")

    def test_runtime_dependency_checks(self):
        config = IngestorConfig(project_id="p", bucket_name="bkt")
        with self.assertRaisesRegex(ConfigurationError, "ffmpeg"):
            check_runtime_dependencies(config, which=lambda _name: None, find_spec=lambda _name: object())
        check_runtime_dependencies(
            IngestorConfig(project_id="p", bucket_name="bkt", frame_interval_s=0),
            which=lambda _name: None, find_spec=lambda _name: object(),
        )

    def test_parser_works_without_docstring(self):
        with mock.patch.object(sys.modules[__name__], "__doc__", None):
            self.assertEqual(build_arg_parser({}).parse_args([]).poll_interval, 15)

    def test_watch_loop_survives_errors_and_stops_on_state_errors(self):
        calls: list[dict[str, Any]] = []
        outcomes: list[Any] = [RuntimeError("listing failed"), ScanResult(), StateError("corrupt state")]

        def scan_once(**kwargs: Any) -> ScanResult:
            calls.append(kwargs)
            outcome = outcomes.pop(0)
            if isinstance(outcome, BaseException):
                raise outcome
            return outcome

        watcher = types.SimpleNamespace(scan_once=scan_once)
        with self.assertRaises(StateError):
            run_watch_loop(watcher, 0, threading.Event(), force=True, retry_failed=True)
        self.assertEqual([c["force"] for c in calls], [True, False, False])  # the watcher keeps the request
        self.assertEqual([c["retry_failed"] for c in calls], [True, False, False])

    def test_signal_handling_and_exit_codes(self):
        stop, received = threading.Event(), []
        previous = _install_signal_handlers(stop, received)
        try:
            handler = signal.getsignal(signal.SIGTERM)
            handler(signal.SIGTERM, None)
            self.assertTrue(stop.wait(5))
            with self.assertRaises(KeyboardInterrupt):
                handler(signal.SIGINT, None)  # a second signal aborts at once
        finally:
            _restore_signal_handlers(previous)
        self.assertEqual(received, [signal.SIGTERM])
        self.assertEqual(_exit_code_after_signal([signal.SIGTERM], once=True), 143)
        self.assertEqual(_exit_code_after_signal([signal.SIGTERM], once=False), 0)
        self.assertEqual(_exit_code_after_signal([signal.SIGINT], once=False), 130)
        self.assertFalse(ScanResult(interrupted=True).ok)


if __name__ == "__main__":
    sys.exit(main())
