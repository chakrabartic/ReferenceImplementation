#!/usr/bin/env python3
"""Reference Implementation of Grounding Engine (Gemini 4 Argon + Google Search).

The engine sends a templated prompt (user query + locally retrieved answer +
today's date) to ``gemini-4-argon`` through the Interactions API with the
built-in ``google_search`` tool enabled, then post-processes the grounded
answer:

* inserts numbered footnote markers (``[1]``) using the inline ``url_citation``
  annotations attached to the answer text,
* extracts the H1 title and the "Followup Questions" bullet list,
* returns the cited sources, the search queries the model ran, the Search
  suggestions widget HTML, and usage / latency metadata.

Docs:
  * Grounding with Google Search: https://aistudio.google.com/docs/google-search
  * Gemini 4 Argon:              https://aistudio.google.com/docs/whats-new-gemini-4-argon

IMPORTANT: When you use Grounding with Google Search and the response contains
Search suggestions, you must display them in production applications. See
https://aistudio.google.com/docs/terms#grounding-with-google-search

Usage:
  python search_grounding.py demo                 # the two reference scenarios (live API)
  python search_grounding.py ask --query "..." [--local-answer "..."]
  python search_grounding.py test                 # offline unit tests, no API key needed
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import re
import sys
import time
import unittest
from dataclasses import asdict, dataclass, field
from datetime import date
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, TypeVar
from unittest import mock

logger = logging.getLogger("search_grounding")

DEFAULT_MODEL = "gemini-4-argon"
THINKING_LEVELS = ("low", "medium", "high")
# Gemini 4 Argon spends part of ``max_output_tokens`` on thinking. Google
# recommends at least 32,768 whenever the limit is set explicitly.
MIN_RECOMMENDED_MAX_OUTPUT_TOKENS = 32_768
RETRYABLE_HTTP_STATUS = frozenset({408, 429, 500, 502, 503, 504})
OFFSET_UNITS = ("bytes", "chars")

T = TypeVar("T")


class ConfigurationError(RuntimeError):
    """Missing credentials or dependencies, or an invalid setting."""


class GroundingError(RuntimeError):
    """A grounded answer could not be produced."""


class InteractionFailedError(RuntimeError):
    """The server returned status="failed". Google's guidance is to retry the request."""


# =============================================================================
# Configuration
# =============================================================================


@dataclass(frozen=True)
class RetryPolicy:
    """Exponential backoff with jitter. Applied to transient failures only."""

    max_attempts: int = 3
    initial_delay_s: float = 1.0
    backoff_factor: float = 2.0
    max_delay_s: float = 30.0


@dataclass(frozen=True)
class GroundingConfig:
    """Immutable engine configuration."""

    model_name: str = DEFAULT_MODEL
    # Argon's default. Evaluate "low" for latency-sensitive grounding traffic.
    thinking_level: str = "medium"
    max_output_tokens: int = MIN_RECOMMENDED_MAX_OUTPUT_TOKENS
    # Each request is single-turn and stateless, so opt out of server-side
    # interaction storage (this also avoids retaining user data). Set True to
    # inspect runs in the AI Studio logs.
    store: bool = False
    # Hard prompts can take minutes on Gemini 4 models; Google recommends
    # client timeouts of at least 15 minutes.
    request_timeout_s: float = 900.0
    # Mirrors the original reference implementation, which turned these
    # filters off. Review against your own policies; use () for API defaults.
    safety_settings: Tuple[Tuple[str, str], ...] = (
        ("hate_speech", "off"),
        ("dangerous_content", "off"),
        ("sexually_explicit", "off"),
        ("harassment", "off"),
    )
    # The SDK schema documents url_citation offsets as UTF-8 byte offsets (the
    # same convention as the original groundingSupports segments). Switch to
    # "chars" if markers land in the wrong place on non-ASCII answers.
    citation_offset_unit: str = "bytes"
    retry: RetryPolicy = field(default_factory=RetryPolicy)

    def __post_init__(self) -> None:
        if self.thinking_level not in THINKING_LEVELS:
            raise ValueError(
                f"thinking_level must be one of {THINKING_LEVELS}, got {self.thinking_level!r}"
            )
        if self.citation_offset_unit not in OFFSET_UNITS:
            raise ValueError(f"citation_offset_unit must be one of {OFFSET_UNITS}")
        if self.max_output_tokens < MIN_RECOMMENDED_MAX_OUTPUT_TOKENS:
            logger.warning(
                "max_output_tokens=%d is below the %d recommended for Gemini 4 Argon; "
                "thinking may consume the budget and truncate the answer.",
                self.max_output_tokens,
                MIN_RECOMMENDED_MAX_OUTPUT_TOKENS,
            )


# =============================================================================
# Infrastructure: client factory and retries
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
        raise ConfigurationError(
            "google-genai>=3.5.0 is required. Run: pip install -r requirements.txt"
        ) from exc
    return genai.Client(**client_kwargs)


def http_status_of(exc: BaseException) -> Optional[int]:
    """Best-effort HTTP status extraction across SDK error types.

    ``google.genai.errors.APIError`` exposes ``code``; the Interactions client
    errors expose ``status_code``; others carry a ``response``.
    """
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


def call_with_retries(
    fn: Callable[[], T],
    policy: RetryPolicy,
    *,
    description: str,
    sleep: Callable[[float], None] = time.sleep,
    rng: Callable[[], float] = random.random,
) -> T:
    """Call ``fn``. Retry transient errors with exponential backoff and jitter."""
    attempt = 0
    while True:
        attempt += 1
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - classified below
            if attempt >= policy.max_attempts or not is_transient_error(exc):
                raise
            delay = min(policy.max_delay_s, policy.initial_delay_s * policy.backoff_factor ** (attempt - 1))
            delay *= 0.5 + rng() / 2  # "equal jitter": uniform in [delay/2, delay)
            logger.warning(
                "%s failed (attempt %d/%d): %s. Retrying in %.2fs.",
                description, attempt, policy.max_attempts, exc, delay,
            )
            sleep(delay)


def _get(obj: Any, name: str, default: Any = None) -> Any:
    """Read a field from an SDK model (attribute) or a plain dict (key)."""
    if obj is None:
        return default
    value = obj.get(name) if isinstance(obj, Mapping) else getattr(obj, name, None)
    return default if value is None else value


# =============================================================================
# Markdown post-processing
# =============================================================================


class MarkdownProcessor:
    """Markdown parser layer."""

    _TITLE_RE = re.compile(r"^[ \t]*#[ \t]+(.+)$", re.MULTILINE)
    _FOLLOWUP_HEADING_RE = re.compile(r"^\s*##\s*Followup\s+Questions", re.IGNORECASE)
    _LIST_ITEM_RE = re.compile(r"^\s*[*\-]\s+(.+)$")

    @classmethod
    def extract_title(cls, markdown_text: str) -> Tuple[Optional[str], str]:
        """Extract the first Heading 1 (``# Title``) and remove it from the text."""
        if not markdown_text:
            return None, ""
        match = cls._TITLE_RE.search(markdown_text)
        if match:
            title = match.group(1).strip()
            remaining = (markdown_text[: match.start()] + markdown_text[match.end():]).strip()
            return title, remaining
        return None, markdown_text.strip()

    @classmethod
    def extract_followup_questions(cls, markdown_text: str) -> Tuple[Optional[List[str]], str]:
        """Pull the bullet list under ``## Followup Questions`` out of the text."""
        if not markdown_text:
            return None, ""
        questions: List[str] = []
        kept_lines: List[str] = []
        in_section = False
        for line in markdown_text.splitlines():
            stripped = line.strip()
            if cls._FOLLOWUP_HEADING_RE.match(stripped):
                in_section = True
                continue
            if in_section:
                if not stripped:
                    continue
                item = cls._LIST_ITEM_RE.match(line)
                if item:
                    questions.append(item.group(1).strip())
                    continue
                in_section = False  # any other line (e.g. the next heading) ends the section
            kept_lines.append(line)
        return (questions or None), "\n".join(kept_lines).strip()


# =============================================================================
# Response parsing: Interactions steps -> engine output
# =============================================================================


@dataclass(frozen=True)
class Source:
    number: int
    url: str
    title: str


def _snap_to_char_boundary(data: bytes, index: int) -> int:
    """Clamp ``index`` into ``data`` and move it back off any UTF-8 continuation byte."""
    index = max(0, min(index, len(data)))
    while 0 < index < len(data) and (data[index] & 0xC0) == 0x80:
        index -= 1
    return index


def final_text_blocks(steps: Sequence[Any]) -> List[Any]:
    """Return the text blocks that make up the model's final answer.

    Mirrors how the SDK derives ``Interaction.output_text``: the trailing run of
    text blocks in ``model_output`` steps after the last ``user_input`` (thought
    steps are skipped). Citation offsets therefore line up with exactly the text
    a user sees, and preamble such as "Let me search..." is excluded.
    """
    collected: List[Any] = []
    collecting = False
    for step in reversed(list(steps or [])):
        step_type = _get(step, "type")
        if step_type == "user_input":
            break
        if step_type == "thought":
            continue
        if step_type != "model_output":
            if collecting:
                break
            continue
        stop = False
        for item in reversed(list(_get(step, "content", []) or [])):
            if _get(item, "type") != "text":
                if collecting:
                    stop = True
                    break
                continue
            collecting = True
            collected.append(item)
        if stop:
            break
    collected.reverse()
    return collected


class GroundingResponseParser:
    """Converts an Interactions API response into the engine's output dict."""

    _TRAILING_MARKERS_RE = re.compile(r"\s*(?:\[\d+\])+\s*$")

    @staticmethod
    def convert_gcs_uri(uri: Optional[str]) -> Optional[str]:
        """Map ``gs://`` URIs (retrieval sources) to public storage endpoints."""
        if not uri:
            return None
        if uri.startswith("gs://"):
            return uri.replace("gs://", "https://storage.googleapis.com/", 1).replace(" ", "%20")
        return uri

    @staticmethod
    def safe_slice_bytes(text: str, start_byte: int, end_byte: int) -> str:
        """Slice ``text`` by UTF-8 byte offsets without splitting a character."""
        if not text:
            return ""
        data = text.encode("utf-8")
        start = _snap_to_char_boundary(data, start_byte)
        end = max(start, _snap_to_char_boundary(data, end_byte))
        return data[start:end].decode("utf-8")

    @classmethod
    def strip_markers(cls, text: str) -> str:
        """Remove trailing footnote markers, e.g. ``"Title [1][2]"`` -> ``"Title"``."""
        return cls._TRAILING_MARKERS_RE.sub("", text).strip()

    @staticmethod
    def _marker_position(text: str, data: bytes, annotation: Any, offset_unit: str) -> Optional[int]:
        """Byte position for a citation's marker, or None if it has no end offset."""
        end = _get(annotation, "end_index")
        if not isinstance(end, int):
            return None
        if offset_unit == "chars":
            end = len(text[: max(0, end)].encode("utf-8"))
        position = _snap_to_char_boundary(data, end)
        # Keep the marker on the cited line: a segment that ends with whitespace or a
        # newline (including full-width spaces such as U+3000) would otherwise push
        # "[n]" onto the next line, breaking headings, or leave it after the gap.
        while position > 0:
            previous = _snap_to_char_boundary(data, position - 1)  # start of the previous character
            if not data[previous:position].decode("utf-8").isspace():
                break
            position = previous
        return position

    @classmethod
    def _url_citations(cls, block: Any) -> List[Any]:
        """``url_citation`` annotations in reading order (positionless ones last)."""
        citations = [
            a for a in (_get(block, "annotations", []) or []) if _get(a, "type") == "url_citation"
        ]

        def key(annotation: Any) -> Tuple[float, float]:
            end, start = _get(annotation, "end_index"), _get(annotation, "start_index")
            return (
                end if isinstance(end, int) else float("inf"),
                start if isinstance(start, int) else float("inf"),
            )

        return sorted(citations, key=key)  # stable: ties keep API order

    @classmethod
    def collect_sources(cls, blocks: Sequence[Any]) -> Tuple[List[Source], Dict[str, int]]:
        """Deduplicate cited URLs and number them in order of first appearance."""
        numbers: Dict[str, int] = {}
        sources: List[Source] = []
        for block in blocks:
            for annotation in cls._url_citations(block):
                url = cls.convert_gcs_uri(_get(annotation, "url"))
                if not url or url in numbers:
                    continue
                numbers[url] = len(sources) + 1
                sources.append(Source(numbers[url], url, _get(annotation, "title") or f"Source {numbers[url]}"))
        return sources, numbers

    @classmethod
    def render_block(cls, block: Any, numbers: Mapping[str, int], offset_unit: str = "bytes") -> str:
        """Insert `` [n]`` footnote markers at each citation's end offset."""
        text = _get(block, "text", "") or ""
        data = text.encode("utf-8")
        markers: Dict[int, List[int]] = {}
        for annotation in cls._url_citations(block):
            number = numbers.get(cls.convert_gcs_uri(_get(annotation, "url")) or "")
            position = cls._marker_position(text, data, annotation, offset_unit)
            if number is None or position is None:
                continue
            bucket = markers.setdefault(position, [])
            if number not in bucket:
                bucket.append(number)

        parts: List[str] = []
        last = 0
        for position in sorted(markers):
            parts.append(data[last:position].decode("utf-8"))  # positions are char boundaries
            parts.append(" " + "".join(f"[{n}]" for n in markers[position]))
            last = position
        parts.append(data[last:].decode("utf-8"))
        return "".join(parts)

    @staticmethod
    def search_metadata(steps: Sequence[Any]) -> Tuple[List[str], List[str]]:
        """Return (search queries, Search-suggestion HTML snippets) from tool steps."""
        queries: List[str] = []
        suggestions: List[str] = []
        for step in steps:
            step_type = _get(step, "type")
            if step_type == "google_search_call":
                for query in _get(_get(step, "arguments"), "queries", []) or []:
                    if query and query not in queries:
                        queries.append(query)
            elif step_type == "google_search_result":
                results = _get(step, "result", []) or []
                if not isinstance(results, (list, tuple)):
                    results = [results]
                candidates = [_get(item, "search_suggestions") for item in results]
                candidates.append(_get(step, "search_suggestions"))  # tolerate a flattened shape
                suggestions.extend(html for html in candidates if html and html not in suggestions)
        return queries, suggestions

    @classmethod
    def parse_response(cls, interaction: Any, *, offset_unit: str = "bytes") -> Dict[str, Any]:
        """Map citations to footnotes, then extract the title and follow-up questions."""
        steps = list(_get(interaction, "steps", []) or [])
        keywords, suggestions = cls.search_metadata(steps)
        blocks = final_text_blocks(steps)
        if not blocks:
            logger.warning("No model_output text blocks found; falling back to output_text.")
            blocks = [{"type": "text", "text": _get(interaction, "output_text", "") or ""}]

        sources, numbers = cls.collect_sources(blocks)
        cited_markdown = "".join(cls.render_block(b, numbers, offset_unit) for b in blocks)
        followups, without_followups = MarkdownProcessor.extract_followup_questions(cited_markdown)
        title, body = MarkdownProcessor.extract_title(without_followups)
        return {
            "output_text": body,
            "title": cls.strip_markers(title) if title else None,
            "followup_questions": [cls.strip_markers(q) for q in followups or []],
            "results": [asdict(s) for s in sources],
            "keywords": keywords,
            "search_suggestions": suggestions,
        }


# =============================================================================
# Engine
# =============================================================================


class SearchGroundingEngine:
    """Orchestrates grounded queries with observability and retries."""

    def __init__(
        self,
        config: GroundingConfig,
        client: Any = None,
        *,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config
        self._client = client
        self._sleep = sleep

    @property
    def client(self) -> Any:
        if self._client is None:
            self._client = create_genai_client()
        return self._client

    def build_request(self, prompt: str) -> Dict[str, Any]:
        """Interactions request body. Note: no temperature/top_p/top_k (ignored by Argon)."""
        cfg = self.config
        request: Dict[str, Any] = {
            "model": cfg.model_name,
            "input": prompt,
            "tools": [{"type": "google_search"}],
            "generation_config": {
                "thinking_level": cfg.thinking_level,
                "max_output_tokens": cfg.max_output_tokens,
            },
            "store": cfg.store,
        }
        if cfg.safety_settings:
            request["safety_settings"] = [
                {"type": category, "threshold": threshold} for category, threshold in cfg.safety_settings
            ]
        return request

    def generate_with_grounding(
        self,
        user_query: str,
        local_answer: str,
        prompt_template: Optional[str] = None,
        *,
        today: Optional[date] = None,
    ) -> Dict[str, Any]:
        """Run one grounded query end to end and return the parsed result."""
        prompt = (prompt_template or PROMPT_TEMPLATE).format(
            USER_QUERY=user_query,
            LOCAL_ANSWER=local_answer,
            TODAY_DATE=(today or date.today()).isoformat(),
        )
        request = self.build_request(prompt)
        client = self.client  # resolve credentials before the first attempt (fail fast)
        state = {"attempts": 0, "latency": 0.0}

        def attempt() -> Any:
            state["attempts"] += 1
            logger.info(
                "Posting interaction [attempt %d/%d] model=%s thinking_level=%s",
                state["attempts"], self.config.retry.max_attempts,
                self.config.model_name, self.config.thinking_level,
            )
            started = time.monotonic()
            try:
                interaction = client.interactions.create(**request, timeout=self.config.request_timeout_s)
            finally:
                state["latency"] = time.monotonic() - started
            if _get(interaction, "status") == "failed":  # retryable, per Google's guidance
                raise InteractionFailedError(
                    f"Interaction {_get(interaction, 'id')} failed: {_get(interaction, 'error')}"
                )
            return interaction

        try:
            interaction = call_with_retries(
                attempt, self.config.retry, description="Grounded interaction", sleep=self._sleep
            )
        except Exception as exc:
            raise GroundingError(f"Grounding failed after {state['attempts']} attempt(s): {exc}") from exc

        interaction_id = _get(interaction, "id")
        status = _get(interaction, "status")
        if status == "cancelled":
            raise GroundingError(f"Interaction {interaction_id} was cancelled: {_get(interaction, 'error')}")
        if status not in (None, "completed"):
            logger.warning("Interaction %s finished with status=%s; the answer may be partial.", interaction_id, status)

        result = GroundingResponseParser.parse_response(
            interaction, offset_unit=self.config.citation_offset_unit
        )
        result["metadata"] = self._metadata(interaction, state["latency"], state["attempts"])
        logger.info(
            "Interaction succeeded. Latency: %.2fs | Total tokens: %s",
            state["latency"], result["metadata"]["total_tokens"],
        )
        return result

    def _metadata(self, interaction: Any, latency: float, attempts: int) -> Dict[str, Any]:
        usage = _get(interaction, "usage")
        counts = {
            "input_tokens": _get(usage, "total_input_tokens", 0),
            "output_tokens": _get(usage, "total_output_tokens", 0),
            "thought_tokens": _get(usage, "total_thought_tokens", 0),
            "tool_use_tokens": _get(usage, "total_tool_use_tokens", 0),
            "cached_tokens": _get(usage, "total_cached_tokens", 0),
        }
        total = _get(usage, "total_tokens")
        if total is None:
            total = sum(v for k, v in counts.items() if k != "cached_tokens")
        return {
            "interaction_id": _get(interaction, "id"),
            "status": _get(interaction, "status"),
            "model_version": _get(interaction, "model", self.config.model_name),
            "thinking_level": self.config.thinking_level,
            "latency_seconds": round(latency, 3),
            "attempts": attempts,
            **counts,
            "total_tokens": total,
        }


# =============================================================================
# Reference prompt and scenarios (unchanged from the original implementation)
# =============================================================================

PROMPT_TEMPLATE = """<role><!--Role information for generating responses-->
Name: AndesGPT
developer: OPPO Group
description: The AndesGPT is designed to answer all questions that need web search based on user's query and local answer.
</role>

<task><!--Description of the current task-->
You will receive a user's query, and a local answer based on local content;
Understand the query thoroughly and semantically and decide whether the query need a web search:
        - If not, just reply "No online content needed";
        - If so, you judge whether the query has enough information to search online:
                - If so, you search the answer online for the query;
                - If not, you revise the query with the local answer to make it complete, then search online.
Be bold and get to the the point, don't tell me what you are going to do, just do it and get the answer.
</task>

<userQuery><!--User question to be answered-->
{USER_QUERY}
</userQuery>

<localsearchQA><!--answer retrived locally-->
{LOCAL_ANSWER}
</localsearchQA>

<additionalInfo><!--Additional information-->
## Time-related

- Today's date is {TODAY_DATE},
</additionalInfo>

<style><!--Stylistic requirements for generating responses-->
Use markdown format for output;
- Use bold format to highlight key elements in the answer; each answer must include at least one bolded part;
- For any parallel elements, use unordered list format with line breaks, and bold each list item keyword;
- Use short sentences and unordered lists with line breaks as much as possible to clearly present the key points in the answer;
- Avoid using terms like "chunk," "reference," or "userQuery" in the answer;
- Limit the answer to no more than 6 sentences.
- Write a title in heading 1 for the current conversation based on the question and answer, not exceeding 20 characters;
- Include a "Followup Questions" heading 2 and a bullet list of followup questions at the end of the answer.
</style>

<commonConstraint><!--General constraints-->
All ordered/unordered lists must be formatted with line breaks after each item.
For any counting-related requests, such as "How many unfinished tasks do I have?", you should first list all relevant information that meets the requirements and then answer based on the listed information.
</commonConstraint>"""

DEMO_CASES: Tuple[Tuple[str, str, str], ...] = (
    (
        "Coldplay grounded query",
        "Based on the previously saved Coldplay concert tickets, output more online information about "
        "Coldplay: band introduction, Spotify playlist, and details of the next concert.",
        "Here’s your agenda for Coldplay concert  Location: Goyang Stadium at Goyang Sports Complex, "
        "Goyang-si, South Korea. Seat：15A、15B Date：May 1st source 1 source 2",
    ),
    (
        "Multi-byte Japanese travel guide and weather",
        "What is the weather today? I collected several Japanese tourist attractions yesterday. Please "
        "make me a three-day travel guide to Japan, including the collected attractions",
        "Based on your query, I found the following Japanese tourist attractions from memory: "
        "Arakurayama Sengen Park, Osaka Castle, and Shinjuku Gyoen.",
    ),
)


# =============================================================================
# CLI
# =============================================================================


def print_result(heading: str, result: Mapping[str, Any]) -> None:
    print(f"\n=== {heading}: PROCESSED OUTPUT ===")
    print(f"Parsed Title: {result['title']}")
    print("Parsed Followup Questions:")
    for question in result["followup_questions"]:
        print(f"  - {question}")
    print("\nGrounded Text Content:")
    print(result["output_text"])
    print("\n=== REFERENCED SOURCES ===")
    for src in result["results"]:
        print(f"[{src['number']}] {src['title']} -> {src['url']}")
    if result["keywords"]:
        print(f"\nSearch queries issued: {', '.join(result['keywords'])}")
    if result["search_suggestions"]:
        print(
            f"\nSearch suggestions: {len(result['search_suggestions'])} HTML widget(s) returned. "
            "Production UIs must render them (Grounding with Google Search terms); "
            "re-run with --json to get the HTML."
        )
    print("\n=== INSTRUMENTATION METADATA ===")
    print(json.dumps(result["metadata"], indent=2))


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Grounding engine reference implementation (Gemini 4 Argon + Google Search).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(__doc__ or "").partition("Usage:")[2],  # __doc__ is None under python -OO
    )
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--model", default=os.environ.get("GEMINI_MODEL", DEFAULT_MODEL))
    common.add_argument(
        "--thinking-level", choices=THINKING_LEVELS,
        default=os.environ.get("GEMINI_THINKING_LEVEL", "medium"),
    )
    common.add_argument("--json", action="store_true", help="Emit machine-readable JSON (includes suggestion HTML).")
    common.add_argument("--log-level", default="INFO", choices=("DEBUG", "INFO", "WARNING", "ERROR"))

    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", parents=[common], help="Run the reference scenarios against the live API.")
    demo.add_argument("--case", type=int, choices=range(1, len(DEMO_CASES) + 1), help="Run one scenario (1-based).")
    ask = sub.add_parser("ask", parents=[common], help="Ask an ad-hoc grounded question.")
    ask.add_argument("--query", required=True)
    ask.add_argument("--local-answer", default="", help="Locally retrieved context, if any.")
    sub.add_parser("test", help="Run the offline unit tests (no API key required).")
    return parser


def run_self_tests(verbosity: int = 2) -> int:
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=verbosity).run(suite)
    return 0 if result.wasSuccessful() else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.command == "test":
        return run_self_tests()

    logging.basicConfig(
        level=args.log_level,
        format="[%(asctime)s - %(levelname)s - %(name)s] %(message)s",
        stream=sys.stderr,  # keep stdout clean for --json
    )
    try:
        engine = SearchGroundingEngine(GroundingConfig(model_name=args.model, thinking_level=args.thinking_level))
        if args.command == "ask":
            cases = [("Ad-hoc query", args.query, args.local_answer)]
        else:
            cases = [DEMO_CASES[args.case - 1]] if args.case else list(DEMO_CASES)

        outputs: List[Dict[str, Any]] = []
        failures = 0
        for index, (name, query, local_answer) in enumerate(cases, start=1):
            try:
                result = engine.generate_with_grounding(query, local_answer)
            except GroundingError as err:
                failures += 1
                logger.error("Execution aborted on test case %d (%s): %s", index, name, err)
                continue
            except ConfigurationError:
                raise
            except Exception:  # noqa: BLE001 - unexpected; log with traceback, keep going like the original
                failures += 1
                logger.exception("Execution aborted on test case %d (%s)", index, name)
                continue
            if args.json:
                outputs.append({"case": name, **result})
            else:
                print_result(f"TEST CASE {index} ({name})", result)
        if args.json:
            print(json.dumps(outputs, ensure_ascii=False, indent=2))
        return 1 if failures else 0
    except (ConfigurationError, ValueError) as err:
        logger.error("Configuration error: %s", err)
        return 2
    except KeyboardInterrupt:
        return 130


# =============================================================================
# Offline unit tests (python search_grounding.py test)
# =============================================================================


class _HTTPError(Exception):
    """Stand-in for an SDK HTTP error."""

    def __init__(self, status: int) -> None:
        super().__init__(f"HTTP {status}")
        self.status_code = status


def _sample_interaction() -> Dict[str, Any]:
    text = (
        "# Coldplay Guide\n"
        "Coldplay is a **British rock band** formed in 1997.\n"
        "## Followup Questions\n"
        "- When is the next concert?\n"
        "- What are their top songs?"
    )
    sentence = "Coldplay is a **British rock band** formed in 1997."
    start = text.index(sentence)  # ASCII, so character offsets equal byte offsets
    return {
        "id": "int_123",
        "status": "completed",
        "model": "gemini-4-argon",
        "steps": [
            {"type": "user_input", "content": [{"type": "text", "text": "prompt"}]},
            {"type": "thought", "signature": "sig"},
            {"type": "model_output", "content": [{"type": "text", "text": "Let me search."}]},
            {"type": "google_search_call", "arguments": {"queries": ["Coldplay band", "Coldplay tour 2026"]}},
            {"type": "google_search_result", "call_id": "s1", "result": [{"search_suggestions": "<div>chips</div>"}]},
            {
                "type": "model_output",
                "content": [{
                    "type": "text",
                    "text": text,
                    "annotations": [{
                        "type": "url_citation",
                        "url": "https://en.wikipedia.org/wiki/Coldplay",
                        "title": "wikipedia.org",
                        "start_index": start,
                        "end_index": start + len(sentence),
                    }],
                }],
            },
        ],
        "usage": {
            "total_input_tokens": 1200,
            "total_output_tokens": 150,
            "total_thought_tokens": 300,
            "total_tool_use_tokens": 400,
            "total_tokens": 2050,
        },
    }


def _block(text: str, *annotations: Dict[str, Any]) -> Dict[str, Any]:
    return {"type": "text", "text": text, "annotations": list(annotations)}


def _cite(url: str, start: Optional[int], end: Optional[int], title: Optional[str] = None) -> Dict[str, Any]:
    return {"type": "url_citation", "url": url, "title": title, "start_index": start, "end_index": end}


class TestMarkdownProcessor(unittest.TestCase):
    def test_extract_title_valid(self):
        title, modified = MarkdownProcessor.extract_title("# Standard Title\nThis is some body content.")
        self.assertEqual(title, "Standard Title")
        self.assertEqual(modified, "This is some body content.")

    def test_extract_title_missing(self):
        title, modified = MarkdownProcessor.extract_title("This is some body content without H1 header.")
        self.assertIsNone(title)
        self.assertEqual(modified, "This is some body content without H1 header.")

    def test_extract_title_ignores_h2(self):
        title, _ = MarkdownProcessor.extract_title("## Not a title\nBody")
        self.assertIsNone(title)

    def test_extract_followup_questions_valid(self):
        text = "Body text.\n## Followup Questions\n- Is this an API?\n* Can I scale this?\n## Next Heading"
        questions, modified = MarkdownProcessor.extract_followup_questions(text)
        self.assertEqual(questions, ["Is this an API?", "Can I scale this?"])
        self.assertEqual(modified, "Body text.\n## Next Heading")

    def test_extract_followup_questions_absent(self):
        questions, modified = MarkdownProcessor.extract_followup_questions("Just a body.")
        self.assertIsNone(questions)
        self.assertEqual(modified, "Just a body.")


class TestByteOffsets(unittest.TestCase):
    def test_safe_slice_bytes_multibyte(self):
        text = "新宿御苑 is in Tokyo"  # each kanji is 3 bytes in UTF-8
        self.assertEqual(GroundingResponseParser.safe_slice_bytes(text, 0, 6), "新宿")
        # Slicing through the middle of a character must not crash or corrupt it.
        self.assertEqual(GroundingResponseParser.safe_slice_bytes(text, 0, 5), "新")

    def test_snap_to_char_boundary(self):
        data = "新宿".encode("utf-8")
        self.assertEqual(_snap_to_char_boundary(data, 4), 3)
        self.assertEqual(_snap_to_char_boundary(data, 99), len(data))
        self.assertEqual(_snap_to_char_boundary(data, -5), 0)


class TestCitationRendering(unittest.TestCase):
    P = GroundingResponseParser

    def test_ascii_markers_numbered_in_reading_order(self):
        text = "Spain won Euro 2024. It was their fourth title."
        block = _block(text, _cite("https://b", 21, 47, "b.com"), _cite("https://a", 0, 20, "a.com"))
        sources, numbers = self.P.collect_sources([block])
        self.assertEqual([s.url for s in sources], ["https://a", "https://b"])
        self.assertEqual(
            self.P.render_block(block, numbers),
            "Spain won Euro 2024. [1] It was their fourth title. [2]",
        )

    def test_multibyte_byte_offsets(self):
        first, second = "新宿御苑は東京にあります。", "大阪城は大阪にあります。"
        end1 = len(first.encode("utf-8"))
        end2 = end1 + len(second.encode("utf-8"))
        block = _block(first + second, _cite("https://a", 0, end1), _cite("https://b", end1, end2))
        _, numbers = self.P.collect_sources([block])
        self.assertEqual(self.P.render_block(block, numbers), f"{first} [1]{second} [2]")

    def test_offset_inside_multibyte_char_is_snapped(self):
        block = _block("新宿 rocks", _cite("https://a", 0, 4))  # byte 4 is inside 宿
        _, numbers = self.P.collect_sources([block])
        self.assertEqual(self.P.render_block(block, numbers), "新 [1]宿 rocks")

    def test_char_offset_unit(self):
        block = _block("新宿御苑。Tokyo.", _cite("https://a", 0, 5))  # 5 characters
        _, numbers = self.P.collect_sources([block])
        self.assertEqual(self.P.render_block(block, numbers, offset_unit="chars"), "新宿御苑。 [1]Tokyo.")

    def test_marker_skips_full_width_whitespace(self):
        text = "新宿御苑です。\u3000次の文。"
        block = _block(text, _cite("https://a", 0, len("新宿御苑です。\u3000".encode("utf-8"))))
        _, numbers = self.P.collect_sources([block])
        self.assertEqual(self.P.render_block(block, numbers), "新宿御苑です。 [1]\u3000次の文。")

    def test_shared_end_index_and_duplicate_urls(self):
        block = _block(
            "Fact one. Fact two.",
            _cite("https://a", 0, 9), _cite("https://b", 0, 9), _cite("https://a", 10, 19),
        )
        sources, numbers = self.P.collect_sources([block])
        self.assertEqual(len(sources), 2)
        self.assertEqual(self.P.render_block(block, numbers), "Fact one. [1][2] Fact two. [1]")

    def test_out_of_range_and_positionless_citations(self):
        block = _block("Short.", _cite("https://a", 0, 999), _cite("https://b", None, None))
        sources, numbers = self.P.collect_sources([block])
        self.assertEqual([s.url for s in sources], ["https://a", "https://b"])  # still listed
        self.assertEqual(self.P.render_block(block, numbers), "Short. [1]")

    def test_gcs_uri_conversion(self):
        self.assertEqual(
            self.P.convert_gcs_uri("gs://bucket/my file.pdf"),
            "https://storage.googleapis.com/bucket/my%20file.pdf",
        )


class TestResponseParser(unittest.TestCase):
    def test_parse_full_interaction(self):
        parsed = GroundingResponseParser.parse_response(_sample_interaction())
        self.assertEqual(parsed["title"], "Coldplay Guide")
        self.assertEqual(parsed["followup_questions"], ["When is the next concert?", "What are their top songs?"])
        self.assertEqual(parsed["output_text"], "Coldplay is a **British rock band** formed in 1997. [1]")
        self.assertEqual(parsed["keywords"], ["Coldplay band", "Coldplay tour 2026"])
        self.assertEqual(
            parsed["results"],
            [{"number": 1, "url": "https://en.wikipedia.org/wiki/Coldplay", "title": "wikipedia.org"}],
        )
        self.assertEqual(parsed["search_suggestions"], ["<div>chips</div>"])
        self.assertNotIn("Let me search", parsed["output_text"])

    def test_marker_never_lands_on_the_next_line(self):
        # A segment whose end offset includes the trailing newline must not push the
        # marker in front of the next heading (which would hide the follow-ups).
        text = "Body sentence.\n## Followup Questions\n- Q1?"
        interaction = {"steps": [{"type": "model_output", "content": [
            _block(text, _cite("https://a", 0, len("Body sentence.\n")))]}]}
        parsed = GroundingResponseParser.parse_response(interaction)
        self.assertEqual(parsed["output_text"], "Body sentence. [1]")
        self.assertEqual(parsed["followup_questions"], ["Q1?"])

    def test_markers_stripped_from_title_and_followups(self):
        text = "# Title Here\nBody.\n## Followup Questions\n- Next question?"
        interaction = {"steps": [{"type": "model_output", "content": [_block(
            text, _cite("https://a", 0, len("# Title Here")), _cite("https://b", len(text) - 14, len(text)),
        )]}]}
        parsed = GroundingResponseParser.parse_response(interaction)
        self.assertEqual(parsed["title"], "Title Here")
        self.assertEqual(parsed["followup_questions"], ["Next question?"])

    def test_missing_steps_falls_back_to_output_text(self):
        with self.assertLogs("search_grounding", level="WARNING"):
            parsed = GroundingResponseParser.parse_response({"output_text": "# T\nplain answer", "steps": []})
        self.assertEqual((parsed["title"], parsed["output_text"], parsed["results"]), ("T", "plain answer", []))

    def test_sdk_style_attribute_objects(self):
        ns = SimpleNamespace
        interaction = ns(steps=[ns(type="model_output", content=[ns(
            type="text", text="Hello world.",
            annotations=[ns(type="url_citation", url="https://a", title="A", start_index=0, end_index=12)],
        )])])
        self.assertEqual(GroundingResponseParser.parse_response(interaction)["output_text"], "Hello world. [1]")


class TestRetries(unittest.TestCase):
    def test_transient_error_is_retried_with_backoff(self):
        calls: List[int] = []
        sleeps: List[float] = []

        def fn() -> str:
            calls.append(1)
            if len(calls) < 3:
                raise _HTTPError(429)
            return "ok"

        with self.assertLogs("search_grounding", level="WARNING") as logs:
            result = call_with_retries(
                fn, RetryPolicy(max_attempts=3, initial_delay_s=1.0), description="t",
                sleep=sleeps.append, rng=lambda: 0.0,
            )
        self.assertEqual((result, len(calls), sleeps), ("ok", 3, [0.5, 1.0]))
        self.assertEqual(len(logs.records), 2)

    def test_non_transient_error_is_not_retried(self):
        calls: List[int] = []

        def fn() -> None:
            calls.append(1)
            raise _HTTPError(400)

        with self.assertRaises(_HTTPError):
            call_with_retries(fn, RetryPolicy(), description="t", sleep=lambda _: None)
        self.assertEqual(len(calls), 1)

    def test_status_extraction_across_error_shapes(self):
        class Legacy(Exception):
            code = 503

        class Wrapped(Exception):
            raw_response = SimpleNamespace(status_code=504)

        self.assertTrue(is_transient_error(Legacy()))
        self.assertTrue(is_transient_error(Wrapped()))
        self.assertTrue(is_transient_error(TimeoutError()))
        self.assertFalse(is_transient_error(ValueError("bad")))

    def test_sdk_connection_errors_without_status_are_transient(self):
        # Shapes of google-genai's Interactions errors: no HTTP status attribute.
        APIConnectionError = type("APIConnectionError", (Exception,), {})
        NoResponseError = type("NoResponseError", (Exception,), {})
        self.assertTrue(is_transient_error(APIConnectionError("reset")))
        self.assertTrue(is_transient_error(NoResponseError("no response")))
        wrapped = RuntimeError("wrapper")
        wrapped.__cause__ = NoResponseError()
        self.assertTrue(is_transient_error(wrapped))  # follows the cause chain
        rejected = _HTTPError(400)
        rejected.__cause__ = NoResponseError()
        self.assertFalse(is_transient_error(rejected))  # an explicit status wins

    def test_bug_raised_while_handling_a_transient_error_is_not_retried(self):
        try:
            try:
                raise _HTTPError(503)
            except _HTTPError:
                raise KeyError("bug in a handler")  # implicit __context__, not an explicit cause
        except KeyError as bug:
            self.assertFalse(is_transient_error(bug))


class _FakeInteractions:
    def __init__(self, outcomes: Sequence[Any]) -> None:
        self.outcomes = list(outcomes)
        self.requests: List[Dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.requests.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class TestEngine(unittest.TestCase):
    def _engine(self, outcomes: Sequence[Any], **config: Any) -> Tuple[SearchGroundingEngine, _FakeInteractions]:
        fake = _FakeInteractions(outcomes)
        engine = SearchGroundingEngine(
            GroundingConfig(**config), client=SimpleNamespace(interactions=fake), sleep=lambda _: None
        )
        return engine, fake

    def test_request_follows_argon_guidance(self):
        engine, fake = self._engine([_sample_interaction()])
        result = engine.generate_with_grounding("q", "local", today=date(2026, 12, 3))
        request = fake.requests[0]
        self.assertEqual(request["model"], "gemini-4-argon")
        self.assertEqual(request["tools"], [{"type": "google_search"}])
        self.assertEqual(request["generation_config"], {"thinking_level": "medium", "max_output_tokens": 32768})
        self.assertIs(request["store"], False)
        self.assertEqual(request["timeout"], 900.0)
        self.assertIn("Today's date is 2026-12-03", request["input"])
        self.assertEqual(request["safety_settings"][0], {"type": "hate_speech", "threshold": "off"})
        for legacy in ("temperature", "top_p", "top_k"):
            self.assertNotIn(legacy, request)
            self.assertNotIn(legacy, request["generation_config"])
        metadata = result["metadata"]
        self.assertEqual((metadata["input_tokens"], metadata["total_tokens"], metadata["attempts"]), (1200, 2050, 1))
        self.assertEqual(metadata["model_version"], "gemini-4-argon")

    def test_empty_safety_settings_uses_api_defaults(self):
        engine, _ = self._engine([], safety_settings=())
        self.assertNotIn("safety_settings", engine.build_request("p"))

    def test_retries_transient_failure_then_succeeds(self):
        engine, fake = self._engine([_HTTPError(503), _sample_interaction()])
        with self.assertLogs("search_grounding", level="WARNING"):
            self.assertEqual(engine.generate_with_grounding("q", "a")["metadata"]["attempts"], 2)
        self.assertEqual(len(fake.requests), 2)

    def test_exhausted_retries_raise_grounding_error(self):
        engine, fake = self._engine([_HTTPError(503)] * 3)
        with self.assertLogs("search_grounding", level="WARNING"), self.assertRaises(GroundingError):
            engine.generate_with_grounding("q", "a")
        self.assertEqual(len(fake.requests), 3)

    def test_configuration_error_surfaces_before_any_request(self):
        engine = SearchGroundingEngine(GroundingConfig())
        with mock.patch.dict(os.environ, {}, clear=True), self.assertRaises(ConfigurationError):
            engine.generate_with_grounding("q", "a")

    def test_failed_interaction_is_retried_then_succeeds(self):
        failed = {"id": "x", "status": "failed", "error": {"message": "boom"}, "steps": []}
        engine, fake = self._engine([failed, _sample_interaction()])
        with self.assertLogs("search_grounding", level="WARNING"):
            self.assertEqual(engine.generate_with_grounding("q", "a")["metadata"]["attempts"], 2)

    def test_persistently_failed_interaction_raises(self):
        failed = {"id": "x", "status": "failed", "error": {"message": "boom"}, "steps": []}
        engine, fake = self._engine([failed] * 3)
        with self.assertLogs("search_grounding", level="WARNING"), self.assertRaises(GroundingError):
            engine.generate_with_grounding("q", "a")
        self.assertEqual(len(fake.requests), 3)

    def test_cancelled_interaction_is_not_retried(self):
        engine, fake = self._engine([{"id": "x", "status": "cancelled", "steps": []}])
        with self.assertRaises(GroundingError):
            engine.generate_with_grounding("q", "a")
        self.assertEqual(len(fake.requests), 1)


class TestConfiguration(unittest.TestCase):
    def test_invalid_thinking_level_rejected(self):
        with self.assertRaises(ValueError):
            GroundingConfig(thinking_level="minimal")  # not supported on Gemini 4 Argon

    def test_low_output_budget_warns(self):
        with self.assertLogs("search_grounding", level="WARNING"):
            GroundingConfig(max_output_tokens=8192)

    def test_enterprise_backend_requires_project(self):
        with mock.patch.dict(os.environ, {"GEMINI_BACKEND": "enterprise"}, clear=True):
            with self.assertRaises(ConfigurationError):
                create_genai_client()

    def test_developer_backend_requires_api_key(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ConfigurationError):
                create_genai_client()

    def test_unknown_backend_rejected(self):
        with mock.patch.dict(os.environ, {"GEMINI_BACKEND": "vertex"}, clear=True):
            with self.assertRaises(ConfigurationError):
                create_genai_client()


if __name__ == "__main__":
    sys.exit(main())
