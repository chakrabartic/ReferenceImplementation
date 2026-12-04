#!/usr/bin/env python3
"""Reference implementation: how to analyze an entire codebase with Gemini 4 Argon.

It uses the 1M-token unified context window of ``gemini-4-argon`` to analyze,
classify and summarize a whole repository within a single prompt: summaries,
onboarding guides, bug hunting, bug fixes, a feature request implemented via
function calling + the GitHub API, troubleshooting / reliability / security
reviews, a quiz, a tutorial, and a changelog from the latest git diff.

Cost and latency note: the large, static codebase context is placed at the
*start* of every prompt and the question at the end, so consecutive questions
share an identical prefix and benefit from Gemini 4 Argon's implicit caching
(enabled by default for prompts of 4,096+ tokens; cached input tokens are
discounted). Explicit context caching is not supported on Gemini 4 Argon.

Docs: https://aistudio.google.com/docs/whats-new-gemini-4-argon

Usage:
  python code_analysis.py run                         # all tasks on the default repository
  python code_analysis.py run --tasks summary,bugs --output-dir analysis_output
  python code_analysis.py ask "Where is the cart persisted?"
  python code_analysis.py tasks                       # list the available tasks
  python code_analysis.py test                        # offline unit tests, no API key needed
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence, TextIO, Tuple, TypeVar
from unittest import mock

logger = logging.getLogger("code_analysis")

DEFAULT_MODEL = "gemini-4-argon"
THINKING_LEVELS = ("low", "medium", "high")
DEFAULT_REPO_URL = "https://github.com/GoogleCloudPlatform/microservices-demo"
FEATURE_REQUEST_URL = "https://github.com/GoogleCloudPlatform/microservices-demo/issues/2205"
RETRYABLE_HTTP_STATUS = frozenset({408, 429, 500, 502, 503, 504})
SYSTEM_INSTRUCTION = (
    "You are a coding expert. "
    "Your mission is to answer all code related questions with given context and instructions."
)

T = TypeVar("T")


class ConfigurationError(RuntimeError):
    """Missing credentials, dependencies or tools, or an unsafe/invalid setting."""


class AnalysisError(RuntimeError):
    """A model request failed or returned an unusable result."""


class InteractionFailedError(AnalysisError):
    """The server returned status="failed". Google's guidance is to retry the request."""


# =============================================================================
# Configuration
# =============================================================================


@dataclass(frozen=True)
class RetryPolicy:
    """Exponential backoff with jitter. Applied to transient failures only."""

    max_attempts: int = 3
    initial_delay_s: float = 2.0
    backoff_factor: float = 2.0
    max_delay_s: float = 60.0


@dataclass(frozen=True)
class AnalyzerConfig:
    model_name: str = DEFAULT_MODEL
    thinking_level: str = "medium"  # Argon's default; use "high" for the hardest bug hunts
    # Gemini 4 Argon's default output cap. Input, thinking and output share one
    # 1,048,576-token window, which is why the context budget below leaves headroom.
    max_output_tokens: int = 65_536
    # Questions are independent and stateless; opt out of server-side storage
    # so proprietary source code is not retained.
    store: bool = False
    # Hard prompts over large contexts can take several minutes.
    request_timeout_s: float = 900.0
    # ~3 characters per token (conservative for code and lockfiles) => ~800K tokens,
    # leaving room for thinking + output in the shared 1M window. The index counts too.
    max_context_chars: int = 2_400_000
    max_file_bytes: int = 1_000_000
    max_diff_chars: int = 200_000
    retry: RetryPolicy = field(default_factory=RetryPolicy)

    def __post_init__(self) -> None:
        if self.thinking_level not in THINKING_LEVELS:
            raise ValueError(f"thinking_level must be one of {THINKING_LEVELS}, got {self.thinking_level!r}")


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
    """Best-effort HTTP status extraction across SDK error types."""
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
    is_retryable: Callable[[BaseException], bool] = is_transient_error,
    sleep: Callable[[float], None] = time.sleep,
    rng: Callable[[], float] = random.random,
) -> T:
    """Call ``fn``; retry retryable errors with exponential backoff and jitter."""
    attempt = 0
    while True:
        attempt += 1
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - classified below
            if attempt >= policy.max_attempts or not is_retryable(exc):
                raise
            delay = min(policy.max_delay_s, policy.initial_delay_s * policy.backoff_factor ** (attempt - 1))
            delay *= 0.5 + rng() / 2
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


def usage_summary(usage: Any) -> Dict[str, int]:
    return {
        "input_tokens": _get(usage, "total_input_tokens", 0),
        "cached_tokens": _get(usage, "total_cached_tokens", 0),
        "output_tokens": _get(usage, "total_output_tokens", 0),
        "thought_tokens": _get(usage, "total_thought_tokens", 0),
        "total_tokens": _get(usage, "total_tokens", 0),
    }


def add_usage(a: Mapping[str, int], b: Mapping[str, int]) -> Dict[str, int]:
    return {key: a.get(key, 0) + b.get(key, 0) for key in a}


# =============================================================================
# Codebase acquisition and extraction
# =============================================================================


class HeuristicClassifier:
    """Dependency-free text detection: no NUL bytes and valid UTF-8."""

    name = "heuristic"

    def is_text(self, path: Path) -> bool:
        with open(path, "rb") as handle:
            chunk = handle.read(8192)
        if b"\x00" in chunk:
            return False
        try:
            chunk.decode("utf-8")
            return True
        except UnicodeDecodeError as err:
            return err.start >= len(chunk) - 3  # multi-byte character cut by the chunk boundary


class MagikaClassifier:
    """Google's Magika content-type detection, as used by the original implementation."""

    name = "magika"

    def __init__(self) -> None:
        from magika import Magika  # optional dependency

        self._magika = Magika()
        self._fallback = HeuristicClassifier()

    def is_text(self, path: Path) -> bool:
        try:
            return self._magika.identify_path(path).output.group in ("text", "code")
        except Exception as err:  # noqa: BLE001 - per-file detection failure
            logger.debug("Magika failed on %s (%s); using heuristic.", path, err)
            return self._fallback.is_text(path)


def default_classifier() -> Any:
    try:
        return MagikaClassifier()
    except ImportError:
        logger.info("magika is not installed; using the built-in text heuristic.")
        return HeuristicClassifier()


@dataclass
class ExtractionStats:
    files_indexed: int = 0
    files_included: int = 0
    skipped_binary: int = 0
    skipped_large: int = 0
    skipped_budget: int = 0
    skipped_symlinks: int = 0
    context_chars: int = 0


class CodebaseManager:
    """Manages the lifecycle and extraction of a Git repository for AI analysis."""

    # Written inside .git/ after cloning. Only clones carrying it may ever be deleted.
    MANAGED_MARKER = "code_analysis.managed"

    def __init__(
        self,
        repo_url: str,
        repo_dir: Path,
        *,
        clone_depth: int = 2,
        classifier: Any = None,
        max_file_bytes: int = AnalyzerConfig.max_file_bytes,
        max_context_chars: int = AnalyzerConfig.max_context_chars,
    ) -> None:
        self.repo_url = repo_url
        self.repo_dir = Path(repo_dir)
        self.clone_depth = clone_depth
        self.classifier = classifier or default_classifier()
        self.max_file_bytes = max_file_bytes
        self.max_context_chars = max_context_chars

    @staticmethod
    def _git(*args: str, cwd: Optional[Path] = None, check: bool = True) -> str:
        try:
            completed = subprocess.run(
                ["git", *args], cwd=cwd, check=check, capture_output=True, text=True
            )
        except FileNotFoundError as exc:
            raise ConfigurationError("The git CLI is required (https://git-scm.com/downloads).") from exc
        except subprocess.CalledProcessError as exc:
            raise AnalysisError(f"git {' '.join(args)} failed: {exc.stderr.strip()}") from exc
        return completed.stdout.strip()

    def prepare(self, force_reclone: bool = False) -> None:
        """Clone the repository, reusing an existing clone of the same origin.

        Only clones created by this tool (marked inside ``.git/``) are ever
        deleted, and only with ``force_reclone``. A non-git directory or a
        working tree you created yourself is never touched.
        """
        git_dir = self.repo_dir / ".git"
        if git_dir.exists():
            origin = self._git("config", "--get", "remote.origin.url", cwd=self.repo_dir, check=False)
            if origin == self.repo_url and not force_reclone:
                logger.info("Reusing existing clone at %s", self.repo_dir)
                return
            if not force_reclone:
                raise ConfigurationError(
                    f"{self.repo_dir} is a clone of {origin or 'an unknown origin'}, not {self.repo_url}. "
                    "Use --force-reclone or choose a different --repo-dir."
                )
            if not (git_dir / self.MANAGED_MARKER).is_file():
                raise ConfigurationError(
                    f"Refusing to delete {self.repo_dir}: it was not created by this tool. "
                    "Remove it yourself or choose a different --repo-dir."
                )
            logger.info("Removing existing clone at %s", self.repo_dir)
            shutil.rmtree(self.repo_dir)
        elif self.repo_dir.exists() and any(self.repo_dir.iterdir()):
            raise ConfigurationError(f"{self.repo_dir} exists, is not empty, and is not a git clone; refusing to use it.")

        self.repo_dir.parent.mkdir(parents=True, exist_ok=True)
        depth_args = ["--depth", str(self.clone_depth)] if self.clone_depth > 0 else []
        logger.info("Cloning %s into %s ...", self.repo_url, self.repo_dir)
        # "--" stops a URL that starts with "-" from being parsed as a git option.
        self._git("clone", *depth_args, "--", self.repo_url, str(self.repo_dir))
        (git_dir / self.MANAGED_MARKER).write_text(
            "Created by code_analysis.py; --force-reclone may delete this clone.\n", encoding="utf-8"
        )
        logger.info("Cloning complete.")

    def extract_code(self) -> Tuple[str, str, ExtractionStats]:
        """Return (file index, concatenated text files, stats).

        Files are visited in sorted order so the prompt is byte-for-byte stable
        across runs (a prerequisite for implicit cache hits). Symlinks are
        skipped so nothing outside the repository can leak into the prompt.
        The file index counts toward ``max_context_chars``.
        """
        stats = ExtractionStats()
        paths: List[Tuple[Path, str]] = []
        for root, dirs, files in os.walk(self.repo_dir):
            dirs[:] = sorted(d for d in dirs if d != ".git")
            for name in sorted(files):
                path = Path(root) / name
                if path.is_symlink():
                    stats.skipped_symlinks += 1
                    continue
                paths.append((path, path.relative_to(self.repo_dir).as_posix()))
        index = "\n".join(rel_path for _, rel_path in paths)
        stats.files_indexed = len(paths)
        stats.context_chars = len(index)

        blocks: List[str] = []
        for path, rel_path in paths:
            try:
                if path.stat().st_size > self.max_file_bytes:
                    stats.skipped_large += 1
                    continue
                if not self.classifier.is_text(path):
                    stats.skipped_binary += 1
                    continue
                content = path.read_text(encoding="utf-8", errors="replace")
            except OSError as err:
                logger.warning("Failed to process %s: %s", rel_path, err)
                continue
            block = f"----- File: {rel_path} -----\n{content}\n-------------------------\n"
            if stats.context_chars + len(block) > self.max_context_chars:
                stats.skipped_budget += 1
                continue
            blocks.append(block)
            stats.files_included += 1
            stats.context_chars += len(block)
        if stats.skipped_budget:
            logger.warning(
                "Context budget (%d chars) reached: %d file(s) were left out of the prompt.",
                self.max_context_chars, stats.skipped_budget,
            )
        return index, "\n".join(blocks), stats

    def latest_diff(self) -> Optional[str]:
        """Diff of the latest commit against its parent (older -> newer)."""
        parent = self._git("rev-parse", "--verify", "--quiet", "HEAD~1", cwd=self.repo_dir, check=False)
        if not parent:
            return None
        return self._git("diff", "HEAD~1", "HEAD", cwd=self.repo_dir)


# =============================================================================
# GitHub helper (feature-request task)
# =============================================================================


class IssueRef(NamedTuple):
    owner: str
    repo: str
    issue_number: str


_OWNER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9-]{0,38}$")
_REPO_RE = re.compile(r"^[A-Za-z0-9._-]{1,100}$")
_ISSUE_RE = re.compile(r"^\d{1,10}$")
_ISSUE_URL_RE = re.compile(r"^https?://github\.com/([^/\s]+)/([^/\s]+)/issues/(\d+)")


def validate_issue_args(arguments: Mapping[str, Any]) -> Optional[IssueRef]:
    """Validate model-produced arguments before they are used to build a URL."""
    owner = str(arguments.get("owner", "")).strip()
    repo = str(arguments.get("repo", "")).strip()
    issue = str(arguments.get("issue_number", "")).strip().lstrip("#")
    if (_OWNER_RE.fullmatch(owner) and _REPO_RE.fullmatch(repo) and repo not in (".", "..")
            and _ISSUE_RE.fullmatch(issue)):
        return IssueRef(owner, repo, issue)
    return None


def parse_issue_url(url: str) -> Optional[IssueRef]:
    match = _ISSUE_URL_RE.match(url.strip())
    if not match:
        return None
    return validate_issue_args({"owner": match[1], "repo": match[2], "issue_number": match[3]})


def fetch_issue_body(ref: IssueRef, *, token: Optional[str] = None, timeout_s: float = 30.0) -> Optional[str]:
    """Fetch a GitHub issue body; returns None on failure."""
    url = f"https://api.github.com/repos/{ref.owner}/{ref.repo}/issues/{ref.issue_number}"
    request = urllib.request.Request(url, headers={
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "gemini-code-analysis-reference",
    })
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            return json.load(response).get("body") or ""
    except (urllib.error.URLError, TimeoutError, ValueError) as err:
        logger.error("Error fetching issue %s: %s", ref.issue_number, err)
        return None


EXTRACT_ISSUE_TOOL: Dict[str, Any] = {
    "type": "function",
    "name": "extract_details_from_url",
    "description": "Extracts owner, repository name, and issue number details from a GitHub issue URL",
    "parameters": {
        "type": "object",
        "properties": {
            "owner": {"type": "string", "description": "The owner of the GitHub repository."},
            "repo": {"type": "string", "description": "The name of the GitHub repository."},
            "issue_number": {"type": "string", "description": "The issue number to fetch the body of."},
        },
        "required": ["owner", "repo", "issue_number"],
    },
}


# =============================================================================
# Gemini analyzer
# =============================================================================


@dataclass
class AnalysisResult:
    question: str
    text: str
    latency_s: float
    usage: Dict[str, int]
    interaction_id: Optional[str] = None


@dataclass(frozen=True)
class FunctionCall:
    name: str
    arguments: Dict[str, Any]


class _StreamInterrupted(AnalysisError):
    """A stream failed after output was already shown; retrying would duplicate it."""


class GeminiCodeAnalyzer:
    """Encapsulates Gemini 4 Argon interactions for whole-codebase analysis."""

    def __init__(
        self,
        config: AnalyzerConfig,
        code_index: str,
        code_text: str,
        client: Any = None,
        *,
        out: TextIO = sys.stdout,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config
        self._client = client
        self._out = out
        self._sleep = sleep
        # Static prefix shared by every question => implicit cache hits.
        self._context = (
            "Context:\n"
            "- The entire codebase is provided below.\n"
            f"- Here is an index of all of the files in the codebase:\n\n{code_index}\n\n"
            "- Then each of the files is concatenated together. You will find all of the code you need:\n\n"
            f"{code_text}\n\n"
        )

    @property
    def client(self) -> Any:
        if self._client is None:
            self._client = create_genai_client()
        return self._client

    def build_input(self, question: str, add_context: bool = True) -> str:
        if not add_context:
            return question
        return f"{self._context}Question: {question}\n\nAnswer:\n"

    def _request(
        self,
        model_input: str,
        *,
        tools: Sequence[Mapping[str, Any]] = (),
        thinking_level: Optional[str] = None,
        **generation_overrides: Any,
    ) -> Dict[str, Any]:
        request: Dict[str, Any] = {
            "model": self.config.model_name,
            "input": model_input,
            "system_instruction": SYSTEM_INSTRUCTION,
            "generation_config": {
                "thinking_level": thinking_level or self.config.thinking_level,
                "max_output_tokens": self.config.max_output_tokens,
                **generation_overrides,
            },
            "store": self.config.store,
        }
        if tools:
            request["tools"] = [dict(t) for t in tools]
        return request

    def ask(
        self,
        question: str,
        *,
        stream: bool = True,
        add_context: bool = True,
        tools: Sequence[Mapping[str, Any]] = (),
    ) -> AnalysisResult:
        """Ask one question and print the answer (streamed when ``stream``)."""
        request = self._request(self.build_input(question, add_context), tools=tools)
        client = self.client
        started = time.monotonic()
        if stream:
            text, usage, interaction_id = call_with_retries(
                lambda: self._stream_once(client, request),
                self.config.retry,
                description="Streaming interaction",
                is_retryable=lambda e: not isinstance(e, _StreamInterrupted) and is_transient_error(e),
                sleep=self._sleep,
            )
        else:
            def once() -> Any:
                interaction = client.interactions.create(**request, timeout=self.config.request_timeout_s)
                self._check_status(interaction)  # inside the retry: "failed" is retryable
                return interaction

            interaction = call_with_retries(once, self.config.retry, description="Interaction", sleep=self._sleep)
            text = _get(interaction, "output_text", "") or ""
            usage, interaction_id = usage_summary(_get(interaction, "usage")), _get(interaction, "id")
            self._out.write(text)
        self._out.write("\n")
        self._out.flush()
        return AnalysisResult(question, text, time.monotonic() - started, usage, interaction_id)

    def _stream_once(self, client: Any, request: Dict[str, Any]) -> Tuple[str, Dict[str, int], Optional[str]]:
        chunks: List[str] = []
        usage: Dict[str, int] = usage_summary(None)
        interaction_id: Optional[str] = None
        stream = client.interactions.create(**request, stream=True, timeout=self.config.request_timeout_s)
        try:
            for event in stream:
                event_type = _get(event, "event_type")
                if event_type == "step.delta":
                    delta = _get(event, "delta")
                    if _get(delta, "type") == "text":
                        piece = _get(delta, "text", "")
                        chunks.append(piece)
                        self._out.write(piece)
                        self._out.flush()
                elif event_type in ("interaction.created", "interaction.completed"):
                    interaction = _get(event, "interaction")
                    interaction_id = _get(interaction, "id", interaction_id)
                    if event_type == "interaction.completed":
                        # With the SDK's automatic continuation, each hop of a long answer ends
                        # with its own completed event (status requires_continuation on all but
                        # the last) carrying that hop's usage, so usage is summed across hops.
                        self._check_status(interaction)
                        usage = add_usage(usage, usage_summary(_get(interaction, "usage")))
                elif event_type == "error":
                    raise AnalysisError(f"Stream error: {_get(event, 'error')}")
        except Exception as exc:
            if chunks:  # output already shown: never retry (it would be duplicated)
                raise _StreamInterrupted(f"Stream interrupted after partial output: {exc}") from exc
            raise
        finally:
            close = getattr(stream, "close", None)
            if callable(close):
                close()
        return "".join(chunks), usage, interaction_id

    @staticmethod
    def _check_status(interaction: Any) -> None:
        status = _get(interaction, "status")
        detail = f"Interaction {_get(interaction, 'id')} ended with status={status}: {_get(interaction, 'error')}"
        if status == "failed":
            raise InteractionFailedError(detail)
        if status == "cancelled":
            raise AnalysisError(detail)
        # requires_continuation: the SDK sends the next hop automatically.
        if status not in (None, "completed", "requires_continuation"):
            logger.warning("Interaction %s finished with status=%s; output may be partial.", _get(interaction, "id"), status)

    def extract_function_call(self, prompt: str, tool: Mapping[str, Any]) -> Optional[FunctionCall]:
        """Force a single function call (tool_choice="any") and return its arguments.

        Extraction is trivial, so it runs at thinking_level="low" for speed and cost.
        """
        request = self._request(prompt, tools=[tool], thinking_level="low", tool_choice="any")
        client = self.client

        def once() -> Any:
            interaction = client.interactions.create(**request, timeout=self.config.request_timeout_s)
            self._check_status(interaction)
            return interaction

        interaction = call_with_retries(once, self.config.retry, description="Function-calling interaction",
                                        sleep=self._sleep)
        for step in _get(interaction, "steps", []) or []:
            if _get(step, "type") == "function_call":
                return FunctionCall(_get(step, "name", ""), dict(_get(step, "arguments", {}) or {}))
        return None


# =============================================================================
# Analysis tasks (the original notebook's sections)
# =============================================================================


@dataclass(frozen=True)
class AnalysisTask:
    key: str
    title: str
    prompt: str = ""
    stream: bool = True
    tools: Tuple[Mapping[str, Any], ...] = ()


TASKS: Tuple[AnalysisTask, ...] = (
    AnalysisTask("summary", "Summarizing the codebase",
                 "Give me a summary of this codebase, and tell me the top 3 things that I can learn from it.",
                 stream=False),
    AnalysisTask("onboarding", "Creating a developer getting started guide",
                 "Provide a getting started guide to onboard new developers to the codebase."),
    AnalysisTask("bugs", "Finding bugs", "Find the top 3 most severe issues in the codebase."),
    AnalysisTask("bugfix", "Fixing a bug",
                 "Find the most severe bug in the codebase that you can provide a code fix for."),
    AnalysisTask("feature_request", "Implementing a feature request using Function Calling"),
    AnalysisTask("troubleshooting", "Creating a troubleshooting guide",
                 "Provide a troubleshooting guide to help resolve common issues."),
    # The URL context tool lets the model actually read the referenced page.
    AnalysisTask("reliability", "Making the app more reliable",
                 "How can I make this application more reliable? Consider best practices from https://www.r9y.dev/",
                 tools=({"type": "url_context"},)),
    AnalysisTask("security", "Making the app more secure", "How can you secure the application?"),
    AnalysisTask("quiz", "Learning the codebase (Quiz)",
                 "Create a quiz about the concepts used in my codebase to help me solidify my understanding."),
    # Specific to the default repository (Online Boutique).
    AnalysisTask("alloydb_tutorial", "Creating a quickstart tutorial",
                 "Please write an end-to-end quickstart tutorial that introduces AlloyDB,\n"
                 "shows how to configure it with the CartService,\n"
                 "and highlights key capabilities of AlloyDB in context of the Online Boutique application."),
    AnalysisTask("changelog", "Creating a Git Changelog Generator"),
)
TASKS_BY_KEY: Dict[str, AnalysisTask] = {task.key: task for task in TASKS}


def parse_task_keys(raw: Optional[str]) -> List[AnalysisTask]:
    if not raw:
        return list(TASKS)
    keys = [k.strip() for k in raw.split(",") if k.strip()]
    unknown = [k for k in keys if k not in TASKS_BY_KEY]
    if unknown:
        raise ConfigurationError(f"Unknown task(s): {', '.join(unknown)}. Available: {', '.join(TASKS_BY_KEY)}")
    return [TASKS_BY_KEY[k] for k in keys]


def run_feature_request(
    analyzer: GeminiCodeAnalyzer, issue_url: str, *, github_token: Optional[str], out: TextIO, stream: bool = True
) -> Optional[AnalysisResult]:
    """Function calling -> validated arguments -> GitHub API -> implementation."""
    call = analyzer.extract_function_call(f"What is the feature request of the following {issue_url}", EXTRACT_ISSUE_TOOL)
    ref = validate_issue_args(call.arguments) if call and call.name == EXTRACT_ISSUE_TOOL["name"] else None
    if ref is None:
        logger.warning("No valid function call returned (got %s); parsing the URL directly.", call)
        ref = parse_issue_url(issue_url)
    if ref is None:
        raise AnalysisError(f"Could not determine owner/repo/issue number from {issue_url}")
    out.write(f"Function call -> owner={ref.owner} repo={ref.repo} issue_number={ref.issue_number}\n")

    body = fetch_issue_body(ref, token=github_token)
    if body is None:
        logger.error("Skipping implementation: the issue body could not be fetched.")
        return None
    out.write(f"### Fetched Feature Request\n{body}\n\n")
    return analyzer.ask(f"Implement the following feature request: {issue_url}\n{body}", stream=stream)


def run_task(
    task: AnalysisTask,
    analyzer: GeminiCodeAnalyzer,
    manager: CodebaseManager,
    *,
    stream: bool,
    github_token: Optional[str],
    out: TextIO,
) -> Optional[AnalysisResult]:
    if task.key == "feature_request":
        return run_feature_request(analyzer, FEATURE_REQUEST_URL, github_token=github_token, out=out, stream=stream)
    if task.key == "changelog":
        diff = manager.latest_diff()
        if not diff:
            logger.info("Not enough commits to generate a diff.")
            return None
        if len(diff) > analyzer.config.max_diff_chars:
            diff = diff[: analyzer.config.max_diff_chars] + "\n[... diff truncated ...]"
        return analyzer.ask(
            f"Given the following git diff output, summarize the important changes made.\n\n{diff}",
            stream=stream,
        )
    return analyzer.ask(task.prompt, stream=stream and task.stream, tools=task.tools)


def write_markdown(output_dir: Path, number: int, task: AnalysisTask, result: AnalysisResult) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{number:02d}_{task.key}.md"
    path.write_text(
        f"# {number}. {task.title}\n\n**Question:** {result.question}\n\n{result.text}\n\n"
        f"---\n_latency: {result.latency_s:.1f}s | usage: {json.dumps(result.usage)}_\n",
        encoding="utf-8",
    )
    return path


def print_usage_table(rows: Sequence[Tuple[str, AnalysisResult]], out: TextIO) -> None:
    out.write("\n=== USAGE SUMMARY (cached tokens show implicit cache hits) ===\n")
    out.write(f"{'task':<18}{'latency':>9}{'input':>11}{'cached':>11}{'output':>9}{'thought':>9}\n")
    for key, r in rows:
        u = r.usage
        out.write(
            f"{key:<18}{r.latency_s:>8.1f}s{u['input_tokens']:>11,}{u['cached_tokens']:>11,}"
            f"{u['output_tokens']:>9,}{u['thought_tokens']:>9,}\n"
        )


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
        description="Whole-codebase analysis with Gemini 4 Argon.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(__doc__ or "").partition("Usage:")[2],  # __doc__ is None under python -OO
    )
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--repo-url", default=DEFAULT_REPO_URL)
    common.add_argument("--repo-dir", type=Path, help="Clone location (default: .cache/repos/<name>).")
    common.add_argument("--clone-depth", type=_int_at_least(0), default=2, help="Shallow-clone depth; 0 for full history.")
    common.add_argument("--force-reclone", action="store_true",
                        help="Replace a clone of a different origin (only clones this tool created).")
    common.add_argument("--max-context-chars", type=_int_at_least(1), default=AnalyzerConfig.max_context_chars,
                        help="Prompt budget for the file index + file contents.")
    common.add_argument("--model", default=os.environ.get("GEMINI_MODEL", DEFAULT_MODEL))
    common.add_argument("--thinking-level", choices=THINKING_LEVELS,
                        default=os.environ.get("GEMINI_THINKING_LEVEL", "medium"))
    common.add_argument("--no-stream", action="store_true", help="Wait for complete answers instead of streaming.")
    common.add_argument("--log-level", default="INFO", choices=("DEBUG", "INFO", "WARNING", "ERROR"))

    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", parents=[common], help="Run analysis tasks (default: all).")
    run.add_argument("--tasks", help=f"Comma-separated subset of: {', '.join(TASKS_BY_KEY)}")
    run.add_argument("--output-dir", type=Path, help="Also save each answer as Markdown here.")
    ask = sub.add_parser("ask", parents=[common], help="Ask a single question about the codebase.")
    ask.add_argument("question")
    sub.add_parser("tasks", help="List the available analysis tasks.")
    sub.add_parser("test", help="Run the offline unit tests (no API key required).")
    return parser


def run_self_tests(verbosity: int = 2) -> int:
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    return 0 if unittest.TextTestRunner(verbosity=verbosity).run(suite).wasSuccessful() else 1


def main(argv: Optional[Sequence[str]] = None, out: TextIO = sys.stdout) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.command == "test":
        return run_self_tests()
    if args.command == "tasks":
        for task in TASKS:
            out.write(f"{task.key:<18}{task.title}\n")
        return 0

    logging.basicConfig(level=args.log_level, format="%(asctime)s - %(levelname)s - %(message)s", stream=sys.stderr)
    try:
        config = AnalyzerConfig(model_name=args.model, thinking_level=args.thinking_level,
                                max_context_chars=args.max_context_chars)
        tasks = parse_task_keys(getattr(args, "tasks", None)) if args.command == "run" else []
        client = create_genai_client()  # validate credentials before the (slow) clone

        repo_name = args.repo_url.rstrip("/").rsplit("/", 1)[-1].removesuffix(".git") or "repo"
        manager = CodebaseManager(
            args.repo_url, args.repo_dir or Path(".cache") / "repos" / repo_name,
            clone_depth=args.clone_depth, max_file_bytes=config.max_file_bytes,
            max_context_chars=config.max_context_chars,
        )
        manager.prepare(force_reclone=args.force_reclone)
        code_index, code_text, stats = manager.extract_code()
        logger.info(
            "Extracted %d/%d files (%s chars, roughly %d-%dK tokens) using the %s classifier.",
            stats.files_included, stats.files_indexed, f"{stats.context_chars:,}",
            stats.context_chars // 4000, stats.context_chars // 3000, manager.classifier.name,
        )
        analyzer = GeminiCodeAnalyzer(config, code_index, code_text, client=client, out=out)
        stream = not args.no_stream

        if args.command == "ask":
            try:
                result = analyzer.ask(args.question, stream=stream)
            except Exception as err:  # noqa: BLE001 - report API failures without a traceback
                logger.error("Question failed with %s: %s", type(err).__name__, err)
                return 1
            print_usage_table([("ask", result)], out)
            return 0

        github_token = os.environ.get("GITHUB_TOKEN")
        completed: List[Tuple[str, AnalysisResult]] = []
        failures = 0
        for number, task in enumerate(tasks, start=1):
            out.write(f"\n## {number}. {task.title}\n\n")
            try:
                result = run_task(task, analyzer, manager, stream=stream, github_token=github_token, out=out)
            except AnalysisError as err:
                failures += 1
                logger.error("Task %s failed: %s", task.key, err)
                continue
            except Exception as err:  # noqa: BLE001 - keep going after API errors; report at the end
                failures += 1
                logger.error("Task %s failed with %s: %s", task.key, type(err).__name__, err)
                continue
            if result is None:
                continue
            completed.append((task.key, result))
            if args.output_dir:
                try:
                    logger.info("Saved %s", write_markdown(args.output_dir, number, task, result))
                except OSError as err:
                    failures += 1
                    logger.error("Could not save the %s answer: %s", task.key, err)
        if completed:
            print_usage_table(completed, out)
        return 1 if failures else 0
    except (ConfigurationError, ValueError) as err:
        logger.error("Configuration error: %s", err)
        return 2
    except AnalysisError as err:
        logger.error("%s", err)
        return 1
    except KeyboardInterrupt:
        return 130
    except Exception:  # noqa: BLE001 - unexpected: keep the traceback, exit cleanly
        logger.exception("Unexpected error")
        return 1


# =============================================================================
# Offline unit tests (python code_analysis.py test)
# =============================================================================


class _HTTPError(Exception):
    def __init__(self, status: int) -> None:
        super().__init__(f"HTTP {status}")
        self.status_code = status


class _FakeInteractions:
    """Records requests; returns queued outcomes (objects, event lists, or exceptions)."""

    def __init__(self, outcomes: Sequence[Any]) -> None:
        self.outcomes = list(outcomes)
        self.requests: List[Dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.requests.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        if callable(outcome):  # a generator factory that yields events then may raise
            return outcome()
        return outcome


def _delta(text: str) -> Dict[str, Any]:
    return {"event_type": "step.delta", "delta": {"type": "text", "text": text}}


def _completed(**usage: int) -> Dict[str, Any]:
    return {"event_type": "interaction.completed",
            "interaction": {"id": "int_s", "status": "completed", "usage": usage}}


class _IsolatedGitTestCase(unittest.TestCase):
    """Runs git with a throwaway HOME/global config so user hooks and signing don't interfere."""

    def setUp(self) -> None:
        if shutil.which("git") is None:
            self.skipTest("git CLI not available")
        self.tmp = Path(tempfile.mkdtemp(prefix="code_analysis_test_"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        env = {
            "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com",
            "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.com",
        }
        patcher = mock.patch.dict(os.environ, env)
        patcher.start()
        self.addCleanup(patcher.stop)

    def make_origin(self) -> Path:
        origin = self.tmp / "origin"
        origin.mkdir()
        git = lambda *a: subprocess.run(["git", *a], cwd=origin, check=True, capture_output=True)  # noqa: E731
        git("init", "-q")
        (origin / "app.py").write_text("print('v1')\n")
        (origin / "logo.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00binary")
        (origin / "src").mkdir()
        (origin / "src" / "util.go").write_text("package util\n")
        git("add", ".")
        git("commit", "-q", "-m", "first")
        (origin / "app.py").write_text("print('v1')\nprint('new line')\n")
        git("commit", "-q", "-am", "second")
        return origin


class TestCodebaseManager(_IsolatedGitTestCase):
    def test_clone_extract_and_diff_direction(self):
        origin = self.make_origin()
        clone = self.tmp / "clone"
        manager = CodebaseManager(str(origin), clone, clone_depth=0, classifier=HeuristicClassifier())
        manager.prepare()
        (clone / "outside_link").symlink_to(origin / "app.py")
        index, text, stats = manager.extract_code()

        self.assertEqual(index.splitlines(), ["app.py", "logo.png", "src/util.go"])  # sorted, no .git
        self.assertIn("----- File: src/util.go -----\npackage util\n", text)
        self.assertNotIn("PNG", text)
        self.assertEqual((stats.files_included, stats.skipped_binary, stats.skipped_symlinks), (2, 1, 1))

        diff = manager.latest_diff()
        self.assertIn("+print('new line')", diff)  # older -> newer (the original diffed in reverse)
        self.assertNotIn("-print('new line')", diff)

    def test_reuse_and_safety_checks(self):
        origin = self.make_origin()
        clone = self.tmp / "clone"
        CodebaseManager(str(origin), clone, classifier=HeuristicClassifier()).prepare()
        self.assertTrue((clone / ".git" / CodebaseManager.MANAGED_MARKER).is_file())
        marker = clone / "keep.txt"
        marker.write_text("local state")
        CodebaseManager(str(origin), clone, classifier=HeuristicClassifier()).prepare()  # reused, not recloned
        self.assertTrue(marker.exists())

        with self.assertRaises(ConfigurationError):  # different origin, no --force-reclone
            CodebaseManager("https://example.com/other.git", clone, classifier=HeuristicClassifier()).prepare()

        # --force-reclone may replace a clone this tool created...
        CodebaseManager(str(origin), clone, classifier=HeuristicClassifier()).prepare(force_reclone=True)
        self.assertFalse(marker.exists())
        # ...but never a working tree the user created (e.g. a mistyped --repo-dir .).
        (origin / "uncommitted.txt").write_text("precious work")
        with self.assertRaises(ConfigurationError):
            CodebaseManager("https://example.com/other.git", origin,
                            classifier=HeuristicClassifier()).prepare(force_reclone=True)
        self.assertTrue((origin / "uncommitted.txt").exists())

        not_a_repo = self.tmp / "important"
        not_a_repo.mkdir()
        (not_a_repo / "notes.txt").write_text("do not delete")
        with self.assertRaises(ConfigurationError):
            CodebaseManager(str(origin), not_a_repo, classifier=HeuristicClassifier()).prepare(force_reclone=True)
        self.assertTrue((not_a_repo / "notes.txt").exists())

    def test_clone_url_cannot_inject_git_options(self):
        manager = CodebaseManager("--upload-pack=touch /tmp/pwned", self.tmp / "c", classifier=HeuristicClassifier())
        with mock.patch.object(CodebaseManager, "_git", return_value="") as git:
            try:
                manager.prepare()
            except OSError:
                pass  # the marker write fails because nothing was cloned; only the argv matters
        args = git.call_args_list[-1].args
        self.assertEqual(args[args.index("--") + 1], "--upload-pack=touch /tmp/pwned")

    def test_size_and_budget_limits(self):
        origin = self.make_origin()
        manager = CodebaseManager(str(origin), origin, classifier=HeuristicClassifier(), max_file_bytes=20)
        _, _, stats = manager.extract_code()
        # app.py is 30 bytes (too large); logo.png is small but binary; util.go is included.
        self.assertEqual((stats.skipped_large, stats.skipped_binary, stats.files_included), (1, 1, 1))

        # The index counts toward the budget. app.py's block is 82 chars and util.go's is 70,
        # so index + 75 admits only util.go.
        index_chars = len("app.py\nlogo.png\nsrc/util.go")
        budget = CodebaseManager(str(origin), origin, classifier=HeuristicClassifier(),
                                 max_context_chars=index_chars + 75)
        with self.assertLogs("code_analysis", level="WARNING"):
            index, text, stats = budget.extract_code()
        self.assertEqual(len(index), index_chars)
        self.assertEqual((stats.files_included, stats.skipped_budget), (1, 1))
        self.assertIn("src/util.go", text)
        self.assertLessEqual(stats.context_chars, index_chars + 75)


class TestHeuristicClassifier(unittest.TestCase):
    def test_text_binary_and_truncated_utf8(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        (tmp / "a.txt").write_text("hello")
        (tmp / "b.bin").write_bytes(b"\x00\x01")
        (tmp / "c.txt").write_bytes(b"a" * 8191 + "宿".encode("utf-8"))  # 3-byte char crosses 8192
        classifier = HeuristicClassifier()
        self.assertTrue(classifier.is_text(tmp / "a.txt"))
        self.assertFalse(classifier.is_text(tmp / "b.bin"))
        self.assertTrue(classifier.is_text(tmp / "c.txt"))


class TestAnalyzer(unittest.TestCase):
    def _analyzer(self, outcomes: Sequence[Any]) -> Tuple[GeminiCodeAnalyzer, _FakeInteractions, Any]:
        fake = _FakeInteractions(outcomes)
        out = io.StringIO()
        analyzer = GeminiCodeAnalyzer(AnalyzerConfig(), "a.py", "----- File: a.py -----\nx=1\n",
                                      client=SimpleNamespace(interactions=fake), out=out, sleep=lambda _: None)
        return analyzer, fake, out

    def test_prompt_prefix_is_identical_across_questions(self):
        analyzer, _, _ = self._analyzer([])
        first, second = analyzer.build_input("Q1"), analyzer.build_input("Another question")
        prefix = analyzer.build_input("")[: -len("Question: \n\nAnswer:\n")]
        self.assertTrue(first.startswith(prefix) and second.startswith(prefix))
        self.assertTrue(first.endswith("Question: Q1\n\nAnswer:\n"))
        self.assertEqual(analyzer.build_input("raw", add_context=False), "raw")

    def test_non_streaming_request_shape(self):
        reply = {"id": "int_1", "status": "completed", "output_text": "A summary.",
                 "usage": {"total_input_tokens": 900, "total_cached_tokens": 800, "total_output_tokens": 50}}
        analyzer, fake, out = self._analyzer([reply])
        result = analyzer.ask("Summarize", stream=False)
        request = fake.requests[0]
        self.assertEqual(request["model"], "gemini-4-argon")
        self.assertEqual(request["system_instruction"], SYSTEM_INSTRUCTION)
        self.assertEqual(request["generation_config"], {"thinking_level": "medium", "max_output_tokens": 65536})
        self.assertIs(request["store"], False)
        self.assertNotIn("tools", request)
        self.assertFalse({"temperature", "top_p", "top_k"} & set(request["generation_config"]))
        self.assertEqual((result.text, result.usage["cached_tokens"]), ("A summary.", 800))
        self.assertEqual(out.getvalue(), "A summary.\n")

    def test_streaming_collects_deltas_and_usage(self):
        events = [{"event_type": "interaction.created", "interaction": {"id": "int_s"}},
                  _delta("Hello "), {"event_type": "step.delta", "delta": {"type": "thought_summary", "text": "hmm"}},
                  _delta("world"), _completed(total_input_tokens=10, total_output_tokens=2)]
        analyzer, fake, out = self._analyzer([events])
        result = analyzer.ask("Q", tools=({"type": "url_context"},))
        self.assertEqual((result.text, out.getvalue()), ("Hello world", "Hello world\n"))
        self.assertEqual((result.interaction_id, result.usage["input_tokens"]), ("int_s", 10))
        self.assertTrue(fake.requests[0]["stream"])
        self.assertEqual(fake.requests[0]["tools"], [{"type": "url_context"}])

    def test_stream_failure_before_output_is_retried(self):
        analyzer, fake, out = self._analyzer([_HTTPError(503), [_delta("ok"), _completed()]])
        with self.assertLogs("code_analysis", level="WARNING"):
            self.assertEqual(analyzer.ask("Q").text, "ok")
        self.assertEqual(len(fake.requests), 2)

    def test_stream_failure_after_output_is_not_retried(self):
        def broken_stream():
            yield _delta("partial")
            raise _HTTPError(503)

        analyzer, fake, out = self._analyzer([broken_stream, [_delta("dup")]])
        with self.assertRaises(_StreamInterrupted):
            analyzer.ask("Q")
        self.assertEqual(len(fake.requests), 1)
        self.assertEqual(out.getvalue(), "partial")

    def test_failed_status_is_retried_then_succeeds(self):
        failed = {"id": "x", "status": "failed", "error": "boom"}
        analyzer, fake, _ = self._analyzer([failed, {"status": "completed", "output_text": "ok"}])
        with self.assertLogs("code_analysis", level="WARNING"):
            self.assertEqual(analyzer.ask("Q", stream=False).text, "ok")
        self.assertEqual(len(fake.requests), 2)

    def test_persistent_failure_and_cancellation_raise(self):
        failed = {"id": "x", "status": "failed", "error": "boom"}
        analyzer, fake, _ = self._analyzer([failed] * 3)
        with self.assertLogs("code_analysis", level="WARNING"), self.assertRaises(InteractionFailedError):
            analyzer.ask("Q", stream=False)
        self.assertEqual(len(fake.requests), 3)
        analyzer, fake, _ = self._analyzer([{"id": "y", "status": "cancelled"}])
        with self.assertRaises(AnalysisError):
            analyzer.ask("Q", stream=False)
        self.assertEqual(len(fake.requests), 1)

    def test_multi_hop_stream_sums_usage_without_false_warnings(self):
        # Automatic continuation: each hop ends with its own completed event.
        hop = {"event_type": "interaction.completed", "interaction": {
            "id": "h1", "status": "requires_continuation",
            "usage": {"total_input_tokens": 100, "total_output_tokens": 10}}}
        events = [_delta("part one, "), hop, _delta("part two"),
                  _completed(total_input_tokens=100, total_output_tokens=10)]
        analyzer, _, _ = self._analyzer([events])
        with mock.patch.object(logger, "warning") as warning:
            result = analyzer.ask("Q")
        warning.assert_not_called()
        self.assertEqual(result.text, "part one, part two")
        self.assertEqual((result.usage["input_tokens"], result.usage["output_tokens"]), (200, 20))

    def test_sdk_connection_errors_are_retried(self):
        APIConnectionError = type("APIConnectionError", (Exception,), {})
        analyzer, fake, _ = self._analyzer([APIConnectionError("reset"), {"status": "completed", "output_text": "ok"}])
        with self.assertLogs("code_analysis", level="WARNING"):
            self.assertEqual(analyzer.ask("Q", stream=False).text, "ok")
        self.assertTrue(issubclass(_StreamInterrupted, AnalysisError))  # caught by the CLI's task handler
        self.assertEqual(CodebaseManager.__init__.__kwdefaults__["max_context_chars"], AnalyzerConfig.max_context_chars)

    def test_function_call_is_forced_and_parsed(self):
        reply = {"status": "completed", "steps": [
            {"type": "thought", "signature": "s"},
            {"type": "function_call", "id": "c1", "name": "extract_details_from_url",
             "arguments": {"owner": "GoogleCloudPlatform", "repo": "microservices-demo", "issue_number": "2205"}},
        ]}
        analyzer, fake, _ = self._analyzer([reply, {"status": "completed", "steps": []}])
        call = analyzer.extract_function_call("What is ...", EXTRACT_ISSUE_TOOL)
        self.assertEqual(call.arguments["issue_number"], "2205")
        config = fake.requests[0]["generation_config"]
        self.assertEqual((config["tool_choice"], config["thinking_level"]), ("any", "low"))
        self.assertEqual(fake.requests[0]["tools"][0]["name"], "extract_details_from_url")
        self.assertIsNone(analyzer.extract_function_call("no call", EXTRACT_ISSUE_TOOL))


class TestFeatureRequestFlow(unittest.TestCase):
    def test_argument_validation(self):
        good = validate_issue_args({"owner": "GoogleCloudPlatform", "repo": "microservices-demo", "issue_number": 2205})
        self.assertEqual(good, IssueRef("GoogleCloudPlatform", "microservices-demo", "2205"))
        for bad in ({"owner": "../evil", "repo": "r", "issue_number": "1"},
                    {"owner": "o", "repo": "..", "issue_number": "1"},
                    {"owner": "o", "repo": "r", "issue_number": "1/../../x"}):
            self.assertIsNone(validate_issue_args(bad))
        self.assertEqual(parse_issue_url(FEATURE_REQUEST_URL).issue_number, "2205")
        self.assertIsNone(parse_issue_url("https://evil.example/o/r/issues/1"))

    def test_fetch_issue_body(self):
        response = mock.MagicMock()
        response.__enter__.return_value = response
        with mock.patch.object(urllib.request, "urlopen", return_value=response) as urlopen, \
                mock.patch.object(json, "load", return_value={"body": "Add a feature"}):
            body = fetch_issue_body(IssueRef("o", "r", "1"), token="tkn")
        self.assertEqual(body, "Add a feature")
        sent = urlopen.call_args.args[0]
        self.assertEqual(sent.full_url, "https://api.github.com/repos/o/r/issues/1")
        self.assertEqual(sent.get_header("Authorization"), "Bearer tkn")
        with mock.patch.object(urllib.request, "urlopen", side_effect=urllib.error.URLError("down")), \
                self.assertLogs("code_analysis", level="ERROR"):
            self.assertIsNone(fetch_issue_body(IssueRef("o", "r", "1")))

    def test_end_to_end_with_fallback_url_parsing(self):
        fake = _FakeInteractions([
            {"status": "completed", "steps": []},  # model returned no function call
            {"status": "completed", "output_text": "Here is the implementation."},
        ])
        out = io.StringIO()
        analyzer = GeminiCodeAnalyzer(AnalyzerConfig(), "", "", client=SimpleNamespace(interactions=fake), out=out)
        with mock.patch(f"{__name__}.fetch_issue_body", return_value="Please add X") as fetch, \
                self.assertLogs("code_analysis", level="WARNING"):
            result = run_feature_request(analyzer, FEATURE_REQUEST_URL, github_token=None, out=out, stream=False)
        self.assertNotIn("stream", fake.requests[1])  # --no-stream is honored for this task too
        self.assertEqual(fetch.call_args.args[0], IssueRef("GoogleCloudPlatform", "microservices-demo", "2205"))
        self.assertIn("Please add X", fake.requests[1]["input"])
        self.assertEqual(result.text, "Here is the implementation.")


class TestCli(unittest.TestCase):
    def test_task_registry_and_parsing(self):
        self.assertEqual(len(TASKS), 11)
        self.assertEqual([t.key for t in parse_task_keys("bugs,summary")], ["bugs", "summary"])
        with self.assertRaises(ConfigurationError):
            parse_task_keys("summary,nope")

    def test_missing_credentials_fail_before_cloning(self):
        with mock.patch.dict(os.environ, {}, clear=True), \
                mock.patch("logging.basicConfig"), \
                mock.patch.object(CodebaseManager, "prepare") as prepare, \
                self.assertLogs("code_analysis", level="ERROR"):
            code = main(["run", "--tasks", "summary"], out=io.StringIO())
        self.assertEqual(code, 2)
        prepare.assert_not_called()

    def test_ask_reports_api_errors_with_exit_code_1(self):
        fake = SimpleNamespace(interactions=_FakeInteractions([_HTTPError(400)]))
        with mock.patch(f"{__name__}.create_genai_client", return_value=fake), \
                mock.patch("logging.basicConfig"), \
                mock.patch.object(CodebaseManager, "prepare"), \
                mock.patch.object(CodebaseManager, "extract_code", return_value=("a.py", "x", ExtractionStats())), \
                self.assertLogs("code_analysis", level="ERROR") as logs:
            code = main(["ask", "What does a.py do?"], out=io.StringIO())
        self.assertEqual(code, 1)
        self.assertIn("Question failed with _HTTPError", logs.output[-1])

    def test_numeric_flags_are_validated(self):
        with mock.patch("sys.stderr", new=io.StringIO()), self.assertRaises(SystemExit):
            build_arg_parser().parse_args(["run", "--clone-depth", "-1"])


if __name__ == "__main__":
    sys.exit(main())
