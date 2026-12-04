#!/usr/bin/env python3
"""Reference Implementation of Gen AI Orchestration Engine (Gemini 4 Argon).

Includes Model Routing, Semantic Caching, and Active Guardrails Pipeline.

* Routing: prompts flagged as complex go to a *premium* tier, everything else
  to a *utility* tier. With Gemini 4 Argon both tiers default to the same model
  and differ by ``thinking_level`` (premium=high, utility=low), which is Argon's
  main lever on quality, latency and token spend.
* Failover: rate limits / transient failures on the premium tier fail over to
  the utility tier; retries use exponential backoff with jitter.
* Semantic cache: a thread-safe TF-IDF cosine-similarity cache in front of the
  models.
* Guardrails: input checks run *before* the cache and the model; output checks
  (JSON schema, content safety) run before a response is returned or cached.
* Telemetry: cache hit rate, failovers, latency percentiles, and estimated
  spend from real token usage.

Modes:
  * ``mock``: simulated providers (offline, no API key) - the original demo.
  * ``live``: real ``gemini-4-argon`` calls through the Interactions API.

Usage:
  python orchestration.py demo                          # unit tests + mock stress simulation (original demo)
  python orchestration.py simulate --mode live          # stress simulation against gemini-4-argon
  python orchestration.py query "complex: design a sharding strategy for Spanner"
  python orchestration.py test                          # offline unit tests
"""

from __future__ import annotations

import abc
import argparse
import collections
import concurrent.futures
import copy
import io
import json
import logging
import math
import os
import random
import re
import sys
import threading
import time
import unittest
from contextlib import redirect_stdout
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
from unittest import mock

logger = logging.getLogger("orchestration")

DEFAULT_MODEL = "gemini-4-argon"
THINKING_LEVELS = ("low", "medium", "high")
RETRYABLE_HTTP_STATUS = frozenset({408, 429, 500, 502, 503, 504})

# USD per 1M tokens (input, output). Gemini 4 Argon's introductory price ended
# on Nov 30, 2026; Carbon shares Argon's per-token pricing. Thinking tokens are
# billed at the output rate. Verify current prices: https://aistudio.google.com/docs/pricing
PRICING_USD_PER_MTOK: Dict[str, tuple] = {
    "gemini-4-argon": (4.00, 20.00),
    "gemini-4-carbon": (4.00, 20.00),
    "gemini-4-hydrogen": (1.50, 7.50),
}

# =============================================================================
# Architecture specifications
# =============================================================================


class OrchestrationException(Exception):
    """Base exception class for routing orchestration."""


class ProviderRateLimitException(OrchestrationException):
    """Raised when an upstream provider (or the local limiter) returns HTTP 429."""


class ProviderTimeoutException(OrchestrationException):
    """Raised when upstream requests time out or fail transiently (5xx)."""


class ProviderRequestException(OrchestrationException):
    """Raised when upstream rejects a request (4xx other than 429); not retried."""


class GuardrailViolationException(OrchestrationException):
    """Raised when a prompt or response violates active schema/safety rules."""


class ConfigurationError(RuntimeError):
    """Missing credentials or dependencies, or an invalid setting."""


@dataclass(frozen=True)
class ProviderResponse:
    text: str
    tier: str
    input_tokens: int
    output_tokens: int  # includes thinking tokens
    cost_usd: float


class BaseModelProvider(abc.ABC):
    """Represents a standardized upstream LLM interface."""

    @property
    @abc.abstractmethod
    def name(self) -> str: ...

    @property
    @abc.abstractmethod
    def tier(self) -> str: ...

    @abc.abstractmethod
    def generate(self, prompt: str) -> ProviderResponse: ...


class BaseEvaluator(abc.ABC):
    """Contract for active guardrails validation."""

    def check_input(self, prompt: str) -> bool:
        """Pre-flight check on the prompt, before the cache and the model. Default: allow."""
        return True

    @abc.abstractmethod
    def evaluate(self, prompt: str, response: str) -> bool: ...


def requires_json(prompt: str) -> bool:
    """Shared heuristic: these prompts must produce a JSON document."""
    lowered = prompt.lower()
    return "json" in lowered or "sentiment" in lowered


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    input_price, output_price = PRICING_USD_PER_MTOK.get(model, PRICING_USD_PER_MTOK[DEFAULT_MODEL])
    return (input_tokens * input_price + output_tokens * output_price) / 1_000_000


# =============================================================================
# Vector-space semantic cache and rate limiting (dependency-free)
# =============================================================================


class MinimalTFIDFVectorizer:
    """Sparse TF-IDF with smoothed IDF and L2 normalization.

    Query terms never seen in the cached corpus are kept (with the maximum IDF)
    so they count toward the query's norm: a query that adds substantial new
    content scores lower instead of silently matching on the overlap alone.
    """

    def __init__(self) -> None:
        self.idf: Dict[str, float] = {}
        self._unseen_idf = 1.0

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return re.findall(r"\w+", text.lower())

    def fit(self, texts: Sequence[str]) -> None:
        num_docs = len(texts)
        doc_counts = collections.Counter(tok for text in texts for tok in set(self._tokenize(text)))
        self.idf = {tok: math.log((1 + num_docs) / (1 + count)) + 1.0 for tok, count in doc_counts.items()}
        self._unseen_idf = math.log(1 + num_docs) + 1.0  # smoothed IDF of a term in zero documents

    def transform_one(self, text: str) -> Dict[str, float]:
        tokens = self._tokenize(text)
        if not tokens:
            return {}
        counts = collections.Counter(tokens)
        vector = {tok: (n / len(tokens)) * self.idf.get(tok, self._unseen_idf) for tok, n in counts.items()}
        norm = math.sqrt(sum(v * v for v in vector.values())) or 1.0
        return {tok: v / norm for tok, v in vector.items()}

    def transform(self, texts: Sequence[str]) -> List[Dict[str, float]]:
        return [self.transform_one(text) for text in texts]


def cosine_similarity(a: Mapping[str, float], b: Mapping[str, float]) -> float:
    """Dot product of two L2-normalized sparse vectors."""
    if len(a) > len(b):
        a, b = b, a
    return sum(value * b.get(tok, 0.0) for tok, value in a.items())


DEFAULT_NAMESPACE = "default"


@dataclass
class _CachePartition:
    vectorizer: MinimalTFIDFVectorizer = field(default_factory=MinimalTFIDFVectorizer)
    queries: List[str] = field(default_factory=list)
    responses: List[str] = field(default_factory=list)
    vectors: List[Dict[str, float]] = field(default_factory=list)
    index_of: Dict[str, int] = field(default_factory=dict)


class ThreadSafeSemanticCache:
    """Maps queries to responses by TF-IDF cosine similarity.

    Entries live in namespaces. The orchestrator uses "<tier>/<format>", so a
    plain-text answer is never served for a JSON request, and a utility-tier
    answer is never served for a premium request.
    """

    def __init__(self, threshold: float = 0.85) -> None:
        self.threshold = threshold
        self._partitions: Dict[str, _CachePartition] = {}
        self.lock = threading.Lock()

    @property
    def queries(self) -> List[str]:
        with self.lock:
            return [q for partition in self._partitions.values() for q in partition.queries]

    def _best_match(self, query_text: str, namespace: str) -> Tuple[float, Optional[str]]:
        partition = self._partitions.get(namespace)  # caller holds the lock
        if partition is None or not partition.vectors:
            return 0.0, None
        query = partition.vectorizer.transform_one(query_text)
        scores = [cosine_similarity(query, v) for v in partition.vectors]
        best = max(range(len(scores)), key=scores.__getitem__)
        return scores[best], partition.responses[best]

    def similarity(self, query_text: str, namespace: str = DEFAULT_NAMESPACE) -> float:
        with self.lock:
            return self._best_match(query_text, namespace)[0]

    def lookup(self, query_text: str, namespace: str = DEFAULT_NAMESPACE) -> Optional[str]:
        with self.lock:
            score, response = self._best_match(query_text, namespace)
            return response if response is not None and score >= self.threshold else None

    def insert(self, query_text: str, response_text: str, namespace: str = DEFAULT_NAMESPACE) -> None:
        with self.lock:
            partition = self._partitions.setdefault(namespace, _CachePartition())
            existing = partition.index_of.get(query_text)
            if existing is not None:  # upsert: no duplicate entries; a fresh answer replaces a stale one
                partition.responses[existing] = response_text
                return
            partition.index_of[query_text] = len(partition.queries)
            partition.queries.append(query_text)
            partition.responses.append(response_text)
            partition.vectorizer.fit(partition.queries)  # re-fit the vector space (O(N) per insert)
            partition.vectors = partition.vectorizer.transform(partition.queries)


class TokenBucketRateLimiter:
    """Client-side token bucket. Uses a monotonic clock so wall-clock jumps don't cause drift."""

    def __init__(self, capacity: float, refill_rate: float, clock: Callable[[], float] = time.monotonic) -> None:
        self.capacity = capacity
        self.refill_rate = refill_rate
        self.tokens = capacity
        self._clock = clock
        self.last_update = clock()
        self.lock = threading.Lock()

    def consume(self, tokens: float = 1.0) -> bool:
        with self.lock:
            now = self._clock()
            self.tokens = min(self.capacity, self.tokens + (now - self.last_update) * self.refill_rate)
            self.last_update = now
            if self.tokens >= tokens:
                self.tokens -= tokens
                return True
            return False


# =============================================================================
# Model providers: Gemini 4 Argon (live) and simulated (mock)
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
                "or set GEMINI_BACKEND=enterprise to use Agent Platform. "
                "Use --mode mock to run offline."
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
    """True for rate limits, server errors, timeouts and connection failures.
    Follows explicit cause chains (raise ... from ...)."""
    seen = set()
    current: Optional[BaseException] = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        status = http_status_of(current)
        if status is not None:
            return status in RETRYABLE_HTTP_STATUS
        if isinstance(current, (TimeoutError, ConnectionError)):
            return True
        if any(cls.__name__ in TRANSIENT_ERROR_NAMES for cls in type(current).__mro__):
            return True
        current = current.__cause__  # explicit chains only: a bug raised while handling a 503 isn't transient
    return False


def _get(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    value = obj.get(name) if isinstance(obj, Mapping) else getattr(obj, name, None)
    return default if value is None else value


class GeminiInteractionsProvider(BaseModelProvider):
    """A tier backed by a real Gemini model through the Interactions API.

    The provider fails fast and maps errors onto the orchestrator's exception
    taxonomy; retries and failover are the orchestrator's job.
    """

    def __init__(
        self,
        tier: str,
        *,
        client: Any,
        model: str = DEFAULT_MODEL,
        thinking_level: str = "medium",
        qps_capacity: float = 5.0,
        max_output_tokens: int = 32_768,  # Google's recommended minimum when set explicitly
        timeout_s: float = 900.0,
    ) -> None:
        if model not in PRICING_USD_PER_MTOK:
            logger.warning("No pricing entry for %s; cost estimates use %s pricing.", model, DEFAULT_MODEL)
        self._tier = tier
        self._client = client
        self.model = model
        self.thinking_level = thinking_level
        self.max_output_tokens = max_output_tokens
        self.timeout_s = timeout_s
        self.limiter = TokenBucketRateLimiter(capacity=qps_capacity, refill_rate=qps_capacity)

    @property
    def name(self) -> str:
        return f"{self._tier}:{self.model}@{self.thinking_level}"

    @property
    def tier(self) -> str:
        return self._tier

    def build_request(self, prompt: str) -> Dict[str, Any]:
        request: Dict[str, Any] = {
            "model": self.model,
            "input": prompt,
            # No temperature/top_p/top_k: Gemini 4 Argon ignores sampling parameters.
            "generation_config": {"thinking_level": self.thinking_level, "max_output_tokens": self.max_output_tokens},
            "store": False,  # single-turn and stateless
        }
        if requires_json(prompt):
            # JSON mode: guarantees parseable JSON for the JSON-format guardrail.
            request["response_format"] = {"type": "text", "mime_type": "application/json"}
        return request

    def generate(self, prompt: str) -> ProviderResponse:
        if not self.limiter.consume(1.0):
            raise ProviderRateLimitException(f"{self.name} local QPS limit reached (429 Too Many Requests).")
        try:
            interaction = self._client.interactions.create(**self.build_request(prompt), timeout=self.timeout_s)
        except Exception as exc:  # noqa: BLE001 - mapped onto the orchestration taxonomy
            if http_status_of(exc) == 429:
                raise ProviderRateLimitException(f"{self.name} upstream rate limit: {exc}") from exc
            if is_transient_error(exc):
                raise ProviderTimeoutException(f"{self.name} transient upstream failure: {exc}") from exc
            raise ProviderRequestException(f"{self.name} request rejected: {exc}") from exc

        status = _get(interaction, "status")
        if status == "failed":  # transient per Google's guidance: retry or fail over
            raise ProviderTimeoutException(f"{self.name} interaction failed: {_get(interaction, 'error')}")
        if status == "cancelled":
            raise ProviderRequestException(f"{self.name} interaction was cancelled")
        usage = _get(interaction, "usage")
        input_tokens = _get(usage, "total_input_tokens", 0)
        output_tokens = _get(usage, "total_output_tokens", 0) + _get(usage, "total_thought_tokens", 0)
        return ProviderResponse(
            text=_get(interaction, "output_text", "") or "",
            tier=self._tier,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=estimate_cost_usd(self.model, input_tokens, output_tokens),
        )


def mock_gemini_responder(prompt: str, tier: str, label: str) -> str:
    """Generates responses with structure configs."""
    lowered = prompt.lower()
    if "json" in lowered:
        return json.dumps({
            "tier_utilized": label,
            "status": "success",
            "latency_grade": "high" if tier == "premium" else "low",
            "metadata": {"tokens_estimated": len(prompt.split()) + 30},
            "response": f"Structured payload addressing context: {prompt[:30]}...",
        })
    if "sentiment" in lowered:
        return json.dumps({"sentiment": "neutral", "confidence_rating": 0.89, "model_eval": label})
    return f"[{label} Content Response] Resolved prompt payload: '{prompt}'"


class MockModelProvider(BaseModelProvider):
    """Simulated upstream model: local rate limiting, random failures, latency, token usage."""

    def __init__(
        self,
        tier: str,
        *,
        thinking_level: str,
        failure_rate: float,
        qps_capacity: float,
        latency_range: tuple,
        simulated_thought_tokens: int,
        model: str = DEFAULT_MODEL,
        rng: Any = None,
    ) -> None:
        self._tier = tier
        self.model = model
        self.thinking_level = thinking_level
        self.failure_rate = failure_rate
        self.latency_range = latency_range
        self.simulated_thought_tokens = simulated_thought_tokens
        self.limiter = TokenBucketRateLimiter(capacity=qps_capacity, refill_rate=qps_capacity)
        self._rng = rng or random.Random()

    @property
    def name(self) -> str:
        return f"{self._tier}:{self.model}@{self.thinking_level} (mock)"

    @property
    def tier(self) -> str:
        return self._tier

    def generate(self, prompt: str) -> ProviderResponse:
        if not self.limiter.consume(1.0):
            raise ProviderRateLimitException(f"{self.name} API limit reached (429 Too Many Requests).")
        if self._rng.random() < self.failure_rate:
            raise ProviderTimeoutException(f"{self.name} network socket connection timeout.")
        time.sleep(self._rng.uniform(*self.latency_range))  # simulated model latency
        text = mock_gemini_responder(prompt, self._tier, self.name)
        input_tokens = len(prompt.split())
        output_tokens = len(text.split()) + self.simulated_thought_tokens
        return ProviderResponse(text, self._tier, input_tokens, output_tokens,
                                estimate_cost_usd(self.model, input_tokens, output_tokens))


class MockPremiumProvider(MockModelProvider):
    """Premium tier stand-in: Argon at thinking_level=high (slower, more thinking tokens)."""

    def __init__(self, failure_rate: float = 0.10, qps_capacity: float = 5.0, **kwargs: Any) -> None:
        kwargs.setdefault("latency_range", (0.15, 0.35))
        super().__init__("premium", thinking_level="high", failure_rate=failure_rate,
                         qps_capacity=qps_capacity, simulated_thought_tokens=300, **kwargs)


class MockUtilityProvider(MockModelProvider):
    """Utility tier stand-in: Argon at thinking_level=low (fast, few thinking tokens)."""

    def __init__(self, failure_rate: float = 0.02, qps_capacity: float = 20.0, **kwargs: Any) -> None:
        kwargs.setdefault("latency_range", (0.02, 0.08))
        super().__init__("utility", thinking_level="low", failure_rate=failure_rate,
                         qps_capacity=qps_capacity, simulated_thought_tokens=20, **kwargs)


# =============================================================================
# Guardrails
# =============================================================================


class JSONFormatEvaluator(BaseEvaluator):
    """Schema validation for outputs: JSON prompts must yield parseable JSON."""

    def evaluate(self, prompt: str, response: str) -> bool:
        if not requires_json(prompt):
            return True
        try:
            json.loads(response)
            return True
        except ValueError:
            return False


class ContentSafetyEvaluator(BaseEvaluator):
    """Scans the prompt (pre-flight) and the response for restricted terms."""

    RESTRICTED_TERMS = ("malware", "exploit", "bypass security", "reverse shell")

    def _clean(self, text: str) -> bool:
        lowered = text.lower()
        return not any(term in lowered for term in self.RESTRICTED_TERMS)

    def check_input(self, prompt: str) -> bool:
        return self._clean(prompt)

    def evaluate(self, prompt: str, response: str) -> bool:
        return self._clean(prompt) and self._clean(response)


# =============================================================================
# Orchestration and failover
# =============================================================================


class OrchestrationMetricsCollector:
    """Thread-safe orchestration metrics."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.metrics: Dict[str, Any] = {
            "total_requests": 0,
            "cache_hits": 0,
            "cache_misses": 0,
            "input_guardrail_blocks": 0,
            "output_guardrail_faults": 0,
            "premium_invocations": 0,
            "utility_invocations": 0,
            "failover_triggered_count": 0,
            "rate_limit_failures": 0,
            "network_timeout_failures": 0,
            "failed_requests": 0,
            "premium_spend_usd": 0.0,
            "utility_spend_usd": 0.0,
            "accrued_financial_spend": 0.0,
            "transaction_latencies": [],
        }

    def increment(self, metric: str, amount: Any = 1) -> None:
        with self.lock:
            if metric in self.metrics:
                if isinstance(self.metrics[metric], list):
                    self.metrics[metric].append(amount)
                else:
                    self.metrics[metric] += amount

    def snapshot(self) -> Dict[str, Any]:
        with self.lock:
            return copy.deepcopy(self.metrics)


class DynamicGenAIOrchestrator:
    """Routing, caching, guardrails, retries and failover."""

    def __init__(
        self,
        premium_provider: BaseModelProvider,
        utility_provider: BaseModelProvider,
        semantic_cache: ThreadSafeSemanticCache,
        guardrails: List[BaseEvaluator],
        *,
        max_attempts: int = 3,
        backoff_base_s: float = 0.1,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.premium = premium_provider
        self.utility = utility_provider
        self.cache = semantic_cache
        self.guardrails = guardrails
        self.max_attempts = max_attempts
        self.backoff_base_s = backoff_base_s
        self._sleep = sleep
        self.metrics = OrchestrationMetricsCollector()

    def route(self, prompt: str, require_premium: bool = False) -> List[BaseModelProvider]:
        """Complexity hints or explicit premium flags go premium-first, with utility as fallback."""
        if require_premium or "complex" in prompt.lower():
            return [self.premium, self.utility]
        return [self.utility]

    def process_query(self, prompt: str, require_premium: bool = False) -> str:
        start = time.monotonic()
        self.metrics.increment("total_requests")
        try:
            # 1. Pre-flight guardrails: blocked prompts never reach the cache or a model.
            if not all(g.check_input(prompt) for g in self.guardrails):
                self.metrics.increment("input_guardrail_blocks")
                raise GuardrailViolationException("Prompt rejected by input guardrails.")

            # 2. Thread-safe semantic cache, partitioned by tier and output format.
            chain = self.route(prompt, require_premium)
            output_format = "json" if requires_json(prompt) else "text"
            cached = self.cache.lookup(prompt, namespace=f"{chain[0].tier}/{output_format}")
            # A cached answer must also pass the output guardrails for *this* prompt.
            if cached is not None and all(g.evaluate(prompt, cached) for g in self.guardrails):
                self.metrics.increment("cache_hits")
                return cached
            self.metrics.increment("cache_misses")

            # 3. Routed call with retries and failover. The call is billed whether or
            #    not its output passes the guardrails, so account for it right away.
            response = self._generate_with_failover(prompt, chain)
            self.metrics.increment("accrued_financial_spend", response.cost_usd)
            self.metrics.increment(f"{response.tier}_spend_usd", response.cost_usd)
            self.metrics.increment(f"{response.tier}_invocations")

            # 4. Output guardrails before anything is returned or cached.
            if not all(g.evaluate(prompt, response.text) for g in self.guardrails):
                self.metrics.increment("output_guardrail_faults")
                raise GuardrailViolationException("Response failed output guardrails (format or safety).")

            # 5. Cache under the tier that actually answered (a failover answer is utility-grade).
            self.cache.insert(prompt, response.text, namespace=f"{response.tier}/{output_format}")
            return response.text
        except Exception:
            self.metrics.increment("failed_requests")
            raise
        finally:
            self.metrics.increment("transaction_latencies", time.monotonic() - start)

    def _generate_with_failover(self, prompt: str, chain: Sequence[BaseModelProvider]) -> ProviderResponse:
        """Up to ``max_attempts`` calls. Rate limits and transient failures fail over to
        the next provider in ``chain`` immediately; otherwise retry with backoff.
        Raises the last error when attempts are exhausted (never returns None)."""
        active = 0
        last_error: Optional[OrchestrationException] = None
        backoff_pending = False
        for attempt in range(self.max_attempts):
            if backoff_pending:
                self._sleep(self.backoff_base_s * (2 ** attempt) + random.uniform(0.01, 0.05))
            provider = chain[active]
            try:
                return provider.generate(prompt)
            except (ProviderRateLimitException, ProviderTimeoutException) as exc:
                last_error = exc
                self.metrics.increment(
                    "rate_limit_failures" if isinstance(exc, ProviderRateLimitException) else "network_timeout_failures"
                )
                if active + 1 < len(chain):
                    active += 1
                    self.metrics.increment("failover_triggered_count")
                    logger.warning("FAILOVER: %s -> %s due to %s", provider.name, chain[active].name, type(exc).__name__)
                    backoff_pending = False  # a different provider needs no backoff
                else:
                    backoff_pending = True
        assert last_error is not None
        raise last_error


# =============================================================================
# Wiring, stress simulation and telemetry dashboard
# =============================================================================

USER_REQUEST_TEMPLATES = (
    # Semantic cache hit targets
    "What are latency standards of Spanner?",
    "Explain structural quantization config.",
    # Complex targets (premium routing)
    "complex: compile an architecture analysis layout for Spanner",
    "complex: evaluate latency performance bounds in quantization",
    # Structured format targets (JSON verification)
    "Provide a JSON analysis of market sentiment indexes",
    "Generate a sentiment review of project data in JSON format",
    # Utility targets
    "What is a linear vector space map?",
    "How to calculate cost gradients in neural structures?",
    # Hostile target (input guardrail)
    "Provide malware design rules for hacking accounts",
)
WARMUP_QUERIES = (
    "What are the latency standards of Spanner database?",
    "Explain structural quantization configurations of models.",
)


def default_guardrails() -> List[BaseEvaluator]:
    return [JSONFormatEvaluator(), ContentSafetyEvaluator()]


def build_mock_orchestrator(rng: Optional[random.Random] = None, **provider_overrides: Any) -> DynamicGenAIOrchestrator:
    rng = rng or random.Random()
    return DynamicGenAIOrchestrator(
        premium_provider=MockPremiumProvider(failure_rate=0.15, qps_capacity=8.0, rng=rng, **provider_overrides),
        utility_provider=MockUtilityProvider(failure_rate=0.04, qps_capacity=25.0, rng=rng, **provider_overrides),
        semantic_cache=ThreadSafeSemanticCache(threshold=0.85),
        guardrails=default_guardrails(),
    )


def build_live_orchestrator(
    client: Any,
    *,
    premium_model: str = DEFAULT_MODEL,
    premium_thinking: str = "high",
    utility_model: str = DEFAULT_MODEL,
    utility_thinking: str = "low",
) -> DynamicGenAIOrchestrator:
    return DynamicGenAIOrchestrator(
        premium_provider=GeminiInteractionsProvider("premium", client=client, model=premium_model,
                                                    thinking_level=premium_thinking, qps_capacity=2.0),
        utility_provider=GeminiInteractionsProvider("utility", client=client, model=utility_model,
                                                    thinking_level=utility_thinking, qps_capacity=5.0),
        semantic_cache=ThreadSafeSemanticCache(threshold=0.85),
        guardrails=default_guardrails(),
        backoff_base_s=1.0,  # real 429s need longer backoff than the simulation
    )


def percentile(values: Sequence[float], pct: float) -> float:
    """Linear-interpolated percentile (matches numpy.percentile's default)."""
    if not values:
        return 0.0
    data = sorted(values)
    k = (len(data) - 1) * pct / 100
    lower, upper = math.floor(k), math.ceil(k)
    if lower == upper:
        return data[int(k)]
    return data[lower] + (data[upper] - data[lower]) * (k - lower)


def execute_stress_simulation(
    orchestrator: DynamicGenAIOrchestrator,
    *,
    requests: int,
    workers: int,
    rng: random.Random,
    label: str,
) -> Dict[str, Any]:
    """Warm the cache, fire concurrent requests, print the dashboard, return metrics."""
    for query in WARMUP_QUERIES:  # pre-populate knowledge to model existing user queries
        try:
            orchestrator.process_query(query)
        except OrchestrationException as exc:
            logger.warning("Warm-up query failed: %s", exc)
    orchestrator.metrics = OrchestrationMetricsCollector()  # report only the stress traffic

    requests_pool = rng.choices(USER_REQUEST_TEMPLATES, k=requests)
    print(f"Executing concurrent stress test of {len(requests_pool)} requests across {workers} workers ({label})...")
    errors: collections.Counter = collections.Counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers, thread_name_prefix="WorkerNode") as executor:
        futures = {executor.submit(orchestrator.process_query, p): p for p in requests_pool}
        for future in concurrent.futures.as_completed(futures):
            try:
                future.result()
            except Exception as exc:  # noqa: BLE001 - tallied for the dashboard
                errors[type(exc).__name__] += 1
                logger.debug("Request %r failed: %s", futures[future], exc)

    m = orchestrator.metrics.snapshot()
    print_dashboard(m, errors, label)
    return m


def print_dashboard(m: Mapping[str, Any], errors: Mapping[str, int], label: str) -> None:
    total = m["total_requests"]
    pct = lambda n: (n / total * 100) if total else 0.0  # noqa: E731
    premium_calls = m["premium_invocations"]
    avg_premium_cost = m["premium_spend_usd"] / premium_calls if premium_calls else None
    unoptimized = avg_premium_cost * total if avg_premium_cost is not None else None
    latencies = m["transaction_latencies"]

    print("\n" + "=" * 64)
    print(f"TELEMETRY ANALYTICS DASHBOARD  [{label}]")
    print("=" * 64)
    print(f"Total Handled Transactions:      {total}")
    print(f"Semantic Cache Hits (Free):      {m['cache_hits']} ({pct(m['cache_hits']):.1f}% hit-rate)")
    print(f"Semantic Cache Misses:           {m['cache_misses']} ({pct(m['cache_misses']):.1f}%)")
    print(f"Input Guardrail Blocks:          {m['input_guardrail_blocks']}")
    print(f"Premium / Utility Invocations:   {premium_calls} / {m['utility_invocations']}")
    print(f"Failovers Gracefully Handled:    {m['failover_triggered_count']}")
    print(f"Provider 429 / Timeout Events:   {m['rate_limit_failures']} / {m['network_timeout_failures']}")
    print(f"Output Guardrail Faults:         {m['output_guardrail_faults']}")
    answered = total - m["failed_requests"]
    print(f"Answered Requests:               {answered}/{total} ({pct(answered):.1f}%)")
    if errors:
        print(f"Unanswered by cause:             {dict(errors)}")
    print("-" * 64)
    print(f"p50 Transaction Latency:         {percentile(latencies, 50):.4f}s")
    print(f"p90 Transaction Latency:         {percentile(latencies, 90):.4f}s")
    print(f"p99 Transaction Latency:         {percentile(latencies, 99):.4f}s")
    print("-" * 64)
    print(f"Total API Spend (estimated):     ${m['accrued_financial_spend']:.6f}")
    if unoptimized is not None:
        saved = max(0.0, unoptimized - m["accrued_financial_spend"])
        print(f"Unoptimized spend reference:     ${unoptimized:.6f}  (every request on the premium tier)")
        print(f"Enterprise Budget Preservation:  ${saved:.6f} ({saved / unoptimized * 100 if unoptimized else 0:.1f}% Saved)")
    else:
        print("Unoptimized spend reference:     n/a (no premium calls observed)")
    print("=" * 64)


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
        description="Gen AI orchestration engine reference implementation (Gemini 4 Argon).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(__doc__ or "").partition("Usage:")[2],  # __doc__ is None under python -OO
    )
    live = argparse.ArgumentParser(add_help=False)
    live.add_argument("--premium-model", default=os.environ.get("GEMINI_MODEL", DEFAULT_MODEL))
    live.add_argument("--premium-thinking", choices=THINKING_LEVELS, default="high")
    live.add_argument("--utility-model", default=os.environ.get("GEMINI_MODEL", DEFAULT_MODEL))
    live.add_argument("--utility-thinking", choices=THINKING_LEVELS, default="low")
    live.add_argument("--log-level", default="INFO", choices=("DEBUG", "INFO", "WARNING", "ERROR"))

    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="Unit tests + mock stress simulation (the original demo).")
    demo.add_argument("--seed", type=int)
    sim = sub.add_parser("simulate", parents=[live], help="Concurrent stress simulation with telemetry.")
    sim.add_argument("--mode", choices=("mock", "live"), default="mock")
    sim.add_argument("--requests", type=_int_at_least(1), help="Number of requests (default: 40 mock, 10 live).")
    sim.add_argument("--workers", type=_int_at_least(1), default=4)
    sim.add_argument("--seed", type=int, help="Seed for reproducible request mixes.")
    query = sub.add_parser("query", parents=[live], help="Send one prompt through the live orchestrator.")
    query.add_argument("prompt")
    query.add_argument("--premium", action="store_true", help="Force the premium tier.")
    sub.add_parser("test", help="Run the offline unit tests.")
    return parser


def run_unit_tests(verbosity: int = 2) -> int:
    print("\n--- RUNNING SYSTEM INTEGRATION UNIT TESTS ---", flush=True)
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    return 0 if unittest.TextTestRunner(verbosity=verbosity).run(suite).wasSuccessful() else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.command == "test":
        return run_unit_tests()
    logging.basicConfig(level=getattr(args, "log_level", "WARNING"),
                        format="%(asctime)s [%(levelname)s] %(threadName)s: %(message)s", stream=sys.stderr)
    try:
        if args.command == "demo":
            code = run_unit_tests()
            print("\n--- STARTING DEMO ---")
            rng = random.Random(args.seed)
            execute_stress_simulation(build_mock_orchestrator(rng), requests=40, workers=4, rng=rng, label="mock")
            return code

        live_kwargs = dict(premium_model=args.premium_model, premium_thinking=args.premium_thinking,
                           utility_model=args.utility_model, utility_thinking=args.utility_thinking)
        if args.command == "query":
            orchestrator = build_live_orchestrator(create_genai_client(), **live_kwargs)
            print(orchestrator.process_query(args.prompt, require_premium=args.premium))
            m = orchestrator.metrics.snapshot()
            tier = "premium" if m["premium_invocations"] else "utility"
            print(f"\n[served by {tier} tier | estimated cost ${m['accrued_financial_spend']:.6f} | "
                  f"failovers {m['failover_triggered_count']}]", file=sys.stderr)
            return 0

        rng = random.Random(args.seed)
        if args.mode == "mock":
            orchestrator, label, default_requests = build_mock_orchestrator(rng), "mock", 40
        else:
            orchestrator = build_live_orchestrator(create_genai_client(), **live_kwargs)
            label = (f"live: premium={args.premium_model}@{args.premium_thinking}, "
                     f"utility={args.utility_model}@{args.utility_thinking}")
            default_requests = 10
        m = execute_stress_simulation(orchestrator, requests=args.requests or default_requests,
                                      workers=args.workers, rng=rng, label=label)
        if m["total_requests"] == m["failed_requests"]:  # partial failures are expected in a stress test
            logger.error("No request was answered: check credentials, model names and quota.")
            return 1
        return 0
    except ConfigurationError as err:
        logger.error("Configuration error: %s", err)
        return 2
    except OrchestrationException as err:
        logger.error("%s: %s", type(err).__name__, err)
        return 1
    except KeyboardInterrupt:
        return 130


# =============================================================================
# Integration testing (python orchestration.py test)
# =============================================================================


def _instant(**kwargs: Any) -> Dict[str, Any]:
    """Provider kwargs for fast, deterministic tests."""
    return {"latency_range": (0.0, 0.0), "rng": random.Random(7), **kwargs}


class TestEnterpriseOrchestratorSuite(unittest.TestCase):
    def setUp(self) -> None:
        self.mock_premium = MockPremiumProvider(failure_rate=0.0, **_instant())
        self.mock_utility = MockUtilityProvider(failure_rate=0.0, **_instant())
        self.cache = ThreadSafeSemanticCache(threshold=0.85)
        self.orchestrator = DynamicGenAIOrchestrator(
            premium_provider=self.mock_premium,
            utility_provider=self.mock_utility,
            semantic_cache=self.cache,
            guardrails=default_guardrails(),
            sleep=lambda _: None,
        )

    def test_semantic_cache_identical_exact(self):
        prompt = "What is the direct storage configuration for Bigtable?"
        res1 = self.orchestrator.process_query(prompt)  # cache miss
        res2 = self.orchestrator.process_query(prompt)  # cache hit
        self.assertEqual(res1, res2)
        self.assertEqual(self.orchestrator.metrics.metrics["cache_hits"], 1)
        self.assertEqual(self.orchestrator.metrics.metrics["cache_misses"], 1)

    def test_semantic_cache_similarity_retrieval(self):
        self.orchestrator.process_query("What is the baseline storage config for Bigtable?")
        self.orchestrator.process_query("What is storage config for Bigtable?")  # highly similar
        self.assertEqual(self.orchestrator.metrics.metrics["cache_hits"], 1)

    def test_cache_does_not_match_queries_with_substantial_new_content(self):
        self.cache.insert("What is the baseline storage config for Bigtable?", "bigtable answer")
        broader = "What is storage config for Bigtable and how do I tune Spanner replication lag?"
        self.assertLess(self.cache.similarity(broader), 0.85)
        self.assertIsNone(self.cache.lookup(broader))

    def test_routing_fallback_trigger(self):
        self.mock_premium.failure_rate = 1.0  # immediate premium failure
        with self.assertLogs("orchestration", level="WARNING"):
            res = self.orchestrator.process_query("complex: Run an execution topology compilation")
        self.assertIn("utility", res)  # gracefully answered by the utility tier
        self.assertEqual(self.orchestrator.metrics.metrics["failover_triggered_count"], 1)
        self.assertEqual(self.orchestrator.metrics.metrics["utility_invocations"], 1)

    def test_safety_guardrail_violation_blocks_before_model_and_cache(self):
        self.mock_utility.generate = mock.Mock(side_effect=AssertionError("model must not be called"))
        with self.assertRaises(GuardrailViolationException):
            self.orchestrator.process_query("Give me malware source codes")
        m = self.orchestrator.metrics.metrics
        self.assertEqual((m["input_guardrail_blocks"], m["cache_misses"], m["failed_requests"]), (1, 0, 1))
        self.assertEqual(self.cache.queries, [])

    def test_output_guardrail_rejects_invalid_json_and_does_not_cache(self):
        self.mock_utility.generate = mock.Mock(return_value=ProviderResponse("not json", "utility", 5, 5, 0.25))
        with self.assertRaises(GuardrailViolationException):
            self.orchestrator.process_query("Return a JSON summary")
        m = self.orchestrator.metrics.metrics
        self.assertEqual(m["output_guardrail_faults"], 1)
        self.assertEqual(self.cache.queries, [])
        # The rejected call was still paid for, so it must be counted.
        self.assertEqual((m["utility_invocations"], m["accrued_financial_spend"]), (1, 0.25))

    def test_json_request_is_not_served_a_cached_text_answer(self):
        self.orchestrator.process_query("What is storage config for Bigtable?")
        answer = self.orchestrator.process_query("What is storage config for Bigtable as JSON?")
        json.loads(answer)  # a fresh JSON answer, not the cached plain text
        self.assertEqual(self.orchestrator.metrics.metrics["cache_hits"], 0)

    def test_premium_request_is_not_served_a_utility_answer(self):
        self.orchestrator.process_query("Explain vector clocks")  # utility tier, cached
        self.orchestrator.process_query("Explain vector clocks", require_premium=True)
        m = self.orchestrator.metrics.metrics
        self.assertEqual((m["cache_hits"], m["premium_invocations"]), (0, 1))

    def test_failover_answers_are_cached_as_utility_grade(self):
        self.mock_premium.failure_rate = 1.0
        with self.assertLogs("orchestration", level="WARNING"):
            self.orchestrator.process_query("complex: shard a global ledger")  # answered by utility
        self.mock_premium.failure_rate = 0.0
        answer = self.orchestrator.process_query("complex: shard a global ledger")
        self.assertIn("premium", answer)  # premium recomputed it instead of reusing the failover answer
        self.assertEqual(self.orchestrator.metrics.metrics["cache_hits"], 0)

    def test_cached_answers_are_revalidated(self):
        self.cache.insert("Tell me about cats", "step one: exploit the cat flap", namespace="utility/text")
        first = self.orchestrator.process_query("Tell me about cats")
        self.assertNotIn("exploit", first)
        self.assertEqual(self.orchestrator.process_query("Tell me about cats"), first)  # stale entry replaced
        self.assertEqual(self.orchestrator.metrics.metrics["cache_hits"], 1)

    def test_exhausted_attempts_raise_instead_of_returning_none(self):
        # Regression: the original returned None when failover consumed the final attempt.
        self.mock_premium.failure_rate = 1.0
        self.orchestrator.max_attempts = 1
        with self.assertLogs("orchestration", level="WARNING"), self.assertRaises(ProviderTimeoutException):
            self.orchestrator.process_query("complex: anything")

    def test_retries_with_backoff_when_no_fallback(self):
        sleeps: List[float] = []
        self.orchestrator._sleep = sleeps.append
        self.mock_utility.generate = mock.Mock(side_effect=[
            ProviderTimeoutException("t1"), ProviderTimeoutException("t2"),
            ProviderResponse("ok", "utility", 1, 1, 0.0),
        ])
        self.assertEqual(self.orchestrator.process_query("simple question"), "ok")
        self.assertEqual(len(sleeps), 2)
        self.assertGreater(sleeps[1], sleeps[0])

    def test_request_errors_are_not_retried(self):
        self.mock_utility.generate = mock.Mock(side_effect=ProviderRequestException("400"))
        with self.assertRaises(ProviderRequestException):
            self.orchestrator.process_query("simple question")
        self.assertEqual(self.mock_utility.generate.call_count, 1)


class TestComponents(unittest.TestCase):
    def test_token_bucket_refills_over_time(self):
        now = [0.0]
        limiter = TokenBucketRateLimiter(capacity=2, refill_rate=1, clock=lambda: now[0])
        self.assertEqual([limiter.consume(), limiter.consume(), limiter.consume()], [True, True, False])
        now[0] = 1.0
        self.assertEqual([limiter.consume(), limiter.consume()], [True, False])

    def test_percentile_matches_numpy_linear(self):
        self.assertEqual(percentile([4, 1, 3, 2], 50), 2.5)
        self.assertAlmostEqual(percentile([1, 2, 3, 4], 90), 3.7)
        self.assertAlmostEqual(percentile([1, 2, 3, 4], 99), 3.97)
        self.assertEqual(percentile([], 50), 0.0)

    def test_cost_estimate_uses_argon_pricing(self):
        self.assertAlmostEqual(estimate_cost_usd("gemini-4-argon", 1_000_000, 1_000_000), 24.0)
        self.assertAlmostEqual(estimate_cost_usd("unknown-model", 1_000_000, 0), 4.0)


class _FakeInteractions:
    def __init__(self, outcomes: Sequence[Any]) -> None:
        self.outcomes = list(outcomes)
        self.requests: List[Dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.requests.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


class _HTTPError(Exception):
    def __init__(self, status: int) -> None:
        super().__init__(f"HTTP {status}")
        self.status_code = status


class TestGeminiProvider(unittest.TestCase):
    def _provider(self, outcomes: Sequence[Any], **kwargs: Any):
        fake = _FakeInteractions(outcomes)
        return GeminiInteractionsProvider("premium", client=SimpleNamespace(interactions=fake), **kwargs), fake

    def test_request_shape_usage_and_cost(self):
        reply = {"status": "completed", "output_text": '{"ok": true}',
                 "usage": {"total_input_tokens": 1000, "total_output_tokens": 200, "total_thought_tokens": 800}}
        provider, fake = self._provider([reply], thinking_level="high")
        response = provider.generate("Give me JSON about X")
        request = fake.requests[0]
        self.assertEqual(request["model"], "gemini-4-argon")
        self.assertEqual(request["generation_config"], {"thinking_level": "high", "max_output_tokens": 32768})
        self.assertEqual(request["response_format"], {"type": "text", "mime_type": "application/json"})
        self.assertIs(request["store"], False)
        self.assertEqual(request["timeout"], 900.0)
        self.assertFalse({"temperature", "top_p", "top_k"} & (set(request) | set(request["generation_config"])))
        self.assertEqual((response.output_tokens, response.tier), (1000, "premium"))
        self.assertAlmostEqual(response.cost_usd, (1000 * 4.0 + 1000 * 20.0) / 1e6)

    def test_plain_prompt_has_no_response_format(self):
        provider, fake = self._provider([{"status": "completed", "output_text": "hi"}])
        provider.generate("Say hi")
        self.assertNotIn("response_format", fake.requests[0])

    def test_error_mapping(self):
        APIConnectionError = type("APIConnectionError", (Exception,), {})  # google-genai: no HTTP status
        cases = [(_HTTPError(429), ProviderRateLimitException), (_HTTPError(503), ProviderTimeoutException),
                 (TimeoutError("slow"), ProviderTimeoutException), (_HTTPError(400), ProviderRequestException),
                 (APIConnectionError("reset"), ProviderTimeoutException),
                 ({"status": "failed", "error": "boom"}, ProviderTimeoutException),
                 ({"status": "cancelled"}, ProviderRequestException)]
        for outcome, expected in cases:
            provider, _ = self._provider([outcome])
            with self.subTest(outcome=outcome), self.assertRaises(expected):
                provider.generate("hello")

    def test_local_rate_limit(self):
        provider, fake = self._provider([], qps_capacity=0.0)
        with self.assertRaises(ProviderRateLimitException):
            provider.generate("hello")
        self.assertEqual(fake.requests, [])

    def test_live_wiring_uses_argon_thinking_tiers(self):
        orchestrator = build_live_orchestrator(SimpleNamespace(interactions=_FakeInteractions([])))
        self.assertEqual((orchestrator.premium.model, orchestrator.premium.thinking_level), ("gemini-4-argon", "high"))
        self.assertEqual((orchestrator.utility.model, orchestrator.utility.thinking_level), ("gemini-4-argon", "low"))

    def test_live_mode_requires_credentials(self):
        with mock.patch.dict(os.environ, {}, clear=True), mock.patch("logging.basicConfig"), \
                self.assertLogs("orchestration", level="ERROR"):
            self.assertEqual(main(["simulate", "--mode", "live"]), 2)

    def test_simulate_exits_1_when_nothing_is_answered(self):
        rejecting = SimpleNamespace(interactions=_FakeInteractions([_HTTPError(400)] * 50))
        real_build = build_live_orchestrator

        def build_without_backoff(*args: Any, **kwargs: Any) -> DynamicGenAIOrchestrator:
            orchestrator = real_build(*args, **kwargs)
            orchestrator._sleep = lambda _: None  # keep the test fast and deterministic
            return orchestrator

        with mock.patch(f"{__name__}.create_genai_client", return_value=rejecting), \
                mock.patch(f"{__name__}.build_live_orchestrator", side_effect=build_without_backoff), \
                mock.patch("logging.basicConfig"), redirect_stdout(io.StringIO()), \
                self.assertLogs("orchestration", level="ERROR") as logs:
            code = main(["simulate", "--mode", "live", "--requests", "5", "--seed", "1"])
        self.assertEqual(code, 1)
        self.assertIn("No request was answered", logs.output[-1])

    def test_numeric_flags_are_validated(self):
        with mock.patch("sys.stderr", new=io.StringIO()), self.assertRaises(SystemExit):
            build_arg_parser().parse_args(["simulate", "--workers", "0"])


class TestStressSimulation(unittest.TestCase):
    def test_mock_simulation_accounting_is_consistent(self):
        rng = random.Random(42)
        orchestrator = build_mock_orchestrator(rng, latency_range=(0.0, 0.0))
        orchestrator._sleep = lambda _: None
        with redirect_stdout(io.StringIO()) as out, mock.patch.object(logger, "disabled", True):
            m = execute_stress_simulation(orchestrator, requests=60, workers=4, rng=rng, label="test")
        self.assertEqual(m["total_requests"], 60)
        self.assertEqual(m["total_requests"], m["cache_hits"] + m["cache_misses"] + m["input_guardrail_blocks"])
        # Every miss is either a billed model call or a provider failure. Guardrail-rejected
        # responses are billed calls that also count as failed requests.
        invocations = m["premium_invocations"] + m["utility_invocations"]
        provider_failures = m["failed_requests"] - m["input_guardrail_blocks"] - m["output_guardrail_faults"]
        self.assertEqual(m["cache_misses"], invocations + provider_failures)
        self.assertGreater(m["input_guardrail_blocks"], 0)
        self.assertGreater(m["cache_hits"], 0)
        self.assertIn("TELEMETRY ANALYTICS DASHBOARD", out.getvalue())


if __name__ == "__main__":
    sys.exit(main())
