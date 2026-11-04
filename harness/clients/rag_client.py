"""
Robust HTTP client adapter for communicating with target RAG APIs.

Implements exponential backoff via tenacity, custom exception mapping,
latency tracking, and automatic citation normalization.
"""

import logging
import math
import time
from collections.abc import Callable
from typing import Any
from urllib.parse import urlparse

import httpx
from tenacity import (
    RetryCallState,
    before_sleep_log,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from harness.clients.contracts import RAGResponse, normalize_target_response
from harness.exceptions import (
    RAGConnectionError,
    RAGResponseError,
    RAGTimeoutError,
)

logger = logging.getLogger(__name__)

_RETRYABLE_STATUS_CODES = frozenset({429, 502, 503})


class _RetryableHTTPError(RAGResponseError):
    """Internal retryable HTTP error marker preserving response status, body, and Retry-After."""

    def __init__(
        self,
        message: str,
        status_code: int,
        response_body: str | None = None,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message=message, status_code=status_code, response_body=response_body)
        self.retry_after = retry_after


def _parse_retry_after(header_value: str | None) -> float | None:
    """Parse numeric Retry-After header seconds if finite and non-negative."""
    if not header_value:
        return None
    try:
        seconds = float(header_value.strip())
    except ValueError:
        return None
    if math.isfinite(seconds) and seconds >= 0.0:
        return seconds
    return None


def _build_retry_wait(backoff_factor: float) -> Callable[[RetryCallState], float]:
    """Create a Tenacity wait callback honoring Retry-After (capped at 60s) before exponential backoff."""
    exponential_wait = wait_exponential(
        multiplier=1,
        exp_base=backoff_factor,
        min=1,
        max=30,
    )

    def _wait(retry_state: RetryCallState) -> float:
        exc = retry_state.outcome.exception() if retry_state.outcome is not None else None
        if isinstance(exc, _RetryableHTTPError) and exc.retry_after is not None:
            return min(exc.retry_after, 60.0)
        return exponential_wait(retry_state)

    return _wait


class RAGClient:
    """
    HTTP client for querying and checking health of the target RAG system.

    Treats the target RAG deployment as a black-box service. Incoming citations
    are mapped into normalized RetrievedChunk DTOs immediately at the client boundary.
    """

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000",
        api_key: str | None = None,
        timeout_seconds: float = 30.0,
        max_retries: int = 3,
        retry_backoff_factor: float = 1.5,
        http_client: httpx.Client | None = None,
        adapter: str = "auto",
        cache_flush_endpoint: str | None = None,
        send_no_cache_on_cold: bool = False,
        default_payload: dict[str, Any] | None = None,
    ) -> None:
        """
        Initialize the RAG client adapter.

        :param base_url: Target API root URL (e.g., https://your-api.example.com).
        :param api_key: Optional API key sent via X-API-Key header.
        :param timeout_seconds: Network read/write timeout in seconds.
        :param max_retries: Maximum retry attempts after the initial request.
        :param retry_backoff_factor: Exponential backoff base factor.
        :param http_client: Injected httpx.Client for testing or lifecycle reuse.
        :param adapter: Adapter mode: 'auto', 'citebase', or 'stub'.
        :param cache_flush_endpoint: Optional HTTP POST endpoint for cold-run cache invalidation.
        :param send_no_cache_on_cold: Whether cold passes should send Cache-Control: no-cache.
        :param default_payload: Optional default query parameters merged into every POST /query payload.
        """
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds
        self.max_retries = max(0, max_retries)
        self.retry_backoff_factor = max(1.0, retry_backoff_factor)
        self.cache_flush_endpoint = cache_flush_endpoint
        self.send_no_cache_on_cold = send_no_cache_on_cold
        self.default_payload: dict[str, Any] = dict(default_payload) if default_payload else {}

        self.requested_adapter: str = adapter
        if adapter == "auto" and (
            urlparse(self.base_url).port == 8001 or "/fake" in self.base_url or "/stub" in self.base_url
        ):
            self.adapter = "stub"
        else:
            self.adapter = adapter

        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if self.api_key:
            headers["X-API-Key"] = self.api_key

        self._client: httpx.Client = http_client or httpx.Client(
            base_url=self.base_url,
            headers=headers,
            timeout=httpx.Timeout(self.timeout_seconds),
        )
        self._owns_client = http_client is None

    def __enter__(self) -> "RAGClient":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Release underlying HTTP client connections."""
        if self._owns_client:
            self._client.close()

    def check_health(self) -> bool:
        """
        Perform a liveness check against the target's /health endpoint.

        :return: True if the service responds with HTTP 200 OK.
        :raises RAGConnectionError: If the server is unreachable.
        :raises RAGResponseError: If the server responds with an error code.
        """
        url = f"{self.base_url}/health"
        logger.info("Executing health check against %s", url)

        try:
            response = self._client.get(url)
            if response.status_code == 200:
                logger.info("Target service at %s is healthy.", self.base_url)
                return True
            logger.error("Health check failed with HTTP %d: %s", response.status_code, response.text)
            raise RAGResponseError(
                message=f"Health check failed with HTTP {response.status_code}",
                status_code=response.status_code,
                response_body=response.text,
            )
        except httpx.ConnectError as e:
            logger.error("Failed to connect to target at %s: %s", url, e)
            raise RAGConnectionError(f"Cannot connect to target service at {url}: {e}") from e
        except httpx.TimeoutException as e:
            logger.error("Health check timed out after %.1fs: %s", self.timeout_seconds, e)
            raise RAGTimeoutError(f"Health check timed out after {self.timeout_seconds}s") from e
        except httpx.RequestError as e:
            logger.error("Request error during health check: %s", e)
            raise RAGConnectionError(f"Target health check request error: {e}") from e

    def flush_cache(self) -> bool:
        """
        Trigger target cache invalidation strictly via a configured black-box HTTP endpoint.

        Returns True if a configured HTTP cache-flush endpoint responded with 2xx;
        otherwise logs a notice and returns False without bypassing the HTTP boundary.
        """
        if not self.cache_flush_endpoint:
            logger.info(
                "No HTTP cache_flush_endpoint configured; skipping explicit cache flush%s.",
                " (cold pass will send Cache-Control: no-cache)" if self.send_no_cache_on_cold else "",
            )
            return False

        endpoint = self.cache_flush_endpoint.strip()
        url = endpoint if endpoint.startswith(("http://", "https://")) else f"{self.base_url}/{endpoint.lstrip('/')}"
        try:
            response = self._client.post(url)
            if 200 <= response.status_code < 300:
                logger.info("Successfully triggered HTTP cache flush via %s", url)
                return True
            logger.warning(
                "HTTP cache flush endpoint %s returned status %d: %s",
                url,
                response.status_code,
                response.text[:200],
            )
            return False
        except httpx.RequestError as e:
            logger.warning("Failed to invoke HTTP cache flush endpoint %s: %s", url, e)
            return False

    def query(
        self,
        question: str,
        collection_name: str | None = None,
        filters: dict[str, Any] | None = None,
        extra_payload: dict[str, Any] | None = None,
        extra_headers: dict[str, str] | None = None,
    ) -> RAGResponse:
        """
        Execute a query against the target system's POST /query endpoint.

        Times the request duration, executes retries on transient faults,
        and translates citations into normalized RetrievedChunk DTOs.

        :param question: The test query to evaluate.
        :param collection_name: Optional collection/tenant scope.
        :param filters: Optional metadata filters.
        :param extra_payload: Additional vendor-specific payload arguments.
        :param extra_headers: Optional per-request HTTP headers (e.g. Cache-Control: no-cache).
        :return: Normalized RAGResponse DTO.
        """
        if not question or not question.strip():
            raise ValueError("Query question cannot be empty or whitespace.")

        payload: dict[str, Any] = {"question": question.strip()}
        if collection_name:
            payload["collection_name"] = collection_name
        if filters:
            payload["filters"] = filters
        if self.default_payload:
            payload.update(self.default_payload)
        if extra_payload:
            payload.update(extra_payload)

        url = f"{self.base_url}/query"
        logger.info(
            "Querying target %s with question: %s (enable_rerank=%s)",
            url,
            question[:60],
            payload.get("enable_rerank"),
        )

        return self._execute_query_with_retry(url, payload, extra_headers=extra_headers)

    def _execute_query_with_retry(
        self,
        url: str,
        payload: dict[str, Any],
        extra_headers: dict[str, str] | None = None,
    ) -> RAGResponse:
        """
        Execute an HTTP POST query with tenacity-managed retries.

        Retry strategy:
        - Executes up to `max_retries + 1` total attempts (`stop_after_attempt(max_retries + 1)`).
        - Retries on transient network errors (`httpx.ConnectError`, `ReadTimeout`,
          `ConnectTimeout`, `NetworkError`) and transient HTTP status codes (429, 502, 503).
        - Uses exponential backoff with base `retry_backoff_factor`.
        - After retry exhaustion, maps httpx exceptions into `RAGConnectionError` /
          `RAGTimeoutError` and retryable HTTP errors into `RAGResponseError`.
        """
        total_attempts = self.max_retries + 1

        @retry(
            reraise=True,
            stop=stop_after_attempt(total_attempts),
            wait=_build_retry_wait(self.retry_backoff_factor),
            retry=retry_if_exception_type(
                (
                    httpx.ConnectError,
                    httpx.ReadTimeout,
                    httpx.ConnectTimeout,
                    httpx.NetworkError,
                    _RetryableHTTPError,
                )
            ),
            before_sleep=before_sleep_log(logger, logging.WARNING),
        )
        def _send() -> RAGResponse:
            start_time = time.perf_counter()
            response = self._client.post(url, json=payload, headers=extra_headers)

            latency_ms = (time.perf_counter() - start_time) * 1000.0

            if response.status_code in _RETRYABLE_STATUS_CODES:
                retry_after = _parse_retry_after(response.headers.get("Retry-After"))
                logger.warning(
                    "Retryable HTTP %d from %s (Retry-After=%s). Retrying...",
                    response.status_code,
                    url,
                    retry_after,
                )
                raise _RetryableHTTPError(
                    message=f"Retryable HTTP {response.status_code} from {url}",
                    status_code=response.status_code,
                    response_body=response.text,
                    retry_after=retry_after,
                )

            if response.status_code != 200:
                logger.error(
                    "Query failed with HTTP %d: %s",
                    response.status_code,
                    response.text,
                )
                raise RAGResponseError(
                    message=f"Query failed with HTTP {response.status_code}",
                    status_code=response.status_code,
                    response_body=response.text,
                )

            try:
                raw_json = response.json()
            except Exception as e:
                logger.error(
                    "Malformed JSON response from target: %s",
                    response.text[:200],
                )
                raise RAGResponseError(
                    message=f"Target returned non-JSON response: {e}",
                    status_code=response.status_code,
                    response_body=response.text,
                ) from e

            return normalize_target_response(
                raw_json,
                latency_ms=round(latency_ms, 2),
                adapter=self.adapter,
            )

        try:
            return _send()
        except _RetryableHTTPError as e:
            logger.error(
                "HTTP %s from %s persisted after %d attempts.",
                e.status_code,
                url,
                total_attempts,
            )
            raise RAGResponseError(
                message=str(e),
                status_code=e.status_code,
                response_body=e.response_body,
            ) from e
        except (httpx.ConnectError, httpx.NetworkError) as e:
            logger.error("Network error calling %s after %d attempts: %s", url, total_attempts, e)
            raise RAGConnectionError(f"Network error connecting to {url}: {e}") from e
        except httpx.TimeoutException as e:
            logger.error("Timeout calling %s after %d attempts: %s", url, total_attempts, e)
            raise RAGTimeoutError(f"Request to {url} timed out: {e}") from e
        except httpx.RequestError as e:
            logger.error("HTTP request error calling %s: %s", url, e)
            raise RAGConnectionError(f"HTTP request error: {e}") from e
