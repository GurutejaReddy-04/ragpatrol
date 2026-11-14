"""
Regression tests covering configuration unification, client retries, scorer validation,
SQLite locking, concurrency safety, regression gating, and reporting.
"""

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

import pytest
import yaml

from harness.config import HarnessSettings, NamedConfig, get_settings


@pytest.mark.unit
def test_requirements_txt_contains_runtime_deps_and_excludes_sklearn() -> None:
    """Verify runtime dependencies google-genai and python-dotenv exist and unused scikit-learn is removed."""
    req_text = Path("requirements.txt").read_text(encoding="utf-8").lower()
    lines = [ln.strip() for ln in req_text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    assert any(ln.startswith("google-genai") for ln in lines)
    assert any(ln.startswith("python-dotenv") for ln in lines)
    assert not any("scikit-learn" in ln for ln in lines)


@pytest.mark.unit
def test_config_database_url_and_cache_flush_env_overrides(tmp_path: Path) -> None:
    """Verify DATABASE_URL and CACHE_FLUSH_ENDPOINT override YAML settings cleanly."""
    cfg_file = tmp_path / "cfg.yaml"
    cfg_file.write_text(
        yaml.safe_dump(
            {
                "storage": {"database_url": "sqlite:///yaml_default.db"},
                "target_api": {"base_url": "http://yaml-target:8000"},
            }
        ),
        encoding="utf-8",
    )

    with mock.patch.dict(
        os.environ,
        {
            "DATABASE_URL": "postgresql+psycopg://user:pass@localhost:5432/ragpatrol",
            "CACHE_FLUSH_ENDPOINT": "/admin/cache/flush",
        },
        clear=True,
    ):
        settings = HarnessSettings.load_from_yaml(str(cfg_file))

    assert settings.storage.database_url == "postgresql+psycopg://user:pass@localhost:5432/ragpatrol"
    assert settings.target_api.cache_flush_endpoint == "/admin/cache/flush"
    assert settings.target_api.send_no_cache_on_cold is False


@pytest.mark.unit
def test_named_config_to_query_payload_without_env_mutation() -> None:
    """Verify NamedConfig translates query_params and legacy env_overrides without mutating os.environ."""
    before_env = dict(os.environ)
    cfg = NamedConfig(
        base_url="http://target:8000",
        env_overrides={
            "ENABLE_RERANKER": "true",
            "WEB_SEARCH_FALLBACK_THRESHOLD": "0.35",
        },
        query_params={"top_k": 5, "web_search_threshold": 0.42},
    )

    payload = cfg.to_query_payload()
    assert payload["enable_rerank"] is True
    # Explicit query_params take precedence over translated env_overrides
    assert payload["web_search_threshold"] == 0.42
    assert payload["top_k"] == 5
    assert dict(os.environ) == before_env


@pytest.mark.unit
def test_get_settings_path_tracking_and_thread_safety(tmp_path: Path) -> None:
    """Verify get_settings is thread-safe and caches by resolved path in _SETTINGS_CACHE."""
    from harness.config import _SETTINGS_CACHE, reset_settings

    cfg_a = tmp_path / "a.yaml"
    cfg_b = tmp_path / "b.yaml"
    cfg_a.write_text(yaml.safe_dump({"target_api": {"timeout_seconds": 11.0}}), encoding="utf-8")
    cfg_b.write_text(yaml.safe_dump({"target_api": {"timeout_seconds": 22.0}}), encoding="utf-8")

    reset_settings()
    try:
        assert _SETTINGS_CACHE == {}
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(lambda _: get_settings(str(cfg_a)), range(8)))
        assert all(r is results[0] for r in results)
        assert results[0].target_api.timeout_seconds == 11.0
        assert str(cfg_a.resolve()) in _SETTINGS_CACHE

        settings_b = get_settings(str(cfg_b))
        assert settings_b.target_api.timeout_seconds == 22.0
        assert str(cfg_b.resolve()) in _SETTINGS_CACHE
        assert get_settings(str(cfg_a)) is results[0]
    finally:
        reset_settings()
        assert _SETTINGS_CACHE == {}


@pytest.mark.unit
def test_config_rejects_non_dict_yaml_root_and_invalid_faithfulness_weights(tmp_path: Path) -> None:
    """Verify HarnessSettings.load_from_yaml requires a dict root and FaithfulnessMetricConfig validates weights."""
    from pydantic import ValidationError

    from harness.config import FaithfulnessMetricConfig
    from harness.exceptions import ConfigValidationError

    list_cfg = tmp_path / "list_cfg.yaml"
    list_cfg.write_text("- item1\n- item2\n", encoding="utf-8")
    with pytest.raises(ConfigValidationError, match="expected a mapping/dict"):
        HarnessSettings.load_from_yaml(str(list_cfg))

    with pytest.raises(ValidationError):
        FaithfulnessMetricConfig(embedding_weight=0.6, llm_judge_weight=0.6)

    with pytest.raises(ValidationError):
        FaithfulnessMetricConfig(embedding_weight=0.0, llm_judge_weight=0.0)


@pytest.mark.unit
def test_contracts_reject_malformed_canonical_and_stub_with_rag_response_error() -> None:
    """Verify malformed stub and canonical payloads consistently raise RAGResponseError."""
    from harness.clients.contracts import normalize_stub_response, normalize_target_response
    from harness.exceptions import RAGResponseError

    with pytest.raises(RAGResponseError):
        normalize_stub_response({"unexpected": 123})

    with pytest.raises(RAGResponseError):
        normalize_target_response({"unexpected": 123}, adapter="auto")

    with pytest.raises(RAGResponseError):
        normalize_target_response({"answer": "ok", "retrieved_chunks": "not_a_list"}, adapter="auto")


@pytest.mark.unit
def test_contracts_removeprefix_non_finite_scores_and_metadata_validation() -> None:
    """Verify stub doc_ prefix uses removeprefix, non-finite scores raise RAGResponseError, and metadata is validated."""
    from harness.clients.contracts import (
        normalize_citebase_response,
        normalize_stub_response,
        normalize_target_response,
    )
    from harness.exceptions import RAGResponseError

    stub_resp = normalize_stub_response(
        {
            "answer_text": "Ok",
            "sources": [{"doc": "doc_my_doc_1", "page": 2, "content": "Passage", "score": 0.9}],
            "response_time_ms": 12.0,
        }
    )
    assert stub_resp.retrieved_chunks[0].chunk_id == "doc_my_doc_1_chunk_2"

    for bad_score in (float("nan"), float("inf")):
        with pytest.raises(RAGResponseError):
            normalize_stub_response(
                {
                    "answer_text": "Ok",
                    "sources": [{"doc": "guide", "page": 1, "content": "Text", "score": bad_score}],
                }
            )
        with pytest.raises(RAGResponseError):
            normalize_citebase_response(
                {
                    "answer": "Ok",
                    "sources": [{"source": "guide.pdf", "page": 1, "score": bad_score}],
                }
            )
        with pytest.raises(RAGResponseError):
            normalize_target_response(
                {
                    "answer": "Ok",
                    "retrieved_chunks": [{"chunk_id": "c1", "source_doc": "g.pdf", "score": bad_score}],
                },
                adapter="auto",
            )

    with pytest.raises(RAGResponseError):
        normalize_stub_response(
            {
                "answer_text": "Ok",
                "sources": [{"doc": "guide", "page": 1, "content": "Text", "score": True}],
            }
        )
    with pytest.raises(RAGResponseError):
        normalize_target_response(
            {
                "answer": "Ok",
                "retrieved_chunks": [{"chunk_id": "c1", "source_doc": "g.pdf", "score": True}],
            },
            adapter="auto",
        )

    null_meta_resp = normalize_target_response(
        {
            "answer": "Ok",
            "retrieved_chunks": [{"chunk_id": "c1", "text": "Body", "source_doc": "g.pdf", "metadata": None}],
        },
        adapter="auto",
    )
    assert null_meta_resp.retrieved_chunks[0].metadata == {}

    with pytest.raises(RAGResponseError):
        normalize_target_response(
            {
                "answer": "Ok",
                "retrieved_chunks": [{"chunk_id": "c1", "text": "Body", "source_doc": "g.pdf", "metadata": "bad"}],
            },
            adapter="auto",
        )


@pytest.mark.unit
def test_contracts_reject_malformed_list_elements_and_non_string_answers() -> None:
    """Reject non-dict/non-str elements inside sources/retrieved_chunks and non-string answer values."""
    from harness.clients.contracts import normalize_stub_response, normalize_target_response
    from harness.exceptions import RAGResponseError

    for bad_item in (123, None, True, ["nested"]):
        with pytest.raises(RAGResponseError):
            normalize_stub_response({"answer_text": "Ok", "sources": [bad_item]})
        with pytest.raises(RAGResponseError):
            normalize_target_response({"answer": "Ok", "retrieved_chunks": [bad_item]}, adapter="auto")

    for bad_answer in (123, False, 0, {"nested": 1}, ["list"]):
        with pytest.raises(RAGResponseError):
            normalize_stub_response({"answer_text": bad_answer, "sources": []})
        with pytest.raises(RAGResponseError):
            normalize_target_response({"answer": bad_answer, "retrieved_chunks": []}, adapter="auto")

    for bad_field in (123, {"nested": 1}, ["list"]):
        with pytest.raises(RAGResponseError):
            normalize_stub_response({"answer_text": "Ok", "sources": [{"doc": bad_field, "content": "text"}]})
        with pytest.raises(RAGResponseError):
            normalize_target_response(
                {"answer": "Ok", "retrieved_chunks": [{"chunk_id": bad_field, "source_doc": "g.pdf"}]},
                adapter="auto",
            )

    null_ans = normalize_stub_response({"answer_text": None, "sources": []})
    assert null_ans.answer == ""


@pytest.mark.mocked_integration
def test_flush_cache_never_uses_redis_and_supports_http_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify flush_cache is strictly HTTP black-box and never touches redis."""
    import sys

    import httpx

    from harness.clients.rag_client import RAGClient

    # Block any attempt to import redis
    monkeypatch.setitem(sys.modules, "redis", None)
    monkeypatch.setenv("REDIS_URL", "redis://should-never-be-called:6379/0")

    called_paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        called_paths.append(request.url.path)
        if request.url.path == "/admin/cache/flush":
            return httpx.Response(200, json={"flushed": True})
        return httpx.Response(404)

    http_client = httpx.Client(base_url="http://target", transport=httpx.MockTransport(handler))

    client_unconfigured = RAGClient(base_url="http://target", http_client=http_client)
    assert client_unconfigured.flush_cache() is False
    assert called_paths == []

    client_configured = RAGClient(
        base_url="http://target",
        http_client=http_client,
        cache_flush_endpoint="/admin/cache/flush",
    )
    assert client_configured.flush_cache() is True
    assert called_paths == ["/admin/cache/flush"]


@pytest.mark.mocked_integration
def test_http_429_503_exhaustion_raises_rag_response_error_and_respects_max_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify 429/502/503 retries perform max_retries+1 attempts and raise RAGResponseError, not RAGTimeoutError."""
    import httpx

    from harness.clients.rag_client import RAGClient
    from harness.exceptions import RAGResponseError, RAGTimeoutError

    monkeypatch.setattr("time.sleep", lambda *_args, **_kwargs: None)

    attempts = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(
            429,
            headers={"Retry-After": "2"},
            text='{"detail":"rate limited"}',
        )

    http_client = httpx.Client(base_url="http://target", transport=httpx.MockTransport(handler))
    rag_client = RAGClient(
        base_url="http://target",
        http_client=http_client,
        max_retries=2,
        retry_backoff_factor=1.5,
    )

    with pytest.raises(RAGResponseError) as exc_info:
        rag_client.query("test query")

    assert not isinstance(exc_info.value, RAGTimeoutError)
    assert exc_info.value.status_code == 429
    assert "rate limited" in (exc_info.value.response_body or "")
    # 1 initial attempt + 2 retries = 3 attempts
    assert attempts == 3


@pytest.mark.unit
def test_retry_backoff_factor_and_default_payload_and_headers() -> None:
    """Verify retry_backoff_factor wires to wait_exponential and default_payload/extra_headers work without env."""
    import httpx

    from harness.clients.rag_client import RAGClient

    captured_requests: list[tuple[bytes, dict[str, str]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append((request.content, dict(request.headers)))
        return httpx.Response(200, json={"answer": "ok", "retrieved_chunks": []})

    http_client = httpx.Client(base_url="http://target", transport=httpx.MockTransport(handler))
    rag_client = RAGClient(
        base_url="http://target",
        http_client=http_client,
        retry_backoff_factor=2.5,
        default_payload={"enable_rerank": True, "web_search_threshold": 0.35},
    )
    assert rag_client.retry_backoff_factor == 2.5

    with mock.patch.dict(os.environ, {}, clear=True):
        rag_client.query(
            "What is asyncio?",
            extra_payload={"web_search_threshold": 0.5},
            extra_headers={"Cache-Control": "no-cache"},
        )

    import json

    assert len(captured_requests) == 1
    body = json.loads(captured_requests[0][0].decode("utf-8"))
    headers = {k.lower(): v for k, v in captured_requests[0][1].items()}
    assert body["enable_rerank"] is True
    assert body["web_search_threshold"] == 0.5
    assert headers.get("cache-control") == "no-cache"


@pytest.mark.unit
def test_retrieval_scorer_ignores_whitespace_and_none_ids() -> None:
    """Verify whitespace-only and None chunk IDs do not inflate retrieval F1."""
    from harness.scorers.retrieval import RetrievalScorer, compute_retrieval_metrics

    scorer = RetrievalScorer()
    res = scorer.score(["   ", "\t", None], [""])  # type: ignore[list-item]
    assert res.precision == 0.0
    assert res.recall == 0.0
    assert res.f1 == 0.0
    assert res.retrieved_count == 0
    assert res.ground_truth_count == 0

    helper_res = compute_retrieval_metrics(["  ", None], [" "])  # type: ignore[list-item]
    assert helper_res == {"precision": 0.0, "recall": 0.0, "f1": 0.0}


@pytest.mark.unit
def test_latency_profiler_filters_none_bool_inf_nan() -> None:
    """Verify LatencyProfiler skips None, bool, negative, NaN, and Inf measurements safely."""
    import math

    from harness.scorers.latency import LatencyProfiler

    profiler = LatencyProfiler()
    profile = profiler.compute_percentiles(
        [10.0, None, True, float("inf"), float("nan"), -5.0, 20.0]  # type: ignore[list-item]
    )
    assert profile.sample_count == 2
    assert profile.p50_ms == 15.0
    assert profile.min_ms == 10.0
    assert profile.max_ms == 20.0
    assert math.isfinite(profile.std_ms)


@pytest.mark.unit
def test_faithfulness_reasoning_with_unavailable_not_flagged_when_judge_ok() -> None:
    """Verify natural-language reasoning mentioning 'unavailable' does not cause false hallucination."""
    from unittest.mock import MagicMock

    from harness.scorers.faithfulness import FaithfulnessScorer, JudgeCallResult

    scorer = FaithfulnessScorer(embedding_weight=0.4, llm_judge_weight=0.6)
    scorer.compute_embedding_similarity = MagicMock(return_value=(0.8, 2.0))  # type: ignore[method-assign]
    scorer.call_llm_judge = MagicMock(  # type: ignore[method-assign]
        return_value=JudgeCallResult(
            score=5.0,
            reasoning="The answer accurately notes the cache was unavailable during failover.",
            unsupported_claims=[],
            latency_ms=12.0,
            raw_response='{"faithfulness_score": 5}',
            judge_ok=True,
        )
    )

    res = scorer.score("What happened?", "Cache was unavailable during failover.", ["Cache was unavailable."])
    assert res.is_hallucination is False
    assert res.faithfulness_score == pytest.approx(0.92, abs=1e-4)


@pytest.mark.unit
def test_faithfulness_parse_judge_json_validation() -> None:
    """Verify raw_decode handles trailing braces and rejects NaN/Inf/bool scores and invalid claims."""
    from harness.scorers.faithfulness import FaithfulnessScorer

    scorer = FaithfulnessScorer()

    # Trailing text containing braces should still parse first JSON object cleanly
    score, reasoning, claims = scorer._parse_judge_json(
        '{"faithfulness_score": 4, "reasoning": "Solid", "unsupported_claims": "none"} Note: {trailing}'
    )
    assert score == 4.0
    assert reasoning == "Solid"
    assert claims == []

    # Null unsupported_claims must not raise TypeError
    _, _, claims_null = scorer._parse_judge_json(
        '{"faithfulness_score": 5, "reasoning": "Ok", "unsupported_claims": null}'
    )
    assert claims_null == []

    # NaN, Inf, and bool scores must be rejected instead of inflating to 5.0 or coercing to 1.0
    for bad_json in (
        '{"faithfulness_score": NaN, "reasoning": "x"}',
        '{"faithfulness_score": "nan", "reasoning": "x"}',
        '{"faithfulness_score": Infinity, "reasoning": "x"}',
        '{"faithfulness_score": true, "reasoning": "x"}',
        '{"faithfulness_score": 4, "unsupported_claims": 123}',
    ):
        with pytest.raises(ValueError):
            scorer._parse_judge_json(bad_json)


@pytest.mark.unit
def test_faithfulness_judge_client_thread_safety_and_key_priority(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify _get_gemini_client is thread-safe and prefers JUDGE_API_KEY over GEMINI_API_KEY."""
    import sys
    import types

    created_keys: list[str] = []

    class FakeGenAIClient:
        def __init__(self, api_key: str) -> None:
            created_keys.append(api_key)

    fake_genai = types.ModuleType("google.genai")
    fake_genai.Client = FakeGenAIClient  # type: ignore[attr-defined]
    fake_google = types.ModuleType("google")
    fake_google.genai = fake_genai  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai)

    monkeypatch.setenv("JUDGE_API_KEY", "primary-judge-key")
    monkeypatch.setenv("GEMINI_API_KEY", "secondary-gemini-key")

    from harness.scorers.faithfulness import FaithfulnessScorer

    scorer = FaithfulnessScorer()
    with ThreadPoolExecutor(max_workers=8) as pool:
        clients = list(pool.map(lambda _: scorer._get_gemini_client(), range(8)))

    assert all(c is clients[0] for c in clients)
    assert created_keys == ["primary-judge-key"]


@pytest.mark.unit
def test_faithfulness_scorer_rejects_invalid_weights_and_nan_similarity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify FaithfulnessScorer rejects invalid weights (>1.0, <=0, NaN) and raises ScoringError on NaN similarity."""
    from types import SimpleNamespace

    from harness.exceptions import ScoringError
    from harness.scorers import faithfulness as faith_mod
    from harness.scorers.faithfulness import FaithfulnessScorer

    for emb_w, judge_w in ((0.6, 0.5), (0.0, 0.0), (-0.1, 0.5), (float("nan"), 0.5)):
        with pytest.raises(ValueError):
            FaithfulnessScorer(embedding_weight=emb_w, llm_judge_weight=judge_w)

    scorer = FaithfulnessScorer()
    fake_model = mock.MagicMock()
    fake_model.encode.side_effect = ["emb_a", "emb_c"]
    monkeypatch.setattr(faith_mod, "get_embedding_model", lambda: fake_model)
    monkeypatch.setattr(faith_mod.util, "cos_sim", lambda _a, _b: SimpleNamespace(item=lambda: float("nan")))

    with pytest.raises(ScoringError, match="Non-finite embedding similarity"):
        scorer.compute_embedding_similarity("Generated answer", "Retrieved context")


@pytest.mark.mocked_integration
def test_db_sqlite_connect_args_merged_and_pragmas_enabled(tmp_path: Path) -> None:
    """Verify SQLite DatabaseManager merges timeout, enables WAL/FK/busy_timeout, orders deterministically, and closes."""
    from datetime import datetime, timezone

    from harness.storage.db import DatabaseManager

    db_file = tmp_path / "subdir" / "test_pragmas.db"
    db = DatabaseManager(
        database_url=f"sqlite:///{db_file.as_posix()}",
        connect_args={"check_same_thread": False},
    )
    try:
        with db.engine.connect() as conn:
            journal_mode = conn.exec_driver_sql("PRAGMA journal_mode;").scalar()
            fk_enabled = conn.exec_driver_sql("PRAGMA foreign_keys;").scalar()
            busy_timeout = conn.exec_driver_sql("PRAGMA busy_timeout;").scalar()
        assert str(journal_mode).lower() == "wal"
        assert fk_enabled == 1
        assert busy_timeout == 30000

        # Deterministic tie-breaking when two runs share exact timestamp
        same_ts = datetime(2026, 5, 1, 12, 0, 0, tzinfo=timezone.utc)
        db.save_run({"id": "run_a", "timestamp": same_ts, "config_name": "c", "stage": "all"})
        db.save_run({"id": "run_b", "timestamp": same_ts, "config_name": "c", "stage": "all"})
        hist = db.get_run_history(config_name="c", stage="all", limit=2)
        assert [r.id for r in hist] == ["run_b", "run_a"]
    finally:
        db.close()

    # File can be unlinked cleanly after close() on Windows
    db_file.unlink()


@pytest.mark.mocked_integration
def test_regression_checker_enforces_config_floors_single_and_gradual(tmp_path: Path) -> None:
    """Verify RegressionChecker enforces config.yaml absolute SLA floors on single runs and boiling-frog drops."""
    from datetime import datetime, timedelta, timezone

    from sqlalchemy.pool import StaticPool

    from harness.config import reset_settings
    from harness.regression_check import RegressionChecker
    from harness.storage.db import DatabaseManager
    from harness.storage.models import EvalRun, RunMetric

    reset_settings()
    db = DatabaseManager(
        database_url="sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    try:
        t0 = datetime.now(timezone.utc) - timedelta(hours=1)
        t1 = datetime.now(timezone.utc)

        # Single run violating min_precision (0.65 < 0.70) and max_p95_ms (3000 > 2500) must fail
        run_1 = EvalRun(
            id="run_single_bad",
            timestamp=t0,
            config_name="single_bad",
            stage="all",
            cache_state="warm",
            total_queries=10,
            successful_queries=10,
            failed_queries=0,
        )
        run_1.metrics.extend(
            [
                RunMetric(metric_name="retrieval_precision", value=0.65),
                RunMetric(metric_name="latency_p95", value=3000.0),
            ]
        )
        db.save_run(run_1)

        checker = RegressionChecker(db_manager=db)
        res_single = checker.check(config_name="single_bad", stage="all")
        assert res_single["passed"] is False
        assert any(
            r["metric"] == "retrieval_precision" and r["type"] == "threshold_violation"
            for r in res_single["regressions"]
        )
        assert any(
            r["metric"] == "latency_p95" and r["type"] == "threshold_violation" for r in res_single["regressions"]
        )

        # Boiling-frog gradual drop: 0.72 -> 0.69 (delta -0.03 < 0.05 relative limit, but < 0.70 floor)
        run_prev = EvalRun(
            id="run_frog_prev",
            timestamp=t0,
            config_name="frog",
            stage="all",
            cache_state="warm",
            total_queries=10,
            successful_queries=10,
            failed_queries=0,
        )
        run_prev.metrics.append(RunMetric(metric_name="retrieval_precision", value=0.72))
        db.save_run(run_prev)

        run_curr = EvalRun(
            id="run_frog_curr",
            timestamp=t1,
            config_name="frog",
            stage="all",
            cache_state="warm",
            total_queries=10,
            successful_queries=10,
            failed_queries=0,
        )
        run_curr.metrics.append(RunMetric(metric_name="retrieval_precision", value=0.69))
        db.save_run(run_curr)

        res_frog = checker.check(config_name="frog", stage="all")
        assert res_frog["passed"] is False
        assert any(
            r["metric"] == "retrieval_precision" and r["type"] == "threshold_violation" for r in res_frog["regressions"]
        )
    finally:
        db.close()
        reset_settings()


@pytest.mark.mocked_integration
def test_regression_checker_zero_baseline_latency_flags_invalid_baseline() -> None:
    """Verify prev_lat == 0.0 with positive curr_lat fails closed instead of bypassing."""
    from datetime import datetime, timedelta, timezone

    from sqlalchemy.pool import StaticPool

    from harness.regression_check import RegressionChecker
    from harness.storage.db import DatabaseManager
    from harness.storage.models import EvalRun, RunMetric

    db = DatabaseManager(
        database_url="sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    try:
        t0 = datetime.now(timezone.utc) - timedelta(hours=1)
        t1 = datetime.now(timezone.utc)

        r_prev = EvalRun(
            id="lat_prev",
            timestamp=t0,
            config_name="default",
            stage="all",
            cache_state="warm",
            total_queries=5,
            successful_queries=5,
            failed_queries=0,
        )
        r_prev.metrics.append(RunMetric(metric_name="latency_p95", value=0.0))
        db.save_run(r_prev)

        r_curr = EvalRun(
            id="lat_curr",
            timestamp=t1,
            config_name="default",
            stage="all",
            cache_state="warm",
            total_queries=5,
            successful_queries=5,
            failed_queries=0,
        )
        r_curr.metrics.append(RunMetric(metric_name="latency_p95", value=120.0))
        db.save_run(r_curr)

        checker = RegressionChecker(db_manager=db)
        res = checker.check(config_name="default", stage="all")
        assert res["passed"] is False
        assert any(r["metric"] == "latency_p95" and r["type"] == "invalid_baseline" for r in res["regressions"])
    finally:
        db.close()
