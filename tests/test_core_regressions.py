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


@pytest.mark.mocked_integration
def test_runner_and_regression_check_share_database_url(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify runner and regression_check both honor DATABASE_URL via get_settings()."""
    import sys

    import httpx

    from harness import regression_check, runner
    from harness.config import reset_settings

    shared_db = tmp_path / "shared_eval.db"
    testset_file = tmp_path / "ts.yaml"
    testset_file.write_text(
        yaml.safe_dump(
            [
                {
                    "id": "q1",
                    "category": "easy",
                    "question": "What is asyncio?",
                    "ground_truth_chunk_ids": ["doc_asyncio_guide_chunk_1"],
                }
            ]
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{shared_db.as_posix()}")
    monkeypatch.delenv("JUDGE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    reset_settings()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "answer_text": "Asyncio runs coroutines.",
                "sources": [{"doc": "asyncio_guide", "page": 1, "content": "Asyncio event loop."}],
                "response_time_ms": 15.0,
            },
        )

    mock_http = httpx.Client(base_url="http://mock-stub:8001", transport=httpx.MockTransport(handler))
    orig_client_cls = runner.RAGClient

    def patched_rag_client(*args, **kwargs):  # type: ignore[no-untyped-def]
        kwargs["http_client"] = mock_http
        return orig_client_cls(*args, **kwargs)

    monkeypatch.setattr(runner, "RAGClient", patched_rag_client)
    run_id_file = tmp_path / "run_id.txt"

    try:
        # 1. --stage retrieval without JUDGE_API_KEY must succeed and write to shared_db
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "harness.runner",
                "--adapter",
                "stub",
                "--base-url",
                "http://mock-stub:8001",
                "--stage",
                "retrieval",
                "--cache-mode",
                "warm",
                "--testset",
                str(testset_file),
                "--report",
                "none",
                "--output-run-id",
                str(run_id_file),
            ],
        )
        with pytest.raises(SystemExit) as run_exc:
            runner.main()
        assert run_exc.value.code == 0
        recorded_run_id = run_id_file.read_text(encoding="utf-8").strip()

        # 2. regression_check must find recorded_run_id in shared_db (not sqlite:///eval_runs.db)
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "harness.regression_check",
                "--config",
                "default",
                "--stage",
                "retrieval",
                "--cache-state",
                "warm",
                "--run-id",
                recorded_run_id,
                "--require-run-id",
            ],
        )
        with pytest.raises(SystemExit) as gate_exc:
            regression_check.main()
        assert gate_exc.value.code == 0
    finally:
        mock_http.close()
        reset_settings()


@pytest.mark.mocked_integration
def test_runner_cli_exits_1_when_all_queries_fail(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify runner.main() exits with code 1 when successful_queries == 0."""
    import sys

    import httpx

    from harness import runner
    from harness.config import reset_settings

    db_file = tmp_path / "fail_exit.db"
    testset_file = tmp_path / "ts.yaml"
    testset_file.write_text(
        yaml.safe_dump(
            [
                {
                    "id": "q1",
                    "category": "easy",
                    "question": "Will fail?",
                    "ground_truth_chunk_ids": ["doc_1"],
                }
            ]
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_file.as_posix()}")
    monkeypatch.delenv("JUDGE_API_KEY", raising=False)
    reset_settings()

    mock_http = httpx.Client(
        base_url="http://mock-stub:8001",
        transport=httpx.MockTransport(lambda _req: httpx.Response(500, text="Server Error")),
    )
    orig_client_cls = runner.RAGClient

    def patched_rag_client(*args, **kwargs):  # type: ignore[no-untyped-def]
        kwargs["http_client"] = mock_http
        return orig_client_cls(*args, **kwargs)

    monkeypatch.setattr(runner, "RAGClient", patched_rag_client)

    try:
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "harness.runner",
                "--adapter",
                "stub",
                "--base-url",
                "http://mock-stub:8001",
                "--stage",
                "retrieval",
                "--cache-mode",
                "warm",
                "--testset",
                str(testset_file),
                "--report",
                "none",
            ],
        )
        with pytest.raises(SystemExit) as exc:
            runner.main()
        assert exc.value.code == 1

        # Confirm the run actually executed and persisted 1 failed query (did not fail early on env validation)
        from harness.storage.db import DatabaseManager

        with DatabaseManager(database_url=f"sqlite:///{db_file.as_posix()}") as check_db:
            latest = check_db.get_latest_run(config_name="default", stage="retrieval")
            assert latest is not None
            assert latest.successful_queries == 0
            assert latest.failed_queries == 1
    finally:
        mock_http.close()
        reset_settings()


@pytest.mark.mocked_integration
def test_runner_comparison_preserves_adapter_retries_closes_and_restores(tmp_path: Path) -> None:
    """Verify run_comparison preserves adapter/max_retries, injects default_payload, closes temp clients, and restores self.client."""
    import json

    import httpx
    from sqlalchemy.pool import StaticPool

    from harness.config import HarnessSettings, NamedConfig
    from harness.runner import EvaluationRunner
    from harness.storage.db import DatabaseManager

    testset_file = tmp_path / "comp_ts.yaml"
    testset_file.write_text(
        yaml.safe_dump(
            [
                {
                    "id": "q1",
                    "category": "easy",
                    "question": "What is asyncio?",
                    "ground_truth_chunk_ids": ["doc_asyncio_guide_chunk_1"],
                }
            ]
        ),
        encoding="utf-8",
    )

    settings = HarnessSettings()
    settings.target_api.max_retries = 4
    settings.target_api.retry_backoff_factor = 1.8
    settings.configs = {
        "reranker_on": NamedConfig(base_url="http://cfg-a:8000", env_overrides={"ENABLE_RERANKER": "true"}),
        "reranker_off": NamedConfig(base_url="http://cfg-b:8000", env_overrides={"ENABLE_RERANKER": "false"}),
    }

    created_clients: list[object] = []
    seen_payloads: list[dict[str, object]] = []

    from harness import runner as runner_mod

    orig_rag_client = runner_mod.RAGClient

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        seen_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "answer_text": "Asyncio answer",
                "sources": [{"doc": "asyncio_guide", "page": 1, "content": "Asyncio text"}],
                "response_time_ms": 10.0,
            },
        )

    def tracking_client(*args, **kwargs):  # type: ignore[no-untyped-def]
        mock_http = httpx.Client(base_url=kwargs.get("base_url", "http://x"), transport=httpx.MockTransport(handler))
        kwargs["http_client"] = mock_http
        inst = orig_rag_client(*args, **kwargs)
        orig_close = inst.close
        inst._closed_flag = False  # type: ignore[attr-defined]

        def wrapped_close() -> None:
            inst._closed_flag = True  # type: ignore[attr-defined]
            mock_http.close()
            orig_close()

        inst.close = wrapped_close  # type: ignore[method-assign]
        created_clients.append(inst)
        return inst

    runner_obj = EvaluationRunner(settings=settings, base_url="http://initial:8000", adapter="stub")
    runner_obj.db.close()
    runner_obj.db = DatabaseManager(
        database_url="sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    orig_runner_client = runner_obj.client

    with mock.patch.object(runner_mod, "RAGClient", side_effect=tracking_client):
        report = runner_obj.run_comparison(
            "reranker_on",
            "reranker_off",
            stage="retrieval",
            dry_run=True,
            testset_path=str(testset_file),
        )

    try:
        assert report["status"] == "success"
        assert runner_obj.client is orig_runner_client
        assert len(created_clients) == 2
        for cl in created_clients:
            assert cl.adapter == "stub"  # type: ignore[attr-defined]
            assert cl.max_retries == 4  # type: ignore[attr-defined]
            assert cl._closed_flag is True  # type: ignore[attr-defined]
        assert [p.get("enable_rerank") for p in seen_payloads] == [True, False]
    finally:
        runner_obj.close()


@pytest.mark.mocked_integration
def test_runner_parallel_faithfulness_preserves_order() -> None:
    """Verify ThreadPoolExecutor faithfulness scoring preserves question ordering and executes concurrently."""
    import threading
    import time

    import httpx
    from sqlalchemy.pool import StaticPool

    from harness.config import HarnessSettings
    from harness.runner import EvaluationRunner
    from harness.scorers.faithfulness import FaithfulnessResult
    from harness.storage.db import DatabaseManager

    settings = HarnessSettings()
    runner_obj = EvaluationRunner(settings=settings, base_url="http://mock:8001", adapter="stub")
    runner_obj.db.close()
    runner_obj.db = DatabaseManager(
        database_url="sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "answer_text": "Answer",
                "sources": [{"doc": "asyncio_guide", "page": 1, "content": "Passage body"}],
                "response_time_ms": 5.0,
            },
        )

    runner_obj.client._client.close()
    runner_obj.client._client = httpx.Client(base_url="http://mock:8001", transport=httpx.MockTransport(handler))

    seen_threads: set[int] = set()
    thread_lock = threading.Lock()

    def slow_score(question: str, answer: str, contexts: list[str], dry_run: bool = False) -> FaithfulnessResult:
        with thread_lock:
            seen_threads.add(threading.get_ident())
        # Reverse sleep by question index to ensure out-of-order completion still preserves order
        idx = int(question.split("_")[1])
        time.sleep(0.05 * (5 - idx))
        return FaithfulnessResult(
            faithfulness_score=0.1 * idx,
            embedding_similarity=0.8,
            llm_judge_score=4.0,
            is_hallucination=False,
            judge_reasoning=f"reason_{idx}",
        )

    runner_obj.faithfulness_scorer.score = slow_score  # type: ignore[method-assign]
    questions = [
        {
            "id": f"q_{i}",
            "category": "easy",
            "question": f"question_{i}",
            "ground_truth_chunk_ids": ["doc_asyncio_guide_chunk_1"],
        }
        for i in range(1, 5)
    ]

    try:
        res = runner_obj.execute_pass(questions=questions, stage="all", cache_state="warm", dry_run=True)
        assert [s.id for s in res.question_summaries] == ["q_1", "q_2", "q_3", "q_4"]
        assert [s.judge_reasoning for s in res.question_summaries] == ["reason_1", "reason_2", "reason_3", "reason_4"]
        assert len(seen_threads) >= 2
    finally:
        runner_obj.close()


@pytest.mark.mocked_integration
def test_runner_phase2_faithfulness_exception_isolation_preserves_phase1_and_persists() -> None:
    """Phase 2 scorer exceptions must isolate per query, preserve Phase 1 retrieval/latency, and persist cleanly."""
    import httpx
    from sqlalchemy.pool import StaticPool

    from harness.runner import EvaluationRunner
    from harness.scorers.faithfulness import FaithfulnessResult
    from harness.storage.db import DatabaseManager

    settings = HarnessSettings()
    runner_obj = EvaluationRunner(settings=settings, base_url="http://mock:8001", adapter="stub")
    runner_obj.db.close()
    runner_obj.db = DatabaseManager(
        database_url="sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "answer_text": "Asyncio answer",
                "sources": [{"doc": "asyncio_guide", "page": 1, "content": "Asyncio passage"}],
                "response_time_ms": 15.0,
            },
        )

    runner_obj.client._client.close()
    runner_obj.client._client = httpx.Client(base_url="http://mock:8001", transport=httpx.MockTransport(handler))

    def flaky_score(question: str, answer: str, contexts: list[str], dry_run: bool = False) -> FaithfulnessResult:
        if "explode" in question:
            raise RuntimeError("Transient embedding failure")
        return FaithfulnessResult(
            faithfulness_score=0.88,
            embedding_similarity=0.82,
            llm_judge_score=4.5,
            is_hallucination=False,
            judge_reasoning="Grounded",
            judge_evaluated=True,
        )

    runner_obj.faithfulness_scorer.score = flaky_score  # type: ignore[method-assign]
    questions = [
        {
            "id": "q_fail_faith",
            "category": "easy",
            "question": "Please explode in phase 2",
            "ground_truth_chunk_ids": ["doc_asyncio_guide_chunk_1"],
        },
        {
            "id": "q_ok_faith",
            "category": "easy",
            "question": "Normal question",
            "ground_truth_chunk_ids": ["doc_asyncio_guide_chunk_1"],
        },
    ]

    try:
        res = runner_obj.execute_pass(
            questions=questions,
            stage="all",
            cache_state="warm",
            dry_run=True,
            strict_persistence=True,
        )
        assert res.total_queries == 2
        assert res.successful_queries == 2
        assert res.failed_queries == 0
        assert res.mean_precision == 1.0
        assert res.mean_recall == 1.0
        assert res.latency_profile.p50_ms == 15.0
        assert res.faithfulness_evaluated_queries == 1
        assert res.mean_faithfulness == pytest.approx(0.88, abs=1e-4)

        s0, s1 = res.question_summaries
        assert s0.status == "success"
        assert s0.precision == 1.0
        assert s0.faithfulness_evaluated is False
        assert s0.judge_evaluated is False
        assert "Transient embedding failure" in s0.judge_reasoning
        assert "Transient embedding failure" in (s0.error_message or "")

        assert s1.faithfulness_evaluated is True
        assert s1.judge_evaluated is True

        persisted = runner_obj.db.get_run_by_id(res.run_id)
        assert persisted is not None
        cov = next(m.value for m in persisted.metrics if m.metric_name == "faithfulness_coverage")
        assert cov == pytest.approx(0.5, abs=1e-4)

        # Also cover single-task Phase 2 branch (len(faith_tasks) == 1)
        single_res = runner_obj.execute_pass(
            questions=[questions[0]],
            stage="all",
            cache_state="warm",
            dry_run=True,
            strict_persistence=True,
        )
        assert single_res.successful_queries == 1
        assert single_res.mean_precision == 1.0
        assert single_res.faithfulness_evaluated_queries == 0
        assert runner_obj.db.get_run_by_id(single_res.run_id) is not None
    finally:
        runner_obj.close()


@pytest.mark.mocked_integration
def test_runner_excludes_failed_judge_from_mean_llm_judge_score() -> None:
    """Failed judge evaluations (judge_ok=False) must be excluded from mean_llm_judge_score."""
    import httpx
    from sqlalchemy.pool import StaticPool

    from harness.runner import EvaluationRunner
    from harness.scorers.faithfulness import JudgeCallResult
    from harness.storage.db import DatabaseManager

    settings = HarnessSettings()
    runner_obj = EvaluationRunner(settings=settings, base_url="http://mock:8001", adapter="stub")
    runner_obj.db.close()
    runner_obj.db = DatabaseManager(
        database_url="sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "answer_text": "Grounded answer",
                "sources": [{"doc": "asyncio_guide", "page": 1, "content": "Asyncio passage"}],
                "response_time_ms": 10.0,
            },
        )

    runner_obj.client._client.close()
    runner_obj.client._client = httpx.Client(base_url="http://mock:8001", transport=httpx.MockTransport(handler))
    runner_obj.faithfulness_scorer.compute_embedding_similarity = mock.MagicMock(return_value=(0.9, 1.0))  # type: ignore[method-assign]

    def judge_side_effect(question: str, context_text: str, answer: str) -> JudgeCallResult:
        if "q1" in question:
            return JudgeCallResult(5.0, "Fully supported", [], 5.0, "{}", True)
        return JudgeCallResult(3.0, "Judge unavailable", [], 5.0, None, False)

    runner_obj.faithfulness_scorer.call_llm_judge = judge_side_effect  # type: ignore[method-assign]

    questions = [
        {
            "id": "q1",
            "category": "cat_a",
            "question": "q1 test",
            "ground_truth_chunk_ids": ["doc_asyncio_guide_chunk_1"],
        },
        {
            "id": "q2",
            "category": "cat_a",
            "question": "q2 test",
            "ground_truth_chunk_ids": ["doc_asyncio_guide_chunk_1"],
        },
    ]

    try:
        res = runner_obj.execute_pass(questions=questions, stage="all", cache_state="warm", dry_run=False)
        assert res.faithfulness_evaluated_queries == 2
        assert res.question_summaries[0].judge_evaluated is True
        assert res.question_summaries[1].judge_evaluated is False
        # Must average ONLY q1's 5.0 (not (5.0 + 3.0) / 2 = 4.0)
        assert res.mean_llm_judge_score == 5.0
        assert res.category_metrics["cat_a"]["llm_judge_score"] == 5.0
    finally:
        runner_obj.close()


@pytest.mark.mocked_integration
def test_runner_execute_pass_handles_null_yaml_fields() -> None:
    """execute_pass gracefully handles null YAML fields in question items."""
    import httpx
    from sqlalchemy.pool import StaticPool

    from harness.runner import EvaluationRunner
    from harness.storage.db import DatabaseManager

    settings = HarnessSettings()
    runner_obj = EvaluationRunner(settings=settings, base_url="http://mock:8001", adapter="stub")
    runner_obj.db.close()
    runner_obj.db = DatabaseManager(
        database_url="sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "answer_text": "Answer",
                "sources": [{"doc": "asyncio_guide", "page": 1, "content": "Passage"}],
                "response_time_ms": 8.0,
            },
        )

    runner_obj.client._client.close()
    runner_obj.client._client = httpx.Client(base_url="http://mock:8001", transport=httpx.MockTransport(handler))

    questions = [
        {
            "id": None,
            "category": None,
            "question": "Null fields test?",
            "ground_truth_chunk_ids": None,
            "metadata": None,
        },
        {
            "id": "q_meta_null_coll",
            "category": "easy",
            "question": "Null collection_names test?",
            "ground_truth_chunk_ids": [],
            "metadata": {"collection_names": None},
        },
    ]

    try:
        res = runner_obj.execute_pass(questions=questions, stage="retrieval", cache_state="warm", dry_run=True)
        assert res.successful_queries == 2
        assert res.question_summaries[0].id == "q01"
        assert res.question_summaries[0].category == "general"
        assert res.question_summaries[0].ground_truth_chunk_ids == []
    finally:
        runner_obj.close()


@pytest.mark.mocked_integration
def test_runner_comparison_unknown_config_raises_and_cold_flushes_cache(tmp_path: Path) -> None:
    """run_comparison raises ConfigValidationError on unknown configs and flushes cache only in cold mode."""
    import httpx
    from sqlalchemy.pool import StaticPool

    from harness import runner as runner_mod
    from harness.config import NamedConfig
    from harness.exceptions import ConfigValidationError
    from harness.runner import EvaluationRunner
    from harness.storage.db import DatabaseManager

    testset_file = tmp_path / "comp_cold.yaml"
    testset_file.write_text(
        yaml.safe_dump(
            [
                {
                    "id": "q1",
                    "category": "easy",
                    "question": "What is asyncio?",
                    "ground_truth_chunk_ids": ["doc_asyncio_guide_chunk_1"],
                }
            ]
        ),
        encoding="utf-8",
    )

    settings = HarnessSettings()
    settings.target_api.cache_flush_endpoint = "/admin/cache/flush"
    settings.configs = {
        "reranker_on": NamedConfig(base_url="http://cfg-a:8000"),
        "reranker_off": NamedConfig(base_url="http://cfg-b:8000"),
    }

    flush_calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if request.url.path == "/admin/cache/flush":
            flush_calls.append(str(request.url))
            return httpx.Response(200, json={"flushed": True})
        return httpx.Response(
            200,
            json={
                "answer_text": "Asyncio answer",
                "sources": [{"doc": "asyncio_guide", "page": 1, "content": "Asyncio text"}],
                "response_time_ms": 10.0,
            },
        )

    orig_rag_client = runner_mod.RAGClient

    def mock_client_factory(*args, **kwargs):  # type: ignore[no-untyped-def]
        kwargs["http_client"] = httpx.Client(
            base_url=kwargs.get("base_url", "http://x"),
            transport=httpx.MockTransport(handler),
        )
        return orig_rag_client(*args, **kwargs)

    runner_obj = EvaluationRunner(settings=settings, base_url="http://initial:8000", adapter="stub")
    runner_obj.db.close()
    runner_obj.db = DatabaseManager(
        database_url="sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    try:
        with pytest.raises(ConfigValidationError, match="Unknown comparison configuration"):
            runner_obj.run_comparison(
                "missing_cfg",
                "reranker_off",
                stage="retrieval",
                dry_run=True,
                testset_path=str(testset_file),
            )

        with mock.patch.object(runner_mod, "RAGClient", side_effect=mock_client_factory):
            runner_obj.run_comparison(
                "reranker_on",
                "reranker_off",
                stage="retrieval",
                dry_run=True,
                cache_mode="cold",
                testset_path=str(testset_file),
            )
        assert len(flush_calls) == 2

        flush_calls.clear()
        with mock.patch.object(runner_mod, "RAGClient", side_effect=mock_client_factory):
            runner_obj.run_comparison(
                "reranker_on",
                "reranker_off",
                stage="retrieval",
                dry_run=True,
                cache_mode="warm",
                testset_path=str(testset_file),
            )
        assert flush_calls == []
    finally:
        runner_obj.close()


@pytest.mark.mocked_integration
def test_runner_comparison_preserves_requested_auto_adapter_across_configs(tmp_path: Path) -> None:
    """EvaluationRunner initialized with adapter='auto' on port 8001 must not force 'stub' onto CiteBase configs."""
    import httpx
    from sqlalchemy.pool import StaticPool

    from harness import runner as runner_mod
    from harness.config import NamedConfig
    from harness.runner import EvaluationRunner
    from harness.storage.db import DatabaseManager

    testset_file = tmp_path / "comp_auto.yaml"
    testset_file.write_text(
        yaml.safe_dump(
            [
                {
                    "id": "q1",
                    "category": "easy",
                    "question": "What is asyncio?",
                    "ground_truth_chunk_ids": ["doc_asyncio_guide_chunk_1"],
                }
            ]
        ),
        encoding="utf-8",
    )

    settings = HarnessSettings()
    settings.configs = {
        "citebase_cfg": NamedConfig(base_url="http://citebase-svc:8000"),
        "stub_cfg": NamedConfig(base_url="http://stub-svc:8001"),
    }

    created_adapters: list[tuple[str, str, str]] = []
    orig_rag_client = runner_mod.RAGClient

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if request.url.port == 8001:
            return httpx.Response(
                200,
                json={
                    "answer_text": "Stub answer",
                    "sources": [{"doc": "asyncio_guide", "page": 1, "content": "Asyncio text"}],
                },
            )
        return httpx.Response(
            200,
            json={
                "answer": "CiteBase answer",
                "sources": [
                    {"source": "asyncio_guide.pdf", "page": 1, "collection_name": "asyncio_guide", "score": 0.9}
                ],
            },
        )

    def tracking_client(*args, **kwargs):  # type: ignore[no-untyped-def]
        kwargs["http_client"] = httpx.Client(
            base_url=kwargs.get("base_url", "http://x"), transport=httpx.MockTransport(handler)
        )
        inst = orig_rag_client(*args, **kwargs)
        created_adapters.append((inst.base_url, inst.requested_adapter, inst.adapter))
        return inst

    runner_obj = EvaluationRunner(settings=settings, base_url="http://localhost:8001", adapter="auto")
    assert runner_obj.client.requested_adapter == "auto"
    assert runner_obj.client.adapter == "stub"
    runner_obj.db.close()
    runner_obj.db = DatabaseManager(
        database_url="sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    with mock.patch.object(runner_mod, "RAGClient", side_effect=tracking_client):
        report = runner_obj.run_comparison(
            "citebase_cfg",
            "stub_cfg",
            stage="retrieval",
            dry_run=True,
            testset_path=str(testset_file),
        )

    try:
        assert report["status"] == "success"
        assert created_adapters == [
            ("http://citebase-svc:8000", "auto", "auto"),
            ("http://stub-svc:8001", "auto", "stub"),
        ]
    finally:
        runner_obj.close()


@pytest.mark.mocked_integration
def test_runner_cli_stage_faithfulness_exits_1_on_phase2_total_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """runner.main() must exit 1 when --stage faithfulness ends with 0% evaluated faithfulness coverage."""
    import sys

    import httpx

    from harness import runner
    from harness.config import reset_settings

    db_file = tmp_path / "faith_crash.db"
    testset_file = tmp_path / "ts.yaml"
    testset_file.write_text(
        yaml.safe_dump(
            [
                {
                    "id": "q1",
                    "category": "easy",
                    "question": "Explodes in Phase 2?",
                    "ground_truth_chunk_ids": ["doc_asyncio_guide_chunk_1"],
                }
            ]
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_file.as_posix()}")
    monkeypatch.setenv("JUDGE_API_KEY", "dummy-judge-key")
    reset_settings()

    mock_http = httpx.Client(
        base_url="http://mock-stub:8001",
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(
                200,
                json={
                    "answer_text": "Ok",
                    "sources": [{"doc": "asyncio_guide", "page": 1, "content": "Passage text"}],
                    "response_time_ms": 10.0,
                },
            )
        ),
    )
    orig_client_cls = runner.RAGClient

    def patched_rag_client(*args, **kwargs):  # type: ignore[no-untyped-def]
        kwargs["http_client"] = mock_http
        return orig_client_cls(*args, **kwargs)

    monkeypatch.setattr(runner, "RAGClient", patched_rag_client)
    monkeypatch.setattr(
        "harness.scorers.faithfulness.FaithfulnessScorer.score",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("Total embedding crash")),
    )

    try:
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "harness.runner",
                "--adapter",
                "stub",
                "--base-url",
                "http://mock-stub:8001",
                "--stage",
                "faithfulness",
                "--cache-mode",
                "warm",
                "--testset",
                str(testset_file),
                "--report",
                "none",
            ],
        )
        with pytest.raises(SystemExit) as exc:
            runner.main()
        assert exc.value.code == 1
    finally:
        mock_http.close()
        reset_settings()


@pytest.mark.mocked_integration
def test_runner_all_failed_judges_renders_na_and_omits_db_judge_metric() -> None:
    """When every LLM judge call fails (n_judge == 0), reports show N/A and DB omits llm_judge_score_avg."""
    import httpx
    from sqlalchemy.pool import StaticPool

    from harness.regression_check import RegressionChecker
    from harness.reporting.html_report import HTMLReportGenerator
    from harness.reporting.markdown_report import MarkdownReportGenerator
    from harness.runner import EvaluationRunner
    from harness.scorers.faithfulness import JudgeCallResult
    from harness.storage.db import DatabaseManager

    settings = HarnessSettings()
    runner_obj = EvaluationRunner(settings=settings, base_url="http://mock:8001", adapter="stub")
    runner_obj.db.close()
    runner_obj.db = DatabaseManager(
        database_url="sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "answer_text": "Grounded answer",
                "sources": [{"doc": "asyncio_guide", "page": 1, "content": "Asyncio passage"}],
                "response_time_ms": 10.0,
            },
        )

    runner_obj.client._client.close()
    runner_obj.client._client = httpx.Client(base_url="http://mock:8001", transport=httpx.MockTransport(handler))
    runner_obj.faithfulness_scorer.compute_embedding_similarity = mock.MagicMock(return_value=(0.9, 1.0))  # type: ignore[method-assign]
    runner_obj.faithfulness_scorer.call_llm_judge = mock.MagicMock(  # type: ignore[method-assign]
        return_value=JudgeCallResult(3.0, "Judge unavailable", [], 5.0, None, False)
    )

    questions = [
        {
            "id": "q1",
            "category": "cat_a",
            "question": "What is asyncio?",
            "ground_truth_chunk_ids": ["doc_asyncio_guide_chunk_1"],
        }
    ]

    try:
        res = runner_obj.execute_pass(questions=questions, stage="all", cache_state="warm", dry_run=False)
        assert res.faithfulness_evaluated_queries == 1
        assert res.judge_evaluated_queries == 0
        assert res.has_faithfulness_metrics is True
        assert res.has_judge_metrics is False
        assert res.question_summaries[0].llm_judge_score == 0.0

        saved = runner_obj.db.get_run_by_id(res.run_id)
        assert saved is not None
        assert all(m.metric_name != "llm_judge_score_avg" for m in saved.metrics)

        html_out = HTMLReportGenerator.generate_run_report(res)
        md_out = MarkdownReportGenerator.generate_run_report(res)
        assert "0.0/5.0" not in html_out
        assert "3.0/5.0" not in html_out
        assert (
            '<div class="kpi-label">Judge Score <span class="badge badge-yellow" style="font-size: 10px;">Tier 3</span></div>\n                <div class="kpi-value">N/A</div>'
            in html_out
        )
        assert "| **Mean LLM Judge Score** | N/A (Not evaluated) | >= 3.50 / 5.0 | N/A |" in md_out
        assert "- **LLM Judge Score:** N/A" in md_out
        assert "0.00 / 5.0" not in md_out

        # Baseline DB gate must still operate cleanly without missing/non-finite metric failures
        checker = RegressionChecker(db_manager=runner_obj.db)
        gate_res = checker.check(config_name="default", stage="all")
        assert gate_res["status"] != "missing_required_metric"
    finally:
        runner_obj.close()


@pytest.mark.unit
def test_html_and_markdown_reports_render_latency_cold_run_and_escape_xss() -> None:
    """Verify HTML report renders latency KPIs & cold_run speedup, escapes non-numeric cells, and MD uses dynamic count."""
    from harness.reporting.html_report import HTMLReportGenerator
    from harness.reporting.markdown_report import MarkdownReportGenerator
    from harness.runner import QuestionEvalSummary, StageRunResult
    from harness.scorers.latency import LatencyProfile

    cold = StageRunResult(
        config_name="demo",
        cache_state="cold",
        stage="all",
        total_queries=2,
        successful_queries=2,
        failed_queries=0,
        mean_precision=0.9,
        mean_recall=0.9,
        mean_f1=0.9,
        mean_faithfulness=0.9,
        hallucination_count=0,
        hallucination_rate=0.0,
        latency_profile=LatencyProfile(
            sample_count=2, p50_ms=200.0, p95_ms=300.0, p99_ms=350.0, mean_ms=210.0, std_ms=20.0
        ),
        category_metrics={},
        question_summaries=[],
    )
    warm = cold.model_copy(
        update={
            "cache_state": "warm",
            "faithfulness_evaluated_queries": 2,
            "latency_profile": LatencyProfile(
                sample_count=2, p50_ms=20.0, p95_ms=30.0, p99_ms=35.0, mean_ms=21.0, std_ms=2.0
            ),
            "question_summaries": [
                QuestionEvalSummary(id="q1", category="easy", question="Q1"),
                QuestionEvalSummary(id="q2", category="easy", question="Q2"),
            ],
        }
    )

    html_doc = HTMLReportGenerator.generate_run_report(warm, cold_run=cold)
    assert "Latency Percentile Profile" in html_doc
    assert "200.0 ms" in html_doc
    assert "10.0x" in html_doc

    comp_payload = {
        "status": "success",
        "config_a_name": "a",
        "config_b_name": "b",
        "winner": "a",
        "summary": "summary",
        "metrics_comparison": [
            {
                "metric": "Faithfulness",
                "val_a": "<script>alert(1)</script>",
                "val_b": "N/A",
                "unit": "%",
                "winner": "N/A",
            }
        ],
        "category_comparison": {},
    }
    html_comp = HTMLReportGenerator.generate_comparison_report(comp_payload)
    assert "<script>alert(1)</script>" not in html_comp
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_comp

    md_doc = MarkdownReportGenerator.generate_run_report(warm, cold_run=cold)
    assert "(2 queries)" in md_doc
    assert "(25 queries)" not in md_doc
    assert "| PASS |" in md_doc
    assert "✅" not in md_doc


@pytest.mark.unit
def test_save_run_report_uses_non_duplicated_run_id_filename(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify save_run_report avoids duplicating run_ and timestamp when run_id is populated."""
    from sqlalchemy.pool import StaticPool

    from harness.config import HarnessSettings
    from harness.runner import EvaluationRunner, StageRunResult
    from harness.scorers.latency import LatencyProfile
    from harness.storage.db import DatabaseManager

    monkeypatch.chdir(tmp_path)
    settings = HarnessSettings()
    runner_obj = EvaluationRunner(settings=settings, base_url="http://mock:8001", adapter="stub")
    runner_obj.db.close()
    runner_obj.db = DatabaseManager(
        database_url="sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    run_res = StageRunResult(
        run_id="run_20261124_120000_abc123",
        config_name="default",
        cache_state="warm",
        stage="retrieval",
        total_queries=1,
        successful_queries=1,
        failed_queries=0,
        mean_precision=1.0,
        mean_recall=1.0,
        mean_f1=1.0,
        mean_faithfulness=0.0,
        hallucination_count=0,
        hallucination_rate=0.0,
        latency_profile=LatencyProfile(),
        category_metrics={},
        question_summaries=[],
    )
    try:
        paths = runner_obj.save_run_report(run_res, format_type="both")
        names = sorted(p.name for p in paths)
        assert names == [
            "default_run_20261124_120000_abc123.html",
            "default_run_20261124_120000_abc123.md",
        ]
    finally:
        runner_obj.close()


@pytest.mark.unit
def test_comparison_reporter_non_finite_metrics_render_na() -> None:
    """ComparisonReporter must treat NaN/Inf values as N/A instead of misattributing wins to config_b."""
    from harness.reporting.comparison_report import ComparisonReporter
    from harness.runner import StageRunResult
    from harness.scorers.latency import LatencyProfile

    base = StageRunResult(
        config_name="cfg_a",
        cache_state="warm",
        stage="retrieval",
        total_queries=1,
        successful_queries=1,
        failed_queries=0,
        mean_precision=float("nan"),
        mean_recall=0.80,
        mean_f1=0.80,
        mean_faithfulness=0.0,
        hallucination_count=0,
        hallucination_rate=0.0,
        latency_profile=LatencyProfile(p50_ms=float("inf"), p95_ms=50.0, p99_ms=60.0),
        category_metrics={},
        question_summaries=[],
    )
    other = base.model_copy(
        update={
            "config_name": "cfg_b",
            "mean_precision": 0.70,
            "latency_profile": LatencyProfile(p50_ms=40.0, p95_ms=50.0, p99_ms=60.0),
        }
    )

    comp = ComparisonReporter.compare("cfg_a", base, "cfg_b", other)
    prec_row = next(r for r in comp["metrics_comparison"] if r["metric"] == "Precision")
    assert prec_row["val_a"] == "N/A"
    assert prec_row["val_b"] == 0.70
    assert prec_row["winner"] == "N/A"

    p50_row = next(r for r in comp["metrics_comparison"] if r["metric"] == "Latency p50")
    assert p50_row["val_a"] == "N/A"
    assert p50_row["winner"] == "N/A"
    assert comp["wins_b"] == 0

    # When all comparable metrics are non-finite, overall winner must be N/A
    all_nan_a = base.model_copy(
        update={
            "mean_recall": float("nan"),
            "mean_f1": float("nan"),
            "latency_profile": LatencyProfile.model_construct(
                p50_ms=float("nan"), p95_ms=float("nan"), p99_ms=float("nan")
            ),
        }
    )
    comp_none = ComparisonReporter.compare("cfg_a", all_nan_a, "cfg_b", other)
    assert comp_none["winner"] == "N/A"
    assert comp_none["summary"] == "No comparable metrics were evaluated."


@pytest.mark.unit
def test_dashboard_kpi_formatting_and_unique_minute_chart_labels() -> None:
    """Verify dashboard KPI formatting returns N/A on missing/NaN and chart index labels remain unique."""
    import pandas as pd

    from harness.reporting.dashboard import _format_kpi_value, _prepare_chart_df

    mixed_row = pd.Series(
        {
            "retrieval_precision": 0.85,
            "faithfulness_avg": float("nan"),
            "latency_p50": float("inf"),
            "latency_p95": None,
            "bad_bool": True,
            "bad_str": "invalid",
        }
    )
    assert _format_kpi_value(mixed_row, "retrieval_precision", is_percent=True) == "85.0%"
    assert _format_kpi_value(mixed_row, "faithfulness_avg", is_percent=True) == "N/A"
    assert _format_kpi_value(mixed_row, "missing_metric", is_percent=True) == "N/A"
    assert _format_kpi_value(mixed_row, "latency_p50", is_percent=False) == "N/A"
    assert _format_kpi_value(mixed_row, "latency_p95", is_percent=False) == "N/A"
    assert _format_kpi_value(mixed_row, "bad_bool", is_percent=True) == "N/A"
    assert _format_kpi_value(mixed_row, "bad_str", is_percent=False) == "N/A"

    df = pd.DataFrame(
        [
            {"run_id": "run_1", "timestamp": "2026-11-24T10:15:01Z", "retrieval_precision": 0.80},
            {"run_id": "run_2", "timestamp": "2026-11-24T10:15:45Z", "retrieval_precision": 0.85},
            {"run_id": "run_1", "timestamp": "2026-11-24T10:15:59Z", "retrieval_precision": 0.90},
        ]
    )
    chart_df = _prepare_chart_df(df, ["retrieval_precision"])
    assert chart_df is not None
    assert len(chart_df.index) == 3
    assert chart_df.index.is_unique
    assert "run_1" in chart_df.index[0]
    assert "run_2" in chart_df.index[1]
