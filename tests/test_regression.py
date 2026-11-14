"""
Unit tests for regression detection and quality gating.

Uses in-memory SQLite with StaticPool for fast, isolated, deterministic testing.
"""

from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy.pool import StaticPool

from harness.exceptions import ConfigValidationError
from harness.regression_check import RegressionChecker
from harness.storage.db import DatabaseManager
from harness.storage.models import EvalRun, RunMetric


@pytest.fixture
def in_memory_db() -> DatabaseManager:
    """Fixture providing an isolated in-memory SQLite database instance."""
    db = DatabaseManager(
        database_url="sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    return db


def create_mock_run(
    db: DatabaseManager,
    run_id: str,
    timestamp: datetime,
    metrics_dict: dict[str, float],
    config_name: str = "default",
    stage: str = "all",
) -> EvalRun:
    """Helper to persist a test evaluation run with metrics."""
    run = EvalRun(
        id=run_id,
        timestamp=timestamp,
        config_name=config_name,
        stage=stage,
        cache_state="warm",
        total_queries=25,
        successful_queries=25,
        failed_queries=0,
    )
    for m_name, val in metrics_dict.items():
        run.metrics.append(RunMetric(metric_name=m_name, value=val))

    return db.save_run(run)


@pytest.mark.mocked_integration
def test_no_prior_run(in_memory_db: DatabaseManager) -> None:
    """A baseline run without preceding historical runs must pass with 'no_prior_run'."""
    now = datetime.now(timezone.utc)
    create_mock_run(
        in_memory_db,
        run_id="run_baseline",
        timestamp=now,
        metrics_dict={"retrieval_precision": 0.80, "retrieval_recall": 0.80},
    )

    checker = RegressionChecker(db_manager=in_memory_db)
    res = checker.check(config_name="default", stage="all")

    assert res["passed"] is True
    assert res["status"] == "no_prior_run"
    assert len(res["regressions"]) == 0
    assert res["current"]["retrieval_precision"] == 0.80


@pytest.mark.mocked_integration
def test_clear_regression_precision_drop(in_memory_db: DatabaseManager) -> None:
    """A 0.10 precision drop (exceeding 0.05 limit) must fail the regression check."""
    t0 = datetime.now(timezone.utc) - timedelta(hours=1)
    t1 = datetime.now(timezone.utc)

    # Historical run
    create_mock_run(
        in_memory_db,
        run_id="run_prev",
        timestamp=t0,
        metrics_dict={"retrieval_precision": 0.85, "retrieval_f1": 0.85},
    )
    # Current run with drop of 0.10
    create_mock_run(
        in_memory_db,
        run_id="run_curr",
        timestamp=t1,
        metrics_dict={"retrieval_precision": 0.75, "retrieval_f1": 0.85},
    )

    checker = RegressionChecker(db_manager=in_memory_db)
    res = checker.check(config_name="default", stage="all")

    assert res["passed"] is False
    assert res["status"] == "regression_detected"
    assert len(res["regressions"]) == 1
    reg = res["regressions"][0]
    assert reg["metric"] == "retrieval_precision"
    assert reg["delta"] == -0.10


@pytest.mark.mocked_integration
def test_clear_improvement(in_memory_db: DatabaseManager) -> None:
    """Metric improvements must pass with zero regression flags."""
    t0 = datetime.now(timezone.utc) - timedelta(hours=1)
    t1 = datetime.now(timezone.utc)

    create_mock_run(
        in_memory_db,
        run_id="run_prev",
        timestamp=t0,
        metrics_dict={"retrieval_precision": 0.70, "faithfulness_avg": 0.75},
    )
    create_mock_run(
        in_memory_db,
        run_id="run_curr",
        timestamp=t1,
        metrics_dict={"retrieval_precision": 0.85, "faithfulness_avg": 0.90},
    )

    checker = RegressionChecker(db_manager=in_memory_db)
    res = checker.check(config_name="default", stage="all")

    assert res["passed"] is True
    assert len(res["regressions"]) == 0


@pytest.mark.mocked_integration
def test_within_tolerance_noise(in_memory_db: DatabaseManager) -> None:
    """A 0.03 drop within the 0.05 tolerance limit must pass."""
    t0 = datetime.now(timezone.utc) - timedelta(hours=1)
    t1 = datetime.now(timezone.utc)

    create_mock_run(
        in_memory_db,
        run_id="run_prev",
        timestamp=t0,
        metrics_dict={"retrieval_precision": 0.85},
    )
    create_mock_run(
        in_memory_db,
        run_id="run_curr",
        timestamp=t1,
        metrics_dict={"retrieval_precision": 0.82},
    )

    checker = RegressionChecker(db_manager=in_memory_db)
    res = checker.check(config_name="default", stage="all")

    assert res["passed"] is True
    assert len(res["regressions"]) == 0


@pytest.mark.mocked_integration
def test_missing_metrics_handled_gracefully(in_memory_db: DatabaseManager) -> None:
    """Disparate metrics across runs must be handled without throwing errors."""
    t0 = datetime.now(timezone.utc) - timedelta(hours=1)
    t1 = datetime.now(timezone.utc)

    create_mock_run(
        in_memory_db,
        run_id="run_prev",
        timestamp=t0,
        metrics_dict={"retrieval_precision": 0.80, "extra_metric": 0.99},
    )
    create_mock_run(
        in_memory_db,
        run_id="run_curr",
        timestamp=t1,
        metrics_dict={"retrieval_precision": 0.80, "different_metric": 0.50},
    )

    checker = RegressionChecker(db_manager=in_memory_db)
    res = checker.check(config_name="default", stage="all")

    assert res["passed"] is True
    assert len(res["regressions"]) == 0


@pytest.mark.mocked_integration
def test_latency_p95_relative_increase(in_memory_db: DatabaseManager) -> None:
    """Latency p95 increasing by >20% relative must trigger regression."""
    t0 = datetime.now(timezone.utc) - timedelta(hours=1)
    t1 = datetime.now(timezone.utc)

    # 100ms -> 130ms is +30% increase
    create_mock_run(
        in_memory_db,
        run_id="run_prev",
        timestamp=t0,
        metrics_dict={"latency_p95": 100.0},
    )
    create_mock_run(
        in_memory_db,
        run_id="run_curr",
        timestamp=t1,
        metrics_dict={"latency_p95": 130.0},
    )

    checker = RegressionChecker(db_manager=in_memory_db)
    res = checker.check(config_name="default", stage="all")

    assert res["passed"] is False
    assert len(res["regressions"]) == 1
    assert res["regressions"][0]["metric"] == "latency_p95"
    assert res["regressions"][0]["delta"] == 0.30


@pytest.mark.mocked_integration
def test_mandatory_metric_missing_fails_closed(in_memory_db: DatabaseManager) -> None:
    """When a core quality metric exists in baseline but drops from current run, gate must fail closed."""
    t0 = datetime.now(timezone.utc) - timedelta(hours=1)
    t1 = datetime.now(timezone.utc)

    create_mock_run(
        in_memory_db,
        run_id="run_prev",
        timestamp=t0,
        metrics_dict={"retrieval_precision": 0.85, "faithfulness_avg": 0.90},
    )
    # Current run silently dropped retrieval_precision
    create_mock_run(
        in_memory_db,
        run_id="run_curr",
        timestamp=t1,
        metrics_dict={"faithfulness_avg": 0.90},
    )

    checker = RegressionChecker(db_manager=in_memory_db)
    res = checker.check(config_name="default", stage="all")

    assert res["passed"] is False
    assert res["status"] == "missing_required_metric"
    assert any(
        r["metric"] == "retrieval_precision" and r["type"] == "missing_required_metric" for r in res["regressions"]
    )


@pytest.mark.mocked_integration
def test_explicit_required_metrics_missing_fails_closed(in_memory_db: DatabaseManager) -> None:
    """When required_metrics list is specified, any missing metric must fail closed."""
    now = datetime.now(timezone.utc)
    create_mock_run(
        in_memory_db,
        run_id="run_baseline",
        timestamp=now,
        metrics_dict={"retrieval_precision": 0.85},
    )

    checker = RegressionChecker(db_manager=in_memory_db)
    res = checker.check(
        config_name="default",
        stage="all",
        required_metrics=["retrieval_precision", "retrieval_recall"],
    )

    assert res["passed"] is False
    assert res["status"] == "missing_required_metric"
    assert any(r["metric"] == "retrieval_recall" for r in res["regressions"])


@pytest.mark.mocked_integration
def test_non_finite_metric_fails_closed(in_memory_db: DatabaseManager) -> None:
    """Non-finite metrics (NaN / Inf) in stored runs must immediately fail the quality gate."""
    now = datetime.now(timezone.utc)
    corrupted_run = EvalRun(
        id="run_inf",
        timestamp=now,
        config_name="default",
        stage="all",
        cache_state="warm",
        total_queries=25,
        successful_queries=25,
        failed_queries=0,
    )
    corrupted_run.metrics.append(RunMetric(metric_name="retrieval_precision", value=float("inf")))
    with in_memory_db.get_session() as session:
        session.add(corrupted_run)
        session.commit()

    checker = RegressionChecker(db_manager=in_memory_db)
    res = checker.check(config_name="default", stage="all")

    assert res["passed"] is False
    assert any(r["type"] == "non_finite_metric" for r in res["regressions"])


@pytest.mark.mocked_integration
def test_execution_health_query_failure_rate_gate(in_memory_db: DatabaseManager) -> None:
    """When query failure rate exceeds threshold (e.g. 24 failed / 25 total), gate must fail closed."""
    t0 = datetime.now(timezone.utc) - timedelta(hours=1)
    t1 = datetime.now(timezone.utc)

    # Healthy baseline
    create_mock_run(
        in_memory_db,
        run_id="run_prev",
        timestamp=t0,
        metrics_dict={"retrieval_precision": 0.90},
    )

    # 24 failed queries out of 25, 1 success with 100% precision
    bad_run = EvalRun(
        id="run_curr_failures",
        timestamp=t1,
        config_name="default",
        stage="all",
        cache_state="warm",
        total_queries=25,
        successful_queries=1,
        failed_queries=24,
    )
    bad_run.metrics.append(RunMetric(metric_name="retrieval_precision", value=1.0))
    in_memory_db.save_run(bad_run)

    checker = RegressionChecker(db_manager=in_memory_db)
    res = checker.check(config_name="default", stage="all")

    assert res["passed"] is False
    assert res["status"] == "execution_health_failed"
    assert any(r["type"] == "execution_health_failed" for r in res["regressions"])


@pytest.mark.mocked_integration
def test_drop_boundary_float_precision_tolerance(in_memory_db: DatabaseManager) -> None:
    """Verify exact boundary drop (0.80 -> 0.75) passes via _FLOAT_TOL while 0.80 -> 0.749 fails."""
    t0 = datetime.now(timezone.utc) - timedelta(hours=2)
    t1 = datetime.now(timezone.utc) - timedelta(hours=1)
    t2 = datetime.now(timezone.utc)

    create_mock_run(
        in_memory_db,
        run_id="run_base",
        timestamp=t0,
        config_name="boundary_cfg",
        metrics_dict={"retrieval_precision": 0.80},
    )
    create_mock_run(
        in_memory_db,
        run_id="run_exact_boundary",
        timestamp=t1,
        config_name="boundary_cfg",
        metrics_dict={"retrieval_precision": 0.75},
    )

    checker = RegressionChecker(db_manager=in_memory_db)
    res_pass = checker.check(config_name="boundary_cfg", stage="all")
    assert res_pass["passed"] is True
    assert res_pass["regressions"] == []

    create_mock_run(
        in_memory_db,
        run_id="run_over_boundary",
        timestamp=t2,
        config_name="boundary_cfg",
        metrics_dict={"retrieval_precision": 0.749},
    )
    # Compare 0.80 -> 0.749 by using a separate config with t0=0.80 and t1=0.749
    create_mock_run(
        in_memory_db,
        run_id="run_fail_base",
        timestamp=t0,
        config_name="boundary_fail_cfg",
        metrics_dict={"retrieval_precision": 0.80},
    )
    create_mock_run(
        in_memory_db,
        run_id="run_fail_curr",
        timestamp=t1,
        config_name="boundary_fail_cfg",
        metrics_dict={"retrieval_precision": 0.749},
    )
    res_fail = checker.check(config_name="boundary_fail_cfg", stage="all")
    assert res_fail["passed"] is False
    assert any(r["metric"] == "retrieval_precision" and r["type"] == "drop" for r in res_fail["regressions"])


@pytest.mark.unit
def test_regression_checker_nan_threshold_raises_config_error(in_memory_db: DatabaseManager) -> None:
    """Non-finite or invalid thresholds must raise ConfigValidationError at initialization."""
    for bad_val in (float("nan"), float("inf"), True, "not_a_number"):
        with pytest.raises(ConfigValidationError):
            RegressionChecker(
                db_manager=in_memory_db,
                thresholds={"retrieval_precision_drop": bad_val},
            )


@pytest.mark.mocked_integration
def test_regression_checker_context_manager_closes_owned_db(tmp_path) -> None:
    """RegressionChecker context manager disposes owned DB engine and leaves external DB untouched."""
    from unittest.mock import MagicMock

    from harness.config import HarnessSettings

    external_db = MagicMock(spec=DatabaseManager)
    with RegressionChecker(db_manager=external_db) as ext_checker:
        assert ext_checker.db is external_db
    external_db.close.assert_not_called()

    settings = HarnessSettings()
    settings.storage.database_url = f"sqlite:///{(tmp_path / 'checker_owned.db').as_posix()}"
    with RegressionChecker(settings=settings) as owned_checker:
        owned_checker.db.engine.dispose = MagicMock(wraps=owned_checker.db.engine.dispose)
        dispose_spy = owned_checker.db.engine.dispose
    dispose_spy.assert_called_once()
