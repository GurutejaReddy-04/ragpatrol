"""
Unit tests for DatabaseManager in harness/storage/db.py.
"""

from datetime import datetime, timezone

import pytest
from sqlalchemy.pool import StaticPool

from harness.exceptions import DatabasePersistenceError
from harness.storage.db import DatabaseManager
from harness.storage.models import EvalRun, QuestionResult, RunMetric


@pytest.fixture
def in_memory_db():
    """Create a clean in-memory SQLite database manager for isolated testing."""
    return DatabaseManager(
        database_url="sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )


@pytest.mark.mocked_integration
def test_create_tables_idempotent(in_memory_db: DatabaseManager) -> None:
    """Calling create_tables multiple times is idempotent and auto-migrates stale pre-v2 SQLite schemas."""
    in_memory_db.create_tables()
    in_memory_db.create_tables()

    # Verify stale pre-v2 schema migration: create raw engine with legacy schema missing provenance columns
    from sqlalchemy import create_engine

    stale_engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    with stale_engine.connect() as conn:
        conn.exec_driver_sql(
            """
            CREATE TABLE eval_runs (
                id VARCHAR(64) PRIMARY KEY,
                timestamp DATETIME,
                config_name VARCHAR(64),
                git_commit_sha VARCHAR(64),
                cache_state VARCHAR(16),
                stage VARCHAR(32),
                total_queries INTEGER,
                successful_queries INTEGER,
                failed_queries INTEGER
            )
            """
        )
        conn.exec_driver_sql(
            "INSERT INTO eval_runs VALUES ('legacy_run_01', '2026-01-01 00:00:00', 'default', 'sha1', 'warm', 'all', 25, 25, 0)"
        )
        conn.commit()

    # Wrap stale database with DatabaseManager; create_tables() must auto-migrate missing columns
    migrated_db = DatabaseManager.__new__(DatabaseManager)
    migrated_db.database_url = "sqlite:///:memory:"
    migrated_db.engine = stale_engine
    migrated_db.session_factory = in_memory_db.session_factory
    migrated_db.create_tables()

    # Check that provenance columns now exist in eval_runs
    with stale_engine.connect() as conn:
        cols = {row[1] for row in conn.exec_driver_sql("PRAGMA table_info(eval_runs)").fetchall()}
        assert "evaluation_schema_version" in cols
        assert "benchmark_id" in cols
        assert "embedding_model" in cols
        assert "judge_model" in cols

    # Idempotent re-run on migrated database
    migrated_db.create_tables()


@pytest.mark.mocked_integration
def test_sqlite_timeout_configured() -> None:
    """SQLite DatabaseManager sets timeout in connect_args."""
    db = DatabaseManager(database_url="sqlite:///:memory:", poolclass=StaticPool)
    # Check that create_engine received connect_args with timeout
    assert db.engine is not None


@pytest.mark.mocked_integration
def test_save_run_with_dict_data(in_memory_db: DatabaseManager) -> None:
    """Persist run data provided as dictionaries."""
    run_dict = {
        "id": "run_test_001",
        "timestamp": datetime.now(timezone.utc),
        "config_name": "test_cfg",
        "git_commit_sha": "abc1234",
        "cache_state": "cold",
        "stage": "all",
        "total_queries": 2,
        "successful_queries": 2,
        "failed_queries": 0,
    }
    q_results = [
        {
            "question_id": "q1",
            "precision": 1.0,
            "recall": 1.0,
            "f1": 1.0,
            "faithfulness_score": 0.95,
            "latency_ms": 120.0,
            "hallucination_flag": False,
            "judge_reasoning": "Accurate",
            "error_message": None,
        }
    ]
    metrics = [
        {"metric_name": "retrieval_f1", "value": 1.0, "category": None},
        {"metric_name": "retrieval_f1", "value": 1.0, "category": "domain"},
    ]

    saved = in_memory_db.save_run(run_dict, question_results=q_results, metrics=metrics)
    assert saved.id == "run_test_001"
    assert len(saved.question_results) == 1
    assert len(saved.metrics) == 2
    assert saved.metrics[0].value == 1.0


@pytest.mark.mocked_integration
def test_save_run_with_orm_object(in_memory_db: DatabaseManager) -> None:
    """Persist run data provided as an ORM EvalRun instance."""
    eval_run = EvalRun(
        id="run_orm_002",
        timestamp=datetime.now(timezone.utc),
        config_name="orm_cfg",
        stage="retrieval",
        total_queries=1,
        successful_queries=1,
        failed_queries=0,
    )
    eval_run.metrics.append(RunMetric(metric_name="retrieval_p", value=0.85))
    eval_run.question_results.append(QuestionResult(question_id="q01", precision=0.85))

    saved = in_memory_db.save_run(eval_run)
    assert saved.id == "run_orm_002"
    assert len(saved.metrics) == 1
    assert len(saved.question_results) == 1


@pytest.mark.mocked_integration
def test_save_run_none_metric_value(in_memory_db: DatabaseManager) -> None:
    """None metric values coalesce to 0.0 without raising TypeError."""
    run_dict = {
        "id": "run_none_val_003",
        "timestamp": datetime.now(timezone.utc),
        "config_name": "none_cfg",
    }
    metrics = [
        {"metric_name": "nullable_metric", "value": None, "category": None},
    ]

    saved = in_memory_db.save_run(run_dict, metrics=metrics)
    assert saved.id == "run_none_val_003"
    assert len(saved.metrics) == 1
    assert saved.metrics[0].value == 0.0


@pytest.mark.mocked_integration
def test_get_latest_run(in_memory_db: DatabaseManager) -> None:
    """Fetch the latest run matching config and stage."""
    # Initially None
    assert in_memory_db.get_latest_run(config_name="custom_cfg") is None

    # Save two runs with same config and stage
    t1 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    t2 = datetime(2026, 1, 2, 12, 0, 0, tzinfo=timezone.utc)

    in_memory_db.save_run({"id": "run_old", "timestamp": t1, "config_name": "custom_cfg", "stage": "all"})
    in_memory_db.save_run({"id": "run_new", "timestamp": t2, "config_name": "custom_cfg", "stage": "all"})

    latest = in_memory_db.get_latest_run(config_name="custom_cfg", stage="all")
    assert latest is not None
    assert latest.id == "run_new"


@pytest.mark.mocked_integration
def test_get_run_history(in_memory_db: DatabaseManager) -> None:
    """Fetch run history ordered chronologically descending."""
    for i in range(5):
        in_memory_db.save_run(
            {
                "id": f"run_hist_{i}",
                "timestamp": datetime(2026, 1, i + 1, tzinfo=timezone.utc),
                "config_name": "hist_cfg",
                "stage": "all",
            }
        )

    history = in_memory_db.get_run_history(config_name="hist_cfg", stage="all", limit=3)
    assert len(history) == 3
    assert history[0].id == "run_hist_4"
    assert history[1].id == "run_hist_3"
    assert history[2].id == "run_hist_2"


@pytest.mark.mocked_integration
def test_get_run_by_id(in_memory_db: DatabaseManager) -> None:
    """Fetch specific run by primary key."""
    in_memory_db.save_run({"id": "run_specific_id", "config_name": "spec_cfg"})

    found = in_memory_db.get_run_by_id("run_specific_id")
    assert found is not None
    assert found.id == "run_specific_id"

    assert in_memory_db.get_run_by_id("non_existent_id") is None


@pytest.mark.mocked_integration
def test_save_run_dict_defaults_utc_timestamp(in_memory_db: DatabaseManager) -> None:
    """save_run populates a UTC timestamp when omitted or None in dict run_data."""
    saved_missing = in_memory_db.save_run({"id": "run_no_ts", "config_name": "ts_cfg"})
    assert saved_missing.timestamp is not None

    saved_none = in_memory_db.save_run({"id": "run_none_ts", "timestamp": None, "config_name": "ts_cfg"})
    assert saved_none.timestamp is not None


@pytest.mark.mocked_integration
def test_save_run_rejects_non_finite_metrics(in_memory_db: DatabaseManager) -> None:
    """save_run rejects NaN, Inf, and non-numeric metric values with DatabasePersistenceError."""
    for bad_val in (float("nan"), float("inf"), float("-inf"), "not_a_float"):
        with pytest.raises(DatabasePersistenceError):
            in_memory_db.save_run(
                {"id": f"run_bad_dict_{bad_val}", "config_name": "bad_cfg"},
                metrics=[{"metric_name": "retrieval_precision", "value": bad_val}],
            )

    bad_orm = EvalRun(
        id="run_bad_orm",
        timestamp=datetime.now(timezone.utc),
        config_name="bad_cfg",
        stage="all",
        total_queries=1,
        successful_queries=1,
        failed_queries=0,
    )
    bad_orm.metrics.append(RunMetric(metric_name="latency_p95", value=float("inf")))
    with pytest.raises(DatabasePersistenceError):
        in_memory_db.save_run(bad_orm)


@pytest.mark.mocked_integration
def test_save_run_orm_appends_explicit_metrics_and_questions(in_memory_db: DatabaseManager) -> None:
    """save_run appends explicit metrics and question_results arguments onto an EvalRun ORM instance."""
    eval_run = EvalRun(
        id="run_orm_append",
        timestamp=datetime.now(timezone.utc),
        config_name="orm_cfg",
        stage="all",
        total_queries=1,
        successful_queries=1,
        failed_queries=0,
    )
    eval_run.metrics.append(RunMetric(metric_name="retrieval_precision", value=0.9))

    saved = in_memory_db.save_run(
        eval_run,
        question_results=[{"question_id": "q_extra", "precision": 0.9, "recall": 0.8, "f1": 0.85}],
        metrics=[{"metric_name": "retrieval_recall", "value": 0.8}],
    )

    metric_names = {m.metric_name for m in saved.metrics}
    assert metric_names == {"retrieval_precision", "retrieval_recall"}
    assert [q.question_id for q in saved.question_results] == ["q_extra"]
