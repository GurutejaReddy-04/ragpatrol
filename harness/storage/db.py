"""
Database persistence manager for evaluation runs and trend tracking.

Supports both SQLite (default) and PostgreSQL (via DATABASE_URL env var).
Provides atomic multi-entity run persistence and query helpers for regression analysis.
"""

import logging
import math
import os
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import create_engine, event, select
from sqlalchemy.engine import make_url
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session, selectinload, sessionmaker

from harness.exceptions import DatabasePersistenceError
from harness.storage.models import Base, EvalRun, QuestionResult, RunMetric

logger = logging.getLogger(__name__)


def _validate_metric_value(metric_name: str, raw_val: Any) -> float:
    """Coerce None to 0.0 and ensure metric values are finite numbers."""
    if raw_val is None:
        return 0.0
    try:
        numeric_val = float(raw_val)
    except (TypeError, ValueError) as e:
        raise DatabasePersistenceError(f"Invalid metric value for '{metric_name}': {raw_val!r}") from e
    if not math.isfinite(numeric_val):
        raise DatabasePersistenceError(f"Non-finite metric value for '{metric_name}': {raw_val!r}")
    return numeric_val


def _coerce_question_result(qr: QuestionResult | dict[str, Any]) -> QuestionResult:
    """Convert a question result mapping or ORM model into a QuestionResult."""
    if isinstance(qr, QuestionResult):
        return qr
    return QuestionResult(
        question_id=qr["question_id"],
        precision=qr.get("precision", 0.0),
        recall=qr.get("recall", 0.0),
        f1=qr.get("f1", 0.0),
        faithfulness_score=qr.get("faithfulness_score", 0.0),
        latency_ms=qr.get("latency_ms", 0.0),
        hallucination_flag=qr.get("hallucination_flag", False),
        judge_reasoning=qr.get("judge_reasoning"),
        error_message=qr.get("error_message"),
    )


def _coerce_run_metric(m: RunMetric | dict[str, Any]) -> RunMetric:
    """Validate and convert a metric mapping or ORM model into a RunMetric."""
    if isinstance(m, RunMetric):
        _validate_metric_value(m.metric_name, m.value)
        return m
    metric_name = m["metric_name"]
    val = _validate_metric_value(metric_name, m.get("value"))
    return RunMetric(
        metric_name=metric_name,
        value=val,
        category=m.get("category"),
    )


class DatabaseManager:
    """
    Manages database connection lifecycle, schema initialization, and run queries.
    """

    def __init__(self, database_url: str | None = None, **engine_kwargs: Any) -> None:
        """
        Initialize database engine and session maker.

        :param database_url: Optional connection URL. Defaults to DATABASE_URL env var or sqlite:///eval_runs.db.
        :param engine_kwargs: Additional arguments passed to create_engine (e.g. poolclass, connect_args).
        """
        raw_url = database_url or os.getenv("DATABASE_URL") or "sqlite:///eval_runs.db"
        self.database_url: str = str(raw_url)
        url_obj = make_url(self.database_url)
        self._is_sqlite: bool = url_obj.drivername.startswith("sqlite")

        # Auto-create local directories for file-based SQLite databases
        if self._is_sqlite and url_obj.database and url_obj.database != ":memory:":
            parent_dir = Path(url_obj.database).parent
            if parent_dir and not parent_dir.exists():
                parent_dir.mkdir(parents=True, exist_ok=True)

        # Merge SQLite-specific timeout into caller connect_args without dropping existing keys
        if self._is_sqlite:
            connect_args = dict(engine_kwargs.get("connect_args") or {})
            connect_args.setdefault("timeout", 30)
            engine_kwargs["connect_args"] = connect_args

        self.engine = create_engine(self.database_url, **engine_kwargs)
        if self._is_sqlite:

            @event.listens_for(self.engine, "connect")
            def _configure_sqlite_pragmas(dbapi_connection: Any, _connection_record: Any) -> None:
                cursor = dbapi_connection.cursor()
                try:
                    cursor.execute("PRAGMA journal_mode=WAL;")
                    cursor.execute("PRAGMA busy_timeout=30000;")
                    cursor.execute("PRAGMA foreign_keys=ON;")
                finally:
                    cursor.close()

        self.session_factory = sessionmaker(bind=self.engine, expire_on_commit=False)
        self.create_tables()
        logger.debug("DatabaseManager initialized with URL: %s", self.database_url)

    def __enter__(self) -> "DatabaseManager":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Dispose underlying SQLAlchemy engine and connection pool."""
        self.engine.dispose()

    def create_tables(self) -> None:
        """Create all required relational tables if they do not exist, with defensive schema migration."""
        Base.metadata.create_all(self.engine)
        is_sqlite = getattr(self, "_is_sqlite", None)
        if is_sqlite is None:
            is_sqlite = make_url(self.database_url).drivername.startswith("sqlite")
        # Defensive schema migration: ensure provenance columns exist on eval_runs for SQLite
        if is_sqlite:
            with self.engine.begin() as conn:
                result = conn.exec_driver_sql("PRAGMA table_info(eval_runs)").fetchall()
                existing_cols = {row[1] for row in result}
                if existing_cols:
                    new_cols = [
                        ("evaluation_schema_version", "VARCHAR(32) DEFAULT '2.0'"),
                        ("benchmark_id", "VARCHAR(64) DEFAULT 'citebase_25'"),
                        ("embedding_model", "VARCHAR(128) DEFAULT 'all-MiniLM-L6-v2'"),
                        ("judge_model", "VARCHAR(64) DEFAULT 'gemini-2.5-flash'"),
                    ]
                    for col_name, col_def in new_cols:
                        if col_name not in existing_cols:
                            try:
                                conn.exec_driver_sql(f"ALTER TABLE eval_runs ADD COLUMN {col_name} {col_def}")
                            except OperationalError as e:
                                if "duplicate column name" not in str(e).lower():
                                    raise

    def get_session(self) -> Session:
        """Produce a new scoped database session."""
        return self.session_factory()

    def save_run(
        self,
        run_data: EvalRun | dict[str, Any],
        question_results: Sequence[QuestionResult | dict[str, Any]] | None = None,
        metrics: Sequence[RunMetric | dict[str, Any]] | None = None,
    ) -> EvalRun:
        """
        Persist a complete evaluation run with associated metrics and question records atomically.

        :param run_data: Populated EvalRun ORM instance or dictionary of run fields.
        :param question_results: Optional sequence of question result dictionaries or ORM models.
        :param metrics: Optional sequence of metric dictionaries or ORM models.
        :return: Persisted EvalRun object.
        """
        with self.get_session() as session:
            with session.begin():
                if isinstance(run_data, EvalRun):
                    eval_run = run_data
                    for existing_metric in eval_run.metrics:
                        _validate_metric_value(existing_metric.metric_name, existing_metric.value)
                else:
                    ts = run_data.get("timestamp")
                    if ts is None:
                        ts = datetime.now(timezone.utc)
                    eval_run = EvalRun(
                        id=run_data["id"],
                        timestamp=ts,
                        config_name=run_data.get("config_name", "default"),
                        git_commit_sha=run_data.get("git_commit_sha"),
                        cache_state=run_data.get("cache_state", "cold"),
                        stage=run_data.get("stage", "all"),
                        total_queries=run_data.get("total_queries", 0),
                        successful_queries=run_data.get("successful_queries", 0),
                        failed_queries=run_data.get("failed_queries", 0),
                        evaluation_schema_version=run_data.get("evaluation_schema_version", "2.0"),
                        benchmark_id=run_data.get("benchmark_id", "citebase_25"),
                        embedding_model=run_data.get("embedding_model", "all-MiniLM-L6-v2"),
                        judge_model=run_data.get("judge_model", "gemini-2.5-flash"),
                    )

                if question_results:
                    for qr in question_results:
                        eval_run.question_results.append(_coerce_question_result(qr))

                if metrics:
                    for m in metrics:
                        eval_run.metrics.append(_coerce_run_metric(m))

                session.add(eval_run)

            session.refresh(eval_run)
            logger.info(
                "Persisted EvalRun %s with %d metrics and %d question records.",
                eval_run.id,
                len(eval_run.metrics),
                len(eval_run.question_results),
            )
            return eval_run

    def get_latest_run(self, config_name: str = "default", stage: str = "all") -> EvalRun | None:
        """
        Fetch the most recent evaluation run matching a specified config and stage.

        :param config_name: Targeted configuration tag.
        :param stage: Targeted evaluation pipeline stage.
        :return: Most recent EvalRun or None if no matching runs exist.
        """
        with self.get_session() as session:
            stmt = (
                select(EvalRun)
                .options(selectinload(EvalRun.metrics), selectinload(EvalRun.question_results))
                .where(
                    EvalRun.config_name == config_name,
                    EvalRun.stage == stage,
                )
                .order_by(EvalRun.timestamp.desc(), EvalRun.id.desc())
                .limit(1)
            )
            return session.scalars(stmt).first()

    def get_run_history(
        self,
        config_name: str = "default",
        stage: str = "all",
        cache_state: str | None = None,
        limit: int = 20,
    ) -> list[EvalRun]:
        """
        Retrieve historical evaluation runs for trend tracking and regression analysis.

        :param config_name: Targeted configuration tag.
        :param stage: Targeted evaluation pipeline stage.
        :param cache_state: Optional cache state filter ('cold' | 'warm') to prevent run collisions.
        :param limit: Maximum historical records to return.
        :return: Chronological list of historical runs (newest first).
        """
        with self.get_session() as session:
            stmt = (
                select(EvalRun)
                .options(selectinload(EvalRun.metrics), selectinload(EvalRun.question_results))
                .where(
                    EvalRun.config_name == config_name,
                    EvalRun.stage == stage,
                )
            )
            if cache_state is not None:
                stmt = stmt.where(EvalRun.cache_state == cache_state)

            stmt = stmt.order_by(EvalRun.timestamp.desc(), EvalRun.id.desc()).limit(limit)
            return list(session.scalars(stmt).all())

    def get_run_by_id(self, run_id: str) -> EvalRun | None:
        """
        Retrieve a specific run by ID for detailed analysis or report generation.

        :param run_id: Primary key of targeted run.
        :return: Matching EvalRun or None.
        """
        with self.get_session() as session:
            stmt = (
                select(EvalRun)
                .options(selectinload(EvalRun.metrics), selectinload(EvalRun.question_results))
                .where(EvalRun.id == run_id)
            )
            return session.scalars(stmt).first()
