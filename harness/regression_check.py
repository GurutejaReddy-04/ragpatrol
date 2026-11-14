"""
RAGPatrol — Regression detection and quality gating module.

Compares the latest evaluation run against historical baselines to flag
configured policy degradations in retrieval, faithfulness, or latency percentiles.
Serves as the primary CI/CD automated gate.
"""

import argparse
import logging
import math
import sys
from typing import Any

from harness.config import HarnessSettings, get_settings, load_env_file
from harness.exceptions import ConfigValidationError
from harness.storage.db import DatabaseManager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("regression_check")

_FLOAT_TOL = 1e-9

DEFAULT_THRESHOLDS = {
    "retrieval_precision_drop": 0.05,
    "retrieval_recall_drop": 0.05,
    "retrieval_f1_drop": 0.05,
    "faithfulness_avg_drop": 0.10,
    "faithfulness_coverage_drop": 0.10,  # 10% maximum drop in evaluated coverage
    "min_faithfulness_coverage": None,  # Opt-in threshold: enabled via --min-faithfulness-coverage or explicit config
    "latency_p95_increase": 0.20,  # 20% relative increase
    "query_success_rate_drop": 0.05,
    "max_failure_rate": 0.05,  # 5% maximum allowed query failure rate
    "min_successful_queries": 1,
}

GATE_CORE_METRICS = {
    "retrieval_precision",
    "retrieval_recall",
    "retrieval_f1",
    "faithfulness_avg",
    "faithfulness_coverage",
    "latency_p95",
}

STAGE_REQUIRED_METRICS: dict[str, list[str]] = {
    "retrieval": ["retrieval_precision", "retrieval_recall", "retrieval_f1"],
    "faithfulness": ["faithfulness_avg", "faithfulness_coverage"],
    "latency": ["latency_p95"],
    "all": ["retrieval_precision", "retrieval_recall", "retrieval_f1", "latency_p95"],
}

_ABSOLUTE_THRESHOLD_SPECS: tuple[tuple[str, str, str, str], ...] = (
    ("retrieval_precision", "min_precision", "min", "minimum retrieval precision floor"),
    ("retrieval_recall", "min_recall", "min", "minimum retrieval recall floor"),
    ("retrieval_f1", "min_f1", "min", "minimum retrieval F1 floor"),
    ("faithfulness_avg", "min_faithfulness_score", "min", "minimum faithfulness score floor"),
    ("latency_p95", "max_p95_ms", "max", "maximum p95 latency ceiling (ms)"),
    ("latency_p99", "max_p99_ms", "max", "maximum p99 latency ceiling (ms)"),
)

_DROP_METRIC_SPECS: tuple[tuple[str, str, float], ...] = (
    ("retrieval_precision", "retrieval_precision_drop", 0.05),
    ("retrieval_recall", "retrieval_recall_drop", 0.05),
    ("retrieval_f1", "retrieval_f1_drop", 0.05),
    ("faithfulness_avg", "faithfulness_avg_drop", 0.10),
    ("query_success_rate", "query_success_rate_drop", 0.05),
)

_NON_NUMERIC_THRESHOLD_KEYS = frozenset({"required_metrics"})


def _validate_thresholds(thresholds: dict[str, Any]) -> None:
    """Validate that all configured numeric thresholds are finite numbers."""
    for key, raw_val in thresholds.items():
        if key in _NON_NUMERIC_THRESHOLD_KEYS or raw_val is None:
            continue
        if isinstance(raw_val, bool):
            raise ConfigValidationError(f"Threshold '{key}' must be a finite number, got bool ({raw_val!r}).")
        try:
            numeric_val = float(raw_val)
        except (TypeError, ValueError) as exc:
            raise ConfigValidationError(f"Threshold '{key}' must be a finite number, got {raw_val!r}.") from exc
        if not math.isfinite(numeric_val):
            raise ConfigValidationError(f"Threshold '{key}' must be a finite number, got {raw_val!r}.")


def _extract_run_metrics(run: Any) -> dict[str, float | None]:
    """Extract run-level metrics, checking for None and finiteness before rounding."""
    metrics: dict[str, float | None] = {}
    for m in run.metrics:
        if m.category is not None:
            continue
        val = m.value
        if val is None:
            metrics[m.metric_name] = None
        elif math.isfinite(val):
            metrics[m.metric_name] = round(val, 4)
        else:
            metrics[m.metric_name] = val
    return metrics


def _classify_gate_status(regressions: list[dict[str, Any]]) -> str:
    """Derive deterministic failure status from detected regression/violation records."""
    if not regressions:
        return "passed"
    types = {r["type"] for r in regressions}
    if "invalid_baseline" in types:
        return "invalid_baseline"
    if types & {"execution_health_failed", "insufficient_coverage"}:
        return "execution_health_failed"
    if types & {"missing_required_metric", "non_finite_metric"}:
        return "missing_required_metric"
    if (
        "threshold_violation" in types
        and "drop" not in types
        and "increase" not in types
        and "coverage_drop" not in types
    ):
        return "threshold_violation"
    return "regression_detected"


class RegressionChecker:
    """
    Evaluates deltas between the most recent run and its preceding historical run,
    while enforcing absolute SLA floors and ceilings from HarnessSettings.
    """

    def __init__(
        self,
        db_manager: DatabaseManager | None = None,
        thresholds: dict[str, Any] | None = None,
        required_metrics: list[str] | None = None,
        enforce_required: bool = False,
        settings: HarnessSettings | None = None,
    ) -> None:
        """
        Initialize the regression checker with database access and gating thresholds.
        """
        resolved_settings = settings or get_settings()
        self.settings = resolved_settings
        self.thresholds: dict[str, Any] = {
            **DEFAULT_THRESHOLDS,
            "min_precision": resolved_settings.metrics.retrieval.min_precision,
            "min_recall": resolved_settings.metrics.retrieval.min_recall,
            "min_f1": resolved_settings.metrics.retrieval.min_f1,
            "min_faithfulness_score": resolved_settings.metrics.faithfulness.min_score,
            "max_p95_ms": resolved_settings.metrics.latency.max_p95_ms,
            "max_p99_ms": resolved_settings.metrics.latency.max_p99_ms,
        }
        if thresholds:
            self.thresholds.update(thresholds)
        _validate_thresholds(self.thresholds)
        self.required_metrics = required_metrics
        self.enforce_required = enforce_required
        self._owns_db = db_manager is None
        self.db = db_manager or DatabaseManager(database_url=resolved_settings.storage.database_url)

    def close(self) -> None:
        """Dispose owned database resources."""
        if self._owns_db:
            self.db.close()

    def __enter__(self) -> "RegressionChecker":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def _resolve_required_metrics(
        self,
        stage: str,
        required_metrics: list[str] | None,
        enforce_required: bool,
    ) -> list[str]:
        """Resolve deduplicated mandatory metrics from stage policy and explicit overrides."""
        resolved: list[str] = []
        if enforce_required:
            if stage not in STAGE_REQUIRED_METRICS:
                raise ConfigValidationError(f"Unknown evaluation stage {stage!r} for required metrics enforcement.")
            resolved.extend(STAGE_REQUIRED_METRICS[stage])

        explicit = (
            required_metrics
            if required_metrics is not None
            else (
                self.required_metrics if self.required_metrics is not None else self.thresholds.get("required_metrics")
            )
        )
        if explicit:
            resolved.extend(explicit)
        return list(dict.fromkeys(resolved))

    def check(
        self,
        config_name: str = "default",
        stage: str = "all",
        cache_state: str | None = "warm",
        required_metrics: list[str] | None = None,
        enforce_required: bool | None = None,
    ) -> dict[str, Any]:
        """
        Compare current run against the preceding historical run for the given config, stage, and cache state.
        Fails closed on missing or non-finite mandatory metrics, query failure rate, or metric regressions.

        :param config_name: Targeted configuration tag.
        :param stage: Evaluation pipeline stage.
        :param cache_state: Optional cache state filter ('cold' | 'warm') to prevent comparing cold vs warm runs.
        :param required_metrics: Optional explicit list of mandatory metrics required in current run.
        :param enforce_required: Optional override to enforce stage-mandatory metrics from STAGE_REQUIRED_METRICS.
        :return: Structured regression result dictionary.
        """
        effective_enforce = self.enforce_required if enforce_required is None else enforce_required
        effective_required = self._resolve_required_metrics(stage, required_metrics, effective_enforce)

        history = self.db.get_run_history(
            config_name=config_name,
            stage=stage,
            cache_state=cache_state,
            limit=2,
        )

        if not history:
            logger.warning(
                "No evaluation runs found in database for config='%s', stage='%s', cache='%s'.",
                config_name,
                stage,
                cache_state,
            )
            return {
                "passed": False,
                "status": "no_runs_found",
                "regressions": [
                    {
                        "metric": "run_history",
                        "type": "no_runs_found",
                        "current": 0,
                        "previous": None,
                        "delta": 0.0,
                        "threshold": 1.0,
                        "message": f"No evaluation runs found matching config='{config_name}', stage='{stage}', cache_state='{cache_state or 'any'}'. Cannot evaluate quality gate without runs.",
                    }
                ],
                "current": {},
                "previous": {},
            }

        current_run = history[0]
        current_metrics = _extract_run_metrics(current_run)
        regressions: list[dict[str, Any]] = []

        # Non-finite metric validation (fail closed on None / NaN / Inf)
        for m_name, m_val in current_metrics.items():
            if m_val is None or not math.isfinite(m_val):
                regressions.append(
                    {
                        "metric": m_name,
                        "type": "non_finite_metric",
                        "current": m_val,
                        "previous": None,
                        "delta": 0.0,
                        "threshold": 0.0,
                        "message": f"Metric '{m_name}' has non-finite value ({m_val}) in current evaluation run.",
                    }
                )

        # Execution health checks on current run (reject non-positive query counts and count inconsistencies)
        curr_total = getattr(current_run, "total_queries", 0) or 0
        curr_failed = getattr(current_run, "failed_queries", 0) or 0
        curr_success = getattr(current_run, "successful_queries", 0) or 0

        max_failure_rate = float(self.thresholds.get("max_failure_rate", 0.05))
        min_successful_queries = int(self.thresholds.get("min_successful_queries", 1))

        if curr_total <= 0:
            regressions.append(
                {
                    "metric": "total_queries",
                    "type": "execution_health_failed",
                    "current": curr_total,
                    "previous": None,
                    "delta": 0.0,
                    "threshold": min_successful_queries,
                    "message": f"Evaluation run contains zero or negative queries ({curr_total}). Empty evaluation runs cannot establish quality or pass health checks.",
                }
            )
        elif curr_total != (curr_success + curr_failed) or curr_success < 0 or curr_failed < 0:
            regressions.append(
                {
                    "metric": "query_count_consistency",
                    "type": "execution_health_failed",
                    "current": curr_total,
                    "previous": curr_success + curr_failed,
                    "delta": curr_total - (curr_success + curr_failed),
                    "threshold": 0.0,
                    "message": f"Total queries ({curr_total}) does not equal sum of successful ({curr_success}) and failed ({curr_failed}) queries.",
                }
            )
        else:
            failure_rate = curr_failed / curr_total
            if failure_rate > max_failure_rate:
                regressions.append(
                    {
                        "metric": "query_failure_rate",
                        "type": "execution_health_failed",
                        "current": round(failure_rate, 4),
                        "previous": 0.0,
                        "delta": round(failure_rate, 4),
                        "threshold": max_failure_rate,
                        "message": f"Query failure rate {failure_rate * 100:.1f}% ({curr_failed}/{curr_total}) exceeds maximum allowed threshold of {max_failure_rate * 100:.1f}%.",
                    }
                )
            if curr_success < min_successful_queries:
                regressions.append(
                    {
                        "metric": "successful_queries",
                        "type": "execution_health_failed",
                        "current": curr_success,
                        "previous": 0,
                        "delta": curr_success,
                        "threshold": min_successful_queries,
                        "message": f"Successful query count {curr_success} is below required minimum sample size {min_successful_queries}.",
                    }
                )

        # Explicit and stage-enforced required metrics validation
        if effective_required:
            for req in effective_required:
                req_val = current_metrics.get(req)
                if req not in current_metrics or req_val is None or not math.isfinite(req_val):
                    regressions.append(
                        {
                            "metric": req,
                            "type": "missing_required_metric",
                            "current": req_val,
                            "previous": None,
                            "delta": 0.0,
                            "threshold": 0.0,
                            "message": f"Mandatory metric '{req}' is missing or non-finite in current evaluation run.",
                        }
                    )

        # Minimum faithfulness coverage validation
        explicit_min_cov = self.thresholds.get("min_faithfulness_coverage")
        target_min_cov: float | None = None
        cov_source_label = ""
        if explicit_min_cov is not None:
            target_min_cov = float(explicit_min_cov)
            cov_source_label = f"Minimum faithfulness coverage requirement of {target_min_cov * 100:.1f}% is active"
        elif stage == "faithfulness":
            target_min_cov = 0.50
            cov_source_label = f"Stage 'faithfulness' requires minimum coverage of {target_min_cov * 100:.1f}%"

        if target_min_cov is not None:
            if "faithfulness_coverage" not in current_metrics:
                regressions.append(
                    {
                        "metric": "faithfulness_coverage",
                        "type": "missing_required_metric",
                        "current": None,
                        "previous": None,
                        "delta": 0.0,
                        "threshold": target_min_cov,
                        "message": (
                            f"{cov_source_label}, "
                            f"but 'faithfulness_coverage' metric is missing from the evaluation run."
                        ),
                    }
                )
            else:
                curr_cov = current_metrics["faithfulness_coverage"]
                if curr_cov is not None and math.isfinite(curr_cov) and curr_cov < target_min_cov:
                    regressions.append(
                        {
                            "metric": "faithfulness_coverage",
                            "type": "insufficient_coverage",
                            "current": curr_cov,
                            "previous": None,
                            "delta": 0.0,
                            "threshold": target_min_cov,
                            "message": (
                                f"{cov_source_label}, but evaluated coverage {curr_cov * 100:.1f}% is below threshold."
                            ),
                        }
                    )

        # Absolute SLA floor/ceiling checks (enforced even on baseline/single runs)
        for metric_key, threshold_key, op, desc in _ABSOLUTE_THRESHOLD_SPECS:
            limit_raw = self.thresholds.get(threshold_key)
            curr_val = current_metrics.get(metric_key)
            if limit_raw is None or curr_val is None or not math.isfinite(curr_val):
                continue
            limit_val = float(limit_raw)
            violated = (curr_val < limit_val) if op == "min" else (curr_val > limit_val)
            if violated:
                regressions.append(
                    {
                        "metric": metric_key,
                        "type": "threshold_violation",
                        "current": curr_val,
                        "previous": None,
                        "delta": round(curr_val - limit_val, 4),
                        "threshold": limit_val,
                        "message": f"Metric '{metric_key}' ({curr_val}) violates {desc} ({limit_val}).",
                    }
                )

        if len(history) < 2:
            if regressions:
                return {
                    "passed": False,
                    "status": _classify_gate_status(regressions),
                    "regressions": regressions,
                    "current": current_metrics,
                    "previous": {},
                    "current_run_id": current_run.id,
                }
            logger.info("Only 1 run found for config='%s', stage='%s'. Baseline established.", config_name, stage)
            return {
                "passed": True,
                "status": "no_prior_run",
                "regressions": [],
                "current": current_metrics,
                "previous": {},
                "current_run_id": current_run.id,
            }

        previous_run = history[1]
        previous_metrics = _extract_run_metrics(previous_run)

        # Validate comparison baseline for finiteness and sample integrity
        for pb_name, pb_val in previous_metrics.items():
            if pb_val is None or not math.isfinite(pb_val):
                regressions.append(
                    {
                        "metric": pb_name,
                        "type": "invalid_baseline",
                        "current": current_metrics.get(pb_name),
                        "previous": pb_val,
                        "delta": 0.0,
                        "threshold": 0.0,
                        "message": f"Baseline metric '{pb_name}' has non-finite value ({pb_val}). Historical comparison baseline is corrupted.",
                    }
                )

        # Validate baseline sample count and count consistency
        prev_total = getattr(previous_run, "total_queries", 0) or 0
        prev_failed = getattr(previous_run, "failed_queries", 0) or 0
        prev_success = getattr(previous_run, "successful_queries", 0) or 0

        if prev_total <= 0:
            regressions.append(
                {
                    "metric": "baseline_total_queries",
                    "type": "invalid_baseline",
                    "current": curr_total,
                    "previous": prev_total,
                    "delta": 0.0,
                    "threshold": min_successful_queries,
                    "message": f"Baseline run has empty or invalid query count ({prev_total}). Cannot compare against an empty baseline.",
                }
            )
        elif prev_total != (prev_success + prev_failed) or prev_success < 0 or prev_failed < 0:
            regressions.append(
                {
                    "metric": "baseline_query_count_consistency",
                    "type": "invalid_baseline",
                    "current": curr_total,
                    "previous": prev_total,
                    "delta": 0.0,
                    "threshold": 0.0,
                    "message": f"Baseline total queries ({prev_total}) does not equal sum of successful ({prev_success}) and failed ({prev_failed}) queries.",
                }
            )
        else:
            prev_failure_rate = prev_failed / prev_total
            if prev_failure_rate > max_failure_rate:
                regressions.append(
                    {
                        "metric": "baseline_query_failure_rate",
                        "type": "invalid_baseline",
                        "current": 0.0,
                        "previous": round(prev_failure_rate, 4),
                        "delta": 0.0,
                        "threshold": max_failure_rate,
                        "message": f"Baseline query failure rate {prev_failure_rate * 100:.1f}% ({prev_failed}/{prev_total}) exceeds maximum allowed threshold of {max_failure_rate * 100:.1f}%. Corrupted baseline.",
                    }
                )
            if prev_success < min_successful_queries:
                regressions.append(
                    {
                        "metric": "baseline_successful_queries",
                        "type": "invalid_baseline",
                        "current": curr_success,
                        "previous": prev_success,
                        "delta": 0.0,
                        "threshold": min_successful_queries,
                        "message": f"Baseline successful query count {prev_success} is below required minimum sample size {min_successful_queries}.",
                    }
                )

        if any(r["type"] == "invalid_baseline" for r in regressions):
            return {
                "passed": False,
                "status": "invalid_baseline",
                "regressions": regressions,
                "current": current_metrics,
                "previous": previous_metrics,
                "current_run_id": current_run.id,
                "previous_run_id": previous_run.id,
            }

        # Fail-closed check: monitored quality metrics present in previous baseline must exist in current run
        for core_m in GATE_CORE_METRICS:
            prev_core_val = previous_metrics.get(core_m)
            if prev_core_val is not None and core_m not in current_metrics:
                regressions.append(
                    {
                        "metric": core_m,
                        "type": "missing_required_metric",
                        "current": None,
                        "previous": prev_core_val,
                        "delta": -round(prev_core_val, 4),
                        "threshold": 0.0,
                        "message": f"Core quality metric '{core_m}' was present in baseline ({prev_core_val}) but missing from current run.",
                    }
                )

        # Quality metric drop checks (retrieval precision/recall/F1, faithfulness, query success rate)
        for metric_name, threshold_key, default_max_drop in _DROP_METRIC_SPECS:
            curr_val = current_metrics.get(metric_name)
            prev_val = previous_metrics.get(metric_name)
            if curr_val is None or prev_val is None:
                continue
            if not (math.isfinite(curr_val) and math.isfinite(prev_val)):
                continue
            drop = prev_val - curr_val
            max_drop = float(self.thresholds.get(threshold_key, default_max_drop))
            if drop > max_drop + _FLOAT_TOL:
                regressions.append(
                    {
                        "metric": metric_name,
                        "type": "drop",
                        "current": curr_val,
                        "previous": prev_val,
                        "delta": -round(drop, 4),
                        "threshold": max_drop,
                    }
                )

        # Latency p95 relative increase check
        curr_lat = current_metrics.get("latency_p95")
        prev_lat = previous_metrics.get("latency_p95")
        if curr_lat is not None and prev_lat is not None and math.isfinite(curr_lat) and math.isfinite(prev_lat):
            if prev_lat > 0.0:
                rel_increase = (curr_lat - prev_lat) / prev_lat
                max_increase = float(self.thresholds.get("latency_p95_increase", 0.20))
                if rel_increase > max_increase + _FLOAT_TOL:
                    regressions.append(
                        {
                            "metric": "latency_p95",
                            "type": "increase",
                            "current": curr_lat,
                            "previous": prev_lat,
                            "delta": round(rel_increase, 4),
                            "threshold": max_increase,
                        }
                    )
            elif curr_lat > 0.0:
                regressions.append(
                    {
                        "metric": "latency_p95",
                        "type": "invalid_baseline",
                        "current": curr_lat,
                        "previous": prev_lat,
                        "delta": curr_lat,
                        "threshold": 0.0,
                        "message": (
                            f"Baseline latency_p95 ({prev_lat} ms) is non-positive while current "
                            f"latency_p95 is {curr_lat} ms; cannot compute relative regression."
                        ),
                    }
                )

        # Faithfulness coverage drop gating
        curr_cov = current_metrics.get("faithfulness_coverage")
        prev_cov = previous_metrics.get("faithfulness_coverage")
        if curr_cov is not None and prev_cov is not None and math.isfinite(curr_cov) and math.isfinite(prev_cov):
            cov_drop = prev_cov - curr_cov
            max_cov_drop = float(self.thresholds.get("faithfulness_coverage_drop", 0.10))
            if cov_drop > max_cov_drop + _FLOAT_TOL:
                regressions.append(
                    {
                        "metric": "faithfulness_coverage",
                        "type": "coverage_drop",
                        "current": curr_cov,
                        "previous": prev_cov,
                        "delta": -round(cov_drop, 4),
                        "threshold": max_cov_drop,
                        "message": (
                            f"Faithfulness evaluation coverage dropped by {cov_drop * 100:.1f}% "
                            f"({prev_cov * 100:.1f}% -> {curr_cov * 100:.1f}%), "
                            f"exceeding limit of {max_cov_drop * 100:.1f}%."
                        ),
                    }
                )

        passed = len(regressions) == 0
        status = _classify_gate_status(regressions)

        return {
            "passed": passed,
            "status": status,
            "regressions": regressions,
            "current": current_metrics,
            "previous": previous_metrics,
            "current_run_id": current_run.id,
            "previous_run_id": previous_run.id,
        }

    def print_report(
        self,
        result: dict[str, Any],
        config_name: str = "default",
        stage: str = "all",
        cache_state: str | None = "warm",
    ) -> None:
        """Output human-readable terminal report."""
        print("\n" + "=" * 80)
        print(f" REGRESSION CHECK REPORT: Config='{config_name}' | Stage='{stage}' | Cache='{cache_state or 'any'}'")
        print("=" * 80)

        if result.get("status") == "no_prior_run":
            print(" Status: PASS (Baseline Run - No preceding historical run to compare)")
            print("-" * 80)
            print(" Current Metrics Recorded:")
            for k, v in result.get("current", {}).items():
                print(f"  * {k:<25}: {v}")
            print("=" * 80)
            return

        status_label = "PASS" if result["passed"] else f"FAIL ({result.get('status', 'REGRESSION DETECTED').upper()})"
        print(f" Status: {status_label}")
        print(f" Current Run ID:  {result.get('current_run_id')}")
        print(f" Previous Run ID: {result.get('previous_run_id')}")
        print("-" * 80)

        # Comparison Table
        print("+-------------------------+------------+------------+------------+----------------+")
        print("| Metric                  | Previous   | Current    | Delta      | Threshold      |")
        print("+-------------------------+------------+------------+------------+----------------+")

        curr = result.get("current", {})
        prev = result.get("previous", {})
        all_metrics = sorted(set(curr.keys()) | set(prev.keys()))

        reg_map: dict[str, list[dict[str, Any]]] = {}
        for r in result.get("regressions", []):
            reg_map.setdefault(r["metric"], []).append(r)

        for m in all_metrics:
            c_val = curr.get(m, "N/A")
            p_val = prev.get(m, "N/A")

            delta_str = "N/A"
            thresh_str = "None"
            if (
                isinstance(c_val, (int, float))
                and isinstance(p_val, (int, float))
                and math.isfinite(c_val)
                and math.isfinite(p_val)
            ):
                diff = c_val - p_val
                delta_str = f"{diff:+.4f}"
            elif isinstance(c_val, (int, float)) and isinstance(p_val, (int, float)):
                delta_str = "NON-FINITE"

            if m in reg_map:
                thresh_str = ", ".join(str(r["threshold"]) for r in reg_map[m])
                thresh_str = f"LIMIT {thresh_str}"
                delta_str = f"{delta_str} [FAIL]"

            print(f"| {m:<23} | {str(p_val):<10} | {str(c_val):<10} | {delta_str:<10} | {thresh_str:<14} |")

        print("+-------------------------+------------+------------+------------+----------------+")

        if result["regressions"]:
            print("\n DETECTED REGRESSIONS & QUALITY GATE BLOCKERS:")
            for r in result["regressions"]:
                if r.get("message"):
                    print(f"  * [{r['type']}] {r['message']}")
                else:
                    print(f"  * {r['metric']}: {r['type']} of {abs(r['delta']):.4f} exceeds threshold {r['threshold']}")
            print("-" * 80)


def main() -> None:
    """CLI entrypoint: execute RAGPatrol regression gate check against latest evaluation run."""
    load_env_file()
    parser = argparse.ArgumentParser(
        description="RAGPatrol — Automated Regression Checker & Quality Gate",
    )
    parser.add_argument("--config", default="default", help="Configuration label.")
    parser.add_argument(
        "--stage",
        default="all",
        choices=list(STAGE_REQUIRED_METRICS.keys()),
        help="Evaluation pipeline stage.",
    )
    parser.add_argument(
        "--cache-state",
        default="warm",
        choices=["warm", "cold", "any"],
        help="Filter runs by cache state to prevent comparing cold vs warm runs within the same execution.",
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Verify that the latest run evaluated matches this expected Run ID to prevent gating on stale history.",
    )
    parser.add_argument(
        "--require-run-id",
        action="store_true",
        help="Strictly require that --run-id is provided and verified.",
    )
    parser.add_argument(
        "--enforce-required",
        action="store_true",
        help="Strictly enforce that all stage-mandatory metrics must be present and finite.",
    )
    parser.add_argument(
        "--min-faithfulness-coverage",
        type=float,
        default=None,
        help=(
            "Minimum required ratio of queries evaluated for passage faithfulness (0.0 to 1.0). "
            "When specified, evaluation runs missing 'faithfulness_coverage' or falling below this threshold fail closed. "
            "Adapters lacking passage text (e.g. citation-only mode) do not evaluate passage text and are exempt by omitting this flag."
        ),
    )
    args = parser.parse_args()

    if args.require_run_id and not args.run_id:
        logger.error("Missing mandatory --run-id argument while --require-run-id is enabled.")
        print("\n[ERROR] Missing mandatory --run-id argument while --require-run-id is enabled.", file=sys.stderr)
        sys.exit(1)

    if args.min_faithfulness_coverage is not None and not math.isfinite(args.min_faithfulness_coverage):
        logger.error(
            "Invalid --min-faithfulness-coverage value %r: must be a finite number.",
            args.min_faithfulness_coverage,
        )
        print(
            f"\n[ERROR] Invalid --min-faithfulness-coverage value {args.min_faithfulness_coverage!r}: must be finite.",
            file=sys.stderr,
        )
        sys.exit(1)

    effective_cache_state = None if args.cache_state == "any" else args.cache_state
    threshold_overrides: dict[str, Any] = {}
    if args.min_faithfulness_coverage is not None:
        threshold_overrides["min_faithfulness_coverage"] = args.min_faithfulness_coverage

    settings = get_settings()
    try:
        with RegressionChecker(
            thresholds=threshold_overrides or None,
            enforce_required=args.enforce_required,
            settings=settings,
        ) as checker:
            result = checker.check(
                config_name=args.config,
                stage=args.stage,
                cache_state=effective_cache_state,
                enforce_required=args.enforce_required,
            )
            checker.print_report(
                result,
                config_name=args.config,
                stage=args.stage,
                cache_state=effective_cache_state,
            )
    except ConfigValidationError as exc:
        logger.error("Regression check configuration error: %s", exc)
        print(f"\n[ERROR] Regression check configuration error: {exc}", file=sys.stderr)
        sys.exit(1)

    if args.run_id and result.get("current_run_id") != args.run_id:
        logger.error(
            "Regression check evaluated run '%s', which does not match expected current run '%s'. Gating aborted!",
            result.get("current_run_id"),
            args.run_id,
        )
        print(
            f"\n[ERROR] Regression check evaluated run '{result.get('current_run_id')}', "
            f"which does not match expected current run '{args.run_id}'. Gating aborted!",
            file=sys.stderr,
        )
        sys.exit(1)

    if not result["passed"]:
        logger.error("Regression check failed! Quality gate blocked.")
        sys.exit(1)

    logger.info("Regression check passed successfully.")
    sys.exit(0)


if __name__ == "__main__":
    main()
