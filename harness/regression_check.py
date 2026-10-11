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
from typing import Any, Optional

from harness.config import get_settings
from harness.storage.db import DatabaseManager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("regression_check")

DEFAULT_THRESHOLDS = {
    "retrieval_precision_drop": 0.05,
    "retrieval_recall_drop": 0.05,
    "retrieval_f1_drop": 0.05,
    "faithfulness_avg_drop": 0.10,
    "faithfulness_coverage_drop": 0.10,  # 10% maximum drop in evaluated coverage
    "min_faithfulness_coverage": None,   # Opt-in threshold: enabled via --min-faithfulness-coverage or explicit config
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


class RegressionChecker:
    """
    Evaluates deltas between the most recent run and its preceding historical run.
    """

    def __init__(
        self,
        db_manager: Optional[DatabaseManager] = None,
        thresholds: Optional[dict[str, Any]] = None,
        required_metrics: Optional[list[str]] = None,
    ) -> None:
        """
        Initialize the regression checker with database access and gating thresholds.
        """
        self.db = db_manager or DatabaseManager()
        self.thresholds = dict(DEFAULT_THRESHOLDS)
        if thresholds:
            self.thresholds.update(thresholds)
        self.required_metrics = required_metrics

    def check(
        self,
        config_name: str = "default",
        stage: str = "all",
        cache_state: Optional[str] = "warm",
        required_metrics: Optional[list[str]] = None,
    ) -> dict[str, Any]:
        """
        Compare current run against the preceding historical run for the given config, stage, and cache state.
        Fails closed on missing or non-finite mandatory metrics, query failure rate, or metric regressions.

        :param config_name: Targeted configuration tag.
        :param stage: Evaluation pipeline stage.
        :param cache_state: Optional cache state filter ('cold' | 'warm') to prevent comparing cold vs warm runs.
        :param required_metrics: Optional explicit list of mandatory metrics required in current run.
        :return: Structured regression result dictionary.
        """
        history = self.db.get_run_history(
            config_name=config_name,
            stage=stage,
            cache_state=cache_state,
            limit=2,
        )

        if not history:
            logger.warning("No evaluation runs found in database for config='%s', stage='%s', cache='%s'.", config_name, stage, cache_state)
            return {
                "passed": False,
                "status": "no_runs_found",
                "regressions": [{
                    "metric": "run_history",
                    "type": "no_runs_found",
                    "current": 0,
                    "previous": None,
                    "delta": 0.0,
                    "threshold": 1.0,
                    "message": f"No evaluation runs found matching config='{config_name}', stage='{stage}', cache_state='{cache_state or 'any'}'. Cannot evaluate quality gate without runs.",
                }],
                "current": {},
                "previous": {},
            }

        current_run = history[0]
        current_metrics = {m.metric_name: round(m.value, 4) for m in current_run.metrics if m.category is None}
        regressions: list[dict[str, Any]] = []

        # 1. Non-finite metric validation (fail closed on NaN / Inf)
        for m_name, m_val in current_metrics.items():
            if m_val is None or not math.isfinite(m_val):
                regressions.append({
                    "metric": m_name,
                    "type": "non_finite_metric",
                    "current": m_val,
                    "previous": None,
                    "delta": 0.0,
                    "threshold": 0.0,
                    "message": f"Metric '{m_name}' has non-finite value ({m_val}) in current evaluation run.",
                })

        # Execution Health Checks on current run (reject total_queries <= 0 and count inconsistencies)
        curr_total = getattr(current_run, "total_queries", 0) or 0
        curr_failed = getattr(current_run, "failed_queries", 0) or 0
        curr_success = getattr(current_run, "successful_queries", 0) or 0

        max_failure_rate = float(self.thresholds.get("max_failure_rate", 0.05))
        min_successful_queries = int(self.thresholds.get("min_successful_queries", 1))

        if curr_total <= 0:
            regressions.append({
                "metric": "total_queries",
                "type": "execution_health_failed",
                "current": curr_total,
                "previous": None,
                "delta": 0.0,
                "threshold": min_successful_queries,
                "message": f"Evaluation run contains zero or negative queries ({curr_total}). Empty evaluation runs cannot establish quality or pass health checks.",
            })
        elif curr_total != (curr_success + curr_failed) or curr_success < 0 or curr_failed < 0:
            regressions.append({
                "metric": "query_count_consistency",
                "type": "execution_health_failed",
                "current": curr_total,
                "previous": curr_success + curr_failed,
                "delta": curr_total - (curr_success + curr_failed),
                "threshold": 0.0,
                "message": f"Total queries ({curr_total}) does not equal sum of successful ({curr_success}) and failed ({curr_failed}) queries.",
            })
        else:
            failure_rate = curr_failed / curr_total
            if failure_rate > max_failure_rate:
                regressions.append({
                    "metric": "query_failure_rate",
                    "type": "execution_health_failed",
                    "current": round(failure_rate, 4),
                    "previous": 0.0,
                    "delta": round(failure_rate, 4),
                    "threshold": max_failure_rate,
                    "message": f"Query failure rate {failure_rate*100:.1f}% ({curr_failed}/{curr_total}) exceeds maximum allowed threshold of {max_failure_rate*100:.1f}%.",
                })
            if curr_success < min_successful_queries:
                regressions.append({
                    "metric": "successful_queries",
                    "type": "execution_health_failed",
                    "current": curr_success,
                    "previous": 0,
                    "delta": curr_success,
                    "threshold": min_successful_queries,
                    "message": f"Successful query count {curr_success} is below required minimum sample size {min_successful_queries}.",
                })

        # 3. Explicit Required Metrics Validation
        effective_required = required_metrics or self.required_metrics or self.thresholds.get("required_metrics")
        if effective_required:
            for req in effective_required:
                if req not in current_metrics or not math.isfinite(current_metrics[req]):
                    regressions.append({
                        "metric": req,
                        "type": "missing_required_metric",
                        "current": current_metrics.get(req),
                        "previous": None,
                        "delta": 0.0,
                        "threshold": 0.0,
                        "message": f"Mandatory metric '{req}' is missing or non-finite in current evaluation run.",
                    })

        # Minimum Faithfulness Coverage Validation
        explicit_min_cov = self.thresholds.get("min_faithfulness_coverage")
        if explicit_min_cov is not None:
            # Caller explicitly enabled minimum coverage gating via CLI or thresholds
            min_cov_val = float(explicit_min_cov)
            if "faithfulness_coverage" not in current_metrics:
                regressions.append({
                    "metric": "faithfulness_coverage",
                    "type": "missing_required_metric",
                    "current": None,
                    "previous": None,
                    "delta": 0.0,
                    "threshold": min_cov_val,
                    "message": (
                        f"Minimum faithfulness coverage requirement of {min_cov_val*100:.1f}% is active, "
                        f"but 'faithfulness_coverage' metric is missing from the evaluation run."
                    ),
                })
            elif current_metrics["faithfulness_coverage"] < min_cov_val:
                regressions.append({
                    "metric": "faithfulness_coverage",
                    "type": "insufficient_coverage",
                    "current": current_metrics["faithfulness_coverage"],
                    "previous": None,
                    "delta": 0.0,
                    "threshold": min_cov_val,
                    "message": (
                        f"Faithfulness evaluation coverage {current_metrics['faithfulness_coverage']*100:.1f}% "
                        f"is below required minimum threshold of {min_cov_val*100:.1f}%."
                    ),
                })
        elif "faithfulness_coverage" in current_metrics:
            # Run contains faithfulness coverage metric: enforce standard 50% minimum threshold
            default_min_cov = 0.50
            if current_metrics["faithfulness_coverage"] < default_min_cov:
                regressions.append({
                    "metric": "faithfulness_coverage",
                    "type": "insufficient_coverage",
                    "current": current_metrics["faithfulness_coverage"],
                    "previous": None,
                    "delta": 0.0,
                    "threshold": default_min_cov,
                    "message": (
                        f"Faithfulness evaluation coverage {current_metrics['faithfulness_coverage']*100:.1f}% "
                        f"is below required minimum threshold of {default_min_cov*100:.1f}%."
                    ),
                })
        elif stage == "faithfulness":
            # Stage specifically targets faithfulness; missing coverage metric fails closed
            default_min_cov = 0.50
            regressions.append({
                "metric": "faithfulness_coverage",
                "type": "missing_required_metric",
                "current": None,
                "previous": None,
                "delta": 0.0,
                "threshold": default_min_cov,
                "message": (
                    f"Stage 'faithfulness' requires minimum coverage of {default_min_cov*100:.1f}%, "
                    f"but 'faithfulness_coverage' metric is missing from the evaluation run."
                ),
            })

        if len(history) < 2:
            if regressions:
                status = (
                    "execution_health_failed"
                    if any(r["type"] in ("execution_health_failed", "insufficient_coverage") for r in regressions)
                    else "missing_required_metric"
                )
                return {
                    "passed": False,
                    "status": status,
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
        previous_metrics = {m.metric_name: round(m.value, 4) for m in previous_run.metrics if m.category is None}

        # Validate comparison baseline for finiteness and sample integrity
        for pb_name, pb_val in previous_metrics.items():
            if pb_val is None or not math.isfinite(pb_val):
                regressions.append({
                    "metric": pb_name,
                    "type": "invalid_baseline",
                    "current": current_metrics.get(pb_name),
                    "previous": pb_val,
                    "delta": 0.0,
                    "threshold": 0.0,
                    "message": f"Baseline metric '{pb_name}' has non-finite value ({pb_val}). Historical comparison baseline is corrupted.",
                })

        # Validate baseline sample count and count consistency
        prev_total = getattr(previous_run, "total_queries", 0) or 0
        prev_failed = getattr(previous_run, "failed_queries", 0) or 0
        prev_success = getattr(previous_run, "successful_queries", 0) or 0

        if prev_total <= 0:
            regressions.append({
                "metric": "baseline_total_queries",
                "type": "invalid_baseline",
                "current": curr_total,
                "previous": prev_total,
                "delta": 0.0,
                "threshold": min_successful_queries,
                "message": f"Baseline run has empty or invalid query count ({prev_total}). Cannot compare against an empty baseline.",
            })
        elif prev_total != (prev_success + prev_failed) or prev_success < 0 or prev_failed < 0:
            regressions.append({
                "metric": "baseline_query_count_consistency",
                "type": "invalid_baseline",
                "current": curr_total,
                "previous": prev_total,
                "delta": 0.0,
                "threshold": 0.0,
                "message": f"Baseline total queries ({prev_total}) does not equal sum of successful ({prev_success}) and failed ({prev_failed}) queries.",
            })
        else:
            prev_failure_rate = prev_failed / prev_total
            if prev_failure_rate > max_failure_rate:
                regressions.append({
                    "metric": "baseline_query_failure_rate",
                    "type": "invalid_baseline",
                    "current": 0.0,
                    "previous": round(prev_failure_rate, 4),
                    "delta": 0.0,
                    "threshold": max_failure_rate,
                    "message": f"Baseline query failure rate {prev_failure_rate*100:.1f}% ({prev_failed}/{prev_total}) exceeds maximum allowed threshold of {max_failure_rate*100:.1f}%. Corrupted baseline.",
                })
            if prev_success < min_successful_queries:
                regressions.append({
                    "metric": "baseline_successful_queries",
                    "type": "invalid_baseline",
                    "current": curr_success,
                    "previous": prev_success,
                    "delta": 0.0,
                    "threshold": min_successful_queries,
                    "message": f"Baseline successful query count {prev_success} is below required minimum sample size {min_successful_queries}.",
                })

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

        # 4. Fail-closed check: Monitored quality metrics present in previous baseline MUST exist in current run
        for core_m in GATE_CORE_METRICS:
            if core_m in previous_metrics and core_m not in current_metrics:
                regressions.append({
                    "metric": core_m,
                    "type": "missing_required_metric",
                    "current": None,
                    "previous": previous_metrics[core_m],
                    "delta": -round(previous_metrics[core_m], 4),
                    "threshold": 0.0,
                    "message": f"Core quality metric '{core_m}' was present in baseline ({previous_metrics[core_m]}) but missing from current run.",
                })

        # 5. Retrieval Precision Drop
        if "retrieval_precision" in current_metrics and "retrieval_precision" in previous_metrics:
            drop = previous_metrics["retrieval_precision"] - current_metrics["retrieval_precision"]
            max_drop = self.thresholds.get("retrieval_precision_drop", 0.05)
            if drop > max_drop:
                regressions.append({
                    "metric": "retrieval_precision",
                    "type": "drop",
                    "current": current_metrics["retrieval_precision"],
                    "previous": previous_metrics["retrieval_precision"],
                    "delta": -round(drop, 4),
                    "threshold": max_drop,
                })

        # 6. Retrieval Recall Drop
        if "retrieval_recall" in current_metrics and "retrieval_recall" in previous_metrics:
            drop = previous_metrics["retrieval_recall"] - current_metrics["retrieval_recall"]
            max_drop = self.thresholds.get("retrieval_recall_drop", 0.05)
            if drop > max_drop:
                regressions.append({
                    "metric": "retrieval_recall",
                    "type": "drop",
                    "current": current_metrics["retrieval_recall"],
                    "previous": previous_metrics["retrieval_recall"],
                    "delta": -round(drop, 4),
                    "threshold": max_drop,
                })

        # 7. Retrieval F1 Drop
        if "retrieval_f1" in current_metrics and "retrieval_f1" in previous_metrics:
            drop = previous_metrics["retrieval_f1"] - current_metrics["retrieval_f1"]
            max_drop = self.thresholds.get("retrieval_f1_drop", 0.05)
            if drop > max_drop:
                regressions.append({
                    "metric": "retrieval_f1",
                    "type": "drop",
                    "current": current_metrics["retrieval_f1"],
                    "previous": previous_metrics["retrieval_f1"],
                    "delta": -round(drop, 4),
                    "threshold": max_drop,
                })

        # 8. Faithfulness Average Drop
        if "faithfulness_avg" in current_metrics and "faithfulness_avg" in previous_metrics:
            drop = previous_metrics["faithfulness_avg"] - current_metrics["faithfulness_avg"]
            max_drop = self.thresholds.get("faithfulness_avg_drop", 0.10)
            if drop > max_drop:
                regressions.append({
                    "metric": "faithfulness_avg",
                    "type": "drop",
                    "current": current_metrics["faithfulness_avg"],
                    "previous": previous_metrics["faithfulness_avg"],
                    "delta": -round(drop, 4),
                    "threshold": max_drop,
                })

        # 9. Latency p95 Relative Increase
        if "latency_p95" in current_metrics and "latency_p95" in previous_metrics:
            curr_lat = current_metrics["latency_p95"]
            prev_lat = previous_metrics["latency_p95"]
            if prev_lat > 0.0:
                rel_increase = (curr_lat - prev_lat) / prev_lat
                max_increase = self.thresholds.get("latency_p95_increase", 0.20)
                if rel_increase > max_increase:
                    regressions.append({
                        "metric": "latency_p95",
                        "type": "increase",
                        "current": curr_lat,
                        "previous": prev_lat,
                        "delta": round(rel_increase, 4),
                        "threshold": max_increase,
                    })

        # 10. Query Success Rate Drop
        if "query_success_rate" in current_metrics and "query_success_rate" in previous_metrics:
            drop = previous_metrics["query_success_rate"] - current_metrics["query_success_rate"]
            max_drop = self.thresholds.get("query_success_rate_drop", 0.05)
            if drop > max_drop:
                regressions.append({
                    "metric": "query_success_rate",
                    "type": "drop",
                    "current": current_metrics["query_success_rate"],
                    "previous": previous_metrics["query_success_rate"],
                    "delta": -round(drop, 4),
                    "threshold": max_drop,
                })

        # Faithfulness Coverage Gating
        if "faithfulness_coverage" in current_metrics and "faithfulness_coverage" in previous_metrics:
            cov_drop = previous_metrics["faithfulness_coverage"] - current_metrics["faithfulness_coverage"]
            max_cov_drop = self.thresholds.get("faithfulness_coverage_drop", 0.10)
            if cov_drop > max_cov_drop:
                regressions.append({
                    "metric": "faithfulness_coverage",
                    "type": "coverage_drop",
                    "current": current_metrics["faithfulness_coverage"],
                    "previous": previous_metrics["faithfulness_coverage"],
                    "delta": -round(cov_drop, 4),
                    "threshold": max_cov_drop,
                    "message": f"Faithfulness evaluation coverage dropped by {cov_drop*100:.1f}% ({previous_metrics['faithfulness_coverage']*100:.1f}% -> {current_metrics['faithfulness_coverage']*100:.1f}%), exceeding limit of {max_cov_drop*100:.1f}%.",
                })

        passed = len(regressions) == 0
        if passed:
            status = "passed"
        elif any(r["type"] == "invalid_baseline" for r in regressions):
            status = "invalid_baseline"
        elif any(r["type"] in ("execution_health_failed", "insufficient_coverage") for r in regressions):
            status = "execution_health_failed"
        elif any(r["type"] == "missing_required_metric" for r in regressions):
            status = "missing_required_metric"
        else:
            status = "regression_detected"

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
        cache_state: Optional[str] = "warm",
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

        reg_map = {r["metric"]: r for r in result.get("regressions", [])}

        for m in all_metrics:
            c_val = curr.get(m, "N/A")
            p_val = prev.get(m, "N/A")

            delta_str = "N/A"
            thresh_str = "None"
            if isinstance(c_val, (int, float)) and isinstance(p_val, (int, float)) and math.isfinite(c_val) and math.isfinite(p_val):
                diff = c_val - p_val
                delta_str = f"{diff:+.4f}"
            elif isinstance(c_val, (int, float)) and isinstance(p_val, (int, float)):
                delta_str = "NON-FINITE"

            if m in reg_map:
                thresh_str = f"LIMIT {reg_map[m]['threshold']}"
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
    parser = argparse.ArgumentParser(
        description="RAGPatrol — Automated Regression Checker & Quality Gate",
    )
    parser.add_argument("--config", default="default", help="Configuration label.")
    parser.add_argument("--stage", default="all", help="Evaluation pipeline stage.")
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

    effective_cache_state = None if args.cache_state == "any" else args.cache_state
    req_metrics = STAGE_REQUIRED_METRICS.get(args.stage) if args.enforce_required else None
    threshold_overrides = {}
    if args.min_faithfulness_coverage is not None:
        threshold_overrides["min_faithfulness_coverage"] = args.min_faithfulness_coverage

    checker = RegressionChecker(thresholds=threshold_overrides or None)
    result = checker.check(
        config_name=args.config,
        stage=args.stage,
        cache_state=effective_cache_state,
        required_metrics=req_metrics,
    )
    checker.print_report(
        result,
        config_name=args.config,
        stage=args.stage,
        cache_state=effective_cache_state,
    )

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
