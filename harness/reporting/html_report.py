"""
HTML evaluation report generator.

Renders standalone, zero-dependency HTML reports with embedded CSS styling.
Follows a clean dashboard aesthetic with interactive CSS row-highlighting and print-to-PDF support.
"""

import html
import logging
import math
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Optional

from harness.config import MetricsConfig, get_settings
from harness.scorers.latency import LatencyProfile, LatencyProfiler

if TYPE_CHECKING:
    from harness.runner import StageRunResult

logger = logging.getLogger(__name__)

SHARED_CSS = """
:root {
    --bg-main: #f8fafc;
    --card-bg: #ffffff;
    --text-primary: #0f172a;
    --text-secondary: #64748b;
    --border-color: #e2e8f0;
    --accent-blue: #3b82f6;
    --success-bg: #ecfdf5;
    --success-text: #059669;
    --warning-bg: #fffbeb;
    --warning-text: #d97706;
    --danger-bg: #fef2f2;
    --danger-text: #dc2626;
}

body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    background-color: var(--bg-main);
    color: var(--text-primary);
    line-height: 1.5;
    margin: 0;
    padding: 32px 24px;
}

.container {
    max-width: 1100px;
    margin: 0 auto;
}

header {
    margin-bottom: 24px;
    padding-bottom: 16px;
    border-bottom: 1px solid var(--border-color);
}

h1 {
    font-size: 26px;
    font-weight: 700;
    margin: 0 0 8px 0;
    color: var(--text-primary);
}

.meta-bar {
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    align-items: center;
    font-size: 13px;
    color: var(--text-secondary);
}

.badge {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 9999px;
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 0.02em;
}

.badge-blue { background: #eff6ff; color: #1d4ed8; }
.badge-green { background: var(--success-bg); color: var(--success-text); }
.badge-yellow { background: var(--warning-bg); color: var(--warning-text); }
.badge-red { background: var(--danger-bg); color: var(--danger-text); }
.badge-gray { background: #f1f5f9; color: #475569; }

.kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
    gap: 16px;
    margin-bottom: 24px;
}

.kpi-card {
    background: var(--card-bg);
    border: 1px solid var(--border-color);
    border-radius: 8px;
    padding: 16px;
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.04);
}

.kpi-label {
    font-size: 12px;
    font-weight: 600;
    text-transform: uppercase;
    color: var(--text-secondary);
    letter-spacing: 0.05em;
}

.kpi-value {
    font-size: 24px;
    font-weight: 700;
    margin-top: 4px;
    color: var(--text-primary);
}

.card {
    background: var(--card-bg);
    border: 1px solid var(--border-color);
    border-radius: 8px;
    padding: 20px;
    margin-bottom: 24px;
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.04);
}

.card-title {
    font-size: 17px;
    font-weight: 600;
    margin: 0 0 16px 0;
    color: var(--text-primary);
}

table {
    width: 100%;
    border-collapse: collapse;
    font-size: 14px;
}

th {
    background: #f8fafc;
    color: var(--text-secondary);
    text-align: left;
    padding: 10px 14px;
    font-weight: 600;
    border-bottom: 1px solid var(--border-color);
}

td {
    padding: 10px 14px;
    border-bottom: 1px solid var(--border-color);
    color: var(--text-primary);
}

tr:hover td {
    background-color: #f1f5f9;
}

details {
    cursor: pointer;
}

details summary {
    font-weight: 600;
    color: var(--accent-blue);
    padding: 8px 0;
}

.winner-pill {
    font-weight: 700;
    color: #15803d;
    background: #f0fdf4;
    padding: 2px 8px;
    border-radius: 4px;
    display: inline-block;
}

@media print {
    body { background: #ffffff !important; padding: 0 !important; color: #000 !important; }
    .card { box-shadow: none !important; border: 1px solid #ccc !important; break-inside: avoid; }
    table { break-inside: auto; }
    tr { break-inside: avoid; }
}
"""


class HTMLReportGenerator:
    """
    Renders standalone HTML reports with modern responsive CSS.
    """

    @classmethod
    def generate_run_report(
        cls,
        run: "StageRunResult",
        git_commit_sha: str | None = None,
        cold_run: Optional["StageRunResult"] = None,
        thresholds: MetricsConfig | None = None,
    ) -> str:
        """
        Generate standalone HTML report for an individual evaluation run.
        """
        timestamp_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        commit_str = git_commit_sha[:8] if git_commit_sha else "N/A"
        metrics_cfg = thresholds if thresholds is not None else get_settings().metrics
        max_p95 = metrics_cfg.latency.max_p95_ms
        max_p99 = metrics_cfg.latency.max_p99_ms

        has_faith = bool(getattr(run, "has_faithfulness_metrics", False))
        has_judge = bool(getattr(run, "has_judge_metrics", has_faith))
        lat = run.latency_profile or LatencyProfile()

        if cold_run is not None:
            cold_lat = cold_run.latency_profile or LatencyProfile()
            speedup = LatencyProfiler.compare_profiles(cold_lat, lat)["p50_speedup"]
            latency_section = f"""
        <div class="card">
            <h2 class="card-title">Latency Percentile Profile (Cold vs. Warm Cache)</h2>
            <table>
                <thead>
                    <tr><th>Cache State</th><th>p50</th><th>p95</th><th>p99</th><th>Mean</th><th>Std Dev</th><th>Speedup</th></tr>
                </thead>
                <tbody>
                    <tr>
                        <td><strong>Cold</strong></td>
                        <td>{cold_lat.p50_ms:.1f} ms</td>
                        <td>{cold_lat.p95_ms:.1f} ms</td>
                        <td>{cold_lat.p99_ms:.1f} ms</td>
                        <td>{cold_lat.mean_ms:.1f} ms</td>
                        <td>{cold_lat.std_ms:.1f} ms</td>
                        <td>1.0x</td>
                    </tr>
                    <tr>
                        <td><strong>Warm</strong></td>
                        <td>{lat.p50_ms:.1f} ms</td>
                        <td>{lat.p95_ms:.1f} ms</td>
                        <td>{lat.p99_ms:.1f} ms</td>
                        <td>{lat.mean_ms:.1f} ms</td>
                        <td>{lat.std_ms:.1f} ms</td>
                        <td><span class="badge badge-green">{speedup:.1f}x</span></td>
                    </tr>
                </tbody>
            </table>
        </div>"""
        else:
            p95_badge = (
                f'<span class="badge badge-green">Pass (&le; {max_p95:.0f} ms)</span>'
                if lat.p95_ms <= max_p95
                else f'<span class="badge badge-red">High (&gt; {max_p95:.0f} ms)</span>'
            )
            p99_badge = (
                f'<span class="badge badge-green">Pass (&le; {max_p99:.0f} ms)</span>'
                if lat.p99_ms <= max_p99
                else f'<span class="badge badge-red">High (&gt; {max_p99:.0f} ms)</span>'
            )
            latency_section = f"""
        <div class="card">
            <h2 class="card-title">Latency Percentile Profile</h2>
            <table>
                <thead>
                    <tr><th>Metric</th><th>Value</th><th>Ceiling SLA</th><th>Status</th></tr>
                </thead>
                <tbody>
                    <tr><td><strong>p50 (Median)</strong></td><td>{lat.p50_ms:.1f} ms</td><td>-</td><td><span class="badge badge-gray">Observed</span></td></tr>
                    <tr><td><strong>p95</strong></td><td>{lat.p95_ms:.1f} ms</td><td>&le; {max_p95:.1f} ms</td><td>{p95_badge}</td></tr>
                    <tr><td><strong>p99</strong></td><td>{lat.p99_ms:.1f} ms</td><td>&le; {max_p99:.1f} ms</td><td>{p99_badge}</td></tr>
                    <tr><td><strong>Mean (Std Dev)</strong></td><td>{lat.mean_ms:.1f} ms ({lat.std_ms:.1f} ms)</td><td>-</td><td><span class="badge badge-gray">Observed</span></td></tr>
                </tbody>
            </table>
        </div>"""

        # Flagged hallucinations markup
        flagged = [s for s in run.question_summaries if s.is_hallucination]
        if not has_faith:
            hallucination_title = "Flagged Hallucinations & Low Faithfulness (Not evaluated)"
            hallucination_rows = "<p style='color: #64748b;'>Not evaluated for this evaluation pass (faithfulness scoring was not executed).</p>"
        elif flagged:
            hallucination_title = f"Flagged Hallucinations & Low Faithfulness ({len(flagged)})"
            hallucination_rows = ""
            for f in flagged:
                judge_str = f"{f.llm_judge_score}/5.0" if 1.0 <= f.llm_judge_score <= 5.0 else "N/A"
                hallucination_rows += f"""
                <div style="border-left: 3px solid #f59e0b; padding-left: 12px; margin-bottom: 16px;">
                    <div style="font-weight: 600; color: #92400e;">[{html.escape(f.id)}] {html.escape(f.question)}</div>
                    <div style="font-size: 13px; color: #475569; margin-top: 4px;">
                        Judge Score: <strong>{judge_str}</strong> | Embedding Similarity: <strong>{f.embedding_similarity:.2f}</strong>
                    </div>
                    <div style="font-size: 13px; font-style: italic; color: #64748b; margin-top: 4px;">
                        {html.escape(f.judge_reasoning or "No reasoning text")}
                    </div>
                </div>
                """
        else:
            hallucination_title = "Flagged Hallucinations & Low Faithfulness (0)"
            hallucination_rows = "<p style='color: #059669;'>No hallucinations flagged during this evaluation pass.</p>"

        # Trace rows
        trace_rows = ""
        for q in run.question_summaries:
            q_faith_eval = (
                getattr(q, "faithfulness_evaluated", False) if hasattr(q, "faithfulness_evaluated") else has_faith
            )
            if q_faith_eval:
                badge_class = "badge-red" if q.is_hallucination else "badge-green"
                badge_text = "YES" if q.is_hallucination else "NO"
                q_faith_str = f"{q.faithfulness_score * 100:.1f}%"
            else:
                badge_class = "badge-gray"
                badge_text = "N/A"
                q_faith_str = "N/A"

            trace_rows += f"""
            <tr>
                <td><code>{html.escape(q.id)}</code></td>
                <td><span class="badge badge-gray">{html.escape(q.category)}</span></td>
                <td>{q.precision * 100:.1f}%</td>
                <td>{q.recall * 100:.1f}%</td>
                <td>{q.f1 * 100:.1f}%</td>
                <td>{q_faith_str}</td>
                <td>{q.latency_ms:.1f} ms</td>
                <td><span class="badge {badge_class}">{badge_text}</span></td>
            </tr>
            """

        # Category rows
        cat_rows = ""
        for cat, vals in run.category_metrics.items():
            emb_val = vals.get("embedding_similarity", 0.0)
            judge_val = vals.get("llm_judge_score", 0.0)
            cat_faith_eval = has_faith and (vals.get("faithfulness_count", 1) > 0)
            cat_judge_eval = has_judge and ((vals["judge_count"] > 0) if "judge_count" in vals else cat_faith_eval)
            cat_faith_str = f"{vals['faithfulness'] * 100:.1f}%" if cat_faith_eval else "N/A"
            cat_emb_str = f"{emb_val:.2f}" if cat_faith_eval else "N/A"
            cat_judge_str = f"{judge_val:.1f}" if cat_judge_eval else "N/A"
            cat_halluc_str = f"{vals['hallucination_rate'] * 100:.1f}%" if cat_faith_eval else "N/A"
            cat_rows += f"""
            <tr>
                <td><strong>{html.escape(cat)}</strong></td>
                <td>{int(vals["count"])}</td>
                <td>{vals["precision"] * 100:.1f}%</td>
                <td>{vals["recall"] * 100:.1f}%</td>
                <td>{vals["f1"] * 100:.1f}%</td>
                <td>{cat_faith_str}</td>
                <td>{cat_emb_str}</td>
                <td>{cat_judge_str}</td>
                <td>{cat_halluc_str}</td>
            </tr>
            """

        return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>RAGPatrol Evaluation Report - {html.escape(run.config_name)}</title>
    <style>{SHARED_CSS}</style>
</head>
<body>
    <div class="container">
        <header>
            <h1>RAGPatrol Evaluation Report: {html.escape(run.config_name)}</h1>
            <div class="meta-bar">
                <span>Timestamp: <strong>{html.escape(timestamp_str)}</strong></span>
                <span class="badge badge-blue">Stage: {html.escape(run.stage)}</span>
                <span class="badge badge-gray">Cache: {html.escape(run.cache_state)}</span>
                <span>Commit: <code>{html.escape(commit_str)}</code></span>
                <span>Queries: <strong>{run.total_queries}</strong></span>
            </div>
        </header>

        <div style="background: #f0fdf4; border: 1px solid #bbf7d0; border-radius: 8px; padding: 12px 16px; margin-bottom: 20px; font-size: 13px; color: #166534;">
            <strong>Methodology Reliability Tiers:</strong> Metrics are segregated into <em>Tier 1 (Deterministic relative to curated ground truth)</em>, <em>Tier 2 (Continuous local embedding representation)</em>, and <em>Tier 3 (Model-dependent LLM-judge heuristics)</em>.
        </div>

        <div class="kpi-grid">
            <div class="kpi-card">
                <div class="kpi-label">Precision <span class="badge badge-green" style="font-size: 10px;">Tier 1</span></div>
                <div class="kpi-value">{run.mean_precision * 100:.1f}%</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Recall <span class="badge badge-green" style="font-size: 10px;">Tier 1</span></div>
                <div class="kpi-value">{run.mean_recall * 100:.1f}%</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">F1 Score <span class="badge badge-green" style="font-size: 10px;">Tier 1</span></div>
                <div class="kpi-value">{run.mean_f1 * 100:.1f}%</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Embedding Sim <span class="badge badge-blue" style="font-size: 10px;">Tier 2</span></div>
                <div class="kpi-value">{f"{run.mean_embedding_similarity:.2f}" if has_faith else "N/A"}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Judge Score <span class="badge badge-yellow" style="font-size: 10px;">Tier 3</span></div>
                <div class="kpi-value">{f"{run.mean_llm_judge_score:.1f}/5.0" if has_judge else "N/A"}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Faithfulness <span class="badge badge-yellow" style="font-size: 10px;">Tier 3</span></div>
                <div class="kpi-value">{f"{run.mean_faithfulness * 100:.1f}%" if has_faith else "N/A"}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Latency p50 <span class="badge badge-gray" style="font-size: 10px;">Perf</span></div>
                <div class="kpi-value">{lat.p50_ms:.1f} ms</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Latency p95 <span class="badge badge-gray" style="font-size: 10px;">Perf</span></div>
                <div class="kpi-value">{lat.p95_ms:.1f} ms</div>
            </div>
        </div>

        {latency_section}

        <div class="card">
            <h2 class="card-title">Category Breakdown</h2>
            <table>
                <thead>
                    <tr><th>Category</th><th>Count</th><th>Precision</th><th>Recall</th><th>F1</th><th>Faithfulness</th><th>Emb Sim</th><th>Judge (1-5)</th><th>Hallucination Rate</th></tr>
                </thead>
                <tbody>
                    {cat_rows}
                </tbody>
            </table>
        </div>

        <div class="card">
            <h2 class="card-title">{hallucination_title}</h2>
            {hallucination_rows}
        </div>

        <div class="card">
            <h2 class="card-title">Question-Level Trace</h2>
            <details>
                <summary>Expand full table of {len(run.question_summaries)} questions</summary>
                <table style="margin-top: 12px;">
                    <thead>
                        <tr><th>ID</th><th>Category</th><th>Precision</th><th>Recall</th><th>F1</th><th>Faithfulness</th><th>Latency</th><th>Flagged</th></tr>
                    </thead>
                    <tbody>
                        {trace_rows}
                    </tbody>
                </table>
            </details>
        </div>
    </div>
</body>
</html>
"""

    @classmethod
    def generate_comparison_report(
        cls,
        comparison: dict[str, Any],
        git_commit_sha: str | None = None,
    ) -> str:
        """
        Generate standalone HTML report for a side-by-side configuration experiment.
        """
        timestamp_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        commit_str = git_commit_sha[:8] if git_commit_sha else "N/A"

        if comparison.get("status") == "unreachable":
            return f"""<!DOCTYPE html>
<html lang="en">
<head><meta charset="UTF-8"><title>Comparison Aborted</title><style>{SHARED_CSS}</style></head>
<body>
    <div class="container">
        <h1>Configuration Comparison Aborted</h1>
        <p class="badge badge-red">One or more configurations were unreachable</p>
        <div class="card">
            <p>Config A ({html.escape(comparison["config_a"]["name"])}): {html.escape(str(comparison["config_a"].get("error")))}</p>
            <p>Config B ({html.escape(comparison["config_b"]["name"])}): {html.escape(str(comparison["config_b"].get("error")))}</p>
        </div>
    </div>
</body>
</html>"""

        cfg_a = comparison["config_a_name"]
        cfg_b = comparison["config_b_name"]
        winner = comparison["winner"]

        metric_rows = ""
        for row in comparison.get("metrics_comparison", []):
            unit = row["unit"]
            row_winner = row["winner"]
            is_numeric_a = (
                isinstance(row["val_a"], (int, float))
                and not isinstance(row["val_a"], bool)
                and math.isfinite(row["val_a"])
            )
            is_numeric_b = (
                isinstance(row["val_b"], (int, float))
                and not isinstance(row["val_b"], bool)
                and math.isfinite(row["val_b"])
            )

            if is_numeric_a and is_numeric_b:
                diff = row["val_a"] - row["val_b"]
                if unit == "%":
                    str_a = f"{row['val_a'] * 100:.1f}%"
                    str_b = f"{row['val_b'] * 100:.1f}%"
                    diff_str = f"{diff * 100:+.1f}%"
                else:
                    str_a = f"{row['val_a']:.1f} ms"
                    str_b = f"{row['val_b']:.1f} ms"
                    diff_str = f"{diff:+.1f} ms"
            else:
                str_a = (
                    f"{row['val_a'] * 100:.1f}%"
                    if is_numeric_a and unit == "%"
                    else f"{row['val_a']:.1f} ms"
                    if is_numeric_a
                    else html.escape(str(row["val_a"]))
                )
                str_b = (
                    f"{row['val_b'] * 100:.1f}%"
                    if is_numeric_b and unit == "%"
                    else f"{row['val_b']:.1f} ms"
                    if is_numeric_b
                    else html.escape(str(row["val_b"]))
                )
                diff_str = "N/A"

            pill_a = f"<span class='winner-pill'>{str_a}</span>" if row_winner == cfg_a else str_a
            pill_b = f"<span class='winner-pill'>{str_b}</span>" if row_winner == cfg_b else str_b
            if row_winner == "Tie":
                pill_winner = "<span class='badge badge-gray'>Tie</span>"
            elif row_winner == "N/A":
                pill_winner = "<span class='badge badge-gray'>N/A</span>"
            else:
                pill_winner = f"<span class='badge badge-green'>{html.escape(row_winner)}</span>"

            metric_rows += f"""
            <tr>
                <td><strong>{html.escape(row["metric"])}</strong></td>
                <td>{pill_a}</td>
                <td>{pill_b}</td>
                <td>{diff_str}</td>
                <td>{pill_winner}</td>
            </tr>
            """

        return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>RAGPatrol Comparison: {html.escape(cfg_a)} vs {html.escape(cfg_b)}</title>
    <style>{SHARED_CSS}</style>
</head>
<body>
    <div class="container">
        <header>
            <h1>RAGPatrol Configuration Experiment: {html.escape(cfg_a)} vs {html.escape(cfg_b)}</h1>
            <div class="meta-bar">
                <span>Timestamp: <strong>{html.escape(timestamp_str)}</strong></span>
                <span>Commit: <code>{html.escape(commit_str)}</code></span>
                <span class="badge badge-green">Winner: {html.escape(winner)}</span>
            </div>
        </header>

        <div class="card" style="background: #eff6ff; border-color: #bfdbfe;">
            <div style="font-weight: 600; color: #1e40af;">Experiment Outcome</div>
            <div style="font-size: 15px; color: #1e3a8a; margin-top: 4px;">{html.escape(comparison.get("summary", ""))}</div>
        </div>

        <div class="card">
            <h2 class="card-title">Side-by-Side Metric Comparison</h2>
            <table>
                <thead>
                    <tr><th>Metric</th><th>{html.escape(cfg_a)}</th><th>{html.escape(cfg_b)}</th><th>Delta</th><th>Winner</th></tr>
                </thead>
                <tbody>
                    {metric_rows}
                </tbody>
            </table>
        </div>
    </div>
</body>
</html>
"""
