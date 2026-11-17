"""
Generate documentation screenshot assets for RAGPatrol in docs/images/.
"""

import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

DOCS_IMAGES_DIR = Path("docs/images")

# Dark theme palette
BG_DARK = (15, 23, 42)  # slate-900
PANEL_DARK = (30, 41, 59)  # slate-800
PANEL_ALT = (24, 33, 47)
BORDER_COLOR = (51, 65, 85)  # slate-700
TEXT_WHITE = (248, 250, 252)  # slate-50
TEXT_MUTED = (148, 163, 184)  # slate-400
TEXT_GREEN = (52, 211, 153)  # emerald-400
TEXT_CYAN = (56, 189, 248)  # sky-400
TEXT_YELLOW = (251, 191, 36)  # amber-400
TEXT_PURPLE = (192, 132, 252)  # purple-400
RED_DOT = (239, 68, 68)
YELLOW_DOT = (245, 158, 11)
GREEN_DOT = (16, 185, 129)

# Light theme palette (matches HTMLReportGenerator)
BG_LIGHT = (248, 250, 252)  # #f8fafc
CARD_LIGHT = (255, 255, 255)  # #ffffff
BORDER_LIGHT = (226, 232, 240)  # #e2e8f0
TEXT_LIGHT_PRIMARY = (15, 23, 42)  # #0f172a
TEXT_LIGHT_SECONDARY = (100, 116, 139)  # #64748b
BADGE_GREEN_BG = (236, 253, 245)  # #ecfdf5
BADGE_GREEN_FG = (5, 150, 105)  # #059669
BADGE_BLUE_BG = (239, 246, 255)  # #eff6ff
BADGE_BLUE_FG = (29, 78, 216)  # #1d4ed8
BADGE_YELLOW_BG = (255, 251, 235)  # #fffbeb
BADGE_YELLOW_FG = (217, 119, 6)  # #d97706
BADGE_GRAY_BG = (241, 245, 249)  # #f1f5f9
BADGE_GRAY_FG = (71, 85, 105)  # #475569


def _find_first_font(candidates: tuple[str, ...], size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in candidates:
        if Path(candidate).exists():
            try:
                return ImageFont.truetype(candidate, size)
            except Exception:
                continue
    return ImageFont.load_default()


def get_fonts() -> dict[str, ImageFont.FreeTypeFont | ImageFont.ImageFont]:
    mono_candidates = (
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "C:/Windows/Fonts/consola.ttf",
    )
    sans_candidates = (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
    )
    sans_bold_candidates = (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "C:/Windows/Fonts/segoeuib.ttf",
    )
    return {
        "mono_xs": _find_first_font(mono_candidates, 12),
        "mono_sm": _find_first_font(mono_candidates, 14),
        "mono_md": _find_first_font(mono_candidates, 16),
        "mono_lg": _find_first_font(mono_candidates, 18),
        "sans_xs": _find_first_font(sans_candidates, 12),
        "sans_sm": _find_first_font(sans_candidates, 14),
        "sans_md": _find_first_font(sans_candidates, 16),
        "sans_lg": _find_first_font(sans_bold_candidates, 20),
        "sans_xl": _find_first_font(sans_bold_candidates, 22),
        "sans_bold_xs": _find_first_font(sans_bold_candidates, 11),
        "sans_bold_sm": _find_first_font(sans_bold_candidates, 13),
    }


def _draw_pill(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    text: str,
    bg_color: tuple[int, int, int],
    fg_color: tuple[int, int, int],
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    pad_x: int = 8,
    pad_y: int = 3,
) -> int:
    """Draw a rounded pill badge and return its right edge x-coordinate."""
    x, y = xy
    text_w = int(draw.textlength(text, font=font))
    pill_w = text_w + pad_x * 2
    pill_h = 20
    draw.rounded_rectangle([(x, y), (x + pill_w, y + pill_h)], radius=10, fill=bg_color)
    draw.text((x + pad_x, y + pad_y), text, font=font, fill=fg_color)
    return x + pill_w


def draw_window_frame(
    draw: ImageDraw.ImageDraw,
    width: int,
    height: int,
    title: str,
    fonts: dict[str, ImageFont.FreeTypeFont | ImageFont.ImageFont],
    body_fill: tuple[int, int, int] = BG_DARK,
    chrome_fill: tuple[int, int, int] = PANEL_DARK,
    border_color: tuple[int, int, int] = BORDER_COLOR,
    title_color: tuple[int, int, int] = TEXT_MUTED,
) -> None:
    draw.rounded_rectangle([(0, 0), (width - 1, height - 1)], radius=12, fill=body_fill, outline=border_color, width=2)
    draw.rounded_rectangle([(0, 0), (width - 1, 42)], radius=12, fill=chrome_fill)
    draw.rectangle([(0, 30), (width - 1, 42)], fill=chrome_fill)
    draw.line([(0, 42), (width - 1, 42)], fill=border_color, width=1)
    draw.ellipse([(16, 15), (28, 27)], fill=RED_DOT)
    draw.ellipse([(36, 15), (48, 27)], fill=YELLOW_DOT)
    draw.ellipse([(56, 15), (68, 27)], fill=GREEN_DOT)
    title_w = draw.textlength(title, font=fonts["mono_sm"])
    title_x = max(84, int((width - title_w) / 2))
    draw.text((title_x, 12), title, font=fonts["mono_sm"], fill=title_color)


# 1. Terminal Image
def generate_terminal_image(fonts: dict[str, ImageFont.FreeTypeFont | ImageFont.ImageFont]) -> None:
    width, height = 950, 520
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw_window_frame(draw, width, height, "bash - ragpatrol$ pytest -m 'not live_external_integration' -v", fonts)

    test_rows = [
        ("tests/test_adapter.py::test_rag_client_with_stub_adapter_mock_transport", 4),
        ("tests/test_comparison.py::test_comparison_winner_identification", 7),
        ("tests/test_config.py::test_validate_env_passes_when_keys_present", 12),
        ("tests/test_connectivity.py::test_citebase_citation_adapter_normalization", 15),
        ("tests/test_core_regressions.py::test_flush_cache_never_uses_redis_and_supports_http_endpoint", 21),
        ("tests/test_edge_cases.py::test_tenacity_retries_on_transient_network_error", 45),
        ("tests/test_gate_invariants.py::test_regression_checker_empty_db_fails_closed", 52),
        ("tests/test_imports.py::test_walk_packages_imports", 58),
        ("tests/test_latency.py::test_cold_warm_cache_comparison", 65),
        ("tests/test_regression.py::test_clear_regression_precision_drop", 72),
        ("tests/test_reporting.py::test_html_run_report_structure", 79),
        ("tests/test_retrieval.py::test_perfect_match", 85),
        ("tests/test_runner.py::test_execute_pass_with_mock_client", 91),
        ("tests/test_storage.py::test_save_run_with_dict_data", 96),
        ("tests/test_testset.py::test_validate_testset_detailed", 100),
    ]
    lines = [
        ("$ pytest -m 'not live_external_integration' -v", TEXT_WHITE),
        ("============================= test session starts ==============================", TEXT_MUTED),
        ("rootdir: ragpatrol, configfile: pyproject.toml", TEXT_MUTED),
        ("collected 156 items / 1 deselected / 155 selected", TEXT_CYAN),
        ("", TEXT_WHITE),
        *((f"{f'{path} PASSED':<102} [{pct:>3}%]", TEXT_GREEN) for path, pct in test_rows),
        ("", TEXT_WHITE),
        ("======================= 155 passed, 1 deselected ========================", TEXT_GREEN),
    ]

    y = 56
    for text, color in lines:
        draw.text((24, y), text, font=fonts["mono_xs"], fill=color)
        y += 20

    out_path = DOCS_IMAGES_DIR / "terminal.png"
    img.save(out_path, "PNG", optimize=True)
    print(f"Generated {out_path} ({os.path.getsize(out_path)} bytes)")


# 2. Comparison Table Image
def generate_comparison_image(fonts: dict[str, ImageFont.FreeTypeFont | ImageFont.ImageFont]) -> None:
    width, height = 950, 520
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw_window_frame(draw, width, height, "RAGPatrol - Side-by-Side Configuration Experiment", fonts)

    draw.text((28, 56), "Configuration Comparison: reranker_off vs reranker_on", font=fonts["sans_lg"], fill=TEXT_WHITE)
    draw.rounded_rectangle([(28, 92), (width - 28, 138)], radius=8, fill=PANEL_DARK, outline=(59, 130, 246), width=1)
    draw.text((44, 105), "Winner:", font=fonts["sans_md"], fill=TEXT_MUTED)
    draw.text((112, 103), "reranker_on", font=fonts["sans_lg"], fill=(96, 165, 250))
    draw.text(
        (246, 106),
        "| Config 'reranker_on' wins on 4/7 metrics. Config 'reranker_off' wins on 3/7 metrics.",
        font=fonts["sans_sm"],
        fill=TEXT_WHITE,
    )

    headers = [("Metric", 44), ("reranker_off", 300), ("reranker_on", 510), ("Winner", 730)]
    draw.rounded_rectangle([(28, 155), (width - 28, 195)], radius=6, fill=PANEL_DARK)
    for title, x in headers:
        draw.text((x, 165), title, font=fonts["sans_md"], fill=TEXT_MUTED)

    rows = [
        ("Precision", "  72.0%", "* 85.0%", "reranker_on", TEXT_GREEN),
        ("Recall", "  75.0%", "* 80.0%", "reranker_on", TEXT_GREEN),
        ("F1", "  73.5%", "* 82.4%", "reranker_on", TEXT_GREEN),
        ("Faithfulness", "  84.0%", "* 88.0%", "reranker_on", TEXT_GREEN),
        ("Latency p50", "* 28.0 ms", "  45.0 ms", "reranker_off", TEXT_YELLOW),
        ("Latency p95", "* 52.0 ms", "  85.0 ms", "reranker_off", TEXT_YELLOW),
        ("Latency p99", "* 68.0 ms", "  95.0 ms", "reranker_off", TEXT_YELLOW),
    ]

    y = 210
    for idx, (m, v_off, v_on, win, win_col) in enumerate(rows):
        if idx % 2 == 1:
            draw.rounded_rectangle([(28, y - 5), (width - 28, y + 28)], radius=4, fill=PANEL_ALT)
        draw.text((44, y), m, font=fonts["sans_sm"], fill=TEXT_WHITE)
        draw.text((300, y), v_off, font=fonts["mono_sm"], fill=TEXT_GREEN if win == "reranker_off" else TEXT_WHITE)
        draw.text((510, y), v_on, font=fonts["mono_sm"], fill=TEXT_GREEN if win == "reranker_on" else TEXT_WHITE)
        draw.text((730, y), win, font=fonts["sans_sm"], fill=win_col)
        y += 38

    out_path = DOCS_IMAGES_DIR / "comparison-table.png"
    img.save(out_path, "PNG", optimize=True)
    print(f"Generated {out_path} ({os.path.getsize(out_path)} bytes)")


# 3. HTML Report Preview Card (light theme matching HTMLReportGenerator)
def generate_report_html_image(fonts: dict[str, ImageFont.FreeTypeFont | ImageFont.ImageFont]) -> None:
    width, height = 950, 520
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw_window_frame(
        draw,
        width,
        height,
        "RAGPatrol Evaluation Report - reranker_on.html",
        fonts,
        body_fill=BG_LIGHT,
        chrome_fill=CARD_LIGHT,
        border_color=BORDER_LIGHT,
        title_color=TEXT_LIGHT_SECONDARY,
    )

    draw.text((28, 52), "RAGPatrol Evaluation Report: reranker_on", font=fonts["sans_xl"], fill=TEXT_LIGHT_PRIMARY)
    mx = 28
    draw.text((mx, 86), "Timestamp: 2026-11-24 14:20:15 UTC", font=fonts["sans_xs"], fill=TEXT_LIGHT_SECONDARY)
    mx += int(draw.textlength("Timestamp: 2026-11-24 14:20:15 UTC", font=fonts["sans_xs"])) + 14
    mx = _draw_pill(draw, (mx, 83), "Stage: all", BADGE_BLUE_BG, BADGE_BLUE_FG, fonts["sans_bold_xs"]) + 10
    mx = _draw_pill(draw, (mx, 83), "Cache: warm", BADGE_GRAY_BG, BADGE_GRAY_FG, fonts["sans_bold_xs"]) + 14
    draw.text((mx, 86), "Commit: b4f1c9d  |  Queries: 25", font=fonts["sans_xs"], fill=TEXT_LIGHT_SECONDARY)

    kpis = [
        ("PRECISION", "Tier 1", BADGE_GREEN_BG, BADGE_GREEN_FG, "85.0%"),
        ("RECALL", "Tier 1", BADGE_GREEN_BG, BADGE_GREEN_FG, "80.0%"),
        ("F1 SCORE", "Tier 1", BADGE_GREEN_BG, BADGE_GREEN_FG, "82.4%"),
        ("EMBEDDING SIM", "Tier 2", BADGE_BLUE_BG, BADGE_BLUE_FG, "0.86"),
        ("JUDGE SCORE", "Tier 3", BADGE_YELLOW_BG, BADGE_YELLOW_FG, "4.5/5.0"),
        ("FAITHFULNESS", "Tier 3", BADGE_YELLOW_BG, BADGE_YELLOW_FG, "88.0%"),
        ("LATENCY P50", "Perf", BADGE_GRAY_BG, BADGE_GRAY_FG, "18.2 ms"),
        ("LATENCY P95", "Perf", BADGE_GRAY_BG, BADGE_GRAY_FG, "34.5 ms"),
    ]

    card_w = 211
    card_h = 72
    gap_x = 16
    gap_y = 12
    for idx, (label, badge_txt, b_bg, b_fg, val) in enumerate(kpis):
        row = idx // 4
        col = idx % 4
        cx = 28 + col * (card_w + gap_x)
        cy = 114 + row * (card_h + gap_y)
        draw.rounded_rectangle(
            [(cx, cy), (cx + card_w, cy + card_h)],
            radius=8,
            fill=CARD_LIGHT,
            outline=BORDER_LIGHT,
            width=1,
        )
        draw.text((cx + 14, cy + 12), label, font=fonts["sans_bold_xs"], fill=TEXT_LIGHT_SECONDARY)
        label_w = int(draw.textlength(label, font=fonts["sans_bold_xs"]))
        _draw_pill(draw, (cx + 22 + label_w, cy + 8), badge_txt, b_bg, b_fg, fonts["sans_bold_xs"], pad_x=6, pad_y=2)
        draw.text((cx + 14, cy + 36), val, font=fonts["sans_xl"], fill=TEXT_LIGHT_PRIMARY)

    # Category Breakdown Card matching HTMLReportGenerator
    table_top = 286
    draw.rounded_rectangle(
        [(28, table_top), (width - 28, 496)],
        radius=8,
        fill=CARD_LIGHT,
        outline=BORDER_LIGHT,
        width=1,
    )
    draw.text((44, table_top + 14), "Category Breakdown", font=fonts["sans_md"], fill=TEXT_LIGHT_PRIMARY)

    cat_headers = [
        ("Category", 44),
        ("Count", 150),
        ("Precision", 225),
        ("Recall", 320),
        ("F1", 405),
        ("Faithfulness", 485),
        ("Emb Sim", 600),
        ("Judge (1-5)", 690),
        ("Hallucination Rate", 790),
    ]
    header_y = table_top + 48
    draw.rectangle([(40, header_y - 4), (width - 40, header_y + 24)], fill=BG_LIGHT)
    draw.line([(40, header_y + 24), (width - 40, header_y + 24)], fill=BORDER_LIGHT, width=1)
    for ch, cx in cat_headers:
        draw.text((cx, header_y), ch, font=fonts["sans_bold_sm"], fill=TEXT_LIGHT_SECONDARY)

    cat_rows = [
        ("easy", "11", "95.5%", "90.9%", "93.1%", "92.4%", "0.89", "4.7", "0.0%"),
        ("ambiguous", "9", "77.8%", "72.2%", "74.9%", "86.1%", "0.84", "4.4", "0.0%"),
        ("edge", "5", "80.0%", "70.0%", "74.6%", "85.5%", "0.83", "4.3", "0.0%"),
    ]
    ry = table_top + 84
    for idx, (cat, cnt, p, r, f1, faith, emb, jdg, hal) in enumerate(cat_rows):
        draw.text((44, ry), cat, font=fonts["sans_bold_sm"], fill=TEXT_LIGHT_PRIMARY)
        draw.text((150, ry), cnt, font=fonts["mono_sm"], fill=TEXT_LIGHT_PRIMARY)
        draw.text((225, ry), p, font=fonts["mono_sm"], fill=TEXT_LIGHT_PRIMARY)
        draw.text((320, ry), r, font=fonts["mono_sm"], fill=TEXT_LIGHT_PRIMARY)
        draw.text((405, ry), f1, font=fonts["mono_sm"], fill=TEXT_LIGHT_PRIMARY)
        draw.text((485, ry), faith, font=fonts["mono_sm"], fill=TEXT_LIGHT_PRIMARY)
        draw.text((600, ry), emb, font=fonts["mono_sm"], fill=TEXT_LIGHT_PRIMARY)
        draw.text((690, ry), jdg, font=fonts["mono_sm"], fill=TEXT_LIGHT_PRIMARY)
        draw.text((790, ry), hal, font=fonts["mono_sm"], fill=TEXT_LIGHT_PRIMARY)
        if idx < len(cat_rows) - 1:
            draw.line([(40, ry + 28), (width - 40, ry + 28)], fill=BORDER_LIGHT, width=1)
        ry += 40

    out_path = DOCS_IMAGES_DIR / "report-html.png"
    img.save(out_path, "PNG", optimize=True)
    print(f"Generated {out_path} ({os.path.getsize(out_path)} bytes)")


# 4. Stub App Run Image
def generate_stub_app_image(fonts: dict[str, ImageFont.FreeTypeFont | ImageFont.ImageFont]) -> None:
    width, height = 950, 560
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw_window_frame(
        draw, width, height, "bash - python -m harness.runner --adapter stub --base-url http://localhost:8001", fonts
    )

    lines = [
        (
            "$ python -m harness.runner --adapter stub --base-url http://localhost:8001 --stage all --dry-run",
            TEXT_WHITE,
        ),
        (
            "[INFO] ragpatrol: RAGPatrol EvaluationRunner initialized against target: http://localhost:8001 (adapter=stub)",
            TEXT_MUTED,
        ),
        ("[INFO] ragpatrol: Automatically selected stub testset: testset/stub_questions.yaml", TEXT_CYAN),
        ("[INFO] ragpatrol: Loaded 5 questions from testset/stub_questions.yaml", TEXT_MUTED),
        (
            "[INFO] ragpatrol: === RAGPatrol: Starting Evaluation Pass (stage=all, cache=cold, queries=5, dry_run=True) ===",
            TEXT_YELLOW,
        ),
        (
            "[INFO] ragpatrol: [1/5] Querying 'stub_q01': How do coroutines and event loops work in Python a",
            TEXT_MUTED,
        ),
        (
            "[INFO] ragpatrol: [2/5] Querying 'stub_q02': What are B-tree indexes and how do they speed up d",
            TEXT_MUTED,
        ),
        (
            "[INFO] ragpatrol: [3/5] Querying 'stub_q03': What are the core design principles of RESTful mic",
            TEXT_MUTED,
        ),
        (
            "[INFO] ragpatrol: [4/5] Querying 'stub_q04': How does distributed cache invalidation work in Re",
            TEXT_MUTED,
        ),
        (
            "[INFO] ragpatrol: [5/5] Querying 'stub_q05': How does Docker containerization differ from hyper",
            TEXT_MUTED,
        ),
        (
            "[INFO] ragpatrol: === RAGPatrol: Starting Evaluation Pass (stage=all, cache=warm, queries=5, dry_run=True) ===",
            TEXT_YELLOW,
        ),
        ("================================================================================", TEXT_MUTED),
        (" EVALUATION SUMMARY: Stage='all' | Cache='warm' | Config='default'", TEXT_WHITE),
        ("================================================================================", TEXT_MUTED),
        (" Total Queries: 5 | Successful: 5 | Failed: 0", TEXT_CYAN),
        (" Mean Precision:     100.0%", TEXT_GREEN),
        (" Mean Recall:        100.0%", TEXT_GREEN),
        (" Mean F1:            100.0%", TEXT_GREEN),
        (" Mean Faithfulness:  78.3% (5/5 evaluated)", TEXT_GREEN),
        (" Hallucination Rate: 0.0% (0/5)", TEXT_GREEN),
        (" Latency Profile:    p50=15.1ms | p95=15.1ms | p99=15.1ms | mean=15.0ms (std=0.4ms)", TEXT_CYAN),
        ("--------------------------------------------------------------------------------", TEXT_MUTED),
        (" CATEGORY BREAKDOWN:", TEXT_WHITE),
        (" Category     | Count | Precision | Recall | F1    | Faithfulness | Hallucination %", TEXT_MUTED),
        (" easy         | 5     |    100.0% | 100.0% | 100.0% |       78.3% |            0.0%", TEXT_GREEN),
        ("--------------------------------------------------------------------------------", TEXT_MUTED),
        ("Saved Markdown report to reports/default_run_20261124_142015_abc123.md", TEXT_MUTED),
        ("Saved HTML report to reports/default_run_20261124_142015_abc123.html", TEXT_MUTED),
    ]

    y = 54
    for text, color in lines:
        draw.text((24, y), text, font=fonts["mono_xs"], fill=color)
        y += 17

    out_path = DOCS_IMAGES_DIR / "stub-app-run.png"
    img.save(out_path, "PNG", optimize=True)
    print(f"Generated {out_path} ({os.path.getsize(out_path)} bytes)")


# 5. Swagger UI Image
def generate_swagger_image(fonts: dict[str, ImageFont.FreeTypeFont | ImageFont.ImageFont]) -> None:
    width, height = 950, 520
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw_window_frame(draw, width, height, "FastAPI Swagger UI - RAGPatrol Mock RAG Service (/docs)", fonts)

    # Swagger Header
    draw.text((28, 56), "RAGPatrol Fake RAG API Stub", font=fonts["sans_xl"], fill=TEXT_WHITE)
    draw.rounded_rectangle([(370, 60), (430, 85)], radius=4, fill=(59, 130, 246))
    draw.text((380, 64), "1.0.0", font=fonts["mono_sm"], fill=TEXT_WHITE)
    draw.text(
        (28, 92),
        "Independent mock RAG API with alternative schema for RAGPatrol generality verification.",
        font=fonts["sans_sm"],
        fill=TEXT_MUTED,
    )

    # Endpoints
    # GET /health
    draw.rounded_rectangle([(28, 130), (width - 28, 185)], radius=6, fill=PANEL_DARK, outline=(16, 185, 129), width=1)
    draw.rounded_rectangle([(36, 138), (100, 177)], radius=4, fill=(16, 185, 129))
    draw.text((50, 146), "GET", font=fonts["sans_md"], fill=TEXT_WHITE)
    draw.text((120, 146), "/health", font=fonts["mono_md"], fill=TEXT_WHITE)
    draw.text((240, 147), "Liveness probe returning HTTP 200 OK", font=fonts["sans_sm"], fill=TEXT_MUTED)

    # POST /query
    draw.rounded_rectangle([(28, 205), (width - 28, 260)], radius=6, fill=PANEL_DARK, outline=(59, 130, 246), width=1)
    draw.rounded_rectangle([(36, 213), (100, 252)], radius=4, fill=(59, 130, 246))
    draw.text((45, 221), "POST", font=fonts["sans_md"], fill=TEXT_WHITE)
    draw.text((120, 221), "/query", font=fonts["mono_md"], fill=TEXT_WHITE)
    draw.text(
        (240, 222), "Deterministic retrieval against in-memory knowledge store", font=fonts["sans_sm"], fill=TEXT_MUTED
    )

    # Schemas section
    draw.rounded_rectangle([(28, 285), (width - 28, 485)], radius=8, fill=PANEL_DARK, outline=BORDER_COLOR)
    draw.text((44, 298), "Schemas (Deliberate Disparate Format)", font=fonts["sans_md"], fill=TEXT_WHITE)

    schemas = [
        ("> StubQueryRequest", "{ question: string, collection_name?: string, filters?: object }"),
        ("> StubQueryResponse", "{ answer_text: string, sources: StubSourceItem[], response_time_ms: float }"),
        ("> StubSourceItem", "{ doc: string, page: int, content: string }"),
    ]
    sy = 335
    for s_name, s_fields in schemas:
        draw.text((44, sy), s_name, font=fonts["sans_sm"], fill=TEXT_CYAN)
        draw.text((240, sy), s_fields, font=fonts["mono_sm"], fill=TEXT_MUTED)
        sy += 42

    out_path = DOCS_IMAGES_DIR / "swagger-ui.png"
    img.save(out_path, "PNG", optimize=True)
    print(f"Generated {out_path} ({os.path.getsize(out_path)} bytes)")


def _draw_chart_series(
    draw: ImageDraw.ImageDraw,
    points: list[tuple[int, int]],
    color: tuple[int, int, int],
) -> None:
    """Draw a connected line series with vertex markers."""
    draw.line(points, fill=color, width=3)
    for px, py in points:
        draw.ellipse([(px - 3, py - 3), (px + 3, py + 3)], fill=color)


# 6. Frontend UI Image (Streamlit Dashboard matching harness/reporting/dashboard.py)
def generate_frontend_image(fonts: dict[str, ImageFont.FreeTypeFont | ImageFont.ImageFont]) -> None:
    width, height = 950, 550
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw_window_frame(draw, width, height, "RAGPatrol Dashboard - Streamlit", fonts)

    # Header
    draw.text((28, 52), "RAGPatrol — LLM Evaluation & Observability Dashboard", font=fonts["sans_lg"], fill=TEXT_WHITE)
    draw.text(
        (28, 82),
        "Automated quality gating, latency profiling, and regression tracking over time.",
        font=fonts["sans_sm"],
        fill=TEXT_MUTED,
    )

    # 5 KPI Cards matching dashboard.py (Latest F1, Latest Precision, Faithfulness, p50 Latency, p95 Latency)
    kpis = [
        ("Latest F1", "82.4%", TEXT_GREEN),
        ("Latest Precision", "85.0%", TEXT_GREEN),
        ("Faithfulness", "88.0%", TEXT_GREEN),
        ("p50 Latency", "18.2 ms", TEXT_CYAN),
        ("p95 Latency", "34.5 ms", TEXT_CYAN),
    ]
    card_w = 166
    gap = 16
    for i, (k_title, k_val, k_col) in enumerate(kpis):
        cx = 28 + i * (card_w + gap)
        draw.rounded_rectangle([(cx, 114), (cx + card_w, 186)], radius=8, fill=PANEL_DARK, outline=BORDER_COLOR)
        draw.text((cx + 14, 126), k_title, font=fonts["sans_xs"], fill=TEXT_MUTED)
        draw.text((cx + 14, 148), k_val, font=fonts["sans_xl"], fill=k_col)

    # Chart 1: Metric Trends Over Time (left)
    left_box = [(28, 204), (467, 372)]
    draw.rounded_rectangle(left_box, radius=8, fill=PANEL_DARK, outline=BORDER_COLOR)
    draw.text((44, 214), "Metric Trends Over Time", font=fonts["sans_md"], fill=TEXT_WHITE)
    _draw_chart_series(
        draw, [(58, 310), (125, 298), (192, 286), (259, 278), (326, 268), (393, 260), (445, 254)], TEXT_GREEN
    )
    _draw_chart_series(
        draw, [(58, 326), (125, 314), (192, 308), (259, 300), (326, 292), (393, 285), (445, 278)], TEXT_CYAN
    )
    _draw_chart_series(
        draw, [(58, 318), (125, 306), (192, 296), (259, 288), (326, 280), (393, 272), (445, 266)], TEXT_YELLOW
    )
    _draw_chart_series(
        draw, [(58, 294), (125, 284), (192, 276), (259, 268), (326, 260), (393, 252), (445, 246)], TEXT_PURPLE
    )
    draw.text(
        (44, 348),
        "precision  |  recall  |  f1  |  faithfulness",
        font=fonts["mono_xs"],
        fill=TEXT_MUTED,
    )

    # Chart 2: Latency Percentiles (p50 / p95 / p99) (right)
    right_box = [(483, 204), (width - 28, 372)]
    draw.rounded_rectangle(right_box, radius=8, fill=PANEL_DARK, outline=BORDER_COLOR)
    draw.text((499, 214), "Latency Percentiles (p50 / p95 / p99)", font=fonts["sans_md"], fill=TEXT_WHITE)
    _draw_chart_series(
        draw, [(513, 326), (580, 322), (647, 325), (714, 320), (781, 318), (848, 320), (900, 316)], TEXT_GREEN
    )
    _draw_chart_series(
        draw, [(513, 296), (580, 290), (647, 294), (714, 288), (781, 285), (848, 286), (900, 282)], TEXT_CYAN
    )
    _draw_chart_series(
        draw, [(513, 264), (580, 258), (647, 262), (714, 254), (781, 250), (848, 252), (900, 248)], TEXT_YELLOW
    )
    draw.text((499, 348), "latency_p50  |  latency_p95  |  latency_p99", font=fonts["mono_xs"], fill=TEXT_MUTED)

    # Historical Evaluation Runs table matching dashboard.py load_data() columns
    draw.rounded_rectangle([(28, 390), (width - 28, 524)], radius=8, fill=PANEL_DARK, outline=BORDER_COLOR)
    draw.text((44, 400), "Historical Evaluation Runs", font=fonts["sans_md"], fill=TEXT_WHITE)

    t_headers = [
        ("run_id", 44),
        ("timestamp", 252),
        ("config_name", 445),
        ("stage", 570),
        ("cache_state", 645),
        ("git_commit", 745),
        ("total_queries", 830),
    ]
    for th, tx in t_headers:
        draw.text((tx, 430), th, font=fonts["sans_xs"], fill=TEXT_MUTED)
    draw.line([(44, 450), (width - 44, 450)], fill=BORDER_COLOR, width=1)

    t_rows = [
        ("run_20261124_142015_abc123", "2026-11-24 14:20:15", "default", "all", "warm", "b4f1c9d", "25"),
        ("run_20261124_131502_def456", "2026-11-24 13:15:02", "reranker_on", "all", "warm", "8a3c12e", "25"),
    ]
    ty = 460
    for rid, ts, cfg, stg, cstate, sha, qcnt in t_rows:
        draw.text((44, ty), rid, font=fonts["mono_xs"], fill=TEXT_WHITE)
        draw.text((252, ty), ts, font=fonts["mono_xs"], fill=TEXT_MUTED)
        draw.text((445, ty), cfg, font=fonts["mono_xs"], fill=TEXT_WHITE)
        draw.text((570, ty), stg, font=fonts["mono_xs"], fill=TEXT_WHITE)
        draw.text((645, ty), cstate, font=fonts["mono_xs"], fill=TEXT_CYAN)
        draw.text((745, ty), sha, font=fonts["mono_xs"], fill=TEXT_MUTED)
        draw.text((830, ty), qcnt, font=fonts["mono_xs"], fill=TEXT_GREEN)
        ty += 24

    out_path = DOCS_IMAGES_DIR / "frontend-ui.png"
    img.save(out_path, "PNG", optimize=True)
    print(f"Generated {out_path} ({os.path.getsize(out_path)} bytes)")


# 7. Query Response JSON Image
def generate_query_response_image(fonts: dict[str, ImageFont.FreeTypeFont | ImageFont.ImageFont]) -> None:
    width, height = 950, 520
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw_window_frame(draw, width, height, "Canonical RAGResponse DTO - JSON Payload", fonts)

    draw.text((28, 56), "Target API Contract — Normalized Canonical Response", font=fonts["sans_lg"], fill=TEXT_WHITE)
    draw.text(
        (28, 88),
        "Normalized by RAGPatrol Client Adapter (Pydantic v2 RAGResponse)",
        font=fonts["sans_sm"],
        fill=TEXT_MUTED,
    )

    json_lines = [
        ("{", TEXT_WHITE),
        ('  "answer": "Failed embedding calls are retried 3 times with exponential backoff.",', TEXT_CYAN),
        ('  "retrieved_chunks": [', TEXT_WHITE),
        ("    {", TEXT_WHITE),
        ('      "chunk_id": "doc12_chunk3",', TEXT_GREEN),
        ('      "text": "Failed embedding calls are retried 3 times with exponential backoff.",', TEXT_MUTED),
        ('      "source_doc": "architecture_overview.pdf",', TEXT_MUTED),
        ('      "score": 0.94,', TEXT_YELLOW),
        ('      "metadata": { "page": 2 }', TEXT_PURPLE),
        ("    }", TEXT_WHITE),
        ("  ],", TEXT_WHITE),
        ('  "latency_ms": 142.5', TEXT_YELLOW),
        ("}", TEXT_WHITE),
    ]

    draw.rounded_rectangle([(28, 120), (width - 28, 485)], radius=8, fill=PANEL_DARK, outline=BORDER_COLOR)
    jy = 140
    for line, color in json_lines:
        draw.text((50, jy), line, font=fonts["mono_md"], fill=color)
        jy += 25

    out_path = DOCS_IMAGES_DIR / "query-response.png"
    img.save(out_path, "PNG", optimize=True)
    print(f"Generated {out_path} ({os.path.getsize(out_path)} bytes)")


def main() -> None:
    DOCS_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    fonts = get_fonts()
    generate_terminal_image(fonts)
    generate_comparison_image(fonts)
    generate_report_html_image(fonts)
    generate_stub_app_image(fonts)
    generate_swagger_image(fonts)
    generate_frontend_image(fonts)
    generate_query_response_image(fonts)
    print("All 7 docs images successfully generated.")


if __name__ == "__main__":
    main()
