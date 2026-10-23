"""
Pytest integration for testset validation.

Ensures that CI automatically executes validate_testset.main() and blocks
on any dataset corruption, missing fields, or empty ground truths.
"""

from pathlib import Path

import pytest
from testset.validate_testset import main as validate_main
from testset.validate_testset import validate_testset


@pytest.mark.unit
def test_validate_testset_execution() -> None:
    """Execute testset validation directly and assert a clean exit code 0."""
    result = validate_main()
    assert result == 0, "testset/validate_testset.py main() returned non-zero exit code"


@pytest.mark.unit
def test_validate_testset_detailed() -> None:
    """Verify detailed validation output and ensure zero structural errors."""
    is_valid, errors = validate_testset(Path("testset/questions.yaml"))
    assert is_valid is True, f"Validation errors found in testset/questions.yaml: {errors}"
    assert len(errors) == 0


@pytest.mark.unit
def test_validate_testset_rejects_empty_id_and_empty_category(tmp_path: Path) -> None:
    """Verify empty or whitespace-only id and category fields fail validation."""
    import yaml

    bad_testset = tmp_path / "bad_questions.yaml"
    bad_testset.write_text(
        yaml.safe_dump(
            [
                {
                    "id": "   ",
                    "question": "Valid question?",
                    "ground_truth_chunk_ids": ["doc_a_chunk_1"],
                    "category": "easy",
                },
                {
                    "id": "q_empty_cat",
                    "question": "Another valid question?",
                    "ground_truth_chunk_ids": ["doc_a_chunk_2"],
                    "category": "",
                },
            ]
        ),
        encoding="utf-8",
    )

    is_valid, errors = validate_testset(bad_testset)
    assert is_valid is False
    assert any("empty or whitespace-only 'id'" in err for err in errors)
    assert any("empty or whitespace-only 'category'" in err for err in errors)
