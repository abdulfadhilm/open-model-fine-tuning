import pandas as pd
import pytest

from core.dataset import (
    load_dataset,
    prepare_instruction_dataset,
    split_dataset,
    validate_dataset,
)


def sample_dataset():
    return pd.DataFrame(
        {
            "instruction": [
                "Explain Python",
                "Explain SQL",
                "Explain AI",
                "Explain data science",
                "Explain machine learning",
            ],
            "context": [
                "",
                "Database language",
                "",
                "Data analysis",
                "",
            ],
            "response": [
                "Python is a programming language.",
                "SQL is used for databases.",
                "AI means artificial intelligence.",
                "Data science studies data.",
                "Machine learning learns from data.",
            ],
        }
    )


def test_valid_dataset():
    result = validate_dataset(sample_dataset())

    assert result.is_valid
    assert result.total_rows == 5
    assert result.valid_rows == 5
    assert result.invalid_rows == 0


def test_missing_required_column():
    dataframe = pd.DataFrame({"instruction": ["Explain Python"]})

    result = validate_dataset(dataframe)

    assert not result.is_valid
    assert any("Missing required columns" in error for error in result.errors)


def test_empty_dataset():
    dataframe = pd.DataFrame(columns=["instruction", "response"])

    result = validate_dataset(dataframe)

    assert not result.is_valid
    assert result.total_rows == 0


def test_invalid_rows_are_counted():
    dataframe = sample_dataset()
    dataframe.loc[0, "response"] = ""

    result = validate_dataset(dataframe)

    assert not result.is_valid
    assert result.valid_rows == 4
    assert result.invalid_rows == 1


def test_missing_instruction_is_invalid():
    dataframe = sample_dataset()
    dataframe.loc[0, "instruction"] = None

    result = validate_dataset(dataframe)

    assert not result.is_valid
    assert result.invalid_rows == 1


def test_missing_response_is_invalid():
    dataframe = sample_dataset()
    dataframe.loc[0, "response"] = None

    result = validate_dataset(dataframe)

    assert not result.is_valid
    assert result.invalid_rows == 1


def test_whitespace_only_values_are_invalid():
    dataframe = sample_dataset()
    dataframe.loc[0, "instruction"] = "   "

    result = validate_dataset(dataframe)

    assert not result.is_valid
    assert result.invalid_rows == 1


def test_multiple_invalid_rows_are_counted():
    dataframe = sample_dataset()
    dataframe.loc[0, "instruction"] = None
    dataframe.loc[1, "response"] = ""

    result = validate_dataset(dataframe)

    assert not result.is_valid
    assert result.valid_rows == 3
    assert result.invalid_rows == 2


def test_prepare_dataset():
    result = prepare_instruction_dataset(sample_dataset())

    assert list(result.columns) == ["prompt", "response"]
    assert len(result) == 5
    assert result.loc[1, "prompt"].startswith("Explain SQL")
    assert "Database language" in result.loc[1, "prompt"]


def test_prepare_dataset_rejects_invalid_rows():
    dataframe = sample_dataset()
    dataframe.loc[0, "response"] = ""

    with pytest.raises(ValueError, match="missing or empty"):
        prepare_instruction_dataset(dataframe)


def test_prepare_dataset_rejects_missing_instruction():
    dataframe = sample_dataset()
    dataframe.loc[0, "instruction"] = None

    with pytest.raises(ValueError):
        prepare_instruction_dataset(dataframe)


def test_split_dataset_sizes():
    dataframe = prepare_instruction_dataset(sample_dataset())

    training, evaluation = split_dataset(
        dataframe,
        evaluation_ratio=0.2,
    )

    assert len(training) == 4
    assert len(evaluation) == 1
    assert len(training) + len(evaluation) == 5


def test_split_is_reproducible():
    dataframe = prepare_instruction_dataset(sample_dataset())

    first = split_dataset(dataframe, seed=42)
    second = split_dataset(dataframe, seed=42)

    pd.testing.assert_frame_equal(first[0], second[0])
    pd.testing.assert_frame_equal(first[1], second[1])


def test_invalid_evaluation_ratio():
    dataframe = prepare_instruction_dataset(sample_dataset())

    with pytest.raises(ValueError):
        split_dataset(dataframe, evaluation_ratio=1.0)


def test_split_requires_two_records():
    dataframe = pd.DataFrame(
        {
            "prompt": ["Hello"],
            "response": ["World"],
        }
    )

    with pytest.raises(ValueError):
        split_dataset(dataframe)


def test_split_rejects_missing_values():
    dataframe = pd.DataFrame(
        {
            "prompt": ["Hello", None],
            "response": ["World", "Response"],
        }
    )

    with pytest.raises(ValueError, match="missing or empty"):
        split_dataset(dataframe)


def test_split_rejects_empty_strings():
    dataframe = pd.DataFrame(
        {
            "prompt": ["Hello", "   "],
            "response": ["World", "Response"],
        }
    )

    with pytest.raises(ValueError, match="missing or empty"):
        split_dataset(dataframe)


def test_split_rejects_missing_columns():
    dataframe = pd.DataFrame(
        {
            "instruction": ["Hello", "Good morning"],
            "response": ["World", "Good morning"],
        }
    )

    with pytest.raises(ValueError, match="prompt and response"):
        split_dataset(dataframe)


def test_unsupported_file_format():
    with pytest.raises(ValueError):
        load_dataset("dataset.txt")
