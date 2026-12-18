import json

import pytest

from core.experiment import (
    load_experiment_records,
    validate_experiment_records,
)


@pytest.fixture
def experiment_data():
    metadata = {
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "method": "LoRA",
        "dataset": "databricks/databricks-dolly-15k",
        "training_examples": 450,
        "evaluation_examples": 50,
        "epochs": 1,
        "learning_rate": 0.0002,
        "lora_rank": 8,
        "lora_alpha": 16,
        "lora_dropout": 0.05,
        "target_modules": ["k_proj", "o_proj", "q_proj", "v_proj"],
        "max_sequence_length": 2048,
        "batch_size": 1,
        "gradient_accumulation_steps": 4,
        "gpu": "Tesla T4",
        "training_duration_seconds": 204.47,
        "peak_gpu_memory_gb": 1.196,
        "training_metrics": {
            "train_runtime": 203.6374,
            "train_samples_per_second": 2.21,
            "train_steps_per_second": 0.555,
            "total_flos": 214724279565312.0,
            "train_loss": 1.987300130118311,
            "epoch": 1.0,
        },
    }

    evaluation = {
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "dataset": "databricks/databricks-dolly-15k",
        "evaluation_examples": 50,
        "base_model_loss": 2.3349504470825195,
        "finetuned_model_loss": 1.851954460144043,
        "loss_difference": -0.48299598693847656,
        "percentage_change": -20.68549195731206,
        "evaluation_method": ("Same held-out examples and completion-only labels"),
    }

    return metadata, evaluation


def test_actual_experiment_records_are_valid():
    from pathlib import Path

    report_directory = Path(__file__).resolve().parents[1] / "outputs" / "reports"

    records = load_experiment_records(report_directory)

    assert records.metadata["training_examples"] == 450
    assert records.evaluation["evaluation_examples"] == 50


def test_valid_experiment_records(experiment_data):
    metadata, evaluation = experiment_data

    validate_experiment_records(metadata, evaluation)


def test_missing_metadata_field_is_rejected(experiment_data):
    metadata, evaluation = experiment_data
    del metadata["model"]

    with pytest.raises(ValueError, match="model"):
        validate_experiment_records(metadata, evaluation)


def test_missing_evaluation_field_is_rejected(experiment_data):
    metadata, evaluation = experiment_data
    del evaluation["base_model_loss"]

    with pytest.raises(ValueError, match="base_model_loss"):
        validate_experiment_records(metadata, evaluation)


def test_model_mismatch_is_rejected(experiment_data):
    metadata, evaluation = experiment_data
    evaluation["model"] = "different-model"

    with pytest.raises(ValueError, match="Model identifiers"):
        validate_experiment_records(metadata, evaluation)


def test_dataset_mismatch_is_rejected(experiment_data):
    metadata, evaluation = experiment_data
    evaluation["dataset"] = "different-dataset"

    with pytest.raises(ValueError, match="Dataset identifiers"):
        validate_experiment_records(metadata, evaluation)


def test_evaluation_count_mismatch_is_rejected(experiment_data):
    metadata, evaluation = experiment_data
    evaluation["evaluation_examples"] = 40

    with pytest.raises(ValueError, match="counts do not match"):
        validate_experiment_records(metadata, evaluation)


def test_incorrect_loss_difference_is_rejected(experiment_data):
    metadata, evaluation = experiment_data
    evaluation["loss_difference"] = 0.5

    with pytest.raises(ValueError, match="loss_difference"):
        validate_experiment_records(metadata, evaluation)


def test_incorrect_percentage_change_is_rejected(experiment_data):
    metadata, evaluation = experiment_data
    evaluation["percentage_change"] = 20.0

    with pytest.raises(ValueError, match="percentage_change"):
        validate_experiment_records(metadata, evaluation)


def test_invalid_target_modules_are_rejected(experiment_data):
    metadata, evaluation = experiment_data
    metadata["target_modules"] = []

    with pytest.raises(ValueError, match="target_modules"):
        validate_experiment_records(metadata, evaluation)


def test_duplicate_target_modules_are_rejected(experiment_data):
    metadata, evaluation = experiment_data
    metadata["target_modules"] = ["q_proj", "q_proj"]

    with pytest.raises(ValueError, match="duplicates"):
        validate_experiment_records(metadata, evaluation)


def test_negative_training_duration_is_rejected(experiment_data):
    metadata, evaluation = experiment_data
    metadata["training_duration_seconds"] = -1

    with pytest.raises(ValueError, match="training_duration_seconds"):
        validate_experiment_records(metadata, evaluation)


def test_non_finite_loss_is_rejected(experiment_data):
    metadata, evaluation = experiment_data
    evaluation["base_model_loss"] = float("nan")

    with pytest.raises(ValueError, match="finite"):
        validate_experiment_records(metadata, evaluation)


def test_missing_report_file_is_rejected(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_experiment_records(tmp_path)


def test_invalid_json_is_rejected(tmp_path, experiment_data):
    metadata, evaluation = experiment_data

    (tmp_path / "experiment_metadata.json").write_text(
        json.dumps(metadata),
        encoding="utf-8",
    )

    (tmp_path / "evaluation_comparison.json").write_text(
        "{invalid json",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Invalid evaluation comparison JSON"):
        load_experiment_records(tmp_path)
