import csv
import json

import pytest

from core.experiment import ExperimentRecords, load_experiment_records
from core.reporting import (
    build_experiment_summary,
    export_experiment_reports,
)


@pytest.fixture
def actual_records():
    from pathlib import Path

    report_directory = Path(__file__).resolve().parents[1] / "outputs" / "reports"

    return load_experiment_records(report_directory)


def test_build_summary_preserves_experiment_details(actual_records):
    summary = build_experiment_summary(actual_records)

    assert summary["model"] == "Qwen/Qwen2.5-0.5B-Instruct"
    assert summary["training_examples"] == 450
    assert summary["evaluation_examples"] == 50
    assert summary["gpu"] == "Tesla T4"


def test_summary_contains_actual_evaluation_values(actual_records):
    summary = build_experiment_summary(actual_records)

    assert (
        summary["evaluation"]["base_model_loss"]
        == (actual_records.evaluation["base_model_loss"])
    )

    assert (
        summary["evaluation"]["finetuned_model_loss"]
        == (actual_records.evaluation["finetuned_model_loss"])
    )


def test_summary_calculates_loss_reduction(actual_records):
    summary = build_experiment_summary(actual_records)

    assert summary["evaluation"]["loss_improved"] is True
    assert summary["evaluation"]["loss_reduction_percent"] == pytest.approx(
        20.68549195731206
    )


def test_summary_preserves_training_configuration(actual_records):
    summary = build_experiment_summary(actual_records)

    assert summary["training_configuration"]["max_sequence_length"] == 2048
    assert summary["training_configuration"]["lora_rank"] == 8
    assert summary["training_configuration"]["batch_size"] == 1


def test_export_creates_json_and_csv(actual_records, tmp_path):
    json_path, csv_path = export_experiment_reports(actual_records, tmp_path)

    assert json_path.is_file()
    assert csv_path.is_file()


def test_exported_json_contains_summary(actual_records, tmp_path):
    json_path, _ = export_experiment_reports(actual_records, tmp_path)

    summary = json.loads(json_path.read_text(encoding="utf-8"))

    assert summary["training_examples"] == 450
    assert summary["evaluation"]["loss_improved"] is True


def test_exported_csv_contains_summary(actual_records, tmp_path):
    _, csv_path = export_experiment_reports(actual_records, tmp_path)

    with csv_path.open(
        "r",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        rows = list(csv.DictReader(file))

    assert len(rows) == 1
    assert rows[0]["model"] == "Qwen/Qwen2.5-0.5B-Instruct"
    assert rows[0]["training_examples"] == "450"
    assert rows[0]["loss_improved"] == "True"


def test_invalid_records_cannot_be_exported(actual_records, tmp_path):
    evaluation = dict(actual_records.evaluation)
    evaluation["loss_difference"] = 100

    invalid_records = ExperimentRecords(
        metadata=actual_records.metadata,
        evaluation=evaluation,
    )

    with pytest.raises(ValueError, match="loss_difference"):
        export_experiment_reports(invalid_records, tmp_path)

    assert not (tmp_path / "experiment_summary.json").exists()
    assert not (tmp_path / "experiment_summary.csv").exists()


def test_export_creates_missing_output_directory(actual_records, tmp_path):
    output_directory = tmp_path / "nested" / "reports"

    json_path, csv_path = export_experiment_reports(
        actual_records,
        output_directory,
    )

    assert json_path.is_file()
    assert csv_path.is_file()


def test_summary_does_not_modify_original_records(actual_records):
    original_metadata = json.dumps(actual_records.metadata, sort_keys=True)
    original_evaluation = json.dumps(actual_records.evaluation, sort_keys=True)

    build_experiment_summary(actual_records)

    assert json.dumps(actual_records.metadata, sort_keys=True) == original_metadata
    assert json.dumps(actual_records.evaluation, sort_keys=True) == original_evaluation
