import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ExperimentRecords:
    metadata: dict[str, Any]
    evaluation: dict[str, Any]


def _require_fields(
    data: dict[str, Any],
    fields: tuple[str, ...],
    record_name: str,
) -> None:
    missing = [field for field in fields if field not in data]

    if missing:
        raise ValueError(
            f"{record_name} is missing required fields: {', '.join(missing)}"
        )


def _require_text(value: Any, field: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string.")


def _require_number(
    value: Any,
    field: str,
    minimum: float | None = None,
) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a number.")

    if not math.isfinite(value):
        raise ValueError(f"{field} must be finite.")

    if minimum is not None and value < minimum:
        raise ValueError(f"{field} must be at least {minimum}.")


def validate_experiment_records(
    metadata: dict[str, Any],
    evaluation: dict[str, Any],
) -> None:
    if not isinstance(metadata, dict):
        raise ValueError("Experiment metadata must be a JSON object.")

    if not isinstance(evaluation, dict):
        raise ValueError("Evaluation comparison must be a JSON object.")

    metadata_fields = (
        "model",
        "method",
        "dataset",
        "training_examples",
        "evaluation_examples",
        "epochs",
        "learning_rate",
        "lora_rank",
        "lora_alpha",
        "lora_dropout",
        "target_modules",
        "max_sequence_length",
        "batch_size",
        "gradient_accumulation_steps",
        "gpu",
        "training_duration_seconds",
        "peak_gpu_memory_gb",
        "training_metrics",
    )

    evaluation_fields = (
        "model",
        "dataset",
        "evaluation_examples",
        "base_model_loss",
        "finetuned_model_loss",
        "loss_difference",
        "percentage_change",
        "evaluation_method",
    )

    _require_fields(metadata, metadata_fields, "Experiment metadata")
    _require_fields(evaluation, evaluation_fields, "Evaluation comparison")

    for field in ("model", "method", "dataset", "gpu"):
        _require_text(metadata[field], field)

    for field in ("model", "dataset", "evaluation_method"):
        _require_text(evaluation[field], field)

    for field in (
        "training_examples",
        "evaluation_examples",
        "epochs",
        "lora_rank",
        "lora_alpha",
        "max_sequence_length",
        "batch_size",
        "gradient_accumulation_steps",
    ):
        _require_number(metadata[field], field, minimum=1)

    for field in (
        "learning_rate",
        "training_duration_seconds",
        "peak_gpu_memory_gb",
    ):
        _require_number(metadata[field], field, minimum=0)

    _require_number(metadata["lora_dropout"], "lora_dropout")

    if not 0 <= metadata["lora_dropout"] < 1:
        raise ValueError("lora_dropout must be between 0 and 1.")

    target_modules = metadata["target_modules"]

    if (
        not isinstance(target_modules, list)
        or not target_modules
        or any(not isinstance(item, str) or not item.strip() for item in target_modules)
    ):
        raise ValueError("target_modules must be a non-empty list of names.")

    if len(set(target_modules)) != len(target_modules):
        raise ValueError("target_modules must not contain duplicates.")

    training_metrics = metadata["training_metrics"]

    if not isinstance(training_metrics, dict):
        raise ValueError("training_metrics must be a JSON object.")

    metric_fields = (
        "train_runtime",
        "train_samples_per_second",
        "train_steps_per_second",
        "total_flos",
        "train_loss",
        "epoch",
    )

    _require_fields(training_metrics, metric_fields, "Training metrics")

    for field in metric_fields:
        _require_number(training_metrics[field], f"training_metrics.{field}", minimum=0)

    for field in (
        "evaluation_examples",
        "base_model_loss",
        "finetuned_model_loss",
        "loss_difference",
        "percentage_change",
    ):
        _require_number(
            evaluation[field],
            field,
            minimum=0
            if field
            in (
                "evaluation_examples",
                "base_model_loss",
                "finetuned_model_loss",
            )
            else None,
        )

    if evaluation["evaluation_examples"] < 1:
        raise ValueError("evaluation_examples must be positive.")

    if evaluation["base_model_loss"] <= 0:
        raise ValueError("base_model_loss must be positive.")

    if evaluation["finetuned_model_loss"] <= 0:
        raise ValueError("finetuned_model_loss must be positive.")

    if metadata["model"] != evaluation["model"]:
        raise ValueError("Model identifiers do not match.")

    if metadata["dataset"] != evaluation["dataset"]:
        raise ValueError("Dataset identifiers do not match.")

    if metadata["evaluation_examples"] != evaluation["evaluation_examples"]:
        raise ValueError("Evaluation example counts do not match.")

    expected_difference = (
        evaluation["finetuned_model_loss"] - evaluation["base_model_loss"]
    )

    if not math.isclose(
        evaluation["loss_difference"],
        expected_difference,
        rel_tol=1e-6,
        abs_tol=1e-8,
    ):
        raise ValueError("Recorded loss_difference does not match the loss values.")

    expected_percentage = (expected_difference / evaluation["base_model_loss"]) * 100

    if not math.isclose(
        evaluation["percentage_change"],
        expected_percentage,
        rel_tol=1e-6,
        abs_tol=1e-6,
    ):
        raise ValueError("Recorded percentage_change does not match the loss values.")


def load_experiment_records(
    report_directory: str | Path,
) -> ExperimentRecords:
    directory = Path(report_directory)

    metadata_path = directory / "experiment_metadata.json"
    evaluation_path = directory / "evaluation_comparison.json"

    if not directory.is_dir():
        raise FileNotFoundError(f"Report directory not found: {directory}")

    for path in (metadata_path, evaluation_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required experiment file not found: {path.name}")

    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise ValueError(f"Invalid experiment metadata JSON: {error}") from error

    try:
        evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise ValueError(f"Invalid evaluation comparison JSON: {error}") from error

    validate_experiment_records(metadata, evaluation)

    return ExperimentRecords(
        metadata=metadata,
        evaluation=evaluation,
    )
