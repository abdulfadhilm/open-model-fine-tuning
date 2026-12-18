import csv
import json
from pathlib import Path
from typing import Any

from core.experiment import ExperimentRecords, validate_experiment_records


def build_experiment_summary(
    records: ExperimentRecords,
) -> dict[str, Any]:
    validate_experiment_records(records.metadata, records.evaluation)

    metadata = records.metadata
    evaluation = records.evaluation

    base_loss = evaluation["base_model_loss"]
    finetuned_loss = evaluation["finetuned_model_loss"]

    loss_improved = finetuned_loss < base_loss

    loss_reduction_percent = ((base_loss - finetuned_loss) / base_loss) * 100

    return {
        "model": metadata["model"],
        "dataset": metadata["dataset"],
        "method": metadata["method"],
        "training_examples": metadata["training_examples"],
        "evaluation_examples": metadata["evaluation_examples"],
        "training_duration_seconds": metadata["training_duration_seconds"],
        "gpu": metadata["gpu"],
        "training_configuration": {
            "epochs": metadata["epochs"],
            "learning_rate": metadata["learning_rate"],
            "lora_rank": metadata["lora_rank"],
            "lora_alpha": metadata["lora_alpha"],
            "lora_dropout": metadata["lora_dropout"],
            "target_modules": metadata["target_modules"],
            "max_sequence_length": metadata["max_sequence_length"],
            "batch_size": metadata["batch_size"],
            "gradient_accumulation_steps": metadata["gradient_accumulation_steps"],
        },
        "training_metrics": metadata["training_metrics"],
        "evaluation": {
            "method": evaluation["evaluation_method"],
            "base_model_loss": base_loss,
            "finetuned_model_loss": finetuned_loss,
            "loss_difference": evaluation["loss_difference"],
            "percentage_change": evaluation["percentage_change"],
            "loss_improved": loss_improved,
            "loss_reduction_percent": loss_reduction_percent,
        },
    }


def export_experiment_reports(
    records: ExperimentRecords,
    output_directory: str | Path,
) -> tuple[Path, Path]:
    summary = build_experiment_summary(records)

    directory = Path(output_directory)
    directory.mkdir(parents=True, exist_ok=True)

    json_path = directory / "experiment_summary.json"
    csv_path = directory / "experiment_summary.csv"

    json_path.write_text(
        json.dumps(summary, indent=4, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    evaluation = summary["evaluation"]
    configuration = summary["training_configuration"]
    metrics = summary["training_metrics"]

    row = {
        "model": summary["model"],
        "dataset": summary["dataset"],
        "method": summary["method"],
        "training_examples": summary["training_examples"],
        "evaluation_examples": summary["evaluation_examples"],
        "training_duration_seconds": summary["training_duration_seconds"],
        "gpu": summary["gpu"],
        "epochs": configuration["epochs"],
        "learning_rate": configuration["learning_rate"],
        "lora_rank": configuration["lora_rank"],
        "lora_alpha": configuration["lora_alpha"],
        "lora_dropout": configuration["lora_dropout"],
        "max_sequence_length": configuration["max_sequence_length"],
        "batch_size": configuration["batch_size"],
        "gradient_accumulation_steps": configuration["gradient_accumulation_steps"],
        "train_loss": metrics["train_loss"],
        "train_runtime": metrics["train_runtime"],
        "base_model_loss": evaluation["base_model_loss"],
        "finetuned_model_loss": evaluation["finetuned_model_loss"],
        "loss_difference": evaluation["loss_difference"],
        "percentage_change": evaluation["percentage_change"],
        "loss_improved": evaluation["loss_improved"],
        "loss_reduction_percent": evaluation["loss_reduction_percent"],
    }

    with csv_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)

    return json_path, csv_path
