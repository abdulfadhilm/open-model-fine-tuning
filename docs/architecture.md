# Architecture

## Purpose

Open Model Fine-Tuning is a Streamlit workbench for dataset preparation, LoRA configuration, experiment validation and evaluation reporting.

## Application

`app.py` is the entry point. It provides six sections:

- Overview
- Model
- Dataset
- Training
- Evaluation
- Reports

The interface uses the modules in `core/` to process datasets, validate settings and prepare reports.

## Core Modules

| Module | Responsibility |
| --- | --- |
| `core/config.py` | Default model and experiment configuration. |
| `core/model_manager.py` | Model metadata and configuration validation. |
| `core/dataset.py` | Dataset loading, validation, preparation and splitting. |
| `core/hardware.py` | Local hardware detection. |
| `core/training_config.py` | Training and LoRA settings validation. |
| `core/experiment.py` | Experiment metadata and evaluation validation. |
| `core/reporting.py` | Experiment summaries and JSON/CSV exports. |
| `training/lora.py` | LoRA configuration using PEFT. |

## Dataset Workflow

The dataset module accepts CSV, JSON and JSONL files.

It loads and inspects records, validates instruction and response fields, prepares prompts and completions, and creates reproducible training and evaluation splits. Invalid records are rejected rather than silently discarded.

## Execution Boundaries

The local application handles dataset preparation, configuration, validation and report generation. It does not implement local model inference or a model training loop.

The actual GPU-dependent fine-tuning experiment was run separately in Google Colab. Its settings and results are recorded in [Training Environment](training_environment.md).

## Testing

The test suite covers configuration, dataset processing, hardware detection, LoRA settings, experiment validation and reporting.

Tests run locally without a GPU. Mocked unit tests verify application logic; they do not demonstrate end-to-end model training.
