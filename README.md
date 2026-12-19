# Open Model Fine-Tuning

Fine-tuning an open language model involves preparing data, setting training parameters and evaluating the results. Managing these steps can be difficult without a clear workflow.

Open Model Fine-Tuning is a Python application built with Streamlit to make this process easier. It provides a single place to inspect and prepare datasets, configure LoRA experiments, validate settings and review evaluation results.

The application handles preparation and reporting locally. Actual model fine-tuning and evaluation are performed separately in Google Colab.

## Features

- Model information and configuration validation.
- CSV, JSON and JSONL dataset support.
- Dataset inspection and validation.
- Data preparation and reproducible train/evaluation splits.
- LoRA configuration using PEFT.
- Training settings validation.
- Experiment metadata validation.
- Evaluation result comparison.
- JSON and CSV report exports.

## Workflow

1. Select a model and review its configuration.
2. Upload and inspect a dataset.
3. Validate the instruction and response fields.
4. Prepare the data and create training and evaluation splits.
5. Configure LoRA and validate training settings.
6. Run fine-tuning and evaluation in Google Colab.
7. Review the results and export reports.

## Experiment

A LoRA fine-tuning experiment was completed using the following setup:

| Setting | Value |
| --- | --- |
| Model | Qwen/Qwen2.5-0.5B-Instruct |
| Dataset | databricks/databricks-dolly-15k |
| Selected examples | 500 |
| Training examples | 450 |
| Evaluation examples | 50 |
| Fine-tuning method | LoRA |
| LoRA rank | 8 |
| LoRA alpha | 16 |
| Training epochs | 1 |
| GPU | NVIDIA Tesla T4 |
| Environment | Google Colab |

### Evaluation Results

Both models were evaluated on the same 50 held-out examples.

| Metric | Base Model | Fine-Tuned Model |
| --- | ---: | ---: |
| Evaluation loss | 2.334950 | 1.851954 |
| Mean token accuracy | 0.588990 | 0.614993 |

Evaluation loss decreased by 20.69% on this evaluation set.

The results show improved next-token prediction on these examples. They do not establish general-purpose improvement or better factual accuracy.

The trained adapter was saved and independently reloaded with the base model. Model weights and adapter files are not included in this repository.

See [Training Environment](docs/training_environment.md) for the complete configuration, package versions and experiment results.

## Tech Stack

**Application**

- **Python** - Main programming language.
- **Streamlit** - Builds the web interface.
- **Pandas** - Handles dataset processing.

**Fine-tuning**

- **PyTorch** - Provides the deep learning framework.
- **Hugging Face Transformers** - Loads and works with language models.
- **Hugging Face PEFT** - Configures LoRA adapters.
- **Hugging Face TRL** - Supports supervised fine-tuning.
- **Hugging Face Datasets** - Loads and processes training data.
- **Hugging Face Accelerate** - Supports model training across hardware.
- **Google Colab** - Provides the GPU environment for experiments.

## Getting Started

### Requirements

- Python 3.13 or later
- Git

### Installation

Clone the repository:

```powershell
git clone https://github.com/abdulfadhilm/open-model-fine-tuning.git
cd open-model-fine-tuning
```

Create a virtual environment:

```powershell
python -m venv .venv
```

Install the dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

### Run the Application

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Project Structure

```text
open-model-fine-tuning/
├── app.py
├── core/
│   ├── config.py
│   ├── dataset.py
│   ├── experiment.py
│   ├── hardware.py
│   ├── model_manager.py
│   ├── reporting.py
│   └── training_config.py
├── training/
│   └── lora.py
├── tests/
├── data/
│   └── processed/
├── outputs/
│   ├── adapters/
│   └── reports/
├── docs/
│   ├── architecture.md
│   └── training_environment.md
├── requirements.txt
├── requirements-dev.txt
├── requirements-colab.txt
├── pyproject.toml
├── .env.example
├── .gitignore
└── LICENSE
```

For more details, see the [Architecture](docs/architecture.md) documentation.

## Testing

Run the tests:

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

Check code quality:

```powershell
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
```

Latest verified results:

- 86 tests passed.
- Ruff lint checks passed.
- Ruff formatting checks passed.

## Limitations

- The local application does not implement model inference or a complete training loop.
- Model fine-tuning and evaluation are performed separately in Google Colab.
- The Colab notebook is not included in this repository.
- Evaluation is based on 50 examples.
- Lower evaluation loss does not guarantee better factual accuracy or performance on other datasets.
- Model weights and trained adapters are not included.

## License

The project code is licensed under the [MIT License](LICENSE).

The experiment used:

- [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) under Apache-2.0.
- [Dolly 15K](https://huggingface.co/datasets/databricks/databricks-dolly-15k) under CC BY-SA 3.0.

Follow the dataset attribution and share-alike requirements when distributing adapted dataset material.
