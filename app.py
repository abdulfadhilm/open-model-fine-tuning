from io import BytesIO
from pathlib import Path

import pandas as pd
import streamlit as st

from core.config import MODEL_CONFIG
from core.dataset import prepare_instruction_dataset, split_dataset, validate_dataset
from core.experiment import load_experiment_records
from core.hardware import detect_hardware
from core.model_manager import (
    get_model_info,
    get_model_loading_status,
    validate_model_config,
)
from core.reporting import build_experiment_summary
from core.training_config import (
    ExperimentSettings,
    LoRASettings,
    build_lora_config,
)

PROJECT_ROOT = Path(__file__).resolve().parent
REPORT_DIRECTORY = PROJECT_ROOT / "outputs" / "reports"

st.set_page_config(
    page_title="Open Model Fine-Tuning",
    page_icon="",
    layout="wide",
)


def load_saved_experiment():
    try:
        records = load_experiment_records(REPORT_DIRECTORY)
        return build_experiment_summary(records), None
    except (FileNotFoundError, ValueError) as error:
        return None, str(error)


def read_uploaded_dataset(uploaded_file):
    filename = uploaded_file.name.lower()
    file_content = BytesIO(uploaded_file.getvalue())

    if filename.endswith(".csv"):
        return pd.read_csv(file_content)

    if filename.endswith(".jsonl"):
        return pd.read_json(file_content, lines=True)

    if filename.endswith(".json"):
        return pd.read_json(file_content)

    raise ValueError("Upload a CSV, JSON or JSONL file.")


def show_overview(summary):
    st.title("Open Model Fine-Tuning")
    st.caption(
        "A practical workbench for fine-tuning and evaluating open language models."
    )

    hardware = detect_hardware()
    model = get_model_info()

    first, second, third, fourth = st.columns(4)

    first.metric("Selected model", model.parameter_count)
    second.metric("Fine-tuning method", "LoRA")
    third.metric("Local CPU cores", hardware.logical_processors)
    fourth.metric(
        "CUDA available locally",
        "Yes" if hardware.cuda_available else "No",
    )

    st.subheader("Project configuration")

    left, right = st.columns(2)

    with left:
        st.markdown("**Model**")
        st.write(model.model_id)
        st.write(f"Architecture: {model.model_family}")
        st.write(f"License: {model.license}")
        st.write(f"Maximum sequence length: {model.max_sequence_length}")

    with right:
        st.markdown("**Development environment**")
        st.write(f"Operating system: {hardware.operating_system}")
        st.write(f"Processor: {hardware.processor}")
        st.write(f"PyTorch available: {'Yes' if hardware.torch_available else 'No'}")
        st.write(f"CUDA GPU: {hardware.gpu_name or 'Not detected'}")

    st.divider()
    st.subheader("Saved experiment")

    if summary is None:
        st.info("No valid saved experiment is currently available.")
        return

    evaluation = summary["evaluation"]

    first, second, third = st.columns(3)

    first.metric("Training examples", summary["training_examples"])
    second.metric("Evaluation examples", summary["evaluation_examples"])
    third.metric(
        "Evaluation loss reduction",
        f"{evaluation['loss_reduction_percent']:.2f}%",
    )

    st.write(f"Model: {summary['model']}")
    st.write(f"Dataset: {summary['dataset']}")
    st.write(f"Training GPU: {summary['gpu']}")

    st.caption(
        "The evaluation result compares the base and fine-tuned models "
        "on the same held-out examples."
    )


def show_model_page():
    st.title("Model")
    st.write("Inspect the selected open language model and its configuration.")

    model = get_model_info()

    validate_model_config()

    st.subheader("Selected model")

    first, second, third = st.columns(3)

    first.metric("Parameters", model.parameter_count)
    second.metric("Model family", model.model_family)
    third.metric("Maximum sequence length", model.max_sequence_length)

    st.write(f"**Model ID:** `{model.model_id}`")
    st.write(f"**Model type:** {model.model_type}")
    st.write(f"**License:** {model.license}")
    st.write(f"**Trust remote code:** {model.trust_remote_code}")

    st.divider()

    st.subheader("Configuration validation")
    st.success("Model configuration is valid.")

    st.subheader("Model loading status")
    st.info(get_model_loading_status())

    st.subheader("Fine-tuning experiment")

    st.success(
        "A LoRA fine-tuning experiment was completed successfully "
        "in Google Colab using an NVIDIA Tesla T4 GPU."
    )

    st.write(
        "The trained adapter and experiment records are stored separately. "
        "Local model loading and interactive inference are not yet implemented."
    )


def show_dataset_page():
    st.title("Dataset")
    st.write("Upload and inspect an instruction-response dataset.")

    uploaded_file = st.file_uploader(
        "Choose a dataset",
        type=["csv", "json", "jsonl"],
    )

    if uploaded_file is None:
        st.info("Upload a CSV, JSON or JSONL file to begin.")
        return

    try:
        dataframe = read_uploaded_dataset(uploaded_file)
    except (ValueError, pd.errors.ParserError, UnicodeDecodeError) as error:
        st.error(f"Could not read the dataset: {error}")
        return

    st.subheader("Dataset preview")
    st.write(f"Rows: {len(dataframe)} | Columns: {len(dataframe.columns)}")
    st.dataframe(dataframe.head(10), use_container_width=True)

    if dataframe.empty:
        st.error("The uploaded dataset is empty.")
        return

    st.subheader("Column mapping")

    columns = list(dataframe.columns)

    instruction_default = (
        columns.index("instruction") if "instruction" in columns else 0
    )

    response_default = (
        columns.index("response") if "response" in columns else min(1, len(columns) - 1)
    )

    first, second = st.columns(2)

    with first:
        instruction_column = st.selectbox(
            "Instruction column",
            columns,
            index=instruction_default,
        )

    with second:
        response_column = st.selectbox(
            "Response column",
            columns,
            index=response_default,
        )

    context_options = ["None"] + columns
    context_default = context_options.index("context") if "context" in columns else 0

    context_column = st.selectbox(
        "Optional context column",
        context_options,
        index=context_default,
    )

    if instruction_column == response_column:
        st.error("Instruction and response columns must be different.")
        return

    validation = validate_dataset(
        dataframe,
        instruction_column=instruction_column,
        response_column=response_column,
    )

    first, second, third = st.columns(3)
    first.metric("Total rows", validation.total_rows)
    second.metric("Valid rows", validation.valid_rows)
    third.metric("Invalid rows", validation.invalid_rows)

    if not validation.is_valid:
        for error in validation.errors:
            st.error(error)
        return

    if validation.errors:
        for error in validation.errors:
            st.warning(error)
    else:
        st.success("Dataset validation passed.")

    try:
        prepared = prepare_instruction_dataset(
            dataframe,
            instruction_column=instruction_column,
            response_column=response_column,
            context_column=(None if context_column == "None" else context_column),
        )
    except ValueError as error:
        st.error(str(error))
        return

    st.subheader("Prepared dataset")
    st.dataframe(prepared.head(10), use_container_width=True)

    settings = ExperimentSettings()

    training, evaluation = split_dataset(
        prepared,
        evaluation_ratio=settings.evaluation_ratio,
        seed=settings.seed,
    )

    first, second = st.columns(2)
    first.metric("Training split", len(training))
    second.metric("Evaluation split", len(evaluation))

    st.caption(
        f"Reproducible split using seed {settings.seed} "
        f"and evaluation ratio {settings.evaluation_ratio:.0%}."
    )

    st.download_button(
        "Download prepared dataset",
        data=prepared.to_csv(index=False).encode("utf-8"),
        file_name="prepared_dataset.csv",
        mime="text/csv",
    )

    st.download_button(
        "Download training split",
        data=training.to_csv(index=False).encode("utf-8"),
        file_name="training_split.csv",
        mime="text/csv",
    )

    st.download_button(
        "Download evaluation split",
        data=evaluation.to_csv(index=False).encode("utf-8"),
        file_name="evaluation_split.csv",
        mime="text/csv",
    )


def show_training_page():
    st.title("Training")

    st.subheader("Default experiment configuration")

    settings = ExperimentSettings()
    lora = LoRASettings()

    first, second = st.columns(2)

    with first:
        st.write("**Training settings**")
        st.write(f"Learning rate: {settings.learning_rate}")
        st.write(f"Epochs: {settings.epochs}")
        st.write(f"Batch size: {settings.batch_size}")
        st.write(f"Gradient accumulation: {settings.gradient_accumulation_steps}")
        st.write(f"Maximum sequence length: {settings.max_sequence_length}")
        st.write(f"Evaluation ratio: {settings.evaluation_ratio}")
        st.write(f"Seed: {settings.seed}")

    with second:
        st.write("**LoRA settings**")
        st.json(build_lora_config(lora))

    st.divider()
    st.subheader("Training environment")

    st.info(
        "Actual fine-tuning is performed in Google Colab using an available "
        "GPU. The verified experiment used a Tesla T4. This local application "
        "does not currently launch or simulate a training run."
    )

    st.write("Verified experiment:")
    st.write(f"Model: {MODEL_CONFIG.model_id}")
    st.write("Method: LoRA")
    st.write("Dataset: databricks/databricks-dolly-15k")

    st.warning(
        "A configurable local training interface and automated Colab "
        "execution integration are not implemented yet."
    )


def show_evaluation_page(summary):
    st.title("Evaluation")

    if summary is None:
        st.warning("A valid saved experiment is required.")
        return

    evaluation = summary["evaluation"]

    st.write(f"**Model:** {summary['model']}")
    st.write(f"**Dataset:** {summary['dataset']}")
    st.write(f"**Evaluation examples:** {summary['evaluation_examples']}")
    st.write(f"**Method:** {evaluation['method']}")

    first, second, third = st.columns(3)

    first.metric("Base model loss", f"{evaluation['base_model_loss']:.6f}")
    second.metric(
        "Fine-tuned loss",
        f"{evaluation['finetuned_model_loss']:.6f}",
    )
    third.metric(
        "Loss reduction",
        f"{evaluation['loss_reduction_percent']:.2f}%",
    )

    chart = pd.DataFrame(
        {
            "Model": ["Base model", "Fine-tuned model"],
            "Evaluation loss": [
                evaluation["base_model_loss"],
                evaluation["finetuned_model_loss"],
            ],
        }
    ).set_index("Model")

    st.bar_chart(chart)

    st.caption(
        "Lower evaluation loss indicates better next-token prediction "
        "on this held-out dataset. It does not establish general factual "
        "accuracy or overall model quality."
    )


def show_reports_page(summary, error):
    st.title("Reports")

    if summary is None:
        st.error(error or "No valid experiment report is available.")
        return

    st.subheader("Experiment summary")
    st.json(summary)

    json_path = REPORT_DIRECTORY / "experiment_summary.json"
    csv_path = REPORT_DIRECTORY / "experiment_summary.csv"

    if json_path.is_file():
        st.download_button(
            "Download JSON report",
            data=json_path.read_bytes(),
            file_name="experiment_summary.json",
            mime="application/json",
        )

    if csv_path.is_file():
        st.download_button(
            "Download CSV report",
            data=csv_path.read_bytes(),
            file_name="experiment_summary.csv",
            mime="text/csv",
        )

    st.caption(f"Report directory: {REPORT_DIRECTORY}")


def main():
    summary, error = load_saved_experiment()

    st.sidebar.title("Navigation")

    page = st.sidebar.radio(
        "Workspace",
        [
            "Overview",
            "Model",
            "Dataset",
            "Training",
            "Evaluation",
            "Reports",
        ],
    )

    if page == "Overview":
        show_overview(summary)
    elif page == "Model":
        show_model_page()
    elif page == "Dataset":
        show_dataset_page()
    elif page == "Training":
        show_training_page()
    elif page == "Evaluation":
        show_evaluation_page(summary)
    elif page == "Reports":
        show_reports_page(summary, error)


if __name__ == "__main__":
    main()
