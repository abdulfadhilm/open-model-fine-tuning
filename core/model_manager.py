from dataclasses import dataclass

from core.config import MODEL_CONFIG, ModelConfig


@dataclass(frozen=True)
class ModelInfo:
    model_id: str
    model_type: str
    model_family: str
    parameter_count: str
    license: str
    trust_remote_code: bool
    max_sequence_length: int


def get_model_info(
    config: ModelConfig = MODEL_CONFIG,
) -> ModelInfo:
    validate_model_config(config)

    return ModelInfo(
        model_id=config.model_id,
        model_type=config.model_type,
        model_family=config.model_family,
        parameter_count=config.parameter_count,
        license=config.license,
        trust_remote_code=config.trust_remote_code,
        max_sequence_length=config.max_sequence_length,
    )


def validate_model_config(
    config: ModelConfig = MODEL_CONFIG,
) -> None:
    if not isinstance(config, ModelConfig):
        raise TypeError("Configuration must be a ModelConfig instance.")

    if not isinstance(config.model_id, str) or not config.model_id.strip():
        raise ValueError("Model ID cannot be empty.")

    if config.model_type != "causal_lm":
        raise ValueError("Only causal language models are supported.")

    if not isinstance(config.model_family, str) or not config.model_family.strip():
        raise ValueError("Model family cannot be empty.")

    if (
        not isinstance(config.parameter_count, str)
        or not config.parameter_count.strip()
    ):
        raise ValueError("Parameter count cannot be empty.")

    if not isinstance(config.license, str) or not config.license.strip():
        raise ValueError("Model license cannot be empty.")

    if not isinstance(config.trust_remote_code, bool):
        raise ValueError("Trust remote code must be a boolean.")

    if (
        isinstance(config.max_sequence_length, bool)
        or not isinstance(config.max_sequence_length, int)
        or config.max_sequence_length < 1
    ):
        raise ValueError("Maximum sequence length must be a positive integer.")


def get_model_loading_status() -> str:
    return (
        "Model metadata is available. Model weights have not been loaded "
        "locally, and local inference is not implemented. "
        "The verified fine-tuning experiment was performed separately "
        "in Google Colab using a Tesla T4 GPU."
    )
