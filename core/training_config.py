from dataclasses import dataclass

from core.config import MODEL_CONFIG, TRAINING_CONFIG


@dataclass(frozen=True)
class LoRASettings:
    rank: int = TRAINING_CONFIG.lora_rank
    alpha: int = TRAINING_CONFIG.lora_alpha
    dropout: float = TRAINING_CONFIG.lora_dropout
    target_modules: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
    )
    bias: str = "none"
    task_type: str = "CAUSAL_LM"


@dataclass(frozen=True)
class ExperimentSettings:
    seed: int = TRAINING_CONFIG.seed
    learning_rate: float = TRAINING_CONFIG.learning_rate
    epochs: int = TRAINING_CONFIG.epochs
    batch_size: int = TRAINING_CONFIG.batch_size
    gradient_accumulation_steps: int = TRAINING_CONFIG.gradient_accumulation_steps
    max_sequence_length: int = MODEL_CONFIG.max_sequence_length
    evaluation_ratio: float = TRAINING_CONFIG.evaluation_ratio


def validate_lora_settings(
    settings: LoRASettings = LoRASettings(),
) -> None:
    if settings.rank < 1:
        raise ValueError("LoRA rank must be positive.")

    if settings.alpha < 1:
        raise ValueError("LoRA alpha must be positive.")

    if not 0 <= settings.dropout < 1:
        raise ValueError("LoRA dropout must be between 0 and 1.")

    if not settings.target_modules:
        raise ValueError("At least one target module is required.")

    if len(set(settings.target_modules)) != len(settings.target_modules):
        raise ValueError("LoRA target modules must be unique.")

    if any(not module.strip() for module in settings.target_modules):
        raise ValueError("LoRA target module names cannot be empty.")

    if settings.bias not in {"none", "all", "lora_only"}:
        raise ValueError("Unsupported LoRA bias configuration.")

    if settings.task_type != "CAUSAL_LM":
        raise ValueError("Only CAUSAL_LM is supported.")


def validate_experiment_settings(
    settings: ExperimentSettings = ExperimentSettings(),
) -> None:
    if settings.seed < 0:
        raise ValueError("Seed cannot be negative.")

    if settings.learning_rate <= 0:
        raise ValueError("Learning rate must be positive.")

    if settings.epochs < 1:
        raise ValueError("Epoch count must be positive.")

    if settings.batch_size < 1:
        raise ValueError("Batch size must be positive.")

    if settings.gradient_accumulation_steps < 1:
        raise ValueError("Gradient accumulation steps must be positive.")

    if settings.max_sequence_length < 1:
        raise ValueError("Maximum sequence length must be positive.")

    if not 0 < settings.evaluation_ratio < 1:
        raise ValueError("Evaluation ratio must be greater than 0 and less than 1.")


def build_lora_config(
    settings: LoRASettings = LoRASettings(),
) -> dict:
    validate_lora_settings(settings)

    return {
        "r": settings.rank,
        "lora_alpha": settings.alpha,
        "lora_dropout": settings.dropout,
        "target_modules": list(settings.target_modules),
        "bias": settings.bias,
        "task_type": settings.task_type,
    }
