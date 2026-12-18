from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:
    model_id: str = "Qwen/Qwen2.5-0.5B-Instruct"
    model_type: str = "causal_lm"
    model_family: str = "qwen2"
    parameter_count: str = "0.49B"
    license: str = "Apache-2.0"
    trust_remote_code: bool = False
    max_sequence_length: int = 2048


@dataclass(frozen=True)
class TrainingConfig:
    seed: int = 42
    evaluation_ratio: float = 0.1
    learning_rate: float = 2e-4
    epochs: int = 1
    batch_size: int = 1
    gradient_accumulation_steps: int = 4
    lora_rank: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05


MODEL_CONFIG = ModelConfig()
TRAINING_CONFIG = TrainingConfig()
