import pytest

from core.training_config import (
    ExperimentSettings,
    LoRASettings,
    validate_experiment_settings,
    validate_lora_settings,
)


def test_default_lora_settings():
    settings = LoRASettings()

    assert settings.rank == 8
    assert settings.alpha == 16
    assert settings.dropout == 0.05


def test_default_lora_target_modules():
    settings = LoRASettings()

    assert settings.target_modules == (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
    )


def test_valid_lora_settings():
    validate_lora_settings()


def test_invalid_lora_rank():
    with pytest.raises(ValueError):
        validate_lora_settings(LoRASettings(rank=0))


def test_invalid_lora_alpha():
    with pytest.raises(ValueError):
        validate_lora_settings(LoRASettings(alpha=0))


def test_invalid_lora_dropout():
    with pytest.raises(ValueError):
        validate_lora_settings(LoRASettings(dropout=1.0))


def test_empty_target_modules():
    with pytest.raises(ValueError):
        validate_lora_settings(LoRASettings(target_modules=()))


def test_duplicate_target_modules():
    with pytest.raises(ValueError):
        validate_lora_settings(LoRASettings(target_modules=("q_proj", "q_proj")))


def test_invalid_bias():
    with pytest.raises(ValueError):
        validate_lora_settings(LoRASettings(bias="invalid"))


def test_valid_experiment_settings():
    validate_experiment_settings()


def test_invalid_learning_rate():
    with pytest.raises(ValueError):
        validate_experiment_settings(ExperimentSettings(learning_rate=0))


def test_invalid_epoch_count():
    with pytest.raises(ValueError):
        validate_experiment_settings(ExperimentSettings(epochs=0))


def test_invalid_batch_size():
    with pytest.raises(ValueError):
        validate_experiment_settings(ExperimentSettings(batch_size=0))


def test_invalid_gradient_accumulation():
    with pytest.raises(ValueError):
        validate_experiment_settings(ExperimentSettings(gradient_accumulation_steps=0))


def test_invalid_evaluation_ratio():
    with pytest.raises(ValueError):
        validate_experiment_settings(ExperimentSettings(evaluation_ratio=1.0))


def test_default_maximum_sequence_length():
    settings = ExperimentSettings()

    assert settings.max_sequence_length == 2048
