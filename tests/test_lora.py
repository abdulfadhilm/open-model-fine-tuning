from training.lora import (
    get_trainable_method,
    prepare_lora_configuration,
)


def test_lora_configuration():
    config = prepare_lora_configuration()

    assert config["r"] == 8
    assert config["lora_alpha"] == 16
    assert config["lora_dropout"] == 0.05


def test_lora_target_modules():
    config = prepare_lora_configuration()

    assert config["target_modules"] == [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
    ]


def test_lora_task_type():
    config = prepare_lora_configuration()

    assert config["task_type"] == "CAUSAL_LM"


def test_lora_bias():
    config = prepare_lora_configuration()

    assert config["bias"] == "none"


def test_trainable_method():
    assert get_trainable_method() == "LoRA"
