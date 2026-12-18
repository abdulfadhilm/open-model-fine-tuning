from core.config import MODEL_CONFIG, TRAINING_CONFIG


def test_selected_model():
    assert MODEL_CONFIG.model_id == "Qwen/Qwen2.5-0.5B-Instruct"


def test_model_configuration():
    assert MODEL_CONFIG.model_type == "causal_lm"
    assert MODEL_CONFIG.model_family == "qwen2"
    assert MODEL_CONFIG.max_sequence_length == 2048


def test_training_configuration():
    assert TRAINING_CONFIG.seed == 42
    assert TRAINING_CONFIG.epochs == 1
    assert TRAINING_CONFIG.lora_rank == 8
