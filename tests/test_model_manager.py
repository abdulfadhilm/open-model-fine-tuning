import pytest

from core.config import ModelConfig
from core.model_manager import (
    get_model_info,
    get_model_loading_status,
    validate_model_config,
)


def test_model_information():
    result = get_model_info()

    assert result.model_id == "Qwen/Qwen2.5-0.5B-Instruct"
    assert result.model_type == "causal_lm"
    assert result.model_family == "qwen2"
    assert result.parameter_count == "0.49B"
    assert result.license == "Apache-2.0"
    assert result.trust_remote_code is False
    assert result.max_sequence_length == 2048


def test_valid_model_configuration():
    validate_model_config()


def test_empty_model_id():
    config = ModelConfig(model_id="")

    with pytest.raises(ValueError, match="Model ID"):
        validate_model_config(config)


def test_whitespace_model_id():
    config = ModelConfig(model_id="   ")

    with pytest.raises(ValueError, match="Model ID"):
        validate_model_config(config)


def test_unsupported_model_type():
    config = ModelConfig(model_type="encoder")

    with pytest.raises(ValueError, match="causal"):
        validate_model_config(config)


def test_empty_model_family():
    config = ModelConfig(model_family="")

    with pytest.raises(ValueError, match="Model family"):
        validate_model_config(config)


def test_empty_parameter_count():
    config = ModelConfig(parameter_count="")

    with pytest.raises(ValueError, match="Parameter count"):
        validate_model_config(config)


def test_empty_model_license():
    config = ModelConfig(license="")

    with pytest.raises(ValueError, match="license"):
        validate_model_config(config)


def test_invalid_remote_code_setting():
    config = ModelConfig(trust_remote_code="false")

    with pytest.raises(ValueError, match="boolean"):
        validate_model_config(config)


def test_invalid_sequence_length():
    config = ModelConfig(max_sequence_length=0)

    with pytest.raises(ValueError, match="positive integer"):
        validate_model_config(config)


def test_negative_sequence_length():
    config = ModelConfig(max_sequence_length=-1)

    with pytest.raises(ValueError, match="positive integer"):
        validate_model_config(config)


def test_non_integer_sequence_length():
    config = ModelConfig(max_sequence_length=2048.5)

    with pytest.raises(ValueError, match="positive integer"):
        validate_model_config(config)


def test_boolean_sequence_length():
    config = ModelConfig(max_sequence_length=True)

    with pytest.raises(ValueError, match="positive integer"):
        validate_model_config(config)


def test_invalid_configuration_object():
    with pytest.raises(TypeError, match="ModelConfig"):
        validate_model_config(None)


def test_loading_status_is_honest():
    result = get_model_loading_status()

    assert "metadata is available" in result
    assert "not been loaded locally" in result
    assert "not implemented" in result
    assert "Google Colab" in result


def test_get_model_info_rejects_invalid_configuration():
    config = ModelConfig(model_id="")

    with pytest.raises(ValueError, match="Model ID"):
        get_model_info(config)
