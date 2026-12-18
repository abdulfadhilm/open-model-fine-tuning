from core.training_config import (
    LoRASettings,
    build_lora_config,
    validate_lora_settings,
)


def prepare_lora_configuration(
    settings: LoRASettings | None = None,
) -> dict:
    if settings is None:
        settings = LoRASettings()

    validate_lora_settings(settings)

    return build_lora_config(settings)


def get_trainable_method() -> str:
    return "LoRA"
