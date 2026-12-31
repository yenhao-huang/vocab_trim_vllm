"""Trim the Gemma4 target and assistant with one keep list."""

from . import gemma4, gemma4_mtp

NAME = "gemma4_target_mtp"
ENV_VAR = "GEMMA4_SUBSET_PATH"


def model_classes() -> list[type]:
    return gemma4.model_classes() + gemma4_mtp.model_classes()
