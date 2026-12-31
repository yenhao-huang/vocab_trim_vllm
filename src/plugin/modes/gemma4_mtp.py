"""Trim the Gemma4 assistant while keeping the target vocabulary intact."""

NAME = "gemma4_mtp"
ENV_VAR = "GEMMA4_MTP_SUBSET_PATH"


def model_classes() -> list[type]:
    from vllm.model_executor.models.gemma4_mtp import Gemma4MTP

    return [Gemma4MTP]
