"""Trim the Gemma4 assistant while keeping the target vocabulary intact."""

NAME = "gemma4_mtp"
ENV_VAR = "GEMMA4_MTP_SUBSET_PATH"


def model_classes() -> list[type]:
    from vllm.model_executor.models.gemma4_mtp import Gemma4MTP

    return [Gemma4MTP]


def get_top_tokens_subset(self, hidden_states):
    """Local argmax must use the same token mask as the regular draft path."""
    return self.compute_logits(hidden_states).argmax(dim=-1)
