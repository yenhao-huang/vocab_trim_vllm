"""Gemma4 MTP subset plus full-vocabulary INT8 screening of the target."""

import logging
from contextvars import ContextVar
from functools import wraps
from importlib.metadata import version

import torch
import torch.nn.functional as F

from ..core import patch_model_class
from . import gemma4, gemma4_mtp

NAME = "gemma4_target_mtp_lossless"
ENV_VAR = "GEMMA4_LOSSLESS_SUBSET_PATH"
K = 64
MAX_ROWS = 32
logger = logging.getLogger("vocab_trim")
# compute_logits also serves prompt scoring and profiling, without sampler metadata.
_sampling = ContextVar("gemma4_screen_target", default=False)


def model_classes():
    return gemma4.model_classes() + gemma4_mtp.model_classes()


def eligible(runner, batch, grammar):
    """Only v0.35's plain bounded top-k path can discard the tail."""
    sampler = runner.sampler
    if (grammar is not None or runner.masked_token_ids is not None
            or runner.batch_sharder is not None or sampler is None
            or type(sampler).__name__ != "Sampler" or not batch.num_reqs
            or len(sampler.logits_processors) != 3 or sampler.trace_replay_state is not None
            or sampler.return_sampling_mask or runner.lora_config is not None
            or getattr(runner.model, "_suppress_token_ids", None)):
        return False
    idx = batch.idx_mapping_np
    state = sampler.sampling_states
    k = state.top_k.np[idx]
    temp = state.temperature.np[idx]
    # may_mask_logits includes top-k itself. Check pre-top-k processors separately.
    bias, penalties, bad_words = sampler.logits_processors
    thinking = sampler.thinking_budget_state
    return (not bias.use_logit_bias[idx].any()
            and not penalties.use_penalty[idx].any()
            and not bad_words.num_bad_words.np[idx].any()
            and not (thinking.enabled and thinking.use_thinking_budget[idx].any())
            and sampler.get_logprobs_dims(idx) is None
            and (state.min_p.np[idx] == 0).all()
            and ((k > 0) & (k <= K)).all()
            and ((temp > 0) & (temp <= 100)).all())


def transform(x, lp):
    if lp.soft_cap is not None:
        x.div_(lp.soft_cap).tanh_().mul_(lp.soft_cap)
    return x.mul_(lp.scale)


def refine(hidden, weight, lp, estimates, seed_values, limit=8192):
    """Rescore candidate rows. Only matches() can authorize sparse output."""
    if not torch.isfinite(estimates).all():
        return None
    if seed_values is None:
        # Overflow path. Proxy rankings alone cannot guarantee coverage.
        per_row = min(1024, limit // len(hidden), estimates.size(1))
        if per_row < K:
            return None
        cols = estimates.topk(per_row).indices.unique()
    else:
        # Expand the kernel raw top-k to cover possible ties after soft-capping.
        threshold = transform(seed_values, lp).amin(dim=1, keepdim=True)
        bound = transform(estimates.to(torch.bfloat16), lp)
        cols = (bound >= threshold).any(0).nonzero().flatten()
        if not K <= cols.numel() <= limit:
            return None
    scores = transform(F.linear(hidden, weight.index_select(0, cols)), lp)
    out = hidden.new_full(estimates.shape, -torch.inf)
    return out.index_copy_(1, cols, scores)


def matches(dense, sparse):
    """Compare the whole support including all ties, in original token order."""
    if not torch.isfinite(dense).all() or sparse.isnan().any():
        return False
    cutoff = dense.topk(K).values[:, -1:]
    return torch.equal(dense.masked_fill(dense < cutoff, -torch.inf),
                       sparse.masked_fill(sparse < cutoff, -torch.inf))


def screen(model, hidden):
    from exact_lm_head import ExactHeadWorkspace, int8_bound_pruned_forward, pack_int8_bounds

    lp = model.logits_processor
    weight = model.lm_head.weight[:lp.org_vocab_size]
    key = (weight.data_ptr(), weight.shape, weight.device)
    if getattr(model, "_screen_key", None) != key:
        model._packed_head = pack_int8_bounds(weight, chunk_rows=1024)
        model._head_workspace = ExactHeadWorkspace.allocate(
            *weight.shape, M_cap=MAX_ROWS, device=weight.device)
        model._screen_key = key
        logger.info("Gemma4 INT8 target screening active for %d rows", len(weight))
    ws = model._head_workspace
    values, _ = int8_bound_pruned_forward(
        hidden.contiguous(), weight, model._packed_head, k=K, workspace=ws)
    upper = ws.U_buf[:len(hidden)]
    if ws.any_overflow.item():
        # Remove the radius term to rank by the INT8 score. Loose bounds
        # alone favor rows with large quantization errors.
        proxy = upper - ws.h_norm_buf[:len(hidden), None] * model._packed_head.radius
        return refine(hidden, weight, lp, proxy, None)
    return refine(hidden, weight, lp, upper, values)


def patch_target(target, runner):
    if "_lossless_original" in vars(target):
        return
    original = target.compute_logits
    sample = runner.sample

    @wraps(sample)
    def sample_checked(self, hidden_states, input_batch, grammar_output):
        token = _sampling.set(eligible(self, input_batch, grammar_output))
        try:
            return sample(self, hidden_states, input_batch, grammar_output)
        finally:
            _sampling.reset(token)

    @wraps(original)
    def compute(self, hidden_states):
        h = hidden_states
        if (_sampling.get() and h.is_cuda and h.dtype == torch.bfloat16
                and h.ndim == 2 and 0 < len(h) <= MAX_ROWS and h.size(1) % 16 == 0
                and not torch.cuda.is_current_stream_capturing()):
            lp, head = self.logits_processor, self.lm_head
            if (head.tp_size == 1 and head.weight.dtype == h.dtype
                    and type(head.quant_method).__name__.startswith("Unquantized")
                    and lp.head_dtype in (None, h.dtype) and not lp.logits_as_input
                    and lp.scale > 0 and lp.org_vocab_size >= 8192
                    and (lp.soft_cap is None or lp.soft_cap > 0)):
                sparse = screen(self, h)
                if sparse is not None:
                    dense = original(self, h)
                    if matches(dense, sparse):
                        return sparse
                    if not getattr(self, "_warned_mismatch", False):
                        logger.warning("Gemma4 top-64 mismatch, using full logits")
                        self._warned_mismatch = True
                    return dense
        return original(self, h)

    target._lossless_original = original
    target.compute_logits = compute
    runner.sample = sample_checked


def install(path):
    if version("vllm").split("+")[0] != "0.35.0":
        raise RuntimeError("Gemma4 lossless requires vLLM 0.35.0")
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    try:
        import exact_lm_head  # noqa: F401
    except ImportError as exc:
        raise RuntimeError("Mount the exact-lm-head checkout as described in README.md") from exc

    target, draft = model_classes()
    patch_model_class(draft, path)
    patch_target(target, GPUModelRunner)
