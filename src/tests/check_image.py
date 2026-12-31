"""Exercise the installed plugin in a fresh vLLM process, without model weights."""
import os
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import torch

from vllm.plugins import load_general_plugins

from vocab_trim import select_mode
from vocab_trim.core import compute_logits_subset

installed = "v" + version("vllm").split("+")[0]
assert installed == os.environ["EXPECTED_VLLM_VERSION"], installed
for name in ("zh", "zh_en_99", "zh_en_999", "qwen4_mtp"):
    assert Path(f"/plugin/data/{name}.npy").stat().st_size > 0

mode = select_mode()
if mode and mode.NAME.startswith("gemma4"):
    from vllm.model_executor.models.gemma4_mtp import Gemma4MTP

    original_get_top_tokens = Gemma4MTP.get_top_tokens

if installed == "v0.22.0" and mode and mode.NAME.startswith("qwen4"):
    try:
        load_general_plugins()
    except RuntimeError as error:
        assert "0.22.0 lacks Qwen4" in str(error)
        print(mode.NAME, "rejected on v0.22.0 as expected")
        raise SystemExit(0)
    raise AssertionError("Qwen4 must fail on v0.22.0")

load_general_plugins()
if mode is None:
    assert not any(os.environ.get(k) for k in (
        "LMHEAD_VOCAB_SUBSET_PATH", "GEMMA4_MTP_SUBSET_PATH", "GEMMA4_SUBSET_PATH",
        "QWEN4_MTP_SUBSET_PATH", "QWEN4_SUBSET_PATH"
    ))
    print("Baseline mode OK")
else:
    expected = 98514 if mode.NAME.startswith("gemma4") else 111722
    if mode.NAME.startswith("gemma4"):
        from vllm.model_executor.models.gemma4 import Gemma4ForCausalLM

        assert Gemma4MTP.get_top_tokens is original_get_top_tokens
        target = Gemma4ForCausalLM.compute_logits is compute_logits_subset
        draft = Gemma4MTP.compute_logits is compute_logits_subset
        assert target == (mode.NAME != "gemma4_mtp")
        assert draft == (mode.NAME != "gemma4")

    for cls in mode.model_classes():
        assert cls.compute_logits is compute_logits_subset
        assert len(cls.vocab_subset_keep_ids) == expected
        # Exercise the replacement method without loading model weights.
        vocab = 262144 if mode.NAME.startswith("gemma4") else 248320
        weight = torch.randn(vocab, 8)
        states = torch.randn(2, 8)
        processor = SimpleNamespace(org_vocab_size=vocab, scale=1., soft_cap=None,
                                    logits_as_input=False)
        if installed != "v0.22.0":
            processor.head_dtype = None
        head = SimpleNamespace(weight=weight, tp_size=1,
                               quant_method=type("Unquantized", (), {})())
        model = SimpleNamespace(lm_head=head, logits_processor=processor,
                                vocab_subset_keep_ids=cls.vocab_subset_keep_ids)
        result = cls.compute_logits(model, states)
        idx = model.vocab_subset_idx
        torch.testing.assert_close(result[:, idx], (states @ weight.T)[:, idx])
        assert result.isneginf().sum() == 2 * (vocab - len(idx))
        if mode.NAME.startswith("gemma4") and cls is Gemma4MTP:
            # Suppressed tokens must stay masked even if present in the keep list.
            model._suppress_idx = result.argmax(dim=-1).unique()
            result.index_fill_(1, model._suppress_idx, -float("inf"))
            torch.testing.assert_close(cls.compute_logits(model, states, spec_step_idx=1), result)
            del model.vocab_subset_weight
            model.masked_embedding = object()
            try:
                cls.compute_logits(model, states)
            except RuntimeError as error:
                assert "use_ordered_embeddings" in str(error)
            else:
                raise AssertionError("ordered embeddings must be rejected")
        print(mode.NAME, cls.__name__, expected, "OK")
    if mode.NAME == "qwen4_mtp":
        from vllm.models.qwen4_exp.nvidia.model import Qwen4ExpForCausalLM

        assert Qwen4ExpForCausalLM.compute_logits is not compute_logits_subset
