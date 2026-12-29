"""Exercise the installed plugin in a fresh vLLM process, without model weights."""
import os
from importlib.metadata import version
from pathlib import Path

from vllm.plugins import load_general_plugins

from vocab_trim import select_mode
from vocab_trim.core import compute_logits_subset

assert version("vllm").split("+")[0] == "0.35.0"
for name in ("zh", "zh_en_99", "zh_en_999", "qwen4_mtp"):
    assert Path(f"/plugin/data/{name}.npy").stat().st_size > 0

load_general_plugins()
mode = select_mode()
if mode is None:
    assert not any(os.environ.get(k) for k in (
        "LMHEAD_VOCAB_SUBSET_PATH", "QWEN4_MTP_SUBSET_PATH", "QWEN4_SUBSET_PATH"
    ))
    print("Baseline mode OK")
else:
    expected = 98514 if mode.NAME == "gemma4" else 111722
    for cls in mode.model_classes():
        assert cls.compute_logits is compute_logits_subset
        assert len(cls.vocab_subset_keep_ids) == expected
        print(mode.NAME, cls.__name__, expected, "OK")
    if mode.NAME == "qwen4_mtp":
        from vllm.models.qwen4_exp.nvidia.model import Qwen4ExpForCausalLM

        assert Qwen4ExpForCausalLM.compute_logits is not compute_logits_subset
