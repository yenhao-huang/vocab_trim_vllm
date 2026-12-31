"""Run with python3 src/tests/test_gemma4_lossless.py. CUDA test needs exact-lm-head."""
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plugin import select_mode
from plugin.modes import gemma4_target_mtp_lossless as mode


def runner_fixture():
    idx = np.array([0, 1])
    batch = NS(idx_mapping_np=idx, num_reqs=2)
    flags = np.zeros(2, dtype=bool)
    states = NS(top_k=NS(np=np.array([64, 20])), min_p=NS(np=np.zeros(2)),
                temperature=NS(np=np.array([0.7, 1.0])))
    sampler = type("Sampler", (), {})()
    sampler.sampling_states = states
    sampler.logits_processors = [NS(use_logit_bias=flags.copy()), NS(use_penalty=flags.copy()),
                                 NS(num_bad_words=NS(np=flags.copy()))]
    sampler.thinking_budget_state = NS(enabled=False)
    sampler.trace_replay_state = None
    sampler.return_sampling_mask = False
    sampler.get_logprobs_dims = lambda i: None
    return NS(sampler=sampler, masked_token_ids=None, batch_sharder=None,
              lora_config=None, model=NS()), batch


class TestLossless(unittest.TestCase):
    def test_mode(self):
        with patch.dict(os.environ, {mode.ENV_VAR: "keep.npy"}, clear=True):
            self.assertIs(select_mode(), mode)
            os.environ["GEMMA4_SUBSET_PATH"] = "other.npy"
            with self.assertRaises(RuntimeError):
                select_mode()

    def test_request_guards(self):
        runner, batch = runner_fixture()
        self.assertTrue(mode.eligible(runner, batch, None))
        self.assertFalse(mode.eligible(runner, batch, object()))
        s = runner.sampler
        s.sampling_states.top_k.np[1] = 65
        self.assertFalse(mode.eligible(runner, batch, None))
        s.sampling_states.top_k.np[1] = 64
        s.logits_processors[1].use_penalty[0] = True
        self.assertFalse(mode.eligible(runner, batch, None))
        s.logits_processors[1].use_penalty[0] = False
        s.get_logprobs_dims = lambda i: (1, 0)
        self.assertFalse(mode.eligible(runner, batch, None))

    def test_ties_after_softcap_and_overflow(self):
        lp = NS(scale=1., soft_cap=30.)
        h = torch.ones(1, 1, dtype=torch.bfloat16)
        w = torch.zeros(128, 1, dtype=h.dtype)
        w[:64] = 200
        w[-1] = 150  # Different raw score, same BF16 score after soft cap.
        values = w[:64].T
        upper = w.T.float()
        dense = mode.transform(h @ w.T, lp)
        sparse = mode.refine(h, w, lp, upper, values.clone())
        self.assertEqual(sparse.isfinite().sum(), 65)
        self.assertTrue(mode.matches(dense, sparse))
        sparse[0, -1] = -torch.inf
        self.assertFalse(mode.matches(dense, sparse))
        self.assertIsNone(mode.refine(h, w, lp, upper, values.clone(), limit=64))

    def test_proxy_must_be_verified(self):
        lp = NS(scale=1., soft_cap=None)
        h = torch.ones(1, 1, dtype=torch.bfloat16)
        w = torch.zeros(2048, 1, dtype=h.dtype)
        w[:64] = 2
        proxy = w.T.float()
        self.assertTrue(mode.matches(w.T, mode.refine(h, w, lp, proxy, None)))
        proxy[0, 0] = -1
        self.assertFalse(mode.matches(w.T, mode.refine(h, w, lp, proxy, None)))
        proxy[0, 0] = torch.nan
        self.assertIsNone(mode.refine(h, w, lp, proxy, None))

    def test_context_and_repeat_registration(self):
        class Target:
            def compute_logits(self, hidden_states):
                return hidden_states

        class Runner:
            def sample(self, hidden_states, input_batch, grammar_output):
                assert mode._sampling.get()
                raise ValueError("test")

        mode.patch_target(Target, Runner)
        fn = Runner.sample
        mode.patch_target(Target, Runner)
        self.assertIs(fn, Runner.sample)
        runner, batch = runner_fixture()
        with self.assertRaises(ValueError):
            Runner.sample(runner, None, batch, None)
        self.assertFalse(mode._sampling.get())
        self.assertEqual(Target().compute_logits(1), 1)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_verified_dispatch(self):
        class Target:
            def compute_logits(self, hidden_states):
                return dense

        class Runner:
            def sample(self, hidden_states, input_batch, grammar_output):
                return self.model.compute_logits(hidden_states)

        mode.patch_target(Target, Runner)
        runner, batch = runner_fixture()
        runner.model = Target()
        h = torch.zeros(2, 16, device="cuda", dtype=torch.bfloat16)
        dense = h.new_zeros((2, 8192))
        dense[:, :64] = 1
        runner.model.lm_head = NS(weight=h, tp_size=1,
                                  quant_method=type("Unquantized", (), {})())
        runner.model.logits_processor = NS(head_dtype=None, logits_as_input=False,
                                           scale=1., soft_cap=None, org_vocab_size=8192)
        sparse = dense.masked_fill(dense == 0, -torch.inf)
        with patch.object(mode, "screen", return_value=sparse) as screen:
            self.assertIs(Runner.sample(runner, h, batch, None), sparse)
            sparse[1, 62] = 0.5
            self.assertIs(Runner.sample(runner, h, batch, None), dense)
            screen.return_value = None
            self.assertIs(Runner.sample(runner, h, batch, None), dense)
            self.assertIs(Runner.sample(runner, h, batch, object()), dense)
            self.assertEqual(screen.call_count, 3)

    @unittest.skipUnless(torch.cuda.is_available() and os.getenv("TEST_INT8_HEAD"),
                         "requires CUDA and the optional exact-lm-head checkout")
    def test_int8_kernel(self):
        torch.manual_seed(42)
        w = torch.randn(16384, 256, device="cuda", dtype=torch.bfloat16)
        lp = NS(scale=1., soft_cap=30., org_vocab_size=len(w))
        model = NS(lm_head=NS(weight=w), logits_processor=lp)
        for n in (1, 5):
            h = torch.randn(n, w.size(1), device=w.device, dtype=w.dtype) / 16
            dense = mode.transform(h @ w.T, lp)
            sparse = mode.screen(model, h)
            self.assertIsNotNone(sparse)
            self.assertTrue(mode.matches(dense, sparse))


if __name__ == "__main__":
    unittest.main()
