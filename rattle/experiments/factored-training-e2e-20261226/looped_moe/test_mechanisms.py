import copy
from contextlib import nullcontext
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from mechanisms import (AttentionPattern, SharedLoopCore, StateDeltaRouter, beta_mix,
                        causal_window_mask, masked_attention)
from make_controls import controls
from rattle_beta import (CUBIN_SHA256, EMITTER_SHA256, QualifiedRattleBeta, _MixAutograd,
                         verify_emitter)


class MaskTests(unittest.TestCase):
    def test_global_is_causal_triangle(self):
        p = torch.arange(7)
        self.assertTrue(torch.equal(causal_window_mask(p, p), torch.ones(7, 7, dtype=torch.bool).tril()))

    def test_exact_1024_boundary_includes_current(self):
        p = torch.arange(1030)
        mask = causal_window_mask(p, p, window_size=1024)
        self.assertEqual(int(mask[1029].sum()), 1024)
        self.assertFalse(bool(mask[1029, 5]))
        self.assertTrue(bool(mask[1029, 6]))
        self.assertTrue(bool(mask[1029, 1029]))
        self.assertFalse(bool(mask.triu(1).any()))

    def test_one_token_window(self):
        p = torch.arange(9)
        self.assertTrue(torch.equal(causal_window_mask(p, p, window_size=1), torch.eye(9, dtype=torch.bool)))

    def test_window_larger_than_sequence_matches_global(self):
        p = torch.arange(11)
        self.assertTrue(torch.equal(causal_window_mask(p, p, window_size=1024), causal_window_mask(p, p)))

    def test_offset_decode_matches_prefill_suffix(self):
        p = torch.arange(2000, 2011)
        full = causal_window_mask(p, p, window_size=4)
        self.assertTrue(torch.equal(full[-3:], causal_window_mask(p[-3:], p, window_size=4)))

    def test_packed_documents_do_not_leak(self):
        p = torch.arange(7)
        doc = torch.tensor([10, 10, 10, 11, 11, 12, 12])
        actual = causal_window_mask(p, p, query_documents=doc, key_documents=doc)
        expected = torch.tensor([[j <= i and doc[i] == doc[j] for j in range(7)] for i in range(7)])
        self.assertTrue(torch.equal(actual, expected))

    def test_pattern_three_local_one_global(self):
        p = AttentionPattern(1024)
        self.assertEqual([p.layer_window(i) for i in range(8)], [1024, 1024, 1024, None] * 2)
        self.assertEqual([AttentionPattern(1024, 4, 0).layer_window(i) for i in range(4)], [None, 1024, 1024, 1024])

    def test_invalid_positions_mask_and_pattern(self):
        p = torch.arange(3)
        cases = [lambda: causal_window_mask(p, p, window_size=0),
                 lambda: causal_window_mask(torch.tensor([2, 1]), p),
                 lambda: causal_window_mask(torch.tensor([-1]), p),
                 lambda: causal_window_mask(torch.tensor([0.0]), p),
                 lambda: causal_window_mask(torch.tensor([0]), torch.tensor([1])),
                 lambda: causal_window_mask(p, p, query_documents=p),
                 lambda: AttentionPattern(1024, 4, 4), lambda: AttentionPattern(True)]
        for case in cases:
            with self.subTest(case=case), self.assertRaises(ValueError): case()

    def test_attention_against_independent_row_oracle_and_gradient(self):
        torch.manual_seed(417)
        q, k, v = [torch.randn(5, 3, dtype=torch.double, requires_grad=True) for _ in range(3)]
        p = torch.arange(5)
        mask = causal_window_mask(p, p, window_size=2)
        actual = masked_attention(q, k, v, mask)
        expected = torch.stack([((q[i] @ k[mask[i]].T / (3 ** .5)).softmax(-1)[:, None] * v[mask[i]]).sum(0) for i in range(5)])
        torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
        self.assertTrue(torch.autograd.gradcheck(lambda a, b, c: masked_attention(a, b, c, mask), (q, k, v)))

    def test_gradient_excludes_future_window_and_other_documents(self):
        torch.manual_seed(991)
        q, k, v = [torch.randn(6, 2, dtype=torch.double, requires_grad=True) for _ in range(3)]
        p = torch.arange(6)
        docs = torch.tensor([0, 0, 0, 1, 1, 1])
        mask = causal_window_mask(p, p, window_size=2, query_documents=docs, key_documents=docs)
        out = masked_attention(q, k, v, mask)
        out[3].sum().backward()
        self.assertEqual(int(torch.count_nonzero(k.grad[~mask[3]])), 0)
        self.assertEqual(int(torch.count_nonzero(v.grad[~mask[3]])), 0)
        self.assertGreater(int(torch.count_nonzero(v.grad[mask[3]])), 0)


class MixTests(unittest.TestCase):
    def test_beta_formula_endpoints_and_no_mutation(self):
        x = torch.tensor([2., -4., 10.], dtype=torch.double)
        z = torch.tensor([6., 8., -2.], dtype=torch.double)
        xc, zc = x.clone(), z.clone()
        torch.testing.assert_close(beta_mix(x, z), torch.tensor([3., -1., 7.], dtype=torch.double))
        self.assertTrue(torch.equal(beta_mix(x, z, 0), x))
        self.assertTrue(torch.equal(beta_mix(x, z, 1), z))
        self.assertTrue(torch.equal(x, xc) and torch.equal(z, zc))

    def test_beta_gradcheck_gradgrad_and_alias(self):
        x = torch.randn(2, 3, dtype=torch.double, requires_grad=True)
        z = torch.randn(2, 3, dtype=torch.double, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(lambda a, b: beta_mix(a, b, .25), (x, z)))
        self.assertTrue(torch.autograd.gradgradcheck(lambda a, b: beta_mix(a, b, .25), (x, z)))
        beta_mix(x, x, .25).sum().backward()
        torch.testing.assert_close(x.grad, torch.ones_like(x))

    def test_fp32_matches_separate_rounding_numpy(self):
        rng = np.random.default_rng(20261226)
        x, z = [(rng.normal(size=129) * 100).astype(np.float32) for _ in range(2)]
        expected = np.float32(np.float32(x * np.float32(.75)) + np.float32(z * np.float32(.25)))
        actual = beta_mix(torch.from_numpy(x), torch.from_numpy(z), .25).numpy()
        self.assertTrue(np.array_equal(actual.view(np.uint32), expected.view(np.uint32)))

    def test_reject_invalid_beta_and_state(self):
        x = torch.ones(2)
        for beta in (-.1, 1.1, float("nan"), float("inf"), True, torch.tensor(.25)):
            with self.subTest(beta=beta), self.assertRaises(ValueError): beta_mix(x, x, beta)
        with self.assertRaises(ValueError): beta_mix(x, torch.ones(3))
        with self.assertRaises(ValueError): beta_mix(x, x.double())
        with self.assertRaises(ValueError): beta_mix(torch.ones(2, dtype=torch.int64), torch.ones(2, dtype=torch.int64))

    def test_native_autograd_bridge_with_reference_forward(self):
        # No physical GPU execution: test the new backward contract independently.
        backend = SimpleNamespace(forward_tensor=lambda x, z, b: x * (1 - b) + z * b)
        x, z = [torch.randn(2, 3, dtype=torch.double, requires_grad=True) for _ in range(2)]
        fn = lambda a, b: _MixAutograd.apply(a, b, .25, backend)
        self.assertTrue(torch.autograd.gradcheck(fn, (x, z)))
        self.assertTrue(torch.autograd.gradgradcheck(fn, (x, z)))
        fn(x, z).sum().backward()
        torch.testing.assert_close(x.grad, torch.full_like(x, .75))
        torch.testing.assert_close(z.grad, torch.full_like(z, .25))

    def test_native_strict_receipt_and_cpu_rejection(self):
        with self.assertRaises(ValueError): QualifiedRattleBeta(SimpleNamespace(hashes={"4": "rejected"}, receipt={}))
        driver = SimpleNamespace(hashes={"4": CUBIN_SHA256}, receipt={"emitter_sha256": EMITTER_SHA256})
        with self.assertRaises(ValueError): QualifiedRattleBeta(driver)
        with patch("torch.cuda.device", return_value=nullcontext()) as device_scope:
            backend = QualifiedRattleBeta.from_driver_factory(lambda: driver, device_index=0)
        device_scope.assert_called_once_with(0)
        self.assertEqual(backend.device_index, 0)
        with self.assertRaises(ValueError): beta_mix(torch.ones(2), torch.ones(2), backend=backend)

    def test_emitter_hash_rejects_unqualified_file_before_execution(self):
        with self.assertRaises(ValueError): verify_emitter(Path(__file__))


class RouterTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(417)
        self.router = StateDeltaRouter(3, 4, dtype=torch.double)
        with torch.no_grad(): self.router.delta.weight.copy_(torch.randn(4, 3, dtype=torch.double))

    def test_equation_and_first_pass_zero_delta(self):
        x, prev = [torch.randn(2, 3, dtype=torch.double) for _ in range(2)]
        torch.testing.assert_close(self.router(x, prev), x @ self.router.state.weight.T + (x - prev) @ self.router.delta.weight.T)
        torch.testing.assert_close(self.router(x), x @ self.router.state.weight.T)

    def test_state_previous_and_parameter_gradients(self):
        x, prev = [torch.randn(2, 3, dtype=torch.double, requires_grad=True) for _ in range(2)]
        self.assertTrue(torch.autograd.gradcheck(self.router, (x, prev)))
        w, d = self.router.state.weight, self.router.delta.weight
        self.assertTrue(torch.autograd.gradcheck(lambda a, b: x @ a.T + (x - prev) @ b.T, (w, d)))
        self.router(x, prev).sum().backward()
        torch.testing.assert_close(x.grad, (w + d).sum(0).expand_as(x))
        torch.testing.assert_close(prev.grad, -d.sum(0).expand_as(prev))
        torch.testing.assert_close(d.grad, (x - prev).sum(0).expand_as(d))

    def test_detach_is_explicit_ablation(self):
        self.router.detach_previous = True
        x, prev = [torch.randn(2, 3, dtype=torch.double, requires_grad=True) for _ in range(2)]
        self.router(x, prev).sum().backward()
        self.assertIsNone(prev.grad)
        self.assertIsNotNone(x.grad)

    def test_matched_state_initialization_and_parameter_difference(self):
        a = StateDeltaRouter(3, 4, use_delta=False, dtype=torch.double)
        b = StateDeltaRouter(3, 4, use_delta=True, dtype=torch.double)
        b.state.load_state_dict(a.state.state_dict())
        x, prev = [torch.randn(2, 3, dtype=torch.double) for _ in range(2)]
        self.assertTrue(torch.equal(a(x, prev), b(x, prev)))
        self.assertEqual(sum(p.numel() for p in b.parameters()) - sum(p.numel() for p in a.parameters()), 12)

    def test_topk_weights_and_invalid_schedule(self):
        x = torch.randn(2, 3, dtype=torch.double)
        indices, weights = self.router.select(x, None, 2)
        self.assertEqual(indices.shape, (2, 2))
        torch.testing.assert_close(weights.sum(-1), torch.ones(2, dtype=torch.double))
        self.assertTrue(bool((weights > 0).all()))
        self.assertEqual(int((indices[:, 0] == indices[:, 1]).sum()), 0)
        for k in (0, 5, True):
            with self.assertRaises(ValueError): self.router.select(x, None, k)


class TinyBlock(nn.Module):
    """Test-only small attention/routed/shared-expert block; no quality claim."""
    def __init__(self, delta=True):
        super().__init__()
        self.router = StateDeltaRouter(4, 4, use_delta=delta, dtype=torch.double)
        self.experts = nn.ModuleList([nn.Linear(4, 4, bias=False, dtype=torch.double) for _ in range(4)])
        self.shared = nn.Linear(4, 4, bias=False, dtype=torch.double)

    def forward(self, x, *, previous_state, attention_mask, top_k):
        indices, weights = self.router.select(x, previous_state, top_k)
        all_values = torch.stack([torch.tanh(expert(x)) for expert in self.experts], dim=-2)
        selected = torch.gather(all_values, -2, indices[..., None].expand(*indices.shape, 4))
        routed = (selected * weights[..., None]).sum(-2)
        attended = masked_attention(x, x, x, attention_mask)
        return x + .1 * (attended + routed + torch.tanh(self.shared(x)))


class LoopTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(991)
        self.core = SharedLoopCore([TinyBlock(), TinyBlock()], pattern=AttentionPattern(2), beta=.25)

    def test_unrolling_uses_same_parameters_for_1_2_4_passes(self):
        ids = tuple(id(p) for p in self.core.parameters())
        count = sum(p.numel() for p in self.core.parameters())
        x = torch.randn(3, 4, dtype=torch.double)
        for passes in (1, 2, 4):
            out = self.core(x, passes=passes)
            self.assertTrue(bool(torch.isfinite(out).all()))
            self.assertEqual(ids, tuple(id(p) for p in self.core.parameters()))
            self.assertEqual(count, sum(p.numel() for p in self.core.parameters()))

    def test_matches_manual_two_pass_unroll(self):
        x = torch.randn(3, 4, dtype=torch.double)
        p = torch.arange(3)
        m = causal_window_mask(p, p, window_size=2)
        first0 = self.core.blocks[0](x, previous_state=None, attention_mask=m, top_k=2)
        first1 = self.core.blocks[1](first0, previous_state=None, attention_mask=m, top_k=2)
        mixed = first1 * .75 + x * .25
        second0 = self.core.blocks[0](mixed, previous_state=x, attention_mask=m, top_k=2)
        expected = self.core.blocks[1](second0, previous_state=first0, attention_mask=m, top_k=2)
        torch.testing.assert_close(self.core(x, passes=2), expected)

    def test_first_pass_beta_controls_are_identical(self):
        other = copy.deepcopy(self.core)
        other.beta = 0.0
        x = torch.randn(3, 4, dtype=torch.double)
        self.assertTrue(torch.equal(self.core(x, passes=1), other(x, passes=1)))

    def test_reentrant_call_does_not_reuse_previous_request_state(self):
        x, other = [torch.randn(3, 4, dtype=torch.double) for _ in range(2)]
        before = self.core(x, passes=4)
        self.core(other, passes=2)
        self.assertTrue(torch.equal(before, self.core(x, passes=4)))
        self.assertFalse(any("previous" in name for name in self.core.state_dict()))

    def test_input_mutation_keeps_fixed_preloop_and_previous_value(self):
        class InplaceBlock(nn.Module):
            def __init__(self):
                super().__init__()
                self.previous_values = []
            def forward(self, x, *, previous_state, **kwargs):
                self.previous_values.append(None if previous_state is None else previous_state.detach().clone())
                return x.add_(1)
        block = InplaceBlock()
        core = SharedLoopCore([block], beta=.25)
        x = torch.ones(1, 1, dtype=torch.double, requires_grad=True)
        out = core(x, passes=2)
        self.assertEqual(out.item(), 2.75)
        self.assertEqual(x.item(), 1.0)
        self.assertIsNone(block.previous_values[0])
        self.assertEqual(block.previous_values[1].item(), 1.0)
        out.sum().backward()
        self.assertEqual(x.grad.item(), 1.0)

    def test_previous_argument_mutation_cannot_modify_fixed_input(self):
        class MutatesHistory(nn.Module):
            def forward(self, x, *, previous_state, **kwargs):
                if previous_state is not None:
                    previous_state.add_(1000)
                return x + 1
        x = torch.ones(1, 1, dtype=torch.double)
        core = SharedLoopCore([MutatesHistory()], beta=.25)
        self.assertEqual(core(x, passes=4).item(), 3.734375)
        self.assertEqual(x.item(), 1.0)

    def test_inplace_next_block_does_not_mutate_saved_autograd_output(self):
        class TanhBlock(nn.Module):
            def forward(self, x, **kwargs): return x.tanh()
        class AddInplace(nn.Module):
            def forward(self, x, **kwargs): return x.add_(1)
        core = SharedLoopCore([TanhBlock(), AddInplace()], beta=.25)
        x = torch.tensor([[.2, -.3]], dtype=torch.double, requires_grad=True)
        out = core(x, passes=2)
        expected = ((x.tanh() + 1) * .75 + x * .25).tanh() + 1
        torch.testing.assert_close(out, expected)
        actual_grad, = torch.autograd.grad(out.sum(), x)
        expected_grad, = torch.autograd.grad(expected.sum(), x)
        torch.testing.assert_close(actual_grad, expected_grad)

    def test_end_to_end_input_and_parameter_gradients(self):
        x = (torch.randn(2, 4, dtype=torch.double) * .1).requires_grad_()
        self.assertTrue(torch.autograd.gradcheck(lambda a: self.core(a, passes=2), (x,)))
        out = self.core(x, passes=4, top_k=[1, 2, 4, 2])
        out.square().mean().backward()
        self.assertTrue(bool(torch.isfinite(x.grad).all()))
        for name, value in self.core.named_parameters():
            self.assertIsNotNone(value.grad, name)
            self.assertTrue(bool(torch.isfinite(value.grad).all()), name)
        self.assertGreater(float(self.core.blocks[0].router.delta.weight.grad.abs().sum()), 0.0)

    def test_invalid_pass_or_expert_schedules(self):
        x = torch.randn(3, 4, dtype=torch.double)
        for args in ({"passes": 0}, {"passes": True}, {"passes": 2, "top_k": [2]},
                     {"passes": 1, "top_k": 5}, {"passes": 2, "top_k": [1, False]}):
            with self.assertRaises(ValueError): self.core(x, **args)

    def test_full_factorial_and_one_factor_pairs(self):
        c = controls()
        self.assertEqual(len(c["arms"]), 8)
        self.assertEqual(len(c["one_factor_pairs"]), 12)
        by_name = {a["name"]: a["mechanisms"] for a in c["arms"]}
        self.assertEqual(len(by_name), 8)
        for edge in c["one_factor_pairs"]:
            a, b = by_name[edge["left"]], by_name[edge["right"]]
            self.assertEqual([k for k in a if a[k] != b[k]], [edge["changed"]])
        self.assertEqual(c, json.loads(Path(__file__).with_name("matched_controls.json").read_text()))

    def test_all_eight_configs_execute_same_small_control(self):
        base = copy.deepcopy(self.core.state_dict())
        x = torch.randn(3, 4, dtype=torch.double)
        for config in controls()["arms"]:
            m = config["mechanisms"]
            core = SharedLoopCore([TinyBlock(m["use_delta"]), TinyBlock(m["use_delta"])],
                                  beta=m["beta"], pattern=AttentionPattern(m["window_size"], 4, 3))
            compatible = {k: v for k, v in base.items() if k in core.state_dict()}
            core.load_state_dict(compatible)
            for profile in controls()["profiles"].values():
                self.assertTrue(bool(torch.isfinite(core(x, passes=len(profile), top_k=profile)).all()))


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
