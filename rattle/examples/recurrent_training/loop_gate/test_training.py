#!/usr/bin/env python3
# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""Optional CPU tests for the PyTorch operations, distinct from the Rattle verdict."""
import itertools
import math
import unittest
import torch
from gate_math import release, selected_pressure, trained
from training import channel_logits, mix, multi_exit_loss, project_after_step_, recurrent_exits


class TrainingTests(unittest.TestCase):
    def test_channel_initialisation_and_gradient(self):
        x = torch.zeros((2, 3, 4))
        proposal = torch.tensor([1., 0., -1., .5]).expand_as(x)
        logits = torch.tensor([math.atanh(.06), math.atanh(.65)])
        channels = channel_logits(logits, 4)
        for s in (0, 1):
            torch.testing.assert_close(mix(x, proposal, logits[s]), mix(x, proposal, channels[s]))
        mix(x, proposal, channels[0]).sum().backward()
        want = (1 - .06 ** 2) * proposal.sum((0, 1))
        torch.testing.assert_close(channels.grad[0], want)
        self.assertTrue(bool((channels.grad[1] == 0).all()))
        self.assertNotEqual(channels.grad[0, 0].item(), channels.grad[0, 1].item())
        with self.assertRaises(ValueError):
            mix(x, proposal, channels)

    def test_bf16_state_and_float_master(self):
        x = torch.ones(6, dtype=torch.bfloat16)
        y = torch.full_like(x, 1.5)
        theta = channel_logits(torch.tensor([math.atanh(.06)]), x.numel())
        out = mix(x, y, theta[0])
        self.assertEqual(out.dtype, torch.bfloat16)
        out.sum().backward()
        self.assertEqual(theta.grad.dtype, torch.float32)
        self.assertTrue(bool((theta.grad > 0).all()))

    def test_repair_both_bounds_and_unvisited_slots(self):
        for active, below, inward, opposing in itertools.product((False, True), repeat=4):
            current = torch.tensor([math.atanh(.05 if below else .06)])
            grad = torch.tensor([-1. if inward else 1.])
            moment = torch.tensor([.2 if opposing else -.2])
            flags = torch.tensor([active])
            saved = moment.clone()
            low, high, clear = project_after_step_(current, moment, grad, flags)
            self.assertEqual(low.item(), below)
            self.assertFalse(high.item())
            expected = release(active, True, below, inward, opposing)
            self.assertEqual(clear.item(), expected)
            self.assertEqual(moment.item(), 0. if expected else saved.item())
        current = torch.tensor([[1., 1.], [-.1, -.1]])
        moment = torch.tensor([[-.1, -.2], [.2, .1]])
        grad = torch.tensor([[.5, -.5], [-.5, -.5]])
        _, _, clear = project_after_step_(current, moment, grad, torch.tensor([True, False]))
        self.assertEqual(clear.tolist(), [[True, False], [False, False]])
        torch.testing.assert_close(current.tanh(), torch.tensor([[.65, .65], [.06, .06]]))

    def test_validation_precedes_mutation(self):
        x = torch.tensor([-.2, 1.])
        original = x.clone()
        moment = torch.tensor([1., -.5])
        active = torch.tensor([True, False])
        for grad in [x, torch.ones(3), torch.tensor([0., float('nan')]), moment]:
            with self.assertRaises(ValueError):
                project_after_step_(x, moment, grad, active)
            torch.testing.assert_close(x, original)
            torch.testing.assert_close(moment, torch.tensor([1., -.5]))
        with self.assertRaises(ValueError):
            project_after_step_(x, moment, torch.ones(2), active, lower=.7, upper=.6)

    def test_selection_can_change_direction(self):
        # At zero, the first penalty is inactive and the second active.
        g = torch.tensor(0., requires_grad=True)
        loss = torch.stack((1. - 6. * g, 2. + 5. * g))
        reference = torch.tensor([1.2, 1.5])
        hinge = torch.relu(loss - reference + .03)
        token_loss = (loss + .55 * hinge).sum()
        seq_loss = loss.sum() + .55 * torch.relu((loss - reference + .03).sum())
        for objective, want in [(loss.sum(), -1.), (token_loss, 1.75), (seq_loss, -1.55)]:
            got, = torch.autograd.grad(objective, g, retain_graph=True)
            self.assertAlmostEqual(got.item(), want, places=5)
        self.assertTrue(selected_pressure([-6, 5], [False, True], 550)["reversed"])

    def test_order_and_backward_window(self):
        theta = torch.tensor([.06, .1, .19, .28, .42]).atanh().requires_grad_()
        for k, w in itertools.product(range(1, 7), (0, 1, 2, 6)):
            x = torch.zeros(4, requires_grad=True)
            wanted = x.detach()
            calls = []

            def block(state, slot):
                calls.append(slot)
                return torch.full_like(state, slot + 1.)

            for depth, h in recurrent_exits(x, theta, k, block, window=w):
                self.assertTrue(torch.is_grad_enabled())
                if depth > 1:
                    slot = depth - 2
                    wanted = wanted + theta[slot].detach().tanh() * (slot + 1. - wanted)
                torch.testing.assert_close(h, wanted)
            self.assertEqual(calls, list(range(k - 1)))
            if k > 1:
                grad, = torch.autograd.grad(h.sum(), theta)
                self.assertEqual((grad != 0).tolist(), [trained(i, k, w) for i in range(5)])
        with torch.no_grad():
            self.assertFalse(list(recurrent_exits(x, theta, 6, block))[-1][1].requires_grad)
        with self.assertRaises(ValueError):
            list(recurrent_exits(x, theta, 7, block))

    def test_multi_exit_mask(self):
        z = torch.tensor([[[2., 4., float("nan")]], [[1., 5., 7.]]], requires_grad=True)
        w = torch.tensor([1., 3.])
        t = torch.tensor([[1., 2., 0.]])
        ans = multi_exit_loss(z, w, t)
        ans.backward()
        self.assertAlmostEqual(ans.item(), 43. / 12., places=5)
        torch.testing.assert_close(z.grad, torch.tensor([[[1., 2., 0.]], [[3., 6., 0.]]]) / 12.)
        for bad in (torch.zeros_like(t), -t, torch.ones_like(t), torch.full_like(t, float("nan"))):
            with self.assertRaises(ValueError):
                multi_exit_loss(z, w, bad)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
