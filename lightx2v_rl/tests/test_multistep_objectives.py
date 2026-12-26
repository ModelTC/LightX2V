"""Regression checks for the multi-step replay and reward objectives."""

import unittest
from unittest.mock import AsyncMock, patch

import torch

from lightx2v_rl.algorithms.multistep.objectives import (
    Transition,
    art_loss,
    covariance_guidance,
    dpmpp_step,
    nft_loss,
    policy_loss,
    replay_steps,
    reverse_transition,
)
from lightx2v_rl.training.image_common import score_training_group
from lightx2v_rl.training.qwen_image_2512 import dance_multireward_advantages


class MultiStepObjectivesTest(unittest.TestCase):
    def test_dance_fuses_scores_after_per_reward_normalization(self):
        local_scores = [{"hps": 0.0, "pick": 10.0}, {"hps": 2.0, "pick": 4.0}]
        weights = {"hps": 1.0, "pick": 0.5}
        expected_group = 1 / (1 + 1e-4) - 0.5 * 3 / (3 + 1e-4)
        with patch("lightx2v_rl.training.qwen_image_2512.dist.is_initialized", return_value=False):
            group = dance_multireward_advantages(local_scores, weights, "group", "cpu")
        torch.testing.assert_close(group, torch.tensor([-expected_group, expected_group]))

        def gather(shards, values):
            shards[0].copy_(values)
            shards[1].copy_(torch.tensor([[0.0, 9.0], [8.0, 7.0]]))

        with (
            patch("lightx2v_rl.training.qwen_image_2512.dist.is_initialized", return_value=True),
            patch("lightx2v_rl.training.qwen_image_2512.dist.get_rank", return_value=0),
            patch("lightx2v_rl.training.qwen_image_2512.dist.get_world_size", return_value=2),
            patch("lightx2v_rl.training.qwen_image_2512.dist.all_gather", side_effect=gather),
        ):
            maximum = dance_multireward_advantages(local_scores, weights, "max_group_std", "cpu")
        expected_max = 1 / (4 + 1e-4) - 0.5 * 3 / (3 + 1e-4)
        torch.testing.assert_close(maximum, torch.tensor([-expected_max, expected_max]))
        self.assertTrue(group[1] > 0 and maximum[1] < 0)

    def test_score_training_group_can_return_unweighted_components(self):
        result = {"score": 1.5, "hps_calibrated": 1.0, "pickscore_raw": 2.0}
        with patch("lightx2v_rl.training.image_common.compute_score", new=AsyncMock(return_value=result)):
            self.assertEqual(score_training_group([object()], "prompt", {}, return_components=True), [result])
            self.assertEqual(score_training_group([object()], "prompt", {}), [1.5])

    def test_likelihood_replay_matches_all_sampled_kernels(self):
        state = torch.tensor([[2.0, -1.0]])
        velocity = torch.tensor([[0.1, 0.3]], requires_grad=True)
        for kind in ("sde", "cps", "dance"):
            with self.subTest(kind=kind):
                transition = reverse_transition(state, velocity, 1.0, 0.8, kind, 0.7, 0.8)
                observed = transition.mean.detach() + transition.std * torch.tensor([[0.2, -0.3]])
                old_log_prob = transition.log_prob(observed).detach()
                loss = policy_loss(transition, observed, old_log_prob, None, torch.tensor(1.0), clip=0.1)
                torch.testing.assert_close(loss, torch.tensor(-1.0))
                (gradient,) = torch.autograd.grad(loss, velocity)
                self.assertTrue(gradient.isfinite().all())
                self.assertGreater(gradient.abs().sum().item(), 0.0)

    def test_cps_window_excludes_deterministic_terminal_step(self):
        generator = torch.Generator().manual_seed(42)
        for _ in range(10):
            steps = replay_steps("cps", 8, 3, generator)
            self.assertEqual(steps, tuple(range(steps[0], steps[0] + 3)))
            self.assertLess(steps[-1], 7)

    def test_dppo_masks_outward_change_and_keeps_inward_change(self):
        observed = torch.tensor([[1.0]])
        old_mean = torch.tensor([[0.0]])
        old_log_prob = Transition(old_mean, 1.0, True).log_prob(observed)
        current = Transition(torch.tensor([[0.5]], requires_grad=True), 1.0, True)
        outward = policy_loss(current, observed, old_log_prob, old_mean, torch.tensor(1.0), clip=0.1, kl_threshold=1e-5)
        inward = policy_loss(current, observed, old_log_prob, old_mean, torch.tensor(-1.0), clip=0.1, kl_threshold=1e-5)
        self.assertEqual(outward.item(), 0.0)
        self.assertGreater(inward.item(), 1.0)

    def test_art_guides_qwen_velocity_toward_the_preferred_endpoint(self):
        endpoints = torch.tensor([[[1.0]], [[3.0]]])
        guidance = covariance_guidance(endpoints, torch.tensor([0.0, 1.0]))
        ties = covariance_guidance(endpoints, torch.tensor([1.0, 1.0]))
        torch.testing.assert_close(guidance, torch.ones_like(guidance))
        torch.testing.assert_close(ties, torch.zeros_like(ties))

        current = torch.zeros_like(guidance, requires_grad=True)
        old = torch.zeros_like(guidance)
        loss = art_loss(current, old, guidance, 0.7, 0.6, noise=0.8, threshold=1e-5)
        (gradient,) = torch.autograd.grad(loss, current)
        self.assertGreater(gradient.item(), 0)
        outward = art_loss(current - 0.5, old, guidance, 0.7, 0.6, noise=0.8, threshold=1e-5)
        corrective = art_loss(current - 2.0, old, guidance, 0.7, 0.6, noise=0.8, threshold=1e-5)
        self.assertEqual(outward.item(), 0.0)
        self.assertGreater(corrective.item(), 0.0)

    def test_nft_mirror_cancels_at_neutral_reward(self):
        old = torch.tensor([[0.5]])
        current = old.clone().requires_grad_()
        endpoint, state = torch.tensor([[1.0]]), torch.tensor([[2.0]])
        neutral = nft_loss(current, old, endpoint, state, 0.8, torch.tensor(0.0), beta=0.1, adv_clip=5)
        preferred = nft_loss(current, old, endpoint, state, 0.8, torch.tensor(1.0), beta=0.1, adv_clip=5)
        (zero,) = torch.autograd.grad(neutral, current)
        (gradient,) = torch.autograd.grad(preferred, current)
        torch.testing.assert_close(zero, torch.zeros_like(zero))
        self.assertLess(gradient.item(), 0.0)

    def test_dpmpp_preserves_a_constant_velocity_trajectory(self):
        state = torch.tensor([[2.0]])
        velocity = torch.tensor([[0.8]])
        sigmas = (1.0, 0.9, 0.6, 0.2, 0.0)
        last_sigma = last_clean = None
        for sigma, next_sigma in zip(sigmas, sigmas[1:]):
            state, last_clean = dpmpp_step(state, velocity, sigma, next_sigma, last_sigma, last_clean)
            last_sigma = sigma
        torch.testing.assert_close(state, torch.tensor([[1.2]]))


class QwenLoRAExportTest(unittest.TestCase):
    def test_diffusers_reload_preserves_nondefault_lora_alpha(self):
        from tempfile import TemporaryDirectory

        try:
            from diffusers import QwenImagePipeline, QwenImageTransformer2DModel
            from peft import LoraConfig, get_peft_model_state_dict
        except ImportError as error:
            self.skipTest(str(error))

        from lightx2v_rl.models.qwen_image_2512 import QwenImage2512

        kwargs = {
            "num_layers": 1,
            "num_attention_heads": 1,
            "attention_head_dim": 8,
            "axes_dims_rope": (2, 2, 4),
            "joint_attention_dim": 8,
            "in_channels": 4,
            "out_channels": 1,
        }
        adapter = QwenImage2512.__new__(QwenImage2512)
        adapter.pipe = QwenImagePipeline
        adapter.transformer = QwenImageTransformer2DModel(**kwargs)
        adapter.transformer.add_adapter(LoraConfig(r=2, lora_alpha=6, target_modules=["to_q"]))
        restored = QwenImageTransformer2DModel(**kwargs)
        with TemporaryDirectory() as output:
            adapter.save_adapter(output)
            weights, metadata = QwenImagePipeline.lora_state_dict(output, return_lora_metadata=True)
            QwenImagePipeline.load_lora_into_transformer(weights, restored, adapter_name="default", metadata=metadata)
        self.assertEqual(restored.peft_config["default"].lora_alpha, 6)
        torch.testing.assert_close(get_peft_model_state_dict(restored), get_peft_model_state_dict(adapter.transformer))
