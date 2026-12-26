"""Check few-step rollout and policy replay without a GPU or reward service."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch

from lightx2v_rl.algorithms.fewstep.config import FewStepConfig
from lightx2v_rl.algorithms.fewstep.image_config import validate_image_fewstep
from lightx2v_rl.algorithms.multistep.qwen_image_2512_config import validate_qwen_image_2512
from lightx2v_rl.models.z_image_turbo import ZImageTurbo
from lightx2v_rl.training import image_fewstep
from lightx2v_rl.training.config import load_training_recipe


class TinyPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.25))
        self.adapters_enabled = True

    def disable_adapters(self):
        self.adapters_enabled = False

    def enable_adapters(self):
        self.adapters_enabled = True

    def forward(self, latent):
        return latent * self.weight if self.adapters_enabled else torch.zeros_like(latent)


class TinyModel:
    device = "cpu"
    sigmas = torch.tensor([1.0, 0.7, 0.3, 0.0])

    def __init__(self):
        self.transformer = TinyPolicy()

    def initial_state(self, generator):
        return torch.randn(1, 1, 2, 2, generator=generator)

    def predict(self, state, sigma, embeddings, learner=None):
        return (self.transformer if learner is None else learner)(state)

    def encode(self, prompt):
        return prompt

    def decode(self, state, *, floating_pixels=False):
        return state


class ImageFewStepTest(unittest.TestCase):
    def test_qwen_longcat_geo_shares_replay_with_packed_latents_and_scalar_sigmas(self):
        config = load_training_recipe("qwen_image_2512_longcat_geo", "diffusionart_multireward")
        fewstep = validate_qwen_image_2512(config)
        self.assertEqual(config.training.gpus_per_replica, 2)
        self.assertTrue(config.reward.pickscore_only)
        self.assertEqual(list(config.sampling.sde_steps_range), [0, 2])
        model = TinyModel()
        model.sigmas = (1.0, 0.9, 0.7, 0.5, 0.0)
        model.initial_state = lambda generator: torch.randn(1, 4, 8, generator=generator)
        for index in range(3):
            with self.subTest(index=index):
                _, replay = image_fewstep.longcat_geo_rollout(
                    model,
                    None,
                    2,
                    index,
                    fewstep,
                    torch.Generator().manual_seed(42),
                    floating_pixels=True,
                )
                state, observed = replay[0]
                self.assertEqual(observed.next_sample.shape, (1, 4, 8))
                loss = image_fewstep.replay_loss(
                    model,
                    model.transformer,
                    None,
                    state,
                    observed,
                    torch.ones(1),
                    index,
                    fewstep,
                )
                loss.backward()
                self.assertTrue(torch.isfinite(loss) and torch.isfinite(model.transformer.weight.grad))

    def test_longcat_geo_shares_prefix_and_backpropagates_at_one_branch(self):
        config = load_training_recipe("z_image_turbo_longcat_geo", "diffusionart_multireward")
        fewstep = validate_image_fewstep(config, model_name="Z-Image-Turbo")
        self.assertEqual(list(config.sampling.sde_steps_range), [0, 3])
        self.assertEqual(config.reward.multireward_normalization, "max_group_std")
        model = TinyModel()
        model.sigmas = torch.linspace(1, 0, 9)
        with patch.object(model, "predict", wraps=model.predict) as predict:
            images, replay = image_fewstep.longcat_geo_rollout(
                model,
                None,
                4,
                2,
                fewstep,
                torch.Generator().manual_seed(42),
                floating_pixels=True,
            )
        self.assertEqual(len(images), 4)
        self.assertEqual(predict.call_count, 3 + 4 * 5)
        self.assertTrue(all(state is replay[0][0] for state, _ in replay))
        self.assertFalse(torch.equal(replay[0][1].next_sample, replay[1][1].next_sample))
        state, observed = replay[0]
        loss = image_fewstep.replay_loss(
            model,
            model.transformer,
            None,
            state,
            observed,
            torch.ones(1),
            2,
            fewstep,
        )
        loss.backward()
        self.assertTrue(torch.isfinite(loss) and torch.isfinite(model.transformer.weight.grad))
        self.assertTrue(model.transformer.adapters_enabled)

    def test_longcat_geo_uses_matched_weights_at_each_branch_position(self):
        config = load_training_recipe("z_image_turbo_longcat_geo", "diffusionart_multireward")
        fewstep = validate_image_fewstep(config, model_name="Z-Image-Turbo")
        self.assertEqual(fewstep.clip_range, config.training.ratio_clip)
        self.assertEqual(fewstep.adv_clip_max, config.training.adv_clip)
        self.assertEqual(fewstep.kl_beta, config.training.reference_kl_beta)
        model = TinyModel()
        model.sigmas = torch.tensor([1.0, 21 / 22, 0.9, 5 / 6, 0.75, 0.0])
        for index in range(4):
            with self.subTest(index=index):
                _, replay = image_fewstep.longcat_geo_rollout(
                    model,
                    None,
                    4,
                    index,
                    fewstep,
                    torch.Generator().manual_seed(42),
                    floating_pixels=True,
                )
                state, observed = replay[0]
                loss = image_fewstep.replay_loss(
                    model,
                    model.transformer,
                    None,
                    state,
                    observed,
                    torch.ones(1),
                    index,
                    fewstep,
                )
                t, s = model.sigmas[index : index + 2]
                retained = s * (1 - t) / (t * (1 - s))
                mean_sensitivity = t * (1 - s) - s * retained * (1 - t)
                policy_scale = 0.5 * observed.std.flatten()[0] / mean_sensitivity
                expected_kl = fewstep.kl_beta * 0.5**2 * model.transformer(state).square().mean() / 2
                torch.testing.assert_close(loss, -policy_scale + expected_kl)
                loss.backward()
                self.assertTrue(torch.isfinite(model.transformer.weight.grad))

    def test_flash_completes_all_euler_steps_and_replays_two_positions(self):
        model = TinyModel()
        model.sigmas = torch.linspace(1, 0, 9)
        options = load_training_recipe("z_image_turbo_diffusionart_flash").training
        self.assertEqual(options.high_noise_pool_size, 3)
        selections = [
            image_fewstep.art_training_positions(
                options,
                8,
                rollout,
                high_noise_pool_size=options.high_noise_pool_size,
            )
            for rollout in range(1, 25)
        ]
        self.assertEqual(set(selections), {(0, 1), (0, 2), (1, 2)})
        positions = selections[0]
        with patch.object(model, "predict", wraps=model.predict) as predict:
            images, endpoints, replay = image_fewstep.art_rollout_group(
                model,
                None,
                4,
                positions,
                torch.Generator().manual_seed(42),
            )
            self.assertEqual(predict.call_count, 4 * 8)
            self.assertEqual([len(records) for records in replay], [2] * 4)
            torch.testing.assert_close(endpoints, torch.cat(images))
            self.assertFalse(endpoints.requires_grad)
            predict.reset_mock()
            parameters = list(model.transformer.parameters())
            optimizer = torch.optim.AdamW(parameters, lr=1e-5)
            successful_updates = []
            loss, grad_norm, updates = image_fewstep.art_update(
                model,
                model.transformer,
                None,
                endpoints,
                replay,
                positions,
                torch.tensor([0.0, 1.0, 2.0, 3.0]),
                options,
                optimizer,
                parameters,
                torch.Generator().manual_seed(42),
                on_update=successful_updates.append,
            )
            self.assertEqual(predict.call_count, 4 * 2)
            self.assertEqual(updates, 2)
            self.assertEqual(successful_updates, [1, 2])
            self.assertTrue(torch.isfinite(loss) and torch.isfinite(grad_norm))

    def test_geneval_eval_uses_full_schedule_and_keeps_empty_rank_chunks_aligned(self):
        model = TinyModel()
        validation = [{"prompt": str(index), "extra_info": {"metadata": {"tag": "counting"}}} for index in range(33)]
        config = load_training_recipe("z_image_turbo_diffusionart_flash", "diffusionart_multireward")
        self.assertEqual(config.evaluation.every_updates, 50)
        self.assertEqual(config.evaluation.guidance_scale, 1)
        self.assertEqual(config.evaluation.num_visualizations, 32)
        sigmas = torch.linspace(1, 0, config.evaluation.sampling_steps + 1)
        scored_indices = []

        config.evaluation.geneval_only = True

        def score(groups, settings, device, *, evaluation, geneval_only, source):
            self.assertTrue(evaluation)
            self.assertTrue(geneval_only)
            self.assertEqual(source, "z_image_turbo/t2i")
            scored_indices.append([int(example["prompt"]) for example, _ in groups])
            return image_fewstep.MultiRewardScores(
                torch.ones(len(groups), 1, 1),
                torch.empty(len(groups), 1, 0),
                names=("geneval",),
            )

        with patch.object(image_fewstep, "score_multireward_groups", side_effect=score):
            with patch.object(model, "predict", wraps=model.predict) as predict:
                with patch.object(model, "decode", side_effect=lambda state, **_: state[0].expand(3, -1, -1)):
                    metrics, previews = image_fewstep.evaluate_geneval(
                        model,
                        validation,
                        config.evaluation,
                        sigmas,
                        {},
                        1,
                        2,
                        source="z_image_turbo/t2i",
                        selected={0, 1, 31, 32},
                    )
        self.assertEqual(scored_indices, [list(range(1, 32, 2)), []])
        self.assertEqual(predict.call_count, 16 * 8)
        self.assertEqual(
            {k: v for k, v in metrics.items() if k.startswith("eval/validation/reward/raw/")},
            {"eval/validation/reward/raw/geneval": 1.0},
        )
        with TemporaryDirectory() as folder:
            media = image_fewstep.save_eval_previews(previews, Path(folder), 50, 0, 1, None, guidance_scale=1.0)
            self.assertEqual(media, {})
            output = Path(folder) / "evaluation/update-000000050"
            samples = json.loads((output / "samples.json").read_text())
            self.assertEqual([(row["prompt"], row["seed"]) for row in samples], [("1", 43), ("31", 73)])
            for row in samples:
                self.assertTrue((output / row["path"]).read_bytes().startswith(b"\x89PNG"))

    def test_all_bridges_replay_one_nonterminal_transition_and_backpropagate(self):
        for method in ("geo", "cps", "flow_grpo"):
            with self.subTest(method=method):
                model = TinyModel()
                config = FewStepConfig(bridge=method, min_steps=3, max_steps=3)
                with patch.object(image_fewstep, "euler_step", wraps=image_fewstep.euler_step) as euler:
                    images, records = image_fewstep.rollout_group(model, None, 2, 1, config, torch.Generator().manual_seed(0))
                self.assertEqual(euler.call_count, 4)
                self.assertEqual(len(images), 2)
                self.assertEqual(len(records), 2)
                state, observed = records[0]
                self.assertEqual(observed.sigma.item(), model.sigmas[1].item())
                self.assertEqual(observed.next_sigma.item(), model.sigmas[2].item())
                loss = image_fewstep.replay_loss(model, model.transformer, None, state, observed, torch.ones(1), 1, config)
                self.assertTrue(model.transformer.adapters_enabled)
                loss.backward()
                self.assertTrue(torch.isfinite(model.transformer.weight.grad))
                self.assertNotEqual(model.transformer.weight.grad.item(), 0)

    def test_prediction_uses_z_image_timestep_latent_layout_and_velocity_sign(self):
        def transformer(inputs, time, embeddings, return_dict):
            self.assertEqual(inputs[0].shape, (4, 1, 2, 2))
            self.assertEqual(inputs[0].dtype, torch.bfloat16)
            torch.testing.assert_close(time, torch.tensor([0.75]))
            self.assertFalse(return_dict)
            return ([inputs[0] * 2],)

        stub = SimpleNamespace(transformer=transformer, dtype=torch.bfloat16)
        state = torch.ones(1, 4, 2, 2)
        velocity = ZImageTurbo.predict(stub, state, torch.tensor(0.25), [])
        torch.testing.assert_close(velocity, -2 * state)
