"""Check the SDXL-to-ART scheduler map and complete-group updates."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from PIL import Image

from lightx2v_rl.algorithms.diffusionart import art_training_positions, reward_direction, update_windows, velocity_loss
from lightx2v_rl.algorithms.fewstep import FewStepConfig, bridge_step, compute_reweight_scales
from lightx2v_rl.algorithms.multistep.sdxl_config import LONGCAT_SAMPLERS, validate_sdxl
from lightx2v_rl.models.sdxl import SDXL, SDXLCondition
from lightx2v_rl.rewards.client import _prepare_score_request
from lightx2v_rl.rewards.common import decode_request, encode_request
from lightx2v_rl.rewards.diffusionart_multireward import DiffusionARTRewardEngine
from lightx2v_rl.training.config import load_training_recipe
from lightx2v_rl.training.image_multireward import MultiRewardScores, score_multireward_groups
from lightx2v_rl.training.sdxl import generate, generate_eval_batch, generate_policy, update, validate_model
from lightx2v_rl.training.sdxl_policy import EVENT_DIMS, longcat_loss, policy_positions, policy_transition


class SDXLTrainingTest(unittest.TestCase):
    def test_longcat_caps_noise_and_reweights_policy_and_reference_kl(self):
        state, velocity = torch.ones(1, 1, 1, 1), torch.full((1, 1, 1, 1), 0.5)
        sigma, next_sigma = torch.tensor([4.0]), torch.tensor([2.0])
        t, next_t = sigma / (1 + sigma), next_sigma / (1 + next_sigma)
        transition = policy_transition(state, velocity, sigma, next_sigma, "longcat", 1.0, next_t, 0.45)
        reference = policy_transition(state, velocity * 0, sigma, next_sigma, "longcat", 1.0, next_t, 0.45)
        torch.testing.assert_close(transition.std, torch.full_like(state, 0.45))
        dt = t - next_t
        expected_mean = 0.2 - dt * 0.5 - 0.45**2 / (2 * t) * (0.2 + (1 - t) * 0.5)
        torch.testing.assert_close(transition.mean.flatten(), expected_mean)
        inverse_kappa_sq = t / (dt * (1 - t))
        expected_kl = (transition.mean - reference.mean).square().flatten() / (2 * 0.45**2)
        result = longcat_loss(torch.tensor([2.0]), transition, reference, t, next_t, 0.0003)
        torch.testing.assert_close(result, 2 * inverse_kappa_sq.sqrt() + 0.0003 * inverse_kappa_sq * expected_kl)

    def test_longcat_geo_matches_geo_bridge_and_retains_target_noise_level(self):
        clean, noise = torch.tensor([[[[0.6]]]]), torch.tensor([[[[-0.3]]]])
        sigma, next_sigma = torch.tensor([4.0]), torch.tensor([2.0])
        t, next_t = sigma / (1 + sigma), next_sigma / (1 + next_sigma)
        state = clean + sigma * noise
        velocity = noise - clean
        transition = policy_transition(state, velocity, sigma, next_sigma, "longcat_geo", None, next_t)
        expected = bridge_step(
            velocity,
            state / (1 + sigma),
            t,
            next_t,
            config=FewStepConfig(bridge="geo"),
            noise=torch.zeros_like(state),
        )
        torch.testing.assert_close(transition.mean, expected.mean)
        torch.testing.assert_close(transition.std, expected.std)
        retained = next_sigma / sigma
        torch.testing.assert_close(transition.mean, (1 - next_t) * clean + next_t * retained * noise)
        torch.testing.assert_close(transition.std.square().flatten() + (next_t * retained).square(), next_t.square())
        reference = policy_transition(state, velocity * 0, sigma, next_sigma, "longcat_geo", None, next_t)
        beta = 0.0003
        policy_scale, kl_scale = compute_reweight_scales(t, next_t, FewStepConfig(bridge="geo"))
        kl = (transition.mean - reference.mean).square().flatten() / (2 * transition.std.square().flatten())
        loss = longcat_loss(torch.tensor([2.0]), transition, reference, t, next_t, beta, geo_multiplier=0.5)
        torch.testing.assert_close(loss, 2 * policy_scale + beta * kl_scale * kl)

    def test_stochastic_sdxl_recipes_replay_same_likelihood_and_update(self):
        sigmas = torch.tensor([4.0, 2.0, 1.0, 0.5, 0.25, 0.1, 0.0])
        steps = len(sigmas) - 1
        schedule = (torch.arange(steps), sigmas, sigmas / (1 + sigmas), 4.0)
        condition = SimpleNamespace(select=lambda rows: None)
        for algorithm, kind, count in (
            ("flow_grpo", "sde", 5),
            ("dancegrpo", "dance", 5),
            ("flow_grpo_fast", "cps", 3),
            ("flow_dppo", "sde", 5),
            ("longcat", "longcat", 1),
            ("longcat_geo", "longcat_geo", 1),
        ):
            with self.subTest(algorithm=algorithm):
                config = load_training_recipe(f"sdxl_{algorithm}", "diffusionart_multireward")
                validate_sdxl(config, world_size=16)
                config.sampling.samples_per_prompt = 4
                config.sampling.microbatch = 2
                config.sampling.height = config.sampling.width = 16
                transformer = torch.nn.Linear(1, 1, bias=False)
                transformer.weight.data.fill_(0.25)
                adapters_enabled = [True]
                reference_calls = []
                calls = []
                transformer.disable_adapters = lambda: adapters_enabled.__setitem__(0, False)
                transformer.enable_adapters = lambda: adapters_enabled.__setitem__(0, True)

                def epsilon(z, time, sigma, prompt, learner=None, *, detach_uncond=False):
                    calls.append((int(time[0]), len(z)))
                    if not adapters_enabled[0]:
                        reference_calls.append(torch.is_grad_enabled())
                        return torch.zeros_like(z)
                    return (transformer if learner is None else learner)(z.unsqueeze(-1)).squeeze(-1)

                model = SimpleNamespace(
                    transformer=transformer,
                    pipe=SimpleNamespace(vae_scale_factor=8),
                    device="cpu",
                    sampling=config.sampling,
                    epsilon=epsilon,
                    velocity=SDXL.velocity,
                    decode=lambda endpoints, *, floating_pixels: endpoints,
                )
                transformer.config = SimpleNamespace(in_channels=4)
                positions = policy_positions(kind, steps, config.sampling.get("cps_window", 3), 4, torch.Generator().manual_seed(15), "cpu", sde_range=(1, 1))
                _, endpoints, replay = generate_policy(
                    model,
                    condition,
                    schedule,
                    config.sampling,
                    kind,
                    positions,
                    torch.Generator().manual_seed(24),
                    floating_pixels=True,
                )
                self.assertEqual(tuple(replay.positions.shape), (4, count))
                self.assertTrue(torch.isfinite(endpoints).all())
                if kind in LONGCAT_SAMPLERS:
                    self.assertEqual([size for step, size in calls if step == 0], [1])
                    torch.testing.assert_close(replay.states[0], replay.states[1])
                    self.assertFalse(torch.equal(replay.observed[0], replay.observed[1]))
                replay_steps = replay.positions.flatten()
                state = replay.states.flatten(0, 1)
                with torch.no_grad():
                    transition = policy_transition(
                        state,
                        model.velocity(
                            state,
                            sigmas[replay_steps],
                            epsilon(state, replay_steps, sigmas[replay_steps], None),
                        ),
                        sigmas[replay_steps],
                        sigmas[replay_steps + 1],
                        kind,
                        config.sampling.noise_level,
                        schedule[2][1],
                        config.sampling.get("noise_cap"),
                    )
                    log_probs = transition.log_prob(replay.observed.flatten(0, 1), EVENT_DIMS)
                    torch.testing.assert_close(log_probs, replay.log_probs.flatten())
                optimizer = torch.optim.SGD(transformer.parameters(), lr=1e-5)
                start = transformer.weight.detach().clone()
                results = list(
                    update(
                        model,
                        transformer,
                        condition,
                        replay.states,
                        None,
                        torch.tensor([[1.0, -1.0, 0.5, -0.5]]),
                        schedule,
                        config.training,
                        4,
                        optimizer,
                        torch.amp.GradScaler("cpu", enabled=False),
                        torch.Generator().manual_seed(42),
                        replay_positions=None,
                        policy=replay,
                        sampler=kind,
                        noise_level=config.sampling.noise_level,
                        noise_cap=config.sampling.get("noise_cap"),
                        use_kl_mask=algorithm == "flow_dppo",
                    )
                )
                self.assertEqual([stepped for _, stepped in results], [True] if kind in LONGCAT_SAMPLERS else [True, True])
                self.assertTrue(all(torch.isfinite(loss) for loss, _ in results))
                self.assertFalse(torch.equal(transformer.weight.detach(), start))
                self.assertEqual(reference_calls, [False] if kind in LONGCAT_SAMPLERS else [])
                self.assertTrue(adapters_enabled[0])

    def test_cfg5_detach_uncond_preserves_prediction_and_only_backprops_cond(self):
        model = SDXL.__new__(SDXL)
        weight = torch.tensor(2.0, requires_grad=True)
        model.transformer = object()
        learner = object()
        calls = []

        def predict(unet, scaled, timestep, text, pooled, time_ids):
            calls.append((unet, torch.is_grad_enabled(), len(scaled)))
            return weight * text.reshape_as(scaled)

        model._predict_epsilon = predict
        text = torch.tensor([[[3.0], [7.0]]])
        condition = SDXLCondition(text, text, text, 5.0)
        z, timestep, sigma = torch.zeros(1, 1, 1, 1), torch.zeros(1), torch.ones(1)
        full = model.epsilon(z, timestep, sigma, condition, learner)
        full.sum().backward()
        self.assertEqual(weight.grad.item(), 23.0)
        weight.grad = None
        detached = model.epsilon(z, timestep, sigma, condition, learner, detach_uncond=True)
        torch.testing.assert_close(detached, full)
        detached.sum().backward()
        self.assertEqual(weight.grad.item(), 35.0)
        self.assertEqual(calls, [(learner, True, 2), (model.transformer, False, 1), (learner, True, 1)])

    def test_geneval_only_training_uses_one_scorer_and_eval_keeps_four_metrics(self):
        def result(names):
            return SimpleNamespace(
                raw={name: torch.ones(1) for name in names},
                diagnostics={"geneval/strict_accuracy": torch.ones(1), "geneval/accuracy": torch.ones(1)},
            )

        engine = DiffusionARTRewardEngine(None, device="cpu")
        geneval = Mock(return_value=result(("geneval",)))
        engine.scorer = Mock(scorers={"geneval": geneval}, return_value=result(("geneval", "pickscore", "clipscore", "hpsv2")))
        config = {"multireward_endpoint": "http://127.0.0.1:8791", "timeout_seconds": 1.0}
        groups = [({"prompt": "a cat", "extra_info": {"metadata": {"prompt": "a cat"}}}, [torch.zeros(3, 4, 4)])]

        async def score(_source, image, prompt, extra, *, weights, **_kwargs):
            raw = engine.score(image, prompt, weights, 16, 0.0, extra["metadata"], extra["evaluation"])
            return {f"{name}_raw": value for name, value in raw.items()}

        with patch("lightx2v_rl.training.image_multireward.compute_score_async", side_effect=score):
            training = score_multireward_groups(groups, config, "cpu", source="sdxl/t2i", geneval_only=True)
            self.assertEqual(training.names, ("geneval",))
            torch.testing.assert_close(training.training_signal(["a cat"], max_group_std=True), torch.zeros(1, 1))
            geneval.assert_called_once()
            engine.scorer.assert_not_called()
            geneval_evaluation = score_multireward_groups(groups, config, "cpu", source="sdxl/t2i", evaluation=True, geneval_only=True)
            self.assertEqual(geneval_evaluation.names, ("geneval",))
            self.assertEqual(geneval_evaluation.diagnostics.shape[-1], 2)
            self.assertEqual(geneval.call_count, 2)
            engine.scorer.assert_not_called()
            evaluation = score_multireward_groups(groups, config, "cpu", source="sdxl/t2i", evaluation=True)
        self.assertEqual(evaluation.names, ("geneval", "pickscore", "clipscore", "hpsv2_1"))
        engine.scorer.assert_called_once()

    def test_pickscore_only_preserves_float_pixels_and_never_requests_other_metrics(self):
        engine = DiffusionARTRewardEngine(None, device="cpu", pickscore_only=True)
        pickscore = Mock(return_value=SimpleNamespace(raw={"pickscore": torch.tensor([26.0])}))
        engine.scorer = Mock(scorers={"pickscore": pickscore})
        image = torch.full((3, 4, 4), 0.123)
        groups = [({"prompt": "a cat"}, [image])]
        config = {"multireward_endpoint": "http://127.0.0.1:8791", "timeout_seconds": 1.0, "pickscore_only": True}

        async def score(_source, pixels, prompt, extra, *, weights, **_kwargs):
            payload, _ = _prepare_score_request(pixels, prompt, extra, weights, "sum", 16, "TCHW")
            request = decode_request(payload)
            torch.testing.assert_close(request[0][0], image)
            self.assertEqual(request[2], ("pickscore",))
            self.assertIsNone(request[-2])
            return {"pickscore_raw": engine.score(*request)["pickscore"]}

        with patch("lightx2v_rl.training.image_multireward.compute_score_async", side_effect=score):
            for evaluation in (False, True):
                scores = score_multireward_groups(groups, config, "cpu", source="sdxl/t2i", evaluation=evaluation)
                self.assertEqual(scores.names, ("pickscore",))
                torch.testing.assert_close(scores.scaled(), torch.ones(1, 1, 1))
                torch.testing.assert_close(scores.training_signal(["a cat"]), torch.zeros(1, 1))
        self.assertEqual(pickscore.call_count, 2)
        engine.scorer.assert_not_called()

    def test_cfg5_eval_scores_geneval_and_saves_unique_preview_prompts(self):
        config = load_training_recipe("sdxl_diffusionart_flash_cfg5", "diffusionart_multireward")
        self.assertEqual(config.sampling.guidance_scale, 5)
        self.assertTrue(config.training.detach_uncond)
        config.evaluation.num_visualizations = 2
        config.evaluation.batch_size = 2

        class Validation:
            def __init__(self, texts):
                self.rows = [{"prompt": text, "task_type": "t2i", "extra_info": {"metadata": {"tag": "single_object"}}} for text in texts]

            def __len__(self):
                return len(self.rows)

            def __getitem__(self, index):
                return self.rows[index]

            def get_task_type(self, index):
                return "t2i"

        validation = Validation(["red", "red", "blue"])
        model = SimpleNamespace(
            device="cpu",
            encode=lambda prompts, *, guidance_scale: (guidance_scale, prompts),
            schedule=lambda steps: steps,
        )
        calls = []

        def generate_preview(model, condition, schedule, seeds, *, floating_pixels):
            calls.append((*condition, schedule, seeds))
            return [Image.new("RGB", (4, 4)) for _ in seeds]

        def score(groups, config, device, *, source, evaluation):
            self.assertEqual(source, "sdxl/t2i")
            names = ("geneval", "pickscore", "clipscore", "hpsv2_1")
            return MultiRewardScores(torch.ones(len(groups), 1, len(names)), torch.empty(len(groups), 1, 0), names)

        timings = {}
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("lightx2v_rl.training.sdxl.generate_eval_batch", side_effect=generate_preview),
            patch("lightx2v_rl.training.sdxl.score_multireward_groups", side_effect=score) as scorer,
        ):
            config.training.output_dir = directory
            metrics, media = validate_model(
                model,
                config,
                validation,
                0,
                1,
                {"multireward": True},
                updates=50,
                timings=timings,
            )
            eval_dir = Path(directory) / "evaluation" / "update-000000050"
            samples = json.loads((eval_dir / "samples.json").read_text())
            self.assertEqual([(sample["source"], sample["cfg"], sample["prompt"]) for sample in samples], [("validation", 5, "red"), ("validation", 5, "blue")])
            self.assertTrue(all((eval_dir / sample["path"]).is_file() for sample in samples))
        scorer.assert_called_once()
        self.assertEqual(len(scorer.call_args.args[0]), 3)
        self.assertEqual(calls, [(5, ["red", "red"], 40, [42, 43]), (5, ["blue"], 40, [44])])
        self.assertTrue(all(key.startswith("eval/validation/") for key in metrics))
        self.assertEqual(
            {key.removeprefix("eval/validation/reward/raw/") for key in metrics if key.startswith("eval/validation/reward/raw/")},
            {"geneval", "pickscore", "clipscore", "hpsv2_1"},
        )
        self.assertFalse(any("cfg" in key for key in (*metrics, *timings)))
        self.assertEqual(media, {})
        self.assertTrue({"eval_validation_generate", "eval_validation_reward", "eval_visualization", "eval"} <= timings.keys())

    def test_batched_eval_keeps_each_prompts_noise_and_condition(self):
        model = SimpleNamespace(
            device="cpu",
            sampling=SimpleNamespace(height=16, width=16),
            pipe=SimpleNamespace(vae_scale_factor=8),
            transformer=SimpleNamespace(config=SimpleNamespace(in_channels=4)),
            epsilon=lambda z, time, sigma, condition: condition[:, None, None, None].expand_as(z),
            decode=lambda endpoints, *, floating_pixels: endpoints,
        )
        sigmas = torch.tensor([1.0, 0.5, 0.0])
        schedule = (torch.arange(2), sigmas, sigmas / (1 + sigmas), 2.0)
        prompts, seeds = torch.tensor([0.0, 1.0, 2.0]), [42, 43, 44]
        actual = generate_eval_batch(model, prompts, schedule, seeds, floating_pixels=True)
        expected = torch.cat([generate_eval_batch(model, prompts[i : i + 1], schedule, [seed], floating_pixels=True) for i, seed in enumerate(seeds)])
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_flash_matches_upstream_seed_and_uses_the_full_rollout_schedule(self):
        config = load_training_recipe("sdxl_diffusionart_flash", "pickscore")
        validate_sdxl(config, world_size=16)
        self.assertEqual(config.sampling.steps, 10)
        self.assertEqual(art_training_positions(config.training, 10, 1), (2, 3))
        selected = art_training_positions(config.training, 10, 2)
        self.assertEqual(selected, (0, 2))

        model = SimpleNamespace(
            device="cpu",
            sampling=SimpleNamespace(height=16, width=16, microbatch=2),
            pipe=SimpleNamespace(vae_scale_factor=8),
            transformer=SimpleNamespace(config=SimpleNamespace(in_channels=4)),
            epsilon=Mock(side_effect=lambda z, time, sigma, condition: torch.ones_like(z)),
            velocity=SDXL.velocity,
            decode=lambda endpoints: endpoints,
        )
        condition = SimpleNamespace(select=lambda rows: None)
        sigmas = torch.linspace(1, 0, 11)
        schedule = (torch.arange(10), sigmas, sigmas / (1 + sigmas), 1.0)
        _, full_endpoint, full = generate(model, condition, schedule, 2, torch.Generator().manual_seed(0), capture_positions=tuple(range(10)))
        model.epsilon.reset_mock()
        _, flash_endpoint, flash = generate(model, condition, schedule, 2, torch.Generator().manual_seed(0), capture_positions=selected)
        self.assertEqual(model.epsilon.call_count, 10)
        torch.testing.assert_close(flash_endpoint, full_endpoint)
        for actual, reference in zip(flash, full, strict=True):
            torch.testing.assert_close(actual, reference[:, list(selected)])

    def test_flash_requires_four_eligible_rollout_positions(self):
        config = load_training_recipe("sdxl_diffusionart_flash")
        config.sampling.steps = 3
        with self.assertRaisesRegex(ValueError, "at least four"):
            validate_sdxl(config, world_size=16)

    def test_euler_step_equals_flow_step_after_coordinate_change(self):
        z = torch.randn(2, 4, 2, 2)
        epsilon = torch.randn_like(z)
        sigma = torch.tensor([3.0, 0.5])
        next_sigma = torch.tensor([2.0, 0.0])
        t = sigma / (1 + sigma)
        next_t = next_sigma / (1 + next_sigma)
        euler = z + (next_sigma - sigma)[:, None, None, None] * epsilon
        mapped = euler / (1 + next_sigma[:, None, None, None])
        flow = z / (1 + sigma[:, None, None, None]) + (next_t - t)[:, None, None, None] * SDXL.velocity(z, sigma, epsilon)
        torch.testing.assert_close(mapped, flow)

    def test_windows_include_all_timesteps_and_split_each_group(self):
        windows = list(update_windows(4, 18, 10, torch.Generator().manual_seed(42)))
        self.assertEqual(len(windows), 2)
        self.assertFalse(set(windows[0][0].tolist()) & set(windows[1][0].tolist()))
        for rows, slots in windows:
            self.assertEqual(len(rows), 360)
            torch.testing.assert_close(torch.bincount(rows // 18), torch.full((4,), 90))
            for row in rows.unique():
                torch.testing.assert_close(slots[rows == row], torch.arange(10))

    def test_art_tilts_toward_reward_and_masks_outward_drift(self):
        endpoints = torch.tensor([0.0, 1.0]).view(2, 1, 1, 1)
        direction = reward_direction(endpoints, torch.tensor([0.1, 0.2]), 1.0).unsqueeze(0)
        old = torch.zeros_like(direction)
        t, next_t = torch.tensor([0.5]), torch.tensor([0.25])
        velocity = old.clone().requires_grad_()
        loss = velocity_loss(velocity, old, direction, t, next_t, 0.8, 1e-5)
        loss.backward()
        self.assertGreater(velocity.grad.item(), 0)
        self.assertEqual(velocity_loss(torch.full_like(old, -0.5), old, direction, t, next_t, 0.8, 1e-5).item(), 0)
        self.assertGreater(velocity_loss(torch.ones_like(old), old, direction, t, next_t, 0.8, 1e-5).item(), 0)
        tie = reward_direction(endpoints, torch.ones(2), 1.0).unsqueeze(0)
        self.assertEqual(velocity_loss(old, old, tie, t, next_t, 0.8, 1e-5).item(), 0)

    def test_recipe_aligns_rollout_budget_to_sixteen_ranks(self):
        config = load_training_recipe("sdxl_diffusionart", "pickscore")
        validate_sdxl(config, world_size=16)
        self.assertEqual(config.sampling.prompts_per_rollout * config.sampling.samples_per_prompt, 1152)
        self.assertEqual(config.training.max_updates, 1000)
        self.assertEqual(config.reward.pickscore_scale, 26.0)
        self.assertEqual(list(config.data.train_files), ["lightx2v_rl/data/diffusionart_geneval/train.jsonl"])
        self.assertEqual(list(config.data.val_files), ["lightx2v_rl/data/diffusionart_geneval/val.jsonl"])

    def test_gen_eval_joint_reward_separates_advantage_and_report(self):
        config = load_training_recipe("sdxl_diffusionart", "diffusionart_multireward")
        validate_sdxl(config, world_size=16)
        self.assertEqual((config.sampling.prompts_per_rollout, config.sampling.samples_per_prompt), (48, 24))
        raw = torch.tensor([[[0.0, 26.0, 0.0, 0.5], [1.0, 0.0, 60.0, 0.5]]])
        scores = MultiRewardScores(raw, torch.tensor([[[0.0], [1.0]]]))
        # The two unit-range components cancel. CLIP gives +/- 1/(1+eps).
        expected = torch.tensor([[-0.25 / 1.0001, 0.25 / 1.0001]])
        torch.testing.assert_close(scores.training_signal(["one prompt"]), expected)
        report = scores.report("train")
        self.assertEqual(report["train/reward"], 2.5)
        self.assertEqual(report["train/reward/raw/clipscore"], 30.0)
        self.assertEqual(report["train/diagnostics/geneval/strict_accuracy"], 0.5)

    def test_max_group_std_uses_a_shared_denominator_per_reward(self):
        raw = torch.tensor(
            [
                [[0.0, 0.0, 60.0, 0.0], [0.1, 0.0, 0.0, 0.0]],
                [[0.0, 0.0, 60.0, 0.0], [1.0, 0.0, 0.0, 0.0]],
            ]
        )
        scores = MultiRewardScores(raw, torch.zeros(2, 2, 1))
        prompts = ["first", "second"]
        expected = 0.25 * (1 / (1 + 1e-4) - torch.tensor([0.05, 0.5]) / (0.5 + 1e-4))
        torch.testing.assert_close(
            scores.training_signal(prompts, max_group_std=True),
            torch.stack((expected, -expected), dim=1),
        )
        self.assertGreater(scores.training_signal(prompts, max_group_std=True)[0, 0], scores.training_signal(prompts)[0, 0])

    def test_multireward_transport_preserves_pixels_and_annotations(self):
        pixels = torch.rand((1, 3, 8, 8))
        annotations = {"tag": "counting", "prompt": "two apples", "include": [{"class": "apple", "count": 2}]}
        request = encode_request(pixels, annotations["prompt"], ["geneval", "clipscore"], 16, annotations=annotations, evaluation=True)
        restored, prompt, metrics, _, _, annotations_result, evaluation = decode_request(request)
        self.assertTrue(torch.equal(pixels, restored))
        self.assertEqual(prompt, annotations["prompt"])
        self.assertEqual(metrics, ("geneval", "clipscore"))
        self.assertEqual(annotations_result, annotations)
        self.assertTrue(evaluation)
