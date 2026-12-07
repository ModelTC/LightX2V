"""Stage handoffs and migration of corpora prepared by earlier versions."""

from contextlib import redirect_stdout
import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from . import pipeline


class CorpusStagesTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.work = self.root / ".pipeline"
        self.source = {"dataset": "filmbench", "source_id": "x"}
        self.sample = {"dataset": "filmbench", "source_id": "x", "asset_id": "clip", "key": "filmbench/x/000",
                       "family": "fl2av", "directory": str(self.root), "duration_bucket": 6, "has_audio": True}

    def run_stage(self, stage, *args):
        with redirect_stdout(io.StringIO()):
            return pipeline.main(["--root", str(self.root), "--stage", stage, *args])

    def prepare_media(self, sources, args):
        self.assertEqual(sources, [self.source])
        samples = [self.sample, dict(self.sample, key="filmbench/x/001", asset_id="clip2")]
        pipeline.write_records(self.work / "prepared.jsonl", samples)
        pipeline.atomic_json(self.work / "media_version.json", pipeline.PIPELINE_VERSION)
        return samples, [], []

    def test_download_can_prefetch_all_models_without_serving(self):
        local = self.root / "local.json"
        pipeline.atomic_json(local, [self.source])
        models = self.root / "weights"
        with patch(f"{pipeline.__package__}.local_rewriter.checkpoint_paths", return_value={}) as weights, \
                patch(f"{pipeline.__package__}.omni_server.omni_checkpoint", return_value=models) as omni:
            self.assertEqual(self.run_stage("download", "--local-manifest", str(local)), 0)
            weights.assert_not_called()
            omni.assert_not_called()
            self.assertEqual(self.run_stage("download", "--local-manifest", str(local), "--prefetch-models",
                                            "--omni-model", "test/omni", "--rewriter-model-dir", str(models)), 0)
            weights.assert_called_once_with(models, pipeline.FAMILY_TASKS)
            omni.assert_called_once_with("test/omni")

    def test_import_local_then_preprocess_then_rewrite_never_starts_omni(self):
        raw = self.root / "raw"
        marker = raw / "sources.complete.json"
        pipeline.atomic_json(marker, {"config": "prior remote download"})
        local = self.root / "local.json"
        pipeline.atomic_json(local, [self.source])
        with patch(f"{pipeline.__package__}.sources.prepare_sources", side_effect=AssertionError("network")):
            self.assertEqual(self.run_stage("download", "--local-manifest", str(local)), 0)
        self.assertEqual(pipeline.read_records(raw / "sources.jsonl"), [self.source])
        self.assertEqual(pipeline.read_records(marker)["local_manifest"], str(local))
        local.unlink()

        with patch.object(pipeline, "run_media", side_effect=self.prepare_media), \
                patch(f"{pipeline.__package__}.omni_caption.caption_samples",
                      side_effect=lambda ss, args, err: [dict(s, window_caption="observed") for s in ss]) as caption:
            self.assertEqual(self.run_stage("preprocess", "--prompt-mode", "manual"), 0)
        caption.assert_called_once()
        ready = pipeline.read_records(self.work / "captioned.jsonl")
        self.assertEqual([row["asset_id"] for row in ready], ["clip", "clip2"])
        self.assertEqual(ready[0]["window_caption"], "observed")
        self.assertEqual(pipeline.read_records(self.work / "caption_report.json")["prepared"], 2)

        def rewritten(samples, *args):
            self.assertEqual(samples, ready)
            return [{"sample_id": row["asset_id"], "asset_id": row["asset_id"], "task": "t2av", "split": "review",
                     "training_prompt": "A person turns.", "quality": None} for row in samples]

        manual = self.root / "manual.json"
        pipeline.atomic_json(manual, {"some": "manual text"})
        media_error = {"stage": "media", "source_id": "old", "error": "unreadable source"}
        pipeline.write_records(self.root / "logs/media_errors.jsonl", [media_error])
        with patch(f"{pipeline.__package__}.omni_caption.caption_samples", side_effect=AssertionError("Omni")), \
                patch.object(pipeline, "run_media", side_effect=AssertionError("cuts")), \
                patch.object(pipeline, "rewrite_local", side_effect=rewritten), \
                patch.object(pipeline, "rewrite_samples", side_effect=rewritten) as rewrite_api_or_manual, \
                patch.object(pipeline, "prepare_guides", return_value={}), patch.object(pipeline, "TokenHubRewriter"), \
                patch.dict(os.environ, {"TOKENHUB_API_KEY": "test"}):
            self.assertEqual(self.run_stage("rewrite"), 0)
            self.assertEqual(self.run_stage("rewrite", "--prompt-mode", "api", "--api-model", "test"), 0)
            self.assertEqual(self.run_stage("rewrite", "--prompt-mode", "manual", "--manual-prompts", str(manual)), 0)
        self.assertEqual(rewrite_api_or_manual.call_count, 2)
        master = pipeline.read_records(self.root / "dataset.json")
        self.assertEqual([r["asset_id"] for r in master], ["clip", "clip2"])
        self.assertEqual(master, pipeline.read_records(self.root / "fl2av_dataset" / "review.json"))
        self.assertIsNone(master[0]["quality"])
        self.assertEqual(pipeline.read_records(self.root / "logs/errors.jsonl"), [media_error])
        self.assertEqual(pipeline.read_records(self.root / "report.json")["errors"], 1)

        rewrite_error = {"stage": "prompt", "key": self.sample["key"], "error": "model failed"}

        def partial(samples, args, errors):
            errors.append(rewrite_error)
            return [master[1]]

        with patch.object(pipeline, "rewrite_batch", side_effect=partial):
            self.assertEqual(self.run_stage("rewrite"), 1)
        self.assertEqual(pipeline.read_records(self.root / "logs/errors.jsonl"), [media_error, rewrite_error])

    def test_legacy_rewrite_uses_caption_sidecars_without_live_model(self):
        samples = self.prepare_media([self.source], None)[0][:1]
        pipeline.write_records(self.work / "prepared.jsonl", samples)
        args = pipeline.parser().parse_args(["--root", str(self.root), "--stage", "rewrite"])
        with self.assertRaisesRegex(ValueError, "Missing stage 2 caption"):
            pipeline.load_rewrite_inputs(args)
        pipeline.atomic_json(self.root / "window_caption.json", {"asset_id": "clip", "caption": "observed",
                                                                  "caption_frames": []})
        ready, count = pipeline.load_rewrite_inputs(args)
        self.assertEqual((ready[0]["window_caption"], count), ("observed", 1))

    def test_manual_prompts_keep_the_authored_soundtrack_with_stage_two_evidence(self):
        sample = dict(self.sample, task="t2av", shots=[{"start": 0, "end": 5}],
                      window_caption={"overall_soundscape": "draft", "non_diegetic_music": "draft", "speech": []})
        authored = {"shot_descriptions": [{"index": 1, "text": "A visitor closes the door."}],
                    "overall_soundscape": "The door clicks shut.", "non_diegetic_music": "N/A"}
        body, _ = pipeline.rewrite_task(sample, "manual", {sample["key"]: authored}, None)
        self.assertEqual(body["overall_soundscape"], "The door clicks shut.")

    def test_media_device_default_tracks_visible_count_and_respects_explicit_cpu(self):
        import torch

        args = pipeline.parser().parse_args(["--root", str(self.root)])
        with patch.object(torch.cuda, "device_count", return_value=2) as count, \
                patch.object(pipeline, "ProcessPoolExecutor") as pool, redirect_stdout(io.StringIO()):
            pipeline.run_media([], args)
            self.assertEqual(pool.call_args.kwargs["max_workers"], 2)
            count.assert_called_once_with()
            args.devices = "cpu"
            pipeline.run_media([], args)
            self.assertEqual(pool.call_args.kwargs["max_workers"], 1)
            count.assert_called_once_with()

    def test_multiple_media_workers_share_each_gpu_and_replacements_can_initialize(self):
        import torch

        args = pipeline.parser().parse_args(["--root", str(self.root), "--devices", "cuda:0,cuda:1",
                                             "--media-workers-per-gpu", "2"])
        with patch.object(pipeline, "ProcessPoolExecutor") as pool:
            pipeline.run_media([], args)
            launch = pool.call_args.kwargs
            self.assertEqual(launch["max_workers"], 4)
            with patch.object(torch.cuda, "set_device") as bind, patch.object(torch, "set_num_threads"), \
                    patch.object(pipeline, "DEVICE"):
                for _ in range(5):
                    launch["initializer"](*launch["initargs"])
                self.assertEqual([call.args[0] for call in bind.call_args_list],
                                 ["cuda:0", "cuda:1", "cuda:0", "cuda:1", "cuda:0"])
            args.devices = "cpu"
            pipeline.run_media([], args)
            self.assertEqual(pool.call_args.kwargs["max_workers"], 1)

    def test_score_preserves_edited_master_order_fields_and_split(self):
        rows = [{"sample_id": "z", "task": "ref2av", "split": "review", "training_prompt": "Manually edited.",
                 "custom": {"approved": False}, "quality": {"score": 7}},
                {"sample_id": "a", "task": "i2av", "split": "validation", "training_prompt": "Second."}]
        pipeline.atomic_json(self.root / "dataset.json", rows)
        pipeline.atomic_json(self.root / "ref2av_dataset" / "dataset.json", [{"invalid": "obsolete mirror"}])

        def grade(records, args, errors):
            records = list(records)
            self.assertEqual([s["sample_id"] for s in records], ["z", "a"])
            self.assertTrue(all(s["quality"] is None for s in records))
            return [dict(r, quality={"score": i}) for i, r in enumerate(records)]

        with patch(f"{pipeline.__package__}.omni_score.iter_scored_records", side_effect=grade):
            self.assertEqual(self.run_stage("score"), 0)
        expected = [dict(r, quality={"score": i}) for i, r in enumerate(rows)]
        self.assertEqual(pipeline.read_records(self.root / "dataset.json"), expected)
        self.assertEqual(pipeline.read_records(self.root / "ref2av_dataset" / "review.json"), expected[:1])
        self.assertEqual(pipeline.read_records(self.root / "fl2av_dataset" / "validation.json"), expected[1:])
        self.assertEqual(pipeline.read_records(self.root / "ref2av_dataset" / "dataset.json"), [])

    def test_score_imports_old_split_manifests_if_no_master_exists(self):
        pipeline.atomic_json(self.root / "ref2av_dataset" / "review.json",
                             [{"sample_id": "legacy", "task": "ref2av", "quality": {"score": 3}}])
        with patch(f"{pipeline.__package__}.omni_score.iter_scored_records", side_effect=lambda rows, *args: rows):
            self.assertEqual(self.run_stage("score"), 0)
        self.assertEqual(pipeline.read_records(self.root / "dataset.json"),
                         [{"sample_id": "legacy", "task": "ref2av", "quality": None, "split": "review"}])
