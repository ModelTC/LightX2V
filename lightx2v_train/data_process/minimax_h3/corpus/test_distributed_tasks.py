import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import distributed_tasks as dt
from . import omni_score, pipeline, score_evidence


class DistributedTaskTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def run_nodes(self, stage, mode="local", num_nodes=2):
        rendezvous = Barrier(num_nodes, timeout=8)
        directory = self.root / stage
        sync = SimpleNamespace(directory=directory, barrier=lambda name: rendezvous.wait())
        with ThreadPoolExecutor(max_workers=num_nodes) as pool:
            ranks = [pool.submit(dt.distributed_tasks,
                                 SimpleNamespace(node_rank=r, num_nodes=num_nodes, root=self.root, stage=stage,
                                                 omni_model="test-omni", omni_concurrency=1,
                                                 rewriter_model_dir=None, prompt_mode=mode,
                                                 vllm_log_dir=directory / str(r)), sync)
                     for r in reversed(range(num_nodes))]
            return [f.result() for f in ranks]

    def test_manifest_reader_crosses_chunks_and_accepts_pretty_edited_records(self):
        rows = [{"asset_id": "a", "caption": '逗号, 括号{}，转义符"和\\'},
                {"nested": [{"timeline": [1, 2]}, {"audio": "speech"}]}]
        path = self.root / "dataset.json"
        for indent in (None, 3):
            path.write_text(json.dumps(rows, indent=indent, ensure_ascii=False))
            for chunk in (1, 5, 17, 256):
                self.assertEqual(list(pipeline.iter_manifest(path, chunk)), rows)
        for broken in ('[{"x":1},]', '[{"x":1}', '[{"x":1}] []'):
            path.write_text(broken)
            with self.assertRaises(ValueError):
                list(pipeline.iter_manifest(path, 3))

    def test_shared_clip_ownership_and_single_stage3_publication(self):
        samples = [{"key": str(i), "asset_id": key, "family": family, "duration_bucket": 6, "has_audio": True}
                   for i, (key, family) in enumerate([("c", "fl2av"), ("a", "ref2av"), ("b", "fl2av")])]
        (self.root / ".pipeline").mkdir()
        pipeline.write_records(self.root / ".pipeline" / "captioned.jsonl", samples)
        pipeline.atomic_json(self.root / ".pipeline" / "caption_report.json",
                             {"media_version": pipeline.PIPELINE_VERSION, "prepared": 5})
        media_error = {"stage": "media", "source_id": "old", "error": "unreadable source"}
        pipeline.write_records(self.root / "logs/media_errors.jsonl", [media_error])
        seen = {}

        def run(shard, args, errors):
            seen[args.node_rank] = [s["asset_id"] for s in shard]
            return [dict(sample_id=s["asset_id"] + "_" + t, asset_id=s["asset_id"], task=t,
                         split="train", quality=None, training_prompt="written")
                    for s in shard for t in pipeline.FAMILY_TASKS[s["family"]]]

        with patch.object(pipeline, "rewrite_batch", side_effect=run), \
                patch(f"{dt.__package__}.local_rewriter.checkpoint_paths") as prepare, \
                patch.object(pipeline, "write_manifests", wraps=pipeline.write_manifests) as publish:
            self.assertEqual(self.run_nodes("rewrite"), [0, 0])
        self.assertEqual(prepare.call_count, 1)
        self.assertEqual(publish.call_count, 1)
        self.assertEqual(set(seen), {0, 1})
        self.assertFalse(set(seen[0]) & set(seen[1]))
        rows = pipeline.read_records(self.root / "dataset.json")
        self.assertEqual(len(rows), 5)
        self.assertEqual([r["sample_id"] for r in rows], sorted(r["sample_id"] for r in rows))
        report = pipeline.read_records(self.root / "report.json")
        self.assertEqual(report["prepared_video_assets"], 5)
        self.assertEqual(report["errors"], 1)
        self.assertEqual(pipeline.read_records(self.root / "logs/errors.jsonl"), [media_error])

        rewrite_error = {"stage": "prompt", "key": "0", "error": "model failed"}

        def partial(shard, args, errors):
            if args.node_rank == 0:
                errors.append(rewrite_error)
                shard = shard[1:]
            return run(shard, args, errors)

        with patch.object(pipeline, "rewrite_batch", side_effect=partial):
            self.assertEqual(self.run_nodes("rewrite", mode="manual"), [1, 1])
        self.assertEqual(pipeline.read_records(self.root / "logs/errors.jsonl"), [media_error, rewrite_error])

    def test_scores_return_in_original_order_even_for_separated_siblings_and_failed_rows(self):
        rows = [dict(sample_id=a + "_" + t, asset_id=a, task=t, training_prompt="prompt", quality={"score": 0},
                     split=s, final_frames=[12, 45], prompt_path=str(self.root / a / f"prompt_{t}.txt"))
                for a, t, s in [("b", "i2av", "validation"), ("c", "ref2av", "train"),
                                ("a", "t2av", "review"), ("b", "t2av", "validation")]]
        pipeline.write_manifests(self.root, rows)
        old = self.root / "a/score_t2av.json"
        old.parent.mkdir()
        old.write_text('{"score": 10}')
        owners = {}
        def score(shard, args, errors):
            for row in shard:
                self.assertIsNone(row["quality"])
                owners.setdefault(row["asset_id"], set()).add(args.node_rank)
                row["training_prompt"] = "must never be published"
                row["final_frames"].clear()
                if row["asset_id"] == "a":
                    errors.append({"stage": "score", "key": row["sample_id"], "error": "model failed"})
                else:
                    row["quality"] = {"score": 7}
                    path = Path(row["prompt_path"]).with_name(f"score_{row['task']}.json")
                    path.parent.mkdir(exist_ok=True)
                    pipeline.atomic_json(path, row["quality"])
                yield row

        with patch(f"{dt.__package__}.omni_score.iter_scored_records", side_effect=score), \
                patch.object(pipeline, "write_manifests", wraps=pipeline.write_manifests) as publish:
            self.assertEqual(self.run_nodes("score"), [1, 1])
        self.assertTrue(all(len(ranks) == 1 for ranks in owners.values()))
        self.assertEqual(set.union(*owners.values()), {0, 1})
        self.assertEqual(publish.call_count, 1)
        self.assertFalse(list((self.root / "score").rglob("input.jsonl")))
        self.assertFalse(list((self.root / "score").rglob("result.jsonl")))
        final = pipeline.read_records(self.root / "dataset.json")
        self.assertEqual(final, [dict(r, quality=None if r["asset_id"] == "a" else {"score": 7}) for r in rows])
        summary = pipeline.read_records(self.root / "report.json")["scoring"]
        self.assertEqual((summary["scored"], summary["unscored"], summary["mean_score"]), (3, 1, 7))
        self.assertEqual(len(pipeline.read_records(self.root / "logs/score_errors.jsonl")), 1)
        self.assertEqual(pipeline.read_records(self.root / "fl2av_dataset/validation.json"), [final[0], final[3]])

    def test_empty_node_skips_model_and_changed_score_cannot_publish(self):
        row = dict(asset_id="a", sample_id="a_t2av", task="t2av", split="train", quality=None,
                   prompt_path=str(self.root / "prompt_t2av.txt"))
        pipeline.write_manifests(self.root, [row])
        sidecar = self.root / "score_t2av.json"

        def score(shard, args, errors):
            for item in shard:
                item["quality"] = {"score": 10}
                pipeline.atomic_json(sidecar, item["quality"])
                yield item

        with patch(f"{dt.__package__}.omni_score.iter_scored_records", side_effect=score) as call:
            self.assertEqual(self.run_nodes("score"), [0, 0])
        self.assertEqual(call.call_count, 1)
        # Freeze a second attempt against the current manifest, then corrupt its
        # final sidecar after scoring but before publication.
        directory = self.root / "score"
        args = SimpleNamespace(stage="score", root=self.root, num_nodes=2, node_rank=0)
        with patch(f"{dt.__package__}.omni_score.iter_scored_records", side_effect=score):
            for rank in (0, 1):
                args.node_rank = rank
                dt._compute_score(args, dt._node_dir(directory, rank))
        pipeline.atomic_json(sidecar, {"score": 9})
        outputs = [self.root / "dataset.json", self.root / "fl2av_dataset/dataset.json"]
        before = [path.read_bytes() for path in outputs]
        with self.assertRaisesRegex(ValueError, "quality differs"):
            dt._publish(args, directory, 0)
        self.assertEqual([path.read_bytes() for path in outputs], before)

    def test_resume_two_node_scores_on_four_nodes(self):
        rows = []
        # These asset IDs occupy four distinct ranks. Keep siblings nonadjacent.
        for task in ("t2av", "i2av"):
            for asset in ("a", "c", "d", "f"):
                directory = self.root / asset
                directory.mkdir(exist_ok=True)
                video, image = directory / "clip.mp4", directory / "first.jpg"
                video.write_bytes(asset.encode())
                image.write_bytes(asset.encode())
                rows.append(dict(asset_id=asset, sample_id=f"{asset}_{task}", task=task, split="train",
                                 training_prompt="original", prompt_path=str(directory / f"prompt_{task}.txt"),
                                 teacher_video=str(video), image=str(image), shots=[{"start": 0, "end": 6}],
                                 duration=6, fps=24, num_frames=144, width=640, height=360))
        pipeline.write_manifests(self.root, rows)
        missing = {"c_i2av", "f_t2av"}

        def judge(row, rank, blind):
            if row["sample_id"] in missing:
                raise ValueError("unavailable during the two-node run")
            dimensions = ("visual", "temporal", "audio") if row["task"] == "t2av" else (
                "visual", "temporal", "audio", "conditioning")
            return {name: {"score": 8, "evidence": "observed"} for name in dimensions}

        with patch.object(omni_score, "serve_omni", side_effect=lambda args, **kw: nullcontext([args.node_rank])) as serve, \
                patch.object(omni_score, "judge", side_effect=judge) as inference, \
                patch.object(score_evidence, "observe_blind", return_value={}), \
                patch.dict("sys.modules", {"cv2": SimpleNamespace(setNumThreads=lambda n: None)}):
            self.assertEqual(self.run_nodes("score"), [1, 1])
            self.assertCountEqual([(row["sample_id"], dt._score_rank(row, 2)) for row in rows],
                                  [(call.args[0]["sample_id"], call.args[1]) for call in inference.call_args_list])
            inference.reset_mock()
            serve.reset_mock()
            retry = missing | {"d_t2av"}
            missing.clear()
            rows = pipeline.read_records(self.root / "dataset.json")
            # This completed task now has a published score but no per-task file.
            (self.root / "a/score_t2av.json").unlink()
            for row in rows:
                if row["sample_id"] == "d_t2av":
                    row["training_prompt"] = "edited after scoring"
            pipeline.write_manifests(self.root, rows)
            self.assertEqual(self.run_nodes("score", num_nodes=4), [0] * 4)
            expected = [(r["sample_id"], dt._score_rank(r, 4)) for r in rows if r["sample_id"] in retry]
            self.assertCountEqual(expected, [(c.args[0]["sample_id"], c.args[1]) for c in inference.call_args_list])
            self.assertCountEqual([1, 2, 3], [c.args[0].node_rank for c in serve.call_args_list])

        published = pipeline.read_records(self.root / "dataset.json")
        self.assertEqual([r["sample_id"] for r in published], [r["sample_id"] for r in rows])
        for row in published:
            self.assertEqual(row["quality"]["fingerprint"], omni_score.fingerprint(row, "test-omni"))
        self.assertEqual(pipeline.read_records(self.root / "report.json")["scoring"]["scored"], len(rows))


if __name__ == "__main__":
    unittest.main()
