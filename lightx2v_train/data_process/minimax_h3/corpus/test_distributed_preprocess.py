from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import distributed_preprocess as distributed
from . import pipeline


class DistributedPreprocessTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.sources = [{"source_id": f"{d}/{i}", "dataset": d, "windows": count}
                        for i, (d, count) in enumerate((("filmbench", 8), ("cinedance", 7), ("goku", 2),
                                                       ("miradata", 2), ("cinedance", 0), ("goku", 0)))]
        pipeline.write_records(self.root / "raw" / "sources.jsonl", self.sources)

    def prepare_sources(self, sources):
        return sorted(({"asset_id": f"{s['source_id']}/{i}", "key": f"{s['source_id']}/{i}", "dataset": s["dataset"]}
                       for s in sources for i in range(s["windows"])), key=lambda s: s["key"])

    def run_two_nodes(self, fail=False, stage="preprocess"):
        media_work, caption_work = {}, {}
        args = SimpleNamespace(root=self.root, local_manifest=None, num_nodes=2, stage=stage)
        barrier = Barrier(2, timeout=10)
        sync = SimpleNamespace(directory=self.root / ".pipeline" / "distributed-run", barrier=lambda label: barrier.wait())
        def run_media(sources, args, *, result_root):
            media_work[args.node_rank] = [s["source_id"] for s in sources]
            samples = self.prepare_sources(sources)
            errors = [{"stage": "media", "source_id": s["source_id"], "error": "decode"}
                      for s in sources if s == self.sources[-1] and fail]
            skipped = [{"stage": "media", "source_id": s["source_id"], "skip_reason": "incomplete"}
                       for s in sources if not s["windows"] and not(fail and s == self.sources[-1])]
            pipeline.publish_media(result_root, samples, errors, skipped)
            return samples, errors, skipped

        def run_caption(samples, args, errors):
            caption_work[args.node_rank] = [s["key"] for s in samples]
            successful = []
            for sample in samples:
                if fail and sample["key"] == "filmbench/0/1":
                    errors.append({"stage": "caption", "key": sample["key"], "error": "incomplete observation"})
                else:
                    successful.append(dict(sample, window_caption=f"caption for {sample['key']}"))
            return successful

        with patch.object(distributed, "run_media", side_effect=run_media), \
                patch.object(distributed, "caption_samples", side_effect=run_caption), \
                ThreadPoolExecutor(max_workers=2) as threads:
            futures = [threads.submit(distributed.distributed_preprocess,
                                      SimpleNamespace(**vars(args), node_rank=rank), sync) for rank in range(2)]
            statuses = [future.result(timeout=15) for future in futures]
        return statuses, media_work, caption_work

    def test_media_assets_and_worker_reports_have_separate_roots(self):
        shard = self.root / "attempt" / "node"
        source = self.sources[0]
        args = SimpleNamespace(root=self.root, devices="cpu", max_pixels=1024)
        ready = Future()
        ready.set_result(([{"key": "example"}], None))
        with patch.object(pipeline, "ProcessPoolExecutor") as pool:
            submit = pool.return_value.__enter__.return_value.submit
            submit.return_value = ready
            pipeline.run_media([source], args, result_root=shard)
            submit.assert_called_once_with(pipeline.prepare_record, source, str(self.root), 1024)
        self.assertEqual(pipeline.read_records(shard / ".pipeline" / "prepared.jsonl"), [{"key": "example"}])
        self.assertFalse((self.root / ".pipeline" / "prepared.jsonl").exists())

    def test_media_stops_scheduling_sources_on_worker_or_dependency_failure(self):
        args = SimpleNamespace(root=self.root, devices="cpu", max_pixels=1024)
        for error in (ModuleNotFoundError("No module named 'transnetv2_pytorch'"), BrokenProcessPool("worker exited")):
            with self.subTest(error=error), patch.object(pipeline, "ProcessPoolExecutor") as pool:
                failed = Future()
                failed.set_exception(error)
                submit = pool.return_value.__enter__.return_value.submit
                submit.return_value = failed
                with self.assertRaises(type(error)) as failure:
                    pipeline.run_media(self.sources, args)
                self.assertIs(failure.exception, error)
                self.assertEqual(submit.call_count, 1)
                self.assertFalse((self.root / ".pipeline" / "prepared.jsonl").exists())

    def test_media_continues_after_damaged_video(self):
        args = SimpleNamespace(root=self.root, devices="cpu", max_pixels=1024)
        bad, good = Future(), Future()
        bad.set_exception(ValueError("decode failed"))
        good.set_result(([{"key": "valid"}], None))
        with patch.object(pipeline, "ProcessPoolExecutor") as pool:
            pool.return_value.__enter__.return_value.submit.side_effect = [bad, good]
            samples, errors, skips = pipeline.run_media(self.sources[:2], args)
        self.assertEqual(samples, [{"key": "valid"}])
        self.assertEqual([error["source_id"] for error in errors], [self.sources[0]["source_id"]])
        self.assertEqual(skips, [])

    def test_every_clip_is_captioned_once_across_nodes_after_media(self):
        statuses, media, captions = self.run_two_nodes()
        all_samples = self.prepare_sources(self.sources)
        keys = [s["key"] for s in all_samples]
        self.assertEqual(statuses, [0, 0])
        for rank in (0, 1):
            self.assertEqual(media[rank], [s["source_id"] for s in self.sources[rank::2]])
            self.assertEqual(captions[rank], keys[rank::2])
        self.assertTrue(any(key.startswith("filmbench/0/") for key in captions[1]))
        work = self.root / ".pipeline"
        self.assertEqual(pipeline.read_records(work / "prepared.jsonl"), all_samples)
        self.assertEqual([s["key"] for s in pipeline.read_records(work / "captioned.jsonl")], keys)
        self.assertEqual(pipeline.read_records(work / "caption_report.json"),
                         {"prepared": 19, "selected": 19, "captioned": 19, "media_version": pipeline.PIPELINE_VERSION})
        self.assertEqual(len(pipeline.read_records(self.root / "logs" / "media_skipped.jsonl")), 2)

    def test_all_windows_above_one_hundred_thousand_reach_the_caption_shards(self):
        total = 100_003
        nodes = [self.root / "node-0", self.root / "node-1"]
        for rank, node in enumerate(nodes):
            rows = ({"key": index} for index in range(rank, total, 2))
            pipeline.publish_media(node, rows, [], [])
        distributed.distribute_captions(self.root, nodes)
        for rank, node in enumerate(nodes):
            keys = [row["key"] for row in pipeline.iter_jsonl(node / "caption_inputs.jsonl")]
            self.assertEqual(keys, list(range(rank, total, 2)))

    def test_caption_only_shards_prepared_windows_and_preserves_media_report(self):
        windows = self.prepare_sources(self.sources)
        media_errors = [{"stage": "media", "source_id": "damaged", "error": "decode"}]
        pipeline.publish_media(self.root, windows, media_errors, [])
        (self.root / "raw" / "sources.jsonl").unlink()
        statuses, media, captions = self.run_two_nodes(stage="caption")
        keys = [s["key"] for s in windows]
        self.assertEqual(media, {})
        self.assertEqual(captions, {rank: keys[rank::2] for rank in (0, 1)})
        self.assertEqual(statuses, [0, 0])
        captioned = pipeline.read_records(self.root / ".pipeline" / "captioned.jsonl")
        self.assertEqual([s["key"] for s in captioned], keys)
        self.assertEqual(pipeline.read_records(self.root / "logs" / "media_errors.jsonl"), media_errors)

    def test_caption_only_requires_current_segmentation_version(self):
        pipeline.publish_media(self.root, [], [], [])
        (self.root / ".pipeline" / "media_version.json").write_text("-1")
        with self.assertRaisesRegex(ValueError, "current segmentation format"):
            self.run_two_nodes(stage="caption")

    def test_both_nodes_report_media_and_caption_errors(self):
        statuses, _, _ = self.run_two_nodes(fail=True)
        self.assertEqual(statuses, [1, 1])
        logs = self.root / "logs"
        self.assertEqual([e["source_id"] for e in pipeline.read_records(logs / "media_errors.jsonl")],
                         [self.sources[-1]["source_id"]])
        self.assertEqual([e["key"] for e in pipeline.read_records(logs / "caption_errors.jsonl")], ["filmbench/0/1"])
        self.assertEqual(len(pipeline.read_records(logs / "media_skipped.jsonl")), 1)
        self.assertEqual(pipeline.read_records(self.root / ".pipeline" / "caption_report.json")["captioned"], 18)
