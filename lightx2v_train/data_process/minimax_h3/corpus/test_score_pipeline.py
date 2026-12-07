"""Exercise the score CLI and the handoff from the final task rewriters."""

from contextlib import nullcontext, redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from . import pipeline


class ScorePipelineTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.records = [
            {"sample_id": "a_t2av", "asset_id": "a", "task": "t2av", "split": "train",
             "training_prompt": "Entering a room.", "quality": None},
            {"sample_id": "a_i2av", "asset_id": "a", "task": "i2av", "split": "train",
             "training_prompt": "Starting from the first frame, enter a room.", "quality": None},
            {"sample_id": "b_ref2av", "asset_id": "b", "task": "ref2av", "split": "review",
             "training_prompt": "The reference subject enters a room.", "quality": None},
        ]

    def run_cli(self, *args):
        with redirect_stdout(io.StringIO()):
            return pipeline.main(["--root", str(self.root), *args])

    def test_score_only_respects_existing_splits_and_drops_stale_scores(self):
        self.records[0]["quality"] = {"score": 2}
        self.records[1]["split"] = "validation"
        pipeline.write_manifests(self.root, self.records)
        # A failed previous score should be replaced by this run's result.
        pipeline.write_records(self.root/"logs/errors.jsonl", [{"stage": "score", "key": "a_t2av"}])

        def grade(records, args, errors):
            records = list(records)
            self.assertEqual(len(records), 3)
            self.assertTrue(all(row["quality"] is None for row in records))
            for row in records:
                if row["task"] == "i2av":
                    errors.append({"stage": "score", "key": row["sample_id"], "error": "unavailable"})
                else:
                    row["quality"] = {"score": 0 if row["task"] == "t2av" else 8}
            return records

        with patch.object(pipeline, "rewrite_local", side_effect=AssertionError("unnecessary rewrite")), \
                patch(f"{pipeline.__package__}.omni_score.iter_scored_records", side_effect=grade) as scorer:
            self.assertEqual(self.run_cli("--stage", "score"), 1)
        scorer.assert_called_once()
        fl, ref = self.root/"fl2av_dataset", self.root/"ref2av_dataset"
        self.assertEqual(pipeline.read_records(fl/"dataset.json")[0]["quality"]["score"], 0)
        self.assertIsNone(pipeline.read_records(fl/"validation.json")[0]["quality"])
        self.assertEqual(pipeline.read_records(ref/"review.json")[0]["quality"]["score"], 8)
        errors = pipeline.read_records(self.root/"logs/score_errors.jsonl")
        self.assertEqual([row["key"] for row in errors], ["a_i2av"])
        self.assertEqual(pipeline.read_records(self.root/"logs/errors.jsonl"), errors)
        scoring = pipeline.read_records(self.root/"report.json")["scoring"]
        self.assertEqual((scoring["scored"], scoring["unscored"], scoring["mean_score"]), (2, 1, 4))

    def test_default_pipeline_scores_both_families_in_one_wave(self):
        samples = [{"asset_id": a, "duration_bucket": 6, "has_audio": True} for a in ("a", "b")]
        pipeline.write_records(self.root/"sources.jsonl", [])

        def grade(records, args, errors):
            records = list(records)
            self.assertEqual(records, self.records)
            # The rewrite checkpoint is already usable if GPU scoring is interrupted.
            published = pipeline.load_rewritten_records(self.root)
            self.assertEqual({r["sample_id"] for r in published}, {r["sample_id"] for r in records})
            return [dict(r, quality={"score": 7}) for r in records]

        with patch.object(pipeline, "run_media", return_value=(samples, [], [])), \
                patch(f"{pipeline.__package__}.omni_caption.caption_samples", return_value=samples), \
                patch.object(pipeline, "rewrite_local", return_value=self.records), \
                patch(f"{pipeline.__package__}.omni_score.iter_scored_records", side_effect=grade) as scorer:
            self.assertEqual(self.run_cli("--local-manifest", str(self.root/"sources.jsonl")), 0)
        scorer.assert_called_once()
        report = pipeline.read_records(self.root/"report.json")
        self.assertEqual((report["manifest_records"], report["scoring"]["scored"]), (3, 3))
        self.assertEqual(pipeline.read_records(self.root/"ref2av_dataset/review.json")[0]["quality"]["score"], 7)

    def test_score_cli_resumes_final_scores_and_regrades_edited_prompt(self):
        from . import omni_score, score_evidence

        clip_dir = self.root / "fl2av_dataset" / "data" / "window"
        clip_dir.mkdir(parents=True)
        video, image = clip_dir / "video.mp4", clip_dir / "first.jpg"
        video.write_bytes(b"original encoded window")
        image.write_bytes(b"first frame")
        old = {"rubric_version": "av-alignment-v1", "fingerprint": "obsolete", "score": 10}
        rows = self.records[:2]
        for row in rows:
            row.update(teacher_video=str(video), image=str(image), duration=5, fps=24, num_frames=120,
                       width=160, height=96, shots=[{"start": 0, "end": 5}],
                       prompt_path=str(clip_dir / f"prompt_{row['task']}.txt"), quality=old)
            pipeline.atomic_json(clip_dir / f"score_{row['task']}.json", old)
        pipeline.write_manifests(self.root, rows)

        def grade(row, endpoint, evidence):
            self.assertEqual(evidence, {"visible": "entered a room"})
            dimensions = ["visual", "temporal", "audio"]
            if row["task"] == "i2av":
                dimensions.append("conditioning")
            return {name: {"score": 8, "evidence": "visible in clip"} for name in dimensions}

        with patch.object(omni_score, "serve_omni", side_effect=lambda *a, **k: nullcontext(["test"])) as serve, \
                patch.object(score_evidence, "observe_blind", return_value={"visible": "entered a room"}) as observe, \
                patch.object(omni_score, "judge", side_effect=grade) as judge:
            self.assertEqual(self.run_cli("--stage", "score"), 0)
            self.assertEqual((serve.call_count, observe.call_count, judge.call_count), (1, 1, 2))
            published = pipeline.read_records(self.root / "fl2av_dataset" / "dataset.json")
            self.assertTrue(all(r["quality"]["rubric_version"] == omni_score.RUBRIC_VERSION for r in published))
            (clip_dir / "score_t2av.json").unlink()
            invalid = dict(published[1]["quality"], dimensions={})
            pipeline.atomic_json(clip_dir / "score_i2av.json", invalid)
            self.assertEqual(self.run_cli("--stage", "score"), 0)
            self.assertEqual((serve.call_count, observe.call_count, judge.call_count), (1, 1, 2))
            for row in published:
                self.assertEqual(pipeline.read_records(clip_dir / f"score_{row['task']}.json"), row["quality"])

            published[0]["training_prompt"] += " They close the door."
            pipeline.write_manifests(self.root, published)
            self.assertEqual(self.run_cli("--stage", "score"), 0)
            self.assertEqual((serve.call_count, observe.call_count, judge.call_count), (2, 2, 3))
            video.write_bytes(b"replacement window")
            self.assertEqual(self.run_cli("--stage", "score"), 0)
            self.assertEqual((serve.call_count, observe.call_count, judge.call_count), (3, 3, 5))
