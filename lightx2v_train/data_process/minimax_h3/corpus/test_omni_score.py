import base64
from contextlib import nullcontext
from concurrent.futures import ThreadPoolExecutor
import errno
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from . import omni_score as scoring
from . import score_evidence as evidence


class OmniScoreTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.video = self.root / "video.mp4"
        self.video.write_bytes(b"real target bytes")
        self.record = {
            "sample_id": "s_t2av", "task": "t2av", "training_prompt": "A dog barks as it runs.",
            "prompt_path": str(self.root / "prompt_t2av.txt"), "teacher_video": str(self.video),
            "duration": 124 / 24, "num_frames": 124, "fps": 24, "width": 1344, "height": 768,
            "shots": [{"start": 0, "end": 124 / 24, "text": "ANNOTATION IS NOT EVIDENCE"}],
        }
        self.args = SimpleNamespace(omni_model="Qwen/test", omni_concurrency=2)
        self.result = {name: {"score": score, "evidence": "具体片段证据"} for name, score in
                       [("visual", 8), ("temporal", 10), ("audio", 2)]}

    def test_content_hash_changes_for_final_prompt_video_and_ordered_references(self):
        one, two = self.root / "a.png", self.root / "b.png"
        one.write_bytes(b"first")
        two.write_bytes(b"second")
        row = dict(self.record, task="ref2av", reference_images=[one, two])
        before = scoring.fingerprint(row, "test")
        self.assertEqual(scoring.fingerprint(dict(row, prompt={"window": "different draft"}), "test"), before)
        for fields in [{"training_prompt": "new prompt"}, {"reference_images": [two, one]}]:
            self.assertNotEqual(scoring.fingerprint(dict(row, **fields), "test"), before)
        one.write_bytes(b"third")
        self.assertNotEqual(scoring.fingerprint(row, "test"), before)
        one.write_bytes(b"first")
        self.video.write_bytes(b"replaced soundtrack")
        self.assertNotEqual(scoring.fingerprint(row, "test"), before)
        with patch.object(evidence, "BLIND", "updated blind observer prompt"):
            changed = scoring.fingerprint(row, "test")
        self.assertNotEqual(changed, scoring.fingerprint(row, "test"))

    def test_extended_budget_only_after_two_incomplete_drafts(self):
        def simulate(reasons, **options):
            requests = []
            replies = iter(reasons)

            def post(url, json, timeout):
                requests.append((json["max_tokens"], json.get("seed"), json["temperature"]))
                reason = next(replies)
                result = Mock(ok=True)
                result.json.return_value = {"choices": [{"finish_reason": reason, "message": {
                    "content": '{"done":true}' if reason == "stop" else "{"
                }}]}
                return result

            session = Mock(post=post)
            if reasons[-1] == "stop":
                self.assertEqual(scoring.call(session, "endpoint", "Observe.", [], {}, seed=0, max_tokens=500,
                                              **options), {"done": True})
            else:
                with self.assertRaisesRegex(ValueError, "Incomplete Omni response"):
                    scoring.call(session, "endpoint", "Observe.", [], {}, seed=0, max_tokens=500, **options)
            return requests

        previous = [(500, 0, 0), (500, 37, .35)]
        self.assertEqual(simulate(["length", "length"]), previous)
        self.assertEqual(simulate(["length", "stop"], length_retry_tokens=1200), previous)
        extended = [*previous, (1200, 41, .35)]
        self.assertEqual(simulate(["length", "length", "stop"], length_retry_tokens=1200), extended)
        self.assertEqual(simulate(["length"] * 3, length_retry_tokens=1200), extended)
        self.assertEqual(simulate(["content_filter"], length_retry_tokens=1200), previous[:1])

    def test_task_inputs_and_scores(self):
        result = scoring.quality(self.result, "test", "digest")
        self.assertEqual(result["score"], 6.4)
        self.assertEqual(len(result["reasons"]), 2)
        self.assertFalse(any(reason.startswith("temporal") for reason in result["reasons"]))
        extra = dict(self.result, conditioning={"score": 0, "evidence": "首帧中的主体不同"})
        self.assertEqual(scoring.quality(extra, "test", "digest")["score"], 5.8)
        for value in (True, 11, 6.9, -1):
            with self.assertRaises(ValueError):
                scoring.checked_dimensions({"audio": {"score": value, "evidence": "声音"}}, ["audio"])
        with self.assertRaises(ValueError):
            scoring.conditions(dict(self.record, task="ref2av", reference_images=[]))

    def test_judge_reads_video_independent_wav_and_actual_refs(self):
        row = dict(self.record, task="ref2av", reference_images=["r2.png", "r1.png"])
        with patch.object(scoring, "image_panel", return_value=b"actual panel") as panel, patch.object(
            scoring.subprocess, "run", return_value=SimpleNamespace(stdout=b"actual wav")
        ) as wav, patch.object(scoring, "call", side_effect=[
            {"visual": self.result["visual"], "temporal": self.result["temporal"],
             "conditioning": {"score": 7, "evidence": "图2比视频中的手包小"}},
            {"audio": self.result["audio"]},
        ]) as http:
            score = scoring.judge(row, "http://test/v1", {"last_frame": "A bag is visible."})
        self.assertEqual(score["conditioning"]["score"], 7)
        panel.assert_called_once_with(["r2.png", "r1.png"])
        self.assertIn(str(self.video), wav.call_args.args[0])
        vis, aud = http.call_args_list
        self.assertEqual(vis.kwargs["media_io_kwargs"]["video"]["num_frames"], 42)
        self.assertEqual(vis.kwargs["mm_processor_kwargs"]["fps"], 8)
        for call, k, real in [(vis, "video", self.video.read_bytes()),
                              (vis, "image", b"actual panel"), (aud, "audio", b"actual wav")]:
            parts = call.args[3]
            url = next(p for p in parts if p["type"] == k + "_url")[k + "_url"]["url"]
            self.assertEqual(base64.b64decode(url.split(",", 1)[1]), real)
            self.assertEqual(json.loads(parts[-1]["text"])["candidate"], row["training_prompt"])
            self.assertNotIn("ANNOTATION IS NOT EVIDENCE", str(parts))
            self.assertNotIn("shots_s", str(parts))
        self.assertEqual([p["type"] for p in aud.args[3]], ["audio_url", "text"])

    def test_cache_skips_service_and_failed_update_leaves_no_stale_manifest_score(self):
        errors = []
        sidecar = self.root / "score_t2av.json"
        with patch.object(scoring, "serve_omni", return_value=nullcontext(["http://test/v1"])) as server, patch.object(
            scoring, "judge", return_value=self.result
        ) as judge, patch.object(evidence, "observe_blind", return_value={"actions": "dog runs"}) as observe, patch.dict(
            "sys.modules", {"cv2": Mock()}
        ):
            scoring.score_records([self.record], self.args, errors)
            self.assertEqual(self.record["quality"], json.loads(sidecar.read_text()))
            scoring.score_records([self.record], self.args, errors)
            self.assertEqual(judge.call_count, 1)
            self.assertEqual(server.call_count, 1)
            self.record["training_prompt"] = "Someone sings."
            server.return_value = nullcontext(["http://test/v1"])
            judge.side_effect = ValueError("uncertain malformed result")
            result = scoring.score_records([self.record], self.args, errors)
            self.assertIsNone(result[0]["quality"])
            self.assertEqual(errors[-1]["stage"], "score")
            self.assertEqual(observe.call_count, 2)
            self.assertFalse((self.root / "score_blind_visual.json").exists())
            self.assertNotEqual(json.loads(sidecar.read_text())["fingerprint"],
                                scoring.fingerprint(self.record, self.args.omni_model))

    def test_first_clip_is_scored_before_next_clip_is_hashed(self):
        self.args.omni_concurrency = 1
        second_dir = self.root / "second"
        second_dir.mkdir()
        second_video = second_dir / "video.mp4"
        second_video.write_bytes(b"another clip")
        second = dict(self.record, sample_id="second", teacher_video=str(second_video),
                      prompt_path=str(second_dir / "prompt_t2av.txt"))
        errors = []
        digest = scoring.file_digest

        def check_order(path):
            if Path(path) == second_video:
                self.assertTrue((self.root / "score_t2av.json").is_file())
            return digest(path)

        with patch.object(scoring, "file_digest", side_effect=check_order), patch.object(
            scoring, "serve_omni", return_value=nullcontext(["test"])
        ), patch.object(scoring, "judge", return_value=self.result), patch.object(
            evidence, "observe_blind", return_value={}
        ), patch.dict("sys.modules", {"cv2": Mock()}):
            scoring.score_records([self.record, second], self.args, errors)
        self.assertFalse(errors)
        self.assertIsNotNone(second["quality"])

    def test_visual_observation_deduplicated_across_simultaneous_tasks(self):
        blind_cache = evidence.BlindEvidenceCache("model")
        t2av = self.record
        i2av = dict(t2av, task="i2av", sample_id="s_i2av", training_prompt="The very different I2AV prompt.")
        with patch.object(evidence, "observe_blind", return_value={"actions": "dog runs"}) as observe:
            with ThreadPoolExecutor(max_workers=2) as workers:
                results = list(workers.map(lambda row: blind_cache.get(row, "clip_hash", "test_endpoint"),
                                          [t2av, i2av]))
            self.assertEqual(results[0], results[1])
            self.assertEqual(observe.call_count, 1)
            blind_cache.get(t2av, "new_video_hash", "test_endpoint")
            self.assertEqual(observe.call_count, 2)

    def test_stream_reads_legacy_blind_once_and_reuses_video_hash_for_siblings(self):
        model = self.args.omni_model
        clip_hash = scoring.file_digest(self.video)
        identity = [evidence.rubric_signature(), model, clip_hash, self.record["fps"], self.record["num_frames"],
                    [(s["start"], s["end"]) for s in self.record["shots"]]]
        blind_path = self.root / "score_blind_visual.json"
        blind = {"actions": "dog runs"}
        blind_path.write_text(json.dumps({"fingerprint": hashlib.sha256(json.dumps(identity).encode()).hexdigest(),
                                          "observation": blind}))
        image = self.root / "first.jpg"
        image.write_bytes(b"image")
        sibling = dict(self.record, sample_id="s_i2av", task="i2av", image=str(image))
        with patch.object(scoring, "serve_omni", return_value=nullcontext(["test"])), patch.object(
            scoring, "judge", return_value=self.result
        ) as judge, patch.object(evidence, "observe_blind") as observe, patch.object(
            scoring, "file_digest", wraps=scoring.file_digest
        ) as digest, patch.dict("sys.modules", {"cv2": Mock()}):
            graded = list(scoring.iter_scored_records(iter([self.record, sibling]), self.args, []))
        self.assertEqual([r["sample_id"] for r in graded], ["s_t2av", "s_i2av"])
        self.assertEqual([args[0] for args, _ in digest.call_args_list].count(str(self.video)), 1)
        self.assertTrue(all(c.args[2] == blind for c in judge.call_args_list))
        observe.assert_not_called()

    def test_stream_stops_when_score_storage_is_full(self):
        errors = []
        with patch.object(scoring, "serve_omni", return_value=nullcontext(["test"])), patch.object(
            scoring, "judge", return_value=self.result
        ), patch.object(evidence, "observe_blind", return_value={}), patch.object(
            scoring, "atomic_json", side_effect=OSError(errno.ENOSPC, "No space left on device")
        ), patch.dict("sys.modules", {"cv2": Mock()}):
            with self.assertRaises(OSError) as raised:
                list(scoring.iter_scored_records([self.record], self.args, errors))
        self.assertEqual(raised.exception.errno, errno.ENOSPC)
        self.assertFalse(errors)

    def test_failed_atomic_score_write_preserves_last_complete_json(self):
        directory = self.root / "nested"
        final = directory / "score_t2av.json"
        scoring.atomic_json(final, {"score": 8}, compact=True)
        self.assertEqual(final.read_text(), '{"score":8}\n')
        with patch.object(Path, "replace", side_effect=OSError(errno.ENOSPC, "storage full")):
            with self.assertRaises(OSError):
                scoring.atomic_json(final, {"score": 6}, compact=True)
        self.assertEqual(list(directory.iterdir()), [final])
        self.assertEqual(json.loads(final.read_text()), {"score": 8})

    def test_stream_yields_cached_prefix_and_reports_errors_in_input_order(self):
        cached = dict(self.record)
        cached_path = self.root / "score_t2av.json"
        cached_path.write_text(json.dumps(scoring.quality(
            self.result, self.args.omni_model, scoring.fingerprint(cached, self.args.omni_model))))
        failed = dict(self.record, sample_id="judge-fails")
        missing = dict(self.record, sample_id="file-missing", teacher_video=str(self.root / "absent.mp4"))
        errors = []
        with patch.object(scoring, "serve_omni", return_value=nullcontext(["test"])) as server, patch.object(
            scoring, "judge", side_effect=ValueError("judge failed")
        ), patch.object(evidence, "observe_blind", return_value={}), patch.dict("sys.modules", {"cv2": Mock()}):
            graded = scoring.iter_scored_records(iter([cached, failed, missing]), self.args, errors)
            self.assertIs(next(graded), cached)
            server.assert_not_called()
            self.assertIs(next(graded), failed)
            self.assertEqual([e["key"] for e in errors], ["judge-fails"])
            self.assertIs(next(graded), missing)
            self.assertEqual([e["key"] for e in errors], ["judge-fails", "file-missing"])
            self.assertEqual(list(graded), [])

    def test_motion_accepts_consistent_distributed_displacement_and_abstains_on_blank_frames(self):
        import numpy as np
        rng = np.random.default_rng(18)
        image = rng.integers(0, 255, (160, 240), dtype=np.uint8)
        frames = {i: np.roll(image, -6 * i, axis=1) for i in range(6)}
        directions = evidence.stable_drift(frames, list(frames))
        self.assertEqual(len(directions), 1)
        self.assertTrue(directions[0].startswith("left"))
        flat = dict.fromkeys(frames, np.zeros_like(image))
        self.assertEqual(evidence.stable_drift(flat, list(flat)), [])


if __name__ == "__main__":
    unittest.main()
