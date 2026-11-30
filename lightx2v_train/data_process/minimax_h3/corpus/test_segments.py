"""Pure-Python segmentation tests; the optional scene test uses local FFmpeg."""

import copy
import importlib.util
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


_SPEC = importlib.util.spec_from_file_location("corpus_segments_under_test", Path(__file__).with_name("segments.py"))
segments = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(segments)


class ParseShotPromptTests(unittest.TestCase):
    def test_first_complete_sequence_ignores_split_examples(self):
        full = """Characters:
<char1>: A person wearing a jacket.
<char2>: A person wearing a shirt.

Shots:
Shot 1 [0.00s-2.00s]: <char1> looks right.
Shot 2 [2.04s-4.63s]: A hand remains still.
Shot 3 [4.67s-7.55s]: <char1> listens.
Shot 4 [7.59s-10.05s]: <char2> speaks.
Shot 5 [10.09s-12.47s]: <char1> reacts.
Shot 6 [12.51s-16.81s]: <char2> looks down.
"""
        prompt = full + "\nCharacters:\n<char1>: Repeated person.\nShots:\nShot 1 [0s-2s]: Duplicate.\n"
        prompt += "Characters:\n<char2>: Repeated person.\nShots:\nShot 4 [7.59s-10.05s]: Another duplicate."
        parsed = segments.parse_shot_prompt(prompt)
        self.assertEqual(len(parsed["shots"]), 6)
        self.assertEqual(len(parsed["characters"]), 2)
        self.assertEqual(parsed["shots"][-1]["text"], "<char2> looks down.")
        self.assertEqual(parsed["characters"][-1]["description"], "A person wearing a shirt.")
        self.assertNotIn("Duplicate", str(parsed))

    def test_restart_without_section_also_stops(self):
        parsed = segments.parse_shot_prompt("Shot 1 [0-4]: First.\nShot 2 [4-8]: Second.\nShot 1 [0-4]: Example.")
        self.assertEqual([shot["text"] for shot in parsed["shots"]], ["First.", "Second."])

    def test_no_timing_does_not_invent_shots(self):
        self.assertEqual(segments.parse_shot_prompt("A person walks outdoors.")["shots"], [])


class PlanClipWindowsTests(unittest.TestCase):
    def test_night_bokeh_shots_anchor_three_full_windows(self):
        source = {"shots": [
            {"shot_no": i, "start_sec": left, "end_sec": right, "text": f"Shot {i}"}
            for i, (left, right) in enumerate([(0, 2), (2.04, 4.63), (4.67, 7.55),
                                                (7.59, 10.05), (10.09, 12.47), (12.51, 16.81)])
        ]}
        planned = segments.plan_clip_windows(16.81, source["shots"], fps=24, num_frames=124, anchor_shots=True)
        self.assertEqual([(s["source_start_frame"], s["source_end_frame"]) for s in planned],
                         [(0, 124), (112, 236), (242, 366)])
        sliced = [segments.slice_annotations(source, s)["shots"] for s in planned]
        self.assertEqual([[s["source_shot_id"] for s in group] for group in sliced], [[0, 1, 2], [2, 3], [4, 5]])
        for group in sliced:
            self.assertEqual(group[0]["start"], 0)
            self.assertEqual([s["shot_no"] for s in group], list(range(1, len(group) + 1)))
            self.assertTrue(group[-1]["cropped_end"])
            self.assertAlmostEqual(group[-1]["end"], 124 / 24)
        self.assertEqual(sliced[1][0].get("cropped_start", False), False)
        self.assertAlmostEqual(sliced[1][1]["start"], 7.59 - 112 / 24)

    def test_long_shot_and_short_tail(self):
        for shots in ([], [{"start": 0, "end": 27.689}]):
            planned = segments.plan_clip_windows(27.689, shots, fps=24, num_frames=124)
            self.assertEqual([s["source_start_frame"] for s in planned], [0, 135, 270, 405, 540])
            self.assertLessEqual(planned[-1]["end"], 27.689)
        self.assertEqual(segments.plan_clip_windows(5.1, [], fps=24, num_frames=124), [])

    def test_shot_near_end_of_media_must_have_a_complete_window(self):
        planned = segments.plan_clip_windows(10.3, [{"start": 5.2, "end": 10.3}], fps=24, num_frames=124, anchor_shots=True)
        self.assertEqual(len(planned), 1)
        planned = segments.plan_clip_windows(10.3, [{"start": 5.1, "end": 10.3}], fps=24, num_frames=124, anchor_shots=True)
        self.assertEqual([s["source_start_frame"] for s in planned], [0, 122])

    def test_shared_av_interval_begins_on_next_frame(self):
        planned = segments.plan_clip_windows(10.6, [], fps=24, num_frames=124, start_time=.31)
        self.assertEqual([s["source_start_frame"] for s in planned], [8, 137])
        self.assertLessEqual(planned[-1]["end"], .31 + 10.6)

    def test_nearly_ten_and_fifteen_seconds_keep_endings(self):
        for duration, starts in [(10, [0, 116]), (15, [0, 118, 236])]:
            windows = segments.plan_clip_windows(duration, [], fps=24, num_frames=124)
            self.assertEqual([s["source_start_frame"] for s in windows], starts)
            self.assertEqual(windows[-1]["source_end_frame"], duration * 24)

    def test_short_window_prefers_a_complete_utterance(self):
        windows = segments.plan_clip_windows(8, [{"start": 0, "end": 5}], fps=24, num_frames=124,
                                            transcript=[{"start": 3, "end": 8, "text": "A full line."}])
        self.assertEqual(len(windows), 1)
        self.assertEqual(windows[0]["source_end_frame"], 8 * 24)

    def test_short_window_prefers_an_intact_shot(self):
        windows = segments.plan_clip_windows(8, [{"start": 0, "end": 5}, {"start": 5, "end": 8}],
                                            fps=24, num_frames=124)
        self.assertEqual(windows[0]["source_start_frame"], 0)

    def test_long_source_has_bounded_windows_covering_start_and_end(self):
        windows = segments.plan_clip_windows(640, [], fps=24, num_frames=124)
        self.assertEqual(len(windows), 12)
        self.assertEqual(windows[0]["source_start_frame"], 0)
        self.assertEqual(windows[-1]["source_end_frame"], 640 * 24)
        self.assertTrue(all(a["end"] < b["start"] for a, b in zip(windows, windows[1:])))

    def test_invalid_rates(self):
        with self.assertRaises(ValueError):
            segments.plan_clip_windows(10, [], fps=0, num_frames=124)
        with self.assertRaises(ValueError):
            segments.plan_clip_windows(10, [], fps=24, num_frames=0)


class SliceAnnotationsTests(unittest.TestCase):
    def test_actual_cut_origin_preserves_gaps_and_reindexes_shots(self):
        record = {
            "characters": [{"id": "<char1>"}, {"id": "<char2>"}],
            "shots": [
                {"id": 3, "start_sec": 4.67, "end_sec": 7.55, "text": "Listens."},
                {"id": 4, "start_sec": 7.59, "end_sec": 10.05, "text": "Speaks."},
                {"id": 5, "start_sec": 10.09, "end_sec": 12.47, "text": "Reacts."},
                {"id": 6, "start_sec": 12.51, "end_sec": 16.81, "text": "Looks down."},
            ],
            "transcript": [{"start": 8, "end": 9, "speaker": "speaker_2", "text": "안녕하세요."}],
            "speakers": {"speaker_2": {"character": "<char2>", "segments": [{"start": 8, "end": 9}]}},
            "audio": {"path": "source.wav", "start": 0, "end": 16.81},
        }
        before = copy.deepcopy(record)
        local = segments.slice_annotations(record, {"start": 7.59, "end": 16.81})
        self.assertEqual(record, before)
        self.assertEqual([shot["id"] for shot in local["shots"]], [1, 2, 3])
        self.assertEqual([shot["source_shot_id"] for shot in local["shots"]], [4, 5, 6])
        self.assertEqual((local["shots"][0]["start"], local["shots"][0]["end"]), (0, 2.46))
        self.assertEqual(local["shots"][1]["start"], 2.5)
        self.assertEqual(local["shots"][0]["end_sec"], 2.46)
        self.assertEqual(local["duration"], 9.22)
        self.assertEqual(local["characters"], before["characters"])
        self.assertEqual(local["transcript"][0]["speaker"], "speaker_2")
        self.assertEqual(local["transcript"][0]["start"], 0.41)
        self.assertEqual(local["speakers"]["speaker_2"]["segments"][0]["start"], 0.41)
        self.assertEqual((local["audio"]["start"], local["audio"]["end"]), (0, 9.22))

    def test_cut_at_previous_shot_end_keeps_annotation_gap(self):
        record = {"shots": [{"id": 4, "start": 7.59, "end": 10.05, "text": "A speaker."}]}
        local = segments.slice_annotations(record, {"start": 7.55, "end": 12})
        self.assertEqual((local["shots"][0]["start"], local["shots"][0]["end"]), (0.04, 2.5))

    def test_crossing_sentence_without_words_keeps_evidence_not_false_transcript(self):
        source = {"shots": [{"id": 7, "start": 0, "end": 20, "text": "A static speaker."}],
                  "transcript": [{"start": 8, "end": 12, "text": "This crosses the cut.", "speaker": "A"}]}
        left = segments.slice_annotations(source, {"start": 0, "end": 10})
        right = segments.slice_annotations(source, {"start": 10, "end": 20})
        for part in (left, right):
            self.assertEqual(part["transcript"][0]["text"], "")
            self.assertEqual(part["transcript"][0]["source_text"], "This crosses the cut.")
            self.assertTrue(part["transcript"][0]["needs_transcription"])
            self.assertTrue(part["transcript"][0]["cropped"])
            self.assertEqual(len(part["cropped_segments"]), 1)
            self.assertTrue(part["shots"][0]["cropped"])
        self.assertEqual((right["transcript"][0]["start"], right["transcript"][0]["end"]), (0, 2))

    def test_word_alignment_filters_text_and_all_nested_times(self):
        source = {"shots": [], "transcript": {"text": "Before after later", "segments": [
            {"start": 8, "end": 13, "text": "Before after later", "speaker": "A", "words": [
                {"start": 8, "end": 9, "word": "Before"},
                {"start": 10, "end": 11, "word": " after"},
                {"start": 12, "end": 13, "word": " later"},
            ]}
        ]}}
        local = segments.slice_annotations(source, {"start": 10, "end": 14})
        sentence = local["transcript"]["segments"][0]
        self.assertEqual(sentence["text"], "after later")
        self.assertEqual(local["transcript"]["text"], "after later")
        self.assertEqual([(word["start"], word["end"]) for word in sentence["words"]], [(0, 1), (2, 3)])
        self.assertNotIn("needs_transcription", sentence)

    def test_touching_boundary_utterance_is_not_duplicated(self):
        source = {"shots": [], "transcript": [{"start": 4, "end": 8, "text": "Finished."}, {"start": 8, "end": 12, "text": "Next."}]}
        local = segments.slice_annotations(source, {"start": 8, "end": 12})
        self.assertEqual(len(local["transcript"]), 1)
        self.assertEqual(local["transcript"][0]["text"], "Next.")
        self.assertEqual(local["cropped_segments"], [])

    def test_untimed_transcript_is_retained_only_as_source_evidence(self):
        for transcript in ("An untimed sentence.", {"text": "An untimed sentence.", "language": "en"}):
            with self.subTest(transcript=transcript):
                local = segments.slice_annotations({"shots": [], "transcript": transcript}, {"start": 8, "end": 12})
                self.assertEqual(local["transcript"]["text"], "")
                self.assertEqual(local["transcript"]["source_text"], "An untimed sentence.")
                self.assertTrue(local["transcript"]["needs_transcription"])


class DetectShotsTests(unittest.TestCase):
    def test_pts_filtering_and_zero_cut_case(self):
        result = subprocess.CompletedProcess([], 0, stderr="[Parsed_showinfo_2] n:0 pts:24 pts_time:1\n[Parsed_showinfo_2] n:1 pts:48 pts_time:2\n")
        with patch.object(segments.subprocess, "run", return_value=result):
            shots = segments.detect_shots("video.mp4", 3)
        self.assertEqual([(shot["start"], shot["end"]) for shot in shots], [(0, 1), (1, 2), (2, 3)])
        self.assertTrue(all(shot["text"] == "" and not shot["is_ground_truth"] for shot in shots))
        with patch.object(segments.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, stderr="")):
            self.assertEqual(len(segments.detect_shots("video.mp4", 3)), 1)

    def test_decoder_failure_does_not_become_a_false_single_shot(self):
        with patch.object(segments.subprocess, "run", return_value=subprocess.CompletedProcess([], 1, stderr="invalid input")):
            with self.assertRaisesRegex(RuntimeError, "invalid input"):
                segments.detect_shots("bad.mp4", 3)

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg is not installed")
    def test_real_scene_cut_from_synthetic_video(self):
        with tempfile.TemporaryDirectory() as directory:
            video = str(Path(directory) / "scenes.mkv")
            subprocess.run([
                "ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=64x64:r=24:d=1",
                "-f", "lavfi", "-i", "color=c=white:s=64x64:r=24:d=1",
                "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0", "-c:v", "ffv1", video,
            ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            shots = segments.detect_shots(video, 2)
        self.assertEqual(len(shots), 2)
        self.assertAlmostEqual(shots[0]["end"], 1, places=2)
        self.assertEqual(shots[1]["start"], shots[0]["end"])
        self.assertEqual(shots[1]["end"], 2)


if __name__ == "__main__":
    unittest.main()
