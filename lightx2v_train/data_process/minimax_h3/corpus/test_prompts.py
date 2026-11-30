import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from .local_rewriter import build_request
from .prompts import TokenHubRewriter, build_rewrite_payload, finalize_rewrite, render_cinedance_excerpt, render_prompt
from .segments import slice_annotations


class PromptRequestTests(unittest.TestCase):
    def setUp(self):
        source = {
            "shots": [
                {"id": 4, "start": 0, "end": 3, "text": "Before the clip."},
                {"id": 5, "start": 3, "end": 5, "text": "<char1> watches quietly as in shot 4.", "audio": "Rain on glass."},
                {"id": 6, "start": 5, "end": 10, "text": 'He exits shouting "Outside dialogue."',
                 "shot_type": {"scale": "medium shot"}, "audio_prompt": "A door slams at the end."}
            ],
            "characters": [{"id": "<char1>", "description": "Woman in black."}],
            "transcript": [{"start": 4, "end": 4.5, "char": "<char1>", "text": "In window."},
                           {"start": 6, "end": 9, "char": "<char1>", "text": "Crosses the cut."}]
        }
        self.sample = dict(slice_annotations(source, {"start": 3, "end": 8}), dataset="cinedance", family="fl2av",
                           task="i2av", width=832, height=480, fps=24, num_frames=120, reference_images=[],
                           has_audio=True, shot_timing_origin="source_annotation", first_frame="/nonexistent",
                           caption_frames=[{"time": 0.0, "path": "/nonexistent"}], original_prompt="Whole-video prompt.")
        self.body = {"shot_descriptions": [{"index": 1, "text": "The woman listens."},
                                          {"index": 2, "text": "A medium shot follows."}],
                     "overall_soundscape": "Rain.", "non_diegetic_music": "Unspecified."}

    def test_rewriter_and_both_prompt_versions_share_local_intervals(self):
        payload = build_rewrite_payload(self.sample)
        self.assertEqual(payload["task"], "i2av")
        self.assertTrue(payload["first_frame_conditioned"])
        self.assertEqual((payload["width"], payload["height"], payload["num_frames"], payload["encoded_duration"]),
                         (832, 480, 120, 5))
        text = json.dumps(payload)
        for excluded in ("Before the clip", "Whole-video prompt", "Outside dialogue", "Crosses the cut", "door slams", "shot 4"):
            self.assertNotIn(excluded, text)
        self.assertIn("In window.", text)
        self.assertIn("<char1>", text)
        self.assertIn("medium shot", text)
        intervals = ["Shot 1 [0.000s-2.000s]", "Shot 2 [2.000s-5.000s]"]
        original = render_cinedance_excerpt(self.sample)
        enhanced = render_prompt(self.body, self.sample["shots"], "i2av", show_intervals=True)
        for interval in intervals:
            self.assertIn(interval, original)
            self.assertIn(interval, enhanced)

    def test_local_and_api_send_seed_and_only_text_for_cinedance(self):
        with patch("secrets.randbits", side_effect=[11, 22]):
            local = build_request(self.sample, "H3", 512)
            with TemporaryDirectory() as tmp:
                guide = Path(tmp) / "guide"
                guide.write_text("H3 guide")
                guides = {"revision": "version", "files": {"base": {"path": str(guide), "sha256": "hash"}}}
                response = Mock(ok=True, status_code=200)
                response.json.return_value = {"choices": [{"message": {"content": json.dumps(dict(self.body, shot_descriptions=[{"index": 1, "text": "concise"}, {"index": 2, "text": "detailed"}]))}}]}
                with patch.dict(os.environ, TOKENHUB_API_KEY="unused"), patch("requests.post", return_value=response) as post:
                    _, provenance = TokenHubRewriter(guides, "model", "http://unused").rewrite(self.sample)
                api = post.call_args[1]["json"]
        self.assertEqual((local["seed"], api["seed"], provenance["seed"]), (11, 22, 22))
        for request in (local, api):
            self.assertGreater(request["temperature"], 0)
            content = request["messages"][1]["content"]
            self.assertEqual([item["type"] for item in content], ["text"])
            self.assertEqual(json.loads(content[0]["text"])["task"], "i2av")

    def test_first_frame_is_conditioning_input_only_for_i2av(self):
        with patch(f"{build_request.__module__}.scaled_image", return_value={"type": "image_url"}) as image:
            for task in ("t2av", "i2av"):
                sample = dict(self.sample, dataset="goku", task=task, caption_frames=[])
                content = build_request(sample, "H3", 512)["messages"][1]["content"]
                self.assertEqual(json.loads(content[0]["text"])["task"], task)
                self.assertEqual(len(content), 3 if task == "i2av" else 1)
            image.assert_called_once_with(self.sample["first_frame"])

    def test_offscreen_voice_keeps_identity_without_inventing_dialogue_or_music(self):
        sample = dict(self.sample, transcript=[], shots=[dict(self.sample["shots"][0], audio="",
                      text="A man waits. From off-screen, <char2> softly begins a sentence.")])
        draft = dict(self.body, overall_soundscape="Everything is completely silent.", non_diegetic_music="Piano.",
                     shot_descriptions=[{"index": 1, "text": "A man waits. A voice (S1) says <d>[English] Hi!</d>"}])
        result = finalize_rewrite(draft, sample)
        self.assertEqual(result["overall_soundscape"], "From off-screen, (S2) softly begins a sentence.")
        self.assertIn(result["overall_soundscape"], result["shot_descriptions"][0]["text"])
        self.assertIn("Unspecified", result["non_diegetic_music"])
        self.assertNotIn("(S1)", str(result))
        self.assertNotIn("Hi!", str(result))
        sample["shots"][0]["text"] = 'A sign reads "Silence".'
        draft["shot_descriptions"][0]["text"] = 'A sign reads "Silence".'
        result = finalize_rewrite(draft, sample)
        self.assertEqual(result["shot_descriptions"][0]["text"], 'A sign reads "Silence".')
        self.assertIn("Unspecified", result["overall_soundscape"])

    def test_extractive_grounding_one_frame_visual_tolerance_only(self):
        src = {"shots": [{"id": 1, "start": 0, "end": 2.0,
                          "detailed_caption": "<char1> stands by the spaceship. A blue light glows on its hull.",
                          "characters": ["<char1>"], "audio": 'A voice says "future quote".'},
                         {"id": 2, "start": 2, "end": 7,
                          "shot_description": "A medium shot frames her hands before she runs away.",
                          "detailed_caption": "She jumps on a horse and rides away.",
                          "audio": 'A voice says "bye".'}],
               "characters": [{"id": "<char1>", "identity_label": "tall pilot"}]}
        sample = dict(self.sample, **slice_annotations(src, {"start": 1/24, "end": 3.5}),
                      provenance={"visual": {"style": "A cel-shaded animation."}})
        draft = dict(self.body, shot_descriptions=[{"index": 1, "text": "detailed"}, {"index": 2, "text": "concise"}])
        result = finalize_rewrite(draft, sample, require_cine_selection=True)
        text = str(result)
        for expected in ("spaceship", "pilot", "cel-shaded", "frames her hands", "blue light"):
            self.assertIn(expected, text)
        for absent in ("future quote", "bye", "horse", "runs away"):
            self.assertNotIn(absent, text)
        wrong = dict(draft, shot_descriptions=[{"index": 1, "text": "An office scene."}, draft["shot_descriptions"][1]])
        with self.assertRaisesRegex(ValueError, "selection"):
            finalize_rewrite(wrong, sample, require_cine_selection=True)
        self.assertNotIn("office", str(finalize_rewrite(wrong, sample)))

    def test_soundtrack_uses_retained_utterances_and_only_scoped_music(self):
        sample = dict(self.sample, shots=[dict(self.sample["shots"][0], audio="Background music evokes early 2000s pop."),
                                         self.sample["shots"][1]])
        result = finalize_rewrite(self.body, sample)
        self.assertIn("early 2000s pop", result["non_diegetic_music"])
        self.assertIn("(S1) says “In window.”", result["shot_descriptions"][0]["text"])
        self.assertIn("(S1) is audible", result["shot_descriptions"][1]["text"])
        text = render_prompt(result, sample["shots"], "i2av", show_intervals=True)
        self.assertNotIn("Crosses the cut", text)
        self.assertNotIn("door slams", text)


if __name__ == "__main__":
    unittest.main()
