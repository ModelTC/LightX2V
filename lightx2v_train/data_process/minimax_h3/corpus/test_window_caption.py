import base64
import json
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock
import unittest

from .omni_caption import call, corroborated_speech, shot_inputs
from .pipeline import source_split
from .prompts import build_rewrite_payload, finalize_rewrite
from .segments import audit_annotated_cuts


class WindowCaptionTests(unittest.TestCase):
    def test_rewriter_receives_local_visuals_and_terminology(self):
        sample = dict(
            dataset="filmbench",
            task="t2av",
            width=1344,
            height=768,
            num_frames=124,
            fps=24,
            content_duration=124 / 24,
            duration=124 / 24,
            reference_images=[],
            has_audio=True,
            original_prompt="At the end they enter the house.",
            family="fl2av",
            shots=[dict(start=0, end=2), dict(start=2, end=124 / 24)],
            window_caption=dict(
                shots=["A person rests their hand on the door.", "The door stays shut."],
                source_terms=[],
                speech=[dict(first_shot=1, last_shot=2, speaker="A voice", text="こんにちは。")],
                overall_soundscape="A hum.",
                non_diegetic_music="N/A",
            ),
        )
        request = json.dumps(build_rewrite_payload(sample))
        self.assertNotIn("enter the house", request)
        self.assertIn("door stays shut", request)
        body = {
            "shot_descriptions": [
                {"index": 1, "text": "A hand touches the door."},
                {"index": 2, "text": "The door stays shut."},
            ],
            "overall_soundscape": "Rewriter audio draft.",
            "non_diegetic_music": "Orchestra",
        }
        rendered = finalize_rewrite(body, sample)
        self.assertEqual(rendered["non_diegetic_music"], "N/A")
        self.assertEqual(str(rendered).count("こんにちは。"), 1)

    def test_unconfirmed_words_and_disjoint_speech_do_not_enter_training(self):
        heard = dict(first_shot=1, last_shot=2, speaker="off-screen", text="Bonjour !")
        self.assertEqual(corroborated_speech([heard], [{**heard, "text": "Bonjour."}])[0]["text"], "Bonjour !")
        self.assertEqual(corroborated_speech([heard], [{**heard, "text": "Bonsoir."}]), [])
        self.assertEqual(corroborated_speech([heard], [{**heard, "first_shot": 3, "last_shot": 3}]), [])

    def test_visual_request_contains_only_one_shot_and_its_last_image(self):
        import av
        import numpy as np
        from PIL import Image

        with TemporaryDirectory() as directory:
            path = Path(directory) / "cuts.mp4"
            with av.open(str(path), "w") as movie:
                stream = movie.add_stream("libx264", rate=24)
                stream.width, stream.height = 64, 32
                for level in (20, 20, 48, 180, 180, 220):
                    frame = av.VideoFrame.from_ndarray(np.full((32, 64, 3), level, dtype=np.uint8), format="rgb24")
                    for packet in stream.encode(frame):
                        movie.mux(packet)
                for packet in stream.encode():
                    movie.mux(packet)
            sample = dict(
                video=str(path),
                shots=[dict(start=0, end=3 / 24), dict(start=3 / 24, end=6 / 24)],
                fps=24,
                width=64,
                height=32,
                num_frames=6,
            )
            for (parts, _), expected in zip(shot_inputs(sample), ((20, 20, 48), (180, 180, 220))):
                video = base64.b64decode(parts[0]["video_url"]["url"].split(",")[1])
                with av.open(BytesIO(video)) as movie:
                    actual = [f.to_ndarray(format="rgb24").mean() for f in movie.decode(video=0)]
                np.testing.assert_allclose(actual, expected, atol=5)
                image = base64.b64decode(parts[2]["image_url"]["url"].split(",")[1])
                self.assertAlmostEqual(float(np.asarray(Image.open(BytesIO(image))).mean()), expected[-1], delta=5)

    def test_incomplete_caption_is_retried_and_distinct_audio_has_distinct_cache_salt(self):
        session = Mock()

        def response(reason, content):
            result = Mock(ok=True)
            result.json.return_value = {"choices": [{"finish_reason": reason, "message": {"content": content}}]}
            return result

        session.post.side_effect = [response("length", "{"), response("stop", '{"ok":true}'), response("stop", "{}")]
        media = [{"type": "audio_url", "audio_url": {"url": "data:audio/wav;base64,AAAA"}}]
        self.assertEqual(call(session, "http://localhost/v1", "Listen.", media, {}), {"ok": True})
        first_salt = session.post.call_args.kwargs["json"]["cache_salt"]
        self.assertGreater(session.post.call_args.kwargs["json"]["temperature"], 0)
        media[0]["audio_url"]["url"] = "data:audio/wav;base64,BBBB"
        call(session, "http://localhost/v1", "Listen.", media, {})
        self.assertNotEqual(first_salt, session.post.call_args.kwargs["json"]["cache_salt"])

    def test_misaligned_annotations_are_separate_from_training(self):
        def shots(cuts):
            return [dict(start=a, end=b) for a, b in zip(cuts, cuts[1:])]

        source = shots([0, 2, 4, 6, 8])
        good = audit_annotated_cuts(source, shots([0, 2.02, 4.04, 6.01, 8]))
        bad = audit_annotated_cuts(source, shots([0, 3, 5, 7, 8]))
        self.assertFalse(good["review_required"])
        self.assertEqual(source_split({"shot_timing_audit": bad}), "review")
        self.assertEqual(
            source_split({"source_id": "video1", "dataset": "filmbench", "provenance": {"prompt_uid": "u"}}),
            source_split({"source_id": "video2", "dataset": "filmbench", "provenance": {"prompt_uid": "u"}}),
        )


if __name__ == "__main__":
    unittest.main()
