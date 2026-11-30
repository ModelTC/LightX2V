"""Offline ingestion regression tests; no models, tokens, or network required."""

import csv
from collections import Counter
from contextlib import redirect_stdout
import errno
import hashlib
import importlib.util
import io
import json
import sqlite3
import sys
import tarfile
import tempfile
import time
from types import SimpleNamespace
import unittest
from pathlib import Path
from unittest.mock import Mock, patch


SPEC = importlib.util.spec_from_file_location("corpus_sources", Path(__file__).with_name("sources.py"))
sources = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(sources)


class FakeRepository:
    def __init__(self, root, name="goku", workers=1):
        self.root = root / name
        self.root.mkdir(parents=True, exist_ok=True)
        self.name = name
        self.workers = workers
        self.repo_id = sources.REPOSITORIES[name]
        self.revision = "a" * 40
        self.files = {}
        self.downloads = []
        self.downloaded = self.reused = 0

    def add(self, relative, payload):
        destination = self.root / "files" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(payload)
        self.files[relative] = {"size": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}

    def metadata(self, relative):
        return self.files[relative]

    def download(self, relative, **kwargs):
        self.downloads.append(relative)
        return (self.root / "files" / relative).resolve()

    content_key = sources._Repository.content_key
    provenance = sources._Repository.provenance


def add_tar(repo, relative, members, compressed=False):
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode="w:gz" if compressed else "w") as handle:
        for name, data in members:
            member = tarfile.TarInfo(name)
            member.size = len(data)
            handle.addfile(member, io.BytesIO(data))
    repo.add(relative, output.getvalue())


def annotation(identifier):
    return {
        "video_id": identifier,
        "media": {"duration_sec": 2.0, "has_audio": True},
        "visual": {"detailed_description": "A person waves."},
        "characters": [{"id": "<char1>", "description": "Person"}],
        "scenes": [{"id": "<scene1>", "description": "A room"}],
        "shots": [{"start_sec": 0.0, "end_sec": 2.0, "detailed_caption": "Wave",
                   "audio_prompt": "A greeting", "shot_description": "Medium shot"}],
        "transcript": [{"start_sec": 0.2, "end_sec": 0.7, "text": "Hello", "speaker": "A"}],
    }


class SourceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def pinned_video(self):
        asset = "video/clip.mp4"
        folder = self.root / "filmbench"
        revision = sources.DEFAULT_REVISIONS["filmbench"]
        sources._json_write(folder / "repository.json", {"repo_id": sources.REPOSITORIES["filmbench"], "revision": revision})
        sources._json_write(folder / "files.json", {asset: {"size": 5}})
        destination = folder / "files" / asset
        destination.parent.mkdir(parents=True)
        return sources._Repository("filmbench", self.root), asset, destination

    def test_network_outage_and_closed_client_resume_same_file(self):
        repo, asset, destination = self.pinned_video()
        wrapped = RuntimeError("Hub metadata request failed")
        wrapped.__cause__ = OSError(errno.ENETUNREACH, "Network is unreachable")
        closed = RuntimeError("Cannot send a request, as the client has been closed.")
        partial = destination.with_suffix(".incomplete")
        failures = iter((wrapped, closed))

        def transfer(**kwargs):
            self.assertEqual((kwargs["filename"], kwargs["revision"]), (asset, repo.revision))
            self.assertFalse(kwargs["force_download"])
            if not partial.exists():
                partial.write_bytes(b"vi")
            else:
                self.assertEqual(partial.read_bytes(), b"vi")
            error = next(failures, None)
            if error:
                raise error
            with partial.open("ab") as handle:
                handle.write(b"deo")
            return partial.replace(destination)

        hub = SimpleNamespace(hf_hub_download=Mock(side_effect=transfer))
        with patch.dict(sys.modules, {"huggingface_hub": hub}), patch.object(sources.time, "sleep") as sleep:
            self.assertEqual(repo.download(asset).read_bytes(), b"video")
            self.assertEqual(repo.download(asset), destination)
        self.assertEqual(hub.hf_hub_download.call_count, 3)
        self.assertEqual(sleep.call_count, 2)
        self.assertEqual((repo.downloaded, repo.reused), (1, 1))

    def test_auth_and_disk_errors_do_not_retry_or_expose_request(self):
        from requests import HTTPError, Response

        repo, asset, _ = self.pinned_video()
        secret = "dummy-sensitive-token"
        errors = [OSError(errno.ENOSPC, secret)]
        for status in (401, 403, 404, 407):
            response = Response()
            response.status_code = status
            errors.append(HTTPError(secret, response=response))
        for error in errors:
            with self.subTest(error=type(error).__name__):
                hub = SimpleNamespace(hf_hub_download=Mock(side_effect=error))
                log = io.StringIO()
                with patch.dict(sys.modules, {"huggingface_hub": hub}), patch.object(sources.time, "sleep") as sleep, \
                        redirect_stdout(log), self.assertRaises((RuntimeError, OSError)) as caught:
                    repo.download(asset)
                self.assertEqual(hub.hf_hub_download.call_count, 1)
                sleep.assert_not_called()
                message = str(caught.exception)
                if isinstance(error, HTTPError):
                    self.assertIn(str(error.response.status_code), message)
                self.assertNotIn(secret, log.getvalue() + message)

    def test_http_503_retries_until_budget_is_exhausted(self):
        from requests import HTTPError, Response

        repo, asset, _ = self.pinned_video()
        response = Response()
        response.status_code = 503
        hub = SimpleNamespace(hf_hub_download=Mock(side_effect=HTTPError("sensitive request details", response=response)))
        log = io.StringIO()
        with patch.dict(sys.modules, {"huggingface_hub": hub}), patch.object(sources, "HUB_RETRY_DELAYS", (5, 10)), \
                patch.object(sources.time, "sleep") as sleep, redirect_stdout(log), self.assertRaises(RuntimeError) as caught:
            repo.download(asset)
        self.assertEqual(hub.hf_hub_download.call_count, 3)
        self.assertEqual([wait.args[0] for wait in sleep.call_args_list], [5, 10])
        self.assertIn("503", str(caught.exception))
        self.assertNotIn("sensitive request details", log.getvalue() + str(caught.exception))

    def test_xet_progress_keeps_rate_updates_quiet_and_flushes_final_bytes(self):
        log = io.StringIO()
        with redirect_stdout(log), sources._DownloadBytes("clip.mp4", total=100) as bar:
            bar.update(40)
            bar.set_postfix_str("  20 B/s  ", refresh=False)
            self.assertEqual(log.getvalue(), "")
            bar.refresh()
            self.assertIn("40 B / 100 B (40.0%) · 20 B/s", log.getvalue())
            bar.update(60)
            bar.set_postfix_str("50 B/s", refresh=False)
            bar.close()
        self.assertEqual(log.getvalue().count("100 B / 100 B (100.0%) · 50 B/s"), 1)

    def test_large_hub_file_reports_real_bytes_with_and_without_callback(self):
        payload = b"existing" + b"sent" * 32
        for native_callback in (True, False):
            with self.subTest(native_callback=native_callback):
                root = self.root / str(native_callback)
                repo = object.__new__(sources._Repository)
                repo.root = root
                repo.repo_id, repo.revision, repo.name, repo.token = "org/test", "pinned", "test", False
                repo.files = {"video/a.tar": {"size": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}}
                repo.downloaded = repo.reused = 0
                directory = root / "files"
                dest = directory / "video/a.tar"
                dest.parent.mkdir(parents=True)

                def modern(tqdm_class, **kwargs):
                    with tqdm_class(desc="a.tar", total=len(payload), initial=8) as progress:
                        progress.update(len(payload)-8)
                    dest.write_bytes(payload)
                    return dest

                def legacy(**kwargs):
                    self.assertNotIn("tqdm_class", kwargs)
                    part = directory / ".cache/huggingface/download/video" / ("name."+repo.files["video/a.tar"]["sha256"]+".incomplete")
                    part.parent.mkdir(parents=True)
                    part.write_bytes(payload[:8])
                    time.sleep(.03)
                    with part.open("ab") as handle:
                        handle.write(payload[8:])
                    part.replace(dest)
                    return dest

                hub = SimpleNamespace(hf_hub_download=modern if native_callback else legacy,
                                      constants=SimpleNamespace(HF_HUB_CACHE=root))
                logged = io.StringIO()
                with patch.dict(sys.modules, {"huggingface_hub":hub}), patch.object(sources, "LARGE_FILE_BYTES", 1), \
                        patch.object(sources, "TRANSFER_REPORT_SECONDS", .001), redirect_stdout(logged):
                    repo.download("video/a.tar", verify_hash=True)
                    repo.download("video/a.tar", verify_hash=True)
                self.assertIn("8 B / 136 B" if native_callback else "partial file allocated 8/136 B", logged.getvalue())
                self.assertIn("File ready", logged.getvalue())
                self.assertEqual((repo.downloaded, repo.reused), (1, 1))

    def test_goku_filters_model_deduplicates_content_and_keeps_reference_semantics(self):
        repo = FakeRepository(self.root)
        repo.add("v/one.mp4", b"same-video")
        repo.add("v/two.mp4", b"same-video")
        repo.add("r/one.png", b"reference")
        rows = [
            {"id": "one", "raw_p": "Original", "model_info": {"name": "seedance", "version": "2.0"},
             "media": {"v": "v/one.mp4"}},
            {"id": "two", "raw_p": "Published reference prompt", "model_info": {"name": "seedance", "version": "2.0"},
             "media": {"v": "v/two.mp4", "ref_images": ["r/one.png"]}},
            {"id": "skip", "model_info": {"name": "seedance", "version": "1.0"}},
        ]
        repo.add("metadata.jsonl", "\n".join(json.dumps(row) for row in rows).encode())
        records = list(sources._goku(repo, None))
        self.assertEqual(len(records), 1)
        result = records[0]
        self.assertEqual(result["source_id"], "goku:two")
        self.assertEqual(result["original_prompt"], "Published reference prompt")
        self.assertEqual(result["task"], "ref2av")
        self.assertIsNone(result["first_image"])
        self.assertTrue(result["provenance"]["original_generation_task_unknown"])
        self.assertEqual(len(result["provenance"]["duplicate_metadata"]), 2)
        self.assertNotIn("v/one.mp4", repo.downloads)

    def test_filmbench_joins_prompts_and_only_downloads_references_for_r2v(self):
        repo = FakeRepository(self.root, "filmbench")
        for name, fields, rows in [
            ("filmbench_prompts_zh.csv", ["uid", "task", "zh_prompt", "ref_image_path", "reference_type"],
             [["t2v-1", "t2v", "文字提示", "无", "无"], ["r2v-1", "r2v", "中文原始提示", "r/ref.png", "角色"],
              ["r2v-2", "r2v", "缺少参考图", " 无 ", "无"]]),
            ("filmbench_videos.csv", ["uid", "task", "zh_prompt", "video_path", "image_path", "model"],
             [["t2v-1", "t2v", "stale prompt", "video/t2v-1.mp4", "", "Model"],
              ["r2v-1", "r2v", "stale prompt", "video/model_r2v-1.mp4", "无", "Model"],
              ["r2v-2", "r2v", "stale prompt", "video/r2v-2.mp4", "", "Model"]]),
        ]:
            output = io.StringIO()
            writer = csv.writer(output)
            writer.writerow(fields)
            writer.writerows(rows)
            repo.add(name, output.getvalue().encode("utf-8-sig"))
        repo.add("r/ref.png", b"reference")
        repo.add("video/t2v-1.mp4", b"text video")
        repo.add("video/model_r2v-1.mp4", b"video")
        repo.add("video/r2v-2.mp4", b"missing ref video")
        records = sources._filmbench(repo, None)
        text = next(records)
        self.assertEqual((text["task"], text["reference_images"], text["provenance"]["reference_type"]), ("t2av", [], None))
        record = next(records)
        self.assertEqual(record["original_prompt"], "中文原始提示")
        self.assertEqual(record["task"], "ref2av")
        self.assertEqual(record["provenance"]["original_task"], "r2v")
        self.assertEqual(record["reference_images"], [str(repo.root / "files/r/ref.png")])
        with self.assertRaisesRegex(ValueError, "R2V record has no reference: r2v-2"):
            next(records)
        self.assertNotIn("无", repo.downloads)
        self.assertNotIn("filmbench_prompts_en.csv", repo.downloads)

    def test_filmbench_limit_counts_unique_videos_before_download(self):
        repo = FakeRepository(self.root, "filmbench")
        repo.add("filmbench_prompts_zh.csv", b"uid,task,zh_prompt\na,t2v,script\n")
        paths = ["v/a.mp4", "v/copy.mp4", "v/b.mp4", "v/c.mp4"]
        rows = "".join(f"a,t2v,{path}\n" for path in paths)
        repo.add("filmbench_videos.csv", ("uid,task,video_path\n" + rows).encode())
        for path, content in zip(paths, (b"A", b"A", b"B", b"C")):
            repo.add(path, content)
        records = list(sources._filmbench(repo, 2))
        self.assertEqual([r["source_id"] for r in records], ["filmbench:a", "filmbench:b"])
        self.assertNotIn("v/copy.mp4", repo.downloads)
        self.assertNotIn("v/c.mp4", repo.downloads)

    def test_goku_limit_preserves_reference_order_and_duplicates_in_prompt(self):
        repo = FakeRepository(self.root)
        refs = ["r/b.png", "r/a.png", "r/b.png"]
        rows = [{"id": uid, "raw_p": uid, "model_info": {"name": "seedance", "version": "2.0"},
                 "media": {"v": uid + ".mp4", "ref_images": refs}} for uid in ("first", "second")]
        repo.add("metadata.jsonl", "\n".join(json.dumps(row) for row in rows).encode())
        for path in ("first.mp4", "second.mp4", *set(refs)):
            repo.add(path, path.encode())
        record, = sources._goku(repo, 1)
        self.assertEqual(record["source_id"], "goku:first")
        self.assertEqual(record["reference_images"], [str(repo.root / "files" / ref) for ref in refs])
        self.assertNotIn("second.mp4", repo.downloads)

    def cine_repo(self):
        repo = FakeRepository(self.root, "cinedance")
        add_tar(repo, sources.ANNOTATION_PATH,
                [(name + ".json", json.dumps(annotation(name)).encode()) for name in ["id1", "id2"]], True)
        add_tar(repo, "video/cinedance-video-part0000.tar", [("id1.mp4", b"first"), ("id2.mp4", b"second")])
        return repo

    def test_cinedance_sqlite_join_and_shard_resume_without_archives(self):
        repo = self.cine_repo()
        records = list(sources._cinedance(repo, [0], None, False))
        self.assertEqual(len(records), 2)
        self.assertEqual(records[0]["shots"][0]["audio"], "A greeting")
        self.assertEqual(records[0]["shots"][0]["start"], 0.0)
        self.assertEqual(records[0]["transcript"][0]["start"], 0.2)
        self.assertEqual(records[0]["characters"][0]["id"], "<char1>")
        self.assertIsNone(records[0]["first_image"])
        self.assertFalse((repo.root / "files/video/cinedance-video-part0000.tar").exists())
        self.assertFalse(list((repo.root / "extracted").rglob("*.json")))
        with sqlite3.connect(str(repo.root / "annotations.sqlite3")) as connection:
            self.assertEqual(connection.execute("SELECT count(*) FROM annotations").fetchone()[0], 2)
        repo.downloads.clear()
        self.assertEqual(list(sources._cinedance(repo, [0], None, False)), records)
        self.assertEqual(repo.downloads, [])

    def test_smoke_stops_before_later_archive_and_retains_partial_archive(self):
        repo = self.cine_repo()
        records = list(sources._cinedance(repo, [0, 1], 1, False))
        self.assertEqual(len(records), 1)
        self.assertTrue((repo.root / "files/video/cinedance-video-part0000.tar").exists())
        self.assertNotIn("video/cinedance-video-part0001.tar", repo.downloads)
        self.assertFalse((repo.root / "extracted/part0000.complete.jsonl").exists())

    def test_cinedance_skips_missing_audio_before_extraction(self):
        repo = self.cine_repo()
        empty_audio = annotation("id2")
        empty_audio["media"]["has_audio"] = False
        add_tar(repo, sources.ANNOTATION_PATH, [
            ("id1.json", json.dumps(annotation("id1")).encode()),
            ("id2.json", json.dumps(empty_audio).encode()),
        ], True)
        records = list(sources._cinedance(repo, [0], None, False))
        self.assertEqual([record["provenance"]["annotation_video_id"] for record in records], ["id1"])
        self.assertFalse(list((repo.root / "extracted").rglob("id2.mp4")))
        self.assertEqual(list(sources._cinedance(repo, [0], None, False)), records)

    def test_rejects_traversal_and_symlink_tar_members(self):
        for member_name in ["../outside.mp4", "/outside.mp4"]:
            with self.subTest(member_name=member_name):
                repo = self.cine_repo()
                add_tar(repo, "video/cinedance-video-part0000.tar", [(member_name, b"bad")])
                with self.assertRaisesRegex(ValueError, "Unsafe asset path"):
                    list(sources._cinedance(repo, [0], None, True))
        repo = self.cine_repo()
        output = io.BytesIO()
        with tarfile.open(fileobj=output, mode="w") as handle:
            member = tarfile.TarInfo("id1.mp4")
            member.type = tarfile.SYMTYPE
            member.linkname = "../../outside"
            handle.addfile(member)
        repo.add("video/cinedance-video-part0000.tar", output.getvalue())
        with self.assertRaisesRegex(ValueError, "Non-regular"):
            list(sources._cinedance(repo, [0], None, True))

    def test_source_limit_is_per_source_and_completed_manifest_is_reused(self):
        def records(repo, limit):
            for i in range(limit):
                video = repo.root / (str(i) + ".mp4")
                video.write_bytes(b"video")
                yield sources._record(repo.name, str(i), video, "prompt", "t2av", [], {})

        with patch.object(sources, "_Repository", side_effect=lambda name, root, revision, workers: FakeRepository(root, name, workers)), \
                patch.object(sources, "_filmbench", records), patch.object(sources, "_goku", records):
            result = sources.prepare_sources(["FilmBench", "GokuScraper"], self.root, list(range(11)), 2)
        self.assertEqual(len(result), 4)
        with patch.object(sources, "_Repository", side_effect=AssertionError("must reuse completed manifest")):
            self.assertEqual(sources.prepare_sources(["FilmBench", "GokuScraper"], self.root, list(range(11)), 2), result)
        self.assertEqual(len((self.root / "sources.jsonl").read_text().splitlines()), 4)

    def test_mira_reuses_audible_clips_and_silence_but_retries_io_failures(self):
        with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1]), *sys.path]):
            from corpus import miradata

        repo = FakeRepository(self.root, "miradata")
        csv_data = io.StringIO()
        writer = csv.writer(csv_data)
        writer.writerow(["clip_id", "video_url", "timestamp", "short_caption", "dense_caption", "source"])
        for identifier in ("good", "silent", "network"):
            writer.writerow([identifier, f"https://videos.pexels.com/{identifier}.mp4", "['00:00:00','00:00:06']",
                             "A river", "", "pexels"])
        repo.add(miradata.INDEX_NAME, csv_data.getvalue().encode())
        attempts = Counter()

        def prepare(row, destination):
            key = row["clip_id"]
            attempts[key] += 1
            if key == "silent":
                raise ValueError("silent_audio")
            if key == "network" and attempts[key] == 1:
                raise OSError("interrupted")
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(b"prepared video")
            return -18.5

        with patch.object(miradata, "clip_video", side_effect=prepare):
            self.assertEqual(len(list(miradata.source_rows(repo, 3))), 1)
            self.assertEqual(len(list(miradata.source_rows(repo, 3))), 2)
        self.assertEqual(attempts, {"good": 1, "silent": 1, "network": 2})
        audit = [json.loads(line) for line in (repo.root/"download_audit.jsonl").read_text().splitlines()]
        self.assertEqual({row["clip_id"] for row in audit if row.get("cached")}, {"good", "silent"})

    def test_cinedance_scope_rejects_part_150_before_network(self):
        with patch.object(sources, "_Repository", side_effect=AssertionError("must reject before network")):
            with self.assertRaisesRegex(ValueError, "0 through 149"):
                sources.prepare_sources(["cinedance"], self.root, [150])


if __name__ == "__main__":
    unittest.main()
