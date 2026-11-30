"""Exercise the spawned download workers using a local pinned file index."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from . import sources
from .test_sources import FakeRepository


class DownloadWorkerTests(unittest.TestCase):
    def test_shared_references_are_fetched_once_and_worker_failures_reach_the_caller(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            store = FakeRepository(root, "filmbench")
            videos = ["b.mp4", "a.mp4", "c.mp4"]
            for relative in [*videos, "ref.png"]:
                store.add(relative, relative.encode())
            sources._json_write(store.root / "repository.json", {"repo_id": store.repo_id, "revision": store.revision})
            sources._json_write(store.root / "files.json", store.files)
            repo = sources._Repository("filmbench", root, workers=2)
            plans = [(v, v, "look", "ref2av", ["ref.png", "ref.png"], {}) for v in videos]
            records = list(sources._download_records(repo, plans))
            self.assertEqual([Path(r["video"]).name for r in records], videos)
            self.assertEqual(repo.reused, len(videos) + 1)
            for record in records:
                self.assertEqual(record["reference_images"], [str(store.root / "files/ref.png")] * 2)
            bad_plan = ("missing", "b.mp4", "look", "ref2av", ["missing.png"], {})
            with self.assertRaisesRegex(ValueError, "missing.png"):
                list(sources._download_records(repo, [*plans, bad_plan]))
