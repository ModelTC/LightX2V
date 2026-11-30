"""Exercise bounded CineDance tar prefetch against local stand-in Hub files."""

import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from .test_sources import FakeRepository, add_tar, annotation, sources


class CinePrefetchTests(unittest.TestCase):
    def setUp(self):
        cache = TemporaryDirectory()
        self.addCleanup(cache.cleanup)
        root = Path(cache.name)
        self.repo = FakeRepository(root, "cinedance")
        self.repo.workers = 8
        self.names = [f"video/cinedance-video-part{i:04d}.tar" for i in range(3)]
        self.events = {name: Event() for name in self.names}
        add_tar(self.repo, sources.ANNOTATION_PATH,
                [(f"{i}.json", json.dumps(annotation(str(i))).encode()) for i in range(3)], True)
        for i, name in enumerate(self.names):
            add_tar(self.repo, name, [(f"{i}.mp4", str(i).encode())])
            (self.repo.root / "files" / name).replace(root / Path(name).name)
        cached_download = self.repo.download
        self.failed = None

        def download(relative, **kwargs):
            dest = cached_download(relative, **kwargs)
            if relative in self.events:
                self.events[relative].set()
                if self.failed == relative:
                    raise OSError("interrupted download")
                shutil.copyfile(root / Path(relative).name, dest)
            return dest

        self.repo.download = download

    def test_one_prefetch_overlaps_current_shard_and_cache_avoids_all_downloads(self):
        results = sources._cinedance(self.repo, [0, 1, 2], None, False)
        with self.subTest("first shard"):
            first = next(results)
            self.assertTrue(self.events[self.names[1]].wait(5))
            self.assertFalse(self.events[self.names[2]].is_set())
            self.assertFalse((self.repo.root / "extracted/part0000.complete.jsonl").exists())
        with self.subTest("second shard"):
            second = next(results)
            self.assertTrue(self.events[self.names[2]].wait(5))
            self.assertTrue((self.repo.root / "extracted/part0000.complete.jsonl").is_file())
            self.assertFalse((self.repo.root / "files" / self.names[0]).exists())
        rows = [first, second, *results]
        self.assertEqual([row["source_id"] for row in rows], ["cinedance:0", "cinedance:1", "cinedance:2"])
        for name in self.names:
            self.assertEqual(self.repo.downloads.count(name), 1)
        self.repo.downloads.clear()
        self.assertEqual(list(sources._cinedance(self.repo, [0, 1, 2], None, False)), rows)
        self.assertEqual(self.repo.downloads, [])

    def test_failed_prefetch_keeps_previous_shard_committed_for_resume(self):
        self.failed = self.names[1]
        with self.assertRaisesRegex(OSError, "interrupted download"):
            list(sources._cinedance(self.repo, [0, 1, 2], None, False))
        self.assertTrue((self.repo.root / "extracted/part0000.complete.jsonl").is_file())
        self.assertFalse((self.repo.root / "extracted/part0001.complete.jsonl").exists())
        self.assertFalse(self.events[self.names[2]].is_set())
        self.failed = None
        rows = list(sources._cinedance(self.repo, [0, 1, 2], None, False))
        self.assertEqual(len(rows), 3)
        self.assertEqual(self.repo.downloads.count(self.names[0]), 1)
        self.assertEqual(self.repo.downloads.count(self.names[1]), 2)

    def test_low_free_space_defers_next_tar_until_consumed(self):
        with patch.object(shutil, "disk_usage", return_value=SimpleNamespace(free=0)):
            rows = sources._cinedance(self.repo, [0, 1, 2], None, False)
            first = next(rows)
            self.assertFalse(self.events[self.names[1]].is_set())
            self.assertEqual(len([first, *rows]), 3)
