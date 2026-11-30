"""Exercise filesystem rendezvous, including reuse after a peer exits."""

from multiprocessing import get_context
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest

from .node_group import NodeGroup


def participate(root, rank, mode, results):
    options = SimpleNamespace(root=Path(root), node_rank=rank, num_nodes=2, stage="score", node_start_timeout=5)
    group = NodeGroup(options)
    group.poll_seconds = .02
    try:
        with group.session({"model": rank if mode == "mismatch" else "Omni"}) as sync:
            sync.barrier("started")
            if mode == "exit" and rank == 1:
                os._exit(12)
            sync.barrier("work")
            token = sync.directory.name
        results.put((rank, token, ""))
    except (ValueError, RuntimeError, TimeoutError) as exc:
        results.put((rank, "", str(exc)))


class NodeGroupTest(unittest.TestCase):
    def run_group(self, root, mode):
        context = get_context("spawn")
        results = context.Queue()
        peers = [context.Process(target=participate, args=(root, rank, mode, results)) for rank in (1, 0)]
        try:
            for peer in peers:
                peer.start()
                time.sleep(.05)
            for peer in peers:
                peer.join(12)
                self.assertFalse(peer.is_alive(), "rendezvous stalled")
            return [results.get(timeout=2) for peer in peers if peer.exitcode == 0]
        finally:
            for peer in peers:
                if peer.is_alive():
                    peer.kill()
                peer.join()
            results.close()

    def test_worker_first_then_repeat_with_new_membership(self):
        with TemporaryDirectory() as root:
            sessions = []
            for _ in range(2):
                rows = self.run_group(root, "ok")
                self.assertEqual(sorted(r[0] for r in rows), [0, 1])
                self.assertEqual(rows[0][1], rows[1][1])
                self.assertTrue(rows[0][1])
                self.assertFalse(any(r[2] for r in rows))
                sessions.append(rows[0][1])
            self.assertNotEqual(*sessions)
            directory = Path(root) / ".pipeline/distributed/score"
            self.assertFalse(any(p.is_dir() for p in directory.iterdir()))

    def test_ungraceful_exit_does_not_satisfy_next_run(self):
        with TemporaryDirectory() as root:
            failed = self.run_group(root, "exit")
            self.assertEqual(len(failed), 1)
            self.assertIn("Node 1 exited", failed[0][2])
            self.assertTrue(all(not error for _, _, error in self.run_group(root, "ok")))

    def test_inconsistent_settings_reach_both_ranks(self):
        with TemporaryDirectory() as root:
            errors = [row[2] for row in self.run_group(root, "mismatch")]
            self.assertEqual(len(errors), 2)
            self.assertTrue(all("settings differ" in error for error in errors), errors)
