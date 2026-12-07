"""Exercise filesystem rendezvous, including reuse after a peer exits."""

from multiprocessing import get_context
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from .node_group import NodeGroup


def participate(root, rank, mode, results):
    options = SimpleNamespace(root=Path(root), node_rank=rank, num_nodes=2, stage="score", node_start_timeout=5)
    group = NodeGroup(options)
    group.poll_seconds = .02
    try:
        with group.session({"model": rank if mode == "mismatch" else "Omni"}) as sync:
            sync.barrier("started")
            if mode == f"exit-{rank}":
                os._exit(12)
            if mode == "duplicate" and rank == 0:
                try:
                    with NodeGroup(options).session({"model": "Omni"}):
                        raise AssertionError("A second leader entered the active group")
                except RuntimeError as exc:
                    if "already active" not in str(exc):
                        raise
            sync.barrier("work")
            token = sync.directory.name
        results.put((rank, token, ""))
    except (ValueError, RuntimeError, TimeoutError) as exc:
        results.put((rank, "", str(exc)))


def participate_without_shared_flock(*args):
    # Both hosts can acquire a lock on the same shared file independently.
    with patch("fcntl.flock", return_value=None):
        participate(*args)


class NodeGroupTest(unittest.TestCase):
    def test_score_launcher_assigns_four_ztas_and_accepts_explicit_ranks(self):
        launcher = Path(__file__).parent / "scripts" / "04_score.sh"
        with TemporaryDirectory() as tmp:
            hostname = Path(tmp) / "hostname"
            hostname.write_text('#!/bin/sh\nprintf "%s\\n" "$TEST_HOST"\n')
            hostname.chmod(0o755)
            env = dict(os.environ, CORPUS_ROOT=tmp, CORPUS_NODE_RANK="", PYTHON="/bin/echo",
                       PATH=tmp + os.pathsep + os.environ["PATH"])
            for rank, suffix in enumerate(("master-0", "worker-0", "worker-1", "worker-2")):
                result = subprocess.run(["bash", launcher, "--num-nodes", "4"], check=True, text=True,
                                        capture_output=True, env=dict(env, TEST_HOST="cluster-" + suffix))
                self.assertIn(f"--node-rank {rank} ", result.stdout)
                self.assertTrue((Path(tmp) / f"logs/stages/node-{rank}/04_score.log").is_file())
            for host in ("custom", "cluster-worker-3"):
                with self.subTest(host=host):
                    result = subprocess.run(["bash", launcher, "--num-nodes", "4"], capture_output=True,
                                            env=dict(env, TEST_HOST=host))
                    self.assertEqual(result.returncode, 2)
            result = subprocess.run(["bash", launcher, "--num-nodes=4", "--node-rank=2"], check=True,
                                    text=True, capture_output=True, env=dict(env, TEST_HOST="custom"))
            self.assertIn("--node-rank 2 ", result.stdout)

    def run_group(self, root, mode, *, worker=participate):
        context = get_context("spawn")
        results = context.Queue()
        peers = [context.Process(target=worker, args=(root, rank, mode, results)) for rank in (1, 0)]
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

    def test_both_nodes_finish_when_flock_is_local_to_each_host(self):
        with TemporaryDirectory() as root:
            rows = self.run_group(root, "ok", worker=participate_without_shared_flock)
            self.assertEqual(sorted(rank for rank, _, _ in rows), [0, 1])
            self.assertEqual([error for _, _, error in rows], ["", ""])
            self.assertEqual(rows[0][1], rows[1][1])

    def test_duplicate_rank_cannot_replace_the_active_group(self):
        with TemporaryDirectory() as root:
            for mode in ("duplicate", "ok"):
                rows = self.run_group(root, mode, worker=participate_without_shared_flock)
                self.assertEqual(sorted(rank for rank, _, _ in rows), [0, 1])
                self.assertEqual([error for _, _, error in rows], ["", ""])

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
        for rank in (0, 1):
            with self.subTest(rank=rank), TemporaryDirectory() as root:
                failed = self.run_group(root, f"exit-{rank}")
                self.assertEqual(len(failed), 1)
                self.assertEqual(failed[0][0], 1 - rank)
                self.assertIn(f"Node {rank} exited", failed[0][2])
                recovered = self.run_group(root, "ok")
                self.assertEqual(sorted(row[0] for row in recovered), [0, 1])
                self.assertFalse(any(error for _, _, error in recovered))

    def test_inconsistent_settings_reach_both_ranks(self):
        with TemporaryDirectory() as root:
            errors = [row[2] for row in self.run_group(root, "mismatch")]
            self.assertEqual(len(errors), 2)
            self.assertTrue(all("settings differ" in error for error in errors), errors)
