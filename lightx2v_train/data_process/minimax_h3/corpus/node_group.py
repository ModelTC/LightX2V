"""Coordinate independent GPU workers using the corpus's shared POSIX filesystem."""

from contextlib import contextmanager
import fcntl
import json
import shutil
import time
from uuid import uuid4


def publish(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False))
    temporary.replace(path)


def read_if_present(path):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return None


def run_gpu_stage(args):
    """Only compare settings that affect this stage's shared output across hosts."""
    if args.stage == "preprocess":
        from .distributed_preprocess import distributed_preprocess as run
        keys = ["local_manifest", "max_pixels", "omni_model"]
    else:
        from .distributed_tasks import distributed_tasks as run
        if args.stage == "score":
            keys = ["omni_model"]
        else:
            keys = ["prompt_mode"]
            if args.prompt_mode == "local":
                keys.extend(("rewriter_quant", "rewriter_max_tokens"))
            elif args.prompt_mode == "api":
                keys.extend(("api_model", "api_base_url"))
            else:
                keys.append("manual_prompts")
    settings = {key: str(getattr(args, key)) for key in keys}
    args.vllm_log_dir = args.root / "logs" / "vllm" / f"node-{args.node_rank}"
    with NodeGroup(args).session(settings) as sync:
        return run(args, sync)


class NodeGroup:
    def __init__(self, args):
        self.rank = args.node_rank
        self.size = args.num_nodes
        self.stage = args.stage
        self.base = args.root / ".pipeline" / "distributed" / self.stage
        self.base.mkdir(parents=True, exist_ok=True)
        self.token = uuid4().hex
        self.timeout = args.node_start_timeout
        self.directory = None
        self.members = []
        self.poll_seconds = 0.5

    def lock_path(self, rank):
        return self.base / f"node-{rank}.lock"

    def live(self, rank, token):
        try:
            with self.lock_path(rank).open("r+") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return lock.read() == token
        except FileNotFoundError:
            pass
        return False

    def check_failure(self):
        for rank in range(self.size):
            failure = read_if_present(self.directory / f"failure-{rank}.json")
            if failure:
                raise RuntimeError(f"Node {rank} stopped in {self.stage}: {failure}")

    def join(self, settings):
        deadline = time.monotonic() + self.timeout
        pointer = self.base / "active.json"
        if self.rank == 0:
            self.directory = self.base / self.token
            self.directory.mkdir()
            publish(pointer, {"session": self.token, "nodes": self.size, "settings": settings})
            print(f"Waiting for {self.size} nodes in {self.stage} at {self.base}", flush=True)
        while True:
            active = read_if_present(pointer)
            if self.rank == 0:
                arrivals = [read_if_present(self.directory / f"join-{i}.json") for i in range(1, self.size)]
                if all(arrivals):
                    self.members = [self.token, *arrivals]
                    publish(self.directory / "members.json", self.members)
                    return
            elif active and self.live(0, active["session"]):
                directory = self.base / active["session"]
                if directory != self.directory:
                    # A fast worker may already be launching the next attempt while
                    # the leader is still releasing the previous, closed group.
                    if read_if_present(directory / "members.json") is None and directory.is_dir():
                        self.directory = directory
                        if active["nodes"] != self.size or active["settings"] != settings:
                            raise ValueError(f"Node {self.rank} settings differ from node 0 for {self.stage}")
                        publish(directory / f"join-{self.rank}.json", self.token)
                if self.directory == directory:
                    self.check_failure()
                    members = read_if_present(directory / "members.json")
                    if members and members[self.rank] == self.token:
                        self.members = members
                        return
            if self.directory is not None:
                self.check_failure()
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out joining {self.stage} at {self.base}. Check node ranks and the shared mount.")
            time.sleep(self.poll_seconds)

    def barrier(self, label):
        (self.directory / f"{label}-{self.rank}.done").touch()
        self.wait(label)

    def wait(self, label):
        remaining = set(range(self.size))
        while remaining:
            self.check_failure()
            for peer in remaining.copy():
                marker = self.directory / f"{label}-{peer}.done"
                if marker.exists():
                    remaining.remove(peer)
                elif not self.live(peer, self.members[peer]) and not marker.exists():
                    raise RuntimeError(f"Node {peer} exited before {self.stage}/{label}")
            if remaining:
                time.sleep(self.poll_seconds)

    @contextmanager
    def session(self, settings):
        with self.lock_path(self.rank).open("a+") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError(f"Node rank {self.rank} is already active in {self.stage} at {self.base}") from None
            lock.seek(0)
            lock.truncate()
            lock.write(self.token)
            lock.flush()
            try:
                self.join(settings)
                print(f"Node {self.rank}/{self.size} joined {self.stage}", flush=True)
                yield self
                (self.directory / f"depart-{self.rank}.done").touch()
                if self.rank == 0:
                    self.wait("depart")
                    (self.base / "active.json").unlink()
                    shutil.rmtree(self.directory)
            except BaseException as exc:
                if self.directory is not None and self.directory.is_dir():
                    publish(self.directory / f"failure-{self.rank}.json", str(exc) or type(exc).__name__)
                raise
