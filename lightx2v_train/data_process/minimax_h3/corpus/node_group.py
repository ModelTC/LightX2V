"""Coordinate independent GPU workers using the corpus's shared POSIX filesystem."""

from contextlib import contextmanager
import json
import shutil
from threading import Event, Thread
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
    if args.stage in ("preprocess", "caption"):
        from .distributed_preprocess import distributed_preprocess as run
        keys = ["omni_model"]
        if args.stage == "preprocess":
            keys.extend(("local_manifest", "max_pixels"))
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
        # Both entry points publish the same caption manifest.
        group = "preprocess" if self.stage == "caption" else self.stage
        self.base = args.root / ".pipeline" / "distributed" / group
        self.base.mkdir(parents=True, exist_ok=True)
        self.token = uuid4().hex
        self.timeout = args.node_start_timeout
        self.directory = None
        self.members = []
        self.poll_seconds = 0.5
        self.heartbeat_timeout = min(120, self.timeout / 3)
        self.heartbeat_interval = min(5, self.heartbeat_timeout / 5)
        self.observations = {}

    def lease_path(self, rank, generation):
        return self.base / f"node-{rank}-{generation:012d}.lease"

    def lease_status(self, rank, generation):
        """Measure changes in the peer's heartbeat using our own monotonic clock."""
        path = self.lease_path(rank, generation)
        try:
            heartbeat = path.read_text()
        except FileNotFoundError:
            return "expired"
        if heartbeat == "null" or self.lease_path(rank, generation + 1).exists():
            return "expired"
        now = time.monotonic()
        previous = self.observations.get(path)
        if previous is None or previous[0] != heartbeat:
            self.observations[path] = (heartbeat, now, previous is not None)
        _, last_change, seen_heartbeat = self.observations[path]
        if now - last_change > self.heartbeat_timeout:
            return "expired"
        return "active" if seen_heartbeat else "pending"

    def claim_rank(self):
        """Claim the next generation exclusively so two restarts cannot take the same rank."""
        generations = self.base.glob(f"node-{self.rank}-*.lease")
        generation = max((int(path.stem.rsplit("-", 1)[1]) for path in generations), default=0)
        while True:
            if generation:
                status = self.lease_status(self.rank, generation)
                if status == "active":
                    raise RuntimeError(f"Node rank {self.rank} is already active in {self.stage} at {self.base}")
                if status == "pending":
                    time.sleep(self.poll_seconds)
                    continue
            generation += 1
            try:
                self.lease_path(self.rank, generation).touch(exist_ok=False)
                return generation
            except FileExistsError:
                continue

    def heartbeat(self, path, stop):
        while not stop.wait(self.heartbeat_interval):
            publish(path, time.monotonic_ns())

    def check_ownership(self):
        if self.lease_path(self.rank, self.generation + 1).exists():
            raise RuntimeError(f"Node {self.rank} was replaced in {self.stage}")

    def check_failure(self):
        for rank in range(self.size):
            failure = read_if_present(self.directory / f"failure-{rank}.json")
            if failure:
                raise RuntimeError(f"Node {rank} stopped in {self.stage}: {failure}")

    def join(self, settings):
        deadline = time.monotonic() + self.timeout
        pointer = self.base / "active.json"
        self.check_ownership()
        if self.rank == 0:
            self.directory = self.base / self.token
            self.directory.mkdir()
            publish(pointer, {"session": self.token, "lease": self.generation, "nodes": self.size, "settings": settings})
            print(f"Waiting for {self.size} nodes in {self.stage} at {self.base}", flush=True)
        while True:
            self.check_ownership()
            active = read_if_present(pointer)
            if self.rank == 0:
                arrivals = [read_if_present(self.directory / f"join-{i}.json") for i in range(1, self.size)]
                if all(arrivals) and all(self.lease_status(rank, lease) == "active" for rank, lease in enumerate(arrivals, 1)):
                    self.members = [self.generation, *arrivals]
                    publish(self.directory / "members.json", self.members)
                    return
            elif active and "lease" in active and self.lease_status(0, active["lease"]) == "active":
                directory = self.base / active["session"]
                if directory != self.directory:
                    # A fast worker may already be launching the next attempt while
                    # the leader is still releasing the previous, closed group.
                    if read_if_present(directory / "members.json") is None and directory.is_dir():
                        self.directory = directory
                        if active["nodes"] != self.size or active["settings"] != settings:
                            raise ValueError(f"Node {self.rank} settings differ from node 0 for {self.stage}")
                        publish(directory / f"join-{self.rank}.json", self.generation)
                if self.directory == directory:
                    self.check_failure()
                    members = read_if_present(directory / "members.json")
                    if members and members[self.rank] == self.generation:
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
            self.check_ownership()
            self.check_failure()
            for peer in remaining.copy():
                marker = self.directory / f"{label}-{peer}.done"
                if marker.exists():
                    remaining.remove(peer)
                elif self.lease_status(peer, self.members[peer]) == "expired" and not marker.exists():
                    raise RuntimeError(f"Node {peer} exited before {self.stage}/{label}")
            if remaining:
                time.sleep(self.poll_seconds)

    @contextmanager
    def session(self, settings):
        self.generation = self.claim_rank()
        path = self.lease_path(self.rank, self.generation)
        stop = Event()
        thread = Thread(target=self.heartbeat, args=(path, stop), daemon=True)
        thread.start()
        try:
            self.join(settings)
            print(f"Node {self.rank}/{self.size} joined {self.stage}", flush=True)
            yield self
            self.check_ownership()
            (self.directory / f"depart-{self.rank}.done").touch()
            if self.rank == 0:
                self.wait("depart")
                (self.base / "active.json").unlink()
                shutil.rmtree(self.directory)
        except BaseException as exc:
            if self.directory is not None and self.directory.is_dir():
                publish(self.directory / f"failure-{self.rank}.json", str(exc) or type(exc).__name__)
            raise
        finally:
            stop.set()
            thread.join()
            publish(path, None)
