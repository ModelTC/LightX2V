"""Private transport for native scorers which need different Transformers versions."""

import json
import os
import socket
import struct
import subprocess
import sys
import threading

from lightx2v_rl.paths import REPOSITORY_ROOT
from lightx2v_rl.rewards.client import RemoteRewardError
from lightx2v_rl.rewards.common import MAX_REQUEST_BYTES
from lightx2v_rl.rewards.unifiedreward_model import UnifiedRewardModel


def send_frame(sock, payload):
    if len(payload) > MAX_REQUEST_BYTES:
        raise ValueError("Native reward frame exceeds the transport limit.")
    sock.sendall(struct.pack("!I", len(payload)))
    sock.sendall(payload)


def read_frame(sock):
    def read(size):
        payload = bytearray(size)
        rest = memoryview(payload)
        while rest:
            count = sock.recv_into(rest)
            if not count:
                raise EOFError("Native reward process closed its connection.")
            rest = rest[count:]
        return payload

    (size,) = struct.unpack("!I", read(4))
    if size > MAX_REQUEST_BYTES:
        raise ValueError("Native reward frame exceeds the transport limit.")
    return read(size)


class RewardProcess:
    def __init__(self, python, options, timeout=1800):
        self.lock = threading.Lock()
        self.channel, child = socket.socketpair()
        self.channel.settimeout(timeout)
        try:
            with child:
                self.process = subprocess.Popen(
                    [
                        python,
                        "-m",
                        "lightx2v_rl.rewards.native_process",
                        str(child.fileno()),
                        json.dumps(options),
                    ],
                    pass_fds=(child.fileno(),),
                    env={
                        **os.environ,
                        "TOKENIZERS_PARALLELISM": "false",
                        "PYTHONPATH": os.pathsep.join(
                            filter(
                                None,
                                (
                                    str(REPOSITORY_ROOT / "lightx2v_rl"),
                                    os.environ.get("PYTHONPATH"),
                                ),
                            )
                        ),
                    },
                )
            self.call("ready")
        except BaseException:
            self.close()
            raise

    def call(self, method, payload=b""):
        with self.lock:
            try:
                send_frame(self.channel, method.encode("ascii"))
                send_frame(self.channel, payload)
                result = json.loads(read_frame(self.channel))
            except (OSError, EOFError, ValueError) as exc:
                self.close()
                raise RemoteRewardError(f"Native reward process failed during {method}: {exc}") from exc
            if "error" in result:
                raise RemoteRewardError(f"Native reward process failed during {method}: {result['error']}")
            return result.get("result")

    def close(self):
        self.channel.close()
        process = getattr(self, "process", None)
        if process is None:
            return
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def serve(fd, options):
    import torch

    from lightx2v_rl.rewards.common import decode_request
    from lightx2v_rl.rewards.server import create_score_engine

    device = options["device"]
    engine = None
    judge = None
    with socket.socket(fileno=fd) as channel:
        while True:
            try:
                method = read_frame(channel).decode("ascii")
                payload = read_frame(channel)
            except EOFError:
                return
            try:
                result = None
                if method == "ready":
                    if options.get("models"):
                        engine = create_score_engine(
                            options["models"],
                            assets_root=options["assets_root"],
                            hps_device=device,
                            videoalign_device=device,
                            pickscore_device=device,
                        )
                    if options.get("unifiedreward"):
                        judge = UnifiedRewardModel(options["unifiedreward"])
                elif method in {"wake", "sleep"}:
                    target = torch.device(device if method == "wake" else "cpu")
                    if engine is not None:
                        if method == "wake":
                            engine.load()
                        engine.to(target)
                    if judge is not None:
                        judge.model.to(target)
                    if method == "sleep":
                        torch.cuda.empty_cache()
                elif method == "video" and engine is not None:
                    result = engine.score(*decode_request(payload))
                elif method == "unifiedreward" and judge is not None:
                    result = judge.score(payload, device)
                else:
                    raise ValueError(f"Unsupported native reward operation {method}")
                response = {"result": result}
            except Exception as exc:
                response = {"error": f"{type(exc).__name__}: {exc}"}
            send_frame(channel, json.dumps(response, allow_nan=False).encode())


if __name__ == "__main__":
    serve(int(sys.argv[1]), json.loads(sys.argv[2]))
