"""Launch an H3 WS server and warm it up before reporting readiness."""

import argparse
import json
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

from websockets.sync.client import connect

from lightx2v.server.ws.protocol import AudioChunk, ClientMessage, Empty, ServerMessage, Start

VIDEO_PACKETS = 20


def read_reference_wav(path: Path) -> bytes:
    if path.suffix.lower() != ".mp3":
        return path.read_bytes()
    # A seekable output lets ffmpeg write the frame count checked by the server.
    with tempfile.TemporaryDirectory() as directory:
        wav = Path(directory) / "reference.wav"
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-map", "0:a:0", "-c:a", "pcm_s16le", wav], check=True)
        return wav.read_bytes()


def warmup(port, image, reference_audio, aspect_ratio):
    start = Start(
        request_id="h3-warmup",
        image_fromat=image.suffix.lstrip("."),
        image_data=[image.read_bytes()],
        audio_format="pcm_s16le/16000/1",
        prompt="<Subject 1> faces the camera.",
        aspect_ratio=aspect_ratio,
        config_json={"resolution": "720p"},
        chunk_frames=17,
    )
    if reference_audio is not None:
        start.audio_data.append(read_reference_wav(reference_audio))

    with connect(f"ws://127.0.0.1:{port}/v1/live", max_size=None) as ws:
        ws.send(ClientMessage(start=start).serialize())
        if reference_audio is None:
            # One second of mono PCM exercises RefA2V's driving-audio encoder.
            ws.send(ClientMessage(audio_start=Empty()).serialize())
            ws.send(ClientMessage(audio=AudioChunk(sequence=0, data=bytes(16000 * 2))).serialize())
            ws.send(ClientMessage(audio_end=Empty()).serialize())

        received = 0
        deadline = time.monotonic() + 600
        while received < VIDEO_PACKETS:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"WS warmup received {received}/{VIDEO_PACKETS} video packets")
            message = ServerMessage.parse(ws.recv(timeout=remaining))
            if message.which() == "error":
                raise RuntimeError(f"WS warmup failed: {message.error.code}: {message.error.message}")
            if message.which() == "video" and message.video.video_data:
                received += 1


def wait_idle(server, port, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"WS server exited with code {server.returncode}")
        try:
            with urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as response:
                health = json.load(response)
            if health.get("status") == "ok" and health.get("busy") is False:
                return
        except (URLError, TimeoutError):
            pass
        time.sleep(0.5)
    raise TimeoutError("WS server did not become idle")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--aspect-ratio", default="9:16", help="Aspect ratio for the 720p warmup request")
    parser.add_argument("--reference-audio", type=Path, help="RefA2AV voice reference (PCM WAV or MP3)")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="server command, starting with torchrun")
    args = parser.parse_args()
    if not args.command:
        parser.error("missing server command")

    # Refuse an occupied port before launching or contacting another server.
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(("127.0.0.1", args.port))

    def stop(signum, _frame):
        sys.exit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    with subprocess.Popen(args.command) as server:
        try:
            wait_idle(server, args.port, timeout=900)
            warmup(args.port, args.image, args.reference_audio, args.aspect_ratio)
            wait_idle(server, args.port, timeout=120)
            print(f"WS ready: warmup received {VIDEO_PACKETS} nonempty video packets; session released", flush=True)
            return server.wait()
        finally:
            if server.poll() is None:
                server.terminate()


if __name__ == "__main__":
    sys.exit(main())
