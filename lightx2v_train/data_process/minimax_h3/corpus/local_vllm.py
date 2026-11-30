"""Lifecycle of per-GPU OpenAI-compatible vLLM servers used by the corpus stages."""

from contextlib import contextmanager
import os
import signal
import socket
import subprocess
import sys
import time

import requests


def cuda_devices(gpu_list):
    import torch

    count = torch.cuda.device_count()
    indices = list(range(count)) if gpu_list is None else [int(i) for i in gpu_list.split(",")]
    if any(i < 0 or i >= count for i in indices):
        raise ValueError("Server GPU indices must be relative to CUDA_VISIBLE_DEVICES")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = visible.split(",") if visible else [str(i) for i in range(count)]
    selected = [devices[i].strip() for i in indices]
    if not selected or len(set(selected)) != len(selected):
        raise ValueError("vLLM requires at least one CUDA device and distinct GPU selections")
    return selected


def available_port(port):
    with socket.socket() as handle:
        handle.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        handle.bind(("127.0.0.1", port))
        return handle.getsockname()[1]


def wait_ready(servers, timeout, model_name):
    deadline = time.monotonic() + timeout
    pending = list(servers)
    while pending:
        for server in pending[:]:
            family, endpoint, process, log = server
            if process.poll() is not None:
                raise RuntimeError(f"vLLM {family} exited with {process.returncode}. See {log}")
            try:
                with requests.Session() as session:
                    session.trust_env = False
                    response = session.get(endpoint + "/v1/models", timeout=2)
                    if response.ok and model_name in {m["id"] for m in response.json()["data"]}:
                        pending.remove(server)
                        print(f"vLLM {family} ready at {endpoint}", flush=True)
            except requests.RequestException:
                pass
        if not pending:
            return
        if time.monotonic() >= deadline:
            raise TimeoutError("vLLM startup timed out. See " + ", ".join(str(s[3]) for s in pending))
        time.sleep(2)


def shutdown(servers):
    # Signal the process groups even if the API front end already exited.
    for _, _, process, _ in servers:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + 20
    for _, _, process, _ in servers:
        try:
            process.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            pass
        finally:
            # A worker can outlive its API process on an interrupted startup.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()


@contextmanager
def serve_replicas(args, family, checkpoint, model_name, concurrency, model_options):
    devices = cuda_devices(args.rewriter_gpus)
    log_dir = getattr(args, "vllm_log_dir", None) or args.root / "logs" / "vllm"
    log_dir.mkdir(parents=True, exist_ok=True)
    servers = []
    previous_sigterm = signal.getsignal(signal.SIGTERM)

    def terminate(_signum, _frame):
        raise SystemExit(128 + signal.SIGTERM)

    signal.signal(signal.SIGTERM, terminate)
    try:
        for index, device in enumerate(devices):
            port = available_port(args.rewriter_base_port + index if args.rewriter_base_port else 0)
            log = log_dir / f"{family}-{index}.log"
            argv = [str(args.vllm_python or sys.executable), "-m", "vllm.entrypoints.openai.api_server",
                    "--model", str(checkpoint), "--served-model-name", model_name,
                    "--host", "127.0.0.1", "--port", str(port), "--dtype", "bfloat16",
                    "--tensor-parallel-size", "1", "--max-num-seqs", str(concurrency),
                    "--max-num-batched-tokens", "8192", *model_options]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=device, HF_HUB_OFFLINE="1")
            with log.open("w") as handle:
                process = subprocess.Popen(argv, env=env, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
            servers.append((family, f"http://127.0.0.1:{port}", process, log))
        wait_ready(servers, args.rewriter_start_timeout, model_name)
        yield servers
    finally:
        signal.signal(signal.SIGTERM, previous_sigterm)
        shutdown(servers)
