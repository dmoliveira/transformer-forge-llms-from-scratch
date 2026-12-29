"""Serve the local playground on loopback, with one active sampler at a time."""
import argparse
import hashlib
import json
import mimetypes
import os
import subprocess
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from time import perf_counter
from urllib.parse import unquote

import torch
from safetensors.torch import load_file

from .download import resolve_run
from .model import Config, build_model
from .tokenizer import load_tokenizer

RUST = Path("rust/target/debug/transformer-forge")
DOCS = Path("docs")
LOCK = Lock()


def tokens(run, backend, ids, length, temperature, seed, kv_cache=False):
    weights = run / "weights.safetensors"
    config = run / "config.json"
    if backend == "python":
        model = build_model(Config.load(config))
        model.load_state_dict(load_file(weights))
        torch.manual_seed(seed)
        state = torch.tensor([ids])
        cache = [] if kv_cache else None
        yield None  # The next call starts sampling after model load.
        for _ in range(length):
            state = model.sample(state, 1, temperature, 40, cache=cache)
            yield state[0, -1].item()
        return
    command = [RUST, "--config", config, "--weights", weights, "--seed", str(seed),
               "sample", "--stream", "--ids", ",".join(map(str, ids)),
               "--length", str(length), "--temperature", str(temperature)]
    if kv_cache:
        command.append("--kv-cache")
    with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as process:
        try:
            if process.stdout.readline().strip() != "ready":
                raise RuntimeError("Rust sampler failed to start")
            yield None
            for _ in range(length):
                yield int(process.stdout.readline())
            if process.wait():
                raise RuntimeError("Rust sampler failed")
        finally:
            if process.poll() is None:
                process.terminate()


def local_model(name, run):
    """Describe a local model without sending a path or trusting its file name."""
    config = Config.load(run / "config.json")
    weights = run / "weights.safetensors"
    with weights.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "name": name,
        "architecture": config.architecture,
        "context": config.context,
        "size": weights.stat().st_size,
        "sha256": sha,
        "config_sha256": hashlib.sha256((run / "config.json").read_bytes()).hexdigest(),
    }


class Handler(BaseHTTPRequestHandler):
    def allowed(self):
        host = f"127.0.0.1:{self.server.server_port}"
        return self.headers.get("Host") == host and self.headers.get("Origin", "http://" + host) == "http://" + host

    def reply(self, data, mime):
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if not self.allowed():
            return self.send_error(403)
        if self.path == "/models":
            listing = {"models": self.server.models, "rust": RUST.is_file()}
            return self.reply(json.dumps(listing).encode(), "application/json")
        parts = self.path.split("/")
        if len(parts) == 4 and parts[1] == "download":
            name = unquote(parts[2])
            if name in self.server.runs and parts[3] in ("weights.safetensors", "config.json"):
                return self.reply((self.server.runs[name] / parts[3]).read_bytes(), "application/octet-stream")
        name = self.path[1:] or "playground.html"
        if name not in {"playground.html", "style.css", "playground.css", "playground.js", "playground-tools.js", "checkpoints.json", "assets/mini.png"}:
            return self.send_error(404)
        data = (DOCS / name).read_bytes()
        if name == "playground.html":
            data = data.replace(b"<body>", b"<body data-local>")
        self.reply(data, mimetypes.guess_type(name)[0])

    def event(self, **data):
        self.wfile.write((json.dumps(data) + "\n").encode())

    def do_POST(self):
        if not self.allowed() or self.path != "/generate" or self.headers.get("Content-Type") != "application/json":
            return self.send_error(403)
        start = perf_counter()
        try:
            size = int(self.headers["Content-Length"])
            if not 0 < size <= 16384:
                raise ValueError
            data = json.loads(self.rfile.read(size))
            run = self.server.runs[data["name"]]
            backend = data["backend"]
            length, seed, temp = int(data["length"]), int(data["seed"]), float(data["temp"])
            if backend not in ("python", "rust") or (backend == "rust" and not RUST.is_file()):
                raise ValueError
            if not 1 <= length <= 256 or not 0 <= seed <= 2147483647 or not 0.1 <= temp <= 2:
                raise ValueError
            kv_cache = data.get("kv_cache", False)
            if not isinstance(data["prompt"], str) or type(kv_cache) is not bool:
                raise ValueError
            ids = self.server.tokenizer.encode(data["prompt"]).ids
            if not ids or len(ids) > 2048:
                raise ValueError
        except (KeyError, TypeError, ValueError, OverflowError):
            return self.send_error(400)
        if not LOCK.acquire(False):
            return self.send_error(409)
        try:
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.end_headers()
            self.event(inputs=len(ids))
            with closing(tokens(run, backend, ids, length, temp, seed, kv_cache)) as stream:
                next(stream)
                ready = perf_counter()
                output = []
                for token in stream:
                    output.append(token)
                    now = perf_counter()
                    self.event(text=self.server.tokenizer.decode(output), count=len(output),
                               seconds=now-ready, total=now-start)
                self.event(done=True)
        except ConnectionError:
            pass
        except (OSError, ValueError, RuntimeError):
            self.event(error="Could not run this checkpoint. Check the local terminal.")
        finally:
            LOCK.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("runs", nargs="*", help="Local run folders or hf:NAME checkpoints")
    args = parser.parse_args()
    try:
        args.runs = [resolve_run(arg) for arg in args.runs]
    except (ValueError, OSError) as error:
        parser.error(str(error))
    runs = args.runs or [Path("runs/stories-10k"), *sorted(Path("runs/hub").glob("*")),
                         *sorted(Path("runs/paired-001").glob("*-*"))]
    selected = {run.name: run for run in runs if (run / "weights.safetensors").is_file()
                and (run / "config.json").is_file()}
    if not selected:
        parser.error("Download a model first with python -m gpt.download stories-10k")
    torch.set_num_threads(4)
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.runs = selected
        server.models = [local_model(name, run) for name, run in selected.items()]
        server.tokenizer = load_tokenizer(Path(os.getenv("FORGE_DATA", "datasets")))
        print(f"Open http://127.0.0.1:{server.server_port}/", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
