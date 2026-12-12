#!/usr/bin/env python3
"""CineSync live demo server: static website + REAL command execution API.

Run from the repository root:

    python3 web/server.py

Then open http://localhost:8000

The whole website runs live through this backend: every tab's buttons call
the whitelisted endpoints below, this server runs the actual Docker/Spark
commands on your machine, and the real terminal output streams back to the
page live (Server-Sent Events). Times and RMSE values shown in live mode
are measured from the run that just happened, never recorded results.

Safety
------
- Binds to 127.0.0.1 only (not reachable from the network).
- No arbitrary commands: request parameters are validated against fixed
  enums/ranges and only ever select among hard-coded command templates.
  Nothing from the request is executed as shell input.

API
---
GET  /api/health            -> {ok, mode:"live", features:[...]}
GET  /api/cluster/status    -> real Spark Master worker status
POST /api/run/start         -> {kind, workers?} kind in
                               recommendations|performance|fault|serial
GET  /api/run/stream        -> SSE: {type:"line",text} ... {type:"done",...}
GET  /api/live-data.json    -> website data exported by the last live
                               recommendations training run
POST /api/fault/kill-worker -> docker kill one spark-worker (fault run only)
POST /api/fault/recover     -> docker start the killed worker
POST /api/run/reset         -> clear run state when idle
(legacy aliases /api/fault/start and /api/fault/stream also work)
"""

from __future__ import annotations

import argparse
import http.server
import json
import socketserver
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

WEB_DIR = Path(__file__).resolve().parent
REPO_ROOT = WEB_DIR.parent
MASTER_JSON = "http://localhost:8080/json/"
EXPECTED_RMSE = 0.889161
ALLOWED_WORKERS = {1, 2, 4, 6}
ALLOWED_KINDS = {"recommendations", "performance", "fault", "serial"}


class Run:
    """One live run at a time, shared with SSE clients."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.lines: list[str] = []
        self.kind: str | None = None
        self.workers: int | None = None
        self.running = False
        self.done = False
        self.exit_code: int | None = None
        self.elapsed_sec: float | None = None
        self.result: dict = {}
        self.killed_container: str | None = None
        self.started_at: float | None = None

    def log(self, line: str) -> None:
        with self.cond:
            self.lines.append(line.rstrip("\n"))
            self.cond.notify_all()

    def begin(self, kind: str, workers: int | None) -> bool:
        with self.cond:
            if self.running:
                return False
            self.lines = []
            self.kind = kind
            self.workers = workers
            self.running = True
            self.done = False
            self.exit_code = None
            self.elapsed_sec = None
            self.result = {}
            self.killed_container = None
            self.started_at = None
            self.cond.notify_all()
            return True

    def finish(self, exit_code: int, elapsed: float, result: dict) -> None:
        with self.cond:
            self.running = False
            self.done = True
            self.exit_code = exit_code
            self.elapsed_sec = round(elapsed, 1)
            self.result = result
            self.cond.notify_all()

    def reset(self) -> bool:
        with self.cond:
            if self.running:
                return False
            self.lines = []
            self.kind = None
            self.done = False
            self.exit_code = None
            self.elapsed_sec = None
            self.result = {}
            self.killed_container = None
            self.cond.notify_all()
            return True


RUN = Run()


def cluster_status() -> dict:
    try:
        with urllib.request.urlopen(MASTER_JSON, timeout=3) as resp:
            data = json.loads(resp.read())
    except Exception as exc:
        return {"ok": False, "alive": 0, "workers": [], "activeApps": 0,
                "error": f"Spark Master not reachable: {exc}"}
    workers = [
        {"id": w.get("id", ""), "host": w.get("host", ""),
         "state": w.get("state", ""), "cores": w.get("cores"),
         "memory": w.get("memory")}
        for w in data.get("workers", [])
    ]
    return {"ok": True,
            "alive": sum(1 for w in workers if w["state"] == "ALIVE"),
            "workers": workers,
            "activeApps": len(data.get("activeapps", []))}


def stream_command(cmd: list[str]) -> int:
    RUN.log("$ " + " ".join(cmd))
    proc = subprocess.Popen(cmd, cwd=REPO_ROOT, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)
    assert proc.stdout is not None
    for line in proc.stdout:
        RUN.log(line)
    return proc.wait()


def read_container_json(path: str) -> dict:
    read = subprocess.run(
        ["docker", "exec", "cinesync-spark-master", "cat", path],
        cwd=REPO_ROOT, capture_output=True, text=True,
    )
    try:
        return json.loads(read.stdout)
    except Exception:
        return {}


def scale_workers(workers: int) -> None:
    RUN.log(f"$ docker compose up -d --scale spark-worker={workers}")
    setup = subprocess.run(
        ["docker", "compose", "up", "-d", "--scale", f"spark-worker={workers}"],
        cwd=REPO_ROOT, capture_output=True, text=True,
    )
    for line in (setup.stdout + setup.stderr).splitlines():
        if line.strip():
            RUN.log(line)
    for _ in range(30):
        if cluster_status()["alive"] >= workers:
            break
        time.sleep(2)
    RUN.log(f"Alive workers: {cluster_status()['alive']}/{workers}")


def execute_run(kind: str, workers: int | None) -> None:
    started = time.time()
    RUN.started_at = started
    exit_code = 1
    result: dict = {}
    try:
        if kind == "serial":
            exit_code = stream_command([
                "docker", "exec", "cinesync-spark-master", "python3",
                "src/serial/als_serial.py", "--data", "data/sample/ratings.csv",
                "--json-out", "/tmp/cinesync_serial.json",
            ])
            raw = read_container_json("/tmp/cinesync_serial.json")
            result = {"rmse": raw.get("rmse"),
                      "elapsed_sec": raw.get("elapsed_sec"),
                      "n_eval": raw.get("evaluated_test_samples"),
                      "workers": 0}
        elif kind == "recommendations":
            scale_workers(4)
            exit_code = stream_command([
                "docker", "exec", "cinesync-spark-master", "spark-submit",
                "--master", "spark://spark-master:7077",
                "web/live_recommend.py",
            ])
            raw = read_container_json("/tmp/cinesync_live_result.json")
            result = {"rmse": raw.get("rmse"),
                      "elapsed_sec": raw.get("elapsed_sec"),
                      "n_eval": raw.get("n_eval"),
                      "trainedAt": raw.get("trainedAt"),
                      "dataUrl": "/api/live-data.json",
                      "workers": 4}
        else:  # performance | fault
            w = workers or 4
            scale_workers(w)
            exit_code = stream_command([
                "docker", "exec", "cinesync-spark-master", "spark-submit",
                "--master", "spark://spark-master:7077",
                "src/distributed/als_spark.py",
                "--data", "data/ml-1m/ratings.dat",
                "--rank", "10", "--reg", "0.1", "--max-iter", "5",
                "--seed", "42", "--partitions", str(w * 2),
                "--json-out", "/tmp/cinesync_perf.json",
            ])
            raw = read_container_json("/tmp/cinesync_perf.json")
            result = {"rmse": raw.get("rmse"),
                      "elapsed_sec": raw.get("elapsed_sec"),
                      "n_eval": raw.get("evaluated_test_samples"),
                      "workers": w}
    except Exception as exc:  # docker missing, etc. — report honestly
        RUN.log(f"[error] {exc}")
        exit_code = 1
    elapsed = time.time() - started
    if result.get("elapsed_sec") is None:
        result["elapsed_sec"] = round(elapsed, 1)
    RUN.log(f"[done] kind={kind} exit={exit_code} elapsed={elapsed:.1f}s "
            f"rmse={result.get('rmse')}")
    RUN.finish(exit_code, elapsed, result)


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WEB_DIR), **kwargs)

    def send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        pass

    def do_GET(self):
        if self.path == "/api/health":
            self.send_json({"ok": True, "mode": "live",
                            "features": ["recommendations", "performance",
                                         "fault", "serial"]})
        elif self.path == "/api/cluster/status":
            self.send_json(cluster_status())
        elif self.path in ("/api/run/stream", "/api/fault/stream"):
            self.stream_run()
        elif self.path == "/api/live-data.json":
            live = WEB_DIR / "live_data.json"
            if live.exists():
                body = live.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_json({"ok": False,
                                "error": "no live model trained yet"}, 404)
        elif self.path.startswith("/api/"):
            self.send_json({"ok": False, "error": "unknown endpoint"}, 404)
        else:
            super().do_GET()

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b""
        try:
            body = json.loads(raw) if raw else {}
        except Exception:
            body = {}

        if self.path in ("/api/run/start", "/api/fault/start"):
            kind = body.get("kind") or ("fault" if "fault" in self.path else None)
            workers = body.get("workers")
            if kind not in ALLOWED_KINDS:
                self.send_json({"ok": False, "error": f"kind must be one of {sorted(ALLOWED_KINDS)}"}, 400)
                return
            if workers is not None and workers not in ALLOWED_WORKERS:
                self.send_json({"ok": False, "error": "workers must be 1, 2, 4 or 6"}, 400)
                return
            if kind == "fault":
                workers = 4
            if not RUN.begin(kind, workers):
                self.send_json({"ok": False, "error": "a run is already active"}, 409)
                return
            threading.Thread(target=execute_run, args=(kind, workers),
                             daemon=True).start()
            self.send_json({"ok": True, "started": True, "kind": kind,
                            "workers": workers})

        elif self.path == "/api/fault/kill-worker":
            if not RUN.running or RUN.kind != "fault":
                self.send_json({"ok": False, "error": "no fault run is active"}, 409)
                return
            ids = subprocess.run(
                ["docker", "compose", "ps", "-q", "spark-worker"],
                cwd=REPO_ROOT, capture_output=True, text=True,
            ).stdout.split()
            if not ids:
                self.send_json({"ok": False, "error": "no spark-worker container found"}, 500)
                return
            victim = ids[-1]
            RUN.log(f"$ docker kill {victim}")
            result = subprocess.run(["docker", "kill", victim], cwd=REPO_ROOT,
                                    capture_output=True, text=True)
            if result.returncode != 0:
                RUN.log(result.stderr.strip())
                self.send_json({"ok": False, "error": result.stderr.strip()}, 500)
                return
            RUN.killed_container = victim
            RUN.log("[break] worker killed mid-training; watch Spark retry its tasks")
            self.send_json({"ok": True, "container": victim})

        elif self.path == "/api/fault/recover":
            if not RUN.killed_container:
                self.send_json({"ok": False, "error": "no killed worker to recover"}, 409)
                return
            victim = RUN.killed_container
            RUN.log(f"$ docker start {victim}")
            result = subprocess.run(["docker", "start", victim], cwd=REPO_ROOT,
                                    capture_output=True, text=True)
            if result.returncode != 0:
                RUN.log(result.stderr.strip())
                self.send_json({"ok": False, "error": result.stderr.strip()}, 500)
                return
            RUN.killed_container = None
            RUN.log("[recover] worker restarted; waiting for it to rejoin as ALIVE")
            self.send_json({"ok": True, "container": victim})

        elif self.path in ("/api/run/reset", "/api/fault/reset"):
            if RUN.reset():
                self.send_json({"ok": True})
            else:
                self.send_json({"ok": False, "error": "run still active"}, 409)
        else:
            self.send_json({"ok": False, "error": "unknown endpoint"}, 404)

    def stream_run(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        sent = 0
        try:
            while True:
                with RUN.cond:
                    if sent >= len(RUN.lines) and not RUN.done:
                        RUN.cond.wait(timeout=15)
                    new_lines = RUN.lines[sent:]
                    sent = len(RUN.lines)
                    done = RUN.done
                    payload = {"kind": RUN.kind, "exitCode": RUN.exit_code,
                               "elapsedSec": RUN.elapsed_sec,
                               "result": RUN.result,
                               "expectedRmse": EXPECTED_RMSE}
                for line in new_lines:
                    self.wfile.write(
                        f"data: {json.dumps({'type': 'line', 'text': line})}\n\n".encode())
                if new_lines:
                    self.wfile.flush()
                if done:
                    self.wfile.write(
                        f"data: {json.dumps({'type': 'done', **payload})}\n\n".encode())
                    self.wfile.flush()
                    return
                if not new_lines:
                    self.wfile.write(b": heartbeat\n\n")
                    self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            return


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve CineSync website + live demo API")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()

    class Server(socketserver.ThreadingMixIn, socketserver.TCPServer):
        allow_reuse_address = True
        daemon_threads = True

    with Server((args.host, args.port), Handler) as server:
        print(f"CineSync website (WHOLE site live): http://{args.host}:{args.port}")
        print("Recommendations, Performance and Fault Tolerance tabs run "
              "REAL Docker/Spark commands from this machine.")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nStopped.")


if __name__ == "__main__":
    main()
