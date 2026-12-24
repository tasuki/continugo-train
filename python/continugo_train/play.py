"""Local browser play and training overview, with optional persistent move worker."""

import argparse
import functools
import json
import os
import subprocess
import threading
from contextlib import ExitStack
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlencode, urlsplit

from .evaluation import EvaluationConfig
from .runtime import inference_environment
from .selfplay import SelfplayConfig, arguments

ROOT = Path(__file__).resolve().parents[2]
# Treat this URL as immutable; a new ECharts build must use a new filename.
ECHARTS = "/continugo_train/vendor/echarts-5.6.0.min.js"


class Handler(SimpleHTTPRequestHandler):
    def translate_path(self, path):
        route = urlsplit(path).path
        if route == "/training-viewer.js":
            return str(Path(os.environ.get("CONTINUGO_VIEWER_BUNDLE", str(
                Path(self.directory).parent / "continugo/frontend/viewer/dist/continugo-viewer.js"
            ))))
        if route.rstrip("/") == "/training":
            return str(Path(__file__).with_name("training.html"))
        if route == "/continugo_train" or route.startswith("/continugo_train/"):
            return super().translate_path("/python" + path)
        frontend = getattr(self.server, "frontend", None)
        if frontend:
            # Keep the existing play UI at /; repository files remain available
            # at their normal paths (and the complete Python package via its alias).
            relative = Path(super().translate_path(path)).relative_to(self.directory)
            target = frontend / relative
            if target.exists():
                return str(target)
        return super().translate_path(path)

    def send_response(self, code, message=None):
        self.response_status = code
        super().send_response(code, message)

    def end_headers(self):
        if self.response_status in (200, 304) and urlsplit(self.path).path == ECHARTS:
            self.send_header("Cache-Control", "public, max-age=31536000, immutable")
        else:
            # CSVs are live snapshots; Last-Modified has only second precision.
            self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def respond(self, value, status=200):
        body = json.dumps(value, separators=(",", ":")).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        route = urlsplit(self.path).path
        query = parse_qs(urlsplit(self.path).query)
        if route == "/" and getattr(self.server, "dashboard_only", False) and not ({"sgf", "record"} & query.keys()):
            self.send_response(302)
            self.send_header("Location", "/training")
            self.end_headers()
        elif route == "/api/rated-game":
            from .training_games import rated_game

            query = parse_qs(urlsplit(self.path).query)
            try:
                self.respond(rated_game(Path(self.directory), query.get("path", [""])[0]))
            except OSError:
                self.respond({"error": "Game not found"}, 404)
            except (ValueError, KeyError, IndexError):
                self.respond({"error": "Invalid game"}, 400)
        elif route == "/api/training":
            from .training_data import manifest

            self.respond(manifest(Path(self.directory)))
        elif route == "/api/training-recent":
            from .training_data import recent_iterations
            from .training_games import identifier

            try:
                lineage = identifier(query.get("lineage", [""])[0])
            except ValueError as error:
                self.respond({"error": str(error)}, 400)
            else:
                self.respond(recent_iterations(Path(self.directory) / "artifacts" / lineage))
        elif route == "/api/training-games":
            from .training_games import browse

            query = parse_qs(urlsplit(self.path).query)
            try:
                result = browse(
                    Path(self.directory), query.get("lineage", [""])[0],
                    query.get("family", [""])[0], query.get("iteration", [None])[0],
                    query.get("game", [None])[0], run=query.get("run", [None])[0],
                )
                if query.get("viewer") == ["1"]:
                    self.send_response(302)
                    source = "/api/training-games?" + urlencode({
                        key: values[0] for key, values in query.items() if key != "viewer"
                    } | {"format": "sgf"})
                    self.send_header("Location", "/?sgf=" + quote(source, safe="") + "#move=0")
                    self.end_headers()
                elif query.get("format") == ["sgf"]:
                    body = result["sgf"].encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/x-go-sgf; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.respond(result)
            except FileNotFoundError as error:
                self.respond({"error": str(error)}, 404)
            except (ValueError, KeyError) as error:
                self.respond({"error": str(error)}, 400)
        elif route == "/api/champion-wins":
            from .champion_wins import dashboard_data

            query = parse_qs(urlsplit(self.path).query)
            self.respond(dashboard_data(
                Path(self.directory) / "artifacts",
                family=query.get("family", [""])[0],
                lineage=query.get("lineage", [""])[0],
                network=query.get("network", [""])[0],
                opponent=query.get("opponent", [""])[0],
                include_games=query.get("games", [""])[0] == "1",
                sizes=(int(query["size"][0]),) if query.get("size", [""])[0].isdigit() else (9, 13, 19),
            ))
        elif route == "/api/empty-board/policy-value":
            from .empty_board.policy_value_data import catalog, panels

            root = Path(self.directory)
            try:
                if "model" in query:
                    data = panels(root, query["model"][0])
                else:
                    data = catalog(root, lineage=query.get("lineage", [""])[0],
                                   family=query.get("family", [""])[0], scope=query.get("scope", [""])[0])
            except FileNotFoundError as error:
                self.respond({"error": str(error)}, 404)
            except json.JSONDecodeError:
                self.respond({"error": "Policy & value data is unavailable"}, 503)
            except ValueError as error:
                self.respond({"error": str(error)}, 400)
            else:
                self.respond(data)
        elif route == "/api/empty-board":
            from .empty_board import dashboard_data

            query = parse_qs(urlsplit(self.path).query)
            try:
                data = dashboard_data(
                    self.directory, lineage=query.get("lineage", [""])[0],
                    family=query.get("family", [""])[0], scope=query.get("scope", [""])[0],
                )
            except json.JSONDecodeError:
                self.respond({"error": "Empty-board report is unavailable"}, 503)
            except ValueError as error:
                self.respond({"error": str(error)}, 400)
            else:
                self.respond(data)
        elif route == "/api/bot":
            self.respond(
                {
                    "available": getattr(self.server, "worker", None) is not None,
                    "simulations": self.server.simulations,
                }
            )
        else:
            return super().do_GET()

    def do_POST(self):
        if urlsplit(self.path).path != "/api/move":
            self.send_error(404)
            return
        if self.headers.get("Origin") not in (None, f"http://{self.headers.get('Host')}"):
            self.send_error(403)
            return
        if getattr(self.server, "worker", None) is None:
            self.respond(
                {"error": "No model loaded; restart with --model to play against a bot"}, 503
            )
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 2_000_000:
                raise ValueError("Invalid request size")
            request = json.loads(self.rfile.read(length))
            with self.server.worker_lock:
                worker = self.server.worker
                worker.stdin.write(json.dumps(request) + "\n")
                worker.stdin.flush()
                line = worker.stdout.readline()
                if not line:
                    raise ValueError("Move worker stopped; restart the server")
                response = json.loads(line)
            status = 400 if "error" in response else 200
        except (ValueError, OSError) as error:
            status, response = 400, {"error": str(error)}
        self.respond(response, status)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", type=Path, help="optional: load a bot and build the play frontend"
    )
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--simulations", type=int, default=EvaluationConfig.gate_simulations)
    parser.add_argument("--port", type=int, default=9072)
    args = parser.parse_args(argv)
    with ExitStack() as stack:
        worker = None
        frontend = ROOT.parent / "continugo/frontend/public"
        if args.model:
            library, environment = inference_environment(args.device)
            subprocess.run(
                ["cargo", "build", "--locked", "--release", "--bin", "play"], cwd=ROOT, check=True
            )
            frontend = ROOT.parent / "continugo/frontend"
            subprocess.run(["mise", "run", "build"], cwd=frontend, check=True)
            command = [
                str(ROOT / "target/release/play"),
                "--model",
                str(args.model.resolve()),
                "--device",
                args.device,
                "--ort-library",
                str(library),
            ]
            config = SelfplayConfig(simulations=args.simulations)
            command += arguments(
                config.evaluation_search()
                | {
                    name: getattr(config, name)
                    for name in ("inference_threads", "feature_threads", "cache_bytes")
                }
            )
            worker = stack.enter_context(
                subprocess.Popen(
                    command,
                    env=environment,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    text=True,
                    bufsize=1,
                )
            )
            stack.callback(worker.terminate)
            frontend = frontend / "public"
        handler = functools.partial(Handler, directory=str(ROOT))
        server = stack.enter_context(ThreadingHTTPServer(("127.0.0.1", args.port), handler))
        server.simulations = args.simulations
        server.worker = worker
        server.frontend = frontend
        server.dashboard_only = worker is None
        server.worker_lock = threading.Lock()
        print(f"Training at http://127.0.0.1:{args.port}/training", flush=True)
        if worker:
            print(f"Play at http://127.0.0.1:{args.port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
