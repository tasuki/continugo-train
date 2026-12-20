"""The browser bridge uses one JSON line per request, including worker errors."""

import functools
import io
import json
import tempfile
import threading
import unittest
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

from continugo_train import play
from continugo_train.play import Handler


class PlayTests(unittest.TestCase):
    def test_browser_bridge(self):
        with tempfile.TemporaryDirectory() as directory:
            check_browser_bridge(Path(directory))

    def test_dashboard_startup_skips_native_build_and_inference(self):
        with (
            patch("continugo_train.training_data.refresh") as refresh,
            patch.object(play, "ThreadingHTTPServer") as http,
            patch.object(play.subprocess, "run") as build,
            patch.object(play.subprocess, "Popen") as worker,
            patch.object(play, "inference_environment") as inference,
        ):
            server = http.return_value.__enter__.return_value
            server.serve_forever.side_effect = KeyboardInterrupt
            play.main([])
            refresh.assert_called_once_with(play.ROOT)
            build.assert_not_called()
            worker.assert_not_called()
            inference.assert_not_called()
            self.assertTrue(server.dashboard_only)
            self.assertIsNone(server.worker)

    def test_training_game_viewer_redirect(self):
        handler = Handler.__new__(Handler)
        handler.directory = "/tmp"
        handler.path = "/api/training-games?lineage=lineage&family=cg1&iteration=2&game=3&viewer=1"
        with (
            patch("continugo_train.training_games.browse", return_value={"sgf": "(;SZ[9];B[])"}) as browse,
            patch.object(handler, "send_response") as status,
            patch.object(handler, "send_header") as header,
            patch.object(handler, "end_headers"),
        ):
            handler.do_GET()
            status.assert_called_once_with(302)
            location = header.call_args.args[1]
            source = parse_qs(urlsplit(location).query)["sgf"][0]
            self.assertEqual(source, "/api/training-games?lineage=lineage&family=cg1&iteration=2&game=3&format=sgf")
            self.assertNotIn("record=", location)
            browse.assert_called_once_with(Path("/tmp"), "lineage", "cg1", "2", "3")

    def test_dashboard_serves_viewer_for_sgf_urls(self):
        handler = Handler.__new__(Handler)
        handler.path = "/?sgf=%2Fartifacts%2Fgame.sgf"
        handler.server = SimpleNamespace(dashboard_only=True)
        with patch("http.server.SimpleHTTPRequestHandler.do_GET") as serve:
            handler.do_GET()
            serve.assert_called_once_with()

    def test_training_game_sgf_response(self):
        handler = Handler.__new__(Handler)
        handler.directory = "/tmp"
        handler.path = "/api/training-games?lineage=lineage&family=cg1&iteration=2&game=3&format=sgf"
        handler.wfile = io.BytesIO()
        sgf = "(;SZ[9]C[" + "x" * 100000 + "])"
        with (
            patch("continugo_train.training_games.browse", return_value={"sgf": sgf}),
            patch.object(handler, "send_response") as status,
            patch.object(handler, "send_header") as header,
            patch.object(handler, "end_headers"),
        ):
            handler.do_GET()
            status.assert_called_once_with(200)
            self.assertEqual(handler.wfile.getvalue(), sgf.encode())
            self.assertFalse(any(call.args[0] == "Location" for call in header.call_args_list))

    def test_training_routes_without_worker(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "artifacts/lineage").mkdir(parents=True)
            (root / "artifacts/lineage/metrics.csv").write_text("family,loss\ncg1,2\n")
            (root / "artifacts/lineage/champions.json").write_text(json.dumps({
                "history": [{"model": "cg1-r0001"}],
            }))
            (root / "artifacts/lineage/sgfs/13/day").mkdir(parents=True)
            (root / "artifacts/lineage/sgfs/13/day/cg1-r0001-vs-random-seed1.sgf").write_text(
                "(;SZ[13]RE[B+1];B[])"
            )
            (root / "artifacts/empty-board").mkdir()
            (root / "artifacts/empty-board/data.json").write_text(json.dumps({
                "global_max": 0.1, "lineages": {"lineage": [{
                    "id": "cg1-r0001", "board_size": 9, "pass": 0.01,
                    "shared_src": "data:image/png;base64,test", "probabilities": [1],
                }]},
            }))
            (root / "python/continugo_train").mkdir(parents=True)
            (root / "python/continugo_train/example.py").write_text("# exposed package file")
            with ThreadingHTTPServer(
                ("127.0.0.1", 0), functools.partial(Handler, directory=directory)
            ) as server:
                server.worker = None
                server.simulations = 128
                server.dashboard_only = True
                thread = threading.Thread(target=server.serve_forever)
                thread.start()
                client = HTTPConnection(*server.server_address)
                try:
                    for route, status, expected in [
                        ("/", 302, b""),
                        ("/training?lineage=lineage", 200, b"ContinuGo"),
                        ("/training/", 200, b"ContinuGo"),
                        ("/continugo_train/example.py", 200, b"exposed package file"),
                        ("/artifacts/lineage/metrics.csv", 200, b"cg1,2"),
                        ("/api/training", 200, b'"id": "lineage"'),
                        ("/api/champion-wins", 200, b'"wins": [["", "0"], ["1", ""]]'),
                        ("/api/empty-board", 200, b'"shared_src": "data:image/png;base64,test"'),
                        ("/api/bot", 200, b'"available": false'),
                    ]:
                        client.request("GET", route)
                        response = client.getresponse()
                        self.assertEqual(response.status, status, route)
                        self.assertIn(expected, response.read())
                        self.assertEqual(response.getheader("Cache-Control"), "no-store")
                    client.request("POST", "/api/move", "{}")
                    response = client.getresponse()
                    self.assertEqual(response.status, 503)
                    self.assertIn(b"No model loaded", response.read())
                finally:
                    client.close()
                    server.shutdown()
                    thread.join()


def check_browser_bridge(tmp_path):
    (tmp_path / "index.html").write_text("board")
    worker = SimpleNamespace(
        stdin=io.StringIO(),
        stdout=io.StringIO('{"move":null}\n{"error":"Game is finished"}\n'),
    )
    with ThreadingHTTPServer(
        ("127.0.0.1", 0), functools.partial(Handler, directory=str(tmp_path))
    ) as server:
        server.worker = worker
        server.worker_lock = threading.Lock()
        server.simulations = 73
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        client = HTTPConnection(*server.server_address)
        try:
            client.request("GET", "/")
            response = client.getresponse()
            assert response.status == 200
            assert response.read() == b"board"
            client.request("GET", "/api/bot")
            response = client.getresponse()
            assert response.status == 200
            assert json.loads(response.read()) == {"available": True, "simulations": 73}
            request = {"sgf": "(;FF[9071]GM[9071]SZ[9]KM[7])", "ply": 0}
            for status, expected in [(200, {"move": None}), (400, {"error": "Game is finished"})]:
                client.request("POST", "/api/move", json.dumps(request))
                response = client.getresponse()
                assert response.status == status
                assert json.loads(response.read()) == expected
            assert [json.loads(line) for line in worker.stdin.getvalue().splitlines()] == [
                request,
                request,
            ]
            client.request("POST", "/api/move", "not json")
            response = client.getresponse()
            assert response.status == 400
            assert "error" in json.loads(response.read())
        finally:
            client.close()
            server.shutdown()
            thread.join()
