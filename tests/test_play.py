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

    def test_dashboard_startup_skips_refresh_native_build_and_inference(self):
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
            refresh.assert_not_called()
            build.assert_not_called()
            worker.assert_not_called()
            inference.assert_not_called()
            self.assertTrue(server.dashboard_only)
            self.assertIsNone(server.worker)

    def test_training_game_viewer_redirect(self):
        handler = Handler.__new__(Handler)
        handler.directory = "/tmp"
        handler.path = "/api/training-games?lineage=lineage&family=cg1&iteration=2&game=3&run=run1&viewer=1"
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
            self.assertEqual(source, "/api/training-games?lineage=lineage&family=cg1&iteration=2&game=3&run=run1&format=sgf")
            self.assertNotIn("record=", location)
            browse.assert_called_once_with(Path("/tmp"), "lineage", "cg1", "2", "3", run="run1")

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

    def test_empty_board_api_filters_snapshot_payload(self):
        def snapshot(name, size=9):
            return {"id": name, "board_size": size, "pass": 0.1,
                    "shared_src": f"image-{name}-{size}", "probabilities": [1]}

        with tempfile.TemporaryDirectory() as directory:
            artifacts = Path(directory) / "artifacts"
            (artifacts / "empty-board").mkdir(parents=True)
            (artifacts / "A").mkdir()
            (artifacts / "empty-board/data.json").write_text(json.dumps({
                "global_max": 0.5,
                "lineages": {
                    "A": [snapshot("cg1-r0001"), snapshot("cg1-r0002"),
                          snapshot("cg2-r0011"), snapshot("cg2-r0011", 13),
                          snapshot("cg2-r0012"), snapshot("cg2-r0013")],
                    "B": [snapshot("cg1-r0002")],
                },
            }))
            header = "family,iteration,global_iteration\n"
            (artifacts / "A/volume.csv").write_text(header + "".join(
                f"cg1,{i},{i}\n" for i in range(1, 100)
            ))
            (artifacts / "A/timing.csv").write_text(header + "cg2,11,101\n")
            (artifacts / "A/metrics.csv").write_text(header + "cg2,12,102\ncg2,12,102\ncg2,13,103")
            handler = Handler.__new__(Handler)
            handler.directory = directory

            def get(query):
                handler.path = "/api/empty-board" + query
                with patch.object(handler, "respond") as respond:
                    handler.do_GET()
                    return respond.call_args.args

            all_data, = get("")
            self.assertEqual(list(all_data["lineages"]), ["A", "B"])
            lineage, = get("?lineage=A")
            self.assertEqual(list(lineage["lineages"]), ["A"])
            self.assertEqual(len(lineage["lineages"]["A"]), 6)
            family, = get("?lineage=A&family=cg1")
            self.assertEqual([row["id"] for row in family["lineages"]["A"]], ["cg1-r0001", "cg1-r0002"])
            self.assertEqual(family["families"], ["cg1", "cg2"])
            recent, = get("?lineage=A&scope=recent")
            self.assertEqual(recent["global_max"], 0.5)
            self.assertEqual(recent["recent_count"], 100)
            self.assertEqual(list(recent["lineages"]), ["A"])
            self.assertEqual([(row["id"], row["board_size"]) for row in recent["lineages"]["A"]],
                             [("cg1-r0002", 9), ("cg2-r0011", 9), ("cg2-r0011", 13), ("cg2-r0012", 9)])
            self.assertNotIn("probabilities", recent["lineages"]["A"][0])
            missing, = get("?lineage=A&family=missing")
            self.assertEqual(missing["lineages"], {})
            self.assertEqual(get("?lineage=../A&scope=recent")[1], 400)
            self.assertEqual(get("?scope=recent")[1], 400)

    def test_policy_value_index_is_filtered_and_panels_are_read_only_for_the_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            artifacts = Path(directory) / "artifacts"
            report = artifacts / "empty-board"
            cache = report / "policy-value-cache"
            (cache / "A").mkdir(parents=True)
            (cache / "B").mkdir()
            (artifacts / "A").mkdir()
            (artifacts / "A/timing.csv").write_text(
                "family,iteration,global_iteration\ncg2,10,40\n"
            )
            (report / "policy-value-index.json").write_text(json.dumps({
                "render_version": 3,
                "models": [
                    {"id": "A/cg1-r0005", "lineage": "A", "family": "cg1", "round": 5,
                     "sizes": [9, 13], "sha256": "a"},
                    {"id": "cg2-r0010", "lineage": "A", "family": "cg2", "round": 10, "sizes": []},
                    {"id": "B/cg1-r0005", "lineage": "B", "family": "cg1", "round": 5,
                     "sizes": [9], "sha256": "b"},
                ],
            }))
            def panel(hash_value, image):
                return json.dumps({"signature": {"version": 3, "identity": {"sha256": hash_value}},
                                   "panel": {"policy_image": image}})

            (cache / "A/cg1-r0005-size9.rendered.json").write_text(panel("a", "selected"))
            (cache / "A/cg1-r0005-size13.rendered.json").write_text(panel("old", "stale"))
            (cache / "B/cg1-r0005-size9.rendered.json").write_text("invalid JSON")
            handler = Handler.__new__(Handler)
            handler.directory = directory

            def get(query):
                handler.path = "/api/empty-board/policy-value?" + query
                with patch.object(handler, "respond") as respond:
                    handler.do_GET()
                    return respond.call_args.args

            a, = get("lineage=A&family=cg1")
            self.assertEqual([model["id"] for model in a["models"]], ["A/cg1-r0005"])
            self.assertEqual(a["families"], ["cg1", "cg2"])
            self.assertNotIn("policy_image", json.dumps(a))
            recent, = get("lineage=A&scope=recent")
            self.assertEqual([model["id"] for model in recent["models"]], ["cg2-r0010"])
            self.assertEqual(recent["recent_count"], 1)
            self.assertEqual(get("model=A%2Fcg1-r0005"), ({"panels": {9: {"policy_image": "selected"}}},))
            self.assertEqual(get("model=cg2-r0010"), ({"panels": {}},))
            self.assertEqual(get("model=not-published")[1], 404)
            self.assertEqual(get("model=../cg2-r0010")[1], 400)

    def test_training_routes_without_worker(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "artifacts/lineage").mkdir(parents=True)
            (root / "artifacts/lineage/metrics.csv").write_text(
                "family,iteration,global_iteration,run,epoch,loss\n"
                "cg1,2,2,run1,1,2\ncg1,2,2,run1,2,1.9\ncg1,3,3,run1,1,1.8"
            )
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
            chart = root / ("python" + play.ECHARTS)
            chart.parent.mkdir()
            chart.write_text("/* vendored chart library */")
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
                        ("/api/training", 200, b'"id":"lineage"'),
                        ("/api/training-recent?lineage=lineage", 200,
                         b'[{"family":"cg1","iteration":2,"run":"run1","global_iteration":2}]'),
                        ("/api/training-recent?lineage=../lineage", 400, b'"error"'),
                        ("/api/champion-wins", 200, b'"wins":[["","0"],["1",""]]'),
                        ("/api/empty-board", 200, b'"shared_src":"data:image/png;base64,test"'),
                        ("/api/bot", 200, b'"available":false'),
                    ]:
                        client.request("GET", route)
                        response = client.getresponse()
                        self.assertEqual(response.status, status, route)
                        self.assertIn(expected, response.read())
                        self.assertEqual(response.getheader("Cache-Control"), "no-store")
                    client.request("GET", play.ECHARTS)
                    response = client.getresponse()
                    self.assertEqual(response.status, 200)
                    self.assertEqual(response.read(), chart.read_bytes())
                    immutable = "public, max-age=31536000, immutable"
                    self.assertEqual(response.getheader("Cache-Control"), immutable)
                    client.request("HEAD", play.ECHARTS, headers={
                        "If-Modified-Since": response.getheader("Last-Modified"),
                    })
                    response = client.getresponse()
                    self.assertEqual(response.status, 304)
                    self.assertEqual(response.getheader("Cache-Control"), immutable)
                    response.read()
                    chart.unlink()
                    client.request("GET", play.ECHARTS)
                    response = client.getresponse()
                    self.assertEqual(response.status, 404)
                    self.assertEqual(response.getheader("Cache-Control"), "no-store")
                    response.read()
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
