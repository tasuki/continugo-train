import csv
import json
import tempfile
import unittest
from pathlib import Path

from continugo_train.champion_wins import dashboard_data, root_result, update


class ChampionWinsTests(unittest.TestCase):
    def test_order_counts_cross_lineage_and_missing_pairs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for lineage, names in (("22", ["c", "d"]), ("11", ["a", "b"])):
                store = root / lineage
                store.mkdir()
                (store / "champions.json").write_text(json.dumps({
                    "history": [{"model": n} for n in ["random", *names]],
                }))
                (store / "sgfs/day").mkdir(parents=True)
            for seed, (black, white, result) in enumerate([
                ("a", "b", "B+1"), ("b", "a", "W+R"),
                ("b", "a", "B+2"), ("a", "b", "0"),
                ("a", "b", None), ("a", "random", "B+1"),
                ("a", "rejected", "B+1"), ("a", "c", "W+3"),
            ]):
                path = root / "11/sgfs/day" / f"{black}-vs-{white}-seed{seed}.sgf"
                path.write_text('(;C[fake RE[B+999\\] here]'
                                + (f"RE[{result}]" if result else "") + ';B[])')
            output = update(root)
            self.assertFalse(output.with_suffix(".html").exists())
            with output.open() as stream:
                reader = csv.DictReader(stream)
                rows = list(reader)
            self.assertEqual(reader.fieldnames, ["champion", "random", "a", "b", "c", "d"])
            self.assertEqual([r["champion"] for r in rows], reader.fieldnames[1:])
            self.assertEqual(rows[0]["a"], "0")
            self.assertEqual(rows[1]["random"], "1")
            self.assertEqual(rows[0]["random"], "")
            self.assertEqual(rows[1]["b"], "2")
            self.assertEqual(rows[2]["a"], "1")
            self.assertEqual(rows[1]["c"], "0")
            self.assertEqual(rows[3]["a"], "1")
            self.assertEqual(rows[1]["d"], "")
            self.assertEqual(rows[1]["a"], "")
            before = output.read_bytes()
            update(root)
            self.assertEqual(output.read_bytes(), before)

    def test_draw_only_and_truncation_only_have_zero_wins(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store = root / "lineage"
            (store / "sgfs/day").mkdir(parents=True)
            (store / "champions.json").write_text(json.dumps({
                "history": [{"model": n} for n in ["a", "b", "c"]],
            }))
            for opponent, result in [("b", "RE[0]"), ("c", "")]:
                (store / f"sgfs/day/a-vs-{opponent}-seed1.sgf").write_text(f"(;{result};B[])")
            with update(root).open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(rows[1]["b"], "0")
            self.assertEqual(rows[1]["c"], "0")

    def test_dashboard_splits_board_sizes_and_excludes_non_champions(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "artifacts"
            store = root / "lineage"
            (store / "sgfs/day").mkdir(parents=True)
            (store / "champions.json").write_text(json.dumps({
                "history": [{"model": n} for n in ["random", "a", "b", "unused"]],
            }))
            for seed, (size, black, white, result) in enumerate([
                (9, "a", "b", "B+1"), (13, "a", "b", "W+2"),
                (19, "a", "random", "0"), (19, "a", "rejected", "B+1"),
                (13, "a", "b", None),
            ]):
                path = store / "sgfs/day" / f"{black}-vs-{white}-seed{seed}.sgf"
                path.write_text(f"(;SZ[{size}]" + (f"RE[{result}]" if result else "") + ";B[])")
                if seed == 1:
                    path.with_suffix(".nn.html").write_text("report")
            boards = dashboard_data(root)["boards"]
            self.assertEqual([b["size"] for b in boards], [9, 13, 19])
            self.assertEqual(boards[0]["names"], ["a", "b"])
            self.assertEqual(boards[0]["wins"], [["", "1"], ["0", ""]])
            self.assertEqual(boards[1]["wins"], [["", "0"], ["1", ""]])
            self.assertEqual(len(boards[1]["games"]["0:1"]), 2)
            self.assertTrue(boards[1]["games"]["0:1"][0]["nn"].endswith(".nn.html"))
            self.assertEqual(boards[2]["names"], ["random", "a"])
            self.assertEqual(boards[2]["wins"], [["", "0"], ["0", ""]])
            for board in boards:
                self.assertNotIn("rejected", board["names"])
                self.assertNotIn("unused", board["names"])

    def test_dashboard_game_moves_and_dates(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store = root / "lineage"
            (store / "sgfs/09/2026-11-22").mkdir(parents=True)
            (store / "champions.json").write_text(json.dumps({
                "history": [{"model": "a"}, {"model": "b"}],
            }))
            path = store / "sgfs/09/2026-11-22/a-vs-b-seed1.sgf"
            path.write_text('(;SZ[9]RE[B+R]DT[2026-11-22]C[fake ;B[aa\\]];B[aa];W[])')
            game = dashboard_data(root)["boards"][0]["games"]["0:1"][0]
            self.assertEqual(game["moves"], 2)
            self.assertEqual(game["date"], "2026-11-22")
            # Changed records invalidate cached counts; passes count as moves.
            path.write_text('(;SZ[9]RE[B+R];B[])')
            game = dashboard_data(root)["boards"][0]["games"]["0:1"][0]
            self.assertEqual(game["moves"], 1)
            self.assertEqual(game["date"], "2026-11-22")
            # Legacy paths omit the board-size directory.
            legacy = store / "sgfs/2026-11-21/a-vs-b-seed1.sgf"
            legacy.parent.mkdir()
            path.rename(legacy)
            game = dashboard_data(root)["boards"][0]["games"]["0:1"][0]
            self.assertEqual(game["date"], "2026-11-21")

    def test_family_dashboard_includes_non_champions_only_in_selected_family(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for lineage in ("A", "B"):
                store = root / lineage
                (store / "sgfs/13/day").mkdir(parents=True)
                (store / "champions.json").write_text(json.dumps({
                    "history": [{"model": "cg1-r0001" if lineage == "A" else "cg2-r0001"}],
                }))
            for lineage, black, white in [
                ("A", "cg1-r0001", "cg1-r0002"),
                ("A", "cg1-r0002", "random"),
                ("A", "cg10-r0001", "random"),
                ("B", "cg1-r0003", "random"),
            ]:
                (root / lineage / f"sgfs/13/day/{black}-vs-{white}-seed1.sgf").write_text(
                    "(;SZ[13]RE[B+1];B[])"
                )
            self.assertEqual(dashboard_data(root)["boards"][1]["names"], [])
            board = dashboard_data(root, family="cg1", lineage="A")["boards"][1]
            self.assertEqual(board["names"], ["random", "cg1-r0001", "cg1-r0002"])
            self.assertEqual(board["wins"][1][2], "1")
            self.assertEqual(len(board["games"]), 2)
            summary = dashboard_data(root, family="cg1", lineage="A", include_games=False)
            self.assertEqual(summary["boards"][1]["games"], {})
            self.assertEqual(sum(summary["boards"][1]["game_counts"].values()), 2)
            detail = dashboard_data(root, network="cg1-r0002", opponent="random", lineage="A")
            self.assertEqual(detail["boards"][1]["names"], ["random", "cg1-r0002"])
            self.assertEqual(sum(len(g) for g in detail["boards"][1]["games"].values()), 1)
            # A selected network includes non-champions and other-family opponents.
            (root / "A/sgfs/13/day/cg1-r0002-vs-cg10-r0001-seed2.sgf").write_text(
                "(;SZ[13]RE[0];B[])"
            )
            board = dashboard_data(root, network="cg1-r0002", lineage="A")["boards"][1]
            self.assertEqual(board["names"], ["random", "cg1-r0001", "cg1-r0002", "cg10-r0001"])
            self.assertEqual(len(board["games"]), 3)
            self.assertEqual(board["wins"][2], ["1", "0", "", "0"])
            (root / "A/sgfs/13/day/cg1-r0002-vs-random-seed3.sgf").write_text(
                "(;SZ[15]RE[B+1];B[])"
            )
            data = dashboard_data(root, network="cg1-r0002", lineage="A")
            self.assertEqual(data["network"], "cg1-r0002")
            board = next(b for b in data["boards"] if b["size"] == 15)
            self.assertEqual(board["names"], ["random", "cg1-r0002"])
            self.assertEqual(board["wins"][1][0], "1")

    def test_dashboard_orders_opponents_by_family_and_revision_numbers(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            games = root / "sgfs/09/day"
            games.mkdir(parents=True)
            network = "cg12-r1"
            opponents = ["random", "cg9-r2", "cg9-r10", "cg10-r1", "cg11-r1"]
            for opponent in reversed(opponents):
                (games / f"{network}-vs-{opponent}-seed1.sgf").write_text(
                    "(;SZ[9]RE[B+1];B[])"
                )
            board, = dashboard_data(root, sizes=(9,), network=network)["boards"]
            self.assertEqual(board["names"], [*opponents, network])
            selected = len(opponents)
            for index, opponent in enumerate(opponents):
                self.assertEqual(board["wins"][selected][index], "1")
                self.assertEqual(board["games"][f"{index}:{selected}"][0]["white"], opponent)

    def test_invalid_result_does_not_replace_csv(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "game.sgf"
            path.write_text("(;RE[bad];B[])")
            with self.assertRaisesRegex(ValueError, "unrecognized SGF result"):
                root_result(path)


if __name__ == "__main__":
    unittest.main()
