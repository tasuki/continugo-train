import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from continugo_train import plot_ratings


class BoardPlotTests(unittest.TestCase):
    def test_overview_larger_boards_only_include_champions(self):
        points = [
            plot_ratings.Point("cg12-r0060", 1000, 1824, 59, False, "lineage", champion=True),
            plot_ratings.Point("cg14-r0035", 3000, 1900, 50, False, "lineage", champion=True),
        ]
        sources = {
            name: {"progress": {"data_positions": positions}, "family": "cg14"}
            for name, positions in [("cg13-r0060", 2000), ("cg14-r0035", 3000)]
        }
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "ratings.png"
            for size in (13, 19):
                (output.parent / f"networks{size}.csv").write_text(
                    "network,rating,deviation,games\n"
                    "cg12-r0060,1824,0,40\n"
                    "cg13-r0060,1750,78,40\n"
                    "cg14-r0035,1900,50,40\n"
                )
            for champions_only in (False, True):
                with (
                    patch("continugo_train.lineage_ratings.sources", return_value=sources),
                    patch.object(plot_ratings, "save_figure") as save,
                ):
                    plot_ratings.plot(points, output, champions_only=champions_only)
                plt, figure, _ = save.call_args.args
                try:
                    for axis in figure.axes[1:]:
                        positions = {
                            float(x)
                            for line in axis.lines
                            for x in line.get_xdata()
                        }
                        self.assertIn(3000, positions)
                        self.assertEqual(2000 in positions, not champions_only)
                        self.assertEqual(axis.collections[-1].get_offsets().tolist(), [[1000, 1824]])
                finally:
                    plt.close(figure)

    def test_three_panels_share_d_and_show_anchor_at_its_actual_d(self):
        points = [
            plot_ratings.Point("random", 0, 100, 0, True),
            plot_ratings.Point("cg12-r0060", 1000, 1824, 59, False, "cg12", champion=True),
            plot_ratings.Point("cg13-r0060", 2000, 1750, 78, False, "cg13", champion=False),
        ]
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "20261122/ratings.png"
            with patch.object(plot_ratings, "save_figure") as save:
                plot_ratings.plot(points, output)
            plt, figure, _ = save.call_args.args
            try:
                axes = figure.axes
                self.assertEqual([axis.get_title() for axis in axes], ["9×9", "13×13", "19×19"])
                self.assertTrue(axes[0].get_shared_x_axes().joined(axes[0], axes[2]))
                self.assertEqual(axes[0].get_xlim(), axes[2].get_xlim())
                for axis in axes[1:]:
                    self.assertEqual(axis.collections[-1].get_offsets().tolist(), [[1000, 1824]])
            finally:
                plt.close(figure)
            with patch.object(plot_ratings, "save_figure") as save:
                plot_ratings.plot(points, Path(temporary) / "20261111/ratings.png")
            plt, figure, _ = save.call_args.args
            self.assertEqual(len(figure.axes), 1)
            plt.close(figure)


if __name__ == "__main__":
    unittest.main()
