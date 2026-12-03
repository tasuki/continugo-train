import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from continugo_train import plot_ratings


class BoardPlotTests(unittest.TestCase):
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
