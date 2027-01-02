import unittest
from types import SimpleNamespace

from continugo_train.data import plan_batch_positions
from continugo_train.loop import LoopConfig
from continugo_train.train import Options


def game(identity, size, plies):
    return SimpleNamespace(game_id=identity, board_size=size, plies=tuple(range(plies)))


def refs(plans):
    return [(g.game_id, ply) for g, plies in plans for ply in plies]


class FreshReplayTests(unittest.TestCase):
    def setUp(self):
        self.games = [game('old9', 9, 300), game('old19', 19, 300),
                      game('new9', 9, 80), game('new19', 19, 140)]
        self.fresh = {'new9', 'new19'}

    def plan(self, percent, **kwargs):
        fields = dict(seed=42, epoch=0, training=True, limit=0, size_weights='9:1,19:1',
                      batch_size=8, size_sampling='downsample', position_budget=101,
                      fresh_ids=self.fresh, fresh_min_percent=percent)
        return plan_batch_positions(kwargs.pop('games', self.games), **(fields | kwargs))

    def test_floor_only_replaces_old_slots_and_preserves_board_budget(self):
        baseline, counts = self.plan(0)
        self.assertEqual(self.plan(0, fresh_ids=None), (baseline, {}))
        previous = baseline
        for floor in (25, 50, 100):
            plan, mix = self.plan(floor)
            self.assertEqual(self.plan(floor), (plan, mix))
            self.assertEqual([g.board_size for g, _ in baseline], [g.board_size for g, _ in plan])
            self.assertEqual(len(set(refs(plan))), 101)
            for size, rows in mix.items():
                self.assertEqual(rows['total'], counts[size]['total'])
                self.assertEqual(rows['fresh'], max(counts[size]['fresh'], (rows['total'] * floor + 99) // 100))
                self.assertEqual(rows['fresh'], sum(g.board_size == size and g.game_id in self.fresh for g, _ in plan))
            self.assertTrue(all(b == a for a, b in zip(refs(previous), refs(plan)) if a[0] in self.fresh))
            previous = plan

    def test_all_fresh_plan_stays_all_fresh_with_lower_floor(self):
        fresh_games = [g for g in self.games if g.game_id in self.fresh]
        baseline, mix = self.plan(0, games=fresh_games)
        self.assertEqual(self.plan(25, games=fresh_games), (baseline, mix))
        self.assertEqual(self.plan(50, games=fresh_games), (baseline, mix))
        self.assertTrue(all(rows['fresh'] == rows['total'] for rows in mix.values()))

    def test_fails_when_fresh_cannot_fill_quota_without_repeats(self):
        with self.assertRaisesRegex(ValueError, '50% on 9x9 needs .*only 0'):
            self.plan(50, fresh_ids={'new19'})
        with self.assertRaisesRegex(ValueError, '100% on 9x9 needs .*only 2'):
            self.plan(100, limit=2)

    def test_validation_never_uses_floor(self):
        self.assertEqual(self.plan(0, training=False), self.plan(100, training=False))

    def test_step_cap_rejected_and_loop_passes_floor_to_trainer(self):
        for options in (Options(fresh_min_percent=50, steps_per_epoch=1),
                        LoopConfig(fresh_min_percent=50, steps_per_epoch=1),
                        Options(fresh_min_percent=101)):
            with self.assertRaises(ValueError):
                options.validate()
        self.assertEqual(LoopConfig(fresh_min_percent=25).training_options({'options': {}}, 1).fresh_min_percent, 25)
