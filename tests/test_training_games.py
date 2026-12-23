"""Read-only game browser follows recorded SGF provenance."""
import json
import tempfile
import unittest
from pathlib import Path

import torch

from continugo_train import training_games


class TrainingGamesTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.loop = self.root / 'runs/run1/loop'
        self.loop.mkdir(parents=True)
        store = self.root / 'artifacts/lineage'
        store.mkdir(parents=True)
        (store / 'volume.csv').write_text('run,family\nrun1,cg1\n')
        self.game = self.loop / 'iteration-0001/game.sgf'
        self.game.parent.mkdir()
        self.game.write_text('(;FF[9071]GM[9071]SZ[9];B[])')
        self.state = {'iterations': [{'number': 1, 'games': [
            {'path': 'iteration-0001/game.sgf', 'board_size': 9, 'moves': 1}, None,
        ]}]}
        self.save()
        self.addCleanup(training_games.snapshot.cache_clear)

    def save(self):
        torch.save(self.state, self.loop / 'loop.pt')

    def test_mutual_game_replay(self):
        path = self.root / 'artifacts/lineage/mutual.sgf'
        path.write_text('(;FF[9071]GM[9071]SZ[9]KM[7.5]RE[W+3];B[])')
        result = training_games.rated_game(self.root, 'artifacts/lineage/mutual.sgf')
        self.assertEqual(result['moves'], 1)
        self.assertEqual(result['board_size'], 9)
        self.assertEqual(result['komi'], 7.5)
        self.assertEqual(result['sgf'], path.read_text())
        with self.assertRaises(ValueError):
            training_games.rated_game(self.root, '../outside.sgf')
        with self.assertRaises(ValueError):
            training_games.rated_game(self.root, 'runs/run1/loop/iteration-0001/game.sgf')

    def test_iterations_games_and_replay(self):
        def browse(**kw):
            return training_games.browse(self.root, 'lineage', 'cg1', **kw)
        self.assertEqual(browse()['iterations'], [
            {'run': 'run1', 'iteration': 1, 'games': 1, 'board_sizes': [9]}])
        self.assertTrue(browse(iteration='1')['games'][0]['available'])
        self.assertEqual(browse(iteration='1', game='1')['sgf'], self.game.read_text())
        with self.assertRaises(FileNotFoundError):
            browse(iteration='1', game='0')
        self.game.unlink()
        self.assertFalse(browse(iteration='1')['games'][0]['available'])
        with self.assertRaises(FileNotFoundError):
            browse(iteration='1', game='1')

    def test_rejects_traversal_and_outside_game_sources(self):
        with self.assertRaises(ValueError):
            training_games.browse(self.root, '../lineage', 'cg1')
        self.state['iterations'][0]['games'][0]['path'] = '/etc/passwd'
        self.save()
        with self.assertRaises(ValueError):
            training_games.browse(self.root, 'lineage', 'cg1', '1', '1')

    def prepare_live_run(self):
        (self.root / 'artifacts/lineage/volume.csv').unlink()
        (self.loop.parent / 'launch.json').write_text(json.dumps({
            'family': 'cg1', 'config': {'model_store': str(self.root / 'artifacts/lineage')},
        }))
        self.state['iterations'][0]['games'] = [None, None]
        self.state['iterations'][0]['selfplay_attempts'] = [
            {'path': 'iteration-0001/selfplay/attempt-0001', 'indices': [0, 1]}]
        self.save()
        folder = self.loop / 'iteration-0001/selfplay/attempt-0001'
        folder.mkdir(parents=True)
        return folder

    def test_live_family_before_first_volume_row(self):
        from continugo_train.training_data import manifest

        folder = self.prepare_live_run()
        # The catalog still has historical charts but no volume rows for this run.
        (self.root / 'artifacts/lineage/timing.csv').write_text('family,run\\n')
        catalog = manifest(self.root)
        self.assertEqual(catalog['lineages'][0]['families'], ['cg1'])
        self.assertEqual(training_games.browse(self.root, 'lineage', 'cg1')['iterations'], [])
        path = folder / 'game-000001-size9-seed0.sgf'
        path.write_text(self.game.read_text())
        result = training_games.browse(self.root, 'lineage', 'cg1')
        self.assertEqual(result['iterations'][0]['games'], 1)
        # New output is observed even when loop.pt has not changed.
        other = folder / 'game-000002-size9-seed1.sgf'
        other.write_text('(;FF[9071]SZ[9];B[')
        self.assertEqual(training_games.browse(self.root, 'lineage', 'cg1')['iterations'][0]['games'], 1)
        other.write_text(self.game.read_text())
        self.assertEqual(training_games.browse(self.root, 'lineage', 'cg1')['iterations'][0]['games'], 2)
        self.assertEqual(training_games.browse(self.root, 'lineage', 'cg1', '1', '2')['sgf'], self.game.read_text())
        # Adoption does not duplicate the live record.
        self.state['iterations'][0]['games'][0] = {
            'path': str(path.relative_to(self.loop)), 'board_size': 9, 'moves': 1}
        self.save()
        self.assertEqual(training_games.browse(self.root, 'lineage', 'cg1')['iterations'][0]['games'], 2)
        with self.assertRaises(FileNotFoundError):
            training_games.browse(self.root, 'other-lineage', 'cg1')

    def test_live_games_keep_original_numbers_across_gaps_and_retries(self):
        folder = self.prepare_live_run()
        self.state['iterations'][0]['selfplay_attempts'][0]['indices'] = [1]
        self.save()
        (folder / 'game-000001-size9-seed1.sgf').write_text(self.game.read_text())
        rows = training_games.browse(self.root, 'lineage', 'cg1', '1')['games']
        self.assertEqual([row['game'] for row in rows], [2])
        with self.assertRaises(FileNotFoundError):
            training_games.browse(self.root, 'lineage', 'cg1', '1', '1')
        self.assertEqual(training_games.browse(self.root, 'lineage', 'cg1', '1', '2')['moves'], 1)
        self.state['iterations'][0]['games'][0] = {
            'path': 'iteration-0001/game.sgf', 'board_size': 9, 'moves': 1}
        self.save()
        rows = training_games.browse(self.root, 'lineage', 'cg1', '1')['games']
        self.assertEqual([row['game'] for row in rows], [1, 2])
        self.assertEqual(training_games.browse(self.root, 'lineage', 'cg1', '1', '2')['moves'], 1)

    def test_live_attempt_cannot_escape_loop(self):
        folder = self.prepare_live_run()
        self.state['iterations'][0]['selfplay_attempts'][0]['path'] = '../..'
        self.save()
        (folder / 'game-000001-size9-seed0.sgf').write_text(self.game.read_text())
        self.assertEqual(training_games.browse(self.root, 'lineage', 'cg1')['iterations'], [])

    def test_recorded_estimates_use_post_move_black_perspective(self):
        sgf = r'''(;SZ[9]C[root ;B[] fake]
;B[]C[{"win_pct":60,"score":120,"policy":[["",1\]\]}]
;W[]C[{"win_pct":70,"score":-4.5}]
;B[]C[not JSON]
;W[]C[{"win_pct":null,"score":null}]
(;B[]C[{"win_pct":99,"score":1}])(;B[]C[{"win_pct":1,"score":-1}]))'''
        self.assertEqual(training_games.evaluations(sgf), [
            None, {'win_pct': 60, 'score': 120, 'pass_visits': 1, 'policy_visits': 1},
            {'win_pct': 30, 'score': 4.5},
            None, {'win_pct': None, 'score': None}, {'win_pct': 99, 'score': 1}])
        self.assertEqual(training_games.evaluations(
            '(;SZ[9];B[]C[{"win_pct":"bad","score":NaN}])'),
            [None, {'win_pct': None, 'score': None}])

    def test_recorded_score_spread_is_unsigned_and_optional(self):
        sgf = '''(;SZ[17]
;B[]C[{"win_pct":50,"score":120,"score_stddev":65.7}]
;W[]C[{"score":-15,"score_stddev":60}]
;B[]C[{"score":0,"score_stddev":-3}]
;W[]C[{"score":0,"score_stddev":1e999}]
;B[]C[{"score":0,"score_stddev":true}]
;W[]C[{"score":4,"score_stddev":0}])'''
        self.assertEqual(training_games.evaluations(sgf), [
            None,
            {'win_pct': 50, 'score': 120, 'score_stddev': 65.7},
            {'win_pct': None, 'score': 15, 'score_stddev': 60},
            {'win_pct': None, 'score': 0},
            {'win_pct': None, 'score': 0},
            {'win_pct': None, 'score': 0},
            {'win_pct': None, 'score': -4, 'score_stddev': 0},
        ])
        large = '1' + '0' * 310
        rows = training_games.evaluations(f'(;SZ[17];B[]C[{{"score":6,"score_stddev":{large}}}])')
        self.assertEqual(rows[1], {'win_pct': None, 'score': 6})

    def test_game_list_includes_result_and_replay_estimates(self):
        self.game.write_text('(;SZ[9]KM[8.5]RE[W+2.5];B[]C[{"win_pct":40,"score":-2.5}])')
        rows = training_games.browse(self.root, 'lineage', 'cg1', '1')['games']
        self.assertEqual(rows[0]['result'], 'W+2.5')
        replay = training_games.browse(self.root, 'lineage', 'cg1', '1', '1')
        self.assertEqual(replay['evaluations'][1], {'win_pct': 40, 'score': -2.5})
        self.assertEqual(replay['komi'], 8.5)

    def test_refresh_observes_new_loop_snapshot(self):
        training_games.browse(self.root, 'lineage', 'cg1')
        self.state['iterations'].append({'number': 2, 'games': [
            {'path': 'missing.sgf', 'board_size': 13, 'moves': 5}]})
        self.save()
        result = training_games.browse(self.root, 'lineage', 'cg1')
        self.assertEqual([row['iteration'] for row in result['iterations']], [1, 2])
