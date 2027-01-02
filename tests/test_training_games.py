"""Read-only game browser follows recorded SGF provenance."""
import json
import os
import tempfile
import unittest
from pathlib import Path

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
        self.game_path = 'iteration-0001/selfplay/attempt-0001/game-000001-size9-seed0.sgf'
        self.game = self.loop / self.game_path
        self.game.parent.mkdir(parents=True)
        self.game.write_text('(;FF[9071]GM[9071]SZ[9];B[])')
        self.addCleanup(training_games.live_game.cache_clear)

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
            training_games.rated_game(self.root, f'runs/run1/loop/{self.game_path}')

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
        self.assertEqual(browse()['iterations'], [])
        with self.assertRaises(FileNotFoundError):
            browse(iteration='1')
        with self.assertRaises(FileNotFoundError):
            browse(iteration='1', game='1')

    def test_run_disambiguates_iterations_with_the_same_number(self):
        other = self.root / 'runs/run2/loop'
        other.mkdir(parents=True)
        (other / self.game_path).parent.mkdir(parents=True)
        sgf = '(;SZ[9];W[])'
        (other / self.game_path).write_text(sgf)
        (self.root / 'artifacts/lineage/volume.csv').write_text('run,family\nrun1,cg1\nrun2,cg1\n')
        with self.assertRaises(FileNotFoundError):
            training_games.browse(self.root, 'lineage', 'cg1', '1', '1')
        result = training_games.browse(self.root, 'lineage', 'cg1', '1', '1', run='run2')
        self.assertEqual(result['sgf'], sgf)
        with self.assertRaises(FileNotFoundError):
            training_games.browse(self.root, 'lineage', 'cg1', '1', '1', run='unrelated')
        with self.assertRaises(ValueError):
            training_games.browse(self.root, 'lineage', 'cg1', '1', '1', run='../run2')

    def test_rejects_traversal_and_outside_game_sources(self):
        with self.assertRaises(ValueError):
            training_games.browse(self.root, '../lineage', 'cg1')
        outside = self.root / 'outside.sgf'
        outside.write_text(self.game.read_text())
        self.game.unlink()
        self.game.symlink_to(outside)
        with self.assertRaises(FileNotFoundError):
            training_games.browse(self.root, 'lineage', 'cg1', '1', '1')

    def prepare_live_run(self):
        (self.root / 'artifacts/lineage/volume.csv').unlink()
        (self.loop.parent / 'launch.json').write_text(json.dumps({
            'family': 'cg1', 'config': {'model_store': str(self.root / 'artifacts/lineage')},
        }))
        folder = self.game.parent
        self.game = self.game.rename(self.loop / 'fixture.sgf')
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
        # New output is observed without any checkpoint.
        other = folder / 'game-000002-size9-seed1.sgf'
        other.write_text('(;FF[9071]SZ[9];B[')
        self.assertEqual(len(training_games.browse(self.root, 'lineage', 'cg1', '1')['games']), 1)
        other.write_text(self.game.read_text())
        self.assertEqual(training_games.browse(self.root, 'lineage', 'cg1')['iterations'][0]['games'], 2)
        self.assertEqual(training_games.browse(self.root, 'lineage', 'cg1', '1', '2')['sgf'], self.game.read_text())
        with self.assertRaises(FileNotFoundError):
            training_games.browse(self.root, 'other-lineage', 'cg1')

    def test_registered_source_is_visible_in_recent_before_volume(self):
        from continugo_train.training_data import manifest

        receipt = self.loop.parent / 'selfplay-source.json'
        receipt.write_text(json.dumps({'lineage': 'lineage', 'family': 'cg17'}))
        self.assertEqual(list(training_games.campaign_runs(self.root, 'lineage')), [])
        lineage = manifest(self.root)['lineages'][0]
        self.assertIn('cg17', lineage['families'])
        self.assertEqual(lineage['registered_game_families'], ['cg17'])
        self.assertEqual(lineage['active_game_families'], [])
        rows = training_games.browse(self.root, 'lineage', 'cg17')['iterations']
        self.assertEqual(rows, [dict(run='run1', iteration=1, games=1, board_sizes=[9], unlisted=True)])
        self.assertEqual(training_games.browse(self.root, 'lineage', 'cg17', 1, 1)['sgf'], self.game.read_text())
        self.assertEqual(list(training_games.registered_game_runs(self.root, 'other')), [])
        # Once volume claims the row, Recent uses its ordinary volume rank.
        (self.root / 'artifacts/lineage/volume.csv').write_text('run,family,iteration\nrun1,cg17,1\n')
        rows = training_games.browse(self.root, 'lineage', 'cg17')['iterations']
        self.assertEqual(rows, [dict(run='run1', iteration=1, games=1, board_sizes=[9])])

    def test_active_unpublished_iteration_is_marked_in_progress(self):
        from continugo_train.training_data import manifest

        first = self.prepare_live_run()
        (first / 'game-000001-size9-seed0.sgf').write_text(self.game.read_text())
        store = self.root / 'artifacts/lineage'
        volume = store / 'volume.csv'
        volume.write_text('run,family,iteration\nrun1,cg1,1\n')
        second = self.loop / 'iteration-0002/selfplay/attempt-0001'
        second.mkdir(parents=True)
        (second / 'game-000001-size9-seed1.sgf').write_text(self.game.read_text())

        def state():
            lineage = manifest(self.root)['lineages'][0]
            rows = training_games.browse(self.root, 'lineage', 'cg1')['iterations']
            return lineage['active_game_families'], [r['iteration'] for r in rows if r.get('in_progress')]

        with (self.loop / '.loop.lock').open('w') as stream:
            stream.write(str(os.getpid()))
            stream.flush()
            self.assertEqual(state(), (['cg1'], [2]))
            # Marking the new round in the volume export ends its extra live slot.
            volume.write_text('run,family,iteration\nrun1,cg1,1\nrun1,cg1,2\n')
            self.assertEqual(state(), (['cg1'], []))
        self.assertEqual(state(), ([], []))

    def test_live_games_keep_original_numbers_across_gaps_and_retries(self):
        first = self.prepare_live_run()
        # Two SGFs from a four-slot attempt; neither is the first slot.
        (first / 'game-000002-size9-seed4169.sgf').write_text(self.game.read_text())
        (first / 'game-000004-size9-seed4171.sgf').write_text(self.game.read_text())

        def browse(game=None):
            return training_games.browse(self.root, 'lineage', 'cg1', '1', game)

        self.assertEqual([row['game'] for row in browse()['games']], [2, 4])
        with self.assertRaises(FileNotFoundError):
            browse('1')
        for attempt, seed in [(2, 4168), (3, 4170)]:
            retry = first.parent / f'attempt-{attempt:04d}'
            retry.mkdir()
            (retry / f'game-000001-size9-seed{seed}.sgf').write_text(f'(;SZ[9]C[retry {seed}];W[])')
        self.assertEqual([row['game'] for row in browse()['games']], [1, 2, 3, 4])
        self.assertIn('retry 4170', browse('3')['sgf'])

    def test_first_attempt_may_have_no_files(self):
        first = self.prepare_live_run()
        retry = first.parent / 'attempt-0002'
        retry.mkdir()
        (retry / 'game-000002-size9-seed101.sgf').write_text(self.game.read_text())
        rows = training_games.browse(self.root, 'lineage', 'cg1', '1')['games']
        self.assertEqual([row['game'] for row in rows], [2])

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

    def test_iteration_list_counts_files_without_loading_a_checkpoint(self):
        folder = self.loop / 'iteration-0002/selfplay/attempt-0001'
        folder.mkdir(parents=True)
        self.assertEqual(len(training_games.browse(self.root, 'lineage', 'cg1')['iterations']), 1)
        (folder / 'game-000001-size13-seed1.sgf').touch()
        (folder / 'game-000002-size9-seed2.sgf').touch()
        (folder / 'unrelated.sgf').touch()
        (folder / 'game-000003-size19-seed3.sgf.tmp').touch()
        result = training_games.browse(self.root, 'lineage', 'cg1')
        self.assertEqual(result['iterations'][1], {
            'run': 'run1', 'iteration': 2, 'games': 2, 'board_sizes': [9, 13]})
