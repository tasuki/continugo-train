"""Read-only game browser follows recorded SGF provenance."""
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

    def test_refresh_observes_new_loop_snapshot(self):
        training_games.browse(self.root, 'lineage', 'cg1')
        self.state['iterations'].append({'number': 2, 'games': [
            {'path': 'missing.sgf', 'board_size': 13, 'moves': 5}]})
        self.save()
        result = training_games.browse(self.root, 'lineage', 'cg1')
        self.assertEqual([row['iteration'] for row in result['iterations']], [1, 2])
