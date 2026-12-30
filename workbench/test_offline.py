import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

if __package__:
    from . import offline
else:
    import offline


class TestOffline(unittest.TestCase):
    def config(self, **settings):
        config = Mock()
        config.exists.return_value = True
        config.read_bytes.return_value = json.dumps(settings).encode()
        return patch.object(offline, 'CONFIG', config)

    def mutate(self, name, text):
        target = offline.HERE / 'src' / (name + '.py')
        original = Path.read_bytes

        def read(path):
            data = original(path)
            if path == target:
                return data + b'\n' + text.encode()
            return data

        with patch.object(Path, 'read_bytes', read):
            return offline.legacy_regression()

    def test_replay(self):
        result = json.loads(json.dumps(offline.legacy_regression(), allow_nan=False))
        self.assertFalse(result['model_inference'])
        self.assertEqual(set(result['source_sha256']), set(offline.SOURCES))
        if offline._fixtures() is None:
            self.assertEqual(result['mode'], 'synthetic')
        else:
            self.assertEqual(result['mode'], 'offline-replay-v1')
            self.assertEqual(result['replay']['traces'], 48)
            self.assertEqual(result['reload_cases'], 2)

    def test_synthetic(self):
        with self.config(), patch.object(offline, '_replay', side_effect=AssertionError):
            result = offline.legacy_regression()
        self.assertEqual(result['mode'], 'synthetic')
        self.assertEqual(result['replay'], {'traces': 0})
        self.assertFalse(result['model_inference'])
        self.assertEqual(result['coverage'], dict(recall=10, navigation=2, link=2))
        self.assertEqual(result['synthetic_cases'], 14)

    def test_invalid_config(self):
        for value in (None, '', ' ', False):
            with self.subTest(value=value), self.config(fixtures=value):
                with self.assertRaisesRegex(ValueError, 'directory path'):
                    offline.legacy_regression()

    def test_missing_data(self):
        with self.config(fixtures='missing-fixtures'):
            self.assertEqual(offline._fixtures()[0], offline.HERE.parent / 'missing-fixtures' / offline.FIXTURES[0])
            with self.assertRaises(FileNotFoundError):
                offline.legacy_regression()

    def test_changed_data(self):
        with self.config(fixtures='workbench'), patch.object(offline, 'FIXTURES', (Path('offline.py'),)):
            with self.assertRaisesRegex(ValueError, 'fixtures changed'):
                offline.legacy_regression()

    def test_link(self):
        for mode in (True, False):
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, 'link decision'):
                self.mutate('link_guard', f'underlined_link = lambda *args, **kwargs: {mode}')

    def test_navigation(self):
        with self.assertRaisesRegex(ValueError, 'navigation keys'):
            self.mutate('policy', 'safe_input = lambda tool, params, controls: (params, 0)')

    def test_missing_recall(self):
        with self.assertRaisesRegex(ValueError, 'recall scenario click'):
            self.mutate('agent', 'RecallQwen._step = QwenAgent._step')

    def test_behavior_change(self):
        change = 'choose = Recall.choose\nRecall.choose = lambda self, now: choose(self, now) if now < 30 else None'
        result = self.mutate('recall', change)
        self.assertNotEqual(result['source_sha256']['recall'], offline._candidate()[1]['recall'])
        if offline._fixtures() is not None:
            self.assertTrue(result['replay']['changed_from_v662'])
            self.assertGreater(result['replay']['proposals'], 0)

    def test_no_proposals(self):
        message = 'recall scenario click' if offline._fixtures() is None else 'no recall proposals'
        with self.assertRaisesRegex(ValueError, message):
            self.mutate('recall', 'Recall.choose = lambda self, now: None')


if __name__ == '__main__':
    unittest.main()
