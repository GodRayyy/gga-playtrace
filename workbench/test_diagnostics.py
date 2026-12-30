import io
import json
import unittest
import zipfile
from collections import Counter
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from . import build, diagnostics, upstream


def step(frame, applied, score, *events):
    return dict(t=frame / 20, frame=frame, applied=applied, best=score, events=[dict(kind=k) for k in events],
                tool='click', params={'x': 0, 'y': 0})


def fixture(panel, phase):
    data = io.BytesIO()
    rows = []
    with zipfile.ZipFile(data, 'w') as archive:
        for job in panel.schedule(phase):
            arm, game = job['variant'], job['game']
            raw = 40
            trace = [step(40, 44, 10), step(196, 204, 15), step(240, 244, 20)]
            if arm == panel.TEST:
                if game == 'alpha' and phase == 'screen1':
                    raw = 60
                    trace = [step(40, 44, 12), step(196, 204, 18), step(220, 220, 22, 'recall'),
                             step(240, 244, 27, 'recall', 'navigation'), step(296, 304, 55)]
                elif game == 'alpha':
                    raw = 50
                    trace = [step(40, 44, None, 'recall'), step(320, 324, 45)]
                elif phase == 'screen1':
                    raw = 30
            opening = 'different' if raw == 30 else 'same'
            counts = Counter(e['kind'] for s in trace for e in s['events'])
            rows.append(dict(**job, raw=raw, first_hash=opening, valid=True, events=counts,
                             actions=len(trace), reloads=0, wait_s=0, p95_s=0.2))
            archive.writestr(f'{game}/{arm}/trace.json', json.dumps(trace))
        archive.writestr('rows.json', json.dumps(rows))
    return data.getvalue(), panel.pairs_for(rows)


class Diagnostics(unittest.TestCase):
    def setUp(self):
        self.panel = build.design_module(upstream.script('design'))
        games = ('alpha', 'beta')
        self.panel.REFS = {g: (0, 100) for g in games}
        self.panel.GRADES = {'screen': (games, 20, 2)}
        self.panel.PHASES = {f'screen{i + 1}': (games, 20, i) for i in range(2)}
        self.root = Path('synthetic')
        self.files, pairs, hashes = {}, [], {}
        for phase in self.panel.PHASES:
            blob, group = fixture(self.panel, phase)
            self.files[self.root / (phase + '.zip')] = blob
            pairs.extend(group)
            hashes[phase] = build.sha(blob)
        self.report = dict(build=self.root.name, decisions={'screen': {'pass_gate': False}},
                           pairs={'screen': pairs}, archives=hashes)

    def analyze(self):
        with patch.object(Path, 'read_bytes', lambda path: self.files[path]):
            return diagnostics.analyze(self.root, self.panel, self.report, 'screen')

    def test_windows_use_matching_subsets_and_equal_game_weights(self):
        original = deepcopy(self.report)
        result = self.analyze()
        self.assertEqual(self.report, original)
        self.assertFalse(result['causal'])
        overall = result['overall']
        self.assertEqual(overall['pairs'], 4)
        self.assertAlmostEqual(overall['final_delta'], .05)
        self.assertEqual(overall['half_pairs'], 3)
        self.assertAlmostEqual(overall['half_delta'], .01)
        self.assertEqual(overall['before_last_5s_pairs'], 3)
        self.assertAlmostEqual(overall['before_last_5s_delta'], .035)
        self.assertAlmostEqual(overall['last_5s_change'], .04)
        self.assertAlmostEqual(result['by_game']['alpha']['final_delta'], .15)
        self.assertEqual(overall['before_first_trigger_pairs'], 1)
        self.assertAlmostEqual(overall['before_first_trigger_delta'], .03)

    def test_overlapping_triggers_and_openings(self):
        result = self.analyze()
        groups = result['by_trigger']
        self.assertEqual((groups['recall']['pairs'], groups['recall']['events']), (2, 3))
        self.assertEqual(groups['navigation']['pairs'], 1)
        self.assertIsNone(groups['link']['final_delta'])
        self.assertEqual(result['untriggered']['pairs'], 2)
        self.assertAlmostEqual(result['untriggered']['final_delta'], -.05)
        self.assertIsNone(result['untriggered']['before_first_trigger_delta'])
        self.assertEqual(result['by_opening']['matched']['pairs'], 3)
        self.assertAlmostEqual(result['by_opening']['mismatched']['final_delta'], -.1)
        json.dumps(result, allow_nan=False)

    def test_unknown_application_requires_conservative_upper_bound(self):
        trace = [step(40, None, 0), step(110, None, 4)]
        self.assertIsNone(diagnostics._sample(trace, 100))
        self.assertEqual(diagnostics._sample(trace, 120), (0, .5))

    def test_command_prefix_ignores_timing_and_ends_before_intervention(self):
        a = [step(4, 6, 0), step(20, 25, 1)]
        b = [dict(step(3, 4, 0), tool='skip'), step(9, 11, 0),
             dict(step(24, 26, 1), params={'x': 1, 'y': 0})]
        self.assertEqual(diagnostics._command_prefix(a, b, 9), (0, False))
        self.assertEqual(diagnostics._command_prefix(a, b, 24), (1, False))
        self.assertEqual(diagnostics._command_prefix(a, b, 25), (2, True))
        self.assertEqual(diagnostics._command_prefix(a, b[2:], 25), (1, True))
        result = self.analyze()['overall']['pre_intervention_commands']
        self.assertEqual(result, dict(comparable_pairs=3, different_first=0, different_within_first_three=0))

    def test_review_required(self):
        self.report['decisions'].clear()
        with self.assertRaisesRegex(ValueError, 'Review'):
            self.analyze()

    def test_changed_archive_rejected(self):
        self.report['archives']['screen2'] = 'wrong'
        with self.assertRaisesRegex(ValueError, 'changed after review'):
            self.analyze()

    def test_changed_pairs_rejected(self):
        self.report['pairs']['screen'][0]['delta'] += .2
        with self.assertRaisesRegex(ValueError, 'reviewed stage'):
            self.analyze()


if __name__ == '__main__':
    unittest.main()
