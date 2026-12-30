import ast
import inspect
import unittest
from unittest.mock import patch

from . import build, session, upstream
from .protocol import reviewed_panel


class Protocol(unittest.TestCase):
    def setUp(self):
        self.info = dict(build='b' * 20, candidate='c' * 64, version='wb_' + 'c' * 12,
                         runtime='d' * 64, metric='gga-paired-v1')
        self.session = inspect.getsource(session)
        self.design = upstream.script('design').replace("TEST='v662'", f"TEST={self.info['version']!r}")
        self.benchmark = upstream.script('benchmark')

    def lab(self, stage='screen'):
        cold = {'opening': 'raise AssertionError("cold code must not run")'}
        hot = dict(agent='raise AssertionError("strategy must not run")',
                   design=self.design, benchmark=self.benchmark)
        return build.render(self.info, (self.session, cold, hot, {}), stage)

    def test_archived_strategy_is_independent_of_local_strategy(self):
        self.design = ast.unparse(ast.parse(self.design))
        with patch.object(build, 'assemble', side_effect=AssertionError('must not rebuild')):
            for stage in build.STAGES:
                panel = reviewed_panel(self.lab(stage), self.info)
                first = next(iter(panel.PHASES))
                self.assertEqual([j['variant'] for j in list(panel.schedule(first))[:2]],
                                 ['v62', self.info['version']])

    def test_reject_changed_local_protocol(self):
        original = upstream.script('design')
        lab = self.lab()
        for text, replacement in (('0,20)', '0,25)'), ('0xffffffff', '0x7fffffff'),
                                  ("s['ci95'][0]<=0", "s['ci95'][0]<=0.02")):
            changed = original.replace(text, replacement)
            self.assertNotEqual(original, changed)
            with self.subTest(field=text), patch.object(upstream, 'script', return_value=changed):
                with self.assertRaisesRegex(ValueError, 'matching Git revision.*Scoring'):
                    reviewed_panel(lab, self.info)

    def test_reject_changed_gate(self):
        self.session = self.session.replace("stats['delta'] < .01", "stats['delta'] < .02")
        with self.assertRaisesRegex(ValueError, 'matching Git revision.*Gate'):
            reviewed_panel(self.lab(), self.info)

    def test_reject_changed_arms(self):
        with self.assertRaisesRegex(ValueError, 'matching Git revision'):
            reviewed_panel(self.lab(), dict(self.info, version='wb_' + 'a' * 12))
        self.benchmark = self.benchmark.replace('TEST:LinkRecallAgent', 'TEST:OpeningAgent')
        with self.assertRaisesRegex(ValueError, 'Benchmark arms'):
            reviewed_panel(self.lab(), self.info)

    def test_untrusted_design_never_runs(self):
        self.design += '\nraise AssertionError("untrusted design")\n'
        with patch.object(build, 'design_module', side_effect=AssertionError('must reject before loading')):
            with self.assertRaisesRegex(ValueError, 'matching Git revision'):
                reviewed_panel(self.lab(), self.info)

    def test_nonliteral_payload_rejected(self):
        lab = self.lab()
        lab['cells'][1]['source'] = [''.join(lab['cells'][1]['source']).replace(
            "'agent': (", "'agent': eval(")]
        with self.assertRaisesRegex(ValueError, 'Invalid run_trial code'):
            reviewed_panel(lab, self.info)

    def test_mismatched_stage(self):
        lab = self.lab()
        lab['metadata']['gga']['stage'] = 'long'
        with self.assertRaisesRegex(ValueError, 'run_trial identity'):
            reviewed_panel(lab, self.info)


if __name__ == '__main__':
    unittest.main()
