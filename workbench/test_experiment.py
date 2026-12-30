import unittest

from . import build, offline, upstream, variant
from .protocol import reviewed_panel


@unittest.skipUnless(variant.PARTS == variant.SINGLE, 'Single-policy experiments only')
class Experiment(unittest.TestCase):
    def test_replay_source(self):
        result = offline.run()
        path = build.HERE / 'src/strategy.py'
        self.assertEqual(result['source_sha256'], {'strategy': build.sha(path.read_bytes())})
        self.assertFalse(result['model_inference'])
        self.assertEqual(result['replay']['traces'], result['legacy_regression']['replay']['traces'])

    @unittest.skipUnless(upstream.SOURCE.exists(), 'Needs pinned model source')
    def test_consistent_arms(self):
        info, panel, release, payload = build.assemble('smoke')
        self.assertEqual(panel.ACTIONS, {'decision'})
        self.assertEqual(set(info['sources']), {'strategy'})
        self.assertTrue(set(build.sources(release)).isdisjoint(variant.LEGACY))
        doc = build.render(info, payload, 'screen')
        self.assertEqual(reviewed_panel(doc, info).ACTIONS, panel.ACTIONS)
        bad = dict(info, sources={'strategy': 'a' * 64})
        with self.assertRaisesRegex(ValueError, 'source drift'):
            reviewed_panel(doc, bad)


    def observe(self, ops, tool='sequence', receipt=None, program=None, text=''):
        ns=vars(offline._candidate()[0]).copy()
        exec((build.HERE/'src/strategy.py').read_text(),ns)
        reply=dict(tool=tool,ok=True,frame=80)
        reply.update(receipt or {})
        return ns['after_input'](ops,tool,reply,80,program or [],text)

    def test_first_visible_frame(self):
        for offset in range(13):
            program=[dict(buttons=['left'],end_frame=80+offset)]
            value=self.observe([dict(op='drag')],program=program)
            self.assertEqual(value,('drag',(offset//4+1)/5) if offset<12 else None)
        self.assertIsNone(self.observe([dict(op='drag')],tool='click'))

    def test_leave_continuous_actions_alone(self):
        for kind in ('clicks','tap','hold','move','scroll'):
            self.assertIsNone(self.observe([dict(op=kind)]))
        for text in ('click rapidly','points per click','double-click to move','click REPEATEDLY'):
            self.assertIsNone(self.observe([dict(op='click')],text=text))
        self.assertIsNone(self.observe([dict(op='click')]*2))
        self.assertIsNone(self.observe([dict(op='click',b='right')]))
        self.assertIsNone(self.observe([dict(op='click')],program=[dict(keys=['q'])]))
        self.assertIsNone(self.observe([dict(op='click')],program=[dict(buttons=['right'])]))
        self.assertIsNone(self.observe([dict(op='click')],receipt=dict(error='stopped')))
